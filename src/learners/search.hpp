#pragma once
#include "report.hpp"
#include "../protein_selection.hpp"
#include <memory>
#include <numeric>

namespace learners {
namespace search {

// Selection only observes completed evaluation rounds. Fresh proposals
// have their own key domain, independent of the Metal action counters.
inline Hyper propose(Hyper h, uint round, bool mutate) {
    auto u = [&](uint i) { return sample01(h.seed,0x50000000u+round,i); };
    if (!mutate) {
        h.lr = .0004f*std::pow(20.f,u(0));
        h.entropy = .001f*std::pow(40.f,u(1));
        h.clip = .12f+.18f*u(2);
        h.gamma = 1.f-.002f*std::pow(15.f,u(3));
        h.lambda = 1.f-.01f*std::pow(10.f,u(4));
    } else {
        h.lr = std::clamp(h.lr*std::exp(u(0)-.5f),.0002f,.015f);
        h.entropy = std::clamp(h.entropy*std::exp(1.5f*u(1)-.75f),.0005f,.08f);
        h.clip = std::clamp(h.clip+.08f*(2*u(2)-1),.08f,.35f);
        h.gamma = std::clamp(h.gamma+.01f*(2*u(3)-1),.95f,1.f);
        h.lambda = std::clamp(h.lambda+.03f*(2*u(4)-1),.8f,1.f);
    }
    validateHyper(h);
    return h;
}

struct Trial {
    float ep_return;
    double wall_sec;
    double success;
    int id, row, group;
    Hyper hyper;
    bool had_nan = false, pareto = false;
    uint selections = 0;
};

inline bool better(const Trial& a, const Trial& b) {
    if (a.ep_return != b.ep_return) return a.ep_return > b.ep_return;
    if (a.success != b.success) return a.success > b.success;
    return a.id < b.id;
}

// Every group has one queue and one specialization. Its physical stride
// never changes. Successive halving compacts the live prefix only after
// all queues have completed, before the next rollout can be submitted.
struct Cohort {
    Config c;
    Shape s;
    Arena arena;
    Device device;
    Scheduler schedule;
    std::vector<int> ids;
    int index, active, progress = 0;
    std::vector<Trial> trials;
    uint64_t optimizerUpdates = 0;

    Cohort(Config config, std::vector<int> slots, int group) :
        c(std::move(config)),s(c),arena(c,s),schedule(device,arena,c,s),
        ids(std::move(slots)),index(group),active(c.learners) {}

    void start(bool fresh) {
        if (fresh) {
            device.build(c,s);
            arena.allocate(device);
        }
        arena.init(c,s);
        schedule.initialize();
        progress = 0;
    }

    void enqueue(int target) {
        int chunk = c.chunk ? c.chunk : std::clamp(1048576/(active*c.envs*c.horizon),1,32);
        for (int i = 0; i < chunk && progress < target; ++i) {
            int valid = std::min(target-progress,c.envs*c.horizon);
            auto before = schedule.account.dispatches[Adam];
            schedule.update(valid,progress);
            optimizerUpdates += (schedule.account.dispatches[Adam]-before)*active;
            progress += valid;
        }
        schedule.commit();
    }

    void measure(int round, double train, Result& total, Log& log) {
        trials.clear();
        verifyInterval(c,s,arena,0,active,progress,total);
        if (total.faults) return;
        double begin = now();
        schedule.evaluate();
        total.evaluation += now()-begin;
        for (int l = 0; l < active; ++l) {
            auto scores = arena.get<Score>(Evaluation)+l*round16(c.episodes);
            double reward = 0;
            int successes = 0;
            for (int i = 0; i < c.episodes; ++i) {
                auto g = scores[i];
                if (g.steps < 1 || g.steps > c.game().limit || g.error || !std::isfinite(g.reward))
                    ++total.faults;
                reward += g.reward;
                successes += g.result == 1;
                total.evalDecisions += g.steps;
            }
            auto st = arena.get<Stats>(State)[l];
            trials.push_back({float(reward/c.episodes),train,double(successes)/c.episodes,
                              ids[l],l,index,c.hyper[l]});
            if (log.f && !total.faults) {
                auto w = arena.get<float>(Master)+l*s.params;
                log.emit(@{@"type":@"trial",@"round":@(round),@"group":@(index),@"trial":@(ids[l]),
                           @"steps":@(progress),@"hyper":hyperJSON(c.hyper[l]),@"updates":@(st.updates),
                           @"weight_digest":hex64(digest(w,s.params*4)),@"train_s":@(train),
                           @"eval_digest":hex64(digest(scores,c.episodes*sizeof(Score))),
                           @"eval_return":@(reward/c.episodes),@"eval_success":@(double(successes)/c.episodes),
                           @"train_episodes":@(st.episodes),@"grad_norm":@(st.gradNorm),
                           @"entropy":@(st.policyEntropy),@"faults":@(st.faults)});
            }
        }
    }

    void prune(const std::vector<bool>& keep) {
        int dst = 0;
        for (int src = 0; src < active; ++src) {
            if (!keep[ids[src]]) continue;
            if (dst != src) {
                for (int b : saved) {
                    std::memcpy(slice(arena,b,dst,c.learners),slice(arena,b,src,c.learners),
                                arena.bytes[b]/c.learners);
                }
                ids[dst] = ids[src];
                c.hyper[dst] = c.hyper[src];
                arena.refresh(c,s,dst);
            }
            ++dst;
        }
        schedule.p.learners = active = dst;
    }

    void evolve(int round, uint& next, std::unordered_set<uint>& used, Log& log) {
        // Parents pass hyperparameters only. Every generation, including
        // the elite, trains new random weights from zero optimizer state.
        mp::protein::update_pareto_frontier(trials);
        for (int i = 0; i < active; ++i) {
            const auto& parent = trials[mp::protein::select_parent(trials)];
            Hyper h = parent.hyper;
            while (!used.insert(next).second) ++next;
            h.seed = next++;
            c.hyper[i] = propose(h,round,i != 0);
            log.emit(@{@"type":@"lineage",@"round":@(round),@"trial":@(ids[i]),@"seed":@(h.seed),
                       @"parent_seed":@(parent.hyper.seed),@"weights_transferred":@NO,
                       @"parent_pareto":@(parent.pareto)});
        }
        start(false);
    }

    void transfer(int round, Log& log) {
        // PBT is the only weight transfer. Parent and child belong to
        // the same architecture. Keep the child's game, counters and
        // learning rate clock. Restart its recurrent context.
        std::sort(trials.begin(),trials.end(),better);
        int n = std::max(1,active/4);
        for (int i = 0; i < n; ++i) {
            const Trial& parent = trials[i];
            int src = parent.row, dst = trials[active-1-i].row;
            auto h = parent.hyper;
            h.seed = c.hyper[dst].seed;
            c.hyper[dst] = propose(h,round,true);
            arena.get<Hyper>(Hyperparameters)[dst] = c.hyper[dst];
            for (int b : {Master,Momentum,Variance})
                std::memcpy(slice(arena,b,dst,c.learners),slice(arena,b,src,c.learners),arena.bytes[b]/c.learners);
            auto st = arena.get<Stats>(State);
            st[dst].beta1Product = st[src].beta1Product;
            st[dst].beta2Product = st[src].beta2Product;
            std::memset(slice(arena,Hidden,dst,c.learners),0,arena.bytes[Hidden]/c.learners);
            arena.refresh(c,s,dst);
            log.emit(@{@"type":@"lineage",@"round":@(round),@"trial":@(ids[dst]),@"seed":@(h.seed),
                       @"parent_seed":@(parent.hyper.seed),@"weights_transferred":@YES});
        }
    }
};

using Groups = std::vector<std::unique_ptr<Cohort>>;
inline Groups partition(const Config& base) {
    Groups groups;
    auto o = base.search;
    if (o.widths.empty()) o.widths.push_back(base.width);
    if (o.depths.empty()) o.depths.push_back(base.layers);
    if (o.horizons.empty()) o.horizons.push_back(base.horizon);
    if (o.batches.empty()) o.batches.push_back(base.batches);
    size_t n = o.widths.size()*o.depths.size()*o.horizons.size()*o.batches.size();
    if (n > 32 || n > size_t(base.learners)) fail("Use at most 32 shapes, with at least one learner per shape");
    if (n*o.opts.size() > size_t(base.learners)) fail("Provide one learner per optimizer in every shape");
    if ((o.strategy == PBT || o.strategy == Evolution) && 2*n > size_t(base.learners))
        fail("Use at least two learners per shape for population selection");
    for (int w : o.widths) for (int depth : o.depths)
    for (int horizon : o.horizons) for (int batches : o.batches) {
        Config c = base;
        c.width = w; c.layers = depth; c.horizon = horizon;
        c.batches = c.batchSize ? 1 : batches;
        validateShape(c);
        c.hyper.clear();
        std::vector<int> ids;
        int index = int(groups.size());
        for (int i = index; i < base.learners; i += int(n)) {
            Hyper h = base.hyper[i];
            if (i && base.hpFile.empty()) h = propose(h,0,false);
            if (!o.opts.empty()) h.optimizer = o.opts[ids.size()%o.opts.size()];
            c.hyper.push_back(h);
            ids.push_back(i);
        }
        c.learners = int(ids.size());
        groups.emplace_back(std::make_unique<Cohort>(std::move(c),std::move(ids),index));
    }
    return groups;
}

inline std::vector<int> budgets(const Config& c) {
    const auto& o = c.search;
    if (o.strategy == Independent) return c.marks;
    std::vector<int> out(o.rounds,c.steps);
    for (int i = o.rounds-2; i >= 0; --i) {
        if (o.strategy == Halving) out[i] = out[i+1]/o.eta;
        else if (o.strategy == PBT) out[i] = int(int64_t(c.steps)*(i+1)/o.rounds);
    }
    if (!out[0]) fail("Too few steps for the requested halving schedule");
    return out;
}
} // namespace search

inline int runSweep(const Config& c, double begin) {
    using namespace search;
    auto targets = budgets(c);
    validateLaneBudget(c,targets);
    auto groups = partition(c);
    Log log(c);
    const auto strategy = c.search.strategy;
    NSString* name = (@[@"independent",@"halving",@"evolution",@"pbt"])[strategy];
    size_t bytes = 0;
    for (auto& group : groups) {
        bytes += group->arena.total;
        shapeLog(log,group->c,group->s,group->arena);
    }
    if (bytes > std::min<size_t>(7500000000ull,groups[0]->device.gpu.recommendedMaxWorkingSetSize))
        fail("Combined sweep exceeds working-set budget");
    log.emit(@{@"type":@"search",@"strategy":name,@"groups":@(groups.size()),
               @"learners":@(c.learners),@"planned_bytes":@(bytes),@"rounds":@(targets.size()),
               @"eta":@(c.search.eta),@"transfer_enabled":@(strategy == PBT)});
    if (c.json != "-") std::printf("Protein | %s | %d trials in %zu groups | %.2f MiB planned\n",
                                      name.UTF8String,c.learners,groups.size(),double(bytes)/1048576.);
    if (c.dry) return 0;
    std::unordered_set<uint> used;
    for (auto h : c.hyper) used.insert(h.seed);
    uint next = c.defaults.seed+c.learners;
    for (auto& group : groups) group->start(true);
    log.emit(@{@"type":@"ready",@"ready_s":@(now()-begin)});
    Result total;
    int prev = 0;
    for (int r = 0; r < int(targets.size()); ++r) {
        @autoreleasepool {
            bool last = r+1 == int(targets.size());
            int target = targets[r];
            std::vector<Trial> ranking;
            auto beginTrain = now();
            bool more;
            do {
                more = false;
                for (auto& group : groups) if (group->active && group->progress < target) {
                    @autoreleasepool { group->enqueue(target); }
                    more |= group->progress < target;
                }
            } while (more);
            for (auto& group : groups) if (group->active) group->schedule.drain();
            double elapsed = now()-beginTrain;
            total.train += elapsed;
            for (auto& group : groups) if (group->active) {
                total.decisions += uint64_t(target-prev)*group->active;
                group->measure(r,elapsed,total,log);
                if (total.faults) {
                    log.emit(@{@"type":@"failure",@"round":@(r),@"group":@(group->index),@"faults":@(total.faults)});
                    log.flush();
                    fail("Search detected a numerical or simulation failure");
                }
                ranking.insert(ranking.end(),group->trials.begin(),group->trials.end());
            }
            std::sort(ranking.begin(),ranking.end(),better);
            auto best = ranking.front();
            log.emit(@{@"type":@"ranking",@"round":@(r),@"steps":@(target),@"active":@(ranking.size()),
                       @"best_seed":@(best.hyper.seed),@"best_return":@(best.ep_return),
                       @"best_success":@(best.success),@"train_s":@(elapsed)});
            log.flush();
            if (c.json != "-") std::printf("Round %d | %zu trials | %d steps | best seed %u return %.5f | success %.2f%%\n",
                    r+1,ranking.size(),target,best.hyper.seed,best.ep_return,best.success*100.);
            prev = strategy == Evolution ? 0 : target;
            if (last) {
                for (const auto& t : ranking) {
                    total.meanReward += double(t.ep_return)/ranking.size();
                    total.success += t.success/ranking.size();
                }
                if (!c.save.empty()) newDirectory(c.save);
                for (auto& group : groups) if (group->active)
                    save(group->c,group->s,group->arena,group->active);
            } else if (strategy == Halving) {
                size_t n = (ranking.size()+c.search.eta-1)/c.search.eta;
                std::vector<bool> keep(c.learners);
                for (size_t i = 0; i < n; ++i) keep[ranking[i].id] = true;
                for (auto& group : groups) group->prune(keep);
            } else if (strategy == Evolution) {
                for (auto& group : groups) group->evolve(r+1,next,used,log);
            } else if (strategy == PBT) {
                for (auto& group : groups) group->transfer(r+1,log);
            }
        }
    }
    size_t peak = 0;
    uint64_t dispatches = 0, gradients = 0;
    for (auto& group : groups) {
        peak = std::max(peak,group->device.memory.peakFootprint);
        total.updates += group->optimizerUpdates;
        dispatches += group->schedule.account.dispatches[Adam];
        gradients += group->schedule.account.gradientSamples;
    }
    log.emit(@{@"type":@"summary",@"strategy":name,@"training_decisions":@(total.decisions),
               @"evaluation_decisions":@(total.evalDecisions),@"train_s":@(total.train),
               @"eval_s":@(total.evaluation),@"wall_s":@(now()-begin),@"sps":@(total.decisions/total.train),
               @"gradient_samples":@(gradients),@"optimizer_updates":@(total.updates),
               @"optimizer_dispatches":@(dispatches),@"peak_footprint":@(peak),
               @"mean_return":@(total.meanReward),@"success":@(total.success),@"faults":@(total.faults)});
    return 0;
}
} // namespace learners
