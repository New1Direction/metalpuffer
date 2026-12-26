#pragma once
#include "storage.hpp"

namespace learners {
struct Result {
    double train = 0, evaluation = 0, meanReward = 0, success = 0, gpuBusy = 0;
    uint64_t decisions = 0, evalDecisions = 0, updates = 0;
    uint faults = 0;
};

static NSString* modeName(int mode) {
    return (@[@"train",@"eval",@"env",@"inference"])[mode];
}

static void shapeLog(Log& log, const Config& c, const Shape& s, const Arena& a) {
    NSMutableDictionary* mem = [NSMutableDictionary dictionary];
    for (int i = 1; i < BufferCount; ++i) mem[str(bufferNames[i])] = @(a.bytes[i]+a.extra[i]);
    auto biases = [NSMutableArray array];
    for (float b : c.actionBias) [biases addObject:@(b)];
    auto schedule = [NSMutableArray array];
    for (auto e : c.epochSchedule) [schedule addObject:@[@(e[0]),@(e[1])]];
    auto points = [NSMutableArray array];
    for (int v : c.marks) [points addObject:@(v)];
    log.emit(@{@"type":@"config", @"env":str(c.taskName()),@"task":@(c.task),
               @"mode":modeName(c.mode),@"learners":@(c.learners),@"envs":@(c.envs),
               @"steps":@(c.steps),@"stop_at":@(c.stopAt),@"eval_at":points,
               @"arch":c.recurrent ? @"mingru" : @"mlp",@"hidden":@(c.width),
               @"layers":@(c.layers),@"zero_value_head":@(c.zeroValue),@"interaction_init":@(c.interaction),
               @"action_bias":biases,
               @"interaction_gains":@[@(c.initialGain[0]),@(c.initialGain[1]),@(c.initialGain[2]),@(c.initialGain[3])],
               @"fp16":@(c.half),@"obs":@(c.obs),@"encoder":@(c.encoding),
               @"trace_eval":@(c.traceEval),@"refresh_gae":@(c.refresh),@"item_memory":@(c.items),@"history":@(c.history),@"fused_temporal":@(c.joinTemporal()),
               @"pose_cache":@(c.cachePoses()),@"warm_levels":@(c.prepareLevels() ? LevelRing : 0),@"project_poses":@(c.projectPoses()),
               @"pose_rows":@(c.cachePoses() ? c.poses() : 0),@"inputs":@(s.d),@"actions":@(s.a),@"parameters":@(s.params-(7-s.a)*(s.h+1)),
               @"storage_parameters":@(s.params),@"horizon":@(c.horizon),@"epochs":@(c.epochs),
               @"epoch_schedule":schedule,
               @"minibatches":@(c.batches),@"episodes":@(c.episodes),@"random_policy":@(c.random),
               @"sequential":@(c.sequential),@"profile":@(c.profile),@"groups":@(c.rollGroups()),
               @"dense_inputs":@(std::min(s.x,c.denseInputs(s.d))),@"stored_inputs":@(s.x),@"one_pass":@(c.passLevel()),@"folded_groups":@(c.foldedGroups()),
               @"head_block":@(c.headBlock()),@"padded_input_tile":@(c.paddedColumns()),
               @"observation_lanes":@(c.observationLanes()),
               @"replay_span":@(c.splitReplay() ? ReplaySpan : 0),
               @"recurrent_replay":@(c.mode == Train && c.joinTemporal() && c.rollGroups() == 2),
               @"tiles":@[@(c.tileRows),@(c.tileColumns),@(c.backColumns)],@"queue_depth":@(c.queue),@"chunk":@(c.chunk),@"memory":mem,@"planned_bytes":@(a.total),
               @"evaluation_reuses_activations":@(a.reusesActivations)});
}

static void verifyInterval(const Config& c, const Shape& s, const Arena& a, int base, int count,
                           int expected, Result& result) {
    for (int i = base; i < base+count; ++i) {
        if (c.mode == Train) {
            const auto& st = a.get<Stats>(State)[i];
            if (int(st.steps) != expected || st.faults ||
                !std::isfinite(st.gradNorm+st.policyEntropy+st.rewardSum+st.valueLoss))
                ++result.faults;
        }
        if (c.mode == Train || c.mode == Environments) {
            uint64_t draws = 0;
            for (int j = 0; j < c.envs; ++j) {
                int e = i*s.rows+j;
                draws += a.get<Stream>(Streams)[e].draws;
                if (a.get<mg::World>(Worlds)[e].error ||
                    (c.mode == Environments && a.get<Score>(Evaluation)[e].error))
                    ++result.faults;
            }
            if (draws != uint64_t(expected)) ++result.faults;
        }
        if (c.mode == Inference) {
            const auto* logits = a.get<float>(Heads)+i*s.slots*8;
            for (int j = 0; j < c.envs*8; ++j)
                if (!std::isfinite(logits[j])) ++result.faults;
        }
    }
}

// Optional audit of a standalone evaluation. Actions come from the
// executed kernel. Never reconstruct a policy decision on the host.
static void traceGame(Log& log, const Config& c, const Arena& arena,
                      int learner, int episode, const Score& score) {
    int z = learner*round16(c.episodes)+episode;
    const auto& g = static_cast<const mg::World*>(arena.eval[Worlds].contents)[z];
    if (g.error || !(g.term || g.trunc) || g.t != score.steps ||
        g.result != score.result || g.t < 1 || g.t > c.game().limit)
        fail("Trace and terminal world disagree");
    auto tape = arena.get<uint8_t>(EvalActions)+size_t(z)*c.game().limit;
    std::string actions;
    actions.reserve(score.steps);
    for (int i = 0; i < score.steps; ++i) {
        if (tape[i] >= c.game().actions) fail("Invalid action in evaluation trace");
        actions += char('0'+tape[i]);
    }
    uint seed = c.hyper[learner].seed;
    log.emit(@{@"type":@"game",@"seed":@(seed),@"episode":@(episode),
               @"reset":hex64(gameSeed(seed,episode,0,true)),@"actions":str(actions),
               @"reward":@(double(score.reward)),@"result":@(score.result),@"steps":@(score.steps),
               @"terminated":@(bool(g.term)),@"truncated":@(bool(g.trunc)),
               @"pose":@[@(g.x),@(g.y),@(g.dir)],@"inventory":@(g.carried)});
}

static void reportPoint(Log& log, const Config& c, const Shape& s, const Arena& a,
                        int base, int count, int at, double train, double eval, Result& total) {
    double returns = 0, successes = 0;
    uint64_t evalSteps = 0;
    for (int i = base; i < base+count; ++i) {
        @autoreleasepool {
            const auto& st = a.get<Stats>(State)[i];
            const auto* sc = a.get<Score>(Evaluation)+i*round16(c.episodes);
            double reward = 0;
            int success = 0, timeouts = 0, steps = 0;
            for (int e = 0; e < c.episodes; ++e) {
                auto game = sc[e];
                if (game.error || game.steps < 1 || game.steps > c.game().limit ||
                    !std::isfinite(game.reward)) ++total.faults;
                if (c.traceEval && !total.faults) traceGame(log,c,a,i,e,game);
                reward += game.reward;
                success += game.result == 1;
                timeouts += game.steps == c.game().limit;
                steps += game.steps;
            }
            double trainReturn = st.episodes ? st.rewardSum/double(st.episodes) : 0;
            double trainSuccess = st.episodes ? st.successes/double(st.episodes) : 0;
            returns += c.episodes ? reward/c.episodes : trainReturn;
            successes += c.episodes ? double(success)/c.episodes : trainSuccess;
            evalSteps += steps;
            if (!log.f) continue;
            auto w = a.get<float>(Master)+i*s.params;
            NSMutableDictionary* row = [@{@"type":@"policy",@"learner":@(i),@"seed":@(c.hyper[i].seed),
                          @"steps":@(at),@"updates":@(st.updates),@"rollouts":@(st.rounds),
                          @"weight_digest":hex64(digest(w,s.params*4)),
                          @"train_episodes":@(st.episodes),@"train_success":@(trainSuccess),
                          @"train_return":@(trainReturn),@"truncations":@(st.truncations),
                          @"lr":@(st.rate),@"entropy":@(st.policyEntropy),@"grad_norm":@(st.gradNorm),
                          @"policy_loss":@(st.policyLoss),@"value_loss":@(st.valueLoss),
                          @"clip_fraction":@(st.clipped),@"approx_kl":@(st.kl),@"faults":@(st.faults),
                          @"train_s":@(train),@"evaluation_s":@(eval)} mutableCopy];
            if (c.episodes) {
                row[@"eval_episodes"] = @(c.episodes);
                row[@"eval_return"] = @(reward/c.episodes);
                row[@"eval_success"] = @(double(success)/c.episodes);
                row[@"eval_steps"] = @(steps);
                row[@"eval_timeouts"] = @(timeouts);
                row[@"eval_digest"] = hex64(digest(sc,c.episodes*sizeof(Score)));
            }
            log.emit(row);
        }
    }
    total.evalDecisions += evalSteps;
    bool final = c.mode == Evaluate || at == c.stopAt;
    if (final) {
        total.meanReward += returns/c.learners;
        total.success += successes/c.learners;
    }
    log.emit(@{@"type":@"point",@"first_learner":@(base),@"learners":@(count),
               @"steps":@(at),@"train_s":@(train),@"evaluation_s":@(eval),
               @"evaluated":@(c.episodes > 0),@"mean_return":@(returns/count),
               @"mean_success":@(successes/count),@"evaluation_decisions":@(evalSteps)});
    log.flush();
    if (c.json != "-" && !c.sequential && (c.mode == Train || c.mode == Evaluate))
        std::printf("%7d decisions per learner | %.4fs training | %s return %.5f | success %.2f%%\n",
                    at,train,c.episodes ? "eval" : "train",returns/count,100.*successes/count);
}
} // namespace learners
