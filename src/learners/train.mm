#include "entry.hpp"
#include "report.hpp"
#include "search.hpp"
#include "display.hpp"
#include <time.h>

namespace learners {

static int runIndependent(const Config& c, double begin) {
    Shape s(c);
    Arena arena(c,s);
    Log log(c);
    shapeLog(log,c,s,arena);
    if (c.json != "-")
        std::printf("MiniGrid %s | %d independent %s policies x %d envs | %d parameters each | %.2f MiB planned\n",
                    c.taskName(),c.learners,c.recurrent ? "MinGRU" : "MLP",c.envs,
                    s.params-(7-s.a)*(s.h+1),double(arena.total)/1048576);
    Device dev;
    requireMemory(c,s,arena,dev.gpu);
    if (c.dry) return 0;
    double compileStart = now();
    dev.build(c,s);
    double setup = now();
    arena.allocate(dev);
    arena.init(c,s);
    Scheduler schedule(dev,arena,c,s);
    int prior = 0;
    if (!c.resume.empty()) prior = restore(c,s,arena);
    else if (c.mode != Evaluate) schedule.initialize();
    uint64_t priorUpdates = 0;
    if (prior) for (int l = 0; l < c.learners; ++l)
        priorUpdates += arena.get<Stats>(State)[l].updates;
    Dashboard dashboard(c);
    double ready = now();
    log.emit(@{@"type":@"ready",@"device":dev.gpu.name,@"compile_s":@(setup-compileStart),
               @"device_s":@(compileStart-begin),@"allocate_init_s":@(ready-setup),
               @"ready_s":@(ready-begin),@"prior_steps":@(prior),@"prior_updates":@(priorUpdates)});
    if (log.f) for (int l = 0; l < c.learners; ++l) {
        @autoreleasepool {
            auto w = arena.get<float>(Master)+l*s.params;
            log.emit(@{@"type":@"initial",@"learner":@(l),@"hyper":hyperJSON(c.hyper[l]),
                       @"weight_digest":hex64(digest(w,s.params*4))});
        }
    }
    log.flush();
    Result total;
    int count = c.sequential ? 1 : c.learners;
    for (int first = 0; first < c.learners; first += count) {
        schedule.p.base = first;
        schedule.p.learners = count;
        int step = prior;
        double train = 0, eval = 0;
        for (int at : c.marks) {
            @autoreleasepool {
                if (c.mode != Evaluate && at <= step) continue;
                uint64_t startNS = clock_gettime_nsec_np(CLOCK_MONOTONIC);
                uint64_t doneNS = startNS;
                // Keep monotonic timestamps for sensor integration. Bound
                // the steady-clock train duration on a separate raw clock.
                uint64_t startUptime = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                uint64_t doneUptime = startUptime;
                if (c.mode != Evaluate) {
                    double t0 = now(), busy = schedule.account.busy;
                    dashboard.interval(schedule,step,at);
                    double seconds = now()-t0;
                    total.gpuBusy += schedule.account.busy-busy;
                    doneUptime = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
                    doneNS = clock_gettime_nsec_np(CLOCK_MONOTONIC);
                    train += seconds;
                    total.train += seconds;
                    total.decisions += uint64_t(at-step)*count;
                    step = at;
                    verifyInterval(c,s,arena,first,count,at,total);
                }
                if (c.episodes && !total.faults) {
                    double t0 = now();
                    schedule.evaluate();
                    double seconds = now()-t0;
                    total.evaluation += seconds;
                    eval += seconds;
                }
                uint64_t evaluatedNS = clock_gettime_nsec_np(CLOCK_MONOTONIC);
                if (!total.faults && (c.mode == Train || c.mode == Evaluate))
                    reportPoint(log,c,s,arena,first,count,step,train,eval,total);
                log.emit(@{@"type":@"interval",@"first_learner":@(first),@"steps":@(step),
                           @"from_ns":@(startNS),@"done_ns":@(doneNS),@"evaluated_ns":@(evaluatedNS),
                           @"uptime_from_ns":@(startUptime),@"uptime_done_ns":@(doneUptime),
                           @"reported_ns":@(clock_gettime_nsec_np(CLOCK_MONOTONIC))});
                if (total.faults) {
                    log.emit(@{@"type":@"failure",@"first_learner":@(first),@"at":@(step),
                               @"faults":@(total.faults)});
                    log.flush();
                    fail("Numerical, step-count or simulation failure");
                }
            }
        }
    }
    for (int l = 0; l < c.learners; ++l) total.updates += arena.get<Stats>(State)[l].updates;
    double output = now();
    save(c,s,arena);
    dumpBuffers(c,arena);
    dashboard.finish(schedule,log,total.train > 0 ? total.decisions/total.train : 0);
    double finish = now();
    dev.memory.sample(dev.gpu);
    double sps = total.train > 0 ? total.decisions/total.train : 0;
    auto& a = schedule.account;
    for (int j = 0; j < StageCount; ++j) if (a.dispatches[j]) {
        log.emit(@{@"type":@"stage",@"kernel":str(j == Gae && c.batches == 1 ?
                        (c.refresh ? "advantages_and_loss" : "advantages_and_first_loss") : stageNames[j]),@"dispatches":@(a.dispatches[j]),
                   @"gpu_s":c.profile ? @(a.gpu[j]) : NSNull.null});
    }
    log.emit(@{@"type":@"summary",@"train_s":@(total.train),@"gpu_busy_s":@(total.gpuBusy),@"eval_s":@(total.evaluation),
               @"output_s":@(finish-output),@"wall_s":@(finish-begin),@"commands":@(a.commands),
               @"samples":@(total.decisions),@"training_decisions":@(c.mode == Train ? total.decisions : 0),
               @"environment_decisions":@(c.mode == Environments || c.mode == Train ? total.decisions : 0),
               @"evaluation_decisions":@(total.evalDecisions),@"optimizer_updates":@(total.updates-priorUpdates),
               @"lifetime_optimizer_updates":@(total.updates),
               @"gradient_samples":@(a.gradientSamples),
               @"projected_rows":@(a.dispatches[Project]*count*c.poses()),
               @"sps":@(sps),@"per_learner_sps":@(sps/count),
               @"evaluated":@(c.episodes > 0),@"mean_return":@(total.meanReward),
               @"success":@(total.success),@"faults":@(total.faults),
               @"peak_rss":@(dev.memory.peakRSS),@"peak_footprint":@(dev.memory.peakFootprint),
               @"peak_metal":@(dev.memory.peakGPU)});
    if (c.json != "-")
        std::printf("%s | %llu samples | %.3f M/s | %.4fs compute | %.4fs eval | %.4fs total | %.1f MiB peak footprint\n",
                    modeName(c.mode).UTF8String,total.decisions,sps/1e6,total.train,total.evaluation,
                    finish-begin,double(dev.memory.peakFootprint)/1048576.);
    return 0;
}

int run(int argc, char** argv) {
    double begin = now();
    @autoreleasepool {
        auto c = parse(argc,argv);
        if (c.sweep) return runSweep(c,begin);
        if (!c.resume.empty() && c.mode != Train && c.mode != Evaluate)
            fail("Resume is for training or evaluation");
        return runIndependent(c,begin);
    }
}
} // namespace learners
