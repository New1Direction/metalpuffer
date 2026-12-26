// `drive bench`: a short warm benchmark. Configurations are interleaved, so drift and other
// work on the machine reach all of them. Raw samples go to bench.jsonl.
#include "drive.hpp"
#include <dispatch/dispatch.h>

namespace drive {

int bench(const std::string& out) {
    Session s;
    Timeline line;
    futures::Engine e, t;
    std::string err;
    const double cold = futures::now_ms();
    if (!s.open(&err) || !line.init(s.ctx.device, s.ctx.queue, s.plugin.lib, &err) || !s.engine(&e, kLanes, 1, kHorizon, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double ready = futures::now_ms() - cold;
    const size_t engine_bytes = e.allocated();
    if (!s.engine(&t, kLanes, kLanes, kHorizon, &err)) return 1;

    struct Config { uint32_t lanes, horizon; bool trace, fresh; std::vector<double> wall, gpu, verify; uint64_t ticks; };
    std::vector<Config> list;
    for (uint32_t h : { 20u, 60u }) for (uint32_t k : { 1u, 100u, 1000u, 4096u, 10000u }) list.push_back({ k, h, false, false, {}, {}, {}, 0 });
    list.push_back({ kLanes, kHorizon, false, true, {}, {}, {}, 0 });
    list.push_back({ kLanes, kHorizon, true, false, {}, {}, {}, 0 });
    std::vector<DriveWorld> roots;
    for (uint32_t i = 0; i < 20; ++i) {
        if (!line.begin(host::DRIVE_STOPPED_LEAD_TRAFFIC, 31 + i, host::DRIVE_COAST) || !line.advance(kRootTick)) {
            std::fprintf(stderr, "could not prepare benchmark root %u\n", i);
            return 1;
        }
        roots.push_back(line.capture());
    }
    const std::vector<DriveAction> a = lattice();
    const DriveConfig cfg = { kHold, host::DRIVE_SCRIPTED };
    FILE* raw = std::fopen((out + "/bench.jsonl").c_str(), "w");
    if (!raw) return 1;
    const Memory before = memory();
    for (int round = -5; round < 100; ++round) for (size_t c = 0; c < list.size(); ++c) @autoreleasepool {  // five unrecorded warm-up rounds
        Config& k = list[(c + size_t(round + 5)) % list.size()];
        futures::Engine& use = k.trace ? t : e;
        const DriveWorld& w = roots[k.fresh ? size_t(round + 5) % roots.size() : 0];
        // Commands are spread over the lattice, so small batches see the same mix of outcomes.
        std::vector<DriveAction> some(k.lanes);
        for (uint32_t i = 0; i < k.lanes; ++i) some[i] = a[size_t(i) * kLanes / k.lanes];
        futures::Request q;
        q.root = &w; q.config = &cfg; q.actions = some.data(); q.candidates = k.lanes; q.horizon = k.horizon; q.trace = k.trace;
        if (!use.explore(q, &err)) { std::fclose(raw); std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (round < 0) continue;
        uint64_t ticks = 0;
        for (uint32_t i = 0; i < k.lanes; ++i) ticks += use.results<DriveResult>()[i].steps;
        k.wall.push_back(use.timing.wall_ms); k.gpu.push_back(use.timing.gpu_ms); k.verify.push_back(use.timing.verify_ms); k.ticks += ticks;
        std::fprintf(raw, "{\"lanes\":%u,\"horizon\":%u,\"trace\":%d,\"fresh_root\":%d,\"round\":%d,\"threads\":%u,\"live_ticks\":%llu,\"wall_ms\":%.4f,\"gpu_ms\":%.4f,\"encode_ms\":%.4f,\"verify_ms\":%.4f}\n",
                     k.lanes, k.horizon, k.trace, k.fresh, round, use.dispatched, ticks, use.timing.wall_ms, use.timing.gpu_ms, use.timing.encode_ms, use.timing.verify_ms);
    }
    const Memory after = memory();

    std::printf("%s, %u-thread groups, SIMD width %lu. Load and compile %.0f ms.\n", s.ctx.device_name.c_str(), e.group_threads, (unsigned long)e.simd_width(), ready);
    std::printf("%8s %8s  %-12s %9s %9s %9s %9s  %s\n", "futures", "ticks", "", "wall p50", "wall p95", "GPU p50", "check p50", "live ticks/s");
    for (const Config& k : list) {
        double total = 0;
        for (double x : k.wall) total += x;
        std::printf("%8u %8u  %-12s %6.2f ms %6.2f ms %6.2f ms %6.2f ms  %.1f M\n", k.lanes, k.horizon, k.trace ? "with paths" : k.fresh ? "20 roots" : "", percentile(k.wall, 0.5), percentile(k.wall, 0.95),
                    percentile(k.gpu, 0.5), percentile(k.verify, 0.5), double(k.ticks) / total / 1e3);
    }

    // The same transition code, compiled for the CPU, on the same 10,000 futures.
    const DriveWorld* w = &roots[0];
    std::vector<DriveResult> rows(kLanes);
    DriveResult* rp = rows.data();
    const DriveAction* ap = a.data();
    std::vector<double> one, many;
    constexpr int kRuns = 20;
    for (int i = 0; i < kRuns; ++i) {
        double b = futures::now_ms();
        for (uint32_t id = 0; id < kLanes; ++id) rp[id] = cpu_branch(*w, ap[id], cfg, id, kHorizon);
        one.push_back(futures::now_ms() - b);
        b = futures::now_ms();
        dispatch_apply(100, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) { for (uint32_t id = uint32_t(c) * 100; id < (c + 1) * 100; ++id) rp[id] = cpu_branch(*w, ap[id], cfg, id, kHorizon); });
        many.push_back(futures::now_ms() - b);
        std::fprintf(raw, "{\"cpu\":1,\"lanes\":%u,\"horizon\":%u,\"round\":%d,\"one_core_ms\":%.4f,\"all_cores_ms\":%.4f}\n", kLanes, kHorizon, i, one.back(), many.back());
    }
    const bool whole = !std::ferror(raw);
    if (std::fclose(raw) != 0 || !whole) { std::fprintf(stderr, "could not save the raw samples in %s\n", out.c_str()); return 1; }
    futures::Request q;
    q.root = w; q.config = &cfg; q.actions = ap; q.candidates = kLanes; q.horizon = kHorizon;
    uint32_t differ = 0;
    if (!e.explore(q, &err)) return 1;
    for (uint32_t i = 0; i < kLanes; ++i) differ += rows[i].event != e.results<DriveResult>()[i].event || rows[i].steps != e.results<DriveResult>()[i].steps;
    std::printf("CPU, same code and futures, medians of %d runs without ranking or checks: one core %.1f ms, all cores %.1f ms. %u outcomes differ from the GPU.\n", kRuns, percentile(one, 0.5), percentile(many, 0.5), differ);
    std::printf("Memory: engine buffers %.2f MB, with paths %.2f MB, process %.1f MB (peak %.1f MB), swap change %+.1f MB\n", double(engine_bytes) / 1048576, double(t.allocated()) / 1048576, after.footprint_mb, after.peak_mb, after.swap_mb - before.swap_mb);
    return 0;
}

}  // namespace drive
