// `drive inspect`: pause the parent, fork every command in the lattice, report what happened,
// then let the parent carry on.
#include "drive.hpp"
#include <map>

namespace drive {

int inspect(int argc, char** argv, const std::string& out) {
    uint32_t scene = host::DRIVE_STOPPED_LEAD, seed = 31, lanes = kLanes, horizon = kHorizon;
    DriveConfig cfg = { kHold, host::DRIVE_SCRIPTED };
    std::string from, err;
    bool placed = false;
    for (int i = 3; i < argc; i += 2) {
        const std::string k = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        placed |= k == "--scene" || k == "--seed";
        const auto number = [&](uint32_t low, uint32_t high, uint32_t* to) {
            char* end = nullptr;
            const unsigned long n = std::strtoul(v.c_str(), &end, 10);
            if (v.empty() || *end || n < low || n > high) { err = k + " must be a number from " + std::to_string(low) + " to " + std::to_string(high); return; }
            *to = uint32_t(n);
        };
        if (k == "--scene") {
            uint32_t s = 0;
            while (s < 3 && v != kScenes[s]) ++s;
            if (s == 3) err = "unknown scene '" + v + "'"; else scene = s;
        } else if (k == "--seed") number(0, UINT32_MAX, &seed);
        else if (k == "--futures") number(1, kLanes, &lanes);
        else if (k == "--horizon") number(1, kHorizon, &horizon);
        else if (k == "--hold") number(1, kHorizon, &cfg.hold);
        else if (k == "--controller") {
            if (v != "scripted" && v != "fixed") err = "--controller is scripted or fixed";
            cfg.driver = v == "fixed" ? host::DRIVE_HOLD : host::DRIVE_SCRIPTED;
        } else if (k == "--root") { if (v.empty()) err = "--root needs a file"; else from = v; }
        else if (k != "--out") err = "unknown option " + k;
        if (err.empty() && placed && !from.empty()) err = "--root already fixes the scene and seed";
        if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    }

    Session s;
    Timeline parent;
    futures::Engine fast, traced;
    if (!s.open(&err) || !parent.init(s.ctx.device, s.ctx.queue, s.plugin.lib, &err) || !s.engine(&fast, lanes, 1, horizon, &err) ||
        !s.engine(&traced, lanes, lanes, horizon, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    DriveWorld root;
    if (!from.empty()) {
        if (!load_root(from, &root, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        parent.restore(root);
    } else {
        if (!parent.begin(scene, seed, host::DRIVE_COAST) || !parent.advance(kRootTick)) {
            std::fprintf(stderr, "could not prepare the parent timeline\n");
            return 1;
        }
        root = parent.capture();
    }
    const uint64_t before = futures::digest(&root, sizeof root);

    std::vector<DriveAction> a = lattice();
    a.resize(lanes);
    futures::Request q;
    q.root = &root; q.config = &cfg; q.actions = a.data(); q.candidates = lanes; q.horizon = horizon;
    if (!fast.explore(q, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const double first = fast.timing.wall_ms;
    std::vector<double> warm, gpu;
    for (int i = 0; i < 20; ++i) { if (!fast.explore(q, &err)) return 1; warm.push_back(fast.timing.wall_ms); gpu.push_back(fast.timing.gpu_ms); }
    q.trace = true;
    if (!traced.explore(q, &err) || std::memcmp(traced.results<DriveResult>(), fast.results<DriveResult>(), lanes * sizeof(DriveResult))) {
        std::fprintf(stderr, "the traced batch disagrees with the untraced one %s\n", err.c_str());
        return 1;
    }
    const DriveResult* r = fast.results<DriveResult>();
    const FuturesGroup win = fast.winner;
    const Distinct d = distinct(traced, lanes);

    std::map<std::string, uint32_t> ends;
    std::map<int, uint32_t> impacts;
    uint64_t ticks = 0;
    uint32_t count[4] = {}, stopped = 0;
    for (uint32_t i = 0; i < lanes; ++i) {
        ++count[r[i].event];
        ticks += r[i].steps;
        stopped += r[i].event == host::DRIVE_LIVE && r[i].v < 0.05f;
        if (r[i].event != host::DRIVE_CRASH) continue;
        for (uint32_t k = 1; k < root.actors; ++k) if (root.a[k].id == r[i].hit)
            ++ends[root.a[k].kind == host::DRIVE_PARKED ? "the stopped car" : root.a[k].lane == 0 ? "a car behind, same lane" : "a car in the next lane"];
        ++impacts[int(r[i].impact / 3) * 3];
    }

    // The parent now carries on from where it was paused.
    std::vector<DriveWorld> after;
    const DriveWorld paused = parent.capture();
    const bool intact = futures::digest(&paused, sizeof paused) == before;
    while (after.size() < 120 && (after.empty() || after.back().status == host::DRIVE_LIVE))
        if (!parent.advance(1, &after)) { std::fprintf(stderr, "the parent timeline could not be advanced\n"); return 1; }
    const DriveWorld& last = after.back();

    std::printf("Parent (scripted, coasting): %s after %.2f s, untouched by the search: %s\n", last.status == host::DRIVE_LIVE ? "still driving" : kEvents[last.status], double(after.size()) * DRIVE_DT, intact ? "yes" : "NO");
    std::printf("%u futures over %.2f s, %s driver after a %u-tick command\n", lanes, horizon * DRIVE_DT, cfg.driver == host::DRIVE_HOLD ? "fixed command, no" : "scripted", cfg.hold);
    std::printf("  still driving safely %u (%u of them stopped), reached the goal %u, crashed %u, left the road %u\n", count[0], stopped, count[3], count[1], count[2]);
    for (const auto& [what, n] : ends) std::printf("  hit %s: %u\n", what.c_str(), n);
    std::printf("  impact speed:");
    for (const auto& [low, n] : impacts) std::printf(" %d-%d m/s %u ", low, low + 3, n);
    std::printf("\n  distinct: %zu commands, %zu control sequences, %zu paths (1 cm and 0.1 degrees at every tick)\n", d.requested, d.controls, d.paths);
    const DriveResult& w = r[win.candidate];
    std::printf("Best: #%u, command %.3f %s and %.3f %s -> %s, %.1f m gained, %.2f m closest\n", win.candidate, std::fabs(w.accel), w.accel < 0 ? "brake" : "throttle",
                std::fabs(w.steer), w.steer < 0 ? "right" : "left", kEvents[w.event], w.x - (root.a[0].x + DRIVE_REAR_TO_CENTER * std::cos(root.a[0].yaw)), w.min_clear);
    std::printf("Decision: first %.2f ms, warm median %.2f ms (GPU %.2f ms), %llu live ticks\n", first, percentile(warm, 0.5), percentile(gpu, 0.5), ticks);

    bool saved = save_root(out + "/root.bin", root);
    const auto finish = [&](FILE* f) { const bool whole = !std::ferror(f); saved &= std::fclose(f) == 0 && whole; };
    if (FILE* f = std::fopen((out + "/branches.csv").c_str(), "w")) {
        std::fprintf(f, "id,accel,steer,event,steps,hit,time,x,y,yaw,v,min_clear,impact,effort,score,world\n");
        for (uint32_t i = 0; i < lanes; ++i)
            std::fprintf(f, "%u,%.9g,%.9g,%s,%u,%u,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%08x\n", r[i].id, r[i].accel, r[i].steer, kEvents[r[i].event], r[i].steps, r[i].hit, r[i].time,
                         r[i].x, r[i].y, r[i].yaw, r[i].v, r[i].min_clear, r[i].impact, r[i].effort, r[i].score, r[i].world);
        finish(f);
    } else saved = false;
    if (FILE* f = std::fopen((out + "/summary.json").c_str(), "w")) {
        std::fprintf(f, "{\"scene\":\"%s\",\"seed\":%u,\"root_tick\":%u,\"root_digest\":\"%016llx\",\"parent_intact\":%s,\"futures\":%u,\"horizon\":%u,\"hold\":%u,\"controller\":\"%s\","
                        "\"live\":%u,\"crash\":%u,\"offroad\":%u,\"goal\":%u,\"commands\":%zu,\"control_sequences\":%zu,\"paths\":%zu,\"live_ticks\":%llu,\"chosen\":%u,\"warm_ms\":%.4f,\"gpu_ms\":%.4f}\n",
                     kScenes[root.scene], root.seed, root.tick, before, intact ? "true" : "false", lanes, horizon, cfg.hold, cfg.driver == host::DRIVE_HOLD ? "fixed" : "scripted",
                     count[0], count[1], count[2], count[3], d.requested, d.controls, d.paths, ticks, win.candidate, percentile(warm, 0.5), percentile(gpu, 0.5));
        finish(f);
    } else saved = false;
    after.insert(after.begin(), root);
    const std::string page = out + "/replay.html";
    if (write_replay(page, std::string(kScenes[root.scene]) + ", seed " + std::to_string(root.seed), root, after, traced, cfg, win.candidate, horizon)) std::printf("Replay: %s\n", page.c_str());
    else saved = false;
    if (!saved) std::fprintf(stderr, "could not save every file in %s\n", out.c_str());
    return intact && saved ? 0 : 1;
}

}  // namespace drive
