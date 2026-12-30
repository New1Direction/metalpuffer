// Everything `make drive-test` proves on the GPU. Each check states what it found, and a
// failure names the first branch that disagrees.
#include "drive.hpp"
#include <cstdarg>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <map>
#include <numeric>

namespace drive {
namespace {

constexpr double kTolPos = 0.01, kTolSpeed = 0.01, kTolYaw = 0.001;  // fixed before the first run
constexpr double kTolClear = 0.001, kTolTime = 0.001, kTolScore = 2;

struct Report {
    int failed = 0;
    bool quiet = false;
    bool operator()(bool ok, const char* fmt, ...) __attribute__((format(printf, 3, 4))) {
        if (!ok) ++failed;
        if (quiet) return ok;
        va_list a;
        va_start(a, fmt);
        std::printf("%s  ", ok ? "PASS" : "FAIL");
        std::vprintf(fmt, a);
        std::printf("\n");
        va_end(a);
        return ok;
    }
};

struct Bench {  // one library under test, with the engines and timeline built from it
    Session& s;
    futures::Engine big, small, fix;
    Timeline line;
    id<MTLLibrary> code = nil;
    std::string err;
    explicit Bench(Session& session) : s(session) {}
    bool init(id<MTLLibrary> lib = nil) {
        code = lib ? lib : s.plugin.lib;
        return s.engine(&big, kLanes + 1, kLanes, kHorizon, &err, lib) && s.engine(&small, kLanes, 1, kHorizon, &err, lib) &&
               s.fixture(&fix, &err, lib) && line.init(s.ctx.device, s.ctx.queue, lib ? lib : s.plugin.lib, &err);
    }
    DriveWorld root(uint32_t scene, uint32_t seed, uint32_t driver = host::DRIVE_COAST, uint32_t tick = kRootTick) {
        if (!line.begin(scene, seed, driver) || !line.advance(tick)) {
            std::fprintf(stderr, "FAIL  could not prepare the parent timeline\n");
            std::exit(EXIT_FAILURE);
        }
        return line.capture();
    }
    bool go(futures::Engine& e, const DriveWorld& w, const std::vector<DriveAction>& a, DriveConfig c, uint32_t horizon, bool trace = false,
            const std::vector<uint32_t>* ids = nullptr, bool exact = false) {
        futures::Request q;
        q.root = &w; q.config = &c; q.actions = a.data(); q.candidates = uint32_t(a.size()); q.horizon = horizon; q.trace = trace;
        q.exact_grid = exact;
        if (ids) { q.ids = ids->data(); q.count = uint32_t(ids->size()); }
        return e.explore(q, &err);
    }
    DriveResult one(const DriveWorld& w, DriveAction a, uint32_t driver = host::DRIVE_HOLD, uint32_t horizon = kHorizon) {
        const std::vector<DriveAction> v{ a };
        return go(small, w, v, { kHold, driver }, horizon) ? small.results<DriveResult>()[0] : DriveResult{};
    }
};

DriveWorld wide_road(DriveWorld w) {  // 200 lanes with the ego in the middle, so nothing leaves the road
    w.lanes = 200;
    w.goal_x = 1e6f;
    for (uint32_t i = 0; i < w.actors; ++i) { w.a[i].y += 350.0f; w.a[i].lane += 100; }
    return w;
}

DriveActor body(uint32_t id, float cx, float cy, float yaw, float v) {
    DriveActor a{};
    a.x = cx - DRIVE_REAR_TO_CENTER * std::cos(yaw); a.y = cy - DRIVE_REAR_TO_CENTER * std::sin(yaw);
    a.yaw = yaw; a.v = v; a.v_des = 1; a.headway = 1; a.id = id; a.kind = host::DRIVE_PARKED;  // no driver: keeps its speed
    return a;
}

bool fixture(Bench& b, Report& ok, const std::string& out) {
    const std::vector<DriveAction> none(kLanes);
    const FixtureRoot root;
    bool good = true;
    for (uint32_t plan = 0; plan < 2; ++plan) {
        futures::Request q;
        q.root = &root; q.config = &plan; q.actions = none.data(); q.horizon = kHorizon;
        q.candidates = plan ? 100 : kLanes; q.scenarios = plan ? 100 : 1;
        const char* mode = plan ? "plan" : "inspect";
        if (!ok(b.fix.explore(q, &b.err), "oracle %s ran on the GPU", mode)) return false;
        const FixtureRow* r = b.fix.results<FixtureRow>();
        int64_t steps = 0, hits = 0, ego = 0, lead = 0, gap = 0;
        FILE* f = out.empty() ? nullptr : std::fopen((out + "/fixture-" + mode + ".csv").c_str(), "w");
        if (f) std::fprintf(f, "id,candidate,scenario,steps,hit,ego_x,lead_x,ego_v,lead_v,min_gap\n");
        for (uint32_t i = 0; i < kLanes; ++i) {
            const FixtureRow& x = r[i];
            steps += x.steps; hits += x.hit; ego += x.ego_x; lead += x.lead_x; gap += x.min_gap;
            if (f) std::fprintf(f, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", x.id, x.candidate, x.scenario, x.steps, x.hit, x.ego_x, x.lead_x, x.ego_v, x.lead_v, x.min_gap);
        }
        if (f) std::fclose(f);
        const auto& w = b.fix.winner;
        char line[320];
        std::snprintf(line, sizeof line, "%s n=%u steps=%lld hits=%lld survived=%lld sum_ego_x=%lld sum_lead_x=%lld sum_min_gap=%lld winner=%u winner_hits=%u winner_progress=%lld",
                      mode, kLanes, steps, hits, kLanes - hits, ego, lead, gap, w.candidate, w.failures, (long long)w.score);
        if (FILE* t = out.empty() ? nullptr : std::fopen((out + "/fixture-" + mode + ".txt").c_str(), "w")) { std::fprintf(t, "%s\n", line); std::fclose(t); }
        const int64_t want[2][5] = { { 425335, 7034, 2179941214, 74702376, 5467 }, { 385466, 7534, 2299842140, 73342400, 9 } };
        good &= ok(steps == want[plan][0] && hits == want[plan][1] && ego == want[plan][2] && gap == want[plan][3] && w.candidate == want[plan][4],
                   "oracle %s totals and GPU-chosen winner %u match the published table", mode, w.candidate);
    }
    return good;
}

void layout(Bench& b, Report& ok) {
    id<MTLFunction> f = [b.s.plugin.lib newFunctionWithName:@"drive_layout"];
    id<MTLComputePipelineState> p = [b.s.ctx.device newComputePipelineStateWithFunction:f error:nil];
    id<MTLBuffer> o = [b.s.ctx.device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [b.s.ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:o offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    const auto* n = static_cast<const uint32_t*>(o.contents);
    ok(n[0] == sizeof(DriveWorld) && n[1] == sizeof(DriveResult) && n[2] == sizeof(DriveTrace) && n[3] == b.s.plugin.env_spec.state_bytes &&
       n[4] == sizeof(FuturesGroup) && n[5] == sizeof(FixtureRow) && n[6] == sizeof(DriveAction) && n[7] == sizeof(DriveActor),
       "Metal and host agree on every struct size (world %u bytes, trainer state %u bytes)", n[0], n[3]);
}

void physics(Bench& b, Report& ok) {
    using namespace host;
    const DriveWorld lead = b.root(DRIVE_STOPPED_LEAD, 31);
    const float centre = lead.a[0].x + DRIVE_REAR_TO_CENTER, gap = lead.a[1].x + DRIVE_REAR_TO_CENTER - centre - 4.5f;
    ok(std::fabs(centre) < 1e-4f && std::fabs(gap - 12) < 1e-4f && lead.a[0].v == 12.0f, "the fork point is 12 m from the parked car at 12 m/s (centre %.6f m, gap %.6f m)", centre, gap);
    DriveResult r = b.one(lead, { 0, 0 });
    ok(r.event == DRIVE_CRASH && r.steps == 20 && std::fabs(r.time - 1) < 1e-3f && std::fabs(r.impact - 12) < 1e-3f, "coasting hits it at %.4f s, tick %u, %.3f m/s", r.time, r.steps, r.impact);
    r = b.one(lead, { -1, 0 });
    ok(r.event == DRIVE_LIVE && r.v == 0 && std::fabs(r.x - centre - 9) < 1e-3f && std::fabs(r.min_clear - 3) < 1e-3f, "full braking stops in %.4f m with %.4f m left (theory 9 and 3)", r.x - centre, r.min_clear);

    const DriveWorld open = wide_road(b.root(DRIVE_OPEN, 31));
    const std::vector<DriveAction> turns{ { 0, 1 }, { 0, -1 } };
    if (ok(b.go(b.big, open, turns, { kHold, DRIVE_HOLD }, kHorizon, true), "steady turns ran")) {
        const DriveTrace *l = b.big.path<DriveTrace>(0), *q = b.big.path<DriveTrace>(1);
        const double rate = (l[60].yaw - l[10].yaw) / (50 * DRIVE_DT), radius = 12 / rate, theory = DRIVE_WHEELBASE / std::tan(l[60].steer);
        // The body centre circles at sqrt(R^2 + 1.35^2). Three samples fix the circle.
        const auto circum = [&](int i, int j, int k) {
            const double ax = l[j].x - l[i].x, ay = l[j].y - l[i].y, bx = l[k].x - l[i].x, by = l[k].y - l[i].y;
            const double cx = l[k].x - l[j].x, cy = l[k].y - l[j].y;
            return std::hypot(ax, ay) * std::hypot(bx, by) * std::hypot(cx, cy) / (2 * std::fabs(ax * by - ay * bx));
        };
        const double swept = circum(10, 35, 60);
        ok(std::fabs(radius - theory) < 0.01 && std::fabs(theory - 24) < 0.01 && std::fabs(swept - std::hypot(24, 1.35)) < 0.02,
           "a steady turn holds radius %.3f m (theory L/tan(wheel) = %.3f), body centre %.3f m (theory %.3f)", radius, theory, swept, std::hypot(24, 1.35));
        double worst = 0;
        for (int i = 0; i <= 60; ++i) worst = std::max({ worst, std::fabs(double(l[i].x - q[i].x)), std::fabs(double(l[i].y + q[i].y) - 700), std::fabs(double(l[i].yaw + q[i].yaw)) });
        ok(worst < 1e-3, "left and right turns mirror each other within %.1e m", worst);
    }

    DriveWorld w = open;  // a car crossing at 300 m/s covers 15 m in one tick
    w.actors = 2;
    const float ex = open.a[0].x + DRIVE_REAR_TO_CENTER;
    const auto cross = [&](float dx) { w.a[1] = body(1, ex + 0.3f + dx, 350 - 7.5f, float(M_PI / 2), 300); return b.one(w, { 0, 0 }, DRIVE_HOLD, 1); };
    r = cross(0);
    ok(r.event == DRIVE_CRASH && r.time < DRIVE_DT, "two cars that cross entirely between ticks are caught at %.4f s", r.time);
    // Our front slides behind a car crossing at the same speed. The gap goes 0.35, 0.05, 0.35 m within one tick.
    w.a[1] = body(1, ex + 3.5f, 350 + 2.9f, float(M_PI / 2), 12);
    r = b.one(w, { 0, 0 }, DRIVE_HOLD, 1);
    RefResult near;
    drive_ref_f64(&w, { 0, 0 }, { kHold, DRIVE_HOLD }, 1, &near, nullptr);
    ok(r.event == DRIVE_LIVE && std::fabs(r.min_clear - 0.05) < 1e-3 && std::fabs(near.min_clear - 0.05) < 1e-3,
       "a near miss between ticks is measured at its closest, %.4f m (reference %.4f, theory 0.05)", r.min_clear, near.min_clear);
    // The search for that closest point, against brute force on random passes of turning, braking cars.
    uint64_t state = 5;
    const auto draw = [&](float low, float high) { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return low + (high - low) * float(state >> 40) / 16777216.0f; };
    double off = 0;
    uint32_t dips = 0, passes = 0;
    for (int i = 0; i < 40000; ++i) {
        DriveActor e = body(0, 0, 0, draw(-0.6f, 0.6f), draw(0, 25)), o = body(1, draw(-6, 6), draw(-4, 4), draw(-3.1f, 3.1f), draw(0, 25));
        for (DriveActor* c : { &e, &o }) { c->accel = draw(-8, 3); c->steer = draw(-1, 1) * drive_steer_limit(c->v); }
        const float ke = drive_curvature(e), ko = drive_curvature(o), end = i % 4 ? 1.0f : draw(0.05f, 1), last = drive_gap_at(e, ke, o, ko, end);
        double low = last;
        for (int k = 0; k <= 200; ++k) low = std::min(low, double(drive_gap_at(e, ke, o, ko, end * float(k) / 200)));
        if (low <= 0) continue;  // a contact, which the sweep handles
        dips += low < std::min(double(last), double(drive_gap_at(e, ke, o, ko, 0))) - 1e-3;
        const double miss = drive_nearest(e, ke, o, ko, end, last, last) - low;
        ++passes;
        off = std::max(off, miss);
    }
    ok(dips > 500 && off < 1e-4, "the closest point of %u random passes, %u of them between ticks, is within %.2f mm of brute force", passes, dips, off * 1e3);
    r = cross(-4.0f);
    ok(r.event == DRIVE_LIVE, "the same crossing 4 m behind the car is a miss");
    const auto beside = [&](float side) { w.a[1] = body(1, ex + 10, 350 + 1.8f + side, 0, 0); return b.one(w, { 0, 0 }).event; };
    ok(beside(0.0f) == DRIVE_CRASH && beside(-0.01f) == DRIVE_CRASH && beside(0.01f) == DRIVE_LIVE, "passing side to side: touching and 1 cm overlap are contact, 1 cm apart is not");
    w.a[1] = body(1, ex + 12, 350 + 2.6f, 0.6f, 0);
    r = b.one(w, { 0, 0 });
    RefResult t;
    drive_ref_f64(&w, { 0, 0 }, { kHold, DRIVE_HOLD }, kHorizon, &t, nullptr);
    ok(r.event == DRIVE_CRASH && t.event == DRIVE_CRASH && std::fabs(r.time - t.time) < 1e-3, "an angled corner contact at %.4f s (double-precision reference %.4f s)", r.time, t.time);
    w.a[1] = body(1, ex + 2, 350, 0, 0);
    r = b.one(w, { 0, 0 });
    ok(r.event == DRIVE_CRASH && r.steps == 0, "a root that already overlaps reports contact at step 0");
    w = lead;
    w.goal_x = 12.0f;
    ok(b.one(w, { 0, 0 }).event == DRIVE_CRASH, "reaching the goal at the moment of contact counts as a crash");
}

void doomed(Bench& b, Report& ok) {
    DriveWorld w = b.root(host::DRIVE_STOPPED_LEAD, 31);
    w.a[1].x -= 9.0f;  // 3 m gap at 12 m/s
    const auto a = lattice();
    if (!ok(b.go(b.small, w, a, { kHold, host::DRIVE_SCRIPTED }, kHorizon), "an unavoidable crash ran")) return;
    uint32_t bad = 0;
    for (uint32_t i = 0; i < kLanes; ++i) bad += b.small.results<DriveResult>()[i].event == host::DRIVE_CRASH;
    ok(bad == kLanes && b.small.winner.failures == 1, "with a 3 m gap all %u futures crash, and the chosen one is still marked as failing", bad);
}

struct Parity { uint32_t odd = 0, tied = 0; double pos = 0, speed = 0, yaw = 0, clear = 0, score = 0, nudge = 0; };

// True when every compared field is within tolerance. The largest differences are kept.
bool agrees(const DriveResult& g, const RefResult& r, Parity* p = nullptr) {
    const double d = std::hypot(g.x - r.x, g.y - r.y), v = std::fabs(g.v - r.v), yaw = std::fabs(std::remainder(g.yaw - r.yaw, 2 * M_PI));
    const double clear = std::fabs(g.min_clear - r.min_clear), score = std::fabs(g.score - 1000 * r.score);
    const bool same = g.event == r.event && g.steps == r.steps && g.hit == r.hit && d <= kTolPos && v <= kTolSpeed && yaw <= kTolYaw && clear <= kTolClear &&
                      score <= kTolScore && std::fabs(g.time - r.time) <= kTolTime && std::fabs(g.impact - r.impact) <= kTolSpeed;
    if (same && p) {
        p->pos = std::max(p->pos, d); p->speed = std::max(p->speed, v); p->yaw = std::max(p->yaw, yaw);
        p->clear = std::max(p->clear, clear); p->score = std::max(p->score, score);
    }
    return same;
}

// Rounding can tip a decision that is almost exactly balanced. That is accepted only when double
// precision gives the GPU's whole answer after our car starts a few micrometres, or micrometres
// per second, away. Returns the smallest such nudge, or -1 when none explains the difference.
double explained(const DriveWorld& w, DriveAction a, DriveConfig cfg, const DriveResult& g) {
    for (float size : { 0.0f, 2.5e-7f, 5e-7f, 1e-6f, 2e-6f, 5e-6f, 1e-5f, 2e-5f }) for (float d : { size, -size }) for (int field = 0; field < 3; ++field) {
        DriveWorld n = w;
        (field == 0 ? n.a[0].x : field == 1 ? n.a[0].y : n.a[0].v) += d;
        RefResult r;
        drive_ref_f64(&n, a, cfg, kHorizon, &r, nullptr);
        if (agrees(g, r)) return size;
    }
    return -1;
}

Parity compare(const DriveWorld& w, const DriveResult* g, const std::vector<DriveAction>& a, DriveConfig cfg, bool wide, const char* tag, bool say) {
    // The deliberate-bug runs ask for the same reference batches, so they are kept.
    static std::map<uint64_t, std::vector<RefResult>> kept;
    const uint64_t key = futures::digest(&w, sizeof w) ^ (uint64_t(cfg.driver * 2 + wide + 1) * 0x9e3779b97f4a7c15ULL);
    const auto fn = wide ? drive_ref_f64 : drive_ref_f32;
    std::vector<RefResult>& r = kept[key];
    if (r.empty()) {
        r.resize(a.size());
        RefResult* rp = r.data();
        const DriveAction* ap = a.data();
        const DriveWorld* wp = &w;
        dispatch_apply(a.size() / 100, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t c) {
            for (size_t i = c * 100; i < (c + 1) * 100; ++i) fn(wp, ap[i], cfg, kHorizon, &rp[i], nullptr);
        });
    }
    Parity p;
    for (size_t i = 0; i < a.size(); ++i) {
        if (agrees(g[i], r[i], &p)) continue;
        if (++p.odd > a.size() / 1000) break;  // far too many to be rounding
        const double nudge = explained(w, a[i], cfg, g[i]);
        if (nudge >= 0) { ++p.tied; p.nudge = std::max(p.nudge, nudge); }
        if (say) std::printf("      %s id %zu (%.4f, %.4f): GPU %s step %u hit %u at (%.4f, %.4f) impact %.3f clear %.4f, reference %s step %u hit %u at (%.4f, %.4f) impact %.3f clear %.4f, %s %.2g\n",
                             tag, i, a[i].accel, a[i].steer, kEvents[g[i].event], g[i].steps, g[i].hit, g[i].x, g[i].y, g[i].impact, g[i].min_clear,
                             kEvents[r[i].event], r[i].steps, r[i].hit, r[i].x, r[i].y, r[i].impact, r[i].min_clear, nudge < 0 ? "NOT EXPLAINED" : "same as the GPU after a nudge of", std::max(nudge, 0.0));
    }
    return p;
}

// The choice made again on the host from the rows alone: no failure first, then score, then the lower ID.
uint32_t best_row(const DriveResult* r, uint32_t n) {
    const auto failed = [&](uint32_t i) { return r[i].event == host::DRIVE_CRASH || r[i].event == host::DRIVE_OFFROAD; };
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) if (failed(i) != failed(best) ? failed(best) : r[i].score > r[best].score) best = i;
    return best;
}

void parity(Bench& b, Report& ok, const std::vector<uint32_t>& seeds) {
    const auto a = lattice();
    uint32_t picks = 0, batches = 0;
    for (uint32_t scene = 0; scene < 3; ++scene) for (uint32_t driver = 0; driver < 2; ++driver) for (int wide = 1; wide >= 0; --wide) {
        Parity sum;
        uint32_t lanes = 0;
        for (uint32_t seed : seeds) {
            if (scene != host::DRIVE_STOPPED_LEAD_TRAFFIC && seed != seeds[0]) continue;  // the seed only moves traffic
            const DriveWorld w = b.root(scene, seed);
            const DriveConfig c = { kHold, driver };
            if (!b.go(b.small, w, a, c, kHorizon)) { ok(false, "parity batch: %s", b.err.c_str()); return; }
            const DriveResult* rows = b.small.results<DriveResult>();
            const Parity p = compare(w, rows, a, c, wide, kScenes[scene], !ok.quiet);
            picks += b.small.winner.candidate == best_row(rows, kLanes) && b.small.winner.score == rows[b.small.winner.candidate].score;
            ++batches;
            sum.odd += p.odd; sum.tied += p.tied; sum.nudge = std::max(sum.nudge, p.nudge); lanes += kLanes;
            sum.pos = std::max(sum.pos, p.pos); sum.speed = std::max(sum.speed, p.speed); sum.yaw = std::max(sum.yaw, p.yaw);
            sum.clear = std::max(sum.clear, p.clear); sum.score = std::max(sum.score, p.score);
        }
        char ties[96] = "";
        if (sum.tied) std::snprintf(ties, sizeof ties, " (%u more agree once the start moves by %.1g)", sum.tied, sum.nudge);
        ok(sum.odd == sum.tied && sum.tied <= lanes / 10000, "%-20s %-8s against %s CPU: %u of %u agree, worst %.1e m, %.1e m/s, %.1e rad, clearance %.1e m, score %.0f/1000%s", kScenes[scene], driver ? "scripted" : "fixed",
           wide ? "double" : "single", lanes - sum.odd, lanes, sum.pos, sum.speed, sum.yaw, sum.clear, sum.score, ties);
    }
    ok(picks == batches, "the GPU's pick is the best row in %u of %u driving batches, recomputed on the host", picks, batches);
}

void fanout(Bench& b, Report& ok) {
    const DriveWorld w = b.root(host::DRIVE_STOPPED_LEAD_TRAFFIC, 31), other = b.root(host::DRIVE_STOPPED_LEAD_TRAFFIC, 77, host::DRIVE_WANDER, 25);
    const auto a = lattice();
    const DriveConfig c = { kHold, host::DRIVE_SCRIPTED };
    if (!ok(b.go(b.big, w, a, c, kHorizon, true), "10,000 traced futures ran in one dispatch of %u threads", b.big.dispatched)) return;
    ok(b.big.path<DriveTrace>(kLanes - 1) && !b.big.path<DriveTrace>(kLanes),
       "traces end at the last requested slot");
    const std::vector<DriveResult> full(b.big.results<DriveResult>(), b.big.results<DriveResult>() + kLanes);
    const uint64_t paths = futures::digest(b.big.path<DriveTrace>(0), b.big.trace_bytes());
    const FuturesGroup win = b.big.winner;
    const auto same = [&](const DriveResult* r, uint32_t n) { return r && !std::memcmp(r, full.data(), n * sizeof(DriveResult)); };

    bool good = b.go(b.big, w, a, c, kHorizon, true) && same(b.big.results<DriveResult>(), kLanes);
    ok(good && futures::digest(b.big.path<DriveTrace>(0), b.big.trace_bytes()) == paths && !std::memcmp(&win, &b.big.winner, sizeof win), "a second run is byte-identical, including every path");
    ok(b.go(b.small, w, a, c, kHorizon, false, nullptr, true) && b.small.dispatched == kLanes && same(b.small.results<DriveResult>(), kLanes), "an exact 10,000-thread grid gives the same bytes as padded groups");

    std::vector<uint32_t> ids(kLanes);
    std::iota(ids.begin(), ids.end(), 0u);
    uint64_t state = 99;
    for (uint32_t i = kLanes - 1; i > 0; --i) { state = state * 6364136223846793005ULL + 1442695040888963407ULL; std::swap(ids[i], ids[(state >> 33) % (i + 1)]); }
    ok(b.go(b.small, w, a, c, kHorizon, false, &ids) && same(b.small.results<DriveResult>(), kLanes), "shuffling which thread runs which ID changes nothing");

    bool each = true;
    for (uint32_t id : { 0u, win.candidate, 4999u, 9999u }) {
        const std::vector<uint32_t> single{ id };
        each &= b.go(b.small, w, a, c, kHorizon, true, &single) && !std::memcmp(&b.small.results<DriveResult>()[id], &full[id], sizeof(DriveResult));
        each &= b.small.path<DriveTrace>(0) && !b.small.path<DriveTrace>(1);
        const DriveTrace last = each ? b.small.path<DriveTrace>(0)[full[id].steps] : DriveTrace{};
        each &= last.x == full[id].x && last.y == full[id].y && last.yaw == full[id].yaw;
    }
    ok(each, "a branch rebuilt alone from the root and its ID equals its row in the batch");
    const auto* bytes = reinterpret_cast<const uint8_t*>(b.small.results<DriveResult>());
    bool blank = bytes && b.small.winner.candidate == UINT32_MAX;
    for (size_t i = 0; blank && i < 9999 * sizeof(DriveResult); ++i) blank = bytes[i] == 0xA5;
    ok(blank, "a run of one ID names no winner and leaves nothing from the last search in the other rows");

    std::vector<DriveAction> twins = a;
    twins[37] = twins[9990] = a[win.candidate];
    ok(win.candidate > 37 && b.go(b.small, w, twins, c, kHorizon) && b.small.winner.candidate == 37 && b.small.winner.score == win.score, "three equally good futures resolve to the lowest ID");

    good = true;
    for (uint32_t k : { 1u, 31u, 32u, 33u, 255u, 256u, 257u, 9999u, 10000u, 10001u }) {
        std::vector<DriveAction> n(a.begin(), a.begin() + std::min(k, kLanes));
        if (k > kLanes) n.push_back({ 0.123f, 0.456f });
        good &= b.go(b.big, w, n, c, kHorizon) && same(b.big.results<DriveResult>(), std::min(k, kLanes));
    }
    ok(good, "K = 1, 31, 32, 33, 255, 256, 257, 9,999, 10,000 and 10,001 agree on every shared ID");

    good = true;
    uint32_t frozen = 0;
    for (uint32_t h : { 1u, 2u, 30u }) {
        good &= b.go(b.small, w, a, c, h);
        for (uint32_t i = 0; good && i < kLanes; ++i) {
            const DriveResult r = b.small.results<DriveResult>()[i];
            if (full[i].steps > h) { good &= r.steps == h && r.event == host::DRIVE_LIVE; continue; }
            if (full[i].event != host::DRIVE_LIVE) { good &= !std::memcmp(&r, &full[i], sizeof r); ++frozen; }
        }
    }
    ok(good && frozen > 0, "horizons 1, 2, 30 and 60 agree, and %u ended branches stay frozen", frozen);

    bool changed = b.go(b.small, other, a, c, kHorizon) && !same(b.small.results<DriveResult>(), kLanes);
    ok(changed && b.go(b.small, w, a, c, kHorizon) && same(b.small.results<DriveResult>(), kLanes), "a search from an unrelated root leaves nothing behind in the buffers");

    DriveWorld mixed = w;  // the same vehicles stored in another order
    std::reverse(mixed.a + 1, mixed.a + mixed.actors);
    ok(b.go(b.small, mixed, a, c, kHorizon) && same(b.small.results<DriveResult>(), kLanes), "reordering the vehicle array changes nothing");

    // The held commands are the ones that leave the road.
    const DriveWorld lead = b.root(host::DRIVE_STOPPED_LEAD, 31);
    uint32_t left = 0, right = 0;
    std::vector<DriveAction> lost;
    double worst = 0;
    good = b.go(b.small, lead, a, { kHold, host::DRIVE_HOLD }, kHorizon);
    for (uint32_t i = 0; good && i < kLanes; ++i) {
        const DriveResult r = b.small.results<DriveResult>()[i];
        if (r.event != host::DRIVE_OFFROAD) continue;
        const double reach = DRIVE_HALF_LENGTH * std::fabs(std::sin(r.yaw)) + DRIVE_HALF_WIDTH * std::fabs(std::cos(r.yaw));
        const double top = DRIVE_LANE + DRIVE_EDGE, over = std::max(r.y + reach - top, -DRIVE_EDGE - (r.y - reach));
        ++(r.y > DRIVE_LANE / 2 ? left : right);
        lost.push_back(a[i]);
        worst = std::max(worst, std::fabs(over));
        good &= r.y > -DRIVE_EDGE && r.y < top;
    }
    ok(good && left > 1000 && right > 1000 && worst < 1e-3, "%u futures leave the road on the left and %u on the right, each stopped with a corner within %.1e m of the edge", left, right, worst);
    good = good && b.go(b.small, lead, lost, { kHold, host::DRIVE_HOLD }, kHorizon);
    ok(good && b.small.winner.failures == 1 && b.small.winner.candidate == best_row(b.small.results<DriveResult>(), uint32_t(lost.size())),
       "when all %zu futures leave the road, the chosen one is still marked as failing", lost.size());
}

bool parent(Bench& b, Report& ok) {
    const auto a = lattice();
    bool all = true;
    for (uint32_t driver : { host::DRIVE_COAST, host::DRIVE_WANDER }) {
        const uint32_t scene = host::DRIVE_STOPPED_LEAD_TRAFFIC, seed = 31, ticks = 160;
        std::vector<DriveWorld> clean, busy;
        if (!b.line.begin(scene, seed, driver) || !b.line.advance(ticks, &clean, true) ||
            !b.line.begin(scene, seed, driver)) return ok(false, "could not prepare the comparison timelines");
        uint32_t searches = 0;
        bool still = true;
        for (uint32_t t = 0; t < ticks; ++t) {
            if (t % 8 == 0) {
                const DriveWorld before = b.line.capture();
                still &= b.go(b.small, before, a, { kHold, t % 16 ? host::DRIVE_HOLD : host::DRIVE_SCRIPTED }, kHorizon);
                const DriveWorld after = b.line.capture();
                still &= !std::memcmp(&before, &after, sizeof before);
                ++searches;
            }
            if (t % 40 == 20) {  // wander off along the timeline, then come back
                const DriveWorld mark = b.line.capture();
                if (!b.line.advance(17, nullptr, true)) return ok(false, "could not advance before rewinding");
                b.line.restore(mark);
            }
            if (!b.line.advance(1, &busy, true)) return ok(false, "could not advance the interrupted timeline");
        }
        uint32_t resets = 0, crash = 0;
        for (const auto& w : clean) resets = std::max(resets, w.episode);
        for (uint32_t t = 0; t < ticks && !crash; ++t) if (clean[t].status == host::DRIVE_CRASH) crash = t + 1;
        const bool same = clean.size() == busy.size() && !std::memcmp(clean.data(), busy.data(), clean.size() * sizeof(DriveWorld));
        all &= ok(same && still && resets > 0, "%s parent: %u searches (%u futures) and 4 rewinds later, all %u ticks match an untouched run byte for byte, through the crash at tick %u and %u reset%s",
                  driver ? "wandering" : "coasting", searches, searches * kLanes, ticks, crash, resets, resets == 1 ? "" : "s");
        if (driver != host::DRIVE_COAST) continue;
        // The branch that keeps coasting must be the parent's own future.
        const DriveWorld root = clean[kRootTick - 1];
        const std::vector<DriveAction> coast{ { 0, 0 } };
        bool match = b.go(b.big, root, coast, { kHold, host::DRIVE_HOLD }, kHorizon, true);
        const DriveResult r = match ? b.big.results<DriveResult>()[0] : DriveResult{};
        for (uint32_t t = 1; match && t <= r.steps; ++t) {
            const DriveActor& e = clean[kRootTick - 1 + t].a[0];
            const DriveTrace p = b.big.path<DriveTrace>(0)[t];
            match &= p.yaw == e.yaw && p.v == e.v && p.x == e.x + DRIVE_REAR_TO_CENTER * std::cos(e.yaw) && p.steer == e.steer;
        }
        match &= crash && r.world == host::drive_fingerprint(clean[crash - 1]);
        all &= ok(match && r.event == host::DRIVE_CRASH && kRootTick + r.steps == crash, "the coasting branch reproduces the parent's next %u ticks exactly, crashes on the same tick, and leaves all %u vehicles in the same state", r.steps, root.actors);
    }
    return all;
}

void refusals(Bench& b, Report& ok, const std::string& out) {
    const DriveWorld w = b.root(host::DRIVE_STOPPED_LEAD_TRAFFIC, 31, host::DRIVE_WANDER);
    const std::string path = out + "/root.bin";
    DriveWorld back;
    std::string err;
    if (!ok(save_root(path, w) && load_root(path, &back, &err) && !std::memcmp(&w, &back, sizeof w), "a saved root loads back byte for byte")) return;
    NSMutableData* d = [NSMutableData dataWithContentsOfFile:@(path.c_str())];
    if (!ok(d.length >= 300, "the saved root is readable for damage checks")) return;
    static_cast<uint8_t*>(d.mutableBytes)[200] ^= 1;
    const std::string broken = out + "/root-damaged.bin";
    [d writeToFile:@(broken.c_str()) atomically:YES];
    ok(!load_root(broken, &back, &err) && err == "root file is damaged", "one flipped bit in a root is refused: %s", err.c_str());
    const std::string cut = out + "/root-short.bin";
    [[d subdataWithRange:NSMakeRange(0, 300)] writeToFile:@(cut.c_str()) atomically:YES];
    ok(!load_root(cut, &back, &err) && err == "not a Drive root file", "a truncated root is refused: %s", err.c_str());
    DriveWorld nan = w;
    nan.a[2].v = NAN;
    ok(!check_world(nan, &err) && err == "root contains a value that is not finite", "a root holding NaN is refused: %s", err.c_str());
    DriveWorld broad = w;
    broad.lanes = 4000000000u;
    ok(!check_world(broad, &err) && err == "root has an invalid scene", "a root with four billion lanes is refused: %s", err.c_str());
    std::vector<DriveAction> many(kLanes + 2);
    const DriveConfig c = { kHold, host::DRIVE_HOLD };
    const bool k = b.go(b.big, w, many, c, kHorizon), h = b.go(b.big, w, lattice(), c, kHorizon + 1), z = b.go(b.big, w, lattice(), c, 0);
    ok(!k && !h && !z && !b.big.results<DriveResult>() && b.big.winner.candidate == UINT32_MAX, "too many lanes, too long a horizon and a zero horizon are refused, and leave no result or winner to read");
}

void leaks(Bench& b, Report& ok) {
    const DriveWorld w = b.root(host::DRIVE_STOPPED_LEAD_TRAFFIC, 31);
    const auto a = lattice();
    bool good = b.go(b.small, w, a, { kHold, host::DRIVE_SCRIPTED }, kHorizon);
    if (!good) { ok(false, "could not run the initial restore check"); return; }
    const uint64_t first = futures::digest(b.small.results<DriveResult>(), kLanes * sizeof(DriveResult));
    const size_t gpu = b.s.ctx.device.currentAllocatedSize;
    const double before = memory().footprint_mb;
    for (int i = 0; i < 100 && good; ++i) @autoreleasepool {
        b.line.restore(w);
        good = b.go(b.small, b.line.capture(), a, { kHold, host::DRIVE_SCRIPTED }, kHorizon) && futures::digest(b.small.results<DriveResult>(), kLanes * sizeof(DriveResult)) == first;
    }
    const double grew = memory().footprint_mb - before;
    ok(good && b.s.ctx.device.currentAllocatedSize == gpu && grew < 2, "100 more restore-and-search cycles give the same bytes, with GPU memory flat and the process up %.2f MB", grew);
}

// The trainer's environment, stepped the way the trainer does it. Rewards and episode ends are worked
// out again here from the state before each step.
void trainer(Bench& b, Report& ok) {
    using namespace host;
    struct Env { DriveWorld w; float ep_return, start_x; uint32_t steps, spare; };
    static_assert(sizeof(Env) == 656);
    constexpr uint32_t n = 192, inputs = 96, rounds = 400;
    id<MTLDevice> d = b.s.ctx.device;
    const auto kernel = [&](NSString* name) { id<MTLFunction> f = [b.code newFunctionWithName:name]; return f ? [d newComputePipelineStateWithFunction:f error:nil] : nil; };
    const auto buffer = [&](size_t size) { return [d newBufferWithLength:size options:MTLResourceStorageModeShared]; };
    id<MTLComputePipelineState> init = kernel(@"mp_env_init"), step = kernel(@"mp_env_step");
    id<MTLBuffer> state = buffer(n * sizeof(Env)), act = buffer(n * 8), obs = buffer(n * inputs * 4), rew = buffer(n * 4), done = buffer(n * 4), stats = buffer(sizeof(EpisodeStatsBuf));
    if (!ok(init && step, "the trainer's environment has its two kernels")) return;
    EnvKernelParams p{};
    p.num_envs = n; p.obs_dim = p.obs_dim_pad = inputs; p.seed_lo = 7; p.action_stride = 2; p.actor_out_dim = 2;
    auto* ep = static_cast<EpisodeStatsBuf*>(stats.contents);
    ep->num_metrics = 4;
    const auto run = [&](id<MTLComputePipelineState> k, std::initializer_list<id<MTLBuffer>> list) {
        id<MTLCommandBuffer> cb = [b.s.ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:k];
        NSUInteger at = 0;
        for (id<MTLBuffer> x : list) [e setBuffer:x offset:0 atIndex:at++];
        [e setBytes:&p length:sizeof p atIndex:at];
        [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    };
    auto* env = static_cast<Env*>(state.contents);
    const auto* o = static_cast<const float*>(obs.contents);
    float largest = 0;
    bool finite = true;
    const auto look = [&] { for (uint32_t i = 0; i < n * inputs; ++i) { finite &= std::isfinite(o[i]); largest = std::max(largest, std::fabs(o[i])); } };
    bool ran = run(init, { state, obs });
    look();
    uint32_t scenes[3] = {}, ends[4] = {}, late = 0, wrong = 0, first_crash = 0;
    for (uint32_t i = 0; i < n; ++i) {
        ++scenes[env[i].w.scene];
        if (i % 16 == 5) env[i].w.goal_x = -20;  // close enough to be reached
    }
    auto* u = static_cast<DriveAction*>(act.contents);
    for (uint32_t i = 0; i < n; ++i) u[i] = i % 4 == 0 ? DriveAction{ 0, 0 } : i % 4 == 1 ? DriveAction{ 1, 0 } : i % 4 == 2 ? DriveAction{ 0, 0.5f } : DriveAction{ -0.3f, 0 };
    for (uint32_t t = 1; t <= rounds && ran; ++t) {
        const std::vector<Env> before(env, env + n);
        ran = run(step, { state, act, obs, rew, done, stats });
        look();
        for (uint32_t i = 0; i < n; ++i) {
            DriveWorld w = before[i].w;
            DriveScan q;
            drive_scan(w, q);
            const float x = q.cx[0];
            const DriveTick r = drive_tick(w, q, u[i]);
            drive_scan(w, q);
            const float bonus = r.event == DRIVE_GOAL ? 2.0f : r.event == DRIVE_LIVE ? 0.0f : -5.0f;
            const float want = 0.05f * (q.cx[0] - x) - 0.02f * std::max(0.0f, 1 - r.clear) + bonus;
            const bool timeout = r.event == DRIVE_LIVE && before[i].steps + 1 == 200, over = r.event != DRIVE_LIVE || timeout;
            const bool fresh = env[i].steps == 0 && env[i].w.tick == 0 && env[i].ep_return == 0 && env[i].w.status == DRIVE_LIVE;
            wrong += std::fabs(static_cast<const float*>(rew.contents)[i] - want) > 1e-4f || static_cast<const float*>(done.contents)[i] != float(over) || fresh != over ||
                     (!over && env[i].steps != before[i].steps + 1);
            if (over) { ++ends[r.event]; late += timeout; }
            if (r.event == DRIVE_CRASH && i % 4 == 0 && before[i].w.scene == DRIVE_STOPPED_LEAD && !first_crash) first_crash = before[i].steps + 1;
        }
    }
    const uint32_t total = ends[0] + ends[1] + ends[2] + ends[3];
    ok(ran && scenes[0] && scenes[1] && scenes[2] && finite && largest < 10, "the trainer's %u inputs stay finite and in scale over %u steps in all three scenes (largest %.2f)", inputs, n * rounds, largest);
    ok(ran && !wrong && late && ends[DRIVE_CRASH] && ends[DRIVE_OFFROAD] && ends[DRIVE_GOAL], "trainer rewards, episode ends and resets match a host recomputation (%u crashes, %u departures, %u goals, %u timeouts, %u wrong)", ends[1], ends[2], ends[3], late, wrong);
    double sums[4] = {};
    for (uint32_t i = 0; i < std::min<uint32_t>(ep->write_idx, STATS_RING_SIZE); ++i) for (int k = 0; k < 3; ++k) sums[k] += ep->metrics[k][i];
    ok(total <= STATS_RING_SIZE && ep->write_idx == total && sums[0] == ends[DRIVE_GOAL] && sums[1] == ends[DRIVE_CRASH] && sums[2] == ends[DRIVE_OFFROAD], "the trainer's episode statistics count the same %u endings", total);
    ok(first_crash == 60, "a coasting trainer episode crashes at step %u, like the parent timeline", first_crash);
}

// Use the actual plugin ABI, including its advertised stride. Compare each
// reward to the action that PPO sampled, through a full replay cycle.
void curriculum(Bench& b, Report& ok) {
    using namespace host;
    struct Env { DriveWorld root; DriveCurriculum curriculum; };
    static_assert(sizeof(Env) == 768);
    constexpr uint32_t n = 8;
    mp::GpuMetalPlugin plugin;
    const std::string path = b.s.ctx.shader_dir + "/../examples/gpu_drive_ppo.metal";
    if (!ok(plugin.load(b.s.ctx, path, false) && plugin.env_spec.state_bytes == sizeof(Env) &&
            plugin.env_spec.obs_dim == DRIVE_PLAN_OBS && plugin.env_spec.act_spec.actor_out_dim == DRIVE_PLAN_ACTIONS &&
            plugin.env_spec.act_spec.action_type == ACT_DISCRETE, "Drive PPO plugin shape and state stride")) return;
    const auto buf = [&](size_t size) {
        return [b.s.ctx.device newBufferWithLength:size options:MTLResourceStorageModeShared];
    };
    id<MTLBuffer> state = buf(n * sizeof(Env)), obs = buf(n * DRIVE_PLAN_OBS * 4), actions = buf(n * 4),
                  rewards = buf(n * 4), dones = buf(n * 4), stats = buf(sizeof(EpisodeStatsBuf));
    if (!ok(state && obs && actions && rewards && dones && stats, "Drive PPO test buffers")) return;
    auto* ep = static_cast<EpisodeStatsBuf*>(stats.contents);
    ep->num_metrics = 4;
    EnvKernelParams p{};
    p.num_envs = n; p.seed_lo = 7; p.obs_dim = p.obs_dim_pad = DRIVE_PLAN_OBS;
    p.actor_out_dim = DRIVE_PLAN_ACTIONS; p.action_stride = 1;
    const auto run = [&](id<MTLComputePipelineState> kernel, std::initializer_list<id<MTLBuffer>> inputs) {
        id<MTLCommandBuffer> cb = [b.s.ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        NSUInteger slot = 0;
        for (id<MTLBuffer> x : inputs) [enc setBuffer:x offset:0 atIndex:slot++];
        [enc setBytes:&p length:sizeof p atIndex:slot];
        mp::dispatch_1d(enc, kernel, n);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    };
    if (!ok(run(plugin.pso_init, {state, obs}), "Drive PPO initial batch")) return;
    auto* env = static_cast<Env*>(state.contents);
    const auto* inputs = static_cast<const float*>(obs.contents);
    auto* ids = static_cast<uint32_t*>(actions.contents);
    bool good = true;
    uint32_t replays = 0;
    for (uint32_t t = 0; t < 4; ++t) {
        const std::vector<Env> before(env, env + n);
        for (uint32_t i = 0; i < n; ++i) {
            const auto& s = before[i];
            float features[DRIVE_PLAN_OBS];
            drive_plan_obs(s.root, features);
            for (uint32_t j = 0; j < DRIVE_PLAN_OBS; ++j)
                good &= std::fabs(features[j] - inputs[i * DRIVE_PLAN_OBS + j]) < 1e-4f;
            good &= s.root.seed == s.curriculum.seed && s.root.tick == kRootTick && s.curriculum.completed == t;
            replays += s.curriculum.replay;
            ids[i] = (i + t * n) % DRIVE_PLAN_ACTIONS;
        }
        if (!ok(run(plugin.pso_step, {state, actions, obs, rewards, dones, stats}), "Drive PPO decision %u", t)) return;
        for (uint32_t i = 0; i < n; ++i) {
            const auto expected = drive_curriculum_feedback(before[i].root, ids[i]);
            good &= std::fabs(static_cast<const float*>(rewards.contents)[i] - expected.reward) < 0.001f &&
                    static_cast<const float*>(dones.contents)[i] == 1.0f;
            auto c = before[i].curriculum;
            drive_curriculum_next(c, expected.difficulty);
            good &= c.replay == env[i].curriculum.replay && c.seed == env[i].root.seed && c.back == env[i].curriculum.back;
        }
    }
    float recorded = 0;
    for (uint32_t i = 0; i < n * 4; ++i) recorded += ep->metrics[3][i];
    ok(good && replays && recorded == replays && ep->write_idx == n * 4,
       "Drive PPO observations, sampled returns and replay choices agree with the host");
}

// Break the shader on purpose and confirm that a named check notices.
void mutants(Bench& b, Report& ok) {
    struct Mutant { const char *what, *from, *to; } list[] = {
        { "the reducer prefers the lowest score", "return a.score > b.score;", "return a.score < b.score;" },
        { "the fan-out swaps candidate and scenario", "id / p.scenarios, id % p.scenarios };", "id % p.scenarios, id / p.scenarios };" },
        { "contacts are only tested at the start and end of a tick", "tau + max(safe, least)", "1.0f" },
        { "grazes between sweep steps are ignored", "if (!touch && leapt", "if (false && leapt" },
        { "a branch forgets the drivers' reaction queues", "s.w = root;", "s.w = root; for (uint k = 0; k < 9; ++k) s.w.a[k].pending[0] = 0.0f;" },
        { "traffic noise depends on the branch", "s.w = root;", "s.w = root; s.w.noise[0] ^= b.id;" },
        { "a branch keeps moving after it ends", "while (live && steps < p.horizon) {\n        live = Sim::step", "while (steps < p.horizon) {\n        live = Sim::step" },
        { "wheelbase is 1% wrong in the shader", "return tan(a.steer) / DRIVE_WHEELBASE;", "return tan(a.steer) / (DRIVE_WHEELBASE * 1.01f);" },
        { "padding threads write results", "if (slot >= p.count) return;", "" },
        { "equal scores go to the highest ID", "return a.candidate < b.candidate;", "return a.candidate > b.candidate;" },
        { "leaving the road is not counted as a failure", "return r.event == DRIVE_CRASH || r.event == DRIVE_OFFROAD; }", "return r.event == DRIVE_CRASH; }" },
        { "the driving score is ignored", "score(thread const Result& r) { return r.score; }", "score(thread const Result& r) { return r.score * 0; }" },
        { "clearance is only measured at the end of a tick", "r.clear = drive_nearest(w.a[0], ke, w.a[i], drive_curvature(w.a[i]), r.frac, gap[i], r.clear);", ";" },
        { "the clearance search stops early while a car brakes", "- bend * (r - l) * (r - l)", "" },
        { "the trainer's goal distance has no limit", "clamp((s.w.goal_x - q.cx[0]) / 50.0f, -1.0f, 1.0f)", "(s.w.goal_x - q.cx[0]) / 50.0f" },
        { "a subset run counts its rows but stores nothing", "results[id] = Sim::finish", "if (p.count == p.lanes) results[id] = Sim::finish" },
    };
    MTLCompileOptions* o = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) { o.mathMode = MTLMathModeSafe; o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise; }
    for (const Mutant& m : list) @autoreleasepool {
        std::string src = b.s.plugin.jit_full_src;
        const size_t at = src.find(m.from);
        if (!ok(at != std::string::npos, "mutant applies: %s", m.what)) continue;
        src.replace(at, std::strlen(m.from), m.to);
        NSError* e = nil;
        id<MTLLibrary> lib = [b.s.ctx.device newLibraryWithSource:@(src.c_str()) options:o error:&e];
        Bench t(b.s);
        if (!ok(lib && t.init(lib), "mutant builds: %s %s", m.what, e ? e.localizedDescription.UTF8String : "")) continue;
        Report hush;
        hush.quiet = true;
        std::string caught;
        const auto tried = [&](const char* name, auto&& f) { const int was = hush.failed; f(); if (hush.failed > was) caught += (caught.empty() ? "" : ", ") + std::string(name); };
        tried("oracle", [&] { fixture(t, hush, ""); });
        tried("physics", [&] { physics(t, hush); });
        tried("parity", [&] { parity(t, hush, { 31 }); });
        tried("fan-out", [&] { fanout(t, hush); });
        tried("parent", [&] { parent(t, hush); });
        tried("trainer", [&] { trainer(t, hush); });
        ok(!caught.empty(), "deliberate bug caught: %s (by %s)", m.what, caught.empty() ? "nothing" : caught.c_str());
    }
}

}  // namespace

int checks(const std::string& out, const std::string& only) {
    Session s;
    std::string err;
    if (!s.open(&err)) { std::printf("FAIL  %s\n", err.c_str()); return 1; }
    Bench b(s);
    if (!b.init()) { std::printf("FAIL  %s\n", b.err.c_str()); return 1; }
    Report ok;
    const double start = futures::now_ms();
    uint32_t parts = 0;
    const auto part = [&](const char* name, auto&& f) {
        if (!only.empty() && only != name) return;
        ++parts;
        const double t = futures::now_ms();
        f();
        std::printf("      %s took %.1f s\n", name, (futures::now_ms() - t) / 1e3);
        std::fflush(stdout);
    };
    part("physics", [&] { layout(b, ok); fixture(b, ok, out); physics(b, ok); doomed(b, ok); });
    part("parity", [&] { parity(b, ok, { 31, 32, 33, 34, 35 }); });
    part("fan-out", [&] { fanout(b, ok); parent(b, ok); refusals(b, ok, out); leaks(b, ok); });
    part("trainer", [&] { trainer(b, ok); curriculum(b, ok); });
    part("mutants", [&] { mutants(b, ok); });
    if (!parts) { std::fprintf(stderr, "--only is physics, parity, fan-out, trainer or mutants\n"); return 2; }
    std::printf("%s: %d failed, %.1f s on %s\n", ok.failed ? "FAIL" : "PASS", ok.failed, (futures::now_ms() - start) / 1e3, s.ctx.device_name.c_str());
    return ok.failed ? 1 : 0;
}

}  // namespace drive
