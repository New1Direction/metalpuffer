// Portable, single-threaded test of the question in PLAN.md. Uses Drive's
// actual transition code for selection, then checks held-out events with C11.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <vector>
#include "../../../shaders/common.h"

namespace sim {
using std::clamp; using std::min; using std::max;
using std::sin; using std::cos; using std::tan; using std::atan; using std::atan2;
using std::sqrt; using std::fabs; using std::floor;
#include "../../../shaders/drive.h"
}
using namespace sim;
#include "../../../src/drive/reference.h"

constexpr unsigned horizon = 60;
constexpr DriveConfig cfg = {4, DRIVE_SCRIPTED};
constexpr const char* events[] = {"live", "crash", "offroad", "goal"};

static void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

// Preserve the original IDs and both neutral settings in the reduced grid.
static DriveAction command(int id) {
    const int i = id / 100 - 72, j = id % 100 - 50;
    return {i / (i <= 0 ? 72.f : 27.f), j / (j <= 0 ? 50.f : 49.f)};
}

static std::vector<int> axis(int neutral) {
    std::vector<int> indices;
    for (int i = 0; i < 20; ++i) indices.push_back((99 * i + 9) / 19);
    indices[(neutral * 19 + 49) / 99] = neutral;
    return indices;
}

static DriveWorld pause_scene(unsigned seed, int shift) {
    DriveWorld w{};
    drive_spawn(w, DRIVE_STOPPED_LEAD_TRAFFIC, seed, 0, DRIVE_COAST);
    for (unsigned i = 1; i < w.actors; ++i)
        if (w.a[i].lane != w.a[0].lane) w.a[i].x += shift;
    for (int t = 0; t < 40; ++t) {
        DriveScan q;
        drive_scan(w, q);
        require(drive_tick(w, q, {0, 0}).event == DRIVE_LIVE, "Scene ended before pause");
    }
    return w;
}

static unsigned neighbor(const DriveWorld& root) {
    DriveScan q;
    drive_scan(root, q);
    unsigned best = 0;
    float distance = INFINITY;
    for (unsigned i = 1; i < root.actors; ++i) {
        const auto& a = root.a[i];
        if (a.kind != DRIVE_TRAFFIC || a.lane == root.a[0].lane) continue;
        const float d = std::hypot(q.cx[i] - q.cx[0], q.cy[i] - q.cy[0]);
        if (d < distance || (d == distance && a.id < root.a[best].id)) {
            distance = d;
            best = i;
        }
    }
    require(best != 0 && root.a[best].headway == 1.f, "Unexpected traffic layout");
    return best;
}

struct Response { float headway; int offset; };

static std::vector<Response> scenarios(bool test) {
    std::vector<Response> cases;
    if (!test) cases.push_back({1.f, 0});
    const int limit = test ? 3 : 4;
    for (int h = -limit; h <= limit; h += 2)
        for (int v = -limit; v <= limit; v += 2)
            if (h || v) cases.push_back({(100 + 15 * h) / 100.f, v});
    return cases;
}

struct Rank {
    int failures, neg_score, id;
    bool operator<(const Rank& b) const {
        return std::tie(failures, neg_score, id) < std::tie(b.failures, b.neg_score, b.id);
    }
};

struct Scene {
    const DriveWorld root;
    const unsigned other;

    Scene(unsigned seed, int shift) : root(pause_scene(seed, shift)), other(neighbor(root)) {}

    Rank run(const char* arm, int id, const std::vector<Response>& cases, bool check = false) const {
        const DriveAction action = command(id);
        Rank rank{0, 0, id};
        for (unsigned s = 0; s < cases.size(); ++s) {
            const auto r = cases[s];
            DriveWorld w = root;
            w.a[other].headway = r.headway;
            w.a[other].v_des += r.offset;
            if (!s && !check)
                require(!std::memcmp(&root, &w, sizeof w), "Nominal world changed");
            RefResult ref{};
            if (check) drive_ref_f64(&w, action, cfg, horizon, &ref, nullptr);

            // As in drive::cpu_branch, start clearance at the fork. Paused
            // scenes are live and drive_tick already checked them for contact.
            w.min_clear = DRIVE_CLEAR_MAX;
            DriveScan q;
            drive_scan(w, q);
            const float start = q.cx[0];
            float time = 0, effort = 0;
            unsigned steps = 0, hit = 0;
            while (steps < horizon && w.status == DRIVE_LIVE) {
                const auto u = steps < cfg.hold ? action : drive_scripted(w, q);
                const float a = w.a[0].accel, steer = w.a[0].steer;
                const auto tick = drive_tick(w, q, u);
                effort += std::fabs(w.a[0].accel - a) + 20.f * std::fabs(w.a[0].steer - steer);
                time += tick.frac * DRIVE_DT;
                hit = tick.hit;
                drive_scan(w, q);
                ++steps;
            }
            const float progress = q.cx[0] - start;
            const int score = drive_score(w.status, progress, w.min_clear, effort);
            rank.failures += w.status == DRIVE_CRASH || w.status == DRIVE_OFFROAD;
            rank.neg_score -= score;
            if (arm) std::printf("%u,%s,%d,%u,%u,%.2f,%d,%.9g,%.9g,%s,%u,%.9g,%.9g,%.9g,%.9g,%d\n",
                        root.seed, arm, id, s, root.a[other].id, r.headway, r.offset,
                        action.accel, action.steer, events[w.status], hit, time,
                        progress, w.a[0].v, w.min_clear, score);
            if (check && (w.status != ref.event || hit != ref.hit || steps != ref.steps ||
                         std::fabs(w.min_clear - ref.min_clear) > 0.001 ||
                         std::fabs(q.cx[0] - ref.x) > 0.01)) {
                std::fprintf(stderr, "Reference disagreement on seed %u %s #%d scenario %u (%s vs %s)\n",
                             root.seed, arm ? arm : "mixed", id, s, events[w.status], events[ref.event]);
                if (arm) std::exit(1);
            }
        }
        return rank;
    }
};

int main(int argc, char** argv) {
    unsigned first = 101;
    int shift = 0;
    if (argc == 2 && (!std::strcmp(argv[1], "control") || !std::strcmp(argv[1], "back6") ||
                      !std::strcmp(argv[1], "back10"))) {
        first = 201;
        shift = !std::strcmp(argv[1], "control") ? 0 : !std::strcmp(argv[1], "back6") ? -6 : -10;
    } else if (argc != 1 && (argc != 2 || std::strcmp(argv[1], "original"))) {
        std::fprintf(stderr, "usage: experiment [original|control|back6|back10]\n");
        return 2;
    }
    const auto plan = scenarios(false), test = scenarios(true);
    const std::vector<Response> nominal{plan.front()};
    const auto throttle = axis(72), steering = axis(50);
    std::puts("seed,arm,id,scenario,actor,headway,offset,accel,steer,event,hit,time,progress,speed,clearance,score");
    for (unsigned seed = first; seed < first + 12; ++seed) {
        const Scene scene(seed, shift);
        std::vector<Rank> dense;
        for (int id = 0; id < 10000; ++id) dense.push_back(scene.run("dense", id, nominal));
        Rank full = *std::min_element(dense.begin(), dense.end());
        Rank sparse = dense.front(), grouped{26, 0, -1};
        for (int i : throttle) for (int j : steering) {
            const int id = 100 * i + j;
            sparse = std::min(sparse, dense[id]);
            const Rank candidate = scene.run("grouped", id, plan);
            if (candidate.failures > 0 && candidate.failures < int(plan.size()))
                scene.run(nullptr, id, plan, true);
            grouped = std::min(grouped, candidate);
        }
        scene.run("test_dense", full.id, test, true);
        scene.run("test_sparse", sparse.id, test, true);
        scene.run("test_grouped", grouped.id, test, true);
        std::fprintf(stderr, "Seed %u checked. Dense #%d, sparse #%d, grouped #%d\n",
                     seed, full.id, sparse.id, grouped.id);
    }
    return std::fflush(stdout) || std::ferror(stdout);
}
