// Portable checks for the shared PPO decision code. Link reference.c as C11.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include "../../src/drive/physics.hpp"
using namespace drive;
using namespace drive::host;

static_assert(std::is_pod_v<DriveCurriculum> && sizeof(DriveCurriculum) == 128 && sizeof(DriveFeedback) == 16);
static_assert(DRIVE_PLAN_OBS == 32 && DRIVE_PLAN_ACTIONS == 24 && DRIVE_PLAN_SCENARIOS == 25);

static void check(bool ok, const char* what, unsigned index = 0) {
    if (!ok) {
        std::fprintf(stderr, "FAIL  Drive curriculum %s (index %u)\n", what, index);
        std::exit(1);
    }
}

static void actions() {
    for (unsigned i = 0; i < DRIVE_PLAN_ACTIONS; ++i) {
        const auto a = drive_plan_action(i);
        check(a.accel >= -1 && a.accel <= 0 && a.steer >= 0 && a.steer <= 1 && (i < 3) == (a.steer == 0), "command range", i);
        for (unsigned j = 0; j < i; ++j) {
            const auto b = drive_plan_action(j);
            check(a.accel != b.accel || a.steer != b.steer, "duplicate command", i);
        }
    }
    check(drive_plan_action(0).accel == -1 && drive_plan_action(1).accel == 0, "brake and coast fallbacks");
}

// Car 4 is the closest in the passing lane at each of these seed-101 pauses.
// Construct its grid independently so a swapped axis or held-out case is visible.
static DriveFeedback branches(float back, unsigned action) {
    DriveWorld root;
    drive_plan_root(root, 101u, back);
    const DriveWorld before = root;
    check(root.tick == 40 && root.status == DRIVE_LIVE && drive_plan_neighbor(root) == 4, "pause");
    float obs[32], other[32];
    std::fill_n(obs, 32, NAN);
    drive_plan_obs(root, obs);
    for (float x : obs) check(std::isfinite(x) && std::fabs(x) <= 1, "observation bounds");

    unsigned scenario = 0, failures = 0, goals = 0;
    double gain = 0;
    const auto compare = [&](int h, int v) {
        DriveWorld expected = root, actual = root;
        expected.a[4].headway = (100 + h * 15) / 100.f;
        expected.a[4].v_des += v;
        drive_plan_response(actual, scenario);
        check(!std::memcmp(&expected, &actual, sizeof actual), "response grid or changed history", scenario);
        actual.seed ^= 123u;
        std::swap(actual.a[2], actual.a[4]);
        drive_plan_obs(actual, other);
        check(!std::memcmp(obs, other, sizeof obs), "observation used seed, order or future preferences", scenario);

        RefResult ref{};
        drive_ref_f64(&expected, drive_plan_action(action), {4, DRIVE_SCRIPTED}, 60, &ref, nullptr);
        const auto r = drive_plan_rollout(root, action, scenario);
        const auto repeat = drive_plan_rollout(root, action, scenario);
        check(!std::memcmp(&r, &repeat, sizeof r) && r.id == scenario, "branch repeat", scenario);
        check(r.event == ref.event && r.steps == ref.steps && r.hit == ref.hit &&
              std::hypot(r.x - ref.x, r.y - ref.y) < .01 && std::fabs(r.v - ref.v) < .01 &&
              std::fabs(r.yaw - ref.yaw) < .001 && std::fabs(r.time - ref.time) < .001 &&
              std::fabs(r.min_clear - ref.min_clear) < .001, "C11 branch disagreement", scenario);
        if (scenario++ >= 25) return;  // Never put the midpoints in the policy reward.
        if (ref.event == DRIVE_CRASH || ref.event == DRIVE_OFFROAD) { ++failures; return; }
        goals += ref.event == DRIVE_GOAL;
        gain += std::clamp(ref.x / 22.0, 0.0, 1.0) - .25 * std::max(0.0, 1.0 - ref.min_clear);
        if (ref.event == DRIVE_LIVE && ref.v < .05) gain -= .25;
    };
    compare(0, 0);
    for (int edge : {4, 3})
        for (int h = -edge; h <= edge; h += 2)
            for (int v = -edge; v <= edge; v += 2)
                if (h || v) compare(h, v);
    const auto f = drive_curriculum_feedback(root, action);
    const double reward = (gain + goals - 3.0 * failures) / 25.0 - (failures ? 3.0 : 0.0);
    check(scenario == 41 && !std::memcmp(&root, &before, sizeof root), "immutable root", action);
    check(f.failures == failures / 25.f && f.goals == goals / 25.f && std::fabs(f.reward - reward) < .001,
          "training feedback vs C11 planning cases", action);
    return f;
}

static void replay() {
    DriveCurriculum c, fresh;
    drive_curriculum_init(c, 1);
    DriveWorld original, again;
    drive_plan_root(original, c.seed, c.back);
    drive_curriculum_next(c, 1.f);
    drive_curriculum_next(c, .4f);
    drive_curriculum_next(c, .25f);
    drive_plan_root(again, c.seed, c.back);
    check(c.replay && !std::memcmp(&again, &original, sizeof again), "replay hardest scene");
    DriveCurriculum unsolved = c;
    drive_curriculum_next(unsolved, 1.f);
    check(unsolved.count == 3 && unsolved.pool[0].seed == c.seed &&
          unsolved.pool[0].priority == .5f * .9375f * .9375f, "aging and replay discount");
    drive_curriculum_next(c, 0.f);
    check(!c.replay && c.count == 2 && c.pool[0].seed != original.seed && c.pool[1].seed != original.seed, "solved removal");
    for (unsigned i = 0; i < 16; ++i) drive_curriculum_next(c, 0.f);
    check(!c.count && !c.replay, "empty replay falls back to fresh");

    for (unsigned stream = 0; stream < 16; ++stream) {
        drive_curriculum_init(c, stream);
        drive_curriculum_init(fresh, stream);
        unsigned unshifted = 0;
        for (unsigned i = 0; i < 256; ++i) {
            check((c.seed >> 31) && c.back >= 0 && c.back <= 12, "training split", i);
            check(c.replay == (i % 4 == 3) && c.count <= DRIVE_CURRICULUM_SLOTS, "bounded replay", i);
            for (unsigned j = 1; j < c.count; ++j)
                check(c.pool[j - 1].priority >= c.pool[j].priority, "priority order", i);
            if (!c.replay) {
                check(c.seed == fresh.seed && c.back == fresh.back, "replay changed fresh sequence", i);
                unshifted += c.back == 0;
                drive_curriculum_next(fresh, 0.f);
            }
            drive_curriculum_next(c, .1f + .01f * float(drive_mix(i + stream) % 91));
        }
        check(unshifted == 48, "original traffic mix", stream);
    }
}

int main() {
    actions();
    const auto stop = branches(0, 0), crash = branches(0, 5), mixed = branches(6, 5);
    const auto fragile = branches(6, 14), goal = branches(10, 23);
    check(stop.failures == 0 && crash.failures == 1 && mixed.failures > 0 && mixed.failures < 1 &&
          fragile.goals > 0 && fragile.failures > 0 && goal.goals == 1, "fixture outcomes");
    check(mixed.difficulty > crash.difficulty && crash.difficulty > stop.difficulty &&
          goal.reward > stop.reward && stop.reward > fragile.reward && mixed.reward > crash.reward, "priorities and reward order");
    replay();
    std::puts("PASS  Drive curriculum, planning and held-out branches against C11, replay and seed separation");
}
