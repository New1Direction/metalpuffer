// @mp_env name=drive obs_dim=96 action_type=continuous_tanh action_dim=2 state_bytes=656 metrics=goal_rate,crash_rate,offroad_rate,progress
//
// MetalPuffer Drive. One file holds three users of the same drive_tick: the trainer's
// environment, the live parent timeline, and the futures forked from it. It also holds the
// 1-D integer fixture that runs through the same branching kernels.
// See src/drive/README.md.
#include "../shaders/futures.h"
#include "../shaders/drive.h"

// ---- Futures of a driving world -------------------------------------------------------------
struct DriveSim {
    typedef DriveWorld Root;
    typedef DriveConfig Config;
    typedef DriveAction Action;
    typedef DriveResult Result;
    typedef DriveTrace Trace;
    struct State {
        DriveWorld w;
        DriveScan scan;
        float start_x, effort, time, impact, last_accel;
        uint32_t hit;
    };

    static bool fork(thread State& s, constant Root& root, constant Config&, Action, FuturesBranch) {
        s.w = root;
        s.w.min_clear = DRIVE_CLEAR_MAX;
        drive_scan(s.w, s.scan);
        s.start_x = s.scan.cx[0];
        s.effort = 0.0f; s.time = 0.0f; s.impact = 0.0f;
        s.last_accel = s.w.a[0].accel;
        s.hit = 0u;
        if (s.w.status != DRIVE_LIVE) return false;
        if (drive_touching(s.w, s.hit)) { s.w.status = DRIVE_CRASH; s.w.min_clear = 0.0f; return false; }
        return true;
    }

    static bool step(thread State& s, constant Config& cfg, Action act, FuturesBranch, uint t) {
        const DriveAction u = (cfg.driver == DRIVE_HOLD || t < cfg.hold) ? act : drive_scripted(s.w, s.scan);
        const float steer = s.w.a[0].steer;
        const DriveTick r = drive_tick(s.w, s.scan, u);
        s.effort += fabs(s.w.a[0].accel - s.last_accel) + 20.0f * fabs(s.w.a[0].steer - steer);
        s.last_accel = s.w.a[0].accel;
        s.time += r.frac * DRIVE_DT;
        s.hit = r.hit; s.impact = r.impact;
        drive_scan(s.w, s.scan);
        return r.event == DRIVE_LIVE;
    }

    static Trace record(thread const State& s) {
        const DriveActor e = s.w.a[0];
        Trace t = { s.scan.cx[0], s.scan.cy[0], e.yaw, e.v, e.accel, e.steer };
        return t;
    }

    static Result finish(thread const State& s, Action act, FuturesBranch b, uint steps, bool) {
        const DriveActor e = s.w.a[0];
        Result r = { b.id, s.w.status, steps, s.hit, s.time, s.scan.cx[0], s.scan.cy[0], e.yaw, e.v,
                     s.w.min_clear, s.impact, s.effort,
                     drive_score(s.w.status, s.scan.cx[0] - s.start_x, s.w.min_clear, s.effort),
                     act.accel, act.steer, drive_fingerprint(s.w) };
        return r;
    }

    static uint failed(thread const Result& r) { return r.event == DRIVE_CRASH || r.event == DRIVE_OFFROAD; }
    static int64_t score(thread const Result& r) { return r.score; }
};
FUTURES_KERNELS(drive, DriveSim)

// ---- The external oracle's 1-D braking world ------------------------------------------------
struct FixtureRow { int32_t id, candidate, scenario, steps, hit, ego_x, lead_x, ego_v, lead_v, min_gap; };
struct FixtureSim {
    struct Root { int32_t ego_v, lead_v, gap; };
    struct Config { uint32_t plan; };
    typedef DriveAction Action;  // unused
    typedef FixtureRow Result;
    struct Trace { int32_t ego_x, lead_x; };
    struct State { int32_t ego_x, lead_x, ego_v, lead_v, min_gap, hit; };

    static bool fork(thread State& s, constant Root& root, constant Config&, Action, FuturesBranch) {
        State f = { 0, root.gap, root.ego_v, root.lead_v, root.gap, 0 };
        s = f;
        return true;
    }
    static int32_t late_brake(uint32_t j, uint32_t t) { return t < 2u * (j / 10u) ? 0 : int32_t(10u * (1u + j % 10u)); }
    static bool step(thread State& s, constant Config& cfg, Action, FuturesBranch b, uint t) {
        const int32_t ego = cfg.plan ? late_brake(b.candidate, t)
                                     : int32_t(1u + (t < 10u ? b.candidate / 100u : b.candidate % 100u));
        const int32_t lead = cfg.plan ? late_brake(b.scenario, t) : 40;
        s.ego_v = max(0, s.ego_v - 2 * ego);
        s.lead_v = max(0, s.lead_v - 2 * lead);
        s.ego_x += s.ego_v;
        s.lead_x += s.lead_v;
        s.min_gap = min(s.min_gap, s.lead_x - s.ego_x);
        s.hit = s.lead_x <= s.ego_x ? 1 : 0;
        return s.hit == 0;
    }
    static Trace record(thread const State& s) { Trace t = { s.ego_x, s.lead_x }; return t; }
    static Result finish(thread const State& s, Action, FuturesBranch b, uint steps, bool) {
        Result r = { int32_t(b.id), int32_t(b.candidate), int32_t(b.scenario), int32_t(steps), s.hit,
                     s.ego_x, s.lead_x, s.ego_v, s.lead_v, s.min_gap };
        return r;
    }
    static uint failed(thread const Result& r) { return uint(r.hit); }
    static int64_t score(thread const Result& r) { return r.ego_x; }
};
FUTURES_KERNELS(fixture, FixtureSim)

// ---- The live parent timeline ---------------------------------------------------------------
kernel void drive_begin(device DriveWorld& out [[buffer(0)]], constant uint3& p [[buffer(1)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    DriveWorld w;
    drive_spawn(w, p.x, p.y, 0u, p.z);
    out = w;
}

// The wandering driver drifts across its lane using the timeline's own random stream.
static inline DriveAction drive_parent(thread DriveWorld& w, thread const DriveScan& q) {
    DriveAction u = { 0.0f, 0.0f };
    if (w.driver == DRIVE_WANDER) {
        u.steer = clamp(drive_keep_lane(w.a[0], q.cy[0], 0u) + 0.3f * (pcg32_uniform(&w.rng) - 0.5f), -1.0f, 1.0f);
        u.accel = 0.2f * (pcg32_uniform(&w.rng) - 0.5f);
    }
    return u;
}

kernel void drive_advance(device DriveWorld& live [[buffer(0)]], constant DriveAdvance& p [[buffer(1)]],
                          device DriveWorld* log [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    DriveWorld w = live;
    for (uint32_t t = 0u; t < p.ticks; ++t) {
        if (w.status != DRIVE_LIVE) {
            if (!p.auto_reset) { log[t] = w; continue; }
            drive_spawn(w, w.scene, pcg32_next(&w.rng), w.episode + 1u, w.driver);
        }
        DriveScan q;
        drive_scan(w, q);
        (void)drive_tick(w, q, p.own_driver ? drive_parent(w, q) : p.action);
        log[t] = w;
    }
    live = w;
}

// ---- The trainer's environment --------------------------------------------------------------
struct DriveEnv {
    DriveWorld w;
    float ep_return, start_x;
    uint32_t steps, spare;
};

static inline void drive_env_obs(thread const DriveEnv& s, thread const DriveScan& q, device mp_obs_t* obs,
                                 uint32_t tid, constant EnvKernelParams& p) {
    const DriveActor e = s.w.a[0];
    const float c = cos(e.yaw), n = sin(e.yaw), right = -DRIVE_EDGE, left = DRIVE_LANE * float(s.w.lanes - 1u) + DRIVE_EDGE;
    const float ego[16] = { e.v / 20.0f, n, c, e.accel / DRIVE_BRAKE, e.steer / DRIVE_MAX_STEER, q.cy[0] / 5.0f,
                            (left - q.cy[0]) / 5.0f, (q.cy[0] - right) / 5.0f,
                            clamp((s.w.goal_x - q.cx[0]) / 50.0f, -1.0f, 1.0f),  // an open road has no goal and reads 1
                            drive_steer_limit(e.v) / DRIVE_MAX_STEER, e.v_des / 20.0f, float(s.steps) / 200.0f,
                            float(s.w.lanes) / 4.0f, 0.0f, 0.0f, 1.0f };
    for (uint32_t k = 0u; k < 16u; ++k) mp_write_obs(obs, tid, p, k, ego[k]);
    uint32_t used = 0u;  // bit per actor already written
    for (uint32_t k = 0u; k < DRIVE_ACTORS - 1u; ++k) {
        uint32_t near = 0u;
        float best = 1e18f;
        for (uint32_t j = 1u; j < s.w.actors; ++j) {  // nearest first, ties to the lower ID
            const float dx = q.cx[j] - q.cx[0], dy = q.cy[j] - q.cy[0], d = dx * dx + dy * dy;
            if ((used >> j & 1u) == 0u && (d < best || (d == best && s.w.a[j].id < s.w.a[near].id))) { best = d; near = j; }
        }
        float f[10] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (near != 0u) {
            used |= 1u << near;
            const DriveActor a = s.w.a[near];
            const float dx = q.cx[near] - q.cx[0], dy = q.cy[near] - q.cy[0];
            const float vx = a.v * cos(a.yaw) - e.v * c, vy = a.v * sin(a.yaw) - e.v * n;
            f[0] = (dx * c + dy * n) / 50.0f; f[1] = (dy * c - dx * n) / 5.0f;
            f[2] = (vx * c + vy * n) / 20.0f; f[3] = (vy * c - vx * n) / 5.0f;
            f[4] = sin(a.yaw - e.yaw); f[5] = cos(a.yaw - e.yaw);
            f[6] = DRIVE_HALF_LENGTH / 5.0f; f[7] = DRIVE_HALF_WIDTH / 2.0f;
            f[8] = a.kind == DRIVE_PARKED ? 1.0f : 0.0f; f[9] = 1.0f;
        }
        for (uint32_t j = 0u; j < 10u; ++j) mp_write_obs(obs, tid, p, 16u + k * 10u + j, f[j]);
    }
    mp_zero_obs_pad(obs, tid, p);
}

static inline void drive_env_reset(thread DriveEnv& s, thread DriveScan& q, uint32_t seed) {
    drive_spawn(s.w, seed % 3u, seed, 0u, DRIVE_COAST);
    drive_scan(s.w, q);
    s.ep_return = 0.0f; s.start_x = q.cx[0]; s.steps = 0u; s.spare = 0u;
}

kernel void mp_env_init(device DriveEnv* states [[buffer(0)]], device mp_obs_t* obs [[buffer(1)]],
                        constant EnvKernelParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_envs) return;
    DriveEnv s;
    DriveScan q;
    drive_env_reset(s, q, drive_mix(p.seed_lo ^ drive_mix(p.seed_hi + tid * 0x9e3779b9u)));
    drive_env_obs(s, q, obs, tid, p);
    states[tid] = s;
}

kernel void mp_env_step(device DriveEnv* states [[buffer(0)]], device const float* actions [[buffer(1)]],
                        device mp_obs_t* obs [[buffer(2)]], device float* rew [[buffer(3)]], device float* done [[buffer(4)]],
                        device EpisodeStatsBuf* stats [[buffer(5)]], constant EnvKernelParams& p [[buffer(6)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_envs) return;
    DriveEnv s = states[tid];
    DriveScan q;
    drive_scan(s.w, q);
    const float x = q.cx[0];
    DriveAction u = { actions[tid * 2u], actions[tid * 2u + 1u] };
    const DriveTick r = drive_tick(s.w, q, u);
    drive_scan(s.w, q);
    float gain = 0.05f * (q.cx[0] - x) - 0.02f * max(0.0f, 1.0f - r.clear);
    if (r.event == DRIVE_GOAL) gain += 2.0f;
    if (r.event == DRIVE_CRASH || r.event == DRIVE_OFFROAD) gain -= 5.0f;
    s.steps += 1u;
    s.ep_return += gain;
    const bool over = r.event != DRIVE_LIVE || s.steps >= 200u;
    rew[tid] = gain;
    done[tid] = over ? 1.0f : 0.0f;
    if (over) {
        gpu_record_episode_m(stats, s.ep_return, float(s.steps), r.event == DRIVE_GOAL ? 1.0f : 0.0f,
                             r.event == DRIVE_CRASH ? 1.0f : 0.0f, r.event == DRIVE_OFFROAD ? 1.0f : 0.0f, q.cx[0] - s.start_x);
        drive_env_reset(s, q, pcg32_next(&s.w.rng));
    }
    drive_env_obs(s, q, obs, tid, p);
    states[tid] = s;
}

// Reports the array strides Metal actually uses, so the host layout can be checked.
kernel void drive_layout(device uint32_t* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    out[0] = sizeof(DriveWorld); out[1] = sizeof(DriveResult); out[2] = sizeof(DriveTrace); out[3] = sizeof(DriveEnv);
    out[4] = sizeof(FuturesGroup); out[5] = sizeof(FixtureRow); out[6] = sizeof(DriveAction); out[7] = sizeof(DriveActor);
}
