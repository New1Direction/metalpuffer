// @mp_env name=walker2d obs_dim=20 action_type=continuous_tanh action_dim=6 state_bytes=352 metrics=distance,alive_rate
//
// Pure-GPU Metal Bipedal Walker (MuJoCo Walker2d-style) built on shaders/xpbd.h:
//   7 capsule rigid bodies (torso, 2x thigh, 2x shin, 2x foot), 6 motorized hinge joints with
//   hard joint limits + damping, frictional ground contact, 10 XPBD substeps per 50 Hz control step.
//   Masses / segment lengths / gear follow MuJoCo's walker2d.xml.
//
// Observation (20): torso height, torso axis (c, s), torso vx, vy, w, 6 joint angles,
//                   6 joint velocities, 2 foot-contact flags.
// Action (6, tanh-squashed): torques for [hip_R, knee_R, ankle_R, hip_L, knee_L, ankle_L], gear = 100.
// Reward: forward velocity + 1.0 alive bonus - 1e-3 * |a|^2. Terminates on fall (height / tilt), 500-step limit.
//
// Train (PPO):
//   ./metalpuffer --env-metal examples/gpu_walker2d.metal --arch mlp --layers 1 --hidden 128 \
//       --num-envs 4096 --bptt 32 --epochs 2 --minibatches 4 --obs-rms --symlog --squash-actions \
//       --lr 3e-4 --ent-coef 0.001 --total-steps 50000000 --save-best walker.ckpt
// Train (off-policy FastTD3):
//   ./metalpuffer --algo td3 --env-metal examples/gpu_walker2d.metal --hidden 128 --num-envs 1024 --bptt 4 \
//       --replay-size 1048576 --obs-rms --total-steps 8000000 --save-best walker_td3.ckpt

#include "xpbd.h"

#define WK_NB          7u
#define WK_MAX_STEPS   500u
#define WK_SUBSTEPS    10u
#define WK_DT          0.002f
#define WK_GEAR        100.0f
#define WK_JOINT_DAMP  0.5f
#define WK_MU          0.9f

struct WalkerState {
    Pcg32    rng;            //  16 B
    XpBody   b[WK_NB];       // 308 B -> 324
    float    start_x;        //   4 B -> 328
    float    ep_return;      //   4 B -> 332
    uint32_t step;           //   4 B -> 336
    uint32_t contact_bits;   //   4 B -> 340
    float    pad[3];         //  12 B -> 352
};

// Body indices
#define WK_TORSO 0u
#define WK_THR   1u
#define WK_SHR   2u
#define WK_FTR   3u
#define WK_THL   4u
#define WK_SHL   5u
#define WK_FTL   6u

static inline XpShape wk_shape(uint i) {
    if (i == WK_TORSO)                return xp_capsule_shape(3.53f, 0.200f, 0.050f);
    if (i == WK_THR || i == WK_THL)   return xp_capsule_shape(3.93f, 0.225f, 0.050f);
    if (i == WK_SHR || i == WK_SHL)   return xp_capsule_shape(2.71f, 0.250f, 0.040f);
    return xp_capsule_shape(2.94f, 0.100f, 0.060f);
}

// Joint table: parent, child, parent anchor, child anchor, rest (cos, sin), lo, hi
static inline void wk_joint(uint j, thread uint& p, thread uint& c, thread float& la, thread float& lb,
                            thread float& rc, thread float& rs, thread float& lo, thread float& hi) {
    uint side = (j < 3u) ? 0u : 3u;
    uint k = j % 3u;
    if (k == 0u) { p = WK_TORSO;      c = WK_THR + side; la = -0.200f; lb =  0.225f; rc = 1.0f; rs =  0.0f; lo = -0.9f; hi = 2.2f; }
    else if (k == 1u) { p = WK_THR + side; c = WK_SHR + side; la = -0.225f; lb =  0.250f; rc = 1.0f; rs =  0.0f; lo = -2.5f; hi = 0.05f; }
    else { p = WK_SHR + side; c = WK_FTR + side; la = -0.250f; lb = -0.060f; rc = 0.0f; rs = -1.0f; lo = -0.8f; hi = 0.8f; }
}

static inline void wk_place(thread XpBody* b, float x, float y, float ang) {
    *b = xp_body_make(x, y, ang);
}

static inline void wk_reset(thread WalkerState* s) {
    float n0 = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.05f;
    float a_t = 0.5f * XP_PI + n0;
    wk_place(&s->b[WK_TORSO], 0.0f, 1.25f, a_t);
    for (uint side = 0u; side < 2u; ++side) {
        uint o = side * 3u;
        float qh = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.05f;
        float qk = -pcg32_uniform(&s->rng) * 0.08f;
        float qa = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.05f;
        thread XpBody* T = &s->b[WK_TORSO];
        float hx = T->x - 0.200f * T->c, hy = T->y - 0.200f * T->s;
        float a_th = a_t + qh;
        wk_place(&s->b[WK_THR + o], 0.0f, 0.0f, a_th);
        thread XpBody* TH = &s->b[WK_THR + o];
        TH->x = hx - 0.225f * TH->c; TH->y = hy - 0.225f * TH->s;
        float kx = hx - 0.450f * TH->c, ky = hy - 0.450f * TH->s;
        float a_sh = a_th + qk;
        wk_place(&s->b[WK_SHR + o], 0.0f, 0.0f, a_sh);
        thread XpBody* SH = &s->b[WK_SHR + o];
        SH->x = kx - 0.250f * SH->c; SH->y = ky - 0.250f * SH->s;
        float ax = kx - 0.500f * SH->c, ay = ky - 0.500f * SH->s;
        float a_ft = a_sh - 0.5f * XP_PI + qa;
        wk_place(&s->b[WK_FTR + o], 0.0f, 0.0f, a_ft);
        thread XpBody* FT = &s->b[WK_FTR + o];
        FT->x = ax + 0.060f * FT->c; FT->y = ay + 0.060f * FT->s;
    }
    // Lift the whole walker so its lowest capsule surface rests 2 mm above the ground
    float min_y = 1e9f;
    for (uint i = 0u; i < WK_NB; ++i) {
        XpShape sh = wk_shape(i);
        thread XpBody* B = &s->b[i];
        float y0 = B->y + sh.half_len * B->s - sh.radius;
        float y1 = B->y - sh.half_len * B->s - sh.radius;
        min_y = fmin(min_y, fmin(y0, y1));
    }
    float lift = 0.002f - min_y;
    for (uint i = 0u; i < WK_NB; ++i) {
        s->b[i].y += lift;
        s->b[i].py = s->b[i].y;
    }
    s->start_x = s->b[WK_TORSO].x;
    s->ep_return = 0.0f;
    s->step = 0u;
    s->contact_bits = 0u;
    s->pad[0] = s->pad[1] = s->pad[2] = 0.0f;
}

static inline void wk_obs(device mp_obs_t* obs, uint32_t tid, constant EnvKernelParams& p, uint32_t idx, float v) {
    // Clamp + NaN-scrub so FP16 observation storage can never overflow to inf
    float c = isfinite(v) ? clamp(v, -20.0f, 20.0f) : 0.0f;
    mp_write_obs(obs, tid, p, idx, c);
}

static inline void wk_write_obs(thread const WalkerState* s, device mp_obs_t* obs, uint32_t tid, constant EnvKernelParams& p) {
    thread const XpBody* T = &s->b[WK_TORSO];
    wk_obs(obs, tid, p, 0u, T->y - 1.25f);
    wk_obs(obs, tid, p, 1u, T->c);
    wk_obs(obs, tid, p, 2u, T->s);
    wk_obs(obs, tid, p, 3u, T->vx);
    wk_obs(obs, tid, p, 4u, T->vy);
    wk_obs(obs, tid, p, 5u, T->w * 0.1f);
    for (uint j = 0u; j < 6u; ++j) {
        uint pa, ch; float la, lb, rc, rs, lo, hi;
        wk_joint(j, pa, ch, la, lb, rc, rs, lo, hi);
        wk_obs(obs, tid, p, 6u + j,  xp_joint_angle(&s->b[pa], &s->b[ch], rc, rs));
        wk_obs(obs, tid, p, 12u + j, xp_joint_vel(&s->b[pa], &s->b[ch]) * 0.1f);
    }
    wk_obs(obs, tid, p, 18u, (s->contact_bits & 1u) ? 1.0f : 0.0f);
    wk_obs(obs, tid, p, 19u, (s->contact_bits & 2u) ? 1.0f : 0.0f);
    mp_zero_obs_pad(obs, tid, p);
}

kernel void mp_env_init(
    device WalkerState*       states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    WalkerState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 4049ULL);
    wk_reset(&s);
    wk_write_obs(&s, obs, tid, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device WalkerState*       states   [[buffer(0)]],
    device const float*       actions  [[buffer(1)]], // [num_envs, 6] in [-1, 1]
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    WalkerState s = states[tid];

    float act[6];
    float ctrl_cost = 0.0f;
    for (uint j = 0u; j < 6u; ++j) {
        float a = actions[tid * 6u + j];
        act[j] = isfinite(a) ? clamp(a, -1.0f, 1.0f) : 0.0f;
        ctrl_cost += act[j] * act[j];
    }

    XpShape sh[WK_NB];
    for (uint i = 0u; i < WK_NB; ++i) sh[i] = wk_shape(i);

    float x_before = s.b[WK_TORSO].x;
    uint contacts = 0u;

    for (uint sub = 0u; sub < WK_SUBSTEPS; ++sub) {
        float tau[WK_NB];
        for (uint i = 0u; i < WK_NB; ++i) tau[i] = 0.0f;
        for (uint j = 0u; j < 6u; ++j) {
            uint pa, ch; float la, lb, rc, rs, lo, hi;
            wk_joint(j, pa, ch, la, lb, rc, rs, lo, hi);
            float t = WK_GEAR * act[j] - WK_JOINT_DAMP * xp_joint_vel(&s.b[pa], &s.b[ch]);
            tau[ch] += t;
            tau[pa] -= t;
        }
        for (uint i = 0u; i < WK_NB; ++i)
            xp_integrate(&s.b[i], sh[i], 0.0f, 0.0f, tau[i], 0.0f, -9.81f, 0.0f, 0.0f, WK_DT);

        for (uint j = 0u; j < 6u; ++j) {
            uint pa, ch; float la, lb, rc, rs, lo, hi;
            wk_joint(j, pa, ch, la, lb, rc, rs, lo, hi);
            xp_solve_hinge(&s.b[pa], sh[pa], la, &s.b[ch], sh[ch], lb);
        }
        for (uint j = 0u; j < 6u; ++j) {
            uint pa, ch; float la, lb, rc, rs, lo, hi;
            wk_joint(j, pa, ch, la, lb, rc, rs, lo, hi);
            xp_solve_angle_limit(&s.b[pa], sh[pa], &s.b[ch], sh[ch], rc, rs, lo, hi);
        }

        contacts = 0u;
        xp_solve_ground(&s.b[WK_TORSO], sh[WK_TORSO],  0.200f, 0.0f, WK_MU);
        xp_solve_ground(&s.b[WK_TORSO], sh[WK_TORSO], -0.200f, 0.0f, WK_MU);
        xp_solve_ground(&s.b[WK_THR], sh[WK_THR], -0.225f, 0.0f, WK_MU);
        xp_solve_ground(&s.b[WK_THL], sh[WK_THL], -0.225f, 0.0f, WK_MU);
        xp_solve_ground(&s.b[WK_SHR], sh[WK_SHR], -0.250f, 0.0f, WK_MU);
        xp_solve_ground(&s.b[WK_SHL], sh[WK_SHL], -0.250f, 0.0f, WK_MU);
        if (xp_solve_ground(&s.b[WK_FTR], sh[WK_FTR], -0.100f, 0.0f, WK_MU)) contacts |= 1u;
        if (xp_solve_ground(&s.b[WK_FTR], sh[WK_FTR],  0.100f, 0.0f, WK_MU)) contacts |= 1u;
        if (xp_solve_ground(&s.b[WK_FTL], sh[WK_FTL], -0.100f, 0.0f, WK_MU)) contacts |= 2u;
        if (xp_solve_ground(&s.b[WK_FTL], sh[WK_FTL],  0.100f, 0.0f, WK_MU)) contacts |= 2u;

        for (uint i = 0u; i < WK_NB; ++i) xp_update_velocity(&s.b[i], WK_DT);
    }
    s.contact_bits = contacts;

    const float dt_ctrl = WK_DT * (float)WK_SUBSTEPS;
    thread XpBody* T = &s.b[WK_TORSO];
    float fwd_vel = (T->x - x_before) / dt_ctrl;
    float tilt = xp_atan2(-T->c, T->s);
    bool exploded = !isfinite(T->x) || !isfinite(T->y) || !isfinite(fwd_vel) || fabs(fwd_vel) > 20.0f;
    bool fallen = exploded || (T->y < 0.8f) || (T->y > 2.0f) || (fabs(tilt) > 1.0f);
    if (exploded) fwd_vel = 0.0f;

    float rew = fallen ? 0.0f : (fwd_vel + 1.0f - 1e-3f * ctrl_cost);
    s.step += 1u;
    s.ep_return += rew;
    bool done = fallen || (s.step >= WK_MAX_STEPS);

    rew_out[tid]  = rew;
    done_out[tid] = done ? 1.0f : 0.0f;
    if (done) {
        float dist = isfinite(T->x) ? (T->x - s.start_x) : 0.0f;
        gpu_record_episode_m(stats, s.ep_return, (float)s.step, dist, fallen ? 0.0f : 1.0f, 0.0f, 0.0f);
        wk_reset(&s);
    }
    wk_write_obs(&s, obs_out, tid, p);
    states[tid] = s;
}

static inline float wk_seg_dist(float px, float py, float ax, float ay, float bx, float by) {
    float vx = bx - ax, vy = by - ay;
    float l2 = vx * vx + vy * vy;
    float t = (l2 > 1e-8f) ? clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0f, 1.0f) : 0.0f;
    float cx = ax + t * vx - px, cy = ay + t * vy - py;
    return sqrt(cx * cx + cy * cy);
}

kernel void mp_env_render(
    device const WalkerState* states [[buffer(0)]],
    device uchar4*            rgba   [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    WalkerState s = states[0];
    float cam_x = s.b[WK_TORSO].x;
    float wx = cam_x - 1.5f + ((float)gid.x + 0.5f) / (float)p.render_w * 3.0f;
    float wy = 2.6f - ((float)gid.y + 0.5f) / (float)p.render_h * 2.8f;

    uchar4 col = uchar4(14, 20, 36, 255);
    // distance markers every 1 m so motion is visible with a following camera
    float mk = wx - floor(wx);
    if (mk < 0.02f) col = uchar4(30, 41, 59, 255);
    if (wy < 0.0f) col = ((int)floor(wx * 2.0f) & 1) ? uchar4(34, 84, 61, 255) : uchar4(22, 63, 44, 255);

    for (uint i = 0u; i < WK_NB; ++i) {
        XpShape sh = wk_shape(i);
        XpBody B = s.b[i];
        float ax = B.x + sh.half_len * B.c, ay = B.y + sh.half_len * B.s;
        float bx = B.x - sh.half_len * B.c, by = B.y - sh.half_len * B.s;
        if (wk_seg_dist(wx, wy, ax, ay, bx, by) < sh.radius) {
            bool left = (i >= WK_THL);
            col = (i == WK_TORSO) ? uchar4(226, 232, 240, 255)
                : (left ? uchar4(192, 132, 252, 255) : uchar4(56, 189, 248, 255));
        }
    }
    rgba[gid.y * p.render_w + gid.x] = col;
}
