// @mp_env name=sandbox_coop obs_dim=72 entity_obs=8,8,8 action_type=multidiscrete branches=5,2 state_bytes=208 metrics=delivered,clear_rate
//
// Pure-GPU Metal Environment Plugin: Multi-Object Cargo Rescue Sandbox
// Designed to showcase Permutation-Invariant Entity Multi-Head Cross-Attention!
//
// Observation layout (72 floats):
//   - Ego (8): [ax, ay, vx*5, vy*5, dock_x - ax, dock_y - ay, carrying_flag, time_rem]
//   - Entities (8 slots x 8 features, RANDOMLY SHUFFLED every episode!):
//       [ex - ax, ey - ay, evx*5, evy*5, is_crate, is_hazard, is_carried, active_mask]
//     Last feature (`active_mask > 0.5`) automatically masks padded/delivered slots in Entity Attention.
//   - Auto-curriculum (`--curriculum clear_rate`): scales active objects from
//       3 (2 crates + 1 hazard @ diff=0.0) up to 8 (5 crates + 3 hazards @ diff=1.0),
//     testing both slot permutation invariance and zero-shot object-count generalization!
//
// Train with Entity Cross-Attention + Adaptive-KL + Auto-Curriculum + Auto-Save Best:
//   ./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --arch mlp --layers 1 --hidden 128 \
//       --num-envs 4096 --bptt 32 --target-kl 0.015 --curriculum clear_rate --curr-target 0.70 --curr-step 0.25 \
//       --total-steps 24000000 --save-best sandbox_ent.ckpt --export-infer sandbox_ent.mpw
// Compare against Flat MLP baseline (disable auto-detected entity obs):
//   ./metalpuffer --env-metal examples/gpu_sandbox_coop.metal --entity-obs 0,0,0 --arch mlp --layers 1 --hidden 128 ...

#define SB_MAX_ENT    8u
#define SB_MAX_STEPS  192u
#define SB_ENT_NONE   0u
#define SB_ENT_CRATE  1u
#define SB_ENT_HAZARD 2u

struct SandboxCoopState {
    Pcg32    rng;                 // 16B
    float    ax, ay, vx, vy;      // 16B -> 32B
    float    dock_x, dock_y;      //  8B -> 40B
    float    ex[SB_MAX_ENT];      // 32B -> 72B
    float    ey[SB_MAX_ENT];      // 32B -> 104B
    float    evx[SB_MAX_ENT];     // 32B -> 136B
    float    evy[SB_MAX_ENT];     // 32B -> 168B
    uint8_t  etype[SB_MAX_ENT];   //  8B -> 176B
    uint8_t  picked[SB_MAX_ENT];  //  8B -> 184B
    int32_t  carrying;            //  4B -> 188B
    uint32_t step;                //  4B -> 192B
    uint32_t total_crates;        //  4B -> 196B
    uint32_t delivered;           //  4B -> 200B
    float    prev_dist;           //  4B -> 204B
    float    ep_return;           //  4B -> 208B
};

static inline float sb_nearest_crate_dist(thread const SandboxCoopState* s) {
    float best = 3.0f;
    for (uint32_t e = 0u; e < SB_MAX_ENT; ++e) {
        if (s->etype[e] == SB_ENT_CRATE) {
            float dx = s->ex[e] - s->ax;
            float dy = s->ey[e] - s->ay;
            float d = sqrt(dx * dx + dy * dy);
            if (d < best) best = d;
        }
    }
    return best;
}

static inline void sb_reset(thread SandboxCoopState* s, float difficulty) {
    float diff = clamp(difficulty, 0.0f, 1.0f);
    s->ax = pcg32_uniform(&s->rng) * 1.2f - 0.6f;
    s->ay = pcg32_uniform(&s->rng) * 1.2f - 0.6f;
    s->vx = 0.0f;
    s->vy = 0.0f;

    // Spawn dock near one of the 4 walls/corners
    uint32_t edge = pcg32_bounded(&s->rng, 4u);
    float offset = pcg32_uniform(&s->rng) * 1.2f - 0.6f;
    if (edge == 0u)      { s->dock_x = -0.78f; s->dock_y = offset; }
    else if (edge == 1u) { s->dock_x =  0.78f; s->dock_y = offset; }
    else if (edge == 2u) { s->dock_x = offset; s->dock_y = -0.78f; }
    else                 { s->dock_x = offset; s->dock_y =  0.78f; }

    // Difficulty ramps object count: diff=0 -> 2 crates + 1 hazard (3/8); diff=1 -> 5 crates + 3 hazards (8/8)
    uint32_t n_crates  = 2u + (uint32_t)(diff * 3.0f + 0.001f);
    uint32_t n_hazards = 1u + (uint32_t)(diff * 2.0f + 0.001f);
    if (n_crates > 5u) n_crates = 5u;
    if (n_hazards > 3u) n_hazards = 3u;

    uint32_t perm[SB_MAX_ENT];
    for (uint32_t e = 0u; e < SB_MAX_ENT; ++e) {
        perm[e] = e;
        s->ex[e] = 0.0f; s->ey[e] = 0.0f;
        s->evx[e] = 0.0f; s->evy[e] = 0.0f;
        s->etype[e] = SB_ENT_NONE;
        s->picked[e] = 0u;
    }
    // Fisher-Yates shuffle of entity slots every episode!
    for (uint32_t i = SB_MAX_ENT - 1u; i > 0u; --i) {
        uint32_t j = pcg32_bounded(&s->rng, i + 1u);
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    uint32_t cursor = 0u;
    for (uint32_t c = 0u; c < n_crates; ++c) {
        uint32_t slot = perm[cursor++];
        float cx = 0.0f, cy = 0.0f;
        for (uint32_t tries = 0u; tries < 6u; ++tries) {
            cx = pcg32_uniform(&s->rng) * 1.6f - 0.8f;
            cy = pcg32_uniform(&s->rng) * 1.6f - 0.8f;
            float dd = sqrt((cx - s->dock_x) * (cx - s->dock_x) + (cy - s->dock_y) * (cy - s->dock_y));
            if (dd > 0.45f) break;
        }
        s->ex[slot] = cx;
        s->ey[slot] = cy;
        s->evx[slot] = 0.0f;
        s->evy[slot] = 0.0f;
        s->etype[slot] = SB_ENT_CRATE;
    }
    float h_spd = 0.015f + 0.015f * diff;
    for (uint32_t h = 0u; h < n_hazards; ++h) {
        uint32_t slot = perm[cursor++];
        float hx = 0.0f, hy = 0.0f;
        for (uint32_t tries = 0u; tries < 6u; ++tries) {
            hx = pcg32_uniform(&s->rng) * 1.6f - 0.8f;
            hy = pcg32_uniform(&s->rng) * 1.6f - 0.8f;
            float da = sqrt((hx - s->ax) * (hx - s->ax) + (hy - s->ay) * (hy - s->ay));
            if (da > 0.40f) break;
        }
        float ang = pcg32_uniform(&s->rng) * 6.2831853f;
        s->ex[slot] = hx;
        s->ey[slot] = hy;
        s->evx[slot] = cos(ang) * h_spd;
        s->evy[slot] = sin(ang) * h_spd;
        s->etype[slot] = SB_ENT_HAZARD;
    }

    s->carrying     = -1;
    s->step         = 0u;
    s->total_crates = n_crates;
    s->delivered    = 0u;
    s->prev_dist    = sb_nearest_crate_dist(s);
    s->ep_return    = 0.0f;
}

static inline void sb_write_obs(thread const SandboxCoopState* s, device mp_obs_t* obs, uint32_t tid, constant EnvKernelParams& p) {
    // Ego (8)
    mp_write_obs(obs, tid, p, 0u, s->ax);
    mp_write_obs(obs, tid, p, 1u, s->ay);
    mp_write_obs(obs, tid, p, 2u, s->vx * 5.0f);
    mp_write_obs(obs, tid, p, 3u, s->vy * 5.0f);
    mp_write_obs(obs, tid, p, 4u, s->dock_x - s->ax);
    mp_write_obs(obs, tid, p, 5u, s->dock_y - s->ay);
    mp_write_obs(obs, tid, p, 6u, (s->carrying >= 0) ? 1.0f : 0.0f);
    mp_write_obs(obs, tid, p, 7u, 1.0f - (float)s->step * (1.0f / (float)SB_MAX_STEPS));

    // Entities (8 x 8 = 64)
    for (uint32_t e = 0u; e < SB_MAX_ENT; ++e) {
        uint32_t base = 8u + e * 8u;
        uint8_t et = s->etype[e];
        if (et != SB_ENT_NONE) {
            mp_write_obs(obs, tid, p, base + 0u, s->ex[e] - s->ax);
            mp_write_obs(obs, tid, p, base + 1u, s->ey[e] - s->ay);
            mp_write_obs(obs, tid, p, base + 2u, s->evx[e] * 5.0f);
            mp_write_obs(obs, tid, p, base + 3u, s->evy[e] * 5.0f);
            mp_write_obs(obs, tid, p, base + 4u, (et == SB_ENT_CRATE) ? 1.0f : 0.0f);
            mp_write_obs(obs, tid, p, base + 5u, (et == SB_ENT_HAZARD) ? 1.0f : 0.0f);
            mp_write_obs(obs, tid, p, base + 6u, (s->carrying == (int32_t)e) ? 1.0f : 0.0f);
            mp_write_obs(obs, tid, p, base + 7u, 1.0f); // active presence mask
        } else {
            for (uint32_t k = 0u; k < 8u; ++k) mp_write_obs(obs, tid, p, base + k, 0.0f);
        }
    }
    mp_zero_obs_pad(obs, tid, p);
}

kernel void mp_env_init(
    device SandboxCoopState*  states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    SandboxCoopState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 503ULL);
    sb_reset(&s, p.difficulty);
    sb_write_obs(&s, obs, tid, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device SandboxCoopState*  states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]], // [num_envs, 2]: (move 0..4, grip 0..1)
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    SandboxCoopState s = states[tid];
    int32_t move = actions[tid * 2u + 0u];
    int32_t grip = actions[tid * 2u + 1u];

    float ux = 0.0f, uy = 0.0f;
    if (move == 1) uy = -1.0f;
    else if (move == 2) uy = 1.0f;
    else if (move == 3) ux = -1.0f;
    else if (move == 4) ux = 1.0f;

    float accel = (s.carrying >= 0) ? 0.036f : 0.048f;
    s.vx = s.vx * 0.78f + ux * accel;
    s.vy = s.vy * 0.78f + uy * accel;
    s.ax = clamp(s.ax + s.vx, -0.96f, 0.96f);
    s.ay = clamp(s.ay + s.vy, -0.96f, 0.96f);

    float rew = -0.005f;

    // Handle grip / grab / release
    if (grip == 0) {
        if (s.carrying >= 0) {
            s.carrying = -1;
            s.prev_dist = sb_nearest_crate_dist(&s);
        }
    } else if (s.carrying < 0) {
        int32_t best_c = -1;
        float best_d = 0.22f;
        for (uint32_t e = 0u; e < SB_MAX_ENT; ++e) {
            if (s.etype[e] == SB_ENT_CRATE) {
                float dx = s.ex[e] - s.ax;
                float dy = s.ey[e] - s.ay;
                float d = sqrt(dx * dx + dy * dy);
                if (d < best_d) { best_d = d; best_c = (int32_t)e; }
            }
        }
        if (best_c >= 0) {
            s.carrying = best_c;
            if (s.picked[best_c] == 0u) {
                s.picked[best_c] = 1u;
                rew += 0.35f;
            }
            s.prev_dist = sqrt((s.dock_x - s.ax) * (s.dock_x - s.ax) + (s.dock_y - s.ay) * (s.dock_y - s.ay));
        }
    }

    // Update carried crate position & drifting hazards
    if (s.carrying >= 0) {
        uint32_t ci = (uint32_t)s.carrying;
        s.ex[ci] = s.ex[ci] * 0.35f + s.ax * 0.65f;
        s.ey[ci] = s.ey[ci] * 0.35f + s.ay * 0.65f;
        s.evx[ci] = s.vx;
        s.evy[ci] = s.vy;
    }

    for (uint32_t e = 0u; e < SB_MAX_ENT; ++e) {
        if (s.etype[e] == SB_ENT_HAZARD) {
            s.ex[e] += s.evx[e];
            s.ey[e] += s.evy[e];
            if (s.ex[e] < -0.92f) { s.ex[e] = -0.92f; s.evx[e] = fabs(s.evx[e]); }
            if (s.ex[e] >  0.92f) { s.ex[e] =  0.92f; s.evx[e] = -fabs(s.evx[e]); }
            if (s.ey[e] < -0.92f) { s.ey[e] = -0.92f; s.evy[e] = fabs(s.evy[e]); }
            if (s.ey[e] >  0.92f) { s.ey[e] =  0.92f; s.evy[e] = -fabs(s.evy[e]); }

            float dx = s.ax - s.ex[e];
            float dy = s.ay - s.ey[e];
            float d  = sqrt(dx * dx + dy * dy);
            if (d < 0.16f) {
                rew -= 0.60f;
                float inv_d = 1.0f / max(d, 1e-4f);
                s.vx += dx * inv_d * 0.08f;
                s.vy += dy * inv_d * 0.08f;
                if (s.carrying >= 0) {
                    s.carrying = -1;
                    s.prev_dist = sb_nearest_crate_dist(&s);
                }
            }
        }
    }

    // Distance shaping & delivery check
    if (s.carrying >= 0) {
        uint32_t ci = (uint32_t)s.carrying;
        float dd = sqrt((s.dock_x - s.ex[ci]) * (s.dock_x - s.ex[ci]) + (s.dock_y - s.ey[ci]) * (s.dock_y - s.ey[ci]));
        float da_dock = sqrt((s.dock_x - s.ax) * (s.dock_x - s.ax) + (s.dock_y - s.ay) * (s.dock_y - s.ay));
        rew += 1.2f * (s.prev_dist - da_dock);
        s.prev_dist = da_dock;
        if (dd < 0.24f) {
            s.etype[ci] = SB_ENT_NONE;
            s.carrying = -1;
            s.delivered += 1u;
            rew += 2.5f;
            s.prev_dist = sb_nearest_crate_dist(&s);
        }
    } else {
        float dc = sb_nearest_crate_dist(&s);
        rew += 0.6f * (s.prev_dist - dc);
        s.prev_dist = dc;
    }

    s.step += 1u;
    uint8_t cleared = (s.delivered >= s.total_crates) ? 1u : 0u;
    if (cleared) rew += 4.0f;
    s.ep_return += rew;

    uint8_t done = (cleared || s.step >= SB_MAX_STEPS) ? 1u : 0u;
    rew_out[tid]  = rew;
    done_out[tid] = done ? 1.0f : 0.0f;

    if (done) {
        gpu_record_episode_m(stats, s.ep_return, (float)s.step, (float)s.delivered, cleared ? 1.0f : 0.0f, 0.0f, 0.0f);
        sb_reset(&s, p.difficulty);
    }
    sb_write_obs(&s, obs_out, tid, p);
    states[tid] = s;
}

kernel void mp_env_render(
    device const SandboxCoopState* states [[buffer(0)]],
    device uchar4*                 rgba   [[buffer(1)]],
    constant EnvKernelParams&      p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    SandboxCoopState s = states[0];
    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 2.0f - 1.0f;
    float wy = ((float)gid.y + 0.5f) / (float)p.render_h * 2.0f - 1.0f;

    uchar4 col = uchar4(10, 22, 36, 255);
    if ((gid.x & 7u) == 0u || (gid.y & 7u) == 0u) col = uchar4(16, 33, 52, 255);

    // Rescue dock zone (emerald ring)
    float dd = sqrt((wx - s.dock_x) * (wx - s.dock_x) + (wy - s.dock_y) * (wy - s.dock_y));
    if (dd < 0.24f) col = (dd > 0.19f) ? uchar4(52, 211, 153, 255) : uchar4(16, 85, 62, 255);

    // Entities: crates (amber squares) & hazards (crimson orbs)
    for (uint32_t e = 0u; e < SB_MAX_ENT; ++e) {
        if (s.etype[e] == SB_ENT_CRATE) {
            float dx = fabs(wx - s.ex[e]);
            float dy = fabs(wy - s.ey[e]);
            if (dx < 0.075f && dy < 0.075f) {
                col = (s.carrying == (int32_t)e) ? uchar4(250, 204, 21, 255) : uchar4(217, 119, 6, 255);
                if (s.carrying == (int32_t)e && (dx > 0.055f || dy > 0.055f)) col = uchar4(125, 211, 252, 255);
            }
        } else if (s.etype[e] == SB_ENT_HAZARD) {
            float dh = sqrt((wx - s.ex[e]) * (wx - s.ex[e]) + (wy - s.ey[e]) * (wy - s.ey[e]));
            if (dh < 0.105f) col = (dh < 0.055f) ? uchar4(251, 113, 133, 255) : uchar4(225, 29, 72, 255);
        }
    }

    // Agent (sky-blue rescue craft)
    float da = sqrt((wx - s.ax) * (wx - s.ax) + (wy - s.ay) * (wy - s.ay));
    if (da < 0.085f) col = (da < 0.045f) ? uchar4(224, 242, 254, 255) : uchar4(56, 189, 248, 255);

    rgba[gid.y * p.render_w + gid.x] = col;
}
