// @mp_env name=coop_raft obs_dim=60 entity_obs=12,6,8 action_type=multidiscrete branches=5,2 state_bytes=144 agents_per_env=2 metrics=rescued,clear_rate
//
// Pure-GPU Cooperative 2D Rigid-Body Rafting & Cargo Rescue ("Pip & Kit" on Metal!)
// Showcases:
//   - `#include "physics2d.h"` dual Metal/C11 rigid-body physics (circles, rocky AABB shoal,
//     hydrodynamic river currents, spring tow-ropes, Coulomb friction, 2D lidar raycasts)
//   - 2-agent cooperative control (`agents_per_env=2`, shared policy OR `--num-policies 2`)
//   - Permutation-Invariant Entity Self-Attention Transformer (`--entity-self-attn`)
//   - Live 64x64 RGBA GPU pixel renderer (`--web 8080` or `--record-eval`)
//
// Physics mechanics:
//   - Pip (agent 0) and Kit (agent 1) paddle across a flowing river with a rocky central AABB shoal
//     and 2 drifting boulders to rescue BOTH a heavy buoyant cargo raft AND a stranded supply crate.
//   - Actions per agent (MultiDiscrete [5, 2]):
//       Branch 0: 0=STAY, 1=UP, 2=DOWN, 3=LEFT, 4=RIGHT paddle thrust
//       Branch 1: 0=RELEASE tow-rope, 1=GRAB nearest raft/crate (couples a damped spring joint!)
//   - Cooperative advantage: the heavy raft (mass=3.0) resists strong river currents, so grabbing
//     and paddling together hauls it ~2x faster around the rocky shoal to the dock!
//
// Train with Entity Self-Attention Transformer on Apple Silicon:
//   ./metalpuffer --env-metal examples/gpu_coop_raft.metal --entity-self-attn --arch mlp --layers 1 --hidden 64 \
//       --num-envs 4096 --bptt 16 --epochs 2 --minibatches 4 --total-steps 10000000 --no-tui

#include "physics2d.h"

#define CR_MAX_ENT    6u
#define CR_MAX_STEPS  192u

// Total 288 bytes per 2-agent env -> state_bytes=144 per agent!
struct CoopRaftState {
    Pcg32    rng;                 // 16B
    P2Body   agents[2];           // 64B ->  80B (Pip & Kit)
    P2Body   raft;                // 32B -> 112B (heavy buoyant raft)
    P2Body   crate;               // 32B -> 144B (stranded cargo crate)
    P2Body   hazards[2];          // 64B -> 208B (drifting river boulders)
    P2Aabb   shoal;               // 16B -> 224B (static rocky river shoal)
    float    dock_x, dock_y;      //  8B -> 232B (target rescue pier)
    float    cur_x, cur_y;        //  8B -> 240B (river current velocity)
    float    ep_return;           //  4B -> 244B
    uint32_t step;                //  4B -> 248B
    int32_t  grab[2];             //  8B -> 256B (-1=none, 0=raft, 1=crate)
    uint32_t raft_done;           //  4B -> 260B
    uint32_t crate_done;          //  4B -> 264B (bit0=crate_done, bit1=raft_touched, bit2=crate_touched)
    uint32_t perm[CR_MAX_ENT];    // 24B -> 288B (per-episode entity permutation)
};

static inline void cr_reset(thread CoopRaftState* s, float difficulty) {
    float diff = clamp(difficulty, 0.0f, 1.0f);

    // Dock spawns on either the right (+0.82) or left (-0.82) bank
    float side = (pcg32_uniform(&s->rng) < 0.5f) ? 1.0f : -1.0f;
    s->dock_x = side * 0.80f;
    s->dock_y = pcg32_uniform(&s->rng) * 0.90f - 0.45f;

    // Swirling river current opposing rescue slightly + cross-flow (scales with difficulty)
    float cur_mag = 0.14f + 0.24f * diff;
    s->cur_x = -side * cur_mag * (0.45f + 0.55f * pcg32_uniform(&s->rng));
    s->cur_y = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * cur_mag;

    // Rocky AABB shoal offset vertically near mid-river (always leaves wide channels!)
    float sy = (pcg32_uniform(&s->rng) < 0.5f ? 1.0f : -1.0f) * (0.22f + 0.18f * pcg32_uniform(&s->rng));
    s->shoal = p2_aabb_make(-0.14f, sy - 0.16f, 0.14f, sy + 0.16f);

    // Spawn Pip & Kit near the far bank
    float start_x = -side * 0.62f;
    s->agents[0] = p2_body_make(start_x,  0.34f + pcg32_uniform(&s->rng) * 0.20f, 1.0f, 0.085f, 0.35f, 0.30f);
    s->agents[1] = p2_body_make(start_x, -0.34f - pcg32_uniform(&s->rng) * 0.20f, 1.0f, 0.085f, 0.35f, 0.30f);

    // Heavy buoyant raft + lighter stranded crate in mid-far river
    float rx = -side * (0.36f + 0.18f * pcg32_uniform(&s->rng));
    float ry = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.45f;
    s->raft  = p2_body_make(rx, ry, 2.8f, 0.135f, 0.25f, 0.45f);

    float cx = -side * (0.18f + 0.35f * pcg32_uniform(&s->rng));
    float cy = (ry > 0.0f ? -1.0f : 1.0f) * (0.28f + 0.35f * pcg32_uniform(&s->rng));
    s->crate = p2_body_make(cx, cy, 1.2f, 0.090f, 0.35f, 0.40f);

    // 2 drifting river boulders
    for (uint32_t h = 0u; h < 2u; ++h) {
        float hx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.48f;
        float hy = (h == 0u ? 0.58f : -0.58f) + (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.15f;
        s->hazards[h] = p2_body_make(hx, hy, 2.0f, 0.095f, 0.70f, 0.20f);
        s->hazards[h].vx = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.25f;
        s->hazards[h].vy = (pcg32_uniform(&s->rng) * 2.0f - 1.0f) * 0.25f;
    }

    // Resolve any initial spawn overlaps with the shoal cleanly
    p2_collide_circle_aabb(&s->agents[0], s->shoal, 0.3f, 0.3f);
    p2_collide_circle_aabb(&s->agents[1], s->shoal, 0.3f, 0.3f);
    p2_collide_circle_aabb(&s->raft,      s->shoal, 0.3f, 0.3f);
    p2_collide_circle_aabb(&s->crate,     s->shoal, 0.3f, 0.3f);

    s->ep_return  = 0.0f;
    s->step       = 0u;
    s->grab[0]    = -1;
    s->grab[1]    = -1;
    s->raft_done  = 0u;
    s->crate_done = 0u;

    for (uint32_t e = 0u; e < CR_MAX_ENT; ++e) s->perm[e] = e;
    for (uint32_t i = CR_MAX_ENT - 1u; i > 0u; --i) {
        uint32_t j = pcg32_bounded(&s->rng, i + 1u);
        uint32_t t = s->perm[i]; s->perm[i] = s->perm[j]; s->perm[j] = t;
    }
}

static inline void cr_write_agent_obs(
    thread const CoopRaftState* s,
    device mp_obs_t*            obs,
    uint32_t                    agent_slot,
    uint32_t                    self_id,
    constant EnvKernelParams&   p
) {
    P2Body me   = s->agents[self_id];
    P2Body mate = s->agents[1u - self_id];

    // Forward 2D lidar probe along velocity (or toward dock if stationary)
    float spd = sqrt(me.vx * me.vx + me.vy * me.vy);
    float rx = (spd > 0.05f) ? (me.vx / spd) : (s->dock_x - me.x);
    float ry = (spd > 0.05f) ? (me.vy / spd) : (s->dock_y - me.y);
    float rlen = max(sqrt(rx * rx + ry * ry), 1e-5f);
    rx /= rlen; ry /= rlen;
    float ray = p2_raycast_aabb(me.x, me.y, rx, ry, 2.0f, s->shoal);
    ray = fmin(ray, p2_raycast_circle(me.x, me.y, rx, ry, 2.0f, s->hazards[0].x, s->hazards[0].y, s->hazards[0].radius));
    ray = fmin(ray, p2_raycast_circle(me.x, me.y, rx, ry, 2.0f, s->hazards[1].x, s->hazards[1].y, s->hazards[1].radius));

    // Ego features [0..11]
    mp_write_obs(obs, agent_slot, p, 0u,  me.x);
    mp_write_obs(obs, agent_slot, p, 1u,  me.y);
    mp_write_obs(obs, agent_slot, p, 2u,  me.vx);
    mp_write_obs(obs, agent_slot, p, 3u,  me.vy);
    mp_write_obs(obs, agent_slot, p, 4u,  s->dock_x - me.x);
    mp_write_obs(obs, agent_slot, p, 5u,  s->dock_y - me.y);
    mp_write_obs(obs, agent_slot, p, 6u,  s->cur_x * 2.5f);
    mp_write_obs(obs, agent_slot, p, 7u,  s->cur_y * 2.5f);
    mp_write_obs(obs, agent_slot, p, 8u,  (s->grab[self_id] == 0) ? 1.0f : 0.0f);
    mp_write_obs(obs, agent_slot, p, 9u,  (s->grab[self_id] == 1) ? 1.0f : 0.0f);
    mp_write_obs(obs, agent_slot, p, 10u, ray * 0.5f);
    mp_write_obs(obs, agent_slot, p, 11u, 1.0f - (float)s->step / (float)CR_MAX_STEPS);

    // 6 Entity tokens x 8 features [12..59] in per-episode shuffled slot order!
    // Semantic identities: 0=teammate, 1=raft, 2=crate, 3=hazard0, 4=hazard1, 5=shoal
    float sx = 0.5f * (s->shoal.min_x + s->shoal.max_x);
    float sy = 0.5f * (s->shoal.min_y + s->shoal.max_y);
    for (uint32_t slot = 0u; slot < CR_MAX_ENT; ++slot) {
        uint32_t eid = s->perm[slot];
        float ex = 0.0f, ey = 0.0f, evx = 0.0f, evy = 0.0f;
        float t_mate = 0.0f, t_cargo = 0.0f, t_haz = 0.0f, active = 1.0f;
        if (eid == 0u) {
            ex = mate.x - me.x; ey = mate.y - me.y; evx = mate.vx; evy = mate.vy;
            t_mate = 1.0f;
            t_cargo = (s->grab[1u - self_id] >= 0) ? 1.0f : 0.0f; // teammate grabbing status!
        } else if (eid == 1u) {
            ex = s->raft.x - me.x; ey = s->raft.y - me.y; evx = s->raft.vx; evy = s->raft.vy;
            t_cargo = 1.0f;
            active = (s->raft_done == 0u) ? 1.0f : 0.0f;
        } else if (eid == 2u) {
            ex = s->crate.x - me.x; ey = s->crate.y - me.y; evx = s->crate.vx; evy = s->crate.vy;
            t_cargo = 0.5f;
            active = ((s->crate_done & 1u) == 0u) ? 1.0f : 0.0f;
        } else if (eid == 3u || eid == 4u) {
            P2Body hz = s->hazards[eid - 3u];
            ex = hz.x - me.x; ey = hz.y - me.y; evx = hz.vx; evy = hz.vy;
            t_haz = 1.0f;
        } else {
            ex = sx - me.x; ey = sy - me.y;
            t_haz = 0.5f;
        }
        uint32_t base = 12u + slot * 8u;
        mp_write_obs(obs, agent_slot, p, base + 0u, active > 0.5f ? ex : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 1u, active > 0.5f ? ey : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 2u, active > 0.5f ? evx : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 3u, active > 0.5f ? evy : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 4u, active > 0.5f ? t_mate : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 5u, active > 0.5f ? t_cargo : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 6u, active > 0.5f ? t_haz : 0.0f);
        mp_write_obs(obs, agent_slot, p, base + 7u, active);
    }
    mp_zero_obs_pad(obs, agent_slot, p);
}

kernel void mp_env_init(
    device CoopRaftState*     states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint32_t M = p.num_envs >> 1u;
    if (tid >= M) return;
    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;
    CoopRaftState s;
    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 521ULL);
    cr_reset(&s, p.difficulty);
    cr_write_agent_obs(&s, obs, tid,     0u, p);
    cr_write_agent_obs(&s, obs, M + tid, 1u, p);
    states[tid] = s;
}

kernel void mp_env_step(
    device CoopRaftState*     states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]], // [num_envs, 2]: (move 0..4, grab 0..1)
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    uint32_t M = p.num_envs >> 1u;
    if (tid >= M) return;
    uint32_t a0 = tid;
    uint32_t a1 = M + tid;
    CoopRaftState s = states[tid];

    bool c_done = ((s.crate_done & 1u) != 0u);
    float prev_raft_d  = p2_dist(s.raft.x,  s.raft.y,  s.dock_x, s.dock_y);
    float prev_crate_d = p2_dist(s.crate.x, s.crate.y, s.dock_x, s.dock_y);
    float prev_a_obj[2];
    for (uint32_t i = 0u; i < 2u; ++i) {
        float dr = (s.raft_done == 0u) ? p2_dist(s.agents[i].x, s.agents[i].y, s.raft.x,  s.raft.y)  : 4.0f;
        float dc = (!c_done)           ? p2_dist(s.agents[i].x, s.agents[i].y, s.crate.x, s.crate.y) : 4.0f;
        prev_a_obj[i] = fmin(dr, dc);
    }

    int32_t moves[2] = { actions[a0 * 2u + 0u], actions[a1 * 2u + 0u] };
    int32_t grabs[2] = { actions[a0 * 2u + 1u], actions[a1 * 2u + 1u] };

    float fx[2] = {0.0f, 0.0f};
    float fy[2] = {0.0f, 0.0f};
    float ind_rew[2] = {0.0f, 0.0f};
    const float paddle_f = 6.2f;

    for (uint32_t i = 0u; i < 2u; ++i) {
        int32_t mv = moves[i];
        if (mv == 1)      fy[i] =  paddle_f;
        else if (mv == 2) fy[i] = -paddle_f;
        else if (mv == 3) fx[i] = -paddle_f;
        else if (mv == 4) fx[i] =  paddle_f;

        if (grabs[i] == 0) {
            s.grab[i] = -1;
        } else {
            // Keep existing valid grip or latch onto nearest reachable raft/crate!
            if (s.grab[i] == 0 && (s.raft_done != 0u || p2_dist(s.agents[i].x, s.agents[i].y, s.raft.x, s.raft.y) > 0.48f))
                s.grab[i] = -1;
            if (s.grab[i] == 1 && (c_done || p2_dist(s.agents[i].x, s.agents[i].y, s.crate.x, s.crate.y) > 0.44f))
                s.grab[i] = -1;
            if (s.grab[i] < 0) {
                float dr = (s.raft_done == 0u) ? p2_dist(s.agents[i].x, s.agents[i].y, s.raft.x,  s.raft.y)  : 9.0f;
                float dc = (!c_done)           ? p2_dist(s.agents[i].x, s.agents[i].y, s.crate.x, s.crate.y) : 9.0f;
                if (dr <= 0.36f && dr <= dc) {
                    s.grab[i] = 0;
                    if ((s.crate_done & 2u) == 0u) { s.crate_done |= 2u; ind_rew[i] += 0.6f; }
                } else if (dc <= 0.34f) {
                    s.grab[i] = 1;
                    if ((s.crate_done & 4u) == 0u) { s.crate_done |= 4u; ind_rew[i] += 0.6f; }
                }
            }
        }
    }

    // 2 physics sub-steps at 40 Hz using shaders/physics2d.h!
    const float dt = 0.025f;
    float hazard_hit[2] = {0.0f, 0.0f};
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        // Hydrodynamic river current + drag on all floating bodies
        p2_apply_fluid_current(&s.agents[0], s.cur_x, s.cur_y, 2.2f, 0.8f, dt);
        p2_apply_fluid_current(&s.agents[1], s.cur_x, s.cur_y, 2.2f, 0.8f, dt);
        if (s.raft_done == 0u) p2_apply_fluid_current(&s.raft,  s.cur_x, s.cur_y, 3.0f, 1.2f, dt);
        if (!c_done)           p2_apply_fluid_current(&s.crate, s.cur_x, s.cur_y, 2.0f, 0.8f, dt);
        p2_apply_fluid_current(&s.hazards[0], s.cur_x * 0.5f, s.cur_y * 0.5f, 0.45f, 0.2f, dt);
        p2_apply_fluid_current(&s.hazards[1], s.cur_x * 0.5f, s.cur_y * 0.5f, 0.45f, 0.2f, dt);

        // Active spring tow-ropes (grab joints)
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (s.grab[i] == 0 && s.raft_done == 0u) {
                p2_apply_spring_joint(&s.agents[i], &s.raft, 0.24f, 45.0f, 5.5f, 18.0f, dt, 0);
            } else if (s.grab[i] == 1 && !c_done) {
                p2_apply_spring_joint(&s.agents[i], &s.crate, 0.20f, 38.0f, 4.5f, 15.0f, dt, 0);
            }
        }

        // Semi-implicit Euler integration
        p2_integrate(&s.agents[0], fx[0], fy[0], dt, 0.45f);
        p2_integrate(&s.agents[1], fx[1], fy[1], dt, 0.45f);
        if (s.raft_done == 0u) p2_integrate(&s.raft,  0.0f, 0.0f, dt, 0.45f);
        if (!c_done)           p2_integrate(&s.crate, 0.0f, 0.0f, dt, 0.40f);
        p2_integrate(&s.hazards[0], 0.0f, 0.0f, dt, 0.08f);
        p2_integrate(&s.hazards[1], 0.0f, 0.0f, dt, 0.08f);

        // Rigid circle-circle collisions
        p2_collide_circle_circle(&s.agents[0], &s.agents[1]);
        if (s.raft_done == 0u) {
            p2_collide_circle_circle(&s.agents[0], &s.raft);
            p2_collide_circle_circle(&s.agents[1], &s.raft);
        }
        if (!c_done) {
            p2_collide_circle_circle(&s.agents[0], &s.crate);
            p2_collide_circle_circle(&s.agents[1], &s.crate);
            if (s.raft_done == 0u) p2_collide_circle_circle(&s.raft, &s.crate);
        }
        p2_collide_circle_circle(&s.hazards[0], &s.hazards[1]);
        for (uint32_t h = 0u; h < 2u; ++h) {
            if (p2_collide_circle_circle(&s.agents[0], &s.hazards[h])) hazard_hit[0] = 1.0f;
            if (p2_collide_circle_circle(&s.agents[1], &s.hazards[h])) hazard_hit[1] = 1.0f;
            if (s.raft_done == 0u) p2_collide_circle_circle(&s.raft,  &s.hazards[h]);
            if (!c_done)           p2_collide_circle_circle(&s.crate, &s.hazards[h]);
        }

        // Static rocky AABB shoal + arena wall containment
        p2_collide_circle_aabb(&s.agents[0],  s.shoal, 0.35f, 0.35f);
        p2_collide_circle_aabb(&s.agents[1],  s.shoal, 0.35f, 0.35f);
        if (s.raft_done == 0u) p2_collide_circle_aabb(&s.raft,  s.shoal, 0.30f, 0.45f);
        if (!c_done)           p2_collide_circle_aabb(&s.crate, s.shoal, 0.30f, 0.40f);
        p2_collide_circle_aabb(&s.hazards[0], s.shoal, 0.85f, 0.10f);
        p2_collide_circle_aabb(&s.hazards[1], s.shoal, 0.85f, 0.10f);

        p2_collide_arena_bounds(&s.agents[0],  -1.0f, -1.0f, 1.0f, 1.0f);
        p2_collide_arena_bounds(&s.agents[1],  -1.0f, -1.0f, 1.0f, 1.0f);
        if (s.raft_done == 0u) p2_collide_arena_bounds(&s.raft,  -1.0f, -1.0f, 1.0f, 1.0f);
        if (!c_done)           p2_collide_arena_bounds(&s.crate, -1.0f, -1.0f, 1.0f, 1.0f);
        p2_collide_arena_bounds(&s.hazards[0], -1.0f, -1.0f, 1.0f, 1.0f);
        p2_collide_arena_bounds(&s.hazards[1], -1.0f, -1.0f, 1.0f, 1.0f);
    }

    // Exploit-free potential-based team + individual shaping rewards
    float team_rew = -0.01f;
    if (s.raft_done == 0u) {
        float d = p2_dist(s.raft.x, s.raft.y, s.dock_x, s.dock_y);
        team_rew += 3.5f * (prev_raft_d - d);
        if (d < 0.25f) {
            s.raft_done = 1u;
            if (s.grab[0] == 0) s.grab[0] = -1;
            if (s.grab[1] == 0) s.grab[1] = -1;
            team_rew += 6.0f;
        }
    }
    if (!c_done) {
        float d = p2_dist(s.crate.x, s.crate.y, s.dock_x, s.dock_y);
        team_rew += 2.8f * (prev_crate_d - d);
        if (d < 0.23f) {
            s.crate_done |= 1u;
            c_done = true;
            if (s.grab[0] == 1) s.grab[0] = -1;
            if (s.grab[1] == 1) s.grab[1] = -1;
            team_rew += 4.5f;
        }
    }

    for (uint32_t i = 0u; i < 2u; ++i) {
        float dr = (s.raft_done == 0u) ? p2_dist(s.agents[i].x, s.agents[i].y, s.raft.x,  s.raft.y)  : 4.0f;
        float dc = (!c_done)           ? p2_dist(s.agents[i].x, s.agents[i].y, s.crate.x, s.crate.y) : 4.0f;
        float cur_d = fmin(dr, dc);
        // Pure potential shaping toward nearest unrescued cargo (cycle sum == 0!)
        ind_rew[i] += 0.35f * (prev_a_obj[i] - cur_d);
        if (hazard_hit[i] > 0.5f) ind_rew[i] -= 0.15f;
    }

    s.step += 1u;
    bool cleared = (s.raft_done != 0u && c_done);
    if (cleared) team_rew += 3.5f;
    bool done = cleared || (s.step >= CR_MAX_STEPS);

    float r0 = team_rew + ind_rew[0];
    float r1 = team_rew + ind_rew[1];
    s.ep_return += 0.5f * (r0 + r1);

    rew_out[a0]  = r0;
    rew_out[a1]  = r1;
    done_out[a0] = done ? 1.0f : 0.0f;
    done_out[a1] = done ? 1.0f : 0.0f;

    if (done) {
        float rescued = (float)(s.raft_done + (c_done ? 1u : 0u));
        gpu_record_episode_m(stats, s.ep_return, (float)s.step, rescued, cleared ? 1.0f : 0.0f, 0.0f, 0.0f);
        cr_reset(&s, p.difficulty);
    }
    cr_write_agent_obs(&s, obs_out, a0, 0u, p);
    cr_write_agent_obs(&s, obs_out, a1, 1u, p);
    states[tid] = s;
}

static inline float cr_seg_dist(float px, float py, float ax, float ay, float bx, float by) {
    float vx = bx - ax, vy = by - ay;
    float l2 = vx * vx + vy * vy;
    float t  = (l2 > 1e-6f) ? clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0f, 1.0f) : 0.0f;
    float cx = ax + t * vx, cy = ay + t * vy;
    return sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy));
}

kernel void mp_env_render(
    device const CoopRaftState* states [[buffer(0)]],
    device uchar4*              rgba   [[buffer(1)]],
    constant EnvKernelParams&   p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.render_w || gid.y >= p.render_h) return;
    CoopRaftState s = states[0];
    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 2.0f - 1.0f;
    float wy = 1.0f - ((float)gid.y + 0.5f) / (float)p.render_h * 2.0f;

    // Deep river water + animated current ripple bands
    float wave = sin((wx * 12.0f + wy * 6.0f) - (float)s.step * 0.22f);
    uchar4 col = (wave > 0.55f) ? uchar4(16, 48, 78, 255) : uchar4(11, 35, 60, 255);

    // Rescue dock pier (warm glowing harbor zone)
    float dd = p2_dist(wx, wy, s.dock_x, s.dock_y);
    if (dd < 0.24f) col = (dd > 0.19f) ? uchar4(74, 222, 128, 255) : uchar4(20, 83, 45, 255);

    // Static rocky AABB shoal
    if (wx >= s.shoal.min_x && wx <= s.shoal.max_x && wy >= s.shoal.min_y && wy <= s.shoal.max_y) {
        col = uchar4(100, 116, 139, 255);
    }

    // Active spring tow-ropes (bright golden lines!)
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (s.grab[i] == 0 && s.raft_done == 0u) {
            if (cr_seg_dist(wx, wy, s.agents[i].x, s.agents[i].y, s.raft.x, s.raft.y) < 0.018f)
                col = uchar4(250, 204, 21, 255);
        } else if (s.grab[i] == 1 && (s.crate_done & 1u) == 0u) {
            if (cr_seg_dist(wx, wy, s.agents[i].x, s.agents[i].y, s.crate.x, s.crate.y) < 0.018f)
                col = uchar4(250, 204, 21, 255);
        }
    }

    // Buoyant wooden raft (amber/brown) & stranded crate (emerald)
    if (s.raft_done == 0u && p2_dist(wx, wy, s.raft.x, s.raft.y) < s.raft.radius) {
        col = uchar4(217, 119, 6, 255);
    }
    if ((s.crate_done & 1u) == 0u && p2_dist(wx, wy, s.crate.x, s.crate.y) < s.crate.radius) {
        col = uchar4(52, 211, 153, 255);
    }

    // Drifting river boulders (coral red)
    for (uint32_t h = 0u; h < 2u; ++h) {
        if (p2_dist(wx, wy, s.hazards[h].x, s.hazards[h].y) < s.hazards[h].radius) {
            col = uchar4(239, 68, 68, 255);
        }
    }

    // Pip (sky cyan) & Kit (violet/magenta)
    if (p2_dist(wx, wy, s.agents[0].x, s.agents[0].y) < s.agents[0].radius) col = uchar4(56, 189, 248, 255);
    if (p2_dist(wx, wy, s.agents[1].x, s.agents[1].y) < s.agents[1].radius) col = uchar4(192, 132, 252, 255);

    rgba[gid.y * p.render_w + gid.x] = col;
}
