// @mp_env name=puffer_squared obs_dim=121 action_type=discrete action_dim=5 state_bytes=20 metrics=perf,score
//
// PufferLib 5.0's Squared (ocean/squared/squared.h at commit 64e45702080a4fd60873ba0fbd0de6f08a16520b), ported to a
// MetalPuffer GPU env plugin. Copyright (c) 2022 PufferAI, MIT License; the license text is in
// bench/cross-platform/reference/pufferlib/LICENSE. MetalPuffer's own Squared (--env squared) is a different env.
//
// PufferLib has no CUDA Squared: its trainer steps squared.h on CPU threads (src/pufferl.cu). The port follows
// squared.h statement by statement:
//   - config/squared.ini [env] size = 11: an 11x11 grid, the agent starts each episode in the centre cell (60)
//   - 121 observations, one per cell, row-major: empty 0, agent 1, target 2 (squared.h:24-26). Upstream stores bytes
//     and its trainer casts them to the network's precision (pufferl.cu:191-197, 801-809); here they are the same
//     values, stored as fp16 or fp32
//   - 5 actions in upstream's order: 0 noop, 1 down (row + 1), 2 up, 3 left (column - 1), 4 right. Any other value
//     moves nothing, as in upstream
//   - a step that ends with tick > 33 (3 * size) or off the grid gives -1 and ends the episode. That check comes
//     first, so stepping onto the target on tick 34 still gives -1. Stepping onto the target gives +1 and ends the
//     episode. Every other step gives 0
//   - a step that ends an episode resets the env inside the step, so its observation is the next episode's first
//   - the target cell is rand_r() % 121, drawn again while it is the centre. rand_r is glibc's, which is what
//     upstream's call computes on Linux, where PufferLib runs (macOS's rand_r is a different generator). Env i's
//     generator starts at i (pufferl.cu:1001) whatever the run's seed, and the first reset draws from it
//
// Upstream keeps the target only in its byte observation buffer and rewrites two cells per step. MetalPuffer gives
// every step a fresh observation slot, so the port keeps the target cell in its state and writes all 121 cells.
//
// Episode stats, as upstream's add_log records them: return = the final reward (+1 or -1; no other step is
// rewarded), length = ticks; metrics perf (1 when the target was reached, else 0) and score (the final reward).
//
// Parity with squared.h: bench/cross-platform/parity/squared_parity.mm (make -C bench/cross-platform test-squared).
// Train: ./metalpuffer --env-metal examples/puffer_squared.metal --num-envs 4096 --bptt 64 ...

#define PSQ_SIZE 11
#define PSQ_TILES (PSQ_SIZE * PSQ_SIZE)
#define PSQ_CENTER (PSQ_TILES / 2)
#define PSQ_MAX_TICK (3 * PSQ_SIZE)

#define PSQ_NOOP 0
#define PSQ_DOWN 1
#define PSQ_UP 2
#define PSQ_LEFT 3
#define PSQ_RIGHT 4

#define PSQ_EMPTY 0.0f
#define PSQ_AGENT 1.0f
#define PSQ_TARGET 2.0f

struct PufSquaredState {
    int32_t  r;
    int32_t  c;
    int32_t  tick;
    uint32_t rng;     // upstream's unsigned int rng, advanced by rand_r
    int32_t  target;  // cell of the target, which upstream keeps only in the observation buffer
};                    // 20 bytes

// glibc's rand_r (stdlib/rand_r.c): three steps of the 32-bit LCG next = next * 1103515245 + 12345, taking bits
// 16-26 of the first state, then bits 16-25 of the second and of the third, for a result in [0, 2^31).
static inline int psq_rand_r(thread uint32_t& seed) {
    uint32_t next = seed;
    next = next * 1103515245u + 12345u;
    uint32_t result = (next / 65536u) % 2048u;
    next = next * 1103515245u + 12345u;
    result = (result << 10) ^ ((next / 65536u) % 1024u);
    next = next * 1103515245u + 12345u;
    result = (result << 10) ^ ((next / 65536u) % 1024u);
    seed = next;
    return (int)result;
}

// squared.h:62
static inline void psq_reset(thread PufSquaredState& s) {
    s.r = PSQ_SIZE / 2;
    s.c = PSQ_SIZE / 2;
    s.tick = 0;
    int target_idx = 0;
    do {
        target_idx = psq_rand_r(s.rng) % PSQ_TILES;
    } while (target_idx == PSQ_CENTER);
    s.target = target_idx;
}

// squared.h:53 add_log, as MetalPuffer records an episode.
static inline void psq_record_episode(device EpisodeStatsBuf* stats, thread const PufSquaredState& s, float reward) {
    float perf = (reward > 0.0f) ? 1.0f : 0.0f;
    gpu_record_episode_m(stats, reward, (float)s.tick, perf, reward, 0.0f, 0.0f);
}

// squared.h:98. The observation is written from the state afterwards, which replaces upstream's two cell writes
// (the agent's old cell to empty, its new cell to agent).
static inline void psq_step(thread PufSquaredState& s, int action, thread float& reward, thread float& terminal,
                            device EpisodeStatsBuf* stats) {
    s.tick += 1;
    terminal = 0.0f;
    reward = 0.0f;

    if (action == PSQ_DOWN) {
        s.r += 1;
    } else if (action == PSQ_RIGHT) {
        s.c += 1;
    } else if (action == PSQ_UP) {
        s.r -= 1;
    } else if (action == PSQ_LEFT) {
        s.c -= 1;
    }

    if (s.tick > PSQ_MAX_TICK || s.r < 0 || s.c < 0 || s.r >= PSQ_SIZE || s.c >= PSQ_SIZE) {
        terminal = 1.0f;
        reward = -1.0f;
        psq_record_episode(stats, s, reward);
        psq_reset(s);
        return;
    }

    // Upstream tests obs[pos] == TARGET; the target is the only cell that holds TARGET.
    int pos = s.r * PSQ_SIZE + s.c;
    if (pos == s.target) {
        terminal = 1.0f;
        reward = 1.0f;
        psq_record_episode(stats, s, reward);
        psq_reset(s);
        return;
    }
}

static inline void psq_write_obs(thread const PufSquaredState& s, device mp_obs_t* obs, uint32_t tid,
                                 constant EnvKernelParams& p) {
    int agent = s.r * PSQ_SIZE + s.c;
    for (int i = 0; i < PSQ_TILES; i++) {
        float cell = PSQ_EMPTY;
        if (i == agent) {
            cell = PSQ_AGENT;
        } else if (i == s.target) {
            cell = PSQ_TARGET;
        }
        mp_write_obs(obs, tid, p, (uint32_t)i, cell);
    }
    mp_zero_obs_pad(obs, tid, p);
}

// env_setup and env_restart (pufferl.cu:998-1005, 1203-1212): env i's generator starts at i, then puf_reset.
kernel void mp_env_init(
    device PufSquaredState*   states [[buffer(0)]],
    device mp_obs_t*          obs    [[buffer(1)]],
    constant EnvKernelParams& p      [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    PufSquaredState s;
    s.rng = tid;
    psq_reset(s);
    psq_write_obs(s, obs, tid, p);
    states[tid] = s;
}

// One env of the CPU worker's step loop (pufferl.cu:1178-1184), one thread per env.
kernel void mp_env_step(
    device PufSquaredState*   states   [[buffer(0)]],
    device const int32_t*     actions  [[buffer(1)]],
    device mp_obs_t*          obs_out  [[buffer(2)]],
    device float*             rew_out  [[buffer(3)]],
    device float*             done_out [[buffer(4)]],
    device EpisodeStatsBuf*   stats    [[buffer(5)]],
    constant EnvKernelParams& p        [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.num_envs) return;
    PufSquaredState s = states[tid];
    float reward = 0.0f;
    float terminal = 0.0f;
    psq_step(s, actions[tid], reward, terminal, stats);
    rew_out[tid] = reward;
    done_out[tid] = terminal;
    psq_write_obs(s, obs_out, tid, p);
    states[tid] = s;
}
