// Replace only the emulated grid dispatch in the reference on the CPU.
// Include the pinned translation unit so every physics operation, including
// the trig hooks and compiler contraction mode, is shared with the judge.
#define bref_step_all bref_step_grid
#include "breakout_ref.c"
#undef bref_step_all
#include <arm_neon.h>

_Static_assert(BREAKOUT_THREADS_PER_ENV == 8, "review observation mapping");
_Static_assert(NUM_ATNS == 1, "expected one scalar action");

// The CUDA launch has eight lanes. Only the first eight scalar features
// are written. Slots 8 and 9 retain their reset bits. For [10,118) a set
// bit means destroyed. The BF16 representations of 0 and 1 are exact.
static inline void write_obs(const Env* e, obs_t* obs) {
    const GpuBreakoutConfig* c = &d_bcfg;
    gpu_breakout_store_obs(&obs[0], e->paddle_x / (float)c->width);
    gpu_breakout_store_obs(&obs[1], e->paddle_y / (float)c->height);
    gpu_breakout_store_obs(&obs[2], e->ball_x / (float)c->width);
    gpu_breakout_store_obs(&obs[3], e->ball_y / (float)c->height);
    gpu_breakout_store_obs(&obs[4], e->ball_vx / 512.0f);
    gpu_breakout_store_obs(&obs[5], e->ball_vy / 512.0f);
    gpu_breakout_store_obs(&obs[6], e->balls_fired / 5.0f);
    gpu_breakout_store_obs(&obs[7], e->score / 864.0f);
    const uint16x8_t bits = {1,2,4,8,16,32,64,128};
    const uint16x8_t one = vdupq_n_u16(0x3f80u);
    #pragma clang loop unroll(full)
    for (int k = 0; k < 108; k += 8) {
        uint16x8_t word = vdupq_n_u16((uint16_t)(e->brick_mask[k >> 5] >> (k & 31)));
        uint16x8_t group = vandq_u16(vtstq_u16(word, bits), one);
        memcpy(obs + 10 + k, &group, k < 104 ? 16 : 8);
    }
}

void bref_step_all(const float* actions) {
    if (d_bcfg.num_bricks != 108) {
        bref_step_grid(actions);
        return;
    }
    for (int i = 0; i < R.n; ++i) {
        Env* e = R.envs + i;
        float reward = 0, terminal = 0;
        for (int f = 0; f < d_bcfg.frameskip; ++f) {
            ++e->tick;
            gpu_breakout_step_frame(e, actions[i], &reward, &terminal);
        }
        R.rewards[i] = reward;
        R.terminals[i] = terminal;
        write_obs(e, R.observations + (size_t)i * OBS_SIZE);
    }
}

// Refill just one slot. Reset both the RNG and log: subsequent games
// belong to distinct upstream environment IDs and each plays episode 0.
void reset_slot(unsigned i, uint32_t rng) {
    Env* e = R.envs+i;
    memset(e, 0, sizeof(*e));
    e->rng = rng;
    e->num_agents = 1;
    e->num_balls = -1;
    gpu_breakout_reset_state(e);
    R.rewards[i] = R.terminals[i] = 0;
    write_obs(e, R.observations + (size_t)i * OBS_SIZE);
}
