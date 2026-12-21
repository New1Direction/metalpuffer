// Replace only the emulated grid dispatch in the reference on the CPU.
// Include the pinned translation unit so every physics operation, including
// the trig hooks and compiler contraction mode, is shared with the judge.
#include "breakout_ref.c"
#include <arm_neon.h>

_Static_assert(BREAKOUT_THREADS_PER_ENV == 8, "review observation mapping");
_Static_assert(NUM_ATNS == 1, "expected one scalar action");

// The CUDA launch has eight lanes. Only the first eight scalar features
// are written. Slots 8 and 9 retain their reset bits. For [10,118) a set
// bit means destroyed. The BF16 representations of 0 and 1 are exact.
static inline void write_obs(const Env* e, float* dst, int changed) {
    obs_t obs[8];
    const GpuBreakoutConfig* c = &d_bcfg;
    gpu_breakout_store_obs(&obs[0], e->paddle_x / (float)c->width);
    gpu_breakout_store_obs(&obs[1], e->paddle_y / (float)c->height);
    gpu_breakout_store_obs(&obs[2], e->ball_x / (float)c->width);
    gpu_breakout_store_obs(&obs[3], e->ball_y / (float)c->height);
    gpu_breakout_store_obs(&obs[4], e->ball_vx / 512.0f);
    gpu_breakout_store_obs(&obs[5], e->ball_vy / 512.0f);
    gpu_breakout_store_obs(&obs[6], e->balls_fired / 5.0f);
    gpu_breakout_store_obs(&obs[7], e->score / 864.0f);
    uint16x8_t packed;
    memcpy(&packed, obs, sizeof(packed));
    vst1q_f32(dst, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(packed), 16)));
    vst1q_f32(dst+4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(packed), 16)));
    if (!changed) return;
    const uint32x4_t bits = {1,2,4,8};
    const uint32x4_t one = vreinterpretq_u32_f32(vdupq_n_f32(1));
    #pragma clang loop unroll(full)
    for (int k = 0; k < 108; k += 4) {
        uint32x4_t word = vdupq_n_u32(e->brick_mask[k >> 5] >> (k & 31));
        vst1q_f32(dst + 10 + k, vreinterpretq_f32_u32(vandq_u32(vtstq_u32(word, bits), one)));
    }
}

void step_slots(const float* actions, float* observations) {
    for (int i = 0; i < R.n; ++i) {
        Env* e = R.envs + i;
        uint32x4_t mask = vld1q_u32(e->brick_mask);
        float reward = 0, terminal = 0;
        for (int f = 0; f < d_bcfg.frameskip; ++f) {
            ++e->tick;
            gpu_breakout_step_frame(e, actions[i], &reward, &terminal);
        }
        R.rewards[i] = reward;
        R.terminals[i] = terminal;
        uint32x4_t delta = veorq_u32(mask, vld1q_u32(e->brick_mask));
        write_obs(e, observations + (size_t)i * OBS_SIZE, vmaxvq_u32(delta) != 0);
    }
}

// Refill just one slot. Reset both the RNG and log: subsequent games
// belong to distinct upstream environment IDs and each plays episode 0.
void reset_slot(unsigned i, uint32_t rng, float* observations) {
    Env* e = R.envs+i;
    memset(e, 0, sizeof(*e));
    e->rng = rng;
    e->num_agents = 1;
    e->num_balls = -1;
    gpu_breakout_reset_state(e);
    R.rewards[i] = R.terminals[i] = 0;
    float* out = observations + (size_t)i * OBS_SIZE;
    out[8] = out[9] = 0;
    write_obs(e, out, 1);
#ifdef CHECK_BITS
    // Use independent buffers so that one reset never clears a different
    // slot's pending terminal flag.
    Env fresh = {.rng=rng, .num_balls=-1, .num_agents=1};
    obs_t bits[OBS_SIZE] = {0};
    float reward = 0, terminal = 0;
    blockDim.x = BREAKOUT_BLOCK;
    blockIdx.x = 0;
    for (int t=0; t<BREAKOUT_BLOCK; ++t) {
        threadIdx.x = t;
        gpu_breakout_reset_kernel(&fresh, bits, &reward, &terminal, 1);
    }
    if (memcmp(e,&fresh,sizeof(fresh)) || reward || terminal) abort();
    for (int k=0; k<OBS_SIZE; ++k) {
        uint16_t b;
        memcpy(&b,bits+k,sizeof(b));
        uint32_t x = (uint32_t)b << 16;
        if (memcmp(out+k,&x,sizeof(x))) abort();
    }
#endif
}

const unsigned* slot_bricks(int lane) {
    return R.envs[lane].brick_mask;
}
