// The reference environment without its emulated launch grid. It includes the
// pinned translation unit, so all physics is the reference's own code. Only the
// loop over eight threads per environment and the dense observation are gone.
// `twin check` compares it with bref_step_all, state by state.
#include "breakout_ref.c"

_Static_assert(BREAKOUT_THREADS_PER_ENV == 8, "slots 8 and 9 are zero only with eight lanes");

void fast_step(const float* actions) {
    for (int i = 0; i < R.n; i++) {
        Env* e = &R.envs[i];
        float reward = 0.0f, terminal = 0.0f;
        for (int f = 0; f < d_bcfg.frameskip; f++) {
            e->tick += 1;
            gpu_breakout_step_frame(e, actions[i], &reward, &terminal);
        }
        R.rewards[i] = reward;
        R.terminals[i] = terminal;
    }
}

// The eight written scalars and the indices of the destroyed-brick inputs.
int fast_obs(int i, float* s, uint8_t* idx) {
    const Env* e = &R.envs[i];
    const GpuBreakoutConfig* c = &d_bcfg;
    const float x[8] = {e->paddle_x / (float)c->width, e->paddle_y / (float)c->height, e->ball_x / (float)c->width,
                        e->ball_y / (float)c->height, e->ball_vx / 512.0f, e->ball_vy / 512.0f,
                        e->balls_fired / 5.0f, e->score / 864.0f};
    for (int k = 0; k < 8; k++) {
        obs_t b;
        uint16_t h;
        gpu_breakout_store_obs(&b, x[k]);
        memcpy(&h, &b, sizeof h);
        const uint32_t w = (uint32_t)h << 16;
        memcpy(&s[k], &w, sizeof w);
    }
    int n = 0;
    for (int w = 0; w < BREF_BRICK_WORDS; w++) {
        for (uint32_t m = e->brick_mask[w]; m; m &= m - 1) idx[n++] = (uint8_t)(10 + 32 * w + __builtin_ctz(m));
    }
    return n;
}
