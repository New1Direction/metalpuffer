// Replace only the emulated grid dispatch in the reference on the CPU.
// Include the pinned translation unit so every physics operation, including
// the trig hooks and compiler contraction mode, is shared with the judge.
#define bref_step_all bref_step_grid
#include "breakout_ref.c"
#undef bref_step_all

_Static_assert(BREAKOUT_THREADS_PER_ENV == 8, "review observation mapping");
_Static_assert(NUM_ATNS == 1, "expected one scalar action");

void bref_step_all(const float* actions) {
    for (int i = 0; i < R.n; ++i) {
        Env* e = R.envs + i;
        float reward = 0, terminal = 0;
        for (int f = 0; f < d_bcfg.frameskip; ++f) {
            ++e->tick;
            gpu_breakout_step_frame(e, actions[i], &reward, &terminal);
        }
        R.rewards[i] = reward;
        R.terminals[i] = terminal;
        // Upstream launches exactly eight lanes, including for the scalar
        // fields. Do not fill the two unwritten slots using the scalar fallback.
        #pragma clang loop unroll(full)
        for (int lane = 0; lane < BREAKOUT_THREADS_PER_ENV; ++lane)
            gpu_breakout_compute_observations_coop(e, R.observations + (size_t)i * OBS_SIZE, lane,
                                                   BREAKOUT_THREADS_PER_ENV);
    }
}
