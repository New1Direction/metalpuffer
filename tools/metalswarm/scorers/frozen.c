// Use the original evaluator's already-compiled physics for *every* step.
// A second translation of the same physics can round collisions differently.
#include "breakout_ref.h"
#include "eval_protocol.h"
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>

enum { GAMES=1024, LANES=MS_LANES };
_Static_assert(EVAL_OBS==118 && EVAL_OBS==BREF_OBS_SIZE,"unsupported observations");
_Static_assert(sizeof(BrefState)==72 && sizeof(BrefLog)==20,"reference layout changed");
static struct {
    BrefState state;
    BrefLog log;
    float observation[EVAL_OBS];
} starts[GAMES];

static inline void expand_obs(float *out,const uint16_t *bits,int n) {
    int j=0;
    for (;j+8<=n;j+=8) {
        uint16x8_t b=vld1q_u16(bits+j);
        vst1q_f32(out+j,vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b),16)));
        vst1q_f32(out+j+4,vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b),16)));
    }
    for (;j<n;++j) {
        uint32_t x=(uint32_t)bits[j]<<16;
        memcpy(out+j,&x,sizeof x);
    }
}

// The cold scorer process performs the real 1,024 upstream resets under the
// original clock. Per-game state, logs and initial observations only live
// for this invocation. Each reset goes to one slot exactly once.
int init_games(uint64_t seed) {
    if (bref_create(GAMES,"bench/cross-platform/reference/pufferlib/config/default.ini",
                    "bench/cross-platform/reference/pufferlib/config/breakout.ini")) return 0;
    for(unsigned i=0;i<GAMES;i++) {
        BrefState state;
        bref_get_state(i,&state);
        state.rng=eval_env_rng(seed,i);
        bref_set_state(i,&state);
    }
    bref_reset_all();
    const uint16_t *src=bref_obs_bits();
    for(unsigned i=0;i<GAMES;i++) {
        bref_get_state(i,&starts[i].state);
        bref_get_log(i,&starts[i].log);
        expand_obs(starts[i].observation,src+i*EVAL_OBS,EVAL_OBS);
    }
    bref_destroy();
    return 1;
}

void reset_slot(unsigned i,unsigned game,float* obs) {
    if (i>=LANES || game>=GAMES) abort();
    bref_set_state(i,&starts[game].state);
    bref_set_log(i,&starts[game].log);
    memcpy(obs+i*EVAL_OBS,starts[game].observation,sizeof starts[game].observation);
#ifdef CHECK_BITS
    BrefState actual;
    BrefLog log;
    bref_get_state(i,&actual);
    bref_get_log(i,&log);
    if(memcmp(&actual,&starts[game].state,sizeof actual) ||
       memcmp(&log,&starts[game].log,sizeof log)) abort();
#endif
}

// The frozen kernel overwrites all rewards and terminals at every step.
// Consume the terminal array before issuing a new step for a recycled slot.
void step_slots(const float* actions,float* obs) {
    bref_step_all(actions);
    expand_obs(obs,bref_obs_bits(),LANES*EVAL_OBS);
}

const unsigned* slot_bricks(int i) {
    static BrefState state;
    bref_get_state(i,&state);
    return state.brick_mask;
}
