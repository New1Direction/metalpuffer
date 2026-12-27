// Recorded rounding witnesses. This program is linked only in a separate,
// untimed build test. No policy, launch seed, or replay state enters the scorer.
#include "breakout_ref.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { LANES = MS_LANES };
void step_slots(const float* actions, float* obs);

static const BrefState before[] = {
    // Seed 941323, game 595, decision 2308. Fusing the left-wall offset into ball_x loses two ULPs.
    {0,312,0,275.86163330078125f,1.5409897565841675f,5.10585880279541f,31,320,
     415,1,6,3,6921,3396846830u,{4294967295u,4294967287u,4278189887u,3071}},
    {0,312,0,278.5671081542969f,4.850194931030273f,2.2181191444396973f,31,320,
     849,1,5,4,13281,1268964434u,{4294705151u,4290772975u,4294967295u,4095}},
    {0,312,0,276.4136657714844f,3.0507969856262207f,4.3745951652526855f,31,320,
     856,1,7,3,21582,1747251992u,{4294967295u,4292870143u,4294967167u,4095}},
    {9.685754776000977e-08f,312,0,277.7393798828125f,2.8958070278167725f,4.478699684143066f,31,320,
     425,1,5,2,7590,2893229965u,{4294963199u,4294967295u,4294967295u,4095}}
};
static const BrefState after[] = {
    {31.000001907348633f,312,3.11572527885437f,266.49188232421875f,-2.548804521560669f,
     -4.684873580932617f,31,320,415,1,7,3,6924,3396846830u,{4294967295u,4294967287u,4278189887u,3071}},
    {31.000001907348633f,312,3.11572527885437f,269.1973571777344f,-2.548804521560669f,
     -4.684873580932617f,31,320,849,1,6,4,13284,1268964434u,{4294705151u,4290772975u,4294967295u,4095}},
    {31.000001907348633f,312,3.11572527885437f,267.0439147949219f,-2.548804521560669f,
     -4.684873580932617f,31,384,856,1,8,3,21585,1747251992u,{4294967295u,4292870143u,4294967167u,4095}},
    {31.000001907348633f,312,3.11572527885437f,268.36962890625f,-2.548804521560669f,
     -4.684873580932617f,31,320,425,1,6,2,7593,2893229965u,{4294963199u,4294967295u,4294967295u,4095}}
};

enum { CASES=sizeof(before)/sizeof(before[0]) };
_Static_assert(sizeof(before)==sizeof(after) && MS_LANES >= CASES, "incomplete coverage");

// Sparse encoding relies on the exact cooperative observation writer in
// the pinned CUDA source. It writes eight scalar slots and the brick bits.
// Check the unassigned slots at reset and after a real step. A changed
// reference must stop this build, never be "fixed" by changing observations.
static int compatible_obs(int i) {
    const uint16_t* obs=bref_obs_bits()+i*BREF_OBS_SIZE;
    if (obs[8] || obs[9]) return 0;
    for (int j=10;j<118;j++) if (obs[j]!=0 && obs[j]!=0x3f80) return 0;
    return 1;
}

int main(void) {
    if (bref_create(LANES,"bench/cross-platform/reference/pufferlib/config/default.ini",
                    "bench/cross-platform/reference/pufferlib/config/breakout.ini")) return 2;
    bref_reset_all();
    for (int i=0;i<LANES;i++) if (!compatible_obs(i)) {
        fprintf(stderr, "Sparse encoder incompatible with frozen reset observations\n");
        return 79;
    }
    const BrefLog zero = {0};
    float obs[LANES*BREF_OBS_SIZE], actions[LANES];
    for (int i=0;i<LANES;i++) {
        bref_set_state(i,&before[i%CASES]);
        bref_set_log(i,&zero);
        actions[i] = 2.0f;
    }
    step_slots(actions,obs);
    for (int i=0;i<LANES;i++) {
        if (!compatible_obs(i)) {
            fprintf(stderr, "Sparse encoder incompatible with frozen step observations\n");
            return 79;
        }
        BrefState state;
        BrefLog log;
        bref_get_state(i,&state);
        bref_get_log(i,&log);
        if (memcmp(&state,&after[i%CASES],sizeof state) || memcmp(&log,&zero,sizeof log) ||
            bref_rewards()[i] != 0 || bref_terminals()[i] != 0) {
            fprintf(stderr,"Frozen collision regression failed for lane %d, ball_x=%a\n",
                    i,(double)state.ball_x);
            return 77;
        }
        for (int k=i*BREF_OBS_SIZE;k<(i+1)*BREF_OBS_SIZE;k++) {
            uint32_t bits = (uint32_t)bref_obs_bits()[k]<<16;
            if (memcmp(obs+k,&bits,sizeof bits)) return 78;
        }
    }
    bref_destroy();
    printf("Frozen collision regression passed for %d lanes and %d witnesses\n",LANES,CASES);
    return 0;
}
