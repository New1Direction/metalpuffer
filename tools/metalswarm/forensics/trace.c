// Untimed single-lane diagnostics only. The independently linked original
// object and the selected scorer use identical lane keys and model bytes.
#define _DARWIN_C_SOURCE
#include "breakout_ref.h"
#include "eval_policy.h"
#include "eval_protocol.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
enum {LANES=4};
#ifdef TRACE_PACKED
#include "policy.h"
#endif

#ifdef TRACE_DIRECT
void reset_slot(unsigned i, uint32_t rng, float* obs);
void step_slots(const float* actions, float* obs);
#elif defined(TRACE_PACKED)
const unsigned* slot_bricks(int i) {
    static BrefState now;
    bref_get_state(i,&now);
    return now.brick_mask;
}
#endif
static void emit(const void *x,size_t len) {
    if (fwrite(x,1,len,stdout)!=len) exit(5);
}
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    uint64_t seed=strtoull(argv[2],NULL,10);
    unsigned target=atoi(argv[3]),start=target & ~3u,i=target % 4;
    if (target>=1024) return 2;
    if (bref_create(4,"bench/cross-platform/reference/pufferlib/config/default.ini",
                     "bench/cross-platform/reference/pufferlib/config/breakout.ini")) return 3;
    char err[1024]={0};
#ifdef TRACE_PACKED
    Scorer fast={0};
    if (!open_scorer(&fast,argv[1],err,sizeof(err)) || fast.fallback) return 3;
#else
    EvalPolicyOptions op={32,1};
    EvalPolicy *ref=eval_policy_open(argv[1],LANES,&op,err,sizeof(err));
    if (!ref) return 3;
#endif
    _Static_assert(sizeof(BrefState)==72 && sizeof(BrefLog)==20,"trace layout");
    float obs[4*EVAL_OBS]={0},logits[4*3],actions[4]={0};
    uint8_t first[4]={1,1,1,1},active[4]={1,1,1,1};
    for (unsigned n=0;n<4;n++) {
        uint32_t rng=eval_env_rng(seed,start+n);
#ifdef TRACE_DIRECT
        reset_slot(n,rng,obs);
#else
        BrefState s;
        bref_get_state(n,&s);
        s.rng=rng;
        bref_set_state(n,&s);
#endif
    }
#ifndef TRACE_DIRECT
    bref_reset_all();
#endif
    for (unsigned step=0;step<36000;step++) {
#ifndef TRACE_DIRECT
        const uint16_t* source=bref_obs_bits();
        for(int n=0;n<4*EVAL_OBS;n++) {
            uint32_t bits=(uint32_t)source[n]<<16;
            memcpy(obs+n,&bits,4);
        }
#endif
#ifdef TRACE_PACKED
        forward(&fast,obs,first,logits);
#else
        eval_policy_forward(ref,obs,first,logits);
#endif
        for(unsigned n=0;n<4;++n) {
            if (!eval_logits_finite(logits+n*3)) return 4;
            actions[n]=active[n]?eval_sample_action(logits+n*3,eval_unit_draw(seed,start+n,step)):0;
        }
        emit(obs+i*EVAL_OBS,EVAL_OBS*4);
        emit(logits+i*3,12);
        emit(actions+i,4);
#ifdef TRACE_DIRECT
        step_slots(actions,obs);
#else
        bref_step_all(actions);
#endif
        BrefState s;
        BrefLog log;
        bref_get_state(i,&s);
        bref_get_log(i,&log);
        emit(&s,sizeof(s));
        emit(&log,sizeof(log));
        emit(bref_rewards()+i,4);
        emit(bref_terminals()+i,4);
        for(unsigned n=0;n<4;++n) {
            first[n]=bref_terminals()[n]>0.5f;
            if(first[n]) active[n]=0;
        }
        if(!active[i]) break;
    }
#ifdef TRACE_PACKED
    close_scorer(&fast);
#else
    eval_policy_close(ref);
#endif
    bref_destroy();
    return fflush(stdout)!=0;
}
