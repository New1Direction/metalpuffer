// Include the two evaluator adapters so the diagnostic can observe their
// private recurrent states without adding a trace hook to the scoring build.
#include "eval_policy_mpw.c"
#include "eval_policy_puffer.c"
#include "eval_protocol.h"
#include "parity_common.h"

enum { N = 64, T = 64, H = 32, SEED = 610003 };
static void check(int ok) { if (!ok) exit(2); }

static void batch(FILE* f) {
    check(!bref_create(N,"bench/cross-platform/reference/pufferlib/config/default.ini",
                         "bench/cross-platform/reference/pufferlib/config/breakout.ini"));
    bref_reset_all();
    int prev[N] = {0};
    float obs[N*EVAL_OBS], actions[N], first[N];
    for (int t=-512;t<T;t++) {
        const uint16_t* bits=bref_obs_bits();
        for(int e=0;e<N;e++) {
            BrefState s;
            bref_get_state(e,&s);
            actions[e]=par_action(PAR_POLICY_MIXED,SEED,e,t+512,&s,&prev[e]);
            first[e]=!t || t==T-1 || t==16+e%16 || bref_terminals()[e]!=0;
        }
        if (t>=0) {
            for (int k=0;k<N*EVAL_OBS;k++) {
                uint32_t word=(uint32_t)bits[k]<<16;
                memcpy(obs+k,&word,4);
            }
            check(fwrite(obs,sizeof obs,1,f)==1 && fwrite(first,sizeof first,1,f)==1);
        }
        bref_step_all(actions);
    }
    bref_destroy();
}

int main(int argc,char** argv) {
    if (argc==2) {
        FILE* f=fopen(argv[1],"wb");
        check(f!=NULL); batch(f); return fclose(f)!=0;
    }
    if (argc!=6) return 2;
    FILE* f=fopen(argv[1],"rb");
    FILE* out=fopen(argv[2],"wb");
    int layers=atoi(argv[3]);
    check(f && out && layers>=1 && layers<=5);
    char err[1024]={0};
    MpwPolicy* mp=NULL;
    PufferPolicy* pp=NULL;
    if (!strcmp(argv[4],"mpw")) mp=mpw_policy_open(argv[5],N,err,sizeof err);
    else pp=puffer_policy_open(argv[5],N,H,layers,err,sizeof err);
    if (!mp && !pp) {fprintf(stderr,"%s\n",err);return 3;}
    float obs[N*EVAL_OBS], first[N], logits[N*3], hidden[5*N*H];
    uint8_t start[N];
    for(int t=0;t<T;t++) {
        check(fread(obs,sizeof obs,1,f)==1 && fread(first,sizeof first,1,f)==1);
        for(int e=0;e<N;e++) start[e]=first[e]!=0;
        if (mp) {
            mpw_policy_forward(mp,obs,start,logits);
            for(int l=0;l<layers;l++) for(int e=0;e<N;e++)
                memcpy(hidden+(l*N+e)*H,mp->states[e].h+l*H,H*sizeof(float));
        } else {
            puffer_policy_forward(pp,obs,start,logits);
            memcpy(hidden,pp->net->mingru->state,layers*N*H*sizeof(float));
        }
        int32_t actions[N], stochastic[N];
        for(int e=0;e<N;e++) {
            float* x=logits+3*e;
            check(eval_logits_finite(x));
            actions[e]=x[1]>x[0]?1:0;
            if(x[2]>x[actions[e]]) actions[e]=2;
            stochastic[e]=eval_sample_action(x,eval_unit_draw(SEED,e,t));
        }
        check(fwrite(logits,sizeof logits,1,out)==1 && fwrite(hidden,layers*N*H*4,1,out)==1);
        check(fwrite(actions,sizeof actions,1,out)==1 && fwrite(stochastic,sizeof stochastic,1,out)==1);
    }
    if(mp) mpw_policy_close(mp); else puffer_policy_close(pp);
    check(fgetc(f)==EOF);
    fclose(f);
    return fclose(out)!=0;
}
