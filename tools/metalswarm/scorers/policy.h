#pragma once
#include "puffernet.h"
#include "eval_policy.h"
#include "sparse.h"
#include "projection.h"

// Use the standard loader. Only the plain 118 -> 32 -> 3 study network
// takes the fixed path. The reference handles other architectures.
typedef struct {
    MPInferNet net;
    Encoder enc;
    float state[LANES][32];
    EvalPolicy* fallback;
} Scorer;

static int open_scorer(Scorer* p, const char* spec, char* err, size_t size) {
    if (!strncmp(spec, "mpw:", 4) && mp_infer_load_mpw(spec+4, &p->net)) {
        const MPInferHeader* h = &p->net.hdr;
        if (h->obs_dim == EVAL_OBS && h->hidden_size == 32 && h->num_layers == 1 &&
            h->action_type == MP_INFER_ACT_DISCRETE && h->actor_out_dim == 3 &&
            h->action_branches == 1 && h->branch_sizes[0] == 3 && !h->conv_c_in &&
            !h->has_obs_rms && !p->net.W_ent && h->arch_type == MP_INFER_ARCH_MINGRU &&
            prepare(&p->enc, p->net.W_enc)) return 1;
        mp_infer_free(&p->net);
    }
    EvalPolicyOptions opt = {32, 1};
    p->fallback = eval_policy_open(spec, LANES, &opt, err, size);
    return p->fallback != NULL;
}

static void close_scorer(Scorer* p) {
    if (p->fallback) eval_policy_close(p->fallback);
    else mp_infer_free(&p->net);
}

static void forward(Scorer* p, const float* obs, const uint8_t* first, float* logits) {
    if (p->fallback) {
        eval_policy_forward(p->fallback, obs, first, logits);
        return;
    }
    const MPInferNet* n = &p->net;
    for (int i = 0; i < LANES; i += 4) {
        float x[4*32], q[4*96], h[4*32];
        for(int j=0;j<4;j++)
            encode(&p->enc, i+j, obs+(i+j)*118, n->b_enc, x+j*32);
#ifdef CHECK_BITS
        float expected[4*32];
        mp_infer_gemm4_neon(n->W_enc, n->b_enc, obs + i*118, 118, expected, 32, 32, 118, 1);
        if (memcmp(expected,x,sizeof(expected))) {
            fprintf(stderr,"encoder bits differ\n");
            _exit(77);
        }
#endif
        projection(n->W_blk[0], n->b_blk[0], x, q);
#ifdef CHECK_BITS
        float ref_q[4*96];
        mp_infer_gemm4_neon(n->W_blk[0], n->b_blk[0], expected, 32, ref_q, 96, 96, 32, 0);
        if (memcmp(ref_q,q,sizeof(ref_q))) {
            fprintf(stderr,"projection bits differ\n");
            _exit(77);
        }
#endif
        for (int j = 0; j < 4; ++j)
            mp_infer_mingru_hw_step(q+j*96, x+j*32, p->state[i+j], h+j*32, 32, first[i+j]);
        mp_infer_gemm4_neon(n->W_actor, n->b_actor, h, 32, logits+i*3, 3, 3, 32, 0);
    }
}
