#pragma once
#include "puffernet.h"
#include "eval_policy.h"
#include "sparse.h"
#include "projection.h"

// Keep the pinned MPW loader and NEON reduction order. A single layer,
// no auxiliary features, no observation normalization, three actions.
// Every supported width has the same independent state and logit probe.
typedef struct {
    MPInferNet net;
    Encoder enc;
    // An exact, contiguous submatrix is useful when training produced
    // entire zero columns. The full 118-column model is always loaded.
    uint32_t prefix;
    _Alignas(64) float w_prefix[64 * 32];
    float state[LANES][64];
    EvalPolicy* fallback;
} Scorer;

// Only remove complete trailing groups with exactly zero coefficients in
// every row. This is a property of the loaded model, never an observation
// threshold. The original reduction uses four FMA chains, then the bias,
// then the scalar tail. No nonzero term is reordered across any of them.
static void prepare_prefix(Scorer* p) {
    const uint32_t h = p->net.hdr.hidden_size;
    const float* w = p->net.W_enc;
    uint32_t active = 8u;
    for (uint32_t i = 0; i < h; ++i) {
        const float* row = w + i * EVAL_OBS;
        for (uint32_t c = active; c < EVAL_OBS; ++c) {
            if (row[c] != 0.0f) {
                if (c >= 32u) return;
                active = (c + 4u) & ~3u;
            }
        }
    }
    p->prefix = active;
    for (uint32_t i = 0; i < h; ++i)
        memcpy(p->w_prefix + i * active, w + i * EVAL_OBS, active * sizeof(float));
}

static int open_scorer(Scorer* p, const char* spec, char* err, size_t size) {
    if (!strncmp(spec, "mpw:", 4) && mp_infer_load_mpw(spec+4, &p->net)) {
        const MPInferHeader* h = &p->net.hdr;
        if (h->obs_dim == EVAL_OBS && h->hidden_size && h->hidden_size <= 64 && !(h->hidden_size % 4) &&
            h->num_layers == 1 && h->loop_depth == 1 &&
            h->action_type == MP_INFER_ACT_DISCRETE && h->actor_out_dim == 3 &&
            h->action_branches == 1 && h->branch_sizes[0] == 3 && !h->conv_c_in &&
            !h->has_obs_rms && !p->net.W_ent &&
            (h->arch_type == MP_INFER_ARCH_MINGRU || h->arch_type == MP_INFER_ARCH_MLP) &&
            (h->hidden_size != 32 || prepare(&p->enc, p->net.W_enc))) {
            prepare_prefix(p);
            return 1;
        }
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

// The standard four-agent kernels process four complete vectors at a time.
// The caller samples only after all logits are finite. In particular, the
// feed-forward case never reads a recurrent state or the critic head.
static inline void plain(Scorer* p, const float* obs, const uint8_t* first,
                         float* logits, uint32_t h) {
    const MPInferNet* n = &p->net;
    const int mlp = n->hdr.arch_type == MP_INFER_ARCH_MLP;
    for (int i = 0; i < LANES; i += 4) {
        float x[4*64], y[4*64], q[4*3*64];
        if (p->prefix) {
            if (p->prefix == 8u)
                mp_infer_gemm4_neon(p->w_prefix, n->b_enc, obs+i*EVAL_OBS, EVAL_OBS, x, h, h, 8u, 1);
            else
                mp_infer_gemm4_neon(p->w_prefix, n->b_enc, obs+i*EVAL_OBS, EVAL_OBS, x, h, h, p->prefix, 1);
#ifdef CHECK_BITS
            float dense[4*64];
            mp_infer_gemm4_neon(n->W_enc, n->b_enc, obs+i*EVAL_OBS, EVAL_OBS, dense, h, h, EVAL_OBS, 1);
            if (memcmp(x, dense, 4*h*sizeof(float))) {
                fprintf(stderr, "sparse encoder mismatch (K=%u H=%u)\n", p->prefix, h);
                _exit(77);
            }
#endif
        } else if (h == 32) {
            for (int j = 0; j < 4; ++j)
                encode(&p->enc, i+j, obs+(i+j)*EVAL_OBS, n->b_enc, x+j*32);
        } else {
            mp_infer_gemm4_neon(n->W_enc, n->b_enc, obs+i*EVAL_OBS, EVAL_OBS, x, h, h, EVAL_OBS, 1);
        }
        if (mlp) {
            mp_infer_gemm4_neon(n->W_blk[0], n->b_blk[0], x, h, y, h, h, h, 1);
        } else {
            mp_infer_gemm4_neon(n->W_blk[0], n->b_blk[0], x, h, q, 3*h, 3*h, h, 0);
            for (int j = 0; j < 4; ++j)
                mp_infer_mingru_hw_step(q+j*3*h, x+j*h, p->state[i+j], y+j*h, h, first[i+j]);
        }
        mp_infer_gemm4_neon(n->W_actor, n->b_actor, y, h, logits+i*3, 3, 3, h, 0);
    }
}

static void forward(Scorer* p, const float* obs, const uint8_t* first, float* logits) {
    if (p->fallback) {
        eval_policy_forward(p->fallback, obs, first, logits);
        return;
    }
    const MPInferNet* n = &p->net;
    if (p->prefix || n->hdr.hidden_size != 32 || n->hdr.arch_type == MP_INFER_ARCH_MLP) {
        plain(p, obs, first, logits, n->hdr.hidden_size);
        return;
    }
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
