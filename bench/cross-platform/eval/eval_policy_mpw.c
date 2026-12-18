// MetalPuffer policies, run by MetalPuffer's own CPU inference runtime (runtime/puffernet.h) from a .mpw file made
// with `metalpuffer --convert <checkpoint> <file>.mpw`. The runtime clears an env's recurrent state when `done` is
// set for its step, which is how the trainer treats the first observation of an episode.
//
// The runtime's batched path computes envs in groups of SIMD_GROUP with NEON and any remainder one at a time, and
// the two paths round differently (by up to about 5e-6 in a logit). The batch is therefore padded to a whole number
// of groups with inert envs, so every env takes the same path and its logits never depend on the batch size
// (eval/eval_logits.c checks this bit for bit).
#include "eval_policy.h"
#include "puffernet.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIMD_GROUP 4

struct MpwPolicy {
    int n;      // envs the caller evaluates
    int n_pad;  // n rounded up to a whole number of SIMD groups
    int n_states;
    MPInferNet net;
    MPInferState* states;
    MPInferOut* outs;
    float* obs_pad;  // [n_pad][EVAL_OBS]; rows n.. stay zero
    uint8_t* first_pad;
};

static void release(MpwPolicy* p) {
    for (int i = 0; i < p->n_states; i++) mp_infer_state_free(&p->states[i]);
    free(p->states);
    free(p->outs);
    free(p->obs_pad);
    free(p->first_pad);
    mp_infer_free(&p->net);
    free(p);
}

MpwPolicy* mpw_policy_open(const char* path, int n_envs, char* err, size_t err_len) {
    MpwPolicy* p = calloc(1, sizeof *p);
    if (!p) {
        snprintf(err, err_len, "out of memory");
        return NULL;
    }
    if (!mp_infer_load_mpw(path, &p->net)) {
        snprintf(err, err_len, "cannot load MetalPuffer policy %s (expected a .mpw from metalpuffer --convert)", path);
        free(p);
        return NULL;
    }
    const MPInferHeader* h = &p->net.hdr;
    if (h->obs_dim != EVAL_OBS || h->action_type != MP_INFER_ACT_DISCRETE || h->actor_out_dim != EVAL_ACTIONS) {
        snprintf(err, err_len, "%s is not a Breakout policy: obs_dim %u, action_type %u, actor_out_dim %u", path,
                 h->obs_dim, h->action_type, h->actor_out_dim);
        release(p);
        return NULL;
    }
    p->n = n_envs;
    p->n_pad = (n_envs + SIMD_GROUP - 1) / SIMD_GROUP * SIMD_GROUP;
    p->states = calloc((size_t)p->n_pad, sizeof(MPInferState));
    p->outs = calloc((size_t)p->n_pad, sizeof(MPInferOut));
    p->obs_pad = calloc((size_t)p->n_pad * EVAL_OBS, sizeof(float));
    p->first_pad = calloc((size_t)p->n_pad, sizeof(uint8_t));
    if (!p->states || !p->outs || !p->obs_pad || !p->first_pad) {
        snprintf(err, err_len, "out of memory for %d envs", n_envs);
        release(p);
        return NULL;
    }
    for (int i = 0; i < p->n_pad; i++) {
        if (!mp_infer_state_init(&p->net, &p->states[i], (uint64_t)i + 1u)) {
            snprintf(err, err_len, "cannot allocate inference state for env %d", i);
            release(p);
            return NULL;
        }
        p->n_states = i + 1;
    }
    return p;
}

void mpw_policy_forward(MpwPolicy* p, const float* obs, const uint8_t* first, float* logits) {
    const float* batch_obs = obs;
    const uint8_t* batch_first = first;
    if (p->n_pad != p->n) {
        memcpy(p->obs_pad, obs, (size_t)p->n * EVAL_OBS * sizeof(float));
        memcpy(p->first_pad, first, (size_t)p->n);
        batch_obs = p->obs_pad;
        batch_first = p->first_pad;
    }
    // deterministic = 1 only skips the runtime's own sampling; the evaluator samples from these logits itself.
    mp_infer_step_batch(&p->net, p->states, batch_obs, NULL, batch_first, (uint32_t)p->n_pad, 1, p->outs);
    for (int i = 0; i < p->n; i++) {
        memcpy(logits + (size_t)i * EVAL_ACTIONS, p->outs[i].head_out, EVAL_ACTIONS * sizeof(float));
    }
}

void mpw_policy_close(MpwPolicy* p) { release(p); }
