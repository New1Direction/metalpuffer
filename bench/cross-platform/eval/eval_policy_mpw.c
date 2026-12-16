// MetalPuffer policies, run by MetalPuffer's own CPU inference runtime (runtime/puffernet.h) from a .mpw file made
// with `metalpuffer --convert <checkpoint> <file>.mpw`. The runtime clears an env's recurrent state when `done` is
// set for its step, which is how the trainer treats the first observation of an episode.
#include "eval_policy.h"
#include "puffernet.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct MpwPolicy {
    int n;
    MPInferNet net;
    MPInferState* states;
};

MpwPolicy* mpw_policy_open(const char* path, int n_envs, char* err, size_t err_len) {
    MpwPolicy* p = calloc(1, sizeof *p);
    if (!mp_infer_load_mpw(path, &p->net)) {
        snprintf(err, err_len, "cannot load MetalPuffer policy %s (expected a .mpw from metalpuffer --convert)", path);
        free(p);
        return NULL;
    }
    const MPInferHeader* h = &p->net.hdr;
    if (h->obs_dim != EVAL_OBS || h->action_type != MP_INFER_ACT_DISCRETE || h->actor_out_dim != EVAL_ACTIONS) {
        snprintf(err, err_len, "%s is not a Breakout policy: obs_dim %u, action_type %u, actor_out_dim %u", path,
                 h->obs_dim, h->action_type, h->actor_out_dim);
        mp_infer_free(&p->net);
        free(p);
        return NULL;
    }
    p->n = n_envs;
    p->states = calloc((size_t)n_envs, sizeof(MPInferState));
    for (int i = 0; i < n_envs; i++) {
        if (!mp_infer_state_init(&p->net, &p->states[i], (uint64_t)i + 1u)) {
            snprintf(err, err_len, "cannot allocate inference state for env %d", i);
            for (int j = 0; j < i; j++) mp_infer_state_free(&p->states[j]);
            free(p->states);
            mp_infer_free(&p->net);
            free(p);
            return NULL;
        }
    }
    return p;
}

void mpw_policy_forward(MpwPolicy* p, const float* obs, const uint8_t* first, float* logits) {
    for (int i = 0; i < p->n; i++) {
        MPInferOut out;
        // deterministic = 1 only skips the runtime's own sampling; the logits are the same either way.
        mp_infer_step(&p->net, &p->states[i], obs + (size_t)i * EVAL_OBS, first[i], 1, &out);
        memcpy(logits + (size_t)i * EVAL_ACTIONS, out.head_out, EVAL_ACTIONS * sizeof(float));
    }
}

void mpw_policy_close(MpwPolicy* p) {
    for (int i = 0; i < p->n; i++) mp_infer_state_free(&p->states[i]);
    free(p->states);
    mp_infer_free(&p->net);
    free(p);
}
