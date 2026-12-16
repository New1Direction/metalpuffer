// Dispatches a policy spec ("uniform", "puffer:<path>", "mpw:<path>") to its engine's backend.
#include "eval_policy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct EvalPolicy {
    const char* kind;
    int n;
    PufferPolicy* puffer;
    MpwPolicy* mpw;
};

static const char* after_prefix(const char* spec, const char* prefix) {
    const size_t k = strlen(prefix);
    return strncmp(spec, prefix, k) == 0 ? spec + k : NULL;
}

EvalPolicy* eval_policy_open(const char* spec, int n_envs, const EvalPolicyOptions* opt, char* err, size_t err_len) {
    if (n_envs <= 0) {
        snprintf(err, err_len, "need at least one env");
        return NULL;
    }
    EvalPolicy* p = calloc(1, sizeof *p);
    p->n = n_envs;
    const char* path = NULL;
    if (strcmp(spec, "uniform") == 0) {
        p->kind = "uniform";
    } else if ((path = after_prefix(spec, "puffer:")) != NULL && *path) {
        p->kind = "pufferlib";
        p->puffer = puffer_policy_open(path, n_envs, opt->puffer_hidden, opt->puffer_layers, err, err_len);
    } else if ((path = after_prefix(spec, "mpw:")) != NULL && *path) {
        p->kind = "metalpuffer";
        p->mpw = mpw_policy_open(path, n_envs, err, err_len);
    } else {
        snprintf(err, err_len, "unknown policy '%s' (expected uniform, puffer:<checkpoint> or mpw:<file.mpw>)", spec);
        free(p);
        return NULL;
    }
    if (path && !p->puffer && !p->mpw) {
        free(p);
        return NULL;
    }
    return p;
}

void eval_policy_forward(EvalPolicy* p, const float* obs, const uint8_t* first, float* logits) {
    if (p->puffer) {
        puffer_policy_forward(p->puffer, obs, first, logits);
    } else if (p->mpw) {
        mpw_policy_forward(p->mpw, obs, first, logits);
    } else {
        memset(logits, 0, (size_t)p->n * EVAL_ACTIONS * sizeof(float));
    }
}

const char* eval_policy_kind(const EvalPolicy* p) { return p->kind; }

void eval_policy_close(EvalPolicy* p) {
    if (p->puffer) puffer_policy_close(p->puffer);
    if (p->mpw) mpw_policy_close(p->mpw);
    free(p);
}
