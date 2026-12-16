// PufferLib checkpoints, run by upstream's own CPU network code: src/puffercpu.c, included unmodified. Without
// PUFFERCPU_EVAL_MAIN it compiles only its network functions; its env-specific part is inside that #ifdef.
// Architecture, from that file and src/algo.cu: Linear encoder (no bias, no activation) -> num_layers MinGRU layers
// -> Linear decoder whose last output is the value. The checkpoint is the trainer's fp32 master weights in registration order: encoder,
// decoder, then each MinGRU layer's (3*hidden x hidden) projection.
#include "pufferlib/src/puffercpu.c"

#include "eval_policy.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct PufferPolicy {
    int n;
    Weights* weights;
    PufferNet* net;
    float* terminals;
};

static int align8(int n) { return (n + 7) & ~7; }

// The tensor sizes upstream reads (get_weights_aligned pads each tensor to 8 floats).
static long expected_floats(int input_dim, int hidden, int layers, int actions) {
    long n = align8(hidden * input_dim);
    n = align8((int)n + (actions + 1) * hidden);
    for (int l = 0; l < layers; l++) n = align8((int)n + 3 * hidden * hidden);
    return n;
}

PufferPolicy* puffer_policy_open(const char* path, int n_envs, int hidden, int layers, char* err, size_t err_len) {
    if (hidden <= 0 || layers <= 0) {
        snprintf(err, err_len, "PufferLib policy needs a positive hidden size and layer count");
        return NULL;
    }
    FILE* f = fopen(path, "rb");
    if (!f) {
        snprintf(err, err_len, "cannot open PufferLib checkpoint %s", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fclose(f);
    const long want = expected_floats(EVAL_OBS, hidden, layers, EVAL_ACTIONS);
    if (bytes != want * (long)sizeof(float)) {
        snprintf(err, err_len, "%s holds %ld bytes; hidden %d, %d layers needs %ld floats (%ld bytes)", path, bytes,
                 hidden, layers, want, want * (long)sizeof(float));
        return NULL;
    }
    PufferPolicy* p = calloc(1, sizeof *p);
    p->n = n_envs;
    p->weights = load_weights(path);
    if (!p->weights) {
        snprintf(err, err_len, "cannot read %s", path);
        free(p);
        return NULL;
    }
    int logit_sizes[1] = {EVAL_ACTIONS};
    p->net = make_puffernet(p->weights, n_envs, EVAL_OBS, hidden, layers, logit_sizes, 1);
    p->terminals = calloc((size_t)n_envs, sizeof(float));
    return p;
}

void puffer_policy_forward(PufferPolicy* p, const float* obs, const uint8_t* first, float* logits) {
    for (int i = 0; i < p->n; i++) p->terminals[i] = first[i] ? 1.0f : 0.0f;
    // forward_puffernet's steps, stopping before it samples: the evaluator samples for every policy alike.
    mingru_zero_term(p->net->mingru, p->terminals);
    linear(p->net->encoder, (float*)obs);
    mingru(p->net->mingru, p->net->encoder->output);
    linear(p->net->decoder, p->net->mingru->output);
    const float* out = p->net->decoder->output;
    for (int i = 0; i < p->n; i++) {
        memcpy(logits + (size_t)i * EVAL_ACTIONS, out + (size_t)i * (EVAL_ACTIONS + 1), EVAL_ACTIONS * sizeof(float));
    }
}

void puffer_policy_close(PufferPolicy* p) {
    free_puffernet(p->net);
    free(p->weights);
    free(p->terminals);
    free(p);
}
