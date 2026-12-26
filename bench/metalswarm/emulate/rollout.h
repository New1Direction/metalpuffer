// What the driver and a compiled kernel agree on.
#pragma once
#include <stdint.h>

struct Shape { uint32_t B, T, L, O, K, obs_dim, state_bytes, rows; };
struct Mode { bool copy_prev, boot, zero_copy, rms, deterministic; };
struct Buffers {
    void *states, *stats, *rngs;
    void *obs, *prev_obs, *h_state, *h0;
    int32_t *actions;
    float *logprobs, *values, *rewards, *dones, *prev_dones, *last_value;
    uint8_t *masks, *prev_masks;
    void *w16;
    float *w32, *rms_mean, *rms_inv;
};
using Rollout = void (*)(const Shape &, const Mode &, const Buffers &, uint64_t order);
using Init = void (*)(const Shape &, const Buffers &);
