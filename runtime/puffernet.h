#ifndef METALPUFFER_RUNTIME_PUFFERNET_H
#define METALPUFFER_RUNTIME_PUFFERNET_H

// Zero-dependency single-header C11 inference runtime for metalpuffer PufferNet (.mpw).
// Runs anywhere (macOS, Linux, Windows, iOS, WASM, embedded) with only libc + libm.
//
// Usage:
//   #include "runtime/puffernet.h"
//   MPInferNet net;
//   mp_infer_load_mpw("policy.mpw", &net);
//   MPInferState st;
//   mp_infer_state_init(&net, &st);
//   MPInferOut out;
//   mp_infer_step(&net, &st, obs, /*done=*/0, /*deterministic=*/1, &out);

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MP_INFER_ACT_DISCRETE      0u
#define MP_INFER_ACT_MULTIDISCRETE 1u
#define MP_INFER_ACT_CONTINUOUS    2u
#define MP_INFER_MAX_BRANCHES      8u
#define MP_INFER_MAX_HEAD_DIM      32u
#define MP_INFER_MAX_CONT_DIM      16u
#define MP_INFER_MAX_LAYERS        8u
#define MP_INFER_MPW_MAGIC         0x3157504Du

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t obs_dim;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MP_INFER_MAX_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t has_obs_rms;
} MPInferHeader;

typedef struct {
    MPInferHeader hdr;
    float*        blob;     // single contiguous allocation holding all weights
    const float*  rms_mean;
    const float*  rms_inv_std;
    const float*  W_enc;
    const float*  b_enc;
    const float*  W_blk[MP_INFER_MAX_LAYERS];
    const float*  b_blk[MP_INFER_MAX_LAYERS];
    const float*  W_actor;
    const float*  b_actor;
    const float*  log_std;
    const float*  W_critic;
    const float*  b_critic;
} MPInferNet;

typedef struct {
    float*   h;     // [L * H] recurrent hidden states
    float*   buf;   // reusable scratch: obs_dim + 2*H + 3*H
    uint64_t rng_state;
    uint64_t rng_inc;
} MPInferState;

typedef struct {
    int32_t actions_i32[MP_INFER_MAX_BRANCHES];
    float   actions_f32[MP_INFER_MAX_CONT_DIM];
    float   head_out[MP_INFER_MAX_HEAD_DIM];
    float   value;
} MPInferOut;

static inline float mp_infer_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float mp_infer_clamp(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline uint32_t mp_infer_pcg_next(MPInferState* st) {
    uint64_t oldstate = st->rng_state;
    st->rng_state = oldstate * 6364136223846793005ULL + (st->rng_inc | 1ULL);
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

static inline float mp_infer_uniform(MPInferState* st) {
    return (float)(mp_infer_pcg_next(st) >> 8u) * (1.0f / 16777216.0f);
}

static inline void mp_infer_free(MPInferNet* net) {
    if (net && net->blob) {
        free(net->blob);
        memset(net, 0, sizeof(*net));
    }
}

static inline int mp_infer_load_mpw_mem(const void* data, size_t size, MPInferNet* net) {
    memset(net, 0, sizeof(*net));
    if (!data || size < sizeof(MPInferHeader)) return 0;

    memcpy(&net->hdr, data, sizeof(MPInferHeader));
    const MPInferHeader* h = &net->hdr;
    if (h->magic != MP_INFER_MPW_MAGIC || h->version != 1u ||
        h->obs_dim == 0u || h->hidden_size == 0u ||
        h->num_layers > MP_INFER_MAX_LAYERS ||
        h->actor_out_dim == 0u || h->actor_out_dim > MP_INFER_MAX_HEAD_DIM) {
        return 0;
    }

    size_t D = h->obs_dim;
    size_t H = h->hidden_size;
    size_t L = h->num_layers;
    size_t O = h->actor_out_dim;

    size_t total_floats = 0;
    if (h->has_obs_rms) total_floats += 2u * D;
    total_floats += H * D + H;
    total_floats += L * (3u * H * H + 3u * H);
    total_floats += O * H + O;
    if (h->action_type == MP_INFER_ACT_CONTINUOUS) total_floats += h->action_branches;
    total_floats += H + 1u;

    if (size < sizeof(MPInferHeader) + total_floats * sizeof(float)) return 0;

    net->blob = (float*)malloc(total_floats * sizeof(float));
    if (!net->blob) return 0;
    memcpy(net->blob, (const uint8_t*)data + sizeof(MPInferHeader), total_floats * sizeof(float));

    const float* p = net->blob;
    if (h->has_obs_rms) {
        net->rms_mean    = p; p += D;
        net->rms_inv_std = p; p += D;
    }
    net->W_enc = p; p += H * D;
    net->b_enc = p; p += H;
    for (size_t l = 0; l < L; ++l) {
        net->W_blk[l] = p; p += 3u * H * H;
        net->b_blk[l] = p; p += 3u * H;
    }
    net->W_actor = p; p += O * H;
    net->b_actor = p; p += O;
    if (h->action_type == MP_INFER_ACT_CONTINUOUS) {
        net->log_std = p; p += h->action_branches;
    }
    net->W_critic = p; p += H;
    net->b_critic = p;
    return 1;
}

static inline int mp_infer_load_mpw(const char* path, MPInferNet* net) {
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) {
        fclose(f);
        return 0;
    }
    void* raw = malloc((size_t)fsz);
    if (!raw) {
        fclose(f);
        return 0;
    }
    int ok = (fread(raw, 1, (size_t)fsz, f) == (size_t)fsz) &&
             mp_infer_load_mpw_mem(raw, (size_t)fsz, net);
    free(raw);
    fclose(f);
    return ok;
}

static inline int mp_infer_state_init(const MPInferNet* net, MPInferState* st, uint64_t seed) {
    memset(st, 0, sizeof(*st));
    size_t L = net->hdr.num_layers;
    size_t H = net->hdr.hidden_size;
    size_t D = net->hdr.obs_dim;
    size_t h_elems = (L > 0 ? L * H : 1u);
    st->h = (float*)calloc(h_elems, sizeof(float));
    st->buf = (float*)calloc(D + 5u * H, sizeof(float));
    if (!st->h || !st->buf) {
        free(st->h);
        free(st->buf);
        st->h = NULL;
        st->buf = NULL;
        return 0;
    }
    st->rng_state = seed ^ 0x853C49E6748FEA9BULL;
    st->rng_inc   = 0xDA3E39CB94B95BDBULL;
    (void)mp_infer_pcg_next(st);
    return 1;
}

static inline void mp_infer_state_reset(const MPInferNet* net, MPInferState* st) {
    if (st && st->h && net->hdr.num_layers > 0) {
        memset(st->h, 0, (size_t)net->hdr.num_layers * net->hdr.hidden_size * sizeof(float));
    }
}

static inline void mp_infer_state_free(MPInferState* st) {
    if (st) {
        free(st->h);
        free(st->buf);
        memset(st, 0, sizeof(*st));
    }
}

static inline void mp_infer_step(
    const MPInferNet* net,
    MPInferState*     st,
    const float*      obs,
    int               done,
    int               deterministic,
    MPInferOut*       out
) {
    const uint32_t D = net->hdr.obs_dim;
    const uint32_t H = net->hdr.hidden_size;
    const uint32_t L = net->hdr.num_layers;
    const uint32_t O = net->hdr.actor_out_dim;

    float* x_obs = st->buf;
    float* x_a   = x_obs + D;
    float* x_b   = x_a + H;
    float* proj  = x_b + H;

    if (net->hdr.has_obs_rms) {
        for (uint32_t d = 0; d < D; ++d) {
            x_obs[d] = mp_infer_clamp((obs[d] - net->rms_mean[d]) * net->rms_inv_std[d], -10.0f, 10.0f);
        }
    } else {
        memcpy(x_obs, obs, D * sizeof(float));
    }

    // 1. Encoder: SiLU(W_enc @ x_obs + b_enc)
    for (uint32_t h = 0; h < H; ++h) {
        float acc = net->b_enc[h];
        const float* wrow = net->W_enc + (size_t)h * D;
        for (uint32_t d = 0; d < D; ++d) acc += wrow[d] * x_obs[d];
        x_a[h] = acc * mp_infer_sigmoid(acc);
    }

    // 2. Stacked [MinGRU + Highway] blocks
    float* x_in  = x_a;
    float* x_out = x_b;
    const uint32_t threeH = 3u * H;
    for (uint32_t l = 0; l < L; ++l) {
        const float* W = net->W_blk[l];
        const float* b = net->b_blk[l];
        float* h_st = st->h + (size_t)l * H;

        for (uint32_t o = 0; o < threeH; ++o) {
            float acc = b[o];
            const float* wrow = W + (size_t)o * H;
            for (uint32_t k = 0; k < H; ++k) acc += wrow[k] * x_in[k];
            proj[o] = acc;
        }
        for (uint32_t h = 0; h < H; ++h) {
            float z = mp_infer_sigmoid(proj[h]);
            float h_tilde = tanhf(proj[H + h]);
            float h_in = done ? 0.0f : h_st[h];
            float h_new = (1.0f - z) * h_in + z * h_tilde;
            h_st[h] = h_new;
            float g = mp_infer_sigmoid(proj[2u * H + h]);
            x_out[h] = g * h_new + (1.0f - g) * x_in[h];
        }
        float* tmp = x_in; x_in = x_out; x_out = tmp;
    }

    // 3. Actor & Critic Heads
    for (uint32_t o = 0; o < O; ++o) {
        float acc = net->b_actor[o];
        const float* wrow = net->W_actor + (size_t)o * H;
        for (uint32_t k = 0; k < H; ++k) acc += wrow[k] * x_in[k];
        out->head_out[o] = acc;
    }
    float val = net->b_critic[0];
    for (uint32_t k = 0; k < H; ++k) val += net->W_critic[k] * x_in[k];
    out->value = val;

    // 4. Decode action
    if (net->hdr.action_type == MP_INFER_ACT_CONTINUOUS) {
        uint32_t K = net->hdr.action_branches;
        for (uint32_t d = 0; d < K; ++d) {
            if (deterministic) {
                out->actions_f32[d] = out->head_out[d];
            } else {
                float u1 = mp_infer_uniform(st);
                if (u1 < 1e-7f) u1 = 1e-7f;
                float u2 = mp_infer_uniform(st);
                float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
                float ls = mp_infer_clamp(net->log_std[d], -4.0f, 1.5f);
                out->actions_f32[d] = out->head_out[d] + expf(ls) * z;
            }
        }
        return;
    }

    uint32_t K = net->hdr.action_branches;
    uint32_t off = 0u;
    for (uint32_t br = 0; br < K; ++br) {
        uint32_t bs = net->hdr.branch_sizes[br];
        float max_l = out->head_out[off];
        uint32_t best = 0u;
        for (uint32_t a = 1u; a < bs; ++a) {
            if (out->head_out[off + a] > max_l) {
                max_l = out->head_out[off + a];
                best = a;
            }
        }
        if (deterministic) {
            out->actions_i32[br] = (int32_t)best;
        } else {
            float sum_e = 0.0f;
            float probs[MP_INFER_MAX_HEAD_DIM];
            for (uint32_t a = 0u; a < bs; ++a) {
                probs[a] = expf(out->head_out[off + a] - max_l);
                sum_e += probs[a];
            }
            float u = mp_infer_uniform(st) * sum_e;
            float cdf = 0.0f;
            uint32_t chosen = bs - 1u;
            for (uint32_t a = 0u; a < bs; ++a) {
                cdf += probs[a];
                if (u < cdf) { chosen = a; break; }
            }
            out->actions_i32[br] = (int32_t)chosen;
        }
        off += bs;
    }
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_RUNTIME_PUFFERNET_H
