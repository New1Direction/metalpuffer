#ifndef METALPUFFER_RUNTIME_PUFFERNET_H
#define METALPUFFER_RUNTIME_PUFFERNET_H

// Zero-dependency single-header C11 inference runtime for metalpuffer PufferNet (.mpw v1 & v2).
// Supports Discrete, MultiDiscrete, Continuous, Action Masking, obs_rms, Conv2D, and Symlog critic.
// Runs anywhere (macOS, Linux, Windows, iOS, WASM, embedded) with only libc + libm.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MP_INFER_ACT_DISCRETE        0u
#define MP_INFER_ACT_MULTIDISCRETE   1u
#define MP_INFER_ACT_CONTINUOUS      2u
#define MP_INFER_ACT_CONTINUOUS_TANH 3u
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
    // v2 fields (zeroed automatically when loading v1 files):
    uint32_t use_symlog;
    uint32_t conv_c_in;
    uint32_t conv_h_in;
    uint32_t conv_w_in;
    uint32_t conv_c1;
    uint32_t conv_c2;
    uint32_t conv_s1;
    uint32_t conv_s2;
} MPInferHeader;

typedef struct {
    MPInferHeader hdr;
    uint32_t      conv_h1, conv_w1, conv_h2, conv_w2;
    uint32_t      flat_dim;
    uint32_t      enc_in_dim;
    float*        blob;
    const float*  rms_mean;
    const float*  rms_inv_std;
    const float*  W_c1;
    const float*  b_c1;
    const float*  W_c2;
    const float*  b_c2;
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
    float*   h;     // [L * H]
    float*   buf;   // reusable scratch (obs + optional conv scratch + 5*H)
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

static inline float mp_infer_symexp(float x) {
    float ax = fabsf(x);
    if (ax > 20.0f) ax = 20.0f;
    float mag = expf(ax) - 1.0f;
    return (x < 0.0f) ? -mag : mag;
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

static inline void mp_infer_conv2d_3x3_silu(
    const float* x, const float* W, const float* b, float* out,
    uint32_t C_in, uint32_t H_in, uint32_t W_in,
    uint32_t C_out, uint32_t H_out, uint32_t W_out, uint32_t stride
) {
    uint32_t hw_in = H_in * W_in;
    uint32_t hw_out = H_out * W_out;
    for (uint32_t oc = 0; oc < C_out; ++oc) {
        uint32_t oc_base = oc * hw_out;
        float bv = b[oc];
        for (uint32_t oh = 0; oh < H_out; ++oh) {
            int ih0 = (int)(oh * stride) - 1;
            for (uint32_t ow = 0; ow < W_out; ++ow) {
                int iw0 = (int)(ow * stride) - 1;
                float acc = bv;
                for (uint32_t ic = 0; ic < C_in; ++ic) {
                    const float* w_base = W + (size_t)(oc * C_in + ic) * 9u;
                    const float* c_base = x + (size_t)ic * hw_in;
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih0 + kh;
                        if (ih < 0 || ih >= (int)H_in) continue;
                        const float* r_base = c_base + (size_t)ih * W_in;
                        for (int kw = 0; kw < 3; ++kw) {
                            int iw = iw0 + kw;
                            if (iw < 0 || iw >= (int)W_in) continue;
                            acc += r_base[iw] * w_base[kh * 3 + kw];
                        }
                    }
                }
                out[oc_base + oh * W_out + ow] = acc * mp_infer_sigmoid(acc);
            }
        }
    }
}

static inline void mp_infer_free(MPInferNet* net) {
    if (net && net->blob) {
        free(net->blob);
        memset(net, 0, sizeof(*net));
    }
}

static inline int mp_infer_load_mpw_mem(const void* data, size_t size, MPInferNet* net) {
    memset(net, 0, sizeof(*net));
    const size_t hdr_v1_bytes = 68u;
    const size_t hdr_v2_bytes = sizeof(MPInferHeader);
    if (!data || size < hdr_v1_bytes) return 0;

    memcpy(&net->hdr, data, hdr_v1_bytes);
    MPInferHeader* h = &net->hdr;
    if (h->magic != MP_INFER_MPW_MAGIC || (h->version != 1u && h->version != 2u)) return 0;

    size_t hdr_bytes = hdr_v1_bytes;
    if (h->version >= 2u) {
        if (size < hdr_v2_bytes) return 0;
        memcpy(&net->hdr, data, hdr_v2_bytes);
        hdr_bytes = hdr_v2_bytes;
    }

    if (h->obs_dim == 0u || h->hidden_size == 0u ||
        h->num_layers > MP_INFER_MAX_LAYERS ||
        h->actor_out_dim == 0u || h->actor_out_dim > MP_INFER_MAX_HEAD_DIM) {
        return 0;
    }

    size_t D = h->obs_dim;
    size_t H = h->hidden_size;
    size_t L = h->num_layers;
    size_t O = h->actor_out_dim;

    int has_conv = (h->conv_c_in > 0u && h->conv_h_in > 0u && h->conv_w_in > 0u);
    if (has_conv) {
        uint32_t s1 = h->conv_s1 ? h->conv_s1 : 1u;
        uint32_t s2 = h->conv_s2 ? h->conv_s2 : 1u;
        net->conv_h1    = (h->conv_h_in - 1u) / s1 + 1u;
        net->conv_w1    = (h->conv_w_in - 1u) / s1 + 1u;
        net->conv_h2    = (net->conv_h1 - 1u) / s2 + 1u;
        net->conv_w2    = (net->conv_w1 - 1u) / s2 + 1u;
        net->flat_dim   = h->obs_dim - (h->conv_c_in * h->conv_h_in * h->conv_w_in);
        net->enc_in_dim = h->conv_c2 * net->conv_h2 * net->conv_w2 + net->flat_dim;
    } else {
        net->enc_in_dim = h->obs_dim;
    }
    size_t E = net->enc_in_dim;

    size_t total_floats = 0;
    if (h->has_obs_rms) total_floats += 2u * D;
    if (has_conv) {
        total_floats += (size_t)h->conv_c1 * h->conv_c_in * 9u + h->conv_c1;
        total_floats += (size_t)h->conv_c2 * h->conv_c1 * 9u + h->conv_c2;
    }
    total_floats += H * E + H;
    total_floats += L * (3u * H * H + 3u * H);
    total_floats += O * H + O;
    if (h->action_type == MP_INFER_ACT_CONTINUOUS || h->action_type == MP_INFER_ACT_CONTINUOUS_TANH) total_floats += h->action_branches;
    total_floats += H + 1u;

    if (size < hdr_bytes + total_floats * sizeof(float)) return 0;

    net->blob = (float*)malloc(total_floats * sizeof(float));
    if (!net->blob) return 0;
    memcpy(net->blob, (const uint8_t*)data + hdr_bytes, total_floats * sizeof(float));

    const float* p = net->blob;
    if (h->has_obs_rms) {
        net->rms_mean    = p; p += D;
        net->rms_inv_std = p; p += D;
    }
    if (has_conv) {
        net->W_c1 = p; p += (size_t)h->conv_c1 * h->conv_c_in * 9u;
        net->b_c1 = p; p += h->conv_c1;
        net->W_c2 = p; p += (size_t)h->conv_c2 * h->conv_c1 * 9u;
        net->b_c2 = p; p += h->conv_c2;
    }
    net->W_enc = p; p += H * E;
    net->b_enc = p; p += H;
    for (size_t l = 0; l < L; ++l) {
        net->W_blk[l] = p; p += 3u * H * H;
        net->b_blk[l] = p; p += 3u * H;
    }
    net->W_actor = p; p += O * H;
    net->b_actor = p; p += O;
    if (h->action_type == MP_INFER_ACT_CONTINUOUS || h->action_type == MP_INFER_ACT_CONTINUOUS_TANH) {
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
    size_t c_scratch = 0u;
    if (net->hdr.conv_c_in > 0u) {
        c_scratch = (size_t)net->hdr.conv_c1 * net->conv_h1 * net->conv_w1 +
                    (size_t)net->hdr.conv_c2 * net->conv_h2 * net->conv_w2 +
                    (size_t)net->enc_in_dim;
    }
    size_t h_elems = (L > 0 ? L * H : 1u);
    st->h = (float*)calloc(h_elems, sizeof(float));
    st->buf = (float*)calloc(D + c_scratch + 5u * H, sizeof(float));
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

static inline void mp_infer_step_masked(
    const MPInferNet* net,
    MPInferState*     st,
    const float*      obs,
    const uint8_t*    action_mask, // NULL or [actor_out_dim] (1=legal, 0=illegal)
    int               done,
    int               deterministic,
    MPInferOut*       out
) {
    const uint32_t D = net->hdr.obs_dim;
    const uint32_t E = net->enc_in_dim;
    const uint32_t H = net->hdr.hidden_size;
    const uint32_t L = net->hdr.num_layers;
    const uint32_t O = net->hdr.actor_out_dim;

    float* ptr   = st->buf;
    float* x_obs = ptr; ptr += D;

    if (net->hdr.has_obs_rms) {
        for (uint32_t d = 0; d < D; ++d) {
            x_obs[d] = mp_infer_clamp((obs[d] - net->rms_mean[d]) * net->rms_inv_std[d], -10.0f, 10.0f);
        }
    } else {
        memcpy(x_obs, obs, D * sizeof(float));
    }

    const float* enc_vec = x_obs;
    if (net->hdr.conv_c_in > 0u) {
        size_t c1_sz = (size_t)net->hdr.conv_c1 * net->conv_h1 * net->conv_w1;
        size_t c2_sz = (size_t)net->hdr.conv_c2 * net->conv_h2 * net->conv_w2;
        float* c1_out = ptr; ptr += c1_sz;
        float* c2_out = ptr; ptr += c2_sz;
        float* enc_in = ptr; ptr += E;

        mp_infer_conv2d_3x3_silu(x_obs, net->W_c1, net->b_c1, c1_out,
                                 net->hdr.conv_c_in, net->hdr.conv_h_in, net->hdr.conv_w_in,
                                 net->hdr.conv_c1, net->conv_h1, net->conv_w1, net->hdr.conv_s1);
        mp_infer_conv2d_3x3_silu(c1_out, net->W_c2, net->b_c2, c2_out,
                                 net->hdr.conv_c1, net->conv_h1, net->conv_w1,
                                 net->hdr.conv_c2, net->conv_h2, net->conv_w2, net->hdr.conv_s2);
        memcpy(enc_in, c2_out, c2_sz * sizeof(float));
        if (net->flat_dim > 0u) {
            uint32_t flat_off = net->hdr.conv_c_in * net->hdr.conv_h_in * net->hdr.conv_w_in;
            memcpy(enc_in + c2_sz, x_obs + flat_off, net->flat_dim * sizeof(float));
        }
        enc_vec = enc_in;
    }

    float* x_a  = ptr; ptr += H;
    float* x_b  = ptr; ptr += H;
    float* proj = ptr;

    // 1. Encoder: SiLU(W_enc @ enc_vec + b_enc)
    for (uint32_t h = 0; h < H; ++h) {
        float acc = net->b_enc[h];
        const float* wrow = net->W_enc + (size_t)h * E;
        for (uint32_t d = 0; d < E; ++d) acc += wrow[d] * enc_vec[d];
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
    out->value = net->hdr.use_symlog ? mp_infer_symexp(val) : val;

    // 4. Decode action
    if (net->hdr.action_type == MP_INFER_ACT_CONTINUOUS || net->hdr.action_type == MP_INFER_ACT_CONTINUOUS_TANH) {
        uint32_t K = net->hdr.action_branches;
        int squashed = (net->hdr.action_type == MP_INFER_ACT_CONTINUOUS_TANH);
        for (uint32_t d = 0; d < K; ++d) {
            float pre_a = out->head_out[d];
            if (!deterministic) {
                float u1 = mp_infer_uniform(st);
                if (u1 < 1e-7f) u1 = 1e-7f;
                float u2 = mp_infer_uniform(st);
                float z = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
                float ls = mp_infer_clamp(net->log_std[d], -4.0f, 1.5f);
                pre_a += expf(ls) * z;
            }
            out->actions_f32[d] = squashed ? tanhf(mp_infer_clamp(pre_a, -5.0f, 5.0f)) : pre_a;
        }
        return;
    }

    uint32_t K = net->hdr.action_branches;
    uint32_t off = 0u;
    for (uint32_t br = 0; br < K; ++br) {
        uint32_t bs = net->hdr.branch_sizes[br];
        int any_legal = 0;
        if (action_mask) {
            for (uint32_t a = 0; a < bs; ++a) {
                if (action_mask[off + a] != 0u) { any_legal = 1; break; }
            }
        }
        int apply_mask = (action_mask != NULL) && any_legal;

        float max_l = -1e30f;
        uint32_t best = 0u;
        for (uint32_t a = 0; a < bs; ++a) {
            if (apply_mask && action_mask[off + a] == 0u) continue;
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
            for (uint32_t a = 0; a < bs; ++a) {
                int legal = !apply_mask || (action_mask[off + a] != 0u);
                probs[a] = legal ? expf(out->head_out[off + a] - max_l) : 0.0f;
                sum_e += probs[a];
            }
            float u = mp_infer_uniform(st) * sum_e;
            float cdf = 0.0f;
            uint32_t chosen = best;
            for (uint32_t a = 0; a < bs; ++a) {
                if (probs[a] <= 0.0f) continue;
                cdf += probs[a];
                if (u < cdf) { chosen = a; break; }
            }
            out->actions_i32[br] = (int32_t)chosen;
        }
        off += bs;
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
    mp_infer_step_masked(net, st, obs, NULL, done, deterministic, out);
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_RUNTIME_PUFFERNET_H
