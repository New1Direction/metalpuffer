#include "common.h"
#include <metal_simdgroup_matrix>

static inline float mp_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float2 mp_sigmoid2(float2 x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float4 mp_sigmoid4(float4 x) {
    return 1.0f / (1.0f + exp(-x));
}

static inline float mp_symexp(float x) {
    float ax = min(fabs(x), 20.0f);
    return copysign(exp(ax) - 1.0f, x);
}

// ============================================================================
// Spatial Conv2D (3x3, pad=1, stride=s) + SiLU Forward/Backward & Hybrid Pack
// Zero im2col buffers, zero atomics, full FP32 weight-grad accumulation
// ============================================================================
kernel void conv2d_3x3_silu_fwd(
    device const float* x    [[buffer(0)]],
    device const float* W    [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float*       pre  [[buffer(3)]],
    device float*       out  [[buffer(4)]],
    constant ConvParams& p   [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint hw_out = p.H_out * p.W_out;
    uint total = p.N * p.C_out * hw_out;
    if (tid >= total) return;

    uint ow  = tid % p.W_out;
    uint tmp = tid / p.W_out;
    uint oh  = tmp % p.H_out;
    tmp     /= p.H_out;
    uint oc  = tmp % p.C_out;
    uint n   = tmp / p.C_out;

    int ih0 = (int)(oh * p.stride) - 1;
    int iw0 = (int)(ow * p.stride) - 1;
    uint hw_in = p.H_in * p.W_in;
    uint in_base = n * p.in_sample_stride;

    uint w_row = (p.C_in * 9u + 3u) & ~3u;
    float acc = bias[oc];
    for (uint ic = 0u; ic < p.C_in; ++ic) {
        uint w_base = oc * w_row + ic * 9u;
        uint c_base = in_base + ic * hw_in;
        for (int kh = 0; kh < 3; ++kh) {
            int ih = ih0 + kh;
            if (ih < 0 || ih >= (int)p.H_in) continue;
            uint row_base = c_base + (uint)ih * p.W_in;
            for (int kw = 0; kw < 3; ++kw) {
                int iw = iw0 + kw;
                if (iw < 0 || iw >= (int)p.W_in) continue;
                acc += x[row_base + (uint)iw] * W[w_base + (uint)(kh * 3 + kw)];
            }
        }
    }
    if (p.write_pre != 0u) pre[tid] = acc;
    out[tid] = acc * mp_sigmoid(acc);
}

kernel void conv2d_3x3_silu_fwd_f16(
    device const half*  x    [[buffer(0)]],
    device const half*  W    [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half*        pre  [[buffer(3)]],
    device half*        out  [[buffer(4)]],
    constant ConvParams& p   [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint hw_out = p.H_out * p.W_out;
    uint total = p.N * p.C_out * hw_out;
    if (tid >= total) return;

    uint ow  = tid % p.W_out;
    uint tmp = tid / p.W_out;
    uint oh  = tmp % p.H_out;
    tmp     /= p.H_out;
    uint oc  = tmp % p.C_out;
    uint n   = tmp / p.C_out;

    int ih0 = (int)(oh * p.stride) - 1;
    int iw0 = (int)(ow * p.stride) - 1;
    uint hw_in = p.H_in * p.W_in;
    uint in_base = n * p.in_sample_stride;

    uint w_row = (p.C_in * 9u + 3u) & ~3u;
    float acc = bias[oc];
    for (uint ic = 0u; ic < p.C_in; ++ic) {
        uint w_base = oc * w_row + ic * 9u;
        uint c_base = in_base + ic * hw_in;
        for (int kh = 0; kh < 3; ++kh) {
            int ih = ih0 + kh;
            if (ih < 0 || ih >= (int)p.H_in) continue;
            uint row_base = c_base + (uint)ih * p.W_in;
            for (int kw = 0; kw < 3; ++kw) {
                int iw = iw0 + kw;
                if (iw < 0 || iw >= (int)p.W_in) continue;
                acc += float(x[row_base + (uint)iw]) * float(W[w_base + (uint)(kh * 3 + kw)]);
            }
        }
    }
    if (p.write_pre != 0u) pre[tid] = half(acc);
    out[tid] = half(acc * mp_sigmoid(acc));
}

kernel void silu_bwd_inplace(
    device float*       d_buf [[buffer(0)]],
    device const float* pre   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float u = pre[tid];
    float s = mp_sigmoid(u);
    d_buf[tid] = d_buf[tid] * s * (1.0f + u * (1.0f - s));
}

kernel void silu_bwd_inplace_f16(
    device half*        d_buf [[buffer(0)]],
    device const half*  pre   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float u = float(pre[tid]);
    float s = mp_sigmoid(u);
    d_buf[tid] = half(float(d_buf[tid]) * s * (1.0f + u * (1.0f - s)));
}

kernel void conv2d_3x3_bwd_dx(
    device const float* d_pre [[buffer(0)]],
    device const float* W     [[buffer(1)]],
    device float*       d_x   [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint hw_in = p.H_in * p.W_in;
    uint total = p.N * p.C_in * hw_in;
    if (tid >= total) return;

    uint iw  = tid % p.W_in;
    uint tmp = tid / p.W_in;
    uint ih  = tmp % p.H_in;
    tmp     /= p.H_in;
    uint ic  = tmp % p.C_in;
    uint n   = tmp / p.C_in;

    uint hw_out = p.H_out * p.W_out;
    uint dp_n = n * p.C_out * hw_out;
    int st = (int)p.stride;

    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int nh = (int)ih + 1 - kh;
        if (nh < 0 || (nh % st) != 0) continue;
        uint oh = (uint)(nh / st);
        if (oh >= p.H_out) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int nw = (int)iw + 1 - kw;
            if (nw < 0 || (nw % st) != 0) continue;
            uint ow = (uint)(nw / st);
            if (ow >= p.W_out) continue;
            uint k_off = (uint)(kh * 3 + kw);
            uint sp_off = oh * p.W_out + ow;
            uint w_row = (p.C_in * 9u + 3u) & ~3u;
            for (uint oc = 0u; oc < p.C_out; ++oc) {
                acc += d_pre[dp_n + oc * hw_out + sp_off] * W[oc * w_row + ic * 9u + k_off];
            }
        }
    }
    d_x[n * p.in_sample_stride + ic * hw_in + ih * p.W_in + iw] = acc;
}

kernel void conv2d_3x3_bwd_dx_f16(
    device const half*  d_pre [[buffer(0)]],
    device const half*  W     [[buffer(1)]],
    device half*        d_x   [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint hw_in = p.H_in * p.W_in;
    uint total = p.N * p.C_in * hw_in;
    if (tid >= total) return;

    uint iw  = tid % p.W_in;
    uint tmp = tid / p.W_in;
    uint ih  = tmp % p.H_in;
    tmp     /= p.H_in;
    uint ic  = tmp % p.C_in;
    uint n   = tmp / p.C_in;

    uint hw_out = p.H_out * p.W_out;
    uint dp_n = n * p.C_out * hw_out;
    int st = (int)p.stride;

    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int nh = (int)ih + 1 - kh;
        if (nh < 0 || (nh % st) != 0) continue;
        uint oh = (uint)(nh / st);
        if (oh >= p.H_out) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int nw = (int)iw + 1 - kw;
            if (nw < 0 || (nw % st) != 0) continue;
            uint ow = (uint)(nw / st);
            if (ow >= p.W_out) continue;
            uint k_off = (uint)(kh * 3 + kw);
            uint sp_off = oh * p.W_out + ow;
            uint w_row = (p.C_in * 9u + 3u) & ~3u;
            for (uint oc = 0u; oc < p.C_out; ++oc) {
                acc += float(d_pre[dp_n + oc * hw_out + sp_off]) * float(W[oc * w_row + ic * 9u + k_off]);
            }
        }
    }
    d_x[n * p.in_sample_stride + ic * hw_in + ih * p.W_in + iw] = half(acc);
}

kernel void conv2d_3x3_bwd_dw(
    device const float* x     [[buffer(0)]],
    device const float* d_pre [[buffer(1)]],
    device float*       dW    [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint wid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (wid >= p.C_out * p.C_in * 9u) return;
    threadgroup float sdata[256];

    uint kw  = wid % 3u;
    uint tmp = wid / 3u;
    uint kh  = tmp % 3u;
    tmp     /= 3u;
    uint ic  = tmp % p.C_in;
    uint oc  = tmp / p.C_in;

    uint hw_out = p.H_out * p.W_out;
    uint M = p.N * hw_out;

    float sum = 0.0f;
    for (uint m = lid; m < M; m += tg_size) {
        uint ow = m % p.W_out;
        uint t2 = m / p.W_out;
        uint oh = t2 % p.H_out;
        uint n  = t2 / p.H_out;
        int ih = (int)(oh * p.stride) - 1 + (int)kh;
        int iw = (int)(ow * p.stride) - 1 + (int)kw;
        if (ih >= 0 && ih < (int)p.H_in && iw >= 0 && iw < (int)p.W_in) {
            float g = d_pre[((n * p.C_out + oc) * p.H_out + oh) * p.W_out + ow];
            float v = x[n * p.in_sample_stride + (ic * p.H_in + (uint)ih) * p.W_in + (uint)iw];
            sum += g * v;
        }
    }
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        uint w_row = (p.C_in * 9u + 3u) & ~3u;
        dW[oc * w_row + ic * 9u + kh * 3u + kw] = sdata[0] * p.grad_scale;
    }
}

kernel void conv2d_3x3_bwd_dw_f16(
    device const half*  x     [[buffer(0)]],
    device const half*  d_pre [[buffer(1)]],
    device float*       dW    [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint wid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (wid >= p.C_out * p.C_in * 9u) return;
    threadgroup float sdata[256];

    uint kw  = wid % 3u;
    uint tmp = wid / 3u;
    uint kh  = tmp % 3u;
    tmp     /= 3u;
    uint ic  = tmp % p.C_in;
    uint oc  = tmp / p.C_in;

    uint hw_out = p.H_out * p.W_out;
    uint M = p.N * hw_out;

    float sum = 0.0f;
    for (uint m = lid; m < M; m += tg_size) {
        uint ow = m % p.W_out;
        uint t2 = m / p.W_out;
        uint oh = t2 % p.H_out;
        uint n  = t2 / p.H_out;
        int ih = (int)(oh * p.stride) - 1 + (int)kh;
        int iw = (int)(ow * p.stride) - 1 + (int)kw;
        if (ih >= 0 && ih < (int)p.H_in && iw >= 0 && iw < (int)p.W_in) {
            float g = float(d_pre[((n * p.C_out + oc) * p.H_out + oh) * p.W_out + ow]);
            float v = float(x[n * p.in_sample_stride + (ic * p.H_in + (uint)ih) * p.W_in + (uint)iw]);
            sum += g * v;
        }
    }
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        uint w_row = (p.C_in * 9u + 3u) & ~3u;
        dW[oc * w_row + ic * 9u + kh * 3u + kw] = sdata[0] * p.grad_scale;
    }
}

kernel void conv2d_3x3_bwd_db(
    device const float* d_pre [[buffer(0)]],
    device float*       db    [[buffer(1)]],
    constant ConvParams& p    [[buffer(2)]],
    uint oc [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (oc >= p.C_out) return;
    threadgroup float sdata[256];
    uint hw_out = p.H_out * p.W_out;
    uint M = p.N * hw_out;
    float sum = 0.0f;
    for (uint m = lid; m < M; m += tg_size) {
        uint sp = m % hw_out;
        uint n  = m / hw_out;
        sum += d_pre[(n * p.C_out + oc) * hw_out + sp];
    }
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) db[oc] = sdata[0] * p.grad_scale;
}

kernel void conv2d_3x3_bwd_db_f16(
    device const half*  d_pre [[buffer(0)]],
    device float*       db    [[buffer(1)]],
    constant ConvParams& p    [[buffer(2)]],
    uint oc [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (oc >= p.C_out) return;
    threadgroup float sdata[256];
    uint hw_out = p.H_out * p.W_out;
    uint M = p.N * hw_out;
    float sum = 0.0f;
    for (uint m = lid; m < M; m += tg_size) {
        uint sp = m % hw_out;
        uint n  = m / hw_out;
        sum += float(d_pre[(n * p.C_out + oc) * hw_out + sp]);
    }
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) db[oc] = sdata[0] * p.grad_scale;
}

// Fast threadgroup-tiled Conv2D kernels (100% coalesced DRAM, zero-branch padded SRAM, split-N dW+db)
kernel void conv2d_3x3_silu_fwd_tiled(
    device const float* x    [[buffer(0)]],
    device const float* W    [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float*       pre  [[buffer(3)]],
    device float*       out  [[buffer(4)]],
    constant ConvParams& p   [[buffer(5)]],
    uint n   [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    if (n >= p.N) return;
    threadgroup float sx[4096];

    uint pH = p.H_in + 2u;
    uint pW = p.W_in + 2u;
    uint pHW = pH * pW;
    uint tot_pad = p.C_in * pHW;
    uint in_base = n * p.in_sample_stride;

    for (uint idx = lid; idx < tot_pad; idx += tg) {
        uint pw = idx % pW;
        uint t  = idx / pW;
        uint ph = t % pH;
        uint ic = t / pH;
        if (ph >= 1u && ph <= p.H_in && pw >= 1u && pw <= p.W_in) {
            sx[idx] = x[in_base + (ic * p.H_in + (ph - 1u)) * p.W_in + (pw - 1u)];
        } else {
            sx[idx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw_out = p.H_out * p.W_out;
    uint tot_out = p.C_out * hw_out;
    uint out_base = n * tot_out;

    for (uint idx = lid; idx < tot_out; idx += tg) {
        uint ow = idx % p.W_out;
        uint t  = idx / p.W_out;
        uint oh = t % p.H_out;
        uint oc = t / p.H_out;
        uint x_off = (oh * p.stride) * pW + (ow * p.stride);
        uint w_oc = oc * ((p.C_in * 9u + 3u) & ~3u);

        float acc = bias[oc];
        for (uint ic = 0u; ic < p.C_in; ++ic) {
            uint xb = ic * pHW + x_off;
            uint wb = w_oc + ic * 9u;
            acc += sx[xb + 0u]            * W[wb + 0u];
            acc += sx[xb + 1u]            * W[wb + 1u];
            acc += sx[xb + 2u]            * W[wb + 2u];
            acc += sx[xb + pW + 0u]       * W[wb + 3u];
            acc += sx[xb + pW + 1u]       * W[wb + 4u];
            acc += sx[xb + pW + 2u]       * W[wb + 5u];
            acc += sx[xb + 2u * pW + 0u]  * W[wb + 6u];
            acc += sx[xb + 2u * pW + 1u]  * W[wb + 7u];
            acc += sx[xb + 2u * pW + 2u]  * W[wb + 8u];
        }
        if (p.write_pre != 0u) pre[out_base + idx] = acc;
        out[out_base + idx] = acc * mp_sigmoid(acc);
    }
}

kernel void conv2d_3x3_silu_fwd_tiled_f16(
    device const half*  x    [[buffer(0)]],
    device const half*  W    [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half*        pre  [[buffer(3)]],
    device half*        out  [[buffer(4)]],
    constant ConvParams& p   [[buffer(5)]],
    uint n   [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    if (n >= p.N) return;
    threadgroup half sx[4096];

    uint pH = p.H_in + 2u;
    uint pW = p.W_in + 2u;
    uint pHW = pH * pW;
    uint tot_pad = p.C_in * pHW;
    uint in_base = n * p.in_sample_stride;

    for (uint idx = lid; idx < tot_pad; idx += tg) {
        uint pw = idx % pW;
        uint t  = idx / pW;
        uint ph = t % pH;
        uint ic = t / pH;
        if (ph >= 1u && ph <= p.H_in && pw >= 1u && pw <= p.W_in) {
            sx[idx] = x[in_base + (ic * p.H_in + (ph - 1u)) * p.W_in + (pw - 1u)];
        } else {
            sx[idx] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw_out = p.H_out * p.W_out;
    uint tot_out = p.C_out * hw_out;
    uint out_base = n * tot_out;

    for (uint idx = lid; idx < tot_out; idx += tg) {
        uint ow = idx % p.W_out;
        uint t  = idx / p.W_out;
        uint oh = t % p.H_out;
        uint oc = t / p.H_out;
        uint x_off = (oh * p.stride) * pW + (ow * p.stride);
        uint w_oc = oc * ((p.C_in * 9u + 3u) & ~3u);

        float acc = bias[oc];
        for (uint ic = 0u; ic < p.C_in; ++ic) {
            uint xb = ic * pHW + x_off;
            uint wb = w_oc + ic * 9u;
            acc += float(sx[xb + 0u])            * float(W[wb + 0u]);
            acc += float(sx[xb + 1u])            * float(W[wb + 1u]);
            acc += float(sx[xb + 2u])            * float(W[wb + 2u]);
            acc += float(sx[xb + pW + 0u])       * float(W[wb + 3u]);
            acc += float(sx[xb + pW + 1u])       * float(W[wb + 4u]);
            acc += float(sx[xb + pW + 2u])       * float(W[wb + 5u]);
            acc += float(sx[xb + 2u * pW + 0u])  * float(W[wb + 6u]);
            acc += float(sx[xb + 2u * pW + 1u])  * float(W[wb + 7u]);
            acc += float(sx[xb + 2u * pW + 2u])  * float(W[wb + 8u]);
        }
        if (p.write_pre != 0u) pre[out_base + idx] = half(acc);
        out[out_base + idx] = half(acc * mp_sigmoid(acc));
    }
}

kernel void conv2d_3x3_bwd_dx_tiled(
    device const float* d_pre [[buffer(0)]],
    device const float* W     [[buffer(1)]],
    device float*       d_x   [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint n   [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    if (n >= p.N) return;
    threadgroup float sd[4096];

    uint hw_out = p.H_out * p.W_out;
    uint tot_out = p.C_out * hw_out;
    uint dp_base = n * tot_out;
    for (uint idx = lid; idx < tot_out; idx += tg) sd[idx] = d_pre[dp_base + idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw_in = p.H_in * p.W_in;
    uint tot_in = p.C_in * hw_in;
    uint dx_base = n * p.in_sample_stride;
    int st = (int)p.stride;

    for (uint idx = lid; idx < tot_in; idx += tg) {
        uint iw = idx % p.W_in;
        uint t  = idx / p.W_in;
        uint ih = t % p.H_in;
        uint ic = t / p.H_in;

        float acc = 0.0f;
        for (int kh = 0; kh < 3; ++kh) {
            int nh = (int)ih + 1 - kh;
            if (nh < 0 || (nh % st) != 0) continue;
            uint oh = (uint)(nh / st);
            if (oh >= p.H_out) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int nw = (int)iw + 1 - kw;
                if (nw < 0 || (nw % st) != 0) continue;
                uint ow = (uint)(nw / st);
                if (ow >= p.W_out) continue;
                uint k_off = (uint)(kh * 3 + kw);
                uint sp_off = oh * p.W_out + ow;
                uint w_row = (p.C_in * 9u + 3u) & ~3u;
                for (uint oc = 0u; oc < p.C_out; ++oc) {
                    acc += sd[oc * hw_out + sp_off] * W[oc * w_row + ic * 9u + k_off];
                }
            }
        }
        d_x[dx_base + idx] = acc;
    }
}

kernel void conv2d_3x3_bwd_dx_tiled_f16(
    device const half*  d_pre [[buffer(0)]],
    device const half*  W     [[buffer(1)]],
    device half*        d_x   [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint n   [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg  [[threads_per_threadgroup]]
) {
    if (n >= p.N) return;
    threadgroup half sd[4096];

    uint hw_out = p.H_out * p.W_out;
    uint tot_out = p.C_out * hw_out;
    uint dp_base = n * tot_out;
    for (uint idx = lid; idx < tot_out; idx += tg) sd[idx] = d_pre[dp_base + idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint hw_in = p.H_in * p.W_in;
    uint tot_in = p.C_in * hw_in;
    uint dx_base = n * p.in_sample_stride;
    int st = (int)p.stride;

    for (uint idx = lid; idx < tot_in; idx += tg) {
        uint iw = idx % p.W_in;
        uint t  = idx / p.W_in;
        uint ih = t % p.H_in;
        uint ic = t / p.H_in;

        float acc = 0.0f;
        for (int kh = 0; kh < 3; ++kh) {
            int nh = (int)ih + 1 - kh;
            if (nh < 0 || (nh % st) != 0) continue;
            uint oh = (uint)(nh / st);
            if (oh >= p.H_out) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int nw = (int)iw + 1 - kw;
                if (nw < 0 || (nw % st) != 0) continue;
                uint ow = (uint)(nw / st);
                if (ow >= p.W_out) continue;
                uint k_off = (uint)(kh * 3 + kw);
                uint sp_off = oh * p.W_out + ow;
                uint w_row = (p.C_in * 9u + 3u) & ~3u;
                for (uint oc = 0u; oc < p.C_out; ++oc) {
                    acc += float(sd[oc * hw_out + sp_off]) * float(W[oc * w_row + ic * 9u + k_off]);
                }
            }
        }
        d_x[dx_base + idx] = half(acc);
    }
}

kernel void conv2d_3x3_bwd_dw_part(
    device const float* x       [[buffer(0)]],
    device const float* d_pre   [[buffer(1)]],
    device float*       part_dw [[buffer(2)]],
    device float*       part_db [[buffer(3)]],
    constant ConvParams& p      [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 lid3  [[thread_position_in_threadgroup]],
    uint3 tg3   [[threads_per_threadgroup]]
) {
    uint lid = lid3.x;
    uint tg  = tg3.x;
    threadgroup float sx[3072];
    threadgroup float sd[1024];

    uint ic_tile = tg_id.x;
    uint oc_tile = tg_id.y;
    uint g_n     = tg_id.z;
    uint ic0     = ic_tile * 16u;
    uint oc0     = oc_tile * 8u;
    if (ic0 >= p.C_in || oc0 >= p.C_out || g_n >= p.split_n) return;

    uint ic_cnt    = min(16u, p.C_in - ic0);
    uint oc_cnt    = min(8u,  p.C_out - oc0);
    uint num_pairs = oc_cnt * ic_cnt;

    uint pH     = p.H_in + 2u;
    uint pW     = p.W_in + 2u;
    uint pHW    = pH * pW;
    uint tot_x  = ic_cnt * pHW;
    uint hw_out = p.H_out * p.W_out;
    uint tot_d  = oc_cnt * hw_out;

    uint chunk = (p.N + p.split_n - 1u) / p.split_n;
    uint n0    = g_n * chunk;
    uint n1    = min(p.N, n0 + chunk);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    float db_acc = 0.0f;

    uint oc_l = (lid < num_pairs) ? (lid / ic_cnt) : 0u;
    uint ic_l = (lid < num_pairs) ? (lid % ic_cnt) : 0u;

    for (uint n = n0; n < n1; ++n) {
        uint x_base = n * p.in_sample_stride;
        for (uint idx = lid; idx < tot_x; idx += tg) {
            uint pw = idx % pW;
            uint t  = idx / pW;
            uint ph = t % pH;
            uint c  = t / pH;
            if (ph >= 1u && ph <= p.H_in && pw >= 1u && pw <= p.W_in) {
                sx[idx] = x[x_base + ((ic0 + c) * p.H_in + (ph - 1u)) * p.W_in + (pw - 1u)];
            } else {
                sx[idx] = 0.0f;
            }
        }
        uint dp_base = (n * p.C_out + oc0) * hw_out;
        for (uint idx = lid; idx < tot_d; idx += tg) {
            sd[idx] = d_pre[dp_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < num_pairs) {
            uint sd_base = oc_l * hw_out;
            uint sx_base = ic_l * pHW;
            for (uint oh = 0u; oh < p.H_out; ++oh) {
                uint rx = sx_base + (oh * p.stride) * pW;
                uint rd = sd_base + oh * p.W_out;
                for (uint ow = 0u; ow < p.W_out; ++ow) {
                    float g = sd[rd + ow];
                    uint xb = rx + ow * p.stride;
                    a0 += g * sx[xb + 0u];
                    a1 += g * sx[xb + 1u];
                    a2 += g * sx[xb + 2u];
                    a3 += g * sx[xb + pW + 0u];
                    a4 += g * sx[xb + pW + 1u];
                    a5 += g * sx[xb + pW + 2u];
                    a6 += g * sx[xb + 2u * pW + 0u];
                    a7 += g * sx[xb + 2u * pW + 1u];
                    a8 += g * sx[xb + 2u * pW + 2u];
                }
            }
        }
        if (ic_tile == 0u && lid < oc_cnt) {
            uint sd_base = lid * hw_out;
            for (uint sp = 0u; sp < hw_out; ++sp) db_acc += sd[sd_base + sp];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint w_total = p.C_out * p.C_in * 9u;
    if (lid < num_pairs) {
        uint oc = oc0 + oc_l;
        uint ic = ic0 + ic_l;
        uint w_off = g_n * w_total + (oc * p.C_in + ic) * 9u;
        part_dw[w_off + 0u] = a0; part_dw[w_off + 1u] = a1; part_dw[w_off + 2u] = a2;
        part_dw[w_off + 3u] = a3; part_dw[w_off + 4u] = a4; part_dw[w_off + 5u] = a5;
        part_dw[w_off + 6u] = a6; part_dw[w_off + 7u] = a7; part_dw[w_off + 8u] = a8;
    }
    if (ic_tile == 0u && lid < oc_cnt) {
        part_db[g_n * p.C_out + (oc0 + lid)] = db_acc;
    }
}

kernel void conv2d_3x3_bwd_dw_part_f16(
    device const half*  x       [[buffer(0)]],
    device const half*  d_pre   [[buffer(1)]],
    device float*       part_dw [[buffer(2)]],
    device float*       part_db [[buffer(3)]],
    constant ConvParams& p      [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 lid3  [[thread_position_in_threadgroup]],
    uint3 tg3   [[threads_per_threadgroup]]
) {
    uint lid = lid3.x;
    uint tg  = tg3.x;
    threadgroup half sx[3072];
    threadgroup half sd[1024];

    uint ic_tile = tg_id.x;
    uint oc_tile = tg_id.y;
    uint g_n     = tg_id.z;
    uint ic0     = ic_tile * 16u;
    uint oc0     = oc_tile * 8u;
    if (ic0 >= p.C_in || oc0 >= p.C_out || g_n >= p.split_n) return;

    uint ic_cnt    = min(16u, p.C_in - ic0);
    uint oc_cnt    = min(8u,  p.C_out - oc0);
    uint num_pairs = oc_cnt * ic_cnt;

    uint pH     = p.H_in + 2u;
    uint pW     = p.W_in + 2u;
    uint pHW    = pH * pW;
    uint tot_x  = ic_cnt * pHW;
    uint hw_out = p.H_out * p.W_out;
    uint tot_d  = oc_cnt * hw_out;

    uint chunk = (p.N + p.split_n - 1u) / p.split_n;
    uint n0    = g_n * chunk;
    uint n1    = min(p.N, n0 + chunk);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    float a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    float db_acc = 0.0f;

    uint oc_l = (lid < num_pairs) ? (lid / ic_cnt) : 0u;
    uint ic_l = (lid < num_pairs) ? (lid % ic_cnt) : 0u;

    for (uint n = n0; n < n1; ++n) {
        uint x_base = n * p.in_sample_stride;
        for (uint idx = lid; idx < tot_x; idx += tg) {
            uint pw = idx % pW;
            uint t  = idx / pW;
            uint ph = t % pH;
            uint c  = t / pH;
            if (ph >= 1u && ph <= p.H_in && pw >= 1u && pw <= p.W_in) {
                sx[idx] = x[x_base + ((ic0 + c) * p.H_in + (ph - 1u)) * p.W_in + (pw - 1u)];
            } else {
                sx[idx] = half(0.0h);
            }
        }
        uint dp_base = (n * p.C_out + oc0) * hw_out;
        for (uint idx = lid; idx < tot_d; idx += tg) {
            sd[idx] = d_pre[dp_base + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid < num_pairs) {
            uint sd_base = oc_l * hw_out;
            uint sx_base = ic_l * pHW;
            for (uint oh = 0u; oh < p.H_out; ++oh) {
                uint rx = sx_base + (oh * p.stride) * pW;
                uint rd = sd_base + oh * p.W_out;
                for (uint ow = 0u; ow < p.W_out; ++ow) {
                    float g = float(sd[rd + ow]);
                    uint xb = rx + ow * p.stride;
                    a0 += g * float(sx[xb + 0u]);
                    a1 += g * float(sx[xb + 1u]);
                    a2 += g * float(sx[xb + 2u]);
                    a3 += g * float(sx[xb + pW + 0u]);
                    a4 += g * float(sx[xb + pW + 1u]);
                    a5 += g * float(sx[xb + pW + 2u]);
                    a6 += g * float(sx[xb + 2u * pW + 0u]);
                    a7 += g * float(sx[xb + 2u * pW + 1u]);
                    a8 += g * float(sx[xb + 2u * pW + 2u]);
                }
            }
        }
        if (ic_tile == 0u && lid < oc_cnt) {
            uint sd_base = lid * hw_out;
            for (uint sp = 0u; sp < hw_out; ++sp) db_acc += float(sd[sd_base + sp]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint w_total = p.C_out * p.C_in * 9u;
    if (lid < num_pairs) {
        uint oc = oc0 + oc_l;
        uint ic = ic0 + ic_l;
        uint w_off = g_n * w_total + (oc * p.C_in + ic) * 9u;
        part_dw[w_off + 0u] = a0; part_dw[w_off + 1u] = a1; part_dw[w_off + 2u] = a2;
        part_dw[w_off + 3u] = a3; part_dw[w_off + 4u] = a4; part_dw[w_off + 5u] = a5;
        part_dw[w_off + 6u] = a6; part_dw[w_off + 7u] = a7; part_dw[w_off + 8u] = a8;
    }
    if (ic_tile == 0u && lid < oc_cnt) {
        part_db[g_n * p.C_out + (oc0 + lid)] = db_acc;
    }
}

kernel void conv2d_reduce_partials(
    device const float* part_dw [[buffer(0)]],
    device const float* part_db [[buffer(1)]],
    device float*       dW      [[buffer(2)]],
    device float*       db      [[buffer(3)]],
    constant ConvParams& p      [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint w_total = p.C_out * p.C_in * 9u;
    if (tid < w_total) {
        float sum = 0.0f;
        for (uint g = 0u; g < p.split_n; ++g) sum += part_dw[g * w_total + tid];
        uint k_in  = p.C_in * 9u;
        uint w_row = (k_in + 3u) & ~3u;
        uint oc    = tid / k_in;
        uint rem   = tid % k_in;
        dW[oc * w_row + rem] = sum * p.grad_scale;
    } else {
        uint oc = tid - w_total;
        if (oc < p.C_out) {
            float sum = 0.0f;
            for (uint g = 0u; g < p.split_n; ++g) sum += part_db[g * p.C_out + oc];
            db[oc] = sum * p.grad_scale;
        }
    }
}

kernel void pack_conv_flat(
    device const float*     c_out  [[buffer(0)]],
    device const float*     obs    [[buffer(1)]],
    device float*           enc_in [[buffer(2)]],
    constant PackConvParams& p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.out_stride || gid.y >= p.N) return;
    float v = 0.0f;
    if (gid.x < p.conv_dim) {
        v = c_out[gid.y * p.conv_dim + gid.x];
    } else if (gid.x < p.conv_dim + p.flat_dim) {
        v = obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)];
    }
    enc_in[gid.y * p.out_stride + gid.x] = v;
}

kernel void pack_conv_flat_f16(
    device const half*      c_out  [[buffer(0)]],
    device const half*      obs    [[buffer(1)]],
    device half*            enc_in [[buffer(2)]],
    constant PackConvParams& p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.out_stride || gid.y >= p.N) return;
    half v = half(0.0h);
    if (gid.x < p.conv_dim) {
        v = c_out[gid.y * p.conv_dim + gid.x];
    } else if (gid.x < p.conv_dim + p.flat_dim) {
        v = obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)];
    }
    enc_in[gid.y * p.out_stride + gid.x] = v;
}

kernel void unpack_conv_flat_bwd(
    device const float*     d_enc_in [[buffer(0)]],
    device float*           d_c_out  [[buffer(1)]],
    device float*           d_obs    [[buffer(2)]],
    constant PackConvParams& p       [[buffer(3)]], // pad0 = write_flat_obs
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.N) return;
    if (gid.x < p.conv_dim) {
        d_c_out[gid.y * p.conv_dim + gid.x] = d_enc_in[gid.y * p.out_stride + gid.x];
    } else if (p.pad0 != 0u && gid.x < p.conv_dim + p.flat_dim) {
        d_obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)] = d_enc_in[gid.y * p.out_stride + gid.x];
    }
}

kernel void unpack_conv_flat_bwd_f16(
    device const half*      d_enc_in [[buffer(0)]],
    device half*            d_c_out  [[buffer(1)]],
    device half*            d_obs    [[buffer(2)]],
    constant PackConvParams& p       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.N) return;
    if (gid.x < p.conv_dim) {
        d_c_out[gid.y * p.conv_dim + gid.x] = d_enc_in[gid.y * p.out_stride + gid.x];
    } else if (p.pad0 != 0u && gid.x < p.conv_dim + p.flat_dim) {
        d_obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)] = d_enc_in[gid.y * p.out_stride + gid.x];
    }
}

// ============================================================================
// Hardware-Wall MPS GEMM Conv2D Support (im2col, col2im, NHWC pack/unpack)
// Internal Conv2D feature maps live in NHWC [N*H*W, C] so MPS GEMMs run with
// zero transpose overhead; pack/unpack converts C2 <-> standard CHW flatten.
// ============================================================================
kernel void im2col_nchw_to_rows(
    device const float*  x   [[buffer(0)]],
    device float*        col [[buffer(1)]],
    constant ConvParams& p   [[buffer(2)]], // split_n = K_pad
    uint2 gid [[thread_position_in_grid]]   // x = k [0..K_pad-1], y = row [0..N*H_out*W_out-1]
) {
    uint k_pad = p.split_n;
    uint rows  = p.N * p.H_out * p.W_out;
    if (gid.x >= k_pad || gid.y >= rows) return;
    uint K = p.C_in * 9u;
    float v = 0.0f;
    if (gid.x < K) {
        uint ic = gid.x / 9u;
        uint k9 = gid.x - ic * 9u;
        uint kh = k9 / 3u;
        uint kw = k9 - kh * 3u;
        uint ow = gid.y % p.W_out;
        uint t  = gid.y / p.W_out;
        uint oh = t % p.H_out;
        uint n  = t / p.H_out;
        int ih = (int)(oh * p.stride) - 1 + (int)kh;
        int iw = (int)(ow * p.stride) - 1 + (int)kw;
        if (ih >= 0 && ih < (int)p.H_in && iw >= 0 && iw < (int)p.W_in) {
            v = x[n * p.in_sample_stride + (ic * p.H_in + (uint)ih) * p.W_in + (uint)iw];
        }
    }
    col[gid.y * k_pad + gid.x] = v;
}

kernel void im2col_nchw_to_rows_f16(
    device const half*   x   [[buffer(0)]],
    device half*         col [[buffer(1)]],
    constant ConvParams& p   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k_pad = p.split_n;
    uint rows  = p.N * p.H_out * p.W_out;
    if (gid.x >= k_pad || gid.y >= rows) return;
    uint K = p.C_in * 9u;
    half v = half(0.0h);
    if (gid.x < K) {
        uint ic = gid.x / 9u;
        uint k9 = gid.x - ic * 9u;
        uint kh = k9 / 3u;
        uint kw = k9 - kh * 3u;
        uint ow = gid.y % p.W_out;
        uint t  = gid.y / p.W_out;
        uint oh = t % p.H_out;
        uint n  = t / p.H_out;
        int ih = (int)(oh * p.stride) - 1 + (int)kh;
        int iw = (int)(ow * p.stride) - 1 + (int)kw;
        if (ih >= 0 && ih < (int)p.H_in && iw >= 0 && iw < (int)p.W_in) {
            v = x[n * p.in_sample_stride + (ic * p.H_in + (uint)ih) * p.W_in + (uint)iw];
        }
    }
    col[gid.y * k_pad + gid.x] = v;
}

kernel void im2col_nhwc_to_rows(
    device const float*  x   [[buffer(0)]], // [N*H_in*W_in, C_in]
    device float*        col [[buffer(1)]],
    constant ConvParams& p   [[buffer(2)]], // split_n = K_pad
    uint2 gid [[thread_position_in_grid]]
) {
    uint k_pad = p.split_n;
    uint rows  = p.N * p.H_out * p.W_out;
    if (gid.x >= k_pad || gid.y >= rows) return;
    uint K = p.C_in * 9u;
    float v = 0.0f;
    if (gid.x < K) {
        uint ic = gid.x / 9u;
        uint k9 = gid.x - ic * 9u;
        uint kh = k9 / 3u;
        uint kw = k9 - kh * 3u;
        uint ow = gid.y % p.W_out;
        uint t  = gid.y / p.W_out;
        uint oh = t % p.H_out;
        uint n  = t / p.H_out;
        int ih = (int)(oh * p.stride) - 1 + (int)kh;
        int iw = (int)(ow * p.stride) - 1 + (int)kw;
        if (ih >= 0 && ih < (int)p.H_in && iw >= 0 && iw < (int)p.W_in) {
            v = x[((n * p.H_in + (uint)ih) * p.W_in + (uint)iw) * p.C_in + ic];
        }
    }
    col[gid.y * k_pad + gid.x] = v;
}

kernel void im2col_nhwc_to_rows_f16(
    device const half*   x   [[buffer(0)]],
    device half*         col [[buffer(1)]],
    constant ConvParams& p   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k_pad = p.split_n;
    uint rows  = p.N * p.H_out * p.W_out;
    if (gid.x >= k_pad || gid.y >= rows) return;
    uint K = p.C_in * 9u;
    half v = half(0.0h);
    if (gid.x < K) {
        uint ic = gid.x / 9u;
        uint k9 = gid.x - ic * 9u;
        uint kh = k9 / 3u;
        uint kw = k9 - kh * 3u;
        uint ow = gid.y % p.W_out;
        uint t  = gid.y / p.W_out;
        uint oh = t % p.H_out;
        uint n  = t / p.H_out;
        int ih = (int)(oh * p.stride) - 1 + (int)kh;
        int iw = (int)(ow * p.stride) - 1 + (int)kw;
        if (ih >= 0 && ih < (int)p.H_in && iw >= 0 && iw < (int)p.W_in) {
            v = x[((n * p.H_in + (uint)ih) * p.W_in + (uint)iw) * p.C_in + ic];
        }
    }
    col[gid.y * k_pad + gid.x] = v;
}

kernel void col2im_nhwc_bwd(
    device const float*  d_col [[buffer(0)]],
    device float*        d_x   [[buffer(1)]], // [N*H_in*W_in, C_in]
    constant ConvParams& p     [[buffer(2)]], // split_n = K_pad
    uint2 gid [[thread_position_in_grid]]     // x = ic, y = row_in [0..N*H_in*W_in-1]
) {
    uint rows_in = p.N * p.H_in * p.W_in;
    if (gid.x >= p.C_in || gid.y >= rows_in) return;
    uint ic = gid.x;
    uint iw = gid.y % p.W_in;
    uint t  = gid.y / p.W_in;
    uint ih = t % p.H_in;
    uint n  = t / p.H_in;

    int st = (int)p.stride;
    uint hw_out = p.H_out * p.W_out;
    uint k_pad  = p.split_n;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int nh = (int)ih + 1 - kh;
        if (nh < 0 || (nh % st) != 0) continue;
        uint oh = (uint)(nh / st);
        if (oh >= p.H_out) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int nw = (int)iw + 1 - kw;
            if (nw < 0 || (nw % st) != 0) continue;
            uint ow = (uint)(nw / st);
            if (ow >= p.W_out) continue;
            uint row_o = n * hw_out + oh * p.W_out + ow;
            acc += d_col[row_o * k_pad + ic * 9u + (uint)(kh * 3 + kw)];
        }
    }
    d_x[gid.y * p.C_in + ic] = acc;
}

kernel void col2im_nhwc_bwd_f16(
    device const half*   d_col [[buffer(0)]],
    device half*         d_x   [[buffer(1)]],
    constant ConvParams& p     [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint rows_in = p.N * p.H_in * p.W_in;
    if (gid.x >= p.C_in || gid.y >= rows_in) return;
    uint ic = gid.x;
    uint iw = gid.y % p.W_in;
    uint t  = gid.y / p.W_in;
    uint ih = t % p.H_in;
    uint n  = t / p.H_in;

    int st = (int)p.stride;
    uint hw_out = p.H_out * p.W_out;
    uint k_pad  = p.split_n;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int nh = (int)ih + 1 - kh;
        if (nh < 0 || (nh % st) != 0) continue;
        uint oh = (uint)(nh / st);
        if (oh >= p.H_out) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int nw = (int)iw + 1 - kw;
            if (nw < 0 || (nw % st) != 0) continue;
            uint ow = (uint)(nw / st);
            if (ow >= p.W_out) continue;
            uint row_o = n * hw_out + oh * p.W_out + ow;
            acc += float(d_col[row_o * k_pad + ic * 9u + (uint)(kh * 3 + kw)]);
        }
    }
    d_x[gid.y * p.C_in + ic] = half(acc);
}

kernel void col2im_nchw_bwd(
    device const float*  d_col [[buffer(0)]],
    device float*        d_x   [[buffer(1)]],
    constant ConvParams& p     [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint hw_in = p.H_in * p.W_in;
    uint total = p.N * p.C_in * hw_in;
    if (tid >= total) return;
    uint iw = tid % p.W_in;
    uint t  = tid / p.W_in;
    uint ih = t % p.H_in;
    t      /= p.H_in;
    uint ic = t % p.C_in;
    uint n  = t / p.C_in;

    int st = (int)p.stride;
    uint hw_out = p.H_out * p.W_out;
    uint k_pad  = p.split_n;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int nh = (int)ih + 1 - kh;
        if (nh < 0 || (nh % st) != 0) continue;
        uint oh = (uint)(nh / st);
        if (oh >= p.H_out) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int nw = (int)iw + 1 - kw;
            if (nw < 0 || (nw % st) != 0) continue;
            uint ow = (uint)(nw / st);
            if (ow >= p.W_out) continue;
            uint row_o = n * hw_out + oh * p.W_out + ow;
            acc += d_col[row_o * k_pad + ic * 9u + (uint)(kh * 3 + kw)];
        }
    }
    d_x[n * p.in_sample_stride + ic * hw_in + ih * p.W_in + iw] = acc;
}

kernel void col2im_nchw_bwd_f16(
    device const half*   d_col [[buffer(0)]],
    device half*         d_x   [[buffer(1)]],
    constant ConvParams& p     [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint hw_in = p.H_in * p.W_in;
    uint total = p.N * p.C_in * hw_in;
    if (tid >= total) return;
    uint iw = tid % p.W_in;
    uint t  = tid / p.W_in;
    uint ih = t % p.H_in;
    t      /= p.H_in;
    uint ic = t % p.C_in;
    uint n  = t / p.C_in;

    int st = (int)p.stride;
    uint hw_out = p.H_out * p.W_out;
    uint k_pad  = p.split_n;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int nh = (int)ih + 1 - kh;
        if (nh < 0 || (nh % st) != 0) continue;
        uint oh = (uint)(nh / st);
        if (oh >= p.H_out) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int nw = (int)iw + 1 - kw;
            if (nw < 0 || (nw % st) != 0) continue;
            uint ow = (uint)(nw / st);
            if (ow >= p.W_out) continue;
            uint row_o = n * hw_out + oh * p.W_out + ow;
            acc += float(d_col[row_o * k_pad + ic * 9u + (uint)(kh * 3 + kw)]);
        }
    }
    d_x[n * p.in_sample_stride + ic * hw_in + ih * p.W_in + iw] = half(acc);
}

kernel void pack_conv_nhwc_flat(
    device const float*     c_out  [[buffer(0)]], // [N*H2*W2, C2] NHWC
    device const float*     obs    [[buffer(1)]],
    device float*           enc_in [[buffer(2)]], // [N, out_stride] CHW conv + flat
    constant PackConvParams& p     [[buffer(3)]], // pad0 = (C2 << 1), pad1 = H2*W2
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.out_stride || gid.y >= p.N) return;
    float v = 0.0f;
    if (gid.x < p.conv_dim) {
        uint c2  = p.pad0 >> 1u;
        uint hw2 = p.pad1;
        uint oc  = gid.x / hw2;
        uint sp  = gid.x - oc * hw2;
        v = c_out[(gid.y * hw2 + sp) * c2 + oc];
    } else if (gid.x < p.conv_dim + p.flat_dim) {
        v = obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)];
    }
    enc_in[gid.y * p.out_stride + gid.x] = v;
}

kernel void pack_conv_nhwc_flat_f16(
    device const half*      c_out  [[buffer(0)]],
    device const half*      obs    [[buffer(1)]],
    device half*            enc_in [[buffer(2)]],
    constant PackConvParams& p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.out_stride || gid.y >= p.N) return;
    half v = half(0.0h);
    if (gid.x < p.conv_dim) {
        uint c2  = p.pad0 >> 1u;
        uint hw2 = p.pad1;
        uint oc  = gid.x / hw2;
        uint sp  = gid.x - oc * hw2;
        v = c_out[(gid.y * hw2 + sp) * c2 + oc];
    } else if (gid.x < p.conv_dim + p.flat_dim) {
        v = obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)];
    }
    enc_in[gid.y * p.out_stride + gid.x] = v;
}

kernel void unpack_conv_nhwc_bwd(
    device const float*     d_enc_in [[buffer(0)]],
    device float*           d_c_out  [[buffer(1)]], // [N*H2*W2, C2] NHWC
    device float*           d_obs    [[buffer(2)]],
    constant PackConvParams& p       [[buffer(3)]], // pad0 = (C2 << 1) | write_flat, pad1 = H2*W2
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.N) return;
    if (gid.x < p.conv_dim) {
        uint c2  = p.pad0 >> 1u;
        uint hw2 = p.pad1;
        uint oc  = gid.x / hw2;
        uint sp  = gid.x - oc * hw2;
        d_c_out[(gid.y * hw2 + sp) * c2 + oc] = d_enc_in[gid.y * p.out_stride + gid.x];
    } else if ((p.pad0 & 1u) != 0u && gid.x < p.conv_dim + p.flat_dim) {
        d_obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)] = d_enc_in[gid.y * p.out_stride + gid.x];
    }
}

kernel void unpack_conv_nhwc_bwd_f16(
    device const half*      d_enc_in [[buffer(0)]],
    device half*            d_c_out  [[buffer(1)]],
    device half*            d_obs    [[buffer(2)]],
    constant PackConvParams& p       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= p.N) return;
    if (gid.x < p.conv_dim) {
        uint c2  = p.pad0 >> 1u;
        uint hw2 = p.pad1;
        uint oc  = gid.x / hw2;
        uint sp  = gid.x - oc * hw2;
        d_c_out[(gid.y * hw2 + sp) * c2 + oc] = d_enc_in[gid.y * p.out_stride + gid.x];
    } else if ((p.pad0 & 1u) != 0u && gid.x < p.conv_dim + p.flat_dim) {
        d_obs[gid.y * p.obs_stride + p.flat_offset + (gid.x - p.conv_dim)] = d_enc_in[gid.y * p.out_stride + gid.x];
    }
}

// ============================================================================
// Type Casting, Private Buffer Fill & Online GPU Welford obs_rms
// ============================================================================
kernel void fill_f32(
    device float*      dst   [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    constant float&    val   [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) dst[tid] = val;
}

kernel void cast_f32_to_f16(
    device const float* src [[buffer(0)]],
    device half*        dst [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) {
        dst[tid] = half(src[tid]);
    }
}

kernel void cast_obs_f32_to_f16_pad(
    device const float*     src     [[buffer(0)]], // [N, obs_dim]
    device half*            dst     [[buffer(1)]], // [N, obs_dim_pad]
    device const float*     rms_m   [[buffer(2)]], // [obs_dim] mean
    device const float*     rms_is  [[buffer(3)]], // [obs_dim] inv_std
    constant BiasActParams& p       [[buffer(4)]], // N=rows, D=obs_dim, D_stride=obs_dim_pad, scale=(use_rms?1:0)
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D_stride || gid.y >= p.N) return;
    half val = half(0.0h);
    if (gid.x < p.D) {
        float x = src[gid.y * p.D + gid.x];
        if (p.scale > 0.5f) {
            x = clamp((x - rms_m[gid.x]) * rms_is[gid.x], -10.0f, 10.0f);
        }
        val = half(x);
    }
    dst[gid.y * p.D_stride + gid.x] = val;
}

kernel void norm_obs_f16_to_f16(
    device const half*      src     [[buffer(0)]], // [N, obs_dim_pad]
    device half*            dst     [[buffer(1)]], // [N, obs_dim_pad]
    device const float*     rms_m   [[buffer(2)]],
    device const float*     rms_is  [[buffer(3)]],
    constant BiasActParams& p       [[buffer(4)]], // N=rows, D=obs_dim, D_stride=obs_dim_pad
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D_stride || gid.y >= p.N) return;
    uint idx = gid.y * p.D_stride + gid.x;
    if (gid.x < p.D) {
        float x = (float(src[idx]) - rms_m[gid.x]) * rms_is[gid.x];
        dst[idx] = half(clamp(x, -10.0f, 10.0f));
    } else {
        dst[idx] = half(0.0h);
    }
}

kernel void norm_obs_f32_to_f32(
    device const float*     src     [[buffer(0)]], // [N, obs_dim]
    device float*           dst     [[buffer(1)]], // [N, obs_dim_pad]
    device const float*     rms_m   [[buffer(2)]],
    device const float*     rms_is  [[buffer(3)]],
    constant BiasActParams& p       [[buffer(4)]], // N=rows, D=obs_dim, D_stride=obs_dim_pad, scale=(use_rms?1:0)
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D_stride || gid.y >= p.N) return;
    uint dst_idx = gid.y * p.D_stride + gid.x;
    if (gid.x < p.D) {
        float x = src[gid.y * p.D + gid.x];
        if (p.scale > 0.5f) {
            x = clamp((x - rms_m[gid.x]) * rms_is[gid.x], -10.0f, 10.0f);
        }
        dst[dst_idx] = x;
    } else {
        dst[dst_idx] = 0.0f;
    }
}

// Online GPU Welford obs_rms update (1 threadgroup of 256 threads per feature d in [0, obs_dim-1])
kernel void obs_rms_update_f16(
    device const half*     obs     [[buffer(0)]], // [N, obs_dim_pad]
    device float*          count_b [[buffer(1)]], // [1]
    device float*          mean_b  [[buffer(2)]], // [obs_dim]
    device float*          m2_b    [[buffer(3)]], // [obs_dim]
    device float*          inv_b   [[buffer(4)]], // [obs_dim]
    constant ObsRmsParams& p       [[buffer(5)]],
    uint d [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (d >= p.obs_dim) return;
    if (p.skip_from > 0u && d >= p.skip_from) return;
    threadgroup float sn[256];
    threadgroup float sm[256];
    threadgroup float sm2[256];

    float n = 0.0f, m = 0.0f, m2 = 0.0f;
    for (uint i = lid; i < p.N; i += tg_size) {
        float x = float(obs[i * p.obs_dim_pad + d]);
        n += 1.0f;
        float delta = x - m;
        m += delta / n;
        m2 += delta * (x - m);
    }
    sn[lid] = n; sm[lid] = m; sm2[lid] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s && sn[lid + s] > 0.0f) {
            float nA = sn[lid], nB = sn[lid + s];
            float tot = nA + nB;
            float dl = sm[lid + s] - sm[lid];
            sm[lid]  = (nA > 0.0f) ? (sm[lid] + dl * (nB / tot)) : sm[lid + s];
            sm2[lid] = (nA > 0.0f) ? (sm2[lid] + sm2[lid + s] + dl * dl * (nA * nB / tot)) : sm2[lid + s];
            sn[lid]  = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u && sn[0] > 0.0f) {
        float old_n  = count_b[d];
        float old_m  = mean_b[d];
        float old_m2 = m2_b[d];
        float new_n  = old_n + sn[0];
        float dl     = sm[0] - old_m;
        float new_m  = (old_n > 0.0f) ? (old_m + dl * (sn[0] / new_n)) : sm[0];
        float new_m2 = (old_n > 0.0f) ? (old_m2 + sm2[0] + dl * dl * (old_n * sn[0] / new_n)) : sm2[0];
        mean_b[d]  = new_m;
        m2_b[d]    = new_m2;
        float var  = new_m2 / max(new_n, 1.0f);
        inv_b[d]   = 1.0f / sqrt(var + 1e-4f);
        count_b[d] = new_n;
    }
}

kernel void obs_rms_update_f32(
    device const float*    obs     [[buffer(0)]], // [N, obs_dim]
    device float*          count_b [[buffer(1)]],
    device float*          mean_b  [[buffer(2)]],
    device float*          m2_b    [[buffer(3)]],
    device float*          inv_b   [[buffer(4)]],
    constant ObsRmsParams& p       [[buffer(5)]],
    uint d [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (d >= p.obs_dim) return;
    if (p.skip_from > 0u && d >= p.skip_from) return;
    threadgroup float sn[256];
    threadgroup float sm[256];
    threadgroup float sm2[256];

    float n = 0.0f, m = 0.0f, m2 = 0.0f;
    for (uint i = lid; i < p.N; i += tg_size) {
        float x = obs[i * p.obs_dim + d];
        n += 1.0f;
        float delta = x - m;
        m += delta / n;
        m2 += delta * (x - m);
    }
    sn[lid] = n; sm[lid] = m; sm2[lid] = m2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1u; s > 0u; s >>= 1u) {
        if (lid < s && sn[lid + s] > 0.0f) {
            float nA = sn[lid], nB = sn[lid + s];
            float tot = nA + nB;
            float dl = sm[lid + s] - sm[lid];
            sm[lid]  = (nA > 0.0f) ? (sm[lid] + dl * (nB / tot)) : sm[lid + s];
            sm2[lid] = (nA > 0.0f) ? (sm2[lid] + sm2[lid + s] + dl * dl * (nA * nB / tot)) : sm2[lid + s];
            sn[lid]  = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u && sn[0] > 0.0f) {
        float old_n  = count_b[d];
        float old_m  = mean_b[d];
        float old_m2 = m2_b[d];
        float new_n  = old_n + sn[0];
        float dl     = sm[0] - old_m;
        float new_m  = (old_n > 0.0f) ? (old_m + dl * (sn[0] / new_n)) : sm[0];
        float new_m2 = (old_n > 0.0f) ? (old_m2 + sm2[0] + dl * dl * (old_n * sn[0] / new_n)) : sm2[0];
        mean_b[d]  = new_m;
        m2_b[d]    = new_m2;
        float var  = new_m2 / max(new_n, 1.0f);
        inv_b[d]   = 1.0f / sqrt(var + 1e-4f);
        count_b[d] = new_n;
    }
}

// ============================================================================
// Fused Bias + SiLU Forward & Backward (FP32 + Vectorized half4 FP16)
// ============================================================================
kernel void bias_silu_fwd(
    device const float*     pre  [[buffer(0)]],
    device const float*     bias [[buffer(1)]],
    device float*           out  [[buffer(2)]],
    constant BiasActParams& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    out[idx] = u * s;
}

kernel void bias_silu_bwd(
    device const float*     dy   [[buffer(0)]],
    device const float*     pre  [[buffer(1)]],
    device const float*     bias [[buffer(2)]],
    device float*           du   [[buffer(3)]],
    constant BiasActParams& p    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    du[idx] = dy[idx] * s * (1.0f + u * (1.0f - s));
}

kernel void bias_silu_fwd_f16(
    device const half4*     pre  [[buffer(0)]],
    device const float4*    bias [[buffer(1)]],
    device half4*           out  [[buffer(2)]],
    constant BiasActParams& p    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D4 = p.D >> 2u;
    if (gid.x >= D4 || gid.y >= p.N) return;
    uint idx = gid.y * D4 + gid.x;
    float4 u = float4(pre[idx]) + bias[gid.x];
    float4 s = mp_sigmoid4(u);
    out[idx] = half4(u * s);
}

kernel void bias_silu_bwd_f16(
    device const half4*     dy   [[buffer(0)]],
    device const half4*     pre  [[buffer(1)]],
    device const float4*    bias [[buffer(2)]],
    device half4*           du   [[buffer(3)]],
    constant BiasActParams& p    [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D4 = p.D >> 2u;
    if (gid.x >= D4 || gid.y >= p.N) return;
    uint idx = gid.y * D4 + gid.x;
    float4 u = float4(pre[idx]) + bias[gid.x];
    float4 s = mp_sigmoid4(u);
    du[idx] = half4(float4(dy[idx]) * s * (1.0f + u * (1.0f - s)));
}

// ============================================================================
// Fused 64x64 8-Simdgroup Hardware Matrix GEMM + Bias + SiLU (FP16 I/O, FP32 Accum)
// Computes C[M, N] = SiLU(A[M, K] @ B[N, K]^T + bias[N]) with optional Pre[M, N] = A @ B^T.
// Uses only 9.2 KB threadgroup SRAM -> 3 TGs/core occupancy on Apple Silicon!
// Supports any M >= 1, multiple-of-4 N and K (zero-padded in SRAM for exact partial tiles).
// ============================================================================
kernel void sgm_64x64_bias_silu_f16(
    device const half*      A    [[buffer(0)]],
    device const half*      B    [[buffer(1)]],
    device const float*     bias [[buffer(2)]],
    device half*            C    [[buffer(3)]],
    device half*            Pre  [[buffer(4)]],
    constant SgmGemmParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K, write_pre = p.write_pre;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = sgid >> 1; // 0..3 -> 16 rows each
    uint sg_n = sgid & 1;  // 0..1 -> 32 cols each

    // Contiguous 9.2 KB SRAM buffer:
    //   GEMM phase:     sA = [64, 36] half (4608B) + sB = [64, 36] half (4608B)
    //   Epilogue phase: sEp = [32, 68] float (8704B <= 9216B), 16B aligned for float4!
    threadgroup float4 sBuf4[576]; // 576 * 16B = 9216B
    threadgroup half*  sA  = (threadgroup half*)sBuf4;
    threadgroup half*  sB  = sA + (64u * 36u);
    threadgroup float* sEp = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 3;
            uint c4 = idx & 7u;
            uint gr = m0 + r;
            uint gc = k0 + c4 * 4u;
            *(threadgroup half4*)(sA + r * 36u + c4 * 4u) =
                (gr < M && gc < K) ? *(device const half4*)(A + (size_t)gr * K + gc) : half4(0.0h);
            uint br = n0 + r;
            *(threadgroup half4*)(sB + r * 36u + c4 * 4u) =
                (br < N && gc < K) ? *(device const half4*)(B + (size_t)br * K + gc) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_end = min(32u, K - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sB + (sg_n * 32u + j * 8u) * 36u + kk, 36u, 0, true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Two-half FP32 epilogue using sEp[32, 68] (Pass 0: top 32 rows, Pass 1: bottom 32 rows)
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if ((sg_m >> 1) == half_i) {
            uint local_m = (sg_m & 1u) * 16u;
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (local_m + i * 8u) * 68u + (sg_n * 32u + j * 8u), 68u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 32 rows x 64 cols = 512 float4s -> 2 float4s per thread
        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;
            uint c4 = idx & 15u;
            uint gr = m0 + half_i * 32u + r;
            uint gc = n0 + c4 * 4u;
            if (gr < M && gc < N) {
                float4 raw = *(threadgroup float4*)(sEp + r * 68u + c4 * 4u);
                if (write_pre != 0u) *(device half4*)(Pre + (size_t)gr * N + gc) = half4(raw);
                float4 u = raw + *(device const float4*)(bias + gc);
                *(device half4*)(C + (size_t)gr * N + gc) = half4(u * mp_sigmoid4(u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Bias Add & Coalesced 2-Stage Bias Gradient Reduction (FP32 & FP16 input)
// ============================================================================
kernel void bias_add_inplace(
    device float*           x    [[buffer(0)]],
    device const float*     bias [[buffer(1)]],
    constant BiasActParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    x[gid.y * p.D + gid.x] += bias[gid.x];
}

kernel void add_scalar_bias_out(
    device const float* raw_in [[buffer(0)]],
    device const float* bias   [[buffer(1)]],
    device float*       out    [[buffer(2)]],
    constant uint32_t&  N      [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= N) return;
    out[tid] = raw_in[tid] + bias[0];
}

kernel void reduce_bias_p1(
    device const float*     dy       [[buffer(0)]],
    device float*           partials [[buffer(1)]],
    constant BiasActParams& p        [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 ntg  [[threadgroups_per_grid]]
) {
    threadgroup float sdata[8][32];
    uint d = tgid.x * 32u + lid.x;
    float sum = 0.0f;
    if (d < p.D) {
        uint stride = ntg.y * 8u;
        uint n_start = tgid.y * 8u + lid.y;
        uint S = p.D_stride;
        uint N = p.N;
        for (uint n = n_start; n < N; n += stride) {
            sum += dy[n * S + d];
        }
    }
    sdata[lid.y][lid.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y < 4u) sdata[lid.y][lid.x] += sdata[lid.y + 4u][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y < 2u) sdata[lid.y][lid.x] += sdata[lid.y + 2u][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0u && d < p.D) {
        partials[tgid.y * p.D + d] = sdata[0][lid.x] + sdata[1][lid.x];
    }
}

kernel void reduce_bias_p1_f16(
    device const half*      dy       [[buffer(0)]],
    device float*           partials [[buffer(1)]],
    constant BiasActParams& p        [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 ntg  [[threadgroups_per_grid]]
) {
    threadgroup float sdata[8][32];
    uint d = tgid.x * 32u + lid.x;
    float sum = 0.0f;
    if (d < p.D) {
        uint stride = ntg.y * 8u;
        uint n_start = tgid.y * 8u + lid.y;
        uint S = p.D_stride;
        uint N = p.N;
        for (uint n = n_start; n < N; n += stride) {
            sum += float(dy[n * S + d]);
        }
    }
    sdata[lid.y][lid.x] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y < 4u) sdata[lid.y][lid.x] += sdata[lid.y + 4u][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y < 2u) sdata[lid.y][lid.x] += sdata[lid.y + 2u][lid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0u && d < p.D) {
        partials[tgid.y * p.D + d] = sdata[0][lid.x] + sdata[1][lid.x];
    }
}

kernel void reduce_bias_p2(
    device const float*     partials [[buffer(0)]],
    device float*           db       [[buffer(1)]],
    constant BiasActParams& p        [[buffer(2)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.D) return;
    float sum = 0.0f;
    uint D = p.D;
    for (uint s = 0u; s < 32u; ++s) {
        sum += partials[s * D + d];
    }
    db[d] = sum * p.scale;
}

// ============================================================================
// Fused MinGRU + Highway Step Kernel (Rollout T = 1) — FP32 & half4 FP16
// ============================================================================
kernel void mingru_highway_step_fwd(
    device const float*    blk_proj [[buffer(0)]],
    device const float*    b_blk    [[buffer(1)]],
    device const float*    x_in     [[buffer(2)]],
    device const float*    h_prev   [[buffer(3)]],
    device const float*    done     [[buffer(4)]],
    device float*          h_new    [[buffer(5)]],
    device float*          x_out    [[buffer(6)]],
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= p.H || b >= p.B) return;
    uint H = p.H;
    uint idx = b * H + h;
    uint p_base = b * (3u * H);

    float z = mp_sigmoid(blk_proj[p_base + h] + b_blk[h]);
    float h_tilde = tanh(blk_proj[p_base + H + h] + b_blk[H + h]);
    float h_in = (done[b] != 0.0f) ? 0.0f : h_prev[idx];
    float h_val = (1.0f - z) * h_in + z * h_tilde;
    h_new[idx] = h_val;

    float g = mp_sigmoid(blk_proj[p_base + 2u * H + h] + b_blk[2u * H + h]);
    x_out[idx] = g * h_val + (1.0f - g) * x_in[idx];
}

kernel void mingru_highway_step_fwd_f16(
    device const half4*    blk_proj [[buffer(0)]],
    device const float4*   b_blk    [[buffer(1)]],
    device const half4*    x_in     [[buffer(2)]],
    device const half4*    h_prev   [[buffer(3)]],
    device const float*    done     [[buffer(4)]],
    device half4*          h_new    [[buffer(5)]],
    device half4*          x_out    [[buffer(6)]],
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint H4 = p.H >> 2u;
    uint h4 = gid.x;
    uint b  = gid.y;
    if (h4 >= H4 || b >= p.B) return;
    uint idx4 = b * H4 + h4;
    uint p_base4 = b * (3u * H4);

    float4 z = mp_sigmoid4(float4(blk_proj[p_base4 + h4]) + b_blk[h4]);
    float4 h_tilde = tanh(float4(blk_proj[p_base4 + H4 + h4]) + b_blk[H4 + h4]);
    float4 h_in = (done[b] != 0.0f) ? float4(0.0f) : float4(h_prev[idx4]);
    float4 h_val = (1.0f - z) * h_in + z * h_tilde;
    h_new[idx4] = half4(h_val);

    float4 g = mp_sigmoid4(float4(blk_proj[p_base4 + 2u * H4 + h4]) + b_blk[2u * H4 + h4]);
    x_out[idx4] = half4(g * h_val + (1.0f - g) * float4(x_in[idx4]));
}

// ============================================================================
// Fused MinGRU + Highway Sequence Scan — FP32
// ============================================================================
kernel void mingru_highway_scan_fwd(
    device const float*    blk_proj [[buffer(0)]],
    device const float*    b_blk    [[buffer(1)]],
    device const float*    x_in     [[buffer(2)]],
    device const float*    h0       [[buffer(3)]],
    device const float*    dones    [[buffer(4)]],
    device float*          mg_out   [[buffer(5)]],
    device float*          x_out    [[buffer(6)]],
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= p.H || b >= p.B) return;
    uint T = p.T, B = p.B, H = p.H;

    float h_state = h0[b * H + h];
    float bz = b_blk[h], bh = b_blk[H + h], bg = b_blk[2u * H + h];
    uint stride_proj = 3u * H;

    for (uint t = 0u; t < T; ++t) {
        uint tb = t * B + b;
        uint idx = tb * H + h;
        uint p_idx = tb * stride_proj;

        float h_in = (dones[tb] != 0.0f) ? 0.0f : h_state;
        float z = mp_sigmoid(blk_proj[p_idx + h] + bz);
        float h_tilde = tanh(blk_proj[p_idx + H + h] + bh);
        h_state = (1.0f - z) * h_in + z * h_tilde;
        mg_out[idx] = h_state;

        float g = mp_sigmoid(blk_proj[p_idx + 2u * H + h] + bg);
        x_out[idx] = g * h_state + (1.0f - g) * x_in[idx];
    }
}

kernel void mingru_highway_scan_bwd(
    device const float*    dy         [[buffer(0)]],
    device const float*    x_in       [[buffer(1)]],
    device const float*    mg_out     [[buffer(2)]],
    device const float*    h0         [[buffer(3)]],
    device const float*    blk_proj   [[buffer(4)]],
    device const float*    b_blk      [[buffer(5)]],
    device const float*    dones      [[buffer(6)]],
    device float*          d_blk_proj [[buffer(7)]],
    device float*          dx_skip    [[buffer(8)]],
    device float*          d_h0       [[buffer(9)]],
    device float*          db_seq     [[buffer(10)]],
    constant MinGRUParams& p          [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint h = gid.x;
    uint b = gid.y;
    if (h >= p.H || b >= p.B) return;
    uint T = p.T, B = p.B, H = p.H;

    float dh_next = 0.0f, acc_db_z = 0.0f, acc_db_h = 0.0f, acc_db_g = 0.0f;
    float bz = b_blk[h], bh = b_blk[H + h], bg = b_blk[2u * H + h];
    uint stride_proj = 3u * H;

    for (int t = (int)T - 1; t >= 0; --t) {
        uint tb = (uint)t * B + b;
        uint idx = tb * H + h;
        uint p_idx = tb * stride_proj;

        float dy_t = dy[idx], x_t = x_in[idx], fx_t = mg_out[idx];
        float g = mp_sigmoid(blk_proj[p_idx + 2u * H + h] + bg);

        float dfx = dy_t * g;
        dx_skip[idx] = dy_t * (1.0f - g);
        float dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
        d_blk_proj[p_idx + 2u * H + h] = dg_logit;
        acc_db_g += dg_logit;

        float d_mask = (dones[tb] != 0.0f) ? 0.0f : 1.0f;
        float h_prev_t = (t == 0) ? h0[b * H + h] : mg_out[((uint)(t - 1) * B + b) * H + h];
        float h_in = h_prev_t * d_mask;

        float z = mp_sigmoid(blk_proj[p_idx + h] + bz);
        float h_tilde = tanh(blk_proj[p_idx + H + h] + bh);

        float dh = dfx + dh_next;
        float dz_logit = dh * (h_tilde - h_in) * z * (1.0f - z);
        float dh_raw   = (dh * z) * (1.0f - h_tilde * h_tilde);
        d_blk_proj[p_idx + h]     = dz_logit;
        d_blk_proj[p_idx + H + h] = dh_raw;
        acc_db_z += dz_logit;
        acc_db_h += dh_raw;
        dh_next = dh * (1.0f - z) * d_mask;
    }

    d_h0[b * H + h] = dh_next;
    uint db_base = b * stride_proj;
    db_seq[db_base + h]          = acc_db_z;
    db_seq[db_base + H + h]      = acc_db_h;
    db_seq[db_base + 2u * H + h] = acc_db_g;
}

// ============================================================================
// Fused MinGRU + Highway Sequence Scan — half2 Vectorized DRAM, FP32 Math
// ============================================================================
kernel void mingru_highway_scan_fwd_f16(
    device const half2*    blk_proj [[buffer(0)]],
    device const float2*   b_blk    [[buffer(1)]],
    device const half2*    x_in     [[buffer(2)]],
    device const half2*    h0       [[buffer(3)]],
    device const float*    dones    [[buffer(4)]],
    device half2*          mg_out   [[buffer(5)]],
    device half2*          x_out    [[buffer(6)]],
    constant MinGRUParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint H2 = p.H >> 1u;
    uint h2 = gid.x;
    uint b  = gid.y;
    if (h2 >= H2 || b >= p.B) return;
    uint T = p.T, B = p.B;

    float2 h_state = float2(h0[b * H2 + h2]);
    float2 bz = b_blk[h2], bh = b_blk[H2 + h2], bg = b_blk[2u * H2 + h2];
    uint stride_proj2 = 3u * H2;

    for (uint t = 0u; t < T; ++t) {
        uint tb = t * B + b;
        uint idx2 = tb * H2 + h2;
        uint p_idx2 = tb * stride_proj2;

        float2 h_in = (dones[tb] != 0.0f) ? float2(0.0f) : h_state;
        float2 z = mp_sigmoid2(float2(blk_proj[p_idx2 + h2]) + bz);
        float2 h_tilde = tanh(float2(blk_proj[p_idx2 + H2 + h2]) + bh);
        h_state = (1.0f - z) * h_in + z * h_tilde;
        mg_out[idx2] = half2(h_state);

        float2 g = mp_sigmoid2(float2(blk_proj[p_idx2 + 2u * H2 + h2]) + bg);
        x_out[idx2] = half2(g * h_state + (1.0f - g) * float2(x_in[idx2]));
    }
}

kernel void mingru_highway_scan_bwd_f16(
    device const half2*    dy         [[buffer(0)]],
    device const half2*    x_in       [[buffer(1)]],
    device const half2*    mg_out     [[buffer(2)]],
    device const half2*    h0         [[buffer(3)]],
    device const half2*    blk_proj   [[buffer(4)]],
    device const float2*   b_blk      [[buffer(5)]],
    device const float*    dones      [[buffer(6)]],
    device half2*          d_blk_proj [[buffer(7)]],
    device half2*          dx_skip    [[buffer(8)]],
    device float2*         d_h0       [[buffer(9)]],
    device float2*         db_seq     [[buffer(10)]],
    constant MinGRUParams& p          [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint H2 = p.H >> 1u;
    uint h2 = gid.x;
    uint b  = gid.y;
    if (h2 >= H2 || b >= p.B) return;
    uint T = p.T, B = p.B;

    float2 dh_next = float2(0.0f), acc_db_z = float2(0.0f), acc_db_h = float2(0.0f), acc_db_g = float2(0.0f);
    float2 bz = b_blk[h2], bh = b_blk[H2 + h2], bg = b_blk[2u * H2 + h2];
    uint stride_proj2 = 3u * H2;

    for (int t = (int)T - 1; t >= 0; --t) {
        uint tb = (uint)t * B + b;
        uint idx2 = tb * H2 + h2;
        uint p_idx2 = tb * stride_proj2;

        float2 dy_t = float2(dy[idx2]), x_t = float2(x_in[idx2]), fx_t = float2(mg_out[idx2]);
        float2 g = mp_sigmoid2(float2(blk_proj[p_idx2 + 2u * H2 + h2]) + bg);

        float2 dfx = dy_t * g;
        dx_skip[idx2] = half2(dy_t * (1.0f - g));
        float2 dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
        d_blk_proj[p_idx2 + 2u * H2 + h2] = half2(dg_logit);
        acc_db_g += dg_logit;

        float d_mask = (dones[tb] != 0.0f) ? 0.0f : 1.0f;
        float2 h_prev_t = (t == 0) ? float2(h0[b * H2 + h2]) : float2(mg_out[((uint)(t - 1) * B + b) * H2 + h2]);
        float2 h_in = h_prev_t * d_mask;

        float2 z = mp_sigmoid2(float2(blk_proj[p_idx2 + h2]) + bz);
        float2 h_tilde = tanh(float2(blk_proj[p_idx2 + H2 + h2]) + bh);

        float2 dh = dfx + dh_next;
        float2 dz_logit = dh * (h_tilde - h_in) * z * (1.0f - z);
        float2 dh_raw   = (dh * z) * (1.0f - h_tilde * h_tilde);
        d_blk_proj[p_idx2 + h2]      = half2(dz_logit);
        d_blk_proj[p_idx2 + H2 + h2] = half2(dh_raw);
        acc_db_z += dz_logit;
        acc_db_h += dh_raw;
        dh_next = dh * (1.0f - z) * d_mask;
    }

    d_h0[b * H2 + h2] = dh_next;
    uint db_base2 = b * stride_proj2;
    db_seq[db_base2 + h2]           = acc_db_z;
    db_seq[db_base2 + H2 + h2]      = acc_db_h;
    db_seq[db_base2 + 2u * H2 + h2] = acc_db_g;
}

// ============================================================================
// Policy RNG Init + Unified Fused Simdgroup Rollout Heads & Sampling
// Supports Discrete (<=32), MultiDiscrete (<=8 branches, sum<=32), Continuous (<=16)
// and deterministic argmax/mean mode for --eval!
// ============================================================================
kernel void policy_rng_init(
    device Pcg32*           rngs [[buffer(0)]],
    constant SampleParams&  p    [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= p.B) return;
    uint64_t seed = ((uint64_t)p.step_seed_hi << 32) | (uint64_t)p.step_seed_lo;
    Pcg32 r;
    pcg32_seed(&r, seed + (uint64_t)tid * 1442695040888963407ULL + 6364136223846793005ULL, (uint64_t)tid + 99991ULL);
    rngs[tid] = r;
}

static inline void sample_from_head_outputs(
    thread const float*   head_out,
    device const float*   log_std_buf,
    device const uint8_t* action_masks,
    device Pcg32*         rngs,
    device void*          actions_raw,
    device float*         logprobs,
    device float*         values,
    float                 val,
    uint                  b,
    constant SampleParams& p
) {
    Pcg32 rng = rngs[b];
    if (mp_is_continuous(p.action_type)) {
        uint D = p.action_branches;
        bool squashed = (p.action_type == ACT_CONTINUOUS_TANH);
        device float* act_f = (device float*)actions_raw + b * D;
        float total_lp = 0.0f;
        const float half_log_2pi = 0.9189385332f;
        for (uint d = 0u; d < D; ++d) {
            float mu = head_out[d];
            float ls = clamp(log_std_buf[d], -4.0f, 1.5f);
            float std_v = exp(ls);
            float z = 0.0f;
            if (p.deterministic == 0u) {
                float u1 = max(pcg32_uniform(&rng), 1e-7f);
                float u2 = pcg32_uniform(&rng);
                z = sqrt(-2.0f * log(u1)) * cos(6.28318530718f * u2);
            }
            float pre_a = mu + std_v * z;
            if (squashed) {
                pre_a = clamp(pre_a, -5.0f, 5.0f);
                float a = tanh(pre_a);
                float u_eff = (pre_a - mu) / std_v;
                float ax = fabs(pre_a);
                float log_det = 2.0f * (0.69314718056f - ax - log(1.0f + exp(-2.0f * ax)));
                act_f[d] = a;
                total_lp += -0.5f * u_eff * u_eff - ls - half_log_2pi - log_det;
            } else {
                act_f[d] = pre_a;
                total_lp += -0.5f * z * z - ls - half_log_2pi;
            }
        }
        rngs[b] = rng;
        logprobs[b] = total_lp;
        if (p.skip_value == 0u) values[b] = val;
    } else {
        uint K = p.action_branches;
        uint O = p.actor_out_dim;
        device int32_t* act_i = (device int32_t*)actions_raw + b * K;
        uint off = 0u;
        float total_lp = 0.0f;
        for (uint br = 0u; br < K; ++br) {
            uint bs = p.branch_sizes[br];
            bool any_legal = false;
            if (p.use_action_mask != 0u) {
                for (uint a = 0u; a < bs; ++a) {
                    if (action_masks[b * O + off + a] != 0u) { any_legal = true; break; }
                }
            }
            bool apply_mask = (p.use_action_mask != 0u) && any_legal;

            float max_l = -1e30f;
            uint argmax = 0u;
            for (uint a = 0u; a < bs; ++a) {
                if (apply_mask && action_masks[b * O + off + a] == 0u) continue;
                float v = head_out[off + a];
                if (v > max_l) { max_l = v; argmax = a; }
            }
            float sum_e = 0.0f;
            float probs[MAX_ACT_HEAD_DIM];
            for (uint a = 0u; a < bs; ++a) {
                bool legal = !apply_mask || (action_masks[b * O + off + a] != 0u);
                float e = legal ? exp(head_out[off + a] - max_l) : 0.0f;
                probs[a] = e;
                sum_e += e;
            }
            float lse = max_l + log(sum_e);
            uint chosen = argmax;
            if (p.deterministic == 0u) {
                float inv_s = 1.0f / sum_e;
                float u = pcg32_uniform(&rng);
                float cdf = 0.0f;
                for (uint a = 0u; a < bs; ++a) {
                    if (probs[a] <= 0.0f) continue;
                    cdf += probs[a] * inv_s;
                    if (u < cdf) { chosen = a; break; }
                }
            }
            act_i[br] = (int32_t)chosen;
            total_lp += head_out[off + chosen] - lse;
            off += bs;
        }
        rngs[b] = rng;
        logprobs[b] = total_lp;
        if (p.skip_value == 0u) values[b] = val;
    }
}

kernel void heads_sample_rollout_f16(
    device const half*     x            [[buffer(0)]],
    device const half*     W_actor      [[buffer(1)]],
    device const float*    b_actor      [[buffer(2)]],
    device const half*     W_critic     [[buffer(3)]],
    device const float*    b_critic     [[buffer(4)]],
    device const float*    log_std      [[buffer(5)]],
    device Pcg32*          rngs         [[buffer(6)]],
    device void*           actions      [[buffer(7)]],
    device float*          logprobs     [[buffer(8)]],
    device float*          values       [[buffer(9)]],
    constant SampleParams& p            [[buffer(10)]],
    device const uint8_t*  action_masks [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    uint O = p.actor_out_dim;
    device const half* xb = x + b * H;

    float acc_v = 0.0f;
    for (uint k = lane; k < H; k += 32u) {
        acc_v += float(xb[k]) * float(W_critic[k]);
    }
    float val = simd_sum(acc_v) + b_critic[0];
    if (p.use_symlog != 0u) val = mp_symexp(val);

    float head_out[MAX_ACT_HEAD_DIM];
    for (uint c0 = 0u; c0 < O; c0 += 8u) {
        uint cnt = min(8u, O - c0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint k = lane; k < H; k += 32u) {
            float xv = float(xb[k]);
            for (uint j = 0u; j < cnt; ++j) {
                acc[j] += xv * float(W_actor[(c0 + j) * H + k]);
            }
        }
        for (uint j = 0u; j < cnt; ++j) {
            head_out[c0 + j] = simd_sum(acc[j]) + b_actor[c0 + j];
        }
    }

    if (lane == 0u) {
        sample_from_head_outputs(head_out, log_std, action_masks, rngs, actions, logprobs, values, val, b, p);
    }
}

kernel void critic_boot_rollout_f16(
    device const half*     x        [[buffer(0)]],
    device const half*     W_critic [[buffer(1)]],
    device const float*    b_critic [[buffer(2)]],
    device float*          out_val  [[buffer(3)]],
    constant SampleParams& p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    device const half* xb = x + b * H;
    float acc = 0.0f;
    for (uint k = lane; k < H; k += 32u) {
        acc += float(xb[k]) * float(W_critic[k]);
    }
    float val = simd_sum(acc) + b_critic[0];
    if (p.use_symlog != 0u) val = mp_symexp(val);
    if (lane == 0u) out_val[b] = val;
}

kernel void heads_sample_rollout_f32(
    device const float*    x            [[buffer(0)]],
    device const float*    W_actor      [[buffer(1)]],
    device const float*    b_actor      [[buffer(2)]],
    device const float*    W_critic     [[buffer(3)]],
    device const float*    b_critic     [[buffer(4)]],
    device const float*    log_std      [[buffer(5)]],
    device Pcg32*          rngs         [[buffer(6)]],
    device void*           actions      [[buffer(7)]],
    device float*          logprobs     [[buffer(8)]],
    device float*          values       [[buffer(9)]],
    constant SampleParams& p            [[buffer(10)]],
    device const uint8_t*  action_masks [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    uint O = p.actor_out_dim;
    device const float* xb = x + b * H;

    float acc_v = 0.0f;
    for (uint k = lane; k < H; k += 32u) {
        acc_v += xb[k] * W_critic[k];
    }
    float val = simd_sum(acc_v) + b_critic[0];
    if (p.use_symlog != 0u) val = mp_symexp(val);

    float head_out[MAX_ACT_HEAD_DIM];
    for (uint c0 = 0u; c0 < O; c0 += 8u) {
        uint cnt = min(8u, O - c0);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint k = lane; k < H; k += 32u) {
            float xv = xb[k];
            for (uint j = 0u; j < cnt; ++j) {
                acc[j] += xv * W_actor[(c0 + j) * H + k];
            }
        }
        for (uint j = 0u; j < cnt; ++j) {
            head_out[c0 + j] = simd_sum(acc[j]) + b_actor[c0 + j];
        }
    }

    if (lane == 0u) {
        sample_from_head_outputs(head_out, log_std, action_masks, rngs, actions, logprobs, values, val, b, p);
    }
}

kernel void critic_boot_rollout_f32(
    device const float*    x        [[buffer(0)]],
    device const float*    W_critic [[buffer(1)]],
    device const float*    b_critic [[buffer(2)]],
    device float*          out_val  [[buffer(3)]],
    constant SampleParams& p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint b = tgid * 8u + sgid;
    if (b >= p.B) return;
    uint H = p.H;
    device const float* xb = x + b * H;
    float acc = 0.0f;
    for (uint k = lane; k < H; k += 32u) {
        acc += xb[k] * W_critic[k];
    }
    float val = simd_sum(acc) + b_critic[0];
    if (p.use_symlog != 0u) val = mp_symexp(val);
    if (lane == 0u) out_val[b] = val;
}

// ============================================================================
// Permutation-Invariant Entity Multi-Head Cross-Attention + Masked Mean Pool
// Supports arbitrary active entity counts (0..MAX_ENTITIES) with presence mask
// stored in the last feature of each entity slot (ent[e, ent_dim-1] > 0.5).
// FlashAttention-style register-only softmax (zero attention matrix in DRAM!).
// ============================================================================
kernel void entity_unpack_obs(
    device const float*   obs      [[buffer(0)]], // [N, obs_stride]
    device float*         ego_in   [[buffer(1)]], // [N, ego_pad]
    device float*         ent_in   [[buffer(2)]], // [N * K, ent_pad]
    device uint8_t*       ent_mask [[buffer(3)]], // [N * K]
    constant EntityParams& p       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.N * p.max_entities;
    if (tid >= total) return;
    uint n = tid / p.max_entities;
    uint e = tid - n * p.max_entities;
    device const float* row = obs + (size_t)n * p.obs_stride;

    if (e == 0u) {
        device float* edst = ego_in + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) edst[d] = row[d];
        for (uint d = p.ego_dim; d < p.ego_pad; ++d) edst[d] = 0.0f;
    }

    device const float* esrc = row + p.ego_dim + e * p.ent_dim;
    device float* dst = ent_in + (size_t)tid * p.ent_pad;
    for (uint d = 0u; d < p.ent_dim; ++d) dst[d] = esrc[d];
    for (uint d = p.ent_dim; d < p.ent_pad; ++d) dst[d] = 0.0f;
    ent_mask[tid] = (esrc[p.ent_dim - 1u] > 0.5f) ? 1u : 0u;
}

kernel void entity_unpack_obs_f16(
    device const half*    obs      [[buffer(0)]], // [N, obs_stride]
    device half*          ego_in   [[buffer(1)]], // [N, ego_pad]
    device half*          ent_in   [[buffer(2)]], // [N * K, ent_pad]
    device uint8_t*       ent_mask [[buffer(3)]], // [N * K]
    constant EntityParams& p       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.N * p.max_entities;
    if (tid >= total) return;
    uint n = tid / p.max_entities;
    uint e = tid - n * p.max_entities;
    device const half* row = obs + (size_t)n * p.obs_stride;

    if (e == 0u) {
        device half* edst = ego_in + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) edst[d] = row[d];
        for (uint d = p.ego_dim; d < p.ego_pad; ++d) edst[d] = half(0.0h);
    }

    device const half* esrc = row + p.ego_dim + e * p.ent_dim;
    device half* dst = ent_in + (size_t)tid * p.ent_pad;
    for (uint d = 0u; d < p.ent_dim; ++d) dst[d] = esrc[d];
    for (uint d = p.ent_dim; d < p.ent_pad; ++d) dst[d] = half(0.0h);
    ent_mask[tid] = (float(esrc[p.ent_dim - 1u]) > 0.5f) ? 1u : 0u;
}

// Coalesced 4-wide SIMD-shuffle Entity Multi-Head Cross-Attention + Masked Mean Pool
// 1 thread = 4 contiguous channels (float4 / half4) -> 128-byte coalesced cacheline bursts,
// zero threadgroup barriers, zero register spills! (Requires head_dim in {4, 8, 16, 32}.)
static inline float mp_sub_simd_sum(float v, uint dh4) {
    if (dh4 >= 2u) v += simd_shuffle_xor(v, 1u);
    if (dh4 >= 4u) v += simd_shuffle_xor(v, 2u);
    if (dh4 >= 8u) v += simd_shuffle_xor(v, 4u);
    return v;
}

kernel void entity_mha_fwd(
    device const float*   ego_in   [[buffer(0)]], // [N, ego_pad]
    device const float*   ent_h    [[buffer(1)]], // [N * K, D_m]
    device const float*   Q_raw    [[buffer(2)]], // [N, D_m]
    device const float*   b_q      [[buffer(3)]], // [D_m]
    device const float*   KV_raw   [[buffer(4)]], // [N * K, 2 * D_m]
    device const float*   b_kv     [[buffer(5)]], // [2 * D_m]
    device const uint8_t* ent_mask [[buffer(6)]], // [N * K]
    device float*         enc_in   [[buffer(7)]], // [N, enc_in_pad]
    constant EntityParams& p       [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    uint Dm  = p.embed_dim;
    uint Dm4 = Dm >> 2u;
    uint total = p.N * Dm4;
    if (tid >= total) return;
    uint n    = tid / Dm4;
    uint col4 = tid - n * Dm4;
    uint col  = col4 << 2u;
    uint dh4  = p.head_dim >> 2u;
    uint K    = p.max_entities;
    uint kv4  = Dm4 << 1u;

    device float* out_n = enc_in + (size_t)n * p.enc_in_pad;
    if (col4 == 0u) {
        device const float* erow = ego_in + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) out_n[d] = erow[d];
        uint enc_in_dim = p.ego_dim + 2u * Dm;
        for (uint d = enc_in_dim; d < p.enc_in_pad; ++d) out_n[d] = 0.0f;
    }

    device const float4* Q4  = (device const float4*)Q_raw;
    device const float4* bq4 = (device const float4*)b_q;
    device const float4* KV4 = (device const float4*)KV_raw;
    device const float4* bk4 = (device const float4*)b_kv;
    device const float4* EH4 = (device const float4*)ent_h;

    float4 q4  = Q4[(size_t)n * Dm4 + col4] + bq4[col4];
    float4 bkv_k = bk4[col4];
    float4 bkv_v = bk4[Dm4 + col4];

    float attn[MAX_ENTITIES];
    float max_s = -1e30f;
    uint active = 0u;
    size_t ek0 = (size_t)n * K;
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) {
            float4 k4 = KV4[(ek0 + e) * kv4 + col4] + bkv_k;
            float s = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
            attn[e] = s;
            if (s > max_s) max_s = s;
            active++;
        } else {
            attn[e] = -1e30f;
        }
    }

    if (active > 0u) {
        float sum_e = 0.0f;
        for (uint e = 0u; e < K; ++e) {
            if (ent_mask[ek0 + e] != 0u) {
                float w = exp(attn[e] - max_s);
                attn[e] = w;
                sum_e += w;
            } else {
                attn[e] = 0.0f;
            }
        }
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        for (uint e = 0u; e < K; ++e) attn[e] *= inv_s;
    } else {
        for (uint e = 0u; e < K; ++e) attn[e] = 0.0f;
    }

    float inv_cnt = (active > 0u) ? (1.0f / float(active)) : 0.0f;
    float4 ctx4 = float4(0.0f);
    float4 pool4 = float4(0.0f);
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) {
            float4 v4 = KV4[(ek0 + e) * kv4 + Dm4 + col4] + bkv_v;
            ctx4  += attn[e] * v4;
            pool4 += EH4[(ek0 + e) * Dm4 + col4];
        }
    }
    pool4 *= inv_cnt;
    device float* dst_ctx  = out_n + p.ego_dim + col;
    device float* dst_pool = out_n + p.ego_dim + Dm + col;
    dst_ctx[0] = ctx4.x; dst_ctx[1] = ctx4.y; dst_ctx[2] = ctx4.z; dst_ctx[3] = ctx4.w;
    dst_pool[0] = pool4.x; dst_pool[1] = pool4.y; dst_pool[2] = pool4.z; dst_pool[3] = pool4.w;
}

kernel void entity_mha_fwd_f16(
    device const half*    ego_in   [[buffer(0)]],
    device const half*    ent_h    [[buffer(1)]],
    device const half*    Q_raw    [[buffer(2)]],
    device const float*   b_q      [[buffer(3)]],
    device const half*    KV_raw   [[buffer(4)]],
    device const float*   b_kv     [[buffer(5)]],
    device const uint8_t* ent_mask [[buffer(6)]],
    device half*          enc_in   [[buffer(7)]],
    constant EntityParams& p       [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    uint Dm  = p.embed_dim;
    uint Dm4 = Dm >> 2u;
    uint total = p.N * Dm4;
    if (tid >= total) return;
    uint n    = tid / Dm4;
    uint col4 = tid - n * Dm4;
    uint col  = col4 << 2u;
    uint dh4  = p.head_dim >> 2u;
    uint K    = p.max_entities;
    uint kv4  = Dm4 << 1u;

    device half* out_n = enc_in + (size_t)n * p.enc_in_pad;
    if (col4 == 0u) {
        device const half* erow = ego_in + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) out_n[d] = erow[d];
        uint enc_in_dim = p.ego_dim + 2u * Dm;
        for (uint d = enc_in_dim; d < p.enc_in_pad; ++d) out_n[d] = half(0.0h);
    }

    device const half4*  Q4  = (device const half4*)Q_raw;
    device const float4* bq4 = (device const float4*)b_q;
    device const half4*  KV4 = (device const half4*)KV_raw;
    device const float4* bk4 = (device const float4*)b_kv;
    device const half4*  EH4 = (device const half4*)ent_h;

    float4 q4    = float4(Q4[(size_t)n * Dm4 + col4]) + bq4[col4];
    float4 bkv_k = bk4[col4];
    float4 bkv_v = bk4[Dm4 + col4];

    float attn[MAX_ENTITIES];
    float max_s = -1e30f;
    uint active = 0u;
    size_t ek0 = (size_t)n * K;
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) {
            float4 k4 = float4(KV4[(ek0 + e) * kv4 + col4]) + bkv_k;
            float s = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
            attn[e] = s;
            if (s > max_s) max_s = s;
            active++;
        } else {
            attn[e] = -1e30f;
        }
    }

    if (active > 0u) {
        float sum_e = 0.0f;
        for (uint e = 0u; e < K; ++e) {
            if (ent_mask[ek0 + e] != 0u) {
                float w = exp(attn[e] - max_s);
                attn[e] = w;
                sum_e += w;
            } else {
                attn[e] = 0.0f;
            }
        }
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        for (uint e = 0u; e < K; ++e) attn[e] *= inv_s;
    } else {
        for (uint e = 0u; e < K; ++e) attn[e] = 0.0f;
    }

    float inv_cnt = (active > 0u) ? (1.0f / float(active)) : 0.0f;
    float4 ctx4 = float4(0.0f);
    float4 pool4 = float4(0.0f);
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) {
            float4 v4 = float4(KV4[(ek0 + e) * kv4 + Dm4 + col4]) + bkv_v;
            ctx4  += attn[e] * v4;
            pool4 += float4(EH4[(ek0 + e) * Dm4 + col4]);
        }
    }
    half4 hctx  = half4(ctx4);
    half4 hpool = half4(pool4 * inv_cnt);
    device half* dst_ctx  = out_n + p.ego_dim + col;
    device half* dst_pool = out_n + p.ego_dim + Dm + col;
    dst_ctx[0] = hctx.x; dst_ctx[1] = hctx.y; dst_ctx[2] = hctx.z; dst_ctx[3] = hctx.w;
    dst_pool[0] = hpool.x; dst_pool[1] = hpool.y; dst_pool[2] = hpool.z; dst_pool[3] = hpool.w;
}

kernel void entity_mha_bwd(
    device const float*   d_enc_in [[buffer(0)]], // [N, enc_in_pad]
    device const float*   Q_raw    [[buffer(1)]], // [N, D_m]
    device const float*   b_q      [[buffer(2)]], // [D_m]
    device const float*   KV_raw   [[buffer(3)]], // [N * K, 2 * D_m]
    device const float*   b_kv     [[buffer(4)]], // [2 * D_m]
    device const uint8_t* ent_mask [[buffer(5)]], // [N * K]
    device float*         d_Q      [[buffer(6)]], // [N, D_m]
    device float*         d_KV     [[buffer(7)]], // [N * K, 2 * D_m]
    device float*         d_ent_h  [[buffer(8)]], // [N * K, D_m]
    constant EntityParams& p       [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    uint Dm  = p.embed_dim;
    uint Dm4 = Dm >> 2u;
    uint total = p.N * Dm4;
    if (tid >= total) return;
    uint n    = tid / Dm4;
    uint col4 = tid - n * Dm4;
    uint col  = col4 << 2u;
    uint dh4  = p.head_dim >> 2u;
    uint K    = p.max_entities;
    uint kv4  = Dm4 << 1u;

    device const float4* Q4   = (device const float4*)Q_raw;
    device const float4* bq4  = (device const float4*)b_q;
    device const float4* KV4  = (device const float4*)KV_raw;
    device const float4* bk4  = (device const float4*)b_kv;
    device float4*       dQ4  = (device float4*)d_Q;
    device float4*       dKV4 = (device float4*)d_KV;
    device float4*       dEH4 = (device float4*)d_ent_h;

    device const float* d_in_n = d_enc_in + (size_t)n * p.enc_in_pad;
    float4 q4    = Q4[(size_t)n * Dm4 + col4] + bq4[col4];
    float4 dc4   = float4(d_in_n[p.ego_dim + col + 0u], d_in_n[p.ego_dim + col + 1u],
                          d_in_n[p.ego_dim + col + 2u], d_in_n[p.ego_dim + col + 3u]);
    float4 dp4   = float4(d_in_n[p.ego_dim + Dm + col + 0u], d_in_n[p.ego_dim + Dm + col + 1u],
                          d_in_n[p.ego_dim + Dm + col + 2u], d_in_n[p.ego_dim + Dm + col + 3u]);
    float4 bkv_k = bk4[col4];
    float4 bkv_v = bk4[Dm4 + col4];

    float attn[MAX_ENTITIES];
    float d_attn[MAX_ENTITIES];
    float max_s = -1e30f;
    uint active = 0u;
    size_t ek0 = (size_t)n * K;
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) {
            float4 k4 = KV4[(ek0 + e) * kv4 + col4] + bkv_k;
            float s = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
            attn[e] = s;
            if (s > max_s) max_s = s;
            active++;
        } else {
            attn[e] = -1e30f;
        }
    }

    float s_dot = 0.0f;
    if (active > 0u) {
        float sum_e = 0.0f;
        for (uint e = 0u; e < K; ++e) {
            if (ent_mask[ek0 + e] != 0u) {
                float w = exp(attn[e] - max_s);
                attn[e] = w;
                sum_e += w;
            } else {
                attn[e] = 0.0f;
            }
        }
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        for (uint e = 0u; e < K; ++e) attn[e] *= inv_s;

        for (uint e = 0u; e < K; ++e) {
            if (ent_mask[ek0 + e] != 0u) {
                float4 v4 = KV4[(ek0 + e) * kv4 + Dm4 + col4] + bkv_v;
                float da = mp_sub_simd_sum(dot(dc4, v4), dh4);
                d_attn[e] = da;
                s_dot += attn[e] * da;
            } else {
                d_attn[e] = 0.0f;
            }
        }
    } else {
        for (uint e = 0u; e < K; ++e) { attn[e] = 0.0f; d_attn[e] = 0.0f; }
    }

    float inv_cnt = (active > 0u) ? (1.0f / float(active)) : 0.0f;
    float4 dp_scaled = dp4 * inv_cnt;
    float4 dq4 = float4(0.0f);
    for (uint e = 0u; e < K; ++e) {
        size_t ek = ek0 + e;
        if (ent_mask[ek] != 0u) {
            float ds = attn[e] * (d_attn[e] - s_dot) * p.inv_sqrt_dh;
            float4 k4 = KV4[ek * kv4 + col4] + bkv_k;
            dq4 += ds * k4;
            dKV4[ek * kv4 + col4]       = ds * q4;
            dKV4[ek * kv4 + Dm4 + col4] = attn[e] * dc4;
            dEH4[ek * Dm4 + col4]       = dp_scaled;
        } else {
            dKV4[ek * kv4 + col4]       = float4(0.0f);
            dKV4[ek * kv4 + Dm4 + col4] = float4(0.0f);
            dEH4[ek * Dm4 + col4]       = float4(0.0f);
        }
    }
    dQ4[(size_t)n * Dm4 + col4] = dq4;
}

kernel void entity_mha_bwd_f16(
    device const half*    d_enc_in [[buffer(0)]],
    device const half*    Q_raw    [[buffer(1)]],
    device const float*   b_q      [[buffer(2)]],
    device const half*    KV_raw   [[buffer(3)]],
    device const float*   b_kv     [[buffer(4)]],
    device const uint8_t* ent_mask [[buffer(5)]],
    device half*          d_Q      [[buffer(6)]],
    device half*          d_KV     [[buffer(7)]],
    device half*          d_ent_h  [[buffer(8)]],
    constant EntityParams& p       [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    uint Dm  = p.embed_dim;
    uint Dm4 = Dm >> 2u;
    uint total = p.N * Dm4;
    if (tid >= total) return;
    uint n    = tid / Dm4;
    uint col4 = tid - n * Dm4;
    uint col  = col4 << 2u;
    uint dh4  = p.head_dim >> 2u;
    uint K    = p.max_entities;
    uint kv4  = Dm4 << 1u;

    device const half4*  Q4   = (device const half4*)Q_raw;
    device const float4* bq4  = (device const float4*)b_q;
    device const half4*  KV4  = (device const half4*)KV_raw;
    device const float4* bk4  = (device const float4*)b_kv;
    device half4*        dQ4  = (device half4*)d_Q;
    device half4*        dKV4 = (device half4*)d_KV;
    device half4*        dEH4 = (device half4*)d_ent_h;

    device const half* d_in_n = d_enc_in + (size_t)n * p.enc_in_pad;
    float4 q4    = float4(Q4[(size_t)n * Dm4 + col4]) + bq4[col4];
    float4 dc4   = float4(float(d_in_n[p.ego_dim + col + 0u]), float(d_in_n[p.ego_dim + col + 1u]),
                          float(d_in_n[p.ego_dim + col + 2u]), float(d_in_n[p.ego_dim + col + 3u]));
    float4 dp4   = float4(float(d_in_n[p.ego_dim + Dm + col + 0u]), float(d_in_n[p.ego_dim + Dm + col + 1u]),
                          float(d_in_n[p.ego_dim + Dm + col + 2u]), float(d_in_n[p.ego_dim + Dm + col + 3u]));
    float4 bkv_k = bk4[col4];
    float4 bkv_v = bk4[Dm4 + col4];

    float attn[MAX_ENTITIES];
    float d_attn[MAX_ENTITIES];
    float max_s = -1e30f;
    uint active = 0u;
    size_t ek0 = (size_t)n * K;
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) {
            float4 k4 = float4(KV4[(ek0 + e) * kv4 + col4]) + bkv_k;
            float s = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
            attn[e] = s;
            if (s > max_s) max_s = s;
            active++;
        } else {
            attn[e] = -1e30f;
        }
    }

    float s_dot = 0.0f;
    if (active > 0u) {
        float sum_e = 0.0f;
        for (uint e = 0u; e < K; ++e) {
            if (ent_mask[ek0 + e] != 0u) {
                float w = exp(attn[e] - max_s);
                attn[e] = w;
                sum_e += w;
            } else {
                attn[e] = 0.0f;
            }
        }
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        for (uint e = 0u; e < K; ++e) attn[e] *= inv_s;

        for (uint e = 0u; e < K; ++e) {
            if (ent_mask[ek0 + e] != 0u) {
                float4 v4 = float4(KV4[(ek0 + e) * kv4 + Dm4 + col4]) + bkv_v;
                float da = mp_sub_simd_sum(dot(dc4, v4), dh4);
                d_attn[e] = da;
                s_dot += attn[e] * da;
            } else {
                d_attn[e] = 0.0f;
            }
        }
    } else {
        for (uint e = 0u; e < K; ++e) { attn[e] = 0.0f; d_attn[e] = 0.0f; }
    }

    float inv_cnt = (active > 0u) ? (1.0f / float(active)) : 0.0f;
    half4 dp_scaled = half4(dp4 * inv_cnt);
    float4 dq4 = float4(0.0f);
    for (uint e = 0u; e < K; ++e) {
        size_t ek = ek0 + e;
        if (ent_mask[ek] != 0u) {
            float ds = attn[e] * (d_attn[e] - s_dot) * p.inv_sqrt_dh;
            float4 k4 = float4(KV4[ek * kv4 + col4]) + bkv_k;
            dq4 += ds * k4;
            dKV4[ek * kv4 + col4]       = half4(ds * q4);
            dKV4[ek * kv4 + Dm4 + col4] = half4(attn[e] * dc4);
            dEH4[ek * Dm4 + col4]       = dp_scaled;
        } else {
            dKV4[ek * kv4 + col4]       = half4(0.0h);
            dKV4[ek * kv4 + Dm4 + col4] = half4(0.0h);
            dEH4[ek * Dm4 + col4]       = half4(0.0h);
        }
    }
    dQ4[(size_t)n * Dm4 + col4] = half4(dq4);
}

kernel void entity_repack_dobs(
    device const float*   d_enc_in [[buffer(0)]], // [N, enc_in_pad]
    device const float*   d_ego_q  [[buffer(1)]], // [N, ego_pad]
    device const float*   d_ent_in [[buffer(2)]], // [N * K, ent_pad]
    device float*         d_obs    [[buffer(3)]], // [N, obs_stride]
    constant EntityParams& p       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.N * p.max_entities;
    if (tid >= total) return;
    uint n = tid / p.max_entities;
    uint e = tid - n * p.max_entities;
    device float* dst = d_obs + (size_t)n * p.obs_stride;
    if (e == 0u) {
        device const float* de1 = d_enc_in + (size_t)n * p.enc_in_pad;
        device const float* de2 = d_ego_q  + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) dst[d] = de1[d] + de2[d];
    }
    device const float* src_e = d_ent_in + (size_t)tid * p.ent_pad;
    device float* dst_e = dst + p.ego_dim + e * p.ent_dim;
    for (uint d = 0u; d < p.ent_dim; ++d) dst_e[d] = src_e[d];
}

kernel void entity_repack_dobs_f16(
    device const half*    d_enc_in [[buffer(0)]],
    device const half*    d_ego_q  [[buffer(1)]],
    device const half*    d_ent_in [[buffer(2)]],
    device half*          d_obs    [[buffer(3)]],
    constant EntityParams& p       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.N * p.max_entities;
    if (tid >= total) return;
    uint n = tid / p.max_entities;
    uint e = tid - n * p.max_entities;
    device half* dst = d_obs + (size_t)n * p.obs_stride;
    if (e == 0u) {
        device const half* de1 = d_enc_in + (size_t)n * p.enc_in_pad;
        device const half* de2 = d_ego_q  + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) dst[d] = half(float(de1[d]) + float(de2[d]));
    }
    device const half* src_e = d_ent_in + (size_t)tid * p.ent_pad;
    device half* dst_e = dst + p.ego_dim + e * p.ent_dim;
    for (uint d = 0u; d < p.ent_dim; ++d) dst_e[d] = src_e[d];
}
