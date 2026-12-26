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

// ============================================================================
// Apple M4 Tensor-Core Implicit-GEMM 3x3 Conv2D Trio (Fwd+SiLU, Bwd dX, Bwd dW+db)
//   - Zero im2col DRAM buffers (0 bytes extra activation memory!)
//   - <= 6.75 KB SRAM per TG (4 TGs/core = 100% 32/32 SIMD occupancy on Apple9!)
//   - Stride-36 bank-conflict-free SRAM crossbar transpose into simdgroup_half8x8 MMA
//   - Stride-68 SRAM transpose epilogue for 32-wide coalesced NCHW DRAM writes on any odd/even HxW
// ============================================================================
kernel void conv2d_3x3_silu_sgm_f16(
    device const half*  x    [[buffer(0)]],
    device const half*  W    [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device half*        pre  [[buffer(3)]],
    device half*        out  [[buffer(4)]],
    constant ConvParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint hw_out = p.H_out * p.W_out;
    const uint M      = p.N * hw_out;
    const uint K      = p.C_in * 9u;
    const uint w_row  = (K + 3u) & ~3u;
    const uint m0     = tgid.y * 64u;
    const uint oc0    = tgid.x * 32u;
    if (m0 >= M || oc0 >= p.C_out) return;

    const uint sg_m = sgid >> 1;   // 0..3 -> 16 spatial pixels each (64 total)
    const uint sg_n = sgid & 1u;   // 0..1 -> 16 output channels each (32 total)

    // 6,912 B (6.75 KB <= 8 KB -> 4 TGs/core on Apple M4!):
    //   MMA:      sA[64][36] half (4,608 B) + sB[32][36] half (2,304 B)
    //   Epilogue: sOut[16][68] half (2,176 B) + sPre[16][68] half (2,176 B) = 4,352 B
    threadgroup float4 sBuf4[432];
    threadgroup half*  sA   = (threadgroup half*)sBuf4;
    threadgroup half*  sB   = sA + 64u * 36u;
    threadgroup half*  sOut = (threadgroup half*)sBuf4;
    threadgroup half*  sPre = sOut + 16u * 68u;

    const uint a_r       = lid >> 2;
    const uint a_c0      = (lid & 3u) * 8u;
    const uint gm        = m0 + a_r;
    const bool a_valid   = gm < M;
    const uint a_n       = a_valid ? (gm / hw_out) : 0u;
    const uint a_sp      = a_valid ? (gm - a_n * hw_out) : 0u;
    const uint a_oh      = a_valid ? (a_sp / p.W_out) : 0u;
    const uint a_ow      = a_valid ? (a_sp - a_oh * p.W_out) : 0u;
    const int  a_ih0     = (int)(a_oh * p.stride) - 1;
    const int  a_iw0     = (int)(a_ow * p.stride) - 1;
    const size_t x_n_off = (size_t)a_n * p.in_sample_stride;

    const uint b_r   = lid >> 3;
    const uint b_c4  = (lid & 7u) * 4u;
    const uint goc_b = oc0 + b_r;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        half hv[8];
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint gk = k0 + a_c0 + u;
            half v = half(0.0h);
            if (a_valid && gk < K) {
                const uint ic  = (gk * 7282u) >> 16u;
                const uint rem = gk - ic * 9u;
                const uint kh  = (rem >= 6u) ? 2u : ((rem >= 3u) ? 1u : 0u);
                const uint kw  = rem - kh * 3u;
                const int  ih  = a_ih0 + (int)kh;
                const int  iw  = a_iw0 + (int)kw;
                if ((uint)ih < p.H_in && (uint)iw < p.W_in) {
                    v = x[x_n_off + ((size_t)ic * p.H_in + (uint)ih) * p.W_in + (uint)iw];
                }
            }
            hv[u] = v;
        }
        *(threadgroup half4*)(sA + a_r * 36u + a_c0 + 0u) = half4(hv[0], hv[1], hv[2], hv[3]);
        *(threadgroup half4*)(sA + a_r * 36u + a_c0 + 4u) = half4(hv[4], hv[5], hv[6], hv[7]);

        half4 bv = half4(0.0h);
        const uint gk_b = k0 + b_c4;
        if (goc_b < p.C_out && gk_b < K) {
            device const half* wr = W + (size_t)goc_b * w_row + gk_b;
            if (gk_b + 4u <= K) {
                bv = *(device const half4*)wr;
            } else {
                bv = half4(wr[0],
                           (gk_b + 1u < K) ? wr[1] : half(0.0h),
                           (gk_b + 2u < K) ? wr[2] : half(0.0h),
                           half(0.0h));
            }
        }
        *(threadgroup half4*)(sB + b_r * 36u + b_c4) = bv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, K - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(bf[j], sB + (sg_n * 16u + j * 8u) * 36u + kk, 36u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    const uint e_r      = lid & 63u;
    const uint e_oc_sub = lid >> 6;
    const uint e_gm     = m0 + e_r;
    const bool e_valid  = e_gm < M;
    const uint e_n      = e_valid ? (e_gm / hw_out) : 0u;
    const uint e_sp     = e_valid ? (e_gm - e_n * hw_out) : 0u;
    const bool w_pre    = p.write_pre != 0u;

    for (uint pass = 0u; pass < 2u; ++pass) {
        if (sg_n == pass) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint   oc_l = j * 8u + fr_c;
                const uint   goc  = oc0 + pass * 16u + oc_l;
                const float2 b2   = float2((goc < p.C_out) ? bias[goc] : 0.0f,
                                           (goc + 1u < p.C_out) ? bias[goc + 1u] : 0.0f);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const uint   r = sg_m * 16u + i * 8u + fr_r;
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + b2;
                    const half2  y = half2(u * mp_sigmoid2(u));
                    sOut[(oc_l + 0u) * 68u + r] = y.x;
                    sOut[(oc_l + 1u) * 68u + r] = y.y;
                    if (w_pre) {
                        sPre[(oc_l + 0u) * 68u + r] = half(u.x);
                        sPre[(oc_l + 1u) * 68u + r] = half(u.y);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (e_valid) {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint oc_l = q * 4u + e_oc_sub;
                const uint goc  = oc0 + pass * 16u + oc_l;
                if (goc < p.C_out) {
                    const size_t dst = ((size_t)e_n * p.C_out + goc) * hw_out + e_sp;
                    out[dst] = sOut[oc_l * 68u + e_r];
                    if (w_pre) pre[dst] = sPre[oc_l * 68u + e_r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void conv2d_3x3_bwd_dx_sgm_f16(
    device const half*  d_pre [[buffer(0)]],
    device const half*  W     [[buffer(1)]],
    device half*        d_x   [[buffer(2)]],
    constant ConvParams& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint hw_in  = p.H_in * p.W_in;
    const uint hw_out = p.H_out * p.W_out;
    const uint M_in   = p.N * hw_in;
    const uint K_dx   = p.C_out * 9u;
    const uint w_row  = (p.C_in * 9u + 3u) & ~3u;
    const uint m0     = tgid.y * 64u;
    const uint ic0    = tgid.x * 32u;
    if (m0 >= M_in || ic0 >= p.C_in) return;

    const uint sg_m = sgid >> 1;
    const uint sg_n = sgid & 1u;

    threadgroup float4 sBuf4[432];
    threadgroup half*  sA   = (threadgroup half*)sBuf4;
    threadgroup half*  sB   = sA + 64u * 36u;
    threadgroup half*  sOut = (threadgroup half*)sBuf4;

    const uint a_r      = lid >> 2;
    const uint a_c0     = (lid & 3u) * 8u;
    const uint gm       = m0 + a_r;
    const bool a_valid  = gm < M_in;
    const uint a_n      = a_valid ? (gm / hw_in) : 0u;
    const uint a_sp     = a_valid ? (gm - a_n * hw_in) : 0u;
    const uint a_ih     = a_valid ? (a_sp / p.W_in) : 0u;
    const uint a_iw     = a_valid ? (a_sp - a_ih * p.W_in) : 0u;
    const size_t dp_n   = (size_t)a_n * p.C_out * hw_out;

    const uint b_r   = lid >> 3;
    const uint b_c0  = (lid & 7u) * 4u;
    const uint gic_b = ic0 + b_r;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K_dx; k0 += 32u) {
        half hv[8];
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint gk = k0 + a_c0 + u;
            half v = half(0.0h);
            if (a_valid && gk < K_dx) {
                const uint oc  = (gk * 7282u) >> 16u;
                const uint rem = gk - oc * 9u;
                const uint kh  = (rem >= 6u) ? 2u : ((rem >= 3u) ? 1u : 0u);
                const uint kw  = rem - kh * 3u;
                const int  nh  = (int)a_ih + 1 - (int)kh;
                const int  nw  = (int)a_iw + 1 - (int)kw;
                if (nh >= 0 && nw >= 0) {
                    uint oh = 0u, ow = 0u;
                    bool ok_st = false;
                    if (p.stride == 1u) {
                        oh = (uint)nh; ow = (uint)nw; ok_st = true;
                    } else if (p.stride == 2u) {
                        if (((nh | nw) & 1) == 0) { oh = (uint)nh >> 1u; ow = (uint)nw >> 1u; ok_st = true; }
                    } else if (((uint)nh % p.stride) == 0u && ((uint)nw % p.stride) == 0u) {
                        oh = (uint)nh / p.stride; ow = (uint)nw / p.stride; ok_st = true;
                    }
                    if (ok_st && oh < p.H_out && ow < p.W_out) {
                        v = d_pre[dp_n + (size_t)oc * hw_out + (size_t)oh * p.W_out + ow];
                    }
                }
            }
            hv[u] = v;
        }
        *(threadgroup half4*)(sA + a_r * 36u + a_c0 + 0u) = half4(hv[0], hv[1], hv[2], hv[3]);
        *(threadgroup half4*)(sA + a_r * 36u + a_c0 + 4u) = half4(hv[4], hv[5], hv[6], hv[7]);

        half wv[4];
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint gk = k0 + b_c0 + u;
            half v = half(0.0h);
            if (gic_b < p.C_in && gk < K_dx) {
                const uint oc  = (gk * 7282u) >> 16u;
                const uint rem = gk - oc * 9u;
                v = W[(size_t)oc * w_row + (size_t)gic_b * 9u + rem];
            }
            wv[u] = v;
        }
        *(threadgroup half4*)(sB + b_r * 36u + b_c0) = half4(wv[0], wv[1], wv[2], wv[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, K_dx - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[2];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(bf[j], sB + (sg_n * 16u + j * 8u) * 36u + kk, 36u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    const uint e_r      = lid & 63u;
    const uint e_ic_sub = lid >> 6;
    const uint e_gm     = m0 + e_r;
    const bool e_valid  = e_gm < M_in;
    const uint e_n      = e_valid ? (e_gm / hw_in) : 0u;
    const uint e_sp     = e_valid ? (e_gm - e_n * hw_in) : 0u;

    for (uint pass = 0u; pass < 2u; ++pass) {
        if (sg_n == pass) {
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                const uint ic_l = j * 8u + fr_c;
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const uint  r = sg_m * 16u + i * 8u + fr_r;
                    const half2 y = half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()));
                    sOut[(ic_l + 0u) * 68u + r] = y.x;
                    sOut[(ic_l + 1u) * 68u + r] = y.y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (e_valid) {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint ic_l = q * 4u + e_ic_sub;
                const uint gic  = ic0 + pass * 16u + ic_l;
                if (gic < p.C_in) {
                    d_x[(size_t)e_n * p.in_sample_stride + (size_t)gic * hw_in + e_sp] = sOut[ic_l * 68u + e_r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void conv2d_3x3_bwd_dw_db_sgm_f16(
    device const half*  x       [[buffer(0)]],
    device const half*  d_pre   [[buffer(1)]],
    device float*       part_dw [[buffer(2)]],
    device float*       part_db [[buffer(3)]],
    constant ConvParams& p      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint K       = p.C_in * 9u;
    const uint k_tile  = tgid.x;
    const uint oc_tile = tgid.y;
    const uint g_m     = tgid.z;
    const uint k0_out  = k_tile * 32u;
    const uint oc0     = oc_tile * 32u;
    if (k0_out >= K || oc0 >= p.C_out || g_m >= p.split_n) return;

    const uint hw_out  = p.H_out * p.W_out;
    const uint M       = p.N * hw_out;
    const uint m_per   = (((M + p.split_n - 1u) / p.split_n) + 31u) & ~31u;
    const uint m_start = g_m * m_per;
    const uint m_end   = (m_start < M) ? min(M, m_start + m_per) : m_start;

    const uint sg_m = sgid >> 2;  // 0..1 -> 16 C_out rows each
    const uint sg_n = sgid & 3u;  // 0..3 -> 8 K cols each

    // 4,608 B (4.5 KB -> 4 TGs/core on M4!): sD[32][36] half + sX[32][36] half; aliased by sDb[32][32] float (4,096 B)
    threadgroup float4 sBuf4[288];
    threadgroup half*  sD  = (threadgroup half*)sBuf4;
    threadgroup half*  sX  = sD + 32u * 36u;
    threadgroup float* sDb = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2];
    acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint r_l  = lid >> 3;           // 0..31 spatial pixel within 32-row chunk
    const uint c0_l = (lid & 7u) * 4u;    // 0, 4, ..., 28
    const bool do_db = (k_tile == 0u);
    float4 db_acc = float4(0.0f);

    for (uint m0 = m_start; m0 < m_end; m0 += 32u) {
        const uint gm      = m0 + r_l;
        const bool m_valid = gm < m_end;
        const uint n_m     = m_valid ? (gm / hw_out) : 0u;
        const uint sp_m    = m_valid ? (gm - n_m * hw_out) : 0u;
        const uint oh_m    = m_valid ? (sp_m / p.W_out) : 0u;
        const uint ow_m    = m_valid ? (sp_m - oh_m * p.W_out) : 0u;
        const int  ih0     = (int)(oh_m * p.stride) - 1;
        const int  iw0     = (int)(ow_m * p.stride) - 1;
        const size_t x_off = (size_t)n_m * p.in_sample_stride;

        half dv[4];
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint goc = oc0 + c0_l + u;
            dv[u] = (m_valid && goc < p.C_out) ? d_pre[((size_t)n_m * p.C_out + goc) * hw_out + sp_m] : half(0.0h);
        }
        const half4 dv4 = half4(dv[0], dv[1], dv[2], dv[3]);
        *(threadgroup half4*)(sD + r_l * 36u + c0_l) = dv4;
        if (do_db) db_acc += float4(dv4);

        half xv[4];
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint gk = k0_out + c0_l + u;
            half v = half(0.0h);
            if (m_valid && gk < K) {
                const uint ic  = (gk * 7282u) >> 16u;
                const uint rem = gk - ic * 9u;
                const uint kh  = (rem >= 6u) ? 2u : ((rem >= 3u) ? 1u : 0u);
                const uint kw  = rem - kh * 3u;
                const int  ih  = ih0 + (int)kh;
                const int  iw  = iw0 + (int)kw;
                if ((uint)ih < p.H_in && (uint)iw < p.W_in) {
                    v = x[x_off + ((size_t)ic * p.H_in + (uint)ih) * p.W_in + (uint)iw];
                }
            }
            xv[u] = v;
        }
        *(threadgroup half4*)(sX + r_l * 36u + c0_l) = half4(xv[0], xv[1], xv[2], xv[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af0, af1, bf;
            simdgroup_load(af0, sD + kk * 36u + (sg_m * 16u + 0u), 36u, ulong2(0), true);
            simdgroup_load(af1, sD + kk * 36u + (sg_m * 16u + 8u), 36u, ulong2(0), true);
            simdgroup_load(bf,  sX + kk * 36u + sg_n * 8u,         36u);
            simdgroup_multiply_accumulate(acc[0], af0, bf, acc[0]);
            simdgroup_multiply_accumulate(acc[1], af1, bf, acc[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const size_t w_total = (size_t)p.C_out * K;
    const uint   gk      = k0_out + sg_n * 8u + fr_c;

    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        const uint   goc = oc0 + sg_m * 16u + i * 8u + fr_r;
        const float2 v   = reinterpret_cast<thread float2&>(acc[i].thread_elements());
        if (goc < p.C_out) {
            if (gk + 0u < K) part_dw[(size_t)g_m * w_total + (size_t)goc * K + gk + 0u] = v.x;
            if (gk + 1u < K) part_dw[(size_t)g_m * w_total + (size_t)goc * K + gk + 1u] = v.y;
        }
    }

    if (do_db) {
        *(threadgroup float4*)(sDb + r_l * 32u + c0_l) = db_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u && (oc0 + lid) < p.C_out) {
            float sum = 0.0f;
            for (uint r = 0u; r < 32u; ++r) sum += sDb[r * 32u + lid];
            part_db[(size_t)g_m * p.C_out + oc0 + lid] = sum;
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

kernel void cast_f32_to_f16_trans(
    device const float*        src [[buffer(0)]],
    device half*               dst [[buffer(1)]],
    constant FlashTransParams& p   [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < p.total_params) {
        const half hw = half(src[tid]);
        dst[tid] = hw;
        const uint enc_end = p.w_enc_off + 64u * p.enc_cols;
        if (tid >= p.w_enc_off && tid < enc_end) {
            const uint rel = tid - p.w_enc_off;
            const uint r   = rel / p.enc_cols;
            const uint c   = rel - r * p.enc_cols;
            dst[p.w_enc_t_off + c * 64u + r] = hw;
        } else if (tid >= p.w_blk_off && tid < p.w_blk_off + 4096u) {
            const uint rel = tid - p.w_blk_off;
            dst[p.w_blk_t_off + (rel & 63u) * 64u + (rel >> 6)] = hw;
        }
    }
    const uint k8 = (p.enc_cols + 7u) & ~7u;
    const uint pad_elems = (k8 - p.enc_cols) * 64u;
    if (tid < pad_elems) {
        dst[p.w_enc_t_off + p.enc_cols * 64u + tid] = 0.0h;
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

// Looped-Depth Residual MLP Elementwise Forward & Backward (FP32 & half4 Vectorized FP16)
// Forward:  out = h_in + gate * SiLU(pre + bias)
// Backward: du = dy * gate * SiLU'(pre + bias), dg_elem = dy * SiLU(pre + bias), dx_skip = dy
kernel void loop_res_silu_fwd(
    device const float*     h_in [[buffer(0)]],
    device const float*     pre  [[buffer(1)]],
    device const float*     bias [[buffer(2)]],
    device const float*     gate [[buffer(3)]],
    device float*           out  [[buffer(4)]],
    constant BiasActParams& p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    out[idx] = h_in[idx] + gate[gid.x] * (u * s);
}

kernel void loop_res_silu_bwd(
    device const float*     dy      [[buffer(0)]],
    device const float*     pre     [[buffer(1)]],
    device const float*     bias    [[buffer(2)]],
    device const float*     gate    [[buffer(3)]],
    device float*           du      [[buffer(4)]],
    device float*           dg_elem [[buffer(5)]],
    device float*           dx_skip [[buffer(6)]],
    constant BiasActParams& p       [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.D || gid.y >= p.N) return;
    uint idx = gid.y * p.D + gid.x;
    float g_dy = dy[idx];
    float u = pre[idx] + bias[gid.x];
    float s = mp_sigmoid(u);
    float silu_u = u * s;
    float dsilu  = s * (1.0f + u * (1.0f - s));
    du[idx]      = g_dy * gate[gid.x] * dsilu;
    dg_elem[idx] = g_dy * silu_u;
    dx_skip[idx] = g_dy;
}

kernel void loop_res_silu_fwd_f16(
    device const half4*     h_in [[buffer(0)]],
    device const half4*     pre  [[buffer(1)]],
    device const float4*    bias [[buffer(2)]],
    device const float4*    gate [[buffer(3)]],
    device half4*           out  [[buffer(4)]],
    constant BiasActParams& p    [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D4 = p.D >> 2u;
    if (gid.x >= D4 || gid.y >= p.N) return;
    uint idx = gid.y * D4 + gid.x;
    float4 u = float4(pre[idx]) + bias[gid.x];
    float4 s = mp_sigmoid4(u);
    out[idx] = half4(float4(h_in[idx]) + gate[gid.x] * (u * s));
}

kernel void loop_res_silu_bwd_f16(
    device const half4*     dy      [[buffer(0)]],
    device const half4*     pre     [[buffer(1)]],
    device const float4*    bias    [[buffer(2)]],
    device const float4*    gate    [[buffer(3)]],
    device half4*           du      [[buffer(4)]],
    device half4*           dg_elem [[buffer(5)]],
    device half4*           dx_skip [[buffer(6)]],
    constant BiasActParams& p       [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint D4 = p.D >> 2u;
    if (gid.x >= D4 || gid.y >= p.N) return;
    uint idx = gid.y * D4 + gid.x;
    half4  dy_h = dy[idx];
    float4 g_dy = float4(dy_h);
    float4 u = float4(pre[idx]) + bias[gid.x];
    float4 s = mp_sigmoid4(u);
    float4 silu_u = u * s;
    float4 dsilu  = s * (1.0f + u * (1.0f - s));
    du[idx]      = half4(g_dy * gate[gid.x] * dsilu);
    dg_elem[idx] = half4(g_dy * silu_u);
    dx_skip[idx] = dy_h;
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
// Zero-MPS All-Simdgroup Forward Linear (FP16 & FP32+Bias Output),
// Fused dX (+ Accumulate / SiLU Backward), and Split-K Fused dW + db Kernels!
// ============================================================================
kernel void sgm_64x64_linear_f16(
    device const half*        A    [[buffer(0)]],
    device const half*        B    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device half*              C    [[buffer(3)]],
    constant SgmLinearParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K, add_b = p.add_bias;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1;

    threadgroup float4 sBuf4[576];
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

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if ((sg_m >> 1) == half_i) {
            uint local_m = (sg_m & 1u) * 16u;
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (local_m + i * 8u) * 68u + (sg_n * 32u + j * 8u), 68u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;
            uint c4 = idx & 15u;
            uint gr = m0 + half_i * 32u + r;
            uint gc = n0 + c4 * 4u;
            if (gr < M && gc < N) {
                float4 v = *(threadgroup float4*)(sEp + r * 68u + c4 * 4u);
                if (add_b != 0u) v += *(device const float4*)(bias + gc);
                *(device half4*)(C + (size_t)gr * N + gc) = half4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fuses sa_ctx @ W_sa_out^T + entity_sa_res_add_f16 (residual e0 + bias + ent_mask) into ONE 9.0 KB tensor-core pass,
// completely eliminating t_sa_out / r_sa_out DRAM writes & reads and the entity_sa_res_add_f16 kernel launch!
kernel void sgm_64x64_linear_res_mask_f16(
    device const half*        A        [[buffer(0)]],
    device const half*        B        [[buffer(1)]],
    device const float*       bias     [[buffer(2)]],
    device const half*        e0       [[buffer(3)]],
    device const uint8_t*     ent_mask [[buffer(4)]],
    device half*              C        [[buffer(5)]],
    constant SgmLinearParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1;

    threadgroup float4 sBuf4[576];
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

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if ((sg_m >> 1) == half_i) {
            uint local_m = (sg_m & 1u) * 16u;
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (local_m + i * 8u) * 68u + (sg_n * 32u + j * 8u), 68u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;
            uint c4 = idx & 15u;
            uint gr = m0 + half_i * 32u + r;
            uint gc = n0 + c4 * 4u;
            if (gr < M && gc < N) {
                if (ent_mask[gr] == 0u) {
                    *(device half4*)(C + (size_t)gr * N + gc) = half4(0.0h);
                } else {
                    // Match entity_sa_res_add_f16. Adding the bias first changes the
                    // final half when the residual and projection nearly cancel.
                    #pragma clang fp reassociate(off)
                    float4 raw = *(threadgroup float4*)(sEp + r * 68u + c4 * 4u);
                    float4 e0v = float4(*(device const half4*)(e0 + (size_t)gr * N + gc));
                    float4 bv  = *(device const float4*)(bias + gc);
                    *(device half4*)(C + (size_t)gr * N + gc) = half4(e0v + float4(half4(raw)) + bv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sgm_64x64_linear_f32out_f16(
    device const half*        A    [[buffer(0)]],
    device const half*        B    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device float*             C    [[buffer(3)]],
    constant SgmLinearParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K, add_b = p.add_bias;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1;

    threadgroup float4 sBuf4[576];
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

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if ((sg_m >> 1) == half_i) {
            uint local_m = (sg_m & 1u) * 16u;
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (local_m + i * 8u) * 68u + (sg_n * 32u + j * 8u), 68u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;
            uint c4 = idx & 15u;
            uint gr = m0 + half_i * 32u + r;
            uint gc = n0 + c4 * 4u;
            if (gr < M && gc < N) {
                float4 v = *(threadgroup float4*)(sEp + r * 68u + c4 * 4u);
                if (gc + 0u < N) C[(size_t)gr * N + gc + 0u] = v.x + (add_b ? bias[gc + 0u] : 0.0f);
                if (gc + 1u < N) C[(size_t)gr * N + gc + 1u] = v.y + (add_b ? bias[gc + 1u] : 0.0f);
                if (gc + 2u < N) C[(size_t)gr * N + gc + 2u] = v.z + (add_b ? bias[gc + 2u] : 0.0f);
                if (gc + 3u < N) C[(size_t)gr * N + gc + 3u] = v.w + (add_b ? bias[gc + 3u] : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused Backward dX = dY[M, K] @ W[K, N] (+ optional Accumulate / SiLU Backward Epilogue!)
// mode 0: Out = dY @ W
// mode 1: Out = Acc + dY @ W
// mode 2: Out = (dY @ W) * silu'(Pre + bias)
// mode 3: Out = (Acc + dY @ W) * silu'(Pre + bias)
kernel void sgm_64x64_dx_f16(
    device const half*    dY   [[buffer(0)]],
    device const half*    W    [[buffer(1)]],
    device const half*    Acc  [[buffer(2)]],
    device const half*    Pre  [[buffer(3)]],
    device const float*   bias [[buffer(4)]],
    device half*          Out  [[buffer(5)]],
    constant SgmDxParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K, dy_s = p.dy_stride, mode = p.mode;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = sgid >> 1;
    uint sg_n = sgid & 1;

    // 9.2 KB SRAM: sA[64, 36] (4608B) + sB[32, 68] (4352B) = 8960B <= 9216B; sEp[32, 68] float = 8704B
    threadgroup float4 sBuf4[576];
    threadgroup half*  sA  = (threadgroup half*)sBuf4;
    threadgroup half*  sB  = sA + (64u * 36u);
    threadgroup float* sEp = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool dy_aligned4 = ((dy_s & 3u) == 0u);
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        // Load sA[64, 32] from dY[m0..m0+63, k0..k0+31] and sB[32, 64] from W[k0..k0+31, n0..n0+63]
        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint ra  = idx >> 3;      // 0..63
            uint ca4 = idx & 7u;      // 0..7
            uint gr  = m0 + ra;
            uint gk  = k0 + ca4 * 4u;
            half4 av = half4(0.0h);
            if (gr < M && gk < K) {
                if (dy_aligned4 && gk + 4u <= K) {
                    av = *(device const half4*)(dY + (size_t)gr * dy_s + gk);
                } else {
                    if (gk + 0u < K) av.x = dY[(size_t)gr * dy_s + gk + 0u];
                    if (gk + 1u < K) av.y = dY[(size_t)gr * dy_s + gk + 1u];
                    if (gk + 2u < K) av.z = dY[(size_t)gr * dy_s + gk + 2u];
                    if (gk + 3u < K) av.w = dY[(size_t)gr * dy_s + gk + 3u];
                }
            }
            *(threadgroup half4*)(sA + ra * 36u + ca4 * 4u) = av;

            uint rb  = idx >> 4;      // 0..31
            uint cb4 = idx & 15u;     // 0..15
            uint wr  = k0 + rb;
            uint wc  = n0 + cb4 * 4u;
            *(threadgroup half4*)(sB + rb * 68u + cb4 * 4u) =
                (wr < K && wc < N) ? *(device const half4*)(W + (size_t)wr * N + wc) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_end = min(32u, K - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sB + kk * 68u + (sg_n * 32u + j * 8u), 68u);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if ((sg_m >> 1) == half_i) {
            uint local_m = (sg_m & 1u) * 16u;
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (local_m + i * 8u) * 68u + (sg_n * 32u + j * 8u), 68u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;
            uint c4 = idx & 15u;
            uint gr = m0 + half_i * 32u + r;
            uint gc = n0 + c4 * 4u;
            if (gr < M && gc < N) {
                float4 v = *(threadgroup float4*)(sEp + r * 68u + c4 * 4u);
                if (mode == 1u || mode == 3u) {
                    v += float4(*(device const half4*)(Acc + (size_t)gr * N + gc));
                }
                if (mode == 2u || mode == 3u) {
                    float4 u = float4(*(device const half4*)(Pre + (size_t)gr * N + gc)) + *(device const float4*)(bias + gc);
                    float4 s = mp_sigmoid4(u);
                    v = v * s * (1.0f + u * (1.0f - s));
                }
                *(device half4*)(Out + (size_t)gr * N + gc) = half4(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Split-K 32x32 4-Simdgroup Fused dW + db Kernel (4.6 KB SRAM -> 6 TGs/core!)
// Computes dW[M, N] = scale * dY[K, M]^T @ X[K, N] and optionally db[M] = scale * sum_k dY[k, M]
// in ONE DRAM pass with 100% GPU core saturation even on tall-skinny RL matrices (e.g. 64x8 @ K=262144)!
kernel void sgm_splitk_dw_db_f16(
    device const half*    dY      [[buffer(0)]],
    device const half*    X       [[buffer(1)]],
    device float*         dW_out  [[buffer(2)]], // [split_k, M, N] (or direct dW[M, N] when split_k == 1)
    device float*         db_out  [[buffer(3)]], // [split_k, M] (or direct db[M] when split_k == 1)
    constant SgmDwParams& p       [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K, dy_s = p.dy_stride, sk = p.split_k;
    uint m0 = tgid.y * 32u;
    uint n0 = tgid.x * 32u;
    uint s_id = tgid.z;
    if (m0 >= M || n0 >= N || s_id >= sk) return;

    uint k_per = ((K + sk - 1u) / sk + 31u) & ~31u;
    uint k_start = s_id * k_per;
    uint k_end_slice = (k_start < K) ? min(K, k_start + k_per) : k_start;

    uint sg_m = sgid >> 1; // 0..1 (16 rows of M each)
    uint sg_n = sgid & 1;  // 0..1 (16 cols of N each)

    // 4,608 B SRAM: sA[32, 36] half (2304B) + sB[32, 36] half (2304B), aliased by sEp[32, 36] float (4608B)!
    threadgroup float4 sBuf4[288];
    threadgroup half*  sA  = (threadgroup half*)sBuf4;
    threadgroup half*  sB  = sA + (32u * 36u);
    threadgroup float* sEp = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool dy_aligned4 = ((dy_s & 3u) == 0u);
    const bool do_db = (n0 == 0u && p.write_db != 0u);
    float4 db_acc = float4(0.0f);

    for (uint k0 = k_start; k0 < k_end_slice; k0 += 32u) {
        for (uint it = 0u; it < 2u; ++it) {
            uint idx = lid + it * 128u;
            uint r   = idx >> 3; // 0..31 (K)
            uint c4  = idx & 7u; // 0..7  (M/4 or N/4)
            uint gk  = k0 + r;

            uint gm  = m0 + c4 * 4u;
            half4 dy4 = half4(0.0h);
            if (gk < k_end_slice && gm < M) {
                if (dy_aligned4 && gm + 4u <= M) {
                    dy4 = *(device const half4*)(dY + (size_t)gk * dy_s + gm);
                } else {
                    if (gm + 0u < M) dy4.x = dY[(size_t)gk * dy_s + gm + 0u];
                    if (gm + 1u < M) dy4.y = dY[(size_t)gk * dy_s + gm + 1u];
                    if (gm + 2u < M) dy4.z = dY[(size_t)gk * dy_s + gm + 2u];
                    if (gm + 3u < M) dy4.w = dY[(size_t)gk * dy_s + gm + 3u];
                }
            }
            *(threadgroup half4*)(sA + r * 36u + c4 * 4u) = dy4;
            if (do_db) db_acc += float4(dy4);

            uint gn = n0 + c4 * 4u;
            *(threadgroup half4*)(sB + r * 36u + c4 * 4u) =
                (gk < k_end_slice && gn < N) ? *(device const half4*)(X + (size_t)gk * N + gn) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_end = min(32u, k_end_slice - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[2];
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + kk * 36u + (sg_m * 16u + i * 8u), 36u, 0, true);
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_load(bf[j], sB + kk * 36u + (sg_n * 16u + j * 8u), 36u, 0, false);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            simdgroup_store(acc[i][j], sEp + (sg_m * 16u + i * 8u) * 36u + (sg_n * 16u + j * 8u), 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    size_t w_base = (size_t)s_id * (size_t)M * (size_t)N;
    float sc = (sk == 1u) ? p.scale : 1.0f;
    bool acc_dw = (sk == 1u && p.accum_dw != 0u);
    for (uint idx = lid; idx < 256u; idx += 128u) {
        uint r  = idx >> 3;
        uint c4 = idx & 7u;
        uint gm = m0 + r;
        uint gn = n0 + c4 * 4u;
        if (gm < M && gn < N) {
            float4 v = (*(threadgroup float4*)(sEp + r * 36u + c4 * 4u)) * sc;
            device float4* dst = (device float4*)(dW_out + w_base + (size_t)gm * N + gn);
            *dst = acc_dw ? (*dst + v) : v;
        }
    }

    if (do_db) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint row = lid >> 3; // 0..15
        uint c4  = lid & 7u; // 0..7
        *(threadgroup float4*)(sEp + row * 32u + c4 * 4u) = db_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 32u && m0 + lid < M) {
            float sum = 0.0f;
            for (uint r = 0u; r < 16u; ++r) sum += sEp[r * 32u + lid];
            db_out[(size_t)s_id * M + m0 + lid] = sum * sc;
        }
    }
}

// Split-K 64x64 8-Simdgroup Fused dW + db Kernel (9.2 KB SRAM, 32 FLOPs/byte = 2x less DRAM than 32x32!)
// Used for M >= 64 && N >= 64 (e.g. MinGRU 384x128, MLP 128x128 / 64x64, Entity W_kv 128x64).
kernel void sgm_64x64_dw_db_f16(
    device const half*    dY      [[buffer(0)]],
    device const half*    X       [[buffer(1)]],
    device float*         dW_out  [[buffer(2)]],
    device float*         db_out  [[buffer(3)]],
    constant SgmDwParams& p       [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    uint M = p.M, N = p.N, K = p.K, dy_s = p.dy_stride, sk = p.split_k;
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 64u;
    uint s_id = tgid.z;
    if (m0 >= M || n0 >= N || s_id >= sk) return;

    uint k_per = ((K + sk - 1u) / sk + 31u) & ~31u;
    uint k_start = s_id * k_per;
    uint k_end_slice = (k_start < K) ? min(K, k_start + k_per) : k_start;

    uint sg_m = sgid >> 1; // 0..3 -> 16 rows of M each
    uint sg_n = sgid & 1;  // 0..1 -> 32 cols of N each

    // 9.2 KB SRAM: sA[32, 68] half (4352B) + sB[32, 68] half (4352B) = 8704B; aliased by sEp[32, 68] float (8704B)!
    threadgroup float4 sBuf4[576];
    threadgroup half*  sA  = (threadgroup half*)sBuf4;
    threadgroup half*  sB  = sA + (32u * 68u);
    threadgroup float* sEp = (threadgroup float*)sBuf4;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 4u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool do_db = (n0 == 0u && p.write_db != 0u);
    float4 db_acc = float4(0.0f);

    for (uint k0 = k_start; k0 < k_end_slice; k0 += 32u) {
        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;  // 0..31 (K)
            uint c4 = idx & 15u; // 0..15 (M/4 or N/4)
            uint gk = k0 + r;
            uint gm = m0 + c4 * 4u;
            half4 dy4 = (gk < k_end_slice && gm < M) ? *(device const half4*)(dY + (size_t)gk * dy_s + gm) : half4(0.0h);
            *(threadgroup half4*)(sA + r * 68u + c4 * 4u) = dy4;
            if (do_db) db_acc += float4(dy4);

            uint gn = n0 + c4 * 4u;
            *(threadgroup half4*)(sB + r * 68u + c4 * 4u) =
                (gk < k_end_slice && gn < N) ? *(device const half4*)(X + (size_t)gk * N + gn) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_end = min(32u, k_end_slice - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + kk * 68u + (sg_m * 16u + i * 8u), 68u, 0, true);
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf[j], sB + kk * 68u + (sg_n * 32u + j * 8u), 68u, 0, false);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    size_t w_base = (size_t)s_id * (size_t)M * (size_t)N;
    float sc = (sk == 1u) ? p.scale : 1.0f;
    bool acc_dw = (sk == 1u && p.accum_dw != 0u);
    for (uint half_i = 0u; half_i < 2u; ++half_i) {
        if ((sg_m >> 1) == half_i) {
            uint local_m = (sg_m & 1u) * 16u;
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[i][j], sEp + (local_m + i * 8u) * 68u + (sg_n * 32u + j * 8u), 68u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lid; idx < 512u; idx += 256u) {
            uint r  = idx >> 4;
            uint c4 = idx & 15u;
            uint gm = m0 + half_i * 32u + r;
            uint gn = n0 + c4 * 4u;
            if (gm < M && gn < N) {
                float4 v = (*(threadgroup float4*)(sEp + r * 68u + c4 * 4u)) * sc;
                device float4* dst = (device float4*)(dW_out + w_base + (size_t)gm * N + gn);
                *dst = acc_dw ? (*dst + v) : v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_db) {
        uint row = lid >> 4;  // 0..15
        uint c4  = lid & 15u; // 0..15
        *(threadgroup float4*)(sEp + row * 64u + c4 * 4u) = db_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < 64u && m0 + lid < M) {
            float sum = 0.0f;
            for (uint r = 0u; r < 16u; ++r) sum += sEp[r * 64u + lid];
            db_out[(size_t)s_id * M + m0 + lid] = sum * sc;
        }
    }
}

// Single-Pass Fused Training Actor + Critic Forward (reads X ONCE from DRAM, L1-caches W_actor & W_critic!)
kernel void heads_train_fwd_f16(
    device const half*         X        [[buffer(0)]],
    device const half*         W_actor  [[buffer(1)]],
    device const float*        b_actor  [[buffer(2)]],
    device const half*         W_critic [[buffer(3)]],
    device const float*        b_critic [[buffer(4)]],
    device float*              logits   [[buffer(5)]],
    device float*              values   [[buffer(6)]],
    constant TrainHeadsParams& p        [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n = tgid * 8u + sgid;
    if (n >= p.N) return;
    uint H = p.H, O = p.O;

    float acc_a[MAX_ACT_HEAD_DIM];
    for (uint a = 0u; a < O; ++a) acc_a[a] = 0.0f;
    float acc_v = 0.0f;

    device const half* xn = X + (size_t)n * H;
    for (uint d = lane * 4u; d < H; d += 128u) {
        float4 xv = float4(*(device const half4*)(xn + d));
        for (uint a = 0u; a < O; ++a) {
            float4 wa = float4(*(device const half4*)(W_actor + (size_t)a * H + d));
            acc_a[a] += dot(xv, wa);
        }
        if (p.has_critic != 0u) {
            float4 wc = float4(*(device const half4*)(W_critic + d));
            acc_v += dot(xv, wc);
        }
    }

    for (uint a = 0u; a < O; ++a) {
        float s = simd_sum(acc_a[a]);
        if (lane == 0u) logits[(size_t)n * O + a] = s + b_actor[a];
    }
    if (p.has_critic != 0u) {
        float sv = simd_sum(acc_v);
        if (lane == 0u) values[n] = sv + b_critic[0];
    }
}

// Single-Pass Fused Training Actor + Critic Backward dX (+ optional fused SiLU backward!)
// Eliminates the intermediate t_d_cur DRAM write+read on shared-critic networks!
kernel void heads_train_dx_f16(
    device const half*         d_logits [[buffer(0)]],
    device const half*         W_actor  [[buffer(1)]],
    device const half*         d_values [[buffer(2)]],
    device const half*         W_critic [[buffer(3)]],
    device const half*         Pre      [[buffer(4)]],
    device const float*        bias     [[buffer(5)]],
    device half*               Out      [[buffer(6)]],
    constant TrainHeadsParams& p        [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c4 = gid.x;
    uint n  = gid.y;
    uint col = c4 * 4u;
    if (n >= p.N || col >= p.H) return;

    float4 acc = float4(0.0f);
    device const half* dl_row = d_logits + (size_t)n * p.dy_stride;
    for (uint a = 0u; a < p.O; ++a) {
        float dl = float(dl_row[a]);
        acc += dl * float4(*(device const half4*)(W_actor + (size_t)a * p.H + col));
    }
    if (p.has_critic != 0u) {
        float dv = float(d_values[(size_t)n * 2u]);
        acc += dv * float4(*(device const half4*)(W_critic + col));
    }
    if (p.do_silu != 0u) {
        float4 u = float4(*(device const half4*)(Pre + (size_t)n * p.H + col)) + *(device const float4*)(bias + col);
        float4 s = mp_sigmoid4(u);
        acc = acc * s * (1.0f + u * (1.0f - s));
    }
    *(device half4*)(Out + (size_t)n * p.H + col) = half4(acc);
}

kernel void sgm_splitk_dw_reduce(
    device const float*   dW_part [[buffer(0)]],
    device const float*   db_part [[buffer(1)]],
    device float*         dW_out  [[buffer(2)]],
    device float*         db_out  [[buffer(3)]],
    constant SgmDwParams& p       [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint wn = p.M * p.N;
    uint tot = wn + (p.write_db ? p.M : 0u);
    if (tid >= tot) return;
    uint sk = p.split_k;
    if (tid < wn) {
        float sum = 0.0f;
        for (uint s = 0u; s < sk; ++s) sum += dW_part[(size_t)s * wn + tid];
        float v = sum * p.scale;
        if (p.accum_dw != 0u) dW_out[tid] += v;
        else                  dW_out[tid]  = v;
    } else {
        uint m = tid - wn;
        float sum = 0.0f;
        for (uint s = 0u; s < sk; ++s) sum += db_part[(size_t)s * p.M + m];
        db_out[m] = sum * p.scale;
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
    float h_tilde = mp_gru_tanh(blk_proj[p_base + H + h] + b_blk[H + h]);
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
    float4 h_tilde = mp_gru_tanh(float4(blk_proj[p_base4 + H4 + h4]) + b_blk[H4 + h4]);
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
        float h_tilde = mp_gru_tanh(blk_proj[p_idx + H + h] + bh);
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
        float h_tilde = mp_gru_tanh(blk_proj[p_idx + H + h] + bh);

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
        float2 h_tilde = mp_gru_tanh(float2(blk_proj[p_idx2 + H2 + h2]) + bh);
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
        float2 h_tilde = mp_gru_tanh(float2(blk_proj[p_idx2 + H2 + h2]) + bh);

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

    const float4 q4    = float4(Q4[(size_t)n * Dm4 + col4]) + bq4[col4];
    const float4 bkv_k = bk4[col4];
    const float4 bkv_v = bk4[Dm4 + col4];

    // FlashEntity single-pass online softmax + 32-bit ctz active-slot bitscan:
    //   - Reads ent_mask ONCE instead of 3x
    //   - Eliminates the 32-float attn[MAX_ENTITIES] register array (0 VGPR array spills!)
    //   - Fuses K dot, softmax rescaling, V accumulation, and mean-pool into ONE active-entity pass!
    const size_t ek0 = (size_t)n * K;
    uint mask_bits = 0u;
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) mask_bits |= (1u << e);
    }

    float4 ctx4  = float4(0.0f);
    float4 pool4 = float4(0.0f);
    if (mask_bits != 0u) {
        float max_s = -1e30f;
        float sum_e = 0.0f;
        uint  m     = mask_bits;
        while (m != 0u) {
            const uint   e     = ctz(m);
            m &= (m - 1u);
            const size_t ek    = ek0 + e;
            const float4 k4    = float4(KV4[ek * kv4 + col4]) + bkv_k;
            const float  s     = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
            const float  new_m = max(max_s, s);
            const float  alpha = (sum_e > 0.0f) ? exp(max_s - new_m) : 0.0f;
            const float  w     = exp(s - new_m);
            const float4 v4    = float4(KV4[ek * kv4 + Dm4 + col4]) + bkv_v;
            ctx4   = ctx4 * alpha + w * v4;
            sum_e  = sum_e * alpha + w;
            max_s  = new_m;
            pool4 += float4(EH4[ek * Dm4 + col4]);
        }
        ctx4  *= (1.0f / max(sum_e, 1e-20f));
        pool4 *= (1.0f / float(popcount(mask_bits)));
    }
    const half4 hctx  = half4(ctx4);
    const half4 hpool = half4(pool4);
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
    size_t ek0 = (size_t)n * K;
    uint mask_bits = 0u;
    for (uint e = 0u; e < K; ++e) {
        if (ent_mask[ek0 + e] != 0u) mask_bits |= (1u << e);
    }
    const uint active = popcount(mask_bits);

    uint m = mask_bits;
    while (m != 0u) {
        const uint e = ctz(m);
        m &= (m - 1u);
        float4 k4 = float4(KV4[(ek0 + e) * kv4 + col4]) + bkv_k;
        float s = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
        attn[e] = s;
        if (s > max_s) max_s = s;
    }

    float s_dot = 0.0f;
    if (active > 0u) {
        float sum_e = 0.0f;
        m = mask_bits;
        while (m != 0u) {
            const uint e = ctz(m);
            m &= (m - 1u);
            float w = exp(attn[e] - max_s);
            attn[e] = w;
            sum_e += w;
        }
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        m = mask_bits;
        while (m != 0u) {
            const uint e = ctz(m);
            m &= (m - 1u);
            const float pij = attn[e] * inv_s;
            attn[e] = pij;
            float4 v4 = float4(KV4[(ek0 + e) * kv4 + Dm4 + col4]) + bkv_v;
            float da = mp_sub_simd_sum(dot(dc4, v4), dh4);
            d_attn[e] = da;
            s_dot += pij * da;
        }
    }

    float inv_cnt = (active > 0u) ? (1.0f / float(active)) : 0.0f;
    half4 dp_scaled = half4(dp4 * inv_cnt);
    float4 dq4 = float4(0.0f);
    for (uint e = 0u; e < K; ++e) {
        size_t ek = ek0 + e;
        if (((mask_bits >> e) & 1u) != 0u) {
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

// ============================================================================
// Entity-to-Entity Masked Multi-Head Self-Attention (Zero-Spill Flash Online Softmax!)
// Supports 4 simdgroups/TG (128 threads/TG) for K<=16 and 1 simdgroup/TG for K<=32.
// Permutation-equivariant, exact zero masked leakage, 4-wide coalesced FP32/FP16!
// ============================================================================
kernel void entity_self_attn_fwd(
    device const float*   QKV_raw  [[buffer(0)]], // [N * K, 3 * D_m]
    device const float*   b_qkv    [[buffer(1)]], // [3 * D_m]
    device const uint8_t* ent_mask [[buffer(2)]], // [N * K]
    device float*         sa_ctx   [[buffer(3)]], // [N * K, D_m]
    constant EntityParams& p       [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint nh_idx = tgid * sgs + sgid;
    uint H   = p.num_heads;
    uint n   = nh_idx / H;
    if (n >= p.N) return;
    uint h   = nh_idx - n * H;
    uint Dm4 = p.embed_dim >> 2u;
    uint dh4 = p.head_dim >> 2u;
    uint qkv4 = Dm4 * 3u;
    uint K   = p.max_entities;

    uint rows_per_step = 32u / dh4;
    uint sub_row       = lane / dh4;
    uint col4_in_h     = lane & (dh4 - 1u);
    uint col4          = h * dh4 + col4_in_h;

    device const float4* QKV4 = (device const float4*)QKV_raw;
    device const float4* b4   = (device const float4*)b_qkv;
    device float4*       Out4 = (device float4*)sa_ctx;

    float4 bq = b4[col4];
    float4 bk = b4[Dm4 + col4];
    float4 bv = b4[2u * Dm4 + col4];
    size_t ek0 = (size_t)n * K;

    for (uint i = sub_row; i < K; i += rows_per_step) {
        size_t eki = ek0 + i;
        if (ent_mask[eki] == 0u) {
            Out4[eki * Dm4 + col4] = float4(0.0f);
            continue;
        }
        float4 qi = QKV4[eki * qkv4 + col4] + bq;
        float max_s = -1e30f;
        float sum_e = 0.0f;
        float4 acc  = float4(0.0f);
        for (uint j = 0u; j < K; ++j) {
            if (ent_mask[ek0 + j] != 0u) {
                float4 kj = QKV4[(ek0 + j) * qkv4 + Dm4 + col4] + bk;
                float s = mp_sub_simd_sum(dot(qi, kj), dh4) * p.inv_sqrt_dh;
                float new_m = max(max_s, s);
                float alpha = (sum_e > 0.0f) ? exp(max_s - new_m) : 0.0f;
                float w     = exp(s - new_m);
                float4 vj   = QKV4[(ek0 + j) * qkv4 + 2u * Dm4 + col4] + bv;
                acc   = acc * alpha + w * vj;
                sum_e = sum_e * alpha + w;
                max_s = new_m;
            }
        }
        Out4[eki * Dm4 + col4] = acc * (1.0f / max(sum_e, 1e-20f));
    }
}

kernel void entity_self_attn_fwd_f16(
    device const half*    QKV_raw  [[buffer(0)]],
    device const float*   b_qkv    [[buffer(1)]],
    device const uint8_t* ent_mask [[buffer(2)]],
    device half*          sa_ctx   [[buffer(3)]],
    constant EntityParams& p       [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 16,384 B (16.0 KB <= 16 KB -> 2 TGs/core on Apple M4!):
    // Caches pre-biased (K + bk) and (V + bv) per simdgroup in 1-cycle SRAM so multi-query entities reuse K/V up to 16x
    // without re-reading DRAM, and scans ONLY active entities via a uniform 32-bit ctz bitmask!
    threadgroup float4 sK[8][64];
    threadgroup float4 sV[8][64];

    const uint nh_idx = tgid * sgs + sgid;
    const uint H      = p.num_heads;
    const uint n      = nh_idx / H;
    if (n >= p.N) return;
    const uint h   = nh_idx - n * H;
    const uint Dm4 = p.embed_dim >> 2u;
    const uint dh4 = p.head_dim >> 2u;
    const uint qkv4 = Dm4 * 3u;
    const uint K   = p.max_entities;

    const uint rows_per_step = 32u / dh4;
    const uint sub_row       = lane / dh4;
    const uint col4_in_h     = lane & (dh4 - 1u);
    const uint col4          = h * dh4 + col4_in_h;

    device const half4*  QKV4 = (device const half4*)QKV_raw;
    device const float4* b4   = (device const float4*)b_qkv;
    device half4*        Out4 = (device half4*)sa_ctx;

    const size_t ek0 = (size_t)n * K;
    uint mask_bits = (lane < K && ent_mask[ek0 + lane] != 0u) ? (1u << lane) : 0u;
    mask_bits = simd_or(mask_bits);

    if (mask_bits == 0u) {
        for (uint i = sub_row; i < K; i += rows_per_step) {
            Out4[(ek0 + i) * Dm4 + col4] = half4(0.0h);
        }
        return;
    }

    const float4 bq = b4[col4];
    const float4 bk = b4[Dm4 + col4];
    const float4 bv = b4[2u * Dm4 + col4];
    const uint   j_tile = 64u / dh4;

    if (K <= j_tile) {
        for (uint j = sub_row; j < K; j += rows_per_step) {
            if (((mask_bits >> j) & 1u) != 0u) {
                const size_t ekj = ek0 + j;
                sK[sgid][j * dh4 + col4_in_h] = float4(QKV4[ekj * qkv4 + Dm4 + col4]) + bk;
                sV[sgid][j * dh4 + col4_in_h] = float4(QKV4[ekj * qkv4 + 2u * Dm4 + col4]) + bv;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = sub_row; i < K; i += rows_per_step) {
            const size_t eki = ek0 + i;
            if (((mask_bits >> i) & 1u) == 0u) {
                Out4[eki * Dm4 + col4] = half4(0.0h);
                continue;
            }
            const float4 qi = float4(QKV4[eki * qkv4 + col4]) + bq;
            float  max_s = -1e30f;
            float  sum_e = 0.0f;
            float4 acc   = float4(0.0f);
            uint   m     = mask_bits;
            while (m != 0u) {
                const uint   j     = ctz(m);
                m &= (m - 1u);
                const float4 kj    = sK[sgid][j * dh4 + col4_in_h];
                const float  s     = mp_sub_simd_sum(dot(qi, kj), dh4) * p.inv_sqrt_dh;
                const float  new_m = max(max_s, s);
                const float  alpha = (sum_e > 0.0f) ? exp(max_s - new_m) : 0.0f;
                const float  w     = exp(s - new_m);
                const float4 vj    = sV[sgid][j * dh4 + col4_in_h];
                acc   = acc * alpha + w * vj;
                sum_e = sum_e * alpha + w;
                max_s = new_m;
            }
            Out4[eki * Dm4 + col4] = half4(acc * (1.0f / max(sum_e, 1e-20f)));
        }
    } else {
        float4 acc_arr[8];
        float  max_arr[8];
        float  sum_arr[8];
        const uint n_q = (K + rows_per_step - 1u) / rows_per_step;
        for (uint qs = 0u; qs < n_q; ++qs) {
            acc_arr[qs] = float4(0.0f);
            max_arr[qs] = -1e30f;
            sum_arr[qs] = 0.0f;
        }
        for (uint j0 = 0u; j0 < K; j0 += j_tile) {
            const uint j_cnt = min(j_tile, K - j0);
            for (uint jr = sub_row; jr < j_cnt; jr += rows_per_step) {
                const uint j = j0 + jr;
                if (((mask_bits >> j) & 1u) != 0u) {
                    const size_t ekj = ek0 + j;
                    sK[sgid][jr * dh4 + col4_in_h] = float4(QKV4[ekj * qkv4 + Dm4 + col4]) + bk;
                    sV[sgid][jr * dh4 + col4_in_h] = float4(QKV4[ekj * qkv4 + 2u * Dm4 + col4]) + bv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint tile_mask = (j_cnt >= 32u) ? (mask_bits >> j0) : ((mask_bits >> j0) & ((1u << j_cnt) - 1u));
            if (tile_mask != 0u) {
                for (uint qs = 0u; qs < n_q; ++qs) {
                    const uint i = qs * rows_per_step + sub_row;
                    if (i >= K || ((mask_bits >> i) & 1u) == 0u) continue;
                    const float4 qi = float4(QKV4[(ek0 + i) * qkv4 + col4]) + bq;
                    float  max_s = max_arr[qs];
                    float  sum_e = sum_arr[qs];
                    float4 acc   = acc_arr[qs];
                    uint   m     = tile_mask;
                    while (m != 0u) {
                        const uint   jr    = ctz(m);
                        m &= (m - 1u);
                        const float4 kj    = sK[sgid][jr * dh4 + col4_in_h];
                        const float  s     = mp_sub_simd_sum(dot(qi, kj), dh4) * p.inv_sqrt_dh;
                        const float  new_m = max(max_s, s);
                        const float  alpha = (sum_e > 0.0f) ? exp(max_s - new_m) : 0.0f;
                        const float  w     = exp(s - new_m);
                        const float4 vj    = sV[sgid][jr * dh4 + col4_in_h];
                        acc   = acc * alpha + w * vj;
                        sum_e = sum_e * alpha + w;
                        max_s = new_m;
                    }
                    acc_arr[qs] = acc;
                    max_arr[qs] = max_s;
                    sum_arr[qs] = sum_e;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint qs = 0u; qs < n_q; ++qs) {
            const uint i = qs * rows_per_step + sub_row;
            if (i >= K) break;
            Out4[(ek0 + i) * Dm4 + col4] = (((mask_bits >> i) & 1u) != 0u)
                ? half4(acc_arr[qs] * (1.0f / max(sum_arr[qs], 1e-20f)))
                : half4(0.0h);
        }
    }
}

// Entity self-attention forward as 8x8 matrix products and one base-2 softmax per row, for head_dim 8, 16 and 32.
//
//   S = (Q + bq) K^T          8x8 products, one simdgroup per (row n, head h)
//   P = exp2(S - row max)     every score stays in a register: 2 per lane per 8x8 block
//   O = P V / row sum + bv
//
// The key bias is left out on purpose: it adds (q_i + bq) . bk to every score of row i, and the softmax over j removes
// a constant. The value bias is added once at the end, because each row of P sums to 1. No threadgroup memory and no
// barrier. Same buffers and dispatch as entity_self_attn_fwd_f16, which still serves the other head sizes. Rounding
// can differ from the row kernels. tests_fused.mm compares both implementations against FP32.
constant float MP_SA_LOG2E  = 1.4426950408889634f;
constant float MP_SA_NO_KEY = -1e30f;                 // not -INFINITY: fast math assumes there are none

// Lane l holds the elements (row, col) and (row, col + 1) of an 8x8 block.
static inline uint mp_sa_block_row(uint lane) { return ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u); }
static inline uint mp_sa_block_col(uint lane) { return ((lane >> 1u) & 4u) | ((lane & 1u) << 1u); }
static inline uint mp_sa_block_lane(uint r, uint c) {
    return ((r & 4u) << 2u) | ((c & 4u) << 1u) | ((r & 3u) << 1u) | ((c >> 1u) & 1u);
}

template <typename T>
static inline void mp_sa_put(thread simdgroup_matrix<T, 8, 8>& m, vec<T, 2> e) {
    m.thread_elements()[0] = e.x;
    m.thread_elements()[1] = e.y;
}
static inline float2 mp_sa_get(thread simdgroup_float8x8& m) {
    return float2(m.thread_elements()[0], m.thread_elements()[1]);
}

static inline simdgroup_float8x8 mp_sa_operand(half2 e) { simdgroup_float8x8 m; mp_sa_put<float>(m, float2(e)); return m; }

template <uint DB, uint KB_MAX>                       // DB = head_dim / 8, KB_MAX = blocks of 8 entities
static inline void mp_sa_fwd_mma(
    device const half*     QKV,
    device const float*    b_qkv,
    device const uint8_t*  ent_mask,
    device half*           Out,
    constant EntityParams& p,
    uint nh_idx,
    uint lane
) {
    const uint H = p.num_heads;
    const uint n = nh_idx / H;
    if (n >= p.N) return;
    const uint   K   = p.max_entities;
    const uint   Dm  = p.embed_dim;
    const uint   br  = mp_sa_block_row(lane);
    const uint   bc  = mp_sa_block_col(lane);
    const uint   ch  = (nh_idx - n * H) * (DB * 8u) + bc;
    const size_t ek0 = (size_t)n * K;

    uint mask_bits = (lane < K && ent_mask[ek0 + lane] != 0u) ? (1u << lane) : 0u;
    mask_bits = simd_or(mask_bits);

    device half* out = Out + ek0 * Dm + ch;
    if (mask_bits == 0u) {
        for (uint i = br; i < K; i += 8u)
            for (uint db = 0u; db < DB; ++db) *(device half2*)(out + i * Dm + db * 8u) = half2(0.0h);
        return;
    }

    // Every load of the kernel, before the first store. A masked row is never read: it enters the products as zero.
    device const half* src = QKV + ek0 * (3u * Dm) + ch;
    const ushort from0 = ushort(mp_sa_block_lane(bc, br));            // transpose: element (br, bc) of K^T
    const ushort from1 = ushort(mp_sa_block_lane(bc + 1u, br));
    const bool   odd   = (br & 1u) != 0u;
    float2 bq[DB], bv[DB];
    half2  q_own[KB_MAX][DB], kt_own[KB_MAX][DB], v_own[KB_MAX][DB];
    #pragma clang loop unroll(full)
    for (uint db = 0u; db < DB; ++db) {
        bq[db] = *(device const float2*)(b_qkv + ch + db * 8u);
        bv[db] = *(device const float2*)(b_qkv + 2u * Dm + ch + db * 8u);
    }
    #pragma clang loop unroll(full)
    for (uint kb = 0u; kb < KB_MAX; ++kb) {
        if (((mask_bits >> (kb * 8u)) & 0xFFu) == 0u) continue;       // uniform; also covers kb * 8 >= K
        const uint j     = kb * 8u + br;
        const bool is_on = ((mask_bits >> j) & 1u) != 0u;
        device const half* r = src + j * (3u * Dm);
        #pragma clang loop unroll(full)
        for (uint db = 0u; db < DB; ++db) {
            half2 q = half2(0.0h), k = half2(0.0h), v = half2(0.0h);
            if (is_on) {
                q = *(device const half2*)(r + db * 8u);
                k = *(device const half2*)(r + Dm + db * 8u);
                v = *(device const half2*)(r + 2u * Dm + db * 8u);
            }
            const half2 k0 = as_type<half2>(simd_shuffle(as_type<uint>(k), from0));
            const half2 k1 = as_type<half2>(simd_shuffle(as_type<uint>(k), from1));
            q_own[kb][db]  = q;
            kt_own[kb][db] = odd ? half2(k0.y, k1.y) : half2(k0.x, k1.x);
            v_own[kb][db]  = v;
        }
    }

    const float scale = p.inv_sqrt_dh * MP_SA_LOG2E;

    #pragma clang loop unroll(full)
    for (uint ib = 0u; ib < KB_MAX; ++ib) {
        if (ib * 8u >= K) break;
        const uint i     = ib * 8u + br;
        const bool is_on = ((mask_bits >> i) & 1u) != 0u;
        float2 o[DB];
        #pragma clang loop unroll(full)
        for (uint db = 0u; db < DB; ++db) o[db] = float2(0.0f);

        if (((mask_bits >> (ib * 8u)) & 0xFFu) != 0u) {
            simdgroup_float8x8 q[DB];
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db) mp_sa_put<float>(q[db], float2(q_own[ib][db]) + bq[db]);

            float2 s[KB_MAX];
            float  row_max = MP_SA_NO_KEY;
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < KB_MAX; ++jb) {
                const uint keys = (mask_bits >> (jb * 8u)) & 0xFFu;
                if (keys == 0u) continue;
                simdgroup_float8x8 acc;
                simdgroup_multiply(acc, q[0], mp_sa_operand(kt_own[jb][0]));
                #pragma clang loop unroll(full)
                for (uint db = 1u; db < DB; ++db)
                    simdgroup_multiply_accumulate(acc, q[db], mp_sa_operand(kt_own[jb][db]), acc);
                const bool2 has_key = bool2(((keys >> bc) & 1u) != 0u, ((keys >> (bc + 1u)) & 1u) != 0u);
                s[jb]   = select(float2(MP_SA_NO_KEY), mp_sa_get(acc) * scale, has_key);
                row_max = max(row_max, max(s[jb].x, s[jb].y));
            }
            row_max = max(row_max, simd_shuffle_xor(row_max, 1u));    // the 4 lanes of a block row
            row_max = max(row_max, simd_shuffle_xor(row_max, 8u));

            float row_sum = 0.0f;
            simdgroup_float8x8 acc_o[DB];
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db) acc_o[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < KB_MAX; ++jb) {
                const uint keys = (mask_bits >> (jb * 8u)) & 0xFFu;
                if (keys == 0u) continue;
                const bool2  has_key = bool2(((keys >> bc) & 1u) != 0u, ((keys >> (bc + 1u)) & 1u) != 0u);
                const float2 w = select(float2(0.0f), exp2(s[jb] - row_max), has_key);
                row_sum += w.x + w.y;
                simdgroup_float8x8 pm;
                mp_sa_put<float>(pm, w);
                #pragma clang loop unroll(full)
                for (uint db = 0u; db < DB; ++db)
                    simdgroup_multiply_accumulate(acc_o[db], pm, mp_sa_operand(v_own[jb][db]), acc_o[db]);
            }
            row_sum += simd_shuffle_xor(row_sum, 1u);
            row_sum += simd_shuffle_xor(row_sum, 8u);

            const float inv = 1.0f / row_sum;                         // >= 1: the largest weight is exp2(0)
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db) o[db] = mp_sa_get(acc_o[db]) * inv + bv[db];
        }
        if (i < K) {
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db)
                *(device half2*)(out + i * Dm + db * 8u) = is_on ? half2(o[db]) : half2(0.0h);
        }
    }
}

kernel void entity_self_attn_fwd_f16_mma(
    device const half*     QKV_raw  [[buffer(0)]],
    device const float*    b_qkv    [[buffer(1)]],
    device const uint8_t*  ent_mask [[buffer(2)]],
    device half*           sa_ctx   [[buffer(3)]],
    constant EntityParams& p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint nh_idx = tgid * sgs + sgid;
    if (p.max_entities <= 16u) {
        switch (p.head_dim) {
            case 8u:  mp_sa_fwd_mma<1u, 2u>(QKV_raw, b_qkv, ent_mask, sa_ctx, p, nh_idx, lane); break;
            case 16u: mp_sa_fwd_mma<2u, 2u>(QKV_raw, b_qkv, ent_mask, sa_ctx, p, nh_idx, lane); break;
            case 32u: mp_sa_fwd_mma<4u, 2u>(QKV_raw, b_qkv, ent_mask, sa_ctx, p, nh_idx, lane); break;
            default:  break;
        }
        return;
    }
    switch (p.head_dim) {
        case 8u:  mp_sa_fwd_mma<1u, 4u>(QKV_raw, b_qkv, ent_mask, sa_ctx, p, nh_idx, lane); break;
        case 16u: mp_sa_fwd_mma<2u, 4u>(QKV_raw, b_qkv, ent_mask, sa_ctx, p, nh_idx, lane); break;
        case 32u: mp_sa_fwd_mma<4u, 4u>(QKV_raw, b_qkv, ent_mask, sa_ctx, p, nh_idx, lane); break;
        default:  break;
    }
}

// Entity self-attention backward as 8x8 matrix products, for head_dim 8, 16 and 32. Per row n and head h, with P the
// softmax weights and C the gradient of the output:
//
//   A  = C V^T                       T  = scale * P * (A - row sum of P*A)
//   dQ = T K                         dK = T^T (Q + bq)                       dV = P^T C
//
// The key and value biases are not needed: they add a constant to a row of S or A, and each row of T sums to zero.
// Every input is loaded once. No threadgroup memory and no barrier. Same buffers as entity_self_attn_bwd_f16.
static inline half2 mp_sa_turn(half2 e, ushort from0, ushort from1, bool odd) {
    const half2 a = as_type<half2>(simd_shuffle(as_type<uint>(e), from0));
    const half2 b = as_type<half2>(simd_shuffle(as_type<uint>(e), from1));
    return odd ? half2(a.y, b.y) : half2(a.x, b.x);
}
static inline float2 mp_sa_turn(float2 e, ushort from0, ushort from1, bool odd) {
    const float2 a = simd_shuffle(e, from0), b = simd_shuffle(e, from1);
    return odd ? float2(a.y, b.y) : float2(a.x, b.x);
}
static inline simdgroup_float8x8 mp_sa_matrix(float2 e) { simdgroup_float8x8 m; mp_sa_put<float>(m, e); return m; }

template <uint DB, uint KB_MAX>
static inline void mp_sa_bwd_mma(
    device const half*     dOut,
    device const half*     QKV,
    device const float*    b_qkv,
    device const uint8_t*  ent_mask,
    device half*           dQKV,
    constant EntityParams& p,
    uint nh_idx,
    uint lane
) {
    const uint H = p.num_heads;
    const uint n = nh_idx / H;
    if (n >= p.N) return;
    const uint   K   = p.max_entities;
    const uint   Dm  = p.embed_dim;
    const uint   br  = mp_sa_block_row(lane);
    const uint   bc  = mp_sa_block_col(lane);
    const uint   ch  = (nh_idx - n * H) * (DB * 8u) + bc;
    const size_t ek0 = (size_t)n * K;

    uint mask_bits = (lane < K && ent_mask[ek0 + lane] != 0u) ? (1u << lane) : 0u;
    mask_bits = simd_or(mask_bits);
    device half* out = dQKV + ek0 * (3u * Dm) + ch;
    if (mask_bits == 0u) {
        for (uint i = br; i < K; i += 8u)
            for (uint db = 0u; db < DB; ++db) {
                *(device half2*)(out + i * (3u * Dm) + db * 8u)           = half2(0.0h);
                *(device half2*)(out + i * (3u * Dm) + Dm + db * 8u)      = half2(0.0h);
                *(device half2*)(out + i * (3u * Dm) + 2u * Dm + db * 8u) = half2(0.0h);
            }
        return;
    }

    device const half* src = QKV + ek0 * (3u * Dm) + ch;
    device const half* dc  = dOut + ek0 * Dm + ch;
    const ushort from0 = ushort(mp_sa_block_lane(bc, br));
    const ushort from1 = ushort(mp_sa_block_lane(bc + 1u, br));
    const bool   odd   = (br & 1u) != 0u;
    float2 bq[DB];
    half2  q_own[KB_MAX][DB], k_own[KB_MAX][DB], kt_own[KB_MAX][DB], vt_own[KB_MAX][DB], c_own[KB_MAX][DB];
    simdgroup_float8x8 dk[KB_MAX][DB], dv[KB_MAX][DB];
    #pragma clang loop unroll(full)
    for (uint db = 0u; db < DB; ++db) bq[db] = *(device const float2*)(b_qkv + ch + db * 8u);
    #pragma clang loop unroll(full)
    for (uint kb = 0u; kb < KB_MAX; ++kb) {
        if (((mask_bits >> (kb * 8u)) & 0xFFu) == 0u) continue;
        const uint j     = kb * 8u + br;
        const bool is_on = ((mask_bits >> j) & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint db = 0u; db < DB; ++db) {
            half2 q = half2(0.0h), k = half2(0.0h), v = half2(0.0h), c = half2(0.0h);
            if (is_on) {
                device const half* r = src + j * (3u * Dm) + db * 8u;
                q = *(device const half2*)r;
                k = *(device const half2*)(r + Dm);
                v = *(device const half2*)(r + 2u * Dm);
                c = *(device const half2*)(dc + j * Dm + db * 8u);
            }
            q_own[kb][db]  = q;
            k_own[kb][db]  = k;
            c_own[kb][db]  = c;
            kt_own[kb][db] = mp_sa_turn(k, from0, from1, odd);
            vt_own[kb][db] = mp_sa_turn(v, from0, from1, odd);
            dk[kb][db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dv[kb][db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const float scale = p.inv_sqrt_dh * MP_SA_LOG2E;
    #pragma clang loop unroll(full)
    for (uint ib = 0u; ib < KB_MAX; ++ib) {
        if (ib * 8u >= K) break;
        const uint i     = ib * 8u + br;
        const bool is_on = ((mask_bits >> i) & 1u) != 0u;
        float2 dq[DB];
        #pragma clang loop unroll(full)
        for (uint db = 0u; db < DB; ++db) dq[db] = float2(0.0f);

        if (((mask_bits >> (ib * 8u)) & 0xFFu) != 0u) {
            simdgroup_float8x8 q[DB], c[DB];
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db) {
                mp_sa_put<float>(q[db], float2(q_own[ib][db]) + bq[db]);
                c[db] = mp_sa_operand(c_own[ib][db]);
            }
            float2 w[KB_MAX], a[KB_MAX];
            float  row_max = MP_SA_NO_KEY;
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < KB_MAX; ++jb) {
                const uint keys = (mask_bits >> (jb * 8u)) & 0xFFu;
                if (keys == 0u) continue;
                simdgroup_float8x8 s, da;
                simdgroup_multiply(s, q[0], mp_sa_operand(kt_own[jb][0]));
                simdgroup_multiply(da, c[0], mp_sa_operand(vt_own[jb][0]));
                #pragma clang loop unroll(full)
                for (uint db = 1u; db < DB; ++db) {
                    simdgroup_multiply_accumulate(s, q[db], mp_sa_operand(kt_own[jb][db]), s);
                    simdgroup_multiply_accumulate(da, c[db], mp_sa_operand(vt_own[jb][db]), da);
                }
                const bool2 has_key = bool2(((keys >> bc) & 1u) != 0u, ((keys >> (bc + 1u)) & 1u) != 0u);
                w[jb]   = select(float2(MP_SA_NO_KEY), mp_sa_get(s) * scale, has_key);
                a[jb]   = mp_sa_get(da);
                row_max = max(row_max, max(w[jb].x, w[jb].y));
            }
            row_max = max(row_max, simd_shuffle_xor(row_max, 1u));
            row_max = max(row_max, simd_shuffle_xor(row_max, 8u));

            float2 sums = float2(0.0f);                               // of the weights, and of weight * a
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < KB_MAX; ++jb) {
                const uint keys = (mask_bits >> (jb * 8u)) & 0xFFu;
                if (keys == 0u) continue;
                const bool2 has_key = bool2(((keys >> bc) & 1u) != 0u, ((keys >> (bc + 1u)) & 1u) != 0u);
                w[jb] = select(float2(0.0f), exp2(w[jb] - row_max), has_key);
                sums += float2(w[jb].x + w[jb].y, dot(w[jb], a[jb]));
            }
            sums += simd_shuffle_xor(sums, 1u);
            sums += simd_shuffle_xor(sums, 8u);
            const float inv  = 1.0f / sums.x;
            const float mean = sums.y * inv;

            simdgroup_float8x8 acc_q[DB];
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db) acc_q[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint jb = 0u; jb < KB_MAX; ++jb) {
                if (((mask_bits >> (jb * 8u)) & 0xFFu) == 0u) continue;
                const float2 pij = w[jb] * inv;
                const float2 t   = pij * (a[jb] - mean) * p.inv_sqrt_dh;
                const simdgroup_float8x8 tm = mp_sa_matrix(t);
                const simdgroup_float8x8 tt = mp_sa_matrix(mp_sa_turn(t, from0, from1, odd));
                const simdgroup_float8x8 pt = mp_sa_matrix(mp_sa_turn(pij, from0, from1, odd));
                #pragma clang loop unroll(full)
                for (uint db = 0u; db < DB; ++db) {
                    simdgroup_multiply_accumulate(acc_q[db], tm, mp_sa_operand(k_own[jb][db]), acc_q[db]);
                    simdgroup_multiply_accumulate(dk[jb][db], tt, q[db], dk[jb][db]);
                    simdgroup_multiply_accumulate(dv[jb][db], pt, c[db], dv[jb][db]);
                }
            }
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db) dq[db] = mp_sa_get(acc_q[db]);
        }
        if (i < K) {
            #pragma clang loop unroll(full)
            for (uint db = 0u; db < DB; ++db)
                *(device half2*)(out + i * (3u * Dm) + db * 8u) = is_on ? half2(dq[db]) : half2(0.0h);
        }
    }
    #pragma clang loop unroll(full)
    for (uint kb = 0u; kb < KB_MAX; ++kb) {
        const uint j = kb * 8u + br;
        if (j >= K) continue;
        const bool is_on = ((mask_bits >> j) & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint db = 0u; db < DB; ++db) {
            device half* r = out + j * (3u * Dm) + db * 8u;
            *(device half2*)(r + Dm)      = is_on ? half2(mp_sa_get(dk[kb][db])) : half2(0.0h);
            *(device half2*)(r + 2u * Dm) = is_on ? half2(mp_sa_get(dv[kb][db])) : half2(0.0h);
        }
    }
}

kernel void entity_self_attn_bwd_f16_mma(
    device const half*     d_sa_ctx [[buffer(0)]],
    device const half*     QKV_raw  [[buffer(1)]],
    device const float*    b_qkv    [[buffer(2)]],
    device const uint8_t*  ent_mask [[buffer(3)]],
    device half*           d_QKV    [[buffer(4)]],
    constant EntityParams& p        [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint nh_idx = tgid * sgs + sgid;
    const uint blocks = p.max_entities <= 8u ? 1u : p.max_entities <= 16u ? 2u : 4u;
    switch (p.head_dim * 8u + blocks) {
#define MP_SA_CASE(DB, KB) \
        case DB * 64u + KB: mp_sa_bwd_mma<DB, KB>(d_sa_ctx, QKV_raw, b_qkv, ent_mask, d_QKV, p, nh_idx, lane); break;
        MP_SA_CASE(1u, 1u) MP_SA_CASE(1u, 2u) MP_SA_CASE(1u, 4u)
        MP_SA_CASE(2u, 1u) MP_SA_CASE(2u, 2u) MP_SA_CASE(2u, 4u)
        MP_SA_CASE(4u, 1u) MP_SA_CASE(4u, 2u) MP_SA_CASE(4u, 4u)
#undef MP_SA_CASE
        default: break;
    }
}

kernel void entity_sa_res_add(
    device const float*   e0       [[buffer(0)]], // [N * K, D_m]
    device const float*   sa_raw   [[buffer(1)]], // [N * K, D_m]
    device const float*   b_out    [[buffer(2)]], // [D_m]
    device const uint8_t* ent_mask [[buffer(3)]], // [N * K]
    device float*         e1       [[buffer(4)]], // [N * K, D_m]
    constant EntityParams& p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint Dm4 = p.embed_dim >> 2u;
    uint total = p.N * p.max_entities * Dm4;
    if (tid >= total) return;
    uint ek   = tid / Dm4;
    uint col4 = tid - ek * Dm4;
    device float4* E1 = (device float4*)e1;
    if (ent_mask[ek] == 0u) {
        E1[tid] = float4(0.0f);
    } else {
        E1[tid] = ((device const float4*)e0)[tid] + ((device const float4*)sa_raw)[tid] + ((device const float4*)b_out)[col4];
    }
}

kernel void entity_sa_res_add_f16(
    device const half*    e0       [[buffer(0)]],
    device const half*    sa_raw   [[buffer(1)]],
    device const float*   b_out    [[buffer(2)]],
    device const uint8_t* ent_mask [[buffer(3)]],
    device half*          e1       [[buffer(4)]],
    constant EntityParams& p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint Dm4 = p.embed_dim >> 2u;
    uint total = p.N * p.max_entities * Dm4;
    if (tid >= total) return;
    uint ek   = tid / Dm4;
    uint col4 = tid - ek * Dm4;
    device half4* E1 = (device half4*)e1;
    if (ent_mask[ek] == 0u) {
        E1[tid] = half4(0.0h);
    } else {
        float4 v = float4(((device const half4*)e0)[tid]) + float4(((device const half4*)sa_raw)[tid]) + ((device const float4*)b_out)[col4];
        E1[tid] = half4(v);
    }
}

kernel void entity_self_attn_bwd(
    device const float*   d_sa_ctx [[buffer(0)]], // [N * K, D_m]
    device const float*   QKV_raw  [[buffer(1)]], // [N * K, 3 * D_m]
    device const float*   b_qkv    [[buffer(2)]], // [3 * D_m]
    device const uint8_t* ent_mask [[buffer(3)]], // [N * K]
    device float*         d_QKV    [[buffer(4)]], // [N * K, 3 * D_m]
    constant EntityParams& p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint nh_idx = tgid * sgs + sgid;
    uint H   = p.num_heads;
    uint n   = nh_idx / H;
    if (n >= p.N) return;
    uint h   = nh_idx - n * H;
    uint Dm4 = p.embed_dim >> 2u;
    uint dh4 = p.head_dim >> 2u;
    uint qkv4 = Dm4 * 3u;
    uint K   = p.max_entities;

    uint rows_per_step = 32u / dh4;
    uint sub_row       = lane / dh4;
    uint col4_in_h     = lane & (dh4 - 1u);
    uint col4          = h * dh4 + col4_in_h;

    // 8 KB SRAM shared across sgs simdgroups (4 sgs when K<=16, 1 sg when 17<=K<=32); ZERO thread arrays!
    threadgroup float sBuf[2048];
    uint kk = K * K;
    threadgroup float* sP  = sBuf + sgid * (2u * kk);
    threadgroup float* sDS = sP + kk;

    device const float4* dOut4 = (device const float4*)d_sa_ctx;
    device const float4* QKV4  = (device const float4*)QKV_raw;
    device const float4* b4    = (device const float4*)b_qkv;
    device float4*       dQKV4 = (device float4*)d_QKV;

    float4 bq = b4[col4];
    float4 bk = b4[Dm4 + col4];
    float4 bv = b4[2u * Dm4 + col4];
    size_t ek0 = (size_t)n * K;

    for (uint i = sub_row; i < K; i += rows_per_step) {
        size_t eki = ek0 + i;
        if (ent_mask[eki] == 0u) {
            if (col4_in_h == 0u) {
                for (uint j = 0u; j < K; ++j) {
                    sP[i * K + j]  = 0.0f;
                    sDS[i * K + j] = 0.0f;
                }
            }
            dQKV4[eki * qkv4 + col4] = float4(0.0f);
            continue;
        }
        float4 qi  = QKV4[eki * qkv4 + col4] + bq;
        float4 dci = dOut4[eki * Dm4 + col4];
        float max_s = -1e30f;
        for (uint j = 0u; j < K; ++j) {
            if (ent_mask[ek0 + j] != 0u) {
                float4 kj = QKV4[(ek0 + j) * qkv4 + Dm4 + col4] + bk;
                float s = mp_sub_simd_sum(dot(qi, kj), dh4) * p.inv_sqrt_dh;
                if (col4_in_h == 0u) sP[i * K + j] = s;
                if (s > max_s) max_s = s;
            } else if (col4_in_h == 0u) {
                sP[i * K + j] = -1e30f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sum_e = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            if (ent_mask[ek0 + j] != 0u) {
                float w = exp(sP[i * K + j] - max_s);
                if (col4_in_h == 0u) sP[i * K + j] = w;
                sum_e += w;
            } else if (col4_in_h == 0u) {
                sP[i * K + j] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        float s_dot = 0.0f;
        for (uint j = 0u; j < K; ++j) {
            if (ent_mask[ek0 + j] != 0u) {
                float pij = sP[i * K + j] * inv_s;
                if (col4_in_h == 0u) sP[i * K + j] = pij;
                float4 vj = QKV4[(ek0 + j) * qkv4 + 2u * Dm4 + col4] + bv;
                float da = mp_sub_simd_sum(dot(dci, vj), dh4);
                if (col4_in_h == 0u) sDS[i * K + j] = da;
                s_dot += pij * da;
            } else if (col4_in_h == 0u) {
                sDS[i * K + j] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 dq4 = float4(0.0f);
        for (uint j = 0u; j < K; ++j) {
            if (ent_mask[ek0 + j] != 0u) {
                float ds = sP[i * K + j] * (sDS[i * K + j] - s_dot) * p.inv_sqrt_dh;
                if (col4_in_h == 0u) sDS[i * K + j] = ds;
                float4 kj = QKV4[(ek0 + j) * qkv4 + Dm4 + col4] + bk;
                dq4 += ds * kj;
            } else if (col4_in_h == 0u) {
                sDS[i * K + j] = 0.0f;
            }
        }
        dQKV4[eki * qkv4 + col4] = dq4;
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = sub_row; j < K; j += rows_per_step) {
        size_t ekj = ek0 + j;
        if (ent_mask[ekj] == 0u) {
            dQKV4[ekj * qkv4 + Dm4 + col4]      = float4(0.0f);
            dQKV4[ekj * qkv4 + 2u * Dm4 + col4] = float4(0.0f);
            continue;
        }
        float4 dk4 = float4(0.0f);
        float4 dv4 = float4(0.0f);
        for (uint i = 0u; i < K; ++i) {
            if (ent_mask[ek0 + i] != 0u) {
                float pij = sP[i * K + j];
                float ds  = sDS[i * K + j];
                float4 qi  = QKV4[(ek0 + i) * qkv4 + col4] + bq;
                float4 dci = dOut4[(ek0 + i) * Dm4 + col4];
                dk4 += ds  * qi;
                dv4 += pij * dci;
            }
        }
        dQKV4[ekj * qkv4 + Dm4 + col4]      = dk4;
        dQKV4[ekj * qkv4 + 2u * Dm4 + col4] = dv4;
    }
}

kernel void entity_self_attn_bwd_f16(
    device const half*    d_sa_ctx [[buffer(0)]],
    device const half*    QKV_raw  [[buffer(1)]],
    device const float*   b_qkv    [[buffer(2)]],
    device const uint8_t* ent_mask [[buffer(3)]],
    device half*          d_QKV    [[buffer(4)]],
    constant EntityParams& p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint sgs  [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint nh_idx = tgid * sgs + sgid;
    uint H   = p.num_heads;
    uint n   = nh_idx / H;
    if (n >= p.N) return;
    uint h   = nh_idx - n * H;
    uint Dm4 = p.embed_dim >> 2u;
    uint dh4 = p.head_dim >> 2u;
    uint qkv4 = Dm4 * 3u;
    uint K   = p.max_entities;

    uint rows_per_step = 32u / dh4;
    uint sub_row       = lane / dh4;
    uint col4_in_h     = lane & (dh4 - 1u);
    uint col4          = h * dh4 + col4_in_h;

    threadgroup float sBuf[2048];
    uint kk = K * K;
    threadgroup float* sP  = sBuf + sgid * (2u * kk);
    threadgroup float* sDS = sP + kk;

    device const half4*  dOut4 = (device const half4*)d_sa_ctx;
    device const half4*  QKV4  = (device const half4*)QKV_raw;
    device const float4* b4    = (device const float4*)b_qkv;
    device half4*        dQKV4 = (device half4*)d_QKV;

    float4 bq = b4[col4];
    float4 bk = b4[Dm4 + col4];
    float4 bv = b4[2u * Dm4 + col4];
    size_t ek0 = (size_t)n * K;

    uint mask_bits = (lane < K && ent_mask[ek0 + lane] != 0u) ? (1u << lane) : 0u;
    mask_bits = simd_or(mask_bits);
    if (mask_bits == 0u) {
        for (uint i = sub_row; i < K; i += rows_per_step) {
            const size_t eki = ek0 + i;
            dQKV4[eki * qkv4 + col4]            = half4(0.0h);
            dQKV4[eki * qkv4 + Dm4 + col4]      = half4(0.0h);
            dQKV4[eki * qkv4 + 2u * Dm4 + col4] = half4(0.0h);
        }
        return;
    }

    for (uint i = sub_row; i < K; i += rows_per_step) {
        size_t eki = ek0 + i;
        if (((mask_bits >> i) & 1u) == 0u) {
            dQKV4[eki * qkv4 + col4] = half4(0.0h);
            continue;
        }
        float4 qi  = float4(QKV4[eki * qkv4 + col4]) + bq;
        float4 dci = float4(dOut4[eki * Dm4 + col4]);
        float max_s = -1e30f;
        uint m = mask_bits;
        while (m != 0u) {
            const uint j = ctz(m);
            m &= (m - 1u);
            float4 kj = float4(QKV4[(ek0 + j) * qkv4 + Dm4 + col4]) + bk;
            float s = mp_sub_simd_sum(dot(qi, kj), dh4) * p.inv_sqrt_dh;
            if (col4_in_h == 0u) sP[i * K + j] = s;
            if (s > max_s) max_s = s;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float sum_e = 0.0f;
        m = mask_bits;
        while (m != 0u) {
            const uint j = ctz(m);
            m &= (m - 1u);
            float w = exp(sP[i * K + j] - max_s);
            if (col4_in_h == 0u) sP[i * K + j] = w;
            sum_e += w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float inv_s = 1.0f / max(sum_e, 1e-20f);
        float s_dot = 0.0f;
        m = mask_bits;
        while (m != 0u) {
            const uint j = ctz(m);
            m &= (m - 1u);
            float pij = sP[i * K + j] * inv_s;
            if (col4_in_h == 0u) sP[i * K + j] = pij;
            float4 vj = float4(QKV4[(ek0 + j) * qkv4 + 2u * Dm4 + col4]) + bv;
            float da = mp_sub_simd_sum(dot(dci, vj), dh4);
            if (col4_in_h == 0u) sDS[i * K + j] = da;
            s_dot += pij * da;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 dq4 = float4(0.0f);
        m = mask_bits;
        while (m != 0u) {
            const uint j = ctz(m);
            m &= (m - 1u);
            float ds = sP[i * K + j] * (sDS[i * K + j] - s_dot) * p.inv_sqrt_dh;
            if (col4_in_h == 0u) sDS[i * K + j] = ds;
            float4 kj = float4(QKV4[(ek0 + j) * qkv4 + Dm4 + col4]) + bk;
            dq4 += ds * kj;
        }
        dQKV4[eki * qkv4 + col4] = half4(dq4);
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = sub_row; j < K; j += rows_per_step) {
        size_t ekj = ek0 + j;
        if (((mask_bits >> j) & 1u) == 0u) {
            dQKV4[ekj * qkv4 + Dm4 + col4]      = half4(0.0h);
            dQKV4[ekj * qkv4 + 2u * Dm4 + col4] = half4(0.0h);
            continue;
        }
        float4 dk4 = float4(0.0f);
        float4 dv4 = float4(0.0f);
        uint m = mask_bits;
        while (m != 0u) {
            const uint i = ctz(m);
            m &= (m - 1u);
            float pij  = sP[i * K + j];
            float ds   = sDS[i * K + j];
            float4 qi  = float4(QKV4[(ek0 + i) * qkv4 + col4]) + bq;
            float4 dci = float4(dOut4[(ek0 + i) * Dm4 + col4]);
            dk4 += ds  * qi;
            dv4 += pij * dci;
        }
        dQKV4[ekj * qkv4 + Dm4 + col4]      = half4(dk4);
        dQKV4[ekj * qkv4 + 2u * Dm4 + col4] = half4(dv4);
    }
}

// ============================================================================
// SRAM-Pinned "Zero-DRAM Mega-Kernel" MLP Rollout (H=64 & H=128)
// Runs optional inline obs_rms + Encoder + Lx(Linear+Bias+SiLU) + Actor/Critic
// + PCG32 Sample (or Critic Bootstrap) strictly inside 13 KB threadgroup SRAM
// (2 TGs/core on Apple M4) with ZERO intermediate activation DRAM writes/reads!
// ============================================================================
static inline half4 load_obs4_maybe_rms(
    device const half*  obs,
    device const float* rms_mean,
    device const float* rms_inv_std,
    uint gr, uint gc, uint B, uint obs_dim, uint obs_dim_pad, uint use_obs_rms
) {
    if (gr >= B || gc >= obs_dim_pad) return half4(0.0h);
    half4 raw = *(device const half4*)(obs + (size_t)gr * obs_dim_pad + gc);
    if (use_obs_rms == 0u) return raw;
    float4 v = float4(raw);
    float4 out = float4(0.0f);
    if (gc + 0u < obs_dim) out.x = clamp((v.x - rms_mean[gc + 0u]) * rms_inv_std[gc + 0u], -10.0f, 10.0f);
    if (gc + 1u < obs_dim) out.y = clamp((v.y - rms_mean[gc + 1u]) * rms_inv_std[gc + 1u], -10.0f, 10.0f);
    if (gc + 2u < obs_dim) out.z = clamp((v.z - rms_mean[gc + 2u]) * rms_inv_std[gc + 2u], -10.0f, 10.0f);
    if (gc + 3u < obs_dim) out.w = clamp((v.w - rms_mean[gc + 3u]) * rms_inv_std[gc + 3u], -10.0f, 10.0f);
    return half4(out);
}

constant uint ROLL_K_OBS_FC      [[function_constant(ROLL_FC_K_OBS)]];
constant uint ROLL_L_FC          [[function_constant(ROLL_FC_L)]];
constant uint ROLL_O_FC          [[function_constant(ROLL_FC_O)]];
constant uint ROLL_FLAGS_FC      [[function_constant(ROLL_FC_FLAGS)]];
constant uint ROLL_LOOP_DEPTH_FC [[function_constant(ROLL_FC_LOOP_DEPTH)]];
constant bool ROLL_SPECIALIZED   = is_function_constant_defined(ROLL_K_OBS_FC);
constant bool ROLL_HAS_LOOP_FC   = is_function_constant_defined(ROLL_LOOP_DEPTH_FC);

static inline void sgm_mlp_rollout_h64_core(
    device const half*           obs,
    device const half*           weights_f16,
    device const float*          weights_f32,
    device const float*          rms_mean,
    device const float*          rms_inv_std,
    device Pcg32*                rngs,
    device void*                 actions,
    device float*                logprobs,
    device float*                values,
    device const uint8_t*        action_masks,
    constant FusedRolloutParams& fp,
    constant SampleParams&       sp,
    uint                         tgid,
    uint                         sgid,
    uint                         lid,
    uint                         lane,
    threadgroup float4*          sBuf4,
    const uint                   roll_mode = 0u
) {
    uint B  = fp.B;
    uint m0 = tgid * 64u;
    if (m0 >= B) return;

    const uint K = ROLL_SPECIALIZED ? ROLL_K_OBS_FC : fp.obs_dim_pad;
    const uint L = ROLL_SPECIALIZED ? ROLL_L_FC     : fp.num_layers;
    const uint O = ROLL_SPECIALIZED ? ROLL_O_FC     : sp.actor_out_dim;
    const uint R_loop = ROLL_HAS_LOOP_FC ? ROLL_LOOP_DEPTH_FC : max(1u, fp.loop_depth);
    const uint rflags = ROLL_SPECIALIZED ? ROLL_FLAGS_FC
        : ((fp.use_obs_rms    != 0u ? ROLL_SPEC_OBS_RMS     : 0u) |
           (fp.boot_only      != 0u ? ROLL_SPEC_BOOT_ONLY   : 0u) |
           (sp.use_action_mask != 0u ? ROLL_SPEC_ACTION_MASK : 0u) |
           (sp.use_symlog     != 0u ? ROLL_SPEC_SYMLOG      : 0u) |
           (sp.skip_value     != 0u ? ROLL_SPEC_SKIP_VAL    : 0u) |
           ((sp.action_type == ACT_DISCRETE && sp.action_branches == 1u && sp.actor_out_dim <= 8u && sp.deterministic == 0u)
                ? ROLL_SPEC_DISC_1BR_8 : 0u) |
           (fp.w_enc_t_off    != 0u ? ROLL_SPEC_W_TRANS     : 0u));
    const bool use_rms   = (rflags & ROLL_SPEC_OBS_RMS)     != 0u;
    const bool boot_only = (rflags & ROLL_SPEC_BOOT_ONLY)   != 0u;
    const bool use_mask  = (rflags & ROLL_SPEC_ACTION_MASK) != 0u;
    const bool use_sl    = (rflags & ROLL_SPEC_SYMLOG)      != 0u;
    const bool skip_val  = (rflags & ROLL_SPEC_SKIP_VAL)    != 0u;
    const bool disc_fast = (rflags & ROLL_SPEC_DISC_1BR_8)  != 0u;

    uint sg_m = sgid >> 1; // 0..3 -> 16 envs each
    uint sg_n = sgid & 1u; // 0..1 -> 32 cols each
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    // SRAM layouts by roll_mode:
    //   mode 0 (13,312 B -> 2 TGs/core): sX[64, 68] half (8,704 B) + sW[64, 36] half (4,608 B)
    //   mode 1 ( 8,704 B -> 2-3 TGs/core): sX[64, 68] half ONLY (L=1, non-transposed L1 W_enc^T & W_blk^T)
    //   mode 2 (17,408 B -> 1 TG/core): sX[64, 68] half (8,704 B) + sWblk_T[64, 68] half (8,704 B SRAM-pinned)
    threadgroup half* sX = (threadgroup half*)sBuf4;
    threadgroup half* sW = (threadgroup half*)(sBuf4 + 544);

    // 1. Encoder: sX[64, 64] = SiLU(obs[m0..m0+63, :] @ W_enc^T + b_enc)
    {
        simdgroup_float8x8 acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const bool direct_obs = !use_rms && (m0 + 64u <= B) && ((K & 7u) == 0u);
        if (roll_mode != 0u) {
            device const half* W_enc_T = weights_f16 + fp.w_enc_t_off;
            if (direct_obs) {
                #pragma unroll
                for (uint kk = 0u; kk < K; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], obs + (size_t)(m0 + sg_m * 16u + i * 8u) * K + kk, K);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_enc_T + (size_t)kk * 64u + sg_n * 32u + j * 8u, 64u);
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            } else {
                for (uint k0 = 0u; k0 < K; k0 += 32u) {
                    const uint k_end = min(32u, K - k0);
                    for (uint idx = lid; idx < 512u; idx += 256u) {
                        const uint r  = idx >> 3;
                        const uint c4 = idx & 7u;
                        const uint gc = k0 + c4 * 4u;
                        *(threadgroup half4*)(sX + r * 36u + c4 * 4u) =
                            load_obs4_maybe_rms(obs, rms_mean, rms_inv_std, m0 + r, gc, B, fp.obs_dim, K, use_rms ? 1u : 0u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint kk = 0u; kk < k_end; kk += 8u) {
                        simdgroup_half8x8 af[2], bf[4];
                        #pragma unroll
                        for (uint i = 0u; i < 2u; ++i)
                            simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(bf[j], W_enc_T + (size_t)(k0 + kk) * 64u + sg_n * 32u + j * 8u, 64u);
                        #pragma unroll
                        for (uint i = 0u; i < 2u; ++i)
                            #pragma unroll
                            for (uint j = 0u; j < 4u; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (roll_mode == 2u) {
                // Piggyback W_blk_T -> sWblk_T[64, 68] preload onto the encoder's single epilogue barrier!
                device const half* W_blk_T = weights_f16 + fp.w_blk_t_off;
                #pragma unroll
                for (uint idx = lid; idx < 1024u; idx += 256u) {
                    const uint r  = idx >> 4;
                    const uint c4 = (idx & 15u) * 4u;
                    *(threadgroup half4*)(sW + r * 68u + c4) = *(device const half4*)(W_blk_T + r * 64u + c4);
                }
            }
        } else {
            device const half* W_enc = weights_f16 + fp.w_enc_off;
            for (uint k0 = 0u; k0 < K; k0 += 32u) {
                const uint k_end   = min(32u, K - k0);
                const uint k_vec4  = (k_end + 3u) >> 2;  // compile-time constant when ROLL_SPECIALIZED
                const uint n_loads = 64u * k_vec4;
                if (direct_obs) {
                    for (uint idx = lid; idx < n_loads; idx += 256u) {
                        const uint r  = idx / k_vec4;
                        const uint c4 = idx % k_vec4;
                        *(threadgroup half4*)(sW + r * 36u + c4 * 4u) =
                            *(device const half4*)(W_enc + (size_t)r * K + k0 + c4 * 4u);
                    }
                } else {
                    for (uint idx = lid; idx < 512u; idx += 256u) {
                        const uint r  = idx >> 3;
                        const uint c4 = idx & 7u;
                        const uint gc = k0 + c4 * 4u;
                        *(threadgroup half4*)(sX + r * 36u + c4 * 4u) =
                            load_obs4_maybe_rms(obs, rms_mean, rms_inv_std, m0 + r, gc, B, fp.obs_dim, K, use_rms ? 1u : 0u);
                        *(threadgroup half4*)(sW + r * 36u + c4 * 4u) =
                            (gc < K) ? *(device const half4*)(W_enc + (size_t)r * K + gc) : half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < k_end; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    if (direct_obs) {
                        for (uint i = 0u; i < 2u; ++i)
                            simdgroup_load(af[i], obs + (size_t)(m0 + sg_m * 16u + i * 8u) * K + k0 + kk, K);
                    } else {
                        for (uint i = 0u; i < 2u; ++i)
                            simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
                    }
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], sW + (sg_n * 32u + j * 8u) * 36u + kk, 36u, 0, true);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = sg_n * 32u + j * 8u + fr_c;
            const float2 bv = float2(b_enc[c], b_enc[c + 1u]);
            for (uint i = 0u; i < 2u; ++i) {
                float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_sigmoid2(u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Stacked / Looped-Depth MLP Layers (L = 0..8, R = 1..4)
    if (roll_mode != 0u) {
        device const half* W_blk_T = weights_f16 + fp.w_blk_t_off;
        #pragma unroll
        for (uint r = 0u; r < R_loop; ++r) {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
                if (roll_mode == 2u) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], sW + kk * 68u + sg_n * 32u + j * 8u, 68u);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk_T + (size_t)kk * 64u + sg_n * 32u + j * 8u, 64u);
                }
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const float* b_blk = (r == 0u)
                ? (weights_f32 + fp.b_blk_off[0])
                : (weights_f32 + fp.b_loop_off[0] + (r - 1u) * 64u);
            if (R_loop == 1u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint   c  = sg_n * 32u + j * 8u + fr_c;
                    const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i) {
                        float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                        *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_sigmoid2(u));
                    }
                }
            } else {
                device const float* g_blk = weights_f32 + fp.g_loop_off[0] + r * 64u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint   c  = sg_n * 32u + j * 8u + fr_c;
                    const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                    const float2 gv = float2(g_blk[c], g_blk[c + 1u]);
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i) {
                        uint x_off = (sg_m * 16u + i * 8u + fr_r) * 68u + c;
                        float2 u  = float2(half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()))) + bv;
                        float2 hp = float2(*(threadgroup const half2*)(sX + x_off));
                        *(threadgroup half2*)(sX + x_off) = half2(hp + gv * (u * mp_sigmoid2(u)));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint l = 0u; l < L; ++l) {
            device const half* W_blk = weights_f16 + fp.w_blk_off[l];
            for (uint r = 0u; r < R_loop; ++r) {
                simdgroup_float8x8 acc[2][4];
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint k0 = 0u; k0 < 64u; k0 += 32u) {
                    for (uint idx = lid; idx < 512u; idx += 256u) {
                        uint wr = idx >> 3;
                        uint c4 = idx & 7u;
                        *(threadgroup half4*)(sW + wr * 36u + c4 * 4u) =
                            *(device const half4*)(W_blk + (size_t)wr * 64u + k0 + c4 * 4u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 af[2], bf[4];
                        for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + k0 + kk, 68u);
                        for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sW + (sg_n * 32u + j * 8u) * 36u + kk, 36u, 0, true);
                        for (uint i = 0u; i < 2u; ++i)
                            for (uint j = 0u; j < 4u; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                device const float* b_blk = (r == 0u)
                    ? (weights_f32 + fp.b_blk_off[l])
                    : (weights_f32 + fp.b_loop_off[l] + (r - 1u) * 64u);
                if (R_loop == 1u) {
                    // The k-loop's last barrier means every read of sX is done: write SiLU(acc + bias) in place.
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint   c  = sg_n * 32u + j * 8u + fr_c;
                        const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                        for (uint i = 0u; i < 2u; ++i) {
                            float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                            *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_sigmoid2(u));
                        }
                    }
                } else {
                    device const float* g_blk = weights_f32 + fp.g_loop_off[l] + r * 64u;
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint   c  = sg_n * 32u + j * 8u + fr_c;
                        const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                        const float2 gv = float2(g_blk[c], g_blk[c + 1u]);
                        for (uint i = 0u; i < 2u; ++i) {
                            uint x_off = (sg_m * 16u + i * 8u + fr_r) * 68u + c;
                            float2 u  = float2(half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()))) + bv;
                            float2 hp = float2(*(threadgroup const half2*)(sX + x_off));
                            *(threadgroup half2*)(sX + x_off) = half2(hp + gv * (u * mp_sigmoid2(u)));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // 3. Fused Actor + Critic Heads + PCG32 Sample (or Bootstrap) directly out of SRAM sX!
    uint e   = lid >> 2;
    uint sub = lid & 3u;
    uint b   = m0 + e;
    uint d0  = sub * 16u;

    float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
    if (b < B) {
        threadgroup const half* xe = sX + e * 68u + d0;
        x0 = float4(*(threadgroup const half4*)(xe + 0u));
        x1 = float4(*(threadgroup const half4*)(xe + 4u));
        x2 = float4(*(threadgroup const half4*)(xe + 8u));
        x3 = float4(*(threadgroup const half4*)(xe + 12u));
    }

    device const half* wc = weights_f16 + fp.w_crt_off + d0;
    float acc_v = dot(x0, float4(*(device const half4*)(wc + 0u)))
                + dot(x1, float4(*(device const half4*)(wc + 4u)))
                + dot(x2, float4(*(device const half4*)(wc + 8u)))
                + dot(x3, float4(*(device const half4*)(wc + 12u)));
    acc_v += simd_shuffle_xor(acc_v, 1u);
    acc_v += simd_shuffle_xor(acc_v, 2u);
    float val = acc_v + weights_f32[fp.b_crt_off];
    if (use_sl) val = mp_symexp(val);

    if (boot_only) {
        if (b < B && sub == 0u) values[b] = val;
        return;
    }

    device const half* W_act = weights_f16 + fp.w_act_off;
    device const float* b_act = weights_f32 + fp.b_act_off;
    if (disc_fast) {
        float lg[8];
        #pragma unroll
        for (uint a = 0u; a < O; ++a) {
            device const half* wa = W_act + (size_t)a * 64u + d0;
            float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                        + dot(x1, float4(*(device const half4*)(wa + 4u)))
                        + dot(x2, float4(*(device const half4*)(wa + 8u)))
                        + dot(x3, float4(*(device const half4*)(wa + 12u)));
            acc_a += simd_shuffle_xor(acc_a, 1u);
            acc_a += simd_shuffle_xor(acc_a, 2u);
            lg[a] = acc_a + b_act[a];
        }
        if (b < B && sub == 0u) {
            bool any_legal = false;
            if (use_mask) {
                #pragma unroll
                for (uint a = 0u; a < O; ++a) {
                    if (action_masks[b * O + a] != 0u) any_legal = true;
                }
            }
            const bool apply_m = use_mask && any_legal;
            float max_l  = -1e30f;
            uint  argmax = 0u;
            #pragma unroll
            for (uint a = 0u; a < O; ++a) {
                const bool legal = !apply_m || (action_masks[b * O + a] != 0u);
                if (legal && lg[a] > max_l) {
                    max_l  = lg[a];
                    argmax = a;
                }
            }
            float sum_e = 0.0f;
            float pr[8];
            #pragma unroll
            for (uint a = 0u; a < O; ++a) {
                const bool legal = !apply_m || (action_masks[b * O + a] != 0u);
                const float ev   = legal ? exp(lg[a] - max_l) : 0.0f;
                pr[a]  = ev;
                sum_e += ev;
            }
            const float lse   = max_l + log(sum_e);
            const float inv_s = 1.0f / sum_e;
            Pcg32 rng = rngs[b];
            const float u = pcg32_uniform(&rng);
            float cdf    = 0.0f;
            uint  chosen = argmax;
            bool  picked = false;
            #pragma unroll
            for (uint a = 0u; a < O; ++a) {
                if (!picked && pr[a] > 0.0f) {
                    cdf += pr[a] * inv_s;
                    if (u < cdf) {
                        chosen = a;
                        picked = true;
                    }
                }
            }
            float chosen_lg = lg[0];
            #pragma unroll
            for (uint a = 1u; a < O; ++a) {
                if (chosen == a) chosen_lg = lg[a];
            }
            ((device int32_t*)actions)[b] = (int32_t)chosen;
            rngs[b]     = rng;
            logprobs[b] = chosen_lg - lse;
            if (!skip_val) values[b] = val;
        }
        return;
    }

    float head_out[MAX_ACT_HEAD_DIM];
    for (uint a = 0u; a < O; ++a) {
        device const half* wa = W_act + (size_t)a * 64u + d0;
        float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                    + dot(x1, float4(*(device const half4*)(wa + 4u)))
                    + dot(x2, float4(*(device const half4*)(wa + 8u)))
                    + dot(x3, float4(*(device const half4*)(wa + 12u)));
        acc_a += simd_shuffle_xor(acc_a, 1u);
        acc_a += simd_shuffle_xor(acc_a, 2u);
        head_out[a] = acc_a + b_act[a];
    }

    if (b < B && sub == 0u) {
        sample_from_head_outputs(head_out, weights_f32 + fp.log_std_off, action_masks,
                                 rngs, actions, logprobs, values, val, b, sp);
    }
}

kernel void sgm_mlp_fused_rollout_h64_f16(
    device const half*           obs          [[buffer(0)]],
    device const half*           weights_f16  [[buffer(1)]],
    device const float*          weights_f32  [[buffer(2)]],
    device const float*          rms_mean     [[buffer(3)]],
    device const float*          rms_inv_std  [[buffer(4)]],
    device Pcg32*                rngs         [[buffer(5)]],
    device void*                 actions      [[buffer(6)]],
    device float*                logprobs     [[buffer(7)]],
    device float*                values       [[buffer(8)]],
    device const uint8_t*        action_masks [[buffer(9)]],
    constant FusedRolloutParams& fp           [[buffer(10)]],
    constant SampleParams&       sp           [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sBuf4[832];
    sgm_mlp_rollout_h64_core(obs, weights_f16, weights_f32, rms_mean, rms_inv_std,
                             rngs, actions, logprobs, values, action_masks,
                             fp, sp, tgid, sgid, lid, lane, sBuf4, 0u);
}

// 8.5 KB SRAM (2-3 TGs/core on Apple M4) L=1 H=64 fused rollout reading pre-transposed W_enc^T & W_blk^T directly from L1.
kernel void sgm_mlp_fused_rollout_h64_wt_f16(
    device const half*           obs          [[buffer(0)]],
    device const half*           weights_f16  [[buffer(1)]],
    device const float*          weights_f32  [[buffer(2)]],
    device const float*          rms_mean     [[buffer(3)]],
    device const float*          rms_inv_std  [[buffer(4)]],
    device Pcg32*                rngs         [[buffer(5)]],
    device void*                 actions      [[buffer(6)]],
    device float*                logprobs     [[buffer(7)]],
    device float*                values       [[buffer(8)]],
    device const uint8_t*        action_masks [[buffer(9)]],
    constant FusedRolloutParams& fp           [[buffer(10)]],
    constant SampleParams&       sp           [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sBuf4[544];
    sgm_mlp_rollout_h64_core(obs, weights_f16, weights_f32, rms_mean, rms_inv_std,
                             rngs, actions, logprobs, values, action_masks,
                             fp, sp, tgid, sgid, lid, lane, sBuf4, 1u);
}

// 17.0 KB SRAM (1 TG/core on Apple M4) L=1 H=64 looped-depth fused rollout with W_blk^T pinned in SRAM across R_loop passes.
kernel void sgm_mlp_fused_rollout_h64_pin_f16(
    device const half*           obs          [[buffer(0)]],
    device const half*           weights_f16  [[buffer(1)]],
    device const float*          weights_f32  [[buffer(2)]],
    device const float*          rms_mean     [[buffer(3)]],
    device const float*          rms_inv_std  [[buffer(4)]],
    device Pcg32*                rngs         [[buffer(5)]],
    device void*                 actions      [[buffer(6)]],
    device float*                logprobs     [[buffer(7)]],
    device float*                values       [[buffer(8)]],
    device const uint8_t*        action_masks [[buffer(9)]],
    constant FusedRolloutParams& fp           [[buffer(10)]],
    constant SampleParams&       sp           [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sBuf4[1088];
    sgm_mlp_rollout_h64_core(obs, weights_f16, weights_f32, rms_mean, rms_inv_std,
                             rngs, actions, logprobs, values, action_masks,
                             fp, sp, tgid, sgid, lid, lane, sBuf4, 2u);
}

// Joint Dual-Policy Self-Play MLP Rollout (Learner [0..B_half) + Opponent [B_half..2*B_half) in ONE 13 KB-SRAM dispatch!).
// Halves rollout kernel launches (32 -> 16), eliminates MTLDispatchTypeConcurrent buffer barriers, and doubles grid waves.
kernel void sgm_mlp_dual_rollout_h64_f16(
    device const half*           obs          [[buffer(0)]],
    device const half*           net_w16      [[buffer(1)]],
    device const float*          net_w32      [[buffer(2)]],
    device const float*          net_rms_m    [[buffer(3)]],
    device const float*          net_rms_i    [[buffer(4)]],
    device Pcg32*                rngs         [[buffer(5)]],
    device void*                 actions      [[buffer(6)]],
    device float*                logprobs     [[buffer(7)]],
    device float*                values       [[buffer(8)]],
    device const uint8_t*        action_masks [[buffer(9)]],
    constant FusedRolloutParams& fp_net       [[buffer(10)]],
    constant SampleParams&       sp           [[buffer(11)]],
    device const half*           opp_w16      [[buffer(12)]],
    device const float*          opp_w32      [[buffer(13)]],
    device const float*          opp_rms_m    [[buffer(14)]],
    device const float*          opp_rms_i    [[buffer(15)]],
    constant FusedRolloutParams& fp_opp       [[buffer(16)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sBuf4[832];
    const uint B_half      = fp_net.B;
    const uint groups_half = (B_half + 63u) / 64u;
    if (tgid < groups_half) {
        sgm_mlp_rollout_h64_core(obs, net_w16, net_w32, net_rms_m, net_rms_i,
                                 rngs, actions, logprobs, values, action_masks,
                                 fp_net, sp, tgid, sgid, lid, lane, sBuf4);
    } else {
        const uint K          = ROLL_SPECIALIZED ? ROLL_K_OBS_FC : fp_opp.obs_dim_pad;
        const uint O          = ROLL_SPECIALIZED ? ROLL_O_FC     : sp.actor_out_dim;
        const uint act_stride = max(1u, sp.action_branches);
        const uint mask_cols  = (sp.use_action_mask != 0u) ? O : 1u;
        sgm_mlp_rollout_h64_core(
            obs + (size_t)B_half * K,
            opp_w16, opp_w32, opp_rms_m, opp_rms_i,
            rngs + B_half,
            (device int32_t*)actions + (size_t)B_half * act_stride,
            logprobs + B_half,
            values + B_half,
            action_masks + (size_t)B_half * mask_cols,
            fp_opp, sp, tgid - groups_half, sgid, lid, lane, sBuf4
        );
    }
}

kernel void sgm_mlp_fused_rollout_h128_f16(
    device const half*           obs          [[buffer(0)]],
    device const half*           weights_f16  [[buffer(1)]],
    device const float*          weights_f32  [[buffer(2)]],
    device const float*          rms_mean     [[buffer(3)]],
    device const float*          rms_inv_std  [[buffer(4)]],
    device Pcg32*                rngs         [[buffer(5)]],
    device void*                 actions      [[buffer(6)]],
    device float*                logprobs     [[buffer(7)]],
    device float*                values       [[buffer(8)]],
    device const uint8_t*        action_masks [[buffer(9)]],
    constant FusedRolloutParams& fp           [[buffer(10)]],
    constant SampleParams&       sp           [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]]
) {
    uint B = fp.B;
    uint m0 = tgid * 32u;
    if (m0 >= B) return;

    uint sg_m = sgid >> 2; // 0..1 -> 16 envs each (32 envs total)
    uint sg_n = sgid & 3u; // 0..3 -> 32 cols each (128 cols total)

    // 13,568 B (13.25 KB -> 2 TGs/core on Apple M4):
    //   sX  = [32, 132] half  (8448 B, bytes 0..8447)   [Encoder aliases sA[32, 20] half (1280 B) here]
    //   sW  = [128, 20] half  (5120 B, bytes 8448..13567)
    //   sEp = [8, 132] float  (4224 B <= 5120 B, aliased right on top of sW!)
    threadgroup float4 sBuf4[848];
    threadgroup half*  sX  = (threadgroup half*)sBuf4;
    threadgroup half*  sW  = (threadgroup half*)(sBuf4 + 528);
    threadgroup float* sEp = (threadgroup float*)(sBuf4 + 528);

    // 1. Encoder: sX[32, 128] = SiLU(obs[m0..m0+31, :] @ W_enc^T + b_enc)
    {
        simdgroup_float8x8 acc[2][4];
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_enc = weights_f16 + fp.w_enc_off;
        uint K = fp.obs_dim_pad;
        for (uint k0 = 0u; k0 < K; k0 += 16u) {
            if (lid < 128u) {
                uint r  = lid >> 2; // 0..31
                uint c4 = lid & 3u; // 0..3
                uint gc = k0 + c4 * 4u;
                *(threadgroup half4*)(sX + r * 20u + c4 * 4u) =
                    load_obs4_maybe_rms(obs, rms_mean, rms_inv_std, m0 + r, gc, B, fp.obs_dim, K, fp.use_obs_rms);
            }
            for (uint idx = lid; idx < 512u; idx += 256u) {
                uint br = idx >> 2; // 0..127
                uint c4 = idx & 3u; // 0..3
                uint gc = k0 + c4 * 4u;
                *(threadgroup half4*)(sW + br * 20u + c4 * 4u) =
                    (gc < K) ? *(device const half4*)(W_enc + (size_t)br * K + gc) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_end = min(16u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 20u + kk, 20u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sW + (sg_n * 32u + j * 8u) * 20u + kk, 20u, 0, true);
                for (uint i = 0u; i < 2u; ++i)
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        uint er  = lid >> 5;  // 0..7
        uint ec4 = lid & 31u; // 0..31
        float4 bv = *(device const float4*)(b_enc + ec4 * 4u);
        for (uint q = 0u; q < 4u; ++q) {
            uint target_m = q >> 1;
            uint target_i = q & 1u;
            if (sg_m == target_m) {
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_store(acc[target_i][j], sEp + (sg_n * 32u + j * 8u), 132u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 u = *(threadgroup float4*)(sEp + er * 132u + ec4 * 4u) + bv;
            *(threadgroup half4*)(sX + (q * 8u + er) * 132u + ec4 * 4u) = half4(u * mp_sigmoid4(u));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Stacked / Looped-Depth MLP Layers (L = 0..8, R = 1..4): sX stays pinned in SRAM!
    const uint R_loop = max(1u, fp.loop_depth);
    for (uint l = 0u; l < fp.num_layers; ++l) {
        device const half* W_blk = weights_f16 + fp.w_blk_off[l];
        for (uint r = 0u; r < R_loop; ++r) {
            simdgroup_float8x8 acc[2][4];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
                for (uint idx = lid; idx < 512u; idx += 256u) {
                    uint br = idx >> 2; // 0..127
                    uint c4 = idx & 3u; // 0..3
                    *(threadgroup half4*)(sW + br * 20u + c4 * 4u) =
                        *(device const half4*)(W_blk + (size_t)br * 128u + k0 + c4 * 4u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 16u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 132u + k0 + kk, 132u);
                    for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sW + (sg_n * 32u + j * 8u) * 20u + kk, 20u, 0, true);
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            device const float* b_blk = (r == 0u)
                ? (weights_f32 + fp.b_blk_off[l])
                : (weights_f32 + fp.b_loop_off[l] + (r - 1u) * 128u);
            uint er  = lid >> 5;
            uint ec4 = lid & 31u;
            float4 bv = *(device const float4*)(b_blk + ec4 * 4u);
            if (R_loop == 1u) {
                for (uint q = 0u; q < 4u; ++q) {
                    uint target_m = q >> 1;
                    uint target_i = q & 1u;
                    if (sg_m == target_m) {
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_store(acc[target_i][j], sEp + (sg_n * 32u + j * 8u), 132u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float4 u = *(threadgroup float4*)(sEp + er * 132u + ec4 * 4u) + bv;
                    *(threadgroup half4*)(sX + (q * 8u + er) * 132u + ec4 * 4u) = half4(u * mp_sigmoid4(u));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                device const float* g_blk = weights_f32 + fp.g_loop_off[l] + r * 128u;
                float4 gv = *(device const float4*)(g_blk + ec4 * 4u);
                for (uint q = 0u; q < 4u; ++q) {
                    uint target_m = q >> 1;
                    uint target_i = q & 1u;
                    if (sg_m == target_m) {
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_store(acc[target_i][j], sEp + (sg_n * 32u + j * 8u), 132u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint x_off = (q * 8u + er) * 132u + ec4 * 4u;
                    float4 u  = float4(half4(*(threadgroup float4*)(sEp + er * 132u + ec4 * 4u))) + bv;
                    float4 hp = float4(*(threadgroup const half4*)(sX + x_off));
                    *(threadgroup half4*)(sX + x_off) = half4(hp + gv * (u * mp_sigmoid4(u)));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // 3. Fused Actor + Critic Heads + PCG32 Sample (or Bootstrap) directly out of SRAM sX!
    // 8 consecutive lanes per env (e = lid >> 3, sub = lid & 7), 16 channels/lane -> 3 shuffle_xors, 0 barriers!
    uint e   = lid >> 3;
    uint sub = lid & 7u;
    uint b   = m0 + e;
    uint d0  = sub * 16u;

    float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
    if (b < B) {
        threadgroup const half* xe = sX + e * 132u + d0;
        x0 = float4(*(threadgroup const half4*)(xe + 0u));
        x1 = float4(*(threadgroup const half4*)(xe + 4u));
        x2 = float4(*(threadgroup const half4*)(xe + 8u));
        x3 = float4(*(threadgroup const half4*)(xe + 12u));
    }

    device const half* wc = weights_f16 + fp.w_crt_off + d0;
    float acc_v = dot(x0, float4(*(device const half4*)(wc + 0u)))
                + dot(x1, float4(*(device const half4*)(wc + 4u)))
                + dot(x2, float4(*(device const half4*)(wc + 8u)))
                + dot(x3, float4(*(device const half4*)(wc + 12u)));
    acc_v += simd_shuffle_xor(acc_v, 1u);
    acc_v += simd_shuffle_xor(acc_v, 2u);
    acc_v += simd_shuffle_xor(acc_v, 4u);
    float val = acc_v + weights_f32[fp.b_crt_off];
    if (sp.use_symlog != 0u) val = mp_symexp(val);

    if (fp.boot_only != 0u) {
        if (b < B && sub == 0u) values[b] = val;
        return;
    }

    float head_out[MAX_ACT_HEAD_DIM];
    uint O = sp.actor_out_dim;
    device const half* W_act = weights_f16 + fp.w_act_off;
    device const float* b_act = weights_f32 + fp.b_act_off;
    for (uint a = 0u; a < O; ++a) {
        device const half* wa = W_act + (size_t)a * 128u + d0;
        float acc_a = dot(x0, float4(*(device const half4*)(wa + 0u)))
                    + dot(x1, float4(*(device const half4*)(wa + 4u)))
                    + dot(x2, float4(*(device const half4*)(wa + 8u)))
                    + dot(x3, float4(*(device const half4*)(wa + 12u)));
        acc_a += simd_shuffle_xor(acc_a, 1u);
        acc_a += simd_shuffle_xor(acc_a, 2u);
        acc_a += simd_shuffle_xor(acc_a, 4u);
        head_out[a] = acc_a + b_act[a];
    }

    if (b < B && sub == 0u) {
        sample_from_head_outputs(head_out, weights_f32 + fp.log_std_off, action_masks,
                                 rngs, actions, logprobs, values, val, b, sp);
    }
}

// The object network on the slots in use only. Rows of used slots are packed together, so the matrix
// kernels see fewer rows and stay as they are. Their row count is written here into LiveArgs, which the host binds in place
// of their parameters. t_ent_mask then holds one LiveSlots per sample, which needs K >= 8. Each sample's outputs keep their
// bits. Weight gradients add the same rows in another order. Not for entity self-attention or input gradients.
typedef struct { uint bits; uint base; } LiveSlots;   // slots in use, and the packed row of the first one

kernel void entity_live_bits_f16(
    device const half*     obs    [[buffer(0)]],
    device half*           ego_in [[buffer(1)]],
    device LiveSlots*      slots  [[buffer(2)]],
    constant EntityParams& p      [[buffer(3)]],
    uint n [[thread_position_in_grid]]
) {
    if (n >= p.N) return;
    device const half* row  = obs + (size_t)n * p.obs_stride;
    device half*       edst = ego_in + (size_t)n * p.ego_pad;
    for (uint d = 0u; d < p.ego_pad; ++d) edst[d] = (d < p.ego_dim) ? row[d] : half(0.0h);
    uint bits = 0u;
    uint at   = p.ego_dim + p.ent_dim - 1u;
    for (uint e = 0u; e < p.max_entities; ++e, at += p.ent_dim) bits |= (float(row[at]) > 0.5f) ? (1u << e) : 0u;
    slots[n].bits = bits;
}

// Exclusive prefix sum of the slot counts, in one threadgroup of 256.
kernel void entity_live_scan(
    device LiveSlots*      slots [[buffer(0)]],
    device LiveArgs*       args  [[buffer(1)]],
    constant EntityParams& p     [[buffer(2)]],
    uint lid  [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint sums[8];
    const uint chunk = (p.N + 255u) >> 8;
    const uint first = lid * chunk;
    const uint last  = min(first + chunk, p.N);
    uint count = 0u;
    for (uint n = first; n < last; ++n) count += popcount(slots[n].bits);
    uint base = simd_prefix_exclusive_sum(count);
    const uint total = simd_sum(count);
    if (lane == 0u) sums[sgid] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rows = 0u;
    for (uint g = 0u; g < 8u; ++g) {
        if (g < sgid) base += sums[g];
        rows += sums[g];
    }
    for (uint n = first; n < last; ++n) {
        slots[n].base = base;
        base += popcount(slots[n].bits);
    }
    if (lid < 5u) {
        device LiveArgs& a = args[lid];
        a.params[a.row_word] = rows;
        if (a.row_word == 0u) a.groups[1] = (rows + 63u) >> 6;
    }
}

kernel void entity_live_unpack_f16(
    device const half*      obs    [[buffer(0)]],
    device half*            ent_in [[buffer(1)]],
    device const LiveSlots* slots  [[buffer(2)]],
    constant EntityParams&  p      [[buffer(3)]],
    uint n [[thread_position_in_grid]]
) {
    if (n >= p.N) return;
    device const half* row = obs + (size_t)n * p.obs_stride + p.ego_dim;
    device half*       dst = ent_in + (size_t)slots[n].base * p.ent_pad;
    for (uint m = slots[n].bits; m != 0u; m &= (m - 1u), dst += p.ent_pad) {
        device const half* src = row + ctz(m) * p.ent_dim;
        for (uint d = 0u; d < p.ent_pad; ++d) dst[d] = (d < p.ent_dim) ? src[d] : half(0.0h);
    }
}

// entity_mha_fwd_f16 with packed rows. Every output number is the same.
kernel void entity_mha_fwd_live_f16(
    device const half*      ego_in [[buffer(0)]],
    device const half*      ent_h  [[buffer(1)]],
    device const half*      Q_raw  [[buffer(2)]],
    device const float*     b_q    [[buffer(3)]],
    device const half*      KV_raw [[buffer(4)]],
    device const float*     b_kv   [[buffer(5)]],
    device const LiveSlots* slots  [[buffer(6)]],
    device half*            enc_in [[buffer(7)]],
    constant EntityParams&  p      [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint Dm  = p.embed_dim;
    const uint Dm4 = Dm >> 2u;
    if (tid >= p.N * Dm4) return;
    const uint n    = tid / Dm4;
    const uint col4 = tid - n * Dm4;
    const uint col  = col4 << 2u;
    const uint dh4  = p.head_dim >> 2u;
    const uint kv4  = Dm4 << 1u;

    device half* out_n = enc_in + (size_t)n * p.enc_in_pad;
    if (col4 == 0u) {
        device const half* erow = ego_in + (size_t)n * p.ego_pad;
        for (uint d = 0u; d < p.ego_dim; ++d) out_n[d] = erow[d];
        for (uint d = p.ego_dim + 2u * Dm; d < p.enc_in_pad; ++d) out_n[d] = half(0.0h);
    }

    const float4 q4    = float4(*((device const half4*)Q_raw + (size_t)n * Dm4 + col4)) + *((device const float4*)b_q + col4);
    const float4 bkv_k = *((device const float4*)b_kv + col4);
    const float4 bkv_v = *((device const float4*)b_kv + Dm4 + col4);
    const uint   active = popcount(slots[n].bits);
    device const half4* kv = (device const half4*)KV_raw + (size_t)slots[n].base * kv4 + col4;
    device const half4* eh = (device const half4*)ent_h + (size_t)slots[n].base * Dm4 + col4;

    float4 ctx4  = float4(0.0f);
    float4 pool4 = float4(0.0f);
    if (active != 0u) {
        float max_s = -1e30f;
        float sum_e = 0.0f;
        for (uint i = 0u; i < active; ++i, kv += kv4, eh += Dm4) {
            const float4 k4    = float4(kv[0]) + bkv_k;
            const float  s     = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
            const float  new_m = max(max_s, s);
            const float  alpha = (sum_e > 0.0f) ? exp(max_s - new_m) : 0.0f;
            const float  w     = exp(s - new_m);
            const float4 v4    = float4(kv[Dm4]) + bkv_v;
            ctx4   = fma(float4(w), v4, ctx4 * alpha);   // spelled out: the compiler otherwise fuses the other product
            sum_e  = sum_e * alpha + w;
            max_s  = new_m;
            pool4 += float4(eh[0]);
        }
        ctx4  *= (1.0f / max(sum_e, 1e-20f));
        pool4 *= (1.0f / float(active));
    }
    const half4 hctx  = half4(ctx4);
    const half4 hpool = half4(pool4);
    device half* dst_ctx  = out_n + p.ego_dim + col;
    device half* dst_pool = out_n + p.ego_dim + Dm + col;
    for (uint d = 0u; d < 4u; ++d) { dst_ctx[d] = hctx[d]; dst_pool[d] = hpool[d]; }
}

// entity_mha_bwd_f16 with packed rows. Unused slots have no row, so nothing writes zeros for them.
kernel void entity_mha_bwd_live_f16(
    device const half*      d_enc_in [[buffer(0)]],
    device const half*      Q_raw    [[buffer(1)]],
    device const float*     b_q      [[buffer(2)]],
    device const half*      KV_raw   [[buffer(3)]],
    device const float*     b_kv     [[buffer(4)]],
    device const LiveSlots* slots    [[buffer(5)]],
    device half*            d_Q      [[buffer(6)]],
    device half*            d_KV     [[buffer(7)]],
    device half*            d_ent_h  [[buffer(8)]],
    constant EntityParams&  p        [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint Dm  = p.embed_dim;
    const uint Dm4 = Dm >> 2u;
    if (tid >= p.N * Dm4) return;
    const uint n    = tid / Dm4;
    const uint col4 = tid - n * Dm4;
    const uint col  = col4 << 2u;
    const uint dh4  = p.head_dim >> 2u;
    const uint kv4  = Dm4 << 1u;

    device const half* d_ctx  = d_enc_in + (size_t)n * p.enc_in_pad + p.ego_dim + col;
    device const half* d_pool = d_ctx + Dm;
    const float4 q4    = float4(*((device const half4*)Q_raw + (size_t)n * Dm4 + col4)) + *((device const float4*)b_q + col4);
    const float4 dc4   = float4(float(d_ctx[0]), float(d_ctx[1]), float(d_ctx[2]), float(d_ctx[3]));
    const float4 dp4   = float4(float(d_pool[0]), float(d_pool[1]), float(d_pool[2]), float(d_pool[3]));
    const float4 bkv_k = *((device const float4*)b_kv + col4);
    const float4 bkv_v = *((device const float4*)b_kv + Dm4 + col4);
    const uint   active = popcount(slots[n].bits);
    device const half4* kv  = (device const half4*)KV_raw + (size_t)slots[n].base * kv4 + col4;
    device half4*       dkv = (device half4*)d_KV + (size_t)slots[n].base * kv4 + col4;
    device half4*       deh = (device half4*)d_ent_h + (size_t)slots[n].base * Dm4 + col4;

    float attn[MAX_ENTITIES];
    float d_attn[MAX_ENTITIES];
    float max_s = -1e30f;
    for (uint i = 0u; i < active; ++i) {
        const float4 k4 = float4(kv[i * kv4]) + bkv_k;
        const float  s  = mp_sub_simd_sum(dot(q4, k4), dh4) * p.inv_sqrt_dh;
        attn[i] = s;
        if (s > max_s) max_s = s;
    }
    float sum_e = 0.0f;
    for (uint i = 0u; i < active; ++i) {
        const float w = exp(attn[i] - max_s);
        attn[i] = w;
        sum_e += w;
    }
    const float inv_s = 1.0f / max(sum_e, 1e-20f);
    float s_dot = 0.0f;
    for (uint i = 0u; i < active; ++i) {
        const float  pij = attn[i] * inv_s;
        const float4 v4  = float4(kv[i * kv4 + Dm4]) + bkv_v;
        const float  da  = mp_sub_simd_sum(dot(dc4, v4), dh4);
        attn[i]   = pij;
        d_attn[i] = da;
        s_dot += pij * da;
    }

    const float inv_cnt   = (active > 0u) ? (1.0f / float(active)) : 0.0f;
    const half4 dp_scaled = half4(dp4 * inv_cnt);
    float4 dq4 = float4(0.0f);
    for (uint i = 0u; i < active; ++i) {
        const float  ds = attn[i] * (d_attn[i] - s_dot) * p.inv_sqrt_dh;
        const float4 k4 = float4(kv[i * kv4]) + bkv_k;
        dq4 += ds * k4;
        dkv[i * kv4]       = half4(ds * q4);
        dkv[i * kv4 + Dm4] = half4(attn[i] * dc4);
        deh[i * Dm4]       = dp_scaled;
    }
    *((device half4*)d_Q + (size_t)n * Dm4 + col4) = half4(dq4);
}
