// The optimizer kernels of the v2 learning options (bench/v2/PLAN.md, Task 4). Compiled as their own library with
// safe math, apart from the network kernels.
#include "common.h"

// PufferLib 5.0's five Newton-Schulz polynomials (a, b, c): step s is X <- (a I + b A + c A^2) X, A = X X^T.
constant float kMuonNs[15] = {
    4.0848f, -6.8946f, 2.9270f,
    3.9505f, -6.3029f, 2.6377f,
    3.7418f, -5.5913f, 2.3037f,
    2.8769f, -3.1427f, 1.2046f,
    2.8366f, -3.0525f, 1.2012f,
};

// The arena index of row-major element e of a matrix.
static inline uint muon_index(const MuonMat m, uint e) {
    uint row = e / m.cols;
    uint col = e % m.cols;
    return (row < m.seg_rows[0]) ? m.seg_off[0] + row * m.stride + col
                                 : m.seg_off[1] + (row - m.seg_rows[0]) * m.stride + col;
}

// The scale every gradient takes so that the whole gradient's L2 norm is at most max_grad_norm, from the 128
// partial sums of grad_norm_sq_p1. `sdata` is the threadgroup's 256 floats; `norm` gets the norm before clipping.
static inline float clip_scale_of(device const float* partial_norm, threadgroup float* sdata, uint lid,
                                  float max_grad_norm, thread float& norm) {
    sdata[lid] = (lid < 128u) ? partial_norm[lid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    norm = sqrt(sdata[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return (norm > max_grad_norm) ? (max_grad_norm / (norm + 1e-6f)) : 1.0f;
}

// One Muon step of one weight matrix, as PufferLib's muon_step: the globally clipped gradient goes into a Nesterov
// momentum buffer, the update g + mu * m is normalised to Frobenius norm 1 (floor 1e-7) and orthogonalised by five
// Newton-Schulz steps taken on the matrix's smaller side, and the weight moves by lr * sqrt(max(1, rows / cols))
// times the result. One threadgroup of 256 threads per matrix: every product is small, and the steps run one after
// another through device scratch memory, so one dispatch does the whole step. It reads the gradient and leaves it
// for adamw_masked_clip_step to zero.
kernel void muon_step(
    device float*         weights      [[buffer(0)]],
    device half*          weights_f16  [[buffer(1)]],
    device const float*   grads        [[buffer(2)]],
    device float*         momentum     [[buffer(3)]],
    device const float*   partial_norm [[buffer(4)]],
    device float*         scratch      [[buffer(5)]],
    device const MuonMat* mats         [[buffer(6)]],
    constant MuonParams&  p            [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    const uint tg = 256u;
    threadgroup float sdata[256];
    float grad_norm;
    const float clip = clip_scale_of(partial_norm, sdata, lid, p.max_grad_norm, grad_norm);

    const MuonMat mt = mats[gid];
    const uint R = mt.rows, C = mt.cols, count = R * C;
    const bool wide = R <= C;
    const uint n = wide ? R : C;
    device float* x0   = scratch + mt.x_off;
    device float* x1   = x0 + count;
    device float* gram = scratch + mt.a_off;
    device float* poly = scratch + mt.m_off;

    float sum = 0.0f;
    for (uint e = lid; e < count; e += tg) {
        uint idx = muon_index(mt, e);
        float g = grads[idx] * clip;
        float m = p.momentum * momentum[idx] + g;
        momentum[idx] = m;
        float u = g + p.momentum * m;
        x0[e] = u;
        sum += u * u;
    }
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_norm = 1.0f / max(sqrt(sdata[0]), 1e-7f);
    for (uint e = lid; e < count; e += tg) x0[e] *= inv_norm;
    threadgroup_barrier(mem_flags::mem_device);

    for (uint s = 0u; s < 5u; ++s) {
        device float* src = ((s & 1u) != 0u) ? x1 : x0;
        device float* dst = ((s & 1u) != 0u) ? x0 : x1;
        const float a = kMuonNs[3u * s], b = kMuonNs[3u * s + 1u], c = kMuonNs[3u * s + 2u];
        for (uint e = lid; e < n * n; e += tg) {
            uint i = e / n, j = e % n;
            float acc = 0.0f;
            if (wide) {
                for (uint k = 0u; k < C; ++k) acc += src[i * C + k] * src[j * C + k];
            } else {
                for (uint r = 0u; r < R; ++r) acc += src[r * C + i] * src[r * C + j];
            }
            gram[e] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint e = lid; e < n * n; e += tg) {
            uint i = e / n, j = e % n;
            float acc = 0.0f;
            for (uint k = 0u; k < n; ++k) acc += gram[i * n + k] * gram[k * n + j];
            poly[e] = c * acc + b * gram[e] + ((i == j) ? a : 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint e = lid; e < count; e += tg) {
            uint i = e / C, k = e % C;
            float acc = 0.0f;
            if (wide) {
                for (uint j = 0u; j < R; ++j) acc += poly[i * R + j] * src[j * C + k];
            } else {
                for (uint j = 0u; j < C; ++j) acc += src[i * C + j] * poly[j * C + k];
            }
            dst[e] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // Five steps leave the orthogonalised update in x1.
    const float step = p.lr * sqrt(max(1.0f, float(R) / float(C)));
    const float keep = 1.0f - p.lr * p.weight_decay;
    for (uint e = lid; e < count; e += tg) {
        uint idx = muon_index(mt, e);
        float w = weights[idx] * keep - step * x1[e];
        weights[idx] = w;
        if (p.has_f16 != 0u) weights_f16[idx] = half(w);
    }
}

// The engine's AdamW step (adamw_fused_clip_step) for every parameter the mask leaves to it; a masked parameter
// belongs to Muon and only has its gradient zeroed, as every gradient is.
kernel void adamw_masked_clip_step(
    device float*         weights      [[buffer(0)]],
    device half*          weights_f16  [[buffer(1)]],
    device float*         grads        [[buffer(2)]],
    device float*         opt_m        [[buffer(3)]],
    device float*         opt_v        [[buffer(4)]],
    device const float*   partial_norm [[buffer(5)]],
    device PpoMetricsBuf* metrics      [[buffer(6)]],
    device const uchar*   mask         [[buffer(7)]],
    constant AdamWParams& p            [[buffer(8)]],
    constant MuonParams&  mp           [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float sdata[256];
    float grad_norm;
    const float clip = clip_scale_of(partial_norm, sdata, lid, p.max_grad_norm, grad_norm);
    if (gid == 0u && lid == 0u) metrics->grad_norm = grad_norm;

    uint idx = gid * 256u + lid;
    if (idx >= p.total_params) return;
    if (mask[idx] != 0) {
        grads[idx] = 0.0f;
        return;
    }
    float g = grads[idx] * clip;
    float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;
    float w = weights[idx];
    w = w * (1.0f - p.lr * p.weight_decay) - p.lr * (m * p.bc1_inv) / (sqrt(v * p.bc2_inv) + p.eps);
    weights[idx] = w;
    if (mp.has_f16 != 0u) weights_f16[idx] = half(w);
    grads[idx] = 0.0f;
}
