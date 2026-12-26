// Muon for large matrices, spread over all GPU cores. muon_and_adamw_step (opt.metal) gives each matrix one threadgroup,
// so one core. Here every product is cut into blocks for one SIMD group each, and one stage runs for all matrices at once:
//   muon_split_begin, then five times (muon_split_gram, muon_split_poly, muon_split_apply), then muon_split_end.
// The additions keep their order, so the weights keep their bits. The Gram matrix and its polynomial are symmetric, so
// only the 8 x 8 blocks on and above the diagonal are calculated, and the others are copied from them.
#include "common.h"

struct MuonShape {
    uint R, C, n, m, n_pad, m_pad;
    bool wide;   // the short side is the rows
    explicit MuonShape(device const MuonMat& mt)
        : R(mt.rows), C(mt.cols), n(min(mt.rows, mt.cols)), m(max(mt.rows, mt.cols)), n_pad((n + 7u) & ~7u),
          m_pad((m + 7u) & ~7u), wide(mt.rows <= mt.cols) {}
};

static inline uint muon_split_index(device const MuonMat& mt, uint row, uint col) {
    return (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                  : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
}

// The clip, the momentum and the normalised update of one matrix, as in muon_matrix_body.
kernel void muon_split_begin(
    device float*         grads        [[buffer(0)]],
    device float*         momentum     [[buffer(1)]],
    device const float*   partial_norm [[buffer(2)]],
    device float*         scratch      [[buffer(3)]],
    device const MuonMat* mats         [[buffer(4)]],
    constant MuonParams&  p            [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup float sdata[256];
    constexpr uint tg = 256u;
    float grad_norm;
    const float clip = clip_scale_of(partial_norm, sdata, lid, p.max_grad_norm, grad_norm);
    device const MuonMat& mt = mats[gid];
    const MuonShape z(mt);
    device float* x0 = scratch + mt.x_off;
    const uint pad_total = z.n_pad * z.m_pad;

    float sum = 0.0f;
    for (uint at = lid; at < pad_total; at += tg) {
        const uint si = at / z.m_pad, sk = at % z.m_pad;
        if (si < z.n && sk < z.m) {
            const uint idx = muon_split_index(mt, z.wide ? si : sk, z.wide ? sk : si);
            const float g = grads[idx] * clip;
            grads[idx] = 0.0f;
            const float mom = p.momentum * momentum[idx] + g;
            momentum[idx] = mom;
            const float u = g + p.momentum * mom;
            x0[at] = u;
            sum += u * u;
        } else {
            x0[at] = 0.0f;
        }
    }
    if (z.C < mt.stride) {
        const uint pad_cols = mt.stride - z.C;
        for (uint at = lid; at < z.R * pad_cols; at += tg) {
            grads[muon_split_index(mt, at / pad_cols, z.C + at % pad_cols)] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) sdata[lid] += sdata[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_norm = 1.0f / max(sqrt(sdata[0]), 1e-7f);
    for (uint at = lid; at < pad_total; at += tg) x0[at] *= inv_norm;
}

// jobs[gid] = {matrix, first row, first column, -}: one 16 x 32 block of the n x n result.
kernel void muon_split_gram(
    device float*         scratch [[buffer(0)]],
    device const MuonMat* mats    [[buffer(1)]],
    device const ushort4* jobs    [[buffer(2)]],
    constant uint&        step    [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]]
) {
    const uint3 job = uint3(jobs[gid].xyz);
    device const MuonMat& mt = mats[job.x];
    const MuonShape z(mt);
    device const float* src = scratch + mt.x_off + ((step & 1u) != 0u ? z.n_pad * z.m_pad : 0u);
    device float* gram = scratch + mt.a_off;

    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0u; kk < z.m_pad; kk += 8u) {
        simdgroup_float8x8 a[2], b[4];
        for (uint r = 0u; r < 2u; ++r)
            if (job.y + r * 8u < z.n_pad) simdgroup_load(a[r], src + (job.y + r * 8u) * z.m_pad + kk, z.m_pad);
        for (uint c = 0u; c < 4u; ++c)
            if (job.z + c * 8u < z.n_pad) simdgroup_load(b[c], src + (job.z + c * 8u) * z.m_pad + kk, z.m_pad, 0, true);
        for (uint r = 0u; r < 2u; ++r)
            for (uint c = 0u; c < 4u; ++c)
                if (job.y + r * 8u <= job.z + c * 8u && job.z + c * 8u < z.n_pad)
                    simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
    }
    for (uint r = 0u; r < 2u; ++r) {
        for (uint c = 0u; c < 4u; ++c) {
            const uint gr = job.y + r * 8u, gc = job.z + c * 8u;
            if (gr > gc || gc >= z.n_pad) continue;
            simdgroup_store(acc[r][c], gram + gr * z.n_pad + gc, z.n_pad);
            if (gr < gc) simdgroup_store(acc[r][c], gram + gc * z.n_pad + gr, z.n_pad, 0, true);
        }
    }
}

// The same blocks of a I + b Gram + c Gram^2.
kernel void muon_split_poly(
    device float*         scratch [[buffer(0)]],
    device const MuonMat* mats    [[buffer(1)]],
    device const ushort4* jobs    [[buffer(2)]],
    constant uint&        step    [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    const uint3 job = uint3(jobs[gid].xyz);
    device const MuonMat& mt = mats[job.x];
    const MuonShape z(mt);
    device const float* gram = scratch + mt.a_off;
    device float* poly = scratch + mt.m_off;

    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r)
        for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0u; kk < z.n_pad; kk += 8u) {
        simdgroup_float8x8 a[2], b[4];
        for (uint r = 0u; r < 2u; ++r)
            if (job.y + r * 8u < z.n_pad) simdgroup_load(a[r], gram + (job.y + r * 8u) * z.n_pad + kk, z.n_pad);
        for (uint c = 0u; c < 4u; ++c)
            if (job.z + c * 8u < z.n_pad) simdgroup_load(b[c], gram + kk * z.n_pad + job.z + c * 8u, z.n_pad);
        for (uint r = 0u; r < 2u; ++r)
            for (uint c = 0u; c < 4u; ++c)
                if (job.y + r * 8u <= job.z + c * 8u && job.z + c * 8u < z.n_pad)
                    simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
    }
    const float a = kMuonNs[3u * step], b = kMuonNs[3u * step + 1u], c = kMuonNs[3u * step + 2u];
    threadgroup float square[16u * 32u];
    for (uint r = 0u; r < 2u; ++r)
        for (uint k = 0u; k < 4u; ++k) simdgroup_store(acc[r][k], square + r * 8u * 32u + k * 8u, 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lid; e < 16u * 32u; e += 32u) {
        const uint i = job.y + e / 32u, j = job.z + e % 32u;
        if ((i & ~7u) > (j & ~7u) || j >= z.n_pad) continue;
        const float v = (i < z.n && j < z.n)
                            ? (c * square[e] + b * gram[i * z.n_pad + j] + ((i == j) ? a : 0.0f)) : 0.0f;
        poly[i * z.n_pad + j] = v;
        if ((i & ~7u) < (j & ~7u)) poly[j * z.n_pad + i] = v;
    }
}

// jobs[gid] = {matrix, first row, first column, -}: 32 x 16 of the next update, polynomial times update.
kernel void muon_split_apply(
    device float*         scratch [[buffer(0)]],
    device const MuonMat* mats    [[buffer(1)]],
    device const ushort4* jobs    [[buffer(2)]],
    constant uint&        step    [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]]
) {
    const uint3 job = uint3(jobs[gid].xyz);
    device const MuonMat& mt = mats[job.x];
    const MuonShape z(mt);
    const uint half_size = z.n_pad * z.m_pad;
    device const float* src = scratch + mt.x_off + ((step & 1u) != 0u ? half_size : 0u);
    device float* dst = scratch + mt.x_off + ((step & 1u) != 0u ? 0u : half_size);
    device const float* poly = scratch + mt.m_off;

    const uint rows = min(4u, (z.n_pad - job.y) >> 3), cols = min(2u, (z.m_pad - job.z) >> 3);
    simdgroup_float8x8 acc[4][2];
    for (uint r = 0u; r < 4u; ++r)
        for (uint c = 0u; c < 2u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (rows == 4u && cols == 2u) {   // a full block: fixed, unrolled loops
        for (uint jj = 0u; jj < z.n_pad; jj += 8u) {
            simdgroup_float8x8 a[4], b[2];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) simdgroup_load(a[r], poly + (job.y + r * 8u) * z.n_pad + jj, z.n_pad);
            #pragma unroll
            for (uint c = 0u; c < 2u; ++c) simdgroup_load(b[c], src + jj * z.m_pad + job.z + c * 8u, z.m_pad);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r)
                #pragma unroll
                for (uint c = 0u; c < 2u; ++c) simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
        }
    } else {
        for (uint jj = 0u; jj < z.n_pad; jj += 8u) {
            simdgroup_float8x8 a[4], b[2];
            for (uint r = 0u; r < 4u; ++r)
                if (r < rows) simdgroup_load(a[r], poly + (job.y + r * 8u) * z.n_pad + jj, z.n_pad);
            for (uint c = 0u; c < 2u; ++c)
                if (c < cols) simdgroup_load(b[c], src + jj * z.m_pad + job.z + c * 8u, z.m_pad);
            for (uint r = 0u; r < 4u; ++r)
                for (uint c = 0u; c < 2u; ++c)
                    if (r < rows && c < cols) simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
        }
    }
    for (uint r = 0u; r < rows; ++r)
        for (uint c = 0u; c < cols; ++c)
            simdgroup_store(acc[r][c], dst + (job.y + r * 8u) * z.m_pad + job.z + c * 8u, z.m_pad);
}

// jobs[gid] = {matrix, piece, -, -}: MUON_SPLIT_PIECE weights of one matrix take their step.
kernel void muon_split_end(
    device float*         weights     [[buffer(0)]],
    device half*          weights_f16 [[buffer(1)]],
    device const float*   scratch     [[buffer(2)]],
    device const MuonMat* mats        [[buffer(3)]],
    device const ushort4* jobs        [[buffer(4)]],
    constant MuonParams&  p           [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    device const MuonMat& mt = mats[jobs[gid].x];
    const MuonShape z(mt);
    device const float* x1 = scratch + mt.x_off + z.n_pad * z.m_pad;
    const float step = p.lr * sqrt(max(1.0f, float(z.R) / float(z.C)));
    const float keep = 1.0f - p.lr * p.weight_decay;
    const uint first = uint(jobs[gid].y) * MUON_SPLIT_PIECE;
    const uint last  = min(first + MUON_SPLIT_PIECE, z.R * z.C);
    for (uint e = first + lid; e < last; e += 256u) {
        const uint row = e / z.C, col = e % z.C;
        const uint idx = muon_split_index(mt, row, col);
        const float w = weights[idx] * keep - step * x1[(z.wide ? row : col) * z.m_pad + (z.wide ? col : row)];
        weights[idx] = w;
        if (p.has_f16 == 1u) weights_f16[idx] = half(w);
        else if (p.has_f16 == 2u) ((device bfloat*)weights_f16)[idx] = bfloat(w);
    }
}
