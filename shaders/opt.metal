// The optimizer kernels of the v2 learning options (bench/v2/PLAN.md, Task 4). Compiled as their own library with
// safe math, apart from the network kernels.
#include "common.h"
#include <metal_simdgroup_matrix>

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
static inline void muon_matrix_body(
    device float*         weights,
    device half*          weights_f16,
    device float*         grads,
    device float*         momentum,
    device const float*   partial_norm,
    device float*         scratch,
    const MuonMat         mt,
    const uint            has_f16,
    const float           lr,
    const float           mom_coef,
    const float           weight_decay,
    const float           max_grad_norm,
    const bool            zero_grads,
    // With D = diag(scales), apply orthogonalize(U D) D. Clipping and
    // momentum stay in the original coordinates. Only W_enc gets scales.
    device const float*    scales,
    threadgroup float*    sBuf,
    uint                  sgid,
    uint                  lid
) {
    const uint tg = 256u;
    threadgroup float* sS    = sBuf;
    threadgroup float* sGram = sBuf + 4224u;
    threadgroup float* sdata = sGram;  // Aliased onto sGram (1,152 floats >= 256 floats -> 0 B extra SRAM!)

    float grad_norm;
    const float clip = clip_scale_of(partial_norm, sdata, lid, max_grad_norm, grad_norm);

    const uint R = mt.rows, C = mt.cols, count = R * C;
    const bool wide = R <= C;
    const uint n = wide ? R : C;
    const uint m = wide ? C : R;

    // Pure-FP32 21.5 KB-SRAM + simdgroup_float8x8 Newton-Schulz fast path (sPoly eliminated in-place in sGram!).
    if (n <= 32u && m <= 128u) {
        const uint n_pad = (n + 7u) & ~7u;
        const uint m_pad = (m + 7u) & ~7u;
        const uint nt    = n_pad >> 3;
        const uint nt2   = nt * nt;

        for (uint idx = lid; idx < n_pad * 132u; idx += tg) sS[idx] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sum = 0.0f;
        for (uint e = lid; e < count; e += tg) {
            uint row = e / C, col = e % C;
            uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                              : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
            float g = grads[idx] * clip;
            if (zero_grads) grads[idx] = 0.0f;
            float mom = mom_coef * momentum[idx] + g;
            momentum[idx] = mom;
            float u = (g + mom_coef * mom) * (scales ? scales[col] : 1.0f);
            uint si = wide ? row : col;
            uint sk = wide ? col : row;
            sS[si * 132u + sk] = u;
            sum += u * u;
        }
        if (zero_grads && C < mt.stride) {
            const uint pad_cols = mt.stride - C;
            const uint pad_tot  = R * pad_cols;
            for (uint p_e = lid; p_e < pad_tot; p_e += tg) {
                uint row = p_e / pad_cols, col = C + (p_e % pad_cols);
                uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                                  : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
                grads[idx] = 0.0f;
            }
        }
        sdata[lid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg >> 1u; s > 0u; s >>= 1u) {
            if (lid < s) sdata[lid] += sdata[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_norm = 1.0f / max(sqrt(sdata[0]), 1e-7f);
        for (uint idx = lid; idx < n_pad * m_pad; idx += tg) {
            sS[(idx / m_pad) * 132u + (idx % m_pad)] *= inv_norm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bi0 = sgid, bi1 = sgid + 8u;
        const uint gi0 = (bi0 / nt) * 8u, gj0 = (bi0 % nt) * 8u;
        const uint gi1 = (bi1 / nt) * 8u, gj1 = (bi1 % nt) * 8u;

        for (uint s = 0u; s < 5u; ++s) {
            const float a = kMuonNs[3u * s], b = kMuonNs[3u * s + 1u], c = kMuonNs[3u * s + 2u];

            // 1. Gram [n_pad, n_pad] = S [n_pad, m_pad] @ S^T [m_pad, n_pad]
            simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < m_pad; kk += 8u) {
                if (bi0 < nt2) {
                    simdgroup_float8x8 a0, b0;
                    simdgroup_load(a0, sS + gi0 * 132u + kk, 132u);
                    simdgroup_load(b0, sS + gj0 * 132u + kk, 132u, 0, true);
                    simdgroup_multiply_accumulate(g_acc0, a0, b0, g_acc0);
                }
                if (bi1 < nt2) {
                    simdgroup_float8x8 a1, b1;
                    simdgroup_load(a1, sS + gi1 * 132u + kk, 132u);
                    simdgroup_load(b1, sS + gj1 * 132u + kk, 132u, 0, true);
                    simdgroup_multiply_accumulate(g_acc1, a1, b1, g_acc1);
                }
            }
            if (bi0 < nt2) simdgroup_store(g_acc0, sGram + gi0 * 36u + gj0, 36u);
            if (bi1 < nt2) simdgroup_store(g_acc1, sGram + gi1 * 36u + gj1, 36u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. Poly [n_pad, n_pad] = a I + b Gram + c Gram^2 in-place in sGram (0 B sPoly!)
            simdgroup_float8x8 p_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 p_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < n_pad; kk += 8u) {
                if (bi0 < nt2) {
                    simdgroup_float8x8 a0, b0;
                    simdgroup_load(a0, sGram + gi0 * 36u + kk, 36u);
                    simdgroup_load(b0, sGram + kk * 36u + gj0, 36u);
                    simdgroup_multiply_accumulate(p_acc0, a0, b0, p_acc0);
                }
                if (bi1 < nt2) {
                    simdgroup_float8x8 a1, b1;
                    simdgroup_load(a1, sGram + gi1 * 36u + kk, 36u);
                    simdgroup_load(b1, sGram + kk * 36u + gj1, 36u);
                    simdgroup_multiply_accumulate(p_acc1, a1, b1, p_acc1);
                }
            }
            float g_saved[4];
            for (uint q = 0u; q < 4u; ++q) {
                const uint idx = lid + q * tg;
                g_saved[q] = (idx < n_pad * n_pad) ? sGram[(idx / n_pad) * 36u + (idx % n_pad)] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (bi0 < nt2) simdgroup_store(p_acc0, sGram + gi0 * 36u + gj0, 36u);
            if (bi1 < nt2) simdgroup_store(p_acc1, sGram + gi1 * 36u + gj1, 36u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint q = 0u; q < 4u; ++q) {
                const uint idx = lid + q * tg;
                if (idx < n_pad * n_pad) {
                    uint i = idx / n_pad, j = idx % n_pad;
                    uint off = i * 36u + j;
                    sGram[off] = (i < n && j < n) ? (c * sGram[off] + b * g_saved[q] + ((i == j) ? a : 0.0f)) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. S [n_pad, m_pad] <- Poly [n_pad, n_pad] @ S [n_pad, m_pad] in-place by disjoint 8-col strips
            for (uint k0 = 0u; k0 < m_pad; k0 += 64u) {
                const uint col = k0 + sgid * 8u;
                if (col < m_pad) {
                    simdgroup_float8x8 s_acc[4];
                    for (uint i = 0u; i < nt; ++i) s_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    for (uint jj = 0u; jj < n_pad; jj += 8u) {
                        simdgroup_float8x8 bf;
                        simdgroup_load(bf, sS + jj * 132u + col, 132u);
                        for (uint i = 0u; i < nt; ++i) {
                            simdgroup_float8x8 af;
                            simdgroup_load(af, sGram + (i * 8u) * 36u + jj, 36u);
                            simdgroup_multiply_accumulate(s_acc[i], af, bf, s_acc[i]);
                        }
                    }
                    for (uint i = 0u; i < nt; ++i) {
                        simdgroup_store(s_acc[i], sS + (i * 8u) * 132u + col, 132u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float step = lr * sqrt(max(1.0f, float(R) / float(C)));
        const float keep = 1.0f - lr * weight_decay;
        for (uint e = lid; e < count; e += tg) {
            uint row = e / C, col = e % C;
            uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                              : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
            uint si = wide ? row : col;
            uint sk = wide ? col : row;
            float w = weights[idx] * keep - step * (scales ? scales[col] : 1.0f) * sS[si * 132u + sk];
            weights[idx] = w;
            if (has_f16 == 1u) weights_f16[idx] = half(w);
            else if (has_f16 == 2u) ((device bfloat*)weights_f16)[idx] = bfloat(w);
        }
        return;
    }

    // Tensor-core simdgroup_float8x8 Newton-Schulz fast path for H=64..128 (and m <= 512):
    // - n <= 64 keeps Gram & Poly [64, 68] in Threadgroup SRAM (0 B extra SRAM: aliases sBuf[0..4351]) with 2x4
    //   register-blocked MMA on L2-resident x0/x1.
    // - 64 < n <= 128 tiles [n_pad, n_pad] in 64x64 quadrants on L2-resident x0/x1/gram/poly using 2x4 MMA.
    if (n <= 128u && m <= 512u) {
        const uint n_pad = (n + 7u) & ~7u;
        const uint m_pad = (m + 7u) & ~7u;
        const uint pad_total = n_pad * m_pad;
        device float* x0 = scratch + mt.x_off;
        device float* x1 = x0 + pad_total;

        float sum = 0.0f;
        for (uint idx_p = lid; idx_p < pad_total; idx_p += tg) {
            uint si = idx_p / m_pad, sk = idx_p % m_pad;
            if (si < n && sk < m) {
                uint row = wide ? si : sk;
                uint col = wide ? sk : si;
                uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                                  : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
                float g = grads[idx] * clip;
                if (zero_grads) grads[idx] = 0.0f;
                float mom = mom_coef * momentum[idx] + g;
                momentum[idx] = mom;
                float u = (g + mom_coef * mom) * (scales ? scales[col] : 1.0f);
                x0[idx_p] = u;
                sum += u * u;
            } else {
                x0[idx_p] = 0.0f;
            }
        }
        if (zero_grads && C < mt.stride) {
            const uint pad_cols = mt.stride - C;
            const uint pad_tot  = R * pad_cols;
            for (uint p_e = lid; p_e < pad_tot; p_e += tg) {
                uint row = p_e / pad_cols, col = C + (p_e % pad_cols);
                uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                                  : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
                grads[idx] = 0.0f;
            }
        }
        sdata[lid] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg >> 1u; s > 0u; s >>= 1u) {
            if (lid < s) sdata[lid] += sdata[lid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_norm = 1.0f / max(sqrt(sdata[0]), 1e-7f);
        for (uint idx_p = lid; idx_p < pad_total; idx_p += tg) {
            x0[idx_p] *= inv_norm;
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (n <= 64u) {
            threadgroup float* sGram64 = sBuf;  // [64, 68] = 4,352 floats <= 5,376 floats
            const uint nt   = n_pad >> 3;
            const uint sg_r = (sgid >> 1) * 16u;
            const uint sg_c = (sgid & 1u) * 32u;

            for (uint s = 0u; s < 5u; ++s) {
                device float* src = ((s & 1u) != 0u) ? x1 : x0;
                device float* dst = ((s & 1u) != 0u) ? x0 : x1;
                const float a = kMuonNs[3u * s], b = kMuonNs[3u * s + 1u], c = kMuonNs[3u * s + 2u];

                // 1. Gram [n_pad, n_pad] = src [n_pad, m_pad] @ src^T [m_pad, n_pad] (2x4 blocked MMA into SRAM)
                simdgroup_float8x8 g_acc[2][4];
                for (uint r = 0u; r < 2u; ++r)
                    for (uint cl = 0u; cl < 4u; ++cl)
                        g_acc[r][cl] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint kk = 0u; kk < m_pad; kk += 8u) {
                    simdgroup_float8x8 ma[2], mb[4];
                    if (sg_r + 0u < n_pad) simdgroup_load(ma[0], src + (sg_r + 0u) * m_pad + kk, m_pad);
                    if (sg_r + 8u < n_pad) simdgroup_load(ma[1], src + (sg_r + 8u) * m_pad + kk, m_pad);
                    for (uint cl = 0u; cl < 4u; ++cl) {
                        const uint gc = sg_c + cl * 8u;
                        if (gc < n_pad) simdgroup_load(mb[cl], src + gc * m_pad + kk, m_pad, 0, true);
                    }
                    for (uint r = 0u; r < 2u; ++r) {
                        if (sg_r + r * 8u < n_pad) {
                            for (uint cl = 0u; cl < 4u; ++cl) {
                                if (sg_c + cl * 8u < n_pad) {
                                    simdgroup_multiply_accumulate(g_acc[r][cl], ma[r], mb[cl], g_acc[r][cl]);
                                }
                            }
                        }
                    }
                }
                for (uint r = 0u; r < 2u; ++r) {
                    const uint gr = sg_r + r * 8u;
                    if (gr < n_pad) {
                        for (uint cl = 0u; cl < 4u; ++cl) {
                            const uint gc = sg_c + cl * 8u;
                            if (gc < n_pad) simdgroup_store(g_acc[r][cl], sGram64 + gr * 68u + gc, 68u);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 2. Poly [n_pad, n_pad] = a I + b Gram + c Gram^2 in-place in sGram64
                simdgroup_float8x8 p_acc[2][4];
                for (uint r = 0u; r < 2u; ++r)
                    for (uint cl = 0u; cl < 4u; ++cl)
                        p_acc[r][cl] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                for (uint kk = 0u; kk < n_pad; kk += 8u) {
                    simdgroup_float8x8 ma[2], mb[4];
                    if (sg_r + 0u < n_pad) simdgroup_load(ma[0], sGram64 + (sg_r + 0u) * 68u + kk, 68u);
                    if (sg_r + 8u < n_pad) simdgroup_load(ma[1], sGram64 + (sg_r + 8u) * 68u + kk, 68u);
                    for (uint cl = 0u; cl < 4u; ++cl) {
                        const uint gc = sg_c + cl * 8u;
                        if (gc < n_pad) simdgroup_load(mb[cl], sGram64 + kk * 68u + gc, 68u);
                    }
                    for (uint r = 0u; r < 2u; ++r) {
                        if (sg_r + r * 8u < n_pad) {
                            for (uint cl = 0u; cl < 4u; ++cl) {
                                if (sg_c + cl * 8u < n_pad) {
                                    simdgroup_multiply_accumulate(p_acc[r][cl], ma[r], mb[cl], p_acc[r][cl]);
                                }
                            }
                        }
                    }
                }
                float g_saved[16];
                for (uint q = 0u; q < 16u; ++q) {
                    const uint idx = lid + q * tg;
                    g_saved[q] = (idx < n_pad * n_pad) ? sGram64[(idx / n_pad) * 68u + (idx % n_pad)] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint r = 0u; r < 2u; ++r) {
                    const uint gr = sg_r + r * 8u;
                    if (gr < n_pad) {
                        for (uint cl = 0u; cl < 4u; ++cl) {
                            const uint gc = sg_c + cl * 8u;
                            if (gc < n_pad) simdgroup_store(p_acc[r][cl], sGram64 + gr * 68u + gc, 68u);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint q = 0u; q < 16u; ++q) {
                    const uint idx = lid + q * tg;
                    if (idx < n_pad * n_pad) {
                        uint i = idx / n_pad, j = idx % n_pad;
                        uint off = i * 68u + j;
                        sGram64[off] = (i < n && j < n)
                                           ? (c * sGram64[off] + b * g_saved[q] + ((i == j) ? a : 0.0f))
                                           : 0.0f;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 3. dst [n_pad, m_pad] = Poly [n_pad, n_pad] @ src [n_pad, m_pad] by 8-col strips
                for (uint k0 = 0u; k0 < m_pad; k0 += 64u) {
                    const uint col = k0 + sgid * 8u;
                    if (col < m_pad) {
                        simdgroup_float8x8 s_acc[8];
                        for (uint i = 0u; i < nt; ++i) s_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        for (uint jj = 0u; jj < n_pad; jj += 8u) {
                            simdgroup_float8x8 bf;
                            simdgroup_load(bf, src + jj * m_pad + col, m_pad);
                            for (uint i = 0u; i < nt; ++i) {
                                simdgroup_float8x8 af;
                                simdgroup_load(af, sGram64 + (i * 8u) * 68u + jj, 68u);
                                simdgroup_multiply_accumulate(s_acc[i], af, bf, s_acc[i]);
                            }
                        }
                        for (uint i = 0u; i < nt; ++i) {
                            simdgroup_store(s_acc[i], dst + (i * 8u) * m_pad + col, m_pad);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        } else {
            device float* gram = scratch + mt.a_off;
            device float* poly = scratch + mt.m_off;
            for (uint s = 0u; s < 5u; ++s) {
                device float* src = ((s & 1u) != 0u) ? x1 : x0;
                device float* dst = ((s & 1u) != 0u) ? x0 : x1;
                const float a = kMuonNs[3u * s], b = kMuonNs[3u * s + 1u], c = kMuonNs[3u * s + 2u];

                for (uint qr = 0u; qr < n_pad; qr += 64u) {
                    for (uint qc = 0u; qc < n_pad; qc += 64u) {
                        const uint sg_r = qr + (sgid >> 1) * 16u;
                        const uint sg_c = qc + (sgid & 1u) * 32u;
                        simdgroup_float8x8 g_acc[2][4];
                        for (uint r = 0u; r < 2u; ++r)
                            for (uint cl = 0u; cl < 4u; ++cl)
                                g_acc[r][cl] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        for (uint kk = 0u; kk < m_pad; kk += 8u) {
                            simdgroup_float8x8 ma[2], mb[4];
                            if (sg_r + 0u < n_pad) simdgroup_load(ma[0], src + (sg_r + 0u) * m_pad + kk, m_pad);
                            if (sg_r + 8u < n_pad) simdgroup_load(ma[1], src + (sg_r + 8u) * m_pad + kk, m_pad);
                            for (uint cl = 0u; cl < 4u; ++cl) {
                                const uint gc = sg_c + cl * 8u;
                                if (gc < n_pad) simdgroup_load(mb[cl], src + gc * m_pad + kk, m_pad, 0, true);
                            }
                            for (uint r = 0u; r < 2u; ++r) {
                                if (sg_r + r * 8u < n_pad) {
                                    for (uint cl = 0u; cl < 4u; ++cl) {
                                        if (sg_c + cl * 8u < n_pad) {
                                            simdgroup_multiply_accumulate(g_acc[r][cl], ma[r], mb[cl], g_acc[r][cl]);
                                        }
                                    }
                                }
                            }
                        }
                        for (uint r = 0u; r < 2u; ++r) {
                            const uint gr = sg_r + r * 8u;
                            if (gr < n_pad) {
                                for (uint cl = 0u; cl < 4u; ++cl) {
                                    const uint gc = sg_c + cl * 8u;
                                    if (gc < n_pad) simdgroup_store(g_acc[r][cl], gram + gr * n_pad + gc, n_pad);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (uint qr = 0u; qr < n_pad; qr += 64u) {
                    for (uint qc = 0u; qc < n_pad; qc += 64u) {
                        const uint sg_r = qr + (sgid >> 1) * 16u;
                        const uint sg_c = qc + (sgid & 1u) * 32u;
                        simdgroup_float8x8 p_acc[2][4];
                        for (uint r = 0u; r < 2u; ++r)
                            for (uint cl = 0u; cl < 4u; ++cl)
                                p_acc[r][cl] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                        for (uint kk = 0u; kk < n_pad; kk += 8u) {
                            simdgroup_float8x8 ma[2], mb[4];
                            if (sg_r + 0u < n_pad) simdgroup_load(ma[0], gram + (sg_r + 0u) * n_pad + kk, n_pad);
                            if (sg_r + 8u < n_pad) simdgroup_load(ma[1], gram + (sg_r + 8u) * n_pad + kk, n_pad);
                            for (uint cl = 0u; cl < 4u; ++cl) {
                                const uint gc = sg_c + cl * 8u;
                                if (gc < n_pad) simdgroup_load(mb[cl], gram + kk * n_pad + gc, n_pad);
                            }
                            for (uint r = 0u; r < 2u; ++r) {
                                if (sg_r + r * 8u < n_pad) {
                                    for (uint cl = 0u; cl < 4u; ++cl) {
                                        if (sg_c + cl * 8u < n_pad) {
                                            simdgroup_multiply_accumulate(p_acc[r][cl], ma[r], mb[cl], p_acc[r][cl]);
                                        }
                                    }
                                }
                            }
                        }
                        for (uint r = 0u; r < 2u; ++r) {
                            const uint gr = sg_r + r * 8u;
                            if (gr < n_pad) {
                                for (uint cl = 0u; cl < 4u; ++cl) {
                                    const uint gc = sg_c + cl * 8u;
                                    if (gc < n_pad) simdgroup_store(p_acc[r][cl], poly + gr * n_pad + gc, n_pad);
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (uint idx = lid; idx < n_pad * n_pad; idx += tg) {
                    uint i = idx / n_pad, j = idx % n_pad;
                    poly[idx] = (i < n && j < n) ? (c * poly[idx] + b * gram[idx] + ((i == j) ? a : 0.0f)) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (uint r0 = 0u; r0 < n_pad; r0 += 64u) {
                    const uint nt_chunk = min(8u, (n_pad - r0) >> 3);
                    for (uint k0 = 0u; k0 < m_pad; k0 += 64u) {
                        const uint col = k0 + sgid * 8u;
                        if (col < m_pad) {
                            simdgroup_float8x8 s_acc[8];
                            for (uint i = 0u; i < nt_chunk; ++i)
                                s_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                            for (uint jj = 0u; jj < n_pad; jj += 8u) {
                                simdgroup_float8x8 bf;
                                simdgroup_load(bf, src + jj * m_pad + col, m_pad);
                                for (uint i = 0u; i < nt_chunk; ++i) {
                                    simdgroup_float8x8 af;
                                    simdgroup_load(af, poly + (r0 + i * 8u) * n_pad + jj, n_pad);
                                    simdgroup_multiply_accumulate(s_acc[i], af, bf, s_acc[i]);
                                }
                            }
                            for (uint i = 0u; i < nt_chunk; ++i) {
                                simdgroup_store(s_acc[i], dst + (r0 + i * 8u) * m_pad + col, m_pad);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);
            }
        }

        const float step = lr * sqrt(max(1.0f, float(R) / float(C)));
        const float keep = 1.0f - lr * weight_decay;
        for (uint e = lid; e < count; e += tg) {
            uint row = e / C, col = e % C;
            uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                              : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
            uint si = wide ? row : col;
            uint sk = wide ? col : row;
            float w = weights[idx] * keep - step * (scales ? scales[col] : 1.0f) * x1[si * m_pad + sk];
            weights[idx] = w;
            if (has_f16 == 1u) weights_f16[idx] = half(w);
            else if (has_f16 == 2u) ((device bfloat*)weights_f16)[idx] = bfloat(w);
        }
        return;
    }

    device float* x0   = scratch + mt.x_off;
    device float* x1   = x0 + count;
    device float* gram = scratch + mt.a_off;
    device float* poly = scratch + mt.m_off;

    float sum = 0.0f;
    for (uint e = lid; e < count; e += tg) {
        uint idx = muon_index(mt, e);
        float g = grads[idx] * clip;
        if (zero_grads) grads[idx] = 0.0f;
        float m = mom_coef * momentum[idx] + g;
        momentum[idx] = m;
        float u = (g + mom_coef * m) * (scales ? scales[e % C] : 1.0f);
        x0[e] = u;
        sum += u * u;
    }
    if (zero_grads && C < mt.stride) {
        const uint pad_cols = mt.stride - C;
        const uint pad_tot  = R * pad_cols;
        for (uint p_e = lid; p_e < pad_tot; p_e += tg) {
            uint row = p_e / pad_cols, col = C + (p_e % pad_cols);
            uint idx = (row < mt.seg_rows[0]) ? mt.seg_off[0] + row * mt.stride + col
                                              : mt.seg_off[1] + (row - mt.seg_rows[0]) * mt.stride + col;
            grads[idx] = 0.0f;
        }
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

    const float step = lr * sqrt(max(1.0f, float(R) / float(C)));
    const float keep = 1.0f - lr * weight_decay;
    for (uint e = lid; e < count; e += tg) {
        uint idx = muon_index(mt, e);
        float w = weights[idx] * keep - step * (scales ? scales[e % C] : 1.0f) * x1[e];
        weights[idx] = w;
        if (has_f16 == 1u) weights_f16[idx] = half(w);
        else if (has_f16 == 2u) ((device bfloat*)weights_f16)[idx] = bfloat(w);
    }
}

kernel void muon_step(
    device float*         weights      [[buffer(0)]],
    device half*          weights_f16  [[buffer(1)]],
    device const float*   grads        [[buffer(2)]],
    device float*         momentum     [[buffer(3)]],
    device const float*   partial_norm [[buffer(4)]],
    device float*         scratch      [[buffer(5)]],
    device const MuonMat* mats         [[buffer(6)]],
    constant MuonParams&  p            [[buffer(7)]],
    uint gid  [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float sBuf[5376];
    muon_matrix_body(weights, weights_f16, (device float*)grads, momentum, partial_norm, scratch,
                     mats[gid], p.has_f16, p.lr, p.momentum, p.weight_decay, p.max_grad_norm,
                     false, nullptr, sBuf, sgid, lid);
}

// Single-dispatch fused Muon + AdamW step: TGs 0..num_mats-1 run Newton-Schulz on Muon matrices (zeroing their own
// disjoint matrix + row-padding gradients), while TG num_mats concurrently updates all non-Muon parameters on an idle
// M4 GPU core with zero inter-kernel barrier!
kernel void muon_and_adamw_step(
    device float*             weights      [[buffer(0)]],
    device half*              weights_f16  [[buffer(1)]],
    device float*             grads        [[buffer(2)]],
    device float*             opt_m        [[buffer(3)]],
    device float*             opt_v        [[buffer(4)]],
    device const float*       partial_norm [[buffer(5)]],
    device PpoMetricsBuf*     metrics      [[buffer(6)]],
    device float*             scratch      [[buffer(7)]],
    device const MuonMat*     mats         [[buffer(8)]],
    device const uchar*       mask         [[buffer(9)]],
    constant AdamWParams&     ap           [[buffer(10)]],
    constant MuonFusedParams& mp           [[buffer(11)]],
    device const float*       input_gain   [[buffer(12)]],
    uint gid  [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_position_in_threadgroup]]
) {
    threadgroup float sBuf[5376];
    if (gid < mp.num_mats) {
        muon_matrix_body(weights, weights_f16, grads, opt_m, partial_norm, scratch,
                         mats[gid], mp.has_f16, mp.muon_lr, mp.momentum, ap.weight_decay, ap.max_grad_norm,
                         true, gid == 0u ? input_gain : nullptr, sBuf, sgid, lid);
        return;
    }
    float grad_norm;
    const float clip = clip_scale_of(partial_norm, sBuf, lid, ap.max_grad_norm, grad_norm);
    if (gid == mp.num_mats && lid == 0u) metrics->grad_norm = grad_norm;

    const uint adam_tg  = gid - mp.num_mats;
    const uint num_atgs = 2u;  // 2 TGs cover all ~16K params in <= 33 loop steps on idle GPU cores 6..7!
    for (uint idx = adam_tg * 256u + lid; idx < ap.total_params; idx += num_atgs * 256u) {
        const uchar mk = mask[idx];
        if (mk == 1u) continue;
        const float eff_lr = (mk == 2u) ? (ap.lr * 0.35355339f) : ap.lr;
        float g = grads[idx] * clip;
        float m = ap.beta1 * opt_m[idx] + (1.0f - ap.beta1) * g;
        float v = ap.beta2 * opt_v[idx] + (1.0f - ap.beta2) * g * g;
        opt_m[idx] = m;
        opt_v[idx] = v;
        float w = weights[idx];
        w = w * (1.0f - eff_lr * ap.weight_decay) - eff_lr * (m * ap.bc1_inv) / (sqrt(v * ap.bc2_inv) + ap.eps);
        weights[idx] = w;
        if (mp.has_f16 == 1u) weights_f16[idx] = half(w);
        else if (mp.has_f16 == 2u) ((device bfloat*)weights_f16)[idx] = bfloat(w);
        grads[idx] = 0.0f;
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
    const uchar mk = mask[idx];
    if (mk == 1u) {
        grads[idx] = 0.0f;
        return;
    }
    const float eff_lr = (mk == 2u) ? (p.lr * 0.35355339f) : p.lr;
    float g = grads[idx] * clip;
    float m = p.beta1 * opt_m[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * opt_v[idx] + (1.0f - p.beta2) * g * g;
    opt_m[idx] = m;
    opt_v[idx] = v;
    float w = weights[idx];
    w = w * (1.0f - eff_lr * p.weight_decay) - eff_lr * (m * p.bc1_inv) / (sqrt(v * p.bc2_inv) + p.eps);
    weights[idx] = w;
    if (mp.has_f16 == 1u) weights_f16[idx] = half(w);
    else if (mp.has_f16 == 2u) ((device bfloat*)weights_f16)[idx] = bfloat(w);
    grads[idx] = 0.0f;
}
