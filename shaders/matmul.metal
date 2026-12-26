// The 64 x 64 half-precision matrix kernels of puffernet.metal with a fixed, unrolled inner loop whenever 32 inner columns are
// left, which is nearly always. Same tiles and same order of additions, so the same bits. The forward product also uses
// 32 x 16 blocks per SIMD group and lets each SIMD group store its own block.
#include "common.h"

kernel void sgm_64x64_linear_fixed_f16(
    device const half*        A    [[buffer(0)]],
    device const half*        B    [[buffer(1)]],
    device const float*       bias [[buffer(2)]],
    device half*              C    [[buffer(3)]],
    constant SgmLinearParams& p    [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lid  [[thread_index_in_threadgroup]]
) {
    const uint M = p.M, N = p.N, K = p.K, add_b = p.add_bias;
    const uint m0 = tgid.y * 64u, n0 = tgid.x * 64u;
    if (m0 >= M || n0 >= N) return;
    const uint row0 = (sgid / 4u) * 32u, col0 = (sgid % 4u) * 16u;
    threadgroup half sA[64u * 36u];
    threadgroup half sB[64u * 36u];
    threadgroup float mine_all[8u * 128u];
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        for (uint idx = lid; idx < 512u; idx += 256u) {
            const uint r = idx >> 3, c = (idx & 7u) * 4u, gr = m0 + r, gc = k0 + c;
            *(threadgroup half4*)(sA + r * 36u + c) = (gr < M && gc < K) ? *(device const half4*)(A + (size_t)gr * K + gc) : half4(0.0h);
        }
        for (uint idx = lid; idx < 512u; idx += 256u) {
            const uint r = idx >> 3, c = (idx & 7u) * 4u, br = n0 + r, gc = k0 + c;
            *(threadgroup half4*)(sB + r * 36u + c) = (br < N && gc < K) ? *(device const half4*)(B + (size_t)br * K + gc) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k_end = min(32u, K - k0);
        if (k_end == 32u) {
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af[4], bf[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(af[i], sA + (row0 + i * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], sB + (col0 + j * 8u) * 36u + kk, 36u, 0, true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        } else {
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[4], bf[2];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(af[i], sA + (row0 + i * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(bf[j], sB + (col0 + j * 8u) * 36u + kk, 36u, 0, true);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* mine = mine_all + sgid * 128u;
    const uint lane = lid & 31u;
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) simdgroup_store(acc[i][j], mine + j * 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 32u; e += 32u) {
            const uint gr = m0 + row0 + i * 8u + e / 4u, gc = n0 + col0 + (e % 4u) * 4u;
            if (gr < M && gc < N) {
                float4 v = *(threadgroup float4*)(mine + e * 4u);
                if (add_b != 0u) v += *(device const float4*)(bias + gc);
                *(device half4*)(C + (size_t)gr * N + gc) = half4(v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sgm_64x64_bias_silu_fixed_f16(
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
        if (k_end == 32u) {
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sB + (sg_n * 32u + j * 8u) * 36u + kk, 36u, 0, true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        } else {
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sB + (sg_n * 32u + j * 8u) * 36u + kk, 36u, 0, true);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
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

kernel void sgm_64x64_dx_fixed_f16(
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
        if (k_end == 32u) {
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sB + kk * 68u + (sg_n * 32u + j * 8u), 68u);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        } else {
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            for (uint i = 0u; i < 2u; ++i) simdgroup_load(af[i], sA + (sg_m * 16u + i * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sB + kk * 68u + (sg_n * 32u + j * 8u), 68u);
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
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

kernel void sgm_64x64_dw_db_fixed_f16(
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
        if (k_end == 32u) {
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sA + kk * 68u + (sg_m * 16u + i * 8u), 68u, 0, true);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf[j], sB + kk * 68u + (sg_n * 32u + j * 8u), 68u, 0, false);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        } else {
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
