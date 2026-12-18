// Fused kernels of the v2 speed work (bench/v2/PLAN.md, Phase 2). They live in their own library so that adding
// one cannot change how the compiler builds an existing kernel of puffernet.metal or ppo.metal.
#include "common.h"

using namespace metal;

static inline float2 fz_sigmoid2(float2 x) {
    return 1.0f / (1.0f + exp(-x));
}

// ============================================================================
// MinGRU rollout body, hidden size 32: encoder and every MinGRU + highway layer for 64 envs per threadgroup, in
// one dispatch. The layer inputs stay in threadgroup memory; only the recurrent state and the last layer's
// output go to device memory. It replaces 1 + 2 * layers dispatches of 4,096 rows each, whose cost was the
// dispatches themselves, not their arithmetic.
//
// The arithmetic repeats the unfused kernels step for step (sgm_64x64_bias_silu_f16, sgm_64x64_linear_f16,
// mingru_highway_step_fwd_f16): the same 8-wide accumulation order, the projection rounded to half before the
// bias is added, the same rounding of the state and the output.
//
// Threadgroup: 256 threads, 8 simdgroups. Simdgroup s owns envs m0 + 8s .. m0 + 8s + 7 and every column.
// Threadgroup memory, 11,520 bytes:
//   sX [64][36] half   the layer input, updated in place
//   sW [96][36] half   the layer's weights; for the encoder it holds an obs block [64][36] and a weight block
//                      [32][36]
// ============================================================================
kernel void mingru_fused_rollout_h32_f16(
    device const half*          obs         [[buffer(0)]],
    device const half*          weights_f16 [[buffer(1)]],
    device const float*         weights_f32 [[buffer(2)]],
    device const float*         done        [[buffer(3)]],
    device const half*          h_prev      [[buffer(4)]],
    device half*                h_new       [[buffer(5)]],
    device half*                x_out       [[buffer(6)]],
    constant FusedMinGRUParams& fp          [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint B  = fp.B;
    const uint m0 = tgid * 64u;
    if (m0 >= B) return;

    // This thread's place in an 8x8 accumulator: row fr_r, columns fr_c and fr_c + 1.
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row  = sgid * 8u + fr_r;
    const uint b    = m0 + row;

    threadgroup float4 sBuf4[720];
    threadgroup half*  sX  = (threadgroup half*)sBuf4;
    threadgroup half*  sW  = (threadgroup half*)(sBuf4 + 288);
    threadgroup half*  sWe = sW + 64u * 36u;

    simdgroup_float8x8 acc[12];

    // 1. Encoder: sX[64, 32] = SiLU(obs[m0 .. m0 + 63, :] @ W_enc^T + b_enc)
    {
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const half* W_enc = weights_f16 + fp.w_enc_off;
        const uint K = fp.K;
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r  = idx >> 3;
                const uint gc = k0 + (idx & 7u) * 4u;
                const uint gr = m0 + r;
                *(threadgroup half4*)(sW + r * 36u + (idx & 7u) * 4u) =
                    (gr < B && gc < K) ? *(device const half4*)(obs + (size_t)gr * K + gc) : half4(0.0h);
            }
            {
                const uint r  = lid >> 3;
                const uint gc = k0 + (lid & 7u) * 4u;
                *(threadgroup half4*)(sWe + r * 36u + (lid & 7u) * 4u) =
                    (gc < K) ? *(device const half4*)(W_enc + (size_t)r * K + gc) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_end = min(32u, K - k0);
            for (uint kk = 0u; kk < k_end; kk += 8u) {
                simdgroup_half8x8 af, bf[4];
                simdgroup_load(af, sW + (sgid * 8u) * 36u + kk, 36u);
                for (uint j = 0u; j < 4u; ++j) simdgroup_load(bf[j], sWe + (j * 8u) * 36u + kk, 36u, 0, true);
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device const float* b_enc = weights_f32 + fp.b_enc_off;
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c = j * 8u + fr_c;
            const float2 u = reinterpret_cast<thread float2&>(acc[j].thread_elements()) + float2(b_enc[c], b_enc[c + 1u]);
            *(threadgroup half2*)(sX + row * 36u + c) = half2(u * fz_sigmoid2(u));
        }
    }

    // 2. MinGRU + highway layers. proj[64, 96] = sX @ W_blk^T stays in the accumulators.
    const bool is_done = (b < B) && (done[b] != 0.0f);
    for (uint l = 0u; l < fp.num_layers; ++l) {
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_blk = weights_f16 + fp.w_blk_off[l];
        for (uint idx = lid; idx < 768u; idx += 256u) {
            *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
                *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the weights, and the last layer's writes to sX

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, sW + (j * 8u) * 36u + kk, 36u, 0, true);
                simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every read of sX and sW is done

        device const float* b_blk = weights_f32 + fp.b_blk_off[l];
        const size_t h_base = (size_t)l * fp.h_layer_stride + (size_t)b * 32u;
        const bool   last   = (l + 1u == fp.num_layers);
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = j * 8u + fr_c;
            const float2 pz = float2(half2(reinterpret_cast<thread float2&>(acc[j].thread_elements())));
            const float2 ph = float2(half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements())));
            const float2 pg = float2(half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements())));
            const float2 z       = fz_sigmoid2(pz + float2(b_blk[c], b_blk[c + 1u]));
            const float2 h_tilde = tanh(ph + float2(b_blk[32u + c], b_blk[33u + c]));
            const float2 g       = fz_sigmoid2(pg + float2(b_blk[64u + c], b_blk[65u + c]));
            float2 h_in = float2(0.0f);
            if (b < B && !is_done) h_in = float2(*(device const half2*)(h_prev + h_base + c));
            const float2 h_val = (1.0f - z) * h_in + z * h_tilde;
            const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
            const half2  x_new = half2(g * h_val + (1.0f - g) * x_old);
            *(threadgroup half2*)(sX + row * 36u + c) = x_new;
            if (b < B) {
                *(device half2*)(h_new + h_base + c) = half2(h_val);
                if (last) *(device half2*)(x_out + (size_t)b * 32u + c) = x_new;
            }
        }
    }
}
