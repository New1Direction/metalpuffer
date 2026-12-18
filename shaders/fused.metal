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

// ============================================================================
// MinGRU training forward up to the heads, hidden size 32: encoder, and every layer's projection, scan over time
// and highway mix, for 64 rows per threadgroup, in one dispatch. A threadgroup holds 64 / T whole sequences
// (T = 8, 16, 32 or 64 steps), so the scan over time stays inside it.
//
// It writes what the backward pass reads (encoder pre-activation, every layer's input, projection and state)
// and never reads them back: the layer inputs stay in threadgroup memory and the projections in registers.
//
// The arithmetic repeats the unfused kernels step for step (sgm_64x64_bias_silu_f16, sgm_64x64_linear_f16,
// mingru_highway_scan_fwd_f16), including the state carried over time in fp32, and every tensor comes out bit for
// bit the same. The scan is what makes that delicate: its loop over time must hold the same statements as the
// unfused kernel's, the sigmoid and the tanh included. With the gates computed ahead of the loop, or with the
// loop unrolled, the state update is compiled with different rounding and about 1 state in 8,000 lands one
// half-float step away.
//
// Rows are time-major in device memory (row = t * MB + b). In the threadgroup, row = sequence * T + t. Each thread
// adds the biases to its own row's projection. Then one thread per sequence and pair of columns walks the T
// steps, reading those sums from threadgroup memory and leaving the state there for the row's threads to mix and
// store.
// Threadgroup memory, 28,160 bytes: sX [64][36] half, sW [96][36] half (as in the rollout kernel), sU [64][32]
// float (the update gate before its sigmoid, then the state), sC [64][32] float (the candidate state before its
// tanh), sDone [64] uint.
// ============================================================================
kernel void mingru_fused_train_fwd_h32_f16(
    device half*                  act         [[buffer(0)]],
    device const half*            weights_f16 [[buffer(1)]],
    device const float*           weights_f32 [[buffer(2)]],
    device const float*           dones       [[buffer(3)]],
    constant FusedTrainFwdParams& fp          [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB  = fp.MB, T = fp.T;
    const uint cps = T >> 3;      // 8-step chunks per sequence
    const uint spt = 64u / T;     // sequences per threadgroup
    const uint b0  = tgid * spt;
    if (b0 >= MB) return;

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row  = sgid * 8u + fr_r;          // this thread's row of the threadgroup's 64
    const uint seq  = sgid / cps;                // its sequence within the threadgroup
    const uint chunk = sgid % cps;               // its 8-step chunk of that sequence
    const uint b    = b0 + seq;
    const bool live = b < MB;
    const size_t gr = (size_t)(chunk * 8u + fr_r) * MB + b;   // its row in device memory

    threadgroup float4 sBuf4[1760];
    threadgroup half*  sX    = (threadgroup half*)sBuf4;
    threadgroup half*  sW    = (threadgroup half*)(sBuf4 + 288);
    threadgroup half*  sWe   = sW + 64u * 36u;
    threadgroup float* sU    = (threadgroup float*)(sBuf4 + 720);
    threadgroup float* sC    = (threadgroup float*)(sBuf4 + 1232);
    threadgroup uint*  sDone = (threadgroup uint*)(sBuf4 + 1744);

    simdgroup_float8x8 acc[12];

    // 1. Encoder: sX[64, 32] = SiLU(obs rows @ W_enc^T + b_enc); the pre-activation and the output go to device.
    {
        for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const half* obs   = act + fp.obs_off;
        device const half* W_enc = weights_f16 + fp.w_enc_off;
        const uint K = fp.K;
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = lid; idx < 512u; idx += 256u) {
                const uint r   = idx >> 3;
                const uint gc  = k0 + (idx & 7u) * 4u;
                const uint rb  = b0 + r / T;
                const size_t g = (size_t)(r % T) * MB + rb;
                *(threadgroup half4*)(sW + r * 36u + (idx & 7u) * 4u) =
                    (rb < MB && gc < K) ? *(device const half4*)(obs + g * K + gc) : half4(0.0h);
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
        device half* enc_u = act + fp.enc_u_off;
        device half* x0    = act + fp.x_off[0];
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c   = j * 8u + fr_c;
            const float2 raw = reinterpret_cast<thread float2&>(acc[j].thread_elements());
            const float2 u   = raw + float2(b_enc[c], b_enc[c + 1u]);
            const half2  x   = half2(u * fz_sigmoid2(u));
            *(threadgroup half2*)(sX + row * 36u + c) = x;
            if (live) {
                *(device half2*)(enc_u + gr * 32u + c) = half2(raw);
                *(device half2*)(x0 + gr * 32u + c)    = x;
            }
        }
    }

    // 2. MinGRU + highway layers.
    const bool is_done = live && (dones[gr] != 0.0f);
    if (fr_c == 0u) sDone[row] = is_done ? 1u : 0u;  // one thread per row; read after the barriers below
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

        // This thread's row: the projection rounded to half as the device copy is, plus the biases.
        device const float* b_blk = weights_f32 + fp.b_blk_off[l];
        device half* proj = act + fp.proj_off[l];
        float2 g[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint  c  = j * 8u + fr_c;
            const half2 pz = half2(reinterpret_cast<thread float2&>(acc[j].thread_elements()));
            const half2 ph = half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements()));
            const half2 pg = half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements()));
            if (live) {
                *(device half2*)(proj + gr * 96u + c)       = pz;
                *(device half2*)(proj + gr * 96u + 32u + c) = ph;
                *(device half2*)(proj + gr * 96u + 64u + c) = pg;
            }
            *(threadgroup float2*)(sU + row * 32u + c) = float2(pz) + float2(b_blk[c], b_blk[c + 1u]);
            *(threadgroup float2*)(sC + row * 32u + c) = float2(ph) + float2(b_blk[32u + c], b_blk[33u + c]);
            g[j] = fz_sigmoid2(float2(pg) + float2(b_blk[64u + c], b_blk[65u + c]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every row's sums are in sU and sC

        // The scan over time: thread `lid` takes sequence lid / 16 and columns 2 * (lid % 16) and the next.
        if (lid < spt * 16u) {
            const uint scan_seq = lid >> 4;
            const uint scan_c   = (lid & 15u) << 1;
            const uint scan_b   = b0 + scan_seq;
            if (scan_b < MB) {
                float2 h_state = float2(*(device const half2*)(act + fp.h0_off[l] + (size_t)scan_b * 32u + scan_c));
                for (uint t = 0u; t < T; ++t) {
                    const uint   at      = (scan_seq * T + t) * 32u + scan_c;
                    const float2 h_in    = (sDone[scan_seq * T + t] != 0u) ? float2(0.0f) : h_state;
                    const float2 z       = fz_sigmoid2(*(threadgroup float2*)(sU + at));
                    const float2 h_tilde = tanh(*(threadgroup float2*)(sC + at));
                    h_state = (1.0f - z) * h_in + z * h_tilde;
                    *(threadgroup float2*)(sU + at) = h_state;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every row's state is in sU

        device half* mg    = act + fp.mg_off[l];
        device half* x_out = act + fp.x_off[l + 1u];
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c     = j * 8u + fr_c;
            const float2 h     = *(threadgroup float2*)(sU + row * 32u + c);
            const float2 x_old = float2(*(threadgroup half2*)(sX + row * 36u + c));
            const half2  x_new = half2(g[j] * h + (1.0f - g[j]) * x_old);
            *(threadgroup half2*)(sX + row * 36u + c) = x_new;
            if (live) {
                *(device half2*)(mg + gr * 32u + c)    = half2(h);
                *(device half2*)(x_out + gr * 32u + c) = x_new;
            }
        }
    }
}
