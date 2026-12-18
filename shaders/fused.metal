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
// With fp.gather set (--fused-gather) it also does the minibatch's gather of observations: each row's observation
// comes from the rollout's storage, through `perm`, and the copy goes to the minibatch's observation tensor for
// the encoder's backward pass. The values are the ones gather_minibatch_obs_f16 would have copied.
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
    device const half*            obs_src     [[buffer(5)]],
    device const uint*            perm        [[buffer(6)]],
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
        device half*       obs   = act + fp.obs_off;
        device const half* W_enc = weights_f16 + fp.w_enc_off;
        const uint K = fp.K;
        // Each thread brings two blocks of 4 values per group of 32 columns: rows lid / 8 and lid / 8 + 32. Where
        // those rows are, in the minibatch's tensor and (--fused-gather) in the rollout's storage, is fixed here.
        const bool gather = fp.gather != 0u;
        size_t at[2], from[2];
        bool   in_mb[2];
        for (uint i = 0u; i < 2u; ++i) {
            const uint r  = (lid >> 3) + i * 32u;
            const uint rb = b0 + r / T;
            in_mb[i] = rb < MB;
            at[i]    = ((size_t)(r % T) * MB + rb) * K;
            from[i]  = (gather && in_mb[i]) ? ((size_t)(r % T) * fp.src_envs + perm[rb]) * K : 0u;
        }
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            const uint gc = k0 + (lid & 7u) * 4u;
            // Both loads before either store: a store to device memory between them would make the second wait.
            half4 v[2];
            for (uint i = 0u; i < 2u; ++i) {
                v[i] = half4(0.0h);
                if (in_mb[i] && gc < K) {
                    v[i] = gather ? *(device const half4*)(obs_src + from[i] + gc) : *(device const half4*)(obs + at[i] + gc);
                }
            }
            for (uint i = 0u; i < 2u; ++i) {
                if (gather && in_mb[i] && gc < K) *(device half4*)(obs + at[i] + gc) = v[i];
                *(threadgroup half4*)(sW + ((lid >> 3) + i * 32u) * 36u + (lid & 7u) * 4u) = v[i];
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

// The lane of a simdgroup that holds row r (0..7) and column pair p (0..3) of an 8x8 accumulator: the inverse of
// the fr_r / fr_c mapping the kernels here use.
static inline ushort fz_lane_of(uint r, uint p) {
    return (ushort)(((r & 4u) << 2) | ((p & 2u) << 2) | ((r & 3u) << 1) | (p & 1u));
}

// ============================================================================
// MinGRU training backward, hidden size 32: one layer's scan over time, the gradient of its input, and its weight
// and bias gradients, in one dispatch. The unfused path takes four kernels for this and writes the gate gradients
// [N, 96] to device memory for two of them to read back; here they stay in threadgroup memory.
//
// A threadgroup walks `tiles_per_group` tiles of 64 rows, each 64 / T whole sequences laid out as in the training
// forward (a simdgroup owns 8 consecutive steps of one sequence). Its weight and bias gradient sums over all its
// tiles are one partial, and sgm_splitk_dw_reduce adds the partials.
//
// The result is not bit for bit the unfused kernels', for two reasons:
//   - The scan. The gradient carried back through time passes step t as carry -> (dfx + carry) * (1 - z) * keep,
//     an affine map. The unfused kernel applies the maps one after another. Here a simdgroup composes the maps of
//     its 8 steps in three rounds of lane shuffles, and the chunks of a sequence pass their maps through sMap.
//   - The sums. The weight and bias gradients add the same terms in a different order.
// Everything else follows the unfused kernels: values are rounded to half where they round them (the gate
// gradients, the highway's share of the input gradient, the output), and the bias gradient sums the gate
// gradients before that rounding, as the unfused scan does.
//
// Threadgroup memory, 26,368 bytes: sDP [64][100] half (the tile's gate gradients), sX [64][36] half (the layer's
// input), sW [96][36] half (its weights), sMap [8][16] float4 (each chunk's map, for each pair of columns). At the
// end the whole of it is sSum [64][96] float, for the bias gradient's sum over the tile's rows.
// ============================================================================
kernel void mingru_fused_train_bwd_h32_f16(
    device half*                  act         [[buffer(0)]],
    device const half*            weights_f16 [[buffer(1)]],
    device const float*           weights_f32 [[buffer(2)]],
    device const float*           dones       [[buffer(3)]],
    constant FusedTrainBwdParams& fp          [[buffer(4)]],
    device float*                 d_h0        [[buffer(5)]],
    device float*                 dw_part     [[buffer(6)]],
    device float*                 db_part     [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint MB  = fp.MB, T = fp.T;
    const uint cps = T >> 3;      // 8-step chunks per sequence
    const uint spt = 64u / T;     // sequences per tile

    const uint fq    = lane >> 2;
    const uint fr_r  = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c  = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row   = sgid * 8u + fr_r;     // this thread's row of the tile's 64
    const uint seq   = sgid / cps;           // its sequence within the tile
    const uint chunk = sgid % cps;           // its 8-step chunk of that sequence
    const uint t     = chunk * 8u + fr_r;    // its step
    const uint nb    = sgid & 3u;            // weight gradient: this simdgroup's block of 8 input columns
    const uint mh    = (sgid >> 2) * 6u;     // and the first of its 6 blocks of 8 gate rows
    const ushort opaque_zero = (ushort)(fp.T >> 30);  // 0, but not to the compiler: see skip_bits below

    threadgroup float4  sBuf4[1648];
    threadgroup half*   sDP  = (threadgroup half*)sBuf4;
    threadgroup half*   sX   = (threadgroup half*)(sBuf4 + 800);
    threadgroup half*   sW   = (threadgroup half*)(sBuf4 + 1088);
    threadgroup float4* sMap = sBuf4 + 1520;

    device const half*  dy_in  = act + fp.dy_off;
    device const half*  x_in   = act + fp.x_off;
    device const half*  mg     = act + fp.mg_off;
    device const half*  proj   = act + fp.proj_off;
    device const half*  h0     = act + fp.h0_off;
    device const half*  enc_u  = act + fp.enc_u_off;
    device half*        out    = act + fp.out_off;
    device half*        d_proj = act + fp.d_proj_off;
    device const float* b_blk  = weights_f32 + fp.b_blk_off;
    device const float* b_enc  = weights_f32 + fp.b_enc_off;

    device const half* W_blk = weights_f16 + fp.w_blk_off;
    for (uint idx = lid; idx < 768u; idx += 256u) {  // read after the first tile's barriers
        *(threadgroup half4*)(sW + (idx >> 3) * 36u + (idx & 7u) * 4u) =
            *(device const half4*)(W_blk + (size_t)(idx >> 3) * 32u + (idx & 7u) * 4u);
    }

    simdgroup_float8x8 acc_w[6];
    for (uint i = 0u; i < 6u; ++i) acc_w[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float2 acc_b[12];  // this thread's row and columns over every tile: gates z, h and g, 4 pairs of columns each
    for (uint i = 0u; i < 12u; ++i) acc_b[i] = float2(0.0f);

    for (uint tile = tgid * fp.tiles_per_group; tile < (tgid + 1u) * fp.tiles_per_group; ++tile) {
        const uint b0 = tile * spt;
        if (b0 >= MB) break;
        const uint   b    = b0 + seq;
        const bool   live = b < MB;          // a row past the minibatch reads nothing and contributes zeros
        const size_t gr   = (size_t)t * MB + b;
        const float  keep = (live && dones[gr] != 0.0f) ? 0.0f : 1.0f;  // 0 where an episode ended before this step

        // 1. This thread's row: the gates, the gate gradients that do not need the scan, and the scan's maps.
        float2  base[4], carry_gain[4], kz[4], kh[4];
        // The highway's share of the input gradient, rounded to half as the unfused kernels' copy in device
        // memory is. Fast math drops the rounding of a value that stays in a register (the sum below then
        // differs by one half-float step in a quarter of the outputs), so the half's bits are kept, passed
        // through an exclusive-or with a zero the compiler cannot see.
        ushort2 skip_bits[4];
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            half2  xh = half2(0.0h);
            float2 dy_t = float2(0.0f), fx_t = float2(0.0f), h_prev = float2(0.0f);
            float2 uz = float2(0.0f), uh = float2(0.0f), ug = float2(0.0f);
            if (live) {
                dy_t   = float2(*(device const half2*)(dy_in + gr * 32u + c));
                xh     = *(device const half2*)(x_in + gr * 32u + c);
                fx_t   = float2(*(device const half2*)(mg + gr * 32u + c));
                h_prev = (t == 0u) ? float2(*(device const half2*)(h0 + (size_t)b * 32u + c))
                                   : float2(*(device const half2*)(mg + (gr - MB) * 32u + c));
                uz = float2(*(device const half2*)(proj + gr * 96u + c))       + float2(b_blk[c], b_blk[c + 1u]);
                uh = float2(*(device const half2*)(proj + gr * 96u + 32u + c)) + float2(b_blk[32u + c], b_blk[33u + c]);
                ug = float2(*(device const half2*)(proj + gr * 96u + 64u + c)) + float2(b_blk[64u + c], b_blk[65u + c]);
            }
            const float2 x_t = float2(xh);
            const float2 g   = fz_sigmoid2(ug);
            const float2 dfx = dy_t * g;
            skip_bits[j] = as_type<ushort2>(half2(dy_t * (1.0f - g))) ^ ushort2(opaque_zero);
            const float2 dg_logit = dy_t * (fx_t - x_t) * g * (1.0f - g);
            acc_b[8u + j] += dg_logit;
            const float2 h_in     = h_prev * keep;
            const float2 z        = fz_sigmoid2(uz);
            const float2 h_tilde  = tanh(uh);

            // This step's map of the carried gradient, carry -> A * carry + B, then the map of this step and
            // every later step of its chunk: three rounds, each composing with the lane 1, 2 and 4 steps on.
            float2 A = (1.0f - z) * keep;
            float2 B = A * dfx;
            for (uint d = 1u; d < 8u; d <<= 1) {
                const ushort from  = fz_lane_of(min(fr_r + d, 7u), fr_c >> 1);
                const float2 A_far = simd_shuffle(A, from);
                const float2 B_far = simd_shuffle(B, from);
                if (fr_r + d < 8u) {
                    B = A * B_far + B;
                    A = A * A_far;
                }
            }
            // What reaches this step is the next step's map of the carry that enters the chunk.
            const ushort next   = fz_lane_of(min(fr_r + 1u, 7u), fr_c >> 1);
            const float2 A_next = simd_shuffle(A, next);
            const float2 B_next = simd_shuffle(B, next);
            carry_gain[j] = (fr_r < 7u) ? A_next : float2(1.0f);
            base[j]       = dfx + ((fr_r < 7u) ? B_next : float2(0.0f));
            if (fr_r == 0u) sMap[sgid * 16u + (c >> 1)] = float4(A, B);  // the whole chunk's map

            kz[j] = (h_tilde - h_in) * z * (1.0f - z);
            kh[j] = z * (1.0f - h_tilde * h_tilde);
            *(threadgroup half2*)(sDP + row * 100u + 64u + c) = half2(dg_logit);
            *(threadgroup half2*)(sX + row * 36u + c)         = xh;
            if (live && fp.keep_d_proj != 0u) *(device half2*)(d_proj + gr * 96u + 64u + c) = half2(dg_logit);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every chunk's map is in sMap

        // 2. The carry entering this thread's chunk, then the gate gradients that needed it.
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 carry = float2(0.0f);
            for (uint later = cps - 1u; later > chunk; --later) {  // the sequence's last chunk first
                const float4 m = sMap[(seq * cps + later) * 16u + (c >> 1)];
                carry = m.xy * carry + m.zw;
            }
            const float2 dh       = base[j] + carry_gain[j] * carry;
            const float2 dz_logit = dh * kz[j];
            const float2 dh_raw   = dh * kh[j];
            acc_b[j]      += dz_logit;
            acc_b[4u + j] += dh_raw;
            *(threadgroup half2*)(sDP + row * 100u + c)       = half2(dz_logit);
            *(threadgroup half2*)(sDP + row * 100u + 32u + c) = half2(dh_raw);
            if (live && fp.keep_d_proj != 0u) {
                *(device half2*)(d_proj + gr * 96u + c)       = half2(dz_logit);
                *(device half2*)(d_proj + gr * 96u + 32u + c) = half2(dh_raw);
            }
            if (live && t == 0u) {  // what the sequence's first step passes on is the initial state's gradient
                const float4 m = sMap[sgid * 16u + (c >> 1)];
                *(device float2*)(d_h0 + (size_t)b * 32u + c) = m.xy * carry + m.zw;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the tile's sDP and sX are whole (and sW, the first time)

        // 3. The gradient of the layer's input for this simdgroup's 8 rows: sDP[8, 96] @ W[96, 32].
        simdgroup_float8x8 acc_x[4];
        for (uint j = 0u; j < 4u; ++j) acc_x[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 96u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sDP + (sgid * 8u) * 100u + kk, 100u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, sW + kk * 36u + j * 8u, 36u);
                simdgroup_multiply_accumulate(acc_x[j], af, bf, acc_x[j]);
            }
        }
        // 4. The weight gradient's share of this tile, sDP[64, 96]^T @ sX[64, 32], for this simdgroup's 6 blocks.
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 bf;
            simdgroup_load(bf, sX + kk * 36u + nb * 8u, 36u);
            for (uint i = 0u; i < 6u; ++i) {
                simdgroup_half8x8 af;
                simdgroup_load(af, sDP + kk * 100u + (mh + i) * 8u, 100u, 0, true);
                simdgroup_multiply_accumulate(acc_w[i], af, bf, acc_w[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every read of sDP and sX is done before the next tile

        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            float2 v = reinterpret_cast<thread float2&>(acc_x[j].thread_elements()) + float2(as_type<half2>(skip_bits[j]));
            if (live && fp.to_encoder != 0u) {  // through the encoder's SiLU
                const float2 u = float2(*(device const half2*)(enc_u + gr * 32u + c)) + float2(b_enc[c], b_enc[c + 1u]);
                const float2 s = fz_sigmoid2(u);
                v = v * s * (1.0f + u * (1.0f - s));
            }
            if (live) *(device half2*)(out + gr * 32u + c) = half2(v);
        }
    }

    // This threadgroup's partial: the weight gradient [96, 32], and the bias gradient [96], each column summed over
    // the 64 rows of the threads that hold it.
    device float* w_part = dw_part + (size_t)tgid * 3072u;
    for (uint i = 0u; i < 6u; ++i) simdgroup_store(acc_w[i], w_part + (mh + i) * 256u + nb * 8u, 32u);

    threadgroup float* sSum = (threadgroup float*)sBuf4;
    for (uint i = 0u; i < 12u; ++i) {
        *(threadgroup float2*)(sSum + row * 96u + (i >> 2) * 32u + (i & 3u) * 8u + fr_c) = acc_b[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 96u) {
        float sum = 0.0f;
        for (uint r = 0u; r < 64u; ++r) sum += sSum[r * 96u + lid];
        db_part[(size_t)tgid * 96u + lid] = sum;
    }
}
