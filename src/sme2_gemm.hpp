#pragma once
// Native Apple M4 SME2 Widening Matrix Engine (FEAT_SME2 + FEAT_SME_F16F32 + FEAT_SME_B16F32).
//
// Important M4 hardware notes:
//   1. Apple M4 implements SME / SME2 (512-bit SVL: 16x16 FP32 ZA0..ZA3 tiles, 32x FP16/BF16 lanes per Z register)
//      with SME_F16F32=1 and SME_B16F32=1, while non-streaming FEAT_SVE=0 and FEAT_SME_FA64=0.
//   2. Therefore, files MUST be compiled without global +sve flags, and streaming functions MUST be marked
//      __attribute__((noinline, target("sme2,bf16"))) __arm_locally_streaming __arm_new("za") with zero NEON calls
//      inside PSTATE.SM=1.
//   3. Guarded at runtime via sysctlbyname("hw.optional.arm.SME_F16F32") / "SME_B16F32" + svcntw()==16 probe,
//      preserving 100% binary portability to M1/M2/M3 (which fall back cleanly to Accelerate cblas_sgemm).

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>
#endif

namespace mp {
namespace sme2 {

#if defined(__aarch64__)

inline bool sysctl_flag(const char* name) {
    int val = 0;
    size_t sz = sizeof(val);
    return (sysctlbyname(name, &val, &sz, nullptr, 0) == 0) && (val == 1);
}

__arm_locally_streaming __attribute__((noinline, target("sme2")))
inline uint64_t probe_svl_f32() {
    return svcntw();
}

inline bool available_f16() {
    static const bool ok = [] {
        if (std::getenv("MP_NO_SME2") != nullptr) return false;
        if (!sysctl_flag("hw.optional.arm.FEAT_SME2")) return false;
        if (!sysctl_flag("hw.optional.arm.SME_F16F32")) return false;
        return probe_svl_f32() == 16u;
    }();
    return ok;
}

inline bool available_bf16() {
    static const bool ok = [] {
        if (std::getenv("MP_NO_SME2") != nullptr) return false;
        if (!sysctl_flag("hw.optional.arm.FEAT_SME2")) return false;
        if (!sysctl_flag("hw.optional.arm.SME_B16F32")) return false;
        return probe_svl_f32() == 16u;
    }();
    return ok;
}

// Number of uint16_t elements required to pack a [rows, cols] matrix (cols must be even).
inline size_t packed_u16_size(uint32_t rows, uint32_t cols) {
    const uint32_t blocks = (rows + 15u) >> 4u;
    const uint32_t pairs  = cols >> 1u;
    return static_cast<size_t>(blocks) * pairs * 32u;
}

// Packs row-major uint16_t [rows, cols] (FP16 or BF16 bits, cols even) into [ceil(rows/16), cols/2, 16, 2]
// so each 32-half vector holds {src[r0+0, 2p], src[r0+0, 2p+1], ..., src[r0+15, 2p], src[r0+15, 2p+1]}.
// Runs outside streaming mode using 1-cycle NEON 4x4 uint32 transposes.
inline void pack_rows_u16(const uint16_t* __restrict src, uint32_t rows, uint32_t cols, uint16_t* __restrict dst) {
    const uint32_t P     = cols >> 1u;
    const uint32_t* s32  = reinterpret_cast<const uint32_t*>(src);
    uint32_t*       d32  = reinterpret_cast<uint32_t*>(dst);

    uint32_t r0 = 0;
    for (; r0 + 16u <= rows; r0 += 16u) {
        uint32_t* blk = d32 + static_cast<size_t>(r0 >> 4u) * P * 16u;
        uint32_t p0 = 0;
        for (; p0 + 4u <= P; p0 += 4u) {
            for (uint32_t q = 0; q < 4u; ++q) {
                const uint32_t r = r0 + 4u * q;
                const uint32x4_t v0 = vld1q_u32(s32 + static_cast<size_t>(r + 0u) * P + p0);
                const uint32x4_t v1 = vld1q_u32(s32 + static_cast<size_t>(r + 1u) * P + p0);
                const uint32x4_t v2 = vld1q_u32(s32 + static_cast<size_t>(r + 2u) * P + p0);
                const uint32x4_t v3 = vld1q_u32(s32 + static_cast<size_t>(r + 3u) * P + p0);

                const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
                const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
                const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
                const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));

                vst1q_u32(blk + static_cast<size_t>(p0 + 0u) * 16u + 4u * q, vreinterpretq_u32_u64(vtrn1q_u64(t0, t2)));
                vst1q_u32(blk + static_cast<size_t>(p0 + 1u) * 16u + 4u * q, vreinterpretq_u32_u64(vtrn1q_u64(t1, t3)));
                vst1q_u32(blk + static_cast<size_t>(p0 + 2u) * 16u + 4u * q, vreinterpretq_u32_u64(vtrn2q_u64(t0, t2)));
                vst1q_u32(blk + static_cast<size_t>(p0 + 3u) * 16u + 4u * q, vreinterpretq_u32_u64(vtrn2q_u64(t1, t3)));
            }
        }
        for (uint32_t p = p0; p < P; ++p) {
            uint32_t* col_out = blk + static_cast<size_t>(p) * 16u;
            for (uint32_t i = 0; i < 16u; ++i) col_out[i] = s32[static_cast<size_t>(r0 + i) * P + p];
        }
    }
    if (r0 < rows) {
        const uint32_t rem = rows - r0;
        uint32_t* blk = d32 + static_cast<size_t>(r0 >> 4u) * P * 16u;
        for (uint32_t p = 0; p < P; ++p) {
            uint32_t* col_out = blk + static_cast<size_t>(p) * 16u;
            for (uint32_t i = 0; i < rem; ++i) col_out[i] = s32[static_cast<size_t>(r0 + i) * P + p];
            for (uint32_t i = rem; i < 16u; ++i) col_out[i] = 0u;
        }
    }
}

// Fused inline 4-row NEON transpose-packer: packs 4 consecutive rows [r0..r0+3, 2*P] (r0 % 4 == 0, P % 4 == 0)
// directly from hot L1D output lines into SME2 [r0 >> 4, P, 16] packed layout via 128-bit coalesced stores,
// eliminating full-buffer pack_rows_u16 re-read passes between NEON scans and SME2 outer products.
inline void pack4_stage_u32(const uint32_t* __restrict stage4, uint32_t r0, uint32_t P, uint16_t* __restrict dst_pack) {
    uint32_t*      blk = reinterpret_cast<uint32_t*>(dst_pack) + static_cast<size_t>(r0 >> 4u) * P * 16u;
    const uint32_t q4  = r0 & 12u;
    for (uint32_t p0 = 0; p0 < P; p0 += 4u) {
        const uint32x4_t v0 = vld1q_u32(stage4 + 0u * P + p0);
        const uint32x4_t v1 = vld1q_u32(stage4 + 1u * P + p0);
        const uint32x4_t v2 = vld1q_u32(stage4 + 2u * P + p0);
        const uint32x4_t v3 = vld1q_u32(stage4 + 3u * P + p0);

        const uint64x2_t t0 = vreinterpretq_u64_u32(vtrn1q_u32(v0, v1));
        const uint64x2_t t1 = vreinterpretq_u64_u32(vtrn2q_u32(v0, v1));
        const uint64x2_t t2 = vreinterpretq_u64_u32(vtrn1q_u32(v2, v3));
        const uint64x2_t t3 = vreinterpretq_u64_u32(vtrn2q_u32(v2, v3));

        vst1q_u32(blk + static_cast<size_t>(p0 + 0u) * 16u + q4, vreinterpretq_u32_u64(vtrn1q_u64(t0, t2)));
        vst1q_u32(blk + static_cast<size_t>(p0 + 1u) * 16u + q4, vreinterpretq_u32_u64(vtrn1q_u64(t1, t3)));
        vst1q_u32(blk + static_cast<size_t>(p0 + 2u) * 16u + q4, vreinterpretq_u32_u64(vtrn2q_u64(t0, t2)));
        vst1q_u32(blk + static_cast<size_t>(p0 + 3u) * 16u + q4, vreinterpretq_u32_u64(vtrn2q_u64(t1, t3)));
    }
}

inline void zero_pack_tail_u32(uint32_t rows, uint32_t P, uint16_t* __restrict dst_pack) {
    const uint32_t rem = rows & 15u;
    if (rem == 0u) return;
    uint32_t* blk = reinterpret_cast<uint32_t*>(dst_pack) + static_cast<size_t>(rows >> 4u) * P * 16u;
    for (uint32_t p = 0; p < P; ++p) {
        uint32_t* col_out = blk + static_cast<size_t>(p) * 16u;
        for (uint32_t i = rem; i < 16u; ++i) col_out[i] = 0u;
    }
}

// Packs row-major W [k_rows, n_cols] (k_rows even, n_cols multiple of 16) as B = W^T [n_cols, k_rows] for dX = dY @ W.
inline void pack_transposed_u16(const uint16_t* __restrict src, uint32_t k_rows, uint32_t n_cols, uint16_t* __restrict dst) {
    const uint32_t P = k_rows >> 1u;
    for (uint32_t n0 = 0; n0 < n_cols; n0 += 16u) {
        uint16_t* blk = dst + static_cast<size_t>(n0 >> 4u) * P * 32u;
        for (uint32_t p = 0; p < P; ++p) {
            const uint16_t* r0  = src + static_cast<size_t>(2u * p + 0u) * n_cols + n0;
            const uint16_t* r1  = src + static_cast<size_t>(2u * p + 1u) * n_cols + n0;
            uint16_t*       out = blk + static_cast<size_t>(p) * 32u;
            const uint16x8_t a_lo = vld1q_u16(r0 + 0u);
            const uint16x8_t b_lo = vld1q_u16(r1 + 0u);
            const uint16x8_t a_hi = vld1q_u16(r0 + 8u);
            const uint16x8_t b_hi = vld1q_u16(r1 + 8u);
            vst1q_u16(out + 0u,  vzip1q_u16(a_lo, b_lo));
            vst1q_u16(out + 8u,  vzip2q_u16(a_lo, b_lo));
            vst1q_u16(out + 16u, vzip1q_u16(a_hi, b_hi));
            vst1q_u16(out + 24u, vzip2q_u16(a_hi, b_hi));
        }
    }
}

// Rounds FP32 row-major src [n] to FP16 or BF16 uint16_t bits using NEON.
inline void f32_to_f16_bits(const float* __restrict src, uint16_t* __restrict dst, size_t n) {
    float16_t* d16 = reinterpret_cast<float16_t*>(dst);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4u));
        vst1q_f16(d16 + i, vcombine_f16(lo, hi));
    }
    for (; i + 4u <= n; i += 4u) vst1_f16(d16 + i, vcvt_f16_f32(vld1q_f32(src + i)));
    for (; i < n; ++i) d16[i] = static_cast<float16_t>(src[i]);
}

inline void f32_to_bf16_bits(const float* __restrict src, uint16_t* __restrict dst, size_t n) {
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        const uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(src + i));
        const uint32x4_t bias = vaddq_u32(vdupq_n_u32(0x7FFFu), vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u)));
        vst1_u16(dst + i, vshrn_n_u32(vaddq_u32(bits, bias), 16));
    }
    for (; i < n; ++i) {
        uint32_t b;
        std::memcpy(&b, src + i, sizeof(b));
        if ((b & 0x7F800000u) != 0x7F800000u) b += 0x7FFFu + ((b >> 16u) & 1u);
        dst[i] = static_cast<uint16_t>(b >> 16u);
    }
}

// -----------------------------------------------------------------------------
// 1. Zero-Prepack dW Accumulation: C[N, K] += A[M, N]^T @ B[M, K]
//    Requirements: N % 32 == 0, K > 0, A is [M, N], B is [M, K], C is [N, K].
//    Uses 1-cycle svzip1/svzip2 across adjacent rows (m, m+1) + 4x ZA 16x16 tiles.
// -----------------------------------------------------------------------------
__arm_locally_streaming __arm_new("za") __attribute__((noinline, target("sme2")))
inline void gemm_tn_acc_f16(uint32_t M, uint32_t N, uint32_t K,
                            const uint16_t* __restrict A_u16,
                            const uint16_t* __restrict B_u16,
                            float* __restrict C) {
    if (M == 0u || N == 0u || K == 0u) return;
    const float16_t* A    = reinterpret_cast<const float16_t*>(A_u16);
    const float16_t* B    = reinterpret_cast<const float16_t*>(B_u16);
    const svbool_t   pg16 = svptrue_b16();
    const svbool_t   pg32 = svptrue_b32();
    const svfloat16_t z16 = svdup_n_f16(static_cast<float16_t>(0.0f));

    for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
        uint32_t k0 = 0;
        for (; k0 + 32u <= K; k0 += 32u) {
            svzero_za();
            uint32_t m = 0;
            for (; m + 2u <= M; m += 2u) {
                const svfloat16_t ar0 = svld1_f16(pg16, A + static_cast<size_t>(m + 0u) * N + n0);
                const svfloat16_t ar1 = svld1_f16(pg16, A + static_cast<size_t>(m + 1u) * N + n0);
                const svfloat16_t alo = svzip1_f16(ar0, ar1);
                const svfloat16_t ahi = svzip2_f16(ar0, ar1);

                const svfloat16_t br0 = svld1_f16(pg16, B + static_cast<size_t>(m + 0u) * K + k0);
                const svfloat16_t br1 = svld1_f16(pg16, B + static_cast<size_t>(m + 1u) * K + k0);
                const svfloat16_t blo = svzip1_f16(br0, br1);
                const svfloat16_t bhi = svzip2_f16(br0, br1);

                svmopa_za32_f16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_f16_m(1, pg16, pg16, alo, bhi);
                svmopa_za32_f16_m(2, pg16, pg16, ahi, blo);
                svmopa_za32_f16_m(3, pg16, pg16, ahi, bhi);
            }
            if (m < M) {
                const svfloat16_t ar0 = svld1_f16(pg16, A + static_cast<size_t>(m) * N + n0);
                const svfloat16_t alo = svzip1_f16(ar0, z16);
                const svfloat16_t ahi = svzip2_f16(ar0, z16);

                const svfloat16_t br0 = svld1_f16(pg16, B + static_cast<size_t>(m) * K + k0);
                const svfloat16_t blo = svzip1_f16(br0, z16);
                const svfloat16_t bhi = svzip2_f16(br0, z16);

                svmopa_za32_f16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_f16_m(1, pg16, pg16, alo, bhi);
                svmopa_za32_f16_m(2, pg16, pg16, ahi, blo);
                svmopa_za32_f16_m(3, pg16, pg16, ahi, bhi);
            }
            for (uint32_t r = 0; r < 16u; ++r) {
                float* c_lo = C + static_cast<size_t>(n0 + r) * K + k0;
                float* c_hi = C + static_cast<size_t>(n0 + 16u + r) * K + k0;
                const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                svst1_f32(pg32, c_lo + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 0u),  v0));
                svst1_f32(pg32, c_lo + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 16u), v1));
                svst1_f32(pg32, c_hi + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 0u),  v2));
                svst1_f32(pg32, c_hi + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 16u), v3));
            }
        }
        if (k0 < K) {
            const uint32_t rem_k  = K - k0;
            const svbool_t pg16_b = svwhilelt_b16(0u, rem_k);
            const bool     has_hi = (rem_k > 16u);
            svzero_za();
            uint32_t m = 0;
            for (; m + 2u <= M; m += 2u) {
                const svfloat16_t ar0 = svld1_f16(pg16, A + static_cast<size_t>(m + 0u) * N + n0);
                const svfloat16_t ar1 = svld1_f16(pg16, A + static_cast<size_t>(m + 1u) * N + n0);
                const svfloat16_t alo = svzip1_f16(ar0, ar1);
                const svfloat16_t ahi = svzip2_f16(ar0, ar1);

                const svfloat16_t br0 = svld1_f16(pg16_b, B + static_cast<size_t>(m + 0u) * K + k0);
                const svfloat16_t br1 = svld1_f16(pg16_b, B + static_cast<size_t>(m + 1u) * K + k0);
                const svfloat16_t blo = svzip1_f16(br0, br1);
                svmopa_za32_f16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_f16_m(2, pg16, pg16, ahi, blo);
                if (has_hi) {
                    const svfloat16_t bhi = svzip2_f16(br0, br1);
                    svmopa_za32_f16_m(1, pg16, pg16, alo, bhi);
                    svmopa_za32_f16_m(3, pg16, pg16, ahi, bhi);
                }
            }
            if (m < M) {
                const svfloat16_t ar0 = svld1_f16(pg16, A + static_cast<size_t>(m) * N + n0);
                const svfloat16_t alo = svzip1_f16(ar0, z16);
                const svfloat16_t ahi = svzip2_f16(ar0, z16);

                const svfloat16_t br0 = svld1_f16(pg16_b, B + static_cast<size_t>(m) * K + k0);
                const svfloat16_t blo = svzip1_f16(br0, z16);
                svmopa_za32_f16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_f16_m(2, pg16, pg16, ahi, blo);
                if (has_hi) {
                    const svfloat16_t bhi = svzip2_f16(br0, z16);
                    svmopa_za32_f16_m(1, pg16, pg16, alo, bhi);
                    svmopa_za32_f16_m(3, pg16, pg16, ahi, bhi);
                }
            }
            const uint32_t rem_k0  = has_hi ? 16u : rem_k;
            const svbool_t pg32_c0 = svwhilelt_b32(0u, rem_k0);
            const svbool_t pg32_c1 = has_hi ? svwhilelt_b32(0u, rem_k - 16u) : svpfalse_b();
            for (uint32_t r = 0; r < 16u; ++r) {
                float* c_lo = C + static_cast<size_t>(n0 + r) * K + k0;
                float* c_hi = C + static_cast<size_t>(n0 + 16u + r) * K + k0;
                const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                svst1_f32(pg32_c0, c_lo + 0u, svadd_f32_x(pg32_c0, svld1_f32(pg32_c0, c_lo + 0u), v0));
                svst1_f32(pg32_c0, c_hi + 0u, svadd_f32_x(pg32_c0, svld1_f32(pg32_c0, c_hi + 0u), v2));
                if (has_hi) {
                    const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                    const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                    svst1_f32(pg32_c1, c_lo + 16u, svadd_f32_x(pg32_c1, svld1_f32(pg32_c1, c_lo + 16u), v1));
                    svst1_f32(pg32_c1, c_hi + 16u, svadd_f32_x(pg32_c1, svld1_f32(pg32_c1, c_hi + 16u), v3));
                }
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") __attribute__((noinline, target("sme2,bf16")))
inline void gemm_tn_acc_bf16(uint32_t M, uint32_t N, uint32_t K,
                             const uint16_t* __restrict A_u16,
                             const uint16_t* __restrict B_u16,
                             float* __restrict C) {
    if (M == 0u || N == 0u || K == 0u) return;
    const bfloat16_t* A    = reinterpret_cast<const bfloat16_t*>(A_u16);
    const bfloat16_t* B    = reinterpret_cast<const bfloat16_t*>(B_u16);
    const svbool_t    pg16 = svptrue_b16();
    const svbool_t    pg32 = svptrue_b32();
    const svbfloat16_t z16 = svreinterpret_bf16_u16(svdup_n_u16(0u));

    for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
        uint32_t k0 = 0;
        for (; k0 + 32u <= K; k0 += 32u) {
            svzero_za();
            uint32_t m = 0;
            for (; m + 2u <= M; m += 2u) {
                const svbfloat16_t ar0 = svld1_bf16(pg16, A + static_cast<size_t>(m + 0u) * N + n0);
                const svbfloat16_t ar1 = svld1_bf16(pg16, A + static_cast<size_t>(m + 1u) * N + n0);
                const svbfloat16_t alo = svzip1_bf16(ar0, ar1);
                const svbfloat16_t ahi = svzip2_bf16(ar0, ar1);

                const svbfloat16_t br0 = svld1_bf16(pg16, B + static_cast<size_t>(m + 0u) * K + k0);
                const svbfloat16_t br1 = svld1_bf16(pg16, B + static_cast<size_t>(m + 1u) * K + k0);
                const svbfloat16_t blo = svzip1_bf16(br0, br1);
                const svbfloat16_t bhi = svzip2_bf16(br0, br1);

                svmopa_za32_bf16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_bf16_m(1, pg16, pg16, alo, bhi);
                svmopa_za32_bf16_m(2, pg16, pg16, ahi, blo);
                svmopa_za32_bf16_m(3, pg16, pg16, ahi, bhi);
            }
            if (m < M) {
                const svbfloat16_t ar0 = svld1_bf16(pg16, A + static_cast<size_t>(m) * N + n0);
                const svbfloat16_t alo = svzip1_bf16(ar0, z16);
                const svbfloat16_t ahi = svzip2_bf16(ar0, z16);

                const svbfloat16_t br0 = svld1_bf16(pg16, B + static_cast<size_t>(m) * K + k0);
                const svbfloat16_t blo = svzip1_bf16(br0, z16);
                const svbfloat16_t bhi = svzip2_bf16(br0, z16);

                svmopa_za32_bf16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_bf16_m(1, pg16, pg16, alo, bhi);
                svmopa_za32_bf16_m(2, pg16, pg16, ahi, blo);
                svmopa_za32_bf16_m(3, pg16, pg16, ahi, bhi);
            }
            for (uint32_t r = 0; r < 16u; ++r) {
                float* c_lo = C + static_cast<size_t>(n0 + r) * K + k0;
                float* c_hi = C + static_cast<size_t>(n0 + 16u + r) * K + k0;
                const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                svst1_f32(pg32, c_lo + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 0u),  v0));
                svst1_f32(pg32, c_lo + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 16u), v1));
                svst1_f32(pg32, c_hi + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 0u),  v2));
                svst1_f32(pg32, c_hi + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 16u), v3));
            }
        }
        if (k0 < K) {
            const uint32_t rem_k  = K - k0;
            const svbool_t pg16_b = svwhilelt_b16(0u, rem_k);
            const bool     has_hi = (rem_k > 16u);
            svzero_za();
            uint32_t m = 0;
            for (; m + 2u <= M; m += 2u) {
                const svbfloat16_t ar0 = svld1_bf16(pg16, A + static_cast<size_t>(m + 0u) * N + n0);
                const svbfloat16_t ar1 = svld1_bf16(pg16, A + static_cast<size_t>(m + 1u) * N + n0);
                const svbfloat16_t alo = svzip1_bf16(ar0, ar1);
                const svbfloat16_t ahi = svzip2_bf16(ar0, ar1);

                const svbfloat16_t br0 = svld1_bf16(pg16_b, B + static_cast<size_t>(m + 0u) * K + k0);
                const svbfloat16_t br1 = svld1_bf16(pg16_b, B + static_cast<size_t>(m + 1u) * K + k0);
                const svbfloat16_t blo = svzip1_bf16(br0, br1);
                svmopa_za32_bf16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_bf16_m(2, pg16, pg16, ahi, blo);
                if (has_hi) {
                    const svbfloat16_t bhi = svzip2_bf16(br0, br1);
                    svmopa_za32_bf16_m(1, pg16, pg16, alo, bhi);
                    svmopa_za32_bf16_m(3, pg16, pg16, ahi, bhi);
                }
            }
            if (m < M) {
                const svbfloat16_t ar0 = svld1_bf16(pg16, A + static_cast<size_t>(m) * N + n0);
                const svbfloat16_t alo = svzip1_bf16(ar0, z16);
                const svbfloat16_t ahi = svzip2_bf16(ar0, z16);

                const svbfloat16_t br0 = svld1_bf16(pg16_b, B + static_cast<size_t>(m) * K + k0);
                const svbfloat16_t blo = svzip1_bf16(br0, z16);
                svmopa_za32_bf16_m(0, pg16, pg16, alo, blo);
                svmopa_za32_bf16_m(2, pg16, pg16, ahi, blo);
                if (has_hi) {
                    const svbfloat16_t bhi = svzip2_bf16(br0, z16);
                    svmopa_za32_bf16_m(1, pg16, pg16, alo, bhi);
                    svmopa_za32_bf16_m(3, pg16, pg16, ahi, bhi);
                }
            }
            const uint32_t rem_k0  = has_hi ? 16u : rem_k;
            const svbool_t pg32_c0 = svwhilelt_b32(0u, rem_k0);
            const svbool_t pg32_c1 = has_hi ? svwhilelt_b32(0u, rem_k - 16u) : svpfalse_b();
            for (uint32_t r = 0; r < 16u; ++r) {
                float* c_lo = C + static_cast<size_t>(n0 + r) * K + k0;
                float* c_hi = C + static_cast<size_t>(n0 + 16u + r) * K + k0;
                const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                svst1_f32(pg32_c0, c_lo + 0u, svadd_f32_x(pg32_c0, svld1_f32(pg32_c0, c_lo + 0u), v0));
                svst1_f32(pg32_c0, c_hi + 0u, svadd_f32_x(pg32_c0, svld1_f32(pg32_c0, c_hi + 0u), v2));
                if (has_hi) {
                    const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                    const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                    svst1_f32(pg32_c1, c_lo + 16u, svadd_f32_x(pg32_c1, svld1_f32(pg32_c1, c_lo + 16u), v1));
                    svst1_f32(pg32_c1, c_hi + 16u, svadd_f32_x(pg32_c1, svld1_f32(pg32_c1, c_hi + 16u), v3));
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Packed Forward / dX GEMM: C[M, N] = (acc ? C[M, N] : 0) + A[M, K] @ B[N, K]^T
//    Requirements: N % 32 == 0, K % 2 == 0, A_packed from pack_rows_u16(A, M, K),
//    B_packed from pack_rows_u16(B, N, K) or pack_transposed_u16(W, K, N).
// -----------------------------------------------------------------------------
__arm_locally_streaming __arm_new("za") __attribute__((noinline, target("sme2")))
inline void gemm_nt_packed_f16(uint32_t M, uint32_t N, uint32_t K,
                               const uint16_t* __restrict A_packed_u16,
                               const uint16_t* __restrict B_packed_u16,
                               bool accumulate, float* __restrict C) {
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t   P    = K >> 1u;
    const float16_t* Ap   = reinterpret_cast<const float16_t*>(A_packed_u16);
    const float16_t* Bp   = reinterpret_cast<const float16_t*>(B_packed_u16);
    const svbool_t   pg16 = svptrue_b16();
    const svbool_t   pg32 = svptrue_b32();

    uint32_t m0 = 0;
    for (; m0 + 32u <= M; m0 += 32u) {
        const float16_t* a0 = Ap + static_cast<size_t>(m0 >> 4u) * P * 32u;
        const float16_t* a1 = a0 + static_cast<size_t>(P) * 32u;
        for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
            const float16_t* b0 = Bp + static_cast<size_t>(n0 >> 4u) * P * 32u;
            const float16_t* b1 = b0 + static_cast<size_t>(P) * 32u;
            svzero_za();
            for (uint32_t p = 0; p < P; ++p) {
                const svfloat16_t va0 = svld1_f16(pg16, a0 + static_cast<size_t>(p) * 32u);
                const svfloat16_t va1 = svld1_f16(pg16, a1 + static_cast<size_t>(p) * 32u);
                const svfloat16_t vb0 = svld1_f16(pg16, b0 + static_cast<size_t>(p) * 32u);
                const svfloat16_t vb1 = svld1_f16(pg16, b1 + static_cast<size_t>(p) * 32u);
                svmopa_za32_f16_m(0, pg16, pg16, va0, vb0);
                svmopa_za32_f16_m(1, pg16, pg16, va0, vb1);
                svmopa_za32_f16_m(2, pg16, pg16, va1, vb0);
                svmopa_za32_f16_m(3, pg16, pg16, va1, vb1);
            }
            if (accumulate) {
                for (uint32_t r = 0; r < 16u; ++r) {
                    float* c_lo = C + static_cast<size_t>(m0 + r) * N + n0;
                    float* c_hi = C + static_cast<size_t>(m0 + 16u + r) * N + n0;
                    const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                    const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                    const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                    const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                    svst1_f32(pg32, c_lo + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 0u),  v0));
                    svst1_f32(pg32, c_lo + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 16u), v1));
                    svst1_f32(pg32, c_hi + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 0u),  v2));
                    svst1_f32(pg32, c_hi + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 16u), v3));
                }
            } else {
                for (uint32_t r = 0; r < 16u; ++r) {
                    float* c_lo = C + static_cast<size_t>(m0 + r) * N + n0;
                    float* c_hi = C + static_cast<size_t>(m0 + 16u + r) * N + n0;
                    svst1_f32(pg32, c_lo + 0u,  svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r));
                    svst1_f32(pg32, c_lo + 16u, svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r));
                    svst1_f32(pg32, c_hi + 0u,  svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r));
                    svst1_f32(pg32, c_hi + 16u, svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r));
                }
            }
        }
    }
    if (m0 < M) {
        const uint32_t   rem    = M - m0;
        const bool       has_a1 = (rem > 16u);
        const uint32_t   rem0   = has_a1 ? 16u : rem;
        const uint32_t   rem1   = has_a1 ? (rem - 16u) : 0u;
        const float16_t* a0     = Ap + static_cast<size_t>(m0 >> 4u) * P * 32u;
        const float16_t* a1     = has_a1 ? (a0 + static_cast<size_t>(P) * 32u) : a0;
        for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
            const float16_t* b0 = Bp + static_cast<size_t>(n0 >> 4u) * P * 32u;
            const float16_t* b1 = b0 + static_cast<size_t>(P) * 32u;
            svzero_za();
            for (uint32_t p = 0; p < P; ++p) {
                const svfloat16_t va0 = svld1_f16(pg16, a0 + static_cast<size_t>(p) * 32u);
                const svfloat16_t vb0 = svld1_f16(pg16, b0 + static_cast<size_t>(p) * 32u);
                const svfloat16_t vb1 = svld1_f16(pg16, b1 + static_cast<size_t>(p) * 32u);
                svmopa_za32_f16_m(0, pg16, pg16, va0, vb0);
                svmopa_za32_f16_m(1, pg16, pg16, va0, vb1);
                if (has_a1) {
                    const svfloat16_t va1 = svld1_f16(pg16, a1 + static_cast<size_t>(p) * 32u);
                    svmopa_za32_f16_m(2, pg16, pg16, va1, vb0);
                    svmopa_za32_f16_m(3, pg16, pg16, va1, vb1);
                }
            }
            for (uint32_t r = 0; r < rem0; ++r) {
                float* c_lo = C + static_cast<size_t>(m0 + r) * N + n0;
                const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                if (accumulate) {
                    svst1_f32(pg32, c_lo + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 0u),  v0));
                    svst1_f32(pg32, c_lo + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 16u), v1));
                } else {
                    svst1_f32(pg32, c_lo + 0u,  v0);
                    svst1_f32(pg32, c_lo + 16u, v1);
                }
            }
            for (uint32_t r = 0; r < rem1; ++r) {
                float* c_hi = C + static_cast<size_t>(m0 + 16u + r) * N + n0;
                const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                if (accumulate) {
                    svst1_f32(pg32, c_hi + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 0u),  v2));
                    svst1_f32(pg32, c_hi + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 16u), v3));
                } else {
                    svst1_f32(pg32, c_hi + 0u,  v2);
                    svst1_f32(pg32, c_hi + 16u, v3);
                }
            }
        }
    }
}

__arm_locally_streaming __arm_new("za") __attribute__((noinline, target("sme2,bf16")))
inline void gemm_nt_packed_bf16(uint32_t M, uint32_t N, uint32_t K,
                                const uint16_t* __restrict A_packed_u16,
                                const uint16_t* __restrict B_packed_u16,
                                bool accumulate, float* __restrict C) {
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t    P    = K >> 1u;
    const bfloat16_t* Ap   = reinterpret_cast<const bfloat16_t*>(A_packed_u16);
    const bfloat16_t* Bp   = reinterpret_cast<const bfloat16_t*>(B_packed_u16);
    const svbool_t    pg16 = svptrue_b16();
    const svbool_t    pg32 = svptrue_b32();

    uint32_t m0 = 0;
    for (; m0 + 32u <= M; m0 += 32u) {
        const bfloat16_t* a0 = Ap + static_cast<size_t>(m0 >> 4u) * P * 32u;
        const bfloat16_t* a1 = a0 + static_cast<size_t>(P) * 32u;
        for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
            const bfloat16_t* b0 = Bp + static_cast<size_t>(n0 >> 4u) * P * 32u;
            const bfloat16_t* b1 = b0 + static_cast<size_t>(P) * 32u;
            svzero_za();
            for (uint32_t p = 0; p < P; ++p) {
                const svbfloat16_t va0 = svld1_bf16(pg16, a0 + static_cast<size_t>(p) * 32u);
                const svbfloat16_t va1 = svld1_bf16(pg16, a1 + static_cast<size_t>(p) * 32u);
                const svbfloat16_t vb0 = svld1_bf16(pg16, b0 + static_cast<size_t>(p) * 32u);
                const svbfloat16_t vb1 = svld1_bf16(pg16, b1 + static_cast<size_t>(p) * 32u);
                svmopa_za32_bf16_m(0, pg16, pg16, va0, vb0);
                svmopa_za32_bf16_m(1, pg16, pg16, va0, vb1);
                svmopa_za32_bf16_m(2, pg16, pg16, va1, vb0);
                svmopa_za32_bf16_m(3, pg16, pg16, va1, vb1);
            }
            if (accumulate) {
                for (uint32_t r = 0; r < 16u; ++r) {
                    float* c_lo = C + static_cast<size_t>(m0 + r) * N + n0;
                    float* c_hi = C + static_cast<size_t>(m0 + 16u + r) * N + n0;
                    const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                    const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                    const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                    const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                    svst1_f32(pg32, c_lo + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 0u),  v0));
                    svst1_f32(pg32, c_lo + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 16u), v1));
                    svst1_f32(pg32, c_hi + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 0u),  v2));
                    svst1_f32(pg32, c_hi + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 16u), v3));
                }
            } else {
                for (uint32_t r = 0; r < 16u; ++r) {
                    float* c_lo = C + static_cast<size_t>(m0 + r) * N + n0;
                    float* c_hi = C + static_cast<size_t>(m0 + 16u + r) * N + n0;
                    svst1_f32(pg32, c_lo + 0u,  svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r));
                    svst1_f32(pg32, c_lo + 16u, svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r));
                    svst1_f32(pg32, c_hi + 0u,  svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r));
                    svst1_f32(pg32, c_hi + 16u, svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r));
                }
            }
        }
    }
    if (m0 < M) {
        const uint32_t    rem    = M - m0;
        const bool        has_a1 = (rem > 16u);
        const uint32_t    rem0   = has_a1 ? 16u : rem;
        const uint32_t    rem1   = has_a1 ? (rem - 16u) : 0u;
        const bfloat16_t* a0     = Ap + static_cast<size_t>(m0 >> 4u) * P * 32u;
        const bfloat16_t* a1     = has_a1 ? (a0 + static_cast<size_t>(P) * 32u) : a0;
        for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
            const bfloat16_t* b0 = Bp + static_cast<size_t>(n0 >> 4u) * P * 32u;
            const bfloat16_t* b1 = b0 + static_cast<size_t>(P) * 32u;
            svzero_za();
            for (uint32_t p = 0; p < P; ++p) {
                const svbfloat16_t va0 = svld1_bf16(pg16, a0 + static_cast<size_t>(p) * 32u);
                const svbfloat16_t vb0 = svld1_bf16(pg16, b0 + static_cast<size_t>(p) * 32u);
                const svbfloat16_t vb1 = svld1_bf16(pg16, b1 + static_cast<size_t>(p) * 32u);
                svmopa_za32_bf16_m(0, pg16, pg16, va0, vb0);
                svmopa_za32_bf16_m(1, pg16, pg16, va0, vb1);
                if (has_a1) {
                    const svbfloat16_t va1 = svld1_bf16(pg16, a1 + static_cast<size_t>(p) * 32u);
                    svmopa_za32_bf16_m(2, pg16, pg16, va1, vb0);
                    svmopa_za32_bf16_m(3, pg16, pg16, va1, vb1);
                }
            }
            for (uint32_t r = 0; r < rem0; ++r) {
                float* c_lo = C + static_cast<size_t>(m0 + r) * N + n0;
                const svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
                const svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
                if (accumulate) {
                    svst1_f32(pg32, c_lo + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 0u),  v0));
                    svst1_f32(pg32, c_lo + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_lo + 16u), v1));
                } else {
                    svst1_f32(pg32, c_lo + 0u,  v0);
                    svst1_f32(pg32, c_lo + 16u, v1);
                }
            }
            for (uint32_t r = 0; r < rem1; ++r) {
                float* c_hi = C + static_cast<size_t>(m0 + 16u + r) * N + n0;
                const svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
                const svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
                if (accumulate) {
                    svst1_f32(pg32, c_hi + 0u,  svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 0u),  v2));
                    svst1_f32(pg32, c_hi + 16u, svadd_f32_x(pg32, svld1_f32(pg32, c_hi + 16u), v3));
                } else {
                    svst1_f32(pg32, c_hi + 0u,  v2);
                    svst1_f32(pg32, c_hi + 16u, v3);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Non-Contending 2-Unit Physical SME2 Ticket Guard + Parallel Zero-Pack FP16->FP32 NEON Microkernels:
//   Apple M4 has 2 physical SME2 matrix units (1 shared by P-cluster, 1 shared by E-cluster) PLUS independent
//   per-core 4-wide/2-wide NEON SIMD pipes on all 10 cores. Capping concurrent PSTATE.SM=1 callers at 2 keeps
//   both physical SME2 units 100% saturated with zero hardware queueing while overflow cores execute zero-pack
//   4x16 register-blocked FP16->FP32 NEON GEMMs in parallel!
// -----------------------------------------------------------------------------
inline std::atomic<int>& active_sme2_units() {
    static std::atomic<int> cnt{0};
    return cnt;
}

inline int default_sme2_tickets() {
    static const int cap = [] {
        const char* v = std::getenv("MP_SME2_TICKETS");
        if (!v) return 16;
        const int n = std::atoi(v);
        return (n > 0) ? n : 0;
    }();
    return cap;
}

struct Sme2Ticket {
    bool tracked = false;
    bool held    = false;
    explicit Sme2Ticket(int max_units = default_sme2_tickets()) {
        if (max_units >= 16) {
            held = true;
            return;
        }
        std::atomic<int>& cnt = active_sme2_units();
        int cur = cnt.load(std::memory_order_relaxed);
        while (cur < max_units) {
            if (cnt.compare_exchange_weak(cur, cur + 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                tracked = true;
                held    = true;
                break;
            }
        }
    }
    ~Sme2Ticket() {
        if (tracked) active_sme2_units().fetch_sub(1, std::memory_order_release);
    }
    Sme2Ticket(const Sme2Ticket&)            = delete;
    Sme2Ticket& operator=(const Sme2Ticket&) = delete;
};

inline void transpose_rm_u16(const uint16_t* __restrict src, uint32_t rows, uint32_t cols, uint16_t* __restrict dst) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint16_t* sr = src + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c) * rows + r] = sr[c];
        }
    }
}

// 4x16 Register-Blocked Zero-Pack FP16->FP32 NEON GEMM: C[M, N] (+)= A_f16[M, K] @ B_f16[K, N] (N % 16 == 0)
inline void neon_gemm_nn_f16(uint32_t M, uint32_t N, uint32_t K,
                             const uint16_t* __restrict A_u16,
                             const uint16_t* __restrict B_u16,
                             bool accumulate,
                             float* __restrict C) {
    if (M == 0u || N == 0u || K == 0u) return;
    const float16_t* A = reinterpret_cast<const float16_t*>(A_u16);
    const float16_t* B = reinterpret_cast<const float16_t*>(B_u16);

    for (uint32_t n0 = 0; n0 < N; n0 += 16u) {
        uint32_t m0 = 0;
        for (; m0 + 4u <= M; m0 += 4u) {
            float32x4_t c00, c01, c02, c03;
            float32x4_t c10, c11, c12, c13;
            float32x4_t c20, c21, c22, c23;
            float32x4_t c30, c31, c32, c33;
            if (accumulate) {
                const float* r0 = C + static_cast<size_t>(m0 + 0u) * N + n0;
                const float* r1 = C + static_cast<size_t>(m0 + 1u) * N + n0;
                const float* r2 = C + static_cast<size_t>(m0 + 2u) * N + n0;
                const float* r3 = C + static_cast<size_t>(m0 + 3u) * N + n0;
                c00 = vld1q_f32(r0 + 0u); c01 = vld1q_f32(r0 + 4u); c02 = vld1q_f32(r0 + 8u); c03 = vld1q_f32(r0 + 12u);
                c10 = vld1q_f32(r1 + 0u); c11 = vld1q_f32(r1 + 4u); c12 = vld1q_f32(r1 + 8u); c13 = vld1q_f32(r1 + 12u);
                c20 = vld1q_f32(r2 + 0u); c21 = vld1q_f32(r2 + 4u); c22 = vld1q_f32(r2 + 8u); c23 = vld1q_f32(r2 + 12u);
                c30 = vld1q_f32(r3 + 0u); c31 = vld1q_f32(r3 + 4u); c32 = vld1q_f32(r3 + 8u); c33 = vld1q_f32(r3 + 12u);
            } else {
                c00 = c01 = c02 = c03 = vdupq_n_f32(0.0f);
                c10 = c11 = c12 = c13 = vdupq_n_f32(0.0f);
                c20 = c21 = c22 = c23 = vdupq_n_f32(0.0f);
                c30 = c31 = c32 = c33 = vdupq_n_f32(0.0f);
            }

            const float16_t* a0 = A + static_cast<size_t>(m0 + 0u) * K;
            const float16_t* a1 = A + static_cast<size_t>(m0 + 1u) * K;
            const float16_t* a2 = A + static_cast<size_t>(m0 + 2u) * K;
            const float16_t* a3 = A + static_cast<size_t>(m0 + 3u) * K;

            uint32_t k = 0;
            for (; k + 4u <= K; k += 4u) {
                const float32x4_t av0 = vcvt_f32_f16(vld1_f16(a0 + k));
                const float32x4_t av1 = vcvt_f32_f16(vld1_f16(a1 + k));
                const float32x4_t av2 = vcvt_f32_f16(vld1_f16(a2 + k));
                const float32x4_t av3 = vcvt_f32_f16(vld1_f16(a3 + k));

                #define MP_NEON_STEP(KLANE) do { \
                    const float16_t*  br  = B + static_cast<size_t>(k + (KLANE)) * N + n0; \
                    const float16x8_t blo = vld1q_f16(br + 0u); \
                    const float16x8_t bhi = vld1q_f16(br + 8u); \
                    const float32x4_t b0  = vcvt_f32_f16(vget_low_f16(blo)); \
                    const float32x4_t b1  = vcvt_f32_f16(vget_high_f16(blo)); \
                    const float32x4_t b2  = vcvt_f32_f16(vget_low_f16(bhi)); \
                    const float32x4_t b3  = vcvt_f32_f16(vget_high_f16(bhi)); \
                    c00 = vfmaq_laneq_f32(c00, b0, av0, KLANE); c01 = vfmaq_laneq_f32(c01, b1, av0, KLANE); \
                    c02 = vfmaq_laneq_f32(c02, b2, av0, KLANE); c03 = vfmaq_laneq_f32(c03, b3, av0, KLANE); \
                    c10 = vfmaq_laneq_f32(c10, b0, av1, KLANE); c11 = vfmaq_laneq_f32(c11, b1, av1, KLANE); \
                    c12 = vfmaq_laneq_f32(c12, b2, av1, KLANE); c13 = vfmaq_laneq_f32(c13, b3, av1, KLANE); \
                    c20 = vfmaq_laneq_f32(c20, b0, av2, KLANE); c21 = vfmaq_laneq_f32(c21, b1, av2, KLANE); \
                    c22 = vfmaq_laneq_f32(c22, b2, av2, KLANE); c23 = vfmaq_laneq_f32(c23, b3, av2, KLANE); \
                    c30 = vfmaq_laneq_f32(c30, b0, av3, KLANE); c31 = vfmaq_laneq_f32(c31, b1, av3, KLANE); \
                    c32 = vfmaq_laneq_f32(c32, b2, av3, KLANE); c33 = vfmaq_laneq_f32(c33, b3, av3, KLANE); \
                } while (0)
                MP_NEON_STEP(0);
                MP_NEON_STEP(1);
                MP_NEON_STEP(2);
                MP_NEON_STEP(3);
                #undef MP_NEON_STEP
            }
            for (; k < K; ++k) {
                const float16_t*  br  = B + static_cast<size_t>(k) * N + n0;
                const float16x8_t blo = vld1q_f16(br + 0u);
                const float16x8_t bhi = vld1q_f16(br + 8u);
                const float32x4_t b0  = vcvt_f32_f16(vget_low_f16(blo));
                const float32x4_t b1  = vcvt_f32_f16(vget_high_f16(blo));
                const float32x4_t b2  = vcvt_f32_f16(vget_low_f16(bhi));
                const float32x4_t b3  = vcvt_f32_f16(vget_high_f16(bhi));
                const float s0 = static_cast<float>(a0[k]), s1 = static_cast<float>(a1[k]);
                const float s2 = static_cast<float>(a2[k]), s3 = static_cast<float>(a3[k]);
                c00 = vfmaq_n_f32(c00, b0, s0); c01 = vfmaq_n_f32(c01, b1, s0); c02 = vfmaq_n_f32(c02, b2, s0); c03 = vfmaq_n_f32(c03, b3, s0);
                c10 = vfmaq_n_f32(c10, b0, s1); c11 = vfmaq_n_f32(c11, b1, s1); c12 = vfmaq_n_f32(c12, b2, s1); c13 = vfmaq_n_f32(c13, b3, s1);
                c20 = vfmaq_n_f32(c20, b0, s2); c21 = vfmaq_n_f32(c21, b1, s2); c22 = vfmaq_n_f32(c22, b2, s2); c23 = vfmaq_n_f32(c23, b3, s2);
                c30 = vfmaq_n_f32(c30, b0, s3); c31 = vfmaq_n_f32(c31, b1, s3); c32 = vfmaq_n_f32(c32, b2, s3); c33 = vfmaq_n_f32(c33, b3, s3);
            }

            float* r0 = C + static_cast<size_t>(m0 + 0u) * N + n0;
            float* r1 = C + static_cast<size_t>(m0 + 1u) * N + n0;
            float* r2 = C + static_cast<size_t>(m0 + 2u) * N + n0;
            float* r3 = C + static_cast<size_t>(m0 + 3u) * N + n0;
            vst1q_f32(r0 + 0u, c00); vst1q_f32(r0 + 4u, c01); vst1q_f32(r0 + 8u, c02); vst1q_f32(r0 + 12u, c03);
            vst1q_f32(r1 + 0u, c10); vst1q_f32(r1 + 4u, c11); vst1q_f32(r1 + 8u, c12); vst1q_f32(r1 + 12u, c13);
            vst1q_f32(r2 + 0u, c20); vst1q_f32(r2 + 4u, c21); vst1q_f32(r2 + 8u, c22); vst1q_f32(r2 + 12u, c23);
            vst1q_f32(r3 + 0u, c30); vst1q_f32(r3 + 4u, c31); vst1q_f32(r3 + 8u, c32); vst1q_f32(r3 + 12u, c33);
        }
        for (; m0 < M; ++m0) {
            float* cr = C + static_cast<size_t>(m0) * N + n0;
            float32x4_t c0 = accumulate ? vld1q_f32(cr + 0u)  : vdupq_n_f32(0.0f);
            float32x4_t c1 = accumulate ? vld1q_f32(cr + 4u)  : vdupq_n_f32(0.0f);
            float32x4_t c2 = accumulate ? vld1q_f32(cr + 8u)  : vdupq_n_f32(0.0f);
            float32x4_t c3 = accumulate ? vld1q_f32(cr + 12u) : vdupq_n_f32(0.0f);
            const float16_t* ar = A + static_cast<size_t>(m0) * K;
            for (uint32_t k = 0; k < K; ++k) {
                const float16_t*  br  = B + static_cast<size_t>(k) * N + n0;
                const float16x8_t blo = vld1q_f16(br + 0u);
                const float16x8_t bhi = vld1q_f16(br + 8u);
                const float s = static_cast<float>(ar[k]);
                c0 = vfmaq_n_f32(c0, vcvt_f32_f16(vget_low_f16(blo)),  s);
                c1 = vfmaq_n_f32(c1, vcvt_f32_f16(vget_high_f16(blo)), s);
                c2 = vfmaq_n_f32(c2, vcvt_f32_f16(vget_low_f16(bhi)),  s);
                c3 = vfmaq_n_f32(c3, vcvt_f32_f16(vget_high_f16(bhi)), s);
            }
            vst1q_f32(cr + 0u, c0); vst1q_f32(cr + 4u, c1); vst1q_f32(cr + 8u, c2); vst1q_f32(cr + 12u, c3);
        }
    }
}

// 4x16 Register-Blocked Zero-Pack FP16->FP32 NEON Outer-Product GEMM: C[N, K] += A_f16[M, N]^T @ B_f16[M, K] (N % 4 == 0)
inline void neon_gemm_tn_acc_f16(uint32_t M, uint32_t N, uint32_t K,
                                 const uint16_t* __restrict A_u16,
                                 const uint16_t* __restrict B_u16,
                                 float* __restrict C) {
    if (M == 0u || N == 0u || K == 0u) return;
    const float16_t* A = reinterpret_cast<const float16_t*>(A_u16);
    const float16_t* B = reinterpret_cast<const float16_t*>(B_u16);

    for (uint32_t n0 = 0; n0 < N; n0 += 4u) {
        uint32_t k0 = 0;
        for (; k0 + 16u <= K; k0 += 16u) {
            float* r0 = C + static_cast<size_t>(n0 + 0u) * K + k0;
            float* r1 = C + static_cast<size_t>(n0 + 1u) * K + k0;
            float* r2 = C + static_cast<size_t>(n0 + 2u) * K + k0;
            float* r3 = C + static_cast<size_t>(n0 + 3u) * K + k0;
            float32x4_t c00 = vld1q_f32(r0 + 0u), c01 = vld1q_f32(r0 + 4u), c02 = vld1q_f32(r0 + 8u), c03 = vld1q_f32(r0 + 12u);
            float32x4_t c10 = vld1q_f32(r1 + 0u), c11 = vld1q_f32(r1 + 4u), c12 = vld1q_f32(r1 + 8u), c13 = vld1q_f32(r1 + 12u);
            float32x4_t c20 = vld1q_f32(r2 + 0u), c21 = vld1q_f32(r2 + 4u), c22 = vld1q_f32(r2 + 8u), c23 = vld1q_f32(r2 + 12u);
            float32x4_t c30 = vld1q_f32(r3 + 0u), c31 = vld1q_f32(r3 + 4u), c32 = vld1q_f32(r3 + 8u), c33 = vld1q_f32(r3 + 12u);

            for (uint32_t m = 0; m < M; ++m) {
                const float32x4_t av  = vcvt_f32_f16(vld1_f16(A + static_cast<size_t>(m) * N + n0));
                const float16_t*  br  = B + static_cast<size_t>(m) * K + k0;
                const float16x8_t blo = vld1q_f16(br + 0u);
                const float16x8_t bhi = vld1q_f16(br + 8u);
                const float32x4_t b0  = vcvt_f32_f16(vget_low_f16(blo));
                const float32x4_t b1  = vcvt_f32_f16(vget_high_f16(blo));
                const float32x4_t b2  = vcvt_f32_f16(vget_low_f16(bhi));
                const float32x4_t b3  = vcvt_f32_f16(vget_high_f16(bhi));
                c00 = vfmaq_laneq_f32(c00, b0, av, 0); c01 = vfmaq_laneq_f32(c01, b1, av, 0);
                c02 = vfmaq_laneq_f32(c02, b2, av, 0); c03 = vfmaq_laneq_f32(c03, b3, av, 0);
                c10 = vfmaq_laneq_f32(c10, b0, av, 1); c11 = vfmaq_laneq_f32(c11, b1, av, 1);
                c12 = vfmaq_laneq_f32(c12, b2, av, 1); c13 = vfmaq_laneq_f32(c13, b3, av, 1);
                c20 = vfmaq_laneq_f32(c20, b0, av, 2); c21 = vfmaq_laneq_f32(c21, b1, av, 2);
                c22 = vfmaq_laneq_f32(c22, b2, av, 2); c23 = vfmaq_laneq_f32(c23, b3, av, 2);
                c30 = vfmaq_laneq_f32(c30, b0, av, 3); c31 = vfmaq_laneq_f32(c31, b1, av, 3);
                c32 = vfmaq_laneq_f32(c32, b2, av, 3); c33 = vfmaq_laneq_f32(c33, b3, av, 3);
            }
            vst1q_f32(r0 + 0u, c00); vst1q_f32(r0 + 4u, c01); vst1q_f32(r0 + 8u, c02); vst1q_f32(r0 + 12u, c03);
            vst1q_f32(r1 + 0u, c10); vst1q_f32(r1 + 4u, c11); vst1q_f32(r1 + 8u, c12); vst1q_f32(r1 + 12u, c13);
            vst1q_f32(r2 + 0u, c20); vst1q_f32(r2 + 4u, c21); vst1q_f32(r2 + 8u, c22); vst1q_f32(r2 + 12u, c23);
            vst1q_f32(r3 + 0u, c30); vst1q_f32(r3 + 4u, c31); vst1q_f32(r3 + 8u, c32); vst1q_f32(r3 + 12u, c33);
        }
        for (; k0 + 4u <= K; k0 += 4u) {
            float32x4_t c0 = vld1q_f32(C + static_cast<size_t>(n0 + 0u) * K + k0);
            float32x4_t c1 = vld1q_f32(C + static_cast<size_t>(n0 + 1u) * K + k0);
            float32x4_t c2 = vld1q_f32(C + static_cast<size_t>(n0 + 2u) * K + k0);
            float32x4_t c3 = vld1q_f32(C + static_cast<size_t>(n0 + 3u) * K + k0);
            for (uint32_t m = 0; m < M; ++m) {
                const float32x4_t av = vcvt_f32_f16(vld1_f16(A + static_cast<size_t>(m) * N + n0));
                const float32x4_t b0 = vcvt_f32_f16(vld1_f16(B + static_cast<size_t>(m) * K + k0));
                c0 = vfmaq_laneq_f32(c0, b0, av, 0);
                c1 = vfmaq_laneq_f32(c1, b0, av, 1);
                c2 = vfmaq_laneq_f32(c2, b0, av, 2);
                c3 = vfmaq_laneq_f32(c3, b0, av, 3);
            }
            vst1q_f32(C + static_cast<size_t>(n0 + 0u) * K + k0, c0);
            vst1q_f32(C + static_cast<size_t>(n0 + 1u) * K + k0, c1);
            vst1q_f32(C + static_cast<size_t>(n0 + 2u) * K + k0, c2);
            vst1q_f32(C + static_cast<size_t>(n0 + 3u) * K + k0, c3);
        }
        for (; k0 < K; ++k0) {
            float c0 = C[static_cast<size_t>(n0 + 0u) * K + k0];
            float c1 = C[static_cast<size_t>(n0 + 1u) * K + k0];
            float c2 = C[static_cast<size_t>(n0 + 2u) * K + k0];
            float c3 = C[static_cast<size_t>(n0 + 3u) * K + k0];
            for (uint32_t m = 0; m < M; ++m) {
                const float16_t* ar = A + static_cast<size_t>(m) * N + n0;
                const float b = static_cast<float>(B[static_cast<size_t>(m) * K + k0]);
                c0 += static_cast<float>(ar[0]) * b;
                c1 += static_cast<float>(ar[1]) * b;
                c2 += static_cast<float>(ar[2]) * b;
                c3 += static_cast<float>(ar[3]) * b;
            }
            C[static_cast<size_t>(n0 + 0u) * K + k0] = c0;
            C[static_cast<size_t>(n0 + 1u) * K + k0] = c1;
            C[static_cast<size_t>(n0 + 2u) * K + k0] = c2;
            C[static_cast<size_t>(n0 + 3u) * K + k0] = c3;
        }
    }
}

#else

struct Sme2Ticket {
    bool held = false;
    explicit Sme2Ticket(int = 2) {}
};
inline bool   available_f16() { return false; }
inline bool   available_bf16() { return false; }
inline size_t packed_u16_size(uint32_t, uint32_t) { return 0u; }
inline void   pack_rows_u16(const uint16_t*, uint32_t, uint32_t, uint16_t*) {}
inline void   pack_transposed_u16(const uint16_t*, uint32_t, uint32_t, uint16_t*) {}
inline void   transpose_rm_u16(const uint16_t*, uint32_t, uint32_t, uint16_t*) {}
inline void   f32_to_f16_bits(const float*, uint16_t*, size_t) {}
inline void   f32_to_bf16_bits(const float*, uint16_t*, size_t) {}
inline void   gemm_tn_acc_f16(uint32_t, uint32_t, uint32_t, const uint16_t*, const uint16_t*, float*) {}
inline void   gemm_tn_acc_bf16(uint32_t, uint32_t, uint32_t, const uint16_t*, const uint16_t*, float*) {}
inline void   gemm_nt_packed_f16(uint32_t, uint32_t, uint32_t, const uint16_t*, const uint16_t*, bool, float*) {}
inline void   gemm_nt_packed_bf16(uint32_t, uint32_t, uint32_t, const uint16_t*, const uint16_t*, bool, float*) {}
inline void   neon_gemm_nn_f16(uint32_t, uint32_t, uint32_t, const uint16_t*, const uint16_t*, bool, float*) {}
inline void   neon_gemm_tn_acc_f16(uint32_t, uint32_t, uint32_t, const uint16_t*, const uint16_t*, float*) {}

#endif

}  // namespace sme2
}  // namespace mp
