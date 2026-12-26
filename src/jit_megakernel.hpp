#pragma once
// Runtime JIT-fused T-step GPU Rollout Megakernel Compiler (Apple M4 / Apple9 GPU).
//
// Inlines the active Metal environment's step function (built-in Squared/Breakout/Snake or any --env-metal plugin)
// directly inside a persistent T-step policy + sampler + env-step + bootstrap compute kernel, collapsing 2*T + 2
// kernel dispatches (e.g. 66 dispatches/rollout for T=32, 49 for T=16 self-play) into ONE dispatch while keeping:
//   - Encoder / head weights preloaded in Threadgroup SRAM (<= 16 KB -> full 2 TGs/core occupancy on Apple M4),
//   - PCG32 policy RNG state pinned in VGPRs across all T steps (1 read + 1 write instead of 2*T),
//   - MinGRU 4-layer recurrent state h_carry[L][4] pinned in 16 VGPRs across all T steps (eliminating 33.5 MB/iter
//     of h_state DRAM read/write traffic + merging h_state -> h0_saved into the initial register load).

#include "metal_ctx.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace mp {

enum class JitMegaKind : uint32_t {
    None            = 0,
    MlpSingleH64    = 1,
    MlpSelfPlayH64  = 2,
    MinGruSingleH32 = 3,
};

struct MpJitParams {
    uint32_t B;
    uint32_t T;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t num_layers;
    uint32_t actor_out_dim;
    uint32_t h_layer_stride;
    uint32_t copy_from_prev;
    uint32_t do_boot;
    uint32_t lrn_use_rms;
    uint32_t opp_use_rms;
    uint32_t use_action_mask;
    uint32_t use_symlog;
    uint32_t deterministic;
    uint32_t w_enc_off;
    uint32_t b_enc_off;
    uint32_t w_blk_off[8];
    uint32_t b_blk_off[8];
    uint32_t w_act_off;
    uint32_t b_act_off;
    uint32_t w_crt_off;
    uint32_t b_crt_off;
    uint32_t zc_next;
    uint32_t w_blk_t_off;
    uint32_t w_enc_t_off;
    uint32_t b_loop_off;
    uint32_t g_loop_off;
    uint32_t loop_depth;
};

namespace jit_detail {

inline bool is_ident_char(char c) {
    const unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) != 0 || c == '_';
}

inline std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a])) != 0) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1])) != 0) --b;
    return s.substr(a, b - a);
}

// Replaces C/C++ comments and string/char literal interiors with spaces of equal length (preserving newlines and
// exact byte offsets into `src`).
inline std::string mask_comments_and_strings(const std::string& src) {
    std::string out = src;
    const size_t n  = src.size();
    size_t i        = 0;
    while (i < n) {
        if (i + 1 < n && src[i] == '/' && src[i + 1] == '/') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            while (i < n && src[i] != '\n') {
                out[i] = ' ';
                ++i;
            }
        } else if (i + 1 < n && src[i] == '/' && src[i + 1] == '*') {
            out[i] = ' ';
            out[i + 1] = ' ';
            i += 2;
            while (i < n) {
                if (i + 1 < n && src[i] == '*' && src[i + 1] == '/') {
                    out[i] = ' ';
                    out[i + 1] = ' ';
                    i += 2;
                    break;
                }
                if (src[i] != '\n') out[i] = ' ';
                ++i;
            }
        } else if (src[i] == '"' || src[i] == '\'') {
            const char q = src[i];
            ++i;
            while (i < n && src[i] != q) {
                if (src[i] == '\\' && i + 1 < n) {
                    if (src[i] != '\n') out[i] = ' ';
                    ++i;
                }
                if (src[i] != '\n') out[i] = ' ';
                ++i;
            }
            if (i < n) ++i;
        } else {
            ++i;
        }
    }
    return out;
}

inline bool contains_whole_word(const std::string& masked, const char* word) {
    const size_t wlen = std::strlen(word);
    size_t pos        = 0;
    while ((pos = masked.find(word, pos)) != std::string::npos) {
        const bool ok_l = (pos == 0) || !is_ident_char(masked[pos - 1]);
        const bool ok_r = (pos + wlen >= masked.size()) || !is_ident_char(masked[pos + wlen]);
        if (ok_l && ok_r) return true;
        pos += wlen;
    }
    return false;
}

// Locates `kernel void <step_fn_name>(...) { ... }` in `base_src` and emits:
//   1. `static inline void mp_jit_raw_env_step(...) { <body> }`
//   2. `static inline void mp_jit_call_env_step(b0..b8, tid)` with exact pointer casts on buffer(0) & buffer(1).
inline bool extract_inline_env_step(const std::string& base_src, const std::string& step_fn_name,
                                    std::string* out_wrapper) {
    const std::string masked = mask_comments_and_strings(base_src);
    const size_t n           = masked.size();
    size_t pos               = 0;
    size_t paren_open        = std::string::npos;

    while ((pos = masked.find("kernel", pos)) != std::string::npos) {
        if (pos > 0 && is_ident_char(masked[pos - 1])) {
            pos += 6;
            continue;
        }
        size_t p = pos + 6;
        if (p >= n || is_ident_char(masked[p])) {
            pos = p;
            continue;
        }
        while (p < n && std::isspace(static_cast<unsigned char>(masked[p])) != 0) ++p;
        if (masked.compare(p, 4, "void") != 0 || (p + 4 < n && is_ident_char(masked[p + 4]))) {
            pos = p;
            continue;
        }
        p += 4;
        while (p < n && std::isspace(static_cast<unsigned char>(masked[p])) != 0) ++p;
        if (masked.compare(p, step_fn_name.size(), step_fn_name) != 0 ||
            (p + step_fn_name.size() < n && is_ident_char(masked[p + step_fn_name.size()]))) {
            pos = p;
            continue;
        }
        p += step_fn_name.size();
        while (p < n && std::isspace(static_cast<unsigned char>(masked[p])) != 0) ++p;
        if (p < n && masked[p] == '(') {
            paren_open = p;
            break;
        }
        pos = p;
    }
    if (paren_open == std::string::npos) return false;

    int depth         = 1;
    size_t paren_close = paren_open + 1;
    while (paren_close < n && depth > 0) {
        if (masked[paren_close] == '(') ++depth;
        else if (masked[paren_close] == ')') --depth;
        if (depth == 0) break;
        ++paren_close;
    }
    if (depth != 0) return false;

    size_t body_open = paren_close + 1;
    while (body_open < n && std::isspace(static_cast<unsigned char>(masked[body_open])) != 0) ++body_open;
    if (body_open >= n || masked[body_open] != '{') return false;

    depth             = 1;
    size_t body_close = body_open + 1;
    while (body_close < n && depth > 0) {
        if (masked[body_close] == '{') ++depth;
        else if (masked[body_close] == '}') --depth;
        if (depth == 0) break;
        ++body_close;
    }
    if (depth != 0) return false;

    const std::string masked_body = masked.substr(body_open + 1, body_close - body_open - 1);
    if (contains_whole_word(masked_body, "threadgroup") ||
        contains_whole_word(masked_body, "threadgroup_barrier") ||
        contains_whole_word(masked_body, "simdgroup_barrier")) {
        return false;
    }

    const std::string params_clean = masked.substr(paren_open + 1, paren_close - paren_open - 1);
    std::vector<std::string> raw_params;
    {
        int pdepth   = 0;
        int bdepth   = 0;
        size_t start = 0;
        for (size_t i = 0; i <= params_clean.size(); ++i) {
            const bool at_end = (i == params_clean.size());
            const char c      = at_end ? ',' : params_clean[i];
            if (!at_end) {
                if (c == '(') ++pdepth;
                else if (c == ')') --pdepth;
                else if (c == '[') ++bdepth;
                else if (c == ']') --bdepth;
            }
            if (c == ',' && pdepth == 0 && bdepth == 0) {
                const std::string tok = trim_ws(params_clean.substr(start, i - start));
                if (!tok.empty()) raw_params.push_back(tok);
                start = i + 1;
            }
        }
    }
    if (raw_params.empty()) return false;

    std::vector<std::string> clean_decls;
    std::vector<std::string> call_args;
    bool saw_tid = false;

    for (const std::string& rp : raw_params) {
        const size_t attr_l = rp.find("[[");
        const size_t attr_r = (attr_l != std::string::npos) ? rp.find("]]", attr_l + 2) : std::string::npos;
        if (attr_l == std::string::npos || attr_r == std::string::npos) return false;
        const std::string attr = trim_ws(rp.substr(attr_l + 2, attr_r - (attr_l + 2)));

        std::string decl = rp.substr(0, attr_l) + " " + rp.substr(attr_r + 2);
        // Strip any secondary [[...]] attribute if present.
        while (true) {
            const size_t l2 = decl.find("[[");
            if (l2 == std::string::npos) break;
            const size_t r2 = decl.find("]]", l2 + 2);
            if (r2 == std::string::npos) return false;
            decl = decl.substr(0, l2) + " " + decl.substr(r2 + 2);
        }
        decl = trim_ws(decl);
        if (decl.empty()) return false;

        // Split `<type_part> <ident>`.
        size_t id_end = decl.size();
        size_t id_beg = id_end;
        while (id_beg > 0 && is_ident_char(decl[id_beg - 1])) --id_beg;
        if (id_beg == id_end || id_beg == 0) return false;
        const std::string type_part = trim_ws(decl.substr(0, id_beg));
        if (type_part.empty()) return false;

        if (attr == "thread_position_in_grid") {
            if (type_part != "uint" && type_part != "uint32_t" &&
                type_part != "const uint" && type_part != "const uint32_t") {
                return false;
            }
            saw_tid = true;
            clean_decls.push_back(decl);
            call_args.push_back("tid");
        } else if (attr.rfind("buffer(", 0) == 0 && attr.back() == ')') {
            const std::string num_s = trim_ws(attr.substr(7, attr.size() - 8));
            if (num_s.empty()) return false;
            char* endp = nullptr;
            const unsigned long idx = std::strtoul(num_s.c_str(), &endp, 10);
            if (endp == num_s.c_str() || *endp != '\0' || idx > 8UL) return false;
            clean_decls.push_back(decl);
            if (idx == 0UL) {
                call_args.push_back("((" + type_part + ")b0)");
            } else if (idx == 1UL) {
                call_args.push_back("((" + type_part + ")b1)");
            } else {
                call_args.push_back("b" + std::to_string(idx));
            }
        } else {
            return false;
        }
    }
    if (!saw_tid) return false;

    const std::string exact_body = base_src.substr(body_open + 1, body_close - body_open - 1);
    std::ostringstream oss;
    oss << "\n// === MetalPuffer Runtime JIT Inlined Environment Step ===\n";
    oss << "static inline void mp_jit_raw_env_step(";
    for (size_t i = 0; i < clean_decls.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << clean_decls[i];
    }
    oss << ") {" << exact_body << "}\n\n";
    oss << "static inline void mp_jit_call_env_step(\n"
        << "    device void*              b0,\n"
        << "    device const void*        b1,\n"
        << "    device half*              b2,\n"
        << "    device float*             b3,\n"
        << "    device float*             b4,\n"
        << "    device EpisodeStatsBuf*   b5,\n"
        << "    constant EnvKernelParams& b6,\n"
        << "    device uint8_t*           b7,\n"
        << "    device half*              b8,\n"
        << "    uint                      tid\n"
        << ") {\n"
        << "    (void)b0; (void)b1; (void)b2; (void)b3; (void)b4; (void)b5; (void)b6; (void)b7; (void)b8; (void)tid;\n"
        << "    mp_jit_raw_env_step(";
    for (size_t i = 0; i < call_args.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << call_args[i];
    }
    oss << ");\n}\n";
    *out_wrapper = oss.str();
    return true;
}

inline std::string emit_common_jit_preamble(uint32_t K_obs, uint32_t L, uint32_t O, uint32_t T,
                                            bool has_mask, bool use_symlog, bool hl_gauss, bool rms_norm,
                                            uint32_t R_loop = 1u) {
    const uint32_t K8        = (K_obs + 7u) & ~7u;
    const uint32_t K_c0      = std::min(64u, K8);
    const uint32_t K_stride  = K8 + 4u;
    const uint32_t mask_cols = has_mask ? O : 1u;
    std::ostringstream oss;
    oss << "\n#define MP_JIT_K_OBS     " << K_obs << "u\n"
        << "#define MP_JIT_K8        " << K8 << "u\n"
        << "#define MP_JIT_K_C0      " << K_c0 << "u\n"
        << "#define MP_JIT_K4        " << (K_obs >> 2u) << "u\n"
        << "#define MP_JIT_K8_4      " << (K8 >> 2u) << "u\n"
        << "#define MP_JIT_K_STRIDE  " << K_stride << "u\n"
        << "#define MP_JIT_L         " << L << "u\n"
        << "#define MP_JIT_R         " << std::max(1u, R_loop) << "u\n"
        << "#define MP_JIT_O         " << O << "u\n"
        << "#define MP_JIT_T         " << T << "u\n"
        << "#define MP_JIT_HAS_MASK  " << (has_mask ? 1u : 0u) << "u\n"
        << "#define MP_JIT_SYMLOG    " << (use_symlog ? 1u : 0u) << "u\n"
        << "#define MP_JIT_HL_GAUSS  " << (hl_gauss ? 1u : 0u) << "u\n"
        << "#define MP_JIT_RMS_NORM  " << (rms_norm ? 1u : 0u) << "u\n"
        << "#define MP_JIT_MASK_COLS " << mask_cols << "u\n\n";

    oss << R"MSL(
typedef struct {
    uint32_t B;
    uint32_t T;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t num_layers;
    uint32_t actor_out_dim;
    uint32_t h_layer_stride;
    uint32_t copy_from_prev;
    uint32_t do_boot;
    uint32_t lrn_use_rms;
    uint32_t opp_use_rms;
    uint32_t use_action_mask;
    uint32_t use_symlog;
    uint32_t deterministic;
    uint32_t w_enc_off;
    uint32_t b_enc_off;
    uint32_t w_blk_off[8];
    uint32_t b_blk_off[8];
    uint32_t w_act_off;
    uint32_t b_act_off;
    uint32_t w_crt_off;
    uint32_t b_crt_off;
    uint32_t zc_next;
    uint32_t w_blk_t_off;
    uint32_t w_enc_t_off;
    uint32_t b_loop_off;
    uint32_t g_loop_off;
    uint32_t loop_depth;
} MpJitParams;

static inline float2 mp_jit_sigmoid2(float2 x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

static inline float2 mp_jit_tanh2(float2 x) {
    const float2 ax = fabs(x);
    const float2 e  = fast::exp(-2.0f * ax);
    return copysign((1.0f - e) / (1.0f + e), x);
}

static inline float mp_jit_symexp(float x) {
    return copysign(fast::exp(min(fabs(x), 20.0f)) - 1.0f, x);
}

static inline ushort mp_jit_lane_of(uint r, uint p) {
    return (ushort)(((r & 4u) << 2) | ((p & 2u) << 2) | ((r & 3u) << 1) | (p & 1u));
}

static inline float mp_jit_rmsnorm_inv_rms(thread const float2 (&u)[4]) {
    float ss = dot(u[0], u[0]) + dot(u[1], u[1]) + dot(u[2], u[2]) + dot(u[3], u[3]);
    ss += simd_shuffle_xor(ss, 1u);
    ss += simd_shuffle_xor(ss, 8u);
    return rsqrt(ss * (1.0f / 32.0f) + 1e-5f);
}

static inline float mp_jit_hl_gauss_eval_sX(
    threadgroup const half* sX,
    device const half*      W_crt,
    device const float*     b_crt,
    uint                    sgid,
    uint                    fr_c,
    uint                    lane
) {
    simdgroup_float8x8 acc_c[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) acc_c[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 8u) {
        simdgroup_half8x8 af;
        simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 bf;
            simdgroup_load(bf, W_crt + (size_t)(j * 8u) * 32u + kk, 32u, ulong2(0), true);
            simdgroup_multiply_accumulate(acc_c[j], af, bf, acc_c[j]);
        }
    }
    float2 z_p[4];
    float max_z = -1e30f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = j * 8u + fr_c;
        z_p[j] = reinterpret_cast<thread float2&>(acc_c[j].thread_elements()) + float2(b_crt[c], b_crt[c + 1u]);
        max_z  = max(max_z, max(z_p[j].x, z_p[j].y));
    }
    max_z = max(max_z, simd_shuffle_xor(max_z, 1u));
    max_z = max(max_z, simd_shuffle_xor(max_z, 8u));

    float sum_e  = 0.0f;
    float sum_ec = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint   c   = j * 8u + fr_c;
        const float2 ctr = float2(HL_V_MIN + (float(c) + 0.5f) * HL_DELTA,
                                  HL_V_MIN + (float(c) + 1.5f) * HL_DELTA);
        const float2 ev  = fast::exp(z_p[j] - max_z);
        sum_e  += ev.x + ev.y;
        sum_ec += dot(ev, ctr);
    }
    sum_e  += simd_shuffle_xor(sum_e, 1u);
    sum_e  += simd_shuffle_xor(sum_e, 8u);
    sum_ec += simd_shuffle_xor(sum_ec, 1u);
    sum_ec += simd_shuffle_xor(sum_ec, 8u);
    const float v_row = sum_ec / max(sum_e, 1e-20f);
    return simd_shuffle(v_row, mp_jit_lane_of(min(lane, 7u), 0u));
}

static inline half4 mp_jit_load_obs4(
    device const half*  obs,
    device const float* rms_mean,
    device const float* rms_inv_std,
    uint gr, uint gc, uint B, uint obs_dim, uint use_rms
) {
    if (gr >= B || gc >= MP_JIT_K_OBS) return half4(0.0h);
    const half4 raw = *(device const half4*)(obs + (size_t)gr * MP_JIT_K_OBS + gc);
    if (use_rms == 0u) return raw;
    const float4 v = float4(raw);
    float4 out     = float4(0.0f);
    if (gc + 0u < obs_dim) out.x = clamp((v.x - rms_mean[gc + 0u]) * rms_inv_std[gc + 0u], -10.0f, 10.0f);
    if (gc + 1u < obs_dim) out.y = clamp((v.y - rms_mean[gc + 1u]) * rms_inv_std[gc + 1u], -10.0f, 10.0f);
    if (gc + 2u < obs_dim) out.z = clamp((v.z - rms_mean[gc + 2u]) * rms_inv_std[gc + 2u], -10.0f, 10.0f);
    if (gc + 3u < obs_dim) out.w = clamp((v.w - rms_mean[gc + 3u]) * rms_inv_std[gc + 3u], -10.0f, 10.0f);
    return half4(out);
}

static inline void mp_jit_sample_disc(
    thread const float*   lg,
    float                 val,
    uint                  agent_id,
    uint                  step_base,
    uint                  deterministic,
    device const uint8_t* step_masks,
    thread Pcg32&         rng,
    device int32_t*       actions,
    device float*         logprobs,
    device float*         values
) {
#if MP_JIT_HAS_MASK
    bool any_legal = false;
    #pragma unroll
    for (uint a = 0u; a < MP_JIT_O; ++a) {
        if (step_masks[agent_id * MP_JIT_O + a] != 0u) any_legal = true;
    }
    const bool apply_m = any_legal;
#else
    (void)step_masks;
    const bool apply_m = false;
#endif
    float max_l  = -1e30f;
    uint  argmax = 0u;
    #pragma unroll
    for (uint a = 0u; a < MP_JIT_O; ++a) {
#if MP_JIT_HAS_MASK
        const bool legal = !apply_m || (step_masks[agent_id * MP_JIT_O + a] != 0u);
#else
        const bool legal = true;
#endif
        if (legal && lg[a] > max_l) {
            max_l  = lg[a];
            argmax = a;
        }
    }
    float sum_e = 0.0f;
    float pr[MP_JIT_O];
    #pragma unroll
    for (uint a = 0u; a < MP_JIT_O; ++a) {
#if MP_JIT_HAS_MASK
        const bool legal = !apply_m || (step_masks[agent_id * MP_JIT_O + a] != 0u);
#else
        const bool legal = true;
#endif
        const float ev = legal ? fast::exp(lg[a] - max_l) : 0.0f;
        pr[a]  = ev;
        sum_e += ev;
    }
    const float lse = max_l + fast::log(sum_e);
    uint chosen     = argmax;
    if (deterministic == 0u) {
        const float inv_s = 1.0f / sum_e;
        const float u     = pcg32_uniform(&rng);
        float cdf         = 0.0f;
        bool  picked      = false;
        #pragma unroll
        for (uint a = 0u; a < MP_JIT_O; ++a) {
            if (!picked && pr[a] > 0.0f) {
                cdf += pr[a] * inv_s;
                if (u < cdf) {
                    chosen = a;
                    picked = true;
                }
            }
        }
    }
    float chosen_lg = lg[0];
    #pragma unroll
    for (uint a = 1u; a < MP_JIT_O; ++a) {
        if (chosen == a) chosen_lg = lg[a];
    }
    const size_t out_idx = (size_t)step_base + agent_id;
    actions[out_idx]  = (int32_t)chosen;
    logprobs[out_idx] = chosen_lg - lse;
    values[out_idx]   = val;
}
)MSL";
    return oss.str();
}

inline std::string emit_kernel_signature() {
    return R"MSL(
kernel void mp_jit_rollout_megakernel(
    device void*              env_states      [[buffer(0)]],
    device half*              obs             [[buffer(1)]],
    device half*              prev_obs        [[buffer(2)]],
    device int32_t*           actions         [[buffer(3)]],
    device float*             logprobs        [[buffer(4)]],
    device float*             values          [[buffer(5)]],
    device float*             rewards         [[buffer(6)]],
    device float*             dones           [[buffer(7)]],
    device float*             prev_dones      [[buffer(8)]],
    device uint8_t*           masks           [[buffer(9)]],
    device uint8_t*           prev_masks      [[buffer(10)]],
    device float*             last_value      [[buffer(11)]],
    device Pcg32*             rngs            [[buffer(12)]],
    device EpisodeStatsBuf*   stats           [[buffer(13)]],
    device const half*        weights_f16     [[buffer(14)]],
    device const float*       weights_f32     [[buffer(15)]],
    device const float*       rms_mean        [[buffer(16)]],
    device const float*       rms_inv_std     [[buffer(17)]],
    device void*              buf18           [[buffer(18)]],
    device void*              buf19           [[buffer(19)]],
    device const float*       buf20           [[buffer(20)]],
    device const float*       buf21           [[buffer(21)]],
    constant EnvKernelParams& ep              [[buffer(22)]],
    constant MpJitParams&     mp              [[buffer(23)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
)
)MSL";
}

// Generator A: Single-Agent MLP H=64, L=1..4, K_obs<=64, discrete 1-branch O<=8.
inline std::string emit_mlp_single_h64_body() {
    return emit_kernel_signature() + R"MSL({
    (void)buf18; (void)buf19; (void)buf20; (void)buf21;
    const uint B  = mp.B;
    const uint m0 = tgid * 64u;
    if (m0 >= B) return;

    const uint sg_m = sgid >> 1;
    const uint sg_n = sgid & 1u;
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    // <= 15,560 B for K_obs <= 40 (full 2 TGs/core on Apple M4).
    threadgroup half sX[64u * 68u];
    threadgroup half sWenc[64u * MP_JIT_K_STRIDE];
    threadgroup half sWhead[(MP_JIT_O + 1u) * 68u];

    if (mp.copy_from_prev != 0u) {
        for (uint idx = lid; idx < 64u * MP_JIT_K4; idx += 256u) {
            const uint r  = idx / MP_JIT_K4;
            const uint c4 = (idx % MP_JIT_K4) * 4u;
            if (m0 + r < B) {
                *(device half4*)(obs + (size_t)(m0 + r) * MP_JIT_K_OBS + c4) =
                    *(device const half4*)(prev_obs + (size_t)(m0 + r) * MP_JIT_K_OBS + c4);
            }
        }
        if (lid < 64u && (m0 + lid) < B) {
            dones[m0 + lid] = prev_dones[m0 + lid];
        }
#if MP_JIT_HAS_MASK
        for (uint idx = lid; idx < 64u * MP_JIT_O; idx += 256u) {
            const uint r = idx / MP_JIT_O;
            const uint c = idx % MP_JIT_O;
            if (m0 + r < B) {
                masks[(size_t)(m0 + r) * MP_JIT_O + c] = prev_masks[(size_t)(m0 + r) * MP_JIT_O + c];
            }
        }
#else
        (void)prev_masks;
#endif
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Preload W_enc and Actor/Critic head weights into SRAM ONCE across all T steps + bootstrap.
    {
        device const half* W_enc = weights_f16 + mp.w_enc_off;
        for (uint idx = lid; idx < 64u * MP_JIT_K8_4; idx += 256u) {
            const uint r  = idx / MP_JIT_K8_4;
            const uint c4 = (idx % MP_JIT_K8_4) * 4u;
            *(threadgroup half4*)(sWenc + r * MP_JIT_K_STRIDE + c4) =
                (c4 < MP_JIT_K_OBS) ? *(device const half4*)(W_enc + (size_t)r * MP_JIT_K_OBS + c4) : half4(0.0h);
        }
        device const half* W_act = weights_f16 + mp.w_act_off;
        device const half* W_crt = weights_f16 + mp.w_crt_off;
        for (uint idx = lid; idx < (MP_JIT_O + 1u) * 16u; idx += 256u) {
            const uint r  = idx >> 4;
            const uint c4 = (idx & 15u) * 4u;
            device const half* src = (r < MP_JIT_O) ? (W_act + (size_t)r * 64u + c4) : (W_crt + c4);
            *(threadgroup half4*)(sWhead + r * 68u + c4) = *(device const half4*)src;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint e   = lid >> 2;
    const uint sub = lid & 3u;
    const uint b   = m0 + e;
    const uint d0  = sub * 16u;

    Pcg32 my_rng{0ULL, 0ULL};
    if (b < B && sub == 0u) my_rng = rngs[b];

    device const float* b_enc = weights_f32 + mp.b_enc_off;
    device const float* b_act = weights_f32 + mp.b_act_off;
    const float b_crt_val     = weights_f32[mp.b_crt_off];

    for (uint t = 0u; t < MP_JIT_T; ++t) {
        device const half* obs_t = obs + (size_t)t * B * MP_JIT_K_OBS;
        for (uint idx = lid; idx < 64u * MP_JIT_K8_4; idx += 256u) {
            const uint r  = idx / MP_JIT_K8_4;
            const uint c4 = (idx % MP_JIT_K8_4) * 4u;
            *(threadgroup half4*)(sX + r * MP_JIT_K_STRIDE + c4) =
                mp_jit_load_obs4(obs_t, rms_mean, rms_inv_std, m0 + r, c4, B, mp.obs_dim, mp.lrn_use_rms);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Encoder MMA (sX @ sWenc^T + b_enc -> SiLU)
        {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < MP_JIT_K8; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], sWenc + (sg_n * 32u + j * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(b_enc[c], b_enc[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Trunk MLP Layers
        for (uint l = 0u; l < MP_JIT_L; ++l) {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            device const half* W_blk   = weights_f16 + mp.w_blk_off[l];
            device const half* W_blk_T = (l == 0u && mp.w_blk_t_off != 0u) ? (weights_f16 + mp.w_blk_t_off) : nullptr;
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
                if (W_blk_T != nullptr) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk_T + (size_t)kk * 64u + (sg_n * 32u + j * 8u), 64u);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * 64u + kk, 64u, ulong2(0), true);
                }
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device const float* b_blk = weights_f32 + mp.b_blk_off[l];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Actor & Critic Heads from SRAM + Register-RNG Sampling
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        if (b < B) {
            threadgroup const half* xe = sX + e * 68u + d0;
            x0 = float4(*(threadgroup const half4*)(xe + 0u));
            x1 = float4(*(threadgroup const half4*)(xe + 4u));
            x2 = float4(*(threadgroup const half4*)(xe + 8u));
            x3 = float4(*(threadgroup const half4*)(xe + 12u));
        }
        threadgroup const half* wc = sWhead + MP_JIT_O * 68u + d0;
        float acc_v = dot(x0, float4(*(threadgroup const half4*)(wc + 0u)))
                    + dot(x1, float4(*(threadgroup const half4*)(wc + 4u)))
                    + dot(x2, float4(*(threadgroup const half4*)(wc + 8u)))
                    + dot(x3, float4(*(threadgroup const half4*)(wc + 12u)));
        acc_v += simd_shuffle_xor(acc_v, 1u);
        acc_v += simd_shuffle_xor(acc_v, 2u);
        float val = acc_v + b_crt_val;
#if MP_JIT_SYMLOG
        val = mp_jit_symexp(val);
#endif
        float lg[MP_JIT_O];
        #pragma unroll
        for (uint a = 0u; a < MP_JIT_O; ++a) {
            threadgroup const half* wa = sWhead + a * 68u + d0;
            float acc_a = dot(x0, float4(*(threadgroup const half4*)(wa + 0u)))
                        + dot(x1, float4(*(threadgroup const half4*)(wa + 4u)))
                        + dot(x2, float4(*(threadgroup const half4*)(wa + 8u)))
                        + dot(x3, float4(*(threadgroup const half4*)(wa + 12u)));
            acc_a += simd_shuffle_xor(acc_a, 1u);
            acc_a += simd_shuffle_xor(acc_a, 2u);
            lg[a] = acc_a + b_act[a];
        }
        if (b < B && sub == 0u) {
            mp_jit_sample_disc(lg, val, b, t * B, mp.deterministic,
                               masks + (size_t)t * B * MP_JIT_MASK_COLS,
                               my_rng, actions, logprobs, values);
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // 4. Inlined Environment Step (zero-copy boundary writes step T directly to next_sl!)
        if (lid < 64u && (m0 + lid) < B) {
            if (mp.zc_next != 0u && (t + 1u == MP_JIT_T)) {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    prev_obs,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    prev_masks,
                    nullptr,
                    m0 + lid
                );
                prev_dones[m0 + lid] = dones[(size_t)MP_JIT_T * B + m0 + lid];
            } else {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    obs + (size_t)(t + 1u) * B * MP_JIT_K_OBS,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    masks + (size_t)(t + 1u) * B * MP_JIT_MASK_COLS,
                    nullptr,
                    m0 + lid
                );
            }
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (b < B && sub == 0u) rngs[b] = my_rng;

    // 5. Bootstrap Value on obs[T]
    if (mp.do_boot != 0u) {
        device const half* obs_T = (mp.zc_next != 0u) ? prev_obs : (obs + (size_t)MP_JIT_T * B * MP_JIT_K_OBS);
        for (uint idx = lid; idx < 64u * MP_JIT_K8_4; idx += 256u) {
            const uint r  = idx / MP_JIT_K8_4;
            const uint c4 = (idx % MP_JIT_K8_4) * 4u;
            *(threadgroup half4*)(sX + r * MP_JIT_K_STRIDE + c4) =
                mp_jit_load_obs4(obs_T, rms_mean, rms_inv_std, m0 + r, c4, B, mp.obs_dim, mp.lrn_use_rms);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kk = 0u; kk < MP_JIT_K8; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], sWenc + (sg_n * 32u + j * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(b_enc[c], b_enc[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint l = 0u; l < MP_JIT_L; ++l) {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const half* W_blk   = weights_f16 + mp.w_blk_off[l];
            device const half* W_blk_T = (l == 0u && mp.w_blk_t_off != 0u) ? (weights_f16 + mp.w_blk_t_off) : nullptr;
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
                if (W_blk_T != nullptr) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk_T + (size_t)kk * 64u + (sg_n * 32u + j * 8u), 64u);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * 64u + kk, 64u, ulong2(0), true);
                }
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device const float* b_blk = weights_f32 + mp.b_blk_off[l];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        if (b < B) {
            threadgroup const half* xe = sX + e * 68u + d0;
            x0 = float4(*(threadgroup const half4*)(xe + 0u));
            x1 = float4(*(threadgroup const half4*)(xe + 4u));
            x2 = float4(*(threadgroup const half4*)(xe + 8u));
            x3 = float4(*(threadgroup const half4*)(xe + 12u));
        }
        threadgroup const half* wc = sWhead + MP_JIT_O * 68u + d0;
        float acc_v = dot(x0, float4(*(threadgroup const half4*)(wc + 0u)))
                    + dot(x1, float4(*(threadgroup const half4*)(wc + 4u)))
                    + dot(x2, float4(*(threadgroup const half4*)(wc + 8u)))
                    + dot(x3, float4(*(threadgroup const half4*)(wc + 12u)));
        acc_v += simd_shuffle_xor(acc_v, 1u);
        acc_v += simd_shuffle_xor(acc_v, 2u);
        float val = acc_v + b_crt_val;
#if MP_JIT_SYMLOG
        val = mp_jit_symexp(val);
#endif
        if (b < B && sub == 0u) last_value[b] = val;
    }
}
)MSL";
}

// Generator A2: Single-Agent 64-Env/TG MLP H=64 for K_obs <= 128 AND/OR Looped-Depth Residual MLP R=1..4.
// Uses 18.1 KB SRAM (sX[64, 68] + sWblk[64, 68] + sWhead[O+1, 68]), reads pre-transposed W_enc^T [K8, 64] directly from
// L1 cache with zero staging barriers when unnormalized, pins W_blk[0] & actor/critic heads in SRAM across all T steps
// x R residual passes, and executes env_step across 2 full 32-lane simdgroups (64 threads/TG).
inline std::string emit_mlp_single_h64_ext_body() {
    std::string pre = R"MSL(
static inline void mp_jit_mlp_ext_forward_tile(
    device const half*      obs_src,
    device const half*      weights_f16,
    device const float*     weights_f32,
    device const float*     rms_mean,
    device const float*     rms_inv_std,
    constant MpJitParams&   mp,
    threadgroup half*       sX,
    threadgroup const half* sWblk,
    uint m0, uint B, uint sg_m, uint sg_n, uint fr_r, uint fr_c, uint lid
) {
    device const float* b_enc = weights_f32 + mp.b_enc_off;

    // 1. Encoder MMA (direct L1 W_enc^T when unnormalized & aligned, otherwise <= 2 streamed [64, 64] obs chunks)
    {
        simdgroup_float8x8 acc[2][4];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const bool has_wt     = (mp.w_enc_t_off != 0u);
        const bool direct_obs = (mp.lrn_use_rms == 0u) && has_wt && (m0 + 64u <= B) && ((MP_JIT_K_OBS & 7u) == 0u);
        if (direct_obs) {
            device const half* W_enc_T = weights_f16 + mp.w_enc_t_off;
            #pragma unroll
            for (uint kk = 0u; kk < MP_JIT_K_OBS; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], obs_src + (size_t)(m0 + sg_m * 16u + i * 8u) * MP_JIT_K_OBS + kk, MP_JIT_K_OBS);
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
            device const half* W_enc   = weights_f16 + mp.w_enc_off;
            device const half* W_enc_T = weights_f16 + mp.w_enc_t_off;
            for (uint idx = lid; idx < 1024u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = (idx & 15u) * 4u;
                *(threadgroup half4*)(sX + r * 68u + c4) =
                    mp_jit_load_obs4(obs_src, rms_mean, rms_inv_std, m0 + r, c4, B, mp.obs_dim, mp.lrn_use_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < MP_JIT_K_C0; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
                if (has_wt) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_enc_T + (size_t)kk * 64u + sg_n * 32u + j * 8u, 64u);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_enc + (size_t)(sg_n * 32u + j * 8u) * MP_JIT_K_OBS + kk, MP_JIT_K_OBS, ulong2(0), true);
                }
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }

#if MP_JIT_K8 > 64u
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = lid; idx < 1024u; idx += 256u) {
                const uint r  = idx >> 4;
                const uint c4 = (idx & 15u) * 4u;
                *(threadgroup half4*)(sX + r * 68u + c4) =
                    mp_jit_load_obs4(obs_src, rms_mean, rms_inv_std, m0 + r, 64u + c4, B, mp.obs_dim, mp.lrn_use_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 64u; kk < MP_JIT_K8; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + (kk - 64u), 68u);
                if (has_wt) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_enc_T + (size_t)kk * 64u + sg_n * 32u + j * 8u, 64u);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_enc + (size_t)(sg_n * 32u + j * 8u) * MP_JIT_K_OBS + kk, MP_JIT_K_OBS, ulong2(0), true);
                }
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = sg_n * 32u + j * 8u + fr_c;
            const float2 bv = float2(b_enc[c], b_enc[c + 1u]);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Trunk MLP Layers (layer 0 100% SRAM-pinned in sWblk[64, 68]!)
#if MP_JIT_R == 1u
    for (uint l = 0u; l < MP_JIT_L; ++l) {
        simdgroup_float8x8 acc[2][4];
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i)
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_blk_l = weights_f16 + mp.w_blk_off[l];
        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 af[2], bf[4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
            if (l == 0u) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], sWblk + (sg_n * 32u + j * 8u) * 68u + kk, 68u, ulong2(0), true);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], W_blk_l + (size_t)(sg_n * 32u + j * 8u) * 64u + kk, 64u, ulong2(0), true);
            }
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* b_blk = weights_f32 + mp.b_blk_off[l];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = sg_n * 32u + j * 8u + fr_c;
            const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    #pragma unroll
    for (uint r_idx = 0u; r_idx < MP_JIT_R; ++r_idx) {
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
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf[j], sWblk + (sg_n * 32u + j * 8u) * 68u + kk, 68u, ulong2(0), true);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* br = (r_idx == 0u) ? (weights_f32 + mp.b_blk_off[0])
                                               : (weights_f32 + mp.b_loop_off + (r_idx - 1u) * 64u);
        device const float* gr = weights_f32 + mp.g_loop_off + r_idx * 64u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = sg_n * 32u + j * 8u + fr_c;
            const float2 bv = float2(br[c], br[c + 1u]);
            const float2 gv = float2(gr[c], gr[c + 1u]);
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint   off = (sg_m * 16u + i * 8u + fr_r) * 68u + c;
                const float2 u   = float2(half2(reinterpret_cast<thread float2&>(acc[i][j].thread_elements()))) + bv;
                const float2 hp  = float2(*(threadgroup const half2*)(sX + off));
                *(threadgroup half2*)(sX + off) = half2(hp + gv * (u * mp_jit_sigmoid2(u)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}
)MSL";

    return pre + emit_kernel_signature() + R"MSL({
    (void)buf18; (void)buf19; (void)buf20; (void)buf21;
    const uint B  = mp.B;
    const uint m0 = tgid * 64u;
    if (m0 >= B) return;

    const uint sg_m = sgid >> 1;
    const uint sg_n = sgid & 1u;
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    // 18.1 KB <= 32,768 B Apple9 SRAM: sX[64, 68] + sWblk[64, 68] + sWhead[O+1, 68] pinned across all T x R steps!
    threadgroup half sX[64u * 68u];
    threadgroup half sWblk[64u * 68u];
    threadgroup half sWhead[(MP_JIT_O + 1u) * 68u];

    if (mp.copy_from_prev != 0u) {
        for (uint idx = lid; idx < 64u * MP_JIT_K4; idx += 256u) {
            const uint r  = idx / MP_JIT_K4;
            const uint c4 = (idx % MP_JIT_K4) * 4u;
            if (m0 + r < B) {
                *(device half4*)(obs + (size_t)(m0 + r) * MP_JIT_K_OBS + c4) =
                    *(device const half4*)(prev_obs + (size_t)(m0 + r) * MP_JIT_K_OBS + c4);
            }
        }
        if (lid < 64u && (m0 + lid) < B) {
            dones[m0 + lid] = prev_dones[m0 + lid];
        }
#if MP_JIT_HAS_MASK
        for (uint idx = lid; idx < 64u * MP_JIT_O; idx += 256u) {
            const uint r = idx / MP_JIT_O;
            const uint c = idx % MP_JIT_O;
            if (m0 + r < B) {
                masks[(size_t)(m0 + r) * MP_JIT_O + c] = prev_masks[(size_t)(m0 + r) * MP_JIT_O + c];
            }
        }
#else
        (void)prev_masks;
#endif
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Preload W_blk[0], W_actor, and W_critic into SRAM ONCE for all T steps!
    {
        device const half* W_blk0 = weights_f16 + mp.w_blk_off[0];
        for (uint idx = lid; idx < 1024u; idx += 256u) {
            const uint r  = idx >> 4;
            const uint c4 = (idx & 15u) * 4u;
            *(threadgroup half4*)(sWblk + r * 68u + c4) = *(device const half4*)(W_blk0 + r * 64u + c4);
        }
        device const half* W_act = weights_f16 + mp.w_act_off;
        device const half* W_crt = weights_f16 + mp.w_crt_off;
        for (uint idx = lid; idx < (MP_JIT_O + 1u) * 16u; idx += 256u) {
            const uint r  = idx >> 4;
            const uint c4 = (idx & 15u) * 4u;
            device const half* src = (r < MP_JIT_O) ? (W_act + (size_t)r * 64u + c4) : (W_crt + c4);
            *(threadgroup half4*)(sWhead + r * 68u + c4) = *(device const half4*)src;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint e   = lid >> 2;         // 0..63
    const uint sub = lid & 3u;         // 0..3
    const uint b   = m0 + e;
    const uint d0  = sub * 16u;        // 0, 16, 32, 48

    Pcg32 my_rng{0ULL, 0ULL};
    if (b < B && sub == 0u) my_rng = rngs[b];

    device const float* b_act = weights_f32 + mp.b_act_off;
    const float b_crt_val     = weights_f32[mp.b_crt_off];

    for (uint t = 0u; t < MP_JIT_T; ++t) {
        device const half* obs_t = obs + (size_t)t * B * MP_JIT_K_OBS;
        mp_jit_mlp_ext_forward_tile(obs_t, weights_f16, weights_f32, rms_mean, rms_inv_std, mp, sX, sWblk,
                                    m0, B, sg_m, sg_n, fr_r, fr_c, lid);

        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        if (b < B) {
            threadgroup const half* xe = sX + e * 68u + d0;
            x0 = float4(*(threadgroup const half4*)(xe + 0u));
            x1 = float4(*(threadgroup const half4*)(xe + 4u));
            x2 = float4(*(threadgroup const half4*)(xe + 8u));
            x3 = float4(*(threadgroup const half4*)(xe + 12u));
        }
        threadgroup const half* wc = sWhead + MP_JIT_O * 68u + d0;
        float acc_v = dot(x0, float4(*(threadgroup const half4*)(wc + 0u)))
                    + dot(x1, float4(*(threadgroup const half4*)(wc + 4u)))
                    + dot(x2, float4(*(threadgroup const half4*)(wc + 8u)))
                    + dot(x3, float4(*(threadgroup const half4*)(wc + 12u)));
        acc_v += simd_shuffle_xor(acc_v, 1u);
        acc_v += simd_shuffle_xor(acc_v, 2u);
        float val = acc_v + b_crt_val;
#if MP_JIT_SYMLOG
        val = mp_jit_symexp(val);
#endif
        float lg[MP_JIT_O];
        #pragma unroll
        for (uint a = 0u; a < MP_JIT_O; ++a) {
            threadgroup const half* wa = sWhead + a * 68u + d0;
            float acc_a = dot(x0, float4(*(threadgroup const half4*)(wa + 0u)))
                        + dot(x1, float4(*(threadgroup const half4*)(wa + 4u)))
                        + dot(x2, float4(*(threadgroup const half4*)(wa + 8u)))
                        + dot(x3, float4(*(threadgroup const half4*)(wa + 12u)));
            acc_a += simd_shuffle_xor(acc_a, 1u);
            acc_a += simd_shuffle_xor(acc_a, 2u);
            lg[a] = acc_a + b_act[a];
        }
        if (b < B && sub == 0u) {
            mp_jit_sample_disc(lg, val, b, t * B, mp.deterministic,
                               masks + (size_t)t * B * MP_JIT_MASK_COLS,
                               my_rng, actions, logprobs, values);
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (lid < 64u && (m0 + lid) < B) {
            if (mp.zc_next != 0u && (t + 1u == MP_JIT_T)) {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    prev_obs,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    prev_masks,
                    nullptr,
                    m0 + lid
                );
                prev_dones[m0 + lid] = dones[(size_t)MP_JIT_T * B + m0 + lid];
            } else {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    obs + (size_t)(t + 1u) * B * MP_JIT_K_OBS,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    masks + (size_t)(t + 1u) * B * MP_JIT_MASK_COLS,
                    nullptr,
                    m0 + lid
                );
            }
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (b < B && sub == 0u) rngs[b] = my_rng;

    if (mp.do_boot != 0u) {
        device const half* obs_T = (mp.zc_next != 0u) ? prev_obs : (obs + (size_t)MP_JIT_T * B * MP_JIT_K_OBS);
        mp_jit_mlp_ext_forward_tile(obs_T, weights_f16, weights_f32, rms_mean, rms_inv_std, mp, sX, sWblk,
                                    m0, B, sg_m, sg_n, fr_r, fr_c, lid);

        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        if (b < B) {
            threadgroup const half* xe = sX + e * 68u + d0;
            x0 = float4(*(threadgroup const half4*)(xe + 0u));
            x1 = float4(*(threadgroup const half4*)(xe + 4u));
            x2 = float4(*(threadgroup const half4*)(xe + 8u));
            x3 = float4(*(threadgroup const half4*)(xe + 12u));
        }
        threadgroup const half* wc = sWhead + MP_JIT_O * 68u + d0;
        float acc_v = dot(x0, float4(*(threadgroup const half4*)(wc + 0u)))
                    + dot(x1, float4(*(threadgroup const half4*)(wc + 4u)))
                    + dot(x2, float4(*(threadgroup const half4*)(wc + 8u)))
                    + dot(x3, float4(*(threadgroup const half4*)(wc + 12u)));
        acc_v += simd_shuffle_xor(acc_v, 1u);
        acc_v += simd_shuffle_xor(acc_v, 2u);
        float val = acc_v + b_crt_val;
#if MP_JIT_SYMLOG
        val = mp_jit_symexp(val);
#endif
        if (b < B && sub == 0u) last_value[b] = val;
    }
}
)MSL";
}

// Generator B: 2-Agent Self-Play MLP H=64, L=1..4, K_obs<=40, discrete 1-branch O<=8.
// Each 256-thread TG owns 32 matches: rows 0..31 run Learner [m0, m0+32), rows 32..63 run Opponent [M+m0, M+m0+32).
inline std::string emit_mlp_self_play_h64_body() {
    return emit_kernel_signature() + R"MSL({
    device const half*  opp_wf16        = (device const half*)buf18;
    device const float* opp_wf32        = (device const float*)buf19;
    device const float* opp_rms_mean    = buf20;
    device const float* opp_rms_inv_std = buf21;

    const uint B  = mp.B;
    const uint M  = B >> 1u;
    const uint m0 = tgid * 32u;
    if (m0 >= M) return;

    const uint sg_m = sgid >> 1;
    const uint sg_n = sgid & 1u;
    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);

    // 15,456 B on Duel Arena (K=16, O=5) <= 16 KB -> full 2 TGs/core occupancy on Apple M4!
    threadgroup half sX[64u * 68u];
    threadgroup half sWenc_lrn[64u * MP_JIT_K_STRIDE];
    threadgroup half sWenc_opp[64u * MP_JIT_K_STRIDE];
    threadgroup half sWhead_lrn[(MP_JIT_O + 1u) * 68u];
    threadgroup half sWhead_opp[(MP_JIT_O + 1u) * 68u];

    if (mp.copy_from_prev != 0u) {
        for (uint idx = lid; idx < 64u * MP_JIT_K4; idx += 256u) {
            const uint r     = idx / MP_JIT_K4;
            const uint c4    = (idx % MP_JIT_K4) * 4u;
            const uint mi    = m0 + (r & 31u);
            if (mi < M) {
                const uint aid = (r < 32u) ? mi : (M + mi);
                *(device half4*)(obs + (size_t)aid * MP_JIT_K_OBS + c4) =
                    *(device const half4*)(prev_obs + (size_t)aid * MP_JIT_K_OBS + c4);
            }
        }
        if (lid < 64u) {
            const uint mi = m0 + (lid & 31u);
            if (mi < M) {
                const uint aid = (lid < 32u) ? mi : (M + mi);
                dones[aid] = prev_dones[aid];
            }
        }
#if MP_JIT_HAS_MASK
        for (uint idx = lid; idx < 64u * MP_JIT_O; idx += 256u) {
            const uint r  = idx / MP_JIT_O;
            const uint c  = idx % MP_JIT_O;
            const uint mi = m0 + (r & 31u);
            if (mi < M) {
                const uint aid = (r < 32u) ? mi : (M + mi);
                masks[(size_t)aid * MP_JIT_O + c] = prev_masks[(size_t)aid * MP_JIT_O + c];
            }
        }
#else
        (void)prev_masks;
#endif
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Preload both Learner and Opponent encoder + head weights ONCE before t = 0.
    {
        device const half* lrn_We = weights_f16 + mp.w_enc_off;
        device const half* opp_We = opp_wf16    + mp.w_enc_off;
        for (uint idx = lid; idx < 64u * MP_JIT_K8_4; idx += 256u) {
            const uint r  = idx / MP_JIT_K8_4;
            const uint c4 = (idx % MP_JIT_K8_4) * 4u;
            *(threadgroup half4*)(sWenc_lrn + r * MP_JIT_K_STRIDE + c4) =
                (c4 < MP_JIT_K_OBS) ? *(device const half4*)(lrn_We + (size_t)r * MP_JIT_K_OBS + c4) : half4(0.0h);
            *(threadgroup half4*)(sWenc_opp + r * MP_JIT_K_STRIDE + c4) =
                (c4 < MP_JIT_K_OBS) ? *(device const half4*)(opp_We + (size_t)r * MP_JIT_K_OBS + c4) : half4(0.0h);
        }
        for (uint idx = lid; idx < (MP_JIT_O + 1u) * 16u; idx += 256u) {
            const uint r  = idx >> 4;
            const uint c4 = (idx & 15u) * 4u;
            device const half* lsrc = (r < MP_JIT_O) ? (weights_f16 + mp.w_act_off + (size_t)r * 64u + c4)
                                                     : (weights_f16 + mp.w_crt_off + c4);
            device const half* osrc = (r < MP_JIT_O) ? (opp_wf16 + mp.w_act_off + (size_t)r * 64u + c4)
                                                     : (opp_wf16 + mp.w_crt_off + c4);
            *(threadgroup half4*)(sWhead_lrn + r * 68u + c4) = *(device const half4*)lsrc;
            *(threadgroup half4*)(sWhead_opp + r * 68u + c4) = *(device const half4*)osrc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint e       = lid >> 2;
    const uint sub     = lid & 3u;
    const uint d0      = sub * 16u;
    const bool e_opp   = (e >= 32u);
    const uint e_match = m0 + (e & 31u);
    const bool e_valid = (e_match < M);
    const uint e_agent = e_opp ? (M + e_match) : e_match;

    Pcg32 my_rng{0ULL, 0ULL};
    if (e_valid && sub == 0u) my_rng = rngs[e_agent];

    const bool sg_opp             = (sg_m >= 2u);
    threadgroup const half* my_We = sg_opp ? sWenc_opp : sWenc_lrn;
    device const float* my_b_enc  = (sg_opp ? opp_wf32 : weights_f32) + mp.b_enc_off;
    threadgroup const half* my_Wh = e_opp ? sWhead_opp : sWhead_lrn;
    device const float* my_b_act  = (e_opp ? opp_wf32 : weights_f32) + mp.b_act_off;
    const float my_b_crt          = (e_opp ? opp_wf32 : weights_f32)[mp.b_crt_off];

    for (uint t = 0u; t < MP_JIT_T; ++t) {
        device const half* obs_t = obs + (size_t)t * B * MP_JIT_K_OBS;
        for (uint idx = lid; idx < 64u * MP_JIT_K8_4; idx += 256u) {
            const uint r     = idx / MP_JIT_K8_4;
            const uint c4    = (idx % MP_JIT_K8_4) * 4u;
            const bool r_opp = (r >= 32u);
            const uint mi    = m0 + (r & 31u);
            half4 v          = half4(0.0h);
            if (mi < M) {
                const uint aid = r_opp ? (M + mi) : mi;
                v = r_opp ? mp_jit_load_obs4(obs_t, opp_rms_mean, opp_rms_inv_std, aid, c4, B, mp.obs_dim, mp.opp_use_rms)
                          : mp_jit_load_obs4(obs_t, rms_mean, rms_inv_std, aid, c4, B, mp.obs_dim, mp.lrn_use_rms);
            }
            *(threadgroup half4*)(sX + r * MP_JIT_K_STRIDE + c4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Joint Learner + Opponent Encoder MMA
        {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint kk = 0u; kk < MP_JIT_K8; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], my_We + (sg_n * 32u + j * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(my_b_enc[c], my_b_enc[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Joint Learner + Opponent Trunk MLP Layers
        for (uint l = 0u; l < MP_JIT_L; ++l) {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            device const half* my_W_blk  = (sg_opp ? opp_wf16 : weights_f16) + mp.w_blk_off[l];
            device const float* my_b_blk = (sg_opp ? opp_wf32 : weights_f32) + mp.b_blk_off[l];
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], my_W_blk + (size_t)(sg_n * 32u + j * 8u) * 64u + kk, 64u, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(my_b_blk[c], my_b_blk[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Joint Learner + Opponent Heads & Sampling
        float4 x0 = float4(0.0f), x1 = float4(0.0f), x2 = float4(0.0f), x3 = float4(0.0f);
        if (e_valid) {
            threadgroup const half* xe = sX + e * 68u + d0;
            x0 = float4(*(threadgroup const half4*)(xe + 0u));
            x1 = float4(*(threadgroup const half4*)(xe + 4u));
            x2 = float4(*(threadgroup const half4*)(xe + 8u));
            x3 = float4(*(threadgroup const half4*)(xe + 12u));
        }
        threadgroup const half* wc = my_Wh + MP_JIT_O * 68u + d0;
        float acc_v = dot(x0, float4(*(threadgroup const half4*)(wc + 0u)))
                    + dot(x1, float4(*(threadgroup const half4*)(wc + 4u)))
                    + dot(x2, float4(*(threadgroup const half4*)(wc + 8u)))
                    + dot(x3, float4(*(threadgroup const half4*)(wc + 12u)));
        acc_v += simd_shuffle_xor(acc_v, 1u);
        acc_v += simd_shuffle_xor(acc_v, 2u);
        float val = acc_v + my_b_crt;
#if MP_JIT_SYMLOG
        val = mp_jit_symexp(val);
#endif
        float lg[MP_JIT_O];
        #pragma unroll
        for (uint a = 0u; a < MP_JIT_O; ++a) {
            threadgroup const half* wa = my_Wh + a * 68u + d0;
            float acc_a = dot(x0, float4(*(threadgroup const half4*)(wa + 0u)))
                        + dot(x1, float4(*(threadgroup const half4*)(wa + 4u)))
                        + dot(x2, float4(*(threadgroup const half4*)(wa + 8u)))
                        + dot(x3, float4(*(threadgroup const half4*)(wa + 12u)));
            acc_a += simd_shuffle_xor(acc_a, 1u);
            acc_a += simd_shuffle_xor(acc_a, 2u);
            lg[a] = acc_a + my_b_act[a];
        }
        if (e_valid && sub == 0u) {
            mp_jit_sample_disc(lg, val, e_agent, t * B, mp.deterministic,
                               masks + (size_t)t * B * MP_JIT_MASK_COLS,
                               my_rng, actions, logprobs, values);
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // 4. Inlined 2-Agent Match Step (zero-copy boundary writes step T directly to next_sl!)
        if (lid < 32u && (m0 + lid) < M) {
            if (mp.zc_next != 0u && (t + 1u == MP_JIT_T)) {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    prev_obs,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    prev_masks,
                    nullptr,
                    m0 + lid
                );
                prev_dones[m0 + lid]     = dones[(size_t)MP_JIT_T * B + m0 + lid];
                prev_dones[M + m0 + lid] = dones[(size_t)MP_JIT_T * B + M + m0 + lid];
            } else {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    obs + (size_t)(t + 1u) * B * MP_JIT_K_OBS,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    masks + (size_t)(t + 1u) * B * MP_JIT_MASK_COLS,
                    nullptr,
                    m0 + lid
                );
            }
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    if (e_valid && sub == 0u) rngs[e_agent] = my_rng;

    // 5. Learner Bootstrap on obs[T, 0..M-1]
    if (mp.do_boot != 0u) {
        device const half* obs_T = (mp.zc_next != 0u) ? prev_obs : (obs + (size_t)MP_JIT_T * B * MP_JIT_K_OBS);
        for (uint idx = lid; idx < 32u * MP_JIT_K8_4; idx += 256u) {
            const uint r  = idx / MP_JIT_K8_4;
            const uint c4 = (idx % MP_JIT_K8_4) * 4u;
            *(threadgroup half4*)(sX + r * MP_JIT_K_STRIDE + c4) =
                mp_jit_load_obs4(obs_T, rms_mean, rms_inv_std, m0 + r, c4, M, mp.obs_dim, mp.lrn_use_rms);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!sg_opp) {
            simdgroup_float8x8 acc[2][4];
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i)
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kk = 0u; kk < MP_JIT_K8; kk += 8u) {
                simdgroup_half8x8 af[2], bf[4];
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(bf[j], sWenc_lrn + (sg_n * 32u + j * 8u) * MP_JIT_K_STRIDE + kk, MP_JIT_K_STRIDE, ulong2(0), true);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint   c  = sg_n * 32u + j * 8u + fr_c;
                const float2 bv = float2(my_b_enc[c], my_b_enc[c + 1u]);
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i) {
                    const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                    *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint l = 0u; l < MP_JIT_L; ++l) {
            simdgroup_float8x8 acc[2][4];
            if (!sg_opp) {
                #pragma unroll
                for (uint i = 0u; i < 2u; ++i)
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                device const half* W_blk = weights_f16 + mp.w_blk_off[l];
                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 af[2], bf[4];
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i)
                        simdgroup_load(af[i], sX + (sg_m * 16u + i * 8u) * 68u + kk, 68u);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(bf[j], W_blk + (size_t)(sg_n * 32u + j * 8u) * 64u + kk, 64u, ulong2(0), true);
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i)
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!sg_opp) {
                device const float* b_blk = weights_f32 + mp.b_blk_off[l];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint   c  = sg_n * 32u + j * 8u + fr_c;
                    const float2 bv = float2(b_blk[c], b_blk[c + 1u]);
                    #pragma unroll
                    for (uint i = 0u; i < 2u; ++i) {
                        const float2 u = reinterpret_cast<thread float2&>(acc[i][j].thread_elements()) + bv;
                        *(threadgroup half2*)(sX + (sg_m * 16u + i * 8u + fr_r) * 68u + c) = half2(u * mp_jit_sigmoid2(u));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (!e_opp && e_valid) {
            threadgroup const half* xe = sX + e * 68u + d0;
            const float4 x0 = float4(*(threadgroup const half4*)(xe + 0u));
            const float4 x1 = float4(*(threadgroup const half4*)(xe + 4u));
            const float4 x2 = float4(*(threadgroup const half4*)(xe + 8u));
            const float4 x3 = float4(*(threadgroup const half4*)(xe + 12u));
            threadgroup const half* wc = sWhead_lrn + MP_JIT_O * 68u + d0;
            float acc_v = dot(x0, float4(*(threadgroup const half4*)(wc + 0u)))
                        + dot(x1, float4(*(threadgroup const half4*)(wc + 4u)))
                        + dot(x2, float4(*(threadgroup const half4*)(wc + 8u)))
                        + dot(x3, float4(*(threadgroup const half4*)(wc + 12u)));
            acc_v += simd_shuffle_xor(acc_v, 1u);
            acc_v += simd_shuffle_xor(acc_v, 2u);
            float val = acc_v + my_b_crt;
#if MP_JIT_SYMLOG
            val = mp_jit_symexp(val);
#endif
            if (sub == 0u) last_value[e_match] = val;
        }
    }
}
)MSL";
}

// Generator C: Single-Agent MinGRU H=32, L=1..4, K_obs<=128, discrete 1-branch O<=8.
// Pins h_carry[L][4] (16 VGPRs), my_rng (4 VGPRs), and Actor/Critic head weights in registers across all T steps,
// and preloads W_enc into SRAM once (<= 13,056 B <= 16 KB -> full 2 TGs/core occupancy on Apple M4).
inline std::string emit_mingru_single_h32_body() {
    std::string helper = R"MSL(
static inline void mp_jit_mingru_step_trunk(
    device const half*       obs_step,
    device const float*      done_step,
    device const half*       weights_f16,
    device const float*      weights_f32,
    device const float*      rms_mean,
    device const float*      rms_inv_std,
    constant MpJitParams&    mp,
    threadgroup half*        sX,
    threadgroup const half*  sEWe,
    thread half2             (&h_carry)[MP_JIT_L][4],
    uint m0, uint sgid, uint lid, uint fr_r, uint fr_c
) {
    const uint B   = mp.B;
    const uint row = sgid * 8u + fr_r;
    const uint b   = m0 + row;

    simdgroup_float8x8 acc[12];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < MP_JIT_K8; k0 += 32u) {
        #pragma unroll
        for (uint idx = lid; idx < 512u; idx += 256u) {
            const uint r  = idx >> 3;
            const uint c4 = (idx & 7u) * 4u;
            *(threadgroup half4*)(sX + r * 36u + c4) =
                mp_jit_load_obs4(obs_step, rms_mean, rms_inv_std, m0 + r, k0 + c4, B, mp.obs_dim, mp.lrn_use_rms);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint k_end = min(32u, MP_JIT_K8 - k0);
        for (uint kk = 0u; kk < k_end; kk += 8u) {
            simdgroup_half8x8 af, bf[4];
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_load(bf[j], sEWe + (j * 8u) * MP_JIT_K_STRIDE + k0 + kk, MP_JIT_K_STRIDE, ulong2(0), true);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j)
                simdgroup_multiply_accumulate(acc[j], af, bf[j], acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float* b_enc = weights_f32 + mp.b_enc_off;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint   c = j * 8u + fr_c;
        const float2 u = reinterpret_cast<thread float2&>(acc[j].thread_elements()) + float2(b_enc[c], b_enc[c + 1u]);
        *(threadgroup half2*)(sX + row * 36u + c) = half2(u * mp_jit_sigmoid2(u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool is_done = (b < B) && (done_step[b] != 0.0f);
    for (uint l = 0u; l < MP_JIT_L; ++l) {
        #pragma unroll
        for (uint j = 0u; j < 12u; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        device const half* W_blk = weights_f16 + mp.w_blk_off[l];
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, sX + (sgid * 8u) * 36u + kk, 36u);
            #pragma unroll
            for (uint j = 0u; j < 12u; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, W_blk + (size_t)(j * 8u) * 32u + kk, 32u, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float* b_blk = weights_f32 + mp.b_blk_off[l];
#if MP_JIT_RMS_NORM
        float2 u_rms[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = j * 8u + fr_c;
            const float2 pz = float2(half2(reinterpret_cast<thread float2&>(acc[j].thread_elements())));
            const float2 ph = float2(half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements())));
            const float2 pg = float2(half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements())));
            const float2 z       = mp_jit_sigmoid2(pz + float2(b_blk[c], b_blk[c + 1u]));
            // The environment needs precise math, but the policy must match the fused rollout's bounded fast tanh.
            const float2 uh      = ph + float2(b_blk[32u + c], b_blk[33u + c]);
            const float2 h_tilde = fast::tanh(mp_gru_tanh_input(uh));
            const float2 g_q     = float2(half2(mp_jit_sigmoid2(pg + float2(b_blk[64u + c], b_blk[65u + c]))));
            const float2 h_in    = (!is_done) ? float2(h_carry[l][j]) : float2(0.0f);
            const half2  h_q     = half2(fma(1.0f - z, h_in, z * h_tilde));
            h_carry[l][j]        = h_q;
            const float2 x_old   = float2(*(threadgroup half2*)(sX + row * 36u + c));
            u_rms[j]             = g_q * float2(h_q) + (1.0f - g_q) * x_old;
        }
        const float inv_rms = mp_jit_rmsnorm_inv_rms(u_rms);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            *(threadgroup half2*)(sX + row * 36u + c) = half2(u_rms[j] * inv_rms);
        }
#else
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint   c  = j * 8u + fr_c;
            const float2 pz = float2(half2(reinterpret_cast<thread float2&>(acc[j].thread_elements())));
            const float2 ph = float2(half2(reinterpret_cast<thread float2&>(acc[4u + j].thread_elements())));
            const float2 pg = float2(half2(reinterpret_cast<thread float2&>(acc[8u + j].thread_elements())));
            const float2 z       = mp_jit_sigmoid2(pz + float2(b_blk[c], b_blk[c + 1u]));
            const float2 h_tilde = mp_jit_tanh2(ph + float2(b_blk[32u + c], b_blk[33u + c]));
            const float2 g       = mp_jit_sigmoid2(pg + float2(b_blk[64u + c], b_blk[65u + c]));
            const float2 h_in    = (!is_done) ? float2(h_carry[l][j]) : float2(0.0f);
            const float2 h_val   = (1.0f - z) * h_in + z * h_tilde;
            h_carry[l][j]        = half2(h_val);
            const float2 x_old   = float2(*(threadgroup half2*)(sX + row * 36u + c));
            *(threadgroup half2*)(sX + row * 36u + c) = half2(g * h_val + (1.0f - g) * x_old);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)MSL";

    return helper + emit_kernel_signature() + R"MSL({
    (void)buf20; (void)buf21;
    device half* h_state  = (device half*)buf18;
    device half* h0_saved = (device half*)buf19;

    const uint B  = mp.B;
    const uint m0 = tgid * 64u;
    if (m0 >= B) return;

    const uint fq   = lane >> 2;
    const uint fr_r = (fq & 4u) + ((lane >> 1) & 3u);
    const uint fr_c = ((fq & 2u) << 1) + ((lane & 1u) << 1);
    const uint row   = sgid * 8u + fr_r;
    const uint b     = m0 + row;
    const uint sub   = lane & 3u;
    const uint env_r = sgid * 8u + (lane >> 2);
    const uint eb    = m0 + env_r;

    // 4,608 + 7,936 = 12,544 B on puffer_breakout (<= 13,056 B max <= 16,384 B -> full 2 TGs/core on Apple M4!).
    threadgroup half sX[64u * 36u];
    threadgroup half sEWe[32u * MP_JIT_K_STRIDE];

    if (mp.copy_from_prev != 0u) {
        for (uint idx = lid; idx < 64u * MP_JIT_K4; idx += 256u) {
            const uint r  = idx / MP_JIT_K4;
            const uint c4 = (idx % MP_JIT_K4) * 4u;
            if (m0 + r < B) {
                *(device half4*)(obs + (size_t)(m0 + r) * MP_JIT_K_OBS + c4) =
                    *(device const half4*)(prev_obs + (size_t)(m0 + r) * MP_JIT_K_OBS + c4);
            }
        }
        if (lid < 64u && (m0 + lid) < B) {
            dones[m0 + lid] = prev_dones[m0 + lid];
        }
#if MP_JIT_HAS_MASK
        for (uint idx = lid; idx < 64u * MP_JIT_O; idx += 256u) {
            const uint r = idx / MP_JIT_O;
            const uint c = idx % MP_JIT_O;
            if (m0 + r < B) {
                masks[(size_t)(m0 + r) * MP_JIT_O + c] = prev_masks[(size_t)(m0 + r) * MP_JIT_O + c];
            }
        }
#else
        (void)prev_masks;
#endif
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Preload W_enc into SRAM ONCE before t = 0.
    {
        device const half* W_enc = weights_f16 + mp.w_enc_off;
        for (uint idx = lid; idx < 32u * MP_JIT_K8_4; idx += 256u) {
            const uint r  = idx / MP_JIT_K8_4;
            const uint c4 = (idx % MP_JIT_K8_4) * 4u;
            *(threadgroup half4*)(sEWe + r * MP_JIT_K_STRIDE + c4) =
                (c4 < MP_JIT_K_OBS) ? *(device const half4*)(W_enc + (size_t)r * MP_JIT_K_OBS + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Load recurrent state h_state into 16 VGPRs AND save h0_saved simultaneously (zero extra copy dispatch!).
    half2 h_carry[MP_JIT_L][4];
    #pragma unroll
    for (uint l = 0u; l < MP_JIT_L; ++l) {
        const size_t h_base = (size_t)l * mp.h_layer_stride + (size_t)b * 32u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = j * 8u + fr_c;
            half2 hv     = half2(0.0h);
            if (b < B) {
                hv = *(device const half2*)(h_state + h_base + c);
                *(device half2*)(h0_saved + h_base + c) = hv;
            }
            h_carry[l][j] = hv;
        }
    }

    // Pin Actor/Critic head weights (parallel 4-lane/env = 8x faster than 32x simd_sum!) and PCG32 RNG in registers!
#if !MP_JIT_HL_GAUSS
    device const half* W_crt_p = weights_f16 + mp.w_crt_off + sub * 8u;
    const float4 wc0 = float4(*(device const half4*)(W_crt_p + 0u));
    const float4 wc1 = float4(*(device const half4*)(W_crt_p + 4u));
    const float  bc  = weights_f32[mp.b_crt_off];
#endif
    device const half*  W_act = weights_f16 + mp.w_act_off;
    device const float* b_act = weights_f32 + mp.b_act_off;
    float4 wa0[MP_JIT_O], wa1[MP_JIT_O];
    float  ba[MP_JIT_O];
    #pragma unroll
    for (uint a = 0u; a < MP_JIT_O; ++a) {
        wa0[a] = float4(*(device const half4*)(W_act + a * 32u + sub * 8u));
        wa1[a] = float4(*(device const half4*)(W_act + a * 32u + sub * 8u + 4u));
        ba[a]  = b_act[a];
    }

    Pcg32 my_rng{0ULL, 0ULL};
    if (sub == 0u && eb < B) my_rng = rngs[eb];

    for (uint t = 0u; t < MP_JIT_T; ++t) {
        mp_jit_mingru_step_trunk(
            obs + (size_t)t * B * MP_JIT_K_OBS,
            dones + (size_t)t * B,
            weights_f16, weights_f32, rms_mean, rms_inv_std,
            mp, sX, sEWe, h_carry, m0, sgid, lid, fr_r, fr_c
        );

        const float4 hx0 = float4(*(threadgroup const half4*)(sX + env_r * 36u + sub * 8u));
        const float4 hx1 = float4(*(threadgroup const half4*)(sX + env_r * 36u + sub * 8u + 4u));
#if MP_JIT_HL_GAUSS
        const float hl_v = mp_jit_hl_gauss_eval_sX(sX, weights_f16 + mp.w_crt_off, weights_f32 + mp.b_crt_off, sgid, fr_c, lane);
        float my_val = simd_shuffle(hl_v, (ushort)(lane >> 2));
#else
        float my_val = dot(hx0, wc0) + dot(hx1, wc1);
        my_val += simd_shuffle_xor(my_val, 1u);
        my_val += simd_shuffle_xor(my_val, 2u);
        my_val += bc;
#endif
        float lg[MP_JIT_O];
        #pragma unroll
        for (uint a = 0u; a < MP_JIT_O; ++a) {
            float sa = dot(hx0, wa0[a]) + dot(hx1, wa1[a]);
            sa += simd_shuffle_xor(sa, 1u);
            sa += simd_shuffle_xor(sa, 2u);
            lg[a] = sa + ba[a];
        }
        if (sub == 0u && eb < B) {
#if !MP_JIT_HL_GAUSS && MP_JIT_SYMLOG
            my_val = mp_jit_symexp(my_val);
#endif
            mp_jit_sample_disc(lg, my_val, eb, t * B, mp.deterministic,
                               masks + (size_t)t * B * MP_JIT_MASK_COLS,
                               my_rng, actions, logprobs, values);
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (lid < 64u && (m0 + lid) < B) {
            if (mp.zc_next != 0u && (t + 1u == MP_JIT_T)) {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    prev_obs,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    prev_masks,
                    nullptr,
                    m0 + lid
                );
                prev_dones[m0 + lid] = dones[(size_t)MP_JIT_T * B + m0 + lid];
            } else {
                mp_jit_call_env_step(
                    env_states,
                    actions + (size_t)t * B,
                    obs + (size_t)(t + 1u) * B * MP_JIT_K_OBS,
                    rewards + (size_t)t * B,
                    dones + (size_t)(t + 1u) * B,
                    stats,
                    ep,
                    masks + (size_t)(t + 1u) * B * MP_JIT_MASK_COLS,
                    nullptr,
                    m0 + lid
                );
            }
        }

        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Flush final recurrent state h_carry and RNG state to DRAM ONCE!
    if (b < B) {
        #pragma unroll
        for (uint l = 0u; l < MP_JIT_L; ++l) {
            const size_t h_base = (size_t)l * mp.h_layer_stride + (size_t)b * 32u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                *(device half2*)(h_state + h_base + (j * 8u + fr_c)) = h_carry[l][j];
            }
        }
    }
    if (sub == 0u && eb < B) rngs[eb] = my_rng;

    // Optional Critic Bootstrap on (obs[T], dones[T]) directly from register h_carry!
    if (mp.do_boot != 0u) {
        device const half* boot_obs = (mp.zc_next != 0u) ? prev_obs : (obs + (size_t)MP_JIT_T * B * MP_JIT_K_OBS);
        mp_jit_mingru_step_trunk(
            boot_obs,
            dones + (size_t)MP_JIT_T * B,
            weights_f16, weights_f32, rms_mean, rms_inv_std,
            mp, sX, sEWe, h_carry, m0, sgid, lid, fr_r, fr_c
        );
#if MP_JIT_HL_GAUSS
        const float my_val = mp_jit_hl_gauss_eval_sX(sX, weights_f16 + mp.w_crt_off, weights_f32 + mp.b_crt_off, sgid, fr_c, lane);
        if (lane < 8u && (m0 + sgid * 8u + lane) < B) last_value[m0 + sgid * 8u + lane] = my_val;
#else
        const float4 bx0 = float4(*(threadgroup const half4*)(sX + env_r * 36u + sub * 8u));
        const float4 bx1 = float4(*(threadgroup const half4*)(sX + env_r * 36u + sub * 8u + 4u));
        float my_val = dot(bx0, wc0) + dot(bx1, wc1);
        my_val += simd_shuffle_xor(my_val, 1u);
        my_val += simd_shuffle_xor(my_val, 2u);
        my_val += bc;
        if (sub == 0u && eb < B) {
#if MP_JIT_SYMLOG
            my_val = mp_jit_symexp(my_val);
#endif
            last_value[eb] = my_val;
        }
#endif
    }
}
)MSL";
}

inline std::string sha256_hex24(const std::string& a, const std::string& b, const std::string& c) {
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    auto feed = [&](const std::string& s) {
        const uint64_t len = s.size();
        CC_SHA256_Update(&sha, &len, sizeof(len));
        if (!s.empty()) CC_SHA256_Update(&sha, s.data(), static_cast<CC_LONG>(s.size()));
    };
    feed(a);
    feed(b);
    feed(c);
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &sha);
    char hex[25];
    for (int i = 0; i < 12; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    hex[24] = '\0';
    return std::string(hex);
}

}  // namespace jit_detail

inline id<MTLComputePipelineState> compile_jit_rollout_megakernel(
    const MetalCtx& ctx,
    JitMegaKind kind,
    EnvType env_type,
    const std::string& plugin_jit_src,
    uint32_t K_obs,
    uint32_t L,
    uint32_t O,
    uint32_t T,
    bool has_mask,
    bool use_symlog,
    bool hl_gauss = false,
    bool rms_norm = false,
    uint32_t loop_depth = 1u
) {
    if (kind == JitMegaKind::None || !ctx.device) return nil;
    if ((hl_gauss || rms_norm) && kind != JitMegaKind::MinGruSingleH32) return nil;
    const uint32_t R_loop = std::max(1u, loop_depth);
    if (R_loop > 1u && (kind != JitMegaKind::MlpSingleH64 || L != 1u || R_loop > MAX_LOOP_DEPTH)) return nil;

    std::string base_src;
    std::string step_fn_name;
    if (env_type == EnvType::PluginGpu) {
        if (plugin_jit_src.empty()) return nil;
        base_src     = plugin_jit_src;
        step_fn_name = "mp_env_step";
    } else {
        const std::string sdir = ctx.locate_shader_dir();
        if (sdir.empty()) return nil;
        const std::string common_src = MetalCtx::read_text_file(sdir + "/common.h");
        const std::string envs_src   = MetalCtx::read_text_file(sdir + "/envs.metal");
        if (common_src.empty() || envs_src.empty()) return nil;
        base_src = common_src + "\n" + MetalCtx::strip_common_include(envs_src, sdir);
        if (env_type == EnvType::Squared)       step_fn_name = "env_squared_step_f16";
        else if (env_type == EnvType::Breakout) step_fn_name = "env_breakout_step_f16";
        else if (env_type == EnvType::Snake)    step_fn_name = "env_snake_step_f16";
        else return nil;
    }

    std::string wrapper;
    if (!jit_detail::extract_inline_env_step(base_src, step_fn_name, &wrapper)) {
        return nil;
    }

    std::string body;
    if (kind == JitMegaKind::MlpSingleH64) {
        if (K_obs > 64u || R_loop > 1u) {
            body = jit_detail::emit_mlp_single_h64_ext_body();
        } else {
            body = jit_detail::emit_mlp_single_h64_body();
        }
    } else if (kind == JitMegaKind::MlpSelfPlayH64)  body = jit_detail::emit_mlp_self_play_h64_body();
    else if (kind == JitMegaKind::MinGruSingleH32)   body = jit_detail::emit_mingru_single_h32_body();
    else return nil;

    const std::string full_jit_src =
        base_src + "\n" + wrapper +
        jit_detail::emit_common_jit_preamble(K_obs, L, O, T, has_mask, use_symlog, hl_gauss, rms_norm, R_loop) +
        body;

    const std::string os_ver = [[NSProcessInfo processInfo].operatingSystemVersionString UTF8String];
    const std::string key    = jit_detail::sha256_hex24(ctx.device_name, os_ver, full_jit_src);

    static std::mutex cache_mu;
    static std::unordered_map<std::string, id<MTLComputePipelineState>> mem_cache;
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        auto it = mem_cache.find(key);
        if (it != mem_cache.end()) return it->second;
    }

    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    use_precise_math(opts);
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:full_jit_src.c_str()]
                                                  options:opts
                                                    error:&err];
    if (!lib) {
        if (std::getenv("MP_JIT_DEBUG") != nullptr) {
            std::fprintf(stderr, "[metalpuffer] JIT megakernel compile failed:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "(unknown)");
        }
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mp_jit_rollout_megakernel"];
    if (!fn) return nil;

    id<MTLComputePipelineState> pso = nil;
    const bool use_disk_cache = (std::getenv("MP_NO_PSO_CACHE") == nullptr);
    if (use_disk_cache) {
        const std::string arch_path = "/tmp/metalpuffer_jit_" + key + ".binarchive";
        NSString* ns_path           = [NSString stringWithUTF8String:arch_path.c_str()];
        MTLBinaryArchiveDescriptor* ad = [[MTLBinaryArchiveDescriptor alloc] init];
        id<MTLBinaryArchive> arch      = nil;
        bool hit                       = false;
        if ([[NSFileManager defaultManager] fileExistsAtPath:ns_path]) {
            ad.url = [NSURL fileURLWithPath:ns_path];
            NSError* aerr = nil;
            arch = [ctx.device newBinaryArchiveWithDescriptor:ad error:&aerr];
            hit  = (arch != nil);
        }
        if (!arch) {
            ad.url = nil;
            NSError* aerr = nil;
            arch = [ctx.device newBinaryArchiveWithDescriptor:ad error:&aerr];
        }
        if (arch) {
            MTLComputePipelineDescriptor* pd = [[MTLComputePipelineDescriptor alloc] init];
            pd.computeFunction = fn;
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            if (hit) pd.binaryArchives = @[arch];
            NSError* perr = nil;
            pso = [ctx.device newComputePipelineStateWithDescriptor:pd
                                                            options:MTLPipelineOptionNone
                                                         reflection:nil
                                                              error:&perr];
            if (pso && !hit) {
                NSError* serr = nil;
                if ([arch addComputePipelineFunctionsWithDescriptor:pd error:&serr]) {
                    [arch serializeToURL:[NSURL fileURLWithPath:ns_path] error:&serr];
                }
            }
        }
    }
    if (!pso) {
        err = nil;
        pso = [ctx.device newComputePipelineStateWithFunction:fn error:&err];
    }
    if (!pso || pso.maxTotalThreadsPerThreadgroup < 256u) return nil;

    {
        std::lock_guard<std::mutex> lk(cache_mu);
        mem_cache[key] = pso;
    }
    return pso;
}

inline void encode_jit_megakernel_rollout(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    JitMegaKind kind,
    const PufferNet& lrn,
    const PufferNet* opp,
    const Tensor& env_states,
    const Tensor& obs,
    const Tensor& prev_obs,
    size_t prev_obs_T_off,
    const Tensor& actions,
    const Tensor& logprobs,
    const Tensor& values,
    const Tensor& rewards,
    const Tensor& dones,
    const Tensor& prev_dones,
    size_t prev_dones_T_off,
    const Tensor& masks,
    const Tensor& prev_masks,
    size_t prev_masks_T_off,
    const Tensor& last_value,
    const Tensor& policy_rngs,
    const Tensor& stats_tensor,
    const Tensor& h_state,
    const Tensor& h0_saved,
    size_t h_layer_stride_bytes,
    const EnvKernelParams& ep,
    uint32_t B,
    uint32_t T,
    bool copy_from_prev,
    bool do_boot,
    bool has_mask,
    bool deterministic = false,
    bool zc_next = false
) {
    MpJitParams mp{};
    mp.B               = B;
    mp.T               = T;
    mp.obs_dim         = lrn.obs_dim;
    mp.obs_dim_pad     = lrn.obs_dim_pad;
    mp.num_layers      = lrn.num_layers;
    mp.actor_out_dim   = lrn.actor_out_dim;
    mp.h_layer_stride  = static_cast<uint32_t>(h_layer_stride_bytes / sizeof(uint16_t));
    mp.copy_from_prev  = (copy_from_prev && !zc_next) ? 1u : 0u;
    mp.do_boot         = do_boot ? 1u : 0u;
    mp.lrn_use_rms     = lrn.has_obs_rms ? 1u : 0u;
    mp.opp_use_rms     = (opp && opp->has_obs_rms) ? 1u : 0u;
    mp.use_action_mask = has_mask ? 1u : 0u;
    mp.use_symlog      = lrn.use_symlog ? 1u : 0u;
    mp.deterministic   = deterministic ? 1u : 0u;
    mp.zc_next         = zc_next ? 1u : 0u;
    mp.w_blk_t_off     = lrn.w_blk_t_f16_off;
    mp.w_enc_t_off     = lrn.w_enc_t_f16_off;
    mp.b_loop_off      = lrn.is_looped_mlp() ? static_cast<uint32_t>(lrn.layers[0].b_loop.offset_bytes >> 2u) : 0u;
    mp.g_loop_off      = lrn.is_looped_mlp() ? static_cast<uint32_t>(lrn.layers[0].g_loop.offset_bytes >> 2u) : 0u;
    mp.loop_depth      = lrn.loop_depth;
    mp.w_enc_off       = static_cast<uint32_t>(lrn.W_enc.offset_bytes >> 2u);
    mp.b_enc_off       = static_cast<uint32_t>(lrn.b_enc.offset_bytes >> 2u);
    for (uint32_t l = 0; l < lrn.num_layers && l < MAX_LAYERS; ++l) {
        mp.w_blk_off[l] = static_cast<uint32_t>(lrn.layers[l].W_blk.offset_bytes >> 2u);
        mp.b_blk_off[l] = static_cast<uint32_t>(lrn.layers[l].b_blk.offset_bytes >> 2u);
    }
    mp.w_act_off = static_cast<uint32_t>(lrn.W_actor.offset_bytes  >> 2u);
    mp.b_act_off = static_cast<uint32_t>(lrn.b_actor.offset_bytes  >> 2u);
    mp.w_crt_off = static_cast<uint32_t>(lrn.W_critic.offset_bytes >> 2u);
    mp.b_crt_off = static_cast<uint32_t>(lrn.b_critic.offset_bytes >> 2u);

    id<MTLBuffer> lrn_wf16 = lrn.ext_w_f16_buf ? lrn.ext_w_f16_buf : lrn.weights_f16_arena.buf;
    size_t        lrn_o16  = lrn.ext_w_f16_buf ? lrn.ext_w_f16_off : 0u;
    id<MTLBuffer> lrn_wf32 = lrn.ext_w_f32_buf ? lrn.ext_w_f32_buf : lrn.weights_arena.buf;
    size_t        lrn_o32  = lrn.ext_w_f32_buf ? lrn.ext_w_f32_off : 0u;
    id<MTLBuffer> lrn_rm   = lrn.ext_rms_buf   ? lrn.ext_rms_buf   : lrn.rms_mean.buf;
    size_t        lrn_orm  = lrn.ext_rms_buf   ? lrn.ext_rms_mean_off : lrn.rms_mean.offset_bytes;
    id<MTLBuffer> lrn_ri   = lrn.ext_rms_buf   ? lrn.ext_rms_buf   : lrn.rms_inv_std.buf;
    size_t        lrn_ori  = lrn.ext_rms_buf   ? lrn.ext_rms_inv_off  : lrn.rms_inv_std.offset_bytes;

    [enc setBuffer:env_states.buf   offset:env_states.offset_bytes                  atIndex:0];
    [enc setBuffer:obs.buf          offset:obs.offset_bytes                         atIndex:1];
    [enc setBuffer:prev_obs.buf     offset:prev_obs.offset_bytes + prev_obs_T_off   atIndex:2];
    [enc setBuffer:actions.buf      offset:actions.offset_bytes                     atIndex:3];
    [enc setBuffer:logprobs.buf     offset:logprobs.offset_bytes                    atIndex:4];
    [enc setBuffer:values.buf       offset:values.offset_bytes                      atIndex:5];
    [enc setBuffer:rewards.buf      offset:rewards.offset_bytes                     atIndex:6];
    [enc setBuffer:dones.buf        offset:dones.offset_bytes                       atIndex:7];
    [enc setBuffer:prev_dones.buf   offset:prev_dones.offset_bytes + prev_dones_T_off atIndex:8];
    [enc setBuffer:masks.buf        offset:masks.offset_bytes                       atIndex:9];
    [enc setBuffer:prev_masks.buf   offset:prev_masks.offset_bytes + prev_masks_T_off atIndex:10];
    [enc setBuffer:last_value.buf   offset:last_value.offset_bytes                  atIndex:11];
    [enc setBuffer:policy_rngs.buf  offset:policy_rngs.offset_bytes                 atIndex:12];
    [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes                atIndex:13];
    [enc setBuffer:lrn_wf16         offset:lrn_o16                                  atIndex:14];
    [enc setBuffer:lrn_wf32         offset:lrn_o32                                  atIndex:15];
    [enc setBuffer:lrn_rm           offset:lrn_orm                                  atIndex:16];
    [enc setBuffer:lrn_ri           offset:lrn_ori                                  atIndex:17];

    if (kind == JitMegaKind::MlpSelfPlayH64 && opp != nullptr) {
        id<MTLBuffer> opp_wf16 = opp->ext_w_f16_buf ? opp->ext_w_f16_buf : opp->weights_f16_arena.buf;
        size_t        opp_o16  = opp->ext_w_f16_buf ? opp->ext_w_f16_off : 0u;
        id<MTLBuffer> opp_wf32 = opp->ext_w_f32_buf ? opp->ext_w_f32_buf : opp->weights_arena.buf;
        size_t        opp_o32  = opp->ext_w_f32_buf ? opp->ext_w_f32_off : 0u;
        id<MTLBuffer> opp_rm   = opp->ext_rms_buf   ? opp->ext_rms_buf   : opp->rms_mean.buf;
        size_t        opp_orm  = opp->ext_rms_buf   ? opp->ext_rms_mean_off : opp->rms_mean.offset_bytes;
        id<MTLBuffer> opp_ri   = opp->ext_rms_buf   ? opp->ext_rms_buf   : opp->rms_inv_std.buf;
        size_t        opp_ori  = opp->ext_rms_buf   ? opp->ext_rms_inv_off  : opp->rms_inv_std.offset_bytes;
        [enc setBuffer:opp_wf16 offset:opp_o16 atIndex:18];
        [enc setBuffer:opp_wf32 offset:opp_o32 atIndex:19];
        [enc setBuffer:opp_rm   offset:opp_orm atIndex:20];
        [enc setBuffer:opp_ri   offset:opp_ori atIndex:21];
    } else if (kind == JitMegaKind::MinGruSingleH32) {
        [enc setBuffer:h_state.buf  offset:h_state.offset_bytes  atIndex:18];
        [enc setBuffer:h0_saved.buf offset:h0_saved.offset_bytes atIndex:19];
        [enc setBuffer:lrn_rm       offset:lrn_orm               atIndex:20];
        [enc setBuffer:lrn_ri       offset:lrn_ori               atIndex:21];
    } else {
        [enc setBuffer:lrn_wf16 offset:lrn_o16 atIndex:18];
        [enc setBuffer:lrn_wf16 offset:lrn_o16 atIndex:19];
        [enc setBuffer:lrn_rm   offset:lrn_orm atIndex:20];
        [enc setBuffer:lrn_ri   offset:lrn_ori atIndex:21];
    }

    [enc setBytes:&ep length:sizeof(ep) atIndex:22];
    [enc setBytes:&mp length:sizeof(mp) atIndex:23];

    const uint32_t num_groups = (kind == JitMegaKind::MlpSelfPlayH64)
                                    ? (((B >> 1u) + 31u) / 32u)
                                    : ((B + 63u) / 64u);
    dispatch_groups(enc, pso, num_groups, 256u);
}

}  // namespace mp
