#pragma once

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Foundation/Foundation.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <mach-o/dyld.h>

#include "../shaders/common.h"
#include "arena.hpp"

namespace mp {

static constexpr uint32_t MAX_LAYERS = 8;

enum class EnvType : uint32_t {
    Squared  = ENV_SQUARED,
    Snake    = ENV_SNAKE,
    Breakout = ENV_BREAKOUT,
};

enum class BackendType : uint32_t {
    GPU = 0,
    CPU = 1,
};

struct EnvSpec {
    EnvType     type;
    const char* name;
    uint32_t    obs_dim;
    uint32_t    num_actions;
    size_t      state_bytes;
};

inline EnvSpec get_env_spec(EnvType t) {
    switch (t) {
        case EnvType::Squared:
            return {EnvType::Squared, "squared", SQUARED_OBS_DIM, SQUARED_ACTIONS, sizeof(SquaredState)};
        case EnvType::Snake:
            return {EnvType::Snake, "snake", SNAKE_OBS_DIM, SNAKE_ACTIONS, sizeof(SnakeState)};
        case EnvType::Breakout:
            return {EnvType::Breakout, "breakout", BREAKOUT_OBS_DIM, BREAKOUT_ACTIONS, sizeof(BreakoutState)};
    }
    return {EnvType::Squared, "squared", SQUARED_OBS_DIM, SQUARED_ACTIONS, sizeof(SquaredState)};
}

inline bool parse_env_name(const std::string& s, EnvType& out) {
    if (s == "squared")  { out = EnvType::Squared;  return true; }
    if (s == "snake")    { out = EnvType::Snake;    return true; }
    if (s == "breakout") { out = EnvType::Breakout; return true; }
    return false;
}

struct EngineConfig {
    EnvType     env              = EnvType::Squared;
    BackendType backend          = BackendType::GPU;
    uint32_t    num_envs         = 4096;
    uint32_t    bptt_horizon     = 16;
    uint32_t    hidden_size      = 128;
    uint32_t    num_layers       = 2;
    uint32_t    update_epochs    = 2;
    uint32_t    num_minibatches  = 4;
    uint64_t    total_steps      = 4000000ULL;
    float       lr               = 3e-3f;
    float       gamma            = 0.99f;
    float       gae_lambda       = 0.95f;
    float       clip_coef        = 0.2f;
    float       vf_coef          = 0.5f;
    float       ent_coef         = 0.01f;
    float       max_grad_norm    = 0.5f;
    float       weight_decay     = 0.0f;
    bool        use_fp16         = true; // Mixed-precision FP16 activations/GEMMs + FP32 master weights/PPO
    bool        anneal_lr        = true;
    bool        async_mode       = false;
    bool        no_tui           = false;
    bool        quiet            = false;
    uint32_t    web_port         = 0;
    uint64_t    seed             = 42ULL;
    std::string save_path;
    std::string load_path;
};

struct RuntimeMetrics {
    uint64_t total_steps      = 0;
    uint64_t target_steps     = 0;
    uint64_t total_episodes   = 0;
    uint32_t iteration        = 0;
    uint32_t total_iterations = 0;

    double elapsed_sec        = 0.0;
    double total_sps          = 0.0;
    double rollout_sps        = 0.0;
    double train_sps          = 0.0;

    double rollout_ms         = 0.0;
    double gae_ms             = 0.0;
    double train_ms           = 0.0;
    double sync_ms            = 0.0;

    float ep_return           = 0.0f;
    float ep_length           = 0.0f;
    float policy_loss         = 0.0f;
    float value_loss          = 0.0f;
    float entropy             = 0.0f;
    float approx_kl           = 0.0f;
    float clipfrac            = 0.0f;
    float grad_norm           = 0.0f;
    float lr                  = 0.0f;
    bool  had_nan             = false;

    std::string device_name;
    std::string env_name;
    std::string backend_name;
    uint32_t    num_envs      = 0;
    uint32_t    hidden_size   = 0;
    size_t      total_params  = 0;
    double      uma_mb        = 0.0;
};

// ============================================================================
// Pre-allocated MPS GEMM & Matrix Helpers (FP32 & Mixed-Precision FP16)
// ============================================================================
inline MPSMatrix* make_mps_matrix_dt(
    id<MTLBuffer> buf,
    size_t offset_bytes,
    uint32_t rows,
    uint32_t cols,
    size_t row_bytes,
    MPSDataType dt
) {
    MPSMatrixDescriptor* desc = [MPSMatrixDescriptor
        matrixDescriptorWithRows:rows
                         columns:cols
                        rowBytes:row_bytes
                        dataType:dt];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:offset_bytes descriptor:desc];
}

inline MPSMatrix* make_mps_matrix(id<MTLBuffer> buf, size_t offset_bytes, uint32_t rows, uint32_t cols, MPSDataType dt = MPSDataTypeFloat32) {
    size_t esz = (dt == MPSDataTypeFloat16) ? sizeof(uint16_t) : sizeof(float);
    return make_mps_matrix_dt(buf, offset_bytes, rows, cols, static_cast<size_t>(cols) * esz, dt);
}

inline MPSMatrix* make_mps_matrix(const Tensor& t, uint32_t rows, uint32_t cols, size_t extra_offset_bytes = 0, MPSDataType dt = MPSDataTypeFloat32) {
    size_t esz = (dt == MPSDataTypeFloat16) ? sizeof(uint16_t) : sizeof(float);
    return make_mps_matrix_dt(t.buf, t.offset_bytes + extra_offset_bytes, rows, cols, static_cast<size_t>(cols) * esz, dt);
}

inline MPSMatrixMultiplication* make_mps_gemm(
    id<MTLDevice> device,
    bool transA,
    bool transB,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    double alpha = 1.0,
    double beta = 0.0
) {
    return [[MPSMatrixMultiplication alloc] initWithDevice:device
                                             transposeLeft:transA
                                            transposeRight:transB
                                                resultRows:M
                                             resultColumns:N
                                           interiorColumns:K
                                                     alpha:alpha
                                                      beta:beta];
}

// ============================================================================
// Metal Context: Device, Command Queue, Metallib / Dual Fast+Precise Shader Build
// ============================================================================
struct MetalCtx {
    id<MTLDevice>       device  = nil;
    id<MTLCommandQueue> queue   = nil;
    id<MTLLibrary>      lib_nn  = nil;
    id<MTLLibrary>      lib_env = nil;
    std::string         device_name;
    uint64_t            unified_mem_bytes = 0;
    bool                loaded_from_metallib = false;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    static std::string read_text_file(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) return "";
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    static std::string exe_dir() {
        uint32_t sz = 0;
        _NSGetExecutablePath(nullptr, &sz);
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) != 0) return ".";
        size_t slash = buf.find_last_of('/');
        return (slash == std::string::npos) ? "." : buf.substr(0, slash);
    }

    static std::string strip_common_include(const std::string& src) {
        std::string out;
        out.reserve(src.size());
        std::istringstream iss(src);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.find("#include \"common.h\"") != std::string::npos) {
                out += "// [inlined common.h]\n";
            } else {
                out += line;
                out += '\n';
            }
        }
        return out;
    }

    bool init(bool verbose = false) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "[metalpuffer] FATAL: No Metal device found.\n");
            return false;
        }
        device_name = [device.name UTF8String];
        unified_mem_bytes = static_cast<uint64_t>([NSProcessInfo processInfo].physicalMemory);
        queue = [device newCommandQueue];
        if (!queue) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Failed to create MTLCommandQueue.\n");
            return false;
        }

        std::string edir = exe_dir();
        const std::vector<std::string> lib_candidates = {
            "default.metallib",
            edir + "/default.metallib"
        };
        NSError* err = nil;
        for (const auto& cand : lib_candidates) {
            NSString* path = [NSString stringWithUTF8String:cand.c_str()];
            if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
                NSURL* url = [NSURL fileURLWithPath:path];
                lib_nn = [device newLibraryWithURL:url error:&err];
                if (lib_nn) {
                    lib_env = lib_nn;
                    loaded_from_metallib = true;
                    break;
                }
            }
        }

        if (!lib_nn) {
            const std::vector<std::string> shader_dirs = {
                "shaders",
                edir + "/shaders"
            };
            std::string sdir;
            for (const auto& d : shader_dirs) {
                if (!read_text_file(d + "/common.h").empty()) {
                    sdir = d;
                    break;
                }
            }
            if (sdir.empty()) {
                std::fprintf(stderr, "[metalpuffer] FATAL: Could not locate default.metallib or shaders/common.h\n");
                return false;
            }

            std::string common_src = read_text_file(sdir + "/common.h");
            std::string pn_src     = strip_common_include(read_text_file(sdir + "/puffernet.metal"));
            std::string ppo_src    = strip_common_include(read_text_file(sdir + "/ppo.metal"));
            std::string env_src    = strip_common_include(read_text_file(sdir + "/envs.metal"));

            std::string nn_combined  = common_src + "\n" + pn_src + "\n" + ppo_src;
            std::string env_combined = common_src + "\n" + env_src;

            MTLCompileOptions* opts_nn = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts_nn.mathMode = MTLMathModeFast;
                opts_nn.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            }
            err = nil;
            lib_nn = [device newLibraryWithSource:[NSString stringWithUTF8String:nn_combined.c_str()]
                                          options:opts_nn
                                            error:&err];
            if (!lib_nn) {
                std::fprintf(stderr, "[metalpuffer] FATAL: NN Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
            if (verbose && err) {
                std::fprintf(stderr, "[metalpuffer] NN shader warnings:\n%s\n",
                             [[err localizedDescription] UTF8String]);
            }

            MTLCompileOptions* opts_env = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts_env.mathMode = MTLMathModeSafe;
                opts_env.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
            err = nil;
            lib_env = [device newLibraryWithSource:[NSString stringWithUTF8String:env_combined.c_str()]
                                           options:opts_env
                                             error:&err];
            if (!lib_env) {
                std::fprintf(stderr, "[metalpuffer] FATAL: Env Metal shader compile failed:\n%s\n",
                             err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                return false;
            }
            if (verbose && err) {
                std::fprintf(stderr, "[metalpuffer] Env shader warnings:\n%s\n",
                             [[err localizedDescription] UTF8String]);
            }
        }

        const char* env_kernels[] = {
            "copy_f32", "copy_f16",
            "env_squared_init", "env_squared_step",
            "env_snake_init", "env_snake_step",
            "env_breakout_init", "env_breakout_step",
            "env_squared_init_f16", "env_squared_step_f16",
            "env_snake_init_f16", "env_snake_step_f16",
            "env_breakout_init_f16", "env_breakout_step_f16",
        };
        const char* nn_kernels[] = {
            "cast_f32_to_f16", "cast_obs_f32_to_f16_pad",
            "bias_silu_fwd", "bias_silu_bwd",
            "bias_silu_fwd_f16", "bias_silu_bwd_f16",
            "bias_add_inplace", "add_scalar_bias_out",
            "reduce_bias_p1", "reduce_bias_p1_f16", "reduce_bias_p2",
            "mingru_highway_step_fwd", "mingru_highway_step_fwd_f16",
            "mingru_highway_scan_fwd", "mingru_highway_scan_bwd",
            "mingru_highway_scan_fwd_f16", "mingru_highway_scan_bwd_f16",
            "policy_rng_init",
            "heads_sample_rollout_f16", "critic_boot_rollout_f16",
            "heads_sample_rollout_f32", "critic_boot_rollout_f32",
            "gae_compute",
            "gather_minibatch_obs", "gather_minibatch_obs_f16", "gather_minibatch_obs_f32_to_f16",
            "gather_minibatch_scalars", "gather_minibatch_h0", "gather_minibatch_h0_f16",
            "adv_stats_p1", "adv_stats_p2",
            "ppo_loss_grad_p1", "ppo_loss_grad_p1_f16", "ppo_loss_metrics_finalize",
            "grad_norm_sq_p1", "adamw_fused_clip_step", "adamw_fused_clip_step_f16",
        };

        auto compile_list = [&](id<MTLLibrary> lib, const char** names, size_t count) -> bool {
            for (size_t i = 0; i < count; ++i) {
                const char* kname = names[i];
                id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kname]];
                if (!fn) {
                    std::fprintf(stderr, "[metalpuffer] FATAL: Missing Metal kernel '%s'\n", kname);
                    return false;
                }
                NSError* perr = nil;
                id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso) {
                    std::fprintf(stderr, "[metalpuffer] FATAL: Pipeline failed for '%s': %s\n",
                                 kname, perr ? [[perr localizedDescription] UTF8String] : "");
                    return false;
                }
                pipelines[kname] = pso;
            }
            return true;
        };

        if (!compile_list(lib_env, env_kernels, sizeof(env_kernels) / sizeof(env_kernels[0]))) return false;
        if (!compile_list(lib_nn,  nn_kernels,  sizeof(nn_kernels)  / sizeof(nn_kernels[0])))  return false;
        return true;
    }

    inline id<MTLComputePipelineState> pso(const char* name) const {
        auto it = pipelines.find(name);
        if (it == pipelines.end()) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Unknown pipeline '%s'\n", name);
            std::exit(1);
        }
        return it->second;
    }
};

inline void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t total_threads, uint32_t tg = 256u) {
    if (total_threads == 0) return;
    [enc setComputePipelineState:pso];
    uint32_t groups = (total_threads + tg - 1u) / tg;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t width, uint32_t height, uint32_t tg_x = 32u, uint32_t tg_y = 8u) {
    if (width == 0 || height == 0) return;
    [enc setComputePipelineState:pso];
    uint32_t gx = (width + tg_x - 1u) / tg_x;
    uint32_t gy = (height + tg_y - 1u) / tg_y;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
}

inline void dispatch_groups(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t num_groups, uint32_t tg = 256u) {
    if (num_groups == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(num_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

inline void dispatch_groups_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t gx, uint32_t gy, uint32_t tg_x, uint32_t tg_y) {
    if (gx == 0 || gy == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
}

// ============================================================================
// PufferNet Interface (Supports FP32 and Mixed-Precision FP16 on Apple Silicon)
// ============================================================================
struct LayerWeights {
    Tensor W_blk; // [3*H, H] = [W_z; W_h; W_gate]
    Tensor b_blk; // [3*H]    = [b_z; b_h; b_gate]
};

struct PufferNet {
    uint32_t obs_dim      = 0;
    uint32_t obs_dim_pad  = 0; // multiple of 4 for vectorized FP16 MPS
    uint32_t hidden_size  = 0;
    uint32_t num_layers   = 0;
    uint32_t num_actions  = 0;
    uint32_t A_pad        = 0; // multiple of 4 for FP16 d_logits
    uint32_t rollout_B    = 0;
    uint32_t train_T      = 0;
    uint32_t train_MB     = 0;
    uint32_t train_N      = 0;
    bool     use_fp16     = true;
    bool     need_input_grad = false;

    // Static UMA arenas (weights_f16 mirrors weights_arena 1:1 at half offset)
    Arena weights_arena;
    Arena weights_f16_arena;
    Arena grads_arena;
    Arena opt_m_arena;
    Arena opt_v_arena;
    Arena act_arena;

    // Master FP32 parameter tensors (views into weights_arena)
    Tensor       W_enc, b_enc;
    LayerWeights layers[MAX_LAYERS];
    Tensor       W_actor, b_actor;
    Tensor       W_critic, b_critic;

    // FP32 gradient tensors (identical layout in grads_arena)
    Tensor       dW_enc, db_enc;
    LayerWeights d_layers[MAX_LAYERS];
    Tensor       dW_actor, db_actor;
    Tensor       dW_critic, db_critic;

    // Rollout scratch activations (half when use_fp16, else float)
    Tensor r_obs_f16;  // [rollout_B, obs_dim_pad] half (for CPU backend fp32->fp16 cast)
    Tensor r_enc_pre;  // [rollout_B, H]
    Tensor r_buf_a;    // [rollout_B, H]
    Tensor r_buf_b;    // [rollout_B, H]
    Tensor r_blk_proj; // [rollout_B, 3*H]

    // Training activations & backward scratch (act_elem = 2 in FP16, 4 in FP32)
    Tensor t_obs;                         // [train_N, obs_dim_pad]
    Tensor t_h0[MAX_LAYERS];              // [train_MB, H] views inside t_h0_all
    Tensor t_h0_all;                      // [L, train_MB, H]
    Tensor t_enc_u;                       // [train_N, H]
    Tensor t_layer_in[MAX_LAYERS + 1];    // [train_N, H]
    Tensor t_blk_proj[MAX_LAYERS];        // [train_N, 3*H]
    Tensor t_mg_out[MAX_LAYERS];          // [train_N, H]
    Tensor t_logits;                      // [train_N, A] (always FP32)
    Tensor t_values;                      // [train_N, 1] (always FP32)

    Tensor t_d_logits;                    // [train_N, use_fp16 ? A_pad : A] (act_elem)
    Tensor t_d_values;                    // [train_N, use_fp16 ? 2 : 1]     (act_elem)
    Tensor t_d_cur;                       // [train_N, H]                    (act_elem)
    Tensor t_d_prev;                      // [train_N, H]                    (act_elem)
    Tensor t_d_blk_proj;                  // [train_N, 3*H]                  (act_elem)
    Tensor t_db_seq;                      // [train_MB, 3*H]                 (always FP32)
    Tensor t_db_partials;                 // [32, max(3*H, A)]               (always FP32)
    Tensor t_d_h0_all;                    // [L, train_MB, H]                (always FP32)
    Tensor t_d_enc_u;                     // [train_N, H]                    (act_elem)
    Tensor t_d_obs;                       // [train_N, obs_dim_pad]          (act_elem)

    // Pre-allocated MPSMatrix views (use FP16 weight shadow when use_fp16, FP32 grads always!)
    MPSMatrix* m_W_enc    = nil;
    MPSMatrix* m_W_blk[MAX_LAYERS] = {};
    MPSMatrix* m_W_actor  = nil;
    MPSMatrix* m_W_critic = nil;

    MPSMatrix* m_dW_enc    = nil;
    MPSMatrix* m_dW_blk[MAX_LAYERS] = {};
    MPSMatrix* m_dW_actor  = nil;
    MPSMatrix* m_dW_critic = nil;

    // Rollout MPS ops & matrices (Actor & Critic replaced by fused simdgroup rollout kernels!)
    MPSMatrixMultiplication* gemm_r_enc = nil;
    MPSMatrixMultiplication* gemm_r_blk = nil;

    MPSMatrix* m_r_obs_f16  = nil;
    MPSMatrix* m_r_enc_pre  = nil;
    MPSMatrix* m_r_buf_a    = nil;
    MPSMatrix* m_r_buf_b    = nil;
    MPSMatrix* m_r_blk_proj = nil;

    // Training MPS ops & matrices
    MPSMatrixMultiplication* gemm_t_enc_fwd       = nil;
    MPSMatrixMultiplication* gemm_t_blk_fwd       = nil;
    MPSMatrixMultiplication* gemm_t_actor_fwd     = nil;
    MPSMatrixMultiplication* gemm_t_critic_fwd    = nil;

    MPSMatrixMultiplication* gemm_t_actor_dW      = nil;
    MPSMatrixMultiplication* gemm_t_actor_dX      = nil;
    MPSMatrixMultiplication* gemm_t_critic_dW     = nil;
    MPSMatrixMultiplication* gemm_t_critic_dX_acc = nil;
    MPSMatrixMultiplication* gemm_t_blk_dW        = nil;
    MPSMatrixMultiplication* gemm_t_blk_dX_acc    = nil;
    MPSMatrixMultiplication* gemm_t_enc_dW        = nil;
    MPSMatrixMultiplication* gemm_t_enc_dX        = nil;

    MPSMatrix* m_t_obs        = nil;
    MPSMatrix* m_t_enc_u      = nil;
    MPSMatrix* m_t_layer_in[MAX_LAYERS + 1] = {};
    MPSMatrix* m_t_blk_proj[MAX_LAYERS]     = {};
    MPSMatrix* m_t_logits     = nil;
    MPSMatrix* m_t_values     = nil;
    MPSMatrix* m_t_d_logits   = nil;
    MPSMatrix* m_t_d_values   = nil;
    MPSMatrix* m_t_d_cur      = nil;
    MPSMatrix* m_t_d_prev     = nil;
    MPSMatrix* m_t_d_blk_proj = nil;
    MPSMatrix* m_t_d_enc_u    = nil;
    MPSMatrix* m_t_d_obs      = nil;

    // Cached PSOs
    id<MTLComputePipelineState> pso_cast_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_bias_silu_fwd   = nil;
    id<MTLComputePipelineState> pso_bias_silu_bwd   = nil;
    id<MTLComputePipelineState> pso_bias_add        = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p1  = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p1_f32 = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p2  = nil;
    id<MTLComputePipelineState> pso_blk_step_fwd    = nil;
    id<MTLComputePipelineState> pso_blk_scan_fwd    = nil;
    id<MTLComputePipelineState> pso_blk_scan_bwd    = nil;
    id<MTLComputePipelineState> pso_heads_sample    = nil;
    id<MTLComputePipelineState> pso_critic_boot     = nil;

    void init(
        const MetalCtx& ctx,
        uint32_t obs_dim_,
        uint32_t hidden_size_,
        uint32_t num_layers_,
        uint32_t num_actions_,
        uint32_t rollout_B_,
        uint32_t train_T_,
        uint32_t train_MB_,
        uint64_t seed,
        bool use_fp16_ = true,
        bool need_input_grad_ = false
    );

    void init_weights_orthogonal(uint64_t seed);
    void sync_weights_to_fp16(const MetalCtx& ctx) const;

    // Encodes Encoder + L*(MinGRU+Highway) for rollout batch `rollout_B` and returns pointer to final hidden Tensor.
    const Tensor* encode_rollout_body(
        id<MTLCommandBuffer> cmd,
        MPSMatrix* obs_mat,
        id<MTLBuffer> done_buf, size_t done_offset,
        id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
        id<MTLBuffer> h_out_buf, size_t h_out_base_offset
    ) const;

    // Convenience: encodes fused Actor+Critic heads + PCG32 sample inside an existing compute encoder
    void encode_rollout_heads_sample(
        id<MTLComputeCommandEncoder> enc,
        const Tensor* x_final,
        id<MTLBuffer> rng_buf, size_t rng_offset,
        id<MTLBuffer> act_buf, size_t act_offset,
        id<MTLBuffer> lp_buf,  size_t lp_offset,
        id<MTLBuffer> val_buf, size_t val_offset
    ) const;

    // Convenience: encodes fused Critic bootstrap head inside an existing compute encoder
    void encode_rollout_critic_boot(
        id<MTLComputeCommandEncoder> enc,
        const Tensor* x_final,
        id<MTLBuffer> out_val_buf, size_t out_val_offset
    ) const;

    void encode_train_forward(id<MTLCommandBuffer> cmd, const Tensor& mb_dones) const;
    void encode_train_backward(id<MTLCommandBuffer> cmd, const Tensor& mb_dones) const;

    bool save_checkpoint(const std::string& path) const;
    bool load_checkpoint(const std::string& path);

    inline id<MTLBuffer> active_weights_buf() const {
        return use_fp16 ? weights_f16_arena.buf : weights_arena.buf;
    }
    inline size_t active_weight_offset(const Tensor& w) const {
        return use_fp16 ? (w.offset_bytes >> 1u) : w.offset_bytes;
    }

    size_t logical_param_count() const { return weights_arena.logical_elems; }
    uint32_t padded_param_count() const { return static_cast<uint32_t>(weights_arena.padded_f32_count()); }
    double total_arena_mb() const {
        return weights_arena.mb() + (use_fp16 ? weights_f16_arena.mb() : 0.0) +
               grads_arena.mb() + opt_m_arena.mb() + opt_v_arena.mb() + act_arena.mb();
    }
};

// ============================================================================
// Dashboard & Live Env 0 Snapshot (implemented in src/dashboard.mm)
// ============================================================================
struct Env0Snapshot {
    EnvType       env = EnvType::Squared;
    SquaredState  sq{};
    SnakeState    sn{};
    BreakoutState br{};
};

struct Dashboard {
    bool              use_ansi  = false;
    bool              quiet     = false;
    uint32_t          web_port  = 0;
    std::atomic<bool> stop_flag{false};
    int               server_fd = -1;
    void*             impl      = nullptr;

    void start(const EngineConfig& cfg);
    void update(const RuntimeMetrics& m, const Env0Snapshot& env0, bool force_render = false);
    void stop();
    ~Dashboard();
};

// ============================================================================
// Entry Points (implemented in ppo.mm, protein.mm, tests.mm)
// ============================================================================
struct TrainResult {
    RuntimeMetrics final_metrics;
    float          peak_ep_return = -1e9f;
    bool           success = false;
};

TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg);
int         run_protein_sweep(const MetalCtx& ctx, const EngineConfig& base_cfg, uint32_t num_trials);
int         run_grad_tests(const MetalCtx& ctx);
int         run_env_tests(const MetalCtx& ctx);
int         run_profile_bench(const MetalCtx& ctx);

} // namespace mp
