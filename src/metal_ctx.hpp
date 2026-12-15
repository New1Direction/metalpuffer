#pragma once

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Foundation/Foundation.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <mach-o/dyld.h>

#include "../shaders/common.h"
#include "../envs/plugin_abi.h"
#include "arena.hpp"

namespace mp {

static constexpr uint32_t MAX_LAYERS = 8;

enum class EnvType : uint32_t {
    Squared   = ENV_SQUARED,
    Snake     = ENV_SNAKE,
    Breakout  = ENV_BREAKOUT,
    PluginCpu = ENV_PLUGIN_CPU,
    PluginGpu = ENV_PLUGIN_GPU,
};

enum class BackendType : uint32_t {
    GPU = 0,
    CPU = 1,
};

// ============================================================================
// General Action Space Descriptor (Discrete, MultiDiscrete, Continuous Gaussian)
// ============================================================================
struct ActionSpec {
    uint32_t action_type     = ACT_DISCRETE;
    uint32_t action_branches = 1;
    uint32_t branch_sizes[MAX_ACT_BRANCHES] = {1, 0, 0, 0, 0, 0, 0, 0};
    uint32_t actor_out_dim   = 1;

    uint32_t action_stride() const { return action_branches; }
    uint32_t log_std_dim() const { return (action_type == ACT_CONTINUOUS) ? action_branches : 0u; }

    static ActionSpec discrete(uint32_t A) {
        ActionSpec s{};
        s.action_type     = ACT_DISCRETE;
        s.action_branches = 1u;
        s.branch_sizes[0] = A;
        s.actor_out_dim   = A;
        return s;
    }

    static ActionSpec multi_discrete(const uint32_t* sizes, uint32_t K) {
        ActionSpec s{};
        s.action_type     = ACT_MULTIDISCRETE;
        s.action_branches = K;
        uint32_t sum = 0u;
        for (uint32_t i = 0; i < K && i < MAX_ACT_BRANCHES; ++i) {
            s.branch_sizes[i] = sizes[i];
            sum += sizes[i];
        }
        s.actor_out_dim = sum;
        return s;
    }

    static ActionSpec continuous(uint32_t D) {
        ActionSpec s{};
        s.action_type     = ACT_CONTINUOUS;
        s.action_branches = D;
        s.branch_sizes[0] = D;
        s.actor_out_dim   = D;
        return s;
    }

    bool valid(std::string* err = nullptr) const {
        if (action_type == ACT_DISCRETE) {
            if (action_branches != 1u || branch_sizes[0] < 2u || branch_sizes[0] > MAX_ACT_HEAD_DIM) {
                if (err) *err = "Discrete action space requires 2 <= num_actions <= 32";
                return false;
            }
            return actor_out_dim == branch_sizes[0];
        } else if (action_type == ACT_MULTIDISCRETE) {
            if (action_branches == 0u || action_branches > MAX_ACT_BRANCHES) {
                if (err) *err = "MultiDiscrete requires 1..8 branches";
                return false;
            }
            uint32_t sum = 0u;
            for (uint32_t i = 0; i < action_branches; ++i) {
                if (branch_sizes[i] < 2u) {
                    if (err) *err = "Each MultiDiscrete branch must have size >= 2";
                    return false;
                }
                sum += branch_sizes[i];
            }
            if (sum > MAX_ACT_HEAD_DIM) {
                if (err) *err = "MultiDiscrete sum(branch_sizes) must be <= 32";
                return false;
            }
            return actor_out_dim == sum;
        } else if (action_type == ACT_CONTINUOUS) {
            if (action_branches == 0u || action_branches > MAX_CONT_DIM) {
                if (err) *err = "Continuous action_dim must be in 1..16";
                return false;
            }
            return actor_out_dim == action_branches;
        }
        if (err) *err = "Unknown action_type";
        return false;
    }

    bool equals(const ActionSpec& o) const {
        if (action_type != o.action_type || action_branches != o.action_branches || actor_out_dim != o.actor_out_dim)
            return false;
        if (action_type != ACT_CONTINUOUS) {
            for (uint32_t i = 0; i < action_branches; ++i) {
                if (branch_sizes[i] != o.branch_sizes[i]) return false;
            }
        }
        return true;
    }

    std::string describe() const {
        if (action_type == ACT_DISCRETE) return "discrete(" + std::to_string(branch_sizes[0]) + ")";
        if (action_type == ACT_CONTINUOUS) return "continuous(" + std::to_string(action_branches) + ")";
        std::string out = "multidiscrete(";
        for (uint32_t i = 0; i < action_branches; ++i) {
            if (i > 0) out += ",";
            out += std::to_string(branch_sizes[i]);
        }
        out += ")";
        return out;
    }
};

struct EnvSpec {
    EnvType     type           = EnvType::Squared;
    std::string name           = "squared";
    uint32_t    obs_dim        = SQUARED_OBS_DIM;
    ActionSpec  act_spec       = ActionSpec::discrete(SQUARED_ACTIONS);
    size_t      state_bytes    = sizeof(SquaredState);
    uint32_t    agents_per_env = 1;
};

inline EnvSpec get_env_spec(EnvType t) {
    switch (t) {
        case EnvType::Squared:
            return {EnvType::Squared, "squared", SQUARED_OBS_DIM, ActionSpec::discrete(SQUARED_ACTIONS), sizeof(SquaredState), 1u};
        case EnvType::Snake:
            return {EnvType::Snake, "snake", SNAKE_OBS_DIM, ActionSpec::discrete(SNAKE_ACTIONS), sizeof(SnakeState), 1u};
        case EnvType::Breakout:
            return {EnvType::Breakout, "breakout", BREAKOUT_OBS_DIM, ActionSpec::discrete(BREAKOUT_ACTIONS), sizeof(BreakoutState), 1u};
        default:
            return {EnvType::Squared, "squared", SQUARED_OBS_DIM, ActionSpec::discrete(SQUARED_ACTIONS), sizeof(SquaredState), 1u};
    }
}

inline bool parse_env_name(const std::string& s, EnvType& out) {
    if (s == "squared")  { out = EnvType::Squared;  return true; }
    if (s == "snake")    { out = EnvType::Snake;    return true; }
    if (s == "breakout") { out = EnvType::Breakout; return true; }
    return false;
}

struct EngineConfig {
    EnvType     env                = EnvType::Squared;
    BackendType backend            = BackendType::GPU;
    bool        backend_explicit   = false;
    uint32_t    num_envs           = 4096;
    uint32_t    bptt_horizon       = 16;
    uint32_t    hidden_size        = 128;
    uint32_t    num_layers         = 2;
    uint32_t    update_epochs      = 2;
    uint32_t    num_minibatches    = 4;
    uint64_t    total_steps        = 4000000ULL;
    float       lr                 = 3e-3f;
    float       gamma              = 0.99f;
    float       gae_lambda         = 0.95f;
    float       clip_coef          = 0.2f;
    float       vf_coef            = 0.5f;
    float       ent_coef           = 0.01f;
    float       max_grad_norm      = 0.5f;
    float       weight_decay       = 0.0f;
    bool        use_fp16           = true;  // Mixed-precision FP16 activations/GEMMs + FP32 master weights/PPO
    bool        use_obs_rms        = false; // Online GPU Welford observation normalization
    bool        anneal_lr          = true;
    bool        async_mode         = false;
    bool        no_tui             = false;
    bool        quiet              = false;
    uint32_t    web_port           = 0;
    uint64_t    seed               = 42ULL;
    std::string save_path;
    std::string load_path;
    std::string export_infer_path;
    std::string env_lib_path;
    std::string env_metal_path;
    bool        eval_mode          = false;
    uint32_t    eval_episodes      = 500;
    bool        eval_deterministic = true;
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
    std::string         shader_dir;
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
            if (line.find("#include \"common.h\"") != std::string::npos ||
                line.find("#include \"../shaders/common.h\"") != std::string::npos) {
                out += "// [inlined common.h]\n";
            } else {
                out += line;
                out += '\n';
            }
        }
        return out;
    }

    std::string locate_shader_dir() const {
        if (!shader_dir.empty()) return shader_dir;
        std::string edir = exe_dir();
        const std::vector<std::string> candidates = {
            "shaders",
            edir + "/shaders",
            edir + "/../shaders"
        };
        for (const auto& d : candidates) {
            if (!read_text_file(d + "/common.h").empty()) return d;
        }
        return "";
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

        shader_dir = locate_shader_dir();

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
            if (shader_dir.empty()) {
                std::fprintf(stderr, "[metalpuffer] FATAL: Could not locate default.metallib or shaders/common.h\n");
                return false;
            }

            std::string common_src = read_text_file(shader_dir + "/common.h");
            std::string pn_src     = strip_common_include(read_text_file(shader_dir + "/puffernet.metal"));
            std::string ppo_src    = strip_common_include(read_text_file(shader_dir + "/ppo.metal"));
            std::string env_src    = strip_common_include(read_text_file(shader_dir + "/envs.metal"));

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
            "norm_obs_f16_to_f16", "norm_obs_f32_to_f32",
            "obs_rms_update_f16", "obs_rms_update_f32",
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

// ============================================================================
// Drop-in Environment Plugins: C11 Zero-Copy .dylib & Runtime-Compiled .metal
// ============================================================================
struct CpuPlugin {
    void*              dl_handle = nullptr;
    MPPluginSpec       raw_spec{};
    mp_plugin_init_fn  fn_init   = nullptr;
    mp_plugin_step_fn  fn_step   = nullptr;
    mp_plugin_close_fn fn_close  = nullptr;
    EnvSpec            env_spec{};

    CpuPlugin() = default;
    CpuPlugin(const CpuPlugin&) = delete;
    CpuPlugin& operator=(const CpuPlugin&) = delete;
    ~CpuPlugin() { unload(); }

    bool load(const std::string& path) {
        unload();
        dl_handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dl_handle) {
            std::fprintf(stderr, "[metalpuffer] FATAL: dlopen('%s') failed: %s\n", path.c_str(), ::dlerror());
            return false;
        }
        auto fn_spec = reinterpret_cast<mp_plugin_spec_fn>(::dlsym(dl_handle, "mp_plugin_spec"));
        fn_init      = reinterpret_cast<mp_plugin_init_fn>(::dlsym(dl_handle, "mp_plugin_init"));
        fn_step      = reinterpret_cast<mp_plugin_step_fn>(::dlsym(dl_handle, "mp_plugin_step"));
        fn_close     = reinterpret_cast<mp_plugin_close_fn>(::dlsym(dl_handle, "mp_plugin_close"));
        if (!fn_spec || !fn_init || !fn_step) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Plugin '%s' must export mp_plugin_spec, mp_plugin_init, mp_plugin_step\n",
                         path.c_str());
            unload();
            return false;
        }
        raw_spec = fn_spec();
        if (raw_spec.abi_version != MP_PLUGIN_ABI_VERSION) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Plugin ABI mismatch (got %u, expected %u)\n",
                         raw_spec.abi_version, MP_PLUGIN_ABI_VERSION);
            unload();
            return false;
        }
        if (raw_spec.obs_dim == 0u || raw_spec.state_bytes_per_agent == 0u) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Plugin obs_dim and state_bytes_per_agent must be > 0\n");
            unload();
            return false;
        }
        ActionSpec as{};
        if (raw_spec.action_type == ACT_DISCRETE) {
            as = ActionSpec::discrete(raw_spec.branch_sizes[0]);
        } else if (raw_spec.action_type == ACT_MULTIDISCRETE) {
            as = ActionSpec::multi_discrete(raw_spec.branch_sizes, raw_spec.action_branches);
        } else if (raw_spec.action_type == ACT_CONTINUOUS) {
            as = ActionSpec::continuous(raw_spec.action_branches);
        } else {
            std::fprintf(stderr, "[metalpuffer] FATAL: Unknown plugin action_type=%u\n", raw_spec.action_type);
            unload();
            return false;
        }
        std::string verr;
        if (!as.valid(&verr)) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Invalid plugin action space: %s\n", verr.c_str());
            unload();
            return false;
        }

        env_spec.type           = EnvType::PluginCpu;
        env_spec.name           = raw_spec.name ? raw_spec.name : "cpu_plugin";
        env_spec.obs_dim        = raw_spec.obs_dim;
        env_spec.act_spec       = as;
        env_spec.state_bytes    = raw_spec.state_bytes_per_agent;
        env_spec.agents_per_env = std::max(1u, raw_spec.agents_per_env);
        return true;
    }

    void unload() {
        if (dl_handle) {
            ::dlclose(dl_handle);
            dl_handle = nullptr;
        }
        fn_init = nullptr;
        fn_step = nullptr;
        fn_close = nullptr;
    }
};

struct GpuMetalPlugin {
    id<MTLLibrary>              lib      = nil;
    id<MTLComputePipelineState> pso_init = nil;
    id<MTLComputePipelineState> pso_step = nil;
    EnvSpec                     env_spec{};

    bool load(const MetalCtx& ctx, const std::string& path, bool obs_f16) {
        std::string user_src = MetalCtx::read_text_file(path);
        if (user_src.empty()) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Cannot read Metal env plugin '%s'\n", path.c_str());
            return false;
        }

        // Parse // @mp_env key=val metadata header
        std::string ename = "gpu_plugin";
        uint32_t obs_dim = 0u;
        size_t state_bytes = 0u;
        uint32_t agents_per_env = 1u;
        std::string act_type_str = "discrete";
        uint32_t act_dim = 0u;
        std::vector<uint32_t> branches;
        bool found_header = false;

        std::istringstream iss(user_src);
        std::string line;
        while (std::getline(iss, line)) {
            size_t pos = line.find("@mp_env");
            if (pos == std::string::npos) continue;
            found_header = true;
            std::istringstream tok_ss(line.substr(pos + 7));
            std::string kv;
            while (tok_ss >> kv) {
                size_t eq = kv.find('=');
                if (eq == std::string::npos) continue;
                std::string k = kv.substr(0, eq);
                std::string v = kv.substr(eq + 1);
                if (k == "name")                ename = v;
                else if (k == "obs_dim")        obs_dim = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "state_bytes")    state_bytes = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
                else if (k == "agents_per_env") agents_per_env = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "action_type")    act_type_str = v;
                else if (k == "action_dim")     act_dim = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
                else if (k == "branches") {
                    std::istringstream bss(v);
                    std::string item;
                    while (std::getline(bss, item, ',')) {
                        if (!item.empty()) branches.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
                    }
                }
            }
        }

        if (!found_header || obs_dim == 0u || state_bytes == 0u) {
            std::fprintf(stderr,
                "[metalpuffer] FATAL: Metal env plugin '%s' missing header:\n"
                "  // @mp_env name=<id> obs_dim=<N> action_type=discrete|multidiscrete|continuous action_dim=<D> state_bytes=<B>\n",
                path.c_str());
            return false;
        }

        ActionSpec as{};
        if (act_type_str == "discrete") {
            as = ActionSpec::discrete(act_dim > 0 ? act_dim : (branches.empty() ? 0u : branches[0]));
        } else if (act_type_str == "multidiscrete") {
            as = ActionSpec::multi_discrete(branches.data(), static_cast<uint32_t>(branches.size()));
        } else if (act_type_str == "continuous") {
            as = ActionSpec::continuous(act_dim);
        } else {
            std::fprintf(stderr, "[metalpuffer] FATAL: Unknown @mp_env action_type='%s'\n", act_type_str.c_str());
            return false;
        }
        std::string verr;
        if (!as.valid(&verr)) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Invalid @mp_env action space: %s\n", verr.c_str());
            return false;
        }

        std::string sdir = ctx.locate_shader_dir();
        if (sdir.empty()) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Cannot locate shaders/common.h for --env-metal compilation\n");
            return false;
        }
        std::string common_src = MetalCtx::read_text_file(sdir + "/common.h");
        std::string preamble = common_src + "\n"
            "static inline void gpu_record_episode(device EpisodeStatsBuf* stats, float ep_ret, float ep_len) {\n"
            "    if (stats) {\n"
            "        uint32_t slot = atomic_fetch_add_explicit(&stats->write_idx, 1u, memory_order_relaxed) & STATS_RING_MASK;\n"
            "        stats->returns[slot] = ep_ret;\n"
            "        stats->lengths[slot] = ep_len;\n"
            "    }\n"
            "}\n";
        if (obs_f16) {
            preamble += "#define MP_OBS_F16 1\n"
                        "typedef half mp_obs_t;\n"
                        "#define MP_OBS_STRIDE(p) ((p).obs_dim_pad)\n";
        } else {
            preamble += "#define MP_OBS_F16 0\n"
                        "typedef float mp_obs_t;\n"
                        "#define MP_OBS_STRIDE(p) ((p).obs_dim)\n";
        }
        preamble +=
            "static inline void mp_write_obs(device mp_obs_t* obs_base, uint32_t env_id, constant EnvKernelParams& p, uint32_t idx, float val) {\n"
            "    obs_base[(size_t)env_id * MP_OBS_STRIDE(p) + idx] = (mp_obs_t)val;\n"
            "}\n"
            "static inline void mp_zero_obs_pad(device mp_obs_t* obs_base, uint32_t env_id, constant EnvKernelParams& p) {\n"
            "    for (uint32_t d = p.obs_dim; d < MP_OBS_STRIDE(p); ++d) {\n"
            "        obs_base[(size_t)env_id * MP_OBS_STRIDE(p) + d] = (mp_obs_t)0.0f;\n"
            "    }\n"
            "}\n\n";

        std::string full_src = preamble + MetalCtx::strip_common_include(user_src);

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError* err = nil;
        lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:full_src.c_str()]
                                       options:opts
                                         error:&err];
        if (!lib) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Metal env plugin compile failed (%s):\n%s\n",
                         path.c_str(), err ? [[err localizedDescription] UTF8String] : "(unknown)");
            return false;
        }
        id<MTLFunction> fn_init = [lib newFunctionWithName:@"mp_env_init"];
        id<MTLFunction> fn_step = [lib newFunctionWithName:@"mp_env_step"];
        if (!fn_init || !fn_step) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Metal env plugin '%s' must define kernel void mp_env_init and mp_env_step\n",
                         path.c_str());
            return false;
        }
        err = nil;
        pso_init = [ctx.device newComputePipelineStateWithFunction:fn_init error:&err];
        if (!pso_init) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Pipeline failed for mp_env_init: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "");
            return false;
        }
        err = nil;
        pso_step = [ctx.device newComputePipelineStateWithFunction:fn_step error:&err];
        if (!pso_step) {
            std::fprintf(stderr, "[metalpuffer] FATAL: Pipeline failed for mp_env_step: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "");
            return false;
        }

        env_spec.type           = EnvType::PluginGpu;
        env_spec.name           = ename;
        env_spec.obs_dim        = obs_dim;
        env_spec.act_spec       = as;
        env_spec.state_bytes    = state_bytes;
        env_spec.agents_per_env = std::max(1u, agents_per_env);
        return true;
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
// Checkpoint Header (v4: supports ActionSpec + optional obs_rms stats)
// ============================================================================
struct CheckpointHeader {
    uint32_t magic;            // 0x4D505546u ("MPUF")
    uint32_t version;          // 4u
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t use_obs_rms;
    uint64_t weights_bytes;
};

// ============================================================================
// PufferNet Interface (FP32 / Mixed-Precision FP16, Discrete/MultiDiscrete/Continuous, obs_rms)
// ============================================================================
struct LayerWeights {
    Tensor W_blk; // [3*H, H] = [W_z; W_h; W_gate]
    Tensor b_blk; // [3*H]    = [b_z; b_h; b_gate]
};

struct PufferNet {
    uint32_t   obs_dim         = 0;
    uint32_t   obs_dim_pad     = 0; // multiple of 4 for vectorized FP16 MPS
    uint32_t   hidden_size     = 0;
    uint32_t   num_layers      = 0;
    ActionSpec act_spec{};
    uint32_t   actor_out_dim   = 0;
    uint32_t   actor_out_pad   = 0; // multiple of 4 for FP16 d_logits
    uint32_t   rollout_B       = 0;
    uint32_t   train_T         = 0;
    uint32_t   train_MB        = 0;
    uint32_t   train_N         = 0;
    bool       use_fp16        = true;
    bool       has_obs_rms     = false;
    bool       need_input_grad = false;

    // Static UMA arenas (weights_f16 mirrors weights_arena 1:1 at half offset)
    Arena weights_arena;
    Arena weights_f16_arena;
    Arena grads_arena;
    Arena opt_m_arena;
    Arena opt_v_arena;
    Arena act_arena;
    Arena obs_rms_arena;

    // Master FP32 parameter tensors (views into weights_arena)
    Tensor       W_enc, b_enc;
    LayerWeights layers[MAX_LAYERS];
    Tensor       W_actor, b_actor;
    Tensor       log_std; // [max(1, cont_dim)] (unused & zero-grad for discrete/multidiscrete)
    Tensor       W_critic, b_critic;

    // FP32 gradient tensors (identical layout in grads_arena)
    Tensor       dW_enc, db_enc;
    LayerWeights d_layers[MAX_LAYERS];
    Tensor       dW_actor, db_actor;
    Tensor       d_log_std;
    Tensor       dW_critic, db_critic;

    // Online GPU Welford observation normalization state (always FP32, in obs_rms_arena)
    Tensor       rms_count;   // [obs_dim]
    Tensor       rms_mean;    // [obs_dim]
    Tensor       rms_m2;      // [obs_dim]
    Tensor       rms_inv_std; // [obs_dim] (initialized to 1.0f)

    // Rollout scratch activations (half when use_fp16, else float)
    Tensor r_obs_work; // [rollout_B, obs_dim_pad] (for fp32->fp16 cast, obs_rms norm, or odd obs_dim pad)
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
    Tensor t_logits;                      // [train_N, actor_out_dim] (always FP32)
    Tensor t_values;                      // [train_N, 1]             (always FP32)

    Tensor t_d_logits;                    // [train_N, use_fp16 ? actor_out_pad : actor_out_dim] (act_elem)
    Tensor t_d_values;                    // [train_N, use_fp16 ? 2 : 1]                         (act_elem)
    Tensor t_d_cur;                       // [train_N, H]                                        (act_elem)
    Tensor t_d_prev;                      // [train_N, H]                                        (act_elem)
    Tensor t_d_blk_proj;                  // [train_N, 3*H]                                      (act_elem)
    Tensor t_db_seq;                      // [train_MB, 3*H]                                     (always FP32)
    Tensor t_db_partials;                 // [32, max(3*H, actor_out_pad)]                       (always FP32)
    Tensor t_d_h0_all;                    // [L, train_MB, H]                                    (always FP32)
    Tensor t_d_enc_u;                     // [train_N, H]                                        (act_elem)
    Tensor t_d_obs;                       // [train_N, obs_dim_pad]                              (act_elem)

    // Pre-allocated MPSMatrix views
    MPSMatrix* m_W_enc    = nil;
    MPSMatrix* m_W_blk[MAX_LAYERS] = {};
    MPSMatrix* m_W_actor  = nil;
    MPSMatrix* m_W_critic = nil;

    MPSMatrix* m_dW_enc    = nil;
    MPSMatrix* m_dW_blk[MAX_LAYERS] = {};
    MPSMatrix* m_dW_actor  = nil;
    MPSMatrix* m_dW_critic = nil;

    // Rollout MPS ops & matrices
    MPSMatrixMultiplication* gemm_r_enc = nil;
    MPSMatrixMultiplication* gemm_r_blk = nil;

    MPSMatrix* m_r_obs_work = nil;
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
    id<MTLComputePipelineState> pso_cast_f32_to_f16    = nil;
    id<MTLComputePipelineState> pso_cast_obs           = nil;
    id<MTLComputePipelineState> pso_norm_obs_f16       = nil;
    id<MTLComputePipelineState> pso_norm_obs_f32       = nil;
    id<MTLComputePipelineState> pso_obs_rms_f16        = nil;
    id<MTLComputePipelineState> pso_obs_rms_f32        = nil;
    id<MTLComputePipelineState> pso_bias_silu_fwd      = nil;
    id<MTLComputePipelineState> pso_bias_silu_bwd      = nil;
    id<MTLComputePipelineState> pso_bias_add           = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p1     = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p1_f32 = nil;
    id<MTLComputePipelineState> pso_reduce_bias_p2     = nil;
    id<MTLComputePipelineState> pso_blk_step_fwd       = nil;
    id<MTLComputePipelineState> pso_blk_scan_fwd       = nil;
    id<MTLComputePipelineState> pso_blk_scan_bwd       = nil;
    id<MTLComputePipelineState> pso_heads_sample       = nil;
    id<MTLComputePipelineState> pso_critic_boot        = nil;

    void init(
        const MetalCtx& ctx,
        uint32_t obs_dim_,
        uint32_t hidden_size_,
        uint32_t num_layers_,
        const ActionSpec& act_spec_,
        uint32_t rollout_B_,
        uint32_t train_T_,
        uint32_t train_MB_,
        uint64_t seed,
        bool use_fp16_ = true,
        bool need_input_grad_ = false
    );

    void init_weights_orthogonal(uint64_t seed);
    void sync_weights_to_fp16(const MetalCtx& ctx) const;

    void encode_obs_rms_update(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> obs_buf, size_t obs_offset,
        uint32_t N, bool obs_is_f16
    ) const;

    const Tensor* encode_rollout_body(
        id<MTLCommandBuffer> cmd,
        MPSMatrix* obs_mat,
        id<MTLBuffer> done_buf, size_t done_offset,
        id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
        id<MTLBuffer> h_out_buf, size_t h_out_base_offset
    ) const;

    void encode_rollout_heads_sample(
        id<MTLComputeCommandEncoder> enc,
        const Tensor* x_final,
        id<MTLBuffer> rng_buf, size_t rng_offset,
        id<MTLBuffer> act_buf, size_t act_offset,
        id<MTLBuffer> lp_buf,  size_t lp_offset,
        id<MTLBuffer> val_buf, size_t val_offset,
        bool deterministic = false
    ) const;

    void encode_rollout_critic_boot(
        id<MTLComputeCommandEncoder> enc,
        const Tensor* x_final,
        id<MTLBuffer> out_val_buf, size_t out_val_offset
    ) const;

    void encode_train_forward(id<MTLCommandBuffer> cmd, const Tensor& mb_dones) const;
    void encode_train_backward(id<MTLCommandBuffer> cmd, const Tensor& mb_dones) const;

    static bool peek_checkpoint(const std::string& path, CheckpointHeader& hdr);
    bool save_checkpoint(const std::string& path) const;
    bool load_checkpoint(const std::string& path);

    bool export_infer(const std::string& path) const;
    bool export_infer_json(const std::string& path) const;
    bool export_infer_mpw(const std::string& path) const;

    inline id<MTLBuffer> active_weights_buf() const {
        return use_fp16 ? weights_f16_arena.buf : weights_arena.buf;
    }
    inline size_t active_weight_offset(const Tensor& w) const {
        return use_fp16 ? (w.offset_bytes >> 1u) : w.offset_bytes;
    }

    size_t logical_param_count() const {
        size_t dummy = (act_spec.action_type == ACT_CONTINUOUS) ? 0u : 1u;
        return weights_arena.logical_elems - dummy;
    }
    uint32_t padded_param_count() const { return static_cast<uint32_t>(weights_arena.padded_f32_count()); }
    double total_arena_mb() const {
        return weights_arena.mb() + (use_fp16 ? weights_f16_arena.mb() : 0.0) +
               grads_arena.mb() + opt_m_arena.mb() + opt_v_arena.mb() +
               act_arena.mb() + obs_rms_arena.mb();
    }
};

// ============================================================================
// Dashboard & Live Env 0 Snapshot (implemented in src/dashboard.mm)
// ============================================================================
struct Env0Snapshot {
    EnvType       env = EnvType::Squared;
    std::string   plugin_name;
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

struct EvalResult {
    uint64_t episodes    = 0;
    uint64_t total_steps = 0;
    double   elapsed_sec = 0.0;
    double   eval_sps    = 0.0;
    double   mean_return = 0.0;
    double   std_return  = 0.0;
    double   min_return  = 0.0;
    double   max_return  = 0.0;
    double   mean_length = 0.0;
    bool     success     = false;
};

TrainResult run_ppo_training(const MetalCtx& ctx, const EngineConfig& cfg);
EvalResult  run_ppo_eval(const MetalCtx& ctx, const EngineConfig& cfg);
int         run_protein_sweep(const MetalCtx& ctx, const EngineConfig& base_cfg, uint32_t num_trials);
int         run_grad_tests(const MetalCtx& ctx);
int         run_env_tests(const MetalCtx& ctx);
int         run_profile_bench(const MetalCtx& ctx);

} // namespace mp
