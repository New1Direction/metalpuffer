#include "metal_ctx.hpp"

#include <sys/sysctl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

static std::string sysctl_str(const char* name) {
    size_t sz = 0;
    if (::sysctlbyname(name, nullptr, &sz, nullptr, 0) != 0 || sz == 0) return "unknown";
    std::string out(sz, '\0');
    if (::sysctlbyname(name, out.data(), &sz, nullptr, 0) != 0) return "unknown";
    while (!out.empty() && out.back() == '\0') out.pop_back();
    return out;
}

static int64_t sysctl_i64(const char* name) {
    int64_t val = 0;
    size_t sz = sizeof(val);
    if (::sysctlbyname(name, &val, &sz, nullptr, 0) != 0) return 0;
    return val;
}

static void print_usage() {
    std::printf(
        "metalpuffer — Native Apple Silicon Metal RL Engine (C11 + Obj-C++ + MSL)\n\n"
        "Usage: ./metalpuffer [options]\n\n"
        "Modes:\n"
        "  --test-grad             Run central finite-difference fp64 gradcheck on all kernels\n"
        "  --test-env              Run CPU/GPU env parity (1000 steps) + raw SPS microbench\n"
        "  --compile-shaders       Validate Metal shader & compute pipeline compilation\n"
        "  --sweep <trials>        Run Protein-lite Pareto hyperparameter sweeper\n\n"
        "Training Options:\n"
        "  --env <name>            squared | snake | breakout (default: squared)\n"
        "  --backend <mode>        gpu | cpu (default: gpu)\n"
        "  --num-envs <N>          Parallel environments (default: 4096)\n"
        "  --bptt <T>              Rollout / BPTT sequence horizon (default: 16)\n"
        "  --hidden <H>            PufferNet hidden size (default: 128)\n"
        "  --layers <L>            Number of MinGRU + Highway blocks (default: 2)\n"
        "  --epochs <E>            PPO update epochs per rollout (default: 2)\n"
        "  --minibatches <M>       Sequence minibatches per epoch (default: 4)\n"
        "  --total-steps <S>       Total environment steps to train (default: 4000000)\n"
        "  --lr <float>            AdamW learning rate (default: 3e-3)\n"
        "  --gamma <float>         Discount factor (default: 0.99)\n"
        "  --gae-lambda <float>    GAE lambda (default: 0.95)\n"
        "  --clip-coef <float>     PPO clip coefficient (default: 0.2)\n"
        "  --vf-coef <float>       Value loss coefficient (default: 0.5)\n"
        "  --ent-coef <float>      Entropy bonus coefficient (default: 0.01)\n"
        "  --max-grad-norm <float> Global L2 gradient clip norm (default: 0.5)\n"
        "  --wd <float>            AdamW weight decay (default: 0.0)\n"
        "  --fp16 / --fp32         Mixed-precision FP16 (default) or pure FP32 mode\n"
        "  --no-anneal             Disable linear LR annealing\n"
        "  --async                 Enable 1-epoch CleanBa double-buffered overlap\n"
        "  --seed <u64>            Random seed (default: 42)\n"
        "  --save <path>           Save binary weights checkpoint on completion\n"
        "  --load <path>           Load binary weights checkpoint at startup\n"
        "  --web <port>            Launch zero-dependency HTTP/SSE Canvas dashboard\n"
        "  --no-tui                Force plain scrolling logs instead of ANSI TUI\n"
        "  --help                  Show this message\n"
    );
}

} // namespace

int main(int argc, char** argv) {
    mp::EngineConfig cfg{};
    bool test_grad = false;
    bool test_env = false;
    bool run_prof = false;
    bool compile_only = false;
    uint32_t sweep_trials = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing argument for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };

        if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        } else if (a == "--test-grad") {
            test_grad = true;
        } else if (a == "--test-env") {
            test_env = true;
        } else if (a == "--profile") {
            run_prof = true;
        } else if (a == "--compile-shaders") {
            compile_only = true;
        } else if (a == "--sweep") {
            sweep_trials = static_cast<uint32_t>(std::strtoul(need_val("--sweep"), nullptr, 10));
        } else if (a == "--env") {
            std::string ename = need_val("--env");
            if (!mp::parse_env_name(ename, cfg.env)) {
                std::fprintf(stderr, "Unknown env '%s' (expected: squared, snake, breakout)\n", ename.c_str());
                return 1;
            }
        } else if (a == "--backend") {
            std::string bname = need_val("--backend");
            if (bname == "gpu") cfg.backend = mp::BackendType::GPU;
            else if (bname == "cpu") cfg.backend = mp::BackendType::CPU;
            else {
                std::fprintf(stderr, "Unknown backend '%s' (expected: gpu, cpu)\n", bname.c_str());
                return 1;
            }
        } else if (a == "--num-envs") {
            cfg.num_envs = static_cast<uint32_t>(std::strtoul(need_val("--num-envs"), nullptr, 10));
        } else if (a == "--bptt") {
            cfg.bptt_horizon = static_cast<uint32_t>(std::strtoul(need_val("--bptt"), nullptr, 10));
        } else if (a == "--hidden") {
            cfg.hidden_size = static_cast<uint32_t>(std::strtoul(need_val("--hidden"), nullptr, 10));
        } else if (a == "--layers") {
            cfg.num_layers = static_cast<uint32_t>(std::strtoul(need_val("--layers"), nullptr, 10));
        } else if (a == "--epochs") {
            cfg.update_epochs = static_cast<uint32_t>(std::strtoul(need_val("--epochs"), nullptr, 10));
        } else if (a == "--minibatches") {
            cfg.num_minibatches = static_cast<uint32_t>(std::strtoul(need_val("--minibatches"), nullptr, 10));
        } else if (a == "--total-steps") {
            cfg.total_steps = static_cast<uint64_t>(std::strtoull(need_val("--total-steps"), nullptr, 10));
        } else if (a == "--lr") {
            cfg.lr = std::strtof(need_val("--lr"), nullptr);
        } else if (a == "--gamma") {
            cfg.gamma = std::strtof(need_val("--gamma"), nullptr);
        } else if (a == "--gae-lambda") {
            cfg.gae_lambda = std::strtof(need_val("--gae-lambda"), nullptr);
        } else if (a == "--clip-coef") {
            cfg.clip_coef = std::strtof(need_val("--clip-coef"), nullptr);
        } else if (a == "--vf-coef") {
            cfg.vf_coef = std::strtof(need_val("--vf-coef"), nullptr);
        } else if (a == "--ent-coef") {
            cfg.ent_coef = std::strtof(need_val("--ent-coef"), nullptr);
        } else if (a == "--max-grad-norm") {
            cfg.max_grad_norm = std::strtof(need_val("--max-grad-norm"), nullptr);
        } else if (a == "--wd") {
            cfg.weight_decay = std::strtof(need_val("--wd"), nullptr);
        } else if (a == "--fp16") {
            cfg.use_fp16 = true;
        } else if (a == "--fp32") {
            cfg.use_fp16 = false;
        } else if (a == "--no-anneal") {
            cfg.anneal_lr = false;
        } else if (a == "--async") {
            cfg.async_mode = true;
        } else if (a == "--seed") {
            cfg.seed = static_cast<uint64_t>(std::strtoull(need_val("--seed"), nullptr, 10));
        } else if (a == "--save") {
            cfg.save_path = need_val("--save");
        } else if (a == "--load") {
            cfg.load_path = need_val("--load");
        } else if (a == "--web") {
            cfg.web_port = static_cast<uint32_t>(std::strtoul(need_val("--web"), nullptr, 10));
        } else if (a == "--no-tui") {
            cfg.no_tui = true;
        } else {
            std::fprintf(stderr, "Unknown option: %s (try --help)\n", a.c_str());
            return 1;
        }
    }

    mp::MetalCtx ctx;
    if (!ctx.init(compile_only)) {
        return 1;
    }

    std::string cpu_brand = sysctl_str("machdep.cpu.brand_string");
    int64_t p_cores = sysctl_i64("hw.perflevel0.physicalcpu");
    int64_t e_cores = sysctl_i64("hw.perflevel1.physicalcpu");
    double ram_gb   = static_cast<double>(ctx.unified_mem_bytes) / (1024.0 * 1024.0 * 1024.0);

    if (compile_only) {
        std::printf("[metalpuffer] Shaders validated: %zu compute pipelines ready on %s (%s)\n",
                    ctx.pipelines.size(), ctx.device_name.c_str(),
                    ctx.loaded_from_metallib ? "default.metallib" : "Metal runtime compiler");
        return 0;
    }

    std::printf("[metalpuffer] Hardware: %s (%lldP+%lldE cores) | GPU: %s | Unified RAM: %.1f GB | Shaders: %s\n",
                cpu_brand.c_str(),
                static_cast<long long>(p_cores),
                static_cast<long long>(e_cores),
                ctx.device_name.c_str(),
                ram_gb,
                ctx.loaded_from_metallib ? "default.metallib" : "runtime MSL");

    if (test_grad) {
        return mp::run_grad_tests(ctx);
    }
    if (test_env) {
        return mp::run_env_tests(ctx);
    }
    if (run_prof) {
        return mp::run_profile_bench(ctx);
    }
    if (sweep_trials > 0) {
        return mp::run_protein_sweep(ctx, cfg, sweep_trials);
    }

    mp::TrainResult res = mp::run_ppo_training(ctx, cfg);
    const auto& m = res.final_metrics;
    std::printf("\n[metalpuffer] Finished %s (%s): steps=%llu | time=%.2fs | Total SPS=%.0f | "
                "final_ep_return=%.3f (peak=%.3f) | ep_len=%.1f | approx_kl=%.5f | NaNs=%s\n",
                m.env_name.c_str(), m.backend_name.c_str(),
                static_cast<unsigned long long>(m.total_steps),
                m.elapsed_sec, m.total_sps,
                m.ep_return, res.peak_ep_return, m.ep_length, m.approx_kl,
                m.had_nan ? "YES" : "NO");
    return res.success ? 0 : 1;
}
