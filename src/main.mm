#include "metal_ctx.hpp"

#include <sys/sysctl.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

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

static bool parse_obs_shape(const std::string& s, uint32_t& c, uint32_t& h, uint32_t& w) {
    std::istringstream ss(s);
    std::string tok;
    std::vector<uint32_t> vals;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) vals.push_back(static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 10)));
    }
    if (vals.size() != 3 || vals[0] == 0 || vals[1] == 0 || vals[2] == 0) return false;
    c = vals[0]; h = vals[1]; w = vals[2];
    return true;
}

static void print_usage() {
    std::printf(
        "metalpuffer — Native Apple Silicon Metal RL Engine (C11 + Obj-C++ + MSL)\n\n"
        "Usage: ./metalpuffer [options]\n\n"
        "Modes:\n"
        "  --test-grad             Run central finite-difference fp64 gradcheck (all spaces, Conv2D, CTDE, KL, BC)\n"
        "  --test-env              Run CPU/GPU env parity (1000 steps) + raw SPS microbench\n"
        "  --compile-shaders       Validate Metal shader & compute pipeline compilation\n"
        "  --sweep <trials>        Run Protein-lite Pareto hyperparameter sweeper\n"
        "  --bc <demos.bin>        Behavior Cloning pretraining from recorded MPDM demos\n"
        "  --eval [ckpt]           Evaluate a trained checkpoint (use with --load or inline path)\n"
        "  --convert <in> <out>    Convert checkpoint to standalone inference file (.json or .mpw)\n\n"
        "Environment & Plugin Options:\n"
        "  --env <name>            squared | snake | breakout (default: squared)\n"
        "  --env-lib <path.dylib>  Load drop-in C11 zero-copy UMA plugin (ABI v3: CTDE, masks, render, metrics)\n"
        "  --env-metal <path.mtl>  Runtime-compile drop-in pure-GPU Metal environment plugin\n"
        "  --backend <mode>        gpu | cpu (default: gpu; auto-set by --env-lib / --env-metal)\n\n"
        "Model, Hard-Task RL, Curriculum & Multi-Agent Options:\n"
        "  --obs-shape <C,H,W>     Enable 2-layer MPS-GEMM/SRAM-tiled Conv2D encoder on leading C*H*W obs\n"
        "  --obs-rms               Enable online GPU Welford observation normalization\n"
        "  --symlog                Enable scale-invariant DreamerV3-style symlog value critic\n"
        "  --squash-actions        Use bounded tanh-squashed Gaussian with exact Jacobian for continuous envs\n"
        "  --bc-epochs <E>         Number of epochs for --bc Behavior Cloning (default: 20)\n"
        "  --kl-ref <ckpt>         Frozen reference policy checkpoint for KL-anchored PPO\n"
        "  --kl-coef <float>       Reverse-KL anchor penalty coefficient (default: 0.0)\n"
        "  --curriculum <metric>   Auto-ramp difficulty [0..1] when <metric|return> >= --curr-target\n"
        "  --curr-target <float>   Target metric threshold to advance curriculum (default: 0.85)\n"
        "  --curr-step <float>     Difficulty increment per curriculum advancement (default: 0.05)\n"
        "  --difficulty <float>    Initial / evaluation difficulty scalar in [0, 1] (default: 0.0)\n"
        "  --self-play             Enable PFSP frozen opponent league + live Elo for 2-agent envs\n"
        "  --sp-pool <N>           Max opponent snapshots in self-play pool (default: 12)\n"
        "  --sp-every <I>          Iterations between self-play snapshots (default: 15)\n"
        "  --num-policies <K>      Co-evolve K independent policies (K=2..4, matching agents_per_env)\n"
        "  --eval-opp <ckpt>       Head-to-head opponent checkpoint in --eval mode\n"
        "  --record-demos <bin>    Record rollouts during --eval to binary MPDM file for --bc\n"
        "  --record-eval <path>    Export interactive HTML5 Replay Inspector (.html) or JSON (.json)\n\n"
        "Training & Inference Options:\n"
        "  --arch <type>           mingru | mlp (default: mingru; use mlp for max Markov SPS via fused SGM)\n"
        "  --num-envs <N>          Parallel agents/environments (default: 4096)\n"
        "  --bptt <T>              Rollout / BPTT sequence horizon (default: 16)\n"
        "  --hidden <H>            PufferNet hidden size (default: 128)\n"
        "  --layers <L>            Number of MinGRU+Highway or MLP blocks (default: 2)\n"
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
        "  --save <path>           Save binary weights (+ obs_rms/symlog/conv) checkpoint\n"
        "  --load <path>           Load binary weights checkpoint at startup\n"
        "  --export-infer <path>   Export standalone runtime weights (.json for JS / .mpw for C11)\n"
        "  --episodes <N>          Episodes to run in --eval mode (default: 500)\n"
        "  --deterministic         Greedy argmax / Gaussian mean in --eval mode (default)\n"
        "  --stochastic            Sample stochastically in --eval mode\n"
        "  --web <port>            Launch zero-dependency HTTP/SSE Canvas dashboard\n"
        "  --no-tui                Force plain scrolling logs instead of ANSI TUI\n"
        "  --help                  Show this message\n"
    );
}

static int convert_checkpoint_to_infer(const mp::MetalCtx& ctx, const std::string& ckpt_path, const std::string& out_path) {
    mp::CheckpointHeader hdr{};
    if (!mp::PufferNet::peek_checkpoint(ckpt_path, hdr)) {
        std::fprintf(stderr, "[metalpuffer] ERROR: '%s' is not a valid checkpoint\n", ckpt_path.c_str());
        return 1;
    }
    mp::ActionSpec as{};
    if (hdr.action_type == ACT_DISCRETE) {
        as = mp::ActionSpec::discrete(hdr.branch_sizes[0]);
    } else if (hdr.action_type == ACT_MULTIDISCRETE) {
        as = mp::ActionSpec::multi_discrete(hdr.branch_sizes, hdr.action_branches);
    } else {
        as = mp::ActionSpec::continuous(hdr.action_branches, hdr.action_type == ACT_CONTINUOUS_TANH);
    }
    mp::ConvSpec cs = mp::ConvSpec::make(hdr.obs_dim, hdr.conv_c_in, hdr.conv_h_in, hdr.conv_w_in,
                                         hdr.conv_c1 > 0u ? hdr.conv_c1 : 16u,
                                         hdr.conv_c2 > 0u ? hdr.conv_c2 : 32u);
    mp::PufferNet net;
    net.init(ctx, hdr.obs_dim, hdr.hidden_size, hdr.num_layers, as, 0u, 0u, 0u, 0ULL, false, false, cs, hdr.use_symlog != 0u, hdr.critic_obs_dim, hdr.arch_type, false);
    if (!net.load_checkpoint(ckpt_path)) return 1;
    if (!net.export_infer(out_path)) return 1;
    std::printf("[metalpuffer] Converted '%s' -> '%s' (arch=%s, obs=%u%s, enc=%s, H=%u, L=%u, action=%s, obs_rms=%s, symlog=%s)\n",
                ckpt_path.c_str(), out_path.c_str(),
                (hdr.arch_type == ARCH_MLP) ? "mlp" : "mingru",
                hdr.obs_dim,
                hdr.critic_obs_dim > 0u ? "+ctde(actor-only export)" : "",
                cs.describe().c_str(), hdr.hidden_size, hdr.num_layers,
                as.describe().c_str(), net.has_obs_rms ? "on" : "off", net.use_symlog ? "on" : "off");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    mp::EngineConfig cfg{};
    bool test_grad = false;
    bool test_env = false;
    bool run_prof = false;
    bool compile_only = false;
    bool convert_only = false;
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
        } else if (a == "--eval") {
            cfg.eval_mode = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.load_path = argv[++i];
            }
        } else if (a == "--eval-opp") {
            cfg.eval_opp_path = need_val("--eval-opp");
        } else if (a == "--convert") {
            convert_only = true;
            cfg.load_path = need_val("--convert <ckpt>");
            cfg.export_infer_path = need_val("--convert <out>");
        } else if (a == "--env") {
            std::string ename = need_val("--env");
            if (!mp::parse_env_name(ename, cfg.env)) {
                std::fprintf(stderr, "Unknown env '%s' (expected: squared, snake, breakout)\n", ename.c_str());
                return 1;
            }
        } else if (a == "--env-lib") {
            cfg.env_lib_path = need_val("--env-lib");
        } else if (a == "--env-metal") {
            cfg.env_metal_path = need_val("--env-metal");
        } else if (a == "--obs-shape") {
            std::string shp = need_val("--obs-shape");
            if (!parse_obs_shape(shp, cfg.obs_c, cfg.obs_h, cfg.obs_w)) {
                std::fprintf(stderr, "Invalid --obs-shape '%s' (expected C,H,W e.g. 3,12,12)\n", shp.c_str());
                return 1;
            }
        } else if (a == "--backend") {
            std::string bname = need_val("--backend");
            cfg.backend_explicit = true;
            if (bname == "gpu") cfg.backend = mp::BackendType::GPU;
            else if (bname == "cpu") cfg.backend = mp::BackendType::CPU;
            else {
                std::fprintf(stderr, "Unknown backend '%s' (expected: gpu, cpu)\n", bname.c_str());
                return 1;
            }
        } else if (a == "--arch") {
            std::string aname = need_val("--arch");
            if (aname == "mingru") cfg.arch_type = ARCH_MINGRU;
            else if (aname == "mlp") cfg.arch_type = ARCH_MLP;
            else {
                std::fprintf(stderr, "Unknown arch '%s' (expected: mingru, mlp)\n", aname.c_str());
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
        } else if (a == "--obs-rms") {
            cfg.use_obs_rms = true;
        } else if (a == "--symlog") {
            cfg.use_symlog = true;
        } else if (a == "--squash-actions") {
            cfg.squash_actions = true;
        } else if (a == "--bc") {
            cfg.bc_demo_path = need_val("--bc");
        } else if (a == "--bc-epochs") {
            cfg.bc_epochs = static_cast<uint32_t>(std::strtoul(need_val("--bc-epochs"), nullptr, 10));
        } else if (a == "--kl-ref") {
            cfg.kl_ref_path = need_val("--kl-ref");
        } else if (a == "--kl-coef") {
            cfg.kl_coef = std::strtof(need_val("--kl-coef"), nullptr);
        } else if (a == "--curriculum") {
            cfg.curriculum_metric = need_val("--curriculum");
        } else if (a == "--curr-target") {
            cfg.curr_target = std::strtof(need_val("--curr-target"), nullptr);
        } else if (a == "--curr-step") {
            cfg.curr_step = std::strtof(need_val("--curr-step"), nullptr);
        } else if (a == "--difficulty") {
            cfg.difficulty = std::strtof(need_val("--difficulty"), nullptr);
        } else if (a == "--num-policies") {
            cfg.num_policies = static_cast<uint32_t>(std::strtoul(need_val("--num-policies"), nullptr, 10));
        } else if (a == "--record-demos") {
            cfg.record_demos_path = need_val("--record-demos");
        } else if (a == "--record-eval") {
            cfg.record_eval_path = need_val("--record-eval");
        } else if (a == "--self-play") {
            cfg.self_play = true;
        } else if (a == "--sp-pool") {
            cfg.sp_pool_size = static_cast<uint32_t>(std::strtoul(need_val("--sp-pool"), nullptr, 10));
        } else if (a == "--sp-every") {
            cfg.sp_snapshot_every = static_cast<uint32_t>(std::strtoul(need_val("--sp-every"), nullptr, 10));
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
        } else if (a == "--export-infer") {
            cfg.export_infer_path = need_val("--export-infer");
        } else if (a == "--episodes") {
            cfg.eval_episodes = static_cast<uint32_t>(std::strtoul(need_val("--episodes"), nullptr, 10));
        } else if (a == "--deterministic") {
            cfg.eval_deterministic = true;
        } else if (a == "--stochastic") {
            cfg.eval_deterministic = false;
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

    if (convert_only || (cfg.total_steps == 0ULL && !cfg.load_path.empty() && !cfg.export_infer_path.empty())) {
        return convert_checkpoint_to_infer(ctx, cfg.load_path, cfg.export_infer_path);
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
    if (!cfg.bc_demo_path.empty()) {
        return mp::run_bc_training(ctx, cfg) ? 0 : 1;
    }
    if (cfg.eval_mode) {
        mp::EvalResult er = mp::run_ppo_eval(ctx, cfg);
        return er.success ? 0 : 1;
    }

    mp::TrainResult res = mp::run_ppo_training(ctx, cfg);
    const auto& m = res.final_metrics;
    std::printf("\n[metalpuffer] Finished %s (%s): steps=%llu | time=%.2fs | Total SPS=%.0f | "
                "final_ep_return=%.3f (peak=%.3f) | ep_len=%.1f | approx_kl=%.5f | NaNs=%s",
                m.env_name.c_str(), m.backend_name.c_str(),
                static_cast<unsigned long long>(m.total_steps),
                m.elapsed_sec, m.total_sps,
                m.ep_return, res.peak_ep_return, m.ep_length, m.approx_kl,
                m.had_nan ? "YES" : "NO");
    if (m.self_play_active) {
        std::printf(" | Elo=%.0f (pool=%u)", m.elo, m.sp_pool_count);
    }
    if (m.curriculum_active) {
        std::printf(" | diff=%.2f", m.difficulty);
    }
    if (m.num_policies > 1u) {
        std::printf(" | pols=%u", m.num_policies);
    }
    for (uint32_t c = 0; c < m.num_custom_metrics; ++c) {
        std::printf(" | %s=%.3f", m.custom_metric_names[c].c_str(), m.custom_metric_vals[c]);
    }
    std::printf("\n");
    return res.success ? 0 : 1;
}
