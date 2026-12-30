#include "metal_ctx.hpp"
#include "algo_flags.hpp"
#include "algo_opts.hpp"
#include "td3.hpp"
#include "learners/entry.hpp"
#include "drive/entry.hpp"

#include <sys/sysctl.h>
#include <cerrno>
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

static bool parse_triple_u32(const std::string& s, uint32_t& a, uint32_t& b, uint32_t& c, bool allow_zero) {
    std::istringstream ss(s);
    std::string tok;
    std::vector<uint32_t> vals;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) vals.push_back(static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 10)));
    }
    if (vals.size() != 3) return false;
    if (!allow_zero && (vals[0] == 0 || vals[1] == 0 || vals[2] == 0)) return false;
    a = vals[0]; b = vals[1]; c = vals[2];
    return true;
}

static int scaffold_env_plugin(const std::string& raw_target, bool is_c11) {
    std::string out_path = raw_target;
    const char* ext = is_c11 ? ".c" : ".metal";
    size_t ext_len = std::strlen(ext);
    if (out_path.size() < ext_len || out_path.compare(out_path.size() - ext_len, ext_len, ext) != 0) {
        out_path += ext;
    }
    size_t slash = out_path.find_last_of('/');
    std::string base = (slash == std::string::npos) ? out_path : out_path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos) base = base.substr(0, dot);
    std::string ename;
    for (char ch : base) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_') {
            ename.push_back(ch);
        } else {
            ename.push_back('_');
        }
    }
    if (ename.empty()) ename = "custom_env";

    // Create exclusively so concurrent invocations cannot overwrite each other.
    FILE* f = std::fopen(out_path.c_str(), "wbx");
    if (!f) {
        if (errno == EEXIST) {
            std::fprintf(stderr, "[metalpuffer] ERROR: '%s' already exists. Choose another name for --init-env or move that file first\n",
                         out_path.c_str());
        } else {
            std::fprintf(stderr, "[metalpuffer] ERROR: cannot create '%s': %s\n", out_path.c_str(), std::strerror(errno));
        }
        return 1;
    }

    if (!is_c11) {
        std::fprintf(f,
            "// @mp_env name=%s obs_dim=6 action_type=discrete action_dim=5 state_bytes=48 metrics=reached\n"
            "//\n"
            "// Pure-GPU Metal environment plugin scaffolded by `metalpuffer --init-env`.\n"
            "// Train (10M+ SPS on Apple Silicon):\n"
            "//   ./metalpuffer --env-metal %s --arch mlp --layers 1 --num-envs 4096 --bptt 32 --target-kl 0.015 --total-steps 8000000 --save %s.ckpt\n"
            "// Live Web Dashboard:\n"
            "//   ./metalpuffer --env-metal %s --web 8080\n\n"
            "struct EnvState {\n"
            "    Pcg32    rng;       // 16B\n"
            "    float    x, y;      //  8B\n"
            "    float    tx, ty;    //  8B\n"
            "    uint32_t step;      //  4B\n"
            "    uint32_t hits;      //  4B\n"
            "    float    ep_return; //  4B\n"
            "    float    pad0;      //  4B -> 48B total\n"
            "};\n\n"
            "static inline void env_reset(thread EnvState* s, float difficulty) {\n"
            "    s->x = pcg32_uniform(&s->rng) * 1.6f - 0.8f;\n"
            "    s->y = pcg32_uniform(&s->rng) * 1.6f - 0.8f;\n"
            "    float rad = 0.35f + 0.55f * clamp(difficulty, 0.0f, 1.0f);\n"
            "    float ang = pcg32_uniform(&s->rng) * 6.2831853f;\n"
            "    s->tx = clamp(cos(ang) * rad, -0.9f, 0.9f);\n"
            "    s->ty = clamp(sin(ang) * rad, -0.9f, 0.9f);\n"
            "    s->step = 0u; s->hits = 0u; s->ep_return = 0.0f; s->pad0 = 0.0f;\n"
            "}\n\n"
            "static inline void env_write_obs(thread const EnvState* s, device mp_obs_t* obs, uint32_t tid, constant EnvKernelParams& p) {\n"
            "    mp_write_obs(obs, tid, p, 0u, s->x);\n"
            "    mp_write_obs(obs, tid, p, 1u, s->y);\n"
            "    mp_write_obs(obs, tid, p, 2u, s->tx - s->x);\n"
            "    mp_write_obs(obs, tid, p, 3u, s->ty - s->y);\n"
            "    mp_write_obs(obs, tid, p, 4u, (float)s->step * (1.0f / 64.0f));\n"
            "    mp_write_obs(obs, tid, p, 5u, p.difficulty);\n"
            "    mp_zero_obs_pad(obs, tid, p);\n"
            "}\n\n"
            "kernel void mp_env_init(\n"
            "    device EnvState*          states [[buffer(0)]],\n"
            "    device mp_obs_t*          obs    [[buffer(1)]],\n"
            "    constant EnvKernelParams& p      [[buffer(2)]],\n"
            "    uint tid [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (tid >= p.num_envs) return;\n"
            "    uint64_t seed = ((uint64_t)p.seed_hi << 32) | (uint64_t)p.seed_lo;\n"
            "    EnvState s;\n"
            "    pcg32_seed(&s.rng, seed + (uint64_t)tid * 747796405ULL + 2891336453ULL, (uint64_t)tid + 17ULL);\n"
            "    env_reset(&s, p.difficulty);\n"
            "    env_write_obs(&s, obs, tid, p);\n"
            "    states[tid] = s;\n"
            "}\n\n"
            "kernel void mp_env_step(\n"
            "    device EnvState*          states   [[buffer(0)]],\n"
            "    device const int32_t*     actions  [[buffer(1)]],\n"
            "    device mp_obs_t*          obs_out  [[buffer(2)]],\n"
            "    device float*             rew_out  [[buffer(3)]],\n"
            "    device float*             done_out [[buffer(4)]],\n"
            "    device EpisodeStatsBuf*   stats    [[buffer(5)]],\n"
            "    constant EnvKernelParams& p        [[buffer(6)]],\n"
            "    uint tid [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (tid >= p.num_envs) return;\n"
            "    EnvState s = states[tid];\n"
            "    int32_t a = actions[tid];\n"
            "    float prev_d = sqrt((s.tx - s.x) * (s.tx - s.x) + (s.ty - s.y) * (s.ty - s.y));\n"
            "    float spd = 0.08f;\n"
            "    if (a == 1) s.y = clamp(s.y - spd, -1.0f, 1.0f);\n"
            "    else if (a == 2) s.y = clamp(s.y + spd, -1.0f, 1.0f);\n"
            "    else if (a == 3) s.x = clamp(s.x - spd, -1.0f, 1.0f);\n"
            "    else if (a == 4) s.x = clamp(s.x + spd, -1.0f, 1.0f);\n"
            "    float d = sqrt((s.tx - s.x) * (s.tx - s.x) + (s.ty - s.y) * (s.ty - s.y));\n"
            "    float rew = (prev_d - d) - 0.01f;\n"
            "    s.step += 1u;\n"
            "    uint8_t reached = (d < 0.14f) ? 1u : 0u;\n"
            "    if (reached) { rew += 1.0f; s.hits = 1u; }\n"
            "    s.ep_return += rew;\n"
            "    uint8_t done = (reached || s.step >= 64u) ? 1u : 0u;\n"
            "    rew_out[tid]  = rew;\n"
            "    done_out[tid] = done ? 1.0f : 0.0f;\n"
            "    if (done) {\n"
            "        gpu_record_episode_m(stats, s.ep_return, (float)s.step, (float)s.hits, 0.0f, 0.0f, 0.0f);\n"
            "        env_reset(&s, p.difficulty);\n"
            "    }\n"
            "    env_write_obs(&s, obs_out, tid, p);\n"
            "    states[tid] = s;\n"
            "}\n\n"
            "kernel void mp_env_render(\n"
            "    device const EnvState*    states [[buffer(0)]],\n"
            "    device uchar4*            rgba   [[buffer(1)]],\n"
            "    constant EnvKernelParams& p      [[buffer(2)]],\n"
            "    uint2 gid [[thread_position_in_grid]]\n"
            ") {\n"
            "    if (gid.x >= p.render_w || gid.y >= p.render_h) return;\n"
            "    EnvState s = states[0];\n"
            "    float wx = ((float)gid.x + 0.5f) / (float)p.render_w * 2.0f - 1.0f;\n"
            "    float wy = ((float)gid.y + 0.5f) / (float)p.render_h * 2.0f - 1.0f;\n"
            "    uchar4 col = uchar4(12, 18, 30, 255);\n"
            "    if (sqrt((wx - s.tx) * (wx - s.tx) + (wy - s.ty) * (wy - s.ty)) < 0.14f) col = uchar4(74, 222, 128, 255);\n"
            "    if (sqrt((wx - s.x) * (wx - s.x) + (wy - s.y) * (wy - s.y)) < 0.08f)   col = uchar4(56, 189, 248, 255);\n"
            "    rgba[gid.y * p.render_w + gid.x] = col;\n"
            "}\n",
            ename.c_str(), out_path.c_str(), ename.c_str(), out_path.c_str());
    } else {
        std::string dylib_path = out_path.substr(0, out_path.size() - 2) + ".dylib";
        std::fprintf(f,
            "// Zero-copy C11 UMA environment plugin (ABI v3) scaffolded by `metalpuffer --init-env --c11`.\n"
            "// Build:\n"
            "//   clang -O3 -std=c11 -Wall -Wextra -shared -fPIC -I. %s -o %s -lm\n"
            "// Train:\n"
            "//   ./metalpuffer --env-lib %s --num-envs 1024 --bptt 32 --total-steps 4000000\n\n"
            "#include \"envs/plugin_abi.h\"\n"
            "#include <math.h>\n\n"
            "#define MY_OBS_DIM 6u\n"
            "#define MY_ACTIONS 5u\n\n"
            "typedef struct {\n"
            "    Pcg32    rng;\n"
            "    float    x, y, tx, ty;\n"
            "    uint32_t step;\n"
            "    uint32_t hits;\n"
            "    float    ep_return;\n"
            "} MyEnvState;\n\n"
            "static inline float clampf(float x, float lo, float hi) { return (x < lo) ? lo : ((x > hi) ? hi : x); }\n\n"
            "static void reset_one(MyEnvState* s, float difficulty) {\n"
            "    s->x = pcg32_uniform(&s->rng) * 1.6f - 0.8f;\n"
            "    s->y = pcg32_uniform(&s->rng) * 1.6f - 0.8f;\n"
            "    float rad = 0.35f + 0.55f * clampf(difficulty, 0.0f, 1.0f);\n"
            "    float ang = pcg32_uniform(&s->rng) * 6.2831853f;\n"
            "    s->tx = clampf(cosf(ang) * rad, -0.9f, 0.9f);\n"
            "    s->ty = clampf(sinf(ang) * rad, -0.9f, 0.9f);\n"
            "    s->step = 0u; s->hits = 0u; s->ep_return = 0.0f;\n"
            "}\n\n"
            "static void write_obs_one(const MyEnvState* s, float* obs, float difficulty) {\n"
            "    obs[0] = s->x; obs[1] = s->y;\n"
            "    obs[2] = s->tx - s->x; obs[3] = s->ty - s->y;\n"
            "    obs[4] = (float)s->step * (1.0f / 64.0f); obs[5] = difficulty;\n"
            "}\n\n"
            "MPPluginSpec mp_plugin_spec(void) {\n"
            "    MPPluginSpec sp = {0};\n"
            "    sp.abi_version           = MP_PLUGIN_ABI_VERSION;\n"
            "    sp.name                  = \"%s\";\n"
            "    sp.obs_dim               = MY_OBS_DIM;\n"
            "    sp.action_type           = ACT_DISCRETE;\n"
            "    sp.action_branches       = 1u;\n"
            "    sp.branch_sizes[0]       = MY_ACTIONS;\n"
            "    sp.agents_per_env        = 1u;\n"
            "    sp.state_bytes_per_agent = sizeof(MyEnvState);\n"
            "    sp.num_custom_metrics    = 1u;\n"
            "    sp.metric_names[0]       = \"reached\";\n"
            "    return sp;\n"
            "}\n\n"
            "void mp_plugin_init(void* states_v, float* obs0, float* critic_obs0, uint8_t* mask0,\n"
            "                    uint32_t num_agents, uint64_t seed, float difficulty) {\n"
            "    (void)critic_obs0; (void)mask0;\n"
            "    MyEnvState* st = (MyEnvState*)states_v;\n"
            "    for (uint32_t i = 0; i < num_agents; ++i) {\n"
            "        pcg32_seed(&st[i].rng, seed + (uint64_t)i * 747796405ULL + 2891336453ULL, (uint64_t)i + 17ULL);\n"
            "        reset_one(&st[i], difficulty);\n"
            "        write_obs_one(&st[i], obs0 + (size_t)i * MY_OBS_DIM, difficulty);\n"
            "    }\n"
            "}\n\n"
            "void mp_plugin_step(const PufferEnv* env, uint32_t start_agent, uint32_t count) {\n"
            "    MyEnvState* st = (MyEnvState*)env->state;\n"
            "    for (uint32_t i = start_agent; i < start_agent + count; ++i) {\n"
            "        MyEnvState* s = &st[i];\n"
            "        int32_t a = env->actions[i];\n"
            "        float prev_d = sqrtf((s->tx - s->x) * (s->tx - s->x) + (s->ty - s->y) * (s->ty - s->y));\n"
            "        float spd = 0.08f;\n"
            "        if (a == 1) s->y = clampf(s->y - spd, -1.0f, 1.0f);\n"
            "        else if (a == 2) s->y = clampf(s->y + spd, -1.0f, 1.0f);\n"
            "        else if (a == 3) s->x = clampf(s->x - spd, -1.0f, 1.0f);\n"
            "        else if (a == 4) s->x = clampf(s->x + spd, -1.0f, 1.0f);\n"
            "        float d = sqrtf((s->tx - s->x) * (s->tx - s->x) + (s->ty - s->y) * (s->ty - s->y));\n"
            "        float rew = (prev_d - d) - 0.01f;\n"
            "        s->step += 1u;\n"
            "        uint8_t reached = (d < 0.14f) ? 1u : 0u;\n"
            "        if (reached) { rew += 1.0f; s->hits = 1u; }\n"
            "        s->ep_return += rew;\n"
            "        uint8_t done = (reached || s->step >= 64u) ? 1u : 0u;\n"
            "        env->rewards[i]     = rew;\n"
            "        env->terminals[i]   = reached;\n"
            "        env->truncations[i] = (!reached && done) ? 1u : 0u;\n"
            "        env->dones_f32[i]   = done ? 1.0f : 0.0f;\n"
            "        if (done) {\n"
            "            puffer_record_episode_m(env->stats, s->ep_return, (float)s->step, (float)s->hits, 0.0f, 0.0f, 0.0f);\n"
            "            reset_one(s, env->difficulty);\n"
            "        }\n"
            "        write_obs_one(s, env->observations + (size_t)i * MY_OBS_DIM, env->difficulty);\n"
            "    }\n"
            "}\n",
            out_path.c_str(), dylib_path.c_str(), dylib_path.c_str(), ename.c_str());
    }
    const bool write_failed = std::ferror(f) != 0;
    if (std::fclose(f) != 0 || write_failed) {
        std::fprintf(stderr, "[metalpuffer] ERROR: could not finish writing '%s'. Check the partial file.\n",
                     out_path.c_str());
        return 1;
    }
    std::printf("[metalpuffer] Scaffolded %s environment plugin: %s\n", is_c11 ? "C11 (ABI v3)" : "pure-GPU Metal", out_path.c_str());
    if (!is_c11) {
        std::printf("  Train immediately:\n    ./metalpuffer --env-metal %s --arch mlp --layers 1 --num-envs 4096 --bptt 32 --target-kl 0.015 --total-steps 4000000\n",
                    out_path.c_str());
    } else {
        std::string dylib_path = out_path.substr(0, out_path.size() - 2) + ".dylib";
        std::printf("  Compile & train:\n    clang -O3 -std=c11 -Wall -Wextra -shared -fPIC -I. %s -o %s -lm\n"
                    "    ./metalpuffer --env-lib %s --num-envs 1024 --bptt 32 --total-steps 4000000\n",
                    out_path.c_str(), dylib_path.c_str(), dylib_path.c_str());
    }
    return 0;
}

static void print_usage() {
    std::printf(
        "metalpuffer — Native Apple Silicon Metal RL Engine (C11 + Obj-C++ + MSL)\n\n"
        "Usage: ./metalpuffer [options]\n\n"
        "Modes:\n"
        "  --test-grad             Run fp64 gradcheck (all spaces, Conv2D, Entity+SelfAttn, FlashPPO, RND, FastTD3, CTDE, KL, BC)\n"
        "  --test-env              Run CPU/GPU env & physics2d.h parity + raw SPS microbench\n"
        "  --test-bricks           Check Breakout's brick test against the full 32-brick loop on the GPU\n"
        "  --compile-shaders       Validate Metal shader & compute pipeline compilation\n"
        "  drive train | plan      Learn and check driving maneuvers. Run metalpuffer drive for options\n"
        "  --init-env <name>       Create a new .metal or C11 .c (--c11) env plugin without replacing files\n"
        "  --sweep <trials>        Run Protein-lite Pareto hyperparameter sweeper\n"
        "  --bc <demos.bin>        Behavior Cloning pretraining from recorded MPDM demos\n"
        "  --eval [ckpt]           Evaluate a trained checkpoint (use with --load or inline path)\n"
        "  --convert <in> <out>    Convert checkpoint to standalone inference file (.json or .mpw)\n\n"
        "Environment & Plugin Options:\n"
        "  --env <name>            squared | snake | breakout (default: squared)\n"
        "  --env-lib <path.dylib>  Load drop-in C11 zero-copy UMA plugin (ABI v3; includes examples/shm_bridge.dylib)\n"
        "  --env-metal <path.mtl>  Runtime-compile drop-in pure-GPU Metal plugin (supports #include \"physics2d.h\")\n"
        "  --backend <mode>        gpu | cpu (default: gpu; auto-set by --env-lib / --env-metal)\n\n"
        "Model, Hard-Task RL, Curiosity, Off-Policy TD3 & Multi-Agent Options:\n"
        "  --algo <name>           ppo (default; auto-enables SRAM FlashPPO when H=64 L=1) | td3 (GPU FastTD3)\n"
        "  --obs-shape <C,H,W>     Enable 2-layer MPS-GEMM/SRAM-tiled Conv2D encoder on leading C*H*W obs\n"
        "  --entity-obs <E,K,D>    Enable permutation-invariant Entity Multi-Head Attention (ego,max_ent,ent_dim; 0,0,0 disables)\n"
        "  --entity-self-attn      Add masked Entity-to-Entity Multi-Head Self-Attention Transformer block before cross-attn\n"
        "  --entity-embed <Dm>     Entity attention embedding dim (default: 64)\n"
        "  --entity-heads <nH>     Entity attention head count (default: 4)\n"
        "  --rnd-coef <float>      Native GPU Random Network Distillation (RND) intrinsic curiosity bonus weight (default: 0.0)\n"
        "  --rnd-lr <float>        RND predictor learning rate (default: 1e-3)\n"
        "  --replay-size <N>       FastTD3 static GPU-Private circular replay buffer capacity (default: 262144)\n"
        "  --batch-size <N>        FastTD3 minibatch size (default: 1024)\n"
        "  --tau <float>           FastTD3 Polyak EMA target update rate (default: 0.02)\n"
        "  --explore-noise <f>     FastTD3 Gaussian rollout exploration noise std (default: 0.15)\n"
        "  --policy-noise <f>      FastTD3 target policy smoothing noise std (default: 0.2)\n"
        "  --td3-updates <U>       FastTD3 gradient updates per rollout step (default: 2)\n"
        "  --td3-warmup <N>        FastTD3 uniform random warmup transitions before updates (default: 8192)\n"
        "  --obs-rms               Enable online GPU Welford observation normalization\n"
        "  --symlog                Enable scale-invariant DreamerV3-style symlog value critic\n"
        "  --squash-actions        Use bounded tanh-squashed Gaussian with exact Jacobian for continuous envs\n"
        "  --bc-epochs <E>         Number of epochs for --bc Behavior Cloning (default: 20)\n"
        "  --kl-ref <ckpt>         Frozen reference policy checkpoint for KL-anchored PPO\n"
        "  --kl-coef <float>       Reverse-KL anchor penalty coefficient (default: 0.0)\n"
        "  --target-kl <float>     Adaptive-KL learning rate controller (e.g. 0.015; overrides linear anneal)\n"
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
        "  --loop-depth <R>        SRAM-pinned looped-depth residual passes per MLP block, 1..4 (default: 1)\n"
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
        "  --clamp-rewards         Advantages read each reward clamped to [-1, 1]; logged returns stay raw\n"
        "  --vf-clip-coef <float>  Value loss clip range (default: the same as --clip-coef)\n"
        "  --init <mode>           orthogonal (default) | uniform (PufferLib: U(+-gain/sqrt(fan_in)), no bias)\n"
        "  --gae-recompute         Each minibatch's advantages from its own training forward (last step: 0)\n"
        "  --fused-rollout         The rollout's policy body as one dispatch (MinGRU, hidden 32); same results\n"
        "  --fused-train-fwd       The training forward up to the heads as one dispatch (likewise); same results\n"
        "  --fused-gather          The fused training forward gathers each minibatch's observations itself\n"
        "                          (needs --fused-train-fwd); same results\n"
        "  --fused-train-bwd       Each layer's training backward as one dispatch (likewise); gradients differ in\n"
        "                          their last bits, see bench/v2/ABLATION_V2.md\n"
        "  --no-adv-norm           The loss takes raw advantages, not normalised per minibatch\n"
        "  --opt <name>            adamw (default) | muon (weight matrices on Muon, the rest on AdamW at --lr)\n"
        "  --muon-scope <scope>    all (default: every weight matrix, as PufferLib) | trunk (heads stay on AdamW)\n"
        "  --muon-input-gains <groups>  Plain encoder only, e.g. 4x2,3x0.5 for 7 inputs (default all 1)\n"
        "  --muon-lr <float>       Muon learning rate (default: 0.015)\n"
        "  --muon-momentum <float> Muon Nesterov momentum (default: 0.95)\n"
        "  --lr-schedule <name>    linear (default: to a 2%% floor) | cosine (to --min-lr-ratio, as PufferLib)\n"
        "  --min-lr-ratio <float>  Cosine schedule's floor as a share of the rate (default: 0)\n"
        "  --wd <float>            AdamW weight decay (default: 0.0)\n"
        "  --fp16 / --fp32         Mixed-precision FP16 (default) or pure FP32 mode\n"
        "  --no-anneal             Disable linear LR annealing\n"
        "  --async                 Enable 1-epoch CleanBa double-buffered overlap\n"
        "  --seed <u64>            Random seed (default: 42)\n"
        "  --save <path>           Save binary weights (+ obs_rms/symlog/conv/entity) checkpoint\n"
        "  --save-best <path>      Auto-save best-performing checkpoint during training\n"
        "  --save-every <N>        Also save <save path>.<steps> every N iterations, and refresh --export-infer\n"
        "  --log <path.jsonl>      Write zero-alloc structured JSONL metrics per iteration\n"
        "  --load <path>           Load binary weights checkpoint at startup\n"
        "  --export-infer <path>   Export standalone runtime weights (.json for JS / .mpw for C11)\n"
        "  --episodes <N>          Episodes to run in --eval mode (default: 500)\n"
        "  --deterministic         Greedy argmax / Gaussian mean in --eval mode (default)\n"
        "  --stochastic            Sample stochastically in --eval mode\n"
        "  --web <port>            Launch zero-dependency HTTP/SSE Canvas dashboard\n"
        "  --render                Open zero-copy 120 Hz Metal GPU grid viewport (up to 4,096 live envs)\n"
        "  --no-tui                Force plain scrolling logs instead of ANSI TUI\n\n"
        "FlashPPO environment variables (eligible single-machine GPU runs)\n"
        "  MP_CPU_SHARE=auto       Balance CPU and GPU work, or set 0 for GPU only\n"
        "  MP_CPU_LAG=0|1          Defer part of the first minibatch by one iteration\n"
        "                          Default 0 for self-play, 1 otherwise\n"
        "  MP_CPU_THREADS=N        Set total CPU training threads (minimum 1)\n"
        "  MP_CPU_SHARE_DEBUG=1    Print work split and wait times\n"
        "  MP_PROFILE_KERNELS=1    Report GPU timings by kernel\n\n"
        "Multi-Mac Distributed Metal Cluster (Zero-Dependency POSIX TCP / Thunderbolt Bridge):\n"
        "  --dist-master <h:port>  Master node address (e.g. 169.254.1.1:29500 or 127.0.0.1:29500)\n"
        "  --dist-rank <r>         Rank of this Mac (0 = master coordinator + worker, 1..W-1 = workers)\n"
        "  --dist-world <W>        Total Macs/ranks in cluster (W >= 2)\n"
        "  --dist-mode <m>         sync (Local-SGD / DiLoCo-PPO) | pbt (async heterogeneous PBT)\n"
        "  --sync-every <K>        Iterations between AllReduce / PBT updates (default: 4)\n"
        "  --dist-momentum <beta>  DiLoCo outer momentum in sync mode (0.0 = exact FedAvg; e.g. 0.5)\n"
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
    mp::EntitySpec es = mp::EntitySpec::make(hdr.obs_dim, hdr.entity_ego, hdr.entity_max, hdr.entity_dim,
                                             hdr.entity_embed > 0u ? hdr.entity_embed : 64u,
                                             hdr.entity_heads > 0u ? hdr.entity_heads : 4u,
                                             hdr.entity_self_attn != 0u);
    mp::PufferNet net;
    net.init(ctx, hdr.obs_dim, hdr.hidden_size, hdr.num_layers, as, 0u, 0u, 0u, 0ULL, false, false, cs, hdr.use_symlog != 0u, hdr.critic_obs_dim, hdr.arch_type, false, es, hdr.loop_depth > 0u ? hdr.loop_depth : 1u);
    if (!net.load_checkpoint(ckpt_path)) return 1;
    if (!net.export_infer(out_path)) return 1;
    std::printf("[metalpuffer] Converted '%s' -> '%s' (arch=%s, obs=%u%s, enc=%s, H=%u, L=%u, action=%s, obs_rms=%s, symlog=%s)\n",
                ckpt_path.c_str(), out_path.c_str(),
                (hdr.arch_type == ARCH_MLP) ? "mlp" : "mingru",
                hdr.obs_dim,
                hdr.critic_obs_dim > 0u ? "+ctde(actor-only export)" : "",
                (es.enabled() ? es.describe() : cs.describe()).c_str(), hdr.hidden_size, hdr.num_layers,
                as.describe().c_str(), net.has_obs_rms ? "on" : "off", net.use_symlog ? "on" : "off");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (learners::requested(argc,argv)) return learners::run(argc,argv);
    if (drive::requested(argc, argv)) return drive::run(argc, argv);
    mp::EngineConfig cfg{};
    bool test_grad = false;
    bool test_env = false;
    bool test_algo = false;
    bool test_bricks = false;
    bool run_prof = false;
    bool compile_only = false;
    bool convert_only = false;
    std::string init_env_name;
    bool init_env_c11 = false;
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
        } else if (a == "--test-algo") {
            test_algo = true;
        } else if (a == "--test-bricks") {
            test_bricks = true;
        } else if (a == "--profile") {
            run_prof = true;
        } else if (a == "--compile-shaders") {
            compile_only = true;
        } else if (a == "--init-env") {
            init_env_name = need_val("--init-env");
        } else if (a == "--c11") {
            init_env_c11 = true;
        } else if (a == "--metal") {
            init_env_c11 = false;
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
            if (!parse_triple_u32(shp, cfg.obs_c, cfg.obs_h, cfg.obs_w, false)) {
                std::fprintf(stderr, "Invalid --obs-shape '%s' (expected C,H,W e.g. 3,12,12)\n", shp.c_str());
                return 1;
            }
        } else if (a == "--entity-obs") {
            std::string eshp = need_val("--entity-obs");
            if (!parse_triple_u32(eshp, cfg.entity_ego, cfg.entity_max, cfg.entity_dim, true)) {
                std::fprintf(stderr, "Invalid --entity-obs '%s' (expected EGO,MAX_ENT,ENT_DIM e.g. 8,8,8 or 0,0,0)\n", eshp.c_str());
                return 1;
            }
            cfg.entity_obs_explicit = true;
        } else if (a == "--entity-embed") {
            cfg.entity_embed = static_cast<uint32_t>(std::strtoul(need_val("--entity-embed"), nullptr, 10));
        } else if (a == "--entity-heads") {
            cfg.entity_heads = static_cast<uint32_t>(std::strtoul(need_val("--entity-heads"), nullptr, 10));
        } else if (a == "--entity-self-attn") {
            cfg.entity_self_attn = true;
        } else if (a == "--rnd-coef") {
            cfg.rnd_coef = std::strtof(need_val("--rnd-coef"), nullptr);
        } else if (a == "--rnd-lr") {
            cfg.rnd_lr = std::strtof(need_val("--rnd-lr"), nullptr);
        } else if (a == "--algo") {
            cfg.algo = need_val("--algo");
            if (cfg.algo != "ppo" && cfg.algo != "td3") {
                std::fprintf(stderr, "Unknown --algo '%s' (expected: ppo, td3)\n", cfg.algo.c_str());
                return 1;
            }
        } else if (a == "--replay-size") {
            cfg.replay_size = static_cast<uint32_t>(std::strtoul(need_val("--replay-size"), nullptr, 10));
        } else if (a == "--batch-size") {
            cfg.td3_batch_size = static_cast<uint32_t>(std::strtoul(need_val("--batch-size"), nullptr, 10));
        } else if (a == "--tau") {
            cfg.td3_tau = std::strtof(need_val("--tau"), nullptr);
        } else if (a == "--explore-noise") {
            cfg.td3_explore_noise = std::strtof(need_val("--explore-noise"), nullptr);
        } else if (a == "--policy-noise") {
            cfg.td3_policy_noise = std::strtof(need_val("--policy-noise"), nullptr);
        } else if (a == "--td3-updates") {
            cfg.td3_updates_per_step = static_cast<uint32_t>(std::strtoul(need_val("--td3-updates"), nullptr, 10));
        } else if (a == "--td3-warmup") {
            cfg.td3_warmup_steps = static_cast<uint32_t>(std::strtoul(need_val("--td3-warmup"), nullptr, 10));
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
        } else if (a == "--loop-depth") {
            cfg.loop_depth = static_cast<uint32_t>(std::strtoul(need_val("--loop-depth"), nullptr, 10));
            if (cfg.loop_depth < 1u || cfg.loop_depth > MAX_LOOP_DEPTH) {
                std::fprintf(stderr, "Invalid --loop-depth %u (expected 1..%u)\n", cfg.loop_depth, MAX_LOOP_DEPTH);
                return 1;
            }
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
        } else if (const mp::FlagParse v2 = mp::parse_v2_flag(a, need_val, &cfg); v2 != mp::FlagParse::Unknown) {
            if (v2 == mp::FlagParse::Error) return 1;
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
        } else if (a == "--target-kl") {
            cfg.target_kl = std::strtof(need_val("--target-kl"), nullptr);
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
        } else if (a == "--save-best") {
            cfg.save_best_path = need_val("--save-best");
        } else if (a == "--save-every") {
            const char* v = need_val("--save-every");
            char* end = nullptr;
            const unsigned long n = std::strtoul(v, &end, 10);
            if (end == v || *end != '\0' || n == 0ul || n > 0xFFFFFFFFul) {
                std::fprintf(stderr, "--save-every needs a positive number of iterations, got '%s'\n", v);
                return 1;
            }
            cfg.save_every_iters = static_cast<uint32_t>(n);
        } else if (a == "--log") {
            cfg.log_path = need_val("--log");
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
        } else if (a == "--render") {
            cfg.live_render = true;
        } else if (a == "--no-tui") {
            cfg.no_tui = true;
        } else if (a == "--dist-master") {
            cfg.dist_master = need_val("--dist-master");
        } else if (a == "--dist-rank") {
            cfg.dist_rank = static_cast<uint32_t>(std::strtoul(need_val("--dist-rank"), nullptr, 10));
        } else if (a == "--dist-world") {
            cfg.dist_world = static_cast<uint32_t>(std::strtoul(need_val("--dist-world"), nullptr, 10));
        } else if (a == "--dist-mode") {
            cfg.dist_mode = need_val("--dist-mode");
            if (cfg.dist_mode != "sync" && cfg.dist_mode != "pbt") {
                std::fprintf(stderr, "Unknown --dist-mode '%s' (expected: sync, pbt)\n", cfg.dist_mode.c_str());
                return 1;
            }
        } else if (a == "--sync-every") {
            cfg.dist_sync_every = static_cast<uint32_t>(std::strtoul(need_val("--sync-every"), nullptr, 10));
        } else if (a == "--dist-momentum") {
            cfg.dist_momentum = std::strtof(need_val("--dist-momentum"), nullptr);
        } else {
            std::fprintf(stderr, "Unknown option: %s (try --help)\n", a.c_str());
            return 1;
        }
    }

    if (std::string why; !mp::v2_flags_supported(cfg, &why) || !mp::v2_speed_flags_supported(cfg, &why)) {
        std::fprintf(stderr, "%s\n", why.c_str());
        return 1;
    }
    if (cfg.loop_depth > 1u && cfg.arch_type != ARCH_MLP) {
        std::fprintf(stderr, "--loop-depth > 1 requires --arch mlp\n");
        return 1;
    }
    if (cfg.save_every_iters > 0u && cfg.save_path.empty() && cfg.export_infer_path.empty()) {
        std::fprintf(stderr, "--save-every needs --save <path> (periodic checkpoints are named <path>.<steps>) "
                             "or --export-infer <path> (refreshed in place)\n");
        return 1;
    }

    if (!init_env_name.empty()) {
        return scaffold_env_plugin(init_env_name, init_env_c11);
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
        std::printf("[metalpuffer] Shaders validated: %zu compute pipelines ready on %s (%s%s)\n",
                    ctx.pipelines.size(), ctx.device_name.c_str(),
                    ctx.loaded_from_metallib ? "default.metallib" : "Metal runtime compiler",
                    ctx.pso_cache_hit ? ", archive cached" : "");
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
    if (test_algo) {
        return mp::run_algo_tests(ctx);
    }
    if (test_bricks) {
        return mp::run_brick_tests(ctx);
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

    if (cfg.algo == "td3") {
        mp::TrainResult res = mp::run_td3_training(ctx, cfg);
        return res.success ? 0 : 1;
    }
    mp::TrainResult res = mp::run_ppo_training(ctx, cfg);
    const auto& m = res.final_metrics;
    std::printf("\n[metalpuffer] Finished %s (%s): steps=%llu | time=%.2fs | Total SPS=%.0f | Trained SPS=%.0f | "
                "final_ep_return=%.3f (peak=%.3f) | ep_len=%.1f | approx_kl=%.5f | NaNs=%s",
                m.env_name.c_str(), m.backend_name.c_str(),
                static_cast<unsigned long long>(m.total_steps),
                m.elapsed_sec, m.total_sps, m.trained_sps,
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
    if (m.dist_active) {
        std::printf(" | dist=%s(r%u/%u, cluster_sps=%.0f, sync=%.2fms",
                    m.dist_is_pbt ? "pbt" : "sync", m.dist_rank, m.dist_world, m.cluster_sps, m.dist_sync_ms);
        if (m.dist_is_pbt) std::printf(", exploits=%llu", static_cast<unsigned long long>(m.dist_exploits));
        std::printf(")");
    }
    for (uint32_t c = 0; c < m.num_custom_metrics; ++c) {
        std::printf(" | %s=%.3f", m.custom_metric_names[c].c_str(), m.custom_metric_vals[c]);
    }
    std::printf("\n");
    return res.success ? 0 : 1;
}
