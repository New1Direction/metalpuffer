// Differential test of PufferLib's own CUDA Breakout against the portable reference.
//
// ocean/breakout/breakout.cu is compiled by nvcc the way PufferLib's build.sh compiles the trainer's env (-O2
// --threads 0 -arch=native -std=c++17, no fast math) and driven through the host API the trainer uses:
// puf_vec_create on buffers allocated and zeroed as pufferl.cu does, then puf_reset and puf_step. Only raylib is
// replaced (shim/raylib.h aborts if anything renders). The modes, comparisons and the JSON report come from
// parity/parity_core.hpp, the same code that judges the Metal port.
//
// Build with cuda/build_parity.sh; run from the repository root with the same options as the Metal harness:
//   build/breakout_parity_cuda_fma --mode lockstep --envs 4096 --steps 2048 --policy mixed
// --trig-sub reruns each reference step with this GPU's sinf/cosf values. --ref-ftz does not apply: CUDA keeps
// subnormals unless built with -ftz=true, and PufferLib does not set it.
#include <cuda_runtime.h>

#include <cstddef>

#include "ocean/breakout/breakout.cu"
#include "parity_core.hpp"

namespace {

using namespace parity;

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "breakout_parity_cuda: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

// BrefState holds Env's simulation fields in Env's order, from paddle_x to the end of brick_mask.
constexpr size_t kSimOffset = offsetof(Env, paddle_x);
static_assert(offsetof(Env, brick_mask) + sizeof(Env::brick_mask) - kSimOffset == sizeof(BrefState),
              "Env's simulation fields no longer match BrefState");
static_assert(offsetof(Env, score) - kSimOffset == offsetof(BrefState, score), "Env field order changed");
static_assert(offsetof(Env, rng) - kSimOffset == offsetof(BrefState, rng), "Env field order changed");
static_assert(sizeof(obs_t) == sizeof(uint16_t), "obs_t is expected to be bf16");

__global__ void parity_trig_kernel(const float* x, float* s, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        s[i] = sinf(x[i]);
        c[i] = cosf(x[i]);
    }
}

struct CudaEnv {
    int n = 0;
    Env* d_envs = nullptr;
    obs_t* d_obs = nullptr;
    float* d_actions = nullptr;
    float* d_rewards = nullptr;
    float* d_terminals = nullptr;
    std::vector<Env> host;        // mirror of the device Env array, refreshed after every launch
    std::vector<BrefState> view;  // its simulation fields: what the core reads, and writes before commit_states
    std::vector<uint16_t> obs;    // bf16 bits
    std::vector<float> rew, term;
    std::vector<Log> log_seen;    // per-env Log at the last drain
    std::string name;

    const char* kind() const { return "cuda"; }
    std::string device_name() const { return name; }
    bool obs_fp16() const { return false; }
    const char* obs_name() const { return "bf16"; }

    void init(const Opts& o) {
        n = o.envs;
        int dev = 0;
        cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
        cudaDeviceProp prop;
        cuda_check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
        name = prop.name;
        // The trainer's configuration path: default.ini, then breakout.ini, and the [env] section of the result.
        Ini ini{};
        const std::string def = o.ini_dir + "/default.ini", brk = o.ini_dir + "/breakout.ini";
        puf_ini_load_file(&ini, def.c_str());
        puf_ini_load_file(&ini, brk.c_str());
        Dict* env_kwargs = puf_ini_section(&ini, "env", 0);
        if (!env_kwargs) die("no [env] section in the configs");
        // Buffers as pufferl.cu allocates them, zeroed once (obs slots 8 and 9 rely on it; see compatibility.md).
        const size_t un = (size_t)n;
        cuda_check(cudaMalloc((void**)&d_obs, un * OBS_SIZE * sizeof(obs_t)), "cudaMalloc obs");
        cuda_check(cudaMalloc((void**)&d_actions, un * NUM_ATNS * sizeof(float)), "cudaMalloc actions");
        cuda_check(cudaMalloc((void**)&d_rewards, un * sizeof(float)), "cudaMalloc rewards");
        cuda_check(cudaMalloc((void**)&d_terminals, un * sizeof(float)), "cudaMalloc terminals");
        cuda_check(cudaMemset(d_obs, 0, un * OBS_SIZE * sizeof(obs_t)), "cudaMemset obs");
        cuda_check(cudaMemset(d_actions, 0, un * NUM_ATNS * sizeof(float)), "cudaMemset actions");
        cuda_check(cudaMemset(d_rewards, 0, un * sizeof(float)), "cudaMemset rewards");
        cuda_check(cudaMemset(d_terminals, 0, un * sizeof(float)), "cudaMemset terminals");
        d_envs = puf_vec_create(n, env_kwargs, d_obs, d_actions, d_rewards, d_terminals);
        sync("puf_vec_create");
        puf_ini_free(&ini);
        host.resize(un);
        view.resize(un);
        obs.resize(un * OBS_SIZE);
        rew.resize(un);
        term.resize(un);
        log_seen.resize(un);
        pull();
    }

    void init_trig() {}

    void reset() {
        puf_reset(d_envs);
        sync("puf_reset");
        pull();
        for (int e = 0; e < n; e++) log_seen[e] = host[e].log;
    }

    void step(const std::vector<int32_t>& a) {
        commit_states();  // harmless when nothing changed; never steps from a stale device copy
        std::vector<float> af(a.begin(), a.end());  // the trainer hands envs float actions
        cuda_check(cudaMemcpy(d_actions, af.data(), sizeof(float) * (size_t)n, cudaMemcpyHostToDevice), "actions");
        puf_step(d_envs);
        sync("puf_step");
        pull();
    }

    // Speed mode (parity_core.hpp, run_speed): a block of puf_step launches captured in one CUDA graph on a stream
    // bound with puf_bind_stream, as PufferLib's trainer captures its rollout steps. Each launch reads its own slice
    // of the action pool: g_gpu.actions is the kernel argument puf_step passes, so it is pointed at the slice before
    // each captured launch, with no copy. It is restored afterwards.
    float* d_pool = nullptr;
    cudaStream_t speed_stream = nullptr;
    cudaGraphExec_t speed_graph = nullptr;
    const char* speed_submission() const { return "one CUDA graph per block, one puf_step launch per step"; }
    void speed_prepare(const std::vector<int32_t>& actions, int steps) {
        std::vector<float> pool(actions.size() * NUM_ATNS, 0.0f);
        for (size_t i = 0; i < actions.size(); i++) pool[i * NUM_ATNS] = (float)actions[i];
        cuda_check(cudaMalloc((void**)&d_pool, sizeof(float) * pool.size()), "cudaMalloc action pool");
        cuda_check(cudaMemcpy(d_pool, pool.data(), sizeof(float) * pool.size(), cudaMemcpyHostToDevice), "pool");
        cuda_check(cudaStreamCreateWithFlags(&speed_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        puf_bind_stream(speed_stream);
        cuda_check(cudaStreamBeginCapture(speed_stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        for (int k = 0; k < steps; k++) {
            g_gpu.actions = d_pool + (size_t)k * (size_t)n * NUM_ATNS;
            puf_step(d_envs);
        }
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamEndCapture(speed_stream, &graph), "cudaStreamEndCapture");
        cuda_check(cudaGraphInstantiate(&speed_graph, graph, 0), "cudaGraphInstantiate");
        cuda_check(cudaGraphDestroy(graph), "cudaGraphDestroy");
        g_gpu.actions = d_actions;
        puf_bind_stream(0);
    }
    void speed_block() {
        cuda_check(cudaGraphLaunch(speed_graph, speed_stream), "cudaGraphLaunch");
        cuda_check(cudaStreamSynchronize(speed_stream), "speed block");
    }
    std::vector<uint8_t> save_state() {
        pull();
        std::vector<uint8_t> out;
        auto add = [&out](const void* p, size_t bytes) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + bytes);
        };
        add(host.data(), sizeof(Env) * host.size());
        add(obs.data(), sizeof(uint16_t) * obs.size());
        add(rew.data(), sizeof(float) * rew.size());
        add(term.data(), sizeof(float) * term.size());
        return out;
    }
    void load_state(const std::vector<uint8_t>& in) {
        const size_t un = (size_t)n, sizes[] = {sizeof(Env) * un, sizeof(uint16_t) * obs.size(), sizeof(float) * un,
                                                sizeof(float) * un};
        if (in.size() != sizes[0] + sizes[1] + sizes[2] + sizes[3]) die("saved state has the wrong size");
        const uint8_t* at = in.data();
        void* device[] = {d_envs, d_obs, d_rewards, d_terminals};
        for (int i = 0; i < 4; i++) {
            cuda_check(cudaMemcpy(device[i], at, sizes[i], cudaMemcpyHostToDevice), "load state");
            at += sizes[i];
        }
        pull();  // the host mirror and view follow the device, so the next commit_states writes what was loaded
    }

    void sync(const char* what) {
        cuda_check(cudaGetLastError(), what);
        cuda_check(cudaDeviceSynchronize(), what);
    }

    void pull() {
        const size_t un = (size_t)n;
        cuda_check(cudaMemcpy(host.data(), d_envs, sizeof(Env) * un, cudaMemcpyDeviceToHost), "envs to host");
        cuda_check(cudaMemcpy(obs.data(), d_obs, sizeof(uint16_t) * obs.size(), cudaMemcpyDeviceToHost), "obs");
        cuda_check(cudaMemcpy(rew.data(), d_rewards, sizeof(float) * un, cudaMemcpyDeviceToHost), "rewards");
        cuda_check(cudaMemcpy(term.data(), d_terminals, sizeof(float) * un, cudaMemcpyDeviceToHost), "terminals");
        for (int e = 0; e < n; e++) {
            std::memcpy(&view[e], reinterpret_cast<const char*>(&host[e]) + kSimOffset, sizeof(BrefState));
        }
    }

    void commit_states() {
        for (int e = 0; e < n; e++) {
            std::memcpy(reinterpret_cast<char*>(&host[e]) + kSimOffset, &view[e], sizeof(BrefState));
        }
        cuda_check(cudaMemcpy(d_envs, host.data(), sizeof(Env) * (size_t)n, cudaMemcpyHostToDevice), "envs");
    }

    BrefState& st(int env) { return view[env]; }
    void fresh_state(int env, const BrefState& s) { view[env] = s; }
    float reward(int env) const { return rew[env]; }
    float terminal(int env) const { return term[env]; }
    float obs_value(int env, int k) const { return bf16_value(obs[(size_t)env * OBS_SIZE + (size_t)k]); }

    void eval_trig(const float* args, int k, std::vector<float>& sv, std::vector<float>& cv) {
        sv.assign(k, 0.0f);
        cv.assign(k, 0.0f);
        if (k == 0) return;
        float *dx = nullptr, *ds = nullptr, *dc = nullptr;
        const size_t bytes = sizeof(float) * (size_t)k;
        cuda_check(cudaMalloc((void**)&dx, bytes), "trig malloc");
        cuda_check(cudaMalloc((void**)&ds, bytes), "trig malloc");
        cuda_check(cudaMalloc((void**)&dc, bytes), "trig malloc");
        cuda_check(cudaMemcpy(dx, args, bytes, cudaMemcpyHostToDevice), "trig args");
        parity_trig_kernel<<<(k + 255) / 256, 256>>>(dx, ds, dc, k);
        sync("parity_trig_kernel");
        cuda_check(cudaMemcpy(sv.data(), ds, bytes, cudaMemcpyDeviceToHost), "trig sin");
        cuda_check(cudaMemcpy(cv.data(), dc, bytes, cudaMemcpyDeviceToHost), "trig cos");
        cudaFree(dx);
        cudaFree(ds);
        cudaFree(dc);
    }

    // Episodes from the per-env Log the kernel accumulates at each terminal (exact while the per-env totals stay
    // below 2^24, i.e. under about 5.5M agent steps per env). The Log does not count agent steps.
    void drain_episodes(std::vector<Episode>& out) {
        for (int e = 0; e < n; e++) {
            const Log& now = host[e].log;
            if (now.n == log_seen[e].n) continue;
            out.push_back({now.score - log_seen[e].score, now.episode_length - log_seen[e].episode_length, -1.0});
            log_seen[e] = now;
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    CudaEnv m;
    return parity_main(m, argc, argv);
}
