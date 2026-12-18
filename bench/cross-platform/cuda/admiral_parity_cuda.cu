// Differential test of PufferLib's own CUDA Admiral against the portable reference.
//
// ocean/admiral/admiral.cu is compiled by nvcc the way PufferLib's build.sh compiles the trainer's env (-O2
// --threads 0 -arch=native -std=c++17, no fast math) and driven through its host API: puf_vec_create on buffers
// allocated and zeroed as pufferl.cu does, then puf_reset and puf_step, which launch the step, curriculum and
// observe kernels. Only raylib is replaced (admiral_shim/raylib.h aborts if anything renders). The modes,
// comparisons and the JSON report come from parity/admiral_core.hpp, the same code that judges the Metal port.
//
// Build with cuda/build_parity.sh; run from the repository root with the Metal harness's options:
//   build/admiral_parity_cuda_fma --mode lockstep --agents 4096 --steps 512 --policy purposeful
// --math-sub reruns each reference step with this GPU's value of every sinf, cosf, hypotf, asinf, sqrtf, fmodf and
// remainderf call the step makes (parity_math_kernel, compiled with the same flags as the env). --ref-ftz does not
// apply: CUDA keeps subnormals unless built with -ftz=true, and PufferLib does not set it.
//
// The Makefile also builds this file on the host emulation of the CUDA runtime (cuda/emu, the admiral-cuda-emu
// target), which tests the harness on the CPU and measures nothing about a GPU.
#include <cuda_runtime.h>

#include <cstddef>

// pufferl.cu:59-62 defines these before it includes an env source.
#define BLOCK_SIZE 256
static int grid_size(int N) {
    return (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

// Upstream's warnings only, as in reference/admiral_ref.cpp.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "ocean/admiral/admiral.cu"
#pragma GCC diagnostic pop

#include "admiral_core.hpp"
#include "admiral_env_view.hpp"

namespace {

using namespace admp;

static_assert(sizeof(obs_t) == sizeof(float), "Admiral observations are float");
static_assert(sizeof(ArefCurriculum) == sizeof(GpuCurriculum), "curriculum layout");
static_assert(sizeof(ArefDeviceConfig) == sizeof(GpuAdmiralConfig), "config layout");
static_assert(sizeof(ArefMathCall) == 12, "math call layout");

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "admiral_parity_cuda: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

// This GPU's value of each call, with the functions admiral.cu calls, in a kernel compiled with the env's flags.
__global__ void parity_math_kernel(const ArefMathCall* calls, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = calls[i].x, y = calls[i].y;
    float r = 0.0f;
    switch (calls[i].fn) {
        case AREF_MATH_SIN: r = sinf(x); break;
        case AREF_MATH_COS: r = cosf(x); break;
        case AREF_MATH_HYPOT: r = hypotf(x, y); break;
        case AREF_MATH_ASIN: r = asinf(x); break;
        case AREF_MATH_SQRT: r = sqrtf(x); break;
        case AREF_MATH_FMOD: r = fmodf(x, y); break;
        case AREF_MATH_REMAINDER: r = remainderf(x, y); break;
        default: r = 0.0f; break;
    }
    out[i] = r;
}

template <typename T>
T* device_zeroed(size_t count, const char* what) {
    T* p = nullptr;
    cuda_check(cudaMalloc((void**)&p, count * sizeof(T)), what);
    cuda_check(cudaMemset(p, 0, count * sizeof(T)), what);
    return p;
}

struct CudaAdmiral {
    int games = 0;
    Env* d_envs = nullptr;
    obs_t* d_obs = nullptr;
    float* d_actions = nullptr;
    float* d_rewards = nullptr;
    float* d_terminals = nullptr;
    std::vector<Env> host;        // mirror of the device Env array, refreshed after every launch
    std::vector<ArefState> view;  // each game's view: what the core reads, and writes before commit
    std::vector<ArefLog> logs;
    ArefCurriculum cur{};         // mirror of d_curriculum
    std::vector<float> obs_h, rew_h, term_h;
    std::string name;

    const char* kind() const { return "cuda"; }
    std::string device_name() const { return name; }

    void init(const Opts& o, const ArefDeviceConfig& ref_cfg) {
        games = o.agents / kTeams;
        int dev = 0;
        cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
        cudaDeviceProp prop;
        cuda_check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
        name = prop.name;
        // The trainer's configuration path: default.ini, then admiral.ini, and the [env] section of the result.
        Ini ini{};
        const std::string def = o.ini_dir + "/default.ini", adm = o.ini_dir + "/admiral.ini";
        puf_ini_load_file(&ini, def.c_str());
        puf_ini_load_file(&ini, adm.c_str());
        Dict* env_kwargs = puf_ini_section(&ini, "env", 0);
        if (!env_kwargs) die("no [env] section in the configs");
        // Buffers as pufferl.cu allocates them, zeroed once.
        const size_t agents = (size_t)o.agents;
        d_obs = device_zeroed<obs_t>(agents * OBS_SIZE, "observations");
        d_actions = device_zeroed<float>(agents * NUM_ATNS, "actions");
        d_rewards = device_zeroed<float>(agents, "rewards");
        d_terminals = device_zeroed<float>(agents, "terminals");
        d_envs = puf_vec_create(o.agents, env_kwargs, d_obs, d_actions, d_rewards, d_terminals);
        sync("puf_vec_create");
        puf_ini_free(&ini);
        ArefDeviceConfig mine;
        cuda_check(cudaMemcpyFromSymbol(&mine, d_admiral, sizeof(mine)), "config");
        if (std::memcmp(&mine, &ref_cfg, sizeof(mine)) != 0) die("d_admiral differs from the reference's");
        host.resize((size_t)games);
        view.resize((size_t)games);
        logs.resize((size_t)games);
        obs_h.resize(agents * OBS_SIZE);
        rew_h.resize(agents);
        term_h.resize(agents);
        pull();
    }

    void sync(const char* what) {
        cuda_check(cudaGetLastError(), what);
        cuda_check(cudaDeviceSynchronize(), what);
    }

    void pull() {
        const size_t g = (size_t)games;
        cuda_check(cudaMemcpy(host.data(), d_envs, sizeof(Env) * g, cudaMemcpyDeviceToHost), "envs to host");
        cuda_check(cudaMemcpy(obs_h.data(), d_obs, sizeof(float) * obs_h.size(), cudaMemcpyDeviceToHost), "obs");
        cuda_check(cudaMemcpy(rew_h.data(), d_rewards, sizeof(float) * rew_h.size(), cudaMemcpyDeviceToHost), "rew");
        cuda_check(cudaMemcpy(term_h.data(), d_terminals, sizeof(float) * term_h.size(), cudaMemcpyDeviceToHost),
                   "terminals");
        cuda_check(cudaMemcpyFromSymbol(&cur, d_curriculum, sizeof(cur)), "curriculum to host");
        for (size_t i = 0; i < g; i++) {
            aref_env_to_state(host[i], &view[i]);
            std::memcpy(&logs[i], &host[i].log, sizeof(ArefLog));
        }
    }

    void commit() {
        for (size_t i = 0; i < (size_t)games; i++) {
            aref_state_to_env(&view[i], host[i]);
            std::memcpy(&host[i].log, &logs[i], sizeof(ArefLog));
        }
        cuda_check(cudaMemcpy(d_envs, host.data(), sizeof(Env) * (size_t)games, cudaMemcpyHostToDevice), "envs");
        cuda_check(cudaMemcpyToSymbol(d_curriculum, &cur, sizeof(cur)), "curriculum");
    }

    void reset() {
        puf_reset(d_envs);
        sync("puf_reset");
        pull();
    }

    void step(const std::vector<float>& a) {
        commit();  // harmless when nothing changed; never steps from a stale device copy
        cuda_check(cudaMemcpy(d_actions, a.data(), sizeof(float) * a.size(), cudaMemcpyHostToDevice), "actions");
        puf_step(d_envs);
        sync("puf_step");
        pull();
    }

    ArefState& st(int g) { return view[(size_t)g]; }
    ArefLog& log(int g) { return logs[(size_t)g]; }
    ArefCurriculum& curriculum() { return cur; }
    const float* obs() const { return obs_h.data(); }
    const float* rewards() const { return rew_h.data(); }
    const float* terminals() const { return term_h.data(); }

    void eval_math(const std::vector<ArefMathCall>& calls, std::vector<float>& out) {
        out.assign(calls.size(), 0.0f);
        if (calls.empty()) return;
        const int n = (int)calls.size();
        ArefMathCall* d_calls = nullptr;
        float* d_out = nullptr;
        cuda_check(cudaMalloc((void**)&d_calls, sizeof(ArefMathCall) * calls.size()), "math malloc");
        cuda_check(cudaMalloc((void**)&d_out, sizeof(float) * calls.size()), "math malloc");
        cuda_check(cudaMemcpy(d_calls, calls.data(), sizeof(ArefMathCall) * calls.size(), cudaMemcpyHostToDevice),
                   "math calls");
        parity_math_kernel<<<(n + 255) / 256, 256>>>(d_calls, d_out, n);
        sync("parity_math_kernel");
        cuda_check(cudaMemcpy(out.data(), d_out, sizeof(float) * calls.size(), cudaMemcpyDeviceToHost), "math out");
        cudaFree(d_calls);
        cudaFree(d_out);
    }

    // Speed mode (admiral_core.hpp, run_speed): a block of puf_step calls captured in one CUDA graph on a stream
    // bound with puf_bind_stream, as PufferLib's trainer captures its rollout steps; each call launches the step,
    // curriculum and observe kernels. Each step reads its own slice of the action pool: g_gpu.actions is the
    // kernel argument puf_step passes, so it is pointed at the slice before each captured call, with no copy. It
    // is restored afterwards.
    float* d_pool = nullptr;
    cudaStream_t speed_stream = nullptr;
    cudaGraphExec_t speed_graph = nullptr;
    const char* speed_submission() const { return "one CUDA graph per block, one puf_step (3 kernel launches) per step"; }
    void speed_prepare(const std::vector<float>& pool, int steps) {
        commit();
        const size_t slice = (size_t)games * N_TEAMS * NUM_ATNS;
        cuda_check(cudaMalloc((void**)&d_pool, sizeof(float) * pool.size()), "cudaMalloc action pool");
        cuda_check(cudaMemcpy(d_pool, pool.data(), sizeof(float) * pool.size(), cudaMemcpyHostToDevice), "pool");
        cuda_check(cudaStreamCreateWithFlags(&speed_stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        puf_bind_stream(speed_stream);
        cuda_check(cudaStreamBeginCapture(speed_stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        for (int k = 0; k < steps; k++) {
            g_gpu.actions = d_pool + (size_t)k * slice;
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

    // The envs, the curriculum, observations, rewards and terminals, as the device holds them.
    std::vector<uint8_t> save_state() {
        pull();
        std::vector<uint8_t> out;
        auto add = [&out](const void* p, size_t bytes) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + bytes);
        };
        add(host.data(), sizeof(Env) * host.size());
        add(&cur, sizeof(cur));
        add(obs_h.data(), sizeof(float) * obs_h.size());
        add(rew_h.data(), sizeof(float) * rew_h.size());
        add(term_h.data(), sizeof(float) * term_h.size());
        return out;
    }
    void load_state(const std::vector<uint8_t>& in) {
        const size_t sizes[] = {sizeof(Env) * host.size(), sizeof(cur), sizeof(float) * obs_h.size(),
                                sizeof(float) * rew_h.size(), sizeof(float) * term_h.size()};
        if (in.size() != sizes[0] + sizes[1] + sizes[2] + sizes[3] + sizes[4]) die("saved state has the wrong size");
        const uint8_t* at = in.data();
        cuda_check(cudaMemcpy(d_envs, at, sizes[0], cudaMemcpyHostToDevice), "load envs");
        at += sizes[0];
        cuda_check(cudaMemcpyToSymbol(d_curriculum, at, sizes[1]), "load curriculum");
        at += sizes[1];
        float* device[] = {d_obs, d_rewards, d_terminals};
        for (int i = 0; i < 3; i++) {
            cuda_check(cudaMemcpy(device[i], at, sizes[2 + i], cudaMemcpyHostToDevice), "load buffers");
            at += sizes[2 + i];
        }
        pull();  // the mirror and views follow the device, so the next commit writes what was loaded
    }
};

}  // namespace

int main(int argc, char** argv) {
    CudaAdmiral m;
    return parity_main(m, argc, argv);
}
