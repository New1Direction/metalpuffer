// Test backend of the Admiral parity harness: examples/puffer_admiral.metal compiled as C++ and run on the CPU
// (admiral_metal_cpu_port.cpp), driven exactly as admiral_parity.mm drives it on a GPU: the same kernels in the same
// order on the same buffers. It checks the port's logic, layout and arithmetic order against the reference where
// no GPU may run. It says nothing about Metal's math library, the Metal compiler or an Apple GPU, which only
// admiral_parity.mm measures.
//
// Its math is the host libm's, which the reference also calls, so natural runs differ only where the port has its
// own function: adm_hypotf, in observations. Matched runs (--math-sub) must be exact.
#include <vector>

#include "admiral_core.hpp"
#include "admiral_metal_cpu_port.h"

namespace {

using namespace admp;

struct MetalCpuEnv {
    int games = 0;
    std::vector<unsigned char> envs, curriculum_buf, config;
    std::vector<float> actions, obs_buf, rew, term;

    struct EnvView {
        ArefState s;
        ArefLog log;
    };
    static_assert(sizeof(EnvView) == ADMCPU_ENV_BYTES, "AdmEnv is ArefState then ArefLog");

    const char* kind() const { return "metal-cpu"; }
    std::string device_name() const { return "CPU (Metal port compiled as C++)"; }

    void init(const Opts& o, const ArefDeviceConfig& cfg) {
        games = o.agents / kTeams;
        const size_t agents = (size_t)o.agents;
        envs.assign((size_t)games * ADMCPU_ENV_BYTES, 0);
        curriculum_buf.assign(ADMCPU_CURRICULUM_BYTES, 0);
        config.assign(ADMCPU_CONFIG_BYTES, 0);
        std::memcpy(config.data(), &cfg, sizeof(cfg));  // fp_barrier, the last word, stays 0
        actions.assign(agents * kAtns, 0.0f);
        obs_buf.assign(agents * kObs, 0.0f);
        rew.assign(agents, 0.0f);
        term.assign(agents, 0.0f);
        admcpu_vec_create(envs.data(), curriculum_buf.data(), config.data(), (unsigned)games);
    }

    void reset() {
        admcpu_observe(envs.data(), obs_buf.data(), rew.data(), term.data(), config.data(), (unsigned)games, 1u);
    }

    void step_with(const float* a) {
        admcpu_step(envs.data(), a, rew.data(), term.data(), config.data(), (unsigned)games);
        admcpu_curriculum(envs.data(), curriculum_buf.data(), config.data(), (unsigned)games);
        admcpu_observe(envs.data(), obs_buf.data(), rew.data(), term.data(), config.data(), (unsigned)games, 0u);
    }

    void step(const std::vector<float>& a) {
        std::copy(a.begin(), a.end(), actions.begin());
        step_with(actions.data());
    }

    EnvView* view(int g) { return reinterpret_cast<EnvView*>(envs.data()) + g; }
    ArefState& st(int g) { return view(g)->s; }
    ArefLog& log(int g) { return view(g)->log; }
    ArefCurriculum& curriculum() { return *reinterpret_cast<ArefCurriculum*>(curriculum_buf.data()); }
    void commit() {}
    const float* obs() const { return obs_buf.data(); }
    const float* rewards() const { return rew.data(); }
    const float* terminals() const { return term.data(); }

    void eval_math(const std::vector<ArefMathCall>& calls, std::vector<float>& out) {
        out.assign(calls.size(), 0.0f);
        if (!calls.empty()) admcpu_math_eval(calls.data(), out.data(), config.data(), (unsigned)calls.size());
    }

    // Speed mode: each block runs its steps back to back from the action pool, as the Metal harness encodes them.
    std::vector<float> pool;
    int pool_steps = 0;
    const char* speed_submission() const { return "CPU loop over the port's kernels, one step after another"; }
    void speed_prepare(const std::vector<float>& p, int steps) {
        pool = p;
        pool_steps = steps;
    }
    void speed_block() {
        const size_t slice = (size_t)games * kTeams * kAtns;
        for (int k = 0; k < pool_steps; k++) step_with(pool.data() + (size_t)k * slice);
    }
    std::vector<uint8_t> save_state() const {
        std::vector<uint8_t> out(envs.begin(), envs.end());
        out.insert(out.end(), curriculum_buf.begin(), curriculum_buf.end());
        auto add = [&out](const std::vector<float>& v) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
            out.insert(out.end(), p, p + v.size() * sizeof(float));
        };
        add(obs_buf);
        add(rew);
        add(term);
        return out;
    }
    void load_state(const std::vector<uint8_t>& in) {
        size_t at = 0;
        auto take = [&](void* dst, size_t bytes) {
            if (at + bytes > in.size()) die("saved state is too short");
            std::memcpy(dst, in.data() + at, bytes);
            at += bytes;
        };
        take(envs.data(), envs.size());
        take(curriculum_buf.data(), curriculum_buf.size());
        take(obs_buf.data(), obs_buf.size() * sizeof(float));
        take(rew.data(), rew.size() * sizeof(float));
        take(term.data(), term.size() * sizeof(float));
        if (at != in.size()) die("saved state has the wrong size");
    }
};

}  // namespace

int main(int argc, char** argv) {
    MetalCpuEnv m;
    return parity_main(m, argc, argv);
}
