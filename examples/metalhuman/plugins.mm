// Smoke-test the actual plugin loaders and state strides, independently
// of the frozen-policy test. One reset and one zero-action control interval.
#include "../../src/metal_ctx.hpp"
#include "metalhuman.h"
#include <cmath>

int main(int argc, char**) {
    @autoreleasepool {
        mp::MetalCtx ctx;
        ctx.device = MTLCreateSystemDefaultDevice();
        ctx.shader_dir = "../../shaders";
        ctx.queue = [ctx.device newCommandQueue];
        mp::GpuMetalPlugin gpu;
        mp::CpuPlugin cpu;
        if (!cpu.load("build/walk.dylib") || !gpu.load(ctx,"walk.metal",false)) return 1;
        for (auto* spec : {&cpu.env_spec,&gpu.env_spec})
            if (spec->state_bytes != sizeof(MhState) || spec->obs_dim != MH_OBS ||
                spec->act_spec.action_type != ACT_CONTINUOUS_TANH ||
                spec->act_spec.action_branches != MH_ACT) return 1;
        if (argc == 2) return 0; // compile-only

        constexpr int n = 4;
        auto buffer = [&](size_t size) {
            return [ctx.device newBufferWithLength:size options:MTLResourceStorageModeShared];
        };
        auto states = buffer(n*sizeof(MhState)), actions = buffer(n*sizeof(MhAction));
        auto obs = buffer(n*sizeof(MhObservation)), params = buffer(sizeof(EnvKernelParams));
        auto rewards = buffer(n*sizeof(float)), done = buffer(n*sizeof(float));
        auto stats = buffer(sizeof(EpisodeStatsBuf));
        auto run = [&](id<MTLComputePipelineState> kernel, std::initializer_list<id<MTLBuffer>> args) {
            auto cmd = [ctx.queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:kernel];
            int i = 0;
            for (auto b : args) [enc setBuffer:b offset:0 atIndex:i++];
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(n,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) std::exit(2);
        };
        auto& p = *static_cast<EnvKernelParams*>(params.contents);
        p.num_envs = n;
        p.obs_dim = p.obs_dim_pad = MH_OBS;
        p.seed_lo = 7;
        p.action_stride = p.actor_out_dim = MH_ACT;

        MhState host[n];
        float x[n*MH_OBS], r[n], d[n];
        uint8_t terminal[n], truncated[n];
        PufferEnv penv = {};
        penv.state = host;
        penv.observations = x;
        penv.rewards = r;
        penv.actions_f32 = static_cast<float*>(actions.contents);
        penv.terminals = terminal;
        penv.truncations = truncated;
        penv.dones_f32 = d;
        cpu.fn_init(host,x,nullptr,nullptr,n,p.seed_lo,0);
        run(gpu.pso_init,{states,obs,params});
        auto y = static_cast<float*>(obs.contents);
        // The solver shares its arithmetic, so observations agree bit for bit, before and after a step.
        if (std::memcmp(x,y,sizeof(x))) return 1;
        cpu.fn_step(&penv,0,n);
        run(gpu.pso_step,{states,actions,obs,rewards,done,stats,params});
        for (int i = 0; i < n; ++i) {
            if (host[i].tick != 1 || static_cast<MhState*>(states.contents)[i].tick != 1 ||
                d[i] || static_cast<float*>(done.contents)[i] ||
                !(std::abs(r[i]-static_cast<float*>(rewards.contents)[i]) < 0.001f)) return 1;
        }
        for (int i = 0; i < n*MH_OBS; ++i)
            if (!std::isfinite(x[i])) return 1;
        if (std::memcmp(x,y,sizeof(x))) return 1;
        std::puts("PASS MetalPuffer CPU and Metal plugins, 4 resets and first control intervals");
    }
}
