// Differential test of examples/puffer_breakout.metal against the portable reference (PufferLib's breakout.cu
// compiled on the CPU). The plugin is compiled by MetalPuffer's own loader (GpuMetalPlugin::load), so the test
// covers the code and the compile options the trainer uses. The modes and the report live in parity_core.hpp,
// shared with the CUDA harness; this file is the Metal backend.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.hpp"
#include "parity_core.hpp"

namespace {

using mp::EnvSpec;
using mp::GpuMetalPlugin;
using mp::MetalCtx;
using namespace parity;

struct MetalState {
    BrefState s;
    uint32_t agent_steps;
    uint32_t pad0;
};
static_assert(sizeof(BrefState) == 72, "reference state layout");
static_assert(sizeof(MetalState) == 80, "plugin state layout (state_bytes=80)");

// The Metal side: the plugin as the trainer compiles it, with its buffers.
struct MetalEnv {
    MetalCtx ctx;
    GpuMetalPlugin plugin;
    id<MTLBuffer> states, actions, obs, rew, done, stats, params;
    id<MTLComputePipelineState> trig_pso = nil;
    int n = 0;
    uint32_t obs_stride = 0;
    bool fp32_obs = false;

    void init(const Opts& o) {
        n = o.envs;
        fp32_obs = o.fp32_obs;
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) die("no Metal device");
        ctx.device_name = [ctx.device.name UTF8String];
        ctx.queue = [ctx.device newCommandQueue];
        ctx.shader_dir = o.shader_dir;
        if (!plugin.load(ctx, o.plugin, !o.fp32_obs)) die("plugin failed to load");
        const EnvSpec& es = plugin.env_spec;
        if (es.obs_dim != BREF_OBS_SIZE || es.state_bytes != sizeof(MetalState)) die("plugin header does not match");
        const uint32_t obs_dim_pad = (es.obs_dim + 3u) & ~3u;  // as ppo.mm sets it
        obs_stride = o.fp32_obs ? es.obs_dim : obs_dim_pad;
        const MTLResourceOptions shared = MTLResourceStorageModeShared;
        states = [ctx.device newBufferWithLength:sizeof(MetalState) * n options:shared];
        actions = [ctx.device newBufferWithLength:sizeof(int32_t) * n options:shared];
        obs = [ctx.device newBufferWithLength:(size_t)n * obs_stride * (o.fp32_obs ? 4 : 2) options:shared];
        rew = [ctx.device newBufferWithLength:sizeof(float) * n options:shared];
        done = [ctx.device newBufferWithLength:sizeof(float) * n options:shared];
        stats = [ctx.device newBufferWithLength:sizeof(EpisodeStatsBuf) options:shared];
        params = [ctx.device newBufferWithLength:sizeof(EnvKernelParams) options:shared];
        std::memset(stats.contents, 0, sizeof(EpisodeStatsBuf));
        EnvKernelParams p{};
        p.num_envs = (uint32_t)n;
        p.obs_dim = es.obs_dim;
        p.obs_dim_pad = obs_dim_pad;
        p.seed_lo = (uint32_t)(o.seed & 0xffffffffu);
        p.seed_hi = (uint32_t)(o.seed >> 32);
        p.action_stride = 1;
        p.actor_out_dim = 3;
        std::memcpy(params.contents, &p, sizeof(p));
    }

    void dispatch(id<MTLComputePipelineState> pso, std::initializer_list<id<MTLBuffer>> bufs) {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        NSUInteger i = 0;
        for (id<MTLBuffer> b : bufs) [enc setBuffer:b offset:0 atIndex:i++];
        NSUInteger tg = std::min<NSUInteger>(pso.maxTotalThreadsPerThreadgroup, 256);
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die([[cb.error localizedDescription] UTF8String]);
    }

    // sin/cos compiled with the options GpuMetalPlugin::load uses (safe math, precise functions).
    void init_trig() {
        static const char* src =
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void trig(device const float* x [[buffer(0)]], device float* s [[buffer(1)]],"
            " device float* c [[buffer(2)]], uint i [[thread_position_in_grid]]) {"
            " s[i] = precise::sin(x[i]); c[i] = precise::cos(x[i]); }\n";
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:@(src) options:opts error:&err];
        if (!lib) die("trig kernel failed to compile");
        trig_pso = [ctx.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trig"] error:&err];
        if (!trig_pso) die("trig pipeline failed");
    }

    void eval_trig(const float* args, int k, std::vector<float>& sv, std::vector<float>& cv) {
        sv.assign(k, 0.0f);
        cv.assign(k, 0.0f);
        if (k == 0) return;
        id<MTLBuffer> bx = [ctx.device newBufferWithBytes:args length:4 * (size_t)k options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [ctx.device newBufferWithLength:4 * (size_t)k options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [ctx.device newBufferWithLength:4 * (size_t)k options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:trig_pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bs offset:0 atIndex:1];
        [enc setBuffer:bc offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)k, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(sv.data(), bs.contents, 4 * (size_t)k);
        std::memcpy(cv.data(), bc.contents, 4 * (size_t)k);
    }

    // Speed mode (parity_core.hpp, run_speed): a block of steps in one command buffer, each step dispatched as
    // ppo.mm's dispatch_1d does it (threadgroups of 256), reading its own slice of the action pool.
    id<MTLBuffer> pool = nil;
    int pool_steps = 0;
    const char* speed_submission() const { return "one Metal command buffer per block, one dispatch per step"; }
    void speed_prepare(const std::vector<int32_t>& actions, int steps) {
        pool = [ctx.device newBufferWithBytes:actions.data() length:sizeof(int32_t) * actions.size()
                                      options:MTLResourceStorageModeShared];
        pool_steps = steps;
    }
    void speed_block() {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:plugin.pso_step];
        id<MTLBuffer> bufs[] = {states, nil, obs, rew, done, stats, params};
        for (NSUInteger i = 0; i < 7; i++) {
            if (bufs[i]) [enc setBuffer:bufs[i] offset:0 atIndex:i];
        }
        const NSUInteger tg = 256, groups = ((NSUInteger)n + tg - 1) / tg;
        for (int k = 0; k < pool_steps; k++) {
            [enc setBuffer:pool offset:sizeof(int32_t) * (size_t)k * (size_t)n atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die([[cb.error localizedDescription] UTF8String]);
    }
    std::vector<id<MTLBuffer>> saved_buffers() const { return {states, obs, rew, done}; }
    std::vector<uint8_t> save_state() const {
        std::vector<uint8_t> out;
        for (id<MTLBuffer> b : saved_buffers()) {
            const uint8_t* p = (const uint8_t*)b.contents;
            out.insert(out.end(), p, p + b.length);
        }
        return out;
    }
    void load_state(const std::vector<uint8_t>& in) {
        size_t at = 0;
        for (id<MTLBuffer> b : saved_buffers()) {
            if (at + b.length > in.size()) die("saved state is too short");
            std::memcpy(b.contents, in.data() + at, b.length);
            at += b.length;
        }
    }

    void reset() { dispatch(plugin.pso_init, {states, obs, params}); }
    void step(const std::vector<int32_t>& a) {
        std::memcpy(actions.contents, a.data(), sizeof(int32_t) * n);
        dispatch(plugin.pso_step, {states, actions, obs, rew, done, stats, params});
    }
    MetalState* state() { return (MetalState*)states.contents; }

    // Backend interface (see parity_main in parity_core.hpp). Buffers are shared, so there is nothing to copy.
    const char* kind() const { return "metal"; }
    std::string device_name() const { return ctx.device_name; }
    bool obs_fp16() const { return !fp32_obs; }
    const char* obs_name() const { return fp32_obs ? "fp32" : "fp16"; }
    BrefState& st(int env) { return state()[env].s; }
    void fresh_state(int env, const BrefState& s) {
        state()[env].s = s;
        state()[env].agent_steps = 0;
    }
    void commit_states() {}
    void drain_episodes(std::vector<Episode>& out) {
        const EpisodeStatsBuf* st = (const EpisodeStatsBuf*)stats.contents;
        uint32_t written = *(const volatile uint32_t*)&st->write_idx;
        if (written - drained > STATS_RING_SIZE) die("episode ring overflowed between drains");
        size_t first = out.size();
        for (; drained != written; drained++) {
            uint32_t slot = drained & STATS_RING_MASK;
            out.push_back({st->returns[slot], st->metrics[1][slot], (double)st->lengths[slot]});
        }
        // Threads append in whatever order they finish; sort each step's batch so the output is reproducible.
        std::sort(out.begin() + (long)first, out.end(), [](const Episode& a, const Episode& b) {
            if (a.score != b.score) return a.score < b.score;
            if (a.frames != b.frames) return a.frames < b.frames;
            return a.steps < b.steps;
        });
    }
    uint32_t drained = 0;
    float obs_value(int env, int k) const {
        size_t at = (size_t)env * obs_stride + (size_t)k;
        if (fp32_obs) return ((const float*)obs.contents)[at];
        return (float)((const _Float16*)obs.contents)[at];
    }
    float reward(int env) const { return ((const float*)rew.contents)[env]; }
    float terminal(int env) const { return ((const float*)done.contents)[env]; }
};

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        MetalEnv m;
        return parity_main(m, argc, argv);
    }
}
