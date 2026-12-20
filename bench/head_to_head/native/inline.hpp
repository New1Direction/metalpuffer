// Exercise the same inliner as the M4 JIT. Keep the action tape in control
// instead of the policy sampler. Test independently from the plain plugin.
#include "jit_megakernel.hpp"

static void h2h_inline(mp::GpuMetalPlugin& plugin, mp::MetalCtx& ctx) {
    if (!std::getenv("H2H_CHECK_INLINE")) return;
    std::string wrap;
    if (!mp::jit_detail::extract_inline_env_step(plugin.jit_full_src,"mp_env_step",&wrap))
        parity::die("JIT extraction failed");
    const std::string src = plugin.jit_full_src + "\n" + wrap + R"msl(
kernel void replay_inline(device PufBreakoutState* states [[buffer(0)]],
    device const int* actions [[buffer(1)]], device half* obs [[buffer(2)]],
    device float* rew [[buffer(3)]], device float* done [[buffer(4)]],
    device EpisodeStatsBuf* stats [[buffer(5)]], constant EnvKernelParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
    mp_jit_call_env_step(states,actions,obs,rew,done,stats,p,nullptr,nullptr,tid);
}
)msl";
    auto opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    }
    NSError* err = nil;
    auto lib = [ctx.device newLibraryWithSource:@(src.c_str()) options:opts error:&err];
    if (!lib) parity::die(err.localizedDescription.UTF8String);
    plugin.pso_step = [ctx.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"replay_inline"] error:&err];
    if (!plugin.pso_step) parity::die(err.localizedDescription.UTF8String);
}
