// Differential test of examples/puffer_admiral.metal, the Metal port of PufferLib's admiral.cu, against the portable
// reference (admiral.cu compiled on the CPU, reference/admiral_ref.*). The port is not a MetalPuffer plugin (see its
// header), so this file compiles it from source with the options MetalPuffer compiles env shaders with
// (src/metal_ctx.hpp: safe math and precise functions, which need macOS 15) and dispatches its kernels in
// puf_step's order: step (a thread per game), curriculum (one thread), observe (8 threads per game), each in whole
// threadgroups of 256, as admiral.cu's launches use grid_size and BLOCK_SIZE. The modes and the report live in
// admiral_core.hpp, shared with the CUDA harness; this file is the Metal backend.
//
// Run from the repository root (the default --port and --ini-dir are relative to it), for example:
//   bench/cross-platform/build/admiral_parity_strict --mode lockstep --policy purposeful --math-sub --ref-ftz
// --math-sub takes this GPU's value of every sinf, cosf, hypotf, asinf, sqrtf, fmodf and remainderf call from the
// port's adm_math_eval kernel, which calls the port's own functions; --ref-ftz runs the reference with subnormals
// flushed to zero, as Apple GPUs flush them.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fstream>
#include <sstream>

#include "admiral_core.hpp"

namespace {

using namespace admp;

constexpr size_t kEnvBytes = 748;         // AdmEnv: ArefState, then ArefLog
constexpr size_t kConfigBytes = 1240;     // AdmConfig: ArefDeviceConfig, then fp_barrier (0)
constexpr NSUInteger kThreadgroup = 256;  // admiral.cu's BLOCK_SIZE
constexpr uint32_t kLanesPerGame = 8;     // ADMIRAL_THREADS_PER_ENV

struct EnvView {
    ArefState s;
    ArefLog log;
};
static_assert(sizeof(EnvView) == kEnvBytes, "AdmEnv is ArefState then ArefLog");
static_assert(sizeof(ArefDeviceConfig) + sizeof(uint32_t) == kConfigBytes, "AdmConfig layout");
static_assert(sizeof(ArefMathCall) == 12, "AdmMathCall layout");

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die(("cannot read " + path).c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct MetalAdmiral {
    int games = 0;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string name;
    id<MTLComputePipelineState> pso_create = nil, pso_step = nil, pso_curriculum = nil, pso_observe = nil,
                                pso_math = nil;
    id<MTLBuffer> envs = nil, curriculum_buf = nil, config = nil, actions = nil, obs_buf = nil, rew = nil, term = nil;

    const char* kind() const { return "metal"; }
    std::string device_name() const { return name; }

    id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString* fn) {
        id<MTLFunction> f = [lib newFunctionWithName:fn];
        if (!f) die(("the port has no kernel " + std::string([fn UTF8String])).c_str());
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:f error:&err];
        if (!pso) die(("pipeline failed for " + std::string([fn UTF8String])).c_str());
        if (pso.maxTotalThreadsPerThreadgroup < kThreadgroup) die("a kernel cannot run 256 threads per threadgroup");
        return pso;
    }

    void compile(const std::string& path) {
        if (@available(macOS 15.0, *)) {
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            NSError* err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:@(read_file(path).c_str()) options:opts error:&err];
            if (!lib) {
                std::fprintf(stderr, "%s\n", err ? [[err localizedDescription] UTF8String] : "(no message)");
                die("the port failed to compile");
            }
            pso_create = pipeline(lib, @"adm_vec_create");
            pso_step = pipeline(lib, @"adm_step");
            pso_curriculum = pipeline(lib, @"adm_curriculum");
            pso_observe = pipeline(lib, @"adm_observe");
            pso_math = pipeline(lib, @"adm_math_eval");
        } else {
            die("needs macOS 15 or later, for MetalPuffer's env shader options (safe math, precise functions)");
        }
    }

    id<MTLBuffer> zeroed(size_t bytes) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(bytes, 4) options:MTLResourceStorageModeShared];
        if (!b) die("buffer allocation failed");
        std::memset(b.contents, 0, b.length);
        return b;
    }

    // One command buffer, waited for. Its autoreleased objects are freed here, not at exit.
    template <typename F>
    void run(F&& encode) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) die([[cb.error localizedDescription] UTF8String]);
        }
    }

    static void dispatch(id<MTLComputeCommandEncoder> enc, NSUInteger threads) {
        const NSUInteger groups = (threads + kThreadgroup - 1) / kThreadgroup;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(kThreadgroup, 1, 1)];
    }

    void init(const Opts& o, const ArefDeviceConfig& cfg) {
        games = o.agents / kTeams;
        device = MTLCreateSystemDefaultDevice();
        if (!device) die("no Metal device");
        name = [device.name UTF8String];
        queue = [device newCommandQueue];
        compile(o.port);
        const size_t agents = (size_t)o.agents;
        envs = zeroed((size_t)games * kEnvBytes);
        curriculum_buf = zeroed(sizeof(ArefCurriculum));
        config = zeroed(kConfigBytes);
        std::memcpy(config.contents, &cfg, sizeof(cfg));  // fp_barrier, the last word, stays 0
        actions = zeroed(agents * kAtns * sizeof(float));
        obs_buf = zeroed(agents * kObs * sizeof(float));
        rew = zeroed(agents * sizeof(float));
        term = zeroed(agents * sizeof(float));
        const uint32_t n = (uint32_t)games;
        run([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso_create];
            [enc setBuffer:envs offset:0 atIndex:0];
            [enc setBuffer:curriculum_buf offset:0 atIndex:1];
            [enc setBuffer:config offset:0 atIndex:2];
            [enc setBytes:&n length:sizeof(n) atIndex:3];
            dispatch(enc, n);
        });
    }

    void encode_observe(id<MTLComputeCommandEncoder> enc, uint32_t reset_all) {
        const uint32_t n = (uint32_t)games;
        [enc setComputePipelineState:pso_observe];
        [enc setBuffer:envs offset:0 atIndex:0];
        [enc setBuffer:obs_buf offset:0 atIndex:1];
        [enc setBuffer:rew offset:0 atIndex:2];
        [enc setBuffer:term offset:0 atIndex:3];
        [enc setBuffer:config offset:0 atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        [enc setBytes:&reset_all length:sizeof(reset_all) atIndex:6];
        dispatch(enc, (NSUInteger)n * kLanesPerGame);
    }

    // puf_step: the step kernel on the given actions, the curriculum kernel, then observe. A serial compute encoder
    // runs each dispatch after the previous one has finished, as a CUDA stream runs launches.
    void encode_step(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> act, NSUInteger act_offset) {
        const uint32_t n = (uint32_t)games;
        [enc setComputePipelineState:pso_step];
        [enc setBuffer:envs offset:0 atIndex:0];
        [enc setBuffer:act offset:act_offset atIndex:1];
        [enc setBuffer:rew offset:0 atIndex:2];
        [enc setBuffer:term offset:0 atIndex:3];
        [enc setBuffer:config offset:0 atIndex:4];
        [enc setBytes:&n length:sizeof(n) atIndex:5];
        dispatch(enc, n);
        [enc setComputePipelineState:pso_curriculum];
        [enc setBuffer:envs offset:0 atIndex:0];
        [enc setBuffer:curriculum_buf offset:0 atIndex:1];
        [enc setBuffer:config offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        encode_observe(enc, 0);
    }

    void reset() {
        run([&](id<MTLComputeCommandEncoder> enc) { encode_observe(enc, 1); });
    }

    void step(const std::vector<float>& a) {
        std::memcpy(actions.contents, a.data(), sizeof(float) * a.size());
        run([&](id<MTLComputeCommandEncoder> enc) { encode_step(enc, actions, 0); });
    }

    // Buffers are shared with the CPU, so the views are the buffers and there is nothing to copy.
    EnvView* view(int g) { return static_cast<EnvView*>(envs.contents) + g; }
    ArefState& st(int g) { return view(g)->s; }
    ArefLog& log(int g) { return view(g)->log; }
    ArefCurriculum& curriculum() { return *static_cast<ArefCurriculum*>(curriculum_buf.contents); }
    void commit() {}
    const float* obs() const { return static_cast<const float*>(obs_buf.contents); }
    const float* rewards() const { return static_cast<const float*>(rew.contents); }
    const float* terminals() const { return static_cast<const float*>(term.contents); }

    void eval_math(const std::vector<ArefMathCall>& calls, std::vector<float>& out) {
        out.assign(calls.size(), 0.0f);
        if (calls.empty()) return;
        const uint32_t k = (uint32_t)calls.size();
        id<MTLBuffer> bc = [device newBufferWithBytes:calls.data() length:sizeof(ArefMathCall) * calls.size()
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> br = zeroed(sizeof(float) * calls.size());
        if (!bc) die("buffer allocation failed");
        run([&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso_math];
            [enc setBuffer:bc offset:0 atIndex:0];
            [enc setBuffer:br offset:0 atIndex:1];
            [enc setBuffer:config offset:0 atIndex:2];
            [enc setBytes:&k length:sizeof(k) atIndex:3];
            dispatch(enc, k);
        });
        std::memcpy(out.data(), br.contents, sizeof(float) * calls.size());
    }

    // Speed mode (admiral_core.hpp, run_speed): a block of steps in one command buffer and one serial encoder, each
    // step encoded as above and reading its own slice of the action pool.
    id<MTLBuffer> pool = nil;
    int pool_steps = 0;
    const char* speed_submission() const {
        return "one Metal command buffer per block; each step dispatches the step, curriculum and observe kernels";
    }
    void speed_prepare(const std::vector<float>& p, int steps) {
        pool = [device newBufferWithBytes:p.data() length:sizeof(float) * p.size() options:MTLResourceStorageModeShared];
        if (!pool) die("buffer allocation failed");
        pool_steps = steps;
    }
    void speed_block() {
        const NSUInteger slice = sizeof(float) * (NSUInteger)games * kTeams * kAtns;
        run([&](id<MTLComputeCommandEncoder> enc) {
            for (int k = 0; k < pool_steps; k++) encode_step(enc, pool, slice * (NSUInteger)k);
        });
    }
    std::vector<id<MTLBuffer>> saved_buffers() const { return {envs, curriculum_buf, obs_buf, rew, term}; }
    std::vector<uint8_t> save_state() const {
        std::vector<uint8_t> out;
        for (id<MTLBuffer> b : saved_buffers()) {
            const uint8_t* p = static_cast<const uint8_t*>(b.contents);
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
        if (at != in.size()) die("saved state has the wrong size");
    }
};

}  // namespace

int main(int argc, char** argv) {
    MetalAdmiral m;
    return parity_main(m, argc, argv);
}
