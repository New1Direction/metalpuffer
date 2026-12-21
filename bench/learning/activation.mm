// Exercise exactly the scalar, 2-wide and 4-wide MinGRU functions in fast math.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

static void check(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "%s\n", what); exit(2); }
}

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        auto q = [dev newCommandQueue];
        auto opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
        std::ifstream input("shaders/common.h");
        check(input.good(), "run from MetalPuffer root");
        std::string src((std::istreambuf_iterator<char>(input)), {});
        src += R"msl(
kernel void compare(device const float* values [[buffer(0)]],
                    device float4* result [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float x = values[i];
    float2 v2 = *(device const float2*)(values + (i & ~1u));
    float4 v4 = *(device const float4*)(values + (i & ~3u));
    result[i] = float4(tanh(x), mp_gru_tanh(x), mp_gru_tanh(v2)[i & 1u], mp_gru_tanh(v4)[i & 3u]);
}
)msl";
        NSError* err = nil;
        auto lib = [dev newLibraryWithSource:@(src.c_str()) options:opts error:&err];
        check(lib != nil, err ? err.localizedDescription.UTF8String : "MSL compile");
        auto pipeline = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"compare"] error:&err];
        check(pipeline != nil, "pipeline");
        constexpr unsigned n = 65536 + 8;
        auto inbuf = [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
        auto outbuf = [dev newBufferWithLength:n*16 options:MTLResourceStorageModeShared];
        float* values = (float*)inbuf.contents;
        for (unsigned i=0; i<65536; ++i) {
            values[i] = std::bit_cast<_Float16>(static_cast<uint16_t>(i));
        }
        const float extra[] = {44.36f, 44.37f, 1e20f, -1e20f, 3.4028234e38f, -3.4028234e38f, NAN, -NAN};
        memcpy(values+65536, extra, sizeof(extra));
        auto cb = [q commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:inbuf offset:0 atIndex:0];
        [enc setBuffer:outbuf offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        check(cb.error == nil, "dispatch");
        const float* out = (const float*)outbuf.contents;
        int invalid = 0, finite = 0, bad = 0, masked = 0, nan = 0, inner = 0;
        double max_error = 0;
        float first = INFINITY;
        for (unsigned i=0; i<n; ++i) {
            float x = values[i];
            if (std::isnan(x)) {
                nan++;
                for (unsigned j=1; j<=3; ++j) masked += !std::isnan(out[4*i+j]);
                continue;
            }
            if (!std::isfinite(x)) continue;
            if (i<65536) {
                ++finite;
                if (!std::isfinite(out[4*i])) { ++invalid; first = std::min(first, std::abs(x)); }
            }
            for (unsigned j=1; j<=3; ++j) {
                float v = out[4*i+j];
                bad += !std::isfinite(v);
                inner += std::abs(x)<=16 && out[4*i] != v;
                max_error = std::max(max_error, std::abs((double)v - std::tanh((double)x)));
            }
        }
        printf("{\"half_finite\":%d,\"old_nonfinite\":%d,\"first_half_abs\":%g,"
               "\"new_nonfinite\":%d,\"nan_inputs\":%d,\"nan_masked\":%d,"
               "\"inner_changes\":%d,\"max_abs_error\":%.10g}\n",
               finite, invalid, invalid?first:0.0f, bad, nan, masked, inner, max_error);
        return bad || masked || inner || max_error > 1e-6;
    }
}
