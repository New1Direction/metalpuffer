// Check the half-precision output for every FP32 bit pattern with the same compiler options as training.
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation bench/kernels/tanh_all.mm -o tanh_all
//   ./tanh_all
#include "../../src/learners/source.hpp"
#include <cstdint>

static const char* kernels = R"(
struct Counts { atomic_uint first; };
kernel void every(device Counts& c [[buffer(0)]], constant uint& high [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint2 bits = (high << 26) + uint2(2*i,2*i+1);
    float2 x = as_type<float2>(bits);
    half2 want = half2(tanh(x)), got = halfTanh(x);
    bool2 same = (as_type<ushort2>(want) == as_type<ushort2>(got)) | (isnan(want) & isnan(got));
    if (!all(same)) atomic_fetch_min_explicit(&c.first, bits.x, memory_order_relaxed);
}
)";

int main() {
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        auto src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
        if (!learners::appendFile(src,NSFileManager.defaultManager.currentDirectoryPath,@"shaders/learners/tanh.metal")) return 2;
        [src appendString:@(kernels)];
        auto lib = learners::compile(gpu,src);
        auto pipe = lib ? learners::pipeline(gpu,lib,@"every") : nil;
        if (!pipe) return 2;
        id<MTLBuffer> out = [gpu newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!out) return 2;
        auto first = static_cast<uint32_t*>(out.contents);
        *first = UINT32_MAX;
        auto queue = [gpu newCommandQueue];
        for (uint32_t high = 0; high < 64; ++high) @autoreleasepool {
            auto cmd = [queue commandBuffer];
            auto e = [cmd computeCommandEncoder];
            [e setComputePipelineState:pipe];
            [e setBuffer:out offset:0 atIndex:0];
            [e setBytes:&high length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(1u << 25,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) { std::printf("GPU error\n"); return 2; }
        }
        // A mismatched pair always records an even index, so the odd sentinel is unambiguous.
        if (*first != UINT32_MAX) {
            std::printf("FAIL halfTanh near 0x%08x\n", *first);
            return 1;
        }
        std::printf("PASS halfTanh on all 4294967296 float inputs (NaNs compared by class)\n");
        return 0;
    }
}
