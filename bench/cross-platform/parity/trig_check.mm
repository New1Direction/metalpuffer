// Accuracy of Metal's sin/cos on every angle Breakout uses, compiled the way MetalPuffer compiles env plugins
// (safe math, precise functions). Prints JSON; see trig_common.hpp. Usage: trig_check [--samples N]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "trig_common.hpp"

static const char* KSRC = R"(
#include <metal_stdlib>
using namespace metal;
kernel void trig(device const float* x [[buffer(0)]], device float* s [[buffer(1)]], device float* c [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    s[i] = precise::sin(x[i]);
    c[i] = precise::cos(x[i]);
}
kernel void folded(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float direction = 3.14159265358979323846f / 3.25f;
    out[0] = precise::sin(direction);
    out[1] = precise::cos(direction);
}
)";

static void fail(NSError* err, const char* what) {
    std::fprintf(stderr, "trig_check: %s: %s\n", what, err ? [[err description] UTF8String] : "unknown error");
    std::exit(2);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const long n = trig::samples_from_args(argc, argv);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) fail(nil, "no Metal device");
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(KSRC) options:opts error:&err];
        if (!lib) fail(err, "compile");
        id<MTLComputePipelineState> p1 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trig"]
                                                                            error:&err];
        if (!p1) fail(err, "trig pipeline");
        id<MTLComputePipelineState> p2 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"folded"]
                                                                            error:&err];
        if (!p2) fail(err, "folded pipeline");
        id<MTLCommandQueue> q = [dev newCommandQueue];

        const std::vector<float> xs = trig::arguments(n);
        const NSUInteger m = (NSUInteger)xs.size();
        id<MTLBuffer> bx = [dev newBufferWithBytes:xs.data() length:4 * m options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [dev newBufferWithLength:4 * m options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:4 * m options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf = [dev newBufferWithLength:8 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p1];
        [e setBuffer:bx offset:0 atIndex:0];
        [e setBuffer:bs offset:0 atIndex:1];
        [e setBuffer:bc offset:0 atIndex:2];
        [e dispatchThreads:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e setComputePipelineState:p2];
        [e setBuffer:bf offset:0 atIndex:0];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fail(cb.error, "dispatch");
        const float* fo = (const float*)bf.contents;
        trig::report("metal", [dev.name UTF8String], xs, (const float*)bs.contents, (const float*)bc.contents, fo[0],
                     fo[1]);
    }
    return 0;
}
