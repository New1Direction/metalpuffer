#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include "../../src/metal_ctx.hpp"
#include <initializer_list>
#include <sstream>

// Runtime compilation follows the env-metal path in src/metal_ctx.hpp.
// Build on Macs with just Command Line Tools. No display or preview job.
class MetalRunner {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    static void require(bool ok, NSString* reason) {
        if (!ok) {
            std::fprintf(stderr, "MetalHuman: %s\n", reason.UTF8String ?: "Metal call failed");
            std::exit(2);
        }
    }
public:
    MetalRunner(NSString* function, std::initializer_list<const char*> files) {
        device = MTLCreateSystemDefaultDevice();
        require(device != nil, @"no Metal device");
        queue = [device newCommandQueue];
        require(queue != nil, @"cannot create command queue");
        std::ostringstream code;
        for (auto name : files) {
            std::ifstream input(name);
            if (!input) {
                std::fprintf(stderr, "Cannot open %s. Run from examples/metalhuman.\n", name);
                std::exit(2);
            }
            code << "\n#line 1 \"" << name << "\"\n" << input.rdbuf() << "\n";
        }
        MTLCompileOptions* options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;  // the only switch before macOS 15, and fast math is the default
#pragma clang diagnostic pop
        }
        NSError* error = nil;
        auto shader = mp::MetalCtx::strip_common_include(code.str(), "../../shaders");
        NSString* source = [NSString stringWithUTF8String:shader.c_str()];
        auto lib = [device newLibraryWithSource:source options:options error:&error];
        require(lib != nil, error.localizedDescription);
        auto fn = [lib newFunctionWithName:function];
        require(fn != nil, @"kernel missing");
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        require(pipeline != nil, error.localizedDescription);
        std::fprintf(stderr, "%s on %s\n", function.UTF8String, device.name.UTF8String);
    }

    id<MTLBuffer> buffer(size_t bytes) {
        auto buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        require(buf != nil, @"failed to allocate buffer");
        return buf;
    }
    void run(size_t count, std::initializer_list<id<MTLBuffer>> buffers) {
        @autoreleasepool {
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            size_t i = 0;
            for (auto buf : buffers) [enc setBuffer:buf offset:0 atIndex:i++];
            [enc dispatchThreads:MTLSizeMake(count,1,1)
              threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription);
        }
    }
};
