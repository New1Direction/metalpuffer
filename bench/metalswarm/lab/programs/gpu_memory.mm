// GPU memory traffic by working set, and what residency is worth on first touch.
//   run bytes=N passes=N op=read|copy fresh=0|1 residency=0|1
// fresh=1 allocates the buffer inside the clock. residency=1 also adds it to a residency set first.
#include "lab_metal.h"

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
// One thread moves 256 bytes, 16 vectors of 16. Neighboring threads touch neighboring vectors, so a
// SIMD group fills whole cache lines, and even 256 KiB gives every core several threadgroups.
kernel void read_sum(device const uint4 *x [[buffer(0)]], device uint *sum [[buffer(1)]], uint t [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    uint4 s = 0;
    for (uint i = 0; i < 16; ++i) s += x[i * n + t];
    sum[t] += s.x + s.y + s.z + s.w;
}
kernel void copy_all(device const uint4 *x [[buffer(0)]], device uint4 *y [[buffer(1)]], uint t [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    for (uint i = 0; i < 16; ++i) y[i * n + t] = x[i * n + t];
}
)";

static id<MTLComputePipelineState> read_pipeline, copy_pipeline;
static id<MTLBuffer> from, to;

static id<MTLBuffer> filled(NSUInteger bytes) {
    id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) return nil;
    uint32_t *x = (uint32_t *)b.contents;
    for (NSUInteger i = 0; i < bytes / 4; ++i) x[i] = (uint32_t)i;
    return b;
}

static int run(const char *args, char *reply, size_t cap) {
    @autoreleasepool {
        const NSUInteger bytes = (NSUInteger)lab_long(args, "bytes", 1 << 20), threads = bytes / 256;
        const long passes = lab_long(args, "passes", 1);
        const bool copy = lab_is(args, "op", "copy"), fresh = lab_long(args, "fresh", 0), residency = lab_long(args, "residency", 0);
        if (bytes % 8192 || bytes > device.maxBufferLength) return 1;
        if (fresh || from.length != bytes) from = filled(bytes);
        const NSUInteger need = copy ? bytes : threads * 4;
        if (fresh || to.length != need) to = [device newBufferWithLength:need options:MTLResourceStorageModeShared];
        if (!from || !to) return 1;
        // Reads add up over the passes, so each one is proved. A copy proves its last pass only.
        if (copy ? !fresh : true) memset(to.contents, copy ? 0xff : 0, need);
        id<MTLCommandBuffer> c = [queue commandBuffer];
        if (residency) {
            if (@available(macOS 15.0, *)) {
                NSError *error = nil;
                id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
                if (!set) return 1;
                [set addAllocation:from];
                [set addAllocation:to];
                [set commit];
                [set requestResidency];
                [c useResidencySet:set];
            } else {
                return 1;
            }
        }
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:copy ? copy_pipeline : read_pipeline];
        [e setBuffer:from offset:0 atIndex:0];
        [e setBuffer:to offset:0 atIndex:1];
        const NSUInteger width = read_pipeline.threadExecutionWidth;
        for (long p = 0; p < passes; ++p) [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [e endEncoding];
        [c commit];
        if (!finished(c)) return 1;
        const uint32_t *y = (const uint32_t *)to.contents;
        uint32_t sum = 0, want = 0;
        for (NSUInteger i = 0; i < need / 4; ++i) sum += y[i];
        const uint64_t n = bytes / 4;
        want = (uint32_t)(n * (n - 1) / 2) * (uint32_t)(copy ? 1 : passes);
        if (sum != want) return fprintf(stderr, "checksum %u, expected %u\n", sum, want), 1;
        snprintf(reply, cap, "{\"work\": %lu, \"gpu_ns\": %ld}", (unsigned long)bytes * (unsigned long)passes, gpu_ns(c));
        return 0;
    }
}

int main() {
    @autoreleasepool {
        open_device();
        id<MTLLibrary> library = compile(source);
        read_pipeline = pipeline(library, @"read_sum");
        copy_pipeline = pipeline(library, @"copy_all");
        return lab_serve(facts().c_str(), run);
    }
}
