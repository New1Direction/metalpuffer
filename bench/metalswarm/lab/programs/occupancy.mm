// Throughput against register pressure. Each thread keeps LIVE float32 values and advances all of
// them in turn, so none can be dropped or recomputed. The total number of multiply-adds is fixed,
// and only the number of values alive at once changes. v = 1 - v * next stays between 0 and 1 and
// is chaotic, so one skipped round changes every answer.
//   run live=N operations=N threads=N
#include <cmath>

#include "lab_metal.h"

static id<MTLBuffer> out;
static NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *pipelines;

// The recurrence and the CPU copy in expect() must stay the same.
static NSString *source_for(long live) {
    NSMutableString *s = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"
                          "kernel void work(device float *out [[buffer(0)]], constant uint &rounds [[buffer(1)]], uint t [[thread_position_in_grid]]) {\n"];
    for (long i = 0; i < live; ++i) [s appendFormat:@"float v%ld = float((t * 7 + %ld) & 255) * 0x1p-8f;\n", i, i * 13];
    [s appendString:@"for (uint r = 0; r < rounds; ++r) {\n"];
    for (long i = 0; i < live; ++i) [s appendFormat:@"v%ld = fma(v%ld, -v%ld, 1.0f);\n", i, i, (i + 1) % live];
    [s appendString:@"}\nfloat sum = 0;\n"];
    for (long i = 0; i < live; ++i) [s appendFormat:@"sum += v%ld;\n", i];
    [s appendString:@"out[t] = sum;\n}\n"];
    return s;
}

static float expect(long live, uint32_t rounds, uint32_t t) {
    float v[256], sum = 0;
    for (long i = 0; i < live; ++i) v[i] = (float)((t * 7 + (uint32_t)i * 13) & 255) * 0x1p-8f;
    for (uint32_t r = 0; r < rounds; ++r)
        for (long i = 0; i < live; ++i) v[i] = std::fma(v[i], -v[(i + 1) % live], 1.0f);
    for (long i = 0; i < live; ++i) sum += v[i];
    return sum;
}

static int run(const char *args, char *reply, size_t cap) {
    @autoreleasepool {
        const long live = lab_long(args, "live", 8), operations = lab_long(args, "operations", 1 << 14), threads = lab_long(args, "threads", 1 << 16);
        if (live < 2 || live > 256 || operations % live || (NSUInteger)threads * 4 > out.length) return 1;
        id<MTLComputePipelineState> p = pipelines[@(live)];
        if (!p) pipelines[@(live)] = p = pipeline(compile(source_for(live)), @"work");
        const uint32_t rounds = (uint32_t)(operations / live);
        const NSUInteger width = p.threadExecutionWidth;
        // The same threadgroup size for every arm, small enough for the heaviest one.
        const NSUInteger group = (NSUInteger)lab_long(args, "group", (long)width);
        if (group > p.maxTotalThreadsPerThreadgroup || (NSUInteger)threads % group) return 1;
        memset(out.contents, 0xff, (size_t)threads * 4);
        id<MTLCommandBuffer> c = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:&rounds length:sizeof rounds atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)threads / group, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        [e endEncoding];
        [c commit];
        if (!finished(c)) return 1;
        const float *x = (const float *)out.contents;
        for (long t = 0; t < threads; ++t)
            if (!std::isfinite(x[t])) return fputs("a thread wrote nothing\n", stderr), 1;
        for (long i = 0; i < 16; ++i) {
            const uint32_t t = (uint32_t)(i * (threads / 16) + i);  // the offset gives each its own inputs
            if (x[t] != expect(live, rounds, t)) return fprintf(stderr, "thread %u is wrong\n", t), 1;
        }
        snprintf(reply, cap, "{\"work\": %ld, \"gpu_ns\": %ld, \"max_threads\": %lu, \"width\": %lu}", operations * threads, gpu_ns(c),
                 (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)width);
        return 0;
    }
}

int main() {
    @autoreleasepool {
        open_device();
        out = [device newBufferWithLength:1 << 24 options:MTLResourceStorageModeShared];
        pipelines = [NSMutableDictionary new];
        return lab_serve(facts().c_str(), run);
    }
}
