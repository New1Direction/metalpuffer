// What it costs to hand work to the GPU. Every dispatch adds one to each element of a buffer, and
// each depends on the one before, so the final sum is the work that really happened.
//   run mode=M dispatches=N threads=N
//   wait        one command buffer per dispatch, waiting for each
//   event       the same, but the CPU spins on a shared event instead of waiting
//   queued      one command buffer per dispatch, waiting only for the last
//   encoders    one command buffer, one encoder per dispatch
//   serial      one command buffer and encoder, Metal orders the dispatches
//   concurrent  one concurrent encoder with a barrier after each dispatch
//   indirect    serial, with the grid size read from a buffer
//   commands    all dispatches replayed from one indirect command buffer
#include "lab_metal.h"

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void add_one(device uint *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1; }
)";

static id<MTLComputePipelineState> step_pipeline, replay_pipeline;
static id<MTLBuffer> data, grid;
static id<MTLSharedEvent> event;
static id<MTLIndirectCommandBuffer> commands;
static long commands_for[2];

static void encode(id<MTLComputeCommandEncoder> e, NSUInteger groups, NSUInteger width, bool indirect) {
    if (indirect) [e dispatchThreadgroupsWithIndirectBuffer:grid indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    else [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

static id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> c, MTLDispatchType type) {
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:type];
    [e setComputePipelineState:step_pipeline];
    [e setBuffer:data offset:0 atIndex:0];
    return e;
}

static void record(long dispatches, NSUInteger groups, NSUInteger width) {
    if (commands_for[0] == dispatches && commands_for[1] == (long)groups) return;
    MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    d.inheritBuffers = NO;
    d.inheritPipelineState = NO;
    d.maxKernelBufferBindCount = 1;
    commands = [device newIndirectCommandBufferWithDescriptor:d maxCommandCount:(NSUInteger)dispatches options:MTLResourceStorageModeShared];
    if (!commands) die(@"no indirect command buffer");
    for (long i = 0; i < dispatches; ++i) {
        id<MTLIndirectComputeCommand> c = [commands indirectComputeCommandAtIndex:(NSUInteger)i];
        [c setComputePipelineState:replay_pipeline];
        [c setKernelBuffer:data offset:0 atIndex:0];
        [c setBarrier];
        [c concurrentDispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }
    commands_for[0] = dispatches, commands_for[1] = (long)groups;
}

static int run(const char *args, char *reply, size_t cap) {
    @autoreleasepool {
        const long n = lab_long(args, "dispatches", 64), threads = lab_long(args, "threads", 1024);
        const NSUInteger width = step_pipeline.threadExecutionWidth, groups = (NSUInteger)threads / width;
        if (threads % (long)width || (NSUInteger)threads * 4 > data.length) return 1;
        memset(data.contents, 0, (size_t)threads * 4);
        const uint32_t size[3] = {(uint32_t)groups, 1, 1};
        memcpy(grid.contents, size, sizeof size);
        long busy = 0;
        const bool wait = lab_is(args, "mode", "wait"), spin = lab_is(args, "mode", "event"), queued = lab_is(args, "mode", "queued");
        if (wait || spin || queued) {
            NSMutableArray<id<MTLCommandBuffer>> *sent = [NSMutableArray new];
            const uint64_t start = event.signaledValue;
            for (long i = 0; i < n; ++i) {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = begin(c, MTLDispatchTypeSerial);
                encode(e, groups, width, false);
                [e endEncoding];
                if (spin) [c encodeSignalEvent:event value:start + (uint64_t)i + 1];
                [c commit];
                [sent addObject:c];
                if (wait && !finished(c)) return 1;
                if (spin) while (event.signaledValue < start + (uint64_t)i + 1) if (c.status == MTLCommandBufferStatusError) return 1;
            }
            for (id<MTLCommandBuffer> c in sent) {
                if (!finished(c)) return 1;
                busy += gpu_ns(c);
            }
        } else {
            id<MTLCommandBuffer> c = [queue commandBuffer];
            if (lab_is(args, "mode", "encoders")) {
                for (long i = 0; i < n; ++i) {
                    id<MTLComputeCommandEncoder> e = begin(c, MTLDispatchTypeSerial);
                    encode(e, groups, width, false);
                    [e endEncoding];
                }
            } else if (lab_is(args, "mode", "commands")) {
                record(n, groups, width);
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                [e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e executeCommandsInBuffer:commands withRange:NSMakeRange(0, (NSUInteger)n)];
                [e endEncoding];
            } else {
                const bool concurrent = lab_is(args, "mode", "concurrent"), indirect = lab_is(args, "mode", "indirect");
                if (!concurrent && !indirect && !lab_is(args, "mode", "serial")) return 1;
                id<MTLComputeCommandEncoder> e = begin(c, concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial);
                for (long i = 0; i < n; ++i) {
                    encode(e, groups, width, indirect);
                    if (concurrent) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [e endEncoding];
            }
            [c commit];
            if (!finished(c)) return 1;
            busy = gpu_ns(c);
        }
        const uint32_t *x = (const uint32_t *)data.contents;
        long work = 0;
        for (long i = 0; i < threads; ++i) work += x[i];
        snprintf(reply, cap, "{\"work\": %ld, \"gpu_ns\": %ld}", work, busy);
        return 0;
    }
}

int main() {
    @autoreleasepool {
        open_device();
        id<MTLLibrary> library = compile(source);
        step_pipeline = pipeline(library, @"add_one");
        replay_pipeline = pipeline(library, @"add_one", true);
        data = [device newBufferWithLength:1 << 22 options:MTLResourceStorageModeShared];
        grid = [device newBufferWithLength:12 options:MTLResourceStorageModeShared];
        event = [device newSharedEvent];
        return lab_serve(facts().c_str(), run);
    }
}
