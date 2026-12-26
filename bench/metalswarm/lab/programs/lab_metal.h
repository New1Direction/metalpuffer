// Shared by the Metal programs: device, queue, run-time compilation, and one way to fail.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <string>

#include "lab_host.h"

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

[[noreturn]] static void die(NSString *why) {
    fprintf(stderr, "%s\n", why.UTF8String);
    exit(2);
}

static void open_device() {
    device = MTLCreateSystemDefaultDevice();
    if (!device) die(@"no Metal device");
    queue = [device newCommandQueue];
}

static id<MTLLibrary> compile(NSString *source) {
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion3_0;
    if (@available(macOS 15.0, *)) o.mathMode = MTLMathModeSafe;
    NSError *error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:o error:&error];
    if (!library) die(error.localizedDescription);
    return library;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name, bool indirect = false) {
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.computeFunction = [library newFunctionWithName:name];
    d.supportIndirectCommandBuffers = indirect;
    NSError *error = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
    if (!p) die(error.localizedDescription);
    return p;
}

static bool finished(id<MTLCommandBuffer> c) {
    [c waitUntilCompleted];
    if (c.status == MTLCommandBufferStatusCompleted) return true;
    fprintf(stderr, "command buffer failed: %s\n", c.error.localizedDescription.UTF8String);
    return false;
}

static inline long gpu_ns(id<MTLCommandBuffer> c) { return (long)((c.GPUEndTime - c.GPUStartTime) * 1e9); }

static inline std::string facts() {
    char s[512];
    snprintf(s, sizeof s, "{\"device\": \"%s\", \"working_set_mb\": %llu, \"unified\": %s}", device.name.UTF8String,
             (unsigned long long)(device.recommendedMaxWorkingSetSize >> 20), device.hasUnifiedMemory ? "true" : "false");
    return s;
}
