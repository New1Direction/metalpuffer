// The GPU, the Neural Engine and the CPU matrix unit, one after another or at once.
//   run mode=serial|together gpu=N ane=N sme=N
// Each N is a count of work units. A unit counts only if its answer matches the one computed at
// startup, so work is measured and not assumed. The Neural Engine is reached through Core ML alone,
// and startup reports where Core ML says each layer will run. If that is not the Neural Engine, the
// `ane` figures describe whatever ran instead and must not be called ANE results.
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>

#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

#include "lab_metal.h"

static NSString *const source = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void burn(device float *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    float4 v = float4((t * 7) & 255, (t * 11 + 5) & 255, (t * 13 + 9) & 255, (t * 17 + 3) & 255) * 0x1p-8f;
    for (uint i = 0; i < 4096; ++i) v = fma(v, -v.yzwx, float4(1.0f));
    out[t] = v.x + v.y + v.z + v.w;
}
)";

enum { THREADS = 1 << 18, SIDE = 512 };
static id<MTLComputePipelineState> burn;
static id<MTLBuffer> burnt;
static float gpu_answer[64];
static MLModel *model;
static MLMultiArray *input;
static std::vector<float> ane_answer;
static std::vector<float> A, B, C, cpu_answer;
static long placed, layers;

static bool gpu_unit(bool first) {
    id<MTLCommandBuffer> c = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
    [e setComputePipelineState:burn];
    [e setBuffer:burnt offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(THREADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(burn.threadExecutionWidth, 1, 1)];
    [e endEncoding];
    [c commit];
    if (!finished(c)) return false;
    const float *x = (const float *)burnt.contents;
    bool same = true;
    for (int i = 0; i < 64; ++i) {
        const float v = x[i * (THREADS / 64) + i];
        if (first) gpu_answer[i] = v;
        same = same && std::isfinite(v) && v == gpu_answer[i];
    }
    memset(burnt.contents, 0xff, burnt.length);
    return same;
}

static bool ane_unit(bool first) {
    NSError *error = nil;
    MLDictionaryFeatureProvider *in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : [MLFeatureValue featureValueWithMultiArray:input]} error:&error];
    id<MLFeatureProvider> out = in ? [model predictionFromFeatures:in error:&error] : nil;
    MLMultiArray *y = [out featureValueForName:@"y"].multiArrayValue;
    if (!y) return fprintf(stderr, "prediction failed: %s\n", error.localizedDescription.UTF8String), false;
    if (first) ane_answer.assign(64, 0);
    const NSInteger step = y.count / 64;
    for (int i = 0; i < 64; ++i) {
        const float v = y[i * step].floatValue;
        if (first) ane_answer[(size_t)i] = v;
        if (!std::isfinite(v) || std::fabs(v - ane_answer[(size_t)i]) > 1e-3f * std::fabs(ane_answer[(size_t)i]) + 1e-4f) return false;
    }
    return true;
}

static bool sme_unit(bool first) {
    std::fill(C.begin(), C.end(), NAN);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, SIDE, SIDE, SIDE, 1, A.data(), SIDE, B.data(), SIDE, 0, C.data(), SIDE);
    if (first) cpu_answer = C;
    return !memcmp(C.data(), cpu_answer.data(), C.size() * sizeof(float));
}

static void repeat(bool (*unit)(bool), long n, std::atomic<long> *done) {
    for (long i = 0; i < n; ++i)
        @autoreleasepool {
            if (unit(false)) ++*done;
        }
}

static int run(const char *args, char *reply, size_t cap) {
    const long n[3] = {lab_long(args, "gpu", 0), lab_long(args, "ane", 0), lab_long(args, "sme", 0)};
    bool (*const unit[3])(bool) = {gpu_unit, ane_unit, sme_unit};
    std::atomic<long> done[3] = {};
    if (lab_is(args, "mode", "together")) {
        std::vector<std::thread> threads;
        for (int i = 0; i < 3; ++i)
            if (n[i]) threads.emplace_back(repeat, unit[i], n[i], &done[i]);
        for (std::thread &t : threads) t.join();
    } else if (lab_is(args, "mode", "serial")) {
        for (int i = 0; i < 3; ++i) repeat(unit[i], n[i], &done[i]);
    } else {
        return 1;
    }
    snprintf(reply, cap, "{\"work\": %ld, \"gpu\": %ld, \"ane\": %ld, \"sme\": %ld}", done[0] + done[1] + done[2], done[0].load(), done[1].load(), done[2].load());
    return 0;
}

// Where Core ML intends to run each layer. Public since macOS 14.4.
static void placement(NSURL *compiled, MLModelConfiguration *configuration) {
    if (@available(macOS 14.4, *)) {
        dispatch_semaphore_t ready = dispatch_semaphore_create(0);
        [MLComputePlan loadContentsOfURL:compiled
                           configuration:configuration
                       completionHandler:^(MLComputePlan *plan, NSError *error) {
                         (void)error;
                         for (MLModelStructureNeuralNetworkLayer *layer in plan.modelStructure.neuralNetwork.layers) {
                             ++layers;
                             id<MLComputeDeviceProtocol> d = [plan computeDeviceUsageForNeuralNetworkLayer:layer].preferredComputeDevice;
                             placed += [(NSObject *)d isKindOfClass:MLNeuralEngineComputeDevice.class];
                         }
                         dispatch_semaphore_signal(ready);
                       }];
        dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 30 * (int64_t)NSEC_PER_SEC));
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) die(@"usage: concurrent MODEL.mlmodel");
        open_device();
        burn = pipeline(compile(source), @"burn");
        burnt = [device newBufferWithLength:THREADS * 4 options:MTLResourceStorageModeShared];

        NSError *error = nil;
        NSURL *compiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        if (!compiled) die(error.localizedDescription);
        MLModelConfiguration *configuration = [MLModelConfiguration new];
        configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        model = [MLModel modelWithContentsOfURL:compiled configuration:configuration error:&error];
        if (!model) die(error.localizedDescription);
        placement(compiled, configuration);
        NSArray<NSNumber *> *shape = model.modelDescription.inputDescriptionsByName[@"x"].multiArrayConstraint.shape;
        input = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:&error];
        if (!input) die(error.localizedDescription);
        for (NSInteger i = 0; i < input.count; ++i) input[i] = @((float)(i % 251) / 251);

        A.resize(SIDE * SIDE), B.resize(SIDE * SIDE), C.resize(SIDE * SIDE);
        for (size_t i = 0; i < A.size(); ++i) A[i] = (float)(i % 257) / 257, B[i] = (float)(i % 263) / 263;
        if (!gpu_unit(true) || !ane_unit(true) || !sme_unit(true)) die(@"a first unit failed");
        char s[640];
        snprintf(s, sizeof s, "{\"device\": \"%s\", \"ane_layers\": %ld, \"layers\": %ld}", device.name.UTF8String, placed, layers);
        return lab_serve(s, run);
    }
}
