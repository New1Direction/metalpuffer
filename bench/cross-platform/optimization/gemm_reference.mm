// A reference for the profile: how fast Apple's own GEMM (MetalPerformanceShaders) multiplies fp16 matrices of the
// shapes MetalPuffer's MinGRU layers use, and one large square product as the GPU's practical ceiling.
//
// Build and run (macOS, from the repository root):
//   clang++ -O2 -std=c++20 -fobjc-arc bench/cross-platform/optimization/gemm_reference.mm -o bench/cross-platform/build/gemm_reference \
//       -framework Metal -framework MetalPerformanceShaders -framework Foundation
//   bench/cross-platform/build/gemm_reference > gemm_reference.jsonl
//
// Each line is one shape: C[M x N] = op(A) * op(B), with K the inner dimension. A shape is timed as the GPU time of one
// command buffer holding `reps` products, five times after one warm-up buffer; the median is reported. The inputs are
// fp16 and so is the output, as in MetalPuffer's fp16 training passes. MPS chooses its own accumulation precision.
// Every input element is 1, so every output element must be K. A shape whose timed output is anything else has no rate.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

struct Shape {
    const char* name;
    NSUInteger  m, n, k;
    bool        transpose_left, transpose_right;
    int         reps;
    bool        fp32_result = false;  // MetalPuffer's MPS path writes weight gradients in fp32
};

constexpr int kRepeats = 5;

MPSMatrix* matrix(id<MTLDevice> device, NSUInteger rows, NSUInteger cols, bool fp32 = false) {
    const NSUInteger row_bytes = cols * (fp32 ? sizeof(float) : sizeof(uint16_t));
    id<MTLBuffer> buf = [device newBufferWithLength:rows * row_bytes options:MTLResourceStorageModePrivate];
    MPSMatrixDescriptor* desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:row_bytes
                                                                    dataType:fp32 ? MPSDataTypeFloat32
                                                                                  : MPSDataTypeFloat16];
    return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

// Fills an fp16 matrix with ones.
void fill_ones(id<MTLCommandQueue> queue, MPSMatrix* m) {
    id<MTLBuffer> ones = [queue.device newBufferWithLength:m.data.length options:MTLResourceStorageModeShared];
    std::fill_n(static_cast<__fp16*>(ones.contents), m.data.length / sizeof(__fp16), static_cast<__fp16>(1.0f));
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:ones sourceOffset:0 toBuffer:m.data destinationOffset:0 size:m.data.length];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
}

// Whether every element of m is `want`, rounded to T, the matrix's type.
template <typename T>
bool all_equal(id<MTLCommandQueue> queue, MPSMatrix* m, double want) {
    id<MTLBuffer> out = [queue.device newBufferWithLength:m.data.length options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:m.data sourceOffset:0 toBuffer:out destinationOffset:0 size:m.data.length];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    const T* v = static_cast<const T*>(out.contents);
    const T w = static_cast<T>(want);
    return cmd.status == MTLCommandBufferStatusCompleted &&
           std::all_of(v, v + m.data.length / sizeof(T), [w](T x) { return x == w; });
}

double time_once(id<MTLCommandQueue> queue, MPSMatrixMultiplication* gemm, MPSMatrix* a, MPSMatrix* b, MPSMatrix* c,
                 int reps) {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    for (int r = 0; r < reps; ++r) [gemm encodeToCommandBuffer:cmd leftMatrix:a rightMatrix:b resultMatrix:c];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "command buffer failed: %s\n", [[cmd.error localizedDescription] UTF8String]);
        std::exit(1);
    }
    return cmd.GPUEndTime - cmd.GPUStartTime;
}

}  // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "no Metal device\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        // The MinGRU layer's three products per minibatch (H hidden units, N samples): the forward projection
        // [N x H] * [H x 3H], the input gradient [N x 3H] * [3H x H], and the weight gradient [3H x N] * [N x H].
        const std::vector<Shape> shapes = {
            {"track_a_fwd", 65536, 96, 32, false, true, 200},   {"track_a_dx", 65536, 32, 96, false, false, 200},
            {"track_a_dw", 96, 32, 65536, true, false, 200},    {"defaults_fwd", 16384, 384, 128, false, true, 100},
            {"defaults_dx", 16384, 128, 384, false, false, 100}, {"defaults_dw", 384, 128, 16384, true, false, 100},
            {"tuned_fwd", 32768, 384, 128, false, true, 50},    {"tuned_dx", 32768, 128, 384, false, false, 50},
            {"tuned_dw", 384, 128, 32768, true, false, 50},     {"square_4096", 4096, 4096, 4096, false, false, 5},
            // Track A's configuration at hidden 128 (the size sweep): 65,536-sample minibatches
            {"h128_n65536_fwd", 65536, 384, 128, false, true, 25}, {"h128_n65536_dx", 65536, 128, 384, false, false, 25},
            {"h128_n65536_dw", 384, 128, 65536, true, false, 25},
            // Both sides of the 32,768-row limit, forward and input-gradient products, at hidden 32, 64, 128 and 256
            {"limit_h32_fwd_32768", 32768, 96, 32, false, true, 200},   {"limit_h32_fwd_32769", 32769, 96, 32, false, true, 200},
            {"limit_h32_dx_32768", 32768, 32, 96, false, false, 200},   {"limit_h32_dx_32769", 32769, 32, 96, false, false, 200},
            {"limit_h64_fwd_32768", 32768, 192, 64, false, true, 100},  {"limit_h64_fwd_32769", 32769, 192, 64, false, true, 100},
            {"limit_h64_dx_32768", 32768, 64, 192, false, false, 100},  {"limit_h64_dx_32769", 32769, 64, 192, false, false, 100},
            {"limit_h128_fwd_32768", 32768, 384, 128, false, true, 50}, {"limit_h128_fwd_32769", 32769, 384, 128, false, true, 50},
            {"limit_h128_dx_32768", 32768, 128, 384, false, false, 50}, {"limit_h128_dx_32769", 32769, 128, 384, false, false, 50},
            {"limit_h256_fwd_32768", 32768, 768, 256, false, true, 20}, {"limit_h256_fwd_32769", 32769, 768, 256, false, true, 20},
            {"limit_h256_dx_32768", 32768, 256, 768, false, false, 20}, {"limit_h256_dx_32769", 32769, 256, 768, false, false, 20},
            // The weight gradient as MetalPuffer's MPS path computes it, into fp32, at both minibatch sizes
            {"tuned_dw_f32", 384, 128, 32768, true, false, 50, true},
            {"h128_n65536_dw_f32", 384, 128, 65536, true, false, 25, true},
        };
        for (const Shape& s : shapes) {
            // op(A) is M x K and op(B) is K x N; a transposed operand is stored the other way round.
            MPSMatrix* a = s.transpose_left ? matrix(device, s.k, s.m) : matrix(device, s.m, s.k);
            MPSMatrix* b = s.transpose_right ? matrix(device, s.n, s.k) : matrix(device, s.k, s.n);
            MPSMatrix* c = matrix(device, s.m, s.n, s.fp32_result);
            MPSMatrixMultiplication* gemm = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                                              transposeLeft:s.transpose_left
                                                                             transposeRight:s.transpose_right
                                                                                 resultRows:s.m
                                                                              resultColumns:s.n
                                                                            interiorColumns:s.k
                                                                                      alpha:1.0
                                                                                       beta:0.0];
            fill_ones(queue, a);
            fill_ones(queue, b);
            time_once(queue, gemm, a, b, c, s.reps);  // warm-up
            std::vector<double> seconds;
            for (int i = 0; i < kRepeats; ++i) seconds.push_back(time_once(queue, gemm, a, b, c, s.reps));
            const double k = static_cast<double>(s.k);
            if (!(s.fp32_result ? all_equal<float>(queue, c, k) : all_equal<__fp16>(queue, c, k))) {
                std::fprintf(stderr, "%s: the timed product is wrong, so it has no rate\n", s.name);
                return 1;
            }
            std::sort(seconds.begin(), seconds.end());
            const double median = seconds[kRepeats / 2];
            const double flop = 2.0 * static_cast<double>(s.m) * static_cast<double>(s.n) * static_cast<double>(s.k);
            std::printf("{\"shape\":\"%s\",\"m\":%lu,\"n\":%lu,\"k\":%lu,\"result\":\"%s\",\"reps\":%d,"
                        "\"median_ms_per_product\":%.5f,\"tflops\":%.4f,\"device\":\"%s\"}\n",
                        s.name, static_cast<unsigned long>(s.m), static_cast<unsigned long>(s.n),
                        static_cast<unsigned long>(s.k), s.fp32_result ? "fp32" : "fp16", s.reps,
                        median * 1e3 / s.reps, flop * s.reps / median * 1e-12, [device.name UTF8String]);
        }
    }
    return 0;
}
