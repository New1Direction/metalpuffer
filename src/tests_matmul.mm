// The fixed-loop matrix kernels (shaders/matmul.metal) against the originals in puffernet.metal: every byte the same,
// for full tiles, partial tiles, inner sizes that are not a multiple of 32, and every mode the networks use.
#include "test_util.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mp {
namespace {

using half_t = _Float16;

struct Shape { uint32_t rows, cols, inner; };
constexpr Shape SHAPES[] = {{64u, 64u, 32u}, {8192u, 384u, 128u}, {200u, 128u, 136u}, {72u, 100u, 40u}, {130u, 68u, 8u}, {68u, 64u, 200u}};

id<MTLBuffer> random_buffer(const MetalCtx& ctx, size_t count, bool is_half, uint64_t seed) {
    id<MTLBuffer> buf = [ctx.device newBufferWithLength:count * (is_half ? 2u : 4u) options:MTLResourceStorageModeShared];
    Pcg32 rng;
    pcg32_seed(&rng, seed, 11u);
    for (size_t i = 0; i < count; ++i) {
        const float v = pcg32_uniform(&rng) * 2.0f - 1.0f;
        if (is_half) static_cast<half_t*>(buf.contents)[i] = static_cast<half_t>(v);
        else         static_cast<float*>(buf.contents)[i]  = v;
    }
    return buf;
}

// Runs `kernel` with the inputs in slots 0.. and fresh outputs after them, and returns the bytes of the outputs.
struct Output { uint32_t slot; size_t bytes; };
std::vector<char> run(const MetalCtx& ctx, const std::string& kernel, const std::vector<std::pair<uint32_t, id<MTLBuffer>>>& in,
                      const std::vector<Output>& out, const void* params, size_t params_size, uint32_t params_slot, MTLSize groups) {
    std::vector<char> bytes;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLComputePipelineState> pso = ctx.pso(kernel.c_str());
        [enc setComputePipelineState:pso];
        for (const auto& [slot, buf] : in) [enc setBuffer:buf offset:0 atIndex:slot];
        std::vector<id<MTLBuffer>> results;
        for (const Output& o : out) {
            id<MTLBuffer> buf = [ctx.device newBufferWithLength:o.bytes options:MTLResourceStorageModeShared];
            std::memset(buf.contents, 0x2a, o.bytes);   // the same start for both kernels, and a value accum_dw can add to
            [enc setBuffer:buf offset:0 atIndex:o.slot];
            results.push_back(buf);
        }
        [enc setBytes:params length:params_size atIndex:params_slot];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return {};
        for (size_t i = 0; i < out.size(); ++i) {
            const char* from = static_cast<const char*>(results[i].contents);
            bytes.insert(bytes.end(), from, from + out[i].bytes);
        }
    }
    return bytes;
}

}  // namespace

bool test_matmul_fixed(const MetalCtx& ctx) {
    uint32_t checked = 0u, wrong = 0u;
    const auto compare = [&](const char* original, const char* fixed, const auto&... rest) {
        const std::vector<char> a = run(ctx, original, rest...), b = run(ctx, fixed, rest...);
        ++checked;
        if (a.empty() || a != b) { ++wrong; std::printf("  algo_matmul_fixed: %s differs (case %u)\n", fixed, checked); }
    };
    for (const Shape& s : SHAPES) {
        const uint32_t M = s.rows, N = s.cols, K = s.inner;
        id<MTLBuffer> a = random_buffer(ctx, size_t(M) * K, true, 1u), w = random_buffer(ctx, size_t(N) * K, true, 2u);
        id<MTLBuffer> bias = random_buffer(ctx, std::max(M, N), false, 3u);
        const MTLSize forward = MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1u);
        const size_t out_bytes = size_t(M) * N * 2u;
        for (const uint32_t flag : {0u, 1u}) {
            const SgmLinearParams lp{M, N, K, flag};
            compare("sgm_64x64_linear_f16", "sgm_64x64_linear_fixed_f16", std::vector<std::pair<uint32_t, id<MTLBuffer>>>{{0u, a}, {1u, w}, {2u, bias}},
                    std::vector<Output>{{3u, out_bytes}}, static_cast<const void*>(&lp), sizeof(lp), 4u, forward);
            const SgmGemmParams gp{M, N, K, flag};
            compare("sgm_64x64_bias_silu_f16", "sgm_64x64_bias_silu_fixed_f16", std::vector<std::pair<uint32_t, id<MTLBuffer>>>{{0u, a}, {1u, w}, {2u, bias}},
                    std::vector<Output>{{3u, out_bytes}, {4u, out_bytes}}, static_cast<const void*>(&gp), sizeof(gp), 5u, forward);
        }
        // Backward to the inputs: dY is M x K, the weights are K x N.
        id<MTLBuffer> acc = random_buffer(ctx, size_t(M) * N, true, 4u), pre = random_buffer(ctx, size_t(M) * N, true, 5u);
        for (uint32_t mode = 0u; mode < 4u; ++mode) {
            const SgmDxParams dp{M, N, K, K, mode, 0u};
            compare("sgm_64x64_dx_f16", "sgm_64x64_dx_fixed_f16",
                    std::vector<std::pair<uint32_t, id<MTLBuffer>>>{{0u, a}, {1u, w}, {2u, acc}, {3u, pre}, {4u, bias}},
                    std::vector<Output>{{5u, out_bytes}}, static_cast<const void*>(&dp), sizeof(dp), 6u, forward);
        }
        // Weight gradient: the weights are cols x inner here, summed over `rows` samples.
        id<MTLBuffer> dy = random_buffer(ctx, size_t(M) * N, true, 6u);
        const uint32_t tiles = (M + 31u) / 32u;
        for (const uint32_t split : {1u, std::min(5u, tiles)}) {
            for (const uint32_t accumulate : {0u, 1u}) {
                const SgmDwParams wp{N, K, M, N, split, 1u, 1.0f / 4096.0f, accumulate};
                compare("sgm_64x64_dw_db_f16", "sgm_64x64_dw_db_fixed_f16", std::vector<std::pair<uint32_t, id<MTLBuffer>>>{{0u, dy}, {1u, a}},
                        std::vector<Output>{{2u, size_t(N) * K * 4u * split}, {3u, size_t(N) * 4u * split}}, static_cast<const void*>(&wp), sizeof(wp), 4u,
                        MTLSizeMake((K + 63u) / 64u, (N + 63u) / 64u, split));
            }
        }
    }
    char detail[120];
    std::snprintf(detail, sizeof(detail), "%u of %u kernel and shape cases byte-identical to the original loops", checked - wrong, checked);
    return report("algo_matmul_fixed", wrong == 0u, detail);
}

}  // namespace mp
