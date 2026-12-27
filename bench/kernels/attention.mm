// Compare both production FP16 attention kernels to a scalar FP64 softmax.
// See bench/kernels/README.md for the build and run commands.
#include "../../src/metal_ctx.hpp"

#include <cmath>
#include <limits>

namespace {

using Half = _Float16;

// Read the rounded input values exactly as stored, then do all arithmetic in double precision.
std::vector<double> reference(const EntityParams& p, const Half* qkv, const float* bias, const uint8_t* mask) {
    const uint32_t k = p.max_entities, width = p.embed_dim, dim = p.head_dim;
    std::vector<double> out(p.N * k * width, 0.0);
    std::vector<double> scores(k);
    for (uint32_t n = 0; n < p.N; ++n) {
        for (uint32_t h = 0; h < p.num_heads; ++h) {
            const auto at = [&](uint32_t slot, uint32_t part, uint32_t d) {
                const uint32_t col = part * width + h * dim + d;
                return double(qkv[(n * k + slot) * 3u * width + col]) + double(bias[col]);
            };
            for (uint32_t i = 0; i < k; ++i) {
                if (!mask[n * k + i]) continue;
                double top = -std::numeric_limits<double>::infinity();
                for (uint32_t j = 0; j < k; ++j) {
                    if (!mask[n * k + j]) continue;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < dim; ++d) dot += at(i, 0, d) * at(j, 1, d);
                    scores[j] = dot * p.inv_sqrt_dh;
                    top = std::max(top, scores[j]);
                }
                double sum = 0.0;
                double* row = out.data() + (n * k + i) * width + h * dim;
                for (uint32_t j = 0; j < k; ++j) {
                    if (!mask[n * k + j]) continue;
                    const double weight = std::exp(scores[j] - top);
                    sum += weight;
                    for (uint32_t d = 0; d < dim; ++d) row[d] += weight * at(j, 2, d);
                }
                for (uint32_t d = 0; d < dim; ++d) row[d] /= sum;
            }
        }
    }
    return out;
}

bool check(const mp::MetalCtx& ctx, uint32_t k, uint32_t dim, double& worst) {
    // An odd batch leaves a partial threadgroup in the final dispatch.
    constexpr uint32_t n = 9, heads = 4;
    const uint32_t width = heads * dim, count = n * k * width;
    const EntityParams p{n, 8, 8, k, 8, 8, width, heads, dim, 8 + k * 8, 8 + 2 * width,
                         1.0f / std::sqrt(float(dim))};
    mp::Arena arena;
    mp::Tensor qkv, bias, mask, output;
    arena.reg(qkv, {3 * count}, sizeof(Half));
    arena.reg(bias, {3 * width});
    arena.reg(mask, {n * k}, sizeof(uint8_t));
    arena.reg(output, {count}, sizeof(Half));
    arena.finalize(ctx.device, "check_attention");

    Pcg32 rng;
    pcg32_seed(&rng, 20261225ULL + k, dim);
    for (uint32_t i = 0; i < 3 * count; ++i) qkv.ptr<Half>()[i] = 2.0f * pcg32_uniform(&rng) - 1.0f;
    for (uint32_t i = 0; i < 3 * width; ++i) bias.host_ptr[i] = 0.4f * pcg32_uniform(&rng) - 0.2f;
    // The first sample is empty, the second full, the third has just the last slot.
    auto* used = mask.u8_ptr();
    std::fill_n(used, k, 0);
    std::fill_n(used + k, k, 1);
    std::fill_n(used + 2 * k, k, 0);
    used[3 * k - 1] = 1;
    for (uint32_t i = 3 * k; i < n * k; ++i) used[i] = pcg32_uniform(&rng) < 0.45f;
    const auto want = reference(p, qkv.ptr<Half>(), bias.host_ptr, used);
    for (const char* name : {"entity_self_attn_fwd_f16", "entity_self_attn_fwd_f16_mma"}) {
        // An unwritten row must fail, even when its expected value is zero.
        Half* got = output.ptr<Half>();
        std::fill_n(got, count, static_cast<Half>(std::numeric_limits<float>::quiet_NaN()));
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setBuffer:qkv.buf offset:qkv.offset_bytes atIndex:0];
        [enc setBuffer:bias.buf offset:bias.offset_bytes atIndex:1];
        [enc setBuffer:mask.buf offset:mask.offset_bytes atIndex:2];
        [enc setBuffer:output.buf offset:output.offset_bytes atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        mp::dispatch_groups(enc, ctx.pso(name), (n * heads + 7) / 8, 256);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "%s failed on K=%u dim=%u, %s\n", name, k, dim,
                         cmd.error ? cmd.error.localizedDescription.UTF8String : "no completed command buffer");
            return false;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const double error = std::fabs(double(got[i]) - want[i]);
            const double limit = used[i / width] ? 2e-3 : 0.0;
            if (!std::isfinite(error) || error > limit) {
                std::fprintf(stderr, "%s K=%u dim=%u index=%u, got %.8g, expected %.8g\n",
                             name, k, dim, i, double(got[i]), want[i]);
                return false;
            }
            worst = std::max(worst, error);
        }
    }
    return true;
}

}  // namespace

int main() {
    @autoreleasepool {
        mp::MetalCtx ctx;
        if (!ctx.init()) return 1;
        double worst = 0.0;
        for (uint32_t dim : {8u, 16u, 32u}) {
            for (uint32_t k = 1; k <= MAX_ENTITIES; ++k) {
                @autoreleasepool {
                    if (!check(ctx, k, dim, worst)) return 1;
                }
            }
        }
        std::printf("PASS  row and matrix attention, K=1..%u, head sizes 8/16/32, max absolute error %.3g\n",
                    MAX_ENTITIES, worst);
        return 0;
    }
}
