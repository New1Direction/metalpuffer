// The built-in Breakout's brick test (shaders/envs.metal, gpu_breakout_hit_brick) against the loop over all 32
// bricks that it replaced, on the GPU. Both must leave the same state, bit for bit.
#include "test_util.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace mp {

namespace {

constexpr uint32_t kThreads = 65536u, kCasesPerThread = 256u;
constexpr uint32_t kMinPicksPerBrick = 10000u, kMinOverlaps = 100000u;

struct BrickTally {
    uint32_t tested, mismatches, hits, overlaps;
    uint32_t picks[BREAKOUT_BRICKS];
};

// old_hit_brick is the original loop, copied unchanged from env_breakout_step.
constexpr const char* kTestSource = R"MSL(
struct BrickTally { atomic_uint tested, mismatches, hits, overlaps; atomic_uint picks[BREAKOUT_BRICKS]; };

static inline void old_hit_brick(thread BreakoutState& s, thread float& rew) {
    const float ball_r = 0.015f;
        if (s.ball_y - ball_r <= 0.36f && s.ball_y + ball_r >= 0.08f) {
            bool hit = false;
            for (int r = 0; r < BREAKOUT_ROWS && !hit; ++r) {
                float by0 = 0.08f + (float)r * 0.07f;
                float by1 = by0 + 0.07f;
                for (int c = 0; c < BREAKOUT_COLS; ++c) {
                    uint32_t idx = (uint32_t)(r * BREAKOUT_COLS + c);
                    if (s.bricks[idx] == 0u) continue;
                    float bx0 = 0.04f + (float)c * 0.115f;
                    float bx1 = bx0 + 0.115f;
                    float cx = fmin(fmax(s.ball_x, bx0), bx1);
                    float cy = fmin(fmax(s.ball_y, by0), by1);
                    float ddx = s.ball_x - cx;
                    float ddy = s.ball_y - cy;
                    if (ddx * ddx + ddy * ddy <= ball_r * ball_r) {
                        s.bricks[idx] = 0u;
                        s.bricks_left -= 1u;
                        rew += 1.0f;
                        s.steps_since_hit = 0u;
                        float rel_x = fabs(s.ball_x - 0.5f * (bx0 + bx1)) * 0.035f;
                        float rel_y = fabs(s.ball_y - 0.5f * (by0 + by1)) * 0.0575f;
                        if (rel_x > rel_y) s.ball_vx = -s.ball_vx;
                        else s.ball_vy = -s.ball_vy;
                        hit = true;
                        break;
                    }
                }
            }
        }
}

static inline uint32_t live_bricks_touched(thread const BreakoutState& s) {
    uint32_t n = 0u;
    for (int i = 0; i < BREAKOUT_BRICKS; ++i) {
        const float bx0 = 0.04f + (float)(i % BREAKOUT_COLS) * 0.115f, by0 = 0.08f + (float)(i / BREAKOUT_COLS) * 0.07f;
        const float dx = s.ball_x - clamp(s.ball_x, bx0, bx0 + 0.115f), dy = s.ball_y - clamp(s.ball_y, by0, by0 + 0.07f);
        n += (s.bricks[i] != 0u && dx * dx + dy * dy <= 0.015f * 0.015f) ? 1u : 0u;
    }
    return n;
}

// Half the positions are spread over the board and past its edges. The rest sit within 2e-6 of a distance at which
// the ball starts or stops touching a brick's side or corner, where a wrong candidate range would show.
static inline void place_ball(thread BreakoutState& s, uint32_t kind) {
    const float edge_x = 0.04f + (float)pcg32_bounded(&s.rng, BREAKOUT_COLS + 1u) * 0.115f;
    const float edge_y = 0.08f + (float)pcg32_bounded(&s.rng, BREAKOUT_ROWS + 1u) * 0.07f;
    const float nudge = (pcg32_uniform(&s.rng) - 0.5f) * 4e-6f, side = pcg32_bounded(&s.rng, 2u) ? 1.0f : -1.0f;
    const float turn = pcg32_uniform(&s.rng) * 6.2831853f, reach = 0.015f + nudge;
    s.ball_x = 0.015f + 0.97f * pcg32_uniform(&s.rng);
    s.ball_y = 0.06f + 0.32f * pcg32_uniform(&s.rng);
    if (kind == 1u) { s.ball_x = pcg32_uniform(&s.rng) * 1.4f - 0.2f; s.ball_y = pcg32_uniform(&s.rng) * 1.4f - 0.2f; }
    if (kind == 2u) { if (pcg32_bounded(&s.rng, 2u)) s.ball_x = edge_x + side * reach; else s.ball_y = edge_y + side * reach; }
    if (kind == 3u) { s.ball_x = edge_x + cos(turn) * reach; s.ball_y = edge_y + sin(turn) * reach; }
}

static inline void lay_bricks(thread BreakoutState& s, uint32_t kind) {
    const float density = kind == 0u ? 1.0f : kind == 1u ? 0.5f : kind == 2u ? 0.125f : pcg32_uniform(&s.rng);
    s.bricks_left = 0u;
    for (int i = 0; i < BREAKOUT_BRICKS; ++i) {
        s.bricks[i] = pcg32_uniform(&s.rng) < density ? 1u : 0u;
        s.bricks_left += s.bricks[i];
    }
}

kernel void test_brick_hits(device BrickTally& tally [[buffer(0)]], constant uint32_t& cases [[buffer(1)]],
                            uint tid [[thread_position_in_grid]]) {
    BreakoutState s = {};
    pcg32_seed(&s.rng, 20261223ULL + (uint64_t)tid * 747796405ULL, (uint64_t)tid + 1ULL);
    uint32_t mismatches = 0u, hits = 0u, overlaps = 0u;
    for (uint32_t k = 0u; k < cases; ++k) {
        place_ball(s, k & 3u);
        lay_bricks(s, (k >> 2) & 3u);
        s.ball_vx = (pcg32_uniform(&s.rng) - 0.5f) * 0.04f;
        s.ball_vy = (pcg32_uniform(&s.rng) - 0.5f) * 0.04f;
        s.steps_since_hit = 7u;
        BreakoutState a = s, b = s;
        float rew_a = 0.0f, rew_b = 0.0f;
        old_hit_brick(a, rew_a);
        gpu_breakout_hit_brick(&b, &rew_b);
        bool same = a.bricks_left == b.bricks_left && a.steps_since_hit == b.steps_since_hit &&
                    as_type<uint>(rew_a) == as_type<uint>(rew_b) &&
                    as_type<uint>(a.ball_vx) == as_type<uint>(b.ball_vx) && as_type<uint>(a.ball_vy) == as_type<uint>(b.ball_vy) &&
                    as_type<uint>(a.ball_x) == as_type<uint>(b.ball_x) && as_type<uint>(a.ball_y) == as_type<uint>(b.ball_y);
        for (int i = 0; i < BREAKOUT_BRICKS; ++i) {
            same = same && a.bricks[i] == b.bricks[i];
            if (a.bricks[i] != s.bricks[i]) atomic_fetch_add_explicit(&tally.picks[i], 1u, memory_order_relaxed);
        }
        mismatches += same ? 0u : 1u;
        hits += a.bricks_left != s.bricks_left ? 1u : 0u;
        overlaps += live_bricks_touched(s) > 1u ? 1u : 0u;
    }
    atomic_fetch_add_explicit(&tally.tested, cases, memory_order_relaxed);
    atomic_fetch_add_explicit(&tally.mismatches, mismatches, memory_order_relaxed);
    atomic_fetch_add_explicit(&tally.hits, hits, memory_order_relaxed);
    atomic_fetch_add_explicit(&tally.overlaps, overlaps, memory_order_relaxed);
}
)MSL";

// Compiled the way the trainer compiles the env kernels: common.h + envs.metal, safe math.
id<MTLComputePipelineState> build_test_kernel(const MetalCtx& ctx) {
    const std::string dir = ctx.locate_shader_dir();
    const std::string src = MetalCtx::read_text_file(dir + "/common.h") + "\n" +
                            MetalCtx::strip_common_include(MetalCtx::read_text_file(dir + "/envs.metal"), dir) + kTestSource;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    use_precise_math(opts);
    NSError* err = nil;
    id<MTLLibrary> lib = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"test_brick_hits"] : nil;
    id<MTLComputePipelineState> pso = fn ? [ctx.device newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) std::printf("  test kernel did not build: %s\n", err ? [[err localizedDescription] UTF8String] : "(unknown)");
    return pso;
}

} // namespace

int run_brick_tests(const MetalCtx& ctx) {
    std::printf("Breakout brick test against the full 32-brick loop (GPU)\n");
    id<MTLComputePipelineState> pso = build_test_kernel(ctx);
    if (!pso) return report("brick_hits", false, "no kernel") ? 0 : 1;

    id<MTLBuffer> buf = [ctx.device newBufferWithLength:sizeof(BrickTally) options:MTLResourceStorageModeShared];
    if (!buf) return report("brick_hits", false, "could not allocate tally") ? 0 : 1;
    std::memset(buf.contents, 0, sizeof(BrickTally));
    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&kCasesPerThread length:sizeof(kCasesPerThread) atIndex:1];
    dispatch_1d(enc, pso, kThreads);
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        report("brick_hits", false, cmd.error ? cmd.error.localizedDescription.UTF8String : "GPU command failed");
        return 1;
    }

    const BrickTally& t = *static_cast<const BrickTally*>(buf.contents);
    uint32_t fewest = t.picks[0];
    for (uint32_t n : t.picks) fewest = n < fewest ? n : fewest;
    char detail[200];
    std::snprintf(detail, sizeof(detail), "%u of %u cases completed", t.tested, kThreads * kCasesPerThread);
    const bool complete = report("completed_cases", t.tested == kThreads * kCasesPerThread, detail);
    std::snprintf(detail, sizeof(detail), "%u of %u cases differ; %u hits, %u with several bricks touched", t.mismatches,
                  t.tested, t.hits, t.overlaps);
    const bool same = report("same_brick_and_state", t.mismatches == 0u, detail);
    std::snprintf(detail, sizeof(detail), "every brick picked at least %u times", fewest);
    const bool covered = report("cases_cover_the_wall", fewest >= kMinPicksPerBrick && t.overlaps >= kMinOverlaps, detail);
    return complete && same && covered ? 0 : 1;
}

} // namespace mp
