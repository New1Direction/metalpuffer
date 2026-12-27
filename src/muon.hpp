#pragma once
// Muon for PufferNet's weight matrices, as PufferLib 5.0's muon_step (bench/v2/PLAN.md, Task 4): a global L2 clip,
// Nesterov momentum, then each matrix's update orthogonalised by five Newton-Schulz steps. Every parameter outside
// the matrices takes the AdamW step. The kernels are in shaders/opt.metal, and in shaders/muon_split.metal for networks
// with several large matrices.
#include "metal_ctx.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mp {

// One optimizer step's rates: Muon's for the matrices, AdamW's for every other parameter.
struct MuonStepArgs {
    float       muon_lr;
    float       momentum;
    AdamWParams adamw;
};

// Expand contiguous COUNTxGAIN groups without allocating from untrusted counts.
// The plain encoder has one column per input, excluding row padding.
inline bool parse_muon_gains(const std::string& spec, uint32_t inputs, std::vector<float>* out) {
    out->clear();
    if (spec.empty()) return true;
    const char* p = spec.c_str();
    const char* end = p + spec.size();
    std::vector<float> gains;
    while (p < end) {
        uint32_t count = 0;
        const auto part = std::from_chars(p, end, count);
        if (part.ec != std::errc{} || !count || count > inputs - gains.size() ||
            part.ptr == end || *part.ptr != 'x') return false;
        p = part.ptr + 1;
        if (p == end || ((*p < '0' || *p > '9') && *p != '.')) return false;
        char* next = nullptr;
        const float value = std::strtof(p, &next);
        if (!(value > 0.0f && value <= 4096.0f)) return false;
        gains.insert(gains.end(), count, value);
        if (next == end) break;
        if (*next != ',' || next + 1 == end) return false;
        p = next + 1;
    }
    if (gains.size() != inputs) return false;
    gains.swap(*out);
    return true;
}

struct MuonOpt {
    static constexpr uint32_t kThreads = 256u;  // muon_step runs one threadgroup of this size per matrix
    Arena    arena;
    Tensor   mats_t, mask_t, scratch_t, gains_t;
    uint32_t num_mats = 0;
    // With two or more matrices whose short side is over kLargeSide, every matrix over kSplitSide is cut into blocks for
    // all GPU cores (same bits; MP_MUON_SPLIT=0 turns it off). `small_t` and `large_t` divide the table in two, and the
    // job lists name each threadgroup's block.
    static constexpr uint32_t kLargeSide = 64u, kSplitSide = 32u;
    static constexpr uint32_t kAdamParams = 16384u;  // parameters for one AdamW threadgroup, with 2 to 8 of them
    Tensor   small_t, large_t, square_jobs, panel_jobs, weight_jobs;

    // The table with each matrix's 8x8-padded scratch regions assigned; `scratch_floats` gets their total size.
    static std::vector<MuonMat> with_scratch(const std::vector<MuonMat>& geometry, uint32_t* scratch_floats) {
        std::vector<MuonMat> mats;
        uint32_t next = 0u;
        for (const MuonMat& g : geometry) {
            const uint32_t n     = std::min(g.rows, g.cols);
            const uint32_t mc    = std::max(g.rows, g.cols);
            const uint32_t n_pad = (n + 7u) & ~7u;
            const uint32_t m_pad = (mc + 7u) & ~7u;
            MuonMat m = g;
            m.x_off = next;
            m.a_off = m.x_off + 2u * n_pad * m_pad;
            m.m_off = m.a_off + n_pad * n_pad;
            next    = m.m_off + n_pad * n_pad;
            mats.push_back(m);
        }
        *scratch_floats = next;
        return mats;
    }

    // An entity encoder consumes pooled features. Gains refer to raw input columns only.
    bool init(const MetalCtx& ctx, const PufferNet& net, MuonScope scope,
              const std::vector<float>& gains = {}) {
        std::vector<MuonMat> geometry;
        if (!net.muon_matrices(scope, &geometry) || geometry.empty()) return false;
        uint32_t scratch_floats = 0u;
        const std::vector<MuonMat> mats = with_scratch(geometry, &scratch_floats);
        if (!gains.empty() && (net.entity.enabled() || gains.size() != mats.front().cols)) return false;
        const size_t padded = net.padded_param_count();
        num_mats = static_cast<uint32_t>(mats.size());
        plan_split(mats, gains.empty());
        arena.reg_bytes(mats_t, mats.size() * sizeof(MuonMat));
        arena.reg_bytes(mask_t, padded);
        const uint32_t gain_count = split.empty() ? mats.front().cols : split.most_columns;
        arena.reg(gains_t, {gain_count});
        if (!split.empty()) {
            arena.reg_bytes(small_t, std::max<size_t>(1u, split.small.size()) * sizeof(MuonMat));
            arena.reg_bytes(large_t, split.large.size() * sizeof(MuonMat));
            arena.reg_bytes(square_jobs, split.squares.size() * sizeof(Job));
            arena.reg_bytes(panel_jobs, split.panels.size() * sizeof(Job));
            arena.reg_bytes(weight_jobs, split.weights.size() * sizeof(Job));
        }
        arena.reg(scratch_t, {scratch_floats});
        arena.finalize(ctx.device, "muon");
        if (!split.empty()) {
            if (!split.small.empty())
                std::memcpy(small_t.raw_ptr, split.small.data(), split.small.size() * sizeof(MuonMat));
            std::memcpy(large_t.raw_ptr, split.large.data(), split.large.size() * sizeof(MuonMat));
            std::memcpy(square_jobs.raw_ptr, split.squares.data(), split.squares.size() * sizeof(Job));
            std::memcpy(panel_jobs.raw_ptr, split.panels.data(), split.panels.size() * sizeof(Job));
            std::memcpy(weight_jobs.raw_ptr, split.weights.data(), split.weights.size() * sizeof(Job));
        }
        if (gains.empty()) std::fill_n(gains_t.host_ptr, gain_count, 1.0f);
        else std::copy(gains.begin(), gains.end(), gains_t.host_ptr);
        std::memcpy(mats_t.raw_ptr, mats.data(), mats.size() * sizeof(MuonMat));
        // The mask marks every float of a matrix's rows, padding included: AdamW leaves them alone.
        uint8_t* mask = mask_t.u8_ptr();
        std::memset(mask, 0, padded);
        for (const MuonMat& m : mats) {
            for (uint32_t s = 0; s < 2u; ++s) {
                std::memset(mask + m.seg_off[s], 1, static_cast<size_t>(m.seg_rows[s]) * m.stride);
            }
        }
        // Under Muon, the 32-bin HL-Gauss softmax weight matrix W_critic uses AdamW with 1/sqrt(H) RMS step scaling.
        if (net.hl_gauss) {
            const size_t crt_off = net.W_critic.offset_bytes / sizeof(float);
            const size_t crt_len = static_cast<size_t>(net.critic_bins()) * net.W_critic.shape[1];
            std::memset(mask + crt_off, 2, crt_len);
        }
        return true;
    }

    // One threadgroup's block: the matrix, then where the block starts. Same layout as the kernels' ushort4.
    struct Job { uint16_t mat, first, second, unused; };
    struct Split {
        std::vector<MuonMat> small, large;
        std::vector<Job>     squares, panels, weights;
        uint32_t             most_columns = 0u;
        bool empty() const { return large.empty(); }
    };
    Split split;

    // Fills `split`, or leaves it empty when one threadgroup per matrix is as good or the encoder has input gains.
    void plan_split(const std::vector<MuonMat>& mats, bool no_gains) {
        split = Split{};
        const char* off = std::getenv("MP_MUON_SPLIT");
        if (!no_gains || (off && off[0] == '0')) return;
        Split s;
        for (const MuonMat& m : mats) {
            const uint32_t n = std::min(m.rows, m.cols), longest = std::max(m.rows, m.cols);
            const bool large = n > kSplitSide && n <= 128u && longest <= 512u;  // the sizes muon_step tiles from device memory
            (large ? s.large : s.small).push_back(m);
            s.most_columns = std::max(s.most_columns, m.cols);
        }
        const auto over = std::count_if(s.large.begin(), s.large.end(),
                                        [](const MuonMat& m) { return std::min(m.rows, m.cols) > kLargeSide; });
        if (over < 2) return;
        for (size_t i = 0; i < s.large.size(); ++i) {
            const MuonMat& m = s.large[i];
            const auto mat = static_cast<uint16_t>(i);
            const auto padded = [](uint32_t side) { return (side + 7u) & ~7u; };
            const uint32_t n = padded(std::min(m.rows, m.cols)), longest = padded(std::max(m.rows, m.cols));
            const auto job = [mat](uint32_t a, uint32_t b) { return Job{mat, static_cast<uint16_t>(a), static_cast<uint16_t>(b), 0u}; };
            // Blocks of 16 x 32 that reach the diagonal or lie above it.
            for (uint32_t r = 0u; r < n; r += 16u)
                for (uint32_t c = 0u; c < n; c += 32u)
                    if (r < c + 32u) s.squares.push_back(job(r, c));
            for (uint32_t r = 0u; r < n; r += 32u)
                for (uint32_t c = 0u; c < longest; c += 16u) s.panels.push_back(job(r, c));
            const uint32_t pieces = (m.rows * m.cols + MUON_SPLIT_PIECE - 1u) / MUON_SPLIT_PIECE;
            for (uint32_t p = 0u; p < pieces; ++p) s.weights.push_back(job(p, 0u));
        }
        split = std::move(s);
    }

    void encode_large(id<MTLComputeCommandEncoder> enc, const MetalCtx& ctx, const PufferNet& net, const Tensor& norm_partials,
                      id<MTLBuffer> mirror, const MuonParams& p) const {
        const auto bind = [enc](const Tensor& t, uint32_t at) { [enc setBuffer:t.buf offset:t.offset_bytes atIndex:at]; };
        [enc setBuffer:net.grads_arena.buf offset:0 atIndex:0];
        [enc setBuffer:net.opt_m_arena.buf offset:0 atIndex:1];
        bind(norm_partials, 2u);
        bind(scratch_t, 3u);
        bind(large_t, 4u);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        dispatch_groups(enc, ctx.pso("muon_split_begin"), static_cast<uint32_t>(split.large.size()), kThreads);

        id<MTLComputePipelineState> gram = ctx.pso("muon_split_gram"), poly = ctx.pso("muon_split_poly"),
                                    apply = ctx.pso("muon_split_apply");
        bind(scratch_t, 0u);
        bind(large_t, 1u);
        for (uint32_t step = 0u; step < 5u; ++step) {
            [enc setBytes:&step length:sizeof(step) atIndex:3];
            bind(square_jobs, 2u);
            dispatch_groups(enc, gram, static_cast<uint32_t>(split.squares.size()), 32u);
            dispatch_groups(enc, poly, static_cast<uint32_t>(split.squares.size()), 32u);
            bind(panel_jobs, 2u);
            dispatch_groups(enc, apply, static_cast<uint32_t>(split.panels.size()), 32u);
        }

        [enc setBuffer:net.weights_arena.buf offset:0 atIndex:0];
        [enc setBuffer:mirror                offset:0 atIndex:1];
        bind(scratch_t, 2u);
        bind(large_t, 3u);
        bind(weight_jobs, 4u);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        dispatch_groups(enc, ctx.pso("muon_split_end"), static_cast<uint32_t>(split.weights.size()), kThreads);
    }

    // Encodes one step in a single fused dispatch (TGs 0..num_mats-1 run Newton-Schulz on Muon matrices while
    // the adam_groups after them concurrently update non-Muon biases/heads on idle GPU cores).
    void encode(id<MTLComputeCommandEncoder> enc, const MetalCtx& ctx, const PufferNet& net,
                const Tensor& norm_partials, id<MTLBuffer> metrics_buf, size_t metrics_off,
                const MuonStepArgs& a) const {
        const bool     split_large = !split.empty();
        const Tensor&  table = split_large ? small_t : mats_t;
        const uint32_t count = split_large ? static_cast<uint32_t>(split.small.size()) : num_mats;
        const uint32_t adam_groups = std::clamp(a.adamw.total_params / kAdamParams, 2u, 8u);
        const MuonFusedParams mfp{count, net.use_bf16 ? 2u : (net.use_fp16 ? 1u : 0u), a.muon_lr, a.momentum, adam_groups};
        id<MTLBuffer> mirror = net.use_fp16 ? net.weights_f16_arena.buf : net.weights_arena.buf;
        [enc setBuffer:net.weights_arena.buf offset:0                          atIndex:0];
        [enc setBuffer:mirror                offset:0                          atIndex:1];
        [enc setBuffer:net.grads_arena.buf   offset:0                          atIndex:2];
        [enc setBuffer:net.opt_m_arena.buf   offset:0                          atIndex:3];
        [enc setBuffer:net.opt_v_arena.buf   offset:0                          atIndex:4];
        [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:5];
        [enc setBuffer:metrics_buf           offset:metrics_off                atIndex:6];
        [enc setBuffer:scratch_t.buf         offset:scratch_t.offset_bytes     atIndex:7];
        [enc setBuffer:table.buf             offset:table.offset_bytes         atIndex:8];
        [enc setBuffer:mask_t.buf            offset:mask_t.offset_bytes        atIndex:9];
        [enc setBytes:&a.adamw length:sizeof(a.adamw) atIndex:10];
        [enc setBytes:&mfp     length:sizeof(mfp)     atIndex:11];
        [enc setBuffer:gains_t.buf offset:gains_t.offset_bytes atIndex:12];
        dispatch_groups(enc, ctx.pso("muon_and_adamw_step"), count + adam_groups, kThreads);
        if (split_large) {
            encode_large(enc, ctx, net, norm_partials, mirror,
                         MuonParams{mfp.has_f16, a.muon_lr, a.momentum, a.adamw.weight_decay, a.adamw.max_grad_norm});
        }
        if (net.w_enc_t_f16_off != 0u && !net.use_bf16) net.encode_sync_weights_to_fp16(enc);
    }
};

}  // namespace mp
