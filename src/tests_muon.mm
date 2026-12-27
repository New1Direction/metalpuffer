// Checks of Muon and the learning-rate schedules (bench/v2/PLAN.md, Task 4) against fp64 host references.
#include "algo_opts.hpp"
#include "muon.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>

namespace mp {

namespace {

// PufferLib 5.0's ns_coeffs: step s is X <- (a I + b A + c A^2) X with A = X X^T.
constexpr double kNs[5][3] = {
    {4.0848, -6.8946, 2.9270},
    {3.9505, -6.3029, 2.6377},
    {3.7418, -5.5913, 2.3037},
    {2.8769, -3.1427, 1.2046},
    {2.8366, -3.0525, 1.2012},
};
// PufferLib's Breakout config, and the engine's AdamW.
constexpr float kMuonLr = 0.0627130643f, kMomentum = 0.869982362f, kMaxNorm = 1.10759413f;
constexpr float kAdamLr = 3e-3f, kBeta1 = 0.9f, kBeta2 = 0.999f, kAdamEps = 1e-5f;
constexpr uint32_t kNormGroups = 128u;

using Vec = std::vector<double>;

// The n x n product a * b.
Vec matmul(const Vec& a, const Vec& b, uint32_t n) {
    Vec out(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < n; ++k) {
            for (uint32_t j = 0; j < n; ++j) out[i * n + j] += a[i * n + k] * b[k * n + j];
        }
    }
    return out;
}

// The Gram matrix of x (R x C) on its smaller side: x x^T when R <= C, x^T x otherwise.
Vec gram_of(const Vec& x, uint32_t R, uint32_t C) {
    const bool wide = R <= C;
    const uint32_t n = wide ? R : C;
    Vec a(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            double acc = 0.0;
            if (wide) {
                for (uint32_t k = 0; k < C; ++k) acc += x[i * C + k] * x[j * C + k];
            } else {
                for (uint32_t r = 0; r < R; ++r) acc += x[r * C + i] * x[r * C + j];
            }
            a[i * n + j] = acc;
        }
    }
    return a;
}

// p x when R <= C, x p otherwise; p is n x n on x's smaller side.
Vec apply_poly(const Vec& p, const Vec& x, uint32_t R, uint32_t C) {
    const bool wide = R <= C;
    Vec out(x.size(), 0.0);
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t k = 0; k < C; ++k) {
            double acc = 0.0;
            if (wide) {
                for (uint32_t j = 0; j < R; ++j) acc += p[i * R + j] * x[j * C + k];
            } else {
                for (uint32_t j = 0; j < C; ++j) acc += x[i * C + j] * p[j * C + k];
            }
            out[i * C + k] = acc;
        }
    }
    return out;
}

// PufferLib's orthogonalisation of an update: Frobenius normalise (floor 1e-7), then the five steps.
Vec newton_schulz(const Vec& update, uint32_t R, uint32_t C) {
    double sum_sq = 0.0;
    for (double v : update) sum_sq += v * v;
    const double inv = 1.0 / std::max(std::sqrt(sum_sq), 1e-7);
    Vec x(update.size());
    std::transform(update.begin(), update.end(), x.begin(), [inv](double v) { return v * inv; });
    const uint32_t n = std::min(R, C);
    for (const auto& abc : kNs) {
        const Vec a = gram_of(x, R, C);
        Vec p = matmul(a, a, n);
        for (uint32_t i = 0; i < n * n; ++i) {
            p[i] = abc[2] * p[i] + abc[1] * a[i] + ((i % (n + 1u) == 0u) ? abc[0] : 0.0);
        }
        x = apply_poly(p, x, R, C);
    }
    return x;
}

// The arena index of row-major element e of a matrix.
uint32_t arena_index(const MuonMat& m, uint32_t e) {
    const uint32_t row = e / m.cols, col = e % m.cols;
    return (row < m.seg_rows[0]) ? m.seg_off[0] + row * m.stride + col
                                 : m.seg_off[1] + (row - m.seg_rows[0]) * m.stride + col;
}

// The fp64 optimizer: Muon on the table's matrices, AdamW on every parameter the mask leaves to it.
struct HostOpt {
    Vec      w, mom, adam_m, adam_v;
    uint64_t steps = 0;

    HostOpt(const float* weights, size_t n) : w(weights, weights + n), mom(n, 0.0), adam_m(n, 0.0), adam_v(n, 0.0) {}

    void step(const float* grads, const std::vector<MuonMat>& mats, const uint8_t* mask, const Vec& gains = {}) {
        steps += 1;
        double sum_sq = 0.0;
        for (size_t i = 0; i < w.size(); ++i) sum_sq += static_cast<double>(grads[i]) * grads[i];
        const double norm = std::sqrt(sum_sq);
        const double clip = (norm > kMaxNorm) ? kMaxNorm / (norm + 1e-6) : 1.0;
        for (const MuonMat& m : mats) {
            const auto gain = [&](uint32_t e) {
                return &m == &mats.front() && !gains.empty() ? gains[e % m.cols] : 1.0;
            };
            Vec update(static_cast<size_t>(m.rows) * m.cols);
            for (uint32_t e = 0; e < update.size(); ++e) {
                const uint32_t idx = arena_index(m, e);
                const double g = grads[idx] * clip;
                mom[idx] = kMomentum * mom[idx] + g;
                update[e] = (g + kMomentum * mom[idx]) * gain(e);
            }
            const Vec x = newton_schulz(update, m.rows, m.cols);
            const double scale = std::sqrt(std::max(1.0, static_cast<double>(m.rows) / m.cols));
            for (uint32_t e = 0; e < x.size(); ++e) w[arena_index(m, e)] -= kMuonLr * scale * x[e] * gain(e);
        }
        const double bc1 = 1.0 / (1.0 - std::pow(static_cast<double>(kBeta1), static_cast<double>(steps)));
        const double bc2 = 1.0 / (1.0 - std::pow(static_cast<double>(kBeta2), static_cast<double>(steps)));
        for (size_t i = 0; i < w.size(); ++i) {
            if (mask[i] != 0u) continue;
            const double g = grads[i] * clip;
            adam_m[i] = kBeta1 * adam_m[i] + (1.0 - kBeta1) * g;
            adam_v[i] = kBeta2 * adam_v[i] + (1.0 - kBeta2) * g * g;
            w[i] -= kAdamLr * (adam_m[i] * bc1) / (std::sqrt(adam_v[i] * bc2) + kAdamEps);
        }
    }
};

AdamWParams adamw_params(const PufferNet& net, uint64_t step) {
    const double n = static_cast<double>(step);
    const float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(kBeta1), n)));
    const float bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(kBeta2), n)));
    return AdamWParams{net.padded_param_count(), kNormGroups, kAdamLr, kBeta1, kBeta2, kAdamEps, 0.0f, kMaxNorm,
                       bc1, bc2};
}

float* floats(const Arena& a) { return static_cast<float*>(a.buf.contents); }

// The optimizer step's inputs outside the network: the gradient norm's partial sums and one metrics entry.
struct StepBuffers {
    Arena  arena;
    Tensor partials, metrics;
    explicit StepBuffers(const MetalCtx& ctx) {
        arena.reg(partials, {kNormGroups});
        arena.reg_bytes(metrics, sizeof(PpoMetricsBuf));
        arena.finalize(ctx.device, "algo_muon");
        std::memset(metrics.raw_ptr, 0, sizeof(PpoMetricsBuf));
    }
    void encode_norm(id<MTLComputeCommandEncoder> enc, const MetalCtx& ctx, const PufferNet& net,
                     const AdamWParams& ap) const {
        [enc setBuffer:net.grads_arena.buf offset:0                     atIndex:0];
        [enc setBuffer:partials.buf        offset:partials.offset_bytes atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(enc, ctx.pso("grad_norm_sq_p1"), kNormGroups, 256u);
    }
};

// One step of the engine's own AdamW kernel on every parameter, as ppo.mm encodes it.
void plain_adamw_step(const MetalCtx& ctx, const PufferNet& net, const StepBuffers& sb, uint64_t step) {
    const AdamWParams ap = adamw_params(net, step);
    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        sb.encode_norm(enc, ctx, net, ap);
        [enc setBuffer:net.weights_arena.buf     offset:0                        atIndex:0];
        [enc setBuffer:net.weights_f16_arena.buf offset:0                        atIndex:1];
        [enc setBuffer:net.grads_arena.buf       offset:0                        atIndex:2];
        [enc setBuffer:net.opt_m_arena.buf       offset:0                        atIndex:3];
        [enc setBuffer:net.opt_v_arena.buf       offset:0                        atIndex:4];
        [enc setBuffer:sb.partials.buf           offset:sb.partials.offset_bytes atIndex:5];
        [enc setBuffer:sb.metrics.buf            offset:sb.metrics.offset_bytes  atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        dispatch_1d(enc, ctx.pso("adamw_fused_clip_step_f16"), ap.total_params, 256u);
    });
}

void muon_step(const MetalCtx& ctx, const PufferNet& net, const MuonOpt& opt, const StepBuffers& sb, uint64_t step) {
    const MuonStepArgs args{kMuonLr, kMomentum, adamw_params(net, step)};
    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        sb.encode_norm(enc, ctx, net, args.adamw);
        opt.encode(enc, ctx, net, sb.partials, sb.metrics.buf, sb.metrics.offset_bytes, args);
    });
}

// What two optimizer steps left, against the references.
struct MuonErrors {
    double muon = 0.0;      // Muon's weights against the fp64 Muon
    double adamw = 0.0;     // the other weights against the fp64 AdamW
    double plain = 0.0;     // the other weights against the engine's own AdamW kernel
    double mirror = 0.0;    // the fp16 mirror against the fp32 weights, relative
    bool   padding_kept = true;
};

}  // namespace

// --lr-schedule: cosine is PufferLib's cosine_annealing over the iteration index; linear is unchanged.
bool test_cosine_lr() {
    constexpr float base = 0.0627130643f;
    constexpr uint32_t total = 419u;
    const auto cosine = [](uint32_t it, float ratio) {
        return static_cast<double>(scheduled_lr(base, LrSchedule::Cosine, ratio, it, total));
    };
    const double last = base * 0.5 * (1.0 + std::cos(M_PI * (total - 1.0) / total));
    const double floor = 0.1 * base;
    const double mid_floor = floor + 0.5 * (base - floor) * (1.0 + std::cos(M_PI * 100.0 / total));
    bool linear_same = true;
    for (uint32_t it = 0; it < total; ++it) {
        const float frac = 1.0f - static_cast<float>(it) / static_cast<float>(total);
        linear_same = linear_same && scheduled_lr(base, LrSchedule::Linear, 0.5f, it, total) ==
                                         std::max(base * frac, base * 0.02f);
    }
    const double middle = scheduled_lr(base, LrSchedule::Cosine, 0.0f, 210u, 420u);
    const double err = std::max({std::fabs(cosine(0u, 0.0f) - base), std::fabs(middle - 0.5 * base),
                                 std::fabs(cosine(total - 1u, 0.0f) - last),
                                 std::fabs(cosine(100u, 0.1f) - mid_floor)});
    char detail[160];
    std::snprintf(detail, sizeof(detail), "cosine worst error %.2e (start, middle, last, with a floor); linear %s", err,
                  linear_same ? "unchanged" : "CHANGED");
    return report("algo_cosine_lr", err < 1e-8 && linear_same, detail);
}

// Two Muon steps on the matched workload's network (the first clipped, the second not) against an fp64 Muon; the
// parameters outside Muon's matrices against an fp64 AdamW and against the engine's own AdamW kernel.
bool test_muon_step(const MetalCtx& ctx, MuonScope scope) {
    const char* name = (scope == MuonScope::All) ? "algo_muon_all" : "algo_muon_trunk";
    InitCase c(ctx), plain(ctx);
    MuonOpt opt;
    if (!opt.init(ctx, c.net, scope)) return report(name, false, "the network gave no matrix table");
    const size_t padded = c.net.padded_param_count();
    const std::vector<MuonMat> mats(opt.mats_t.ptr<MuonMat>(), opt.mats_t.ptr<MuonMat>() + opt.num_mats);
    const uint8_t* mask = opt.mask_t.u8_ptr();
    const std::vector<float> start(floats(c.net.weights_arena), floats(c.net.weights_arena) + padded);
    HostOpt host(start.data(), padded);
    StepBuffers sb(ctx), sb_plain(ctx);
    Pcg32 rng;
    pcg32_seed(&rng, 20261218ULL, 31ULL);
    const float scales[2] = {0.05f, 0.005f};  // gradient norms of about 3.6 (clipped) and 0.36 (not)
    for (uint64_t step = 1; step <= 2u; ++step) {
        std::vector<float> grads(padded);
        for (float& g : grads) g = (pcg32_uniform(&rng) * 2.0f - 1.0f) * scales[step - 1u];
        std::memcpy(floats(c.net.grads_arena), grads.data(), padded * sizeof(float));
        std::memcpy(floats(plain.net.grads_arena), grads.data(), padded * sizeof(float));
        muon_step(ctx, c.net, opt, sb, step);
        plain_adamw_step(ctx, plain.net, sb_plain, step);
        host.step(grads.data(), mats, mask);
    }

    MuonErrors e;
    const float* w = floats(c.net.weights_arena);
    const float* w_plain = floats(plain.net.weights_arena);
    const auto* mirror = static_cast<const _Float16*>(c.net.weights_f16_arena.buf.contents);
    std::vector<bool> in_matrix(padded, false);
    for (const MuonMat& m : mats) {
        for (uint32_t el = 0; el < m.rows * m.cols; ++el) {
            const uint32_t idx = arena_index(m, el);
            in_matrix[idx] = true;
            e.muon = std::max(e.muon, std::fabs(static_cast<double>(w[idx]) - host.w[idx]));
        }
    }
    for (size_t i = 0; i < padded; ++i) {
        const double wi = w[i];
        e.mirror = std::max(e.mirror, std::fabs(static_cast<double>(mirror[i]) - wi) / std::max(1e-3, std::fabs(wi)));
        if (mask[i] == 0u) {
            e.adamw = std::max(e.adamw, std::fabs(wi - host.w[i]));
            e.plain = std::max(e.plain, std::fabs(wi - w_plain[i]));
        } else if (!in_matrix[i]) {
            e.padding_kept = e.padding_kept && w[i] == start[i];
        }
    }
    const bool finite = std::isfinite(sb.metrics.ptr<PpoMetricsBuf>()->grad_norm);
    char detail[220];
    std::snprintf(detail, sizeof(detail), "%u matrices; error: Muon %.2e, AdamW %.2e, vs the AdamW kernel %.2e, "
                  "fp16 mirror %.1e rel; padding %s", opt.num_mats, e.muon, e.adamw, e.plain, e.mirror,
                  e.padding_kept ? "kept" : "CHANGED");
    const uint32_t want_mats = InitCase::L + ((scope == MuonScope::All) ? 2u : 1u);
    // Measured: 3.7e-08 (Muon), 9.7e-08 (AdamW), 1.2e-07 against the engine's kernel, which is one fp32 step apart
    // because that kernel is compiled with fast math. One Muon update moves a weight by about 1e-02.
    const bool ok = opt.num_mats == want_mats && finite && e.muon < 1e-6 && e.adamw < 1e-6 && e.plain < 1e-6 &&
                    e.mirror < 1e-3 && e.padding_kept;
    return report(name, ok, detail);
}

// Test the SRAM, tiled and scalar paths, including tall matrices and non-aligned columns.
bool test_muon_input_gains(const MetalCtx& ctx) {
    constexpr const char* name = "algo_muon_input_gains";
    std::vector<float> gains;
    for (const char* spec : {"0x1", "7x1", "9x1", "8x1,", "8x-1", "8x0", "8xnan", "8xinf",
                             "-8x1", "8x.", "8x4097", "8x1e200", "4294967304x2", "4x1,,4x1", "8x1y"}) {
        if (parse_muon_gains(spec, 8, &gains)) return report(name, false, spec);
    }
    if (!parse_muon_gains("2x4,3x.25,3x1e1", 8, &gains) ||
        gains != std::vector<float>({4,4,.25f,.25f,.25f,10,10,10})) {
        return report(name, false, "unable to parse groups");
    }
    EngineConfig flags;
    flags.muon_input_gains = "8x1";
    flags.backend = BackendType::GPU;
    if (v2_flags_supported(flags, nullptr)) return report(name, false, "accepted AdamW");
    flags.opt = OptKind::Muon;
    if (!v2_flags_supported(flags, nullptr)) return report(name, false, "rejected Muon");
    flags.backend = BackendType::CPU;
    if (v2_flags_supported(flags, nullptr)) return report(name, false, "accepted CPU backend");
    double worst = 0.0;
    struct Shape { uint32_t h, inputs; };
    for (Shape sh : {Shape{32,118}, Shape{64,13}, Shape{96,77}, Shape{32,513}}) {
        PufferNet net;
        net.init(ctx, sh.inputs, sh.h, 1u, ActionSpec::discrete(4u), 0u, 8u, 64u, 2026ULL + sh.h, true,
                 false, ConvSpec{}, false, 0u, ARCH_MLP, false, EntitySpec{}, 1u, false);
        const std::string spec = "4x4,2x32,4x1," + std::to_string(sh.inputs - 10) + "x0.25";
        MuonOpt opt;
        if (!parse_muon_gains(spec, sh.inputs, &gains) || !opt.init(ctx, net, MuonScope::All, gains)) {
            return report(name, false, "matrix setup");
        }
        const Vec diag(gains.begin(), gains.end());
        const auto table = opt.mats_t.ptr<MuonMat>();
        const std::vector<MuonMat> mats(table, table + opt.num_mats);
        const size_t padded = net.padded_param_count();
        HostOpt host(floats(net.weights_arena), padded);
        StepBuffers buffers(ctx);
        Pcg32 rng;
        pcg32_seed(&rng, 3021 + sh.inputs, 47);
        for (uint64_t step = 1; step <= 2; ++step) {
            float* grad = floats(net.grads_arena);
            for (size_t i = 0; i < padded; ++i) {
                grad[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * (step == 1 ? 0.05f : 0.001f);
            }
            host.step(grad, mats, opt.mask_t.u8_ptr(), diag);
            muon_step(ctx, net, opt, buffers, step);
            for (size_t i = 0; i < padded; ++i) {
                double error = std::fabs(static_cast<double>(floats(net.weights_arena)[i]) - host.w[i]);
                if (!std::isfinite(error)) return report(name, false, "nonfinite update");
                worst = std::max(worst, error);
            }
        }
    }
    char detail[128];
    std::snprintf(detail, sizeof(detail), "two steps with encoder gains, worst absolute error %.2e", worst);
    return report(name, worst < 1e-5, detail);
}

// Tensor-core simdgroup_float8x8 Muon Newton-Schulz on H=64 (SRAM-Gram [64, 68]) and H=96 (L2-tiled) looped MLPs
// against the fp64 host Newton-Schulz + AdamW reference.
bool test_muon_h64_h128(const MetalCtx& ctx) {
    const uint32_t widths[2] = {64u, 96u};
    double worst_muon = 0.0, worst_adamw = 0.0, worst_mirror = 0.0;
    bool all_ok = true;
    for (uint32_t H : widths) {
        PufferNet net, plain;
        net.init(ctx, 118u, H, 1u, ActionSpec::discrete(4u), 0u, 8u, 64u, 2026ULL + H, true, false, ConvSpec{}, false,
                 0u, ARCH_MLP, false, EntitySpec{}, 2u, false);
        plain.init(ctx, 118u, H, 1u, ActionSpec::discrete(4u), 0u, 8u, 64u, 2026ULL + H, true, false, ConvSpec{}, false,
                   0u, ARCH_MLP, false, EntitySpec{}, 2u, false);
        MuonOpt opt;
        if (!opt.init(ctx, net, MuonScope::All)) return report("algo_muon_h64_h96", false, "no matrix table");
        const size_t padded = net.padded_param_count();
        const std::vector<MuonMat> mats(opt.mats_t.ptr<MuonMat>(), opt.mats_t.ptr<MuonMat>() + opt.num_mats);
        const uint8_t* mask = opt.mask_t.u8_ptr();
        const std::vector<float> start(floats(net.weights_arena), floats(net.weights_arena) + padded);
        HostOpt host(start.data(), padded);
        StepBuffers sb(ctx), sb_plain(ctx);
        Pcg32 rng;
        pcg32_seed(&rng, 20261220ULL + H, 47ULL);
        const float scales[2] = {0.04f, 0.004f};
        for (uint64_t step = 1; step <= 2u; ++step) {
            std::vector<float> grads(padded);
            for (float& g : grads) g = (pcg32_uniform(&rng) * 2.0f - 1.0f) * scales[step - 1u];
            std::memcpy(floats(net.grads_arena), grads.data(), padded * sizeof(float));
            std::memcpy(floats(plain.grads_arena), grads.data(), padded * sizeof(float));
            muon_step(ctx, net, opt, sb, step);
            plain_adamw_step(ctx, plain, sb_plain, step);
            host.step(grads.data(), mats, mask);
        }
        const float* w = floats(net.weights_arena);
        const auto* mirror = static_cast<const _Float16*>(net.weights_f16_arena.buf.contents);
        std::vector<bool> in_matrix(padded, false);
        for (const MuonMat& m : mats) {
            for (uint32_t el = 0; el < m.rows * m.cols; ++el) {
                const uint32_t idx = arena_index(m, el);
                in_matrix[idx] = true;
                worst_muon = std::max(worst_muon, std::fabs(static_cast<double>(w[idx]) - host.w[idx]));
            }
        }
        for (size_t i = 0; i < padded; ++i) {
            const double wi = w[i];
            worst_mirror = std::max(worst_mirror,
                                    std::fabs(static_cast<double>(mirror[i]) - wi) / std::max(1e-3, std::fabs(wi)));
            if (mask[i] == 0u) {
                worst_adamw = std::max(worst_adamw, std::fabs(wi - host.w[i]));
            } else if (!in_matrix[i]) {
                all_ok = all_ok && w[i] == start[i];
            }
        }
        all_ok = all_ok && std::isfinite(sb.metrics.ptr<PpoMetricsBuf>()->grad_norm);
    }
    char detail[180];
    std::snprintf(detail, sizeof(detail), "H=64,96 looped R=2 MLP; error: Muon %.2e, AdamW %.2e, fp16 mirror %.1e rel",
                  worst_muon, worst_adamw, worst_mirror);
    return report("algo_muon_h64_h96",
                  all_ok && worst_muon < 2e-6 && worst_adamw < 1e-6 && worst_mirror < 1e-3, detail);
}

namespace {

// The matrices Muon must hold in an entity network, read from the parameter arena and not from muon_matrices: every
// 2-D weight whole, with the actor's and the critic's rows joined as the decoder (All) or left to AdamW (Trunk).
std::vector<MuonMat> reference_matrices(const PufferNet& net, MuonScope scope) {
    const auto first = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(float)); };
    std::vector<MuonMat> mats;
    for (const Tensor* t : net.weights_arena.registered) {
        const bool head = t == &net.W_actor || t == &net.W_critic;
        if (t->ndim != 2u || t == &net.W_critic || (head && scope == MuonScope::Trunk)) continue;
        const uint32_t cols = (t == &net.W_ent) ? net.entity.ent_dim
                            : (t == &net.W_q)   ? net.entity.ego_dim
                            : (t == &net.W_enc) ? net.entity.ego_dim + 2u * net.entity.embed_dim
                                                : t->shape[1];
        MuonMat m{{first(*t), 0u}, {t->shape[0], 0u}, t->shape[0], cols, t->shape[1], 0u, 0u, 0u};
        if (head) {
            m.seg_off[1]  = first(net.W_critic);
            m.seg_rows[1] = net.W_critic.shape[0];
            m.rows += m.seg_rows[1];
        }
        mats.push_back(m);
    }
    return mats;
}

// Which parameters the matrices cover. Reject overlaps and out-of-bounds indices.
std::vector<uint8_t> matrix_coverage(const std::vector<MuonMat>& mats, size_t padded) {
    std::vector<uint8_t> held(padded, 0u);
    for (const MuonMat& m : mats) {
        for (uint32_t e = 0; e < m.rows * m.cols; ++e) {
            const size_t i = arena_index(m, e);
            if (i >= padded || held[i] != 0u) return {};
            held[i] = 1u;
        }
    }
    return held;
}

// 1 on every float of the matrices' rows, padding included, and 0 on every parameter AdamW must update.
std::vector<uint8_t> reference_mask(const std::vector<MuonMat>& mats, size_t padded) {
    std::vector<uint8_t> mask(padded, 0u);
    for (const MuonMat& m : mats) {
        for (uint32_t s = 0; s < 2u; ++s) {
            std::fill_n(mask.begin() + m.seg_off[s], static_cast<size_t>(m.seg_rows[s]) * m.stride, uint8_t{1});
        }
    }
    return mask;
}

struct NetworkCase {
    const char* label;
    uint32_t    ego, K, ent, embed, heads, H, L, arch;
    bool        self_attn;
    MuonScope   scope;
    uint32_t    matrices;
};

void init_entity_net(const MetalCtx& ctx, const NetworkCase& c, uint32_t critic_obs, PufferNet* net) {
    const uint32_t obs = c.ego + c.K * c.ent;
    net->init(ctx, obs, c.H, c.L, ActionSpec::discrete(4u), 0u, 8u, 16u, 2026ULL + c.H, true, false, ConvSpec{}, false,
              critic_obs, c.arch, false,
              EntitySpec::make(obs, c.ego, c.K, c.ent, c.embed, c.heads, c.self_attn), 1u, false);
}

// Two steps, the first clipped and the second not, against the fp64 reference on the reference's own matrices.
bool entity_steps_match(const MetalCtx& ctx, const NetworkCase& c, MuonErrors* e, std::string* why) {
    PufferNet net;
    init_entity_net(ctx, c, 0u, &net);
    MuonOpt opt;
    if (!opt.init(ctx, net, c.scope)) {
        *why = "no matrix table";
        return false;
    }
    const size_t padded = net.padded_param_count();
    const std::vector<MuonMat> mats(opt.mats_t.ptr<MuonMat>(), opt.mats_t.ptr<MuonMat>() + opt.num_mats);
    const std::vector<MuonMat> want = reference_matrices(net, c.scope);
    const std::vector<uint8_t> mask = reference_mask(want, padded);
    const auto held = matrix_coverage(mats, padded);
    if (mats.size() != c.matrices || want.size() != c.matrices ||
        held.empty() || held != matrix_coverage(want, padded) ||
        std::memcmp(mask.data(), opt.mask_t.u8_ptr(), padded) != 0) {
        *why = "a parameter is not updated once by one rule";
        return false;
    }
    if (mats.front().seg_off[0] != net.W_enc.offset_bytes / sizeof(float)) {
        *why = "the encoder is not the first matrix";
        return false;
    }
    HostOpt host(floats(net.weights_arena), padded);
    StepBuffers sb(ctx);
    Pcg32 rng;
    pcg32_seed(&rng, 20261225ULL + c.H, 53ULL);
    const double norms[2] = {3.6, 0.36};
    for (uint64_t step = 1; step <= 2u; ++step) {
        float* grads = floats(net.grads_arena);
        const float scale = static_cast<float>(norms[step - 1u] / std::sqrt(static_cast<double>(padded) / 3.0));
        for (size_t i = 0; i < padded; ++i) grads[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * scale;
        host.step(grads, want, mask.data());
        muon_step(ctx, net, opt, sb, step);
    }
    const float* w = floats(net.weights_arena);
    const float* v = floats(net.opt_v_arena);
    const float* left = floats(net.grads_arena);
    const auto* mirror = static_cast<const _Float16*>(net.weights_f16_arena.buf.contents);
    for (size_t i = 0; i < padded; ++i) {
        const double error = std::fabs(static_cast<double>(w[i]) - host.w[i]);
        if (!std::isfinite(error) || !std::isfinite(static_cast<double>(mirror[i])) ||
            left[i] != 0.0f || (mask[i] != 0u && v[i] != 0.0f)) {
            *why = "a weight or fp16 copy is not finite, a gradient is left over or AdamW touched a matrix";
            return false;
        }
        double& worst = (mask[i] != 0u) ? e->muon : e->adamw;
        worst = std::max(worst, error);
        const double wi = w[i];
        e->mirror = std::max(e->mirror, std::fabs(static_cast<double>(mirror[i]) - wi) / std::max(1e-3, std::fabs(wi)));
    }
    return true;
}

}  // namespace

// Muon on entity networks, with and without self-attention, on each of the kernel's size paths: the parameters' rules
// and two steps against the fp64 reference. Convolution and critic-observation networks are still refused.
bool test_muon_entity(const MetalCtx& ctx) {
    constexpr const char* name = "algo_muon_entity";
    const NetworkCase cases[] = {
        {"26 objects",          4u, 26u, 6u,  64u, 4u, 128u, 4u, ARCH_MINGRU, false, MuonScope::All,    9u},
        {"26 objects+SA trunk", 4u, 26u, 6u,  64u, 4u, 128u, 4u, ARCH_MINGRU, true,  MuonScope::Trunk, 10u},
        {"small+SA",            5u,  3u, 3u,   8u, 2u,  32u, 2u, ARCH_MLP,    true,  MuonScope::All,    9u},
        {"wide+SA",             1u,  2u, 2u, 160u, 5u,  64u, 1u, ARCH_MLP,    true,  MuonScope::All,    8u},
    };
    MuonErrors e;
    std::string why;
    for (const NetworkCase& c : cases) {
        if (!entity_steps_match(ctx, c, &e, &why)) {
            return report(name, false, (std::string(c.label) + ": " + why).c_str());
        }
    }
    PufferNet conv, critic, entity;
    conv.init(ctx, 36u, 32u, 1u, ActionSpec::discrete(4u), 0u, 8u, 16u, 2026ULL, true, false,
              ConvSpec::make(36u, 2u, 4u, 4u, 4u, 4u), false, 0u, ARCH_MINGRU, false);
    init_entity_net(ctx, cases[2], 12u, &critic);
    init_entity_net(ctx, cases[2], 0u, &entity);
    MuonOpt opt;
    const bool refused = !opt.init(ctx, conv, MuonScope::All) && !opt.init(ctx, critic, MuonScope::All);
    const bool gains_refused = !opt.init(ctx, entity, MuonScope::All, std::vector<float>(entity.enc_in_dim, 1.0f));
    char detail[220];
    std::snprintf(detail, sizeof(detail), "one rule per weight, Muon %.2e, AdamW %.2e, fp16 mirror %.1e rel, "
                  "conv and critic-obs %s, input gains %s", e.muon, e.adamw, e.mirror, refused ? "refused" : "ACCEPTED",
                  gains_refused ? "refused" : "ACCEPTED");
    return report(name, refused && gains_refused && e.muon < 1e-6 && e.adamw < 1e-6 && e.mirror < 1e-3, detail);
}

// Large matrices cut into blocks (muon_split.metal) against one threadgroup per matrix: every byte the same after two steps.
bool test_muon_split(const MetalCtx& ctx) {
    const NetworkCase cases[] = {
        // K == 0 selects a plain network. The first column then gives its input width.
        {"small encoder",    8u,  0u, 0u,  0u, 0u, 128u, 4u, ARCH_MINGRU, false, MuonScope::All,   6u},
        {"partial tile",    68u,  0u, 0u,  0u, 0u, 128u, 4u, ARCH_MINGRU, false, MuonScope::All,   6u},
        {"trunk only",      96u,  0u, 0u,  0u, 0u,  96u, 2u, ARCH_MINGRU, false, MuonScope::Trunk, 3u},
        {"square MLP",     128u,  0u, 0u,  0u, 0u, 128u, 3u, ARCH_MLP,    false, MuonScope::All,   5u},
        {"wide encoder",   144u,  0u, 0u,  0u, 0u,  96u, 2u, ARCH_MLP,    false, MuonScope::Trunk, 3u},
        {"26 objects",       4u, 26u, 6u, 64u, 4u, 128u, 4u, ARCH_MINGRU, false, MuonScope::All,   9u},
        {"width 96",         4u, 26u, 6u, 64u, 4u,  96u, 2u, ARCH_MINGRU, false, MuonScope::Trunk, 6u},
        {"self-attention",   5u,  9u, 7u, 64u, 4u, 128u, 2u, ARCH_MLP,    true,  MuonScope::All,   9u},
    };
    const char* before = std::getenv("MP_MUON_SPLIT");
    const bool was_set = before != nullptr;
    const std::string saved = was_set ? before : "";
    bool same = true, used = true;
    for (const NetworkCase& c : cases) {
        std::vector<char> bytes[2];
        for (const int split : {0, 1}) {
            setenv("MP_MUON_SPLIT", split ? "1" : "0", 1);
            PufferNet net;
            if (c.K) {
                init_entity_net(ctx, c, 0u, &net);
            } else {
                net.init(ctx, c.ego, c.H, c.L, ActionSpec::discrete(4u), 0u, 8u, 16u, 2026u,
                         true, false, ConvSpec{}, false, 0u, c.arch, false);
            }
            MuonOpt opt;
            const bool initialized = opt.init(ctx, net, c.scope);
            if (was_set) setenv("MP_MUON_SPLIT", saved.c_str(), 1); else unsetenv("MP_MUON_SPLIT");
            if (!initialized || opt.num_mats != c.matrices) return report("algo_muon_split", false, c.label);
            used = used && opt.split.empty() == (split == 0);
            StepBuffers sb(ctx);
            Pcg32 rng;
            pcg32_seed(&rng, 77u + c.H, 5u);
            const size_t padded = net.padded_param_count();
            for (uint64_t step = 1; step <= 2u; ++step) {
                float* grads = floats(net.grads_arena);
                for (size_t i = 0; i < padded; ++i) grads[i] = (pcg32_uniform(&rng) - 0.5f) * (step == 1u ? 0.1f : 0.001f);
                muon_step(ctx, net, opt, sb, step);
            }
            const auto keep = [&](const Arena& a, size_t size) {
                const char* from = static_cast<const char*>(a.buf.contents);
                bytes[split].insert(bytes[split].end(), from, from + size * padded);
            };
            keep(net.weights_arena, 4u);
            keep(net.weights_f16_arena, 2u);
            keep(net.opt_m_arena, 4u);
            keep(net.opt_v_arena, 4u);
            keep(net.grads_arena, 4u);
        }
        if (bytes[0] != bytes[1]) std::printf("  algo_muon_split: %s differs\n", c.label);
        same = same && bytes[0] == bytes[1];
    }
    return report("algo_muon_split", same && used, same ? (used ? "8 networks, two steps: weights, both moments and gradients identical"
                                                                : "the split was not used") : "bytes DIFFER");
}

// The trainer itself starts Muon on an entity network and finishes with finite weights, and still refuses Muon on a
// convolution network and input gains on an entity network.
bool test_muon_entity_run(const MetalCtx& ctx) {
    EngineConfig cfg;  // the built-in Squared game: 16 inputs, read as 4 + 3 x 4
    cfg.quiet               = true;
    cfg.num_envs            = 64u;
    cfg.bptt_horizon        = 8u;
    cfg.hidden_size         = 32u;
    cfg.num_layers          = 1u;
    cfg.num_minibatches     = 2u;
    cfg.total_steps         = 4096u;
    cfg.opt                 = OptKind::Muon;
    cfg.entity_obs_explicit = true;
    cfg.entity_ego          = 4u;
    cfg.entity_max          = 3u;
    cfg.entity_dim          = 4u;
    for (const bool half : {false, true}) {
        for (const bool self_attn : {false, true}) {
            for (const auto scope : {MuonScope::Trunk, MuonScope::All}) {
                EngineConfig run = cfg;
                run.use_fp16 = half;
                run.entity_self_attn = self_attn;
                run.muon_scope = scope;
                const TrainResult r = run_ppo_training(ctx, run);
                if (!r.success || r.final_metrics.had_nan || r.final_metrics.total_steps < run.total_steps) {
                    char reason[100];
                    std::snprintf(reason, sizeof(reason), "failed with %s, self-attention %s, scope %s",
                                  half ? "fp16" : "fp32", self_attn ? "on" : "off",
                                  scope == MuonScope::All ? "all" : "trunk");
                    return report("algo_muon_entity_run", false, reason);
                }
            }
        }
    }
    EngineConfig gains = cfg;
    gains.muon_input_gains = std::to_string(cfg.entity_ego + 2u * cfg.entity_embed) + "x1";
    EngineConfig conv = cfg;
    conv.obs_c = 1u;
    conv.obs_h = 4u;
    conv.obs_w = 4u;
    const bool gains_refused = !run_ppo_training(ctx, gains).success;
    const bool conv_refused  = !run_ppo_training(ctx, conv).success;
    char detail[160];
    std::snprintf(detail, sizeof(detail), "both scopes and attention modes in fp16 and fp32, conv %s, input gains %s",
                  conv_refused ? "refused" : "ACCEPTED", gains_refused ? "refused" : "ACCEPTED");
    return report("algo_muon_entity_run", conv_refused && gains_refused, detail);
}

// A NaN in the gradient reaches the metrics' gradient norm, which is what the trainer stops on.
bool test_muon_nonfinite(const MetalCtx& ctx) {
    InitCase c(ctx);
    MuonOpt opt;
    if (!opt.init(ctx, c.net, MuonScope::All)) return report("algo_muon_nonfinite", false, "no matrix table");
    const size_t padded = c.net.padded_param_count();
    StepBuffers sb(ctx);
    float* grads = floats(c.net.grads_arena);
    std::fill(grads, grads + padded, 0.01f);
    grads[c.net.W_enc.offset_bytes / sizeof(float)] = std::nanf("");
    muon_step(ctx, c.net, opt, sb, 1u);
    const float norm = sb.metrics.ptr<PpoMetricsBuf>()->grad_norm;
    char detail[96];
    std::snprintf(detail, sizeof(detail), "metrics gradient norm after a NaN gradient: %f", norm);
    return report("algo_muon_nonfinite", !std::isfinite(norm), detail);
}

}  // namespace mp
