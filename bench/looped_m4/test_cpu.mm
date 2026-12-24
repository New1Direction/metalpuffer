// CPU-only check of the small K=120 Breakout fixture. No GPU context or pretrained policy.
#include "../../src/metal_ctx.hpp"
#include "../../src/cpu_ppo.hpp"
#include "../../runtime/puffernet.h"

#include <array>
#include <bit>
#include <cmath>
#include <numeric>

namespace {
constexpr unsigned H = 64, D = 118, K = 120, O = 3, T = 8, B = 32, MB = 16, N = T * MB;
using Vec = std::array<double, H>;
using Heads = std::array<double, O + 1>;

double half_round(double x) { return static_cast<float>(static_cast<_Float16>(x)); }
double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
double dsilu(double x) { double s = sigmoid(x); return s * (1 + x * (1 - s)); }
unsigned offset(const mp::Tensor& t) { return t.offset_bytes / sizeof(float); }

struct Fixture {
    mp::PufferNet net;
    std::vector<float> weights, partial;
    std::array<float, D> mean, inv_std;
    std::array<uint32_t, B> perm;
    std::array<uint16_t, B * T * K> obs;
    std::array<int32_t, B * T> action;
    std::array<float, B * T> lp, val, adv, ret;
    CpuPpoJob job{};

    // Same dimensions, seeds, padding, inputs and permutation as the N=128 parity case in tests.mm.
    Fixture(unsigned depth, unsigned seed) {
        net.arch_type = ARCH_MLP;
        net.obs_dim = net.enc_in_dim = D;
        net.obs_dim_pad = net.enc_in_pad = K;
        net.num_layers = 1;
        net.loop_depth = depth;
        net.hidden_size = H;
        net.act_spec = mp::ActionSpec::discrete(O);
        net.actor_out_dim = O;
        net.has_obs_rms = true;
        net.rms_mean.host_ptr = mean.data();
        net.rms_inv_std.host_ptr = inv_std.data();
        auto& l = net.layers[0];
        auto& a = net.weights_arena;
        a.reg(net.W_enc, {H, K}); a.reg(net.b_enc, {H});
        a.reg(l.W_blk, {H, H}); a.reg(l.b_blk, {H});
        if (depth > 1) {
            a.reg(l.b_loop, {depth - 1, H});
            a.reg(l.g_loop, {depth, H});
        }
        a.reg(net.W_actor, {O, H}); a.reg(net.b_actor, {O});
        a.reg(net.log_std, {1});
        a.reg(net.W_critic, {H}); a.reg(net.b_critic, {1});
        weights.resize(a.total_bytes / sizeof(float));
        for (auto* t : a.registered) t->host_ptr = weights.data() + offset(*t);
        net.grads_arena.is_private = net.opt_m_arena.is_private = net.opt_v_arena.is_private = true;
        net.init_weights_orthogonal(4242 + seed);
        Pcg32 rng;
        pcg32_seed(&rng, 31337 + seed, 2222);
        auto bias = [&](mp::Tensor& t) {
            for (size_t i = 0; i < t.numel; ++i) t.host_ptr[i] = (pcg32_uniform(&rng) * 2 - 1) * 0.25f;
        };
        bias(net.b_enc); bias(l.b_blk); bias(l.b_loop);
        for (size_t i = 0; i < l.g_loop.numel; ++i)
            l.g_loop.host_ptr[i] = 0.35f + 0.5f * pcg32_uniform(&rng);
        bias(net.b_actor); bias(net.b_critic);
        pcg32_seed(&rng, 77777 + seed, 31415);
        auto rf = [&] { return (pcg32_uniform(&rng) * 2 - 1) * 0.7f; };
        for (unsigned d = 0; d < D; ++d) {
            mean[d] = rf() * 0.5f;
            inv_std[d] = 0.6f + pcg32_uniform(&rng);
        }
        std::iota(perm.begin(), perm.end(), 0);
        for (unsigned i = B - 1; i > 0; --i) std::swap(perm[i], perm[pcg32_next(&rng) % (i + 1)]);
        for (unsigned i = 0; i < B * T; ++i) {
            for (unsigned d = 0; d < K; ++d)
                obs[i * K + d] = std::bit_cast<uint16_t>(static_cast<_Float16>(d < D ? 2 * rf() : 123));
            lp[i] = -1.2f + rf() * 0.4f; val[i] = rf() * 1.5f;
            adv[i] = rf() * 2.5f; ret[i] = rf() * 3;
            action[i] = (i + 1) % O;
        }
        auto& f = job.fp;
        f.B_total = B; f.MB = MB; f.mb_offset = 8; f.obs_dim = D; f.obs_dim_pad = K;
        f.use_obs_rms = 1; f.loop_depth = depth; f.padded_params = weights.size();
        f.w_enc_off = offset(net.W_enc); f.b_enc_off = offset(net.b_enc);
        f.w_blk_off = offset(l.W_blk); f.b_blk_off = offset(l.b_blk);
        f.b_loop_off = offset(l.b_loop); f.g_loop_off = offset(l.g_loop);
        f.w_act_off = offset(net.W_actor); f.b_act_off = offset(net.b_actor);
        f.w_crt_off = offset(net.W_critic); f.b_crt_off = offset(net.b_critic);
        auto& p = job.pp;
        p.N = N; p.action_type = net.act_spec.action_type; p.action_branches = 1;
        p.actor_out_dim = p.branch_sizes[0] = O; p.actor_out_pad = 4;
        p.clip_coef = 0.2f; p.vf_coef = 0.5f; p.ent_coef = 0.02f; p.grad_scale = 1;
        partial.resize(weights.size() + 8);
        job.obs = obs.data(); job.actions = action.data(); job.weights = weights.data();
        job.old_logprobs = lp.data(); job.old_values = val.data(); job.advantages = adv.data();
        job.returns = ret.data(); job.perm = perm.data(); job.rms_mean = mean.data();
        job.rms_inv_std = inv_std.data(); job.hidden = H; job.n_end = N; job.partial = partial.data();
    }
};

// Direct scalar reference. Training uses the shader's half storage boundaries with double dot products.
// Inference uses unpacked full precision throughout. Only the weights and inputs come from the engine.
Heads reference(const Fixture& f, unsigned i, std::vector<double>* grad = nullptr) {
    const unsigned depth = f.net.loop_depth;
    const auto& fp = f.job.fp;
    const auto& pp = f.job.pp;
    auto rounded = [&](double v) { return grad ? half_round(v) : v; };
    auto w = [&](unsigned pos) { return rounded(f.weights[pos]); };
    auto bias = [&](unsigned r) { return r ? fp.b_loop_off + (r - 1) * H : fp.b_blk_off; };
    std::array<double, D> x;
    for (unsigned d = 0; d < D; ++d) {
        const float raw = std::bit_cast<_Float16>(f.obs[i * K + d]);
        x[d] = rounded(std::clamp((raw - f.mean[d]) * f.inv_std[d], -10.f, 10.f));
    }
    Vec enc;
    Vec h[5], u[4];
    for (unsigned j = 0; j < H; ++j) {
        double z = f.net.b_enc.host_ptr[j];
        for (unsigned d = 0; d < D; ++d) z += w(fp.w_enc_off + j * K + d) * x[d];
        enc[j] = z;
        h[0][j] = rounded(z * sigmoid(z));
    }
    for (unsigned r = 0; r < depth; ++r) {
        for (unsigned j = 0; j < H; ++j) {
            double z = 0;
            for (unsigned k = 0; k < H; ++k) z += w(fp.w_blk_off + j * H + k) * h[r][k];
            u[r][j] = z = (depth > 1 ? rounded(z) : z) + f.weights[bias(r) + j];
            double a = z * sigmoid(z);
            h[r + 1][j] = rounded(depth == 1 ? a : h[r][j] + f.weights[fp.g_loop_off + r * H + j] * a);
        }
    }
    Heads y;
    for (unsigned a = 0; a <= O; ++a) {
        unsigned start = a == O ? fp.w_crt_off : fp.w_act_off + a * H;
        y[a] = f.weights[a == O ? fp.b_crt_off : fp.b_act_off + a];
        for (unsigned j = 0; j < H; ++j) y[a] += h[depth][j] * w(start + j);
    }
    if (!grad) return y;

    auto& g = *grad;
    Heads dy{};
    double sum = 0, entropy = 0;
    for (unsigned a = 0; a < O; ++a) sum += std::exp(y[a]);
    for (unsigned a = 0; a < O; ++a) {
        double p = std::exp(y[a]) / sum;
        entropy -= p * std::log(p);
    }
    double ratio = std::exp(y[f.action[i]] - std::log(sum) - f.lp[i]);
    double pg = -f.adv[i] * ratio;
    double clipped = -f.adv[i] * std::clamp(ratio, 1. - pp.clip_coef, 1. + pp.clip_coef);
    for (unsigned a = 0; a < O; ++a) {
        double p = std::exp(y[a]) / sum;
        dy[a] = (clipped > pg ? 0 : pg) * ((int(a) == f.action[i]) - p)
              + pp.ent_coef * p * (std::log(p) + entropy);
    }
    double err = y[O] - f.ret[i];
    double vc = f.val[i] + std::clamp(y[O] - f.val[i], -double(pp.clip_coef), double(pp.clip_coef)) - f.ret[i];
    dy[O] = std::abs(y[O] - f.val[i]) > pp.clip_coef && vc * vc > err * err ? 0 : pp.vf_coef * err;
    g[fp.padded_params] += std::max(pg, clipped);
    g[fp.padded_params + 1] += 0.5 * std::max(err * err, vc * vc);
    g[fp.padded_params + 2] += entropy;
    g[fp.padded_params + 3] += ratio - 1 - std::log(ratio);
    g[fp.padded_params + 4] += std::abs(ratio - 1) > pp.clip_coef;
    Vec dh{};
    for (unsigned a = 0; a <= O; ++a) {
        unsigned start = a == O ? fp.w_crt_off : fp.w_act_off + a * H;
        g[a == O ? fp.b_crt_off : fp.b_act_off + a] += dy[a];
        for (unsigned j = 0; j < H; ++j) {
            g[start + j] += dy[a] * h[depth][j];
            dh[j] += dy[a] * w(start + j);
        }
    }
    for (int r = int(depth) - 1; r >= 0; --r) {
        Vec prev{};
        if (depth > 1) {
            for (double& v : dh) v = rounded(v);
            prev = dh;
        }
        for (unsigned j = 0; j < H; ++j) {
            double z = u[r][j], du = dh[j] * dsilu(z);
            if (depth > 1) {
                unsigned gate = fp.g_loop_off + r * H + j;
                g[gate] += rounded(dh[j] * z * sigmoid(z));
                du = rounded(du * f.weights[gate]);
            }
            g[bias(r) + j] += du;
            for (unsigned k = 0; k < H; ++k) {
                unsigned idx = fp.w_blk_off + j * H + k;
                g[idx] += du * h[r][k];
                prev[k] += du * w(idx);
            }
        }
        dh = prev;
    }
    for (unsigned j = 0; j < H; ++j) {
        double du = dh[j] * dsilu(enc[j]);
        g[fp.b_enc_off + j] += du;
        for (unsigned d = 0; d < D; ++d) g[fp.w_enc_off + j * K + d] += du * x[d];
    }
    return y;
}

bool check_grad(Fixture& f) {
    CpuPpo cpu(3, 64);
    cpu.run(f.job);
    std::vector<double> expected(f.partial.size());
    for (unsigned n = 0; n < N; ++n) reference(f, n / MB * B + f.perm[8 + n % MB], &expected);
    double err = 0, norm = 0, worst = 0, metrics = 0, shared = 0, gates = 0;
    auto& fp = f.job.fp;
    for (unsigned k = 0; k < fp.padded_params + 5; ++k) {
        double d = std::abs(f.partial[k] - expected[k]) / N;
        if (!std::isfinite(d)) return false;
        if (k >= fp.padded_params) { metrics = std::max(metrics, d); continue; }
        err += d * d;
        const double e = expected[k] / N;
        norm += e * e;
        worst = std::max(worst, d);
        if (k >= fp.w_blk_off && k < fp.w_blk_off + H * H) shared = std::max(shared, d);
        if (fp.loop_depth > 1 && k >= fp.g_loop_off && k < fp.g_loop_off + fp.loop_depth * H)
            gates = std::max(gates, d);
    }
    const double rel = std::sqrt(err / norm);
    std::printf("N=%u R=%u relL2=%.3g max_abs=%.3g shared=%.3g gate=%.3g metrics=%.3g\n",
                N, fp.loop_depth, rel, worst, shared, gates, metrics);
    return rel < 3e-3 && worst < 3e-3 && metrics < 3e-3;
}

bool check_export(Fixture& f, const std::string& file) {
    // Seven rows exercise a NEON group and the scalar tail in one call.
    constexpr unsigned count = 7;
    MPInferNet net{};
    MPInferState st[count]{};
    MPInferOut batch[count]{};
    float obs[count * D];
    if (!f.net.export_infer_mpw(file) || !mp_infer_load_mpw(file.c_str(), &net)) return false;
    bool ok = net.hdr.version == (f.net.loop_depth > 1 ? 6u : 5u) && net.hdr.loop_depth == f.net.loop_depth;
    for (unsigned i = 0; i < count; ++i) {
        if (!mp_infer_state_init(&net, &st[i], i + 42)) return false;
        for (unsigned d = 0; d < D; ++d) obs[i * D + d] = std::bit_cast<_Float16>(f.obs[i * K + d]);
    }
    mp_infer_step_batch(&net, st, obs, nullptr, nullptr, count, 1, batch);
    double worst = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto ref = reference(f, i);
        MPInferOut single{};
        mp_infer_step(&net, &st[i], obs + i * D, 1, 1, &single);
        for (auto* out : {&single, &batch[i]}) {
            for (unsigned a = 0; a <= O; ++a) {
                double diff = std::abs(ref[a] - (a == O ? out->value : out->head_out[a]));
                ok &= std::isfinite(diff) && diff < 2e-5;
                worst = std::max(worst, diff);
            }
        }
        mp_infer_state_free(&st[i]);
    }
    std::printf("MPW v%u R=%u max_abs=%.3g\n", net.hdr.version, net.hdr.loop_depth, worst);
    mp_infer_free(&net);
    return ok;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    bool ok = true, ran = false;
    for (auto [depth, seed] : {std::pair{1u, 13u}, {2u, 14u}, {4u, 15u}}) {
        if (argc == 3 && std::to_string(depth) != argv[2]) continue;
        ran = true;
        Fixture f(depth, seed);
        ok &= check_grad(f);
        ok &= check_export(f, std::string(argv[1]) + "/depth" + std::to_string(depth) + ".mpw");
    }
    if (!ran) return 2;
    std::puts(ok ? "CPU parity PASS" : "CPU parity FAIL");
    return ok ? 0 : 1;
}
