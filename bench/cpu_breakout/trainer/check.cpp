// Checks the CPU learner against the same math done one sample at a time in 64-bit arithmetic: every gradient, every sum
// for the training log, and Muon's orthogonal step. Exit status 0 only if all of them agree.
#include "slow_network.hpp"

#include <cstdio>
#include <memory>
#include <random>
#include <vector>

using namespace learner;
namespace {
constexpr double kLimit = 1e-4;

struct Batch { // made-up samples with the real shape, wide enough to reach both ends of the policy clip and the value clip
    std::vector<float> x, old_logp, old_value, reward, done;
    std::vector<int32_t> action;
    explicit Batch(unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> u(0, 1);
        const size_t n = size_t(kChunks) * kRows;
        x.resize(n * kStride), old_logp.resize(n), old_value.resize(n), reward.resize(n), done.resize(n), action.resize(n);
        for (size_t i = 0; i < n; ++i) {
            for (int c = 0; c < kIn; ++c) x[i * kStride + c] = c < 10 ? 2 * u(rng) - 1 : float(u(rng) < .3f);
            old_logp[i] = std::log(1.f / 3) + 4 * (u(rng) - .5f);
            old_value[i] = u(rng) - .5f + (u(rng) < .1f ? 6.f : 0) - (u(rng) < .1f ? 6.f : 0);
            reward[i] = u(rng) < .05f, done[i] = u(rng) < .01f, action[i] = int(u(rng) * 2.999f);
        }
    }
    Samples block(int c) const {
        const size_t at = size_t(c) * kRows;
        return {&x[at * kStride], &old_logp[at], &old_value[at], &reward[at], &done[at], &action[at]};
    }
};
Net random_net(unsigned seed) {
    Net n;
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0, .15f);
    for (int i = 0; i < kParams; ++i) n.we[i] = d(rng);
    return n;
}
struct Slow {
    std::vector<double> grad = std::vector<double>(kParams);
    double policy = 0, value = 0, entropy = 0, kl = 0, clipped = 0;
    int low = 0, high = 0, flat = 0; // how often each clip was reached
};
void backward(const Net &n, const Pass &r, const double *dy, std::vector<double> &grad) {
    double *gwe = grad.data(), *gbe = gwe + kIn * kHid, *gwb = gbe + kHid, *gbb = gwb + kHid * kHid, *gwh = gbb + kHid, *gbh = gwh + kHid * kOut;
    double g1[kHid], g0[kHid];
    for (int j = 0; j < kHid; ++j) {
        g1[j] = 0;
        for (int o = 0; o < kOut; ++o) g1[j] += dy[o] * n.wh[j * kOut + o], gwh[j * kOut + o] += r.h1[j] * dy[o];
        g1[j] *= slope(r.u1[j]), gbb[j] += g1[j];
    }
    for (int o = 0; o < kOut; ++o) gbh[o] += dy[o];
    for (int k = 0; k < kHid; ++k) {
        g0[k] = 0;
        for (int j = 0; j < kHid; ++j) g0[k] += g1[j] * n.wb[k * kHid + j], gwb[k * kHid + j] += r.h0[k] * g1[j];
        g0[k] *= slope(r.u0[k]), gbe[k] += g0[k];
    }
    for (int k = 0; k < kIn; ++k)
        for (int j = 0; j < kHid; ++j) gwe[k * kHid + j] += r.x[k] * g0[j];
}
// One game's 32 steps, last to first: returns, the PPO loss, its log sums and its gradient.
void slow_game(const Net &n, const Samples &b, int e, Slow &out) {
    std::vector<Pass> rows;
    for (int t = 0; t < kSteps; ++t) rows.push_back(forward(n, b.x + (t * kEnvs + e) * kStride));
    double a = 0;
    for (int t = kSteps - 1; t >= 0; --t) {
        const Pass &r = rows[t];
        const int i = t * kEnvs + e;
        const double alive = 1 - b.done[i], v = r.y[kAct], gamma = kGamma;
        a = t == kSteps - 1 ? 0 : b.reward[i] + gamma * alive * rows[t + 1].y[kAct] - v + gamma * kLambda * alive * a;
        const double ret = a + v, top = std::max({r.y[0], r.y[1], r.y[2]});
        double p[kAct], lp[kAct], z = 0, entropy = 0, dy[kOut];
        for (int o = 0; o < kAct; ++o) z += std::exp(r.y[o] - top);
        for (int o = 0; o < kAct; ++o) lp[o] = r.y[o] - top - std::log(z), p[o] = std::exp(lp[o]), entropy -= p[o] * lp[o];
        const double change = lp[b.action[i]] - b.old_logp[i], ratio = std::exp(change), lo = 1. - kClip, hi = 1. + kClip;
        const double plain = a * ratio, clipped = a * std::clamp(ratio, lo, hi), gl = plain <= clipped ? -plain : 0;
        for (int o = 0; o < kAct; ++o) dy[o] = gl * ((o == b.action[i]) - p[o]) + kEntropy * p[o] * (lp[o] + entropy);
        const double old = b.old_value[i], capped = old + std::clamp(v - old, -double(kValueClip), double(kValueClip)) - ret, diff = v - ret;
        const bool flat = std::abs(v - old) > kValueClip && capped * capped > diff * diff;
        dy[kAct] = flat ? 0 : kValueCoef * diff;
        out.policy -= std::min(plain, clipped), out.value += .5 * (flat ? capped * capped : diff * diff), out.entropy += entropy;
        out.kl += ratio - 1 - change, out.clipped += std::abs(ratio - 1) > kClip;
        out.low += ratio < lo, out.high += ratio > hi, out.flat += flat;
        backward(n, r, dy, out.grad);
    }
}
bool agrees(const char *what, double worst, double largest) {
    const double error = worst / largest;
    std::printf("%s  %-14s worst relative error %.1e, limit %.0e\n", error <= kLimit ? "pass" : "FAIL", what, error, kLimit);
    return error <= kLimit;
}
bool check_gradients_and_sums() {
    const Batch b(1);
    const Net n = random_net(2);
    auto scratch = std::make_unique<Scratch>();
    Net fast{};
    Stats stats{};
    Slow slow;
    for (int c = 0; c < kChunks; ++c) {
        gradient(b.block(c), n, *scratch, fast, stats);
        for (int e = 0; e < kEnvs; ++e) slow_game(n, b.block(c), e, slow);
    }
    const struct { const char *name; int count; } parts[] = {{"encoder", kIn * kHid}, {"encoder bias", kHid}, {"block", kHid * kHid},
                                                             {"block bias", kHid}, {"heads", kHid * kOut}, {"head bias", kOut}};
    bool ok = true;
    int at = 0;
    for (const auto &p : parts) {
        double worst = 0, largest = 0;
        for (int i = at; i < at + p.count; ++i) worst = std::max(worst, std::abs(slow.grad[i] - fast.we[i])), largest = std::max(largest, std::abs(slow.grad[i]));
        at += p.count, ok &= agrees(p.name, worst, largest);
    }
    const struct { const char *name; double fast, slow; } sums[] = {{"policy loss", stats.policy, slow.policy}, {"value loss", stats.value, slow.value},
        {"entropy", stats.entropy, slow.entropy}, {"kl", stats.kl, slow.kl}, {"clipped", stats.clipped, slow.clipped}};
    for (const auto &q : sums) ok &= agrees(q.name, std::abs(q.fast - q.slow), std::abs(q.slow));
    const bool reached = slow.low && slow.high && slow.flat;
    std::printf("%s  clips reached: policy low %d, policy high %d, value %d of %d samples\n", reached ? "pass" : "FAIL", slow.low, slow.high, slow.flat, kChunks * kRows);
    return ok && reached;
}
// Muon's result has singular values near 1, so its smaller side times itself is near the identity.
bool check_orthogonal_step() {
    constexpr double kFar = .3; // five steps with these coefficients land between about 0.7 and 1.2
    std::vector<float> x(size_t(kIn) * kHid);
    std::mt19937 rng(5);
    std::normal_distribution<float> d;
    for (auto &v : x) v = d(rng);
    orthogonalise(x.data(), kIn, kHid);
    const bool wide = kIn < kHid;
    const int small = wide ? kIn : kHid, large = wide ? kHid : kIn;
    double off = 0;
    for (int i = 0; i < small; ++i)
        for (int j = 0; j < small; ++j) {
            double dot = 0;
            for (int k = 0; k < large; ++k) dot += wide ? double(x[i * kHid + k]) * x[j * kHid + k] : double(x[k * kHid + i]) * x[k * kHid + j];
            off = std::max(off, std::abs(dot - (i == j)));
        }
    std::printf("%s  orthogonal step, worst distance from the identity %.2f, limit %.1f\n", off <= kFar ? "pass" : "FAIL", off, kFar);
    return off <= kFar;
}
} // namespace
int main() {
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    std::printf("%d of the game's 118 observations\n", kIn);
    const bool gradients = check_gradients_and_sums(), step = check_orthogonal_step();
    return gradients && step ? 0 : 1;
}
