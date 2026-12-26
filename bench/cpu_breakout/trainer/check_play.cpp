// Checks what the trainer does while it plays real games, against the same math in 64-bit arithmetic: the value and the
// log-probability it stores, and whether it draws actions as often as their probabilities say. The learner must then see
// the same policy, not a changed one.
#define main trainer_main
#include "breakout_cpu.cpp"
#undef main
#include "slow_network.hpp"

#include <random>

namespace {
constexpr int kGames = 8, kRollouts = 10; // blocks of games, and rollouts played with each
constexpr double kLimit = 1e-5, kUnlikely = 4.5; // largest error in a stored number, and standard deviations from the expected count

bool passed(bool ok, const char *what, double found, double limit) {
    std::printf("%s  %s: %.1e, limit %.1e\n", ok ? "pass" : "FAIL", what, found, limit);
    return ok;
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 2) fail("usage: check_play GAME_FOLDER");
    auto s = std::make_unique<Shared>();
    Worker worker(*s, 11, argv[1]);
    start_weights(s->net, 11);
    std::mt19937 rng(12);
    // Fresh weights have no offsets and no preferences, which would hide a missing offset or two swapped actions.
    auto disturb = [&](auto &weights, float size) {
        std::normal_distribution<float> d(0, size);
        for (float &w : weights) w += d(rng);
    };
    disturb(s->net.we, .5f), disturb(s->net.be, 1), disturb(s->net.wb, .3f), disturb(s->net.bb, 1), disturb(s->net.wh, .5f), disturb(s->net.bh, .5f);
    double value_error = 0, logp_error = 0, surprise = 0, variance = 0, favourite = 0, moved = 0;
    double drawn[kAct]{}, expected[kAct]{}, count_variance[kAct]{};
    Stats stats{};
    Net grad{};
    for (int b = 0; b < kGames; ++b) worker.player.reset(*s, b, 11);
    for (s->rollout = 0; s->rollout < kRollouts; ++s->rollout)
        for (int b = 0; b < kGames; ++b) {
            worker.player.play(*s, b, 11);
            const Block &k = s->block[b];
            for (int t = 0; t < kSteps; ++t)
                for (int e = 0; e < kEnvs; ++e) {
                    const Pass r = forward(s->net, k.x[t][e]);
                    const double top = std::max({r.y[0], r.y[1], r.y[2]});
                    double z = 0, mean = 0, square = 0;
                    for (int a = 0; a < kAct; ++a) z += std::exp(r.y[a] - top);
                    for (int a = 0; a < kAct; ++a) {
                        const double lp = r.y[a] - top - std::log(z), p = std::exp(lp);
                        mean += p * lp, square += p * lp * lp, drawn[a] += k.action[t][e] == a, expected[a] += p, count_variance[a] += p * (1 - p);
                    }
                    const double lp = r.y[k.action[t][e]] - top - std::log(z);
                    surprise += lp - mean, variance += square - mean * mean, favourite += 1 / z;
                    value_error = std::max(value_error, std::abs(k.value[t][e] - r.y[kAct]));
                    logp_error = std::max(logp_error, std::abs(k.logp[t][e] - lp));
                    if (t) moved += k.x[t][e][2] != k.x[t - 1][e][2];
                }
            gradient({k.x[0][0], k.logp[0], k.value[0], k.reward[0], k.done[0], k.action[0]}, s->net, *worker.scratch, grad, stats);
        }
    const double samples = double(kGames) * kRollouts * kRows;
    double farthest = std::abs(surprise) / std::sqrt(variance);
    for (int a = 0; a < kAct; ++a) farthest = std::max(farthest, std::abs(drawn[a] - expected[a]) / std::sqrt(count_variance[a]));
    std::printf("%.0f moves in real games, actions drawn %.0f, %.0f and %.0f times, the likeliest has probability %.2f on average\n", samples,
                drawn[0], drawn[1], drawn[2], favourite / samples);
    bool ok = passed(value_error <= kLimit, "stored value, worst error", value_error, kLimit);
    ok &= passed(logp_error <= kLimit, "stored log-probability, worst error", logp_error, kLimit);
    ok &= passed(farthest <= kUnlikely, "drawn actions, standard deviations from the policy's probabilities", farthest, kUnlikely);
    ok &= passed(std::abs(stats.kl) / samples <= kLimit && stats.clipped == 0, "change of policy the learner sees before any update", std::abs(stats.kl) / samples, kLimit);
    ok &= passed(moved > samples / 2, "steps in which the ball did not move", samples - moved, samples / 2);
    return ok ? 0 : 1;
}
