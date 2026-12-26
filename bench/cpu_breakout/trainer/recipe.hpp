// The trainer's command line: the Metal trainer's flags, plus --game, --inputs and --workers. This program has one recipe
// built in, so every setting must be given and must match it. A recorded command can then never claim something the run did not do.
#pragma once
#include "cpu_learner.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace recipe {
constexpr int kGames = learner::kChunks * learner::kUpdates * learner::kEnvs; // 512
constexpr int kBatch = kGames * learner::kSteps;                              // 16,384 steps a rollout
constexpr int kObservations = 118, kMaxWorkers = 10;

struct Options {
    uint64_t seed;
    int rollouts, workers;
    std::string game, log, checkpoint, network;
};

[[noreturn]] inline void refuse(const std::string &why) {
    std::fprintf(stderr, "breakout_cpu: %s\n", why.c_str());
    std::exit(2);
}

class Arguments {
  public:
    Arguments(int argc, char **argv) : words(argv + 1, argv + argc), used(words.size()) {}

    void on(const std::string &flag) { find(flag); }
    std::string text(const std::string &flag) {
        const size_t at = find(flag) + 1;
        if (at >= words.size() || used[at]) refuse(flag + " needs a value");
        used[at] = true;
        return words[at];
    }
    void word(const std::string &flag, const std::string &built_in) {
        const std::string given = text(flag);
        if (given != built_in) refuse(flag + " " + given + ": this trainer only does " + built_in);
    }
    void number(const std::string &flag, float built_in) {
        const std::string given = text(flag);
        if (parse(flag, given) != built_in) refuse(flag + " " + given + ": this trainer only does " + std::to_string(built_in));
    }
    uint64_t whole(const std::string &flag, uint64_t lowest, uint64_t highest) {
        const std::string given = text(flag);
        char *end = nullptr;
        const uint64_t v = std::strtoull(given.c_str(), &end, 10);
        if (given.empty() || given[0] < '0' || given[0] > '9' || *end || v < lowest || v > highest) refuse(flag + " " + given + " is out of range");
        return v;
    }
    // "1x0.25,1x1,...,108x0.003": one value for each of the game's observations.
    void scales(const std::string &flag, float (*built_in)(int)) {
        const std::string given = text(flag);
        int seen = 0;
        for (size_t from = 0; from <= given.size();) {
            const size_t comma = std::min(given.find(',', from), given.size()), times = given.find('x', from);
            if (times == std::string::npos || times >= comma) refuse(flag + " has a bad entry");
            int count = 0;
            const char *stop_count = given.data() + times;
            const auto parsed = std::from_chars(given.data() + from, stop_count, count);
            if (parsed.ec != std::errc{} || parsed.ptr != stop_count || count < 1 || count > kObservations - seen)
                refuse(flag + " has a bad count");
            const float value = parse(flag, given.substr(times + 1, comma - times - 1));
            for (const int stop = seen + count; seen < stop; ++seen)
                if (value != built_in(seen)) refuse(flag + " differs from the built-in recipe at observation " + std::to_string(seen));
            from = comma + 1;
        }
        if (seen != kObservations) refuse(flag + " must cover all 118 observations");
    }
    void finish() const {
        for (size_t i = 0; i < words.size(); ++i)
            if (!used[i]) refuse(words[i] + " is not something this trainer does");
    }

  private:
    std::vector<std::string> words;
    std::vector<bool> used;
    size_t find(const std::string &flag) {
        size_t at = words.size();
        for (size_t i = 0; i < words.size(); ++i)
            if (words[i] == flag && !used[i]) {
                if (at != words.size()) refuse(flag + " is given twice");
                at = i;
            }
        if (at == words.size()) refuse(flag + " is missing");
        used[at] = true;
        return at;
    }
    static float parse(const std::string &flag, const std::string &given) {
        char *end = nullptr;
        const float v = std::strtof(given.c_str(), &end);
        if (given.empty() || *end) refuse(flag + " " + given + " is not a number");
        return v;
    }
};

inline Options parse(int argc, char **argv) {
    using namespace learner;
    Arguments a(argc, argv);
    Options o;
    o.seed = a.whole("--seed", 0, UINT64_MAX / 2);
    const uint64_t steps = a.whole("--total-steps", kBatch, uint64_t(kBatch) * 512);
    if (steps % kBatch) refuse("--total-steps must be a whole number of rollouts of 16384 steps");
    o.rollouts = int(steps / kBatch);
    o.workers = int(a.whole("--workers", 1, kMaxWorkers));
    o.game = a.text("--game"), o.log = a.text("--log"), o.checkpoint = a.text("--save"), o.network = a.text("--export-infer");
    a.word("--arch", "mlp"), a.word("--opt", "muon"), a.word("--lr-schedule", "cosine");
    a.word("--muon-input-pair", std::to_string(kPairA) + "," + std::to_string(kPairB));
    for (const char *flag : {"--clamp-rewards", "--gae-recompute", "--no-adv-norm", "--no-tui", "--fp32"}) a.on(flag);
    a.number("--num-envs", kGames), a.number("--bptt", kSteps), a.number("--layers", 1), a.number("--hidden", kHid);
    a.number("--inputs", kIn), a.number("--epochs", 1), a.number("--minibatches", kUpdates);
    a.number("--muon-momentum", kMomentum), a.number("--muon-lr", kMuonRate), a.number("--lr", kAdamRate);
    a.number("--gamma", kGamma), a.number("--gae-lambda", kLambda), a.number("--clip-coef", kClip), a.number("--vf-coef", kValueCoef);
    a.number("--ent-coef", kEntropy), a.number("--max-grad-norm", kMaxNorm), a.number("--vf-clip-coef", kValueClip);
    a.number("--muon-input-l1", kInputL1);
    a.scales("--muon-input-gains", input_gain), a.scales("--muon-input-init", start_scale);
    a.finish();
    return o;
}
} // namespace recipe
