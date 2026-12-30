#include "drive.hpp"
#include "decision.hpp"
#include <charconv>
#include <cstdlib>
#include <unistd.h>

namespace drive {
namespace {
static_assert(kHold == DRIVE_PLAN_HOLD && kHorizon == DRIVE_PLAN_HORIZON);

int train(uint32_t iterations, uint32_t seed, const std::string& out) {
    mp::MetalCtx ctx;
    if (!ctx.init(false)) return 1;
    mp::EngineConfig cfg;
    cfg.env_metal_path = ctx.locate_shader_dir() + "/../examples/gpu_drive_ppo.metal";
    cfg.arch_type = ARCH_MLP;
    cfg.num_layers = 1;
    cfg.hidden_size = 64;
    cfg.seed = seed;
    // A 512-episode metrics window covers a full fresh/replay cycle.
    cfg.num_envs = 128;
    cfg.bptt_horizon = 8;
    cfg.total_steps = uint64_t(iterations) * cfg.num_envs * cfg.bptt_horizon;
    cfg.gamma = 0.0f;  // each root is one independent decision
    cfg.no_tui = true;

    // The general trainer can succeed even if its optional final export fails.
    // Stage in a unique directory so a previous policy can never mask that.
    std::string dir = out + "/.training-XXXXXX";
    if (!mkdtemp(dir.data())) { std::perror("drive train"); return 1; }
    cfg.log_path = dir + "/train.jsonl";
    cfg.export_infer_path = dir + "/policy.mpw";
    cfg.save_path = dir + "/policy.ckpt";
    const mp::TrainResult result = mp::run_ppo_training(ctx, cfg);
    // Each decision terminates exactly one episode. The episode counter comes
    // from the device, independently of the trainer's iteration counter.
    if (!result.success || result.final_metrics.total_steps != cfg.total_steps ||
        result.final_metrics.total_episodes != cfg.total_steps) {
        std::fprintf(stderr, "Drive PPO training did not finish. Check %s\n", dir.c_str());
        return 1;
    }
    Decision probe;
    std::string err;
    if (!probe.prepare(cfg.export_infer_path, 31, 6.0f, 1, &err)) {
        std::fprintf(stderr, "Drive policy export failed in %s: %s\n", dir.c_str(), err.c_str());
        return 1;
    }
    for (const char* name : {"train.jsonl", "policy.ckpt", "policy.mpw"}) {
        if (std::rename((dir + "/" + name).c_str(), (out + "/" + name).c_str())) {
            std::perror(name);
            return 1;
        }
    }
    rmdir(dir.c_str());
    std::printf("Drive PPO trained on %llu decisions. Policy and training log in %s\n",
                (unsigned long long)cfg.total_steps, out.c_str());
    return 0;
}

int plan(const std::string& file, uint32_t count, uint32_t seed, float back, const std::string& out) {
    std::string err;
    Decision d;
    Session s;
    futures::Engine search, held;
    const auto fail = [&](const char* why) {
        std::fprintf(stderr, "drive plan: %s %s\n", why, err.c_str());
        return 1;
    };
    if (!d.prepare(file, seed, back, count, &err)) return fail("cannot propose maneuvers");
    const uint32_t n = uint32_t(d.actions.size()), lanes = n * kResponses;
    if (!s.open(&err) || !s.engine(&search, lanes, lanes, kHorizon, &err) ||
        !s.engine(&held, kResponses + kUnseen, 1, kHorizon, &err)) return fail("cannot initialize Metal");
    const DriveConfig cfg = {kHold, host::DRIVE_SCRIPTED};
    futures::Request q;
    q.root = &d.root; q.config = &cfg; q.actions = d.actions.data();
    q.horizon = kHorizon; q.candidates = n; q.scenarios = kResponses; q.trace = true;
    if (!search.explore(q, &err)) return fail("planning search failed");
    const auto* rows = search.results<DriveResult>();
    if (!d.select(rows) || d.chosen != search.winner.candidate ||
        d.totals[d.chosen].failures != search.winner.failures || d.totals[d.chosen].score != search.winner.score)
        return fail("Metal and host disagree on the selected maneuver");

    // Run just the selected command on the 16 reserved response IDs. A
    // subset request cannot produce a winner or affect the search above.
    uint32_t ids[kUnseen];
    for (uint32_t i = 0; i < kUnseen; ++i) ids[i] = kResponses + i;
    q.actions = &d.actions[d.chosen]; q.candidates = 1; q.scenarios = kResponses + kUnseen;
    q.ids = ids; q.count = kUnseen; q.trace = false;
    if (!held.explore(q, &err)) return fail("held-out evaluation failed");
    if (!save_root(out + "/root.bin", d.root) || !d.save(out, rows, held.results<DriveResult>() + kResponses))
        return fail("could not save plan or invalid result");

    std::vector<uint32_t> maneuvers;
    for (const auto& p : d.proposals) maneuvers.push_back(p.action);
    std::vector<DriveWorld> parent;
    cpu_branch(d.root, {0, 0}, {kHold, host::DRIVE_HOLD}, 0, kHorizon, &parent);
    char title[96];
    std::snprintf(title, sizeof title, "PPO, seed %u, adjacent lane shifted back %.4g m", seed, back);
    if (!write_replay(out + "/replay.html", title, d.root, parent, search,
                      cfg, d.chosen * kResponses, kHorizon, &maneuvers, count)) return fail("could not save replay");
    const auto& best = d.totals[d.chosen];
    std::printf("%u PPO proposals and %u fallbacks. Selected maneuver #%u (%s), %u/%u failures, %u goals.\n"
                "Held-out outcomes in %s/summary.json. Replay in %s/replay.html\n", count, n - count,
                maneuvers[d.chosen], d.proposals[d.chosen].fallback ? "fallback" : "PPO",
                best.failures, kResponses, best.goals, out.c_str(), out.c_str());
    return 0;
}
}  // namespace

int policy_command(int argc, char** argv, const std::string& out) {
    const bool training = !std::strcmp(argv[2], "train");
    uint32_t seed = training ? 42 : 202, iterations = 64, count = 6;
    float back = 6.0f;
    std::string file;
    for (int i = 3; i < argc; i += 2) {
        const std::string key = argv[i], value = argv[i + 1];
        const auto number = [&](uint32_t& x, uint32_t low, uint32_t high) {
            const char* end = value.data() + value.size();
            const auto r = std::from_chars(value.data(), end, x);
            return r.ec == std::errc() && r.ptr == end && x >= low && x <= high;
        };
        if (key == "--out") continue;
        if (key == "--seed" && number(seed, 0, training ? UINT32_MAX : 0x7fffffffu)) continue;
        if (training && key == "--iterations" && number(iterations, 1, 1000000)) continue;
        if (!training && key == "--proposals" && number(count, 1, DRIVE_PLAN_ACTIONS)) continue;
        if (!training && key == "--policy") { file = value; continue; }
        if (!training && key == "--back") {
            char* end = nullptr;
            back = std::strtof(value.c_str(), &end);
            if (end != value.c_str() && !*end && back >= 0 && back <= 12) continue;
        }
        std::fprintf(stderr, "invalid drive %s option or value: %s %s\n", argv[2], argv[i], argv[i+1]);
        return 2;
    }
    if (training) return train(iterations, seed, out);
    if (file.empty()) { std::fprintf(stderr, "drive plan needs --policy file.mpw\n"); return 2; }
    return plan(file, count, seed, back, out);
}
}  // namespace drive
