#pragma once
#include "types.h"
#include "compact.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace learners {

[[noreturn]] inline void fail(const std::string& message) {
    std::fprintf(stderr,"[learners] %s\n",message.c_str());
    std::exit(2);
}

inline int round16(int x) { return (x+15)&~15; }

// The largest population covered by the index, stream and checkpoint
// audit in bench/learners/TEN_THOUSAND.md. Memory is a separate limit.
inline constexpr int MaxLearners = 16384;

enum Strategy { Independent, Halving, Evolution, PBT };

struct Search {
    int strategy = Independent, rounds = 0, eta = 0;
    std::vector<int> widths, depths, horizons, batches, opts;
    bool requested() const {
        return strategy || rounds || eta || !widths.empty() || !depths.empty() ||
               !horizons.empty() || !batches.empty() || !opts.empty();
    }
};

struct Config {
    int task = mg::Empty8;
    int learners = 1, envs = 16, steps = 100000, stopAt = 0;
    int width = 64, layers = 2, horizon = 64, epochs = 2, batches = 1;
    int batchSize = 0, episodes = 100, groups = 2, queue = 2, chunk = 0;
    int tileRows = 32, tileColumns = 32, backColumns = 64;
    int mode = Train, obs = Full, encoding = Relative;
    bool recurrent = false, half = false, random = false;
    bool history = false, items = false, refresh = false, traceEval = false;
    bool pinnedGroups = false;
    bool profile = false, sequential = false, dashboard = false, dry = false;
    bool sweep = false, zeroValue = false, interaction = false;
    std::vector<float> actionBias;
    std::array<float,4> initialGain{3.2f,4.f,1.f,4.f};
    bool hold = false, lookupPoses = true, projections = true, fuseTemporal = true, warmLevels = true, compact = true;
    int focus = 0;
    std::string snapshot;
    Search search;
    std::string save, resume, json, dump, hpFile, seeds;
    std::vector<int> marks;
    // Each entry gives the rollout's minimum starting decision and
    // the number of PPO epochs to use from that point forward.
    std::vector<std::array<int,2>> epochSchedule;
    int epochsAt(int start) const {
        auto it = std::upper_bound(epochSchedule.begin(),epochSchedule.end(),start,
            [](int t, const std::array<int,2>& entry) { return t < entry[0]; });
        return it == epochSchedule.begin() ? epochs : it[-1][1];
    }
    bool usesReplay() const {
        if (epochs > 1 || batches > 1) return true;
        for (auto counts : epochSchedule) if (counts[1] > 1) return true;
        return false;
    }
    Hyper defaults{1, AdamW, 1, 1, .003f, .01f, .2f, .99f, .95f, .5f,
                   .5f, 0.f, .9f, .999f, 1e-5f, .95f};
    std::vector<Hyper> hyper;

    mg::Spec game() const { return mg::registry[task].spec; }
    const char* taskName() const { return mg::registry[task].name; }
    bool joinTemporal() const { return fuseTemporal && recurrent && layers == 1 && width <= 32; }
    // Last potentially nonzero eight-wide block of the 96-channel
    // relative encoder. These tasks have no mission object arguments.
    // Their only objects besides walls and the agent are a goal and, in MultiRoom, a door.
    // The saved model always keeps the full input width.
    int denseInputs(int d) const {
        if (encoding != Relative || history || obs != Full) return d;
        switch (task) {
        case mg::Empty5: case mg::Empty8: case mg::Empty16:
        case mg::FourRooms: case mg::SimpleCrossing: return 56;
        case mg::MultiRoom: return 64;
        default: return d;
        }
    }
    bool memoryCamera() const {
        return lookupPoses && mode == Train && task == mg::Memory &&
               recurrent && layers == 1 && (width == 16 || width == 32) &&
               encoding == Relative && obs == Ego && history;
    }
    bool cachePoses() const {
        bool fixed = task == mg::Empty5 || task == mg::Empty8 || task == mg::Empty16;
        if (memoryCamera()) return true;
        return lookupPoses && !refresh && !items && !history && fixed && mode == Train && encoding != Compact && obs == Full;
    }
    // Build upcoming levels in their own pass. Only FourRooms has fixed
    // walls, a small patch per level and resets that dominate a rollout.
    bool prepareLevels() const { return warmLevels && mode == Train && task == mg::FourRooms; }
    // Store only the inputs that FourRooms can fill. Dumps keep the
    // ordinary layout, and Muon works on whole matrices.
    bool compactInputs() const {
        return compact && mode == Train && task == mg::FourRooms && encoding == Relative && obs == Full &&
               !recurrent && !history && !items && dump.empty() && !hasMuon();
    }
    int poses() const {
        return round16(4*(game().w-2)*(game().h-2)*(memoryCamera() ? 4 : 1));
    }
    bool projectPoses() const {
        return projections && cachePoses() && !recurrent && width%(groups*8) == 0 &&
               envs*horizon/batches >= poses();
    }
    // Occupancy depends on the number of independent policies actually
    // dispatched together. Neither choice changes the recorded samples.
    int concurrent() const { return sequential ? 1 : learners; }
    int foldedGroups() const {
        if (!projectPoses() || layers != 1 || width != 16 || encoding != Relative ||
            !half || tileRows != 32 || tileColumns != 32 || backColumns != 64) return 0;
        return concurrent() < 32 ? 2 : 1;
    }
    int rollGroups() const {
        // Use a single SIMD group per sixteen games only for these tasks at large batch sizes.
        bool single = task == mg::DynamicObstacles || task == mg::MultiRoom || task == mg::LavaGap || task == mg::Unlock ||
                      task == mg::Fetch || task == mg::PutNear || task == mg::SimpleCrossing;
        if (!pinnedGroups && mode == Train && single &&
            obs == Full && encoding == Relative && !recurrent && layers == 1 &&
            width == 32 && half && concurrent() >= 256) return 1;
        return groups;
    }
    bool splitReplay() const {
        if (mode != Train || recurrent || projectPoses() || width > 32 || layers != 1) return false;
        // A short time tile exposes parallel work on small grids. With
        // wider inputs, it also reduces pressure on the resident weights.
        return concurrent() <= 32 || rollGroups() == 1 ||
               (items && (concurrent() <= 64 || concurrent() >= 256));
    }
    // How much of a learning pass runs in one dispatch. 0: nothing. 1: second and later passes. 2: every pass.
    // 3: every pass with its Adam step. Weights and results have the same bits at every level.
    int onePass = 3;
    bool plainAdam() const {
        for (const auto& h : hyper) if (h.optimizer == Muon || h.weightDecay != 0.f) return false;
        return true;
    }
    int passLevel() const {
        if (headBlock() != 32 || !half || batches != 1 || refresh || items || !dump.empty()) return 0;
        // The compact encoder can scale with the whole image. Its gradients
        // need not fit in the single threadgroup used for a fused pass.
        if (encoding == Compact) return 0;
        return plainAdam() ? onePass : std::min(onePass,2);
    }
    int headBlock() const {
        if (mode != Train || concurrent() < 128 || projectPoses() || recurrent || layers != 1 || width != 32 ||
            tileRows != 32 || tileColumns != 32 || backColumns != 64) return 0;
        return 32;
    }
    bool paddedColumns() const {
        return half && items && !history && headBlock() != 0;
    }
    int observationLanes() const {
        if (mode == Train && !half && !recurrent && layers == 1 && width == 32 &&
            items && !history && obs == Full && concurrent() >= 128) return 16;
        return 1;
    }
    bool hasMuon() const {
        for (const auto& h : hyper) if (h.optimizer == Muon) return true;
        return false;
    }
};

// Mirrors shaders/learners/layout.metal. Counts include padding. No
// padded environment is launched, sampled or included in a denominator.
struct Shape {
    int h, d, x, n, a, q, rows, b, slots, headParam, params, acts, deltas, hidden;
    // Search can replace the last Muon or weight-decayed learner. The
    // dispatches and input layout must still match the compiled kernels.
    const int passLevel;
    const bool muon;
    bool compactInputs() const { return x != d; }

    explicit Shape(const Config& c) : passLevel(c.passLevel()),muon(c.hasMuon()) {
        auto s = c.game();
        bool ego = c.obs == Ego || c.obs == EgoRGB;
        int symbols = ego ? 49 : s.w*s.h;
        d = c.encoding == Objects ? 160 : c.encoding == Relative ? 96 : round16(12+symbols*(c.obs >= RGB ? 3 : 1));
        if (c.history) d += 32;
        if (c.items) d += 16;
        x = c.compactInputs() ? int(LiveInputs) : d;    // stored input columns
        h = c.width;
        n = c.layers+int(c.recurrent);
        a = s.actions;
        q = c.recurrent ? 3*h : h;
        rows = round16(c.envs);
        b = rows*c.horizon;
        slots = b+rows;
        headParam = h*(d+1)+(n-1)*q*(h+1);
        params = headParam+8*(h+1);
        acts = slots*(x+n*h);
        deltas = b*(h+(n-1)*q+8);
        hidden = c.recurrent ? (n-1)*h : 1;
    }
    int inDim(int i) const { return i == 0 ? d : h; }
    int outDim(int i) const { return i == n ? 8 : i == 0 ? h : q; }
    int matrix(int i) const { return i == 0 ? 0 : h*(d+1)+(i-1)*q*(h+1); }
};

inline std::vector<std::string> split(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    size_t i = 0;
    do {
        auto j = s.find(sep,i);
        out.push_back(s.substr(i,j-i));
        if (j == std::string::npos) break;
        i = j+1;
    } while (true);
    return out;
}

inline uint integer(const std::string& s, uint hi = 2147483647u) {
    uint result;
    auto end = s.data()+s.size();
    auto [p,err] = std::from_chars(s.data(),end,result);
    if (err != std::errc{} || p != end || result > hi) fail("Invalid integer " + s);
    return result;
}

inline float number(const std::string& s) {
    char* end;
    errno = 0;
    double d = std::strtod(s.c_str(),&end);
    if (s.empty() || *end || errno || !std::isfinite(float(d))) fail("Invalid number " + s);
    return float(d);
}

inline int lookup(std::string_view arg, std::initializer_list<std::string_view> choices) {
    int i = 0;
    for (auto v : choices) {
        if (arg == v) return i;
        ++i;
    }
    fail("Unrecognized option value " + std::string(arg));
}

inline void validateHyper(const Hyper& h) {
    if (!(h.lr > 0 && h.lr <= 1 && h.clip > 0 && h.clip <= 1 &&
          h.entropy >= 0 && h.entropy <= 1 && h.gamma >= 0 && h.gamma <= 1 &&
          h.lambda >= 0 && h.lambda <= 1 && h.vf >= 0 && h.vf <= 100 &&
          h.maxNorm > 0 && h.maxNorm <= 1000 && h.weightDecay >= 0 && h.weightDecay <= 1 &&
          h.beta1 >= 0 && h.beta1 < 1 && h.beta2 >= 0 && h.beta2 < 1 &&
          h.eps > 0 && h.eps <= 1 && h.momentum >= 0 && h.momentum < 1 &&
          h.decay <= 1 && h.normalize <= 1 && h.optimizer <= Muon))
        fail("Invalid PPO or optimizer hyperparameter for seed "+std::to_string(h.seed));
}

inline void validateShape(Config& c) {
    if (!c.actionBias.empty() && int(c.actionBias.size()) != c.game().actions)
        fail("Provide exactly one initial bias per action");
    if (c.items && c.encoding != Objects)
        fail("Item memory requires the objects encoder");
    if (c.history && c.encoding == Compact)
        fail("Observation history requires a symbolic relative or objects encoder");
    if (c.interaction && (c.encoding != Objects || c.recurrent || c.layers != 1 || c.game().actions != 7))
        fail("--interaction-init needs a one-layer MLP with the objects encoder and seven actions");
    if (c.width < 16 || c.width > 128 || c.width%16 || c.layers < 1 || c.layers > 4)
        fail("Use a multiple of 16 from 16 to 128 hidden units and 1..4 layers");
    if (!c.horizon || c.horizon > 512 || !c.epochs || c.epochs > 32 ||
        c.groups < 1 || c.groups > 8 || !c.queue || c.queue > 8 || c.chunk > 512)
        fail("Invalid horizon, epoch count, rollout group count or queue depth");
    if (c.batchSize) {
        if (c.batches != 1 || c.batchSize%c.envs || (c.envs*c.horizon)%c.batchSize)
            fail("Minibatch size must divide the rollout and contain whole environment rows");
        c.batches = c.envs*c.horizon/c.batchSize;
    }
    if (c.batches < 1 || c.horizon%c.batches)
        fail("Minibatches must divide the rollout horizon");
    if (c.refresh && (c.recurrent || c.batches != 1))
        fail("--refresh-gae requires one full minibatch and a feedforward network");
}

// A partial time row always starts at lane zero, including after
// evaluation. Bound the busiest lane rather than the population mean.
inline void validateLaneBudget(const Config& c, const std::vector<int>& targets,
                               int prior = 0, uint used = 0) {
    uint64_t draws = used;
    for (int t : targets) {
        if (t <= prior) continue;
        draws += (int64_t(t)-prior+c.envs-1)/c.envs;
        prior = t;
    }
    if (draws >= (1u<<23))
        fail("Too many decisions on one lane after accounting for partial rollouts");
}

inline void validate(Config& c) {
    if (c.learners < 1 || c.learners > MaxLearners)
        fail("Train 1.."+std::to_string(MaxLearners)+" learners in one process, not "+std::to_string(c.learners));
    if (c.envs < 1 || c.envs > 256 ||
        c.episodes > 256 || c.steps < 1 || (int64_t(c.steps)+c.envs-1)/c.envs >= (1 << 23))
        fail("Require 1..256 environments, 0..256 evaluation episodes and 1..8388607 decisions per lane");
    validateShape(c);
    int lastChange = 0;
    for (auto counts : c.epochSchedule) {
        if (counts[0] <= lastChange || counts[0] >= c.steps || counts[1] < 1 || counts[1] > 32)
            fail("Use increasing epoch schedule steps after 0 and before the budget, with 1..32 epochs");
        lastChange = counts[0];
    }
    if (c.obs >= RGB && c.encoding != Compact) fail("RGB modes require the compact encoder");
    if (c.stopAt == 0) c.stopAt = c.steps;
    if (c.stopAt > c.steps) fail("--stop-at exceeds the schedule");
    bool show = c.dashboard || !c.snapshot.empty();
    if (c.focus >= c.learners || (c.focus && !show)) fail("--dashboard-learner must name a live dashboard policy");
    if (c.mode != Train && (c.sequential || c.sweep || show || !c.marks.empty()))
        fail("Control runs, search, dashboard and evaluation points require training mode");
    if (c.mode == Evaluate && !c.episodes) fail("Evaluation requires episodes");
    if (c.traceEval && (c.mode != Evaluate || c.json.empty()))
        fail("--trace-eval requires --mode eval and --jsonl");
    if (c.random && c.mode != Evaluate) fail("--random-policy is an evaluation-only control");
    if (c.mode == Environments || c.mode == Inference) c.episodes = 0;
    int prev = 0;
    for (int t : c.marks) {
        if (t <= prev || t > c.stopAt) fail("Evaluation points must increase through --stop-at");
        prev = t;
    }
    if (prev != c.stopAt) c.marks.push_back(c.stopAt);
    if (c.resume.empty()) validateLaneBudget(c,c.marks);
    if (c.mode != Train && !c.save.empty())
        fail("Only training can save a resumable checkpoint");
    if (c.sequential && show) fail("A population dashboard requires batched mode");
    if (!c.sweep && c.search.requested()) fail("Search options require --parallel-sweep");
    if (c.sweep) {
        auto& o = c.search;
        if (c.learners < 2 || !c.episodes || c.sequential || show || !c.dump.empty() ||
            !c.resume.empty() || c.stopAt != c.steps || c.profile)
            fail("Search requires at least two learners and evaluation, without resume, dump, profile, stop-at, dashboard or sequential mode");
        if (!o.batches.empty() && c.batchSize) fail("Use --sweep-minibatches or --minibatch-size");
        if (!o.opts.empty() && !c.hpFile.empty()) fail("Choose optimizers in either --hyper-file or --sweep-optimizers");
        if (o.strategy != Independent && c.marks.size() > 1)
            fail("Multi-round searches set their own evaluation cadence");
        if (o.strategy == Independent && o.rounds) fail("--rounds requires halving, evolution or pbt");
        if (o.strategy != Halving && o.eta) fail("--eta requires halving");
        if (!o.rounds) o.rounds = o.strategy == Independent ? 1 : 3;
        if (!o.eta) o.eta = 2;
        if (o.eta < 2 || o.eta > 16 || o.rounds > 16 ||
            (o.strategy != Independent && (o.rounds < 2 || o.rounds > c.steps)))
            fail("Use 2..16 rounds and a halving factor of 2..16 within the step budget");
    }
    if (c.hyper.empty()) {
        c.hyper.resize(c.learners,c.defaults);
        for (int l = 0; l < c.learners; ++l) c.hyper[l].seed += uint(l);
    }
    if (!c.seeds.empty()) {
        auto tokens = split(c.seeds);
        if (int(tokens.size()) != c.learners || !c.hpFile.empty()) fail("Use one seed per learner");
        for (int l = 0; l < c.learners; ++l) c.hyper[l].seed = integer(tokens[l],UINT32_MAX);
    }
    if (!c.hpFile.empty()) {
        std::ifstream file(c.hpFile);
        std::string line;
        int n = 0;
        if (!file) fail("Cannot read "+c.hpFile);
        while (std::getline(file,line)) {
            if (line.empty() || line[0] == '#') continue;
            auto fields = split(line);
            if (fields.size() != 16 || n >= c.learners) fail("Expected 16 fields per learner in "+c.hpFile);
            auto& h = c.hyper[n++];
            h.seed = integer(fields[0],UINT32_MAX);
            h.optimizer = lookup(fields[1],{"adamw","muon"});
            h.decay = integer(fields[2],1);
            h.normalize = integer(fields[3],1);
            h.lr = number(fields[4]);
            h.entropy = number(fields[5]);
            h.clip = number(fields[6]);
            h.gamma = number(fields[7]);
            h.lambda = number(fields[8]);
            h.vf = number(fields[9]);
            h.maxNorm = number(fields[10]);
            h.weightDecay = number(fields[11]);
            h.beta1 = number(fields[12]);
            h.beta2 = number(fields[13]);
            h.eps = number(fields[14]);
            h.momentum = number(fields[15]);
        }
        if (n != c.learners) fail("Need one row per learner in "+c.hpFile);
    }
    std::unordered_set<uint> seen;
    for (auto h : c.hyper) {
        validateHyper(h);
        if (!seen.insert(h.seed).second) fail("Duplicate training seed in independent batch");
    }
}

inline void usage() {
    std::printf(
        "MetalPuffer independent MiniGrid PPO (Metal)\n"
        "  --env minigrid-NAME --learners N --envs-per-learner E --steps-per-learner S\n"
        "  --arch mlp|mingru --hidden H --layers L --fp16|--fp32\n"
        "  --obs full|first-person|rgb|rgb-first-person --encoder relative|compact|objects --history --item-memory --zero-value-head --interaction-init\n"
        "  --interaction-gains FORWARD,PICKUP,DROP,TOGGLE --action-bias B0,B1,...\n"
        "  --horizon T --epochs N --minibatches N | --minibatch-size B\n"
        "  --epoch-schedule STEP=N[,STEP=N,...] changes epochs at rollout starts\n"
        "  --optimizer adamw|muon --lr L --entropy C --gamma G --gae-lambda V --clip C\n"
        "  --seed N | --seeds N,... | --hyper-file CSV\n"
        "  --eval-episodes N --eval-at S,... --jsonl FILE --save-dir DIR --resume-dir DIR\n"
        "  --mode train|eval|env|inference --sequential --profile --dry-run --no-pose-cache --no-projection\n"
        "  --no-warm-levels --no-compact-inputs --one-pass 0|1|2|3\n"
        "  --no-temporal-fusion --refresh-gae --trace-eval (eval only, with --jsonl)\n"
        "  --dashboard [--dashboard-hold] [--dashboard-learner N] [--dashboard-snapshot FILE.png]\n"
        "  --parallel-sweep --strategy independent|halving|evolution|pbt\n"
        "  --sweep-widths H,... --sweep-depths L,... --sweep-horizons T,...\n"
        "  --sweep-minibatches N,... --sweep-optimizers adamw,muon --rounds N --eta N\n"
        "Tasks\n");
    for (const auto& task : mg::registry)
        std::printf("  minigrid-%-20s MiniGrid-%s-v0\n",task.name,task.upstream);
}

inline Config parse(int argc, char** argv) {
    Config c;
    bool explicitEncoder = false, explicitView = false;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto take = [&]() -> std::string {
            if (++i >= argc) fail("Missing value for "+k);
            return argv[i];
        };
        if (k == "--help" || k == "--minigrid-help" || k == "-h") {
            usage();
            std::exit(0);
        } else if (k == "--env") {
            std::string name = take();
            c.task = -1;
            for (int j = 0; j < mg::Tasks; ++j)
                if (name == std::string("minigrid-")+mg::registry[j].name) c.task = j;
            if (c.task < 0) fail("Select a MiniGrid task with --env minigrid-NAME");
        } else if (k == "--learners") c.learners = integer(take());
        else if (k == "--envs-per-learner") c.envs = integer(take());
        else if (k == "--steps-per-learner") c.steps = integer(take());
        else if (k == "--arch") c.recurrent = lookup(take(),{"mlp","mingru"});
        else if (k == "--hidden") c.width = integer(take());
        else if (k == "--layers") c.layers = integer(take());
        else if (k == "--refresh-gae") c.refresh = true;
        else if (k == "--item-memory") c.items = true;
        else if (k == "--trace-eval") c.traceEval = true;
        else if (k == "--history") c.history = true;
        else if (k == "--fp16") c.half = true;
        else if (k == "--fp32") c.half = false;
        else if (k == "--horizon") c.horizon = integer(take());
        else if (k == "--epochs") c.epochs = integer(take());
        else if (k == "--epoch-schedule") {
            if (!c.epochSchedule.empty()) fail("Duplicate epoch schedule");
            for (const auto& item : split(take())) {
                auto fields = split(item,'=');
                if (fields.size() != 2) fail("Use --epoch-schedule STEP=N[,STEP=N,...]");
                c.epochSchedule.push_back({int(integer(fields[0])),int(integer(fields[1]))});
            }
        }
        else if (k == "--minibatches") c.batches = integer(take());
        else if (k == "--minibatch-size") c.batchSize = integer(take());
        else if (k == "--obs") {
            explicitView = true;
            c.obs = lookup(take(),{"full","first-person","rgb","rgb-first-person"});
        }
        else if (k == "--encoder") {
            explicitEncoder = true;
            c.encoding = lookup(take(),{"compact","relative","objects"});
        } else if (k == "--optimizer") c.defaults.optimizer = lookup(take(),{"adamw","muon"});
        else if (k == "--seed") c.defaults.seed = integer(take(),UINT32_MAX);
        else if (k == "--seeds") c.seeds = take();
        else if (k == "--hyper-file") c.hpFile = take();
        else if (k == "--lr") c.defaults.lr = number(take());
        else if (k == "--entropy") c.defaults.entropy = number(take());
        else if (k == "--clip") c.defaults.clip = number(take());
        else if (k == "--gamma") c.defaults.gamma = number(take());
        else if (k == "--gae-lambda") c.defaults.lambda = number(take());
        else if (k == "--value-coef") c.defaults.vf = number(take());
        else if (k == "--max-grad-norm") c.defaults.maxNorm = number(take());
        else if (k == "--weight-decay") c.defaults.weightDecay = number(take());
        else if (k == "--beta1") c.defaults.beta1 = number(take());
        else if (k == "--beta2") c.defaults.beta2 = number(take());
        else if (k == "--eps") c.defaults.eps = number(take());
        else if (k == "--momentum") c.defaults.momentum = number(take());
        else if (k == "--action-bias") {
            c.actionBias.clear();
            for (auto& item : split(take())) {
                float b = number(item);
                if (std::abs(b) > 6.f) fail("Initial action bias must be in [-6,6]");
                c.actionBias.push_back(b);
            }
        }
        else if (k == "--interaction-init") c.interaction = true;
        else if (k == "--interaction-gains") {
            auto fields = split(take());
            if (fields.size() != 4) fail("Supply four interaction gains");
            for (int j = 0; j < 4; ++j) {
                float g = number(fields[j]);
                if (g < 0 || g > 8) fail("Interaction gains must be in [0,8]");
                c.initialGain[j] = g;
            }
            c.interaction = true;
        }
        else if (k == "--zero-value-head") c.zeroValue = true;
        else if (k == "--no-decay") c.defaults.decay = 0;
        else if (k == "--no-normalize") c.defaults.normalize = 0;
        else if (k == "--eval-episodes") c.episodes = integer(take());
        else if (k == "--eval-at") for (auto& v : split(take())) c.marks.push_back(integer(v));
        else if (k == "--stop-at") c.stopAt = integer(take());
        else if (k == "--mode") c.mode = lookup(take(),{"train","eval","env","inference"});
        else if (k == "--jsonl") c.json = take();
        else if (k == "--save-dir") c.save = take();
        else if (k == "--resume-dir") c.resume = take();
        else if (k == "--dump") c.dump = take();
        else if (k == "--random-policy") c.random = true;
        else if (k == "--no-projection") c.projections = false;
        else if (k == "--no-temporal-fusion") c.fuseTemporal = false;
        else if (k == "--no-pose-cache") c.lookupPoses = false;
        else if (k == "--one-pass") {
            c.onePass = integer(take());
            if (c.onePass > 3) fail("--one-pass must be 0, 1, 2 or 3");
        }
        else if (k == "--no-warm-levels") c.warmLevels = false;
        else if (k == "--no-compact-inputs") c.compact = false;
        else if (k == "--profile") c.profile = true;
        else if (k == "--dry-run") c.dry = true;
        else if (k == "--sequential") c.sequential = true;
        else if (k == "--queue-depth") c.queue = integer(take());
        else if (k == "--chunk") c.chunk = integer(take());
        else if (k == "--rollout-groups") {
            c.groups = integer(take());
            c.pinnedGroups = true;
        }
        else if (k == "--tiles") {
            auto parts = split(take(),'x');
            if (parts.size() != 3) fail("Expected gradient rows x columns x activation columns");
            int* opt[] = { &c.tileRows, &c.tileColumns, &c.backColumns };
            for (int j = 0; j < 3; ++j)
                *opt[j] = 8 << lookup(parts[j],{"8","16","32","64"});
            if (c.tileRows*c.tileColumns > 2048) fail("Tile exceeds register budget");
        }
        else if (k == "--dashboard") c.dashboard = true;
        else if (k == "--dashboard-hold") c.hold = c.dashboard = true;
        else if (k == "--dashboard-learner") c.focus = integer(take());
        else if (k == "--dashboard-snapshot") c.snapshot = take();
        else if (k == "--parallel-sweep") c.sweep = true;
        else if (k == "--strategy") c.search.strategy = lookup(take(),{"independent","halving","evolution","pbt"});
        else if (k == "--rounds") c.search.rounds = integer(take());
        else if (k == "--eta") c.search.eta = integer(take());
        else if (k == "--sweep-widths" || k == "--sweep-depths" || k == "--sweep-horizons" ||
                 k == "--sweep-minibatches" || k == "--sweep-optimizers") {
            auto& o = c.search;
            auto& v = k == "--sweep-widths" ? o.widths : k == "--sweep-depths" ? o.depths :
                      k == "--sweep-horizons" ? o.horizons : k == "--sweep-minibatches" ? o.batches : o.opts;
            for (auto& t : split(take())) {
                int value = k == "--sweep-optimizers" ? lookup(t,{"adamw","muon"}) : int(integer(t));
                if (std::find(v.begin(),v.end(),value) != v.end()) fail("Duplicate search value in "+k);
                v.push_back(value);
            }
        }
        else if (k == "--backend") lookup(take(),{"gpu","metal"});
        else fail("Unknown independent-learner option "+k);
    }
    if (!explicitView && c.task == mg::Memory) c.obs = Ego;
    if (c.obs >= RGB && !explicitEncoder) c.encoding = Compact;
    validate(c);
    return c;
}
} // namespace learners
