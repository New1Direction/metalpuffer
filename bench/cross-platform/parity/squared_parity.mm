// Differential test of examples/puffer_squared.metal against the portable reference: PufferLib's squared.h compiled
// verbatim for the CPU and driven as PufferLib's trainer drives its CPU envs (reference/squared_ref.c). The plugin is
// compiled by MetalPuffer's own loader (GpuMetalPlugin::load) and dispatched as the trainer dispatches env kernels
// (dispatch_1d), so the test covers the code and the compile options training uses.
//
// Modes:
//   lockstep    both step every env from identical states with identical actions. Each transition is compared: the
//               state (row, column, tick, generator, target cell), all 121 observations and the padding after them,
//               the reward and the terminal flag; and each step's finished episodes (return, length, perf, score)
//               are compared as a multiset. An env that mismatches is re-synced from the reference, so the next
//               transition again starts from equal states.
//   free        both run on their own from the same start, each choosing actions from its own state; no re-sync.
//               Reports the first divergence of every env.
//   exhaustive  one transition from every state of a superset of the reachable ones: each agent cell, each other
//               cell for the target, ticks 0-33 and the 5 actions (2,468,400 transitions), each with a random
//               generator state, which decides the target drawn by the reset after a terminal step.
//
// Policies (lockstep and free): random (uniform over the 5 actions), sticky (the previous action with probability
// 0.8, else uniform), seeker (a step toward the target, or a uniform action with probability 0.1).
//
// The harness fills the plugin's observation, reward and terminal buffers with NaN bytes before every dispatch, so a
// value the plugin fails to write is a mismatch (the trainer gives the plugin a fresh slot every step).
//
// Prints one JSON document. Exit status 0 when every comparison is exact, 1 on any mismatch, 2 on a setup error.
// Run from the repository root: bench/cross-platform/build/squared_parity [--mode M] [--policy P] [--envs N] ...
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "metal_ctx.hpp"
#include "squared_ref.h"

namespace {

using mp::EnvSpec;
using mp::GpuMetalPlugin;
using mp::MetalCtx;

constexpr int GRID = 11;  // config/squared.ini [env] size; the plugin hard-codes it, the reference reads the file
constexpr int TILES = GRID * GRID;
constexpr int MAX_TICK = 3 * GRID;     // a step that ends with tick > 33 times out
constexpr int TICK_VALUES = MAX_TICK + 1;  // so a step starts at a tick from 0 to 33
constexpr int NUM_ACTIONS = SREF_NUM_ACTIONS;
constexpr long EXHAUSTIVE_CASES = (long)TILES * (TILES - 1) * TICK_VALUES * NUM_ACTIONS;
constexpr int MISMATCH_LOG_LIMIT = 200;
constexpr int DIVERGENCE_LIST_LIMIT = 64;
static_assert(TILES == SREF_OBS_SIZE, "observation size");
static_assert(EXHAUSTIVE_CASES == 2468400L, "exhaustive case count");

// PufSquaredState in examples/puffer_squared.metal. Also the harness's view of a reference env.
struct EnvView {
    int32_t r, c, tick;
    uint32_t rng;
    int32_t target;
};
static_assert(sizeof(EnvView) == 20, "plugin state layout (state_bytes=20)");

enum Field { F_R, F_C, F_TICK, F_RNG, F_TARGET, F_OBS, F_OBS_PADDING, F_REWARD, F_TERMINAL, F_COUNT };
const char* const FIELD_NAMES[F_COUNT] = {"r", "c", "tick", "rng", "target", "obs", "obs_padding", "reward",
                                          "terminal"};

enum Kind { K_NONE, K_TARGET, K_TIMEOUT, K_OUT_OF_BOUNDS, K_COUNT };

enum Policy { POLICY_RANDOM, POLICY_STICKY, POLICY_SEEKER, POLICY_COUNT };
const char* const POLICY_NAMES[POLICY_COUNT] = {"random", "sticky", "seeker"};

struct Opts {
    std::string mode = "lockstep";
    int policy = POLICY_RANDOM;
    int envs = 4096;
    int steps = 256;  // 4096 x 256 = 1,048,576 transitions
    uint64_t seed = 1;
    bool fp32_obs = false;
    std::string plugin = "examples/puffer_squared.metal";
    std::string ini_dir = "bench/cross-platform/reference/pufferlib/config";
    std::string shader_dir = "shaders";
    std::string json_out;
    std::string mismatch_log;
};

[[noreturn]] void die(const std::string& msg) {
    std::fprintf(stderr, "squared_parity: %s\n", msg.c_str());
    std::exit(2);
}

Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value for " + a);
            return argv[++i];
        };
        if (a == "--mode") o.mode = next();
        else if (a == "--policy") {
            std::string p = next();
            o.policy = -1;
            for (int k = 0; k < POLICY_COUNT; k++) {
                if (p == POLICY_NAMES[k]) o.policy = k;
            }
            if (o.policy < 0) die("--policy must be random, sticky or seeker");
        }
        else if (a == "--envs") o.envs = std::atoi(next().c_str());
        else if (a == "--steps") o.steps = std::atoi(next().c_str());
        else if (a == "--seed") o.seed = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--obs") {
            std::string v = next();
            if (v != "fp16" && v != "fp32") die("--obs must be fp16 or fp32");
            o.fp32_obs = (v == "fp32");
        }
        else if (a == "--plugin") o.plugin = next();
        else if (a == "--ini-dir") o.ini_dir = next();
        else if (a == "--shader-dir") o.shader_dir = next();
        else if (a == "--json") o.json_out = next();
        else if (a == "--mismatch-log") o.mismatch_log = next();
        else die("unknown option " + a);
    }
    if (o.mode != "lockstep" && o.mode != "free" && o.mode != "exhaustive") {
        die("--mode must be lockstep, free or exhaustive");
    }
    if (o.envs <= 0 || o.steps < 0) die("--envs must be positive and --steps not negative");
    return o;
}

// Small JSON object builder.
std::string json_escape(const std::string& v) {
    std::string out;
    for (char ch : v) {
        if (ch == '"' || ch == '\\') out += '\\';
        out += ch;
    }
    return out;
}

class JsonObject {
  public:
    JsonObject& num(const char* k, long v) {
        key(k);
        body_ += std::to_string(v);
        return *this;
    }
    JsonObject& real(const char* k, double v, bool defined = true) {
        key(k);
        if (!defined || !std::isfinite(v)) {  // NaN is what an unwritten (poisoned) plugin output reads as
            body_ += "null";
            return *this;
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.9g", v);
        body_ += buf;
        return *this;
    }
    JsonObject& str(const char* k, const std::string& v) {
        key(k);
        body_ += "\"" + json_escape(v) + "\"";
        return *this;
    }
    JsonObject& boolean(const char* k, bool v) {
        key(k);
        body_ += v ? "true" : "false";
        return *this;
    }
    JsonObject& raw(const char* k, const std::string& json) {
        key(k);
        body_ += json;
        return *this;
    }
    std::string text() const { return "{" + body_ + "}"; }

  private:
    void key(const char* k) {
        if (!body_.empty()) body_ += ",";
        body_ += "\"" + json_escape(k) + "\":";
    }
    std::string body_;
};

// JSON array of the names of the fields set in a mask.
std::string fields_list(uint32_t fields) {
    std::string names;
    for (int f = 0; f < F_COUNT; f++) {
        if (!(fields & (1u << f))) continue;
        names += std::string(names.empty() ? "" : ",") + "\"" + FIELD_NAMES[f] + "\"";
    }
    return "[" + names + "]";
}

// splitmix64, for actions and generator states that are pure functions of (seed, a, b).
uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t key(uint64_t seed, uint64_t a, uint64_t b) {
    return mix(mix(mix(seed) ^ a) ^ b);
}

double unit(uint64_t r) {  // [0, 1) with 53 random bits
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

int seeker_action(const EnvView& s, uint64_t r) {
    if (unit(r) < 0.1) return (int)(mix(r ^ 1u) % (uint64_t)NUM_ACTIONS);
    int dr = s.target / GRID - s.r;
    int dc = s.target % GRID - s.c;
    bool vertical = dr != 0 && (dc == 0 || (mix(r ^ 2u) & 1u) != 0u);
    if (vertical) return dr > 0 ? SREF_DOWN : SREF_UP;
    if (dc != 0) return dc > 0 ? SREF_RIGHT : SREF_LEFT;
    return SREF_NOOP;
}

// random and sticky ignore the state, so both sides get the same actions for the same (seed, env, step) even after
// their states diverge; seeker reads the state it is given. prev holds the env's last action (sticky).
int choose_action(int policy, uint64_t seed, int env, int step, const EnvView& s, int* prev) {
    uint64_t r = key(seed, (uint64_t)env, (uint64_t)step);
    int a;
    if (policy == POLICY_RANDOM) {
        a = (int)(r % (uint64_t)NUM_ACTIONS);
    } else if (policy == POLICY_STICKY) {
        a = (step > 0 && unit(r) < 0.8) ? *prev : (int)(mix(r ^ 3u) % (uint64_t)NUM_ACTIONS);
    } else {
        a = seeker_action(s, r);
    }
    *prev = a;
    return a;
}

// The rules restated, to name the cause of each terminal (target, timeout or leaving the grid) on each side.
// squared.h tests the tick before the grid bounds and both before the target.
Kind expected_kind(const EnvView& pre, int action) {
    int r = pre.r, c = pre.c;
    if (action == SREF_DOWN) r += 1;
    else if (action == SREF_RIGHT) c += 1;
    else if (action == SREF_UP) r -= 1;
    else if (action == SREF_LEFT) c -= 1;
    if (pre.tick + 1 > MAX_TICK) return K_TIMEOUT;
    if (r < 0 || c < 0 || r >= GRID || c >= GRID) return K_OUT_OF_BOUNDS;
    if (r * GRID + c == pre.target) return K_TARGET;
    return K_NONE;
}

uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// One finished episode as MetalPuffer records it: return, length and the metrics perf and score.
struct Episode {
    float ret, len, perf, score;
};

uint64_t episode_key_hi(const Episode& e) { return (uint64_t)float_bits(e.ret) << 32 | float_bits(e.len); }
uint64_t episode_key_lo(const Episode& e) { return (uint64_t)float_bits(e.perf) << 32 | float_bits(e.score); }

bool episode_less(const Episode& a, const Episode& b) {
    if (episode_key_hi(a) != episode_key_hi(b)) return episode_key_hi(a) < episode_key_hi(b);
    return episode_key_lo(a) < episode_key_lo(b);
}

// Records in one list without an equal partner in the other (bitwise), counted on both sides.
long unmatched_episodes(std::vector<Episode> a, std::vector<Episode> b) {
    std::sort(a.begin(), a.end(), episode_less);
    std::sort(b.begin(), b.end(), episode_less);
    size_t i = 0, j = 0;
    long unmatched = 0;
    while (i < a.size() && j < b.size()) {
        if (episode_less(a[i], b[j])) {
            unmatched++;
            i++;
        } else if (episode_less(b[j], a[i])) {
            unmatched++;
            j++;
        } else {
            i++;
            j++;
        }
    }
    return unmatched + (long)(a.size() - i) + (long)(b.size() - j);
}

// ---------------------------------------------------------------------------------------------------------------
// The two implementations

// The reference: env state plus its observation row, which holds the target.
struct Reference {
    int n = 0;
    long invariant_violations = 0;  // an observation that is not exactly one agent at (r, c) and one target

    void init(const Opts& o) {
        n = o.envs;
        std::string def = o.ini_dir + "/default.ini";
        std::string sq = o.ini_dir + "/squared.ini";
        int status = sref_create(n, def.c_str(), sq.c_str());
        if (status != SREF_OK) die("sref_create failed with code " + std::to_string(status));
        if (sref_grid_size() != GRID) die("the reference's [env] size is not the plugin's 11");
    }

    const unsigned char* obs(int e) const { return sref_observations() + (size_t)e * TILES; }

    // The env's state with its target cell, read from the observation. The observation must hold the agent at
    // (r, c), exactly one target and nothing else, or the view counts an invariant violation.
    EnvView view(int e) {
        SrefState s;
        sref_get_state(e, &s);
        EnvView v{s.r, s.c, s.tick, s.rng, -1};
        const int agent = s.r * GRID + s.c;
        const unsigned char* row = obs(e);
        int targets = 0;
        bool valid = true;
        for (int k = 0; k < TILES; k++) {
            if (row[k] == SREF_TARGET) {
                targets++;
                v.target = k;
            }
            int want_agent = (k == agent) ? 1 : 0;
            int is_agent = (row[k] == SREF_AGENT) ? 1 : 0;
            if (want_agent != is_agent || (row[k] != SREF_EMPTY && row[k] != SREF_AGENT && row[k] != SREF_TARGET)) {
                valid = false;
            }
        }
        if (!valid || targets != 1) invariant_violations++;
        return v;
    }

    void put(int e, const EnvView& v) {
        SrefState s{v.r, v.c, v.tick, v.rng};
        sref_set_state(e, &s);
        unsigned char* row = sref_observations() + (size_t)e * TILES;
        std::memset(row, SREF_EMPTY, TILES);
        row[v.r * GRID + v.c] = SREF_AGENT;
        row[v.target] = SREF_TARGET;
    }

    float reward(int e) const { return sref_rewards()[e]; }
    float terminal(int e) const { return sref_terminals()[e]; }

    void step(const std::vector<int32_t>& actions) {
        std::vector<float> f(actions.begin(), actions.end());  // the trainer hands envs float actions
        sref_step_all(f.data());
    }

    // add_log's records since the last call; each env's Log is cleared, as vec_log(clear = 1) does.
    void take_episodes(std::vector<Episode>& out) {
        for (int e = 0; e < n; e++) {
            SrefLog log;
            sref_take_log(e, &log);
            if (log.n == 0.0f) continue;
            if (log.n != 1.0f) die("an env logged more than one episode in a step");
            out.push_back({log.episode_return, log.episode_length, log.perf, log.score});
        }
    }
};

// The plugin, as MetalPuffer compiles and dispatches it, with shared buffers.
struct Plugin {
    MetalCtx ctx;
    GpuMetalPlugin plugin;
    id<MTLBuffer> states, actions, obs, rew, done, stats, params;
    int n = 0;
    uint32_t obs_stride = 0;
    bool fp32_obs = false;
    uint32_t drained = 0;

    void init(const Opts& o) {
        n = o.envs;
        fp32_obs = o.fp32_obs;
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) die("no Metal device");
        ctx.device_name = [ctx.device.name UTF8String];
        ctx.queue = [ctx.device newCommandQueue];
        ctx.shader_dir = o.shader_dir;
        if (!plugin.load(ctx, o.plugin, !o.fp32_obs)) die("the plugin failed to load: " + o.plugin);
        const EnvSpec& es = plugin.env_spec;
        bool metrics_ok = es.num_custom_metrics == 2 && es.custom_metric_names[0] == "perf" &&
                          es.custom_metric_names[1] == "score";
        if (es.obs_dim != (uint32_t)TILES || es.state_bytes != sizeof(EnvView) || es.agents_per_env != 1 ||
            es.act_spec.action_type != ACT_DISCRETE || es.act_spec.branch_sizes[0] != (uint32_t)NUM_ACTIONS ||
            es.has_action_mask || !metrics_ok) {
            die("the plugin header does not declare Squared's spaces, state and metrics");
        }
        const uint32_t obs_dim_pad = (es.obs_dim + 3u) & ~3u;  // as ppo.mm sets it
        obs_stride = o.fp32_obs ? es.obs_dim : obs_dim_pad;
        const MTLResourceOptions shared = MTLResourceStorageModeShared;
        states = [ctx.device newBufferWithLength:sizeof(EnvView) * (size_t)n options:shared];
        actions = [ctx.device newBufferWithLength:sizeof(int32_t) * (size_t)n options:shared];
        obs = [ctx.device newBufferWithLength:(size_t)n * obs_stride * (o.fp32_obs ? 4u : 2u) options:shared];
        rew = [ctx.device newBufferWithLength:sizeof(float) * (size_t)n options:shared];
        done = [ctx.device newBufferWithLength:sizeof(float) * (size_t)n options:shared];
        stats = [ctx.device newBufferWithLength:sizeof(EpisodeStatsBuf) options:shared];
        params = [ctx.device newBufferWithLength:sizeof(EnvKernelParams) options:shared];
        if (!states || !actions || !obs || !rew || !done || !stats || !params) die("Metal buffer allocation failed");
        std::memset(stats.contents, 0, sizeof(EpisodeStatsBuf));
        EnvKernelParams p{};
        p.num_envs = (uint32_t)n;
        p.obs_dim = es.obs_dim;
        p.obs_dim_pad = obs_dim_pad;
        p.seed_lo = (uint32_t)(o.seed & 0xffffffffu);
        p.seed_hi = (uint32_t)(o.seed >> 32);
        p.action_stride = 1;
        p.actor_out_dim = (uint32_t)NUM_ACTIONS;
        std::memcpy(params.contents, &p, sizeof(p));
    }

    // NaN bytes in every output, so that an unwritten value cannot pass.
    void poison() {
        std::memset(obs.contents, 0xff, obs.length);
        std::memset(rew.contents, 0xff, rew.length);
        std::memset(done.contents, 0xff, done.length);
    }

    void dispatch(id<MTLComputePipelineState> pso, std::initializer_list<id<MTLBuffer>> bufs) {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        NSUInteger i = 0;
        for (id<MTLBuffer> b : bufs) [enc setBuffer:b offset:0 atIndex:i++];
        mp::dispatch_1d(enc, pso, (uint32_t)n);  // the trainer's geometry: groups of 256, tail threads return
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) die(std::string("command buffer failed: ") + [[cb.error localizedDescription] UTF8String]);
    }

    void reset() {
        poison();
        dispatch(plugin.pso_init, {states, obs, params});
    }

    void step(const std::vector<int32_t>& a) {
        std::memcpy(actions.contents, a.data(), sizeof(int32_t) * (size_t)n);
        poison();
        dispatch(plugin.pso_step, {states, actions, obs, rew, done, stats, params});
    }

    EnvView& st(int e) { return ((EnvView*)states.contents)[e]; }

    uint32_t obs_bits(int e, int k) const {
        size_t at = (size_t)e * obs_stride + (size_t)k;
        if (fp32_obs) return ((const uint32_t*)obs.contents)[at];
        return ((const uint16_t*)obs.contents)[at];
    }

    float reward(int e) const { return ((const float*)rew.contents)[e]; }
    float terminal(int e) const { return ((const float*)done.contents)[e]; }

    void take_episodes(std::vector<Episode>& out) {
        const EpisodeStatsBuf* sb = (const EpisodeStatsBuf*)stats.contents;
        uint32_t written = *(const volatile uint32_t*)&sb->write_idx;
        if (written - drained > STATS_RING_SIZE) die("the episode ring overflowed between drains");
        for (; drained != written; drained++) {
            uint32_t slot = drained & STATS_RING_MASK;
            out.push_back({sb->returns[slot], sb->lengths[slot], sb->metrics[0][slot], sb->metrics[1][slot]});
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Comparison and tallies

struct Comparator {
    uint32_t expect_bits[256];  // a reference cell byte as the plugin stores it (fp16 or fp32 bits)

    explicit Comparator(bool fp32) {
        for (int b = 0; b < 256; b++) {
            float f = (float)b;
            if (fp32) {
                expect_bits[b] = float_bits(f);
            } else {
                _Float16 h = (_Float16)f;
                uint16_t u;
                std::memcpy(&u, &h, sizeof(u));
                expect_bits[b] = u;
            }
        }
    }

    // Bit mask of differing fields; obs_values counts the differing observation values.
    uint32_t compare(Reference& ref, Plugin& m, int e, bool step_outputs, int* obs_values) const {
        uint32_t fields = 0;
        EnvView a = ref.view(e);
        const EnvView& b = m.st(e);
        if (a.r != b.r) fields |= 1u << F_R;
        if (a.c != b.c) fields |= 1u << F_C;
        if (a.tick != b.tick) fields |= 1u << F_TICK;
        if (a.rng != b.rng) fields |= 1u << F_RNG;
        if (a.target != b.target) fields |= 1u << F_TARGET;
        const unsigned char* row = ref.obs(e);
        int differing = 0;
        for (int k = 0; k < TILES; k++) {
            if (expect_bits[row[k]] != m.obs_bits(e, k)) differing++;
        }
        if (differing) fields |= 1u << F_OBS;
        for (int k = TILES; k < (int)m.obs_stride; k++) {
            if (m.obs_bits(e, k) != 0u) fields |= 1u << F_OBS_PADDING;
        }
        if (step_outputs) {
            if (float_bits(ref.reward(e)) != float_bits(m.reward(e))) fields |= 1u << F_REWARD;
            if (float_bits(ref.terminal(e)) != float_bits(m.terminal(e))) fields |= 1u << F_TERMINAL;
        }
        *obs_values = differing;
        return fields;
    }
};

struct Tally {
    long transitions = 0, exact = 0;
    long by_field[F_COUNT] = {0};
    long obs_values_compared = 0, obs_values_differing = 0;

    void add(uint32_t fields, int obs_values) {
        transitions++;
        obs_values_compared += TILES;
        obs_values_differing += obs_values;
        if (!fields) {
            exact++;
            return;
        }
        for (int f = 0; f < F_COUNT; f++) {
            if (fields & (1u << f)) by_field[f]++;
        }
    }

    std::string fields_json() const {
        JsonObject j;
        for (int f = 0; f < F_COUNT; f++) j.num(FIELD_NAMES[f], by_field[f]);
        return j.text();
    }
};

// Episodes and terminal causes seen on one side.
struct SideStats {
    long episodes = 0;
    double return_sum = 0.0, length_sum = 0.0, perf_sum = 0.0;
    long kinds[K_COUNT] = {0};  // kinds[K_NONE]: a terminal the rules do not explain
    long missed = 0;            // the rules end the episode, the side did not
    long reward_inconsistent = 0;

    void add_episodes(const std::vector<Episode>& eps) {
        for (const Episode& e : eps) {
            episodes++;
            return_sum += e.ret;
            length_sum += e.len;
            perf_sum += e.perf;
        }
    }

    void add_transition(const EnvView& pre, int action, float reward, float terminal) {
        Kind k = expected_kind(pre, action);
        if (terminal == 0.0f) {
            if (k != K_NONE) missed++;
            if (reward != 0.0f) reward_inconsistent++;
            return;
        }
        kinds[k]++;
        float want = (k == K_TARGET) ? 1.0f : -1.0f;
        if (k != K_NONE && reward != want) reward_inconsistent++;
    }

    bool consistent() const { return kinds[K_NONE] == 0 && missed == 0 && reward_inconsistent == 0; }

    std::string kinds_json() const {
        return JsonObject()
            .num("target", kinds[K_TARGET])
            .num("timeout", kinds[K_TIMEOUT])
            .num("out_of_bounds", kinds[K_OUT_OF_BOUNDS])
            .num("unexplained", kinds[K_NONE])
            .num("missed", missed)
            .num("reward_inconsistent", reward_inconsistent)
            .text();
    }
};

// The per-episode mean of one SideStats sum, for both sides.
std::string means_json(const SideStats& ref, const SideStats& imp, double SideStats::*sum) {
    return JsonObject()
        .real("reference", ref.*sum / (double)ref.episodes, ref.episodes > 0)
        .real("plugin", imp.*sum / (double)imp.episodes, imp.episodes > 0)
        .text();
}

void add_side_report(JsonObject& j, const SideStats& ref, const SideStats& imp) {
    j.raw("episodes", JsonObject().num("reference", ref.episodes).num("plugin", imp.episodes).text());
    j.raw("mean_return", means_json(ref, imp, &SideStats::return_sum));
    j.raw("mean_length", means_json(ref, imp, &SideStats::length_sum));
    j.raw("mean_perf", means_json(ref, imp, &SideStats::perf_sum));
    j.raw("terminal_kinds", JsonObject().raw("reference", ref.kinds_json()).raw("plugin", imp.kinds_json()).text());
}

std::string view_json(const EnvView& v) {
    return JsonObject().num("r", v.r).num("c", v.c).num("tick", v.tick).num("rng", v.rng).num("target", v.target)
        .text();
}

struct MismatchLog {
    FILE* f = nullptr;
    int written = 0;

    void open(const std::string& path) {
        if (path.empty()) return;
        f = std::fopen(path.c_str(), "w");
        if (!f) die("cannot write " + path);
    }

    // id is the step (lockstep) or the case index (exhaustive); env is the slot the transition ran in.
    void write(const char* where, int env, long id, int action, const EnvView& pre, Reference& ref, Plugin& m,
               uint32_t fields) {
        if (!f || written >= MISMATCH_LOG_LIMIT) return;
        written++;
        std::string line = JsonObject()
            .str("where", where).num("env", env).num("id", id).num("action", action)
            .raw("fields", fields_list(fields))
            .raw("pre", view_json(pre))
            .raw("reference", view_json(ref.view(env)))
            .real("reference_reward", ref.reward(env)).real("reference_terminal", ref.terminal(env))
            .raw("plugin", view_json(m.st(env)))
            .real("plugin_reward", m.reward(env)).real("plugin_terminal", m.terminal(env))
            .text();
        std::fprintf(f, "%s\n", line.c_str());
    }

    ~MismatchLog() {
        if (f) std::fclose(f);
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Modes

struct RunResult {
    std::string json;
    bool ok = false;
};

// Initial states and observations after both resets.
Tally check_initial(Reference& ref, Plugin& m, const Comparator& cmp, bool resync) {
    Tally t;
    for (int e = 0; e < ref.n; e++) {
        int obs_values = 0;
        uint32_t fields = cmp.compare(ref, m, e, false, &obs_values);
        t.add(fields, obs_values);
        if (fields && resync) m.st(e) = ref.view(e);
    }
    return t;
}

std::string initial_json(const Tally& t) {
    return JsonObject().num("envs", t.transitions).num("exact", t.exact).raw("mismatch_by_field", t.fields_json())
        .text();
}

// Adds the episodes each side finished in the last step to its stats; returns how many records have no match.
long collect_episodes(Reference& ref, Plugin& m, SideStats& ref_side, SideStats& imp_side) {
    std::vector<Episode> ref_eps, imp_eps;
    ref.take_episodes(ref_eps);
    m.take_episodes(imp_eps);
    ref_side.add_episodes(ref_eps);
    imp_side.add_episodes(imp_eps);
    return unmatched_episodes(ref_eps, imp_eps);
}

RunResult run_lockstep(const Opts& o, Reference& ref, Plugin& m, MismatchLog& log) {
    const Comparator cmp(o.fp32_obs);
    Tally init = check_initial(ref, m, cmp, true);
    Tally t;
    SideStats ref_side, imp_side;
    long resyncs = 0, unmatched = 0;
    std::vector<int> prev(ref.n, 0);
    std::vector<int32_t> act(ref.n);
    std::vector<EnvView> pre(ref.n);
    for (int step = 0; step < o.steps; step++) {
        for (int e = 0; e < ref.n; e++) {
            pre[e] = ref.view(e);
            act[e] = choose_action(o.policy, o.seed, e, step, pre[e], &prev[e]);
        }
        ref.step(act);
        m.step(act);
        unmatched += collect_episodes(ref, m, ref_side, imp_side);
        for (int e = 0; e < ref.n; e++) {
            ref_side.add_transition(pre[e], act[e], ref.reward(e), ref.terminal(e));
            imp_side.add_transition(pre[e], act[e], m.reward(e), m.terminal(e));
            int obs_values = 0;
            uint32_t fields = cmp.compare(ref, m, e, true, &obs_values);
            t.add(fields, obs_values);
            if (fields) {
                log.write("lockstep", e, step, act[e], pre[e], ref, m, fields);
                m.st(e) = ref.view(e);  // re-sync: the next transition starts from the reference state
                resyncs++;
            }
        }
    }
    bool ok = init.exact == init.transitions && t.exact == t.transitions && unmatched == 0 &&
              ref.invariant_violations == 0 && ref_side.consistent() && imp_side.consistent();
    JsonObject j;
    j.raw("initial", initial_json(init))
        .num("transitions", t.transitions)
        .num("exact_transitions", t.exact)
        .num("mismatched_transitions", t.transitions - t.exact)
        .num("resyncs", resyncs)
        .raw("mismatch_by_field", t.fields_json())
        .num("obs_values_compared", t.obs_values_compared)
        .num("obs_values_differing", t.obs_values_differing)
        .num("episode_records_unmatched", unmatched)
        .num("reference_invariant_violations", ref.invariant_violations);
    add_side_report(j, ref_side, imp_side);
    return {j.text(), ok};
}

// Free mode: each env is compared until its first divergence, which is kept; it is not compared after that.
struct FreeTrace {
    std::vector<int> first_step;
    std::vector<uint32_t> first_fields;
    long by_field[F_COUNT] = {0};
    long transitions = 0, exact = 0, diverged = 0, episode_steps_differing = 0;

    explicit FreeTrace(int n) : first_step(n, -1), first_fields(n, 0) {}

    bool has_diverged(int e) const { return first_step[e] >= 0; }

    void record(int e, int step, uint32_t fields) {
        if (!fields) {
            exact++;
            return;
        }
        first_step[e] = step;
        first_fields[e] = fields;
        diverged++;
        for (int f = 0; f < F_COUNT; f++) {
            if (fields & (1u << f)) by_field[f]++;
        }
    }
};

// The free-mode counts, the spread of first-divergence steps and the first DIVERGENCE_LIST_LIMIT divergences.
void add_divergences(JsonObject& j, const FreeTrace& tr) {
    std::vector<int> steps;
    std::string list;
    for (int e = 0; e < (int)tr.first_step.size(); e++) {
        if (!tr.has_diverged(e)) continue;
        steps.push_back(tr.first_step[e]);
        if ((int)steps.size() > DIVERGENCE_LIST_LIMIT) continue;
        list += std::string(list.empty() ? "" : ",") +
                JsonObject().num("env", e).num("step", tr.first_step[e])
                    .raw("fields", fields_list(tr.first_fields[e])).text();
    }
    std::sort(steps.begin(), steps.end());
    JsonObject spread;
    if (!steps.empty()) {
        spread.num("min", steps.front()).num("median", steps[steps.size() / 2]).num("max", steps.back());
    }
    JsonObject fields_j;
    for (int f = 0; f < F_COUNT; f++) fields_j.num(FIELD_NAMES[f], tr.by_field[f]);
    j.num("transitions", tr.transitions)
        .num("exact_transitions", tr.exact)
        .num("envs_never_diverged", (long)tr.first_step.size() - tr.diverged)
        .num("envs_diverged", tr.diverged)
        .raw("first_divergence_step", steps.empty() ? "null" : spread.text())
        .raw("mismatch_by_field", fields_j.text())
        .raw("first_divergences", "[" + list + "]")
        .num("episode_steps_differing", tr.episode_steps_differing);
}

RunResult run_free(const Opts& o, Reference& ref, Plugin& m) {
    const Comparator cmp(o.fp32_obs);
    Tally init = check_initial(ref, m, cmp, false);
    SideStats ref_side, imp_side;
    FreeTrace tr(ref.n);
    std::vector<int> prev_ref(ref.n, 0), prev_imp(ref.n, 0);
    std::vector<int32_t> act_ref(ref.n), act_imp(ref.n);
    std::vector<EnvView> pre_ref(ref.n), pre_imp(ref.n);
    for (int step = 0; step < o.steps; step++) {
        for (int e = 0; e < ref.n; e++) {
            pre_ref[e] = ref.view(e);
            pre_imp[e] = m.st(e);
            act_ref[e] = choose_action(o.policy, o.seed, e, step, pre_ref[e], &prev_ref[e]);
            act_imp[e] = choose_action(o.policy, o.seed, e, step, pre_imp[e], &prev_imp[e]);
        }
        ref.step(act_ref);
        m.step(act_imp);
        if (collect_episodes(ref, m, ref_side, imp_side) != 0) tr.episode_steps_differing++;
        for (int e = 0; e < ref.n; e++) {
            ref_side.add_transition(pre_ref[e], act_ref[e], ref.reward(e), ref.terminal(e));
            imp_side.add_transition(pre_imp[e], act_imp[e], m.reward(e), m.terminal(e));
            tr.transitions++;
            if (tr.has_diverged(e)) continue;
            int obs_values = 0;
            tr.record(e, step, cmp.compare(ref, m, e, true, &obs_values));
        }
    }
    bool ok = init.exact == init.transitions && tr.diverged == 0 && tr.episode_steps_differing == 0 &&
              ref.invariant_violations == 0 && ref_side.consistent() && imp_side.consistent();
    JsonObject j;
    j.raw("initial", initial_json(init));
    add_divergences(j, tr);
    j.num("reference_invariant_violations", ref.invariant_violations);
    add_side_report(j, ref_side, imp_side);
    return {j.text(), ok};
}

// Case index -> (agent cell, target cell, tick, action); the target runs over the 120 cells other than the agent's.
EnvView exhaustive_case(long idx, uint64_t seed, int* action) {
    long rest = idx;
    *action = (int)(rest % NUM_ACTIONS);
    rest /= NUM_ACTIONS;
    int tick = (int)(rest % TICK_VALUES);
    rest /= TICK_VALUES;
    int t = (int)(rest % (TILES - 1));
    rest /= (TILES - 1);
    int agent = (int)rest;
    int target = t < agent ? t : t + 1;
    return {agent / GRID, agent % GRID, tick, (uint32_t)key(seed, 0x5155u, (uint64_t)idx), target};
}

RunResult run_exhaustive(const Opts& o, Reference& ref, Plugin& m, MismatchLog& log) {
    const Comparator cmp(o.fp32_obs);
    Tally t;
    SideStats ref_side, imp_side;
    long unmatched = 0;
    std::vector<int32_t> act(ref.n);
    std::vector<EnvView> pre(ref.n);
    for (long base = 0; base < EXHAUSTIVE_CASES; base += ref.n) {
        long count = std::min<long>(ref.n, EXHAUSTIVE_CASES - base);
        for (int e = 0; e < ref.n; e++) {
            int a = 0;
            pre[e] = exhaustive_case(base + (e < count ? e : 0), o.seed, &a);  // spare envs repeat a case
            act[e] = a;
            ref.put(e, pre[e]);
            m.st(e) = pre[e];
        }
        ref.step(act);
        m.step(act);
        unmatched += collect_episodes(ref, m, ref_side, imp_side);
        for (int e = 0; e < count; e++) {
            ref_side.add_transition(pre[e], act[e], ref.reward(e), ref.terminal(e));
            imp_side.add_transition(pre[e], act[e], m.reward(e), m.terminal(e));
            int obs_values = 0;
            uint32_t fields = cmp.compare(ref, m, e, true, &obs_values);
            t.add(fields, obs_values);
            if (fields) log.write("exhaustive", e, base + e, act[e], pre[e], ref, m, fields);
        }
    }
    bool ok = t.exact == t.transitions && t.transitions == EXHAUSTIVE_CASES && unmatched == 0 &&
              ref.invariant_violations == 0 && ref_side.consistent() && imp_side.consistent();
    JsonObject j;
    j.num("cases", EXHAUSTIVE_CASES)
        .num("transitions", t.transitions)
        .num("exact_transitions", t.exact)
        .num("mismatched_transitions", t.transitions - t.exact)
        .raw("mismatch_by_field", t.fields_json())
        .num("obs_values_compared", t.obs_values_compared)
        .num("obs_values_differing", t.obs_values_differing)
        .num("episode_records_unmatched", unmatched)
        .num("reference_invariant_violations", ref.invariant_violations);
    add_side_report(j, ref_side, imp_side);
    return {j.text(), ok};
}

int run(int argc, char** argv) {
    Opts o = parse(argc, argv);
    Reference ref;
    ref.init(o);
    Plugin m;
    m.init(o);
    sref_reset_all();
    m.reset();
    MismatchLog log;
    log.open(o.mismatch_log);
    RunResult r;
    if (o.mode == "lockstep") r = run_lockstep(o, ref, m, log);
    else if (o.mode == "free") r = run_free(o, ref, m);
    else r = run_exhaustive(o, ref, m, log);
    const bool by_steps = o.mode != "exhaustive";
    JsonObject head;
    head.str("tool", "squared_parity")
        .str("mode", o.mode)
        .raw("policy", by_steps ? "\"" + std::string(POLICY_NAMES[o.policy]) + "\"" : "null")
        .num("envs", o.envs)
        .raw("steps", by_steps ? std::to_string(o.steps) : "null")
        .raw("seed", std::to_string(o.seed))
        .str("obs", o.fp32_obs ? "fp32" : "fp16")
        .num("obs_stride", m.obs_stride)
        .str("device", m.ctx.device_name)
        .str("plugin", o.plugin)
        .num("grid_size", sref_grid_size())
        .raw("result", r.json)
        .boolean("ok", r.ok);
    std::string out = head.text() + "\n";
    if (!o.json_out.empty()) {
        FILE* f = std::fopen(o.json_out.c_str(), "w");
        if (!f) die("cannot write " + o.json_out);
        const bool written = std::fputs(out.c_str(), f) >= 0;
        if (std::fclose(f) != 0 || !written) die("cannot write " + o.json_out);
    }
    std::fputs(out.c_str(), stdout);
    sref_destroy();
    return r.ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        return run(argc, argv);
    }
}
