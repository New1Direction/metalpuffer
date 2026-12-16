// Portable reference for PufferLib's CUDA Admiral. See admiral_ref.h.
//
// Restated here rather than taken from upstream: BLOCK_SIZE and grid_size, which pufferl.cu defines before it
// includes the env source (pufferl.cu:59-62); the buffer setup of pufferl.cu:1878-1887; and the copies between
// admiral.cu's Env and the plain C views in admiral_ref.h. Every kernel and every host function that simulates,
// observes, rewards or advances the curriculum is upstream's own code, compiled as it is.
//
// Two things are renamed by macros, which changes no computation:
//   - the libm functions the kernels call (sinf, cosf, hypotf, asinf, sqrtf, fmodf, remainderf) go through
//     aref_math, which calls the same host functions unless a parity test overrides a call (admiral_ref.h);
//   - upstream's host API (puf_*), which has external linkage, so that the reference links next to a harness that
//     compiles admiral.cu again (cuda/admiral_parity_cuda.cu).
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "admiral_ref.h"

#define BLOCK_SIZE 256
static int grid_size(int N) {
    return (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

namespace {

uint32_t float_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// The host libm, one function per call. sinf and cosf are still the emulation's noinline wrappers here
// (cuda/emu/cuda_runtime.h), so a sinf/cosf pair is never fused into one __sincosf_stret call.
__attribute__((noinline)) float host_libm(int fn, float x, float y) {
    switch (fn) {
        case AREF_MATH_SIN: return sinf(x);
        case AREF_MATH_COS: return cosf(x);
        case AREF_MATH_HYPOT: return hypotf(x, y);
        case AREF_MATH_ASIN: return asinf(x);
        case AREF_MATH_SQRT: return sqrtf(x);
        case AREF_MATH_FMOD: return fmodf(x, y);
        case AREF_MATH_REMAINDER: return remainderf(x, y);
        default: std::abort();
    }
}

struct MathKey {
    uint32_t fn, x, y;
    bool operator==(const MathKey& o) const { return fn == o.fn && x == o.x && y == o.y; }
};

struct MathKeyHash {
    size_t operator()(const MathKey& k) const {
        uint64_t h = ((uint64_t)k.x << 32 | k.y) + 0x9e3779b97f4a7c15ull * (k.fn + 1);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
        h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
        return (size_t)(h ^ (h >> 31));
    }
};

struct MathHook {
    std::unordered_map<MathKey, float, MathKeyHash> results;  // overrides
    bool recording = false;
    std::unordered_set<MathKey, MathKeyHash> seen;
    std::vector<ArefMathCall> recorded;
    long misses = 0;
    long count[AREF_MATH_KINDS] = {};
};

MathHook H;

float aref_math(int fn, float x, float y) {
    H.count[fn]++;
    const MathKey key{(uint32_t)fn, float_bits(x), float_bits(y)};
    if (!H.results.empty()) {
        const auto it = H.results.find(key);
        if (it != H.results.end()) return it->second;
        H.misses++;
    }
    if (H.recording && H.seen.insert(key).second) H.recorded.push_back(ArefMathCall{fn, x, y});
    return host_libm(fn, x, y);
}

}  // namespace

#undef sinf
#undef cosf
#define sinf(x) aref_math(AREF_MATH_SIN, (x), 0.0f)
#define cosf(x) aref_math(AREF_MATH_COS, (x), 0.0f)
#define hypotf(x, y) aref_math(AREF_MATH_HYPOT, (x), (y))
#define asinf(x) aref_math(AREF_MATH_ASIN, (x), 0.0f)
#define sqrtf(x) aref_math(AREF_MATH_SQRT, (x), 0.0f)
#define fmodf(x, y) aref_math(AREF_MATH_FMOD, (x), (y))
#define remainderf(x, y) aref_math(AREF_MATH_REMAINDER, (x), (y))

#define puf_log aref_upstream_puf_log
#define puf_vec_create aref_upstream_puf_vec_create
#define puf_bind_stream aref_upstream_puf_bind_stream
#define puf_init aref_upstream_puf_init
#define puf_reset aref_upstream_puf_reset
#define puf_step aref_upstream_puf_step
#define puf_close aref_upstream_puf_close
#define puf_render aref_upstream_puf_render

// Upstream's warnings only: comparisons of int with MAX_LEVEL (a size_t), and helpers in ini.h and pufferenv.h
// that this build does not call.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "ocean/admiral/admiral.cu"
#pragma GCC diagnostic pop

#undef sinf
#undef cosf
#undef hypotf
#undef asinf
#undef sqrtf
#undef fmodf
#undef remainderf

static_assert(AREF_N_TEAMS == N_TEAMS && AREF_SHIPS_PER_TEAM == SHIPS_PER_TEAM && AREF_NUM_SHIPS == NUM_SHIPS,
              "team layout");
static_assert(AREF_ACTIONS_PER_SHIP == NUM_ACTIONS && AREF_NUM_ATNS == NUM_ATNS, "action layout");
static_assert(AREF_OBS_SIZE == OBS_SIZE && sizeof(obs_t) == sizeof(float), "observation layout");
static_assert(AREF_NUM_LEVELS == MAX_LEVEL && AREF_MASTERY_ENVS == MASTERY_ENVS_BIN &&
              AREF_ENVS_PER_LEVEL == ENVS_PER_LEVEL, "curriculum constants");
static_assert(sizeof(ArefShip) == sizeof(Ship) && offsetof(ArefShip, render_shot_heading) ==
              offsetof(Ship, render_shot_heading) && offsetof(ArefShip, team_idx) == offsetof(Ship, team_idx),
              "ArefShip must mirror Ship");
static_assert(sizeof(ArefLog) == sizeof(Log) && offsetof(ArefLog, n) == offsetof(Log, n), "ArefLog must mirror Log");
static_assert(sizeof(ArefCurriculum) == sizeof(GpuCurriculum) &&
              offsetof(ArefCurriculum, num_wins) == offsetof(GpuCurriculum, num_wins) &&
              offsetof(ArefCurriculum, total_games) == offsetof(GpuCurriculum, total_games),
              "ArefCurriculum must mirror GpuCurriculum");
static_assert(sizeof(ArefLevelConfig) == sizeof(GpuCurriculumConfig) &&
              offsetof(ArefLevelConfig, enemy_health) == offsetof(GpuCurriculumConfig, enemy_health) &&
              offsetof(ArefLevelConfig, ticks) == offsetof(GpuCurriculumConfig, ticks),
              "ArefLevelConfig must mirror GpuCurriculumConfig");
static_assert(sizeof(ArefDeviceConfig) == sizeof(GpuAdmiralConfig) &&
              offsetof(ArefDeviceConfig, penalty_stationary) == offsetof(GpuAdmiralConfig, penalty_stationary) &&
              offsetof(ArefDeviceConfig, curriculum) == offsetof(GpuAdmiralConfig, curriculum),
              "ArefDeviceConfig must mirror GpuAdmiralConfig");

namespace {

struct Reference {
    Env* envs = nullptr;  // the "device" env array puf_vec_create returns
    int total_agents = 0;
    int num_games = 0;
    obs_t* obs = nullptr;
    float* actions = nullptr;
    float* rewards = nullptr;
    float* terminals = nullptr;
};

Reference R;

// Upstream's ini loader exits on a file it cannot open; check first so a wrong path is an error code instead.
bool readable(const char* path) {
    FILE* f = path ? std::fopen(path, "r") : nullptr;
    if (!f) {
        std::fprintf(stderr, "aref_create: cannot open %s\n", path ? path : "(null)");
        return false;
    }
    std::fclose(f);
    return true;
}

template <typename T>
bool device_alloc_zeroed(T** p, size_t count) {
    const size_t bytes = count * sizeof(T);
    if (cudaMalloc((void**)p, bytes) != cudaSuccess) return false;
    return cudaMemset(*p, 0, bytes) == cudaSuccess;
}

bool valid_game(int game) {
    if (R.envs && game >= 0 && game < R.num_games) return true;
    std::fprintf(stderr, "admiral_ref: game %d is out of range (%d games)\n", game, R.num_games);
    return false;
}

// Action indices the step kernel can look up: d_rudder_values[5], d_sail_angle_values[5], d_fire_values[3].
bool valid_actions(const float* actions) {
    static const int sizes[NUM_ACTIONS] = {SHIP_ACT_SIZES};
    const long n = (long)R.total_agents * NUM_ATNS;
    for (long i = 0; i < n; i++) {
        const float a = actions[i];
        const int size = sizes[i % NUM_ACTIONS];
        if (!(a >= 0.0f && a < (float)size && a == (float)(int)a)) {
            std::fprintf(stderr, "aref_step: action %ld is %g, outside 0..%d\n", i, (double)a, size - 1);
            return false;
        }
    }
    return true;
}

}  // namespace

extern "C" {

int aref_create(int total_agents, const char* default_ini, const char* env_ini) {
    if (R.envs) {
        std::fprintf(stderr, "aref_create: already created\n");
        return 1;
    }
    if (total_agents < N_TEAMS || total_agents % N_TEAMS != 0) {
        std::fprintf(stderr, "aref_create: total_agents must be a positive multiple of %d\n", N_TEAMS);
        return 1;
    }
    if (!readable(default_ini) || !readable(env_ini)) return 1;
    Ini ini = {};
    puf_ini_load_file(&ini, default_ini);
    puf_ini_load_file(&ini, env_ini);
    Dict* env_kwargs = puf_ini_section(&ini, "env", 0);

    // pufferl.cu:1878-1887: cudaMalloc, then cudaMemset to 0. (It also allocates an action mask set to 1, which
    // puf_vec_create does not take: a GPU env never sees it.)
    const size_t n = (size_t)total_agents;
    bool ok = device_alloc_zeroed(&R.obs, n * OBS_SIZE) && device_alloc_zeroed(&R.actions, n * NUM_ATNS) &&
              device_alloc_zeroed(&R.rewards, n) && device_alloc_zeroed(&R.terminals, n);
    if (ok) R.envs = puf_vec_create(total_agents, env_kwargs, R.obs, R.actions, R.rewards, R.terminals);
    puf_ini_free(&ini);
    if (!ok || !R.envs) {
        std::fprintf(stderr, "aref_create: allocation failed\n");
        aref_destroy();
        return 1;
    }
    R.total_agents = total_agents;
    R.num_games = total_agents / N_TEAMS;
    return 0;
}

void aref_destroy(void) {
    if (R.envs) puf_close(R.envs);  // frees the env array (the renderer was never opened)
    cudaFree(R.obs);
    cudaFree(R.actions);
    cudaFree(R.rewards);
    cudaFree(R.terminals);
    R = Reference{};
}

int aref_num_games(void) {
    return R.num_games;
}

void aref_get_config(ArefConfig* out) {
    const GpuAdmiralConfig& c = d_admiral;
    *out = ArefConfig{c.width, c.height, c.curriculum_level, c.num_levels, c.reward_damage, c.reward_kill,
                      c.penalty_hit_ally, c.penalty_used_volley, c.penalty_stationary};
}

void aref_reset(void) {
    puf_reset(R.envs);
}

int aref_step(const float* actions) {
    if (!R.envs || !actions || !valid_actions(actions)) return -1;
    // The trainer's policy writes its sampled actions into this buffer before puf_step.
    cudaMemcpy(R.actions, actions, sizeof(float) * (size_t)R.total_agents * NUM_ATNS, cudaMemcpyHostToDevice);
    puf_step(R.envs);
    return 0;
}

int aref_get_state(int game, ArefState* out) {
    if (!valid_game(game)) return -1;
    const Env& e = R.envs[game];
    ArefState s{};
    std::memcpy(s.ships, e.ships, sizeof(s.ships));
    for (int t = 0; t < N_TEAMS; t++) {
        s.episode_return[t] = e.logs[t].episode_return;
        s.episode_length[t] = e.logs[t].episode_length;
        s.score[t] = e.logs[t].score;
        s.team_kills[t] = e.team_kills[t];
    }
    s.rng = e.rng;
    s.env_id = e.env_id;
    s.tick = e.tick;
    s.max_ticks = e.max_ticks;
    s.curr_level = e.curr_level;
    s.curr_adv_team = e.curr_adv_team;
    s.next_adv_team = e.next_adv_team;
    s.curr_fire_side = e.curr_fire_side;
    s.curr_side_episodes = e.curr_side_episodes;
    s.curr_wind_sign = e.curr_wind_sign;
    s.spawn_bearing = e.spawn_bearing;
    s.spawn_rotation = e.spawn_rotation;
    s.spawn_spacing = e.spawn_spacing;
    s.damage_mult = e.damage_mult;
    s.wind_vx = e.wind_vx;
    s.wind_vy = e.wind_vy;
    s.episode_ended = e.episode_ended;
    s.mastery_win = e.mastery_win;
    *out = s;
    return 0;
}

int aref_set_state(int game, const ArefState* in) {
    if (!valid_game(game)) return -1;
    Env& e = R.envs[game];
    std::memcpy(e.ships, in->ships, sizeof(e.ships));
    for (int t = 0; t < N_TEAMS; t++) {
        e.logs[t].episode_return = in->episode_return[t];
        e.logs[t].episode_length = in->episode_length[t];
        e.logs[t].score = in->score[t];
        e.team_kills[t] = in->team_kills[t];
    }
    e.rng = in->rng;
    e.env_id = in->env_id;
    e.tick = in->tick;
    e.max_ticks = in->max_ticks;
    e.curr_level = in->curr_level;
    e.curr_adv_team = in->curr_adv_team;
    e.next_adv_team = in->next_adv_team;
    e.curr_fire_side = in->curr_fire_side;
    e.curr_side_episodes = in->curr_side_episodes;
    e.curr_wind_sign = in->curr_wind_sign;
    e.spawn_bearing = in->spawn_bearing;
    e.spawn_rotation = in->spawn_rotation;
    e.spawn_spacing = in->spawn_spacing;
    e.damage_mult = in->damage_mult;
    e.wind_vx = in->wind_vx;
    e.wind_vy = in->wind_vy;
    e.episode_ended = in->episode_ended;
    e.mastery_win = in->mastery_win;
    return 0;
}

int aref_get_log(int game, ArefLog* out) {
    if (!valid_game(game)) return -1;
    std::memcpy(out, &R.envs[game].log, sizeof(*out));
    return 0;
}

int aref_set_log(int game, const ArefLog* in) {
    if (!valid_game(game)) return -1;
    std::memcpy(&R.envs[game].log, in, sizeof(*in));
    return 0;
}

void aref_get_curriculum(ArefCurriculum* out) {
    cudaMemcpyFromSymbol(out, d_curriculum, sizeof(*out));
}

void aref_set_curriculum(const ArefCurriculum* in) {
    cudaMemcpyToSymbol(d_curriculum, in, sizeof(*in));
}

void aref_get_device_config(ArefDeviceConfig* out) {
    cudaMemcpyFromSymbol(out, d_admiral, sizeof(*out));
}

void aref_math_record(int on) {
    H.recording = on != 0;
    if (H.recording) {
        H.seen.clear();
        H.recorded.clear();
    }
}

int aref_math_recorded(const ArefMathCall** calls) {
    *calls = H.recorded.data();
    return (int)H.recorded.size();
}

int aref_math_override(int n, const ArefMathCall* calls, const float* results) {
    H.results.clear();
    for (int i = 0; i < n; i++) {
        if (calls[i].fn < 0 || calls[i].fn >= AREF_MATH_KINDS) {
            std::fprintf(stderr, "aref_math_override: call %d names function %d\n", i, calls[i].fn);
            H.results.clear();
            return -1;
        }
    }
    H.results.reserve((size_t)(n > 0 ? n : 0));
    for (int i = 0; i < n; i++) {
        H.results[MathKey{(uint32_t)calls[i].fn, float_bits(calls[i].x), float_bits(calls[i].y)}] = results[i];
    }
    return 0;
}

long aref_math_misses(void) {
    return H.misses;
}

long aref_math_count(int fn) {
    return fn >= 0 && fn < AREF_MATH_KINDS ? H.count[fn] : -1;
}

const float* aref_obs(void) {
    return R.obs;
}

const float* aref_rewards(void) {
    return R.rewards;
}

const float* aref_terminals(void) {
    return R.terminals;
}

}  // extern "C"
