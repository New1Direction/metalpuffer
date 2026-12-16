// Portable reference for PufferLib's CUDA Admiral. See admiral_ref.h.
//
// Restated here rather than taken from upstream: BLOCK_SIZE and grid_size, which pufferl.cu defines before it
// includes the env source (pufferl.cu:59-62); the buffer setup of pufferl.cu:1878-1887; and the copies between
// admiral.cu's Env and the plain C views in admiral_ref.h. Every kernel and every host function that simulates,
// observes, rewards or advances the curriculum is upstream's own code, compiled as it is.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>

#define BLOCK_SIZE 256
int grid_size(int N) {
    return (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
}

// Upstream's warnings only: comparisons of int with MAX_LEVEL (a size_t), and helpers in ini.h and pufferenv.h
// that this build does not call.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "ocean/admiral/admiral.cu"
#pragma GCC diagnostic pop

#include "admiral_ref.h"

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

void aref_get_curriculum(ArefCurriculum* out) {
    cudaMemcpyFromSymbol(out, d_curriculum, sizeof(*out));
}

void aref_set_curriculum(const ArefCurriculum* in) {
    cudaMemcpyToSymbol(d_curriculum, in, sizeof(*in));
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
