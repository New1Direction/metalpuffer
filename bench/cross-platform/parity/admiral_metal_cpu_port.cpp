// examples/puffer_admiral.metal compiled as C++ for the CPU (see admiral_metal_shim.h), behind a C API that runs
// each kernel's threads one after another in index order, over the grid the Metal harness dispatches. Used by the
// metal-cpu test backend (admiral_metal_cpu.cpp) and by tests/test_admiral_metal_math.cpp.
//
// The layout checks below tie the port's structs to the reference's views (reference/admiral_ref.h), which the
// Metal harness relies on when it reads the port's buffers in place.
#include "admiral_metal_shim.h"

#include "puffer_admiral.metal"

#include <stddef.h>

#include "admiral_metal_cpu_port.h"
#include "admiral_ref.h"

#define ADM_SAME_OFFSET(a, b, field) static_assert(offsetof(a, field) == offsetof(b, field), #field " moved")

static_assert(sizeof(AdmShip) == sizeof(ArefShip), "ship size");
ADM_SAME_OFFSET(AdmShip, ArefShip, heading);
ADM_SAME_OFFSET(AdmShip, ArefShip, render_shot_heading);
ADM_SAME_OFFSET(AdmShip, ArefShip, team_idx);
ADM_SAME_OFFSET(AdmEnv, ArefState, episode_return);
ADM_SAME_OFFSET(AdmEnv, ArefState, episode_length);
ADM_SAME_OFFSET(AdmEnv, ArefState, score);
ADM_SAME_OFFSET(AdmEnv, ArefState, rng);
ADM_SAME_OFFSET(AdmEnv, ArefState, env_id);
ADM_SAME_OFFSET(AdmEnv, ArefState, curr_wind_sign);
ADM_SAME_OFFSET(AdmEnv, ArefState, team_kills);
ADM_SAME_OFFSET(AdmEnv, ArefState, spawn_bearing);
ADM_SAME_OFFSET(AdmEnv, ArefState, wind_vy);
ADM_SAME_OFFSET(AdmEnv, ArefState, episode_ended);
ADM_SAME_OFFSET(AdmEnv, ArefState, mastery_win);
static_assert(offsetof(AdmEnv, log) == sizeof(ArefState), "the log must follow the reference state");
static_assert(sizeof(AdmEnv) == sizeof(ArefState) + sizeof(ArefLog), "env size");
static_assert(sizeof(AdmLog) == sizeof(ArefLog), "log size");
static_assert(sizeof(AdmCurriculum) == sizeof(ArefCurriculum), "curriculum size");
ADM_SAME_OFFSET(AdmCurriculum, ArefCurriculum, level_wins);
ADM_SAME_OFFSET(AdmCurriculum, ArefCurriculum, num_wins);
ADM_SAME_OFFSET(AdmCurriculum, ArefCurriculum, total_games);
static_assert(sizeof(AdmLevelConfig) == sizeof(ArefLevelConfig), "level config size");
ADM_SAME_OFFSET(AdmLevelConfig, ArefLevelConfig, enemy_health);
ADM_SAME_OFFSET(AdmLevelConfig, ArefLevelConfig, ticks);
static_assert(offsetof(AdmConfig, fp_barrier) == sizeof(ArefDeviceConfig), "fp_barrier must follow the config");
ADM_SAME_OFFSET(AdmConfig, ArefDeviceConfig, penalty_stationary);
ADM_SAME_OFFSET(AdmConfig, ArefDeviceConfig, curriculum);
static_assert(sizeof(AdmMathCall) == sizeof(ArefMathCall), "math call size");
static_assert(ADM_MATH_SIN == AREF_MATH_SIN && ADM_MATH_REMAINDER == AREF_MATH_REMAINDER, "math function ids");
static_assert(ADM_OBS_SIZE == AREF_OBS_SIZE && ADM_NUM_ATNS == AREF_NUM_ATNS, "agent sizes");

static_assert(sizeof(AdmEnv) == ADMCPU_ENV_BYTES && sizeof(AdmCurriculum) == ADMCPU_CURRICULUM_BYTES &&
              sizeof(AdmConfig) == ADMCPU_CONFIG_BYTES, "admiral_metal_cpu_port.h sizes");

namespace {

// Threads in the grid the Metal harness dispatches: whole threadgroups of 256.
uint grid_threads(uint threads) {
    return (threads + 255u) / 256u * 256u;
}

}  // namespace

extern "C" {

void admcpu_vec_create(void* envs, void* curriculum, const void* config, uint num_games) {
    const uint n = num_games;
    for (uint t = 0; t < grid_threads(n); t++) {
        adm_vec_create((AdmEnv*)envs, (AdmCurriculum*)curriculum, *(const AdmConfig*)config, n, t);
    }
}

void admcpu_step(void* envs, const float* actions, float* rewards, float* terminals, const void* config,
                 uint num_games) {
    const uint n = num_games;
    for (uint t = 0; t < grid_threads(n); t++) {
        adm_step((AdmEnv*)envs, actions, rewards, terminals, *(const AdmConfig*)config, n, t);
    }
}

void admcpu_curriculum(void* envs, void* curriculum, const void* config, uint num_games) {
    const uint n = num_games;
    adm_curriculum((AdmEnv*)envs, (AdmCurriculum*)curriculum, *(const AdmConfig*)config, n, 0u);
}

void admcpu_observe(void* envs, float* observations, float* rewards, float* terminals, const void* config,
                    uint num_games, uint reset_all) {
    const uint n = num_games, r = reset_all;
    for (uint t = 0; t < grid_threads(n * ADM_THREADS_PER_ENV); t++) {
        adm_observe((AdmEnv*)envs, observations, rewards, terminals, *(const AdmConfig*)config, n, r, t);
    }
}

void admcpu_math_eval(const void* calls, float* results, const void* config, uint count) {
    const uint n = count;
    for (uint t = 0; t < grid_threads(n); t++) {
        adm_math_eval((const AdmMathCall*)calls, results, *(const AdmConfig*)config, n, t);
    }
}

float admcpu_fmodf(float x, float y) {
    return adm_fmodf(x, y);
}

float admcpu_remainderf(float x, float y) {
    return adm_remainderf(x, y);
}

}  // extern "C"
