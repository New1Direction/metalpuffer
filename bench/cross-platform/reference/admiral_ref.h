// Portable reference for PufferLib's CUDA Admiral (ocean/admiral/admiral.cu at the pinned commit, vendored in
// reference/pufferlib/ocean/admiral). admiral_ref.cpp compiles the upstream file verbatim on the CPU through the
// host emulation of the CUDA runtime (cuda/emu/cuda_runtime.h): only its kernel launches are rewritten, into
// loops over every thread of the grid in index order (EMU_SED in the Makefile). It is driven through upstream's
// own host API as pufferl.cu drives a GPU env: buffers allocated and zeroed (pufferl.cu:1878-1887),
// puf_vec_create (pufferl.cu:972-976), puf_reset once (pufferl.cu:1206), then puf_step per step (pufferl.cu:1273).
//
// Agents are teams: agent = game * 2 + team, in every buffer. Each agent observes 188 fp32 values and acts with
// 15 action indices, ship by ship (rudder 0-4, sail angle 0-4, fire 0-2), as float, as the trainer writes them.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AREF_N_TEAMS 2
#define AREF_SHIPS_PER_TEAM 5
#define AREF_NUM_SHIPS 10
#define AREF_ACTIONS_PER_SHIP 3
#define AREF_NUM_ATNS 15
#define AREF_OBS_SIZE 188
#define AREF_NUM_LEVELS 20
#define AREF_MASTERY_ENVS 100
#define AREF_ENVS_PER_LEVEL 32

// admiral.h's Ship, field for field.
typedef struct {
    float x, y, cooldown_left, cooldown_right, heading, health, health_old, rudder, sail_angle, speed, vx, vy;
    float render_shot_heading;
    int32_t render_shot_ticks, team_idx;
} ArefShip;

// One game's state: admiral.cu's Env without its trainer-facing fields (the agents' buffer pointers, num_agents,
// tag, boundary_reached) and without its cumulative Log (aref_get_log). episode_return, episode_length and score
// are Env.logs[team], the only Log fields the kernels write per episode.
typedef struct {
    ArefShip ships[AREF_NUM_SHIPS];
    float episode_return[AREF_N_TEAMS], episode_length[AREF_N_TEAMS], score[AREF_N_TEAMS];
    uint32_t rng;
    int32_t env_id, tick, max_ticks, curr_level, curr_adv_team, next_adv_team, curr_fire_side, curr_side_episodes,
        curr_wind_sign;
    int32_t team_kills[AREF_N_TEAMS];
    float spawn_bearing, spawn_rotation, spawn_spacing, damage_mult, wind_vx, wind_vy;
    uint8_t episode_ended, mastery_win;
} ArefState;

// admiral.h's Log: per-env sums over finished episodes, as the kernels accumulate them.
typedef struct {
    float kills, adv_kills, episode_return, episode_length, score, policy_0_score, policy_1_score, draw_rate,
        curr_level, curr_win_rate, curr_mastered_level, n;
} ArefLog;

// admiral.cu's GpuCurriculum: the device-wide curriculum every env reads and the curriculum kernel writes.
typedef struct {
    uint8_t wins[AREF_MASTERY_ENVS];
    uint8_t level_wins[AREF_NUM_LEVELS * AREF_ENVS_PER_LEVEL];
    int32_t num_wins, mastered_level, total_games;
} ArefCurriculum;

// The scalars of admiral.cu's GpuAdmiralConfig, as puf_vec_create fills them from the [env] section.
typedef struct {
    int32_t width, height, curriculum_level, num_levels;
    float reward_damage, reward_kill, penalty_hit_ally, penalty_used_volley, penalty_stationary;
} ArefConfig;

// Loads default_ini then env_ini with upstream's parser and calls puf_vec_create with their [env] section, on
// zeroed buffers for total_agents agents (total_agents / 2 games). Returns 0 on success.
int aref_create(int total_agents, const char* default_ini, const char* env_ini);
void aref_destroy(void);
int aref_num_games(void);
void aref_get_config(ArefConfig* out);
void aref_reset(void);                    // upstream puf_reset
int aref_step(const float* actions);      // upstream puf_step; actions [agents][15]. Returns 0, or -1 if invalid
int aref_get_state(int game, ArefState* out);       // 0, or -1 if game is out of range
int aref_set_state(int game, const ArefState* in);  // for constructed scenes and re-synced comparisons
int aref_get_log(int game, ArefLog* out);
void aref_get_curriculum(ArefCurriculum* out);
void aref_set_curriculum(const ArefCurriculum* in);
const float* aref_obs(void);        // [agents][188]
const float* aref_rewards(void);    // [agents]
const float* aref_terminals(void);  // [agents]

#ifdef __cplusplus
}
#endif
