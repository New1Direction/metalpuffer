// Copies between admiral.cu's Env and the plain view of one game in admiral_ref.h (ArefState). Shared by the two
// translation units that compile admiral.cu: the reference (admiral_ref.cpp) and the CUDA parity harness
// (cuda/admiral_parity_cuda.cu). Include it after admiral.cu. Env fields that no kernel reads or writes (agents,
// num_agents, tag, boundary_reached and the rest of logs[team]) are not part of the view and are left alone.
#pragma once

#include <cstring>

#include "admiral_ref.h"

static inline void aref_env_to_state(const Env& e, ArefState* out) {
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
}

static inline void aref_state_to_env(const ArefState* in, Env& e) {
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
}
