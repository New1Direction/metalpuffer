// Tests of the Admiral reference: PufferLib's CUDA Admiral (admiral.cu, pinned) compiled verbatim under the host
// CUDA emulation and driven through puf_vec_create, puf_reset and puf_step. Expected values are worked out by hand
// from the upstream source and upstream config/admiral.ini, not taken from the reference.
// Build and run: make -C bench/cross-platform test-admiral
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "admiral_ref.h"

static int failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
    } \
} while (0)

static const char* DEFAULT_INI = "reference/pufferlib/config/default.ini";
static const char* ADMIRAL_INI = "reference/pufferlib/config/admiral.ini";

// 720 games reach past the last curriculum band (games 676-707 play level 20).
#define GAMES 720
#define AGENTS (2 * GAMES)

// Columns of admiral.h's CURRICULUM table (admiral.h:102-145), indexed by level.
static const int TICKS[21] = {0, 10, 50, 15, 50, 50, 60, 70, 140, 20, 240, 30, 240, 280, 360, 280, 130, 140, 360,
                              360, 300};
static const float DAMAGE[21] = {0, 3.0f, 2.5f, 4.0f, 3.0f, 2.0f, 2.5f, 2.5f, 1.0f, 2.0f, 1.5f, 2.0f, 2.0f, 2.5f,
                                 2.5f, 2.5f, 2.5f, 2.5f, 2.5f, 2.5f, 1.0f};
static const float ENEMY_HEALTH[21] = {0, 0.5f, 0.75f, 0.02f, 0.02f, 0.5f, 0.1f, 0.1f, 0.1f, 0.5f, 0.1f, 0.75f,
                                       0.02f, 0.1f, 0.25f, 0.1f, 1.0f, 1.0f, 0.25f, 0.25f, 1.0f};
static const float SEPARATION[21] = {0, 150, 150, 164, 275, 100, 100, 150, 300, 100, 400, 100, 450, 500, 500, 500,
                                     100, 100, 500, 500, 350};
static const float WIND_SPEED[21] = {0, 10, 10, 15, 10, 10, 10, 10, 10, 10, 15, 10, 20, 15, 15, 15, 10, 10, 15,
                                     10, 10};
// Spawn speeds as multiples of MS: centre and jitter for the advantaged team (A) and the other team (B).
static const float A_SPEED[21] = {0, 0.5f, 0.5f, 0, 0, 0.5f, 0.5f, 1.0f, 1.0f, 0.6f, 1.0f, 0.6f, 0.5f, 1.0f, 1.0f,
                                  1.0f, 0.5f, 0.5f, 1.0f, 1.0f, 1.0f};
static const float A_JITTER[21] = {0, 0.4f, 0.3f, 0, 0, 0, 0, 0, 0, 0, 0.2f, 0, 0.3f, 0, 0, 0, 0, 0, 0, 0.3f, 0.3f};
static const float B_SPEED[21] = {0, 0.0f, 0.1f, 0, 0, 0.1f, 0.0f, 0.2f, 0.1f, 0.3f, 0.2f, 0.3f, 0.1f, 0.1f, 0.1f,
                                  0.1f, 0.1f, 0.1f, 0.1f, 0.2f, 1.0f};
static const float B_JITTER[21] = {0, 0.2f, 0.2f, 0, 0, 0, 0, 0, 0, 0, 0.1f, 0, 0.1f, 0, 0, 0, 0, 0, 0, 0.1f, 0.3f};
// gpu_sample draws only when its span is not 0 (admiral.cu:135-140). A spawn with curr_side_episodes even draws
// bearing, spacing (span 50) and rotation (span 0 below level 4), then always enemy heading, wind heading, the
// advantaged speed and the enemy speed (admiral.cu:178-200). Counted from the jitter columns:
static const int FIRST_SPAWN_DRAWS[21] = {0, 6, 6, 3, 3, 5, 5, 5, 5, 5, 7, 5, 7, 5, 5, 5, 3, 3, 5, 7, 7};
static const int SECOND_SPAWN_DRAWS[21] = {0, 4, 4, 2, 0, 2, 2, 2, 2, 2, 4, 2, 4, 2, 2, 2, 0, 0, 2, 4, 4};

static const float MS = 5.66f;
static const float STATIONARY = 0.01f * 5.66f;  // STATIONARY_SPEED_THRESHOLD
static const float H_PI = 1.570796327f;
static const float TWO_PI = 6.283185307f;

// glibc's rand_r, which gpu_rand_r restates (admiral.cu:120-133): one draw is three LCG steps.
static unsigned int lcg_steps(unsigned int seed, int steps) {
    for (int i = 0; i < steps; i++) seed = seed * 1103515245u + 12345u;
    return seed;
}

// curriculum_level_for_env (admiral.h:149) with the configured level 1 and 20 levels.
static int expected_level(int game) {
    if (game < 100) return 1;
    int level = (game - 100) / 32 + 1;
    if (level >= 1) level++;
    return level <= 20 ? level : 1;
}

static const float* agent_obs(int game, int team) {
    return aref_obs() + (size_t)(2 * game + team) * AREF_OBS_SIZE;
}

static float noop_actions[AGENTS * AREF_NUM_ATNS];

static void fill_noop(float* a, int agents) {
    for (int i = 0; i < agents * AREF_NUM_ATNS; i++) {
        a[i] = (i % 3 == 2) ? 1.0f : 2.0f;  // rudder 0, sail angle 0, no fire
    }
}

static void test_config_comes_from_admiral_ini(void) {
    ArefConfig c;
    aref_get_config(&c);
    CHECK(c.width == 2000 && c.height == 2000, "arena %dx%d", c.width, c.height);
    CHECK(c.curriculum_level == 1 && c.num_levels == 20, "curriculum %d of %d", c.curriculum_level, c.num_levels);
    CHECK(c.reward_damage == 0.5f && c.reward_kill == 0.19897151f, "rewards %g %g", c.reward_damage, c.reward_kill);
    CHECK(c.penalty_hit_ally == -0.542492926f && c.penalty_used_volley == 0.0f &&
          c.penalty_stationary == -0.00454199314f, "penalties %g %g %g", c.penalty_hit_ally,
          c.penalty_used_volley, c.penalty_stationary);
}

// puf_vec_create (admiral.cu:779-793): rng = game, a spawn variant from game % 8 and the level of the game's band.
static void test_vec_create(void) {
    CHECK(aref_num_games() == GAMES, "games %d", aref_num_games());
    for (int g = 0; g < GAMES; g++) {
        ArefState s;
        aref_get_state(g, &s);
        int variant = g % 8, pair = variant / 2;
        CHECK(s.rng == (unsigned)g && s.env_id == g, "game %d rng %u id %d", g, s.rng, s.env_id);
        CHECK(s.curr_level == expected_level(g), "game %d level %d", g, s.curr_level);
        CHECK(s.next_adv_team == variant % 2, "game %d next adv %d", g, s.next_adv_team);
        CHECK(s.curr_fire_side == (pair < 2 ? -1 : 1) && s.curr_wind_sign == (pair % 2 == 0 ? 1 : -1),
              "game %d sides %d %d", g, s.curr_fire_side, s.curr_wind_sign);
        CHECK(s.tick == 0 && s.max_ticks == 0 && s.curr_side_episodes == 0, "game %d counters", g);
        CHECK(s.ships[0].health == 0.0f && s.ships[9].x == 0.0f, "game %d ships not zero", g);
    }
    ArefCurriculum c;
    aref_get_curriculum(&c);
    CHECK(c.mastered_level == 0 && c.num_wins == 0 && c.total_games == 0, "curriculum %d %d %d",
          c.mastered_level, c.num_wins, c.total_games);
    const float* obs = aref_obs();
    long nonzero = 0;
    for (long i = 0; i < (long)AGENTS * AREF_OBS_SIZE; i++) nonzero += obs[i] != 0.0f;
    CHECK(nonzero == 0, "%ld observation values written before puf_reset", nonzero);
}

static void check_spawned_ships(int g, const ArefState* s, int level) {
    int adv = s->curr_adv_team;
    for (int i = 0; i < AREF_NUM_SHIPS; i++) {
        const ArefShip* sh = &s->ships[i];
        float health = sh->team_idx == adv ? 1.0f : ENEMY_HEALTH[level];
        CHECK(sh->team_idx == i / 5, "game %d ship %d team %d", g, i, sh->team_idx);
        CHECK(sh->health == health && sh->health_old == health, "game %d ship %d health %g", g, i, sh->health);
        CHECK(sh->cooldown_left == 1.0f && sh->cooldown_right == 1.0f, "game %d ship %d cooldowns", g, i);
        CHECK(sh->rudder == 0.0f && sh->sail_angle == 0.0f && sh->render_shot_ticks == 0, "game %d ship %d", g, i);
        // remainderf gives (-pi, pi]; adding TWO_PI to a tiny negative remainder can round up to TWO_PI itself.
        CHECK(sh->heading >= 0.0f && sh->heading <= TWO_PI, "game %d ship %d heading %g", g, i, sh->heading);
        CHECK(fabsf(hypotf(sh->vx, sh->vy) - sh->speed) <= 1e-4f, "game %d ship %d velocity", g, i);
        // One speed per team, drawn from centre +- jitter and clamped at 0 but not at MS (admiral.cu:199-202,
        // 236): levels 10, 19 and 20 can start ships faster than top speed until gpu_move clamps them.
        float centre = sh->team_idx == adv ? A_SPEED[level] : B_SPEED[level];
        float jitter = sh->team_idx == adv ? A_JITTER[level] : B_JITTER[level];
        CHECK(sh->speed == s->ships[sh->team_idx * 5].speed, "game %d ship %d speed differs in its team", g, i);
        if (jitter == 0.0f) {
            CHECK(sh->speed == MS * centre, "game %d ship %d speed %g", g, i, sh->speed);
        } else {
            CHECK(sh->speed >= MS * fmaxf(0.0f, centre - jitter) - 1e-4f && sh->speed <= MS * (centre + jitter) + 1e-4f,
                  "game %d ship %d speed %g", g, i, sh->speed);
        }
    }
    for (int k = 0; k < 5; k++) {  // ship k of each team shares a lane; targets sit one separation away
        const ArefShip* a = &s->ships[adv * 5 + k];
        const ArefShip* b = &s->ships[(1 - adv) * 5 + k];
        float sep = hypotf(b->x - a->x, b->y - a->y);
        CHECK(fabsf(sep - SEPARATION[level]) < 0.01f, "game %d lane %d separation %g", g, k, sep);
        if (k > 0) {
            const ArefShip* p = &s->ships[adv * 5 + k - 1];
            float lane = hypotf(a->x - p->x, a->y - p->y);
            CHECK(fabsf(lane - s->spawn_spacing) < 0.01f, "game %d lane spacing %g vs %g", g, lane,
                  s->spawn_spacing);
        }
    }
}

// puf_reset (admiral.cu:817-822): every game spawns its first episode and is observed.
static void test_first_spawn(void) {
    for (int g = 0; g < GAMES; g++) {
        ArefState s;
        aref_get_state(g, &s);
        int level = expected_level(g);
        CHECK(s.curr_adv_team == (g % 8) % 2 && s.next_adv_team == 1 - s.curr_adv_team, "game %d adv", g);
        CHECK(s.curr_side_episodes == 1 && s.tick == 0 && s.max_ticks == TICKS[level], "game %d episode %d ticks %d",
              g, s.curr_side_episodes, s.max_ticks);
        CHECK(s.damage_mult == DAMAGE[level], "game %d damage %g", g, s.damage_mult);
        CHECK(s.rng == lcg_steps((unsigned)g, 3 * FIRST_SPAWN_DRAWS[level]), "game %d level %d rng %u", g, level,
              s.rng);
        CHECK(s.spawn_spacing >= 150.0f && s.spawn_spacing <= 250.0f, "game %d spacing %g", g, s.spawn_spacing);
        float base_rotation = (float)((g / 8) % 4) * H_PI;  // rotation_idx (admiral.cu:181) with no episodes yet
        if (level <= 3) {
            CHECK(s.spawn_rotation == base_rotation, "game %d rotation %g", g, s.spawn_rotation);
        } else {
            float span = 0.785398163f * (float)((level < 6 ? level - 1 : 5) - 2) / 3.0f;
            CHECK(fabsf(s.spawn_rotation - base_rotation) <= span * 1.0001f, "game %d rotation %g", g,
                  s.spawn_rotation);
        }
        CHECK(fabsf(hypotf(s.wind_vx, s.wind_vy) - WIND_SPEED[level]) < 1e-4f, "game %d wind", g);
        CHECK(s.team_kills[0] == 0 && s.team_kills[1] == 0 && s.episode_ended == 0, "game %d kills", g);
        check_spawned_ships(g, &s, level);

        // Observations (admiral.cu:266-345); team 1 sees positions, velocities, headings and wind negated.
        for (int team = 0; team < 2; team++) {
            const float* o = agent_obs(g, team);
            float flip = team == 0 ? 1.0f : -1.0f;
            CHECK(o[0] == 0.0f, "game %d team %d obs[0] %g", g, team, o[0]);
            CHECK(o[1] == flip * s.wind_vx * 0.1f && o[2] == flip * s.wind_vy * 0.1f, "game %d team %d wind", g,
                  team);
            for (int slot = 0; slot < 10; slot++) {
                int owner = slot < 5 ? team : 1 - team;
                const ArefShip* sh = &s.ships[owner * 5 + slot % 5];
                const float* f = o + 3 + slot * 11;
                CHECK(f[0] == flip * (2.0f * sh->x / 2000.0f - 1.0f), "game %d team %d slot %d x", g, team, slot);
                CHECK(f[3] == flip * sh->vy / MS && f[4] == sh->health, "game %d team %d slot %d", g, team, slot);
                CHECK(f[5] == 1.0f && f[6] == 1.0f && f[7] == 0.0f && f[8] == 0.0f, "game %d slot %d", g, slot);
                CHECK(fabsf(f[9] - flip * cosf(sh->heading)) <= 1e-6f, "game %d slot %d cos", g, slot);
            }
            for (int k = 0; k < 5; k++) {
                const ArefShip* sh = &s.ships[team * 5 + k];
                CHECK(o[163 + k * 5 + 2] == sh->speed / MS, "game %d team %d sail obs %d", g, team, k);
            }
        }
        CHECK(aref_rewards()[2 * g] == 0.0f && aref_terminals()[2 * g + 1] == 0.0f, "game %d reward", g);
    }
}

// No-op actions (rudder 0, sail 0, no fire): nobody fires, so every episode times out as a draw. The step after
// tick max_ticks ends it with reward -1 for both teams and no physics (admiral.cu:550-553, 505-507).
static void test_noop_episodes_time_out_as_draws(void) {
    static ArefState first[GAMES];
    for (int g = 0; g < GAMES; g++) aref_get_state(g, &first[g]);
    ArefCurriculum c;
    float* obs = (float*)aref_obs();
    for (int step = 0; step <= 10; step++) {
        // Every value is rewritten at every step: none of the trainer's zeroed buffer survives (unlike Breakout).
        for (long i = 0; i < (long)AGENTS * AREF_OBS_SIZE; i++) obs[i] = NAN;
        aref_step(noop_actions);
        long unwritten = 0;
        for (long i = 0; i < (long)AGENTS * AREF_OBS_SIZE; i++) unwritten += isnan(obs[i]) != 0;
        CHECK(unwritten == 0, "step %d left %ld observation values unwritten", step, unwritten);
        for (int g = 0; g < GAMES; g++) {
            int level = first[g].curr_level;
            float term = aref_terminals()[2 * g];
            CHECK(term == (step == TICKS[level] ? 1.0f : 0.0f) && aref_terminals()[2 * g + 1] == term,
                  "game %d step %d terminal %g", g, step, term);
            if (step == TICKS[level]) {
                CHECK(aref_rewards()[2 * g] == -1.0f && aref_rewards()[2 * g + 1] == -1.0f, "game %d draw %g %g", g,
                      aref_rewards()[2 * g], aref_rewards()[2 * g + 1]);
                continue;
            }
            // Before the end only the stationary penalty pays: one per live ship slower than 1% of top speed,
            // summed ship by ship (admiral.cu:399-401). No ship reaches a wall this early.
            ArefState s;
            aref_get_state(g, &s);
            CHECK(s.tick == step + 1, "game %d tick %d", g, s.tick);
            for (int team = 0; team < 2; team++) {
                float want = 0.0f;
                for (int k = 0; k < 5; k++) {
                    const ArefShip* sh = &s.ships[team * 5 + k];
                    if (sh->health > 0.0f && sh->speed < STATIONARY) want += -0.00454199314f;
                }
                CHECK(aref_rewards()[2 * g + team] == want, "game %d step %d team %d reward %.9g, want %.9g", g, step,
                      team, aref_rewards()[2 * g + team], want);
            }
        }
    }
    long level1 = 0;
    for (int g = 0; g < GAMES; g++) {
        if (first[g].curr_level != 1) continue;
        level1++;
        ArefState s;
        ArefLog log;
        aref_get_state(g, &s);
        aref_get_log(g, &log);
        // The new episode: the other team is advantaged, the wind side flips after two episodes, and the second
        // spawn draws neither bearing nor spacing nor rotation (curr_side_episodes is odd).
        CHECK(s.tick == 0 && s.curr_side_episodes == 2 && s.curr_adv_team == first[g].next_adv_team,
              "game %d new episode %d %d", g, s.curr_side_episodes, s.curr_adv_team);
        CHECK(s.curr_wind_sign == -first[g].curr_wind_sign, "game %d wind sign", g);
        CHECK(s.rng == lcg_steps(first[g].rng, 3 * SECOND_SPAWN_DRAWS[1]), "game %d rng %u", g, s.rng);
        CHECK(s.spawn_bearing == first[g].spawn_bearing && s.spawn_spacing == first[g].spawn_spacing,
              "game %d spawn kept", g);
        // add_log and gpu_end_episode count each team (admiral.cu:493-541).
        CHECK(log.n == 2.0f && log.draw_rate == 2.0f && log.policy_0_score == 0.0f && log.curr_win_rate == 0.0f,
              "game %d log n %g draws %g", g, log.n, log.draw_rate);
        CHECK(log.curr_level == 2.0f && log.episode_length == 20.0f && log.kills == 0.0f, "game %d log", g);
    }
    aref_get_curriculum(&c);
    CHECK(c.total_games == level1 && c.num_wins == 0 && c.mastered_level == 0, "curriculum games %d wins %d",
          c.total_games, c.num_wins);
}

// A scene on game 0: every ship dead except team 0's ship 0 and team 1's ship 0, 100 m off its port beam, in
// still air. Firing side +1 (action 2) shoots along heading + pi/2 (admiral.cu:448).
static void broadside_scene(ArefState* s) {
    aref_get_state(0, s);
    for (int i = 0; i < AREF_NUM_SHIPS; i++) {
        ArefShip* sh = &s->ships[i];
        memset(sh, 0, sizeof(*sh));
        sh->team_idx = i / 5;
        sh->x = 200.0f + 150.0f * (float)i;
        sh->y = 300.0f;
        sh->cooldown_left = sh->cooldown_right = 1.0f;
    }
    s->ships[0] = (ArefShip){.x = 1000.0f, .y = 1000.0f, .cooldown_left = 1.0f, .cooldown_right = 1.0f,
                             .health = 1.0f, .health_old = 1.0f, .team_idx = 0};
    s->ships[5] = (ArefShip){.x = 1000.0f, .y = 1100.0f, .cooldown_left = 1.0f, .cooldown_right = 1.0f,
                             .health = 0.5f, .health_old = 0.5f, .team_idx = 1};
    s->wind_vx = s->wind_vy = 0.0f;
    s->tick = 0;
    s->max_ticks = 10;
    s->curr_level = 1;
    s->curr_adv_team = 0;
    s->damage_mult = 3.0f;
    s->team_kills[0] = s->team_kills[1] = 0;
}

static void test_broadside_damage_cooldown_and_kill(void) {
    ArefState s;
    broadside_scene(&s);
    aref_set_state(0, &s);
    static float actions[AGENTS * AREF_NUM_ATNS];
    memcpy(actions, noop_actions, sizeof(actions));
    actions[2] = 2.0f;  // game 0, team 0, ship 0: fire side +1
    // 100 m: range factor 0.75, damage 0.1 * 3 * 0.75 = 0.225. The side reloads 0.5 a tick, so it fires every
    // second step: hits at steps 1, 3 and 5, the last one capped at the remaining 0.05 health, which kills.
    // Nothing moves, so steps 1 and 3 deal the same damage, logged as the score; step 5 deals the health left.
    const float health_after[6] = {0, 0.275f, 0.275f, 0.05f, 0.05f, 0.0f};
    float volley = 0.0f;
    for (int step = 1; step <= 5; step++) {
        float before = s.ships[5].health;
        aref_step(actions);
        aref_get_state(0, &s);
        const ArefShip* target = &s.ships[5];
        CHECK(fabsf(target->health - health_after[step]) < 1e-5f, "step %d health %.9g", step, target->health);
        if (step == 1) volley = s.score[0];
        float damage = step == 5 ? before : (step % 2 == 1 ? volley : 0.0f);
        CHECK(step % 2 == 0 || target->health == before - damage, "step %d health %.9g", step, target->health);
        float r0 = aref_rewards()[0], r1 = aref_rewards()[1];
        if (step % 2 == 1) {
            CHECK(s.ships[0].cooldown_right == 0.0f && s.ships[0].cooldown_left == 1.0f, "step %d cooldowns", step);
            CHECK(s.ships[0].render_shot_ticks == 6 && s.ships[0].render_shot_heading == H_PI, "step %d shot", step);
            // Both ships sit still in still air: the shooter pays the stationary penalty after its shot.
            float want = 0.0f + 0.5f * damage;
            if (step == 5) want += 0.19897151f;
            want += -0.00454199314f;
            CHECK(r0 == want, "step %d reward %.9g, want %.9g", step, r0, want);
        } else {
            CHECK(s.ships[0].cooldown_right == 0.5f && target->health == before, "step %d reload %g", step,
                  s.ships[0].cooldown_right);
            CHECK(r0 == -0.00454199314f, "step %d reward %.9g", step, r0);
        }
        // The target pays it too while alive; killed at step 5, it still takes its turn but pays nothing.
        CHECK(r1 == (step < 5 ? -0.00454199314f : 0.0f), "step %d team 1 reward %.9g", step, r1);
    }
    CHECK(s.ships[5].health == 0.0f && s.team_kills[0] == 1 && s.team_kills[1] == 0, "kill %g %d", s.ships[5].health,
          s.team_kills[0]);
    CHECK(fabsf(s.score[0] - 0.5f) < 1e-5f, "damage dealt %g", s.score[0]);
    CHECK(aref_terminals()[0] == 0.0f, "one kill must not end the episode");
}

// Five shooters each kill their lane's target in one volley: the episode ends at once with outcome +1, and a
// flawless full kill at level 1 is a mastery win. With 89 wins already banked, it is the 90th, so the curriculum
// masters level 1 and game 0 respawns at level 2 in the same puf_step (admiral.cu:633-675, 685-693).
static void test_full_kill_masters_level_one(void) {
    ArefState s;
    broadside_scene(&s);
    for (int k = 0; k < 5; k++) {
        float x = 600.0f + 200.0f * (float)k;
        s.ships[k] = (ArefShip){.x = x, .y = 1000.0f, .cooldown_left = 1.0f, .cooldown_right = 1.0f, .health = 1.0f,
                                .health_old = 1.0f, .team_idx = 0};
        s.ships[5 + k] = (ArefShip){.x = x, .y = 1100.0f, .cooldown_left = 1.0f, .cooldown_right = 1.0f,
                                    .health = 0.1f, .health_old = 0.1f, .team_idx = 1};
    }
    int next_adv = s.next_adv_team;
    aref_set_state(0, &s);
    ArefCurriculum c;
    aref_get_curriculum(&c);
    int games_before = c.total_games;
    memset(c.wins, 0, sizeof(c.wins));
    for (int e = 1; e <= 89; e++) c.wins[e] = 1;
    c.num_wins = 89;
    aref_set_curriculum(&c);

    static float actions[AGENTS * AREF_NUM_ATNS];
    memcpy(actions, noop_actions, sizeof(actions));
    for (int k = 0; k < 5; k++) actions[k * 3 + 2] = 2.0f;
    ArefLog before, after;
    aref_get_log(0, &before);
    aref_step(actions);
    aref_get_log(0, &after);

    // Per ship: volley penalty 0, damage reward 0.5 * 0.1, kill reward, stationary penalty; then the win, (5-0)/5.
    float want0 = 0.0f;
    for (int k = 0; k < 5; k++) {
        want0 += 0.0f;
        want0 += 0.5f * 0.1f;
        want0 += 0.19897151f;
        want0 += -0.00454199314f;
    }
    want0 += 1.0f;
    CHECK(aref_terminals()[0] == 1.0f && aref_terminals()[1] == 1.0f, "terminals");
    CHECK(aref_rewards()[0] == want0, "winner reward %.9g, want %.9g", aref_rewards()[0], want0);
    CHECK(aref_rewards()[1] == -1.0f, "loser reward %.9g (dead ships pay no stationary penalty)", aref_rewards()[1]);
    CHECK(after.policy_0_score - before.policy_0_score == 2.0f && after.curr_win_rate - before.curr_win_rate == 2.0f,
          "win not logged");
    CHECK(after.adv_kills - before.adv_kills == 10.0f && after.kills - before.kills == 5.0f, "kills not logged");
    CHECK(after.curr_mastered_level - before.curr_mastered_level == 2.0f, "mastered level logged after the update");

    aref_get_curriculum(&c);
    CHECK(c.mastered_level == 1 && c.num_wins == 0 && c.total_games == games_before + 1, "curriculum %d %d %d",
          c.mastered_level, c.num_wins, c.total_games);
    int wins_left = 0;
    for (int e = 0; e < AREF_MASTERY_ENVS; e++) wins_left += c.wins[e];
    CHECK(wins_left == 0 && c.level_wins[0] == 1, "wins %d level_wins[0] %d", wins_left, c.level_wins[0]);

    aref_get_state(0, &s);
    CHECK(s.curr_level == 2 && s.max_ticks == 50 && s.damage_mult == 2.5f && s.tick == 0, "respawn level %d ticks %d",
          s.curr_level, s.max_ticks);
    CHECK(s.curr_adv_team == next_adv && s.ships[(1 - next_adv) * 5].health == 0.75f, "respawn sides");
    CHECK(s.ships[0].health > 0.0f && s.team_kills[0] == 0, "respawned ships");

    // Games outside the mastery bin take their new level at their next episode end: game 100 played level 2 and
    // now drops to level 1, because level 2 is the new current level and its band shifts down.
    ArefState g100;
    aref_get_state(100, &g100);
    int ticks_left = g100.max_ticks - g100.tick;
    for (int step = 0; step <= ticks_left; step++) aref_step(noop_actions);
    aref_get_state(100, &g100);
    CHECK(g100.curr_level == 1 && g100.max_ticks == 10, "game 100 level %d", g100.curr_level);
}

// The device config is d_admiral itself: the [env] scalars and admiral.h's curriculum table.
static void test_device_config_is_the_constant_memory_copy(void) {
    ArefConfig c;
    ArefDeviceConfig d;
    aref_get_config(&c);
    aref_get_device_config(&d);
    CHECK(d.width == c.width && d.height == c.height && d.curriculum_level == c.curriculum_level &&
          d.num_levels == c.num_levels, "scalars differ from aref_get_config");
    CHECK(d.reward_damage == c.reward_damage && d.reward_kill == c.reward_kill &&
          d.penalty_hit_ally == c.penalty_hit_ally && d.penalty_used_volley == c.penalty_used_volley &&
          d.penalty_stationary == c.penalty_stationary, "rewards differ from aref_get_config");
    for (int level = 1; level <= 20; level++) {
        const ArefLevelConfig* l = &d.curriculum[level - 1];
        CHECK(l->ticks == TICKS[level] && l->damage == DAMAGE[level] && l->enemy_health == ENEMY_HEALTH[level],
              "level %d ticks %d damage %g health %g", level, l->ticks, l->damage, l->enemy_health);
        CHECK(l->separation == SEPARATION[level] && l->wind_speed == WIND_SPEED[level], "level %d geometry", level);
        CHECK(l->adv_speed == A_SPEED[level] && l->adv_speed_jitter == A_JITTER[level] &&
              l->enemy_speed == B_SPEED[level] && l->enemy_speed_jitter == B_JITTER[level], "level %d speeds", level);
    }
    CHECK(d.curriculum[0].bearing == 90.0f && d.curriculum[0].enemy_heading == 225.0f &&
          d.curriculum[0].wind_heading == 75.0f && d.curriculum[0].wind_heading_jitter == 15.0f, "level 1 angles");
}

static void test_set_log_round_trips(void) {
    ArefLog before, changed, after;
    CHECK(aref_get_log(3, &before) == 0, "get_log");
    changed = before;
    changed.kills += 7.0f;
    changed.n = 123.0f;
    CHECK(aref_set_log(3, &changed) == 0, "set_log");
    aref_get_log(3, &after);
    CHECK(memcmp(&after, &changed, sizeof(after)) == 0, "the log did not round-trip");
    aref_set_log(3, &before);
    fprintf(stderr, "expected rejection: ");
    CHECK(aref_set_log(GAMES, &before) == -1, "an out-of-range game must be rejected");
}

static ArefState snap_states[GAMES];
static ArefLog snap_logs[GAMES];
static ArefCurriculum snap_curriculum;
static float snap_obs[AGENTS * AREF_OBS_SIZE], snap_rew[AGENTS], snap_term[AGENTS];

static void snapshot(void) {
    for (int g = 0; g < GAMES; g++) {
        aref_get_state(g, &snap_states[g]);
        aref_get_log(g, &snap_logs[g]);
    }
    aref_get_curriculum(&snap_curriculum);
}

static void restore(void) {
    for (int g = 0; g < GAMES; g++) {
        aref_set_state(g, &snap_states[g]);
        aref_set_log(g, &snap_logs[g]);
    }
    aref_set_curriculum(&snap_curriculum);
}

static void keep_outputs(void) {
    memcpy(snap_obs, aref_obs(), sizeof(snap_obs));
    memcpy(snap_rew, aref_rewards(), sizeof(snap_rew));
    memcpy(snap_term, aref_terminals(), sizeof(snap_term));
}

static int outputs_equal(void) {
    return memcmp(snap_obs, aref_obs(), sizeof(snap_obs)) == 0 && memcmp(snap_rew, aref_rewards(), sizeof(snap_rew)) == 0 &&
           memcmp(snap_term, aref_terminals(), sizeof(snap_term)) == 0;
}

// The hook sees every libm call the kernels make, and overriding a call changes exactly what it should.
static void test_math_hook_records_and_overrides_calls(void) {
    // Step until some game ends its episode, so the step also respawns (fmodf and remainderf run only there).
    for (int i = 0; i < 64; i++) {
        ArefState s;
        aref_get_state(0, &s);
        if (s.tick == s.max_ticks) break;
        aref_step(noop_actions);
    }
    long before[AREF_MATH_KINDS];
    for (int f = 0; f < AREF_MATH_KINDS; f++) before[f] = aref_math_count(f);
    CHECK(aref_math_count(AREF_MATH_KINDS) == -1, "an unknown function must have no count");

    snapshot();
    aref_math_record(1);
    aref_step(noop_actions);
    aref_math_record(0);
    keep_outputs();
    ArefState first_state;
    aref_get_state(0, &first_state);
    CHECK(aref_terminals()[0] == 1.0f && first_state.tick == 0, "game 0 should have ended and respawned");
    for (int f = 0; f < AREF_MATH_KINDS; f++) {
        CHECK(aref_math_count(f) > before[f], "function %d was not called in a step with respawns", f);
    }
    const ArefMathCall* rec = NULL;
    int n = aref_math_recorded(&rec);
    CHECK(n > GAMES, "only %d distinct calls recorded", n);
    int kinds[AREF_MATH_KINDS] = {0};
    for (int i = 0; i < n; i++) kinds[rec[i].fn]++;
    for (int f = 0; f < AREF_MATH_KINDS; f++) CHECK(kinds[f] > 0, "no call of function %d recorded", f);
    for (int i = 0; i < n && i < 2000; i++) {
        for (int j = i + 1; j < n && j < 2000; j++) {
            if (rec[i].fn == rec[j].fn && memcmp(&rec[i].x, &rec[j].x, 4) == 0 && memcmp(&rec[i].y, &rec[j].y, 4) == 0) {
                CHECK(0, "call %d recorded twice", i);
                i = j = n;
            }
        }
    }

    // Overridden with the host's own results, the rerun is the same step, and no call misses.
    ArefMathCall* calls = malloc(sizeof(ArefMathCall) * (size_t)n);
    float* results = malloc(sizeof(float) * (size_t)n);
    memcpy(calls, rec, sizeof(ArefMathCall) * (size_t)n);
    for (int i = 0; i < n; i++) {
        float x = calls[i].x, y = calls[i].y;
        switch (calls[i].fn) {
            case AREF_MATH_SIN: results[i] = sinf(x); break;
            case AREF_MATH_COS: results[i] = cosf(x); break;
            case AREF_MATH_HYPOT: results[i] = hypotf(x, y); break;
            case AREF_MATH_ASIN: results[i] = asinf(x); break;
            case AREF_MATH_SQRT: results[i] = sqrtf(x); break;
            case AREF_MATH_FMOD: results[i] = fmodf(x, y); break;
            default: results[i] = remainderf(x, y); break;
        }
    }
    CHECK(aref_math_override(n, calls, results) == 0, "override rejected");
    long misses = aref_math_misses();
    restore();
    aref_step(noop_actions);
    ArefState again;
    aref_get_state(0, &again);
    CHECK(aref_math_misses() == misses, "%ld calls missed the full override", aref_math_misses() - misses);
    CHECK(outputs_equal() && memcmp(&again, &first_state, sizeof(again)) == 0, "the overridden rerun differs");

    // One ulp more on every sine changes the step. It also moves the ships differently, so later calls in the same
    // step (the apparent wind's hypotf, for one) see arguments that were never recorded and miss: this is why a
    // parity test reruns a step until no call misses.
    for (int i = 0; i < n; i++) {
        if (calls[i].fn == AREF_MATH_SIN) results[i] = nextafterf(results[i], INFINITY);
    }
    aref_math_override(n, calls, results);
    restore();
    aref_step(noop_actions);
    CHECK(!outputs_equal(), "a changed sine changed nothing");
    CHECK(aref_math_misses() > misses, "moved ships should have produced new arguments");

    // Without overrides the step is the original again.
    CHECK(aref_math_override(0, NULL, NULL) == 0, "clearing rejected");
    restore();
    aref_step(noop_actions);
    CHECK(outputs_equal(), "clearing the overrides did not restore the host results");
    ArefMathCall bad = {AREF_MATH_KINDS, 0.0f, 0.0f};
    float one = 1.0f;
    fprintf(stderr, "expected rejection: ");
    CHECK(aref_math_override(1, &bad, &one) == -1, "an unknown function must be rejected");
    free(calls);
    free(results);
}

int main(void) {
    if (aref_create(AGENTS, DEFAULT_INI, ADMIRAL_INI) != 0) {
        printf("FAIL: reference creation (run from bench/cross-platform)\n");
        return 1;
    }
    fill_noop(noop_actions, AGENTS);
    test_config_comes_from_admiral_ini();
    test_device_config_is_the_constant_memory_copy();
    test_vec_create();
    aref_reset();
    test_first_spawn();
    test_noop_episodes_time_out_as_draws();
    test_broadside_damage_cooldown_and_kill();
    test_full_kill_masters_level_one();
    test_set_log_round_trips();
    test_math_hook_records_and_overrides_calls();
    float bad[AGENTS * AREF_NUM_ATNS];
    memcpy(bad, noop_actions, sizeof(bad));
    bad[4] = 5.0f;  // sail index 5 does not exist
    fprintf(stderr, "expected rejection: ");  // prefixes the message aref_step prints
    CHECK(aref_step(bad) == -1, "an out-of-range action must be rejected");
    aref_destroy();
    if (failures) {
        printf("test_admiral_ref: %d checks failed\n", failures);
        return 1;
    }
    printf("test_admiral_ref: all checks passed\n");
    return 0;
}
