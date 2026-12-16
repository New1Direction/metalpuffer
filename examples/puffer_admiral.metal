// PufferLib 5.0's CUDA Admiral (ocean/admiral/admiral.cu at commit 64e45702080a4fd60873ba0fbd0de6f08a16520b),
// ported to Metal. Copyright (c) 2022 PufferAI, MIT License; the license text is in
// bench/cross-platform/reference/pufferlib/LICENSE.
//
// A separate env, not a MetalPuffer env plugin. The plugin contract cannot express Admiral: a game is two agents,
// one per team, and each acts with 15 multidiscrete branches (rudder 5, sail 5, fire 3 for each of 5 ships), where
// a plugin has at most 8. Upstream trains Admiral on its CPU env with self-play anyway (see
// bench/cross-platform/compatibility.md). So there is no @mp_env header and no MetalPuffer preamble.
// bench/cross-platform/parity/admiral_parity.mm compiles this file with the options GpuMetalPlugin::load gives env
// plugins (safe math, precise math functions) and drives it the way pufferl.cu drives admiral.cu:
//   adm_vec_create                        once: puf_vec_create's per-game set-up (a host loop upstream)
//   adm_observe with reset_all = 1        once: puf_reset
//   adm_step, adm_curriculum, adm_observe every step: puf_step, in that order. adm_curriculum runs one thread.
// adm_math_eval exists for the parity harness only (its matched mode); the env never calls it.
//
// Buffers, laid out as the trainer lays out admiral.cu's:
//   actions       float [game][team][15], ship by ship: rudder 0-4, sail 0-4, fire 0-2, as float
//   observations  float [game][team][188]
//   rewards, terminals  float [game][team]
//   config        admiral.cu's GpuAdmiralConfig (d_admiral, filled by puf_vec_create from the [env] section and
//                 admiral.h's curriculum table), then fp_barrier, which must be 0 (see ADM_R)
//   curriculum    admiral.cu's GpuCurriculum (d_curriculum), shared by every game
// Indices in the actions are not checked, as upstream does not check them.
//
// The kernels follow admiral.cu kernel by kernel and operation by operation, in its arithmetic order. These are
// the places where Metal, CUDA and the CPU reference (admiral.cu compiled for the host) can compute differently:
//   sinf, cosf   precise::sin, precise::cos. Neither Metal's nor CUDA's are correctly rounded everywhere; the
//                host libm almost always is. compatibility.md measures Metal's on Breakout's angles.
//   asinf, sqrtf asin and sqrt, which are the precise versions under the harness's compile options. CUDA's sqrtf
//                is correctly rounded (nvcc's default -prec-sqrt=true).
//   hypotf       Metal has none. adm_hypotf is sqrt(x*x + y*y), rounded at each operation. libm and CUDA have
//                their own. Only observations use it (the inverse arena diagonal, the apparent wind speed and,
//                through it, the sail incidence), so it never changes a trajectory.
//   fmodf,       Metal has no remainder, and its fmod is not specified as exact. adm_fmodf and adm_remainderf
//   remainderf   compute both exactly, as C requires of fmodf and remainderf, using only exact operations. They
//                place ships at spawn.
//   atan2f       not used by the kernels (upstream's renderer uses it).
//   division     correctly rounded in CUDA (nvcc's default -prec-div=true). Breakout's matched parity runs found
//                no division difference on Apple GPUs in safe math mode; the harness's matched mode does not
//                substitute divisions, so it would show one.
//   contraction  nvcc fuses multiply-adds by default (--fmad=true), and the Metal compiler fuses them even in safe
//                math mode (compatibility.md). Which product of a*b + c*d gets fused is the compiler's choice. Here
//                every product computed at run time that is then added or subtracted goes through ADM_R, which
//                rounds it on its own, so no compiler can fuse it: the kernels compute every operation as
//                written, as the strict (-ffp-contract=off) reference does.
//   subnormals   Apple GPUs flush subnormal floats to zero; CUDA keeps them (PufferLib does not build with
//                -ftz=true). Admiral's values are rarely that small.
//   __syncwarp   threadgroup_barrier in adm_observe: a game's lane 0 resets it before the game's 8 lanes observe.
//                The harness dispatches threadgroups of 256 threads, so a game's 8 lanes share one.
// Conversions between float and integers round the same way in all three.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#endif

// admiral.h's constants (admiral.h:11-66), and raylib's PI, which gpu_spawn uses (admiral.cu:174).
#define ADM_N_TEAMS 2
#define ADM_SHIPS_PER_TEAM 5
#define ADM_NUM_SHIPS 10
#define ADM_NUM_ACTIONS 3
#define ADM_NUM_ATNS 15
#define ADM_THREADS_PER_ENV 8
#define ADM_MAX_LEVEL 20
#define ADM_ENVS_PER_LEVEL 32
#define ADM_FAVORABLE_WIND_LEVELS 14
#define ADM_FLAWLESS_LEVELS 7
#define ADM_FULL_KILL_LEVELS 7
#define ADM_MASTERY_ENVS_BIN 100
#define ADM_MASTERY_WINS 90
#define ADM_DT 0.5f
#define ADM_COOLDOWN_PER_TICK 0.5f
#define ADM_CANNON_MAX_DAMAGE 0.1f
#define ADM_CANNON_RANGE 400.0f
#define ADM_K_SAIL 4.0f
#define ADM_GLOBAL_OBS_FEATURES 3
#define ADM_MASS 3000000.0f
#define ADM_MAX_HEALTH 1.0f
#define ADM_MAX_RUDDER 0.523598776f
#define ADM_RUDDER_RATE 0.523598776f
#define ADM_SAIL_RATE 0.785398163f
#define ADM_MAX_TURN_RATE 0.049649123f
#define ADM_MAX_SAIL_ANGLE 0.785398163f
#define ADM_MS 5.66f
#define ADM_STATIONARY_SPEED_THRESHOLD (0.01f * ADM_MS)
#define ADM_H_PI 1.570796327f
#define ADM_Q_PI 0.785398163f
#define ADM_HULL_DRAG_COEFF 7056.0f
#define ADM_DAMAGE_DRAG_SCALE 12.0f
#define ADM_RUDDER_DRAG_RATE 0.02f
#define ADM_SAIL_AREA 6000.0f
#define ADM_SHIP_LENGTH 57
#define ADM_SHIP_OBS_FEATURES 11
#define ADM_SHIP_SPACING 200.0f
#define ADM_SHIP_SPACING_SPAN 50.0f
#define ADM_RELATIVE_POSITION_FEATURES 2
#define ADM_SAIL_OBS_FEATURES 5
#define ADM_RENDER_SHOT_TICKS 6
#define ADM_TWO_PI 6.283185307f
#define ADM_D2R 0.017453292519943295f
#define ADM_PI 3.14159265358979323846f
#define ADM_BASE_OBS_SIZE (ADM_GLOBAL_OBS_FEATURES + ADM_NUM_SHIPS * ADM_SHIP_OBS_FEATURES)
#define ADM_SAIL_OBS_START (ADM_BASE_OBS_SIZE + ADM_SHIPS_PER_TEAM * ADM_SHIPS_PER_TEAM * ADM_RELATIVE_POSITION_FEATURES)
#define ADM_OBS_SIZE (ADM_SAIL_OBS_START + ADM_SHIPS_PER_TEAM * ADM_SAIL_OBS_FEATURES)

// admiral.h's Ship, field for field.
struct AdmShip {
    float x;
    float y;
    float cooldown_left;
    float cooldown_right;
    float heading;
    float health;
    float health_old;
    float rudder;
    float sail_angle;
    float speed;
    float vx;
    float vy;
    float render_shot_heading;
    int render_shot_ticks;
    int team_idx;
};

// admiral.h's Log.
struct AdmLog {
    float kills;
    float adv_kills;
    float episode_return;
    float episode_length;
    float score;
    float policy_0_score;
    float policy_1_score;
    float draw_rate;
    float curr_level;
    float curr_win_rate;
    float curr_mastered_level;
    float n;
};

// admiral.cu's Env without the fields its kernels never touch (agents, num_agents, tag, boundary_reached). Env
// keeps a whole Log per team in logs[team], of which the kernels write only episode_return, episode_length and
// score; they are kept here as three arrays (every other field of logs[team] stays 0). The cumulative log comes
// last, so the layout up to it is the parity reference's ArefState (reference/admiral_ref.h).
struct AdmEnv {
    AdmShip ships[ADM_NUM_SHIPS];
    float episode_return[ADM_N_TEAMS];  // Env.logs[team].episode_return
    float episode_length[ADM_N_TEAMS];  // Env.logs[team].episode_length
    float score[ADM_N_TEAMS];           // Env.logs[team].score
    uint rng;
    int env_id;
    int tick;
    int max_ticks;
    int curr_level;
    int curr_adv_team;
    int next_adv_team;
    int curr_fire_side;
    int curr_side_episodes;
    int curr_wind_sign;
    int team_kills[ADM_N_TEAMS];
    float spawn_bearing;
    float spawn_rotation;
    float spawn_spacing;
    float damage_mult;
    float wind_vx;
    float wind_vy;
    uchar episode_ended;
    uchar mastery_win;
    uchar pad0;
    uchar pad1;
    AdmLog log;  // Env.log
};

// admiral.cu's GpuCurriculumConfig, GpuAdmiralConfig and GpuCurriculum.
struct AdmLevelConfig {
    float separation;
    float bearing;
    float bearing_jitter;
    float enemy_heading;
    float enemy_heading_jitter;
    float adv_speed;
    float adv_speed_jitter;
    float enemy_speed;
    float enemy_speed_jitter;
    float wind_heading;
    float wind_heading_jitter;
    float wind_speed;
    float damage;
    float enemy_health;
    int ticks;
};

struct AdmConfig {
    int width;
    int height;
    int curriculum_level;
    int num_levels;
    float reward_damage;
    float reward_kill;
    float penalty_hit_ally;
    float penalty_used_volley;
    float penalty_stationary;
    AdmLevelConfig curriculum[ADM_MAX_LEVEL];
    uint fp_barrier;  // must be 0; not part of GpuAdmiralConfig (see ADM_R)
};

struct AdmCurriculum {
    uchar wins[ADM_MASTERY_ENVS_BIN];
    uchar level_wins[ADM_MAX_LEVEL * ADM_ENVS_PER_LEVEL];
    int num_wins;
    int mastered_level;
    int total_games;
};

// One call of a math function, for adm_math_eval: the parity reference's ArefMathCall.
struct AdmMathCall {
    int fn;
    float x;
    float y;
};
#define ADM_MATH_SIN 0
#define ADM_MATH_COS 1
#define ADM_MATH_HYPOT 2
#define ADM_MATH_ASIN 3
#define ADM_MATH_SQRT 4
#define ADM_MATH_FMOD 5
#define ADM_MATH_REMAINDER 6

static_assert(sizeof(AdmShip) == 60, "AdmShip must match admiral.h's Ship");
static_assert(sizeof(AdmLog) == 48, "AdmLog must match admiral.h's Log");
static_assert(sizeof(AdmEnv) == 748, "AdmEnv must be the reference's ArefState (700 bytes) and a Log");
static_assert(sizeof(AdmLevelConfig) == 60, "AdmLevelConfig must match GpuCurriculumConfig");
static_assert(sizeof(AdmConfig) == 1240, "AdmConfig must be GpuAdmiralConfig (1236 bytes) and fp_barrier");
static_assert(sizeof(AdmCurriculum) == 752, "AdmCurriculum must match GpuCurriculum");
static_assert(sizeof(AdmMathCall) == 12, "AdmMathCall must match ArefMathCall");

// admiral.cu:93-99.
constant float ADM_RUDDER_VALUES[5] = {-1.0f, -0.25f, 0.0f, 0.25f, 1.0f};
constant float ADM_SAIL_ANGLE_VALUES[5] = {-1.0f, -0.25f, 0.0f, 0.25f, 1.0f};
constant float ADM_FIRE_VALUES[3] = {-1.0f, 0.0f, 1.0f};

// x, rounded to float on its own: a round trip through the integer OR with fp_barrier, which is 0 but unknown to
// the compiler, so the product x cannot be fused into the add or subtract that uses it. ADM_R wraps every product
// computed at run time that admiral.cu then adds or subtracts (products of constants are folded before any
// contraction). Where admiral.cu stores such a product in a variable, the variable's definition is wrapped.
static inline float adm_round(float x, uint barrier) {
    return as_type<float>(as_type<uint>(x) | barrier);
}
#define ADM_R(x) adm_round((x), cfg.fp_barrier)

static inline float adm_sinf(float x) {
    return precise::sin(x);
}

static inline float adm_cosf(float x) {
    return precise::cos(x);
}

static inline float adm_asinf(float x) {
    return asin(x);
}

static inline float adm_sqrtf(float x) {
    return sqrt(x);
}

// hypotf for arguments far from overflow and underflow, which is all Admiral passes it.
static inline float adm_hypotf(float x, float y, constant AdmConfig& cfg) {
    return sqrt(ADM_R(x * x) + ADM_R(y * y));
}

// |x| reduced modulo |y| exactly, for finite x and finite nonzero y: returns r = |x| - q|y| with 0 <= r < |y|, and
// whether the integer q is odd. Binary long division: d runs over |y| * 2^k from the largest not above |x| down
// to |y|, and each subtraction is exact because d <= r < 2d at that point (Sterbenz's lemma). Doubling and
// halving d are exact.
static inline float adm_mod_parts(float ax, float ay, thread bool* q_odd) {
    float r = ax;
    *q_odd = false;
    if (r < ay) return r;
    float d = ay;
    while (d + d <= r) d += d;
    for (;;) {
        bool take = r >= d;
        if (take) r -= d;
        if (d == ay) {
            *q_odd = take;
            return r;
        }
        d *= 0.5f;
    }
}

static inline bool adm_is_nan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}

static inline bool adm_is_inf(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) == 0x7f800000u;
}

#define ADM_NAN as_type<float>(0x7fc00000u)

// C's fmodf: x - q*y with q = x/y rounded toward zero, computed exactly; the sign of x.
static inline float adm_fmodf(float x, float y) {
    if (adm_is_nan(x) || adm_is_nan(y) || adm_is_inf(x) || y == 0.0f) return ADM_NAN;
    if (adm_is_inf(y)) return x;
    bool q_odd;
    float r = adm_mod_parts(fabs(x), fabs(y), &q_odd);
    return as_type<float>(as_type<uint>(r) | (as_type<uint>(x) & 0x80000000u));
}

// C's remainderf: x - q*y with q = x/y rounded to the nearest integer, ties to even, computed exactly. A zero
// result has the sign of x.
static inline float adm_remainderf(float x, float y) {
    if (adm_is_nan(x) || adm_is_nan(y) || adm_is_inf(x) || y == 0.0f) return ADM_NAN;
    if (adm_is_inf(y)) return x;
    float ay = fabs(y);
    bool q_odd;
    float r = adm_mod_parts(fabs(x), ay, &q_odd);
    float twice = r + r;  // exact, or +inf when r is above half of float's range, which also means r > ay / 2
    if (twice > ay || (twice == ay && q_odd)) r = r - ay;  // exact: ay / 2 <= r < ay
    return as_type<float>(as_type<uint>(r) ^ (as_type<uint>(x) & 0x80000000u));
}

// admiral.cu:101, gpu_curriculum_level_for_env.
static inline int adm_curriculum_level_for_env(int env_id, int current_level, int num_levels) {
    if (env_id < ADM_MASTERY_ENVS_BIN) return current_level;
    int level = (env_id - ADM_MASTERY_ENVS_BIN) / ADM_ENVS_PER_LEVEL + 1;
    if (level >= current_level) level += 1;
    return level <= num_levels ? level : current_level;
}

// admiral.h:149, curriculum_level_for_env, which puf_vec_create uses on the host. Its first line is not in the
// device version above: at the last level the host gives every game that level, the device does not.
static inline int adm_host_curriculum_level_for_env(int env_id, int current_level, int num_levels) {
    if (current_level == num_levels) return current_level;
    if (env_id < ADM_MASTERY_ENVS_BIN) return current_level;
    int level = (env_id - ADM_MASTERY_ENVS_BIN) / ADM_ENVS_PER_LEVEL + 1;
    if (level >= current_level) level++;
    return level <= num_levels ? level : current_level;
}

// admiral.cu:109, gpu_curriculum_perf_slot.
static inline int adm_curriculum_perf_slot(int env_id, int level, int num_levels) {
    if (env_id < ADM_ENVS_PER_LEVEL) {
        return (level - 1) * ADM_ENVS_PER_LEVEL + env_id;
    }
    if (env_id < ADM_MASTERY_ENVS_BIN) return -1;
    int level_env_offset = env_id - ADM_MASTERY_ENVS_BIN;
    if (level_env_offset >= (num_levels - 1) * ADM_ENVS_PER_LEVEL) return -1;
    return (level - 1) * ADM_ENVS_PER_LEVEL + level_env_offset % ADM_ENVS_PER_LEVEL;
}

// admiral.cu:120, gpu_rand_r: glibc's rand_r.
static inline uint adm_rand_r(device uint* seed) {
    uint next = *seed;
    uint result;

    next = next * 1103515245u + 12345u;
    result = (next / 65536u) % 2048u;
    next = next * 1103515245u + 12345u;
    result = (result << 10) ^ ((next / 65536u) % 1024u);
    next = next * 1103515245u + 12345u;
    result = (result << 10) ^ ((next / 65536u) % 1024u);

    *seed = next;
    return result;
}

// admiral.cu:135, gpu_sample.
static inline float adm_sample(device AdmEnv* env, float center, float span, constant AdmConfig& cfg) {
    if (span == 0.0f) return center;
    float sample = (float)adm_rand_r(&env->rng) / 2147483648.0f;
    return center + ADM_R(span * (ADM_R(2.0f * sample) - 1.0f));
}

// admiral.cu:142, gpu_rotate_spawn.
static void adm_rotate_spawn(device AdmEnv* env, float center_x, float center_y, float rotation,
                             constant AdmConfig& cfg) {
    float rotation_cos = adm_cosf(rotation);
    float rotation_sin = adm_sinf(rotation);
    float wind_x = env->wind_vx;
    float wind_y = env->wind_vy;
    env->wind_vx = ADM_R(wind_x * rotation_cos) - ADM_R(wind_y * rotation_sin);
    env->wind_vy = ADM_R(wind_x * rotation_sin) + ADM_R(wind_y * rotation_cos);

    for (int idx = 0; idx < ADM_NUM_SHIPS; idx++) {
        device AdmShip* ship = &env->ships[idx];
        float x = ship->x - center_x;
        float y = ship->y - center_y;
        float vx = ship->vx;
        float vy = ship->vy;
        ship->x = center_x + ADM_R(x * rotation_cos) - ADM_R(y * rotation_sin);
        ship->y = center_y + ADM_R(x * rotation_sin) + ADM_R(y * rotation_cos);
        ship->vx = ADM_R(vx * rotation_cos) - ADM_R(vy * rotation_sin);
        ship->vy = ADM_R(vx * rotation_sin) + ADM_R(vy * rotation_cos);
        ship->heading = adm_remainderf(ship->heading + rotation, ADM_TWO_PI);
        if (ship->heading < 0.0f) ship->heading += ADM_TWO_PI;
    }
}

// admiral.cu:166, gpu_spawn. Ship ship = {} becomes a write of every field.
static void adm_spawn(device AdmEnv* env, constant AdmConfig& cfg) {
    constant AdmLevelConfig* config = &cfg.curriculum[env->curr_level - 1];
    env->damage_mult = config->damage;
    env->max_ticks = config->ticks;
    float center_x = ADM_R(0.5f * cfg.width);
    float center_y = ADM_R(0.5f * cfg.height);
    env->curr_adv_team = env->next_adv_team;
    int target_team = 1 - env->curr_adv_team;
    float shooter_heading = env->curr_adv_team == 0 ? 0.0f : ADM_PI;
    int rotation_level = env->curr_level <= 3
        ? 2 : (env->curr_level < 6 ? env->curr_level - 1 : 5);

    if (env->curr_side_episodes % ADM_N_TEAMS == 0) {
        env->spawn_bearing = ADM_D2R * adm_sample(env, config->bearing, config->bearing_jitter, cfg);
        env->spawn_spacing = adm_sample(env, ADM_SHIP_SPACING, ADM_SHIP_SPACING_SPAN, cfg);
        int rotation_idx = (env->env_id / (4 * ADM_N_TEAMS) + env->curr_side_episodes / ADM_N_TEAMS) % 4;
        float rotation_span = rotation_level < 3 ? 0.0f
            : ADM_Q_PI * (rotation_level - 2) / 3.0f;
        env->spawn_rotation = ADM_R(rotation_idx * ADM_H_PI)
            + adm_sample(env, 0.0f, rotation_span, cfg);
    }

    float enemy_heading = ADM_D2R * adm_sample(
        env, config->enemy_heading, config->enemy_heading_jitter, cfg);
    float wind_heading = ADM_D2R * adm_sample(
        env, config->wind_heading, config->wind_heading_jitter, cfg);
    float enemy_direction = shooter_heading + ADM_R(env->curr_fire_side * env->spawn_bearing);
    float separation_x = ADM_R(config->separation * adm_cosf(enemy_direction));
    float separation_y = ADM_R(config->separation * adm_sinf(enemy_direction));
    int wind_side = env->curr_level <= ADM_FAVORABLE_WIND_LEVELS ? env->curr_fire_side : env->curr_wind_sign;
    float wind_direction = shooter_heading + ADM_R(wind_side * wind_heading);
    env->wind_vx = config->wind_speed * adm_cosf(wind_direction);
    env->wind_vy = config->wind_speed * adm_sinf(wind_direction);
    float adv_speed = adm_sample(env, config->adv_speed, config->adv_speed_jitter, cfg);
    float enemy_speed = adm_sample(env, config->enemy_speed, config->enemy_speed_jitter, cfg);
    if (adv_speed < 0.0f) adv_speed = 0.0f;
    if (enemy_speed < 0.0f) enemy_speed = 0.0f;

    for (int idx = 0; idx < ADM_NUM_SHIPS; idx++) {
        device AdmShip* ship = &env->ships[idx];
        ship->x = 0.0f;
        ship->y = 0.0f;
        ship->cooldown_left = 1.0f;
        ship->cooldown_right = 1.0f;
        ship->heading = 0.0f;
        ship->health = 0.0f;
        ship->health_old = 0.0f;
        ship->rudder = 0.0f;
        ship->sail_angle = 0.0f;
        ship->speed = 0.0f;
        ship->vx = 0.0f;
        ship->vy = 0.0f;
        ship->render_shot_heading = 0.0f;
        ship->render_shot_ticks = 0;
        ship->team_idx = idx / ADM_SHIPS_PER_TEAM;
    }

    for (int ship_num = 0; ship_num < ADM_SHIPS_PER_TEAM; ship_num++) {
        float lane_offset =
            (ship_num - 0.5f * (ADM_SHIPS_PER_TEAM - 1)) * env->spawn_spacing;
        device AdmShip* shooter = &env->ships[
            env->curr_adv_team * ADM_SHIPS_PER_TEAM + ship_num];
        device AdmShip* target = &env->ships[target_team * ADM_SHIPS_PER_TEAM + ship_num];

        shooter->x = center_x - ADM_R(0.5f * separation_x)
            + ADM_R(lane_offset * adm_cosf(shooter_heading));
        shooter->y = center_y - ADM_R(0.5f * separation_y)
            + ADM_R(lane_offset * adm_sinf(shooter_heading));
        shooter->heading = shooter_heading;
        target->x = shooter->x + separation_x;
        target->y = shooter->y + separation_y;
        target->heading = adm_fmodf(
            shooter_heading + ADM_R(env->curr_fire_side * enemy_heading), ADM_TWO_PI);
        if (target->heading < 0.0f) target->heading += ADM_TWO_PI;

        for (int team = 0; team < ADM_N_TEAMS; team++) {
            device AdmShip* ship = &env->ships[team * ADM_SHIPS_PER_TEAM + ship_num];
            float health = team == env->curr_adv_team
                ? ADM_MAX_HEALTH : config->enemy_health;
            ship->health = health;
            ship->health_old = health;
            ship->speed = ADM_MS * (team == env->curr_adv_team ? adv_speed : enemy_speed);
            ship->vx = ship->speed * adm_cosf(ship->heading);
            ship->vy = ship->speed * adm_sinf(ship->heading);
        }
    }

    adm_rotate_spawn(env, center_x, center_y, env->spawn_rotation, cfg);

    env->next_adv_team = target_team;
    env->curr_side_episodes += 1;
    if (env->curr_side_episodes % ADM_N_TEAMS == 0) {
        env->curr_wind_sign = -env->curr_wind_sign;
    }
    if (env->curr_side_episodes == 2 * ADM_N_TEAMS) {
        env->curr_side_episodes = 0;
        env->curr_fire_side = -env->curr_fire_side;
    }
}

// admiral.cu:255, gpu_reset. env->logs[team] = {} zeroes the three fields kept of each team's Log.
static void adm_reset(device AdmEnv* env, constant AdmConfig& cfg) {
    env->tick = 0;
    env->episode_ended = 0;
    env->mastery_win = 0;
    for (int team = 0; team < ADM_N_TEAMS; team++) {
        env->episode_return[team] = 0.0f;
        env->episode_length[team] = 0.0f;
        env->score[team] = 0.0f;
        env->team_kills[team] = 0;
    }
    adm_spawn(env, cfg);
}

// admiral.cu:266, gpu_observe: the observations one lane of a game writes.
static void adm_observe_lane(device AdmEnv* env, device float* observations, int game, int lane,
                             constant AdmConfig& cfg) {
    float inverse_diagonal =
        1.0f / adm_hypotf((float)cfg.width, (float)cfg.height, cfg);

    for (int team = 0; team < ADM_N_TEAMS; team++) {
        device float* obs = observations + (game * ADM_N_TEAMS + team) * ADM_OBS_SIZE;
        int opponent = 1 - team;
        float flip = team == 0 ? 1.0f : -1.0f;

        if (lane == 0) obs[0] = (float)env->tick / (float)env->max_ticks;
        if (lane == 1) obs[1] = flip * env->wind_vx * 0.1f;
        if (lane == 2) obs[2] = flip * env->wind_vy * 0.1f;

        for (int slot = lane; slot < ADM_NUM_SHIPS; slot += ADM_THREADS_PER_ENV) {
            int side = slot / ADM_SHIPS_PER_TEAM;
            int ship_num = slot % ADM_SHIPS_PER_TEAM;
            int owner = side == 0 ? team : opponent;
            device AdmShip* ship = &env->ships[owner * ADM_SHIPS_PER_TEAM + ship_num];
            int idx = ADM_GLOBAL_OBS_FEATURES + slot * ADM_SHIP_OBS_FEATURES;

            obs[idx++] = flip * (2.0f * ship->x / cfg.width - 1.0f);
            obs[idx++] = flip * (2.0f * ship->y / cfg.height - 1.0f);
            obs[idx++] = flip * ship->vx / ADM_MS;
            obs[idx++] = flip * ship->vy / ADM_MS;
            obs[idx++] = ship->health;
            obs[idx++] = ship->cooldown_left;
            obs[idx++] = ship->cooldown_right;
            obs[idx++] = ship->rudder / ADM_MAX_RUDDER;
            obs[idx++] = ship->sail_angle / ADM_MAX_SAIL_ANGLE;
            obs[idx++] = flip * adm_cosf(ship->heading);
            obs[idx] = flip * adm_sinf(ship->heading);
        }

        for (int pair = lane;
                pair < ADM_SHIPS_PER_TEAM * ADM_SHIPS_PER_TEAM;
                pair += ADM_THREADS_PER_ENV) {
            int idx = ADM_BASE_OBS_SIZE + pair * ADM_RELATIVE_POSITION_FEATURES;
            int own_num = pair / ADM_SHIPS_PER_TEAM;
            int enemy_num = pair % ADM_SHIPS_PER_TEAM;
            device AdmShip* own = &env->ships[team * ADM_SHIPS_PER_TEAM + own_num];
            device AdmShip* enemy = &env->ships[opponent * ADM_SHIPS_PER_TEAM + enemy_num];
            float heading_cos = adm_cosf(own->heading);
            float heading_sin = adm_sinf(own->heading);
            float dx = enemy->x - own->x;
            float dy = enemy->y - own->y;
            obs[idx] = (ADM_R(heading_cos * dx) + ADM_R(heading_sin * dy)) * inverse_diagonal;
            obs[idx + 1] =
                (ADM_R(-heading_sin * dx) + ADM_R(heading_cos * dy)) * inverse_diagonal;
        }

        for (int ship_num = lane;
                ship_num < ADM_SHIPS_PER_TEAM;
                ship_num += ADM_THREADS_PER_ENV) {
            int idx = ADM_SAIL_OBS_START + ship_num * ADM_SAIL_OBS_FEATURES;
            device AdmShip* ship = &env->ships[team * ADM_SHIPS_PER_TEAM + ship_num];
            float heading_cos = adm_cosf(ship->heading);
            float heading_sin = adm_sinf(ship->heading);
            float apparent_x = env->wind_vx - ship->vx;
            float apparent_y = env->wind_vy - ship->vy;
            float apparent_forward = ADM_R(heading_cos * apparent_x) + ADM_R(heading_sin * apparent_y);
            float apparent_lateral = ADM_R(-heading_sin * apparent_x) + ADM_R(heading_cos * apparent_y);
            float apparent_speed = adm_hypotf(apparent_forward, apparent_lateral, cfg);
            float sail_cos = adm_cosf(ship->sail_angle);
            float sail_sin = adm_sinf(ship->sail_angle);
            float incidence = 0.0f;
            if (apparent_speed > 0.0f) {
                incidence = (ADM_R(apparent_forward * sail_cos) + ADM_R(apparent_lateral * sail_sin))
                    / apparent_speed;
                incidence = fmin(1.0f, fmax(-1.0f, incidence));
            }

            obs[idx++] = apparent_forward * 0.1f;
            obs[idx++] = apparent_lateral * 0.1f;
            obs[idx++] = ship->speed / ADM_MS;
            obs[idx++] = incidence * sail_cos * ship->health;
            obs[idx] = adm_asinf(incidence) / ADM_H_PI;
        }
    }
}

// admiral.cu:347, gpu_add_reward.
static inline void adm_add_reward(device AdmEnv* env, device float* rewards, int team, float reward) {
    rewards[team] += reward;
    env->episode_return[team] += reward;
}

// admiral.cu:353, gpu_kill_outcome.
static inline int adm_kill_outcome(device AdmEnv* env) {
    if (env->team_kills[0] > env->team_kills[1]) return 1;
    if (env->team_kills[1] > env->team_kills[0]) return -1;
    return 0;
}

// admiral.cu:359, gpu_turn.
static inline void adm_turn(device float* heading, float radians, float d_angle) {
    if (radians > d_angle) {
        radians = d_angle;
    } else if (radians < -d_angle) {
        radians = -d_angle;
    }

    *heading += radians;
    if (*heading >= ADM_TWO_PI) {
        *heading -= ADM_TWO_PI;
    } else if (*heading < 0.0f) {
        *heading += ADM_TWO_PI;
    }
}

// admiral.cu:375, gpu_move.
static void adm_move(device AdmEnv* env, device float* rewards, device AdmShip* ship, constant AdmConfig& cfg) {
    float dx = adm_cosf(ship->heading);
    float dy = adm_sinf(ship->heading);
    float rel_vx = env->wind_vx - ship->vx;
    float rel_vy = env->wind_vy - ship->vy;
    float rel_speed = adm_sqrtf(ADM_R(rel_vx * rel_vx) + ADM_R(rel_vy * rel_vy));
    float sail_world_angle = ship->sail_angle + ship->heading;
    float sail_world_nx = adm_cosf(sail_world_angle);
    float sail_world_ny = adm_sinf(sail_world_angle);
    float normal_speed = ADM_R(rel_vx * sail_world_nx) + ADM_R(rel_vy * sail_world_ny);
    float forward_projection = ADM_R(sail_world_nx * dx) + ADM_R(sail_world_ny * dy);
    float forward_force = ADM_R(0.5f * ADM_K_SAIL * ADM_SAIL_AREA * rel_speed
        * normal_speed * forward_projection * ship->health);

    float rudder_fraction = ship->rudder / ADM_MAX_RUDDER;
    float speed = ship->speed;
    float damage = 1.0f - ship->health;
    float drag = ADM_R(ADM_HULL_DRAG_COEFF
        * (1.0f + ADM_R(ADM_DAMAGE_DRAG_SCALE * damage * damage)) * speed * speed)
        + ADM_MASS * ADM_RUDDER_DRAG_RATE * rudder_fraction * rudder_fraction
            * speed * speed / ADM_MS;
    float acceleration = (forward_force - drag) / ADM_MASS;
    ship->speed += ADM_R(acceleration * ADM_DT);
    ship->speed = fmax(0.0f, fmin(ship->speed, ADM_MS));
    if (ship->health > 0.0f && ship->speed < ADM_STATIONARY_SPEED_THRESHOLD) {
        adm_add_reward(env, rewards, ship->team_idx, cfg.penalty_stationary);
    }
    ship->vx = ship->speed * dx;
    ship->vy = ship->speed * dy;
    ship->x += ADM_R(ship->speed * dx * ADM_DT);
    ship->y += ADM_R(ship->speed * dy * ADM_DT);
}

// admiral.cu:408, gpu_ray_hits_ship.
static bool adm_ray_hits_ship(float ray_x, float ray_y, float ray_dx, float ray_dy, device AdmShip* ship,
                              thread float* hit_distance, constant AdmConfig& cfg) {
    float half_length = ADM_SHIP_LENGTH * 0.5f;
    float centerline_dx = ADM_R(adm_cosf(ship->heading) * half_length);
    float centerline_dy = ADM_R(adm_sinf(ship->heading) * half_length);
    float ax = ship->x - centerline_dx;
    float ay = ship->y - centerline_dy;
    float bx = ship->x + centerline_dx;
    float by = ship->y + centerline_dy;
    float segment_dx = bx - ax;
    float segment_dy = by - ay;
    float denominator = ADM_R(ray_dx * segment_dy) - ADM_R(ray_dy * segment_dx);
    if (denominator == 0.0f) return false;

    float offset_x = ax - ray_x;
    float offset_y = ay - ray_y;
    float inverse_denominator = 1.0f / denominator;
    float ray_distance =
        (ADM_R(offset_x * segment_dy) - ADM_R(offset_y * segment_dx)) * inverse_denominator;
    float segment_fraction =
        (ADM_R(offset_x * ray_dy) - ADM_R(offset_y * ray_dx)) * inverse_denominator;
    if (ray_distance < 0.0f || ray_distance > ADM_CANNON_RANGE) return false;
    if (segment_fraction < 0.0f || segment_fraction > 1.0f) return false;

    *hit_distance = ray_distance;
    return true;
}

// admiral.cu:437, gpu_fire.
static void adm_fire(device AdmEnv* env, device float* rewards, device AdmShip* ship, int ship_idx, int fire_side,
                     constant AdmConfig& cfg) {
    adm_add_reward(env, rewards, ship->team_idx, cfg.penalty_used_volley);
    if (fire_side < 0) {
        if (ship->cooldown_left < 0.9999f) return;
        ship->cooldown_left = 0.0f;
    } else {
        if (ship->cooldown_right < 0.9999f) return;
        ship->cooldown_right = 0.0f;
    }

    float shot_heading = ship->heading + ADM_R(ADM_H_PI * fire_side);
    float ray_dx = adm_cosf(shot_heading);
    float ray_dy = adm_sinf(shot_heading);
    ship->render_shot_heading = shot_heading;
    ship->render_shot_ticks = ADM_RENDER_SHOT_TICKS;
    int hit_idx = -1;
    float hit_distance = ADM_CANNON_RANGE;

    for (int target_idx = 0; target_idx < ADM_NUM_SHIPS; target_idx++) {
        if (target_idx == ship_idx) continue;
        device AdmShip* target = &env->ships[target_idx];
        if (target->health <= 0.0f) continue;

        float target_distance;
        if (!adm_ray_hits_ship(
                ship->x, ship->y, ray_dx, ray_dy,
                target, &target_distance, cfg)) continue;
        if (target_distance >= hit_distance) continue;
        hit_idx = target_idx;
        hit_distance = target_distance;
    }

    if (hit_idx < 0) return;
    device AdmShip* hit_ship = &env->ships[hit_idx];
    float range_factor = 1.0f - hit_distance / ADM_CANNON_RANGE;
    float damage_mult = ship->team_idx == env->curr_adv_team ? env->damage_mult : 1.0f;
    float damage = fmin(
        ADM_CANNON_MAX_DAMAGE * damage_mult * range_factor, hit_ship->health);
    bool hit_enemy = hit_ship->team_idx != ship->team_idx;
    if (hit_enemy) {
        env->score[ship->team_idx] += damage;
        adm_add_reward(
            env, rewards, ship->team_idx, ADM_R(cfg.reward_damage * damage));
    } else {
        adm_add_reward(
            env, rewards, ship->team_idx, ADM_R(cfg.penalty_hit_ally * damage));
    }

    if (hit_enemy && damage >= hit_ship->health) {
        adm_add_reward(env, rewards, ship->team_idx, cfg.reward_kill);
        env->team_kills[ship->team_idx] += 1;
    }
    hit_ship->health -= damage;
}

// admiral.cu:493, gpu_add_log.
static void adm_add_log(device AdmEnv* env) {
    for (int team = 0; team < ADM_N_TEAMS; team++) {
        env->log.kills += env->team_kills[team];
        env->log.episode_return += env->episode_return[team];
        env->log.episode_length += env->episode_length[team];
        env->log.score += env->score[team];
        env->log.n += 1.0f;
    }
}

// admiral.cu:503, gpu_end_episode.
static void adm_end_episode(device AdmEnv* env, device float* rewards, device float* terminals, int outcome,
                            constant AdmConfig& cfg) {
    if (outcome == 0) {
        adm_add_reward(env, rewards, 0, -1.0f);
        adm_add_reward(env, rewards, 1, -1.0f);
    } else {
        float reward = env->curr_level == ADM_MAX_LEVEL
            ? (float)outcome : (env->team_kills[0] - env->team_kills[1]) / (float)ADM_SHIPS_PER_TEAM;
        adm_add_reward(env, rewards, 0, reward);
        adm_add_reward(env, rewards, 1, -reward);
    }

    float policy_0_score = outcome > 0 ? 1.0f : 0.0f;
    float policy_1_score = outcome < 0 ? 1.0f : 0.0f;
    env->log.policy_0_score += ADM_R(policy_0_score * ADM_N_TEAMS);
    env->log.policy_1_score += ADM_R(policy_1_score * ADM_N_TEAMS);
    if (outcome == 0) env->log.draw_rate += ADM_N_TEAMS;

    int adv_team = env->curr_adv_team;
    bool won = (adv_team == 0 && outcome > 0)
        || (adv_team == 1 && outcome < 0);
    bool mastery_win = won;
    if (env->curr_level <= ADM_FULL_KILL_LEVELS) {
        mastery_win = won && env->team_kills[adv_team] == ADM_SHIPS_PER_TEAM;
    }
    if (env->curr_level <= ADM_FLAWLESS_LEVELS) {
        mastery_win = mastery_win && env->team_kills[1 - adv_team] == 0;
    }

    env->log.adv_kills += env->team_kills[adv_team] * ADM_N_TEAMS;
    env->log.curr_level += env->curr_level * ADM_N_TEAMS;
    env->log.curr_win_rate += (int)won * ADM_N_TEAMS;
    env->mastery_win = mastery_win ? 1 : 0;
    env->episode_ended = 1;

    for (int team = 0; team < ADM_N_TEAMS; team++) {
        terminals[team] = 1.0f;
    }
    adm_add_log(env);
}

// admiral.cu:543, gpu_step.
static void adm_game_step(device AdmEnv* env, device const float* actions, device float* rewards,
                          device float* terminals, constant AdmConfig& cfg) {
    for (int team = 0; team < ADM_N_TEAMS; team++) {
        rewards[team] = 0.0f;
        terminals[team] = 0.0f;
    }

    env->tick += 1;
    if (env->tick > env->max_ticks) {
        adm_end_episode(env, rewards, terminals, adm_kill_outcome(env), cfg);
        return;
    }

    for (int team = 0; team < ADM_N_TEAMS; team++) {
        device const float* team_actions = actions + team * ADM_NUM_ATNS;
        env->episode_length[team] += 1.0f;
        for (int ship_num = 0; ship_num < ADM_SHIPS_PER_TEAM; ship_num++) {
            int ship_idx = team * ADM_SHIPS_PER_TEAM + ship_num;
            device AdmShip* ship = &env->ships[ship_idx];
            if (ship->health_old <= 0.0f) continue;
            device const float* ship_actions = team_actions + ship_num * ADM_NUM_ACTIONS;

            if (ship->render_shot_ticks > 0) ship->render_shot_ticks -= 1;
            if (ship->cooldown_left < 1.0f) {
                ship->cooldown_left =
                    fmin(1.0f, ship->cooldown_left + ADM_COOLDOWN_PER_TICK);
            }
            if (ship->cooldown_right < 1.0f) {
                ship->cooldown_right =
                    fmin(1.0f, ship->cooldown_right + ADM_COOLDOWN_PER_TICK);
            }

            float rudder_action = ADM_RUDDER_VALUES[(int)ship_actions[0]];
            ship->rudder += ADM_R(rudder_action * ADM_RUDDER_RATE * ADM_DT);
            ship->rudder = fmax(-ADM_MAX_RUDDER, fmin(ship->rudder, ADM_MAX_RUDDER));

            float sail_action = ADM_SAIL_ANGLE_VALUES[(int)ship_actions[1]];
            ship->sail_angle += ADM_R(sail_action * ADM_SAIL_RATE * ADM_DT);
            ship->sail_angle = fmax(
                -ADM_MAX_SAIL_ANGLE, fmin(ship->sail_angle, ADM_MAX_SAIL_ANGLE));

            float speed_fraction = ship->speed / ADM_MS;
            float rudder_fraction = ship->rudder / ADM_MAX_RUDDER;
            float body_turn =
                ADM_R(ADM_MAX_TURN_RATE * speed_fraction * rudder_fraction * ADM_DT);
            adm_turn(&ship->heading, body_turn, ADM_MAX_TURN_RATE * ADM_DT);

            float fire_action = ADM_FIRE_VALUES[(int)ship_actions[2]];
            if (fire_action != 0.0f) {
                adm_fire(env, rewards, ship, ship_idx, (int)fire_action, cfg);
            }

            adm_move(env, rewards, ship, cfg);
            float old_x = ship->x;
            float old_y = ship->y;
            ship->x = fmax(0.0f, fmin(ship->x, (float)cfg.width));
            ship->y = fmax(0.0f, fmin(ship->y, (float)cfg.height));
            bool hit_wall = ship->x != old_x || ship->y != old_y;
            if (!hit_wall) continue;

            ship->health = fmax(0.0f, ship->health - 0.25f);
            ship->speed = 0.0f;
            ship->vx = 0.0f;
            ship->vy = 0.0f;
        }
    }

    if (env->team_kills[0] == ADM_SHIPS_PER_TEAM
            || env->team_kills[1] == ADM_SHIPS_PER_TEAM) {
        adm_end_episode(env, rewards, terminals, adm_kill_outcome(env), cfg);
        return;
    }

    for (int i = 0; i < ADM_NUM_SHIPS; i++) {
        env->ships[i].health_old = env->ships[i].health;
    }
}

// puf_vec_create's per-game loop (admiral.cu:767): each game's Env from calloc, then its id, seed, level and spawn
// variant; and the curriculum it copies to d_curriculum, zero but for the mastered level. Grid: one thread per game.
kernel void adm_vec_create(device AdmEnv* envs [[buffer(0)]],
                           device AdmCurriculum* curriculum [[buffer(1)]],
                           constant AdmConfig& cfg [[buffer(2)]],
                           constant uint& num_games [[buffer(3)]],
                           uint game [[thread_position_in_grid]]) {
    if (game == 0) {
        for (int i = 0; i < ADM_MASTERY_ENVS_BIN; i++) curriculum->wins[i] = 0;
        for (int i = 0; i < ADM_MAX_LEVEL * ADM_ENVS_PER_LEVEL; i++) curriculum->level_wins[i] = 0;
        curriculum->num_wins = 0;
        curriculum->mastered_level = cfg.curriculum_level - 1;
        curriculum->total_games = 0;
    }
    if (game >= num_games) return;
    device AdmEnv* env = &envs[game];
    device uchar* bytes = (device uchar*)env;
    for (uint i = 0; i < sizeof(AdmEnv); i++) bytes[i] = 0;
    env->env_id = (int)game;
    env->rng = game;
    env->curr_level = adm_host_curriculum_level_for_env(
        (int)game, cfg.curriculum_level, cfg.num_levels);
    int spawn_variant = (int)(env->rng % (4 * ADM_N_TEAMS));
    int pair_variant = spawn_variant / ADM_N_TEAMS;
    env->next_adv_team = spawn_variant % ADM_N_TEAMS;
    env->curr_fire_side = pair_variant < 2 ? -1 : 1;
    env->curr_wind_sign = pair_variant % 2 == 0 ? 1 : -1;
}

// admiral.cu:621, gpu_admiral_step_kernel: one thread per game.
kernel void adm_step(device AdmEnv* envs [[buffer(0)]],
                     device const float* actions [[buffer(1)]],
                     device float* rewards [[buffer(2)]],
                     device float* terminals [[buffer(3)]],
                     constant AdmConfig& cfg [[buffer(4)]],
                     constant uint& num_games [[buffer(5)]],
                     uint game [[thread_position_in_grid]]) {
    if (game >= num_games) return;
    adm_game_step(
        &envs[game],
        actions + game * ADM_N_TEAMS * ADM_NUM_ATNS,
        rewards + game * ADM_N_TEAMS,
        terminals + game * ADM_N_TEAMS,
        cfg);
}

// admiral.cu:633, gpu_admiral_curriculum_kernel: launched with one thread, it walks every game in order.
kernel void adm_curriculum(device AdmEnv* envs [[buffer(0)]],
                           device AdmCurriculum* curriculum [[buffer(1)]],
                           constant AdmConfig& cfg [[buffer(2)]],
                           constant uint& num_games [[buffer(3)]],
                           uint thread_id [[thread_position_in_grid]]) {
    if (thread_id != 0) return;

    for (uint game = 0; game < num_games; game++) {
        device AdmEnv* env = &envs[game];
        if (!env->episode_ended) continue;

        int perf_slot = adm_curriculum_perf_slot(
            env->env_id, env->curr_level, cfg.num_levels);
        if (perf_slot >= 0) {
            curriculum->level_wins[perf_slot] = env->mastery_win;
        }

        curriculum->total_games += 1;
        int env_id = env->env_id;
        if (env_id < ADM_MASTERY_ENVS_BIN
                && env->curr_level > curriculum->mastered_level) {
            int won = env->mastery_win;
            curriculum->num_wins =
                curriculum->num_wins - curriculum->wins[env_id] + won;
            curriculum->wins[env_id] = (uchar)won;
            if (curriculum->num_wins >= ADM_MASTERY_WINS) {
                curriculum->mastered_level = env->curr_level;
                curriculum->num_wins = 0;
                for (int i = 0; i < ADM_MASTERY_ENVS_BIN; i++) {
                    curriculum->wins[i] = 0;
                }
            }
        }

        env->log.curr_mastered_level +=
            curriculum->mastered_level * ADM_N_TEAMS;
        if (curriculum->mastered_level == cfg.num_levels) {
            env->curr_level =
                curriculum->total_games % cfg.num_levels + 1;
        } else {
            env->curr_level = adm_curriculum_level_for_env(
                env_id, curriculum->mastered_level + 1,
                cfg.num_levels);
        }
    }
}

// admiral.cu:677, gpu_admiral_observe_kernel: 8 lanes per game. Every thread reaches the barrier.
kernel void adm_observe(device AdmEnv* envs [[buffer(0)]],
                        device float* observations [[buffer(1)]],
                        device float* rewards [[buffer(2)]],
                        device float* terminals [[buffer(3)]],
                        constant AdmConfig& cfg [[buffer(4)]],
                        constant uint& num_games [[buffer(5)]],
                        constant uint& reset_all [[buffer(6)]],
                        uint thread_id [[thread_position_in_grid]]) {
    int game = (int)(thread_id / ADM_THREADS_PER_ENV);
    int lane = (int)(thread_id % ADM_THREADS_PER_ENV);
    bool valid = (uint)game < num_games;

    if (valid && lane == 0 && (reset_all != 0 || envs[game].episode_ended)) {
        if (reset_all != 0) {
            rewards[game * ADM_N_TEAMS] = 0.0f;
            rewards[game * ADM_N_TEAMS + 1] = 0.0f;
            terminals[game * ADM_N_TEAMS] = 0.0f;
            terminals[game * ADM_N_TEAMS + 1] = 0.0f;
        }
        adm_reset(&envs[game], cfg);
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (valid) adm_observe_lane(&envs[game], observations, game, lane, cfg);
}

// For the parity harness's matched mode: the functions above on given arguments, one call per thread. sin and cos
// of an argument are computed together, as the kernels compute them.
kernel void adm_math_eval(device const AdmMathCall* calls [[buffer(0)]],
                          device float* results [[buffer(1)]],
                          constant AdmConfig& cfg [[buffer(2)]],
                          constant uint& count [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    float x = calls[i].x;
    float y = calls[i].y;
    float s = adm_sinf(x);
    float c = adm_cosf(x);
    float r;
    switch (calls[i].fn) {
        case ADM_MATH_SIN: r = s; break;
        case ADM_MATH_COS: r = c; break;
        case ADM_MATH_HYPOT: r = adm_hypotf(x, y, cfg); break;
        case ADM_MATH_ASIN: r = adm_asinf(x); break;
        case ADM_MATH_SQRT: r = adm_sqrtf(x); break;
        case ADM_MATH_FMOD: r = adm_fmodf(x, y); break;
        default: r = adm_remainderf(x, y); break;
    }
    results[i] = r;
}
