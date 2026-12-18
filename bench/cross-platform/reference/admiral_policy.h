// Action policies for driving Admiral: the reference runs now, and any harness that compares an implementation with
// it. Each is a pure function of (seed, game, team, step) and, for purposeful, of the game's state, so two drivers
// given the same states choose the same actions. random and sticky ignore the state.
//
//   random      every ship draws rudder 0-4, sail 0-4 and fire 0-2 uniformly at every step
//   sticky      every ship keeps its previous three actions with probability 0.8, otherwise draws new ones
//   purposeful  every ship steers to bring the nearest live enemy abeam, sets the sail that drives it hardest and
//               fires a broadside when the shot would hit an enemy before anything else; 5% of decisions random
//
// Plain C99; the constants below restate admiral.h's, which this header cannot include.
#pragma once
#include <math.h>
#include <stdint.h>

#include "admiral_ref.h"

enum { AREF_POLICY_RANDOM = 0, AREF_POLICY_STICKY = 1, AREF_POLICY_PURPOSEFUL = 2, AREF_POLICY_KINDS = 3 };

static const char* const AREF_POLICY_NAMES[AREF_POLICY_KINDS] = {"random", "sticky", "purposeful"};

#define AREF_P_PI 3.14159265358979f
#define AREF_P_H_PI 1.570796327f             // admiral.h H_PI
#define AREF_P_DT 0.5f                       // admiral.h DT
#define AREF_P_MAX_RUDDER 0.523598776f       // admiral.h MAX_RUDDER (and RUDDER_RATE)
#define AREF_P_SAIL_RATE 0.785398163f        // admiral.h SAIL_RATE (and MAX_SAIL_ANGLE)
#define AREF_P_CANNON_RANGE 400.0f           // admiral.h CANNON_RANGE
#define AREF_P_HALF_SHIP_LENGTH 28.5f        // admiral.h SHIP_LENGTH * 0.5f
#define AREF_P_COOLDOWN_PER_TICK 0.5f        // admiral.h COOLDOWN_PER_TICK
#define AREF_P_FIRE_READY 0.9999f            // admiral.cu gpu_fire
#define AREF_P_STICKY_KEEP 0.8f
#define AREF_P_PURPOSEFUL_RANDOM 0.05f

// Action indices (admiral.cu d_rudder_values, d_sail_angle_values, d_fire_values).
#define AREF_RUDDER_HARD_NEG 0
#define AREF_RUDDER_NEG 1
#define AREF_RUDDER_HOLD 2
#define AREF_RUDDER_POS 3
#define AREF_RUDDER_HARD_POS 4
#define AREF_SAIL_HOLD 2
#define AREF_FIRE_NEG_SIDE 0   // fire_side -1: the broadside at heading - pi/2
#define AREF_FIRE_NONE 1
#define AREF_FIRE_POS_SIDE 2   // fire_side +1: the broadside at heading + pi/2

static const float AREF_P_STEP_VALUES[5] = {-1.0f, -0.25f, 0.0f, 0.25f, 1.0f};

static inline uint64_t aref_mix(uint64_t x) {  // splitmix64 finalizer
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static inline uint64_t aref_key(uint64_t seed, uint64_t a, uint64_t b) {
    return aref_mix(aref_mix(aref_mix(seed) ^ a) ^ b);
}

static inline float aref_unit(uint64_t r) {  // [0, 1) with 24 random bits
    return (float)(r >> 40) * (1.0f / 16777216.0f);
}

static inline void aref_random_ship(uint64_t r, float* out) {
    out[0] = (float)((r & 0x1fffffu) % 5u);
    out[1] = (float)(((r >> 21) & 0x1fffffu) % 5u);
    out[2] = (float)(((r >> 42) & 0x1fffffu) % 3u);
}

static inline float aref_wrap_pi(float a) {  // to (-pi, pi]
    while (a > AREF_P_PI) a -= 2.0f * AREF_P_PI;
    while (a <= -AREF_P_PI) a += 2.0f * AREF_P_PI;
    return a;
}

// gpu_ray_hits_ship restated: the distance along a broadside to a ship's centerline, or -1 when it misses.
static inline float aref_shot_distance(const ArefShip* from, float side, const ArefShip* target) {
    float shot = from->heading + AREF_P_H_PI * side;
    float ray_dx = cosf(shot), ray_dy = sinf(shot);
    float cdx = cosf(target->heading) * AREF_P_HALF_SHIP_LENGTH;
    float cdy = sinf(target->heading) * AREF_P_HALF_SHIP_LENGTH;
    float ax = target->x - cdx, ay = target->y - cdy;
    float seg_dx = 2.0f * cdx, seg_dy = 2.0f * cdy;
    float den = ray_dx * seg_dy - ray_dy * seg_dx;
    if (den == 0.0f) return -1.0f;
    float ox = ax - from->x, oy = ay - from->y;
    float dist = (ox * seg_dy - oy * seg_dx) / den;
    float frac = (ox * ray_dy - oy * ray_dx) / den;
    if (dist < 0.0f || dist > AREF_P_CANNON_RANGE || frac < 0.0f || frac > 1.0f) return -1.0f;
    return dist;
}

// The first live ship a broadside meets: its index, or -1.
static inline int aref_shot_target(const ArefState* s, int ship_idx, float side) {
    int hit = -1;
    float best = AREF_P_CANNON_RANGE;
    for (int k = 0; k < AREF_NUM_SHIPS; k++) {
        if (k == ship_idx || s->ships[k].health <= 0.0f) continue;
        float d = aref_shot_distance(&s->ships[ship_idx], side, &s->ships[k]);
        if (d >= 0.0f && d < best) {
            best = d;
            hit = k;
        }
    }
    return hit;
}

static inline int aref_side_ready(const ArefShip* ship, float side) {
    float cd = side < 0.0f ? ship->cooldown_left : ship->cooldown_right;
    if (cd < 1.0f) cd = fminf(1.0f, cd + AREF_P_COOLDOWN_PER_TICK);  // the step refills before it fires
    return cd >= AREF_P_FIRE_READY;
}

// The sail action whose resulting angle gives the most forward drive, as gpu_move computes it.
static inline int aref_best_sail(const ArefState* s, const ArefShip* ship) {
    float rel_vx = s->wind_vx - ship->vx, rel_vy = s->wind_vy - ship->vy;
    int best = AREF_SAIL_HOLD;
    float best_drive = -INFINITY;
    for (int a = 0; a < 5; a++) {
        float sail = ship->sail_angle + AREF_P_STEP_VALUES[a] * AREF_P_SAIL_RATE * AREF_P_DT;
        sail = fmaxf(-AREF_P_SAIL_RATE, fminf(sail, AREF_P_SAIL_RATE));
        float world = ship->heading + sail;
        float normal_speed = rel_vx * cosf(world) + rel_vy * sinf(world);
        float drive = normal_speed * cosf(sail);
        if (drive > best_drive) {
            best_drive = drive;
            best = a;
        }
    }
    return best;
}

static inline void aref_purposeful_ship(const ArefState* s, int team, int ship_num, uint64_t r, float* out) {
    const int idx = team * AREF_SHIPS_PER_TEAM + ship_num;
    const ArefShip* me = &s->ships[idx];
    if (aref_unit(aref_mix(r ^ 0x5eedu)) < AREF_P_PURPOSEFUL_RANDOM) {
        aref_random_ship(r, out);
        return;
    }
    out[0] = (float)AREF_RUDDER_HOLD;
    out[1] = (float)aref_best_sail(s, me);
    out[2] = (float)AREF_FIRE_NONE;

    int nearest = -1;
    float nearest_d2 = INFINITY;
    for (int k = 0; k < AREF_SHIPS_PER_TEAM; k++) {
        const ArefShip* e = &s->ships[(1 - team) * AREF_SHIPS_PER_TEAM + k];
        float dx = e->x - me->x, dy = e->y - me->y;
        if (e->health > 0.0f && dx * dx + dy * dy < nearest_d2) {
            nearest_d2 = dx * dx + dy * dy;
            nearest = (1 - team) * AREF_SHIPS_PER_TEAM + k;
        }
    }
    if (nearest < 0) return;

    // Turn so that the enemy sits on the nearer beam; positive rudder turns the heading up.
    const ArefShip* e = &s->ships[nearest];
    float rel = aref_wrap_pi(atan2f(e->y - me->y, e->x - me->x) - me->heading);
    float beam = rel >= 0.0f ? AREF_P_H_PI : -AREF_P_H_PI;
    float err = aref_wrap_pi(rel - beam);
    float want = fmaxf(-1.0f, fminf(1.0f, err / (0.5f * AREF_P_H_PI))) * AREF_P_MAX_RUDDER;
    float delta = want - me->rudder;
    if (delta > 0.2f) out[0] = (float)AREF_RUDDER_HARD_POS;
    else if (delta > 0.05f) out[0] = (float)AREF_RUDDER_POS;
    else if (delta < -0.2f) out[0] = (float)AREF_RUDDER_HARD_NEG;
    else if (delta < -0.05f) out[0] = (float)AREF_RUDDER_NEG;

    for (int k = 0; k < 2; k++) {
        float side = k == 0 ? 1.0f : -1.0f;
        if (!aref_side_ready(me, side)) continue;
        int hit = aref_shot_target(s, idx, side);
        if (hit >= 0 && s->ships[hit].team_idx != team) {
            out[2] = (float)(side > 0.0f ? AREF_FIRE_POS_SIDE : AREF_FIRE_NEG_SIDE);
            return;
        }
    }
}

// Writes one team's 15 actions. prev holds that team's previous 15 actions for sticky and is updated.
static inline void aref_policy_team(int policy, uint64_t seed, int game, int team, int step, const ArefState* s,
                                    float* out, float* prev) {
    for (int ship = 0; ship < AREF_SHIPS_PER_TEAM; ship++) {
        uint64_t agent_ship = ((uint64_t)game * AREF_N_TEAMS + (uint64_t)team) * 8u + (uint64_t)ship;
        uint64_t r = aref_key(seed, agent_ship, (uint64_t)step);
        float* a = out + ship * AREF_ACTIONS_PER_SHIP;
        if (policy == AREF_POLICY_RANDOM) {
            aref_random_ship(r, a);
        } else if (policy == AREF_POLICY_STICKY) {
            const float* p = prev + ship * AREF_ACTIONS_PER_SHIP;
            if (step > 0 && aref_unit(aref_mix(r ^ 0x571cu)) < AREF_P_STICKY_KEEP) {
                a[0] = p[0];
                a[1] = p[1];
                a[2] = p[2];
            } else {
                aref_random_ship(r, a);
            }
        } else {
            aref_purposeful_ship(s, team, ship, r, a);
        }
    }
    for (int i = 0; i < AREF_NUM_ATNS; i++) prev[i] = out[i];
}
