// MetalPuffer Drive: a small deterministic road simulator.
//
// Units are metres, seconds and radians. +x is forward, +y is left, positive yaw turns
// left. x and y locate the rear axle. The body centre is DRIVE_REAR_TO_CENTER ahead of it.
// This is a synthetic research environment and not a model of a real vehicle.
//
// The trainer, the parent timeline and every branch call the same drive_tick. The host
// also compiles it, for a like-for-like CPU timing. src/drive/reference.c checks it: a second
// implementation with its own geometry, but the same traffic, driver, noise and scoring rules.
#ifndef METALPUFFER_DRIVE_H
#define METALPUFFER_DRIVE_H

#define DRIVE_VERSION 2u             // 2: clearance covers the whole tick, not just its end
#define DRIVE_ACTORS 9u              // the ego is actor 0, then up to eight others
#define DRIVE_QUEUE 4u               // longest driver reaction delay, in ticks, plus one
#define DRIVE_DT 0.05f
#define DRIVE_WHEELBASE 2.7f
#define DRIVE_REAR_TO_CENTER 1.35f
#define DRIVE_HALF_LENGTH 2.25f
#define DRIVE_HALF_WIDTH 0.9f
#define DRIVE_BODY_RADIUS 2.4233242f // centre to corner
#define DRIVE_REAR_RADIUS 3.7107951f // rear axle to the farthest corner
#define DRIVE_BRAKE 8.0f             // m/s^2 at a command of -1
#define DRIVE_THROTTLE 3.0f          // m/s^2 at a command of +1
#define DRIVE_MAX_SPEED 40.0f
#define DRIVE_MAX_STEER 0.5f         // road-wheel angle
#define DRIVE_STEER_STEP 0.05f       // 1 rad/s over one tick
#define DRIVE_LATERAL 6.0f           // m/s^2, limits the wheel angle at speed
#define DRIVE_LANE 3.5f
#define DRIVE_EDGE 2.25f             // outer lane centre to the end of the drivable surface
#define DRIVE_SKIN 1e-4f             // bodies this close are touching
#define DRIVE_CLEAR_MAX 20.0f        // clearance is reported up to here
#define DRIVE_SWEEP 32u              // smallest sweep step is 1/32 of a tick

enum { DRIVE_LIVE = 0, DRIVE_CRASH = 1, DRIVE_OFFROAD = 2, DRIVE_GOAL = 3 };
enum { DRIVE_EGO = 0, DRIVE_TRAFFIC = 1, DRIVE_PARKED = 2 };
enum { DRIVE_OPEN = 0, DRIVE_STOPPED_LEAD = 1, DRIVE_STOPPED_LEAD_TRAFFIC = 2, DRIVE_SCENES = 3 };
enum { DRIVE_HOLD = 0, DRIVE_SCRIPTED = 1 };         // what follows the first command in a branch
enum { DRIVE_COAST = 0, DRIVE_WANDER = 1 };          // what drives the parent

typedef struct {
    float x, y, yaw, v;
    float accel, steer;              // applied during the last tick
    float v_des, headway;
    float pending[DRIVE_QUEUE];      // accelerations already decided and not yet applied
    uint32_t id, kind, reaction, lane;
} DriveActor;                        // 64 bytes

typedef struct {
    Pcg32 rng;                       // the live timeline's own stream
    uint32_t noise[2];               // key for traffic noise, indexed by actor and tick
    uint32_t scene, actors, tick, episode, driver, lanes;
    float goal_x, min_clear;
    uint32_t seed, status;
    DriveActor a[DRIVE_ACTORS];
} DriveWorld;                        // 640 bytes, no padding

typedef struct { float accel, steer; } DriveAction;  // each in [-1, 1]
typedef struct { uint32_t hold, driver; } DriveConfig;
typedef struct { float x, y, yaw, v, accel, steer; } DriveTrace;  // body centre

typedef struct {
    uint32_t id, event, steps, hit;  // hit is the other vehicle's ID, or 0
    float time, x, y, yaw, v;        // body centre at the event or at the horizon
    float min_clear, impact, effort;
    int32_t score;                   // thousandths, see drive_score
    float accel, steer;              // the requested command
    uint32_t world;                  // fingerprint of every vehicle's final state
} DriveResult;                       // 64 bytes

typedef struct { uint32_t ticks, own_driver, auto_reset; DriveAction action; } DriveAdvance;

#ifndef DRIVE_TYPES_ONLY

typedef struct { float x, y, yaw, v; } DrivePose;
typedef struct { uint32_t event, hit; float frac, clear, impact; } DriveTick;
typedef struct { float cx[DRIVE_ACTORS], cy[DRIVE_ACTORS], ey[DRIVE_ACTORS]; } DriveScan;
typedef struct { float gap, v, cy, ey; } DriveLead;

#ifdef __METAL_VERSION__
MP_INLINE uint32_t drive_bits(float f) { return as_type<uint32_t>(f); }
#else
MP_INLINE uint32_t drive_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
#endif

MP_INLINE uint32_t drive_mix(uint32_t h) {
    h ^= h >> 16u; h *= 0x85ebca6bu;
    h ^= h >> 13u; h *= 0xc2b2ae35u;
    return h ^ (h >> 16u);
}

// Uniform in [-1, 1). Depends only on the key, the vehicle and the tick, so another
// vehicle leaving or a branch ending early cannot shift anyone's draws.
MP_INLINE float drive_noise(MP_THREAD const DriveWorld& w, uint32_t id, uint32_t tick) {
    uint32_t h = drive_mix(w.noise[0] ^ (id * 0x9e3779b9u));
    h = drive_mix(h + w.noise[1]);
    h = drive_mix(h ^ (tick * 0x27d4eb2fu));
    return (float)(h >> 8u) * (1.0f / 8388608.0f) - 1.0f;
}

// Exact motion for constant acceleration and wheel angle, stopping rather than reversing.
MP_INLINE DrivePose drive_move(MP_THREAD const DriveActor& a, float curvature, float h) {
    float v1 = a.v + a.accel * h;
    float s = (a.v + 0.5f * a.accel * h) * h;
    if (v1 < 0.0f) { v1 = 0.0f; s = -0.5f * a.v * a.v / a.accel; }
    const float half_turn = 0.5f * curvature * s;
    const float z2 = half_turn * half_turn;
    const float chord = s * (1.0f - z2 * (1.0f / 6.0f) * (1.0f - z2 * 0.05f));  // sin(z)/z
    const float mid = a.yaw + half_turn;
    DrivePose p = { a.x + chord * cos(mid), a.y + chord * sin(mid), a.yaw + 2.0f * half_turn, v1 };
    return p;
}

MP_INLINE float drive_curvature(MP_THREAD const DriveActor& a) { return tan(a.steer) / DRIVE_WHEELBASE; }

// Largest separating-axis gap between two bodies. Never more than the true distance.
MP_INLINE float drive_gap(DrivePose a, DrivePose b) {
    const float ca = cos(a.yaw), sa = sin(a.yaw), cb = cos(b.yaw), sb = sin(b.yaw);
    const float dx = (b.x + DRIVE_REAR_TO_CENTER * cb) - (a.x + DRIVE_REAR_TO_CENTER * ca);
    const float dy = (b.y + DRIVE_REAR_TO_CENTER * sb) - (a.y + DRIVE_REAR_TO_CENTER * sa);
    const float c = fabs(ca * cb + sa * sb), s = fabs(sa * cb - ca * sb);
    const float along = DRIVE_HALF_LENGTH * (1.0f + c) + DRIVE_HALF_WIDTH * s;
    const float across = DRIVE_HALF_WIDTH * (1.0f + c) + DRIVE_HALF_LENGTH * s;
    const float ga = max(fabs(dx * ca + dy * sa) - along, fabs(dy * ca - dx * sa) - across);
    const float gb = max(fabs(dx * cb + dy * sb) - along, fabs(dy * cb - dx * sb) - across);
    return max(ga, gb);
}

// Gap between two moving bodies at a fraction of the tick.
MP_INLINE float drive_gap_at(MP_THREAD const DriveActor& a, float ka, MP_THREAD const DriveActor& b, float kb, float t) {
    return drive_gap(drive_move(a, ka, t * DRIVE_DT), drive_move(b, kb, t * DRIVE_DT));
}

// First contact during the tick as a fraction of it, or 2 for none. No point of either body
// moves farther than `reach` in a tick, so a step of gap / reach cannot jump over a contact.
// Very close bodies would need endless tiny steps, so steps are at least 1/32 tick, and when
// such a step passes the closest approach, that instant is searched for and tested as well.
MP_INLINE float drive_sweep(MP_THREAD const DriveActor& a, float ka, MP_THREAD const DriveActor& b, float kb) {
    const float va = max(a.v, a.v + a.accel * DRIVE_DT), vb = max(b.v, b.v + b.accel * DRIVE_DT);
    const float reach = DRIVE_DT * (va * (1.0f + DRIVE_REAR_RADIUS * fabs(ka)) + vb * (1.0f + DRIVE_REAR_RADIUS * fabs(kb)));
    const float apart = sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
    if (apart > reach + 2.0f * DRIVE_REAR_RADIUS + DRIVE_SKIN) return 2.0f;
    const float least = 1.0f / (float)DRIVE_SWEEP;
    float older = 0.0f, before = 0.0f, tau = 0.0f, last = 1e9f;
    bool falling = true, leapt = false;
    for (uint32_t i = 0u; i <= DRIVE_SWEEP; ++i) {
        const float gap = drive_gap_at(a, ka, b, kb, tau);
        bool touch = gap <= DRIVE_SKIN;
        if (!touch && leapt && (tau >= 1.0f || (falling && gap >= last))) {
            float l = older, r = tau;
            for (uint32_t k = 0u; k < 18u; ++k) {
                const float third = (r - l) * (1.0f / 3.0f);
                if (drive_gap_at(a, ka, b, kb, l + third) < drive_gap_at(a, ka, b, kb, r - third)) r -= third; else l += third;
            }
            const float nearest = 0.5f * (l + r);
            if (drive_gap_at(a, ka, b, kb, nearest) <= DRIVE_SKIN) { touch = true; tau = nearest; before = older; }
        }
        if (touch) {
            for (uint32_t k = 0u; k < 16u && tau > before; ++k) {
                const float mid = 0.5f * (before + tau);
                if (drive_gap_at(a, ka, b, kb, mid) <= DRIVE_SKIN) tau = mid; else before = mid;
            }
            return tau;
        }
        if (tau >= 1.0f) break;
        falling = gap < last;
        last = gap;
        older = before;
        before = tau;
        const float safe = gap / max(reach, 1e-6f);
        leapt = safe < least;
        tau = min(1.0f, tau + max(safe, least));
    }
    return 2.0f;
}

// Smallest gap between the start of the tick and `end`, a fraction of it, given the gap there.
// Returns `best` when nothing smaller is possible. Within one tick the gap falls and then
// rises, so a golden-section search closes in on the lowest point. A curve of that shape stays
// above the lines through its neighbouring points, less `bend` for braking and turning, which
// curve it the other way. That shows early when no dip is left to find.
MP_INLINE float drive_nearest(MP_THREAD const DriveActor& a, float ka, MP_THREAD const DriveActor& b, float kb,
                              float end, float at_end, float best) {
    const float va = max(a.v, a.v + a.accel * DRIVE_DT), vb = max(b.v, b.v + b.accel * DRIVE_DT);
    const float dvx = a.v * cos(a.yaw) - b.v * cos(b.yaw), dvy = a.v * sin(a.yaw) - b.v * sin(b.yaw);
    const float apart = sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
    const float turn = va * fabs(ka) + vb * fabs(kb), speed = sqrt(dvx * dvx + dvy * dvy), arm = apart + 2.0f * DRIVE_REAR_RADIUS;
    const float push = (va > 0.0f ? fabs(a.accel) : 0.0f) + (vb > 0.0f ? fabs(b.accel) : 0.0f) + va * va * fabs(ka) + vb * vb * fabs(kb);
    const float change = end * DRIVE_DT * (speed + turn * arm + DRIVE_DT * push);
    const float bend = 0.12f * DRIVE_DT * DRIVE_DT * (push + turn * (turn * arm + 2.0f * speed));
    if (at_end - change >= best) return best;
    float gl = drive_gap_at(a, ka, b, kb, 0.0f), gr = at_end;
    if (0.5f * (gl + gr - change) >= best) return best;
    float l = 0.0f, r = end, m = 0.381966f * end, n = 0.618034f * end;
    float gm = drive_gap_at(a, ka, b, kb, m), gn = drive_gap_at(a, ka, b, kb, n);
    best = min(best, min(gl, gr));
    for (uint32_t k = 0u; k < 18u; ++k) {
        best = min(best, min(gm, gn));
        const float left = gm - 1.618034f * max(0.0f, gn - gm), right = gn - 1.618034f * max(0.0f, gm - gn);
        const float middle = max(gm - 0.618034f * max(0.0f, gl - gm), gn - 0.618034f * max(0.0f, gr - gn));
        if (min(middle, min(left, right)) - bend * (r - l) * (r - l) >= best - 0.5f * DRIVE_SKIN) break;
        if (gm < gn) { r = n; gr = gn; n = m; gn = gm; m = r - 0.618034f * (r - l); gm = drive_gap_at(a, ka, b, kb, m); }
        else         { l = m; gl = gm; m = n; gm = gn; n = l + 0.618034f * (r - l); gn = drive_gap_at(a, ka, b, kb, n); }
    }
    return min(best, min(gm, gn));
}

MP_INLINE bool drive_outside(DrivePose p, uint32_t lanes) {
    const float s = sin(p.yaw), c = cos(p.yaw);
    const float y = p.y + DRIVE_REAR_TO_CENTER * s;
    const float e = DRIVE_HALF_LENGTH * fabs(s) + DRIVE_HALF_WIDTH * fabs(c);
    return y - e < -DRIVE_EDGE || y + e > DRIVE_LANE * (float)(lanes - 1u) + DRIVE_EDGE;
}

MP_INLINE void drive_scan(MP_THREAD const DriveWorld& w, MP_THREAD DriveScan& q) {
    for (uint32_t i = 0u; i < w.actors; ++i) {
        const float s = sin(w.a[i].yaw), c = cos(w.a[i].yaw);
        q.cx[i] = w.a[i].x + DRIVE_REAR_TO_CENTER * c;
        q.cy[i] = w.a[i].y + DRIVE_REAR_TO_CENTER * s;
        q.ey[i] = DRIVE_HALF_LENGTH * fabs(s) + DRIVE_HALF_WIDTH * fabs(c);
    }
}

// Nearest vehicle ahead of i whose footprint overlaps the band [lo, hi]. Ties go to the lower ID.
MP_INLINE DriveLead drive_lead(MP_THREAD const DriveWorld& w, MP_THREAD const DriveScan& q, uint32_t i, float lo, float hi) {
    float best = 1e9f;
    DriveLead r = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t best_id = 0xffffffffu;
    uint32_t at = i;
    for (uint32_t j = 0u; j < w.actors; ++j) {
        const float dx = q.cx[j] - q.cx[i];
        if (j == i || dx < 0.0f || dx > best || q.cy[j] - q.ey[j] >= hi || q.cy[j] + q.ey[j] <= lo) continue;
        const uint32_t id = w.a[j].id;  // only needed to settle exact ties
        if ((dx == 0.0f && id > w.a[i].id) || (dx == best && id > best_id)) continue;
        best = dx; best_id = id; at = j;
    }
    if (at != i) { r.v = w.a[at].v; r.cy = q.cy[at]; r.ey = q.ey[at]; }
    r.gap = best - 2.0f * DRIVE_HALF_LENGTH;
    return r;
}

// Intelligent Driver Model with 2 m standstill gap, 2 m/s^2 acceleration and 3 m/s^2 comfortable braking.
MP_INLINE float drive_follow(float v, float v_des, float headway, DriveLead lead) {
    const float r = v / v_des;
    const float want = 2.0f + max(0.0f, v * headway + v * (v - lead.v) * (1.0f / 4.8989795f));
    const float q = want / max(lead.gap, 0.1f);
    return clamp(2.0f * (1.0f - r * r * r * r - q * q), -DRIVE_BRAKE, 2.0f);
}

MP_INLINE float drive_steer_limit(float v) {
    return min(DRIVE_MAX_STEER, atan(DRIVE_LATERAL * DRIVE_WHEELBASE / max(v * v, 1e-3f)));
}

// Pure pursuit towards a lane centre, returned as a command in [-1, 1].
MP_INLINE float drive_keep_lane(MP_THREAD const DriveActor& e, float cy, uint32_t lane) {
    const float ahead = max(6.0f, e.v);
    const float bearing = atan2((float)lane * DRIVE_LANE - cy, ahead) - e.yaw;
    const float wheel = atan(DRIVE_WHEELBASE * 2.0f * sin(bearing) / ahead);
    return clamp(wheel / drive_steer_limit(e.v), -1.0f, 1.0f);
}

// Follow a vehicle, but brake fully when stopping behind it needs more than 4 m/s^2.
MP_INLINE float drive_react(MP_THREAD const DriveActor& e, DriveLead lead) {
    const float closing = max(0.0f, e.v - lead.v);
    if (closing * closing > 8.0f * max(lead.gap - 0.5f, 0.05f)) return -DRIVE_BRAKE;
    return drive_follow(e.v, e.v_des, e.headway, lead);
}

// A conventional scripted driver. It heads for the lane its motion points at in three seconds
// and follows the traffic there. It also reacts to a vehicle still in its path, unless moving
// sideways at 4.5 m/s^2 would clear that vehicle before reaching it.
MP_INLINE DriveAction drive_scripted(MP_THREAD const DriveWorld& w, MP_THREAD const DriveScan& q) {
    const DriveActor e = w.a[0];
    const float cy = q.cy[0], ey = q.ey[0], drift = e.v * sin(e.yaw);
    const uint32_t lane = (uint32_t)clamp(floor((cy + 3.0f * drift) / DRIVE_LANE + 0.5f), 0.0f, (float)(w.lanes - 1u));
    const float centre = (float)lane * DRIVE_LANE;
    float accel = drive_react(e, drive_lead(w, q, 0u, centre - 1.1f, centre + 1.1f));
    const DriveLead block = drive_lead(w, q, 0u, cy - ey - 0.2f, cy + ey + 0.2f);
    const bool left = centre > cy;
    const float need = left ? block.cy + block.ey + 0.2f - (cy - ey) : cy + ey - (block.cy - block.ey - 0.2f);
    const float side = left ? drift : -drift;
    const float clear_in = (sqrt(max(0.0f, side * side + 9.0f * need)) - side) * (1.0f / 4.5f);
    const float reach_in = max(block.gap, 0.0f) / max(e.v - block.v, 0.1f);
    if (clear_in >= reach_in) accel = min(accel, drive_react(e, block));
    DriveAction u = { accel / (accel < 0.0f ? DRIVE_BRAKE : DRIVE_THROTTLE), drive_keep_lane(e, cy, lane) };
    return u;
}

// Every vehicle decides from the same instant, then all of them move, then events are resolved.
MP_INLINE DriveTick drive_tick(MP_THREAD DriveWorld& w, MP_THREAD const DriveScan& q, DriveAction u) {
    const float long_u = clamp(u.accel, -1.0f, 1.0f), steer_u = clamp(u.steer, -1.0f, 1.0f);
    const float want = long_u * (long_u < 0.0f ? DRIVE_BRAKE : DRIVE_THROTTLE);
    w.a[0].accel = min(want, (DRIVE_MAX_SPEED - w.a[0].v) / DRIVE_DT);
    const float turn = steer_u * drive_steer_limit(w.a[0].v) - w.a[0].steer;
    w.a[0].steer += clamp(turn, -DRIVE_STEER_STEP, DRIVE_STEER_STEP);
    for (uint32_t i = 1u; i < w.actors; ++i) {
        if (w.a[i].kind == DRIVE_PARKED) { w.a[i].accel = 0.0f; continue; }
        const float y = (float)w.a[i].lane * DRIVE_LANE;
        const DriveLead lead = drive_lead(w, q, i, y - 1.1f, y + 1.1f);
        float a = drive_follow(w.a[i].v, w.a[i].v_des, w.a[i].headway, lead);
        a = clamp(a + 0.3f * drive_noise(w, w.a[i].id, w.tick), -DRIVE_BRAKE, DRIVE_THROTTLE);
        const uint32_t delay = w.a[i].reaction;
        if (delay > 0u) {
            const float due = w.a[i].pending[0];
            for (uint32_t k = 1u; k < DRIVE_QUEUE; ++k) w.a[i].pending[k - 1u] = w.a[i].pending[k];
            w.a[i].pending[delay - 1u] = a;
            a = due;
        }
        w.a[i].accel = a;
    }

    const float ke = drive_curvature(w.a[0]);
    const DrivePose start = { w.a[0].x, w.a[0].y, w.a[0].yaw, w.a[0].v };
    const DrivePose end = drive_move(w.a[0], ke, DRIVE_DT);
    DriveTick r = { DRIVE_LIVE, 0u, 1.0f, DRIVE_CLEAR_MAX, 0.0f };
    float crash = 2.0f;
    for (uint32_t i = 1u; i < w.actors; ++i) {
        const float t = drive_sweep(w.a[0], ke, w.a[i], drive_curvature(w.a[i]));
        if (t < crash || (t == crash && t <= 1.0f && w.a[i].id < r.hit)) { crash = t; r.hit = w.a[i].id; }
    }
    float off = 2.0f;
    if (drive_outside(end, w.lanes)) {
        float in = 0.0f;
        off = 1.0f;
        for (uint32_t k = 0u; k < 20u; ++k) {
            const float mid = 0.5f * (in + off);
            if (drive_outside(drive_move(w.a[0], ke, mid * DRIVE_DT), w.lanes)) off = mid; else in = mid;
        }
    }
    const float x0 = start.x + DRIVE_REAR_TO_CENTER * cos(start.yaw);
    const float x1 = end.x + DRIVE_REAR_TO_CENTER * cos(end.yaw);
    const float goal = x1 >= w.goal_x ? clamp((w.goal_x - x0) / max(x1 - x0, 1e-6f), 0.0f, 1.0f) : 2.0f;
    if (crash <= 1.0f && crash <= off && crash <= goal) { r.event = DRIVE_CRASH; r.frac = crash; }
    else if (off <= 1.0f && off <= goal) { r.event = DRIVE_OFFROAD; r.frac = off; }
    else if (goal <= 1.0f) { r.event = DRIVE_GOAL; r.frac = goal; }
    if (r.event != DRIVE_CRASH) r.hit = 0u;

    DrivePose to[DRIVE_ACTORS];
    float gap[DRIVE_ACTORS];
    to[0] = drive_move(w.a[0], ke, r.frac * DRIVE_DT);
    for (uint32_t i = 1u; i < w.actors; ++i) {
        to[i] = drive_move(w.a[i], drive_curvature(w.a[i]), r.frac * DRIVE_DT);
        gap[i] = drive_gap(to[0], to[i]);
        r.clear = min(r.clear, gap[i]);
        if (r.event == DRIVE_CRASH && w.a[i].id == r.hit) {
            const float dvx = to[0].v * cos(to[0].yaw) - to[i].v * cos(to[i].yaw), dvy = to[0].v * sin(to[0].yaw) - to[i].v * sin(to[i].yaw);
            r.impact = sqrt(dvx * dvx + dvy * dvy);
        }
    }
    // The gaps at the end come first, so only vehicles that may have come closer than all of them are searched.
    if (r.event != DRIVE_CRASH)
        for (uint32_t i = 1u; i < w.actors; ++i) r.clear = drive_nearest(w.a[0], ke, w.a[i], drive_curvature(w.a[i]), r.frac, gap[i], r.clear);
    r.clear = r.event == DRIVE_CRASH ? 0.0f : max(0.0f, r.clear);
    for (uint32_t i = 0u; i < w.actors; ++i) { w.a[i].x = to[i].x; w.a[i].y = to[i].y; w.a[i].yaw = to[i].yaw; w.a[i].v = to[i].v; }
    w.min_clear = min(w.min_clear, r.clear);
    w.status = r.event;
    w.tick += 1u;
    return r;
}

MP_INLINE bool drive_touching(MP_THREAD const DriveWorld& w, MP_THREAD uint32_t& hit) {
    const DrivePose e = { w.a[0].x, w.a[0].y, w.a[0].yaw, w.a[0].v };
    hit = 0u;
    for (uint32_t i = 1u; i < w.actors; ++i) {
        const DrivePose p = { w.a[i].x, w.a[i].y, w.a[i].yaw, w.a[i].v };
        if (drive_gap(e, p) <= DRIVE_SKIN && (hit == 0u || w.a[i].id < hit)) hit = w.a[i].id;
    }
    return hit != 0u;
}

// Utility version 1, in thousandths: metres gained, +10 for reaching the goal, up to -5 for
// passing within a metre, and a small cost for abrupt commands. Failures are ranked separately.
MP_INLINE int32_t drive_score(uint32_t event, float progress, float min_clear, float effort) {
    float u = progress - 5.0f * max(0.0f, 1.0f - min_clear) - 0.05f * effort;
    if (event == DRIVE_GOAL) u += 10.0f;
    if (event == DRIVE_CRASH || event == DRIVE_OFFROAD) u -= 100.0f;
    return (int32_t)floor(u * 1000.0f + 0.5f);
}

// Covers every field of every vehicle, whatever order they are stored in.
MP_INLINE uint32_t drive_fingerprint(MP_THREAD const DriveWorld& w) {
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < w.actors; ++i) {
        const DriveActor a = w.a[i];
        const float f[12] = { a.x, a.y, a.yaw, a.v, a.accel, a.steer, a.v_des, a.headway, a.pending[0], a.pending[1], a.pending[2], a.pending[3] };
        uint32_t h = drive_mix(a.id + 1u) ^ drive_mix(a.kind * 64u + a.reaction * 8u + a.lane);
        for (uint32_t k = 0u; k < 12u; ++k) h = drive_mix(h + drive_bits(f[k]));
        sum += h;
    }
    return sum;
}

MP_INLINE void drive_place(MP_THREAD DriveWorld& w, uint32_t kind, uint32_t lane, float cx, float v, float v_des) {
    const uint32_t i = w.actors;
    DriveActor a = { cx - DRIVE_REAR_TO_CENTER, (float)lane * DRIVE_LANE, 0.0f, v, 0.0f, 0.0f, v_des, 1.0f,
                     { 0.0f, 0.0f, 0.0f, 0.0f }, i, kind, kind == DRIVE_TRAFFIC ? i % DRIVE_QUEUE : 0u, lane };
    w.a[i] = a;
    w.actors = i + 1u;
}

// The parent coasts at 12 m/s towards a parked car. After 40 ticks the ego centre is at the
// origin with a 12 m bumper gap, which is contact in 1.00 s.
MP_INLINE void drive_spawn(MP_THREAD DriveWorld& w, uint32_t scene, uint32_t seed, uint32_t episode, uint32_t driver) {
    pcg32_seed(&w.rng, (uint64_t)seed * 747796405ULL + 2891336453ULL, 911ULL + episode);
    w.noise[0] = pcg32_next(&w.rng);
    w.noise[1] = pcg32_next(&w.rng);
    w.scene = scene; w.actors = 0u; w.tick = 0u; w.episode = episode; w.driver = driver; w.lanes = 2u;
    w.goal_x = scene == DRIVE_OPEN ? 1e6f : 22.0f;  // rear bumper 1 m past the parked car
    w.min_clear = DRIVE_CLEAR_MAX;
    w.seed = seed; w.status = DRIVE_LIVE;
    drive_place(w, DRIVE_EGO, 0u, -24.0f, 12.0f, 13.0f);
    if (scene != DRIVE_OPEN) drive_place(w, DRIVE_PARKED, 0u, 16.5f, 0.0f, 1.0f);
    if (scene == DRIVE_STOPPED_LEAD_TRAFFIC) {
        const float at[6] = { -58.0f, -41.0f, -24.0f, -2.0f, -46.0f, -64.0f };
        for (uint32_t k = 0u; k < 6u; ++k) {
            const float x = at[k] + 3.0f * (pcg32_uniform(&w.rng) - 0.5f);
            const float v = 12.0f + 1.5f * (pcg32_uniform(&w.rng) - 0.5f);
            drive_place(w, DRIVE_TRAFFIC, k < 4u ? 1u : 0u, x, v, v + 1.0f);
        }
    }
    for (uint32_t i = w.actors; i < DRIVE_ACTORS; ++i) {
        DriveActor none = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, { 0.0f, 0.0f, 0.0f, 0.0f }, 0u, 0u, 0u, 0u };
        w.a[i] = none;
    }
}

#endif  // DRIVE_TYPES_ONLY
#endif
