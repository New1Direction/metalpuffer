// Geometry and motion are done another way here: bodies are four corners, the separating-axis
// test projects them, contacts and clearance come from sampling each tick and searching around the
// lowest sample, and the arc uses sin(z)/z directly.
//
// The traffic model, scripted driver, noise and score follow the same formulas as
// shaders/drive.h, and the root comes from the GPU. So agreement catches errors of
// transcription, indexing, ordering and precision. It cannot catch a mistake in those rules.
#include "reference.h"
#include <tgmath.h>

#ifdef DRIVE_SINGLE
#define REAL float
#define drive_ref drive_ref_f32
#else
#define REAL double
#define drive_ref drive_ref_f64
#endif
#define SCAN 64

typedef struct { REAL x, y, yaw, v; } Pose;
typedef struct { REAL x[4], y[4]; } Box;
typedef struct {
    REAL x, y, yaw, v, accel, steer, v_des, headway, pending[DRIVE_QUEUE];
    uint32_t id, kind, reaction, lane;
} Car;
typedef struct { Car car[DRIVE_ACTORS]; uint32_t n, lanes, tick, key0, key1; REAL goal; } World;
typedef struct { REAL gap, v, y0, y1; } Ahead;

static REAL lo(REAL a, REAL b) { return a < b ? a : b; }
static REAL hi(REAL a, REAL b) { return a > b ? a : b; }
static REAL within(REAL v, REAL a, REAL b) { return lo(hi(v, a), b); }

static Pose center(Pose p) {
    p.x += (REAL)DRIVE_REAR_TO_CENTER * cos(p.yaw);
    p.y += (REAL)DRIVE_REAR_TO_CENTER * sin(p.yaw);
    return p;
}
static Pose pose(const Car* c) { return (Pose){ c->x, c->y, c->yaw, c->v }; }

static Pose drive_for(const Car* c, REAL seconds) {
    REAL moving = seconds;
    if (c->accel < 0 && c->v + c->accel * seconds < 0) moving = c->v / -c->accel;
    const REAL dist = c->v * moving + c->accel * moving * moving / 2;
    const REAL turn = dist * tan(c->steer) / (REAL)DRIVE_WHEELBASE;
    const REAL z = turn / 2, chord = z == 0 ? dist : dist * sin(z) / z;
    return (Pose){ c->x + chord * cos(c->yaw + z), c->y + chord * sin(c->yaw + z), c->yaw + turn,
                   moving < seconds ? 0 : c->v + c->accel * seconds };
}

static Box box(Pose rear) {
    static const int sx[4] = { 1, 1, -1, -1 }, sy[4] = { 1, -1, -1, 1 };
    const Pose p = center(rear);
    const REAL c = cos(p.yaw), s = sin(p.yaw);
    Box b;
    for (int i = 0; i < 4; ++i) {
        const REAL l = sx[i] * (REAL)DRIVE_HALF_LENGTH, w = sy[i] * (REAL)DRIVE_HALF_WIDTH;
        b.x[i] = p.x + l * c - w * s;
        b.y[i] = p.y + l * s + w * c;
    }
    return b;
}

static REAL separation(Pose a, Pose b) {
    const Box p = box(a), q = box(b);
    const REAL angle[2] = { a.yaw, b.yaw };
    REAL best = -INFINITY;
    for (int k = 0; k < 4; ++k) {
        REAL ax = cos(angle[k / 2]), ay = sin(angle[k / 2]);
        if (k % 2) { const REAL t = ax; ax = -ay; ay = t; }
        REAL p0 = INFINITY, p1 = -INFINITY, q0 = INFINITY, q1 = -INFINITY;
        for (int i = 0; i < 4; ++i) {
            const REAL u = p.x[i] * ax + p.y[i] * ay, v = q.x[i] * ax + q.y[i] * ay;
            p0 = lo(p0, u); p1 = hi(p1, u); q0 = lo(q0, v); q1 = hi(q1, v);
        }
        best = hi(best, hi(q0 - p1, p0 - q1));
    }
    return best;
}

static REAL gap_at(const Car* a, const Car* b, REAL t) {
    return separation(drive_for(a, t * (REAL)DRIVE_DT), drive_for(b, t * (REAL)DRIVE_DT));
}

// Samples the tick, then searches around every local minimum for the closest approach, so a
// graze between two samples is still found.
static REAL first_contact(const Car* a, const Car* b) {
    REAL g[SCAN + 1];
    if (hypot(a->x - b->x, a->y - b->y) > 20 + a->v + b->v) return 2;
    g[0] = gap_at(a, b, 0);
    // A turning corner moves at most 1.75 times as fast as its rear axle, so this is ample.
    if (g[0] > (REAL)2.5 * (REAL)DRIVE_DT * (a->v + b->v + (REAL)0.5)) return 2;
    for (int i = 1; i <= SCAN; ++i) g[i] = gap_at(a, b, (REAL)i / SCAN);
    if (g[0] <= (REAL)DRIVE_SKIN) return 0;
    for (int i = 0; i <= SCAN; ++i) {
        REAL clear = i > 0 ? (REAL)(i - 1) / SCAN : 0, t = (REAL)i / SCAN;
        if (g[i] > (REAL)DRIVE_SKIN) {
            if ((i > 0 && g[i] > g[i - 1]) || (i < SCAN && g[i] > g[i + 1])) continue;
            REAL l = clear, r = i < SCAN ? (REAL)(i + 1) / SCAN : t;
            for (int k = 0; k < 40; ++k) {
                const REAL m = l + (r - l) / 3, n = r - (r - l) / 3;
                if (gap_at(a, b, m) < gap_at(a, b, n)) r = n; else l = m;
            }
            t = (l + r) / 2;
            if (gap_at(a, b, t) > (REAL)DRIVE_SKIN) continue;
        }
        for (int k = 0; k < 24; ++k) {
            const REAL m = (clear + t) / 2;
            if (gap_at(a, b, m) > (REAL)DRIVE_SKIN) clear = m; else t = m;
        }
        return t;
    }
    return 2;
}

// Smallest gap up to `end`. Bodies too far apart to beat `known` within a tick are not sampled.
static REAL closest(const Car* a, const Car* b, REAL end, REAL known) {
    enum { N = 16 };
    REAL best = gap_at(a, b, end);
    int at = N;
    if (best - (REAL)2.5 * (REAL)DRIVE_DT * (a->v + b->v + (REAL)0.5) - 1 > known) return best;
    for (int i = 0; i < N; ++i) {
        const REAL g = gap_at(a, b, end * i / N);
        if (g < best) { best = g; at = i; }
    }
    REAL l = end * (at > 0 ? at - 1 : 0) / N, r = end * (at < N ? at + 1 : N) / N;
    for (int k = 0; k < 30; ++k) {
        const REAL m = l + (r - l) / 3, n = r - (r - l) / 3;
        if (gap_at(a, b, m) < gap_at(a, b, n)) r = n; else l = m;
    }
    return lo(best, gap_at(a, b, (l + r) / 2));
}

static int leaves_road(Pose rear, uint32_t lanes) {
    const Box b = box(rear);
    const REAL left = (REAL)DRIVE_LANE * (lanes - 1) + (REAL)DRIVE_EDGE;
    for (int i = 0; i < 4; ++i) if (b.y[i] < -(REAL)DRIVE_EDGE || b.y[i] > left) return 1;
    return 0;
}

static void band(const Car* c, REAL* x, REAL* y0, REAL* y1) {
    const Box b = box(pose(c));
    *x = (b.x[0] + b.x[2]) / 2;
    *y0 = lo(lo(b.y[0], b.y[1]), lo(b.y[2], b.y[3]));
    *y1 = hi(hi(b.y[0], b.y[1]), hi(b.y[2], b.y[3]));
}

static Ahead ahead(const World* w, uint32_t me, REAL y0, REAL y1) {
    REAL x, a, b, best = (REAL)1e9f;
    Ahead r = { 0 };
    uint32_t who = UINT32_MAX;
    band(&w->car[me], &x, &a, &b);
    for (uint32_t j = 0; j < w->n; ++j) {
        REAL ox;
        if (j == me) continue;
        band(&w->car[j], &ox, &a, &b);
        const REAL d = ox - x;
        const uint32_t id = w->car[j].id;
        if (a >= y1 || b <= y0 || d < 0 || (d == 0 && id > w->car[me].id)) continue;
        if (d < best || (d == best && id < who)) { best = d; who = id; r.v = w->car[j].v; r.y0 = a; r.y1 = b; }
    }
    r.gap = best - 2 * (REAL)DRIVE_HALF_LENGTH;
    return r;
}

static REAL follow(const Car* c, Ahead f) {
    const REAL wish = 2 + hi(0, c->v * c->headway + c->v * (c->v - f.v) / (2 * sqrt((REAL)6)));
    return within(2 * (1 - pow(c->v / c->v_des, 4) - pow(wish / hi(f.gap, (REAL)0.1), 2)), -8, 2);
}

static uint32_t scramble(uint32_t h) {
    h = (h ^ (h >> 16)) * 2246822507u;
    h = (h ^ (h >> 13)) * 3266489909u;
    return h ^ (h >> 16);
}
static REAL noise(const World* w, uint32_t id) {
    const uint32_t h = scramble(scramble(scramble(w->key0 ^ (id * 2654435769u)) + w->key1) ^ (w->tick * 668265263u));
    return (REAL)(h >> 8) / 8388608 - 1;
}

static REAL wheel_limit(REAL v) {
    return lo((REAL)DRIVE_MAX_STEER, atan((REAL)DRIVE_LATERAL * (REAL)DRIVE_WHEELBASE / hi(v * v, (REAL)1e-3f)));
}

static REAL react(const Car* e, Ahead f) {
    const REAL closing = hi(0, e->v - f.v), needed = closing * closing / (2 * hi(f.gap - (REAL)0.5, (REAL)0.05));
    return needed > 4 ? -8 : follow(e, f);
}

static void scripted(const World* w, REAL* accel, REAL* steer) {
    const Car* e = &w->car[0];
    REAL x, y0, y1;
    band(e, &x, &y0, &y1);
    const REAL y = (y0 + y1) / 2, drift = e->v * sin(e->yaw), pick = (y + 3 * drift) / (REAL)DRIVE_LANE + (REAL)0.5;
    const REAL lane = within(floor(pick), 0, w->lanes - 1), mid = lane * (REAL)DRIVE_LANE;
    REAL a = react(e, ahead(w, 0, mid - (REAL)1.1, mid + (REAL)1.1));
    const Ahead f = ahead(w, 0, y0 - (REAL)0.2, y1 + (REAL)0.2);
    // Solve side * t + 4.5 t^2 / 2 = need for the time to slide clear.
    const REAL sign = mid > y ? 1 : -1, side = sign * drift;
    const REAL need = (REAL)0.2 + (mid > y ? f.y1 - y0 : y1 - f.y0);
    const REAL slide = (-side + sqrt(hi(0, side * side + 2 * (REAL)4.5 * need))) / (REAL)4.5;
    const REAL arrive = hi(f.gap, 0) / hi(e->v - f.v, (REAL)0.1);
    if (slide >= arrive) a = lo(a, react(e, f));
    *accel = a < 0 ? a / 8 : a / 3;
    const REAL look = hi(6, e->v);
    const REAL wheel = atan(2 * (REAL)DRIVE_WHEELBASE * sin(atan2(mid - y, look) - e->yaw) / look);
    *steer = within(wheel / wheel_limit(e->v), -1, 1);
}

static World load(const DriveWorld* r) {
    World w = { .n = r->actors, .lanes = r->lanes, .tick = r->tick, .key0 = r->noise[0], .key1 = r->noise[1], .goal = r->goal_x };
    for (uint32_t i = 0; i < r->actors; ++i) {
        const DriveActor* a = &r->a[i];
        w.car[i] = (Car){ a->x, a->y, a->yaw, a->v, a->accel, a->steer, a->v_des, a->headway, { 0 }, a->id, a->kind, a->reaction, a->lane };
        for (uint32_t k = 0; k < DRIVE_QUEUE; ++k) w.car[i].pending[k] = a->pending[k];
    }
    return w;
}

static uint32_t tick(World* w, REAL long_u, REAL steer_u, REAL* used, REAL* clear, REAL* impact, uint32_t* hit) {
    const REAL dt = (REAL)DRIVE_DT;
    REAL accel[DRIVE_ACTORS], steer = 0;
    long_u = within(long_u, -1, 1); steer_u = within(steer_u, -1, 1);
    for (uint32_t i = 0; i < w->n; ++i) {
        Car* c = &w->car[i];
        accel[i] = 0;
        if (i == 0) {
            accel[0] = lo(long_u * (long_u < 0 ? 8 : 3), ((REAL)DRIVE_MAX_SPEED - c->v) / dt);
            const REAL goal = steer_u * wheel_limit(c->v);
            steer = c->steer + within(goal - c->steer, -(REAL)DRIVE_STEER_STEP, (REAL)DRIVE_STEER_STEP);
        } else if (c->kind != DRIVE_PARKED) {
            const REAL y = c->lane * (REAL)DRIVE_LANE;
            const REAL now = within(follow(c, ahead(w, i, y - (REAL)1.1, y + (REAL)1.1)) + (REAL)0.3 * noise(w, c->id), -8, 3);
            REAL queue[DRIVE_QUEUE + 1] = { 0 };
            for (uint32_t k = 0; k < c->reaction; ++k) queue[k] = c->pending[k];
            queue[c->reaction] = now;
            accel[i] = queue[0];
            for (uint32_t k = 0; k < c->reaction; ++k) c->pending[k] = queue[k + 1];
        }
    }
    for (uint32_t i = 0; i < w->n; ++i) w->car[i].accel = accel[i];
    w->car[0].steer = steer;

    REAL crash = 2, off = 2, goal = 2;
    uint32_t with = 0;
    for (uint32_t i = 1; i < w->n; ++i) {
        const REAL t = first_contact(&w->car[0], &w->car[i]);
        if (t <= 1 && (t < crash || (t == crash && w->car[i].id < with))) { crash = t; with = w->car[i].id; }
    }
    if (leaves_road(drive_for(&w->car[0], dt), w->lanes)) {
        REAL in = 0;
        off = 1;
        for (int k = 0; k < 24; ++k) {
            const REAL m = (in + off) / 2;
            if (leaves_road(drive_for(&w->car[0], m * dt), w->lanes)) off = m; else in = m;
        }
    }
    const REAL x0 = center(pose(&w->car[0])).x, x1 = center(drive_for(&w->car[0], dt)).x;
    if (x1 >= w->goal) goal = within((w->goal - x0) / hi(x1 - x0, (REAL)1e-6f), 0, 1);
    uint32_t event = DRIVE_LIVE;
    REAL frac = 1;
    if (goal <= 1) { event = DRIVE_GOAL; frac = goal; }
    if (off <= 1 && off <= goal) { event = DRIVE_OFFROAD; frac = off; }
    if (crash <= 1 && crash <= off && crash <= goal) { event = DRIVE_CRASH; frac = crash; }
    for (uint32_t i = 1; i < w->n && event != DRIVE_CRASH; ++i) *clear = lo(*clear, hi(0, closest(&w->car[0], &w->car[i], frac, *clear)));
    for (uint32_t i = 0; i < w->n; ++i) {
        const Pose p = drive_for(&w->car[i], frac * dt);
        w->car[i].x = p.x; w->car[i].y = p.y; w->car[i].yaw = p.yaw; w->car[i].v = p.v;
    }
    *used = frac * dt; *hit = 0; *impact = 0;
    const Pose e = pose(&w->car[0]);
    for (uint32_t i = 1; i < w->n; ++i) {
        const Pose p = pose(&w->car[i]);
        if (event == DRIVE_CRASH && w->car[i].id == with) {
            *hit = with; *clear = 0;
            *impact = hypot(e.v * cos(e.yaw) - p.v * cos(p.yaw), e.v * sin(e.yaw) - p.v * sin(p.yaw));
        }
    }
    ++w->tick;
    return event;
}

void drive_ref(const DriveWorld* root, DriveAction act, DriveConfig cfg, uint32_t horizon, RefResult* out, RefTrace* path) {
    World w = load(root);
    REAL time = 0, clear = DRIVE_CLEAR_MAX, impact = 0, effort = 0;
    uint32_t event = root->status, steps = 0, hit = 0;
    const Pose first = center(pose(&w.car[0]));
    for (uint32_t i = 1; i < w.n && event == DRIVE_LIVE; ++i)
        if (separation(pose(&w.car[0]), pose(&w.car[i])) <= (REAL)DRIVE_SKIN && (!hit || w.car[i].id < hit)) hit = w.car[i].id;
    if (hit) { event = DRIVE_CRASH; clear = 0; }
    if (path) path[0] = (RefTrace){ first.x, first.y, first.yaw, first.v };
    while (event == DRIVE_LIVE && steps < horizon) {
        const REAL was_accel = w.car[0].accel, was_steer = w.car[0].steer;
        REAL a = act.accel, s = act.steer, used;
        if (cfg.driver == DRIVE_SCRIPTED && steps >= cfg.hold) scripted(&w, &a, &s);
        event = tick(&w, a, s, &used, &clear, &impact, &hit);
        effort += fabs(w.car[0].accel - was_accel) + 20 * fabs(w.car[0].steer - was_steer);
        time += used;
        ++steps;
        const Pose p = center(pose(&w.car[0]));
        if (path) path[steps] = (RefTrace){ p.x, p.y, p.yaw, p.v };
    }
    const Pose p = center(pose(&w.car[0]));
    REAL score = p.x - first.x - 5 * hi(0, 1 - clear) - (REAL)0.05 * effort;
    if (event == DRIVE_GOAL) score += 10;
    if (event == DRIVE_CRASH || event == DRIVE_OFFROAD) score -= 100;
    *out = (RefResult){ event, steps, hit, time, p.x, p.y, p.yaw, p.v, clear, impact, effort, score };
}
