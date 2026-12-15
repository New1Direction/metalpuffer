#ifndef METALPUFFER_PHYSICS2D_H
#define METALPUFFER_PHYSICS2D_H

// ============================================================================
// metalpuffer Dual-Compiled 2D Rigid-Body & Fluid Physics Library
// Compiles identically in BOTH Apple Metal Shading Language (.metal) AND C11/C++!
//
// Zero dynamic allocations, deterministic IEEE-754 float32 math, register-friendly
// POD structs for 1-thread-per-env GPU simulation (millions of physics steps/sec)
// with exact CPU/GPU parity.
//
// Included in:
//   - Metal plugins (--env-metal):  #include "physics2d.h"
//   - C11 plugins   (--env-lib):    #include "../shaders/physics2d.h"
// ============================================================================

#ifdef __METAL_VERSION__
    #include <metal_stdlib>
    using namespace metal;
    #define P2_PTR    thread
    #define P2_INLINE static inline
    #define P2_SQRT(x)      sqrt(x)
    #define P2_FABS(x)      fabs(x)
    #define P2_FMIN(a, b)   fmin((a), (b))
    #define P2_FMAX(a, b)   fmax((a), (b))
    #define P2_CLAMP(x,l,h) clamp((x), (l), (h))
#else
    #include <math.h>
    #include <stdint.h>
    #define P2_PTR
    #define P2_INLINE static inline
    #define P2_SQRT(x)      sqrtf(x)
    #define P2_FABS(x)      fabsf(x)
    #define P2_FMIN(a, b)   ((a) < (b) ? (a) : (b))
    #define P2_FMAX(a, b)   ((a) > (b) ? (a) : (b))
    #define P2_CLAMP(x,l,h) ((x) < (l) ? (l) : ((x) > (h) ? (h) : (x)))
#endif

typedef struct {
    float x;
    float y;
} P2Vec2;

// 32-byte rigid circle body (inv_mass == 0.0f represents an immovable static body)
typedef struct {
    float x;
    float y;
    float vx;
    float vy;
    float inv_mass;
    float radius;
    float restitution;
    float friction;
} P2Body;

// 16-byte axis-aligned bounding box (obstacles, islands, platforms, walls)
typedef struct {
    float min_x;
    float min_y;
    float max_x;
    float max_y;
} P2Aabb;

// ---- 2D Vector Helpers ----

P2_INLINE P2Vec2 p2_v2(float x, float y) {
    P2Vec2 v;
    v.x = x;
    v.y = y;
    return v;
}

P2_INLINE P2Vec2 p2_add(P2Vec2 a, P2Vec2 b)       { return p2_v2(a.x + b.x, a.y + b.y); }
P2_INLINE P2Vec2 p2_sub(P2Vec2 a, P2Vec2 b)       { return p2_v2(a.x - b.x, a.y - b.y); }
P2_INLINE P2Vec2 p2_scale(P2Vec2 a, float s)      { return p2_v2(a.x * s,   a.y * s); }
P2_INLINE float  p2_dot(P2Vec2 a, P2Vec2 b)       { return a.x * b.x + a.y * b.y; }
P2_INLINE float  p2_cross(P2Vec2 a, P2Vec2 b)     { return a.x * b.y - a.y * b.x; }
P2_INLINE float  p2_len_sq(P2Vec2 a)              { return a.x * a.x + a.y * a.y; }
P2_INLINE float  p2_len(P2Vec2 a)                 { return P2_SQRT(a.x * a.x + a.y * a.y); }

P2_INLINE float p2_dist(float x0, float y0, float x1, float y1) {
    float dx = x1 - x0;
    float dy = y1 - y0;
    return P2_SQRT(dx * dx + dy * dy);
}

P2_INLINE P2Vec2 p2_norm(P2Vec2 a) {
    float len = p2_len(a);
    if (len < 1e-7f) return p2_v2(0.0f, 0.0f);
    float inv = 1.0f / len;
    return p2_v2(a.x * inv, a.y * inv);
}

P2_INLINE P2Vec2 p2_clamp_len(P2Vec2 a, float max_len) {
    float lsq = p2_len_sq(a);
    if (lsq > max_len * max_len && lsq > 1e-12f) {
        float s = max_len / P2_SQRT(lsq);
        return p2_v2(a.x * s, a.y * s);
    }
    return a;
}

// ---- Constructors ----

P2_INLINE P2Body p2_body_make(float x, float y, float mass, float radius, float restitution, float friction) {
    P2Body b;
    b.x           = x;
    b.y           = y;
    b.vx          = 0.0f;
    b.vy          = 0.0f;
    b.inv_mass    = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
    b.radius      = radius;
    b.restitution = restitution;
    b.friction    = friction;
    return b;
}

P2_INLINE P2Aabb p2_aabb_make(float min_x, float min_y, float max_x, float max_y) {
    P2Aabb box;
    box.min_x = min_x;
    box.min_y = min_y;
    box.max_x = max_x;
    box.max_y = max_y;
    return box;
}

// ---- Semi-Implicit Euler Integration + Damping ----

P2_INLINE void p2_integrate(P2_PTR P2Body* b, float fx, float fy, float dt, float linear_drag) {
    if (b->inv_mass <= 0.0f) return;
    b->vx += (fx * b->inv_mass) * dt;
    b->vy += (fy * b->inv_mass) * dt;
    float damp = P2_FMAX(0.0f, 1.0f - linear_drag * dt);
    b->vx *= damp;
    b->vy *= damp;
    b->x  += b->vx * dt;
    b->y  += b->vy * dt;
}

// ---- Hydrodynamic Fluid Current + Linear/Quadratic Drag ----
// Applies drag force F = (linear_drag + quad_drag * |v_cur - v|) * (v_cur - v)
P2_INLINE void p2_apply_fluid_current(P2_PTR P2Body* b, float cur_x, float cur_y,
                                      float linear_drag, float quad_drag, float dt) {
    if (b->inv_mass <= 0.0f) return;
    float rvx = cur_x - b->vx;
    float rvy = cur_y - b->vy;
    float spd = P2_SQRT(rvx * rvx + rvy * rvy);
    float k   = (linear_drag + quad_drag * spd) * b->inv_mass * dt;
    // Stability clamp so explicit drag cannot overshoot the fluid velocity
    if (k > 0.95f) k = 0.95f;
    b->vx += rvx * k;
    b->vy += rvy * k;
}

// ---- Damped Spring / Rope / Grab Joint Between Two Bodies ----
// tension_only != 0 -> behaves as a flexible rope/tow-line (only pulls when dist > rest_len)
// tension_only == 0 -> behaves as a rigid spring/grab link (resists both stretch & compression)
P2_INLINE void p2_apply_spring_joint(P2_PTR P2Body* a, P2_PTR P2Body* b,
                                     float rest_len, float stiffness, float damping,
                                     float max_force, float dt, int tension_only) {
    float inv_sum = a->inv_mass + b->inv_mass;
    if (inv_sum <= 0.0f) return;

    float dx = b->x - a->x;
    float dy = b->y - a->y;
    float dist = P2_SQRT(dx * dx + dy * dy);
    if (dist < 1e-6f) return;

    float stretch = dist - rest_len;
    if (tension_only != 0 && stretch <= 0.0f) return;

    float nx = dx / dist;
    float ny = dy / dist;
    float rel_vn = (b->vx - a->vx) * nx + (b->vy - a->vy) * ny;
    float force  = stiffness * stretch + damping * rel_vn;
    if (tension_only != 0 && force < 0.0f) force = 0.0f;
    if (max_force > 0.0f) force = P2_CLAMP(force, -max_force, max_force);

    float jx = force * nx * dt;
    float jy = force * ny * dt;
    a->vx += jx * a->inv_mass;
    a->vy += jy * a->inv_mass;
    b->vx -= jx * b->inv_mass;
    b->vy -= jy * b->inv_mass;
}

// ---- Rigid Circle-Circle Collision (Positional Split + Restitution + Coulomb Friction) ----

P2_INLINE int p2_collide_circle_circle(P2_PTR P2Body* a, P2_PTR P2Body* b) {
    float inv_sum = a->inv_mass + b->inv_mass;
    if (inv_sum <= 0.0f) return 0;

    float dx = b->x - a->x;
    float dy = b->y - a->y;
    float r_sum = a->radius + b->radius;
    float d2 = dx * dx + dy * dy;
    if (d2 >= r_sum * r_sum) return 0;

    float dist = P2_SQRT(d2);
    float nx = (dist > 1e-6f) ? (dx / dist) : 1.0f;
    float ny = (dist > 1e-6f) ? (dy / dist) : 0.0f;
    float pen = r_sum - dist;

    // Positional separation (100% projection weighted by inverse mass)
    float corr = pen / inv_sum;
    a->x -= nx * corr * a->inv_mass;
    a->y -= ny * corr * a->inv_mass;
    b->x += nx * corr * b->inv_mass;
    b->y += ny * corr * b->inv_mass;

    // Relative velocity along normal
    float rvx = b->vx - a->vx;
    float rvy = b->vy - a->vy;
    float vn  = rvx * nx + rvy * ny;
    if (vn >= 0.0f) return 1; // already separating

    float e  = P2_FMIN(a->restitution, b->restitution);
    float jn = -(1.0f + e) * vn / inv_sum;

    a->vx -= jn * nx * a->inv_mass;
    a->vy -= jn * ny * a->inv_mass;
    b->vx += jn * nx * b->inv_mass;
    b->vy += jn * ny * b->inv_mass;

    // Tangential Coulomb friction
    float tx = -ny;
    float ty =  nx;
    float vt = (b->vx - a->vx) * tx + (b->vy - a->vy) * ty;
    float mu = P2_SQRT(P2_FMAX(0.0f, a->friction * b->friction));
    float jt = P2_CLAMP(-vt / inv_sum, -mu * jn, mu * jn);

    a->vx -= jt * tx * a->inv_mass;
    a->vy -= jt * ty * a->inv_mass;
    b->vx += jt * tx * b->inv_mass;
    b->vy += jt * ty * b->inv_mass;
    return 1;
}

// ---- Rigid Circle-AABB Collision (Static Obstacle / Island / Platform) ----

P2_INLINE int p2_collide_circle_aabb(P2_PTR P2Body* b, P2Aabb box,
                                     float box_restitution, float box_friction) {
    if (b->inv_mass <= 0.0f) return 0;

    float cx = P2_CLAMP(b->x, box.min_x, box.max_x);
    float cy = P2_CLAMP(b->y, box.min_y, box.max_y);
    float dx = b->x - cx;
    float dy = b->y - cy;
    float d2 = dx * dx + dy * dy;

    float nx = 0.0f, ny = 0.0f, pen = 0.0f;
    if (d2 > 1e-12f) {
        if (d2 >= b->radius * b->radius) return 0;
        float dist = P2_SQRT(d2);
        nx  = dx / dist;
        ny  = dy / dist;
        pen = b->radius - dist;
    } else {
        // Circle center is inside the AABB: push out along shallowest axis
        float dl = b->x - box.min_x;
        float dr = box.max_x - b->x;
        float db = b->y - box.min_y;
        float dt = box.max_y - b->y;
        float m  = P2_FMIN(P2_FMIN(dl, dr), P2_FMIN(db, dt));
        if (m == dl)      { nx = -1.0f; ny =  0.0f; pen = dl + b->radius; }
        else if (m == dr) { nx =  1.0f; ny =  0.0f; pen = dr + b->radius; }
        else if (m == db) { nx =  0.0f; ny = -1.0f; pen = db + b->radius; }
        else              { nx =  0.0f; ny =  1.0f; pen = dt + b->radius; }
    }

    b->x += nx * pen;
    b->y += ny * pen;

    float vn = b->vx * nx + b->vy * ny;
    if (vn < 0.0f) {
        float e  = P2_FMIN(b->restitution, box_restitution);
        float jn = -(1.0f + e) * vn;
        b->vx += jn * nx;
        b->vy += jn * ny;

        float tx = -ny;
        float ty =  nx;
        float vt = b->vx * tx + b->vy * ty;
        float mu = P2_SQRT(P2_FMAX(0.0f, b->friction * box_friction));
        float jt = P2_CLAMP(-vt, -mu * jn, mu * jn);
        b->vx += jt * tx;
        b->vy += jt * ty;
    }
    return 1;
}

// ---- Arena Boundary Containment (returns bitmask: 1=L, 2=R, 4=B, 8=T) ----

P2_INLINE int p2_collide_arena_bounds(P2_PTR P2Body* b,
                                      float min_x, float min_y, float max_x, float max_y) {
    if (b->inv_mass <= 0.0f) return 0;
    int hit = 0;
    float r = b->radius;
    float e = b->restitution;
    float f = P2_CLAMP(1.0f - b->friction * 0.25f, 0.5f, 1.0f);
    if (b->x < min_x + r) {
        b->x = min_x + r;
        if (b->vx < 0.0f) { b->vx = -b->vx * e; b->vy *= f; }
        hit |= 1;
    } else if (b->x > max_x - r) {
        b->x = max_x - r;
        if (b->vx > 0.0f) { b->vx = -b->vx * e; b->vy *= f; }
        hit |= 2;
    }
    if (b->y < min_y + r) {
        b->y = min_y + r;
        if (b->vy < 0.0f) { b->vy = -b->vy * e; b->vx *= f; }
        hit |= 4;
    } else if (b->y > max_y - r) {
        b->y = max_y - r;
        if (b->vy > 0.0f) { b->vy = -b->vy * e; b->vx *= f; }
        hit |= 8;
    }
    return hit;
}

// ---- 2D Analytical Raycasts (Lidar / Rangefinder Sensors) ----
// Assumes (dx, dy) is a unit direction vector. Returns nearest hit distance in [0, max_dist], or max_dist on miss.

P2_INLINE float p2_raycast_circle(float ox, float oy, float dx, float dy, float max_dist,
                                  float cx, float cy, float radius) {
    float fx = ox - cx;
    float fy = oy - cy;
    float b  = fx * dx + fy * dy;
    float c  = (fx * fx + fy * fy) - radius * radius;
    if (c <= 0.0f) return 0.0f; // ray starts inside circle
    if (b > 0.0f)  return max_dist; // pointing away
    float disc = b * b - c;
    if (disc < 0.0f) return max_dist;
    float t = -b - P2_SQRT(disc);
    return (t >= 0.0f && t < max_dist) ? t : max_dist;
}

P2_INLINE float p2_raycast_aabb(float ox, float oy, float dx, float dy, float max_dist, P2Aabb box) {
    float tmin = 0.0f;
    float tmax = max_dist;

    if (P2_FABS(dx) < 1e-7f) {
        if (ox < box.min_x || ox > box.max_x) return max_dist;
    } else {
        float inv_d = 1.0f / dx;
        float t1 = (box.min_x - ox) * inv_d;
        float t2 = (box.max_x - ox) * inv_d;
        float lo = P2_FMIN(t1, t2);
        float hi = P2_FMAX(t1, t2);
        tmin = P2_FMAX(tmin, lo);
        tmax = P2_FMIN(tmax, hi);
    }

    if (P2_FABS(dy) < 1e-7f) {
        if (oy < box.min_y || oy > box.max_y) return max_dist;
    } else {
        float inv_d = 1.0f / dy;
        float t1 = (box.min_y - oy) * inv_d;
        float t2 = (box.max_y - oy) * inv_d;
        float lo = P2_FMIN(t1, t2);
        float hi = P2_FMAX(t1, t2);
        tmin = P2_FMAX(tmin, lo);
        tmax = P2_FMIN(tmax, hi);
    }

    if (tmax < tmin || tmax < 0.0f || tmin > max_dist) return max_dist;
    return tmin;
}

#endif // METALPUFFER_PHYSICS2D_H
