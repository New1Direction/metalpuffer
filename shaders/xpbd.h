#ifndef METALPUFFER_XPBD_H
#define METALPUFFER_XPBD_H

// ============================================================================
// metalpuffer Dual-Compiled 2D Articulated Rigid-Body XPBD Library
// (Extended Position-Based Dynamics, Mueller et al. 2020 "Detailed Rigid Body Simulation with XPBD")
//
// Compiles identically in Apple Metal Shading Language (.metal) AND C11/C++:
//   - Capsule rigid bodies with orientation stored as a unit complex number (c, s)
//     (no sin/cos/atan2 from libm in the hot path -> CPU/GPU bit-parity friendly)
//   - Rigid hinge joints, joint angle limits, joint torques + joint damping
//   - Ground contact with positional static/dynamic Coulomb friction
//   - Substepped integration: 1 constraint iteration per substep (XPBD's stability trick)
//
// Usage:
//   Metal (--env-metal): #include "xpbd.h"
//   C11  (--env-lib):    #include "../shaders/xpbd.h"
// ============================================================================

#ifdef __METAL_VERSION__
    #include <metal_stdlib>
    using namespace metal;
    #define XP_PTR    thread
    #define XP_INLINE static inline
    #define XP_SQRT(x)      sqrt(x)
    #define XP_FABS(x)      fabs(x)
#else
    #include <math.h>
    #include <stdint.h>
    #define XP_PTR
    #define XP_INLINE static inline
    #define XP_SQRT(x)      sqrtf(x)
    #define XP_FABS(x)      fabsf(x)
#endif

#define XP_PI 3.14159265358979f

// Dynamic state of one capsule body (44 bytes). (c, s) = unit axis direction.
typedef struct {
    float x, y;     // center of mass
    float vx, vy;   // linear velocity
    float c, s;     // orientation as unit complex number (axis direction)
    float w;        // angular velocity (rad/s, CCW positive)
    float px, py;   // position at start of substep
    float pc, ps;   // orientation at start of substep
} XpBody;

// Static shape / inertia of one capsule body.
typedef struct {
    float inv_m;    // 1 / mass
    float inv_i;    // 1 / moment of inertia about COM
    float half_len; // half segment length along the axis
    float radius;   // capsule radius
} XpShape;

// ---- Polynomial trig (identical arithmetic on CPU and GPU) ----

// sin/cos for |a| <= ~2*pi via range reduction to [-pi, pi] + degree-11/10 Taylor.
XP_INLINE void xp_sincos(float a, XP_PTR float* s_out, XP_PTR float* c_out) {
    while (a >  XP_PI) a -= 2.0f * XP_PI;
    while (a < -XP_PI) a += 2.0f * XP_PI;
    float a2 = a * a;
    float s = a * (1.0f - a2 / 6.0f * (1.0f - a2 / 20.0f * (1.0f - a2 / 42.0f * (1.0f - a2 / 72.0f * (1.0f - a2 / 110.0f)))));
    float c = 1.0f - a2 / 2.0f * (1.0f - a2 / 12.0f * (1.0f - a2 / 30.0f * (1.0f - a2 / 56.0f * (1.0f - a2 / 90.0f))));
    float n = XP_SQRT(s * s + c * c);
    *s_out = s / n;
    *c_out = c / n;
}

// atan2 with ~1e-5 rad max error (octant reduction + odd minimax polynomial).
XP_INLINE float xp_atan2(float y, float x) {
    float ax = XP_FABS(x), ay = XP_FABS(y);
    float mx = (ax > ay) ? ax : ay;
    float mn = (ax > ay) ? ay : ax;
    if (mx < 1e-20f) return 0.0f;
    float t  = mn / mx;
    float t2 = t * t;
    float r  = t * (0.99997726f + t2 * (-0.33262347f + t2 * (0.19354346f + t2 * (-0.11643287f + t2 * (0.05265332f - t2 * 0.01172120f)))));
    if (ay > ax) r = 0.5f * XP_PI - r;
    if (x < 0.0f) r = XP_PI - r;
    if (y < 0.0f) r = -r;
    return r;
}

// ---- Rotation helpers ----

XP_INLINE void xp_renorm(XP_PTR XpBody* b) {
    float n = XP_SQRT(b->c * b->c + b->s * b->s);
    b->c /= n;
    b->s /= n;
}

// Rotate body orientation by a small angle d (first-order + renormalize, like XPBD quaternion update).
XP_INLINE void xp_rotate(XP_PTR XpBody* b, float d) {
    float c = b->c - d * b->s;
    float s = b->s + d * b->c;
    b->c = c;
    b->s = s;
    xp_renorm(b);
}

XP_INLINE float xp_angle(XP_PTR const XpBody* b) { return xp_atan2(b->s, b->c); }

// World offset of a point at scalar coordinate `a` along the body axis.
XP_INLINE float xp_rx(XP_PTR const XpBody* b, float a) { return a * b->c; }
XP_INLINE float xp_ry(XP_PTR const XpBody* b, float a) { return a * b->s; }

XP_INLINE XpBody xp_body_make(float x, float y, float angle) {
    XpBody b;
    b.x = x; b.y = y; b.vx = 0.0f; b.vy = 0.0f; b.w = 0.0f;
    xp_sincos(angle, &b.s, &b.c);
    b.px = x; b.py = y; b.pc = b.c; b.ps = b.s;
    return b;
}

XP_INLINE XpShape xp_capsule_shape(float mass, float half_len, float radius) {
    XpShape sh;
    float L = 2.0f * half_len;
    float inertia = mass * (L * L / 12.0f + radius * radius * 0.5f);
    sh.inv_m    = (mass > 0.0f) ? 1.0f / mass : 0.0f;
    sh.inv_i    = (inertia > 0.0f) ? 1.0f / inertia : 0.0f;
    sh.half_len = half_len;
    sh.radius   = radius;
    return sh;
}

// ---- Substep phases ----

// 1. Explicit velocity integration (gravity + external force/torque), then position/orientation prediction.
XP_INLINE void xp_integrate(XP_PTR XpBody* b, XpShape sh, float fx, float fy, float torque,
                            float gx, float gy, float lin_damp, float ang_damp, float h) {
    b->px = b->x; b->py = b->y; b->pc = b->c; b->ps = b->s;
    if (sh.inv_m <= 0.0f) return;
    b->vx += h * (gx + fx * sh.inv_m);
    b->vy += h * (gy + fy * sh.inv_m);
    b->w  += h * torque * sh.inv_i;
    float ld = 1.0f - lin_damp * h;
    float ad = 1.0f - ang_damp * h;
    b->vx *= (ld > 0.0f) ? ld : 0.0f;
    b->vy *= (ld > 0.0f) ? ld : 0.0f;
    b->w  *= (ad > 0.0f) ? ad : 0.0f;
    b->x  += h * b->vx;
    b->y  += h * b->vy;
    xp_rotate(b, h * b->w);
}

// Apply a positional correction impulse (px, py) at world offset (rx, ry) from the COM.
XP_INLINE void xp_apply_pos(XP_PTR XpBody* b, XpShape sh, float px, float py, float rx, float ry, float sign) {
    b->x += sign * px * sh.inv_m;
    b->y += sign * py * sh.inv_m;
    xp_rotate(b, sign * sh.inv_i * (rx * py - ry * px));
}

// 2a. Rigid hinge: point at axis-coordinate la on body a coincides with point at lb on body b.
XP_INLINE void xp_solve_hinge(XP_PTR XpBody* a, XpShape sa, float la,
                              XP_PTR XpBody* b, XpShape sb, float lb) {
    float rax = xp_rx(a, la), ray = xp_ry(a, la);
    float rbx = xp_rx(b, lb), rby = xp_ry(b, lb);
    float dx = (b->x + rbx) - (a->x + rax);
    float dy = (b->y + rby) - (a->y + ray);
    float C  = XP_SQRT(dx * dx + dy * dy);
    if (C < 1e-7f) return;
    float nx = dx / C, ny = dy / C;
    float cra = rax * ny - ray * nx;
    float crb = rbx * ny - rby * nx;
    float wsum = sa.inv_m + sa.inv_i * cra * cra + sb.inv_m + sb.inv_i * crb * crb;
    if (wsum <= 0.0f) return;
    float lam = C / wsum;
    xp_apply_pos(a, sa, lam * nx, lam * ny, rax, ray,  1.0f);
    xp_apply_pos(b, sb, lam * nx, lam * ny, rbx, rby, -1.0f);
}

// Joint angle of child b relative to parent a, minus the rest offset (rest_c, rest_s). Range (-pi, pi].
XP_INLINE float xp_joint_angle(XP_PTR const XpBody* a, XP_PTR const XpBody* b, float rest_c, float rest_s) {
    // rel = conj(a) * b * conj(rest)
    float rc = a->c * b->c + a->s * b->s;
    float rs = a->c * b->s - a->s * b->c;
    float qc = rc * rest_c + rs * rest_s;
    float qs = rs * rest_c - rc * rest_s;
    return xp_atan2(qs, qc);
}

// Relative angular velocity of a joint (child minus parent).
XP_INLINE float xp_joint_vel(XP_PTR const XpBody* a, XP_PTR const XpBody* b) { return b->w - a->w; }

// 2b. Hard joint angle limit [lo, hi] (radians). Returns the post-correction joint angle.
XP_INLINE float xp_solve_angle_limit(XP_PTR XpBody* a, XpShape sa, XP_PTR XpBody* b, XpShape sb,
                                     float rest_c, float rest_s, float lo, float hi) {
    float q = xp_joint_angle(a, b, rest_c, rest_s);
    float C = 0.0f;
    if (q < lo) C = q - lo;
    else if (q > hi) C = q - hi;
    if (C == 0.0f) return q;
    float wsum = sa.inv_i + sb.inv_i;
    if (wsum <= 0.0f) return q;
    float d = -C / wsum;
    xp_rotate(a, -sa.inv_i * d);
    xp_rotate(b,  sb.inv_i * d);
    return q + d * wsum;
}

// 2c. Ground contact (plane y = ground_y) for the capsule end-sphere at axis coordinate `la`,
//     with positional Coulomb friction (static if within the cone, dynamic-clamped otherwise).
//     Returns 1 if in contact.
XP_INLINE int xp_solve_ground(XP_PTR XpBody* b, XpShape sh, float la, float ground_y, float mu) {
    if (sh.inv_m <= 0.0f) return 0;
    float rx = xp_rx(b, la), ry = xp_ry(b, la);
    float pen = sh.radius - ((b->y + ry) - ground_y);
    if (pen <= 0.0f) return 0;

    // Normal (0, 1)
    float crn = rx;                     // r x n with n = (0, 1)
    float wn  = sh.inv_m + sh.inv_i * crn * crn;
    float lam_n = pen / wn;
    xp_apply_pos(b, sh, 0.0f, lam_n, rx, ry, 1.0f);

    // Depenetration guard: penetration that already existed at the START of the substep must be
    // resolved positionally WITHOUT turning into launch velocity (shift the substep's start pose).
    float pen0 = sh.radius - ((b->py + la * b->ps) - ground_y);
    if (pen0 > 0.0f) {
        float lin = lam_n * sh.inv_m;
        b->py += (pen0 < lin) ? pen0 : lin;
    }

    // Tangential slip of the contact point since the start of the substep
    rx = xp_rx(b, la); ry = xp_ry(b, la);
    float prx = la * b->pc;
    float cur_x  = b->x + rx;
    float prev_x = b->px + prx;
    float slip = cur_x - prev_x;
    float crt = -ry;                    // r x t with t = (1, 0)
    float wt  = sh.inv_m + sh.inv_i * crt * crt;
    float lam_t = -slip / wt;
    float lim = mu * lam_n;
    if (lam_t >  lim) lam_t =  lim;
    if (lam_t < -lim) lam_t = -lim;
    xp_apply_pos(b, sh, lam_t, 0.0f, rx, ry, 1.0f);
    return 1;
}

// 3. Velocity update from position/orientation change over the substep.
XP_INLINE void xp_update_velocity(XP_PTR XpBody* b, float h) {
    float inv_h = 1.0f / h;
    b->vx = (b->x - b->px) * inv_h;
    b->vy = (b->y - b->py) * inv_h;
    float dc = b->pc * b->c + b->ps * b->s;
    float ds = b->pc * b->s - b->ps * b->c;
    b->w = xp_atan2(ds, dc) * inv_h;
}

#ifdef XP_ENABLE_SELFTEST
// Single-source CPU/GPU parity scenario: 3-link torque-driven chain (torso + thigh + shin)
// with hinges, joint limits, joint damping and frictional ground contact for `steps` substeps.
// Writes 12 floats: final (x, y, c, s) of the 3 bodies.
XP_INLINE void xp_selftest_chain(float f, int steps, XP_PTR float* out) {
    XpShape st = xp_capsule_shape(3.5f, 0.20f, 0.05f);
    XpShape sl = xp_capsule_shape(3.9f, 0.225f, 0.05f);
    XpShape sn = xp_capsule_shape(2.7f, 0.25f, 0.04f);
    float a0 = 0.5f * XP_PI + 0.15f * f, a1 = 0.5f * XP_PI - 0.2f, a2 = 0.5f * XP_PI + 0.1f;
    XpBody t = xp_body_make(0.0f, 1.35f + 0.1f * f, a0);
    float hx = t.x - st.half_len * t.c, hy = t.y - st.half_len * t.s;
    XpBody l = xp_body_make(0.0f, 0.0f, a1);
    l.x = hx - sl.half_len * l.c; l.y = hy - sl.half_len * l.s;
    float kx = hx - 2.0f * sl.half_len * l.c, ky = hy - 2.0f * sl.half_len * l.s;
    XpBody n = xp_body_make(0.0f, 0.0f, a2);
    n.x = kx - sn.half_len * n.c; n.y = ky - sn.half_len * n.s;
    const float h = 0.002f;
    for (int i = 0; i < steps; ++i) {
        float tau_hip  = 30.0f * ((i / 50) % 2 == 0 ? 1.0f : -1.0f) * (0.5f + f);
        float tau_knee = -20.0f * ((i / 70) % 2 == 0 ? 1.0f : -1.0f);
        float d_hip  = -0.1f * xp_joint_vel(&t, &l);
        float d_knee = -0.1f * xp_joint_vel(&l, &n);
        xp_integrate(&t, st, 0.0f, 0.0f, -(tau_hip + d_hip),           0.0f, -9.81f, 0.0f, 0.0f, h);
        xp_integrate(&l, sl, 0.0f, 0.0f, (tau_hip + d_hip) - (tau_knee + d_knee), 0.0f, -9.81f, 0.0f, 0.0f, h);
        xp_integrate(&n, sn, 0.0f, 0.0f, (tau_knee + d_knee),          0.0f, -9.81f, 0.0f, 0.0f, h);
        xp_solve_hinge(&t, st, -st.half_len, &l, sl,  sl.half_len);
        xp_solve_hinge(&l, sl, -sl.half_len, &n, sn,  sn.half_len);
        xp_solve_angle_limit(&t, st, &l, sl, 1.0f, 0.0f, -1.0f, 1.7f);
        xp_solve_angle_limit(&l, sl, &n, sn, 1.0f, 0.0f, -2.6f, 0.0f);
        xp_solve_ground(&t, st,  st.half_len, 0.0f, 0.9f);
        xp_solve_ground(&t, st, -st.half_len, 0.0f, 0.9f);
        xp_solve_ground(&l, sl, -sl.half_len, 0.0f, 0.9f);
        xp_solve_ground(&n, sn, -sn.half_len, 0.0f, 0.9f);
        xp_update_velocity(&t, h);
        xp_update_velocity(&l, h);
        xp_update_velocity(&n, h);
    }
    out[0] = t.x; out[1] = t.y; out[2]  = t.c; out[3]  = t.s;
    out[4] = l.x; out[5] = l.y; out[6]  = l.c; out[7]  = l.s;
    out[8] = n.x; out[9] = n.y; out[10] = n.c; out[11] = n.s;
}
#endif

#endif // METALPUFFER_XPBD_H
