#ifndef METALPUFFER_XPBD3_H
#define METALPUFFER_XPBD3_H

// Articulated capsules with a 3D floating base, shared by Metal and C++.
// Use reduced coordinates for the bilateral constraints (no anchor drift).
// Project the predicted displacement for joint stops and ground contacts,
// as in xpbd.h, using the entire articulated inverse mass at the contact.
#ifndef METALPUFFER_XPBD_H
#include "xpbd.h"
#endif

#ifdef __METAL_VERSION__
typedef float3 X3Vec;
#else
typedef float X3Vec __attribute__((ext_vector_type(3)));
#endif

// Sizes include the root body and its six degrees of freedom. Override to
// specialize scratch space at compile time. Model creation is single-threaded
// within a lane. A bad model or exhausted contact capacity fails the step.
#ifndef X3_DOF
#define X3_DOF 24
#endif
#ifndef X3_BODIES
#define X3_BODIES 18
#endif
#ifndef X3_CAPS
#define X3_CAPS 20
#endif
#ifndef X3_CONTACTS
#define X3_CONTACTS 12
#endif

XP_INLINE X3Vec x3v(float x, float y, float z) { return X3Vec{x, y, z}; }
XP_INLINE X3Vec x3unit(int i) {
    return x3v(i == 0 ? 1.f : 0.f, i == 1 ? 1.f : 0.f, i == 2 ? 1.f : 0.f);
}
XP_INLINE float x3dot(X3Vec a, X3Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
XP_INLINE X3Vec x3cross(X3Vec a, X3Vec b) {
    return x3v(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x);
}
XP_INLINE X3Vec x3norm(X3Vec v) { return v * (1.f/XP_SQRT(x3dot(v, v))); }
XP_INLINE float x3clip(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

struct X3Rot { X3Vec x, y, z; };
XP_INLINE X3Rot x3identity() { return X3Rot{x3unit(0), x3unit(1), x3unit(2)}; }
XP_INLINE X3Vec x3mul(X3Rot r, X3Vec v) { return v.x*r.x + v.y*r.y + v.z*r.z; }
XP_INLINE X3Vec x3turn(X3Vec x, X3Vec axis, float s, float c) {
    return c*x + s*x3cross(axis, x) + (1.f-c)*x3dot(axis,x)*axis;
}
XP_INLINE X3Rot x3rotate(X3Rot r, X3Vec axis, float angle) {
    float s, c;
    xp_sincos(angle, &s, &c);
    return X3Rot{x3turn(r.x,axis,s,c), x3turn(r.y,axis,s,c), x3turn(r.z,axis,s,c)};
}

// Anchors and capsule frames are body-local. Consecutive axes at an anchor
// are intrinsic rotations in declaration order. A link may have no axes.
struct X3Link { X3Vec anchor; int parent, first, end, tip; };
struct X3Hinge { X3Vec axis; float lo, hi, rotor; int parent; };
struct X3Capsule {
    X3Vec center, axis;
    float halfLength, radius, mass, axial, transverse;
    int body;
};
struct X3Model {
    X3Link link[X3_BODIES];
    X3Hinge joint[X3_DOF];
    X3Capsule cap[X3_CAPS];
    float mu, timeConstant, dampingRatio, impedance;
    int begin, n, nb, nc;
    bool invalid;
};
struct X3State {
    X3Vec pos;
    X3Rot rot;
    // v[0:3] and v[3:6] are world linear and angular velocities.
    // Joint velocities and angles share indices starting at 6.
    float q[X3_DOF], v[X3_DOF];
};
struct X3Drive { float torque[X3_DOF]; };

XP_INLINE void x3init(XP_PTR X3Model& m, bool floating, float friction) {
    m.begin = floating ? 0 : 6;
    m.n = 6;
    m.nb = 1;
    m.nc = 0;
    m.mu = friction;
    m.timeConstant = 0.004f;
    m.dampingRatio = 2.f;
    m.impedance = 0.99f;
    m.invalid = !(friction >= 0.f);
    m.link[0] = X3Link{x3v(0,0,0), -1, 6, 6, floating ? 5 : -1};
    for (int i = 0; i < 6; ++i) m.joint[i].parent = i - 1;
}
XP_INLINE int x3link(XP_PTR X3Model& m, int parent, X3Vec anchor) {
    if (m.nb >= X3_BODIES || parent < 0 || parent >= m.nb) {
        m.invalid = true;
        return 0;
    }
    int i = m.nb++;
    m.link[i] = X3Link{anchor, parent, m.n, m.n, m.link[parent].tip};
    return i;
}
XP_INLINE int x3axis(XP_PTR X3Model& m, X3Vec axis, float lo, float hi, float rotor) {
    if (m.nb < 2 || m.n >= X3_DOF || !(lo <= hi) || !(rotor >= 0.f) ||
        !(x3dot(axis,axis) >= 1e-12f)) {
        m.invalid = true;
        return 0;
    }
    XP_PTR X3Link& b = m.link[m.nb-1];
    int j = m.n++;
    m.joint[j] = X3Hinge{x3norm(axis), lo, hi, rotor, b.tip};
    b.end = m.n;
    b.tip = j;
    return j;
}
XP_INLINE void x3capsule(XP_PTR X3Model& m, int body, X3Vec center, X3Vec axis,
                         float halfLength, float radius, float mass) {
    if (m.nc >= X3_CAPS || body < 0 || body >= m.nb || !(halfLength >= 0.f) ||
        !(radius > 0.f) || !(mass > 0.f) || !(x3dot(axis,axis) >= 1e-12f)) {
        m.invalid = true;
        return;
    }
    // Keep the Walker2D shape convention. Resolve the uniform solid into
    // a cylinder and two hemispheres for its *two* principal inertias.
    XpShape sh = xp_capsule_shape(mass, halfLength, radius);
    float a = sh.half_len, r = sh.radius;
    float mc = mass * (2.f*a) / (2.f*a + 4.f*r/3.f);
    float ms = mass - mc;
    float axial = (0.5f*mc + 0.4f*ms)*r*r;
    float trans = mc*(a*a/3.f + r*r*0.25f) + ms*(0.4f*r*r + a*a + 0.75f*a*r);
    m.cap[m.nc++] = X3Capsule{center, x3norm(axis), a, r, mass, axial, trans, body};
}
XP_INLINE float x3motor(float q, float v, float target, float kp, float kd, float limit) {
    return x3clip(kp*(target-q) - kd*v, -limit, limit);
}

// Forward recursion. 'a' and 'alpha' carry gravity and velocity-product
// accelerations with generalized accelerations set to zero.
struct X3Frame { X3Rot rot; X3Vec p, v, w, a, alpha; };
struct X3Motion {
    X3Frame frame[X3_BODIES];
    X3Vec pivot[X3_DOF], axis[X3_DOF];
};
XP_INLINE void x3forward(XP_PTR const X3Model& m, XP_PTR const X3State& s,
                         XP_PTR X3Motion& k) {
    X3Vec zero = x3v(0,0,0);
    k.frame[0] = X3Frame{s.rot, s.pos, x3v(s.v[0],s.v[1],s.v[2]),
                         x3v(s.v[3],s.v[4],s.v[5]), x3v(0,0,9.81f), zero};
    for (int j = 0; j < 6; ++j) {
        k.pivot[j] = s.pos;
        k.axis[j] = j < 3 ? zero : x3unit(j-3);
    }
    for (int i = 1; i < m.nb; ++i) {
        X3Link b = m.link[i];
        X3Frame f = k.frame[b.parent];
        X3Vec r = x3mul(f.rot, b.anchor);
        X3Vec dv = x3cross(f.w, r);
        f.p += r;
        f.v += dv;
        f.a += x3cross(f.alpha, r) + x3cross(f.w, dv);
        for (int j = b.first; j < b.end; ++j) {
            X3Vec axis = x3mul(f.rot, m.joint[j].axis);
            k.axis[j] = axis;
            k.pivot[j] = f.p;
            f.rot = x3rotate(f.rot, axis, s.q[j]);
            X3Vec dw = s.v[j]*axis;
            f.alpha += x3cross(f.w, dw);
            f.w += dw;
        }
        k.frame[i] = f;
    }
}
XP_INLINE X3Vec x3jac(XP_PTR const X3Motion& k, int i, X3Vec p) {
    return i < 3 ? x3unit(i) : x3cross(k.axis[i], p-k.pivot[i]);
}
XP_INLINE X3Vec x3inertia(XP_PTR const X3Capsule& c, X3Vec axis, X3Vec w) {
    return c.transverse*w + (c.axial-c.transverse)*x3dot(axis,w)*axis;
}

// Sparse inverse mass. Only entries (i,ancestor(i)) can be nonzero.
// Eliminate leaves first so the two sides of a tree never cause fill.
struct X3Factor { float a[X3_DOF][X3_DOF]; };
XP_INLINE bool x3factor(XP_PTR const X3Model& m, XP_PTR const X3Motion& k,
                        XP_PTR X3Factor& f, XP_PTR float* force) {
    X3Vec jac[X3_DOF];
    for (int i = m.begin; i < m.n; ++i) {
        f.a[i][i] = i < 6 ? 0.f : m.joint[i].rotor;
        for (int j = m.joint[i].parent; j >= 0; j = m.joint[j].parent) f.a[i][j] = 0.f;
    }
    for (int b = 0; b < m.nc; ++b) {
        XP_PTR const X3Capsule& c = m.cap[b];
        XP_PTR const X3Frame& u = k.frame[c.body];
        X3Vec r = x3mul(u.rot, c.center), p = u.p + r, axis = x3mul(u.rot, c.axis);
        X3Vec ma = c.mass*(u.a + x3cross(u.alpha,r) + x3cross(u.w,x3cross(u.w,r)));
        X3Vec torque = x3inertia(c,axis,u.alpha) + x3cross(u.w, x3inertia(c,axis,u.w));
        int tip = m.link[c.body].tip;
        for (int i = tip; i >= 0; i = m.joint[i].parent) jac[i] = x3jac(k,i,p);
        for (int i = tip; i >= 0; i = m.joint[i].parent) {
            X3Vec iw = x3inertia(c,axis,k.axis[i]);
            X3Vec mv = c.mass*jac[i];
            force[i] -= x3dot(jac[i], ma) + x3dot(k.axis[i], torque);
            for (int j = i; j >= 0; j = m.joint[j].parent)
                f.a[i][j] += x3dot(mv, jac[j]) + x3dot(iw, k.axis[j]);
        }
    }
    // Store inverse diagonal D and off-diagonal entries of unit lower L,
    // M = L^T D L. Visit ancestors in descending index order.
    for (int i = m.n-1; i >= m.begin; --i) {
        if (!(f.a[i][i] > 1e-9f)) return false;
        float inv = 1.f/f.a[i][i];
        f.a[i][i] = inv;
        for (int j = m.joint[i].parent; j >= 0; j = m.joint[j].parent) {
            float l = inv*f.a[i][j];
            for (int t = j; t >= 0; t = m.joint[t].parent) f.a[j][t] -= l*f.a[i][t];
            f.a[i][j] = l;
        }
    }
    return true;
}

// Apply M^-1 to either the generalized force or three contact directions.
template <typename T>
XP_INLINE void x3solve(XP_PTR const X3Model& m, XP_PTR const X3Factor& f, XP_PTR T* x) {
    for (int i = m.n-1; i >= m.begin; --i) {
        for (int j = m.joint[i].parent; j >= 0; j = m.joint[j].parent)
            x[j] -= f.a[i][j]*x[i];
        x[i] *= f.a[i][i];
    }
    for (int i = m.begin; i < m.n; ++i)
        for (int j = m.joint[i].parent; j >= 0; j = m.joint[j].parent)
            x[i] -= f.a[i][j]*x[j];
}

// Solve a regularized contact QP in impulse units. With pre-step v0,
// unconstrained v* and K = J M^-1 J^T, the local objective is
//  1/2 p^T (K + R) p + p^T (J(v* - v0) - dt*aref)
// subject to ||p.xy|| <= mu * p.z, p.z >= 0. Unlike independent normal
// and slip projections, this includes the normal response to fast slip.
// See the MuJoCo computation chapter, "Constraint model".
struct X3Contact {
    X3Vec jac[X3_DOF], response[X3_DOF], impulse, bias;
    float regularizer, step;
    int tip, cap;
};
XP_INLINE bool x3contacts(XP_PTR const X3Model& m, XP_PTR const X3Motion& k,
                          XP_PTR const X3Factor& f, XP_PTR const X3State& s,
                          float dt, XP_PTR X3Contact* out, XP_PTR int& count) {
    count = 0;
    // Constant impedance. Time constant >= two substeps for explicit Euler.
    float tc = m.timeConstant < 2.f*dt ? 2.f*dt : m.timeConstant;
    float damping = 2.f/(tc*m.impedance);
    float spring = 1.f/(tc*tc*m.dampingRatio*m.dampingRatio*m.impedance);
    for (int b = 0; b < m.nc; ++b) {
        XP_PTR const X3Capsule& c = m.cap[b];
        XP_PTR const X3Frame& u = k.frame[c.body];
        int tip = m.link[c.body].tip;
        if (tip < 0) continue;
        X3Vec p = u.p + x3mul(u.rot, c.center) - x3v(0,0,c.radius);
        X3Vec r = c.halfLength*x3mul(u.rot, c.axis);
        // Always visit the deepest end first. At exact tangency choose one
        // canonical support point (independent of capsule axis sign). Only
        // add a second point if it actually penetrates the plane.
        if (r.z > 0.f || (r.z == 0.f && (r.x < 0.f || (r.x == 0.f && r.y < 0.f)))) r = -r;
        if (p.z+r.z > 0.f) continue;
        for (int side = 1; side >= -1; side -= 2) {
            X3Vec point = p + (float)side*r;
            float gap = point.z;
            if (side < 0 && (c.halfLength == 0.f || gap >= 0.f)) break;
            if (count == X3_CONTACTS) return false;
            point.z *= 0.5f; // midway between the two surfaces
            XP_PTR X3Contact& a = out[count++];
            a.tip = tip;
            a.cap = b;
            a.impulse = x3v(0,0,0);
            a.regularizer = (1.f-m.impedance)/(m.impedance*c.mass);
            X3Vec before = x3v(0,0,0);
            for (int j = m.begin; j < m.n; ++j) a.response[j] = x3v(0,0,0);
            for (int j = tip; j >= 0; j = m.joint[j].parent) {
                a.response[j] = a.jac[j] = x3jac(k,j,point);
                before += a.jac[j]*s.v[j];
            }
            a.bias = (dt*damping-1.f)*before + x3v(0,0,dt*spring*gap);
            x3solve(m, f, a.response);
            X3Vec diag = x3v(0,0,0), off = x3v(0,0,0);
            for (int j = tip; j >= 0; j = m.joint[j].parent) {
                X3Vec v = a.jac[j], w = a.response[j];
                diag += v*w;
                off += x3v(v.x*w.y,v.x*w.z,v.y*w.z);
            }
            // Symmetric K. Bound its spectral norm by the max row sum.
            float sx = diag.x + XP_FABS(off.x) + XP_FABS(off.y);
            float sy = diag.y + XP_FABS(off.x) + XP_FABS(off.z);
            float sz = diag.z + XP_FABS(off.y) + XP_FABS(off.z);
            float largest = sx > sy ? sx : sy;
            a.step = 1.f/(a.regularizer + (largest > sz ? largest : sz));
        }
    }
    return true;
}

XP_INLINE X3Vec x3cone(X3Vec p, float mu) {
    float t = XP_SQRT(p.x*p.x+p.y*p.y);
    if (t <= mu*p.z) return p;
    if (p.z + mu*t <= 0.f) return x3v(0,0,0);
    float normal = (p.z+mu*t)/(1.f+mu*mu);
    float scale = mu*normal/t;
    return x3v(scale*p.x,scale*p.y,normal);
}

XP_INLINE void x3project(XP_PTR const X3Model& m, XP_PTR X3Contact& a, XP_PTR float* v) {
    X3Vec gradient = a.bias + a.regularizer*a.impulse;
    for (int j = a.tip; j >= 0; j = m.joint[j].parent) gradient += a.jac[j]*v[j];
    X3Vec next = x3cone(a.impulse-a.step*gradient,m.mu);
    X3Vec change = next-a.impulse;
    a.impulse = next;
    for (int j = m.begin; j < m.n; ++j) v[j] += x3dot(change,a.response[j]);
}

XP_INLINE void x3limits(XP_PTR const X3Model& m, XP_PTR const X3Factor& f,
                        XP_PTR X3State& s, float dt) {
    for (int i = 6; i < m.n; ++i) {
        float q = s.q[i] + dt*s.v[i];
        float err = x3clip(q,m.joint[i].lo,m.joint[i].hi)-q;
        if (err == 0.f) continue;
        float response[X3_DOF];
        for (int j = m.begin; j < m.n; ++j) response[j] = 0.f;
        response[i] = 1.f;
        x3solve(m, f, response);
        float impulse = err/(dt*response[i]);
        for (int j = m.begin; j < m.n; ++j) s.v[j] += impulse*response[j];
    }
}

// normal[b] is the accumulated positive normal impulse on capsule b in Ns.
struct X3Report { float normal[X3_CAPS]; };
XP_INLINE bool x3step(XP_PTR const X3Model& m, XP_PTR X3State& s, XP_PTR const X3Drive& drive,
                      float dt, XP_PTR X3Report& report) {
    if (m.invalid || !(dt > 0.f) || !(m.impedance > 0.f && m.impedance < 1.f) ||
        !(m.timeConstant > 0.f && m.dampingRatio > 0.f)) return false;
    // xp_sincos reduces the angle by repeated subtraction. Reject corrupt
    // states before range reduction can stall a GPU lane.
    for (int i = 6; i < m.n; ++i)
        if (!(XP_FABS(s.q[i]) < 1024.f)) return false;
    X3Motion k;
    x3forward(m,s,k);
    X3Factor f;
    float acc[X3_DOF];
    for (int i = m.begin; i < m.n; ++i) acc[i] = i < 6 ? 0.f : drive.torque[i];
    if (!x3factor(m,k,f,acc)) return false;
    x3solve(m,f,acc);

    X3Contact contacts[X3_CONTACTS];
    int count;
    if (!x3contacts(m,k,f,s,dt,contacts,count)) return false;
    for (int i = m.begin; i < m.n; ++i) s.v[i] += dt*acc[i];
    for (int pass = 0; pass < (count ? 20 : 2); ++pass) {
        for (int i = 0; i < count; ++i) x3project(m,contacts[i],s.v);
        x3limits(m,f,s,dt);
    }
    for (int b = 0; b < m.nc; ++b) report.normal[b] = 0.f;
    for (int i = 0; i < count; ++i) report.normal[contacts[i].cap] += contacts[i].impulse.z;
    for (int i = m.begin; i < m.n; ++i)
        if (!(XP_FABS(s.v[i])*dt < XP_PI)) return false;
    if (m.begin == 0) {
        s.pos += dt*x3v(s.v[0],s.v[1],s.v[2]);
        X3Vec w = x3v(s.v[3],s.v[4],s.v[5]);
        float mag = XP_SQRT(x3dot(w,w));
        if (mag > 1e-10f) {
            s.rot = x3rotate(s.rot, w/mag, dt*mag);
            s.rot.x = x3norm(s.rot.x);
            s.rot.z = x3norm(x3cross(s.rot.x,s.rot.y));
            s.rot.y = x3cross(s.rot.z,s.rot.x);
        }
    }
    for (int i = 6; i < m.n; ++i)
        s.q[i] = x3clip(s.q[i]+dt*s.v[i],m.joint[i].lo,m.joint[i].hi);
    return true;
}
#endif // METALPUFFER_XPBD3_H
