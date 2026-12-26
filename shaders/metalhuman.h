#ifndef METALPUFFER_METALHUMAN_H
#define METALPUFFER_METALHUMAN_H

// Stage 2. One free, torque-driven 70 kg human. Include common.h first.
#define X3_DOF 22
#define X3_BODIES 11
#define X3_CAPS 15
#define X3_CONTACTS 12
#include "xpbd3.h"

#define MH_ACT 16
#define MH_OBS 88
#define MH_DT 0.002f
#define MH_SUB 10
#define MH_TICKS 1000
#define MH_HALF 24
#define MH_WEIGHT (70.f * 9.81f)
#define MH_THIGH 0.411f
#define MH_SHANK 0.390f
#define MH_HIP 0.0965f
#define MH_ARM 0.259f
#define MH_SHOULDER 0.176f
#define MH_HEIGHT 1.708f
#define MH_HIP_TORQUE 170.f

// Side 0 is anatomical left, +Y. Each side has eight motor coordinates
// (hip yaw, roll, pitch, knee, ankle pitch, roll, shoulder, elbow).
XP_INLINE int mh_foot(int side) { return 3+5*side; }
XP_INLINE int mh_sole(int side) { return 5+6*side; }
XP_INLINE int mh_foot_of_cap(int cap) {
    if (cap == mh_sole(0) || cap == mh_sole(0)+1) return 0;
    if (cap == mh_sole(1) || cap == mh_sole(1)+1) return 1;
    return -1;
}

XP_INLINE void mh_model(XP_PTR X3Model& m) {
    x3init(m,true,0.8f);
    X3Vec x = x3unit(0), y = x3unit(1), z = x3unit(2);
    x3capsule(m,0,x3v(0,0,0.045f),y,0.087f,0.095f,8.f);
    x3capsule(m,0,x3v(0,0,0.298f),z,0.178f,0.126f,25.f);
    x3capsule(m,0,x3v(0,0,0.678f),z,0.055f,0.095f,5.2f);
    for (int i = 0; i < 2; ++i) {
        float side = i == 0 ? 1.f : -1.f;
        int thigh = x3link(m,0,side*MH_HIP*y);
        x3axis(m,z,-0.65f,0.65f,0.055f);
        x3axis(m,x,-0.65f,0.65f,0.070f);
        x3axis(m,y,-1.8f,0.85f,0.085f);
        x3capsule(m,thigh,-0.5f*MH_THIGH*z,z,0.156f,0.079f,7.8f);

        int shin = x3link(m,thigh,-MH_THIGH*z);
        x3axis(m,y,0.f,2.4f,0.070f);
        x3capsule(m,shin,-0.5f*MH_SHANK*z,z,0.149f,0.052f,3.5f);

        int foot = x3link(m,shin,-MH_SHANK*z);
        x3axis(m,y,-0.8f,0.9f,0.046f);
        x3axis(m,x,-0.48f,0.48f,0.040f);
        // Two parallel sole capsules give a finite lateral support area.
        for (int k = -1; k <= 1; k += 2)
            x3capsule(m,foot,x3v(0.041f,0.030f*float(k),-0.042f),x,0.096f,0.037f,0.55f);

        int arm = x3link(m,0,x3v(0,side*MH_SHOULDER,0.498f));
        x3axis(m,y,-1.8f,1.2f,0.035f);
        x3capsule(m,arm,-0.5f*MH_ARM*z,z,0.095f,0.043f,1.9f);
        int forearm = x3link(m,arm,-MH_ARM*z);
        x3axis(m,y,-2.3f,0.f,0.022f);
        x3capsule(m,forearm,x3v(0,0,-0.17f),z,0.137f,0.038f,1.6f);
    }
}

struct MhState {
    X3State body;
    Pcg32 rng;
    float residual[MH_ACT], load[2];
    int lead, tick, failure;
    float score;
};
struct MhPhase { float sine, cosine, start, mirror; int stance; };
struct MhTargets { float angle[MH_ACT]; };
struct MhAction { float a[MH_ACT]; };
struct MhObservation { float o[MH_OBS]; };

XP_INLINE float mh_clearance(XP_PTR const X3Model& m, XP_PTR const X3Motion& k, int i) {
    XP_PTR const X3Capsule& c = m.cap[i];
    XP_PTR const X3Frame& f = k.frame[c.body];
    return f.p.z + x3mul(f.rot,c.center).z - XP_FABS(x3mul(f.rot,c.axis).z)*c.halfLength - c.radius;
}
XP_INLINE float mh_lift(XP_PTR const X3Model& m, XP_PTR const X3Motion& k, int leg) {
    float a = mh_clearance(m,k,mh_sole(leg));
    float b = mh_clearance(m,k,mh_sole(leg)+1);
    return a < b ? a : b;
}
XP_INLINE float mh_noise(XP_PTR Pcg32& rng, float radius) {
    return radius * (2.f*pcg32_uniform(&rng)-1.f);
}

XP_INLINE void mh_reset(XP_PTR const X3Model& m, XP_PTR MhState& s, int lead) {
    s.body = X3State{};
    s.score = 0.f;
    s.tick = 0;
    s.failure = 0;
    s.lead = lead;
    s.body.rot = x3identity();
    for (int i = 0; i < 3; ++i)
        s.body.rot = x3rotate(s.body.rot,x3unit(i),mh_noise(s.rng,0.03f));
    for (int i = 0; i < m.n; ++i)
        s.body.v[i] = mh_noise(s.rng,i < 3 ? 0.08f : 0.1f);
    const float rest[8] = {0.f, -0.024f, -0.20f, 0.41f, -0.21f, 0.024f, 0.1f, -0.33f};
    for (int i = 0; i < MH_ACT; ++i) {
        int j = i%8;
        float sign = i >= 8 && (j == 1 || j == 5) ? -1.f : 1.f;
        s.body.q[6+i] = sign*rest[j]+mh_noise(s.rng,0.015f);
        s.residual[i] = 0.f;
    }
    s.load[0] = s.load[1] = 0.f;
    X3Motion k;
    x3forward(m,s.body,k);
    float low = 10.f;
    for (int i = 0; i < m.nc; ++i) {
        float h = mh_clearance(m,k,i);
        if (h < low) low = h;
    }
    s.body.pos.z = 0.002f-low;
}

// Reflect the entire observation and action pair every half stride. The
// policy always sees the intended stance leg first, including during falls.
XP_INLINE MhPhase mh_phase(XP_PTR const MhState& s) {
    MhPhase p;
    p.stance = s.lead ^ ((s.tick/MH_HALF)&1);
    p.mirror = p.stance == 0 ? 1.f : -1.f;
    p.start = x3clip(float(s.tick)/32.f,0.f,1.f);
    xp_sincos(float(s.tick%MH_HALF)*XP_PI/float(MH_HALF),&p.sine,&p.cosine);
    return p;
}
XP_INLINE float mh_sign(int joint, float mirror) {
    return (joint == 0 || joint == 1 || joint == 5) ? mirror : 1.f;
}

XP_INLINE void mh_observe(XP_PTR const X3Model& m, XP_PTR const MhState& s,
                          XP_PTR MhObservation& out) {
    MhPhase p = mh_phase(s);
    XP_PTR const X3State& b = s.body;
    XP_PTR float* o = out.o;
    o[0] = 5.f*(b.pos.z-0.85f);
    o[1] = b.rot.x.z;
    o[2] = p.mirror*b.rot.y.z;
    o[3] = b.rot.z.z;
    o[4] = b.rot.x.x;
    o[5] = p.mirror*b.rot.x.y;
    for (int j = 0; j < 6; ++j)
        o[6+j] = b.v[j]*((j == 1 || j == 3 || j == 5) ? p.mirror : 1.f);
    o[12] = p.sine;
    o[13] = p.cosine;
    o[14] = p.start;
    o[15] = p.mirror*b.pos.y;
    X3Motion k;
    x3forward(m,b,k);
    for (int i = 0; i < 2; ++i) {
        int side = p.stance^i;
        for (int j = 0; j < 8; ++j) {
            float sign = mh_sign(j,p.mirror);
            int a = 8*side+j, idx = 8*i+j;
            o[16+idx] = sign*b.q[6+a];
            o[32+idx] = sign*b.v[6+a]*0.1f;
            o[48+idx] = sign*s.residual[a];
        }
        XP_PTR const X3Frame& f = k.frame[mh_foot(side)];
        X3Vec r = f.p-b.pos;
        int base = 64+8*i;
        o[base] = r.x;
        o[base+1] = p.mirror*r.y;
        o[base+2] = r.z;
        o[base+3] = f.v.x;
        o[base+4] = p.mirror*f.v.y;
        o[base+5] = f.v.z;
        o[base+6] = mh_lift(m,k,side);
        o[base+7] = s.load[side];
    }
    // Fixed for this stage. No variation or generalization claim.
    o[80] = MH_HEIGHT;
    o[81] = MH_WEIGHT/981.f;
    o[82] = MH_THIGH;
    o[83] = MH_SHANK;
    o[84] = 2.f*MH_HIP;
    o[85] = MH_ARM;
    o[86] = 2.f*MH_SHOULDER;
    o[87] = MH_HIP_TORQUE/100.f;
    for (int j = 0; j < MH_OBS; ++j) o[j] = x3clip(o[j],-20.f,20.f);
}

// A symmetric stride prior specifies joint targets, never a base motion,
// force, foot constraint or correction to simulator state. The network
// supplies filtered joint-angle residuals. Zero residual is a control.
XP_INLINE void mh_targets(XP_PTR MhState& s, XP_PTR const MhAction& action,
                          XP_PTR MhTargets& target) {
    const float scale[8] = {0.16f,0.24f,0.34f,0.42f,0.30f,0.22f,0.40f,0.30f};
    MhPhase p = mh_phase(s);
    for (int i = 0; i < 2; ++i) {
        int side = p.stance^i;
        float dir = i == 0 ? 1.f : -1.f;
        float s2 = p.sine*p.sine;
        float bend = 0.38f+0.14f*s2+(i == 1 ? 0.47f*s2 : 0.f);
        float angle = -0.22f*dir*p.cosine*p.start;
        float roll = -0.024f*dir-0.035f*p.sine;
        float prior[8] = {0.f,roll,angle-0.49f*bend-0.045f,bend,
                          -angle-0.51f*bend,-roll,0.12f-1.1f*angle,-0.36f};
        for (int j = 0; j < 8; ++j) {
            int a = 8*side+j;
            float sign = mh_sign(j,p.mirror);
            float u = sign*x3clip(action.a[8*i+j],-1.f,1.f);
            s.residual[a] += 0.36f*(u-s.residual[a]);
            target.angle[a] = sign*prior[j]+scale[j]*s.residual[a];
        }
    }
}

XP_INLINE void mh_drive(XP_PTR const X3Model& m, XP_PTR const X3State& b,
                        XP_PTR const MhTargets& target, XP_PTR X3Drive& drive) {
    const float kp[8] = {210,520,620,620,430,350,115,75};
    const float kd[8] = {15,32,38,33,20,16,9,5};
    const float cap[8] = {65,125,MH_HIP_TORQUE,160,115,65,40,28};
    for (int i = 0; i < MH_ACT; ++i) {
        int j = 6+i, a = i%8;
        float q = x3clip(target.angle[i],m.joint[j].lo,m.joint[j].hi);
        drive.torque[j] = x3motor(b.q[j],b.v[j],q,kp[a],kd[a],cap[a]);
    }
}

enum MhFailure { MH_OK, MH_HEIGHT_FAIL, MH_TILT_FAIL, MH_NONFOOT, MH_INVALID };

XP_INLINE int mh_health(XP_PTR const X3State& b) {
    for (int i = 0; i < X3_DOF; ++i)
        if (!(XP_FABS(b.v[i]) < 1e6f && XP_FABS(b.q[i]) < 1e6f)) return MH_INVALID;
    if (!(x3dot(b.pos,b.pos) < 1e12f && x3dot(b.rot.x,b.rot.x) < 2.f &&
          x3dot(b.rot.y,b.rot.y) < 2.f && x3dot(b.rot.z,b.rot.z) < 2.f)) return MH_INVALID;
    if (b.pos.z < 0.60f || b.pos.z > 1.12f) return MH_HEIGHT_FAIL;
    if (b.rot.z.z < 0.7071067812f) return MH_TILT_FAIL;
    return MH_OK;
}
XP_INLINE int mh_contact(XP_PTR MhState& s, int cap, float impulse) {
    if (!(impulse >= 0.f)) return MH_INVALID;
    if (impulse == 0.f) return MH_OK;
    int side = mh_foot_of_cap(cap);
    if (side < 0) return MH_NONFOOT;
    s.load[side] += impulse/(MH_WEIGHT*MH_DT*float(MH_SUB));
    return MH_OK;
}
XP_INLINE void mh_advance(XP_PTR const X3Model& m, XP_PTR MhState& s,
                          XP_PTR const MhAction& action) {
    MhTargets target;
    mh_targets(s,action,target);
    s.load[0] = s.load[1] = 0.f;
    for (int sub = 0; sub < MH_SUB; ++sub) {
        X3Drive drive;
        X3Report report;
        mh_drive(m,s.body,target,drive);
        if (!x3step(m,s.body,drive,MH_DT,report)) { s.failure = MH_INVALID; break; }
        s.failure = mh_health(s.body);
        if (s.failure) break;
        for (int i = 0; i < m.nc; ++i) {
            s.failure = mh_contact(s,i,report.normal[i]);
            if (s.failure) break;
        }
        if (s.failure) break;
    }
    s.tick++;
}

XP_INLINE float mh_sq(float x) { return x*x; }
XP_INLINE float mh_exp(float x) {
#ifdef __METAL_VERSION__
    return exp(x);
#else
    return expf(x);
#endif
}

// Reward measured motion and load transfer. The acceptance test separately
// measures actual progress, alternate lifted feet and sustained support.
XP_INLINE float mh_reward(XP_PTR const X3Model& m, XP_PTR const MhState& s) {
    if (s.failure) return -1.f;
    XP_PTR const X3State& b = s.body;
    MhPhase p = mh_phase(s);
    int swing = 1-p.stance;
    X3Motion k;
    x3forward(m,b,k);
    float upright = mh_exp(-12.f*(1.f-b.rot.z.z) - 3.f*(1.f-b.rot.x.x)
                           -40.f*mh_sq(b.pos.z-0.835f));
    float velocity = mh_exp(-2.5f*mh_sq(b.v[0]-0.8f*p.start) - 4.f*mh_sq(b.v[1])
                            -2.f*mh_sq(b.v[2]));
    float contact = x3clip(s.load[p.stance]*2.f,0.f,1.f);
    float clearance = mh_lift(m,k,swing);
    float lift = mh_exp(-450.f*mh_sq(clearance-0.055f*mh_sq(p.sine)));
    float moving = x3clip(k.frame[mh_foot(swing)].v.x*0.6f,0.f,1.f);
    float support = mh_exp(-3.f*mh_sq(k.frame[mh_foot(p.stance)].v.x));
    float balance = 0.5f*mh_exp(-2.f*mh_sq(b.pos.y)) + 0.5f*mh_exp(-0.2f*mh_sq(b.v[5]));
    float effort = 0.f;
    for (int j = 0; j < MH_ACT; ++j) effort += mh_sq(s.residual[j]);
    return 0.10f*(0.4f + 0.8f*upright + 1.4f*velocity + 0.35f*balance
                  + 0.45f*contact + 0.45f*lift + 0.35f*moving*p.sine + 0.25f*support
                  - 0.022f*effort);
}
#endif
