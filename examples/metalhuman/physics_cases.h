// The test cases are compiled into both the host and device runners.
#include "xpbd3.h"
#define MH_DROP 0
#define MH_SWING 1
#define MH_SLIDE 2
#define MH_MOTOR 3
#define MH_CASES 4
#define MH_SAMPLES 1000
#define MH_DT 0.002f

struct Sample {
    float x, y, z, vx, vy, vz;
    float q[3], dq[3];
    float normal;
    int ok;
};

XP_INLINE int steps(int id) {
    return id == MH_DROP ? 500 : id == MH_SWING ? 1000 : id == MH_SLIDE ? 300 : 750;
}

#ifdef __METAL_VERSION__
#define OUT_PTR device
#else
#define OUT_PTR
#endif

XP_INLINE void simulate(int id, OUT_PTR Sample* out) {
    X3State s = {};
    X3Drive d = {};
    X3Model m;
    bool pinned = id == MH_SWING || id == MH_MOTOR;
    x3init(m, !pinned, 0.55f);
    s.rot = x3identity();
    if (!pinned) {
        bool slide = id == MH_SLIDE;
        s.pos.z = slide ? 0.05f : 1.25f;
        s.v[0] = slide ? 1.6f : 0.f;
        s.v[1] = slide ? 1.2f : 0.f;
        x3capsule(m,0,x3v(0,0,0),x3v(0.8f,0.6f,0),slide ? 0.22f : 0.23f,
                  slide ? 0.05f : 0.075f,3.f);
    } else {
        s.pos.z = 1.2f;
        int link = x3link(m,0,x3v(0,0,0));
        if (id == MH_SWING) {
            x3axis(m,x3v(0.6f,0.8f,0),-XP_PI,XP_PI,0.f);
            s.q[6] = 0.9f;
        } else {
            x3axis(m,x3unit(0),-0.35f,0.35f,0.04f);
            x3axis(m,x3unit(1),-0.6f,0.6f,0.04f);
            x3axis(m,x3unit(2),-0.6f,0.6f,0.04f);
        }
        x3capsule(m,link,x3v(0,0,-0.36f),x3unit(2),0.36f,0.05f,2.f);
    }
    const float target[3] = {0.7f,-0.2f,0.15f};
    for (int t = 0; t < steps(id); ++t) {
        if (id == MH_MOTOR)
            for (int j = 6; j < 9; ++j)
                d.torque[j] = x3motor(s.q[j],s.v[j],target[j-6],40.f,6.f,20.f);
        X3Report report;
        if (!x3step(m,s,d,MH_DT,report)) return;
        Sample a = {s.pos.x,s.pos.y,s.pos.z,s.v[0],s.v[1],s.v[2],
                    {s.q[6],s.q[7],s.q[8]}, {s.v[6],s.v[7],s.v[8]},report.normal[0],1};
        out[t] = a;
    }
}

#ifdef __METAL_VERSION__
kernel void physics_cases(device Sample* out [[buffer(0)]],
                          constant int& first [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    int id = first + int(tid);
    if (id < MH_CASES) simulate(id, out + id*MH_SAMPLES);
}
#endif
