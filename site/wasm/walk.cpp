// The walkers on the site. This is the repository's own solver, controller and inference runtime,
// compiled to WebAssembly. Nothing here changes the physics or the policy.
//
//   shaders/xpbd3.h              the articulated body solver
//   shaders/metalhuman.h         the body, its motors and what the policy sees
//   runtime/puffernet.h          runs the exported policy
//   examples/metalhuman/results/walk.mpw   the frozen policy, loaded by the page
//
// begin(), step() and the limp fall follow examples/metalhuman/demo.mm.
#include "../../shaders/common.h"
#include "../../shaders/metalhuman.h"
#include "../../runtime/puffernet.h"

#define EXPORT(name) extern "C" __attribute__((export_name(name)))

namespace {
constexpr int Most = 8, Bones = X3_BODIES, Down = 80;  // ticks on the floor before the next attempt

struct Walker {
    MhState s;
    MPInferState memory;
    float last[Bones*12], now[Bones*12];  // rotation rows and position, from the rest pose to the world
    float up;                             // seconds on its feet in this attempt
    int down, attempts;
};

X3Model model;
X3Vec rest[Bones];
MPInferNet net;
Walker walkers[Most];
int count = 0;
bool loaded = false;
unsigned nextSeed = 1;
alignas(16) unsigned char staging[1<<18];

void pose(Walker& w) {
    X3Motion k;
    x3forward(model,w.s.body,k);
    __builtin_memcpy(w.last,w.now,sizeof(w.now));
    for (int i = 0; i < Bones; ++i) {
        const X3Rot& r = k.frame[i].rot;
        X3Vec t = k.frame[i].p-x3mul(r,rest[i]);
        float* m = w.now+12*i;
        for (int j = 0; j < 3; ++j) {
            m[4*j] = r.x[j];
            m[4*j+1] = r.y[j];
            m[4*j+2] = r.z[j];
            m[4*j+3] = t[j];
        }
    }
}

void start(Walker& w, unsigned long long seed, unsigned long long stream, int lead) {
    w.s = MhState{};
    pcg32_seed(&w.s.rng,seed,stream);
    mh_reset(model,w.s,lead);
    w.up = 0;
    w.down = 0;
    ++w.attempts;
    pose(w);
    pose(w);
}

void act(Walker& w, bool policy, MhAction& a) {
    a = MhAction{};  // no corrections: only the built-in stride
    if (!policy || !loaded) return;
    MhObservation obs;
    MPInferOut result;
    mh_observe(model,w.s,obs);
    mp_infer_step(&net,&w.memory,obs.o,0,1,&result);
    for (int i = 0; i < MH_ACT; ++i) a.a[i] = result.actions_f32[i];
}
}  // namespace

EXPORT("staging") unsigned char* stagingArea() { return staging; }
EXPORT("stagingSize") int stagingSize() { return int(sizeof(staging)); }

EXPORT("init") int init(int walkersWanted) {
    mh_model(model);
    if (model.invalid || model.n != X3_DOF || model.nb != X3_BODIES || model.nc != X3_CAPS) return 0;
    X3State still = {};
    still.rot = x3identity();
    X3Motion k;
    x3forward(model,still,k);
    for (int i = 0; i < Bones; ++i) rest[i] = k.frame[i].p;
    count = walkersWanted < 1 ? 1 : walkersWanted > Most ? Most : walkersWanted;
    return 1;
}

EXPORT("load") int load(int bytes) {
    loaded = bytes > 0 && bytes <= int(sizeof(staging)) && mp_infer_load_mpw_mem(staging,size_t(bytes),&net) &&
             net.hdr.obs_dim == MH_OBS && net.hdr.action_branches == MH_ACT &&
             net.hdr.action_type == MP_INFER_ACT_CONTINUOUS_TANH;
    for (int i = 0; loaded && i < Most; ++i) loaded = mp_infer_state_init(&net,&walkers[i].memory,unsigned(i)+1);
    return loaded;
}

EXPORT("begin") void begin(int i, unsigned seed) {
    start(walkers[i],seed,0x64656d6fULL,int(seed&1));
    if (seed >= nextSeed) nextSeed = seed+1;
}

// Add to the speed of the whole body, as a shove would.
EXPORT("shove") void shove(int i, float x, float y, float z) {
    Walker& w = walkers[i];
    w.s.body.v[0] += x;
    w.s.body.v[1] += y;
    w.s.body.v[2] += z;
}

// One control step of 20 ms: ten physics steps of 2 ms.
EXPORT("tick") void tick(int policy) {
    for (int i = 0; i < count; ++i) {
        Walker& w = walkers[i];
        if (!w.down) {
            MhAction a;
            act(w,policy != 0,a);
            mh_advance(model,w.s,a);
            if (w.s.failure) w.down = 1;
            else w.up += MH_DT*MH_SUB;
        } else {
            // The attempt is over. Let the body go limp and drop.
            for (int j = 0; j < MH_SUB; ++j) {
                X3Drive drive = {};
                X3Report report;
                for (int k = 6; k < model.n; ++k) drive.torque[k] = x3motor(0,w.s.body.v[k],0,0,2.5f,25.f);
                if (w.s.failure == MH_INVALID || !x3step(model,w.s.body,drive,MH_DT,report)) break;
            }
            ++w.down;
        }
        pose(w);
    }
}

EXPORT("bones") const float* bones(int i, int previous) { return previous ? walkers[i].last : walkers[i].now; }
EXPORT("up") float up(int i) { return walkers[i].up; }
EXPORT("down") int down(int i) { return walkers[i].down; }
EXPORT("rested") int rested(int i) { return walkers[i].down > Down; }
EXPORT("x") float x(int i) { return walkers[i].s.body.pos.x; }
EXPORT("y") float y(int i) { return walkers[i].s.body.pos.y; }
EXPORT("z") float z(int i) { return walkers[i].s.body.pos.z; }

// Replay one trial of the recorded test in examples/metalhuman/results/walk-metal.csv.
// Returns the distance walked, or a negative failure code. Used by site/check.mjs.
EXPORT("trial") float trial(unsigned seed, int index, int policy) {
    Walker& w = walkers[0];
    start(w,seed,0x6d680000ULL+unsigned(index),index&1);
    for (int t = 0; t < MH_TICKS && !w.s.failure; ++t) {
        MhAction a;
        act(w,policy != 0,a);
        mh_advance(model,w.s,a);
    }
    return w.s.failure ? -float(w.s.tick) : w.s.body.pos.x;
}
