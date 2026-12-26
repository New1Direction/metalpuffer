#include <cmath>
#include <cstring>
#include <vector>
#include <dispatch/dispatch.h>

#include "metal_runner.hpp"
#include "metalhuman.h"
#include "../../runtime/puffernet.h"
#include "reference.hpp"

static_assert(sizeof(MhState) == 352);

// A single preselected stride from trial zero. Record the geometry and
// loads of the actual trajectory, after a completed control interval.
static void sample_stride(FILE* file, const X3Model& m, const MhState& s, const X3Motion& k) {
    if (s.tick < 240 || s.tick > 288) return;
    if (s.tick == 240) {
        std::fprintf(file,"time_s,pelvis_x,pelvis_z,left_clearance,right_clearance,left_load,right_load");
        for (int j = 0; j < m.nc; ++j)
            std::fprintf(file,",c%d_ax,c%d_az,c%d_bx,c%d_bz,c%d_radius",j,j,j,j,j);
        std::fputc('\n',file);
    }
    std::fprintf(file,"%.2f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g",s.tick/50.,s.body.pos.x,s.body.pos.z,
                 mh_lift(m,k,0),mh_lift(m,k,1),s.load[0],s.load[1]);
    for (int j = 0; j < m.nc; ++j) {
        const auto& c = m.cap[j];
        const auto& f = k.frame[c.body];
        X3Vec p = f.p+x3mul(f.rot,c.center);
        X3Vec r = c.halfLength*x3mul(f.rot,c.axis);
        std::fprintf(file,",%.9g,%.9g,%.9g,%.9g,%.9g",p.x-r.x,p.z-r.z,p.x+r.x,p.z+r.z,c.radius);
    }
    std::fputc('\n',file);
}

struct Trial {
    FILE* trace = nullptr;
    unsigned seed;
    int index;
    MPInferState inference = {};
    MhState state = {};
    float lastPlant[2] = {};
    bool lifted[2] = {};
    int previous = -1, steps = 0, supported = 0;
    int strikes[2] = {};
    float quarter[4] = {};
    float lastX = 0, minZ = 10, minUp = 1;

    void start(const X3Model& m, const MPInferNet* actor) {
        // Each (seed,index) pair has its own stream. The leading leg
        // alternates across trials, independently of the actor's output.
        pcg32_seed(&state.rng,seed,0x6d680000ULL+index);
        mh_reset(m,state,index&1);
        X3Motion k;
        x3forward(m,state.body,k);
        for (int side = 0; side < 2; ++side) lastPlant[side] = k.frame[mh_foot(side)].p.x;
        if (actor && !mp_infer_state_init(actor,&inference,seed)) std::exit(2);
    }

    MhAction act(const X3Model& m, const MPInferNet* actor) {
        MhAction a = {};
        if (actor && !state.failure) {
            MhObservation obs;
            mh_observe(m,state,obs);
            MPInferOut out;
            mp_infer_step(actor,&inference,obs.o,0,1,&out);
            for (int i = 0; i < MH_ACT; ++i) {
                a.a[i] = out.actions_f32[i];
                if (!std::isfinite(a.a[i])) std::exit(2);
            }
        }
        return a;
    }

    void record(const X3Model& m) {
        auto& b = state.body;
        minZ = std::min(minZ,b.pos.z);
        minUp = std::min(minUp,b.rot.z.z);
        if (state.failure) return;
        X3Motion k;
        x3forward(m,b,k);
        if (trace) sample_stride(trace,m,state,k);
        bool support = false;
        for (int side = 0; side < 2; ++side) {
            float x = k.frame[mh_foot(side)].p.x;
            if (state.load[side] >= 0.05f) {
                support = true;
                if (lifted[side] && x-lastPlant[side] >= 0.10f && previous != side) {
                    ++steps;
                    ++strikes[side];
                    previous = side;
                }
                lastPlant[side] = x;
                lifted[side] = false;
            } else if (mh_lift(m,k,side) >= 0.02f) {
                lifted[side] = true;
            }
        }
        supported += int(support);
        if (state.tick % 250 == 0) {
            quarter[state.tick/250-1] = b.pos.x-lastX;
            lastX = b.pos.x;
        }
    }

    void print() const {
        std::printf("%u,%d,%d,%d,%.9g,%.9g,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                    seed,index,state.tick,state.failure,state.body.pos.x,state.body.pos.y,
                    steps,strikes[0],strikes[1],supported,minZ,minUp,
                    quarter[0],quarter[1],quarter[2],quarter[3]);
    }
};

static void on_metal(const X3Model& m, const MPInferNet* net, std::vector<Trial>& trials) {
    MetalRunner runner(@"rollout",{"../../shaders/common.h","rollout.metal"});
    size_t n = trials.size();
    if (!n) return;
    auto states = runner.buffer(n*sizeof(MhState));
    auto actions = runner.buffer(n*sizeof(MhAction));
    auto data = static_cast<MhState*>(states.contents);
    auto a = static_cast<MhAction*>(actions.contents);
    for (size_t i = 0; i < n; ++i) data[i] = trials[i].state;
    for (int t = 0; t < MH_TICKS; ++t) {
        bool active = false;
        for (size_t i = 0; i < n; ++i) {
            active |= !trials[i].state.failure;
            a[i] = trials[i].act(m,net);
        }
        if (!active) break;
        runner.run(n,{states,actions});
        for (size_t i = 0; i < n; ++i) {
            Trial& trial = trials[i];
            if (trial.state.failure) continue;
            trial.state = data[i];
            if (trial.state.tick != t+1) std::exit(2);
            trial.record(m);
        }
    }
}

static void on_host(const X3Model& m, const MPInferNet* net, std::vector<Trial>& trials,
                    bool use_mujoco) {
    auto model = use_mujoco ? reference_model(m) : nullptr;
    Trial* data = trials.data();
    dispatch_apply(trials.size(),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i) {
        Trial& trial = data[i];
        auto ref = model ? mj_makeData(model) : nullptr;
        if (model && !ref) std::exit(2);
        if (ref) reference_start(ref,trial.state.body);
        for (int t = 0; t < MH_TICKS && !trial.state.failure; ++t) {
            MhAction a = trial.act(m,net);
            if (ref) reference_step(m,trial.state,a,model,ref);
            else mh_advance(m,trial.state,a);
            trial.record(m);
        }
        if (ref) mj_deleteData(ref);
    });
    if (model) mj_deleteModel(model);
}

int main(int argc, char** argv) {
    @autoreleasepool {
        X3Model m;
        mh_model(m);
        if (m.invalid || m.n != X3_DOF || m.nb != X3_BODIES || m.nc != X3_CAPS) return 2;
        if (argc == 2 && !std::strcmp(argv[1],"xml")) {
            auto ref = reference_model(m);
            mj_deleteModel(ref);
            std::printf("%s",mjcf(m).c_str());
            return 0;
        }
        if (argc == 2 && !std::strcmp(argv[1],"compile")) {
            std::vector<Trial> empty;
            on_metal(m,nullptr,empty);
            return 0;
        }
        const char* traceFile = nullptr;
        if (argc >= 7 && !std::strcmp(argv[1],"--trace")) {
            traceFile = argv[2];
            argc -= 2;
            argv += 2;
        }
        if (argc < 5) {
            std::fprintf(stderr,"assess cpu|metal|mujoco policy.mpw|- trials_per_seed seed...\n");
            return 2;
        }
        std::string backend = argv[1];
        MPInferNet actor = {};
        MPInferNet* net = nullptr;
        if (std::strcmp(argv[2],"-")) {
            if (!mp_infer_load_mpw(argv[2],&actor) || actor.hdr.arch_type != MP_INFER_ARCH_MLP ||
                actor.hdr.action_type != MP_INFER_ACT_CONTINUOUS_TANH ||
                actor.hdr.action_branches != MH_ACT || actor.hdr.obs_dim != MH_OBS) {
                std::fprintf(stderr,"Expected a MetalHuman MLP inference export\n");
                return 2;
            }
            net = &actor;
        }
        int n = std::atoi(argv[3]);
        if (n < 1 || n > 1024) return 2;
        std::vector<Trial> trials(n*(argc-4));
        for (int i = 4; i < argc; ++i) {
            for (int j = 0; j < n; ++j) {
                Trial& trial = trials[(i-4)*n+j];
                trial.seed = unsigned(std::strtoul(argv[i],nullptr,10));
                trial.index = j;
                trial.start(m,net);
            }
        }
        if (traceFile) {
            trials[0].trace = std::fopen(traceFile,"w");
            if (!trials[0].trace) return 2;
        }
        if (backend == "metal") on_metal(m,net,trials);
        else if (backend == "cpu" || backend == "mujoco") on_host(m,net,trials,backend == "mujoco");
        else return 2;
        std::puts("seed,trial,ticks,failure,x,y,landings,left,right,support,min_z,min_up,q1,q2,q3,q4");
        for (Trial& t : trials) {
            t.print();
            if (net) mp_infer_state_free(&t.inference);
        }
        if (traceFile && std::fclose(trials[0].trace)) return 2;
        if (net) mp_infer_free(net);
    }
}
