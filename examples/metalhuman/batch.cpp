// CPU rollout interface for a single shared actor. Same environment, reset
// distribution, action transform and reward as the native trainer plugins.
#include <dispatch/dispatch.h>
#include <cstring>
#include "../../shaders/common.h"
#include "metalhuman.h"
#include "../../runtime/puffernet.h"

extern "C" void mh_batch_step(MhState* states, const MhAction* actions,
                              MhObservation* next, float* results, int n) {
    constexpr int workers = 6;
    dispatch_apply(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i) {
        X3Model m;
        mh_model(m);
        for (int j = int(i)*n/workers; j < (int(i)+1)*n/workers; ++j) {
            auto& s = states[j];
            mh_advance(m,s,actions[j]);
            float reward = mh_reward(m,s);
            s.score += reward;
            float* row = results + 5*j;
            row[0] = reward;
            row[1] = s.failure ? float(s.failure) : s.tick == MH_TICKS ? 5.f : 0.f;
            row[2] = float(s.tick);
            row[3] = s.body.pos.x;
            row[4] = s.score;
            if (s.failure || s.tick == MH_TICKS) mh_reset(m,s,1-s.lead);
            mh_observe(m,s,next[j]);
        }
    });
}

extern "C" int mh_infer(const char* filename, const MhObservation* obs, MhAction* out, int n) {
    MPInferNet net = {};
    MPInferState st = {};
    if (!mp_infer_load_mpw(filename,&net) || net.hdr.obs_dim != MH_OBS ||
        net.hdr.action_branches != MH_ACT || !mp_infer_state_init(&net,&st,0)) return 0;
    for (int i = 0; i < n; ++i) {
        MPInferOut result;
        mp_infer_step(&net,&st,obs[i].o,0,1,&result);
        std::memcpy(out[i].a,result.actions_f32,sizeof(out[i].a));
    }
    mp_infer_state_free(&st);
    mp_infer_free(&net);
    return 1;
}
