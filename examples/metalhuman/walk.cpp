// Host plugin for the same MetalPuffer environment. The trainer calls this
// over disjoint ranges. No copies of the policy live inside the simulation.
#include <cstring>
#include "../../envs/plugin_abi.h"
#include "metalhuman.h"
static_assert(sizeof(MhState) == 352);

extern "C" MPPluginSpec mp_plugin_spec() {
    MPPluginSpec sp = {};
    sp.abi_version = MP_PLUGIN_ABI_VERSION;
    sp.name = "metalhuman";
    sp.obs_dim = MH_OBS;
    sp.action_type = ACT_CONTINUOUS_TANH;
    sp.action_branches = MH_ACT;
    sp.agents_per_env = 1;
    sp.state_bytes_per_agent = sizeof(MhState);
    sp.num_custom_metrics = 4;
    sp.metric_names[0] = "distance";
    sp.metric_names[1] = "survive";
    sp.metric_names[2] = "invalid";
    sp.metric_names[3] = "tilt";
    return sp;
}

static void observe(const X3Model& m, const MhState& s, float* dest) {
    MhObservation result;
    mh_observe(m,s,result);
    std::memcpy(dest,result.o,sizeof(result.o));
}

extern "C" void mp_plugin_init(void* states, float* obs, float*, uint8_t*, uint32_t count,
                               uint64_t seed, float) {
    X3Model m;
    mh_model(m);
    for (uint32_t i = 0; i < count; ++i) {
        auto& s = static_cast<MhState*>(states)[i];
        pcg32_seed(&s.rng,seed+uint64_t(i)*747796405ULL+2891336453ULL,uint64_t(i)+4049ULL);
        mh_reset(m,s,i&1u);
        observe(m,s,obs+MH_OBS*i);
    }
}

extern "C" void mp_plugin_step(const PufferEnv* env, uint32_t start, uint32_t count) {
    X3Model m;
    mh_model(m);
    for (uint32_t i = start; i < start+count; ++i) {
        auto& s = static_cast<MhState*>(env->state)[i];
        MhAction action;
        std::memcpy(action.a,env->actions_f32+MH_ACT*i,sizeof(action.a));
        mh_advance(m,s,action);
        env->rewards[i] = mh_reward(m,s);
        s.score += env->rewards[i];
        bool end = s.failure || s.tick == MH_TICKS;
        env->terminals[i] = s.failure != MH_OK;
        env->truncations[i] = !s.failure && end;
        env->dones_f32[i] = float(end);
        if (end) {
            puffer_record_episode_m(env->stats,s.score,float(s.tick),s.body.pos.x,
                                    float(!s.failure),float(s.failure == MH_INVALID),
                                    float(s.failure == MH_TILT_FAIL));
            mh_reset(m,s,1-s.lead);
        }
        observe(m,s,env->observations+MH_OBS*i);
    }
}
