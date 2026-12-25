// @mp_env name=metalhuman obs_dim=88 action_type=continuous_tanh action_dim=16 state_bytes=352 metrics=distance,survive,invalid,tilt
// One shared actor. See STAGE2.md for the separate deterministic transfer test.
#include "metalhuman.h"
static_assert(sizeof(MhState) == 352, "update the mp_env state stride");

static inline void write_human(thread const X3Model& model, thread const MhState& s,
                               device mp_obs_t* obs, constant EnvKernelParams& p, uint tid) {
    MhObservation result;
    mh_observe(model,s,result);
    for (uint j = 0; j < MH_OBS; ++j) mp_write_obs(obs,tid,p,j,result.o[j]);
    mp_zero_obs_pad(obs,tid,p);
}

kernel void mp_env_init(device MhState* states [[buffer(0)]],
                        device mp_obs_t* obs [[buffer(1)]],
                        constant EnvKernelParams& p [[buffer(2)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_envs) return;
    X3Model model;
    mh_model(model);
    MhState s;
    uint64_t seed = (uint64_t(p.seed_hi)<<32) | uint64_t(p.seed_lo);
    pcg32_seed(&s.rng,seed+uint64_t(tid)*747796405ULL+2891336453ULL,uint64_t(tid)+4049ULL);
    mh_reset(model,s,tid&1u);
    write_human(model,s,obs,p,tid);
    states[tid] = s;
}

kernel void mp_env_step(device MhState* states [[buffer(0)]],
                        device const float* actions [[buffer(1)]],
                        device mp_obs_t* obs [[buffer(2)]],
                        device float* reward [[buffer(3)]],
                        device float* done [[buffer(4)]],
                        device EpisodeStatsBuf* stats [[buffer(5)]],
                        constant EnvKernelParams& p [[buffer(6)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_envs) return;
    X3Model model;
    mh_model(model);
    MhState s = states[tid];
    MhAction action;
    for (uint i = 0; i < MH_ACT; ++i) action.a[i] = actions[tid*MH_ACT+i];
    mh_advance(model,s,action);
    float r = mh_reward(model,s);
    s.score += r;
    reward[tid] = r;
    bool end = s.failure || s.tick == MH_TICKS;
    done[tid] = end ? 1.f : 0.f;
    if (end) {
        gpu_record_episode_m(stats,s.score,float(s.tick),s.body.pos.x,float(s.failure == MH_OK),
                             float(s.failure == MH_INVALID),float(s.failure == MH_TILT_FAIL));
        mh_reset(model,s,1-s.lead);
    }
    write_human(model,s,obs,p,tid);
    states[tid] = s;
}
