// @mp_env name=drive_ppo obs_dim=32 action_type=discrete action_dim=24 state_bytes=768 metrics=failure_rate,goal_rate,hardness,replay_rate
// A decision is one terminal PPO sample. A new action is sampled even when a
// hard scene returns. We never credit it with another proposal's outcome.
#include "../shaders/drive.h"
#include "../shaders/drive_plan.h"
#include "../shaders/drive_rollout.h"
#include "../shaders/drive_curriculum.h"

struct DriveDecision {
    DriveWorld root;
    DriveCurriculum curriculum;
};
static_assert(sizeof(DriveDecision) == 768, "Drive PPO state stride");
static_assert(DRIVE_PLAN_OBS == 32u && DRIVE_PLAN_ACTIONS == 24u, "Drive PPO policy shape");

static inline void drive_decision_reset(thread DriveDecision& s, device mp_obs_t* obs,
                                        constant EnvKernelParams& p, uint tid) {
    drive_plan_root(s.root, s.curriculum.seed, s.curriculum.back);
    float features[DRIVE_PLAN_OBS];
    drive_plan_obs(s.root, features);
    for (uint i = 0u; i < DRIVE_PLAN_OBS; ++i) mp_write_obs(obs, tid, p, i, features[i]);
    mp_zero_obs_pad(obs, tid, p);
}

kernel void mp_env_init(device DriveDecision* states [[buffer(0)]], device mp_obs_t* obs [[buffer(1)]],
                        constant EnvKernelParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_envs) return;
    DriveDecision s;
    drive_curriculum_init(s.curriculum, drive_mix(p.seed_lo ^ drive_mix(p.seed_hi + tid * 0x9e3779b9u)));
    drive_decision_reset(s, obs, p, tid);
    states[tid] = s;
}

kernel void mp_env_step(device DriveDecision* states [[buffer(0)]], device const int* actions [[buffer(1)]],
                        device mp_obs_t* obs [[buffer(2)]], device float* rew [[buffer(3)]], device float* done [[buffer(4)]],
                        device EpisodeStatsBuf* stats [[buffer(5)]], constant EnvKernelParams& p [[buffer(6)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.num_envs) return;
    DriveDecision s = states[tid];
    const DriveFeedback f = drive_curriculum_feedback(s.root, uint(actions[tid]));
    rew[tid] = f.reward;
    done[tid] = 1.0f;
    gpu_record_episode_m(stats, f.reward, 1.0f, f.failures, f.goals, f.difficulty, float(s.curriculum.replay));
    drive_curriculum_next(s.curriculum, f.difficulty);
    drive_decision_reset(s, obs, p, tid);
    states[tid] = s;
}
