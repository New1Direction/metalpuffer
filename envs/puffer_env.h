#ifndef METALPUFFER_PUFFER_ENV_H
#define METALPUFFER_PUFFER_ENV_H

#include <stdint.h>
#include "../shaders/common.h"

#ifdef __cplusplus
extern "C" {
#endif

// PufferLib Ocean-compatible zero-copy C11 Env ABI.
// Buffer pointers directly alias MTLBuffer.contents in Unified Shared Memory.
typedef struct {
    float*           observations; // [num_envs, obs_dim]
    int32_t*         actions;      // [num_envs * action_stride] for Discrete/MultiDiscrete
    float*           rewards;      // [num_envs]
    uint8_t*         terminals;    // [num_envs]
    uint8_t*         truncations;  // [num_envs]
    float*           dones_f32;    // [num_envs] optional GPU-ready float done flag
    EpisodeStatsBuf* stats;        // shared ring buffer for episodic returns/lengths
    void*            state;        // contiguous array of per-env state structs
    uint32_t         num_envs;
    uint32_t         obs_dim;
    uint32_t         num_actions;
    uint32_t         env_id;
    float*           actions_f32;    // [num_envs * action_stride] alias for Continuous actions
    uint32_t         action_stride;  // 1 (Discrete), K (MultiDiscrete), D (Continuous)
    uint32_t         agents_per_env; // 1 (single-agent) or K>=2 (shared-policy teams)
} PufferEnv;

static inline void puffer_record_episode(EpisodeStatsBuf* stats, float ep_ret, float ep_len) {
    if (!stats) return;
    uint32_t slot = __atomic_fetch_add(&stats->write_idx, 1u, __ATOMIC_RELAXED) & STATS_RING_MASK;
    stats->returns[slot] = ep_ret;
    stats->lengths[slot] = ep_len;
}

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_PUFFER_ENV_H
