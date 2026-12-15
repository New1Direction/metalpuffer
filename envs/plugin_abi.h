#ifndef METALPUFFER_PLUGIN_ABI_H
#define METALPUFFER_PLUGIN_ABI_H

#include "puffer_env.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MP_PLUGIN_ABI_VERSION 3u

// Zero-copy C11 dynamic plugin ABI for --env-lib <path.dylib>
// Supports single-agent, multi-agent teams, spatial Conv2D obs, action masking,
// Asymmetric CTDE privileged critic obs, auto-curriculum difficulty, live RGBA
// rendering (mp_plugin_render), and up to 4 named custom telemetry metrics.
//
// Build a plugin:
//   clang -O3 -shared -fPIC -I. my_env.c -o my_env.dylib
// Run with metalpuffer:
//   ./metalpuffer --env-lib ./my_env.dylib --num-envs 1024
typedef struct {
    uint32_t    abi_version;            // Must be MP_PLUGIN_ABI_VERSION (3)
    const char* name;                   // Environment display name
    uint32_t    obs_dim;                // Float observation vector length per agent (Actor local obs)
    uint32_t    critic_obs_dim;         // Optional privileged CTDE Critic obs length (0 = shared critic)
    uint32_t    action_type;            // ACT_DISCRETE (0), ACT_MULTIDISCRETE (1), ACT_CONTINUOUS (2), ACT_CONTINUOUS_TANH (3)
    uint32_t    action_branches;        // 1 for Discrete, K for MultiDiscrete, D for Continuous
    uint32_t    branch_sizes[MAX_ACT_BRANCHES]; // [A] for Discrete, [n0..nK-1] for MultiDiscrete
    uint32_t    agents_per_env;         // 1 for single-agent; K>=2 for shared-policy / competitive / multi-policy teams
    size_t      state_bytes_per_agent;  // Bytes allocated per agent row (e.g. sizeof(EnvState) / agents_per_env)
    uint32_t    has_action_mask;        // 1 if plugin writes action_masks [num_agents, actor_out_dim], else 0
    uint32_t    obs_c;                  // Optional spatial Conv2D shape (0 = MLP encoder only)
    uint32_t    obs_h;
    uint32_t    obs_w;
    uint32_t    num_custom_metrics;     // 0..MAX_CUSTOM_METRICS (4)
    const char* metric_names[MAX_CUSTOM_METRICS]; // Display names for custom metrics (e.g. "rescue_rate")
} MPPluginSpec;

typedef MPPluginSpec (*mp_plugin_spec_fn)(void);
typedef void         (*mp_plugin_init_fn)(void* states, float* obs0, float* critic_obs0, uint8_t* mask0,
                                          uint32_t num_agents, uint64_t seed, float difficulty);
typedef void         (*mp_plugin_step_fn)(const PufferEnv* env, uint32_t start_agent, uint32_t count);
typedef void         (*mp_plugin_close_fn)(void* states, uint32_t num_agents); // optional
typedef void         (*mp_plugin_render_fn)(const void* state0, uint8_t* rgba_out,
                                            uint32_t width, uint32_t height, float difficulty); // optional

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_PLUGIN_ABI_H
