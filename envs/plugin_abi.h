#ifndef METALPUFFER_PLUGIN_ABI_H
#define METALPUFFER_PLUGIN_ABI_H

#include "puffer_env.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MP_PLUGIN_ABI_VERSION 1u

// Zero-copy C11 dynamic plugin ABI for --env-lib <path.dylib>
// Compatible with PufferLib Ocean single-agent & multi-agent shared-policy sims.
//
// Build a plugin:
//   clang -O3 -shared -fPIC my_env.c -o my_env.dylib
// Run with metalpuffer:
//   ./metalpuffer --env-lib ./my_env.dylib --backend cpu --num-envs 1024
typedef struct {
    uint32_t    abi_version;            // Must be MP_PLUGIN_ABI_VERSION
    const char* name;                   // Environment display name
    uint32_t    obs_dim;                // Float observation vector length per agent
    uint32_t    action_type;            // ACT_DISCRETE (0), ACT_MULTIDISCRETE (1), ACT_CONTINUOUS (2)
    uint32_t    action_branches;        // 1 for Discrete, K for MultiDiscrete, D for Continuous
    uint32_t    branch_sizes[MAX_ACT_BRANCHES]; // [A] for Discrete, [n0..nK-1] for MultiDiscrete
    uint32_t    agents_per_env;         // 1 for single-agent; K>=2 for shared-policy teams (e.g. Pip & Kit)
    size_t      state_bytes_per_agent;  // Bytes allocated per agent row (e.g. sizeof(EnvState) / agents_per_env)
} MPPluginSpec;

typedef MPPluginSpec (*mp_plugin_spec_fn)(void);
typedef void         (*mp_plugin_init_fn)(void* states, float* obs0, uint32_t num_agents, uint64_t seed);
typedef void         (*mp_plugin_step_fn)(const PufferEnv* env, uint32_t start_agent, uint32_t count);
typedef void         (*mp_plugin_close_fn)(void* states, uint32_t num_agents); // optional

#ifdef __cplusplus
}
#endif

#endif // METALPUFFER_PLUGIN_ABI_H
