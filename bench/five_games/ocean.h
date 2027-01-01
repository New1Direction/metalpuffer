#pragma once
#include "../../envs/plugin_abi.h"

MPPluginSpec mp_plugin_spec(void);

// Independent evaluation uses one upstream episode. The caller owns obs
// (spec.obs_dim floats) and keeps it alive until ocean_close.
typedef struct Ocean Ocean;
Ocean *ocean_open(uint32_t seed, float *obs);
int ocean_task(const Ocean *game);  // Drone: 0 hover, 1 race. Other games: 0.
int ocean_step(Ocean *game, const float *actions, float *score);  // 1 at episode end
void ocean_close(Ocean *game);
