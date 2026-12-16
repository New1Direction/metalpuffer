// C API of examples/puffer_admiral.metal compiled for the CPU (admiral_metal_cpu_port.cpp). Each call runs one
// kernel's threads in index order over the grid the Metal harness dispatches (whole threadgroups of 256), with the
// same buffers: envs (AdmEnv, which is ArefState then ArefLog), the curriculum (ArefCurriculum), the config
// (ArefDeviceConfig then a uint32 fp_barrier of 0), actions, observations, rewards and terminals as float.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define ADMCPU_ENV_BYTES 748
#define ADMCPU_CURRICULUM_BYTES 752
#define ADMCPU_CONFIG_BYTES 1240

void admcpu_vec_create(void* envs, void* curriculum, const void* config, unsigned num_games);
void admcpu_step(void* envs, const float* actions, float* rewards, float* terminals, const void* config,
                 unsigned num_games);
void admcpu_curriculum(void* envs, void* curriculum, const void* config, unsigned num_games);
void admcpu_observe(void* envs, float* observations, float* rewards, float* terminals, const void* config,
                    unsigned num_games, unsigned reset_all);
void admcpu_math_eval(const void* calls, float* results, const void* config, unsigned count);
float admcpu_fmodf(float x, float y);
float admcpu_remainderf(float x, float y);

#ifdef __cplusplus
}
#endif
