// Exercise the actual shared library with the same team slices as the trainer.
// The independent path calls puf_init, puf_reset and puf_step directly.
#include <dlfcn.h>
#include "ocean.h"
#include "headless/game.h"

enum { WORLDS = 4, AGENTS = WORLDS * GROUP_SIZE };
static Env reference[WORLDS];
static float obs[AGENTS * OBS_SIZE], reward[AGENTS], done[AGENTS], action[AGENTS * NUM_ATNS];
static float mp_obs[AGENTS * OBS_SIZE], mp_reward[AGENTS], mp_done[AGENTS], continuous[AGENTS * NUM_ATNS];
static int32_t discrete[AGENTS];
static uint8_t terminal[AGENTS], truncated[AGENTS];
static EpisodeStatsBuf stats;
static const unsigned sizes[] = ACT_SIZES;

static uint32_t number(const char *s) {
    char *end;
    unsigned long long n = strtoull(s, &end, 10);
    if (end == s || *end || n > UINT32_MAX) {
        fprintf(stderr, "expected unsigned integer, got '%s'\n", s);
        exit(2);
    }
    return (uint32_t)n;
}

// A separate stream for actions. The four reference worlds are numbered
// 0 through 3 as in the training loop, covering both hover and race.
static uint32_t next_action(uint32_t *state) {
    *state = *state * 1664525u + 1013904223u;
    return *state;
}

static void compare(const char *field, uint32_t step, int agent, const float *actual,
                    const float *expected, int n) {
    for (int i = 0; i < n; ++i) {
        if (!isfinite(expected[i]) || memcmp(actual + i, expected + i, sizeof(float))) {
            fprintf(stderr, "step %u agent %d %s[%d]: plugin %a, upstream %a\n",
                    step, agent, field, i, actual[i], expected[i]);
            exit(1);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: parity PLUGIN STEPS ACTION_SEED\n");
        return 2;
    }
    uint32_t steps = number(argv[2]), seed = number(argv[3]), rng = seed;
    if (steps == 0 || steps % GROUP_SIZE) {
        fprintf(stderr, "STEPS must be a positive multiple of %d\n", GROUP_SIZE);
        return 2;
    }
    void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    mp_plugin_spec_fn spec_fn = (mp_plugin_spec_fn)dlsym(handle, "mp_plugin_spec");
    mp_plugin_init_fn init_fn = (mp_plugin_init_fn)dlsym(handle, "mp_plugin_init");
    mp_plugin_step_fn step_fn = (mp_plugin_step_fn)dlsym(handle, "mp_plugin_step");
    mp_plugin_close_fn close_fn = (mp_plugin_close_fn)dlsym(handle, "mp_plugin_close");
    if (!spec_fn || !init_fn || !step_fn || !close_fn) {
        fprintf(stderr, "missing plugin export\n");
        return 1;
    }
    MPPluginSpec spec = spec_fn();
    if (spec.abi_version != MP_PLUGIN_ABI_VERSION || !spec.name || strcmp(spec.name, OCEAN_STRING(GAME))
        || spec.obs_dim != OBS_SIZE || spec.agents_per_env != GROUP_SIZE || !spec.state_bytes_per_agent
        || spec.action_branches != NUM_ATNS || memcmp(spec.branch_sizes, sizes, sizeof(sizes))
        || spec.action_type != (NUM_ATNS == 1 ? ACT_DISCRETE : ACT_CONTINUOUS)) {
        fprintf(stderr, "unexpected plugin spec for %s\n", OCEAN_STRING(GAME));
        return 1;
    }

    PufferEnv batch = {
        .state = calloc(AGENTS, spec.state_bytes_per_agent), .num_envs = AGENTS,
        .agents_per_env = GROUP_SIZE, .obs_dim = OBS_SIZE, .observations = mp_obs,
        .actions = discrete, .actions_f32 = continuous, .action_stride = NUM_ATNS,
        .actor_out_dim = NUM_ATNS == 1 ? sizes[0] : NUM_ATNS, .env_id = ENV_PLUGIN_CPU,
        .rewards = mp_reward, .terminals = terminal, .truncations = truncated,
        .dones_f32 = mp_done, .stats = &stats,
    };
    if (!batch.state) return 1;
    batch.num_actions = batch.actor_out_dim;
    init_fn(batch.state, mp_obs, NULL, NULL, AGENTS, seed, 0);
    Dict kwargs = ocean_config();
    for (int w = 0; w < WORLDS; ++w) {
        Env *e = &reference[w];
        e->rng = w;
        puf_init(e, &kwargs);
        if (e->num_agents != GROUP_SIZE) return 1;
        for (int j = 0; j < GROUP_SIZE; ++j) {
            int a = w * GROUP_SIZE + j;
            e->agents[j].observations = obs + a * OBS_SIZE;
            e->agents[j].actions = action + a * NUM_ATNS;
            e->agents[j].rewards = reward + a;
            e->agents[j].terminals = done + a;
        }
        puf_reset(e);
    }
    dict_clear(&kwargs);
    compare("initial", 0, 0, mp_obs, obs, AGENTS * OBS_SIZE);

    uint32_t episodes = 0;
    for (uint32_t offset = 0; offset < steps;) {
        unsigned count = steps - offset < AGENTS ? steps - offset : AGENTS;
        for (unsigned i = 0; i < count; ++i) {
            reward[i] = done[i] = 0;
            mp_reward[i] = mp_done[i] = NAN;
            terminal[i] = truncated[i] = 255;
            if (NUM_ATNS == 1) {
                discrete[i] = (int32_t)(((uint64_t)next_action(&rng) * sizes[0]) >> 32);
                action[i] = (float)discrete[i];
            } else {
                for (int k = 0; k < NUM_ATNS; ++k) {
                    unsigned j = i * NUM_ATNS + k;
                    action[j] = continuous[j] = (next_action(&rng) >> 8) * 0x1p-23f - 1;
                }
            }
        }
        // Separate offset slices and poison output rows to catch stale writes.
        for (unsigned i = 0; i < count * OBS_SIZE; ++i) mp_obs[i] = NAN;
        unsigned first = count < AGENTS / 2 ? count : AGENTS / 2;
        step_fn(&batch, 0, first);
        if (first < count) step_fn(&batch, first, count - first);
        for (unsigned w = 0; w < count / GROUP_SIZE; ++w) {
#ifdef INITIAL_CARS_TO_PASS
            float failures = reference[w].tracking_days_failed;
#endif
            puf_step(&reference[w]);
#ifdef INITIAL_CARS_TO_PASS
            episodes += reference[w].tracking_days_failed > failures;
#endif
        }
        for (unsigned i = 0; i < count; ++i) {
            compare("obs", offset + i, i, mp_obs + i * OBS_SIZE, obs + i * OBS_SIZE, OBS_SIZE);
            compare("reward", offset + i, i, mp_reward + i, reward + i, 1);
            compare("done", offset + i, i, mp_done + i, done + i, 1);
            if (terminal[i] != done[i] || truncated[i]) {
                fprintf(stderr, "step %u: incorrect terminal or truncation\n", offset + i);
                return 1;
            }
#ifndef INITIAL_CARS_TO_PASS
            episodes += done[i] == 1;
#endif
        }
        offset += count;
    }
    close_fn(batch.state, AGENTS);
    free(batch.state);
    dlclose(handle);
    for (int w = 0; w < WORLDS; ++w) puf_close(&reference[w]);
    if (episodes != stats.write_idx || (steps >= 1000000 && !episodes)) {
        fprintf(stderr, "episode count: plugin %u, upstream %u\n", stats.write_idx, episodes);
        return 1;
    }
    printf("{\"steps\":%u,\"episodes\":%u,\"seed\":%u}\n", steps, episodes, seed);
    return 0;
}
