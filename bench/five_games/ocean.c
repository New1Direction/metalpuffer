// Compile once per GAME. The shared library speaks MetalPuffer's plugin ABI.
// The CPU scorer uses a separate single-episode interface below.
#include "ocean.h"
#include "headless/game.h"

typedef struct {
    Env env;
    float actions[GROUP_SIZE * NUM_ATNS];
    float returns[GROUP_SIZE];
    uint32_t lengths[GROUP_SIZE];
} Group;

MPPluginSpec mp_plugin_spec(void) {
    return (MPPluginSpec){
        .abi_version = MP_PLUGIN_ABI_VERSION,
        .name = OCEAN_STRING(GAME),
        .obs_dim = OBS_SIZE,
        .action_type = NUM_ATNS == 1 ? ACT_DISCRETE : ACT_CONTINUOUS,
        .action_branches = NUM_ATNS,
        .branch_sizes = ACT_SIZES,
        .agents_per_env = GROUP_SIZE,
        .state_bytes_per_agent = (sizeof(Group) + GROUP_SIZE - 1) / GROUP_SIZE,
    };
}

void mp_plugin_init(void *states, float *obs, float *critic, uint8_t *mask,
                    uint32_t agents, uint64_t seed, float difficulty) {
    (void)critic;
    (void)mask;
    (void)seed;
    (void)difficulty;
    assert(agents % GROUP_SIZE == 0);
    Dict kwargs = ocean_config();
    Group *groups = states;
    memset(groups, 0, agents / GROUP_SIZE * sizeof(Group));
    memset(obs, 0, agents * OBS_SIZE * sizeof(float));
    for (uint32_t i = 0; i < agents / GROUP_SIZE; ++i) {
        Env *e = &groups[i].env;
        // PufferLib's env_setup uses the environment index, independent of policy seed.
        e->rng = i;
        puf_init(e, &kwargs);
        assert(e->num_agents == GROUP_SIZE);
        for (int j = 0; j < GROUP_SIZE; ++j) {
            e->agents[j].observations = obs + (i * GROUP_SIZE + j) * OBS_SIZE;
            e->agents[j].actions = groups[i].actions + j * NUM_ATNS;
        }
        puf_reset(e);
    }
    dict_clear(&kwargs);
}

void mp_plugin_step(const PufferEnv *batch, uint32_t start, uint32_t count) {
    assert(start % GROUP_SIZE == 0 && count % GROUP_SIZE == 0);
    Group *groups = batch->state;
    for (uint32_t i = start; i < start + count; i += GROUP_SIZE) {
        Group *group = &groups[i / GROUP_SIZE];
        Env *e = &group->env;
#ifdef MAX_DRONES
        // Ocean clamps the array in place. Leave rollout actions untouched.
        memcpy(group->actions, batch->actions_f32 + i * NUM_ATNS, sizeof(group->actions));
#else
        group->actions[0] = (float)batch->actions[i];
#endif
        for (int j = 0; j < GROUP_SIZE; ++j) {
            unsigned k = i + j;
            Agent *a = e->agents + j;
            a->observations = batch->observations + k * OBS_SIZE;
            a->rewards = batch->rewards + k;
            a->terminals = batch->dones_f32 + k;
            *a->rewards = *a->terminals = 0;
        }
#ifdef INITIAL_CARS_TO_PASS
        // Enduro emits no initial observation and leaves the last feature unwritten.
        // MetalPuffer rotates output rows on every step. Keep the padding zero.
        e->agents[0].observations[OBS_SIZE - 1] = 0;
        float failed_before = e->tracking_days_failed;
#endif
        puf_step(e);
        for (int j = 0; j < GROUP_SIZE; ++j) {
            unsigned k = i + j;
            batch->terminals[k] = (uint8_t)batch->dones_f32[k];
            batch->truncations[k] = 0;
            group->returns[j] += batch->rewards[k];
            group->lengths[j]++;
            int finished = batch->terminals[k];
#ifdef INITIAL_CARS_TO_PASS
            // reset_round clears Enduro's terminal. Track the soft reset for stats
            // without changing the signal delivered to the learning algorithm.
            finished = e->tracking_days_failed > failed_before;
#endif
            if (finished) {
                puffer_record_episode(batch->stats, group->returns[j], group->lengths[j]);
                group->returns[j] = 0;
                group->lengths[j] = 0;
            }
        }
    }
}

void mp_plugin_close(void *states, uint32_t agents) {
    Group *groups = states;
    for (uint32_t i = 0; i < agents / GROUP_SIZE; ++i) puf_close(&groups[i].env);
}

// Each independent evaluation starts a fresh game, including fresh log counters.
// For Drone we play just lane zero to avoid consuming another lane's reset RNG.
struct Ocean {
    Env env;
    float actions[NUM_ATNS], reward, terminal;
};

Ocean *ocean_open(uint32_t seed, float *obs) {
    Ocean *game = calloc(1, sizeof(*game));
    if (!game) return NULL;
    Dict kwargs = ocean_config();
#ifdef MAX_DRONES
    dict_set(&kwargs, "num_drones", 1);
#endif
    Env *e = &game->env;
    e->rng = seed;
    puf_init(e, &kwargs);
    dict_clear(&kwargs);
    assert(e->num_agents == 1);
    memset(obs, 0, OBS_SIZE * sizeof(float));
    e->agents[0].observations = obs;
    e->agents[0].actions = game->actions;
    e->agents[0].rewards = &game->reward;
    e->agents[0].terminals = &game->terminal;
    puf_reset(e);
    return game;
}

int ocean_task(const Ocean *game) {
#ifdef MAX_DRONES
    return game->env.task;
#else
    (void)game;
    return 0;
#endif
}

int ocean_step(Ocean *game, const float *actions, float *score) {
    Env *e = &game->env;
    memcpy(game->actions, actions, sizeof(game->actions));
    game->reward = game->terminal = 0;
    puf_step(e);
#ifdef INITIAL_CARS_TO_PASS
    // The Enduro log sums cumulative day counts on every day transition.
    // Read the per-game counter instead, stopping on failure or a full run.
    if (!e->tracking_days_failed && e->tracking_days_completed < 10) return 0;
    *score = e->tracking_days_completed;
#else
    if (!game->terminal) return 0;
#ifdef MAX_DRONES
    *score = e->log.task[e->task].score;
#else
    *score = e->log.score;
#endif
#endif
    return 1;
}

void ocean_close(Ocean *game) {
    if (!game) return;
    puf_close(&game->env);
    free(game);
}
