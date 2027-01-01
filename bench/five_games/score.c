/* One scorer per game for both training engines. Start a new world on each row. */
#include "ocean.h"
#include "stock.h"
#include "../../runtime/puffernet.h"

static int finite_vector(const float *v, unsigned n) {
    for (unsigned i = 0; i < n; i++) if (!isfinite(v[i])) return 0;
    return 1;
}

static int metal_policy(MPInferNet *net, MPInferState *state, const char *path,
                        MPPluginSpec spec, unsigned hidden, unsigned layers) {
    if (!mp_infer_load_mpw(path, net)) return 0;
    MPInferHeader *h = &net->hdr;
    if (h->obs_dim != spec.obs_dim || h->action_type != spec.action_type ||
        h->action_branches != spec.action_branches || h->hidden_size != hidden ||
        h->num_layers != layers || h->arch_type != MP_INFER_ARCH_MINGRU ||
        h->conv_c_in || h->entity_ego || h->has_obs_rms || h->use_symlog) return 0;
    if (spec.action_type == ACT_DISCRETE) {
        if (h->actor_out_dim != spec.branch_sizes[0] || h->branch_sizes[0] != h->actor_out_dim) return 0;
    } else if (h->actor_out_dim != spec.action_branches) return 0;
    return mp_infer_state_init(net, state, 42);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 8) {
        fprintf(stderr, "usage: score FIRST COUNT LIMIT [mpw|stock FILE HIDDEN LAYERS]\n");
        return 2;
    }
    unsigned first = strtoul(argv[1], NULL, 10);
    unsigned count = strtoul(argv[2], NULL, 10);
    unsigned limit = strtoul(argv[3], NULL, 10);
    MPPluginSpec spec = mp_plugin_spec();
    int continuous = spec.action_type == ACT_CONTINUOUS;
    unsigned outputs = continuous ? spec.action_branches : spec.branch_sizes[0];
    MPInferNet net = {0};
    MPInferState state = {0};
    Stock *stock = NULL;
    float *obs = calloc(spec.obs_dim, sizeof(float));
    int status = 1;
    Ocean *game = NULL;
    if (!obs || !count || !limit) goto cleanup;
    if (argc == 8) {
        int hidden = atoi(argv[6]), layers = atoi(argv[7]);
        if (strcmp(argv[4], "stock") == 0) {
            stock = stock_load(argv[5], spec.obs_dim, outputs, continuous,
                               strcmp(spec.name, "asteroids") == 0, hidden, layers);
            if (!stock) goto cleanup;
        } else if (strcmp(argv[4], "mpw") != 0 ||
                   !metal_policy(&net, &state, argv[5], spec, hidden, layers)) goto cleanup;
    }

    puts("seed,task,steps,score");
    for (unsigned i = 0; i < count; ++i) {
        unsigned seed = first + i;
        game = ocean_open(seed, obs);
        if (!game) goto cleanup;
        int task = ocean_task(game);
        if (stock) stock_reset(stock);
        if (net.blob) mp_infer_state_reset(&net, &state);
        MPInferState rng = {.rng_state = seed, .rng_inc = 0xda3e39cb94b95bdbULL};
        mp_infer_pcg_next(&rng);
        for (unsigned step = 1; ; ++step) {
            if (step > limit || !finite_vector(obs, spec.obs_dim)) {
                fprintf(stderr, "%s seed %u failed at decision %u\n", spec.name, seed, step);
                goto cleanup;
            }
            float actions[MAX_CONT_DIM];
            if (stock) {
                if (!stock_step(stock, obs, actions)) goto cleanup;
            } else if (net.blob) {
                MPInferOut out;
                mp_infer_step(&net, &state, obs, 0, 1, &out);
                if (!finite_vector(out.head_out, outputs) || !isfinite(out.value)) goto cleanup;
                if (continuous) memcpy(actions, out.actions_f32, outputs * sizeof(float));
                else actions[0] = out.actions_i32[0];
            } else if (continuous) {
                for (unsigned k = 0; k < outputs; k++) actions[k] = 2 * mp_infer_uniform(&rng) - 1;
            } else {
                actions[0] = (uint32_t)((double)mp_infer_uniform(&rng) * outputs);
            }
            float score;
            if (ocean_step(game, actions, &score)) {
                if (!isfinite(score)) goto cleanup;
                printf("%u,%d,%u,%.9g\n", seed, task, step, score);
                break;
            }
        }
        ocean_close(game);
        game = NULL;
    }
    status = 0;
cleanup:
    if (status) fprintf(stderr, "Scoring failed for %s (%s)\n", spec.name, argc == 8 ? argv[5] : "random");
    ocean_close(game);
    stock_free(stock);
    mp_infer_state_free(&state);
    mp_infer_free(&net);
    free(obs);
    return status;
}
