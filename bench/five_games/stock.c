/* Use the pinned PufferLib CPU layers, including the Asteroids point encoder.
 * Its forward helpers sample discrete actions. Stop at the decoder so both
 * trainers use the same deterministic scoring rule. */
#include "stock.h"
#include <limits.h>
#include <stdint.h>

/* Keep upstream's standalone leak-check setting local to that program. */
#define __asan_default_options stock_unused_asan_options
#include "puffercpu.c"
#undef __asan_default_options
#include "asteroids_net.h"

struct Stock {
    float *weights;
    PufferNet *flat;
    AsteroidsNet *entities;
};

static int all_finite(const float *data, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(data[i])) return 0;
    return 1;
}

void stock_free(Stock *policy) {
    if (!policy) return;
    if (policy->flat) free_puffernet(policy->flat);
    if (policy->entities) free_asteroids_net(policy->entities);
    free(policy->weights);
    free(policy);
}

Stock *stock_load(const char *path, int obs, int actions, int continuous,
                  int asteroids, int hidden, int layers) {
    if (!path || obs <= 0 || actions < 2 || hidden <= 0 || hidden % 8 || layers <= 0)
        return NULL;
    if (continuous && actions != 4) return NULL;
    if (asteroids && (continuous || obs != AE_OBS_SIZE || actions != AE_ATN)) return NULL;

    /* pufferl.cu saves total_elems FP32 values. With hidden divisible by 8,
     * only Drone's four logstd entries need internal BF16 alignment. The
     * pinned CPU reader supplies the missing four tail floats as zeros. */
    uint64_t h = hidden;
    uint64_t encoder = asteroids ? AE_ENTITY_HIDDEN * (AE_ENTITY_IN + h) : obs * h;
    uint64_t base = encoder + (actions + 1u) * h + (continuous ? 4 : 0);
    uint64_t block = 3 * h * h;
    if (base > INT_MAX - 7 || block > (INT_MAX - 7 - base) / layers) return NULL;
    int count = (int)(base + block * layers);
    int padded = count + (continuous ? 4 : 0);

    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    Stock *policy = calloc(1, sizeof *policy);
    if (policy) policy->weights = calloc(padded, sizeof(float));
    int ok = policy && policy->weights &&
             fread(policy->weights, sizeof(float), count, file) == (size_t)count &&
             fgetc(file) == EOF && !ferror(file) && all_finite(policy->weights, count);
    fclose(file);
    if (!ok) {
        stock_free(policy);
        return NULL;
    }

    Weights weights = {.data = policy->weights, .size = padded};
    if (asteroids) {
        policy->entities = init_asteroids_net(&weights, 1, hidden, layers);
    } else {
        int sizes[] = {continuous ? 1 : actions, 1, 1, 1};
        policy->flat = make_puffernet(&weights, 1, obs, hidden, layers, sizes, continuous ? 4 : 1);
    }
    return policy;
}

void stock_reset(Stock *policy) {
    const float done = 1;
    mingru_zero_term(policy->flat ? policy->flat->mingru : policy->entities->mingru, &done);
}

int stock_step(Stock *policy, const float *obs, float *actions) {
    if (!policy || !obs || !actions) return 0;
    PufferNet *flat = policy->flat;
    AsteroidsNet *entities = policy->entities;
    if (!all_finite(obs, flat ? flat->encoder->input_dim : AE_OBS_SIZE)) return 0;
    if (flat) {
        linear(flat->encoder, (float *)obs);
    } else {
        asteroids_encode(entities, obs, NULL);
    }
    MinGRU *rnn = flat ? flat->mingru : entities->mingru;
    Linear *decoder = flat ? flat->decoder : entities->decoder;
    mingru(rnn, flat ? flat->encoder->output : entities->encoded);
    linear(decoder, rnn->output);
    if (!all_finite(decoder->output, decoder->output_dim)) return 0;

    if (flat && flat->is_continuous) {
        _gaussian_mean(decoder->output, actions, 1, flat->num_actions);
    } else {
        multidiscrete(flat ? flat->multidiscrete : entities->multidiscrete,
                      decoder->output, actions, 1, NULL);
    }
    return 1;
}
