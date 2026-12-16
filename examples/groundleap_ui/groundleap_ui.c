// SPDX-License-Identifier: MIT
// metalpuffer C11 ABI v3. Each row owns its state. No globals, I/O or heap allocation.
#include "desktop.h"
#include <string.h>

#ifndef UI_JOINT
#define UI_JOINT 0
#endif
#define HEAD_DIM (UI_JOINT ? ACTORS : TIMING_COUNT)

MPPluginSpec mp_plugin_spec(void) {
    return (MPPluginSpec) {
        .abi_version = MP_PLUGIN_ABI_VERSION,
        .name = UI_JOINT ? "groundleap_ui_joint" : "groundleap_ui",
        .obs_dim = OBS,
        .action_type = UI_JOINT ? ACT_MULTIDISCRETE : ACT_DISCRETE,
        .action_branches = UI_JOINT ? 3 : 1,
        .branch_sizes = {TIMING_COUNT, UI_JOINT ? SLOTS : 0, UI_JOINT ? 2 : 0},
        .agents_per_env = 1,
        .state_bytes_per_agent = sizeof(UIState),
        .has_action_mask = 1,
        .num_custom_metrics = 4,
        .metric_names = {"resolved", "wrong", "wasted", "crops"}
    };
}

static void emit(const UIState *s, float *obs, uint8_t *mask, uint32_t i) {
    View v;
    observe(&s->d, &v);
    memcpy(obs + (size_t)i * OBS, v.obs, sizeof v.obs);
    if (mask) memcpy(mask + (size_t)i * HEAD_DIM, v.mask, HEAD_DIM);
}

void mp_plugin_init(void *states, float *obs, float *critic, uint8_t *mask,
                    uint32_t n, uint64_t seed, float difficulty) {
    (void)critic;
    UIState *rows = states;
    for (uint32_t i = 0; i < n; ++i) {
        pcg32_seed(&rows[i].rng, seed + 747796405ULL * i, i + 17ULL);
        generate(&rows[i].d, &rows[i].rng, TRAIN, difficulty);
        emit(&rows[i], obs, mask, i);
    }
}

void mp_plugin_step(const PufferEnv *env, uint32_t start, uint32_t count) {
    UIState *rows = env->state;
    for (uint32_t i = start; i < start + count; ++i) {
        Desktop *d = &rows[i].d;
        View current;
        observe(d, &current);
        const int32_t *a = env->actions + (size_t)i * env->action_stride;
        Proposal p = from_branches(&current, a, UI_JOINT);
        env->rewards[i] = advance(d, &current, p);
        bool done = d->result != RUNNING;
        env->terminals[i] = done && d->result != TIMEOUT;
        env->truncations[i] = d->result == TIMEOUT;
        env->dones_f32[i] = done;
        if (done) {
            bool resolved = d->result == FINISHED || d->result == STOPPED || d->result == ABSTAINED;
            puffer_record_episode_m(env->stats, d->episode_return, d->tick, resolved,
                                    d->wrong, d->wasted + d->early, d->cost_crops);
            generate(d, &rows[i].rng, TRAIN, env->difficulty);
        }
        emit(&rows[i], env->observations, env->action_masks, i);
    }
}

// 64x64 replay thumbnail. The renderer uses public observations only.
static void rect(uint8_t *rgba, uint32_t w, uint32_t h,
                 int x, int y, int width, int height, unsigned rgb) {
    for (uint32_t j = h * y / 64; j < h * (y + height) / 64 && j < h; ++j)
        for (uint32_t i = w * x / 64; i < w * (x + width) / 64 && i < w; ++i) {
            uint8_t *p = rgba + ((size_t)j * w + i) * 4;
            p[0] = rgb >> 16; p[1] = rgb >> 8; p[2] = rgb; p[3] = 255;
        }
}

void mp_plugin_render(const void *state, uint8_t *rgba, uint32_t w, uint32_t h, float difficulty) {
    (void)difficulty;
    View v;
    observe(&((const UIState *)state)->d, &v);
    const float *o = v.obs;
    rect(rgba, w, h, 0, 0, 64, 64, 0x0d1d2c);
    rect(rgba, w, h, 4, 5, 56, 46, 0x1b3546);
    rect(rgba, w, h, 7, 8, 2, 2, 0xff7958);
    rect(rgba, w, h, 11, 8, 2, 2, 0xf9c66c);
    rect(rgba, w, h, 15, 8, 2, 2, 0x37d9a6);
    rect(rgba, w, h, o[NEXT_PAGE] ? 40 : 25, 7, 14, 4, 0x66bde0);
    for (int i = 0; i < SLOTS; ++i) {
        int y = 14 + i * 9;
        bool active = o[SLOT(i, SELECTED)];
        unsigned color = o[SLOT(i, ENABLED)] ? 0xcadce6 : 0x687785;
        unsigned swatch = o[SLOT(i, ROLE)] && o[SLOT(i, CONTEXT)] ? 0x46deb8 : 0x6d8098;
        rect(rgba, w, h, 7, y, 50, 7, active ? 0x207b78 : 0x24475a);
        rect(rgba, w, h, 9, y+2, 3, 3, swatch);
        rect(rgba, w, h, 15, y+3, 5 + (int)(29 * o[SLOT(i, TEXT)]), 1, color);
        if (active) rect(rgba, w, h, 52, y+2, 3, 3, o[INVALIDATED] ? 0xf25f54 : 0xffe777);
    }
    unsigned status = o[STOP] ? 0xff5252 : o[IN_FLIGHT] ? 0x72beff : o[FINAL] ? 0x37d9a6 : 0xffbd56;
    rect(rgba, w, h, 5, 55, o[FINAL] ? 54 : 2 + (int)(38 * o[STABILITY]), 3, status);
    if (o[MODAL]) {
        rect(rgba, w, h, 13, 21, 38, 19, 0xf0ebdc);
        rect(rgba, w, h, 30, 25, 3, 6, 0xa23410);
        rect(rgba, w, h, 30, 33, 3, 2, 0xa23410);
    }
}
