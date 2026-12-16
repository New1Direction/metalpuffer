// SPDX-License-Identifier: MIT
// A closed synthetic environment. No callback can see a host window, file or input device.
#ifndef GROUNDLEAP_DESKTOP_H
#define GROUNDLEAP_DESKTOP_H
#include "envs/plugin_abi.h"

enum { SLOTS = 4, MAX_TICKS = 28, TICK_MS = 100 };
enum { WAIT, PREPARE, CANCEL, ASK, TIMING_COUNT };
enum { AX, CROP };
enum { TRAIN, DEVELOPMENT, HELD_OUT };
enum {
    CORRECTION = 1, INTERRUPT = 2, DUPLICATES = 4, UNAVAILABLE = 8,
    DIALOG = 16, REORDER = 32, RETRY = 64, ICONS = 128
};
enum { RUNNING, FINISHED, STOPPED, FORCED_STOP, ABSTAINED, WRONG, TIMEOUT, ILLEGAL };

// Only this view and its legal masks go to an actor. No intent ID, scenario,
// RNG, reference action, reward, event time or future word is an actor input.
enum {
    VERB, ARGUMENT, FINAL, STOP, CORRECTED, RELAYOUT, PREPARED, INVALIDATED,
    IN_FLIGHT, FAILED, MODAL, UNLABELED, INSPECTED, CLARIFIED, NEXT_PAGE, STABILITY,
    AGE, PREP_AGE, SELECTION, CHANGING, SLOT_BASE
};
enum { TEXT, ROLE, CONTEXT, ENABLED, SELECTED, SLOT_WIDTH };
enum { OBS = SLOT_BASE + SLOTS * SLOT_WIDTH, ACTORS = TIMING_COUNT + SLOTS + 2 };
#define SLOT(i, feature) (SLOT_BASE + (i) * SLOT_WIDTH + (feature))
typedef struct {
    float obs[OBS];
    uint8_t mask[ACTORS];  // timing[4], slot[4], perception[2]
} View;
typedef struct { int32_t timing, slot, perception; } Proposal;

// All conditions are sampled at reset. Policy-dependent RNG consumption would
// make paired counterfactual rollouts diverge for reasons unrelated to policy.
typedef struct {
    uint8_t app, window, flags, first, revised, destination;
    uint8_t argument_at, change_at, final_at, lag[2], fail_page;
    uint8_t order[2][SLOTS], variant;
} Scenario;

typedef struct {
    uint8_t app, window, selection, tab, document, text, menu, button, dialog;
} Surface;
typedef struct {
    Scenario scenario;
    Surface screen;
    uint8_t tick, page, result, generation;
    uint8_t prepared_at, prepared_generation, prepared_word, inspected, clarified;
    int8_t prepared, pending;
    uint8_t response_at, issuance, first_issue, previous_failure, rejected;
    uint8_t cost_crops, questions, wasted, stale, discarded, invalid, early, wrong;
    uint8_t attempts, completions, first_prepare, touched_before_final;
    float episode_return;
} Desktop;

typedef struct { Pcg32 rng; Desktop d; } UIState;

void generate(Desktop *d, Pcg32 *rng, int split, float difficulty);
void fixture(Desktop *d, int split, uint64_t id);
void observe(const Desktop *d, View *v);
Proposal heuristic(const View *v, bool conservative);
Proposal from_branches(const View *v, const int32_t *a, bool joint);
float advance(Desktop *d, const View *v, Proposal action);
uint8_t slot_key(const Desktop *d, int slot);
int heard(const Desktop *d);
void mp_plugin_init(void *, float *, float *, uint8_t *, uint32_t, uint64_t, float);
MPPluginSpec mp_plugin_spec(void);
void mp_plugin_step(const PufferEnv *, uint32_t, uint32_t);
void mp_plugin_render(const void *, uint8_t *, uint32_t, uint32_t, float);
#endif
