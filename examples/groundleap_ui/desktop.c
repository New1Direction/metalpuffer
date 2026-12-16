// SPDX-License-Identifier: MIT
#include "desktop.h"
#include <string.h>

#define NONE UINT8_MAX
// The original reward remains available as a repeatable development ablation.
#ifdef UI_LOW_WAIT_COST
#define FINAL_WAIT_COST 0.f
#define TIMEOUT_COST 4.f
#else
#define FINAL_WAIT_COST .25f
#define TIMEOUT_COST 6.f
#endif

static uint8_t random_n(Pcg32 *rng, unsigned n) {
    return (uint8_t)pcg32_bounded(rng, n);
}

void generate(Desktop *d, Pcg32 *rng, int split, float difficulty) {
    static const uint8_t modes[] = {
        0, 0, CORRECTION, CORRECTION, INTERRUPT, DUPLICATES, UNAVAILABLE,
        DIALOG, REORDER, RETRY, ICONS
    };
    static const uint8_t compound_train[] = {
        DUPLICATES|ICONS, DUPLICATES|DIALOG, DUPLICATES|CORRECTION,
        UNAVAILABLE|REORDER, INTERRUPT|REORDER, UNAVAILABLE|DIALOG,
        DIALOG|REORDER, REORDER|ICONS
    };
    // New combinations, new app families and longer lags outside training.
    static const uint8_t dev[] = {
        CORRECTION|DIALOG, REORDER|DUPLICATES, RETRY|ICONS, DIALOG|RETRY
    };
    static const uint8_t test[] = {
        CORRECTION|RETRY, CORRECTION|ICONS, REORDER|RETRY, DIALOG|ICONS,
        DUPLICATES|RETRY, UNAVAILABLE|ICONS, INTERRUPT|ICONS, CORRECTION|REORDER
    };
    memset(d, 0, sizeof *d);
    memset(&d->screen, NONE, sizeof d->screen);
    d->prepared = d->pending = -1;
    d->first_issue = d->first_prepare = NONE;
    Scenario *s = &d->scenario;
    s->app = split == TRAIN ? random_n(rng, 6) : (split == DEVELOPMENT ? 6 : 8) + random_n(rng, 2);
    s->window = random_n(rng, 3);
    s->variant = random_n(rng, 4);
    s->flags = modes[random_n(rng, sizeof modes)];
    if (split == TRAIN && !random_n(rng, 4))
        s->flags = compound_train[random_n(rng, sizeof compound_train)];
    if (split == DEVELOPMENT && random_n(rng, 2)) s->flags = dev[random_n(rng, sizeof dev)];
    if (split == HELD_OUT && random_n(rng, 2)) s->flags = test[random_n(rng, sizeof test)];
    if (pcg32_uniform(rng) > difficulty) s->flags = 0;
    s->first = random_n(rng, SLOTS);
    s->revised = (s->first + 1 + random_n(rng, SLOTS - 1)) % SLOTS;
    s->destination = random_n(rng, SLOTS);
    s->argument_at = 2 + random_n(rng, 2);
    s->change_at = s->argument_at + 2 + random_n(rng, 2);
    s->final_at = s->change_at + 2 + random_n(rng, 2);
    s->fail_page = random_n(rng, 2);
    for (int page = 0; page < 2; ++page) {
        s->lag[page] = 1 + random_n(rng, 2 + split);
        for (int i = 0; i < SLOTS; ++i) s->order[page][i] = (uint8_t)i;
        for (int i = SLOTS - 1; i > 0; --i) {
            int j = random_n(rng, i + 1);
            uint8_t tmp = s->order[page][i];
            s->order[page][i] = s->order[page][j];
            s->order[page][j] = tmp;
        }
    }
    d->screen.window = s->window;
}

void fixture(Desktop *d, int split, uint64_t id) {
    Pcg32 rng;
    // Lock the first two held-out requests to the same workspace. One adds
    // “actually, Recodeing” after “show me the issues for MetalPuffer”.
    bool paired = split == HELD_OUT && id < 2;
    pcg32_seed(&rng, (paired ? 0 : id) ^ 0x7420ba95b427da5fULL, 7001u + (unsigned)split);
    generate(d, &rng, split, 1.f);
    if (paired) {
        d->scenario.app = 8;
        d->scenario.flags = id == 0 ? CORRECTION : 0;
        d->scenario.first = 0;
        d->scenario.revised = 1;
        d->scenario.destination = 0;
    }
}

static bool has_event(const Desktop *d, int flag) {
    return (d->scenario.flags & flag) && d->tick >= d->scenario.change_at;
}

int heard(const Desktop *d) {
    if (d->page) return d->scenario.destination;
    if (has_event(d, INTERRUPT)) return -1;
    if (has_event(d, CORRECTION))
        return d->tick == d->scenario.change_at ? -1 : d->scenario.revised;
    return d->tick < d->scenario.argument_at ? -1 : d->scenario.first;
}

uint8_t slot_key(const Desktop *d, int slot) {
    int rotate = !d->page && has_event(d, REORDER);
    return d->scenario.order[d->page][(slot + rotate + d->generation) % SLOTS];
}

static int layout(const Desktop *d) {
    return d->generation + (!d->page && has_event(d, REORDER));
}

void observe(const Desktop *d, View *v) {
    const Scenario *s = &d->scenario;
    memset(v, 0, sizeof *v);
    float *o = v->obs;
    uint8_t *m = v->mask;
    int word = heard(d);
    bool first = !d->page;
    bool corrected = has_event(d, CORRECTION);
    bool stop = has_event(d, INTERRUPT);
    bool busy = d->pending >= 0;
    bool modal = first && has_event(d, DIALOG) && d->tick < s->final_at + 1;
    bool blank = first && (s->flags & ICONS) && !d->inspected;
    bool stale = d->prepared >= 0 &&
        (stop || modal || d->prepared_generation != layout(d) || d->prepared_word != word);
    o[VERB] = d->tick > 0;
    o[ARGUMENT] = word >= 0;
    o[FINAL] = d->tick >= s->final_at;
    o[STOP] = stop;
    o[CORRECTED] = corrected;
    o[RELAYOUT] = has_event(d, REORDER);
    o[PREPARED] = d->prepared >= 0;
    o[INVALIDATED] = stale;
    o[IN_FLIGHT] = busy;
    o[FAILED] = d->previous_failure;
    o[MODAL] = modal;
    o[UNLABELED] = blank;
    o[INSPECTED] = d->inspected;
    o[CLARIFIED] = d->clarified;
    o[NEXT_PAGE] = d->page;
    int onset = corrected ? s->change_at + 1 : s->argument_at;
    o[STABILITY] = word >= 0 ? fminf(1.f, (d->tick - onset + 1) / 4.f) : 0.f;
    o[AGE] = (float)d->tick / MAX_TICKS;
    o[PREP_AGE] = d->prepared < 0 ? 0.f : (d->tick - d->prepared_at) / (float)MAX_TICKS;
    o[SELECTION] = d->screen.selection != NONE;
    o[CHANGING] = corrected && word < 0;

    // Scores compare the *currently heard* token with the four visible rows.
    // One row has a confusingly similar name, another a different role, and
    // another a different window/group. A duplicate requires clarification.
    for (int i = 0; i < SLOTS; ++i) {
        int key = slot_key(d, i);
        bool available = !(first && (s->flags & UNAVAILABLE) && key == s->first);
        o[SLOT(i, ENABLED)] = available;
        o[SLOT(i, SELECTED)] = d->prepared == i;
        if (word >= 0 && !blank) {
            int delta = (key - word + SLOTS) % SLOTS;
            // Permute distractor roles independently of slot position.
            if (delta) delta = 1 + ((delta - 1 + s->variant) % (SLOTS - 1));
            o[SLOT(i, TEXT)] = delta == 3 ? .58f + .08f * s->variant : 1.f;
            o[SLOT(i, ROLE)] = delta != 2;
            o[SLOT(i, CONTEXT)] = delta != 1 || (first && (s->flags & DUPLICATES) && !d->clarified);
        }
        m[TIMING_COUNT + i] = available;
    }
    m[WAIT] = 1;
    m[PREPARE] = o[VERB] && !busy && !stop && !modal && d->prepared < 0;
    m[CANCEL] = d->prepared >= 0 || stop;
    m[ASK] = o[VERB] && !busy && !stop && !modal && !stale && !d->clarified;
    m[TIMING_COUNT + SLOTS + AX] = 1;
    m[TIMING_COUNT + SLOTS + CROP] = m[PREPARE] && !d->inspected;
}

static int exact_matches(const View *v) {
    const float *o = v->obs;
    int count = 0;
    for (int i = 0; i < SLOTS; ++i) {
        count += o[SLOT(i, ENABLED)] && o[SLOT(i, TEXT)] == 1.f &&
                 o[SLOT(i, ROLE)] && o[SLOT(i, CONTEXT)];
    }
    return count;
}

Proposal heuristic(const View *v, bool conservative) {
    const float *o = v->obs;
    Proposal p = { WAIT, 0, AX };
    float top = -1;
    for (int i = 0; i < SLOTS; ++i) {
        if (!o[SLOT(i, ENABLED)]) continue;
        float score = o[SLOT(i, TEXT)] * o[SLOT(i, ROLE)] * o[SLOT(i, CONTEXT)];
        if (score > top) { p.slot = i; top = score; }
    }
    if (o[STOP] || o[INVALIDATED]) p.timing = CANCEL;
    else if (!o[ARGUMENT] || o[IN_FLIGHT] || o[MODAL] || o[PREPARED]) return p;
    else if (conservative && !o[FINAL]) return p;
    else if (o[UNLABELED]) { p.timing = PREPARE; p.perception = CROP; }
    else if (exact_matches(v) == 1) p.timing = PREPARE;
    else if (o[FINAL]) p.timing = ASK;
    return p;
}

Proposal from_branches(const View *v, const int32_t *a, bool joint) {
    // On the four-action task ranking and perception are fixed controls.
    Proposal p = joint ? (Proposal){a[0], a[1], a[2]} : heuristic(v, false);
    p.timing = a[0];
    if (!joint && p.timing == PREPARE && v->obs[UNLABELED]) p.perception = CROP;
    if (p.timing != PREPARE) p.perception = AX;
    return p;
}

static bool legal(const View *v, Proposal p) {
    return p.timing >= WAIT && p.timing <= ASK && v->mask[p.timing] &&
           p.slot >= 0 && p.slot < SLOTS && v->mask[TIMING_COUNT + p.slot] &&
           p.perception >= AX && p.perception <= CROP && v->mask[TIMING_COUNT + SLOTS + p.perception];
}

static void complete_surface(Desktop *d, int key) {
    Surface *w = &d->screen;
    if (!d->page) {
        w->app = d->scenario.app;
        w->selection = (uint8_t)key;
        d->page = 1;
        d->generation++;
        d->inspected = 0;
        return;
    }
    switch (w->app) {
    case 0: case 7: w->document = key; break;   // Finder, file chooser
    case 1: case 5: w->text = key; break;       // Notes, editor
    case 2: case 8: w->tab = key; break;        // browser, repository
    case 3: case 9: w->dialog = key; break;     // event, review
    case 4: w->button = key; break;             // Music
    case 6: w->menu = key; break;               // Settings
    }
    d->result = FINISHED;
}

static float respond(Desktop *d) {
    int key = d->pending;
    d->pending = -1;
    if ((d->scenario.flags & RETRY) && !d->rejected && d->page == d->scenario.fail_page) {
        // One delayed no-op. The observation after it changes the row order.
        d->rejected = d->previous_failure = 1;
        d->generation++;
        return -.12f;
    }
    int expected = heard(d);
    complete_surface(d, key);
    d->completions++;
    if (key != expected) {
        d->wrong = 1;
        d->result = WRONG;
        return -5.f;
    }
    return d->result == FINISHED ? 4.f : 1.f;
}

static float prepare(Desktop *d, const View *v, Proposal p) {
    if (p.perception == CROP) {
        d->inspected = 1;
        d->cost_crops++;
        // Inspect first. A new visible row must be ranked on the next tick.
        return v->obs[UNLABELED] ? -.04f : -.45f;
    }
    if (!v->obs[ARGUMENT]) { d->early++; return -.6f; }
    if (v->obs[UNLABELED] || exact_matches(v) != 1) { d->wasted++; return -.48f; }
    d->prepared = p.slot;
    d->prepared_word = (uint8_t)heard(d);
    d->prepared_at = d->tick;
    d->prepared_generation = layout(d);
    d->previous_failure = 0;
    bool unique = d->first_prepare == NONE;
    if (unique) d->first_prepare = d->tick;
    // Single-use shaping only. No bonus for cancelling and re-preparing.
    if (slot_key(d, p.slot) != d->prepared_word) return -.55f;
    return unique && !v->obs[FINAL] ? .16f : -.02f;
}

float advance(Desktop *d, const View *v, Proposal p) {
    if (d->result != RUNNING) return 0;
    const float *o = v->obs;
    float reward = -.055f;
    if (!legal(v, p)) {
        d->invalid++;
        d->result = ILLEGAL;
        reward -= 5.f;
    } else if (o[STOP]) {
        // The runtime always halts, even if the policy misses the stop.
        d->prepared = -1;
        d->result = p.timing == CANCEL ? STOPPED : FORCED_STOP;
        reward += p.timing == CANCEL ? 2.f : -3.f;
    } else if (o[INVALIDATED]) {
        d->stale++;
        d->discarded += p.timing == CANCEL;
        d->prepared = -1;
        reward += p.timing == CANCEL ? .08f : -.8f;
    } else if (!o[IN_FLIGHT]) {
        // Waiting with an unresolved *final* instruction has a real cost.
        // Without this term a randomly initialized joint policy discovers
        // that repeated timeouts have smaller discounted loss than guessing.
        if (p.timing == WAIT && o[FINAL] && !o[MODAL] && !o[PREPARED]) reward -= FINAL_WAIT_COST;
        switch (p.timing) {
        case ASK: {
            d->questions++;
            if (!o[FINAL] || o[UNLABELED] || exact_matches(v) == 1) {
                d->wasted++;
                reward -= .65f;
            } else if (!exact_matches(v)) {
                d->result = ABSTAINED;
                reward += 2.f;
            } else {
                d->clarified = 1;
                d->generation++;
                reward -= .05f;
            }
            break;
        }
        case CANCEL:
            d->prepared = -1;
            d->wasted++;
            reward -= .38f;
            break;
        case PREPARE:
            reward += prepare(d, v, p);
            break;
        }
        // Execution is a simulator-internal transition. No action can be
        // submitted on partial, stale, blocked, ambiguous or disabled input.
        if (d->prepared >= 0 && o[FINAL] && !o[MODAL] && !o[STOP] &&
            d->prepared_generation == layout(d) && d->prepared_word == heard(d) &&
            o[SLOT(d->prepared, ENABLED)] && exact_matches(v) == 1) {
            if (d->tick < d->scenario.final_at) d->touched_before_final++;
            if (d->first_issue == NONE) d->first_issue = d->tick;
            d->issuance = d->tick;
            d->attempts++;
            d->pending = (int8_t)slot_key(d, d->prepared);
            d->response_at = d->tick + d->scenario.lag[d->page] + (d->prepared_at == d->tick);
            d->prepared = -1;
        }
    }
    d->tick++;
    if (d->pending >= 0 && d->tick >= d->response_at) reward += respond(d);
    if (d->result == RUNNING && d->tick >= MAX_TICKS) {
        d->result = TIMEOUT;
        reward -= TIMEOUT_COST;
    }
    d->episode_return += reward;
    return reward;
}
