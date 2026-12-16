// SPDX-License-Identifier: MIT
// Standalone evaluator/BC data recorder. The simulator does not depend on this file.
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include "desktop.h"
#include "runtime/puffernet.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

typedef struct {
    MPInferNet net;
    MPInferState memory;
    bool joint, greedy, stale, conservative, random;
    Pcg32 rng;
} Policy;

static void require(bool condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "groundleap_ui: %s\n", message);
        exit(2);
    }
}

static uint64_t now_ns(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static void load(Policy *p, const char *file) {
    memset(p, 0, sizeof *p);
    if (!strcmp(file, "rules")) { p->greedy = true; return; }
    if (!strcmp(file, "final")) { p->conservative = true; return; }
    if (!strcmp(file, "idle")) { p->stale = true; return; }
    if (!strcmp(file, "random")) { p->random = true; return; }
    require(mp_infer_load_mpw(file, &p->net), "unable to load exported weights");
    MPInferHeader *h = &p->net.hdr;
    p->joint = h->action_branches == 3;
    require(h->arch_type == MP_INFER_ARCH_MLP && !h->conv_c_in && !h->entity_ego &&
        h->obs_dim == OBS && (h->action_branches == 1 || p->joint)
        && h->actor_out_dim == (p->joint ? ACTORS : TIMING_COUNT)
        && h->action_type == (p->joint ? ACT_MULTIDISCRETE : ACT_DISCRETE)
        && h->branch_sizes[0] == TIMING_COUNT
        && (!p->joint || (h->branch_sizes[1] == SLOTS && h->branch_sizes[2] == 2)),
        "incompatible action or observation shape");
    require(mp_infer_state_init(&p->net, &p->memory, 1), "insufficient memory");
}

static void release(Policy *p) {
    mp_infer_state_free(&p->memory);
    mp_infer_free(&p->net);
}

static int sample(Pcg32 *rng, const uint8_t *mask, int length) {
    int i;
    do i = (int)pcg32_bounded(rng, length); while (!mask[i]);
    return i;
}

static Proposal choose(Policy *p, const View *v, bool reset) {
    if (p->conservative || p->greedy) return heuristic(v, p->conservative);
    if (p->stale) {
        Proposal x = {WAIT, 0, AX};
        while (!v->mask[TIMING_COUNT + x.slot]) ++x.slot;
        return x;
    }
    if (p->random) {
        int32_t a[3];
        a[0] = sample(&p->rng, v->mask, TIMING_COUNT);
        a[1] = sample(&p->rng, v->mask + TIMING_COUNT, SLOTS);
        a[2] = sample(&p->rng, v->mask + TIMING_COUNT + SLOTS, 2);
        return from_branches(v, a, true);
    }
    MPInferOut out;
    mp_infer_step_masked(&p->net, &p->memory, v->obs, v->mask, reset, 1, &out);
    for (uint32_t i = 0; i < p->net.hdr.actor_out_dim; ++i)
        require(isfinite(out.head_out[i]), "non-finite logit");
    return from_branches(v, out.actions_i32, p->joint);
}

// The teacher sees View only. Demonstrations are sampled from train families.
static void demos(const char *file, bool joint, uint64_t seed, unsigned count) {
    unsigned branches = joint ? 3 : 1;
    unsigned width = joint ? ACTORS : TIMING_COUNT;
    MPDemoHeader h = {
        .magic = 0x4D50444D, .version = 1, .obs_dim = OBS,
        .action_type = joint ? ACT_MULTIDISCRETE : ACT_DISCRETE, .action_branches = branches,
        .branch_sizes = {TIMING_COUNT, joint ? SLOTS : 0, joint ? 2 : 0},
        .actor_out_dim = width, .has_masks = 1, .num_transitions = count
    };
    float *obs = calloc((size_t)count * OBS, sizeof(float));
    float *done = calloc(count, sizeof(float));
    uint32_t *acts = calloc((size_t)count * branches, sizeof(uint32_t));
    uint8_t *masks = calloc((size_t)count * width, 1);
    require(obs && done && acts && masks, "insufficient memory for demonstrations");
    Pcg32 rng;
    pcg32_seed(&rng, seed, 8093);
    Desktop d;
    generate(&d, &rng, TRAIN, 1.f);
    unsigned counts[TIMING_COUNT] = {0};
    for (unsigned i = 0; i < count; ++i) {
        if (d.result) generate(&d, &rng, TRAIN, 1.f);
        View v;
        observe(&d, &v);
        memcpy(&obs[(size_t)i * OBS], v.obs, sizeof v.obs);
        memcpy(&masks[(size_t)i * width], v.mask, width);
        done[i] = !d.tick;
        Proposal p = heuristic(&v, false);
        counts[p.timing]++;
        acts[branches*i] = p.timing;
        if (joint) { acts[branches*i+1] = p.slot; acts[branches*i+2] = p.perception; }
        advance(&d, &v, p);
        require(!d.invalid && !d.wrong, "bad teacher demonstration");
    }
    FILE *fp = fopen(file, "wb");
    require(fp && fwrite(&h, sizeof h, 1, fp) == 1
        && fwrite(obs, OBS * sizeof(float), count, fp) == count
        && fwrite(done, sizeof(float), count, fp) == count
        && fwrite(acts, branches * sizeof(uint32_t), count, fp) == count
        && fwrite(masks, width, count, fp) == count && !fclose(fp), "cannot write demonstrations");
    printf("{\"transitions\":%u,\"action_counts\":[%u,%u,%u,%u]}\n",
           count, counts[0], counts[1], counts[2], counts[3]);
    free(obs); free(done); free(acts); free(masks);
}

static const char codec[] = "0123456789ABCDEFGHIJKLMNOPQRSTUV";

static char encode(Proposal p) {
    return codec[(p.timing * SLOTS + p.slot) * 2 + p.perception];
}

static Proposal decode(char c) {
    const char *end = strchr(codec, c);
    require(c && end, "malformed replay action");
    int n = (int)(end - codec);
    return (Proposal){n / (2*SLOTS), (n/2) % SLOTS, n % 2};
}

static void episode(Policy *p, int split, unsigned id, const char *tape) {
    Desktop d;
    fixture(&d, split, id);
    if (p) pcg32_seed(&p->rng, split == HELD_OUT && id < 2 ? 0 : id, 127);
    char actions[MAX_TICKS + 1] = {0};
    const Scenario *s = &d.scenario;
    printf("{\"v\":1,\"id\":%u,\"split\":%d,\"app\":%u,\"window\":%u,\"conditions\":%u,"
           "\"start\":%u,\"revision\":%u,\"destination\":%u,\"final\":%u,\"event\":%u,"
           "\"argument_at\":%u,\"fail_page\":%u,\"lags\":[%u,%u],\"frames\":[",
           id, split, s->app, s->window, s->flags, s->first, s->revised, s->destination,
           s->final_at, s->change_at, s->argument_at, s->fail_page, s->lag[0], s->lag[1]);
    while (!d.result) {
        View v;
        observe(&d, &v);
        Proposal a = tape ? decode(tape[d.tick]) : choose(p, &v, !d.tick);
        require((unsigned)a.timing < TIMING_COUNT && (unsigned)a.slot < SLOTS &&
                (unsigned)a.perception <= CROP, "action outside branch");
        actions[d.tick] = encode(a);
        int target = slot_key(&d, a.slot);
        unsigned mask = 0;
        for (int i = 0; i < ACTORS; ++i) mask |= (unsigned)v.mask[i] << i;
        // Each row stores enough evidence for independent checks. No scorer
        // fields, rewards or future information are ever input to choose().
        printf("%s[%d,%u,%u,%u,%d,%d,%d,%d,%d,%u,%u,%u,%u,",
               d.tick ? "," : "", heard(&d), d.page, d.generation, mask,
               a.timing, a.slot, a.perception, target, d.prepared,
               (unsigned)v.obs[INVALIDATED], (unsigned)v.obs[MODAL],
               (unsigned)v.obs[UNLABELED], (unsigned)v.obs[STOP]);
        uint8_t attempts = d.attempts;
        uint8_t completed = d.completions;
        int before = d.pending;
        int prepared = d.prepared >= 0 ? slot_key(&d, d.prepared) : -1;
        advance(&d, &v, a);
        int issued = d.attempts != attempts ? (prepared >= 0 ? prepared : target) : -1;
        int applied = d.completions != completed ? (before >= 0 ? before : issued) : -1;
        int cached = d.prepared < 0 ? -1 : slot_key(&d, d.prepared);
        printf("%d,%d,%d,%u,%u]", issued, applied, cached, d.clarified, d.rejected);
    }
    if (tape) require(!tape[d.tick], "extra actions after terminal");
    Surface *w = &d.screen;
    printf("],\"tape\":\"%s\",\"screen\":[%u,%u,%u,%u,%u,%u,%u,%u,%u],"
           "\"result\":%u,\"invalid\":%u,\"early\":%u,\"wasted\":%u,\"return\":%.6f}\n",
           actions, w->app, w->window, w->selection, w->tab, w->document, w->text,
           w->menu, w->button, w->dialog, d.result, d.invalid, d.early, d.wasted, d.episode_return);
}

static int compare_ns(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void benchmark(const char *path) {
    enum { N = 20000 };
    uint64_t *samples = calloc(N, sizeof *samples);
    require(samples != NULL, "insufficient memory for timings");
    Policy p;
    uint64_t start = now_ns();
    load(&p, path);
    uint64_t load_ns = now_ns() - start;
    Desktop d;
    uint32_t id = 0;
    fixture(&d, DEVELOPMENT, id++);
    for (int i = -400; i < N; ++i) {
        View v;
        if (d.result) fixture(&d, DEVELOPMENT, id++);
        observe(&d, &v);
        uint64_t a = now_ns();
        Proposal action = choose(&p, &v, !d.tick);
        uint64_t elapsed = now_ns() - a;
        if (i >= 0) samples[i] = elapsed;
        advance(&d, &v, action);
    }
    uint64_t total = 0;
    for (int i = 0; i < N; ++i) total += samples[i];
    qsort(samples, N, sizeof(uint64_t), compare_ns);
    struct rusage usage;
    require(!getrusage(RUSAGE_SELF, &usage), "no resource statistics");
    uint64_t rss = (uint64_t)usage.ru_maxrss;
#ifndef __APPLE__
    rss *= 1024;
#endif
    printf("{\"n\":%d,\"mean_ns\":%.2f,\"peak_rss_bytes\":%" PRIu64 ",\"load_ns\":%" PRIu64 ",\"p50_ns\":%" PRIu64
           ",\"p95_ns\":%" PRIu64 ",\"p99_ns\":%" PRIu64 "}\n",
           N, (double)total / N, rss, load_ns, samples[N/2], samples[95*N/100], samples[99*N/100]);
    release(&p);
    free(samples);
}

static unsigned number(const char *s) {
    char *tail;
    long value = strtol(s, &tail, 10);
    require(*s && !*tail && value >= 0 && value <= 1000000, "invalid number");
    return (unsigned)value;
}

int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1], "demos")) {
        require(!strcmp(argv[2], "joint") || !strcmp(argv[2], "timing"), "unknown policy");
        demos(argv[3], !strcmp(argv[2], "joint"), number(argv[4]), number(argv[5]));
    } else if (argc == 5 && !strcmp(argv[1], "evaluate")) {
        Policy p;
        load(&p, argv[2]);
        unsigned split = number(argv[3]), count = number(argv[4]);
        require(split <= HELD_OUT, "invalid split");
        for (unsigned i = 0; i < count; ++i) episode(&p, split, i, NULL);
        release(&p);
    } else if (argc == 2 && !strcmp(argv[1], "replay")) {
        unsigned split, id;
        char tape[32];
        int rc;
        while ((rc = scanf("%u %u %31s", &split, &id, tape)) == 3) {
            require(split <= HELD_OUT && strlen(tape) <= MAX_TICKS, "invalid replay");
            episode(NULL, split, id, tape);
        }
        require(rc == EOF, "malformed replay");
    } else if (argc == 3 && !strcmp(argv[1], "bench")) {
        benchmark(argv[2]);
    } else {
        fprintf(stderr, "Usage: rollout demos timing|joint FILE SEED COUNT | evaluate POLICY SPLIT N | replay | bench POLICY\n");
        return 2;
    }
    return 0;
}
