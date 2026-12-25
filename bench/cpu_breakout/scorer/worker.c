// Single-episode CPU evaluator for the fixed Breakout protocol. The C
// reference uses global arrays, so each worker has its own address space.
#define _DARWIN_C_SOURCE
#include "breakout_ref.h"
#include "eval_policy.h"
#include "eval_protocol.h"
#include <errno.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef MS_LANES
#define MS_LANES 4
#endif
enum { GAMES = 1024, LANES = MS_LANES };
_Static_assert(LANES % 4 == 0 && LANES <= 16, "batches of four");
#include "policy.h"

typedef struct { int32_t lane, score, frames, steps, capped; } Row;
_Static_assert(sizeof(Row) == 20, "check the Python reader");
#ifdef MS_LOAD_TRACE
// Separate, untimed probe only. No assignment data in the timed binaries.
typedef struct { uint32_t owner, slot, begin; } Assignment;
typedef struct { uint32_t widths[LANES+1]; } Distribution;
static unsigned owner, cycle;
static Distribution activity;
#endif

typedef struct {
    atomic_uint next;
    Row rows[GAMES];
#ifdef MS_LOAD_TRACE
    Assignment lanes[GAMES];
    Distribution load[32];
#endif
} Shared;

int init_games(uint64_t seed);
void reset_slot(unsigned i, unsigned game, float* obs);
void step_slots(const float* actions, float* obs);

#ifdef CHECK_BITS
#include "check.h"
#endif

static int take(Shared* s, unsigned slot, unsigned* game, float* obs) {
    *game = atomic_fetch_add_explicit(&s->next, 1u, memory_order_relaxed);
    if (*game >= GAMES) return 0;
#ifdef MS_LOAD_TRACE
    s->lanes[*game] = (Assignment){owner,slot,cycle};
#endif
    reset_slot(slot, *game, obs);
    return 1;
}

static int work(Shared* s, const char* spec, uint64_t seed) {
    const char* conf = "bench/cross-platform/reference/pufferlib/config/default.ini";
    const char* env = "bench/cross-platform/reference/pufferlib/config/breakout.ini";
    if (bref_create(LANES, conf, env)) return 2;
    BrefConfig cfg;
    bref_get_config(&cfg);
    if (cfg.num_bricks != 108 || cfg.frameskip != 3) return 2;
    char err[1024] = {0};
    Scorer net = {0};
    if (!open_scorer(&net, spec, err, sizeof(err))) {
        fprintf(stderr, "cannot load policy: %s\n", err);
        return 2;
    }
    float obs[LANES*EVAL_OBS] = {0}, logits[LANES*EVAL_ACTIONS], actions[LANES];
    uint8_t first[LANES];
    unsigned game[LANES];
    unsigned steps[LANES] = {0};
    unsigned left = 0;
#ifdef CHECK_BITS
    check_init(&net,spec);
#endif
    for (int i=0; i<LANES; ++i) {
        first[i] = 1;
        left += take(s, i, &game[i], obs);
    }
    while (left) {
#ifdef MS_LOAD_TRACE
        ++activity.widths[left];
        ++cycle;
#endif
        forward(&net, obs, first, logits);
#ifdef CHECK_BITS
        check_policy(&net, obs, first, logits);
#endif
        for (int i = 0; i < LANES; ++i) {
            actions[i] = 0;
            if (game[i] >= GAMES) continue;
            const float* l = logits + EVAL_ACTIONS*i;
            if (!eval_logits_finite(l)) return 3;
            double draw = eval_unit_draw(seed, game[i], steps[i]);
            actions[i] = (float)eval_sample_action(l, draw);
#ifdef CHECK_BITS
            if (net.fallback || actions[i] != eval_sample_action(expected_heads[i].head_out, draw))
                return 77;
#endif
        }
        step_slots(actions, obs);
        const float* terminal = bref_terminals();
        for (int i = 0; i < LANES; ++i) {
            unsigned lane = game[i];
            if (lane >= GAMES) continue;
            first[i] = 0;
            ++steps[i];
            if (terminal[i] > 0.5f) {
                BrefLog log;
                bref_get_log(i, &log);
                if (log.n != 1) return 4;
                s->rows[lane] = (Row){lane, (int)log.score, (int)log.episode_length, steps[i], 0};
            } else if (steps[i] == EVAL_DEFAULT_MAX_STEPS) {
                BrefState state;
                bref_get_state(i, &state);
                s->rows[lane] = (Row){lane, state.score, state.tick, steps[i], 1};
            } else continue;
            steps[i] = 0;
            first[i] = 1;
            if (!take(s, i, &game[i], obs)) --left;
        }
    }
#ifdef CHECK_BITS
    check_free(&net);
#endif
#ifdef MS_LOAD_TRACE
    s->load[owner] = activity;
#endif
    close_scorer(&net);
    bref_destroy();
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    errno = 0;
    char* end = NULL;
    uint64_t seed = strtoull(argv[2], &end, 10);
    if (errno || argv[2] == end || *end || *argv[2] == '-') return 2;
    long count = strtol(argv[3], &end, 10);
    if (errno || *end || count < 1 || count > 32) return 2;
    if (!init_games(seed)) return 3;
    Shared* s = mmap(NULL, sizeof(*s), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANON, -1, 0);
    if (s == MAP_FAILED) return 2;
    atomic_init(&s->next, 0);
    if (!atomic_is_lock_free(&s->next)) return 2;
    int started = 0, rc = 0;
    for (int i = 0; i < count; ++i) {
        pid_t pid = fork();
        if (pid < 0) { rc = 4; break; }
        if (!pid) {
#ifdef MS_LOAD_TRACE
            owner = (unsigned)i;
#endif
            _exit(work(s, argv[1], seed));
        }
        started++;
    }
    while (started) {
        int result;
        if (wait(&result) == -1) {
            if (errno == EINTR) continue;
            return 4;
        }
        if (!WIFEXITED(result) || WEXITSTATUS(result)) rc = 4;
        --started;
    }
    if (!rc && (fwrite(s->rows, sizeof(Row), GAMES, stdout) != GAMES || fflush(stdout))) rc = 5;
#ifdef MS_LOAD_TRACE
    if (!rc && (fwrite(s->lanes, sizeof(Assignment), GAMES, stdout) != GAMES ||
                fwrite(s->load, sizeof(Distribution), count, stdout) != (size_t)count ||
                fflush(stdout))) rc = 5;
#endif
    munmap(s, sizeof(*s));
    return rc;
}
