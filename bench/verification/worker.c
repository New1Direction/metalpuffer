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

enum { GAMES = 1024, LANES = 4 };

typedef struct { int32_t lane, score, frames, steps, capped; } Row;
_Static_assert(sizeof(Row) == 20, "check the Python reader");
typedef struct {
    atomic_uint next;
    Row rows[GAMES];
} Shared;

static int group(Shared* shared, EvalPolicy* net, uint64_t seed, unsigned base) {
    for (int i = 0; i < LANES; ++i) {
        bref_set_log(i, &(BrefLog){0});
        BrefState s;
        bref_get_state(i, &s);
        s.rng = eval_env_rng(seed, base+i);
        bref_set_state(i, &s);
    }
    bref_reset_all();
    float obs[LANES*EVAL_OBS], logits[LANES*EVAL_ACTIONS], actions[LANES];
    uint8_t first[LANES], active[LANES];
    memset(first, 1, sizeof(first));
    memset(active, 1, sizeof(active));
    unsigned left = LANES;
    for (int t = 0; left && t < EVAL_DEFAULT_MAX_STEPS; ++t) {
        const uint16_t* bits = bref_obs_bits();
        for (int j = 0; j < LANES*EVAL_OBS; j++) {
            uint32_t v = (uint32_t)bits[j] << 16;
            memcpy(obs+j, &v, sizeof(v));
        }
        eval_policy_forward(net, obs, first, logits);
        for (int i = 0; i < LANES; ++i) {
            const float* l = logits + EVAL_ACTIONS*i;
            if (active[i] && !eval_logits_finite(l)) return 3;
            actions[i] = active[i] ? (float)eval_sample_action(l, eval_unit_draw(seed, base+i, t)) : 0;
        }
        bref_step_all(actions);
        const float* terminal = bref_terminals();
        for (int i = 0; i < LANES; ++i) {
            first[i] = terminal[i] > 0.5f;
            if (!active[i]) continue;
            BrefLog log;
            bref_get_log(i, &log);
            if (log.n > 0) {
                shared->rows[base+i] = (Row){base+i, (int)log.score, (int)log.episode_length, t+1, 0};
            } else if (t+1 == EVAL_DEFAULT_MAX_STEPS) {
                BrefState s;
                bref_get_state(i, &s);
                shared->rows[base+i] = (Row){base+i, s.score, s.tick, t+1, 1};
            } else continue;
            active[i] = 0;
            left--;
        }
    }
    return left ? 4 : 0;
}

static int work(Shared* s, const char* spec, uint64_t seed) {
    const char* conf = "bench/cross-platform/reference/pufferlib/config/default.ini";
    const char* env = "bench/cross-platform/reference/pufferlib/config/breakout.ini";
    if (bref_create(LANES, conf, env)) return 2;
    char err[1024] = {0};
    EvalPolicyOptions opt = {32, 1};
    EvalPolicy* net = eval_policy_open(spec, LANES, &opt, err, sizeof(err));
    if (!net) {
        fprintf(stderr, "cannot load policy: %s\n", err);
        return 2;
    }
    for (;;) {
        unsigned base = atomic_fetch_add_explicit(&s->next, LANES, memory_order_relaxed);
        if (base >= GAMES) break;
        int rc = group(s, net, seed, base);
        if (rc) return rc;
    }
    eval_policy_close(net);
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
    Shared* s = mmap(NULL, sizeof(*s), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANON, -1, 0);
    if (s == MAP_FAILED) return 2;
    atomic_init(&s->next, 0);
    if (!atomic_is_lock_free(&s->next)) return 2;
    int started = 0, rc = 0;
    for (int i = 0; i < count; ++i) {
        pid_t pid = fork();
        if (pid < 0) { rc = 4; break; }
        if (!pid) _exit(work(s, argv[1], seed));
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
    munmap(s, sizeof(*s));
    return rc;
}
