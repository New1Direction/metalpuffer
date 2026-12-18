// Tests of the portable Squared reference: PufferLib's squared.h (pinned) compiled verbatim on the CPU, with glibc's
// rand_r. Expected values are worked out by hand from the upstream source, config/squared.ini and glibc's published
// rand_r (stdlib/rand_r.c), not read back from the reference.
// Build and run: make -C bench/cross-platform test-squared-ref
#define _POSIX_C_SOURCE 200809L  // declares the host's rand_r, which is compared with glibc's where it is glibc's
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "squared_ref.h"

static int failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        failures++; \
        printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        printf(__VA_ARGS__); \
        printf("\n"); \
    } \
} while (0)

static const char* DEFAULT_INI = "reference/pufferlib/config/default.ini";
static const char* SQUARED_INI = "reference/pufferlib/config/squared.ini";

enum { GRID = 11, CENTER = 60, NUM_ENVS = 64 };

// ---------------------------------------------------------------------------------------------------------------
// glibc's rand_r

// glibc's generator restated from its description, not from the reference's code: the state is the 32-bit LCG
// x -> 1103515245 x + 12345 (mod 2^32); a call advances it three times and packs bits 16-26 of the first new state
// above bits 16-25 of the second and of the third.
static uint32_t lcg_next(uint32_t x) {
    return (uint32_t)(((uint64_t)x * 1103515245ull + 12345ull) & 0xffffffffull);
}

static int32_t independent_rand_r(uint32_t* seed) {
    uint32_t s1 = lcg_next(*seed);
    uint32_t s2 = lcg_next(s1);
    uint32_t s3 = lcg_next(s2);
    *seed = s3;
    return (int32_t)(((s1 >> 16) & 0x7ffu) << 20 | ((s2 >> 16) & 0x3ffu) << 10 | ((s3 >> 16) & 0x3ffu));
}

static uint64_t splitmix64(uint64_t* x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void test_glibc_rand_r_known_answers(void) {
    // Seed 0: the states are 12345, 3554416254 and 2802067423. Bits 16 and up give 0 (mod 2048), then
    // 54236 mod 1024 = 988 and 42756 mod 1024 = 772, so the result is (0 << 20) | (988 << 10) | 772 = 1012484.
    unsigned int seed = 0;
    int r = sref_glibc_rand_r(&seed);
    CHECK(r == 1012484 && seed == 2802067423u, "rand_r(0) = %d, seed %u", r, seed);
    // Seed 1: states 1103527590, 2524885223, 662824084; fields 454, 638, 897; result 476707713.
    seed = 1;
    r = sref_glibc_rand_r(&seed);
    CHECK(r == 476707713 && seed == 662824084u, "rand_r(1) = %d, seed %u", r, seed);
}

static int rand_r_agrees(uint32_t seed, int calls) {
    unsigned int a = seed;
    uint32_t b = seed;
    for (int k = 0; k < calls; k++) {
        int x = sref_glibc_rand_r(&a);
        int32_t y = independent_rand_r(&b);
        if (x != y || a != b) {
            CHECK(0, "seed %u call %d: reference %d (state %u), independent %d (state %u)", seed, k, x, a, y, b);
            return 0;
        }
    }
    return 1;
}

static void test_glibc_rand_r_matches_an_independent_implementation(void) {
    long seeds = 0;
    for (uint32_t s = 0; s < (1u << 20); s++, seeds++) {  // every seed below 2^20, two calls each
        if (!rand_r_agrees(s, 2)) return;
    }
    for (uint32_t s = 0xffff0000u; s != 0u; s++, seeds++) {  // the top 2^16 seeds, up to 2^32 - 1
        if (!rand_r_agrees(s, 2)) return;
    }
    uint64_t stream = 0x5155415245440001ull;
    for (int i = 0; i < (1 << 20); i++, seeds++) {  // random seeds, 16 chained calls each
        if (!rand_r_agrees((uint32_t)splitmix64(&stream), 16)) return;
    }
    // A call advances the LCG three times: the new seed is A^3 s + C (A^2 + A + 1) mod 2^32, whatever the seed.
    uint32_t a = 1103515245u, c = 12345u;
    uint32_t a3 = a * a * a, c3 = c * (a * a + a + 1u);
    for (int i = 0; i < (1 << 16); i++) {
        unsigned int s = (unsigned int)splitmix64(&stream);
        unsigned int expect = a3 * s + c3;
        (void)sref_glibc_rand_r(&s);
        if (s != expect) {
            CHECK(0, "seed update %u, expected %u", s, expect);
            return;
        }
    }
    printf("glibc rand_r: reference and independent implementation agree on %ld seeds\n", seeds);
}

#if defined(__linux__) && defined(__GLIBC__)
static void test_glibc_rand_r_equals_the_system_rand_r(void) {
    uint64_t stream = 0x4c494e5558000001ull;
    long seeds = 0;
    for (int i = 0; i < (1 << 20); i++, seeds++) {
        uint32_t s = i < (1 << 19) ? (uint32_t)i : (uint32_t)splitmix64(&stream);
        unsigned int a = s, b = s;
        for (int k = 0; k < 4; k++) {
            int x = sref_glibc_rand_r(&a);
            int y = rand_r(&b);
            if (x != y || a != b) {
                CHECK(0, "seed %u call %d: reference %d, system rand_r %d", s, k, x, y);
                return;
            }
        }
    }
    printf("glibc rand_r: reference equals this system's rand_r (glibc %d.%d) on %ld seeds\n", __GLIBC__,
        __GLIBC_MINOR__, seeds);
}
#else
static void test_glibc_rand_r_equals_the_system_rand_r(void) {
    unsigned int host = 1, ours = 1;
    int h = rand_r(&host);
    int g = sref_glibc_rand_r(&ours);
    printf("SKIP system rand_r comparison: the host C library is not glibc (its rand_r(1) = %d, glibc's = %d)\n",
        h, g);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// The env

static unsigned char* obs_of(int env) {
    return sref_observations() + (size_t)env * SREF_OBS_SIZE;
}

// Puts an env in a given state: the agent at (r, c), the target at cell `target` (upstream keeps it in the
// observation buffer only), the tick and the generator state.
static void place(int env, int r, int c, int tick, int target, uint32_t rng) {
    SrefState s = {.r = r, .c = c, .tick = tick, .rng = rng};
    sref_set_state(env, &s);
    unsigned char* obs = obs_of(env);
    memset(obs, SREF_EMPTY, SREF_OBS_SIZE);
    obs[r * GRID + c] = SREF_AGENT;
    obs[target] = SREF_TARGET;
}

// One step of every env; envs not listed take NOOP.
static void step(const int* envs, const int* actions, int count) {
    float a[NUM_ENVS];
    for (int i = 0; i < NUM_ENVS; i++) {
        a[i] = (float)SREF_NOOP;
    }
    for (int i = 0; i < count; i++) {
        a[envs[i]] = (float)actions[i];
    }
    sref_step_all(a);
}

// The observation holds exactly one agent, at `agent`, one target, at `target`, and nothing else.
static int grid_is(int env, int agent, int target) {
    const unsigned char* obs = obs_of(env);
    for (int k = 0; k < SREF_OBS_SIZE; k++) {
        int want = k == agent ? SREF_AGENT : (k == target ? SREF_TARGET : SREF_EMPTY);
        if (obs[k] != want) {
            return 0;
        }
    }
    return 1;
}

static int target_of(int env) {
    int found = -1;
    for (int k = 0; k < SREF_OBS_SIZE; k++) {
        if (obs_of(env)[k] == SREF_TARGET) {
            if (found >= 0) {
                return -2;  // more than one
            }
            found = k;
        }
    }
    return found;
}

static void clear_logs(void) {
    SrefLog unused;
    for (int i = 0; i < NUM_ENVS; i++) {
        sref_take_log(i, &unused);
    }
}

static void test_config_and_seeding_before_the_first_reset(void) {
    CHECK(sref_grid_size() == GRID, "size %d (config/squared.ini [env] size = 11)", sref_grid_size());
    for (int i = 0; i < NUM_ENVS; i++) {
        SrefState s;
        sref_get_state(i, &s);
        // pufferl.cu:1001 seeds env i's generator with i; puf_init leaves it alone.
        CHECK(s.rng == (uint32_t)i, "env %d rng %u before the reset", i, s.rng);
        CHECK(s.r == 0 && s.c == 0 && s.tick == 0, "env %d is not zeroed", i);
    }
}

static void test_first_reset(void) {
    sref_reset_all();
    for (int i = 0; i < NUM_ENVS; i++) {
        SrefState s;
        sref_get_state(i, &s);
        int t = target_of(i);
        CHECK(s.r == 5 && s.c == 5 && s.tick == 0, "env %d at (%d, %d) tick %d", i, s.r, s.c, s.tick);
        CHECK(t >= 0 && t != CENTER && grid_is(i, CENTER, t), "env %d grid (target %d)", i, t);
    }
    SrefState s;
    // Env 0, seed 0: rand_r gives 1012484 (above), 1012484 mod 121 = 77, so the target is row 7, column 0.
    sref_get_state(0, &s);
    CHECK(target_of(0) == 77 && s.rng == 2802067423u, "env 0 target %d rng %u", target_of(0), s.rng);
    // Env 1, seed 1: 476707713 mod 121 = 20.
    sref_get_state(1, &s);
    CHECK(target_of(1) == 20 && s.rng == 662824084u, "env 1 target %d rng %u", target_of(1), s.rng);
    // Env 49, seed 49: rand_r gives 1867771669, and 1867771669 mod 121 = 60 is the agent's cell, so puf_reset draws
    // again from seed 1058358916: 1514022731 mod 121 = 67.
    sref_get_state(49, &s);
    CHECK(target_of(49) == 67 && s.rng == 1330377523u, "env 49 target %d rng %u", target_of(49), s.rng);
}

static void test_env_0_walks_to_its_first_target(void) {
    // Target 77 is (7, 0): two steps down and five left from (5, 5). Seven steps, the last one onto the target.
    const int path[7] = {SREF_DOWN, SREF_DOWN, SREF_LEFT, SREF_LEFT, SREF_LEFT, SREF_LEFT, SREF_LEFT};
    int env = 0;
    clear_logs();
    for (int k = 0; k < 6; k++) {
        step(&env, &path[k], 1);
        CHECK(sref_rewards()[0] == 0.0f && sref_terminals()[0] == 0.0f, "step %d rewarded", k + 1);
    }
    SrefState s;
    sref_get_state(0, &s);
    CHECK(s.r == 7 && s.c == 1 && s.tick == 6 && grid_is(0, 7 * GRID + 1, 77), "at (%d, %d) tick %d", s.r, s.c, s.tick);
    step(&env, &path[6], 1);
    CHECK(sref_rewards()[0] == 1.0f && sref_terminals()[0] == 1.0f, "reward %g terminal %g", sref_rewards()[0],
        sref_terminals()[0]);
    SrefLog log;
    sref_get_log(0, &log);
    CHECK(log.n == 1.0f && log.perf == 1.0f && log.score == 1.0f && log.episode_return == 1.0f
        && log.episode_length == 7.0f, "log n %g perf %g score %g return %g length %g", log.n, log.perf, log.score,
        log.episode_return, log.episode_length);
    // The reset draws from seed 2802067423: 1716955679 mod 121 = 43, row 3, column 10.
    sref_get_state(0, &s);
    CHECK(s.r == 5 && s.c == 5 && s.tick == 0 && grid_is(0, CENTER, 43) && s.rng == 3256818826u,
        "after the reset: (%d, %d) tick %d target %d rng %u", s.r, s.c, s.tick, target_of(0), s.rng);
}

static void test_actions_move_in_upstream_order(void) {
    // NOOP 0, DOWN 1 (row + 1), UP 2 (row - 1), LEFT 3 (column - 1), RIGHT 4 (column + 1). Any other value
    // matches none of upstream's branches and leaves the agent where it is.
    const int envs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int actions[8] = {0, 1, 2, 3, 4, 5, -1, 7};
    const int expect_r[8] = {5, 6, 4, 5, 5, 5, 5, 5};
    const int expect_c[8] = {5, 5, 5, 4, 6, 5, 5, 5};
    for (int i = 0; i < 8; i++) {
        place(i, 5, 5, 0, 0, 1234u);
    }
    step(envs, actions, 8);
    for (int i = 0; i < 8; i++) {
        SrefState s;
        sref_get_state(i, &s);
        CHECK(s.r == expect_r[i] && s.c == expect_c[i] && s.tick == 1, "action %d: (%d, %d) tick %d", actions[i],
            s.r, s.c, s.tick);
        CHECK(grid_is(i, expect_r[i] * GRID + expect_c[i], 0), "action %d grid", actions[i]);
        CHECK(sref_rewards()[i] == 0.0f && sref_terminals()[i] == 0.0f, "action %d reward or terminal", actions[i]);
        CHECK(s.rng == 1234u, "action %d drew from the generator", actions[i]);
    }
}

static void test_reaching_the_target(void) {
    // From each side of the target, and on tick 33, the last tick before the timeout.
    const int envs[5] = {0, 1, 2, 3, 4};
    const int actions[5] = {SREF_RIGHT, SREF_LEFT, SREF_DOWN, SREF_UP, SREF_RIGHT};
    place(0, 5, 5, 10, 61, 0u);  // target to the right
    place(1, 2, 8, 3, 18, 7u);   // target (1, 7) is up and left: LEFT goes to (2, 7), not the target
    place(2, 0, 0, 1, 11, 7u);   // target (1, 0) below
    place(3, 10, 10, 20, 109, 12345u);  // target (9, 10) above
    place(4, 5, 5, 32, 61, 0u);  // reaches the target with tick 33
    clear_logs();
    step(envs, actions, 5);
    const float reward[5] = {1.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    for (int i = 0; i < 5; i++) {
        CHECK(sref_rewards()[i] == reward[i] && sref_terminals()[i] == (reward[i] != 0.0f ? 1.0f : 0.0f),
            "env %d reward %g terminal %g", i, sref_rewards()[i], sref_terminals()[i]);
    }
    SrefState s;
    SrefLog log;
    // Env 0: tick 11 at the target; the reset from seed 0 puts the next target at 77.
    sref_get_state(0, &s);
    sref_get_log(0, &log);
    CHECK(s.tick == 0 && s.r == 5 && s.c == 5 && grid_is(0, CENTER, 77) && s.rng == 2802067423u, "env 0 reset");
    CHECK(log.n == 1.0f && log.perf == 1.0f && log.episode_length == 11.0f, "env 0 log n %g perf %g length %g",
        log.n, log.perf, log.episode_length);
    // Env 1 moved next to its target and goes on.
    sref_get_state(1, &s);
    CHECK(s.r == 2 && s.c == 7 && s.tick == 4 && grid_is(1, 2 * GRID + 7, 18), "env 1 at (%d, %d)", s.r, s.c);
    // Envs 2 and 3: seeds 7 and 12345 give targets 84 and 85 after the reset.
    CHECK(grid_is(2, CENTER, 84) && grid_is(3, CENTER, 85), "envs 2 and 3 new targets %d %d", target_of(2),
        target_of(3));
    sref_get_log(4, &log);
    CHECK(log.episode_length == 33.0f && log.perf == 1.0f, "env 4 length %g perf %g", log.episode_length, log.perf);
}

static void test_timeout(void) {
    // A step that ends with tick > 3 * size = 33 gives -1 and ends the episode. The check comes before the target
    // check, so stepping onto the target on tick 34 still gives -1.
    const int envs[4] = {0, 1, 2, 3};
    const int actions[4] = {SREF_NOOP, SREF_RIGHT, SREF_NOOP, SREF_UP};
    place(0, 5, 5, 33, 0, 0u);
    place(1, 5, 5, 33, 61, 0u);
    place(2, 5, 5, 32, 0, 0u);  // ends with tick 33: not a timeout
    place(3, 3, 3, 33, 120, 7u);
    clear_logs();
    step(envs, actions, 4);
    const float reward[4] = {-1.0f, -1.0f, 0.0f, -1.0f};
    for (int i = 0; i < 4; i++) {
        CHECK(sref_rewards()[i] == reward[i] && sref_terminals()[i] == (reward[i] != 0.0f ? 1.0f : 0.0f),
            "env %d reward %g terminal %g", i, sref_rewards()[i], sref_terminals()[i]);
    }
    SrefLog log;
    sref_get_log(1, &log);
    CHECK(log.n == 1.0f && log.perf == 0.0f && log.score == -1.0f && log.episode_return == -1.0f
        && log.episode_length == 34.0f, "timeout on the target: n %g perf %g score %g return %g length %g", log.n,
        log.perf, log.score, log.episode_return, log.episode_length);
    SrefState s;
    sref_get_state(2, &s);
    CHECK(s.tick == 33 && grid_is(2, CENTER, 0), "tick 33 is still in the episode: tick %d", s.tick);
    sref_get_state(3, &s);
    CHECK(s.tick == 0 && grid_is(3, CENTER, 84), "env 3 reset (target %d)", target_of(3));
}

static void test_leaving_the_grid(void) {
    // Moving off any edge gives -1 and ends the episode; moving along an edge does not.
    const int envs[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int actions[8] = {SREF_UP, SREF_DOWN, SREF_LEFT, SREF_RIGHT, SREF_LEFT, SREF_RIGHT, SREF_UP, SREF_DOWN};
    place(0, 0, 3, 5, 120, 0u);
    place(1, 10, 3, 5, 0, 0u);
    place(2, 3, 0, 5, 120, 0u);
    place(3, 3, 10, 5, 0, 0u);
    place(4, 0, 3, 5, 120, 0u);   // to (0, 2)
    place(5, 10, 0, 5, 0, 0u);    // to (10, 1)
    place(6, 10, 10, 5, 0, 0u);   // to (9, 10)
    place(7, 0, 10, 5, 120, 0u);  // to (1, 10)
    clear_logs();
    step(envs, actions, 8);
    for (int i = 0; i < 4; i++) {
        SrefLog log;
        sref_get_log(i, &log);
        CHECK(sref_rewards()[i] == -1.0f && sref_terminals()[i] == 1.0f, "edge %d: reward %g terminal %g", i,
            sref_rewards()[i], sref_terminals()[i]);
        CHECK(log.n == 1.0f && log.episode_length == 6.0f && log.perf == 0.0f, "edge %d log", i);
        CHECK(grid_is(i, CENTER, 77), "edge %d reset from seed 0 (target %d)", i, target_of(i));
    }
    const int cell[4] = {2, 10 * GRID + 1, 9 * GRID + 10, 1 * GRID + 10};
    for (int i = 4; i < 8; i++) {
        CHECK(sref_rewards()[i] == 0.0f && sref_terminals()[i] == 0.0f, "along edge %d rewarded", i);
        CHECK(target_of(i) >= 0 && grid_is(i, cell[i - 4], target_of(i)), "along edge %d grid", i);
    }
}

static void test_log_accumulates_and_take_clears(void) {
    const int env = 0;
    place(0, 5, 5, 0, 61, 0u);
    clear_logs();
    int a = SREF_RIGHT;
    step(&env, &a, 1);  // target on tick 1: +1
    place(0, 0, 0, 2, 120, 0u);
    a = SREF_UP;
    step(&env, &a, 1);  // off the grid on tick 3: -1
    SrefLog log;
    sref_take_log(0, &log);
    CHECK(log.n == 2.0f && log.perf == 1.0f && log.score == 0.0f && log.episode_return == 0.0f
        && log.episode_length == 4.0f, "n %g perf %g score %g return %g length %g", log.n, log.perf, log.score,
        log.episode_return, log.episode_length);
    sref_get_log(0, &log);
    CHECK(log.n == 0.0f && log.episode_length == 0.0f, "take did not clear the log");
}

int main(void) {
    test_glibc_rand_r_known_answers();
    test_glibc_rand_r_matches_an_independent_implementation();
    test_glibc_rand_r_equals_the_system_rand_r();

    int status = sref_create(NUM_ENVS, DEFAULT_INI, SQUARED_INI);
    if (status != SREF_OK) {
        printf("FAIL: sref_create returned %d\n", status);
        return 1;
    }
    test_config_and_seeding_before_the_first_reset();
    test_first_reset();
    test_env_0_walks_to_its_first_target();
    test_actions_move_in_upstream_order();
    test_reaching_the_target();
    test_timeout();
    test_leaving_the_grid();
    test_log_accumulates_and_take_clears();
    sref_destroy();
    if (failures) {
        printf("%d check(s) failed\n", failures);
        return 1;
    }
    printf("test_squared_ref: all checks passed\n");
    return 0;
}
