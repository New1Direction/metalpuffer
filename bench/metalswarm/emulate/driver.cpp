// Runs two compiled versions of the rollout megakernel from the same start and compares every byte.
//   driver ROWS_A ROWS_B ENVS ROLLOUTS LAYERS MODE SEED        MODE is five letters of 0 or 1:
//   copy from the previous rollout, bootstrap, zero copy, observation statistics, deterministic
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rollout.h"

namespace a { void rollout(const Shape &, const Mode &, const Buffers &, uint64_t); void init(const Shape &, const Buffers &); }
namespace b { void rollout(const Shape &, const Mode &, const Buffers &, uint64_t); void init(const Shape &, const Buffers &); }

// Memory that ends at a page nobody may touch, so reading or writing past a buffer stops the program.
static void *guarded(size_t bytes) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE), used = (bytes + page - 1) / page * page;
    char *p = (char *)mmap(nullptr, used + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(p, page, PROT_NONE), mprotect(p + page + used, page, PROT_NONE);
    return p + page + used - (bytes + 15) / 16 * 16;
}

struct Piece { const char *name; size_t bytes; };

struct World {
    std::vector<Piece> pieces;
    std::vector<void *> at;
    void *add(const char *name, size_t bytes) {
        pieces.push_back({name, bytes}), at.push_back(guarded(bytes));
        return at.back();
    }
    Shape s;
    Buffers side[2];
    World(const Shape &s) : s(s) {
        const size_t B = s.B, T = s.T;
        Buffers x{};
        x.states = add("states", B * s.state_bytes), x.stats = add("stats", 16 + 6 * 16384 * 4), x.rngs = add("rngs", B * 16), x.h_state = add("h_state", s.L * B * 64);
        x.w16 = add("weights16", weights() * 2), x.w32 = (float *)add("weights32", weights() * 4), x.rms_mean = (float *)add("rms_mean", s.K * 4), x.rms_inv = (float *)add("rms_inv", s.K * 4);
        for (Buffers &y : side) {
            y = x;
            y.obs = add("obs", (T + 1) * B * s.K * 2), y.actions = (int32_t *)add("actions", T * B * 4), y.logprobs = (float *)add("logprobs", T * B * 4), y.values = (float *)add("values", T * B * 4);
            y.rewards = (float *)add("rewards", T * B * 4), y.dones = (float *)add("dones", (T + 1) * B * 4), y.last_value = (float *)add("last_value", B * 4), y.h0 = add("h0", s.L * B * 64), y.masks = (uint8_t *)add("masks", (T + 1) * B);
        }
    }
    size_t weights() const { return 32 * s.K + 32 + s.L * (96 * 32 + 96) + s.O * 32 + ((s.O + 3) & ~3u) + 32 + 1; }
};

int main(int argc, char **argv) {
    if (argc != 8 || strlen(argv[6]) != 5) return fputs("usage: driver ROWS_A ROWS_B ENVS ROLLOUTS LAYERS MODE SEED\n", stderr), 2;
    Shape s{(uint32_t)atoi(argv[3]), T_STEPS, (uint32_t)atoi(argv[5]), 3, 120, 118, 80, 0};
    const char *f = argv[6];
    const int rollouts = atoi(argv[4]), seed = atoi(argv[7]);
    World w[2] = {World(s), World(s)};
    std::mt19937_64 random(seed);
    std::normal_distribution<float> normal;
    auto u = [&](float low, float high) { return std::uniform_real_distribution<float>(low, high)(random); };

    // The start: fresh games in half the environments, games in progress in the rest, and a random policy.
    const Buffers &x = w[0].side[0];
    for (size_t i = 0; i < w[0].weights(); ++i) x.w32[i] = 0.35f * normal(random), ((_Float16 *)x.w16)[i] = (_Float16)x.w32[i];
    for (uint32_t i = 0; i < s.K; ++i) x.rms_mean[i] = u(-0.2f, 0.4f), x.rms_inv[i] = u(0.5f, 3.0f);
    for (uint32_t i = 0; i < s.B; ++i) ((uint64_t *)x.rngs)[2 * i] = random(), ((uint64_t *)x.rngs)[2 * i + 1] = random() | 1;
    for (size_t i = 0; i < (size_t)s.L * s.B * 32; ++i) ((_Float16 *)x.h_state)[i] = (_Float16)u(-0.5f, 0.5f);
    a::init(s, x);
    for (uint32_t i = 0; i < s.B; i += 2) {
        float *g = (float *)((char *)x.states + (size_t)i * s.state_bytes);
        uint32_t *bits = (uint32_t *)g;
        g[0] = u(0, 514), g[2] = u(0, 540), g[3] = u(40, 250), g[4] = u(-6, 6), g[5] = u(-7, 7), g[7] = 448, bits[9] = 1, bits[10] = random() % 9, bits[11] = random() % 5, bits[8] = 100;
        for (int j = 0; j < 4; ++j) bits[14 + j] = (uint32_t)(random() & random());
    }
    for (uint32_t i = 0; i < s.B; ++i) x.dones[i] = i % 5 == 0;
    for (size_t p = 0; p < w[0].pieces.size(); ++p) memcpy(w[1].at[p], w[0].at[p], w[0].pieces[p].bytes);

    // Two rollout slots take turns, as in the trainer.
    size_t differences = 0, compared = 0, finished = 0, hits = 0;
    for (int r = 0; r < rollouts && !differences; ++r) {
        const Mode m{f[0] == '1' && r > 0 && f[2] == '0', f[1] == '1', f[2] == '1', f[3] == '1', f[4] == '1'};
        for (int k = 0; k < 2; ++k) {
            Buffers b = w[k].side[r & 1];
            const Buffers &other = w[k].side[~r & 1];
            // Zero copy writes the last observation into the next slot. Otherwise it is read from the previous one.
            const size_t last = m.zero_copy ? 0 : s.T;
            b.prev_obs = (char *)other.obs + last * s.B * s.K * 2, b.prev_dones = other.dones + last * s.B, b.prev_masks = other.masks + last * s.B;
            s.rows = (uint32_t)atoi(argv[1 + k]);
            (k ? b::rollout : a::rollout)(s, m, b, random());
        }
        for (size_t p = 0; p < w[0].pieces.size(); ++p) {
            const Piece &q = w[0].pieces[p];
            compared += q.bytes;
            if (std::string(q.name) == "stats") {  // finished games are recorded in the order they end, which is free
                uint32_t *sa = (uint32_t *)w[0].at[p], *sb = (uint32_t *)w[1].at[p];
                const uint32_t n = std::min(sa[0], 16384u);
                std::vector<std::pair<uint32_t, uint32_t>> ga, gb;
                for (uint32_t i = 0; i < n; ++i) ga.push_back({sa[4 + i], sa[4 + 16384 + i]}), gb.push_back({sb[4 + i], sb[4 + 16384 + i]});
                std::sort(ga.begin(), ga.end()), std::sort(gb.begin(), gb.end());
                if (sa[0] != sb[0] || ga != gb) ++differences, printf("rollout %d: finished games differ\n", r);
                finished = sa[0];
            } else if (memcmp(w[0].at[p], w[1].at[p], q.bytes)) {
                size_t i = 0;
                while (((char *)w[0].at[p])[i] == ((char *)w[1].at[p])[i]) ++i;
                ++differences, printf("rollout %d: %s differs first at byte %zu\n", r, q.name, i);
            }
        }
        const Buffers &b = w[0].side[r & 1];
        for (size_t i = 0; i < (size_t)s.T * s.B; ++i) {
            hits += b.rewards[i] != 0;
            if (!std::isfinite(b.logprobs[i]) || !std::isfinite(b.values[i]) || b.actions[i] < 0 || b.actions[i] > 2) return printf("rollout %d: output %zu is not a valid decision\n", r, i), 1;
        }
    }
    if (differences) return 1;
    printf("identical: %u decisions, %zu with a reward, %zu finished games, %zu MB compared\n", s.B * s.T * (uint32_t)rollouts, hits, finished, compared >> 20);
    return 0;
}
