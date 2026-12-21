#pragma once

// Diagnostic-only hooks included by instrument.py in both disposable builds.
// The input tapes only contain partition sizes and worker IDs. Episode
// observations are written separately and never loaded by the trainer.
#include "../shaders/common.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace flash_probe {
inline void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FlashPPO comparison failed: %s\n", msg);
        std::exit(78);
    }
}
inline bool replaying() {
    const char* p = std::getenv("REPLAY_MODE");
    check(p && (!std::strcmp(p, "record") || !std::strcmp(p, "replay")), "unknown operation");
    return !std::strcmp(p, "replay");
}
inline FILE* file(const char* env, const char* name, const char* mode) {
    const char* dir = std::getenv(env);
    check(dir && *dir, "missing destination");
    FILE* f = std::fopen((std::string(dir) + "/" + name).c_str(), mode);
    check(f, name);
    return f;
}
inline void write(FILE* f, const void* ptr, size_t n) {
    check(std::fwrite(ptr, 1, n, f) == n, "short write");
}

struct Tape {
    bool replay;
    FILE* schedule;
    FILE* actual;
    explicit Tape(const char* name) : replay(replaying()),
        schedule(file("REPLAY_SCHEDULE", name, replay ? "rb" : "wbx")),
        actual(replay ? file("REPLAY_OUTPUT", name, "wbx") : nullptr) {}
    ~Tape() {
        if (replay && (std::fgetc(schedule) != EOF || std::ferror(schedule))) std::abort();
        if (std::fclose(schedule) || (actual && std::fclose(actual))) std::abort();
    }
    void read(void* dest, size_t n) {
        check(replay && std::fread(dest, 1, n, schedule) == n, "schedule ended early");
    }
    void record(const void* ptr, size_t n) {
        write(replay ? actual : schedule, ptr, n);
    }
};

// Called in submission order by the trainer. The CPU and GPU still compute
// the whole update themselves. The balancing logic still observes timing.
inline uint32_t split(uint32_t count, uint32_t kind, uint32_t proposed) {
    static Tape t("split.bin");
    uint32_t row[] = {count, kind, proposed};
    if (t.replay) t.read(row, sizeof(row));
    check(row[0] == count && row[1] == kind && row[2] <= count && !(row[2] % 32), "split geometry");
    t.record(row, sizeof(row));
    return row[2];
}

struct Assignments {
    Tape t{"workers.bin"};
    std::vector<uint8_t> wanted, actual;
    uint32_t geometry[5]{};
    void start(uint32_t begin, uint32_t end, uint32_t size, uint32_t count, uint32_t threads) {
        const uint32_t expected[] = {begin, end, size, count, threads};
        std::memcpy(geometry, expected, sizeof(geometry));
        actual.assign(count, 255);
        if (t.replay) {
            t.read(geometry, sizeof(geometry));
            check(!std::memcmp(geometry, expected, sizeof(geometry)), "CPU job geometry");
            wanted.resize(count);
            t.read(wanted.data(), count);
            for (auto id : wanted) check(id < threads, "invalid worker index");
        }
    }
    // Both dynamically allocated and replayed chunks are processed by each
    // worker in increasing index order. Each vector element has one writer.
    void finish() {
        for (auto id : actual) check(id < geometry[4], "unclaimed chunk");
        if (t.replay) check(wanted == actual, "incorrect work assignment");
        t.record(geometry, sizeof(geometry));
        t.record(actual.data(), actual.size());
    }
};

struct Episode {
    uint32_t key;
    float ret, length, win, ko;
};
static_assert(sizeof(Episode) == 20);

inline void digest(FILE* log, const std::vector<Episode>& games) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(games.data(), static_cast<CC_LONG>(games.size()*sizeof(Episode)), hash);
    write(log, hash, sizeof(hash));
}

// Read the same fenced interval as drain_episode_stats. Never write back to
// the ring. Group on a private copy only, after recording arrival order.
inline void observe(const EpisodeStatsBuf* stats, const uint32_t* end, uint32_t prev,
                    uint32_t it, uint32_t iters, uint32_t lanes) {
    check(end && stats->num_metrics == 2 && lanes == 4096, "expected pipelined Duel");
    static FILE* log = file("REPLAY_OUTPUT", "events.bin", "wbx");
    const uint32_t n = *end - prev;
    check(n <= STATS_RING_SIZE, "incomplete ring");
    uint32_t ordinal[4096] = {};
    std::vector<Episode> games;
    games.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t s = (prev + i) & STATS_RING_MASK;
        const float tag = stats->metrics[2][s];
        check(tag >= 1 && tag <= lanes && tag == std::floor(tag), "invalid lane tag");
        const auto lane = static_cast<uint32_t>(tag) - 1u;
        const uint32_t count = ordinal[lane]++;
        check(count < 16, "more completions than decisions");
        games.push_back({count*lanes + lane, stats->returns[s], stats->lengths[s],
                         stats->metrics[0][s], stats->metrics[1][s]});
    }
    check(__atomic_load_n(&stats->write_idx, __ATOMIC_RELAXED) - prev <= STATS_RING_SIZE,
          "ring overwritten while reading");
    write(log, &n, sizeof(n));
    digest(log, games);
    if (it + 1 == iters) {
        FILE* last = file("REPLAY_OUTPUT", "last.bin", "wbx");
        write(last, games.data(), n*sizeof(Episode));
        check(std::fclose(last) == 0, "snapshot close");
    }
    std::sort(games.begin(), games.end(), [](auto& a, auto& b) { return a.key < b.key; });
    digest(log, games);
    if (it + 1 == iters) check(std::fclose(log) == 0, "event log close");
}
}  // namespace flash_probe
