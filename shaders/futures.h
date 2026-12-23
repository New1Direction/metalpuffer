// Branching: fork one immutable root into many independent worlds on the GPU.
//
// An environment supplies a Sim type and one FUTURES_KERNELS line. This file owns
// logical IDs, the fan-out, the per-world loop, first-event freezing, result
// placement and the choice of a winner. It knows nothing about any environment.
//
//   struct Sim {
//     typedef ... Root, Config, Action, State, Result, Trace;
//     static bool   fork(thread State&, constant Root&, constant Config&, Action, FuturesBranch);
//     static bool   step(thread State&, constant Config&, Action, FuturesBranch, uint t);
//     static Trace  record(thread const State&);
//     static Result finish(thread const State&, Action, FuturesBranch, uint steps, bool live);
//     static uint   failed(thread const Result&);   // 0 or 1
//     static int64_t score(thread const Result&);   // integer, so sums have no rounding order
//   };
//
// fork and step return whether the world is still live. A world that has ended is
// never stepped again. The root is in the constant address space, so a branch that
// tries to write to it does not compile.
#ifndef METALPUFFER_FUTURES_H
#define METALPUFFER_FUTURES_H

#define FUTURES_GUARD 256u        // canary slots after every per-lane output
#define FUTURES_CANARY 0xA5A5A5A5u
#define FUTURES_FOLD 128u         // groups compared by one thread in each selection pass

typedef struct {
    uint32_t count;      // slots dispatched
    uint32_t lanes;      // logical IDs are [0, lanes)
    uint32_t scenarios;  // id = candidate * scenarios + scenario
    uint32_t horizon;    // maximum ticks per world
    uint32_t trace;      // 1 records horizon + 1 samples per slot
    uint32_t groups;     // input length for the current selection pass
} FuturesParams;

typedef struct {
    uint32_t failures;
    uint32_t candidate;
    int64_t  score;
} FuturesGroup;

typedef struct { uint32_t id, candidate, scenario; } FuturesBranch;

#ifdef __METAL_VERSION__

// Total order: fewest failures, highest summed score, lowest candidate ID.
static inline bool futures_better(thread const FuturesGroup& a, thread const FuturesGroup& b) {
    if (a.failures != b.failures) return a.failures < b.failures;
    if (a.score != b.score) return a.score > b.score;
    return a.candidate < b.candidate;
}

template <typename Sim>
static inline void futures_rollout(constant typename Sim::Root& root, constant typename Sim::Config& cfg,
                                   constant FuturesParams& p, device const typename Sim::Action* actions,
                                   device const uint32_t* order, device typename Sim::Result* results,
                                   device typename Sim::Trace* traces, device atomic_uint* writes, uint slot) {
    if (slot >= p.count) return;  // padding threads in the last threadgroup
    const uint32_t id = order[slot];
    if (id >= p.lanes) return;
    const FuturesBranch b = { id, id / p.scenarios, id % p.scenarios };
    const typename Sim::Action act = actions[b.candidate];
    device typename Sim::Trace* path = traces + (size_t)slot * (p.horizon + 1u);
    typename Sim::State s;
    bool live = Sim::fork(s, root, cfg, act, b);
    uint32_t steps = 0u;
    if (p.trace) path[0] = Sim::record(s);
    while (live && steps < p.horizon) {
        live = Sim::step(s, cfg, act, b, steps);
        ++steps;
        if (p.trace) path[steps] = Sim::record(s);
    }
    results[id] = Sim::finish(s, act, b, steps, live);
    atomic_fetch_add_explicit(&writes[id], 1u, memory_order_relaxed);
}

// One thread sums one candidate's scenarios in ID order.
template <typename Sim>
static inline void futures_group(device const typename Sim::Result* results, constant FuturesParams& p,
                                 device FuturesGroup* groups, uint c) {
    if (c >= p.lanes / p.scenarios) return;
    FuturesGroup g = { 0u, c, 0 };
    for (uint32_t s = 0u; s < p.scenarios; ++s) {
        const typename Sim::Result r = results[c * p.scenarios + s];
        g.failures += Sim::failed(r);
        g.score += Sim::score(r);
    }
    groups[c] = g;
}

// Repeated until one group is left. The order is total, so the block size cannot change the winner.
kernel void futures_select(device const FuturesGroup* in [[buffer(0)]], device FuturesGroup* out [[buffer(1)]],
                           constant FuturesParams& p [[buffer(2)]], uint block [[thread_position_in_grid]]) {
    const uint32_t first = block * FUTURES_FOLD;
    if (first >= p.groups) return;
    FuturesGroup best = in[first];
    const uint32_t last = min(first + FUTURES_FOLD, p.groups);
    for (uint32_t i = first + 1u; i < last; ++i) {
        const FuturesGroup g = in[i];
        if (futures_better(g, best)) best = g;
    }
    out[block] = best;
}

#define FUTURES_KERNELS(name, Sim)                                                                   \
kernel void name##_rollout(constant Sim::Root& root [[buffer(0)]], constant Sim::Config& cfg [[buffer(1)]], \
    constant FuturesParams& p [[buffer(2)]], device const Sim::Action* actions [[buffer(3)]],         \
    device const uint32_t* order [[buffer(4)]], device Sim::Result* results [[buffer(5)]],            \
    device Sim::Trace* traces [[buffer(6)]], device atomic_uint* writes [[buffer(7)]],                \
    uint slot [[thread_position_in_grid]]) {                                                          \
    futures_rollout<Sim>(root, cfg, p, actions, order, results, traces, writes, slot);                \
}                                                                                                     \
kernel void name##_group(device const Sim::Result* results [[buffer(0)]],                             \
    device FuturesGroup* groups [[buffer(1)]], constant FuturesParams& p [[buffer(2)]],               \
    uint c [[thread_position_in_grid]]) {                                                             \
    futures_group<Sim>(results, p, groups, c);                                                        \
}

#endif  // __METAL_VERSION__
#endif
