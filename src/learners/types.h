// CPU / Metal ABI for the independent trainer. All offsets and strides are
// per learner. No member of this ABI addresses a self-play policy slot.
#pragma once
#ifndef __METAL_VERSION__
#include "../../envs/minigrid/rgb.h"
#endif

namespace learners {
#ifndef __METAL_VERSION__
using uint = mg::uint;
using ulong = mg::ulong;
#endif

// Tile sides are powers of two. Reduce to an exact divisor to avoid
// ever touching the next policy's contiguous matrix.
inline constexpr int fitTile(int dim, int requested) {
    return dim % requested == 0 ? requested :
        dim % (requested/2) == 0 ? requested/2 :
        dim % (requested/4) == 0 ? requested/4 : 8;
}

enum Mode { Train, Evaluate, Environments, Inference };
enum { ReplaySpan = 4 };
enum ViewMode { Full, Ego, RGB, EgoRGB };
enum Encoding { Compact, Relative, Objects };
enum Opt { AdamW, Muon };
enum Buffers {
    Arguments, Hyperparameters, State, Worlds, Streams, Hidden,
    Actors, Master, Momentum, Variance, Gradient,
    Activations, Derivatives, Recurrent, Heads, Records, Rewards,
    Evaluation, Atlas, MatrixTemp, MatrixGram, Residual, Poses, PoseWorlds, PoseAct, PoseIDs, Contexts, Items, EvalActions, Levels, BufferCount
};

struct Hyper {
    uint seed, optimizer, decay, normalize;
    float lr, entropy, clip, gamma;
    float lambda, vf, maxNorm, weightDecay;
    float beta1, beta2, eps, momentum;
};

struct Stats {
    uint steps, updates, rounds, episodes;
    uint successes, failures, truncations, faults;
    float rewardSum, policyEntropy, gradNorm, rate;
    float beta1Product, beta2Product, mean, stdev;
    float policyLoss, valueLoss, kl, clipped;
};

struct ItemTrace { int belief, action, open, front; };

struct Context {
    uint counts[6];
    uint first, recent;
};

struct Stream {
    uint episode;
    uint draws;
};

struct Record {
    float reward, logp, value, advantage;
    float target;
    int action, first, end;
};

struct Score {
    float reward;
    int steps, result, error;
};

struct Args {
    mg::Spec game;
    int learners;  // active learner count
    int limit;     // total decisions for the learning rate schedule
    int valid;     // actual decisions in the rollout
    int ticks;     // time steps including any partial step
    int first;     // time index of the first minibatch row
    int count;     // number of time steps in the minibatch
    int layer;     // matrix index for backward / optimizer
    int samples;   // valid decisions in this minibatch
    int sequence;  // ordinal in the minibatch permutation
    int chunks;    // number of minibatches
    int epoch;
    int evaluate;  // independent evaluation episodes per policy
    int blocks;    // 16-wide environment tiles per policy
    int mode;
    int base;      // learner offset for sequential control
    int random;    // evaluate a uniform random policy
    int physical;  // number of allocated policies
};

// Integer counter permutation. Sampling, shuffling and model initialization
// are separate domains. No draw depends on the physical learner index.
inline uint mixBits(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline uint randomWord(uint seed, uint stream, uint address) {
    // Counter-based Philox2x32, ten rounds.
    uint a = address;
    uint b = stream;
    for (int i = 0; i < 10; ++i) {
        ulong product = ulong(a)*0xd256d193ul;
        a = uint(product >> 32) ^ b ^ seed;
        b = uint(product);
        seed += 0x9e3779b9u;
    }
    return a;
}

inline float sample01(uint seed, uint stream, uint address) {
    return float(randomWord(seed,stream,address) >> 8) * 0x1p-24f;
}

// Disjoint game seed spaces. The CLI limits lane count and step budget
// to avoid wrapping the episode field in any legal rollout.
inline ulong gameSeed(uint seed, uint lane, uint episode, bool evaluation) {
    return (ulong(seed) << 32) | (ulong(evaluation) << 31) |
           (ulong(lane) << 23) | ulong(episode);
}

// A cyclic permutation of complete, contiguous truncated-BPTT segments.
// Retain the tail as the last minibatch when it has a different size.
inline int batchOffset(Args p, Hyper h, uint round) {
    if (p.chunks <= 1) return p.first;
    int groups = p.chunks;
    int stride = (p.ticks+groups-1)/groups;
    if (p.ticks % groups != 0) {
        // The host may supply a shorter final rollout. Its shape and
        // boundaries must stay fixed, even across different seeds.
        return p.first;
    }
    uint shift = randomWord(h.seed,0x20000000u+uint(p.epoch),round) % uint(groups);
    return ((int(shift)+p.sequence)%groups)*stride;
}
} // namespace learners
