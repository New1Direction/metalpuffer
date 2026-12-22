// CPU bridge for the benchmark only. No runtime dependency of MetalPuffer.
// Each operation is pure with respect to its arguments, including the
// episode and random counters. Array layouts are documented in bridge.py.
#include "../../../src/learners/types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace {
using u32 = std::uint32_t;
#if MP_OBJECTS
constexpr int D = 176, H = 32, Layers = 1;
#else
constexpr int D = 64, H = 64, Layers = 2;
#endif
constexpr int K = 8;
constexpr int Size = H*(D+1)+H*(H+1)*(Layers-1)+K*(H+1);

struct Lane {
    u32 seed, env, episode, decisions;
    mg::World world;
#if MP_OBJECTS
    learners::ItemTrace trace;
#endif
};
static_assert(sizeof(Lane)%4 == 0);
constexpr int Words = sizeof(Lane)/4;

float scalar(int t) {
    switch (mg::kind(t)) {
    case mg::Unseen: return -1.f;
    case mg::Empty: return 0.f;
    case mg::Wall: return -.75f;
    case mg::Lava: return -.625f;
    case mg::Goal: return 1.f;
    case mg::Door: return (.25f-.375f*mg::state(t))+mg::color(t)/64.f;
    case mg::Key: return .625f+mg::color(t)/64.f;
    case mg::Ball: return .5f+mg::color(t)/64.f;
    case mg::Box: return .75f+mg::color(t)/64.f;
    case mg::Agent: return .875f+mg::state(t)/64.f;
    default: return .125f+mg::color(t)/64.f;
    }
}

#if MP_OBJECTS
#include "../controls/objects.hpp"
#endif

void observe(mg::Spec spec, Lane& lane, float* dest) {
    const auto& w = lane.world;
    std::fill_n(dest,D,0.f);
    dest[w.dir] = 1.f;
    dest[4] = mg::kind(w.target)/8.f;
    dest[5] = mg::color(w.target)/5.f;
    dest[6] = mg::kind(w.other)/8.f;
    dest[7] = mg::color(w.other)/5.f;
    dest[8] = w.syntax*.25f;
#if MP_OBJECTS
    fullView(spec,lane,dest);
#else
    mg::ushort cells[49];
    mg::egocentric(spec,w,cells);
    for (int k = 0; k < 49; ++k) dest[12+k] = scalar(cells[k]);
#endif
}
void advance(mg::Spec spec, Lane& lane, int action) {
#if MP_OBJECTS
    lane.trace.action = action;
#endif
    mg::step(spec,lane.world,action);
}

void reset(Lane& l, mg::Spec spec, bool evaluation) {
    mg::reset(spec,l.world,learners::gameSeed(l.seed,l.env,l.episode,evaluation));
}

float reward(const mg::World& w, mg::Spec spec) {
    return w.result == 1 ? float(mg::successReward(spec,w.t)) : float(w.result);
}

// Use the same float32 CPU inference for every exported model. This
// ordering is independent of SIMD-group matrix instructions and XLA.
const float* dense(const float* w, const float* in, float* out, int rows, int cols, bool squash) {
    for (int r = 0; r < rows; ++r) {
        float x = 0;
        for (int i = 0; i < cols; ++i) x += in[i]*w[r*cols+i];
        x += w[rows*cols+r];
        out[r] = squash ? std::tanh(x) : x;
    }
    return w+rows*(cols+1);
}

void infer(const float* w, const float* x, float* head) {
    float a[H], b[H];
    w = dense(w,x,a,H,D,true);
    if constexpr (Layers == 2) {
        w = dense(w,a,b,H,H,true);
        dense(w,b,head,K,H,false);
    } else dense(w,a,head,K,H,false);
}

int choose(const float* head, int actions, float u) {
    float max = *std::max_element(head,head+actions);
    float probabilities[7], sum = 0;
    for (int a = 0; a < actions; ++a)
        sum += (probabilities[a] = std::exp(head[a]-max));
    float partial = 0.f;
    for (int a = 0; a < actions-1; ++a) {
        partial += probabilities[a]/sum;
        if (u < partial) return a;
    }
    return actions-1;
}

bool matched(int task) {
    switch (task) {
    case mg::Empty8: case mg::DoorKey: case mg::FourRooms: case mg::KeyCorridor:
    case mg::DynamicObstacles: case mg::SimpleCrossing: return true;
    default: return false;
    }
}
} // namespace

extern "C" int mgx_words() { return Words; }
extern "C" int mgx_size() { return Size; }
extern "C" int mgx_actions(int task) {
    return matched(task) ? mg::registry[task].spec.actions : 0;
}

extern "C" int mgx_weights(int task, int count, const u32* seeds, float* out) {
    if (!matched(task) || count < 1) return -1;
    int actions = mgx_actions(task);
    for (int l = 0; l < count; ++l) {
        int base = 0;
        bool zeroValue = false;
#if MP_OBJECTS
        zeroValue = task==mg::DoorKey || task==mg::KeyCorridor ||
                    task==mg::FourRooms || task==mg::SimpleCrossing;
#endif
        for (int layer = 0; layer <= Layers; ++layer) {
            int rows = layer == Layers ? K : H;
            int cols = layer == 0 ? D : H;
            for (int r = 0; r < rows; ++r) {
                float gain = layer < Layers ? 1.2f : r == 7 ? float(!zeroValue) : r < actions ? .01f : 0.f;
                float scale = gain*std::sqrt(3.f/cols);
                for (int c = 0; c < cols; ++c) {
                    int j = base+r*cols+c;
                    out[j] = scale*(2.f*learners::sample01(seeds[l],0x30000000u,u32(j))-1.f);
                }
                out[base+rows*cols+r] = 0.f;
            }
            base += rows*(cols+1);
        }
#if MP_OBJECTS
        initializeObjectChannels(out,task);
#endif
        out += Size;
    }
    return 0;
}

// Reset takes pairs (seed,lane). A step takes states and int32 actions.
// Output flags reflect the ACTUAL transition. After a terminal transition
// the new observations already show the next episode, with t equal to 0.
extern "C" int mgx_advance(int task, int count, const u32* in, const int* actions,
                           u32* out, float* features, int* time, float* rewards, int* ends) {
    if (!matched(task) || count < 1) return -1;
    mg::Spec spec = mg::registry[task].spec;
    for (int i = 0; i < count; ++i) {
        Lane l{};
        if (!actions) {
            l.seed = in[2*i];
            l.env = in[2*i+1];
            if (l.env >= 256) return -2;
            reset(l,spec,false);
            rewards[i] = 0.f;
            ends[i] = 0;
        } else {
            std::memcpy(&l,in+i*Words,sizeof(Lane));
            if (l.world.error || l.world.term || l.world.trunc) return -3;
            advance(spec,l,actions[i]);
            if (l.world.error) return -4;
            ++l.decisions;
            rewards[i] = reward(l.world,spec);
            ends[i] = l.world.term | (l.world.trunc << 1);
            if (ends[i]) {
                ++l.episode;
                reset(l,spec,false);
            }
        }
        if (l.world.error) return -5;
        observe(spec,l,features+D*i);
        time[i] = l.world.t;
        std::memcpy(out+i*Words,&l,sizeof(Lane));
    }
    return 0;
}

extern "C" int mgx_forward(int n, const float* w, const float* x, float* out) {
    if (n < 1) return -1;
    for (int i = 0; i < n; ++i) infer(w,x+i*D,out+i*K);
    return 0;
}

// Diagnostic CDF probe with the evaluator's counter stream and reduction.
extern "C" int mgx_choices(int task, int n, int lanes, const u32* seeds,
                           const float* heads, int* out) {
    int actions = mgx_actions(task);
    if (!actions || n < 1 || lanes < 1) return -1;
    for (int i = 0; i < n; ++i) {
        float u = learners::sample01(seeds[i],u32(i%lanes)|0x10000000u,u32(i/lanes));
        out[i] = choose(heads+K*i,actions,u);
    }
    return 0;
}

extern "C" int mgx_evaluate(int task, int n, int episodes, const u32* seeds,
                            const float* weights, float* rewards, int* ending, int* steps) {
    if (!matched(task) || n < 1 || episodes < 1 || episodes > 256) return -1;
    auto s = mg::registry[task].spec;
    float features[D], head[K];
    for (int i = 0; i < n; ++i) {
        for (int e = 0; e < episodes; ++e) {
            Lane l{};
            l.seed = seeds[i];
            l.env = e;
            reset(l,s,true);
            while (!(l.world.term || l.world.trunc)) {
                if (l.world.error || l.world.t >= s.limit) return -2;
                observe(s,l,features);
                infer(weights+i*Size,features,head);
                for (float f : head) if (!std::isfinite(f)) return -3;
                float u = learners::sample01(l.seed,u32(e)|0x10000000u,l.world.t);
                advance(s,l,choose(head,s.actions,u));
            }
            if (l.world.error) return -4;
            int j = i*episodes+e;
            rewards[j] = reward(l.world,s);
            ending[j] = l.world.term | (l.world.trunc << 1);
            steps[j] = l.world.t;
        }
    }
    return 0;
}
