// The live training on the site: many independent PPO policies on MiniGrid Empty 8x8, on the CPU.
//
// The game is the repository's own (envs/minigrid). The learning is a small port of the recipe that
// `make demo` runs, following shaders/learners: the same 16-unit network, inputs, starting weights,
// random numbers, rollouts of 16 games by 64 steps, two passes per rollout, clipped PPO and AdamW.
// It uses 32-bit floats throughout, where the demo keeps activations in 16 bits, so weights differ.
//
// Empty 8x8 has one board and 144 positions. Like the demo, this computes the network once per
// position and looks the answer up for each decision, which skips repeated work without changing it.
#include <math.h>
#include <string.h>
#include <wasm_simd128.h>

#include "../../envs/minigrid/observe.h"
#include "../../src/learners/compact.h"

#define EXPORT(name) extern "C" __attribute__((export_name(name)))

namespace {
using mg::uint;
using mg::ulong;

constexpr mg::Spec Game = mg::registry[mg::Empty8].spec;
constexpr int H = 16, D = 96, A = 7, X = learners::LiveInputs;       // network
constexpr int E = 16, T = 64, Epochs = 2, Batch = E*T;               // rollout
constexpr int Poses = 4*(Game.w-2)*(Game.h-2), Most = 512;
constexpr float Rate = .003f, Entropy = .01f, Clip = .2f, Gamma = .99f, Lambda = .95f;
constexpr float ValueCost = .5f, MaxNorm = .5f, Beta1 = .9f, Beta2 = .999f, Eps = 1e-5f;
constexpr int Encoder = H*X, HeadAt = Encoder+H, Params = HeadAt+8*H+8;  // stored weights

// ---- Random numbers, as in src/learners/types.h ----
inline uint randomWord(uint seed, uint stream, uint address) {
    uint a = address, b = stream;
    for (int i = 0; i < 10; ++i) {
        ulong product = ulong(a)*0xd256d193ull;
        a = uint(product >> 32)^b^seed;
        b = uint(product);
        seed += 0x9e3779b9u;
    }
    return a;
}
inline float sample01(uint seed, uint stream, uint address) {
    return float(randomWord(seed,stream,address) >> 8)*0x1p-24f;
}
inline ulong gameSeed(uint seed, uint lane, uint episode, bool evaluation) {
    return (ulong(seed) << 32)|(ulong(evaluation) << 31)|(ulong(lane) << 23)|ulong(episode);
}

// ---- Four floats at a time ----
typedef v128_t V;
inline V set(float x) { return wasm_f32x4_splat(x); }
inline V load(const float* p) { return wasm_v128_load(p); }
inline void store(float* p, V x) { wasm_v128_store(p,x); }
inline V add(V a, V b) { return wasm_f32x4_add(a,b); }
inline V sub(V a, V b) { return wasm_f32x4_sub(a,b); }
inline V mul(V a, V b) { return wasm_f32x4_mul(a,b); }
inline V over(V a, V b) { return wasm_f32x4_div(a,b); }
inline float sum(V x) {
    return wasm_f32x4_extract_lane(x,0)+wasm_f32x4_extract_lane(x,1)+wasm_f32x4_extract_lane(x,2)+wasm_f32x4_extract_lane(x,3);
}
// The polynomial of shaders/learners/tanh.metal.
inline V tanh4(V x) {
    V z = wasm_f32x4_pmax(set(-5.f),wasm_f32x4_pmin(set(5.f),x)), s = mul(z,z);
    V p = add(mul(add(mul(add(mul(set(5.183170742384391e-06f),s),set(2.509030979126692e-03f)),s),set(.125482439994812f)),s),set(.9999999403953552f));
    V q = add(mul(add(mul(add(mul(set(1.690420031081885e-04f),s),set(2.2115083411335945e-02f)),s),set(.45881515741348267f)),s),set(1.f));
    return over(mul(z,p),q);
}

// ---- What the policy sees at each position ----
inline float scalarTile(int t) {
    switch (mg::kind(t)) {
    case mg::Wall: return -.75f;
    case mg::Goal: return 1.f;
    case mg::Agent: return .875f+mg::state(t)/64.f;
    default: return 0.f;
    }
}
alignas(16) float inputs[Poses][X];
inline int poseID(const mg::World& g) { return 4*((g.y-1)*(Game.w-2)+g.x-1)+g.dir; }

// The relative encoder of shaders/learners/observe.metal, for a board with walls and one goal.
void features(const mg::World& g, float* out) {
    float full[D] = {};
    full[g.dir] = 1.f;
    full[9] = 2.f*g.x/float(Game.w-1)-1;
    full[10] = 2.f*g.y/float(Game.h-1)-1;
    int a = mg::dx(g.dir), b = mg::dy(g.dir), nearest = 1000;
    for (int v = 0; v < Game.h; ++v) for (int u = 0; u < Game.w; ++u) {
        int obj = mg::full(Game,g,v*Game.w+u), k = mg::kind(obj);
        int f = a*(u-g.x)+b*(v-g.y), r = a*(v-g.y)-b*(u-g.x);
        if (f >= -1 && f <= 3 && mg::mag(r) <= 2) full[12+(3-f)*5+r+2] = scalarTile(obj);
        if (f == 1 && r == 0) full[37+k] = 1.f;
        if (k != mg::Goal) continue;
        int dist = mg::mag(f)+mg::mag(r);
        if (dist >= nearest) continue;
        nearest = dist;
        float n = float(dist+1);
        full[48] = f/n;
        full[49] = r/n;
        full[50] = float((f > 0)-(f < 0));
        full[51] = float((r > 0)-(r < 0));
        full[52] = 1.f/n;
        full[53] = scalarTile(obj);
    }
    for (int i = 0; i < X; ++i) out[i] = full[learners::liveColumn(i)];
}

struct Step { float logp, value, advantage, target, reward; unsigned char pose, action, end; };
struct Learner {
    alignas(16) float w[Params], m[Params], v[Params];
    mg::World worlds[E];
    uint episode[E], draws[E], seed, steps, faults;
    float beta1, beta2;
    unsigned char trail[260];   // the poses of the last finished game in lane 0
    unsigned char walk[260];
    int trailLength, walkLength;
};

Learner* all;
int count = 0, limit = 1000000;
float rewards[Game.limit+1];

// The network at every position: hidden units, action log probabilities, probabilities, values.
alignas(16) float hidden[Poses][H], logp[Poses][8], prob[Poses][8], value[Poses], spread[Poses];
Step steps[Batch];

void forward(const Learner& l) {
    const float *bias = l.w+Encoder, *head = l.w+HeadAt, *headBias = head+8*H;
    for (int p = 0; p < Poses; ++p) {
        const float* x = inputs[p];
        for (int j = 0; j < H; j += 4) {
            V s[4];
            for (int k = 0; k < 4; ++k) {
                const float* w = l.w+(j+k)*X;
                V t = mul(load(w),load(x));
                for (int i = 4; i < X; i += 4) t = add(t,mul(load(w+i),load(x+i)));
                s[k] = t;
            }
            V a = add(wasm_i32x4_shuffle(s[0],s[1],0,1,4,5),wasm_i32x4_shuffle(s[0],s[1],2,3,6,7));
            V b = add(wasm_i32x4_shuffle(s[2],s[3],0,1,4,5),wasm_i32x4_shuffle(s[2],s[3],2,3,6,7));
            V total = add(wasm_i32x4_shuffle(a,b,0,2,4,6),wasm_i32x4_shuffle(a,b,1,3,5,7));
            store(hidden[p]+j,tanh4(add(total,load(bias+j))));
        }
        float logits[8];
        for (int o = 0; o < 8; ++o) {
            V t = mul(load(head+o*H),load(hidden[p]));
            for (int j = 4; j < H; j += 4) t = add(t,mul(load(head+o*H+j),load(hidden[p]+j)));
            logits[o] = sum(t)+headBias[o];
        }
        float top = logits[0], total = 0, h = 0;
        for (int a = 1; a < A; ++a) top = logits[a] > top ? logits[a] : top;
        for (int a = 0; a < A; ++a) total += prob[p][a] = expf(logits[a]-top);
        float norm = logf(total);
        for (int a = 0; a < A; ++a) {
            prob[p][a] /= total;
            logp[p][a] = logits[a]-top-norm;
            h -= prob[p][a]*logp[p][a];
        }
        spread[p] = h;
        value[p] = logits[7];
    }
}
inline int choose(const float* p, float u) {
    float cdf = 0;
    for (int a = 0; a < A-1; ++a) if (u < (cdf += p[a])) return a;
    return A-1;
}

void rollout(Learner& l) {
    for (int e = 0; e < E; ++e) {
        mg::World& g = l.worlds[e];
        for (int t = 0; t < T; ++t) {
            Step& s = steps[t*E+e];
            int p = poseID(g);
            if (e == 0 && l.walkLength < 259) l.walk[l.walkLength++] = (unsigned char)p;
            int a = choose(prob[p],sample01(l.seed,uint(e),l.draws[e]++));
            s.pose = (unsigned char)p;
            s.action = (unsigned char)a;
            s.logp = logp[p][a];
            s.value = value[p];
            mg::step(Game,g,a);
            if (g.error) ++l.faults;
            s.reward = g.result == 1 ? rewards[g.t] : 0.f;
            s.end = g.term || g.trunc;
            if (!s.end) continue;
            if (e == 0) {
                l.walk[l.walkLength++] = (unsigned char)poseID(g);
                memcpy(l.trail,l.walk,sizeof(l.trail));
                l.trailLength = l.walkLength;
                l.walkLength = 0;
            }
            mg::reset(Game,g,gameSeed(l.seed,uint(e),++l.episode[e],false));
        }
        float next = value[poseID(g)], adv = 0;
        for (int t = T-1; t >= 0; --t) {
            Step& s = steps[t*E+e];
            float keep = s.end ? 0.f : Gamma;
            adv = s.reward+keep*next-s.value+keep*Lambda*adv;
            next = s.value;
            s.advantage = adv;
            s.target = adv+s.value;
        }
    }
}

// One pass over the rollout. The loss of shaders/learners/ppo.metal, with its gradient summed per
// position before going back through the network, which gives the same total.
void learn(Learner& l, float rate, float mean, float deviation) {
    alignas(16) float dHead[Poses][8] = {}, grad[Params] = {};
    for (int i = 0; i < Batch; ++i) {
        const Step& s = steps[i];
        const float *lp = logp[s.pose], *pr = prob[s.pose];
        float ratio = expf(lp[s.action]-s.logp), adv = (s.advantage-mean)/(deviation+1e-8f);
        float bounded = ratio < 1-Clip ? 1-Clip : ratio > 1+Clip ? 1+Clip : ratio;
        float raw = adv*ratio, pg = raw > adv*bounded ? 0.f : -raw;
        float* g = dHead[s.pose];
        for (int a = 0; a < A; ++a) g[a] += pg*(float(a == s.action)-pr[a])+Entropy*pr[a]*(lp[a]+spread[s.pose]);
        float delta = value[s.pose]-s.value, err = value[s.pose]-s.target;
        float near = s.value+(delta < -Clip ? -Clip : delta > Clip ? Clip : delta)-s.target;
        if (!(fabsf(delta) > Clip && near*near > err*err)) g[7] += ValueCost*err;
    }
    const float* head = l.w+HeadAt;
    float *gBias = grad+Encoder, *gHead = grad+HeadAt, *gHeadBias = gHead+8*H;
    for (int p = 0; p < Poses; ++p) {
        const float *x = inputs[p], *h = hidden[p], *d = dHead[p];
        alignas(16) float dh[H];
        for (int j = 0; j < H; j += 4) {
            V t = set(0), y = load(h+j);
            for (int o = 0; o < 8; ++o) {
                V k = set(d[o]);
                t = add(t,mul(k,load(head+o*H+j)));
                store(gHead+o*H+j,add(load(gHead+o*H+j),mul(k,y)));
            }
            t = mul(t,sub(set(1.f),mul(y,y)));
            store(dh+j,t);
            store(gBias+j,add(load(gBias+j),t));
        }
        for (int o = 0; o < 8; ++o) gHeadBias[o] += d[o];
        for (int j = 0; j < H; ++j) {
            V k = set(dh[j]);
            float* row = grad+j*X;
            for (int i = 0; i < X; i += 4) store(row+i,add(load(row+i),mul(k,load(x+i))));
        }
    }
    V squares = set(0);
    for (int i = 0; i < Params; i += 4) {
        V g = mul(load(grad+i),set(1.f/Batch));
        store(grad+i,g);
        squares = add(squares,mul(g,g));
    }
    float norm = sqrtf(sum(squares)), scale = norm > MaxNorm ? MaxNorm/(norm+1e-6f) : 1.f;
    l.beta1 *= Beta1;
    l.beta2 *= Beta2;
    V k = set(scale), c1 = set(1.f/(1.f-l.beta1)), c2 = set(1.f/(1.f-l.beta2)), r = set(rate);
    for (int i = 0; i < Params; i += 4) {
        V g = mul(load(grad+i),k);
        V m = add(mul(set(Beta1),load(l.m+i)),mul(set(1-Beta1),g));
        V v = add(mul(set(Beta2),load(l.v+i)),mul(set(1-Beta2),mul(g,g)));
        store(l.m+i,m);
        store(l.v+i,v);
        store(l.w+i,sub(load(l.w+i),mul(r,over(mul(m,c1),add(wasm_f32x4_sqrt(mul(v,c2)),set(Eps))))));
    }
    if (!(norm < 1e30f)) ++l.faults;
}
static_assert(Params%4 == 0 && X%4 == 0);
}  // namespace

// Start `learners` policies from scratch with consecutive seeds. Returns where display() writes.
EXPORT("create") int create(int learners, unsigned seed, int decisions) {
    if (learners < 1 || learners > Most) return 0;
    count = learners;
    limit = decisions;
    if (!all) {
        size_t need = sizeof(Learner)*Most, at = size_t(__builtin_wasm_memory_size(0))*65536;
        if (__builtin_wasm_memory_grow(0,(need+65535)/65536) == size_t(-1)) return 0;
        all = reinterpret_cast<Learner*>(at);
    }
    for (int t = 0; t <= Game.limit; ++t) rewards[t] = float(mg::successReward(Game,t));
    static mg::World probe;
    for (int p = 0; p < Poses; ++p) {
        mg::reset(Game,probe,0);
        probe.x = p/4%(Game.w-2)+1;
        probe.y = p/4/(Game.w-2)+1;
        probe.dir = p%4;
        features(probe,inputs[p]);
    }
    for (int i = 0; i < count; ++i) {
        Learner& l = all[i];
        memset(&l,0,sizeof(l));
        l.seed = seed+uint(i);
        l.beta1 = l.beta2 = 1;
        // Addresses follow the full 96-column layout, so a seed starts from the same weights as the demo.
        auto start = [&](float gain, int inputsWide, int address) {
            return gain*sqrtf(3.f/float(inputsWide))*(2.f*sample01(l.seed,0x30000000u,uint(address))-1.f);
        };
        for (int j = 0; j < H; ++j) for (int k = 0; k < X; ++k)
            l.w[j*X+k] = start(1.2f,D,j*D+learners::liveColumn(k));
        for (int o = 0; o < 8; ++o) for (int j = 0; j < H; ++j)
            l.w[HeadAt+o*H+j] = start(o == 7 ? 1.f : .01f,H,H*(D+1)+o*H+j);
        for (int e = 0; e < E; ++e) mg::reset(Game,l.worlds[e],gameSeed(l.seed,uint(e),0,false));
    }
    return 1;
}

// One rollout and its updates for policies [first,last). 1,024 decisions each.
EXPORT("train") void train(int first, int last) {
    for (int i = first; i < last && i < count; ++i) {
        Learner& l = all[i];
        forward(l);
        rollout(l);
        float part = 1.f-float(l.steps)/float(limit), rate = Rate*(part > 0 ? part : 0);
        l.steps += Batch;
        float mean = 0, square = 0;
        for (int s = 0; s < Batch; ++s) mean += steps[s].advantage;
        mean /= Batch;
        for (int s = 0; s < Batch; ++s) square += (steps[s].advantage-mean)*(steps[s].advantage-mean);
        float deviation = sqrtf(square/Batch);
        for (int pass = 0; pass < Epochs; ++pass) {
            if (pass) forward(l);
            learn(l,rate,mean,deviation);
        }
    }
}

// Play fresh games with a policy as it is now, sampling its actions, as the demo's evaluation does.
// Returns the mean return. won() then gives the share of those games that reached the goal.
float lastWon = 0;
EXPORT("evaluate") float evaluate(int i, int games) {
    Learner& l = all[i];
    static mg::World g;
    forward(l);
    float total = 0;
    int won = 0;
    for (int e = 0; e < games; ++e) {
        mg::reset(Game,g,gameSeed(l.seed,uint(e),0,true));
        for (uint t = 0; !g.term && !g.trunc; ++t) mg::step(Game,g,choose(prob[poseID(g)],sample01(l.seed,uint(e)|0x10000000u,t)));
        if (g.result == 1) { total += rewards[g.t]; ++won; }
    }
    lastWon = float(won)/games;
    return total/games;
}
EXPORT("won") float won() { return lastWon; }  // for evaluate() and expect()

// The exact average score of a policy as it is now, without playing a game. With one board and 144
// positions, the chance of being at each position can be carried forward step by step.
EXPORT("expect") float expect(int i) {
    static unsigned char to[Poses][3];
    static bool ready = false;
    constexpr int Finish = 255;
    if (!ready) {
        for (int p = 0; p < Poses; ++p) {
            int d = p%4, x = p/4%(Game.w-2)+1+mg::dx(d), y = p/4/(Game.w-2)+1+mg::dy(d);
            bool wall = x < 1 || y < 1 || x > Game.w-2 || y > Game.h-2, goal = x == Game.w-2 && y == Game.h-2;
            to[p][mg::Left] = (unsigned char)(p-d+(d+3)%4);
            to[p][mg::Right] = (unsigned char)(p-d+(d+1)%4);
            to[p][mg::Forward] = (unsigned char)(wall ? p : goal ? Finish : 4*((y-1)*(Game.w-2)+x-1)+d);
        }
        ready = true;
    }
    forward(all[i]);
    float now[Poses] = {}, total = 0, won = 0;
    now[0] = 1;  // the top left corner, facing right
    for (int t = 1; t <= Game.limit; ++t) {
        float next[Poses] = {}, left = 0;
        for (int p = 0; p < Poses; ++p) {
            float m = now[p];
            if (m < 1e-9f) continue;
            const float* a = prob[p];
            float move = a[mg::Forward], l = a[mg::Left], r = a[mg::Right];
            next[to[p][mg::Left]] += m*l;
            next[to[p][mg::Right]] += m*r;
            next[p] += m*(1-l-r-move);  // the other four actions do nothing here
            if (to[p][mg::Forward] == Finish) { won += m*move; total += m*move*rewards[t]; }
            else next[to[p][mg::Forward]] += m*move;
        }
        for (int p = 0; p < Poses; ++p) left += now[p] = next[p];
        if (left < 1e-5f) break;
    }
    lastWon = won;
    return total;
}

EXPORT("decisions") unsigned decisions(int i) { return all[i].steps; }
EXPORT("faults") unsigned faults(int i) { return all[i].faults; }

// The last finished game of a policy, as positions: 4*((y-1)*6+x-1)+direction.
EXPORT("trail") const unsigned char* trail(int i) { return all[i].trail; }
EXPORT("trailLength") int trailLength(int i) { return all[i].trailLength; }
