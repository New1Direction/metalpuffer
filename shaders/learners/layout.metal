// Compile-time specialization constants (see src/learners/config.hpp).
// Each batch member has a disjoint contiguous interval in every arena.
using namespace learners;
#if LP_HALF
typedef half real;
typedef half2 real2;
typedef simdgroup_half8x8 Fragment;
#else
typedef float real;
typedef float2 real2;
typedef simdgroup_float8x8 Fragment;
#endif

enum {
    H = LP_H, D = LP_D, N = LP_N, A = LP_A,
    X = LP_X,   // stored input columns, D unless some are left out
    E = LP_E, T = LP_T, Rows = ((LP_E + 15)/16)*16,
    B = Rows*T, Slots = B+Rows, Q = LP_REC ? 3*H : H,
    Width = 8, Rsg = LP_ROLL_GROUPS, Rthreads = 32*Rsg,
    HeadParam = H*(D+1)+(N-1)*Q*(H+1),
    Params = HeadParam + Width*(H+1),
    ActivationSize = Slots*(X+N*H),
    DeltaSize = B*(H+(N-1)*Q+Width),
    HiddenSize = LP_REC ? (N-1)*H : 1
};
// Mixed-precision tensors can hold more than INT_MAX half elements
// within the memory limit. Widen before multiplying by the policy index.
inline ulong actBase(int l) { return ulong(l)*ActivationSize; }
inline ulong gradBase(int l) { return ulong(l)*DeltaSize; }
inline int inDim(int i) { return i == 0 ? D : H; }
inline int outDim(int i) { return i == N ? Width : (i == 0 ? H : Q); }
inline int matrixBase(int i) { return i == 0 ? 0 : H*(D+1)+(i-1)*Q*(H+1); }
inline int biasBase(int i) { return matrixBase(i)+inDim(i)*outDim(i); }
inline int inputBase(int i) { return i == 0 ? 0 : Slots*(X+(i-1)*H); }
inline int deltaBase(int i) { return i == 0 ? 0 : B*(H+(i-1)*Q); }
inline int fragRow(uint lane) { return int(((lane>>2)&4) + ((lane>>1)&3)); }
inline int fragCol(uint lane) { return int((((lane>>2)&2)<<1) + ((lane&1)<<1)); }
inline float2 pairOf(thread simdgroup_float8x8& x) {
    return float2(x.thread_elements()[0],x.thread_elements()[1]);
}
inline float2 bias2(device const float* w, int base) {
    return float2(w[base],w[base+1]);
}
inline float2 sigmoid2(float2 x) { return 1.f/(1.f+exp(-x)); }
inline float reduceSum(float x, uint tid, uint total, threadgroup float* group) {
    float v = simd_sum(x);
    if (!(tid & 31u)) group[tid/32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = simd_sum((tid & 31u) < total/32u ? group[tid & 31u] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}
inline int minibatch(Args p, Hyper h, device const Stats& s) {
    return (p.valid == E*T ? batchOffset(p,h,s.rounds) : p.first)*Rows;
}
inline bool validRow(int row, int decisions) {
    return (row % Rows < E) && (row / Rows)*E + row % Rows < decisions;
}

// An eight-float head keeps one value column and up to seven actions.
// Unused action slots never participate in normalization.
struct Distribution {
    float prob[7];
    float logp[7];
    float entropy;
};
inline Distribution categorical(thread const float* logits) {
    Distribution d;
    float maximum = logits[0];
    for (int j = 1; j < A; ++j) maximum = max(maximum,logits[j]);
    float denom = 0.f;
    for (int j = 0; j < A; ++j) {
        d.prob[j] = exp(logits[j]-maximum);
        denom += d.prob[j];
    }
    float normalizer = log(denom);
    d.entropy = 0.f;
    for (int j = 0; j < A; ++j) {
        d.prob[j] /= denom;
        d.logp[j] = (logits[j]-maximum)-normalizer;
        d.entropy -= d.prob[j]*d.logp[j];
    }
    return d;
}
inline int choose(thread const Distribution& d, float u) {
    float cdf = 0.f;
    for (int j = 0; j < A-1; ++j) {
        cdf += d.prob[j];
        if (u < cdf) return j;
    }
    return A-1;
}

inline int poseID(mg::Spec s, device const mg::World& g) {
    return 4*((g.y-1)*(s.w-2)+g.x-1)+g.dir;
}
inline int poseCount(mg::Spec s) {
    return (4*(s.w-2)*(s.h-2)+15)/16*16;
}
