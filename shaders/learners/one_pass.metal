// One learning pass of a policy in one dispatch, for the 32-wide, one-layer network on games with a compact input row.
//
//   first_update    the pass right after the rollout, which reuses the rollout's own activations
//   replay_update   every later pass: forward, loss and backward
//
// Each policy gets one threadgroup of 128 threads, and nothing in between goes to device memory. --one-pass says how much
// runs here: 0 nothing, 1 the later passes, 2 every pass, 3 every pass with its Adam step and the first pass's advantages.
// Below 3, `adamw` (update.metal) takes the step. Config::passLevel() in config.hpp says when each level can be used.
//
// Every sum adds the same half-precision numbers in the same order as the separate stages, so weights, optimizer state
// and scores keep their bits. bench/learners/tests/one_pass.py checks that on whole checkpoints.
#if LP_ONE_PASS && LP_HALF && !LP_REC && !LP_TAB && LP_N == 1 && LP_H == 32 && LP_OBS_LANES == 1 && LP_FUSE && !LP_REFRESH && !LP_PAD && !LP_DUMP
#ifdef LP_X
enum { StoredInputs = LP_X };
#else
enum { StoredInputs = LP_D };
#endif
enum {
    PassRows = 128,                              // one row per thread in the loss, as in lossBody
    LiveTiles = LP_LIVE_D/8,
    LeftTiles = (LiveTiles+1)/2, RightTiles = LiveTiles-LeftTiles,
    ForwardTiles = 4                             // 8-row blocks that share one weight fragment
};
static_assert(LP_LIVE_D%8 == 0 && LP_LIVE_D <= StoredInputs && 32%(8*ForwardTiles) == 0, "tile shape");

inline int gradientColumn(int c) {
#if LP_COMPACT
    return liveColumn(c);
#else
    return c;
#endif
}

// Gradients of one policy, packed: stored first-layer columns, hidden biases, head weights, head biases.
enum { GradientSize = H*StoredInputs+H+8*(H+1) };
inline int packed(int j) {
    if (j >= H*D) return j-H*D+H*StoredInputs;
#if LP_COMPACT
    return j/D*StoredInputs+liveSlot(j%D);
#else
    return j;
#endif
}
inline bool noGradient(int j) {
    return !LP_COMPACT && j < H*D && j%D >= LP_LIVE_D;
}

// `adamw` for 128 threads and gradients in threadgroup memory. Thread t adds the same squares as threads t and t+128
// did there, so the norm has the same bits. Only for plain Adam: no Muon and no weight decay.
inline void adamHere(Hyper h, device Stats& s, device real* actor, device float* master, device float* momentum,
                     device float* variance, threadgroup const float* grad, threadgroup float* sums,
                     uint tid, uint sg, uint lane) {
    float rate = s.rate;
    float b1 = s.beta1Product*h.beta1;
    float b2 = s.beta2Product*h.beta2;
    for (int half128 = 0; half128 < 2; ++half128) {
        float sq = 0;
        for (int j = int(tid)+128*half128; j < Params; j += 256) {
            if (unusedWeight(j) || noGradient(j)) continue;
            float d = grad[packed(j)];
            sq += d*d;
        }
        float v = simd_sum(sq);
        if (lane == 0) sums[int(sg)+4*half128] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm = sqrt(simd_sum(lane < 8 ? sums[lane] : 0.f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = clipFactor(norm,h.maxNorm);
    int invalid = 0;
    for (int j = int(tid); j < Params; j += 128) {
        if (unusedWeight(j)) continue;
        float g = noGradient(j) ? 0.f : grad[packed(j)]*scale;
        float m = h.beta1*momentum[j]+(1.f-h.beta1)*g;
        float v = h.beta2*variance[j]+(1.f-h.beta2)*g*g;
        momentum[j] = m;
        variance[j] = v;
        float w = master[j]*(1.f-rate*h.weightDecay)-rate*(m/(1.f-b1))/(sqrt(v/(1.f-b2))+h.eps);
        master[j] = w;
        writeActor(actor,j,w);
        invalid |= !isfinite(w) || !isfinite(float(real(w))) || !isfinite(v);
    }
    float errors = reduceSum(float(invalid),tid,128,sums);
    if (tid == 0) {
        s.gradNorm = norm;
        s.beta1Product = b1;
        s.beta2Product = b2;
        ++s.updates;
        if (errors || !isfinite(norm)) ++s.faults;
    }
}

struct LossSums { float policy, critic, entropy, kl, clipped; };

// The body of lossBody's row loop, expression for expression.
inline void lossRow(Hyper h, Record row, float mean, float stdev, thread const float* logits,
                    threadgroup real* out, thread LossSums& s) {
    Distribution d = categorical(logits);
    float diff = d.logp[row.action]-row.logp;
    float ratio = exp(diff);
    float adv = h.normalize ? (row.advantage-mean)/(stdev+1e-8f) : row.advantage;
    float raw = adv*ratio;
    float bound = adv*clamp(ratio,1.f-h.clip,1.f+h.clip);
    float pg = raw > bound ? 0.f : -raw;
    for (int a = 0; a < A; ++a) {
        float grad = pg*(float(row.action == a)-d.prob[a]);
        grad += h.entropy*d.prob[a]*(d.logp[a]+d.entropy);
        out[a] = real(grad);
    }
    for (int a = A; a < 7; ++a) out[a] = real(0);
    float value = logits[7];
    float delta = value-row.value;
    float err = value-row.target;
    float bounded = row.value+clamp(delta,-h.clip,h.clip)-row.target;
    bool clampValue = abs(delta) > h.clip && bounded*bounded > err*err;
    out[7] = real(clampValue ? 0.f : h.vf*err);
    s.policy -= min(raw,bound);
    s.critic += .5f*max(err*err,bounded*bounded);
    s.entropy += d.entropy;
    s.kl += ratio-1.f-diff;
    s.clipped += float(abs(ratio-1.f) > h.clip);
}

// Forward pass of 32 rows by one SIMD group: h = tanh(x W^T + b), then the eight outputs.
inline void forwardRows(int row, int rows, device const real* x, device const real* w, device const float* fp,
                        threadgroup real* hid, threadgroup float* logits, uint lane) {
    int r = fragRow(lane), c = fragCol(lane);
    auto zero = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (int b = 0; b < rows; b += 8*ForwardTiles) {
        simdgroup_float8x8 a[ForwardTiles][4], out[ForwardTiles];
        #pragma unroll
        for (int f = 0; f < ForwardTiles; ++f) {
            out[f] = zero;
            #pragma unroll
            for (int j = 0; j < 4; ++j) a[f][j] = zero;
        }
        for (int k = 0; k < LP_LIVE_D; k += 8) {
            Fragment o[ForwardTiles];
            #pragma unroll
            for (int f = 0; f < ForwardTiles; ++f) loadObservation(o[f],x,row+b+f*8,k);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                Fragment weight;
                simdgroup_load(weight,w+j*8*StoredInputs+k,StoredInputs,ulong2(0),true);
                #pragma unroll
                for (int f = 0; f < ForwardTiles; ++f)
                    simdgroup_multiply_accumulate(a[f][j],o[f],weight,a[f][j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            Fragment head;
            simdgroup_load(head,w+HeadParam+j*8,H,ulong2(0),true);
            float2 offset = bias2(fp,biasBase(0)+j*8+c);
            #pragma unroll
            for (int f = 0; f < ForwardTiles; ++f) {
                real2 pair = storedTanh(pairOf(a[f][j])+offset,real(0));
                *(threadgroup real2*)(hid+(b+f*8+r)*H+j*8+c) = pair;
                Fragment y;
                y.thread_elements()[0] = pair.x;
                y.thread_elements()[1] = pair.y;
                simdgroup_multiply_accumulate(out[f],y,head,out[f]);
            }
        }
        float2 offset = bias2(fp,biasBase(N)+c);
        #pragma unroll
        for (int f = 0; f < ForwardTiles; ++f)
            *(threadgroup float2*)(logits+(b+f*8+r)*8+c) = pairOf(out[f])+offset;
    }
}

// SIMD groups 0 and 2 own the left input columns and the hidden biases, 1 and 3 the right columns and the head.
// Groups 0 and 1 own hidden units 0..15, 2 and 3 own 16..31.
template<bool Replay>
inline void onePass(Args p, Hyper h, int l, device Stats* stats, device const Record* records,
                    device real* actors, device float* master, device float* momentum, device float* variance,
                    device const real* activations, device const float* heads, device float* grad,
                    threadgroup real* hid, threadgroup float* logits, threadgroup real* dl,
                    threadgroup float* packedGrad, threadgroup float* sums, uint tid, uint sg, uint lane) {
    int start = minibatch(p,h,stats[l]);
    int total = p.count*Rows;
    float mean = stats[l].mean, stdev = stats[l].stdev;
    device const Record* record = records+l*Slots+start;
    device const float* stored = heads+(l*Slots+start)*8;
    device const real* w = actors+l*Params;
    device const float* fp = master+l*Params;
    device const real* x = activations+actBase(l);
    device const real* act = x+inputBase(N)+start*H;
    int r = fragRow(lane), c = fragCol(lane);
    bool right = sg & 1;
    int unit = int(sg>>1)*16;
    int left = right ? LeftTiles*8 : 0;
    int tiles = right ? RightTiles : LeftTiles;
    auto zero = make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto ones = make_filled_simdgroup_matrix<real,8,8>(real(1));
    simdgroup_float8x8 dW[2][LeftTiles], extra[2], db = zero;   // extra: hidden bias (left) or head weights (right)
    Fragment headWeight[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        simdgroup_load(headWeight[u],w+HeadParam+unit+u*8,H,ulong2(0),true);
        extra[u] = zero;
        #pragma unroll
        for (int v = 0; v < LeftTiles; ++v) dW[u][v] = zero;
    }
    LossSums s = {0,0,0,0,0};
    for (int first = 0; first < total; first += PassRows) {
        if (Replay) {
            int row = first+int(sg)*32;
            forwardRows(start+row,clamp(total-row,0,32),x,w,fp,hid+sg*32*H,logits+sg*32*8,lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int j = first+int(tid);
        if (j < total) {
            threadgroup real* out = dl+tid*8;
            if (validRow(start+j,p.valid)) {
                float z[8];
                #pragma unroll
                for (int a = 0; a < 8; ++a) z[a] = Replay ? logits[tid*8+a] : stored[j*8+a];
                lossRow(h,record[j],mean,stdev,z,out,s);
            } else {
                #pragma unroll
                for (int a = 0; a < 8; ++a) out[a] = real(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int rows = min(int(PassRows),total-first);
        for (int t = 0; t < rows; t += 8) {
            Fragment g, gt, o[LeftTiles];
            simdgroup_load(g,dl+t*8,8);
            simdgroup_load(gt,dl+t*8,8,ulong2(0),true);
            #pragma unroll
            for (int v = 0; v < LeftTiles; ++v)
                if (v < tiles) loadObservation(o[v],x,start+first+t,left+v*8);
            if (right) simdgroup_multiply_accumulate(db,gt,ones,db);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                // Tiles are turned as they load. z = (g headWeight)^T * (1-y^2) adds the same products in the same order.
                Fragment y, z;
                if (Replay) simdgroup_load(y,hid+t*H+unit+u*8,H,ulong2(0),true);
                else simdgroup_load(y,act+(first+t)*H+unit+u*8,H,ulong2(0),true);
                simdgroup_float8x8 dh;
                simdgroup_multiply_accumulate(dh,headWeight[u],gt,zero);
                float2 a(y.thread_elements()[0],y.thread_elements()[1]);
                real2 d = real2(pairOf(dh)*(1.f-a*a));
                z.thread_elements()[0] = d.x;
                z.thread_elements()[1] = d.y;
                if (right) simdgroup_multiply_accumulate(extra[u],y,g,extra[u]);
                else simdgroup_multiply_accumulate(extra[u],z,ones,extra[u]);
                #pragma unroll
                for (int v = 0; v < LeftTiles; ++v)
                    if (v < tiles) simdgroup_multiply_accumulate(dW[u][v],z,o[v],dW[u][v]);
            }
        }
        // The next block overwrites hid, logits and dl.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float n = float(p.samples);
#if LP_ONE_PASS > 2
    // hid, logits and dl are finished, so the gradients take their place.
    threadgroup float* out = packedGrad;
#define LP_AT(row,slot) ((row)*StoredInputs+(slot))
    constexpr int Biases = H*StoredInputs;
#else
    device float* out = grad+l*Params;
#define LP_AT(row,slot) ((row)*D+gradientColumn(slot))
    constexpr int Biases = H*D;
#endif
    constexpr int Head = Biases+H;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int j = unit+u*8+r;
        #pragma unroll
        for (int v = 0; v < LeftTiles; ++v) if (v < tiles) {
            float2 pair = pairOf(dW[u][v])/n;
            out[LP_AT(j,left+v*8+c)] = pair.x;
            out[LP_AT(j,left+v*8+c+1)] = pair.y;
        }
        if (right) {
            float2 pair = pairOf(extra[u])/n;
            out[Head+c*H+j] = pair.x;
            out[Head+(c+1)*H+j] = pair.y;
        }
        else if (c == 0) out[Biases+j] = extra[u].thread_elements()[0]/n;
    }
    if (sg == 1 && c == 0) out[Head+8*H+r] = db.thread_elements()[0]/n;
#undef LP_AT
    s.policy = reduceSum(s.policy,tid,128,sums)/p.samples;
    s.critic = reduceSum(s.critic,tid,128,sums)/p.samples;
    s.entropy = reduceSum(s.entropy,tid,128,sums)/p.samples;
    s.kl = reduceSum(s.kl,tid,128,sums)/p.samples;
    s.clipped = reduceSum(s.clipped,tid,128,sums)/p.samples;
    if (tid == 0) {
        device Stats& q = stats[l];
        q.policyEntropy = s.entropy;
        q.policyLoss = s.policy;
        q.valueLoss = s.critic;
        q.kl = s.kl;
        q.clipped = s.clipped;
        if (!isfinite(s.policy+s.critic+s.entropy+s.kl)) ++q.faults;
    }
#if LP_ONE_PASS > 2
    adamHere(h,stats[l],actors+l*Params,master+l*Params,momentum+l*Params,variance+l*Params,packedGrad,sums,tid,sg,lane);
#endif
}

#define LP_PASS_BUFFERS \
    constant Args& p [[buffer(Arguments)]], \
    device const Hyper* hp [[buffer(Hyperparameters)]], \
    device Stats* stats [[buffer(State)]], \
    device Record* records [[buffer(Records)]], \
    device real* actors [[buffer(Actors)]], \
    device float* master [[buffer(Master)]], \
    device float* momentum [[buffer(Momentum)]], \
    device float* variance [[buffer(Variance)]], \
    device const real* activations [[buffer(Activations)]], \
    device const float* heads [[buffer(Heads)]], \
    device float* grad [[buffer(Gradient)]], \
    uint group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]

// One block of threadgroup memory, first for the values of 128 rows and then for the gradients of the whole policy.
enum {
    HiddenFloats = PassRows*H/2, OutputFloats = PassRows*8, DerivativeFloats = PassRows*8/2,
    ReplayFloats = HiddenFloats+OutputFloats+DerivativeFloats,
    ReplayWork = LP_ONE_PASS > 2 && GradientSize > ReplayFloats ? GradientSize : ReplayFloats,
    FirstWork = LP_ONE_PASS > 2 && GradientSize > DerivativeFloats ? GradientSize : DerivativeFloats
};

kernel void replay_update(LP_PASS_BUFFERS) {
    threadgroup float work[ReplayWork];
    threadgroup float sums[8];
    int l = int(group)+p.base;
    onePass<true>(p,hp[l],l,stats,records,actors,master,momentum,variance,activations,heads,grad,
                  (threadgroup real*)work,work+HiddenFloats,(threadgroup real*)(work+HiddenFloats+OutputFloats),
                  work,sums,tid,sg,lane);
}

kernel void first_update(LP_PASS_BUFFERS) {
    threadgroup float work[FirstWork];
    threadgroup float sums[8];
    int l = int(group)+p.base;
#if LP_ONE_PASS > 2
    advantageBody(p,hp[l],l,stats,records,tid,sums);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    advantageMoments(p,l,stats,records,tid,sums);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
#endif
    onePass<false>(p,hp[l],l,stats,records,actors,master,momentum,variance,activations,heads,grad,
                   nullptr,nullptr,(threadgroup real*)work,work,sums,tid,sg,lane);
}
#endif
