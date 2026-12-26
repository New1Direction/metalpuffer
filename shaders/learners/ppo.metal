// Compute the two-pass standard deviation locally to avoid catastrophic
// cancellation on nearly constant advantages. Defer the 1/N factor until
// the FP32 gradient reduction, keeping small FP16 derivatives representable.
inline void lossBody(Args p, Hyper h, int l,
                     device Stats* stats, device const Record* records,
                     device const float* heads, device real* derivatives,
                     uint tid, threadgroup float* sums, device const ushort* ids) {
    int start = minibatch(p,h,stats[l]);
    int end = start+p.count*Rows;
    device const Record* r = records+l*Slots;
    device real* gradient = derivatives+gradBase(l)+deltaBase(N);
    float sum = 0;
    for (int j = start+int(tid); j < end; j += 128)
        if (validRow(j,p.valid)) sum += r[j].advantage;
    float mean = reduceSum(sum,tid,128,sums)/float(p.samples);
    float sq = 0;
    for (int j = start+int(tid); j < end; j += 128) if (validRow(j,p.valid)) {
        float u = r[j].advantage-mean;
        sq += u*u;
    }
    float stdev = sqrt(reduceSum(sq,tid,128,sums)/float(p.samples));
    float policy = 0, critic = 0, entropy = 0, kl = 0, clipped = 0;
    for (int j = start+int(tid); j < end; j += 128) {
        device real* out = gradient+j*8;
        if (!validRow(j,p.valid)) {
            for (int a = 0; a < 8; ++a) out[a] = real(0);
            continue;
        }
        Record row = r[j];
        float logits[8];
#if LP_TAB
        int source = l*poseCount(p.game)+ids[l*Slots+j];
#else
        int source = l*Slots+j;
#endif
        for (int a = 0; a < 8; ++a) logits[a] = heads[source*8+a];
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
        policy -= min(raw,bound);
        critic += .5f*max(err*err,bounded*bounded);
        entropy += d.entropy;
        kl += ratio-1.f-diff;
        clipped += float(abs(ratio-1.f) > h.clip);
    }
    policy = reduceSum(policy,tid,128,sums)/p.samples;
    critic = reduceSum(critic,tid,128,sums)/p.samples;
    entropy = reduceSum(entropy,tid,128,sums)/p.samples;
    kl = reduceSum(kl,tid,128,sums)/p.samples;
    clipped = reduceSum(clipped,tid,128,sums)/p.samples;
    if (tid == 0) {
        device Stats& s = stats[l];
        s.mean = mean;
        s.stdev = stdev;
        s.policyEntropy = entropy;
        s.policyLoss = policy;
        s.valueLoss = critic;
        s.kl = kl;
        s.clipped = clipped;
        if (!isfinite(policy+critic+entropy+kl)) ++s.faults;
    }
}

inline void advantageMoments(Args p, int l, device Stats* stats, device const Record* records,
                             uint tid, threadgroup float* sums) {
    device const Record* r = records+l*Slots;
    int end = p.ticks*Rows;
    float sum = 0;
    for (int j = int(tid); j < end; j += 128)
        if (validRow(j,p.valid)) sum += r[j].advantage;
    float mean = reduceSum(sum,tid,128,sums)/float(p.valid);
    float sq = 0;
    for (int j = int(tid); j < end; j += 128) if (validRow(j,p.valid)) {
        float u = r[j].advantage-mean;
        sq += u*u;
    }
    float stdev = sqrt(reduceSum(sq,tid,128,sums)/float(p.valid));
    if (tid == 0) {
        stats[l].mean = mean;
        stats[l].stdev = stdev;
    }
}

// Time-major, contiguous rollout rows within each learner. Timeouts
// are finite-horizon boundaries. No reward or state crosses a reset.
inline void advantageBody(Args p, Hyper h, int l, device Stats* stats, device Record* records,
                          uint tid, threadgroup float* sums) {
    device Record* r = records+l*Slots;
    int episodes = 0, successes = 0, failures = 0, truncations = 0, invalid = 0;
    float score = 0;
    for (int e = int(tid); e < E; e += 128) {
        int n = p.valid <= e ? 0 : 1+(p.valid-1-e)/E;
        float vnext = r[n*Rows+e].value;
        float adv = 0;
        for (int t = n-1; t >= 0; --t) {
            device Record& a = r[t*Rows+e];
            float discount = a.end ? 0.f : h.gamma;
            float delta = a.reward+discount*vnext-a.value;
            adv = delta+discount*h.lambda*adv;
            vnext = a.value;
            a.advantage = adv;
            a.target = adv+a.value;
            episodes += (a.end & 3) != 0;
            truncations += (a.end & 2) != 0;
            successes += a.reward > 0;
            failures += a.reward < 0;
            score += a.reward;
            invalid += (a.end & 4) != 0 || !isfinite(adv);
        }
    }
    float rewardSum = reduceSum(score,tid,128,sums);
    uint ep = uint(reduceSum(float(episodes),tid,128,sums));
    uint won = uint(reduceSum(float(successes),tid,128,sums));
    uint lost = uint(reduceSum(float(failures),tid,128,sums));
    uint cap = uint(reduceSum(float(truncations),tid,128,sums));
    uint faults = uint(reduceSum(float(invalid),tid,128,sums));
    // Recomputing GAE per epoch cannot advance the training clock
    // or count episodes a second time.
    if (tid == 0 && (!LP_REFRESH || p.epoch == 0)) {
        device Stats& s = stats[l];
        s.rate = h.lr*(h.decay ? max(0.f,1.f-float(s.steps)/float(p.limit)) : 1.f);
        s.steps += uint(p.valid);
        ++s.rounds;
        s.rewardSum += rewardSum;
        s.episodes += ep;
        s.successes += won;
        s.failures += lost;
        s.truncations += cap;
        s.faults += faults;
    }
}

kernel void advantages(constant Args& p [[buffer(Arguments)]],
                       device const Hyper* hp [[buffer(Hyperparameters)]],
                       device Stats* stats [[buffer(State)]],
                       device Record* records [[buffer(Records)]],
                       device const float* heads [[buffer(Heads)]],
                       device const ushort* ids [[buffer(PoseIDs)]],
                       device real* derivatives [[buffer(Derivatives)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8];
    int l = int(group)+p.base;
    Hyper h = hp[l];
    advantageBody(p,h,l,stats,records,tid,sums);
#if LP_FUSE
    // All advantages and the first loss belong to the same group
    // when the rollout forms a single minibatch.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    Args one = p;
    one.first = 0;
    one.count = p.ticks;
    one.chunks = 1;
    one.sequence = one.epoch = 0;
    one.samples = p.valid;
#if LP_ONE_PASS > 1
    advantageMoments(one,l,stats,records,tid,sums);    // first_update computes the loss
#else
    lossBody(one,h,l,stats,records,heads,derivatives,tid,sums,ids);
#endif
#endif
}

kernel void ppo_loss(constant Args& p [[buffer(Arguments)]],
                     device const Hyper* hp [[buffer(Hyperparameters)]],
                     device Stats* stats [[buffer(State)]],
                     device const Record* records [[buffer(Records)]],
                     device const float* heads [[buffer(Heads)]],
                       device const ushort* ids [[buffer(PoseIDs)]],
                     device real* derivatives [[buffer(Derivatives)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8];
    int l = int(group)+p.base;
    lossBody(p,hp[l],l,stats,records,heads,derivatives,tid,sums,ids);
}
// A SIMD group owns one output tile. Retain several row and column
// fragments in registers while streaming the reduction dimension. The
// order of summation is identical for all tile aspect ratios.
template<int M, int K>
inline void weightTile(Args p, int start, int l, int group, uint lane,
                       device const real* x, device const real* dy, device float* grad,
                       device const real* table, device const real* act, device const ushort* ids) {
    // The 176-wide item encoder can use six full matrix tiles. The
    // final 16 columns are padded in registers, outside the model.
    constexpr int U = fitTile(M,LP_WM)/8;
    constexpr int V = (LP_PAD && K == D ? LP_WN : fitTile(K,LP_WN))/8;
    constexpr int Count = (K+V*8-1)/(V*8);
    constexpr bool pad = (K%(V*8)) != 0;
    int col = group%Count*V*8;
    int row = group/Count*U*8;
    int i = p.layer;
#if LP_LIVE_D < LP_D
    if (i == 0 && col >= LP_LIVE_D) {
        // A structurally zero observation block has zero dW. Still
        // materialize its gradient and update all the optimizer slots.
        int head = l*Params+(row+fragRow(lane))*K+col+fragCol(lane);
        #pragma unroll
        for (int u = 0; u < U; ++u)
            for (int v = 0; v < V; ++v)
                *(device float2*)(grad+head+8*(u*K+v)) = float2(0.f);
        return;
    }
#endif
#if LP_TAB
    int length = poseCount(p.game);
    device const ushort* key = ids+l*Slots+start;
    device const real* base = (i == 0 ? table : act+(l*N+i-1)*length*H)+col;
#else
    x += actBase(l)+inputBase(i)+start*K+(i ? col : col*Strip);
#endif
    dy += gradBase(l)+deltaBase(i)+start*M+row;
    simdgroup_float8x8 acc[U][V], gb[U];
    auto ones = make_filled_simdgroup_matrix<real,8,8>(real(1));
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        gb[u] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma unroll
        for (int v = 0; v < V; ++v)
            acc[u][v] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (int t = 0; t < p.count*Rows; t += 8) {
        Fragment da[U], a[V];
#if LP_TAB
        // Gather one original sample per row. Retain temporal order and
        // multiplicity even when many decisions visited the same pose.
        int pos = int(key[t+fragRow(lane)])*K+fragCol(lane);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            real2 pair = *(device const real2*)(base+pos+v*8);
            a[v].thread_elements()[0] = pair[0];
            a[v].thread_elements()[1] = pair[1];
        }
#else
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            if (!pad || col+v*8 < K) {
                if (i == 0) loadObservation(a[v],x,t,v*8);
                else simdgroup_load(a[v],x+t*K+v*8,K);
            }
            else a[v] = make_filled_simdgroup_matrix<real,8,8>(real(0));
        }
#endif
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            simdgroup_load(da[u],dy+t*M+u*8,M,ulong2(0),true);
            #pragma unroll
            for (int v = 0; v < V; ++v)
                simdgroup_multiply_accumulate(acc[u][v],da[u],a[v],acc[u][v]);
            if (col == 0) simdgroup_multiply_accumulate(gb[u],da[u],ones,gb[u]);
        }
    }
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        int r = row+fragRow(lane)+u*8;
        int c = col+fragCol(lane);
        int off = l*Params+matrixBase(i)+r*K+c;
        #pragma unroll
        for (int v = 0; v < V; ++v)
            if (!pad || col+v*8 < K)
                *(device float2*)(grad+off+v*8) = pairOf(acc[u][v])/float(p.samples);
        if (c == 0) grad[l*Params+biasBase(i)+r] = gb[u].thread_elements()[0]/float(p.samples);
    }
}

#if LP_COMPACT
// The first-layer gradient over the stored inputs. Columns that are
// always zero keep the gradient written when the buffer was created.
inline void liveTile(Args p, int start, int l, int group, uint lane,
                     device const real* x, device const real* dy, device float* grad) {
    constexpr int U = LiveTileRows/8, V = LiveTileColumns/8;
    constexpr int Count = (LiveInputs+LiveTileColumns-1)/LiveTileColumns;
    int row = group/Count*U*8, col = group%Count*V*8;
    x += actBase(l)+start*X+col;
    dy += gradBase(l)+start*H+row;
    simdgroup_float8x8 acc[U][V], gb[U];
    auto ones = make_filled_simdgroup_matrix<real,8,8>(real(1));
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        gb[u] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma unroll
        for (int v = 0; v < V; ++v) acc[u][v] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (int t = 0; t < p.count*Rows; t += 8) {
        Fragment a[V];
        #pragma unroll
        for (int v = 0; v < V; ++v) if (Count == 1 || col+v*8 < X) simdgroup_load(a[v],x+t*X+v*8,X);
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            Fragment da;
            simdgroup_load(da,dy+t*H+u*8,H,ulong2(0),true);
            #pragma unroll
            for (int v = 0; v < V; ++v) if (Count == 1 || col+v*8 < X) simdgroup_multiply_accumulate(acc[u][v],da,a[v],acc[u][v]);
            if (col == 0) simdgroup_multiply_accumulate(gb[u],da,ones,gb[u]);
        }
    }
    int c = fragCol(lane);
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        int r = row+fragRow(lane)+u*8;
        #pragma unroll
        for (int v = 0; v < V; ++v) if (Count == 1 || col+v*8 < X) {
            float2 pair = pairOf(acc[u][v])/float(p.samples);
            grad[l*Params+r*D+liveColumn(col+v*8+c)] = pair.x;
            grad[l*Params+r*D+liveColumn(col+v*8+c+1)] = pair.y;
        }
        if (col == 0 && c == 0) grad[l*Params+biasBase(0)+r] = gb[u].thread_elements()[0]/float(p.samples);
    }
}
#endif

#if LP_FOLD
// The first 40 channels include direction, coordinates, the local patch
// and front empty/wall. The only other possible inputs are front goal
// (45) and the relative goal vector (48..53). Keep the parameter stride.
// Include one always-zero padding column in each representation.
inline int tailColumn(int i) {
    return i < 6 ? 48+i : 39+i;
}
inline int compactPair(int k) {
    // Two groups split at 24 and use a load aligned on the goal pair.
    return k < 40 ? k : k == 46 ? 44 : k+8;
}

// Single-layer 16-unit MLP with a pose table. Retain the weight
// accumulators across the time scan, producing intermediate derivatives
// from the unmodified per-action tape. No reductions across policies.
inline real2 transposePair(real2 pair, int row, int col) {
    // Inverse of fragRow and fragCol for the source pair.
    int a = ((col&4)<<2) | ((col&3)<<1) | ((row&4)<<1) | ((row&2)>>1);
    int b = a+2;
    real2 even = simd_shuffle(pair,ushort(a));
    real2 odd = simd_shuffle(pair,ushort(b));
    return real2(even[row&1],odd[row&1]);
}

kernel void weight_backward(constant Args& p [[buffer(Arguments)]],
                            device const Hyper* hp [[buffer(Hyperparameters)]],
                            device const Stats* stats [[buffer(State)]],
                            device const real* actors [[buffer(Actors)]],
                            device real* dy [[buffer(Derivatives)]],
                            device float* grad [[buffer(Gradient)]],
                            device const real* table [[buffer(Poses)]],
                            device const real* act [[buffer(PoseAct)]],
                            device const ushort* ids [[buffer(PoseIDs)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    static_assert(H == 16 && N == 1 && D == 96 && LP_LIVE_D == 56, "small MLP");
    constexpr int V = 6 / LP_FOLD;
    int l = int(group.y)+p.base;
    int start = minibatch(p,hp[l],stats[l]);
    int col = LP_FOLD == 1 ? 0 : int(group.x)*V*8;
    int r = fragRow(lane);
    int c = fragCol(lane);
    int total = p.count*Rows;
    int length = poseCount(p.game);
    device const ushort* key = ids+l*Slots+start;
    device const real* hidden = act+l*length*H;
#if LP_DUMP
    device real* dx = dy+gradBase(l)+start*H;
#endif
    device const real* logits = dy+gradBase(l)+deltaBase(1)+start*8;
    device const real* w = actors+l*Params+HeadParam;
    device float* out = grad+l*Params;
    auto zero = make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto ones = make_filled_simdgroup_matrix<real,8,8>(real(1));
    Fragment weights[2];
    simdgroup_float8x8 dW[2][V], dHead[2], dBias[2], dValue = zero;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        simdgroup_load(weights[u],w+u*8,H);
        dHead[u] = dBias[u] = zero;
        #pragma unroll
        for (int v = 0; v < V; ++v) dW[u][v] = zero;
    }
    for (int t = 0; t < total; t += 8) {
        int id = key[t+r];
        Fragment x[V], gt;
        simdgroup_load(gt,logits+t*8,8,ulong2(0),true);
        Fragment g;
        simdgroup_load(g,logits+t*8,8);
        if (col == 0) simdgroup_multiply_accumulate(dValue,gt,ones,dValue);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
#if LP_FOLD == 1
            real2 pair = v == 5 ? real2(table[id*D+tailColumn(c)],table[id*D+tailColumn(c+1)]) :
                                    *(device const real2*)(table+id*D+c+8*v);
#else
            real2 pair = *(device const real2*)(table+id*D+compactPair(col+c+8*v));
#endif
            x[v].thread_elements()[0] = pair.x;
            x[v].thread_elements()[1] = pair.y;
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            real2 h = *(device const real2*)(hidden+id*H+c+u*8);
            if (col == 0) {
                Fragment y;
                y.thread_elements()[0] = h.x;
                y.thread_elements()[1] = h.y;
                simdgroup_multiply_accumulate(dHead[u],gt,y,dHead[u]);
            }
            simdgroup_float8x8 dh;
            simdgroup_multiply_accumulate(dh,g,weights[u],zero);
            float2 a = float2(h);
            real2 d = real2(pairOf(dh)*(1.f-a*a));
            real2 transposed = transposePair(d,r,c);
#if LP_DUMP
            if (col == 0) *(device real2*)(dx+(t+r)*H+c+u*8) = d;
#endif
            Fragment z;
            z.thread_elements()[0] = transposed.x;
            z.thread_elements()[1] = transposed.y;
            if (col == 0) simdgroup_multiply_accumulate(dBias[u],z,ones,dBias[u]);
            #pragma unroll
            for (int v = 0; v < V; ++v)
                simdgroup_multiply_accumulate(dW[u][v],z,x[v],dW[u][v]);
        }
    }
    float n = float(p.samples);
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int j = r+u*8;
#if LP_FOLD == 1
        #pragma unroll
        for (int v = 0; v < 5; ++v)
            *(device float2*)(out+j*D+c+v*8) = pairOf(dW[u][v])/n;
        float2 pair = pairOf(dW[u][5])/n;
        out[j*D+tailColumn(c)] = pair.x;
        out[j*D+tailColumn(c+1)] = pair.y;
#else
        #pragma unroll
        for (int v = 0; v < V; ++v)
            *(device float2*)(out+j*D+compactPair(col+c+v*8)) = pairOf(dW[u][v])/n;
#endif
        if (col == 0) {
            *(device float2*)(out+HeadParam+r*H+c+8*u) = pairOf(dHead[u])/n;
            if (c == 0) out[biasBase(0)+j] = dBias[u].thread_elements()[0]/n;
        }
    }
    if (col == 0 && c == 0) out[biasBase(1)+r] = dValue.thread_elements()[0]/n;
}
#else
#if LP_HEAD_BLOCK
// One SIMD group owns the 32-wide output weight derivative and
// computes dH from the same incoming adjoint and stored activation.
// Materialize dH in the original precision for the encoder gradient.
inline void headBackward(Args p, int l, int start, int block, uint lane,
                         device const real* x, device const real* actors, device real* dy,
                         device float* grad) {
    constexpr int V = LP_HEAD_BLOCK/8;
    int col = block*LP_HEAD_BLOCK;
    device const real* h = x+actBase(l)+inputBase(N)+start*H+col;
    device const real* w = actors+l*Params+HeadParam+col;
    device real* out = dy+gradBase(l)+deltaBase(N-1)+start*H+col;
    device const real* logit = dy+gradBase(l)+deltaBase(N)+start*8;
    device float* target = grad+l*Params;
    int r = fragRow(lane);
    int c = fragCol(lane);
    auto zero = make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto ones = make_filled_simdgroup_matrix<real,8,8>(real(1));
    Fragment weights[V];
    simdgroup_float8x8 gradients[V], db = zero;
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        simdgroup_load(weights[v],w+8*v,H);
        gradients[v] = zero;
    }
    for (int t = 0; t < p.count*Rows; t += 8) {
        Fragment g, gt;
        simdgroup_load(g,logit+t*8,8);
        simdgroup_load(gt,logit+t*8,8,ulong2(0),true);
        if (col == 0) simdgroup_multiply_accumulate(db,gt,ones,db);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            Fragment y;
            simdgroup_load(y,h+t*H+8*v,H);
            simdgroup_multiply_accumulate(gradients[v],gt,y,gradients[v]);
            simdgroup_float8x8 dh;
            simdgroup_multiply_accumulate(dh,g,weights[v],zero);
            float2 a(y.thread_elements()[0],y.thread_elements()[1]);
            real2 d = real2(pairOf(dh)*(1.f-a*a));
            *(device real2*)(out+(t+r)*H+c+8*v) = d;
        }
    }
    #pragma unroll
    for (int v = 0; v < V; ++v)
        *(device float2*)(target+HeadParam+r*H+col+c+8*v) = pairOf(gradients[v])/float(p.samples);
    if (col == 0 && c == 0) target[biasBase(N)+r] = db.thread_elements()[0]/float(p.samples);
}
#endif

kernel void weight_backward(constant Args& p [[buffer(Arguments)]],
                            device const Hyper* hp [[buffer(Hyperparameters)]],
                            device const Stats* stats [[buffer(State)]],
                            device const real* x [[buffer(Activations)]],
                            device real* dy [[buffer(Derivatives)]],
                            device float* grad [[buffer(Gradient)]],
                            device const real* actors [[buffer(Actors)]],
                            device const real* table [[buffer(Poses)]],
                            device const real* act [[buffer(PoseAct)]],
                            device const ushort* ids [[buffer(PoseIDs)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    int l = int(group.y)+p.base;
    int start = minibatch(p,hp[l],stats[l]);
#if LP_HEAD_BLOCK
    if (p.layer == N) {
        headBackward(p,l,start,int(group.x),lane,x,actors,dy,grad);
        return;
    }
#endif
#if LP_COMPACT
    if (p.layer == 0) liveTile(p,start,l,int(group.x),lane,x,dy,grad);
#else
    if (p.layer == 0) weightTile<H,D>(p,start,l,int(group.x),lane,x,dy,grad,table,act,ids);
#endif
    else if (p.layer == N) weightTile<8,H>(p,start,l,int(group.x),lane,x,dy,grad,table,act,ids);
    else weightTile<Q,H>(p,start,l,int(group.x),lane,x,dy,grad,table,act,ids);
}

#endif

// Downstream Jacobian dy W. Apply the tanh derivative here for the
// MLP. MinGRU consumes a separate temporal derivative and highway skip.
kernel void activation_backward(constant Args& p [[buffer(Arguments)]],
                                device const Hyper* hp [[buffer(Hyperparameters)]],
                                device const Stats* stats [[buffer(State)]],
                                device const real* x [[buffer(Activations)]],
                                device real* dy [[buffer(Derivatives)]],
                                device const real* actors [[buffer(Actors)]],
                                device const real* act [[buffer(PoseAct)]],
                                device const ushort* ids [[buffer(PoseIDs)]],
                                device float* residual [[buffer(Residual)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr int V = fitTile(H,LP_DN)/8;
    int l = int(group.y)+p.base;
    int i = p.layer, m = outDim(i);
    int r0 = minibatch(p,hp[l],stats[l])+int(group.x)/(H/(V*8))*16;
    int c0 = int(group.x)%(H/(V*8))*V*8;
    device const real* a = dy+gradBase(l)+deltaBase(i)+r0*m;
    device const real* w = actors+l*Params+matrixBase(i)+c0;
    simdgroup_float8x8 acc[2][V];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int v = 0; v < V; ++v)
            acc[j][v] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (int k = 0; k < m; k += 8) {
        Fragment d0, d1;
        simdgroup_load(d0,a+k,m);
        simdgroup_load(d1,a+k+8*m,m);
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            Fragment mat;
            simdgroup_load(mat,w+k*H+v*8,H);
            simdgroup_multiply_accumulate(acc[0][v],d0,mat,acc[0][v]);
            simdgroup_multiply_accumulate(acc[1][v],d1,mat,acc[1][v]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int v = 0; v < V; ++v) {
            int idx = (r0+fragRow(lane)+j*8)*H+c0+fragCol(lane)+v*8;
            float2 input = pairOf(acc[j][v]);
#if LP_REC
            int r = l*B*H+idx;
            if (i < N) input += *(device float2*)(residual+r);
            if (i > 1) {
                *(device float2*)(residual+r) = input;
                continue;
            }
#endif
#if LP_TAB
            int length = poseCount(p.game);
            int key = int(ids[l*Slots+idx/H]);
            int src = ((l*N+i-1)*length+key)*H+idx%H;
            float2 y = float2(*(device const real2*)(act+src));
#else
            float2 y = float2(*(device const real2*)(x+actBase(l)+inputBase(i)+idx));
#endif
            *(device real2*)(dy+gradBase(l)+deltaBase(i-1)+idx) = real2(input*(1.f-y*y));
        }
    }
}

#if LP_JOIN
// A single MinGRU block. Keep the recurrent chain in one SIMD
// group per eight environments. Carry the temporal adjoint in
// registers, including across the two Jacobian products. As in
// activation_backward, round the matrix operands to 'real' exactly
// once and accumulate products and the highway skip in float.
// Recompute the three gates in the same fragment order as rollout
// from the saved input, old recurrent state and current weight version.
// No optimizer step may intervene between replay and this kernel.
kernel void temporal_backward(constant Args& p [[buffer(Arguments)]],
                              device const Hyper* hp [[buffer(Hyperparameters)]],
                              device const Stats* stats [[buffer(State)]],
                              device const real* x [[buffer(Activations)]],
                              device const float* memory [[buffer(Recurrent)]],
                              device const Record* records [[buffer(Records)]],
                              device real* dy [[buffer(Derivatives)]],
                              device const real* actors [[buffer(Actors)]],
                              device const float* master [[buffer(Master)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr int C = H/8;
    int l = int(group.y)+p.base;
    int start = minibatch(p,hp[l],stats[l])+8*int(group.x);
    float2 carry[C];
    device const real* w = actors+l*Params;
    device real* grads = dy+gradBase(l);
    #pragma unroll
    for (int k = 0; k < C; ++k) carry[k] = float2(0);
    for (int t = p.count-1; t >= 0; --t) {
        int base = start+t*Rows;
        int j = base+fragRow(lane);
        bool first = records[l*Slots+j].first;
        device const float* fp = master+l*Params;
        Fragment inputs[C];
        #pragma unroll
        for (int a = 0; a < C; ++a)
            simdgroup_load(inputs[a],x+actBase(l)+inputBase(1)+base*H+a*8,H);
        Fragment dHead, gates[3*C];
        simdgroup_load(dHead,grads+deltaBase(2)+base*8,8);
        float2 skip[C], feature[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            Fragment mat;
            simdgroup_load(mat,w+HeadParam+k*8,H);
            auto g = make_filled_simdgroup_matrix<float,8,8>(0.f);
            simdgroup_multiply_accumulate(g,dHead,mat,g);
            float2 d = pairOf(g);
            int col = fragCol(lane)+8*k;
            float2 pre[3];
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                auto gateSum = make_filled_simdgroup_matrix<float,8,8>(0.f);
                #pragma unroll
                for (int z = 0; z < C; ++z) {
                    Fragment ft;
                    simdgroup_load(ft,w+matrixBase(1)+(a*H+8*k)*H+z*8,H,ulong2(0),true);
                    simdgroup_multiply_accumulate(gateSum,inputs[z],ft,gateSum);
                }
                pre[a] = pairOf(gateSum)+bias2(fp,biasBase(1)+a*H+col);
            }
            float2 gate = sigmoid2(pre[0]);
            float2 candidate = tanh(pre[1]);
            float2 highway = sigmoid2(pre[2]);
            float2 old = bias2(memory,(l*B+j)*H+col);
            float2 val = old+gate*(candidate-old);
            ulong pos = actBase(l)+inputBase(1)+j*H+col;
            float2 u = float2(*(device const real2*)(x+pos));
            float2 dh = carry[k]+d*highway;
            carry[k] = first ? float2(0) : dh*(1.f-gate);
            skip[k] = d*(1.f-highway);
            feature[k] = u;
            real2 local[3] = {
                real2(dh*(candidate-old)*gate*(1.f-gate)),
                real2(dh*gate*(1.f-candidate*candidate)),
                real2(d*(val-u)*highway*(1.f-highway))
            };
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                gates[k+C*a].thread_elements()[0] = local[a][0];
                gates[k+C*a].thread_elements()[1] = local[a][1];
                *(device real2*)(grads+deltaBase(1)+j*3*H+col+H*a) = local[a];
            }
        }
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            auto g = make_filled_simdgroup_matrix<float,8,8>(0.f);
            #pragma unroll
            for (int a = 0; a < 3*C; ++a) {
                Fragment mat;
                simdgroup_load(mat,w+matrixBase(1)+8*H*a+8*k,H);
                simdgroup_multiply_accumulate(g,gates[a],mat,g);
            }
            float2 v = (pairOf(g)+skip[k])*(1.f-feature[k]*feature[k]);
            *(device real2*)(grads+j*H+fragCol(lane)+8*k) = real2(v);
        }
    }
}
#elif LP_REC
kernel void temporal_backward(constant Args& p [[buffer(Arguments)]],
                              device const Hyper* hp [[buffer(Hyperparameters)]],
                              device const Stats* stats [[buffer(State)]],
                              device const real* x [[buffer(Activations)]],
                              device const float* memory [[buffer(Recurrent)]],
                              device const Record* records [[buffer(Records)]],
                              device real* dy [[buffer(Derivatives)]],
                              device float* residual [[buffer(Residual)]],
                              uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base;
    int i = p.layer;
    int e = int(gid.x)/H, c = int(gid.x)%H;
    if (e >= Rows) return;
    int start = minibatch(p,hp[l],stats[l]);
    float carry = 0.f;
    for (int t = p.count-1; t >= 0; --t) {
        int j = start+t*Rows+e;
        int r = ((l*(N-1)+i-1)*B+j)*5*H+c;
        int off = (l*B+j)*H+c;
        float d = residual[off];
        float gate = memory[r], candidate = memory[r+H], highway = memory[r+2*H];
        float old = memory[r+3*H], val = memory[r+4*H];
        float u = float(x[actBase(l)+inputBase(i)+j*H+c]);
        float dh = carry+d*highway;
        ulong dest = gradBase(l)+deltaBase(i)+j*3*H+c;
        dy[dest] = real(dh*(candidate-old)*gate*(1.f-gate));
        dy[dest+H] = real(dh*gate*(1.f-candidate*candidate));
        dy[dest+2*H] = real(d*(val-u)*highway*(1.f-highway));
        carry = records[l*Slots+j].first ? 0.f : dh*(1.f-gate);
        residual[off] = d*(1.f-highway);
    }
}
#endif
