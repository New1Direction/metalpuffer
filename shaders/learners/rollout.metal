// One group steps sixteen environments of one policy for an entire
// horizon. Parallel groups never read each other's weights or experience.
inline mg::Spec forwardSpec(constant Args& p) {
#ifdef LP_FIXED_GAME
    return mg::Spec LP_FIXED_GAME;
#else
    return p.game;
#endif
}

kernel void initialize(constant Args& p [[buffer(Arguments)]],
                       device const Hyper* hp [[buffer(Hyperparameters)]],
                       device mg::World* worlds [[buffer(Worlds)]],
                       device Stream* streams [[buffer(Streams)]],
                       device Score* scores [[buffer(Evaluation)]],
                       uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base;
    int e = int(gid.x);
    bool eval = p.mode == Evaluate;
    if (e >= (eval ? p.evaluate : E)) return;
    int z = l*p.blocks*16+e;
    mg::reset(forwardSpec(p),worlds[z],gameSeed(hp[l].seed,uint(e),0,eval));
    streams[z].episode = streams[z].draws = 0;
    if (eval) {
        scores[z].steps = scores[z].result = scores[z].error = 0;
        scores[z].reward = 0;
    }
}

kernel void fixed_observations(constant Args& p [[buffer(Arguments)]],
                               device const mg::World* worlds [[buffer(Worlds)]],
                               device real* x [[buffer(Activations)]],
                               device Context* contexts [[buffer(Contexts)]],
                               device ItemTrace* items [[buffer(Items)]],
                               device const uchar* atlas [[buffer(Atlas)]],
                               uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base, e = int(gid.x);
    if (e >= E) return;
    int z = l*Rows+e;
    auto input = observationRow(x+actBase(l),e);
    features(forwardSpec(p),worlds[z],input,atlas);
#if LP_ITEMS
    itemBelief(input,items[z],true,false);
#endif
#if LP_HISTORY
    recall(input,contexts[z],true,false);
#endif
}

kernel void step_only(constant Args& p [[buffer(Arguments)]],
                      device const Hyper* hp [[buffer(Hyperparameters)]],
                      device mg::World* worlds [[buffer(Worlds)]],
                      device Stream* streams [[buffer(Streams)]],
                      device Score* scores [[buffer(Evaluation)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base;
    uint e = gid.x;
    if (e >= E) return;
    int z = l*Rows+int(e);
    device mg::World& g = worlds[z];
    device Stream& stream = streams[z];
    uint seed = hp[l].seed;
    for (int t = 0; t < p.ticks && t*E+int(e) < p.valid; ++t) {
        mg::step(forwardSpec(p),g,int(sample01(seed,e,stream.draws++)*A));
        if (g.error) { scores[z].error = g.error; return; }
        if (g.term || g.trunc)
            mg::reset(forwardSpec(p),g,gameSeed(seed,e,++stream.episode,false));
    }
}

#if LP_WARM
// Fill each game's ring up to seven levels past the one in play. Lanes
// share this work evenly here. Inside the rollout, one finished game
// would hold up the other fifteen while its next level is built.
kernel void warm_levels(constant Args& p [[buffer(Arguments)]],
                        device const Hyper* hp [[buffer(Hyperparameters)]],
                        device const Stream* streams [[buffer(Streams)]],
                        device Level* levels [[buffer(Levels)]],
                        uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base;
    uint e = gid.x;
    if (e >= E) return;
    int z = l*Rows+int(e);
    uint current = streams[z].episode;
    for (uint i = current; i < current+LevelRing; ++i)
        prepare(forwardSpec(p),levels[z*LevelRing+int(i%LevelRing)],gameSeed(hp[l].seed,e,i,false));
}

// Start the next training game. Returns its goal cell, or -1 after a
// full rebuild. A game that outruns the ring prepares a level here.
inline int nextGame(mg::Spec s, device mg::World& g, device Level* ring, uint seed, uint env, uint episode) {
    device Level& old = ring[(episode-1)%LevelRing];
    device Level& next = ring[episode%LevelRing];
    ulong key = gameSeed(seed,env,episode,false);
    prepare(s,next,key);
    if (ready(next,key) && ready(old,gameSeed(seed,env,episode-1,false))) {
        swapLevel(s,g,old,next);
        return next.goal;
    }
    mg::reset(s,g,key);
    return -1;
}
#endif

#if LP_CACHE
// Read-only sensor outputs for immutable boards. Each lookup is
// independent of weights and per-lane RNG. Game dynamics always run on
// the actual world. The lookup address is never a policy feature.
#if LP_MEMORY_CAMERA
inline int cameraLayout(mg::Spec s, device const mg::World& g) {
    int cue = mg::kind(g.cells[mg::idx(s,1,3)])-mg::Key;
    int top = mg::kind(g.cells[mg::idx(s,7,2)])-mg::Key;
    return (cue*2+top)*4*(s.w-2)*(s.h-2);
}
#endif
kernel void pose_features(constant Args& p [[buffer(Arguments)]],
                          device mg::World* temp [[buffer(PoseWorlds)]],
                          device real* table [[buffer(Poses)]],
                          device const uchar* atlas [[buffer(Atlas)]],
                          uint idx [[thread_position_in_grid]]) {
    mg::Spec s = forwardSpec(p);
    int pos = int(idx/4);
#if LP_MEMORY_CAMERA
    int layout = pos/((s.w-2)*(s.h-2));
    if (layout >= 4) return;
    pos %= (s.w-2)*(s.h-2);
#endif
    int x = pos%(s.w-2)+1, y = pos/(s.w-2)+1;
    if (y >= s.h-1) return;
    device mg::World& state = temp[idx];
    mg::reset(s,state,0);
#if LP_MEMORY_CAMERA
    // Enumerate exactly the four immutable boards from remember().
    // No interaction changes the tiles in MemoryS9. The ordinary camera
    // still applies visibility and occlusion separately at every pose.
    state.cells[mg::idx(s,1,3)] = mg::tile(mg::Key+layout/2,mg::Green);
    state.cells[mg::idx(s,7,2)] = mg::tile(mg::Key+layout%2,mg::Green);
    state.cells[mg::idx(s,7,6)] = mg::tile(mg::Ball-layout%2,mg::Green);
#endif
    state.x = x;
    state.y = y;
    state.dir = int(idx%4);
    features(s,state,table+idx*D,atlas);
}
#endif

#define LP_FORWARD_BUFFERS \
    constant Args& p [[buffer(Arguments)]], \
    device const Hyper* hp [[buffer(Hyperparameters)]], \
    device const Stats* stats [[buffer(State)]], \
    device mg::World* worlds [[buffer(Worlds)]], \
    device Stream* streams [[buffer(Streams)]], \
    device Context* contexts [[buffer(Contexts)]], \
    device ItemTrace* items [[buffer(Items)]], \
    device float* hidden [[buffer(Hidden)]], \
    device const real* actors [[buffer(Actors)]], \
    device const float* master [[buffer(Master)]], \
    device real* activations [[buffer(Activations)]], \
    device float* memory [[buffer(Recurrent)]], \
    device float* heads [[buffer(Heads)]], \
    device Record* records [[buffer(Records)]], \
    device const float* rewards [[buffer(Rewards)]], \
    device Score* scores [[buffer(Evaluation)]], \
    device uchar* tape [[buffer(EvalActions)]], \
    device const uchar* atlas [[buffer(Atlas)]], \
    device const real* table [[buffer(Poses)]], \
    device Level* levels [[buffer(Levels)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]

#define LP_FORWARD_ARGS p,hp,stats,worlds,streams,contexts,items,hidden,actors,master,activations, \
    memory,heads,records,rewards,scores,tape,atlas,table,levels,group,tid,sg,lane

// Trunk projection from a grouped 16xK operand. The two row tiles
// share a weight fragment, including all three projections for MinGRU.
// The feedforward fast path assigns a contiguous block of output
// columns to each SIMD group, reusing both input fragments across it.
#if !LP_REC && LP_H % (8*LP_ROLL_GROUPS) == 0
#define LP_FAST_MLP 1
#define LP_COLUMNS (LP_H/(8*LP_ROLL_GROUPS))
#else
#define LP_FAST_MLP 0
#endif

#if LP_FAST_MLP
template<bool First>
inline void mlpLayer(device const real* input, device real* output,
                     device const real* w, device const float* b,
                     threadgroup real* prev, threadgroup real* next,
                     bool store, uint sg, uint lane) {
    constexpr int C = LP_COLUMNS;
    constexpr int K = First ? X : H;
    int col = int(sg)*8*C;
    simdgroup_float8x8 acc[2][C];
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        acc[0][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        acc[1][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (int k = 0; k < (First ? LP_LIVE_D : H); k += 8) {
        Fragment x, y;
        if (First) {
            loadObservation(x,input,0,k);
            loadObservation(y,input,8,k);
        } else {
            simdgroup_load(x,prev+k,K);
            simdgroup_load(y,prev+8*K+k,K);
        }
        #pragma unroll
        for (int j = 0; j < C; ++j) {
            Fragment f;
            simdgroup_load(f,w+(col+j*8)*K+k,K,ulong2(0),true);
            simdgroup_multiply_accumulate(acc[0][j],x,f,acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j],y,f,acc[1][j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        int c = col+fragCol(lane)+j*8;
        float2 offset = bias2(b,c);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = (fragRow(lane)+u*8)*H+c;
            real2 pair = storedTanh(pairOf(acc[u][j])+offset,real(0));
            *(threadgroup real2*)(next+idx) = pair;
            if (store) *(device real2*)(output+idx) = pair;
        }
    }
}
#endif

template <bool Replay, bool Eval>
inline void forwardChunk(LP_FORWARD_BUFFERS, threadgroup real* hiddenTiles,
                         threadgroup float* predictions, threadgroup int* live, threadgroup ObjectIndex* sparse) {
    int l = int(group.y)+p.base;
    constexpr bool parallel = Replay && LP_SPLIT;
    int block = int(parallel ? group.x%(Rows/16) : group.x)*16;
    int env = block+int(tid);
    int lanes = p.blocks*16;
    int z = l*lanes+env;
    bool active = tid < 16 && env < (Eval ? p.evaluate : E);
    uint seed = hp[l].seed;
    device const real* w = actors+l*Params;
    device const float* fp = master+l*Params;
    device real* act = activations+(Eval ? ulong(l)*lanes*X : actBase(l));
    device float* recurrent = hidden+l*lanes*HiddenSize;
    int frow = fragRow(lane);
    int fcol = fragCol(lane);
#if LP_JOIN
    float2 scan[2][(H+Rsg*8-1)/(Rsg*8)];
#endif
    int first = Replay ? minibatch(p,hp[l],stats[l])/Rows : 0;
    int end = Eval ? forwardSpec(p).limit : Replay ? first+p.count+LP_REFRESH : p.ticks+(p.mode == Train);
    if (parallel) {
        first += int(group.x/(Rows/16))*ReplaySpan;
        end = min(end,first+ReplaySpan);
    }
    for (int t = first; t < end; ++t) {
        int blockRow = (Eval ? 0 : t*Rows)+block;
        int row = blockRow+int(tid);
        bool bootstrap = (!Replay || LP_REFRESH) && !Eval && t == p.ticks;
        if (Eval) {
            if (tid < 16) live[tid] = active;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int anyActive = 0;
                for (int j = 0; j < 16; ++j) anyActive |= live[j];
                live[16] = anyActive;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!live[16]) break;
        }
#if LP_COMPACT
        if (!Replay && tid < 32) {
            // Lanes 16..31 have no game of their own, so each helps one.
            int e = int(tid&15u), game = l*lanes+block+e;
            if (t == first) {
                if (active) reindex(forwardSpec(p),worlds[z],sparse[tid]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            device real* out = act+(blockRow+e)*X;
            bool playing = Eval ? live[e] != 0 : block+e < E;
            if (playing) liveFeatures(forwardSpec(p),worlds[game],out,sparse[e].pos[0],tid >= 16);
            else for (int j = tid < 16 ? 0 : 20; j < (tid < 16 ? 20 : X); ++j) out[j] = real(0);
        }
#else
        if (!Replay && tid < 16 && (Eval || p.mode != Inference)) {
            auto target = observationRow(act,row);
#if LP_CACHE
            if (active) {
                int key = poseID(forwardSpec(p),worlds[z]);
#if LP_MEMORY_CAMERA
                key += cameraLayout(forwardSpec(p),worlds[z]);
#endif
                for (int i = 0; i < D; i+=4)
                    *(device vec<real,4>*)(act+row*D+i) = *(device const vec<real,4>*)(table+key*D+i);
            }
#else
            if (active && LP_ENC != Compact && LP_OBS == Full) {
                if (forwardSpec(p).task == mg::DynamicObstacles)
                    movingIndex(forwardSpec(p),worlds[z],sparse[tid]);
                else if (t == 0 || (!LP_WARM && worlds[z].t == 0) || sparse[tid].n == -2)
                    reindex(forwardSpec(p),worlds[z],sparse[tid]);
                indexedFeatures(forwardSpec(p),worlds[z],target,atlas,sparse[tid]);
            } else if (active) features(forwardSpec(p),worlds[z],target,atlas);
#endif
            else for (int j = 0; j < X; ++j) target[j] = real(0);
#if LP_ITEMS
            if (active) itemBelief(target,items[z],worlds[z].t == 0,Eval || t*E+env < p.valid);
#endif
#if LP_HISTORY
            if (active) recall(target,contexts[z],worlds[z].t == 0,Eval || t*E+env < p.valid);
#endif
        }
#endif
        if (!parallel) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

#if LP_FAST_MLP
        #pragma unroll
        for (int layer = 0; layer < N; ++layer) {
            threadgroup real* prev = hiddenTiles+((layer+1)&1)*16*H;
            threadgroup real* next = hiddenTiles+(layer&1)*16*H;
            int off = matrixBase(layer);
            int src = p.mode == Inference ? block : blockRow;
            device real* dest = act+(Eval || bootstrap ? 0 : inputBase(layer+1)+blockRow*H);
#define LP_LAYER_ARGS act+src*X,dest,w+off,fp+biasBase(layer),prev,next, \
                !Eval && !bootstrap,sg,lane
            if (layer == 0) mlpLayer<true>(LP_LAYER_ARGS);
            else mlpLayer<false>(LP_LAYER_ARGS);
#undef LP_LAYER_ARGS
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#else
        for (int layer = 0; layer < N; ++layer) {
            threadgroup real* prev = hiddenTiles+((layer+1)&1)*16*H;
            threadgroup real* next = hiddenTiles+(layer&1)*16*H;
            bool gru = LP_REC && layer > 0;
            int K = layer == 0 ? X : H;
            for (int col = int(sg)*8; col < H; col += Rsg*8) {
                simdgroup_float8x8 acc[LP_REC ? 6 : 2];
                for (int a = 0; a < (gru ? 6 : 2); ++a)
                    acc[a] = make_filled_simdgroup_matrix<float,8,8>(0.f);
                for (int k = 0; k < (layer == 0 ? LP_LIVE_D : H); k += 8) {
                    Fragment input0, input1, weight;
                    if (layer == 0) {
                        int start = p.mode == Inference ? block : blockRow;
                        loadObservation(input0,act,start,k);
                        loadObservation(input1,act,start+8,k);
                    } else {
                        simdgroup_load(input0,prev+k,H);
                        simdgroup_load(input1,prev+8*H+k,H);
                    }
                    for (int j = 0; j < (gru ? 3 : 1); ++j) {
                        simdgroup_load(weight,w+matrixBase(layer)+(col+j*H)*K+k,K,ulong2(0),true);
                        simdgroup_multiply_accumulate(acc[j*2],input0,weight,acc[j*2]);
                        simdgroup_multiply_accumulate(acc[j*2+1],input1,weight,acc[j*2+1]);
                    }
                }
                int c = col+fcol;
                for (int i = 0; i < 2; ++i) {
                    int j = i*8+frow;
                    int sample = blockRow+j;
                    int b = biasBase(layer)+c;
                    float2 u = pairOf(acc[i])+bias2(fp,b);
                    float2 y;
#if LP_REC
                    if (gru) {
                        int e = block+j;
                        int g = l*lanes+e;
                        int r = ((l*(N-1)+layer-1)*B+sample)*(LP_JOIN ? 1 : 5)*H+c;
                        int h = ((layer-1)*lanes+e)*H+c;
                        float2 gate = sigmoid2(u);
                        float2 candidate = tanh(pairOf(acc[i+2])+bias2(fp,b+H));
                        float2 highway = sigmoid2(pairOf(acc[i+4])+bias2(fp,b+2*H));
                        float2 old;
                        if (Replay) {
                            bool reset = records[l*Slots+sample].first;
#if LP_JOIN
                            old = reset ? float2(0) : t == first ? bias2(memory,r) : scan[i][col/(Rsg*8)];
#else
                            int prevOff = t == first ? r+3*H : r-Rows*5*H+4*H;
                            old = reset ? float2(0) : bias2(memory,prevOff);
#endif
                        } else {
                            old = (e >= (Eval ? p.evaluate : E) ||
                                   (p.mode == Inference ? t == 0 : worlds[g].t == 0)) ?
                                float2(0) : bias2(recurrent,h);
                        }
                        float2 val = old+gate*(candidate-old);
                        float2 skip = float2(*(threadgroup real2*)(prev+j*H+c));
                        y = skip+highway*(val-skip);
                        if (!Replay && !bootstrap && e < (Eval ? p.evaluate : E) &&
                            (Eval || p.mode == Inference || t*E+e < p.valid))
                            *(device float2*)(recurrent+h) = val;
                        if (!Eval && !bootstrap) {
#if LP_JOIN
                            *(device float2*)(memory+r) = old;
                            if (Replay) scan[i][col/(Rsg*8)] = val;
#else
                            *(device float2*)(memory+r) = gate;
                            *(device float2*)(memory+r+H) = candidate;
                            *(device float2*)(memory+r+2*H) = highway;
                            *(device float2*)(memory+r+3*H) = old;
                            *(device float2*)(memory+r+4*H) = val;
#endif
                        }
                    } else
#endif
                    y = tanh(u);
                    *(threadgroup real2*)(next+j*H+c) = real2(y);
                    if (!Eval && !bootstrap)
                        *(device real2*)(act+inputBase(layer+1)+sample*H+c) = real2(y);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#endif
        // With a single SIMD group, produce both eight-lane head tiles.
        for (int part = int(sg); part < 2; part += Rsg) {
            threadgroup real* x = hiddenTiles+((N-1)&1)*16*H+part*8*H;
            auto head = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (int k = 0; k < H; k += 8) {
                Fragment a, b;
                simdgroup_load(a,x+k,H);
                simdgroup_load(b,w+HeadParam+k,H,ulong2(0),true);
                simdgroup_multiply_accumulate(head,a,b,head);
            }
            int j = part*8+frow;
            float2 pair = pairOf(head)+bias2(fp,biasBase(N)+fcol);
            *(threadgroup float2*)(predictions+j*8+fcol) = pair;
            if (!Eval) *(device float2*)(heads+((l*Slots+blockRow+j)*8+fcol)) = pair;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if LP_REFRESH
        // Each replay includes a fresh bootstrap value. The behavior
        // actions, rewards and behavior log probabilities stay fixed.
        if (Replay && active) records[l*Slots+row].value = predictions[tid*8+7];
#endif
        // The temporal pass visits whole tiles, including an unused
        // suffix. No recurrent carry can cross into a padding record.
        if (LP_REC && !Replay && !Eval && p.mode == Train && tid < 16 &&
            (env >= E || t*E+env >= p.valid))
            records[l*Slots+row].first = 1;
        if (!Replay && active) {
            int index = l*Slots+row;
            float head[8];
            for (int k = 0; k < 8; ++k) head[k] = predictions[tid*8+k];
            if (!Eval) records[index].value = head[7];
            if (Eval || (p.mode == Train && t*E+env < p.valid)) {
                device mg::World& g = worlds[z];
                device Stream& stream = streams[z];
                int initial = g.t == 0;
                Distribution d = categorical(head);
                float u = sample01(seed,uint(env) | (Eval ? 0x10000000u : 0u),stream.draws++);
                int action = (Eval && p.random) ? int(u*A) : choose(d,u);
#if LP_TRACE
                if (Eval) tape[ulong(z)*forwardSpec(p).limit+t] = uchar(action);
#endif
#if LP_ITEMS
                items[z].action = action;
#endif
                bool edited = action == mg::Toggle && mg::kind(g.cells[mg::front(forwardSpec(p),g)]) == mg::Box;
                int prior = g.carried;
                mg::step(forwardSpec(p),g,action);
                if (edited || g.carried != prior) sparse[tid].n = -2;
                float r = g.result == 1 ? rewards[g.t] : float(g.result);
                bool invalid = g.error || !isfinite(d.entropy) || !isfinite(head[7]);
                if (Eval) {
#if LP_TRACE
                    // The current registry gives a reward only on an end.
                    // An intermediate reward cannot be represented by this trace.
                    invalid |= !g.term && !g.trunc && r != 0.f;
#endif
                    if (g.term || g.trunc || invalid) {
                        scores[z].steps = g.t;
                        scores[z].reward = r;
                        scores[z].result = g.result;
                        scores[z].error = invalid;
                        active = false;
                    }
                } else {
                    records[index].first = initial;
                    records[index].action = action;
                    records[index].logp = d.logp[action];
                    records[index].reward = r;
                    records[index].end = g.term | (g.trunc << 1) | (int(invalid) << 2);
                    if (g.term || g.trunc) {
#if LP_WARM
                        int goal = nextGame(forwardSpec(p),g,levels+z*LevelRing,seed,uint(env),++stream.episode);
                        // The goal is the only object on the board.
                        sparse[tid].n = goal < 0 ? -2 : 1;
                        sparse[tid].pos[0] = ushort(goal);
#else
                        mg::reset(forwardSpec(p),g,gameSeed(seed,uint(env),++stream.episode,false));
                        sparse[tid].n = -2;
#endif
#if LP_COMPACT
                        // The helper lane reads this at the next step.
                        if (sparse[tid].n == -2) reindex(forwardSpec(p),g,sparse[tid]);
#endif
                    }
                }
            }
        }
        if (!parallel) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        else if (ReplaySpan > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define LP_FORWARD_KERNEL(name, replay, eval) \
kernel void name(LP_FORWARD_BUFFERS) { \
    threadgroup real tiles[32*H]; \
    threadgroup float preds[16*8]; \
    threadgroup int live[17]; \
    threadgroup ObjectIndex cache[16]; \
    forwardChunk<replay, eval>(LP_FORWARD_ARGS,tiles,preds,live,cache); \
}

LP_FORWARD_KERNEL(rollout, false, false)
#if LP_JOIN && LP_ROLL_GROUPS == 2
// Replay eight trajectories per SIMD group. Preserve the carry at the
// minibatch boundary, update the backward tape and keep every reset.
kernel void rescore(LP_FORWARD_BUFFERS) {
    constexpr int C = H/8;
    int l = int(group.y)+p.base;
    int start = minibatch(p,hp[l],stats[l])+16*int(group.x)+8*int(sg);
    device const real* w = actors+l*Params;
    device const float* fp = master+l*Params;
    device real* x = activations+actBase(l);
    auto zero = make_filled_simdgroup_matrix<float,8,8>(0.f);
    float2 carry[C];
    int row = fragRow(lane);
    int col = fragCol(lane);
    #pragma unroll
    for (int k = 0; k < C; ++k)
        carry[k] = bias2(memory,(l*B+start+row)*H+k*8+col);
    for (int t = 0; t < p.count; ++t) {
        int base = start+t*Rows;
        int j = base+row;
        bool reset = records[l*Slots+j].first;
        Fragment encoded[C];
        simdgroup_float8x8 a[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) a[k] = zero;
        for (int u = 0; u < LP_LIVE_D; u += 8) {
            Fragment obs;
            loadObservation(obs,x,base,u);
            #pragma unroll
            for (int k = 0; k < C; ++k) {
                Fragment weight;
                simdgroup_load(weight,w+k*8*D+u,D,ulong2(0),true);
                simdgroup_multiply_accumulate(a[k],obs,weight,a[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            int offset = k*8+col;
            real2 y = storedTanh(pairOf(a[k])+bias2(fp,biasBase(0)+offset),real(0));
            *(device real2*)(x+inputBase(1)+j*H+offset) = y;
            encoded[k].thread_elements()[0] = y.x;
            encoded[k].thread_elements()[1] = y.y;
        }
        auto pred = zero;
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            int offset = k*8+col;
            float2 pre[3];
            #pragma unroll
            for (int z = 0; z < 3; ++z) {
                auto gateSum = zero;
                #pragma unroll
                for (int q = 0; q < C; ++q) {
                    Fragment mat;
                    simdgroup_load(mat,w+matrixBase(1)+(z*H+k*8)*H+q*8,H,ulong2(0),true);
                    simdgroup_multiply_accumulate(gateSum,encoded[q],mat,gateSum);
                }
                pre[z] = pairOf(gateSum)+bias2(fp,biasBase(1)+z*H+offset);
            }
            float2 old = reset ? float2(0) : carry[k];
            *(device float2*)(memory+(l*B+j)*H+offset) = old;
            float2 gate = sigmoid2(pre[0]);
            float2 candidate = tanh(pre[1]);
            float2 highway = sigmoid2(pre[2]);
            float2 val = old+gate*(candidate-old);
            carry[k] = val;
            float2 skip(encoded[k].thread_elements()[0],encoded[k].thread_elements()[1]);
            real2 y = real2(skip+highway*(val-skip));
            *(device real2*)(x+inputBase(2)+j*H+offset) = y;
            Fragment result, head;
            result.thread_elements()[0] = y.x;
            result.thread_elements()[1] = y.y;
            simdgroup_load(head,w+HeadParam+8*k,H,ulong2(0),true);
            simdgroup_multiply_accumulate(pred,result,head,pred);
        }
        float2 pair = pairOf(pred)+bias2(fp,biasBase(N)+col);
        *(device float2*)(heads+(l*Slots+j)*8+col) = pair;
    }
}
#else
LP_FORWARD_KERNEL(rescore, true, false)
#endif
LP_FORWARD_KERNEL(evaluate, false, true)

#if LP_TAB
// Never reuse this projection across an optimizer step. There is
// one table for each stateless MLP. Its rows use identical fragments,
// biases and activation precision to forwardChunk.
kernel void project_poses(constant Args& p [[buffer(Arguments)]],
                          device const real* x [[buffer(Poses)]],
                          device const real* actors [[buffer(Actors)]],
                          device const float* master [[buffer(Master)]],
                          device real* act [[buffer(PoseAct)]],
                          device float* pred [[buffer(Heads)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    int l = int(group.y)+p.base;
    int base = int(group.x)*16;
    int length = poseCount(forwardSpec(p));
    device const real* w = actors+l*Params;
    device const float* fp = master+l*Params;
    threadgroup real hiddenTiles[32*H];
    for (int layer = 0; layer < N; ++layer) {
        threadgroup real* prev = hiddenTiles+((layer+1)&1)*16*H;
        threadgroup real* next = hiddenTiles+(layer&1)*16*H;
        device real* dest = act+((l*N+layer)*length+base)*H;
        int off = matrixBase(layer);
        if (!layer) mlpLayer<true>(x+base*D,dest,w+off,fp+biasBase(layer),prev,next,true,sg,lane);
        else mlpLayer<false>(x+base*D,dest,w+off,fp+biasBase(layer),prev,next,true,sg,lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A single SIMD group must produce both eight-row tiles, just as in forwardChunk.
    for (int part = int(sg); part < 2; part += Rsg) {
        threadgroup real* h = hiddenTiles+((N-1)&1)*16*H+part*8*H;
        auto head = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (int k = 0; k < H; k += 8) {
            Fragment a, b;
            simdgroup_load(a,h+k,H);
            simdgroup_load(b,w+HeadParam+k,H,ulong2(0),true);
            simdgroup_multiply_accumulate(head,a,b,head);
        }
        int j = base+part*8+fragRow(lane), c = fragCol(lane);
        *(device float2*)(pred+(l*length+j)*8+c) = pairOf(head)+bias2(fp,biasBase(N)+c);
    }
}

kernel void indexed_rollout(constant Args& p [[buffer(Arguments)]],
                            device const Hyper* hp [[buffer(Hyperparameters)]],
                            device mg::World* worlds [[buffer(Worlds)]],
                            device Stream* streams [[buffer(Streams)]],
                            device ushort* ids [[buffer(PoseIDs)]],
                            device const float* pred [[buffer(Heads)]],
                            device Record* records [[buffer(Records)]],
                            device const float* rewards [[buffer(Rewards)]],
                            uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base;
    int e = int(gid.x);
    if (e >= E) return;
    uint seed = hp[l].seed;
    device mg::World& g = worlds[l*Rows+e];
    device Stream& stream = streams[l*Rows+e];
    int length = poseCount(forwardSpec(p));
    int n = p.valid <= e ? 0 : 1+(p.valid-1-e)/E;
    for (int t = 0; t <= n; ++t) {
        int key = poseID(forwardSpec(p),g);
        int row = t*Rows+e;
        int idx = l*Slots+row;
        device const float* source = pred+(l*length+key)*8;
        ids[idx] = ushort(key);
        records[idx].value = source[7];
        if (t == n) break;
        float logits[8];
        for (int i = 0; i < 8; ++i) logits[i] = source[i];
        Distribution d = categorical(logits);
        float u = sample01(seed,uint(e),stream.draws++);
        int action = choose(d,u);
        records[idx].first = g.t == 0;
        mg::step(forwardSpec(p),g,action);
        bool error = g.error || !isfinite(d.entropy) || !isfinite(logits[7]);
        records[idx].action = action;
        records[idx].logp = d.logp[action];
        records[idx].reward = g.result == 1 ? rewards[g.t] : float(g.result);
        records[idx].end = g.term | (g.trunc << 1) | (int(error) << 2);
        if (g.term || g.trunc)
            mg::reset(forwardSpec(p),g,gameSeed(seed,uint(e),++stream.episode,false));
    }
}
#endif
