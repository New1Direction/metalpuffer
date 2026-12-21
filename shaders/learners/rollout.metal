// One group steps sixteen environments of one policy for an entire
// horizon. Parallel groups never read each other's weights or experience.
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
    mg::reset(p.game,worlds[z],gameSeed(hp[l].seed,uint(e),0,eval));
    streams[z].episode = streams[z].draws = 0;
    if (eval) {
        scores[z].steps = scores[z].result = scores[z].error = 0;
        scores[z].reward = 0;
    }
}

kernel void fixed_observations(constant Args& p [[buffer(Arguments)]],
                               device const mg::World* worlds [[buffer(Worlds)]],
                               device real* x [[buffer(Activations)]],
                               device const uchar* atlas [[buffer(Atlas)]],
                               uint2 gid [[thread_position_in_grid]]) {
    int l = int(gid.y)+p.base, e = int(gid.x);
    if (e < E) features(p.game,worlds[l*Rows+e],x+l*ActivationSize+e*D,atlas);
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
        mg::step(p.game,g,int(sample01(seed,e,stream.draws++)*A));
        if (g.error) { scores[z].error = g.error; return; }
        if (g.term || g.trunc)
            mg::reset(p.game,g,gameSeed(seed,e,++stream.episode,false));
    }
}

#if LP_CACHE
// Only immutable boards with the same geometry and objects on every
// reset are eligible. This is a read-only feature table, independent of
// weights and per-lane RNG. Game dynamics always run on the actual world.
kernel void pose_features(constant Args& p [[buffer(Arguments)]],
                          device mg::World* temp [[buffer(PoseWorlds)]],
                          device real* table [[buffer(Poses)]],
                          device const uchar* atlas [[buffer(Atlas)]],
                          uint idx [[thread_position_in_grid]]) {
    mg::Spec s = p.game;
    int x = int(idx/4)%(s.w-2)+1, y = int(idx/4)/(s.w-2)+1;
    if (y >= s.h-1) return;
    device mg::World& state = temp[idx];
    mg::reset(s,state,0);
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
    device const uchar* atlas [[buffer(Atlas)]], \
    device const real* table [[buffer(Poses)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]

#define LP_FORWARD_ARGS p,hp,stats,worlds,streams,contexts,items,hidden,actors,master,activations, \
    memory,heads,records,rewards,scores,atlas,table,group,tid,sg,lane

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
    constexpr int K = First ? D : H;
    int col = int(sg)*8*C;
    simdgroup_float8x8 acc[2][C];
    #pragma unroll
    for (int j = 0; j < C; ++j) {
        acc[0][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        acc[1][j] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (int k = 0; k < K; k += 8) {
        Fragment x, y;
        if (First) {
            simdgroup_load(x,input+k,K);
            simdgroup_load(y,input+8*K+k,K);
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
            real2 pair = real2(tanh(pairOf(acc[u][j])+offset));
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
    int block = int(group.x)*16;
    int env = block+int(tid);
    int lanes = p.blocks*16;
    int z = l*lanes+env;
    bool active = tid < 16 && env < (Eval ? p.evaluate : E);
    uint seed = hp[l].seed;
    device const real* w = actors+l*Params;
    device const float* fp = master+l*Params;
    device real* act = activations+l*(Eval ? lanes*D : ActivationSize);
    device float* recurrent = hidden+l*lanes*HiddenSize;
    int frow = fragRow(lane);
    int fcol = fragCol(lane);
#if LP_JOIN
    float2 scan[2][(H+Rsg*8-1)/(Rsg*8)];
#endif
    int first = Replay ? minibatch(p,hp[l],stats[l])/Rows : 0;
    int end = Eval ? p.game.limit : Replay ? first+p.count+LP_REFRESH : p.ticks+(p.mode == Train);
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
        if (!Replay && tid < 16 && (Eval || p.mode != Inference)) {
#if LP_CACHE
            if (active) {
                int key = poseID(p.game,worlds[z]);
                for (int i = 0; i < D; i+=4)
                    *(device vec<real,4>*)(act+row*D+i) = *(device const vec<real,4>*)(table+key*D+i);
            }
#else
            if (active && LP_ENC != Compact && LP_OBS == Full && p.game.task != mg::DynamicObstacles) {
                if (t == 0 || worlds[z].t == 0 || sparse[tid].n == -2)
                    reindex(p.game,worlds[z],sparse[tid]);
                indexedFeatures(p.game,worlds[z],act+row*D,atlas,sparse[tid]);
            } else if (active) features(p.game,worlds[z],act+row*D,atlas);
#endif
            else for (int j = 0; j < D; ++j) act[row*D+j] = real(0);
#if LP_ITEMS
            if (active) itemBelief(act+row*D,items[z],worlds[z].t == 0,Eval || t*E+env < p.valid);
#endif
#if LP_HISTORY
            if (active) recall(act+row*D,contexts[z],worlds[z].t == 0,Eval || t*E+env < p.valid);
#endif
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

#if LP_FAST_MLP
        #pragma unroll
        for (int layer = 0; layer < N; ++layer) {
            threadgroup real* prev = hiddenTiles+((layer+1)&1)*16*H;
            threadgroup real* next = hiddenTiles+(layer&1)*16*H;
            int off = matrixBase(layer);
            int src = p.mode == Inference ? block : blockRow;
            device real* dest = act+(Eval || bootstrap ? 0 : inputBase(layer+1)+blockRow*H);
#define LP_LAYER_ARGS act+src*D,dest,w+off,fp+biasBase(layer),prev,next, \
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
            int K = inDim(layer);
            for (int col = int(sg)*8; col < H; col += Rsg*8) {
                simdgroup_float8x8 acc[LP_REC ? 6 : 2];
                for (int a = 0; a < (gru ? 6 : 2); ++a)
                    acc[a] = make_filled_simdgroup_matrix<float,8,8>(0.f);
                for (int k = 0; k < K; k += 8) {
                    Fragment input0, input1, weight;
                    if (layer == 0) {
                        int start = p.mode == Inference ? block : blockRow;
                        simdgroup_load(input0,act+start*D+k,D);
                        simdgroup_load(input1,act+(start+8)*D+k,D);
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
        if (sg < 2) {
            threadgroup real* x = hiddenTiles+((N-1)&1)*16*H+sg*8*H;
            auto head = make_filled_simdgroup_matrix<float,8,8>(0.f);
            for (int k = 0; k < H; k += 8) {
                Fragment a, b;
                simdgroup_load(a,x+k,H);
                simdgroup_load(b,w+HeadParam+k,H,ulong2(0),true);
                simdgroup_multiply_accumulate(head,a,b,head);
            }
            int j = int(sg)*8+frow;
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
#if LP_ITEMS
                items[z].action = action;
#endif
                bool edited = action == mg::Toggle && mg::kind(g.cells[mg::front(p.game,g)]) == mg::Box;
                int prior = g.carried;
                mg::step(p.game,g,action);
                if (edited || g.carried != prior) sparse[tid].n = -2;
                float r = g.result == 1 ? rewards[g.t] : float(g.result);
                bool invalid = g.error || !isfinite(d.entropy) || !isfinite(head[7]);
                if (Eval) {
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
                    if (g.term || g.trunc)
                        mg::reset(p.game,g,gameSeed(seed,uint(env),++stream.episode,false));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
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
LP_FORWARD_KERNEL(rescore, true, false)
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
    int length = poseCount(p.game);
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
    if (sg < 2) {
        threadgroup real* h = hiddenTiles+((N-1)&1)*16*H+sg*8*H;
        auto head = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (int k = 0; k < H; k += 8) {
            Fragment a, b;
            simdgroup_load(a,h+k,H);
            simdgroup_load(b,w+HeadParam+k,H,ulong2(0),true);
            simdgroup_multiply_accumulate(head,a,b,head);
        }
        int j = base+int(sg)*8+fragRow(lane), c = fragCol(lane);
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
    int length = poseCount(p.game);
    int n = p.valid <= e ? 0 : 1+(p.valid-1-e)/E;
    for (int t = 0; t <= n; ++t) {
        int key = poseID(p.game,g);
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
        mg::step(p.game,g,action);
        bool error = g.error || !isfinite(d.entropy) || !isfinite(logits[7]);
        records[idx].action = action;
        records[idx].logp = d.logp[action];
        records[idx].reward = g.result == 1 ? rewards[g.t] : float(g.result);
        records[idx].end = g.term | (g.trunc << 1) | (int(error) << 2);
        if (g.term || g.trunc)
            mg::reset(p.game,g,gameSeed(seed,uint(e),++stream.episode,false));
    }
}
#endif