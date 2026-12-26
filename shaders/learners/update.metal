// One AdamW group per independent optimizer. An optional Muon dispatch
// owns the dense encoder and trunk matrices for learners selecting Muon.
inline float clipFactor(float norm, float limit) {
    return norm > limit ? limit/(norm+1e-6f) : 1.f;
}
inline bool trunkWeight(int j) {
    if (j < H*(D+1)) return j < H*D;
    return j < HeadParam && (j-H*(D+1))%(Q*(H+1)) < Q*H;
}

// A first-layer weight whose input is always zero in this game.
inline bool unusedWeight(int j) {
    return LP_COMPACT && j < H*D && liveSlot(j%D) < 0;
}
// The working copy drops the same columns as the stored inputs.
inline void writeActor(device real* actor, int j, float w) {
#if LP_COMPACT
    if (j < H*D) {
        int slot = liveSlot(j%D);
        if (slot >= 0) actor[j/D*X+slot] = real(w);
        return;
    }
#endif
    actor[j] = real(w);
}

kernel void adamw(constant Args& p [[buffer(Arguments)]],
                  device const Hyper* hp [[buffer(Hyperparameters)]],
                  device Stats* stats [[buffer(State)]],
                  device real* actors [[buffer(Actors)]],
                  device float* master [[buffer(Master)]],
                  device float* momentum [[buffer(Momentum)]],
                  device float* variance [[buffer(Variance)]],
                  device const float* grad [[buffer(Gradient)]],
                  uint group [[threadgroup_position_in_grid]],
                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[8];
    int l = int(group)+p.base;
    Hyper h = hp[l];
    device Stats& s = stats[l];
    float rate = s.rate;
    float b1 = s.beta1Product*h.beta1;
    float b2 = s.beta2Product*h.beta2;
    float sq = 0;
    for (int j = int(tid); j < Params; j += 256) {
        if (unusedWeight(j)) continue;
        float d = grad[l*Params+j];
        sq += d*d;
    }
    float norm = sqrt(reduceSum(sq,tid,256,sums));
    float scale = clipFactor(norm,h.maxNorm);
    int invalid = 0;
    for (int j = int(tid); j < Params; j += 256) {
        if (h.optimizer == Muon && trunkWeight(j)) continue;
        // No gradient and no momentum. Only decay could change it.
        if (unusedWeight(j) && h.weightDecay == 0.f) continue;
        int k = l*Params+j;
        float g = grad[k]*scale;
        float m = h.beta1*momentum[k]+(1.f-h.beta1)*g;
        float v = h.beta2*variance[k]+(1.f-h.beta2)*g*g;
        momentum[k] = m;
        variance[k] = v;
        float w = master[k]*(1.f-rate*h.weightDecay)-rate*(m/(1.f-b1))/(sqrt(v/(1.f-b2))+h.eps);
        master[k] = w;
        writeActor(actors+l*Params,j,w);
        invalid |= !isfinite(w) || !isfinite(float(real(w))) || !isfinite(v);
    }
    float errors = reduceSum(float(invalid),tid,256,sums);
    if (tid == 0) {
        s.gradNorm = norm;
        s.beta1Product = b1;
        s.beta2Product = b2;
        ++s.updates;
        if (errors || !isfinite(norm)) ++s.faults;
    }
}

// Match the five polynomials and dimension scaling in shaders/opt.metal.
// Unlike the single-optimizer kernel, each learner owns two work matrices
// and reuses them between layers without an extra command buffer.
constant float3 nsCoefficients[5] = {
    float3(4.0848f,-6.8946f,2.9270f), float3(3.9505f,-6.3029f,2.6377f),
    float3(3.7418f,-5.5913f,2.3037f), float3(2.8769f,-3.1427f,1.2046f),
    float3(2.8366f,-3.0525f,1.2012f)
};

// dst = alpha * x @ y + beta * residual. All shapes are multiples of eight.
inline void groupedProduct(device float* dst, device const float* x, device const float* y,
                           device const float* residual, float alpha, float beta,
                           int m, int k, int n, bool transpose, uint sg, uint lane) {
    for (int tile = int(sg); tile < (m/8)*(n/8); tile += 8) {
        int row = (tile/(n/8))*8, col = (tile%(n/8))*8;
        auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (int j = 0; j < k; j += 8) {
            simdgroup_float8x8 a, b;
            simdgroup_load(a,x+row*k+j,k);
            if (transpose) simdgroup_load(b,y+col*k+j,k,ulong2(0),true);
            else simdgroup_load(b,y+j*n+col,n);
            simdgroup_multiply_accumulate(acc,a,b,acc);
        }
        int idx = (row+fragRow(lane))*n+col+fragCol(lane);
        float2 pair = alpha*pairOf(acc);
        if (beta != 0) pair += beta*bias2(residual,idx);
        *(device float2*)(dst+idx) = pair;
    }
    threadgroup_barrier(mem_flags::mem_device);
}

kernel void muon(constant Args& p [[buffer(Arguments)]],
                 device const Hyper* hp [[buffer(Hyperparameters)]],
                 device Stats* stats [[buffer(State)]],
                 device real* actors [[buffer(Actors)]],
                 device float* master [[buffer(Master)]],
                 device float* momentum [[buffer(Momentum)]],
                 device const float* grad [[buffer(Gradient)]],
                 device float* work [[buffer(MatrixTemp)]],
                 device float* gram [[buffer(MatrixGram)]],
                 uint group [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[8];
    int l = int(group)+p.base;
    Hyper h = hp[l];
    if (h.optimizer != Muon) return;
    float rate = stats[l].rate;
    float scale = clipFactor(stats[l].gradNorm,h.maxNorm);
    gram += 2*l*H*H;
    int invalid = 0;
    for (int layer = 0; layer < N; ++layer) {
        int rows = outDim(layer), cols = inDim(layer);
        int m = min(rows,cols), n = max(rows,cols);
        int base = l*Params+matrixBase(layer);
        device float* x = work+2*l*Params;
        device float* y = x+Params;
        float sum = 0;
        for (int i = int(tid); i < m*n; i += 256) {
            int k = base+(rows > cols ? (i%n)*cols+i/n : i);
            float g = scale*grad[k];
            float v = h.momentum*momentum[k]+g;
            momentum[k] = v;
            float u = g+h.momentum*v;
            x[i] = u;
            sum += u*u;
        }
        float inv = 1.f/max(1e-7f,sqrt(reduceSum(sum,tid,256,sums)));
        for (int i = int(tid); i < m*n; i += 256) x[i] *= inv;
        threadgroup_barrier(mem_flags::mem_device);
        for (int it = 0; it < 5; ++it) {
            float3 c = nsCoefficients[it];
            groupedProduct(gram,x,x,x,1.f,0.f,m,n,m,true,sg,lane);
            groupedProduct(gram+H*H,gram,gram,gram,c.z,c.y,m,m,m,false,sg,lane);
            groupedProduct(y,gram+H*H,x,x,1.f,c.x,m,m,n,false,sg,lane);
            device float* tmp = x;
            x = y;
            y = tmp;
        }
        float lr = rate*sqrt(max(1.f,float(rows)/float(cols)));
        for (int i = int(tid); i < m*n; i += 256) {
            int k = base+(rows > cols ? (i%n)*cols+i/n : i);
            float w = master[k]*(1.f-rate*h.weightDecay)-lr*x[i];
            master[k] = w;
            actors[k] = real(w);
            invalid |= !isfinite(w) || !isfinite(float(real(w)));
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    float errors = reduceSum(float(invalid),tid,256,sums);
    if (tid == 0 && errors) ++stats[l].faults;
}
