// Precisely one actor encoder projection, not a whole policy evaluation.
// One pair of SIMD groups writes a 16 x 16 FP32 result.
kernel void projection(device const half* inputs [[buffer(0)]],
                       device const half* weights [[buffer(1)]],
                       device float* results [[buffer(2)]],
                       constant uint& width [[buffer(3)]],
                       uint2 at [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int K = 96;
    uint learner = at.y;
    uint col = 16*at.x+8*sg;
    auto a = make_filled_simdgroup_matrix<float,8,8>(0.f);
    auto b = make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k = 0; k < K; k += 8) {
        simdgroup_half8x8 low,high,w;
        simdgroup_load(low,inputs+learner*16*K+k,K);
        simdgroup_load(high,inputs+(learner*16+8)*K+k,K);
        simdgroup_load(w,weights+(learner*width+col)*K+k,K,ulong2(0),true);
        simdgroup_multiply_accumulate(a,low,w,a);
        simdgroup_multiply_accumulate(b,high,w,b);
    }
    simdgroup_store(a,results+learner*16*width+col,width);
    simdgroup_store(b,results+(learner*16+8)*width+col,width);
}
