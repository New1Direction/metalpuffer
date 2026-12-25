#pragma once
// Use the same 4x4 NEON microkernel as the runtime, but keep four
// accumulators per row live instead of fully unrolling the reduction.
static inline void projection(const float* restrict w, const float* restrict b,
                              const float* restrict x, float* restrict q) {
    for (int o = 0; o < 96; o += 4) {
        float32x4_t acc[4][4] = {0};
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 32; k += 4) {
            float32x4_t a[4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) a[i] = vld1q_f32(x + i*32 + k);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                float32x4_t t = vld1q_f32(w + (o+j)*32 + k);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) acc[i][j] = vfmaq_f32(acc[i][j], t, a[i]);
            }
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            float32x4_t t = mp_infer_hsum4_neon(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            vst1q_f32(q + i*96 + o, vaddq_f32(vld1q_f32(b+o), t));
        }
    }
}
