#pragma once

// A set bit denotes a BF16 1, an unset bit a BF16 0. Retain the reference
// dot product's four disjoint FMA chains. Adding W*1 gives the same rounded
// sum as adding W. Do not fold a constant brick bias across a rounded add.
const unsigned* slot_bricks(int lane);

typedef struct {
    uint32_t mask[4];
    uint8_t count[4];
    uint8_t index[4][27];
    uint8_t valid[2];
    float first[2], second[2];
    float32x4_t sums[2][8];
} BrickColumns;

typedef struct {
    _Alignas(64) float w[118][32];
    BrickColumns slot[LANES];
} Encoder;

static int prepare(Encoder* a, const float* w) {
    for (int i=0;i<118;i++) {
        for(int h=0;h<32;h++) {
            float v=w[h*118+i];
            if (!isfinite(v)) return 0;
            a->w[i][h]=v;
        }
    }
    return 1;
}

static inline void encode(Encoder* a, int lane, const float* input, const float* bias, float* dst) {
    BrickColumns* cached = a->slot+lane;
    const uint32_t* mask = slot_bricks(lane);
    if (memcmp(cached->mask, mask, sizeof(cached->mask))) {
        memcpy(cached->mask, mask, sizeof(cached->mask));
        memset(cached->valid,0,sizeof(cached->valid));
        memset(cached->count,0,sizeof(cached->count));
        for (int k=10; k<116; ++k) {
            if (input[k]) {
                unsigned r=k&3;
                cached->index[r][cached->count[r]++]=(uint8_t)k;
            }
        }
    }

    float32x4_t partial[4][8];
    for (int r=0; r<4; ++r) {
        if (r < 2 && cached->valid[r] &&
            !memcmp(input+r,cached->first+r,sizeof(float)) &&
            !memcmp(input+r+4,cached->second+r,sizeof(float))) {
            memcpy(partial[r],cached->sums[r],sizeof(partial[r]));
            continue;
        }
        float32x4_t v[8];
        #pragma clang loop unroll(full)
        for (int h=0; h<8; ++h) {
            v[h]=vfmaq_n_f32(vdupq_n_f32(0), vld1q_f32(a->w[r]+4*h), input[r]);
            v[h]=vfmaq_n_f32(v[h], vld1q_f32(a->w[r+4]+4*h), input[r+4]);
        }
        for (int k=0; k<cached->count[r]; ++k) {
            const float* col=a->w[cached->index[r][k]];
            #pragma clang loop unroll(full)
            for(int h=0;h<8;h++) v[h]=vaddq_f32(v[h], vld1q_f32(col+4*h));
        }
        if (r < 2) {
            cached->valid[r]=1;
            cached->first[r]=input[r];
            cached->second[r]=input[r+4];
            memcpy(cached->sums[r],v,sizeof(v));
        }
        for(int h=0;h<8;h++) partial[r][h]=v[h];
    }
    #pragma clang loop unroll(full)
    for(int h=0;h<8;h++) {
        float32x4_t x = vaddq_f32(vaddq_f32(partial[0][h],partial[1][h]),
                                  vaddq_f32(partial[2][h],partial[3][h]));
        x=vaddq_f32(vld1q_f32(bias+4*h), x);
        x=vfmaq_n_f32(x,vld1q_f32(a->w[116]+4*h),input[116]);
        x=vfmaq_n_f32(x,vld1q_f32(a->w[117]+4*h),input[117]);
        vst1q_f32(dst+4*h,mp_infer_silu4_neon(x));
    }
}
