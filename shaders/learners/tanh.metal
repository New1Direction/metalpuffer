// Compute tanh for a value stored in half precision. Close to a half rounding boundary
// use the precise function. bench/kernels/tanh_all.mm checks every float input on the
// target GPU and treats two NaNs as equal.
#ifndef LP_TANH_MARGIN
#define LP_TANH_MARGIN 8
#endif
inline float2 quickTanh(float2 x) {
    // half(tanh(5)) is already 1. NaN passes both comparisons unchanged, which clamp would not allow.
    float2 z = select(select(x,float2(5.f),x > 5.f),float2(-5.f),x < -5.f);
    float2 s = z*z;
    float2 p = fma(fma(fma(float2(5.183170742384391e-06f),s,2.509030979126692e-03f),s,.125482439994812f),s,.9999999403953552f);
    float2 q = fma(fma(fma(float2(1.690420031081885e-04f),s,2.2115083411335945e-02f),s,.45881515741348267f),s,1.f);
    return fast::divide(z*p,q);
}
// Halfway points between two halves have 0x1000 in the 13 bits that the conversion drops.
inline bool2 nearTie(float2 y, uint margin) {
    return ((as_type<uint2>(y)+(margin-0x1000u)) & 0x1fffu) <= 2u*margin;
}
inline half2 halfTanh(float2 x) {
    float2 y = quickTanh(x);
    // Results below 2^-14 have fewer bits as halves, so they always take the precise call.
    if (any(nearTie(y,LP_TANH_MARGIN) | (abs(y) < 0x1p-14f))) y = tanh(x);
    return half2(y);
}
inline half2 storedTanh(float2 x, half) { return halfTanh(x); }
inline float2 storedTanh(float2 x, float) { return tanh(x); }
