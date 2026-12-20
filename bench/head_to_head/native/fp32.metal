// Benchmark-only binary32 compatibility with the canonical macOS C library.
// Every positive float in [2^-13,4) has two ULP deltas, generated independently
// of all game states. Below 2^-13 the results round to x and 1. The paddle
// geometry bounds |angle| by pi/4 + (16+448/60)*pi/(2*31) < 2 radians.
static inline float2 pb_sincos(float x, device const EpisodeStatsBuf* stats) {
    float a = abs(x);
    if (a < 0x1p-13f) return float2(x, 1.0f);
    float2 sc = float2(precise::sin(a), precise::cos(a));
    if (a < 4.0f) {
        device const uchar* corrections = (device const uchar*)(stats + 1);
        uint d = corrections[as_type<uint>(a) - as_type<uint>(0x1p-13f)];
        int2 delta = int2(d & 15u, d >> 4u) - int2(8);
        sc = as_type<float2>(as_type<uint2>(sc) + uint2(delta));
    }
    return float2(x < 0.0f ? -sc.x : sc.x, sc.y);
}

// Metal flushes binary32 subnormals. A strictly negative coordinate still
// triggers boundary repair. A tiny positive distance to the wall can give a
// positive time of impact. Recover its rounded mantissa in units of 2^-149.
// Contact order compares the unsigned bits of positive times (monotone).
static inline bool pb_negative(float x) {
    return as_type<uint>(x) > 0x80000000u;
}
static inline float pb_time(float wall, float x, float velocity) {
    uint u = as_type<uint>(x);
    if (wall == 0.0f && u > 0u && u < 0x00800000u && velocity < 0.0f) {
        float scaled = float(u) / (-velocity);
        if (scaled < 0x1p23f) return as_type<float>(uint(rint(scaled)));
        return scaled * 0x1p-126f * 0x1p-23f;
    }
    return (wall - x) / velocity;
}
static inline bool pb_before(float t, float best, float overlap, float saved) {
    uint a = as_type<uint>(t), b = as_type<uint>(best);
    return a > 0u && a <= as_type<uint>(1.0f) && (a < b || (a == b && overlap > saved));
}
