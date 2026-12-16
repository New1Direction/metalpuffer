// Host side of the sin/cos accuracy check shared by trig_check.mm (Metal) and ../cuda/trig_check_cuda.cu.
// The arguments are every angle Breakout feeds to sin/cos: the paddle bounce angle -pi/4 + r * pi/2 for the hit
// position r in [-0.6, 1.6] (evaluated as breakout.cu writes it), then the launch angle pi/3.25 last. Results are
// compared with the correctly rounded value, (float)sin((double)x), and with the host libm's sinf/cosf.
//
// Host functions are called through non-inlined wrappers: given sin(x) and cos(x) of the same x, clang on Apple
// platforms emits one __sincosf_stret call, whose results can differ from sinf/cosf by an ulp. The reference calls
// sinf and cosf separately (breakout_ref.c), so that is what the host columns measure.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace trig {

__attribute__((noinline)) inline float host_sinf(float x) { return sinf(x); }
__attribute__((noinline)) inline float host_cosf(float x) { return cosf(x); }
__attribute__((noinline)) inline float cr_sinf(float x) { return (float)std::sin((double)x); }
__attribute__((noinline)) inline float cr_cosf(float x) { return (float)std::cos((double)x); }

inline std::vector<float> arguments(long n) {
    std::vector<float> xs((size_t)n + 1);
    const float base = 3.14159265358979323846f / 4.0f;
    for (long i = 0; i < n; i++) {
        float r = -0.6f + 2.2f * (float)((double)i / (double)(n - 1));
        xs[(size_t)i] = -base + r * 2.0f * base;
    }
    xs[(size_t)n] = 3.14159265358979323846f / 3.25f;
    return xs;
}

inline long ulps(float a, float b) {
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    long oa = ia >= 0 ? ia : (long)INT32_MIN - ia, ob = ib >= 0 ? ib : (long)INT32_MIN - ib;
    return std::labs(oa - ob);
}

struct Errors {
    long off = 0, max = 0;
    void add(long u) {
        if (u == 0) return;
        off++;
        if (u > max) max = u;
    }
};

// sv/cv hold the device's results for every argument; folded_* are its values for the launch angle written as a
// compile-time constant expression, as breakout.cu writes it.
inline void report(const char* kind, const char* device, const std::vector<float>& xs, const float* sv,
                   const float* cv, float folded_sin, float folded_cos) {
    const long n = (long)xs.size() - 1;
    Errors dev_s, dev_c, libm_s, libm_c;
    for (long i = 0; i < n; i++) {
        const float x = xs[(size_t)i];
        const float cs = cr_sinf(x), cc = cr_cosf(x);
        dev_s.add(ulps(sv[i], cs));
        dev_c.add(ulps(cv[i], cc));
        libm_s.add(ulps(host_sinf(x), cs));
        libm_c.add(ulps(host_cosf(x), cc));
    }
    const float d = xs[(size_t)n];
    const float cr_s = cr_sinf(d), cr_c = cr_cosf(d);
    std::printf("{\"device\":\"%s\",\"paddle_angle_samples\":%ld,"
                "\"%s_sin\":{\"not_correctly_rounded\":%ld,\"max_ulp\":%ld},"
                "\"%s_cos\":{\"not_correctly_rounded\":%ld,\"max_ulp\":%ld},"
                "\"host_libm_sinf\":{\"not_correctly_rounded\":%ld,\"max_ulp\":%ld},"
                "\"host_libm_cosf\":{\"not_correctly_rounded\":%ld,\"max_ulp\":%ld},"
                "\"launch_angle\":{\"x\":%.9g,\"sin_cr\":%.9g,\"cos_cr\":%.9g,\"%s_runtime_sin_ulp\":%ld,"
                "\"%s_runtime_cos_ulp\":%ld,\"%s_folded_sin_ulp\":%ld,\"%s_folded_cos_ulp\":%ld,"
                "\"libm_sin_ulp\":%ld,\"libm_cos_ulp\":%ld}}\n",
                device, n, kind, dev_s.off, dev_s.max, kind, dev_c.off, dev_c.max, libm_s.off, libm_s.max, libm_c.off,
                libm_c.max, d, cr_s, cr_c, kind, ulps(sv[n], cr_s), kind, ulps(cv[n], cr_c), kind,
                ulps(folded_sin, cr_s), kind, ulps(folded_cos, cr_c), ulps(host_sinf(d), cr_s), ulps(host_cosf(d), cr_c));
}

inline long samples_from_args(int argc, char** argv) {
    long n = 1L << 24;
    if (argc == 3 && std::strcmp(argv[1], "--samples") == 0) n = std::atol(argv[2]);
    if (n < 2) {
        std::fprintf(stderr, "--samples must be at least 2\n");
        std::exit(2);
    }
    return n;
}

}  // namespace trig
