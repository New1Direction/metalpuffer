// The Metal port's exact fmodf and remainderf (examples/puffer_admiral.metal, compiled for the CPU) against the C
// library's, which C requires to be exact. Every float with |x| in [2^-3, 2^5) (all headings the port reduces lie
// in [0, 8)), for y = TWO_PI as the port calls them; 10 million random pairs over the whole float range; and the
// special cases C defines. Results must be bit-identical, except that any NaN matches any NaN.
// Build and run: make -C bench/cross-platform test-admiral-port
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "admiral_metal_cpu_port.h"

namespace {

int failures = 0;
long checked = 0;

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool same(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return bits(a) == bits(b);
}

void check(float x, float y) {
    checked++;
    const float f_port = admcpu_fmodf(x, y), f_libm = std::fmod(x, y);
    const float r_port = admcpu_remainderf(x, y), r_libm = std::remainder(x, y);
    if (!same(f_port, f_libm) && failures++ < 20) {
        std::printf("FAIL fmodf(%a, %a) = %a, libm %a\n", x, y, f_port, f_libm);
    }
    if (!same(r_port, r_libm) && failures++ < 20) {
        std::printf("FAIL remainderf(%a, %a) = %a, libm %a\n", x, y, r_port, r_libm);
    }
}

uint64_t next(uint64_t* s) {  // splitmix64
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

}  // namespace

int main() {
    const float two_pi = 6.283185307f;  // admiral.h TWO_PI

    // Exhaustive: every float of both signs with 2^-3 <= |x| < 2^5, against TWO_PI.
    for (uint32_t u = bits(0.125f); u < bits(32.0f); u++) {
        check(from_bits(u), two_pi);
        check(-from_bits(u), two_pi);
    }
    // Ties of remainder: x = (k + 1/2) * TWO_PI where that is exact, and the heading the port meets at spawn,
    // PI + 0 (raylib's PI is exactly half of TWO_PI as floats round them).
    for (int k = -8; k < 8; k++) {
        check((float)k * two_pi + 0.5f * two_pi, two_pi);
    }
    check(3.14159265358979323846f, two_pi);
    check(-3.14159265358979323846f, two_pi);

    // Random pairs over the whole range of finite floats, both signs.
    uint64_t s = 12345;
    for (int i = 0; i < 10000000; i++) {
        uint64_t r = next(&s);
        float x = from_bits((uint32_t)r & 0xff7fffffu);          // finite: exponent below all ones
        float y = from_bits((uint32_t)(r >> 32) & 0xff7fffffu);
        if (y == 0.0f) continue;
        check(x, y);
    }
    // Random pairs with nearby exponents, where most quotients are small and ties and halves are common.
    for (int i = 0; i < 10000000; i++) {
        uint64_t r = next(&s);
        float y = from_bits(0x3f800000u | ((uint32_t)r & 0x007fffffu)) * std::ldexp(1.0f, (int)((r >> 23) % 64) - 32);
        float x = y * (float)((r >> 29) % 4096) * 0.5f + from_bits(((uint32_t)(r >> 41) & 0x7fu) << 16) * y;
        check((r >> 63) ? -x : x, (r >> 62) & 1 ? -y : y);
    }

    // Special cases (C11 F.10.7.1 and F.10.7.2).
    const float inf = INFINITY, nan = NAN;
    const float specials[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-45f, -1e-45f, 3.4e38f, -3.4e38f, inf, -inf, nan};
    for (float x : specials) {
        for (float y : specials) check(x, y);
    }

    if (failures) {
        std::printf("test_admiral_metal_math: %d of %ld checks failed\n", failures, checked);
        return 1;
    }
    std::printf("test_admiral_metal_math: %ld fmodf/remainderf pairs bit-identical to libm\n", checked);
    return 0;
}
