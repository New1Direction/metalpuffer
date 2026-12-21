// SeedSequence (pool size 4) + PCG XSL RR 128/64, compatible with
// numpy.random.default_rng for integer seeds in [0, 2^64). See NOTICE.md.
// Sources are also concatenated in order for Metal's runtime compiler.
#pragma once
#ifdef __METAL_VERSION__
#define MG_GLOBAL device
#define MG_LOCAL thread
#else
#include <cstdint>
#define MG_GLOBAL
#define MG_LOCAL
#endif

namespace mg {
#ifndef __METAL_VERSION__
using ushort = std::uint16_t;
using uint = std::uint32_t;
using ulong = std::uint64_t;
#endif

struct Random {
    ulong lo, hi, incLo, incHi;
    uint spare, pending;
};

inline ulong productHigh(ulong a, ulong b) {
    ulong x = uint(a), y = a >> 32, u = uint(b), v = b >> 32;
    ulong mid = y*u + ((x*u) >> 32);
    return y*v + (mid >> 32) + ((x*v + uint(mid)) >> 32);
}

inline void advance(MG_GLOBAL Random& r) {
    const ulong m = 4865540595714422341ul;
    ulong lo = r.lo * m + r.incLo;
    r.hi = productHigh(r.lo, m) + r.hi * m + r.lo * 2549297995355413924ul +
           r.incHi + ulong(lo < r.incLo);
    r.lo = lo;
}

inline uint scramble(uint x, MG_LOCAL uint& key, uint mult) {
    x ^= key;
    key *= mult;
    x *= key;
    return x ^ (x >> 16);
}

inline void seed(MG_GLOBAL Random& r, ulong value) {
    uint pool[4], words[8], k = 0x43b0d7e5u;
    for (int i = 0; i < 4; ++i)
        pool[i] = scramble(i == 0 ? uint(value) : i == 1 ? uint(value >> 32) : 0, k, 0x931e8875u);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) if (i != j) {
            uint x = pool[j]*0xca01f9ddu - 0x4973f715u*scramble(pool[i], k, 0x931e8875u);
            pool[j] = x ^ (x >> 16);
        }
    }
    k = 0x8b51f9ddu;
    for (int i = 0; i < 8; ++i) words[i] = scramble(pool[i & 3], k, 0x58f38dedu);
    ulong a = words[0] | (ulong(words[1]) << 32);
    ulong b = words[2] | (ulong(words[3]) << 32);
    ulong c = words[4] | (ulong(words[5]) << 32);
    ulong d = words[6] | (ulong(words[7]) << 32);
    r.incLo = (d << 1) | 1;
    r.incHi = (c << 1) | (d >> 63);
    r.lo = r.incLo + b;
    r.hi = r.incHi + a + ulong(r.lo < b);
    r.pending = 0;
    r.spare = 0;
    advance(r);
}

inline uint bits(MG_GLOBAL Random& r) {
    if (r.pending) {
        r.pending = 0;
        return r.spare;
    }
    advance(r);
    ulong v = r.lo ^ r.hi;
    uint n = uint(r.hi >> 58);
    ulong out = (v >> n) | (v << ((0u - n) & 63u));
    r.pending = 1;
    r.spare = uint(out >> 32);
    return uint(out);
}

// Lemire bounded integer. Singleton intervals consume no bits in NumPy.
inline int draw(MG_GLOBAL Random& r, int lo, int end) {
    uint n = uint(end - lo);
    if (n <= 1) return lo;
    ulong p = ulong(bits(r)) * n;
    if (uint(p) < n) {
        uint threshold = (0u - n) % n;
        while (uint(p) < threshold) p = ulong(bits(r)) * n;
    }
    return lo + int(p >> 32);
}

// List shuffle uses masked rejection, unlike integers/choice.
inline int shuffleIndex(MG_GLOBAL Random& r, uint last) {
    uint mask = last;
    mask |= mask >> 1;
    mask |= mask >> 2;
    mask |= mask >> 4;
    uint i;
    do { i = bits(r) & mask; } while (i > last);
    return int(i);
}
} // namespace mg
