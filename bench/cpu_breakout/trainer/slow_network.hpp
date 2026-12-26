// The network one sample at a time in 64-bit arithmetic, for the checks.
#pragma once
#include "cpu_learner.hpp"

namespace learner {
struct Pass { double x[kIn], u0[kHid], h0[kHid], u1[kHid], h1[kHid], y[kOut]; };
inline double silu(double u) { return u / (1 + std::exp(-u)); }
inline double slope(double u) {
    const double q = 1 / (1 + std::exp(-u));
    return q * (1 + u * (1 - q));
}
inline Pass forward(const Net &n, const float *x) {
    Pass r;
    for (int i = 0; i < kIn; ++i) r.x[i] = x[i];
    for (int j = 0; j < kHid; ++j) {
        r.u0[j] = n.be[j];
        for (int i = 0; i < kIn; ++i) r.u0[j] += r.x[i] * n.we[i * kHid + j];
        r.h0[j] = silu(r.u0[j]);
    }
    for (int j = 0; j < kHid; ++j) {
        r.u1[j] = n.bb[j];
        for (int i = 0; i < kHid; ++i) r.u1[j] += r.h0[i] * n.wb[i * kHid + j];
        r.h1[j] = silu(r.u1[j]);
    }
    for (int o = 0; o < kOut; ++o) {
        r.y[o] = n.bh[o];
        for (int j = 0; j < kHid; ++j) r.y[o] += r.h1[j] * n.wh[j * kOut + o];
    }
    return r;
}
} // namespace learner
