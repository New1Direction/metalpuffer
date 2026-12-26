// Learning twin: the frontier Breakout recipe in portable C++, for questions
// about learning only. It answers "how many decisions", never "how many ms".
//
// Same as the Metal trainer: weight initialization and its RNG, minibatch
// permutations and their RNG, network, reward clipping, recomputed GAE with a
// zero advantage on the last step, PPO losses, global clip, Muon with input
// gains, AdamW on the biases, cosine schedule, environment and launch RNG.
// Different: FP32 throughout, action sampling RNG, summation order. A seed
// therefore gives a different policy. Compare distributions, never seeds.
//
//   twin train key=value...   train, then score 1,024 held-out games
//   twin check                gradient, optimizer and sampler checks
//
// The environment is bench/cross-platform/reference/breakout_ref.c, which
// compiles the pinned upstream source.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
extern "C" {
#include "breakout_ref.h"
void fast_step(const float* actions);
int fast_obs(int i, float* scalars, uint8_t* bricks);
}
#include "eval_protocol.h"

namespace {
constexpr int H = 32, D = 118, SC = 8, G = 3 * H, A = 3, O = 4;
constexpr int W_ENC = 0, B_ENC = W_ENC + D * H, W_BLK = B_ENC + H, B_BLK = W_BLK + H * G,
              W_HEAD = B_BLK + G, B_HEAD = W_HEAD + H * O, P = B_HEAD + O;
// Matrices are stored input-major ([input][output]), so a product is a sum of
// scaled rows and a sparse observation skips the zeros.

struct Pcg {
    uint64_t state = 0, inc = 1;
    uint32_t next() {
        const uint64_t old = state;
        state = old * 6364136223846793005ull + inc;
        const uint32_t x = uint32_t(((old >> 18u) ^ old) >> 27u), rot = uint32_t(old >> 59u);
        return (x >> rot) | (x << ((0u - rot) & 31u));
    }
    void seed(uint64_t s, uint64_t seq) { state = 0; inc = (seq << 1u) | 1u; next(); state += s; next(); }
    float uniform() { return float(next() >> 8u) * (1.0f / 16777216.0f); }
    uint32_t bounded(uint32_t n) {
        const uint32_t t = (0u - n) % n;
        for (;;) { const uint32_t r = next(); if (r >= t) return r % n; }
    }
    double normal() {
        double u = uniform(); const double v = uniform();
        return std::sqrt(-2.0 * std::log(std::max(u, 1e-12))) * std::cos(2.0 * M_PI * v);
    }
};

// Eight scalars and the set brick flags. Slots 8 and 9 are always zero upstream.
struct Obs { float s[SC]; uint8_t n, idx[108]; };

void observe(int i, Obs& o) { o.n = uint8_t(fast_obs(i, o.s, o.idx)); }

void read_obs(const uint16_t* bits, Obs& o) {
    auto f = [](uint16_t b) { const uint32_t w = uint32_t(b) << 16; float x; std::memcpy(&x, &w, 4); return x; };
    for (int i = 0; i < SC; i++) o.s[i] = f(bits[i]);
    o.n = 0;
    for (int i = SC; i < D; i++) if (bits[i]) {
        if (i < 10 || bits[i] != 0x3f80) { std::fprintf(stderr, "unexpected observation %d\n", i); std::exit(1); }
        o.idx[o.n++] = uint8_t(i);
    }
}

inline float expo(float x) {  // branch-free, so loops over it vectorize
    x = x > 88.0f ? 88.0f : (x < -87.0f ? -87.0f : x);
    const float k = std::floor(x * 1.44269504f + 0.5f);
    // Explicit FMAs, which -ffast-math may not reassociate.
    const float r = __builtin_fmaf(k, 2.12194440e-4f, __builtin_fmaf(k, -0.693359375f, x));
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f; p = p * r + 8.3334519073e-3f; p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f; p = p * r + 5.0000001201e-1f; p = p * r * r + r + 1.0f;
    int32_t e = (int32_t(k) + 127) << 23; float s; std::memcpy(&s, &e, 4);
    return p * s;
}
inline double expo(double x) { return std::exp(x); }

struct Hyper {
    double gamma = 0.96761483, lambda = 0.982877254, clip = 0.81228894, vf = 0.5, ent = 0.00489364704,
           maxnorm = 1.10759413, vfclip = 4.97819614;
    double boot = 0;  // 1 bootstraps the last step from the next observation instead of dropping it
};

template <class R> struct Step {
    R u[H], ds[H], x[H], z[H], c[H], g[H], hp[H], h[H], y[H], out[O];
};

template <class R> void forward(const R* w, const Obs& o, const R* hp, Step<R>& s) {
    R p[G];
    for (int i = 0; i < H; i++) s.u[i] = w[B_ENC + i];
    for (int j = 0; j < SC; j++) { const R v = o.s[j]; for (int i = 0; i < H; i++) s.u[i] += v * w[j * H + i]; }
    for (int k = 0; k < o.n; k++) { const R* q = w + o.idx[k] * H; for (int i = 0; i < H; i++) s.u[i] += q[i]; }
    for (int i = 0; i < H; i++) {
        const R q = R(1) / (R(1) + expo(-s.u[i]));
        s.x[i] = s.u[i] * q; s.ds[i] = q * (R(1) + s.u[i] * (R(1) - q));
    }
    for (int i = 0; i < G; i++) p[i] = w[B_BLK + i];
    for (int j = 0; j < H; j++) { const R v = s.x[j]; const R* q = w + W_BLK + j * G; for (int i = 0; i < G; i++) p[i] += v * q[i]; }
    for (int i = 0; i < H; i++) {
        s.hp[i] = hp[i];
        s.z[i] = R(1) / (R(1) + expo(-p[i]));
        s.c[i] = R(1) - R(2) / (R(1) + expo(R(2) * p[H + i]));
        s.g[i] = R(1) / (R(1) + expo(-p[2 * H + i]));
        s.h[i] = (R(1) - s.z[i]) * hp[i] + s.z[i] * s.c[i];
        s.y[i] = s.g[i] * s.h[i] + (R(1) - s.g[i]) * s.x[i];
    }
    for (int k = 0; k < O; k++) s.out[k] = w[B_HEAD + k];
    for (int j = 0; j < H; j++) for (int k = 0; k < O; k++) s.out[k] += s.y[j] * w[W_HEAD + j * O + k];
}

template <class R> void softmax(const R* l, R* p) {
    const R m = std::max(l[0], std::max(l[1], l[2])); R t = 0;
    for (int a = 0; a < A; a++) t += p[a] = std::exp(l[a] - m);
    for (int a = 0; a < A; a++) p[a] /= t;
}

struct Seq {  // one environment's horizon, T + 1 observations and done flags
    const Obs* obs; const uint8_t* first; const int8_t* act; const float *logp, *val, *rew, *h0; int stride;
};

// Loss of one sequence, its gradient added to dw. `scale` is 1 / samples. When
// `frozen` is set the targets are read from it, so finite differences see the
// detached targets that the gradient assumes.
template <class R> double sequence(const R* w, const Seq& q, int T, const Hyper& hp, R scale, R* dw,
                                   std::vector<R>* frozen, bool reuse, double* entropy_sum) {
    static thread_local std::vector<Step<R>> st;
    st.resize(size_t(T) + 1);
    R zero[H] = {}, h0[H];
    for (int i = 0; i < H; i++) h0[i] = q.h0[i];
    const bool boot = hp.boot != 0;
    for (int t = 0; t < T + (boot ? 1 : 0); t++)
        forward(w, q.obs[t * q.stride], q.first[t * q.stride] ? zero : (t ? st[t - 1].h : h0), st[t]);
    std::vector<R> local; std::vector<R>& tg = frozen ? *frozen : local;
    if (!reuse) {
        tg.assign(size_t(2 * T), 0); R gae = 0;
        for (int t = T - 1; t >= 0; t--) {
            const R v = st[t].out[A];
            if (t < T - 1 || boot) {
                const R nt = q.first[(t + 1) * q.stride] ? 0 : 1, r = q.rew[t * q.stride];
                const R d = std::min(R(1), std::max(R(-1), r)) + R(hp.gamma) * st[t + 1].out[A] * nt - v;
                gae = d + R(hp.gamma * hp.lambda) * nt * gae;
            }
            tg[t] = gae; tg[T + t] = gae + v;
        }
    }
    double loss = 0; R carry[H] = {};
    for (int t = T - 1; t >= 0; t--) {
        const int e = t * q.stride; const Step<R>& s = st[t];
        R p[A], lp[A], ent = 0, dy[O], dx[H], dg[G], de[H];
        softmax(s.out, p);
        for (int a = 0; a < A; a++) { lp[a] = std::log(std::max(p[a], R(1e-30))); ent -= p[a] * lp[a]; }
        const int act = q.act[e];
        const R adv = tg[t], ratio = std::exp(lp[act] - R(q.logp[e]));
        const R lo = R(1 - hp.clip), hi = R(1 + hp.clip), pg = -adv * ratio,
                pc = -adv * std::min(hi, std::max(lo, ratio)), dlp = pc > pg ? R(0) : pg;
        const R v = s.out[A], old = q.val[e], diff = v - tg[T + t], mv = v - old, c = R(hp.vfclip);
        const R cd = old + std::min(c, std::max(-c, mv)) - tg[T + t];
        const bool vc = std::abs(mv) > c && cd * cd > diff * diff;
        for (int a = 0; a < A; a++)
            dy[a] = scale * (dlp * (R(a == act) - p[a]) + R(hp.ent) * p[a] * (lp[a] + ent));
        dy[A] = vc ? R(0) : scale * R(hp.vf) * diff;
        loss += double(scale) * (std::max(pg, pc) + 0.5 * hp.vf * (vc ? cd * cd : diff * diff) - hp.ent * ent);
        if (entropy_sum) *entropy_sum += ent;
        if (!dw) continue;
        for (int j = 0; j < H; j++) {
            R a = 0;
            for (int k = 0; k < O; k++) { dw[W_HEAD + j * O + k] += s.y[j] * dy[k]; a += dy[k] * w[W_HEAD + j * O + k]; }
            dx[j] = a;
        }
        for (int k = 0; k < O; k++) dw[B_HEAD + k] += dy[k];
        const R keep = q.first[e] ? 0 : 1;
        for (int i = 0; i < H; i++) {
            const R d = dx[i], dh = carry[i] + d * s.g[i];
            dg[i] = dh * (s.c[i] - s.hp[i]) * s.z[i] * (R(1) - s.z[i]);
            dg[H + i] = dh * s.z[i] * (R(1) - s.c[i] * s.c[i]);
            dg[2 * H + i] = d * (s.h[i] - s.x[i]) * s.g[i] * (R(1) - s.g[i]);
            carry[i] = dh * (R(1) - s.z[i]) * keep;
            dx[i] = d * (R(1) - s.g[i]);
        }
        for (int j = 0; j < H; j++) {
            const R xj = s.x[j]; R* dq = dw + W_BLK + j * G; const R* wq = w + W_BLK + j * G; R a = 0;
#pragma GCC ivdep
            for (int i = 0; i < G; i++) { dq[i] += xj * dg[i]; }
            for (int i = 0; i < G; i++) a += wq[i] * dg[i];
            dx[j] += a;
        }
        for (int i = 0; i < G; i++) dw[B_BLK + i] += dg[i];
        for (int i = 0; i < H; i++) { de[i] = dx[i] * s.ds[i]; dw[B_ENC + i] += de[i]; }
        const Obs& ob = q.obs[e];
        for (int j = 0; j < SC; j++) { const R x = ob.s[j]; R* r = dw + j * H; for (int i = 0; i < H; i++) r[i] += x * de[i]; }
        for (int k = 0; k < ob.n; k++) { R* r = dw + ob.idx[k] * H; for (int i = 0; i < H; i++) r[i] += de[i]; }
    }
    return loss;
}

// x is n x m with n <= m. Five fixed Newton-Schulz steps toward orthogonal rows.
void newton_schulz(std::vector<float>& x, int n, int m) {
    static const float K[5][3] = {{4.0848f, -6.8946f, 2.9270f}, {3.9505f, -6.3029f, 2.6377f},
        {3.7418f, -5.5913f, 2.3037f}, {2.8769f, -3.1427f, 1.2046f}, {2.8366f, -3.0525f, 1.2012f}};
    std::vector<float> g(n * n), p(n * n), y(n * m);
    for (auto& k : K) {
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            float s = 0; const float *a = &x[i * m], *b = &x[j * m];
            for (int q = 0; q < m; q++) s += a[q] * b[q];
            g[i * n + j] = g[j * n + i] = s;
        }
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
            float s = 0; for (int q = 0; q < n; q++) s += g[i * n + q] * g[j * n + q];
            p[i * n + j] = (i == j ? k[0] : 0.0f) + k[1] * g[i * n + j] + k[2] * s;
        }
        std::fill(y.begin(), y.end(), 0.0f);
        for (int i = 0; i < n; i++) for (int l = 0; l < n; l++) {
            const float a = p[i * n + l]; float* d = &y[i * m]; const float* b = &x[l * m];
            for (int q = 0; q < m; q++) d[q] += a * b[q];
        }
        x.swap(y);
    }
}

struct Optim {
    std::vector<float> m = std::vector<float>(P), v = std::vector<float>(P), gains = std::vector<float>(D, 1.0f);
    double momentum = 0.869982362; long t = 0;
    // `in` inputs (columns), `out` outputs (rows) of a matrix stored [in][out].
    void muon(float* w, const float* g, int off, int in, int out, float lr, const float* scale) {
        const bool wide = out <= in; const int n = wide ? out : in, k = wide ? in : out;
        std::vector<float> x(n * k); double sum = 0; const float mu = float(momentum);
        for (int j = 0; j < in; j++) for (int i = 0; i < out; i++) {
            const int e = off + j * out + i;
            m[e] = mu * m[e] + g[e];
            const float u = (g[e] + mu * m[e]) * (scale ? scale[j] : 1.0f);
            x[wide ? i * k + j : j * k + i] = u; sum += double(u) * u;
        }
        const float inv = 1.0f / std::max(float(std::sqrt(sum)), 1e-7f);
        for (float& a : x) a *= inv;
        newton_schulz(x, n, k);
        const float step = lr * std::sqrt(std::max(1.0f, float(out) / float(in)));
        for (int j = 0; j < in; j++) for (int i = 0; i < out; i++)
            w[off + j * out + i] -= step * x[wide ? i * k + j : j * k + i] * (scale ? scale[j] : 1.0f);
    }
    void adam(float* w, const float* g, int off, int n, float lr, double c1, double c2) {
        for (int e = off; e < off + n; e++) {
            m[e] = 0.9f * m[e] + 0.1f * g[e]; v[e] = 0.999f * v[e] + 0.001f * g[e] * g[e];
            w[e] -= lr * (m[e] * float(c1)) / (std::sqrt(v[e] * float(c2)) + 1e-5f);
        }
    }
    double step(float* w, float* g, float mlr, float blr, double maxnorm) {
        double s = 0; for (int e = 0; e < P; e++) s += double(g[e]) * g[e];
        const double norm = std::sqrt(s);
        if (norm > maxnorm) { const float c = float(maxnorm / (norm + 1e-6)); for (int e = 0; e < P; e++) g[e] *= c; }
        muon(w, g, W_ENC, D, H, mlr, gains.data());
        muon(w, g, W_BLK, H, G, mlr, nullptr);
        muon(w, g, W_HEAD, H, O, mlr, nullptr);
        ++t; const double c1 = 1 / (1 - std::pow(0.9, double(t))), c2 = 1 / (1 - std::pow(0.999, double(t)));
        adam(w, g, B_ENC, H, blr, c1, c2); adam(w, g, B_BLK, G, blr, c1, c2); adam(w, g, B_HEAD, O, blr, c1, c2);
        return norm;
    }
};

// src/network.mm fill_orthogonal_ptr, row-major [rows][cols].
std::vector<double> orthogonal(int rows, int cols, double gain, Pcg& rng) {
    std::vector<double> a(rows * cols); for (double& x : a) x = rng.normal();
    const bool wide = rows <= cols; const int n = wide ? rows : cols, m = wide ? cols : rows;
    auto at = [&](int i, int k) -> double& { return wide ? a[i * cols + k] : a[k * cols + i]; };
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            double d = 0; for (int k = 0; k < m; k++) d += at(i, k) * at(j, k);
            for (int k = 0; k < m; k++) at(i, k) -= d * at(j, k);
        }
        double s = 0; for (int k = 0; k < m; k++) s += at(i, k) * at(i, k);
        s = std::sqrt(s); if (s < 1e-12) s = 1;
        for (int k = 0; k < m; k++) at(i, k) /= s;
    }
    for (double& x : a) x *= gain;
    return a;
}

std::vector<float> initial(uint64_t seed) {
    std::vector<float> w(P); Pcg r;
    r.seed(seed * 6364136223846793005ull + 1442695040888963407ull, 1234567ull);
    auto put = [&](int off, int rows, int cols, int span, int first, double gain) {
        const auto a = orthogonal(rows, cols, gain, r);
        for (int i = 0; i < rows; i++) for (int j = 0; j < cols; j++) w[off + j * span + first + i] = float(a[i * cols + j]);
    };
    put(W_ENC, H, D, H, 0, std::sqrt(2.0));
    put(W_BLK, 2 * H, H, G, 0, 1.0); put(W_BLK, H, H, G, 2 * H, 0.5);
    for (int i = 0; i < H; i++) w[B_BLK + 2 * H + i] = -1.0f;
    put(W_HEAD, A, H, O, 0, 0.01); put(W_HEAD, 1, H, O, A, 1.0);
    return w;
}

void write_mpw(const std::string& path, const std::vector<float>& w) {
    uint32_t h[33] = {}; h[0] = 0x3157504D; h[1] = 6; h[2] = D; h[3] = H; h[4] = 1; h[6] = 1; h[7] = A; h[15] = A; h[23] = h[24] = h[32] = 1;
    // Version 6 is the header struct in runtime/puffernet.h. Fields not set are off.
    FILE* f = std::fopen(path.c_str(), "wb"); if (!f) { std::perror(path.c_str()); std::exit(1); }
    std::fwrite(h, 4, 33, f);
    auto mat = [&](int off, int in, int span, int first, int rows) {
        for (int i = 0; i < rows; i++) for (int j = 0; j < in; j++) std::fwrite(&w[off + j * span + first + i], 4, 1, f);
    };
    mat(W_ENC, D, H, 0, H); std::fwrite(&w[B_ENC], 4, H, f);
    mat(W_BLK, H, G, 0, G); std::fwrite(&w[B_BLK], 4, G, f);
    mat(W_HEAD, H, O, 0, A); std::fwrite(&w[B_HEAD], 4, A, f);
    mat(W_HEAD, H, O, A, 1); std::fwrite(&w[B_HEAD + A], 4, 1, f);
    std::fclose(f);
}

void open_env(int n, const std::string& ini) {
    if (bref_create(n, (ini + "/default.ini").c_str(), (ini + "/breakout.ini").c_str())) {
        std::fprintf(stderr, "cannot load the environment from %s\n", ini.c_str()); std::exit(1);
    }
}

struct Score { double mean = 0; int below = 0, capped = 0, bad = 0; long decisions = 0; };

// The protocol of breakout_eval: one game per stream id, its launch coin and
// its draws from (seed, id, step), a 36,000 decision cap at the current score.
Score evaluate(const std::vector<float>& w, uint64_t seed, int games, const std::string& ini, const char* csv) {
    const int L = std::min(64, games); open_env(L, ini); bref_reset_all();
    std::vector<BrefState> fresh(L);
    for (int i = 0; i < L; i++) bref_get_state(i, &fresh[i]);
    std::vector<int> id(L), steps(L); std::vector<BrefLog> prev(L); std::vector<uint8_t> first(L, 1);
    std::vector<float> h(L * H), act(L); std::vector<int> result(games), length(games), cap(games);
    int next = 0, live = 0; Score s; const float zero[H] = {};
    auto load = [&](int i) {
        id[i] = next < games ? next++ : -1; if (id[i] < 0) return; live++;
        BrefState b = fresh[i]; b.rng = eval_env_rng(seed, uint64_t(id[i])); bref_set_state(i, &b);
        steps[i] = 0; first[i] = 1; bref_get_log(i, &prev[i]);
    };
    for (int i = 0; i < L; i++) load(i);
    while (live) {
        for (int i = 0; i < L; i++) {
            act[i] = 0; if (id[i] < 0) continue;
            Obs o; observe(i, o);
            Step<float> st; forward(w.data(), o, first[i] ? zero : &h[i * H], st);
            std::memcpy(&h[i * H], st.h, sizeof st.h);
            if (!eval_logits_finite(st.out)) { s.bad = 1; bref_destroy(); return s; }
            act[i] = float(eval_sample_action(st.out, eval_unit_draw(seed, uint64_t(id[i]), uint64_t(steps[i]))));
        }
        fast_step(act.data()); const float* term = bref_terminals();
        for (int i = 0; i < L; i++) if (id[i] >= 0) {
            first[i] = term[i] > 0.5f; steps[i]++; s.decisions++;
            BrefLog lg; bref_get_log(i, &lg); int score = -1, c = 0;
            if (lg.n > prev[i].n) score = int(std::lround(lg.score - prev[i].score));
            else if (steps[i] >= EVAL_DEFAULT_MAX_STEPS) { BrefState b; bref_get_state(i, &b); score = b.score; c = 1; }
            if (score >= 0) { result[id[i]] = score; length[id[i]] = steps[i]; cap[id[i]] = c; s.capped += c; live--; load(i); }
        }
    }
    bref_destroy();
    for (int x : result) { s.mean += double(x) / games; s.below += x < 700; }
    if (csv) {
        FILE* f = std::fopen(csv, "w"); std::fprintf(f, "env,score,steps,truncated\n");
        for (int i = 0; i < games; i++) std::fprintf(f, "%d,%d,%d,%d\n", i, result[i], length[i], cap[i]);
        std::fclose(f);
    }
    return s;
}

using Args = std::map<std::string, std::string>;
double num(Args& a, const char* k, double d) { auto i = a.find(k); if (i == a.end()) return d; double v = std::atof(i->second.c_str()); a.erase(i); return v; }
std::string str(Args& a, const char* k, const char* d) { auto i = a.find(k); if (i == a.end()) return d; auto v = i->second; a.erase(i); return v; }

int train(Args a) {
    const uint64_t seed = uint64_t(num(a, "seed", 1)); const int E = int(num(a, "envs", 512)), T = int(num(a, "horizon", 32)),
        M = int(num(a, "minibatches", 4)), epochs = int(num(a, "epochs", 1)), iters = int(num(a, "rollouts", 172));
    const int games = int(num(a, "games", 1024)), span = int(num(a, "schedule", iters)), log_every = int(num(a, "log_every", 1));
    const double mlr = num(a, "muon_lr", 0.0627130643), blr = num(a, "lr", 0.1), floor_ = num(a, "min_lr_ratio", 0);
    const int avg_from = int(num(a, "avg_from", iters));  // score the mean of the weights after every update from this rollout on
    const double hold = num(a, "hold", 0);  // fraction of the schedule spent at the full rate before the cosine
    const std::string ini = str(a, "ini", "bench/cross-platform/reference/pufferlib/config"), mpw = str(a, "mpw", ""),
        log = str(a, "log", ""), csv = str(a, "csv", ""), gains = str(a, "gains", "1x16,1x1,1x16,1x4,1x192,1x96,4x1,108x0.25");
    Hyper hp; hp.gamma = num(a, "gamma", hp.gamma); hp.lambda = num(a, "gae_lambda", hp.lambda); hp.clip = num(a, "clip", hp.clip);
    hp.vf = num(a, "vf", hp.vf); hp.ent = num(a, "ent", hp.ent); hp.maxnorm = num(a, "max_grad_norm", hp.maxnorm);
    hp.vfclip = num(a, "vf_clip", hp.vfclip); hp.boot = num(a, "boot", 0);
    Optim opt; opt.momentum = num(a, "momentum", opt.momentum);
    { int at = 0; const char* p = gains.c_str(); int n, used; float g;
      while (std::sscanf(p, "%dx%f%n", &n, &g, &used) == 2) { while (n-- > 0 && at < D) opt.gains[at++] = g; p += used; if (*p == ',') p++; }
      if (at != D || *p) { std::fprintf(stderr, "gains must cover %d inputs\n", D); return 2; } }
    if (!a.empty()) { std::fprintf(stderr, "unknown option %s\n", a.begin()->first.c_str()); return 2; }
    if (E % M || E < 1 || T < 2 || iters < 1) { std::fprintf(stderr, "bad shape\n"); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> w = initial(seed), dw(P); Pcg host; host.seed(seed ^ 0x9E3779B97F4A7C15ull, 777ull);
    std::vector<Pcg> rng(E); for (int i = 0; i < E; i++) rng[i].seed(eval_mix64(seed) ^ uint64_t(i), uint64_t(i) + 1);
    open_env(E, ini); bref_reset_all();
    std::vector<Obs> obs(size_t(T + 1) * E); std::vector<uint8_t> first(size_t(T + 1) * E);
    std::vector<int8_t> act(size_t(T) * E); std::vector<float> logp(act.size()), val(act.size()), rew(act.size()), h(E * H), h0, u(E);
    std::vector<uint32_t> perm(E); std::vector<BrefLog> prev(E); std::vector<float> ring(512); long eps = 0;
    for (int i = 0; i < E; i++) { observe(i, obs[size_t(T) * E + i]); first[size_t(T) * E + i] = 1; }
    std::vector<double> sum(P); long summed = 0;
    FILE* lf = log.empty() ? nullptr : std::fopen(log.c_str(), "w"); bool bad = false;
    for (int it = 0; it < iters && !bad; it++) {
        std::copy(obs.end() - E, obs.end(), obs.begin()); std::copy(first.end() - E, first.end(), first.begin()); h0 = h;
        const float zero[H] = {}; Step<float> s;
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < E; i++) {
                const size_t e = size_t(t) * E + i; forward(w.data(), obs[e], first[e] ? zero : &h[i * H], s);
                std::memcpy(&h[i * H], s.h, sizeof s.h); float p[A]; softmax(s.out, p);
                const float r = rng[i].uniform(); const int k = r < p[0] ? 0 : (r < p[0] + p[1] ? 1 : 2);
                act[e] = int8_t(k); logp[e] = std::log(std::max(p[k], 1e-30f)); val[e] = s.out[A]; u[i] = float(k);
            }
            fast_step(u.data());
            for (int i = 0; i < E; i++) {
                const size_t e = size_t(t) * E + i; rew[e] = bref_rewards()[i]; first[e + E] = bref_terminals()[i] > 0.5f;
                observe(i, obs[e + E]);
                if (first[e + E]) { BrefLog lg; bref_get_log(i, &lg); ring[size_t(eps++ % 512)] = lg.score - prev[i].score; prev[i] = lg; }
            }
        }
        double c = double(it) / span; c = hold > 0 ? std::max(0.0, (c - hold) / (1 - hold)) : c;
        const double sched = floor_ + (1 - floor_) * 0.5 * (1 + std::cos(M_PI * std::min(1.0, c)));
        double norm = 0, ent = 0, loss = 0;
        for (int ep = 0; ep < epochs; ep++) {
            for (int i = 0; i < E; i++) perm[i] = uint32_t(i);
            for (int i = E - 1; i > 0; i--) std::swap(perm[i], perm[host.bounded(uint32_t(i) + 1)]);
            for (int mb = 0; mb < M; mb++) {
                std::fill(dw.begin(), dw.end(), 0.0f); const int n = E / M;
                for (int k = 0; k < n; k++) {
                    const int i = int(perm[mb * n + k]);
                    const Seq q{&obs[i], &first[i], &act[i], &logp[i], &val[i], &rew[i], &h0[i * H], E};
                    loss += sequence<float>(w.data(), q, T, hp, 1.0f / float(n * T), dw.data(), nullptr, false, &ent);
                }
                norm = opt.step(w.data(), dw.data(), float(mlr * sched), float(blr * sched), hp.maxnorm);
                if (!std::isfinite(norm)) bad = true;
                if (it >= avg_from) { summed++; for (int e = 0; e < P; e++) sum[e] += w[e]; }
            }
        }
        if (lf && (it % log_every == 0 || it + 1 == iters)) {
            const long n = std::min(eps, 512l); double r = 0; for (long i = 0; i < n; i++) r += ring[size_t(i)];
            std::fprintf(lf, "{\"iter\": %d, \"steps\": %ld, \"ep_return\": %.4f, \"episodes\": %ld, \"loss\": %.6g, \"grad_norm\": %.6g, \"entropy\": %.5f}\n",
                         it + 1, long(it + 1) * E * T, n ? r / double(n) : 0.0, eps, loss / (epochs * M), norm, ent / (double(E) * T * epochs));
        }
    }
    if (lf) std::fclose(lf);
    bref_destroy();
    if (summed) for (int e = 0; e < P; e++) w[e] = float(sum[e] / double(summed));
    for (float x : w) if (!std::isfinite(x)) bad = true;
    const auto t1 = std::chrono::steady_clock::now(); Score s;
    if (!mpw.empty()) write_mpw(mpw, w);
    if (!bad && games) s = evaluate(w, seed + 7000000, games, ini, csv.empty() ? nullptr : csv.c_str());
    const auto t2 = std::chrono::steady_clock::now(); auto sec = [](auto d) { return std::chrono::duration<double>(d).count(); };
    std::printf("{\"tool\": \"learning_twin\", \"seed\": %llu, \"rollouts\": %d, \"decisions\": %ld, \"nonfinite\": %d, \"score\": %s, "
                "\"games\": %d, \"capped\": %d, \"eval_decisions\": %ld, \"host_train_s\": %.3f, \"host_eval_s\": %.3f}\n",
                (unsigned long long)seed, iters, long(iters) * E * T, bad || s.bad, bad || s.bad ? "null" : std::to_string(s.mean).c_str(),
                games, s.capped, s.decisions, sec(t1 - t0), sec(t2 - t1));
    return 0;
}

// Same actions through the reference grid and the direct loop. The policy tracks
// the ball most of the time, so games run long enough to clear bricks.
int same_env(const std::string& ini) {
    const int n = 256, steps = 6000; open_env(n, ini); bref_reset_all();
    std::vector<BrefState> a(n), b(n); std::vector<float> act(n); Pcg r; r.seed(1, 2); long bad = 0, bricks = 0, ends = 0;
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < n; i++) {
            bref_get_state(i, &a[i]); const float dx = a[i].ball_x + 16 - a[i].paddle_x - a[i].paddle_width / 2;
            act[i] = r.uniform() < 0.1f ? float(r.bounded(3)) : (dx < -8 ? 1.0f : (dx > 8 ? 2.0f : 0.0f));
        }
        std::vector<BrefLog> lg(n); for (int i = 0; i < n; i++) bref_get_log(i, &lg[i]);
        bref_step_all(act.data());
        std::vector<Obs> want(n); std::vector<float> rw(bref_rewards(), bref_rewards() + n), tm(bref_terminals(), bref_terminals() + n);
        for (int i = 0; i < n; i++) { read_obs(bref_obs_bits() + size_t(i) * D, want[i]); bref_get_state(i, &b[i]); }
        for (int i = 0; i < n; i++) { bref_set_state(i, &a[i]); bref_set_log(i, &lg[i]); }
        fast_step(act.data());
        for (int i = 0; i < n; i++) {
            BrefState c; bref_get_state(i, &c); Obs o; observe(i, o);
            bad += std::memcmp(&c, &b[i], sizeof c) || std::memcmp(o.s, want[i].s, sizeof o.s) || o.n != want[i].n ||
                   std::memcmp(o.idx, want[i].idx, o.n) || rw[i] != bref_rewards()[i] || tm[i] != bref_terminals()[i];
            bricks += rw[i] != 0; ends += tm[i] != 0;
        }
    }
    bref_destroy();
    std::printf("environment %ld transitions, %ld with rewards, %ld terminals, %ld differ\n", long(n) * steps, bricks, ends, bad);
    return bad != 0;
}

int check(const std::string& ini) {
    int fail = 0; Pcg r; r.seed(5, 6); const int T = 12; std::vector<Obs> obs(T + 1); std::vector<uint8_t> first(T + 1);
    std::vector<int8_t> act(T); std::vector<float> lp(T), val(T), rew(T), h0(H);
    for (auto& o : obs) { for (float& x : o.s) x = r.uniform(); o.n = 0; for (int i = 10; i < D; i++) if (r.uniform() < 0.3f) o.idx[o.n++] = uint8_t(i); }
    for (int t = 0; t < T; t++) { act[t] = int8_t(r.bounded(3)); lp[t] = -1.0f - 0.2f * r.uniform(); val[t] = r.uniform() - 0.5f; rew[t] = float(r.bounded(8)); }
    first[5] = first[T] = 1; for (float& x : h0) x = r.uniform() - 0.5f;
    std::vector<float> f = initial(3); std::vector<double> w(f.begin(), f.end()), g(P);
    for (double& x : w) x += 0.05 * r.normal();
    const Seq q{obs.data(), first.data(), act.data(), lp.data(), val.data(), rew.data(), h0.data(), 1};
    for (double boot : {0.0, 1.0}) {
        Hyper hp; hp.boot = boot; std::vector<double> tg, dir(P); std::fill(g.begin(), g.end(), 0.0);
        sequence<double>(w.data(), q, T, hp, 1.0 / T, g.data(), &tg, false, nullptr);
        double worst = 0;
        for (int k = 0; k < 24; k++) {
            double an = 0; for (int i = 0; i < P; i++) { dir[i] = r.normal(); an += dir[i] * g[i]; }
            auto at = [&](double e) { auto v = w; for (int i = 0; i < P; i++) v[i] += e * dir[i]; return sequence<double>(v.data(), q, T, hp, 1.0 / T, nullptr, &tg, true, nullptr); };
            const double nu = (at(1e-6) - at(-1e-6)) / 2e-6; worst = std::max(worst, std::abs(nu - an) / std::max(1e-9, std::abs(an)));
        }
        std::printf("gradient boot=%g worst relative error %.2e\n", boot, worst); fail += worst > 1e-4;
        std::vector<float> wf(w.begin(), w.end()), gf(P); sequence<float>(wf.data(), q, T, hp, 1.0f / T, gf.data(), nullptr, false, nullptr);
        double d = 0, n = 0; for (int i = 0; i < P; i++) { d += (gf[i] - g[i]) * (gf[i] - g[i]); n += g[i] * g[i]; }
        std::printf("float vs double gradient %.2e\n", std::sqrt(d / n)); fail += std::sqrt(d / n) > 1e-4;
    }
    for (auto [n, m] : {std::pair{32, 118}, {32, 96}, {4, 32}}) {
        std::vector<float> x(n * m); double s = 0; for (float& v : x) { v = float(r.normal()); s += v * v; } for (float& v : x) v /= float(std::sqrt(s));
        newton_schulz(x, n, m); double lo = 9, hi = 0;
        for (int i = 0; i < n; i++) { double q2 = 0; for (int k = 0; k < m; k++) q2 += x[i * m + k] * x[i * m + k]; lo = std::min(lo, q2); hi = std::max(hi, q2); }
        std::printf("newton-schulz %dx%d squared row norms %.3f to %.3f\n", n, m, lo, hi); fail += lo < 0.6 || hi > 1.4;
    }
    double worst = 0; for (float x = -80; x < 80; x += 0.0137f) worst = std::max(worst, std::abs(double(expo(x)) / std::exp(double(x)) - 1));
    std::printf("exp worst relative error %.2e\n", worst); fail += worst > 5e-7;
    fail += same_env(ini);
    std::printf(fail ? "FAIL\n" : "PASS\n"); return fail != 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "check")) return check(argc > 2 ? argv[2] : "bench/cross-platform/reference/pufferlib/config");
    if (argc < 2 || std::strcmp(argv[1], "train")) { std::fprintf(stderr, "usage: twin check | twin train key=value...\n"); return 2; }
    Args a; for (int i = 2; i < argc; i++) { const char* e = std::strchr(argv[i], '='); if (!e) { std::fprintf(stderr, "expected key=value: %s\n", argv[i]); return 2; } a[std::string(argv[i], size_t(e - argv[i]))] = e + 1; }
    return train(a);
}
