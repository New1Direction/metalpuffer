// Offline libm calibration. No environment, policy, seed or replay inputs.
// Compile twice, once with normal contraction to fit the target intervals,
// then with fast contraction to emulate the Metal evaluator. See fit_math.sh.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using Vec = std::array<double, 4>;
constexpr unsigned last = 128u << 23; // 2.0f

#ifndef REFINE
struct Fit {
    Vec c{};
    int n;
    double mat[4][5]{};
    int count = 0;
    explicit Fit(int degree) : n(degree) {}

    // In units of the distance to the nearest midpoint, minimize squared
    // error outside the permissible rounding interval. Initially fit centers.
    void observe(double r, float value, bool odd, double width) {
        double z = r * r, a = odd ? r * z : z;
        double p = c[n-1];
        for (int j=n-2; j>=0; --j) p = std::fma(p, z, c[j]);
        double err = std::fma(a, p, (odd ? r : 1.0) - value);
        unsigned u = std::bit_cast<unsigned>(value);
        double half = (std::bit_cast<float>(u+1) - value) * 0.5;
        if (err < 0 && !(u & 0x7fffffu)) half *= 0.5;
        if (std::fabs(err) / half <= width) return;

        double x[5];
        x[0] = a / half;
        for (int j=1; j<n; ++j) x[j] = x[j-1] * z;
        x[n] = std::copysign(width, err) - err/half;
        for (int j=0; j<n; ++j)
            for (int k=0; k<=n; ++k) mat[j][k] += x[j] * x[k];
        ++count;
    }

    void update() {
        if (count < n) return;
        for (int i=0; i<n; ++i) {
            const double pivot = mat[i][i];
            if (std::fabs(pivot) < 1e-12) return;
            for (int j=0; j<=n; ++j) mat[i][j] /= pivot;
            for (int k=0; k<n; ++k) if (i!=k) {
                double m = mat[k][i];
                for (int j=0; j<=n; ++j) mat[k][j] -= mat[i][j] * m;
            }
        }
        for (int i=0; i<n; ++i) c[i] += mat[i][n];
    }
};

int main() {
    Vec a{}, b{};
    const double half_pi = std::acos(0.);
    for (int it=0; it<20; ++it) {
        Fit s(3), c(4);
        s.c = a;
        c.c = b;
        unsigned stride = it<8 ? 37 : (it<15 ? 5 : 1);
        double width = it==0 ? 0. : it<4 ? .999999 : it<10 ? .9999999 : it<17 ? .99999999 : 1.;
        for (unsigned u=std::bit_cast<unsigned>(0.03125f); u<last; u+=stride) {
            float x = std::bit_cast<float>(u);
            bool swap = x > half_pi/2;
            double r = swap ? std::fabs(half_pi - x) : x;
            float sv = sinf(x), cv = std::fabs(cosf(x));
            s.observe(r, swap ? cv : sv, true, width);
            c.observe(r, swap ? sv : cv, false, width);
        }
        s.update();
        c.update();
        a = s.c;
        b = c.c;
    }
    for (Vec v : {a,b}) for (double x : v) std::printf("%.17g\n",x);
}
#else
struct Pair { float x, y; };
static Pair add(float a, float b) {
    float s = a+b;
    return {s, b - (s-a)};
}
static Pair mul(Pair a, Pair b) {
    float p = a.x*b.x;
    return add(p, fmaf(a.x,b.x,-p) + (a.x*b.y+a.y*b.x));
}
static Pair horner(Pair z, Pair p, Pair c) {
    Pair q = mul(z,p), s = add(c.x,q.x);
    return add(s.x, s.y+(q.y+c.y));
}
static float finish(float hi, float mid, float lo) {
    Pair e = add(mid,lo);
    auto bits = std::bit_cast<unsigned>(e.x);
    if ((bits & 0x7fffffu)==0 && e.y!=0.f) bits += (e.x*e.y>0.f) ? 1u : 0xffffffffu;
    return hi + std::bit_cast<float>(bits);
}
static Pair split(double x) { return {float(x), float(x-float(x))}; }

struct Sample { Pair r, z; float y; };
static bool solve(bool odd, Vec c) {
    std::vector<Sample> pts;
    int n = odd ? 3 : 4;
    double half_pi = std::acos(0.);
    // Refine on the difficult inputs only. The final GPU test is exhaustive.
    for (unsigned u=114u<<23; u<last; ++u) {
        float x = std::bit_cast<float>(u);
        bool swap = x>0x1.921fb6p-1f;
        double t = swap ? half_pi-x : x;
        float y = (swap!=odd) ? sinf(x) : cosf(x);
        double p = c[n-1];
        for (int j=n-2; j>=0; --j) p = std::fma(t*t,p,c[j]);
        double d = (odd?t:1.)-y+(odd?t:1.)*t*t*p;
        float h = 0.5f*std::fabs(nextafterf(y,copysignf(INFINITY,d))-y);
        if (std::fabs(d) < h*0.99998) continue;
        Pair r = swap ? add(0x1.921fb6p+0f-x, -4.371138828673793e-8f) : Pair{x,0};
        if (swap) r = add(r.x,r.y-1.715124499442883e-15f);
        pts.push_back({r,mul(r,r),y});
    }
    auto errors = [&](Vec z, int cutoff) {
        Pair c0=split(z[0]), c1=split(z[1]), c2=split(z[2]), c3=split(z[3]);
        int nbad = 0;
        for (const auto& a : pts) {
            Pair q = horner(a.z, horner(a.z, odd ? c2 : horner(a.z,c3,c2), c1), c0);
            Pair b = mul(odd ? mul(a.r,a.z) : a.z, q);
            Pair h = add(odd ? a.r.x : 1.f, b.x);
            if (finish(h.x,h.y,b.y+(odd ? a.r.y : 0.f))!=a.y && ++nbad>cutoff) break;
        }
        return nbad;
    };
    int count = errors(c,9999);
    std::mt19937 rng(141);
    std::shuffle(pts.begin(),pts.end(),rng);
    Vec best = c;
    for (int it=0; it<160000 && count; ++it) {
        Vec z = (it%2==0) ? best : c;
        double width = 1e-15 * (1<<(it%7));
        for (int j=0; j<n; ++j) z[j] += std::uniform_real_distribution<double>(-1,1)(rng)*width*(1<<j);
        int err = errors(z,count);
        if (err<count || (err==count && it%11==0)) {
            count = err;
            best = z;
        }
    }
    for (int j=n-1; j>=0; --j) {
        Pair f = split(best[j]);
        std::printf("float2(%.10ef, %.10ef)\n",f.x,f.y);
    }
    return count == 0;
}

int main() {
    Vec s{}, c{};
    for (Vec* v : {&s,&c}) for (double& x : *v) if (std::scanf("%lf",&x)!=1) return 2;
    return solve(true,s) && solve(false,c) ? 0 : 1;
}
#endif
