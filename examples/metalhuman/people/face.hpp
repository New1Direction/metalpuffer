// Your face, from the 76 points Apple's tracker finds in a picture. Each frame asks one question: which head pose, and
// which natural expression, best explain those points? "Natural" means the way GNM's own random expressions vary, so
// parts the tracker cannot see (cheeks, the inside of the mouth) follow along. Nothing here touches the camera.
#pragma once
#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <random>
#include <simd/simd.h>
#include <stdexcept>
#include <vector>
#include "gnm.hpp"

namespace face {

using V2 = simd_double2;
using V3 = simd_double3;
constexpr int N = 76, Pupil[2] = {6,13};
constexpr V3 middle = {0,0.20,0};  // about where the neck meets the head: what a lean is measured at

struct Pose { simd_double3x3 r = matrix_identity_double3x3; V3 t = {0,0,-0.6}; };  // head to camera: x right, y up, looking along -z

struct Found {  // what one picture says
    Pose pose;
    std::vector<float> mood;     // GNM's expression shapes, as a change from your relaxed face
    V3 turn = {0,0,0}, lean = {0,0,0};  // since your relaxed face: axis times angle, metres
    double shut[2] = {0,0};      // each eye: 1 closed, 0 as open as when relaxed, below 0 wide open; the left of the picture first
    double gap = 0;              // between the lips, in metres
    V2 gaze = {0,0};             // turn of the eyes in the head: yaw, pitch; not a number while both are closed
    double miss = 0;             // how badly the points fit, in their usual errors; about 1 is normal
};

// Solve A x = b for a symmetric positive A, in place.
inline bool solve(std::vector<double>& a, std::vector<double>& b, size_t n) {
    for (size_t j = 0; j < n; ++j) {
        double* r = &a[j*n];
        for (size_t k = 0; k < j; ++k) {
            const double* q = &a[k*n];
            double s = r[k];
            for (size_t i = 0; i < k; ++i) s -= r[i]*q[i];
            r[k] = s/q[k];
        }
        double d = r[j];
        for (size_t k = 0; k < j; ++k) d -= r[k]*r[k];
        if (!(d > 0)) return false;
        r[j] = std::sqrt(d);
        for (size_t k = 0; k < j; ++k) b[j] -= r[k]*b[k];
        b[j] /= r[j];
    }
    for (size_t j = n; j-- > 0;) {
        for (size_t k = j+1; k < n; ++k) b[j] -= a[k*n+j]*b[k];
        b[j] /= a[j*n+j];
    }
    return true;
}

constexpr int Across = 32, Down = 20;  // the small grey picture of an eye that eyes.npz reads

// Cut out one eye, level and the same size whoever it is; the one on the right is mirrored. grey(x,y) reads the picture, y up.
template <class Grey> std::vector<float> patch(const std::array<V2,N>& x, int eye, Grey grey) {
    V2 a = x[size_t(eye*7)], b = x[size_t(eye*7+1)], u = (b-a)*(1.5/Across), v = V2{-u.y,u.x}*(eye ? -1.0 : 1.0), mid = (a+b)/2;
    std::vector<float> out;
    double sum = 0, square = 0;
    for (int j = 0; j < Down; ++j) for (int i = 0; i < Across; ++i) {
        double g = 0;
        for (int k = 0; k < 4; ++k) {
            V2 p = mid+u*(i-Across*0.5+0.25+0.5*(k%2))+v*(j-Down*0.5+0.25+0.5*(k/2));
            g += grey(p.x,p.y)/4;
        }
        out.push_back(float(g));
        sum += g; square += g*g;
    }
    double n = double(out.size()), m = sum/n, s = std::sqrt(std::max(1e-6,square/n-m*m));
    for (float& g : out) g = float((g-m)/s);
    return out;
}

class Reader {
    struct Spread {  // how a set of random samples moves the 76 points
        size_t count = 0, size = 0, first = 0;
        std::vector<float> samples;  // count x size
        std::vector<double> moved;   // count x 3N
    };
    std::array<V3,N> mean, own;      // the average face; yours, as far as it is known
    std::vector<double> unsure;      // 3N x 3N: what is still unknown about yours
    std::array<double,N> off;        // the tracker's usual error at each point, in metres
    std::vector<double> people, moods;  // 3N x 3N: how the points vary together from face to face, and with expression
    std::vector<Spread> parts;       // left eye, right eye, mouth: free to move on their own
    size_t shapes;
    gnm::Decoder eyes;               // reads the small picture of an eye: how far open against its width, and where it looks
    int learned = 0;
    static constexpr double Closed = 0.13;
    static constexpr size_t Usual = 600;  // pictures
    std::vector<float> usual[5];     // how far each eye was open, where they looked, and how open the points had both, lately
    static double median(std::vector<float> v) {
        auto m = v.begin()+long(v.size()/2);
        std::nth_element(v.begin(),m,v.end());
        return double(*m);
    }
    Pose last, still;                // now; and while relaxed
    simd_quatd facing;
    bool seen = false;

    // The most likely pose and movement of the points. `vary` says how they may move around `from`.
    double fit(const std::array<V2,N>& x, double focal, const std::array<V3,N>& from, const std::vector<double>& vary, Pose& pose, std::array<V3,N>& move, std::vector<double>& why, std::array<std::array<V3,2>,N>& look, int rounds, double doubt = 1, std::vector<double>* factor = nullptr) const {
        std::vector<int> use;
        for (int i = 0; i < N; ++i) if (i != Pupil[0] && i != Pupil[1]) use.push_back(i);
        size_t n = use.size()*2;
        std::vector<double> a, b;
        std::vector<std::array<double,6>> turn(n);
        move.fill(V3{0,0,0});
        double miss = 0;
        for (int round = 0; round < rounds; ++round) {
            std::vector<double> r(n);
            miss = 0;
            for (size_t k = 0; k < use.size(); ++k) {
                size_t i = size_t(use[k]);
                V3 h = simd_mul(pose.r,from[i]+move[i]), p = h+pose.t;
                double z = -p.z, f = focal/z;
                V3 du = V3{f,0,f*p.x/z}, dv = V3{0,f,f*p.y/z};  // how the picture moves when the point does
                look[i] = {simd_mul(simd_transpose(pose.r),du),simd_mul(simd_transpose(pose.r),dv)};
                V2 e = x[i]-V2{f*p.x,f*p.y};
                double s = off[i]*f;
                miss += simd_length_squared(e)/(2*s*s);
                r[k*2] = e.x+simd_dot(look[i][0],move[i]);
                r[k*2+1] = e.y+simd_dot(look[i][1],move[i]);
                V3 ru = simd_cross(h,du), rv = simd_cross(h,dv);
                turn[k*2] = {ru.x,ru.y,ru.z,du.x,du.y,du.z};
                turn[k*2+1] = {rv.x,rv.y,rv.z,dv.x,dv.y,dv.z};
            }
            miss = std::sqrt(miss/double(use.size()));
            a.assign(n*n,0);
            for (size_t k = 0; k < use.size(); ++k) for (size_t l = 0; l <= k; ++l) {
                size_t i = size_t(use[k]), j = size_t(use[l]);
                for (size_t p = 0; p < 2; ++p) for (size_t q = 0; q < 2; ++q) {
                    double v = 0;
                    for (size_t c = 0; c < 3; ++c) for (size_t d = 0; d < 3; ++d) v += look[i][p][long(c)]*vary[(i*3+c)*3*N+j*3+d]*look[j][q][long(d)];
                    for (size_t c = 0; c < 6; ++c) v += turn[k*2+p][c]*turn[l*2+q][c]*(c < 3 ? 0.25 : 0.04);
                    if (k == l && p == q) { double s = off[i]*focal/-(simd_mul(pose.r,from[i])+pose.t).z; v += s*s*doubt; }
                    a[(k*2+p)*n+l*2+q] = v;
                }
            }
            b = r;
            if (!solve(a,b,n)) return 1e9;
            if (factor && round == rounds-1) *factor = a;
            std::array<double,6> d = {};
            for (size_t k = 0; k < n; ++k) for (size_t c = 0; c < 6; ++c) d[c] += turn[k][c]*b[k]*(c < 3 ? 0.25 : 0.04);
            why.assign(3*N,0);  // the pull on each point
            for (size_t k = 0; k < use.size(); ++k) {
                V3 w = look[size_t(use[k])][0]*b[k*2]+look[size_t(use[k])][1]*b[k*2+1];
                for (size_t c = 0; c < 3; ++c) why[size_t(use[k])*3+c] = w[long(c)];
            }
            for (size_t i = 0; i < N; ++i) for (size_t c = 0; c < 3; ++c) {
                double v = 0;
                for (size_t j = 0; j < 3*N; ++j) v += vary[(i*3+c)*3*N+j]*why[j];
                move[i][long(c)] = v;
            }
            V3 w = {d[0],d[1],d[2]};
            double angle = simd_length(w);
            if (angle > 1e-12) pose.r = simd_mul(simd_matrix3x3(simd_quaternion(std::min(angle,0.6),w/angle)),pose.r);
            pose.t += V3{d[3],d[4],d[5]};
            pose.t.z = std::clamp(pose.t.z,-3.0,-0.15);
        }
        return miss;
    }

    // Take what one picture says about your face, and how sure that makes it. l: the factor `fit` solved with.
    void learn(const std::vector<double>& why, const std::array<std::array<V3,2>,N>& look, const std::vector<double>& l) {
        size_t n = 2*(N-2), m = 3*N, k = 0;
        std::vector<double> w(n*m);
        for (size_t i = 0; i < N; ++i) {
            if (int(i) == Pupil[0] || int(i) == Pupil[1]) continue;
            for (size_t p = 0; p < 2; ++p, ++k) for (size_t c = 0; c < 3; ++c) {
                double f = look[i][p][long(c)];
                const double* u = &unsure[(i*3+c)*m];
                for (size_t j = 0; j < m; ++j) w[k*m+j] += f*u[j];
            }
        }
        for (size_t i = 0; i < N; ++i) for (size_t c = 0; c < 3; ++c) {
            double v = 0;
            for (size_t j = 0; j < m; ++j) v += unsure[(i*3+c)*m+j]*why[j];
            own[i][long(c)] += v;
        }
        for (size_t a = 0; a < n; ++a) {
            double* row = &w[a*m];
            for (size_t b = 0; b < a; ++b) { double f = l[a*n+b]; const double* q = &w[b*m]; for (size_t j = 0; j < m; ++j) row[j] -= f*q[j]; }
            for (size_t j = 0; j < m; ++j) row[j] /= l[a*n+a];
            for (size_t i = 0; i < m; ++i) { double f = row[i]; double* u = &unsure[i*m]; for (size_t j = 0; j < m; ++j) u[j] -= f*row[j]; }
        }
    }

    static void gather(std::vector<double>& to, const Spread& s, double scale) {
        for (size_t k = 0; k < s.count; ++k) {
            const double* m = &s.moved[k*3*N];
            for (size_t i = 0; i < 3*N; ++i) for (size_t j = 0; j < 3*N; ++j) to[i*3*N+j] += m[i]*m[j]*scale/double(s.count);
        }
    }

public:
    static constexpr int Relaxed = 20;  // pictures of your relaxed face to start from

    Reader(const gnm::Model& m, const gnm::Decoder& who, const gnm::Decoder& mood, const std::string& dir) : shapes(size_t(m.expression)), eyes(dir+"/eyes.npz") {
        if (eyes.noise != Across*Down || eyes.out != 3) throw std::runtime_error(dir+"/eyes.npz is damaged");
        std::string path = dir+"/points.txt";
        std::array<std::array<std::pair<size_t,double>,4>,N> at;
        FILE* f = std::fopen(path.c_str(),"r");
        if (!f) throw std::runtime_error("cannot open "+path);
        char line[256];
        for (size_t i = 0; i < N && std::fgets(line,sizeof line,f);) {
            unsigned v[4];
            double w[4], s;
            if (line[0] == '#') continue;
            if (std::sscanf(line,"%u %lf %u %lf %u %lf %u %lf %lf",v,w,v+1,w+1,v+2,w+2,v+3,w+3,&s) != 9) break;
            for (size_t k = 0; k < 4; ++k) at[i][k] = {std::min(size_t(v[k]),size_t(m.points-1)),w[k]};
            off[i++] = s/1000;
            if (i == N) learned = -1;
        }
        std::fclose(f);
        if (learned != -1) throw std::runtime_error(path+" is damaged");
        learned = 0;
        std::mt19937 rng(7);
        auto put = [](std::vector<double>& to, size_t k, size_t i, size_t c, double v) { to[k*3*N+i*3+c] += v; };
        size_t I = size_t(m.identity);
        Spread p;
        p.count = 400;
        p.moved.resize(p.count*3*N);
        std::vector<double> typical(3*N,0);
        for (size_t k = 0; k < p.count; ++k) {
            auto x = who.sample(rng,{int(k%2),2+int(k/2%4)},1);
            for (size_t i = 0; i < N; ++i) for (auto [v,w] : at[i]) for (size_t c = 0; c < 3; ++c) {
                double s = 0;
                for (size_t n = 0; n < I; ++n) s += double(x[n])*double(m.identityBasis[(v*I+n)*3+c]);
                put(p.moved,k,i,c,s*w);
            }
        }
        for (size_t k = 0; k < p.count; ++k) for (size_t i = 0; i < 3*N; ++i) typical[i] += p.moved[k*3*N+i]/double(p.count);
        for (size_t k = 0; k < p.count; ++k) for (size_t i = 0; i < 3*N; ++i) p.moved[k*3*N+i] -= typical[i];
        people.assign(9*N*N,0);
        gather(people,p,1);
        for (size_t i = 0; i < N; ++i) {
            mean[i] = {typical[i*3],typical[i*3+1],typical[i*3+2]};
            for (auto [v,w] : at[i]) mean[i] += V3{double(m.mean[v*3]),double(m.mean[v*3+1]),double(m.mean[v*3+2])}*w;
        }
        moods.assign(9*N*N,0);
        for (const char* name : {"left_eye_region","right_eye_region","lower_face_region"}) {
            auto [first,count] = m.range.at(name);
            Spread s;
            s.count = 500; s.size = size_t(count); s.first = size_t(first);
            s.moved.resize(s.count*3*N);
            for (size_t k = 0; k < s.count; ++k) {
                auto x = mood.sample(rng,{int(k%20)},1);
                s.samples.insert(s.samples.end(),x.begin()+first,x.begin()+first+count);
                for (size_t i = 0; i < N; ++i) for (auto [v,w] : at[i]) for (int r = 0; r < m.regions; ++r) {
                    const int32_t* row = &m.rows[(v*size_t(m.regions)+size_t(r))*3];
                    if (row[1] != first) continue;
                    for (size_t n = 0; n < size_t(row[2]); ++n) for (size_t c = 0; c < 3; ++c)
                        put(s.moved,k,i,c,double(x[size_t(first)+n])*double(m.expressionBasis[(size_t(row[0])+n)*3+c])*w);
                }
            }
            gather(moods,s,1);
            parts.push_back(std::move(s));
        }
        again();
    }

    void again() { learned = 0; seen = false; own = mean; unsure = people; for (auto& u : usual) u.clear(); still.t = V3{0,0,0}; facing = simd_quaternion(0.0,0.0,0.0,0.0); }
    double ready() const { return std::min(1.0,double(learned)/Relaxed); }

    // Points in pixels from the middle of the picture, y up. Nothing until it knows your relaxed face.
    template <class Grey> std::optional<Found> read(const std::array<V2,N>& x, double focal, Grey grey) {
        std::array<double,2> lid;
        V2 gaze = {0,0};
        double sure = 1e-6;
        for (int e = 0; e < 2; ++e) {
            auto y = eyes.run(patch(x,e,grey));
            lid[size_t(e)] = double(y[0]);
            double k = std::clamp((double(y[0])-0.16)/0.08,0.0,1.0);  // a closed eye does not look anywhere
            gaze += V2{e ? -double(y[1]) : double(y[1]),double(y[2])}*k;
            sure += k;
        }
        gaze /= sure;
        std::array<V3,N> move;
        std::vector<double> why;
        std::array<std::array<V3,2>,N> look;
        if (!seen) {  // about where, and how far: from the eyes
            double apart = simd_length(x[0]-x[7]), wide = simd_length(mean[0]-mean[7]), z = focal*wide/std::max(1.0,apart);
            V2 mid = (x[0]+x[7])/2;
            last = {matrix_identity_double3x3,V3{mid.x*z/focal,mid.y*z/focal,-z}-(mean[0]+mean[7])/2};
        }
        // Your face is one thing and what it is doing another. At first, take it as relaxed, mostly; then keep telling
        // them apart: whatever stays the same through all your expressions is you.
        bool first = learned < Relaxed;
        if (first || learned%10 == 0) {
            double same = first ? Relaxed : 4, doing = first ? 0.12 : 1;  // pictures this close together say nearly the same thing
            auto vary = unsure;
            for (size_t i = 0; i < vary.size(); ++i) vary[i] += moods[i]*doing*same;
            Pose p = last;
            std::vector<double> l;
            double miss = fit(x,focal,own,vary,p,move,why,look,seen ? 3 : 8,same,&l);
            if (miss > 6) { seen = false; return {}; }
            last = p;
            seen = true;
            learn(why,look,l);
            if (first) {
                auto q = simd_quaternion(p.r);
                facing.vector += simd_dot(q.vector,facing.vector) < 0 ? -q.vector : q.vector;
                still.t += p.t+simd_mul(p.r,middle);
            }
        }
        // The points tell a squint from a blink better than the pictures do, but they move both eyes together.
        double points = 0;
        for (size_t e = 0; e < 2; ++e) {
            size_t t = e*7;
            V2 u = x[t+1]-x[t];
            double wide = simd_length(u);
            V2 up = V2{-u.y,u.x}/wide;
            points += (std::abs(simd_dot(x[t+4]-x[t+2],up))+std::abs(simd_dot(x[t+5]-x[t+3],up)))/wide/4;
        }
        double saw[] = {lid[0],lid[1],gaze.x,gaze.y,points};
        for (size_t k = 0; k < 5; ++k) if (k < 2 || k == 4 || sure > 0.3) {
            if (usual[k].size() < Usual) usual[k].push_back(float(saw[k]));
            else usual[k][size_t(learned)%Usual] = float(saw[k]);
        }
        if (++learned < Relaxed) return {};
        if (first) {
            still.t /= double(Relaxed);
            still.r = simd_matrix3x3(simd_normalize(facing));
        }
        if (usual[2].empty()) return {};
        double open[] = {median(usual[0]),median(usual[1])};
        V2 rest = {median(usual[2]),median(usual[3])};
        Found out;
        out.pose = last;
        auto vary = unsure;
        for (size_t i = 0; i < vary.size(); ++i) vary[i] += moods[i];
        out.miss = fit(x,focal,own,vary,out.pose,move,why,look,3);
        if (out.miss > 8) { seen = false; return {}; }
        last = out.pose;
        seen = true;
        out.mood.assign(shapes,0);
        for (auto& s : parts) for (size_t k = 0; k < s.count; ++k) {
            double pull = 0;
            for (size_t i = 0; i < 3*N; ++i) pull += s.moved[k*3*N+i]*why[i];
            for (size_t n = 0; n < s.size; ++n) out.mood[s.first+n] += float(pull/double(s.count))*s.samples[k*s.size+n];
        }
        for (int e = 0; e < 2; ++e) out.shut[e] = std::clamp((open[e]-lid[size_t(e)])/std::max(0.10,open[e]-Closed),-0.5,1.0);
        // Turned away or laughing, one eye is easily misread. It is a wink only if one is plainly shut and the other plainly open.
        double most = median(usual[4]), both = (out.shut[0]+out.shut[1])/2;
        double wink = std::clamp((std::abs(out.shut[0]-out.shut[1])-0.50)/0.25,0.0,1.0);
        both = 0.35*both+0.65*std::clamp((most-points)/std::max(0.06,most-0.07),-0.5,1.0);
        if (both > 0) both = std::min(1.0,both*(1+0.25*both));  // nearly shut is shut
        for (double& e : out.shut) e = both+(e-both)*wink;
        auto q = simd_quaternion(simd_mul(out.pose.r,simd_transpose(still.r)));
        if (q.vector.w < 0) q.vector = -q.vector;
        double turned = 2*std::acos(std::min(1.0,q.vector.w));
        if (turned > 1e-6) out.turn = simd_normalize(simd_make_double3(q.vector))*turned;
        out.lean = simd_mul(out.pose.r,middle)+out.pose.t-still.t;
        double unit = -out.pose.t.z/focal;
        out.gap = (simd_length(x[40]-x[41])+simd_length(x[42]-x[44])+simd_length(x[43]-x[45]))/3*unit;
        out.gaze = sure > 0.3 ? gaze-rest : V2{NAN,NAN};
        return out;
    }
};

}  // namespace face
