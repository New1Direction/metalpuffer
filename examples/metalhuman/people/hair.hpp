// Hairstyles for the average head: guide hairs fall and drape over it, thousands of strands follow the guides, and
// the light that gets through the hair is worked out once. Each point hangs on the nearest point of the head, so a
// style fits every face and moves with it.
#pragma once
#include "gnm.hpp"
#include <dispatch/dispatch.h>
#include <cstring>
#include <memory>
#include <random>
#include <simd/simd.h>

namespace hair {

using V3 = simd_float3;

struct Point { __fp16 x, y, z; uint16_t at; uint8_t seen[4]; };  // seen: main lamp, fill, the two behind, the room

struct Style {
    const char* name;
    float top, side, back;   // length in metres
    float part;              // where it is parted, or 9 for combed back, 8 for forward
    float lift;              // how far roots stand up before they fall
    float fall;              // how quickly it falls
    float volume;            // room between the hair and the head
    float curl, turns;       // radius of a curl in metres, and turns a metre
    float clump, rough;      // how much strands gather, and stray
    float knot;              // 1: tied at the back
    int hairs;
    float width;
};

inline const Style styles[] = {
    //  name        top     side    back    part    lift   fall  volume  curl    turns  clump  rough  knot  hairs   width
    {"crop",        0.030f, 0.009f, 0.011f, 8.0f,   0.75f, 22,    0.0010f, 0.0012f, 30,  0.45f, 0.30f, 0,   52000, 1.1e-4f},
    {"side part",   0.085f, 0.022f, 0.024f, 0.030f, 0.80f, 42,    0.0025f, 0.0016f, 14,  0.55f, 0.14f, 0, 36000, 1.4e-4f},
    {"swept back",  0.100f, 0.030f, 0.045f, 9.0f,   0.85f, 26,    0.0025f, 0.0016f, 12,  0.55f, 0.14f, 0, 36000, 1.4e-4f},
    {"curls",       0.070f, 0.040f, 0.050f, 8.0f,   1.00f, 24,    0.0050f, 0.0065f, 42,  0.80f, 0.25f, 0, 36000, 1.4e-4f},
    {"afro",        0.085f, 0.070f, 0.070f, 7.0f,   1.00f, 0,    0.0030f, 0.0040f, 95,  0.40f, 0.55f, 0,   56000, 1.2e-4f},
    {"bob",         0.230f, 0.150f, 0.120f, 0.018f, 0.55f, 95,   0.0040f, 0.0020f, 9,   0.45f, 0.09f, 0, 24000, 2.1e-4f},
    {"long",        0.420f, 0.350f, 0.320f, 0.004f, 0.50f, 95,   0.0040f, 0.0040f, 7,   0.50f, 0.09f, 0, 20000, 2.4e-4f},
    {"long waves",  0.400f, 0.330f, 0.300f, 0.022f, 0.65f, 75,   0.0070f, 0.0100f, 6.5,  0.62f, 0.13f, 0, 21000, 2.4e-4f},
    {"tied back",   0.200f, 0.160f, 0.110f, 9.0f,   0.15f, 0,    0.0010f, 0.0008f, 9,   0.35f, 0.05f, 1, 34000, 1.5e-4f},
};
constexpr int Styles = int(sizeof styles/sizeof *styles), Points = 16;

struct Groom {
    int hairs = 0;
    std::vector<Point> points;      // Points for each hair
    std::vector<uint8_t> shade;     // 4 for each point of the head: light that gets past the hair to it
};

inline float ramp(float a, float b, float x) { float t = std::clamp((x-a)/(b-a),0.f,1.f); return t*t*(3-2*t); }
inline float line(V3 r) {  // the hairline's height
    float x = std::abs(r.x);
    float y = r.z > 0.02f ? simd_mix(0.316f,0.364f,ramp(0.045f,0.098f,r.z)) : simd_mix(0.250f,0.318f,ramp(-0.055f,0.02f,r.z));
    return y-0.012f*ramp(0.05f,0.066f,x)*ramp(0.02f,0.045f,r.z);
}

// The average head as something to bump into: the nearest point, and which side of it we are on
struct Head {
    static constexpr float Cell = 0.006f;
    std::vector<V3> p, n;
    std::vector<int> id, start, beside, guess;  // guess: a point near each cell of a grid; from there, walk
    V3 low = {-0.24f,-0.08f,-0.26f};
    static constexpr int X = 80, Y = 88, Z = 80;
    explicit Head(const gnm::Model& m, bool ears) {
        std::vector<V3> all(size_t(m.points)), up(size_t(m.points));
        for (size_t i = 0; i < all.size(); ++i) all[i] = {m.mean[i*3],m.mean[i*3+1],m.mean[i*3+2]};
        std::vector<std::vector<int>> near(all.size());
        for (size_t t = 0; t < m.triangles.size(); t += 3) {
            const uint32_t* c = &m.triangles[t];
            V3 k = simd_cross(all[c[1]]-all[c[0]],all[c[2]]-all[c[0]]);
            for (int i = 0; i < 3; ++i) { up[c[i]] += k; near[c[i]].push_back(int(c[(i+1)%3])); near[c[i]].push_back(int(c[(i+2)%3])); }
        }
        std::vector<int> to(all.size(),-1);
        for (size_t i = 0; i < all.size(); ++i) if (m.fine[i] > 0 && int(m.look[i].part) == gnm::Skin && simd_length(up[i]) > 0 &&
                                                       (ears || !(std::abs(all[i].x) > 0.070f && all[i].y > 0.225f && all[i].y < 0.335f && all[i].z < 0.045f))) {
            to[i] = int(p.size());
            p.push_back(all[i]); n.push_back(simd_normalize(up[i])); id.push_back(int(i));
        }
        start = {0};
        for (int i : id) { for (int k : near[size_t(i)]) if (to[size_t(k)] >= 0) beside.push_back(to[size_t(k)]); start.push_back(int(beside.size())); }
        guess.resize(X*Y*Z);
        int* g = guess.data();
        const V3* q = p.data();
        size_t count = p.size();
        V3 l = low;
        dispatch_apply(Z,DISPATCH_APPLY_AUTO,^(size_t z) {
            for (int y = 0; y < Y; ++y) for (int x = 0; x < X; ++x) {
                V3 c = l+(V3{float(x),float(y),float(z)}+0.5f)*Cell;
                float best = 1e9f;
                for (size_t i = 0; i < count; i += 3) if (float d = simd_length_squared(q[i]-c); d < best) { best = d; g[(int(z)*Y+y)*X+x] = int(i); }
            }
        });
    }
    int nearest(V3 q) const {
        V3 c = (q-low)/Cell;
        int v = guess[size_t((std::clamp(int(c.z),0,Z-1)*Y+std::clamp(int(c.y),0,Y-1))*X+std::clamp(int(c.x),0,X-1))];
        float d = simd_length_squared(p[size_t(v)]-q);
        for (;;) {
            int next = v;
            for (int k = start[size_t(v)]; k < start[size_t(v)+1]; ++k) if (float e = simd_length_squared(p[size_t(beside[size_t(k)])]-q); e < d) { d = e; next = beside[size_t(k)]; }
            if (next == v) return v;
            v = next;
        }
    }
    float outside(V3 q, int v) const { return simd_dot(q-p[size_t(v)],n[size_t(v)]); }
};

inline Groom grow(const gnm::Model& m, const Head& head, const Head& smooth, const Style& s, uint32_t seed, const V3* lamps) {
    struct Root { V3 p, n; };
    std::mt19937 rng(seed);
    auto any = [&](float a, float b) { return std::uniform_real_distribution<float>(a,b)(rng); };
    auto P = [&](uint32_t v) { return V3{m.mean[v*3],m.mean[v*3+1],m.mean[v*3+2]}; };
    std::vector<double> sum;
    std::vector<uint32_t> tri;
    double all = 0;
    for (size_t t = 0; t < m.triangles.size(); t += 3) {
        auto a = m.triangles[t], b = m.triangles[t+1], c = m.triangles[t+2];
        V3 mid = (P(a)+P(b)+P(c))/3;
        if (int(m.look[a].part) != gnm::Skin || mid.y < line(mid)-0.004f || m.fine[a] <= 0) continue;
        if (std::abs(mid.x) > 0.074f && mid.y < 0.322f && mid.z > -0.045f) continue;  // the ear
        all += simd_length(simd_cross(P(b)-P(a),P(c)-P(a)));
        sum.push_back(all); tri.push_back(uint32_t(t));
    }
    auto root = [&] {
        for (;;) {
            size_t t = tri[size_t(std::lower_bound(sum.begin(),sum.end(),std::uniform_real_distribution<double>(0,all)(rng))-sum.begin())];
            float u = any(0,1), v = any(0,1);
            if (u+v > 1) { u = 1-u; v = 1-v; }
            V3 a = P(m.triangles[t]), b = P(m.triangles[t+1]), c = P(m.triangles[t+2]), q = a*(1-u-v)+b*u+c*v;
            if (any(0,1) > ramp(-0.003f,0.009f,q.y-line(q)+any(-0.002f,0.002f))) continue;  // it thins out towards the hairline
            return Root{q,simd_normalize(simd_cross(b-a,c-a))};
        }
    };
    auto side = [&](V3 p) { return s.part > 1 ? 0.f : (p.x > s.part ? 1.f : -1.f); };
    // Guides: each step leans towards the ground, keeps off the head, and keeps off the face.
    constexpr int G = 1400, Fine = 3*(Points-1)+1;
    std::vector<Root> from(G);
    std::vector<std::array<V3,Fine>> guide(G);
    std::vector<float> luck(G);
    for (int i = 0; i < G; ++i) { from[size_t(i)] = root(); luck[size_t(i)] = any(0,1); }
    const V3 knot = {0,0.318f,-0.128f};
    auto lead = guide.data();
    const Root* begin = from.data();
    const float* lucks = luck.data();
    dispatch_apply(G,DISPATCH_APPLY_AUTO,^(size_t i) {
        V3 p = begin[i].p, n = begin[i].n, down = {0,-1,0};
        float l = lucks[i], up = ramp(0.325f,0.375f,p.y), behind = ramp(0.0f,-0.06f,p.z), way = side(p);
        float length = simd_mix(simd_mix(s.side,s.back,behind),s.top,up)*(0.88f+0.24f*l), step = length/(Fine-1);
        V3 comb = s.part == 9 ? V3{p.x*3,0.25f,-1} : s.part == 8 ? simd_normalize(V3{p.x*2.0f+0.25f,-0.1f,0.9f*ramp(-0.12f,0.02f,p.z)-0.3f}) : s.part == 7 ? n : V3{way,0.10f,-0.30f*ramp(0.0f,0.08f,p.z)};
        if (s.part == 8 && p.y < 0.35f) comb = V3{p.x*2,-1,0.2f};
        comb -= n*simd_dot(comb,n);
        comb = simd_length(comb) > 1e-4f ? simd_normalize(comb) : n;
        V3 d = simd_normalize(n*s.lift+comb*(1.05f-0.6f*s.lift*(s.part == 7)));
        float room = s.volume*(0.15f+1.7f*l)*(0.6f+1.2f*up)+0.0008f;
        lead[i][0] = p;
        for (int k = 1; k < Fine; ++k) {
            float t = float(k)/(Fine-1);
            if (s.knot > 0) {  // drawn tight to the knot, then wound around it
                V3 to = knot-p;
                float r = simd_length(to);
                d = r > 0.022f ? simd_normalize(d*0.4f+to/r) : simd_normalize(simd_cross(to,V3{0.25f*(l-0.5f),0.35f*(l-0.5f),1})+to*(r > 0.012f+0.012f*l ? 14 : -14));
            } else {
                d += (down*s.fall*std::min(1.f,0.35f+t*3)+comb*30*(1-t)*(s.part != 7))*step;
                if (p.z > 0.045f && std::abs(p.x) < 0.074f && p.y < 0.365f && s.part < 8) d += V3{way,0,-0.4f}*step*90;
                d = simd_normalize(d);
            }
            p += d*step;
            int v = head.nearest(p);
            float gap = room*ramp(0,0.12f,t*length/0.05f), off = head.outside(p,v);
            if (off < gap && simd_length(p-head.p[size_t(v)]) < 0.05f) {
                V3 k2 = head.n[size_t(v)];
                p += k2*(gap-off);
                float in = simd_dot(d,k2);
                if (in < 0) d = simd_normalize(d-k2*in*0.9f);
            }
            lead[i][size_t(k)] = p;
        }
    });
    // Strands: between their nearest guides, gathered into locks, curled, a little unruly.
    Groom g;
    g.hairs = s.hairs;
    g.points.resize(size_t(g.hairs)*Points);
    std::vector<Root> roots(size_t(g.hairs));
    std::vector<uint32_t> seeds(size_t(g.hairs));
    for (size_t i = 0; i < roots.size(); ++i) { roots[i] = root(); seeds[i] = rng(); }
    std::vector<V3> path(g.points.size());
    V3* line3 = path.data();
    const Root* rs = roots.data();
    const uint32_t* sd = seeds.data();
    dispatch_apply(size_t(g.hairs),DISPATCH_APPLY_AUTO,^(size_t i) {
        std::minstd_rand own(sd[i]);
        auto some = [&](float a, float b) { return std::uniform_real_distribution<float>(a,b)(own); };
        V3 r = rs[i].p;
        int best[3] = {-1,-1,-1};
        float far[3] = {9,9,9};
        for (int k = 0; k < G; ++k) {
            if (side(begin[k].p) != side(r)) continue;
            float d = simd_length_squared(begin[k].p-r);
            for (int j = 0; j < 3; ++j) if (d < far[j]) { for (int q = 2; q > j; --q) { far[q] = far[q-1]; best[q] = best[q-1]; } far[j] = d; best[j] = k; break; }
        }
        float w[3], total = 0;
        for (int j = 0; j < 3; ++j) total += w[j] = best[j] < 0 ? 0 : 1/(far[j]+4e-6f);
        const auto& lock = lead[size_t(best[0])];
        float reach = some(0.78f,1.0f), phase = lucks[best[0]]*60+some(-0.5f,0.5f), tight = s.clump*some(0.7f,1.1f), stray = some(0,1) < 0.06f ? 3.5f : 1, spin = lucks[best[0]] > 0.5f ? 1 : -1;
        V3 wild = {some(-1,1),some(-1,1),some(-1,1)}, wild2 = {some(-1,1),some(-1,1),some(-1,1)};
        float length = 0;
        for (size_t k = 1; k < Fine; ++k) length += simd_length(lock[k]-lock[k-1]);
        for (size_t k = 0; k < Points; ++k) {
            float t = std::pow(float(k)/(Points-1),length > 0.15f ? 1.35f : 1.f)*reach, x = t*(Fine-1);  // long hair bends most near its root
            size_t a = std::min(size_t(x),size_t(Fine-2));
            float f = x-float(a);
            V3 q = {0,0,0};
            for (int j = 0; j < 3; ++j) if (w[j] > 0) q += w[j]/total*(simd_mix(lead[size_t(best[j])][a],lead[size_t(best[j])][a+1],V3{f,f,f})-begin[best[j]].p);
            q += r;
            V3 centre = simd_mix(lock[a],lock[a+1],V3{f,f,f}), along = simd_normalize(lock[a+1]-lock[a]);
            float c = tight*ramp(0,0.8f,t);
            q = simd_mix(q,centre+(r-begin[best[0]].p)*0.25f,V3{c,c,c});
            V3 e = simd_normalize(simd_cross(along,V3{0.3f,0.2f,1})), h = simd_cross(along,e);
            float turn = phase+spin*2*float(M_PI)*s.turns*t*length, big = s.curl*ramp(0.0f,0.35f,t)*(0.6f+0.8f*lucks[best[0]]);
            q += (e*std::cos(turn)+h*std::sin(turn))*big;
            q += (wild*t+wild2*std::sin(t*5+wild.x*3)*0.5f)*s.rough*stray*0.028f*std::min(1.f,length/0.08f)*(0.35f+0.65f*t);
            if (k > 0) {
                int v = head.nearest(q);
                float off = head.outside(q,v), least = 0.0006f+0.0006f*t;
                if (off < least && simd_length(q-head.p[size_t(v)]) < 0.04f) q += head.n[size_t(v)]*(least-off);
            } else q -= rs[i].n*0.0004f;
            line3[i*Points+k] = q;
        }
    });
    // How much hair is where, on a grid of 4 mm; light fades along its way through that.
    constexpr float Cell = 0.004f;
    const V3 low = {-0.20f,-0.02f,-0.24f};
    constexpr int X = 100, Y = 125, Z = 105;
    std::vector<float> thick(size_t(X*Y*Z));
    for (size_t i = 0; i < path.size(); ++i) if (i%Points) {
        float l = simd_length(path[i]-path[i-1]);
        int parts = std::max(1,int(l/Cell+0.5f));
        for (int k = 0; k < parts; ++k) {
            float f = (float(k)+0.5f)/float(parts);
            V3 c = (simd_mix(path[i-1],path[i],V3{f,f,f})-low)/Cell;
            if (c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < X && c.y < Y && c.z < Z) thick[size_t((int(c.z)*Y+int(c.y))*X+int(c.x))] += l/float(parts)*s.width/(Cell*Cell*Cell);
        }
    }
    const float* cells = thick.data();
    auto through = [=](V3 p, V3 d, float reach) {
        float all2 = 0;
        for (float t = Cell*1.2f; t < reach; t += Cell) {
            V3 c = (p+d*t-low)/Cell;
            if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= X || c.y >= Y || c.z >= Z) break;
            all2 += cells[size_t((int(c.z)*Y+int(c.y))*X+int(c.x))]*Cell;
        }
        return all2;
    };
    std::array<V3,14> around;
    for (int i = 0; i < 14; ++i) { float y = 1-(float(i)+0.5f)/7, a = float(i)*2.39996f; around[size_t(i)] = {std::sqrt(1-y*y)*std::cos(a),y,std::sqrt(1-y*y)*std::sin(a)}; }
    std::array<V3,4> lamp = {lamps[0],lamps[1],lamps[2],lamps[3]};
    auto blocked = [&head](V3 p, V3 d) {  // by the head itself
        for (float t : {0.012f,0.03f,0.06f,0.1f}) { int v = head.nearest(p+d*t); if (head.outside(p+d*t,v) < -0.002f && simd_length(p+d*t-head.p[size_t(v)]) < 0.09f) return true; }
        return false;
    };
    auto shade = [=](V3 p, uint8_t* to, float deep, bool head2) {
        auto byte = [](float x) { return uint8_t(std::clamp(x,0.f,1.f)*255+0.5f); };
        float seen[4];
        for (size_t k = 0; k < 4; ++k) { V3 d = simd_normalize(lamp[k]-p); seen[k] = head2 && blocked(p,d) ? 0 : std::exp(-deep*through(p,d,0.25f)); }
        float open = 0;
        for (auto& d : around) open += std::exp(-deep*0.8f*through(p,d,0.10f))/14;
        to[0] = byte(seen[0]); to[1] = byte(seen[1]); to[2] = byte(std::max(seen[2],seen[3])); to[3] = byte(open);
    };
    Point* out = g.points.data();
    dispatch_apply(size_t(g.hairs),DISPATCH_APPLY_AUTO,^(size_t i) {
        for (size_t k = 0; k < Points; ++k) {
            V3 q = line3[i*Points+k];
            int v = smooth.nearest(q);
            V3 o = q-smooth.p[size_t(v)];
            Point& p = out[i*Points+k];
            p = {__fp16(o.x*16),__fp16(o.y*16),__fp16(o.z*16),uint16_t(smooth.id[size_t(v)]),{}};
            if (k%2 == 0 || k == Points-1) shade(q,p.seen,0.55f,true);
        }
        for (size_t k = 1; k+1 < Points; k += 2) for (int c = 0; c < 4; ++c) out[i*Points+k].seen[c] = uint8_t((out[i*Points+k-1].seen[c]+out[i*Points+k+1].seen[c])/2);
    });
    g.shade.assign(size_t(m.points)*4,255);
    uint8_t* face = g.shade.data();
    // Front hair first, so that what it hides need not be drawn
    std::vector<std::pair<float,size_t>> order(size_t(g.hairs));
    for (size_t i = 0; i < order.size(); ++i) order[i] = {-path[i*Points+Points/2].z-0.5f*path[i*Points+2].z,i};
    std::sort(order.begin(),order.end());
    auto old = g.points;
    for (size_t i = 0; i < order.size(); ++i) std::copy_n(&old[order[i].second*Points],Points,&g.points[i*Points]);
    dispatch_apply(head.p.size(),DISPATCH_APPLY_AUTO,^(size_t i) { shade(head.p[i]+head.n[i]*0.002f,face+size_t(head.id[i])*4,1.0f,false); });
    for (int pass = 0; pass < 5; ++pass) {  // soften the shadow's edge: the grid is coarser than the skin
        auto old = g.shade;
        for (size_t i = 0; i < head.p.size(); ++i) for (size_t c = 0; c < 4; ++c) {
            int sum = 0, n = head.start[i+1]-head.start[i];
            for (int k = head.start[i]; k < head.start[i+1]; ++k) sum += old[size_t(head.id[size_t(head.beside[size_t(k)])])*4+c];
            if (n) g.shade[size_t(head.id[i])*4+c] = uint8_t((sum/n+old[size_t(head.id[i])*4+c])/2);
        }
    }
    return g;
}

// Growing them takes seconds, so keep them in a file. It is made again when a style, the head or this format changes.
inline std::vector<Groom> all(const gnm::Model& m, const std::string& path, int only, const V3* lamps) {
    uint64_t key = 0xcbf29ce484222325;
    auto mix = [&](const void* data, size_t n) { for (size_t i = 0; i < n; ++i) key = (key^static_cast<const uint8_t*>(data)[i])*0x100000001b3; };
    constexpr int Version = 3;
    mix(&Version,sizeof Version);
    mix(m.mean.data(),m.mean.size()*4);
    mix(lamps,4*sizeof(V3));
    for (auto& s : styles) { mix(s.name,strlen(s.name)); mix(&s.top,sizeof(Style)-offsetof(Style,top)); }
    std::vector<Groom> out(Styles);
    auto file = [&](const char* how) { return std::unique_ptr<FILE,int(*)(FILE*)>(std::fopen(path.c_str(),how),std::fclose); };
    size_t shade = size_t(m.points)*4;
    if (auto f = file("rb")) {
        uint64_t was = 0;
        bool good = std::fread(&was,8,1,f.get()) == 1 && was == key;
        for (int i = 0; good && i < Styles; ++i) {
            Groom& g = out[size_t(i)];
            g.hairs = styles[i].hairs;
            g.points.resize(size_t(g.hairs)*Points);
            g.shade.resize(shade);
            good = std::fread(g.points.data(),sizeof(Point),g.points.size(),f.get()) == g.points.size() && std::fread(g.shade.data(),1,shade,f.get()) == shade;
            for (auto& p : g.points) good &= p.at < m.points;
        }
        if (good) return out;
    }
    Head head(m,true), smooth(m,false);
    for (int i = 0; i < Styles; ++i) out[size_t(i)] = only < 0 || i == only ? grow(m,head,smooth,styles[i],uint32_t(i+1),lamps) : Groom{};
    if (only >= 0) return out;
    std::string part = path+".part";
    if (auto f = std::unique_ptr<FILE,int(*)(FILE*)>(std::fopen(part.c_str(),"wb"),std::fclose)) {
        bool good = std::fwrite(&key,8,1,f.get()) == 1;
        for (auto& g : out) good &= std::fwrite(g.points.data(),sizeof(Point),g.points.size(),f.get()) == g.points.size() && std::fwrite(g.shade.data(),1,shade,f.get()) == shade;
        good &= std::fflush(f.get()) == 0;
        f.reset();
        if (!good || std::rename(part.c_str(),path.c_str())) std::remove(part.c_str());
    }
    return out;
}

}  // namespace hair
