// Hairstyles for the average head. The strands were groomed by an artist (see README.md) and moved onto GNM's head;
// here they are cut to length, filled in to a full head of hair, and the light that gets through them is worked out
// once. Each point hangs on the nearest point of the head, so a style fits every face and moves with it.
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
    const char *name, *from;  // from: which groom in hair/strands.npz
    int hairs, points;        // points for each hair: 1 more than a multiple of Piece
    float width;              // metres
    float keep;               // of the length beyond 2 cm, how much is left
    float most;               // no longer than this
    float cut;                // nor lower than this height
    float mirror;             // -1: the parting is on the other side
    float stray;              // how unruly
    float press;              // how far off the head it stands, against the original
};
constexpr int Piece = 7;      // hair is sorted and drawn in pieces this many steps long

inline const Style styles[] = {
    //  name            from      hairs  points width    keep   most    cut    mirror stray  press
    {"undercut",        "crop",   42000, 15,    1.00e-4f, 1,     1,      0,      1,    0.25f, 0.55f},
    {"short",           "crop",   46000, 8,     1.00e-4f, 0.30f, 1,      0,      1,    0.32f, 0.78f},
    {"buzz",            "crop",   52000, 8,     0.90e-4f, 0,     0.007f, 0,      1,    0.10f, 1},
    {"short curls",     "curly",  40000, 22,    0.95e-4f, 0.40f, 1,      0,      1,    0.30f, 0.62f},
    {"curls",           "curly",  44000, 29,    0.95e-4f, 1,     1,      0,      1,    0.30f, 0.72f},
    {"long",            "long",   46000, 22,    1.05e-4f, 1,     1,      0,      1,    0.18f, 0.95f},
    {"long, left",      "long",   46000, 22,    1.05e-4f, 1,     1,      0,     -1,    0.18f, 0.95f},
    {"bob",             "long",   46000, 22,    1.05e-4f, 1,     1,      0.196f, 1,    0.18f, 0.95f},
    {"bob, left",       "long",   46000, 22,    1.05e-4f, 1,     1,      0.206f,-1,    0.18f, 0.95f},
    {"braids",          "braids", 34000, 36,    0.95e-4f, 1,     1,      0,      1,    0.06f, 1},
};
constexpr int Styles = int(sizeof styles/sizeof *styles);

struct Groom {
    int hairs = 0, each = 0;        // each: points for a hair
    std::vector<Point> points;
    std::vector<uint8_t> shade;     // 4 for each point of the head: light that gets past the hair to it
    std::vector<uint8_t> roots;     // 1 for each point of the head: how thickly hair grows there
    std::vector<uint8_t> under;     // 6 for each piece: layers of hair over it, in sixteenths, seen from +x -x +y -y +z -z
};

inline float ramp(float a, float b, float x) { float t = std::clamp((x-a)/(b-a),0.f,1.f); return t*t*(3-2*t); }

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
        for (size_t i = 0; i < all.size(); ++i) if (m.fine[i] > 0 && (int(m.look[i].part) == gnm::Skin || (ears && int(m.look[i].part) == gnm::Cloth)) && simd_length(up[i]) > 0 &&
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

// A box of cells over the head and everything that hangs from it
struct Box {
    static constexpr float Cell = 0.004f;
    static constexpr int X = 100, Y = 125, Z = 105;
    V3 low = {-0.20f,-0.02f,-0.24f};
    bool in(V3 c) const { return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < X && c.y < Y && c.z < Z; }
    static size_t index(int x, int y, int z) { return size_t((z*Y+y)*X+x); }
    V3 cell(V3 p) const { return (p-low)/Cell; }
};

// The artist's strands, cut to this style
inline std::vector<V3> cut(const gnm::Npz& file, const Style& s, uint32_t seed, const gnm::Model& m, const Head& head) {
    gnm::Array a = file.read(s.from);
    if (a.type != "<i2" || a.shape.size() != 3 || a.shape[2] != 3 || a.shape[1] < 2) throw std::runtime_error("hair/strands.npz has an unexpected shape");
    size_t n = a.shape[0], many = a.shape[1], each = size_t(s.points);
    std::minstd_rand rng(seed);
    std::vector<V3> out, line(many);
    std::vector<float> along(many);
    const int16_t* d = a.as<int16_t>();
    for (size_t i = 0; i < n; ++i) {
        V3 q = {0,0,0};
        for (size_t k = 0; k < many; ++k, d += 3) {  // steps of 0.05 mm
            q += V3{float(d[0]),float(d[1]),float(d[2])}/20000;
            line[k] = {q.x*s.mirror,q.y,q.z};
            along[k] = k ? along[k-1]+simd_length(line[k]-line[k-1]) : 0;
        }
        float length = along[many-1], end = std::min(std::min(length,s.most),length > 0.02f ? 0.02f+(length-0.02f)*s.keep : length);
        float jag = std::uniform_real_distribution<float>(0,1)(rng), floor = s.cut+0.014f*jag*jag;
        end *= 0.86f+0.14f*std::sqrt(jag);
        if (s.cut > 0) for (size_t k = 1; k < many; ++k) if (line[k].y < floor && line[k-1].y >= floor) { end = std::min(end,simd_mix(along[k-1],along[k],(line[k-1].y-floor)/(line[k-1].y-line[k].y))); break; }
        for (size_t k = 0, j = 0; k < each; ++k) {
            float want = end*float(k)/float(each-1);
            while (j+2 < many && along[j+1] < want) ++j;
            float f = std::clamp((want-along[j])/std::max(along[j+1]-along[j],1e-7f),0.f,1.f);
            out.push_back(simd_mix(line[j],line[j+1],V3{f,f,f}));
        }
        if (m.ear[size_t(head.id[size_t(head.nearest(out[out.size()-each]))])]) out.resize(out.size()-each);  // none grow on ears
    }
    if (std::strcmp(s.from,"crop")) return out;
    // Over the forehead short hair thins out towards an uneven line
    constexpr int Bins = 40;
    std::array<float,Bins> line_;
    line_.fill(9);
    auto bin = [](V3 q) { return std::clamp(int((q.x+0.08f)/0.004f),0,Bins-1); };
    for (size_t i = 0; i < out.size(); i += each) if (V3 q = out[i]; q.z > 0.05f) line_[size_t(bin(q))] = std::min(line_[size_t(bin(q))],q.y);
    std::vector<V3> kept;
    for (size_t i = 0; i < out.size(); i += each) {
        V3 q = out[i];
        float up = q.z > 0.05f ? q.y-line_[size_t(bin(q))] : 1, luck = std::uniform_real_distribution<float>(0,1)(rng);
        float edge = 0.005f+0.0025f*std::sin(q.x*260+1)+0.0015f*std::sin(q.x*610);
        if (luck > 0.06f+ramp(edge-0.004f,edge+0.009f,up)) continue;
        float part = 0.55f+0.45f*ramp(0,0.016f,up);  // and is shorter there
        for (size_t k = 0; k < each; ++k) kept.push_back(q+(out[i+k]-q)*part);
    }
    return kept;
}

inline Groom grow(const gnm::Model& m, const Head& head, const Head& smooth, const gnm::Npz& file, const Style& s, uint32_t seed, const V3* lamps) {
    size_t each = size_t(s.points), hairs = size_t(s.hairs);
    std::vector<V3> given = cut(file,s,seed,m,head), path(hairs*each);
    size_t n = given.size()/each;
    // Which strands start near which: roots sorted into cells of 6 mm
    constexpr float Wide = 0.006f;
    constexpr int G = 64;
    auto cell = [](V3 p) { auto k = [](float x, float low) { return std::clamp(int((x-low)/Wide),0,G-1); }; return (k(p.z,-0.18f)*G+k(p.y,0.16f))*G+k(p.x,-0.19f); };
    std::vector<int> first(size_t(G*G*G)+1), sorted(n);
    for (size_t i = 0; i < n; ++i) ++first[size_t(cell(given[i*each]))+1];
    for (size_t i = 1; i < first.size(); ++i) first[i] += first[i-1];
    { auto at = first; for (size_t i = 0; i < n; ++i) sorted[size_t(at[size_t(cell(given[i*each]))]++)] = int(i); }
    const V3* from = given.data();
    V3* to = path.data();
    const int *starts = first.data(), *order = sorted.data();
    bool woven = !std::strcmp(s.from,"braids");
    float stray = s.stray, press = s.press;
    dispatch_apply(hairs,DISPATCH_APPLY_AUTO,^(size_t h) {
        std::mt19937 own(uint32_t(h)*2654435761u+seed);
        auto some = [&](float a, float b) { return std::uniform_real_distribution<float>(a,b)(own); };
        size_t i = h < n ? h : own()%n;
        const V3* a = from+i*each;
        V3* q = to+h*each;
        // A new hair lies between two that grow side by side and go the same way
        const V3* b = nullptr;
        int c = cell(a[0]);
        if (h >= n) for (int tries = 0; tries < 24 && !b; ++tries) {
            int k = c+(int(own()%3)-1)+G*(int(own()%3)-1)+G*G*(int(own()%3)-1);
            if (k < 0 || k >= G*G*G || starts[k] == starts[k+1]) continue;
            const V3* o = from+size_t(order[starts[k]+int(own()%uint32_t(starts[k+1]-starts[k]))])*each;
            if (o != a && simd_length(o[0]-a[0]) < 0.007f) b = o;
        }
        V3 shift = b ? b[0]-a[0] : V3{0,0,0};
        float apart = b ? std::max(simd_length(b[each/2]-a[each/2]-shift),simd_length(b[each-1]-a[each-1]-shift)) : 0, w = some(0.12f,0.88f);
        bool same = b && !woven && apart < 0.014f;
        float length = 0;
        for (size_t k = 1; k < each; ++k) length += simd_length(a[k]-a[k-1]);
        V3 wild = {some(-1,1),some(-1,1),some(-1,1)}, wild2 = {some(-1,1),some(-1,1),some(-1,1)}, thick = V3{some(-1,1),some(-1,1),some(-1,1)}*(woven ? 0.0011f : 0.0007f);
        float much = stray*(some(0,1) < 0.05f ? 4.5f : 1)*0.030f*std::min(1.f,length/0.10f), turn = some(3,8), start = some(0,6);
        bool across = false;  // over the face, where a stray hair looks like a scratch
        for (size_t k = 0; k < each; ++k) {
            float t = float(k)/float(each-1);
            q[k] = same ? simd_mix(a[k],b[k],V3{w,w,w}) : a[k]+shift*w*(woven ? 0.4f : 1-0.75f*t);
            if (h >= n) q[k] += thick*ramp(0,0.2f,t);
            q[k] += (wild*t*t+wild2*std::sin(t*turn+start)*t*0.6f)*much;
            if (press < 1) { int near = smooth.nearest(q[k]); q[k] -= smooth.n[size_t(near)]*std::max(0.f,smooth.outside(q[k],near))*(1-press); }
            int v = head.nearest(q[k]);
            float off = head.outside(q[k],v), least = k ? 0.0005f+0.0007f*t : -0.0004f;
            if (simd_length(q[k]-head.p[size_t(v)]) < 0.03f && (off < least || !k)) q[k] += head.n[size_t(v)]*(least-off);
            across |= std::abs(q[k].x) < 0.066f && q[k].z > 0.055f && q[k].y > 0.17f && q[k].y < 0.335f && off < 0.006f;
        }
        if (across) std::fill_n(q,each,q[0]);
    });
    // How much hair is where; light fades along its way through that. Then what reaches each cell, for the hair in it.
    Box box;
    std::vector<float> thick(size_t(Box::X*Box::Y*Box::Z));
    for (size_t i = 0; i < path.size(); ++i) if (i%each) {
        float l = simd_length(path[i]-path[i-1]), thin = ramp(1.04f,0.70f,float(i%each)/float(each-1));  // as gnm.metal draws it
        int parts = std::max(1,int(l/Box::Cell+0.5f));
        for (int k = 0; k < parts; ++k) {
            float f = (float(k)+0.5f)/float(parts);
            V3 c = box.cell(simd_mix(path[i-1],path[i],V3{f,f,f}));
            if (box.in(c)) thick[Box::index(int(c.x),int(c.y),int(c.z))] += thin*l/float(parts)*s.width/(Box::Cell*Box::Cell*Box::Cell);
        }
    }
    const float* cells = thick.data();
    auto through = [=](V3 p, V3 d, float skip, float reach) {
        float all = 0;
        for (float t = skip; t < reach; t += Box::Cell) {
            V3 c = box.cell(p+d*t);
            if (!box.in(c)) break;
            all += cells[Box::index(int(c.x),int(c.y),int(c.z))]*Box::Cell;
        }
        return all;
    };
    std::array<V3,20> around;
    for (int i = 0; i < 20; ++i) { float y = 1-(float(i)+0.5f)/10, a = float(i)*2.39996f; around[size_t(i)] = {std::sqrt(1-y*y)*std::cos(a),y,std::sqrt(1-y*y)*std::sin(a)}; }
    std::array<V3,4> lamp = {lamps[0],lamps[1],lamps[2],lamps[3]};
    auto past = [&smooth](V3 p, V3 d) {  // by the head itself; ears are too thin to tell in from out
        int hits = 0;
        for (float t : {0.012f,0.03f,0.06f,0.1f}) { int v = smooth.nearest(p+d*t); hits += smooth.outside(p+d*t,v) < -0.005f && simd_length(p+d*t-smooth.p[size_t(v)]) < 0.09f; }
        return hits == 0 ? 1.f : hits == 1 ? 0.45f : 0.f;  // how much gets past
    };
    auto shade = [=](V3 p, float* seen, float deep, float skip, bool shadow) {
        for (size_t k = 0; k < 4; ++k) { V3 d = simd_normalize(lamp[k]-p); seen[k] = (shadow ? past(p,d) : 1)*std::exp(-deep*through(p,d,skip,0.25f)); }
        seen[2] = std::max(seen[2],seen[3]);
        seen[3] = 0;
        for (auto& d : around) seen[3] += std::exp(-deep*0.8f*through(p,d,skip,0.10f))/20;
    };
    std::vector<simd_float4> light(thick.size());
    simd_float4* lights = light.data();
    dispatch_apply(size_t(Box::Z),DISPATCH_APPLY_AUTO,^(size_t z) {
        for (int y = 0; y < Box::Y; ++y) for (int x = 0; x < Box::X; ++x) {
            bool near = false;
            for (int k = 0; k < 27 && !near; ++k) {
                int a = x+k%3-1, b = y+k/3%3-1, c = int(z)+k/9-1;
                near = a >= 0 && b >= 0 && c >= 0 && a < Box::X && b < Box::Y && c < Box::Z && cells[Box::index(a,b,c)] > 0;
            }
            float seen[4] = {1,1,1,1};
            if (near) shade(box.low+(V3{float(x),float(y),float(z)}+0.5f)*Box::Cell,seen,0.55f,Box::Cell*0.6f,true);
            lights[Box::index(x,y,int(z))] = {seen[0],seen[1],seen[2],seen[3]};
        }
    });
    auto byte = [](float x) { return uint8_t(std::clamp(x,0.f,1.f)*255+0.5f); };
    Groom g;
    g.hairs = s.hairs;
    g.each = s.points;
    g.points.resize(path.size());
    Point* out = g.points.data();
    dispatch_apply(path.size(),DISPATCH_APPLY_AUTO,^(size_t i) {
        V3 q = to[i], c = box.cell(q)-0.5f;
        int v = smooth.nearest(q);
        V3 o = q-smooth.p[size_t(v)];
        simd_float4 seen = {0,0,0,0};
        for (int k = 0; k < 8; ++k) {  // between the eight cells around it
            int x = int(std::floor(c.x))+(k&1), y = int(std::floor(c.y))+(k>>1&1), z = int(std::floor(c.z))+(k>>2);
            float w = (1-std::abs(c.x-float(x)))*(1-std::abs(c.y-float(y)))*(1-std::abs(c.z-float(z)));
            bool in = x >= 0 && y >= 0 && z >= 0 && x < Box::X && y < Box::Y && z < Box::Z;
            seen += w*(in ? lights[Box::index(x,y,z)] : simd_float4{1,1,1,1});
        }
        out[i] = {__fp16(o.x*16),__fp16(o.y*16),__fp16(o.z*16),uint16_t(smooth.id[size_t(v)]),{byte(seen.x),byte(seen.y),byte(seen.z),byte(seen.w)}};
    });
    size_t pieces = (each-1)/Piece;
    g.under.resize(hairs*pieces*6);
    uint8_t* under = g.under.data();
    dispatch_apply(hairs*pieces,DISPATCH_APPLY_AUTO,^(size_t i) {
        const V3* q = to+i/pieces*each+i%pieces*Piece;
        for (int k = 0; k < 6; ++k) {
            V3 d = {0,0,0};
            d[k/2] = k%2 ? -1 : 1;
            float least = 99;  // of any point of it
            for (int j = 0; j <= Piece; j += 3) least = std::min(least,through(q[j],d,Box::Cell*0.8f,0.4f));
            under[i*6+size_t(k)] = uint8_t(std::min(255.f,least*16));
        }
    });
    // On the head: the light the hair lets through, and where it grows
    g.shade.assign(size_t(m.points)*4,255);
    g.roots.assign(size_t(m.points),0);
    std::vector<float> grown(head.p.size());
    float* count = grown.data();
    uint8_t* face = g.shade.data();
    dispatch_apply(head.p.size(),DISPATCH_APPLY_AUTO,^(size_t i) {
        float seen[4];
        shade(head.p[i]+head.n[i]*0.002f,seen,1.0f,Box::Cell*1.2f,false);
        for (size_t k = 0; k < 4; ++k) face[size_t(head.id[i])*4+k] = byte(seen[k]);
        int c = cell(head.p[i]);
        for (int k = 0; k < 27; ++k) if (int o = c+(k%3-1)+G*(k/3%3-1)+G*G*(k/9-1); o >= 0 && o < G*G*G)
            for (int j = starts[o]; j < starts[o+1]; ++j) count[i] += std::exp(-simd_length_squared(from[size_t(order[j])*each]-head.p[i])/(2*0.0024f*0.0024f));
    });
    {   // The grid is coarse: smooth what it says along the skin
        std::vector<int> set(size_t(m.points),-1);
        for (size_t i = 0; i < head.id.size(); ++i) set[size_t(head.id[i])] = int(i);
        std::vector<simd_float4> now(head.id.size()), sum;
        std::vector<float> n_;
        for (size_t i = 0; i < now.size(); ++i) for (int k = 0; k < 4; ++k) now[i][k] = face[size_t(head.id[i])*4+size_t(k)];
        for (int pass = 0; pass < 10; ++pass) {
            sum = now;
            n_.assign(now.size(),1);
            for (size_t t = 0; t < m.triangles.size(); ++t) {
                int a = set[m.triangles[t]], b = set[m.triangles[t%3 == 2 ? t-2 : t+1]];
                if (a < 0 || b < 0) continue;
                sum[size_t(a)] += now[size_t(b)]; ++n_[size_t(a)];
                sum[size_t(b)] += now[size_t(a)]; ++n_[size_t(b)];
            }
            for (size_t i = 0; i < now.size(); ++i) now[i] = sum[i]/n_[i];
        }
        for (size_t i = 0; i < now.size(); ++i) for (int k = 0; k < 4; ++k) face[size_t(head.id[i])*4+size_t(k)] = byte(now[i][k]/255);
    }
    std::vector<float> rank;
    for (float x : grown) if (x > 0.5f) rank.push_back(x);
    std::sort(rank.begin(),rank.end());
    float full = rank.empty() ? 1 : rank[rank.size()/3];
    for (size_t i = 0; i < grown.size(); ++i) g.roots[size_t(head.id[i])] = byte(grown[i]/full);
    for (int pass = 0; pass < 4; ++pass) {  // soften the shadow's edge: the cells are coarser than the skin
        auto old = g.shade;
        for (size_t i = 0; i < head.p.size(); ++i) for (size_t c = 0; c < 4; ++c) {
            int sum = 0, near = head.start[i+1]-head.start[i];
            for (int k = head.start[i]; k < head.start[i+1]; ++k) sum += old[size_t(head.id[size_t(head.beside[size_t(k)])])*4+c];
            if (near) g.shade[size_t(head.id[i])*4+c] = uint8_t((sum/near+old[size_t(head.id[i])*4+c])/2);
        }
    }
    return g;
}

// This takes seconds, so the result is kept in a file. It is made again when a style, the head or this format changes.
inline std::vector<Groom> all(const gnm::Model& m, const std::string& strands, const std::string& path, int only, const V3* lamps) {
    uint64_t key = 0xcbf29ce484222325;
    auto mix = [&](const void* data, size_t n) { for (size_t i = 0; i < n; ++i) key = (key^static_cast<const uint8_t*>(data)[i])*0x100000001b3; };
    constexpr int Version = 10;
    mix(&Version,sizeof Version);
    mix(m.mean.data(),m.mean.size()*4);
    for (int i = 0; i < 4; ++i) mix(&lamps[i],12);
    for (auto& s : styles) { mix(s.name,strlen(s.name)); mix(s.from,strlen(s.from)); mix(&s.hairs,sizeof(Style)-offsetof(Style,hairs)); }
    std::vector<Groom> out(Styles);
    auto file = [&](const std::string& name, const char* how) { return std::unique_ptr<FILE,int(*)(FILE*)>(std::fopen(name.c_str(),how),std::fclose); };
    size_t head = size_t(m.points);
    if (auto f = file(path,"rb")) {
        uint64_t was = 0;
        bool good = std::fread(&was,8,1,f.get()) == 1 && was == key;
        auto fill = [&](auto& to, size_t n) { to.resize(n); good = good && std::fread(to.data(),sizeof to[0],n,f.get()) == n; };
        for (int i = 0; good && i < Styles; ++i) {
            Groom& g = out[size_t(i)];
            g.hairs = styles[i].hairs;
            g.each = styles[i].points;
            fill(g.points,size_t(g.hairs)*size_t(g.each));
            fill(g.shade,head*4);
            fill(g.roots,head);
            fill(g.under,size_t(g.hairs)*size_t((g.each-1)/Piece)*6);
            for (auto& p : g.points) good &= p.at < m.points;
        }
        if (good) return out;
    }
    gnm::Npz from(strands);
    Head bumps(m,true), smooth(m,false);
    for (int i = 0; i < Styles; ++i) out[size_t(i)] = only < 0 || i == only ? grow(m,bumps,smooth,from,styles[i],uint32_t(i+1),lamps) : Groom{};
    if (only >= 0) return out;
    std::string part = path+".part";
    if (auto f = file(part,"wb")) {
        bool good = std::fwrite(&key,8,1,f.get()) == 1;
        auto put = [&](auto& v) { good &= std::fwrite(v.data(),sizeof v[0],v.size(),f.get()) == v.size(); };
        for (auto& g : out) { put(g.points); put(g.shade); put(g.roots); put(g.under); }
        good &= std::fflush(f.get()) == 0;
        f.reset();
        if (!good || std::rename(part.c_str(),path.c_str())) std::remove(part.c_str());
    }
    return out;
}

}  // namespace hair
