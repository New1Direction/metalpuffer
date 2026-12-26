// Google's GNM Head, read straight from its published .npz files: https://github.com/google/GNM (Apache 2.0).
// The model is linear. A face is the average face plus 253 identity shapes and 383 expression shapes, each with a
// weight, then turned by four joints: neck, head and both eyes. gnm.metal does that sum on the GPU.
#pragma once
#include <zlib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnm {

struct Array {
    std::vector<size_t> shape;
    std::string type;
    std::vector<uint8_t> bytes;
    template <class T> const T* as() const { return reinterpret_cast<const T*>(bytes.data()); }
    // numpy's fixed-width UTF-32 strings, ASCII only
    std::vector<std::string> strings() const {
        size_t width = std::stoul(type.substr(2)), n = shape.empty() ? 1 : shape[0];
        std::vector<std::string> out(n);
        for (size_t i = 0; i < n; ++i) for (size_t k = 0; k < width; ++k)
            if (uint32_t c = as<uint32_t>()[i*width+k]) out[i] += char(c);
        return out;
    }
};

// A .npz file is a zip of .npy arrays.
class Npz {
    std::vector<uint8_t> file;
    std::map<std::string,size_t> entry;  // name -> its record in the central directory
    uint32_t u32(size_t at) const { uint32_t v; std::memcpy(&v,&file.at(at),4); return v; }
    uint16_t u16(size_t at) const { uint16_t v; std::memcpy(&v,&file.at(at),2); return v; }
public:
    explicit Npz(const std::string& path) {
        FILE* f = std::fopen(path.c_str(),"rb");
        if (!f) throw std::runtime_error("cannot open "+path);
        std::fseek(f,0,SEEK_END);
        file.resize(size_t(std::ftell(f)));
        std::rewind(f);
        bool ok = std::fread(file.data(),1,file.size(),f) == file.size();
        std::fclose(f);
        size_t end = file.size() > 22 ? file.size()-22 : 0;
        while (ok && end && u32(end) != 0x06054b50) --end;
        if (!ok || !end) throw std::runtime_error(path+" is not an .npz file");
        size_t at = u32(end+16);
        for (int n = u16(end+10); n--; at += 46+u16(at+28)+u16(at+30)+u16(at+32)) {
            std::string name(reinterpret_cast<const char*>(&file.at(at+46)),u16(at+28));
            entry[name.substr(0,name.rfind(".npy"))] = at;
        }
    }
    Array read(const std::string& name) const {
        auto it = entry.find(name);
        if (it == entry.end()) throw std::runtime_error("the model has no "+name);
        size_t at = it->second, packed = u32(at+20), size = u32(at+24), local = u32(at+42);
        size_t from = local+30+u16(local+26)+u16(local+28);
        std::vector<uint8_t> raw(size);
        if (from+packed > file.size()) throw std::runtime_error("the model file is cut short");
        if (u16(at+10) == 0) std::memcpy(raw.data(),&file[from],size);
        else {
            z_stream z = {};
            z.next_in = const_cast<Bytef*>(&file[from]);
            z.avail_in = uInt(packed);
            z.next_out = raw.data();
            z.avail_out = uInt(size);
            if (inflateInit2(&z,-15) != Z_OK) throw std::runtime_error("cannot unpack "+name);
            int done = inflate(&z,Z_FINISH);
            inflateEnd(&z);
            if (done != Z_STREAM_END) throw std::runtime_error("cannot unpack "+name);
        }
        size_t start = raw.at(6) == 1 ? 10+(raw[8]|raw[9]<<8) : 12+(raw[8]|raw[9]<<8|raw[10]<<16);
        std::string head(raw.begin()+8,raw.begin()+long(start));
        if (head.find("'fortran_order': False") == std::string::npos) throw std::runtime_error(name+" has an unexpected layout");
        Array a;
        size_t t = head.find("'descr': '")+10, s = head.find('(')+1;
        a.type = head.substr(t,head.find('\'',t)-t);
        for (const char* p = head.c_str()+s; *p && *p != ')';) {
            char* next;
            a.shape.push_back(std::strtoul(p,&next,10));
            p = next+std::strspn(next,", ");
        }
        a.bytes.assign(raw.begin()+long(start),raw.end());
        return a;
    }
};

enum Part { Skin, Eye, Cornea, Teeth, Tongue, Cloth };
struct Look { float lips, lash, tooth, part, irisX, irisY; };  // what gnm.metal needs to colour a point; for cloth, lips is the collar; for skin, tooth is the inside of the mouth; for teeth, see enamel

// Some of the points, joined by triangles. The clear corneas come last.
struct Mesh {
    std::vector<uint32_t> keep, corners;  // keep: points of the full model
    uint32_t solid = 0;                   // corners before the corneas
};

struct Model {
    static constexpr int Joints = 4;
    int points = 0, identity = 0, expression = 0, regions = 0;
    std::vector<float> mean, joints, identityBasis, jointIdentity, expressionBasis, weights;
    std::vector<int32_t> rows;  // points x (regions x 3): where a point's expression shapes start, the first of them, how many
    std::vector<uint32_t> triangles;
    std::vector<Look> look;
    std::vector<float> uv;    // two for each point; the seam runs over the back of the head
    std::vector<uint8_t> ear;  // is this point on an ear?
    struct Rim { uint32_t point; bool upper; };
    std::vector<Rim> rim[2];   // the front edge of each eye's lids, once around
    std::vector<float> fine;  // how much a point matters in a coarse mesh; 0 leaves it out
    std::map<std::string,std::pair<int,int>> range;  // expression region -> first, count

    // At rest lips touch and lids sit where they should, whoever it is. Worked out once, from the shapes themselves.
    struct Rest {
        int first = 0, count = 0;       // the mouth's expression shapes
        std::vector<float> sealed;      // count x count: takes an expression to the nearest one with closed lips
        std::vector<float> close;       // count x identity: closes the lips of this person
        std::vector<float> beam, pinch;  // count, expression: turn a grin into a smile; raise both lower lids by a metre
        std::vector<float> slim;        // identity: the smallest change that makes the neck 1 cm narrower and the jaw 2.5 mm
        std::vector<float> jaw;         // identity: ... and that makes the jaw alone 5 mm narrower
        struct Lid { int point; float at; std::vector<float> who, lift; } lid[2];  // height above the pupil: average, and per identity shape; and the expression that lifts it
    } rest;

    // shirt: clothes to add, or nothing
    explicit Model(const std::string& path, const std::string& shirt = "") {
        Npz z(path);
        auto copy = [&](const char* name, std::vector<float>& to) {
            Array a = z.read(name);
            if (a.type != "<f4") throw std::runtime_error(std::string(name)+" has an unexpected type");
            to.assign(a.as<float>(),a.as<float>()+a.bytes.size()/4);
            return a.shape;
        };
        points = int(copy("template_vertex_positions",mean)[0]);
        if (copy("template_joint_positions",joints)[0] != Joints) throw std::runtime_error("this is not a GNM head");
        copy("joint_identity_basis",jointIdentity);
        {   // stored shape by shape; the GPU wants it point by point
            Array a = z.read("vertex_identity_basis");
            identity = int(a.shape[0]);
            const float* from = a.as<float>();
            identityBasis.resize(size_t(points)*identity*3);
            for (int k = 0; k < identity; ++k) for (int v = 0; v < points; ++v) for (int c = 0; c < 3; ++c)
                identityBasis[(size_t(v)*identity+k)*3+c] = from[(size_t(k)*points+v)*3+c];
        }
        {   // Each expression region moves only its own points, so keep only those.
            auto names = z.read("expression_names").strings();
            Array a = z.read("expression_basis");
            const float* from = a.as<float>();
            expression = int(names.size());
            std::vector<std::pair<int,int>> list;
            for (int k = 0; k < expression;) {
                std::string region = names[k].substr(0,names[k].rfind('_'));
                int first = k;
                while (k < expression && names[k].substr(0,names[k].rfind('_')) == region) ++k;
                range[region] = {first,k-first};
                list.push_back({first,k-first});
            }
            regions = int(list.size());
            rows.assign(size_t(points)*regions*3,0);
            for (int r = 0; r < regions; ++r) for (int v = 0; v < points; ++v) {
                auto [first,count] = list[r];
                auto at = [&](int k, int c) { return from[(size_t(k)*points+v)*3+c]; };
                bool used = false;
                for (int k = first; k < first+count && !used; ++k) used = at(k,0) != 0 || at(k,1) != 0 || at(k,2) != 0;
                if (!used) continue;
                int32_t* row = &rows[(size_t(v)*regions+r)*3];
                row[0] = int32_t(expressionBasis.size()/3);
                row[1] = first;
                row[2] = count;
                for (int k = first; k < first+count; ++k) for (int c = 0; c < 3; ++c) expressionBasis.push_back(at(k,c));
            }
        }
        {
            Array a = z.read("skinning_weights");
            weights.resize(size_t(points)*Joints);
            for (int j = 0; j < Joints; ++j) for (int v = 0; v < points; ++v) weights[size_t(v)*Joints+j] = a.as<float>()[size_t(j)*points+v];
        }
        Array t = z.read("triangles");
        triangles.assign(t.as<uint32_t>(),t.as<uint32_t>()+t.bytes.size()/4);
        Array flat = z.read("triangle_uvs");  // where each point sits on the unfolded skin
        uv.assign(size_t(points)*2,-1);
        for (size_t i = 0; i < triangles.size(); ++i) if (float* to = &uv[triangles[i]*2]; to[0] < 0) {
            to[0] = flat.as<float>()[i*2];
            to[1] = 1-flat.as<float>()[i*2+1];
        }
        Array fix = z.read("pose_correctives_regressor");
        for (size_t i = 0; i < fix.bytes.size()/4; ++i)
            if (fix.as<float>()[i] != 0) throw std::runtime_error("this GNM version adds pose correctives, which are not supported");

        auto groupNames = z.read("vertex_group_names").strings();
        Array g = z.read("vertex_groups");
        auto group = [&](const char* name) {
            size_t i = size_t(std::find(groupNames.begin(),groupNames.end(),name)-groupNames.begin());
            if (i == groupNames.size()) throw std::runtime_error(std::string("the model has no group ")+name);
            return g.as<float>()+i*points;
        };
        const float *inside = group("eye_interiors"), *outside = group("eye_exteriors"), *left = group("left_eye"), *mouth[] = {group("teeth"),group("gums")};
        const float *tongue = group("tongue"), *orbit[] = {group("left_orbital_region"),group("right_orbital_region")};
        std::vector<float> lips(points), lash(points);
        look.resize(points);
        fine.assign(points,0);
        {   // Lids: from where the face meets the lining of the eye's socket, three points out is their front edge
            const float *face = group("skin_exterior"), *lining = group("eye_sockets");
            std::vector<std::set<uint32_t>> beside(points);
            for (size_t i = 0; i < triangles.size(); ++i) { uint32_t a = triangles[i], b = triangles[i%3 == 2 ? i-2 : i+1]; beside[a].insert(b); beside[b].insert(a); }
            for (int e = 0; e < 2; ++e) {
                const float* o = &joints[size_t(6+e*3)];
                auto from = [&](uint32_t v, int c) { return mean[size_t(v)*3+size_t(c)]-o[c]; };
                std::map<uint32_t,int> away;
                std::vector<uint32_t> loop;
                for (uint32_t v = 0; v < uint32_t(points); ++v) if (face[v] > 0.5f && std::hypot(from(v,0),from(v,1),from(v,2)) < 0.024f) {
                    bool edge = false;
                    for (uint32_t b : beside[v]) edge |= face[b] <= 0.5f && lining[b] > 0.5f;
                    if (edge) { away[v] = 0; loop.push_back(v); }
                }
                std::sort(loop.begin(),loop.end(),[&](uint32_t a, uint32_t b) { return std::atan2(from(a,1)+0.002f,from(a,0)) < std::atan2(from(b,1)+0.002f,from(b,0)); });
                auto last = loop;
                for (int step = 1; step < 5; ++step) {
                    std::vector<uint32_t> next;
                    for (uint32_t v : last) for (uint32_t b : beside[v]) if (face[b] > 0.5f && !away.count(b)) { away[b] = step; next.push_back(b); }
                    last = std::move(next);
                }
                for (uint32_t v : loop) {
                    bool upper = from(v,1) > -0.0022f;
                    uint32_t at = v;
                    for (int step = 1; step <= (upper ? 4 : 3); ++step) {  // outwards, keeping to one side of the pupil
                        uint32_t best = at;
                        float turn = 9;
                        for (uint32_t b : beside[at]) if (auto it = away.find(b); it != away.end() && it->second == step)
                            if (float d = std::abs(from(b,0)-from(v,0)*1.02f); d < turn) { turn = d; best = b; }
                        at = best;
                    }
                    if (rim[e].empty() || rim[e].back().point != at) rim[e].push_back({at,upper});
                }
                for (auto& [v,step] : away) if (step < 5) lash[v] = from(v,1) > -0.0022f ? 1 : 0.35f;
            }
        }
        for (int v = 0; v < points; ++v) {
            lips[v] = std::max(group("upper_lip")[v],group("lower_lip")[v]);
            Part part = inside[v] > 0 ? Eye : outside[v] > 0 ? Cornea : mouth[0][v] > 0 || mouth[1][v] > 0 ? Teeth : tongue[v] > 0 ? Tongue : Skin;
            look[v].part = float(part);
            look[v].tooth = mouth[0][v];
            if (part == Eye) {
                // Angle from the middle of the pupil, as a share of the iris' 21.5 degrees.
                const float *o = &joints[left[v] > 0 ? 6 : 9], *p = &mean[size_t(v)*3];
                float x = p[0]-o[0], y = p[1]-o[1], w = p[2]-o[2], flat = std::hypot(x,y);
                float a = std::atan2(flat,w)/(21.5f*float(M_PI)/180);
                look[v].irisX = flat > 0 ? a*x/flat : 0;
                look[v].irisY = flat > 0 ? a*y/flat : 0;
            }
            bool inner = group("mouth_sock")[v] > 0 || group("eye_sockets")[v] > 0;
            fine[v] = part == Tongue || (part == Teeth && mouth[0][v] == 0) ? 0 : part == Teeth ? 10 : part == Eye ? 5 : lips[v] > 0 ? 60 : lash[v] > 0 ? 40
                      : inner ? 0.3f : orbit[0][v] > 0 || orbit[1][v] > 0 ? 12 : mean[size_t(v)*3+2] < 0.02f ? 0.6f : mean[size_t(v)*3+1] < 0.17f ? 0.5f : 2;
        }
        for (auto* m : {&lips,&lash}) for (int pass = 0; pass < 3; ++pass) {  // soft edges
            std::vector<float> sum(points), n(points);
            for (size_t i = 0; i < triangles.size(); ++i) {
                uint32_t a = triangles[i], b = triangles[i%3 == 2 ? i-2 : i+1];
                sum[a] += (*m)[b]; sum[b] += (*m)[a]; ++n[a]; ++n[b];
            }
            for (int v = 0; v < points; ++v) if (n[v] > 0) (*m)[v] = 0.5f*(*m)[v]+0.5f*sum[v]/n[v];
        }
        for (int v = 0; v < points; ++v) { look[v].lips = lips[v]; look[v].lash = int(look[v].part) == Teeth ? group("lower_teeth_and_gums")[v] : lash[v]; }
        for (int v = 0; v < points; ++v) ear.push_back(group("ears")[v] > 0.5f);
        settle(group("upper_lip"),group("lower_lip"),{group("left_infraorbital_region"),group("right_infraorbital_region")});
        if (!shirt.empty()) {
            for (int v = 0; v < points; ++v) if (int(look[v].part) == Skin) look[v].tooth = group("mouth_sock")[v];
            Array q = z.read("quads");
            enamel(q.as<uint32_t>(),q.bytes.size()/16);
            wear(Npz(shirt));
        }
    }

    // GNM's teeth and gums are a coarse cage, meant to be smoothed. Close the gaps between the teeth, then replace the
    // cage with its Catmull-Clark surface: every new point is a mix of old ones, so it moves the way they do.
    void enamel(const uint32_t* quads, size_t count) {
        using Mix = std::map<uint32_t,float>;
        struct Net { std::vector<Mix> at; std::vector<std::array<uint32_t,4>> face; } net;
        std::vector<int> id(size_t(points),-1);
        std::vector<uint32_t> old;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t* c = quads+i*4;
            if (int(look[c[0]].part) != Teeth) continue;
            std::array<uint32_t,4> f;
            for (size_t k = 0; k < 4; ++k) {
                if (id[c[k]] < 0) { id[c[k]] = int(old.size()); old.push_back(c[k]); net.at.push_back({{c[k],1.f}}); }
                f[k] = uint32_t(id[c[k]]);
            }
            net.face.push_back(f);
        }
        auto blend = [](Mix& to, const Mix& from, float w) { for (auto& [v,x] : from) to[v] += w*x; };
        // One round of smoothing, or with settle the place each point ends up after endless rounds
        auto smooth = [&](const Net& a, bool settle) {
            struct Edge { uint32_t id = 0; std::vector<uint32_t> face; };
            std::map<std::pair<uint32_t,uint32_t>,Edge> edges;
            std::vector<std::vector<uint32_t>> faces(a.at.size());
            for (uint32_t f = 0; f < a.face.size(); ++f) for (size_t k = 0; k < 4; ++k) {
                edges[std::minmax(a.face[f][k],a.face[f][(k+1)%4])].face.push_back(f);
                faces[a.face[f][k]].push_back(f);
            }
            std::vector<std::vector<uint32_t>> near(a.at.size()), border(a.at.size());
            for (auto& [e,x] : edges) {
                near[e.first].push_back(e.second); near[e.second].push_back(e.first);
                if (x.face.size() == 1) { border[e.first].push_back(e.second); border[e.second].push_back(e.first); }
            }
            Net b;
            b.at.resize(a.at.size());
            std::vector<Mix> middle(a.face.size());
            for (size_t f = 0; f < a.face.size(); ++f) for (uint32_t v : a.face[f]) blend(middle[f],a.at[v],0.25f);
            for (size_t v = 0; v < a.at.size(); ++v) {
                float n = float(near[v].size());
                if (border[v].size() == 2) {
                    blend(b.at[v],a.at[v],settle ? 4/6.f : 0.75f);
                    for (uint32_t o : border[v]) blend(b.at[v],a.at[o],settle ? 1/6.f : 0.125f);
                } else if (settle) {  // sum over faces of (4 middle - this point - its two neighbours) are the far corners
                    float all = 1/(n*(n+5));
                    blend(b.at[v],a.at[v],(n*n-n)*all);
                    for (uint32_t o : near[v]) blend(b.at[v],a.at[o],(4-2)*all);
                    for (uint32_t f : faces[v]) blend(b.at[v],middle[f],4*all);
                } else {
                    blend(b.at[v],a.at[v],(n-3)/n+1/n);
                    for (uint32_t o : near[v]) blend(b.at[v],a.at[o],1/(n*n));
                    for (uint32_t f : faces[v]) blend(b.at[v],middle[f],1/(n*n));
                }
            }
            if (settle) { b.face = a.face; return b; }
            for (auto& [e,x] : edges) {
                x.id = uint32_t(b.at.size());
                Mix m;
                bool in = x.face.size() == 2;
                blend(m,a.at[e.first],in ? 0.25f : 0.5f);
                blend(m,a.at[e.second],in ? 0.25f : 0.5f);
                if (in) for (uint32_t f : x.face) blend(m,middle[f],0.25f);
                b.at.push_back(std::move(m));
            }
            uint32_t first = uint32_t(b.at.size());
            for (auto& m : middle) b.at.push_back(std::move(m));
            for (uint32_t f = 0; f < a.face.size(); ++f) for (size_t k = 0; k < 4; ++k) {
                auto side = [&](size_t i) { return edges[std::minmax(a.face[f][i%4],a.face[f][(i+1)%4])].id; };
                b.face.push_back({a.face[f][k],side(k),first+f,side(k+3)});
            }
            return b;
        };
        Net fine_ = smooth(smooth(net,false),true);

        // Which tooth each point of the cage is on
        std::vector<int> tooth(old.size(),-1);
        int teeth = 0;
        {
            std::vector<std::vector<uint32_t>> near(old.size());
            for (auto& f : net.face) for (size_t k = 0; k < 4; ++k) { near[f[k]].push_back(f[(k+1)%4]); near[f[(k+1)%4]].push_back(f[k]); }
            for (uint32_t s = 0; s < old.size(); ++s) if (tooth[s] < 0 && look[old[s]].tooth > 0.5f) {
                std::vector<uint32_t> todo{s};
                tooth[s] = teeth;
                while (!todo.empty()) {
                    uint32_t v = todo.back();
                    todo.pop_back();
                    for (uint32_t o : near[v]) if (tooth[o] < 0 && look[old[o]].tooth > 0.5f) { tooth[o] = teeth; todo.push_back(o); }
                }
                ++teeth;
            }
        }
        struct Tooth { double c[3] = {}, along[2] = {}, lo = 1e9, hi = -1e9, bottom = 1e9, top = -1e9; int n = 0; bool lower = false; float wide[2] = {1,1}; };
        std::vector<Tooth> each{size_t(teeth)};
        auto P = [&](uint32_t v) { return &mean[size_t(v)*3]; };
        for (size_t i = 0; i < old.size(); ++i) if (tooth[i] >= 0) {
            Tooth& t = each[size_t(tooth[i])];
            for (int k = 0; k < 3; ++k) t.c[k] += P(old[i])[k];
            t.bottom = std::min(t.bottom,double(P(old[i])[1]));
            t.top = std::max(t.top,double(P(old[i])[1]));
            t.lower = look[old[i]].lash > 0.5f;
            ++t.n;
        }
        std::vector<int> row[2];
        for (int i = 0; i < teeth; ++i) { for (double& c : each[size_t(i)].c) c /= each[size_t(i)].n; row[each[size_t(i)].lower].push_back(i); }
        for (auto& r : row) {
            double back = 1e9;
            for (int i : r) back = std::min(back,each[size_t(i)].c[2]);
            auto turn = [&](int i) { return std::atan2(each[size_t(i)].c[0],each[size_t(i)].c[2]-back+0.004); };
            std::sort(r.begin(),r.end(),[&](int a, int b) { return turn(a) < turn(b); });
            for (size_t k = 0; k < r.size(); ++k) {  // along the row, from one neighbour to the other
                auto &a = each[size_t(r[k ? k-1 : 0])], &b = each[size_t(r[std::min(k+1,r.size()-1)])], &t = each[size_t(r[k])];
                double x = b.c[0]-a.c[0], z = b.c[2]-a.c[2], l = std::hypot(x,z);
                t.along[0] = x/l; t.along[1] = z/l;
            }
        }
        auto across = [&](const Tooth& t, const double* p) { return (p[0]-t.c[0])*t.along[0]+(p[2]-t.c[2])*t.along[1]; };
        std::vector<int> on(fine_.at.size(),-1);
        for (size_t i = 0; i < on.size(); ++i) {
            float most = 0;
            for (auto& [v,w] : fine_.at[i]) if (tooth[size_t(id[v])] >= 0 && w > most) { most = w; on[i] = tooth[size_t(id[v])]; }
        }
        for (int pass = 0; pass < 3; ++pass) {  // widen each tooth until it touches the next
            std::vector<std::vector<std::array<double,3>>> skin(each.size());
            for (size_t i = 0; i < on.size(); ++i) if (on[i] >= 0) {
                std::array<double,3> p{};
                for (auto& [v,w] : fine_.at[i]) for (size_t k = 0; k < 3; ++k) p[k] += double(w)*P(v)[k];
                skin[size_t(on[i])].push_back(p);
            }
            for (size_t k = 0; k < each.size(); ++k) {
                Tooth& t = each[k];
                t.lo = 1e9; t.hi = -1e9; t.wide[0] = t.wide[1] = 1;
                for (auto& p : skin[k]) { t.lo = std::min(t.lo,across(t,p.data())); t.hi = std::max(t.hi,across(t,p.data())); }
            }
            for (auto& r : row) for (size_t k = 0; k+1 < r.size(); ++k) {
                Tooth &a = each[size_t(r[k])], &b = each[size_t(r[k+1])];
                double x = b.c[0]-a.c[0], z = b.c[2]-a.c[2], l = std::hypot(x,z), ends = -1e9, starts = 1e9;
                for (auto& p : skin[size_t(r[k])]) ends = std::max(ends,(p[0]*x+p[2]*z)/l);
                for (auto& p : skin[size_t(r[k+1])]) starts = std::min(starts,(p[0]*x+p[2]*z)/l);
                double gap = starts-ends;
                if (gap < -0.00015 || gap > 0.002) continue;
                float half = float(gap/2+0.00008);
                a.wide[1] = 1+half/float(a.hi);
                b.wide[0] = 1-half/float(b.lo);
            }
            for (size_t i = 0; i < old.size(); ++i) if (tooth[i] >= 0) {
                Tooth& t = each[size_t(tooth[i])];
                double p[3] = {P(old[i])[0],P(old[i])[1],P(old[i])[2]}, u = across(t,p), more = u*(t.wide[u > 0]-1);
                P(old[i])[0] += float(more*t.along[0]);
                P(old[i])[2] += float(more*t.along[1]);
            }
        }

        // Real teeth touch along most of their height, not at one point: fill what is left between them, level by level
        for (int pass = 0; pass < 6; ++pass) {
            constexpr size_t Levels = 12;
            std::vector<std::vector<std::array<double,3>>> skin(each.size());
            for (size_t i = 0; i < on.size(); ++i) if (on[i] >= 0) {
                std::array<double,3> p{};
                for (auto& [v,w] : fine_.at[i]) for (size_t k = 0; k < 3; ++k) p[k] += double(w)*P(v)[k];
                skin[size_t(on[i])].push_back(p);
            }
            std::vector<std::array<double,2>> move(old.size(),{0,0});
            for (auto& r : row) for (size_t k = 0; k+1 < r.size(); ++k) {
                size_t ia = size_t(r[k]), ib = size_t(r[k+1]);
                Tooth &a = each[ia], &b = each[ib];
                double x = b.c[0]-a.c[0], z = b.c[2]-a.c[2], l = std::hypot(x,z), low = std::max(a.bottom,b.bottom), high = std::min(a.top,b.top);
                x /= l; z /= l;
                std::array<double,Levels> ends, starts, gap;
                ends.fill(-1e9); starts.fill(1e9);
                auto level = [&](double y) { return std::clamp((y-low)/(high-low)*double(Levels),0.,double(Levels)-1e-6); };
                for (auto& p : skin[ia]) { double& e = ends[size_t(level(p[1]))]; e = std::max(e,p[0]*x+p[2]*z); }
                for (auto& p : skin[ib]) { double& s = starts[size_t(level(p[1]))]; s = std::min(s,p[0]*x+p[2]*z); }
                for (size_t i = 0; i < Levels; ++i) gap[i] = ends[i] > -1 && starts[i] < 1 ? std::clamp(starts[i]-ends[i]+0.0001,0.,0.004) : 0;
                for (size_t i = 0; i < old.size(); ++i) if (tooth[i] == int(ia) || tooth[i] == int(ib)) {
                    bool first = tooth[i] == int(ia);
                    Tooth& t = first ? a : b;
                    const float* p = P(old[i]);
                    double q[3] = {p[0],p[1],p[2]}, u = across(t,q)/(first ? t.hi : t.lo);  // 0 in its middle, 1 at the side they share
                    if (u <= 0) continue;
                    double at = level(p[1])-0.5, f = std::floor(at), g = std::lerp(gap[size_t(std::max(f,0.))],gap[size_t(std::min(f+1,double(Levels-1)))],at-f);
                    double down = t.lower ? (p[1]-t.bottom)/(t.top-t.bottom) : (t.top-p[1])/(t.top-t.bottom);  // neck to edge
                    auto ease = [](double lo, double hi, double v) { v = std::clamp((v-lo)/(hi-lo),0.,1.); return v*v*(3-2*v); };
                    double want = std::lerp(0.55,1.0,ease(0.10,0.42,down))*std::lerp(1.0,0.35,ease(0.78,1.0,down))*ease(0.15,0.75,u);
                    double by = (first ? 0.5 : -0.5)*g*want*0.6;
                    move[i][0] += by*x;
                    move[i][1] += by*z;
                }
            }
            for (size_t i = 0; i < old.size(); ++i) { P(old[i])[0] += float(move[i][0]); P(old[i])[2] += float(move[i][1]); }
        }
        for (size_t k = 0; k < each.size(); ++k) each[k].wide[0] = each[k].wide[1] = 1, each[k].lo = 1e9, each[k].hi = -1e9;
        for (size_t i = 0; i < on.size(); ++i) if (on[i] >= 0) {
            double p[3] = {};
            for (auto& [v,w] : fine_.at[i]) for (size_t k = 0; k < 3; ++k) p[k] += double(w)*P(v)[k];
            Tooth& t = each[size_t(on[i])];
            t.lo = std::min(t.lo,across(t,p)); t.hi = std::max(t.hi,across(t,p));
        }

        size_t n = fine_.at.size(), I = size_t(identity)*3, from = identityBasis.size(), G = size_t(regions);
        uint32_t head = uint32_t(points);
        identityBasis.resize(from+n*I,0.f);
        std::vector<int32_t> added(n*G*3,0);
        for (size_t i = 0; i < n; ++i) {
            float p[3] = {}, w4[Joints] = {}, enamel_ = 0, lower = 0;
            for (auto& [v,w] : fine_.at[i]) {
                for (int k = 0; k < 3; ++k) p[k] += w*P(v)[k];
                for (size_t j = 0; j < Joints; ++j) w4[j] += w*weights[size_t(v)*Joints+j];
                enamel_ += w*look[v].tooth;
                lower += w*look[v].lash;
                for (size_t k = 0; k < I; ++k) identityBasis[from+i*I+k] += w*identityBasis[size_t(v)*I+k];
            }
            for (size_t r = 0; r < G; ++r) {
                int32_t* row_ = &added[(i*G+r)*3];
                for (auto& [v,w] : fine_.at[i]) {
                    const int32_t* source = &rows[(size_t(v)*G+r)*3];
                    if (!source[2]) continue;
                    if (!row_[2]) { row_[0] = int32_t(expressionBasis.size()/3); row_[1] = source[1]; row_[2] = source[2]; expressionBasis.resize(expressionBasis.size()+size_t(source[2])*3,0.f); }
                    for (size_t k = 0; k < size_t(source[2])*3; ++k) expressionBasis[size_t(row_[0])*3+k] += w*expressionBasis[size_t(source[0])*3+k];
                }
            }
            mean.insert(mean.end(),p,p+3);
            weights.insert(weights.end(),w4,w4+Joints);
            Look l{0,lower,enamel_,float(Teeth),0,0};
            if (on[i] >= 0) {  // for teeth: lips is luck, iris how far down the tooth and across it
                const Tooth& t = each[size_t(on[i])];
                double q[3] = {p[0],p[1],p[2]}, u = across(t,q);
                l.lips = std::fmod(0.37f+0.618f*float(on[i]),1.f);
                l.irisX = float(std::clamp((t.lower ? p[1]-t.bottom : t.top-p[1])/(t.top-t.bottom),0.,1.));
                l.irisY = float(std::clamp(u > 0 ? u/(t.hi*t.wide[1]) : -u/(t.lo*t.wide[0]),-1.,1.));
            }
            look.push_back(l);
            bool seen = false;  // from far away, only the front of the teeth that a smile shows
            if (on[i] >= 0 && enamel_ > 0) {
                const Tooth& t = each[size_t(on[i])];
                double front = -1e9;
                for (int o : row[t.lower]) front = std::max(front,each[size_t(o)].c[2]);
                seen = front-t.c[2] < 0.022 && (p[2]-t.c[2])*t.along[0]-(p[0]-t.c[0])*t.along[1] > -0.0010;
            }
            fine.push_back(seen ? 10.f : 0.f);
            uv.insert(uv.end(),{0,0});
            ear.push_back(0);
        }
        rows.insert(rows.end(),added.begin(),added.end());
        points += int(n);
        std::vector<uint32_t> rest_;
        for (size_t i = 0; i < triangles.size(); i += 3) if (int(look[triangles[i]].part) != Teeth) rest_.insert(rest_.end(),&triangles[i],&triangles[i]+3);
        // Nobody can see the back of the upper teeth, or gums well away from a tooth
        std::vector<uint8_t> hidden(n,0);
        for (size_t i = 0; i < n; ++i) {
            const float* p = &mean[(size_t(head)+i)*3];
            bool lower = look[size_t(head)+i].lash > 0.5f;
            const Tooth* t = nullptr;
            double close = 1e9;
            for (int o : row[lower]) if (double d = std::hypot(p[0]-each[size_t(o)].c[0],p[2]-each[size_t(o)].c[2]); d < close) { close = d; t = &each[size_t(o)]; }
            if (!t) continue;
            double out = (p[2]-t->c[2])*t->along[0]-(p[0]-t->c[0])*t->along[1];
            hidden[i] = (!lower && out < -0.0015) || p[1] > t->top+0.005 || p[1] < t->bottom-0.005;
        }
        for (auto& f : fine_.face) if (!(hidden[f[0]] && hidden[f[1]] && hidden[f[2]] && hidden[f[3]]))
            rest_.insert(rest_.end(),{head+f[0],head+f[1],head+f[2],head+f[0],head+f[2],head+f[3]});
        triangles = std::move(rest_);
    }

    // How far expression shape k moves point v
    const float* moves(int v, int region, int k) const {
        const int32_t* row = &rows[(size_t(v)*size_t(regions)+size_t(region))*3];
        return row[2] ? &expressionBasis[size_t(row[0]+k)*3] : nullptr;
    }

    void settle(const float* upper, const float* lower, std::array<const float*,2> under) {
        int region = 0;
        for (auto& [name,r] : range) if (name == "lower_face_region") rest.first = r.first, rest.count = r.second;
        while (rows.size() && region < regions) {  // which column that is
            bool it = false;
            for (int v = 0; v < points && !it; ++v) { const int32_t* row = &rows[(size_t(v)*size_t(regions)+size_t(region))*3]; it = row[2] && row[1] == rest.first; }
            if (it) break;
            ++region;
        }
        std::vector<std::pair<int,int>> touch;
        for (int u = 0; u < points; ++u) if (upper[u] > 0) {
            int near = -1;
            float best = 0.0016f*0.0016f;
            for (int l = 0; l < points; ++l) if (lower[l] > 0) {
                float x = mean[size_t(u)*3]-mean[size_t(l)*3], y = mean[size_t(u)*3+1]-mean[size_t(l)*3+1], w = mean[size_t(u)*3+2]-mean[size_t(l)*3+2], d = x*x+y*y+w*w;
                if (d < best) { best = d; near = l; }
            }
            if (near >= 0) touch.push_back({u,near});
        }
        // Least squares: the smallest change of expression that brings the pairs back together
        size_t N = size_t(rest.count), R = touch.size()*3, I = size_t(identity);
        std::vector<double> A(R*N), B(R*I), S(N*N), X(N*(N+I));
        for (size_t t = 0; t < touch.size(); ++t) for (size_t c = 0; c < 3; ++c) {
            auto [u,l] = touch[t];
            for (size_t k = 0; k < N; ++k) {
                const float *a = moves(u,region,int(k)), *b = moves(l,region,int(k));
                A[(t*3+c)*N+k] = double(a ? a[c] : 0)-double(b ? b[c] : 0);
            }
            for (size_t k = 0; k < I; ++k) B[(t*3+c)*I+k] = double(identityBasis[(size_t(u)*I+k)*3+c])-double(identityBasis[(size_t(l)*I+k)*3+c]);
        }
        double most = 0;
        for (size_t i = 0; i < N; ++i) for (size_t j = 0; j < N; ++j) { double s = 0; for (size_t r = 0; r < R; ++r) s += A[r*N+i]*A[r*N+j]; S[i*N+j] = X[i*(N+I)+j] = s; most = std::max(most,s); }
        for (size_t i = 0; i < N; ++i) for (size_t j = 0; j < I; ++j) for (size_t r = 0; r < R; ++r) X[i*(N+I)+N+j] += A[r*N+i]*B[r*I+j];
        // ... that leaves the corners of the mouth and the cheeks where they are, or a smile would go too
        std::vector<int> stay;
        for (int v = 0; v < points; ++v) {
            const float* q = &mean[size_t(v)*3];
            if (int(look[size_t(v)].part) == Skin && std::abs(q[0]) > 0.021f && std::abs(q[0]) < 0.055f && q[1] > 0.224f && q[1] < 0.275f && q[2] > 0.06f && moves(v,region,0)) stay.push_back(v);
        }
        double hold = 0.6*double(touch.size())/double(std::max(stay.size(),size_t(1)));
        for (int v : stay) for (size_t i = 0; i < N; ++i) {
            const float* a = moves(v,region,int(i));
            for (size_t j = 0; j < N; ++j) { const float* b = moves(v,region,int(j)); S[i*N+j] += hold*(double(a[0])*b[0]+double(a[1])*b[1]+double(a[2])*b[2]); }
        }
        for (size_t i = 0; i < N; ++i) S[i*N+i] += most*3e-5;
        for (size_t p = 0; p < N; ++p) {  // Gauss and Jordan; S is positive definite
            double d = 1/S[p*N+p];
            for (size_t j = 0; j < N; ++j) S[p*N+j] *= d;
            for (size_t j = 0; j < N+I; ++j) X[p*(N+I)+j] *= d;
            for (size_t i = 0; i < N; ++i) if (double f = i == p ? 0 : S[i*N+p]) {
                for (size_t j = 0; j < N; ++j) S[i*N+j] -= f*S[p*N+j];
                for (size_t j = 0; j < N+I; ++j) X[i*(N+I)+j] -= f*X[p*(N+I)+j];
            }
        }
        rest.sealed.resize(N*N);
        rest.close.resize(N*I);
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) rest.sealed[i*N+j] = float((i == j)-X[i*(N+I)+j]);
            for (size_t j = 0; j < I; ++j) rest.close[i*I+j] = float(-X[i*(N+I)+N+j]);
        }
        {
            constexpr int Rows = 7;
            const float where[Rows][5] = {{0.150f,-0.1f,0.06f,1,0},{0.165f,-0.1f,0.06f,1,0},{0.180f,-0.1f,0.06f,1,0},{0.215f,0,0.13f,0.25f,0.5f},{0.235f,0,0.13f,0.25f,0.5f},{0.265f,0.02f,0.13f,0.10f,0.15f},{0.330f,-0.05f,0.1f,0,0}};
            constexpr size_t Head = 170;  // the shapes after these are eyes and teeth
            std::vector<double> W(Rows*Head,0);
            for (size_t r = 0; r < Rows; ++r) for (float side : {1.f,-1.f}) {
                std::vector<std::pair<float,int>> far;
                for (int v = 0; v < points; ++v) if (const float* q = &mean[size_t(v)*3]; int(look[size_t(v)].part) == Skin && std::abs(q[1]-where[r][0]) < 0.004f && q[2] > where[r][1] && q[2] < where[r][2]) far.push_back({-side*q[0],v});
                std::sort(far.begin(),far.end());
                for (size_t i = 0; i < std::min(far.size(),size_t(6)); ++i) for (size_t k = 0; k < Head; ++k) W[r*Head+k] += side*identityBasis[(size_t(far[i].second)*I+k)*3]/6;
            }
            for (auto [out,column] : {std::pair{&rest.slim,3},std::pair{&rest.jaw,4}}) {
            double M[Rows][Rows+1];
            for (size_t a = 0; a < Rows; ++a) { for (size_t b = 0; b < Rows; ++b) { M[a][b] = a == b ? 1e-9 : 0; for (size_t k = 0; k < Head; ++k) M[a][b] += W[a*Head+k]*W[b*Head+k]; } M[a][Rows] = -0.01*where[a][column]; }
            for (size_t p = 0; p < Rows; ++p) for (size_t a = 0; a < Rows; ++a) if (a != p) { double f = M[a][p]/M[p][p]; for (size_t b = 0; b <= Rows; ++b) M[a][b] -= f*M[p][b]; }
            out->assign(I,0);
            for (size_t k = 0; k < Head; ++k) for (size_t a = 0; a < Rows; ++a) (*out)[k] += float(W[a*Head+k]*M[a][Rows]/M[a][a]);
            }
        }
        {   // Google's smiles lift the middle of the lip as far as its corners. The smallest change that makes them curve:
            // corners out and up, cheeks with them, and the teeth in view.
            struct Goal { std::vector<int> at; size_t axis; double by, weight; };
            std::vector<Goal> goals;
            std::vector<int> corner[2], cheek[2], middle, below;
            for (int v = 0; v < points; ++v) {
                float x = mean[size_t(v)*3];
                bool lip = upper[v] > 0.5f || lower[v] > 0.5f;
                if (lip && std::abs(x) > 0.0225f) corner[x < 0].push_back(v);
                if (upper[v] > 0.5f && std::abs(x) < 0.004f) middle.push_back(v);
                if (lower[v] > 0.5f && std::abs(x) < 0.004f) below.push_back(v);
                if (under[0][v] > 0.5f || under[1][v] > 0.5f) cheek[x < 0].push_back(v);
            }
            for (int side = 0; side < 2; ++side) {
                goals.push_back({corner[side],0,side ? -0.0035 : 0.0035,1});
                goals.push_back({corner[side],1,0.0035,1});
                goals.push_back({corner[side],2,-0.0010,0.5});
                goals.push_back({cheek[side],1,0.0012,1});
                goals.push_back({cheek[side],2,0.0008,0.5});
            }
            goals.push_back({middle,1,-0.0006,1});
            goals.push_back({below,1,-0.0006,1});
            size_t G = goals.size();
            std::vector<double> W(G*N,0), M(G*(G+1),0);
            for (size_t g = 0; g < G; ++g) for (int v : goals[g].at) for (size_t k = 0; k < N; ++k)
                if (const float* a = moves(v,region,int(k))) W[g*N+k] += goals[g].weight*double(a[goals[g].axis])/double(goals[g].at.size());
            for (size_t a = 0; a < G; ++a) {
                for (size_t b = 0; b < G; ++b) { M[a*(G+1)+b] = a == b ? 3e-6 : 0; for (size_t k = 0; k < N; ++k) M[a*(G+1)+b] += W[a*N+k]*W[b*N+k]; }
                M[a*(G+1)+G] = goals[a].weight*goals[a].by;
            }
            for (size_t p = 0; p < G; ++p) for (size_t a = 0; a < G; ++a) if (a != p) { double f = M[a*(G+1)+p]/M[p*(G+1)+p]; for (size_t b = 0; b <= G; ++b) M[a*(G+1)+b] -= f*M[p*(G+1)+b]; }
            rest.beam.assign(N,0);
            for (size_t k = 0; k < N; ++k) for (size_t a = 0; a < G; ++a) rest.beam[k] += float(W[a*N+k]*M[a*(G+1)+G]/M[a*(G+1)+a]);
        }
        rest.pinch.assign(size_t(expression),0);
        for (int e = 0; e < 2; ++e) {  // the lower lid's edge, straight below the pupil, rises when a smile is meant
            const float* o = &joints[size_t(6+e*3)];
            float best = 9, all = 0;
            int at = -1;
            for (int v = 0; v < points; ++v) if (int(look[size_t(v)].part) == Skin) {
                float x = mean[size_t(v)*3]-o[0], y = mean[size_t(v)*3+1]-o[1], w = mean[size_t(v)*3+2]-o[2], r = std::sqrt(x*x+y*y+w*w);
                if (y < 0 && std::abs(x) < 0.0016f && r < 0.021f && w > 0.004f && std::acos(w/r) < best) { best = std::acos(w/r); at = v; }
            }
            if (at < 0) continue;
            std::vector<float> lift(size_t(expression),0.f);
            for (int r = 0; r < regions; ++r) if (const int32_t* row = &rows[(size_t(at)*size_t(regions)+size_t(r))*3]; r != region && row[2])
                for (int k = 0; k < row[2]; ++k) { float up = moves(at,r,k)[1]; lift[size_t(row[1]+k)] = up; all += up*up; }
            for (size_t k = 0; k < lift.size(); ++k) rest.pinch[k] += lift[k]/std::max(all,1e-12f);
        }
        for (int e = 0; e < 2; ++e) {  // the upper lid's edge, straight above the pupil
            const float* o = &joints[size_t(6+e*3)];
            float best = 9;
            auto& lid = rest.lid[e];
            for (int v = 0; v < points; ++v) if (int(look[size_t(v)].part) == Skin) {
                float x = mean[size_t(v)*3]-o[0], y = mean[size_t(v)*3+1]-o[1], w = mean[size_t(v)*3+2]-o[2], r = std::sqrt(x*x+y*y+w*w);
                if (y > 0 && std::abs(x) < 0.0016f && r < 0.021f && w > 0.004f && std::acos(w/r) < best) { best = std::acos(w/r); lid.point = v; lid.at = y; }
            }
            for (size_t k = 0; k < I; ++k) lid.who.push_back(identityBasis[(size_t(lid.point)*I+k)*3+1]-jointIdentity[k*Joints*3+size_t(6+e*3)+1]);
            lid.lift.assign(size_t(expression),0);
            float all = 0;
            for (int r = 0; r < regions; ++r) if (const int32_t* row = &rows[(size_t(lid.point)*size_t(regions)+size_t(r))*3]; r != region && row[2])
                for (int k = 0; k < row[2]; ++k) { float up = moves(lid.point,r,k)[1]; lid.lift[size_t(row[1]+k)] = up; all += up*up; }
            for (float& x : lid.lift) x /= std::max(all,1e-12f);
        }
    }

    // The expression that this person wears at rest. open: how far the upper lids are above the pupils
    void ease(float* who, float* mood, float open) const {
        size_t N = size_t(rest.count), I = size_t(identity);
        std::fill_n(mood,expression,0.f);
        for (size_t i = 0; i < N; ++i) for (size_t j = 0; j < I; ++j) mood[size_t(rest.first)+i] += rest.close[i*I+j]*who[j];
        for (auto& lid : rest.lid) {
            float at = lid.at;
            for (size_t j = 0; j < I; ++j) at += lid.who[j]*who[j];
            for (size_t k = 0; k < size_t(expression); ++k) mood[k] += lid.lift[k]*(open-at);
        }
    }
    void squint(float* mood, float by) const {  // lowers both upper lids, in metres
        for (auto& lid : rest.lid) for (size_t k = 0; k < size_t(expression); ++k) mood[k] -= lid.lift[k]*by;
    }
    void beam(float* mood, float much) const {  // curves a smile: corners, cheeks and lower lids up
        for (size_t k = 0; k < rest.beam.size(); ++k) mood[size_t(rest.first)+k] += much*rest.beam[k];
        for (size_t k = 0; k < rest.pinch.size(); ++k) mood[k] += much*0.0018f*rest.pinch[k];
    }
    void seal(float* mood) const {  // the nearest expression with closed lips
        size_t N = size_t(rest.count);
        std::vector<float> was(mood+rest.first,mood+rest.first+rest.count);
        for (size_t i = 0; i < N; ++i) { float x = 0; for (size_t j = 0; j < N; ++j) x += rest.sealed[i*N+j]*was[j]; mood[size_t(rest.first)+i] = x; }
    }

    void wear(const Npz& z) {
        Array p = z.read("p"), t = z.read("t"), near = z.read("near"), band = z.read("band");
        if (p.type != "<f4" || t.type != "<i4" || near.type != "<i4" || band.type != "<f4") throw std::runtime_error("the shirt has an unexpected type");
        size_t n = p.shape[0], head = size_t(points), I = size_t(identity)*3;
        for (size_t i = 0; i < t.bytes.size()/4; ++i) if (t.as<uint32_t>()[i] >= n) throw std::runtime_error("the shirt is damaged");
        mean.insert(mean.end(),p.as<float>(),p.as<float>()+n*3);
        for (size_t i = 0; i < t.bytes.size()/4; ++i) triangles.push_back(uint32_t(head)+t.as<uint32_t>()[i]);
        for (size_t i = 0; i < n; ++i) {  // cloth follows the nearest point of the neck
            size_t v = near.as<uint32_t>()[i];
            if (v >= head) throw std::runtime_error("the shirt is damaged");
            weights.insert(weights.end(),{weights[v*Joints],weights[v*Joints+1],weights[v*Joints+2],weights[v*Joints+3]});
            look.push_back({band.as<float>()[i],0,0,float(Cloth),0,0});
        }
        size_t from = identityBasis.size();
        identityBasis.resize(from+n*I);
        for (size_t i = 0; i < n; ++i) std::copy_n(&identityBasis[near.as<uint32_t>()[i]*I],I,&identityBasis[from+i*I]);
        rows.resize(rows.size()+n*size_t(regions)*3,0);
        uv.resize(uv.size()+n*2,0);
        fine.resize(fine.size()+n,0.25f);
        ear.resize(ear.size()+n,0);
        points += int(n);
        // Skin well below the collar is never seen, and must not poke through
        auto under = [&](uint32_t v) {
            const float* q = &mean[size_t(v)*3];
            float line = 0.137f-0.36f*std::clamp(q[2],-0.07f,0.09f);  // as the shirt was cut
            return v < head && int(look[v].part) == Skin && q[1] < line-0.012f;
        };
        std::vector<uint32_t> seen;
        for (size_t i = 0; i < triangles.size(); i += 3) if (!(under(triangles[i]) && under(triangles[i+1]) && under(triangles[i+2]))) seen.insert(seen.end(),&triangles[i],&triangles[i]+3);
        triangles = std::move(seen);
    }

    // Joint positions of one person.
    void place(const float* who, float* out) const {
        std::copy(joints.begin(),joints.end(),out);
        for (int k = 0; k < identity; ++k) for (int c = 0; c < Joints*3; ++c) out[c] += who[k]*jointIdentity[size_t(k)*Joints*3+c];
    }

    Mesh finish(std::vector<uint32_t> tri) const {
        Mesh m;
        std::vector<int> at(points,-1);
        std::vector<uint32_t> clear;
        for (size_t i = 0; i < tri.size(); i += 3) {
            auto& to = int(look[tri[i]].part) == Cornea ? clear : m.corners;
            to.insert(to.end(),{tri[i],tri[i+1],tri[i+2]});
        }
        m.solid = uint32_t(m.corners.size());
        m.corners.insert(m.corners.end(),clear.begin(),clear.end());
        for (auto& c : m.corners) {
            if (at[c] < 0) { at[c] = int(m.keep.size()); m.keep.push_back(c); }
            c = uint32_t(at[c]);
        }
        return m;
    }
    Mesh full() const { return finish(triangles); }

    // Fewer triangles over the model's own points, for faces far away: collapse the edge that bends the surface
    // least (Garland and Heckbert's quadrics) until enough are gone.
    Mesh coarse(size_t want) const {
        struct Quadric { double m[10] = {}; };
        auto add = [](Quadric& q, const double* n, double d, double w) {
            double v[4] = {n[0],n[1],n[2],d};
            for (int i = 0, k = 0; i < 4; ++i) for (int j = i; j < 4; ++j) q.m[k++] += w*v[i]*v[j];
        };
        std::vector<uint32_t> tri;
        for (size_t t = 0; t < triangles.size(); t += 3) if (fine[triangles[t]] > 0 && fine[triangles[t+1]] > 0 && fine[triangles[t+2]] > 0)
            tri.insert(tri.end(),&triangles[t],&triangles[t]+3);
        std::vector<Quadric> q(points);
        std::vector<std::set<uint32_t>> uses(points);
        auto P = [&](uint32_t v) { return &mean[size_t(v)*3]; };
        auto normal = [&](const float* a, const float* b, const float* c, double* n) {
            double u[3], w[3];
            for (int k = 0; k < 3; ++k) { u[k] = b[k]-a[k]; w[k] = c[k]-a[k]; }
            for (int k = 0; k < 3; ++k) n[k] = u[(k+1)%3]*w[(k+2)%3]-u[(k+2)%3]*w[(k+1)%3];
            double l = std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            for (int k = 0; k < 3; ++k) n[k] /= std::max(l,1e-15);
            return l;
        };
        std::map<std::pair<uint32_t,uint32_t>,int> edge;
        for (uint32_t t = 0; t < tri.size()/3; ++t) {
            const uint32_t* c = &tri[t*3];
            double n[3], area = normal(P(c[0]),P(c[1]),P(c[2]),n), d = -(n[0]*P(c[0])[0]+n[1]*P(c[0])[1]+n[2]*P(c[0])[2]);
            for (int k = 0; k < 3; ++k) {
                add(q[c[k]],n,d,area*fine[c[k]]);
                uses[c[k]].insert(t);
                ++edge[std::minmax(c[k],c[(k+1)%3])];
            }
        }
        std::vector<uint8_t> rim(points,0);
        for (auto& [e,n] : edge) if (n == 1 && int(look[e.first].part) != Teeth) rim[e.first] = rim[e.second] = 1;
        for (size_t t = 0; t < tri.size(); t += 3) if (int(look[tri[t]].part) == Teeth) for (size_t k = 0; k < 3; ++k) {
            uint32_t a = tri[t+k], b = tri[t+(k+1)%3];  // the outline of a tooth may lose points, but should keep its shape
            if (edge[std::minmax(a,b)] != 1) continue;
            double n[3], w[3], l = 0;
            normal(P(tri[t]),P(tri[t+1]),P(tri[t+2]),n);
            for (size_t c = 0; c < 3; ++c) { size_t i = (c+1)%3, j = (c+2)%3; w[c] = double(P(b)[i]-P(a)[i])*n[j]-double(P(b)[j]-P(a)[j])*n[i]; l += w[c]*w[c]; }
            for (double& x : w) x /= std::sqrt(std::max(l,1e-30));
            double d = -(w[0]*P(a)[0]+w[1]*P(a)[1]+w[2]*P(a)[2]);
            add(q[a],w,d,12*l*fine[a]);
            add(q[b],w,d,12*l*fine[b]);
        }
        struct Move { double cost; uint32_t from, to; uint32_t stamp; bool operator<(const Move& o) const { return cost > o.cost; } };
        std::priority_queue<Move> heap;
        std::vector<uint32_t> stamp(points,0);
        auto offer = [&](uint32_t a, uint32_t b) {
            if (rim[a]) return;
            Quadric s = q[a];
            for (int k = 0; k < 10; ++k) s.m[k] += q[b].m[k];
            double v[4] = {P(b)[0],P(b)[1],P(b)[2],1}, cost = 0;
            for (int i = 0, k = 0; i < 4; ++i) for (int j = i; j < 4; ++j) cost += s.m[k++]*v[i]*v[j]*(i == j ? 1 : 2);
            double far = 0;
            for (int k = 0; k < 3; ++k) far += (P(a)[k]-P(b)[k])*(P(a)[k]-P(b)[k]);
            heap.push({cost+1e-9*far,a,b,stamp[a]+stamp[b]});
        };
        for (auto& [e,n] : edge) { offer(e.first,e.second); offer(e.second,e.first); }
        size_t left = tri.size()/3;
        std::vector<uint8_t> dead(tri.size()/3,0);
        while (left > want && !heap.empty()) {
            Move m = heap.top();
            heap.pop();
            if (m.stamp != stamp[m.from]+stamp[m.to] || uses[m.from].empty() || uses[m.to].empty()) continue;
            std::set<uint32_t> near, shared;
            for (uint32_t t : uses[m.from]) near.insert(&tri[t*3],&tri[t*3]+3);
            for (uint32_t t : uses[m.to]) for (int k = 0; k < 3; ++k) if (near.count(tri[t*3+k])) shared.insert(tri[t*3+k]);
            if (shared.size() > 4) continue;  // would pinch the surface
            bool flips = false;
            for (uint32_t t : uses[m.from]) {
                uint32_t c[3] = {tri[t*3],tri[t*3+1],tri[t*3+2]};
                if (c[0] == m.to || c[1] == m.to || c[2] == m.to) continue;
                double before[3], after[3];
                normal(P(c[0]),P(c[1]),P(c[2]),before);
                for (auto& x : c) if (x == m.from) x = m.to;
                double area = normal(P(c[0]),P(c[1]),P(c[2]),after);
                flips = flips || area < 1e-12 || before[0]*after[0]+before[1]*after[1]+before[2]*after[2] < 0.5;
            }
            if (flips) continue;
            for (uint32_t t : std::vector<uint32_t>(uses[m.from].begin(),uses[m.from].end())) {
                uint32_t* c = &tri[t*3];
                if (c[0] == m.to || c[1] == m.to || c[2] == m.to) {
                    for (int k = 0; k < 3; ++k) uses[c[k]].erase(t);
                    dead[t] = 1;
                    --left;
                } else {
                    for (int k = 0; k < 3; ++k) if (c[k] == m.from) c[k] = m.to;
                    uses[m.to].insert(t);
                }
            }
            uses[m.from].clear();
            for (int k = 0; k < 10; ++k) q[m.to].m[k] += q[m.from].m[k];
            ++stamp[m.to];
            std::set<uint32_t> around;
            for (uint32_t t : uses[m.to]) around.insert(&tri[t*3],&tri[t*3]+3);
            for (uint32_t v : around) if (v != m.to) { offer(v,m.to); offer(m.to,v); }
        }
        std::vector<uint32_t> out;
        for (size_t t = 0; t < dead.size(); ++t) if (!dead[t]) out.insert(out.end(),&tri[t*3],&tri[t*3]+3);
        return finish(out);
    }
};

// Google's small networks that turn a label and some noise into a believable person or expression.
struct Decoder {
    int noise = 0, labels = 0, out = 0;
    std::vector<Array> kernel, bias;
    explicit Decoder(const std::string& path) {
        Npz z(path);
        noise = z.read("latent_dim").as<int32_t>()[0];
        labels = z.read("condition_dim").as<int32_t>()[0];
        for (size_t i = 0; i < z.read("activations").shape[0]; ++i) {
            kernel.push_back(z.read("kernel_"+std::to_string(i)));
            bias.push_back(z.read("bias_"+std::to_string(i)));
        }
        out = int(bias.back().shape[0]);
    }
    std::vector<float> run(std::vector<float> x) const {  // noise, then labels
        for (size_t i = 0; i < kernel.size(); ++i) {
            size_t n = kernel[i].shape[0], m = kernel[i].shape[1];
            const float* k = kernel[i].as<float>();
            std::vector<float> y(bias[i].as<float>(),bias[i].as<float>()+m);
            for (size_t a = 0; a < n; ++a) for (size_t b = 0; b < m; ++b) y[b] += x[a]*k[a*m+b];
            if (i+1 < kernel.size()) for (float& v : y) v = std::max(v,0.f);
            x = std::move(y);
        }
        return x;
    }
    std::vector<float> sample(std::mt19937& rng, std::initializer_list<int> on, float spread = 1) const {
        std::normal_distribution<float> normal;
        std::vector<float> x(size_t(noise+labels),0.f);
        for (int i = 0; i < noise; ++i) x[size_t(i)] = spread*normal(rng);
        for (int i : on) x[size_t(noise+i)] = 1;
        return run(x);
    }
};

}  // namespace gnm
