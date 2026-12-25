// Google's GNM Head, read straight from its published .npz files: https://github.com/google/GNM (Apache 2.0).
// The model is linear. A face is the average face plus 253 identity shapes and 383 expression shapes, each with a
// weight, then turned by four joints: neck, head and both eyes. gnm.metal does that sum on the GPU.
#pragma once
#include <zlib.h>
#include <algorithm>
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

enum Part { Skin, Eye, Cornea, Teeth, Tongue };
struct Look { float lips, lash, tooth, part, irisX, irisY; };  // what gnm.metal needs to colour a point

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
    std::vector<float> fine;  // how much a point matters in a coarse mesh; 0 leaves it out
    std::map<std::string,std::pair<int,int>> range;  // expression region -> first, count

    explicit Model(const std::string& path) {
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
        for (int v = 0; v < points; ++v) {
            lips[v] = std::max(group("upper_lip")[v],group("lower_lip")[v]);
            // The rim of each eye's opening is the skin that touches the eyeball.
            for (int e = 6; e < 12; e += 3) {
                const float *p = &mean[size_t(v)*3], *o = &joints[size_t(e)];
                float x = p[0]-o[0], y = p[1]-o[1], w = p[2]-o[2], d = std::sqrt(x*x+y*y+w*w);
                if (d < 0.0163f && w > 0.004f) lash[v] = y > 0 ? 1 : 0.45f;
            }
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
        for (int v = 0; v < points; ++v) { look[v].lips = lips[v]; look[v].lash = lash[v]; }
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
        for (auto& [e,n] : edge) if (n == 1) rim[e.first] = rim[e.second] = 1;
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
