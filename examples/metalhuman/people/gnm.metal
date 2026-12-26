// GNM on the GPU: build faces, light them with ray tracing, draw them. Built after gnm.hpp's data layout.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Counts { uint identity, expression, regions, keep, people, strands, dress, turn, share, points; };  // share: one ray in this many, a different one each turn
struct Bone { packed_float3 x, y, z, t; };  // a point p goes to x*p.x+y*p.y+z*p.z+t
struct Light { packed_float3 at, u, v, color; };  // a rectangle: centre, half sides, brightness
struct Scene { float4x4 view; packed_float3 eye; float time; Light lights[4]; packed_float3 sky; float exposure; float2 pixels; float near, sharp; };  // near: 1 for one person's portrait; sharp: where the lens is focused
constant float Styles = 10;  // hair.hpp has this many; one more is shaved
constant bool close [[function_constant(0)]];  // someone near enough for pores and freckles
struct Look { float lips, lash, tooth, part, irisX, irisY; };
struct Tint { packed_float3 skin; float blood; packed_float3 iris; float freckles; packed_float3 hair; float stubble; float gloss, seed, style, brows; packed_float3 shirt; float lit; packed_float3 place; float lashes, smile; };

// ---- where things are on the average head ----

static float beard(float3 r) {
    float x = abs(r.x);
    float cheek = mix(0.232f,0.262f,smoothstep(0.03f,0.068f,x));
    float jaw = smoothstep(cheek+0.008,cheek-0.012,r.y)*smoothstep(0.150,0.185,r.y)*smoothstep(0.015,0.045,r.z);
    float lip = smoothstep(0.036,0.026,x)*smoothstep(0.252,0.247,r.y)*smoothstep(0.236,0.240,r.y)*step(0.1,r.z);
    return max(jaw,lip*(close ? 1.0 : 0.45));  // a coarse mesh smears a moustache
}

static float3 shade(float3 hair) { return hair*min(1.f,0.08/max(hair.x,1e-3f)); }  // brows are darker than fair hair
static float brow(float3 r) {
    float x = (abs(r.x)-0.0125)/0.044;
    if (x < -0.05 || x > 1 || r.z < 0.06) return 0;
    float mid = 0.3178+0.0080*sin(saturate(x)*2.25)-0.0035*x, half_ = mix(0.0044,0.0016,smoothstep(0.25,1.0,x));
    return smoothstep(half_*1.6,half_*0.2,abs(r.y-mid))*smoothstep(-0.05,0.12,x);
}
// ---- the model: average face + identity shapes + expression shapes, then four joints ----

// A crowd wears fewer strands, over a cap
static float cap(float3 r, float style, float grown) {
    float deep = style == 4 ? 0.020 : style == 3 ? 0.008 : 0.002;
    return style >= Styles ? 0 : smoothstep(0.05,0.6,grown)*deep*mix(0.7,1.0,smoothstep(0.30,0.385,r.y));
}
// The row of hair.hpp's table of where hair grows; the shaved have a buzz cut's
static uint crop(float style) { return style >= Styles ? 2 : uint(style); }

// who holds this person's identity, then the expression they wear at rest
kernel void neutral(constant Counts& s [[buffer(0)]], device const uint* keep [[buffer(1)]], device const packed_float3* mean [[buffer(2)]],
                    device const packed_float3* basis [[buffer(3)]], device const float* who [[buffer(4)]],
                    device packed_float3* out [[buffer(5)]], device const Tint* tints [[buffer(6)]], device const packed_float3* moves [[buffer(7)]],
                    device const int* rows [[buffer(8)]], device const uchar* roots [[buffer(9)]],
                    device const Look* look [[buffer(10)]], uint2 id [[thread_position_in_grid]]) {
    uint v = keep[id.x];
    float3 r = mean[v], p = r;
    device const packed_float3* b = basis+v*s.identity;
    device const float* w = who+id.y*(s.identity+s.expression);
    for (uint k = 0; k < s.identity; ++k) p += w[k]*float3(b[k]);
    for (uint i = 0; i < s.regions; ++i) {
        device const int* row = rows+(v*s.regions+i)*3;
        for (int k = 0; k < row[2]; ++k) p += w[s.identity+row[1]+k]*float3(moves[row[0]+k]);
    }
    if (s.dress > 0 && (look[v].part == 3 || look[v].part == 4)) p += look[v].part == 3 && look[v].lash > 0.5 ? float3(0,0.0026,-0.0044) : float3(0,0.0004,-0.0026);  // or a broad smile pushes the teeth through the lips; the lower row closes behind the upper one
    if (s.dress > 0 && look[v].part == 3 && look[v].lips > 0) {  // nobody's teeth are quite straight: each one turned, longer or further back by a little
        float seed = tints[id.y].seed, crooked = 0.3+1.7*fract(seed*3.7)*fract(seed*3.7), longer = fract(seed*11.3)-0.5;
        float3 h = (fract(look[v].lips*float3(17.3,41.9,73.1)+seed*float3(5.7,3.1,9.3))-0.5)*crooked*look[v].tooth, out = normalize(float3(r.x,0,r.z-0.085));
        bool lower = look[v].lash > 0.5;
        p += out*(look[v].irisY*h.x*(lower ? 0.0010 : 0.0007)+h.z*0.0005)+float3(0,(lower ? 1 : -1)*look[v].irisX*look[v].tooth*(h.y*0.0009+longer*0.0012*(lower ? 0.3 : exp(-r.x*r.x/1.3e-4))),0);  // some have longer front teeth
    }
    if (s.dress > 0 && (look[v].part == 5 || (look[v].part == 0 && r.y < 0.17))) {  // shoulders: narrower and more sloping for women
        float x = smoothstep(0.095,0.21,abs(r.x)), slim = tints[id.y].lashes > 0.6 ? 1 : 0.25;
        p.x *= 1-0.13*x*slim;
        p.y -= (0.010+0.010*slim)*x;
    }
    if (s.dress == 1) p += normalize(r-float3(0,0.30,-0.012))*cap(r,tints[id.y].style,float(roots[crop(tints[id.y].style)*s.points+v])/255);
    out[id.y*s.keep+id.x] = p;
}

static float3 skinned(float3 p, float4 w, device const Bone* bones) {
    float3 q = 0;
    for (uint j = 0; j < 4; ++j) if (w[j] != 0) {
        device const Bone& b = bones[j];
        q += w[j]*(p.x*float3(b.x)+p.y*float3(b.y)+p.z*float3(b.z)+float3(b.t));
    }
    return q;
}

kernel void pose(constant Counts& s [[buffer(0)]], device const uint* keep [[buffer(1)]], device const packed_float3* start [[buffer(2)]],
                 device const packed_float3* basis [[buffer(3)]], device const int* rows [[buffer(4)]], device const float* mood [[buffer(5)]],
                 device const float4* weights [[buffer(6)]], device const Bone* bones [[buffer(7)]],
                 device packed_float3* out [[buffer(8)]], uint2 id [[thread_position_in_grid]]) {
    uint v = keep[id.x];
    float3 p = start[id.y*s.keep+id.x];
    device const float* w = mood+id.y*s.expression;
    for (uint r = 0; r < s.regions; ++r) {
        device const int* row = rows+(v*s.regions+r)*3;
        for (int k = 0; k < row[2]; ++k) p += w[row[1]+k]*float3(basis[row[0]+k]);
    }
    out[id.y*s.keep+id.x] = skinned(p,weights[v],bones+id.y*4);
}

// The model is a sum, so whole expressions can be added up once and mixed afterwards. That is enough for a crowd.
struct Part { uint which; float much; };
kernel void pose_crowd(constant Counts& s [[buffer(0)]], device const uint* keep [[buffer(1)]], device const packed_float3* start [[buffer(2)]],
                       device const packed_float3* moods [[buffer(3)]], device const Part* parts [[buffer(4)]],
                       device const float4* weights [[buffer(5)]], device const Bone* bones [[buffer(6)]],
                       device packed_float3* out [[buffer(7)]], uint2 id [[thread_position_in_grid]]) {
    float3 p = start[id.y*s.keep+id.x];
    for (uint k = 0; k < 9; ++k) {
        Part m = parts[id.y*9+k];
        if (m.much != 0) p += m.much*float3(moods[m.which*s.keep+id.x]);
    }
    out[id.y*s.keep+id.x] = skinned(p,weights[keep[id.x]],bones+id.y*4);
}

// first[v]..first[v+1] lists the corners of v's triangles
kernel void normals(constant Counts& s [[buffer(0)]], device const uint* corners [[buffer(1)]], device const uint* first [[buffer(2)]],
                    device const uint* list [[buffer(3)]], device const packed_float3* p [[buffer(4)]],
                    device packed_float3* out [[buffer(5)]], uint2 id [[thread_position_in_grid]]) {
    device const packed_float3* q = p+id.y*s.keep;
    float3 n = 0;
    for (uint i = first[id.x]; i < first[id.x+1]; ++i) {
        uint t = list[i];
        float3 a = q[corners[t*3]];
        n += cross(float3(q[corners[t*3+1]])-a,float3(q[corners[t*3+2]])-a);
    }
    out[id.y*s.keep+id.x] = normalize(n+float3(0,0,1e-12));
}

// ---- light: every point of the face looks at every lamp, and at the room ----

struct Lit { half4 glow, seen; };  // glow: light arriving, and how open the point is; seen: how much of each lamp

kernel void light(constant Counts& s [[buffer(0)]], constant Scene& scene [[buffer(1)]], device const packed_float3* p [[buffer(2)]],
                  device const packed_float3* n [[buffer(3)]], device Lit* out [[buffer(4)]],
                  primitive_acceleration_structure mesh [[buffer(5)]], device const uint* keep [[buffer(6)]],
                  device const packed_float3* mean [[buffer(7)]], device const uchar4* veil [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    float4 past = float4(veil[keep[id]])/255;  // what the hair lets through
    float3 N = n[id], P = float3(p[id])+N*5e-4;
    intersector<triangle_data> any, nearest;
    any.accept_any_intersection(true);
    any.assume_geometry_type(geometry_type::triangle);
    nearest.assume_geometry_type(geometry_type::triangle);
    float4 lamps;
    float3 sum = 0, r0 = mean[keep[id]];
    bool thin = abs(r0.x) > 0.071 && r0.y > 0.235 || abs(r0.x) < 0.02 && r0.z > 0.118 && r0.y > 0.24;
    for (uint k = 0; k < 4; ++k) {
        constant Light& l = scene.lights[k];
        float3 across = cross(float3(l.u),float3(l.v));
        float area = 4*length(across), seen = 0, all = 0;
        across = normalize(across);
        for (uint i = (s.turn*5+k+id)%s.share; i < 16; i += s.share) {
            float2 a = (float2(i%4,i/4)+0.5+0.35*float2(sin(i*2.4),cos(i*2.4)))/2-1;
            float3 d = float3(l.at)+a.x*float3(l.u)+a.y*float3(l.v)-P;
            float r = length(d);
            d /= r;
            float c = dot(N,d), f = max(c,0.f)*abs(dot(across,d))/(r*r);
            all += 1;
            if (c < -0.25) continue;
            if (any.intersect(ray(P,d,0,r),mesh).type != intersection_type::none) continue;
            seen += k < 2 ? past[k] : past.z;
            sum += float3(l.color)*f*area/16*s.share*(k < 2 ? past[k] : past.z);
        }
        lamps[k] = seen/all;
        // Thin parts, ears and nostrils, let light through from behind.
        float3 d = float3(l.at)-float3(p[id]);
        float r = length(d);
        d /= r;
        if (dot(N,d) < 0 && thin) {
            auto hit = nearest.intersect(ray(float3(p[id])-N*6e-4,d,0,0.03),mesh);
            if (hit.type != intersection_type::none)
                sum += (k < 2 ? past[k] : past.z)*float3(l.color)*area/(r*r)*0.10*exp(-hit.distance*float3(170,800,1300));
        }
    }
    float open = 0;
    for (uint i = (s.turn*5+id)%s.share; i < 64; i += s.share) {
        float y = 1-(i+0.5)/32, a = i*2.39996323;
        float3 d = float3(sqrt(1-y*y)*cos(a),y,sqrt(1-y*y)*sin(a));
        float c = dot(N,d);
        if (c <= 0 || any.intersect(ray(P,d,0,0.5),mesh).type != intersection_type::none) continue;
        open += c/16*s.share*past.w;
        sum += past.w*float3(scene.sky)*(0.65+0.35*d.y)*c*4*M_PI_F/64*s.share;
    }
    half4 glow = half4(float4(sum,open)), sight = half4(lamps);
    half old = s.share > 1 ? 1-1.5h/half(s.share) : 0;
    out[id] = {mix(glow,out[id].glow,old),mix(sight,out[id].seen,old)};
}

// Light spreads under skin before it comes out again: red furthest, blue least.
kernel void spread(device const uint* first [[buffer(0)]], device const uint* list [[buffer(1)]], device const packed_float3* p [[buffer(2)]],
                   device const Lit* in [[buffer(3)]], device Lit* out [[buffer(4)]], device const Look* look [[buffer(5)]],
                   device const uint* keep [[buffer(6)]], device const packed_float3* mean [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    Lit me = in[id];
    if (look[keep[id]].part == 0 || look[keep[id]].part == 5) {
        float3 sum = float3(me.glow.rgb), all = 1;
        float4 seen = float4(me.seen);
        float n = 1, apart = 0;
        for (uint i = first[id]; i < first[id+1]; ++i) apart += distance(float3(p[id]),float3(p[list[i]]))/1e-3;
        apart = 0.75*apart/max(1u,first[id+1]-first[id]);  // where points are far apart, as on the neck, soften that far
        float3 far = max(float3(2.0,1.2,0.9),mean[keep[id]].y < 0.2 ? apart : 0);
        for (uint i = first[id]; i < first[id+1]; ++i) {
            uint o = list[i];
            float d = distance(float3(p[id]),float3(p[o]))/1e-3;
            float3 w = look[keep[id]].part == 5 ? float3(1) : exp(-d*d/(2*far*far));
            sum += w*float3(in[o].glow.rgb);
            all += w;
            seen += float4(in[o].seen);
            ++n;
        }
        sum /= all;
        if (look[keep[id]].part == 0) sum = max(sum,float3(max(sum.y,sum.z),sum.z,0));  // skin glows red in the shade, never blue in the light
        me.glow.rgb = half3(sum);
        me.seen = half4(seen/n);
    } else if (look[keep[id]].part == 1 || look[keep[id]].part == 3) {  // under a lid the eye is dark, but its edge is soft: borrow from the open part. So do teeth
        float4 sum = float4(me.glow)*(me.glow.a+0.004), seen = float4(me.seen)*(me.glow.a+0.004);
        float all = me.glow.a+0.004;
        for (uint i = first[id]; i < first[id+1]; ++i) {
            Lit o = in[list[i]];
            float w = o.glow.a+0.004;
            sum += w*float4(o.glow);
            seen += w*float4(o.seen);
            all += w;
        }
        me = {half4(sum/all),half4(seen/all)};
    }
    out[id] = me;
}

// ---- drawing ----

static float hash(float3 p) { p = fract(p*0.3183099+float3(0.71,0.113,0.419)); p *= 17; return fract(p.x*p.y*p.z*(p.x+p.y+p.z)); }
static float noise(float3 x) {
    float3 i = floor(x), f = fract(x);
    f = f*f*(3-2*f);
    return mix(mix(mix(hash(i),hash(i+float3(1,0,0)),f.x),mix(hash(i+float3(0,1,0)),hash(i+float3(1,1,0)),f.x),f.y),
               mix(mix(hash(i+float3(0,0,1)),hash(i+float3(1,0,1)),f.x),mix(hash(i+float3(0,1,1)),hash(i+float3(1,1,1)),f.x),f.y),f.z);
}
static float layers(float3 x) { return 0.5*noise(x)+0.3*noise(x*2.03+7)+0.2*noise(x*4.1+3); }
// A few moles, different on everyone: how deep into one we are
static float mole(float3 q, float seed) {
    float3 x = q*34, i = floor(x);
    float who = hash(i+seed*3.7);
    if (who < 0.955) return 0;
    float3 c = 0.25+0.5*float3(hash(i+11),hash(i+23),hash(i+47));
    float size = mix(0.018,0.048,fract(who*917));
    return smoothstep(size,size*0.45,length(x-i-c))*mix(0.45,1.0,fract(who*3301));
}
// Distance to the nearest of a jittered grid of dots: pores and freckles
static float dots(float3 x) {
    float3 i = floor(x), f = fract(x);
    float best = 9;
    for (int a = 0; a < 8; ++a) {
        float3 g = float3(a&1,(a>>1)&1,a>>2)+floor(f-0.5);
        float3 c = i+g;
        float3 r = g+float3(hash(c),hash(c+31),hash(c+57))-f;
        best = min(best,dot(r,r));
    }
    return sqrt(best);
}

// The fine surface of skin: 12 mm of it, made once and repeated. xyz is its slope, w its height.
static float cell(int3 c, int n, int k) { return hash(float3((c%n+n)%n)+0.5+k*19); }
static float bumps(float3 x, int n) {
    x *= n;
    int3 i = int3(floor(x));
    float3 f = fract(x), g = f*f*(3-2*f);
    float a[8];
    for (int k = 0; k < 8; ++k) a[k] = cell(i+int3(k&1,(k>>1)&1,k>>2),n,0);
    return mix(mix(mix(a[0],a[1],g.x),mix(a[2],a[3],g.x),g.y),mix(mix(a[4],a[5],g.x),mix(a[6],a[7],g.x),g.y),g.z);
}
static float surface(float3 x) {
    constexpr int n = 12;
    float3 y = x*n;
    int3 i = int3(floor(y));
    float3 f = fract(y);
    float2 d = 9;
    for (int a = -1; a <= 1; ++a) for (int b = -1; b <= 1; ++b) for (int c = -1; c <= 1; ++c) {
        int3 g = int3(a,b,c);
        float3 q = float3(g)+float3(cell(i+g,n,1),cell(i+g,n,2),cell(i+g,n,3))-f;
        float r = length(q);
        d = r < d.x ? float2(r,d.x) : float2(d.x,min(d.y,r));
    }
    // plates between fine creases, a pore here and there
    return 0.55*smoothstep(0.0,0.35,d.y-d.x)+0.8*smoothstep(0.02,0.32,d.x)+0.25*bumps(x,30)+0.4*bumps(x,9);
}
kernel void bake(texture3d<float,access::write> out [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
    float n = out.get_width(), e = 0.5/n;
    float3 x = (float3(id)+0.5)/n;
    float3 g = float3(surface(x+float3(e,0,0))-surface(x-float3(e,0,0)),surface(x+float3(0,e,0))-surface(x-float3(0,e,0)),surface(x+float3(0,0,e))-surface(x-float3(0,0,e)))/(2*e);
    out.write(float4(g/40,surface(x)-1),id);
}

static float3 room(float3 d) { return mix(float3(0.10,0.095,0.09),float3(0.34,0.34,0.345),smoothstep(-0.6,0.9,d.y)); }
// The paper behind everyone, lit from the middle. People far away fade into it.
static float3 wall(float2 at, constant Scene& s) {
    float2 d = (at/s.pixels-float2(0.5,0.40))*float2(s.pixels.x/s.pixels.y,1);
    float3 crowd = mix(float3(0.86,0.845,0.825),float3(0.40,0.39,0.38),smoothstep(0.05,1.15,length(d)));
    return mix(crowd,mix(float3(0.300,0.298,0.300),float3(0.060,0.061,0.066),smoothstep(0.0,1.05,length(d+float2(-0.10,0.02)))),s.near);
}
static float2 onScreen(float4 at, constant Scene& s) { return (float2(at.x,-at.y)/at.w*0.5+0.5)*s.pixels; }

// What a mirror at P would show along R, with the lamps' edges softened
static float3 reflection(float3 P, float3 R, constant Scene& s, float soft, float4 seen) {
    float3 c = room(R);
    for (uint k = 0; k < 4; ++k) {
        constant Light& l = s.lights[k];
        float3 n = normalize(cross(float3(l.u),float3(l.v))), d = float3(l.at)-P;
        float t = dot(n,d)/dot(n,R);
        if (t <= 0) continue;
        float3 q = P+R*t-float3(l.at);
        float2 a = abs(float2(dot(q,normalize(float3(l.u))),dot(q,normalize(float3(l.v)))))-float2(length(float3(l.u)),length(float3(l.v)));
        float2 e = smoothstep(soft,-soft,a);
        c += float3(l.color)*e.x*e.y*seen[k];
    }
    return c;
}

static float shine(float3 N, float3 V, float3 L, float a) {
    float3 H = normalize(L+V);
    float h = saturate(dot(N,H)), v = saturate(dot(N,V))+1e-3, l = saturate(dot(N,L)), a2 = a*a, d = h*h*(a2-1)+1;
    float k = (a+1)*(a+1)/8;
    return a2/(M_PI_F*d*d)*l/(4*(v*(1-k)+k)*(l*(1-k)+k));
}
// Highlights from rectangular lamps, taking the point of each lamp nearest the mirror direction
static float3 highlights(float3 P, float3 N, float3 V, constant Scene& s, float rough, float4 seen, uint lamps = 4) {
    float3 R = reflect(-V,N), sum = 0;
    for (uint k = 0; k < lamps; ++k) {
        constant Light& l = s.lights[k];
        float3 n = normalize(cross(float3(l.u),float3(l.v))), d = float3(l.at)-P;
        float su = length(float3(l.u)), sv = length(float3(l.v));
        float down = dot(n,R), t = abs(down) > 1e-3 ? dot(n,d)/down : -1;
        float3 q = t > 0 ? P+R*t-float3(l.at) : R*length(d)-d;
        q = clamp(dot(q,float3(l.u)/su),-su,su)*float3(l.u)/su+clamp(dot(q,float3(l.v)/sv),-sv,sv)*float3(l.v)/sv+d;
        float r = length(q);
        float a = rough*rough, wide = saturate(a+0.5*sqrt(su*sv)/r);
        sum += float3(l.color)*4*su*sv*abs(dot(n,q/r))/(r*r)*shine(N,V,q/r,a)*(a*a)/(wide*wide)*seen[k];
    }
    return sum;
}

struct Point {
    float4 at [[position]];
    float3 p, n [[centroid_perspective]], rest, glow [[centroid_perspective]];
    float4 seen [[centroid_perspective]];
    float open [[centroid_perspective]], grown;
    float4 look;  // lips, lash line, tooth, part
    float2 iris, uv;
    uint who [[flat]];
};

vertex Point face(uint v [[vertex_id]], uint who [[instance_id]], constant Counts& s [[buffer(0)]], constant Scene& scene [[buffer(1)]],
                  device const packed_float3* p [[buffer(2)]], device const packed_float3* n [[buffer(3)]], device const Lit* lit [[buffer(4)]],
                  device const uint* keep [[buffer(5)]], device const packed_float3* mean [[buffer(6)]], device const Look* look [[buffer(7)]], device const Tint* tints [[buffer(8)]],
                  device const packed_float2* flat [[buffer(9)]], device const uchar* roots [[buffer(10)]], device const Bone* bones [[buffer(11)]],
                  constant packed_float3* eyes [[buffer(12)]]) {
    Point o;
    uint i = who*s.keep+v, m = keep[v];
    o.p = p[i];
    o.n = n[i];
    o.rest = mean[m];
    o.glow = float3(lit[i].glow.rgb);
    o.open = lit[i].glow.a;
    o.seen = float4(lit[i].seen);
    o.look = float4(look[m].lips,look[m].lash,look[m].tooth,look[m].part);
    o.iris = float2(look[m].irisX,look[m].irisY);
    o.uv = flat[m];
    o.grown = float(roots[crop(tints[who].style)*s.points+m])/255;
    if (look[m].part == 1 || look[m].part == 2) {  // an eye is a ball: n goes from its middle to here, and look is where it points
        uint e = o.rest.x > 0 ? 0 : 1;
        device const Bone& b = bones[who*4+2+e];
        float3 d = o.rest-float3(eyes[e]);
        o.n = d.x*float3(b.x)+d.y*float3(b.y)+d.z*float3(b.z);
        o.look.xyz = float3(b.z);
    }
    o.at = scene.view*float4(o.p+float3(tints[who].place),1);
    o.who = who;
    return o;
}

fragment float4 skin(Point i [[stage_in]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]],
                     texture3d<float> pores [[texture(0)]], texture2d<float> tone [[texture(1)]], texture2d<float> relief [[texture(2)]],
                     texture2d<float> sheen [[texture(3)]], texture2d<float> marks [[texture(4)]]) {
    device const Tint& tint = tints[i.who];
    float3 N = normalize(i.n), V = normalize(float3(scene.eye)-float3(tint.place)-i.p), r = i.rest;
    int part = int(i.look.w+0.5);
    constexpr sampler soft(filter::linear,mip_filter::linear,address::clamp_to_edge);
    float3 mark = close || part != 0 ? i.look.xyz : marks.sample(soft,i.uv).rgb;  // lips, lash line, inside of the mouth
    float3 color, gleam, fold = float3(0.5,0.5,1);
    float gloss = 1, lips = 0, dim = 1;
    if (part == 1) {  // eyeball: white, iris, pupil
        float a = length(i.iris), turn = atan2(i.iris.y,i.iris.x);
        float veins = pow(layers(float3(i.iris*3,tint.seed)*4),4)*smoothstep(1.2,3.2,a);
        float inner = smoothstep(1.75,2.7,-sign(r.x)*i.iris.x);  // the pink corner by the nose
        float3 white = mix(float3(0.43,0.385,0.355),float3(0.46,0.22,0.19),0.8*inner)*mix(float3(1),float3(0.95,0.55,0.48),saturate(veins*2+0.25*smoothstep(1.6,3.6,a)));
        white *= mix(0.74,0.30,smoothstep(1.0,2.4,a));  // the ball turns away
        float threads = 0.55*noise(float3(cos(turn),sin(turn),a*0.12)*22+tint.seed)+0.45*noise(float3(cos(turn),sin(turn),a*0.3)*48+tint.seed);
        float3 iris = float3(tint.iris)*(0.35+1.5*threads)*mix(1.f,0.75f,smoothstep(0.5,0.95,a));
        iris = mix(iris,float3(tint.iris)*float3(1.35,1.0,0.6),0.45*smoothstep(0.70,0.48,a+0.12*threads));
        iris *= smoothstep(0.42,0.49,a);
        iris *= 1-0.80*smoothstep(0.70,0.98,a);
        color = mix(iris,white,smoothstep(0.88,1.16,a));
        // the cornea bends light onto the far side of the iris
        gleam = 0;
        float3 out = color*i.glow/M_PI_F*mix(0.30f,1.0f,smoothstep(0.05,0.65,i.open))*mix(1.0f,0.26f,smoothstep(-0.05,0.85,i.iris.y));  // the lid and lashes shade it
        return float4(mix(wall(i.at.xy,scene),out*scene.exposure,tint.lit),1);
    }
    if (part == 3) {  // enamel: yellower at the neck, clearer at the edge, dark where two teeth meet
        float down = i.iris.x, across = i.iris.y, luck = i.look.x, age = fract(tint.seed*7.3), tooth = smoothstep(0.35,0.65,i.look.z);
        bool lower = i.look.y > 0.5;
        float far = smoothstep(1.2,2.2,distance(float3(scene.eye),float3(tint.place)+i.p));  // a few pixels cannot show the lines between teeth, only darken
        float side = abs(atan2(r.x,r.z-0.085)), canine = exp(-pow((side-(lower ? 0.37 : 0.50))/0.07,2));
        float3 enamel = mix(float3(0.67,0.535,0.395),float3(0.81,0.735,0.64),smoothstep(0.02,0.50,down));
        enamel = mix(enamel,float3(0.57,0.555,0.545),0.6*smoothstep(0.74,0.93,down)*(1-0.5*canine));  // light passes through the edge
        enamel = mix(enamel,float3(0.78,0.74,0.65),0.5*smoothstep(0.955,0.985,down));                // but not its very rim
        enamel *= pow(float3(0.955,0.905,0.835),luck*0.6+age*1.9+0.8*canine)*(0.94+0.12*noise(float3(across*1.3,down*2.2,luck*50+tint.seed)));
        enamel *= mix(float3(1),float3(0.55,0.45,0.37),smoothstep(0.90,1.0,abs(across))*(1-0.8*far));
        color = mix(float3(0.43,0.170,0.145)*(0.85+0.3*noise(r*1400)),enamel,tooth);
        dim = mix(1.0,0.34,smoothstep(0.30,1.30,side))*(lower ? 0.72 : 1);
        dim = mix(dim,1.35*sqrt(dim),far);  // the cheeks and lips shade the sides
        // Enamel is not flat: three faint upright lobes, and ripples across them. They break the lamps into glints.
        float3 along = normalize(cross(float3(0,1,0),N)+1e-6);
        N = normalize(N+tooth*along*(0.30*across+0.10*sin(across*7.0+luck*9)*(0.4+0.6*down)+0.16*(noise(float3(r.x*1300,r.y*420,luck*40))-0.5))
                       +float3(0,1,0)*(tooth*(0.22*(down-0.45)*(lower ? 1 : -1)+0.05*(noise(float3(r.x*500,r.y*3600,luck*70))-0.5))+0.09*(noise(r*700+9)-0.5)));
    }
    else if (part == 4) color = float3(0.42,0.14,0.13)*(0.8+0.4*noise(r*2500));
    else if (part == 5) {  // cotton: soft folds, a knit too fine to count, a ribbed collar
        float3 q = r+tint.seed;
        float rib = i.look.x, knit = noise(float3(r.x*1500,r.y*900,r.z*1500));
        auto fold_ = [&](float3 x) { return noise(x*float3(11,6,11)); };
        float3 slope = float3(fold_(q+float3(2e-3,0,0)),fold_(q+float3(0,2e-3,0)),fold_(q+float3(0,0,2e-3)))-fold_(q);
        N = normalize(N-(slope-N*dot(slope,N))*0.35*(1-0.8*rib));
        if (rib > 0.5) N = normalize(N+0.25*sin(atan2(r.x,r.z+0.01)*170)*normalize(cross(N,float3(0,1,0))));
        float seam = 1;
        if (close) {  // where the sleeve meets the shoulder, and along the top of the shoulder
            float x = abs(r.x), arm = x-(0.168+0.10*(0.10-r.y)*step(r.y,0.10)-0.9*r.z*r.z*3), top = r.z+0.012+0.10*(x-0.07);
            float d = min(abs(arm),x < 0.168 && x > 0.06 && r.y > 0.05 ? abs(top) : 1.f);
            seam = 1-0.30*exp(-d*d/5e-7);
            N = normalize(N+0.22*clamp((abs(arm) < abs(top) ? arm*sign(r.x) : top)/0.0016,-1.f,1.f)*exp(-d*d/5e-6)*(abs(arm) < abs(top) ? float3(1,0,0) : float3(0,0,1)));
        }
        if (close && scene.near > 0) {  // soft folds, pulled from under the arms and gone before the middle
            float s1 = sign(r.x), a = 0.62;
            auto crease = [&](float2 at) {
                float2 u = float2(at.x*s1*cos(a)+at.y*sin(a),-at.x*s1*sin(a)+at.y*cos(a)), w = 0.012*float2(noise(float3(at*22,tint.seed)),noise(float3(at*22,tint.seed+9)));
                float f = noise(float3((u.x+w.x)*9,(u.y+w.y)*40,tint.seed*3+s1)), g = noise(float3((u.x+w.y)*30,(u.y+w.x)*110,tint.seed*5));
                return f*f*(3-2*f)*0.0044+g*g*(3-2*g)*0.0008;
            };
            float e = 1.5e-3, h = crease(r.xy), much = scene.near*(1-rib)*smoothstep(0.060,0.165,abs(r.x)+0.03*noise(float3(r.xy*20,tint.seed)))*smoothstep(0.125,0.045,r.y);
            float2 slope2 = float2(crease(r.xy+float2(e,0))-h,crease(r.xy+float2(0,e))-h)/e*much;
            N = normalize(N-float3(slope2,0)+N*dot(N,float3(slope2,0)));
            seam *= 1-0.16*much*saturate(1-h/0.0026);
        }
        color = float3(tint.shirt)*seam*(0.86+0.28*knit)*(1-(tint.lit == 1 && scene.eye[2] < 2.2 ? 0.12 : 0.0)*smoothstep(0.42,0.5,rib)*smoothstep(0.62,0.52,rib));  // the seam, when near enough to see
    }
    else {
        // Real skin: colour variation, relief and stubble from a photographed head, laid over this person's own tone
        constexpr sampler on(filter::linear,mip_filter::linear,address::clamp_to_edge,max_anisotropy(8));
        float3 q = r+tint.seed*0.37, ratio = tone.sample(on,i.uv).rgb;
        // Everyone wears the same scan: keep its fine grain, but not its large stains, or all have the same ones
        float3 stain = tone.sample(on,i.uv,level(log2(float(tone.get_width()))-5.6)).rgb;
        float slow = dot(stain,float3(0.3,0.5,0.2));
        ratio *= mix(float3(1),slow/max(stain,0.02),0.85)*mix(1.0,0.67/max(slow,0.05),0.45);
        ratio *= ratio*2.2;
        ratio = mix(float3(dot(ratio,float3(0.3,0.5,0.2))),ratio,1-0.55*exp(-pow((abs(r.x)-0.034)/0.020,2)-pow((r.y-0.283)/0.013,2)));  // the scan is yellow under the eyes
        fold = relief.sample(on,i.uv).rgb;
        float neck = max(smoothstep(0.206,0.186,r.y+0.35*max(0.f,r.z-0.10)),0.8*smoothstep(0.057,0.070,abs(r.x))*step(r.z,0.075));  // the scan is coarse here
        fold = mix(fold,float3(0.5,0.5,1),0.85*neck);
        ratio = mix(ratio,float3(1),neck);
        float mouth = smoothstep(1.35,0.75,length(float2(r.x/0.034,(r.y-0.229)/0.017)))*step(0.08,r.z);  // the scan's lips are not where these are
        ratio = mix(ratio,float3(mix(1.0,dot(ratio,float3(0.3,0.5,0.2)),0.5)),mouth);
        if (close) gloss = 2*sheen.sample(on,i.uv).r;
        float dark = saturate(1.15-2.4*tint.skin[1]), fine = noise(q*900)-0.5;
        lips = smoothstep(0.12,0.60,mark.x);
        color = float3(tint.skin)*mix(float3(1),pow(float3(tint.skin),float3(0.24,0.50,0.33))*float3(0.96,0.82,0.86),lips*(1-0.45*dark)*(tint.lashes > 0.6 ? 0.72 : 0.50))*pow(ratio,float3(mix(1.0,0.72,dark)*mix(1.0,0.35,lips)));
        float x = abs(r.x);
        float cheek = exp(-(pow((x-0.040)/0.018,2)+pow((r.y-0.262)/0.016,2)))*step(0.05,r.z);
        float nose = exp(-(pow(x/0.016,2)+pow((r.y-0.266)/0.012,2)))*smoothstep(0.115,0.135,r.z);
        float ear = smoothstep(0.074,0.082,x)*step(0.24,r.y);
        color *= mix(float3(1),float3(1.10,0.76,0.74),saturate(0.30*cheek+0.22*nose+0.35*ear)*tint.blood);
        float spots = !close || tint.freckles == 0 ? 0 : smoothstep(0.42,0.18,dots(q*330))*smoothstep(0.45,0.62,layers(q*140))*tint.freckles*step(0.05,r.z)*exp(-pow((r.y-0.272)/0.03,2));
        color *= 1-0.7*float3(0.35,0.5,0.6)*spots;
        if (close) {
            color *= 1-0.62*float3(0.55,0.80,0.90)*mole(r,tint.seed)*(1-lips)*step(0.03,r.z);
            float tired = fract(tint.seed*3.1), under = exp(-pow((x-0.031)/0.013,2)-pow((r.y-0.2905+0.0022*cos((x-0.031)*110))/0.0042,2))*step(0.07,r.z);
            color *= 1-float3(0.13,0.21,0.17)*under*(0.35+0.65*tired);  // thin skin under the eyes
            color *= 1+(0.6*layers(q*110+tint.seed)+0.4*layers(q*420+tint.seed)-0.5)*float3(0.05,0.11,0.10)*(1-0.5*dark);  // blood is never even
        }
        float strands = 0.5+0.5*noise(float3(r.x*1500,r.y*320,r.z*320)+tint.seed);
        float cap = i.grown;
        float3 fuzz = min(float3(tint.hair),0.5*float3(tint.skin)+0.02);
        float grown = saturate(1.5*(1-fold.z)-0.3)*(r.y > 0.3 ? 0.55*tint.brows*exp(-pow((r.y-0.3215)/0.0065,4)) : 1.3*tint.stubble);
        color = mix(color,color*0.25+fuzz*0.6,saturate(grown));
        color = mix(color,shade(tint.hair)*(0.6+0.9*strands),saturate(tint.brows*brow(r)*(close ? 0.38+0.34*strands : 0.80)));
        float fair = smoothstep(0.08,0.28,tint.hair[0]);
        if (tint.style < Styles) color = mix(color,color*mix(float3(0.13,0.14,0.15),float3(0.42,0.40,0.38),fair)+mix(float3(tint.hair),float3(dot(float3(tint.hair),float3(0.3,0.5,0.2))),0.55*(1-fair))*(0.25+0.5*strands),(close ? 0.93 : 1.0)*smoothstep(0.06,0.60,cap+0.25*(strands-0.5)));
        else color *= 1-cap*(0.10+0.22*smoothstep(0.35,0.75,noise(r*1400)))*float3(1.0,0.95,0.86);  // shaved
        color *= 1-float3(0.42,0.52,0.52)*(close ? 1.0 : 1.7)*mark.y;  // the lash line
        float lid = (abs(r.x)-0.0321)/0.0128, high = r.y-0.3022-0.0083*pow(max(0.f,1-lid*lid),0.72);  // the crease of the upper lid
        if (abs(lid) < 1 && r.z > 0.09) color *= 1-float3(0.30,0.42,0.45)*(0.45+0.55*fract(tint.seed*7.3))*smoothstep(1.0,0.7,abs(lid))*(high > 0 ? exp(-pow(high/0.0016,2)) : exp(-pow(high/0.00045,2)));
        if (close) {
            constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat,max_anisotropy(4));
            float4 g = pores.sample(tile,q/0.012), h = pores.sample(tile,q.yzx/0.029+0.3);
            float3 slope = 40*(g.xyz/0.012+0.8*h.zxy/0.029);
            N = normalize(N-(slope-N*dot(slope,N))*2.6e-5);
            float3 px = dfdx(i.p), py = dfdy(i.p);
            float2 ux = dfdx(i.uv), uy = dfdy(i.uv);
            float side = ux.x*uy.y-ux.y*uy.x < 0 ? -1 : 1;
            float3 T = normalize((px*uy.y-py*ux.y)*side+1e-12), B = normalize((py*ux.x-px*uy.x)*side+1e-12);
            float grey = smoothstep(0.75,0.90,tint.hair[2]/max(tint.hair[0],1e-3f))*step(0.1,tint.hair[0]), age = max(grey,0.8*fract(tint.seed*7.3));  // lines deepen
            float2 tilt = (fold.xy-0.5)*float2(1,-1)*16*mix(0.27*mix(0.75,1.7,age*age),0.13,lips)*(1-0.8*step(0.5,cap));
            N = normalize(N-tilt.x*T-tilt.y*B);
            // lines at the outer corners of the eyes, deeper with a smile and with the years
            float2 fan = float2(abs(r.x)-0.0425,r.y-0.3012);
            float reach = length(fan), turn = atan2(fan.y,fan.x), wave = turn*10.5+tint.seed*5+0.9*noise(q*500);
            float feet = smoothstep(0.0035,0.0075,reach)*smoothstep(0.0215,0.0100,reach)*smoothstep(1.05,0.55,abs(turn+0.12))*step(0.05,r.z)*(0.10+0.55*age+tint.smile*(0.40+0.60*age));
            N = normalize(N-0.26*feet*cos(wave)*float3(-sin(turn)*sign(r.x),cos(turn),0));
            color *= 1-0.16*feet*float3(0.8,1.0,1.0)*smoothstep(0.2,1.0,sin(wave));
        }
        if (lips > 0) N = normalize(N+lips*(1-smoothstep(0.1,0.5,mark.z))*float3(0.34*(noise(float3(r.x*2400,r.y*260,tint.seed))+0.5*noise(float3(r.x*5200,r.y*420,tint.seed+5))-0.75),0,0));  // fine upright lines
        gleam = float3(lips,cap,0);
    }
    float inside = part == 3 || part == 4 ? 1 : part == 0 ? smoothstep(0.15,0.85,mark.z) : 0;
    if (part == 0) color = mix(color,float3(0.25,0.070,0.055),inside);
    bool wet = part == 3 || part == 4;
    if (part == 5) gleam = float3(0,0,1);
    float3 glow = i.glow+inside*float3(0.20,0.075,0.055)*smoothstep(0.055,0.115,r.z);  // light that has bounced around the mouth
    if (part == 0) glow = max(glow,float3(0.16,0.055,0.040));  // the corners of a mouth are dark, not black
    float3 key = normalize(float3(scene.lights[0].at)-i.p);
    glow *= 1+mix(float3(0.45,0.85,1.05),part == 5 ? float3(1) : float3(0.62),part == 5 ? 1.0 : lips)*clamp(dot(N-normalize(i.n),key),-0.35,0.35)*i.seen[0];  // the fine surface catches the main lamp; red light spreads past it
    float edge = pow(1-saturate(dot(N,V)),5), F = mix(part == 3 ? 0.050 : 0.028,1.0,edge*(part == 3 ? 0.12 : wet ? 0.6 : 0.28));
    float damp = part == 0 ? 1-smoothstep(0.05,0.32,tint.skin[1]) : 0;  // little light comes back out of dark skin, so the same shine looks wet: softer and wider there
    float3 s = part == 3 ? (0.80*highlights(i.p,N,V,scene,0.11,i.seen)+0.40*highlights(i.p,N,V,scene,0.34,i.seen))*F*dim*mix(0.35,1.0,smoothstep(0.35,0.65,i.look.z))
                   : wet ? (0.7*highlights(i.p,N,V,scene,0.13,i.seen)+0.5*highlights(i.p,N,V,scene,0.35,i.seen))*F
                   : (1-0.92*smoothstep(0.3,0.7,max(gleam.y,gleam.z)))*tint.gloss*gloss*(close ? mix(0.50,0.44,damp)*highlights(i.p,N,V,scene,mix(0.55,0.62,damp),i.seen)+mix(0.34,0.15,damp)*highlights(i.p,N,V,scene,mix(mix(0.34,0.44,damp),0.27,gleam.x),i.seen)
                                                                                      : 0.5*highlights(i.p,N,V,scene,0.62,i.seen,2))*F;
    float3 mirror = room(reflect(-V,N))*F*i.open*(wet ? 1.0 : 0.5)*dim;
    s = min(s,part == 0 ? 0.9f : 8.f);  // no sparks where skin turns away
    float3 out = color*glow*dim/M_PI_F*(1-F)+s+mirror;
    return float4(mix(wall(i.at.xy,scene),out*scene.exposure,tint.lit),1);
}

// The clear front of the eye: reflections only
fragment float4 cornea(Point i [[stage_in]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]]) {
    // The clear part bulges: a smaller ball, further forward
    float3 A = normalize(i.look.xyz), V = normalize(float3(scene.eye)-float3(tints[i.who].place)-i.p);
    float3 N = normalize(mix(normalize(i.n-A*0.0056),normalize(i.n),smoothstep(0.92,1.22,length(i.iris))));
    float F = 0.03+0.97*pow(1-saturate(dot(N,V)),5);
    float lid = smoothstep(1.05,0.62,i.iris.y);  // lashes and lid hide the top of what it mirrors
    float3 R = reflect(-V,N), c = room(R)*mix(1.0,0.35,scene.near);
    for (uint k = 0; k < 2; ++k) {  // round lamps
        constant Light& l = scene.lights[k];
        float3 n = normalize(cross(float3(l.u),float3(l.v))), d = float3(l.at)-i.p;
        float t = dot(n,d)/dot(n,R);
        if (t <= 0) continue;
        float3 q = i.p+R*t-float3(l.at);
        float r = length(float2(dot(q,float3(l.u))/length_squared(float3(l.u)),dot(q,float3(l.v))/length_squared(float3(l.v))));
        c += float3(l.color)*(k ? 0.22 : 1.25)*smoothstep(1.12,0.92,r)*mix(1.0,0.7,saturate(r));
    }
    c *= min(F*2.6,0.35)*mix(0.35,1.0,lid);
    return float4(c*scene.exposure*saturate(i.open*1.4)*tints[i.who].lit,0);
}

// ---- hair: short strands rooted in the skin, so they move with it ----

struct Strand { uint a, b, c; float u, v; packed_float3 lay; float length, width, lift, kind; };
struct Hair { float4 at [[position]]; float3 p, along, glow, n; float4 seen; float t, luck, kind, cover; uint who [[flat]]; };

vertex Hair strand(uint v [[vertex_id]], uint id [[instance_id]], constant Counts& s [[buffer(0)]], constant Scene& scene [[buffer(1)]],
                   device const packed_float3* p [[buffer(2)]], device const packed_float3* n [[buffer(3)]], device const Lit* lit [[buffer(4)]],
                   device const Strand* strands [[buffer(5)]], device const Tint* tints [[buffer(6)]]) {
    device const Strand& h = strands[id%s.strands];
    uint who = id/s.strands, o = who*s.keep;
    float w = 1-h.u-h.v;
    float3 a = p[o+h.a], b = p[o+h.b], c = p[o+h.c];
    float3 N = normalize(w*float3(n[o+h.a])+h.u*float3(n[o+h.b])+h.v*float3(n[o+h.c]));
    bool lash = h.kind > 0.5 && h.kind < 1.5;
    float3 flat = normalize(h.lay.x*(b-a)+h.lay.y*(c-a)+h.lay.z*(lash ? normalize(cross(b-a,c-a)) : N));
    float t = float(v/2)/3, length_ = h.length*(lash ? 0.86*tints[who].lashes : 1);
    float3 up = lash ? flat : normalize(mix(flat,N,h.lift));
    float3 at = w*a+h.u*b+h.v*c+length_*(up*t+(flat-up)*t*t*0.5);
    if (lash) at.y += h.lift*length_*t*t;  // lashes curl up
    Hair out;
    out.along = normalize(up+(flat-up)*t+float3(0,lash ? 2*h.lift*t : 0,0));
    float3 place = tints[who].place, V = normalize(float3(scene.eye)-place-at);
    float4 q = scene.view*float4(a+place,1);  // from the root, so all of a strand agrees
    float pixel = 2*q.w/(scene.pixels.y*length(float3(scene.view[0].y,scene.view[1].y,scene.view[2].y)));  // one pixel here, in metres
    float wide = max(h.width,pixel*1.1);
    out.luck = hash(float3(id*0.37,id%97,3));
    at += normalize(cross(out.along,V))*(v&1 ? 0.5 : -0.5)*wide*(1-0.8*t*t);
    out.p = at;
    out.at = scene.view*float4(at+place,1);
    out.t = t;
    out.cover = saturate(h.width/wide*(lash ? (h.lift > 0 ? 3.6 : 1.5) : 2.2))*(1-0.6*t*t);
    out.n = N;
    out.kind = h.kind;
    out.glow = w*float3(lit[o+h.a].glow.rgb)+h.u*float3(lit[o+h.b].glow.rgb)+h.v*float3(lit[o+h.c].glow.rgb);
    out.seen = w*float4(lit[o+h.a].seen)+h.u*float4(lit[o+h.b].seen)+h.v*float4(lit[o+h.c].seen);
    out.who = who;
    if ((h.kind > 2.5 && fract(out.luck*57) > tints[who].stubble) || (h.kind > 1.5 && h.kind < 2.5 && fract(out.luck*57) > tints[who].brows)) out.at = float4(0,0,-9,1);
    return out;
}

struct Thin { float4 color [[color(0),index(0)]], cover [[color(0),index(1)]]; };
fragment Thin strands(Hair i [[stage_in]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]]) {
    float3 T = normalize(i.along), V = normalize(float3(scene.eye)-float3(tints[i.who].place)-i.p), hair = shade(tints[i.who].hair)*(0.45+0.6*fract(i.luck*91));  // brows are darker than hair
    if (i.kind > 0.5 && i.kind < 1.5) hair = min(hair*0.3,float3(0.010,0.008,0.007));  // lashes are darker
    float3 out = hair*i.glow/M_PI_F*mix(0.45,1.15,i.t);
    for (uint k = 0; k < 4; ++k) {
        constant Light& l = scene.lights[k];
        float3 d = float3(l.at)-i.p;
        float r = length(d);
        d /= r;
        float power = 4*length(cross(float3(l.u),float3(l.v)))/(r*r);
        float along = dot(T,normalize(d+V)), across = sqrt(max(0.f,1-along*along));
        float face = smoothstep(-0.35,0.3,dot(i.n,d));
        out += float3(l.color)*power*i.seen[k]*face*(i.kind > 0.5 && i.kind < 1.5 ? 0.25 : 1.0)*(0.0040*pow(across,110)+0.24*hair*pow(across,16)+0.0012*pow(across,30));
    }
    return {float4(mix(wall(i.at.xy,scene),out*scene.exposure,tints[i.who].lit),1),float4(i.cover)};
}

// ---- hairstyles: strands made by hair.hpp for the average head, hung on this one ----

struct Hung { packed_half3 from; ushort at; uchar4 seen; };
constant uint Piece = 7;  // as in hair.hpp

kernel void hang(device const Hung* h [[buffer(0)]], device const packed_float3* p [[buffer(1)]], device const float4* weights [[buffer(2)]],
                 device const Bone* bones [[buffer(3)]], device packed_float3* out [[buffer(4)]], device const uint* place [[buffer(5)]], device const packed_float3* mean [[buffer(6)]], constant packed_float3& sway [[buffer(7)]], constant uint& Points [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    // Where the hair would be if it hung on this point of the head, or on those its neighbours hang on: the average
    float3 mine = float3(half3(h[id].from))/16+float3(mean[h[id].at]), sum = 0;
    int k = id%Points;
    for (int j = -2; j <= 2; j += 2) {
        uint at = h[int(id)+clamp(k+j,0,int(Points)-1)-k].at;
        float3 d = mine-float3(mean[at]), q = 0;
        float4 w = weights[at];
        for (uint b = 0; b < 2; ++b) q += w[b]*(d.x*float3(bones[b].x)+d.y*float3(bones[b].y)+d.z*float3(bones[b].z));
        sum += (float3(p[place[at]])+q/max(w.x+w.y,1e-3))/3;
    }
    float t = float(k)/(Points-1);
    out[id] = sum+float3(sway)*t*t;
}

static float bell(float b, float x) { return exp(-x*x/(2*b*b))/(b*2.5066); }
// Light on a hair: off its surface, through it, and back from its far side (Marschner 2003, in Karis' 2016 short form)
static float3 fibre(float3 T, float3 V, float3 L, float3 color, float rough, float back) {
    float vl = dot(V,L), sl = dot(T,L), sv = dot(T,V), cd = cos(0.5*abs(asin(clamp(sv,-1.f,1.f))-asin(clamp(sl,-1.f,1.f))));
    float3 lp = L-sl*T, vp = V-sv*T;
    float cp = dot(lp,vp)/sqrt(dot(lp,lp)*dot(vp,vp)+1e-4), ch = sqrt(saturate(0.5+0.5*cp)), a = rough*rough, sum = sl+sv;
    auto F = [](float c) { return 0.046+0.954*pow(1-saturate(c),5); };
    float sa = sin(-0.07), ca = cos(-0.07), shift = 2*sa*(ca*ch*sqrt(max(0.f,1-sv*sv))+sa*sv);
    float3 out = bell(a*1.414*max(ch,0.15),sum-shift)*0.060*ch*min(F(sqrt(saturate(0.5+0.5*vl))),0.14);
    float n = 1.19/cd+0.36*cd, k = 1/n, h = ch*(1+k*(0.6-0.8*cp)), f = F(cd*sqrt(saturate(1-h*h)));
    out += bell(a*0.5,sum-0.035)*exp(-3.65*cp-3.98)*(1-f)*(1-f)*pow(color,float3(0.5*sqrt(saturate(1-h*h*k*k))/cd))*back;
    f = F(cd*0.5);
    out += bell(a*2,sum-0.14)*exp(17*cp-16.78)*(1-f)*(1-f)*f*pow(color,float3(0.8/cd));
    return out;
}
kernel void gild(device const packed_float3* p [[buffer(0)]], device const Hung* h [[buffer(1)]], constant Scene& scene [[buffer(2)]],
                 constant Tint& tint [[buffer(3)]], device half4* out [[buffer(4)]], constant uint& Points [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    uint k = id%Points, hair = id/Points;
    float luck = hash(float3(hair*0.37,hair%97,3)), t = float(k)/(Points-1);
    float3 at = p[id], V = normalize(float3(scene.eye)-float3(tint.place)-at);
    float3 T = normalize(float3(p[id+(k+1 < Points ? 1 : 0)])-float3(p[id-(k > 0 ? 1 : 0)])+1e-9);
    T = normalize(T+0.10*(fract(luck*37)-0.5)*V);
    float3 color = float3(tint.hair)*(0.75+0.5*fract(luck*91))*mix(0.85,1.15,t), sum = 0, round = normalize(V-T*dot(V,T));
    float4 past = float4(h[id].seen)/255;
    float grey = max(dot(color,float3(0.3,0.6,0.1)),1e-3);
    for (uint i = 0; i < 4; ++i) {
        constant Light& l = scene.lights[i];
        float3 d = float3(l.at)-at;
        float r = length(d), seen = past[min(i,2u)];
        d /= r;
        float3 power = float3(l.color)*(i > 1 ? 1.6 : 4.0)*length(cross(float3(l.u),float3(l.v)))/(r*r)*seen;
        sum += power*(fibre(T,V,d,color,0.29,seen)*M_PI_F*0.55+sqrt(color)*saturate((dot(round,d)+1)/4)/M_PI_F*pow(color/grey,float3(1-seen))*0.55*mix(0.3f,1.f,saturate(grey*4)));
    }
    out[id] = half4(half3((sum+color*float3(scene.sky)*past.w*2.2)*scene.exposure),half(luck));
}

struct Lock { float4 at [[position]]; half3 glow; half cover; };
// Hair is drawn in pieces, furthest first: order lists them
struct Cut { uint points; float width, cover; };
vertex Lock lock(uint v [[vertex_id]], uint id [[instance_id]], constant Scene& scene [[buffer(0)]], constant Tint& tint [[buffer(1)]],
                 device const packed_float3* p [[buffer(2)]], device const half4* glow [[buffer(3)]], constant Cut& cut [[buffer(4)]], device const uint* order [[buffer(5)]]) {
    uint pieces = (cut.points-1)/Piece, first = order[id]/pieces*cut.points, k = order[id]%pieces*Piece+v/2, i = first+k;
    float3 at = p[i], along = normalize(float3(p[first+min(k+1,cut.points-1)])-float3(p[first+(k > 0 ? k-1 : 0)])+1e-9);
    float3 V = normalize(float3(scene.eye)-float3(tint.place)-at);
    Lock o;
    float4 q = scene.view*float4(at+float3(tint.place),1);
    float pixel = 2*q.w/(scene.pixels.y*length(float3(scene.view[0].y,scene.view[1].y,scene.view[2].y)));
    float wide = max(cut.width,pixel*1.15), t = float(k)/(cut.points-1);
    at += normalize(cross(along,V))*(v&1 ? 0.5 : -0.5)*wide;
    o.at = scene.view*float4(at+float3(tint.place),1);
    o.glow = half3(mix(wall(onScreen(o.at,scene),scene),float3(glow[i].rgb),tint.lit));
    o.cover = half(saturate(cut.cover*cut.width/wide)*smoothstep(1.04,0.70,t)*smoothstep(-0.02,0.06,t));
    return o;
}

fragment Thin locks(Lock i [[stage_in]]) { return {float4(float3(i.glow),1),float4(i.cover)}; }

// The crowd's hair: a few wide strands of the same styles
struct Few { uint hairs, points, keep; float width; };
vertex Lock tuft(uint v [[vertex_id]], uint id [[instance_id]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]],
                 device const packed_float3* p [[buffer(2)]], device const Hung* h [[buffer(3)]], constant Few& few [[buffer(4)]],
                 device const uint* people [[buffer(5)]], device const Bone* bones [[buffer(6)]]) {
    uint who = people[id/few.hairs], k = v/2, first = id%few.hairs*few.points;
    device const Tint& tint = tints[who];
    device const Bone& b = bones[who*4+1];
    auto at = [&](uint k) {
        float3 d = float3(half3(h[first+k].from))/16;
        return float3(p[who*few.keep+h[first+k].at])+d.x*float3(b.x)+d.y*float3(b.y)+d.z*float3(b.z);
    };
    float3 q = at(k), T = normalize(at(min(k+1,few.points-1))-at(k > 0 ? k-1 : 0)+1e-9), V = normalize(float3(scene.eye)-float3(tint.place)-q);
    float luck = hash(float3(id%few.hairs,3,7)), t = float(k)/(few.points-1);
    float4 past = float4(h[first+k].seen)/255;
    float3 color = float3(tint.hair)*(few.width < 0.0009 ? 0.72+0.56*luck : 0.85+0.3*luck), sum = color*float3(scene.sky)*past.w*2.2;
    for (uint i = 0; i < 3; ++i) {
        constant Light& l = scene.lights[i];
        float3 d = float3(l.at)-q;
        float r = length(d);
        d /= r;
        float a = dot(T,normalize(d+V)), across = 1-a*a;
        sum += float3(l.color)*4*length(cross(float3(l.u),float3(l.v)))/(r*r)*past[min(i,2u)]*(0.16*color+0.008*pow(across,24));
    }
    Lock o;
    o.at = scene.view*float4(q+float3(tint.place)+normalize(cross(T,V))*(v&1 ? 0.5 : -0.5)*few.width*(0.7+0.6*luck)*(1-0.7*t*t),1);
    o.glow = half3(mix(wall(onScreen(o.at,scene),scene),sum*scene.exposure,tint.lit));
    o.cover = 1;
    return o;
}

// ---- backdrop and finish ----

struct Screen { float4 at [[position]]; float2 uv; };
vertex Screen screen(uint v [[vertex_id]]) {
    float2 q = float2((v<<1)&2,v&2);
    return {float4(q*2-1,0.9999,1),float2(q.x,1-q.y)};
}
fragment float4 backdrop(Screen i [[stage_in]], constant Scene& s [[buffer(0)]]) {
    return float4(wall(i.at.xy,s),1);
}
// Troy Sobotka's AgX, in Benjamin Wrensch's short form
static float3 film(float3 c) {
    c = float3x3(float3(0.842479062253094,0.0423282422610123,0.0423756549057051),float3(0.0784335999999992,0.878468636469772,0.0784336),float3(0.0792237451477643,0.0791661274605434,0.879142973793104))*c;
    float3 x = saturate((log2(max(c,1e-10))+12.47393)/(12.47393+4.026069)), y = x*x, z = y*y;
    c = 15.5*z*y-40.14*z*x+31.96*z-6.868*y*x+0.4298*y+0.1191*x-0.00232;
    c = pow(max(c,0),float3(1.46));
    c = mix(float3(dot(c,float3(0.2126,0.7152,0.0722))),c,1.20);
    return saturate(float3x3(float3(1.19687900512017,-0.0528968517574562,-0.0529716355144438),float3(-0.0980208811401368,1.15190312990417,-0.0980434501171241),float3(-0.0990297440797205,-0.0989611768448433,1.15107367264116))*c);
}
// How far from sharp something is, in pixels: a portrait lens, wide open, focused on the eyes
static float blur(float depth, constant Scene& s) {
    if (depth >= 0.99989) return 0;  // the wall has nothing to blur
    float d = 0.05005/(1.001-depth);
    return min(max(s.near,0.07f)*abs(d-s.sharp)/d*s.pixels.y*0.052,s.pixels.y*0.0055);
}
// Not a number, or endless. Asked of the bits: fast maths takes it for granted that there are none.
static bool broken(float3 c) { return any((as_type<uint3>(c)&0x7f800000) == 0x7f800000); }
fragment float4 finish(Screen i [[stage_in]], texture2d<float> image [[texture(0)]], depth2d<float> away [[texture(1)]], constant Scene& s [[buffer(0)]]) {
    uint2 at = uint2(i.at.xy), last = uint2(s.pixels)-1;
    float3 c = image.read(at).rgb;
    bool lost = broken(c);  // then its neighbours fill it in, instead of it spoiling them
    c = lost ? 0 : clamp(c,0,6);
    float photo = max(s.near,0.4f);
    {
        float self = away.read(at), mine = blur(self,s), all = lost ? 0 : 1/(1+max(c.x,max(c.y,c.z))), turn = 6.283*hash(float3(i.at.xy,3));
        c *= all;
        float reach = max(mine,s.pixels.y*0.0022*max(s.near,0.5f));
        uint taps = s.near > 0 ? 14 : 7;
        for (uint k = 0; k < taps; ++k) {
            float r = sqrt((k+0.5)/taps)*reach, a = k*2.39996+turn;
            uint2 q = uint2(clamp(int2(i.at.xy+r*float2(cos(a),sin(a))),int2(0),int2(last)));
            float far = away.read(q), other = blur(far,s);
            bool wall = far >= 0.99989;  // an outline out of focus is soft on both sides
            float w = saturate((wall ? (self >= 0.99989 ? r+1 : mine) : self >= 0.99989 ? other : min(other,mine+1))-r+0.5);
            float3 there = image.read(q).rgb;
            if (broken(there)) continue;
            there = clamp(there,0,6);
            if (lost) w = 1;
            w /= 1+max(there.x,max(there.y,there.z));  // or one glint fills the whole lens
            c += w*there;
            all += w;
        }
        c /= max(all,1e-6);
    }
    c = film(c);
    float light = dot(c,float3(0.3,0.6,0.1));
    c = mix(c,c*c*(3-2*c),0.30*photo);
    float grain = hash(float3(i.at.xy,s.time))+hash(float3(i.at.yx,s.time+3))-1;
    return float4(c+grain*mix(0.003,0.016*(1-0.6*light),photo),1);
}

// ---- the photo look (photo.hpp) ----

struct Place { float2 corner, size; float much; };
constant int Fold = 4;
static uint folded(uint2 p, uint c, uint width) { return ((p.y/Fold)*(width/Fold)+p.x/Fold)*Fold*Fold*3+c*Fold*Fold+(p.y%Fold)*Fold+p.x%Fold; }
kernel void photo_ask(texture2d<float> picture [[texture(0)]], device half* to [[buffer(0)]], constant Place& at [[buffer(1)]], constant uint2& size [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    constexpr sampler s(filter::linear,address::clamp_to_edge,coord::pixel);
    float3 c = picture.sample(s,at.corner+(float2(p)+0.5)*at.size/float2(size)).rgb;
    for (uint k = 0; k < 3; ++k) to[folded(p,k,size.x)] = half(c[k]);
}
// It works in blocks of 4 pixels and leaves a faint weave that repeats with them: averaging pixels 2 apart cancels exactly that
kernel void photo_answer(texture2d<float,access::write> change [[texture(0)]], device const half* from [[buffer(0)]], constant uint2& size [[buffer(1)]], uint2 p [[thread_position_in_grid]]) {
    float3 c = 0;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        uint2 q = uint2(clamp(int2(p)+2*int2(x,y),int2(0),int2(size)-1));
        float w = (x ? 0.25 : 0.5)*(y ? 0.25 : 0.5);
        for (uint k = 0; k < 3; ++k) c[k] += w*float(from[folded(q,k,size.x)]);
    }
    change.write(float4(c,1),p);
}
fragment float4 photo(Screen i [[stage_in]], texture2d<float> picture [[texture(0)]], texture2d<float> change [[texture(1)]], depth2d<float> away [[texture(2)]], constant Place& at [[buffer(0)]]) {
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    float2 p = i.at.xy, q = (p-at.corner)/at.size;
    float3 c = picture.read(uint2(p)).rgb;
    float2 edge = min(q,1-q);
    float w = at.much*smoothstep(0,0.09,edge.x)*smoothstep(0,0.03,q.y)*smoothstep(0,0.12,1-q.y);
    if (w <= 0) return float4(c,1);
    // Only the person: the wall keeps its own colour, and the outline fades from one to the other
    float in = 0;
    int2 last = int2(away.get_width(),away.get_height())-1;
    for (uint k = 0; k < 12; ++k) {
        float a = k*2.39996, r = sqrt((k+0.5)/12)*0.018*at.size.y;
        in += away.read(uint2(clamp(int2(p+r*float2(cos(a),sin(a))),int2(0),last))) < 0.99989;
    }
    return float4(saturate(c+w*smoothstep(0.35,0.95,in/12)*change.sample(s,q).rgb),1);
}
