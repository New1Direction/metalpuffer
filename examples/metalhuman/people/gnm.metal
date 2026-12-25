// GNM on the GPU: build faces, light them with ray tracing, draw them. Built after gnm.hpp's data layout.
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Counts { uint identity, expression, regions, keep, people, strands, dress; };
struct Bone { packed_float3 x, y, z, t; };  // a point p goes to x*p.x+y*p.y+z*p.z+t
struct Light { packed_float3 at, u, v, color; };  // a rectangle: centre, half sides, brightness
struct Scene { float4x4 view; packed_float3 eye; float time; Light lights[4]; packed_float3 sky; float exposure; float2 pixels; float focus, blur; float fade, pad[3]; };
constant bool close [[function_constant(0)]];  // someone near enough for pores and freckles
struct Look { float lips, lash, tooth, part, irisX, irisY; };
struct Tint { packed_float3 skin; float blood; packed_float3 iris; float freckles; packed_float3 hair; float stubble; float gloss, seed, hairs, brows; packed_float3 shirt; float lit; packed_float3 place; float full; };

// ---- where things are on the average head ----

// Where hair grows on the average head: 1 on the scalp, falling to 0 over the hairline
static float scalp(float3 r) {
    float x = abs(r.x);
    float line = r.z > 0.02 ? mix(0.318f,0.376f,smoothstep(0.045f,0.098f,r.z)) : mix(0.248f,0.318f,smoothstep(-0.055f,0.02f,r.z));
    line -= 0.012*smoothstep(0.05,0.066,x)*smoothstep(0.02,0.045,r.z);
    return smoothstep(-0.006,0.008,r.y-line);
}
static float beard(float3 r) {
    float x = abs(r.x);
    float cheek = mix(0.232f,0.262f,smoothstep(0.03f,0.068f,x));
    float jaw = smoothstep(cheek+0.008,cheek-0.012,r.y)*smoothstep(0.150,0.185,r.y)*smoothstep(0.015,0.045,r.z);
    float lip = smoothstep(0.036,0.026,x)*smoothstep(0.252,0.247,r.y)*smoothstep(0.236,0.240,r.y)*step(0.1,r.z);
    return max(jaw,lip*(close ? 1.0 : 0.45));  // a coarse mesh smears a moustache
}

static float brow(float3 r) {
    float x = (abs(r.x)-0.0125)/0.044;
    if (x < -0.05 || x > 1 || r.z < 0.06) return 0;
    float mid = 0.3185+0.0085*sin(saturate(x)*2.25)-0.0035*x, half_ = mix(0.0034,0.0010,smoothstep(0.3,1.0,x));
    return smoothstep(half_*1.35,half_*0.5,abs(r.y-mid))*smoothstep(-0.05,0.12,x);
}
// A crew-neck shirt: everything below the base of the neck
static float shirt(float3 r) {
    float ring = length(float2(r.x*0.90,r.z+0.004));
    return smoothstep(-0.0012,0.0012,min(ring-0.062,0.176-0.80*max(0.f,r.z)+0.10*max(0.f,-r.z)-r.y));
}

// ---- the model: average face + identity shapes + expression shapes, then four joints ----

// How far hair stands off the scalp, in metres: an even layer, plus a fuller, lumpier one for some people
static float thick(float3 r, uint v, device const Tint& t) {
    float cap = scalp(r), luck = fract(sin(v*12.99)*4375.5);
    float inside = cap*smoothstep(0.0,0.030,r.y-0.012-(r.z > 0.02 ? mix(0.318f,0.376f,smoothstep(0.045f,0.098f,r.z)) : mix(0.248f,0.318f,smoothstep(-0.055f,0.02f,r.z)))+0.012);
    float lumps = 0.80+0.45*sin(r.x*150+t.seed*7+2*sin(r.z*90))*sin(r.y*130+t.seed*3)*sin(r.z*140+t.seed);
    return cap*t.hairs*mix(0.0020,0.0050,smoothstep(0.33,0.39,r.y))*(0.85+0.3*luck)+t.full*inside*(lumps+0.10*luck)*mix(0.55,1.0,smoothstep(0.30,0.385,r.y));
}

kernel void neutral(constant Counts& s [[buffer(0)]], device const uint* keep [[buffer(1)]], device const packed_float3* mean [[buffer(2)]],
                    device const packed_float3* basis [[buffer(3)]], device const float* who [[buffer(4)]],
                    device packed_float3* out [[buffer(5)]], device const Tint* tints [[buffer(6)]], device const Look* look [[buffer(7)]],
                    uint2 id [[thread_position_in_grid]]) {
    uint v = keep[id.x];
    float3 p = mean[v];
    device const packed_float3* b = basis+v*s.identity;
    device const float* w = who+id.y*s.identity;
    for (uint k = 0; k < s.identity; ++k) p += w[k]*float3(b[k]);
    float3 r = mean[v];
    if (s.dress && look[v].part == 0) {  // hair and cloth have some thickness
        p += normalize(r-float3(0,0.30,-0.012))*thick(r,v,tints[id.y]);
        p += normalize(float3(r.x,0.05,r.z+0.004))*shirt(r)*0.0035;
    }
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
                  device const packed_float3* mean [[buffer(7)]], uint id [[thread_position_in_grid]]) {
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
        for (uint i = 0; i < 16; ++i) {
            float2 a = (float2(i%4,i/4)+0.5+0.35*float2(sin(i*2.4),cos(i*2.4)))/2-1;
            float3 d = float3(l.at)+a.x*float3(l.u)+a.y*float3(l.v)-P;
            float r = length(d);
            d /= r;
            float c = dot(N,d), f = max(c,0.f)*abs(dot(across,d))/(r*r);
            all += 1;
            if (c < -0.25) continue;
            if (any.intersect(ray(P,d,0,r),mesh).type != intersection_type::none) continue;
            seen += 1;
            sum += float3(l.color)*f*area/16;
        }
        lamps[k] = seen/all;
        // Thin parts, ears and nostrils, let light through from behind.
        float3 d = float3(l.at)-float3(p[id]);
        float r = length(d);
        d /= r;
        if (dot(N,d) < 0 && thin) {
            auto hit = nearest.intersect(ray(float3(p[id])-N*6e-4,d,0,0.03),mesh);
            if (hit.type != intersection_type::none)
                sum += float3(l.color)*area/(r*r)*0.35*exp(-hit.distance*float3(170,800,1300));
        }
    }
    float open = 0;
    for (uint i = 0; i < 64; ++i) {
        float y = 1-(i+0.5)/32, a = i*2.39996323;
        float3 d = float3(sqrt(1-y*y)*cos(a),y,sqrt(1-y*y)*sin(a));
        float c = dot(N,d);
        if (c <= 0 || any.intersect(ray(P,d,0,0.5),mesh).type != intersection_type::none) continue;
        open += c/16;
        sum += float3(scene.sky)*(0.65+0.35*d.y)*c*4*M_PI_F/64;
    }
    out[id] = {half4(float4(sum,open)),half4(lamps)};
}

// Light spreads under skin before it comes out again: red furthest, blue least.
kernel void spread(device const uint* first [[buffer(0)]], device const uint* list [[buffer(1)]], device const packed_float3* p [[buffer(2)]],
                   device const Lit* in [[buffer(3)]], device Lit* out [[buffer(4)]], device const Look* look [[buffer(5)]],
                   device const uint* keep [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    Lit me = in[id];
    if (look[keep[id]].part == 0) {
        float3 sum = float3(me.glow.rgb), all = 1;
        float4 seen = float4(me.seen);
        float n = 1;
        for (uint i = first[id]; i < first[id+1]; ++i) {
            uint o = list[i];
            float d = distance(float3(p[id]),float3(p[o]))/1e-3;
            float3 w = exp(-d*d/(2*float3(2.6*2.6,1.3*1.3,0.9*0.9)));
            sum += w*float3(in[o].glow.rgb);
            all += w;
            seen += float4(in[o].seen);
            ++n;
        }
        me.glow.rgb = half3(sum/all);
        me.seen = half4(seen/n);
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

static float3 room(float3 d) { return mix(float3(0.010,0.011,0.013),float3(0.035,0.038,0.045),smoothstep(-0.4,0.9,d.y)); }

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
static float3 highlights(float3 P, float3 N, float3 V, constant Scene& s, float rough, float4 seen) {
    float3 R = reflect(-V,N), sum = 0;
    for (uint k = 0; k < 4; ++k) {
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
    float3 p, n, rest, glow;
    float4 seen;
    float open;
    float4 look;  // lips, lash line, tooth, part
    float2 iris;
    uint who [[flat]];
};

vertex Point face(uint v [[vertex_id]], uint who [[instance_id]], constant Counts& s [[buffer(0)]], constant Scene& scene [[buffer(1)]],
                  device const packed_float3* p [[buffer(2)]], device const packed_float3* n [[buffer(3)]], device const Lit* lit [[buffer(4)]],
                  device const uint* keep [[buffer(5)]], device const packed_float3* mean [[buffer(6)]], device const Look* look [[buffer(7)]], device const Tint* tints [[buffer(8)]]) {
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
    o.at = scene.view*float4(o.p+float3(tints[who].place),1);
    o.who = who;
    return o;
}

fragment float4 skin(Point i [[stage_in]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]],
                     texture3d<float> pores [[texture(0)]]) {
    device const Tint& tint = tints[i.who];
    float3 N = normalize(i.n), V = normalize(float3(scene.eye)-float3(tint.place)-i.p), r = i.rest;
    int part = int(i.look.w+0.5);
    float away = distance(float3(scene.eye),i.p+float3(tint.place));
    float3 color, gleam;
    if (part == 1) {  // eyeball: white, iris, pupil
        float a = length(i.iris), turn = atan2(i.iris.y,i.iris.x);
        float veins = pow(layers(float3(i.iris*3,tint.seed)*4),4)*smoothstep(1.2,3.2,a);
        float3 white = float3(0.50,0.47,0.45)*mix(float3(1),float3(0.95,0.55,0.48),saturate(veins*2+0.25*smoothstep(1.6,3.6,a)));
        float threads = 0.55*noise(float3(cos(turn),sin(turn),a*0.12)*22+tint.seed)+0.45*noise(float3(cos(turn),sin(turn),a*0.3)*48+tint.seed);
        float3 iris = float3(tint.iris)*(0.35+1.5*threads)*mix(1.f,0.75f,smoothstep(0.5,0.95,a));
        iris = mix(iris,float3(tint.iris)*float3(1.35,1.0,0.6),0.45*smoothstep(0.62,0.42,a+0.12*threads));
        iris *= smoothstep(0.36,0.44,a);
        iris *= 1-0.75*smoothstep(0.80,1.0,a);
        color = mix(iris,white,smoothstep(0.93,1.10,a));
        // the cornea bends light onto the far side of the iris
        gleam = 0;
        float3 out = color*i.glow/M_PI_F*mix(0.55f,1.0f,saturate(i.open));
        return float4(out*scene.exposure*tint.lit,away);
    }
    if (part == 3) color = mix(float3(0.42,0.13,0.12),float3(0.44,0.405,0.34),smoothstep(0.35,0.65,i.look.z));
    else if (part == 4) color = float3(0.42,0.14,0.13)*(0.8+0.4*noise(r*2500));
    else {
        float3 q = r+tint.seed*0.37;
        float blotch = close ? layers(q*90)-0.5 : noise(q*110)*0.6-0.3, fine = close ? layers(q*420)-0.5 : 0;
        color = float3(tint.skin)*(1+0.22*blotch+0.16*fine);
        float x = abs(r.x);
        float cheek = exp(-(pow((x-0.040)/0.018,2)+pow((r.y-0.262)/0.016,2)))*step(0.05,r.z);
        float nose = exp(-(pow(x/0.016,2)+pow((r.y-0.266)/0.012,2)))*smoothstep(0.115,0.135,r.z);
        float ear = smoothstep(0.074,0.082,x)*step(0.24,r.y);
        float red = saturate(0.55*cheek+0.65*nose+0.6*ear+0.25*blotch)*tint.blood;
        color *= mix(float3(1),float3(1.12,0.72,0.68),red);
        float shade = exp(-(pow((x-0.030)/0.015,2)+pow((r.y-0.291)/0.006,2)))*step(0.08,r.z);  // under the eyes
        color *= 1-float3(0.16,0.22,0.17)*shade;
        float spots = !close || tint.freckles == 0 ? 0 : smoothstep(0.42,0.18,dots(q*330))*smoothstep(0.45,0.62,layers(q*140))*tint.freckles*step(0.05,r.z)*exp(-pow((r.y-0.272)/0.03,2));
        color *= 1-float3(0.35,0.5,0.6)*spots;
        float lips = smoothstep(0.35,0.75,i.look.x+0.08*fine);
        float3 lip = float3(tint.skin)*mix(float3(1.0,0.60,0.56),float3(0.92,0.70,0.68),saturate(1-3*tint.skin[1]));
        color = mix(color,lip*(1+0.3*fine),lips*0.85);
        float strands = 0.5+0.5*noise(float3(r.x*1500,r.y*320,r.z*320)+tint.seed);
        float cap = scalp(r), cloth = shirt(r);
        color = mix(color,color*0.4+float3(tint.hair)*0.4,saturate(tint.stubble*beard(r)*(0.75f+0.5f*fine)));
        color = mix(color,float3(tint.hair)*(0.6+0.9*strands),saturate(tint.brows*brow(r)*(close ? 0.25+0.6*strands : 1.2)));
        color = mix(color,float3(tint.hair)*(0.35+1.1*strands),smoothstep(0.40,0.85,cap+0.45*(strands-0.5))*mix(0.35f,1.f,smoothstep(0.05,0.3,tint.hairs)));
        color *= 1-0.7*i.look.y;  // the lash line
        if (close) {
            constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat,max_anisotropy(4));
            float4 g = pores.sample(tile,q/0.012), h = pores.sample(tile,q.yzx/0.029+0.3);
            float3 slope = 40*(g.xyz/0.012+0.8*h.zxy/0.029);
            color *= 1+0.10*g.w;
            N = normalize(N-(slope-N*dot(slope,N))*mix(4.2e-5,6.0e-5,lips)*mix(0.6f,1.f,step(0.05,r.z)));
        }
        gleam = float3(lips,cap,cloth);
        if (cloth > 0.5) {
            float2 k = float2(atan2(r.x,r.z)*95,r.y*900);
            color = float3(tint.shirt)*(0.75+0.35*noise(float3(k,0)*1.7)+0.12*sin(k.x*6.28)*sin(k.y));
        }
    }
    bool wet = part != 0;
    float3 glow = i.glow;
    float3 key = normalize(float3(scene.lights[0].at)-i.p);
    glow *= 1+0.9*dot(N-normalize(i.n),key)*i.seen[0];  // the fine surface catches the main lamp
    float edge = pow(1-saturate(dot(N,V)),5), F = mix(0.028,1.0,edge*(wet ? 1 : 0.28));
    float3 s = wet ? 0.8*highlights(i.p,N,V,scene,0.22,i.seen)*F
                   : (1-0.92*smoothstep(0.3,0.7,max(gleam.y,gleam.z)))*tint.gloss*(close ? 0.70*highlights(i.p,N,V,scene,0.56,i.seen)+0.30*highlights(i.p,N,V,scene,mix(0.37,0.27,gleam.x),i.seen)
                                                                                      : highlights(i.p,N,V,scene,0.50,i.seen))*F;
    float3 mirror = room(reflect(-V,N))*F*i.open;
    float3 out = color*glow/M_PI_F*(1-F)+s+mirror;
    out *= smoothstep(0.070,0.150,r.y)*smoothstep(0.128,0.080,abs(r.x));  // the bust ends in the dark
    return float4(out*scene.exposure*tint.lit,away);
}

// The clear front of the eye: reflections only
fragment float4 cornea(Point i [[stage_in]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]]) {
    float3 N = normalize(i.n), V = normalize(float3(scene.eye)-float3(tints[i.who].place)-i.p);
    float F = 0.03+0.97*pow(1-saturate(dot(N,V)),5);
    float3 c = reflection(i.p,reflect(-V,N),scene,0.02,i.seen)*min(F,0.35);
    return float4(c*scene.exposure*saturate(i.open*1.4)*tints[i.who].lit,0);
}

// ---- hair: short strands rooted in the skin, so they move with it ----

struct Strand { uint a, b, c; float u, v; packed_float3 lay; float length, width, lift, kind; };
struct Hair { float4 at [[position]]; float3 p, along, glow, n; float4 seen; float t, luck, kind; uint who [[flat]]; };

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
    float t = float(v/2)/3, longer = h.kind < 0.5 ? tints[who].hairs : 1;
    float curl = h.kind < 0.5 ? saturate(tints[who].full*30) : 0;
    float3 up = lash ? flat : normalize(mix(flat,N,mix(h.lift,0.8,curl)));
    if (curl > 0) flat = normalize(flat+curl*(float3(hash(float3(id,1,2)),hash(float3(id,3,4)),hash(float3(id,5,6)))*2-1));
    float3 at = w*a+h.u*b+h.v*c+h.length*longer*(up*t+(flat-up)*t*t*0.5);
    if (lash) at.y += h.lift*h.length*t*t;  // lashes curl up
    Hair out;
    out.along = normalize(up+(flat-up)*t+float3(0,lash ? 2*h.lift*t : 0,0));
    float3 place = tints[who].place, V = normalize(float3(scene.eye)-place-at);
    float4 q = scene.view*float4(a+place,1);  // from the root, so all of a strand agrees
    float pixel = 2*q.w/(scene.pixels.y*length(float3(scene.view[0].y,scene.view[1].y,scene.view[2].y)));  // one pixel here, in metres
    float wide = max(h.width,pixel*(h.kind < 0.5 ? 0.7 : 0.5));
    out.luck = hash(float3(id*0.37,id%97,3));
    at += normalize(cross(out.along,V))*(v&1 ? 0.5 : -0.5)*wide*(1-0.8*t*t);
    out.p = at;
    out.at = scene.view*float4(at+place,1);
    out.t = t;
    out.n = N;
    out.kind = h.kind;
    out.glow = w*float3(lit[o+h.a].glow.rgb)+h.u*float3(lit[o+h.b].glow.rgb)+h.v*float3(lit[o+h.c].glow.rgb);
    out.seen = w*float4(lit[o+h.a].seen)+h.u*float4(lit[o+h.b].seen)+h.v*float4(lit[o+h.c].seen);
    out.who = who;
    if (out.luck > h.width/wide*(lash ? 2.2 : 1.4) || (h.kind < 0.5 && tints[who].hairs < 0.05) || (h.kind > 2.5 && fract(out.luck*57) > tints[who].stubble) || (h.kind > 1.5 && h.kind < 2.5 && fract(out.luck*57) > tints[who].brows)) out.at = float4(0,0,-9,1);
    return out;
}

fragment float4 strands(Hair i [[stage_in]], constant Scene& scene [[buffer(0)]], device const Tint* tints [[buffer(1)]]) {
    float3 T = normalize(i.along), V = normalize(float3(scene.eye)-float3(tints[i.who].place)-i.p), hair = float3(tints[i.who].hair)*(0.65+0.7*fract(i.luck*91));
    if (i.kind > 0.5 && i.kind < 1.5) hair = min(hair*0.4,0.02);  // lashes are darker
    float sheen = i.kind < 0.5 ? 1 : 0.25;
    float3 out = hair*i.glow/M_PI_F*mix(0.45,1.15,i.t);
    for (uint k = 0; k < 4; ++k) {
        constant Light& l = scene.lights[k];
        float3 d = float3(l.at)-i.p;
        float r = length(d);
        d /= r;
        float power = 4*length(cross(float3(l.u),float3(l.v)))/(r*r);
        float along = dot(T,normalize(d+V)), across = sqrt(1-along*along);
        float face = smoothstep(-0.35,0.3,dot(i.n,d));
        out += float3(l.color)*power*i.seen[k]*face*(sheen*0.030*pow(across,110)+0.30*hair*pow(across,16)+sheen*0.010*pow(across,30));
    }
    return float4(out*scene.exposure*tints[i.who].lit,distance(float3(scene.eye),i.p+float3(tints[i.who].place)));
}

// ---- backdrop and finish ----

struct Screen { float4 at [[position]]; float2 uv; };
vertex Screen screen(uint v [[vertex_id]]) {
    float2 q = float2((v<<1)&2,v&2);
    return {float4(q*2-1,0.9999,1),float2(q.x,1-q.y)};
}
fragment float4 backdrop(Screen i [[stage_in]], constant Scene& s [[buffer(0)]]) {
    float2 d = (i.uv-float2(0.5,0.42))*float2(s.pixels.x/s.pixels.y,1);
    float3 c = mix(float3(0.050,0.056,0.066),float3(0.0045,0.005,0.0065),smoothstep(0.05,0.85,length(d)));
    return float4(c*s.fade,60);
}
// Out-of-focus blur: each pixel gathers the neighbours whose own blur reaches it. Alpha holds the distance.
static float spreadOf(float d, constant Scene& s) { return clamp(s.blur*(d-s.focus)/d,-1.f,1.f)*s.pixels.y*0.011; }
fragment float4 finish(Screen i [[stage_in]], texture2d<float> image [[texture(0)]], constant Scene& s [[buffer(0)]]) {
    constexpr sampler at(filter::linear,address::clamp_to_edge);
    float4 me = image.sample(at,i.uv);
    float mine = abs(spreadOf(me.a,s)), most = s.pixels.y*0.011*min(1.f,s.blur), n = 1;
    float3 c = min(me.rgb,6);
    float turn = 6.28*hash(float3(i.at.xy,1));
    for (int k = 1; k < 24 && most > 0.7; ++k) {
        float r = most*sqrt(k/24.0), a = k*2.39996323+turn;
        float4 q = image.sample(at,i.uv+r*float2(cos(a),sin(a))/s.pixels);
        float its = abs(spreadOf(q.a,s));
        if (q.a > me.a) its = min(its,mine+0.5);  // what is behind does not blur over what is in front
        float w = smoothstep(r-1,r+1,its);
        c += w*min(q.rgb,6);
        n += w;
    }
    c /= n;
    c = c*(2.51*c+0.03)/(c*(2.43*c+0.59)+0.14);  // film-like curve
    c = pow(saturate(c),1/2.2);
    return float4(c+(hash(float3(i.at.xy,s.time))-0.5)/255*1.5,1);
}
