// Draws the walkers: a modelled mannequin on the bones of their own physics bodies, on a running track.
// No physics here, and little GPU time: the trainer needs it.
#include <metal_stdlib>
using namespace metal;
#define WALKERS 5
#define CAPS 15
#define BONES 11
#define LANE 1.25f

struct Scene {
    float4 eye, right, up, forward;           // right.w: half width, up.w: half height at distance 1
    float4 sunRight, sunUp, center;           // the shadow map's axes, w: half size in metres. center.w: its depth
    float4 look[WALKERS];                     // x: fallen, y: reached the goal, z: highest point
    float4 bound[WALKERS];                    // sphere around each body
    float4 a[WALKERS*CAPS], b[WALKERS*CAPS];  // capsule ends, a.w: radius
    float4 bone[WALKERS*BONES*3];             // rows of each body's rotation and position
};
struct Point { packed_float3 p; packed_short4 n; packed_uchar4 bone, weight; };  // as in mannequin.py

constant float3 Sun = float3(-0.4016f,-0.4417f,0.8023f);
constant float3 Track = float3(0.420f,0.056f,0.026f), Paint = float3(0.90f,0.76f,0.66f);
constant float3 Low = float3(0.520f,0.105f,0.050f), High = float3(0.085f,0.012f,0.012f);

static float3 backdrop(float3 d) {
    return mix(Low,High,smoothstep(-0.03f,0.36f,d.z));
}
static float4 project(float3 p, constant Scene& s) {
    float3 v = p-s.eye.xyz;
    float z = dot(v,s.forward.xyz), near = 0.1f;
    return float4(dot(v,s.right.xyz)/s.right.w,dot(v,s.up.xyz)/s.up.w,z-near,z);
}
// Position in the shadow map: xy as texture coordinates, z as depth.
static float3 sunward(float3 p, constant Scene& s) {
    float3 v = p-s.center.xyz;
    return float3(0.5f+0.5f*dot(v,s.sunRight.xyz)/s.sunRight.w,0.5f-0.5f*dot(v,s.sunUp.xyz)/s.sunUp.w,0.5f-0.5f*dot(v,Sun)/s.center.w);
}
static float grain(float2 at) { return fract(52.9829189f*fract(dot(at,float2(0.06711056f,0.00583715f)))); }
static float2 spread(int i, int n, float turn) {
    float r = sqrt((float(i)+0.5f)/float(n)), t = 2.39996323f*float(i)+2*M_PI_F*turn;
    return r*float2(cos(t),sin(t));
}
constexpr sampler Texel(coord::normalized,filter::nearest,address::clamp_to_edge);
constexpr sampler Compare(coord::normalized,filter::linear,address::clamp_to_edge,compare_func::less_equal);

// Light on the floor. A shadow is sharp at the foot that casts it and softer further up the body.
static float lit(float3 p, float2 at, constant Scene& s, depth2d<float> map) {
    float3 q = sunward(p,s);
    if (any(q.xy < 0.02f) || any(q.xy > 0.98f)) return 1;
    bool near = false;  // most of the floor has nobody between it and the sun
    for (int w = 0; w < WALKERS; ++w) near = near || length(cross(s.bound[w].xyz-p,Sun)) < s.bound[w].w+0.14f;
    if (!near) return 1;
    float turn = grain(at), sum = 0;
    int n = 0;
    float2 scale = 0.5f/float2(s.sunRight.w,s.sunUp.w);
    for (int i = 0; i < 10; ++i) {
        float z = map.sample(Texel,q.xy+0.13f*scale*spread(i,10,turn),level(0));
        if (z < q.z-0.0008f) { sum += z; ++n; }
    }
    if (!n) return 1;
    float soft = clamp((q.z-sum/n)*2*s.center.w*0.085f,0.007f,0.13f), light = 0;
    for (int i = 0; i < 16; ++i) light += map.sample_compare(Compare,q.xy+soft*scale*spread(i,16,turn),q.z-0.0008f,level(0));
    return light/16;
}
static float capsule(float3 p, constant Scene& s, int i) {
    float3 a = s.a[i].xyz, d = s.b[i].xyz-a, v = p-a;
    return length(v-d*saturate(dot(v,d)/max(dot(d,d),1e-9f)))-s.a[i].w;
}
static float cell(float2 p) {
    float3 q = fract(float3(p.xyx)*0.1031f);
    q += dot(q,q.yzx+33.33f);
    return fract((q.x+q.y)*q.z);
}
// Paint on the track. blur is the size of a pixel on the floor.
static float3 surface(float2 p, float2 blur) {
    float lane = p.y/LANE+0.5f, edge = abs(lane-round(lane))*LANE;
    float line = 1-smoothstep(0.025f,0.025f+1.5f*blur.y,edge);
    line *= step(-0.5f,round(lane))*step(round(lane),WALKERS+0.5f)*min(1.f,0.05f/blur.y);
    // A tick every metre and a longer one every five on the near edge, so progress is visible.
    float outer = -0.5f*LANE-p.y, five = abs(p.x/5-round(p.x/5))*5, one = abs(p.x-round(p.x));
    float tick = max((1-smoothstep(0.016f,0.016f+1.5f*blur.x,one))*step(outer,0.17f),
                     (1-smoothstep(0.028f,0.028f+1.5f*blur.x,five))*step(outer,0.42f))*step(0.f,outer);
    bool inside = lane > 0 && lane < WALKERS;
    return mix(Track*(inside ? 1.f : 0.80f),Paint,max(line,tick)*0.92f);
}
static float3 ground(float3 p, float2 at, constant Scene& s, depth2d<float> map) {
    float3 v = p-s.eye.xyz;
    float2 blur = max(fwidth(p.xy),1e-4f);
    float3 color = surface(p.xy,blur);
    // Rubber granules, gone before they would shimmer.
    float fine = saturate(1.6f-max(blur.x,blur.y)/0.006f);
    if (fine > 0) color *= 1+fine*(0.30f*cell(floor(p.xy/0.007f)+4096)-0.15f);
    float open = 1;
    for (int w = 0; w < WALKERS; ++w)
        if (distance(p,s.bound[w].xyz) < s.bound[w].w+0.25f)
            for (int k = w*CAPS; k < (w+1)*CAPS; ++k) open = min(open,0.35f+0.65f*smoothstep(-0.02f,0.24f,capsule(p,s,k)));
    float sheen = pow(1-saturate(-normalize(v).z),5.f);
    color = color*(0.40f*open+0.86f*lit(p,at,s,map))+sheen*0.30f*Low*open;
    return mix(Low,color,exp(-0.0042f*dot(v,v)));
}

// What the metal mirrors: the track below, a warm studio around it, a broad lamp overhead and a strip at the side.
static float3 studio(float3 p, float3 d, float rough, constant Scene& s, depth2d<float> map) {
    if (d.z < -0.02f) {
        float far = p.z/-d.z;
        float3 q = p+far*d, m = sunward(q,s);
        float light = all(m.xy > 0) && all(m.xy < 1) ? map.sample_compare(Compare,m.xy,m.z-0.001f,level(0)) : 1;
        float3 color = surface(q.xy,float2(0.02f+far*(rough+0.05f)))*(0.42f+0.80f*light);
        return mix(Low*0.45f,color,exp(-0.05f*far*far)*smoothstep(-0.02f,-0.12f,d.z));
    }
    // The coloured wall is behind the walkers. The camera's side is dark, which gives the metal its contrast.
    float3 wall = mix(Low*0.9f,float3(0.050f,0.030f,0.036f),smoothstep(0.35f,-0.45f,d.y));
    float3 color = mix(wall,float3(0.035f,0.020f,0.026f),smoothstep(0.05f,0.30f+rough,d.z));
    float2 lamp = float2(dot(d,float3(0.88f,-0.47f,0)),dot(d,float3(0.47f,0.88f,0)))/max(d.z,0.05f);
    float e = 0.10f+1.2f*rough;
    float over = (1-smoothstep(1.25f-e,1.25f+e,abs(lamp.x+0.35f)))*(1-smoothstep(0.62f-e,0.62f+e,abs(lamp.y+0.55f)))*smoothstep(0.1f,0.4f,d.z);
    float turn = atan2(d.y,d.x);  // the strip stands ahead of the walkers, on the camera's side
    float strip = (1-smoothstep(0.17f-0.5f*e,0.17f+e,abs(turn+0.62f)))*smoothstep(0.02f,0.10f+rough,d.z)*(1-smoothstep(0.62f,0.80f+rough,d.z));
    float rim = (1-smoothstep(0.30f-e,0.30f+e,abs(turn-2.2f)))*smoothstep(0.0f,0.12f+rough,d.z)*(1-smoothstep(0.7f,0.9f,d.z));
    return color+over*float3(2.5f,2.4f,2.3f)+strip*float3(2.0f,1.95f,1.9f)+rim*float3(0.55f,1.0f,1.25f);
}

struct Body { float4 at [[position]]; float3 p, n; float open, joint; int walker [[flat]]; };
static float3 bend(Point v, float4 x, int w, constant Scene& s) {
    float3 sum = 0;
    for (int k = 0; k < 4; ++k)
        if (v.weight[k]) {
            constant float4* m = s.bone+(w*BONES+v.bone[k])*3;
            sum += float(v.weight[k])/255*float3(dot(m[0],x),dot(m[1],x),dot(m[2],x));
        }
    return sum;
}
vertex Body body_vertex(uint i [[vertex_id]], uint w [[instance_id]], constant Scene& s [[buffer(0)]], const device Point* mesh [[buffer(1)]]) {
    Point v = mesh[i];
    float4 n = float4(short4(v.n))/32767;
    float3 p = bend(v,float4(float3(v.p),1),w,s);
    return Body{project(p,s),p,bend(v,float4(n.xyz,0),w,s),abs(n.w),n.w < 0 ? 1.f : 0.f,int(w)};
}
struct Shade { float4 at [[position]]; };
vertex Shade shade_vertex(uint i [[vertex_id]], uint w [[instance_id]], constant Scene& s [[buffer(0)]], const device Point* mesh [[buffer(1)]]) {
    float3 q = sunward(bend(mesh[i],float4(float3(mesh[i].p),1),w,s),s);
    return Shade{float4(2*q.x-1,1-2*q.y,q.z,1)};
}
static float3 finish(float3 c) {  // a soft shoulder, so lamps do not clip
    return select(0.7f+0.3f*(1-exp((0.7f-c)/0.3f)),c,c < 0.7f);
}
fragment float4 body_fragment(Body in [[stage_in]], constant Scene& s [[buffer(0)]], depth2d<float> map [[texture(0)]]) {
    float3 n = normalize(in.n), v = in.p-s.eye.xyz, d = normalize(v), r = reflect(d,n);
    float3 q = sunward(in.p+0.012f*n,s);
    float turn = grain(in.at.xy), sun = 0;
    float2 scale = 0.5f/float2(s.sunRight.w,s.sunUp.w);
    for (int i = 0; i < 8; ++i) sun += map.sample_compare(Compare,q.xy+0.014f*scale*spread(i,8,turn),q.z-0.0010f,level(0));
    sun *= saturate(dot(n,Sun)*1.15f)/8;
    float open = in.open*in.open, edge = pow(1-saturate(dot(n,-d)),5.f), up = 0.5f+0.5f*n.z;
    float3 around = mix(Track*0.55f,float3(0.46f,0.44f,0.47f),up)*open, color;
    float fallen = s.look[in.walker].x, goal = s.look[in.walker].y;
    if (in.joint < 0.5f) {
        // Satin steel: mostly mirror, with some haze so the shape reads.
        float3 steel = mix(float3(0.86f,0.87f,0.90f),float3(0.27f,0.20f,0.21f),fallen);
        color = steel*(0.70f*studio(in.p,r,0.13f,s,map)*(0.30f+0.70f*open)*(1+0.4f*edge)+0.30f*around+0.42f*sun);
    } else {
        float3 rubber = mix(float3(0.016f,0.015f,0.019f),float3(0.02f,0.66f,0.52f),goal);
        color = rubber*(around*1.2f+1.1f*sun)+(0.04f+0.30f*edge)*studio(in.p,r,0.45f,s,map)*open+goal*(0.35f+0.65f*open)*float3(0.01f,0.27f,0.21f);
    }
    return float4(finish(mix(Low,color,exp(-0.0016f*dot(v,v)))),1);
}

struct Pixel { float4 at [[position]]; float2 uv; };
vertex Pixel back_vertex(uint i [[vertex_id]]) {
    float2 p = float2(float((i<<1)&2),float(i&2))*2.f-1.f;
    return Pixel{float4(p,0,1),p};
}
fragment float4 back_fragment(Pixel in [[stage_in]], constant Scene& s [[buffer(0)]], depth2d<float> map [[texture(0)]]) {
    float3 d = normalize(s.forward.xyz+in.uv.x*s.right.w*s.right.xyz+in.uv.y*s.up.w*s.up.xyz);
    float3 floor = ground(s.eye.xyz-d*(s.eye.z/min(d.z,-1e-3f)),in.at.xy,s,map);
    float3 color = d.z < -1e-3f ? floor : backdrop(d);
    color = finish(color*(1-0.08f*dot(in.uv,in.uv)));
    return float4(color+(grain(in.at.xy)-0.5f)*0.008f*sqrt(color),1);  // dither, so the wall shows no bands
}
