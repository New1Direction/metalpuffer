// Draws the walkers from their own physics capsules. No physics here, and little GPU time: the trainer needs it.
#include <metal_stdlib>
using namespace metal;
#define WALKERS 5
#define CAPS 15
#define AROUND 20
#define ROUND 5     // rings on each end cap
#define ALONG 7     // rings on the straight part

struct Scene {
    float4 eye, right, up, forward;        // right.w: half width, up.w: half height at distance 1
    float4 tint[WALKERS];
    float4 bound[WALKERS];                 // sphere around each body
    float4 a[WALKERS*CAPS], b[WALKERS*CAPS];  // capsule ends, a.w: radius
};
constant float3 Light = float3(-0.3038f,-0.4774f,0.8246f);
constant float3 Sky = float3(0.050f,0.075f,0.098f);

static float capsule(float3 p, constant Scene& s, int i) {
    float3 a = s.a[i].xyz, d = s.b[i].xyz-a, v = p-a;
    return length(v-d*saturate(dot(v,d)/max(dot(d,d),1e-9f)))-s.a[i].w;
}
static float blend(float a, float b, float k) {
    float h = max(k-abs(a-b),0.f)/k;
    return min(a,b)-h*h*k*0.25f;
}
// Blend only bones that touch, so a hand passing a hip stays separate. Capsule order as in mh_model.
static float body(float3 p, constant Scene& s, int w) {
    int c = w*CAPS;
    float d = blend(blend(capsule(p,s,c),capsule(p,s,c+1),0.12f),capsule(p,s,c+2),0.05f);
    float arms = 1e3f, legs = 1e3f;
    for (int k = c+3; k < c+CAPS; k += 6) {
        float foot = blend(capsule(p,s,k+2),capsule(p,s,k+3),0.04f);
        legs = min(legs,blend(blend(capsule(p,s,k),capsule(p,s,k+1),0.05f),foot,0.04f));
        arms = min(arms,blend(capsule(p,s,k+4),capsule(p,s,k+5),0.03f));
    }
    return blend(blend(d,legs,0.07f),arms,0.03f);
}
static float3 slope(float3 p, constant Scene& s, int w) {
    const float2 e = float2(1,-1)*0.002f;
    return normalize(e.xyy*body(p+e.xyy,s,w)+e.yyx*body(p+e.yyx,s,w)+e.yxy*body(p+e.yxy,s,w)+e.xxx*body(p+e.xxx,s,w));
}
static float4 project(float3 p, constant Scene& s) {
    float3 v = p-s.eye.xyz;
    float z = dot(v,s.forward.xyz), near = 0.1f;
    return float4(dot(v,s.right.xyz)/s.right.w,dot(v,s.up.xyz)/s.up.w,z-near,z);
}
// A point on capsule i: rings run from one end cap to the other.
static float3 skin(uint vertexId, int i, constant Scene& s) {
    int ring = vertexId/AROUND, last = 2*ROUND+ALONG-1;
    float turn = 2*M_PI_F*float(vertexId%AROUND)/AROUND, r = s.a[i].w;
    float3 a = s.a[i].xyz, b = s.b[i].xyz, d = b-a;
    d = dot(d,d) > 1e-9f ? normalize(d) : float3(0,0,1);
    float3 u = normalize(cross(d,abs(d.x) < 0.7f ? float3(1,0,0) : float3(0,1,0))), v = cross(d,u);
    float bend = 0;
    if (ring < ROUND) bend = -M_PI_2_F*float(ROUND-ring)/ROUND;
    if (ring > last-ROUND) bend = M_PI_2_F*float(ring-last+ROUND)/ROUND;
    float along = saturate(float(ring-ROUND)/(ALONG-1));
    return mix(a,b,along)+r*(cos(bend)*(cos(turn)*u+sin(turn)*v)+sin(bend)*d);
}

struct Body { float4 at [[position]]; float3 p, n; float fold; int walker [[flat]]; };
vertex Body body_vertex(uint v [[vertex_id]], uint i [[instance_id]], constant Scene& s [[buffer(0)]]) {
    int w = i/CAPS;
    float3 p = skin(v,i,s), n = slope(p,s,w);
    // Out to the blended surface, which rounds off the joints.
    p -= body(p,s,w)*n;
    n = slope(p,s,w);
    p -= body(p,s,w)*n;
    return Body{project(p,s),p,n,0.35f+0.65f*saturate(body(p+n*0.06f,s,w)/0.06f),w};
}
fragment float4 body_fragment(Body in [[stage_in]], constant Scene& s [[buffer(0)]]) {
    float3 n = normalize(in.n), v = in.p-s.eye.xyz, d = normalize(v);
    float key = saturate(dot(n,Light))*saturate(in.fold*1.5f-0.5f), rim = pow(1-saturate(dot(n,-d)),3.f);
    float3 ambient = mix(float3(0.10f,0.13f,0.15f),float3(0.30f,0.36f,0.42f),0.5f+0.5f*n.z);
    float3 color = s.tint[in.walker].rgb*(ambient*in.fold+0.85f*key*float3(1.f,0.96f,0.90f));
    color += rim*in.fold*float3(0.10f,0.17f,0.18f)+0.10f*key*pow(saturate(dot(n,normalize(Light-d))),30.f);
    return float4(sqrt(saturate(mix(Sky*1.15f,color,exp(-0.0045f*dot(v,v))))),1);
}

// The floor and its shadows share one shade, so overlapping shadow triangles never add up.
static float3 ground(float3 p, float lit, constant Scene& s) {
    float3 v = p-s.eye.xyz;
    float2 wide = max(fwidth(p.x)*0.6f,0.006f)*float2(1,2);
    float metre = abs(p.x-round(p.x)), five = abs(p.x/5-round(p.x/5))*5;
    // A line every metre and a brighter one every five, so progress is visible.
    float mark = 0.35f*(1-smoothstep(wide.x,2*wide.x,metre))+0.65f*(1-smoothstep(wide.y,1.5f*wide.y,five));
    float near = 1;
    for (int w = 0; w < WALKERS; ++w)
        if (distance(p,s.bound[w].xyz) < s.bound[w].w+0.2f)
            for (int k = w*CAPS; k < (w+1)*CAPS; ++k) near = min(near,0.45f+0.55f*saturate(capsule(p,s,k)/0.2f));
    float3 color = float3(0.075f,0.112f,0.142f)+mark*float3(0.05f,0.10f,0.10f);
    return mix(Sky*1.15f,color*(0.42f+0.75f*lit)*near,exp(-0.0045f*dot(v,v)));
}
struct Floor { float4 at [[position]]; float3 p; };
vertex Floor shadow_vertex(uint v [[vertex_id]], uint i [[instance_id]], constant Scene& s [[buffer(0)]]) {
    float3 p = skin(v,i,s);
    p -= Light*(p.z/Light.z);
    return Floor{project(p,s),p};
}
fragment float4 shadow_fragment(Floor in [[stage_in]], constant Scene& s [[buffer(0)]]) {
    return float4(sqrt(ground(in.p,0.12f,s)),1);
}

struct Pixel { float4 at [[position]]; float2 uv; };
vertex Pixel back_vertex(uint i [[vertex_id]]) {
    float2 p = float2(float((i<<1)&2),float(i&2))*2.f-1.f;
    return Pixel{float4(p,0,1),p};
}
fragment float4 back_fragment(Pixel in [[stage_in]], constant Scene& s [[buffer(0)]]) {
    float3 d = normalize(s.forward.xyz+in.uv.x*s.right.w*s.right.xyz+in.uv.y*s.up.w*s.up.xyz);
    float3 color = Sky*(1.15f-0.5f*saturate(d.z*2)), p = s.eye.xyz-d*(s.eye.z/min(d.z,-1e-3f));
    float3 floor = ground(p,1,s);
    return float4(sqrt(d.z < -1e-3f ? floor : color),1);
}
