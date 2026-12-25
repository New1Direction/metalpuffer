// People who do not exist: Google's GNM head model on Metal, live. See README.md.
#import <AppKit/AppKit.h>
#import <MetalKit/MetalKit.h>
#include <simd/simd.h>
#include <atomic>
#include "gnm.hpp"
#include "hair.hpp"

using V3 = simd_float3;
struct F3 { float x, y, z; };
struct Bone { F3 x, y, z, t; };
struct Light { F3 at, u, v, color; };
struct Scene { simd_float4x4 view; F3 eye; float time; Light lights[4]; F3 sky; float exposure; simd_float2 pixels; float focus, blur; float fade, pad[3]; };
struct Counts { uint32_t identity, expression, regions, keep, people, strands, dress, turn, share; };
struct Tint { F3 skin; float blood; F3 iris; float freckles; F3 hair; float stubble, gloss, seed, style, brows; F3 shirt; float lit; F3 place; };
struct Strand { uint32_t a, b, c; float u, v; F3 lay; float length, width, lift, kind; };

static F3 pack(V3 v) { return {v.x,v.y,v.z}; }
static float mix(float a, float b, float t) { return a+(b-a)*t; }
static float step(float a, float b, float x) { float t = std::clamp((x-a)/(b-a),0.f,1.f); return t*t*(3-2*t); }

static simd_float3x3 turn(V3 r) {  // axis times angle
    float a = simd_length(r);
    return a < 1e-7f ? matrix_identity_float3x3 : simd_matrix3x3(simd_quaternion(a,r/a));
}

static int only = -1;  // --style: everyone wears this one

struct Person { std::vector<float> who; Tint tint; bool man; };

static Scene scene(float width, float height, V3 eye, V3 to, float angle) {
    Scene s = {};
    V3 z = simd_normalize(eye-to), x = simd_normalize(simd_cross(V3{0,1,0},z)), y = simd_cross(z,x);
    float f = 1/std::tan(angle/2), near = 0.05f;
    simd_float4x4 v = {{{x.x,y.x,z.x,0},{x.y,y.y,z.y,0},{x.z,y.z,z.z,0},{-simd_dot(x,eye),-simd_dot(y,eye),-simd_dot(z,eye),1}}};
    simd_float4x4 q = {{{f*height/width,0,0,0},{0,f,0,0},{0,0,-1.001f,-1},{0,0,-near*1.001f,0}}};
    s.view = simd_mul(q,v);
    s.eye = pack(eye);
    s.pixels = {width,height};
    s.exposure = 1.4f;
    s.sky = {0.15f,0.16f,0.18f};
    s.focus = 1;
    s.fade = 1;
    V3 face = {0,0.285f,0.06f};
    auto lamp = [&](int i, V3 at, float w, float h, V3 color) {
        V3 d = simd_normalize(face-at), u = simd_normalize(simd_cross(V3{0,1,0},d)), up = simd_cross(d,u);
        s.lights[i] = {pack(at),pack(u*w),pack(up*h),pack(color)};
    };
    lamp(0,V3{-0.58f,0.58f,0.92f},0.36f,0.40f,V3{1,0.94f,0.87f}*8.6f);   // main
    lamp(1,V3{0.95f,0.30f,0.75f},0.30f,0.42f,V3{0.80f,0.90f,1}*1.7f);   // fill
    lamp(2,V3{0.62f,0.50f,-0.42f},0.10f,0.42f,V3{0.80f,0.90f,1}*3.6f);     // behind, right
    lamp(3,V3{-0.66f,0.42f,-0.46f},0.08f,0.40f,V3{1,0.88f,0.76f}*2.2f);    // behind, left
    return s;
}

struct Studio {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> code;
    id<MTLComputePipelineState> neutral, pose, pose_crowd, normals, light, spread, bake, hang, gild;
    id<MTLRenderPipelineState> back, skin, far, cornea, hair, locks, tufts, finish;
    struct Groom { id<MTLBuffer> points, shade; int hairs = 0; };
    std::vector<hair::Groom> styles;  // until the crowd has taken its share
    std::vector<Groom> grooms;  // the last is no hair at all
    id<MTLDepthStencilState> write, test;
    id<MTLBuffer> mean, identity, expression, rows, weights, look, flat;
    id<MTLTexture> color, depth, image, pores, tone, relief, sheen;
    gnm::Model model;
    gnm::Decoder people, moods;

    id<MTLBuffer> buffer(const void* data, size_t bytes) { return [device newBufferWithBytes:data length:std::max(bytes,size_t(16)) options:MTLResourceStorageModeShared]; }
    id<MTLBuffer> buffer(size_t bytes) { return [device newBufferWithLength:std::max(bytes,size_t(16)) options:MTLResourceStorageModeShared]; }
    template <class T> id<MTLBuffer> buffer(const std::vector<T>& v) { return buffer(v.data(),v.size()*sizeof(T)); }

    [[noreturn]] static void fail(NSError* e, const char* what) { throw std::runtime_error(std::string(what)+": "+(e ? e.localizedDescription.UTF8String : "unknown error")); }

    Studio(const std::string& dir, const std::string& data) : model(data+"/gnm_head.npz"), people(data+"/identity_decoder_model.npz"), moods(data+"/expression_decoder_model.npz") {
        NSError* e = nil;
        NSString* text = [NSString stringWithContentsOfFile:@((dir+"/gnm.metal").c_str()) encoding:NSUTF8StringEncoding error:&e];
        if (!device.supportsRaytracing) throw std::runtime_error("this Mac's GPU cannot trace rays");
        if (!text || !(code = [device newLibraryWithSource:text options:nil error:&e])) fail(e,"gnm.metal");
        auto compute = [&](NSString* name) {
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[code newFunctionWithName:name] error:&e];
            if (!p) fail(e,name.UTF8String);
            return p;
        };
        neutral = compute(@"neutral"); pose = compute(@"pose"); pose_crowd = compute(@"pose_crowd"); normals = compute(@"normals"); light = compute(@"light"); spread = compute(@"spread"); bake = compute(@"bake"); hang = compute(@"hang"); gild = compute(@"gild");
        auto draw = [&](NSString* v, NSString* f, int samples, MTLPixelFormat format, int blend, bool close = true) {
            auto d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [code newFunctionWithName:v];
            auto k = [MTLFunctionConstantValues new];
            [k setConstantValue:&close type:MTLDataTypeBool atIndex:0];
            d.fragmentFunction = [code newFunctionWithName:f constantValues:k error:&e];
            d.rasterSampleCount = NSUInteger(samples);
            d.colorAttachments[0].pixelFormat = format;
            if (samples > 1) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (blend == 2) {  // as see-through as the second colour says
                auto a = d.colorAttachments[0];
                a.blendingEnabled = YES;
                a.sourceRGBBlendFactor = a.sourceAlphaBlendFactor = MTLBlendFactorSource1Alpha;
                a.destinationRGBBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSource1Alpha;
            }
            if (blend == 1) {
                d.colorAttachments[0].blendingEnabled = YES;
                d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
                d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
            }
            id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&e];
            if (!p) fail(e,f.UTF8String);
            return p;
        };
        back = draw(@"screen",@"backdrop",4,MTLPixelFormatRGBA16Float,0);
        skin = draw(@"face",@"skin",4,MTLPixelFormatRGBA16Float,0);
        far = draw(@"face",@"skin",4,MTLPixelFormatRGBA16Float,0,false);
        cornea = draw(@"face",@"cornea",4,MTLPixelFormatRGBA16Float,1);
        hair = draw(@"strand",@"strands",4,MTLPixelFormatRGBA16Float,2);
        tufts = draw(@"tuft",@"locks",4,MTLPixelFormatRGBA16Float,2);
        locks = draw(@"lock",@"locks",4,MTLPixelFormatRGBA16Float,2);
        finish = draw(@"screen",@"finish",1,MTLPixelFormatBGRA8Unorm,0);
        auto d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = MTLCompareFunctionLess;
        test = [device newDepthStencilStateWithDescriptor:d];
        d.depthWriteEnabled = YES;
        write = [device newDepthStencilStateWithDescriptor:d];
        mean = buffer(model.mean); identity = buffer(model.identityBasis); expression = buffer(model.expressionBasis);
        rows = buffer(model.rows); weights = buffer(model.weights); look = buffer(model.look); flat = buffer(model.uv);
        auto load = [&](const char* name) {
            auto from = [[MTKTextureLoader alloc] initWithDevice:device];
            id<MTLTexture> t = [from newTextureWithContentsOfURL:[NSURL fileURLWithPath:@((dir+"/skin/"+name).c_str())]
                                                         options:@{MTKTextureLoaderOptionSRGB:@NO,MTKTextureLoaderOptionGenerateMipmaps:@YES,MTKTextureLoaderOptionTextureStorageMode:@(MTLStorageModePrivate)} error:&e];
            if (!t) fail(e,name);
            return t;
        };
        tone = load("skin.jpg"); relief = load("relief.jpg"); sheen = load("gloss.jpg");
        auto t = [MTLTextureDescriptor new];
        t.textureType = MTLTextureType3D;
        t.pixelFormat = MTLPixelFormatRGBA8Snorm;
        t.width = t.height = t.depth = 128;
        t.mipmapLevelCount = 8;
        t.usage = MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        t.storageMode = MTLStorageModePrivate;
        pores = [device newTextureWithDescriptor:t];
        auto cmd = [queue commandBuffer];
        auto c = [cmd computeCommandEncoder];
        [c setComputePipelineState:bake];
        [c setTexture:pores atIndex:0];
        [c dispatchThreads:MTLSizeMake(128,128,128) threadsPerThreadgroup:MTLSizeMake(4,4,4)];
        [c endEncoding];
        auto b = [cmd blitCommandEncoder];
        [b generateMipmapsForTexture:pores];
        [b endEncoding];
        [cmd commit];
        Scene lit = scene(1,1,V3{0,0.3f,1.4f},V3{0,0.3f,0},0.3f);
        V3 lamps[4];
        for (int i = 0; i < 4; ++i) lamps[i] = {lit.lights[i].at.x,lit.lights[i].at.y,lit.lights[i].at.z};
        styles = hair::all(model,data+"/hair.bin",only,lamps);
        for (auto& g : styles) grooms.push_back({buffer(g.points),buffer(g.shade),g.hairs});
        grooms.push_back({nil,buffer(std::vector<uint8_t>(size_t(model.points)*4,255)),0});
        model.identityBasis = {};  // the GPU has its own copy now
    }

    void resize(NSUInteger w, NSUInteger h) {
        if (image && image.width == w && image.height == h) return;
        auto make = [&](MTLPixelFormat f, bool many) {
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
            d.usage = MTLTextureUsageRenderTarget|(many ? 0 : MTLTextureUsageShaderRead);
            d.storageMode = many ? MTLStorageModeMemoryless : MTLStorageModePrivate;
            if (many) { d.textureType = MTLTextureType2DMultisample; d.sampleCount = 4; }
            return [device newTextureWithDescriptor:d];
        };
        color = make(MTLPixelFormatRGBA16Float,true);
        depth = make(MTLPixelFormatDepth32Float,true);
        image = make(MTLPixelFormatRGBA16Float,false);
    }

    Person meet(std::mt19937& rng) {
        auto any = [&](float a, float b) { return std::uniform_real_distribution<float>(a,b)(rng); };
        Person p;
        p.man = rng()%2;
        int origin = int(rng()%4);
        p.who = people.sample(rng,{p.man ? 1 : 0,2+origin},0.9f);
        for (int i = 170; i < 250; ++i) p.who[size_t(i)] *= 0.4f;  // straighter teeth
        float low[] = {0.22f,0.12f,0.0f,0.58f}, high[] = {0.62f,0.50f,0.30f,1.0f}, m = any(low[origin],high[origin]);
        Tint& t = p.tint;
        t = {};
        t.skin = {mix(0.60f,0.052f,std::pow(m,0.72f)),mix(0.355f,0.024f,std::pow(m,0.66f)),mix(0.255f,0.013f,std::pow(m,0.60f))};
        t.blood = any(0.5f,1.f)*mix(1.f,0.35f,m);
        t.freckles = m < 0.25f && any(0,1) < 0.35f ? any(0.4f,1.f) : 0;
        V3 hairs[] = {{0.010f,0.008f,0.007f},{0.030f,0.017f,0.011f},{0.085f,0.045f,0.024f},{0.27f,0.165f,0.080f},{0.20f,0.060f,0.022f},{0.24f,0.235f,0.23f}};
        V3 eyes[] = {{0.070f,0.032f,0.014f},{0.13f,0.065f,0.022f},{0.13f,0.12f,0.045f},{0.10f,0.17f,0.23f},{0.17f,0.20f,0.21f}};
        t.hair = pack(hairs[m > 0.3f ? (any(0,1) < 0.07f ? 5 : int(rng()%2)) : any(0,1) < 0.08f ? 5 : int(rng()%5)]);
        t.iris = pack(eyes[m > 0.4f ? int(rng()%2) : int(rng()%5)]);
        t.stubble = p.man && any(0,1) < 0.6f ? any(0.5f,1.f) : 0;
        t.gloss = any(0.8f,1.25f);
        t.seed = any(0,9);
        // One of hair.hpp's styles, or shaved
        int man[] = {0,0,1,1,2,2,3}, woman[] = {5,6,6,7,7,8,8}, tight[] = {0,4,4,3,8,3};
        int pick = m > 0.62f ? tight[p.man ? rng()%4 : 1+rng()%5] : p.man ? man[rng()%7] : woman[rng()%7];
        t.style = float(p.man && any(0,1) < 0.12f ? hair::Styles : only >= 0 ? only : pick);
        t.brows = p.man ? any(0.55f,1.f) : any(0.3f,0.75f);
        V3 cloth[] = {{0.012f,0.013f,0.016f},{0.030f,0.034f,0.045f},{0.10f,0.11f,0.12f},{0.012f,0.030f,0.060f},{0.085f,0.022f,0.018f},{0.030f,0.050f,0.040f},{0.16f,0.12f,0.075f},{0.30f,0.29f,0.27f}};
        t.shirt = pack(cloth[rng()%8]);
        t.lit = 1;
        return p;
    }
};

static V3 at(const std::vector<float>& v, size_t i) { return simd_make_float3(v[i*3],v[i*3+1],v[i*3+2]); }

// Brows and lashes, rooted in the average face.
static std::vector<Strand> grow(const gnm::Model& m, const gnm::Mesh& mesh) {
    std::mt19937 rng(11);
    auto any = [&](float a, float b) { return std::uniform_real_distribution<float>(a,b)(rng); };
    std::vector<Strand> out;
    std::vector<V3> normal(mesh.keep.size());
    auto P = [&](uint32_t v) { return at(m.mean,mesh.keep[v]); };
    for (size_t t = 0; t < mesh.solid; t += 3) {
        const uint32_t* c = &mesh.corners[t];
        V3 n = simd_cross(P(c[1])-P(c[0]),P(c[2])-P(c[0]));
        for (int k = 0; k < 3; ++k) normal[c[k]] += n;
    }
    auto plant = [&](uint32_t a, uint32_t b, uint32_t c, float u, float v, V3 lay, float length, float width, float lift, float kind) {
        V3 n = kind == 1 ? simd_normalize(simd_cross(P(b)-P(a),P(c)-P(a))) : simd_normalize((1-u-v)*simd_normalize(normal[a])+u*simd_normalize(normal[b])+v*simd_normalize(normal[c]));
        if (kind != 1) lay = lay-n*simd_dot(lay,n);
        simd_float3x3 frame = simd_matrix(P(b)-P(a),P(c)-P(a),n);
        V3 w = simd_mul(simd_inverse(frame),simd_normalize(lay));
        if (!std::isfinite(w.x+w.y+w.z)) return;
        out.push_back({a,b,c,u,v,pack(w),length,width,lift,kind});
    };
    // Spread roots evenly over the triangles that `want` accepts.
    auto scatter = [&](int count, auto&& want, auto&& make) {
        std::vector<double> sum;
        double all = 0;
        for (size_t t = 0; t < mesh.solid; t += 3) {
            const uint32_t* c = &mesh.corners[t];
            V3 mid = (P(c[0])+P(c[1])+P(c[2]))/3;
            bool skin = int(m.look[mesh.keep[c[0]]].part) == gnm::Skin;
            all += skin && want(mid) > 0 ? simd_length(simd_cross(P(c[1])-P(c[0]),P(c[2])-P(c[0]))) : 0;
            sum.push_back(all);
        }
        for (int i = 0; i < count && all > 0; ++i) {
            size_t t = size_t(std::lower_bound(sum.begin(),sum.end(),std::uniform_real_distribution<double>(0,all)(rng))-sum.begin())*3;
            float u = any(0,1), v = any(0,1);
            if (u+v > 1) { u = 1-u; v = 1-v; }
            const uint32_t* c = &mesh.corners[t];
            V3 p = P(c[0])*(1-u-v)+P(c[1])*u+P(c[2])*v;
            if (any(0,1) < want(p)) make(c,u,v,p);
        }
    };
    // A brow is a band along an arch, thickest near the nose.
    auto brow = [](V3 r) {
        float s = (std::abs(r.x)-0.0125f)/0.044f;
        if (s < -0.05f || s > 1 || r.z < 0.06f) return 0.f;
        float mid = 0.3185f+0.0085f*std::sin(std::clamp(s,0.f,1.f)*2.25f)-0.0035f*s, half = mix(0.0034f,0.0010f,step(0.3f,1.f,s));
        return step(half*1.15f,half*0.5f,std::abs(r.y-mid))*step(-0.05f,0.12f,s);
    };
    scatter(4300,brow,[&](const uint32_t* c, float u, float v, V3 p) {
        float s = std::clamp((std::abs(p.x)-0.0125f)/0.044f,0.f,1.f), side = p.x > 0 ? 1 : -1;
        V3 lay = {side*mix(0.35f,1.f,step(0,0.3f,s)),mix(1.f,-0.25f,step(0,0.55f,s))+any(-0.25f,0.25f),0};
        plant(c[0],c[1],c[2],u,v,lay,any(0.0050f,0.0095f)*mix(1.f,0.75f,s),8.0e-5f,0.16f,2);
    });
    // Lashes grow from the rim of each eye's opening: in every direction from the pupil, the first bit of skin.
    for (int eye = 0; eye < 2; ++eye) {
        V3 o = at(m.joints,size_t(2+eye));
        constexpr int N = 48;
        std::vector<int> rim(N,-1);
        std::vector<float> best(N,9);
        for (uint32_t v = 0; v < mesh.keep.size(); ++v) if (int(m.look[mesh.keep[v]].part) == gnm::Skin) {
            V3 d = P(v)-o;
            float r = simd_length(d), a = std::acos(d.z/r);
            if (r > 0.021f || a > 1.4f) continue;
            int k = int((std::atan2(d.y*2.2f,d.x)/(2*float(M_PI))+0.5f)*N)%N;
            if (a < best[size_t(k)]) { best[size_t(k)] = a; rim[size_t(k)] = int(v); }
        }
        std::vector<uint32_t> loop;
        for (int k = 0; k < N; ++k) {  // leave out points that sit further back than the rim on either side of them
            float before = 9, after = 9;
            for (int i = 1; i < 5; ++i) before = std::min(before,best[size_t((k+N-i)%N)]), after = std::min(after,best[size_t((k+i)%N)]);
            if (rim[size_t(k)] >= 0 && best[size_t(k)] < 1.12f*std::max(before,after)) loop.push_back(uint32_t(rim[size_t(k)]));
        }
        for (size_t k = 0; k < loop.size(); ++k) {
            uint32_t a = loop[k], b = loop[(k+1)%loop.size()], c = a;
            V3 mid = (P(a)+P(b))/2, want = mid+V3{0,mid.y > o.y ? 0.014f : -0.012f,0};
            float near = 9;
            for (uint32_t v = 0; v < mesh.keep.size(); ++v) if (int(m.look[mesh.keep[v]].part) == gnm::Skin && P(v).z > 0.05f) {  // a steady point on the brow or cheek
                float r = simd_length(simd_make_float2(P(v).x-want.x,P(v).y-want.y));
                if (r < near) { near = r; c = v; }
            }
            V3 d = (P(a)+P(b))/2-o;
            bool upper = d.y > 0;
            float outer = (eye == 0 ? 1.f : -1.f)*d.x/0.014f;  // towards the temple
            int count = int(simd_length(P(b)-P(a))*(upper ? 3600 : 1200)+any(0,1));
            for (int i = 0; i < count && c != a; ++i) {
                float x = any(0,1);
                V3 at = P(a)*(1-x)+P(b)*x-o, lay = simd_normalize(V3{at.x*0.75f+any(-0.0014f,0.0014f),upper ? 0.0016f : -0.0050f,0.0120f});
                plant(a,b,c,x,0,lay,(upper ? 0.0068f : 0.0034f)*any(0.7f,1.1f)*(0.85f+0.3f*outer),8.0e-5f,upper ? 0.40f : -0.1f,1);
            }
        }
    }
    return out;
}

// One mesh shared by some people.
struct Part { uint32_t which; float much; };

struct Cast {
    Studio& s;
    gnm::Mesh mesh;
    int count;
    Counts size;
    id<MTLBuffer> keep, corners, first, list, nearFirst, near, whos[2], moods[2], bone[2], tint[2], start, p, n, lit, spare, strands, library, part[2], place, hung, glow, raw, wearing[2];
    struct Few { uint32_t hairs, points, keep; float width; } few = {};
    V3 sway = {0,0,0};
    int show = 0;  // how many are in sight; those further back come later in the list
    std::vector<id<MTLBuffer>> tufts;
    int now = 0;  // which copy the next frame uses
    float* who() { return static_cast<float*>(whos[now].contents); }
    float* mood() { return static_cast<float*>(moods[now].contents); }
    Tint* tints() { return static_cast<Tint*>(tint[now].contents); }
    id<MTLAccelerationStructure> shape;
    MTLPrimitiveAccelerationStructureDescriptor* build;
    id<MTLBuffer> scratch;

    // dress: 0 bare, for the check against Google's code; 1 a crowd; 2 one person, with every strand
    Cast(Studio& studio, gnm::Mesh m, int people, uint32_t dress, int few = 0) : s(studio), mesh(std::move(m)), count(people) {
        show = people;
        size_t v = mesh.keep.size();
        size = {uint32_t(s.model.identity),uint32_t(s.model.expression),uint32_t(s.model.regions),uint32_t(v),uint32_t(people),0,dress,0,1};
        std::vector<std::vector<uint32_t>> triangles(v);
        std::vector<std::set<uint32_t>> beside(v);
        for (size_t i = 0; i < mesh.corners.size(); ++i) {
            triangles[mesh.corners[i]].push_back(uint32_t(i/3));
            for (size_t k = i/3*3; k < i/3*3+3; ++k) if (k != i) beside[mesh.corners[i]].insert(mesh.corners[k]);
        }
        std::vector<uint32_t> f = {0}, l, nf = {0}, nl;
        for (size_t i = 0; i < v; ++i) {
            l.insert(l.end(),triangles[i].begin(),triangles[i].end());
            nl.insert(nl.end(),beside[i].begin(),beside[i].end());
            f.push_back(uint32_t(l.size()));
            nf.push_back(uint32_t(nl.size()));
        }
        keep = s.buffer(mesh.keep); corners = s.buffer(mesh.corners); first = s.buffer(f); list = s.buffer(l); nearFirst = s.buffer(nf); near = s.buffer(nl);
        size_t c = size_t(people);
        for (int k = 0; k < 2; ++k) {
            whos[k] = s.buffer(c*size.identity*4); moods[k] = s.buffer(c*size.expression*4);
            bone[k] = s.buffer(c*4*sizeof(Bone)); tint[k] = s.buffer(c*sizeof(Tint));
        }
        start = s.buffer(c*v*12); p = s.buffer(c*v*12); n = s.buffer(c*v*12);
        lit = s.buffer(c*v*16); spare = s.buffer(v*16); raw = s.buffer(v*16);
        if (few) thin(few);
        if (dress == 2) {
            auto g = grow(s.model,mesh);
            size.strands = uint32_t(g.size());
            strands = s.buffer(g);
            std::vector<uint32_t> back(size_t(s.model.points));
            for (size_t i = 0; i < v; ++i) back[mesh.keep[i]] = uint32_t(i);
            place = s.buffer(back);
            hung = [s.device newBufferWithLength:60000*hair::Points*12 options:MTLResourceStorageModePrivate];
            glow = [s.device newBufferWithLength:60000*hair::Points*8 options:MTLResourceStorageModePrivate];
        }
        auto g = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        g.vertexBuffer = p;
        g.vertexStride = 12;
        g.vertexFormat = MTLAttributeFormatFloat3;
        g.indexBuffer = corners;
        g.indexType = MTLIndexTypeUInt32;
        g.triangleCount = mesh.solid/3;
        g.opaque = YES;
        build = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        build.geometryDescriptors = @[g];
        build.usage = MTLAccelerationStructureUsageRefit;
    }

    // From afar curls are a shape, not strands: gnm.metal raises the head itself
    static bool curly(int style) { return style == 3 || style == 4; }

    // A few strands of every style, hung on this coarser head
    void thin(int hairs) {
        few = {uint32_t(hairs),hairs > 300 ? 7u : hairs > 100 ? 6u : 5u,size.keep,hairs > 300 ? 0.0024f : hairs > 100 ? 0.0042f : 0.0075f};
        for (auto& w : wearing) w = s.buffer(size_t(count)*4);
        std::vector<uint32_t> ok;
        for (size_t i = 0; i < mesh.keep.size(); ++i) {
            V3 q = at(s.model.mean,mesh.keep[i]);
            if (int(s.model.look[mesh.keep[i]].part) == gnm::Skin && !(std::abs(q.x) > 0.070f && q.y > 0.225f && q.y < 0.335f && q.z < 0.045f)) ok.push_back(uint32_t(i));
        }
        for (auto& g : s.styles) {
            std::vector<hair::Point> h(g.hairs ? size_t(few.hairs*few.points) : 0);
            std::vector<size_t> seen;  // the crowd faces the camera: leave out hair on the back of the head
            for (size_t i = 0; i < size_t(g.hairs); ++i) if (at(s.model.mean,g.points[i*hair::Points].at).z > -0.055f) seen.push_back(i);
            for (size_t i = 0; i < h.size(); ++i) {
                size_t k = seen[i/few.points*seen.size()/few.hairs]*hair::Points+(i%few.points)*(hair::Points-1)/(few.points-1);
                hair::Point& p = h[i] = g.points[k];
                V3 q = at(s.model.mean,p.at)+V3{float(p.x),float(p.y),float(p.z)}/16;
                float best = 1e9f;
                for (uint32_t v : ok) if (float d = simd_length_squared(at(s.model.mean,mesh.keep[v])-q); d < best) { best = d; p.at = uint16_t(v); }
                V3 o = (q-at(s.model.mean,mesh.keep[p.at]))*16;
                p.x = __fp16(o.x); p.y = __fp16(o.y); p.z = __fp16(o.z);
            }
            tufts.push_back(s.buffer(h));
        }
    }

    // Add up some whole expressions ahead of time; pose_crowd mixes them.
    void learn(const std::vector<std::vector<float>>& moods) {
        size_t v = mesh.keep.size();
        library = s.buffer(moods.size()*v*12);
        for (auto& b : part) b = s.buffer(size_t(count)*9*sizeof(Part));
        auto to = static_cast<float*>(library.contents);
        dispatch_apply(moods.size(),DISPATCH_APPLY_AUTO,^(size_t m) {
            for (size_t i = 0; i < v; ++i) for (int r = 0; r < s.model.regions; ++r) {
                const int32_t* row = &s.model.rows[(size_t(mesh.keep[i])*size_t(s.model.regions)+size_t(r))*3];
                for (int k = 0; k < row[2]; ++k) if (float w = moods[m][size_t(row[1]+k)]) for (int c = 0; c < 3; ++c)
                    to[(m*v+i)*3+size_t(c)] += w*s.model.expressionBasis[size_t(row[0]+k)*3+size_t(c)];
            }
        });
    }

    const Studio::Groom& groom() { return s.grooms[hung ? size_t(std::clamp(int(tints()->style),0,hair::Styles)) : size_t(hair::Styles)]; }

    // Neck, head, left eye, right eye: each turn is axis times angle.
    void stand(int i, const float* identity, const V3* turns, V3 move) {
        float j[12];
        s.model.place(identity,j);
        auto J = [&](int k) { return simd_make_float3(j[k*3],j[k*3+1],j[k*3+2]); };
        simd_float3x3 r[4];
        V3 t[4];
        int parent[] = {-1,0,1,1};
        for (int k = 0; k < 4; ++k) {
            simd_float3x3 own = turn(turns[k]);
            int up = parent[k];
            r[k] = up < 0 ? own : simd_mul(r[up],own);
            t[k] = up < 0 ? J(k)+move : simd_mul(r[up],J(k)-J(up))+t[up];
            static_cast<Bone*>(bone[now].contents)[i*4+k] = {pack(r[k].columns[0]),pack(r[k].columns[1]),pack(r[k].columns[2]),pack(t[k]-simd_mul(r[k],J(k)))};
        }
    }

    void form(id<MTLCommandBuffer> cmd, int from, int to) {  // people from..to have a new identity
        if (!show) return;
        auto e = [cmd computeCommandEncoder];
        auto run = [&](id<MTLComputePipelineState> pipe, std::initializer_list<id<MTLBuffer>> with) {
            [e setComputePipelineState:pipe];
            [e setBytes:&size length:sizeof size atIndex:0];
            NSUInteger i = 1;
            for (id<MTLBuffer> b : with) [e setBuffer:b offset:0 atIndex:i++];
            [e dispatchThreads:MTLSizeMake(size.keep,NSUInteger(show),1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        };
        if (to > from) {
            [e setComputePipelineState:s.neutral];
            [e setBytes:&size length:sizeof size atIndex:0];
            id<MTLBuffer> b[] = {keep,s.mean,s.identity,whos[now],start,tint[now],s.look};
            size_t skip[] = {0,0,0,size.identity*4,size_t(size.keep)*12,sizeof(Tint),0};
            for (NSUInteger i = 0; i < 7; ++i) [e setBuffer:b[i] offset:skip[i]*size_t(from) atIndex:i+1];
            [e dispatchThreads:MTLSizeMake(size.keep,NSUInteger(to-from),1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        if (library) run(s.pose_crowd,{keep,start,library,part[now],s.weights,bone[now],p});
        else run(s.pose,{keep,start,s.expression,s.rows,moods[now],s.weights,bone[now],p});
        run(s.normals,{corners,first,list,p,n});
        if (int k = groom().hairs) {
            [e setComputePipelineState:s.hang];
            id<MTLBuffer> b[] = {groom().points,p,s.weights,bone[now],hung,place,s.mean};
            for (NSUInteger i = 0; i < 7; ++i) [e setBuffer:b[i] offset:0 atIndex:i];
            auto& cut = hair::styles[int(tints()->style)];
            F3 far = pack(sway*std::min(1.f,(cut.top+cut.side)/0.6f));
            [e setBytes:&far length:sizeof far atIndex:7];
            [e dispatchThreads:MTLSizeMake(NSUInteger(k*hair::Points),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [e endEncoding];
    }

    void gild(id<MTLCommandBuffer> cmd, const Scene& scene) {  // light on the hair
        int k = groom().hairs;
        if (!k) return;
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:s.gild];
        [e setBuffer:hung offset:0 atIndex:0];
        [e setBuffer:groom().points offset:0 atIndex:1];
        [e setBytes:&scene length:sizeof scene atIndex:2];
        [e setBytes:tints() length:sizeof(Tint) atIndex:3];
        [e setBuffer:glow offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake(NSUInteger(k*hair::Points),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e endEncoding];
    }

    // Light one person. Someone lit every frame keeps what earlier rays found, so a few new ones each time will do.
    void shine(id<MTLCommandBuffer> cmd, const Scene& scene, int i, bool again) {
        size.share = again ? 8 : library ? 4 : 1;
        ++size.turn;
        NSUInteger from = NSUInteger(i)*size.keep;
        auto g = static_cast<MTLAccelerationStructureTriangleGeometryDescriptor*>(build.geometryDescriptors[0]);
        g.vertexBufferOffset = from*12;
        auto a = [cmd accelerationStructureCommandEncoder];
        if (!shape) {
            auto z = [s.device accelerationStructureSizesWithDescriptor:build];
            shape = [s.device newAccelerationStructureWithSize:z.accelerationStructureSize];
            scratch = [s.device newBufferWithLength:std::max(z.buildScratchBufferSize,z.refitScratchBufferSize) options:MTLResourceStorageModePrivate];
            [a buildAccelerationStructure:shape descriptor:build scratchBuffer:scratch scratchBufferOffset:0];
        } else [a refitAccelerationStructure:shape descriptor:build destination:shape scratchBuffer:scratch scratchBufferOffset:0];
        [a endEncoding];
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:s.light];
        [e setBytes:&size length:sizeof size atIndex:0];
        [e setBytes:&scene length:sizeof scene atIndex:1];
        [e setBuffer:p offset:from*12 atIndex:2];
        [e setBuffer:n offset:from*12 atIndex:3];
        [e setBuffer:raw offset:0 atIndex:4];
        [e setAccelerationStructure:shape atBufferIndex:5];
        [e setBuffer:keep offset:0 atIndex:6];
        [e setBuffer:s.mean offset:0 atIndex:7];
        [e setBuffer:groom().shade offset:0 atIndex:8];
        [e dispatchThreads:MTLSizeMake(size.keep,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e setComputePipelineState:s.spread];
        for (int k = 0; k < 4; ++k) {
            [e setBuffer:nearFirst offset:0 atIndex:0];
            [e setBuffer:near offset:0 atIndex:1];
            [e setBuffer:p offset:from*12 atIndex:2];
            [e setBuffer:k == 0 ? raw : k%2 ? spare : lit offset:k%2 || k == 0 ? 0 : from*16 atIndex:3];
            [e setBuffer:k%2 ? lit : spare offset:k%2 ? from*16 : 0 atIndex:4];
            [e setBuffer:s.look offset:0 atIndex:5];
            [e setBuffer:keep offset:0 atIndex:6];
            [e dispatchThreads:MTLSizeMake(size.keep,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [e endEncoding];
    }

    void draw(id<MTLRenderCommandEncoder> e, const Scene& scene) {
        if (!show) return;
        id<MTLBuffer> b[] = {p,n,lit,keep,s.mean,s.look};
        [e setVertexBytes:&size length:sizeof size atIndex:0];
        [e setVertexBytes:&scene length:sizeof scene atIndex:1];
        [e setFragmentBytes:&scene length:sizeof scene atIndex:0];
        [e setFragmentBuffer:tint[now] offset:0 atIndex:1];
        [e setFragmentTexture:s.pores atIndex:0];
        [e setFragmentTexture:s.tone atIndex:1];
        [e setFragmentTexture:s.relief atIndex:2];
        [e setFragmentTexture:s.sheen atIndex:3];
        [e setVertexBuffer:s.flat offset:0 atIndex:9];
        for (NSUInteger i = 0; i < 6; ++i) [e setVertexBuffer:b[i] offset:0 atIndex:i+2];
        [e setVertexBuffer:tint[now] offset:0 atIndex:8];
        [e setRenderPipelineState:library ? s.far : s.skin];
        [e setDepthStencilState:s.write];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh.solid indexType:MTLIndexTypeUInt32 indexBuffer:corners indexBufferOffset:0 instanceCount:NSUInteger(show)];
        if (groom().hairs) {
            [e setRenderPipelineState:s.locks];
            float width = hair::styles[int(tints()->style)].width;
            [e setVertexBytes:&scene length:sizeof scene atIndex:0];
            [e setVertexBytes:tints() length:sizeof(Tint) atIndex:1];
            [e setVertexBuffer:hung offset:0 atIndex:2];
            [e setVertexBuffer:glow offset:0 atIndex:3];
            [e setVertexBytes:&width length:4 atIndex:4];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:hair::Points*2 instanceCount:NSUInteger(groom().hairs)];
            [e setVertexBytes:&size length:sizeof size atIndex:0];
            [e setVertexBytes:&scene length:sizeof scene atIndex:1];
            for (NSUInteger i = 0; i < 6; ++i) [e setVertexBuffer:b[i] offset:0 atIndex:i+2];
        }
        if (few.hairs) {  // sort people by hairstyle, then draw each style once
            [e setRenderPipelineState:s.tufts];
            [e setVertexBytes:&scene length:sizeof scene atIndex:0];
            [e setVertexBuffer:tint[now] offset:0 atIndex:1];
            [e setVertexBytes:&few length:sizeof few atIndex:4];
            [e setVertexBuffer:bone[now] offset:0 atIndex:6];
            auto list = static_cast<uint32_t*>(wearing[now].contents);
            size_t from = 0;
            for (int k = 0; k < hair::Styles; ++k) {
                size_t to = from;
                for (int i = 0; i < show; ++i) if (int(tints()[i].style) == k && tints()[i].place.y > -100) list[to++] = uint32_t(i);
                if (to > from && s.grooms[size_t(k)].hairs && !curly(k)) {
                    [e setVertexBuffer:tufts[size_t(k)] offset:0 atIndex:3];
                    [e setVertexBuffer:wearing[now] offset:from*4 atIndex:5];
                    [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:few.points*2 instanceCount:(to-from)*few.hairs];
                }
                from = to;
            }
            [e setVertexBytes:&size length:sizeof size atIndex:0];
            [e setVertexBytes:&scene length:sizeof scene atIndex:1];
            for (NSUInteger i = 0; i < 6; ++i) [e setVertexBuffer:b[i] offset:0 atIndex:i+2];
        }
        if (size.strands) {
            [e setRenderPipelineState:s.hair];
            [e setVertexBuffer:strands offset:0 atIndex:5];
            [e setVertexBuffer:tint[now] offset:0 atIndex:6];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:8 instanceCount:size.strands*NSUInteger(count)];
            [e setVertexBuffer:keep offset:0 atIndex:5];
            [e setVertexBuffer:s.mean offset:0 atIndex:6];
        }
        [e setRenderPipelineState:s.cornea];
        [e setDepthStencilState:s.test];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh.corners.size()-mesh.solid indexType:MTLIndexTypeUInt32 indexBuffer:corners indexBufferOffset:mesh.solid*4 instanceCount:NSUInteger(show)];
    }
};

static void paint(Studio& s, id<MTLCommandBuffer> cmd, id<MTLTexture> to, const Scene& view, const std::vector<Cast*>& casts) {
    s.resize(to.width,to.height);
    auto d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = s.color;
    d.colorAttachments[0].resolveTexture = s.image;
    d.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    d.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    d.depthAttachment.texture = s.depth;
    d.depthAttachment.clearDepth = 1;
    d.depthAttachment.loadAction = MTLLoadActionClear;
    d.depthAttachment.storeAction = MTLStoreActionDontCare;
    auto e = [cmd renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:s.back];
    [e setDepthStencilState:s.test];
    [e setFragmentBytes:&view length:sizeof view atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    for (Cast* c : casts) c->draw(e,view);
    [e endEncoding];
    d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = to;
    d.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    d.colorAttachments[0].storeAction = MTLStoreActionStore;
    e = [cmd renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:s.finish];
    [e setFragmentTexture:s.image atIndex:0];
    [e setFragmentBytes:&view length:sizeof view atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
}

static void save(id<MTLTexture> t, const std::string& path) {
    NSUInteger w = t.width, h = t.height;
    auto r = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nil pixelsWide:NSInteger(w) pixelsHigh:NSInteger(h) bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO
                                                 colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:NSInteger(w*4) bitsPerPixel:32];
    [t getBytes:r.bitmapData bytesPerRow:w*4 fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0];
    for (NSUInteger i = 0; i < w*h; ++i) { std::swap(r.bitmapData[i*4],r.bitmapData[i*4+2]); r.bitmapData[i*4+3] = 255; }
    [[r representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:@(path.c_str()) atomically:YES];
}

// Read identity, expression, turns and moves for some faces; write every point. check_gnm.py compares them with Google's code.
static void evaluate(Studio& s, const std::string& in, const std::string& out) {
    int I = s.model.identity, E = s.model.expression;
    FILE* f = std::fopen(in.c_str(),"rb");
    if (!f) throw std::runtime_error("cannot open "+in);
    std::fseek(f,0,SEEK_END);
    int n = int(size_t(std::ftell(f))/4/size_t(I+E+15));
    std::rewind(f);
    std::vector<float> x(size_t(n)*size_t(I+E+15));
    if (std::fread(x.data(),4,x.size(),f) != x.size()) throw std::runtime_error("cannot read "+in);
    std::fclose(f);
    Cast c(s,s.model.full(),n,0);
    std::memcpy(c.who(),x.data(),size_t(n*I)*4);
    std::memcpy(c.mood(),&x[size_t(n*I)],size_t(n*E)*4);
    for (int i = 0; i < n; ++i) {
        const float *r = &x[size_t(n*(I+E)+i*12)], *t = &x[size_t(n*(I+E+12)+i*3)];
        V3 turns[4];
        for (int k = 0; k < 4; ++k) turns[k] = {r[k*3],r[k*3+1],r[k*3+2]};
        c.stand(i,&x[size_t(i*I)],turns,V3{t[0],t[1],t[2]});
    }
    auto cmd = [s.queue commandBuffer];
    c.form(cmd,0,n);
    [cmd commit];
    [cmd waitUntilCompleted];
    std::vector<float> v(size_t(n)*size_t(s.model.points)*3);
    auto p = static_cast<const float*>(c.p.contents);
    for (int i = 0; i < n; ++i) for (size_t k = 0; k < c.mesh.keep.size(); ++k)
        std::copy_n(p+(size_t(i)*c.mesh.keep.size()+k)*3,3,&v[(size_t(i)*size_t(s.model.points)+c.mesh.keep[k])*3]);
    f = std::fopen(out.c_str(),"wb");
    std::fwrite(v.data(),4,v.size(),f);
    std::fclose(f);
}

// ---- the crowd ----

struct Someone {
    Person is, next;
    float change = 1;            // from `is` to `next`, 0 to 1
    V3 home, place;
    float out = 0, lit = 0;      // out: 0 at home, 1 on stage
    std::vector<Part> mood;      // expressions on this face now, fading in and out
    uint32_t feel = 0;           // the one it is moving to
    float much = 0.4f, calm = 0;  // how strongly, and until when
    float blink = 1, nextBlink = 0, quick;
    float yaw = 0, pitch = 0, eyeYaw = 0, eyePitch = 0;
    float wave = -1;             // when the wave going round reaches them
    float yawing = 0, pitching = 0, nextJump = 0;
    simd_float2 jump = {0,0};
};

struct World {
    Studio& s;
    std::mt19937 rng;
    std::vector<Someone> all;
    static constexpr int Kinds = 6;                 // of each of the 20 expressions
    std::vector<std::vector<float>> moods;          // two each: around the eyes, and the rest; last, both eyes closed
    static constexpr int Groups = 3;
    std::unique_ptr<Cast> crowd[Groups], front[2];  // crowd: near rows, middle, far
    int first[Groups+1] = {};                       // who starts each group
    int group(int i) const { return i < first[1] ? 0 : i < first[2] ? 1 : 2; }
    int who[2] = {-1,-1}, chosen = -1, turn = 0, next = 0, frames = 0;
    float time = 0, spot = 0, idle = 0, still = 99;
    enum Wave { None, Smile, Change } wave = None;
    simd_float2 mouse = {0,0};   // -1 to 1, y up
    Scene view;
    V3 eye, to;
    float angle = 0;
    int pick = 5;                // the label the next smile uses
    const V3 stage = {0,0.12f,1.05f};

    float any(float a, float b) { return std::uniform_real_distribution<float>(a,b)(rng); }

    World(Studio& studio, uint32_t seed, int people) : s(studio), rng(seed) {
        size_t E = size_t(s.model.expression);
        std::vector<uint8_t> eyes(E,0);
        for (const char* name : {"left_eye_region","right_eye_region"}) {
            auto [first,count] = s.model.range[name];
            std::fill_n(eyes.begin()+first,count,1);
        }
        for (int label = 0; label < 20; ++label) for (int k = 0; k < Kinds; ++k) {
            auto m = s.moods.sample(rng,{label},0.35f);
            for (int part = 1; part >= 0; --part) {
                moods.push_back(m);
                for (size_t n = 0; n < E; ++n) if (eyes[n] != part) moods.back()[n] = 0;
            }
        }
        // Google's winks close one eye each; a blink takes the closed half of both.
        auto left = s.moods.sample(rng,{13},0), right = s.moods.sample(rng,{14},0);
        moods.emplace_back(E,0.f);
        for (const char* name : {"left_eye_region","right_eye_region"}) {
            auto [first,count] = s.model.range[name];
            float a = 0, b = 0;
            for (int k = first; k < first+count; ++k) { a += left[size_t(k)]*left[size_t(k)]; b += right[size_t(k)]*right[size_t(k)]; }
            for (int k = first; k < first+count; ++k) moods.back()[size_t(k)] = (a > b ? left : right)[size_t(k)];
        }
        // Rows on risers, each as wide as the window sees, until everyone has a place.
        for (int row = 0; int(all.size()) < people; ++row) {
            float z = -0.44f*float(row), width = (2.6f-z)*0.56f+0.2f;
            int n = int(2*width/0.315f);
            for (int i = 0; i < n && int(all.size()) < people; ++i) {
                Someone p;
                p.is = p.next = s.meet(rng);
                p.home = p.place = V3{(float(i)-float(n-1)/2+(row%2 ? 0.25f : -0.25f))*0.315f+any(-0.025f,0.025f),0.125f*float(row)+any(-0.03f,0.03f),z+any(-0.05f,0.05f)};
                p.nextBlink = any(0,5);
                p.quick = any(2.5f,6);
                relax(p);
                all.push_back(std::move(p));
            }
        }
        constexpr int ends[] = {100,350,1<<30}, hairs[] = {380,110,36};
        constexpr size_t faces[] = {6500,1300,800};
        for (int k = 0; k < Groups; ++k) {
            first[k+1] = std::min(people,ends[k]);
            crowd[k] = std::make_unique<Cast>(s,s.model.coarse(faces[k]),std::max(1,first[k+1]-first[k]),1,hairs[k]);
        }
        s.styles = {};
        for (auto& c : crowd) c->learn(moods);
        for (auto& f : front) f = std::make_unique<Cast>(s,s.model.full(),1,2);
        look(1);
    }

    uint32_t kind(int label) { return uint32_t(label*Kinds+int(rng()%Kinds)); }

    void relax(Someone& p) {  // an ordinary face
        int label[] = {5,5,5,10,6,13,17,8}, i = int(rng()%8);
        p.feel = kind(label[i]);
        p.much = i < 4 ? any(0.3f,0.95f) : any(0.05f,0.35f);
        p.calm = time+any(2,9);
    }

    void choose(int i) {
        chosen = i;
        if (i < 0) return;
        int f = who[0] == i ? 0 : who[1] == i ? 1 : who[0] < 0 ? 0 : who[1] < 0 ? 1 : all[size_t(who[0])].out < all[size_t(who[1])].out ? 0 : 1;
        who[f] = i;
        all[size_t(i)].feel = kind(5);
        all[size_t(i)].much = any(0.25f,0.5f);
        all[size_t(i)].calm = time+4;
    }

    void begin(Wave w) {
        wave = w;
        for (auto& p : all) p.wave = time+simd_length(p.place-V3{0,0,1})/7+any(0,0.15f);
    }

    void look(float dt) {  // move the camera
        V3 e = {0.02f,stage.y+0.300f,stage.z+1.36f}, t = {0,stage.y+0.262f,stage.z+0.03f};
        float a = 0.268f, k = spot*spot*(3-2*spot);
        V3 wideEye = {0,0.86f,2.6f}, wideTo = {0,0.665f,-0.9f};
        eye = simd_mix(wideEye,e,V3{k,k,k});
        to = simd_mix(wideTo,t,V3{k,k,k});
        eye += V3{std::sin(time*0.23f)*0.03f,std::sin(time*0.31f)*0.015f,0}*(1-0.6f*k);
        angle = std::exp(mix(std::log(0.52f),std::log(a),k));
        (void)dt;
    }

    V3 ray(simd_float2 m, float ratio) const {
        V3 z = simd_normalize(eye-to), x = simd_normalize(simd_cross(V3{0,1,0},z)), y = simd_cross(z,x);
        float h = std::tan(angle/2);
        return simd_normalize(x*m.x*h*ratio+y*m.y*h-z);
    }

    int under(simd_float2 m, float ratio) const {  // who is under the cursor
        V3 d = ray(m,ratio);
        int best = -1;
        float near = 1e9f;
        for (size_t i = 0; i < all.size(); ++i) {
            V3 o = all[i].place+V3{0,0.29f,0.03f}-eye;
            float t = simd_dot(o,d);
            if (t > 0 && simd_length(o-d*t) < 0.125f && t < near) { near = t; best = int(i); }
        }
        return best;
    }

    void update(float dt, float ratio) {
        time += dt;
        still += dt;
        idle += dt;
        bool on = chosen >= 0;
        spot += std::clamp((on ? 1.f : 0.f)-spot,-dt/1.5f,dt/1.5f);
        look(dt);
        for (auto& c : crowd) c->now = 1-c->now;
        for (auto& f : front) f->now = 1-f->now;
        V3 aim = still > 2.5f ? eye : eye+ray(mouse,ratio)*(on ? 0.75f : 1.25f);
        size_t E = size_t(s.model.expression), I = size_t(s.model.identity);
        for (auto& w : changed) w[0] = 1<<30, w[1] = 0;
        for (size_t i = 0; i < all.size(); ++i) {
            Someone& p = all[i];
            if (p.wave >= 0 && time > p.wave) {
                p.wave = -1;
                if (wave == Smile) { p.feel = kind(pick); p.much = any(0.8f,1.1f); p.calm = time+any(2.5f,4); }
                if (wave == Change) { p.is = now(p); p.next = s.meet(rng); p.change = 0; }
            }
            if (time > p.calm) relax(p);
            float ease = 1-std::exp(-dt*(p.wave == -1 && p.calm > time+2 ? 6.f : 3.2f)), much = p.much;
            bool known = false;
            for (auto& m : p.mood) { bool it = m.which == p.feel; known |= it; m.much += ((it ? much : 0)-m.much)*ease; }
            if (!known) {
                if (p.mood.size() == 4) p.mood.erase(std::min_element(p.mood.begin(),p.mood.end(),[](auto& a, auto& b) { return a.much < b.much; }));
                p.mood.push_back({p.feel,much*ease});
            }
            if (time > p.nextBlink) { p.blink = 0; p.nextBlink = time+any(1.5f,6); }
            p.blink = std::min(1.f,p.blink+dt/0.30f);  // lids drop quickly and lift slowly
            float lid = step(0,0.24f,p.blink)*(1-step(0.36f,1,p.blink));
            // step out to the stage and back, over the heads of the others
            float goal = int(i) == chosen ? 1 : 0;
            p.out += std::clamp(goal-p.out,-dt/1.3f,dt/1.3f);
            float k = p.out*p.out*(3-2*p.out);
            p.place = simd_mix(p.home,stage,V3{k,k,k})+V3{0,0.38f*std::sin(k*float(M_PI))*std::min(1.f,-p.home.z*0.4f+0.3f),0};
            float far = std::exp(0.075f*std::min(0.f,p.place.z)), want = std::max(k,far*mix(1.f,0.075f,spot));
            p.lit += (want-p.lit)*(1-std::exp(-dt*5));
            // turn towards the cursor: the eyes first, the head after them
            V3 d = simd_normalize(aim-p.place-V3{0,0.30f,0.09f});
            float yaw = std::atan2(d.x,d.z), pitch = -std::asin(d.y), q = 1-std::exp(-dt*38), w = p.quick*1.7f, was = p.yaw;
            auto ease2 = [&](float& x, float& v, float to) { v += (w*w*(to-x)-2*w*v)*dt; x += v*dt; };  // sets off gently, arrives gently
            ease2(p.yaw,p.yawing,std::clamp(yaw*0.72f,-0.9f,0.9f));
            ease2(p.pitch,p.pitching,std::clamp(pitch*0.62f,-0.5f,0.5f));
            if (time > p.nextJump) {  // eyes never rest: they jump between points on what they look at
                p.jump = {any(-0.035f,0.035f),any(-0.022f,0.022f)};
                p.nextJump = time+any(0.35f,2.2f);
            }
            p.eyeYaw += (std::clamp(yaw-p.yaw,-0.6f,0.6f)+p.jump.x-p.eyeYaw)*q;
            p.eyePitch += (std::clamp(pitch-p.pitch,-0.4f,0.4f)+p.jump.y-p.eyePitch)*q;
            float breath = 0.006f*std::sin(time*1.3f+float(i)*1.7f), tilt = 0.05f*std::sin(time*0.37f+float(i)*3.3f);
            V3 turns[] = {{p.pitch*0.35f+breath,p.yaw*0.4f,tilt*0.4f},{p.pitch*0.65f,p.yaw*0.6f,tilt},{p.eyePitch,p.eyeYaw,0},{p.eyePitch,p.eyeYaw,0}};
            bool fresh = p.change < 1;
            if (fresh) { p.change = std::min(1.f,p.change+dt/0.9f); }
            Person me = fresh ? now(p) : p.next;
            me.tint.lit = p.lit;
            me.tint.place = pack(p.place);
            auto fill = [&](Cast& c, int slot) {
                std::copy_n(me.who.data(),I,c.who()+size_t(slot)*I);
                Part parts[9] = {};
                int n = 0;
                for (auto& m : p.mood) { parts[n++] = {m.which*2,m.much*(1-lid)*0.45f}; parts[n++] = {m.which*2+1,m.much}; }
                parts[8] = {uint32_t(moods.size()-1),lid};
                if (c.library) std::copy_n(parts,9,static_cast<Part*>(c.part[c.now].contents)+slot*9);
                else {
                    float* m = c.mood()+size_t(slot)*E;
                    std::fill_n(m,E,0.f);
                    for (auto& q : parts) for (size_t k = 0; k < E; ++k) m[k] += q.much*moods[q.which][k];
                }
                c.tints()[slot] = me.tint;
                c.stand(slot,me.who.data(),turns,V3{0,0,0});
            };
            int g = group(int(i)), slot = int(i)-first[g];
            Cast& c = *crowd[g];
            fill(c,slot);
            if (fresh) { int* w = changed[g]; w[0] = std::min(w[0],slot); w[1] = std::max(w[1],slot+1); }
            for (int f = 0; f < 2; ++f) if (who[f] == int(i)) {
                fill(*front[f],0);
                // hair swings behind the head and settles
                Swing& s = swing[f];
                float turned = std::clamp((p.yaw-was)/std::max(dt,1e-3f),-3.f,3.f);
                V3 to = {-0.030f*turned,0,0.012f*std::abs(turned)*-1};
                s.v += (to-s.x)*110*dt-s.v*std::min(1.f,8.5f*dt);
                s.x += s.v*dt;
                front[f]->sway = simd_clamp(s.x,V3{-0.05f,-0.05f,-0.05f},V3{0.05f,0.05f,0.05f});
                c.tints()[slot].place.y = -1000;  // drawn in full detail instead
                if (p.out <= 0 && goal == 0) { who[f] = -1; c.tints()[slot].place = pack(p.place); }
            }
        }
    }
    struct Swing { V3 x = {0,0,0}, v = {0,0,0}; } swing[2];
    int lit[2] = {-1,-1};   // who the light on each close-up belongs to
    int changed[Groups][2] = {};  // in each crowd, the people who look different now

    static Person now(const Someone& p) {
        Person m = p.next;
        float t = p.change*p.change*(3-2*p.change);
        for (size_t k = 0; k < m.who.size(); ++k) m.who[k] = mix(p.is.who[k],m.who[k],t);
        auto a = reinterpret_cast<const float*>(&p.is.tint);
        auto b = reinterpret_cast<float*>(&m.tint);
        for (size_t k = 0; k < sizeof(Tint)/4; ++k) b[k] = mix(a[k],b[k],t);
        m.tint.style = t < 0.5f ? p.is.tint.style : p.next.tint.style;
        return m;
    }

    double spent[3] = {};
    void mark(id<MTLCommandBuffer> __strong& cmd, int stage) {  // for --split: run what is queued and time it
        if (!splitting) return;
        [cmd commit];
        [cmd waitUntilCompleted];
        spent[stage] += cmd.GPUEndTime-cmd.GPUStartTime;
        cmd = [s.queue commandBuffer];
    }
    bool splitting = false;

    id<MTLCommandBuffer> draw(id<MTLCommandBuffer> cmd, id<MTLTexture> t, int lights) {
        view = scene(float(t.width),float(t.height),eye,to,angle);
        view.time = time;
        view.fade = mix(0.35f,0.55f,spot);
        view.focus = mix(3.1f,1.30f,spot);
        view.blur = mix(0.35f,1.5f,spot);
        // Up close, the front rows hide everyone behind them
        for (int k = 0; k < Groups; ++k) {
            int i = first[k];
            while (i < first[k+1] && (spot < 0.995f || !frames || all[size_t(i)].home.z > -3.4f)) ++i;
            crowd[k]->show = i-first[k];
        }
        for (int k = 0; k < Groups; ++k) crowd[k]->form(cmd,frames ? changed[k][0] : 0,frames ? changed[k][1] : crowd[k]->count);
        mark(cmd,0);
        for (int i = 0; i < std::min(lights,int(all.size())); ++i) {
            if (next-first[group(next)] < crowd[group(next)]->show) crowd[group(next)]->shine(cmd,view,next-first[group(next)],false);
            next = (next+1)%int(all.size());
        }
        std::vector<Cast*> casts = {crowd[0].get(),crowd[1].get(),crowd[2].get()};
        for (int f = 0; f < 2; ++f) if (who[f] >= 0) {
            front[f]->form(cmd,0,1);
            front[f]->shine(cmd,view,0,lit[f] == who[f] && all[size_t(who[f])].out > 0.02f);
            front[f]->gild(cmd,view);
            lit[f] = who[f];
            casts.push_back(front[f].get());
        }
        mark(cmd,1);
        paint(s,cmd,t,view,casts);
        ++frames;
        return cmd;
    }
};

// ---- the window ----

@interface Stage : MTKView <MTKViewDelegate>
@property (nonatomic) World* world;
@property (nonatomic) float limit;  // quit after this many seconds; 0 means never
- (void)prepare;
@end

@implementation Stage {
    dispatch_semaphore_t slots;
    CFTimeInterval last, began;
    std::atomic<double> gpu;
    int drawn;
    NSTextField* hint;
}
- (void)prepare {
    self.delegate = self;
    self.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    self.preferredFramesPerSecond = 60;
    self.autoResizeDrawable = NO;
    slots = dispatch_semaphore_create(2);
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:NSZeroRect options:NSTrackingMouseMoved|NSTrackingActiveInKeyWindow|NSTrackingInVisibleRect owner:self userInfo:nil]];
    hint = [NSTextField labelWithString:@"Click a face.   Space: everyone smiles.   R: everyone becomes someone else."];
    hint.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
    hint.textColor = [NSColor colorWithWhite:1 alpha:0.75];
    hint.translatesAutoresizingMaskIntoConstraints = NO;
    [self addSubview:hint];
    [hint.centerXAnchor constraintEqualToAnchor:self.centerXAnchor].active = YES;
    [hint.bottomAnchor constraintEqualToAnchor:self.bottomAnchor constant:-20].active = YES;
    int first = std::min(3,int(_world->all.size())-1);
    _world->choose(first);  // open on one face, then show everyone
    _world->spot = 1;
    _world->all[size_t(first)].out = 1;
    _world->idle = -1000;
    [self fit];
}
- (void)fit {  // 1.5 pixels a point keeps 60 frames a second on an M3 Air
    double k = std::min(1.5,1900/std::max(1.0,double(self.bounds.size.width)));
    self.drawableSize = CGSizeMake(std::round(self.bounds.size.width*k),std::round(self.bounds.size.height*k));
}
- (void)setFrameSize:(NSSize)size { [super setFrameSize:size]; [self fit]; }
- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size { (void)view; (void)size; }
- (void)drawInMTKView:(MTKView*)view {
    dispatch_semaphore_wait(slots,DISPATCH_TIME_FOREVER);
    CFTimeInterval now = CACurrentMediaTime();
    if (!began) began = last = now;
    float dt = std::min(0.05f,float(now-last));
    last = now;
    World& w = *_world;
    if (w.idle < -100 && now-began > 4.5) { w.idle = 0; w.choose(-1); }
    else if (w.idle > 11) {  // left alone, someone steps up now and then
        w.idle = w.chosen < 0 ? 3 : 0;
        w.choose(w.chosen < 0 ? int(w.rng()%std::min<size_t>(w.all.size(),160)) : -1);
    }
    id<CAMetalDrawable> to = view.currentDrawable;
    if (!to) { dispatch_semaphore_signal(slots); return; }
    w.update(dt,float(to.texture.width)/float(to.texture.height));
    auto cmd = w.draw([w.s.queue commandBuffer],to.texture,w.frames ? 1 : int(w.all.size()));
    [cmd presentDrawable:to];
    dispatch_semaphore_t done = slots;
    auto spent = &gpu;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> c) { *spent = *spent+(c.GPUEndTime-c.GPUStartTime); dispatch_semaphore_signal(done); }];
    [cmd commit];
    if (++drawn == 20) { began = w.idle < -100 ? now : began; gpu = 0; }
    if (_limit > 0 && now-began > _limit) {
        std::printf("%.0f frames a second, GPU %.1f ms a frame\n",(drawn-20)/(now-began),gpu*1e3/(drawn-20));
        [NSApp terminate:nil];
    }
}
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)acceptsFirstMouse:(NSEvent*)e { (void)e; return YES; }
- (simd_float2)where:(NSEvent*)e {
    NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    return simd_make_float2(float(p.x/self.bounds.size.width*2-1),float(p.y/self.bounds.size.height*2-1));
}
- (void)mouseMoved:(NSEvent*)e { _world->mouse = [self where:e]; _world->still = 0; if (_world->idle > 0) _world->idle = 0; }
- (void)mouseDragged:(NSEvent*)e { [self mouseMoved:e]; }
- (void)mouseDown:(NSEvent*)e {
    [self mouseMoved:e];
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext* c) { c.duration = 1; self->hint.animator.alphaValue = 0; }];
    World& w = *_world;
    w.idle = 0;
    int i = w.under(w.mouse,float(self.bounds.size.width/self.bounds.size.height));
    w.choose(w.chosen >= 0 && (i < 0 || i == w.chosen) ? -1 : i);
}
- (void)keyDown:(NSEvent*)e {
    World& w = *_world;
    unichar k = e.charactersIgnoringModifiers.length ? [e.charactersIgnoringModifiers.lowercaseString characterAtIndex:0] : 0;
    w.idle = 0;
    if (k == 27) { if (w.chosen >= 0) w.choose(-1); else [self.window close]; }
    else if (k == ' ') { w.pick = 5; w.begin(World::Smile); }
    else if (k == 'r') w.begin(World::Change);
    else if (k >= '1' && k <= '9') {
        int labels[] = {10,0,4,12,19,18,15,2,13};
        w.pick = labels[k-'1'];
        w.begin(World::Smile);
    } else [super keyDown:e];
}
@end

int main(int argc, char** argv) {
    @autoreleasepool {
        std::map<std::string,std::string> o = {{"dir","."},{"data","data"},{"seed","1"},{"size","1400x875"},{"people","1000"},{"seconds","3"},{"pick","-1"},{"mouse",""}};
        for (int i = 1; i+1 < argc; i += 2) o[argv[i]+2] = argv[i+1];
        try {
            if (o.count("style")) only = std::clamp(std::stoi(o["style"]),0,hair::Styles-1);
            Studio s(o["dir"],o["data"]);
            if (o.count("check")) { evaluate(s,o["check"],o["out"]); return 0; }
            World world(s,uint32_t(std::stoi(o["seed"])),std::clamp(std::stoi(o["people"]),1,2000));
            int w = 0, h = 0;
            std::sscanf(o["size"].c_str(),"%dx%d",&w,&h);
            if (!o.count("shot")) {
                NSApplication* app = NSApplication.sharedApplication;
                app.activationPolicy = NSApplicationActivationPolicyRegular;
                auto menu = [NSMenu new], items = [NSMenu new];
                [items addItemWithTitle:@"Quit" action:@selector(terminate:) keyEquivalent:@"q"];
                [menu addItem:[NSMenuItem new]];
                menu.itemArray[0].submenu = items;
                app.mainMenu = menu;
                NSRect frame = NSMakeRect(0,0,1200,750);
                auto window = [[NSWindow alloc] initWithContentRect:frame styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable|NSWindowStyleMaskResizable|NSWindowStyleMaskFullSizeContentView
                                                           backing:NSBackingStoreBuffered defer:NO];
                window.title = @(("MetalHuman: "+std::to_string(world.all.size())+" people who don't exist").c_str());
                window.titlebarAppearsTransparent = YES;
                window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
                window.minSize = NSMakeSize(640,420);
                window.releasedWhenClosed = NO;
                auto view = [[Stage alloc] initWithFrame:frame device:s.device];
                view.world = &world;
                view.limit = o.count("limit") ? std::stof(o["limit"]) : 0;
                [view prepare];
                window.contentView = view;
                [window center];
                [window makeFirstResponder:view];
                [window makeKeyAndOrderFront:nil];
                [app activateIgnoringOtherApps:YES];
                [NSNotificationCenter.defaultCenter addObserverForName:NSWindowWillCloseNotification object:window queue:nil usingBlock:^(NSNotification*) { [app terminate:nil]; }];
                [app run];
            } else {
                auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:NSUInteger(w) height:NSUInteger(h) mipmapped:NO];
                d.usage = MTLTextureUsageRenderTarget;
                auto t = [s.device newTextureWithDescriptor:d];
                if (std::stoi(o["pick"]) >= 0) world.choose(std::min(std::stoi(o["pick"]),int(world.all.size())-1));
                float x = 0, y = 0;
                if (std::sscanf(o["mouse"].c_str(),"%f,%f",&x,&y) == 2) { world.mouse = {x,y}; world.still = -1e9f; }
                if (o.count("feel")) for (auto& p : world.all) { p.feel = uint32_t(std::stoi(o["feel"])*World::Kinds); p.much = 1; p.calm = 1e9f; }
                if (o["wave"] == "smile") world.begin(World::Smile);
                if (o["wave"] == "change") world.begin(World::Change);
                double gpu = 0, cpu = 0;
                int n = int(std::stof(o["seconds"])*30);
                for (int i = 0; i < n; ++i) @autoreleasepool {
                    auto t0 = CACurrentMediaTime();
                    world.update(1.f/30,float(w)/float(h));
                    world.splitting = o.count("split") && i > n/2;
                    auto cmd = world.draw([s.queue commandBuffer],t,i ? (o.count("lights") ? std::stoi(o["lights"]) : 3) : int(world.all.size()));
                    [cmd commit];
                    auto t1 = CACurrentMediaTime();
                    [cmd waitUntilCompleted];
                    if (cmd.error) Studio::fail(cmd.error,"the GPU");
                    if (i > n/2) { gpu += cmd.GPUEndTime-cmd.GPUStartTime; cpu += t1-t0; }
                }
                std::printf("%zu people, %u, %u or %u triangles each: GPU %.1f ms, CPU %.1f ms a frame\n",world.all.size(),world.crowd[0]->mesh.solid/3,world.crowd[1]->mesh.solid/3,world.crowd[2]->mesh.solid/3,gpu*1e3/(n-n/2-1),cpu*1e3/(n-n/2-1));
                if (o.count("split")) std::printf("shape %.1f, light %.1f, draw %.1f ms\n",world.spent[0]*1e3/(n-n/2-1),world.spent[1]*1e3/(n-n/2-1),gpu*1e3/(n-n/2-1));
                save(t,o["shot"]);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr,"people: %s\n",e.what());
            return 1;
        }
    }
}
