// People who do not exist: Google's GNM head model on Metal, live. See README.md.
#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <MetalKit/MetalKit.h>
#import <Vision/Vision.h>
#include <simd/simd.h>
#include <atomic>
#include <mutex>
#include "gnm.hpp"
#include "hair.hpp"
#include "face.hpp"
#include "photo.hpp"

using V3 = simd_float3;
struct F3 { float x, y, z; };
struct Bone { F3 x, y, z, t; };
struct Light { F3 at, u, v, color; };
struct Scene { simd_float4x4 view; F3 eye; float time; Light lights[4]; F3 sky; float exposure; simd_float2 pixels, pad; };
struct Counts { uint32_t identity, expression, regions, keep, people, strands, dress, turn, share, points; };
struct Tint { F3 skin; float blood; F3 iris; float freckles; F3 hair; float stubble, gloss, seed, style, brows; F3 shirt; float lit; F3 place; float lashes, smile; };
struct Strand { uint32_t a, b, c; float u, v; F3 lay; float length, width, lift, kind; };

static F3 pack(V3 v) { return {v.x,v.y,v.z}; }
static float mix(float a, float b, float t) { return a+(b-a)*t; }
static float step(float a, float b, float x) { float t = std::clamp((x-a)/(b-a),0.f,1.f); return t*t*(3-2*t); }

static simd_float3x3 turn(V3 r) {  // axis times angle
    float a = simd_length(r);
    return a < 1e-7f ? matrix_identity_float3x3 : simd_matrix3x3(simd_quaternion(a,r/a));
}

static int only = -1;  // --style: everyone wears this one

struct Person { std::vector<float> who; Tint tint; bool man; };  // who: identity, then the expression worn at rest

// near: 0 the crowd, 1 one person's portrait. sharp: how far away the lens is focused
static Scene scene(float width, float height, V3 eye, V3 to, float angle, float near_ = 0, float sharp = 1) {
    Scene s = {};
    V3 z = simd_normalize(eye-to), x = simd_normalize(simd_cross(V3{0,1,0},z)), y = simd_cross(z,x);
    float f = 1/std::tan(angle/2), near = 0.05f;
    simd_float4x4 v = {{{x.x,y.x,z.x,0},{x.y,y.y,z.y,0},{x.z,y.z,z.z,0},{-simd_dot(x,eye),-simd_dot(y,eye),-simd_dot(z,eye),1}}};
    simd_float4x4 q = {{{f*height/width,0,0,0},{0,f,0,0},{0,0,-1.001f,-1},{0,0,-near*1.001f,0}}};
    s.view = simd_mul(q,v);
    s.eye = pack(eye);
    s.pixels = {width,height};
    s.exposure = 1.95f;
    s.pad = {near_,sharp};
    s.sky = {mix(0.25f,0.13f,near_),mix(0.25f,0.13f,near_),mix(0.26f,0.14f,near_)};
    V3 face = {0,0.285f,0.06f};
    auto lamp = [&](int i, V3 at, float w, float h, V3 color) {
        V3 d = simd_normalize(face-at), u = simd_normalize(simd_cross(V3{0,1,0},d)), up = simd_cross(d,u);
        s.lights[i] = {pack(at),pack(u*w),pack(up*h),pack(color)};
    };
    // A portrait studio: a big soft lamp in front, a second to open the shadows, two behind for the edge of the hair
    // For one person the first is smaller and further round, so the face has a light and a dark side
    float w = mix(0.46f,0.38f,near_);
    lamp(0,simd_mix(V3{-0.72f,0.86f,1.10f},V3{-0.62f,0.92f,1.08f},V3{near_,near_,near_}),w,w,V3{1,0.965f,0.92f}*mix(8.2f,12.8f,near_));
    lamp(1,V3{0.98f,0.36f,1.05f},0.50f,0.55f,V3{0.95f,0.975f,1}*mix(1.15f,0.75f,near_));
    lamp(2,V3{0.75f,0.72f,-0.62f},0.20f,0.46f,V3{0.97f,0.985f,1}*mix(4.0f,5.2f,near_));
    lamp(3,V3{-0.80f,0.66f,-0.62f},0.20f,0.46f,V3{1,0.96f,0.90f}*mix(3.2f,4.2f,near_));
    return s;
}

struct Studio {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> code;
    id<MTLComputePipelineState> neutral, pose, pose_crowd, normals, light, spread, bake, hang, gild;
    id<MTLRenderPipelineState> back, skin, far, cornea, hair, locks, tufts, finish, retouch;
    struct Groom { id<MTLBuffer> points, shade; int hairs = 0; uint32_t each = 0; std::vector<V3> middle; std::vector<uint8_t> under; };  // middle: of each piece, to sort them; under: how deeply it is buried
    std::vector<hair::Groom> styles;  // until the crowd has taken its share
    std::vector<Groom> grooms;  // the last is no hair at all
    id<MTLDepthStencilState> write, test;
    id<MTLBuffer> mean, identity, expression, rows, weights, look, flat, roots;
    id<MTLTexture> color, depth, image, away, plain, pores, tone, relief, sheen, marks;
    gnm::Model model;
    gnm::Decoder people, moods;

    id<MTLBuffer> buffer(const void* data, size_t bytes) { return [device newBufferWithBytes:data length:std::max(bytes,size_t(16)) options:MTLResourceStorageModeShared]; }
    id<MTLBuffer> buffer(size_t bytes) { return [device newBufferWithLength:std::max(bytes,size_t(16)) options:MTLResourceStorageModeShared]; }
    template <class T> id<MTLBuffer> buffer(const std::vector<T>& v) { return buffer(v.data(),v.size()*sizeof(T)); }

    [[noreturn]] static void fail(NSError* e, const char* what) { throw std::runtime_error(std::string(what)+": "+(e ? e.localizedDescription.UTF8String : "unknown error")); }

    // plain: only the head, for the check against Google's code
    Studio(const std::string& dir, const std::string& data, bool plain) : model(data+"/gnm_head.npz",plain ? "" : dir+"/skin/shirt.npz"), people(data+"/identity_decoder_model.npz"), moods(data+"/expression_decoder_model.npz") {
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
        retouch = draw(@"screen",@"photo",1,MTLPixelFormatBGRA8Unorm,0);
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
        marks = mark();
        [b generateMipmapsForTexture:pores];
        [b generateMipmapsForTexture:marks];
        [b endEncoding];
        [cmd commit];
        Scene lit = scene(1,1,V3{0,0.3f,1.4f},V3{0,0.3f,0},0.3f);
        V3 lamps[4];
        for (int i = 0; i < 4; ++i) lamps[i] = {lit.lights[i].at.x,lit.lights[i].at.y,lit.lights[i].at.z};
        size_t n = size_t(model.points);
        if (!plain) styles = hair::all(model,dir+"/hair/strands.npz",data+"/hair.bin",only,lamps);
        std::vector<uint8_t> grown(size_t(hair::Styles)*n);
        for (size_t k = 0; k < styles.size(); ++k) {
            auto& g = styles[k];
            std::copy(g.roots.begin(),g.roots.end(),&grown[k*n]);
            Groom to = {buffer(g.points),buffer(g.shade),g.hairs,uint32_t(g.each),{},g.under};
            for (size_t i = 0; i+1 < g.points.size(); i += hair::Piece+(i%size_t(g.each)+hair::Piece+1 == size_t(g.each))) {
                auto& p = g.points[i+hair::Piece/2];
                to.middle.push_back(V3{model.mean[size_t(p.at)*3],model.mean[size_t(p.at)*3+1],model.mean[size_t(p.at)*3+2]}+V3{float(p.x),float(p.y),float(p.z)}/16);
            }
            grooms.push_back(to);
        }
        roots = buffer(grown);
        grooms.push_back({nil,buffer(std::vector<uint8_t>(n*4,255)),0,0,{},{}});
    }

    // Lips, lash lines and the inside of the mouth as a picture: faces far away have too few points to carry them
    id<MTLTexture> mark() {
        constexpr int W = 1024;
        std::vector<uint8_t> to(size_t(W*W*4),0);
        auto uv = [&](uint32_t v) { return simd_make_float2(model.uv[size_t(v)*2],model.uv[size_t(v)*2+1])*float(W)-0.5f; };
        for (size_t i = 0; i < model.triangles.size(); i += 3) {
            const uint32_t* t = &model.triangles[i];
            const gnm::Look* l[] = {&model.look[t[0]],&model.look[t[1]],&model.look[t[2]]};
            if (int(l[0]->part) != gnm::Skin || int(l[1]->part) != gnm::Skin || int(l[2]->part) != gnm::Skin) continue;
            if (l[0]->lips+l[1]->lips+l[2]->lips+l[0]->lash+l[1]->lash+l[2]->lash+l[0]->tooth+l[1]->tooth+l[2]->tooth == 0) continue;
            simd_float2 a = uv(t[0]), b = uv(t[1]), c = uv(t[2]), low = simd_min(a,simd_min(b,c)), high = simd_max(a,simd_max(b,c));
            float area = (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
            if (std::abs(area) < 1e-6f || high.x-low.x > W/4 || high.y-low.y > W/4) continue;
            for (int y = std::max(0,int(low.y)); y <= std::min(W-1,int(high.y)+1); ++y) for (int x = std::max(0,int(low.x)); x <= std::min(W-1,int(high.x)+1); ++x) {
                float u = ((b.x-float(x))*(c.y-float(y))-(b.y-float(y))*(c.x-float(x)))/area, v = ((c.x-float(x))*(a.y-float(y))-(c.y-float(y))*(a.x-float(x)))/area, w = 1-u-v;
                if (std::min(u,std::min(v,w)) < -0.02f) continue;
                float k[] = {u*l[0]->lips+v*l[1]->lips+w*l[2]->lips,u*l[0]->lash+v*l[1]->lash+w*l[2]->lash,u*l[0]->tooth+v*l[1]->tooth+w*l[2]->tooth};
                for (size_t n = 0; n < 3; ++n) to[size_t(y*W+x)*4+n] = uint8_t(std::clamp(k[n],0.f,1.f)*255+0.5f);
            }
        }
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:W mipmapped:YES];
        d.storageMode = MTLStorageModeShared;
        id<MTLTexture> t = [device newTextureWithDescriptor:d];
        [t replaceRegion:MTLRegionMake2D(0,0,W,W) mipmapLevel:0 withBytes:to.data() bytesPerRow:W*4];
        return t;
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
        away = make(MTLPixelFormatDepth32Float,false);
        plain = make(MTLPixelFormatBGRA8Unorm,false);
    }

    Person meet(std::mt19937& rng) {
        auto any = [&](float a, float b) { return std::uniform_real_distribution<float>(a,b)(rng); };
        Person p;
        p.man = rng()%2;
        int origin = int(rng()%4);
        // Part of the way from the most typical face of the group to a random one: the far ends look odd in person
        p.who = people.sample(rng,{p.man ? 1 : 0,2+origin},0.9f);
        auto usual = people.sample(rng,{p.man ? 1 : 0,2+origin},0);
        size_t I = size_t(model.identity);
        for (size_t i = 0; i < I; ++i) p.who[i] = mix(usual[i],p.who[i],i < 170 ? 0.80f : i < 173 ? 0.3f : 0);  // head, eyes, teeth
        std::fill(p.who.begin()+173,p.who.begin()+long(I),0.f);  // everyone has the average teeth: random ones are gappy
        float slim = p.man ? any(1.2f,2.6f) : any(2.0f,3.1f);
        float jaw = p.man ? any(0.f,0.5f) : any(1.0f,1.9f);
        for (size_t i = 0; i < I; ++i) p.who[i] += slim*model.rest.slim[i]+jaw*model.rest.jaw[i];
        p.who.resize(I+size_t(model.expression));
        model.ease(p.who.data(),&p.who[I],any(0.0036f,0.0043f));
        float low[] = {0.20f,0.08f,0.0f,0.55f}, high[] = {0.60f,0.40f,0.26f,0.95f}, m = any(low[origin],high[origin]);
        Tint& t = p.tint;
        t = {};
        t.skin = {mix(0.60f,0.056f,std::pow(m,0.72f)),mix(0.375f,0.027f,std::pow(m,0.66f)),mix(0.285f,0.0165f,std::pow(m,0.60f))};
        t.blood = any(0.5f,1.f)*mix(1.f,0.35f,m);
        t.freckles = m < 0.25f && any(0,1) < 0.35f ? any(0.4f,1.f) : 0;
        V3 hairs[] = {{0.012f,0.009f,0.008f},{0.034f,0.019f,0.012f},{0.090f,0.050f,0.027f},{0.30f,0.19f,0.095f},{0.19f,0.062f,0.024f},{0.21f,0.205f,0.195f}};
        V3 eyes[] = {{0.028f,0.014f,0.008f},{0.055f,0.028f,0.012f},{0.070f,0.064f,0.030f},{0.066f,0.092f,0.112f},{0.090f,0.105f,0.108f}};
        float grey = any(0,1);
        int fair[] = {0,1,1,2,2,2,3,3,4};
        t.hair = pack(hairs[grey < 0.07f ? 5 : origin != 2 ? int(rng()%2) : fair[rng()%9]]);
        t.iris = pack(eyes[origin != 2 ? int(rng()%2) : int(rng()%5)]);
        t.stubble = p.man && any(0,1) < 0.6f ? any(0.5f,1.f) : 0;
        t.gloss = any(0.65f,1.05f)*mix(0.62f,1.f,std::min(1.f,t.skin.y*6));  // the same shine looks wet on dark skin
        t.seed = any(0,9);
        // One of hair.hpp's styles, or shaved
        int man[] = {0,0,1,1,1,2,3}, woman[] = {5,6,5,6,7,8,4}, tight[] = {2,3,2,3,4,9,9,4,3};
        int pick = m > 0.62f ? tight[p.man ? rng()%4 : 4+rng()%5] : p.man ? man[rng()%7] : woman[rng()%7];
        t.style = float(p.man && any(0,1) < 0.12f ? hair::Styles : only >= 0 ? only : pick);
        t.brows = p.man ? any(0.75f,1.f) : any(0.6f,0.9f);
        t.lashes = p.man ? any(0.35f,0.5f) : any(0.65f,0.9f);
        V3 cloth[] = {{0.58f,0.565f,0.54f},{0.30f,0.30f,0.305f},{0.035f,0.038f,0.045f},{0.055f,0.10f,0.17f},{0.36f,0.20f,0.16f},{0.13f,0.19f,0.15f},{0.42f,0.35f,0.26f},{0.20f,0.29f,0.38f},{0.50f,0.47f,0.42f},{0.11f,0.115f,0.12f},{0.24f,0.10f,0.09f},{0.30f,0.27f,0.36f},{0.45f,0.40f,0.22f},{0.62f,0.61f,0.60f}};
        V3 dye = cloth[rng()%14];  // worn and washed: less bright than new
        float dull = (dye.x+dye.y+dye.z)/3;
        t.shirt = pack((dye*0.55f+V3{dull,dull,dull}*0.45f)*0.62f);
        t.lit = 1;
        return p;
    }
};

static V3 at(const std::vector<float>& v, size_t i) { return simd_make_float3(v[i*3],v[i*3+1],v[i*3+2]); }

// Brows and lashes, rooted in the average face.
// share: of all of them, for people further away
static std::vector<Strand> grow(const gnm::Model& m, const gnm::Mesh& mesh, float share) {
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
        float mid = 0.3178f+0.0080f*std::sin(std::clamp(s,0.f,1.f)*2.25f)-0.0035f*s, half = mix(0.0044f,0.0016f,step(0.25f,1.f,s));
        return step(half*1.25f,half*0.35f,std::abs(r.y-mid))*step(-0.05f,0.18f,s);
    };
    float wide = 1/std::sqrt(share);
    scatter(int(6500*share),brow,[&](const uint32_t* c, float u, float v, V3 p) {
        float s = std::clamp((std::abs(p.x)-0.0125f)/0.044f,0.f,1.f), side = p.x > 0 ? 1 : -1;
        V3 lay = {side*mix(0.35f,1.f,step(0,0.3f,s)),mix(1.f,-0.25f,step(0,0.55f,s))+any(-0.25f,0.25f),0};
        plant(c[0],c[1],c[2],u,v,lay,any(0.0045f,0.0090f)*mix(1.f,0.75f,s),8.0e-5f*wide,0.13f,2);
    });
    // Lashes grow from the front edge of the lids, in small bunches, and curl up
    std::map<uint32_t,uint32_t> where;
    for (uint32_t v = 0; v < mesh.keep.size(); ++v) where[mesh.keep[v]] = v;
    for (int eye = 0; eye < 2; ++eye) {
        V3 o = at(m.joints,size_t(2+eye));
        float side = eye == 0 ? 1 : -1;
        auto& rim = m.rim[eye];
        for (size_t k = 0; k < rim.size(); ++k) {
            auto &from = rim[k], &to = rim[(k+1)%rim.size()];
            if (!where.count(from.point) || !where.count(to.point)) continue;
            uint32_t a = where[from.point], b = where[to.point], c = a;
            bool upper = from.upper && to.upper;
            V3 mid = (P(a)+P(b))/2, want = mid+V3{0,upper ? 0.014f : -0.012f,0};
            float near = 9, outer = side*(mid.x-o.x)/0.0125f;  // -1 by the nose, 1 towards the temple
            if (outer < -0.72f || simd_length(P(a)-P(b)) > 0.006f) continue;
            for (uint32_t v = 0; v < mesh.keep.size(); ++v) if (int(m.look[mesh.keep[v]].part) == gnm::Skin && P(v).z > 0.05f) {  // a steady point on the brow or cheek
                float r = simd_length(simd_make_float2(P(v).x-want.x,P(v).y-want.y));
                if (r < near) { near = r; c = v; }
            }
            int count = int(simd_length(P(b)-P(a))*(upper ? 5400 : 2300)*share*step(-0.8f,-0.2f,outer)+any(0,1));
            for (int i = 0; i < count && c != a; ++i) {
                float x = any(0,1);
                V3 q = P(a)*(1-x)+P(b)*x-o;
                float bunch = (std::floor(q.x/0.0013f)+0.5f)*0.0013f-q.x, fan = q.x/0.0125f;
                V3 lay = {fan*0.55f+bunch*170+any(-0.06f,0.06f),upper ? 0.10f+any(-0.05f,0.08f) : -0.42f+any(-0.1f,0.1f),1};
                plant(a,b,c,x,0,simd_normalize(lay),(upper ? 0.0078f : 0.0042f)*any(0.72f,1.08f)*(1+0.18f*outer),9.0e-5f*wide,upper ? 0.52f : -0.18f,1);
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
    id<MTLBuffer> keep, corners, first, list, nearFirst, near, whos[2], moods[2], bone[2], tint[2], start, p, n, lit, spare, strands, library, part[2], place, hung, glow, raw, wearing[2], order[2];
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
        size = {uint32_t(s.model.identity),uint32_t(s.model.expression),uint32_t(s.model.regions),uint32_t(v),uint32_t(people),0,dress,0,1,uint32_t(s.model.points)};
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
            whos[k] = s.buffer(c*(size.identity+size.expression)*4); moods[k] = s.buffer(c*size.expression*4);
            bone[k] = s.buffer(c*4*sizeof(Bone)); tint[k] = s.buffer(c*sizeof(Tint));
        }
        start = s.buffer(c*v*12); p = s.buffer(c*v*12); n = s.buffer(c*v*12);
        lit = s.buffer(c*v*16); spare = s.buffer(v*16); raw = s.buffer(v*16);
        if (few) thin(few);
        if (dress == 2 || few > 2000) {
            auto g = grow(s.model,mesh,dress == 2 ? 1 : 0.4f);
            size.strands = uint32_t(g.size());
            strands = s.buffer(g);
        }
        if (dress == 2) {
            std::vector<uint32_t> back(size_t(s.model.points));
            for (size_t i = 0; i < v; ++i) back[mesh.keep[i]] = uint32_t(i);
            place = s.buffer(back);
            size_t points = 1, pieces = 1;
            for (auto& g : s.grooms) { points = std::max(points,size_t(g.hairs)*g.each); pieces = std::max(pieces,g.middle.size()); }
            hung = [s.device newBufferWithLength:points*12 options:MTLResourceStorageModePrivate];
            glow = [s.device newBufferWithLength:points*8 options:MTLResourceStorageModePrivate];
            for (auto& o : order) o = s.buffer(pieces*4);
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

    // A few strands of every style, hung on this coarser head
    void thin(int hairs) {
        few = {uint32_t(hairs),hairs > 6000 ? 11u : hairs > 2000 ? 8u : hairs > 300 ? 6u : 4u,size.keep,hairs > 6000 ? 0.00062f : hairs > 2000 ? 0.0012f : hairs > 300 ? 0.0024f : 0.0058f};
        for (auto& w : wearing) w = s.buffer(size_t(count)*4);
        std::vector<uint32_t> ok;
        for (size_t i = 0; i < mesh.keep.size(); ++i) {
            V3 q = at(s.model.mean,mesh.keep[i]);
            if (int(s.model.look[mesh.keep[i]].part) == gnm::Skin && !(std::abs(q.x) > 0.070f && q.y > 0.225f && q.y < 0.335f && q.z < 0.045f)) ok.push_back(uint32_t(i));
        }
        std::sort(ok.begin(),ok.end(),[&](uint32_t a, uint32_t b) { return s.model.mean[size_t(mesh.keep[a])*3+1] < s.model.mean[size_t(mesh.keep[b])*3+1]; });
        for (auto& g : s.styles) {
            std::vector<hair::Point> h(g.hairs ? size_t(few.hairs*few.points) : 0);
            std::vector<size_t> seen;  // the crowd faces the camera: leave out hair on the back of the head
            for (size_t i = 0; i < size_t(g.hairs); ++i) if (at(s.model.mean,g.points[i*size_t(g.each)].at).z > -0.055f) seen.push_back(i);
            auto to = h.data();
            const auto& eyes = seen;
            const auto& can = ok;
            dispatch_apply(h.size(),DISPATCH_APPLY_AUTO,^(size_t i) {
                size_t k = eyes[i/few.points*eyes.size()/few.hairs]*size_t(g.each)+(i%few.points)*size_t(g.each-1)/(few.points-1);
                hair::Point& p = to[i] = g.points[k];
                V3 q = at(s.model.mean,p.at)+V3{float(p.x),float(p.y),float(p.z)}/16;
                float best = 1e9f;  // the nearest point, looking outwards from the same height
                auto high = [&](size_t j) { return s.model.mean[size_t(mesh.keep[can[j]])*3+1]; };
                auto look = [&](size_t j) { if (float d = simd_length_squared(at(s.model.mean,mesh.keep[can[j]])-q); d < best) { best = d; p.at = uint16_t(can[j]); } };
                size_t a = 0, b = can.size();
                while (a < b) { size_t m = (a+b)/2; if (high(m) < q.y) a = m+1; else b = m; }
                for (size_t j = a; j < can.size() && (high(j)-q.y)*(high(j)-q.y) < best; ++j) look(j);
                for (size_t j = a; j-- > 0 && (high(j)-q.y)*(high(j)-q.y) < best;) look(j);
                V3 o = (q-at(s.model.mean,mesh.keep[p.at]))*16;
                p.x = __fp16(o.x); p.y = __fp16(o.y); p.z = __fp16(o.z);
            });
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

    const Studio::Groom& groom(int i = 0) { return s.grooms[size_t(std::clamp(int(tints()[i].style),0,hair::Styles))]; }

    // Hair is see-through at its edges, so what is behind must be drawn first
    std::vector<uint32_t> bucket;
    std::vector<uint16_t> deep;
    size_t pieces = 0;  // in sight
    void sort(V3 eye) {
        auto& m = groom().middle;
        if (m.empty()) return;
        constexpr size_t N = 2048;
        constexpr float Buried = 5;  // under this many layers nobody sees it
        const Bone& b = static_cast<Bone*>(bone[now].contents)[1];
        auto V = [](F3 a) { return V3{a.x,a.y,a.z}; };
        simd_float3x3 r = simd_matrix(V(b.x),V(b.y),V(b.z));
        V3 from = simd_mul(simd_transpose(r),eye-V(tints()->place)-V(b.t)), mid = {0,0.27f,-0.02f}, d = simd_normalize(from-mid);
        deep.resize(m.size());
        bucket.assign(N+1,0);
        const uint8_t* under = groom().under.data();
        size_t a = d.x > 0 ? 0 : 1, b2 = d.y > 0 ? 2 : 3, c = d.z > 0 ? 4 : 5;
        V3 w = d*d;
        for (size_t i = 0; i < m.size(); ++i) {  // furthest from the eye first
            if (const uint8_t* u = under+i*6; w.x*u[a]+w.y*u[b2]+w.z*u[c] > 16*Buried) { deep[i] = uint16_t(N); continue; }
            float k = (simd_dot(m[i]-mid,d)+0.26f)*(float(N)/0.52f);
            ++bucket[size_t(deep[i] = uint16_t(std::clamp(k,0.f,float(N-1))))+1];
        }
        for (size_t i = 1; i <= N; ++i) bucket[i] += bucket[i-1];
        pieces = bucket[N];
        auto out = static_cast<uint32_t*>(order[now].contents);
        for (size_t i = 0; i < m.size(); ++i) if (deep[i] < N) out[bucket[deep[i]]++] = uint32_t(i);
    }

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
            id<MTLBuffer> b[] = {keep,s.mean,s.identity,whos[now],start,tint[now],s.expression,s.rows,s.roots,s.look};
            size_t skip[] = {0,0,0,(size.identity+size.expression)*4,size_t(size.keep)*12,sizeof(Tint),0,0,0,0};
            for (NSUInteger i = 0; i < 10; ++i) [e setBuffer:b[i] offset:skip[i]*size_t(from) atIndex:i+1];
            [e dispatchThreads:MTLSizeMake(size.keep,NSUInteger(to-from),1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        if (library) run(s.pose_crowd,{keep,start,library,part[now],s.weights,bone[now],p});
        else run(s.pose,{keep,start,s.expression,s.rows,moods[now],s.weights,bone[now],p});
        run(s.normals,{corners,first,list,p,n});
        if (NSUInteger k = hung ? NSUInteger(groom().hairs)*groom().each : 0) {
            [e setComputePipelineState:s.hang];
            id<MTLBuffer> b[] = {groom().points,p,s.weights,bone[now],hung,place,s.mean};
            for (NSUInteger i = 0; i < 7; ++i) [e setBuffer:b[i] offset:0 atIndex:i];
            F3 far = pack(sway*(groom().each > 18 ? 1.f : 0.12f));
            [e setBytes:&far length:sizeof far atIndex:7];
            [e setBytes:&groom().each length:4 atIndex:8];
            [e dispatchThreads:MTLSizeMake(k,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [e endEncoding];
    }

    void gild(id<MTLCommandBuffer> cmd, const Scene& scene) {  // light on the hair
        NSUInteger k = NSUInteger(groom().hairs)*groom().each;
        if (!k) return;
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:s.gild];
        [e setBuffer:hung offset:0 atIndex:0];
        [e setBuffer:groom().points offset:0 atIndex:1];
        [e setBytes:&scene length:sizeof scene atIndex:2];
        [e setBytes:tints() length:sizeof(Tint) atIndex:3];
        [e setBuffer:glow offset:0 atIndex:4];
        [e setBytes:&groom().each length:4 atIndex:5];
        [e dispatchThreads:MTLSizeMake(k,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e endEncoding];
    }

    // Light one person. Someone lit every frame keeps what earlier rays found, so a few new ones each time will do.
    void shine(id<MTLCommandBuffer> cmd, const Scene& scene, int i, bool again) {
        size.share = again ? 8 : library && !size.strands ? 4 : 1;  // the front rows get every ray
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
        [e setBuffer:groom(i).shade offset:0 atIndex:8];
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
            [e setBuffer:s.mean offset:0 atIndex:7];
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
        [e setFragmentTexture:s.marks atIndex:4];
        [e setVertexBuffer:s.flat offset:0 atIndex:9];
        [e setVertexBuffer:s.roots offset:0 atIndex:10];
        [e setVertexBuffer:bone[now] offset:0 atIndex:11];
        [e setVertexBytes:&s.model.joints[6] length:24 atIndex:12];  // the middle of each eye
        for (NSUInteger i = 0; i < 6; ++i) [e setVertexBuffer:b[i] offset:0 atIndex:i+2];
        [e setVertexBuffer:tint[now] offset:0 atIndex:8];
        [e setRenderPipelineState:size.strands ? s.skin : s.far];
        [e setDepthStencilState:s.write];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh.solid indexType:MTLIndexTypeUInt32 indexBuffer:corners indexBufferOffset:0 instanceCount:NSUInteger(show)];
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
                if (to > from && s.grooms[size_t(k)].hairs) {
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
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:8 instanceCount:size.strands*NSUInteger(show)];
            [e setVertexBuffer:keep offset:0 atIndex:5];
            [e setVertexBuffer:s.mean offset:0 atIndex:6];
        }
        [e setRenderPipelineState:s.cornea];
        [e setDepthStencilState:s.test];
        [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:mesh.corners.size()-mesh.solid indexType:MTLIndexTypeUInt32 indexBuffer:corners indexBufferOffset:mesh.solid*4 instanceCount:NSUInteger(show)];
        if (hung && groom().hairs) {  // last, over everything else
            auto& style = hair::styles[int(tints()->style)];
            struct { uint32_t points; float width, cover; } cut = {groom().each,style.width,1.5f};
            [e setRenderPipelineState:s.locks];
            [e setVertexBytes:&scene length:sizeof scene atIndex:0];
            [e setVertexBytes:tints() length:sizeof(Tint) atIndex:1];
            [e setVertexBuffer:hung offset:0 atIndex:2];
            [e setVertexBuffer:glow offset:0 atIndex:3];
            [e setVertexBytes:&cut length:sizeof cut atIndex:4];
            [e setVertexBuffer:order[now] offset:0 atIndex:5];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:(hair::Piece+1)*2 instanceCount:pieces];
        }
    }
};

static void paint(Studio& s, id<MTLCommandBuffer> __strong& cmd, id<MTLTexture> to, const Scene& view, const std::vector<Cast*>& casts, Photo* photo, float much) {
    s.resize(to.width,to.height);
    auto d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = s.color;
    d.colorAttachments[0].resolveTexture = s.image;
    d.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    d.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    d.depthAttachment.texture = s.depth;
    d.depthAttachment.clearDepth = 1;
    d.depthAttachment.loadAction = MTLLoadActionClear;
    d.depthAttachment.resolveTexture = s.away;
    d.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
    auto e = [cmd renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:s.back];
    [e setDepthStencilState:s.test];
    [e setFragmentBytes:&view length:sizeof view atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    for (Cast* c : casts) c->draw(e,view);
    [e endEncoding];
    d = [MTLRenderPassDescriptor renderPassDescriptor];
    bool again = photo && much > 0;
    d.colorAttachments[0].texture = again ? s.plain : to;
    d.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    d.colorAttachments[0].storeAction = MTLStoreActionStore;
    e = [cmd renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:s.finish];
    [e setFragmentTexture:s.image atIndex:0];
    [e setFragmentTexture:s.away atIndex:1];
    [e setFragmentBytes:&view length:sizeof view atIndex:0];
    [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e endEncoding];
    if (!again) return;
    auto at = photo->place(float(to.width),float(to.height),much);
    photo->look(cmd,s.plain,at);
    d.colorAttachments[0].texture = to;
    e = [cmd renderCommandEncoderWithDescriptor:d];
    [e setRenderPipelineState:s.retouch];
    [e setFragmentTexture:s.plain atIndex:0];
    [e setFragmentTexture:photo->change atIndex:1];
    [e setFragmentTexture:s.away atIndex:2];
    [e setFragmentBytes:&at length:sizeof at atIndex:0];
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
    for (int i = 0; i < n; ++i) std::memcpy(c.who()+i*(I+E),&x[size_t(i*I)],size_t(I)*4), std::memset(c.who()+i*(I+E)+I,0,size_t(E)*4);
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

// ---- your face ----

// The camera, and what it last saw. Pictures are read as they arrive and then dropped: nothing is saved or sent.
struct Mirror {
    face::Reader reader;
    explicit Mirror(Studio& s, const std::string& dir) : reader(s.model,s.people,s.moods,dir) {}

    std::mutex lock;             // guards what follows
    std::optional<face::Found> found;
    int pictures = 0, faces = 0;
    double ready = 0;            // how much of your relaxed face it knows, 0 to 1
    std::atomic<bool> restart = false;

    void see(CVPixelBufferRef b) {  // one picture, luma first; read as in a mirror
        if (restart.exchange(false)) {
            reader.again();
            std::lock_guard hold(lock);
            found.reset();
            ready = 0;
        }
        auto request = [VNDetectFaceLandmarksRequest new];
        request.constellation = VNRequestFaceLandmarksConstellation76Points;
        auto look = [[VNImageRequestHandler alloc] initWithCVPixelBuffer:b orientation:kCGImagePropertyOrientationUpMirrored options:@{}];
        [look performRequests:@[request] error:nil];
        VNFaceObservation* best = nil;  // the nearest face
        for (VNFaceObservation* f in request.results)
            if (f.landmarks.allPoints.pointCount == face::N && (!best || f.boundingBox.size.width > best.boundingBox.size.width)) best = f;
        std::optional<face::Found> now;
        if (best && best.landmarks.confidence > 0.3f) {
            double w = double(CVPixelBufferGetWidth(b)), h = double(CVPixelBufferGetHeight(b));
            const CGPoint* q = [best.landmarks.allPoints pointsInImageOfSize:CGSizeMake(w,h)];
            std::array<face::V2,face::N> x;
            for (size_t i = 0; i < x.size(); ++i) x[i] = {q[i].x-w/2,q[i].y-h/2};
            CVPixelBufferLockBaseAddress(b,kCVPixelBufferLock_ReadOnly);
            auto luma = static_cast<const uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(b,0));
            size_t row = CVPixelBufferGetBytesPerRowOfPlane(b,0);
            now = reader.read(x,0.85*std::max(w,h),[&](double u, double v) {
                return double(luma[size_t(std::clamp(h/2-v,0.0,h-1))*row+size_t(std::clamp(w/2-u,0.0,w-1))]);
            });
            CVPixelBufferUnlockBaseAddress(b,kCVPixelBufferLock_ReadOnly);
        }
        std::lock_guard hold(lock);
        ++pictures;
        ready = reader.ready();
        if (now) { found = std::move(now); ++faces; }
    }
};

@interface Camera : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property (nonatomic) Mirror* mirror;
- (NSString*)start;  // nil, or what went wrong
- (void)stop;
@end

@implementation Camera {
    AVCaptureSession* session;
    dispatch_queue_t queue;
}
- (NSString*)start {
    // The Mac's own camera first, then one plugged in; a phone only if there is nothing else.
    AVCaptureDevice* from = nil;
    for (AVCaptureDeviceType type in @[AVCaptureDeviceTypeBuiltInWideAngleCamera,AVCaptureDeviceTypeExternal])
        if (!from) from = [AVCaptureDeviceDiscoverySession discoverySessionWithDeviceTypes:@[type] mediaType:AVMediaTypeVideo position:AVCaptureDevicePositionUnspecified].devices.firstObject;
    if (!from) from = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo];
    if (!from) return @"No camera found.";
    auto in = [AVCaptureDeviceInput deviceInputWithDevice:from error:nil];
    auto out = [AVCaptureVideoDataOutput new];
    session = [AVCaptureSession new];
    if (!in || ![session canAddInput:in] || ![session canAddOutput:out]) return @"The camera is not available.";
    [session addInput:in];
    [session addOutput:out];
    if ([session canSetSessionPreset:AVCaptureSessionPreset1280x720]) session.sessionPreset = AVCaptureSessionPreset1280x720;
    out.videoSettings = @{(id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)};
    out.alwaysDiscardsLateVideoFrames = YES;
    if (!queue) queue = dispatch_queue_create("camera",dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INTERACTIVE,0));
    [out setSampleBufferDelegate:self queue:queue];
    auto s = session;
    dispatch_async(queue,^{ [s startRunning]; });
    return nil;
}
- (void)stop {  // and the light next to the camera goes out
    auto s = session;
    session = nil;
    if (s) dispatch_async(queue,^{ [s stopRunning]; });
}
- (void)captureOutput:(AVCaptureOutput*)o didOutputSampleBuffer:(CMSampleBufferRef)b fromConnection:(AVCaptureConnection*)c {
    (void)o; (void)c;
    @autoreleasepool { if (CVPixelBufferRef p = CMSampleBufferGetImageBuffer(b)) _mirror->see(p); }
}
@end

// ---- the crowd ----

// Muscles pull gently, then fast, then settle: an exact critically damped spring, steady at any frame rate
static void settle(float& x, float& v, float to, float quick, float dt) {
    float d = x-to, e = std::exp(-quick*dt), k = (v+quick*d)*dt;
    x = to+(d+k)*e;
    v = (v-quick*k)*e;
}
struct Mood { uint32_t which; float much = 0, going = 0, eyes = 0, eyesGoing = 0; };  // the eyes join in a moment after the mouth

struct Someone {
    Person is, next;
    float change = 1;            // from `is` to `next`, 0 to 1
    V3 home, place;
    float out = 0, lit = 0;      // out: 0 at home, 1 on stage
    std::vector<Mood> mood;      // expressions on this face now, fading in and out
    uint32_t feel = 0;           // the one it is moving to
    float much = 0.4f, calm = 0;  // how strongly, and until when
    float blink = 1, nextBlink = 0, quick, lid = 0;
    float yaw = 0, pitch = 0, eyeYaw = 0, eyePitch = 0;
    float wave = -1;             // when the wave going round reaches them
    float yawing = 0, pitching = 0, nextJump = 0;
    float care = 1, nextLook = 0;  // do they mind the cursor, or look around?
    V3 around = {0,0,1};
    simd_float2 jump = {0,0};
};

struct World {
    Studio& s;
    std::mt19937 rng;
    std::vector<Someone> all;
    static constexpr int Kinds = 6, Quiet = 12;     // of each of the 20 expressions; and smiles with closed lips, for everyday
    std::vector<std::vector<float>> moods;          // two each: around the eyes, and the rest; last, both eyes closed
    static constexpr int Groups = 4;
    std::unique_ptr<Cast> crowd[Groups], front[2];  // crowd: near rows, middle, far
    int first[Groups+1] = {};                       // who starts each group
    int group(int i) const { return i < first[1] ? 0 : i < first[2] ? 1 : i < first[3] ? 2 : 3; }
    int who[2] = {-1,-1}, chosen = -1, turn = 0, next = 0, frames = 0;
    float time = 0, spot = 0, idle = 0, still = 99;
    enum Wave { None, Smile, Change } wave = None;
    simd_float2 mouse = {0,0};   // -1 to 1, y up
    Scene view;
    V3 eye, to;
    float angle = 0;
    int pick = 5;                // the label the next smile uses
    const V3 stage = {0,0.12f,1.05f};
    static constexpr float Side = 0.40f;

    // Someone copying you
    struct Copy {
        bool on = false;
        float much = 0;               // 0 their own life, 1 yours
        float unseen = 99;            // seconds since your face was last read
        std::vector<float> mood, goal;  // without the lids, which move faster than the rest
        float shut[2] = {0,0}, toShut[2] = {0,0};
        V3 turn = {0,0,0}, toTurn = {0,0,0}, lean = {0,0,0}, toLean = {0,0,0};
        simd_float2 gaze = {0,0}, toGaze = {0,0};
    } copy;

    void follow(const face::Found& f) {  // a new picture of you
        auto& c = copy;
        c.goal = f.mood;
        // Lips that touch, touch. Lids close exactly as far as yours.
        auto shut = f.mood;
        s.model.seal(shut.data());
        float apart = step(0.0008f,0.0024f,float(f.gap));
        for (size_t k = 0; k < c.goal.size(); ++k) c.goal[k] = mix(shut[k],c.goal[k],apart);
        const char* side[] = {"right_eye_region","left_eye_region"};
        for (int e = 0; e < 2; ++e) {
            auto [first,count] = s.model.range[side[e]];
            const float* lid = &moods.back()[size_t(first)];
            float *m = &c.goal[size_t(first)], along = 0, all = 0;
            for (int k = 0; k < count; ++k) { along += m[k]*lid[k]; all += lid[k]*lid[k]; }
            for (int k = 0; k < count; ++k) m[k] -= lid[k]*along/all;
            c.toShut[e] = float(f.shut[e])*(f.shut[e] > 0 ? 1.10f : 0.5f);
        }
        c.toTurn = {float(f.turn.x),float(f.turn.y),float(f.turn.z)};
        c.toLean = simd_clamp(V3{float(f.lean.x),float(f.lean.y),float(f.lean.z)}*0.6f,V3{-0.09f,-0.05f,-0.12f},V3{0.09f,0.05f,0.10f});
        if (std::isfinite(f.gaze.x)) c.toGaze = {float(f.gaze.x),float(f.gaze.y)};
        if (c.mood.empty()) c.mood.assign(c.goal.size(),0.f);
        c.unseen = 0;
    }

    void ease(float dt) {  // still when you are still, quick when you are quick
        auto& c = copy;
        c.unseen += dt;
        c.much += std::clamp((c.on && c.unseen < 0.6f ? 1.f : 0.f)-c.much,-dt/0.5f,dt/0.35f);
        if (c.goal.empty()) return;
        auto rate = [&](float far, float calm, float brisk) { return 1-std::exp(-dt/mix(0.090f,0.022f,step(calm,brisk,far))); };
        for (auto& [name,part] : s.model.range) {
            auto [first,count] = part;
            float far = 0;
            for (int k = first; k < first+count; ++k) far += (c.goal[size_t(k)]-c.mood[size_t(k)])*(c.goal[size_t(k)]-c.mood[size_t(k)]);
            bool mouth = name == "lower_face_region";  // a still face reads as wandering 0.35 here, 0.2 around the eyes
            float q = rate(std::sqrt(far),mouth ? 0.35f : 0.2f,mouth ? 1.2f : 0.7f);
            for (int k = first; k < first+count; ++k) c.mood[size_t(k)] += (c.goal[size_t(k)]-c.mood[size_t(k)])*q;
        }
        for (int e = 0; e < 2; ++e) c.shut[e] += (c.toShut[e]-c.shut[e])*(1-std::exp(-dt/mix(0.080f,0.012f,step(0.05f,0.25f,std::abs(c.toShut[e]-c.shut[e])))));
        c.turn += (c.toTurn-c.turn)*rate(simd_length(c.toTurn-c.turn),0.01f,0.07f);
        c.lean += (c.toLean-c.lean)*rate(simd_length(c.toLean-c.lean),0.002f,0.02f);
        c.gaze += (c.toGaze-c.gaze)*rate(simd_length(c.toGaze-c.gaze),0.03f,0.12f);
    }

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
            if (label == 5) {  // a warm smile, lips together
                m = s.moods.sample(rng,{k%2 ? 5 : 10},0.25f);
                for (float& x : m) x *= 1.4f;
                s.model.seal(m.data());
                auto [tongue,count] = s.model.range["tongue"];
                std::fill_n(m.begin()+tongue,count,0.f);
            }
            if (label == 10) s.model.beam(m.data(),1);
            if (label == 5 || label == 10) s.model.squint(m.data(),0.0011f);  // smiles narrow the eyes
            for (int part = 1; part >= 0; --part) {
                moods.push_back(m);
                for (size_t n = 0; n < E; ++n) if (eyes[n] != part) moods.back()[n] = 0;
            }
        }
        for (int k = 0; k < Quiet; ++k) {
            auto m = s.moods.sample(rng,{k%3 ? 5 : 10},0.30f);
            for (float& x : m) x *= 1.15f;
            s.model.seal(m.data());
            s.model.squint(m.data(),0.0004f);
            s.model.beam(m.data(),any(0.15f,0.75f));  // at ease, not stern
            auto [tongue,count] = s.model.range["tongue"];
            std::fill_n(m.begin()+tongue,count,0.f);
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
            float z = -0.50f*float(row), width = (3.0f-z)*0.50f+0.25f;
            int n = int(2*width/0.46f);
            for (int i = 0; i < n && int(all.size()) < people; ++i) {
                Someone p;
                p.is = p.next = s.meet(rng);
                p.home = p.place = V3{(float(i-n/2)+(row%2 ? 0.5f : 0.f)+(row%4 > 1 ? 0.2f : 0.f))*0.46f+any(-0.03f,0.03f),0.135f*float(row)+any(-0.045f,0.045f),z+any(-0.05f,0.05f)};
                p.nextBlink = any(0.3f,5);
                p.quick = any(2.5f,6);
                relax(p);
                all.push_back(std::move(p));
            }
        }
        constexpr int ends[] = {15,46,260,1<<30}, hairs[] = {9600,3600,900,120};
        constexpr size_t faces[] = {14000,12000,3400,1200};
        for (int k = 0; k < Groups; ++k) {
            first[k+1] = std::min(people,ends[k]);
            crowd[k] = std::make_unique<Cast>(s,s.model.coarse(faces[k]),std::max(1,first[k+1]-first[k]),1,hairs[k]);
        }
        s.styles = {};
        for (auto& c : crowd) c->learn(moods);
        for (auto& f : front) f = std::make_unique<Cast>(s,s.model.full(),1,2);
        look(1);
    }

    uint32_t quiet() { return uint32_t(20*Kinds+int(rng()%Quiet)); }
    uint32_t kind(int label) { return uint32_t(label*Kinds+int(rng()%Kinds)); }

    void relax(Someone& p) {  // an ordinary face
        p.feel = quiet();
        p.much = any(0.f,1.f) < 0.2f ? any(0.25f,0.45f) : any(0.55f,1.f);
        p.calm = time+any(2,9);
    }

    void choose(int i) {
        chosen = i;
        if (i < 0) return;
        int f = who[0] == i ? 0 : who[1] == i ? 1 : who[0] < 0 ? 0 : who[1] < 0 ? 1 : all[size_t(who[0])].out < all[size_t(who[1])].out ? 0 : 1;
        who[f] = i;
        all[size_t(i)].feel = quiet();
        all[size_t(i)].much = any(0.75f,1.f);
        all[size_t(i)].calm = time+4;
    }

    void begin(Wave w) {
        wave = w;
        for (auto& p : all) p.wave = time+simd_length(p.place-V3{0,0,1})/7+any(0,0.15f);
    }

    void look(float dt) {  // move the camera
        // From a little to the side: nobody stands square to a portrait camera
        V3 e = {stage.x+1.62f*std::sin(Side),stage.y+0.300f,stage.z+1.62f*std::cos(Side)}, t = {0,stage.y+0.246f,stage.z+0.03f};
        float a = 0.292f, k = spot*spot*(3-2*spot);
        V3 wideEye = {0,0.70f,3.0f}, wideTo = {0,0.475f,-0.5f};
        eye = simd_mix(wideEye,e,V3{k,k,k});
        to = simd_mix(wideTo,t,V3{k,k,k});
        eye += V3{std::sin(time*0.23f)*0.03f,std::sin(time*0.31f)*0.015f,0}*(1-0.6f*k);
        angle = std::exp(mix(std::log(0.335f),std::log(a),k));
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
            if (spot > 0.6f && int(i) != chosen) continue;  // nobody else is in sight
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
        photographed += std::clamp((retouch ? 1.f : 0.f)-photographed,-dt/0.4f,dt/0.4f);
        look(dt);
        ease(dt);
        for (auto& c : crowd) c->now = 1-c->now;
        for (auto& f : front) f->now = 1-f->now;
        V3 aim = still > 2.5f ? eye : eye+ray(mouse,ratio)*(on ? 0.75f : 1.25f);
        size_t E = size_t(s.model.expression), I = size_t(s.model.identity), right = size_t(s.model.range["right_eye_region"].first);  // the left eye comes before it
        for (auto& w : changed) w[0] = 1<<30, w[1] = 0;
        for (size_t i = 0; i < all.size(); ++i) {
            Someone& p = all[i];
            if (p.wave >= 0 && time > p.wave) {
                p.wave = -1;
                if (wave == Smile) { p.feel = kind(pick); p.much = any(0.8f,1.1f); p.calm = time+any(2.5f,4); }
                if (wave == Change) { p.is = now(p); p.next = s.meet(rng); p.change = 0; }
            }
            if (time > p.calm) relax(p);
            float quick = p.wave == -1 && p.calm > time+2 ? 13.f : 7.5f, x = float(i);
            float much = p.much*(1+0.05f*std::sin(time*0.9f+x*2.1f)+0.035f*std::sin(time*2.3f+x*4.7f));  // no face holds perfectly still
            bool known = false;
            for (auto& m : p.mood) known |= m.which == p.feel;
            if (!known) {
                if (p.mood.size() == 4) p.mood.erase(std::min_element(p.mood.begin(),p.mood.end(),[](auto& a, auto& b) { return a.much < b.much; }));
                p.mood.push_back({p.feel});
            }
            for (auto& m : p.mood) {
                settle(m.much,m.going,m.which == p.feel ? much : 0,quick,dt);
                settle(m.eyes,m.eyesGoing,m.much,quick*1.15f,dt);
            }
            if (time > p.nextBlink) { p.blink = 0; p.nextBlink = time+(any(0,1) < 0.12f ? 0.45f : any(1.8f,6.5f)); }  // now and then two in a row
            p.blink = std::min(1.f,p.blink+dt/0.30f);  // lids drop quickly and lift slowly
            float lid = p.lid = step(0,0.24f,p.blink)*(1-step(0.36f,1,p.blink));
            // step out to the stage and back, over the heads of the others
            float goal = int(i) == chosen ? 1 : 0;
            p.out += std::clamp(goal-p.out,-dt/1.3f,dt/1.3f);
            float k = p.out*p.out*(3-2*p.out);
            p.place = simd_mix(p.home,stage,V3{k,k,k})+V3{0,0.38f*std::sin(k*float(M_PI))*std::min(1.f,-p.home.z*0.4f+0.3f),0};
            float far = std::exp(0.085f*std::min(0.f,p.place.z+0.5f)), want = std::max(k,far*(1-step(0.1f,0.9f,spot)));
            p.lit += (want-p.lit)*(1-std::exp(-dt*5));
            // turn towards the cursor: the eyes first, the head after them
            if (time > p.nextLook) {
                bool here = int(i) == chosen || any(0,1) < (still > 2.5f ? 0.40f : 0.80f);
                p.care = here ? 1 : 0;
                p.around = simd_normalize(V3{any(-0.75f,0.75f),any(-0.18f,0.12f),1});
                p.nextLook = time+any(1.5f,6.f);
                if (any(0,1) < 0.5f) p.nextBlink = std::min(p.nextBlink,time+0.05f);  // people blink as they look elsewhere
            }
            if (int(i) == chosen) p.care = 1;
            V3 d = simd_normalize(simd_mix(p.around,simd_normalize(aim-p.place-V3{0,0.30f,0.09f}),V3{p.care,p.care,p.care}));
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
            float meet = std::min(0.12f,0.031f/simd_length(aim-p.place-V3{0,0.30f,0.09f}))-0.068f;  // both eyes look at the same point, but a pupil sits about 4 degrees outside the line of sight: without that, people look cross-eyed
            V3 turns[] = {{p.pitch*0.20f+breath,p.yaw*0.25f,tilt*0.3f},{p.pitch*0.80f,p.yaw*0.75f,tilt},{p.eyePitch,p.eyeYaw-meet,0},{p.eyePitch,p.eyeYaw+meet,0}};
            auto own = [&](float k) { float x = float(i)*k+0.37f; return x-std::floor(x)-0.5f; };  // nobody holds their head quite straight
            V3 held = {0.10f*own(0.7549f),0.26f*own(0.5698f),0.17f*own(0.6180f)};
            turns[0] += held*0.3f;
            turns[1] += held*0.7f;
            float joy = 0;
            for (auto& m : p.mood) if (m.which/Kinds == 5 || m.which/Kinds == 10 || m.which >= 20*Kinds) joy += m.much*(m.which/Kinds == 10 ? 1 : 0.35f);
            joy = std::clamp(joy,0.f,1.f);
            V3 sway = {0.007f*std::sin(time*0.71f+x*1.3f)+0.004f*std::sin(time*1.67f+x*5.1f)-0.030f*joy,0.011f*std::sin(time*0.53f+x*2.9f)+0.006f*std::sin(time*1.19f+x*0.7f),0.05f*own(0.7321f)*joy};  // a neck balances, and a smile lifts the chin
            turns[1] += sway;
            held += sway;
            for (int k : {2,3}) turns[k] -= V3{held.x,held.y,0};  // but the eyes stay where they were
            float yours = int(i) == chosen ? copy.much*copy.much*(3-2*copy.much) : 0;
            V3 lean = {0,0,0};
            if (yours > 0) {
                V3 t = copy.turn+V3{0,Side*0.85f,0}, k = {yours,yours,yours}, g = {copy.gaze.y,copy.gaze.x+Side*0.15f,0};  // straight ahead for you is into the lens for them
                turns[0] = simd_mix(turns[0],t*0.25f+V3{breath,0,0},k);
                turns[1] = simd_mix(turns[1],t*0.75f,k);
                turns[2] = simd_mix(turns[2],g-V3{0,meet,0},k);
                turns[3] = simd_mix(turns[3],g+V3{0,meet,0},k);
                lean = copy.lean*yours;
            }
            float droop = lid+(1-lid)*std::clamp(p.eyePitch*0.9f,0.f,0.35f)*(1-yours);  // the lids go down with the eyes
            bool fresh = p.change < 1;
            if (fresh) { p.change = std::min(1.f,p.change+dt/0.9f); }
            Person me = fresh ? now(p) : p.next;
            me.tint.lit = p.lit;
            me.tint.place = pack(p.place);
            auto fill = [&](Cast& c, int slot) {
                std::copy_n(me.who.data(),I+E,c.who()+size_t(slot)*(I+E));
                Part parts[9] = {};
                int n = 0;
                for (auto& m : p.mood) { parts[n++] = {m.which*2,m.eyes*(1-droop)*0.45f}; parts[n++] = {m.which*2+1,m.much}; }
                parts[8] = {uint32_t(moods.size()-1),droop*1.12f};
                me.tint.smile = joy;
                if (c.library) std::copy_n(parts,9,static_cast<Part*>(c.part[c.now].contents)+slot*9);
                else {
                    float* m = c.mood()+size_t(slot)*E;
                    std::fill_n(m,E,0.f);
                    for (auto& q : parts) for (size_t k = 0; k < E; ++k) m[k] += q.much*moods[q.which][k];
                    float uneven = own(0.4142f);  // one corner of the mouth goes higher
                    auto& pull = moods[size_t(uneven > 0 ? 15 : 16)*Kinds*2+1];
                    for (size_t k = 0; k < E; ++k) m[k] += pull[k]*std::abs(uneven)*0.45f*joy;
                    if (yours > 0) for (size_t k = 0; k < E; ++k) m[k] = mix(m[k],copy.mood[k]+moods.back()[k]*copy.shut[k < right ? 1 : 0],yours);
                    if (yours > 0) {  // how much of a wide smile you are wearing
                        auto& wide = moods[size_t(10*Kinds*2+1)];
                        float a = 0, b = 1e-6f;
                        for (size_t k = 0; k < E; ++k) { a += m[k]*wide[k]; b += wide[k]*wide[k]; }
                        me.tint.smile = mix(joy,std::clamp(a/b,0.f,1.f),yours);
                    }
                }
                c.tints()[slot] = me.tint;
                c.stand(slot,me.who.data(),turns,lean);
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
    std::vector<int> late;  // in the crowd, whose light is due when they stop blinking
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

    std::unique_ptr<Photo> photo;  // makes whoever is up close look photographed
    bool retouch = true;           // P turns it off and on
    float photographed = 1;        // how much of it shows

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
        float near = spot*spot*(3-2*spot);
        view = scene(float(t.width),float(t.height),eye,to,angle,near,mix(simd_length(eye-V3{0,0.35f,-0.2f}),simd_length(eye-stage-V3{0.03f,0.30f,0.09f}),near));
        view.time = time;
        Scene plain = scene(float(t.width),float(t.height),eye,to,angle);  // the crowd keeps its own light
        // Up close, everyone else has faded into the wall
        for (int k = 0; k < Groups; ++k) {
            int i = first[k];
            while (i < first[k+1] && (spot < 0.92f || !frames)) ++i;
            crowd[k]->show = i-first[k];
        }
        for (int k = 0; k < Groups; ++k) crowd[k]->form(cmd,frames ? changed[k][0] : 0,frames ? changed[k][1] : crowd[k]->count);
        mark(cmd,0);
        for (int i = 0; i < std::min(lights,int(all.size())); ++i) {
            // An eye lit while shut would stay black until its next turn: whoever is blinking goes first once their eyes are open
            auto open = [&](int k) { return all[size_t(k)].lid < 0.1f; };
            int k = -1;
            auto wait = std::find_if(late.begin(),late.end(),open);
            if (wait != late.end()) { k = *wait; late.erase(wait); }
            else {
                k = next;
                next = (next+1)%int(all.size());
                if (!open(k)) {
                    if (std::find(late.begin(),late.end(),k) == late.end()) late.push_back(k);
                    continue;
                }
            }
            if (k-first[group(k)] < crowd[group(k)]->show) crowd[group(k)]->shine(cmd,plain,k-first[group(k)],false);
        }
        std::vector<Cast*> casts = {crowd[0].get(),crowd[1].get(),crowd[2].get()};
        for (int f = 0; f < 2; ++f) if (who[f] >= 0) {
            front[f]->form(cmd,0,1);
            front[f]->shine(cmd,view,0,lit[f] == who[f] && all[size_t(who[f])].out > 0.02f);
            front[f]->gild(cmd,view);
            front[f]->sort(eye);
            lit[f] = who[f];
            casts.push_back(front[f].get());
        }
        mark(cmd,1);
        paint(s,cmd,t,view,casts,photo.get(),photographed*step(0.80f,1,spot));
        ++frames;
        return cmd;
    }
};

// ---- the window ----

@interface Stage : MTKView <MTKViewDelegate>
@property (nonatomic) World* world;
@property (nonatomic) std::string face;  // where points.txt and eyes.npz are
@property (nonatomic) float limit;  // quit after this many seconds; 0 means never
- (void)prepare;
@end

@implementation Stage {
    dispatch_semaphore_t slots;
    CFTimeInterval last, began;
    std::atomic<double> gpu;
    int drawn, faces;
    NSTextField* hint;
    std::unique_ptr<Mirror> mirror;
    Camera* camera;
    double alone;  // since a face was last seen
}
- (void)prepare {
    self.delegate = self;
    self.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    self.preferredFramesPerSecond = 60;
    self.autoResizeDrawable = NO;
    slots = dispatch_semaphore_create(2);
    [self addTrackingArea:[[NSTrackingArea alloc] initWithRect:NSZeroRect options:NSTrackingMouseMoved|NSTrackingActiveInKeyWindow|NSTrackingInVisibleRect owner:self userInfo:nil]];
    hint = [NSTextField labelWithString:@"Click a face.   C: one copies you.   Space: everyone smiles.   R: everyone becomes someone else."];
    hint.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
    hint.textColor = [NSColor colorWithWhite:0.1 alpha:0.75];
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
- (void)say:(NSString*)what for:(double)seconds {  // 0: until something else is said
    if (![hint.stringValue isEqualToString:what]) hint.stringValue = what;
    [NSObject cancelPreviousPerformRequestsWithTarget:self selector:@selector(hush) object:nil];
    hint.animator.alphaValue = 1;
    if (seconds > 0) [self performSelector:@selector(hush) withObject:nil afterDelay:seconds];
}
- (void)hush { [NSAnimationContext runAnimationGroup:^(NSAnimationContext* c) { c.duration = 1; self->hint.animator.alphaValue = 0; }]; }
- (void)copyMe {  // the camera is on from here until C, Esc or a click ends it
    if (![NSBundle.mainBundle objectForInfoDictionaryKey:@"NSCameraUsageDescription"]) return [self say:@"To use the camera, start this with: make people" for:5];
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo completionHandler:^(BOOL yes) { dispatch_async(dispatch_get_main_queue(),^{
        if (!yes) return [self say:@"To allow the camera: System Settings, Privacy & Security, Camera." for:8];
        World& w = *self->_world;
        if (w.copy.on) return;
        if (!self->mirror) self->mirror = std::make_unique<Mirror>(w.s,self->_face);
        if (!self->camera) self->camera = [Camera new];
        self->camera.mirror = self->mirror.get();
        self->mirror->restart = true;
        if (NSString* wrong = [self->camera start]) return [self say:wrong for:5];
        if (w.chosen < 0) w.choose(std::min(3,int(w.all.size())-1));
        w.copy.on = true;
        self->alone = CACurrentMediaTime();
        [self say:@"Relax your face and look here." for:0];
    }); }];
}
- (void)stopCopying {
    if (!_world->copy.on) return;
    _world->copy.on = false;
    [camera stop];
    [self hush];
}
- (void)watch:(CFTimeInterval)now {  // take over what the camera last saw
    World& w = *_world;
    if (!w.copy.on) return;
    if (w.chosen < 0) return [self stopCopying];
    w.idle = 0;
    std::lock_guard hold(mirror->lock);
    if (mirror->restart) return;  // what it last saw is from before
    if (mirror->found && mirror->faces != faces) {
        bool first = w.copy.unseen > 0.6f;
        faces = mirror->faces;
        alone = now;
        w.follow(*mirror->found);
        if (first) [self say:@"C: stop.   N: start again from a relaxed face.   R: become someone else." for:5];
    } else if (mirror->ready > 0 && mirror->ready < 1) alone = now;
    else if (now-alone > 2.5) { alone = 1e18; [self say:@"I can't see your face." for:0]; }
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
    [self watch:now];
    w.update(dt,float(to.texture.width)/float(to.texture.height));
    auto start = [w.s.queue commandBuffer];
    auto cmd = w.draw(start,to.texture,w.frames ? 1 : int(w.all.size()));
    [cmd presentDrawable:to];
    dispatch_semaphore_t done = slots;
    auto spent = &gpu;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> c) { *spent = *spent+(c.GPUEndTime-start.GPUStartTime); dispatch_semaphore_signal(done); }];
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
    [self hush];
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
    else if (k == 'c') { if (w.copy.on) [self stopCopying]; else [self copyMe]; }
    else if (k == 'p' && w.photo) { w.retouch = !w.retouch; [self say:w.retouch ? @"Photo look on." : @"Photo look off." for:2]; }
    else if (k == 'n' && w.copy.on) { mirror->restart = true; w.copy.unseen = 99; [self say:@"Relax your face and look here." for:0]; }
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
            Studio s(o["dir"],o["data"],o.count("check"));
            if (o.count("check")) { evaluate(s,o["check"],o["out"]); return 0; }
            World world(s,uint32_t(std::stoi(o["seed"])),std::clamp(std::stoi(o["people"]),1,2000));
            if (!o.count("plain")) world.photo = std::make_unique<Photo>(s.device,s.code,o["dir"]+"/photo/look.bin");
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
                window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameAqua];
                window.minSize = NSMakeSize(640,420);
                window.releasedWhenClosed = NO;
                auto view = [[Stage alloc] initWithFrame:frame device:s.device];
                view.world = &world;
                view.face = o["dir"]+"/face";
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
                    auto start = [s.queue commandBuffer];
                    auto cmd = world.draw(start,t,i ? (o.count("lights") ? std::stoi(o["lights"]) : 3) : int(world.all.size()));
                    [cmd commit];
                    auto t1 = CACurrentMediaTime();
                    [cmd waitUntilCompleted];
                    if (cmd.error) Studio::fail(cmd.error,"the GPU");
                    if (i > n/2) { gpu += cmd.GPUEndTime-(world.splitting ? cmd : start).GPUStartTime; cpu += t1-t0; }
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
