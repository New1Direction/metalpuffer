// Watch the walker learn. The trainer runs as its own process and refreshes one policy file. This window
// plays that file on the host solver, which steps bit for bit like the Metal one, in real time.
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#include <signal.h>
#include <sys/stat.h>
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "metal_runner.hpp"
#include "metalhuman.h"
#include "../../runtime/puffernet.h"

constexpr int Walkers = 5, Caps = X3_CAPS, Bones = X3_BODIES, Down = 65;  // 1.3 s on the ground, then a new attempt
constexpr double Tick = MH_DT*MH_SUB, Lane = 1.25, Stagger = 0.42, Goal = MH_TICKS*Tick;
constexpr int Wide = 1200, Tall = 750;
constexpr int Ink = 0xfff4ea, Quiet = 0xf3c9b4, Sea = 0x4ff0cf, Base = 0x3a0d07;

constexpr MTLPixelFormat Format = MTLPixelFormatBGRA8Unorm_sRGB;

struct Vec4 { float x,y,z,w; };
struct Scene {
    Vec4 eye, right, up, forward, sunRight, sunUp, center, look[Walkers], bound[Walkers];
    Vec4 a[Walkers*Caps], b[Walkers*Caps], bone[Walkers*Bones*3];
};
struct Policy {
    MPInferNet net = {};
    bool ok = false;
    explicit Policy(const std::string& file) {
        ok = mp_infer_load_mpw(file.c_str(),&net) && net.hdr.obs_dim == MH_OBS && net.hdr.action_branches == MH_ACT &&
             net.hdr.action_type == MP_INFER_ACT_CONTINUOUS_TANH;
    }
    ~Policy() { mp_infer_free(&net); }
};
struct Attempt { double start, up; bool fell; int lane; };
struct Pose { X3Vec p[Bones]; X3Rot rot[Bones]; };

struct Walker {
    MhState s = {};
    MPInferState memory = {};
    std::shared_ptr<Policy> policy;
    Pose last, now;
    float fallen = 0, goal = 0;
    double shift = 0;  // where this attempt's x = 0 is on the floor
    int down = 0, attempt = -1;
    double x() const { return shift+s.body.pos.x; }
};

struct Demo {
    X3Model m;
    Walker walkers[Walkers];
    std::vector<Attempt> attempts;
    std::shared_ptr<Policy> newest;
    std::string policyFile, logFile;
    timespec stamp = {};
    double clock = 0, camera = 0, speed = 0, elapsed = 0;
    long steps = 0;
    unsigned seed = 1;
    bool training = false, trained = false, failed = false;

    X3Vec rest[Bones];  // where each body sits when the figure stands straight, as in mannequin.bin

    Demo() {
        mh_model(m);
        X3State still = {};
        still.rot = x3identity();
        X3Motion k;
        x3forward(m,still,k);
        for (int i = 0; i < Bones; ++i) rest[i] = k.frame[i].p;
    }

    void pose(Walker& w) {
        X3Motion k;
        x3forward(m,w.s.body,k);
        w.last = w.now;
        for (int i = 0; i < Bones; ++i) { w.now.p[i] = k.frame[i].p; w.now.rot[i] = k.frame[i].rot; }
    }
    void begin(Walker& w) {
        w.s = {};
        pcg32_seed(&w.s.rng,seed,0x64656d6fULL);
        mh_reset(m,w.s,int(seed&1));
        ++seed;
        w.shift = camera;
        w.down = 0;
        if (w.policy) mp_infer_state_free(&w.memory);
        w.policy = newest;
        w.memory = {};
        if (w.policy && !mp_infer_state_init(&w.policy->net,&w.memory,seed)) w.policy = nullptr;
        w.attempt = int(attempts.size());
        attempts.push_back({clock,0,false,int(&w-walkers)});
        pose(w);
        w.last = w.now;
    }
    void beginAll() { for (auto& w : walkers) begin(w); }

    void step(Walker& w) {
        if (!w.down) {
            MhAction a = {};  // before the first policy arrives: no corrections, just the built-in stride
            if (w.policy) {
                MhObservation obs;
                MPInferOut out;
                mh_observe(m,w.s,obs);
                mp_infer_step(&w.policy->net,&w.memory,obs.o,0,1,&out);
                std::copy_n(out.actions_f32,MH_ACT,a.a);
            }
            mh_advance(m,w.s,a);
            auto& it = attempts[w.attempt];
            if (w.s.failure) { w.down = 1; it.fell = true; }
            else it.up += Tick;
        } else {
            // The attempt is over. Let the body go limp and drop.
            for (int i = 0; i < MH_SUB; ++i) {
                X3Drive drive = {};
                X3Report report;
                for (int j = 6; j < m.n; ++j) drive.torque[j] = x3motor(0,w.s.body.v[j],0,0,2.5f,25.f);
                if (w.s.failure == MH_INVALID || !x3step(m,w.s.body,drive,MH_DT,report)) break;
            }
            if (++w.down > Down) { begin(w); return; }
        }
        pose(w);
    }
    void refresh() {
        struct stat st;
        if (!stat(policyFile.c_str(),&st) && (st.st_mtimespec.tv_sec != stamp.tv_sec || st.st_mtimespec.tv_nsec != stamp.tv_nsec)) {
            stamp = st.st_mtimespec;
            auto p = std::make_shared<Policy>(policyFile);
            if (p->ok) newest = p;
        }
        if (FILE* f = logFile.empty() ? nullptr : std::fopen(logFile.c_str(),"r")) {
            char line[2048];
            while (std::fgets(line,sizeof(line),f))
                if (const char* at = std::strstr(line,"\"steps\":")) steps = std::max(steps,std::atol(at+8));
            std::fclose(f);
        }
    }
    void advance() {
        clock += Tick;
        double sum = 0;
        int n = 0;
        for (auto& w : walkers) {
            step(w);
            if (!w.down) { sum += w.x(); ++n; }
            const auto& it = attempts[w.attempt];
            w.fallen += ((w.down ? 1.f : 0.f)-w.fallen)*(w.down ? 0.10f : 0.25f);
            w.goal += ((!w.down && it.up >= Goal ? 1.f : 0.f)-w.goal)*0.08f;
        }
        // Follow whoever is on their feet.
        double want = n ? (sum/n-camera)*1.6 : 0;
        speed += (want-speed)*0.05;
        camera += speed*Tick;
    }
    int standing() const { return int(std::count_if(walkers,walkers+Walkers,[](auto& w) { return !w.down; })); }

    Scene scene(float mix, float aspect) const {
        Scene s = {};
        // The camera walks along and sways a little.
        float sway = float(std::sin(clock*0.21)), x = float(camera);
        X3Vec at = x3v(x+0.42f,1.75f,0.66f), eye = x3v(x+3.55f+0.45f*sway,-4.55f+0.20f*sway,1.32f);
        X3Vec f = x3norm(at-eye), r = x3norm(x3cross(f,x3unit(2))), u = x3cross(r,f);
        float half = 0.268f;
        auto vec = [](X3Vec v, float w) { return Vec4{v.x,v.y,v.z,w}; };
        s.eye = vec(eye,0);
        s.right = vec(r,half*aspect);
        s.up = vec(u,half);
        s.forward = vec(f,0);
        X3Vec sun = x3v(-0.4016f,-0.4417f,0.8023f), across = x3norm(x3cross(x3unit(2),sun));  // Sun in demo.metal
        s.sunRight = vec(across,4.2f);
        s.sunUp = vec(x3cross(sun,across),3.4f);
        s.center = vec(x3v(x,2.5f,0.6f),6.f);
        for (int i = 0; i < Walkers; ++i) {
            const auto& w = walkers[i];
            X3Vec move = x3v(float(w.shift+(i-2)*Stagger),float(i*Lane),0), low = x3v(1e6f,1e6f,1e6f), high = -low;
            X3Vec p[Bones];
            X3Rot rot[Bones];
            for (int j = 0; j < Bones; ++j) {
                auto between = [&](X3Vec a, X3Vec b) { return a+mix*(b-a); };
                p[j] = between(w.last.p[j],w.now.p[j])+move;
                rot[j].x = x3norm(between(w.last.rot[j].x,w.now.rot[j].x));
                rot[j].y = x3norm(between(w.last.rot[j].y,w.now.rot[j].y));
                rot[j].z = x3cross(rot[j].x,rot[j].y);
                X3Vec t = p[j]-x3mul(rot[j],rest[j]);
                for (int k = 0; k < 3; ++k) s.bone[(i*Bones+j)*3+k] = {rot[j].x[k],rot[j].y[k],rot[j].z[k],t[k]};
            }
            for (int j = 0; j < Caps; ++j) {
                const auto& c = m.cap[j];
                X3Vec o = p[c.body]+x3mul(rot[c.body],c.center), h = c.halfLength*x3mul(rot[c.body],c.axis), a = o-h, b = o+h;
                s.a[i*Caps+j] = vec(a,c.radius);
                s.b[i*Caps+j] = vec(b,0);
                for (X3Vec q : {a,b}) for (int k = 0; k < 3; ++k) {
                    low[k] = std::min(low[k],q[k]-c.radius);
                    high[k] = std::max(high[k],q[k]+c.radius);
                }
            }
            X3Vec c = 0.5f*(low+high), d = high-c;
            s.bound[i] = vec(c,std::sqrt(x3dot(d,d)));
            s.look[i] = {w.fallen,w.goal,high.z,0};
        }
        return s;
    }
};

// Where a point just above a walker is on screen, in points from the top left: over the head, or over a fallen body.
static NSPoint above(const Scene& s, int walker) {
    const Vec4 *a = &s.a[walker*Caps+2], *b = &s.b[walker*Caps+2];  // the head
    const Vec4 &c = s.bound[walker], &look = s.look[walker];
    float x = (a->x+b->x)/2, y = (a->y+b->y)/2;
    float v[3] = {x+look.x*(c.x-x)-s.eye.x,y+look.x*(c.y-y)-s.eye.y,look.z+0.16f-s.eye.z};
    auto along = [&](const Vec4& d) { return d.x*v[0]+d.y*v[1]+d.z*v[2]; };
    float z = along(s.forward);
    return NSMakePoint(Wide*(0.5+0.5*along(s.right)/(z*s.right.w)),Tall*(0.5-0.5*along(s.up)/(z*s.up.w)));
}

struct Painter {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLRenderPipelineState> back, body, shade;
    id<MTLDepthStencilState> always, nearest;
    id<MTLBuffer> mesh;
    id<MTLTexture> samples, depth, map;
    uint32_t points = 0, corners = 0;

    explicit Painter(const std::string& dir) {
        NSError* error = nil;
        NSString* code = [NSString stringWithContentsOfFile:@((dir+"demo.metal").c_str()) encoding:NSUTF8StringEncoding error:&error];
        auto lib = code ? [device newLibraryWithSource:code options:nil error:&error] : nil;
        auto build = [&](NSString* name, bool visible) -> id<MTLRenderPipelineState> {
            if (!lib) return nil;
            auto d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [lib newFunctionWithName:[name stringByAppendingString:@"_vertex"]];
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (visible) {
                d.fragmentFunction = [lib newFunctionWithName:[name stringByAppendingString:@"_fragment"]];
                d.colorAttachments[0].pixelFormat = Format;
                d.rasterSampleCount = 4;
            }
            return [device newRenderPipelineStateWithDescriptor:d error:&error];
        };
        back = build(@"back",true);
        body = build(@"body",true);
        shade = build(@"shade",false);
        if (!back || !body || !shade) {
            std::fprintf(stderr,"demo: %s\n",error.localizedDescription.UTF8String ?: "cannot build the shader");
            std::exit(2);
        }
        NSData* file = [NSData dataWithContentsOfFile:@((dir+"mannequin.bin").c_str())];
        if (file.length > 12 && !std::memcmp(file.bytes,"MHM1",4)) {
            std::memcpy(&points,(const char*)file.bytes+4,4);
            std::memcpy(&corners,(const char*)file.bytes+8,4);
        }
        if (!points || file.length != 12+size_t(points)*28+size_t(corners)*2) {
            std::fprintf(stderr,"demo: cannot read %smannequin.bin\n",dir.c_str());
            std::exit(2);
        }
        mesh = [device newBufferWithBytes:(const char*)file.bytes+12 length:file.length-12 options:MTLResourceStorageModeShared];
        auto d = [MTLDepthStencilDescriptor new];
        always = [device newDepthStencilStateWithDescriptor:d];
        d.depthCompareFunction = MTLCompareFunctionLess;
        d.depthWriteEnabled = YES;
        nearest = [device newDepthStencilStateWithDescriptor:d];
        auto t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:2048 height:1660 mipmapped:NO];
        t.usage = MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
        t.storageMode = MTLStorageModePrivate;
        map = [device newTextureWithDescriptor:t];
    }
    id<MTLCommandBuffer> draw(id<MTLTexture> target, const Scene& s) {
        if (samples.width != target.width || samples.height != target.height) {
            auto make = [&](MTLPixelFormat format) {
                auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:target.width height:target.height mipmapped:NO];
                d.textureType = MTLTextureType2DMultisample;
                d.sampleCount = 4;
                d.usage = MTLTextureUsageRenderTarget;
                d.storageMode = MTLStorageModeMemoryless;
                return [device newTextureWithDescriptor:d];
            };
            samples = make(Format);
            depth = make(MTLPixelFormatDepth32Float);
        }
        auto cmd = [queue commandBuffer];
        auto data = [device newBufferWithBytes:&s length:sizeof(s) options:MTLResourceStorageModeShared];
        auto figures = [&](id<MTLRenderCommandEncoder> enc, id<MTLRenderPipelineState> pipeline) {
            [enc setRenderPipelineState:pipeline];
            [enc setDepthStencilState:nearest];
            [enc setVertexBuffer:data offset:0 atIndex:0];
            [enc setVertexBuffer:mesh offset:0 atIndex:1];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:corners indexType:MTLIndexTypeUInt16 indexBuffer:mesh
                     indexBufferOffset:size_t(points)*28 instanceCount:Walkers];
            [enc endEncoding];
        };
        auto sun = [MTLRenderPassDescriptor renderPassDescriptor];
        sun.depthAttachment.texture = map;
        sun.depthAttachment.loadAction = MTLLoadActionClear;
        sun.depthAttachment.clearDepth = 1;
        sun.depthAttachment.storeAction = MTLStoreActionStore;
        figures([cmd renderCommandEncoderWithDescriptor:sun],shade);

        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = samples;
        pass.colorAttachments[0].resolveTexture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.storeAction = MTLStoreActionDontCare;
        auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
        [enc setFragmentBuffer:data offset:0 atIndex:0];
        [enc setFragmentTexture:map atIndex:0];
        [enc setDepthStencilState:always];
        [enc setRenderPipelineState:back];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        figures(enc,body);
        return cmd;
    }
};

static NSColor* color(int rgb, double alpha = 1) {
    return [NSColor colorWithSRGBRed:(rgb>>16)/255. green:((rgb>>8)&255)/255. blue:(rgb&255)/255. alpha:alpha];
}
static NSFont* face(double size, double weight, bool wide) {
    if (@available(macOS 13.0,*)) if (wide) return [NSFont systemFontOfSize:size weight:weight width:NSFontWidthExpanded];
    return [NSFont monospacedDigitSystemFontOfSize:size weight:weight];
}
static double text(NSString* value, double x, double y, double size, int rgb, double weight = NSFontWeightRegular, bool right = false, bool wide = false) {
    auto attrs = @{NSFontAttributeName:face(size,weight,wide),NSForegroundColorAttributeName:color(rgb)};
    double w = [value sizeWithAttributes:attrs].width;
    [value drawAtPoint:NSMakePoint(right ? x-w : x,y) withAttributes:attrs];
    return w;
}
static void bar(double x, double y, double w, double h, NSColor* paint) {
    [paint setFill];
    [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x,y,w,h) xRadius:w/2 yRadius:w/2] fill];
}
static NSString* tag(const Demo& d, const Walker& w) {
    double up = d.attempts[w.attempt].up;
    return up >= Goal ? @"20 s" : [NSString stringWithFormat:@"%.1f",up];
}

@interface MHPanel : NSView
@property (nonatomic,assign) Demo* demo;
@end
@implementation MHPanel
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    const Demo& d = *self.demo;
    const double left = 36, right = Wide-36, base = Tall-60, high = 66;
    [[[NSGradient alloc] initWithColorsAndLocations:color(Base,0),0.,color(Base,0.72),0.36,color(Base,0.96),1.,nil]
        drawInRect:NSMakeRect(0,base-high-90,Wide,Tall-base+high+90) angle:90];
    text(@"Learning to walk",left,28,34,Ink,NSFontWeightBold,false,true);
    text(d.failed ? @"Training stopped" : d.training ? @"Training on this Mac" : d.trained ? @"Trained on this Mac" : @"Trained policy",
         left+2,74,15,Quiet,NSFontWeightMedium);
    if (d.training || d.trained || d.failed)
        text([NSString stringWithFormat:@"%.0f s",d.elapsed],right,28,34,d.trained ? Sea : Ink,NSFontWeightBold,true,true);
    if (long minutes = long(double(d.steps)*Tick/60))
        text(minutes < 60 ? [NSString stringWithFormat:@"%ld min of practice",minutes] :
             [NSString stringWithFormat:@"%ld hour%s of practice",(minutes+30)/60,minutes < 90 ? "" : "s"],right,74,15,Quiet,NSFontWeightMedium,true);

    // Every attempt in this window, by when it began and how long it stayed up.
    double span = std::max(60.,d.clock+2), room = right-left-44;
    text(@"Seconds on their feet, one bar per attempt",left,base-high-26,13,Ink,NSFontWeightSemibold);
    [color(Ink,0.22) setFill];
    NSRectFill(NSMakeRect(left,base-high,room,1));
    NSRectFill(NSMakeRect(left,base,room,1));
    text(@"20 s",right,base-high-8,12,Quiet,NSFontWeightMedium,true);
    text(@"0",right,base-8,12,Quiet,NSFontWeightMedium,true);
    for (const auto& a : d.attempts) {
        double x = left+4+(room-34)*a.start/span+a.lane*5, h = std::max(3.,high*std::min(a.up,Goal)/Goal);
        bar(x,base-h,3.5,h,a.up >= Goal ? color(Sea) : color(Ink,a.fell ? 0.55 : 1));
    }
    text(@"The stepping rhythm is built in. Training teaches them not to fall.",left,Tall-38,12.5,Quiet);
    text(@"Space  Try again      Esc  Close",right,Tall-38,12.5,Quiet,NSFontWeightRegular,true);
}
@end

// The seconds above each walker's head.
struct Tags {
    CALayer* pill[Walkers];
    CATextLayer* value[Walkers];
    Tags() {
        for (int i = 0; i < Walkers; ++i) {
            pill[i] = [CALayer layer];
            pill[i].cornerRadius = 12;
            pill[i].zPosition = -i;  // the nearest walker in front
            pill[i].bounds = CGRectMake(0,0,50,24);
            value[i] = [CATextLayer layer];
            value[i].frame = CGRectMake(0,3.5,50,18);
            value[i].font = (__bridge CFTypeRef)[NSFont monospacedDigitSystemFontOfSize:14 weight:NSFontWeightSemibold];
            value[i].fontSize = 14;
            value[i].alignmentMode = kCAAlignmentCenter;
            [pill[i] addSublayer:value[i]];
        }
    }
    void attach(CALayer* root, double scale) {
        for (int i = 0; i < Walkers; ++i) { value[i].contentsScale = pill[i].contentsScale = scale; [root addSublayer:pill[i]]; }
    }
    // The layers' own y axis points up.
    void place(const Demo& d, const Scene& s) {
        [CATransaction begin];
        CATransaction.disableActions = YES;
        for (int i = 0; i < Walkers; ++i) {
            const auto& w = d.walkers[i];
            NSPoint at = above(s,i);
            bool goal = d.attempts[w.attempt].up >= Goal;
            NSString* now = tag(d,w);
            if (![now isEqual:value[i].string]) value[i].string = now;
            pill[i].position = CGPointMake(at.x,Tall-at.y);
            pill[i].opacity = 1-0.35f*w.fallen;
            pill[i].backgroundColor = (goal ? color(Sea) : color(Base,0.72)).CGColor;
            value[i].foregroundColor = color(goal ? Base : Ink).CGColor;
        }
        [CATransaction commit];
    }
};

// The same picture as a file, after simulating up to the given number of seconds.
static bool shot(Demo& demo, Painter& painter, const std::string& file, double seconds) {
    while (demo.clock < seconds) demo.advance();
    constexpr int k = 2;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:Format width:Wide*k height:Tall*k mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModeShared;
    auto target = [painter.device newTextureWithDescriptor:d];
    auto scene = demo.scene(1,float(Wide)/Tall);
    auto cmd = painter.draw(target,scene);
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    std::printf("drawn in %.2f ms of GPU time\n",(cmd.GPUEndTime-cmd.GPUStartTime)*1000);
    std::vector<uint8_t> px(size_t(Wide)*k*Tall*k*4);
    [target getBytes:px.data() bytesPerRow:Wide*k*4 fromRegion:MTLRegionMake2D(0,0,Wide*k,Tall*k) mipmapLevel:0];
    for (size_t i = 0; i < px.size(); i += 4) std::swap(px[i],px[i+2]);
    unsigned char* planes[] = {px.data()};
    auto stage = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:planes pixelsWide:Wide*k pixelsHigh:Tall*k bitsPerSample:8
        samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:Wide*k*4 bitsPerPixel:32];
    auto page = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nil pixelsWide:Wide*k pixelsHigh:Tall*k bitsPerSample:8
        samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:0 bitsPerPixel:0];
    page.size = NSMakeSize(Wide,Tall);
    auto context = [NSGraphicsContext graphicsContextWithBitmapImageRep:page];
    [NSGraphicsContext setCurrentContext:context];
    [stage drawInRect:NSMakeRect(0,0,Wide,Tall)];
    auto panel = [[MHPanel alloc] initWithFrame:NSMakeRect(0,0,Wide,Tall)];
    panel.demo = &demo;
    [panel displayRectIgnoringOpacity:panel.bounds inContext:context];
    [NSGraphicsContext setCurrentContext:context];
    CALayer* over = [CALayer layer];
    over.frame = NSMakeRect(0,0,Wide,Tall);
    Tags tags;
    tags.attach(over,k);
    tags.place(demo,scene);
    [over renderInContext:context.CGContext];
    return [[page representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:@(file.c_str()) atomically:YES];
}

@interface MHApp : NSObject <NSApplicationDelegate,NSWindowDelegate> {
@public
    Demo* demo;
    Painter* painter;
    NSTask* trainer;
    NSWindow* window;
    CAMetalLayer* layer;
    MHPanel* panel;
    std::unique_ptr<Tags> tags;
    dispatch_semaphore_t slots;
    double started, launched, before, owed, painted, looked, limit, worst;
    long frames, shown;
    id<MTLTexture> hidden;
    std::string picture;
    NSArray* signals;
}
@end
@implementation MHApp
- (void)applicationDidFinishLaunching:(NSNotification*)note {
    (void)note;
    NSRect all = NSMakeRect(0,0,Wide,Tall);
    window = [[NSWindow alloc] initWithContentRect:all
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable|NSWindowStyleMaskFullSizeContentView
        backing:NSBackingStoreBuffered defer:NO];
    window.releasedWhenClosed = NO;
    window.title = @"MetalHuman";
    window.titleVisibility = NSWindowTitleHidden;
    window.titlebarAppearsTransparent = YES;
    window.movableByWindowBackground = YES;
    window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    window.backgroundColor = color(Base);
    window.delegate = self;
    NSView* root = [[NSView alloc] initWithFrame:all];
    root.wantsLayer = YES;
    NSView* stage = [[NSView alloc] initWithFrame:all];
    layer = [CAMetalLayer layer];
    layer.device = painter->device;
    layer.pixelFormat = Format;
    double scale = std::min(1.5,double(window.backingScaleFactor));  // leaves the GPU to the trainer
    layer.contentsScale = scale;
    layer.drawableSize = CGSizeMake(Wide*scale,Tall*scale);
    stage.layer = layer;
    stage.wantsLayer = YES;
    panel = [[MHPanel alloc] initWithFrame:all];
    panel.demo = demo;
    [root addSubview:stage];
    [root addSubview:panel];
    NSView* labels = [[NSView alloc] initWithFrame:all];
    labels.wantsLayer = YES;
    tags = std::make_unique<Tags>();
    tags->attach(labels.layer,window.backingScaleFactor);
    [root addSubview:labels];
    window.contentView = root;
    [window center];
    if (limit > 0) [window orderFrontRegardless];  // a timed check leaves the keyboard alone
    else {
        [window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
    }
    [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^NSEvent*(NSEvent* e) {
        bool command = e.modifierFlags & NSEventModifierFlagCommand;
        NSString* key = e.charactersIgnoringModifiers.lowercaseString;
        if (e.keyCode == 53 || (command && ([key isEqual:@"q"] || [key isEqual:@"w"]))) { [self->window close]; return nil; }
        if (e.keyCode == 49) { if (!e.isARepeat) self->demo->beginAll(); return nil; }
        return e;
    }];
    // Control-C in the terminal closes the window too, so the trainer never outlives the demo.
    NSMutableArray* sources = [NSMutableArray new];
    for (int number : {SIGINT,SIGTERM,SIGHUP}) {
        signal(number,SIG_IGN);
        auto source = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL,number,0,dispatch_get_main_queue());
        dispatch_source_set_event_handler(source,^{ [self->window close]; });
        dispatch_resume(source);
        [sources addObject:source];
    }
    signals = sources;
    slots = dispatch_semaphore_create(2);
    before = launched = CACurrentMediaTime();
    NSTimer* timer = [NSTimer timerWithTimeInterval:1./60 target:self selector:@selector(frame) userInfo:nil repeats:YES];
    [NSRunLoop.mainRunLoop addTimer:timer forMode:NSRunLoopCommonModes];
}
- (void)frame {
    double now = CACurrentMediaTime(), gap = now-before;
    before = now;
    owed = std::min(owed+gap,0.25);
    if (now-looked > 0.2) {
        looked = now;
        demo->refresh();
        if (demo->training) {
            demo->elapsed = now-started;
            if (!trainer.running) {
                demo->training = false;
                demo->trained = trainer.terminationStatus == 0;
                demo->failed = !demo->trained;
            }
        }
        panel.needsDisplay = YES;
    }
    for (; owed >= Tick; owed -= Tick) demo->advance();
    if (limit > 0 && now-launched > limit) { [window close]; return; }
    if (dispatch_semaphore_wait(slots,DISPATCH_TIME_NOW)) return;  // the GPU is behind, skip this frame
    id<CAMetalDrawable> drawable = window.occlusionState & NSWindowOcclusionStateVisible ? [layer nextDrawable] : nil;
    auto slot = slots;
    if (!drawable && limit > 0 && !hidden) {  // a timed check costs the same GPU time when something covers the window
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:layer.pixelFormat width:size_t(layer.drawableSize.width)
                                                                   height:size_t(layer.drawableSize.height) mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        hidden = [painter->device newTextureWithDescriptor:d];
    }
    id<MTLTexture> target = drawable ? drawable.texture : hidden;
    if (!target) { dispatch_semaphore_signal(slot); return; }
    auto scene = demo->scene(float(owed/Tick),float(Wide)/Tall);
    tags->place(*demo,scene);
    auto cmd = painter->draw(target,scene);
    [cmd addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(slot); }];
    if (drawable) { [cmd presentDrawable:drawable]; ++shown; }
    [cmd commit];
    if (frames++) worst = std::max(worst,now-painted);
    painted = now;
}
- (void)windowWillClose:(NSNotification*)note {
    (void)note;
    [NSApp terminate:nil];
}
- (void)applicationWillTerminate:(NSNotification*)note {
    (void)note;
    if (trainer.running) [trainer terminate];
    if (limit <= 0) {
        if (demo->failed) std::exit(1);
        return;
    }
    if (!picture.empty() && !shot(*demo,*painter,picture,0)) std::fprintf(stderr,"demo: cannot write %s\n",picture.c_str());
    std::printf("%ld frames (%ld on screen) in %.1f s, longest gap %.0f ms, %zu attempts, trained %d in %.1f s\n",frames,shown,painted-launched,
                worst*1000,demo->attempts.size(),demo->trained,demo->elapsed);
    std::fflush(stdout);
    if (demo->failed) std::exit(1);
}
@end

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string dir = "examples/metalhuman/", picture;
        double seconds = 0;
        Demo demo;
        int i = 1;
        for (; i < argc && std::strcmp(argv[i],"--"); i += 2) {
            std::string k = argv[i];
            if (i+1 >= argc) k = "";
            if (k == "--policy") demo.policyFile = argv[i+1];
            else if (k == "--log") demo.logFile = argv[i+1];
            else if (k == "--seconds") seconds = std::atof(argv[i+1]);
            else if (k == "--shot") picture = argv[i+1];
            else {
                std::fprintf(stderr,"demo --policy FILE.mpw [--log FILE.jsonl] [--seconds N] [--shot FILE.png] [-- trainer command]\n");
                return 2;
            }
        }
        CFDictionaryRef screen = CGSessionCopyCurrentDictionary();
        if (!screen || getenv("SSH_CONNECTION")) {
            std::fprintf(stderr,"demo: needs this Mac's own screen. Train without a window: make -C examples/metalhuman train-metal\n");
            return 2;
        }
        CFRelease(screen);
        Painter painter(dir);
        NSTask* trainer = nil;
        if (i+1 < argc) {
            // Only this demo's own files, so an old policy is never shown as a new one.
            std::remove(demo.policyFile.c_str());
            std::remove(demo.logFile.c_str());
            trainer = [NSTask new];
            trainer.executableURL = [NSURL fileURLWithPath:@(argv[i+1])];
            NSMutableArray* args = [NSMutableArray new];
            for (int j = i+2; j < argc; ++j) [args addObject:@(argv[j])];
            trainer.arguments = args;
            trainer.standardOutput = NSFileHandle.fileHandleWithNullDevice;
            NSError* error = nil;
            if (![trainer launchAndReturnError:&error]) {
                std::fprintf(stderr,"demo: %s\n",error.localizedDescription.UTF8String);
                return 2;
            }
            demo.training = true;
        }
        double started = CACurrentMediaTime();
        demo.refresh();
        if (!trainer && !demo.newest) {
            std::fprintf(stderr,"demo: cannot load the policy '%s'\n",demo.policyFile.c_str());
            return 2;
        }
        demo.beginAll();
        if (!trainer && !picture.empty()) return shot(demo,painter,picture,seconds) ? 0 : 2;
        NSApplication* app = NSApplication.sharedApplication;
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        MHApp* ui = [MHApp new];
        ui->demo = &demo;
        ui->painter = &painter;
        ui->trainer = trainer;
        ui->limit = seconds;
        ui->picture = picture;
        ui->started = started;
        app.delegate = ui;
        [app run];
    }
}
