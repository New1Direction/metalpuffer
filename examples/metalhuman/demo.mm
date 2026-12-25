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

constexpr int Walkers = 5, Caps = X3_CAPS, Down = 65;  // 1.3 s on the ground, then a new attempt
constexpr double Tick = MH_DT*MH_SUB, Lane = 1.25, Stagger = 0.42, Goal = MH_TICKS*Tick;
constexpr int Wide = 1140, Tall = 736, Top = 60, Stage = 470;
constexpr int Ink = 0xf1f5f5, Quiet = 0xa6b4bc, Sea = 0x64e0be, Pink = 0xf5a28e, Blue = 0x8fb8fc;
constexpr int Base = 0x0a1016, Fill = 0x121c25, Border = 0x263540;

struct Vec4 { float x,y,z,w; };
struct Scene { Vec4 eye, right, up, forward, tint[Walkers], bound[Walkers], a[Walkers*Caps], b[Walkers*Caps]; };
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
struct Pose { X3Vec a[Caps], b[Caps]; };

struct Walker {
    MhState s = {};
    MPInferState memory = {};
    std::shared_ptr<Policy> policy;
    Pose last, now;
    float tint[3] = {0.80f,0.84f,0.85f};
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

    Demo() { mh_model(m); }

    void pose(Walker& w) {
        X3Motion k;
        x3forward(m,w.s.body,k);
        w.last = w.now;
        for (int i = 0; i < Caps; ++i) {
            const auto& c = m.cap[i];
            const auto& f = k.frame[c.body];
            X3Vec p = f.p+x3mul(f.rot,c.center), r = c.halfLength*x3mul(f.rot,c.axis);
            w.now.a[i] = p-r;
            w.now.b[i] = p+r;
        }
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
            const float goal[3][3] = {{0.80f,0.84f,0.85f},{0.88f,0.42f,0.33f},{0.25f,0.78f,0.62f}};
            const float* g = goal[w.down ? 1 : it.up >= Goal ? 2 : 0];
            for (int i = 0; i < 3; ++i) w.tint[i] += (g[i]-w.tint[i])*(w.down == 1 ? 1.f : 0.08f);
        }
        // Follow whoever is on their feet.
        double want = n ? (sum/n-camera)*1.6 : 0;
        speed += (want-speed)*0.05;
        camera += speed*Tick;
    }
    int standing() const { return int(std::count_if(walkers,walkers+Walkers,[](auto& w) { return !w.down; })); }

    Scene scene(float mix, float aspect) const {
        Scene s = {};
        X3Vec eye = x3v(float(camera)+2.5f,-4.6f,1.7f), at = x3v(float(camera)+0.3f,1.6f,0.66f);
        X3Vec f = x3norm(at-eye), r = x3norm(x3cross(f,x3unit(2))), u = x3cross(r,f);
        float half = 0.275f;
        s.eye = {eye.x,eye.y,eye.z,0};
        s.right = {r.x,r.y,r.z,half*aspect};
        s.up = {u.x,u.y,u.z,half};
        s.forward = {f.x,f.y,f.z,0};
        for (int i = 0; i < Walkers; ++i) {
            const auto& w = walkers[i];
            X3Vec move = x3v(float(w.shift+(i-2)*Stagger),float(i*Lane),0), low = x3v(1e6f,1e6f,1e6f), high = -low;
            for (int j = 0; j < Caps; ++j) {
                X3Vec a = w.last.a[j]+mix*(w.now.a[j]-w.last.a[j])+move, b = w.last.b[j]+mix*(w.now.b[j]-w.last.b[j])+move;
                float radius = m.cap[j].radius;
                s.a[i*Caps+j] = {a.x,a.y,a.z,radius};
                s.b[i*Caps+j] = {b.x,b.y,b.z,0};
                for (X3Vec p : {a,b}) for (int k = 0; k < 3; ++k) {
                    low[k] = std::min(low[k],p[k]-radius);
                    high[k] = std::max(high[k],p[k]+radius);
                }
            }
            X3Vec c = 0.5f*(low+high), d = high-c;
            s.bound[i] = {c.x,c.y,c.z,std::sqrt(x3dot(d,d))};
            s.tint[i] = {w.tint[0],w.tint[1],w.tint[2],0};
        }
        return s;
    }
};

struct Painter {
    static constexpr int Around = 20, Rings = 17, Indices = (Rings-1)*Around*6;  // as in demo.metal
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLRenderPipelineState> back, shadow, body;
    id<MTLDepthStencilState> always, nearest;
    id<MTLBuffer> index;
    id<MTLTexture> samples, depth;

    explicit Painter(const char* source) {
        NSError* error = nil;
        NSString* code = [NSString stringWithContentsOfFile:@(source) encoding:NSUTF8StringEncoding error:&error];
        auto lib = code ? [device newLibraryWithSource:code options:nil error:&error] : nil;
        auto build = [&](NSString* name) -> id<MTLRenderPipelineState> {
            if (!lib) return nil;
            auto d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = [lib newFunctionWithName:[name stringByAppendingString:@"_vertex"]];
            d.fragmentFunction = [lib newFunctionWithName:[name stringByAppendingString:@"_fragment"]];
            d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            d.rasterSampleCount = 4;
            return [device newRenderPipelineStateWithDescriptor:d error:&error];
        };
        back = build(@"back");
        shadow = build(@"shadow");
        body = build(@"body");
        if (!back || !shadow || !body) {
            std::fprintf(stderr,"demo: %s\n",error.localizedDescription.UTF8String ?: "cannot build the shader");
            std::exit(2);
        }
        auto d = [MTLDepthStencilDescriptor new];
        always = [device newDepthStencilStateWithDescriptor:d];
        d.depthCompareFunction = MTLCompareFunctionLess;
        d.depthWriteEnabled = YES;
        nearest = [device newDepthStencilStateWithDescriptor:d];
        std::vector<uint16_t> at;
        for (int r = 0; r+1 < Rings; ++r) for (int k = 0; k < Around; ++k) {
            int n = (k+1)%Around, a = r*Around+k, b = r*Around+n, c = a+Around, e = b+Around;
            for (int v : {a,b,c,b,e,c}) at.push_back(uint16_t(v));
        }
        index = [device newBufferWithBytes:at.data() length:at.size()*2 options:MTLResourceStorageModeShared];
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
            samples = make(MTLPixelFormatBGRA8Unorm);
            depth = make(MTLPixelFormatDepth32Float);
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = samples;
        pass.colorAttachments[0].resolveTexture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.storeAction = MTLStoreActionDontCare;
        auto cmd = [queue commandBuffer];
        auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
        auto data = [device newBufferWithBytes:&s length:sizeof(s) options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:data offset:0 atIndex:0];
        [enc setFragmentBuffer:data offset:0 atIndex:0];
        [enc setDepthStencilState:always];
        [enc setRenderPipelineState:back];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        for (auto pipeline : {shadow,body}) {
            if (pipeline == body) [enc setDepthStencilState:nearest];
            [enc setRenderPipelineState:pipeline];
            [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:Indices indexType:MTLIndexTypeUInt16 indexBuffer:index
                     indexBufferOffset:0 instanceCount:Walkers*Caps];
        }
        [enc endEncoding];
        return cmd;
    }
};

static NSColor* color(int rgb, double alpha = 1) {
    return [NSColor colorWithSRGBRed:(rgb>>16)/255. green:((rgb>>8)&255)/255. blue:(rgb&255)/255. alpha:alpha];
}
static void rect(double x, double y, double w, double h, int rgb, double r = 0) {
    [color(rgb) setFill];
    [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x,y,w,h) xRadius:r yRadius:r] fill];
}
static void dot(double x, double y, double d, int rgb, double alpha = 1) {
    [color(rgb,alpha) setFill];
    [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(x-d/2,y-d/2,d,d)] fill];
}
static void text(NSString* value, double x, double y, double size, int rgb, double weight = NSFontWeightRegular,
                 bool mono = false, bool right = false) {
    NSFont* font = mono ? [NSFont monospacedSystemFontOfSize:size weight:weight] : [NSFont systemFontOfSize:size weight:weight];
    auto attrs = @{NSFontAttributeName:font,NSForegroundColorAttributeName:color(rgb)};
    if (right) x -= [value sizeWithAttributes:attrs].width;
    [value drawAtPoint:NSMakePoint(x,y) withAttributes:attrs];
}

@interface MHPanel : NSView
@property (nonatomic,assign) Demo* demo;
@end
@implementation MHPanel
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirty {
    (void)dirty;
    const Demo& d = *self.demo;
    rect(0,0,Wide,Top,Base);
    rect(0,Top+Stage,Wide,Tall-Top-Stage,Base);
    text(@"MetalPuffer",26,18,22,Ink,NSFontWeightBold);
    text(@"MetalHuman   /   learning to walk",175,25,14,Quiet);
    NSString* state = d.failed ? @"TRAINING STOPPED" : d.training ? [NSString stringWithFormat:@"TRAINING  %2.0f s",d.elapsed] :
                      d.trained ? [NSString stringWithFormat:@"TRAINED IN %.0f s",d.elapsed] : @"TRAINED POLICY";
    int tone = d.failed ? Pink : d.training ? Sea : Blue;
    text(state,Wide-26,24,13,tone,NSFontWeightSemibold,true,true);
    rect(26,Top-3,Wide-52,3,tone);

    // Every attempt in this window, by when it began and how long it stayed up.
    const double left = 26, top = Top+Stage+14, high = 150, wide = 700, x0 = left+54, x1 = left+wide-22, y0 = top+118, y1 = top+44;
    rect(left,top,wide,high,Fill,10);
    text(@"Seconds on their feet, one dot per attempt",left+16,top+12,13,Ink,NSFontWeightSemibold);
    double span = std::max(60.,d.clock+2);
    for (int s = 0; s <= 20; s += 10) {
        double y = y0+(y1-y0)*s/20;
        rect(x0,y,x1-x0,1,Border);
        text([NSString stringWithFormat:@"%d",s],x0-10,y-8,11,Quiet,NSFontWeightRegular,true,true);
    }
    int every = span > 400 ? 120 : span > 150 ? 60 : 20;
    for (int s = 0; s <= span; s += every)
        text([NSString stringWithFormat:@"%d s",s],x0+(x1-x0)*s/span+(s ? 9 : 0),y0+8,11,Quiet,NSFontWeightRegular,true,s > 0);
    for (const auto& a : d.attempts) {
        double x = x0+12+(x1-x0-24)*a.start/span+(a.lane-2)*4, y = y0+(y1-y0)*std::min(a.up,Goal)/Goal;
        dot(x,y,7,a.up >= Goal ? Sea : a.fell ? Pink : Ink,a.fell && a.up < Goal ? 0.75 : 1);
    }

    double px = left+wide+16, pw = Wide-26-px;
    rect(px,top,pw,high,Fill,10);
    int full = int(std::count_if(d.attempts.begin(),d.attempts.end(),[](auto& a) { return a.up >= Goal; }));
    double best = 0;
    for (const auto& a : d.attempts) best = std::max(best,a.up);
    long minutes = long(double(d.steps)*Tick/60);
    NSString* practice = d.steps ? [NSString stringWithFormat:@"%ld h %02ld min",minutes/60,minutes%60] : @"–";
    NSString* longest = best >= Goal ? @"20 s, the goal" : [NSString stringWithFormat:@"%.1f s",best];
    struct { NSString* label; NSString* value; int tone; } rows[] = {
        {@"On their feet now",[NSString stringWithFormat:@"%d of %d",d.standing(),Walkers],Ink},
        {@"Longest attempt",longest,best >= Goal ? Sea : Ink},
        {@"Attempts that lasted 20 s",[NSString stringWithFormat:@"%d",full],full ? Sea : Ink},
        {@"Simulated practice",practice,Ink}};
    for (int i = 0; i < 4; ++i) {
        text(rows[i].label,px+16,top+16+32*i,13,Quiet);
        text(rows[i].value,px+pw-16,top+15+32*i,14,rows[i].tone,NSFontWeightSemibold,true,true);
    }
    text(@"The stepping rhythm is built in. Training learns how not to fall. Each new attempt uses the newest policy.",
         26,Tall-30,12,Quiet);
    text(@"Space  New attempts     Esc  Close",Wide-26,Tall-30,12,Quiet,NSFontWeightRegular,false,true);
}
@end

// The same picture as a file, after simulating up to the given number of seconds.
static bool shot(Demo& demo, Painter& painter, const std::string& file, double seconds) {
    while (demo.clock < seconds) demo.advance();
    constexpr int k = 2;
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:Wide*k height:Stage*k mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModeShared;
    auto target = [painter.device newTextureWithDescriptor:d];
    auto cmd = painter.draw(target,demo.scene(1,float(Wide)/Stage));
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) return false;
    std::printf("drawn in %.2f ms of GPU time\n",(cmd.GPUEndTime-cmd.GPUStartTime)*1000);
    std::vector<uint8_t> px(size_t(Wide)*k*Stage*k*4);
    [target getBytes:px.data() bytesPerRow:Wide*k*4 fromRegion:MTLRegionMake2D(0,0,Wide*k,Stage*k) mipmapLevel:0];
    for (size_t i = 0; i < px.size(); i += 4) std::swap(px[i],px[i+2]);
    unsigned char* planes[] = {px.data()};
    auto stage = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:planes pixelsWide:Wide*k pixelsHigh:Stage*k bitsPerSample:8
        samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:Wide*k*4 bitsPerPixel:32];
    auto page = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nil pixelsWide:Wide*k pixelsHigh:Tall*k bitsPerSample:8
        samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:0 bitsPerPixel:0];
    page.size = NSMakeSize(Wide,Tall);
    auto context = [NSGraphicsContext graphicsContextWithBitmapImageRep:page];
    [NSGraphicsContext setCurrentContext:context];
    [stage drawInRect:NSMakeRect(0,Tall-Top-Stage,Wide,Stage)];
    auto panel = [[MHPanel alloc] initWithFrame:NSMakeRect(0,0,Wide,Tall)];
    panel.demo = &demo;
    [panel displayRectIgnoringOpacity:panel.bounds inContext:context];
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
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    window.releasedWhenClosed = NO;
    window.title = @"MetalHuman";
    window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    window.backgroundColor = color(Base);
    window.delegate = self;
    NSView* root = [[NSView alloc] initWithFrame:all];
    root.wantsLayer = YES;
    NSView* stage = [[NSView alloc] initWithFrame:NSMakeRect(0,Tall-Top-Stage,Wide,Stage)];
    layer = [CAMetalLayer layer];
    layer.device = painter->device;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    double scale = std::min(1.5,double(window.backingScaleFactor));  // leaves the GPU to the trainer
    layer.contentsScale = scale;
    layer.drawableSize = CGSizeMake(Wide*scale,Stage*scale);
    stage.layer = layer;
    stage.wantsLayer = YES;
    panel = [[MHPanel alloc] initWithFrame:all];
    panel.demo = demo;
    [root addSubview:stage];
    [root addSubview:panel];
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
    auto cmd = painter->draw(target,demo->scene(float(owed/Tick),float(Wide)/Stage));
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
        Painter painter((dir+"demo.metal").c_str());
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
