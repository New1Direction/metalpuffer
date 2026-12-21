#import <Cocoa/Cocoa.h>
#include "display.hpp"

namespace learners { struct Panel; }

@interface MPPopulationView : NSView
@property (nonatomic,assign) learners::Panel* panel;
@end

namespace learners {
namespace drawing {

constexpr int Width = 1140, Height = 736;
constexpr int Ink = 0xf1f5f5, Quiet = 0xa6b4bc;
constexpr int Sea = 0x64e0be, Pink = 0xf5a28e, Gold = 0xf6ce79, Blue = 0x8fb8fc;
constexpr int Base = 0x0a1016, PanelFill = 0x121c25, Border = 0x263540;
inline NSColor* color(int rgb, double opacity = 1) {
    return [NSColor colorWithSRGBRed:(rgb>>16)/255. green:((rgb>>8)&255)/255.
                                 blue:(rgb&255)/255. alpha:opacity];
}
inline void rect(double x,double y,double w,double h,int rgb,double r=0,double opacity=1) {
    [color(rgb,opacity) setFill];
    if (r) [[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(x,y,w,h) xRadius:r yRadius:r] fill];
    else NSRectFillUsingOperation(NSMakeRect(x,y,w,h),NSCompositingOperationSourceOver);
}
inline void line(double x,double y,double u,double v,int rgb,double width=1) {
    [color(rgb) setStroke];
    NSBezierPath* stroke = [NSBezierPath bezierPath];
    stroke.lineWidth = width;
    [stroke moveToPoint:NSMakePoint(x,y)];
    [stroke lineToPoint:NSMakePoint(u,v)];
    [stroke stroke];
}
inline void dot(double x,double y,double d,int rgb,double opacity=1) {
    [color(rgb,opacity) setFill];
    [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(x-d/2,y-d/2,d,d)] fill];
}
inline void text(NSString* value,double x,double y,double size=12,int rgb=Quiet,
                 double weight=NSFontWeightRegular,bool mono=false,bool right=false) {
    NSFont* font = mono ? [NSFont monospacedSystemFontOfSize:size weight:weight] :
                          [NSFont systemFontOfSize:size weight:weight];
    auto attrs = @{NSFontAttributeName:font,NSForegroundColorAttributeName:color(rgb)};
    if (right) x -= [value sizeWithAttributes:attrs].width;
    [value drawAtPoint:NSMakePoint(x,y) withAttributes:attrs];
}
inline NSString* fmt(NSString* format, ...) NS_FORMAT_FUNCTION(1,2);
inline NSString* fmt(NSString* format, ...) {
    va_list args;
    va_start(args,format);
    auto str = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    return str;
}

inline int hue(double success) {
    static constexpr int stops[] = {0x463144,0x784953,0xa76560,0xcf8c6e,0xe0bb83,
                                    0xc8cf9b,0x98d1a7,0x6fc5a1,0x39b899,0x26d4aa,0x70f1c6};
    return stops[std::clamp(int(std::round(success*10)),0,10)];
}

inline void world(mg::Spec game, const mg::World& g) {
    constexpr int palette[] = {0xf47878,0x52d69c,0x709bff,0xcb9dee,0xf8d465,0x8496a2};
    double step = std::min(530./game.w,218./game.h);
    double x0 = 839.-step*game.w/2, y0 = 272.-step*game.h/2;
    for (int y = 0; y < game.h; ++y) for (int x = 0; x < game.w; ++x) {
        int tile = g.cells[mg::idx(game,x,y)];
        int type = mg::kind(tile);
        int fg = palette[mg::color(tile)];
        double u = x0+x*step, v = y0+y*step;
        int bg = type == mg::Wall ? 0x455662 : type == mg::Lava ? 0xeb7242 :
                 type == mg::Goal ? 0x219e78 : 0x192b35;
        rect(u+.6,v+.6,step-1.2,step-1.2,bg,step*.09);
        if (type == mg::Goal) {
            dot(u+step*.5,v+step*.5,step*.47,Sea);
            dot(u+step*.5,v+step*.5,step*.24,bg);
        } else if (type == mg::Door) {
            int state = mg::state(tile);
            rect(u+.14*step,v+.09*step,.72*step,.82*step,fg,step*.05);
            if (state == mg::Open) rect(u+.25*step,v+.2*step,.62*step,.72*step,bg);
            else if (state == mg::Locked) {
                dot(u+.5*step,v+.4*step,step*.2,Base);
                rect(u+.45*step,v+.4*step,.1*step,.25*step,Base);
            } else dot(u+.68*step,v+.5*step,step*.15,Base);
        } else if (type == mg::Key) {
            dot(u+.42*step,v+.35*step,step*.4,fg);
            dot(u+.42*step,v+.35*step,step*.18,bg);
            rect(u+.36*step,v+.51*step,.12*step,.33*step,fg);
            rect(u+.4*step,v+.69*step,.26*step,.11*step,fg);
        } else if (type == mg::Ball) dot(u+.5*step,v+.5*step,step*.65,fg);
        else if (type == mg::Box) {
            rect(u+.15*step,v+.15*step,.70*step,.7*step,fg,step*.08);
            rect(u+.26*step,v+.26*step,.48*step,.48*step,bg,step*.04);
            rect(u+.17*step,v+.44*step,.66*step,.09*step,fg);
        }
    }
    double u = x0+(g.x+.5)*step, v = y0+(g.y+.5)*step;
    int dx = mg::dx(g.dir), dy = mg::dy(g.dir);
    NSBezierPath* arrow = [NSBezierPath bezierPath];
    [arrow moveToPoint:NSMakePoint(u+.46*step*dx,v+.46*step*dy)];
    for (double a : {-.32,.32})
        [arrow lineToPoint:NSMakePoint(u+step*(-.32*dx+a*dy),v+step*(-.32*dy-a*dx))];
    [arrow closePath];
    [color(Ink) setFill];
    [arrow fill];
    if (g.carried) dot(u,v,step*.27,palette[mg::color(g.carried)]);
}
} // namespace drawing

struct Reading {
    std::vector<double> reward, success;
    double avgReward = 0, avgSuccess = 0;
    int best = 0, worst = 0, progress = 0;
};

struct Tape {
    mg::World world;
    Stream stream;
    std::vector<uint8_t> actions;

    mg::World replay(const Config& c, int l, int ticks) const {
        auto w = world;
        uint episode = stream.episode;
        for (int i = 0; i < ticks; ++i) {
            mg::step(c.game(),w,actions[i]);
            if (w.term || w.trunc) mg::reset(c.game(),w,gameSeed(c.hyper[l].seed,0,++episode,false));
        }
        return w;
    }
};

struct Panel {
    const Config& c;
    NSWindow* window;
    MPPopulationView* view;
    std::vector<Tape> tapes;
    std::deque<Reading> history;
    Reading scores;
    int learner, cursor = 0, axis = 0, frames = 0, stride = 1;
    uint64_t checked = 0;
    double sps = 0, footprint = 0, rendering = 0, replayTime = 0;
    bool paused = false, playing = false, complete = false;
    bool evaluated = false, closed = false;
    std::vector<Tape> frozen;

    explicit Panel(const Config& config) : c(config), tapes(c.learners), learner(c.focus) {
        @autoreleasepool {
            [NSApplication sharedApplication];
            [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
            [NSApp finishLaunching];
            auto bounds = NSMakeRect(0,0,drawing::Width,drawing::Height);
            auto style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                         NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
            window = [[NSWindow alloc] initWithContentRect:bounds styleMask:style
                                                  backing:NSBackingStoreBuffered defer:NO];
            window.title = @"MetalPuffer    •    Independent PPO";
            window.releasedWhenClosed = NO;
            window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
            window.contentMinSize = NSMakeSize(drawing::Width*.65,drawing::Height*.65);
            window.contentAspectRatio = bounds.size;
            view = [[MPPopulationView alloc] initWithFrame:bounds];
            view.panel = this;
            window.contentView = view;
            [window makeFirstResponder:view];
            [window center];
            if (c.dashboard) [window orderFront:nil];
        }
    }

    ~Panel() {
        view.panel = nullptr;
        [window close];
    }

    const Tape& tape() const { return (paused ? frozen : tapes)[learner]; }
    int ticks() const { return int(tape().actions.size()); }
    int columns() const { return std::min(32,std::max(4,int(std::ceil(std::sqrt(2.*c.learners))))); }
    int pageSize() const { return columns()*16; }
    int first() const { return learner/pageSize()*pageSize(); }
    void select(int l) { learner = std::clamp(l,0,c.learners-1); }

    void pause(bool play) {
        if (!paused) frozen = tapes;
        paused = true;
        playing = play;
        replayTime = now();
    }

    void key(unsigned short code, NSString* characters) {
        if (history.empty()) return;
        if (code == 123) select(learner-1);
        if (code == 124) select(learner+1);
        if (code == 125) select(learner+columns());
        if (code == 126) select(learner-columns());
        if (code == 49) {
            pause(!playing);
            if (cursor >= ticks()) cursor = 0;
        }
        if (code == 53) [window close];
        if ([characters isEqualToString:@"l"]) { paused = playing = false; frozen.clear(); }
        if ([characters isEqualToString:@"h"]) axis = (axis+1)%5;
        if ([characters isEqualToString:@"b"]) select(scores.best);
        if ([characters isEqualToString:@"w"]) select(scores.worst);
        if ([characters isEqualToString:@","] || [characters isEqualToString:@"."]) {
            if (!paused) cursor = ticks();
            pause(false);
            cursor = std::clamp(cursor+([characters isEqualToString:@","] ? -1 : 1),0,ticks());
        }
        view.needsDisplay = YES;
    }

    void click(NSPoint point) {
        if (history.empty()) return;
        double x = point.x*drawing::Width/view.bounds.size.width;
        double y = point.y*drawing::Height/view.bounds.size.height;
        if (x >= 42 && x < 554 && y >= 168 && y < 424) {
            int ncol = columns();
            int rows = (std::min(c.learners,pageSize())+ncol-1)/ncol;
            int i = int((y-168)*rows/256.)*ncol+int((x-42)*ncol/512.);
            if (i+first() < c.learners) select(i+first());
        } else if (x >= 609 && x <= 1071 && y > 393 && y < 423) {
            pause(false);
            cursor = std::round((x-609)/462.*ticks());
        } else if (x > 795 && y > 482 && y < 695) axis = (axis+1)%5;
        view.needsDisplay = YES;
    }

    void events() {
        if (closed || !c.dashboard) return;
        while (auto event = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:NSDate.distantPast
                                               inMode:NSDefaultRunLoopMode dequeue:YES])
            [NSApp sendEvent:event];
        if (!window.visible && !window.miniaturized) closed = true;
    }

    void redraw(bool force = false) {
        if (closed || (!c.dashboard && !force)) return;
        events();
        if (playing && now()-replayTime >= .06) {
            replayTime = now();
            cursor = (cursor+1)%(ticks()+1);
        }
        view.needsDisplay = YES;
        [view displayIfNeeded];
        [NSApp updateWindows];
        ++frames;
    }

    double hyper(int i) const {
        const auto& h = c.hyper[i];
        switch (axis) {
            case 1: return h.entropy;
            case 2: return h.gamma;
            case 3: return h.lambda;
            case 4: return h.clip;
            default: return h.lr;
        }
    }

    void charts() const {
        using namespace drawing;
        rect(24,478,446,209,PanelFill,10);
        rect(482,478,296,209,PanelFill,10);
        rect(790,478,326,209,PanelFill,10);
        text(@"Training return",42,492,14,Ink,NSFontWeightSemibold);
        dot(247,502,7,Sea); text(@"Population",257,494,12);
        dot(347,502,7,Gold); text(fmt(@"Policy %d",learner),357,494,12);
        double low = c.task == mg::DynamicObstacles ? -1. : 0.;
        for (int j = 0; j <= 4; ++j) {
            line(78,531+j*29,450,531+j*29,Border);
            text(fmt(@"%.2f",1-j*(1-low)/4),68,523+j*29,11,Quiet,0,true,true);
        }
        for (int series = 0; series < 2; ++series) {
            int hue = series == 0 ? Sea : Gold;
            double x = 78, y = 647;
            double left = history.front().progress;
            double span = std::max(1.,history.back().progress-left);
            for (const auto& sample : history) {
                double r = series == 0 ? sample.avgReward : sample.reward[learner];
                double u = 78+(sample.progress-left)*372/span;
                double v = 531+(1-r)*116/(1-low);
                if (u != 78) line(x,y,u,v,hue,1.8);
                x = u;
                y = v;
            }
            dot(x,y,6,hue);
        }
        if (history.size() > 1)
            text(fmt(@"%d",history.front().progress),77,657,11,Quiet,0,true);
        text(@"decisions",231,657,11,Quiet);
        text(fmt(@"%d",history.back().progress),450,657,11,Quiet,0,true,true);

        text(@"Success distribution",500,492,14,Ink,NSFontWeightSemibold);
        int bins[10]{};
        int peak = 1;
        for (double v : scores.success) peak = std::max(peak,++bins[std::clamp(int(v*10),0,9)]);
        for (int j = 0; j < 10; ++j) {
            double x = 500+j*26;
            double h = 104.*bins[j]/peak;
            rect(x,647-std::max(1.,h),23,std::max(1.,h),hue(j/9.),2);
            if (bins[j]) text(fmt(@"%d",bins[j]),x,628-h,10,Quiet,0,true);
        }
        text(@"0%",500,657,11,Quiet,0,true);
        text(@"50%",618,657,11,Quiet,0,true);
        text(@"100%",758,657,11,Quiet,0,true,true);

        NSString* label = (@[@"Learning rate",@"Entropy coefficient",@"Discount",@"GAE lambda",@"PPO clip"])[axis];
        text(fmt(@"%@ × return",label),808,492,14,Ink,NSFontWeightSemibold);
        text(@"H",1081,493,12,Quiet,0,true);
        double lo = hyper(0), hi = lo;
        for (int i = 1; i < c.learners; ++i) {
            lo = std::min(lo,hyper(i));
            hi = std::max(hi,hyper(i));
        }
        for (int i = 0; i < 3; ++i) {
            line(845,531+i*58,1095,531+i*58,Border);
            text(fmt(@"%.1f",1.-i*(1-low)*.5),835,523+i*58,11,Quiet,0,true,true);
        }
        for (int i = 0; i <= c.learners; ++i) {
            int j = i == c.learners ? learner : i;
            double x = hi == lo ? 970 : 845+250*(hyper(j)-lo)/(hi-lo);
            double y = 531+(1-scores.reward[j])*116/(1-low);
            if (i == c.learners) dot(x,y,7,Gold);
            else dot(x,y,4,Blue,.48);
        }
        if (hi == lo) text(fmt(@"Fixed at %.4g",lo),911,657,11,Quiet,0,true);
        else {
            text(fmt(@"%.4g",lo),844,657,11,Quiet,0,true);
            text(fmt(@"%.4g",hi),1097,657,11,Quiet,0,true,true);
        }
    }

    void draw() const {
        using namespace drawing;
        rect(0,0,Width,Height,Base);
        if (history.empty()) {
            text(@"Starting MiniGrid",52,48,20,Ink,NSFontWeightBold);
            return;
        }
        text(@"MetalPuffer",26,20,22,Ink,NSFontWeightBold);
        text(fmt(@"MiniGrid   /   %@    ·    %@  %d × %d",str(c.taskName()),
                 c.recurrent ? @"MinGRU" : @"MLP",c.width,c.layers),175,27,14,Quiet);
        NSString* phase = complete ? @"COMPLETE" : @"TRAINING";
        dot(1026,35,8,complete ? Blue : Sea);
        text(phase,1040,26,12,complete ? Blue : Sea,NSFontWeightSemibold,true);
        rect(25,57,1090,3,Border,1);
        rect(25,57,1090.*scores.progress/c.stopAt,3,Sea,1);
        auto kpi = [&](double x,NSString* label,NSString* value,int rgb=Ink) {
            text(label,x,73,11,Quiet,NSFontWeightMedium);
            text(value,x,89,19,rgb,NSFontWeightSemibold,true);
        };
        kpi(26,@"POLICIES  ×  ENVS",fmt(@"%d × %d",c.learners,c.envs));
        kpi(220,@"DECISIONS / POLICY",fmt(@"%d",scores.progress));
        kpi(423,@"TRAINING RATE",fmt(@"%.2f M/s",sps*1.e-6),Sea);
        kpi(612,@"PEAK FOOTPRINT",fmt(@"%.0f MiB",footprint));
        kpi(804,evaluated ? @"EVAL RETURN" : @"TRAIN RETURN",fmt(@"%.4f",scores.avgReward));
        kpi(985,evaluated ? @"EVAL SUCCESS" : @"TRAIN SUCCESS",fmt(@"%.2f%%",100*scores.avgSuccess),Sea);

        rect(24,129,548,337,PanelFill,10);
        rect(584,129,532,337,PanelFill,10);
        text(fmt(@"Policies %d–%d",first(),std::min(first()+pageSize(),c.learners)-1),
             42,141,14,Ink,NSFontWeightSemibold);
        text(@"Success",326,143,11,Quiet);
        text(@"0",384,143,11,Quiet,0,true);
        for (int i = 0; i < 11; ++i) rect(397+i*11,146,10,8,hue(i/10.),1);
        text(@"100%",551,143,11,Quiet,0,true,true);
        int cols = columns(), n = std::min(c.learners,pageSize()), rows = (n+cols-1)/cols;
        for (int i = first(); i < std::min(c.learners,first()+pageSize()); ++i) {
            double w = 512./cols, h = 256./rows;
            double x = 42+(i-first())%cols*w, y = 168+(i-first())/cols*h;
            if (i == learner) rect(x-.5,y-.5,w+1,h+1,Ink,3);
            double pad = i == learner ? 2.5 : 1;
            rect(x+pad,y+pad,w-pad*2,h-pad*2,hue(scores.success[i]),2);
            if (w > 42 && h > 30)
                text(fmt(@"%d",i),x+8,y+6,11,scores.success[i]>.4 ? Base : Ink,NSFontWeightSemibold,true);
        }
        text(fmt(@"Best  #%d   %+.3f",scores.best,scores.reward[scores.best]),43,436,12,Sea,0,true);
        text(fmt(@"Lowest  #%d   %+.3f",scores.worst,scores.reward[scores.worst]),552,436,12,Pink,0,true,true);

        const auto& hp = c.hyper[learner];
        text(fmt(@"Policy %d",learner),604,141,14,Gold,NSFontWeightSemibold);
        text(fmt(@"Seed %u   ·   Lane 0   ·   World view",hp.seed),1097,143,12,Quiet,0,true,true);
        int tick = paused ? cursor : ticks();
        auto g = tape().replay(c,learner,tick);
        world(c.game(),g);
        rect(608,400,464,3,Border,1);
        double pos = 462.*tick/std::max(ticks(),1);
        rect(608,400,pos,3,Gold,1);
        dot(609+pos,401.5,9,Gold);
        text(fmt(@"%@  %d/%d",playing ? @"Replay" : paused ? @"Paused" : @"Rollout",tick,ticks()),
             605,412,12,Quiet,0,true);
        text(fmt(@"Return %+.3f    Success %.1f%%",scores.reward[learner],100*scores.success[learner]),
             1096,412,12,Gold,0,true,true);
        text(fmt(@"%@   lr %.3g   γ %.3g   λ %.3g   clip %.3g   ent %.3g",
                 hp.optimizer == AdamW ? @"AdamW" : @"Muon",hp.lr,hp.gamma,hp.lambda,hp.clip,hp.entropy),
             605,437,12,Quiet,0,true);
        charts();
        text(@"Click or arrows   Select      B / W   Best or lowest      Space   Replay      , / .   Step      L   Live      H   Hyperparameter      Esc   Close",
             26,703,12,Quiet);
    }

    void update(const Scheduler& s, bool eval) {
        evaluated = eval;
        Reading sample;
        for (int i = 0; i < c.learners; ++i) {
            auto st = s.arena.get<Stats>(State)[i];
            sample.progress = int(st.steps);
            double success = st.episodes ? double(st.successes)/st.episodes : 0.;
            double r = st.episodes ? st.rewardSum/double(st.episodes) : 0.;
            if (eval) {
                success = r = 0;
                auto sc = s.arena.get<Score>(Evaluation)+i*round16(c.episodes);
                for (int k = 0; k < c.episodes; ++k) {
                    r += sc[k].reward/c.episodes;
                    success += (sc[k].result == 1)/double(c.episodes);
                }
            }
            sample.reward.push_back(r);
            sample.success.push_back(success);
            sample.avgReward += r/c.learners;
            sample.avgSuccess += success/c.learners;
            if (r > sample.reward[sample.best]) sample.best = i;
            if (r < sample.reward[sample.worst]) sample.worst = i;
        }
        scores = std::move(sample);
        footprint = s.dev.memory.peakFootprint/1048576.;
        if (!eval) {
            if (history.size() == 256) {
                for (int i = 0; i < 128; ++i) history[i] = std::move(history[2*i+1]);
                history.resize(128);
            }
            history.push_back(scores);
        }
    }

    void interval(Scheduler& s, int from, int end) {
        int rollout = c.horizon*c.envs;
        int step = from;
        while (step < end && !closed) {
            @autoreleasepool {
                double start = now();
                int n = std::min(stride,1+(end-step-1)/rollout);
                int at = step+(n-1)*rollout;
                int next = at+std::min(end-at,rollout);
                if (step < at) s.interval(step,at);
                double beforeCopy = now();
                for (int i = 0; i < c.learners; ++i) {
                    tapes[i].world = s.arena.get<mg::World>(Worlds)[i*s.s.rows];
                    tapes[i].stream = s.arena.get<Stream>(Streams)[i*s.s.rows];
                }
                double afterCopy = now();
                s.interval(at,next);
                double done = now();
                double seconds = (done-afterCopy)+(beforeCopy-start);
                sps = double(next-step)*c.learners/seconds;
                stride = std::clamp(int(.12*n/std::max(seconds,1e-6)),1,128);
                for (int i = 0; i < c.learners; ++i) {
                    auto r = s.arena.get<Record>(Records)+i*s.s.slots;
                    auto& t = tapes[i];
                    t.actions.resize((next-at+c.envs-1)/c.envs);
                    for (int j = 0; j < int(t.actions.size()); ++j) t.actions[j] = r[j*s.s.rows].action;
                }
                update(s,false);
                redraw();
                rendering += now()-done+afterCopy-beforeCopy;
                step = next;
            }
        }
        if (step < end) s.interval(step,end);
    }

    void snapshot() const {
        auto bounds = view.bounds;
        NSBitmapImageRep* frame = [view bitmapImageRepForCachingDisplayInRect:bounds];
        if (!frame) fail("Cannot allocate dashboard image");
        [view cacheDisplayInRect:bounds toBitmapImageRep:frame];
        NSData* png = [frame representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        if (!png.length) fail("Cannot encode dashboard image");
        FILE* f = newFile(c.snapshot);
        writeBytes(f,png.bytes,png.length);
        closeFile(f);
    }

    void finish(const Scheduler& s, Log& log) {
        complete = true;
        if (!closed) {
            // Check the last captured segment for every policy, including
            // the PCG state and inventory across any automatic resets.
            for (int i = 0; i < c.learners; ++i) {
                auto& t = tapes[i];
                auto w = t.replay(c,i,int(t.actions.size()));
                const auto& expected = s.arena.get<mg::World>(Worlds)[i*s.s.rows];
                if (std::memcmp(&expected,&w,offsetof(mg::World,cells)+sizeof(w.cells)))
                    fail("Dashboard replay does not match GPU rollout");
                ++checked;
            }
            if (c.episodes) update(s,true);
            redraw(true);
        }
        if (!c.snapshot.empty()) snapshot();
        log.emit(@{@"type":@"dashboard",@"live":@(c.dashboard),@"frames":@(frames),
                   @"sampled_points":@(history.size()),@"replay_checks":@(checked),
                   @"render_and_capture_s":@(rendering),@"selected":@(learner)});
        log.flush();
        if (c.hold) while (!closed) {
            @autoreleasepool {
                events();
                if (playing || view.needsDisplay) redraw();
                [NSThread sleepForTimeInterval:.015];
            }
        }
    }
};

Dashboard::Dashboard(const Config& c) {
    if (c.dashboard || !c.snapshot.empty()) panel = std::make_unique<Panel>(c);
}
Dashboard::~Dashboard() = default;

void Dashboard::interval(Scheduler& schedule, int begin, int end) {
    if (panel) panel->interval(schedule,begin,end);
    else schedule.interval(begin,end);
}
void Dashboard::finish(const Scheduler& schedule, Log& log, double rate) {
    if (panel) {
        panel->sps = rate;
        panel->finish(schedule,log);
    }
}
} // namespace learners

@implementation MPPopulationView
- (BOOL)isFlipped { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }
- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    if (!_panel) return;
    [NSGraphicsContext saveGraphicsState];
    NSAffineTransform* scale = [NSAffineTransform transform];
    [scale scaleXBy:self.bounds.size.width/learners::drawing::Width
                yBy:self.bounds.size.height/learners::drawing::Height];
    [scale concat];
    _panel->draw();
    [NSGraphicsContext restoreGraphicsState];
}
- (void)mouseDown:(NSEvent*)event {
    if (_panel) _panel->click([self convertPoint:event.locationInWindow fromView:nil]);
}
- (void)mouseDragged:(NSEvent*)event {
    if (_panel) _panel->click([self convertPoint:event.locationInWindow fromView:nil]);
}
- (void)keyDown:(NSEvent*)event {
    if (_panel) _panel->key(event.keyCode,event.charactersIgnoringModifiers.lowercaseString);
}
@end
