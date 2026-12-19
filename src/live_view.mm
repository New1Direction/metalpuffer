#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#include "live_view.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

@interface MPWindowDelegate : NSObject <NSWindowDelegate>
@property (nonatomic, assign) BOOL closed;
@end

@implementation MPWindowDelegate
- (BOOL)windowShouldClose:(NSWindow*)sender {
    (void)sender;
    self.closed = YES;
    return YES;
}
@end

namespace mp {

struct LiveView::Impl {
    NSWindow*                   window      = nil;
    NSView*                     view        = nil;
    CAMetalLayer*               metal_layer = nil;
    MPWindowDelegate*           delegate    = nil;
    id<MTLBuffer>               plugin_rgba = nil;
    size_t                      plugin_cap  = 0;
    std::string                 env_name;
};

LiveView::~LiveView() {
    close();
}

uint32_t LiveView::detect_env_kind(const EnvSpec& espec) {
    if (espec.type == EnvType::Squared)  return LIVE_ENV_SQUARED;
    if (espec.type == EnvType::Snake)    return LIVE_ENV_SNAKE;
    if (espec.type == EnvType::Breakout) return LIVE_ENV_BREAKOUT;
    if (espec.type == EnvType::PluginGpu) {
        if (espec.name == "puffer_breakout" && espec.state_bytes == 80u) return LIVE_ENV_PUFFER_BREAKOUT;
        if (espec.name == "duel_arena"      && espec.state_bytes == 32u) return LIVE_ENV_DUEL_ARENA;
    }
    return LIVE_ENV_NONE;
}

void LiveView::encode_grid_to_texture(
    id<MTLCommandBuffer>    cmd,
    const MetalCtx&         ctx,
    id<MTLBuffer>           states_buf,
    size_t                  states_off,
    const LiveRenderParams& rp,
    id<MTLTexture>          out_tex
) {
    id<MTLComputePipelineState> pso = ctx.pso("mp_live_grid_render");
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:states_buf offset:states_off atIndex:0];
    [enc setBytes:&rp length:sizeof(rp) atIndex:1];
    [enc setTexture:out_tex atIndex:0];
    const MTLSize tg   = MTLSizeMake(16u, 16u, 1u);
    const MTLSize grid = MTLSizeMake((rp.tex_w + 15u) / 16u, (rp.tex_h + 15u) / 16u, 1u);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

void LiveView::current_grid(uint32_t& cols, uint32_t& rows) const {
    static constexpr uint32_t kPresets[4] = {1u, 8u, 32u, 64u};
    uint32_t side = kPresets[std::min(zoom_idx_, 3u)];
    while (side > 1u && static_cast<uint64_t>(side) * side > std::max(1u, num_instances_) * 2ULL) {
        side >>= 1u;
    }
    cols = side;
    rows = std::max(1u, std::min(side, (num_instances_ + cols - 1u) / cols));
}

bool LiveView::open(const MetalCtx& ctx, const EnvSpec& espec, uint32_t num_envs) {
    close();
    if (!ctx.lib_render) {
        std::fprintf(stderr, "[metalpuffer] WARNING: shaders/render.metal unavailable; --render disabled.\n");
        return false;
    }
    env_kind_      = detect_env_kind(espec);
    num_envs_      = num_envs;
    num_instances_ = std::max(1u, num_envs / std::max(1u, espec.agents_per_env));
    if (env_kind_ == LIVE_ENV_NONE && !(espec.type == EnvType::PluginGpu && espec.has_render)) {
        std::fprintf(stderr, "[metalpuffer] WARNING: --render requires a GPU env or plugin with mp_env_render.\n");
        return false;
    }

    // Default to largest crisp grid fitting `num_instances_`: 64x64 (4096), 32x32 (1024), 8x8 (64), or 1x1.
    if (num_instances_ >= 2048u)     zoom_idx_ = 3u;
    else if (num_instances_ >= 256u) zoom_idx_ = 2u;
    else if (num_instances_ >= 16u)  zoom_idx_ = 1u;
    else                             zoom_idx_ = 0u;
    base_env_     = 0u;
    frame_idx_    = 0u;
    last_frame_s_ = 0.0;
    last_title_s_ = 0.0;

    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        [app finishLaunching];

        const NSRect rect = NSMakeRect(120.0, 120.0, 1280.0, 800.0);
        const NSWindowStyleMask mask = NSWindowStyleMaskTitled |
                                       NSWindowStyleMaskClosable |
                                       NSWindowStyleMaskMiniaturizable |
                                       NSWindowStyleMaskResizable;
        NSWindow* win = [[NSWindow alloc] initWithContentRect:rect
                                                    styleMask:mask
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        if (!win) return false;

        win.releasedWhenClosed = NO;
        win.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
        win.backgroundColor = [NSColor colorWithSRGBRed:0.03 green:0.04 blue:0.07 alpha:1.0];

        MPWindowDelegate* del = [[MPWindowDelegate alloc] init];
        win.delegate = del;

        NSView* content = [[NSView alloc] initWithFrame:rect];
        content.wantsLayer = YES;

        CAMetalLayer* layer = [CAMetalLayer layer];
        layer.device               = ctx.device;
        layer.pixelFormat          = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly      = NO;   // compute shader writes directly to drawable texture (zero-copy!)
        layer.displaySyncEnabled   = YES;  // 120 Hz ProMotion pacing
        layer.maximumDrawableCount = 3;
        const CGFloat scale = std::max<CGFloat>(1.0, win.backingScaleFactor);
        layer.contentsScale = scale;
        layer.drawableSize  = CGSizeMake(rect.size.width * scale, rect.size.height * scale);
        content.layer       = layer;
        win.contentView     = content;

        uint32_t cols = 1u, rows = 1u;
        current_grid(cols, rows);
        char title[256];
        std::snprintf(title, sizeof(title),
                      "MetalPuffer 120Hz Live — %s | %ux%u GPU Grid (%u envs) [1-4/Space: Zoom, Arrows: Pan, Q: Close]",
                      espec.name.c_str(), cols, rows, std::min(num_instances_, cols * rows));
        win.title = [NSString stringWithUTF8String:title];

        [win center];
        [win makeKeyAndOrderFront:nil];
        if (@available(macOS 14.0, *)) {
            [app activate];
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            [app activateIgnoringOtherApps:YES];
#pragma clang diagnostic pop
        }

        impl_           = new Impl();
        impl_->window      = win;
        impl_->view        = content;
        impl_->metal_layer = layer;
        impl_->delegate    = del;
        impl_->env_name    = espec.name;
        active_            = true;
    }
    return true;
}

void LiveView::close() {
    if (!impl_) {
        active_ = false;
        return;
    }
    @autoreleasepool {
        if (impl_->window) {
            impl_->window.delegate = nil;
            [impl_->window orderOut:nil];
            [impl_->window close];
        }
        delete impl_;
        impl_ = nullptr;
    }
    active_ = false;
}

void LiveView::tick(
    const MetalCtx&             ctx,
    const Tensor&               env_states,
    id<MTLComputePipelineState> plugin_render_pso,
    float                       difficulty,
    const RuntimeMetrics&       m,
    bool                        unthrottled
) {
    if (!active_ || !impl_ || !env_states.buf) return;

    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        for (;;) {
            NSEvent* ev = [app nextEventMatchingMask:NSEventMaskAny
                                           untilDate:nil
                                              inMode:NSDefaultRunLoopMode
                                             dequeue:YES];
            if (!ev) break;
            if (ev.type == NSEventTypeKeyDown) {
                const unsigned short kc = ev.keyCode;
                NSString* ch = ev.charactersIgnoringModifiers;
                const unichar c = (ch.length > 0) ? [ch characterAtIndex:0] : 0;
                uint32_t cols = 1u, rows = 1u;
                current_grid(cols, rows);
                if (c == 'q' || c == 'Q' || kc == 53) {  // Q or Escape
                    close();
                    return;
                } else if (c == '1') {
                    zoom_idx_ = 0u;
                } else if (c == '2') {
                    zoom_idx_ = 1u;
                } else if (c == '3') {
                    zoom_idx_ = 2u;
                } else if (c == '4') {
                    zoom_idx_ = 3u;
                } else if (c == ' ' || c == '\t') {
                    zoom_idx_ = (zoom_idx_ + 1u) & 3u;
                } else if (kc == 124) {  // Right arrow
                    base_env_ = (base_env_ + 1u) % num_instances_;
                } else if (kc == 123) {  // Left arrow
                    base_env_ = (base_env_ + num_instances_ - 1u) % num_instances_;
                } else if (kc == 125) {  // Down arrow
                    base_env_ = (base_env_ + cols) % num_instances_;
                } else if (kc == 126) {  // Up arrow
                    base_env_ = (base_env_ + num_instances_ - (cols % num_instances_)) % num_instances_;
                } else {
                    [app sendEvent:ev];
                }
            } else {
                [app sendEvent:ev];
            }
        }

        if (!impl_ || impl_->delegate.closed) {
            close();
            return;
        }

        const double now = CACurrentMediaTime();
        // Cap render dispatches at 120 Hz (~8.33 ms) so 70M+ SPS training pays < 0.3% render overhead.
        if (!unthrottled && last_frame_s_ > 0.0 && (now - last_frame_s_) < (1.0 / 120.0)) {
            return;
        }
        last_frame_s_ = now;

        const NSRect bounds = impl_->view.bounds;
        const CGFloat scale = std::max<CGFloat>(1.0, impl_->window.backingScaleFactor);
        const uint32_t dw = std::max(64u, static_cast<uint32_t>(std::lround(bounds.size.width * scale)));
        const uint32_t dh = std::max(64u, static_cast<uint32_t>(std::lround(bounds.size.height * scale)));
        if (std::fabs(impl_->metal_layer.drawableSize.width - dw) > 0.5 ||
            std::fabs(impl_->metal_layer.drawableSize.height - dh) > 0.5) {
            impl_->metal_layer.contentsScale = scale;
            impl_->metal_layer.drawableSize  = CGSizeMake(dw, dh);
        }

        uint32_t cols = 1u, rows = 1u;
        current_grid(cols, rows);
        if (now - last_title_s_ >= 0.20) {
            last_title_s_ = now;
            char title[288];
            std::snprintf(title, sizeof(title),
                          "MetalPuffer 120Hz Live — %s | %.2fM SPS | ret %.2f | iter %u/%u | %ux%u GPU Grid (%u envs, +%u)",
                          impl_->env_name.c_str(), m.total_sps * 1e-6, m.ep_return,
                          m.iteration, m.total_iterations, cols, rows,
                          std::min(num_instances_, cols * rows), base_env_);
            impl_->window.title = [NSString stringWithUTF8String:title];
        }

        id<CAMetalDrawable> drawable = [impl_->metal_layer nextDrawable];
        if (!drawable) return;

        LiveRenderParams rp{};
        rp.env_kind      = env_kind_;
        rp.num_instances = num_instances_;
        rp.grid_cols     = cols;
        rp.grid_rows     = rows;
        rp.base_env      = base_env_;
        rp.tex_w         = static_cast<uint32_t>(drawable.texture.width);
        rp.tex_h         = static_cast<uint32_t>(drawable.texture.height);
        rp.frame_idx     = frame_idx_++;

        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        if (env_kind_ != LIVE_ENV_NONE) {
            encode_grid_to_texture(cmd, ctx, env_states.buf, env_states.offset_bytes, rp, drawable.texture);
        } else if (plugin_render_pso != nil) {
            const size_t need = static_cast<size_t>(rp.tex_w) * rp.tex_h * 4u;
            if (!impl_->plugin_rgba || impl_->plugin_cap < need) {
                impl_->plugin_rgba = [ctx.device newBufferWithLength:need options:MTLResourceStorageModePrivate];
                impl_->plugin_cap  = need;
            }
            EnvKernelParams ep{};
            ep.num_envs   = num_envs_;
            ep.difficulty = difficulty;
            ep.render_w   = rp.tex_w;
            ep.render_h   = rp.tex_h;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:plugin_render_pso];
            [enc setBuffer:env_states.buf    offset:env_states.offset_bytes atIndex:0];
            [enc setBuffer:impl_->plugin_rgba offset:0                      atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            const MTLSize tg   = MTLSizeMake(16u, 16u, 1u);
            const MTLSize grid = MTLSizeMake((rp.tex_w + 15u) / 16u, (rp.tex_h + 15u) / 16u, 1u);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

            id<MTLComputePipelineState> pso_blit = ctx.pso("mp_live_blit_rgba");
            [enc setComputePipelineState:pso_blit];
            [enc setBuffer:impl_->plugin_rgba offset:0 atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
            [enc setTexture:drawable.texture atIndex:0];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
        }
        [cmd presentDrawable:drawable];
        [cmd commit];
    }
}

}  // namespace mp
