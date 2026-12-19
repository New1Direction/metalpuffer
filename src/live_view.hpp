#pragma once
// Zero-Copy 120 Hz AppKit + CAMetalLayer Live GPU Grid Viewport (--render).
// Renders up to 4,096 simultaneous environments directly from GPU-private `env_states.buf` with zero CPU readback.

#include "metal_ctx.hpp"

namespace mp {

class LiveView {
public:
    LiveView() = default;
    ~LiveView();

    LiveView(const LiveView&)            = delete;
    LiveView& operator=(const LiveView&) = delete;

    // Maps an EnvSpec to LIVE_ENV_* (or LIVE_ENV_NONE for custom plugins using their own `mp_env_render`).
    static uint32_t detect_env_kind(const EnvSpec& espec);

    // Headless-safe GPU compute dispatch into any MTLTexture (`MTLPixelFormatBGRA8Unorm` / `RGBA8Unorm`).
    // Used both by the live 120 Hz CAMetalLayer viewport and by automated headless unit checks.
    static void encode_grid_to_texture(
        id<MTLCommandBuffer> cmd,
        const MetalCtx&      ctx,
        id<MTLBuffer>        states_buf,
        size_t               states_off,
        const LiveRenderParams& rp,
        id<MTLTexture>       out_tex
    );

    bool open(const MetalCtx& ctx, const EnvSpec& espec, uint32_t num_envs);

    void tick(
        const MetalCtx&             ctx,
        const Tensor&               env_states,
        id<MTLComputePipelineState> plugin_render_pso,
        float                       difficulty,
        const RuntimeMetrics&       m,
        bool                        unthrottled = false
    );

    void close();
    bool is_open() const { return active_; }

private:
    struct Impl;
    Impl*    impl_          = nullptr;
    bool     active_        = false;
    uint32_t env_kind_      = LIVE_ENV_NONE;
    uint32_t num_envs_      = 0;
    uint32_t num_instances_ = 0;
    uint32_t zoom_idx_      = 3;  // 0: 1x1, 1: 8x8, 2: 32x32, 3: 64x64 (auto-clamped to num_instances)
    uint32_t base_env_      = 0;
    uint32_t frame_idx_     = 0;
    double   last_frame_s_  = 0.0;
    double   last_title_s_  = 0.0;

    void current_grid(uint32_t& cols, uint32_t& rows) const;
};

}  // namespace mp
