// Zero-Copy 120 Hz Metal Compute Grid Viewport (shaders/render.metal).
// Reads live environment state structs directly from GPU-private `env_states.buf` (MTLStorageModePrivate, zero CPU
// readback) and writes directly into a CAMetalLayer drawable or offscreen MTLTexture (`MTLPixelFormatBGRA8Unorm`).
// Supports up to 4,096 simultaneous environments (64x64 mega-grid down to 1x1 hero zoom).
#include "common.h"

// Must match examples/puffer_breakout.metal PufBreakoutState (80 bytes).
struct LivePufBreakoutState {
    float    paddle_x;
    float    paddle_y;
    float    ball_x;
    float    ball_y;
    float    ball_vx;
    float    ball_vy;
    float    paddle_width;
    float    ball_speed;
    int32_t  score;
    int32_t  balls_fired;
    int32_t  hits;
    int32_t  num_balls;
    int32_t  tick;
    uint32_t rng;
    uint32_t brick_mask[4];
    uint32_t agent_steps;
    uint32_t pad0;
};

// Must match examples/gpu_duel_arena.metal DuelState (64 bytes = 32 bytes/agent * 2 agents).
struct LiveDuelState {
    Pcg32    rng;
    float    x[2];
    float    y[2];
    float    vx[2];
    float    vy[2];
    uint16_t cd[2];
    uint16_t step;
    uint16_t pad0;
    float    ep_ret0;
    float    pad1;
};

static inline float3 lr_brick_palette6(int row) {
    switch (row) {
        case 0:  return float3(0.96f, 0.26f, 0.34f); // Crimson
        case 1:  return float3(0.98f, 0.52f, 0.18f); // Tangerine
        case 2:  return float3(0.97f, 0.78f, 0.19f); // Gold
        case 3:  return float3(0.20f, 0.84f, 0.52f); // Emerald
        case 4:  return float3(0.18f, 0.74f, 0.96f); // Electric Cyan
        default: return float3(0.66f, 0.42f, 0.98f); // Violet
    }
}

static inline float3 lr_render_puffer_breakout(
    device const LivePufBreakoutState& s,
    float u, float v, float px_u, float px_v, bool hi_detail
) {
    const float wx = u * 576.0f;
    const float wy = v * 330.0f;
    const float pad_rx = px_u * 288.0f;
    const float pad_ry = max(5.0f, px_v * 180.0f);
    float3 col = float3(0.035f, 0.047f, 0.078f);

    // Top HUD progress bar: score / 864 + remaining ball pips
    if (wy < 22.0f) {
        col = float3(0.055f, 0.072f, 0.115f);
        const float prog = clamp((float)s.score * (1.0f / 864.0f), 0.0f, 1.0f);
        if (wy >= 5.0f && wy <= 16.0f && wx >= 10.0f && wx <= 420.0f) {
            const float bx = (wx - 10.0f) * (1.0f / 410.0f);
            col = (bx <= prog) ? mix(float3(0.14f, 0.78f, 0.95f), float3(0.22f, 0.94f, 0.56f), bx)
                               : float3(0.10f, 0.13f, 0.20f);
        }
        const int balls = clamp(s.num_balls, 0, 5);
        for (int b = 0; b < balls; ++b) {
            const float cx = 456.0f + (float)b * 22.0f;
            const float dx = wx - cx, dy = wy - 10.5f;
            if (dx * dx + dy * dy <= 36.0f) col = float3(0.98f, 0.80f, 0.24f);
        }
        return col;
    }

    // 6x18 Rainbow Bricks (x in [0, 576), y in [50, 122))
    if (wy >= 50.0f - pad_ry && wy < 122.0f + pad_ry) {
        const int row = clamp((int)((wy - 50.0f) * (1.0f / 12.0f)), 0, 5);
        const int c   = clamp((int)(wx * (1.0f / 32.0f)), 0, 17);
        const int idx = row * 18 + c;
        const bool alive = (s.brick_mask[idx >> 5] & (1u << (idx & 31))) == 0u;
        if (alive) {
            const float lx = wx - (float)(c * 32);
            const float ly = wy - (float)(50 + row * 12);
            const bool gap = hi_detail && (lx < 1.2f || lx > 30.8f || ly < 1.0f || ly > 11.0f);
            if (!gap) {
                float3 bcol = lr_brick_palette6(row);
                if (hi_detail && ly < 3.0f) bcol = min(bcol * 1.22f, float3(1.0f));
                col = bcol;
            }
        }
    }

    // Paddle (inflated by half-pixel footprint so it never drops out at 64x64 mega-grid zoom)
    const float pw = (s.paddle_width > 1.0f) ? s.paddle_width : 62.0f;
    if (wx >= s.paddle_x - pad_rx && wx <= s.paddle_x + pw + pad_rx &&
        wy >= s.paddle_y - pad_ry && wy <= s.paddle_y + 10.0f + pad_ry) {
        col = float3(0.30f, 0.84f, 1.00f);
    }

    // Ball + subtle velocity wake glow
    const float bcx = s.ball_x + 16.0f;
    const float bcy = s.ball_y + 16.0f;
    const float dx  = wx - bcx;
    const float dy  = wy - bcy;
    const float d2  = dx * dx + dy * dy;
    const float br  = max(14.0f, max(pad_rx, pad_ry));
    if (d2 <= br * br) {
        col = float3(1.00f, 0.96f, 0.78f);
    } else if (d2 <= 784.0f) {
        const float glow = exp(-d2 * 0.0045f) * 0.55f;
        col = min(col + float3(0.98f, 0.72f, 0.25f) * glow, float3(1.0f));
    } else if (hi_detail) {
        const float tx = wx - (bcx - s.ball_vx * 1.8f);
        const float ty = wy - (bcy - s.ball_vy * 1.8f);
        const float td2 = tx * tx + ty * ty;
        if (td2 <= 260.0f) col = min(col + float3(0.32f, 0.75f, 0.98f) * 0.35f, float3(1.0f));
    }
    return col;
}

static inline float3 lr_render_duel_arena(
    device const LiveDuelState& s,
    float u, float v, float px_u, float px_v, bool hi_detail
) {
    const float wx = u * 2.3f - 1.15f;
    const float wy = v * 2.3f - 1.15f;
    const float r  = sqrt(wx * wx + wy * wy);
    const float ring_r = (s.step <= 48u) ? 1.0f : (1.0f - 0.45f * min(1.0f, (float)(s.step - 48u) * (1.0f / 80.0f)));
    const float grad_r = max(0.125f, max(px_u, px_v) * 1.20f);

    float3 col = float3(0.032f, 0.043f, 0.070f);
    if (r <= ring_r) {
        col = float3(0.085f, 0.118f, 0.175f);
        if (hi_detail && (fabs(r - 0.35f) < 0.010f || fabs(r - 0.70f) < 0.010f)) {
            col = float3(0.12f, 0.17f, 0.25f);
        }
        if (r >= ring_r - max(0.055f, max(px_u, px_v) * 0.9f)) {
            col = float3(0.96f, 0.62f, 0.06f);
        }
    }

    for (uint k = 0u; k < 2u; ++k) {
        const float dx = wx - s.x[k];
        const float dy = wy - s.y[k];
        const float d  = sqrt(dx * dx + dy * dy);
        const float3 base_c = (k == 0u) ? float3(0.24f, 0.82f, 0.99f) : float3(0.97f, 0.38f, 0.72f);
        const float3 ready_c = (k == 0u) ? float3(0.65f, 0.95f, 1.00f) : float3(1.00f, 0.72f, 0.88f);
        if (d <= grad_r) {
            col = (s.cd[k] == 0u) ? ready_c : base_c;
        } else if (s.cd[k] >= 10u && d <= grad_r + 0.10f) {
            col = min(col + float3(1.0f, 0.88f, 0.35f) * 0.45f, float3(1.0f));
        } else if (s.cd[k] == 0u && hi_detail && fabs(d - 0.155f) <= 0.015f) {
            col = mix(col, ready_c, 0.65f);
        }
    }
    return col;
}

static inline float3 lr_render_breakout(
    device const BreakoutState& s,
    float u, float v, float px_u, float px_v, bool hi_detail
) {
    float3 col = float3(0.035f, 0.047f, 0.078f);

    if (v < 0.055f) {
        const float prog = clamp((float)(BREAKOUT_BRICKS - (int)s.bricks_left) * (1.0f / (float)BREAKOUT_BRICKS), 0.0f, 1.0f);
        col = (u <= prog) ? float3(0.20f, 0.88f, 0.56f) : float3(0.08f, 0.11f, 0.17f);
        return col;
    }

    if (v >= 0.08f && v < 0.36f && u >= 0.04f && u < 0.96f) {
        const int r = clamp((int)((v - 0.08f) * (1.0f / 0.07f)), 0, BREAKOUT_ROWS - 1);
        const int c = clamp((int)((u - 0.04f) * (1.0f / 0.115f)), 0, BREAKOUT_COLS - 1);
        if (s.bricks[r * BREAKOUT_COLS + c] != 0u) {
            const float lx = (u - (0.04f + (float)c * 0.115f)) * (1.0f / 0.115f);
            const float ly = (v - (0.08f + (float)r * 0.07f)) * (1.0f / 0.07f);
            if (!hi_detail || (lx > 0.04f && lx < 0.96f && ly > 0.08f && ly < 0.92f)) {
                col = lr_brick_palette6(r);
            }
        }
    }

    const float pad_hy = max(0.02f, px_v * 0.55f);
    if (v >= 0.92f - pad_hy && v <= 0.935f + pad_hy && fabs(u - s.paddle_x) <= 0.10f + px_u * 0.5f) {
        col = float3(0.30f, 0.84f, 1.00f);
    }

    const float dx = u - s.ball_x;
    const float dy = v - s.ball_y;
    const float d2 = dx * dx + dy * dy;
    const float br = max(0.024f, max(px_u, px_v) * 0.55f);
    if (d2 <= br * br) {
        col = float3(1.00f, 0.96f, 0.78f);
    } else if (d2 <= 0.0022f) {
        col = min(col + float3(0.98f, 0.72f, 0.25f) * (exp(-d2 * 1400.0f) * 0.5f), float3(1.0f));
    }
    return col;
}

static inline float3 lr_render_squared(
    device const SquaredState& s,
    float u, float v, float px_u, float px_v, bool hi_detail
) {
    const float gx  = u * (float)SQUARED_GRID;
    const float gy  = v * (float)SQUARED_GRID;
    const int   cx  = clamp((int)gx, 0, SQUARED_GRID - 1);
    const int   cy  = clamp((int)gy, 0, SQUARED_GRID - 1);
    const int   cx0 = clamp((int)((u - 0.5f * px_u) * (float)SQUARED_GRID), 0, SQUARED_GRID - 1);
    const int   cx1 = clamp((int)((u + 0.5f * px_u - 1e-5f) * (float)SQUARED_GRID), 0, SQUARED_GRID - 1);
    const int   cy0 = clamp((int)((v - 0.5f * px_v) * (float)SQUARED_GRID), 0, SQUARED_GRID - 1);
    const int   cy1 = clamp((int)((v + 0.5f * px_v - 1e-5f) * (float)SQUARED_GRID), 0, SQUARED_GRID - 1);
    const float fx  = gx - (float)cx;
    const float fy  = gy - (float)cy;

    float3 col = ((cx + cy) & 1) ? float3(0.062f, 0.082f, 0.128f) : float3(0.048f, 0.065f, 0.105f);
    if (cx == 0 || cy == 0 || cx == SQUARED_GRID - 1 || cy == SQUARED_GRID - 1) {
        col += float3(0.015f, 0.020f, 0.032f);
    }
    if (hi_detail && (fx < 0.06f || fy < 0.06f)) {
        col *= 0.75f;
    }
    const bool hit_t = (s.tx >= cx0 && s.tx <= cx1 && s.ty >= cy0 && s.ty <= cy1);
    const bool hit_a = (s.ax >= cx0 && s.ax <= cx1 && s.ay >= cy0 && s.ay <= cy1);
    if (hit_t) col = float3(0.98f, 0.75f, 0.15f);
    if (hit_a) col = (s.ax == s.tx && s.ay == s.ty) ? float3(0.25f, 0.96f, 0.58f) : float3(0.22f, 0.82f, 0.99f);
    return col;
}

static inline float3 lr_render_snake(
    device const SnakeState& s,
    float u, float v, float px_u, float px_v, bool hi_detail
) {
    const float gx  = u * (float)SNAKE_GRID;
    const float gy  = v * (float)SNAKE_GRID;
    const int   cx  = clamp((int)gx, 0, SNAKE_GRID - 1);
    const int   cy  = clamp((int)gy, 0, SNAKE_GRID - 1);
    const int   cx0 = clamp((int)((u - 0.5f * px_u) * (float)SNAKE_GRID), 0, SNAKE_GRID - 1);
    const int   cx1 = clamp((int)((u + 0.5f * px_u - 1e-5f) * (float)SNAKE_GRID), 0, SNAKE_GRID - 1);
    const int   cy0 = clamp((int)((v - 0.5f * px_v) * (float)SNAKE_GRID), 0, SNAKE_GRID - 1);
    const int   cy1 = clamp((int)((v + 0.5f * px_v - 1e-5f) * (float)SNAKE_GRID), 0, SNAKE_GRID - 1);
    const float fx  = gx - (float)cx;
    const float fy  = gy - (float)cy;

    float3 col = ((cx + cy) & 1) ? float3(0.055f, 0.075f, 0.115f) : float3(0.042f, 0.058f, 0.095f);
    uint8_t cell = 0u;
    for (int yy = cy0; yy <= cy1; ++yy) {
        for (int xx = cx0; xx <= cx1; ++xx) {
            cell = max(cell, s.grid[yy * SNAKE_GRID + xx]);
        }
    }
    const bool pad = hi_detail && (fx < 0.08f || fx > 0.92f || fy < 0.08f || fy > 0.92f);
    if (!pad) {
        if (cell == 1u)      col = float3(0.16f, 0.78f, 0.48f);
        else if (cell == 2u) col = float3(0.42f, 0.96f, 0.72f);
        else if (cell == 3u) col = float3(0.98f, 0.30f, 0.38f);
    }
    return col;
}

kernel void mp_live_grid_render(
    device const uint8_t*             states  [[buffer(0)]],
    constant LiveRenderParams&        p       [[buffer(1)]],
    texture2d<float, access::write>   out_tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.tex_w || gid.y >= p.tex_h) return;

    const uint cols = max(1u, p.grid_cols);
    const uint rows = max(1u, p.grid_rows);
    const uint tx   = min(cols - 1u, (gid.x * cols) / p.tex_w);
    const uint ty   = min(rows - 1u, (gid.y * rows) / p.tex_h);

    const uint x0 = (tx * p.tex_w) / cols;
    const uint x1 = max(x0 + 1u, ((tx + 1u) * p.tex_w) / cols);
    const uint y0 = (ty * p.tex_h) / rows;
    const uint y1 = max(y0 + 1u, ((ty + 1u) * p.tex_h) / rows);
    const uint tw = x1 - x0;
    const uint th = y1 - y0;

    // Crisp 1-px dark separator between tiles when zoomed enough for multi-tile borders
    if ((cols > 1u || rows > 1u) && tw >= 12u && th >= 10u) {
        if (gid.x == x0 || gid.y == y0) {
            out_tex.write(float4(0.015f, 0.020f, 0.035f, 1.0f), gid);
            return;
        }
    }

    const uint slot = ty * cols + tx;
    if (p.num_instances == 0u || (p.base_env == 0u && slot >= p.num_instances)) {
        out_tex.write(float4(0.020f, 0.026f, 0.044f, 1.0f), gid);
        return;
    }

    const uint   env_idx   = (p.base_env + slot) % p.num_instances;
    const float  inv_tw    = 1.0f / (float)tw;
    const float  inv_th    = 1.0f / (float)th;
    const float  u         = ((float)(gid.x - x0) + 0.5f) * inv_tw;
    const float  v         = ((float)(gid.y - y0) + 0.5f) * inv_th;
    const bool   hi_detail = (tw >= 48u && th >= 36u);

    float3 rgb = float3(0.04f, 0.05f, 0.08f);
    if (p.env_kind == LIVE_ENV_PUFFER_BREAKOUT) {
        device const LivePufBreakoutState* st = (device const LivePufBreakoutState*)states;
        rgb = lr_render_puffer_breakout(st[env_idx], u, v, inv_tw, inv_th, hi_detail);
    } else if (p.env_kind == LIVE_ENV_DUEL_ARENA) {
        device const LiveDuelState* st = (device const LiveDuelState*)states;
        rgb = lr_render_duel_arena(st[env_idx], u, v, inv_tw, inv_th, hi_detail);
    } else if (p.env_kind == LIVE_ENV_BREAKOUT) {
        device const BreakoutState* st = (device const BreakoutState*)states;
        rgb = lr_render_breakout(st[env_idx], u, v, inv_tw, inv_th, hi_detail);
    } else if (p.env_kind == LIVE_ENV_SQUARED) {
        device const SquaredState* st = (device const SquaredState*)states;
        rgb = lr_render_squared(st[env_idx], u, v, inv_tw, inv_th, hi_detail);
    } else if (p.env_kind == LIVE_ENV_SNAKE) {
        device const SnakeState* st = (device const SnakeState*)states;
        rgb = lr_render_snake(st[env_idx], u, v, inv_tw, inv_th, hi_detail);
    }

    out_tex.write(float4(rgb, 1.0f), gid);
}

// Fallback zero-copy GPU blitter for custom --env-metal plugins defining `mp_env_render` -> `uchar4* rgba`.
kernel void mp_live_blit_rgba(
    device const uchar4*            rgba    [[buffer(0)]],
    constant LiveRenderParams&      p       [[buffer(1)]],
    texture2d<float, access::write> out_tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= p.tex_w || gid.y >= p.tex_h) return;
    const uchar4 c = rgba[gid.y * p.tex_w + gid.x];
    out_tex.write(float4(c) * (1.0f / 255.0f), gid);
}
