#pragma once
#include "metal_ctx.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mp {

inline std::string mp_base64_encode(const uint8_t* data, size_t len) {
    static const char* kTbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (size_t i = 0; i < len; i += 3u) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16u;
        if (i + 1u < len) v |= static_cast<uint32_t>(data[i + 1u]) << 8u;
        if (i + 2u < len) v |= static_cast<uint32_t>(data[i + 2u]);
        out.push_back(kTbl[(v >> 18u) & 63u]);
        out.push_back(kTbl[(v >> 12u) & 63u]);
        out.push_back((i + 1u < len) ? kTbl[(v >> 6u) & 63u] : '=');
        out.push_back((i + 2u < len) ? kTbl[v & 63u] : '=');
    }
    return out;
}

inline void mp_rgba_fill(uint8_t* rgba, uint32_t W, uint32_t H, uint8_t r, uint8_t g, uint8_t b) {
    for (uint32_t i = 0; i < W * H; ++i) {
        rgba[i * 4u + 0u] = r; rgba[i * 4u + 1u] = g; rgba[i * 4u + 2u] = b; rgba[i * 4u + 3u] = 255u;
    }
}

inline void mp_rgba_rect(uint8_t* rgba, uint32_t W, uint32_t H, int x0, int y0, int x1, int y1,
                         uint8_t r, uint8_t g, uint8_t b) {
    x0 = std::max(0, x0); y0 = std::max(0, y0);
    x1 = std::min<int>(static_cast<int>(W), x1); y1 = std::min<int>(static_cast<int>(H), y1);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            size_t i = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 4u;
            rgba[i + 0u] = r; rgba[i + 1u] = g; rgba[i + 2u] = b; rgba[i + 3u] = 255u;
        }
    }
}

inline void render_builtin_rgba(const Env0Snapshot& s, uint8_t* rgba, uint32_t W, uint32_t H) {
    mp_rgba_fill(rgba, W, H, 15, 23, 42);
    if (s.env == EnvType::Squared) {
        int cw = static_cast<int>(W) / SQUARED_GRID;
        int ch = static_cast<int>(H) / SQUARED_GRID;
        int ox = (static_cast<int>(W) - cw * SQUARED_GRID) / 2;
        int oy = (static_cast<int>(H) - ch * SQUARED_GRID) / 2;
        for (int y = 0; y < SQUARED_GRID; ++y) {
            for (int x = 0; x < SQUARED_GRID; ++x) {
                mp_rgba_rect(rgba, W, H, ox + x * cw + 1, oy + y * ch + 1, ox + (x + 1) * cw, oy + (y + 1) * ch, 30, 41, 59);
            }
        }
        mp_rgba_rect(rgba, W, H, ox + s.sq.tx * cw, oy + s.sq.ty * ch,
                     ox + (s.sq.tx + 1) * cw, oy + (s.sq.ty + 1) * ch, 244, 63, 94);
        mp_rgba_rect(rgba, W, H, ox + s.sq.ax * cw, oy + s.sq.ay * ch,
                     ox + (s.sq.ax + 1) * cw, oy + (s.sq.ay + 1) * ch, 56, 189, 248);
    } else if (s.env == EnvType::Snake) {
        int cw = static_cast<int>(W) / SNAKE_GRID;
        int ch = static_cast<int>(H) / SNAKE_GRID;
        int ox = (static_cast<int>(W) - cw * SNAKE_GRID) / 2;
        int oy = (static_cast<int>(H) - ch * SNAKE_GRID) / 2;
        for (int y = 0; y < SNAKE_GRID; ++y)
            for (int x = 0; x < SNAKE_GRID; ++x)
                mp_rgba_rect(rgba, W, H, ox + x * cw + 1, oy + y * ch + 1, ox + (x + 1) * cw, oy + (y + 1) * ch, 22, 31, 48);
        mp_rgba_rect(rgba, W, H, ox + s.sn.food_x * cw, oy + s.sn.food_y * ch,
                     ox + (s.sn.food_x + 1) * cw, oy + (s.sn.food_y + 1) * ch, 244, 63, 94);
        uint16_t len = std::min<uint16_t>(s.sn.length, SNAKE_CELLS);
        for (uint16_t k = 0; k < len; ++k) {
            uint16_t idx = (s.sn.head_idx + SNAKE_CELLS - k) % SNAKE_CELLS;
            int cx = static_cast<int>(s.sn.body_x[idx]);
            int cy = static_cast<int>(s.sn.body_y[idx]);
            uint8_t r = (k == 0) ? 56 : 52, g = (k == 0) ? 189 : 211, b = (k == 0) ? 248 : 153;
            mp_rgba_rect(rgba, W, H, ox + cx * cw, oy + cy * ch, ox + (cx + 1) * cw, oy + (cy + 1) * ch, r, g, b);
        }
    } else if (s.env == EnvType::Breakout) {
        const uint8_t pal[4][3] = {{244, 63, 94}, {251, 146, 60}, {250, 204, 21}, {52, 211, 153}};
        for (int r = 0; r < BREAKOUT_ROWS; ++r) {
            for (int c = 0; c < BREAKOUT_COLS; ++c) {
                if (!s.br.bricks[r * BREAKOUT_COLS + c]) continue;
                int x0 = c * static_cast<int>(W) / BREAKOUT_COLS + 1;
                int x1 = (c + 1) * static_cast<int>(W) / BREAKOUT_COLS - 1;
                int y0 = 4 + r * 5;
                mp_rgba_rect(rgba, W, H, x0, y0, x1, y0 + 4, pal[r][0], pal[r][1], pal[r][2]);
            }
        }
        int px = static_cast<int>(s.br.paddle_x * static_cast<float>(W));
        mp_rgba_rect(rgba, W, H, px - 6, static_cast<int>(H) - 6, px + 6, static_cast<int>(H) - 3, 56, 189, 248);
        int bx = static_cast<int>(s.br.ball_x * static_cast<float>(W));
        int by = static_cast<int>(s.br.ball_y * static_cast<float>(H));
        mp_rgba_rect(rgba, W, H, bx - 1, by - 1, bx + 2, by + 2, 248, 250, 252);
    }
}

struct ReplayStep {
    float                reward = 0.0f;
    float                value  = 0.0f;
    float                h_norm = 0.0f;
    std::vector<float>   actions;
    std::vector<uint8_t> mask;
    std::vector<uint8_t> rgba;
};

struct ReplayEpisode {
    float                   total_return = 0.0f;
    std::vector<ReplayStep> steps;
};

inline bool write_replay_inspector(
    const std::string& path,
    const std::string& env_name,
    const ActionSpec& act_spec,
    uint32_t frame_w,
    uint32_t frame_h,
    float difficulty,
    const ReplayEpisode& best_ep,
    const ReplayEpisode& worst_ep
) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open '%s' for replay export\n", path.c_str());
        return false;
    }

    auto emit_ep_json = [&](const ReplayEpisode& ep) {
        std::fprintf(f, "{\"total_return\":%.5f,\"length\":%zu,\"steps\":[", ep.total_return, ep.steps.size());
        for (size_t i = 0; i < ep.steps.size(); ++i) {
            const auto& st = ep.steps[i];
            if (i > 0) std::fputc(',', f);
            std::fprintf(f, "{\"r\":%.5f,\"v\":%.5f,\"hn\":%.4f,\"a\":[", st.reward, st.value, st.h_norm);
            for (size_t k = 0; k < st.actions.size(); ++k) {
                if (k > 0) std::fputc(',', f);
                if (mp_is_continuous(act_spec.action_type)) std::fprintf(f, "%.4f", st.actions[k]);
                else std::fprintf(f, "%d", static_cast<int>(st.actions[k]));
            }
            std::fprintf(f, "],\"m\":[");
            for (size_t k = 0; k < st.mask.size(); ++k) {
                if (k > 0) std::fputc(',', f);
                std::fprintf(f, "%u", static_cast<unsigned>(st.mask[k]));
            }
            std::string b64 = st.rgba.empty() ? std::string() : mp_base64_encode(st.rgba.data(), st.rgba.size());
            std::fprintf(f, "],\"f\":\"%s\"}", b64.c_str());
        }
        std::fprintf(f, "]}");
    };

    const bool is_json = (path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0);
    if (is_json) {
        std::fprintf(f, "{\"env\":\"%s\",\"action_space\":\"%s\",\"w\":%u,\"h\":%u,\"difficulty\":%.3f,\"best\":",
                     env_name.c_str(), act_spec.describe().c_str(), frame_w, frame_h, difficulty);
        emit_ep_json(best_ep);
        std::fprintf(f, ",\"worst\":");
        emit_ep_json(worst_ep);
        std::fprintf(f, "}\n");
        std::fclose(f);
        return true;
    }

    // Self-contained zero-dependency HTML5 Replay Inspector
    std::fputs(
R"HTML(<!doctype html>
<html><head><meta charset="utf-8"><title>metalpuffer Replay Inspector</title>
<style>
body{background:#0b1020;color:#e2e8f0;font-family:-apple-system,system-ui,monospace;margin:20px}
h1{color:#38bdf8;font-size:20px;margin:0 0 8px}
.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0;background:#131b31;padding:10px 14px;border-radius:10px;border:1px solid #1e293b}
button{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:6px 12px;cursor:pointer;font-family:inherit}
button.active{background:#0284c7;border-color:#38bdf8;color:#fff}
.grid{display:grid;grid-template-columns:360px 1fr;gap:16px}
.card{background:#131b31;border:1px solid #1e293b;border-radius:10px;padding:14px}
canvas{background:#090d1a;border-radius:6px;image-rendering:pixelated;width:100%}
.kv{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px;font-size:13px}
.kv div{background:#0f172a;padding:8px;border-radius:6px}
.lbl{color:#94a3b8;font-size:11px;display:block}
.val{color:#38bdf8;font-size:16px;font-weight:700}
input[type=range]{flex:1;min-width:200px}
</style></head><body>
<h1>metalpuffer Replay Inspector — <span id="meta"></span></h1>
<div class="bar">
  <button id="btnBest" class="active">Best Episode</button>
  <button id="btnWorst">Worst Episode</button>
  <button id="btnPlay">Play</button>
  <button id="btnPrev">&lt;</button>
  <button id="btnNext">&gt;</button>
  <input id="scrub" type="range" min="0" max="0" value="0"/>
  <span id="stepLbl">0 / 0</span>
</div>
<div class="grid">
  <div class="card">
    <canvas id="frameCv" width="320" height="320"></canvas>
    <div class="kv">
      <div><span class="lbl">REWARD</span><span class="val" id="kvR">-</span></div>
      <div><span class="lbl">CRITIC V(s)</span><span class="val" id="kvV">-</span></div>
      <div><span class="lbl">MINGRU ||h||</span><span class="val" id="kvH">-</span></div>
      <div style="grid-column:span 3"><span class="lbl">ACTION &amp; LEGAL MASK</span><span class="val" id="kvA" style="font-size:13px">-</span></div>
    </div>
  </div>
  <div class="card">
    <div style="color:#94a3b8;font-size:12px;margin-bottom:6px">Critic Value V(s) (cyan) &amp; Cumulative Return (green)</div>
    <canvas id="valCv" width="760" height="170"></canvas>
    <div style="color:#94a3b8;font-size:12px;margin:10px 0 6px">MinGRU Hidden-State Norm ||h|| (amber) &amp; Step Reward (rose)</div>
    <canvas id="hCv" width="760" height="170"></canvas>
  </div>
</div>
<script>
const DATA = )HTML", f);

    std::fprintf(f, "{\"env\":\"%s\",\"action_space\":\"%s\",\"w\":%u,\"h\":%u,\"difficulty\":%.3f,\"best\":",
                 env_name.c_str(), act_spec.describe().c_str(), frame_w, frame_h, difficulty);
    emit_ep_json(best_ep);
    std::fputs(",\"worst\":", f);
    emit_ep_json(worst_ep);
    std::fputs("};\n", f);

    std::fputs(
R"HTML(
document.getElementById('meta').textContent = `${DATA.env} | ${DATA.action_space} | diff=${DATA.difficulty.toFixed(2)} | best=${DATA.best.total_return.toFixed(3)} | worst=${DATA.worst.total_return.toFixed(3)}`;
let curKey = 'best', idx = 0, playing = false, timer = null;
const scrub = document.getElementById('scrub');
const fcv = document.getElementById('frameCv'), fctx = fcv.getContext('2d');
const offCv = document.createElement('canvas'); offCv.width = DATA.w; offCv.height = DATA.h;
const offCtx = offCv.getContext('2d');

function drawChart(cvId, s1, c1, s2, c2, curIdx) {
  const cv = document.getElementById(cvId), ctx = cv.getContext('2d');
  ctx.fillStyle = '#090d1a'; ctx.fillRect(0, 0, cv.width, cv.height);
  const n = s1.length; if (n < 1) return;
  const plot = (arr, col) => {
    let mn = Math.min(...arr), mx = Math.max(...arr);
    if (mx - mn < 1e-6) { mn -= 1; mx += 1; }
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = (i / Math.max(1, n - 1)) * (cv.width - 16) + 8;
      const y = cv.height - 12 - ((arr[i] - mn) / (mx - mn)) * (cv.height - 24);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plot(s1, c1); plot(s2, c2);
  const cx = (curIdx / Math.max(1, n - 1)) * (cv.width - 16) + 8;
  ctx.strokeStyle = '#ffffff88'; ctx.lineWidth = 1; ctx.beginPath();
  ctx.moveTo(cx, 0); ctx.lineTo(cx, cv.height); ctx.stroke();
}

function render() {
  const ep = DATA[curKey];
  if (!ep || !ep.steps.length) return;
  idx = Math.max(0, Math.min(idx, ep.steps.length - 1));
  scrub.max = Math.max(0, ep.steps.length - 1);
  scrub.value = idx;
  document.getElementById('stepLbl').textContent = `${idx + 1} / ${ep.steps.length} (ret=${ep.total_return.toFixed(3)})`;
  const st = ep.steps[idx];
  document.getElementById('kvR').textContent = st.r.toFixed(4);
  document.getElementById('kvV').textContent = st.v.toFixed(4);
  document.getElementById('kvH').textContent = st.hn.toFixed(3);
  document.getElementById('kvA').textContent = `a=[${st.a.join(', ')}]` + (st.m.length ? ` | mask=[${st.m.join('')}]` : '');
  if (st.f) {
    const bin = atob(st.f);
    const img = offCtx.createImageData(DATA.w, DATA.h);
    for (let i = 0; i < img.data.length && i < bin.length; i++) img.data[i] = bin.charCodeAt(i);
    offCtx.putImageData(img, 0, 0);
    fctx.imageSmoothingEnabled = false;
    fctx.drawImage(offCv, 0, 0, fcv.width, fcv.height);
  }
  const vs = ep.steps.map(s => s.v), hs = ep.steps.map(s => s.hn), rs = ep.steps.map(s => s.r);
  const cum = []; let acc = 0; for (const r of rs) { acc += r; cum.push(acc); }
  drawChart('valCv', vs, '#38bdf8', cum, '#34d399', idx);
  drawChart('hCv', hs, '#fbbf24', rs, '#f43f5e', idx);
}

function setEp(k) {
  curKey = k; idx = 0;
  document.getElementById('btnBest').className = k === 'best' ? 'active' : '';
  document.getElementById('btnWorst').className = k === 'worst' ? 'active' : '';
  render();
}
document.getElementById('btnBest').onclick = () => setEp('best');
document.getElementById('btnWorst').onclick = () => setEp('worst');
document.getElementById('btnPrev').onclick = () => { idx--; render(); };
document.getElementById('btnNext').onclick = () => { idx++; render(); };
scrub.oninput = (e) => { idx = parseInt(e.target.value, 10); render(); };
document.getElementById('btnPlay').onclick = () => {
  playing = !playing;
  document.getElementById('btnPlay').textContent = playing ? 'Pause' : 'Play';
  if (playing) timer = setInterval(() => { idx = (idx + 1) % DATA[curKey].steps.length; render(); }, 90);
  else clearInterval(timer);
};
render();
</script></body></html>
)HTML", f);
    std::fclose(f);
    return true;
}

} // namespace mp
