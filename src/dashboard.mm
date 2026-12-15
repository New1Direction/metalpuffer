#include "metal_ctx.hpp"
#include "replay_inspector.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace mp {

namespace {

static const char* kDashboardHtml = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>metalpuffer — Apple Silicon Metal RL Engine</title>
<style>
  :root { --bg: #0b0f14; --card: #131922; --border: #232d3b; --fg: #e6edf3; --muted: #8b949e; --cyan: #38bdf8; --green: #4ade80; --amber: #fbbf24; --pink: #f472b6; --purple: #a78bfa; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--fg); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; padding: 16px; }
  .hdr { display: flex; justify-content: space-between; align-items: center; padding: 12px 16px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 14px; }
  .title { font-size: 18px; font-weight: 700; color: var(--cyan); letter-spacing: 0.5px; }
  .meta { font-size: 12px; color: var(--muted); }
  .grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-bottom: 14px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; }
  .kpi .val { font-size: 20px; font-weight: 700; margin-top: 4px; color: var(--fg); }
  .kpi.cyan .val { color: var(--cyan); }
  .kpi.green .val { color: var(--green); }
  .kpi.amber .val { color: var(--amber); }
  .main { display: grid; grid-template-columns: 2fr 1fr; gap: 14px; }
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .panel h3 { font-size: 12px; color: var(--muted); margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.6px; }
  canvas { width: 100%; display: block; border-radius: 6px; background: #090d12; }
  .bar-wrap { height: 14px; background: #090d12; border-radius: 6px; overflow: hidden; display: flex; margin-top: 8px; }
  .bar-seg { height: 100%; }
  .legend { display: flex; gap: 14px; font-size: 11px; color: var(--muted); margin-top: 8px; flex-wrap: wrap; }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
  .stats-tbl { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
  .stats-tbl td { padding: 4px 0; border-bottom: 1px solid #1b222c; }
  .stats-tbl td:last-child { text-align: right; color: var(--cyan); }
</style>
</head>
<body>
<div class="hdr">
  <div><span class="title">METALPUFFER</span> <span class="meta" id="hdrMeta">connecting...</span></div>
  <div class="meta" id="hdrProg">0 / 0 steps</div>
</div>
<div class="grid">
  <div class="kpi cyan"><div class="lbl">Total SPS</div><div class="val" id="kSps">0</div></div>
  <div class="kpi"><div class="lbl">Rollout SPS</div><div class="val" id="kRSps">0</div></div>
  <div class="kpi"><div class="lbl">Train SPS</div><div class="val" id="kTSps">0</div></div>
  <div class="kpi green"><div class="lbl">Ep Return</div><div class="val" id="kRet">0.00</div></div>
  <div class="kpi"><div class="lbl">Ep Length</div><div class="val" id="kLen">0.0</div></div>
  <div class="kpi amber"><div class="lbl">Approx KL</div><div class="val" id="kKl">0.000</div></div>
</div>
<div class="main">
  <div>
    <div class="charts">
      <div class="panel"><h3>Episode Return</h3><canvas id="cRet" width="460" height="190"></canvas></div>
      <div class="panel"><h3>Total Throughput (SPS)</h3><canvas id="cSps" width="460" height="190"></canvas></div>
      <div class="panel"><h3>Policy &amp; Value Loss</h3><canvas id="cLoss" width="460" height="180"></canvas></div>
      <div class="panel"><h3>Entropy &amp; Grad Norm</h3><canvas id="cEnt" width="460" height="180"></canvas></div>
    </div>
    <div class="panel" style="margin-top:14px;">
      <h3>Iteration Latency Breakdown (ms)</h3>
      <div class="bar-wrap">
        <div class="bar-seg" id="bRoll" style="background:#38bdf8;width:25%"></div>
        <div class="bar-seg" id="bGae" style="background:#a78bfa;width:5%"></div>
        <div class="bar-seg" id="bTrain" style="background:#4ade80;width:65%"></div>
        <div class="bar-seg" id="bSync" style="background:#fbbf24;width:5%"></div>
      </div>
      <div class="legend" id="barLegend">rollout: 0ms | gae: 0ms | train: 0ms | sync: 0ms</div>
    </div>
  </div>
  <div class="panel">
    <h3 id="envTitle">Env 0 Live View</h3>
    <canvas id="cEnv" width="360" height="360"></canvas>
    <table class="stats-tbl">
      <tr><td>Policy Loss</td><td id="sPg">0</td></tr>
      <tr><td>Value Loss</td><td id="sVf">0</td></tr>
      <tr><td>Entropy</td><td id="sEnt">0</td></tr>
      <tr><td>Clipfrac</td><td id="sCf">0</td></tr>
      <tr><td>Grad Norm</td><td id="sGn">0</td></tr>
      <tr><td>Learning Rate</td><td id="sLr">0</td></tr>
      <tr><td>Completed Episodes</td><td id="sEp">0</td></tr>
      <tr id="rowElo" style="display:none"><td>Self-Play Elo</td><td id="sElo">1000</td></tr>
      <tr id="rowDiff" style="display:none"><td>Curriculum Difficulty</td><td id="sDiff">0.00</td></tr>
      <tr id="rowPols" style="display:none"><td>Policies / Critic</td><td id="sPols">1</td></tr>
      <tbody id="sCustom"></tbody>
    </table>
  </div>
</div>
<script>
const H = { ret: [], sps: [], pg: [], vf: [], ent: [], gn: [] };
function pushH(arr, v) { arr.push(v); if (arr.length > 240) arr.shift(); }
function fmtNum(n) {
  if (n >= 1e6) return (n/1e6).toFixed(2) + 'M';
  if (n >= 1e3) return (n/1e3).toFixed(1) + 'K';
  return n.toFixed(0);
}
function drawChart(id, series) {
  const c = document.getElementById(id), ctx = c.getContext('2d');
  const W = c.width, Ht = c.height, pad = 28;
  ctx.clearRect(0, 0, W, Ht);
  let mn = Infinity, mx = -Infinity;
  series.forEach(s => s.data.forEach(v => { if (v < mn) mn = v; if (v > mx) mx = v; }));
  if (!isFinite(mn)) return;
  if (mx - mn < 1e-6) { mn -= 0.5; mx += 0.5; }
  ctx.strokeStyle = '#1b2430'; ctx.lineWidth = 1;
  for (let i = 0; i <= 3; i++) {
    const y = pad + (Ht - 2*pad) * i / 3;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - 8, y); ctx.stroke();
  }
  ctx.fillStyle = '#8b949e'; ctx.font = '10px monospace';
  ctx.fillText(mx.toFixed(2), 4, pad + 3);
  ctx.fillText(mn.toFixed(2), 4, Ht - pad + 3);
  series.forEach(s => {
    if (s.data.length < 2) return;
    ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath();
    s.data.forEach((v, i) => {
      const x = pad + (W - pad - 8) * i / (s.data.length - 1);
      const y = Ht - pad - (Ht - 2*pad) * (v - mn) / (mx - mn);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}
let _offCanvas = null, _offCtx = null;
function drawRgbaFrame(ctx, W, Ht, fw, fh, b64) {
  if (!_offCanvas || _offCanvas.width !== fw || _offCanvas.height !== fh) {
    _offCanvas = document.createElement('canvas');
    _offCanvas.width = fw; _offCanvas.height = fh;
    _offCtx = _offCanvas.getContext('2d');
  }
  const bin = atob(b64);
  const img = _offCtx.createImageData(fw, fh);
  const d = img.data;
  const n = Math.min(bin.length, d.length);
  for (let i = 0; i < n; i++) d[i] = bin.charCodeAt(i);
  _offCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(_offCanvas, 0, 0, W, Ht);
}
function drawEnv(e) {
  const c = document.getElementById('cEnv'), ctx = c.getContext('2d');
  const W = c.width, Ht = c.height;
  ctx.clearRect(0, 0, W, Ht);
  if (e.frame_b64 && e.frame_w && e.frame_h) {
    drawRgbaFrame(ctx, W, Ht, e.frame_w, e.frame_h, e.frame_b64);
    return;
  }
  if (e.name === 'squared') {
    const g = 11, cs = W / g;
    ctx.strokeStyle = '#1b2430';
    for (let i = 0; i <= g; i++) {
      ctx.beginPath(); ctx.moveTo(i*cs, 0); ctx.lineTo(i*cs, Ht); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i*cs); ctx.lineTo(W, i*cs); ctx.stroke();
    }
    ctx.fillStyle = '#4ade80'; ctx.fillRect(e.tx*cs+4, e.ty*cs+4, cs-8, cs-8);
    ctx.fillStyle = '#38bdf8'; ctx.beginPath();
    ctx.arc((e.ax+0.5)*cs, (e.ay+0.5)*cs, cs*0.34, 0, Math.PI*2); ctx.fill();
  } else if (e.name === 'snake') {
    const g = 12, cs = W / g;
    ctx.strokeStyle = '#141c26';
    for (let y = 0; y < g; y++) for (let x = 0; x < g; x++) {
      const v = e.grid[y*g + x];
      if (v === 1) { ctx.fillStyle = '#22c55e'; ctx.fillRect(x*cs+2, y*cs+2, cs-4, cs-4); }
      else if (v === 2) { ctx.fillStyle = '#38bdf8'; ctx.fillRect(x*cs+1, y*cs+1, cs-2, cs-2); }
      else if (v === 3) { ctx.fillStyle = '#f43f5e'; ctx.beginPath(); ctx.arc((x+0.5)*cs, (y+0.5)*cs, cs*0.35, 0, Math.PI*2); ctx.fill(); }
      ctx.strokeRect(x*cs, y*cs, cs, cs);
    }
  } else if (e.name === 'breakout') {
    const colors = ['#f43f5e', '#fb923c', '#facc15', '#4ade80'];
    for (let r = 0; r < 4; r++) for (let col = 0; col < 8; col++) {
      if (!e.bricks[r*8 + col]) continue;
      ctx.fillStyle = colors[r];
      ctx.fillRect((0.04 + col*0.115)*W + 2, (0.08 + r*0.07)*Ht + 2, 0.115*W - 4, 0.07*Ht - 4);
    }
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect((e.px - 0.10)*W, 0.92*Ht, 0.20*W, 0.028*Ht);
    ctx.fillStyle = '#ffffff';
    ctx.beginPath(); ctx.arc(e.bx*W, e.by*Ht, 0.015*W, 0, Math.PI*2); ctx.fill();
  } else {
    ctx.fillStyle = '#131922'; ctx.fillRect(20, Ht/2 - 44, W - 40, 88);
    ctx.strokeStyle = '#232d3b'; ctx.strokeRect(20, Ht/2 - 44, W - 40, 88);
    ctx.fillStyle = '#38bdf8'; ctx.font = 'bold 16px monospace'; ctx.textAlign = 'center';
    ctx.fillText('PLUGIN ENV: ' + (e.label || e.name), W/2, Ht/2 - 8);
    ctx.fillStyle = '#8b949e'; ctx.font = '12px monospace';
    ctx.fillText('Live PPO + Rollout Telemetry Active', W/2, Ht/2 + 20);
    ctx.textAlign = 'left';
  }
}
const es = new EventSource('/events');
es.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  document.getElementById('hdrMeta').textContent =
    `${d.device} | ${d.backend} | env=${d.env} | envs=${d.num_envs} | H=${d.hidden} | params=${fmtNum(d.params)} | UMA=${d.uma_mb.toFixed(1)}MB`;
  document.getElementById('hdrProg').textContent =
    `${fmtNum(d.steps)} / ${fmtNum(d.target_steps)} steps (${d.elapsed.toFixed(1)}s)`;
  document.getElementById('kSps').textContent  = fmtNum(d.sps);
  document.getElementById('kRSps').textContent = fmtNum(d.rsps);
  document.getElementById('kTSps').textContent = fmtNum(d.tsps);
  document.getElementById('kRet').textContent  = d.ep_ret.toFixed(3);
  document.getElementById('kLen').textContent  = d.ep_len.toFixed(1);
  document.getElementById('kKl').textContent   = d.kl.toFixed(4);
  document.getElementById('sPg').textContent   = d.pg.toFixed(4);
  document.getElementById('sVf').textContent   = d.vf.toFixed(4);
  document.getElementById('sEnt').textContent  = d.ent.toFixed(4);
  document.getElementById('sCf').textContent   = d.cf.toFixed(4);
  document.getElementById('sGn').textContent   = d.gn.toFixed(3);
  document.getElementById('sLr').textContent   = d.lr.toExponential(2);
  document.getElementById('sEp').textContent   = d.episodes;
  if (d.self_play) {
    document.getElementById('rowElo').style.display = '';
    document.getElementById('sElo').textContent = `${d.elo.toFixed(0)} (pool=${d.sp_pool}, vs=#${d.sp_opp})`;
  }
  if (d.curr) {
    document.getElementById('rowDiff').style.display = '';
    document.getElementById('sDiff').textContent = `${(d.diff * 100).toFixed(0)}% (${d.diff.toFixed(2)})`;
  }
  if (d.num_pols > 1 || d.ctde) {
    document.getElementById('rowPols').style.display = '';
    document.getElementById('sPols').textContent = `${d.num_pols}x${d.ctde ? ' + CTDE' : ''}`;
  }
  if (d.custom && d.custom.length) {
    document.getElementById('sCustom').innerHTML = d.custom.map(c =>
      `<tr><td>${c.name}</td><td>${c.val.toFixed(3)}</td></tr>`).join('');
  }
  document.getElementById('envTitle').textContent = `Env 0 Live View (${d.env})`;
  const tot = Math.max(0.01, d.r_ms + d.g_ms + d.t_ms + d.s_ms);
  document.getElementById('bRoll').style.width  = (100*d.r_ms/tot).toFixed(1) + '%';
  document.getElementById('bGae').style.width   = (100*d.g_ms/tot).toFixed(1) + '%';
  document.getElementById('bTrain').style.width = (100*d.t_ms/tot).toFixed(1) + '%';
  document.getElementById('bSync').style.width  = (100*d.s_ms/tot).toFixed(1) + '%';
  document.getElementById('barLegend').innerHTML =
    `<span><i class="dot" style="background:#38bdf8"></i>rollout ${d.r_ms.toFixed(2)}ms</span>` +
    `<span><i class="dot" style="background:#a78bfa"></i>gae ${d.g_ms.toFixed(2)}ms</span>` +
    `<span><i class="dot" style="background:#4ade80"></i>train ${d.t_ms.toFixed(2)}ms</span>` +
    `<span><i class="dot" style="background:#fbbf24"></i>sync ${d.s_ms.toFixed(2)}ms</span>`;
  pushH(H.ret, d.ep_ret); pushH(H.sps, d.sps);
  pushH(H.pg, d.pg); pushH(H.vf, d.vf);
  pushH(H.ent, d.ent); pushH(H.gn, d.gn);
  drawChart('cRet',  [{data: H.ret, color: '#4ade80'}]);
  drawChart('cSps',  [{data: H.sps, color: '#38bdf8'}]);
  drawChart('cLoss', [{data: H.pg, color: '#f472b6'}, {data: H.vf, color: '#fbbf24'}]);
  drawChart('cEnt',  [{data: H.ent, color: '#a78bfa'}, {data: H.gn, color: '#38bdf8'}]);
  if (d.env0) drawEnv(d.env0);
};
</script>
</body>
</html>
)HTML";

struct DashImpl {
    std::mutex  mu;
    std::string latest_json;
    uint64_t    json_seq = 0;
    std::thread server_thread;
    double      last_tui_sec = 0.0;
    bool        tui_drawn_once = false;
};

static inline double dash_now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static std::string build_snapshot_json(const RuntimeMetrics& m, const Env0Snapshot& e0) {
    std::ostringstream os;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "{\"device\":\"%s\",\"backend\":\"%s\",\"env\":\"%s\",\"num_envs\":%u,\"hidden\":%u,"
        "\"params\":%zu,\"uma_mb\":%.2f,\"steps\":%llu,\"target_steps\":%llu,\"elapsed\":%.3f,"
        "\"sps\":%.1f,\"rsps\":%.1f,\"tsps\":%.1f,\"r_ms\":%.3f,\"g_ms\":%.3f,\"t_ms\":%.3f,\"s_ms\":%.3f,"
        "\"ep_ret\":%.4f,\"ep_len\":%.2f,\"episodes\":%llu,\"pg\":%.5f,\"vf\":%.5f,\"ent\":%.5f,"
        "\"kl\":%.5f,\"cf\":%.5f,\"gn\":%.4f,\"lr\":%.6g,"
        "\"self_play\":%s,\"elo\":%.1f,\"sp_pool\":%u,\"sp_opp\":%d,"
        "\"curr\":%s,\"diff\":%.3f,\"num_pols\":%u,\"ctde\":%s,\"custom\":[",
        m.device_name.c_str(), m.backend_name.c_str(), m.env_name.c_str(),
        m.num_envs, m.hidden_size, m.total_params, m.uma_mb,
        static_cast<unsigned long long>(m.total_steps),
        static_cast<unsigned long long>(m.target_steps),
        m.elapsed_sec, m.total_sps, m.rollout_sps, m.train_sps,
        m.rollout_ms, m.gae_ms, m.train_ms, m.sync_ms,
        m.ep_return, m.ep_length, static_cast<unsigned long long>(m.total_episodes),
        m.policy_loss, m.value_loss, m.entropy, m.approx_kl, m.clipfrac, m.grad_norm, m.lr,
        m.self_play_active ? "true" : "false", m.elo, m.sp_pool_count, m.sp_opp_id,
        m.curriculum_active ? "true" : "false", m.difficulty, m.num_policies,
        m.has_critic_obs ? "true" : "false");
    os << buf;
    for (uint32_t c = 0; c < m.num_custom_metrics; ++c) {
        if (c > 0) os << ',';
        std::snprintf(buf, sizeof(buf), "{\"name\":\"%s\",\"val\":%.4f}",
                      m.custom_metric_names[c].c_str(), m.custom_metric_vals[c]);
        os << buf;
    }
    os << "],\"env0\":";
    if (e0.env == EnvType::Squared) {
        std::snprintf(buf, sizeof(buf),
            "{\"name\":\"squared\",\"ax\":%d,\"ay\":%d,\"tx\":%d,\"ty\":%d}}",
            e0.sq.ax, e0.sq.ay, e0.sq.tx, e0.sq.ty);
        os << buf;
    } else if (e0.env == EnvType::Snake) {
        os << "{\"name\":\"snake\",\"grid\":[";
        for (int i = 0; i < SNAKE_CELLS; ++i) {
            if (i > 0) os << ',';
            os << static_cast<unsigned>(e0.sn.grid[i]);
        }
        os << "]}}";
    } else if (e0.env == EnvType::Breakout) {
        std::snprintf(buf, sizeof(buf),
            "{\"name\":\"breakout\",\"px\":%.4f,\"bx\":%.4f,\"by\":%.4f,\"bricks\":[",
            e0.br.paddle_x, e0.br.ball_x, e0.br.ball_y);
        os << buf;
        for (int i = 0; i < BREAKOUT_BRICKS; ++i) {
            if (i > 0) os << ',';
            os << static_cast<unsigned>(e0.br.bricks[i]);
        }
        os << "]}}";
    } else if (e0.has_rgba && e0.rgba_w > 0u && e0.rgba_h > 0u && !e0.rgba.empty()) {
        std::string b64 = mp_base64_encode(e0.rgba.data(), e0.rgba.size());
        std::snprintf(buf, sizeof(buf),
            "{\"name\":\"plugin\",\"label\":\"%s\",\"frame_w\":%u,\"frame_h\":%u,\"frame_b64\":\"",
            e0.plugin_name.empty() ? "custom" : e0.plugin_name.c_str(),
            e0.rgba_w, e0.rgba_h);
        os << buf << b64 << "\"}}";
    } else {
        std::snprintf(buf, sizeof(buf),
            "{\"name\":\"plugin\",\"label\":\"%s\"}}",
            e0.plugin_name.empty() ? "custom" : e0.plugin_name.c_str());
        os << buf;
    }
    return os.str();
}

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static void run_http_server(Dashboard* d, DashImpl* impl) {
    struct Client {
        int      fd;
        uint64_t last_seq;
    };
    std::vector<Client> sse_clients;
    double last_push = 0.0;

    while (!d->stop_flag.load(std::memory_order_relaxed)) {
        struct pollfd pfd{};
        pfd.fd = d->server_fd;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, 80);
        if (rc > 0 && (pfd.revents & POLLIN)) {
            int cfd = ::accept(d->server_fd, nullptr, nullptr);
            if (cfd >= 0) {
                char req[1024];
                ssize_t n = ::recv(cfd, req, sizeof(req) - 1, 0);
                if (n > 0) {
                    req[n] = '\0';
                    if (std::strncmp(req, "GET /events", 11) == 0) {
                        const char* hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\n"
                            "Connection: keep-alive\r\n"
                            "Access-Control-Allow-Origin: *\r\n\r\n";
                        if (send_all(cfd, hdr, std::strlen(hdr))) {
                            int fl = ::fcntl(cfd, F_GETFL, 0);
                            ::fcntl(cfd, F_SETFL, fl | O_NONBLOCK);
                            sse_clients.push_back({cfd, 0});
                        } else {
                            ::close(cfd);
                        }
                    } else {
                        size_t body_len = std::strlen(kDashboardHtml);
                        char hdr[256];
                        int hlen = std::snprintf(hdr, sizeof(hdr),
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/html; charset=utf-8\r\n"
                            "Content-Length: %zu\r\n"
                            "Connection: close\r\n\r\n", body_len);
                        send_all(cfd, hdr, static_cast<size_t>(hlen));
                        send_all(cfd, kDashboardHtml, body_len);
                        ::close(cfd);
                    }
                } else {
                    ::close(cfd);
                }
            }
        }

        double now = dash_now_sec();
        if (!sse_clients.empty() && (now - last_push) >= 0.25) {
            std::string snap;
            uint64_t seq = 0;
            {
                std::lock_guard<std::mutex> lk(impl->mu);
                snap = impl->latest_json;
                seq  = impl->json_seq;
            }
            if (!snap.empty()) {
                std::string frame = "data: " + snap + "\n\n";
                for (size_t i = 0; i < sse_clients.size(); ) {
                    if (sse_clients[i].last_seq == seq) {
                        ++i;
                        continue;
                    }
                    if (!send_all(sse_clients[i].fd, frame.data(), frame.size())) {
                        ::close(sse_clients[i].fd);
                        sse_clients.erase(sse_clients.begin() + static_cast<ptrdiff_t>(i));
                    } else {
                        sse_clients[i].last_seq = seq;
                        ++i;
                    }
                }
            }
            last_push = now;
        }
    }

    for (auto& c : sse_clients) ::close(c.fd);
}

static void render_ansi_tui(const RuntimeMetrics& m, bool first_frame, uint32_t web_port) {
    if (first_frame) {
        std::printf("\033[2J");
    }
    std::printf("\033[H");
    double pct = (m.target_steps > 0)
        ? std::min(100.0, 100.0 * static_cast<double>(m.total_steps) / static_cast<double>(m.target_steps))
        : 0.0;
    int filled = static_cast<int>(pct / 2.5);
    char bar[41];
    for (int i = 0; i < 40; ++i) bar[i] = (i < filled) ? '#' : '-';
    bar[40] = '\0';

    std::printf("==============================================================================\n");
    std::printf("  METALPUFFER  |  %-20s  |  env: %-8s  |  backend: %-9s\n",
                m.device_name.c_str(), m.env_name.c_str(), m.backend_name.c_str());
    std::printf("  envs: %-6u |  hidden: %-4u |  params: %-9zu |  UMA: %6.1f MB\n",
                m.num_envs, m.hidden_size, m.total_params, m.uma_mb);
    if (web_port > 0) {
        std::printf("  web dashboard: http://127.0.0.1:%u/\n", web_port);
    }
    std::printf("------------------------------------------------------------------------------\n");
    std::printf("  Progress: [%s] %5.1f%%  (%llu / %llu)\n",
                bar, pct,
                static_cast<unsigned long long>(m.total_steps),
                static_cast<unsigned long long>(m.target_steps));
    std::printf("  Throughput: Total %10.0f SPS | Rollout %10.0f SPS | Train %10.0f SPS\n",
                m.total_sps, m.rollout_sps, m.train_sps);
    std::printf("  Latency:    rollout=%6.2fms | gae=%5.2fms | train=%6.2fms | sync=%5.2fms\n",
                m.rollout_ms, m.gae_ms, m.train_ms, m.sync_ms);
    std::printf("------------------------------------------------------------------------------\n");
    std::printf("  ep_return:  %8.3f  |  ep_length:   %7.1f  |  episodes: %9llu\n",
                m.ep_return, m.ep_length, static_cast<unsigned long long>(m.total_episodes));
    std::printf("  policy_loss:%8.4f  |  value_loss:  %7.4f  |  entropy:  %9.4f\n",
                m.policy_loss, m.value_loss, m.entropy);
    std::printf("  approx_kl:  %8.5f  |  clipfrac:    %7.4f  |  grad_norm:%9.3f | lr=%.2e\n",
                m.approx_kl, m.clipfrac, m.grad_norm, m.lr);
    if (m.num_custom_metrics > 0u || m.self_play_active || m.curriculum_active || m.num_policies > 1u || m.has_critic_obs) {
        std::printf("  ");
        if (m.self_play_active) {
            std::printf("elo: %.0f (pool=%u vs=#%d)  ", m.elo, m.sp_pool_count, m.sp_opp_id);
        }
        if (m.curriculum_active) {
            std::printf("diff: %.2f  ", m.difficulty);
        }
        if (m.num_policies > 1u) {
            std::printf("pols: %u  ", m.num_policies);
        }
        if (m.has_critic_obs) {
            std::printf("[CTDE]  ");
        }
        for (uint32_t c = 0; c < m.num_custom_metrics; ++c) {
            std::printf("%s: %.3f  ", m.custom_metric_names[c].c_str(), m.custom_metric_vals[c]);
        }
        std::printf("\033[K\n");
    }
    std::printf("==============================================================================\033[K\n");
    std::fflush(stdout);
}

static void render_log_line(const RuntimeMetrics& m) {
    std::printf("[%5u/%5u] steps=%8llu | sps=%9.0f (r=%.2f g=%.2f t=%.2f s=%.2f ms) | "
                "ret=%7.3f len=%5.1f | pg=%7.4f vf=%7.4f ent=%.3f kl=%.4f cf=%.3f gn=%.2f lr=%.1e",
                m.iteration, m.total_iterations,
                static_cast<unsigned long long>(m.total_steps),
                m.total_sps, m.rollout_ms, m.gae_ms, m.train_ms, m.sync_ms,
                m.ep_return, m.ep_length,
                m.policy_loss, m.value_loss, m.entropy, m.approx_kl, m.clipfrac, m.grad_norm, m.lr);
    if (m.self_play_active) {
        std::printf(" | elo=%.0f(p=%u,#%d)", m.elo, m.sp_pool_count, m.sp_opp_id);
    }
    if (m.curriculum_active) {
        std::printf(" | diff=%.2f", m.difficulty);
    }
    if (m.num_policies > 1u) {
        std::printf(" | pols=%u", m.num_policies);
    }
    if (m.has_critic_obs) {
        std::printf(" | CTDE");
    }
    if (m.dist_active) {
        std::printf(" | r%u/%u csps=%.0f(%.2fms)", m.dist_rank, m.dist_world, m.cluster_sps, m.dist_sync_ms);
        if (m.dist_is_pbt) std::printf(" exp=%llu", static_cast<unsigned long long>(m.dist_exploits));
    }
    for (uint32_t c = 0; c < m.num_custom_metrics; ++c) {
        std::printf(" | %s=%.3f", m.custom_metric_names[c].c_str(), m.custom_metric_vals[c]);
    }
    std::printf("\n");
    std::fflush(stdout);
}

} // namespace

void Dashboard::start(const EngineConfig& cfg) {
    quiet = cfg.quiet;
    web_port = cfg.web_port;
    use_ansi = !cfg.quiet && !cfg.no_tui && (::isatty(STDOUT_FILENO) != 0);
    auto* di = new DashImpl();
    impl = di;
    stop_flag.store(false);

    if (web_port > 0) {
        ::signal(SIGPIPE, SIG_IGN);
        server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd >= 0) {
            int opt = 1;
            ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
            struct sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
            addr.sin_port = htons(static_cast<uint16_t>(web_port));
            if (::bind(server_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0 &&
                ::listen(server_fd, 16) == 0) {
                di->server_thread = std::thread(run_http_server, this, di);
                if (!quiet) {
                    std::printf("[metalpuffer] Live web dashboard listening at http://127.0.0.1:%u/\n", web_port);
                }
            } else {
                std::fprintf(stderr, "[metalpuffer] WARNING: Could not bind web dashboard port %u\n", web_port);
                ::close(server_fd);
                server_fd = -1;
            }
        }
    }
}

void Dashboard::update(const RuntimeMetrics& m, const Env0Snapshot& env0, bool force_render) {
    if (!impl) return;
    auto* di = reinterpret_cast<DashImpl*>(impl);
    const double now = dash_now_sec();
    const double interval = use_ansi ? 0.25 : 0.50;
    const bool due = force_render || !di->tui_drawn_once || ((now - di->last_tui_sec) >= interval);
    if (!due) return;

    if (server_fd >= 0) {
        std::string js = build_snapshot_json(m, env0);
        std::lock_guard<std::mutex> lk(di->mu);
        di->latest_json = std::move(js);
        di->json_seq += 1ULL;
    }

    if (!quiet) {
        if (use_ansi) {
            render_ansi_tui(m, !di->tui_drawn_once, web_port);
        } else {
            render_log_line(m);
        }
    }
    di->tui_drawn_once = true;
    di->last_tui_sec = now;
}

void Dashboard::stop() {
    if (!impl) return;
    stop_flag.store(true);
    auto* di = reinterpret_cast<DashImpl*>(impl);
    if (di->server_thread.joinable()) {
        di->server_thread.join();
    }
    if (server_fd >= 0) {
        ::close(server_fd);
        server_fd = -1;
    }
    delete di;
    impl = nullptr;
}

Dashboard::~Dashboard() {
    stop();
}

} // namespace mp
