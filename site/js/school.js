// 512 policies learning, drawn as 512 steel fish. The learning runs in workers (train-worker.js) and is
// real: every fish is as puffed up as its own policy's score. Nothing here is recorded. The score is the
// exact average over all games the policy could play, which 144 positions make cheap to work out.
import {FISH, STUDIO, TAU, clamp, context, density, fishMesh, mat4, mix, program, smooth} from './metal.js';
import {Board, Curve} from './board.js';

const MANY = 512, ROLLOUT = 1024, BEST = 0.961;   // the shortest way to the goal takes 11 steps, which scores 0.961
const PACE = 6.5;        // rollouts a second. Faster than this and there is nothing to watch
const ENOUGH = 128;      // rollouts, then stop and let the computer rest
const EACH = 11;         // numbers that the graphics card gets for each fish
const RACK = -0.42;      // which way they look while they wait on the rack

const VERTEX = `${FISH}
layout(location = 0) in vec4 key;
layout(location = 1) in vec4 where;    // place and size
layout(location = 2) in vec4 state;    // puff, heat, yaw, pitch
layout(location = 3) in vec3 extra;    // time of the swim, light, and how far it has left the rack
uniform mat4 view;
out vec3 vKey, vAt;
flat out int vPart, vSpike;
flat out vec4 vPose;
flat out vec2 vTurn, vLook;            // yaw and pitch, then heat and light
void main() {
  vPart = int(key.w)%8;
  vSpike = int(key.w)/8;
  vKey = key.xyz;
  float lively = 0.12+0.30*extra.z;
  vPose = vec4(state.x, sin(extra.x)*lively, sin(extra.x*0.62)*0.2, 0.0);
  vLook = vec2(state.y, extra.y);
  vec3 p = fishPoint(vPart, key.xyz, vSpike, vPose)*where.w;
  float cy = cos(state.z), sy = sin(state.z), cp = cos(state.w), sp = sin(state.w);
  vTurn = state.zw;
  p.xy = mat2(cp, sp, -sp, cp)*p.xy;
  p.xz = mat2(cy, -sy, sy, cy)*p.xz;
  vAt = p+where.xyz;
  gl_Position = view*vec4(vAt, 1.0);
}`;

const FRAGMENT = `${FISH}${STUDIO}
in vec3 vKey, vAt;
flat in int vPart, vSpike;
flat in vec4 vPose;
flat in vec2 vTurn, vLook;
uniform vec3 eye, page;
uniform vec2 fog;
out vec4 color;
void main() {
  vec3 n = fishNormal(vPart, vKey, vSpike, vPose);
  float cy = cos(vTurn.x), sy = sin(vTurn.x), cp = cos(vTurn.y), sp = sin(vTurn.y);
  n.xy = mat2(cp, sp, -sp, cp)*n.xy;
  n.xz = mat2(cy, -sy, sy, cy)*n.xz;
  vec3 v = normalize(vAt-eye), r = reflect(v, n);
  float grazing = pow(1.0-clamp(-dot(n, v), 0.0, 1.0), 5.0);
  vec3 c;
  if (vPart >= 4) {
    c = vec3(0.004)+0.05*studio(r, 0.05, 1.0)+1.6*smoothstep(0.93, 0.96, dot(n, normalize(vec3(0.30, 0.52, 1.0))));
  } else {
    // Seen this small, a black studio hides them. Give the steel a brighter room.
    float dark = 0.50;
    c = steel(around(r, r, 0.07, dark, page+0.05, 1.0), n, grazing, 0.07, dark, vLook.x);
    if (vPart == 0) {
      float line = belly(normalize(vKey));
      c *= 1.0-0.5*exp(-pow(line/0.03, 2.0))*smoothstep(0.0, 0.3, vPose.x);
    }
    c *= 1.15+0.9*vLook.y;
  }
  float deep = smoothstep(fog.x, fog.y, distance(vAt, eye));
  color = vec4(film(mix(c, page, deep*0.86)), 1.0);
}`;

export class School {
  constructor(root, {still}) {
    this.root = root;
    this.still = still;
    this.canvas = root.querySelector('#school');
    this.out = Object.fromEntries(['decisions', 'score', 'won', 'which', 'said', 'again'].map(id => [id, root.querySelector('#'+id)]));
    this.board = new Board(root.querySelector('#board'), {still});
    this.curve = new Curve(root.querySelector('#curve'), ENOUGH*ROLLOUT);
    const gl = this.gl = context(this.canvas, {alpha: false});
    this.program = program(gl, VERTEX, FRAGMENT);
    const {vertices, indices} = fishMesh(innerWidth < 700 ? 8 : 11);
    this.corners = indices.length;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
    this.data = new Float32Array(MANY*EACH);
    this.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.data.byteLength, gl.DYNAMIC_DRAW);
    for (const [i, size] of [[0, 4], [1, 4], [2, 3]]) {
      gl.enableVertexAttribArray(1+i);
      gl.vertexAttribPointer(1+i, size, gl.FLOAT, false, EACH*4, i*16);
      gl.vertexAttribDivisor(1+i, 1);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    // Each fish has a slot on the rack, and an orbit for when it has learned to swim.
    let seed = 7;
    const random = () => { seed = Math.imul(seed^seed>>>15, 0x2c1b3c6d)+0x9e3779b9|0; return ((seed^seed>>>13)>>>0)/4294967296; };
    this.fish = Array.from({length: MANY}, () => {
      const lane = random();
      return {score: 0, wins: 0, puff: 0.02, vp: 0, heat: 0, free: 0, delay: random()*0.9, turn: random()*TAU, pace: mix(0.20, 0.34, 1-lane),
        lane, high: (random()+random()+random())/1.5-1, swim: random()*TAU, x: 0, y: 0, z: 0, yaw: RACK, pitch: 0};
    });
    this.chosen = 0;
    this.time = 0;
    this.rollouts = 0;
    this.layout();
    this.canvas.addEventListener('pointermove', e => { if (e.pointerType !== 'touch') this.hover(e); });
    this.canvas.addEventListener('pointerleave', () => { this.over = null; });
    this.canvas.addEventListener('click', e => { const i = this.at(e); if (i >= 0) this.choose(i); });
    this.canvas.addEventListener('keydown', e => {
      const step = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -this.cols, ArrowDown: this.cols}[e.key];
      if (!step) return;
      e.preventDefault();
      this.choose((this.chosen+step+MANY)%MANY);
    });
    this.out.again.addEventListener('click', () => this.start());
  }

  layout() {
    const {canvas} = this, w = canvas.clientWidth, h = canvas.clientHeight, dpr = density(w, h, 2.8e6);
    canvas.width = Math.round(w*dpr);
    canvas.height = Math.round(h*dpr);
    this.cols = w < 700 ? 16 : 32;
    this.rows = MANY/this.cols;
    this.page = getComputedStyle(this.root).backgroundColor.match(/[\d.]+/g).slice(0, 3).map(v => (v/255)**2.2);
    // World units are one rack slot across.
    this.lens = 0.62;
    const aspect = w/h, slotTall = 0.92, wantW = this.cols*(w < 700 ? 1.05 : 1.055), wantH = this.rows*slotTall*1.06;
    this.far = Math.max(wantW/aspect, wantH)/2/Math.tan(this.lens/2);
    this.eye = [0, 0, this.far];
    this.view = mat4.times(mat4.perspective(this.lens, aspect, this.far*0.08, this.far*3), mat4.look([0, 0, this.far], [0, 0, 0]));
    this.board.layout();
    this.curve.draw();
  }

  async start() {
    this.running = false;       // until every worker has been told to begin
    this.rollouts = 0;
    this.owed = 0;
    this.curve.clear();
    this.seed = (this.seed ?? 17001-MANY)+MANY;       // the demo's first seed, then the next 512
    this.module ??= WebAssembly.compileStreaming(fetch('engine/train.wasm')).catch(async () => WebAssembly.compile(await (await fetch('engine/train.wasm')).arrayBuffer()));
    if (!this.workers) {
      const n = clamp(Math.floor((navigator.hardwareConcurrency || 4)/2), 1, 4);
      this.workers = Array.from({length: n}, (_, i) => {
        const w = new Worker(new URL('train-worker.js', import.meta.url));
        w.first = Math.round(MANY*i/n);
        w.count = Math.round(MANY*(i+1)/n)-w.first;
        w.onmessage = ({data}) => this.hear(data);
        w.onerror = e => { this.running = false; this.out.said.textContent = 'Training stopped: '+e.message; };
        return w;
      });
    }
    const module = await this.module;
    this.waiting = this.workers.length;
    for (const f of this.fish) { f.free = 0; f.learned = 0; }
    for (const w of this.workers) w.postMessage({kind: 'start', module, first: w.first, count: w.count, seed: this.seed});
    this.running = true;
  }
  hear(data) {
    if (data.kind === 'game') {
      if (data.policy === this.chosen) this.show(data.trail);
      return;
    }
    data.score.forEach((s, i) => { const f = this.fish[data.first+i]; f.score = s; f.wins = data.wins[i]; });
    this.decisions = data.decisions;
    if (--this.waiting) return;
    const mean = key => this.fish.reduce((sum, f) => sum+f[key], 0)/MANY, score = mean('score');
    this.out.decisions.textContent = this.decisions.toLocaleString('en');
    this.out.score.textContent = score.toFixed(2);
    this.out.won.textContent = `${Math.floor(mean('wins')*100+0.05)}%`;
    if (this.decisions) this.curve.add(this.decisions, score, Float32Array.from(this.fish, f => f.score), this.chosen);
    this.ask();
    if (this.rollouts >= ENOUGH) this.running = false;
  }
  ask() {
    const w = this.workers?.find(k => this.chosen >= k.first && this.chosen < k.first+k.count);
    if (w && this.decisions) w.postMessage({kind: 'game', policy: this.chosen});
  }
  show(trail) {
    if (trail.length < 2 || (this.board.busy && this.showing === this.chosen)) return;
    this.showing = this.chosen;
    const steps = trail.length-1, last = trail[trail.length-1] >> 2, won = last === 35;
    this.board.play(trail);
    this.out.said.textContent = won ? `Reached the goal in ${steps} steps.` : `Ran out of time after ${steps} steps.`;
  }
  choose(i) {
    this.chosen = i;
    this.out.which.textContent = i;
    this.board.busy = false;
    this.curve.pick(i);
    this.ask();
  }

  // Which fish is under the pointer.
  at(e) {
    const r = this.canvas.getBoundingClientRect(), x = (e.clientX-r.left)/r.width*2-1, y = 1-(e.clientY-r.top)/r.height*2, m = this.view;
    let best = -1, near = 0.0045;
    this.fish.forEach((f, i) => {
      const w = m[3]*f.x+m[7]*f.y+m[11]*f.z+m[15], px = (m[0]*f.x+m[4]*f.y+m[8]*f.z+m[12])/w, py = (m[1]*f.x+m[5]*f.y+m[9]*f.z+m[13])/w;
      const d = (px-x)**2+((py-y)*r.height/r.width)**2;
      if (d < near) { near = d; best = i; }
    });
    return best;
  }
  hover(e) {
    this.over = this.at(e);
    this.canvas.style.cursor = this.over >= 0 ? 'pointer' : '';
  }

  frame(dt) {
    this.time += dt;
    if (this.running && !this.waiting) {
      this.owed = Math.min(this.owed+dt*PACE, 3);
      const n = Math.min(Math.floor(this.owed), ENOUGH-this.rollouts);
      if (n > 0) {
        this.owed -= n;
        this.rollouts += n;
        this.waiting = this.workers.length;
        for (const w of this.workers) w.postMessage({kind: 'train', rollouts: n});
      }
    }
    const {cols, rows, data, still} = this, narrow = cols < 20, t = this.time;
    this.fish.forEach((f, i) => {
      // From the score to a shape. A policy that has not started to learn scores about 0.08.
      const good = clamp((f.score-0.05)/(BEST-0.05)), want = 0.03+0.97*good**1.15, k = Math.min(dt, 0.04);
      f.vp += (70*(want-f.puff)-9*f.vp)*k;
      f.puff += f.vp*k;
      f.heat += (good-f.heat)*Math.min(1, dt*4);
      // Once it plays well it leaves the rack and joins the others.
      if (good > 0.93) f.learned = (f.learned || 0)+dt;
      else if (good < 0.7) f.learned = 0;
      const out = !still && f.learned > 0.5+f.delay*2.2 ? 1 : 0;
      f.free += (out-f.free)*Math.min(1, dt*(out ? 0.95 : 2.2));
      const e = smooth(0, 1, f.free);
      const col = i%cols, row = Math.floor(i/cols);
      const rx = col-(cols-1)/2, ry = ((rows-1)/2-row)*0.92+(still ? 0 : Math.sin(t*1.3+f.turn)*0.03);
      f.turn += dt*f.pace*(0.4+0.6*e);
      // A slow ring of fish around the middle, wider than it is deep.
      const wideR = (narrow ? 5.2 : 11.5)+f.lane*(narrow ? 3.2 : 5.2), deepR = 5+f.lane*5.5, c = Math.cos(f.turn), s = Math.sin(f.turn);
      const ox = wideR*c, oz = deepR*s+1.2, oy = f.high*(narrow ? 9.5 : 5.4)*(1-0.25*f.lane)+Math.sin(t*0.6+f.swim)*0.35+c*0.8;
      const py = f.y;
      f.x = mix(rx, ox, e);
      f.y = mix(ry, oy, e)+Math.sin(e*Math.PI)*1.6;
      f.z = oz*e;
      // On the rack they all look the same way. Out of it they look where they are going, by the shorter turn.
      const turn = Math.atan2(-deepR*c, -wideR*s)-RACK;
      f.yaw = RACK+Math.atan2(Math.sin(turn), Math.cos(turn))*smooth(0.05, 0.6, f.free);
      const climb = dt > 0 && out ? clamp((f.y-py)/dt*0.12, -0.5, 0.5) : 0;
      f.pitch += (climb-f.pitch)*Math.min(1, dt*3);
      f.swim += dt*(2.2+7*f.puff*(0.4+e));
      const lit = i === this.chosen ? 0.55 : i === this.over ? 0.35 : 0, size = (narrow ? 0.36 : 0.375)*(1+0.18*e)*(i === this.chosen ? 1.28 : 1);
      data.set([f.x, f.y, f.z+(i === this.chosen ? 0.8*(1-e) : 0), size, Math.max(f.puff, 0), f.heat, f.yaw, f.pitch, still ? 0 : f.swim, lit, e], i*EACH);
    });
    this.board.frame(dt);
    this.draw();
  }
  draw() {
    const {gl, canvas, page, program: {id, at}} = this;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(...page.map(v => v**(1/2.2)), 1);
    gl.enable(gl.DEPTH_TEST);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.useProgram(id);
    gl.uniformMatrix4fv(at.view, false, this.view);
    gl.uniform3fv(at.eye, this.eye);
    gl.uniform3fv(at.page, page);
    gl.uniform2f(at.fog, this.far*1.02, this.far*1.55);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.data);
    gl.drawElementsInstanced(gl.TRIANGLES, this.corners, gl.UNSIGNED_SHORT, 0, MANY);
  }
}
