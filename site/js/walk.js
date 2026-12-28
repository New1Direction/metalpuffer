// Five steel mannequins walk across the page. The physics, the motors and the policy are the
// repository's own, compiled from wasm/walk.cpp. This file draws them and passes on your shoves.
import {STUDIO, clamp, context, density, mat4, mix, program, smooth} from './metal.js';
import {Soft, lay} from './parts.js';

const WALKERS = 5, BONES = 11, TICK = 0.02, LANE = 1.25, FAR = 20;   // FAR: seconds until one turns blue
const SUN = [-0.40, -0.44, 0.80];

// The world has x forward, y to the walkers' left and z up, in metres.
const BEND = `
uniform vec4 bone[${BONES*3}];
vec3 bend(vec4 x, uvec4 which, vec4 share) {
  vec3 sum = vec3(0.0);
  for (int k = 0; k < 4; ++k) if (share[k] > 0.0) {
    int b = int(which[k])*3;
    sum += share[k]*vec3(dot(bone[b], x), dot(bone[b+1], x), dot(bone[b+2], x));
  }
  return sum;
}`;
const POINT = `
layout(location = 0) in vec3 at;
layout(location = 1) in vec4 normal;    // w: how open it is to the light. Below zero: a dark joint
layout(location = 2) in uvec4 which;
layout(location = 3) in vec4 share;
uniform mat4 view;`;

const VERTEX = `${BEND}${POINT}
out vec3 vAt, vNormal;
out float vOpen, vJoint;
void main() {
  vAt = bend(vec4(at, 1.0), which, share);
  vNormal = bend(vec4(normal.xyz, 0.0), which, share);
  vOpen = abs(normal.w);
  vJoint = normal.w < 0.0 ? 1.0 : 0.0;
  gl_Position = view*vec4(vAt, 1.0);
}`;
const FRAGMENT = `${STUDIO}
in vec3 vAt, vNormal;
in float vOpen, vJoint;
uniform vec3 eye, page, side, out_;     // out_ and side: towards the camera and to its right, level
uniform float dark, heat, down;
out vec4 color;
void main() {
  vec3 n = normalize(vNormal), v = normalize(vAt-eye), r = reflect(v, n);
  float grazing = pow(1.0-clamp(-dot(n, v), 0.0, 1.0), 5.0), open = vOpen*vOpen, sun = clamp(dot(n, normalize(vec3(${SUN}))), 0.0, 1.0);
  // Turn to page directions: right, up, and out of the page.
  vec3 q = vec3(dot(r, side), r.z, dot(r, out_)), m = vec3(dot(n, side), n.z, dot(n, out_));
  vec3 c;
  if (vJoint < 0.5) {
    c = around(q, q, 0.10, dark, page, 0.85);
    c = mix(c, page*(0.55+0.35*open), smoothstep(0.02, -0.16, q.y)*0.85);   // the floor
    c = steel(c, m, grazing, 0.10, dark, heat)*(0.25+0.75*open)+0.20*sun*open*mix(vec3(1.0), temper(heat), 0.7);
    c *= 1.0-0.45*down;
  } else {
    c = vec3(0.018, 0.015, 0.016)*(1.0+sun*2.0)+(0.03+0.25*grazing)*studio(q, 0.4, dark)*open;
  }
  color = vec4(film(c), 1.0);
}`;
// The same figure squashed flat along the sunlight.
const SQUASH = `${BEND}${POINT}
void main() {
  vec3 p = bend(vec4(at, 1.0), which, share);
  const vec3 sun = vec3(${SUN});
  gl_Position = view*vec4(p.xy-sun.xy*max(p.z, 0.0)/sun.z, 0.0, 1.0);
}`;
const FLOOR = `
layout(location = 0) in vec2 at;
uniform mat4 view, model;
out vec2 vAt;
void main() { vec4 p = model*vec4(at, 0.0, 1.0); vAt = p.xy; gl_Position = view*p; }`;
const LINES = `
in vec2 vAt;
uniform vec3 ink;
uniform vec2 middle;
out vec4 color;
void main() {
  vec2 blur = max(fwidth(vAt), 1e-4);
  float lane = vAt.y/${LANE.toFixed(2)}+0.5, edge = abs(lane-round(lane))*${LANE.toFixed(2)};
  float a = (1.0-smoothstep(0.022, 0.022+1.5*blur.y, edge))*step(-0.4, round(lane))*step(round(lane), ${WALKERS}.4)*min(1.0, 0.05/blur.y);
  // A tick every metre along the near edge, and a longer one every five, so that you can see them get on.
  float out_ = -${(LANE/2).toFixed(3)}-vAt.y, five = abs(vAt.x/5.0-round(vAt.x/5.0))*5.0, one = abs(vAt.x-round(vAt.x));
  float tick = max((1.0-smoothstep(0.014, 0.014+1.5*blur.x, one))*step(out_, 0.16), (1.0-smoothstep(0.026, 0.026+1.5*blur.x, five))*step(out_, 0.42))*step(0.0, out_);
  float fade = smoothstep(9.5, 3.0, abs(vAt.x-middle.x))*smoothstep(12.0, 5.0, vAt.y)*smoothstep(0.0, 90.0, gl_FragCoord.y);
  color = vec4(ink, 1.0)*max(a, tick)*fade*0.85;
}`;

export class Walk {
  constructor(root, {still}) {
    Object.assign(this, {root, still, on: true, clock: 0, owed: 0, camera: 0, speed: 0, seed: 11, policy: root.querySelector('#policy')});
    this.canvas = root.querySelector('#track');
    this.times = root.querySelector('#times');
    this.walkers = Array.from({length: WALKERS}, () => ({shift: 0, heat: 0, down: 0, tag: this.times.appendChild(document.createElement('span'))}));
    this.ready = this.load();
  }
  async load() {
    const get = async file => { const r = await fetch('engine/'+file); if (!r.ok) throw new Error(`${file}: ${r.status}`); return r.arrayBuffer(); };
    const [code, net, figure] = await Promise.all(['walk.wasm', 'walk.mpw', 'mannequin.bin'].map(get));
    this.body = (await WebAssembly.instantiate(code, {})).instance.exports;
    if (!this.body.init(WALKERS)) throw new Error('The solver did not start');
    new Uint8Array(this.body.memory.buffer).set(new Uint8Array(net), this.body.staging());
    if (!this.body.load(net.byteLength)) throw new Error('The policy did not load');

    const gl = this.gl = context(this.canvas), head = new DataView(figure), points = head.getUint32(4, true);
    this.corners = head.getUint32(8, true);
    this.programs = {body: program(gl, VERTEX, FRAGMENT), squash: program(gl, SQUASH, 'out vec4 color; void main() { color = vec4(0, 0, 0, 1); }'), lines: program(gl, FLOOR, LINES)};
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(figure, 12, points*28), gl.STATIC_DRAW);
    for (const i of [0, 1, 2, 3]) gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.vertexAttribPointer(1, 4, gl.SHORT, true, 28, 12);
    gl.vertexAttribIPointer(2, 4, gl.UNSIGNED_BYTE, 28, 20);
    gl.vertexAttribPointer(3, 4, gl.UNSIGNED_BYTE, true, 28, 24);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint8Array(figure, 12+points*28, this.corners*2), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.soft = new Soft(gl, 0.014);        // metres to a dot
    this.square = this.soft.square;
    this.bones = new Float32Array(BONES*12);
    // Set them off one after another, and start watching once they are all in their stride.
    this.walkers.forEach((w, i) => this.begin(i));
    for (let i = 0; i < 420; ++i) { this.tick(); if (i%70 === 0 && i && i/70 < WALKERS) this.begin([0, 3, 1, 4, 2][i/70]); }
    this.layout();
    this.policy.addEventListener('click', () => {
      this.on = !this.on;
      this.policy.setAttribute('aria-checked', this.on);
    });
    this.canvas.addEventListener('pointerdown', e => this.shove(e));
    this.canvas.addEventListener('keydown', e => {   // Space or Enter shoves the next one along
      if (e.key !== ' ' && e.key !== 'Enter') return;
      e.preventDefault();
      this.turn = ((this.turn ?? -1)+1)%WALKERS;
      const s = this.spots?.[this.turn];
      if (s) this.push(this.turn, this.turn%2 ? 1 : -1, 0.5);
    });
  }
  begin(i) {
    this.body.begin(i, this.seed++);
    this.walkers[i].shift = this.camera+0.55;     // it loses this much ground while it gets going
  }
  x(i) { return this.walkers[i].shift+this.body.x(i); }

  layout() {
    const {canvas} = this, w = canvas.clientWidth, h = canvas.clientHeight, dpr = density(w, h, 2.6e6);
    canvas.width = Math.round(w*dpr);
    canvas.height = Math.round(h*dpr);
    Object.assign(this, {wide: w, tall: h, page: getComputedStyle(this.root).backgroundColor.match(/[\d.]+/g).slice(0, 3).map(v => (v/255)**2.2)});
    if (this.still) this.draw();
  }
  tick() {
    const {body, walkers} = this;
    body.tick(this.on ? 1 : 0);
    this.clock += TICK;
    let sum = 0, up = 0;
    walkers.forEach((w, i) => {
      if (body.rested(i)) this.begin(i);
      if (!body.down(i)) { sum += this.x(i); ++up; }
      w.down += ((body.down(i) ? 1 : 0)-w.down)*0.12;
      w.heat += (smooth(FAR*0.6, FAR, body.up(i))*(body.down(i) ? 0 : 1)-w.heat)*0.06;
    });
    // Follow whoever is on their feet.
    const want = up ? (sum/up-this.camera)*1.6 : 0;
    this.speed += (want-this.speed)*0.05;
    this.camera += this.speed*TICK;
  }
  frame(dt) {
    if (this.still && this.on && this.moved === undefined) { this.draw(); return; }
    this.owed = Math.min(this.owed+dt, 0.1);
    while (this.owed >= TICK) { this.tick(); this.owed -= TICK; }
    this.draw();
  }
  // Push the walker under the pointer, away from the side that was touched. Higher up is harder.
  shove(e) {
    const r = this.canvas.getBoundingClientRect(), x = e.clientX-r.left, y = e.clientY-r.top;
    let best = -1, near = 90;
    this.spots?.forEach((s, i) => { const d = Math.abs(x-s.x)+Math.max(0, s.top-y, y-s.low); if (d < near) { near = d; best = i; } });
    if (best < 0) return;
    const s = this.spots[best];
    this.push(best, x < s.x ? 1 : -1, 0.34+0.30*clamp((s.low-y)/(s.low-s.top)));
  }
  // `hard` is the speed it adds to the whole body, in metres a second.
  push(i, way, hard) {
    this.moved = true;
    if (!this.body.down(i)) this.body.shove(i, this.side[0]*way*hard, this.side[1]*way*hard, 0);
  }

  draw() {
    const {gl, canvas, body, wide, tall, camera: at, page, programs} = this, narrow = wide < 700, blend = this.owed/TICK;
    const sway = this.still ? 0 : Math.sin(this.clock*0.21);
    const eye = narrow ? [at+4.7+0.3*sway, -4.9, 1.6] : [at+4.1+0.45*sway, -5.1+0.2*sway, 1.55], look = narrow ? [at+0.42, 1.9, 0.80] : [at-0.35, 1.75, 0.80];
    const lens = narrow ? 0.72 : clamp(0.50*Math.max(1, 1.75*tall/wide), 0.42, 0.8);
    const view = mat4.times(mat4.perspective(lens, wide/tall, 0.3, 60), mat4.look(eye, look, [0, 0, 1]));
    const flat = [eye[0]-look[0], eye[1]-look[1], 0], long = Math.hypot(...flat), out = flat.map(v => v/long);
    this.side = [-out[1], out[0], 0];
    const place = (i, m) => {     // bones between the last two ticks, moved to this walker's lane
      const now = new Float32Array(body.memory.buffer, body.bones(i, 0), BONES*12), last = new Float32Array(body.memory.buffer, body.bones(i, 1), BONES*12);
      for (let k = 0; k < now.length; ++k) m[k] = mix(last[k], now[k], blend);
      for (let b = 0; b < BONES; ++b) { m[b*12+3] += this.walkers[i].shift+(i-2)*0.42; m[b*12+7] += i*LANE; }
      return m;
    };
    this.soft.take({x: at-5.2, y: -1.4, w: 10.4, h: 8.6}, 0.075, fit => {
      gl.useProgram(programs.squash.id);
      gl.uniformMatrix4fv(programs.squash.at.view, false, fit);
      gl.bindVertexArray(this.vao);
      for (let i = 0; i < WALKERS; ++i) {
        gl.uniform4fv(programs.squash.at.bone, place(i, this.bones));
        gl.drawElements(gl.TRIANGLES, this.corners, gl.UNSIGNED_SHORT, 0);
      }
    });
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(programs.lines.id);
    gl.uniformMatrix4fv(programs.lines.at.view, false, view);
    gl.uniformMatrix4fv(programs.lines.at.model, false, lay(at-14, -2.4, 0, 28, 16));
    gl.uniform3f(programs.lines.at.ink, 1.0, 0.89, 0.74);
    gl.uniform2f(programs.lines.at.middle, at, 0);
    gl.bindVertexArray(this.square.vao);
    gl.drawElements(gl.TRIANGLES, 6, this.square.type, 0);
    this.soft.draw(view, 0, 0, 0.52);

    gl.enable(gl.DEPTH_TEST);
    const {id, at: u} = programs.body;
    gl.useProgram(id);
    gl.uniformMatrix4fv(u.view, false, view);
    gl.uniform3fv(u.eye, eye);
    gl.uniform3fv(u.page, page);
    gl.uniform3fv(u.side, this.side);
    gl.uniform3fv(u.out_, out);
    gl.uniform1f(u.dark, 0.30);
    gl.bindVertexArray(this.vao);
    const screen = (x, y, z) => { const w = view[3]*x+view[7]*y+view[11]*z+view[15]; return [(0.5+0.5*(view[0]*x+view[4]*y+view[8]*z+view[12])/w)*wide, (0.5-0.5*(view[1]*x+view[5]*y+view[9]*z+view[13])/w)*tall]; };
    this.spots = this.walkers.map((w, i) => {
      const m = place(i, this.bones);
      gl.uniform4fv(u.bone, m);
      gl.uniform1f(u.heat, w.heat*0.9);
      gl.uniform1f(u.down, w.down);
      gl.drawElements(gl.TRIANGLES, this.corners, gl.UNSIGNED_SHORT, 0);
      // Over the head, which is 0.84 m above the hips when it stands straight.
      const hip = [m[3], m[7], m[11]], up = [m[2], m[6], m[10]], head = hip.map((v, k) => v+up[k]*0.86);
      const [x, top] = screen(head[0], head[1], Math.max(head[2], 0.25)+0.16), [, low] = screen(hip[0], hip[1], 0), seconds = body.up(i);
      w.tag.textContent = `${seconds < 10 ? seconds.toFixed(1) : Math.floor(seconds)} s`;
      w.tag.className = seconds >= FAR ? 'far' : '';
      w.tag.style.transform = `translate(${x.toFixed(1)}px, ${top.toFixed(1)}px) translate(-50%, -100%)`;
      w.tag.style.opacity = 1-0.45*w.down;
      return {x, top, low};
    });
    gl.disable(gl.DEPTH_TEST);
  }
}
