// Everything the three scenes share: a little WebGL2 plumbing, the studio that the steel reflects, and
// the pufferfish itself. The fish is a formula, not a model file. `puff` takes it from a flat sheet of
// steel (0) to a full ball (1), and every pixel works out its own surface direction, so reflections
// stay clean at any size.

export const TAU = Math.PI*2;
export const clamp = (x, lo = 0, hi = 1) => x < lo ? lo : x > hi ? hi : x;
export const mix = (a, b, t) => a+(b-a)*t;
export const smooth = (a, b, x) => { const t = clamp((x-a)/(b-a)); return t*t*(3-2*t); };

// ---- WebGL ----

// How many canvas dots to draw for each CSS pixel, for a canvas of w by h and at most `most` dots.
// main.js lowers the quality when a computer cannot keep up.
export const screen = {quality: 1};
export const density = (w, h, most) => screen.quality*Math.min(devicePixelRatio || 1, 2, Math.sqrt(most/w/h));

export function context(canvas, options = {}) {
  const gl = canvas.getContext('webgl2', {alpha: true, antialias: true, premultipliedAlpha: true, powerPreference: 'high-performance', ...options});
  if (!gl) throw new Error('This browser has no WebGL2');
  return gl;
}

export function program(gl, vertex, fragment) {
  const make = (type, source) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, `#version 300 es\nprecision highp float;\nprecision highp int;\n${source}`);
    gl.compileShader(s);
    return s;
  };
  const p = gl.createProgram(), v = make(gl.VERTEX_SHADER, vertex), f = make(gl.FRAGMENT_SHADER, fragment);
  gl.attachShader(p, v);
  gl.attachShader(p, f);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS))
    throw new Error([gl.getProgramInfoLog(p), gl.getShaderInfoLog(v), gl.getShaderInfoLog(f)].filter(Boolean).join('\n'));
  const at = {};
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; ++i) {
    const {name} = gl.getActiveUniform(p, i);
    at[name.replace('[0]', '')] = gl.getUniformLocation(p, name);
  }
  return {id: p, at};
}

// One interleaved buffer. layout: [[location, size, type, normalized, integer], ...]
export function mesh(gl, vertices, indices, layout) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
  const width = {[gl.FLOAT]: 4, [gl.SHORT]: 2, [gl.UNSIGNED_SHORT]: 2, [gl.BYTE]: 1, [gl.UNSIGNED_BYTE]: 1};
  const stride = layout.reduce((n, [, size, type = gl.FLOAT]) => n+size*width[type], 0);
  let offset = 0;
  for (const [location, size, type = gl.FLOAT, normalized = false, integer = false] of layout) {
    gl.enableVertexAttribArray(location);
    if (integer) gl.vertexAttribIPointer(location, size, type, stride, offset);
    else gl.vertexAttribPointer(location, size, type, normalized, stride, offset);
    offset += size*width[type];
  }
  const order = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, order);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  const type = indices instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT;
  return {vao, count: indices.length, type};
}

// ---- Matrices, column first ----

export const mat4 = {
  identity: () => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  times(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; ++c) for (let r = 0; r < 4; ++r)
      o[c*4+r] = a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
    return o;
  },
  perspective(tall, aspect, near, far) {
    const f = 1/Math.tan(tall/2), d = 1/(near-far);
    return new Float32Array([f/aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far+near)*d, -1, 0, 0, 2*far*near*d, 0]);
  },
  // Turn left and right (yaw), up and down (pitch), then lean (roll).
  pose(x, y, z, yaw = 0, pitch = 0, roll = 0, scale = 1) {
    const [cy, sy, cp, sp, cr, sr] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch), Math.cos(roll), Math.sin(roll)];
    // Rows of yaw(y) * pitch(z) * roll(x). The fish looks along +x.
    const m = [cy*cp, -cy*sp*cr+sy*sr, cy*sp*sr+sy*cr, sp, cp*cr, -cp*sr, -sy*cp, sy*sp*cr+cy*sr, -sy*sp*sr+cy*cr];
    return new Float32Array([m[0]*scale, m[3]*scale, m[6]*scale, 0, m[1]*scale, m[4]*scale, m[7]*scale, 0,
      m[2]*scale, m[5]*scale, m[8]*scale, 0, x, y, z, 1]);
  },
  look(eye, at, up = [0, 1, 0]) {
    const sub = (a, b) => a.map((v, i) => v-b[i]), norm = v => { const n = Math.hypot(...v); return v.map(k => k/n); };
    const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]], dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    const z = norm(sub(eye, at)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  },
};

// ---- The studio ----
// Polished steel has no colour of its own, so this is most of how things look. Directions are in page
// space: x right, y up, z out of the screen. `dark` moves the lights from a white studio to a black one.

export const STUDIO = `
float box(vec2 p, vec2 size, float soft) {
  vec2 d = smoothstep(size+soft, size-soft, abs(p));
  return d.x*d.y;
}
vec3 studio(vec3 r, float rough, float dark) {
  float e = 0.03+rough*0.9;
  // The room behind the camera: a tall gradient, with a black band where the walls meet the floor.
  float up = r.y;
  float room = mix(0.30, 0.74, smoothstep(-0.95, 0.95, up));
  room *= mix(1.0, 0.16, exp(-pow((up+0.05)/(0.15+rough*0.4), 2.0)));
  room *= mix(1.0, 0.42, smoothstep(0.35, 1.0, r.z)*smoothstep(0.65, 0.1, abs(up-0.1)));
  room *= mix(1.0, 0.20, dark);
  // A long softbox overhead, a strip on each side, and a low card that fills the belly.
  vec2 top = vec2(r.x, r.z-0.25)/max(up, 0.05);
  float lamp = 2.7*box(top, vec2(0.95, 0.30), e*1.3)*smoothstep(0.05, 0.30, up);
  float turn = atan(r.x, r.z);
  float left = 1.55*box(vec2(turn+1.02, up-0.12), vec2(0.13, 0.62), e);
  float right = 1.15*box(vec2(turn-1.18, up-0.05), vec2(0.075, 0.72), e);
  float low = 0.55*box(vec2(turn*0.6, up+0.62), vec2(0.50, 0.10), e*2.0);
  vec3 c = room*vec3(0.965, 0.985, 1.02)+(lamp+left+right+low)*mix(1.0, 0.85, dark);
  return c;
}
// What a piece of steel above the page sees along r. In front is the room, behind is the page itself.
// lamp is r again, or r nudged by where the piece hangs. shade is how much light reaches the page there.
vec3 around(vec3 r, vec3 lamp, float rough, float dark, vec3 page, float shade) {
  vec3 tint = mix(vec3(1.0), page/max(max(page.r, page.g), max(page.b, 0.03)), 0.42);
  vec3 wall = page*shade*mix(0.05, 1.0, smoothstep(0.0, -0.60, r.z));
  vec3 c = mix(studio(lamp, rough, dark)*tint, wall, smoothstep(0.05+rough*0.3, -0.05-rough*0.3, r.z));
  // The cool edge light of the logo, from behind on the right.
  return c+smoothstep(0.35, 0.95, r.x)*smoothstep(0.25, -0.60, r.z)*vec3(0.03, 0.30, 0.50)*mix(0.8, 1.5, dark);
}
// Steel turns straw, bronze, violet and then blue as it is heated. heat runs from 0 to 1.
vec3 temper(float heat) {
  vec3 c = mix(vec3(0.93, 0.94, 0.95), vec3(1.00, 0.80, 0.40), smoothstep(0.02, 0.26, heat));
  c = mix(c, vec3(0.80, 0.38, 0.15), smoothstep(0.26, 0.46, heat));
  c = mix(c, vec3(0.38, 0.16, 0.46), smoothstep(0.44, 0.64, heat));
  c = mix(c, vec3(0.13, 0.32, 0.80), smoothstep(0.62, 0.82, heat));
  return mix(c, vec3(0.34, 0.66, 0.96), smoothstep(0.84, 1.0, heat));
}
// Polished steel: what it reflects, coloured by its heat, with a little haze.
vec3 steel(vec3 seen, vec3 n, float grazing, float rough, float dark, float heat) {
  vec3 c = mix(vec3(0.90, 0.91, 0.925), vec3(1.0), grazing);
  c *= mix(vec3(1.0), temper(heat)*1.08, smoothstep(0.0, 0.05, heat)*(1.0-0.6*grazing));
  return mix(c*seen, c*0.40*(0.85+0.5*n.y)*mix(1.0, 0.35, dark), 0.10+rough*1.2);
}
vec3 film(vec3 c) {  // a soft shoulder, so lamps do not clip hard, then to sRGB
  c = max(c, 0.0);
  c = mix(c, 0.72+0.28*(1.0-exp((0.72-c)/0.28)), step(0.72, c));
  return pow(c, vec3(1.0/2.2));
}
`;

// ---- The fish ----

const norm = v => { const n = Math.hypot(...v); return v.map(k => k/n); };
const MOUTH = norm([1, -0.12, 0]), EYE = norm([0.66, 0.27, 0.66]), FIN = norm([-0.34, -0.26, 1]);

// Spikes stand in rows along the back and the belly. The flanks stay clear, as in the logo: that is
// where the steel has something to reflect.
export const SPIKES = (() => {
  const out = [];
  const row = (lean, places) => { for (const x of places) for (const side of lean ? [1, -1] : [1]) {
    const r = Math.sqrt(1-x*x), a = Math.abs(lean);
    out.push([x, r*Math.cos(a), r*Math.sin(a)*side]);
  } };
  row(0, [0.60, 0.06, -0.52]);
  row(0.72, [0.34, -0.24, -0.74]);
  row(Math.PI, [0.52, -0.04, -0.56]);
  row(Math.PI-0.70, [0.26, -0.32]);
  return out;
})();

const vec = v => `vec3(${v.map(k => k.toFixed(5)).join(',')})`;

export const FISH = `
const int Spikes = ${SPIKES.length};
const vec3 Spike[Spikes] = vec3[Spikes](${SPIKES.map(vec).join(',')});
const vec3 Mouth = ${vec(MOUTH)}, Eye = ${vec(EYE)}, Fin = ${vec(FIN)};

const float Foot = 0.175;   // half width of a spike, in radians around the body
float gape(float gulp) { return 0.066+0.045*gulp; }
// Which side of the logo's smiling seam a direction is on. Above zero is the back.
float belly(vec3 d) { return d.y+0.31-0.25*d.x*d.x; }

vec3 girth(float puff) {  // half length, height and width of the body
  float round_ = sqrt(clamp(puff, 0.0, 1.3));
  return vec3(mix(1.10, 1.0, puff), mix(0.60, 0.80, smoothstep(0.1, 1.05, puff)), mix(0.045, 0.79, round_));
}
// From a direction to the point of the skin there. s is the spike to consider.
vec3 skin(vec3 d, int s, float puff, float gulp) {
  vec3 g = girth(puff);
  vec3 p = d*g;
  float tail = smoothstep(0.70, 1.0, -d.x), snout = smoothstep(0.80, 1.0, d.x);
  p.x += 0.015*snout-0.20*tail*tail;
  p.yz *= 1.0-0.10*tail;
  p.y -= 0.055*puff*smoothstep(0.2, -0.9, d.y)*(1.0-tail);         // a fuller belly
  // Full lips around a small round mouth.
  float m = acos(clamp(dot(d, Mouth), -1.0, 1.0)), open = gape(gulp);
  float lip = (m-open-0.060)/0.062;
  lip /= lip > 0.0 ? 1.45 : 1.0;                                    // the outside flows into the face
  p += vec3(0.074, -0.005, 0.0)*exp(-lip*lip)*mix(0.45, 1.0, smoothstep(0.0, 0.5, puff));
  p.x -= 0.10*smoothstep(open+0.020, open-0.035, m);
  // The seam from the logo, where the back meets the belly.
  float seam = belly(d)*g.y/0.017;
  p -= d*0.012*exp(-seam*seam)*(1.0-tail)*smoothstep(0.05, 0.22, m-open)*smoothstep(0.0, 0.25, puff);
  // One spike: a straight cone with a soft tip, blended into the skin at its foot.
  vec3 axis = Spike[s];
  float q = acos(clamp(dot(d, axis), -1.0, 1.0))/Foot;
  float cone = 1.0-sqrt(q*q+0.045)+0.09;
  cone = 0.5*(cone+sqrt(cone*cone+0.030))-0.030;
  float grown = smoothstep(0.02, 0.85, puff);
  vec3 out_ = normalize(axis/max(g, vec3(0.16)));
  p += out_*mix(0.215, 0.185, step(axis.y, 0.0))*grown*max(cone, 0.0)*smoothstep(1.55, 0.95, q);
  return p;
}
vec3 eyeAt(float side, float puff) {
  vec3 e = vec3(Eye.xy, Eye.z*side), g = girth(puff);
  return e*g*vec3(0.955, 0.955, 0.95);
}
float eyeSize(float puff) { return mix(0.140, 0.172, puff); }

// Fins are fans of rounded ribs. k.x runs from root to edge, k.y across the fan (-1..1).
vec3 fan(vec2 k, float face, float ribs, float length_, float spread, float thick) {
  // The grooves between ribs are rounded, or they would glitter as the fish moves.
  float a = k.y*spread, wave = cos(k.y*ribs*0.5*3.14159265), ridge = sqrt(sqrt(wave*wave+0.045)-0.10);
  float reach = length_*(1.0-0.16*k.y*k.y)*(0.89+0.11*ridge);
  float s = clamp(k.x, 0.0, 1.0), edge = clamp((s-0.62)/0.38, 0.0, 1.0);
  float body = thick*mix(1.0, 0.52+0.48*ridge, smoothstep(0.05, 0.75, s))*mix(0.75, 1.0, smoothstep(0.0, 0.6, s))*sqrt(max(1.0-edge*edge*edge, 0.0));
  body *= sqrt(max(1.0-pow(abs(k.y), 6.0), 0.0));
  const float root = 0.11;  // the fan opens from a little behind its root, so that the root is broad
  return vec3((root+s*reach)*cos(a)-root, (root+s*reach)*sin(a), face*body);
}
vec3 tailFin(vec2 k, float face, float puff, float swish) {
  vec3 f = fan(k, face, 5.0, 0.62, 0.86, mix(0.016, 0.090, smoothstep(0.0, 0.8, puff)));
  float bend = swish*f.x*f.x;
  return vec3(-1.10-0.08*(1.0-puff)-f.x, f.y*1.04, f.z+bend);
}
vec3 sideFin(vec2 k, float face, float side, float puff, float flap) {
  vec3 f = fan(k, face, 3.0, 0.46, 0.74, mix(0.014, 0.085, smoothstep(0.0, 0.8, puff)));
  float lift = mix(0.10, 0.50, puff)+flap*mix(0.3, 1.0, puff), c = cos(lift), s = sin(lift);
  // Hinged at the root, sweeping back and a little down.
  vec3 r = vec3(-f.x*c+f.z*s, f.y, f.x*s+f.z*c);
  float tilt = 0.22;
  r.xy = mat2(cos(tilt), sin(tilt), -sin(tilt), cos(tilt))*r.xy;
  vec3 root = Fin*girth(puff)*vec3(1.0, 1.0, 0.93);
  return vec3(root.xy+r.xy, side*(root.z+r.z));
}
// part 0 body, 1 tail, 2 and 3 side fins, 4 and 5 eyes. k is a direction, or a place on a fin.
vec3 fishPoint(int part, vec3 k, int s, vec4 pose) {
  if (part == 0) return skin(normalize(k), s, pose.x, pose.w);
  if (part == 1) return tailFin(k.xy, k.z, pose.x, pose.y);
  if (part < 4) return sideFin(k.xy, k.z, part == 2 ? 1.0 : -1.0, pose.x, pose.z);
  float side = part == 4 ? 1.0 : -1.0;
  vec3 r = vec3(eyeSize(pose.x));
  r.z *= mix(0.30, 1.0, smoothstep(0.0, 0.7, pose.x));
  return eyeAt(side, pose.x)+normalize(k)*r;
}
vec3 fishNormal(int part, vec3 k, int s, vec4 pose) {
  if (part >= 4) { vec3 n = normalize(k); n.z /= mix(0.30, 1.0, smoothstep(0.0, 0.7, pose.x)); return normalize(n); }
  if (part == 0) {
    vec3 d = normalize(k), a = normalize(abs(d.x) < 0.8 ? cross(d, vec3(1, 0, 0)) : cross(d, vec3(0, 1, 0))), b = cross(d, a);
    const float h = 0.004;
    vec3 u = skin(normalize(d+h*a), s, pose.x, pose.w)-skin(normalize(d-h*a), s, pose.x, pose.w);
    vec3 v = skin(normalize(d+h*b), s, pose.x, pose.w)-skin(normalize(d-h*b), s, pose.x, pose.w);
    return normalize(cross(u, v));
  }
  const vec2 h = vec2(0.012, 0.0);
  vec2 c = vec2(clamp(k.x, 0.015, 0.985), clamp(k.y, -0.985, 0.985));
  vec3 u = fishPoint(part, vec3(c+h.xy, k.z), s, pose)-fishPoint(part, vec3(c-h.xy, k.z), s, pose);
  vec3 v = fishPoint(part, vec3(c+h.yx, k.z), s, pose)-fishPoint(part, vec3(c-h.yx, k.z), s, pose);
  vec3 n = normalize(cross(u, v));
  float want = part == 3 ? -k.z : k.z;
  // Keep it on the outside, whichever way this fin was folded.
  vec3 mid = fishPoint(part, vec3(c, -k.z), s, pose), here = fishPoint(part, vec3(c, k.z), s, pose);
  return dot(n, here-mid) < 0.0 ? -n : n;
}
`;

// Points and triangles for the fish. The formula above places them, and each pixel finds its own surface
// direction, so an even grid is enough: `cells` squares along each edge of a cube, blown up into a ball.
export function fishMesh(cells = 72) {
  const points = [], order = [];
  // Each point of the body remembers the spike nearest to it.
  const nearest = d => SPIKES.reduce((b, s, i) => { const k = s[0]*d[0]+s[1]*d[1]+s[2]*d[2]; return k > b[0] ? [k, i] : b; }, [-2, 0])[1];
  const push = (x, y, z, part) => { points.push(x, y, z, part+8*(part ? 0 : nearest([x, y, z]))); };
  const grid = (rows, cols, place, flip = false) => {
    const start = points.length/4;
    for (let i = 0; i <= rows; ++i) for (let j = 0; j <= cols; ++j) place(i/rows, j/cols);
    for (let i = 0; i < rows; ++i) for (let j = 0; j < cols; ++j) {
      const a = start+i*(cols+1)+j, b = a+cols+1;
      if (flip) order.push(a, a+1, b, a+1, b+1, b);
      else order.push(a, b, a+1, a+1, b, b+1);
    }
  };
  for (let axis = 0; axis < 3; ++axis) for (const side of [1, -1]) grid(cells, cells, (u, v) => {
    // Equal angles rather than equal lengths, so squares near the corners are not much smaller.
    const p = [0, 0, 0];
    p[axis] = side;
    p[(axis+1)%3] = Math.tan((u-0.5)*Math.PI/2);
    p[(axis+2)%3] = Math.tan((v-0.5)*Math.PI/2);
    push(...norm(p), 0);
  }, side > 0);
  // Fins: two faces that meet at the edge, with points closer together towards the rim.
  const fine = clamp(cells/40, 0.35, 1.4);
  for (const [part, across, along] of [[1, 48, 14], [2, 32, 12], [3, 32, 12]]) for (const face of [1, -1])
    grid(Math.max(3, Math.round(along*fine)), Math.max(6, Math.round(across*fine)),
      (s, t) => push(mix(s, 1-(1-s)*(1-s), 0.6), 2*t-1, face, part));
  const round_ = Math.max(6, Math.round(18*fine));
  for (const part of [4, 5]) grid(round_, round_*2, (s, t) => {
    const a = Math.PI*s, b = TAU*t;
    push(Math.sin(a)*Math.cos(b), Math.cos(a), Math.sin(a)*Math.sin(b), part);
  });
  return {vertices: new Float32Array(points), indices: points.length/4 > 65535 ? new Uint32Array(order) : new Uint16Array(order)};
}
