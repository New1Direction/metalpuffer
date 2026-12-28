// The headline, in steel plate. Every letter is flat until it is blown up. See tools/letters.py.
import {STUDIO, program} from './metal.js';

// The bulge is the square root of the pressure that tools/letters.py solved for. A cubic curve through
// the grid keeps it smooth, and gives its slope as well.
const SHAPE = `
uniform highp isampler2D grid;
uniform vec4 place;      // first grid cell of this letter, and where that cell is
uniform float cells;
const float Ease = 0.0011;   // how gently the skin leaves the weld
vec4 weights(float t) { vec4 n = vec4(1, 2, 3, 4)-t; vec3 s = n.xyz*n.xyz*n.xyz; return vec4(s.x, s.y-4.0*s.x, s.z-4.0*s.y+6.0*s.x, 6.0-s.x-(s.y-4.0*s.x)-(s.z-4.0*s.y+6.0*s.x))/6.0; }
vec4 slants(float t) { float u = 1.0-t; return vec4(-0.5*u*u, 0.5*(3.0*t*t-4.0*t), 0.5*(-3.0*t*t+2.0*t+1.0), 0.5*t*t); }
// Pressure and buckle at a point, each with its slope: (p, dp/dx, dp/dy) and (b, db/dx, db/dy).
mat2x3 field(vec2 at) {
  vec2 q = (at-place.zw)*cells;
  ivec2 i = ivec2(floor(q)), size = textureSize(grid, 0);
  vec2 f = q-vec2(i);
  vec4 wx = weights(f.x), wy = weights(f.y), sx = slants(f.x), sy = slants(f.y);
  mat2x3 sum = mat2x3(0.0);
  for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
    ivec2 c = clamp(i+ivec2(x, y)-1+ivec2(place.x, 0), ivec2(0), size-1);
    vec2 v = vec2(texelFetch(grid, c, 0).rg)/vec2(262144.0, 65536.0);
    vec3 w = vec3(wx[x]*wy[y], sx[x]*wy[y]*cells, wx[x]*sy[y]*cells);
    sum[0] += w*v.x;
    sum[1] += w*v.y;
  }
  return sum;
}
// Sheet metal buckles most when it is part of the way up, and pulls tight after that.
float up(float puff) { return pow(puff, 0.8); }
float buckle(float puff) { return 2.4*sqrt(puff)*max(0.10, 1.0-0.95*puff); }
`;

const VERTEX = `${SHAPE}
layout(location = 0) in vec2 at;
uniform mat4 view, model;
uniform float puff, face;
out vec3 vAt;
out vec2 vHere;
out float vPillow;
void main() {
  vPillow = mod(at.x, 2.0);
  vHere = at/16384.0;
  float p = max(puff, 0.0), h = 0.0;
  if (vPillow > 0.5) {
    mat2x3 k = field(vHere);
    h = up(p)*(sqrt(max(k[0].x, 0.0)+Ease)-sqrt(Ease))+k[1].x*buckle(p);
  }
  vec4 p4 = model*vec4(vHere, face*h, 1.0);
  vAt = p4.xyz;
  gl_Position = view*p4;
}`;

const FRAGMENT = `${STUDIO}${SHAPE}
in vec3 vAt;
in vec2 vHere;
in float vPillow;
uniform mat4 model;
uniform vec3 eye, page;
uniform vec4 fish;       // centre and size, for its reflection
uniform vec2 middle;     // of the word
uniform float dark, puff, face, size;
out vec4 color;
void main() {
  float p = max(puff, 0.0), seam = 1.0;
  vec2 d = vec2(0.0);
  if (vPillow > 0.5) {
    mat2x3 k = field(vHere);
    float u = max(k[0].x, 0.0);
    d = up(p)*k[0].yz/(2.0*sqrt(u+Ease))+k[1].yz*buckle(p);
    seam = 1.0-0.55*clamp(p*3.0, 0.0, 1.0)*exp(-u/0.0008);  // a fine dark line at the weld
  }
  vec3 n = normalize(mat3(model)*vec3(-d, face)), v = normalize(vAt-eye), r = reflect(v, n);
  float facing = clamp(-dot(n, v), 0.0, 1.0), grazing = pow(1.0-facing, 5.0);
  float rough = mix(0.10, 0.045, clamp(puff*2.0, 0.0, 1.0));
  // The lamps are close, so each letter sees them from its own place. The word is also hung leaning
  // back a little, which puts the bright ceiling in its face and the floor line across its middle.
  vec3 q = normalize(r+vec3((vAt.xy-middle)/size*0.055, 0.0));
  const float lean = 0.42;
  q.yz = mat2(cos(lean), -sin(lean), sin(lean), cos(lean))*q.yz;
  float t = max(vAt.z, size*0.03)/max(-r.z, 0.03);
  vec3 c = around(r, q, rough, dark, page, 1.0-0.55*exp(-3.0*t/size));
  // The fish, as a dark round shape with its own light on top, where the reflection would hit it.
  vec3 to = fish.xyz-vAt;
  float along = dot(to, r), miss = length(to-r*along)/fish.w;
  float hit = smoothstep(1.02, 0.86, miss)*step(0.0, along);
  if (hit > 0.0) {
    float k = min(miss, 1.0);
    vec3 m = normalize(-to+r*(along-fish.w*sqrt(max(0.0, 1.0-k*k))));
    c = mix(c, 0.55*studio(reflect(r, m), 0.10, dark), hit*0.92);
  }
  c = steel(c, n, grazing, rough, dark, 0.0);
  color = vec4(film(c*seam), 1.0);
}`;

// The same outlines, flat, for the shadow the letters throw on the page.
const FLAT = `
layout(location = 0) in vec2 at;
uniform mat4 view, model;
void main() { gl_Position = view*model*vec4(at/16384.0, 0.0, 1.0); }`;
const SHADOW = 'out vec4 color; void main() { color = vec4(0, 0, 0, 1); }';

async function unpack(data) {
  // Some servers have already undone the gzip by the time the file gets here.
  const packed = new Uint8Array(data, 0, 2), raw = packed[0] !== 0x1f || packed[1] !== 0x8b ? data :
    await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const head = new DataView(raw), count = head.getUint32(4, true), cells = head.getUint32(8, true);
  const wide = head.getUint32(12, true), tall = head.getUint32(16, true), glyphs = {};
  let points = 0, corners = 0;
  for (let i = 0; i < count; ++i) {
    const o = 20+i*32, whole = k => head.getUint32(o+k*4, true), part = k => head.getFloat32(o+k*4, true);
    glyphs[String.fromCharCode(whole(0))] =
      {base: points, start: corners, count: whole(2), column: whole(3), width: part(4), left: part(5), x: part(6), y: part(7)};
    points += whole(1);
    corners += whole(2);
  }
  // Low bytes, then high bytes, of differences.
  let at = 20+count*32;
  const next = (n, row = 0) => {
    const low = new Uint8Array(raw, at, n), high = new Uint8Array(raw, at+n, n), out = new Int16Array(n);
    at += 2*n;
    for (let i = 0; i < n; ++i) out[i] = low[i]|high[i]<<8;
    for (let i = 1; i < n; ++i) if (!row || i%row) out[i] += out[i-1];
    if (row) for (let i = row; i < n; ++i) out[i] += out[i-row];
    return out;
  };
  const x = next(points), y = next(points), local = next(corners);
  const pressure = next(wide*tall, wide), fold = next(wide*tall, wide);
  const places = new Int16Array(points*2), grid = new Int16Array(wide*tall*2), order = new Uint16Array(corners);
  for (let i = 0; i < points; ++i) { places[2*i] = x[i]; places[2*i+1] = y[i]; }
  for (let i = 0; i < wide*tall; ++i) { grid[2*i] = pressure[i]; grid[2*i+1] = fold[i]; }
  for (const g of Object.values(glyphs)) for (let i = g.start; i < g.start+g.count; ++i) order[i] = local[i]+g.base;
  return {glyphs, places, order, grid, wide, tall, cells};
}

export class Letters {
  static async load(gl, url) {
    const reply = await fetch(url);
    if (!reply.ok) throw new Error(`${url}: ${reply.status}`);
    return new Letters(gl, await unpack(await reply.arrayBuffer()));
  }
  constructor(gl, {glyphs, places, order, grid, wide, tall, cells}) {
    Object.assign(this, {gl, glyphs, cells, program: program(gl, VERTEX, FRAGMENT), flat: program(gl, FLAT, SHADOW), vao: gl.createVertexArray(), texture: gl.createTexture()});
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, places, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.SHORT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, order, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16I, wide, tall, 0, gl.RG_INTEGER, gl.SHORT, grid);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
  }
  // Where each letter of a word goes, in letter heights from its left edge.
  set(word, gap = 0.012) {
    const letters = [];
    let x = 0;
    for (const char of word) {
      const {width} = this.glyphs[char];
      letters.push({char, x, width});
      x += width+gap;
    }
    return {letters, width: x-gap};
  }
  // One letter for the picture that Soft blurs into the shadow. See parts.js.
  shadow(view, char, model) {
    const {gl, flat: {id, at}} = this, g = this.glyphs[char];
    gl.useProgram(id);
    gl.bindVertexArray(this.vao);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniformMatrix4fv(at.model, false, model);
    gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_SHORT, g.start*2);
  }
  begin(view, look) {
    const {gl, program: {id, at}} = this;
    gl.useProgram(id);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(at.grid, 0);
    gl.uniform1f(at.cells, this.cells);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniform3fv(at.eye, look.eye);
    gl.uniform3fv(at.page, look.page);
    gl.uniform4fv(at.fish, look.fish);
    gl.uniform2fv(at.middle, look.middle);
    gl.uniform1f(at.dark, look.dark);
    gl.uniform1f(at.size, look.size);
  }
  draw(char, model, puff) {
    const {gl, program: {at}} = this, g = this.glyphs[char];
    gl.uniform4f(at.place, g.column, 0, g.x, g.y);
    gl.uniformMatrix4fv(at.model, false, model);
    gl.uniform1f(at.puff, puff);
    for (const face of [1, -1]) {
      gl.uniform1f(at.face, face);
      gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_SHORT, g.start*2);
    }
  }
}
