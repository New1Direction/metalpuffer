// Small things around the big fish: soft shadows, steel hoops and bubbles.
import {STUDIO, TAU, mat4, mesh, program} from './metal.js';

// A soft dark oval on the page, or a ring of shadow when it has a hole.
export class Shadow {
  constructor(gl) {
    this.gl = gl;
    this.program = program(gl, `
layout(location = 0) in vec2 corner;
uniform mat4 view, model;
out vec2 vAt;
void main() { vAt = corner*2.6; gl_Position = view*model*vec4(vAt, 0.0, 1.0); }`, `
in vec2 vAt;
uniform float dim, tail, hole;
out vec4 color;
void main() {
  float d = dot(vAt, vAt);
  vec2 t = (vAt-vec2(tail, 0.0))*vec2(1.9, 1.6);
  float a = exp(-1.15*d*d)+0.45*exp(-1.6*dot(t, t));
  if (hole > 0.0) { float r = (sqrt(d)-1.0)/0.26; a = exp(-r*r); }
  color = vec4(0.0, 0.0, 0.0, dim*min(a, 1.0));
}`);
    this.mesh = mesh(gl, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), new Uint16Array([0, 1, 2, 2, 1, 3]), [[0, 2]]);
  }
  draw(view, model, dim, tail = 0, hole = 0) {
    const {gl, program: {id, at}} = this;
    gl.useProgram(id);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniformMatrix4fv(at.model, false, model);
    gl.uniform1f(at.dim, dim);
    gl.uniform1f(at.tail, tail);
    gl.uniform1f(at.hole, hole);
    gl.bindVertexArray(this.mesh.vao);
    gl.drawElements(gl.TRIANGLES, 6, this.mesh.type, 0);
  }
}

// A hoop lies in its own xz plane. `thick` is the radius of its tube, against a hoop of radius 1.
export class Hoop {
  constructor(gl) {
    this.gl = gl;
    this.program = program(gl, `
layout(location = 0) in vec2 turn;
uniform mat4 view, model;
uniform float thick;
out vec3 vAt, vNormal;
void main() {
  vec3 out_ = vec3(cos(turn.x), 0.0, sin(turn.x)), n = out_*cos(turn.y)+vec3(0, sin(turn.y), 0);
  vec4 p = model*vec4(out_+n*thick, 1.0);
  vAt = p.xyz;
  vNormal = mat3(model)*n;
  gl_Position = view*p;
}`, `${STUDIO}
in vec3 vAt, vNormal;
uniform vec3 eye, page;
uniform float dark, heat;
out vec4 color;
void main() {
  vec3 n = normalize(vNormal), v = normalize(vAt-eye), r = reflect(v, n);
  float grazing = pow(1.0-clamp(-dot(n, v), 0.0, 1.0), 5.0);
  color = vec4(film(steel(around(r, r, 0.05, dark, page, 0.8), n, grazing, 0.05, dark, heat)), 1.0);
}`);
    const points = [], order = [], n = 96, m = 20;
    for (let i = 0; i <= n; ++i) for (let j = 0; j <= m; ++j) points.push(TAU*i/n, TAU*j/m);
    for (let i = 0; i < n; ++i) for (let j = 0; j < m; ++j) {
      const a = i*(m+1)+j, b = a+m+1;
      order.push(a, b, a+1, a+1, b, b+1);
    }
    this.mesh = mesh(gl, new Float32Array(points), new Uint16Array(order), [[0, 2]]);
  }
  draw(view, model, look) {
    const {gl, program: {id, at}} = this;
    gl.useProgram(id);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniformMatrix4fv(at.model, false, model);
    gl.uniform3fv(at.eye, look.eye);
    gl.uniform3fv(at.page, look.page);
    gl.uniform1f(at.dark, look.dark);
    gl.uniform1f(at.heat, look.heat);
    gl.uniform1f(at.thick, look.thick);
    gl.bindVertexArray(this.mesh.vao);
    gl.drawElements(gl.TRIANGLES, this.mesh.count, this.mesh.type, 0);
  }
}

// Bubbles of quicksilver, let go when the fish breathes out. Each is a flat square that looks round.
export class Bubbles {
  constructor(gl, most = 48) {
    Object.assign(this, {gl, most, list: [], data: new Float32Array(most*4), buffer: gl.createBuffer(), vao: gl.createVertexArray()});
    this.program = program(gl, `
layout(location = 0) in vec4 ball;
uniform mat4 view;
out vec2 vAt;
out vec3 vCenter;
void main() {
  vAt = vec2(gl_VertexID%2, gl_VertexID/2)*2.0-1.0;
  vCenter = ball.xyz;
  gl_Position = view*vec4(ball.xyz+vec3(vAt*ball.w, 0.0), 1.0);
}`, `${STUDIO}
in vec2 vAt;
in vec3 vCenter;
uniform vec3 page;
uniform float dark;
out vec4 color;
void main() {
  float d = dot(vAt, vAt), soft = fwidth(d);
  if (d > 1.0+soft) discard;
  vec3 n = vec3(vAt, sqrt(max(1.0-d, 0.0))), r = reflect(vec3(0, 0, -1), n);
  vec3 c = steel(around(r, r, 0.03, dark, page, 0.75), n, pow(1.0-n.z, 5.0), 0.03, dark, 0.0);
  color = vec4(film(c), 1.0)*(1.0-smoothstep(1.0-soft, 1.0+soft, d));
}`);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.data.byteLength, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.bindVertexArray(null);
  }
  add(x, y, z, size, vx, vy) {
    if (this.list.length < this.most) this.list.push({x, y, z, size, vx, vy, age: 0, life: 1.4+Math.random()*1.6, sway: Math.random()*TAU});
  }
  step(dt) {
    for (const b of this.list) {
      b.age += dt;
      b.vx *= Math.exp(-2.2*dt);
      b.vy += (b.size*7-b.vy)*Math.min(1, 2.4*dt);  // big ones rise faster
      b.x += (b.vx+Math.sin(b.sway+b.age*5)*b.size*1.6)*dt;
      b.y += b.vy*dt;
    }
    this.list = this.list.filter(b => b.age < b.life);
  }
  draw(view, look) {
    const {gl, list, data, program: {id, at}} = this;
    if (!list.length) return;
    list.forEach((b, i) => data.set([b.x, b.y, b.z, b.size*Math.min(1, b.age*6)*Math.min(1, (b.life-b.age)*5)], i*4));
    gl.useProgram(id);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniform3fv(at.page, look.page);
    gl.uniform1f(at.dark, look.dark);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, list.length);
  }
}

export const lay = (x, y, z, wide, tall) => { const m = mat4.identity(); m[0] = wide; m[5] = tall; m[12] = x; m[13] = y; m[14] = z; return m; };

// A small blurred picture of flat shapes on the page, stretched back over them as a soft shadow.
export class Soft {
  constructor(gl, scale = 6) {
    Object.assign(this, {gl, scale, wide: 0, tall: 0, sides: [0, 1].map(() => ({texture: gl.createTexture(), frame: gl.createFramebuffer()}))});
    this.square = mesh(gl, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), new Uint16Array([0, 1, 2, 2, 1, 3]), [[0, 2]]);
    this.blur = program(gl, `
layout(location = 0) in vec2 at;
out vec2 vAt;
void main() { vAt = at; gl_Position = vec4(at*2.0-1.0, 0.0, 1.0); }`, `
in vec2 vAt;
uniform sampler2D from;
uniform vec2 step_;
out vec4 color;
void main() {
  float sum = 0.0, all = 0.0;
  for (int i = -6; i <= 6; ++i) { float w = exp(-0.10*float(i*i)); sum += w*texture(from, vAt+step_*float(i)).a; all += w; }
  color = vec4(0.0, 0.0, 0.0, sum/all);
}`);
    this.show = program(gl, `
layout(location = 0) in vec2 at;
uniform mat4 view, model;
out vec2 vAt;
void main() { vAt = at; gl_Position = view*model*vec4(at, 0.0, 1.0); }`, `
in vec2 vAt;
uniform sampler2D from;
uniform float dim;
out vec4 color;
void main() { color = vec4(0.0, 0.0, 0.0, dim*texture(from, vAt).a); }`);
  }
  // Draw into it. `shapes` gets a view that fits the box, which is in page lengths with y up.
  take(box, radius, shapes) {
    const {gl, scale, sides} = this, w = Math.ceil(box.w/scale), h = Math.ceil(box.h/scale);
    if (w !== this.wide || h !== this.tall) {
      [this.wide, this.tall] = [w, h];
      for (const s of sides) {
        gl.bindTexture(gl.TEXTURE_2D, s.texture);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
          gl.texParameteri(gl.TEXTURE_2D, k, v);
        gl.bindFramebuffer(gl.FRAMEBUFFER, s.frame);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, s.texture, 0);
      }
    }
    this.box = box;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.viewport(0, 0, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, sides[0].frame);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const fit = mat4.identity();
    [fit[0], fit[5], fit[10], fit[12], fit[13]] = [2/box.w, 2/box.h, 0, -1-2*box.x/box.w, -1-2*box.y/box.h];
    shapes(fit);
    gl.useProgram(this.blur.id);
    gl.uniform1i(this.blur.at.from, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindVertexArray(this.square.vao);
    for (const [to, from, x, y] of [[1, 0, radius/4/box.w, 0], [0, 1, 0, radius/4/box.h]]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, sides[to].frame);
      gl.bindTexture(gl.TEXTURE_2D, sides[from].texture);
      gl.uniform2f(this.blur.at.step_, x, y);
      gl.drawElements(gl.TRIANGLES, 6, this.square.type, 0);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }
  draw(view, x, y, dim) {
    const {gl, box, show: {id, at}} = this;
    gl.useProgram(id);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sides[0].texture);
    gl.uniform1i(at.from, 0);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniformMatrix4fv(at.model, false, lay(box.x+x, box.y+y, 0, box.w, box.h));
    gl.uniform1f(at.dim, dim);
    gl.bindVertexArray(this.square.vao);
    gl.drawElements(gl.TRIANGLES, 6, this.square.type, 0);
  }
}
