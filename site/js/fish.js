// Draws the big pufferfish in polished steel, floating above the page.
import {FISH, STUDIO, fishMesh, mat4, mesh, program} from './metal.js';

const VERTEX = `${FISH}
layout(location = 0) in vec4 key;
uniform mat4 view, model;
uniform vec4 pose;   // puff, tail swish, fin flap, gulp
out vec3 vKey, vAt;
flat out int vPart, vSpike;
void main() {
  vPart = int(key.w)%8;
  vSpike = int(key.w)/8;
  vKey = key.xyz;
  vec4 at = model*vec4(fishPoint(vPart, key.xyz, vSpike, pose), 1.0);
  vAt = at.xyz;
  gl_Position = view*at;
}`;

const FRAGMENT = `${FISH}${STUDIO}
in vec3 vKey, vAt;
flat in int vPart, vSpike;
uniform mat4 model;
uniform vec4 pose;
uniform vec3 eye, page, center;
uniform float dark, size;
out vec4 color;

// The page is darker under the fish, where the fish keeps the light off it.
vec3 seen(vec3 at, vec3 r, float rough) {
  vec2 q = at.xy+r.xy*max(at.z, size*0.05)/max(-r.z, 0.02);
  float off = length((q-center.xy)/size-vec2(0.05, -0.55));
  return around(r, r, rough, dark, page, 1.0-0.80*exp(-0.40*off*off));
}
void main() {
  vec3 k = vKey, local = fishNormal(vPart, k, vSpike, pose);
  vec3 n = normalize(mat3(model)*local), v = normalize(vAt-eye), r = reflect(v, n);
  float facing = clamp(-dot(n, v), 0.0, 1.0), grazing = pow(1.0-facing, 5.0);
  if (vPart >= 4) {  // black glass eyes
    vec3 c = vec3(0.004, 0.005, 0.006)+(0.030+0.55*grazing)*seen(vAt, r, 0.02);
    // The bright catchlight of the logo.
    vec3 h = normalize(vec3(0.30, 0.52, 1.0));
    float spot = smoothstep(0.955, 0.972, dot(n, h));
    c += spot*vec3(1.6);
    color = vec4(film(c), 1.0);
    return;
  }
  float rough = 0.05, open = 1.0, inside = 0.0;
  if (vPart == 0) {
    vec3 d = normalize(k);
    float line = belly(d);
    rough = mix(0.035, 0.115, smoothstep(-0.02, 0.10, line));     // satin back, mirror belly
    open *= 1.0-0.55*exp(-pow(line/0.020, 2.0))*smoothstep(0.0, 0.3, pose.x)*smoothstep(0.98, 0.90, d.x);
    float q = acos(clamp(dot(d, Spike[vSpike]), -1.0, 1.0))/Foot, grown = smoothstep(0.02, 0.85, pose.x);
    open *= 1.0-0.34*grown*exp(-pow((q-1.12)/0.26, 2.0));         // the foot of each spike
    float m = acos(clamp(dot(d, Mouth), -1.0, 1.0)), hole = gape(pose.w);
    inside = smoothstep(hole+0.040, hole+0.008, m);
    vec3 side = vec3(d.xy, abs(d.z));
    open *= 1.0-0.55*smoothstep(0.30, 0.17, acos(clamp(dot(side, Eye), -1.0, 1.0)));
    open *= 1.0-0.30*smoothstep(0.34, 0.10, acos(clamp(dot(side, Fin), -1.0, 1.0)))*pose.x;
  } else {
    rough = 0.07;
    open *= mix(0.45, 1.0, smoothstep(0.0, 0.30, k.x));
    float lobe = abs(cos(k.y*(vPart == 1 ? 2.5 : 1.5)*3.14159265));
    open *= mix(1.0, mix(0.62, 1.0, smoothstep(0.0, 0.40, lobe)), smoothstep(0.1, 0.5, k.x));
  }
  vec3 c = steel(seen(vAt, r, rough), n, grazing, rough, dark, 0.0);
  c *= mix(0.30, 1.0, open)*(1.0-0.50*pow(1.0-facing, 6.0)*(1.0-dark));
  c = mix(c, vec3(0.012, 0.013, 0.016), inside);
  color = vec4(film(c), 1.0);
}`;

export class Fish {
  constructor(gl, cells) {
    this.gl = gl;
    this.program = program(gl, VERTEX, FRAGMENT);
    const {vertices, indices} = fishMesh(cells);
    this.mesh = mesh(gl, vertices, indices, [[0, 4]]);
  }
  draw(view, model, look) {
    const {gl, program: {id, at}, mesh: m} = this;
    gl.useProgram(id);
    gl.uniformMatrix4fv(at.view, false, view);
    gl.uniformMatrix4fv(at.model, false, model);
    gl.uniform4f(at.pose, look.puff, look.swish, look.flap, look.gulp);
    gl.uniform3fv(at.eye, look.eye);
    gl.uniform3fv(at.page, look.page);
    gl.uniform3f(at.center, model[12], model[13], model[14]);
    gl.uniform1f(at.size, look.size);
    gl.uniform1f(at.dark, look.dark);
    gl.bindVertexArray(m.vao);
    gl.drawElements(gl.TRIANGLES, m.count, m.type, 0);
  }
}
