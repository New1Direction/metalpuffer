// The two small drawings beside the school: the last game of one policy, and how the scores went.
import {clamp, mix} from './metal.js';

const SIDE = 8;                                   // MiniGrid Empty 8x8, walls included
const ALL = '#3f8fdb', ONE = '#c98d1f';

export class Board {
  constructor(canvas, {still}) {
    Object.assign(this, {canvas, still, busy: false, trail: null, at: 0, rest: 0});
    this.pen = canvas.getContext('2d');
    this.layout();
  }
  layout() {
    const w = this.canvas.clientWidth || 200, dpr = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width = this.canvas.height = Math.round(w*dpr);
    this.cell = this.canvas.width/SIDE;
    this.plate = this.floor();
    this.draw();
  }
  // Walls are raised steel. The goal is a blue plate in the corner.
  floor() {
    const c = document.createElement('canvas'), n = this.canvas.width, s = this.cell, pen = c.getContext('2d');
    c.width = c.height = n;
    pen.fillStyle = '#05070a';
    pen.fillRect(0, 0, n, n);
    const gap = Math.max(1, s*0.035);
    for (let y = 0; y < SIDE; ++y) for (let x = 0; x < SIDE; ++x) {
      const wall = !x || !y || x === SIDE-1 || y === SIDE-1, goal = x === SIDE-2 && y === SIDE-2;
      const g = pen.createLinearGradient(0, y*s, 0, (y+1)*s), stops = wall ? ['#c9ced3', '#8b939b', '#5a626a', '#8d959d'] : goal ? ['#7cc3fb', '#2f7fdc', '#174da6', '#2d74cc'] : ['#1b2026', '#181c22', '#14181d', '#191e24'];
      stops.forEach((k, i) => g.addColorStop([0, 0.45, 0.52, 1][i], k));
      pen.fillStyle = g;
      pen.beginPath();
      pen.roundRect(x*s+gap, y*s+gap, s-2*gap, s-2*gap, s*0.12);
      pen.fill();
    }
    return c;
  }
  play(trail) {
    Object.assign(this, {trail, busy: true, at: 0, rest: 0});
    // A quick game plays at a pace you can follow. A lost one is long, so it plays faster.
    this.pace = Math.max(7, trail.length/4.5);
    if (this.still) { this.at = trail.length-1; this.busy = false; this.draw(); }
  }
  frame(dt) {
    if (!this.trail || this.still) return;
    const end = this.trail.length-1;
    if (this.at < end) this.at = Math.min(end, this.at+dt*this.pace);
    else if ((this.rest += dt) > 0.9) {
      this.busy = false;
      if (this.rest > 1.8) this.at = this.rest = 0;   // nothing newer came: play it again
    }
    this.draw();
  }
  draw() {
    const {pen, cell: s, trail} = this, place = p => [(p>>2)%6+1.5, Math.floor((p>>2)/6)+1.5];
    pen.drawImage(this.plate, 0, 0);
    if (!trail) return;
    const i = Math.floor(this.at), t = this.at-i, a = trail[i], b = trail[Math.min(i+1, trail.length-1)];
    // Where it has been.
    pen.lineJoin = pen.lineCap = 'round';
    pen.lineWidth = s*0.10;
    pen.strokeStyle = '#c98d1f';
    pen.globalAlpha = 0.75;
    pen.beginPath();
    for (let k = Math.max(0, i-60); k <= i; ++k) { const [x, y] = place(trail[k]); pen.lineTo(x*s, y*s); }
    const [ax, ay] = place(a), [bx, by] = place(b), x = mix(ax, bx, t)*s, y = mix(ay, by, t)*s;
    pen.lineTo(x, y);
    pen.stroke();
    pen.globalAlpha = 1;
    // The swimmer, from above, pointing the way it faces.
    let turn = (b&3)-(a&3);
    if (turn > 2) turn -= 4;
    if (turn < -2) turn += 4;
    pen.save();
    pen.translate(x, y);
    pen.rotate(((a&3)+turn*t)*Math.PI/2);
    const r = s*0.34, shine = pen.createLinearGradient(0, -r, 0, r);
    [[0, '#6d757d'], [0.35, '#ffffff'], [0.55, '#aab1b8'], [1, '#4b535b']].forEach(k => shine.addColorStop(...k));
    pen.fillStyle = shine;
    pen.beginPath();
    pen.moveTo(-r*0.6, 0);
    pen.lineTo(-r*1.35, -r*0.62);
    pen.quadraticCurveTo(-r*1.05, 0, -r*1.35, r*0.62);
    pen.closePath();
    pen.fill();
    pen.beginPath();
    pen.ellipse(0.06*r, 0, r*1.02, r*0.78, 0, 0, 7);
    pen.fill();
    pen.fillStyle = '#05070a';
    for (const side of [-1, 1]) { pen.beginPath(); pen.arc(r*0.52, side*r*0.50, r*0.17, 0, 7); pen.fill(); }
    pen.restore();
  }
}

// Average score of the whole school, and the score of the chosen policy.
export class Curve {
  constructor(svg, most) {
    Object.assign(this, {svg, most, points: []});
    svg.addEventListener('pointermove', e => { const r = svg.getBoundingClientRect(); this.look = (e.clientX-r.left)/r.width; this.draw(); });
    svg.addEventListener('pointerleave', () => { this.look = null; this.draw(); });
  }
  clear() { this.points = []; this.draw(); }
  add(decisions, all, scores, chosen) {
    this.points.push({x: decisions, all, scores});
    this.chosen = chosen;
    this.draw();
  }
  pick(chosen) { this.chosen = chosen; this.draw(); }
  draw() {
    const {svg, points, most, chosen = 0} = this, w = svg.clientWidth || 240, h = svg.clientHeight || 96, left = 14, top = 26, low = h-16;
    const px = x => left+(w-left-4)*x/most, py = y => low-(low-top)*clamp(y);
    const line = value => points.map((p, i) => `${i ? 'L' : 'M'}${px(p.x).toFixed(1)} ${py(value(p)).toFixed(1)}`).join('');
    const near = this.look == null || !points.length ? null : points.reduce((a, b) => Math.abs(px(b.x)-this.look*w) < Math.abs(px(a.x)-this.look*w) ? b : a);
    const shown = near ?? points.at(-1), number = v => shown ? v.toFixed(2) : '';
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    // Everything below is numbers this page worked out itself.
    svg.innerHTML = `
      <g class="key"><path d="M${left} 8h12" stroke="${ALL}"/><text x="${left+17}" y="12">All ${number(shown?.all)}</text>
        <path d="M${left+88} 8h12" stroke="${ONE}"/><text x="${left+105}" y="12">Policy ${chosen} ${number(shown?.scores[chosen])}</text></g>
      <path class="grid" d="M${left} ${py(1)}H${w-4}M${left} ${py(0)}H${w-4}"/>
      <text x="0" y="${py(1)+4}">1</text><text x="0" y="${py(0)+4}">0</text>
      <text x="${w-4}" y="${h-1}" text-anchor="end">${(near ? near.x : most).toLocaleString('en')} decisions</text>
      ${near ? `<path class="grid" d="M${px(near.x)} ${top}V${low}"/>` : ''}
      <path d="${line(p => p.scores[chosen])}" stroke="${ONE}"/><path d="${line(p => p.all)}" stroke="${ALL}"/>`;
  }
}
