// The game that `metalpuffer --init-env` writes, played by hand. The rules below are the ones in the
// listing next to it, and the listing is that file's own step function. site/check.mjs compares them.
import {TAU, clamp, mix} from './metal.js';

const KEYS = {ArrowUp: 1, ArrowDown: 2, ArrowLeft: 3, ArrowRight: 4};

export class Game {
  constructor(root, {still, tank}) {
    Object.assign(this, {root, still, tank, idle: 0, owed: 0, rings: 0, aim: null, played: false});
    this.pool = root.querySelector('#pool');
    this.canvas = root.querySelector('#ring');
    this.out = Object.fromEntries(['reward', 'total', 'rings'].map(id => [id, root.querySelector('#'+id)]));
    // Which line of the listing answers for what.
    this.lines = [...root.querySelectorAll('#source span')];
    const line = start => this.lines.findIndex(l => l.textContent.trim().startsWith(start));
    this.say = {1: line('if (a == 1)'), 2: line('else if (a == 2)'), 3: line('else if (a == 3)'), 4: line('else if (a == 4)'),
      paid: line('float rew'), reached: line('if (reached)'), done: line('env_reset')};
    this.reset();
    this.pool.addEventListener('keydown', e => {
      if (!KEYS[e.key]) return;
      e.preventDefault();
      this.take(KEYS[e.key], true);
    });
    this.pool.addEventListener('pointerdown', e => {
      const r = this.pool.getBoundingClientRect(), k = this.inset;
      this.aim = {x: clamp(((e.clientX-r.left)/r.width*2-1)/k, -1, 1), y: clamp(((e.clientY-r.top)/r.height*2-1)/k, -1, 1)};
      this.idle = 0;
      this.played = true;
    });
    this.layout();
  }
  layout() {
    const w = this.pool.clientWidth, dpr = Math.min(devicePixelRatio || 1, 2);
    this.wide = w;
    this.inset = 0.84;        // keep the fish off the walls
    this.canvas.width = this.canvas.height = Math.round(w*dpr);
    this.dpr = dpr;
    this.draw();
  }
  // env_reset. A higher difficulty puts the ring further out, so the first one is a little closer in.
  reset() {
    const angle = Math.random()*TAU, difficulty = this.rings ? 0.9 : 0.6, far = 0.35+0.55*difficulty;
    Object.assign(this, {x: Math.random()*1.6-0.8, y: Math.random()*1.6-0.8, tx: clamp(Math.cos(angle)*far, -0.9, 0.9), ty: clamp(Math.sin(angle)*far, -0.9, 0.9), step: 0, total: 0, trace: []});
    this.trace.push([this.x, this.y]);
  }
  take(a, byHand = false) {
    const before = Math.hypot(this.tx-this.x, this.ty-this.y), speed = 0.08;
    if (byHand) { this.idle = 0; this.aim = null; this.played = true; }
    if (a === 1) this.y = clamp(this.y-speed, -1, 1);
    else if (a === 2) this.y = clamp(this.y+speed, -1, 1);
    else if (a === 3) this.x = clamp(this.x-speed, -1, 1);
    else if (a === 4) this.x = clamp(this.x+speed, -1, 1);
    const d = Math.hypot(this.tx-this.x, this.ty-this.y), reached = d < 0.14;
    let reward = before-d-0.01;
    ++this.step;
    if (reached) reward += 1;
    this.total += reward;
    this.trace.push([this.x, this.y]);
    if (a === 3) this.face = -0.95;
    if (a === 4) this.face = 0.95;
    this.pitch = a === 1 ? 0.75 : a === 2 ? -0.75 : 0;
    this.out.reward.textContent = `${reward < 0 ? '−' : '+'}${Math.abs(reward).toFixed(2)}`;
    this.out.total.textContent = `${this.total < 0 ? '−' : ''}${Math.abs(this.total).toFixed(2)}`;
    const {say} = this, lit = [say[a], say.paid, ...(reached ? [say.reached] : []), ...(reached || this.step >= 64 ? [say.done] : [])];
    this.lines.forEach((l, i) => l.classList.toggle('on', lit.includes(i)));
    clearTimeout(this.fade);
    this.fade = setTimeout(() => this.lines.forEach(l => l.classList.remove('on')), 260);
    if (reached || this.step >= 64) {
      if (reached) {
        this.out.rings.textContent = ++this.rings;
        if (this.tank) { this.tank.puffOut(); this.tank.fish.vp += 9; }
      }
      this.aim = null;
      const {x, y} = this;
      this.reset();
      if (reached) { this.x = x; this.y = y; this.trace = [[x, y]]; }   // carry on from here, so the fish does not jump
    }
  }
  toward(x, y) {
    const dx = x-this.x, dy = y-this.y;
    return Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? 3 : 4) : (dy < 0 ? 1 : 2);
  }
  frame(dt) {
    this.idle += dt;
    this.owed += dt;
    if (this.aim) {
      if (this.owed > 0.11) {
        this.owed = 0;
        if (Math.hypot(this.aim.x-this.x, this.aim.y-this.y) < 0.075) this.aim = null;
        else this.take(this.toward(this.aim.x, this.aim.y));
      }
    } else if (!this.still && this.idle > (this.played ? 7 : 1.2) && this.owed > 0.34) {
      this.owed = 0;           // nobody is playing, so it shows how
      this.take(this.toward(this.tx, this.ty));
    }
    this.place();
    this.draw();
  }
  // Tell the big fish where to be: it is the player.
  place() {
    if (!this.tank) return;
    const r = this.pool.getBoundingClientRect(), k = r.width/2*this.inset, x0 = r.left+scrollX+r.width/2, y0 = r.top+scrollY+r.height/2;
    const area = this.tank.areas.find(a => a.id === 'game');
    this.tank.steer = {steer: true, area, x: x0+this.x*k, y: y0+this.y*k, size: r.width*0.074, puff: mix(0.22, 0.95, clamp(this.total)), face: this.face ?? 0.9, pitch: this.pitch ?? 0};
    this.tank.ring = {x: x0+this.tx*k, y: y0+this.ty*k, size: k*0.15, heat: 0.95, page: area};
  }
  draw() {
    const {canvas, dpr, wide, inset} = this, pen = canvas.getContext('2d'), k = wide/2*inset, at = ([x, y]) => [wide/2+x*k, wide/2+y*k];
    pen.setTransform(dpr, 0, 0, dpr, 0, 0);
    pen.clearRect(0, 0, wide, wide);
    // The way so far, and the way left to go.
    pen.lineCap = pen.lineJoin = 'round';
    pen.strokeStyle = '#16110666';
    pen.lineWidth = 3;
    pen.beginPath();
    for (const p of this.trace) pen.lineTo(...at(p));
    pen.stroke();
    pen.setLineDash([2, 9]);
    pen.beginPath();
    pen.moveTo(...at([this.x, this.y]));
    pen.lineTo(...at([this.tx, this.ty]));
    pen.stroke();
    pen.setLineDash([]);
    if (!this.tank) {          // no WebGL: a plain fish and ring
      pen.lineWidth = 6;
      pen.strokeStyle = '#1f4c9a';
      pen.beginPath(); pen.arc(...at([this.tx, this.ty]), k*0.14, 0, TAU); pen.stroke();
      pen.fillStyle = '#161106';
      pen.beginPath(); pen.arc(...at([this.x, this.y]), k*0.08, 0, TAU); pen.fill();
    }
  }
}
