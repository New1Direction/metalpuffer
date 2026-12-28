// The big fish and the steel letters. They live on one clear canvas that lies over the whole page, so
// the fish can swim down it as you scroll, and its shadow falls on the text.
//
// Lengths are CSS pixels. x runs right and y runs up from the top left corner of the page, so everything
// on the page has a negative y. z comes out of the screen.
import {clamp, context, density, mat4, mix, smooth} from './metal.js';
import {Fish} from './fish.js';
import {Letters} from './letters.js';
import {Bubbles, Hoop, Shadow, Soft, lay} from './parts.js';

const OVER = 0.07;      // extra canvas above and below the window, for fast scrolling
const MOST = 3.6e6;     // pixels. Steel hides a little softness, and laptops keep cool
const WITH = 0.93;      // how much of the scrolling carries the fish along. It swims the rest
const linear = rgb => rgb.map(v => (v/255)**2.2);
const spring = (thing, key, speed, want, stiff, damp, dt) => {
  thing[speed] += (stiff*(want-thing[key])-damp*thing[speed])*dt;
  thing[key] += thing[speed]*dt;
};
// A smooth line through some points that never swings past one of them.
const through = (at, values) => {
  const last = at.length-1, rise = i => (values[i+1]-values[i])/(at[i+1]-at[i]);
  const slope = values.map((_, i) => { const a = i && rise(i-1), b = i < last && rise(i); return a*b > 0 ? 2*a*b/(a+b) : 0; });
  return x => {
    const i = at.findIndex(v => v > x);
    if (i < 1) return values[i ? last : 0];
    const h = at[i]-at[i-1], t = (x-at[i-1])/h, u = 1-t;
    return values[i-1]*(1+2*t)*u*u+values[i]*(3-2*t)*t*t+h*t*u*(slope[i-1]*u-slope[i]*t);
  };
};

export class Tank {
  constructor(canvas, {still = false} = {}) {
    this.canvas = canvas;
    this.still = still;           // no motion, for people who asked for less of it
    this.gl = context(canvas);
    this.big = new Fish(this.gl, 72);
    this.shadow = new Shadow(this.gl);
    this.hoop = new Hoop(this.gl);
    this.bubbles = new Bubbles(this.gl);
    this.soft = new Soft(this.gl);
    this.fish = {x: 0, y: 0, vx: 0, vy: 0, size: 100, vs: 0, puff: 0, vp: 0, face: 1, pitch: 0, show: 1, swim: 0, gulp: 0};
    this.pointer = null;
    this.held = false;
    this.stars = 0.55;            // how puffed up the last fish is. See main.js
    this.steer = null;            // where the game section wants the fish, and its target
    this.ring = null;
    this.time = 0;
    this.flow = 0;                // how fast the scrolling carries the fish down the page
    this.rush = 0;                // how hard it swims
    this.wake = 0;                // how far it has come since its last bubble
    this.words = [];
    this.hoops = [];
    canvas.addEventListener('webglcontextlost', () => { this.lost = true; document.documentElement.classList.remove('metal'); });
    this.layout();
  }
  async load(url) {
    this.letters = await Letters.load(this.gl, url);
    this.layout();
    this.time = 0;
  }

  // Read where everything is on the page. Call this again when that changes.
  layout() {
    const top = scrollY, at = e => { const r = e.getBoundingClientRect(); return {x: r.left+scrollX, y: r.top+top, w: r.width, h: r.height}; };
    // On a phone the address bar comes and goes while scrolling. That is not worth a new canvas.
    const wide = document.documentElement.clientWidth, bar = wide === this.wide && wide < 1000 && Math.abs(innerHeight-this.tall) < 170;
    this.wide = wide;
    this.tall = bar ? Math.max(this.tall, innerHeight) : innerHeight;
    this.over = Math.round(this.tall*OVER);
    const h = this.tall+2*this.over, dpr = density(this.wide, h, MOST);
    if (this.canvas.width !== Math.round(this.wide*dpr) || this.canvas.height !== Math.round(h*dpr)) {
      this.canvas.width = Math.round(this.wide*dpr);
      this.canvas.height = Math.round(h*dpr);
      this.canvas.style.width = `${this.wide}px`;
      this.canvas.style.height = `${h}px`;
    }
    this.areas = [...document.querySelectorAll('section, footer')].map(e => {
      const rgb = getComputedStyle(e).backgroundColor.match(/[\d.]+/g).slice(0, 3).map(Number), page = linear(rgb);
      return {...at(e), id: e.id, element: e, page, dark: 1-smooth(0.02, 0.42, 0.21*page[0]+0.72*page[1]+0.07*page[2])};
    });
    // Some places are only there on wide screens, and some only on narrow ones.
    this.spots = [...document.querySelectorAll('[data-fish]')].filter(e => e.getClientRects().length).map(e => {
      const b = at(e), area = this.areas.find(a => a.element.contains(e)), {puff, hide = false, grow = 1} = JSON.parse(e.dataset.fish);
      return {puff, hide, area, x: b.x+b.w/2, y: b.y+b.h/2, size: Math.max(Math.min(b.w/2.75, b.h/2.25)*grow, 20)};
    });
    // Letters over the headline.
    if (this.letters) {
      const old = this.words.flatMap(w => w.letters);
      this.words = [...document.querySelectorAll('h1 span')].map(e => {
        const b = at(e), set = this.letters.set(e.textContent), size = Math.min(b.h, b.w);
        return {x: b.x, y: b.y+b.h, size, width: set.width*size, letters: set.letters.map(l => ({...l,
          puff: 0, vp: 0, dx: 0, dy: 0, vx: 0, vy: 0, yaw: 0, vyaw: 0, lean: 0, vlean: 0}))};
      });
      this.words.flatMap(w => w.letters).forEach((l, i) => { if (old[i]) Object.assign(l, old[i], {x: l.x, width: l.width}); });
    }
    // Five hoops beside the five rules.
    const list = document.querySelector('.gates');
    if (list) {
      const rows = [...list.children].map(at), all = at(list), narrow = this.wide < 700;
      const size = Math.min(all.w*(narrow ? 0.19 : 0.08), rows[0].h*0.235, 112);
      this.hoops = rows.map((r, i) => ({x: all.x+all.w*(narrow ? 0.81 : 0.76), y: r.y+r.h*0.40, size, heat: this.hoops[i]?.heat ?? 0}));
    }
    const pool = document.querySelector('#pool');
    this.pool = pool && at(pool);
    this.route = this.plan(at);
  }

  // The way down the page. The fish is at each of these stops when the middle of the window gets there, so
  // it is always in sight. The stops are in open water: beside the text, or in front of a picture.
  plan(at) {
    const {wide, tall, hoops} = this, foot = this.areas.at(-1), end = foot.y+foot.h-tall/2, lens = tall*2.18, stops = [];
    const stop = (read, x, y, size, puff = 0.9) => {
      read = Math.max(read, (stops.at(-1)?.read ?? 0)+1);
      stops.push({read, x, off: y-read, size, puff});
    };
    // It floats above the page, so it looks further from the middle than it is. Here x is where it should look.
    const lie = (x, size) => wide/2+(x-wide/2)*(1-1.45*size/lens);
    const swim = (x, size, from, to = from) => { for (const y of new Set([from, to])) stop(y, lie(x, size), y, size); };
    // With no column to spare it keeps to the right edge, half out of sight while you read.
    const narrow = wide <= 900, margin = at(document.querySelector('.head')).x;
    const edge = narrow ? clamp(wide*0.13, 46, 74) : clamp(margin*0.8, 36, 60), shore = narrow ? wide+edge*0.42 : wide-margin*0.62;
    for (const a of this.areas) {
      const find = q => at(a.element.querySelector(q)), low = q => q.y+q.h, spot = this.spots.find(s => s.area === a);
      if (!stops.length) {
        stop(tall/2, spot.x, spot.y, spot.size, spot.puff);
        if (narrow) swim(shore, edge, tall*0.72);
        continue;
      }
      if (a.id === 'start') {                                 // the last stop, by the star button
        if (narrow) {
          swim(shore, edge, a.y);
          stop(end-tall*0.17, lie(shore, edge), spot.y, edge);
          stop(end, spot.x, spot.y, spot.size, this.stars);
        } else {
          const sky = find('.more').y-end+tall/2, size = Math.min(spot.size, sky*0.56);
          stop(Math.min(spot.y, end-tall*0.1), spot.x, spot.y, spot.size, this.stars);
          stop(end, spot.x, end+(Math.max(sky/2, spot.y-end+tall/2)-tall/2)*(1-1.45*size/lens), size, this.stars);
        }
        break;
      }
      const ink = document.createRange(), title = find('h2'), text = find('.head > div');
      ink.selectNodeContents(a.element.querySelector('h2'));
      const right = Math.max(...[...ink.getClientRects()].map(r => r.right))+scrollX, gap = (narrow ? wide : text.x)-right;
      // The way out of a section is beside the small print and the commands at its end.
      const print = [...a.element.querySelectorAll(':scope > .small, :scope > .command')].map(at), rest = wide-Math.max(...print.map(q => q.x+q.w));
      const [away, big] = narrow ? [shore, edge] : [wide-rest/2, clamp(rest*0.4, 40, 88)];
      if (a.id === 'rules') {
        // It waits by the title, or under the text on a phone. Then down through the hoops.
        const first = hoops[0], last = hoops.at(-1), {size} = first, by = gap > 150;
        const wait = this.wait = by ? {x: right+gap/2, y: title.y+title.h*0.45, size: Math.min(size*1.2, gap*0.36), puff: 0.95} :
          {x: wide*0.74, y: (low(text)+find('.gates').y)/2, size: size*1.15, puff: 0.95};
        if (by) stop(wait.y-tall*0.05, wait.x, wait.y, wait.size);
        if (narrow) swim(shore, edge, by ? text.y : a.y, low(text)-edge);
        else stop(low(text)+8, wait.x, low(text)+8, wait.size*0.85);
        if (!by) stop(wait.y, wait.x, wait.y, wait.size);
        stop(first.y-size*1.4, first.x, first.y-size*1.4, size);
        stop(last.y+size*2, last.x, last.y+size*2, size);
      } else if (narrow) swim(shore, edge, a.y, low(text));
      else {                                                  // over the text, then down between the two columns
        const lane = clamp(gap*0.36, 30, 76);
        swim(text.x+text.w*0.52, clamp((text.y-a.y)*0.36, 56, 112), (a.y+text.y)/2);
        swim(right+gap/2, lane, text.y-lane*0.7, low(text));
      }
      if (a.id === 'learn') {                                 // in front of the school
        swim(wide/2, clamp(wide*0.05, 52, 84), spot.y);
        swim(shore, edge, find('.console').y, low(find('.console')));
      } else if (a.id === 'walk') {
        const track = find('.track');
        if (spot) {                                           // over their heads, a while beside them, then past their feet
          stop(track.y+track.h*0.17, wide*0.27, track.y+track.h*0.08, spot.size*0.85);
          stop(spot.y+tall*0.05, spot.x, spot.y, spot.size);
          stop(spot.y+tall*0.24, spot.x, spot.y+tall*0.05, spot.size);
          swim(away, big, track.y+track.h*0.95);
        } else for (const k of [0, 0.6]) stop(track.y+track.h*k, wide*0.76, track.y+track.h*0.04, edge*0.9);   // in the sky above them
      } else if (a.id === 'people') {
        const crowd = find('picture');
        if (narrow) swim(wide*0.8, edge, crowd.y, crowd.y+crowd.h*0.4);
        else { swim(wide*0.17, 88, crowd.y+crowd.h*0.42); swim(away, big, crowd.y+crowd.h*0.94); }
      }
      if (narrow) swim(away, big, print.at(-1).y-edge, low(a)-tall*0.1);
      else swim(away, big, low(a)-tall*0.13);
    }
    const read = stops.map(s => s.read);
    return Object.fromEntries(['x', 'off', 'size', 'puff'].map(k => [k, through(read, stops.map(s => s[k]))]));
  }

  // Where the fish should be now, and what it does there.
  goal() {
    const {pool, route, hoops, tall} = this, read = scrollY+tall/2, area = this.areas.find(a => read < a.y+a.h) ?? this.areas.at(-1);
    const seen = pool && Math.min(scrollY+tall, pool.y+pool.h)-Math.max(scrollY, pool.y);
    if (this.steer && seen > pool.h*0.45 && this.steer.y > scrollY && this.steer.y < scrollY+tall) return this.steer;
    if (this.still) {        // no swimming: it is simply there, in the sections that have a place for it
      const place = area.id === 'rules' ? this.wait : this.spots.find(s => s.area === area);
      return {...(place ?? {x: this.wide*0.86, y: area.y+area.h*0.3, size: 60, puff: 0.5, hide: true}), area};
    }
    const g = {area, x: route.x(read), y: read+route.off(read), size: route.size(read), puff: route.puff(read)};
    if (g.y > hoops[0].y-hoops[0].size*2 && g.y < hoops.at(-1).y+hoops[0].size*2) {
      // Nose first through the hoops. Only a flat fish fits.
      const near = Math.min(...hoops.map(h => Math.abs(h.y-g.y)))/hoops[0].size;
      g.puff = mix(0.03, g.puff, smooth(1.25, 1.95, near));
      g.dive = smooth(2.3, 1.2, near);
    }
    return g;
  }

  press(down) {
    if (down && !this.held) this.fish.gulp = 1;
    if (!down && this.held) this.puffOut();
    this.held = down;
  }
  // Breathing out: bubbles, and a small kick backwards.
  puffOut() {
    const f = this.fish, right = f.face >= 0 ? 1 : -1, n = this.still ? 0 : 9;
    for (let i = 0; i < n; ++i) this.bubbles.add(f.x+right*f.size*1.05, f.y-f.size*0.1, f.size*1.6, f.size*(0.03+Math.random()*0.10), right*(160+Math.random()*260), (Math.random()-0.3)*120);
    f.vx -= right*220;
    f.vp -= 3.5;
  }

  // `moved` is how far the page was scrolled in this time.
  step(dt, moved) {
    this.time += dt;
    const f = this.fish, g = this.goal(), t = this.time;
    // On a phone it hides at the edge while you read, and comes out when you scroll.
    const shy = g.x > this.wide-g.size*0.2 ? g.size*1.25*smooth(0.8, 5, this.rush) : 0;
    const dive = g.dive != null, wantX = g.x-shy, wantY = -g.y+(this.still || dive ? 0 : Math.sin(t*1.25)*g.size*0.055);
    if (!this.settled || this.still) {
      Object.assign(f, {x: wantX, y: wantY, size: g.size, vx: 0, vy: 0, vs: 0, show: g.hide ? 0 : 1, puff: this.still ? this.fill(g) : 0});
      if (!this.still && this.areas[0] === g.area && this.letters) f.x = -g.size*3;   // the entrance
      this.settled = true;
    }
    // The scrolling carries it along, or a quick flick would leave it behind.
    const along = g.steer || this.still ? 0 : moved*WITH;
    f.y -= along;
    this.flow += (along/Math.max(dt, 1e-4)-this.flow)*Math.min(1, dt*12);
    // After a long jump, come in from just off the screen.
    const far = wantY-f.y, limit = this.tall*0.8;
    if (Math.abs(far) > limit) f.y = wantY-Math.sign(far)*limit;
    const pull = dive ? 60 : g.steer ? 70 : 19, drag = dive ? 15 : g.steer ? 14 : 7.2;
    spring(f, 'x', 'vx', wantX, pull, drag, dt);
    spring(f, 'y', 'vy', wantY, pull, drag, dt);
    spring(f, 'size', 'vs', g.size, 26, 9.5, dt);
    const down = this.flow-f.vy, speed = Math.hypot(f.vx, down), rush = this.rush = speed/Math.max(f.size, 60);
    // A pufferfish cannot swim fast while it is puffed up.
    const slim = dive || g.steer ? 1 : 1-0.70*smooth(1.5, 9, rush);
    spring(f, 'puff', 'vp', this.fill(g)*slim+(this.held ? 0.30 : 0), dive ? 170 : 95, dive ? 21 : 10.5, dt);
    f.puff = Math.max(f.puff, -0.02);
    f.show += ((g.hide ? 0 : 1)-f.show)*Math.min(1, dt*(g.hide ? 3.5 : 7));
    f.gulp += ((this.held ? 1 : 0)-f.gulp)*Math.min(1, dt*9);
    f.swim += dt*(5+Math.min(rush, 9)*4.2);
    // Swimming hard leaves a trail of bubbles.
    this.wake += speed*dt;
    if (this.wake > 64 && rush > 2 && !g.steer && !this.still) {
      this.wake = 0;
      this.bubbles.add(f.x-f.vx/speed*f.size*1.2, f.y+down/speed*f.size*1.2, f.size*1.4, 2+f.size*Math.random()**2*0.13, (Math.random()-0.5)*150, 0);
    }
    // Which way it looks. 1 is right, -1 is left, and 0 is straight at you.
    let face = g.face ?? 0.9, pitch = 0;
    if (Math.abs(down) > 40) this.way = -Math.sign(down);
    if (Math.abs(f.vx) > 40) this.side = Math.sign(f.vx);
    if (dive) { face = 0.8; pitch = (this.way ?? -1)*mix(0.75, 1.45, g.dive); }
    else if (rush > 1.1 && !g.steer) { face = (this.side ?? 1)*0.85; pitch = -Math.atan2(down, Math.abs(f.vx)+f.size)*0.8; }
    else if (g.x > this.wide-f.size*0.2) face = -0.9;        // from the edge of a phone it looks in
    else if (this.pointer && !g.steer) {
      const dx = this.pointer.x-f.x, dy = this.pointer.y-f.y;
      face = clamp(dx/(f.size*2.2), -1, 1)*0.96;
      pitch = clamp(dy/(this.tall*1.1), -0.35, 0.35);
    } else if (!g.steer) face = 0.55+0.45*Math.sin(t*0.35);
    if (g.steer) { face = g.face ?? f.face; pitch = g.pitch ?? 0; }
    const ease = 1-Math.exp(-dt*(g.steer || dive ? 9 : 5.5));
    f.face += (face-f.face)*ease;
    f.pitch += (pitch-f.pitch)*ease;
    this.bubbles.step(dt);
    for (const h of this.hoops) h.heat += ((dive && -h.y > f.y-h.size*0.2 ? 0.92 : 0)-h.heat)*Math.min(1, dt*4);
    this.stepLetters(dt);
  }
  fill(g) { return g.puff === 'stars' ? this.stars : g.puff; }

  stepLetters(dt) {
    const f = this.fish, sunk = smooth(0.18, 0.72, scrollY/this.tall);
    for (const w of this.words) for (const l of w.letters) {
      const x = w.x+(l.x+l.width/2)*w.size, y = -w.y+w.size/2;
      // Each letter fills as the fish goes by, and goes flat again as the page scrolls away.
      if (f.x > x-w.size*0.4 || this.time > 3.2 || this.still) l.go = true;
      const want = (l.go ? 1 : 0)*(1-sunk)+(this.held && !sunk ? 0.22 : 0);
      // A puffed up fish leans on its neighbours.
      const dx = x-f.x, dy = y-f.y, d = Math.hypot(dx, dy) || 1, reach = f.size*(0.55+0.62*Math.max(f.puff, 0))+w.size*0.42;
      const push = f.show*Math.max(0, reach-d)*0.34;
      if (this.still) { Object.assign(l, {puff: want, dx: 0, dy: 0, yaw: 0, lean: 0}); continue; }
      spring(l, 'puff', 'vp', want, 105, 11.5, dt);
      spring(l, 'dx', 'vx', dx/d*push*0.8, 90, 9, dt);
      spring(l, 'dy', 'vy', dy/d*push*0.45, 90, 9, dt);
      const tx = this.pointer ? clamp((this.pointer.x-x)/this.wide, -1, 1)*0.10 : 0, ty = this.pointer ? clamp((this.pointer.y-y)/this.tall, -1, 1)*0.08 : 0;
      spring(l, 'yaw', 'vyaw', tx-dx/d*push/w.size*0.9, 60, 7, dt);
      spring(l, 'lean', 'vlean', -ty+dy/d*push/w.size*0.7, 60, 7, dt);
    }
  }

  draw() {
    const {gl, canvas, wide, tall, over, fish: f} = this, top = Math.round(scrollY)-over, h = tall+2*over;
    canvas.style.transform = `translate3d(0, ${top}px, 0)`;
    const lens = tall*2.18, eye = [wide/2, -(top+h/2), lens];
    const view = mat4.times(mat4.perspective(2*Math.atan(h/2/lens), wide/h, lens*0.2, lens*2), mat4.look(eye, [eye[0], eye[1], 0]));
    const seen = (y, r) => y+r > -(top+h) && y-r < -top;

    // Light and page colour where the fish is, blended across the edge between two sections.
    let page = [0, 0, 0], dark = 0, total = 0;
    for (const a of this.areas) {
      const k = smooth(-1, 1, (-f.y-a.y)/f.size)*smooth(-1, 1, (a.y+a.h+f.y)/f.size);
      page = page.map((v, i) => v+a.page[i]*k);
      dark += a.dark*k;
      total += k;
    }
    page = page.map(v => v/Math.max(total, 1e-4));
    dark /= Math.max(total, 1e-4);

    const front = this.areas[0], drawn = this.words.filter(w => seen(-w.y+w.size/2, w.size));
    // While there is nothing to see, one cleared canvas is enough.
    const empty = !drawn.length && !(f.show > 0.02 && seen(f.y, f.size*2)) && !this.bubbles.list.length && ![this.ring, ...this.hoops].some(o => o && seen(-o.y, o.size*2));
    if (empty && this.empty) return;
    this.empty = empty;
    const pose = (w, l) => {
      const m = mat4.pose(w.x+(l.x+l.width/2)*w.size+l.dx, -w.y+w.size/2+l.dy, w.size*(0.015+0.03*l.puff), l.yaw, 0, l.lean, w.size);
      return mat4.times(m, lay(-l.width/2, -0.5, 0, 1, 1));
    };
    // The shadow of the letters goes into a small picture first.
    const word = drawn[0], puffed = drawn.length ? clamp(drawn[0].letters[2].puff) : 0;
    if (word) {
      const pad = word.size*0.4, low = Math.min(...drawn.map(w => -w.y)), high = Math.max(...drawn.map(w => -w.y+w.size));
      this.soft.take({x: word.x-pad, y: low-pad, w: word.width+2*pad, h: high-low+2*pad}, word.size*(0.02+0.085*puffed), fit => {
        for (const w of drawn) for (const l of w.letters) this.letters.shadow(fit, l.char, pose(w, l));
      });
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    if (word) this.soft.draw(view, word.size*(0.01+0.045*puffed), -word.size*(0.012+0.085*puffed), 0.36);
    gl.enable(gl.DEPTH_TEST);
    for (const w of drawn) {
      this.letters.begin(view, {eye, page: front.page, dark: front.dark, size: w.size, middle: [w.x+w.width/2, -w.y+w.size/2], fish: [f.x, f.y, f.size*1.45, f.size*(0.72+0.22*f.puff)*f.show+0.01]});
      for (const l of w.letters) this.letters.draw(l.char, pose(w, l), l.puff);
    }
    // Shadow of the fish, over page and letters alike.
    const size = f.size*(f.show*0.5+0.5), lift = size*1.45, up = clamp(f.puff);
    if (f.show > 0.02 && seen(f.y, f.size*2)) {
      gl.disable(gl.DEPTH_TEST);
      const side = Math.abs(f.face), long = size*mix(0.62, 1.0, side), slope = f.pitch*Math.sign(f.face || 1);
      const s = mat4.times(mat4.pose(f.x+lift*0.16, f.y-lift*0.36, 0, 0, slope), lay(0, 0, 0, long, size*mix(0.56, 0.86, up)));
      this.shadow.draw(view, s, (0.30+0.10*dark)*f.show, -Math.sign(f.face)*1.35*side);
      gl.enable(gl.DEPTH_TEST);
    }
    if (this.ring && seen(-this.ring.y, this.ring.size*2)) {
      const o = this.ring, a = o.page;
      gl.disable(gl.DEPTH_TEST);
      this.shadow.draw(view, lay(o.x+o.size*0.2, -o.y-o.size*0.45, 0, o.size, o.size), 0.30, 0, 1);
      gl.enable(gl.DEPTH_TEST);
      this.hoop.draw(view, mat4.pose(o.x, -o.y, o.size*0.9, Math.sin(this.time*0.9)*0.35, 0, Math.PI/2, o.size), {eye, page: a.page, dark: a.dark, heat: o.heat, thick: 0.16});
    }
    for (const o of this.hoops) if (seen(-o.y, o.size*2)) {
      gl.disable(gl.DEPTH_TEST);
      this.shadow.draw(view, lay(o.x+o.size*0.16, -o.y-o.size*0.78, 0, o.size*0.78, o.size*0.30), 0.24, 0, 1);
      gl.enable(gl.DEPTH_TEST);
      const a = this.areas.find(q => o.y < q.y+q.h);
      this.hoop.draw(view, mat4.pose(o.x, -o.y, o.size*1.45, 0, 0, 0.36, o.size*0.80), {eye, page: a.page, dark: a.dark, heat: o.heat, thick: 0.085});
    }
    if (f.show > 0.02 && seen(f.y, f.size*2)) {
      const yaw = -Math.PI/2+clamp(f.face, -1.05, 1.05)*(Math.PI/2-0.42), rush = Math.min(1, Math.hypot(f.vx, f.vy)/f.size/6);
      const m = mat4.pose(f.x, f.y, lift, yaw, f.pitch, 0, size);
      const swish = this.still ? 0 : Math.sin(f.swim)*(0.16+0.42*rush), flap = this.still ? 0 : Math.sin(f.swim*0.62)*0.22;
      this.big.draw(view, m, {puff: f.puff, swish, flap, gulp: f.gulp, eye, page, size, dark});
    }
    this.bubbles.draw(view, {page, dark});
  }
  frame(dt) {
    if (this.lost) return;
    const moved = scrollY-(this.from ?? scrollY);
    this.from = scrollY;
    // Short steps keep the springs steady when a frame takes long.
    const n = Math.max(1, Math.ceil(dt/0.012));
    for (let i = 0; i < n; ++i) this.step(dt/n, moved/n);
    this.draw();
  }
}
