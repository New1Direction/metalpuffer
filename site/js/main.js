// Puts the page together. Every scene is an extra: the text, the commands and the links work without it.
import {clamp, screen} from './metal.js';
import {Tank} from './tank.js';

const $ = (query, from = document) => from.querySelector(query);

// ---- Motion ----
// If the computer asks for less motion the page keeps still, and says how to start the fish. Everybody else
// can stop it at the foot of the page.
let still = matchMedia('(prefers-reduced-motion: reduce)').matches;
const motion = [...document.querySelectorAll('.motion')], turn = to => {
  still = to;
  for (const s of drawn) { s.still = still; if (s.board) s.board.still = still; }
  for (const m of motion) $('button', m).textContent = still ? 'Let the fish swim' : 'Keep the fish still';
};

// ---- Copy buttons ----
for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => {
  const text = $('code', b.parentElement).textContent;
  try {
    await navigator.clipboard.writeText(text);
    b.textContent = 'Copied';
  } catch {
    getSelection().selectAllChildren($('code', b.parentElement));
    b.textContent = 'Selected';
  }
  setTimeout(() => { b.textContent = 'Copy'; }, 1600);
});

// When frames come slowly for a while, draw fewer dots rather than fewer frames.
const drawn = new Set();
let slow = 0;
const keepUp = seconds => {
  slow = seconds > 0.03 ? slow+1 : Math.max(0, slow-2);
  if (slow < 50 || screen.quality < 0.45 || window.filming) return;
  slow = 0;
  screen.quality *= 0.75;
  for (const s of drawn) s.layout();
};

// ---- The fish ----
let tank;
try {
  tank = new Tank($('#tank'), {still});
} catch (error) {
  console.info('No fish today:', error.message);
}
if (tank) {
  drawn.add(tank);
  for (const m of motion) {
    m.hidden = !still && !m.closest('footer');
    $('button', m).addEventListener('click', () => turn(!still));
  }
  turn(still);
  const place = () => tank.layout();
  new ResizeObserver(place).observe(document.body);
  addEventListener('resize', place);
  document.fonts?.ready.then(place);
  tank.load('engine/letters.gz').then(() => document.documentElement.classList.add('metal'), e => console.info('No steel letters:', e.message));

  addEventListener('pointermove', e => { if (e.pointerType !== 'touch') tank.pointer = {x: e.pageX, y: -e.pageY, screen: e.clientY}; }, {passive: true});
  addEventListener('scroll', () => { if (tank.pointer) tank.pointer.y = -(tank.pointer.screen+scrollY); }, {passive: true});
  for (const e of document.querySelectorAll('button.spot')) {
    e.addEventListener('pointerdown', () => tank.press(true));
    e.addEventListener('keydown', k => { if ((k.key === ' ' || k.key === 'Enter') && !k.repeat) tank.press(true); });
    e.addEventListener('keyup', () => tank.press(false));
  }
  // Reaching for a star puffs it up too.
  for (const e of document.querySelectorAll('.star')) {
    e.addEventListener('pointerenter', () => tank.press(true));
    e.addEventListener('pointerleave', () => tank.press(false));
  }
  for (const type of ['pointerup', 'pointercancel', 'blur']) addEventListener(type, () => tank.press(false));

  let last = performance.now();
  const frame = now => {
    requestAnimationFrame(frame);         // first, so that one bad frame cannot stop the rest
    const dt = clamp((now-last)/1000, 0, 0.1);
    last = now;
    keepUp(dt);
    tank.frame(dt);
  };
  requestAnimationFrame(frame);
  // Tests and the picture tools drive the scene themselves.
  window.tank = tank;
}

// ---- The other scenes ----
// Each one loads when it comes near, runs only while it can be seen, and may fail on its own.
const scene = (query, file, name, begin) => {
  const root = $(query);
  let it, shown = false, last = 0;
  const frame = now => {
    if (!shown) return;
    requestAnimationFrame(frame);
    const dt = clamp((now-last)/1000, 0, 0.1);
    last = now;
    it.frame(dt);
  };
  const go = () => { if (it && shown) { last = performance.now(); requestAnimationFrame(frame); begin?.(it); } };
  const near = new IntersectionObserver(async ([e]) => {
    if (!e.isIntersecting) return;
    near.disconnect();
    try {
      const made = new (await import(file))[name](root, {still, tank});
      await made.ready;
      new ResizeObserver(() => made.layout()).observe(root);
      it = window[name.toLowerCase()] = made;
      drawn.add(made);
      go();
    } catch (error) {
      root.classList.add('plain');
      console.info(`No ${name}:`, error.message);
    }
  }, {rootMargin: '60%'});
  near.observe(root);
  new IntersectionObserver(([e]) => { const was = shown; shown = e.isIntersecting; if (shown && !was) go(); }, {threshold: 0.02}).observe(root);
};
// Training waits until the rack of fish is on the screen, so that nobody misses the start.
scene('#learn', './school.js', 'School', school => {
  if (school.watched) return;
  school.watched = new IntersectionObserver(([e]) => { if (e.isIntersecting && !school.workers) school.start(); }, {threshold: 0.3});
  school.watched.observe(school.canvas);
});
scene('#game', './game.js', 'Game');
scene('#walk', './walk.js', 'Walk');

// ---- Stars ----
fetch('https://api.github.com/repos/New1Direction/metalpuffer').then(r => r.ok ? r.json() : null).then(repo => {
  if (!Number.isFinite(repo?.stargazers_count)) return;
  const n = repo.stargazers_count;
  for (const e of document.querySelectorAll('[data-stars]')) e.textContent = n.toLocaleString('en');
  // Flat at none, a full ball at a thousand.
  if (tank) { tank.stars = clamp(0.25+Math.log10(1+n)/3*0.95, 0.2, 1.2); tank.layout(); }
}).catch(() => {});
