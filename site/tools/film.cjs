// Films the page, one exact frame at a time, however slow the computer is. Needs Playwright.
//
//   python3 -m http.server 8000 -d site &
//   node site/tools/film.cjs shot.json
//
// shot.json: {"url", "size": [w, h], "scale", "fps", "frames", "out": "frames/%04d.png",
//   "scroll": "#learn" or a number, "skip": frames to run before filming, "clip": [x, y, w, h],
//   "hide": css selector, "each": script run before every frame with t in seconds, "ready": script to wait for}
const fs = require('fs'), path = require('path');
const {chromium} = require('playwright');

(async () => {
  const job = JSON.parse(fs.readFileSync(process.argv[2]));
  const browser = await chromium.launch({args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']});
  const page = await browser.newPage({viewport: {width: job.size[0], height: job.size[1]}, deviceScaleFactor: job.scale ?? 1});
  page.on('pageerror', e => console.error('page:', e.message));
  await page.route('https://api.github.com/**', r => r.fulfill({json: {stargazers_count: job.stars ?? 9}}));
  // Time stands still until the next frame is asked for.
  await page.addInitScript(() => {
    window.filming = true;
    let now = 0, queue = [];
    performance.now = () => now;
    window.requestAnimationFrame = f => queue.push(f);
    window.nextFrame = ms => { now += ms; const run = queue; queue = []; for (const f of run) f(now); };
  });
  await page.goto(job.url ?? 'http://127.0.0.1:8000/index.html');
  if (job.hide) await page.addStyleTag({content: `${job.hide} { visibility: hidden !important }`});
  if (job.scroll) await page.evaluate(s => scrollTo({top: typeof s === 'number' ? s : document.querySelector(s).getBoundingClientRect().top+scrollY, behavior: 'instant'}), job.scroll);
  const until = test => page.waitForFunction(test, null, {polling: 20});  // not on animation frames, which stand still
  await until('window.tank?.letters');
  await until(job.ready ?? 'true');
  const step = 1000/job.fps;
  const next = async t => {
    if (job.each) await page.evaluate(`(t => { ${job.each} })(${t})`);
    await page.evaluate(ms => nextFrame(ms), step);
    await until('!window.school?.waiting');
  };
  // Nothing needs drawing until filming starts.
  await page.evaluate(() => { for (const s of [window.tank, window.school, window.walk]) if (s) s.draw = () => {}; });
  for (let i = 0; i < (job.skip ?? 0); ++i) await next(-1);
  await page.evaluate(() => { for (const s of [window.tank, window.school, window.walk]) if (s) delete s.draw; });
  const only = job.only && new Set(job.only);
  fs.mkdirSync(path.dirname(job.out), {recursive: true});
  for (let i = 0; i < job.frames; ++i) {
    await next(i/job.fps);
    if (!only || only.has(i)) await page.screenshot({path: job.out.replace('%04d', String(i).padStart(4, '0')), clip: job.clip && {x: job.clip[0], y: job.clip[1], width: job.clip[2], height: job.clip[3]}, omitBackground: !!job.clear});
  }
  await browser.close();
})();
