#!/usr/bin/env node
// Holds the site to the repository. Run it from anywhere with Node 20 or later: node site/check.mjs
//
//  1. The files copied into site/engine are the repository's own, byte for byte.
//  2. The walkers in the browser build repeat the 100 recorded walking trials.
//  3. The live trainer repeats the recorded MiniGrid runs, policy by policy.
//  4. The game on the page is the one --init-env writes.
//  5. Links and commands on the page point at things that exist.
import {createHash} from 'node:crypto';
import {existsSync, readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';

const site = new URL('.', import.meta.url), root = new URL('..', site);
const read = path => readFileSync(new URL(path, root)), text = path => read(path).toString('utf8');
const mean = a => a.reduce((x, y) => x+y, 0)/a.length;
let failed = 0;
const say = (ok, what) => { console.log(`${ok ? 'PASS' : 'FAIL'}  ${what}`); failed += !ok; };

// 1
for (const [copy, from] of [['walk.mpw', 'examples/metalhuman/results/walk.mpw'], ['mannequin.bin', 'examples/metalhuman/mannequin.bin']]) {
  const [a, b] = [read(`site/engine/${copy}`), read(from)].map(d => createHash('sha256').update(d).digest('hex'));
  say(a === b, `site/engine/${copy} is ${from}`);
}

// 2
{
  const w = (await WebAssembly.instantiate(read('site/engine/walk.wasm'), {})).instance.exports, net = read('site/engine/walk.mpw');
  w.init(1);
  new Uint8Array(w.memory.buffer).set(net, w.staging());
  const loaded = w.load(net.length);
  const rows = text('examples/metalhuman/results/walk-metal.csv').trim().split('\n').slice(1).map(l => l.split(',').map(Number));
  const on = rows.map(r => w.trial(r[0], r[1], 1)), off = rows.map(r => w.trial(r[0], r[1], 0)), gap = Math.max(...on.map((x, i) => Math.abs(x-rows[i][4])));
  say(loaded && on.every(x => x > 0) && gap < 0.05, `${on.filter(x => x > 0).length} of ${rows.length} recorded trials stay up for 20 s, each within ${(gap*100).toFixed(1)} cm of the distance recorded on Metal`);
  say(off.every(x => x <= 0), `with the policy off, ${off.filter(x => x <= 0).length} of ${rows.length} fall`);
}

// 3
{
  const w = (await WebAssembly.instantiate(read('site/engine/train.wasm'), {})).instance.exports;
  const runs = gunzipSync(read('bench/learners/raw/replication/empty-8x8.jsonl.gz')).toString().trim().split('\n').map(l => JSON.parse(l));
  const native = runs.find(r => r.event === 'run' && r.arm === 'population').rows.filter(r => r.type === 'policy'), first = Math.min(...native.map(r => r.seed));
  w.create(512, first, 1000000);
  for (const [decisions, near, alike] of [[24576, 0.01, 0.95], [49152, 0.01, 0.9]]) {
    while (w.decisions(0) < decisions) w.train(0, 512);
    const theirs = native.filter(r => r.steps === decisions).sort((a, b) => a.seed-b.seed).map(r => r.eval_return), ours = theirs.map((_, i) => w.evaluate(i, 100));
    const [a, b] = [mean(ours), mean(theirs)], up = mean(ours.map((x, i) => (x-a)*(theirs[i]-b))), r = up/Math.sqrt(mean(ours.map(x => (x-a)**2))*mean(theirs.map(x => (x-b)**2)));
    say(Math.abs(a-b) < near && r > alike, `after ${decisions.toLocaleString('en')} decisions the average score is ${a.toFixed(3)}, against ${b.toFixed(3)} recorded on Metal. Correlation over the same 512 seeds ${r.toFixed(3)}`);
  }
  const exact = [], played = [];
  for (let i = 0; i < 64; ++i) { exact.push(w.expect(i)); played.push(w.evaluate(i, 256)); }
  say(Math.abs(mean(exact)-mean(played)) < 0.005, `the exact score the page shows, ${mean(exact).toFixed(4)}, matches ${played.length*256} played games, ${mean(played).toFixed(4)}`);
}

// 4
{
  const template = text('src/main.mm').split('\n').map(l => l.match(/^\s*"(.*)\\n"/)?.[1]).filter(l => l != null).map(l => l.replaceAll('\\"', '"').replaceAll('%%', '%'));
  const plain = l => l.replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
  const shown = [...text('site/index.html').match(/<pre id="source"[^>]*>([\s\S]*?)<\/pre>/)[1].matchAll(/<span>([^<]*)\n<\/span>/g)].map(m => '    '+plain(m[1]));
  const at = template.indexOf(shown[0]), lost = shown.filter((l, i) => template[at+i] !== l);
  say(at >= 0 && !lost.length, lost.length ? `the listing differs from src/main.mm at: ${lost[0].trim()}` : `all ${shown.length} lines of the listing are in src/main.mm`);
}

// 5
{
  const page = text('site/index.html'), bad = [];
  for (const [, link] of page.matchAll(/(?:href|src|srcset)="([^"]+)"/g)) {
    const repo = link.match(/^https:\/\/github\.com\/New1Direction\/metalpuffer\/(?:blob|tree)\/main\/([^#]+)/), own = link.match(/^https:\/\/new1direction\.github\.io\/metalpuffer\/(.*)/);
    if (link.startsWith('#')) { if (!page.includes(`id="${link.slice(1)}"`)) bad.push(link); }
    else if (repo) { if (!existsSync(new URL(repo[1], root))) bad.push(link); }
    else if (own) { if (!existsSync(new URL(own[1] || 'index.html', site))) bad.push(link); }
    else if (!/^https?:/.test(link) && !existsSync(new URL(link, site))) bad.push(link);
  }
  const rules = text('Makefile');
  for (const [, code] of page.matchAll(/<code>([^<]*make[^<]*(?:<br>[^<]*)?)<\/code>/g)) {
    const target = code.replace('<br>', '').match(/make (?:-C metalpuffer )?([\w-]+)/)?.[1];
    if (target && !new RegExp(`^${target}:`, 'm').test(rules)) bad.push(`make ${target}`);
  }
  for (const [, flag] of page.matchAll(/(--(?:init-env|env-metal|web))\b/g)) if (!text('src/main.mm').includes(`"${flag}"`)) bad.push(flag);
  say(!bad.length, bad.length ? `not found: ${bad.join(', ')}` : 'every link into the repository, make target and flag on the page exists');
  // The wording rules of bench/reproduce/check_public.py, which only reads Markdown.
  const prose = page.replace(/<!doctype[^>]*>/, '').replace(/<head>[\s\S]*<\/head>/, '').replace(/<(code|pre)\b[\s\S]*?<\/\1>/g, '').replace(/<[^>]+>/g, ' ');
  const hype = prose.match(/\b(fastest|record-breaking|world record|beats?|blazing|ultra-high|unmatched|state-of-the-art)\b|!|\d[\d.,]*\s?[MKB]?\s?(?:SPS|steps\/s|steps per second)/gi) ?? [];
  say(!hype.length, hype.length ? `against the wording rules: ${hype.join(', ')}` : 'the page follows the wording rules in bench/reproduce/check_public.py');
}
process.exit(failed ? 1 : 0);
