// Checks the panel's states and features on the fake Lichess page (served with Lichess's isolation headers):
// the screens before and during the download, the settings, the memory and the analysis in advance, Ctrl+Space.
// Usage: node test/features.mjs outDir   (TOBY_FRESH=1: start from an empty browser profile, so the download screens show)
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const ext = path.resolve(here, '../dist');
const out = path.resolve(process.argv[2] || path.join(here, 'out'));
mkdirSync(out, { recursive: true });
const profile = path.join(out, process.env.TOBY_FRESH ? 'profile-fresh' : 'profile');
if (process.env.TOBY_FRESH) rmSync(profile, { recursive: true, force: true });

const fakeJs = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text;
const fakeHtml = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const ctx = await chromium.launchPersistentContext(profile, {
  channel: 'chromium', headless: true, viewport: { width: 1180, height: 640 }, deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])],
});
await ctx.route('https://lichess.org/**', r => r.request().url().endsWith('/fake.js')
  ? r.fulfill({ contentType: 'text/javascript', body: fakeJs })
  : r.fulfill({ contentType: 'text/html', body: fakeHtml, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } }));
const page = ctx.pages()[0] || await ctx.newPage();
const res = {};
const panel = async () => { for (let i = 0; i < 100; i++) { const f = page.frames().find(f => f.url().endsWith('/panel.html')); if (f) return f; await page.waitForTimeout(200); } };
const tools = async name => {
  const b = await page.evaluate(() => { const r = document.querySelector('.analyse__tools').getBoundingClientRect(); return { x: r.x - 40, y: r.y, width: r.width + 40, height: 300 }; });
  await page.screenshot({ path: `${out}/${name}.png`, clip: b });
};
const view = f => f.evaluate(() => ({
  msg: document.querySelector('.msg').hidden ? null : document.querySelector('.msg').innerText.replace(/\s+/g, ' '),
  rows: document.querySelectorAll('tbody tr.row').length, pending: document.querySelectorAll('tbody tr.row.est').length, own: document.querySelectorAll('tbody tr:not(.est):not(.provisional) .bar').length,
  provisional: document.querySelectorAll('tbody tr.provisional').length, es: document.querySelector('.es').textContent,
  first: (document.querySelector('tbody tr td.c') || {}).textContent, ply: +document.querySelector('tbody').dataset.ply, elos: document.querySelector('.elos').textContent, threads: document.documentElement.dataset.threads, isolated: crossOriginIsolated }));
async function until(f, test, ms = 600000) { const t0 = Date.now(); for (;;) { const v = await view(f); if (test(v)) return { ...v, ms: Date.now() - t0 }; if (Date.now() - t0 > ms) return { ...v, timeout: true }; await page.waitForTimeout(100); } }

await page.goto('https://lichess.org/analysis?theme=dark&kind=broadcast&ply=4');
let f = await panel();
await page.waitForTimeout(1500);
let v = await view(f);
if (v.msg && /Download/.test(v.msg)) {
  await tools('1_before_download');
  await f.click('.msg .btn');
  await page.waitForTimeout(1200);
  await tools('2_downloading');
}
res.first = await until(f, v => v.ply === 4 && v.own >= 1 && !v.pending && !v.provisional);
// let the analysis in advance run (the next 2 positions, and Deepening)
await page.waitForTimeout(+(process.env.TOBY_AHEAD_WAIT || 40000));
await tools('3_analysed');

// memory and analysis in advance: step forward (the first steps from memory, the next ones analysed then), and back
await page.waitForTimeout(500);
const t0 = Date.now();
for (let ply = 5; ply <= 9; ply++) {
  await page.evaluate(p => window.fakeGo(p), ply);
  res['ply' + ply] = await until(f, v => v.ply === ply && v.own >= 1 && !v.pending && !v.provisional);
}
res.stepping_ms_total = Date.now() - t0;
await page.evaluate(() => window.fakeGo(4));
res.back_to_4 = await until(f, v => v.ply === 4 && v.own >= 1 && !v.pending && !v.provisional);


// Ctrl+Space plays Toby's move (the most likely one)
const before = res.back_to_4.first;
await page.locator('body').click({ position: { x: 5, y: 5 } });
await page.keyboard.press('Control+Space');
await page.waitForTimeout(800);
res.ctrl_space = { expected: before, played: await page.evaluate(() => document.querySelector('.analyse__moves move.active').textContent) };

// the right arrow held down: a new position every 400 ms, from ply 10 to 16; how long after the last step until ply 16 is shown, then complete
for (let ply = 10; ply <= 16; ply++) { await page.evaluate(p => window.fakeGo(p), ply); await page.waitForTimeout(400); }
const tFast = Date.now();
res.fast_first = await until(f, v => v.ply === 16);
res.fast_first.ms = Date.now() - tFast;
res.fast_done = await until(f, v => v.ply === 16 && v.own >= 1 && !v.pending && !v.provisional);
res.fast_done.ms = Date.now() - tFast;

// the settings
await f.click('.gear');
await page.waitForTimeout(500);
await tools('4_settings_dark');
await f.click('.seg[data-set="lines"] button[data-v="5"]');
await f.click('.seg[data-set="mode"] button[data-v="fixed"]');
res.after_settings = await until(f, v => v.own >= 1 && !v.pending && !v.provisional);
await f.click('.gear');
await page.waitForTimeout(400);
await tools('5_five_lines_fixed');
// light theme, settings open
await page.goto('https://lichess.org/analysis?theme=light&kind=game&ply=10');
f = await panel();
await until(f, v => v.own >= 1 && !v.pending && !v.provisional);
await f.click('.gear');
await page.waitForTimeout(500);
await tools('6_settings_light');
await f.click('.seg[data-set="lines"] button[data-v="3"]');
await f.click('.seg[data-set="mode"] button[data-v="game"]');
await f.click('#on + label');
await page.waitForTimeout(500);
await f.click('.gear');
await page.waitForTimeout(400);
await tools('7_off_light');
res.off = await page.evaluate(() => ({ frameH: document.querySelector('iframe.toby-ext-panel').getBoundingClientRect().height, bar: !!document.querySelector('.toby-ext-gauge') }));
await f.click('#on + label');
console.log(JSON.stringify(res, null, 1));
await ctx.close();
