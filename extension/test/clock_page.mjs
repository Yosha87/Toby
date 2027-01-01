// The clocks on the fake Lichess page, in the real extension: a real bullet game (Lichess pCxoixn5, 1+0), and broadcasts in blitz and classical with one player short of time.
// Each position is read with its clocks and without: the note names the clocks, the moves' results change. The network is downloaded for real.   Usage: node test/clock_page.mjs outDir
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url)), ext = path.resolve(here, '../dist'), out = path.resolve(process.argv[2]); mkdirSync(out, { recursive: true });
const fakeJs = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text, fakeHtml = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const ctx = await chromium.launchPersistentContext(process.env.TOBY_PROFILE || path.join(out, 'profile'), { channel: 'chromium', headless: true, viewport: { width: 1180, height: 640 }, deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])] });
await ctx.route('https://lichess.org/**', r => new URL(r.request().url()).pathname.endsWith('/fake.js') ? r.fulfill({ contentType: 'text/javascript', body: fakeJs })
  : r.fulfill({ contentType: 'text/html', body: fakeHtml, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } }));
const page = ctx.pages()[0] || await ctx.newPage(), panel = () => page.frames().find(f => f.url().startsWith('chrome-extension://') && f.url().endsWith('/panel.html'));
async function read(q) {
  await page.goto('https://lichess.org/analysis?' + new URLSearchParams(q));
  for (let t = 0; t < 1200; t++) {
    const f = panel(); await page.waitForTimeout(250); if (!f || f.isDetached()) continue;
    const s = await f.evaluate(() => { const m = document.querySelector('.msg'); return { msg: m && !m.hidden ? m.textContent : '', rows: [...document.querySelectorAll('tbody tr:not(.provisional)')].map(r => r.innerText.replace(/\s+/g, ' ')), kids: document.querySelectorAll('tbody tr:not(.est) .bar').length, all: document.documentElement.outerHTML.match(/Clocks: White [\d:]+, Black [\d:]+/)?.[0] || '' }; }).catch(() => null);
    if (!s) continue; if (/Download Toby/.test(s.msg)) await f.click('.msg button');
    if (s.rows.length && s.kids >= 3) return s;
  }
  return null;
}
const B = 'c2c3 g8f6 d2d3 e7e6 b1d2 b7b6 g2g3 c8b7 g1f3 h7h5 f1g2 h5h4 e1g1 h4g3 h2g3 f6g4 e2e4 d8f6 d2c4 f6g6 f3h4 g6h5 g2f3 g7g5', secs = [60, 60, 60, 60, 60, 60, 59, 60, 59, 59, 58, 59, 57, 56, 57, 54, 57, 52, 54, 46, 50, 45, 47, 39];
const R = 'e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c6a5 b3c2 c7c5 d2d4 d8c7', clk = (a, b) => R.split(' ').map((_, i) => (i % 2 ? b : a) * 100).join(',');
const tags = tc => JSON.stringify([['White', 'A'], ['Black', 'B'], ['WhiteElo', '2500'], ['BlackElo', '2500'], ['TimeControl', tc]]);
let bad = 0;
for (const [name, q, c, want] of [
  ['bullet 1+0, real game', { kind: 'game', moves: B, speed: 'bullet', tc: '60 0' }, secs.map(s => s * 100).join(','), 'Clocks: White 0:47, Black 0:39'],
  ['bullet 1+0, White has 3 seconds', { kind: 'game', moves: R, speed: 'bullet', tc: '60 0' }, clk(3, 40), 'Clocks: White 0:03, Black 0:40'],
  ['blitz 3+2, White has 6 seconds', { kind: 'broadcast', moves: R, tags: tags('180+2') }, clk(6, 100), 'Clocks: White 0:06, Black 1:40'],
  ['classical, White has 2 minutes', { kind: 'broadcast', moves: R, tags: tags('5400+30') }, clk(120, 3000), 'Clocks: White 2:00, Black 50:00']]) {
  const a = await read(q), b = await read({ ...q, clocks: c }); await page.screenshot({ path: path.join(out, name.replace(/\W+/g, '_') + '.png') });
  const ok = a && b && a.all === '' && b.all === want && a.rows.join() !== b.rows.join(); if (!ok) bad++;
  console.log(ok ? 'ok  ' : 'FAIL', name, '|', b?.all, '\n   without:', a?.rows.slice(0, 3).join(' | '), '\n   with:   ', b?.rows.slice(0, 3).join(' | '));
}
console.log(bad ? `${bad} FAILED` : 'all good'); await ctx.close(); process.exit(bad ? 1 : 0);
