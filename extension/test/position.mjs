// Loads the built extension (../dist) in Chromium and opens the fake Lichess page at https://lichess.org/ (served locally by
// request interception: nothing is sent to lichess.org). The network files come from toby.tribychess.org for real.
// One position of a real game at a given rating: the moves the panel shows (Menchik - Graf 1937, 21.Rd7!! by default).
// Usage: node test/position.mjs OUT_DIR [RATING] ["uci moves"]   (after npm run build; EXT_DIR: another built extension, to compare)
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const ext = path.resolve(process.env.EXT_DIR || path.join(here, '../dist'));
const out = path.resolve(process.argv[2] || path.join(here, 'out'));
mkdirSync(out, { recursive: true });
const profile = process.env.TOBY_PROFILE || path.join(out, 'profile');

const fakeJs = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text;
const fakeHtml = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');

const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const ctx = await chromium.launchPersistentContext(profile, {
  channel: 'chromium', headless: true, viewport: { width: 1180, height: 640 }, deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])],
});
await ctx.route('https://lichess.org/**', r => {
  const u = new URL(r.request().url());
  if (u.pathname.endsWith('/fake.js')) return r.fulfill({ contentType: 'text/javascript', body: fakeJs });
  return r.fulfill({ contentType: 'text/html', body: fakeHtml, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': process.env.COEP || 'credentialless' } });
});

const page = ctx.pages()[0] || await ctx.newPage();
const logs = [];
page.on('console', m => logs.push(`[page ${m.type()}] ${m.text()}`));
ctx.on('page', p => p.on('console', m => logs.push(`[${p.url()}] ${m.text()}`)));

const panel = () => page.frames().find(f => f.url().startsWith('chrome-extension://') && f.url().endsWith('/panel.html'));
async function waitPanel(t = 20000) {
  const t0 = Date.now();
  while (Date.now() - t0 < t) { const f = panel(); if (f) return f; await page.waitForTimeout(200); }
  return null;
}
async function waitRows(f, t = 600000) {
  const t0 = Date.now();
  while (Date.now() - t0 < t) {
    if (f.isDetached()) return false;
    const st = await f.evaluate(() => ({ rows: document.querySelectorAll('tbody tr:not(.provisional)').length, msg: document.querySelector('.msg').hidden ? '' : document.querySelector('.msg').textContent,
      kids: document.querySelectorAll('tbody tr:not(.est) .bar').length }));
    if (st.rows && st.kids >= 3) return st;
    if (/Download Toby/.test(st.msg)) { await f.click('.msg button'); }
    await page.waitForTimeout(500);
  }
  return false;
}

const elo = process.argv[3] || '2400', moves = process.argv[4] || 'c2c4 e7e6 b1c3 d7d5 d2d4 g8f6 g1f3 b8d7 e2e3 c7c6 f1d3 f8e7 e1g1 e8g8 e3e4 d5e4 c3e4 f6e4 d3e4 d7f6 e4c2 c6c5 d4c5 d8a5 c1e3 e7c5 e3d2 a5c7 d2c3 c5e7 d1e2 b7b6 f3g5 g7g6 e2f3 c8b7 f3h3 h7h5 a1d1 f6g4';
await page.goto('https://lichess.org/analysis?theme=dark&sf=on&kind=broadcast&elo=' + elo + '&moves=' + encodeURIComponent(moves));
const f = await waitPanel(); if (!f) { console.log('no panel', logs.slice(-10)); process.exit(1); }
const ok = await waitRows(f); await page.waitForTimeout(1500); await page.screenshot({ path: `${out}/position_${elo}.png` });
console.log(JSON.stringify({ elo, ok: !!ok, rows: await f.evaluate(() => [...document.querySelectorAll('tbody tr')].map(tr => tr.innerText.replace(/\s+/g, ' ').trim())) }, null, 1));
console.log(logs.filter(l => /error|warn/i.test(l) && !/DevTools/.test(l)).slice(-10).join('\n'));
await ctx.close();
