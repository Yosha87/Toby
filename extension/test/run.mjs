// Loads the built extension (../dist) in Chromium and opens the fake Lichess page at https://lichess.org/ (served locally by
// request interception: nothing is sent to lichess.org). The network files come from toby.tribychess.org for real.
// Usage: node test/run.mjs [outDir]   (after npm run build)
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const ext = path.resolve(here, '../dist');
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

const results = {};
async function scenario(name, query, extra) {
  await page.goto('https://lichess.org/analysis?' + query);
  const f = await waitPanel();
  if (!f) { results[name] = 'no panel'; await page.screenshot({ path: `${out}/${name}.png` }); return; }
  const st = await waitRows(f);
  await page.waitForTimeout(1200);
  const info = await page.evaluate(() => {
    const fr = document.querySelector('iframe.toby-ext-panel');
    const g = document.querySelector('.toby-ext-gauge'), sf = document.querySelector('.eval-gauge');
    const r = e => e && e.getBoundingClientRect();
    return { frame: r(fr) && { top: r(fr).top, h: r(fr).height, prev: fr.previousElementSibling && fr.previousElementSibling.className, next: fr.nextElementSibling && fr.nextElementSibling.className },
      gauge: r(g) && { x: r(g).x, w: r(g).width, h: r(g).height, title: g.title }, sfGauge: r(sf) && { x: r(sf).x, w: r(sf).width },
      tools: r(document.querySelector('.analyse__tools')).x };
  });
  const panelInfo = await f.evaluate(() => ({ es: document.querySelector('.es').textContent, elo: document.querySelector('.elos').textContent,
    eloTitle: document.querySelector('.elos').title,
    rows: [...document.querySelectorAll('tbody tr')].slice(0, 4).map(tr => tr.innerText.replace(/\s+/g, ' ').trim()) }));
  results[name] = { st, info, panelInfo };
  await page.screenshot({ path: `${out}/${name}.png` });
  if (extra) await extra(f);
}

await scenario('dark_sf_on', 'theme=dark&sf=on&kind=game');
await scenario('light_sf_on', 'theme=light&sf=on&kind=broadcast', async f => {
  // click the most likely move: it must be played on the board, then Toby analyses the new position
  const first = await f.evaluate(() => document.querySelector('tbody tr td.c').textContent);
  await f.click('tbody tr');
  await page.waitForTimeout(500);
  results.click = { clicked: first, lastMove: await page.evaluate(() => document.querySelector('.analyse__moves move.active').textContent) };
  await waitRows(f);
  await page.waitForTimeout(800);
  await page.screenshot({ path: `${out}/light_after_click.png` });
});
await scenario('dark_sf_off', 'theme=dark&sf=off&kind=free');
await scenario('light_sf_off_flip', 'theme=light&sf=off&kind=game&flip=1');
await page.goto('https://lichess.org/analysis?theme=dark&allowed=0');
await page.waitForTimeout(3000);
results.not_allowed = await page.evaluate(() => ({ frameShown: !!document.querySelector('iframe.toby-ext-panel') && getComputedStyle(document.querySelector('iframe.toby-ext-panel')).display !== 'none',
  gauge: !!document.querySelector('.toby-ext-gauge') }));

console.log(JSON.stringify(results, null, 1));
console.log(logs.filter(l => !/DevTools|Download the React/.test(l)).slice(-30).join('\n'));
await ctx.close();
