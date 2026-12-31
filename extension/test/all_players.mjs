// "Download all players" for real, from toby.tribychess.org (467 MB): progress, resume after the page is reloaded, then a player without any request, then remove.
// Usage: node test/all_players.mjs outDir   (TOBY_PROFILE: a browser profile that already has Toby's network)
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url)), ext = path.resolve(here, '../dist'), out = path.resolve(process.argv[2]); mkdirSync(out, { recursive: true });
const fakeJs = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text, fakeHtml = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const ctx = await chromium.launchPersistentContext(process.env.TOBY_PROFILE || path.join(out, 'profile'), { channel: 'chromium', headless: true, viewport: { width: 1180, height: 760 }, deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])] });
await ctx.route('https://lichess.org/**', r => r.request().url().includes('/fake.js') ? r.fulfill({ contentType: 'text/javascript', body: fakeJs })
  : r.fulfill({ contentType: 'text/html', body: fakeHtml, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } }));
const page = ctx.pages()[0] || await ctx.newPage(); let f;
const open = async (white, black) => { await page.goto('https://lichess.org/analysis?' + new URLSearchParams({ kind: 'broadcast', moves: 'e2e4', ply: 1, tags: JSON.stringify([['White', white], ['Black', black], ['WhiteElo', '2700'], ['BlackElo', '2700'], ['Date', '2026.12.28']]) }));
  for (let i = 0; i < 100 && !(f = page.frames().find(f => f.url().endsWith('/panel.html'))); i++) await page.waitForTimeout(200);
  await f.waitForTimeout(1500); await f.evaluate(() => { const b = document.querySelector('#players'); if (!b.checked) b.click(); }); await f.click('.gear'); };
const line = () => f.evaluate(() => document.querySelector('.plnote').textContent + ' || ' + document.querySelector('.plall').textContent);
const until = async (re, ms) => { const t = Date.now(); while (Date.now() - t < ms) { const l = await line(); if (re.test(l)) return l; await f.waitForTimeout(300); } throw new Error('waited for ' + re + ': ' + await line()); };
const t0 = Date.now(), log = x => console.log(((Date.now() - t0) / 1000).toFixed(0) + ' s', x);
await open('Carlsen, Magnus', 'Gukesh D');
if (/remove/.test(await line())) await f.click('.plall [data-a=remove]');
log(await until(/Carlsen, Magnus: 2556 games · Gukesh D: 1857 games.*Download all/, 30000)); await page.screenshot({ path: out + '/none.png' });
await f.click('.plall [data-a=all]'); log(await until(/All players: ([1-9]|\d\d) %/, 60000)); await page.screenshot({ path: out + '/loading.png' });
await open('Iglesias, Yosha', 'Vachier-Lagrave, Maxime'); log('page reloaded: ' + await until(/Iglesias, Yosha: 247 games.*All players: \d+ %/, 30000));
log(await until(/All players are on this computer/, 560000)); await page.screenshot({ path: out + '/ready.png' });
await ctx.setOffline(true); await ctx.unroute('https://toby.tribychess.org/**'); await ctx.setOffline(false);
const seen = []; ctx.on('request', r => { if (r.url().includes('/players/')) seen.push(r.url()); });
await open('Firouzja, Alireza', 'Novikov, Roman'); log(await until(/Firouzja, Alireza: \d+ games · Novikov, Roman: not found/, 30000)); log('requests seen for these players: ' + seen.length);
await f.click('.plall [data-a=remove]'); log(await until(/Download all players/, 30000)); await ctx.close();
