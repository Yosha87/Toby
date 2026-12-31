// The players' past games are used only when predicting this game: with a fixed Elo nothing is downloaded for the players (read in the
// extension's own cache), and "This game" brings them back. The site's own packs. Usage: TOBY_PROFILE=dir node test/fixed_elo.mjs
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { packOf, PACKS } from '../src/history.mjs';
const { chromium } = createRequire(import.meta.url)('playwright'), here = path.dirname(fileURLToPath(import.meta.url)), ext = path.resolve(here, '../dist');
const js = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text, html = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const ctx = await chromium.launchPersistentContext(process.env.TOBY_PROFILE, { channel: 'chromium', headless: true, viewport: { width: 1180, height: 760 }, args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])] });
await ctx.route('https://lichess.org/**', r => r.request().url().includes('/fake.js') ? r.fulfill({ contentType: 'text/javascript', body: js }) : r.fulfill({ contentType: 'text/html', body: html, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } }));
const page = ctx.pages()[0] || await ctx.newPage(), name = 'Firouzja, Alireza', url = `${PACKS}${packOf(name)}.gz`;
const tags = [['White', name], ['Black', 'Carlsen, Magnus'], ['WhiteElo', '2760'], ['BlackElo', '2830'], ['TimeControl', '5400+30'], ['Date', '2026.12.28']];
const open = async () => { await page.goto('https://lichess.org/analysis?' + new URLSearchParams({ kind: 'broadcast', moves: 'e2e4 e7e5', ply: 2, tags: JSON.stringify(tags) })); for (let i = 0; i < 100; i++) { const f = page.frames().find(f => f.url().endsWith('/panel.html')); if (f) return f; await page.waitForTimeout(100); } };
const kept = f => f.evaluate(async u => !!(await (await caches.open('toby-players-1')).match(u)), url), note = f => f.evaluate(() => document.querySelector('.plnote').textContent), press = (f, v) => f.evaluate(v => document.querySelector(`[data-set=mode] [data-v=${v}]`).click(), v);
const until = async (f, ok, what) => { for (let i = 0; i < 150; i++) { if (await ok()) return console.log('ok ', what); await f.waitForTimeout(200); } console.log('BAD', what, await note(f)); await ctx.close(); process.exit(1); };
let f = await open(); await until(f, async () => /2158 games/.test(await note(f)) && await kept(f), 'this game: his file is here'); await press(f, 'fixed'); await until(f, async () => /not used/.test(await note(f)), 'fixed Elo: not used');
await f.evaluate(async u => (await caches.open('toby-players-1')).delete(u), url); f = await open(); await until(f, async () => /not used/.test(await note(f)), 'fixed Elo, page opened again: not used'); await f.waitForTimeout(5000);
await until(f, async () => !(await kept(f)), 'nothing downloaded for him'); await press(f, 'game'); await until(f, async () => /2158 games/.test(await note(f)) && await kept(f), 'this game again: downloaded and used');
await ctx.close(); console.log('all right');
