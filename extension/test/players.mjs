// The setting "Take the players into account" on the fake Lichess page: on by default: the two packs only,
// the probabilities change; off, nothing downloaded and Toby's own prediction; the date cuts the later games; a page without names changes nothing. The packs are answered locally.
// REAL=1: the packs of the site instead of the local answers.
// Usage: node test/players.mjs outDir PLAYER.tsv 'Carlsen, Magnus' 1503014
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { packOf, History, parseDay, firstDay } from '../src/history.mjs';
import { Chess } from 'chessops/chess';
import { parseUci } from 'chessops/util';

const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url));
const ext = path.resolve(here, '../dist'), out = path.resolve(process.argv[2]), [tsv, name, id] = process.argv.slice(3);
mkdirSync(out, { recursive: true });
const pack = gzipSync(`@${id}\t${name}\t0\n` + readFileSync(tsv, 'utf8'));
const fakeJs = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text;
const fakeHtml = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy;
const ctx = await chromium.launchPersistentContext(process.env.TOBY_PROFILE || path.join(out, 'profile'), { channel: 'chromium', headless: true, viewport: { width: 1180, height: 760 }, deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])] });
await ctx.route('https://lichess.org/**', r => r.request().url().includes('/fake.js') ? r.fulfill({ contentType: 'text/javascript', body: fakeJs })
  : r.fulfill({ contentType: 'text/html', body: fakeHtml, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } }));
const asked = [];
if (!process.env.REAL) await ctx.route('https://toby.tribychess.org/players/**', r => { const u = r.request().url(); asked.push(u.split('/').pop());
  return u.endsWith(packOf(name) + '.gz') ? r.fulfill({ contentType: 'application/gzip', body: pack, headers: { 'Access-Control-Allow-Origin': '*' } }) : r.fulfill({ status: 404, body: '', headers: { 'Access-Control-Allow-Origin': '*' } }); });
const page = ctx.pages()[0] || await ctx.newPage(), logs = [];
page.on('console', m => logs.push(m.text()));
const panel = async () => { for (let i = 0; i < 100; i++) { const f = page.frames().find(f => f.url().endsWith('/panel.html')); if (f) return f; await page.waitForTimeout(200); } };
const rows = f => f.evaluate(() => [...document.querySelectorAll('tbody tr:not(.provisional)')].slice(0, 4).map(tr => [...tr.cells].map(c => c.textContent.trim()).join(' ')));   // (cells: also right while the settings hide the table)
async function settled(f) { let last = '', same = 0; for (let i = 0; i < 160; i++) { const m = await f.evaluate(() => document.querySelector('.msg').hidden ? '' : document.querySelector('.msg').textContent); if (/Download Toby/.test(m)) await f.click('.msg button');
  const r = JSON.stringify(await rows(f)); same = r === last && r !== '[]' ? same + 1 : 0; last = r; if (same > 7) return JSON.parse(r); await page.waitForTimeout(500); } return JSON.parse(last || '[]'); }
const open = async (tags, moves, kind = 'broadcast', start) => { await page.goto('https://lichess.org/analysis?' + new URLSearchParams({ kind, moves, ply: moves.split(' ').length, ...(tags ? { tags: JSON.stringify(tags) } : {}), ...(start ? { start } : {}) })); return panel(); };
const T = date => [['White', 'Doe, John'], ['Black', name], ['WhiteElo', '2600'], ['BlackElo', '2830'], ['TimeControl', '900+10'], ['Date', date], ['BlackFideId', id]];
let f = await open(T('2026.12.28'), 'e2e4'); await f.waitForTimeout(1500); await f.evaluate(() => { const b = document.querySelector('#players'); if (!b.checked) b.click(); }); await f.waitForTimeout(2000); console.log('on       ', await settled(f), asked); await page.screenshot({ path: out + '/on.png' });
await f.click('.gear'); await f.waitForTimeout(400); console.log('note     ', await f.evaluate(() => document.querySelector('.plnote').textContent)); await page.screenshot({ path: out + '/settings.png' });
const top = async () => ((await rows(f))[0] || '').split(' ').slice(0, 2).join(' '), was = await top(), t0 = Date.now();
await f.evaluate(() => document.querySelector('#players').click()); await f.click('.gear');
while ([was, ''].includes(await top()) && Date.now() - t0 < 60000) await f.waitForTimeout(200);   // (the former moves stay shown until the new analysis arrives)
if ([was, ''].includes(await top())) throw new Error('turned off, but the moves did not change');
console.log('off      ', await settled(f), 'changed after', Date.now() - t0, 'ms');
{ // on again: his moves; then a fixed Elo: not used, and nothing downloaded for another player
  const press = sel => f.evaluate(s => document.querySelector(s).click(), sel), note = () => f.evaluate(() => document.querySelector('.plnote').textContent);
  const until = async (ok, what) => { for (let i = 0; i < 300; i++) { if (await ok()) return; await f.waitForTimeout(200); } throw new Error(what); };
  await press('#players'); await until(async () => await top() === was, 'on again: not the same moves'); await settled(f);
  await press('[data-set=mode] [data-v=fixed]'); await until(async () => ![was, ''].includes(await top()), 'fixed Elo: the moves did not change'); console.log('fixed    ', await settled(f), await note());
  if (!/not used/.test(await note())) throw new Error('note'); const n = asked.length;
  f = await open(T('2026.12.28').map(([k, v]) => [k, k === 'White' ? 'Poe, Ann' : v]), 'e2e4'); await settled(f); if (asked.length > n) throw new Error('downloaded with a fixed Elo');
  await press('[data-set=mode] [data-v=game]'); await until(async () => await top() === was, 'this game: not the same moves'); console.log('this game', await settled(f), await note());
  await press('#players'); await until(async () => await top() !== was, 'off again');
}
if (process.env.PART === '1') { await ctx.close(); process.exit(0); }
const before = asked.length; await open(T('2026.12.28').map(([k, v]) => [k, k === 'White' ? 'Roe, Jane' : v]), 'e2e4'); await page.waitForTimeout(4000); if (asked.length > before) throw new Error('downloaded while off');
f = await panel(); await f.click('.gear'); await f.evaluate(() => document.querySelector('#players').click()); await f.click('.gear');
const h = await History.read(readFileSync(tsv, 'utf8').split('\n')), p = Chess.default(); p.play(parseUci('e2e4')); console.log('his moves', JSON.stringify(h.counts(p, firstDay(parseDay('2026.12.28')))));
f = await open(T('2016.??.??'), 'e2e4'); await f.waitForTimeout(3000); console.log('2016     ', await settled(f));
f = await open(T('????.??.??'), 'e2e4', 'broadcast', Date.UTC(2026, 11, 30, 16)); await f.waitForTimeout(3000); console.log('round day', await settled(f), await f.evaluate(() => document.querySelector('.plnote').textContent));
f = await open(T('????.??.??'), 'e2e4', 'broadcast', 'finished'); await f.waitForTimeout(3000); console.log('no date  ', await settled(f), await f.evaluate(() => document.querySelector('.plnote').textContent));
f = await open(null, 'e2e4', 'game'); await f.waitForTimeout(2000); console.log('a game   ', await settled(f), await f.evaluate(() => document.querySelector('.plnote').textContent));
console.log('asked', [...new Set(asked)], 'expected', packOf(name), packOf('Doe, John')); if (logs.length) console.log(logs.slice(0, 6));
await ctx.close();
