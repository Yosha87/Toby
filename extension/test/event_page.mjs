// The games of the same event on the fake Lichess page, in the real extension: the panel asks Lichess for the player's earlier rounds, says how many it
// counts, and the moves change; setting off: nothing asked. The network is downloaded for real.   Usage: node test/event_page.mjs outDir (a new folder: the last step turns the setting off)
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import { readFileSync, mkdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const { chromium } = createRequire(import.meta.url)('playwright');
const here = path.dirname(fileURLToPath(import.meta.url)), ext = path.resolve(here, '../dist'), out = path.resolve(process.argv[2]); mkdirSync(out, { recursive: true });
const fakeJs = (await build({ entryPoints: [path.join(here, 'fake_src.mjs')], bundle: true, format: 'iife', write: false })).outputFiles[0].text, html = readFileSync(path.join(here, 'fake_lichess.html'), 'utf8');
const proxy = process.env.HTTPS_PROXY || process.env.https_proxy, asked = [];
const ctx = await chromium.launchPersistentContext(process.env.TOBY_PROFILE || path.join(out, 'profile'), { channel: 'chromium', headless: true, viewport: { width: 1180, height: 760 },
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(proxy ? [`--proxy-server=${proxy}`] : [])] });
const G = [1, 2, 3].map(n => ({ id: 'game000' + n, round: 'round00' + n, color: 'white' }));
await ctx.route('https://lichess.org/**', r => { const u = new URL(r.request().url()), p = u.pathname; if (p.includes('/fake.js')) return r.fulfill({ contentType: 'text/javascript', body: fakeJs });
  if (/^\/(broadcast|api)\//.test(p)) { asked.push(p); return p.startsWith('/api/broadcast/') ? r.fulfill({ contentType: 'application/json', body: JSON.stringify({ rounds: G.map((g, i) => ({ id: g.round, startsAt: i + 1 })) }) }) : p.startsWith('/broadcast/') ? r.fulfill({ contentType: 'application/json', body: JSON.stringify({ games: G }) }) : r.fulfill({ contentType: 'application/x-chess-pgn', body: '[Event "x"]\n\n1. b3 e5 2. Bb2 Nc6 *' }); }
  return r.fulfill({ contentType: 'text/html', body: html, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' } }); });
await ctx.route('https://toby.tribychess.org/players/**', r => r.fulfill({ status: 404, body: '', headers: { 'Access-Control-Allow-Origin': '*' } }));
const page = ctx.pages()[0] || await ctx.newPage(); const logs = []; page.on('console', m => logs.push(m.text().slice(0, 200)));
const tags = tc => JSON.stringify([['White', 'Doe, John'], ['Black', 'Roe, Jane'], ['WhiteElo', '2600'], ['BlackElo', '2600'], ['TimeControl', tc], ['Date', '2026.12.30'], ['WhiteFideId', '123']]);
const open = async (tc, extra) => { await page.goto('https://lichess.org/analysis?' + new URLSearchParams({ kind: 'broadcast', moves: 'e2e4 e7e5', ply: 0, tags: tags(tc), ...extra })); for (let i = 0; i < 100; i++) { const f = page.frames().find(f => f.url().endsWith('/panel.html')); if (f) return f; await page.waitForTimeout(200); } throw new Error('no panel'); };
const E = { tour: 'tour0001', chapter: 'game0003' }, b3 = f => f.evaluate(() => { const a = [...document.querySelectorAll('tbody tr[data-u]')].filter(r => !/provisional|est/.test(r.className)), r = a.find(r => r.dataset.u === 'b2b3'); return r ? parseFloat(r.cells[1].textContent) : a.length > 2 ? 0 : null; });
const wait = async (f, ok, what) => { for (let i = 0; i < 400; i++) { const m = await f.evaluate(() => { const x = document.querySelector('.msg'); if (x.hidden) return ''; const b = x.querySelector('button'); if (b && /Download/.test(x.textContent)) b.click(); return x.textContent; }); const v = await b3(f); if (v !== null && ok(v)) return v; if (i % 40 === 39) console.log('  waiting', what, v, m, await f.evaluate(() => document.body.innerText.replace(/\s+/g, ' ').slice(0, 300)), logs.slice(-4)); await page.waitForTimeout(400); } throw new Error(what); };
const note = async f => { await f.click('.gear'); await page.waitForTimeout(300); const t = await f.evaluate(() => document.querySelector('.plnote').textContent); await page.screenshot({ path: out + '/event.png' }); await f.click('.gear'); return t; };
let f = await open('180+2', E); console.log('blitz     1. b3', await wait(f, v => v > 80, 'the event games change the moves'), '%  asked', asked.length); if (asked.length !== 4) throw new Error('requests ' + asked);
const t = await note(f); console.log(t); if (!/Doe, John: 2 games \(2 in this event\)/.test(t)) throw new Error('note');
f = await open('5400+30', E); console.log('classical 1. b3', await wait(f, v => v > 50 && v < 80, 'once in classical'), '%');
let n = asked.length; f = await open('180+2', { ...E, tour: '' }); console.log('no tour   1. b3', await wait(f, v => v < 20, 'no tournament: unchanged'), '%'); if (asked.length !== n) throw new Error('asked without a tournament');
f = await open('180+2', E); await wait(f, v => v > 80, 'again'); await f.evaluate(() => document.querySelector('#players').click()); console.log('off       1. b3', await wait(f, v => v < 20, 'off'), '%');
n = asked.length; f = await open('180+2', E); await wait(f, v => v < 20, 'still off'); if (asked.length !== n) throw new Error('asked while off'); console.log('all right'); await ctx.close();
