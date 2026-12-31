// node test/updates.mjs DIR   (DIR: dbe.gz, real packs) The updates with a pretend site and browser cache: base packs, recent games, newer recent
// games, a new base; one by one and everything at once; the site cut; a download interrupted.
import { readFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { createPacks } from '../src/packs.mjs';
let site = {}, asked = [], cut = false, now = Date.now(), kept = new Map(), failAt = 0;
const real = Date.now; Date.now = () => now;
globalThis.fetch = async u => { u = String(u).split('/players/v1/')[1].split('?')[0]; asked.push(u); if (cut || (failAt && asked.length > failAt)) throw new TypeError('no network'); const b = site[u]; return b ? new Response(b) : new Response('', { status: 404 }); };
const store = m => ({ match: async u => { const r = m.get(u); return r && new Response(r.b, { headers: r.h }); }, put: async (u, r) => { m.set(u, { b: await r.arrayBuffer(), h: Object.fromEntries(r.headers) }); } });
globalThis.caches = { open: async () => store(kept), delete: async () => { kept = new Map(); return true; } };
globalThis.setTimeout = (f => (g, ms) => f(g, Math.min(ms, 1)))(setTimeout);
const pack = readFileSync(process.argv[2] + '/dbe.gz'), gz = t => gzipSync(t);
const publish = (version, recent, n) => {
  const t = `@1503014\tCarlsen, Magnus\t${n}\n` + Array.from({ length: n }, (_, i) => `202612${String(i + 1).padStart(2, '0')}\tw\te2e4 e7e5`).join('\n') + '\n@999001\tNew, Player\t1\n20261201\tw\td2d4\n';
  site = { 'dbe.gz': pack, 'manifest.json': JSON.stringify(recent ? { version, recent } : { version }) };
  if (recent) Object.assign(site, { 'recent/dbe.gz': gz(t), 'recent.gz': gz('#dbe\n' + t) });
};
let bad = 0; const check = (what, ok, more = '') => { if (!ok) bad++; console.log(ok ? 'ok ' : 'BAD', what, more); };
const steps = [['base alone', '2026-11-12', '', 0], ['recent games', '2026-11-12', '2026-12-10', 3], ['newer recent games', '2026-11-12', '2027-01-10', 8], ['new base', '2027-06-01', '', 0]];
const games = async p => { const f = await p.load('Magnus Carlsen', '1503014'); return f && f.lines.length; };
for (const all of [false, true]) {
  kept = new Map(); let last = null;
  for (const [name, v, r, n] of steps) {
    publish(v, r, n); now += 8 * 864e5; const p = createPacks(s => { last = s; }); asked = [];
    if (all && (name === 'base alone')) await p.downloadAll();
    await p.open(); const a1 = asked.filter(x => !/^[0-9a-f]{3}\.gz$/.test(x) || !all).join(' ');
    if (all && name === 'new base') { check('all | new base offered, not taken', last.state === 'update' && !asked.some(x => /gz/.test(x)), JSON.stringify(last)); await p.downloadAll(); }
    asked = []; const g = await games(p); check(`${all ? 'all' : 'one by one'} | ${name}`, g === 2556 + n && (!all || !asked.length) && (!all || last.state === 'ready'), `${g} games, asked before: ${a1 || '-'}, for the player: ${asked.join(' ') || '-'}`);
    asked = []; await games(p); check('  again: nothing asked', !asked.length);
  }
  cut = true; now += 9 * 864e5; const p = createPacks(() => { }); await p.open(); check(`${all ? 'all' : 'one by one'} | without internet`, await games(p) === 2556); cut = false;
}
kept = new Map(); publish(...steps[1].slice(1)); let s = null; const p = createPacks(x => { s = x; }); asked = []; failAt = 2000; await p.downloadAll(); check('interrupted', s.state === 'error', s.message);
failAt = 0; asked = []; for (let i = 0; i < 4096; i++) if (i % 2) kept.set(`https://toby.tribychess.org/players/v1/${i.toString(16).padStart(3, '0')}.gz`, { b: new ArrayBuffer(0), h: { 'x-version': '2026-11-12' } });
await p.downloadAll(); check('gone on, without what is here', s.state === 'ready' && asked.length < 2100, asked.length + ' files asked'); await p.remove(); check('removed', s.state === 'none' && !kept.size);
console.log(bad ? 'FAILED' : 'all right'); process.exit(bad ? 1 : 0);
