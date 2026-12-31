// The players' past games (player history): files from toby.tribychess.org, kept in the browser's cache by the extension's own page
// (src/host.js). manifest.json gives two dates: `version`, the base packs (4,096 files of about 50 players, made again once or twice a year),
// and `recent`, the games added since (small files, made again once a month). For a player of the board, the two files that hold
// this player are downloaded, and downloaded again only when their date changes. Or everything at once, when the user asks: then nothing
// more is requested for a player, who is there at once, and an update downloads the recent games only (one file, a few MB).
import { PACKS, packOf, findPlayer } from './history.mjs';

const CACHE = 'toby-players-1', COUNT = 4096, AT_ONCE = 6, LOOK = 7 * 864e5;   // (the manifest is read again after a week)
const NOTE = PACKS + 'note';   // (our own note in the cache, never requested: { state: 'loading' | 'ready', version, recent })
const hex = i => i.toString(16).padStart(3, '0'), BASE = p => `${PACKS}${p}.gz`, RECENT = p => `${PACKS}recent/${p}.gz`;

async function unzip(b) {
  const h = new Uint8Array(b, 0, Math.min(2, b.byteLength));
  if (!(h[0] === 0x1f && h[1] === 0x8b)) return new TextDecoder().decode(b);
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
}
const full = e => e && e.name === 'QuotaExceededError';

/** tell({ state: 'none' | 'loading' | 'ready' | 'update' | 'error', got, total, version, mb, message }): what to show about "all the players". */
export function createPacks(tell) {
  let status = { state: 'none' }, run = 0, fresh = false, open_ = null;
  const set = s => { status = s; tell(s); };
  const cache = () => (open_ = open_ || caches.open(CACHE));
  const note = async () => { const r = await (await cache()).match(NOTE); return r ? r.json() : null; };
  const write = async v => (await cache()).put(NOTE, new Response(JSON.stringify(v)));
  const keep = async (url, body, version) => (await cache()).put(url, new Response(body, { headers: { 'X-Version': version } }));

  /** The manifest, or the last one kept when the site does not answer, or null. */
  async function manifest() {
    const c = await cache(), url = PACKS + 'manifest.json', old = await c.match(url);
    if (old && !fresh && Date.now() - +old.headers.get('X-Date') < LOOK) return old.json();
    try {
      const r = await fetch(url, { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const t = await r.text(), info = JSON.parse(t);
      await c.put(url, new Response(t, { headers: { 'X-Date': String(Date.now()) } })).catch(() => { });
      fresh = false;
      return info;
    } catch (e) { return old ? old.json() : null; }
  }
  /** One file: the copy kept when it has this version, else from the site; an older copy when the site does not answer. */
  async function file(url, version) {
    const old = await (await cache()).match(url);
    if (old && (!version || old.headers.get('X-Version') === version)) return unzip(await old.arrayBuffer());
    try {
      const r = await fetch(url, { cache: 'no-store' });
      if (r.status === 404) return '';
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const b = await r.arrayBuffer();
      await keep(url, b, version || '').catch(() => { });   // (no room: not kept)
      return unzip(b);
    } catch (e) { if (old) return unzip(await old.arrayBuffer()); throw e; }
  }
  /** The player's { id, name, lines }, or null. Rejects when the site does not answer and nothing is kept. */
  async function load(name, id) {
    const p = packOf(name), a = await note();
    if (a && a.state === 'ready') {   // (everything is here: no request)
      const c = await cache(), one = async u => { const r = await c.match(u); return r ? unzip(await r.arrayBuffer()) : ''; };
      return findPlayer(await one(BASE(p)) + '\n' + (a.recent ? await one(RECENT(p)) : ''), name, id);   // (a new base already holds the former recent games)
    }
    const m = await manifest();
    const [base, recent] = await Promise.all([file(BASE(p), m && m.version), m && m.recent ? file(RECENT(p), m.recent).catch(() => '') : '']);
    return findPlayer(base + '\n' + recent, name, id);
  }

  /** recent.gz: the recent games of all the packs in one file, each after a line '#<pack>'; kept pack by pack. */
  async function takeRecent(m, mine) {
    if (!m.recent) return;
    const r = await fetch(PACKS + 'recent.gz?' + m.recent, { cache: 'no-store' });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const parts = new Map(('\n' + await unzip(await r.arrayBuffer())).split(/\n#(?=[0-9a-f]{3}\n)/).slice(1).map(t => [t.slice(0, 3), t.slice(4)]));
    for (let i = 0; i < COUNT && mine(); i++) await keep(RECENT(hex(i)), parts.get(hex(i)) || '', m.recent);
  }
  async function again(work, mine) {   // three tries
    for (let t = 1; ; t++) try { return await work(); } catch (e) { if (t === 3 || !mine() || full(e)) throw e; await new Promise(ok => setTimeout(ok, 1000 * t)); }
  }
  /** Everything: the packs already here in this version are not downloaded again, so an interrupted download goes on where it stopped. */
  async function downloadAll() {
    const me = ++run, mine = () => me === run;
    try {
      set({ state: 'loading', got: 0, total: COUNT });
      fresh = true;
      const c = await cache(), m = await manifest();
      if (!m) throw new Error('no manifest');
      await write({ state: 'loading' });
      let next = 0, got = 0;
      const one = async () => {
        while (next < COUNT && mine()) {
          const url = BASE(hex(next++)), old = await c.match(url);
          if (!(old && old.headers.get('X-Version') === m.version)) await again(async () => {
            const r = await fetch(url, { cache: 'no-store' });
            if (r.status !== 404 && !r.ok) throw new Error('HTTP ' + r.status);
            await keep(url, r.ok ? await r.arrayBuffer() : '', m.version);
          }, mine);
          if (++got % 16 === 0 && mine()) set({ state: 'loading', got: Math.min(got, COUNT - 1), total: COUNT });
        }
      };
      await Promise.all(Array.from({ length: AT_ONCE }, one));
      if (mine()) await again(() => takeRecent(m, mine), mine);
      if (!mine()) return;
      await write({ state: 'ready', version: m.version, recent: m.recent || '' });
      set({ state: 'ready', version: m.recent || m.version });
    } catch (e) {
      if (!mine()) return;
      run++;
      set({ state: 'error', message: full(e) ? 'not enough space' : 'the download stopped' });
    }
  }
  /** Stops the download, or removes everything kept. */
  async function remove() { run++; open_ = null; await caches.delete(CACHE); set({ state: 'none' }); }
  /** When a page opens: what is here. A download the browser interrupted goes on. Newer recent games are taken at once (a few MB); a new
   *  base (once or twice a year, all the packs) only when the user says so. */
  async function open() {
    if (status.state === 'loading' || status.state === 'error') return tell(status);
    const a = await note().catch(() => null);
    if (!a) return set({ state: 'none' });
    if (a.state === 'loading') return downloadAll();
    set({ state: 'ready', version: a.recent || a.version });
    const m = await manifest();
    if (!m || status.state !== 'ready') return;
    if (m.version !== a.version) return set({ state: 'update', version: a.recent || a.version });
    if (m.recent && m.recent !== a.recent) {
      const me = ++run, mine = () => me === run;
      try {
        await takeRecent(m, mine);
        if (mine()) { await write({ ...a, recent: m.recent }); set({ state: 'ready', version: m.recent }); }
      } catch (e) { }   // (the former games stay; tried again when the next page opens)
    }
  }
  return { load, downloadAll, remove, open };
}
