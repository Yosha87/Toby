// The Toby panel: an extension page shown in an iframe in Lichess's analysis column. It runs Toby 2 Standard (the JavaScript port,
// with Stockfish 19 lite) on the position the content script sends, the way the Lab of yoshacademie.fr does. Every analysis is kept
// in memory (by line and Elo), and when the shown position is done, Toby analyses the next moves of the line in advance, so that going
// through a game is instant in both directions.
import { parseUci } from 'chessops/util';
import { makeSan } from 'chessops/san';
import { historique, moyenneEnfants, approfondir, PENDULE } from './toby.mjs';
import { versFide, lieuDe } from './elo.mjs';
import { playersFor, clocksFor } from './players.mjs';
import { createPlayers } from './history.mjs';
import { createEvent } from './event.mjs';

const api = globalThis.browser || globalThis.chrome;
const AHEAD = 2;       // positions of the line analysed in advance, the next one included
const REST = 400;      // ms of rest before each analysis in the background (spread out, not in a burst: the processor breathes)
const rest = () => new Promise(ok => setTimeout(ok, REST));
const MEMO_MAX = 600;  // analyses kept in memory

const $ = s => document.querySelector(s);
const el = { on: $('#on'), es: $('.es'), prog: $('.head .prog span'), elos: $('.elos'), gear: $('.gear'), settings: $('.settings'), body: $('.body'),
  msg: $('.msg'), scroll: $('.scroll'), tbody: $('tbody') };

let settings = { on: true, mode: 'game', elo: 2000, tc: 'auto', lines: 3, bar: true, ahead: true, deep: true, players: true };
let state = null, engines = null, loading = null, runId = 0, busy = false, again = false;
const inFlight = new Map();   // full analyses sent to the worker and not finished: job -> { key, s, prov, adopted }
let product = null;   // toby2_standard.json (its wdl_correction is needed by Deepening)
let renderedA = null, renderedComplete = false;   // what the table shows
const memo = new Map();   // key -> { a, s, done }

// ------------------------------------------------------------------------------------------------- settings
const store = {
  get: () => new Promise(r => {
    try { const p = api.storage.local.get('toby', v => r((v && v.toby) || {})); if (p && p.then) p.then(v => r((v && v.toby) || {}), () => r({})); }
    catch (e) { r({}); }
  }),
  set: v => { try { api.storage.local.set({ toby: v }); } catch (e) {} },
};
let detected = null;   // the time control the page gives for the game on the board: { cadence, from }
function change(k, v) { settings[k] = v; store.set(settings); showSettings(); refresh(); }

function showSettings() {
  el.on.checked = !!settings.on;
  for (const seg of document.querySelectorAll('.seg')) {
    // (time control: the game's own one stays pressed until one is chosen by hand)
    const v = seg.dataset.set === 'tc' && settings.tc === 'auto' ? detected && detected.cadence : settings[seg.dataset.set];
    for (const b of seg.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.v === String(v)));
  }
  const note = $('.tcnote');
  if (settings.tc === 'auto') note.textContent = detected ? (detected.from ? 'auto, from ' + detected.from : 'auto (not given by the page: classical)') : 'auto';
  else note.innerHTML = 'chosen by hand · <button type="button" class="link" data-a="tcauto">back to auto' + (detected ? ' (' + detected.cadence + ')' : '') + '</button>';
  const n = $('.num'); if (document.activeElement !== n) n.value = settings.elo;
  $('#bar').checked = !!settings.bar;
  $('#ahead').checked = !!settings.ahead;
  $('#deep').checked = !!settings.deep;
  $('#players').checked = !!settings.players;
  $('.plnote').textContent = !settings.players ? '' : usePlayers() ? playersNote() : 'not used with a fixed Elo';
  showAllPlayers();
}
el.on.onchange = () => change('on', el.on.checked);
$('#bar').onchange = e => change('bar', e.target.checked);
$('#ahead').onchange = e => change('ahead', e.target.checked);
$('#deep').onchange = e => change('deep', e.target.checked);
$('#players').onchange = e => change('players', e.target.checked);
// player history (history.mjs): only when predicting this game, not with a fixed Elo; nothing is downloaded while it is not used
const usePlayers = () => settings.players && settings.mode !== 'fixed';
const asked = new Map();   // questions to the extension's page: q -> { ok, ko, m }
const lichess = new Map();   // requests to Lichess, made by the page: q -> { ok, ko }
let askSeq = 0, allPlayers = null;
const lookPlayers = createPlayers((name, id) => new Promise((ok, ko) => { const m = { type: 'player', q: ++askSeq, name, id: id || null }; asked.set(m.q, { ok, ko, m }); if (hostKnown) toHost(m); }), () => refresh(),
  createEvent(path => new Promise((ok, ko) => { const q = ++askSeq; lichess.set(q, { ok, ko }); post({ toby: 'lichess', q, path }); setTimeout(() => { if (lichess.delete(q)) ko(new Error('no answer')); }, 20000); })));
function showAllPlayers() {
  const n = $('.plall'), a = allPlayers || { state: 'none' }, link = (act, t) => `<button type="button" class="link" data-a="${act}">${t}</button>`;
  n.hidden = !settings.players || !allPlayers;
  n.innerHTML = a.state === 'loading' ? `All players: ${Math.round(100 * a.got / a.total)} % · ${link('remove', 'stop')}`
    : a.state === 'ready' ? `All players are on this computer (games up to ${esc(a.version)}) · ${link('remove', 'remove')}`
    : a.state === 'update' ? `Newer games are available · ${link('all', 'update (467 MB)')} · ${link('remove', 'remove')}`
    : a.state === 'error' ? `All players: ${esc(a.message)} · ${link('all', 'go on')} · ${link('remove', 'remove')}`
    : link('all', 'Download all players (467 MB)') + ', so that they load instantly';
}
$('.plall').onclick = e => { const b = e.target.closest('[data-a]'); if (b) toHost({ type: 'players', do: b.dataset.a }); };
let lastPlayers = null;
function playersNote() {
  const h = lastPlayers;
  if (!h || !(h.white || h.black)) return 'no player names here';
  if (!h.date) return 'no date for this game';
  const one = p => (!p ? 'no name' : `${p.name}: ` + (p.state === 'ready' ? `${p.h.games} games` + (p.h.event ? ` (${p.h.event} in this event)` : '') : p.state === 'loading' ? 'loading…' : p.state === 'unknown' ? 'not found' : 'not available'));
  return one(h.white) + ' · ' + one(h.black);
}
for (const seg of document.querySelectorAll('.seg')) seg.onclick = e => {
  const b = e.target.closest('button'); if (!b) return;
  const k = seg.dataset.set;
  if (k === 'tc' && settings.tc === 'auto' && detected && b.dataset.v === detected.cadence) return;   // (already the game's own)
  change(k, k === 'lines' ? +b.dataset.v : b.dataset.v);
};
$('.tcnote').onclick = e => { if (e.target.closest('[data-a=tcauto]')) change('tc', 'auto'); };
$('.num').onchange = e => {
  const v = Math.round(+e.target.value);
  if (v >= 600 && v <= 3000) change('elo', v); else e.target.value = settings.elo;
};
function toggleSettings(open = el.settings.hidden) {
  el.settings.hidden = !open;
  document.querySelector('.toby').classList.toggle('settings-open', open);   // (the moves are hidden meanwhile: the panel stays short)
  el.gear.setAttribute('aria-expanded', String(open));
  reportHeight();
}
el.gear.onclick = () => toggleSettings();
el.elos.onclick = () => toggleSettings(true);

// ------------------------------------------------------------------------------------------------- talking to the page
const post = m => parent.postMessage(m, '*');
function reportHeight() { post({ toby: 'height', h: document.querySelector('.toby').getBoundingClientRect().height }); }
window.addEventListener('message', e => {
  if (e.source !== parent) return;
  const d = e.data;
  if (!d || typeof d !== 'object') return;
  if (d.toby === 'theme') applyTheme(d.theme);
  else if (d.toby === 'state') { state = d.state; refresh(); }
  else if (d.toby === 'playBest') playBest();
  else if (d.toby === 'lichess') { const a = lichess.get(d.q); if (a) { lichess.delete(d.q); if (typeof d.text === 'string') a.ok(d.text); else a.ko(new Error(d.error || 'no answer')); } }
});
// Ctrl+Space also works while the focus is in the panel
window.addEventListener('keydown', e => { if (e.ctrlKey && e.code === 'Space' && !e.repeat) { e.preventDefault(); playBest(); } });

function applyTheme(t) {
  if (!t) return;
  const r = document.documentElement;
  r.classList.toggle('light', !t.dark);
  const set = (name, v) => { if (v) r.style.setProperty(name, v); };
  set('--bg', t.bg); set('--fg', t.fg); set('--border', t.border); set('--dim', t.dim); set('--dimmer', t.dimmer);
  set('--good', t.good); set('--primary', t.primary); set('--metal-top', t.metalTop); set('--metal-bottom', t.metalBottom); set('--radius', t.radius);
  if (t.font) { document.body.style.fontFamily = t.font; r.style.setProperty('--font', t.font); }
  r.classList.toggle('piece-letter', !!t.pieceLetter);
  headPlaces = t.head || null;
  alignHead();
}

// Toby's expected score and name exactly below Stockfish's evaluation and name (their places measured in Lichess's header by the
// content script); without Stockfish's header, the header's own flexible layout, as Lichess's.
let headPlaces = null;
function alignHead() {
  const es = el.es, eng = document.querySelector('.head .engine'), gear = el.gear;
  // the progress bar: 3px as Lichess's, in whole screen pixels as Lichess's ends up drawn (4 at a 125 % scale, not 3.75)
  const dpr = window.devicePixelRatio || 1;
  el.prog.style.height = el.prog.parentNode.style.height = (Math.max(1, Math.round(3 * dpr)) / dpr) + 'px';
  const head = es.parentNode;
  es.style.flex = es.style.marginLeft = eng.style.marginLeft = gear.style.marginRight = head.style.minHeight = '';
  const h = headPlaces;
  if (!h) return;
  // Stockfish's header height (its gear is centred in it): ours the same plus our 1px bottom line (which stands for Lichess's line under the
  // engine lines), so that the gear sits at the same height
  if (h.height > 30 && h.height < 80) head.style.minHeight = (h.height + 1) + 'px';
  es.style.flex = `0 0 ${h.pearlW}px`;
  const ml = (node, x) => { const d = Math.round(x - node.getBoundingClientRect().left); if (Math.abs(d) < 120) node.style.marginLeft = d + 'px'; };
  ml(es, h.pearl);
  ml(eng, h.engine);
  if (h.gear != null) {
    const b = gear.getBoundingClientRect(), d = h.gear - (b.left + b.width / 2);
    if (Math.abs(d) < 30) gear.style.marginRight = (6 - d) + 'px';   // (6px: its own right margin, as Lichess's)
  }
}
window.addEventListener('resize', alignHead);

// ------------------------------------------------------------------------------------------------- engines
// Toby's engine lives in a page of its own (src/host.js), shared by every Lichess page and kept between them: the panel connects to
// it, and finds it ready when another page (the previous game, another tab) started it. Chrome: an offscreen document, opened by the
// first panel; Firefox: the extension's background page.
let port = null, hostKnown = false, hostCached = false, tries = 0, jobSeq = 0, showJob = null, loadBar = null;
const jobs = new Map();
const toHost = m => { if (port) try { port.postMessage(m); } catch (e) { } };
async function openHost() {
  if (!(api.offscreen && api.offscreen.createDocument)) return;
  try {
    const open = api.runtime.getContexts ? (await api.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] })).length : 0;
    if (!open) await api.offscreen.createDocument({ url: 'host.html', reasons: ['WORKERS'], justification: "Runs Toby's engine, shared by the Lichess pages" });
  } catch (e) { }   // (another panel opened it meanwhile)
}
async function connect() {
  await openHost();
  const p = port = api.runtime.connect({ name: 'toby-host' });
  p.onMessage.addListener(m => { tries = 0; fromHost(m); });
  p.onDisconnect.addListener(() => {
    void (api.runtime.lastError);
    if (port !== p) return;
    // the engine's page has gone, or was not listening yet: the analyses under way stop, and the panel connects again
    port = null; hostKnown = false; engines = null; loading = null; runId++;
    for (const cb of [...jobs.values()]) cb({ type: 'end', aborted: true });
    setTimeout(connect, Math.min(2000, 50 * 2 ** Math.min(tries++, 6)));
  });
}
function fromHost(m) {
  if (m.type === 'status') {
    hostKnown = true; hostCached = m.cached;
    for (const a of asked.values()) toHost(a.m);   // (asked before the page was open, or lost with it)
    toHost({ type: 'players', do: 'open' });
    if (m.state === 'ready') ready(m.info);
    else { loading = m.state === 'loading' ? true : null; if (loading) showLoading(false); refresh(); }
  }
  else if (m.type === 'progress') { loading = true; showLoading(m.download, m.got / m.total, `${Math.round(m.got / 1e6)} / ${Math.round(m.total / 1e6)} MB`); }
  else if (m.type === 'ready') ready(m.info);
  else if (m.type === 'error') {
    engines = null; loading = null;
    if (settings.on) message(`<b>Toby could not start.</b> ${esc(m.message)}`, { label: 'Try again', onClick: () => load(!hostCached) });
  }
  else if (m.type === 'player') { const a = asked.get(m.q); asked.delete(m.q); if (a) m.error ? a.ko(new Error(m.error)) : a.ok(m.player); }
  else if (m.type === 'players') { allPlayers = m; showAllPlayers(); }
  else if (m.type === 'restarting') { engines = null; loading = true; runId++; showLoading(false); }
  else if (m.job && jobs.has(m.job)) jobs.get(m.job)(m);
}
function ready(info) {
  const d = document.documentElement.dataset;
  d.threads = info.threads; d.backend = info.backend || 'cpu'; d.start = JSON.stringify(info.times || {});
  if (info.gpuGap != null) d.gpuGap = info.gpuGap;
  engines = true; loading = null; loadBar = null;
  refresh();
}
// the download's bar, or "Starting Toby…" (reading the network from the browser's cache and preparing it)
function showLoading(download, x, label) {
  if (!settings.on || engines) return;
  const kind = download ? 'download' : 'start';
  if (!loadBar || loadBar.kind !== kind || !loadBar.node.isConnected) {
    loadBar = progress(download ? 'Downloading Toby…' : 'Starting Toby…', !download);
    loadBar.kind = kind; loadBar.node = el.msg.firstElementChild;
  }
  if (download) loadBar.set(x, label);
}
function load(download) {
  loading = true;
  showLoading(download, 0, '');
  toHost({ type: 'start', download: !!download });
}
fetch(api.runtime.getURL('toby2_standard.json')).then(r => r.json()).then(c => { product = c; });
// a sign of life every 20 s: Firefox puts an idle background page to sleep after 30 s, and Toby's engine with it
setInterval(() => toHost({ type: 'ping' }), 20000);

// ------------------------------------------------------------------------------------------------- display
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
// the vertical W/D/L bar that the content script draws beside Lichess's evaluation gauge
const gauge = (w, provisional) => post({ toby: 'gauge', w: (settings.bar && w) || null, provisional: !!provisional });
const gaugeStale = () => post({ toby: 'gauge', stale: true });

// the thin bar on top of the header, as Lichess's for Stockfish: how far Toby's analysis of the position on the board has gone
const setProg = x => { el.prog.style.width = (100 * x).toFixed(0) + '%'; };
function message(html, button) {
  gauge(null); setProg(0);
  el.body.hidden = false; el.msg.hidden = false; el.scroll.hidden = true;
  el.msg.innerHTML = `<div class="txt">${html}</div>`;
  if (button) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'btn'; b.textContent = button.label; b.onclick = button.onClick;
    el.msg.append(b);
  }
  el.es.textContent = '';
  reportHeight();
}
function progress(text, busyBar) {
  gauge(null);
  el.body.hidden = false; el.msg.hidden = false; el.scroll.hidden = true;
  el.msg.innerHTML = `<div class="progress"><div class="row"><span>${esc(text)}</span><span class="n"></span></div><div class="track${busyBar ? ' busy' : ''}"><div style="width:0"></div></div></div>`;
  el.es.textContent = '';
  reportHeight();
  const fill = el.msg.querySelector('.track div'), n = el.msg.querySelector('.n');
  return { set: (x, label) => { fill.style.width = (100 * x).toFixed(1) + '%'; n.textContent = label || ''; } };
}
const pct = x => Math.round(100 * x) + '%';
// a number in every part of the bar that is wide enough for it (px: the bar's width), so no part looks unlabelled
function bar(w, px) {
  const c = v => Math.round(100 * v);
  const fits = v => v * px >= (c(v) >= 10 ? 17 : 11);
  const seg = (cls, v) => `<div class="${cls}" style="width:${(100 * v).toFixed(1)}%">${c(v) > 0 && fits(v) ? c(v) : ''}</div>`;
  return `<div class="bar">${seg('bw', w[0])}${seg('bd', w[1])}${seg('bb', w[2])}</div>`;
}
function san(pos, u) { try { return makeSan(pos, parseUci(u)); } catch (e) { return u; } }

// W/D/L of the position, White's point of view. Done: as Toby 2, the moves' W/D/L weighted by their probability, over the moves evaluated
// (sum p W / covered). Meanwhile: the moves evaluated so far, the network's head for the rest of the probability.
function positionWdl(a, white, complete) {
  const toWhite = w => (white ? w : [w[2], w[1], w[0]]);
  const m = moyenneEnfants(a.legal, a.logp, a.children || {});
  const [loss, draw, win] = a.wdl;
  if (m && complete) return toWhite([m.W, m.D, m.L]);
  const cov = m ? m.couvert : 0;
  return toWhite(m ? [cov * m.W + (1 - cov) * win, cov * m.D + (1 - cov) * draw, cov * m.L + (1 - cov) * loss] : [win, draw, loss]);
}

function render(a, s, first, complete = false) {
  renderedA = a; renderedComplete = complete;
  const list = a.list || [], done = list.filter(u => a.children && a.children[u]).length;
  const deep = settings.deep && a.deep;   // Deepening done: its W/D/L for the moves it revisited and for the position
  setProg(deep || (complete && !settings.deep) ? 1 : complete ? 0.8 + 0.2 * (a.deepDone || 0) : a.provisional ? 0.15 : 0.3 + 0.5 * (list.length ? done / list.length : 0));
  el.body.hidden = false; el.msg.hidden = true; el.scroll.hidden = false;
  const toWhite = w => (s.white ? w : [w[2], w[1], w[0]]);   // [win, draw, loss] of the side to move -> [White, draw, Black]
  const w = deep ? toWhite(a.deep.position) : positionWdl(a, s.white, complete);
  el.es.textContent = pct(w[0] + w[1] / 2);
  gauge(w, a.provisional);
  // the moves Toby evaluates itself (as Toby 2: up to 99 % of the probability), then one line for all the others
  const all = a.legal.map((u, i) => ({ u, p: Math.exp(a.logp[i]) })).sort((x, y) => y.p - x.p);
  const shown = new Set(a.list || all.filter((r, k) => k === 0 || r.p >= 0.01).slice(0, 8).map(r => r.u));   // (provisional: until the list is known)
  const rows = all.filter(r => shown.has(r.u)), other = all.filter(r => !shown.has(r.u)).reduce((t, r) => t + r.p, 0);
  const px = Math.max(60, document.querySelector('th.w').getBoundingClientRect().width - 16);
  const html = rows.map(r => {
    const own = (deep && a.deep.enfants[r.u]) || (a.children && a.children[r.u]), est = !own && a.estimates && a.estimates[r.u];
    const v = own || est, vw = v && toWhite(v);
    const m = san(s.pos, r.u);
    const title = `Toby plays ${m} ${(100 * r.p).toFixed(1)}% of the time` + (deep && a.deep.approfondis.includes(r.u) ? ' (deepened)' : '') +
      (vw ? `\nWhite ${pct(vw[0])} · draw ${pct(vw[1])} · Black ${pct(vw[2])}${est ? ' (from Stockfish, until Toby has computed it)' : ''}\nExpected score for White: ${pct(vw[0] + vw[1] / 2)}` : '');
    return `<tr class="row${est ? ' est' : ''}${a.provisional ? ' provisional' : ''}" data-u="${r.u}" title="${esc(title)}"><td class="c">${esc(m)}</td>` +
      `<td class="p">${(100 * r.p).toFixed(1)}</td><td class="w">${vw ? bar(vw, px) : ''}</td><td class="e">${vw ? Math.round(100 * (vw[0] + vw[1] / 2)) + '%' : ''}</td></tr>`;
  }).join('') + (other >= 0.0005 ? `<tr class="other"><td colspan="4">Other moves: ${(100 * other).toFixed(1)}%</td></tr>` : '');
  el.tbody.innerHTML = html;
  el.tbody.dataset.ply = s.moves.length;   // (which position the table shows: used by the tests)
  // exactly the number of rows chosen in the settings, the others by scrolling
  el.scroll.style.maxHeight = (22 + 22 * Math.max(1, settings.lines)) + 'px';
  if (first) el.scroll.scrollTop = 0;
  reportHeight();
}
el.tbody.onclick = e => {
  const tr = e.target.closest('tr[data-u]');
  if (tr && state) post({ toby: 'play', uci: tr.dataset.u, fen: state.fen });
};

// ------------------------------------------------------------------------------------------------- positions and Elo
// what Toby needs for the position after `moves` (from the chapter's or game's starting position)
function context(st, moves) {
  const { pos } = historique(st.rootFen, moves);
  const white = pos.turn === 'white';
  const pl = playersFor(st, settings, white, versFide, lieuDe);
  const s = { pos, white, rootFen: st.rootFen, moves, ...pl };
  s.key = [st.rootFen, moves.join(' '), s.E, s.Eo, s.cadence, s.venue].join('|');
  // (a time control chosen by hand, other than the game's: its clocks would mean something else)
  s.clock = s.cadence === s.detected && PENDULE.gaffes[s.cadence] ? clocksFor(st, moves, white) : null;
  if (s.clock) { s.key += '|' + Object.values(s.clock).join(' '); s.note += `. Clocks: White ${mmss(white ? s.clock.clk : s.clock.clko)}, Black ${mmss(white ? s.clock.clko : s.clock.clk)}`; }
  const h = usePlayers() ? lookPlayers(st, pos, s.cadence, moves) : null;
  if (usePlayers()) lastPlayers = h;
  if (h && h.counts) { s.counts = h.counts; s.key += '|' + JSON.stringify(h.counts); }
  return s;
}
const mmss = x => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, '0')}`;
function showElos(s) {
  const d = s ? { cadence: s.detected, from: s.tcFrom } : null;
  if (JSON.stringify(d) !== JSON.stringify(detected)) { detected = d; showSettings(); }
  if (!s) { el.elos.textContent = ''; return; }
  el.elos.textContent = settings.mode === 'fixed' ? String(settings.elo) : `${s.whiteElo} · ${s.blackElo}`;
  el.elos.title = s.note + '\nClick to change';
}
const remember = (key, v) => { memo.delete(key); memo.set(key, v); if (memo.size > MEMO_MAX) memo.delete(memo.keys().next().value); };

// ------------------------------------------------------------------------------------------------- the analysis
function refresh() {
  runId++;
  let curKey = null;
  try { if (state) curKey = context(state, state.moves).key; } catch (e) { }
  showSettings();
  // The analyses under way: the one of the position now on the board (analysed in advance while stepping forward) goes on and is
  // shown; the others stop at once, so that the new position does not wait for them.
  for (const [job, f] of inFlight) {
    if (settings.on && f.key === curKey) { f.adopted = runId; showJob = job; }
    else toHost({ type: 'cancel', job });
  }
  if (!settings.on) { el.body.hidden = true; el.es.textContent = ''; setProg(0); showElos(null); gauge(null); reportHeight(); return; }
  if (!state) { showElos(null); message('Waiting for the board…'); return; }
  if (state.variant !== 'standard' && state.variant !== 'fromPosition') { showElos(null); message('Toby plays standard chess only.'); return; }
  let cur;
  try { cur = context(state, state.moves); } catch (err) { console.error(err); message('Toby cannot read this position.'); return; }
  showElos(cur);
  if (!engines) {
    if (!loading && hostKnown) {
      if (hostCached) load(false);
      else message('<b>Toby runs in your browser.</b> Its network (225 MB) is downloaded once, then kept by the browser.',
        { label: 'Download Toby', onClick: () => load(true) });
    }
    return;
  }
  if (cur.pos.isEnd()) { message(cur.pos.isCheckmate() ? 'Checkmate.' : 'Game over.'); return; }
  const hit = memo.get(cur.key);
  const going = [...inFlight.values()].find(f => f.adopted === runId);
  if (hit) render(hit.a, hit.s, true, hit.done);
  else if (going && going.prov) render({ ...going.prov, provisional: true }, going.s, true);
  else gaugeStale();
  work();
}

// Analyses one position completely, in the engine worker: network and Stockfish, W/D/L estimated, then Toby's own W/D/L for the
// shown moves. `show`: display every step (the position on the board); that job is cancelled as soon as the position changes.
// Resolves true when finished, false when cancelled.
function full(s, id, show) {
  if (!port || !engines) return Promise.resolve(false);
  const job = ++jobSeq;
  if (show) showJob = job;
  let a = null;
  const f = { key: s.key, s, prov: null, adopted: null };
  inFlight.set(job, f);
  const visible = () => (show && id === runId) || f.adopted === runId;
  return new Promise((ok, ko) => {
    jobs.set(job, m => {
      if (m.type === 'prov') { f.prov = m.r; if (visible()) render({ ...m.r, provisional: true }, s, true); }
      else if (m.type === 'main') { a = { ...m.a, children: {}, bruts: {} }; remember(s.key, { a, s, done: false }); if (visible()) render(a, s, false); }
      else if (m.type === 'child') { a.children[m.u] = m.w; a.bruts[m.u] = m.brut; if (visible()) render(a, s, false); }
      else if (m.type === 'end') {
        jobs.delete(job);
        inFlight.delete(job);
        if (showJob === job) showJob = null;
        if (m.error) return ko(new Error(m.error));
        if (!m.aborted && a) { remember(s.key, { a, s, done: true }); if (visible()) render(a, s, false, true); }
        ok(!m.aborted);
      }
    });
    toHost({ type: 'full', job, rootFen: s.rootFen, moves: s.moves, E: s.E, Eo: s.Eo, cadence: s.cadence, venue: s.venue, counts: s.counts || null, clock: s.clock || null });
  });
}

// Deepening (Toby 2's option, the port's approfondir()): for the 3 most likely moves and the best one, the next position's own line, from
// the memory or analysed now (not shown); then the position's W/D/L again. Resolves when done or cancelled.
async function deepen(st, s, id) {
  const h = memo.get(s.key);
  if (!h || !h.done || h.a.deep || !product) return;
  const a = h.a, show = () => id === runId && renderedA === a;
  const ev = { a, liste: a.list || [], enfants: a.children, bruts: a.bruts };
  let n = 0;
  const r = await approfondir({ config: product }, null, s.rootFen, s.moves, s.E, s.Eo, s.cadence, s.venue, ev, {
    horloge: s.clock || null,
    arret: () => id !== runId,
    ligneSuivante: async u => {
      let c;
      try { c = context(st, [...s.moves, u]); } catch (e) { return null; }
      let hc = memo.get(c.key);
      if (!hc || !hc.done) { await rest(); if (id !== runId) return null; await full(c, id, false); hc = memo.get(c.key); }
      a.deepDone = ++n / 4;
      if (show()) render(a, s, false, true);
      if (!hc || !hc.done) return null;
      const m = moyenneEnfants(hc.a.legal, hc.a.logp, hc.a.children);   // its line: sum p W / covered, its side to move
      return m ? [m.W, m.D, m.L] : null;
    },
  });
  if (!r || id !== runId) return;
  a.deep = r;
  if (show()) render(a, s, false, true);
}

// One worker at a time: the shown position first, then the next ones of the line. A new position restarts the loop.
async function work() {
  if (busy) { again = true; return; }
  if (!engines) return;
  busy = true; again = false;
  try {
    for (;;) {
      const id = runId, st = state;
      if (!st || !settings.on || !engines) break;
      if (document.hidden) break;   // (the tab is not in front: nothing until it is again)
      let cur;
      try { cur = context(st, st.moves); } catch (e) { break; }
      if (!cur.pos.isEnd()) {
        const hit = memo.get(cur.key);
        if (!hit || !hit.done) {
          try { await full(cur, id, true); } catch (err) { console.error(err); if (id === runId) message('Toby could not analyse this position.'); break; }
          if (id !== runId) continue;
        }
        // (finished in advance while it was on the board: show the complete result)
        const h = memo.get(cur.key);
        if (h && h.done && !(renderedA === h.a && renderedComplete)) render(h.a, h.s, false, true);
        // the next position of the line first (stepping forward is then instant); Deepening reuses it when that move is among its moves
        if (settings.ahead && settings.deep && (st.ahead || []).length) {
          let s1 = null;
          try { s1 = context(st, [...st.moves, st.ahead[0]]); } catch (e) { }
          if (s1 && !s1.pos.isEnd() && !(memo.get(s1.key) || {}).done) { await rest(); if (id === runId) try { await full(s1, id, false); } catch (err) { console.error(err); } }
          if (id !== runId) continue;
        }
        if (settings.deep) { try { await deepen(st, cur, id); } catch (err) { console.error(err); } }
        if (id !== runId) continue;
      }
      // in advance: the next moves of the line, one position after the other
      if (settings.ahead) {
        const next = st.ahead || [];
        for (let k = 1; k <= Math.min(AHEAD, next.length) && id === runId; k++) {
          let s;
          try { s = context(st, [...st.moves, ...next.slice(0, k)]); } catch (e) { break; }
          if (s.pos.isEnd()) break;
          if ((memo.get(s.key) || {}).done) continue;
          await rest(); if (id !== runId) break;
          try { await full(s, id, false); } catch (err) { console.error(err); break; }
        }
      }
      if (id !== runId || st !== state) continue;   // (a new state while working: once more)
      break;
    }
  } finally {
    busy = false;
    if (again) work();   // (asked again while it was finishing, e.g. after an error: the latest position)
  }
}

// The tab is not in front: everything stops (Toby works for the board the user looks at); back in front: the analysis goes on.
document.addEventListener('visibilitychange', () => {
  if (document.hidden) { runId++; for (const job of inFlight.keys()) toHost({ type: 'cancel', job }); }
  else refresh();
});

// Ctrl+Space: play Toby's move (its most likely one) in the position on the board
function playBest() {
  if (!state || !engines || !settings.on) return;
  let s;
  try { s = context(state, state.moves); } catch (e) { return; }
  const hit = memo.get(s.key);
  if (hit && hit.a.coup) post({ toby: 'play', uci: hit.a.coup, fen: state.fen });
}

new ResizeObserver(reportHeight).observe(document.querySelector('.toby'));
store.get().then(v => { settings = { ...settings, ...v }; delete settings.gpuOff; refresh(); post({ toby: 'ready' }); connect(); });
