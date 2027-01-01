// Runs in the page's own world on lichess.org. Reads the position shown by Lichess's analysis board (site.analysis, set by
// ui/analyse/src/start.ts) and posts it to the extension's content script. Never writes to the page, except to play a move the
// user clicked in the Toby panel, on an analysis board that Lichess lets its own engine analyse.
(function () {
  'use strict';
  let lastKey = '';

  function ctrl() {
    const s = window.site;
    return s && s.analysis && s.analysis.data ? s.analysis : null;
  }

  // Same rule as Lichess's own engine: no Toby where Lichess does not allow its local evaluation
  // (ongoing games, studies that disable it, ?evals=0).
  function allowed(c) {
    try { return typeof c.isCevalAllowed === 'function' && c.isCevalAllowed() === true; } catch (e) { return false; }
  }

  function snapshot(c) {
    const game = c.data.game || {};
    const variant = (game.variant && game.variant.key) || 'standard';
    const nodes = c.nodeList || [];
    const chapter = c.study && c.study.data && c.study.data.chapter;
    const tags = chapter && Array.isArray(chapter.tags) ? chapter.tags.map(t => [String(t[0]), String(t[1])]) : null;
    const player = c.data.player || {}, opponent = c.data.opponent || {};
    const ratings = {};
    if (player.color && player.rating) ratings[player.color] = player.rating;
    if (opponent.color && opponent.rating) ratings[opponent.color] = opponent.rating;
    return {
      allowed: allowed(c),
      variant,
      rootFen: nodes.length ? nodes[0].fen : null,
      moves: nodes.slice(1).map(n => n.uci),
      fen: c.node ? c.node.fen : null,
      path: c.path,
      synthetic: !!c.synthetic,
      study: !!c.study,
      relay: !!(c.study && c.study.relay),
      chapterId: chapter ? chapter.id : null,
      tags,
      // seconds left after each move of the line (null: not given), then those of the moves that follow; the game's base time and increment
      clocks: nodes.map(seconds),
      aheadClocks: aheadClocks(c),
      timeControl: c.data.clock && c.data.clock.initial > 0 ? { base: c.data.clock.initial, inc: c.data.clock.increment || 0 } : null,
      roundStart: roundStart(c),
      tour: tour(c),
      ratings,
      speed: game.speed || null,
      orientation: typeof c.getOrientation === 'function' ? c.getOrientation() : 'white',
      ahead: ahead(c),
    };
  }

  // when the round of a broadcast starts (ms), else its tournament, else now if it is not finished: Lichess may give a broadcast game
  // no Date tag
  function roundStart(c) {
    const r = c.study && c.study.relay;
    if (!r) return null;
    const round = r.round || {}, d = r.data && r.data.tour && r.data.tour.dates;
    const t = round.startsAt || (Array.isArray(d) && d[0]) || (round.finishedAt ? null : Date.now());
    return typeof t === 'number' ? t : null;
  }

  // the broadcast (tournament) of the game shown: its players' earlier rounds are asked to Lichess (src/event.mjs)
  function tour(c) {
    const r = c.study && c.study.relay, t = r && r.data && r.data.tour;
    return t && typeof t.id === 'string' ? t.id : null;
  }

  // the moves that follow the current position in the line shown (first child at each step), for Toby to analyse in advance
  function ahead(c) {
    const out = [];
    for (let n = c.node; n && n.children && n.children[0] && out.length < 60; n = n.children[0]) out.push(n.children[0].uci);
    return out.filter(u => typeof u === 'string');
  }

  // (Lichess keeps a move's clock in hundredths of a second)
  const seconds = n => n && typeof n.clock === 'number' && n.clock >= 0 ? n.clock / 100 : null;
  function aheadClocks(c) {
    const out = [];
    for (let n = c.node; n && n.children && n.children[0] && out.length < 60; n = n.children[0]) out.push(seconds(n.children[0]));
    return out;
  }

  function tick() {
    const c = ctrl();
    if (!c) {
      if (lastKey !== 'none') { lastKey = 'none'; window.postMessage({ tobyExt: 'state', state: null }, location.origin); }
      return;
    }
    const chapter = c.study && c.study.data && c.study.data.chapter;
    const key = [c.path, allowed(c), chapter ? chapter.id + ':' + (chapter.tags || []).length : '', (c.nodeList || []).length,
      c.node ? c.node.fen : '', typeof c.getOrientation === 'function' ? c.getOrientation() : '', ahead(c).join(' '),
      (c.nodeList || []).slice(-2).map(seconds).join(' '), aheadClocks(c).join(' ')].join('|');   // (a live game's clock may come after its move)
    if (key === lastKey) return;
    lastKey = key;
    window.postMessage({ tobyExt: 'state', state: snapshot(c) }, location.origin);
  }

  window.addEventListener('message', e => {
    // (the content script has just started, e.g. after this script in Firefox: send the position again)
    if (e.source === window && e.data && e.data.tobyExt === 'hello') { lastKey = ''; return; }
    if (e.source !== window || !e.data || e.data.tobyExt !== 'play') return;
    const c = ctrl();
    const u = e.data.uci;
    if (!c || !allowed(c) || typeof u !== 'string' || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(u)) return;
    if (c.node && c.node.fen === e.data.fen && typeof c.playUci === 'function') c.playUci(u);
  });

  setInterval(tick, 100);
  tick();
})();
