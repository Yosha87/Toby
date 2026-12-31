// Content script (isolated world) on lichess.org. Places the Toby panel (an extension page in an iframe) at the top of the analysis
// column, right under Lichess's engine lines when they are shown, and Toby's vertical win / draw / loss bar beside Lichess's
// evaluation gauge (Stockfish on the left, Toby on the right). Passes the panel the position and the page's colours, and hides both
// wherever Lichess's own engine is not allowed.
(function () {
  'use strict';
  const api = globalThis.browser || globalThis.chrome;
  const panelUrl = api.runtime.getURL('panel.html');
  const panelOrigin = new URL(panelUrl).origin;
  let frame = null, ready = false, state = null, height = 132;
  let bar = null, barData = { w: null, provisional: false, stale: false };

  // ---------------------------------------------------------------------------------------------- the panel
  function makeFrame() {
    const f = document.createElement('iframe');
    f.src = panelUrl;
    f.className = 'toby-ext-panel';
    f.title = 'Toby';
    f.setAttribute('allowtransparency', 'true');
    f.allow = 'cross-origin-isolated';   // (Lichess's analysis pages are isolated: the panel may then run Toby on several threads)
    f.style.cssText = 'display:block;width:100%;max-width:none;align-self:stretch;border:0;margin:0;padding:0;flex:0 0 auto;background:transparent;overflow:hidden;height:' + height + 'px';
    return f;
  }

  // under the engine lines (or the engine box) when Lichess shows them, else at the top of the column, above the moves
  function anchor() {
    const tools = document.querySelector('.analyse__tools');
    if (!tools) return null;
    const after = tools.querySelector(':scope > .pv_box') || tools.querySelector(':scope > .ceval');
    const before = after ? after.nextSibling : tools.querySelector(':scope > .analyse__moves') || tools.firstChild;
    return { tools, after, before };
  }

  function show(on) {
    if (!on) { if (frame && frame.isConnected) frame.style.display = 'none'; return; }
    const a = anchor();
    if (!a) return;
    if (!frame) frame = makeFrame();
    // (moving an iframe reloads it, and the network with it: insert it only when it is not in the page)
    if (!frame.isConnected) {
      a.tools.insertBefore(frame, a.before);
      ready = false;
    }
    frame.style.display = 'block';
    // On narrow screens Lichess reorders the column with CSS (engine lines first, then the moves): take the order of the block the
    // panel follows, so it stays under Stockfish there too.
    const ref = a.after || frame.nextElementSibling;
    const order = ref ? getComputedStyle(ref).order : '0';
    if (frame.style.order !== order) frame.style.order = order;
  }

  function send(msg) {
    if (frame && ready && frame.contentWindow) frame.contentWindow.postMessage(msg, panelOrigin);
  }

  // ---------------------------------------------------------------------------------------------- the W/D/L bar
  const CSS = `
main.analyse.toby-ext-g1 { ---analyse-gauge-col: calc(var(---block-gap, 10px) + 8px) !important; }
main.analyse.toby-ext-g2 { ---analyse-gauge-col: calc(var(---block-gap, 10px) * 2 + 12px) !important; }
main.analyse > .toby-ext-gauge { grid-area: gauge; justify-self: end; align-self: start; box-sizing: border-box;
  width: var(---block-gap, 10px); height: var(---cg-height, 100%); margin: 0 4px; border-radius: var(---ui-roundness, 7px); overflow: hidden;
  position: relative; display: flex; flex-direction: column; font: 600 9px/1 'Noto Sans', system-ui, sans-serif; letter-spacing: -.3px;
  transition: opacity .3s; cursor: default; }
main.analyse > .toby-ext-gauge.reverse { flex-direction: column-reverse; }
main.analyse > .toby-ext-gauge > div { display: flex; align-items: center; justify-content: center; overflow: hidden; min-height: 0;
  flex: 0 0 auto; transition: height .6s ease; }
main.analyse > .toby-ext-gauge .tb { background: #444; color: #e6e6e6; }
main.analyse > .toby-ext-gauge .td { background: #858585; color: #151515; }
main.analyse > .toby-ext-gauge .tw { background: #c0c0c0; color: #222; }
main.analyse > .toby-ext-gauge.light .tb { background: #606060; color: #fff; }
main.analyse > .toby-ext-gauge.light .td { background: #b3b3b3; color: #151515; }
main.analyse > .toby-ext-gauge.light .tw { background: #fff; color: #222; }
main.analyse > .toby-ext-gauge::after { content: ''; position: absolute; inset: 0; border-radius: inherit; pointer-events: none;
  box-shadow: 0 0 5px rgb(0 0 0 / .5) inset; }
main.analyse > .toby-ext-gauge.stale { opacity: .5; }
main.analyse > .toby-ext-gauge.provisional { opacity: .8; }`;

  function ensureStyle() {
    if (document.getElementById('toby-ext-style')) return;
    const s = document.createElement('style');
    s.id = 'toby-ext-style';
    s.textContent = CSS;
    (document.head || document.documentElement).append(s);
  }

  function makeBar() {
    const b = document.createElement('div');
    b.className = 'toby-ext-gauge';
    for (const c of ['tb', 'td', 'tw']) { const d = document.createElement('div'); d.className = c; b.append(d); }
    return b;
  }

  function hideBar(main) {
    if (bar && bar.isConnected) bar.remove();
    for (const m of main ? [main] : document.querySelectorAll('main.analyse')) m.classList.remove('toby-ext-g1', 'toby-ext-g2');
  }

  function drawBar() {
    const main = document.querySelector('main.analyse');
    const w = barData.w;
    // only beside the board, where Lichess has a gauge column (not on narrow screens), and only with a result to show
    if (!main || !state || !state.allowed || !w || !getComputedStyle(main).gridTemplateAreas.includes('gauge')) { hideBar(main); return; }
    ensureStyle();
    if (!bar) bar = makeBar();
    if (bar.parentNode !== main) main.append(bar);
    const sf = !!main.querySelector(':scope > .eval-gauge');
    main.classList.toggle('toby-ext-g2', sf);
    main.classList.toggle('toby-ext-g1', !sf);
    bar.classList.toggle('reverse', state.orientation === 'black');
    bar.classList.toggle('light', !!lastThemeObj && !lastThemeObj.dark);
    bar.classList.toggle('stale', !!barData.stale);
    bar.classList.toggle('provisional', !barData.stale && !!barData.provisional);
    const [W, D, B] = w;
    const seg = { tb: B, td: D, tw: W };
    for (const d of bar.children) {
      const v = seg[d.className];
      d.style.height = (100 * v).toFixed(2) + '%';
      d.textContent = v >= 0.1 ? String(Math.round(100 * v)) : '';
    }
    const p = v => Math.round(100 * v) + '%';
    bar.title = `Toby: White ${p(W)}, draw ${p(D)}, Black ${p(B)} (expected score for White ${p(W + D / 2)})`;
  }

  // ---------------------------------------------------------------------------------------------- colours of the page
  function rgb(s) { const m = /rgba?\(([^)]+)\)/.exec(s || ''); return m ? m[1].split(',').map(x => parseFloat(x)) : null; }
  function luminance(c) { return (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255; }
  function opaqueBg(el) {
    for (let e = el; e; e = e.parentElement) {
      const c = rgb(getComputedStyle(e).backgroundColor);
      if (c && (c.length < 4 || c[3] > 0.5)) return c;
    }
    return null;
  }
  function theme() {
    const a = anchor();
    const ref = (a && (a.after || a.tools)) || document.body;
    const cs = getComputedStyle(ref);
    const bg = opaqueBg(ref) || [38, 36, 33];
    return {
      dark: luminance(bg) < 0.5,
      bg: 'rgb(' + bg.slice(0, 3).join(',') + ')',
      fg: cs.color,
      font: cs.fontFamily,
      border: color('--c-border'),
      dim: color('--c-font-dim'),
      dimmer: color('--c-font-dimmer'),
      good: color('--c-good'),
      primary: color('--c-primary'),
      metalTop: color('--c-metal-top'),
      metalBottom: color('--c-metal-bottom'),
      radius: length('---ui-roundness'),
      pieceLetter: document.body.classList.contains('piece-letter'),   // Lichess's "Piece notation: letter" preference
      head: cevalPlaces(),
    };
  }
  // where Lichess puts Stockfish's evaluation and name in its header (px from the panel's left edge): the panel puts Toby's expected
  // score and name exactly below them. null when Stockfish's header is not shown.
  function cevalPlaces() {
    const c = document.querySelector('.analyse__tools > .ceval');
    const pearl = c && c.querySelector(':scope > pearl'), eng = c && c.querySelector(':scope > .engine');
    if (!pearl || !eng || !frame || !frame.isConnected) return null;
    const f = frame.getBoundingClientRect(), p = pearl.getBoundingClientRect(), e = eng.getBoundingClientRect();
    if (!p.width || !e.width) return null;
    const g = c.querySelector(':scope > .settings-gear'), gb = g && g.getBoundingClientRect();
    return { pearl: Math.round(p.left - f.left), pearlW: Math.round(p.width), engine: Math.round(e.left - f.left), height: Math.round(c.getBoundingClientRect().height),
      gear: gb && gb.width ? Math.round(2 * (gb.left + gb.width / 2 - f.left)) / 2 : null };
  }
  // Lichess's colours, resolved to rgb() by the page itself (some are written with var() or relative colours)
  let probe = null;
  function color(name) {
    if (!probe) { probe = document.createElement('span'); probe.style.cssText = 'position:absolute;width:0;height:0;overflow:hidden;pointer-events:none'; }
    if (!probe.isConnected) document.body.append(probe);
    probe.style.color = '';
    probe.style.color = `var(${name})`;
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v ? getComputedStyle(probe).color : null;
  }
  function length(name) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return /^\d+(\.\d+)?px$/.test(v) ? v : null;
  }
  let lastTheme = '', lastThemeObj = null;
  function sendTheme(force) {
    const t = theme();
    const j = JSON.stringify(t);
    if (force || j !== lastTheme) { lastTheme = j; lastThemeObj = t; send({ toby: 'theme', theme: t }); if (bar) drawBar(); }
  }

  // ---------------------------------------------------------------------------------------------- messages
  // the only kinds of address the panel may ask to Lichess
  const ASK = /^\/(broadcast\/\w{8}\/players\/\d{1,10}|api\/broadcast\/\w{8}|api\/study\/\w{8}\/\w{8}\.pgn\?clocks=false&comments=false&variations=false)$/;
  window.addEventListener('message', e => {
    const d = e.data;
    if (!d || typeof d !== 'object') return;
    if (e.source === window && d.tobyExt === 'state') {
      state = d.state;
      update();
      return;
    }
    if (frame && e.source === frame.contentWindow && e.origin === panelOrigin) {
      if (d.toby === 'ready') { ready = true; sendTheme(true); send({ toby: 'state', state }); }
      else if (d.toby === 'height' && typeof d.h === 'number') { height = Math.max(40, Math.min(400, Math.round(d.h))); frame.style.height = height + 'px'; }
      else if (d.toby === 'lichess' && typeof d.path === 'string' && ASK.test(d.path)) {   // (a player's games in this broadcast: src/event.mjs)
        const back = m => send({ toby: 'lichess', q: d.q, ...m });
        fetch(location.origin + d.path, { headers: { Accept: '*/*' } }).then(r => (r.ok ? r.text() : Promise.reject(new Error('HTTP ' + r.status)))).then(text => back({ text }), e => back({ error: String(e.message || e) }));
      }
      else if (d.toby === 'play' && typeof d.uci === 'string') window.postMessage({ tobyExt: 'play', uci: d.uci, fen: d.fen }, location.origin);
      else if (d.toby === 'gauge') {
        if (d.stale) barData.stale = true;
        else {
          const ok = Array.isArray(d.w) && d.w.length === 3 && d.w.every(x => typeof x === 'number' && x >= -1e-6 && x <= 1 + 1e-6);
          barData = { w: ok ? d.w : null, provisional: !!d.provisional, stale: false };
        }
        drawBar();
      }
    }
  });

  // Ctrl+Space: Toby plays its move (Space alone is Stockfish's, in Lichess)
  window.addEventListener('keydown', e => {
    if (!e.ctrlKey || e.code !== 'Space' || e.repeat || e.altKey || e.metaKey) return;
    if (!state || !state.allowed || !frame || !frame.isConnected || frame.style.display === 'none') return;
    const t = e.target;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    e.preventDefault(); e.stopPropagation();
    send({ toby: 'playBest' });
  }, true);

  function update() {
    const on = !!(state && state.allowed);
    show(on);
    if (on) { sendTheme(false); send({ toby: 'state', state }); }
    drawBar();
  }

  // Lichess redraws its panels: put the frame and the bar back when they are moved or dropped, follow theme and layout changes.
  setInterval(() => { if (state && state.allowed) { show(true); sendTheme(false); } drawBar(); }, 1000);
  window.addEventListener('resize', () => { if (state && state.allowed) show(true); drawBar(); });
  new MutationObserver(() => sendTheme(false)).observe(document.documentElement, { attributes: true, subtree: false });
  if (document.body) new MutationObserver(() => sendTheme(false)).observe(document.body, { attributes: true, attributeFilter: ['class', 'style', 'data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => sendTheme(false));
  // the page script may have sent the position before this script listened (Firefox runs it first): ask for it again
  window.postMessage({ tobyExt: 'hello' }, location.origin);
})();
