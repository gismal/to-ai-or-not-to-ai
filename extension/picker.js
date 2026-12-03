// picker.js: "Pick an image to check…", injected only when the user chooses that menu item.
//
// Some sites (real estate listings, Instagram) lay a transparent element over their photos,
// so a right-click never reaches the image and Chrome never offers "Check with To AI or Not
// to AI". The picker looks through those layers: the biggest image on screen is aimed at
// first, hovering aims at the image under the pointer, a click (or Enter) checks it, Esc or
// a right-click leaves.
//
// Styles are set through element.style rather than a <style> tag, so a strict page CSP
// can't strip them.
(() => {
  if (window.__aonPicker) return;              // already open on this page
  window.__aonPicker = true;

  const MIN_PX = 80;                             // smaller than this is an icon, not a photo

  // A full-screen layer catches the pointer, so the page underneath never sees the click.
  const host = document.createElement('aon-picker');   // its own tag, so page rules for div can't reach it
  host.style.cssText = 'all:initial;position:fixed;inset:0;z-index:2147483647;cursor:crosshair';
  const root = host.attachShadow({ mode: 'closed' });

  const box = document.createElement('div');     // the spotlight: dims everything but the image
  Object.assign(box.style, {
    position: 'fixed', display: 'none', boxSizing: 'border-box', pointerEvents: 'none',
    border: '2px solid #d4a017', borderRadius: '4px', boxShadow: '0 0 0 9999px rgba(0,0,0,.45)',
    transition: 'left .08s, top .08s, width .08s, height .08s',
  });
  const tip = document.createElement('div');
  tip.textContent = 'Pick an image to check · Esc to cancel';
  tip.setAttribute('role', 'status');
  Object.assign(tip.style, {
    position: 'fixed', top: '16px', left: '50%', transform: 'translateX(-50%)', pointerEvents: 'none',
    padding: '8px 16px', borderRadius: '99px', background: '#131316', color: '#f4f4f5',
    font: '600 12px/1.4 ui-monospace, Menlo, monospace', letterSpacing: '.04em',
    boxShadow: '0 4px 16px rgba(0,0,0,.5)', whiteSpace: 'nowrap',
  });
  root.append(box, tip);
  document.documentElement.append(host);

  let target = null;                             // { el, src } currently aimed at
  let pointer = null;                            // last pointer position, to re-aim after scrolling

  // A lazy-loading placeholder (a 1×1 gif stretched to full size) looks big but isn't the photo.
  const realSrc = (img) => {
    const src = img.currentSrc || img.src;
    if (!src || (img.complete && img.naturalWidth > 0 && img.naturalWidth < 32)) return null;
    return src;
  };

  const big = (el) => {
    const r = el.getBoundingClientRect();
    return r.width >= MIN_PX && r.height >= MIN_PX;
  };

  // The picture an element shows, if any: an <img>, a <picture>'s <img>, or a CSS background image.
  function imageOf(el) {
    if (el instanceof HTMLPictureElement) el = el.querySelector('img') || el;
    if (el instanceof HTMLImageElement) return realSrc(el);
    const m = /url\((['"]?)(.*?)\1\)/.exec(getComputedStyle(el).backgroundImage);
    return m ? m[2] : null;
  }

  // Walk everything stacked under the pointer, top to bottom: overlays are skipped, the first
  // big enough picture wins. The page's own background (html, body) doesn't count.
  function findAt(x, y) {
    for (const el of document.elementsFromPoint(x, y)) {
      if (el === host || el === document.body || el === document.documentElement || !big(el)) continue;
      const src = imageOf(el);
      if (src) return { el, src };
    }
    return underByGeometry(x, y);
  }

  // elementsFromPoint skips anything with pointer-events: none, a common trick on galleries.
  // So also ask plainly: which <img> covers this point? The smallest one is the most specific.
  function underByGeometry(x, y) {
    let best = null;
    let bestArea = Infinity;
    for (const img of document.images) {
      const r = img.getBoundingClientRect();
      const src = realSrc(img);
      const inside = x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
      if (inside && src && big(img) && r.width * r.height < bestArea) {
        best = { el: img, src };
        bestArea = r.width * r.height;
      }
    }
    return best;
  }

  // The opening guess: on a listing page the main photo is nearly always the biggest one on screen.
  // Candidates are every <img>, plus whatever a grid of points across the screen lands on, which
  // is how CSS background photos (common on listing sites) get a chance too.
  function largestVisible() {
    const candidates = [];
    for (const img of document.images) {
      const src = realSrc(img);
      if (src) candidates.push({ el: img, src });
    }
    for (let gx = 1; gx <= 5; gx++) {
      for (let gy = 1; gy <= 4; gy++) {
        const hit = findAt((innerWidth * gx) / 6, (innerHeight * gy) / 5);
        if (hit) candidates.push(hit);
      }
    }
    let best = null;
    let bestArea = 0;
    for (const c of candidates) {
      const r = c.el.getBoundingClientRect();
      const w = Math.min(r.right, innerWidth) - Math.max(r.left, 0);
      const h = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
      if (w > 0 && h > 0 && w * h > bestArea && big(c.el)) {
        best = c;
        bestArea = w * h;
      }
    }
    return best;
  }

  function aim(t) {
    target = t;
    if (!t) { box.style.display = 'none'; return; }
    const r = t.el.getBoundingClientRect();
    Object.assign(box.style, {
      display: 'block', left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px`,
    });
  }

  // blob: addresses only exist inside this page, so hand the bytes over as a data: URL instead.
  async function blobToDataUrl(url) {
    try {
      const blob = await (await fetch(url)).blob();
      return await new Promise((done) => {
        const reader = new FileReader();
        reader.onload = () => done(reader.result);
        reader.onerror = () => done(null);
        reader.readAsDataURL(blob);
      });
    } catch {
      return null;
    }
  }

  async function pick(src) {
    close();
    let url;
    try { url = new URL(src, document.baseURI).href; } catch { return; }
    if (url.startsWith('blob:')) url = await blobToDataUrl(url);
    if (!url) return;
    try { chrome.runtime.sendMessage({ type: 'aon-picked', src: url }); }
    catch { /* the extension was reloaded while the picker was open */ }
  }

  function close() {
    host.remove();
    removeEventListener('keydown', onKey, true);
    removeEventListener('scroll', onScroll, true);
    window.__aonPicker = false;
  }

  function onKey(e) {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === 'Enter' && target) { e.preventDefault(); e.stopPropagation(); pick(target.src); }
  }

  function onScroll() {
    aim(pointer ? findAt(pointer.x, pointer.y) : largestVisible());
  }

  let frame = 0;                                 // at most one lookup per screen refresh
  host.addEventListener('mousemove', (e) => {
    pointer = { x: e.clientX, y: e.clientY };
    frame ||= requestAnimationFrame(() => { frame = 0; aim(findAt(pointer.x, pointer.y)); });
  });
  // A click checks what is under the click, not the opening guess: the pointer may not have
  // moved since the menu closed. Enter is the way to accept the guess. A click on nothing
  // keeps the picker open.
  host.addEventListener('click', (e) => {
    e.preventDefault();
    e.stopPropagation();
    const hit = findAt(e.clientX, e.clientY);
    if (hit) pick(hit.src);
  });
  host.addEventListener('contextmenu', (e) => { e.preventDefault(); close(); });
  addEventListener('keydown', onKey, true);
  addEventListener('scroll', onScroll, { capture: true, passive: true });

  aim(largestVisible());
})();