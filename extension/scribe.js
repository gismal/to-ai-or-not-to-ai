// scribe.js: the quill from the web playground, rebuilt without React.
// A quill writes one line, dips into the inkwell and writes the next, until the verdict arrives.
// Same lines and the same engraved quill as the playground, so the two feel like one stage.

// Written while the model thinks. Keep each under ~36 characters.
const PUNS = [
  'To pixel, or not to pixel…',
  'Is this a deepfake I see before me?',
  'Out, damned artifact!',
  'Fair is foul, and foul is fair…',
  'A rose by any other prompt…',
  'All that glitters is not real.',
  'Brevity is the soul of inference.',
  "There's method in this noise.",
  'Something is rotten in the metadata.',
  'Holding the mirror up to nature…',
];

// Written instead once the wait says the free server was asleep.
const WAKING_LINES = [
  'Places, please…',
  'Now is the winter of our cold start.',
  'To sleep, perchance to boot…',
  'What light through yonder server wakes?',
  'Wake! Ring the alarum bell!',
  'The players are still in costume.',
  'Though patience be a tired mare…',
  'Lend me your ears, and a minute.',
  'Parting is such sweet latency.',
  "All the world's a stage. This one's loading.",
];

const shuffled = (a) => a.map((v) => [Math.random(), v]).sort((x, y) => x[0] - y[0]).map(([, v]) => v);

// The engraved quill, drawn once. The nib is at (3, 37) in its 40×40 box.
const QUILL_SVG = (() => {
  const N = 30, W = 8.5, BOW = 1.8, n = 0.707, pts = [];
  for (let i = 0; i <= N; i++) {
    const t = 0.2 + 0.8 * i / N, b = BOW * Math.sin(Math.PI * t);
    const px = 3 + 35 * t - n * b, py = 37 - 35 * t - n * b;
    const u = Math.min(1, (t - 0.2) / 0.8);
    const w = W * Math.pow(Math.sin(Math.PI * Math.min(0.999, u * 0.92 + 0.04)), 0.65) * (u > 0.85 ? 1 - (u - 0.85) * 3 : 1);
    const j = i === 11 || i === 19 ? 0.35 : 0;                 // two notches in the vane
    pts.push({ px, py, ux: px - n * w * (1 - j), uy: py - n * w * (1 - j), lx: px + n * w * 0.72 * (1 - j * 0.8), ly: py + n * w * 0.72 * (1 - j * 0.8) });
  }
  const f = (v) => v.toFixed(1);
  const vane = 'M' + pts.map((p) => `${f(p.ux)} ${f(p.uy)}`).join(' L') + ' L' + [...pts].reverse().map((p) => `${f(p.lx)} ${f(p.ly)}`).join(' L') + 'Z';
  let barbs = '';
  for (let i = 3; i < N - 1; i += 2) {
    const p = pts[i], q = pts[i - 2];
    barbs += `M${f(p.px)} ${f(p.py)} L${f(q.ux + (p.ux - q.ux) * 0.2)} ${f(q.uy + (p.uy - q.uy) * 0.2)} M${f(p.px)} ${f(p.py)} L${f(q.lx)} ${f(q.ly)} `;
  }
  const shaft = 'M3 37 ' + pts.map((p) => `L${f(p.px)} ${f(p.py)}`).join(' ');
  const b = pts[1];
  const wisps = `M${f(b.px)} ${f(b.py)} q-3.5 .5 -5 3.5 M${f(b.px)} ${f(b.py)} q.5 3.5 -1.5 5.5 M${f(pts[2].px)} ${f(pts[2].py)} q-4 -1 -6 1`;
  return `<svg viewBox="0 0 40 40" width="40" height="40" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round">`
    + `<path d="${vane}" style="fill:var(--quill-fill)" stroke-width="1.35"/><path d="${barbs}" stroke-width=".7"/>`
    + `<path d="${wisps}" stroke-width=".8"/><path d="${shaft}" stroke-width="1.35"/><path d="M3 37 L9.5 30.5" stroke-width="1.8"/></svg>`;
})();

const INKWELL_SVG = '<svg class="scribe-ink" viewBox="0 0 24 22">'
  + '<path d="M3 21 C2 13 6 9 9 8 L15 8 C18 9 22 13 21 21z" style="fill:var(--border)"/>'
  + '<rect x="8" y="4" width="8" height="5" rx="1" style="fill:var(--border-hi)"/></svg>';

// Starts the quill inside `box`. Returns { stop(), use(lines) }: `use` swaps in a new set of
// lines from the next dip of the pen, which is how the cold-start lines take over.
function startScribe(box, firstLine) {
  box.innerHTML = `${INKWELL_SVG}<div class="scribe-line"></div><div class="quill">${QUILL_SVG}</div>`;
  const B = box, L = box.querySelector('.scribe-line'), P = box.querySelector('.quill');
  let lines = [firstLine, ...shuffled(PUNS)];
  let i = 0;
  const api = {
    stop() {},
    use(next) { lines = shuffled(next); i = -1; },          // the next step lands on lines[0]
  };

  if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
    B.classList.add('still');
    L.textContent = lines[0];
    const id = setInterval(() => { i = (i + 1) % lines.length; L.textContent = lines[i]; }, 3500);
    api.stop = () => clearInterval(id);
    return api;
  }

  const BASE = 72;                                          // where the nib touches the line
  const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);
  const lerp = (a, b, p) => a + (b - a) * p;
  const ink = () => ({ x: 26, y: B.clientHeight - 24 });
  let phase = 'write', t0 = performance.now(), full = 0, sx = 0, nx = 0, ny = BASE, from = { x: 0, y: 0 }, raf = 0;

  const setLine = (text) => {
    L.textContent = text;
    L.style.width = 'auto'; full = L.scrollWidth; L.style.width = '0px'; L.style.opacity = 1;
    sx = Math.max(12, (B.clientWidth - full) / 2); L.style.left = `${sx}px`;
  };
  const nib = (x, y, r) => { nx = x; ny = y; P.style.transform = `translate(${x - 3}px, ${y - 37}px) rotate(${r}deg)`; };
  const go = (p, now) => { phase = p; t0 = now; };

  const frame = (now) => {
    const el = now - t0;
    if (phase === 'write') {
      const p = Math.min(1, el / Math.max(700, L.textContent.length * 38)), w = full * p;
      L.style.width = `${w}px`;
      nib(sx + w, BASE + Math.sin(now / 80) * 1.2, Math.sin(now / 60) * 5);
      if (p >= 1) go('hold', now);
    } else if (phase === 'hold') {
      nib(nx, ny, 0);
      if (el > 1300) { from = { x: nx, y: ny }; go('toInk', now); }
    } else if (phase === 'toInk') {
      const p = Math.min(1, el / 600), e = ease(p), k = ink();
      nib(lerp(from.x, k.x, e), lerp(from.y, k.y, e) - 35 * Math.sin(Math.PI * p), -10 * e);
      L.style.opacity = 1 - p;
      if (p >= 1) go('dip', now);
    } else if (phase === 'dip') {
      const p = Math.min(1, el / 500), k = ink();
      nib(k.x, k.y + 7 * Math.abs(Math.sin(p * 2 * Math.PI)), -10);
      if (p >= 1) { i = (i + 1) % lines.length; setLine(lines[i]); from = { x: nx, y: ny }; go('toStart', now); }
    } else {
      const p = Math.min(1, el / 500), e = ease(p);
      nib(lerp(from.x, sx, e), lerp(from.y, BASE, e) - 30 * Math.sin(Math.PI * p), lerp(-10, 0, e));
      if (p >= 1) go('write', now);
    }
    raf = requestAnimationFrame(frame);
  };

  setLine(lines[0]);
  raf = requestAnimationFrame(frame);
  api.stop = () => cancelAnimationFrame(raf);
  return api;
}