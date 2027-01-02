// Everything that follows the scroll position. Each scene gets its progress as CSS variables, eased a little so that
// a wheel, a finger and a touchpad all feel the same. Scenes that are off screen cost nothing.
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = (v: number) => { const t = clamp(v); return t * t * (3 - 2 * t); };
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

interface Scene { el: HTMLElement; read(box: DOMRect, height: number): number; paint(p: number): void; now?: number }
const scenes: Scene[] = [];
/** From the moment the top of el meets the bottom of the screen (0) to the moment its bottom leaves the top (1). */
const passing = (b: DOMRect, h: number) => clamp((h - b.top) / (h + b.height));
/** How far a tall scene with a pinned screen has been scrolled through. */
const through = (b: DOMRect, h: number) => clamp(-b.top / Math.max(1, b.height - h));
const arriving = (b: DOMRect, h: number) => clamp((h - b.top) / h);

/* ---------- results ---------- */
const size = (mb: number) => (mb >= 1000 ? `${(mb / 1024).toFixed(1).replace(/\.0$/, '')} GB` : `${Math.round(mb)} MB`);
const fall = (from: number, to: number, t: number) => Math.exp(mix(Math.log(from), Math.log(to), t));

function results() {
  const facts = [...document.querySelectorAll<HTMLElement>('.fact')];
  facts.forEach((fact, i) => {
    const face = fact.querySelector<HTMLElement>('.face')!;
    const scene = fact.querySelector<HTMLElement>('.scene')!;
    const num = face.querySelector<HTMLElement>('.num')!, final = num.textContent!;
    if (i === 3) { field(fact, scene); return; }
    // The same words twice: blue on paper, and on top of it cream on ink. The ink is cut to the size of the value.
    const ink = face.cloneNode(true) as HTMLElement;
    ink.classList.add('ink'); ink.setAttribute('aria-hidden', 'true');
    scene.append(ink);
    const numbers = [num, ink.querySelector<HTMLElement>('.num')!];
    const say = (text: string) => numbers.forEach((n) => { if (n.textContent !== text) n.textContent = text; });
    const cut = [
      (t: number) => { const w = mix(1, 13 / 395, t); return [`inset(0 ${(1 - w) * 100}% 0 0)`, t > 0.995 ? final : `${Math.round(fall(395, 13, t))} ms`]; },
      (t: number) => { const s = Math.sqrt(fall(1, 355 / 14336, t)); return [`inset(${(1 - s) * 100}% 0 0 ${(1 - s) * 100}%)`, t > 0.995 ? final : size(fall(14336, 355, t))]; },
      (t: number) => { const h = mix(0.746, 1, t); return [`inset(${(1 - h) * 100}% 0 0 0)`, t > 0.995 ? final : `+${Math.round(34 * t)}%`]; },
    ][i];
    scenes.push({ el: fact, read: through, paint: (p) => {
      const [clip, text] = cut(smooth((p - 0.1) / 0.66));
      ink.style.clipPath = clip;
      say(text);
    } });
  });
}

/** Five thousand dots, each for a thousand products. Scrolling moves back until all of them are in view. */
function field(fact: HTMLElement, scene: HTMLElement) {
  const canvas = document.createElement('canvas'), key = document.createElement('p');
  canvas.setAttribute('aria-hidden', 'true');
  key.className = 'dot-key'; key.textContent = 'Each dot is 1,000 products';
  scene.prepend(canvas); scene.append(key);
  const pen = canvas.getContext('2d')!;
  let w = 0, h = 0;
  const fit = () => { const d = Math.min(2, devicePixelRatio); w = scene.clientWidth; h = scene.clientHeight; canvas.width = w * d; canvas.height = h * d; pen.setTransform(d, 0, 0, d, 0, 0); };
  fit();
  let drawn = 0;
  const draw = (p: number) => {
    drawn = p;
    const columns = Math.round(Math.sqrt((5000 * w) / h)), rows = Math.ceil(5000 / columns);
    const gap = Math.max(w / columns, h / rows), zoom = fall(34, 1, smooth(p / 0.8)), step = gap * zoom, r = Math.min(13, step * 0.2);
    // Keeps a dot at the same place on the screen while the field shrinks around it.
    const cx = w * 0.62, cy = h * 0.42, ix = Math.round(columns * 0.62), iy = Math.round(rows * 0.42);
    pen.clearRect(0, 0, w, h);
    pen.fillStyle = '#93A6DB';
    pen.beginPath();
    for (let y = 0; y < rows; y++) {
      const py = cy + (y - iy) * step; if (py < -r || py > h + r) continue;
      for (let x = 0; x < columns; x++) {
        const px = cx + (x - ix) * step; if (px < -r || px > w + r || (x === ix && y === iy)) continue;
        pen.moveTo(px + r, py); pen.arc(px, py, r, 0, 6.2832);
      }
    }
    pen.fill();
    pen.fillStyle = '#1F3E94'; pen.beginPath(); pen.arc(cx, cy, Math.max(r, 3.5), 0, 6.2832); pen.fill();
  };
  new ResizeObserver(() => { fit(); draw(drawn); }).observe(scene);
  scenes.push({ el: fact, read: through, paint: draw });
}

/* ---------- depth ---------- */
function depth() {
  // A sheet sinks back while the next one slides over it, and its drawing trails its words.
  const stacked = matchMedia('(min-width: 1000px) and (min-height: 720px)').matches;
  const sheets = stacked ? [...document.querySelectorAll<HTMLElement>('.sheet-row')] : [];
  sheets.forEach((sheet, i) => {
    const inner = sheet.querySelector<HTMLElement>('.sheet-in')!, figure = sheet.querySelector<HTMLElement>('.figure')!;
    scenes.push({ el: sheet, read: arriving, paint: (p) => { figure.style.transform = p < 0.999 ? `translateY(${(1 - p) * 26}vh)` : ''; } });
    const next = sheets[i + 1];
    if (next) scenes.push({ el: next, read: arriving, paint: (p) => { inner.style.transform = p > 0.001 ? `translateY(${p * -9}vh) scale(${1 - p * 0.1})` : ''; inner.style.opacity = String(1 - p * 0.75); } });
  });

  // The big plate opens from a window to the full width.
  const lead = document.querySelector<HTMLElement>('.lead')!, plate = lead.querySelector<HTMLElement>('.vignette')!;
  scenes.push({ el: lead, read: (b, h) => clamp((h - b.top) / (h * 0.85)), paint: (p) => {
    const t = smooth(p);
    lead.style.clipPath = t < 0.999 ? `inset(${(1 - t) * 12}% ${(1 - t) * 24}% ${(1 - t) * 12}% ${(1 - t) * 24}%)` : '';
    plate.style.transform = t < 0.999 ? `scale(${1.22 - 0.22 * t})` : '';
  } });

  // Things nearer to the reader move more than the page, things further away move less.
  // On phones the words are stacked with small gaps, so a moving figure would cover them.
  if (!matchMedia('(max-width: 760px)').matches) document.querySelectorAll<HTMLElement>('[data-drift]').forEach((el) => {
    const amount = Number(el.dataset.drift), frame = el.parentElement!;
    scenes.push({ el: frame, read: passing, paint: (p) => { el.style.translate = `0 ${(0.5 - p) * amount}vh`; } });
  });
}

/* ---------- words ---------- */
/** Headings rise out of the line they stand on, word by word, once. */
function headings() {
  const seen = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    e.target.classList.add('up');
    seen.unobserve(e.target);
  }), { rootMargin: '0px 0px -12% 0px' });
  document.querySelectorAll<HTMLElement>('.big, .sheet-copy h3, .job-side h3, .close h2').forEach((h) => {
    let n = 0;
    const split = (node: Node) => [...node.childNodes].forEach((child) => {
      if (child.nodeType !== 3) { split(child); return; }
      const parts = child.textContent!.split(/(\s+)/).filter(Boolean).map((word) => {
        if (/^\s+$/.test(word)) return document.createTextNode(' ');
        const mask = document.createElement('span'), inner = document.createElement('span');
        mask.className = 'rise'; inner.textContent = word; inner.style.setProperty('--n', String(n++));
        mask.append(inner);
        return mask;
      });
      (child as ChildNode).replaceWith(...parts);
    });
    split(h);
    h.classList.add('split');
    seen.observe(h);
  });
}

export function startMotion() {
  results(); depth(); headings();
  // The bar at the top takes the colour of the result under it.
  const nav = document.querySelector<HTMLElement>('.nav')!, facts = [...document.querySelectorAll<HTMLElement>('.fact')];
  let held = false;
  const tone = () => {
    const i = facts.findIndex((f) => { const b = f.getBoundingClientRect(); return b.top <= 30 && b.bottom > 30; });
    if (i < 0) { if (held && facts[0].getBoundingClientRect().top < 0) nav.dataset.on = ''; held = false; return; }
    held = true;
    const p = scenes.find((s) => s.el === facts[i])!.now ?? 0, want = i === 3 || (i === 2 ? p < 0.72 : p > (i ? 0.16 : 0.3)) ? '' : 'ink';
    if (nav.dataset.on !== want) nav.dataset.on = want;
  };
  let last = performance.now();
  const frame = (now: number) => {
    requestAnimationFrame(frame);
    const ease = 1 - Math.exp(-clamp((now - last) / 1000, 0, 0.05) * 12), height = innerHeight;
    last = now;
    // Read every position first, then write, so the browser lays the page out once.
    const todo: [Scene, number][] = [];
    for (const s of scenes) {
      const box = s.el.getBoundingClientRect();
      const near = box.bottom > -height * 0.5 && box.top < height * 1.5;
      if (!near && s.now !== undefined) { const end = s.read(box, height); if (Math.abs(end - s.now) < 1e-4) continue; todo.push([s, end]); continue; }
      const want = s.read(box, height), from = s.now ?? want;
      let next = from + (want - from) * ease;
      if (Math.abs(want - next) < 0.0004) next = want;
      if (next !== s.now) todo.push([s, next]);
    }
    for (const [s, p] of todo) { s.now = p; s.paint(p); }
    tone();
  };
  requestAnimationFrame(frame);
}
