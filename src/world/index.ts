import { Mesh, NearestFilter, Object3D, OrthographicCamera, PerspectiveCamera, PlaneGeometry, Scene, Vector3, WebGLRenderer, WebGLRenderTarget } from 'three';
import { buildCard, CORES, LANES, tokenAt, world } from './card';
import { ground, light, look, outline } from './engrave';

/** One camera position. az and el are degrees round and above the target, d the distance, ox and oy shift the picture on the screen. */
interface View { at: [number, number, number]; az: number; el: number; d: number; ox: number; oy: number; veil: number; lift: number }
// Hero, prefill, decode, batching (on the chip), deeper, and straight down for the way out.
const WIDE: View[] = [
  { at: [0, 30, 0], az: 17, el: 27, d: 430, ox: 0.235, oy: 0.02, veil: 0.97, lift: 1 },
  { at: [-14, 2, 34], az: -24, el: 15, d: 150, ox: 0.2, oy: 0.04, veil: 0.94, lift: 4.6 },
  { at: [-2, 5, 2], az: 30, el: 40, d: 112, ox: 0.18, oy: 0, veil: 0.92, lift: 5 },
  { at: [-1, 5.6, -1], az: 52, el: 17, d: 17, ox: 0.16, oy: 0.06, veil: 0.94, lift: 5 },
  { at: [-3, 5.6, -4], az: 88, el: 20, d: 9, ox: 0, oy: 0, veil: 0, lift: 5 },
  { at: [-3, 5.6, -4], az: 130, el: 84, d: 3.2, ox: 0, oy: 0, veil: 0, lift: 5 },
];
const TALL: View[] = [
  { at: [0, 30, 0], az: 24, el: 30, d: 800, ox: 0, oy: -0.255, veil: 0.97, lift: 1 },
  { at: [-22, 2, 30], az: -20, el: 24, d: 250, ox: 0, oy: -0.2, veil: 0.96, lift: 4.6 },
  { at: [-2, 5, 2], az: 30, el: 44, d: 185, ox: 0, oy: -0.2, veil: 0.96, lift: 5 },
  { at: [-1, 5.6, -1], az: 52, el: 22, d: 24, ox: 0, oy: -0.18, veil: 0.96, lift: 5 },
  { at: [-3, 5.6, -4], az: 88, el: 24, d: 10, ox: 0, oy: 0, veil: 0, lift: 5 },
  { at: [-3, 5.6, -4], az: 130, el: 84, d: 3.2, ox: 0, oy: 0, veil: 0, lift: 5 },
];
const CLOSE_WIDE: View = { at: [0, 13, 0], az: 34, el: 30, d: 470, ox: 0.25, oy: 0.06, veil: 0, lift: 0 };
const CLOSE_TALL: View = { at: [0, 13, 0], az: 34, el: 34, d: 600, ox: 0, oy: 0.02, veil: 0, lift: 0 };

const BOARD_TOP = 3;
const clamp = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (t: number) => { const u = clamp(t); return u * u * (3 - 2 * u); };
const between = (a: View, b: View, t: number): View => ({
  at: [0, 1, 2].map((i) => mix(a.at[i], b.at[i], t)) as View['at'], az: mix(a.az, b.az, t), el: mix(a.el, b.el, t),
  d: Math.exp(mix(Math.log(a.d), Math.log(b.d), t)), ox: mix(a.ox, b.ox, t), oy: mix(a.oy, b.oy, t), veil: mix(a.veil, b.veil, t), lift: mix(a.lift, b.lift, t),
});

/** A free part of the screen, as shares of its width and height. */
interface Room { left: number; right: number; top: number; bottom: number }
const corners = (x: [number, number], y: [number, number], z: [number, number]) => x.flatMap((a) => y.flatMap((b) => z.map((c) => new Vector3(a, b, c))));
/** The view from the same angle, moved back and aside until the whole card fills the room. */
function fit(view: View, room: Room, aspect: number): View {
  const up = view.lift * 62, outline = [...corners([-84, 78], [-4, 12], [-47, 49]), ...corners([-78, 78], [7 + up, 26 + up], [-42, 42])];
  const camera = new PerspectiveCamera(26, aspect, 0.1, 5000), centre = new Vector3(...view.at), az = (view.az * Math.PI) / 180, el = (view.el * Math.PI) / 180;
  let d = view.d, x = [0, 0], y = [0, 0];
  for (let i = 0; i < 6; i++) {
    camera.position.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(d).add(centre);
    camera.lookAt(centre); camera.updateMatrixWorld();
    const seen = outline.map((p) => p.clone().project(camera));
    x = [Math.min(...seen.map((p) => p.x)), Math.max(...seen.map((p) => p.x))].map((v) => (v + 1) / 2);
    y = [Math.max(...seen.map((p) => p.y)), Math.min(...seen.map((p) => p.y))].map((v) => (1 - v) / 2);
    if (i < 5) d *= Math.max((x[1] - x[0]) / (room.right - room.left), (y[1] - y[0]) / (room.bottom - room.top));
  }
  return { ...view, d, ox: (room.left + room.right - x[0] - x[1]) / 2, oy: (room.top + room.bottom - y[0] - y[1]) / 2 };
}
/** Where the text of an element ends, which can be well before its box does. */
const textEnd = (el: Element) => { const range = document.createRange(); range.selectNodeContents(el); return range.getBoundingClientRect().right; };

export function startWorld(canvas: HTMLCanvasElement) {
  const root = document.documentElement;
  const renderer = new WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
  const scene = new Scene(), card = buildCard(), camera = new PerspectiveCamera(26, 1, 0.1, 2000);
  scene.add(card.root);
  const target = new WebGLRenderTarget(4, 4, { count: 2, samples: 4 });
  target.textures[1].minFilter = target.textures[1].magFilter = NearestFilter;
  const back = new Mesh(new PlaneGeometry(2, 2), ground());
  back.frustumCulled = false; back.renderOrder = -1;
  scene.add(back);
  const finish = outline(target.textures[0], target.textures[1]);
  const flat = new Scene(), flatCamera = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const sheet = new Mesh(new PlaneGeometry(2, 2), finish);
  sheet.frustumCulled = false;
  flat.add(sheet);

  const header = document.querySelector<HTMLElement>('#top')!, footer = document.querySelector<HTMLElement>('footer.close')!;
  const nav = document.querySelector<HTMLElement>('.nav')!;
  const parts = [...document.querySelectorAll<HTMLElement>('.m-open, .m-step, .m-end')];
  // The same rule as in motion.css: words below the picture on phones and upright tablets, beside it everywhere else.
  const phone = matchMedia('(max-aspect-ratio: 1/1)');
  const words = [...document.querySelectorAll<HTMLElement>('.m-open h1, .m-intro > p, .acts, .m-step h2, .m-step p')];
  const title = document.querySelector<HTMLElement>('.m-open h1')!, ask = footer.querySelector<HTMLElement>('.close-act')!, base = footer.querySelector<HTMLElement>('.foot')!;

  // The scroll positions at which each view is reached.
  let marks: number[] = [], width = 0, height = 0, density = 1, ceiling = 2, views = WIDE, close = CLOSE_WIDE, rest: number[] = [];
  const measure = () => {
    width = canvas.clientWidth; height = canvas.clientHeight;
    density = Math.min(devicePixelRatio, phone.matches ? 1.75 : 2, ceiling);
    renderer.setPixelRatio(density);
    renderer.setSize(width, height, false);
    target.setSize(Math.round(width * density), Math.round(height * density));
    finish.uniforms.uPixel.value.set(0.55 * Math.max(1, density) / (width * density), 0.55 * Math.max(1, density) / (height * density));
    finish.uniforms.uSide.value = phone.matches ? 1 : 0;
    look.uPitch.value = 5.8 * density;
    // The card fills the room the words leave free: above them on a phone, beside them on a wide screen.
    const tall = phone.matches, aspect = width / height, place = (el: Element) => el.getBoundingClientRect().top + scrollY, bar = nav.offsetHeight / height;
    const gap = 20, ends = (...list: Element[]) => (Math.max(...list.map(textEnd)) + gap) / width;
    const fromEnd = (y: number) => (y - footer.getBoundingClientRect().bottom + height) / height; // on the screen once the page is scrolled to its end
    const baseTop = fromEnd(base.getBoundingClientRect().top) - gap / height;
    const beside = tall ? 0.4 : Math.max(...words.filter((w) => w.tagName === 'P').map((w) => w.getBoundingClientRect().right)) / width;
    finish.uniforms.uEdge.value = beside;
    const far = tall ? Math.max(1, 0.5 / aspect) * (aspect > 0.6 ? 0.78 : 1) : Math.max(1, 1.5 / aspect);
    views = (tall ? TALL : WIDE).map((v) => ({ ...v, d: v.d * far, ox: tall ? v.ox : v.ox * (beside / 0.4) }));
    views[0] = fit(views[0], tall ? { left: 0.03, right: 0.97, top: bar + 0.01, bottom: (place(title) - gap) / height } : { left: ends(title, ...document.querySelectorAll('.m-intro > p, .acts > *')), right: 0.985, top: bar + 0.02, bottom: 0.95 }, aspect);
    close = fit(tall ? CLOSE_TALL : CLOSE_WIDE, tall ? { left: 0.05, right: 0.95, top: fromEnd(ask.getBoundingClientRect().bottom) + gap / height, bottom: baseTop } : { left: ends(footer.querySelector('h2')!, ...ask.children), right: 0.975, top: bar + 0.02, bottom: baseTop }, aspect);
    rest = words.map(place);
    if (!tall) for (const w of words) w.style.opacity = w.style.visibility = '';
    const top = (el: Element) => el.getBoundingClientRect().top + scrollY;
    const line = phone.matches ? 0.62 : 0.5;
    const [, one, two, three, end] = parts;
    marks = [0, ...[one, two, three].map((p) => top(p) + p.offsetHeight / 2 - height * line), top(end) + height * 0.1, top(end) + end.offsetHeight - height];
  };
  measure();
  new ResizeObserver(measure).observe(document.body);

  // Names for the parts, held to their place in the scene. Each shows only while its step is being told.
  const tags = ([
    ['tokens of 4 requests', world(34, 118, 1), 0.75, 1.35], ['KV cache', world(43, 14, BOARD_TOP + 4), 0.75, 1.5], ['GPU chip', world(80, 30, BOARD_TOP + 4), 0.75, 1.5],
    ['KV cache', world(109, 20, BOARD_TOP + 4), 1.72, 2.35], ['next tokens', world(84, 70, BOARD_TOP + 3), 1.72, 2.35],
    ['cores of the chip', world(84, 38, BOARD_TOP + 3.6), 2.75, 3.3],
  ] as [string, [number, number, number], number, number][]).map(([text, point, from, to]) => {
    const el = document.createElement('span');
    el.className = 'tag'; el.textContent = text; el.setAttribute('aria-hidden', 'true');
    canvas.after(el);
    return { el, point: new Vector3(...point), from, to, on: false };
  });
  const spot = new Vector3();
  const placeTags = (ending: boolean) => tags.forEach((t) => {
    const near = !ending && at > t.from - 0.3 && at < t.to + 0.3;
    if (near) spot.copy(t.point).project(camera);
    const x = ((spot.x + 1) / 2) * width, y = ((1 - spot.y) / 2) * height;
    // A name never covers the words: they are on the left, or at the bottom on a phone.
    const clear = phone.matches ? y < height * 0.42 && y > 120 && x < width - 110 : x > width * 0.38 && x < width - 170 && y > 130;
    const on = near && at > t.from && at < t.to && clear;
    if (on !== t.on) { t.on = on; t.el.classList.toggle('on', on); }
    if (near) t.el.style.transform = `translate(${x}px, ${y}px)`;
  });

  const pointer = { x: 0, y: 0, sx: 0, sy: 0 };
  addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') { pointer.x = (e.clientX / width) * 2 - 1; pointer.y = (e.clientY / height) * 2 - 1; } }, { passive: true });

  const progress = () => {
    const y = scrollY;
    for (let i = 1; i < marks.length; i++) if (y < marks[i]) return i - 1 + clamp((y - marks[i - 1]) / (marks[i] - marks[i - 1]));
    return marks.length - 1;
  };

  const o = new Object3D(), eye = new Vector3(), centre = new Vector3();
  let at = progress(), lift = root.classList.contains('intro') ? 0 : 1, draw = root.classList.contains('intro') ? 0 : 1, time = 0, last = performance.now(), slow = 0;
  const finished = [0.2, 0.55, 0.8, 0.35], pace = [0.3, 0.22, 0.17, 0.26];

  const animate = (dt: number, ending: boolean) => {
    const busy = (i: number) => 1 - clamp(Math.abs(at - i) * 1.5); // how much view i is on screen
    const prefill = ending ? 0 : busy(1), decode = ending ? 0 : busy(2), batch = ending ? 0 : clamp(at - 2.2), flood = ending ? 0 : clamp(at - 4);

    card.fans.forEach((f, i) => { f.rotation.y += dt * (i ? 2.3 : 2.8); });

    // Tokens: many at once on the way in, one for each request on the way out.
    const inward = ending ? 0 : clamp(1.5 - Math.max(0, at - 1) * 2), outward = decode;
    LANES.forEach((_, lane) => {
      for (let k = 0; k < 12; k++) {
        const u = (time * (0.05 + 0.05 * prefill) + k / 12 + lane * 0.021) % 1;
        o.position.set(...tokenAt(lane, u)); o.scale.set(5, 2, 5).multiplyScalar(mix(1, 0.7, smooth((u - 0.6) * 8)) * clamp(inward) * smooth(u * 12) * smooth((1 - u) * 14) + 1e-4);
        o.updateMatrix(); card.coming.mesh.setMatrixAt(lane * 12 + k, o.matrix);
      }
      for (let k = 0; k < 4; k++) {
        const u = 1 - ((time * 0.22 + k / 4) % 1);
        o.position.set(...tokenAt(lane, u)); o.scale.set(5, 2, 5).multiplyScalar(mix(1, 0.7, smooth((u - 0.6) * 8)) * outward * smooth((1 - u) * 14) * smooth(u * 12) + 1e-4);
        o.updateMatrix(); card.leaving.mesh.setMatrixAt(lane * 4 + k, o.matrix);
      }
    });
    card.coming.mesh.instanceMatrix.needsUpdate = card.leaving.mesh.instanceMatrix.needsUpdate = true;

    // Memory fills with keys and values during prefill. Decode reads it again and again.
    const kept = ending ? 0 : clamp((at - 0.55) / 1.1), lit = card.memory.lit.array;
    for (let i = 0; i < lit.length; i++) lit[i] = smooth(kept * lit.length - i) * mix(1, 0.62 + 0.38 * Math.sin(time * 5 - i * 0.8), decode);
    card.memory.lit.needsUpdate = true;

    // Cores: all of them read the prompt, then four bands each work on one request.
    const cores = card.cores.lit.array;
    for (let r = 0; r < 4; r++) { finished[r] += dt * pace[r]; if (finished[r] > 1.25) finished[r] = -0.05; }
    for (let i = 0; i < cores.length; i++) {
      const col = i % CORES, row = Math.floor(i / CORES), noise = card.seed(i), band = Math.floor(row / (CORES / 4));
      const all = Math.max(0, Math.sin(time * 3.2 + noise * 40)) ** 6 * (0.35 + 0.65 * prefill);
      const edge = row % 8 === 7 ? 0 : smooth((finished[band] * CORES - col) * 0.6) * (finished[band] > 1 ? clamp((1.2 - finished[band]) * 6) : 1);
      const some = edge * (noise > 0.34 ? 1 : 0.0) * (0.7 + 0.3 * Math.sin(time * 6 + noise * 30));
      const out = smooth(flood * 2.2 - noise * 1.2);
      cores[i] = Math.max(mix(all, some, batch), out);
    }
    card.cores.lit.needsUpdate = true;
    finish.uniforms.uFlood.value = smooth((flood - 0.72) / 0.26);
    return finish.uniforms.uFlood.value > 0.5;
  };

  const frame = (now: number) => {
    requestAnimationFrame(frame);
    const dt = clamp((now - last) / 1000, 0, 0.05), real = now - last;
    last = now;
    const head = header.getBoundingClientRect(), foot = footer.getBoundingClientRect();
    const ending = foot.top < height && head.bottom <= 0;
    const visible = head.bottom > 0 || ending;
    canvas.style.visibility = visible ? 'visible' : 'hidden';
    if (!visible) { at = progress(); placeTags(true); return; }
    // Too slow for this screen: draw fewer pixels.
    slow = real > 24 && real < 200 ? slow + 1 : Math.max(0, slow - 0.5);
    if (slow > 40 && ceiling > 1) { ceiling = Math.max(1, ceiling - 0.35); slow = 0; measure(); }

    time += dt;
    const ease = (speed: number) => 1 - Math.exp(-dt * speed);
    at += (progress() - at) * ease(9);
    pointer.sx += (pointer.x - pointer.sx) * ease(3.5); pointer.sy += (pointer.y - pointer.sy) * ease(3.5);

    const i = Math.min(views.length - 2, Math.floor(at));
    let view = between(views[i], views[i + 1], smooth(at - i));
    if (ending) {
      const shown = clamp(1 - foot.top / height);
      view = { ...close };
      if (phone.matches) view.oy += (foot.bottom - height) / height; // below the words, so it has to move with them
      view.el += (1 - shown) * 34; view.az += Math.sin(time * 0.25) * 9 + (1 - shown) * 40;
    }
    // Words that have moved up over the picture fade out, so the two never mix.
    // At the top of the page every word is at rest and fully visible.
    if (phone.matches && head.bottom > 0) for (const w of words) {
      const y = w.getBoundingClientRect().top, full = w.closest('.m-step') ? height * 0.43 : rest[0], seen = clamp((y - full) / (height * 0.07) + 1);
      w.style.opacity = y > height ? '' : String(seen); w.style.visibility = seen > 0 || y > height ? '' : 'hidden';
    }
    if (phone.matches) { // the quiet area starts at the title, and lower down once the camera moves in
      const t = smooth(at); finish.uniforms.uEdge.value = mix((rest[0] - 6) / height, 0.56, t); finish.uniforms.uBand.value = mix(0.05, 0.18, t);
    }
    const waiting = root.classList.contains('intro') && !root.classList.contains('open');
    draw = root.classList.contains('intro') ? Math.min(1, draw + dt * 1.5) : 1;
    lift += ((waiting ? 0 : 1) - lift) * ease(waiting ? 30 : 3.4);
    look.uDraw.value = draw;
    card.cooler.position.y = ending ? 0 : view.lift * 62 * lift + (at < 1 ? Math.sin(time * 0.8) * 1.6 * lift : 0);
    card.lanes.mesh.visible = !ending;
    card.cooler.visible = view.lift < 4.4 || ending;
    const ox = mix(0, view.ox, ending ? 1 : lift), near = mix(0.8, 1, ending ? 1 : lift);

    const sway = clamp(view.d / 120, 0.25, 1);
    const az = ((view.az + pointer.sx * 9 * sway) * Math.PI) / 180, el = ((view.el + pointer.sy * 5 * sway) * Math.PI) / 180;
    centre.set(...view.at); if (!ending && at < 1) centre.y = mix(13, view.at[1], lift);
    eye.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)).multiplyScalar(view.d * near).add(centre);
    camera.position.copy(eye); camera.lookAt(centre);
    camera.aspect = width / height; camera.near = Math.max(0.05, view.d * 0.02); camera.far = view.d * 6 + 400;
    camera.setViewOffset(width, height, -ox * width, -view.oy * height, width, height);
    look.uFog.value.set(view.d * 1.6 + 30, view.d * 4.2 + 160);
    light.set(0.45 + pointer.sx * 0.5, 0.85, 0.35 + pointer.sy * 0.4).normalize();
    finish.uniforms.uVeil.value = view.veil * (ending ? 1 : lift);

    const tone = animate(dt, ending) ? '' : 'ink';
    if (!ending && head.bottom > 60 && nav.dataset.on !== tone) nav.dataset.on = tone;
    camera.updateMatrixWorld();
    placeTags(ending);

    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.render(flat, flatCamera);
  };
  requestAnimationFrame(frame);
}
