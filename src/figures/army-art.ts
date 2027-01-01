import HL, { type Point } from '../lib/hairline.js';
import { Army, PER_SQUAD, SQUADS, STEPS, type Worker } from './army';
import { setClass, show } from './figure';

export const BOX = [0, 0, 440, 410] as const;
export const MEANS = 'An army of agents. One orchestrator commands three supervisors, and each supervisor commands four workers. Each worker stands on a stack of its saved steps. One worker has fallen, and its stack is still there.';
const DX = 66, DY = 50, TILE = 17, LANE = 31, PLATE = 4.2;
const FIRST_DOWN = 6;

const mk = HL.mk;
const clamp = (v: number) => Math.min(1, Math.max(0, v));
const ease = (v: number) => 1 - (1 - clamp(v)) ** 3;

/* Soldiers, drawn from the ground up: 0,0 is the middle of the hem. */
const CLOAK = 'M-10 0C-9.4 -9 -8.6 -17 -7 -23Q-5.4 -27 0 -27Q5.4 -27 7 -23C8.6 -17 9.4 -9 10 0A10 5 0 0 1 -10 0Z';
const SHADE = 'M3.4 -25.8Q6 -25.4 7 -23C8.6 -17 9.4 -9 10 0A10 5 0 0 1 5 4.3C5.4 -7 4.8 -17 3.4 -25.8Z';
const FOLDS = 'M-1.4 -25C-2.6 -15 -3 -5 -2.6 4.8M3.4 -25C4.8 -16 5.4 -6 5 4.3';
const HELM = 'M-5 -28.4V-33.4A5 5.8 0 0 1 5 -33.4V-28.4Q2.6 -25.4 0 -25.2Q-2.6 -25.4 -5 -28.4Z';
const VISOR = 'M-3.3 -31.4H3.3M0 -31.4V-27.6';

function soldier(parent: Element) {
  const g = mk('g', {}, parent);
  mk('path', { d: 'M11.5 3.5V-43', class: 'pole' }, g);
  mk('path', { d: 'M11.5 -51L13.6 -44.6L11.5 -42L9.4 -44.6Z', class: 'body' }, g);
  mk('path', { d: CLOAK, class: 'body' }, g);
  mk('path', { d: SHADE, class: 'shade' }, g);
  mk('path', { d: FOLDS, class: 'fold' }, g);
  mk('path', { d: 'M6.6 -21.5Q10.6 -20.5 11.5 -16.5', class: 'body arm' }, g);
  mk('path', { d: HELM, class: 'body' }, g);
  mk('path', { d: VISOR, class: 'visor' }, g);
  mk('ellipse', { cx: -6.6, cy: -11.5, rx: 5.6, ry: 7.4, class: 'body' }, g);
  mk('ellipse', { cx: -6.6, cy: -11.5, rx: 2, ry: 2.8, class: 'fold' }, g);
  return g;
}

function supervisor(parent: Element) {
  const g = mk('g', { transform: 'scale(1.24)' }, parent);
  mk('path', { d: 'M12 3.5V-55', class: 'pole' }, g);
  mk('path', { d: 'M12 -54L27 -50.5L22.5 -47L27 -43L12 -40Z', class: 'body' }, g);
  mk('path', { d: 'M12 -54L27 -50.5L22.5 -47L27 -43L12 -40Z', class: 'shade' }, g);
  mk('path', { d: 'M-3.2 -38C-2.4 -45 8.4 -45.6 9.6 -33C7.6 -36.6 5.6 -38 3 -38.4Z', class: 'body plume' }, g);
  mk('path', { d: CLOAK, class: 'body' }, g);
  mk('path', { d: SHADE, class: 'shade' }, g);
  mk('path', { d: FOLDS, class: 'fold' }, g);
  mk('path', { d: 'M-8.6 -19.5Q-9 -25.5 -3.4 -26.6M8.6 -19.5Q9 -25.5 3.4 -26.6', class: 'fold' }, g);
  mk('path', { d: 'M6.6 -21.5Q11 -20.5 12 -16.5', class: 'body arm' }, g);
  mk('path', { d: HELM, class: 'body' }, g);
  mk('path', { d: VISOR, class: 'visor' }, g);
  return g;
}

/** The commander: a planted sword, and a standard with the star from the site's own mark. */
function orchestrator(parent: Element) {
  const g = mk('g', { transform: 'scale(1.5)' }, parent);
  mk('path', { d: 'M15 1V-66', class: 'pole' }, g);
  mk('path', { d: 'M15 -62H35V-37L25 -42L15 -37Z', class: 'body' }, g);
  mk('path', { d: 'M15 -62H35V-37L25 -42L15 -37Z', class: 'shade' }, g);
  mk('path', { d: 'M25 -60L26.3 -53.3L33 -52L26.3 -50.7L25 -44L23.7 -50.7L17 -52L23.7 -53.3Z', class: 'star' }, g);
  mk('path', { d: 'M-15 1.5C-13 -9 -11 -18 -9 -24Q-6 -29 0 -29Q6 -29 9 -24C11 -18 13 -9 15 1.5A15 7 0 0 1 -15 1.5Z', class: 'body' }, g);
  mk('path', { d: 'M5 -28Q8 -26.6 9 -24C11 -18 13 -9 15 1.5A15 7 0 0 1 8.6 7.2C8.6 -6 7.4 -17 5 -28Z', class: 'shade' }, g);
  mk('path', { d: 'M-5 -27C-7.4 -16 -8.6 -5 -8.6 7.2M5 -27C7.4 -16 8.6 -5 8.6 7.2', class: 'fold' }, g);
  mk('path', { d: 'M-9.6 -20.5Q-10.4 -27.5 -4 -28.6M9.6 -20.5Q10.4 -27.5 4 -28.6', class: 'fold' }, g);
  mk('path', { d: 'M-4.6 -36C-9 -37 -10.4 -42 -9 -46.5C-7.4 -43 -5.6 -41 -3 -40ZM4.6 -36C9 -37 10.4 -42 9 -46.5C7.4 -43 5.6 -41 3 -40Z', class: 'body' }, g);
  mk('path', { d: HELM, class: 'body' }, g);
  mk('path', { d: VISOR, class: 'visor' }, g);
  mk('path', { d: 'M-1.3 -13.6L-1.3 3.6L0 7L1.3 3.6L1.3 -13.6Z', class: 'body' }, g);
  mk('path', { d: 'M-5 -13.6H5M0 -13.6V-18.4', class: 'visor' }, g);
  return g;
}

/** Spear, shield and helmet left on the plate. */
function remains(parent: Element) {
  const g = mk('g', { class: 'remains', transform: 'scale(1.12)' }, parent);
  mk('path', { d: 'M-17 -4.6L13 5.4M17.6 7L12 6.8L13.6 3.8Z', class: 'pole' }, g);
  mk('ellipse', { cx: -5, cy: 4.4, rx: 6.4, ry: 3, class: 'body' }, g);
  mk('ellipse', { cx: -5, cy: 4.4, rx: 2.2, ry: 1, class: 'fold' }, g);
  const helm = mk('g', { transform: 'translate(-19 15) rotate(64)' }, g);
  mk('path', { d: HELM, class: 'body' }, helm);
  mk('path', { d: VISOR, class: 'fold' }, helm);
  return g;
}

export interface Drawing {
  army: Army;
  strikeSquad(): void;
  arise(): void;
}

/** Draws the army into the svg. `changed` runs after every event, so the page can update its words and buttons. */
export function mountArmy(stage: HTMLElement, svg: SVGSVGElement, changed: (army: Army) => void): Drawing {
  const C = HL.Cam(45, 0.5, 1.4);
  const at = (i: number): [number, number] => [Math.floor(i / PER_SQUAD) * DX, ((i % PER_SQUAD) + 1.15) * DY];
  const CHIEF: [number, number] = [-64, -70];
  HL.fit(C, [[-TILE, at(3)[1] + TILE, 0], [2 * DX + TILE, at(3)[1] + TILE, 0], [CHIEF[0], CHIEF[1], 106], [2 * DX + 20, -20, 0]], 200, 199);
  const P = HL.proj(C), front = HL.facing(C);
  const floor = (points: [number, number][]) => points.map(([x, y]) => P(x, y, 0));
  const plate = (parent: Element, x: number, y: number, half: number, z0: number, z1: number, cls = '') => {
    const [ring, inner] = HL.rings(x - half, y - half, x + half, y + half, 5, 1.2);
    const paths = HL.prism(P, front, ring, inner, z0, z1);
    const g = mk('g', { class: `plate ${cls}` }, parent);
    mk('path', { d: paths.sil }, g);
    mk('path', { d: paths.crease, class: 'crease' }, g);
    return g;
  };

  // Everything that rises out of a plate is cut off at the ground.
  const defs = mk('defs', {}, svg);
  const clip = mk('clipPath', { id: 'army-ground' }, defs);
  mk('path', { d: 'M-40 -90H40V0H17A17 8.5 0 0 1 -17 0H-40Z' }, clip);

  // The chain of command, on the ground: one line down from the top, one lane for each squad, one branch for each worker.
  const BUS = CHIEF[1];
  const wires = mk('g', { class: 'wires' }, svg);
  const wire = (points: [number, number][], cls = '') => mk('path', { d: HL.open(floor(points)), class: cls }, wires);
  wire([CHIEF, [2 * DX, BUS]]);
  for (let s = 0; s < SQUADS; s++) {
    wire([[s * DX, BUS], [s * DX, 0], [s * DX + LANE, 0], [s * DX + LANE, at(PER_SQUAD - 1)[1]]]);
  }
  const branches = Array.from({ length: SQUADS * PER_SQUAD }, (_, i) => { const [x, y] = at(i); return wire([[x + LANE, y], [x + TILE, y]]); });
  const route = (i: number): Point[] => {
    const [x, y] = at(i);
    return floor([CHIEF, [x, BUS], [x, 0], [x + LANE, 0], [x + LANE, y], [x + TILE, y]]);
  };
  const along = (points: Point[], part: number): Point => {
    const lengths = points.slice(1).map((p, k) => Math.hypot(p[0] - points[k][0], p[1] - points[k][1]));
    let left = clamp(part) * lengths.reduce((a, b) => a + b, 0);
    for (let k = 0; k < lengths.length; k++) {
      if (left <= lengths[k] || k === lengths.length - 1) {
        const t = lengths[k] ? left / lengths[k] : 0;
        return [HL.lerp(points[k][0], points[k + 1][0], t), HL.lerp(points[k][1], points[k + 1][1], t)];
      }
      left -= lengths[k];
    }
    return points[0];
  };
  const signals = mk('g', {}, svg);

  // Far to near, so a nearer figure covers a farther one.
  const put = (el: Element, [x, y]: Point) => el.setAttribute('transform', `translate(${HL.r2(x)} ${HL.r2(y)})`);
  plate(svg, ...CHIEF, 30, 0, 6, 'rank');
  plate(svg, ...CHIEF, 24, 6, 12, 'rank');
  const chief = mk('g', {}, svg);
  put(chief, P(...CHIEF, 12));
  orchestrator(chief);

  type View = { paint(w: Worker, dt: number): boolean };
  const views: View[] = [];
  const cells = [
    ...Array.from({ length: SQUADS }, (_, s) => ({ x: s * DX, y: 0, draw: () => {
      plate(svg, s * DX, 0, 20, 0, 6, 'rank');
      const g = mk('g', {}, svg);
      put(g, P(s * DX, 0, 6));
      supervisor(g);
    } })),
    ...Array.from({ length: SQUADS * PER_SQUAD }, (_, i) => ({ x: at(i)[0], y: at(i)[1], draw: () => { views[i] = worker(i); } })),
  ];

  function worker(i: number): View {
    const [x, y] = at(i);
    const g = mk('g', { class: 'worker' }, svg);
    plate(g, x, y, TILE, 0, 2.4, 'base');
    const stack = Array.from({ length: STEPS }, (_, n) => plate(g, x, y, TILE - 2, 2.4 + n * PLATE, 2.4 + (n + 1) * PLATE));
    const [edge] = HL.rings(x - TILE + 2, y - TILE + 2, x + TILE - 2, y + TILE - 2, 5, 1.2);
    const now = mk('path', { d: HL.poly(HL.ringAt(P, edge, 0)), class: 'now', pathLength: 1 }, g);
    const ground = P(x, y, 0);
    const top = mk('g', {}, g);
    const pool = mk('ellipse', { rx: 17, ry: 8.5, class: 'pool' }, top);
    const left = remains(top);
    const rays = mk('path', { class: 'rays' }, top);
    const cut = mk('g', { 'clip-path': 'url(#army-ground)' }, top);
    const body = soldier(cut);
    const hit = mk('ellipse', { cx: 0, cy: -16, rx: 24, ry: 30, class: 'hit' }, top);
    hit.addEventListener('click', () => {
      if (!(army.workers[i].phase === 'down' ? army.arise(i).length : army.strike(i))) return;
      refresh();
    });
    const height = HL.spring(2.4, { eps: 0.02 });
    let started = false, clock = i;

    return { paint(w, dt) {
      clock += dt;
      height.t = 2.4 + w.saved * PLATE;
      if (!started) { height.x = height.t; started = true; }
      const moving = HL.stepS(height, dt);
      const z = height.x, lift = ground[1] - P(x, y, z)[1];
      stack.forEach((p, n) => show(p, z > 2.4 + n * PLATE + PLATE * 0.5));
      put(top, [ground[0], ground[1] - lift]);
      put(now, [0, -lift]);
      now.setAttribute('stroke-dasharray', `${HL.r2(w.progress)} 2`);
      show(now, w.phase === 'work' && w.progress > 0.02);

      // up: how much of the soldier stands above the ground. tilt: how far it has fallen over.
      let up = 1, tilt = 0, glow = 0, seen = 1;
      if (w.phase === 'falling') { tilt = w.t ** 2; seen = 1 - clamp((w.t - 0.72) / 0.28); }
      if (w.phase === 'down' || w.phase === 'called') { up = 0; seen = 0; }
      if (w.phase === 'called') glow = w.t ** 3 * 0.5;
      if (w.phase === 'rising') { up = ease((w.t - 0.12) / 0.8); glow = Math.sin(Math.PI * clamp(w.t * 0.96 + 0.1)); }
      if (w.phase === 'failing') { up = 0.56 * Math.sin(Math.PI * clamp(w.t)) ** 0.8; glow = up * 1.2; }
      if (w.phase === 'arriving') { seen = ease(w.t); }
      const dark = w.phase === 'rising' || w.phase === 'failing' || (w.shadow && w.phase !== 'arriving');
      setClass(g, `worker ${w.phase}${dark ? ' shadow' : ''}`);
      const away = w.phase === 'arriving' ? -26 * (1 - ease(w.t)) : 0;
      body.setAttribute('transform', `translate(0 ${HL.r2((1 - up) * 58 + away)}) rotate(${HL.r2(-82 * tilt)}) scale(1.08)`);
      body.style.opacity = String(HL.r2(seen));
      show(cut, seen > 0 && up > 0.01);
      if (w.phase === 'falling') cut.style.clipPath = 'none'; else cut.style.clipPath = '';

      const flat = w.phase === 'down' || w.phase === 'called' ? 1 : w.phase === 'falling' ? clamp((w.t - 0.7) / 0.3) : w.phase === 'rising' ? 1 - clamp(w.t / 0.25) : w.phase === 'failing' ? 1 - clamp(up / 0.3) : 0;
      left.style.opacity = String(HL.r2(flat));
      const wet = dark || flat > 0 ? Math.max(flat * 0.86, glow, w.shadow ? 0.72 : 0) : 0;
      pool.setAttribute('rx', String(HL.r2(18 * wet))); pool.setAttribute('ry', String(HL.r2(9 * wet)));

      // Strokes that rise with a soldier. A risen one keeps three short ones.
      const rest = w.shadow && w.phase === 'work' ? 1 : 0;
      if (glow > 0.02 || rest) {
        const lines = glow > 0.02 ? 11 : 5;
        rays.setAttribute('d', Array.from({ length: lines }, (_, n) => {
          const a = (n / (lines - 1)) * 2 - 1, wave = 0.5 + 0.5 * Math.sin(clock * (glow > 0.02 ? 9 : 2.2) + n * 2.4);
          const rx = a * 17, base = -Math.sqrt(1 - a * a) * 7.5 * (n % 2 ? 1 : -1);
          const tall = glow > 0.02 ? glow * (26 + 46 * wave) : 12 + 22 * wave, from = glow > 0.02 ? 0 : 8 + 8 * wave;
          return `M${HL.r2(rx)} ${HL.r2(base - from)}V${HL.r2(base - from - tall)}`;
        }).join(''));
      }
      show(rays, glow > 0.02 || rest > 0);
      setClass(branches[i], ['down', 'falling', 'failing'].includes(w.phase) ? 'lost' : w.phase === 'rising' || w.phase === 'arriving' ? 'live' : '');
      return moving;
    } };
  }
  cells.sort((a, b) => a.x + a.y - b.x - b.y).forEach((c) => c.draw());

  // Names, outside the formation.
  const label = (words: string, x: number, y: number, anchor: 'start' | 'middle' | 'end', lead: string) => {
    mk('path', { d: lead, class: 'lead-line' }, svg);
    mk('text', { x, y, 'text-anchor': anchor }, svg).textContent = words;
  };
  const r = HL.r2;
  { const [x, y] = P(...CHIEF, 46); label('orchestrator', x - 62, y + 3, 'end', `M${r(x - 58)} ${r(y)}H${r(x - 24)}`); }
  { const [x, y] = P(2 * DX, 0, 6); label('supervisor', x + 11, y - 86, 'start', `M${r(x + 15)} ${r(y - 82)}V${r(y - 72)}`); }
  { const [x, y] = P(...at(11), 0); label('worker', x, y + 42, 'middle', `M${r(x)} ${r(y + 31)}V${r(y + 21)}`); }
  { const [x, y] = P(...at(3), 0); label('saved steps', x - 28, y + 54, 'start', `M${r(x - 20)} ${r(y + 43)}V${r(y + 14)}`); }

  // Orders going down, and finished tasks going up.
  const dots = new Map<SVGElement, { points: Point[]; t: number; time: number; up: boolean }>();
  const send = (i: number, up: boolean) => {
    if (HL.reducedMotion()) return;
    dots.set(mk('circle', { r: up ? 2 : 3.4, class: up ? 'result' : 'order' }, signals), { points: up ? route(i).reverse() : route(i), t: 0, time: up ? 1.5 : 0.6, up });
  };

  const army = new Army((i) => send(i, true));
  army.workers[FIRST_DOWN].saved = 3;
  army.strike(FIRST_DOWN);
  army.settle();

  let last = '';
  const tell = () => {
    const key = `${army.message}|${army.fallen}|${army.finished}|${army.repeated}|${army.busy}`;
    if (key !== last) { last = key; changed(army); }
  };
  const paint = (dt: number) => army.workers.forEach((w, i) => views[i].paint(w, dt));
  const seen = new Map<number, string>();
  const orders = () => army.workers.forEach((w, i) => {
    const key = `${w.phase}${w.tries}`;
    if (seen.get(i) !== key && w.phase === 'called') send(i, false);
    seen.set(i, key);
  });

  const loop = HL.register(stage, (dt) => {
    if (HL.reducedMotion()) return false;
    army.step(dt);
    orders();
    for (const [el, d] of dots) {
      d.t += dt / d.time;
      if (d.t >= 1) { el.parentNode?.removeChild(el); dots.delete(el); continue; }
      const [x, y] = along(d.points, d.t);
      el.setAttribute('cx', String(r(x))); el.setAttribute('cy', String(r(y)));
    }
    paint(dt);
    tell();
    return true;
  });
  function refresh() {
    if (HL.reducedMotion()) { army.settle(); paint(1); }
    tell();
    loop.wake();
  }
  paint(0);
  tell();
  loop.wake();
  return {
    army,
    strikeSquad() { army.strikeSquad(); refresh(); },
    arise() { army.arise(); refresh(); },
  };
}
