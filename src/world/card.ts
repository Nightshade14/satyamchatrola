import { BoxGeometry, BufferAttribute, BufferGeometry, CylinderGeometry, DynamicDrawUsage, ExtrudeGeometry, Group, InstancedBufferAttribute, InstancedMesh, Matrix4, Object3D, Path, Shape } from 'three';
import { engraved } from './engrave';

// The same graphics card as the line drawing (src/figures/card.ts), as solids. Card units: x along the length,
// y across the width, z up. In the world x and y are centred and z becomes the height.
const LENGTH = 156, WIDTH = 84, BOARD = 3, SLOT_EDGE = WIDTH + 8;
export const LANES = [34, 48, 62, 76];
export const CORES = 32;
type Box = [x0: number, y0: number, x1: number, y1: number, z0: number, z1: number];
const MEMORY: [number, number, number, number][] = [
  ...[38, 104].flatMap((x) => [7, 24, 41].map((y): [number, number, number, number] => [x, y, x + 10, y + 15])),
  [61, 6, 74, 16], [79, 6, 92, 16],
];
const FANS = [[41, 42], [115, 42]];
const range = (from: number, to: number, step: number) => Array.from({ length: Math.ceil((to - from) / step) }, (_, i) => from + i * step);
export const world = (x: number, y: number, z: number): [number, number, number] => [x - LENGTH / 2, z, y - WIDTH / 2];

const unit = new BoxGeometry(1, 1, 1);
const plain = engraved();
let nextId = 1;
/** Neighbouring parts need different ids, because the outline is drawn where the id changes. */
const ids = (n: number) => Float32Array.from({ length: n }, () => (((nextId++ * 37) % 251) + 2) / 255);

function instances(geometry: BufferGeometry, matrices: Matrix4[], material = plain) {
  const own = geometry.clone();
  const mesh = new InstancedMesh(own, material, matrices.length);
  matrices.forEach((m, i) => mesh.setMatrixAt(i, m));
  const lit = new InstancedBufferAttribute(new Float32Array(matrices.length), 1).setUsage(DynamicDrawUsage);
  own.setAttribute('aLit', lit);
  own.setAttribute('aId', new InstancedBufferAttribute(ids(matrices.length), 1));
  mesh.frustumCulled = false;
  return { mesh, lit };
}
const boxAt = ([x0, y0, x1, y1, z0, z1]: Box) => {
  const o = new Object3D();
  o.position.set(...world((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2));
  o.scale.set(x1 - x0, z1 - z0, y1 - y0);
  o.updateMatrix();
  return o.matrix;
};
const boxes = (list: Box[]) => instances(unit, list.map(boxAt));
const one = (geometry: BufferGeometry) => instances(geometry, [new Matrix4()]);

/** A rounded plate with holes, lying flat, its top at height z. */
function plate(x0: number, y0: number, x1: number, y1: number, r: number, z: number, thick: number, holes: [number, number, number][] = []) {
  const s = new Shape();
  s.moveTo(x0 + r, y0); s.lineTo(x1 - r, y0); s.absarc(x1 - r, y0 + r, r, -Math.PI / 2, 0, false);
  s.lineTo(x1, y1 - r); s.absarc(x1 - r, y1 - r, r, 0, Math.PI / 2, false);
  s.lineTo(x0 + r, y1); s.absarc(x0 + r, y1 - r, r, Math.PI / 2, Math.PI, false);
  s.lineTo(x0, y0 + r); s.absarc(x0 + r, y0 + r, r, Math.PI, Math.PI * 1.5, false);
  for (const [x, y, radius] of holes) { const h = new Path(); h.absarc(x, y, radius, 0, Math.PI * 2, true); s.holes.push(h); }
  const bevel = Math.min(1.1, thick / 3);
  const g = new ExtrudeGeometry(s, { depth: thick - 2 * bevel, bevelSize: bevel, bevelThickness: bevel, bevelOffset: -bevel, bevelSegments: 2, curveSegments: 40 });
  g.rotateX(Math.PI / 2);
  g.translate(-LENGTH / 2, z - bevel, -WIDTH / 2);
  return g;
}

/** Nine swept, pitched blades round a hub. */
function fan() {
  const BLADES = 9, HUB = 8.5, TIP = 28, R = 9, C = 4, at: number[] = [], faces: number[] = [];
  for (let b = 0; b < BLADES; b++) {
    const first = at.length / 3;
    for (let i = 0; i <= R; i++) for (let k = 0; k <= C; k++) {
      const r = HUB + ((TIP - HUB) * i) / R;
      const angle = (b / BLADES) * Math.PI * 2 + 0.55 * (i / R) ** 2 + (0.34 + 0.34 * (i / R)) * (k / C);
      at.push(r * Math.cos(angle), 6 * (k / C) - 3, r * Math.sin(angle));
    }
    for (let i = 0; i < R; i++) for (let k = 0; k < C; k++) {
      const q = first + i * (C + 1) + k;
      faces.push(q, q + C + 1, q + 1, q + 1, q + C + 1, q + C + 2);
    }
  }
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(at), 3));
  g.setIndex(faces);
  g.computeVertexNormals();
  return g;
}

export function buildCard() {
  const root = new Group(), cooler = new Group();
  const add = (part: { mesh: InstancedMesh }, to: Group = root) => to.add(part.mesh);

  // Board, slot, contacts, bracket.
  add(one(plate(0, 0, LENGTH, WIDTH, 4, BOARD, 3)));
  add(boxes([[27, WIDTH - 1, 84, SLOT_EDGE, 0.3, BOARD - 0.5], [-5.5, -5, -3, WIDTH + 2, -4, 24]]));
  add(boxes(range(29.5, 83, 2.7).map((x): Box => [x, WIDTH + 1.3, x + 1.5, WIDTH + 7, BOARD - 0.5, BOARD - 0.1])));
  add(boxes(range(4, WIDTH - 8, 7).map((y): Box => [-6.2, y, -2.6, y + 3.6, 9, 19])));

  // Wires, as thin raised tracks.
  const tracks: Box[] = [];
  const track = (x0: number, y0: number, x1: number, y1: number) => tracks.push([Math.min(x0, x1) - 0.3, Math.min(y0, y1) - 0.3, Math.max(x0, x1) + 0.3, Math.max(y0, y1) + 0.3, BOARD, BOARD + 0.35]);
  LANES.forEach((x, i) => { const bend = 66 + i * 6, y = WIDTH - 24 + i * 6; track(x, WIDTH - 2, x, y); track(x, y, bend, y); track(bend, y, bend, 58); });
  for (const [x0, y0, x1, y1] of MEMORY) for (const o of [-4.5, -1.5, 1.5, 4.5]) {
    if (x0 > 60 && x1 < 93) track((x0 + x1) / 2 + o, y1, (x0 + x1) / 2 + o, 26);
    else { const y = Math.min(55, Math.max(29, (y0 + y1) / 2 + o)), side = x1 < 60; track(side ? x1 : x0, y, side ? 60 : 92, y); }
  }
  add(boxes(tracks));

  // Small power parts.
  const round: Matrix4[] = [];
  for (const y of range(20, 62, 12)) { const o = new Object3D(); o.position.set(...world(141, y, BOARD + 4)); o.scale.set(3.6, 8, 3.6); o.updateMatrix(); round.push(o.matrix); }
  add(instances(new CylinderGeometry(1, 1, 1, 28), round));
  add(boxes([
    ...range(16, 66, 12).map((y): Box => [14, y, 23, y + 8, BOARD, BOARD + 5]), ...range(14, 68, 14).map((y): Box => [122, y, 132, y + 10, BOARD, BOARD + 6]),
    [132, 2, 152, 12, BOARD, BOARD + 10], ...range(92, 116, 5).map((x): Box => [x, 66, x + 2.4, 67.6, BOARD, BOARD + 1]), ...range(96, 102, 3).flatMap((x) => range(20, 60, 5).map((y): Box => [x, y, x + 1.5, y + 2.6, BOARD, BOARD + 0.9])),
  ]));
  const memory = boxes(MEMORY.map(([x0, y0, x1, y1]): Box => [x0, y0, x1, y1, BOARD, BOARD + 4]));
  add(memory);

  // The chip: a carrier, a frame, and the grid of cores the camera flies into.
  add(boxes([[60, 26, 92, 58, BOARD, BOARD + 1.6], [63.5, 29.5, 88.5, 54.5, BOARD + 1.6, BOARD + 2.6]]));
  const cell = 23 / CORES, seed = (i: number) => { const v = Math.sin(i * 127.1 + 311.7) * 43758.5453; return v - Math.floor(v); };
  const grid = Array.from({ length: CORES * CORES }, (_, i): Box => {
    const col = i % CORES, row = Math.floor(i / CORES), x = 64.5 + col * cell, y = 30.5 + row * cell, r = seed(i);
    const tall = 0.12 + 0.5 * r * r + (seed(i * 7 + 3) > 0.94 ? 0.7 : 0);
    return [x + 0.07, y + 0.07, x + cell - 0.07, y + cell - 0.07, BOARD + 2.6, BOARD + 2.6 + tall];
  });
  const cores = instances(unit, grid.map(boxAt), engraved(0.35));
  add(cores);

  // The cooler: a shroud with two fans over a stack of fins.
  add(one(plate(0, 0, LENGTH, WIDTH, 9, 26, 9, FANS.map(([x, y]): [number, number, number] => [x, y, 30.5]))), cooler);
  add(boxes(range(6, LENGTH - 6, 3.2).map((x): Box => [x, 3, x + 0.9, WIDTH - 3, 9, 16.6])), cooler);
  add(boxes([[54, 20, 98, 64, 7, 9.4]]), cooler);
  const fans = FANS.map(([x, y]) => {
    const g = new Group(), [wx, , wz] = world(x, y, 0);
    g.position.set(wx, 21.5, wz);
    g.add(one(fan()).mesh, one(new CylinderGeometry(8.6, 8.6, 7, 40)).mesh, one(new CylinderGeometry(4.6, 4.6, 7.8, 32)).mesh);
    cooler.add(g);
    return g;
  });
  root.add(cooler);

  const spread = (n: number, sx: number, sy: number, sz: number) => {
    const o = new Object3D(); o.scale.set(sx, sy, sz); o.updateMatrix();
    return instances(unit, Array.from({ length: n }, () => o.matrix.clone()));
  };
  const coming = spread(LANES.length * 12, 5, 2, 5), leaving = spread(LANES.length * 4, 5, 2, 5);
  for (const t of [coming, leaving]) { t.lit.array.fill(1); t.mesh.instanceMatrix.setUsage(DynamicDrawUsage); add(t); }
  const lanes = boxes(LANES.flatMap((x) => [x - 4.6, x + 4.6].map((side): Box => [side - 0.15, SLOT_EDGE + 1, side + 0.15, SLOT_EDGE + 190, -2.2, -1.9])));
  add(lanes);

  return { root, cooler, fans, memory, cores, coming, leaving, lanes, seed };
}
export type Card = ReturnType<typeof buildCard>;

/** Where a token of a lane is, from far in front of the slot (0) to the chip (1). */
export function tokenAt(lane: number, u: number): [number, number, number] {
  const x = LANES[lane], bend = 66 + lane * 6, turn = WIDTH - 24 + lane * 6;
  const stops: [number, number, number][] = [[x, SLOT_EDGE + 190, -1], [x, SLOT_EDGE + 8, -1], [x, WIDTH + 3, BOARD + 1.4], [x, turn, BOARD + 1.4], [bend, turn, BOARD + 1.4], [bend, 58.5, BOARD + 1.4]];
  const long = [0.55, 0.1, 0.07, 0.14, 0.14];
  let left = Math.min(0.9999, Math.max(0, u));
  for (let i = 0; i < long.length; i++) {
    if (left < long[i]) { const t = left / long[i], [a, b] = [stops[i], stops[i + 1]]; return world(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t); }
    left -= long[i];
  }
  return world(...stops[stops.length - 1]);
}
