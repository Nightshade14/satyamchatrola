import HL, { type Point, type Solid } from '../lib/hairline.js';

// The graphics card in the hero, with its cooler lifted off. World units: x runs down to the right, y down to the
// left, z up. Parts are appended back to front, so a near part covers a far one.

const LENGTH = 156, WIDTH = 84, BOARD = 3, LIFT = 88, TOP = LIFT + 23;
export const SLOT_EDGE = WIDTH + 8;
export const LANES = [34, 48, 62, 76]; // the x of each request's lane of tokens, in front of the slot
const TILES = 6;
type Box = [x0: number, y0: number, x1: number, y1: number];
const CHIP: Box = [60, 26, 92, 58];
const MEMORY: Box[] = [
  ...[38, 104].flatMap((x) => [14, 34, 54].map((y): Box => [x, y, x + 10, y + 15])),
  ...[61, 79].map((x): Box => [x, 6, x + 13, 16]),
];
const FANS: Point[] = [[41, 42], [115, 42]];
const FAN = 31, HUB = 9, BLADES = 9;

const range = (from: number, to: number, step: number) => Array.from({ length: Math.ceil((to - from) / step) }, (_, i) => from + i * step);

export function drawCard(svg: SVGSVGElement) {
  const camera = HL.Cam(45, 0.5, 1.42);
  HL.fit(camera, [[0, 0, LIFT + 30], [LENGTH, WIDTH, 0], [0, WIDTH, 0], [LENGTH, 0, LIFT], [30, 158, -4], [84, 158, -4]], 200, 156);
  const project = HL.proj(camera), front = HL.facing(camera);
  const board = HL.mk('g', { class: 'iso' }, svg);
  let root = board;
  const shape = ([x0, y0, x1, y1]: Box, z0: number, z1: number, radius: number, inset: number) => {
    const [ring, inner] = HL.rings(x0, y0, x1, y1, radius, inset);
    return HL.prism(project, front, ring, inner, z0, z1);
  };
  const block = (at: Box, z0: number, z1: number, radius = 1.4, inset = 0.7) => {
    const solid = HL.solid(root);
    HL.put(solid, shape(at, z0, z1, radius, inset));
    return solid;
  };
  const line = (d: string, cls: string) => HL.mk('path', { d, class: cls }, root);
  const lines = (pairs: [Point, Point][], cls: string) => line(pairs.map(([a, b]) => HL.seg(a, b)).join(''), cls);

  // Lanes and tokens come first, so tokens slide out from under the slot.
  lines(LANES.flatMap((x) => [x - 5, x + 5].map((side): [Point, Point] => [project(side, SLOT_EDGE, -4), project(side, SLOT_EDGE + 66, -4)])), 'nf lo');
  const tile = shape([-3.8, -3.8, 3.8, 3.8], -4, -0.5, 1.2, 0.7);
  const tokens = LANES.map(() => Array.from({ length: TILES }, () => {
    const solid = HL.solid(root);
    HL.put(solid, tile);
    return solid;
  }));

  // Bracket with vents, board, and the slot with its contacts.
  const plate = (x: number, inset: number) =>
    HL.rrect(-4 + inset, -5 + inset, WIDTH + 2 - inset, 24 - inset, 3 - inset, 5).map((q) => project(x, q.u, q.v));
  HL.put(HL.solid(root), { sil: HL.poly(HL.hull([...plate(-5.5, 0), ...plate(-3, 0)])), crease: HL.poly(plate(-3, 1.1)) });
  line(range(4, WIDTH - 6, 7).map((y) => HL.poly(HL.rrect(y, 9, y + 3.4, 19, 1.6, 4).map((q) => project(-3, q.u, q.v)))).join(''), 'nf lo');
  block([0, 0, LENGTH, WIDTH], 0, BOARD, 4, 1.4);
  block([27, WIDTH, 84, SLOT_EDGE], 0, BOARD - 0.5, 1);
  lines(range(29.5, 83, 2.7).map((x) => [project(x, WIDTH + 1.3, BOARD - 0.5), project(x, WIDTH + 7, BOARD - 0.5)]), 'nf');

  // Wires: from the slot to the chip, and from each memory chip to the chip.
  const bus = line(LANES.map((x, i) => {
    const bend = 68 + i * 5, y = WIDTH - 6 - i * 1.5;
    return HL.open([project(x, WIDTH, BOARD), project(x, y, BOARD), project(bend, y - 6, BOARD), project(bend, CHIP[3], BOARD)]);
  }).join(''), 'nf');
  const wires = lines(MEMORY.flatMap(([x0, y0, x1, y1]) => [-3, 0, 3].map((offset): [Point, Point] => {
    if (x0 > CHIP[0] && x1 <= CHIP[2]) { // above the chip
      const x = (x0 + x1) / 2 + offset;
      return [project(x, y1, BOARD), project(x, CHIP[1], BOARD)];
    }
    const y = (y0 + y1) / 2 + offset, left = x1 < CHIP[0];
    return [project(left ? x1 : x0, y, BOARD), project(left ? CHIP[0] : CHIP[2], HL.clamp(y, CHIP[1] + 3, CHIP[3] - 3), BOARD)];
  })), 'nf');

  // Everything on the board, far to near: power parts that only belong there, the memory, and the chip.
  const memory: Solid[] = [], chip: Solid[] = [], cores: SVGPathElement[] = [];
  const power = (at: Box, height: number, radius?: number) => ({ at, draw: () => { block(at, BOARD, BOARD + height, radius); } });
  const parts = [
    ...range(20, 60, 12).map((y) => power([14, y, 22, y + 7], 5)),
    ...range(16, 60, 14).map((y) => power([124, y, 133, y + 9], 6)),
    ...range(20, 50, 14).map((y) => power([138, y, 145, y + 7], 8, 3.5)),
    power([132, 3, 152, 13], 9),
    ...MEMORY.map((at) => ({ at, draw: () => {
      memory.push(block(at, BOARD, BOARD + 4));
      lines(range(at[1] + 3, at[3] - 2, 2.4).map((y) => [project(at[0] + 2.5, y, BOARD + 4), project(at[2] - 2.5, y, BOARD + 4)]), 'nf lo');
    } })),
    { at: CHIP, draw: () => {
      const [x0, y0, x1, y1] = CHIP, z = BOARD + 5.5;
      chip.push(block(CHIP, BOARD, BOARD + 3), block([x0 + 5, y0 + 5, x1 - 5, y1 - 5], BOARD + 3, z, 1.2, 0.6));
      for (const x of range(x0 + 7, x0 + 25, 4.6)) for (const y of range(y0 + 7, y0 + 25, 4.6)) {
        cores.push(line(HL.poly(HL.ringAt(project, HL.rrect(x, y, x + 3.8, y + 3.8, 0.6, 3), z)), 'nf lo'));
      }
    } },
  ];
  parts.sort((a, b) => a.at[0] + a.at[1] - b.at[0] - b.at[1]).forEach((part) => part.draw());

  // The cooler. Dashed lines show where it came from.
  lines([[2, WIDTH - 2], [LENGTH - 2, WIDTH - 2], [LENGTH - 2, 2]].map(([x, y]) => [project(x, y, BOARD), project(x, y, LIFT)]), 'nf dash guide');
  // Its own group, so the opening can lower it onto the board: --drop is how far, in drawing units.
  const closed = project(0, 0, 0)[1] - project(0, 0, LIFT - 17)[1];
  root = HL.mk('g', { class: 'cooler', style: `--drop:${HL.r2(closed)}px` }, board);
  block([54, 20, 98, 64], LIFT - 3, LIFT, 2, 0.8);
  block([4, 2, LENGTH - 4, WIDTH - 2], LIFT, LIFT + 12, 2, 1);
  lines([
    ...range(8, LENGTH - 6, 4).map((x): [Point, Point] => [project(x, WIDTH - 2, LIFT + 11), project(x, WIDTH - 2, LIFT + 1)]),
    ...range(6, WIDTH - 4, 4).map((y): [Point, Point] => [project(LENGTH - 4, y, LIFT + 11), project(LENGTH - 4, y, LIFT + 1)]),
  ], 'nf lo');
  block([0, 0, LENGTH, WIDTH], LIFT + 14, TOP, 9, 2.2);
  const circle = ([x, y]: Point, r: number) => HL.poly(HL.circ(r, 56).map((q) => project(x + q.u, y + q.v, TOP)));
  const blades = FANS.map((fan) => {
    line(circle(fan, FAN), 'nf sil');
    line(circle(fan, FAN - 1.8), 'nf lo');
    const path = line('', 'nf');
    line(circle(fan, HUB), 'sil');
    line(circle(fan, 5), 'nf lo');
    return path;
  });

  const origin = project(0, 0, 0);
  return {
    memory, chip, cores, wires, bus, tokens,
    at: { slot: project(31, SLOT_EDGE, 1), chip: project(81, 47, BOARD + 5.5), memory: project(109, 62, BOARD + 4) },
    /** Puts a token on a lane, `y` world units from the board's far edge. */
    placeToken(token: Solid, lane: number, y: number) {
      const [x1, y1] = project(LANES[lane], y, 0);
      token.g.setAttribute('transform', `translate(${HL.r2(x1 - origin[0])} ${HL.r2(y1 - origin[1])})`);
    },
    turnFans(angle: number) {
      blades.forEach((path, fan) => path.setAttribute('d', range(0, BLADES, 1).map((i) => {
        const turned = blade(angle * (fan ? 0.82 : 1) + (i / BLADES) * Math.PI * 2);
        return HL.poly(turned.map(([x, y]) => project(FANS[fan][0] + x, FANS[fan][1] + y, TOP)));
      }).join('')));
    },
  };
}

/** One swept fan blade, turned by an angle: out along one edge, round the tip, and back along the other. */
function blade(angle: number): Point[] {
  const tip = FAN - 3, polar = (r: number, a: number): Point => [r * Math.cos(angle + a), r * Math.sin(angle + a)];
  const edge = (from: number, sweep: number) => range(0, 8, 1).map((i) => polar(HL.lerp(HUB, tip, i / 7), from + sweep * (i / 7) ** 2));
  return [...edge(0, 0.5), ...[1, 2, 3].map((i) => polar(tip, HL.lerp(0.5, 1.2, i / 4))), ...edge(0.34, 0.86).reverse()];
}
