import HL, { type Point } from '../lib/hairline.js';
import { Batch, type Lane, type Mode } from './batch';
import { drawCard, LANES, SLOT_EDGE } from './card';
import { pen, setClass, type Figure } from './figure';

const MODES: Mode[] = ['prefill', 'decode', 'batching'];
const STILL_AT = [0.2, 0.3, 3.2]; // seconds into each step, for reduced motion
const GAP = 11, FIRST = SLOT_EDGE + 7, LAST = SLOT_EDGE + 62; // token spacing, and the lane's two ends

/** Where a request's tokens are on its lane, nearest the card first. Prompt tokens go in together. */
function places(lane: Lane): { y: number; newest: boolean }[] {
  if (lane.state === 'prompt') {
    const moved = HL.EASE_LIFT(lane.entered) * (lane.prompt * GAP + 8);
    return Array.from({ length: lane.prompt }, (_, i) => ({ y: FIRST + i * GAP - moved, newest: true }));
  }
  return lane.tokens.map((place, i) => ({ y: FIRST + place * GAP, newest: i === lane.tokens.length - 1 })).reverse();
}

export const serving: Figure = {
  box: [0, 0, 400, 352],
  means: 'A graphics card serving four requests at once. Prefill reads whole prompts in one pass; decode writes one token per request per pass.',
  start: 1,
  steps: [
    { label: 'Prefill', text: 'In one pass, the GPU chip reads all the prompt tokens of 4 requests. It saves their keys and values in memory and writes each first token.' },
    { label: 'Decode', text: 'Each pass writes one more token for every request. It reads the weights and the KV cache from memory every time, so memory speed sets the pace.' },
    { label: 'Batching', text: 'When a request finishes, its memory is freed and a waiting request takes its place in the batch. The other requests do not stop.' },
  ],
  mount(stage, svg) {
    const card = drawCard(svg);
    const { box, line, ring, text } = pen(svg);

    const pointTo = ([x, y]: Point, to: Point) => { ring(x, y, 2, 's paper'); line(`M${HL.r2(x)} ${HL.r2(y)}L${to.map(HL.r2).join(' ')}`, 'm'); };
    pointTo(card.at.slot, [87, 188]);
    text('PCIe link', 83, 186, 'end');
    text('to the server', 83, 199, 'end', 'dim');
    pointTo(card.at.chip, [322, 206]);
    const chipName = text('GPU chip', 326, 210);
    text('4 requests,', 4, 284);
    text('one batch', 4, 297);

    // What the memory holds: the weights, then each request's KV cache, then free space.
    const x = HL.r2(card.at.memory[0] - 6), y = 318, weights = 84, perToken = 1.35;
    pointTo(card.at.memory, [card.at.memory[0], y]);
    text('GPU memory', x + 12, y - 6);
    box(x, y, weights, 14, 'm').style.fill = 'url(#h45)';
    const caches = LANES.map(() => box(x, y, 0, 14, 'm'));
    caches.forEach((cache) => { cache.style.fill = 'url(#dots)'; });
    box(x, y, 170, 14, 's');
    text('weights', x, y + 27, 'start', 'dim');
    text('KV cache', x + weights, y + 27, 'start', 'on');

    let batch = new Batch(MODES[serving.start]);
    let angle = 0.2;
    function paint() {
      const { computing, usingMemory } = batch;
      batch.lanes.forEach((lane, i) => {
        const shown = places(lane).filter((p) => p.y > SLOT_EDGE - 12 && p.y < LAST);
        card.tokens[i].forEach((token, j) => {
          const place = shown[j];
          token.g.style.display = place ? '' : 'none';
          if (!place) return;
          card.placeToken(token, i, place.y);
          token.sil.classList.toggle('hi', place.newest && (lane.state === 'prompt' || !computing));
        });
      });
      const light = (el: Element, on: boolean) => el.classList.toggle('hi', on);
      card.chip.forEach((part) => light(part.sil, computing));
      card.cores.forEach((core) => setClass(core, computing ? 'nf hi' : 'nf lo'));
      card.memory.forEach((part) => light(part.sil, usingMemory));
      light(card.wires, usingMemory);
      light(card.bus, !computing);
      setClass(chipName, computing ? 'on' : '');
      let left = x + weights;
      batch.lanes.forEach(({ cached }, i) => {
        caches[i].setAttribute('x', String(HL.r2(left)));
        caches[i].setAttribute('width', String(HL.r2(cached * perToken)));
        left += cached * perToken;
      });
      card.turnFans(angle);
    }

    const loop = HL.register(stage, (dt) => {
      if (HL.reducedMotion()) return false;
      batch.step(dt);
      angle -= dt * 0.9;
      paint();
      return true;
    });
    return (step) => {
      batch = new Batch(MODES[step]);
      if (HL.reducedMotion()) for (let t = 0; t < STILL_AT[step]; t += 0.02) batch.step(0.02);
      paint();
      loop.wake();
    };
  },
};
