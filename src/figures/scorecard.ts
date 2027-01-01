import HL from '../lib/hairline.js';
import { onMouse, pen, setClass, show, type Figure } from './figure';

// Three candidates, one test set, three limits. The numbers are examples, and the drawing says so.
const MODELS = [
  { name: 'model a', results: [78, 420, 0.6] },
  { name: 'model b', results: [88, 640, 1.4] },
  { name: 'model c', results: [93, 1150, 3.1] },
];
const LIMITS = [
  { name: 'accuracy', rule: 'at least 85%', limit: 85, max: 100, passes: (v: number) => v >= 85, format: (v: number) => `${v}%` },
  { name: 'p95 latency', rule: 'under 800 ms', limit: 800, max: 1300, passes: (v: number) => v < 800, format: (v: number) => `${v} ms` },
  { name: 'cost per 1k', rule: 'under $2.00', limit: 2, max: 3.5, passes: (v: number) => v < 2, format: (v: number) => `$${v.toFixed(2)}` },
];
const X = 96, Y = 62, W = 74, H = 38, BAR = 58; // the table's corner, its cell size, and a full bar's width
const middle = (model: number) => X + (model + 0.5) * W - 4;

export const scorecard: Figure = {
  box: [0, 0, 320, 228],
  means: 'Three models take the same test set and are checked against limits for accuracy, latency and cost. Only the model that passes all three ships.',
  start: 1,
  steps: [
    { label: 'Model a', text: 'Model a is fast and cheap, but its accuracy is below the limit. It does not ship.' },
    { label: 'Model b', text: 'Model b passes all three limits, so it ships, even though model c is more accurate.' },
    { label: 'Model c', text: 'Model c is the most accurate, but it is too slow and it costs too much. It does not ship.' },
  ],
  mount(stage, svg, pick) {
    const { box, line, text } = pen(svg);

    // The test set, and the line that gives it to every model.
    for (const offset of [8, 4, 0]) box(8 + offset, 4 + offset, 22, 24, 'm paper');
    line('M12 11h13M12 16h13M12 21h9', 'l');
    text('same test set', 44, 13);
    line(`M36 22H${middle(2)}${MODELS.map((_, m) => `M${middle(m)} 22v11m-3.5 -4.5l3.5 5l3.5 -5`).join('')}`, 'm');
    line('M4 55H316', 's');
    LIMITS.forEach(({ name, rule }, i) => {
      text(name, 4, Y + i * H + 12);
      text(rule, 4, Y + i * H + 25, 'start', 'dim');
      line(`M4 ${Y + (i + 1) * H - 4}H316`, 'l');
    });
    line('M12 180v11', 's');
    text('limit', 20, 189, 'start', 'dim');
    text('example numbers', 4, 216, 'start', 'dim');

    const columns = MODELS.map((model, m) => {
      const cells = LIMITS.map(({ limit, max, passes, format }, i) => {
        const value = model.results[i], passed = passes(value);
        const x = X + m * W + 4, y = Y + i * H;
        const number = text(format(value), x, y + 11);
        const bar = box(x, y + 16, 0, 9, 'm');
        bar.style.fill = passed ? 'url(#h45)' : '';
        line(`M${HL.r2(x + (limit / max) * BAR)} ${y + 13}v15`, 's');
        const mark = line(passed ? `M${x + 47} ${y + 7}l3 3.5l6 -7.5` : `M${x + 48} ${y + 3}l7 7m0 -7l-7 7`, 'h');
        return { number, bar, mark, passed, width: (value / max) * BAR, grown: HL.tween(1) };
      });
      const score = `${cells.filter((c) => c.passed).length} of ${LIMITS.length}`;
      return { cells, labels: [text(model.name, middle(m), 48, 'middle'), text(score, middle(m), 189, 'middle')] };
    });

    const frame = box(0, 36, W - 4, 160, 'b');
    frame.setAttribute('rx', '4');
    const slide = HL.spring(scorecard.start);
    const winner = middle(columns.findIndex(({ cells }) => cells.every((c) => c.passed)));
    line(`M${winner} 196v7`, 'm');
    box(winner - 27, 203, 54, 19, 'h').style.fill = 'url(#h45d)';
    box(winner - 20, 206, 40, 13, 'l paper');
    text('ships', winner, 216, 'middle', 'on');

    const loop = HL.register(stage, (dt, now) => {
      let moving = HL.stepS(slide, dt);
      frame.setAttribute('x', String(HL.r2(X + slide.x * W - 4)));
      for (const { bar, mark, width, grown } of columns.flatMap((c) => c.cells)) {
        const part = HL.tval(grown, now);
        bar.setAttribute('width', String(HL.r2(width * part)));
        show(mark, part > 0.97); // the verdict comes after the measurement
        moving ||= !HL.tdone(grown, now);
      }
      return moving;
    });
    onMouse(stage, scorecard.box, (x) => { if (x > X) pick(Math.min(2, Math.floor((x - X + 4) / W))); });

    let first = true;
    return (step) => {
      slide.t = step;
      columns.forEach(({ cells, labels }, m) => {
        labels.forEach((label) => setClass(label, m === step ? 'on' : ''));
        cells.forEach((cell, i) => {
          setClass(cell.number, m === step ? 'on' : '');
          setClass(cell.bar, m === step ? 'h' : 'm');
          if (m !== step || first) return;
          cell.grown = HL.tween(0);
          HL.tset(cell.grown, 1, performance.now(), i * 160);
        });
      });
      first = false;
      loop.wake();
    };
  },
};
