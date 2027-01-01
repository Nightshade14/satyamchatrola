import HL from '../lib/hairline.js';
import { pen, setClass, show, type Figure } from './figure';
import { CLIENTS_Y, FAILURES, MAIN_Y, PATHS, Queue, SCENES, SLOTS, type Point } from './queue';

const SLOW_DOWN: Point[] = [[112, 124], [112, 150], [24, 150], [24, 127]];
const HINGE = 232, CONTACT = 258, TICK = 0.02;
/** With reduced motion each step is a still, taken this many seconds in, when it shows what its text says. */
const STILL_AT = [3, 2.2, 7, 2.9];
const path = (points: Point[]) => `M${points.map((p) => p.join(' ')).join('L')}`;
const ARROW = 'm-4 -3.5l4.5 3.5l-4.5 3.5';

export const overload: Figure = {
  box: [0, -12, 320, 228],
  means: 'Requests wait in a bounded queue. Overload causes rejections and a slow-down signal. Failed model calls, not load, open the circuit breaker.',
  start: 1,
  steps: [
    { label: 'Normal', text: 'The worker keeps up. The queue stays short, the breaker is closed, and every request gets an answer.' },
    { label: 'Overload', text: 'The queue reaches its high mark. New requests get a 503 at once and clients are told to slow down, until it falls to the low mark.' },
    { label: 'Failing', text: 'Three model calls fail in a row, so the breaker opens. Later requests fail fast and do not reach the model.' },
    { label: 'Recovery', text: 'After a wait, the breaker is half-open and lets one trial request through. It succeeds, so the breaker closes.' },
  ],
  mount(stage, svg) {
    const { box, line, ring, text } = pen(svg);

    // The four ways back to the clients, each with an arrowhead and a label.
    const route = (points: Point[], words: string, x: number, y: number, dash = '') => {
      const [tipX, tipY] = points[3], back = points[2][1] > tipY ? 5 : -5;
      const lines = [line(path(points), ''), line(`M${tipX - 3.5} ${tipY + back}L${tipX} ${tipY}L${tipX + 3.5} ${tipY + back}`, '')];
      const label = text(words, x, y);
      const light = (on: boolean) => {
        lines.forEach((l, i) => setClass(l, `${on ? 'h' : 'l'} ${i ? '' : dash}`));
        setClass(label, on ? 'on' : 'dim');
      };
      light(false);
      return { light, line: lines[0], label };
    };
    setClass(route(PATHS.answer, 'answers', 133, 20).label, '');
    const reject = route(PATHS.reject, 'rejected: 503', 31, 44);
    const slow = route(SLOW_DOWN, 'backpressure: slow down', 31, 164, 'dash');
    const fail = route(PATHS.fail, 'fails fast: error or fallback', 31, 194);

    // Clients and queue.
    CLIENTS_Y.forEach((y, i) => { box(6, y - 6, 24, 12, 's'); line(path(PATHS.arrive[i].slice(0, 3)), 'l'); });
    text('clients', 31, 138);
    line(`M58 ${MAIN_Y}H80${ARROW}`, 'm');
    for (let i = 0; i < SLOTS; i++) box(84 + i * 14, 87, 14, 26, 'l');
    box(84, 87, SLOTS * 14, 26, 's');
    text('queue', 154, 126, 'middle');
    line('M112 82V124', 's dash');
    line('M140 82V113', 'm dash');
    const high = text('high', 112, 77, 'middle');
    text('low', 142, 77, 'middle');

    // Worker, breaker and model.
    line(`M168 ${MAIN_Y}H182${ARROW}M214 ${MAIN_Y}H${HINGE}M${CONTACT} ${MAIN_Y}H274${ARROW}`, 'm');
    box(186, 84, 28, 32, 's').style.fill = 'url(#cross)';
    box(191, 91, 18, 18, 'm paper');
    text('worker', 200, 77, 'middle');
    box(228, 93, 34, 14, 'm paper');
    text('breaker', 245, 77, 'middle');
    const blade = line('', 'b');
    for (const x of [HINGE, CONTACT]) ring(x, MAIN_Y, 2.4, 's paper');
    const failures = Array.from({ length: FAILURES }, (_, i) => ring(238 + i * 7, 114, 2, 'm'));
    const state = text('', 245, 130, 'middle');
    box(278, 82, 36, 36, 's');
    text('model', 296, 77, 'middle');
    const health = line('', 'h');
    const failing = text('failing', 296, 143, 'middle', 'on');
    const dots = Array.from({ length: 48 }, () => HL.mk('rect', { width: 6, height: 6, x: -3, y: -3, class: 'req' }, svg));

    let queue = new Queue(SCENES[overload.start]);
    let dashOffset = 0;
    const lever = HL.spring(0, { eps: 0.05 });
    const leverAngle = () => (queue.breaker === 'open' ? 42 : queue.breaker === 'half-open' && !queue.trial ? 20 : 0);

    function advance(seconds: number) {
      for (let left = seconds; left > 0; left -= TICK) {
        const dt = Math.min(left, TICK);
        queue.step(dt);
        lever.t = leverAngle();
        HL.stepS(lever, dt);
        if (queue.overloaded) dashOffset -= dt * 22;
      }
    }

    function paint() {
      const moving = (wanted: string) => queue.requests.some((r) => r.state === wanted);
      dots.forEach((dot, i) => {
        const r = queue.requests[i];
        dot.style.display = r ? '' : 'none';
        if (!r) return;
        dot.setAttribute('transform', `translate(${HL.r2(r.x)} ${HL.r2(r.y)})`);
        setClass(dot, ['rejected', 'returning', 'failed'].includes(r.state) ? 'req no' : 'req');
        dot.setAttribute('rx', r.state === 'answered' ? '3' : '0');
      });
      reject.light(queue.overloaded || moving('rejected'));
      slow.light(queue.overloaded);
      slow.line.style.strokeDashoffset = String(HL.r2(dashOffset));
      fail.light(queue.breaker === 'open' || moving('failed'));
      setClass(high, queue.overloaded ? 'on' : '');
      const angle = HL.rad(lever.x), length = CONTACT - HINGE;
      blade.setAttribute('d', `M${HINGE} ${MAIN_Y}L${HL.r2(HINGE + length * Math.cos(angle))} ${HL.r2(MAIN_Y - length * Math.sin(angle))}`);
      state.textContent = queue.breaker;
      state.setAttribute('x', queue.breaker === 'half-open' ? '254' : '245');
      setClass(state, queue.breaker === 'closed' ? '' : 'on');
      failures.forEach((dot, i) => setClass(dot, i < queue.failures ? 'm full' : 'm paper'));
      health.setAttribute('d', queue.scene.healthy ? 'M288 101l5 5l11 -12' : 'M289 93l14 14m0 -14l-14 14');
      show(failing, !queue.scene.healthy);
    }

    const loop = HL.register(stage, (dt) => {
      if (HL.reducedMotion()) return false;
      advance(dt);
      paint();
      return true;
    });
    return (step) => {
      queue = new Queue(SCENES[step]);
      lever.x = lever.t = leverAngle();
      advance(HL.reducedMotion() ? STILL_AT[step] : 0.6);
      paint();
      loop.wake();
    };
  },
};
