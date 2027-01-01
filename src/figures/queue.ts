// The simulation behind the reliability drawing: clients, a bounded queue with high and low marks, one worker,
// and a circuit breaker in front of the model. It has no DOM, so tests/queue.test.mjs runs it directly.

export type Point = [number, number];
type Breaker = 'closed' | 'open' | 'half-open';
export interface Scene {
  /** Seconds between requests, and while clients are told to slow down. */
  every: number;
  slowed: number;
  healthy: boolean;
  /** Requests already waiting at the start. */
  waiting: number;
  /** Set when the scene starts with the breaker open: seconds until it lets a trial through. */
  openFor?: number;
}
export interface Request {
  x: number;
  y: number;
  state: 'arriving' | 'rejected' | 'queued' | 'working' | 'calling' | 'returning' | 'failed' | 'answered';
  path?: Point[];
  travelled: number;
  timer: number;
}

export const SLOTS = 6, HIGH = 4, LOW = 2, FAILURES = 3;
export const CLIENTS_Y = [83, 100, 117], MAIN_Y = 100;
const SPEED = 150, REOPEN = 7, WORK = 0.2, CALL = 0.35;
const WORKER_X = 200, TURN_X = 222, MODEL_X = 296, ENTRY_X = 66;
export const slotX = (i: number) => 161 - i * 14;

/** Where requests travel: in from each client, and the ways back to the clients. */
export const PATHS = {
  arrive: CLIENTS_Y.map((y): Point[] => [[30, y], [46, y], [58, MAIN_Y], [84, MAIN_Y]]),
  reject: [[ENTRY_X, MAIN_Y], [ENTRY_X, 50], [24, 50], [24, 73]] as Point[],
  answer: [[MODEL_X, 80], [MODEL_X, 26], [12, 26], [12, 73]] as Point[],
  fail: [[TURN_X, MAIN_Y], [TURN_X, 180], [12, 180], [12, 127]] as Point[],
};

export const SCENES: Scene[] = [
  { every: 1.5, slowed: 1.5, healthy: true, waiting: 1 }, // normal
  { every: 0.32, slowed: 0.62, healthy: true, waiting: 3 }, // overload
  { every: 1.25, slowed: 1.25, healthy: false, waiting: 1 }, // failing
  { every: 1.5, slowed: 1.5, healthy: true, waiting: 0, openFor: 2.4 }, // recovery
];

/** The point this far along a path, or null past its end. */
function along(path: Point[], distance: number): Point | null {
  for (let i = 1; i < path.length; i++) {
    const [ax, ay] = path[i - 1], [bx, by] = path[i];
    const length = Math.hypot(bx - ax, by - ay);
    if (distance <= length) return [ax + ((bx - ax) * distance) / length, ay + ((by - ay) * distance) / length];
    distance -= length;
  }
  return null;
}

export class Queue {
  requests: Request[] = [];
  queued: Request[] = [];
  /** True from the high mark until the queue falls to the low mark: reject new requests and slow the clients. */
  overloaded = false;
  breaker: Breaker;
  failures = 0;
  /** True while the half-open breaker has its one trial request out. */
  trial = false;
  readonly scene: Scene;
  private worker: Request | null = null;
  private arrivals = 0;
  private nextArrival = 0.1;
  private reopenIn: number;

  constructor(scene: Scene) {
    this.scene = scene;
    this.breaker = scene.openFor ? 'open' : 'closed';
    this.reopenIn = scene.openFor ?? 0;
    for (let i = 0; i < scene.waiting; i++) this.enqueue(this.add(slotX(i), MAIN_Y));
  }

  step(dt: number) {
    if (this.queued.length >= HIGH) this.overloaded = true;
    if (this.queued.length <= LOW) this.overloaded = false;
    this.nextArrival -= dt;
    if (this.nextArrival <= 0) {
      const client = this.arrivals++ % CLIENTS_Y.length;
      this.send(this.add(30, CLIENTS_Y[client]), 'arriving', PATHS.arrive[client]);
      this.nextArrival = this.overloaded ? this.scene.slowed : this.scene.every;
    }
    if (this.breaker === 'open' && (this.reopenIn -= dt) <= 0) {
      this.breaker = 'half-open';
      this.trial = false;
    }
    for (const r of [...this.requests]) this.advance(r, dt);
  }

  private add(x: number, y: number): Request {
    const r: Request = { x, y, state: 'queued', travelled: 0, timer: 0 };
    this.requests.push(r);
    return r;
  }
  private send(r: Request, state: Request['state'], path: Point[]) { Object.assign(r, { state, path, travelled: 0 }); }
  private enqueue(r: Request) { r.state = 'queued'; r.path = undefined; this.queued.push(r); }

  /** Moves a request along the main line; true once it is at x. */
  private moveTo(r: Request, x: number, dt: number) {
    const gap = x - r.x;
    r.x += Math.sign(gap) * Math.min(Math.abs(gap), SPEED * dt);
    r.y = MAIN_Y;
    return Math.abs(x - r.x) < 0.001;
  }

  private advance(r: Request, dt: number) {
    if (r.path) {
      r.travelled += dt * SPEED * (r.state === 'arriving' ? 0.6 : 1.3);
      const at = along(r.path, r.travelled);
      if (!at) { this.requests.splice(this.requests.indexOf(r), 1); return; }
      [r.x, r.y] = at;
      if (r.state === 'arriving' && r.x >= ENTRY_X) {
        if (this.overloaded || this.queued.length >= SLOTS) this.send(r, 'rejected', PATHS.reject);
        else this.enqueue(r);
      }
    } else if (r.state === 'queued') {
      const place = this.queued.indexOf(r);
      if (this.moveTo(r, slotX(place), dt) && place === 0 && !this.worker) {
        this.worker = this.queued.shift()!;
        Object.assign(r, { state: 'working', timer: WORK });
      }
    } else if (r.state === 'working') {
      if (this.moveTo(r, WORKER_X, dt) && (r.timer -= dt) <= 0) this.call(r);
    } else if (r.state === 'calling') {
      if (this.moveTo(r, MODEL_X, dt) && (r.timer -= dt) <= 0) this.finish(r);
    } else if (r.state === 'returning' && this.moveTo(r, TURN_X, dt)) {
      this.worker = null;
      this.send(r, 'failed', PATHS.fail);
    }
  }

  /** The breaker decides: closed lets every call through, half-open lets one, open lets none. */
  private call(r: Request) {
    if (this.breaker === 'open' || this.trial) { r.state = 'returning'; return; }
    this.trial = this.breaker === 'half-open';
    Object.assign(r, { state: 'calling', timer: CALL });
  }

  private finish(r: Request) {
    if (this.scene.healthy) {
      Object.assign(this, { failures: 0, breaker: 'closed', trial: false, worker: null });
      this.send(r, 'answered', PATHS.answer);
      return;
    }
    r.state = 'returning';
    this.failures = Math.min(FAILURES, this.failures + 1);
    if (this.failures === FAILURES) Object.assign(this, { breaker: 'open', trial: false, reopenIn: REOPEN });
  }
}
