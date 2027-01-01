/** The rules of the army: who works, who falls, who rises. No drawing here, so it can be tested alone. */
export const SQUADS = 3, PER_SQUAD = 4, STEPS = 4, TRIES = 3;
const STEP_TIME = 2.6;
/** Seconds each phase lasts. Phases that are not listed end only when something happens. */
const LASTS: Partial<Record<Phase, number>> = { falling: 0.55, called: 0.6, rising: 1.15, failing: 1, arriving: 0.9 };

export type Phase = 'work' | 'falling' | 'down' | 'called' | 'rising' | 'failing' | 'arriving';
export interface Worker {
  phase: Phase; t: number;
  /** Finished steps of the task in hand. A crash never removes them. */
  saved: number;
  /** How much of the current step is done, 0 to 1. A crash loses this part. */
  progress: number;
  pace: number;
  /** Brought back at least once. */
  shadow: boolean;
  tries: number;
  /** A restart cannot fix this one: it crashes again on every try. */
  broken: boolean;
}

const steps = (n: number) => (n === 1 ? '1 saved step' : `${n} saved steps`);

export class Army {
  workers: Worker[] = Array.from({ length: SQUADS * PER_SQUAD }, (_, i) => ({
    phase: 'work', t: 0, saved: (i * 5 + 2) % STEPS, progress: ((i * 7) % 10) / 10, pace: 0.8 + ((i * 3) % 5) / 10,
    shadow: false, tries: 0, broken: false,
  }));
  finished = 0;
  repeated = 0;
  message = '';
  private nextSquad = 1;

  onFinish: (worker: number) => void;
  constructor(onFinish: (worker: number) => void = () => {}) { this.onFinish = onFinish; }

  get fallen() { return this.workers.filter((w) => w.phase === 'down').length; }
  get busy() { return this.workers.some((w) => w.phase !== 'work' && w.phase !== 'down'); }

  strike(i: number, broken = false) {
    const w = this.workers[i];
    if (w.phase !== 'work') return false;
    Object.assign(w, { phase: 'falling', t: 0, progress: 0, tries: 0, broken });
    this.repeated++;
    this.message = `Worker ${i + 1} crashed. Its ${steps(w.saved)} ${w.saved === 1 ? 'is' : 'are'} safe. Only the step in progress is lost.`;
    return true;
  }

  /** Strikes the next squad that still has someone standing. One of a full squad will not survive a restart. */
  strikeSquad() {
    for (let n = 0; n < SQUADS; n++) {
      const squad = (this.nextSquad + n) % SQUADS;
      const hit = Array.from({ length: PER_SQUAD }, (_, k) => squad * PER_SQUAD + k).filter((i) => this.workers[i].phase === 'work');
      if (!hit.length) continue;
      hit.forEach((i, k) => this.strike(i, k === 1));
      this.nextSquad = (squad + 1) % SQUADS;
      this.message = `Squad ${squad + 1} is down. Every finished step is still saved.`;
      return hit;
    }
    return [];
  }

  /** Gives the order to one fallen worker, or to all of them. */
  arise(only?: number) {
    const called = this.workers.flatMap((w, i) => (w.phase === 'down' && (only === undefined || only === i) ? [i] : []));
    for (const i of called) Object.assign(this.workers[i], { phase: 'called', t: 0, tries: 1 });
    if (called.length) this.message = called.length === 1 ? `The order goes down to worker ${called[0] + 1}.` : `The order goes down to ${called.length} workers.`;
    return called;
  }

  step(dt: number, working = true) {
    this.workers.forEach((w, i) => {
      if (w.phase === 'work') { if (working) this.work(w, i, dt); return; }
      w.t += dt / (LASTS[w.phase] ?? Infinity);
      if (w.t >= 1) this.next(w, i);
    });
  }

  /** Plays every fall and rise to its end at once. For reduced motion and the drawing in the HTML. */
  settle() { while (this.busy) this.step(0.05, false); }

  private work(w: Worker, i: number, dt: number) {
    w.progress += (dt * w.pace) / STEP_TIME;
    if (w.progress < 1) return;
    w.progress = 0;
    if (++w.saved <= STEPS) return;
    w.saved = 0;
    this.finished++;
    this.onFinish(i);
  }

  private next(w: Worker, i: number) {
    w.t = 0;
    if (w.phase === 'falling') w.phase = 'down';
    else if (w.phase === 'called') w.phase = w.broken ? 'failing' : 'rising';
    else if (w.phase === 'rising') {
      w.phase = 'work'; w.shadow = true;
      this.message = w.saved ? `Worker ${i + 1} is back. It continues after its ${steps(w.saved)}.` : `Worker ${i + 1} is back. It had nothing saved yet, so it starts its task again.`;
    } else if (w.phase === 'arriving') { w.phase = 'work'; }
    else if (w.tries < TRIES) {
      w.tries++; w.t = 0;
      this.message = `Worker ${i + 1} crashed again. Try ${w.tries} of ${TRIES}.`;
    } else {
      Object.assign(w, { phase: 'arriving', shadow: false, broken: false });
      this.message = `Worker ${i + 1} failed ${TRIES} times. A new worker takes its place and its ${steps(w.saved)}.`;
    }
  }
}
