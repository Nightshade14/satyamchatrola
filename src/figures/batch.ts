import HL from '../lib/hairline.js';

// The timing behind the hero drawing: four requests share each pass of the GPU chip. The first half of a pass is
// work; then every request in the batch gets one token, and its KV cache grows by one.

export type Mode = 'prefill' | 'decode' | 'batching';
export interface Lane {
  state: 'prompt' | 'writing' | 'finished';
  prompt: number;
  /** How far the prompt has moved into the card, 0 to 1. */
  entered: number;
  /** Tokens this request holds in the KV cache. */
  cached: number;
  /** Places of the written tokens, oldest first: 0 is beside the card, and each new token pushes the rest out by 1. */
  tokens: number[];
  /** How far the newest token has come out, 0 to 1. */
  emerged: number;
  /** The request finishes after this many tokens. */
  length: number;
}

const PASS = 1.15; // seconds
const PROMPTS = [5, 3, 4, 2], WAITING = [4, 3, 5, 3]; // prompt lengths: the first batch, then the requests that wait
const WRITTEN = { decode: [2, 2, 2, 2], batching: [3, 1, 4, 2] }, LENGTHS = [6, 5, 8, 7];
const RESTART = { prefill: 3, decode: 9, batching: Infinity }; // passes before the step plays again

export class Batch {
  lanes: Lane[] = [];
  private time = 0;
  private passes = 0;
  private admitted = 0;

  constructor(readonly mode: Mode) { this.restart(); }

  /** True while the chip computes; otherwise the pass hands out its tokens. */
  get computing() { return this.time / PASS < 0.55 && !(this.mode === 'prefill' && this.passes > 0); }
  /** True while the chip uses memory: all through a decode pass, and at the end of prefill, when it saves. */
  get usingMemory() { return this.computing && (this.mode !== 'prefill' || this.time / PASS > 0.35); }

  step(dt: number) {
    const before = this.time;
    this.time += dt;
    for (const lane of this.lanes) if (lane.state === 'prompt') lane.entered = Math.min(1, lane.entered + dt / (PASS * 0.45));
    if (before < PASS / 2 && this.time >= PASS / 2) this.lanes.forEach((lane) => this.write(lane));
    for (const lane of this.lanes) {
      const to = Math.min(1, lane.emerged + dt / (PASS * 0.4));
      const push = HL.EASE_LIFT(to) - HL.EASE_LIFT(lane.emerged);
      lane.tokens = lane.tokens.map((place) => place + push);
      lane.emerged = to;
    }
    if (this.time < PASS) return;
    this.time -= PASS;
    this.passes++;
    if (this.passes >= RESTART[this.mode]) this.restart();
    else if (this.mode === 'batching') this.lanes = this.lanes.map((lane, i) => this.turnOver(lane, i));
  }

  private restart() {
    this.time = this.passes = 0;
    this.lanes = PROMPTS.map((prompt, i) => {
      const lane = this.request(prompt, this.mode === 'batching' ? LENGTHS[i] : Infinity);
      if (this.mode === 'prefill') return lane;
      const written = WRITTEN[this.mode][i];
      return { ...lane, state: 'writing', cached: prompt + written, tokens: Array.from({ length: written }, (_, j) => written - 1 - j) };
    });
  }

  private request(prompt: number, length: number): Lane {
    return { state: 'prompt', prompt, entered: 0, cached: 0, tokens: [], emerged: 1, length };
  }

  /** One pass for one request: its first saves the whole prompt, each later one saves one token. */
  private write(lane: Lane) {
    if (lane.state === 'finished') return;
    lane.cached += lane.state === 'prompt' ? lane.prompt : 1;
    lane.state = 'writing';
    lane.tokens.push(-1);
    lane.emerged = 0;
  }

  /** Between passes: a finished request frees its memory, and one pass later a waiting request has its place. */
  private turnOver(lane: Lane, i: number): Lane {
    if (lane.state === 'finished') {
      const next = this.admitted++;
      return this.request(WAITING[next % WAITING.length], 5 + ((next * 2 + i) % 4));
    }
    return lane.tokens.length >= lane.length ? { ...lane, state: 'finished', cached: 0, tokens: [] } : lane;
  }
}
