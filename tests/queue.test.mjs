import assert from 'node:assert/strict';
import test from 'node:test';
import { HIGH, LOW, Queue, SCENES, SLOTS } from '../src/figures/queue.ts';

const [normal, overload, failing, recovery] = SCENES;
/** Runs a scene and returns what `look` saw after each step. */
const run = (scene, seconds, look) => {
  const queue = new Queue(scene);
  return Array.from({ length: seconds * 50 }, () => { queue.step(0.02); return look(queue); });
};
const changes = (values) => values.filter((v, i) => v !== values[i - 1]);
const has = (state) => (q) => q.requests.some((r) => r.state === state);

test('a normal load is answered with no rejections', () => {
  assert.ok(run(normal, 30, has('answered')).includes(true));
  assert.ok(!run(normal, 30, has('rejected')).includes(true));
});

test('overload rejects requests between the high and low marks and never opens the breaker', () => {
  assert.ok(run(overload, 60, has('rejected')).includes(true));
  assert.deepEqual(changes(run(overload, 60, (q) => q.breaker)), ['closed']);
  const seen = run(overload, 60, (q) => ({ on: q.overloaded, length: q.queued.length }));
  assert.ok(Math.max(...seen.map((s) => s.length)) <= SLOTS);
  seen.forEach((now, i) => {
    const before = seen[i - 1];
    if (!before || before.on === now.on) return;
    if (now.on) assert.ok(before.length >= HIGH); else assert.ok(before.length <= LOW);
  });
});

test('the breaker opens on the third failed call in a row, and a failed trial opens it again', () => {
  const seen = run(failing, 30, (q) => `${q.failures} ${q.breaker}`);
  assert.deepEqual(changes(seen).slice(0, 6), ['0 closed', '1 closed', '2 closed', '3 open', '3 half-open', '3 open']);
});

test('an open breaker keeps requests from the model, and one good trial closes it', () => {
  const seen = run(recovery, 20, (q) => ({ breaker: q.breaker, calls: q.requests.filter((r) => r.state === 'calling').length }));
  assert.deepEqual(changes(seen.map((s) => s.breaker)), ['open', 'half-open', 'closed']);
  for (const s of seen) assert.ok(s.calls <= (s.breaker === 'open' ? 0 : 1));
});
