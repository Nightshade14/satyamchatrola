import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Army, STEPS } from '../src/figures/army.ts';

test('a crash keeps the saved steps and loses only the step in progress', () => {
  const army = new Army(); army.workers[0].saved = 3; army.workers[0].progress = 0.8;
  assert.equal(army.strike(0), true); army.settle();
  assert.deepEqual([army.workers[0].phase, army.workers[0].saved, army.workers[0].progress], ['down', 3, 0]);
});
test('the order raises the worker, and it continues from its saved steps', () => {
  const army = new Army(); army.workers[0].saved = 3; army.strike(0); army.settle(); army.arise(); army.settle();
  assert.deepEqual([army.workers[0].phase, army.workers[0].saved, army.workers[0].shadow], ['work', 3, true]);
});
test('after three failed tries a new worker takes the saved steps', () => {
  const army = new Army(); army.workers[0].saved = 2; army.strike(0, true); army.settle(); army.arise();
  let most = 0; while (army.busy) { army.step(0.05); most = Math.max(most, army.workers[0].tries); }
  assert.equal(most, 3); assert.equal(army.workers[0].shadow, false); assert.ok(army.workers[0].saved >= 2);
  assert.match(army.message, /failed 3 times/);
});
test('nothing happens without a fallen worker, and a fallen one cannot fall twice', () => {
  const army = new Army(); assert.deepEqual(army.arise(), []); army.strike(0); assert.equal(army.strike(0), false); assert.equal(army.repeated, 1);
});
test('striking squads reaches everyone, then stops', () => {
  const army = new Army(); assert.equal([1, 2, 3].flatMap(() => army.strikeSquad()).length, 12); assert.deepEqual(army.strikeSquad(), []);
});
test('a worker finishes its task and starts the next one', () => {
  let done = 0; const army = new Army(() => done++); for (let i = 0; i < 600; i++) army.step(0.05);
  assert.equal(done, army.finished); assert.ok(done > 12); assert.ok(army.workers.every((w) => w.saved <= STEPS));
});
