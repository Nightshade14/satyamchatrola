import assert from 'node:assert/strict';
import { test } from 'node:test';
import { wheelDevice } from '../src/lib/smooth-scroll.ts';

test('wheel notches count as a mouse, and small whole steps as a touchpad', () => {
  assert.equal(wheelDevice(100, -120), 'mouse'); // Windows, one notch
  assert.equal(wheelDevice(-240, 240), 'mouse'); // two notches up
  assert.equal(wheelDevice(4.000244140625, -12), 'mouse'); // macOS, slow notch
  assert.equal(wheelDevice(3, -9), 'touchpad');
  assert.equal(wheelDevice(-14, 42), 'touchpad');
  assert.equal(wheelDevice(0, 0), 'touchpad'); // sideways only
});
