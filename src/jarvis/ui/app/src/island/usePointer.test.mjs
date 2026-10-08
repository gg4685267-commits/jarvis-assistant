import assert from 'node:assert/strict';
import { test } from 'node:test';
import { tiltFor } from './usePointer.js';

test('tilts toward the direction of travel', () => {
  const t = tiltFor(5, 0);
  assert.ok(t.y > 0 && t.x === -0);
});

test('tilt is capped so a flick cannot flip the pill', () => {
  const t = tiltFor(500, -500);
  assert.equal(t.y, 18);
  assert.equal(t.x, 18);
});
