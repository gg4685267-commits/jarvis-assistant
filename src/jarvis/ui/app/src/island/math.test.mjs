// Run: node --test src/jarvis/ui/app/src/island/math.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { leftWing, loadTone, msToNextSecond, pushBounded, smooth, sparkPoints } from './math.js';

const close = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('smooth: first sample passes through', () => {
  assert.equal(smooth(null, 42, 1, 2), 42);
});

test('smooth: one step of tau covers 1 - 1/e of the gap', () => {
  close(smooth(0, 100, 2, 2), 100 * (1 - Math.exp(-1)));
});

test('smooth: independent of how the interval is split', () => {
  // Ten 1 s samples at a constant target equal one 10 s sample.
  let split = 0;
  for (let i = 0; i < 10; i += 1) split = smooth(split, 100, 1, 2);
  close(split, smooth(0, 100, 10, 2), 1e-9);
});

test('smooth: a long gap nearly converges, a tiny one barely moves', () => {
  assert.ok(smooth(0, 100, 30, 2) > 99.9);
  assert.ok(smooth(0, 100, 0.01, 2) < 1);
});

test('smooth: non-positive dt or tau keeps the previous value', () => {
  assert.equal(smooth(10, 100, 0, 2), 10);
  assert.equal(smooth(10, 100, -1, 2), 10);
  assert.equal(smooth(10, 100, 1, 0), 10);
});

test('msToNextSecond lands on the boundary', () => {
  assert.equal(msToNextSecond(10_000, 0), 1000);
  assert.equal(msToNextSecond(10_999, 0), 1);
  assert.equal(msToNextSecond(10_250, 4), 754);
});

test('loadTone bands', () => {
  assert.equal(loadTone(10), 'calm');
  assert.equal(loadTone(60), 'warm');
  assert.equal(loadTone(84.9), 'warm');
  assert.equal(loadTone(85), 'hot');
  assert.equal(loadTone(NaN), 'calm');
});

test('pushBounded keeps the newest and never grows past the limit', () => {
  let h = [];
  for (let i = 0; i < 5; i += 1) h = pushBounded(h, i, 3);
  assert.deepEqual(h, [2, 3, 4]);
});

test('pushBounded does not mutate its input', () => {
  const h = [1, 2];
  pushBounded(h, 3, 3);
  assert.deepEqual(h, [1, 2]);
});

test('sparkPoints right-aligns and maps 0..100 to bottom..top', () => {
  assert.equal(sparkPoints([0, 100], 10, 20, 2), '0.0,20.0 10.0,0.0');
  // One sample in a capacity of 3 sits at the right edge.
  assert.equal(sparkPoints([50], 10, 20, 3), '10.0,10.0');
  assert.equal(sparkPoints([], 10, 20, 3), '');
  // Out-of-range values are clamped, not drawn off the chart.
  assert.equal(sparkPoints([150, -5], 10, 20, 2), '0.0,0.0 10.0,20.0');
});

test('leftWing prefers media, then the app', () => {
  assert.deepEqual(leftWing(null), { icon: '', text: '' });
  assert.deepEqual(leftWing({ app: 'Chrome', media: null }), { icon: '', text: 'Chrome' });
  assert.deepEqual(
    leftWing({ app: 'Chrome', media: { title: 'Tum Hi Ho', artist: 'Arijit Singh', playing: true } }),
    { icon: '♪', text: 'Tum Hi Ho · Arijit Singh' },
  );
  assert.deepEqual(
    leftWing({ app: 'Chrome', media: { title: 'Lecture', artist: '', playing: false } }),
    { icon: '❚❚', text: 'Lecture' },
  );
});
