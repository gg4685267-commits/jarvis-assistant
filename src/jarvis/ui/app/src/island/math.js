/**
 * The island's arithmetic, kept pure so it can be tested without a browser
 * (`node --test src/island/math.test.mjs`).
 */

/**
 * Exponential smoothing that knows how much time passed.
 *
 * The textbook `prev + a * (x - prev)` with a fixed `a` silently assumes the
 * samples are evenly spaced. These are not: the socket's pushes jitter, a
 * reconnect leaves a gap of seconds, and a hidden page is throttled. Using
 * `a = 1 - e^(-dt/tau)` makes the result the same continuous low-pass filter
 * however the samples happen to arrive: one sample after a 10 s gap moves
 * the value almost all the way, ten samples 1 s apart move it the same.
 *
 * @param {number | null} prev  previous smoothed value, null for none yet
 * @param {number} x            new raw sample
 * @param {number} dtSeconds    time since the previous sample
 * @param {number} tauSeconds   time constant: ~63% of a step after tau
 */
export function smooth(prev, x, dtSeconds, tauSeconds) {
  if (prev === null || !Number.isFinite(prev)) return x;
  if (!(dtSeconds > 0) || !(tauSeconds > 0)) return prev;
  const alpha = 1 - Math.exp(-dtSeconds / tauSeconds);
  return prev + alpha * (x - prev);
}

/**
 * Milliseconds until the next whole second, plus a small guard.
 *
 * `setInterval(tick, 1000)` drifts: each callback runs a few ms late and the
 * lateness accumulates, so the seconds digit eventually flips visibly late.
 * Scheduling each tick for the next boundary measured from the wall clock
 * cannot accumulate error. The guard keeps a timer that fires a hair early
 * from reading the previous second.
 */
export function msToNextSecond(nowMs, guardMs = 4) {
  return 1000 - (nowMs % 1000) + guardMs;
}

/** Load bands for colour: calm, busy, saturated. */
export function loadTone(percent) {
  if (!Number.isFinite(percent)) return 'calm';
  if (percent >= 85) return 'hot';
  if (percent >= 60) return 'warm';
  return 'calm';
}

/** Append to a fixed-length history, dropping the oldest. Returns a new array. */
export function pushBounded(history, value, limit) {
  const next = history.length >= limit ? history.slice(history.length - limit + 1) : history.slice();
  next.push(value);
  return next;
}

/**
 * SVG polyline points for a sparkline of percentages (0-100), right-aligned
 * so the newest sample is always at the right edge.
 */
export function sparkPoints(values, width, height, capacity) {
  if (!values.length) return '';
  const step = capacity > 1 ? width / (capacity - 1) : width;
  const offset = (capacity - values.length) * step;
  return values
    .map((v, i) => {
      const clamped = Math.max(0, Math.min(100, Number.isFinite(v) ? v : 0));
      const x = offset + i * step;
      const y = height - (clamped / 100) * height;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

/** What the left wing says: playing media first, then the foreground app. */
export function leftWing(glance) {
  if (!glance) return { icon: '', text: '' };
  const media = glance.media;
  if (media && media.title) {
    const text = media.artist ? `${media.title} · ${media.artist}` : media.title;
    return { icon: media.playing ? '♪' : '❚❚', text };
  }
  return { icon: '', text: glance.app || '' };
}
