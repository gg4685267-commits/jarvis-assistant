/**
 * The concentric ring assembly around the core.
 *
 * Every ring is driven by something real: the outer arc is CPU load, the
 * next is memory, the tick ring counts routed intents, and the inner arc is
 * the slowest measured span against its budget. A ring that moved for
 * decoration would make the ones that mean something unreadable.
 *
 * Rotation is CSS on the SVG groups, not per-frame React or JS maths, so it
 * is composited on the GPU and costs the render loop nothing.
 */

const SIZE = 520;
const MID = SIZE / 2;

function polar(cx, cy, r, degrees) {
  const rad = ((degrees - 90) * Math.PI) / 180;
  return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
}

/** An SVG arc path from `start` to `end` degrees at radius `r`. */
function arc(r, start, end) {
  const [x1, y1] = polar(MID, MID, r, start);
  const [x2, y2] = polar(MID, MID, r, end);
  const large = end - start > 180 ? 1 : 0;
  return `M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2}`;
}

/** Evenly spaced tick marks around a ring. */
function Ticks({ radius, count, length, className, lit = -1 }) {
  const marks = [];
  for (let i = 0; i < count; i += 1) {
    const angle = (360 / count) * i;
    const [x1, y1] = polar(MID, MID, radius, angle);
    const [x2, y2] = polar(MID, MID, radius + length, angle);
    marks.push(
      <line
        key={i}
        x1={x1}
        y1={y1}
        x2={x2}
        y2={y2}
        className={`${className} ${i < lit ? 'lit' : ''}`}
      />,
    );
  }
  return <g>{marks}</g>;
}

export function Rings({ cpu = 0, memory = 0, routed = 0, stress = 0, phase = 'IDLE' }) {
  const active = phase === 'REASON' || phase === 'MUTATE';
  const litTicks = Math.min(60, Math.round((routed % 60) || 0));

  return (
    <svg className="rings" viewBox={`0 0 ${SIZE} ${SIZE}`} aria-hidden="true">
      <defs>
        <linearGradient id="cyan" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#00f3ff" stopOpacity="0.95" />
          <stop offset="100%" stopColor="#0077aa" stopOpacity="0.35" />
        </linearGradient>
        <linearGradient id="hot" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#ff3366" stopOpacity="0.95" />
          <stop offset="100%" stopColor="#ff9955" stopOpacity="0.35" />
        </linearGradient>
      </defs>

      {/* Outer dashed ring, slow counter-rotation */}
      <g className="spin-slow">
        <circle className="ring-dashed" cx={MID} cy={MID} r={246} />
      </g>

      {/* CPU arc: 0-100% mapped onto 270 degrees */}
      <path className="ring-track" d={arc(228, 0, 270)} />
      <path
        className="ring-value"
        d={arc(228, 0, Math.max(2, (cpu / 100) * 270))}
        stroke={active ? 'url(#hot)' : 'url(#cyan)'}
      />

      {/* Memory arc on the opposite sweep */}
      <path className="ring-track" d={arc(212, 300, 355)} />
      <path className="ring-value thin" d={arc(212, 300, 300 + (memory / 100) * 55)} />

      {/* Tick ring: one lit mark per routed intent, wrapping at 60 */}
      <Ticks radius={186} count={60} length={10} className="tick" lit={litTicks} />

      {/* Middle ring, fast rotation while routing */}
      <g className={active ? 'spin-fast' : 'spin-med'}>
        <circle className="ring-thin" cx={MID} cy={MID} r={168} />
        <path className="ring-segment" d={arc(168, 20, 70)} />
        <path className="ring-segment" d={arc(168, 140, 175)} />
        <path className="ring-segment" d={arc(168, 250, 305)} />
      </g>

      {/* Inner stress arc: slowest span against a 50 ms budget */}
      <path className="ring-track" d={arc(148, 45, 315)} />
      <path
        className="ring-value"
        d={arc(148, 45, 45 + Math.max(1, stress) * 270)}
        stroke={stress > 0.5 ? 'url(#hot)' : 'url(#cyan)'}
      />

      <g className="spin-rev">
        <Ticks radius={128} count={24} length={6} className="tick dim" />
      </g>

      <circle className="ring-core" cx={MID} cy={MID} r={112} />
    </svg>
  );
}
