import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Core } from './Core';
import { Rings } from './Rings';
import {
  ActivityPanel,
  AttentionPanel,
  Panel,
  Spectrum,
  SpansPanel,
  StackPanel,
  VitalsPanel,
} from './Panels';
import { useTelemetry } from './useTelemetry';
import { useFps, usePolled } from './usePolled';

/**
 * Device pixel ratio for the canvas, overridable as `?dpr=N`.
 *
 * Measured on this machine (Intel UHD, 1280x800, 5 s samples), because the
 * obvious guess was wrong - resolution is NOT the dominant cost here:
 *
 *   dpr 1,   5000 pts -> 41.3 fps
 *   dpr 1.5, 5000 pts -> 39.6 fps
 *   dpr 2,   5000 pts -> 32.8 fps
 *   dpr 1,   2000 pts -> 66.3 fps
 *
 * Halving resolution buys ~8 fps; cutting the point count buys ~25. The
 * field is fill-rate bound on overlapping additive sprites, so the count of
 * sprites matters far more than the pixels they are rasterised into.
 */
const DPR = (() => {
  const requested = Number(new URLSearchParams(window.location.search).get('dpr'));
  return Number.isFinite(requested) && requested > 0 ? requested : 1;
})();

const PHASE_LABEL = {
  IDLE: 'OBSERVING',
  PERCEIVE: 'LISTENING',
  REASON: 'ROUTING',
  MUTATE: 'ACTING',
};

const TABS = ['OVERVIEW', 'ACTIVITY', 'SYSTEM', 'LATENCY'];

function useClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);
  return now;
}

/** The left rail: the few values worth reading without moving your eyes. */
function Rail({ status, phase, fps, dropped, routed, frame }) {
  return (
    <aside className="rail">
      <div className="rail-badge">
        <span className="rail-mark">J</span>
        <span className="rail-sub">MK VII</span>
      </div>
      <RailStat label="LINK" value={status.toUpperCase()} tone={status} />
      <RailStat label="STATE" value={PHASE_LABEL[phase] || phase} />
      <RailStat label="FRAME" value={frame} />
      <RailStat label="ROUTED" value={routed} />
      <RailStat label="FPS" value={fps} tone={fps >= 55 ? 'live' : 'warn'} />
      <RailStat label="DROP" value={dropped} tone={dropped > 0 ? 'warn' : ''} />
      <div className="rail-spine" />
    </aside>
  );
}

function RailStat({ label, value, tone = '' }) {
  return (
    <div className={`rail-stat ${tone}`}>
      <span className="rail-label">{label}</span>
      <span className="rail-value">{value}</span>
    </div>
  );
}

export default function App() {
  const { live, status, phase, readout } = useTelemetry();
  const vitals = usePolled('/api/vitals', 2000);
  const windows = usePolled('/api/windows', 5000);
  const latency = usePolled('/api/latency', 2000);
  const stackStatus = usePolled('/api/stack', 5000);
  const fps = useFps();
  const now = useClock();

  const [tab, setTab] = useState('OVERVIEW');
  const [interactive, setInteractive] = useState(false);
  const [history, setHistory] = useState([]);
  const lastSeq = useRef(0);

  useEffect(() => {
    if (!window.jarvisHud?.onInteractive) return undefined;
    return window.jarvisHud.onInteractive(setInteractive);
  }, []);

  // The activity log is appended from the same frames the core renders, but
  // only when the sequence actually advances - otherwise a re-render for any
  // other reason would duplicate the last row.
  useEffect(() => {
    const timer = setInterval(() => {
      const frame = live.current;
      if (!frame || !frame.seq || frame.seq === lastSeq.current) return;
      lastSeq.current = frame.seq;
      if (!frame.intent) return;
      const spans = frame.spans || {};
      const ms = Math.max(0, ...Object.values(spans));
      setHistory((rows) => [
        { seq: frame.seq, phase: frame.phase, intent: frame.intent, tier: frame.tier, ms },
        ...rows,
      ].slice(0, 12));
    }, 250);
    return () => clearInterval(timer);
  }, [live]);

  const v = vitals.data;
  const stress = useMemo(() => {
    const spans = latency.data?.spans || {};
    const worst = Math.max(0, ...Object.values(spans).map((s) => s.p95 || 0));
    return Math.min(worst / 50, 1);
  }, [latency.data]);

  const date = now.getDate().toString().padStart(2, '0');
  const month = now.toLocaleString(undefined, { month: 'short' }).toUpperCase();
  const clock = now.toLocaleTimeString(undefined, { hour12: false });

  return (
    <div className={`hud ${interactive ? 'interactive' : ''}`}>
      <div className="scanlines" />

      <header className="topbar">
        <nav className="tabs">
          {TABS.map((name) => (
            <button
              key={name}
              className={`tab ${tab === name ? 'on' : ''}`}
              onClick={() => setInteractive && setTab(name)}
            >
              {name}
            </button>
          ))}
        </nav>
        <div className="topbar-right">
          <span className="clock">{clock}</span>
          <span className="datebox">
            <em>{date}</em>
            <span>{month}</span>
          </span>
        </div>
      </header>

      <Rail
        status={status}
        phase={phase}
        fps={fps}
        dropped={readout.dropped}
        routed={history.length}
        frame={history.length ? history[0].seq : 0}
      />

      <main className={`grid tab-${tab.toLowerCase()}`}>
        <div className="col col-left">
          <SpansPanel spans={latency.data?.spans} />
          <ActivityPanel history={history} />
        </div>

        <div className="col col-centre">
          <div className="core-stage">
            <Canvas
              // alpha keeps the page transparent so the desktop shows
              // through; antialias off because additive points gain nothing
              // from MSAA and it costs real frame time on an integrated GPU.
              gl={{ alpha: true, antialias: false, powerPreference: 'high-performance' }}
              camera={{ position: [0, 0, 6], fov: 55 }}
              dpr={DPR}
            >
              <Core live={live} />
            </Canvas>

            <Rings
              cpu={v?.cpu_percent || 0}
              memory={v?.memory?.percent || 0}
              routed={history.length ? history[0].seq : 0}
              stress={stress}
              phase={phase}
            />

            <div className="core-readout">
              <span className="core-phase">{PHASE_LABEL[phase] || phase}</span>
              <span className="core-intent">{readout.intent || 'standing by'}</span>
              <span className="core-ms">
                {readout.lastMs < 1
                  ? `${(readout.lastMs * 1000).toFixed(0)} µs`
                  : `${readout.lastMs.toFixed(2)} ms`}
              </span>
              <span className="core-tier">{readout.tier}</span>
            </div>
          </div>
        </div>

        <div className="col col-right">
          <VitalsPanel vitals={v} />
          <StackPanel stack={stackStatus.data} />
          <AttentionPanel windows={windows.data} />
        </div>
      </main>

      <footer className="bottombar">
        <Spectrum cores={v?.cpu_per_core || []} />
        <div className="bottom-status">
          <span className={`dot ${status}`} />
          <span>{status === 'live' ? 'TELEMETRY LINK' : 'BACKEND OFFLINE'}</span>
          <span className="sep">/</span>
          <span>{interactive ? 'INPUT ENABLED' : 'CLICK-THROUGH'}</span>
          <span className="sep">/</span>
          <span>CTRL+SHIFT+J INTERACT · CTRL+SHIFT+H HIDE</span>
        </div>
      </footer>
    </div>
  );
}
