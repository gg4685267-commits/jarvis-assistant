import { useEffect, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Core } from './Core';
import { useTelemetry } from './useTelemetry';

const PHASE_LABEL = {
  IDLE: 'observing',
  PERCEIVE: 'listening',
  REASON: 'routing',
  MUTATE: 'acting',
};

/** Millisecond figures here are microsecond-scale; 3 decimals is the point. */
function format(ms) {
  if (!ms) return '0.000 ms';
  return `${ms.toFixed(3)} ms`;
}

function Readout({ status, phase, readout, interactive }) {
  return (
    <div className={`readout ${interactive ? 'interactive' : ''}`}>
      <div className="row">
        <span className={`dot ${status}`} />
        <span className="phase">{PHASE_LABEL[phase] || phase.toLowerCase()}</span>
      </div>
      {readout.intent ? (
        <div className="row muted">
          {readout.intent}
          {readout.tier ? ` · ${readout.tier}` : ''}
        </div>
      ) : null}
      <div className="row mono">{format(readout.lastMs)}</div>
      {readout.dropped > 0 ? (
        <div className="row dropped">{readout.dropped} frames dropped</div>
      ) : null}
      {status !== 'live' ? (
        <div className="row muted">backend offline — python -m jarvis.ui.server</div>
      ) : null}
    </div>
  );
}

export default function App() {
  const { live, status, phase, readout } = useTelemetry();
  const [interactive, setInteractive] = useState(false);

  useEffect(() => {
    // Present only inside Electron; in a plain browser the HUD still runs,
    // it just has no shell to ask about click-through.
    if (!window.jarvisHud?.onInteractive) return undefined;
    return window.jarvisHud.onInteractive(setInteractive);
  }, []);

  return (
    <div className="hud">
      <Canvas
        // alpha keeps the page transparent so the desktop shows through;
        // antialias off because 5,000 additive points gain nothing from MSAA
        // and it costs real frame time on an integrated GPU.
        gl={{ alpha: true, antialias: false, powerPreference: 'high-performance' }}
        camera={{ position: [0, 0, 6], fov: 55 }}
        dpr={[1, 2]}
      >
        <Core live={live} />
      </Canvas>
      <Readout
        status={status}
        phase={phase}
        readout={readout}
        interactive={interactive}
      />
    </div>
  );
}
