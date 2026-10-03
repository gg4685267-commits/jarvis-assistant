import { useEffect, useRef, useState } from 'react';

/**
 * The WebSocket client for /ws/telemetry.
 *
 * Two rules shape this hook, and both come from the backend's own design:
 *
 * 1. **The latest frame wins.** The server drops frames rather than queueing
 *    them, so the client must not build a queue of its own and animate
 *    through history. State is a single current frame, replaced.
 *
 * 2. **Frames land in a ref, not in React state.** At 60 FPS a setState per
 *    frame is 60 reconciliations a second to move numbers that only the GPU
 *    reads. The render loop samples `live.current` directly; React state
 *    carries only what actually changes the DOM - connection status, phase
 *    name, the numbers in the readout.
 */
export function useTelemetry(url = 'ws://127.0.0.1:8787/ws/telemetry', { glance: wantsGlance = false } = {}) {
  const live = useRef({ phase: 'IDLE', intent: '', tier: '', spans: {}, seq: 0 });
  const [status, setStatus] = useState('connecting');
  const [phase, setPhase] = useState('IDLE');
  const [readout, setReadout] = useState({ intent: '', tier: '', lastMs: 0, dropped: 0 });
  // The wing snapshot (server.py, ?glance=1): once a second, so plain state.
  const [glance, setGlance] = useState(null);

  useEffect(() => {
    let socket = null;
    let retry = null;
    let closed = false;
    // Back off rather than hammering a backend that is not running.
    let delay = 500;

    const connect = () => {
      if (closed) return;
      const target = new URL(url);
      if (wantsGlance) target.searchParams.set('glance', '1');
      socket = new WebSocket(target.toString());

      socket.onopen = () => {
        delay = 500;
        setStatus('live');
      };

      socket.onmessage = (event) => {
        let message;
        try {
          message = JSON.parse(event.data);
        } catch {
          return; // a malformed frame is a dropped frame, not a crash
        }

        if (message.type === 'glance') {
          setGlance(message);
          return;
        }
        if (message.type === 'heartbeat') {
          setReadout((r) => ({ ...r, dropped: message.dropped ?? r.dropped }));
          return;
        }
        if (message.type === 'hello') {
          live.current = { ...live.current, ...(message.frame || {}) };
          return;
        }
        if (message.type !== 'frame') return;

        live.current = message;

        // Only the fields a human reads go through React.
        const spans = message.spans || {};
        const lastMs = Object.values(spans).reduce((a, b) => Math.max(a, b), 0);
        setPhase(message.phase);
        setReadout({
          intent: message.intent || '',
          tier: message.tier || '',
          lastMs,
          dropped: message.dropped || 0,
        });
      };

      socket.onclose = () => {
        if (closed) return;
        setStatus('offline');
        retry = setTimeout(connect, delay);
        delay = Math.min(delay * 2, 8000);
      };

      socket.onerror = () => socket && socket.close();
    };

    connect();

    return () => {
      closed = true;
      if (retry) clearTimeout(retry);
      if (socket) socket.close();
    };
  }, [url, wantsGlance]);

  return { live, status, phase, readout, glance };
}
