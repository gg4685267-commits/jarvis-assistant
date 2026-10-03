import { useEffect, useRef, useState } from 'react';

/**
 * Relative when the page itself came over http - served by the backend at
 * /hud/ (same origin), or by Vite, which proxies /api to it (vite.config.js).
 * An absolute URL from either origin is a cross-origin read the backend sends
 * no CORS headers for, so the browser blocks the response: the panels showed
 * nothing. Only a file:// page still needs the absolute form.
 */
const BASE = window.location.protocol.startsWith('http') ? '' : 'http://127.0.0.1:8787';

/**
 * Poll a REST endpoint on an interval.
 *
 * The WebSocket carries what changes per *turn*; these carry what changes
 * per *second* - machine vitals, focus history, span percentiles. Polling
 * them at 1-2 Hz keeps them off the 60 Hz render path entirely, which is
 * the point: a CPU gauge that updates 60 times a second is 59 wasted
 * layouts and one useful one.
 */
export function usePolled(path, intervalMs = 2000) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    let timer = null;

    const tick = async () => {
      try {
        const response = await fetch(`${BASE}${path}`);
        const body = await response.json();
        if (mounted.current) {
          setData(body);
          setError(null);
        }
      } catch (e) {
        // The backend being down is a normal state, not an exception to
        // surface loudly: the HUD keeps drawing its last known values and
        // the status dot goes red.
        if (mounted.current) setError(e.message);
      } finally {
        if (mounted.current) timer = setTimeout(tick, intervalMs);
      }
    };

    tick();
    return () => {
      mounted.current = false;
      if (timer) clearTimeout(timer);
    };
  }, [path, intervalMs]);

  return { data, error };
}

/** Frame rate of the page itself, sampled once a second. */
export function useFps() {
  const [fps, setFps] = useState(0);

  useEffect(() => {
    let frames = 0;
    let last = performance.now();
    let raf = 0;

    const tick = (now) => {
      frames += 1;
      if (now - last >= 1000) {
        setFps(Math.round((frames * 1000) / (now - last)));
        frames = 0;
        last = now;
      }
      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);

  return fps;
}

export function formatDuration(seconds) {
  if (!seconds || seconds < 60) return `${Math.round(seconds || 0)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  return minutes ? `${hours}h ${minutes}m` : `${hours}h`;
}
