import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useTelemetry } from '../useTelemetry';
import { leftWing, loadTone, msToNextSecond, pushBounded, smooth, sparkPoints } from './math';
import { useIslandPointer } from './usePointer';

/**
 * The Dynamic Island: a black bar under the camera with three wings.
 *
 *   left   - what is playing (system media session) or the foreground app
 *   centre - the clock; while JARVIS works, what it is doing instead
 *   right  - CPU and memory, smoothed, with a CPU sparkline
 *
 * Turn state comes from the /ws/telemetry frames, exactly as before. The
 * wings come from the same socket: it is opened with ?glance=1 and the server
 * pushes one snapshot a second (ui/glance.py), so the island makes no HTTP
 * requests at all. The clock is computed here and needs nothing.
 *
 * Every number shown is measured - spans by the backend, load by psutil.
 * Nothing is animated to *look* fast.
 */

const TOKEN = new URLSearchParams(window.location.search).get('token');
const SOCKET_URL =
  'ws://127.0.0.1:8787/ws/telemetry' + (TOKEN ? `?token=${encodeURIComponent(TOKEN)}` : '');

const LABEL = { PERCEIVE: 'Listening', REASON: 'Thinking', MUTATE: 'Working' };

/**
 * Chips shown when the bar is pinned: [id, label]. Only the id crosses to the
 * Electron main process, which owns the text each id runs (main.js
 * QUICK_ACTIONS) - the renderer cannot ask JARVIS for anything not listed.
 */
const QUICK_ACTIONS = [
  ['youtube', 'YouTube'],
  ['whatsapp', 'WhatsApp'],
  ['screen', 'Read screen'],
  ['status', 'Task status'],
];

/**
 * Frames that pop the island into full mode (voice/runtime.py `_pop`): the
 * wake word, a double clap, a voice or face that passed the lock, and the
 * face check asking him to look at the camera when his voice was not known,
 * and the song listener ("Heard you singing · Playing Kesariya").
 */
const POP_INTENTS = new Set(['wake', 'clap', 'verified', 'face', 'song']);

/** How long "Voice not recognised" holds the centre, in ms. */
const LOCKED_HOLD_MS = 4000;

/** How long a finished turn stays in the centre before the clock returns. */
const DONE_HOLD_MS = 3500;

/**
 * How long an upkeep notice (upkeep/watcher.py: "Closed Chrome", "VS Code
 * unused 1h 5m") holds the centre, in seconds. It is spoken in full; the bar
 * carries the short form.
 */
const NOTICE_HOLD_S = 12;

/** Smoothing time constant for the load figures, in seconds. */
const LOAD_TAU_S = 2;

/** CPU samples kept for the sparkline: one a second, so half a minute. */
const SPARK_CAPACITY = 30;
const SPARK_W = 44;
const SPARK_H = 16;

/** Spans arrive in milliseconds; sub-millisecond ones read better in µs. */
export function formatMs(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return '';
  if (ms < 1) return `${Math.round(ms * 1000)} µs`;
  if (ms < 1000) return `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function Bars() {
  return (
    <span className="bars" aria-hidden="true">
      <i />
      <i />
      <i />
      <i />
    </span>
  );
}

/** Wall clock that flips exactly on the second, without drift. */
function useClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    let timer = 0;
    const tick = () => {
      setNow(new Date());
      timer = setTimeout(tick, msToNextSecond(Date.now()));
    };
    timer = setTimeout(tick, msToNextSecond(Date.now()));
    return () => clearTimeout(timer);
  }, []);
  return now;
}

/**
 * Smoothed CPU/memory and the CPU history, advanced once per glance.
 *
 * Smoothing uses the time between the snapshots' own timestamps, so a gap
 * (reconnect, throttled page) is weighted as the gap it was.
 */
function useLoad(glance) {
  const [load, setLoad] = useState({ cpu: null, mem: null, history: [] });
  const last = useRef(null);

  useEffect(() => {
    if (!glance || !Number.isFinite(glance.at)) return;
    const dt = last.current === null ? 0 : glance.at - last.current;
    last.current = glance.at;
    setLoad((prev) => ({
      cpu: smooth(prev.cpu, glance.cpu, dt, LOAD_TAU_S),
      mem: smooth(prev.mem, glance.mem, dt, LOAD_TAU_S),
      history: pushBounded(prev.history, glance.cpu, SPARK_CAPACITY),
    }));
  }, [glance]);

  return load;
}

function LoadBar({ label, value, title }) {
  const pct = Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 0;
  return (
    <span className="load" title={title}>
      <span className="load-label">{label}</span>
      <span className="load-track">
        <span className={`load-fill ${loadTone(value)}`} style={{ width: `${pct}%` }} />
      </span>
      <span className="load-value">{Number.isFinite(value) ? `${Math.round(value)}%` : '—'}</span>
    </span>
  );
}

export function Island() {
  const { live, status, phase, readout, glance } = useTelemetry(SOCKET_URL, { glance: true });
  const [done, setDone] = useState(null);
  const [pinned, setPinned] = useState(false);
  const [running, setRunning] = useState('');
  const now = useClock();
  const load = useLoad(glance);
  const [locked, setLocked] = useState(false);

  // Wake word / clap / verified voice: open full mode, and un-hide the window.
  // A stranger's voice: say so briefly, and open nothing.
  useEffect(() => {
    if (POP_INTENTS.has(readout.intent)) {
      setPinned(true);
      setLocked(false);
      window.jarvisIsland?.reveal?.();
      return undefined;
    }
    if (readout.intent !== 'locked') return undefined;
    setPinned(false);
    setLocked(true);
    const timer = setTimeout(() => setLocked(false), LOCKED_HOLD_MS);
    return () => clearTimeout(timer);
  }, [readout]);

  // The turn in progress, kept past the IDLE frame that ends it.
  const turn = useRef({ intent: '', detail: '', ms: 0 });
  const previous = useRef('IDLE');

  if (phase !== 'IDLE') {
    turn.current = {
      intent: readout.intent || turn.current.intent,
      detail: live.current.detail || turn.current.detail,
      ms: Math.max(turn.current.ms, readout.lastMs),
    };
  }

  useLayoutEffect(() => {
    const was = previous.current;
    previous.current = phase;

    if (phase !== 'IDLE') {
      setDone(null);
      return undefined;
    }
    if (was === 'IDLE') return undefined;

    setDone({ ...turn.current });
    turn.current = { intent: '', detail: '', ms: 0 };
    const timer = setTimeout(() => setDone(null), DONE_HOLD_MS);
    return () => clearTimeout(timer);
  }, [phase]);

  // A command from a hotkey or a quick action ends with one more IDLE frame
  // carrying its outcome and total time (server.py /api/command). It arrives
  // after the turn is already shown as done, so fold it into that line.
  useLayoutEffect(() => {
    if (phase !== 'IDLE') return;
    const result = live.current.detail;
    const total = (live.current.spans || {}).command_total;
    if (!result && !total) return;
    setDone((d) => (d ? { ...d, detail: result || d.detail, ms: total || d.ms } : d));
  }, [phase, readout, live]);

  const runAction = async (event, id) => {
    event.stopPropagation(); // a chip is not a click on the bar
    if (running || !window.jarvisIsland?.action) return;
    setRunning(id);
    try {
      const reply = await window.jarvisIsland.action(id);
      if (!reply?.ok) setDone({ intent: id, detail: reply?.error || 'failed', ms: 0 });
    } finally {
      setRunning('');
    }
  };

  const notice =
    glance?.notice && glance.at - glance.notice.at < NOTICE_HOLD_S ? glance.notice : null;
  const mode =
    status !== 'live'
      ? 'offline'
      : phase !== 'IDLE'
        ? 'active'
        : locked
          ? 'locked'
          : done
            ? 'done'
            : notice
              ? 'notice'
              : 'idle';
  const shown = mode === 'active' ? turn.current : done;
  const wing = leftWing(status === 'live' ? glance : null);
  const pointer = useIslandPointer(() => setPinned((p) => !p));
  const { peek, awake, dragging, tilt, ripple } = pointer.state;

  const time = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  const date = now.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' });
  const memTitle = glance ? `${glance.mem_used_gb} / ${glance.mem_total_gb} GB` : '';

  return (
    <div className="island-stage">
      <div
        className={`island ${mode}${mode === 'active' || mode === 'done' || mode === 'notice' || mode === 'locked' ? ' busy' : ''}${pinned ? ' pinned' : ''}${peek ? ' peek' : ''}${awake ? ' awake' : ''}${dragging ? ' dragging' : ''}`}
        style={{ '--tilt-x': `${tilt.x}deg`, '--tilt-y': `${tilt.y}deg` }}
        {...pointer.handlers}
        title={awake && !dragging ? 'Drag to move. Double-click to put it back.' : undefined}
        role="status"
        aria-live="polite"
      >
        {ripple && <span key={ripple.key} className="ripple" style={{ left: ripple.x, top: ripple.y }} />}
        <div className="island-row">
          <div className="wing left" title={wing.text}>
            <span className={`dot ${mode}`} />
            {wing.icon && <span className="wing-icon">{wing.icon}</span>}
            <span className="wing-text">{mode === 'offline' ? 'JARVIS offline' : wing.text}</span>
          </div>

          <div className="center">
            {mode === 'active' && (
              <>
                <span className="title">{LABEL[phase] || phase}</span>
                <span className="sub">{shown.intent || shown.detail}</span>
                <Bars />
              </>
            )}
            {mode === 'done' && (
              <>
                <span className="title">Done</span>
                <span className="sub">{shown.detail || shown.intent}</span>
                <span className="ms">{formatMs(shown.ms)}</span>
              </>
            )}
            {mode === 'locked' && (
              <>
                <span className="title">Locked</span>
                <span className="sub">Voice not recognised</span>
              </>
            )}
            {mode === 'notice' && (
              <>
                <span className="title">Boss</span>
                <span className="sub" title={notice.text}>
                  {notice.short}
                </span>
              </>
            )}
            {(mode === 'idle' || mode === 'offline') && (
              <span className="clock">
                <span className="time">{time}</span>
                <span className="date">{date}</span>
              </span>
            )}
          </div>

          <div className="wing right">
            <svg className="spark" width={SPARK_W} height={SPARK_H} aria-hidden="true">
              <polyline points={sparkPoints(load.history, SPARK_W, SPARK_H, SPARK_CAPACITY)} />
            </svg>
            <span className="loads">
              <LoadBar label="CPU" value={status === 'live' ? load.cpu : NaN} title="CPU, 2 s smoothing" />
              <LoadBar label="RAM" value={status === 'live' ? load.mem : NaN} title={memTitle} />
            </span>
          </div>
        </div>

        {pinned && (
          <div className="island-detail">
            <span>link {status}</span>
            <span>last {formatMs(readout.lastMs) || '—'}</span>
            <span>dropped {readout.dropped}</span>
            {glance && <span>snapshot {formatMs(glance.cost_ms) || '<1 µs'}</span>}
            {glance?.battery && (
              <span>
                battery {glance.battery.percent}%{glance.battery.plugged ? ' ⚡' : ''}
              </span>
            )}
            {glance?.anticipate && (
              <span className="wide predict">
                {glance.anticipate.next
                  ? `Likely next: ${glance.anticipate.next.action} · ${Math.round(glance.anticipate.next.confidence * 100)}%`
                  : `Learning your patterns · ${glance.anticipate.observations} seen`}
                {glance.anticipate.hits + glance.anticipate.misses > 0 &&
                  ` · warm hits ${glance.anticipate.hits}/${glance.anticipate.hits + glance.anticipate.misses}`}
              </span>
            )}
            {shown?.detail && <span className="wide">{shown.detail}</span>}
            <div className="chips wide">
              {QUICK_ACTIONS.map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={`chip${running === id ? ' running' : ''}`}
                  disabled={status !== 'live' || Boolean(running)}
                  onClick={(event) => runAction(event, id)}
                >
                  {label}
                </button>
              ))}
            </div>
            <span className="wide hint">Ctrl+Alt+Space ask · Ctrl+Alt+S search selection · Ctrl+Shift+K hide</span>
          </div>
        )}
      </div>
    </div>
  );
}
