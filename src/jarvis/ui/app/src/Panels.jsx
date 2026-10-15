import { formatDuration } from './usePolled';

/** A framed panel with a corner-bracket header, the chrome of the whole HUD. */
export function Panel({ title, meta, children, className = '' }) {
  return (
    <section className={`panel ${className}`}>
      <header className="panel-head">
        <span className="panel-title">{title}</span>
        {meta ? <span className="panel-meta">{meta}</span> : null}
      </header>
      <div className="panel-body">{children}</div>
    </section>
  );
}

/** A labelled horizontal bar. `value` is 0..1. */
export function Bar({ label, value, right, tone = '' }) {
  const pct = Math.max(0, Math.min(1, value || 0)) * 100;
  return (
    <div className="bar-row">
      <span className="bar-label" title={label}>{label}</span>
      <span className="bar-track">
        <span className={`bar-fill ${tone}`} style={{ width: `${pct}%` }} />
      </span>
      <span className="bar-value">{right}</span>
    </div>
  );
}

/**
 * Measured latency spans.
 *
 * Shown in microseconds where the number is sub-millisecond, because that is
 * the whole claim this system makes about itself - rendering 0.012 ms as
 * "0.0 ms" would erase the result.
 */
export function SpansPanel({ spans }) {
  const entries = Object.entries(spans || {});
  if (!entries.length) {
    return (
      <Panel title="LATENCY" meta="no spans yet">
        <p className="empty">Nothing has been routed yet this session.</p>
      </Panel>
    );
  }

  const slowest = Math.max(...entries.map(([, s]) => s.p95 || 0), 0.001);

  return (
    <Panel title="LATENCY" meta={`${entries.length} spans`}>
      {entries.slice(0, 7).map(([name, stat]) => (
        <Bar
          key={name}
          label={name}
          value={(stat.p95 || 0) / slowest}
          tone={stat.p95 > 50 ? 'hot' : ''}
          right={
            stat.p50 < 1
              ? `${(stat.p50 * 1000).toFixed(0)}µs`
              : `${stat.p50.toFixed(1)}ms`
          }
        />
      ))}
      <div className="panel-foot">
        p50 shown · n={entries.reduce((a, [, s]) => a + (s.count || 0), 0)}
      </div>
    </Panel>
  );
}

/** Machine vitals. No temperature: this OS does not expose one to psutil. */
export function VitalsPanel({ vitals }) {
  if (!vitals || !vitals.available) {
    return (
      <Panel title="SYSTEM" meta="unavailable">
        <p className="empty">{vitals?.reason || 'waiting for backend'}</p>
      </Panel>
    );
  }

  const { memory, disk, battery, net } = vitals;

  return (
    <Panel title="SYSTEM" meta={`${vitals.cpu_cores} cores`}>
      <Bar
        label="CPU"
        value={vitals.cpu_percent / 100}
        tone={vitals.cpu_percent > 80 ? 'hot' : ''}
        right={`${Math.round(vitals.cpu_percent)}%`}
      />
      <Bar
        label="MEMORY"
        value={memory.percent / 100}
        tone={memory.percent > 85 ? 'hot' : ''}
        right={`${memory.used_gb}/${memory.total_gb}G`}
      />
      <Bar
        label="DISK"
        value={disk.percent / 100}
        tone={disk.percent > 90 ? 'hot' : ''}
        right={`${disk.percent}%`}
      />
      {battery ? (
        <Bar
          label={battery.plugged ? 'BATTERY ⚡' : 'BATTERY'}
          value={battery.percent / 100}
          tone={battery.percent < 20 ? 'hot' : ''}
          right={`${battery.percent}%`}
        />
      ) : null}
      <div className="stat-grid">
        <div><em>{vitals.processes}</em><span>procs</span></div>
        <div><em>{formatDuration(vitals.uptime_seconds)}</em><span>uptime</span></div>
        <div><em>{net.recv_mb.toFixed(0)}M</em><span>recv</span></div>
      </div>
    </Panel>
  );
}

/** Where attention actually went, from the focus-session history. */
export function AttentionPanel({ windows }) {
  if (!windows || !windows.available) {
    return (
      <Panel title="ATTENTION" meta="no history">
        <p className="empty">Focus tracking has recorded nothing yet.</p>
      </Panel>
    );
  }

  const top = windows.top || [];
  const peak = Math.max(...top.map((t) => t.seconds), 1);

  return (
    <Panel
      title="ATTENTION"
      meta={windows.current ? windows.current.process.replace('.exe', '') : '—'}
    >
      {top.length ? (
        top.slice(0, 6).map((row) => (
          <Bar
            key={row.process}
            label={row.process.replace('.exe', '')}
            value={row.seconds / peak}
            right={formatDuration(row.seconds)}
          />
        ))
      ) : (
        <p className="empty">No focus sessions recorded yet.</p>
      )}
      {windows.current?.title ? (
        <div className="panel-foot truncate" title={windows.current.title}>
          {windows.current.title}
        </div>
      ) : null}
    </Panel>
  );
}

/** A scrolling log of routed intents - what the assistant was actually asked. */
export function ActivityPanel({ history }) {
  return (
    <Panel title="ACTIVITY" meta={`${history.length} routed`}>
      {history.length === 0 ? (
        <p className="empty">Waiting for the first routed intent.</p>
      ) : (
        <ul className="log">
          {history.map((item) => (
            <li key={item.seq} className={item.phase === 'MUTATE' ? 'act' : ''}>
              <span className="log-phase">{item.phase.slice(0, 4)}</span>
              <span className="log-intent">{item.intent || '—'}</span>
              <span className="log-tier">{item.tier || ''}</span>
              <span className="log-ms">
                {item.ms < 1 ? `${(item.ms * 1000).toFixed(0)}µs` : `${item.ms.toFixed(1)}ms`}
              </span>
            </li>
          ))}
        </ul>
      )}
    </Panel>
  );
}

/**
 * The bottom spectrum.
 *
 * Bars are per-core CPU load, not an audio visualiser and not noise: the
 * reference designs put a waveform here because it looks alive, but a
 * 12-core load profile is both alive and true.
 */
export function Spectrum({ cores = [] }) {
  const bars = cores.length ? cores : new Array(12).fill(0);
  return (
    <div className="spectrum">
      {bars.map((value, i) => (
        <span
          key={i}
          className={`spectrum-bar ${value > 80 ? 'hot' : ''}`}
          style={{ height: `${Math.max(3, value)}%` }}
        />
      ))}
    </div>
  );
}

/**
 * The agent stack at a glance: the Obsidian vault (shared memory), Hermes
 * (orchestrator), REA (reverse-engineering tools) and colibri (local model).
 * Metadata only - note names and on/off flags, never note contents.
 */
export function StackPanel({ stack }) {
  if (!stack || !stack.ok) {
    return (
      <Panel title="STACK" meta="offline">
        <p className="empty">Stack status is unavailable.</p>
      </Panel>
    );
  }
  const { vault, hermes, rea, colibri } = stack;
  const reaReady = rea.jdk && rea.ghidra && rea.jadx;
  const reaParts = [rea.ghidra && 'ghidra', rea.jadx && 'jadx'].filter(Boolean).join(' · ');
  const hermesServers = hermes.mcp_servers || [];

  return (
    <Panel title="STACK" meta={`${hermesServers.length} tools linked`}>
      <div className="stack-row">
        <span className="stack-key">VAULT</span>
        <span className={`stack-val ${vault.exists ? 'on' : 'off'}`}>
          {vault.exists ? `${vault.notes} ${vault.notes === 1 ? 'note' : 'notes'}` : 'missing'}
        </span>
      </div>
      <div className="stack-row">
        <span className="stack-key">HERMES</span>
        <span className={`stack-val ${hermes.installed ? 'on' : 'off'}`}>
          {hermes.installed ? hermesServers.join(' · ') || 'no tools' : 'not installed'}
        </span>
      </div>
      <div className="stack-row">
        <span className="stack-key">REA</span>
        <span className={`stack-val ${reaReady ? 'on' : reaParts ? 'warn' : 'off'}`}>
          {reaParts || 'no engines'}
        </span>
      </div>
      <div className="stack-row">
        <span className="stack-key">COLIBRI</span>
        <span className={`stack-val ${colibri.up ? 'on' : colibri.configured ? 'warn' : 'off'}`}>
          {colibri.up ? 'serving' : colibri.configured ? 'down' : 'not linked'}
        </span>
      </div>
      {vault.recent?.length ? (
        <ul className="log stack-notes">
          {vault.recent.map((note) => (
            <li key={`${note.folder}/${note.name}`}>
              <span className="log-phase">{note.folder || 'root'}</span>
              <span className="log-intent truncate" title={note.name}>{note.name}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </Panel>
  );
}
