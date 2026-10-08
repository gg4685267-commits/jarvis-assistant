/**
 * The HUD shell: a transparent, frameless, click-through overlay.
 *
 * The defining constraint is that this window sits on top of everything and
 * must still be *invisible to the mouse*. An overlay that eats clicks is not
 * a heads-up display, it is a pane of glass over the desktop - so the window
 * ignores mouse events by default and only becomes interactive while a
 * hotkey says so.
 *
 * `forward: true` in setIgnoreMouseEvents matters: without it the renderer
 * stops receiving move events entirely, so hover states and any
 * cursor-follow effect freeze the moment click-through is enabled.
 *
 * Run:
 *   npm --prefix src/jarvis/ui/app install
 *   npm --prefix src/jarvis/ui/app run dev        # vite, then electron
 */

const { app, BrowserWindow, globalShortcut, screen, ipcMain } = require('electron');
const path = require('path');
const fs = require('fs');

/** Vite dev server, or the built bundle when packaged. */
const DEV_URL = process.env.JARVIS_HUD_URL || 'http://localhost:5173';
const IS_DEV = !app.isPackaged;

/** Toggles whether the overlay accepts the mouse at all. */
const INTERACT_HOTKEY = process.env.JARVIS_HUD_HOTKEY || 'Control+Shift+J';
/** Hides/shows without tearing down the WebSocket or the GL context. */
const VISIBILITY_HOTKEY = process.env.JARVIS_HUD_VISIBILITY_HOTKEY || 'Control+Shift+H';
/** Hides/shows the island. */
const ISLAND_HOTKEY = process.env.JARVIS_ISLAND_HOTKEY || 'Control+Shift+K';

/**
 * Which surfaces to open: `hud` (the full-screen overlay), `island` (the
 * top-centre pill), or `both`. `--shell=island` on the command line wins over
 * JARVIS_SHELL, so npm scripts can pick one without a cross-env dependency.
 */
const SHELL = (
  (process.argv.find((a) => a.startsWith('--shell=')) || '').slice('--shell='.length) ||
  process.env.JARVIS_SHELL ||
  'hud'
).toLowerCase();

/**
 * The island window is larger than the pill it draws: the transparent margin
 * is where the pill grows into when it expands, and it is click-through, so
 * the desktop underneath never notices it.
 */
const ISLAND_SIZE = { width: 660, height: 240 };

/** The packaged `file://` origin is opaque, so the backend wants its token. */
const HUD_TOKEN = process.env.JARVIS_HUD_TOKEN || '';

/** The runtime's command endpoint (src/jarvis/ui/server.py). */
const JARVIS_API = process.env.JARVIS_API || 'http://127.0.0.1:8787';

/**
 * The island's quick actions. The renderer sends only an id; the text JARVIS
 * runs lives here, so a compromised page can choose among these and nothing
 * else. Each runs through the runtime's normal router and permission gate.
 */
const QUICK_ACTIONS = {
  youtube: { text: 'open youtube.com', label: 'Island · YouTube' },
  whatsapp: { text: 'open whatsapp', label: 'Island · WhatsApp' },
  screen: { text: "what's on my screen", label: 'Island · Read screen' },
  status: { text: "how's the task going", label: 'Island · Task status' },
};

// Let the compositor hand this straight to the GPU. Without these an
// always-on-top transparent surface is composited on the CPU on Windows and
// the particle field stutters under any real load.
app.commandLine.appendSwitch('enable-gpu-rasterization');
app.commandLine.appendSwitch('enable-zero-copy');
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.commandLine.appendSwitch('enable-features', 'CanvasOopRasterization');

/** @type {BrowserWindow | null} */
let hudWindow = null;
let interactive = false;
/** @type {BrowserWindow | null} */
let islandWindow = null;

function createWindow() {
  const { bounds } = screen.getPrimaryDisplay();

  hudWindow = new BrowserWindow({
    x: bounds.x,
    y: bounds.y,
    width: bounds.width,
    height: bounds.height,
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    // Keeps the overlay out of the taskbar and out of alt-tab: it is chrome
    // for the desktop, not an application you switch to.
    skipTaskbar: true,
    focusable: false,
    hasShadow: false,
    backgroundColor: '#00000000',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false, // a HUD that pauses when unfocused is useless
    },
  });

  // Above full-screen apps and most system surfaces. 'screen-saver' is the
  // highest level that still lets real system dialogs through.
  hudWindow.setAlwaysOnTop(true, 'screen-saver');
  hudWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });

  setClickThrough(true);

  const BUILT = path.join(__dirname, 'app', 'dist', 'index.html');

  // Prefer the dev server, but fall back to the built bundle rather than
  // sitting on Chromium's error page. `electron ../main.js` is not
  // "packaged", so without this, starting the shell without Vite running
  // shows a blank overlay and looks like the HUD itself is broken.
  hudWindow.webContents.on('did-fail-load', (_event, code, description, url) => {
    if (url === BUILT || url.startsWith('file://')) return; // already fell back
    console.warn(`HUD could not load ${url} (${code} ${description}); using built bundle`);
    hudWindow.loadFile(BUILT).catch((e) => console.error('no built bundle either:', e.message));
  });

  if (IS_DEV) hudWindow.loadURL(DEV_URL);
  else hudWindow.loadFile(BUILT);

  hudWindow.on('closed', () => {
    hudWindow = null;
  });
}

/**
 * @param {boolean} ignore true = clicks pass through to whatever is underneath
 */
function setClickThrough(ignore) {
  if (!hudWindow) return;
  interactive = !ignore;
  // forward:true keeps mousemove flowing to the renderer while clicks pass
  // through, so hover and cursor-tracking survive click-through mode.
  hudWindow.setIgnoreMouseEvents(ignore, { forward: true });
  hudWindow.setFocusable(!ignore);
  hudWindow.webContents.send('hud:interactive', interactive);
}

/** Top-centre of the primary display, flush with the top edge, under the camera. */
function defaultIslandBounds() {
  const { bounds } = screen.getPrimaryDisplay();
  return {
    x: Math.round(bounds.x + (bounds.width - ISLAND_SIZE.width) / 2),
    y: bounds.y,
    ...ISLAND_SIZE,
  };
}

/** Where the user last dropped the island (userData/island.json). */
const ISLAND_STATE = () => path.join(app.getPath('userData'), 'island.json');

/** A saved spot is used only while some screen still shows most of it. */
function onSomeScreen({ x, y }) {
  const cx = x + ISLAND_SIZE.width / 2;
  const cy = y + 40; // the pill sits at the top of the window
  return screen.getAllDisplays().some(({ bounds: b }) =>
    cx >= b.x && cx < b.x + b.width && cy >= b.y && cy < b.y + b.height);
}

function islandBounds() {
  try {
    const saved = JSON.parse(fs.readFileSync(ISLAND_STATE(), 'utf8'));
    if (Number.isFinite(saved.x) && Number.isFinite(saved.y) && onSomeScreen(saved)) {
      return { x: Math.round(saved.x), y: Math.round(saved.y), ...ISLAND_SIZE };
    }
  } catch (_) {
    // no saved position yet
  }
  return defaultIslandBounds();
}

/**
 * The Dynamic-Island surface: a small always-on-top window holding a pill
 * that grows while JARVIS listens, thinks or acts, and collapses when idle.
 *
 * It is click-through like the HUD, but the renderer asks for the mouse while
 * the cursor is over the pill itself (`island:set-interactive`), so the pill is
 * clickable and the transparent margin around it never is. It cannot navigate
 * or open windows: it draws telemetry and nothing else.
 */
function createIslandWindow() {
  islandWindow = new BrowserWindow({
    ...islandBounds(),
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    focusable: false,
    hasShadow: false,
    backgroundColor: '#00000000',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      backgroundThrottling: false,
    },
  });

  islandWindow.setAlwaysOnTop(true, 'screen-saver');
  islandWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  islandWindow.setIgnoreMouseEvents(true, { forward: true });

  const contents = islandWindow.webContents;
  contents.setWindowOpenHandler(() => ({ action: 'deny' }));
  contents.on('will-navigate', (event) => event.preventDefault());

  // Where to load the island from, best first. The copy JARVIS serves shares
  // its origin, so its socket needs no token; file:// is the last resort - an
  // opaque origin the backend refuses unless JARVIS_HUD_TOKEN is set.
  const withToken = (base) => {
    const url = new URL(base);
    if (HUD_TOKEN) url.searchParams.set('token', HUD_TOKEN);
    return url.toString();
  };
  const SERVED = withToken(new URL('/hud/island.html', JARVIS_API));
  const candidates = [
    ...(IS_DEV ? [withToken(new URL('/island.html', DEV_URL))] : []),
    SERVED,
    `file://${path.join(__dirname, 'app', 'dist', 'island.html').replace(/\\/g, '/')}${HUD_TOKEN ? `?token=${encodeURIComponent(HUD_TOKEN)}` : ''}`,
  ];
  let attempt = 0;

  contents.on('did-fail-load', (_event, code, description, url, isMainFrame) => {
    if (!isMainFrame || attempt >= candidates.length - 1) return;
    attempt += 1;
    console.warn(`island could not load ${url} (${code} ${description}); trying ${candidates[attempt]}`);
    islandWindow.loadURL(candidates[attempt]);
  });

  // Started before JARVIS? Then it fell back to file://. Move to the served
  // copy as soon as the runtime answers, rather than staying offline forever.
  const upgrade = setInterval(async () => {
    if (!islandWindow) return clearInterval(upgrade);
    if (!contents.getURL().startsWith('file://')) return;
    try {
      const health = await fetch(new URL('/health', JARVIS_API), { signal: AbortSignal.timeout(1000) });
      if (health.ok) islandWindow.loadURL(SERVED);
    } catch {
      // not running yet
    }
  }, 5000);

  islandWindow.loadURL(candidates[0]);

  // Keep it under the camera when the resolution or scaling changes.
  screen.on('display-metrics-changed', () => {
    if (islandWindow) islandWindow.setBounds(islandBounds());
  });

  islandWindow.on('closed', () => {
    islandWindow = null;
  });
}

function registerIslandHotkey() {
  globalShortcut.register(ISLAND_HOTKEY, () => {
    if (!islandWindow) return;
    if (islandWindow.isVisible()) islandWindow.hide();
    else islandWindow.showInactive();
  });
}

function registerHotkeys() {
  globalShortcut.register(INTERACT_HOTKEY, () => setClickThrough(interactive));

  globalShortcut.register(VISIBILITY_HOTKEY, () => {
    if (!hudWindow) return;
    // Hide rather than close: closing drops the GL context and the socket,
    // and rebuilding both is visible as a stall on the way back.
    if (hudWindow.isVisible()) hudWindow.hide();
    else hudWindow.showInactive();
  });
}

const WANT_HUD = SHELL === 'hud' || SHELL === 'both';
const WANT_ISLAND = SHELL === 'island' || SHELL === 'both';

app.whenReady().then(() => {
  if (WANT_HUD) {
    createWindow();
    registerHotkeys();
  }
  if (WANT_ISLAND) {
    createIslandWindow();
    registerIslandHotkey();
  }

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length > 0) return;
    if (WANT_HUD) createWindow();
    if (WANT_ISLAND) createIslandWindow();
  });
});

// The HUD is the whole app here; there is no document to keep open on macOS.
app.on('window-all-closed', () => app.quit());
app.on('will-quit', () => globalShortcut.unregisterAll());

ipcMain.handle('hud:set-interactive', (_event, value) => {
  setClickThrough(!value);
  return interactive;
});

ipcMain.handle('hud:quit', () => app.quit());

// Only the island's own renderer may toggle the island, and only its mouse
// handling - the pill takes clicks while hovered and gives them back after.
ipcMain.handle('island:set-interactive', (event, value) => {
  if (!islandWindow || event.sender !== islandWindow.webContents) return false;
  islandWindow.setIgnoreMouseEvents(!value, { forward: true });
  return Boolean(value);
});

// Dragging: the renderer reports where the pointer went (screen DIPs); the
// window follows. Only the island's own renderer may move it.
const fromIsland = (event) => islandWindow && event.sender === islandWindow.webContents;

ipcMain.handle('island:get-position', (event) => {
  if (!fromIsland(event)) return null;
  const [x, y] = islandWindow.getPosition();
  return { x, y };
});

ipcMain.handle('island:move-to', (event, x, y) => {
  if (!fromIsland(event) || !Number.isFinite(x) || !Number.isFinite(y)) return false;
  islandWindow.setPosition(Math.round(x), Math.round(y));
  return true;
});

ipcMain.handle('island:save-position', (event) => {
  if (!fromIsland(event)) return false;
  const [x, y] = islandWindow.getPosition();
  if (!onSomeScreen({ x, y })) {
    const home = defaultIslandBounds();
    islandWindow.setPosition(home.x, home.y);
    return false;
  }
  try {
    fs.writeFileSync(ISLAND_STATE(), JSON.stringify({ x, y }));
  } catch (_) {
    return false;
  }
  return true;
});

ipcMain.handle('island:reset-position', (event) => {
  if (!fromIsland(event)) return false;
  const home = defaultIslandBounds();
  islandWindow.setPosition(home.x, home.y);
  try {
    fs.rmSync(ISLAND_STATE(), { force: true });
  } catch (_) {
    // nothing saved
  }
  return true;
});

// "Hey Jarvis" or a double clap: bring the island back if Ctrl+Shift+K hid it.
// showInactive, never show: popping up must not steal focus from what the
// user is typing into.
ipcMain.handle('island:reveal', (event) => {
  if (!islandWindow || event.sender !== islandWindow.webContents) return false;
  if (!islandWindow.isVisible()) islandWindow.showInactive();
  return true;
});

// Quick actions: an id from the island, a request to the runtime. The fetch
// runs here in the main process, which sends no Origin - the renderer never
// talks to the command endpoint itself.
ipcMain.handle('island:action', async (event, id) => {
  if (!islandWindow || event.sender !== islandWindow.webContents) {
    return { ok: false, error: 'not the island' };
  }
  const action = Object.prototype.hasOwnProperty.call(QUICK_ACTIONS, id) ? QUICK_ACTIONS[id] : null;
  if (!action) return { ok: false, error: `unknown action ${String(id)}` };

  const url = new URL('/api/command', JARVIS_API);
  if (HUD_TOKEN) url.searchParams.set('token', HUD_TOKEN);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Jarvis-Client': 'island' },
      body: JSON.stringify(action),
      signal: AbortSignal.timeout(120000),
    });
    const body = await response.json().catch(() => ({}));
    return response.ok ? { ok: true, ...body } : { ok: false, error: body.error || `HTTP ${response.status}` };
  } catch (e) {
    return { ok: false, error: `JARVIS not reachable: ${e.message}` };
  }
});
