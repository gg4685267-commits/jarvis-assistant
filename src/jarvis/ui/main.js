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

/** Vite dev server, or the built bundle when packaged. */
const DEV_URL = process.env.JARVIS_HUD_URL || 'http://localhost:5173';
const IS_DEV = !app.isPackaged;

/** Toggles whether the overlay accepts the mouse at all. */
const INTERACT_HOTKEY = process.env.JARVIS_HUD_HOTKEY || 'Control+Shift+J';
/** Hides/shows without tearing down the WebSocket or the GL context. */
const VISIBILITY_HOTKEY = process.env.JARVIS_HUD_VISIBILITY_HOTKEY || 'Control+Shift+H';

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

app.whenReady().then(() => {
  createWindow();
  registerHotkeys();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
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
