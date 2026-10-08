/**
 * The only bridge between the overlay page and Electron.
 *
 * contextIsolation is on and nodeIntegration is off, so the renderer gets
 * exactly these few things and no filesystem, no child_process, no
 * require. A HUD renders telemetry; it has no business touching the disk.
 */

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('jarvisHud', {
  /** Ask the shell to accept or ignore the mouse. */
  setInteractive: (value) => ipcRenderer.invoke('hud:set-interactive', Boolean(value)),

  /** Fired when the hotkey toggles interactivity, so the UI can show it. */
  onInteractive: (handler) => {
    const listener = (_event, value) => handler(Boolean(value));
    ipcRenderer.on('hud:interactive', listener);
    return () => ipcRenderer.removeListener('hud:interactive', listener);
  },

  quit: () => ipcRenderer.invoke('hud:quit'),
});

contextBridge.exposeInMainWorld('jarvisIsland', {
  /** Take the mouse while the cursor is over the pill; give it back after. */
  setInteractive: (value) => ipcRenderer.invoke('island:set-interactive', Boolean(value)),

  /** Run one of main.js's QUICK_ACTIONS by id. Text never crosses this bridge. */
  action: (id) => ipcRenderer.invoke('island:action', String(id)),

  /** Show the island if it was hidden - on "hey Jarvis" or a double clap. */
  reveal: () => ipcRenderer.invoke('island:reveal'),

  /** Dragging: where the window is, move it, remember it, or put it back. */
  getPosition: () => ipcRenderer.invoke('island:get-position'),
  moveTo: (x, y) => ipcRenderer.invoke('island:move-to', Number(x), Number(y)),
  savePosition: () => ipcRenderer.invoke('island:save-position'),
  resetPosition: () => ipcRenderer.invoke('island:reset-position'),
});
