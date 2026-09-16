/**
 * The only bridge between the overlay page and Electron.
 *
 * contextIsolation is on and nodeIntegration is off, so the renderer gets
 * exactly these three things and no filesystem, no child_process, no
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
