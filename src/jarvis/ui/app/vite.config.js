import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const page = (name) => fileURLToPath(new URL(name, import.meta.url));

export default defineConfig({
  plugins: [react()],
  // Relative base so the built bundle loads from file:// inside Electron;
  // the default '/' resolves to the filesystem root and loads nothing.
  base: './',
  server: {
    port: 5173,
    strictPort: true,
    // Same-origin REST in dev: the backend sends no CORS headers, on purpose.
    proxy: { '/api': 'http://127.0.0.1:8787', '/health': 'http://127.0.0.1:8787' },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    // Two surfaces, one bundle: the full HUD and the top-centre island.
    rollupOptions: { input: { main: page('index.html'), island: page('island.html') } },
  },
});
