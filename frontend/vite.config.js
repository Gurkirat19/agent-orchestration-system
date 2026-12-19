import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Built assets are served same-origin by FastAPI from frontend/dist.
export default defineConfig({
  plugins: [react()],
  base: './', // relative assets: works at / and from file:// (simulation)
  build: { outDir: 'dist', sourcemap: false },
  server: {
    proxy: {
      '/health': 'http://127.0.0.1:8000',
      '/runs': 'http://127.0.0.1:8000',
      '/memory': 'http://127.0.0.1:8000',
      '/agents': 'http://127.0.0.1:8000'
    }
  }
});
