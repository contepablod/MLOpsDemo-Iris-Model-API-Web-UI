import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        // keep upstream path (so /api/predict -> /predict)
        rewrite: (p) => p.replace(/^\/api/, '')
      }
    }
  }
})
