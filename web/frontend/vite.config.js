import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development, /api goes to the local engine server (web/server/app.py).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': process.env.API_URL || 'http://127.0.0.1:8000' },
  },
})
