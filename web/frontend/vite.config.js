import { readFileSync, statSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Cross-origin isolation lets the engines' CPU fallback use several threads.
// vercel.json sends the same headers in production.
const isolation = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }

// The size of every file the engines download, for their progress bars: a
// server that compresses on the fly doesn't say how big the file really is.
const sizes = { runtime: statSync('node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm').size }
for (const [name, { bytes }] of Object.entries(JSON.parse(readFileSync('models.json', 'utf8')))) sizes[name] = bytes

export default defineConfig({
  plugins: [react()],
  define: { __DOWNLOAD_SIZES__: JSON.stringify(sizes) },
  worker: { format: 'es' },
  server: { headers: isolation },
  preview: { headers: isolation },
})
