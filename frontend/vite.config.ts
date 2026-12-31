/// <reference types="vitest" />
import type { IncomingMessage } from 'node:http'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

// Paths that exist both as React Router pages and as backend API routes.
const API_PREFIXES = ['/documents', '/query', '/quiz', '/sessions', '/chunks', '/eval', '/health']

// Browser page loads/refreshes send Accept: text/html and must get the SPA, not
// the API. fetch()/XHR calls from the app do not, so they still reach the backend.
function spaBypass(req: IncomingMessage): string | undefined {
  return req.headers.accept?.includes('text/html') ? '/index.html' : undefined
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  // Set VITE_PROXY_TARGET in frontend/.env if the backend is not on port 8000.
  const target = env.VITE_PROXY_TARGET || 'http://localhost:8000'

  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy: Object.fromEntries(
        API_PREFIXES.map((prefix) => [prefix, { target, bypass: spaBypass }]),
      ),
    },
    build: {
      outDir: 'dist',
      sourcemap: true,
    },
    test: {
      globals: true,
      environment: 'jsdom',
      setupFiles: ['./src/test/setup.ts'],
    },
  }
})
