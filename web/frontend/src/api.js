// Set VITE_API_BASE_URL at build time to the deployed engine (no trailing slash).
const BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')

async function call(path, options = {}) {
  const response = await fetch(`${BASE}${path}`, options)
  const body = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(body.detail || `The engine answered ${response.status}.`)
  return body
}

export const health = () => call('/api/health')

export const requestMove = (engine, moves, movetime) =>
  call('/api/move', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ engine, moves, movetime }),
  })
