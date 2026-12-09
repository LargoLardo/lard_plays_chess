// The page's side of the engine worker (worker.js): one worker runs all three
// networks, replies are matched to requests by id, and each network's loading
// state is kept in a small store the page can subscribe to.
import { useSyncExternalStore } from 'react'

let worker = null
let nextId = 0
const pending = new Map() // id -> { resolve, reject }
const listeners = new Set()
// engine -> { phase: 'downloading' | 'starting' | 'ready' | 'error', loaded, total, backend, message }
let status = {}

function setStatus(engine, patch) {
  status = { ...status, [engine]: { ...status[engine], ...patch } }
  for (const listener of listeners) listener()
}

function getWorker() {
  if (worker) return worker
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
  worker.onmessage = ({ data }) => {
    if (data.type === 'status') {
      const { type, engine, ...patch } = data
      setStatus(engine, patch)
      return
    }
    const job = pending.get(data.id)
    if (!job) return
    pending.delete(data.id)
    if (data.type === 'error') job.reject(new Error(data.message))
    else job.resolve(data)
  }
  worker.onerror = (event) => {
    // The worker itself failed, e.g. a browser without module workers.
    event.preventDefault?.()
    const message = "The engine couldn't start in this browser."
    for (const job of pending.values()) job.reject(new Error(message))
    pending.clear()
    for (const [engine, s] of Object.entries(status)) if (s.phase !== 'ready') setStatus(engine, { phase: 'error', message })
    worker.terminate()
    worker = null
  }
  return worker
}

function call(message) {
  return new Promise((resolve, reject) => {
    const id = ++nextId
    pending.set(id, { resolve, reject })
    try {
      getWorker().postMessage({ id, ...message })
    } catch (err) {
      pending.delete(id)
      reject(err)
    }
  })
}

// Start downloading a network. Failures show up in its status.
export const loadEngine = (engine) => call({ type: 'load', engine }).catch(() => {})

export const requestMove = (engine, moves, movetime) =>
  call({ type: 'move', engine, moves, movetime }).then((reply) => reply.result)

const subscribe = (listener) => {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

// Every network's status, keyed by engine id; a network not asked for yet is missing.
export const useEngineStatus = () => useSyncExternalStore(subscribe, () => status)
