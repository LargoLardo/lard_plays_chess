// The engines, in a Web Worker so the page stays responsive while they think.
// Each network runs with onnxruntime-web: on the GPU through WebGPU when the
// browser has it, otherwise on the CPU (WebAssembly, several threads when the
// page is cross-origin isolated).
//
// Messages in:  { id, type: 'load', engine }
//               { id, type: 'move', engine, moves: [uci...], movetime }
// Messages out: { type: 'status', engine, phase: 'downloading', loaded, total }   (total 0 when unknown)
//               { type: 'status', engine, phase: 'starting' | 'ready' | 'error', backend?, message? }
//               { id, type: 'loaded', engine, backend }
//               { id, type: 'result', result }   (move, san, white_score, white_cp, pv, top, sims, seconds, backend)
//               { id, type: 'error', message }
import * as ort from 'onnxruntime-web/webgpu'
import mjs from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url'
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url'
import { MCTS } from './mcts.js'
import { NUM_PIECE_CODES, Position } from './position.js'

ort.env.wasm.wasmPaths = { mjs, wasm }
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1
ort.env.logLevel = 'error'

const MIN_MOVETIME = 0.1
const MAX_MOVETIME = 4
const MAX_PLIES = 1000
const WP_K = 0.00368208 // neurochess.encoding: Lichess' centipawn -> win probability curve
const NAMES = { small: 'Small', rec2: 'Looped', plain2: 'Plain' }

let backend = null // 'webgpu' or 'wasm', settled by the first network that loads
let runtime = null // Promise: the runtime's WebAssembly, fetched once, alongside the first network
const engines = new Map() // name -> Promise<MCTS>

// Fetch a file, reporting (loaded, total) as it arrives. The build records each
// file's size (vite.config.js), since a compressed response's length isn't the
// length of what we read; total is 0 when it is unknown.
async function fetchBytes(url, size, report) {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`the server answered ${res.status}`)
  const total = size || (res.headers.get('content-encoding') ? 0 : Number(res.headers.get('content-length')) || 0)
  if (!res.body) return new Uint8Array(await res.arrayBuffer())
  const reader = res.body.getReader()
  const chunks = []
  let loaded = 0
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    loaded += value.length
    report(loaded, total)
  }
  const bytes = new Uint8Array(loaded)
  let at = 0
  for (const c of chunks) { bytes.set(c, at); at += c.length }
  return bytes
}

// Progress over several downloads, posted at most ten times a second.
function progress(engine, parts) {
  const loaded = new Array(parts).fill(0), total = new Array(parts).fill(0)
  let last = 0
  const post = () => postMessage({
    type: 'status', engine, phase: 'downloading',
    loaded: loaded.reduce((a, b) => a + b, 0),
    total: total.every((t) => t > 0) ? total.reduce((a, b) => a + b, 0) : 0,
  })
  post()
  return (i) => (l, t) => {
    loaded[i] = l
    total[i] = t
    const now = performance.now()
    if (now - last >= 100) { last = now; post() }
  }
}

function fetchRuntime(report) {
  if (!runtime) {
    runtime = fetchBytes(new URL(wasm, self.location.href), __DOWNLOAD_SIZES__.runtime, report).then((bytes) => { ort.env.wasm.wasmBinary = bytes })
    runtime.catch(() => { runtime = null })
  }
  return runtime
}

async function createSession(bytes) {
  const opts = { graphOptimizationLevel: 'all' }
  if (backend !== 'wasm' && 'gpu' in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter()
      if (adapter) {
        const session = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ['webgpu'] })
        backend = 'webgpu'
        return session
      }
    } catch {
      // fall through to the CPU
    }
  }
  backend = 'wasm'
  return ort.InferenceSession.create(bytes, { ...opts, executionProviders: ['wasm'] })
}

function evaluator(session) {
  return async (pieces, ep, globals, count) => {
    const out = await session.run({
      pieces: new ort.Tensor('float32', pieces.subarray(0, count * 64 * NUM_PIECE_CODES), [count, 64, NUM_PIECE_CODES]),
      ep: new ort.Tensor('float32', ep.subarray(0, count * 64), [count, 64]),
      globals: new ort.Tensor('float32', globals.subarray(0, count * 5), [count, 5]),
    })
    return { policy: out.policy.data, value: out.value.data }
  }
}

function load(name) {
  if (!NAMES[name]) return Promise.reject(new Error(`There is no engine called ${name}.`))
  if (!engines.has(name)) {
    const status = (phase, extra) => postMessage({ type: 'status', engine: name, phase, ...extra })
    const ready = (async () => {
      const report = progress(name, runtime ? 1 : 2)
      let bytes
      try {
        ;[bytes] = await Promise.all([
          fetchBytes(new URL(`models/${name}.onnx`, self.location.origin + import.meta.env.BASE_URL), __DOWNLOAD_SIZES__[name], report(0)),
          fetchRuntime(report(1)),
        ])
      } catch (e) {
        throw new Error(`Couldn't download ${NAMES[name]}: ${e.message}.`)
      }
      status('starting')
      const searcher = new MCTS(evaluator(await createSession(bytes)))
      await searcher.search(new Position(), { nodes: 64 }) // compiles the GPU kernels
      status('ready', { backend })
      return searcher
    })()
    ready.catch((e) => {
      engines.delete(name) // let a later request retry
      status('error', { message: e?.message || String(e) })
    })
    engines.set(name, ready)
  }
  return engines.get(name)
}

const winprobToCp = (wp) => {
  const p = Math.min(Math.max(wp, 1e-4), 1 - 1e-4)
  return Math.round(-Math.log(1 / p - 1) / WP_K)
}
const round = (x, digits) => Math.round(x * 10 ** digits) / 10 ** digits

async function move(name, moves, movetime) {
  if (!Array.isArray(moves) || moves.length > MAX_PLIES) throw new Error('That game is too long.')
  const pos = new Position(moves)
  if (pos.legalMoves().length === 0 || pos.halfmoves >= 100 || pos.insufficientMaterial() || pos.isRepetition(3)) {
    throw new Error('The game is already over.')
  }
  const searcher = await load(name)
  const time = Math.min(Math.max(Number(movetime) || 1, MIN_MOVETIME), MAX_MOVETIME)
  const r = await searcher.search(pos, { movetime: time })

  // The search reports values for the side to move; the page shows White's view.
  const mover = (r.q + 1) / 2
  const white = pos.turn === 'w' ? mover : 1 - mover
  const total = r.visits.reduce((a, b) => a + b, 0) || 1
  const order = r.moves.map((_, i) => i).sort((a, b) => r.visits[b] - r.visits[a]).slice(0, 5)
  return {
    move: pos.uci(r.move),
    san: pos.sanLine([r.move])[0],
    white_score: round(white, 4),
    white_cp: winprobToCp(white),
    pv: pos.sanLine(r.pv.slice(0, 10)),
    top: order.map((i) => ({
      san: pos.sanLine([r.moves[i]])[0],
      uci: pos.uci(r.moves[i]),
      share: round(r.visits[i] / total, 3),
      score: round((r.childQ[i] + 1) / 2, 3), // for the engine
    })),
    sims: r.nodes,
    seconds: round(r.elapsed, 3),
    backend,
  }
}

// One job at a time: the engines share the GPU or CPU.
let queue = Promise.resolve()
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      if (data.type === 'load') {
        await load(data.engine)
        postMessage({ id: data.id, type: 'loaded', engine: data.engine, backend })
      } else if (data.type === 'move') {
        postMessage({ id: data.id, type: 'result', result: await move(data.engine, data.moves, data.movetime) })
      }
    } catch (e) {
      postMessage({ id: data.id, type: 'error', message: e?.message || String(e) })
    }
  })
}
