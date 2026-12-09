// Batched PUCT search: a port of neurochess/mcts.py with the settings the
// website's server used (SearchConfig(batch_size=32), no deep evaluations).
// Values are in [-1, 1]; W on a node sums values for the player choosing the move.
import { NUM_PIECE_CODES, POLICY_SIZE } from './position.js'

export const CONFIG = {
  batchSize: 32,
  cpuctInit: 1.75,
  cpuctBase: 38739,
  cpuctFactor: 3.9,
  fpuReduction: 0.33,
  fpuReductionRoot: 0.1,
  policyTemperature: 1.2,
  maxCollisions: 16,
  cacheSize: 400_000,
  smartPruning: true,
}

class Node {
  constructor() {
    this.moves = null // null until expanded
    this.P = this.N = this.W = this.VL = this.children = null
    this.v = 0 // network value for the side to move here
    this.terminal = null // exact value for the side to move here
    this.pending = null
  }

  expand(moves, priors, v) {
    const n = moves.length
    this.moves = moves
    this.P = priors
    this.N = new Int32Array(n)
    this.W = new Float32Array(n) // float32, as in the Python search
    this.VL = new Int32Array(n)
    this.children = new Array(n).fill(null)
    this.v = v
    this.pending = null
  }

  visits() {
    let s = 0
    for (let i = 0; i < this.N.length; i++) s += this.N[i]
    return s
  }

  q() {
    let w = 0
    for (let i = 0; i < this.W.length; i++) w += this.W[i]
    return (this.v + w) / (1 + this.visits())
  }
}

function softmax(logits, offset, idx, temperature) {
  const out = new Float32Array(idx.length)
  let max = -Infinity
  for (let i = 0; i < idx.length; i++) max = Math.max(max, logits[offset + idx[i]])
  let sum = 0
  for (let i = 0; i < idx.length; i++) {
    out[i] = Math.exp((logits[offset + idx[i]] - max) / temperature)
    sum += out[i]
  }
  for (let i = 0; i < idx.length; i++) out[i] /= sum
  return out
}

export class MCTS {
  // evaluate(pieces, ep, globals, count) -> Promise<{ policy: Float32Array, value: Float32Array }>
  constructor(evaluate, cfg = CONFIG) {
    this.evaluate = evaluate
    this.cfg = cfg
    this.cache = new Map()
    this.root = null
    const b = cfg.batchSize
    this.buf = {
      pieces: new Float32Array(b * 64 * NUM_PIECE_CODES),
      ep: new Float32Array(b * 64),
      globals: new Float32Array(b * 5),
    }
  }

  cachePut(key, priors, v) {
    if (this.cache.size >= this.cfg.cacheSize) this.cache.clear()
    this.cache.set(key, { priors, v })
  }

  indices(pos, moves) {
    const idx = new Int32Array(moves.length)
    for (let i = 0; i < moves.length; i++) idx[i] = pos.moveIndex(moves[i])
    return idx
  }

  async newRoot(pos) {
    const node = new Node()
    const moves = pos.legalMoves()
    let hit = this.cache.get(pos.key)
    if (!hit) {
      pos.features(this.buf.pieces, this.buf.ep, this.buf.globals, 0)
      const { policy, value } = await this.evaluate(this.buf.pieces, this.buf.ep, this.buf.globals, 1)
      hit = { priors: softmax(policy, 0, this.indices(pos, moves), this.cfg.policyTemperature), v: value[0] }
      this.cachePut(pos.key, hit.priors, hit.v)
    }
    node.expand(moves, hit.priors, hit.v)
    this.root = node
  }

  select(node, isRoot) {
    const cfg = this.cfg
    const len = node.P.length
    let total = 0, visitedP = 0
    for (let i = 0; i < len; i++) {
      const n = node.N[i] + node.VL[i]
      total += n
      if (n > 0) visitedP += node.P[i]
    }
    const c = cfg.cpuctInit + cfg.cpuctFactor * Math.log((total + cfg.cpuctBase) / cfg.cpuctBase)
    const fpu = node.q() - (isRoot ? cfg.fpuReductionRoot : cfg.fpuReduction) * Math.sqrt(visitedP)
    const sqrtTotal = total > 0 ? Math.sqrt(total) : 1
    let best = 0, bestScore = -Infinity
    for (let i = 0; i < len; i++) {
      const n = node.N[i] + node.VL[i]
      const q = n > 0 ? (node.W[i] - node.VL[i]) / n : fpu
      const score = q + (c * node.P[i] * sqrtTotal) / (1 + n)
      if (score > bestScore) { bestScore = score; best = i }
    }
    return best
  }

  // Walk from the root to a leaf, making the moves on pos.
  descend(pos) {
    let node = this.root
    const path = []
    for (;;) {
      const i = this.select(node, path.length === 0)
      path.push([node, i])
      pos.push(node.moves[i])
      let child = node.children[i]
      if (child === null) {
        child = node.children[i] = new Node()
        const moves = pos.legalMoves()
        if (moves.length === 0) {
          child.terminal = pos.inCheck() ? -1 : 0
          return { path, leaf: child, status: 'terminal' }
        }
        if (pos.halfmoves >= 100 || pos.insufficientMaterial()
            || (pos.halfmoves >= 4 && pos.isRepetition(2))) {
          // A single repetition inside the search already counts as a draw.
          child.terminal = 0
          return { path, leaf: child, status: 'terminal' }
        }
        const hit = this.cache.get(pos.key)
        if (hit) {
          child.expand(moves, hit.priors, hit.v)
          return { path, leaf: child, status: 'cached' }
        }
        child.pending = moves
        return { path, leaf: child, status: 'new' }
      }
      if (child.terminal !== null) return { path, leaf: child, status: 'terminal' }
      if (child.moves === null) return { path, leaf: child, status: 'collision' }
      node = child
    }
  }

  static backup(path, v, removeVirtualLoss) {
    for (let j = path.length - 1; j >= 0; j--) {
      const [node, i] = path[j]
      v = -v
      node.N[i] += 1
      node.W[i] += v
      if (removeVirtualLoss) node.VL[i] -= 1
    }
  }

  async runBatch(pos, budget) {
    const cfg = this.cfg
    const leaves = [], collisions = []
    let done = 0
    const target = Math.min(cfg.batchSize, budget)
    while (done + leaves.length < target && collisions.length < cfg.maxCollisions) {
      const { path, leaf, status } = this.descend(pos)
      if (status === 'new') {
        pos.features(this.buf.pieces, this.buf.ep, this.buf.globals, leaves.length)
        leaves.push({ path, leaf, key: pos.key, idx: this.indices(pos, leaf.pending) })
        for (const [node, i] of path) node.VL[i] += 1
      } else if (status === 'collision') {
        collisions.push(path)
        for (const [node, i] of path) node.VL[i] += 1
      } else {
        MCTS.backup(path, status === 'terminal' ? leaf.terminal : leaf.v, false)
        done += 1
      }
      for (let k = 0; k < path.length; k++) pos.pop()
    }
    for (const path of collisions) for (const [node, i] of path) node.VL[i] -= 1

    if (leaves.length) {
      const { policy, value } = await this.evaluate(this.buf.pieces, this.buf.ep, this.buf.globals, leaves.length)
      leaves.forEach(({ path, leaf, key, idx }, j) => {
        const priors = softmax(policy, j * POLICY_SIZE, idx, cfg.policyTemperature)
        const v = value[j]
        this.cachePut(key, priors, v)
        leaf.expand(leaf.pending, priors, v)
        MCTS.backup(path, v, true)
      })
      done += leaves.length
    }
    return done
  }

  // Search pos (left as it was on return). Stops after `nodes` new simulations or
  // `movetime` seconds, whichever comes first.
  async search(pos, { nodes = null, movetime = null } = {}) {
    const cfg = this.cfg
    const t0 = performance.now()
    await this.newRoot(pos)
    const root = this.root
    if (!root.moves.length) throw new Error('no legal moves in this position')

    let done = 0
    const forced = root.moves.length === 1
    while (!forced) {
      const elapsed = (performance.now() - t0) / 1000
      if (movetime !== null && elapsed >= movetime) break
      const budget = nodes === null ? cfg.batchSize : nodes - done
      if (budget <= 0) break
      const ran = await this.runBatch(pos, budget)
      if (ran === 0) break // tree fully resolved
      done += ran

      if (cfg.smartPruning && done >= 4 * cfg.batchSize) {
        let remaining = nodes === null ? null : nodes - done
        if (movetime !== null) {
          const e = (performance.now() - t0) / 1000
          const byTime = Math.floor((done / Math.max(e, 1e-6)) * Math.max(movetime - e, 0))
          remaining = remaining === null ? byTime : Math.min(remaining, byTime)
        }
        if (remaining !== null && root.N.length > 1) {
          let a = -1, b = -1 // the two largest visit counts
          for (const n of root.N) {
            if (n > a) { b = a; a = n } else if (n > b) b = n
          }
          if (a - b > remaining) break
        }
      }
    }
    return this.result(done, t0)
  }

  static bestIndex(node) {
    // A move that mates on the spot beats any visit count.
    for (let i = 0; i < node.children.length; i++) {
      if (node.children[i] !== null && node.children[i].terminal === -1) return i
    }
    let best = 0
    if (node.visits() === 0) {
      for (let i = 1; i < node.P.length; i++) if (node.P[i] > node.P[best]) best = i
      return best
    }
    let bestScore = -Infinity
    for (let i = 0; i < node.N.length; i++) {
      const q = node.N[i] > 0 ? node.W[i] / node.N[i] : -1
      const score = node.N[i] + 1e-3 * q
      if (score > bestScore) { bestScore = score; best = i }
    }
    return best
  }

  result(done, t0) {
    const root = this.root
    const rootQ = root.q()
    const childQ = Array.from(root.N, (n, i) => (n > 0 ? root.W[i] / n : rootQ))
    const best = MCTS.bestIndex(root)
    const pv = [root.moves[best]]
    let node = root.children[best]
    while (node !== null && node.moves && node.visits() > 0) {
      const i = MCTS.bestIndex(node)
      pv.push(node.moves[i])
      node = node.children[i]
    }
    return {
      move: root.moves[best],
      q: root.N[best] > 0 ? childQ[best] : rootQ,
      nodes: done,
      elapsed: (performance.now() - t0) / 1000,
      pv,
      moves: root.moves,
      visits: Array.from(root.N),
      childQ,
    }
  }
}
