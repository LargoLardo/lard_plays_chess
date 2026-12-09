// A chess position for the search, on top of chess.js. The search makes and
// takes back moves millions of times, so this uses chess.js's internal move
// functions (pinned to chess.js 1.4.0 in package.json); everything that touches
// them is in this file.
//
// Squares follow python-chess (a1 = 0, h8 = 63) so the encoding matches
// neurochess/encoding.py exactly.
import { Chess } from 'chess.js'

export const NUM_PIECE_CODES = 13
export const POLICY_SIZE = 64 * 64 + 8 * 8 * 3
const CODE = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 }
const UNDER = { n: 0, b: 1, r: 2 }
const KSIDE = 32 // chess.js BITS.KSIDE_CASTLE
const QSIDE = 64 // chess.js BITS.QSIDE_CASTLE

// chess.js uses 0x88 squares: a8 = 0, h1 = 119.
export const sq64 = (x) => (7 - (x >> 4)) * 8 + (x & 7)
const FILES = 'abcdefgh'
const name = (x) => FILES[x & 7] + (8 - (x >> 4))

export class Position {
  constructor(ucis = []) {
    this.chess = new Chess()
    this.hashes = [this.chess._hash]
    for (const uci of ucis) {
      const move = this.legalMoves().find((m) => this.uci(m) === uci)
      if (!move) throw new Error(`illegal move ${uci} after ${this.hashes.length - 1} plies`)
      this.push(move)
    }
  }

  get turn() { return this.chess._turn }
  get halfmoves() { return this.chess._halfMoves }
  get key() { return this.chess._hash }

  legalMoves() { return this.chess._moves({ legal: true }) }
  push(move) { this.chess._makeMove(move); this.hashes.push(this.chess._hash) }
  pop() { this.chess._undoMove(); this.hashes.pop() }
  inCheck() { return this.chess._isKingAttacked(this.chess._turn) }
  insufficientMaterial() { return this.chess.isInsufficientMaterial() }

  // python-chess is_repetition(count): the position has occurred count times.
  // Positions can only repeat since the last capture or pawn move.
  isRepetition(count) {
    const h = this.hashes, last = h.length - 1
    let seen = 1
    for (let i = last - 2; i >= 0 && i >= last - this.chess._halfMoves; i -= 2) {
      if (h[i] === h[last] && ++seen >= count) return true
    }
    return false
  }

  uci(move) { return name(move.from) + name(move.to) + (move.promotion || '') }

  // neurochess.encoding.move_to_index
  moveIndex(move) {
    let f = sq64(move.from), t = sq64(move.to)
    if (this.chess._turn === 'b') { f ^= 56; t ^= 56 }
    const p = move.promotion
    if (p && p !== 'q') return 4096 + ((f & 7) * 8 + (t & 7)) * 3 + UNDER[p]
    return f * 64 + t
  }

  // neurochess.encoding.encode_board, written straight into the network's float
  // inputs (scripts/export_onnx.py): pieces [64, 13] one-hot, ep [64], globals [5].
  features(pieces, ep, globals, i) {
    const c = this.chess, us = c._turn, flip = us === 'w' ? 0 : 56
    const pOff = i * 64 * NUM_PIECE_CODES
    pieces.fill(0, pOff, pOff + 64 * NUM_PIECE_CODES)
    ep.fill(0, i * 64, i * 64 + 64)
    for (let x = 0; x < 128; x++) {
      if (x & 0x88) { x += 7; continue }
      const piece = c._board[x]
      const code = piece ? CODE[piece.type] + (piece.color === us ? 0 : 6) : 0
      pieces[pOff + (sq64(x) ^ flip) * NUM_PIECE_CODES + code] = 1
    }
    // En passant only counts when one of our pawns attacks the square.
    const e = c._epSquare
    if (e >= 0) {
      const from = us === 'w' ? e + 16 : e - 16
      for (const s of [from - 1, from + 1]) {
        const piece = !(s & 0x88) ? c._board[s] : null
        if (piece && piece.type === 'p' && piece.color === us) { ep[i * 64 + (sq64(e) ^ flip)] = 1; break }
      }
    }
    const them = us === 'w' ? 'b' : 'w'
    const g = i * 5
    globals[g] = c._castling[us] & KSIDE ? 1 : 0
    globals[g + 1] = c._castling[us] & QSIDE ? 1 : 0
    globals[g + 2] = c._castling[them] & KSIDE ? 1 : 0
    globals[g + 3] = c._castling[them] & QSIDE ? 1 : 0
    globals[g + 4] = Math.min(Math.min(c._halfMoves, 255) / 100, 1)
  }

  // Standard algebraic notation for a line of moves from here, using the public API.
  sanLine(moves) {
    const copy = new Chess(this.chess.fen())
    const out = []
    for (const m of moves) {
      try {
        out.push(copy.move({ from: name(m.from), to: name(m.to), promotion: m.promotion }).san)
      } catch { break }
    }
    return out
  }
}
