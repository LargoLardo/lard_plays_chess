import { Chess } from 'chess.js'

export const uciToMove = (uci) => ({
  from: uci.slice(0, 2),
  to: uci.slice(2, 4),
  ...(uci[4] && { promotion: uci[4] }),
})

// The position after plies[0..upto], replayed from the start so repetitions count.
export function replay(plies, upto = plies.length - 1) {
  const game = new Chess()
  for (let i = 0; i <= upto; i++) game.move(uciToMove(plies[i].uci))
  return game
}

export function outcome(game, resigned) {
  if (resigned) return { winner: resigned === 'w' ? 'b' : 'w', reason: 'resignation' }
  if (game.isCheckmate()) return { winner: game.turn() === 'w' ? 'b' : 'w', reason: 'checkmate' }
  if (game.isStalemate()) return { winner: null, reason: 'stalemate' }
  if (game.isInsufficientMaterial()) return { winner: null, reason: 'insufficient material' }
  if (game.isThreefoldRepetition()) return { winner: null, reason: 'threefold repetition' }
  if (game.isDrawByFiftyMoves()) return { winner: null, reason: 'the 50-move rule' }
  return null
}

const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9 }
const START = { p: 8, n: 2, b: 2, r: 2, q: 1 }

// Pieces each side has taken, and White's material lead in pawns.
export function material(game) {
  const left = { w: { p: 0, n: 0, b: 0, r: 0, q: 0 }, b: { p: 0, n: 0, b: 0, r: 0, q: 0 } }
  for (const row of game.board()) {
    for (const square of row) if (square && square.type !== 'k') left[square.color][square.type]++
  }
  const taken = { w: [], b: [] }
  for (const type of ['q', 'r', 'b', 'n', 'p']) {
    for (let i = left.b[type]; i < START[type]; i++) taken.w.push(type)
    for (let i = left.w[type]; i < START[type]; i++) taken.b.push(type)
  }
  const sum = (side) => Object.entries(left[side]).reduce((total, [type, n]) => total + VALUE[type] * n, 0)
  return { taken, lead: sum('w') - sum('b') }
}

export function kingSquare(game, color) {
  for (const row of game.board()) {
    for (const square of row) if (square && square.type === 'k' && square.color === color) return square.square
  }
  return null
}

export function pgn(plies, player, engineName, result) {
  const game = replay(plies)
  game.setHeader('Event', 'lard plays chess')
  game.setHeader('Site', typeof location === 'undefined' ? '' : location.origin)
  game.setHeader('Date', new Date().toISOString().slice(0, 10).replaceAll('-', '.'))
  game.setHeader('White', player === 'w' ? 'You' : engineName)
  game.setHeader('Black', player === 'b' ? 'You' : engineName)
  game.setHeader('Result', result)
  return game.pgn()
}
