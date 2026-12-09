import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Chess } from 'chess.js'
import BoardArea from './BoardArea.jsx'
import Icon from './Icon.jsx'
import { InGame, Setup } from './Panel.jsx'
import { loadEngine, requestMove, useEngineStatus } from './engine/client.js'
import { deviceName, engineById } from './engines.js'
import { kingSquare, material, outcome, pgn, replay, uciToMove } from './chess.js'

const LICHESS_BOT = 'https://lichess.org/@/RecurrentLardo'
const NEUROCHESS = 'https://github.com/evanzyang91/neurochess'

// Browser storage is a convenience only: every read and write may fail.
function stored(key, fallback) {
  try {
    const value = localStorage.getItem(key)
    return value == null ? fallback : JSON.parse(value)
  } catch {
    return fallback
  }
}
function store(key, value) {
  try {
    if (value == null) localStorage.removeItem(key)
    else localStorage.setItem(key, JSON.stringify(value))
  } catch { /* private window or blocked storage */ }
}

function initialTheme() {
  const set = document.documentElement.dataset.theme
  if (set === 'light' || set === 'dark') return set
  return window.matchMedia?.('(prefers-color-scheme: light)').matches ? 'light' : 'dark'
}

// A game saved by an earlier visit, if it still replays cleanly.
function restoreGame() {
  const game = stored('game', null)
  try {
    replay(game.plies)
    return game
  } catch {
    return null
  }
}

const DEFAULT_SETTINGS = { engine: 'rec2', movetime: 1, color: 'w' }

// The top bar's summary of the current network's state.
function enginePill(status) {
  switch (status.phase) {
    case 'downloading':
      return { tone: 'checking', text: status.total ? `Downloading ${Math.floor((100 * status.loaded) / status.total)}%` : 'Downloading' }
    case 'starting':
      return { tone: 'checking', text: 'Starting up' }
    case 'ready':
      return { tone: 'ready', text: `On your ${deviceName(status.backend)}` }
    case 'error':
      return { tone: 'offline', text: 'Engine failed' }
    default:
      return { tone: 'idle', text: 'Runs on your device' }
  }
}

function resultText(over, player, engine) {
  if (!over) return null
  if (over.winner == null) return { title: 'Draw', detail: `By ${over.reason}.`, tone: 'draw' }
  const youWon = over.winner === player
  const detail = over.reason === 'resignation' ? (youWon ? `${engine.name} resigned.` : 'You resigned.') : `By ${over.reason}.`
  return youWon
    ? { title: 'You won', detail, tone: 'win' }
    : { title: `${engine.name} won`, detail, tone: 'loss' }
}

export default function App() {
  const [theme, setTheme] = useState(initialTheme)
  const [settings, setSettings] = useState(() => ({ ...DEFAULT_SETTINGS, ...stored('settings', {}) }))
  const [game, setGame] = useState(restoreGame)
  const [viewPly, setViewPly] = useState(null) // null follows the live position
  const [thinking, setThinking] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState(null)
  const statuses = useEngineStatus()
  const [selected, setSelected] = useState(null)
  const [promotion, setPromotion] = useState(null)
  const [showEval, setShowEval] = useState(() => stored('showEval', true))
  const [overlayHidden, setOverlayHidden] = useState(false)
  const [copied, setCopied] = useState(false)
  const requestRef = useRef(0)
  const pendingRef = useRef(null)

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('theme', theme) } catch { /* ignore */ }
    const meta = document.querySelector('meta[name="theme-color"]')
    if (meta) meta.content = theme === 'dark' ? '#111214' : '#f4f1ea'
  }, [theme])
  useEffect(() => store('settings', settings), [settings])
  useEffect(() => store('showEval', showEval), [showEval])
  useEffect(() => store('game', game), [game])

  // The networks run in this browser. Fetch the one the visitor will most likely
  // play as soon as the page opens, so its first move doesn't wait for the download.
  useEffect(() => { loadEngine(engineById(game ? game.engine : settings.engine).id) }, [])

  const engine = engineById(game ? game.engine : settings.engine)
  const engineStatus = statuses[engine.id] || { phase: 'idle' }
  const player = game ? game.player : settings.color === 'b' ? 'b' : 'w'
  const plies = game ? game.plies : []
  const last = plies.length - 1
  const cursor = viewPly == null ? last : Math.min(viewPly, last)
  const atLive = cursor === last

  const live = useMemo(() => (game ? replay(game.plies) : new Chess()), [game])
  const view = useMemo(() => (atLive ? live : replay(plies, cursor)), [atLive, live, plies, cursor])
  const over = game ? outcome(live, game.resigned) : null
  const isOver = Boolean(over)
  const result = resultText(over, player, engine)
  const yourTurn = Boolean(game) && !over && live.turn() === player
  const canPlay = yourTurn && atLive && !thinking
  const canMove = canPlay && !promotion

  // Ask the engine for its move whenever it is the engine's turn.
  const ask = useCallback(async (current) => {
    const token = ++requestRef.current
    setThinking(true)
    setError(null)
    try {
      const reply = await requestMove(current.engine, current.plies.map((p) => p.uci), current.movetime)
      if (token !== requestRef.current) return
      setGame((g) => {
        if (!g || g.id !== current.id || g.plies.length !== current.plies.length) return g
        const board = replay(g.plies)
        const move = board.move(uciToMove(reply.move))
        return { ...g, plies: [...g.plies, { uci: reply.move, san: move.san, by: 'engine', analysis: reply }] }
      })
    } catch (err) {
      if (token !== requestRef.current) return
      setError(err.message || 'The engine did not answer.')
    } finally {
      if (token === requestRef.current) {
        setThinking(false)
        pendingRef.current = null
      }
    }
  }, [])

  useEffect(() => {
    if (!game || isOver || error || live.turn() === game.player) return
    const key = `${game.id}:${game.plies.length}`
    if (pendingRef.current === key) return
    pendingRef.current = key
    ask(game)
  }, [game, isOver, error, live, ask])

  const cancelSearch = () => {
    requestRef.current++
    pendingRef.current = null
    setThinking(false)
  }

  // A clock for the "thinking" label.
  useEffect(() => {
    if (!thinking) return
    const start = performance.now()
    setElapsed(0)
    const timer = setInterval(() => setElapsed((performance.now() - start) / 1000), 100)
    return () => clearInterval(timer)
  }, [thinking])

  const startGame = (overrides = {}) => {
    const next = { ...settings, ...overrides }
    const color = next.color === 'random' ? (Math.random() < 0.5 ? 'w' : 'b') : next.color
    cancelSearch()
    setError(null)
    setSelected(null)
    setPromotion(null)
    setViewPly(null)
    setOverlayHidden(false)
    setGame({ id: Date.now(), engine: next.engine, movetime: next.movetime, player: color, plies: [], resigned: null })
  }

  const leaveGame = () => {
    cancelSearch()
    setError(null)
    setSelected(null)
    setPromotion(null)
    setViewPly(null)
    setGame(null)
  }

  const play = (from, to, promo) => {
    if (!canPlay) return false
    const options = live.moves({ square: from, verbose: true }).filter((m) => m.to === to)
    if (options.length === 0) return false
    if (options.some((m) => m.promotion) && !promo) {
      setPromotion({ from, to })
      setSelected(null)
      return false
    }
    const board = new Chess(live.fen())
    const move = board.move({ from, to, ...(promo && { promotion: promo }) })
    setGame((g) => ({ ...g, plies: [...g.plies, { uci: from + to + (promo || ''), san: move.san, by: 'you' }] }))
    setSelected(null)
    setViewPly(null)
    return true
  }

  const targets = useMemo(() => {
    if (!selected || !canMove) return []
    return live.moves({ square: selected, verbose: true })
  }, [selected, canMove, live])

  const onSquareClick = ({ piece, square }) => {
    if (!canMove) return
    if (selected && targets.some((m) => m.to === square)) {
      play(selected, square)
      return
    }
    if (piece && piece.pieceType[0] === player && square !== selected) setSelected(square)
    else setSelected(null)
  }

  const takeback = () => {
    if (!game) return
    let k = game.plies.length
    while (k > 0 && game.plies[k - 1].by !== 'you') k--
    if (k === 0) return
    cancelSearch()
    setError(null)
    setSelected(null)
    setPromotion(null)
    setViewPly(null)
    setOverlayHidden(false)
    setGame((g) => ({ ...g, plies: g.plies.slice(0, k - 1), resigned: null }))
  }
  const canTakeback = Boolean(game) && !game.resigned && game.plies.some((p) => p.by === 'you')

  const resign = () => {
    if (!game || over) return
    cancelSearch()
    setGame((g) => ({ ...g, resigned: g.player }))
    setOverlayHidden(false)
  }

  const jump = (ply) => {
    const target = Math.max(-1, Math.min(ply, last))
    setSelected(null)
    setViewPly(target >= last ? null : target)
  }

  useEffect(() => {
    const onKey = (event) => {
      if (event.target.closest?.('input, textarea')) return
      if (event.key === 'ArrowLeft') jump(cursor - 1)
      else if (event.key === 'ArrowRight') jump(cursor + 1)
      else if (event.key === 'ArrowUp') jump(-1)
      else if (event.key === 'ArrowDown') jump(last)
      else if (event.key === 'Escape') { setSelected(null); setPromotion(null) }
      else return
      event.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const copyPgn = async () => {
    const tag = over ? (over.winner == null ? '1/2-1/2' : over.winner === 'w' ? '1-0' : '0-1') : '*'
    const text = pgn(game.plies, game.player, `${engine.name} (${engine.code})`, tag)
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const area = document.createElement('textarea')
      area.value = text
      document.body.appendChild(area)
      area.select()
      try { document.execCommand('copy') } catch { /* nothing else to try */ }
      area.remove()
    }
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }

  // Square highlights: last move, selection, legal targets, and a king in check.
  const squareStyles = useMemo(() => {
    const layers = {}
    const add = (square, layer) => { (layers[square] ||= []).push(layer) }
    const shown = cursor >= 0 ? plies[cursor] : null
    if (shown) {
      add(shown.uci.slice(0, 2), 'linear-gradient(var(--hl-move), var(--hl-move))')
      add(shown.uci.slice(2, 4), 'linear-gradient(var(--hl-move), var(--hl-move))')
    }
    if (view.inCheck()) {
      const king = kingSquare(view, view.turn())
      if (king) add(king, 'radial-gradient(circle, var(--check) 0%, var(--check-fade) 45%, transparent 72%)')
    }
    if (selected) add(selected, 'linear-gradient(var(--hl-select), var(--hl-select))')
    for (const move of targets) {
      const capture = move.flags.includes('c') || move.flags.includes('e')
      add(move.to, capture
        ? 'radial-gradient(circle, transparent 58%, var(--target) 60%, var(--target) 74%, transparent 76%)'
        : 'radial-gradient(circle, var(--target) 0%, var(--target) 16%, transparent 18%)')
    }
    const styles = {}
    for (const [square, list] of Object.entries(layers)) {
      styles[square] = { background: list.reverse().join(', '), cursor: targets.some((m) => m.to === square) ? 'pointer' : undefined }
    }
    return styles
  }, [cursor, plies, view, selected, targets])

  // The engine's most recent opinion at or before the position on the board.
  const analysis = useMemo(() => {
    for (let i = cursor; i >= 0; i--) if (plies[i].analysis) return plies[i].analysis
    return null
  }, [cursor, plies])

  const { taken, lead } = material(view)
  const engineColor = player === 'w' ? 'b' : 'w'
  const sideToMove = live.turn()
  const strip = (isEngine) => {
    const color = isEngine ? engineColor : player
    return {
      isEngine,
      color,
      active: Boolean(game) && !over && sideToMove === color,
      thinking: isEngine && thinking,
      elapsed,
      taken: taken[color],
      lead: color === 'w' ? lead : -lead,
    }
  }

  // While the network for this game is still on its way, say so on the board.
  let notice = null
  if (thinking && engineStatus.phase === 'downloading') {
    const pct = engineStatus.total ? `: ${Math.floor((100 * engineStatus.loaded) / engineStatus.total)}%` : '…'
    notice = `Downloading ${engine.name}${pct}`
  } else if (thinking && engineStatus.phase === 'starting') {
    notice = `Starting ${engine.name} on your device…`
  }
  const pill = enginePill(engineStatus)

  let status
  if (!game) status = null
  else if (result) status = { tone: result.tone, text: `${result.title}. ${result.detail}` }
  else if (thinking && notice) status = { tone: 'busy', text: `Loading ${engine.name}…` }
  else if (thinking) status = { tone: 'busy', text: `${engine.name} is thinking…` }
  else if (error) status = null
  else if (!atLive) status = { tone: 'idle', text: `Looking at move ${Math.floor(cursor / 2) + 1}. Press → to go forward.` }
  else if (yourTurn) status = { tone: 'you', text: live.inCheck() ? 'Your move. You are in check.' : 'Your move.' }
  else status = { tone: 'busy', text: `${engine.name} to move.` }

  const overlay = result && !overlayHidden && (
    <div className="board-overlay soft">
      <div className={`result result-${result.tone}`} role="dialog" aria-label="Game over">
        <span className="result-kicker">Game over</span>
        <h2>{result.title}</h2>
        <p>{result.detail}</p>
        <div className="result-actions">
          <button className="primary" onClick={() => startGame({ engine: game.engine, movetime: game.movetime, color: game.player === 'w' ? 'b' : 'w' })}>
            Rematch
          </button>
          <button className="ghost" onClick={leaveGame}>New opponent</button>
        </div>
        <button className="link" onClick={() => setOverlayHidden(true)}>Look at the board</button>
      </div>
    </div>
  )


  return (
    <div className="app">
      <header className="topbar">
        <div className="wordmark">
          <img src="/favicon.svg" alt="" width="26" height="26" />
          <span>Recurrent<em>Lardo</em></span>
        </div>
        <div className="topbar-right">
          <span className={`pill pill-${pill.tone}`}
            title={`${engine.name} runs in your browser, on the GPU with WebGPU, or on the CPU otherwise.`}>
            <span className="dot" />
            {pill.text}
          </span>
          <button className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
          </button>
        </div>
      </header>

      <main className="layout">
        <BoardArea
          engine={engine}
          player={player}
          fen={view.fen()}
          orientation={player === 'w' ? 'white' : 'black'}
          squareStyles={squareStyles}
          canDrag={canMove}
          onDrop={(from, to) => play(from, to)}
          onPieceDrag={(square) => canMove && setSelected(square)}
          onSquareClick={onSquareClick}
          topProps={strip(true)}
          bottomProps={strip(false)}
          evalProps={{ score: analysis ? analysis.white_score : 0.5, cp: analysis ? analysis.white_cp : 0, hidden: !showEval || !game }}
          promotion={promotion}
          onPromote={(type) => { const { from, to } = promotion; setPromotion(null); play(from, to, type) }}
          onCancelPromotion={() => setPromotion(null)}
          overlay={overlay}
          notice={notice}
        />

        <aside className="panel">
          {game ? (
            <InGame
              game={game}
              engine={engine}
              cursor={cursor}
              analysis={analysis}
              showEval={showEval}
              onToggleEval={() => setShowEval(!showEval)}
              onJump={jump}
              onNew={leaveGame}
              onTakeback={takeback}
              onResign={resign}
              onCopy={copyPgn}
              copied={copied}
              canTakeback={canTakeback}
              over={isOver}
              status={status}
              error={error}
              onRetry={() => { pendingRef.current = null; setError(null) }}
            />
          ) : (
            <Setup settings={settings} setSettings={setSettings} onStart={() => startGame()} status={engineStatus} />
          )}
        </aside>
      </main>

      <footer className="footer">
        <span>
          Engine: <a href={NEUROCHESS} target="_blank" rel="noreferrer">neurochess</a> by Evan Yang.
          The looped network plays on Lichess as <a href={LICHESS_BOT} target="_blank" rel="noreferrer">RecurrentLardo</a>.
        </span>
      </footer>
    </div>
  )
}
