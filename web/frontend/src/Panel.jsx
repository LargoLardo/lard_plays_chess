import { useEffect, useRef } from 'react'
import Glyph from './Glyph.jsx'
import Icon from './Icon.jsx'
import { deviceName, ENGINES, THINKING_TIMES } from './engines.js'

function Segmented({ label, value, options, onChange }) {
  return (
    <div className="field">
      <span className="field-label">{label}</span>
      <div className="segmented" role="radiogroup" aria-label={label}>
        {options.map((option) => (
          <button key={option.value} role="radio" aria-checked={value === option.value}
            className={value === option.value ? 'on' : ''} onClick={() => onChange(option.value)}>
            {option.label}
          </button>
        ))}
      </div>
    </div>
  )
}

// What the setup panel says about the chosen network, which runs in this browser.
function deviceNote(engine, status) {
  switch (status.phase) {
    case 'ready':
      return `${engine.name} is loaded and thinks on your ${deviceName(status.backend)}.`
    case 'downloading':
      return `Downloading ${engine.name}${status.total ? `: ${Math.floor((100 * status.loaded) / status.total)}%.` : '…'} It runs on your device, so this only happens once.`
    case 'starting':
      return `Starting ${engine.name} on your device…`
    case 'error':
      return `${engine.name} couldn't start. ${status.message || ''} You can still press Play to try again.`
    default:
      return `${engine.name} runs on your device: a ${engine.download} download the first time, then it thinks on your GPU, or your CPU if the browser has no WebGPU.`
  }
}

export function Setup({ settings, setSettings, onStart, status }) {
  const set = (key) => (value) => setSettings((current) => ({ ...current, [key]: value }))
  const chosen = ENGINES.find((engine) => engine.id === settings.engine) || ENGINES[0]
  return (
    <div className="panel-body setup">
      <div className="intro">
        <h1>Play the networks</h1>
        <p>Three transformer engines from one experiment: can a small network that loops over its own layers play like a big one?</p>
      </div>

      <div className="field">
        <span className="field-label">Opponent</span>
        <div className="engines" role="radiogroup" aria-label="Opponent">
          {ENGINES.map((engine) => (
            <button key={engine.id} role="radio" aria-checked={settings.engine === engine.id}
              className={`engine-card ${settings.engine === engine.id ? 'on' : ''}`}
              onClick={() => set('engine')(engine.id)}>
              <Glyph blocks={engine.blocks} loops={engine.loops} />
              <div className="engine-text">
                <div className="engine-head">
                  <strong>{engine.name}</strong>
                  <span className={`elo ${engine.id === 'small' ? 'elo-top' : ''}`}>{engine.elo}</span>
                </div>
                <span className="engine-shape">{engine.shape} · {engine.weights} weights</span>
                {settings.engine === engine.id && (
                  <>
                    <p>{engine.blurb}</p>
                    {engine.lichess && <span className="badge">Plays on Lichess as {engine.lichess}</span>}
                  </>
                )}
              </div>
            </button>
          ))}
        </div>
        <span className="field-note">Elo against Small at 0.2 s per move, over 400 games.</span>
      </div>

      <Segmented label="Thinking time" value={settings.movetime} onChange={set('movetime')}
        options={THINKING_TIMES.map((t) => ({ value: t, label: `${t} s` }))} />

      <Segmented label="Play as" value={settings.color} onChange={set('color')}
        options={[{ value: 'w', label: 'White' }, { value: 'random', label: 'Random' }, { value: 'b', label: 'Black' }]} />

      <button className="primary" onClick={onStart}>Play</button>
      <p className="field-note center">{deviceNote(chosen, status)}</p>
    </div>
  )
}

function formatEval(analysis, player) {
  if (!analysis) return { text: '—', you: null }
  const pawns = Math.abs(analysis.white_cp / 100)
  const text = `${analysis.white_cp >= 0 ? '+' : '−'}${pawns.toFixed(pawns >= 10 ? 1 : 2)}`
  const you = player === 'w' ? analysis.white_score : 1 - analysis.white_score
  return { text, you }
}

function EngineView({ analysis, player, show, onToggle, engine }) {
  const { text, you } = formatEval(analysis, player)
  return (
    <section className="card view">
      <header>
        <h2>{engine.name}'s view</h2>
        <button className="ghost small" onClick={onToggle} aria-pressed={!show}>
          <Icon name={show ? 'eyeOff' : 'eye'} size={16} /> {show ? 'Hide' : 'Show'}
        </button>
      </header>
      {show && !analysis ? (
        <p className="cap view-hidden">Its evaluation, expected line and the moves it weighed show up after its first move.</p>
      ) : show ? (
        <div className="view-body">
          <div className="view-numbers">
            <div>
              <span className="num">{text}</span>
              <span className="cap">evaluation (White)</span>
            </div>
            <div>
              <span className="num">{you == null ? '—' : `${Math.round(you * 100)}%`}</span>
              <span className="cap">your expected score</span>
            </div>
          </div>
          <div className="meter" aria-hidden="true">
            <div style={{ width: `${(you ?? 0.5) * 100}%` }} />
          </div>
          <div className="line">
            <span className="cap">Expected line</span>
            <p className="mono">{analysis?.pv?.length ? analysis.pv.join(' ') : 'Waiting for its first move.'}</p>
          </div>
          {analysis?.top?.length > 0 && (
            <div className="considered">
              <span className="cap">Moves it considered</span>
              <ul>
                {analysis.top.map((move) => (
                  <li key={move.uci}>
                    <span className="mono">{move.san}</span>
                    <span className="share"><i style={{ width: `${Math.max(move.share * 100, 1.5)}%` }} /></span>
                    <span className="mono pct">{Math.round(move.share * 100)}%</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {analysis && (
            <span className="cap">
              {analysis.sims.toLocaleString()} positions searched in {analysis.seconds.toFixed(1)} s
              {analysis.backend && ` on your ${deviceName(analysis.backend)}`}
            </span>
          )}
        </div>
      ) : (
        <p className="cap view-hidden">Hidden, so it won't give anything away.</p>
      )}
    </section>
  )
}

function MoveList({ plies, cursor, onJump }) {
  const listRef = useRef(null)
  useEffect(() => {
    const active = listRef.current?.querySelector('.current')
    if (active) active.scrollIntoView({ block: 'nearest' })
    else if (listRef.current) listRef.current.scrollTop = 0
  }, [cursor, plies.length])

  const rows = []
  for (let i = 0; i < plies.length; i += 2) rows.push(i)
  return (
    <ol className="moves" ref={listRef}>
      {rows.length === 0 && <li className="moves-empty">No moves yet.</li>}
      {rows.map((i) => (
        <li key={i}>
          <span className="moves-n">{i / 2 + 1}.</span>
          {[i, i + 1].map((ply) => plies[ply] && (
            <button key={ply} className={`mono ${ply === cursor ? 'current' : ''}`} onClick={() => onJump(ply)}>
              {plies[ply].san}
            </button>
          ))}
        </li>
      ))}
    </ol>
  )
}

export function InGame({
  game, engine, cursor, analysis, showEval, onToggleEval, onJump, onNew, onTakeback, onResign, onCopy, copied,
  canTakeback, over, status, error, onRetry,
}) {
  const last = game.plies.length - 1
  return (
    <div className="panel-body ingame">
      <section className="card opponent">
        <Glyph blocks={engine.blocks} loops={engine.loops} />
        <div>
          <strong>{engine.name}</strong>
          <span className="cap">{engine.code} · {game.movetime} s per move</span>
        </div>
        <button className="ghost small" onClick={onNew}><Icon name="plus" size={16} /> New game</button>
      </section>

      {status && (
        <div className={`status ${status.tone}`} role="status">
          <span className="dot" /> {status.text}
        </div>
      )}

      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button className="ghost small" onClick={onRetry}><Icon name="retry" size={16} /> Try again</button>
        </div>
      )}

      <EngineView analysis={analysis} player={game.player} show={showEval} onToggle={onToggleEval} engine={engine} />

      <section className="card moves-card">
        <header>
          <h2>Moves</h2>
          <div className="nav">
            <button className="icon-btn" onClick={() => onJump(-1)} disabled={cursor < 0} aria-label="First"><Icon name="first" /></button>
            <button className="icon-btn" onClick={() => onJump(cursor - 1)} disabled={cursor < 0} aria-label="Back"><Icon name="prev" /></button>
            <button className="icon-btn" onClick={() => onJump(cursor + 1)} disabled={cursor >= last} aria-label="Forward"><Icon name="next" /></button>
            <button className="icon-btn" onClick={() => onJump(last)} disabled={cursor >= last} aria-label="Last"><Icon name="last" /></button>
          </div>
        </header>
        <MoveList plies={game.plies} cursor={cursor} onJump={onJump} />
      </section>

      <div className="actions">
        <button className="ghost" onClick={onTakeback} disabled={!canTakeback}><Icon name="undo" size={16} /> Takeback</button>
        <button className="ghost" onClick={onResign} disabled={over}><Icon name="flag" size={16} /> Resign</button>
        <button className="ghost" onClick={onCopy} disabled={game.plies.length === 0}><Icon name="copy" size={16} /> {copied ? 'Copied' : 'Copy PGN'}</button>
      </div>
    </div>
  )
}
