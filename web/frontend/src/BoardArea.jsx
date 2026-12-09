import { Chessboard, defaultPieces } from 'react-chessboard'
import Glyph from './Glyph.jsx'

export function PieceIcon({ code, size = 18 }) {
  return <span className="piece-icon" style={{ width: size, height: size }}>{defaultPieces[code]()}</span>
}

function Taken({ types, color, lead }) {
  // `types` are the opponent's pieces this side has taken.
  const theirs = color === 'w' ? 'b' : 'w'
  return (
    <div className="taken" aria-label="captured pieces">
      {types.map((type, i) => (
        <span key={i} className={i > 0 && types[i - 1] !== type ? 'taken-gap' : undefined}>
          <PieceIcon code={theirs + type.toUpperCase()} size={17} />
        </span>
      ))}
      {lead > 0 && <b>+{lead}</b>}
    </div>
  )
}

function Strip({ engine, isEngine, color, active, thinking, elapsed, taken, lead }) {
  return (
    <div className={`strip ${active ? 'active' : ''}`}>
      <div className={`avatar ${isEngine ? 'avatar-engine' : 'avatar-you'}`}>
        {isEngine ? <Glyph blocks={engine.blocks} loops={engine.loops} size={30} /> : <PieceIcon code={color + 'K'} size={24} />}
      </div>
      <div className="strip-text">
        <strong>{isEngine ? engine.name : 'You'}</strong>
        <span>{isEngine ? `${engine.code} · ${engine.weights} weights` : color === 'w' ? 'White' : 'Black'}</span>
      </div>
      <Taken types={taken} color={color} lead={lead} />
      {isEngine && thinking && (
        <div className="thinking" role="status">
          <i /><i /><i /> <span>{elapsed.toFixed(1)} s</span>
        </div>
      )}
    </div>
  )
}

export function EvalBar({ score, cp, orientation, hidden }) {
  const white = hidden ? 0.5 : Math.min(Math.max(score, 0.03), 0.97)
  const pawns = Math.min(Math.abs(cp) / 100, 9.9).toFixed(1)
  const label = Math.abs(cp) < 5 ? '0.0' : pawns
  return (
    <div className={`evalbar ${orientation === 'black' ? 'flipped' : ''} ${hidden ? 'hidden' : ''}`}
      aria-label={hidden ? 'evaluation hidden' : `White's expected score ${Math.round(score * 100)} percent`}>
      <div className="evalbar-white" style={{ height: `${white * 100}%` }} />
      {!hidden && <span className={`evalbar-label ${score >= 0.5 ? 'for-white' : 'for-black'}`}>{label}</span>}
    </div>
  )
}

const PROMOTIONS = ['q', 'r', 'b', 'n']

export default function BoardArea({
  engine, player, fen, orientation, squareStyles, canDrag, onDrop, onSquareClick, onPieceDrag,
  topProps, bottomProps, evalProps, promotion, onPromote, onCancelPromotion, overlay, waking,
}) {
  return (
    <div className="stage">
      <Strip engine={engine} {...topProps} />
      <div className="board-row">
        <EvalBar {...evalProps} orientation={orientation} />
        <div className="board-frame">
          <Chessboard options={{
            id: 'main',
            position: fen,
            boardOrientation: orientation,
            allowDragging: canDrag,
            canDragPiece: ({ piece }) => canDrag && piece.pieceType[0] === player,
            onPieceDrop: ({ sourceSquare, targetSquare }) => (targetSquare ? onDrop(sourceSquare, targetSquare) : false),
            onPieceDrag: ({ square }) => onPieceDrag(square),
            onSquareClick,
            squareStyles,
            animationDurationInMs: 160,
            lightSquareStyle: { backgroundColor: 'var(--sq-light)' },
            darkSquareStyle: { backgroundColor: 'var(--sq-dark)' },
            lightSquareNotationStyle: { color: 'var(--sq-dark)' },
            darkSquareNotationStyle: { color: 'var(--sq-light)' },
            alphaNotationStyle: { fontSize: '11px', fontWeight: 600, position: 'absolute', bottom: 2, right: 4, userSelect: 'none' },
            numericNotationStyle: { fontSize: '11px', fontWeight: 600, position: 'absolute', top: 3, left: 4, userSelect: 'none' },
            dropSquareStyle: { boxShadow: 'inset 0 0 0 3px var(--accent)' },
            boardStyle: { borderRadius: '10px' },
          }} />

          {promotion && (
            <div className="board-overlay" onClick={onCancelPromotion}>
              <div className="promo" role="dialog" aria-label="Promote to" onClick={(event) => event.stopPropagation()}>
                <span>Promote to</span>
                <div>
                  {PROMOTIONS.map((type) => (
                    <button key={type} onClick={() => onPromote(type)} aria-label={type}>
                      <PieceIcon code={player + type.toUpperCase()} size={52} />
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {overlay}

          {waking && (
            <div className="waking" role="status">
              <span className="spinner" /> Waking the engine up. The first move can take up to half a minute.
            </div>
          )}
        </div>
      </div>
      <Strip engine={engine} {...bottomProps} />
    </div>
  )
}
