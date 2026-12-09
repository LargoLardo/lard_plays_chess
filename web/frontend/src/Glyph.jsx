// A small picture of each network: its blocks, and the loop for the looped one.
export default function Glyph({ blocks, loops, size = 44 }) {
  const bars = []
  if (blocks > 2) {
    for (let i = 0; i < blocks; i++) {
      bars.push(<rect key={i} x="9" y={7.5 + i * 4.4} width="26" height="2.8" rx="1.4" />)
    }
  } else {
    bars.push(<rect key="a" x="9" y="13" width="22" height="8" rx="2.5" />)
    bars.push(<rect key="b" x="9" y="25" width="22" height="8" rx="2.5" />)
  }
  return (
    <svg className="glyph" width={size} height={size} viewBox="0 0 44 44" aria-hidden="true">
      <g className="glyph-blocks">{bars}</g>
      {loops > 1 && (
        <g className="glyph-loop">
          <path d="M31 29.5 C40 29.5 40 16.5 31 16.5" fill="none" strokeWidth="2" strokeLinecap="round" />
          <path d="M33.6 13.6 L30.2 16.5 L33.6 19.4" fill="none" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          <text x="22" y="42" textAnchor="middle">×{loops}</text>
        </g>
      )}
    </svg>
  )
}
