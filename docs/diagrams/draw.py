#!/usr/bin/env python3
"""Draws the README's diagrams as SVG files, each in a light and a dark version.

    python docs/diagrams/draw.py

README.md shows them with <picture> tags, so GitHub picks the version that
matches the reader's theme.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).parent
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

# One palette per theme. The board, the blocks, the outputs and the search each
# keep their colour across all three figures.
THEMES = {
    "light": {
        "text": "#1f2328", "muted": "#59636e", "line": "#8c959f",
        "panel": "#f6f8fa", "panel_line": "#d1d9e0", "box": "#ffffff", "box_line": "#afb8c1",
        "board_light": "#f0d9b5", "board_dark": "#b58863",
        "embed": "#f6ead6", "embed_line": "#b58863", "embed_text": "#4a3520",
        "b1": "#f2b84b", "b1_line": "#b07d12", "b1_text": "#2b2005",
        "b2": "#5b8def", "b2_line": "#2f5fc0", "b2_text": "#ffffff",
        "plain": "#eaeef2", "plain_line": "#afb8c1", "plain_text": "#1f2328",
        "out": "#2da44e", "out_line": "#1a7f37", "out_text": "#ffffff", "out_ink": "#1a7f37",
        "search": "#8250df", "search_soft": "#f3eefc",
    },
    "dark": {
        "text": "#e6edf3", "muted": "#9198a1", "line": "#6e7681",
        "panel": "#151b23", "panel_line": "#3d444d", "box": "#0d1117", "box_line": "#4d5562",
        "board_light": "#f0d9b5", "board_dark": "#b58863",
        "embed": "#3a2e20", "embed_line": "#b58863", "embed_text": "#f0d9b5",
        "b1": "#f2b84b", "b1_line": "#f7cf7a", "b1_text": "#2b2005",
        "b2": "#5b8def", "b2_line": "#8fb2f5", "b2_text": "#ffffff",
        "plain": "#2a313c", "plain_line": "#4d5562", "plain_text": "#e6edf3",
        "out": "#238636", "out_line": "#3fb950", "out_text": "#ffffff", "out_ink": "#3fb950",
        "search": "#a371f7", "search_soft": "#2a2140",
    },
}


class Svg:
    """A tiny SVG builder: shapes in user units, colours named from the theme."""

    def __init__(self, width: int, height: int, theme: dict, title: str):
        self.w, self.h, self.t = width, height, theme
        self.parts: list[str] = []
        self.markers: set[str] = set()
        self.title = title

    def c(self, name: str) -> str:
        return self.t.get(name, name)

    def rect(self, x, y, w, h, fill, stroke=None, rx=6, dash=None, width=1.2):
        s = f' stroke="{self.c(stroke)}" stroke-width="{width}"' if stroke else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{self.c(fill)}"{s}{d}/>')

    def circle(self, x, y, r, fill, stroke=None, dash=None, width=1.4):
        s = f' stroke="{self.c(stroke)}" stroke-width="{width}"' if stroke else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{self.c(fill)}"{s}{d}/>')

    def text(self, x, y, s, size=13, fill="text", weight=400, anchor="start", font=SANS, italic=False):
        style = ' font-style="italic"' if italic else ""
        self.parts.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'fill="{self.c(fill)}" text-anchor="{anchor}"{style}>{escape(str(s))}</text>')

    def lines(self, x, y, rows, size=12, gap=None, **kw):
        gap = gap or round(size * 1.4)
        for i, row in enumerate(rows):
            self.text(x, y + i * gap, row, size=size, **kw)

    def path(self, d, stroke="line", width=1.5, dash=None, arrow=False, fill="none"):
        color = self.c(stroke)
        m = ""
        if arrow:
            mid = "a" + color.lstrip("#")
            self.markers.add(color)
            m = f' marker-end="url(#{mid})"'
        dd = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linecap="round" stroke-linejoin="round"{dd}{m}/>')

    def arrow(self, x1, y1, x2, y2, stroke="line", **kw):
        self.path(f"M{x1},{y1} L{x2},{y2}", stroke=stroke, arrow=True, **kw)

    def board(self, x, y, size, n=4):
        """A small chessboard: the colour every 'board' gets in these figures."""
        sq = size / n
        for i in range(n):
            for j in range(n):
                fill = "board_light" if (i + j) % 2 == 0 else "board_dark"
                self.parts.append(f'<rect x="{x + j * sq:.2f}" y="{y + i * sq:.2f}" width="{sq:.2f}" '
                                  f'height="{sq:.2f}" fill="{self.c(fill)}"/>')
        self.rect(x, y, size, size, "none", "board_dark", rx=2, width=1.2)

    def block(self, x, y, w, h, label, kind, size=15):
        fill, line, ink = {"1": ("b1", "b1_line", "b1_text"), "2": ("b2", "b2_line", "b2_text")}.get(
            kind, ("plain", "plain_line", "plain_text"))
        self.rect(x, y, w, h, fill, line, rx=6)
        self.text(x + w / 2, y + h / 2 + size * 0.36, label, size=size, weight=600, anchor="middle", fill=ink)

    def save(self, name: str, theme_name: str):
        defs = "".join(
            f'<marker id="a{c.lstrip("#")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            for c in sorted(self.markers))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" role="img"><title>{escape(self.title)}</title>'
               f"<defs>{defs}</defs>" + "".join(self.parts) + "</svg>\n")
        (OUT / f"{name}-{theme_name}.svg").write_text(svg)


def networks(t: dict) -> Svg:
    """The three networks, one box per block pass."""
    rows = [
        ("small", [str(i) for i in range(1, 9)], "plain", "8 block passes", "14.5M weights"),
        ("rec2", ["1", "2"] * 4, "loop", "8 block passes", "5.1M weights"),
        ("plain2", ["1", "2"], "loop", "2 block passes", "5.0M weights"),
    ]
    s = Svg(860, 300, t, "small runs 8 different blocks; rec2 runs blocks 1 and 2 four times; plain2 runs them once")
    box, gap = 40, 14
    x0 = 150  # first block
    out_x = x0 + 8 * box + 7 * gap + 34
    y = 14
    for name, blocks, style, passes, weights in rows:
        cy = y + box / 2
        s.text(0, cy + 5, name, size=16, weight=700, font=MONO)
        s.board(84, y + 2, box - 4)
        s.arrow(84 + box - 2, cy, x0 - 4, cy)
        for i, label in enumerate(blocks):
            bx = x0 + i * (box + gap)
            s.block(bx, y, box, box, label, label if style == "loop" else "plain")
            if i:
                s.arrow(bx - gap + 1, cy, bx - 3, cy)
        last = x0 + len(blocks) * (box + gap) - gap
        s.arrow(last + 1, cy, out_x - 4, cy)
        s.rect(out_x, y + 4, 112, box - 8, "out", "out_line", rx=16)
        s.text(out_x + 56, cy + 4.5, "move + eval", size=13, weight=600, anchor="middle", fill="out_text")
        s.text(out_x + 132, cy - 3, passes, size=13, weight=600)
        s.text(out_x + 132, cy + 14, weights, size=12.5, fill="muted")
        if name == "rec2":  # bracket each pass through the two blocks
            by = y + box + 9
            for k in range(4):
                bx = x0 + 2 * k * (box + gap)
                bw = 2 * box + gap
                s.path(f"M{bx + 2},{by - 4} L{bx + 2},{by} L{bx + bw - 2},{by} L{bx + bw - 2},{by - 4}",
                       stroke="muted", width=1.1)
                s.text(bx + bw / 2, by + 15, f"loop {k + 1}", size=11.5, fill="muted", anchor="middle")
            y += 22
        y += box + 50
    s.h = y - 28
    return s


def inside_rec2(t: dict) -> Svg:
    """rec2 from board to outputs, and what one block does."""
    s = Svg(1010, 470, t, "Inside rec2: the board is embedded, runs through blocks 1 and 2 four times, "
                          "then two heads give move odds and an evaluation")
    cy = 112

    # The board and its embedding.
    s.board(14, cy - 28, 56, n=8)
    s.text(42, cy + 48, "board", size=13, weight=600, anchor="middle")
    s.text(42, cy + 64, "from the side", size=11.5, fill="muted", anchor="middle")
    s.text(42, cy + 78, "to move", size=11.5, fill="muted", anchor="middle")
    s.arrow(76, cy, 104, cy)
    s.rect(108, cy - 44, 150, 88, "embed", "embed_line", rx=8)
    s.text(183, cy - 20, "embed", size=14, weight=700, anchor="middle", fill="embed_text")
    s.lines(183, cy + 1, ["one token per square:", "piece, en passant,", "castling, clock"],
            size=12, gap=15, anchor="middle", fill="embed_text")

    # The loop: blocks 1 and 2, four times, with the board added back in.
    lx, lw = 290, 320
    s.rect(lx, 34, lw, 170, "none", "line", rx=12, dash="5 4")
    s.text(lx + 16, 56, "× 4 loops", size=14, weight=700)
    s.text(lx + 92, 56, "same two blocks every time", size=12, fill="muted")
    b1x, b2x, bw = lx + 40, lx + 180, 110
    s.arrow(258, cy, b1x - 4, cy)
    s.block(b1x, cy - 26, bw, 52, "block 1", "1", size=15)
    s.arrow(b1x + bw + 1, cy, b2x - 4, cy)
    s.block(b2x, cy - 26, bw, 52, "block 2", "2", size=15)
    # Back round for the next loop, joined by the board again.
    jx, by = b2x + bw + 18, 176
    s.circle(jx, cy, 3.5, "line")
    s.path(f"M{jx},{cy} L{jx},{by} L{lx + 22},{by} L{lx + 22},{cy} L{b1x - 4},{cy}", stroke="line", arrow=True)
    s.path(f"M183,{cy + 44} L183,{by} L{lx + 22},{by}", stroke="embed_line", dash="5 4", width=1.6)
    s.text(lx + 40, by - 8, "loops 2–4: normalise, add the board back in", size=12, fill="muted")

    # The two heads.
    hx = 680
    s.arrow(b2x + bw + 1, cy, hx - 30, cy)
    s.path(f"M{hx - 30},{cy - 34} L{hx - 30},{cy + 34}", stroke="line")
    s.arrow(hx - 30, cy - 34, hx - 4, cy - 34)
    s.arrow(hx - 30, cy + 34, hx - 4, cy + 34)
    for k, (head, out1, out2) in enumerate([
        ("policy head", "4,288 move odds", "every from–to pair + promotions"),
        ("value head", "evaluation", "win chance, from 64 bins"),
    ]):
        y = cy - 34 + 68 * k
        s.rect(hx, y - 20, 108, 40, "box", "box_line", rx=6)
        s.text(hx + 54, y + 4.5, head, size=13, weight=600, anchor="middle")
        s.arrow(hx + 109, y, hx + 130, y)
        s.rect(hx + 134, y - 22, 190, 44, "out", "out_line", rx=10)
        s.text(hx + 229, y - 3, out1, size=13, weight=700, anchor="middle", fill="out_text")
        s.text(hx + 229, y + 13.5, out2, size=11.5, anchor="middle", fill="out_text")

    # Zoom into a block.
    py, ph = 252, 200
    s.path(f"M{b1x + bw / 2},{34 + 170} L{b1x + bw / 2},{py}", stroke="line", dash="2 4", width=1.3)
    s.path(f"M{b2x + bw / 2},{34 + 170} L{b2x + bw / 2},{py}", stroke="line", dash="2 4", width=1.3)
    s.rect(14, py, 982, ph, "panel", "panel_line", rx=12)
    s.text(36, py + 28, "inside each block", size=14, weight=700)
    s.text(164, py + 28, "256 numbers per square in, 256 out", size=12, fill="muted")
    my = py + 112
    s.text(36, my + 4.5, "in", size=12.5, fill="muted")
    s.arrow(54, my, 82, my)

    def box(x, w, title, sub=None, h=56):
        s.rect(x, my - h / 2, w, h, "box", "box_line", rx=7)
        if sub:
            s.text(x + w / 2, my - 4, title, size=13.5, weight=700, anchor="middle")
            s.text(x + w / 2, my + 15, sub, size=12, fill="muted", anchor="middle")
        else:
            s.text(x + w / 2, my + 4.5, title, size=12.5, weight=600, anchor="middle")

    def plus(x):
        s.circle(x, my, 11, "box", "line")
        s.path(f"M{x - 5},{my} L{x + 5},{my} M{x},{my - 5} L{x},{my + 5}", stroke="text", width=1.6)

    box(86, 60, "norm", h=34)
    s.arrow(146, my, 174, my)
    box(178, 280, "attention", "8 heads: each square looks at all 64")
    s.rect(178, my + 44, 280, 34, "box", "box_line", rx=7, dash="4 3")
    s.text(318, my + 65.5, "smolgen: reads the board, steers the heads", size=12, fill="muted", anchor="middle")
    s.arrow(318, my + 44, 318, my + 31)
    s.arrow(458, my, 488, my)
    plus(500)
    s.arrow(511, my, 539, my)
    box(543, 60, "norm", h=34)
    s.arrow(603, my, 631, my)
    box(635, 250, "feed-forward", "256 → 512 → 256, per square")
    s.arrow(885, my, 913, my)
    plus(925)
    s.arrow(936, my, 960, my)
    s.text(966, my + 4.5, "out", size=12.5, fill="muted")
    # Skip connections round each half.
    s.path(f"M68,{my} L68,{my - 52} L500,{my - 52} L500,{my - 15}", stroke="line", arrow=True)
    s.path(f"M524,{my} L524,{my - 52} L925,{my - 52} L925,{my - 15}", stroke="line", arrow=True)
    s.circle(68, my, 3, "line")
    s.circle(524, my, 3, "line")
    return s


def search(t: dict) -> Svg:
    """How the engine picks a move: batched Monte Carlo tree search."""
    s = Svg(1000, 430, t, "How the engine picks a move: select 32 new positions, evaluate them with the network "
                          "in one batch, back the evaluations up the tree, repeat, then play the most-searched move")
    # A search tree, with one path being searched.
    nodes = {"r": (190, 52), "a": (90, 140), "b": (190, 140), "c": (290, 140),
             "a1": (60, 228), "b1": (150, 228), "b2": (230, 228), "c1": (310, 228), "new": (260, 316)}
    edges = [("r", "a"), ("r", "b"), ("r", "c"), ("a", "a1"), ("b", "b1"), ("b", "b2"), ("c", "c1"), ("b2", "new")]
    hot = {("r", "b"), ("b", "b2"), ("b2", "new")}
    for u, v in edges:
        (x1, y1), (x2, y2) = nodes[u], nodes[v]
        on = (u, v) in hot
        s.path(f"M{x1},{y1} L{x2},{y2}", stroke="search" if on else "line", width=3 if on else 1.4,
               dash="5 4" if v == "new" else None)
    for k, (x, y) in nodes.items():
        if k == "new":
            s.circle(x, y, 16, "search_soft", "search", dash="4 3", width=1.8)
            s.board(x - 8, y - 8, 16, n=4)
        else:
            on = k in ("r", "b", "b2")
            s.circle(x, y, 13, "search_soft" if on else "box", "search" if on else "box_line", width=1.8 if on else 1.3)
    s.text(nodes["r"][0] - 22, nodes["r"][1] + 4, "current position", size=12, fill="muted", anchor="end")
    s.text(nodes["new"][0] - 26, nodes["new"][1] + 36, "a position not in the tree yet", size=12, fill="muted",
           anchor="middle")
    # Its evaluation coming back up, flipping sides at each move.
    for k, val in [("new", "+0.3"), ("b2", "−0.3"), ("b", "+0.3"), ("r", "−0.3")]:
        x, y = nodes[k]
        s.text(x + (24 if k != "new" else 26), y + 5, val, size=12.5, weight=700, fill="out_ink", font=MONO)

    # The loop, step by step.
    x = 420
    steps = [
        ("search", "1", "Select",
         ["From the current position, keep taking the move that best mixes how well",
          "it has scored so far with the network's odds for it, until reaching a",
          "position not in the tree yet. Collect 32 of these at once."]),
        ("net", "2", "Evaluate",
         ["Run the network once on all 32 positions: move odds and an evaluation", "for each."]),
        ("out_ink", "3", "Back up",
         ["Add the positions to the tree, and pass each evaluation back up its path,",
          "flipping the sign at every move: what's good for one side is bad for the other."]),
    ]
    ys = [40, 150, 236]
    for (color, num, title, rows), y in zip(steps, ys):
        if color == "net":  # the network keeps the blocks' colours
            s.parts.append(f'<path d="M{x},{y + 2} a14,14 0 0 1 0,28 z" fill="{s.c("b1")}"/>')
            s.parts.append(f'<path d="M{x},{y + 2} a14,14 0 0 0 0,28 z" fill="{s.c("b2")}"/>')
            s.text(x, y + 21, num, size=14, weight=700, anchor="middle", fill="#ffffff")
        else:
            s.circle(x, y + 16, 14, color)
            s.text(x, y + 21, num, size=14, weight=700, anchor="middle", fill="#ffffff")
        s.text(x + 26, y + 21, title, size=15, weight=700)
        s.lines(x + 26, y + 44, rows, size=12.5, gap=18, fill="muted")
    # Round again, and the way out.
    s.path(f"M{x - 22},{ys[2] + 16} C{x - 52},{ys[2] - 40} {x - 52},{ys[0] + 72} {x - 20},{ys[0] + 22}",
           stroke="line", width=1.5, arrow=True)
    s.text(x - 50, (ys[0] + ys[2]) / 2 + 22, "repeat", size=12, fill="muted", anchor="end")
    s.rect(x - 14, 348, 560, 52, "box", "out_line", rx=10, width=1.6)
    s.text(x + 6, 370, "When the time is up, or the leading move can no longer be caught,",
           size=13, weight=600)
    s.text(x + 6, 389, "play the move that was searched the most.", size=13, weight=600)
    s.arrow(x, ys[2] + 76, x, 345, stroke="out_ink")
    return s


def main() -> None:
    for draw, name in [(networks, "networks"), (inside_rec2, "rec2"), (search, "search")]:
        for theme_name, theme in THEMES.items():
            draw(theme).save(name, theme_name)
            print(f"wrote {name}-{theme_name}.svg")


if __name__ == "__main__":
    main()
