"""Draws docs/architecture.svg, the README's system diagram (standard library only).

    uv run python docs/make_diagrams.py

Layout: five horizontal bands (ingest, store, understand, retrieve, answer). Each band reads
left to right, and the query path snakes from one band down into the next.
"""

from html import escape
from pathlib import Path

W, H = 1000, 768
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, LINE, BORDER = "#1f2328", "#59636e", "#8c959f", "#d8dee4"
RED, RED_BG, RED_BORDER = "#cf222e", "#fff5f5", "#ffc1bd"
GREEN = "#1a7f37"
MISTRAL = "#e8590c"

X0, SLOT, GAP = 140, 148, 23  # content area starts at X0; five slots per band
NODE_H = 84


def sx(i: int) -> float:
    return X0 + i * (SLOT + GAP)


def scx(i: int) -> float:
    return sx(i) + SLOT / 2


BANDS = {  # name: (top, height, tint, accent, number, subtitle)
    "INGEST": (16, 116, "#f1f6fe", "#0969da", "01", "POST /ingest"),
    "STORE": (160, 96, "#f6f8fa", "#59636e", "02", "SQLite + memory"),
    "UNDERSTAND": (284, 116, "#f7f3fe", "#8250df", "03", "POST /query"),
    "RETRIEVE": (428, 116, "#eef9f7", "#0f766e", "04", "hybrid search"),
    "ANSWER": (572, 136, "#f0f9f2", GREEN, "05", "grounded answer"),
}


class Svg:
    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=12, color=INK, weight=400, anchor="middle", extra="") -> None:
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                 f'font-weight="{weight}" text-anchor="{anchor}"{extra}>{escape(s)}</text>')

    def rect(self, x, y, w, h, fill="#ffffff", stroke=BORDER, rx=8, shadow=True) -> None:
        f = ' filter="url(#sh)"' if shadow else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}"{f}/>')

    def mistral_dot(self, x, y) -> None:
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{MISTRAL}"/>')

    def node(self, x, y, title, lines=(), w=SLOT, h=NODE_H, *, stop=False, mistral=False,
             accent=None) -> None:
        self.rect(x, y, w, h, fill=RED_BG if stop else "#ffffff",
                  stroke=RED_BORDER if stop else BORDER)
        if accent:
            self.add(f'<rect x="{x + 8:.1f}" y="{y:.1f}" width="{w - 16:.1f}" height="3" '
                     f'rx="1.5" fill="{accent}"/>')
        cx = x + w / 2
        step = 16 if len(lines) > 2 else 17
        top = y + (24 if len(lines) > 2 else 30)
        self.text(cx, top, title, size=14, color=RED if stop else INK, weight=600)
        for i, line in enumerate(lines):
            self.text(cx, top + 21 + step * i, line, size=12, color=MUTED)
        if mistral:
            self.mistral_dot(x + w - 12, y + 12)

    def inline_node(self, x, y, w, h, bold, rest, *, stop=False, mistral=False,
                    anchor="middle") -> None:
        """One-line node: a bold word followed by muted detail."""
        self.rect(x, y, w, h, fill=RED_BG if stop else "#ffffff",
                  stroke=RED_BORDER if stop else BORDER)
        tx = x + w / 2 if anchor == "middle" else x + 16
        self.add(f'<text x="{tx:.1f}" y="{y + h / 2 + 4.5:.1f}" text-anchor="{anchor}">'
                 f'<tspan font-size="13.5" font-weight="600" fill="{RED if stop else INK}">'
                 f'{escape(bold)}</tspan><tspan dx="7" font-size="12" fill="{MUTED}">{escape(rest)}'
                 f'</tspan></text>')
        if mistral:
            self.mistral_dot(x + w - 12, y + 12)

    def path(self, d, color=LINE, dashed=False, head=True) -> None:
        dash = ' stroke-dasharray="4 4"' if dashed else ""
        mid = {LINE: "a", RED: "r", GREEN: "g"}[color]
        marker = f' marker-end="url(#{mid})"' if head else ""
        self.add(f'<path d="{d}" stroke="{color}" stroke-width="1.5" fill="none" '
                 f'stroke-linejoin="round"{marker}{dash}/>')

    def label(self, x, y, s, color=MUTED, weight=500) -> None:
        """Edge label on a white pill so it sits cleanly on top of a line."""
        w = 6.4 * len(s) + 14
        self.add(f'<rect x="{x - w / 2:.1f}" y="{y - 9:.1f}" width="{w:.1f}" height="18" '
                 f'rx="9" fill="#ffffff" stroke="{BORDER}"/>')
        self.text(x, y + 4, s, size=11.5, color=color, weight=weight)

    def render(self) -> str:
        defs = "".join(
            f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" '
            f'fill="{c}"/></marker>' for i, c in (("a", LINE), ("r", RED), ("g", GREEN)))
        defs += ('<filter id="sh" x="-5%" y="-5%" width="110%" height="120%">'
                 '<feDropShadow dx="0" dy="1" stdDeviation="1.2" flood-color="#1f2328" '
                 'flood-opacity="0.07"/></filter>')
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
                f'viewBox="0 0 {W} {H}" font-family="{FONT}"><defs>{defs}</defs>'
                f'<rect width="{W}" height="{H}" rx="14" fill="#ffffff"/>'
                + "".join(self.parts) + "</svg>\n")


def bands(s: Svg) -> None:
    for name, (top, h, tint, accent, num, sub) in BANDS.items():
        s.rect(12, top, W - 24, h, fill=tint, stroke="none", rx=12, shadow=False)
        s.add(f'<rect x="12" y="{top + 14}" width="4" height="{h - 28}" rx="2" fill="{accent}"/>')
        mid = top + h / 2
        s.text(30, mid - 14, num, size=11, color=accent, weight=700, anchor="start")
        s.text(30, mid + 3, name, size=12.5, color=accent, weight=700, anchor="start",
               extra=' letter-spacing="0.5"')
        s.text(30, mid + 20, sub, size=11, color=MUTED, anchor="start")


def arrow_right(s: Svg, i: int, y: float) -> None:
    s.path(f"M{sx(i) + SLOT + 3:.1f},{y:.1f} L{sx(i + 1) - 3:.1f},{y:.1f}")


def build() -> str:
    s = Svg()
    bands(s)

    # 01 ingest
    top = BANDS["INGEST"][0] + 16
    acc = BANDS["INGEST"][3]
    for i, (t, ls, m) in enumerate([
        ("Upload + validate", ["type · size · pages", "sha256 dedupe"], False),
        ("Extract", ["pdfplumber text", "tables → Markdown"], False),
        ("Clean", ["headers · footers", "page no. · hyphens"], False),
        ("Chunk", ["heading-based sections", "~300 tokens each"], False),
        ("Embed", ["mistral-embed", "batches of 32"], True),
    ]):
        s.node(sx(i), top, t, ls, mistral=m, accent=acc)
        if i < 4:
            arrow_right(s, i, top + NODE_H / 2)

    # 02 store
    kb_top = BANDS["STORE"][0] + 16
    s.path(f"M{scx(4):.1f},{top + NODE_H + 2} L{scx(4):.1f},{kb_top - 3}")
    s.rect(X0, kb_top, sx(4) + SLOT - X0, 64)
    ix, iy = X0 + 26, kb_top + 18  # database icon
    s.add(f'<path d="M{ix},{iy + 4} v20 a12,4 0 0 0 24,0 v-20" fill="#eef1f4" stroke="{MUTED}" '
          f'stroke-width="1.4"/><ellipse cx="{ix + 12}" cy="{iy + 4}" rx="12" ry="4" '
          f'fill="#ffffff" stroke="{MUTED}" stroke-width="1.4"/><path d="M{ix},{iy + 14} '
          f'a12,4 0 0 0 24,0" fill="none" stroke="{MUTED}" stroke-width="1.4"/>')
    s.text(X0 + 68, kb_top + 27, "Knowledge base", size=14, weight=600, anchor="start")
    s.text(X0 + 68, kb_top + 46, "SQLite, one transaction per document (source of truth)  →  "
           "loaded into memory as a NumPy vector matrix + a BM25 inverted index",
           size=12, color=MUTED, anchor="start")

    # 03 understand
    top = BANDS["UNDERSTAND"][0] + 16
    acc = BANDS["UNDERSTAND"][3]
    for i, (t, ls, m) in enumerate([
        ("Question", ["+ chat history", "Streamlit → /query"], False),
        ("Input guard", ["redact email, phone,", "SSN, card numbers"], False),
        ("Intent + rewrite", ["small-talk rule, then", "one JSON call"], True),
    ]):
        s.node(sx(i), top, t, ls, mistral=m, accent=acc)
        if i < 2:
            arrow_right(s, i, top + NODE_H / 2)
    ow = sx(4) + SLOT - sx(3)
    s.inline_node(sx(3), top, ow, 36, "Refuse", "request for someone's personal data",
                  stop=True, anchor="start")
    s.inline_node(sx(3), top + 48, ow, 36, "Short reply", "small talk, no search", anchor="start")
    bx, my = sx(2) + SLOT, top + NODE_H / 2
    s.path(f"M{bx + 2},{my} L{bx + 11},{my} L{bx + 11},{top + 18} L{sx(3) - 3},{top + 18}")
    s.path(f"M{bx + 11},{my} L{bx + 11},{top + 66} L{sx(3) - 3},{top + 66}")

    # understand → retrieve
    r_top = BANDS["RETRIEVE"][0] + 16
    gap_y = (BANDS["UNDERSTAND"][0] + BANDS["UNDERSTAND"][1] + BANDS["RETRIEVE"][0]) / 2
    s.path(f"M{scx(2):.1f},{top + NODE_H + 2} L{scx(2):.1f},{gap_y} L{scx(0):.1f},{gap_y} "
           f"L{scx(0):.1f},{r_top - 3}")
    s.label((scx(0) + scx(2)) / 2, gap_y, "knowledge question")

    # 04 retrieve
    acc = BANDS["RETRIEVE"][3]
    hh = (NODE_H - 10) / 2
    y_bm25, y_dense = r_top + hh / 2, r_top + hh + 10 + hh / 2
    s.inline_node(sx(0), r_top, SLOT, hh, "BM25", "top 30")
    s.inline_node(sx(0), r_top + hh + 10, SLOT, hh, "Dense", "top 30", mistral=True)
    for i, (t, ls, m) in enumerate([
        ("RRF fusion", ["Σ 1 / (60 + rank)", "dedupe → top 15"], False),
        ("Re-rank", ["grade each 0–3", "keep top 5"], True),
        ("Evidence gates", ["cosine ≥ 0.78", "grade ≥ 2"], False),
    ], start=1):
        s.node(sx(i), r_top, t, ls, mistral=m, accent=acc)
    my = r_top + NODE_H / 2
    jx = sx(0) + SLOT + 11  # both retrievers feed fusion
    s.path(f"M{sx(0) + SLOT + 2},{y_bm25} L{jx},{y_bm25} L{jx},{my}", head=False)
    s.path(f"M{sx(0) + SLOT + 2},{y_dense} L{jx},{y_dense} L{jx},{my} L{sx(1) - 3},{my}")
    arrow_right(s, 1, my)
    arrow_right(s, 2, my)
    s.node(sx(4), r_top, "No answer", ["“insufficient evidence”", "nothing generated"], stop=True)
    s.path(f"M{sx(3) + SLOT + 3},{my} L{sx(4) - 3},{my}", color=RED)
    s.text(sx(3) + SLOT + GAP / 2, my - 7, "fail", size=10.5, color=RED, weight=600)

    # knowledge base feeds both retrievers
    kx = X0 - 8
    s.path(f"M{X0 - 2},{kb_top + 32} L{kx},{kb_top + 32} L{kx},{y_dense} L{sx(0) - 3},{y_dense}",
           dashed=True)
    s.path(f"M{kx},{y_bm25} L{sx(0) - 3},{y_bm25}", dashed=True)

    # retrieve → answer
    a_top = BANDS["ANSWER"][0] + 16
    gap_y = (BANDS["RETRIEVE"][0] + BANDS["RETRIEVE"][1] + BANDS["ANSWER"][0]) / 2
    s.path(f"M{scx(3):.1f},{r_top + NODE_H + 2} L{scx(3):.1f},{gap_y} L{scx(0):.1f},{gap_y} "
           f"L{scx(0):.1f},{a_top - 3}", color=GREEN)
    s.label((scx(0) + scx(3)) / 2, gap_y, "pass", color=GREEN, weight=600)

    # 05 answer
    acc = BANDS["ANSWER"][3]
    s.node(sx(0), a_top, "Generate", ["template per format", "claims + sources"], mistral=True,
           accent=acc)
    s.node(sx(1), a_top, "Verify", ["citations · figures", "evidence check"], mistral=True,
           accent=acc)
    my = a_top + NODE_H / 2
    arrow_right(s, 0, my)
    arrow_right(s, 1, my)
    s.node(sx(2), a_top, "Answer with citations",
           ["[n] markers written by the backend after verification",
            "each source: file · section · page · snippet",
            "fixed disclaimer for advice, medical or legal questions"],
           w=sx(4) + SLOT - sx(2), accent=acc)
    s.text(scx(1), a_top + NODE_H + 22, "nothing survives → no answer", size=11.5, color=RED)

    # legend
    ly = H - 26
    s.mistral_dot(X0 + 5, ly - 4)
    s.text(X0 + 16, ly, "calls the Mistral API (everything else is local Python)", size=12,
           color=MUTED, anchor="start")
    lx = X0 + 380
    s.rect(lx, ly - 11, 18, 14, fill=RED_BG, stroke=RED_BORDER, rx=3, shadow=False)
    s.text(lx + 26, ly, "ends without an answer", size=12, color=MUTED, anchor="start")
    lx += 190
    s.path(f"M{lx},{ly - 4} L{lx + 26},{ly - 4}", dashed=True, head=False)
    s.text(lx + 34, ly, "reads the in-memory index", size=12, color=MUTED, anchor="start")
    return s.render()


if __name__ == "__main__":
    out = Path(__file__).parent / "architecture.svg"
    out.write_text(build())
    print("wrote", out)
