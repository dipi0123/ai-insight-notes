"""7.5장 그림 셋을 matplotlib 없이 SVG로 쓴다.

python make_svg.py long.json 출력폴더
- 07-05-blocks.svg: 원래 Transformer block(2017)과 SmolLM2 block의 부품
- 07-05-rope.svg: RoPE의 회전(m − n이 같으면 두 vector 사이 각도가 같다)과 밑 b별 차원 쌍의 파장
- 07-05-nll.svg: long_context.py --json의 1,024 위치 블록별 token당 NLL, 네 조건(다섯 구간 평균)
"""
import json
import math
import sys
from pathlib import Path

W = 400
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, ORANGE, GREEN, PURPLE = "#2b6cb0", "#dd6b20", "#2f855a", "#805ad5"
GRAY, LIGHT, PALE = "#4a5568", "#cbd5e0", "#fbd38d"


def svg(h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}">\n'
            f'<rect width="{W}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, anchor="start", color="black", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}" {extra}>{s}</text>'


def arrow(x1, y1, x2, y2, color=GRAY, width=1.5):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}" marker-end="url(#a{color[1:]})"/>')


def marker(color):
    return (f'<defs><marker id="a{color[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker></defs>')


def blocks():
    cols = [("원래 block(2017)", 10, [
                ("입력 + sinusoidal PE", False), ("multi-head attention", False), ("bias 있음, head h개", False),
                ("더하기 → LayerNorm", False), ("FFN: ReLU, matrix 둘", False), ("d_ff = 4D, bias 있음", False),
                ("더하기 → LayerNorm", False)]),
            ("SmolLM2 block", 205, [
                ("입력(위치 표 없음)", True), ("RMSNorm", True), ("attention, q·k에 RoPE", True),
                ("key·value head 3개", True), ("더하기", False), ("RMSNorm", True),
                ("SwiGLU: matrix 셋", True), ("더하기", False)])]
    body = [marker(GRAY)]
    bw, bh, gap, top = 185, 30, 14, 40
    groups = {0: [[0], [1, 2], [3], [4, 5], [6]], 1: [[0], [1], [2, 3], [4], [5], [6], [7]]}
    bottom = 0
    for ci, (title, x0, items) in enumerate(cols):
        body.append(text(x0 + bw / 2, 24, title, "middle"))
        y = top
        prev = None
        for grp in groups[ci]:
            h = bh * len(grp)
            changed = any(items[i][1] for i in grp)
            fill = PALE if changed and ci == 1 else "white"
            body.append(f'<rect x="{x0}" y="{y}" width="{bw}" height="{h}" rx="4" fill="{fill}" stroke="{GRAY}"/>')
            for j, i in enumerate(grp):
                body.append(text(x0 + bw / 2, y + 20 + j * bh, items[i][0], "middle"))
            if prev is not None:
                body.append(arrow(x0 + bw / 2, prev, x0 + bw / 2, y - 1))
            prev = y + h
            y += h + gap
        bottom = max(bottom, y)
    body.append(f'<rect x="10" y="{bottom + 4}" width="14" height="14" fill="{PALE}" stroke="{GRAY}"/>')
    body.append(text(30, bottom + 16, "원래 block과 다른 부품", color=GRAY))
    return svg(bottom + 30, body)


def rope():
    body = [marker(BLUE), marker(ORANGE)]
    theta = 0.35                                          # 그림용 각도 하나
    r = 52
    for k, (m, n, cx) in enumerate([(5, 2, 100), (8, 5, 300)]):
        cy = 92
        body.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{LIGHT}"/>')
        for pos, color, name in ((m, BLUE, "q"), (n, ORANGE, "k")):
            a = pos * theta
            x, y = cx + r * math.cos(a), cy - r * math.sin(a)
            body.append(arrow(cx, cy, x, y, color, 2))
            body.append(text(cx + (r + 16) * math.cos(a), cy - (r + 16) * math.sin(a) + 5,
                             f"{name}: {pos}θ", "middle", color))
        a1, a2 = n * theta, m * theta
        rr = 22
        body.append(f'<path d="M{cx + rr * math.cos(a1):.1f},{cy - rr * math.sin(a1):.1f} A{rr},{rr} 0 0 0 '
                    f'{cx + rr * math.cos(a2):.1f},{cy - rr * math.sin(a2):.1f}" fill="none" stroke="{GRAY}"/>')
        body.append(text(cx, cy + r + 34, f"m = {m}, n = {n}: 사이 각 3θ", "middle"))
    top, bottom, left, right = 250, 420, 62, W - 16
    lo, hi = 0, 6
    body.append(text(left - 50, top - 24, "차원 쌍 i의 파장 2π/θ_i (d_h = 64)"))

    def ypos(v):
        return bottom - (math.log10(v) - lo) / (hi - lo) * (bottom - top)

    for v in range(lo, hi + 1, 2):
        y = ypos(10 ** v)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, y + 5, {0: "1", 2: "10²", 4: "10⁴", 6: "10⁶"}[v], "end", GRAY))
    y8 = ypos(8192)
    body.append(f'<line x1="{left}" y1="{y8:.1f}" x2="{right}" y2="{y8:.1f}" stroke="{GRAY}" stroke-dasharray="4 3"/>')
    body.append(text(left + 4, y8 + 18, "8,192", color=GRAY))
    for b, color, label, ly in ((10000, GREEN, "b = 10,000", 40), (100000, PURPLE, "b = 100,000", 20)):
        pts = []
        for i in range(32):
            lam = 2 * math.pi * b ** (2 * i / 64)
            pts.append((left + i * (right - left) / 31, ypos(lam)))
        body.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
            color, " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))
        body.append(text(left + 8, top + ly, label, color=color))
    body.append(text(left, bottom + 20, "i = 0", "start"))
    body.append(text(right, bottom + 20, "i = 31", "end"))
    return svg(bottom + 32, body)


def nll_plot(long):
    segs = sorted(long["segments"], key=int)
    conds = [("가", ORANGE, "(가) 그대로"), ("나", BLUE, "(나) dynamic"), ("다", PURPLE, "(다) linear"),
             ("라", GREEN, "(라) 8,192씩 두 번")]
    left, right, top, bottom = 46, W - 14, 62, 300
    hi = 8.0
    body = []

    def ypos(v):
        return bottom - v / hi * (bottom - top)

    def xpos(b):
        return left + (b + 0.5) * (right - left) / 16

    for v in range(0, 9, 2):
        y = ypos(v)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, y + 5, str(v), "end", GRAY))
    xm = left + 8 * (right - left) / 16
    body.append(f'<line x1="{xm:.1f}" y1="{top}" x2="{xm:.1f}" y2="{bottom}" stroke="{GRAY}" stroke-dasharray="4 3"/>')
    body.append(text(xm + 4, top + 14, "8,192", color=GRAY))
    for p in (0, 4, 8, 12, 16):
        body.append(text(left + p * (right - left) / 16, bottom + 20, f"{p}k", "middle"))
    body.append(text((left + right) / 2, bottom + 42, "위치(token)", "middle"))
    body.append(text(14, (top + bottom) / 2, "token당 NLL (nat)", "middle",
                     extra=f'transform="rotate(-90 14 {(top + bottom) / 2})"'))
    for k, (c, color, label) in enumerate(conds):
        mean = [sum(long["segments"][s]["blocks"][c][b] for s in segs) / len(segs) for b in range(16)]
        pts = " ".join(f"{xpos(b):.1f},{ypos(v):.1f}" for b, v in enumerate(mean))
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        for b, v in enumerate(mean):
            body.append(f'<circle cx="{xpos(b):.1f}" cy="{ypos(v):.1f}" r="2.5" fill="{color}"/>')
        body.append(text(10 + (k % 2) * 190, 20 + (k // 2) * 20, label, color=color))
    return svg(bottom + 52, body)


def main():
    long = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    for name, content in (("07-05-blocks.svg", blocks()), ("07-05-rope.svg", rope()),
                          ("07-05-nll.svg", nll_plot(long))):
        (out / name).write_text(content, encoding="utf-8")
        print(name, len(content))


if __name__ == "__main__":
    main()
