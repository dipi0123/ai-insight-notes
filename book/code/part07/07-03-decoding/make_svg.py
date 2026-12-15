"""7.3장 그림 셋을 matplotlib 없이 SVG로 쓴다.

python make_svg.py compare.json 출력폴더
- 07-03-tree.svg: toy_tree.py의 트리 1에서 greedy가 고른 열과 beam 폭 2가 찾은 열
- 07-03-truncation.svg: 6-token 분포(logit 3.0, 2.5, …, 0.5)에 τ = 0.5·1·1.5를 건 확률과, top-k 3·top-p 0.9가 남기는 token
- 07-03-scatter.svg: compare_methods.py --json의 조건·seed별 distinct-2와 응답 token당 평균 log p
"""
import json
import math
import sys
from pathlib import Path

W = 400
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, ORANGE, GRAY, LIGHT, GREEN, PURPLE, RED = "#2b6cb0", "#dd6b20", "#4a5568", "#cbd5e0", "#2f855a", "#805ad5", "#c53030"
TREE1 = {(): {" nice": 0.5, " very": 0.4, " cold": 0.1},          # toy_tree.py의 TREE1과 같다
         (" nice",): {".": 0.4, " and": 0.3, ",": 0.3},
         (" very",): {" nice": 0.9, " cold": 0.05, " warm": 0.05},
         (" cold",): {".": 0.6, " and": 0.2, ",": 0.2}}
WORDS = ["cat", "dog", "horse", "bird", "fish", "frog"]
LOGITS6 = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5]


def svg(h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}">\n'
            f'<rect width="{W}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, anchor="start", color="black", extra=""):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}" {extra}>{s}</text>'


def line(x1, y1, x2, y2, color, width=1.5, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" {extra}/>'


def tree():
    greedy = (" nice", ".")
    best = (" very", " nice")
    rowh, top = 30, 40
    body = [text(10, 22, "prompt 뒤 첫 token과 둘째 token", color=GRAY)]
    rootx, rooty = 16, top + 4 * rowh
    body.append(f'<circle cx="{rootx}" cy="{rooty}" r="6" fill="{GRAY}"/>')
    row = 0
    for first, p1 in TREE1[()].items():
        y1 = top + (row + 1) * rowh
        c1 = ORANGE if first == greedy[0] else BLUE if first == best[0] else GRAY
        w1 = 3 if c1 != GRAY else 1.5
        body.append(line(rootx, rooty, 90, y1, c1, w1))
        body.append(text(94, y1 + 5, f'"{first.strip()}" {p1}', color=c1))
        for second, p2 in TREE1[(first,)].items():
            y2 = top + row * rowh
            on_g = (first, second) == greedy
            on_b = (first, second) == best
            c2 = ORANGE if on_g else BLUE if on_b else GRAY
            body.append(line(186, y1, 228, y2, c2, 3 if (on_g or on_b) else 1.5))
            label = second.strip() if second.strip() else second
            weight = ' font-weight="bold"' if (on_g or on_b) else ""
            body.append(text(232, y2 + 5, f'"{label}" {p2} → {p1 * p2:.2f}', color=c2 if (on_g or on_b) else "black",
                             extra=weight))
            row += 1
    y = top + 9 * rowh + 10
    body.append(line(16, y, 40, y, ORANGE, 3))
    body.append(text(46, y + 5, "greedy: nice . = 0.20"))
    body.append(line(16, y + 24, 40, y + 24, BLUE, 3))
    body.append(text(46, y + 29, "beam 폭 2: very nice = 0.36"))
    return svg(y + 44, body)


def truncation():
    body = [text(10, 20, "막대 = 확률, 진한 막대 = top-p 0.9가 남기는 token", color=GRAY),
            text(10, 40, "점선 왼쪽 = top-k 3이 남기는 token", color=GRAY)]
    left, barw, gap, panel_h, top = 70, 40, 14, 120, 60
    for i, tau in enumerate((0.5, 1.0, 1.5)):
        e = [math.exp(v / tau) for v in LOGITS6]
        p = [v / sum(e) for v in e]
        keep, c = 0, 0.0
        for q in p:                                             # 확률 큰 순(이미 정렬됨)으로 합이 0.9에 닿을 때까지
            if c >= 0.9:
                break
            c += q
            keep += 1
        y0 = top + i * panel_h
        base = y0 + 80
        body.append(text(10, y0 + 45, f"τ={tau:g}"))
        body.append(text(10, y0 + 65, f"{keep}개", color=BLUE))
        for j, q in enumerate(p):
            x = left + j * (barw + gap)
            h = q * 110
            body.append(f'<rect x="{x}" y="{base - h:.1f}" width="{barw}" height="{h:.1f}" '
                        f'fill="{BLUE if j < keep else LIGHT}"/>')
            body.append(text(x + barw / 2, base - h - 4, f"{q:.3f}", "middle", GRAY))
        xk = left + 3 * (barw + gap) - gap / 2
        body.append(line(xk, y0 + 8, xk, base, RED, 1.5, 'stroke-dasharray="4 3"'))
        body.append(line(left - 4, base, left + 6 * (barw + gap), base, GRAY, 1))
    y = top + 3 * panel_h - 22
    for j, w in enumerate(WORDS):
        body.append(text(left + j * (barw + gap) + barw / 2, y, w, "middle"))
    return svg(y + 20, body)


def scatter(res):
    colors = {"greedy": ORANGE, "beam 4": RED, "τ 0.7": PURPLE, "τ 1.0": GRAY, "top-k 50": GREEN, "top-p 0.9": BLUE}
    left, right, top, bottom = 58, W - 16, 20, 250
    x0, x1, y0, y1 = 0.3, 1.0, -3.5, -0.5

    def pos(x, y):
        return left + (x - x0) / (x1 - x0) * (right - left), bottom - (y - y0) / (y1 - y0) * (bottom - top)

    body = [line(left, bottom, right, bottom, GRAY, 1), line(left, top, left, bottom, GRAY, 1)]
    for v in (0.4, 0.6, 0.8, 1.0):
        x, _ = pos(v, y0)
        body.append(line(x, top, x, bottom, LIGHT, 1))
        body.append(text(x, bottom + 18, f"{v:.1f}", "middle", GRAY))
    for v in (-3, -2, -1):
        _, y = pos(x0, v)
        body.append(line(left, y, right, y, LIGHT, 1))
        body.append(text(left - 6, y + 5, f"{v}", "end", GRAY))
    body.append(text((left + right) / 2, bottom + 40, "distinct-2 (응답 다섯)", "middle"))
    body.append(text(14, (top + bottom) / 2, "응답 token당 평균 log p", "middle",
                     extra=f'transform="rotate(-90 14 {(top + bottom) / 2})"'))
    for name, by_seed in res.items():
        for r in by_seed.values():
            x, y = pos(r["distinct2"], sum(r["mean_logp"]) / len(r["mean_logp"]))
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[name]}" fill-opacity="0.85"/>')
    ly = bottom + 64
    for i, name in enumerate(colors):
        x = 20 + (i % 3) * 128
        y = ly + (i // 3) * 22
        body.append(f'<circle cx="{x}" cy="{y - 5}" r="5" fill="{colors[name]}"/>')
        body.append(text(x + 10, y, name))
    return svg(ly + 36, body)


def main():
    res = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    for name, content in (("07-03-tree.svg", tree()), ("07-03-truncation.svg", truncation()),
                          ("07-03-scatter.svg", scatter(res))):
        (out / name).write_text(content)
        print("wrote", out / name)


if __name__ == "__main__":
    main()
