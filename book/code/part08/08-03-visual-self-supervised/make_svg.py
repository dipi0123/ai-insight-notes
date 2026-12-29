"""8.3장 그림 하나를 matplotlib 없이 SVG로 쓴다.

python make_svg.py result.json 출력폴더
- 08-03-label-probe.svg: run.py --json의 linear probe test accuracy를 class당 label 수(10·100·5,000)별로 그린다.
  ① CNN encoder 조건과 처음부터 supervised, ② ViT encoder 조건. 선은 seed 다섯 개의 평균,
  세로 막대는 seed 사이의 최솟값~최댓값이다. 처음부터 supervised는 label 10·100개만 있고 test accuracy다.
  패널마다 세로축은 그 패널의 최솟값 아래 0.1 눈금에서 1.0까지이고, 겹치지 않게 조건마다 x를 조금씩 비킨다.
"""
import json
import sys
from pathlib import Path

W = 340
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, GREEN, ORANGE, GRAY, LIGHT, PURPLE = "#2b6cb0", "#2f855a", "#dd6b20", "#4a5568", "#cbd5e0", "#6b46c1"
NS = ("10", "100", "5000")


def text(x, y, s, anchor="start", color="black", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}" {extra}>{s}</text>'


def values(res, seeds, cond, n):
    if cond == "supervised":
        return [res[s][cond][n]["test"] for s in seeds] if n in res[seeds[0]][cond] else None
    return [res[s][cond]["probe"][n]["linear"] for s in seeds]


def panel(body, top, title, res, seeds, series, lo, hi, h=170):
    left, right = 44, W - 16
    bottom = top + h

    def xpos(j):
        return left + 20 + j * (right - left - 40) / 2

    def ypos(v):
        return bottom - (v - lo) / (hi - lo) * h

    body.append(text(10, top - 14, title))
    step = 0.1
    v = lo
    while v <= hi + 1e-9:
        body.append(f'<line x1="{left}" y1="{ypos(v):.1f}" x2="{right}" y2="{ypos(v):.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, ypos(v) + 5, f"{v:.1f}", "end", GRAY))
        v = round(v + step, 10)
    for j, n in enumerate(("10", "100", "5,000")):
        body.append(text(xpos(j), bottom + 20, n, "middle", GRAY))
    for k, (cond, color, dash) in enumerate(series):
        off = (k - (len(series) - 1) / 2) * 5                 # 같은 x의 막대가 겹치지 않게 조금씩 비킨다
        pts, bars = [], []
        for j, n in enumerate(NS):
            vals = values(res, seeds, cond, n)
            if vals is None:
                continue
            m = sum(vals) / len(vals)
            pts.append((xpos(j) + off, ypos(m)))
            bars.append((xpos(j) + off, ypos(min(vals)), ypos(max(vals)), ypos(m)))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="2"{d} points="'
                    + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '"/>')
        for x, y0, y1, ym in bars:
            body.append(f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-width="2"/>')
            body.append(f'<circle cx="{x:.1f}" cy="{ym:.1f}" r="2.5" fill="{color}"/>')
    return bottom


def legend(body, y, items):
    for i, (name, color, dash) in enumerate(items):
        x = 10 + (i % 2) * 165
        yy = y + (i // 2) * 22
        d = f' stroke-dasharray="{dash}"' if dash else ""
        body.append(f'<line x1="{x}" y1="{yy - 5}" x2="{x + 22}" y2="{yy - 5}" stroke="{color}" stroke-width="2"{d}/>')
        body.append(text(x + 28, yy, name, color=color))
    return y + ((len(items) + 1) // 2) * 22


def label_probe(data):
    res, seeds = data["res"], [str(s) for s in data["seeds"]]
    cnn = [("(나) SimCLR", "simclr", BLUE, ""), ("(라) DINO", "dino", GREEN, ""),
           ("(가) 무작위 CNN", "random", GRAY, ""), ("(다) positive만", "poscos", GRAY, "5 4"),
           ("(아) supervised", "supervised", ORANGE, "")]
    vit = [("(바) MAE", "mae", PURPLE, ""), ("(사) 무작위 ViT", "random_vit", GRAY, "")]
    def floor_lo(group):                                     # 그 패널 최솟값 아래의 0.1 눈금
        return int(min(v for _, c, _, _ in group for n in NS for v in (values(res, seeds, c, n) or [])) * 10) / 10
    body = [text(10, 20, "linear probe test accuracy(seed 다섯 개)")]
    y = legend(body, 46, [(nm, col, d) for nm, _, col, d in cnn])
    b1 = panel(body, y + 30, "① CNN encoder(128차원)", res, seeds, [(c, col, d) for _, c, col, d in cnn],
               floor_lo(cnn), 1.0)
    y = legend(body, b1 + 54, [(nm, col, d) for nm, _, col, d in vit])
    b2 = panel(body, y + 30, "② ViT encoder(64차원)", res, seeds, [(c, col, d) for _, c, col, d in vit],
               floor_lo(vit), 1.0)
    body.append(text((44 + W - 16) / 2, b2 + 42, "class당 label 수", "middle"))
    h = b2 + 54
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}">\n'
            f'<rect width="{W}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def main():
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    content = label_probe(data)
    (out / "08-03-label-probe.svg").write_text(content, encoding="utf-8")
    print("08-03-label-probe.svg", len(content))


if __name__ == "__main__":
    main()
