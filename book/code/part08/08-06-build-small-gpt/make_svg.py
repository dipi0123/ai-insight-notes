"""8.6장 그림 하나를 matplotlib 없이 SVG로 쓴다.

python make_svg.py run.json 출력폴더
- 08-06-val-nll.svg: compare.py --json의 val NLL 곡선. 크기마다 seed 5는 굵은 선, seed 6·7은 가는 선.
  step 0(학습 전, 약 8.5)은 세로 범위 밖이라 step 250부터 그린다.
"""
import json
import math
import sys
from pathlib import Path

W = 340
FONT = 'font-family="sans-serif" font-size="14"'
COLOR = {"S": "#dd6b20", "M": "#2f855a", "L": "#2b6cb0"}
GRAY, LIGHT = "#4a5568", "#cbd5e0"


def text(x, y, s, anchor="start", color="black"):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}">{s}</text>'


def curves(run):
    res = run["results"]
    pts = [(s, v) for r in res for s, v in r["curve"] if s > 0]
    steps = max(s for s, _ in pts)
    lo = math.floor(min(v for _, v in pts) * 2) / 2
    hi = math.ceil(max(v for _, v in pts) * 2) / 2
    body = []
    legend = [(c, f"{size}(parameter {next(r['params'] for r in res if r['size'] == size):,})")
              for size, c in COLOR.items()]
    for i, (color, s) in enumerate(legend):
        y = 20 + 22 * i
        body.append(f'<line x1="10" y1="{y - 4}" x2="26" y2="{y - 4}" stroke="{color}" stroke-width="3"/>')
        body.append(text(32, y + 1, s))
    left, right, top, h = 44, W - 12, 100, 200
    bottom = top + h

    def xpos(s):
        return left + s / steps * (right - left)

    def ypos(v):
        return bottom - (v - lo) / (hi - lo) * h

    v = lo
    while v <= hi + 1e-9:
        body.append(f'<line x1="{left}" y1="{ypos(v):.1f}" x2="{right}" y2="{ypos(v):.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, ypos(v) + 5, f"{v:.1f}", "end", GRAY))
        v += 0.5
    for s in range(0, steps + 1, 1000):
        body.append(text(xpos(s), bottom + 20, f"{s:,}", "middle", GRAY))
    for r in sorted(res, key=lambda r: r["seed"] != 5):
        d = " ".join(f"{'M' if i == 0 else 'L'}{xpos(s):.1f},{ypos(v):.1f}"
                     for i, (s, v) in enumerate((s, v) for s, v in r["curve"] if s > 0))
        width = 3 if r["seed"] == 5 else 1.2
        body.append(f'<path d="{d}" fill="none" stroke="{COLOR[r["size"]]}" stroke-width="{width}"/>')
    body.append(text(left - 34, top - 12, "val NLL(nat)"))
    body.append(text((left + right) / 2, bottom + 44, "step(batch 32 × 256 token)", "middle"))
    hgt = bottom + 56
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {hgt}" width="{W}" height="{hgt}">\n'
            f'<rect width="{W}" height="{hgt}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def main():
    run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    content = curves(run)
    (out / "08-06-val-nll.svg").write_text(content, encoding="utf-8")
    print("08-06-val-nll.svg", len(content))


if __name__ == "__main__":
    main()
