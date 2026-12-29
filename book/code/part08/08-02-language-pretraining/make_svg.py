"""8.2장 그림 하나를 matplotlib 없이 SVG로 쓴다.

python make_svg.py run.json 출력폴더
- 08-02-top1.svg: train_obj.py --json의 같은 위치 top-1. 위치 t마다 막대 셋:
  CLM 1,500 step과 MLM 1,500 step은 seed 5개의 평균(세로 선은 최솟값~최댓값),
  MLM 10,000 step(정답 수를 CLM 1,500 step에 맞춘 run)은 seed 하나.
"""
import json
import sys
from pathlib import Path

W = 340
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, ORANGE, GREEN, GRAY, LIGHT = "#2b6cb0", "#dd6b20", "#2f855a", "#4a5568", "#cbd5e0"


def text(x, y, s, anchor="start", color="black"):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}">{s}</text>'


def top1(run):
    pos = [str(t) for t in run["positions"]]
    res = [r for r in run["results"] if "top1" in r]
    bars = []
    for cond, color in (("clm", BLUE), ("mlm", ORANGE)):
        vals = [[r["top1"][t] for r in res if r["cond"] == cond] for t in pos]
        bars.append((color, [(sum(v) / len(v), min(v), max(v)) for v in vals]))
    bars.append((GREEN, [(run["long"]["top1"][t],) * 3 for t in pos]))
    n_seed = len([r for r in res if r["cond"] == "clm"])
    steps = res[0]["steps"]
    long = run["long"]
    legend = [(BLUE, f"CLM {steps:,} step(seed {n_seed}개 평균)"),
              (ORANGE, f"MLM {steps:,} step(seed {n_seed}개 평균)"),
              (GREEN, f"MLM {long['steps']:,} step(seed {long['seed']})")]
    body = []
    for i, (color, s) in enumerate(legend):
        y = 20 + 22 * i
        body.append(f'<rect x="10" y="{y - 11}" width="14" height="14" fill="{color}"/>')
        body.append(text(30, y + 1, s))
    left, right, top, h = 44, W - 10, 100, 190
    bottom = top + h

    def ypos(v):
        return bottom - v / 0.6 * h

    for v in (0.0, 0.2, 0.4, 0.6):
        body.append(f'<line x1="{left}" y1="{ypos(v):.1f}" x2="{right}" y2="{ypos(v):.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, ypos(v) + 5, f"{v:.1f}", "end", GRAY))
    gw = (right - left) / len(pos)
    bw = 14
    for k, t in enumerate(pos):
        cx = left + gw * (k + 0.5)
        for j, (color, vals) in enumerate(bars):
            mean, lo, hi = vals[k]
            x = cx + (j - 1.5) * bw + (j - 1) * 2
            body.append(f'<rect x="{x:.1f}" y="{ypos(mean):.1f}" width="{bw}" height="{bottom - ypos(mean):.1f}" fill="{color}"/>')
            if hi > lo:
                body.append(f'<line x1="{x + bw / 2:.1f}" y1="{ypos(lo):.1f}" x2="{x + bw / 2:.1f}" y2="{ypos(hi):.1f}" '
                            f'stroke="black" stroke-width="1.5"/>')
        body.append(text(cx, bottom + 20, f"t={t}", "middle", GRAY))
    body.append(text(left - 34, top - 12, "top-1 정답률"))
    body.append(text((left + right) / 2, bottom + 44, "validation 창의 위치 t(창 길이 128)", "middle"))
    hgt = bottom + 56
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {hgt}" width="{W}" height="{hgt}">\n'
            f'<rect width="{W}" height="{hgt}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def main():
    run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    content = top1(run)
    (out / "08-02-top1.svg").write_text(content, encoding="utf-8")
    print("08-02-top1.svg", len(content))


if __name__ == "__main__":
    main()
