"""8.5장 그림 둘을 matplotlib 없이 SVG로 쓴다.

python make_svg.py run.json 출력폴더   (run.json은 cpt.py --json의 출력)
- 08-05-tradeoff.svg: 조건·seed마다 step 100의 (새 분야 NLL 변화, 자기 sample NLL 변화) 점. 변화는 학습 전과의 차이다.
- 08-05-curves.svg: step 0·50·100의 세 평가 NLL. 점은 seed 셋의 평균, 세로 선은 최솟값~최댓값이다.
"""
import json
import math
import sys
from pathlib import Path

W = 340
FONT = 'font-family="sans-serif" font-size="14"'
COLORS = {"A": "#2b6cb0", "B": "#dd6b20", "C": "#2f855a"}
LABELS = {"A": "(A) lr 1e-4", "B": "(B) lr 1e-3", "C": "(C) lr 1e-3 + replay"}
GRAY, LIGHT = "#4a5568", "#cbd5e0"
EVALS = (("new", "새 분야(7.1장 앞부분)"), ("self", "(a) 자기 sample"), ("ts", "(b) TinyStories val"))


def text(x, y, s, anchor="start", color="black"):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}">{s}</text>'


def ticks(lo, hi):
    """lo~hi를 덮는 눈금 4~6개."""
    for step in (0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0):
        a, b = math.floor(lo / step) * step, math.ceil(hi / step) * step
        n = round((b - a) / step)
        if n <= 5:
            return [a + i * step for i in range(n + 1)], step
    raise ValueError((lo, hi))


def fmt(v, step):
    one = abs(step * 10 - round(step * 10)) < 1e-9                      # 0.1의 배수면 소수 한 자리
    return f"{v:.1f}" if one else f"{v:.2f}"


def legend(top, conds):
    out, x = [], 10
    for i, c in enumerate(conds):
        y = top + 16 + 20 * i
        out += [f'<circle cx="{x + 7}" cy="{y - 5}" r="5" fill="{COLORS[c]}"/>', text(x + 20, y, LABELS[c])]
    return top + 20 * len(conds) + 6, out


def svg(body, hgt):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {hgt}" width="{W}" height="{hgt}">\n'
            f'<rect width="{W}" height="{hgt}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def tradeoff(run):
    before, res = run["before"], run["results"]
    conds = sorted({r["cond"] for r in res})
    pts = [(r["cond"], r["curve"]["100"]["new"] - before["new"], r["curve"]["100"]["self"] - before["self"]) for r in res]
    xt, xs = ticks(min(min(p[1] for p in pts), 0.0), max(max(p[1] for p in pts), 0.0))
    yt, ys = ticks(min(min(p[2] for p in pts), 0.0), max(max(p[2] for p in pts), 0.0))
    top, out = legend(0, conds)
    left, right, y0, h = 58, W - 16, top + 10, 230
    bottom = y0 + h
    xpos = lambda v: left + (v - xt[0]) / (xt[-1] - xt[0]) * (right - left)       # noqa: E731
    ypos = lambda v: bottom - (v - yt[0]) / (yt[-1] - yt[0]) * h                  # noqa: E731
    for t in xt:
        out.append(f'<line x1="{xpos(t):.1f}" y1="{y0}" x2="{xpos(t):.1f}" y2="{bottom}" '
                   f'stroke="{GRAY if abs(t) < 1e-9 else LIGHT}"/>')
        out.append(text(xpos(t), bottom + 20, fmt(t, xs), "middle", GRAY))
    for t in yt:
        out.append(f'<line x1="{left}" y1="{ypos(t):.1f}" x2="{right}" y2="{ypos(t):.1f}" '
                   f'stroke="{GRAY if abs(t) < 1e-9 else LIGHT}"/>')
        out.append(text(left - 6, ypos(t) + 5, fmt(t, ys), "end", GRAY))
    for c, dx, dy in pts:
        out.append(f'<circle cx="{xpos(dx):.1f}" cy="{ypos(dy):.1f}" r="5" fill="{COLORS[c]}" '
                   f'fill-opacity="0.8" stroke="black" stroke-width="0.8"/>')
    out.append(text((left + right) / 2, bottom + 42, "새 분야 NLL 변화(nat, 왼쪽일수록 더 내려감)", "middle"))
    out.append(f'<text x="16" y="{(y0 + bottom) / 2:.1f}" {FONT} text-anchor="middle" '
               f'transform="rotate(-90 16 {(y0 + bottom) / 2:.1f})">자기 sample NLL 변화(nat)</text>')
    return svg(out, bottom + 56)


def panel(top, title, conds, by, key, before, xlabel):
    left, right, h = 58, W - 16, 120
    y0 = top + 28
    bottom = y0 + h
    vals = [before[key]] + [v for c in conds for s in ("50", "100") for v in by[c][s][key]]
    yt, ys = ticks(min(vals), max(vals))
    ypos = lambda v: bottom - (v - yt[0]) / (yt[-1] - yt[0]) * h                  # noqa: E731
    out = [text(10, top + 16, title)]
    for t in yt:
        out.append(f'<line x1="{left}" y1="{ypos(t):.1f}" x2="{right}" y2="{ypos(t):.1f}" stroke="{LIGHT}"/>')
        out.append(text(left - 6, ypos(t) + 5, fmt(t, ys), "end", GRAY))
    steps = ("0", "50", "100")
    cx = [left + (right - left) * (i + 0.5) / 3 for i in range(3)]
    for j, c in enumerate(conds):
        dx = (j - (len(conds) - 1) / 2) * 9
        stats = [(before[key],) * 3] + [(sum(v) / len(v), min(v), max(v)) for v in (by[c][s][key] for s in steps[1:])]
        out.append(f'<polyline points="{" ".join(f"{x + dx:.1f},{ypos(m):.1f}" for x, (m, _, _) in zip(cx, stats))}" '
                   f'fill="none" stroke="{COLORS[c]}" stroke-width="2"/>')
        for x, (m, a, b) in zip(cx, stats):
            out.append(f'<line x1="{x + dx:.1f}" y1="{ypos(a):.1f}" x2="{x + dx:.1f}" y2="{ypos(b):.1f}" '
                       f'stroke="black" stroke-width="1.5"/>')
            out.append(f'<circle cx="{x + dx:.1f}" cy="{ypos(m):.1f}" r="4" fill="{COLORS[c]}"/>')
    for x, s in zip(cx, steps):
        out.append(text(x, bottom + 20, s, "middle", GRAY))
    if xlabel:
        out.append(text((left + right) / 2, bottom + 40, xlabel, "middle"))
        return bottom + 54, out
    return bottom + 30, out


def curves(run):
    before, res = run["before"], run["results"]
    conds = sorted({r["cond"] for r in res})
    by = {c: {s: {k: [r["curve"][s][k] for r in res if r["cond"] == c] for k, _ in EVALS} for s in ("50", "100")}
          for c in conds}
    y, out = legend(0, conds)
    for i, (key, name) in enumerate(EVALS):
        y, part = panel(y, f"{'①②③'[i]} {name} NLL(nat)", conds, by, key, before,
                        "학습 step" if i == len(EVALS) - 1 else "")
        out += part
    return svg(out, y)


def main():
    run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    for name, content in (("08-05-tradeoff.svg", tradeoff(run)), ("08-05-curves.svg", curves(run))):
        (out / name).write_text(content, encoding="utf-8")
        print(name, len(content))


if __name__ == "__main__":
    main()
