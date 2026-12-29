"""8.4장 그림 둘을 matplotlib 없이 SVG로 쓴다.

python make_svg.py e1.json e2.json 출력폴더
- 08-04-repetition.svg: rep_train.py --json. 반복 횟수 k마다 ① 공통 64창 NLL ② val NLL.
- 08-04-mixture.svg: mix_train.py --json. B 행 수 n_B마다 ① A val·B val NLL ② B val − B train.
점은 seed 셋의 평균, 세로 선은 최솟값~최댓값이다.
"""
import json
import sys
from pathlib import Path

W = 340
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, ORANGE, GRAY, LIGHT = "#2b6cb0", "#dd6b20", "#4a5568", "#cbd5e0"


def text(x, y, s, anchor="start", color="black"):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}">{s}</text>'


def stats(rs, key):
    v = [r[key] for r in rs]
    return sum(v) / len(v), min(v), max(v)


def panel(top, title, xs, series, lo, hi, ticks, fmt, xlabel):
    """top부터 높이 200인 판 하나. series = [(색, [(평균, 최소, 최대)…])]. 다음 판이 시작할 y와 요소 목록."""
    left, right, h = 50, W - 14, 130
    y0 = top + 30
    bottom = y0 + h
    out = [text(10, top + 16, title)]

    def ypos(v):
        return bottom - (v - lo) / (hi - lo) * h

    for t in ticks:
        out.append(f'<line x1="{left}" y1="{ypos(t):.1f}" x2="{right}" y2="{ypos(t):.1f}" stroke="{LIGHT}"/>')
        out.append(text(left - 6, ypos(t) + 5, f"{t:{fmt}}", "end", GRAY))
    gw = (right - left) / len(xs)
    cx = [left + gw * (i + 0.5) for i in range(len(xs))]
    for j, (color, vals) in enumerate(series):
        dx = (j - (len(series) - 1) / 2) * 6
        pts = " ".join(f"{c + dx:.1f},{ypos(m):.1f}" for c, (m, _, _) in zip(cx, vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        for c, (m, a, b) in zip(cx, vals):
            out.append(f'<line x1="{c + dx:.1f}" y1="{ypos(a):.1f}" x2="{c + dx:.1f}" y2="{ypos(b):.1f}" '
                       f'stroke="black" stroke-width="1.5"/>')
            out.append(f'<circle cx="{c + dx:.1f}" cy="{ypos(m):.1f}" r="4" fill="{color}"/>')
    for c, x in zip(cx, xs):
        out.append(text(c, bottom + 20, x, "middle", GRAY))
    out.append(text((left + right) / 2, bottom + 42, xlabel, "middle"))
    return bottom + 62, out


def svg(body, hgt):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {hgt}" width="{W}" height="{hgt}">\n'
            f'<rect width="{W}" height="{hgt}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def repetition(run):
    res = run["results"]
    ks = sorted({r["k"] for r in res})
    by = {k: [r for r in res if r["k"] == k] for k in ks}
    xs = [f"k={k}" for k in ks]
    xl = "반복 횟수 k(반복 몫 12.5%는 같다)"
    y, a = panel(0, "① 공통 64창 NLL(nat)", xs, [(BLUE, [stats(by[k], "common_nll") for k in ks])],
                 1.0, 3.5, (1.0, 1.5, 2.0, 2.5, 3.0, 3.5), ".1f", xl)
    y, b = panel(y, "② TinyStories val NLL(nat)", xs, [(ORANGE, [stats(by[k], "val_nll") for k in ks])],
                 3.10, 3.30, (3.10, 3.15, 3.20, 3.25, 3.30), ".2f", xl)
    return svg(a + b, y)


def mixture(run):
    res = run["results"]
    nbs = sorted({r["n_b"] for r in res})
    by = {n: [r for r in res if r["n_b"] == n] for n in nbs}
    xs = [f"{n}" for n in nbs]
    xl = "batch 32행 가운데 B 행 수 n_B"
    legend = [f'<rect x="10" y="9" width="14" height="14" fill="{BLUE}"/>', text(30, 21, "A val(7부 원고)"),
              f'<rect x="170" y="9" width="14" height="14" fill="{ORANGE}"/>', text(190, 21, "B val(책 코드)")]
    y, a = panel(30, "① val NLL(nat)", xs, [(BLUE, [stats(by[n], "A_val") for n in nbs]),
                                             (ORANGE, [stats(by[n], "B_val") for n in nbs])],
                 2.5, 5.0, (2.5, 3.0, 3.5, 4.0, 4.5, 5.0), ".1f", xl)
    y, b = panel(y, "② B val − B train(nat)", xs, [(ORANGE, [stats(by[n], "B_gap") for n in nbs])],
                 -0.2, 0.8, (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8), ".1f", xl)
    return svg(legend + a + b, y)


def main():
    e1 = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    e2 = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out = Path(sys.argv[3])
    for name, content in (("08-04-repetition.svg", repetition(e1)), ("08-04-mixture.svg", mixture(e2))):
        (out / name).write_text(content, encoding="utf-8")
        print(name, len(content))


if __name__ == "__main__":
    main()
