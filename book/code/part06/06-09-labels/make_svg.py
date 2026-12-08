"""6.9장의 그림 셋을 만든다(matplotlib 없이). 글자 14px 이상, viewBox 폭 360.

- 06-09-formats.svg     : 같은 원 하나(반지름 6.3, 중심 (8, 8))의 box·polygon(정 12각형)·mask. formats.py로 계산
- 06-09-eval-noise.svg  : §4 평가 label 오류의 종류·비율별 AP50(seed 평균). eval_noise.py --json의 결과
- 06-09-train-noise.svg : §5 학습 label 조건별 test AP50·AP75(seed 평균과 범위). train_noise.py --json의 결과

  python make_svg.py --eval eval.json --train train_seed5.json … --out 그림_폴더
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from formats import circle_poly, mask_to_box, rasterize
from shapes import shape_mask

BLUE, ORANGE, GREEN, GRAY = "#0072b2", "#d55e00", "#009e73", "#999999"


def head(w, h):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="sans-serif" font-size="14">',
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>']


def formats(out):
    r, cx, cy, n, grid = 6.3, 8.0, 8.0, 12, 16
    m = shape_mask(1, r, cx, cy)[:grid, :grid]
    poly = circle_poly(r, cx, cy, n)
    pm = rasterize(poly, grid, grid)
    box = mask_to_box(m)
    cell, gap, top = 6.5, 16, 40
    w = 3 * grid * cell + 2 * gap + 20
    h = top + grid * cell + 60
    s = head(w, h)
    titles = ["box", f"polygon({n}각형)", "mask"]
    for p in range(3):
        x0 = 10 + p * (grid * cell + gap)
        s.append(f'<text x="{x0 + grid * cell / 2:.1f}" y="26" text-anchor="middle">{titles[p]}</text>')
        for i in range(grid):
            for j in range(grid):
                fill = "#ffffff"
                if p == 2 and m[i, j]:
                    fill = BLUE
                if p == 1 and pm[i, j]:
                    fill = "#cfe3f3"
                s.append(f'<rect x="{x0 + j * cell:.1f}" y="{top + i * cell:.1f}" width="{cell}" height="{cell}" fill="{fill}" stroke="#e0e0e0" stroke-width="0.5"/>')
        s.append(f'<circle cx="{x0 + cx * cell:.1f}" cy="{top + cy * cell:.1f}" r="{r * cell:.1f}" fill="none" stroke="{GRAY}" stroke-dasharray="3,2"/>')
        if p == 0:
            x1, y1, x2, y2 = box
            s.append(f'<rect x="{x0 + x1 * cell:.1f}" y="{top + y1 * cell:.1f}" width="{(x2 - x1) * cell:.1f}" height="{(y2 - y1) * cell:.1f}" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
        if p == 1:
            pts = " ".join(f"{x0 + x * cell:.1f},{top + y * cell:.1f}" for x, y in poly)
            s.append(f'<polygon points="{pts}" fill="none" stroke="{ORANGE}" stroke-width="2"/>')
            for x, y in poly:
                s.append(f'<circle cx="{x0 + x * cell:.1f}" cy="{top + y * cell:.1f}" r="2.5" fill="{ORANGE}"/>')
    labels = ["숫자 4개", f"숫자 {2 * n}개", f"{int(m.sum())}/{grid * grid}칸"]
    for p in range(3):
        x0 = 10 + p * (grid * cell + gap)
        s.append(f'<text x="{x0 + grid * cell / 2:.1f}" y="{top + grid * cell + 24:.1f}" text-anchor="middle">{labels[p]}</text>')
    s.append("</svg>")
    (out / "06-09-formats.svg").write_text("\n".join(s) + "\n")
    return box, int(m.sum()), int(pm.sum()), int((m & pm).sum()), int((m | pm).sum())


def eval_noise(path, out):
    d = json.loads(Path(path).read_text())
    rates, res = d["rates"], d["results"]
    kinds = [("빠뜨리기", BLUE), ("class 바꾸기", ORANGE), ("두 번 적기", GREEN)]
    w, h = 360, 380
    x0, y0, pw, ph = 62, 270, 270, 230
    s = head(w, h)
    lo = 0.4
    X = lambda r: x0 + r / 0.3 * pw
    Y = lambda a: y0 - (a - lo) / (1 - lo) * ph
    s.append(f'<line x1="{x0}" y1="{y0}" x2="{x0 + pw}" y2="{y0}" stroke="#333"/>')
    s.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 - ph}" stroke="#333"/>')
    for r in rates:
        s.append(f'<text x="{X(r):.1f}" y="{y0 + 20}" text-anchor="middle">{int(round(r * 100))}%</text>')
    for k in range(7):
        a = lo + k * 0.1
        s.append(f'<line x1="{x0}" y1="{Y(a):.1f}" x2="{x0 + pw}" y2="{Y(a):.1f}" stroke="#e5e5e5"/>')
        s.append(f'<text x="{x0 - 8}" y="{Y(a) + 5:.1f}" text-anchor="end">{a:.1f}</text>')
    s.append(f'<text x="{x0 + pw / 2}" y="{y0 + 42}" text-anchor="middle">오류를 심은 정답 비율</text>')
    s.append(f'<text x="14" y="{y0 - ph / 2}" text-anchor="middle" transform="rotate(-90 14 {y0 - ph / 2})">AP50</text>')
    means = {}
    for kind, color in kinds:
        m = [statistics.mean(x["AP50"] for x in res[f"{kind}|{r}"]) for r in rates]
        means[kind] = m
        s.append('<polyline points="' + " ".join(f"{X(r):.1f},{Y(a):.1f}" for r, a in zip(rates, m)) +
                 f'" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for r, a in zip(rates, m):
            s.append(f'<circle cx="{X(r):.1f}" cy="{Y(a):.1f}" r="4" fill="{color}"/>')
    for k, (kind, color) in enumerate(kinds):
        y = y0 + 66 + (k // 2) * 24
        x = 20 + (k % 2) * 170
        s.append(f'<line x1="{x}" y1="{y - 5}" x2="{x + 24}" y2="{y - 5}" stroke="{color}" stroke-width="3"/>')
        s.append(f'<text x="{x + 30}" y="{y}">{kind}</text>')
    s.append("</svg>")
    (out / "06-09-eval-noise.svg").write_text("\n".join(s) + "\n")
    return means


def train_noise(paths, out):
    res = {}
    for p in paths:
        res.update(json.loads(Path(p).read_text()))
    seeds = sorted(res)
    conds = list(res[seeds[0]])
    w, h = 360, 330
    x0, y0, pw, ph = 56, 250, 290, 210
    s = head(w, h)
    Y = lambda a: y0 - a * ph
    s.append(f'<line x1="{x0}" y1="{y0}" x2="{x0 + pw}" y2="{y0}" stroke="#333"/>')
    s.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 - ph}" stroke="#333"/>')
    for k in range(6):
        a = k * 0.2
        s.append(f'<line x1="{x0}" y1="{Y(a):.1f}" x2="{x0 + pw}" y2="{Y(a):.1f}" stroke="#e5e5e5"/>')
        s.append(f'<text x="{x0 - 8}" y="{Y(a) + 5:.1f}" text-anchor="end">{a:.1f}</text>')
    s.append(f'<text x="14" y="{y0 - ph / 2}" text-anchor="middle" transform="rotate(-90 14 {y0 - ph / 2})">test AP</text>')
    names = {"깨끗한 label": "깨끗함", "빠뜨리기 30%": "빠뜨리기", "box 흔들기 ±3": "흔들기 ±3"}
    gw = pw / len(conds)
    stats = {}
    for c, cond in enumerate(conds):
        gx = x0 + c * gw
        s.append(f'<text x="{gx + gw / 2:.1f}" y="{y0 + 22}" text-anchor="middle">{names.get(cond, cond)}</text>')
        for k, (key, color) in enumerate((("AP50", BLUE), ("AP75", ORANGE))):
            v = [res[sd][cond]["summary"][key] for sd in seeds]
            m = statistics.mean(v)
            stats[(cond, key)] = (m, min(v), max(v))
            bx = gx + 14 + k * 34
            s.append(f'<rect x="{bx:.1f}" y="{Y(m):.1f}" width="30" height="{y0 - Y(m):.1f}" fill="{color}"/>')
            s.append(f'<line x1="{bx + 15:.1f}" y1="{Y(min(v)):.1f}" x2="{bx + 15:.1f}" y2="{Y(max(v)):.1f}" stroke="#222" stroke-width="1.5"/>')
            s.append(f'<line x1="{bx + 9:.1f}" y1="{Y(min(v)):.1f}" x2="{bx + 21:.1f}" y2="{Y(min(v)):.1f}" stroke="#222" stroke-width="1.5"/>')
            s.append(f'<line x1="{bx + 9:.1f}" y1="{Y(max(v)):.1f}" x2="{bx + 21:.1f}" y2="{Y(max(v)):.1f}" stroke="#222" stroke-width="1.5"/>')
    for k, (key, color) in enumerate((("AP50", BLUE), ("AP75", ORANGE))):
        x = 70 + k * 110
        s.append(f'<rect x="{x}" y="{y0 + 44}" width="16" height="16" fill="{color}"/>')
        s.append(f'<text x="{x + 22}" y="{y0 + 57}">{key}</text>')
    s.append("</svg>")
    (out / "06-09-train-noise.svg").write_text("\n".join(s) + "\n")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    print("formats: box, mask 픽셀, polygon 픽셀, 교집합, 합집합", formats(out))
    if args.eval:
        print("eval-noise: AP50 평균", {k: [round(v, 4) for v in m] for k, m in eval_noise(args.eval, out).items()})
    if args.train:
        for k, v in train_noise(args.train, out).items():
            print("train-noise:", k, "평균·최소·최대", [round(x, 4) for x in v])


if __name__ == "__main__":
    main()
