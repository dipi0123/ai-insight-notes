"""7.4장의 그림 셋을 실행 결과 JSON에서 그린다(matplotlib 없이 SVG를 직접 쓴다).

python make_svg.py markov.json perplexity.json multiple_choice.json 출력폴더
  07-04-markov.svg   seed마다 참 모델·bigram·unigram의 perplexity와 exp(entropy rate)
  07-04-windows.svg  window·stride별 전체 perplexity와 갈래별 bits per byte
  07-04-scoring.svg  채점 규칙별 정답률(갈래별 맞힌 수)과 규칙 쌍의 정답률 차이 95% 구간
"""
import json
import sys
from pathlib import Path

W = 380
FONT = 'font-family="sans-serif" font-size="14"'
INK, GRID, BLUE, ORANGE, GRAY, GREEN = "#222", "#ccc", "#1f77b4", "#e6730f", "#888", "#2a9d4b"


def text(x, y, s, anchor="start", color=INK, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}">{s}</text>')


def svg(height, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}">'
            f'<rect width="{W}" height="{height}" fill="white"/>' + "".join(body) + "</svg>\n")


def markov(rows):
    left, right, top, bottom = 52, W - 12, 34, 250
    lo, hi = 5.0, 8.2
    y = lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top)
    body = [text(8, 20, "Markov 원천의 perplexity(seed 5~9)", weight="bold")]
    for v in (5, 6, 7, 8):
        body.append(f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}"/>')
        body.append(text(left - 6, y(v) + 5, f"{v}", "end"))
    body.append(f'<line x1="{left}" x2="{right}" y1="{y(8):.1f}" y2="{y(8):.1f}" stroke="{GRAY}" stroke-dasharray="5 4"/>')
    step = (right - left) / len(rows)
    for i, r in enumerate(rows):
        cx = left + step * (i + 0.5)
        body.append(f'<line x1="{cx - 16:.1f}" x2="{cx + 16:.1f}" y1="{y(r["exp_H"]):.1f}" y2="{y(r["exp_H"]):.1f}" '
                    f'stroke="{INK}" stroke-width="2"/>')
        body.append(f'<circle cx="{cx - 6:.1f}" cy="{y(r["참 모델"]["ppl"]):.1f}" r="5" fill="{BLUE}"/>')
        body.append(f'<circle cx="{cx + 6:.1f}" cy="{y(r["bigram"]["ppl"]):.1f}" r="5" fill="none" stroke="{ORANGE}" stroke-width="2"/>')
        body.append(f'<rect x="{cx - 5:.1f}" y="{y(r["unigram"]["ppl"]) - 5:.1f}" width="10" height="10" fill="{GREEN}"/>')
        body.append(text(cx, bottom + 20, f'{r["seed"]}', "middle"))
    body.append(text((left + right) / 2, bottom + 40, "데이터 seed", "middle"))
    ly = bottom + 64
    body += [f'<circle cx="20" cy="{ly - 5}" r="5" fill="{BLUE}"/>', text(30, ly, "참 모델"),
             f'<circle cx="104" cy="{ly - 5}" r="5" fill="none" stroke="{ORANGE}" stroke-width="2"/>', text(114, ly, "bigram"),
             f'<rect x="186" y="{ly - 10}" width="10" height="10" fill="{GREEN}"/>', text(202, ly, "unigram")]
    ly += 24
    body += [f'<line x1="12" x2="36" y1="{ly - 5}" y2="{ly - 5}" stroke="{INK}" stroke-width="2"/>', text(42, ly, "exp(entropy rate)"),
             f'<line x1="186" x2="210" y1="{ly - 5}" y2="{ly - 5}" stroke="{GRAY}" stroke-dasharray="5 4"/>', text(216, ly, "uniform 8")]
    return svg(ly + 14, body)


def windows(res):
    names = list(res)
    short = {"window 256": "256", "window 1024": "1,024", "window 1024 stride 256": "1,024 / 256"}
    colors = [GRAY, BLUE, ORANGE]
    body = [text(8, 20, "전체 token당 perplexity", weight="bold")]
    left, right = 110, W - 60
    vmax = 8.0
    for i, n in enumerate(names):
        yy = 36 + i * 28
        v = res[n]["전체"]["ppl"]
        body.append(text(left - 8, yy + 15, short[n], "end"))
        body.append(f'<rect x="{left}" y="{yy}" width="{(right - left) * v / vmax:.1f}" height="20" fill="{colors[i]}"/>')
        body.append(text(left + (right - left) * v / vmax + 6, yy + 15, f"{v:.2f}"))
    top = 36 + 3 * 28 + 30
    body.append(text(8, top, "bits per byte", weight="bold"))
    vmax = 2.0
    for g, part in enumerate(["한국어", "영어", "전체"]):
        y0 = top + 14 + g * 92
        body.append(text(8, y0 + 14, f"{part} token", weight="bold"))
        for i, n in enumerate(names):
            yy = y0 + 22 + i * 22
            v = res[n][part]["bpb"]
            body.append(text(left - 8, yy + 13, short[n], "end"))
            body.append(f'<rect x="{left}" y="{yy}" width="{(right - left) * v / vmax:.1f}" height="16" fill="{colors[i]}"/>')
            body.append(text(left + (right - left) * v / vmax + 6, yy + 13, f"{v:.3f}"))
    h = top + 14 + 3 * 92 + 6
    body.append(text(8, h, "막대 이름: window / stride(같으면 생략)"))
    return svg(h + 12, body)


def scoring(mc):
    rules = list(mc["accuracy"])
    colors = {"S": GREEN, "L": ORANGE, "M": BLUE}
    left, right = 110, W - 16
    body = [text(8, 20, "규칙별 맞힌 수(30문항)", weight="bold")]
    unit = (right - left) / 30
    for i, r in enumerate(rules):
        yy = 34 + i * 30
        body.append(text(left - 8, yy + 16, r, "end"))
        x = left
        for g in "SLM":
            k = mc["by_group"][r][g]
            body.append(f'<rect x="{x:.1f}" y="{yy}" width="{unit * k:.1f}" height="22" fill="{colors[g]}"/>')
            if k:
                body.append(text(x + unit * k / 2, yy + 16, f"{k}", "middle", "white", "bold"))
            x += unit * k
    ly = 34 + 3 * 30 + 16
    xs = 20
    for g, label in [("S", "S 정답이 가장 짧다"), ("L", "L 가장 길다"), ("M", "M 그 사이")]:
        body.append(f'<rect x="{xs}" y="{ly - 11}" width="12" height="12" fill="{colors[g]}"/>')
        body.append(text(xs + 16, ly, label))
        xs += 16 + 14 * len(label) * 0.62 + 18
    top = ly + 34
    body.append(text(8, top, "정답률 차이(뒤 − 앞), 95% 구간", weight="bold"))
    lo, hi = -0.4, 0.4
    xp = lambda v: 40 + (v - lo) / (hi - lo) * (W - 80)
    pairs = list(mc["pairs"].items())
    axis_y = top + 24 + len(pairs) * 56
    body.append(f'<line x1="{xp(0):.1f}" x2="{xp(0):.1f}" y1="{top + 12}" y2="{axis_y}" stroke="{GRAY}" stroke-dasharray="4 3"/>')
    for i, (name, p) in enumerate(pairs):
        yy = top + 30 + i * 56
        body.append(text(xp(lo), yy, name))
        body.append(f'<line x1="{xp(p["lo"]):.1f}" x2="{xp(p["hi"]):.1f}" y1="{yy + 16}" y2="{yy + 16}" stroke="{INK}" stroke-width="2"/>')
        body.append(f'<circle cx="{xp(p["diff"]):.1f}" cy="{yy + 16}" r="5" fill="{BLUE}"/>')
    for v in (-0.4, -0.2, 0, 0.2, 0.4):
        body.append(text(xp(v), axis_y + 18, f"{v:+.1f}" if v else "0", "middle"))
    return svg(axis_y + 28, body)


def main():
    m, p, mc, out = sys.argv[1:5]
    load = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))
    out = Path(out)
    (out / "07-04-markov.svg").write_text(markov(load(m)), encoding="utf-8")
    (out / "07-04-windows.svg").write_text(windows(load(p)), encoding="utf-8")
    (out / "07-04-scoring.svg").write_text(scoring(load(mc)), encoding="utf-8")


if __name__ == "__main__":
    main()
