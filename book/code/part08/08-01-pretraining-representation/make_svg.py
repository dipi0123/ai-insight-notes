"""8.1장 그림 하나를 matplotlib 없이 SVG로 쓴다.

python make_svg.py e1.json 출력폴더
- 08-01-probe-layers.svg: probe_tokens.py --json의 layer별 linear probe 정확도.
  ① 이전 token, ② 다음 token. 선은 seed 5개의 평균, 세로 막대는 seed 사이의 최솟값~최댓값,
  점선은 majority baseline(seed 평균).
"""
import json
import sys
from pathlib import Path

W = 340
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, ORANGE, GRAY, LIGHT = "#2b6cb0", "#dd6b20", "#4a5568", "#cbd5e0"


def text(x, y, s, anchor="start", color="black", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}" {extra}>{s}</text>'


def panel(body, top, title, data, layers, seeds, target):
    left, right, h = 44, W - 12, 150
    bottom = top + h

    def xpos(l):
        return left + l / 30 * (right - left)

    def ypos(v):
        return bottom - v * h

    body.append(text(left - 34, top - 12, title))
    for v in (0.0, 0.5, 1.0):
        body.append(f'<line x1="{left}" y1="{ypos(v):.1f}" x2="{right}" y2="{ypos(v):.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, ypos(v) + 5, f"{v:.1f}", "end", GRAY))
    for l in (0, 6, 12, 18, 24, 30):
        body.append(text(xpos(l), bottom + 20, str(l), "middle", GRAY))
    maj = sum(data[s][i][target]["majority"] for s in seeds for i in ("pre", "rand")) / (2 * len(seeds))
    body.append(f'<line x1="{left}" y1="{ypos(maj):.1f}" x2="{right}" y2="{ypos(maj):.1f}" '
                f'stroke="{GRAY}" stroke-dasharray="4 3"/>')
    for init, color in (("pre", BLUE), ("rand", ORANGE)):
        acc = [[data[s][init][target]["acc"][j] for s in seeds] for j in range(len(layers))]
        pts = " ".join(f"{xpos(l):.1f},{ypos(sum(a) / len(a)):.1f}" for l, a in zip(layers, acc))
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        for l, a in zip(layers, acc):
            body.append(f'<line x1="{xpos(l):.1f}" y1="{ypos(min(a)):.1f}" x2="{xpos(l):.1f}" '
                        f'y2="{ypos(max(a)):.1f}" stroke="{color}" stroke-width="2"/>')
            body.append(f'<circle cx="{xpos(l):.1f}" cy="{ypos(sum(a) / len(a)):.1f}" r="2.5" fill="{color}"/>')
    return bottom


def probe_layers(e1):
    layers, data = e1["layers"], e1["res"]
    seeds = sorted(data, key=int)
    body = [text(10, 20, "pre-trained weight", color=BLUE), text(170, 20, "무작위 초기화", color=ORANGE),
            f'<line x1="10" y1="38" x2="34" y2="38" stroke="{GRAY}" stroke-dasharray="4 3"/>',
            text(40, 43, "majority baseline", color=GRAY)]
    b1 = panel(body, 86, "① 이전 token", data, layers, seeds, "이전")
    b2 = panel(body, b1 + 68, "② 다음 token", data, layers, seeds, "다음")
    body.append(text((44 + W - 12) / 2, b2 + 42, "layer(hidden_states 번호)", "middle"))
    h = b2 + 54
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}">\n'
            f'<rect width="{W}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def main():
    e1 = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    content = probe_layers(e1)
    (out / "08-01-probe-layers.svg").write_text(content, encoding="utf-8")
    print("08-01-probe-layers.svg", len(content))


if __name__ == "__main__":
    main()
