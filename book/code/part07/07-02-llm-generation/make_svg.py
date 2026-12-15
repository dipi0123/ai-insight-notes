"""7.2장 그림 셋을 matplotlib 없이 SVG로 쓴다.

python make_svg.py kv.json copy.json 출력폴더
- 07-02-cache-steps.svg: prompt 8 token, 새 token 6개일 때 step마다 계산하는 위치와 cache에서 읽는 위치(계산만)
- 07-02-time.svg: kv_cache_smollm2.py --json의 T0별 시간 중앙값, (가) cache 없음과 (나) cache 루프
- 07-02-copy.svg: exposure_copy.py --json의 seed별 첫 오류 뒤 정확도, (ㄱ) 정답 접두사와 (ㄴ) 자기 접두사
"""
import json
import math
import statistics
import sys
from pathlib import Path

W = 400
FONT = 'font-family="sans-serif" font-size="14"'
BLUE, ORANGE, GRAY, LIGHT = "#2b6cb0", "#dd6b20", "#4a5568", "#cbd5e0"


def svg(h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}">\n'
            f'<rect width="{W}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, anchor="start", color="black", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" {FONT} text-anchor="{anchor}" fill="{color}" {extra}>{s}</text>'


def cache_steps():
    T0, N, cell = 8, 6, 10
    body = []
    panels = [("① cache 없음", 20, False), ("② KV cache", 210, True)]
    top = 50
    for title, x0, cached in panels:
        body.append(text(x0, 24, title))
        for s in range(N):                              # step s: 길이 T0 + s인 열의 다음 token을 만든다
            y = top + s * (cell + 10)
            length = T0 + s
            for p in range(length):
                if not cached or s == 0 or p == length - 1:
                    fill = ORANGE                       # 이번 step에 계산(projection·FFN)
                else:
                    fill = LIGHT                        # cache에서 key·value를 읽기만 한다
                body.append(f'<rect x="{x0 + p * cell:.1f}" y="{y}" width="{cell - 2}" height="{cell}" fill="{fill}"/>')
            fed = length if (not cached or s == 0) else 1
            body.append(text(x0 + 13 * cell + 6, y + cell - 1, str(fed), color=GRAY))
    y = top + N * (cell + 10) + 14
    total_a = sum(T0 + s for s in range(N))
    total_b = T0 + (N - 1)
    body.append(text(20 + 13 * cell + 6, y + 4, f"합 {total_a}", color=GRAY))
    body.append(text(210 + 13 * cell + 6, y + 4, f"합 {total_b}", color=GRAY))
    y += 30
    body.append(f'<rect x="20" y="{y - 12}" width="12" height="12" fill="{ORANGE}"/>')
    body.append(text(38, y, "넣어서 계산하는 위치"))
    body.append(f'<rect x="210" y="{y - 12}" width="12" height="12" fill="{LIGHT}"/>')
    body.append(text(228, y, "cache에서 읽는 위치"))
    body.append(text(20, top - 10, "줄 = step, 칸 = 위치, 오른쪽 수 = 넣는 token 수", color=GRAY, extra=""))
    return svg(y + 14, body)


def time_plot(kv):
    T0s = sorted(kv, key=int)
    med = {k: [statistics.median(kv[t]["times"][k]) for t in T0s] for k in ("no_cache", "cache")}
    left, right, top, bottom = 62, W - 20, 30, 250
    lo, hi = math.log10(0.1), math.log10(100)

    def ypos(v):
        return bottom - (math.log10(v) - lo) / (hi - lo) * (bottom - top)

    xs = [left + 40 + i * (right - left - 80) / (len(T0s) - 1) for i in range(len(T0s))]
    body = [f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{GRAY}"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="{GRAY}"/>']
    for v in (0.1, 1, 10, 100):
        y = ypos(v)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, y + 5, f"{v:g}", "end", GRAY))
    for x, t in zip(xs, T0s):
        body.append(text(x, bottom + 20, f"{int(t):,}", "middle"))
    body.append(text((left + right) / 2, bottom + 42, "prompt 길이 T0 (새 token 32개)", "middle"))
    body.append(text(16, (top + bottom) / 2, "초", "middle", extra=f'transform="rotate(-90 16 {(top + bottom) / 2})"'))
    for key, color, label, dy in (("no_cache", ORANGE, "(가) cache 없음", -10), ("cache", BLUE, "(나) KV cache", 20)):
        pts = [(x, ypos(v)) for x, v in zip(xs, med[key])]
        body.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
            color, " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)))
        for (x, y), v in zip(pts, med[key]):
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            body.append(text(x, y + dy, f"{v:.2f}", "middle", color))
        body.append(text(left + 8, top + (14 if key == "no_cache" else 32), label, color=color))
    return svg(bottom + 56, body)


def copy_plot(cp):
    seeds = sorted(cp, key=int)
    left, right, top, bottom = 50, W - 16, 46, 230
    body = [f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="{GRAY}"/>']
    for v in (0, 0.5, 1.0):
        y = bottom - v * (bottom - top)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{LIGHT}"/>')
        body.append(text(left - 6, y + 5, f"{v:g}", "end", GRAY))
    group = (right - left) / len(seeds)
    bw = group * 0.32
    for i, s in enumerate(seeds):
        gx = left + i * group + group / 2
        for j, (key, color) in enumerate((("acc_tf", BLUE), ("acc_own", ORANGE))):
            v = cp[s][key]
            x = gx - bw + j * bw
            y = bottom - v * (bottom - top)
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{bottom - y:.1f}" fill="{color}"/>')
            body.append(text(x + bw / 2 - 1, y - 4, f"{v:.2f}", "middle", color))
        body.append(text(gx, bottom + 20, f"seed {s}", "middle"))
    body.append(f'<rect x="{left}" y="8" width="12" height="12" fill="{BLUE}"/>')
    body.append(text(left + 18, 20, "(ㄱ) 정답 접두사"))
    body.append(f'<rect x="{left + 160}" y="8" width="12" height="12" fill="{ORANGE}"/>')
    body.append(text(left + 178, 20, "(ㄴ) 자기 접두사"))
    return svg(bottom + 30, body)


def main():
    kv = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cp = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out = Path(sys.argv[3])
    for name, content in (("07-02-cache-steps.svg", cache_steps()), ("07-02-time.svg", time_plot(kv)),
                          ("07-02-copy.svg", copy_plot(cp))):
        (out / name).write_text(content, encoding="utf-8")
        print(name, len(content))


if __name__ == "__main__":
    main()
