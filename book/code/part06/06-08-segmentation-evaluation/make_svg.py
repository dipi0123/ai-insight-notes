"""6.8장의 그림 세 장을 SVG로 쓴다(matplotlib 없이). 값은 metrics.py·pq.py의 손 계산 함수에서 가져온다.

  06-08-mask-iou.svg      §1.2: 4×4 정답·예측 mask의 TP·FP·FN 칸과 두 경계 box
  06-08-aggregation.svg   §2.3: 이미지마다 평균과 데이터 전체 누적의 mIoU
  06-08-pq-matching.svg   §4.3: 8×8 panoptic 정답·예측과 IoU > 0.5 matching
사용: python make_svg.py 출력_폴더   (기본은 저장소의 book/figures)
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from metrics import box_iou, mask_iou, two_aggregations   # noqa: E402
from pq import hand as pq_hand                               # noqa: E402
from shapes import mask_box                                  # noqa: E402

FONT = 'font-family="sans-serif" font-size="14"'
C_TP, C_FP, C_FN, C_TN = "#4a7fc1", "#e8a33d", "#c94c4c", "#f2f2f2"


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT}>\n'
            f'<rect width="{w}" height="{h}" fill="white"/>\n' + "\n".join(body) + "\n</svg>\n")


def text(x, y, s, anchor="start", weight="normal", fill="#222"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{s}</text>'


def fig_mask_iou():
    G = torch.zeros(4, 4, dtype=torch.bool)
    P = torch.zeros(4, 4, dtype=torch.bool)
    G[0:2, 0:3] = True
    G[2, 1] = True
    P[0:3, 1:3] = True
    s, x0, y0 = 44, 12, 12
    body = []
    for i in range(4):
        for j in range(4):
            g, p = bool(G[i, j]), bool(P[i, j])
            col, lab = (C_TP, "TP") if g and p else (C_FP, "FP") if p else (C_FN, "FN") if g else (C_TN, "")
            body.append(f'<rect x="{x0 + j * s}" y="{y0 + i * s}" width="{s}" height="{s}" fill="{col}" stroke="#888"/>')
            if lab:
                body.append(text(x0 + j * s + s / 2, y0 + i * s + s / 2 + 5, lab, "middle", "bold", "white"))
    for m, dash, colr in ((G, "6,4", "#222"), (P, "2,3", "#222")):
        x1, y1, x2, y2 = mask_box(m)
        body.append(f'<rect x="{x0 + x1 * s - 3}" y="{y0 + y1 * s - 3}" width="{(x2 - x1) * s + 6}" '
                    f'height="{(y2 - y1) * s + 6}" fill="none" stroke="{colr}" stroke-width="2" stroke-dasharray="{dash}"/>')
    lx = x0 + 4 * s + 20
    rows = [("TP 정답·예측", C_TP), ("FN 정답만", C_FN), ("FP 예측만", C_FP), ("TN 둘 다 아님", C_TN)]
    for k, (lab, col) in enumerate(rows):
        body.append(f'<rect x="{lx}" y="{y0 + k * 26}" width="16" height="16" fill="{col}" stroke="#888"/>')
        body.append(text(lx + 22, y0 + k * 26 + 13, lab))
    body.append(f'<line x1="{lx}" y1="{y0 + 118}" x2="{lx + 30}" y2="{y0 + 118}" stroke="#222" stroke-width="2" stroke-dasharray="6,4"/>')
    body.append(text(lx + 36, y0 + 123, "정답 box"))
    body.append(f'<line x1="{lx}" y1="{y0 + 142}" x2="{lx + 30}" y2="{y0 + 142}" stroke="#222" stroke-width="2" stroke-dasharray="2,3"/>')
    body.append(text(lx + 36, y0 + 147, "예측 box"))
    mi = mask_iou(G, P).item()
    bi = box_iou(mask_box(G), mask_box(P))
    yb = y0 + 4 * s + 26
    body.append(text(x0, yb, f"mask IoU = 5 / 8 = {mi:.3f}"))
    body.append(text(x0, yb + 22, f"box IoU = 6 / 9 = {bi:.3f}"))
    return svg(360, yb + 34, body)


def fig_aggregation():
    a = two_aggregations()
    vals = [("이미지 A의 IoU", a["이미지별 물체 IoU"][0], C_TP), ("이미지 B의 IoU", a["이미지별 물체 IoU"][1], C_TP),
            ("이미지마다 평균", a["이미지 평균"], C_FP), ("칸을 더해 한 번에", a["데이터 전체 누적"], C_FN)]
    x0, w, body = 130, 200, []
    for k, (lab, v, col) in enumerate(vals):
        y = 14 + k * 38 + (12 if k >= 2 else 0)
        body.append(text(x0 - 8, y + 17, lab, "end"))
        body.append(f'<rect x="{x0}" y="{y}" width="{w * v:.1f}" height="24" fill="{col}"/>')
        body.append(text(x0 + w * v + 4, y + 17, f"{v:.3f}"))
    body.append(f'<line x1="{x0}" y1="8" x2="{x0}" y2="182" stroke="#444"/>')
    body.append(text(10, 206, "A: 물체 100픽셀, TP 90 · FP 10 · FN 10"))
    body.append(text(10, 228, "B: 물체 10픽셀, TP 2 · FP 0 · FN 8"))
    return svg(360, 240, body)


def fig_pq():
    gt, pr, tp, fp, fn, r = pq_hand()
    s, gap, y0 = 20, 20, 30
    xs = (10, 10 + 8 * s + gap)
    pal = {0: "#f2f2f2", 1001: "#4a7fc1", 1002: "#7fb069", 1003: "#c94c4c"}
    names = {"g": {1001: "g1", 1002: "g2", 1003: "g3"}, "p": {1001: "p1", 1002: "p2", 1003: "p3"}}
    body = [text(xs[0] + 4 * s, 20, "정답", "middle", "bold"), text(xs[1] + 4 * s, 20, "예측", "middle", "bold")]
    for x0, m, tag in ((xs[0], gt, "g"), (xs[1], pr, "p")):
        for i in range(8):
            for j in range(8):
                v = int(m[i, j])
                body.append(f'<rect x="{x0 + j * s}" y="{y0 + i * s}" width="{s}" height="{s}" fill="{pal[v]}" stroke="#bbb"/>')
        for v, name in names[tag].items():
            ij = (m == v).nonzero().float().mean(0)
            body.append(text(x0 + (ij[1].item() + 0.5) * s, y0 + (ij[0].item() + 0.5) * s + 5, name, "middle", "bold", "white"))
    yb = y0 + 8 * s + 24
    th = r["per_class"][1]
    lines = [f"p1–g1 IoU 12/20 = {tp[1][1]:.2f} → TP",
             f"p2–g2 IoU 9/12 = {tp[2][1]:.2f} → TP",
             "p3 쌍 없음 → FP, g3 쌍 없음 → FN",
             f"SQ {th['SQ']:.3f} × RQ {th['RQ']:.3f} = PQ {th['PQ']:.3f}"]
    for k, line in enumerate(lines):
        body.append(text(10, yb + k * 22, line))
    return svg(360, yb + 3 * 22 + 12, body)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, f in (("06-08-mask-iou.svg", fig_mask_iou), ("06-08-aggregation.svg", fig_aggregation),
                    ("06-08-pq-matching.svg", fig_pq)):
        (out / name).write_text(f(), encoding="utf-8")
        print("썼다", out / name)
