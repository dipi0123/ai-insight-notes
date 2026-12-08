"""6.9장 §1: box·polygon·mask 세 label 형식 사이의 변환. 학습 없음.

- polygon → mask: 픽셀 중심에서 오른쪽으로 그은 반직선이 변과 만나는 횟수가 홀수면 안(even-odd)
- mask → box: 보이는 픽셀을 모두 품는 가장 작은 box xyxy(픽셀 경계, 정수 값). shapes.py의 mask_box와 같은 정의를 다른 방법으로 짠다
- shoelace 넓이: 꼭짓점 좌표로 polygon의 넓이

  python formats.py    # 생성 규칙의 정사각형·삼각형 대조, 원의 polygon 근사, train mask → box 대조, 넓이와 픽셀 수
"""
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from shapes import S, TRAIN_SEED, make_shapes, shape_mask


def rasterize(poly, h=S, w=S):
    """poly (P, 2) 꼭짓점 xy → (h, w) bool. 픽셀 (i, j)의 중심 (j + 0.5, i + 0.5)에서 even-odd 판정."""
    poly = torch.as_tensor(poly, dtype=torch.float64)
    px = (torch.arange(w, dtype=torch.float64) + 0.5)[None, :]          # (1, w)
    py = (torch.arange(h, dtype=torch.float64) + 0.5)[:, None]          # (h, 1)
    inside = torch.zeros(h, w, dtype=torch.bool)
    for (x1, y1), (x2, y2) in zip(poly.tolist(), poly.roll(-1, 0).tolist()):
        if y1 == y2:                                                    # 수평 변은 반직선과 만나지 않는다
            continue
        crosses = (y1 > py) != (y2 > py)                                # 변이 픽셀 중심의 높이를 가로지른다
        x_at = x1 + (py - y1) * (x2 - x1) / (y2 - y1)                   # 그 높이에서 변의 x
        inside ^= crosses & (px < x_at)                                  # 오른쪽에서 만나면 안팎이 바뀐다
    return inside


def mask_to_box(m):
    """(h, w) bool → [x1, y1, x2, y2]. True 픽셀이 없으면 None."""
    ij = m.nonzero()
    if len(ij) == 0:
        return None
    (i1, j1), (i2, j2) = ij.min(0).values.tolist(), ij.max(0).values.tolist()
    return [float(j1), float(i1), float(j2 + 1), float(i2 + 1)]


def shoelace(poly):
    """꼭짓점 (P, 2)로 둘러싼 polygon의 넓이(꼭짓점 순서가 시계든 반시계든 양수)."""
    p = torch.as_tensor(poly, dtype=torch.float64)
    q = p.roll(-1, 0)
    return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum().abs() / 2)


def square_poly(r, cx, cy):
    return [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]


def triangle_poly(r, cx, cy):
    """shapes.py의 삼각형: 꼭짓점 (cx, cy − r), 밑변 y = cy + r, 밑변 반폭 r."""
    return [(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)]


def circle_poly(r, cx, cy, n):
    """원에 내접하는 정 n각형."""
    return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def mask_iou(a, b):
    return (a & b).sum().item() / max(1, (a | b).sum().item())


def random_params(n, g):
    """생성 규칙과 같은 분포: r ~ U(3, 12), 중심 ~ U(r, 64 − r)."""
    r = torch.empty(n, dtype=torch.float64).uniform_(3, 12, generator=g)
    u = torch.rand(n, 2, generator=g, dtype=torch.float64)
    c = r[:, None] + u * (S - 2 * r[:, None])
    return r.tolist(), c[:, 0].tolist(), c[:, 1].tolist()


def main():
    t0 = time.perf_counter()
    print("torch", torch.__version__, "thread", torch.get_num_threads())

    poly = [(1.0, 1.0), (7.0, 2.0), (4.0, 6.0)]                         # 손 계산 예: 삼각형 하나
    m = rasterize(poly, 8, 8)
    print("손 계산 polygon", poly, "→ 픽셀", int(m.sum()), "· shoelace", shoelace(poly), "· box", mask_to_box(m))
    print(m.int())

    g = torch.Generator().manual_seed(0)
    for c, name, make in ((0, "정사각형", square_poly), (2, "삼각형", triangle_poly)):
        r, cx, cy = random_params(5000, g)
        diff = [int((rasterize(make(a, x, y)) ^ shape_mask(c, a, x, y)).sum()) for a, x, y in zip(r, cx, cy)]
        print(f"확인 1 {name} 5,000개: polygon을 rasterize한 mask와 shape_mask가 다른 픽셀 합 {sum(diff)}, 다른 물체 {sum(d > 0 for d in diff)}개")
        if c == 2:
            rel = {(3, 6): [], (6, 9): [], (9, 12): []}
            for a, x, y in zip(r, cx, cy):
                pix = int(shape_mask(c, a, x, y).sum())
                for lo, hi in rel:
                    if lo <= a < hi:
                        rel[(lo, hi)].append(abs(pix - shoelace(make(a, x, y))) / shoelace(make(a, x, y)))
            for (lo, hi), v in rel.items():
                print(f"확인 4 삼각형 r [{lo}, {hi}) {len(v)}개: |픽셀 수 − shoelace 넓이| / shoelace 평균 {sum(v) / len(v):.4f} · 최대 {max(v):.4f}")

    r, cx, cy = random_params(1000, torch.Generator().manual_seed(0))
    circles = [shape_mask(1, a, x, y) for a, x, y in zip(r, cx, cy)]
    for n in (8, 16, 32, 64):
        ious = [mask_iou(rasterize(circle_poly(a, x, y, n)), cm) for a, x, y, cm in zip(r, cx, cy, circles)]
        ratio = (n / 2) * math.sin(2 * math.pi / n) / math.pi            # 내접 정 n각형 넓이 / πr²
        sl = shoelace(circle_poly(r[0], cx[0], cy[0], n)) / (math.pi * r[0] ** 2)
        print(f"확인 2 원 1,000개를 정 {n}각형으로: mask IoU 평균 {sum(ious) / len(ious):.4f} · 최소 {min(ious):.4f}"
              f" · 넓이/πr² {ratio:.4f}(shoelace로 센 값 {sl:.4f})")

    train = make_shapes(4000, TRAIN_SEED)
    same = total = 0
    for boxes, masks in zip(train["boxes"], train["masks"]):
        for b, mk in zip(boxes.tolist(), masks):
            total += 1
            same += mask_to_box(mk) == b
    print(f"확인 3 train 4,000장 mask {total}개: mask → box가 데이터의 boxes와 같은 것 {same}개")
    print(f"시간: 전체 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
