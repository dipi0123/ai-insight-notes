"""6.6장 §2: 정답 box의 좌표를 정수 픽셀만큼 흔들면 AP50·AP75·AP@[.5:.95]가 얼마나 떨어지나. 학습 없음.

test 정답(합성 도형 seed 63)을 그대로 예측으로 내고, 네 좌표마다 독립으로 정수 U{−d, …, d}를 더한다(d = 0, 1, 2, 3).
너비·높이가 1보다 작아지면 1로 맞춘다. score는 U(0, 1), label은 정답 그대로. 난수 seed 5~9.
같은 jitter를 정답 쪽에 걸고(예측 = 원래 정답) 다시 재어, IoU가 대칭이라 두 경우가 같은 효과를 내는지 본다.

  python jitter.py
"""
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ap import evaluate
from match import iou64
from shapes import K, TEST_SEED, make_shapes

SEEDS = [5, 6, 7, 8, 9]
BINS = [(0, 10), (10, 16), (16, 1e9)]          # 정답 크기 √(wh) 구간(픽셀)


def jitter(boxes, d, g):
    if d == 0:
        return boxes.clone()
    b = boxes + torch.randint(-d, d + 1, boxes.shape, generator=g).float()
    b[:, 2:] = torch.maximum(b[:, 2:], b[:, :2] + 1)
    return b


def main():
    t0 = time.perf_counter()
    test = make_shapes(500, TEST_SEED)
    gts = [{"boxes": b, "labels": l} for b, l in zip(test["boxes"], test["labels"])]
    allb = torch.cat(test["boxes"])
    side = ((allb[:, 2] - allb[:, 0]) * (allb[:, 3] - allb[:, 1])).sqrt()
    area = (allb[:, 2] - allb[:, 0]) * (allb[:, 3] - allb[:, 1])
    q = torch.quantile(side, torch.tensor([0.1, 0.5, 0.9]))
    print(f"test 정답 {len(allb)}개, √(wh) 10·50·90% 분위 {q[0]:.2f} · {q[1]:.2f} · {q[2]:.2f}, 최대 넓이 {area.max():.0f}"
          f" (32² = 1024보다 작은 정답 {(area < 32 ** 2).sum().item()}개)")
    for lo, hi in BINS:
        print(f"  √(wh) [{lo}, {hi if hi < 1e9 else '∞'}): {((side >= lo) & (side < hi)).sum().item()}개")
    rows = {}
    for d in (0, 1, 2, 3):
        for side_name in ("예측을 흔든다", "정답을 흔든다"):
            res = []
            for s in SEEDS:
                g = torch.Generator().manual_seed(s)
                preds, new_gts, own = [], [], []
                for gt in gts:
                    jb = jitter(gt["boxes"], d, g)
                    sc = torch.rand(len(jb), generator=g)
                    if side_name == "예측을 흔든다":
                        preds.append({"boxes": jb, "scores": sc, "labels": gt["labels"]})
                        new_gts.append(gt)
                    else:
                        preds.append({"boxes": gt["boxes"].clone(), "scores": sc, "labels": gt["labels"]})
                        new_gts.append({"boxes": jb, "labels": gt["labels"]})
                    if len(jb):
                        own.append(iou64(jb, gt["boxes"]).diagonal())
                _, _, summ = evaluate(preds, new_gts, K)
                own = torch.cat(own)
                frac = {t: (own >= t).double().mean().item() for t in (0.5, 0.75)}
                by_bin = [(own[(side >= lo) & (side < hi)] >= 0.75).double().mean().item() for lo, hi in BINS]
                res.append((summ, frac, by_bin))
            rows[(d, side_name)] = res
            m = lambda xs: f"{statistics.mean(xs):.4f} ± {statistics.stdev(xs):.4f}"
            print(f"d {d} · {side_name}")
            for key in ("AP50", "AP75", "AP@[.5:.95]"):
                vals = [r[0][key] for r in res]
                print(f"  {key}: {' · '.join(f'{v:.4f}' for v in vals)} → {m(vals)}")
            if side_name == "예측을 흔든다":
                for t in (0.5, 0.75):
                    vals = [r[1][t] for r in res]
                    print(f"  자기 정답과 IoU ≥ {t}인 비율: {m(vals)}")
                for k, (lo, hi) in enumerate(BINS):
                    vals = [r[2][k] for r in res]
                    print(f"  √(wh) [{lo}, {hi if hi < 1e9 else '∞'}) IoU ≥ 0.75 비율: {m(vals)}")
    for d in (1, 2, 3):
        diff = max(abs(a[0][k] - b[0][k]) for a, b in zip(rows[(d, "예측을 흔든다")], rows[(d, "정답을 흔든다")])
                   for k in ("AP50", "AP75", "AP@[.5:.95]"))
        print(f"d {d}: 예측을 흔든 경우와 정답을 흔든 경우의 AP 최대 차이 {diff:.2e}")
    print(f"시간: 전체 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
