"""6.6장 §6: 틀린 예측(FP)을 종류별로 나눈다. Hoiem 등의 분류를 바탕으로 중복을 위치 오류에서 따로 뗀 이 책의 분류다.

IoU 0.5의 COCO matching 뒤에 matching되지 않은 예측을 다음 순서로 나눈다.
  중복      같은 class 정답과 IoU ≥ 0.5(그 정답은 이미 더 높은 score의 예측과 matching됐다)
  위치      같은 class 정답과의 IoU 최대가 0.1 이상 0.5 미만(Hoiem 등의 위치 오류 구간)
  class 혼동 위에 들지 않고, 다른 class 정답과 IoU 0.1 이상
  배경      나머지
matching되지 않은 정답은 FN이다.

  python errors.py    # 본문 §6의 손 계산 예
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ap import ap_coco101, pr_curve
from match import eval_image, iou64

TYPES = ["중복", "위치", "class 혼동", "배경"]
T50 = torch.tensor([0.5], dtype=torch.float64)


def classify_image(pred, gt, num_classes):
    """이미지 하나. class마다 dict(scores, tp (D,), kind (D,) — TP는 -1, FP는 TYPES의 번호, n_gt)."""
    out = []
    for r in eval_image(pred, gt, num_classes, thrs=T50):
        boxes = pred["boxes"][r["idx"]]
        iou_all = iou64(boxes, gt["boxes"])                                  # (D, 모든 정답)
        same = gt["labels"][None, :] == pred["labels"][r["idx"]][:, None]
        kind = torch.full((len(r["idx"]),), -1, dtype=torch.int64)
        for d in range(len(r["idx"])):
            if r["tp"][0, d]:
                continue
            s = iou_all[d][same[d]].max().item() if same[d].any() else 0.0
            o = iou_all[d][~same[d]].max().item() if (~same[d]).any() else 0.0
            kind[d] = 0 if s >= 0.5 else 1 if s >= 0.1 else 2 if o >= 0.1 else 3
        out.append({"scores": r["scores"], "tp": r["tp"][0], "kind": kind, "n_gt": r["n_gt"]})
    return out


def count(per_image, s_min=0.5):
    """score ≥ s_min인 예측의 TP 수, 종류별 FP 수, 정답 수와 FN 수(class를 모두 합친다)."""
    tp, fp, n_gt = 0, [0] * len(TYPES), 0
    for img in per_image:
        for r in img:
            keep = r["scores"] >= s_min
            tp += int(r["tp"][keep].sum())
            for k in range(len(TYPES)):
                fp[k] += int((r["kind"][keep] == k).sum())
            n_gt += r["n_gt"]
    return tp, fp, n_gt, n_gt - tp


def ap50(per_image, drop=None):
    """class별 AP50(101점)의 평균. drop이 TYPES의 번호면 그 종류의 FP를 모두 지우고 잰다."""
    n_cls, aps = len(per_image[0]), []
    for c in range(n_cls):
        sc, tp, n_gt = [], [], 0
        for img in per_image:
            r = img[c]
            keep = torch.ones(len(r["scores"]), dtype=torch.bool) if drop is None else r["kind"] != drop
            sc.append(r["scores"][keep])
            tp.append(r["tp"][keep])
            n_gt += r["n_gt"]
        if n_gt == 0:
            continue
        rc, pr = pr_curve(torch.cat(sc), torch.cat(tp)[None], n_gt)
        aps.append(ap_coco101(rc[0], pr[0])[0])
    return sum(aps) / len(aps)


def main():
    print("§6 손 계산: 정답 G1 정사각형 (0, 0, 10, 10), G2 원 (20, 0, 30, 10). 예측은 모두 정사각형")
    gt = {"boxes": torch.tensor([[0.0, 0, 10, 10], [20, 0, 30, 10]]), "labels": torch.tensor([0, 1])}
    pred = {"boxes": torch.tensor([[0.0, 0, 10, 10], [1, 1, 11, 11], [5, 0, 15, 10], [20, 0, 30, 10], [40, 40, 50, 50]]),
            "scores": torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5]), "labels": torch.tensor([0, 0, 0, 0, 0])}
    res = classify_image(pred, gt, 2)
    r = res[0]
    for s, t, k in zip(r["scores"].tolist(), r["tp"].tolist(), r["kind"].tolist()):
        print(f"  score {s:.1f}: {'TP' if t else TYPES[k]}")
    tp, fp, n_gt, fn = count([res], 0.0)
    print(f"  TP {tp} · FP {dict(zip(TYPES, fp))} · 정답 {n_gt} · FN {fn}")


if __name__ == "__main__":
    main()
