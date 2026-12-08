"""6.6장 §1: 예측과 정답 맞추기(matching). COCO 평가 코드(cocoeval.py evaluateImg)의 규칙과 VOC 평가 코드를 옮긴 규칙.

이미지 하나의 예측 boxes (N, 4)·scores (N,)·labels (N,)과 정답 boxes (M, 4)·labels (M,)을 받아,
IoU threshold마다 예측이 맞았는지(TP)를 낸다. box는 픽셀 단위 xyxy이고 넓이에 +1을 하지 않는다.

  python match.py    # 본문의 손 계산 둘과, cocoeval 반복문을 줄 그대로 옮긴 느린 구현과의 대조(무작위 200개)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boxes import box_iou

IOU_THRS = torch.from_numpy(np.linspace(.5, 0.95, int(np.round((0.95 - .5) / .05)) + 1, endpoint=True))  # cocoeval과 같은 값 10개


def iou64(a, b):
    """float64로 센 pairwise IoU (N, M). cocoeval도 double로 센다."""
    if len(a) == 0 or len(b) == 0:
        return torch.zeros(len(a), len(b), dtype=torch.float64)
    return box_iou(a.double(), b.double())


def sort_desc(scores):
    """score 내림차순의 안정 정렬 index. 같은 score면 앞 index가 먼저다(cocoeval의 mergesort와 같은 순서)."""
    return torch.sort(-scores.double(), stable=True).indices


def match_coco(iou, thrs=IOU_THRS):
    """예측이 이미 score 내림차순으로 놓인 IoU (D, G) 하나(같은 이미지·같은 class)에서 COCO 규칙의 matching.

    threshold마다 따로: 예측을 차례로 보며 아직 matching되지 않은 정답 가운데 IoU ≥ t이고 가장 큰 것과 맞춘다
    (같은 IoU면 뒤 정답, cocoeval의 `if ious[dind,gind] < iou: continue`와 같다). 돌려주는 값: (T, D) bool TP, (T, G) bool 정답 matching 여부.
    """
    T, (D, G) = len(thrs), iou.shape
    tp = torch.zeros(T, D, dtype=torch.bool)
    gt_used = torch.zeros(T, G, dtype=torch.bool)
    if D == 0 or G == 0:
        return tp, gt_used
    flip = torch.arange(G - 1, -1, -1)                      # 뒤 정답이 이기게 뒤집어 argmax(같은 값이면 처음)를 쓴다
    for ti, t in enumerate(thrs.tolist()):
        lim = min(t, 1 - 1e-10)
        for d in range(D):
            cand = iou[d].masked_fill(gt_used[ti], -1.0)
            j = int(flip[int(cand[flip].argmax())])
            if cand[j] >= lim:
                tp[ti, d], gt_used[ti, j] = True, True
    return tp, gt_used


def match_voc(iou, thr=0.5):
    """VOC devkit을 옮긴 Detectron voc_eval.py의 규칙(같은 이미지·같은 class, 예측은 score 내림차순).

    정답 전체(이미 matching된 것 포함)에서 IoU가 가장 큰 정답 하나(np.argmax처럼 같은 값이면 앞 정답)를 고르고,
    IoU > thr(초과)이고 그 정답이 아직 matching되지 않았으면 TP, 이미 matching됐으면 FP(중복), IoU ≤ thr면 FP. 돌려주는 값: (D,) bool TP.
    """
    D, G = iou.shape
    tp = torch.zeros(D, dtype=torch.bool)
    used = torch.zeros(G, dtype=torch.bool)
    for d in range(D):
        if G == 0:
            continue
        j = int(iou[d].argmax())
        if iou[d, j] > thr and not used[j]:
            tp[d], used[j] = True, True
    return tp


def eval_image(pred, gt, num_classes, max_det=100, thrs=IOU_THRS, use_cats=True):
    """이미지 하나를 (class마다) COCO 규칙으로 평가한다. class 무관(use_cats=False)이면 모든 class를 한 묶음으로 본다.

    돌려주는 값: class마다 dict(scores (D,) score 내림차순, tp (T, D), n_gt, idx (D,) 원래 예측 번호, gt_used (T, G), iou (D, G), gt_idx (G,))
    """
    out = []
    groups = range(num_classes) if use_cats else [None]
    for c in groups:
        pi = torch.arange(len(pred["scores"])) if c is None else (pred["labels"] == c).nonzero()[:, 0]
        gi = torch.arange(len(gt["labels"])) if c is None else (gt["labels"] == c).nonzero()[:, 0]
        order = pi[sort_desc(pred["scores"][pi])][:max_det]
        iou = iou64(pred["boxes"][order], gt["boxes"][gi])
        tp, gt_used = match_coco(iou, thrs)
        out.append({"scores": pred["scores"][order].double(), "tp": tp, "n_gt": len(gi), "idx": order,
                    "gt_used": gt_used, "iou": iou, "gt_idx": gi})
    return out


def match_coco_literal(ious, thrs):
    """cocoeval.py evaluateImg의 이중 반복문을 줄 그대로 옮긴 느린 구현. 대조용.

    합성 도형에는 crowd·ignore 정답이 없으므로 그 두 줄(crowd 예외, ignore 정답에서 멈추기)은 뺐다.
    """
    T, (D, G) = len(thrs), ious.shape
    gtm, dtm = np.zeros((T, G)), np.zeros((T, D))
    for tind, t in enumerate(thrs):
        for dind in range(D):
            iou, m = min([t, 1 - 1e-10]), -1
            for gind in range(G):
                if gtm[tind, gind] > 0:
                    continue
                if ious[dind, gind] < iou:
                    continue
                iou, m = ious[dind, gind], gind
            if m == -1:
                continue
            dtm[tind, dind] = m + 1
            gtm[tind, m] = dind + 1
    return dtm > 0


def main():
    print("§1 손 계산: 정답 A (0, 0, 10, 10), B (12, 0, 22, 10), 예측 4개(score 0.9, 0.8, 0.7, 0.6)")
    gt = torch.tensor([[0.0, 0, 10, 10], [12, 0, 22, 10]])
    pb = torch.tensor([[1.0, 0, 11, 10], [0, 1, 10, 11], [15, 0, 25, 10], [30, 30, 40, 40]])
    iou = iou64(pb, gt)
    print("  IoU (예측 × 정답):", [[round(v, 4) for v in r] for r in iou.tolist()])
    tp, used = match_coco(iou, torch.tensor([0.5, 0.75], dtype=torch.float64))
    for t, row, u in zip((0.5, 0.75), tp.tolist(), used.tolist()):
        print(f"  t {t}: {['TP' if x else 'FP' for x in row]}, matching된 정답 {u}, FN {u.count(False)}")
    print("§1 VOC와 COCO가 갈리는 예: 정답 A (0, 0, 10, 10), B (3, 0, 13, 10), 예측 0.9 (0, 0, 10, 10), 0.8 (1, 0, 11, 10)")
    gt = torch.tensor([[0.0, 0, 10, 10], [3, 0, 13, 10]])
    pb = torch.tensor([[0.0, 0, 10, 10], [1, 0, 11, 10]])
    iou = iou64(pb, gt)
    print("  IoU:", [[round(v, 4) for v in r] for r in iou.tolist()])
    print("  COCO 규칙:", ["TP" if x else "FP" for x in match_coco(iou, torch.tensor([0.5], dtype=torch.float64))[0][0].tolist()],
          "· VOC 규칙:", ["TP" if x else "FP" for x in match_voc(iou, 0.5).tolist()])

    print("cocoeval 반복문을 옮긴 느린 구현과 대조(무작위 200개, IoU threshold 10개)")
    g = torch.Generator().manual_seed(0)
    same = 0
    for _ in range(200):
        D, G = int(torch.randint(0, 9, (1,), generator=g)), int(torch.randint(0, 6, (1,), generator=g))
        c = torch.rand(G, 2, generator=g) * 40
        gb = torch.cat([c, c + torch.randint(4, 20, (G, 2), generator=g)], 1)
        src = gb[torch.randint(0, max(G, 1), (D,), generator=g)] if G else torch.zeros(D, 4)
        pbx = src + torch.randint(-4, 5, (D, 4), generator=g).float()
        pbx[:, 2:] = torch.maximum(pbx[:, 2:], pbx[:, :2] + 1)
        sc = torch.randint(0, 4, (D,), generator=g).float() / 4      # 같은 score가 자주 나오게
        order = sort_desc(sc)
        iou = iou64(pbx[order], gb)
        fast, _ = match_coco(iou)
        slow = match_coco_literal(iou.numpy(), IOU_THRS.numpy())
        same += bool((fast.numpy() == slow).all())
    print(f"  같은 TP·FP: {same}/200")


if __name__ == "__main__":
    main()
