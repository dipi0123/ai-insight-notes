"""6.6장 §3·§4: detection의 AP. COCO 평가 코드(cocoeval.py accumulate·summarize)를 따르고, VOC 방식 둘과 3.8장 식을 함께 둔다.

class 하나에 대해 모든 이미지의 예측을 이어 붙여 score 순으로 정렬하고, 누적 TP·FP로 precision·recall 열을 만든다.
recall의 분모는 그 class의 정답 수다. 이 열을 숫자 하나로 줄이는 방법이 넷이다.

  coco101  : 포락선(그 점 뒤의 precision 최댓값)을 recall 0, 0.01, …, 1의 101곳에서 읽어 평균(cocoeval)
  voc11    : recall 0, 0.1, …, 1의 11곳에서 「recall ≥ t인 점의 precision 최댓값」을 평균(Detectron voc_ap, VOC2007)
  voc_all  : 포락선 아래 넓이, recall이 바뀌는 점마다 Δrecall × 포락선(Detectron voc_ap, VOC2010부터)
  ch38     : 3.8장 §3.2의 Σ(R_n − R_(n−1))P_n. 보간하지 않고, 같은 score는 한 threshold로 묶는다

  python ap.py    # 손 계산 넷과, 정의대로 센 느린 구현과의 대조(무작위 200개)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from match import IOU_THRS, eval_image

REC_THRS = torch.from_numpy(np.linspace(.0, 1.00, int(np.round((1.00 - .0) / .01)) + 1, endpoint=True))  # cocoeval과 같은 값 101개
EPS = float(np.spacing(1))


def pr_curve(scores, tp, n_gt):
    """scores (D,), tp (T, D) bool → score 내림차순(안정 정렬)의 recall·precision (T, D) float64."""
    order = torch.sort(-scores.double(), stable=True).indices
    tp = tp[:, order].double()
    tp_sum, fp_sum = tp.cumsum(1), (1 - tp).cumsum(1)
    return tp_sum / n_gt, tp_sum / (tp_sum + fp_sum + EPS)


def envelope(pr):
    """각 점의 precision을 그 점과 그 뒤 점들의 precision 최댓값으로 바꾼다(cocoeval의 뒤에서 앞으로 훑는 반복문)."""
    return pr.flip(-1).cummax(-1).values.flip(-1)


def ap_coco101(rc, pr):
    """rc, pr (D,) → recall threshold 101곳의 포락선 precision 평균. 최대 recall보다 큰 threshold는 0이다."""
    q = torch.zeros(len(REC_THRS), dtype=torch.float64)
    if len(rc):
        env = envelope(pr)
        inds = torch.searchsorted(rc.contiguous(), REC_THRS, right=False)   # np.searchsorted(side='left')
        ok = inds < len(rc)
        q[ok] = env[inds[ok]]
    return q.mean().item(), q


def ap_voc11(rc, pr):
    total = 0.0
    for t in np.arange(0., 1.1, 0.1):                                   # Detectron과 같은 11개 값
        m = rc >= t
        total += (pr[m].max().item() if m.any() else 0.0) / 11.
    return total


def ap_voc_all(rc, pr):
    mrec = torch.cat([torch.zeros(1, dtype=torch.float64), rc, torch.ones(1, dtype=torch.float64)])
    mpre = envelope(torch.cat([torch.zeros(1, dtype=torch.float64), pr, torch.zeros(1, dtype=torch.float64)]))
    i = (mrec[1:] != mrec[:-1]).nonzero()[:, 0]
    return ((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum().item()


def ap_ch38(scores, tp_row, n_gt):
    """3.8장 §3.2: 같은 score를 한 threshold로 묶고 Σ(R_n − R_(n−1))P_n."""
    order = torch.sort(-scores.double(), stable=True).indices
    s, t = scores.double()[order], tp_row[order].double()
    if len(s) == 0:
        return 0.0
    last = torch.cat([s[1:] != s[:-1], torch.tensor([True])])
    tp_c = t.cumsum(0)[last]
    n_c = torch.arange(1, len(s) + 1, dtype=torch.float64)[last]
    r, p = tp_c / n_gt, tp_c / n_c
    return (torch.diff(torch.cat([torch.zeros(1, dtype=torch.float64), r])) * p).sum().item()


def collect(per_image, cls, max_det=100, order=None):
    """eval_image 결과 목록에서 class cls의 예측을 이미지 순서(order가 있으면 그 순서)로 이어 붙인다."""
    idx = range(len(per_image)) if order is None else order
    sc = [per_image[i][cls]["scores"][:max_det] for i in idx]
    tp = [per_image[i][cls]["tp"][:, :max_det] for i in idx]
    n_gt = sum(per_image[i][cls]["n_gt"] for i in idx)
    T = per_image[0][cls]["tp"].shape[0]
    return (torch.cat(sc) if sc else torch.zeros(0, dtype=torch.float64),
            torch.cat(tp, 1) if tp else torch.zeros(T, 0, dtype=torch.bool), n_gt)


def coco_ap_table(per_image, max_det=100, order=None):
    """(IoU threshold 수, class 수) AP 표. 정답이 없는 class는 −1(cocoeval처럼 평균에서 뺀다)."""
    n_cls, T = len(per_image[0]), per_image[0][0]["tp"].shape[0]
    table = -torch.ones(T, n_cls, dtype=torch.float64)
    for c in range(n_cls):
        sc, tp, n_gt = collect(per_image, c, max_det, order)
        if n_gt == 0:
            continue
        rc, pr = pr_curve(sc, tp, n_gt)
        for t in range(T):
            table[t, c] = ap_coco101(rc[t], pr[t])[0]
    return table


def summarize(table, thrs=IOU_THRS):
    """cocoeval summarize처럼 −1이 아닌 값만 평균한다. AP@[.5:.95]·AP50·AP75."""
    mean = lambda x: x[x > -1].mean().item() if (x > -1).any() else -1.0
    t50, t75 = int((thrs == 0.5).nonzero()), int((thrs == 0.75).nonzero())
    return {"AP@[.5:.95]": mean(table), "AP50": mean(table[t50]), "AP75": mean(table[t75])}


def evaluate(preds, gts, num_classes, max_det=100, use_cats=True, thrs=IOU_THRS):
    """preds·gts: 이미지마다 dict(boxes, scores(정답은 없음), labels). per_image와 AP 표, 요약을 돌려준다."""
    per_image = [eval_image(p, g, num_classes, max_det, thrs, use_cats) for p, g in zip(preds, gts)]
    table = coco_ap_table(per_image, max_det)
    return per_image, table, summarize(table, thrs)


def ap_by_definition(rc, pr):
    """느린 정의: recall threshold r마다 rc ≥ r인 점들의 precision 최댓값(없으면 0)을 평균. 대조용."""
    vals = []
    for r in REC_THRS.tolist():
        m = rc >= r
        vals.append(pr[m].max().item() if m.any() else 0.0)
    return sum(vals) / len(vals)


def from_list(flags, n_gt, scores=None):
    """TP·FP 목록(score 순) 하나를 (scores, tp (1, D))로 만든다. score를 주지 않으면 내림차순 값을 붙인다."""
    d = len(flags)
    s = torch.tensor(scores if scores is not None else [1.0 - i / (d + 1) for i in range(d)], dtype=torch.float64)
    return s, torch.tensor([flags], dtype=torch.bool), n_gt


def four(flags, n_gt, scores=None):
    s, tp, n = from_list(flags, n_gt, scores)
    rc, pr = pr_curve(s, tp, n)
    return {"coco101": ap_coco101(rc[0], pr[0])[0], "voc11": ap_voc11(rc[0], pr[0]),
            "voc_all": ap_voc_all(rc[0], pr[0]), "ch38": ap_ch38(s, tp[0], n)}, rc[0], pr[0]


def main():
    T, F = True, False
    print("손 계산 1(§3): 정답 5, TP FP TP FP FP TP TP FP")
    v, rc, pr = four([T, F, T, F, F, T, T, F], 5, [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.55, 0.4])
    print("  recall", [round(x, 4) for x in rc.tolist()], "precision", [round(x, 4) for x in pr.tolist()])
    print("  포락선", [round(x, 4) for x in envelope(pr).tolist()])
    want = {"coco101": 1201 / 2121, "voc11": 139 / 231, "voc_all": 59 / 105, "ch38": 23 / 42}
    for k in want:
        print(f"  {k}: {v[k]:.6f} (손 계산 {want[k]:.6f}, 차이 {abs(v[k] - want[k]):.1e})")
    print("손 계산 2(확인 문제 1): 정답 3, TP TP FP FP TP")
    v, _, _ = four([T, T, F, F, T], 3)
    print(f"  voc11 {v['voc11']:.6f} (손 계산 {9.4 / 11:.6f}) · coco101 {v['coco101']:.6f} (손 계산 {87.4 / 101:.6f})"
          f" · voc_all {v['voc_all']:.6f} · ch38 {v['ch38']:.6f}")
    print("손 계산 3(동점): 정답 1, 두 이미지에 score 0.5인 예측 하나씩(한 이미지는 FP, 다른 이미지는 TP)")
    for name, flags in (("FP 이미지가 앞", [F, T]), ("TP 이미지가 앞", [T, F])):
        s, tp, n = from_list(flags, 1, [0.5, 0.5])
        rc, pr = pr_curve(s, tp, n)
        print(f"  {name}: coco101 {ap_coco101(rc[0], pr[0])[0]:.4f} · ch38(같은 score를 묶는다) {ap_ch38(s, tp[0], n):.4f}")
    print("손 계산 4(recall 위치): 정답 20, TP 7개, FP 1개, TP 1개")
    s, tp, n = from_list([T] * 7 + [F, T], 20)
    rc, pr = pr_curve(s, tp, n)
    ap, q = ap_coco101(rc[0], pr[0])
    exact = REC_THRS.clone()
    exact[:] = torch.arange(101, dtype=torch.float64) / 100
    inds = torch.searchsorted(rc[0].contiguous(), exact, right=False)
    q2 = torch.zeros(101, dtype=torch.float64)
    ok = inds < len(rc[0])
    q2[ok] = envelope(pr[0])[inds[ok]]
    print(f"  recall threshold 35번째 값 {REC_THRS[35].item()!r}, 7/20 = {7 / 20!r}")
    print(f"  그 자리의 포락선 precision: cocoeval 격자 {q[35].item():.4f} · k/100 격자 {q2[35].item():.4f}")
    print(f"  AP: cocoeval 격자 {ap:.6f} · k/100 격자 {q2.mean().item():.6f} (차이 {abs(ap - q2.mean().item()):.6f})")

    print("정의대로 센 느린 구현과 대조(무작위 200개)")
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for _ in range(200):
        d = int(torch.randint(1, 40, (1,), generator=g))
        flags = (torch.rand(d, generator=g) < 0.5).tolist()
        n_gt = int(sum(flags)) + int(torch.randint(0, 5, (1,), generator=g))
        if n_gt == 0:
            n_gt = 1
        s, tp, n = from_list(flags, n_gt)
        rc, pr = pr_curve(s, tp, n)
        worst = max(worst, abs(ap_coco101(rc[0], pr[0])[0] - ap_by_definition(rc[0], pr[0])))
    print(f"  최대 차이 {worst:.1e}")


if __name__ == "__main__":
    main()
