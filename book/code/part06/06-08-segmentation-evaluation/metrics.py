"""6.8장 §1~§3: segmentation 평가 지표의 직접 구현과 확인.

  mask_iou          두 mask(픽셀 집합)의 IoU
  confusion         semantic map 두 장(또는 묶음)의 K × K confusion matrix(행 정답, 열 예측). ignore_index 픽셀은 뺀다
  from_confusion    confusion matrix에서 class별 IoU·Dice와 FCN의 네 지표(pixel accuracy, mean accuracy, mean IU, frequency weighted IU)
  per_image         이미지마다 class IoU(또는 Dice)를 구해 평균한 뒤 이미지에 대해 평균한다
  boundary          semantic map에서 4-이웃 가운데 값이 다른 픽셀이 있는 픽셀(물체 경계)
그대로 실행하면 손 계산, 정의대로 하나씩 센 느린 구현과의 비교, 두 집계의 손 계산,
box IoU와 mask IoU의 비교(test 정답 물체), 모두 배경이라 답하는 예측의 지표를 출력한다.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from shapes import NAMES, TEST_SEED, make_shapes, mask_box  # noqa: E402


def mask_iou(a, b):
    """bool mask a, b (…, H, W) → 겹친 픽셀 수 / 합친 픽셀 수. 둘 다 비면 NaN(0/0)."""
    inter = (a & b).sum((-2, -1)).double()
    union = (a | b).sum((-2, -1)).double()
    return inter / union


def confusion(pred, gt, k, ignore_index=None):
    """정수 map pred, gt (…, H, W) → (k, k) int64. 칸 [i, j]는 정답 i를 j로 예측한 픽셀 수."""
    pred, gt = pred.flatten(), gt.flatten()
    if ignore_index is not None:
        keep = gt != ignore_index                               # 정답이 ignore인 픽셀은 어느 칸에도 넣지 않는다
        pred, gt = pred[keep], gt[keep]
    return torch.bincount(gt * k + pred, minlength=k * k).reshape(k, k)


def from_confusion(cm):
    """confusion matrix → class별 IoU·Dice(분모가 0이면 NaN)와 FCN의 네 지표. NaN class는 평균에서 뺀다."""
    cm = cm.double()
    tp = cm.diag()
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp                    # 열 합 − 대각 = FP, 행 합 − 대각 = FN
    t = cm.sum(1)                                               # t_i: 정답이 class i인 픽셀 수
    iou = tp / (tp + fp + fn)
    dice = 2 * tp / (2 * tp + fp + fn)
    return {"iou": iou, "dice": dice,
            "pixel_acc": (tp.sum() / t.sum()).item(),
            "mean_acc": (tp / t).nanmean().item(),
            "miou": iou.nanmean().item(),
            "fwiou": ((t * iou).nansum() / t.sum()).item()}


def per_image(pred, gt, k, classes, metric="iou", ignore_index=None):
    """이미지마다 classes의 IoU(또는 Dice)를 구해(그 이미지에서 정답과 예측에 모두 없는 class는 NaN으로 뺀다)
    평균하고, 그 값을 이미지에 대해 평균한다. pred, gt (n, H, W)."""
    vals = []
    for p, g in zip(pred, gt):
        r = from_confusion(confusion(p, g, k, ignore_index))[metric][classes]
        if not torch.isnan(r).all():
            vals.append(r.nanmean().item())
    return sum(vals) / len(vals), len(vals)


def boundary(sem):
    """(…, H, W) 정수 map → 4-이웃(위·아래·왼쪽·오른쪽) 가운데 값이 다른 픽셀이 있는 픽셀. 이미지 밖은 같은 값으로 본다."""
    b = torch.zeros_like(sem, dtype=torch.bool)
    b[..., 1:, :] |= sem[..., 1:, :] != sem[..., :-1, :]
    b[..., :-1, :] |= sem[..., :-1, :] != sem[..., 1:, :]
    b[..., :, 1:] |= sem[..., :, 1:] != sem[..., :, :-1]
    b[..., :, :-1] |= sem[..., :, :-1] != sem[..., :, 1:]
    return b


def box_iou(a, b):
    """xyxy box 둘의 IoU. 6.5장 §2와 같은 계산."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])
    return w * h / (area(a) + area(b) - w * h)


def slow_confusion(pred, gt, k, ignore_index=None):
    """정의대로 픽셀을 하나씩 세는 느린 구현(확인용)."""
    cm = [[0] * k for _ in range(k)]
    for p, g in zip(pred.flatten().tolist(), gt.flatten().tolist()):
        if g != ignore_index:
            cm[g][p] += 1
    return torch.tensor(cm)


def slow_scores(pred, gt, k):
    """class마다 정답 mask와 예측 mask를 집합으로 만들어 IoU를 세고, FCN의 식을 n_ij로 그대로 옮긴 구현(확인용)."""
    p, g = pred.flatten().tolist(), gt.flatten().tolist()
    n = [[sum(1 for a, b in zip(g, p) if a == i and b == j) for j in range(k)] for i in range(k)]
    t = [sum(n[i]) for i in range(k)]
    iou = []
    for c in range(k):
        A = {i for i, v in enumerate(g) if v == c}
        B = {i for i, v in enumerate(p) if v == c}
        iou.append(len(A & B) / len(A | B) if A | B else float("nan"))
    iu = [n[i][i] / (t[i] + sum(n[j][i] for j in range(k)) - n[i][i]) if t[i] + sum(n[j][i] for j in range(k)) else float("nan")
          for i in range(k)]
    valid = [x for x in iu if x == x]
    return {"iou": iou, "pixel_acc": sum(n[i][i] for i in range(k)) / sum(t),
            "mean_acc": sum(n[i][i] / t[i] for i in range(k) if t[i]) / sum(1 for i in range(k) if t[i]),
            "miou": sum(valid) / len(valid),
            "fwiou": sum(t[i] * iu[i] for i in range(k) if iu[i] == iu[i]) / sum(t)}


def check_random(trials=200):
    """무작위 semantic map에서 빠른 구현과 느린 구현의 최대 차이, Dice = 2IoU/(1 + IoU)의 최대 차이, ignore 처리 비교."""
    g = torch.Generator().manual_seed(0)
    worst = {"cm": 0, "iou": 0.0, "acc": 0.0, "dice_rel": 0.0, "ignore": 0}
    for _ in range(trials):
        k = int(torch.randint(2, 5, (1,), generator=g))
        h, w = (int(v) for v in torch.randint(2, 9, (2,), generator=g))
        pred = torch.randint(0, k, (h, w), generator=g)
        gt = torch.randint(0, k, (h, w), generator=g)
        cm = confusion(pred, gt, k)
        worst["cm"] = max(worst["cm"], int((cm - slow_confusion(pred, gt, k)).abs().max()))
        fast, slow = from_confusion(cm), slow_scores(pred, gt, k)
        a, b = fast["iou"], torch.tensor(slow["iou"], dtype=torch.float64)
        same_nan = torch.equal(torch.isnan(a), torch.isnan(b))
        d = (a - b)[~torch.isnan(a)].abs().max().item() if (~torch.isnan(a)).any() else 0.0
        worst["iou"] = max(worst["iou"], d if same_nan else float("inf"))
        for key in ("pixel_acc", "mean_acc", "miou", "fwiou"):
            worst["acc"] = max(worst["acc"], abs(fast[key] - slow[key]))
        ok = ~torch.isnan(fast["iou"])
        worst["dice_rel"] = max(worst["dice_rel"], (fast["dice"][ok] - 2 * fast["iou"][ok] / (1 + fast["iou"][ok])).abs().max().item())
        gi = gt.clone()
        gi[torch.rand(h, w, generator=g) < 0.3] = 255           # 정답 픽셀의 30%를 ignore로
        keep = gi != 255
        worst["ignore"] = max(worst["ignore"], int((confusion(pred, gi, k, 255) - confusion(pred[keep], gi[keep], k)).abs().max()))
    return worst


def hand():
    """본문 §1.2의 4×4 손 계산."""
    G = torch.zeros(4, 4, dtype=torch.bool)
    P = torch.zeros(4, 4, dtype=torch.bool)
    G[0, 0:3] = G[1, 0:3] = True
    G[2, 1] = True                                              # 정답 7픽셀
    P[0:3, 1:3] = True                                          # 예측 6픽셀
    iou = mask_iou(G, P).item()
    cm = confusion(P.long(), G.long(), 2)
    s = from_confusion(cm)
    return {"정답": int(G.sum()), "예측": int(P.sum()), "겹침": int((G & P).sum()), "합집합": int((G | P).sum()),
            "mask IoU": round(iou, 4), "Dice": round(s["dice"][1].item(), 4),
            "box IoU": round(box_iou(mask_box(G), mask_box(P)), 4), "cm": cm.tolist(),
            "pixel acc": round(s["pixel_acc"], 4), "IoU(배경·물체)": [round(v, 4) for v in s["iou"].tolist()]}


def two_aggregations():
    """본문 §2.3의 손 계산: 큰 물체를 잘 맞힌 이미지 A와 작은 물체를 놓친 이미지 B."""
    A_gt, A_pr = torch.zeros(16, 16, dtype=torch.long), torch.zeros(16, 16, dtype=torch.long)
    A_gt[0:10, 0:10] = 1                                        # 물체 100픽셀
    A_pr[0:10, 0:9] = 1                                         # 그중 90픽셀을 맞히고
    A_pr[10, 0:10] = 1                                          # 물체 밖 10픽셀을 물체라 했다
    B_gt, B_pr = torch.zeros(16, 16, dtype=torch.long), torch.zeros(16, 16, dtype=torch.long)
    B_gt[0:2, 0:5] = 1                                          # 물체 10픽셀
    B_pr[0, 0:2] = 1                                            # 그중 2픽셀만 맞혔다
    gt, pr = torch.stack([A_gt, B_gt]), torch.stack([A_pr, B_pr])
    whole = from_confusion(confusion(pr, gt, 2))["iou"][1].item()
    each = [from_confusion(confusion(p, g, 2))["iou"][1].item() for p, g in zip(pr, gt)]
    return {"이미지별 물체 IoU": [round(v, 4) for v in each], "이미지 평균": round(sum(each) / 2, 4),
            "데이터 전체 누적": round(whole, 4)}


def shift(m, d=1):
    """mask를 오른쪽·아래로 d픽셀 옮긴다. 밖으로 나간 픽셀은 버린다."""
    out = torch.zeros_like(m)
    out[d:, d:] = m[:-d, :-d]
    return out


def box_vs_mask(data):
    """test 정답 물체마다 (가) (1, 1) 옮긴 mask와의 mask IoU와 두 mask의 경계 box의 box IoU,
    (나) 경계 box를 모두 채운 mask를 예측으로 낼 때의 mask IoU(이때 box IoU는 1이다)."""
    rows = {c: [] for c in range(3)}
    for masks, labels in zip(data["masks"], data["labels"]):
        for m, c in zip(masks, labels.tolist()):
            s = shift(m)
            x1, y1, x2, y2 = (int(v) for v in mask_box(m))
            filled = torch.zeros_like(m)
            filled[y1:y2, x1:x2] = True
            rows[c].append((mask_iou(m, s).item(), box_iou(mask_box(m), mask_box(s)), mask_iou(m, filled).item()))
    out = {}
    for c, r in rows.items():
        mean = lambda i: round(sum(x[i] for x in r) / len(r), 4)
        out[NAMES[c]] = {"물체 수": len(r), "옮긴 mask: mask IoU 평균": mean(0), "box IoU 평균": mean(1),
                        "box IoU > mask IoU": sum(b > a + 1e-12 for a, b, _ in r),
                        "box IoU = mask IoU": sum(abs(b - a) <= 1e-12 for a, b, _ in r),
                        "box IoU < mask IoU": sum(b < a - 1e-12 for a, b, _ in r),
                        "box를 채운 mask: mask IoU 평균": mean(2), "최소": round(min(x[2] for x in r), 4),
                        "최대": round(max(x[2] for x in r), 4), "0.5 이하": sum(x[2] <= 0.5 for x in r)}
    return out


if __name__ == "__main__":
    print("torch", torch.__version__)
    print("손 계산(4×4):", hand())
    print("느린 구현과의 비교(무작위 200개, 최대 차이):", check_random())
    print("두 집계의 손 계산:", two_aggregations())
    test = make_shapes(500, TEST_SEED)
    print(f"test seed {TEST_SEED}: 물체 {sum(len(l) for l in test['labels'])}개")
    print("box IoU와 mask IoU, (1, 1) 옮긴 mask:", box_vs_mask(test))
    gt = test["semantic"]
    bg = torch.zeros_like(gt)                                   # 모든 픽셀을 배경이라 답한다
    s = from_confusion(confusion(bg, gt, 4))
    print("모두 배경이라 답하면: class IoU", [round(v, 4) for v in s["iou"].tolist()],
          f"pixel acc {s['pixel_acc']:.4f} · mean acc {s['mean_acc']:.4f} · mIoU(4) {s['miou']:.4f} · fwIoU {s['fwiou']:.4f}")
    print("test 픽셀 비율(배경·정사각형·원·삼각형)",
          [round(v, 4) for v in (torch.bincount(gt.flatten(), minlength=4) / gt.numel()).tolist()])
    print("물체 경계 1픽셀의 비율", round(boundary(gt).double().mean().item(), 4),
          "· 물체 픽셀 가운데 경계의 비율", round((boundary(gt) & (gt > 0)).sum().item() / (gt > 0).sum().item(), 4))
