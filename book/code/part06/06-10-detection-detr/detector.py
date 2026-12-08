"""6.5장 §7: 합성 도형에서 학습하는 작은 one-stage anchor detector. 6.6·6.9·6.10장이 이 설정을 복사해 쓴다.

작은 backbone의 C3 (B, 128, 8, 8) 위에 3×3 convolution + ReLU + 1×1 convolution head를 달아, 위치마다 anchor 3개 ×
(objectness 1 + class 3 + offset 4)를 낸다. anchor는 train 정답 box에 돌린 k-means(anchors.py)로 정한다.
loss는 objectness focal loss + positive의 class cross-entropy + positive의 Smooth L1이고, 후처리는 점수 threshold와 class별 NMS다.

  python detector.py                  # 모델 seed 5~9 학습과 측정
  python detector.py --seeds 5        # seed 하나
  python detector.py --time-only 30   # 평가 없이 30 step의 시간만
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from anchors import assign, grid_anchors, kmeans_anchors
from backbone import SmallBackbone
from boxes import box_iou, decode, encode
from nms import batched_nms
from shapes import K, TEST_SEED, TRAIN_SEED, make_shapes

A = 3                                   # 위치마다 anchor 수
STEPS, BATCH, LR = 600, 32, 0.001
ALPHA, GAMMA, BETA = 0.25, 2.0, 1 / 9   # focal loss의 α·γ, Smooth L1의 β
POS, NEG = 0.5, 0.4                     # 배정 threshold
SCORE_MIN, NMS_IOU, MAX_DET = 0.05, 0.5, 100


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SmallBackbone()
        self.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, A * (1 + K + 4), 1))

    def forward(self, x):
        """(B, 3, 64, 64) → (B, 8·8·A, 1 + K + 4). 마지막 축은 [objectness, class K개, offset 4개]."""
        y = self.head(self.backbone(x)["c3"])                               # (B, A·8, 8, 8)
        b, _, h, w = y.shape
        return y.view(b, A, 1 + K + 4, h, w).permute(0, 3, 4, 1, 2).reshape(b, h * w * A, 1 + K + 4)


def make_anchors(train):
    boxes = torch.cat(train["boxes"])
    wh = torch.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], -1)
    km = kmeans_anchors(wh, k=A)
    return km, grid_anchors(km.tolist())


def build_targets(data, anchors):
    """이미지마다 anchor의 상태(1 positive, 0 negative, -1 무시), class, offset target. 모델과 상관없어 한 번만 센다."""
    n, na = len(data["boxes"]), len(anchors)
    state = torch.zeros(n, na, dtype=torch.int64)
    cls = torch.zeros(n, na, dtype=torch.int64)
    off = torch.zeros(n, na, 4)
    for k, (b, lab) in enumerate(zip(data["boxes"], data["labels"])):
        idx, st = assign(anchors, b, POS, NEG)
        state[k] = st
        if len(b):
            cls[k], off[k] = lab[idx], encode(b[idx], anchors)
    return state, cls, off


def focal_loss(z, t):
    """sigmoid focal loss(원소마다): -α_t (1 - p_t)^γ log p_t."""
    p = torch.sigmoid(z)
    ce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
    p_t = p * t + (1 - p) * (1 - t)
    return (ALPHA * t + (1 - ALPHA) * (1 - t)) * (1 - p_t) ** GAMMA * ce


def detection_loss(out, state, cls, off):
    pos, used = state == 1, state >= 0                                  # 무시(-1)는 어느 loss에도 들어가지 않는다
    n_pos = max(1, int(pos.sum()))
    l_obj = focal_loss(out[..., 0][used], pos[used].float()).sum() / n_pos
    l_cls = F.cross_entropy(out[..., 1:1 + K][pos], cls[pos], reduction="sum") / n_pos
    l_box = F.smooth_l1_loss(out[..., 1 + K:][pos], off[pos], beta=BETA, reduction="sum") / n_pos
    return l_obj, l_cls, l_box


def train(seed, images, targets, steps=STEPS, log=True):
    torch.manual_seed(seed)
    model = Detector()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    ds = torch.utils.data.TensorDataset(images, *targets)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=0,
                                         generator=torch.Generator().manual_seed(seed))
    model.train()
    step, hist, t0 = 0, [], time.perf_counter()
    while step < steps:
        for x, st, c, o in loader:
            parts = detection_loss(model(x), st, c, o)
            loss = sum(parts)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append([loss.item()] + [p.item() for p in parts])
            step += 1
            if log and step % 100 == 0:
                m = torch.tensor(hist[-100:]).mean(0).tolist()
                print(f"  step {step}: 앞 100 step 평균 loss {m[0]:.4f} (objectness {m[1]:.4f} · class {m[2]:.4f} · box {m[3]:.4f})")
            if step == steps:
                break
    return model, time.perf_counter() - t0


@torch.no_grad()
def predict(model, images, anchors):
    """이미지마다 (NMS 전 후보, NMS 후 결과). 각각 dict(boxes (N, 4), scores (N,), labels (N,))."""
    model.eval()
    out = torch.cat([model(images[i:i + 100]) for i in range(0, len(images), 100)])
    boxes_all = decode(out[..., 1 + K:], anchors).clamp(0, 64)                # (n, anchor 수, 4)
    score_all = torch.sigmoid(out[..., :1]) * out[..., 1:1 + K].softmax(-1)  # (n, anchor 수, K)
    res = []
    for bx, sc in zip(boxes_all, score_all):
        a, c = (sc >= SCORE_MIN).nonzero(as_tuple=True)                       # (anchor, class) 쌍
        pre = {"boxes": bx[a], "scores": sc[a, c], "labels": c}
        keep = batched_nms(pre["boxes"], pre["scores"], pre["labels"], NMS_IOU)[:MAX_DET]
        res.append((pre, {k: v[keep] for k, v in pre.items()}))
    return res


def match(pred, gb, gl, s_thr=0.5, iou_thr=0.5):
    """score ≥ s_thr인 예측을 점수 순으로 같은 class의 짝 없는 정답과 짝짓는다. (TP, FP, 중복, 예측 수)."""
    keep = pred["scores"] >= s_thr
    pb, ps, pl = pred["boxes"][keep], pred["scores"][keep], pred["labels"][keep]
    order = ps.argsort(descending=True, stable=True)
    used = torch.zeros(len(gb), dtype=torch.bool)
    iou = box_iou(pb, gb) if len(gb) else torch.zeros(len(pb), 0)
    tp = fp = dup = 0
    for i in order.tolist():
        same = gl == pl[i]
        cand = iou[i].masked_fill(~same | used, -1.0)
        j = int(cand.argmax()) if len(gb) else -1
        if j >= 0 and cand[j] >= iou_thr:
            tp, used[j] = tp + 1, True
        else:
            fp += 1
            dup += bool(len(gb) and iou[i].masked_fill(~same, -1.0).max() >= iou_thr)
    return tp, fp, dup, int(keep.sum())


def measure(results, test):
    n_img, n_gt = len(results), sum(len(b) for b in test["boxes"])
    rows = {}
    for which in (0, 1):
        tp = fp = dup = n05 = n005 = 0
        for r, gb, gl in zip(results, test["boxes"], test["labels"]):
            a, b, c, d = match(r[which], gb, gl)
            tp, fp, dup, n05, n005 = tp + a, fp + b, dup + c, n05 + d, n005 + len(r[which]["scores"])
        rows["NMS 전" if which == 0 else "NMS 후"] = {
            "precision": tp / max(1, tp + fp), "recall": tp / n_gt, "예측/이미지(score≥0.05)": n005 / n_img,
            "예측/이미지(score≥0.5)": n05 / n_img, "중복/이미지(score≥0.5)": dup / n_img, "TP": tp, "FP": fp, "중복": dup}
    return rows, n_gt / n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--time-only", type=int, default=0, help="이 step 수만 학습하고 평가 없이 시간만 잰다")
    ap.add_argument("--dump", default="", help="첫 seed의 test 앞 8장 예측(NMS 전·후)을 이 JSON 파일에 쓴다")
    args = ap.parse_args()
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    t = time.perf_counter()
    train_d, test_d = make_shapes(4000, TRAIN_SEED), make_shapes(500, TEST_SEED)
    km, anchors = make_anchors(train_d)
    targets = build_targets(train_d, anchors)
    print(f"시간: 데이터 생성·anchor·target {time.perf_counter() - t:.1f}초")
    print("k-means anchor (w, h):", [tuple(round(v, 2) for v in c) for c in km.tolist()], "· anchor", tuple(anchors.shape))
    st = targets[0]
    print(f"train 배정: 이미지당 positive {(st == 1).sum() / len(st):.2f} · negative {(st == 0).sum() / len(st):.2f} · 무시 {(st == -1).sum() / len(st):.2f}")
    if args.time_only:
        _, dt = train(args.seeds[0], train_d["images"], targets, steps=args.time_only, log=False)
        print(f"시간: seed {args.seeds[0]} {args.time_only} step {dt:.2f}초, {1000 * dt / args.time_only:.1f} ms/step, "
              f"{STEPS} step 어림 {dt / args.time_only * STEPS:.0f}초")
        return
    summary = []
    for seed in args.seeds:
        print(f"모델 seed {seed}")
        model, dt = train(seed, train_d["images"], targets)
        print(f"시간: 학습 {STEPS} step {dt:.1f}초 ({1000 * dt / STEPS:.1f} ms/step)")
        t = time.perf_counter()
        res = predict(model, test_d["images"], anchors)
        rows, gt_per = measure(res, test_d)
        print(f"시간: 예측과 측정 {time.perf_counter() - t:.1f}초")
        print(f"  test 500장, 정답 {gt_per:.2f}개/이미지")
        for k, v in rows.items():
            print(f"  {k}: precision {v['precision']:.4f} · recall {v['recall']:.4f} · 예측/이미지 score≥0.05 {v['예측/이미지(score≥0.05)']:.2f}"
                  f" · score≥0.5 {v['예측/이미지(score≥0.5)']:.2f} · 중복/이미지 {v['중복/이미지(score≥0.5)']:.3f} (TP {v['TP']} · FP {v['FP']} · 중복 {v['중복']})")
        summary.append(rows)
        if args.dump and seed == args.seeds[0]:
            pick = lambda d: {k: v.tolist() for k, v in d.items()}
            dump = [{"gt_boxes": test_d["boxes"][i].tolist(), "gt_labels": test_d["labels"][i].tolist(),
                     "pre": pick(res[i][0]), "post": pick(res[i][1])} for i in range(8)]
            with open(args.dump, "w") as f:
                json.dump({"seed": seed, "anchors_wh": km.tolist(), "images": dump}, f)
    if len(summary) > 1:
        print(f"요약(seed {args.seeds}, 평균 ± standard deviation)")
        for which in ("NMS 전", "NMS 후"):
            for key in ("precision", "recall", "예측/이미지(score≥0.05)", "예측/이미지(score≥0.5)", "중복/이미지(score≥0.5)"):
                vals = [r[which][key] for r in summary]
                print(f"  {which} {key}: {' · '.join(f'{v:.4f}' for v in vals)} → {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}")


if __name__ == "__main__":
    main()
