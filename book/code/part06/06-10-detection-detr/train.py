"""6.10장 §4·§5: 작은 DETR을 Hungarian loss로 학습하고, 6.5장의 anchor detector와 중복 예측·NMS 효과를 비교한다.

(가) 작은 DETR(detr.py) 1,500 step: matching 비용 −확률 + 5·L1 + 2·(−GIoU), loss는 class cross-entropy(∅ weight 0.1)
     + 5·L1 + 2·(1 − GIoU)를 decoder layer마다 더한다(auxiliary loss). AdamW lr 3e-4, weight decay 1e-4, gradient clipping 0.1.
(나) 6.5장 §7의 anchor detector(detector.py, 바이트 그대로 복사) 600 step.
test에서 두 detector의 AP50·AP75·AP@[.5:.95]를 NMS 없이·있게 재고, score 0.5 이상 예측의 중복 수를 센다.

  python train.py --check                       # 점검 C2: query 순서를 섞어도 loss가 같은가
  python train.py --time-only 30                # 두 detector를 30 step씩만 학습하고 시간만
  python train.py --seeds 5                     # seed 하나(약 5분)
  python train.py                               # seed 5~9
  python train.py --ablation fixed --seeds 5    # matching 대신 고정 순서 배정(M3), DETR만
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
import detector                                             # 6.5장 §7의 anchor detector
from ap import evaluate
from boxes import box_iou, cxcywh_to_xyxy, generalized_box_iou, xyxy_to_cxcywh
from detr import N_DEC, N_Q, SmallDETR, postprocess
from matcher import match_batch
from shapes import K, S, TEST_SEED, TRAIN_SEED, make_shapes

STEPS, BATCH, LR, WD, CLIP = 1500, 32, 3e-4, 1e-4, 0.1
C_CLASS, C_L1, C_GIOU = 1.0, 5.0, 2.0       # matching 비용 계수
L_L1, L_GIOU, EOS = 5.0, 2.0, 0.1           # loss 계수와 ∅ weight
M_MAX = 6                                   # 이미지당 정답 수의 최대


def detr_targets(data):
    """정답을 고정 크기로 채운다: boxes (n, 6, 4) cxcywh 0~1, labels (n, 6)(빈 칸 −1), 정답 수 (n,)."""
    n = len(data["boxes"])
    tb, tl = torch.zeros(n, M_MAX, 4), torch.full((n, M_MAX), -1, dtype=torch.int64)
    tn = torch.zeros(n, dtype=torch.int64)
    for k, (b, l) in enumerate(zip(data["boxes"], data["labels"])):
        tn[k] = len(b)
        tb[k, :len(b)], tl[k, :len(b)] = xyxy_to_cxcywh(b) / S, l
    return tb, tl, tn


@torch.no_grad()
def assign(logits, boxes, tb, tl, tn, how="hungarian"):
    """한 layer의 출력과 정답 → 이미지마다 (query 번호 (M,), 정답 번호 (M,)).

    hungarian: 비용 C (M, N_Q) = C_CLASS·(−확률[정답 class]) + C_L1·L1 + C_GIOU·(−GIoU)의 합이 가장 작은 일대일 할당.
    fixed: 정답을 box 중심 x의 오름차순(같으면 원래 순서)으로 놓고 query 0, 1, …에 차례로 준다(M3 ablation).
    """
    prob = logits.softmax(-1)
    out = [None] * len(tn)
    groups = {}
    for b in range(len(tn)):
        m = int(tn[b])
        if how == "fixed":
            gt = torch.sort(tb[b, :m, 0], stable=True).indices
            out[b] = (torch.arange(m), gt)
            continue
        c_cls = -prob[b][:, tl[b, :m]]                                            # (N_Q, M)
        c_l1 = torch.cdist(boxes[b], tb[b, :m], p=1)
        c_giou = -generalized_box_iou(cxcywh_to_xyxy(boxes[b]), cxcywh_to_xyxy(tb[b, :m]))
        groups.setdefault(m, []).append((b, (C_CLASS * c_cls + C_L1 * c_l1 + C_GIOU * c_giou).T))
    for m, items in groups.items():
        q = match_batch(torch.stack([c for _, c in items]))                      # (g, M): 정답 j에 준 query
        for (b, _), qb in zip(items, q):
            out[b] = (qb, torch.arange(m))
    return out


def layer_loss(logits, boxes, tb, tl, tn, pairs):
    """Hungarian loss 한 layer. class는 모든 query의 weighted cross-entropy, box는 짝지은 쌍만 정답 수로 나눈다."""
    target = torch.full(logits.shape[:2], K, dtype=torch.int64)                   # 짝 없는 query는 ∅
    weight = torch.ones(K + 1)
    weight[K] = EOS
    pb, gb = [], []
    for b, (qi, gi) in enumerate(pairs):
        target[b, qi] = tl[b, gi]
        pb.append(boxes[b, qi])
        gb.append(tb[b, gi])
    l_cls = F.cross_entropy(logits.reshape(-1, K + 1), target.reshape(-1), weight=weight)
    pb, gb = torch.cat(pb), torch.cat(gb)
    n_box = max(1, len(gb))
    l_l1 = (pb - gb).abs().sum() / n_box
    l_giou = (1 - torch.diagonal(generalized_box_iou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(gb)))).sum() / n_box
    return l_cls, l_l1, l_giou


def hungarian_loss(all_logits, all_boxes, tb, tl, tn, how="hungarian"):
    """decoder layer마다 matching을 새로 하고 loss를 더한다(auxiliary loss). (합, 마지막 layer의 (class, L1, GIoU))."""
    total, last = 0.0, None
    for logits, boxes in zip(all_logits, all_boxes):
        pairs = assign(logits, boxes, tb, tl, tn, how)
        l_cls, l_l1, l_giou = layer_loss(logits, boxes, tb, tl, tn, pairs)
        total = total + l_cls + L_L1 * l_l1 + L_GIOU * l_giou
        last = (l_cls, l_l1, l_giou)
    return total, last


def check_permutation(seed=5):
    """점검 C2: query 순서를 섞어도 loss가 같다. 무작위 출력, 정답 0·2·4·6개인 이미지 넷."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(N_DEC, 4, N_Q, K + 1, generator=g)
    boxes = torch.rand(N_DEC, 4, N_Q, 4, generator=g) * 0.5 + 0.25
    tb, tl, tn = torch.zeros(4, M_MAX, 4), torch.full((4, M_MAX), -1), torch.tensor([0, 2, 4, 6])
    for b, m in enumerate(tn.tolist()):
        tb[b, :m, :2] = torch.rand(m, 2, generator=g) * 0.6 + 0.2                 # 중심 0.2~0.8
        tb[b, :m, 2:] = torch.rand(m, 2, generator=g) * 0.25 + 0.05               # 너비·높이 0.05~0.3
        tl[b, :m] = torch.randint(0, K, (m,), generator=g)
    base, _ = hungarian_loss(logits, boxes, tb, tl, tn)
    worst = 0.0
    for _ in range(20):
        perm = torch.randperm(N_Q, generator=g)
        other, _ = hungarian_loss(logits[:, :, perm], boxes[:, :, perm], tb, tl, tn)
        worst = max(worst, abs(other.item() - base.item()))
    fixed, _ = hungarian_loss(logits, boxes, tb, tl, tn, "fixed")
    fixed_p, _ = hungarian_loss(logits[:, :, perm], boxes[:, :, perm], tb, tl, tn, "fixed")
    print(f"C2: loss {base.item():.6f} · query 순서를 20번 섞은 loss와의 최대 차이 {worst:.2e}")
    print(f"    고정 순서 배정이면 순서를 섞기 전 {fixed.item():.6f} · 섞은 뒤 {fixed_p.item():.6f}")
    return worst


def train_detr(seed, images, targets, steps=STEPS, how="hungarian", log=True):
    torch.manual_seed(seed)
    model = SmallDETR()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    ds = torch.utils.data.TensorDataset(images, *targets)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=0,
                                         generator=torch.Generator().manual_seed(seed))
    model.train()
    step, hist, t0 = 0, [], time.perf_counter()
    while step < steps:
        for x, tb, tl, tn in loader:
            logits, boxes = model(x)
            loss, (l_cls, l_l1, l_giou) = hungarian_loss(logits, boxes, tb, tl, tn, how)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            hist.append([loss.item(), l_cls.item(), l_l1.item(), l_giou.item()])
            step += 1
            if log and step % 100 == 0:
                m = torch.tensor(hist[-100:]).mean(0).tolist()
                print(f"  step {step}: 앞 100 step 평균 loss {m[0]:.4f} (마지막 layer class {m[1]:.4f} · L1 {m[2]:.4f} · 1−GIoU {m[3]:.4f})")
            if step == steps:
                break
    return model, time.perf_counter() - t0


@torch.no_grad()
def detr_outputs(model, images):
    model.eval()
    outs = [model(images[i:i + 100]) for i in range(0, len(images), 100)]
    return torch.cat([o[0] for o in outs], 1), torch.cat([o[1] for o in outs], 1)   # (N_DEC, n, N_Q, ·)


def count_dups(preds, s_thr=0.5, iou_thr=0.5):
    """score ≥ s_thr 예측 가운데, 자기보다 앞(score 내림차순, 같으면 앞 index)의 같은 class 예측과 IoU > iou_thr인 것의 수.
    (중복 합, score ≥ s_thr 예측 합)."""
    dup = n = 0
    for p in preds:
        keep = p["scores"] >= s_thr
        b, s, l = p["boxes"][keep], p["scores"][keep], p["labels"][keep]
        order = s.argsort(descending=True, stable=True)
        b, l = b[order], l[order]
        iou = box_iou(b, b) if len(b) else torch.zeros(0, 0)
        for i in range(len(b)):
            earlier = (l[:i] == l[i]) & (iou[i, :i] > iou_thr)
            dup += bool(earlier.any())
        n += len(b)
    return dup, n


def summarize(preds, gts, n_img):
    _, _, summ = evaluate(preds, gts, K)
    dup, n05 = count_dups(preds)
    return {"AP50": summ["AP50"], "AP75": summ["AP75"], "AP@[.5:.95]": summ["AP@[.5:.95]"],
            "dup_per_img": dup / n_img, "pred05_per_img": n05 / n_img, "dup_ratio": dup / max(1, n05),
            "pred_per_img": sum(len(p["scores"]) for p in preds) / n_img}


def fmt(r):
    return (f"AP50 {r['AP50']:.4f} · AP75 {r['AP75']:.4f} · AP@[.5:.95] {r['AP@[.5:.95]']:.4f} · 중복/이미지 {r['dup_per_img']:.3f}"
            f" · score≥0.5 예측/이미지 {r['pred05_per_img']:.2f} · 중복 비율 {r['dup_ratio']:.3f} · score≥0.05 예측/이미지 {r['pred_per_img']:.2f}")


def tolist(d):
    return {k: v.tolist() for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--time-only", type=int, default=0, help="두 detector를 이 step 수만 학습하고 평가 없이 시간만 잰다")
    ap.add_argument("--ablation", choices=["fixed"], default=None, help="fixed: 고정 순서 배정으로 DETR만 학습(M3)")
    ap.add_argument("--check", action="store_true", help="점검 C2만 돌린다")
    ap.add_argument("--json", default="", help="결과와 그림용 예측(첫 seed의 test 앞 8장)을 이 JSON 파일에 쓴다")
    args = ap.parse_args()
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    if args.check:
        check_permutation()
        return
    t = time.perf_counter()
    train_d, test_d = make_shapes(4000, TRAIN_SEED), make_shapes(500, TEST_SEED)
    targets = detr_targets(train_d)
    gts = [{"boxes": b, "labels": l} for b, l in zip(test_d["boxes"], test_d["labels"])]
    n_img = len(gts)
    km, anchors = detector.make_anchors(train_d)
    anchor_targets = detector.build_targets(train_d, anchors)
    print(f"시간: 데이터 생성·target {time.perf_counter() - t:.1f}초")
    print(f"train {len(train_d['boxes'])}장 정답 {int(targets[2].sum())}개 · test {n_img}장 정답 {sum(len(b) for b in test_d['boxes'])}개")
    how = "fixed" if args.ablation == "fixed" else "hungarian"
    if args.time_only:
        _, dt = train_detr(args.seeds[0], train_d["images"], targets, steps=args.time_only, how=how, log=False)
        print(f"시간: (가) DETR seed {args.seeds[0]} {args.time_only} step {dt:.2f}초, {1000 * dt / args.time_only:.1f} ms/step, "
              f"{STEPS} step 어림 {dt / args.time_only * STEPS:.0f}초")
        if not args.ablation:
            _, dt = detector.train(args.seeds[0], train_d["images"], anchor_targets, steps=args.time_only, log=False)
            print(f"시간: (나) anchor detector seed {args.seeds[0]} {args.time_only} step {dt:.2f}초, {1000 * dt / args.time_only:.1f} ms/step, "
                  f"{detector.STEPS} step 어림 {dt / args.time_only * detector.STEPS:.0f}초")
        return
    results = {}
    for seed in args.seeds:
        r = {}
        print(f"모델 seed {seed} · (가) 작은 DETR" + (" · 고정 순서 배정(M3)" if how == "fixed" else ""))
        model, dt = train_detr(seed, train_d["images"], targets, how=how)
        print(f"시간: (가) 학습 {STEPS} step {dt:.1f}초 ({1000 * dt / STEPS:.1f} ms/step)")
        r["time_detr"] = dt
        t = time.perf_counter()
        logits, boxes = detr_outputs(model, test_d["images"])
        r["detr"] = []
        for l in range(N_DEC):
            row = {}
            for nm, use in (("NMS 없음", False), ("NMS 있음", True)):
                row[nm] = summarize(postprocess(logits[l], boxes[l], use_nms=use), gts, n_img)
                print(f"  (가) decoder layer {l + 1} {nm}: {fmt(row[nm])}")
            row["NMS 이득 AP50"] = row["NMS 있음"]["AP50"] - row["NMS 없음"]["AP50"]
            print(f"  (가) decoder layer {l + 1} NMS 이득(AP50) {row['NMS 이득 AP50']:+.4f}")
            r["detr"].append(row)
        print(f"시간: (가) 예측과 평가 {time.perf_counter() - t:.1f}초")
        if args.json and seed == args.seeds[0]:
            pairs = assign(logits[-1][:8], boxes[-1][:8], *[x[:8] for x in detr_targets({"boxes": test_d["boxes"][:8], "labels": test_d["labels"][:8]})])
            prob = logits[-1][:8].softmax(-1)
            costs = []
            for b in range(8):
                tb = xyxy_to_cxcywh(test_d["boxes"][b]) / S
                c = (C_CLASS * -prob[b][:, test_d["labels"][b]] + C_L1 * torch.cdist(boxes[-1][b], tb, p=1)
                     + C_GIOU * -generalized_box_iou(cxcywh_to_xyxy(boxes[-1][b]), cxcywh_to_xyxy(tb))).T
                costs.append(c.tolist())
            r["dump_detr"] = [{"gt_boxes": test_d["boxes"][i].tolist(), "gt_labels": test_d["labels"][i].tolist(),
                               "layers": [tolist(postprocess(logits[l][i:i + 1], boxes[l][i:i + 1], score_min=0.0)[0]) for l in range(N_DEC)],
                               "cost": costs[i], "match_query": pairs[i][0].tolist(), "match_gt": pairs[i][1].tolist()}
                              for i in range(8)]
        if how == "hungarian":
            print(f"모델 seed {seed} · (나) anchor detector")
            amodel, dt = detector.train(seed, train_d["images"], anchor_targets)
            print(f"시간: (나) 학습 {detector.STEPS} step {dt:.1f}초 ({1000 * dt / detector.STEPS:.1f} ms/step)")
            r["time_anchor"] = dt
            t = time.perf_counter()
            res = detector.predict(amodel, test_d["images"], anchors)
            r["anchor"] = {}
            for nm, which in (("NMS 없음", 0), ("NMS 있음", 1)):
                r["anchor"][nm] = summarize([x[which] for x in res], gts, n_img)
                print(f"  (나) {nm}: {fmt(r['anchor'][nm])}")
            r["anchor"]["NMS 이득 AP50"] = r["anchor"]["NMS 있음"]["AP50"] - r["anchor"]["NMS 없음"]["AP50"]
            print(f"  (나) NMS 이득(AP50) {r['anchor']['NMS 이득 AP50']:+.4f}")
            rows, _ = detector.measure(res, test_d)
            post = rows["NMS 후"]
            print(f"  (나) 6.5장 §7과 같은 측정: NMS 후 precision {post['precision']:.4f} · recall {post['recall']:.4f}"
                  f" · 예측/이미지 score≥0.05 {post['예측/이미지(score≥0.05)']:.2f}")
            print(f"시간: (나) 예측과 평가 {time.perf_counter() - t:.1f}초")
            last = r["detr"][-1]
            h1 = last["NMS 없음"]["dup_per_img"] < r["anchor"]["NMS 없음"]["dup_per_img"]
            h2 = last["NMS 이득 AP50"] < r["anchor"]["NMS 이득 AP50"]
            r["H1"], r["H2"] = h1, h2
            print(f"  H1(중복: (가) 마지막 layer < (나), NMS 없음) {'성립' if h1 else '불성립'}: "
                  f"{last['NMS 없음']['dup_per_img']:.3f} 대 {r['anchor']['NMS 없음']['dup_per_img']:.3f}")
            print(f"  H2(NMS 이득: (가) 마지막 layer < (나)) {'성립' if h2 else '불성립'}: "
                  f"{last['NMS 이득 AP50']:+.4f} 대 {r['anchor']['NMS 이득 AP50']:+.4f}")
            if args.json and seed == args.seeds[0]:
                r["dump_anchor"] = [{"pre": tolist(res[i][0]), "post": tolist(res[i][1])} for i in range(8)]
        results[str(seed)] = r
    if args.json:
        Path(args.json).write_text(json.dumps({"how": how, "results": results}, ensure_ascii=False))
    if len(args.seeds) > 1 and how == "hungarian":
        print(f"요약(seed {args.seeds}, 평균 ± standard deviation)")
        for name, get in (("(가) 마지막 layer NMS 없음", lambda r: r["detr"][-1]["NMS 없음"]),
                          ("(가) 마지막 layer NMS 있음", lambda r: r["detr"][-1]["NMS 있음"]),
                          ("(나) NMS 없음", lambda r: r["anchor"]["NMS 없음"]), ("(나) NMS 있음", lambda r: r["anchor"]["NMS 있음"])):
            for key in ("AP50", "AP75", "AP@[.5:.95]", "dup_per_img"):
                vals = [get(results[str(s)])[key] for s in args.seeds]
                print(f"  {name} {key}: {' · '.join(f'{v:.4f}' for v in vals)} → {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}")


if __name__ == "__main__":
    main()
