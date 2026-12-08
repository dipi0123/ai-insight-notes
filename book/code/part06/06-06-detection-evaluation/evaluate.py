"""6.6장 §4·§5·§6: 6.5장 §7의 detector를 같은 설정으로 다시 학습하고 AP·F1·bootstrap·오류 분해를 잰다.

detector.py(6.5장에서 바이트 그대로 복사)의 학습·예측·측정을 그대로 부른 뒤, 이 장의 평가기(match.py·ap.py·errors.py)로 잰다.
6.5장 본문과 같은 값이 나오는지 보도록 detector.py의 측정 줄(score ≥ 0.5의 precision·recall 등)도 같은 형식으로 출력한다.

  python evaluate.py --seeds 5            # seed 하나(약 1분)
  python evaluate.py                      # seed 5~9
  python evaluate.py --time-only 30       # 30 step만 학습하고, 평가 계산을 모두 돌린 뒤 시간만 출력한다
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from ap import ap_ch38, ap_coco101, ap_voc11, ap_voc_all, coco_ap_table, collect, evaluate, pr_curve, summarize
from detector import STEPS, build_targets, make_anchors, measure, predict, train
from errors import TYPES, ap50, classify_image, count
from match import IOU_THRS, iou64, match_coco, match_voc, sort_desc
from shapes import K, NAMES, TEST_SEED, TRAIN_SEED, VAL_SEED, make_shapes

T50 = torch.tensor([0.5], dtype=torch.float64)
AREAS = {"small": (0 ** 2, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e5 ** 2)}


def gts_of(d):
    return [{"boxes": b, "labels": l} for b, l in zip(d["boxes"], d["labels"])]


def interp_four(per_image):
    """IoU 0.5의 같은 matching에서 보간 넷의 AP(class 평균)."""
    vals = {"coco101": [], "voc11": [], "voc_all": [], "ch38": []}
    for c in range(len(per_image[0])):
        sc, tp, n_gt = collect(per_image, c)
        if n_gt == 0:
            continue
        rc, pr = pr_curve(sc, tp[:1], n_gt)
        vals["coco101"].append(ap_coco101(rc[0], pr[0])[0])
        vals["voc11"].append(ap_voc11(rc[0], pr[0]))
        vals["voc_all"].append(ap_voc_all(rc[0], pr[0]))
        vals["ch38"].append(ap_ch38(sc, tp[0], n_gt))
    return {k: sum(v) / len(v) for k, v in vals.items()}


def area_ap(per_image, preds, gts, rng):
    """넓이 범위 하나의 AP@[.5:.95]. 정답이 모두 범위 안이거나 모두 밖인 경우만 다룬다(이 데이터가 그렇다).

    모두 밖이면 −1(cocoeval: 정답이 없는 설정). 모두 안이면 matching되지 않고 넓이가 범위 밖인 예측을 ignore로 빼고 잰다.
    """
    lo, hi = rng
    area = torch.cat([(g["boxes"][:, 2] - g["boxes"][:, 0]) * (g["boxes"][:, 3] - g["boxes"][:, 1]) for g in gts])
    inside = (area >= lo) & (area <= hi)
    if not inside.any():
        return -1.0
    if not inside.all():
        raise NotImplementedError("정답이 범위 안팎에 섞인 경우는 이 장의 평가기가 다루지 않는다")
    trimmed = []
    for img, p in zip(per_image, preds):
        row = []
        for r in img:
            b = p["boxes"][r["idx"]]
            a = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            out = (a < lo) | (a > hi)
            keep = ~(out[None, :] & ~r["tp"])                     # (T, D): matching되지 않고 범위 밖이면 뺀다
            row.append({**r, "keep": keep})
        trimmed.append(row)
    T, n_cls = len(IOU_THRS), len(per_image[0])
    table = -torch.ones(T, n_cls, dtype=torch.float64)
    for c in range(n_cls):
        n_gt = sum(img[c]["n_gt"] for img in trimmed)
        if n_gt == 0:
            continue
        for t in range(T):
            sc = torch.cat([img[c]["scores"][img[c]["keep"][t]] for img in trimmed])
            tp = torch.cat([img[c]["tp"][t][img[c]["keep"][t]] for img in trimmed])
            rc, pr = pr_curve(sc, tp[None], n_gt)
            table[t, c] = ap_coco101(rc[0], pr[0])[0]
    return summarize(table)["AP@[.5:.95]"]


def voc_compare(preds, gts):
    """IoU 0.5에서 VOC 규칙(Detectron voc_eval)과 COCO 규칙의 판정이 갈린 예측 수와, VOC 규칙 + all-point AP50."""
    diff, n = 0, 0
    per_cls = {c: ([], [], 0) for c in range(K)}
    for p, g in zip(preds, gts):
        for c in range(K):
            pi, gi = (p["labels"] == c).nonzero()[:, 0], (g["labels"] == c).nonzero()[:, 0]
            order = pi[sort_desc(p["scores"][pi])]
            iou = iou64(p["boxes"][order], g["boxes"][gi])
            coco = match_coco(iou, T50)[0][0]
            voc = match_voc(iou, 0.5)
            diff += int((coco != voc).sum())
            n += len(order)
            s, t, m = per_cls[c]
            per_cls[c] = (s + [p["scores"][order].double()], t + [voc], m + len(gi))
    aps = []
    for c, (s, t, m) in per_cls.items():
        rc, pr = pr_curve(torch.cat(s), torch.cat(t)[None], m)
        aps.append(ap_voc_all(rc[0], pr[0]))
    return diff, n, sum(aps) / len(aps)


def pooled(per_image):
    """IoU 0.5에서 class를 모두 합친 (score 내림차순 score, TP), 정답 수."""
    sc = torch.cat([r["scores"] for img in per_image for r in img])
    tp = torch.cat([r["tp"][0] for img in per_image for r in img])
    n_gt = sum(r["n_gt"] for img in per_image for r in img)
    order = sort_desc(sc)
    return sc[order], tp[order], n_gt


def f1_at(per_image, s_min):
    sc, tp, n_gt = pooled(per_image)
    keep = sc >= s_min
    a, n = int(tp[keep].sum()), int(keep.sum())
    p, r = (a / n if n else 0.0), a / n_gt
    return p, r, (2 * a / (n + n_gt))


def best_f1(per_image):
    """score 값마다 threshold를 두고(같은 score는 함께) F1이 가장 큰 threshold. 같은 F1이면 큰 threshold."""
    sc, tp, n_gt = pooled(per_image)
    last = torch.cat([sc[1:] != sc[:-1], torch.tensor([True])])
    a = tp.double().cumsum(0)[last]
    n = torch.arange(1, len(sc) + 1, dtype=torch.float64)[last]
    f1 = 2 * a / (n + n_gt)
    i = int(f1.argmax())                                          # 처음 나온 최댓값 = 가장 큰 threshold
    return sc[last][i].item(), f1[i].item()


def bootstrap(per_image, n_boot=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(per_image)
    ap50s, aps = [], []
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=g).tolist()
        s = summarize(coco_ap_table(per_image, order=idx))
        ap50s.append(s["AP50"])
        aps.append(s["AP@[.5:.95]"])
    q = lambda xs: torch.quantile(torch.tensor(xs, dtype=torch.float64), torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return q(ap50s), q(aps)


def run_eval(res_test, res_val, test, val, quiet=False):
    say = (lambda *a, **k: None) if quiet else print
    out, timing = {}, {}
    gts_t, gts_v = gts_of(test), gts_of(val)
    post = [r[1] for r in res_test]
    pre = [r[0] for r in res_test]

    t = time.perf_counter()
    per_image, table, summ = evaluate(post, gts_t, K)
    timing["COCO 평가(NMS 후)"] = time.perf_counter() - t
    out["summary"] = summ
    out["ap_by_iou"] = [table[i][table[i] > -1].mean().item() for i in range(len(IOU_THRS))]
    out["ap50_by_class"] = table[0].tolist()
    say(f"  [COCO 평가기, test, NMS 후] AP@[.5:.95] {summ['AP@[.5:.95]']:.4f} · AP50 {summ['AP50']:.4f} · AP75 {summ['AP75']:.4f}")
    say("  IoU threshold별 AP:", " · ".join(f"{th:.2f} {v:.4f}" for th, v in zip(IOU_THRS.tolist(), out["ap_by_iou"])))
    say("  class별 AP50:", " · ".join(f"{NAMES[c]} {v:.4f}" for c, v in enumerate(out["ap50_by_class"])))

    t = time.perf_counter()
    _, _, agn = evaluate(post, gts_t, K, use_cats=False)
    out["agnostic"] = agn
    say(f"  class 무관(useCats=0) AP50 {agn['AP50']:.4f} · AP@[.5:.95] {agn['AP@[.5:.95]']:.4f}")
    out["maxdets"] = {m: summarize(coco_ap_table(per_image, max_det=m)) for m in (1, 10, 100)}
    say("  maxDets별 AP@[.5:.95]:", " · ".join(f"{m} {v['AP@[.5:.95]']:.4f}" for m, v in out["maxdets"].items()),
        "| AP50:", " · ".join(f"{m} {v['AP50']:.4f}" for m, v in out["maxdets"].items()))
    out["area"] = {k: area_ap(per_image, post, gts_t, rng) for k, rng in AREAS.items()}
    say("  넓이 범위별 AP@[.5:.95]:", " · ".join(f"{k} {v:.4f}" for k, v in out["area"].items()))
    out["interp"] = interp_four(per_image)
    say("  IoU 0.5의 보간 넷:", " · ".join(f"{k} {v:.4f}" for k, v in out["interp"].items()))
    timing["class 무관·maxDets·넓이·보간"] = time.perf_counter() - t

    t = time.perf_counter()
    _, _, pre_s = evaluate(pre, gts_t, K)
    out["pre_nms"] = pre_s
    say(f"  NMS 전 예측으로: AP50 {pre_s['AP50']:.4f} · AP@[.5:.95] {pre_s['AP@[.5:.95]']:.4f}")
    diff, n, voc_ap = voc_compare(post, gts_t)
    out["voc"] = {"diff": diff, "n": n, "ap50_voc_rule": voc_ap}
    say(f"  VOC 규칙과 COCO 규칙의 판정이 갈린 예측 {diff}/{n} · VOC 규칙 + all-point AP50 {voc_ap:.4f}")
    timing["NMS 전·VOC 규칙"] = time.perf_counter() - t

    t = time.perf_counter()
    out["f1"] = {}
    for s in (0.3, 0.5, 0.7):
        p, r, f = f1_at(per_image, s)
        out["f1"][s] = (p, r, f)
        say(f"  test score ≥ {s}: precision {p:.4f} · recall {r:.4f} · F1 {f:.4f}")
    th, f = best_f1(per_image)
    out["best_test"] = (th, f)
    say(f"  test에서 가장 좋은 F1 {f:.4f} (score threshold {th:.4f})")
    per_val, _, val_s = evaluate([r[1] for r in res_val], gts_v, K)
    vth, vf = best_f1(per_val)
    p, r, f = f1_at(per_image, vth)
    out["val_pick"] = {"threshold": vth, "val_f1": vf, "test": (p, r, f), "val_ap": val_s}
    say(f"  validation에서 고른 threshold {vth:.4f} (validation F1 {vf:.4f}, AP50 {val_s['AP50']:.4f})"
        f" → test precision {p:.4f} · recall {r:.4f} · F1 {f:.4f}")
    timing["F1·validation"] = time.perf_counter() - t

    t = time.perf_counter()
    b50, bap = bootstrap(per_image)
    out["boot"] = {"AP50": b50, "AP@[.5:.95]": bap}
    say(f"  이미지 bootstrap 1,000번 95% 구간: AP50 {b50[0]:.4f} ~ {b50[1]:.4f} · AP@[.5:.95] {bap[0]:.4f} ~ {bap[1]:.4f}")
    timing["bootstrap"] = time.perf_counter() - t

    t = time.perf_counter()
    cls = [classify_image(p, g, K) for p, g in zip(post, gts_t)]
    tp, fp, n_gt, fn = count(cls, 0.5)
    base = ap50(cls)
    gain = [ap50(cls, drop=k) - base for k in range(len(TYPES))]
    allc = count(cls, 0.0)
    out["errors"] = {"tp": tp, "fp": fp, "n_gt": n_gt, "fn": fn, "ap50": base, "gain": gain, "fp_all": allc[1]}
    say(f"  오류(score ≥ 0.5, IoU 0.5): TP {tp} · FP " + " · ".join(f"{k} {v}" for k, v in zip(TYPES, fp)) + f" · FN {fn}/{n_gt}")
    say("  오류(score ≥ 0.05 전체) FP " + " · ".join(f"{k} {v}" for k, v in zip(TYPES, allc[1])))
    say(f"  한 종류의 FP를 모두 지울 때 AP50 {base:.4f}에서 오르는 양: " + " · ".join(f"{k} +{v:.4f}" for k, v in zip(TYPES, gain)))
    timing["오류 분해"] = time.perf_counter() - t
    return out, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--time-only", type=int, default=0, help="이 step 수만 학습하고 평가 계산을 모두 돌린 뒤 시간만 출력한다")
    ap.add_argument("--json", default="", help="seed별 결과를 이 JSON 파일에 쓴다")
    args = ap.parse_args()
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    t = time.perf_counter()
    train_d, val_d, test_d = make_shapes(4000, TRAIN_SEED), make_shapes(500, VAL_SEED), make_shapes(500, TEST_SEED)
    km, anchors = make_anchors(train_d)
    targets = build_targets(train_d, anchors)
    print(f"시간: 데이터 생성·anchor·target {time.perf_counter() - t:.1f}초")
    print("k-means anchor (w, h):", [tuple(round(v, 2) for v in c) for c in km.tolist()], "· anchor", tuple(anchors.shape))
    st = targets[0]
    print(f"train 배정: 이미지당 positive {(st == 1).sum() / len(st):.2f} · negative {(st == 0).sum() / len(st):.2f} · 무시 {(st == -1).sum() / len(st):.2f}")
    print(f"정답 수: validation {sum(len(b) for b in val_d['boxes'])} · test {sum(len(b) for b in test_d['boxes'])}")
    results = {}
    for seed in args.seeds:
        print(f"모델 seed {seed}")
        steps = args.time_only or STEPS
        model, dt = train(seed, train_d["images"], targets, steps=steps, log=not args.time_only)
        print(f"시간: 학습 {steps} step {dt:.1f}초 ({1000 * dt / steps:.1f} ms/step)")
        t = time.perf_counter()
        res_test = predict(model, test_d["images"], anchors)
        res_val = predict(model, val_d["images"], anchors)
        print(f"시간: 예측(test·validation) {time.perf_counter() - t:.1f}초")
        if not args.time_only:
            rows, gt_per = measure(res_test, test_d)
            print(f"  [6.5장과 같은 측정] test 500장, 정답 {gt_per:.2f}개/이미지")
            for k, v in rows.items():
                print(f"  {k}: precision {v['precision']:.4f} · recall {v['recall']:.4f} · 예측/이미지 score≥0.05 {v['예측/이미지(score≥0.05)']:.2f}"
                      f" · score≥0.5 {v['예측/이미지(score≥0.5)']:.2f} · 중복/이미지 {v['중복/이미지(score≥0.5)']:.3f} (TP {v['TP']} · FP {v['FP']} · 중복 {v['중복']})")
        out, timing = run_eval(res_test, res_val, test_d, val_d, quiet=bool(args.time_only))
        for k, v in timing.items():
            print(f"시간: {k} {v:.1f}초")
        results[seed] = out
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if len(results) > 1 and not args.time_only:
        print(f"요약(seed {args.seeds}, 평균 ± standard deviation)")
        for key in ("AP50", "AP75", "AP@[.5:.95]"):
            vals = [r["summary"][key] for r in results.values()]
            print(f"  {key}: {' · '.join(f'{v:.4f}' for v in vals)} → {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}")


if __name__ == "__main__":
    main()
