"""6.8장 §4: panoptic quality(PQ)·segmentation quality(SQ)·recognition quality(RQ)의 직접 구현과 측정.

panoptic map은 이 책의 약속(6.4장 §2.4)을 따른다: 배경 0(stuff 한 class), 물체 (label + 1) × 1000 + j(things 세 class).
VOID(−1) 픽셀은 정답에서 평가하지 않는 픽셀이다. 합성 도형에는 VOID가 없고, 손 계산에서만 쓴다.
  segments      panoptic map → {번호: (class, mask)}
  match_image   한 이미지에서 같은 class 안의 IoU > 0.5 쌍(TP), 쌍 없는 예측(FP)·정답(FN)
  pq            이미지 목록 → class마다 test 전체의 TP·FP·FN과 TP IoU 합을 모아 PQ·SQ·RQ
  inject        정답에 오류(합치기·쪼개기·class 바꾸기·경계 1픽셀 침식)를 넣은 예측
그대로 실행하면 손 계산, 정답마다 IoU > 0.5인 예측 수를 센 확인, 오류를 넣은 예측의 PQ를 출력한다.
  --seeds 5,6,7,8,9   오류 위치를 고르는 seed
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from metrics import boundary, confusion, from_confusion      # noqa: E402
from shapes import TEST_SEED, make_shapes                    # noqa: E402

VOID = -1
NC = 4                                                       # class 0 배경(stuff), 1~3 정사각형·원·삼각형(things)
THINGS, STUFF = [1, 2, 3], [0]


def cls_of(v):
    return v // 1000                                         # 0 → 배경, (label + 1) × 1000 + j → label + 1


def segments(pan):
    """panoptic map (H, W) → {번호: (class, bool mask)}. VOID는 segment가 아니다."""
    return {v: (cls_of(v), pan == v) for v in pan.unique().tolist() if v != VOID}


def match_image(gt, pr, thr=0.5, strict=True):
    """한 이미지의 정답·예측 panoptic map → (TP 목록 [(class, IoU)], FP class 목록, FN class 목록, 쌍 수 세기용 dict)."""
    gs, ps = segments(gt), segments(pr)
    void = gt == VOID
    iou = {}
    for gv, (gc, gm) in gs.items():
        for pv, (pc, pm) in ps.items():
            if gc != pc:
                continue                                     # 같은 class 안에서만 쌍을 찾는다
            pm_nv = pm & ~void                               # 예측에서 정답이 VOID인 픽셀을 빼고 IoU를 센다
            inter = int((gm & pm_nv).sum())
            if inter:
                iou[gv, pv] = inter / int((gm | pm_nv).sum())
    ok = (lambda x: x > thr) if strict else (lambda x: x >= thr)
    pairs = [(g, p, v) for (g, p), v in iou.items() if ok(v)]
    tp = [(gs[g][0], v) for g, p, v in pairs]
    mg, mp = {g for g, _, _ in pairs}, {p for _, p, _ in pairs}
    fn = [c for g, (c, _) in gs.items() if g not in mg]
    fp = []
    for p, (c, m) in ps.items():
        if p in mp:
            continue
        n = int(m.sum())
        if int((m & void).sum()) / n > thr:                  # VOID가 대부분인 쌍 없는 예측은 FP로 세지 않는다
            continue
        fp.append(c)
    per_g = {g: sum(1 for gg, _, _ in pairs if gg == g) for g in gs}
    per_p = {p: sum(1 for _, pp, _ in pairs if pp == p) for p in ps}
    return tp, fp, fn, (per_g, per_p)


def pq(gts, prs):
    """정답·예측 panoptic map 목록 → class별 PQ·SQ·RQ, 평균(전체·things·stuff), things의 TP·FP·FN 수."""
    acc = {c: [0, 0, 0, 0.0] for c in range(NC)}             # TP, FP, FN, TP IoU 합
    for gt, pr in zip(gts, prs):
        tp, fp, fn, _ = match_image(gt, pr)
        for c, v in tp:
            acc[c][0] += 1
            acc[c][3] += v
        for c in fp:
            acc[c][1] += 1
        for c in fn:
            acc[c][2] += 1
    per = {}
    for c, (t, f, n, s) in acc.items():
        if t + f + n == 0:
            continue                                         # 정답에도 예측에도 없는 class는 평균에서 뺀다
        sq = s / t if t else 0.0
        rq = t / (t + 0.5 * f + 0.5 * n)
        per[c] = {"PQ": sq * rq, "SQ": sq, "RQ": rq, "TP": t, "FP": f, "FN": n}
    mean = lambda cs, k: sum(per[c][k] for c in cs if c in per) / len([c for c in cs if c in per])
    out = {k: mean(range(NC), k) for k in ("PQ", "SQ", "RQ")}
    out["PQ_th"], out["PQ_st"] = mean(THINGS, "PQ"), mean(STUFF, "PQ")
    out["SQ_th"], out["RQ_th"] = mean(THINGS, "SQ"), mean(THINGS, "RQ")
    out["things"] = {k: sum(per[c][k] for c in THINGS if c in per) for k in ("TP", "FP", "FN")}
    out["per_class"] = per
    return out


def hand():
    """본문 §4.3의 손 계산: 8×8, 정답 물체 셋과 예측 물체 셋(모두 정사각형 class)."""
    gt = torch.zeros(8, 8, dtype=torch.int64)
    gt[0:4, 0:4] = 1001                                      # g1 16픽셀
    gt[0:3, 5:8] = 1002                                      # g2 9픽셀
    gt[5:7, 5:7] = 1003                                      # g3 4픽셀
    pr = torch.zeros(8, 8, dtype=torch.int64)
    pr[0:4, 1:5] = 1001                                      # p1: g1을 한 칸 오른쪽으로
    pr[0:4, 5:8] = 1002                                      # p2: g2보다 한 줄 길다
    pr[5:8, 0:2] = 1003                                      # p3: 배경 위의 예측
    tp, fp, fn, _ = match_image(gt, pr)
    return gt, pr, tp, fp, fn, pq([gt], [pr])


def check_unique(trials=5000, seed=0):
    """무작위 panoptic 정답·예측(4×4, 한 class, 번호 2~3개를 픽셀마다 무작위로)에서 IoU > 0.5인 쌍이
    정답마다·예측마다 몇 개인지 센다. 같은 쌍을 IoU ≥ 0.5로 세면 둘 이상이 되는 경우도 센다."""
    g = torch.Generator().manual_seed(seed)
    most = {"> 0.5 정답마다": 0, "> 0.5 예측마다": 0, ">= 0.5 정답마다": 0, ">= 0.5 예측마다": 0}
    pairs, over = 0, 0
    for _ in range(trials):
        k = int(torch.randint(2, 4, (1,), generator=g))
        gt = 1000 + torch.randint(1, k + 1, (4, 4), generator=g)
        pr = 1000 + torch.randint(1, k + 1, (4, 4), generator=g)
        tp, _, _, (pg, pp) = match_image(gt, pr, strict=True)
        pairs += len(tp)
        most["> 0.5 정답마다"] = max(most["> 0.5 정답마다"], max(pg.values()))
        most["> 0.5 예측마다"] = max(most["> 0.5 예측마다"], max(pp.values()))
        _, _, _, (pg2, pp2) = match_image(gt, pr, strict=False)
        most[">= 0.5 정답마다"] = max(most[">= 0.5 정답마다"], max(pg2.values()))
        most[">= 0.5 예측마다"] = max(most[">= 0.5 예측마다"], max(pp2.values()))
        over += max(pg2.values()) > 1 or max(pp2.values()) > 1
    return most, pairs, over


def half_example():
    """IoU가 정확히 0.5인 쌍이 둘 생기는 예: 정답 4픽셀을 예측 둘이 2픽셀씩 정확히 나눠 덮는다."""
    gt = torch.zeros(2, 4, dtype=torch.int64)
    gt[:, 1:3] = 1001
    pr = torch.zeros(2, 4, dtype=torch.int64)
    pr[0, 1:3] = 1001
    pr[1, 1:3] = 1002
    return [match_image(gt, pr, strict=s)[0] for s in (True, False)]


def void_example():
    """VOID 규칙 손 계산: 정답 물체 6픽셀 옆에 VOID 4픽셀. 예측 A는 물체와 VOID를 함께 덮고, 예측 B는 VOID 위에만 있다."""
    gt = torch.zeros(4, 6, dtype=torch.int64)
    gt[0:2, 0:3] = 1001
    gt[2:4, 4:6] = VOID
    pr = torch.zeros(4, 6, dtype=torch.int64)
    pr[0:2, 0:4] = 1001                                      # 물체 6픽셀 + 배경 2픽셀
    pr[2:4, 4:6] = 1002                                      # VOID 4픽셀
    return match_image(gt, pr)[:3]


def inject(test, kind, gen):
    """정답 panoptic map에 오류를 넣은 예측 map 목록과 오류를 넣은 이미지 수."""
    out, n = [], 0
    for pan, labels in zip(test["panoptic"], test["labels"]):
        p = pan.clone()
        ids = [(j + 1, int(c)) for j, c in enumerate(labels.tolist())]   # (물체 번호 j, label)
        if kind == "합치기":
            pairs = [(a, b) for a in ids for b in ids if a[0] < b[0] and a[1] == b[1]]
            if pairs:
                (ja, ca), (jb, _) = pairs[int(torch.randint(len(pairs), (1,), generator=gen))]
                p[pan == (ca + 1) * 1000 + jb] = (ca + 1) * 1000 + ja
                n += 1
        elif kind == "쪼개기":
            j, c = ids[int(torch.randint(len(ids), (1,), generator=gen))]
            v = (c + 1) * 1000 + j
            m = pan == v
            cols = m.nonzero()[:, 1]
            mid = cols.float().median()
            right = m & (torch.arange(64)[None, :] > mid)
            p[right] = (c + 1) * 1000 + 100 + j                # 오른쪽에 새 번호
            n += 1
        elif kind == "class 바꾸기":
            j, c = ids[int(torch.randint(len(ids), (1,), generator=gen))]
            others = [x for x in range(3) if x != c]
            c2 = others[int(torch.randint(2, (1,), generator=gen))]
            p[pan == (c + 1) * 1000 + j] = (c2 + 1) * 1000 + j
            n += 1
        elif kind == "경계 1픽셀 침식":
            edge = boundary(pan) & (pan > 0)                     # 다른 번호와 맞닿은 물체 픽셀
            p[edge] = 0
            n += 1
        out.append(p)
    return out, n


def semantic_miou(gts, prs):
    cm = sum(confusion(cls_of(p), cls_of(g), NC) for g, p in zip(gts, prs))
    return from_confusion(cm)["miou"]


def fmt(r):
    t = r["things"]
    return (f"PQ {r['PQ']:.4f} SQ {r['SQ']:.4f} RQ {r['RQ']:.4f} · PQ_th {r['PQ_th']:.4f} (SQ_th {r['SQ_th']:.4f}, "
            f"RQ_th {r['RQ_th']:.4f}) · PQ_st {r['PQ_st']:.4f} · things TP {t['TP']} FP {t['FP']} FN {t['FN']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5,6,7,8,9")
    seeds = [int(s) for s in ap.parse_args().seeds.split(",")]
    print("torch", torch.__version__)
    gt, pr, tp, fp, fn, r = hand()
    print("손 계산 TP", [(c, round(v, 4)) for c, v in tp], "FP", fp, "FN", fn)
    for c, v in r["per_class"].items():
        print(f"  class {c}: PQ {v['PQ']:.4f} SQ {v['SQ']:.4f} RQ {v['RQ']:.4f} TP {v['TP']} FP {v['FP']} FN {v['FN']}")
    print("  " + fmt(r))
    most, pairs, over = check_unique()
    print("무작위 5,000쌍에서 쌍 수의 최댓값", most, f"· IoU > 0.5인 쌍 {pairs}개 · ≥ 0.5로 세면 쌍이 둘 이상인 쌍 {over}개")
    print("IoU 0.5 정확히 둘: > 0.5의 TP", half_example()[0], "· ≥ 0.5의 TP", half_example()[1])
    print("VOID 손 계산(TP, FP, FN):", void_example())
    test = make_shapes(500, TEST_SEED)
    gts = list(test["panoptic"])
    print(f"test seed {TEST_SEED}: 이미지 {len(gts)}장, 물체 {sum(len(l) for l in test['labels'])}개")
    base = pq(gts, gts)
    print("정답 그대로:", fmt(base), f"· mIoU(4) {semantic_miou(gts, gts):.4f}")
    prs, n = inject(test, "경계 1픽셀 침식", None)
    r = pq(gts, prs)
    print(f"경계 1픽셀 침식(이미지 {n}장):", fmt(r), f"· mIoU(4) {semantic_miou(gts, prs):.4f}")
    for kind in ("합치기", "쪼개기", "class 바꾸기"):
        rows = []
        for s in seeds:
            prs, n = inject(test, kind, torch.Generator().manual_seed(s))
            r = pq(gts, prs)
            rows.append(r)
            print(f"[seed {s}] {kind}(이미지 {n}장):", fmt(r), f"· mIoU(4) {semantic_miou(gts, prs):.4f}")
        for k in ("PQ", "SQ", "RQ", "PQ_th", "SQ_th", "RQ_th", "PQ_st"):
            v = torch.tensor([x[k] for x in rows], dtype=torch.float64)
            print(f"  {kind} {k}: 평균 {v.mean():.4f} ± {v.std():.4f} ({v.min():.4f}~{v.max():.4f})")
