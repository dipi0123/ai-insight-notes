"""6.9장 §4: 평가 label에 오류를 심으면, 정답을 그대로 낸 예측의 AP가 얼마나 깎이나. 학습 없음.

합성 도형 test 500장(seed 63)의 정답 box·class를 그대로 예측으로 내고(score는 U(0, 1)), 평가 label에만 오류를 심는다.
  빠뜨리기: 정답 n개를 지운다 · class 바꾸기: 정답 n개의 class를 다른 class로 · 두 번 적기: 정답 n개를 한 번 더 넣는다
n = round(r × 정답 수), r = 0, 0.1, 0.2, 0.3. 난수 seed 5~9(조건마다 같은 seed로 score → 순열 → 바꿀 class 순서로 뽑는다).

  python eval_noise.py                    # 표와 가설 H1 판정
  python eval_noise.py --json out.json    # seed별 결과를 JSON으로도 쓴다
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from ap import evaluate
from shapes import K, TEST_SEED, make_shapes

SEEDS = [5, 6, 7, 8, 9]
RATES = [0.0, 0.1, 0.2, 0.3]
KINDS = ["빠뜨리기", "class 바꾸기", "두 번 적기"]


def corrupt(gts, kind, n, perm, shift):
    """정답 목록(이미지마다 dict)에서 전체 번호 perm[:n]인 정답에 오류를 심은 새 목록."""
    pick = torch.zeros(len(perm), dtype=torch.bool)
    pick[perm[:n]] = True
    out, start = [], 0
    for gt in gts:
        m = len(gt["labels"])
        sel, sh = pick[start:start + m], shift[start:start + m]
        b, lab = gt["boxes"], gt["labels"]
        if kind == "빠뜨리기":
            b, lab = b[~sel], lab[~sel]
        elif kind == "class 바꾸기":
            lab = torch.where(sel, (lab + sh) % K, lab)
        else:                                                   # 두 번 적기: 같은 box·class를 목록 끝에 한 번 더
            b, lab = torch.cat([b, b[sel]]), torch.cat([lab, lab[sel]])
        out.append({"boxes": b, "labels": lab})
        start += m
    return out


def pr_all(per_image):
    """IoU 0.5, 모든 예측을 남겼을 때의 precision·recall(class 합)."""
    tp = sum(int(r["tp"][0].sum()) for img in per_image for r in img)
    n = sum(len(r["scores"]) for img in per_image for r in img)
    g = sum(r["n_gt"] for img in per_image for r in img)
    return tp / n, tp / g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    t0 = time.perf_counter()
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    test = make_shapes(500, TEST_SEED)
    gts = [{"boxes": b, "labels": l} for b, l in zip(test["boxes"], test["labels"])]
    G = sum(len(l) for l in test["labels"])
    print(f"test 500장, 정답 G = {G}개, 심는 수 n = {[round(r * G) for r in RATES]}")
    res = {}
    for kind in KINDS:
        for r in RATES:
            n = round(r * G)
            rows = []
            for s in SEEDS:
                g = torch.Generator().manual_seed(s)
                score = torch.rand(G, generator=g)
                perm = torch.randperm(G, generator=g)
                shift = torch.randint(1, 3, (G,), generator=g)
                preds, start = [], 0
                for gt in gts:
                    m = len(gt["labels"])
                    preds.append({"boxes": gt["boxes"].clone(), "scores": score[start:start + m], "labels": gt["labels"].clone()})
                    start += m
                per_image, _, summ = evaluate(preds, corrupt(gts, kind, n, perm, shift), K)
                p, rc = pr_all(per_image)
                rows.append({**summ, "precision": p, "recall": rc})
            res[f"{kind}|{r}"] = rows
            m = lambda key: statistics.mean(x[key] for x in rows)
            sd = lambda key: statistics.stdev(x[key] for x in rows)
            print(f"{kind} r {r:.1f} (n {n}): AP50 {' · '.join(f'{x['AP50']:.4f}' for x in rows)} → {m('AP50'):.4f} ± {sd('AP50'):.4f}"
                  f" | AP75 {m('AP75'):.4f} · AP@[.5:.95] {m('AP@[.5:.95]'):.4f} | precision {m('precision'):.4f} · recall {m('recall'):.4f}")
    print("가설 H1(빠뜨리기): AP50 ≈ 1 − n/G, seed 5~9 모두 0.02 안인가")
    for r in RATES:
        n = round(r * G)
        exp = 1 - n / G
        diffs = [x["AP50"] - exp for x in res[f"빠뜨리기|{r}"]]
        ok = sum(abs(d) <= 0.02 for d in diffs)
        print(f"  r {r:.1f}: 예상 {exp:.4f}, 차이 {' · '.join(f'{d:+.4f}' for d in diffs)} → 0.02 안 {ok}/5")
    print("같은 식의 예상(class 바꾸기 ≈ (1 − r)², 두 번 적기 = recall threshold 수 / 101)")
    for r in RATES[1:]:
        n = round(r * G)
        e2 = (1 - n / G) ** 2
        cap = G / (G + n)
        e3 = sum(k / 100 <= cap for k in range(101)) / 101
        d2 = [x["AP50"] - e2 for x in res[f"class 바꾸기|{r}"]]
        d3 = [x["AP50"] - e3 for x in res[f"두 번 적기|{r}"]]
        print(f"  r {r:.1f}: class 바꾸기 예상 {e2:.4f}, 차이 {' · '.join(f'{d:+.4f}' for d in d2)} (0.02 안 {sum(abs(d) <= 0.02 for d in d2)}/5)"
              f" | 두 번 적기 예상 {e3:.4f}(최대 recall {cap:.4f}), 차이 {' · '.join(f'{d:+.4f}' for d in d3)} (0.02 안 {sum(abs(d) <= 0.02 for d in d3)}/5)")
    if args.json:
        Path(args.json).write_text(json.dumps({"G": G, "seeds": SEEDS, "rates": RATES, "results": res}, ensure_ascii=False))
    print(f"시간: 전체 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
