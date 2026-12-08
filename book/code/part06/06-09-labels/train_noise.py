"""6.9장 §5: 학습 label에 오류가 있으면 깨끗한 test에서 detector의 AP가 얼마나 바뀌나.

6.5장 §7의 detector(detector.py, 바이트 그대로 복사)를 같은 설정으로 세 조건에서 학습하고, 언제나 깨끗한 test label로 잰다.
  (가) 깨끗한 label · (나) train 정답의 30%를 지운다 · (다) train 정답 box의 네 좌표마다 정수 U{−3, …, 3}을 더한다
오류를 고르는 난수는 torch.Generator().manual_seed(모델 seed)다. anchor는 세 조건 모두 깨끗한 train label의 k-means anchor
(6.5장 §7의 (8, 8)·(12, 12)·(19, 19))로 고정해 학습 target만 다르게 한다. 오류 label로 k-means를 돌린 값은 출력만 한다.

  python train_noise.py --seeds 5              # seed 하나, 세 조건(약 3분)
  python train_noise.py                        # seed 5~9
  python train_noise.py --time-only 30         # 세 조건을 30 step씩만 학습하고 시간만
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
from detector import STEPS, build_targets, make_anchors, measure, predict, train
from shapes import K, TEST_SEED, TRAIN_SEED, make_shapes

CONDS = ["깨끗한 label", "빠뜨리기 30%", "box 흔들기 ±3"]


def noisy_labels(data, cond, seed):
    """학습 label만 바꾼 새 dict(images는 같은 tensor)."""
    boxes, labels = data["boxes"], data["labels"]
    if cond == "빠뜨리기 30%":
        total = sum(len(l) for l in labels)
        n = round(0.3 * total)
        drop = torch.zeros(total, dtype=torch.bool)
        drop[torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:n]] = True
        nb, nl, start = [], [], 0
        for b, l in zip(boxes, labels):
            keep = ~drop[start:start + len(l)]
            nb.append(b[keep])
            nl.append(l[keep])
            start += len(l)
        boxes, labels = nb, nl
    elif cond == "box 흔들기 ±3":
        g = torch.Generator().manual_seed(seed)
        nb = []
        for b in boxes:
            j = b + torch.randint(-3, 4, b.shape, generator=g).float()
            j[:, 2:] = torch.maximum(j[:, 2:], j[:, :2] + 1)            # 너비·높이는 1 이상
            nb.append(j)
        boxes = nb
    return {"images": data["images"], "boxes": boxes, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--time-only", type=int, default=0, help="조건마다 이 step 수만 학습하고 평가 없이 시간만 잰다")
    ap.add_argument("--json", default="", help="seed·조건별 결과를 이 JSON 파일에 쓴다")
    args = ap.parse_args()
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    t = time.perf_counter()
    train_d, test_d = make_shapes(4000, TRAIN_SEED), make_shapes(500, TEST_SEED)
    gts = [{"boxes": b, "labels": l} for b, l in zip(test_d["boxes"], test_d["labels"])]
    km_clean, anchors = make_anchors(train_d)                       # 세 조건이 같이 쓰는 anchor
    print(f"시간: 데이터 생성·anchor {time.perf_counter() - t:.1f}초")
    print("anchor(깨끗한 label의 k-means, 세 조건 공통) (w, h):", [tuple(round(v, 2) for v in c) for c in km_clean.tolist()])
    results = {}
    for seed in args.seeds:
        for cond in CONDS:
            print(f"모델 seed {seed} · {cond}")
            t = time.perf_counter()
            d = noisy_labels(train_d, cond, seed)
            km, _ = make_anchors(d)                                     # 이 label로 돌렸다면 나왔을 anchor(쓰지 않는다)
            targets = build_targets(d, anchors)
            st = targets[0]
            n_gt = sum(len(l) for l in d["labels"])
            print(f"  train 정답 {n_gt}개 · 이 label의 k-means였다면 (w, h): {[tuple(round(v, 2) for v in c) for c in km.tolist()]}")
            print(f"  train 배정: 이미지당 positive {(st == 1).sum() / len(st):.2f} · negative {(st == 0).sum() / len(st):.2f}"
                  f" · 무시 {(st == -1).sum() / len(st):.2f}")
            print(f"시간: label·anchor·target {time.perf_counter() - t:.1f}초")
            steps = args.time_only or STEPS
            model, dt = train(seed, d["images"], targets, steps=steps, log=not args.time_only)
            print(f"시간: 학습 {steps} step {dt:.1f}초 ({1000 * dt / steps:.1f} ms/step)")
            if args.time_only:
                continue
            t = time.perf_counter()
            res = predict(model, test_d["images"], anchors)
            rows, _ = measure(res, test_d)
            post = rows["NMS 후"]
            _, _, summ = evaluate([r[1] for r in res], gts, K)
            print(f"  test(깨끗한 label), NMS 후: AP50 {summ['AP50']:.4f} · AP75 {summ['AP75']:.4f} · AP@[.5:.95] {summ['AP@[.5:.95]']:.4f}")
            print(f"  score ≥ 0.5: precision {post['precision']:.4f} · recall {post['recall']:.4f}"
                  f" · 예측/이미지 {post['예측/이미지(score≥0.5)']:.2f} · score≥0.05 {post['예측/이미지(score≥0.05)']:.2f}")
            print(f"시간: 예측과 평가 {time.perf_counter() - t:.1f}초")
            results.setdefault(str(seed), {})[cond] = {
                "summary": summ, "precision": post["precision"], "recall": post["recall"],
                "pred_per_img_05": post["예측/이미지(score≥0.5)"], "anchors_if_kmeans": km.tolist(), "n_train_gt": n_gt,
                "pos": ((st == 1).sum() / len(st)).item(), "neg": ((st == 0).sum() / len(st)).item(), "ign": ((st == -1).sum() / len(st)).item()}
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False))
    if len(args.seeds) > 1 and not args.time_only:
        print(f"요약(seed {args.seeds}, 평균 ± standard deviation)")
        for cond in CONDS:
            for key in ("AP50", "AP75", "AP@[.5:.95]"):
                vals = [results[str(s)][cond]["summary"][key] for s in args.seeds]
                print(f"  {cond} {key}: {' · '.join(f'{v:.4f}' for v in vals)} → {statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}")


if __name__ == "__main__":
    main()
