"""합성 2차원 데이터의 작은 MLP를 SGD·momentum·Adam·AdamW로 학습해 learning rate 격자에서 비교한다.

데이터: [-1, 1]²에서 고르게 뽑은 2,000점, x1·x2 < 0이면 class 1(3.9장의 XOR). 앞 1,000개 train, 뒤 1,000개 validation.
모델: 2-32-32-1 MLP(ReLU), 출력 logit 하나. batch 32, 20 epoch(640 step), scheduler 없음. seed 0~4.
실행: book/code/.venv/bin/python book/code/part04/04-05-optimizers-learning-rate/compare_mlp.py [--json 파일]
--json 파일을 주면 그림에 쓰는 값(optimizer마다 고른 learning rate의 epoch별 train loss seed 평균)을 쓴다.
"""
import argparse
import json
import math
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LRS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
SEEDS = range(5)
EPOCHS, BATCH = 20, 32
OPTIMIZERS = {
    "SGD": lambda ps, lr: torch.optim.SGD(ps, lr=lr),
    "momentum 0.9": lambda ps, lr: torch.optim.SGD(ps, lr=lr, momentum=0.9),
    "Adam": lambda ps, lr: torch.optim.Adam(ps, lr=lr),
    "AdamW 0.01": lambda ps, lr: torch.optim.AdamW(ps, lr=lr, weight_decay=0.01),
}


def make_data():
    rng = np.random.default_rng(0)                    # 데이터는 seed 0으로 고정
    X = torch.from_numpy(rng.uniform(-1, 1, size=(2000, 2))).float()
    y = (X[:, 0] * X[:, 1] < 0).float()
    return X[:1000], y[:1000], X[1000:], y[1000:]


def train(make_opt, lr, seed, data):
    Xtr, ytr, Xva, yva = data
    torch.manual_seed(seed)                           # 초기값
    model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = make_opt(model.parameters(), lr)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    curve = []
    for _ in range(EPOCHS):
        for xb, yb in loader:
            loss = loss_fn(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            full = loss_fn(model(Xtr).squeeze(1), ytr).item()     # epoch 끝에 train 전체로 다시 잰 loss
        if not math.isfinite(full):
            return None                               # 발산
        curve.append(full)
    with torch.no_grad():
        z = model(Xva).squeeze(1)
        va_loss = loss_fn(z, yva).item()
        va_acc = ((z > 0).float() == yva).float().mean().item()
    return curve, va_loss, va_acc


def mean_sd(v):
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print("torch threads", torch.get_num_threads())
    t0 = time.perf_counter()
    data = make_data()
    results = {}
    for name, make_opt in OPTIMIZERS.items():
        for lr in LRS:
            results[name, lr] = [train(make_opt, lr, s, data) for s in SEEDS]
    elapsed = time.perf_counter() - t0
    print("끝 train loss(seed 0~4 평균 ± standard deviation), 괄호는 발산한 seed 수")
    print("lr".ljust(14) + "".join(f"{lr:>16g}" for lr in LRS))
    best = {}
    for name in OPTIMIZERS:
        cells = []
        for lr in LRS:
            ok = [r for r in results[name, lr] if r is not None]
            bad = len(SEEDS) - len(ok)
            if not ok:
                cells.append(f"{'발산(' + str(bad) + ')':>16}")
                continue
            m, sd = mean_sd([r[0][-1] for r in ok])
            cells.append(f"{m:>9.4f}±{sd:.4f}" + (f"({bad})" if bad else ""))
            if bad == 0 and (name not in best or m < best[name][1]):
                best[name] = (lr, m)
        print(name.ljust(14) + "".join(f"{c:>16}" for c in cells))
    print("optimizer마다 끝 train loss 평균이 가장 작은 lr(다섯 seed 모두 발산하지 않은 lr 가운데)")
    curves = {}
    for name, (lr, m) in best.items():
        rs = results[name, lr]
        acc_m, acc_sd = mean_sd([r[2] for r in rs])
        vl_m, vl_sd = mean_sd([r[1] for r in rs])
        print(f"  {name:14s} lr {lr:g}  train loss {m:.4f}  validation loss {vl_m:.4f} ± {vl_sd:.4f}  "
              f"validation accuracy {acc_m:.3f} ± {acc_sd:.3f}")
        curves[name] = {"lr": lr, "curve": [statistics.mean(r[0][e] for r in rs) for e in range(EPOCHS)]}
    print(f"실행 시간 {elapsed:.1f}초", file=sys.stderr)       # 시간은 실행마다 달라 stderr로
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(curves, f)


if __name__ == "__main__":
    main()
