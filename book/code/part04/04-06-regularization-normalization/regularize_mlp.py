"""noise가 섞인 작은 학습 데이터에서 큰 MLP를 dropout과 weight decay로 학습해 train·test loss를 비교한다.

데이터: [-1, 1]²에서 고르게 뽑은 2,100점, x1·x2 < 0이면 class 1(3.9장의 XOR). 그다음 점마다 확률 0.1로 label을 뒤집는다.
        앞 100개 train, 뒤 2,000개 test. 데이터는 seed 0으로 고정한다.
모델: 2-256-256-1 MLP(ReLU), 두 hidden ReLU 뒤에 nn.Dropout(p). AdamW(lr 0.001), weight matrix에만 weight decay λ.
학습: batch 20, 600 epoch(3,000 step). 조건 (p, λ) 여섯 개를 seed 0~4로 돌린다.
실행: book/code/.venv/bin/python book/code/part04/04-06-regularization-normalization/regularize_mlp.py [--json 파일]
--json 파일을 주면 그림에 쓰는 값(10 epoch마다 잰 train·test loss의 seed 평균)을 쓴다.
"""
import argparse
import json
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CONDITIONS = [(0.0, 0.0), (0.2, 0.0), (0.5, 0.0), (0.0, 0.01), (0.0, 0.1), (0.0, 1.0)]   # (dropout p, weight decay λ)
SEEDS = range(5)
EPOCHS, BATCH, EVERY = 600, 20, 10


def make_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(2100, 2))
    y = (X[:, 0] * X[:, 1] < 0).astype(np.float64)
    flip = rng.random(2100) < 0.1                         # 점마다 확률 0.1로 label을 뒤집는다
    y[flip] = 1 - y[flip]
    X, y = torch.from_numpy(X).float(), torch.from_numpy(y).float()
    return X[:100], y[:100], X[100:], y[100:]


def make_model(p):
    return nn.Sequential(nn.Linear(2, 256), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(256, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, 1))


def measure(model, loss_fn, data):
    Xtr, ytr, Xte, yte = data
    model.eval()                                          # dropout을 끄고 잰다
    with torch.no_grad():
        tr = loss_fn(model(Xtr).squeeze(1), ytr).item()
        z = model(Xte).squeeze(1)
        te = loss_fn(z, yte).item()
        acc = ((z > 0).float() == yte).float().mean().item()
        w2 = sum((m.weight ** 2).sum().item() for m in model if isinstance(m, nn.Linear))
    model.train()
    return tr, te, acc, w2


def train(p, lam, seed, data):
    Xtr, ytr = data[0], data[1]
    torch.manual_seed(seed)                               # 초기값과 dropout mask
    model = make_model(p)
    weights = [m.weight for m in model if isinstance(m, nn.Linear)]
    biases = [m.bias for m in model if isinstance(m, nn.Linear)]
    opt = torch.optim.AdamW([{"params": weights, "weight_decay": lam},
                             {"params": biases, "weight_decay": 0.0}], lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    curve = []
    for epoch in range(1, EPOCHS + 1):
        for xb, yb in loader:
            loss = loss_fn(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % EVERY == 0:
            curve.append(measure(model, loss_fn, data))
    return curve


def ms(v):
    return f"{statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print("torch threads", torch.get_num_threads())
    t0 = time.perf_counter()
    data = make_data()
    print("train label 1의 비율", round(data[1].mean().item(), 3), "test label 1의 비율", round(data[3].mean().item(), 3))
    curves = {}
    for p, lam in CONDITIONS:
        runs = [train(p, lam, s, data) for s in SEEDS]
        last = [r[-1] for r in runs]
        name = f"p={p:g} λ={lam:g}"
        mean_te = [statistics.mean(r[k][1] for r in runs) for k in range(len(runs[0]))]
        best = min(range(len(mean_te)), key=lambda k: mean_te[k])
        print(name)
        print("  끝 train loss", ms([x[0] for x in last]), " 끝 test loss", ms([x[1] for x in last]))
        print("  끝 test accuracy", ms([x[2] for x in last]), " 끝 Σ‖W‖²", ms([x[3] for x in last]))
        print("  seed별 끝 test loss", [round(x[1], 4) for x in last])
        print(f"  seed 평균 test loss가 가장 낮은 epoch {(best + 1) * EVERY}: {mean_te[best]:.4f}")
        curves[name] = {"train": [statistics.mean(r[k][0] for r in runs) for k in range(len(runs[0]))],
                        "test": mean_te}
    print(f"실행 시간 {time.perf_counter() - t0:.1f}초", file=sys.stderr)   # 시간은 실행마다 달라 stderr로
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"every": EVERY, "curves": curves}, f)


if __name__ == "__main__":
    main()
