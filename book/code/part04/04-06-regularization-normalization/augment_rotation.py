"""label이 원점에서의 거리로만 정해지는 합성 데이터에서 회전과 크기 바꾸기 augmentation을 비교한다.

데이터: [-1, 1]²에서 고르게 뽑은 2,050점, 원점에서의 거리가 0.65보다 작으면 class 1. 앞 50개 train, 뒤 2,000개 test.
        label noise는 없고 데이터는 seed 0으로 고정한다.
모델: 2-64-64-1 MLP(ReLU). AdamW(lr 0.003, weight decay 0). batch 10, 300 epoch(1,500 step).
조건: augmentation 없음, 회전(θ ~ U[0, 2π)), 크기 바꾸기(s ~ U(0.7, 1.3)). augmentation은 batch마다 예제마다 새로 뽑고
      label은 원래 것을 그대로 쓴다. test 데이터에는 걸지 않는다. seed 0~4.
실행: book/code/.venv/bin/python book/code/part04/04-06-regularization-normalization/augment_rotation.py
"""
import math
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEEDS = range(5)
EPOCHS, BATCH = 300, 10


def make_data():
    rng = np.random.default_rng(0)
    X = torch.from_numpy(rng.uniform(-1, 1, size=(2050, 2))).float()
    y = (X.norm(dim=1) < 0.65).float()
    return X[:50], y[:50], X[50:], y[50:]


def rotate(xb, g):
    t = torch.rand(len(xb), generator=g) * 2 * math.pi
    c, s = torch.cos(t), torch.sin(t)
    return torch.stack([c * xb[:, 0] - s * xb[:, 1], s * xb[:, 0] + c * xb[:, 1]], dim=1)


def scale(xb, g):
    return xb * (0.7 + 0.6 * torch.rand(len(xb), 1, generator=g))


AUGMENT = {"없음": None, "회전": rotate, "크기 바꾸기": scale}


def train(aug, seed, data):
    Xtr, ytr, Xte, yte = data
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    g = torch.Generator().manual_seed(1000 + seed)       # augmentation 난수
    for _ in range(EPOCHS):
        for xb, yb in loader:
            if aug is not None:
                xb = aug(xb, g)                           # label yb는 그대로
            loss = loss_fn(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        z = model(Xte).squeeze(1)
        return ((z > 0).float() == yte).float().mean().item(), loss_fn(z, yte).item()


def main():
    print("torch threads", torch.get_num_threads())
    t0 = time.perf_counter()
    data = make_data()
    print("train class 1 수", int(data[1].sum().item()), "/ 50, test class 1 비율", round(data[3].mean().item(), 3))
    for name, aug in AUGMENT.items():
        rs = [train(aug, s, data) for s in SEEDS]
        acc, loss = [r[0] for r in rs], [r[1] for r in rs]
        print(f"{name}: test accuracy {statistics.mean(acc):.3f} ± {statistics.stdev(acc):.3f}, "
              f"test loss {statistics.mean(loss):.4f} ± {statistics.stdev(loss):.4f}")
        print("  seed별 test accuracy", [round(a, 3) for a in acc])
    print(f"실행 시간 {time.perf_counter() - t0:.1f}초", file=sys.stderr)


if __name__ == "__main__":
    main()
