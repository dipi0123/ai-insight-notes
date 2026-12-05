"""4.2장 §4·§5: 3.9장 §3의 연속 XOR을 2-D_h-1 MLP로 학습한다.

hidden 크기와 hidden activation function을 바꿔 seed 0~4의 test accuracy를 비교하고,
데이터를 seed 0으로 고정한 채 초기값의 seed만 바꿔 본다.
--json 파일을 주면 그림에 쓰는 값(Goodfellow XOR 네 점의 hidden 값, seed 0 · D_h = 16 모델의 격자 예측)을 쓴다.
"""
import argparse
import json
import statistics

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}


def make_data(seed):
    """3.9장 §3과 같은 데이터: 정사각형 [-1, 1]^2에서 1200점, x1 * x2 < 0이면 class 1. 앞 200개 학습, 뒤 1000개 test."""
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
    y = (X[:, 0] * X[:, 1] < 0).float()
    return X[:200], y[:200], X[200:], y[200:]


def bce(z, t):
    """logit z에서 계산한 batch 평균 binary cross-entropy. log(1 - sigmoid(z)) = logsigmoid(-z)."""
    return -(t * F.logsigmoid(z) + (1 - t) * F.logsigmoid(-z)).mean()


def train(seed, D_h=16, act="relu", lr=0.5, steps=2000, init_seed=None):
    """seed가 데이터와 초기값을 함께 정한다. init_seed를 주면 초기값만 그 seed로 뽑는다."""
    Xtr, ytr, Xte, yte = make_data(seed)
    torch.manual_seed(seed if init_seed is None else init_seed)
    model = nn.Sequential(nn.Linear(2, D_h), ACTS[act](), nn.Linear(D_h, 1))   # 기본 초기값
    opt = torch.optim.SGD(model.parameters(), lr=lr)                            # momentum 0
    with torch.no_grad():
        start = bce(model(Xtr).squeeze(1), ytr).item()
    for _ in range(steps):                                                      # full batch: step 하나 = 학습 200개
        loss = bce(model(Xtr).squeeze(1), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        ztr, zte = model(Xtr).squeeze(1), model(Xte).squeeze(1)
        return model, {
            "seed": seed, "D_h": D_h, "act": act, "start_loss": start,
            "train_loss": bce(ztr, ytr).item(),
            "train_acc": ((ztr > 0).float() == ytr).float().mean().item(),
            "test_acc": ((zte > 0).float() == yte).float().mean().item(),
        }


def summary(rows, key):
    v = [r[key] for r in rows]
    return f"mean {statistics.mean(v):.3f} sd {statistics.stdev(v):.3f} min {min(v):.3f} max {max(v):.3f}"


def figure_data():
    X4 = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    W1, b1 = torch.tensor([[1.0, 1.0], [1.0, 1.0]]), torch.tensor([0.0, -1.0])   # Goodfellow §6.1의 해, 책 표기
    H4 = torch.relu(X4 @ W1.T + b1)
    model, row = train(0, 16, "relu")
    g = torch.linspace(-1, 1, 81)
    G = torch.stack(torch.meshgrid(g, g, indexing="xy"), dim=-1).reshape(-1, 2)   # 격자 81 x 81, x1이 빨리 바뀐다
    _, _, Xte, yte = make_data(0)
    with torch.no_grad():
        zg = model(G).squeeze(1)
    return {
        "xor4": {"X": X4.tolist(), "H": H4.tolist(), "y": [0, 1, 1, 0]},
        "grid": {"n": 81, "class1": (zg > 0).int().tolist()},
        "test": {"X": Xte[:300].tolist(), "y": yte[:300].int().tolist()},
        "model": row,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓰는 값을 이 파일에 쓴다")
    args = ap.parse_args()
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    print("hidden 크기(ReLU), seed 0~4")
    for D_h in (2, 4, 8, 16, 32):
        rows = [train(s, D_h, "relu")[1] for s in range(5)]
        accs = " ".join(f"{r['test_acc']:.3f}" for r in rows)
        tr = " ".join(f"{r['train_acc']:.3f}" for r in rows)
        print(f"D_h {D_h:2d} test [{accs}] {summary(rows, 'test_acc')} | train acc [{tr}]")
    print("hidden activation(D_h = 16), seed 0~4")
    for act in ("relu", "tanh", "sigmoid"):
        rows = [train(s, 16, act)[1] for s in range(5)]
        accs = " ".join(f"{r['test_acc']:.3f}" for r in rows)
        losses = " ".join(f"{r['train_loss']:.4f}" for r in rows)
        print(f"{act:7s} test [{accs}] {summary(rows, 'test_acc')} | train loss [{losses}]")
    print("데이터 seed 0 고정, 초기값 seed 0~4")
    for D_h in (8, 16):
        rows = [train(0, D_h, "relu", init_seed=i)[1] for i in range(5)]
        accs = " ".join(f"{r['test_acc']:.3f}" for r in rows)
        tr = " ".join(f"{r['train_acc']:.3f}" for r in rows)
        print(f"D_h {D_h:2d} test [{accs}] | train acc [{tr}]")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(figure_data(), f)


if __name__ == "__main__":
    main()
