"""4.3 backpropagation: 2-16-3 MLP의 backward를 직접 짜서 autograd·finite difference와 맞대고, 그 gradient로 학습한다.

저장소 맨 위에서: book/code/.venv/bin/python book/code/part04/04-03-backpropagation/manual_backward.py
"""
import torch
from torch import nn


def make_data():
    """반지름으로 class를 정한 2차원 합성 데이터. 앞 400개 학습, 뒤 200개 test."""
    torch.manual_seed(0)
    X = torch.randn(600, 2)
    r = X.norm(dim=1)
    y = (r >= 0.8).long() + (r >= 1.4).long()          # r < 0.8: 0, r < 1.4: 1, 그 밖: 2
    return X[:400], y[:400], X[400:], y[400:]


def init_params():
    """nn.Linear의 기본 초기값을 꺼내 [W1, b1, W2, b2]로 돌려준다."""
    torch.manual_seed(1)
    l1, l2 = nn.Linear(2, 16), nn.Linear(16, 3)
    return [t.detach().clone() for t in (l1.weight, l1.bias, l2.weight, l2.bias)]


def forward(P, X):
    W1, b1, W2, b2 = P
    Z1 = X @ W1.T + b1
    H1 = torch.relu(Z1)
    Z2 = H1 @ W2.T + b2
    return Z1, H1, Z2


def loss_fn(P, X, y):
    return nn.functional.cross_entropy(forward(P, X)[2], y)   # batch 평균


def manual_grads(P, X, y):
    """forward에서 남긴 Z1·H1·Z2로 거꾸로 한 번 내려오며 parameter 넷의 gradient를 구한다."""
    W1, b1, W2, b2 = P
    B, K = X.shape[0], W2.shape[0]
    Z1, H1, Z2 = forward(P, X)
    dZ2 = (Z2.softmax(dim=1) - nn.functional.one_hot(y, K).to(Z2.dtype)) / B   # (Q - Y)/B
    dW2, db2 = dZ2.T @ H1, dZ2.sum(0)
    dZ1 = (dZ2 @ W2) * (Z1 > 0)
    dW1, db1 = dZ1.T @ X, dZ1.sum(0)
    return [dW1, db1, dW2, db2]


def autograd_grads(P, X, y):
    Q = [p.clone().requires_grad_() for p in P]
    loss_fn(Q, X, y).backward()
    return [q.grad for q in Q]


def max_diffs(A, Bs):
    return [(a - b).abs().max().item() for a, b in zip(A, Bs)]


def numeric_grads(P, X, y, eps=1e-6):
    """모든 parameter 원소를 하나씩 ±eps 옮기는 centered difference. loss를 2n번 계산한다."""
    grads, calls = [], 0
    for k, p in enumerate(P):
        g = torch.zeros_like(p)
        for i in range(p.numel()):
            plus = [q.clone() for q in P]
            minus = [q.clone() for q in P]
            plus[k].view(-1)[i] += eps
            minus[k].view(-1)[i] -= eps
            g.view(-1)[i] = (loss_fn(plus, X, y) - loss_fn(minus, X, y)) / (2 * eps)
            calls += 2
        grads.append(g)
    return grads, calls


def train(P, X, y, use_autograd, lr=0.5, steps=1000):
    P = [p.clone() for p in P]
    if use_autograd:
        P = [p.requires_grad_() for p in P]
        opt = torch.optim.SGD(P, lr=lr)                # momentum 0
        for _ in range(steps):
            loss = loss_fn(P, X, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return [p.detach() for p in P]
    for _ in range(steps):
        G = manual_grads(P, X, y)
        P = [p - lr * g for p, g in zip(P, G)]
    return P


def accuracy(P, X, y):
    return (forward(P, X)[2].argmax(dim=1) == y).float().mean().item()


def main():
    Xtr, ytr, Xte, yte = make_data()
    P = init_params()
    names = ["W1", "b1", "W2", "b2"]
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    print("학습 class 수", torch.bincount(ytr, minlength=3).tolist(), "test class 수", torch.bincount(yte, minlength=3).tolist())
    print("parameter shape", [tuple(p.shape) for p in P], "개수", sum(p.numel() for p in P))

    # (a) float64: 직접 구현 vs autograd vs centered difference
    P64, X64 = [p.double() for p in P], Xtr.double()
    mine = manual_grads(P64, X64, ytr)
    ref = autograd_grads(P64, X64, ytr)
    num, calls = numeric_grads(P64, X64, ytr)
    print("[float64] 직접 구현 - autograd 최대 차이", dict(zip(names, [f"{d:.1e}" for d in max_diffs(mine, ref)])))
    print("[float64] 직접 구현 - centered difference 최대 차이", dict(zip(names, [f"{d:.1e}" for d in max_diffs(mine, num)])),
          "loss 계산", calls, "번")
    print("[float64] ReLU 입력 |Z1|의 최솟값", f"{forward(P64, X64)[0].abs().min().item():.2e}")

    # (b) float32: 직접 구현 vs autograd
    print("[float32] 직접 구현 - autograd 최대 차이",
          dict(zip(names, [f"{d:.1e}" for d in max_diffs(manual_grads(P, Xtr, ytr), autograd_grads(P, Xtr, ytr))])))

    # (c) 학습: 직접 구현 gradient + 손으로 쓴 update vs autograd + torch.optim.SGD
    Pm = train(P, Xtr, ytr, use_autograd=False)
    Pa = train(P, Xtr, ytr, use_autograd=True)
    for tag, Q in (("직접 구현", Pm), ("autograd", Pa)):
        print(f"[학습] {tag}: 처음 train loss {loss_fn(P, Xtr, ytr).item():.4f}, 끝 train loss {loss_fn(Q, Xtr, ytr).item():.4f},"
              f" test accuracy {accuracy(Q, Xte, yte):.3f}")
    print("[학습] 두 쪽 parameter 최대 차이", dict(zip(names, [f"{d:.1e}" for d in max_diffs(Pm, Pa)])))


if __name__ == "__main__":
    main()
