"""4.7장 §3: 4.2장 §5에서 좁은 hidden layer가 멈춘 seed를 다시 돌려, 꺼진 hidden unit과 gradient norm을 잰다.

4.2장 xor_mlp.py와 같은 설정이다. 데이터는 seed 0으로 고정하고 초기값의 seed만 0~4로 바꾼다.
「꺼진 unit」은 학습 예제 200개 어디에서도 pre-activation이 0보다 크지 않은 hidden unit이다.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CHECK = (0, 10, 100, 500, 1000, 2000)


def make_data(seed):
    """3.9장 §3·4.2장과 같은 데이터: [-1, 1]^2에서 1200점, x1 * x2 < 0이면 class 1. 앞 200개 학습, 뒤 1000개 test."""
    rng = np.random.default_rng(seed)
    X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
    y = (X[:, 0] * X[:, 1] < 0).float()
    return X[:200], y[:200], X[200:], y[200:]


def bce(z, t):
    return -(t * F.logsigmoid(z) + (1 - t) * F.logsigmoid(-z)).mean()


def state(model, Xtr, ytr):
    """지금 parameter에서 train loss, gradient norm(모든 parameter를 이어 붙인 L2), 꺼진 unit 수, unit별 켜진 비율."""
    model.zero_grad()
    loss = bce(model(Xtr).squeeze(1), ytr)
    loss.backward()
    gnorm = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
    with torch.no_grad():
        active = (model[0](Xtr) > 0).float().mean(0)                # (D_h,) 켜진 예제 비율
    model.zero_grad()
    return loss.item(), gnorm, int((active == 0).sum()), active


def run(D_h, init_seed, lr=0.5, steps=2000):
    Xtr, ytr, Xte, yte = make_data(0)
    torch.manual_seed(init_seed)
    model = nn.Sequential(nn.Linear(2, D_h), nn.ReLU(), nn.Linear(D_h, 1))   # 4.2장과 같은 기본 초기값
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    rows = {}
    for step in range(steps + 1):
        if step in CHECK:
            rows[step] = state(model, Xtr, ytr)
        if step == steps:
            break
        loss = bce(model(Xtr).squeeze(1), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    loss = bce(model(Xtr).squeeze(1), ytr)                           # 끝 상태에서 꺼진 unit의 gradient를 본다
    model.zero_grad()
    loss.backward()
    dead = rows[steps][3] == 0
    dead_grad_zero = bool((model[0].weight.grad[dead] == 0).all() and (model[0].bias.grad[dead] == 0).all())
    with torch.no_grad():
        tr = ((model(Xtr).squeeze(1) > 0).float() == ytr).float().mean().item()
        te = ((model(Xte).squeeze(1) > 0).float() == yte).float().mean().item()
    return rows, tr, te, dead_grad_zero


def main():
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    for D_h in (8, 16):
        for s in range(5):
            rows, tr, te, dz = run(D_h, s)
            print(f"D_h {D_h} init seed {s}: train acc {tr:.3f} test acc {te:.3f} | 꺼진 unit의 gradient가 모두 0: {dz}")
            for step, (loss, g, n_dead, active) in rows.items():
                act = " ".join(f"{a:.2f}" for a in active.tolist())
                print(f"  step {step:4d} loss {loss:.4f} grad norm {g:.2e} 꺼진 unit {n_dead} | 켜진 비율 [{act}]")


if __name__ == "__main__":
    main()
