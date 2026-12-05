"""condition number가 100인 quadratic에서 gradient descent·momentum·Adam을 비교한다.

J(θ) = ½(θ1² + 100 θ2²), 시작점 (-8, 1). 판정은 J가 처음 값의 10⁻⁶배 아래로 처음 내려간 step이다(최대 2000).
실행: book/code/.venv/bin/python book/code/part04/04-05-optimizers-learning-rate/quadratic.py [--json 파일]
--json 파일을 주면 그림에 쓰는 궤적(처음 150 step)을 그 파일에 쓴다.
"""
import argparse
import json

import torch

LAM = torch.tensor([1.0, 100.0])          # Hessian의 eigenvalue
START = (-8.0, 1.0)
MAX_STEPS, TOL, ETA = 2000, 1e-6, 0.019   # ETA는 경계 2/100 = 0.02의 0.95배


def J(th):
    return 0.5 * (LAM * th ** 2).sum()


def run(cls, **kw):
    """torch.optim으로 MAX_STEPS step을 돌려 궤적과 판정 step을 돌려준다."""
    th = torch.tensor(START, requires_grad=True)
    opt = cls([th], **kw)
    J0 = J(th).item()
    path, hit, blow = [list(START)], None, None
    for t in range(1, MAX_STEPS + 1):
        opt.zero_grad()
        J(th).backward()
        opt.step()
        path.append(th.detach().tolist())
        Jt = J(th).item()
        if hit is None and Jt < TOL * J0:
            hit = t
        if blow is None and not Jt < 1e6 * J0:          # inf·nan이거나 처음의 10⁶배를 넘으면 발산
            blow = t
    return path, hit, blow, J(th).item()


def momentum_by_hand(alpha, eta):
    """Goodfellow 알고리즘 8.2: v ← αv − ηg, θ ← θ + v (v는 0에서 시작)."""
    th, v = torch.tensor(START), torch.zeros(2)
    path = [list(START)]
    for _ in range(MAX_STEPS):
        v = alpha * v - eta * LAM * th            # gradient는 Λθ
        th = th + v
        path.append(th.tolist())
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print("torch threads", torch.get_num_threads())
    SGD, Adam = torch.optim.SGD, torch.optim.Adam
    cases = [
        ("gradient descent η=0.019", SGD, {"lr": ETA}),
        ("momentum 0.5 η=0.019", SGD, {"lr": ETA, "momentum": 0.5}),
        ("momentum 0.9 η=0.019", SGD, {"lr": ETA, "momentum": 0.9}),
        ("momentum 0.99 η=0.019", SGD, {"lr": ETA, "momentum": 0.99}),
        ("Nesterov 0.9 η=0.019", SGD, {"lr": ETA, "momentum": 0.9, "nesterov": True}),
        ("Adam lr=0.01", Adam, {"lr": 0.01}),
        ("Adam lr=0.1", Adam, {"lr": 0.1}),
        ("Adam lr=1.0", Adam, {"lr": 1.0}),
    ]
    paths = {}
    for name, cls, kw in cases:
        path, hit, blow, last = run(cls, **kw)
        paths[name] = path
        if blow:
            print(f"{name:26s} 발산 step {blow:>6}  θ2: {path[1][1]:.3g}, {path[2][1]:.3g}, {path[3][1]:.3g}, {path[4][1]:.3g}")
            continue
        print(f"{name:26s} 판정 step {hit if hit else '>' + str(MAX_STEPS):>6}  끝 J {last:.3g}")
    hand = momentum_by_hand(0.9, ETA)
    diff = max(abs(a - b) for p, q in zip(hand, paths["momentum 0.9 η=0.019"]) for a, b in zip(p, q))
    print(f"momentum 직접 구현과 torch.optim.SGD 궤적의 최대 차이 {diff:.3g}")
    if args.json:
        keep = ["gradient descent η=0.019", "momentum 0.9 η=0.019", "Adam lr=0.1"]
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({k: paths[k][:151] for k in keep}, f)


if __name__ == "__main__":
    main()
