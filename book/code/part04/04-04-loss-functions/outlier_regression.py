"""4.4장 §2: outlier가 섞인 1차원 regression을 MSE·L1(MAE)·Huber loss로 학습해 기울기와 절편을 비교한다.

학습 200개 중 5%(10개)의 정답에 +10을 더해 한쪽으로 치우친 outlier를 만든다. test 1,000개는 outlier가 없다.
모델은 nn.Linear(1, 1), 학습은 full batch SGD(learning rate 0.1, momentum 0) 3000 step이다.
"""
import statistics

import torch
from torch import nn

M, M_TEST, N_OUT, STEPS, LR = 200, 1000, 10, 3000, 0.1


def make_data(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(M, 1, generator=g) * 2 - 1                  # U(-1, 1), (m, 1)
    y = 2 * x + 1 + 0.1 * torch.randn(M, 1, generator=g)       # 참 기울기 2, 절편 1
    y_out = y.clone()
    idx = torch.randperm(M, generator=g)[:N_OUT]
    y_out[idx] += 10.0                                         # 5%에 한쪽으로 +10
    x_te = torch.rand(M_TEST, 1, generator=g) * 2 - 1
    y_te = 2 * x_te + 1 + 0.1 * torch.randn(M_TEST, 1, generator=g)
    return x, y, y_out, x_te, y_te


def train(x, y, loss_fn, init):
    model = nn.Linear(1, 1)
    model.load_state_dict(init)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    for _ in range(STEPS):
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def main():
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    conds = [("MSE", nn.MSELoss(), True), ("L1(MAE)", nn.L1Loss(), True),
             ("Huber(delta=1)", nn.HuberLoss(delta=1.0), True), ("MSE, outlier 없음", nn.MSELoss(), False)]
    res = {name: [] for name, _, _ in conds}
    for seed in range(5):
        x, y, y_out, x_te, y_te = make_data(seed)
        torch.manual_seed(seed)
        init = {k: v.clone() for k, v in nn.Linear(1, 1).state_dict().items()}
        for name, fn, with_out in conds:
            model = train(x, y_out if with_out else y, fn, init)
            w, b = model.weight.item(), model.bias.item()
            with torch.no_grad():
                te = ((model(x_te) - y_te) ** 2).mean().item()
            res[name].append((w, b, te))
            print(f"seed {seed} {name:18s} w {w:.3f} b {b:.3f} test MSE {te:.4f}")
    print("요약(seed 0~4, 평균 ± standard deviation)")
    for name, rows in res.items():
        cols = list(zip(*rows))
        s = [f"{statistics.mean(c):.3f} ± {statistics.stdev(c):.3f}" for c in cols]
        print(f"{name:18s} w {s[0]}  b {s[1]}  test MSE {s[2]}")


if __name__ == "__main__":
    main()
