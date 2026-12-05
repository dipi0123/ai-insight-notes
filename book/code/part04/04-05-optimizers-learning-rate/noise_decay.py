"""batch 크기 8의 SGD를 learning rate 고정과 cosine으로 돌려 끝 parameter가 최소점에서 얼마나 떨어지는지 본다.

데이터: x ~ N(0, I) 1,000개(2차원), y = 2x1 − x2 + 0.5 + N(0, 1). 모델 nn.Linear(2, 1), loss는 batch 평균 MSE.
SGD lr 0.05, batch 8, 10 epoch(1,250 step). cosine은 CosineAnnealingLR(T_max=1250)을 step마다 부른다.
shuffle seed 0~4마다 끝 parameter와 최소점 θ*의 거리, 데이터 전체 MSE와 최소 MSE의 차이를 출력한다.
실행: book/code/.venv/bin/python book/code/part04/04-05-optimizers-learning-rate/noise_decay.py
"""
import statistics

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader, TensorDataset


def main():
    print("torch threads", torch.get_num_threads())
    torch.manual_seed(0)
    X = torch.randn(1000, 2)
    y = X @ torch.tensor([2.0, -1.0]) + 0.5 + torch.randn(1000)
    Xt = torch.cat([X, torch.ones(1000, 1)], dim=1)
    sol = torch.linalg.lstsq(Xt, y.unsqueeze(1)).solution.squeeze(1)
    best = ((Xt @ sol - y) ** 2).mean().item()
    print(f"θ* = {sol.numpy().round(4)}, 최소 MSE {best:.4f}")
    for name in ("고정", "cosine"):
        dist, gap = [], []
        for seed in range(5):
            torch.manual_seed(1)                      # 초기값은 모든 실행에서 같다
            model = torch.nn.Linear(2, 1)
            opt = torch.optim.SGD(model.parameters(), lr=0.05)
            sched = CosineAnnealingLR(opt, T_max=1250) if name == "cosine" else LambdaLR(opt, lambda t: 1.0)
            loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True,
                                generator=torch.Generator().manual_seed(seed), num_workers=0)
            for _ in range(10):
                for xb, yb in loader:
                    opt.zero_grad()
                    ((model(xb).squeeze(1) - yb) ** 2).mean().backward()
                    opt.step()
                    sched.step()
            th = torch.cat([model.weight.detach().squeeze(0), model.bias.detach()])
            dist.append((th - sol).norm().item())
            gap.append(((Xt @ th - y) ** 2).mean().item() - best)
        print(f"{name:6s} ‖θ − θ*‖ seed 0~4: {', '.join(f'{d:.4f}' for d in dist)}  "
              f"평균 {statistics.mean(dist):.4f} ± {statistics.stdev(dist):.4f}")
        print(f"{'':6s} MSE − 최소 seed 0~4: {', '.join(f'{g:.5f}' for g in gap)}  "
              f"평균 {statistics.mean(gap):.5f} ± {statistics.stdev(gap):.5f}")


if __name__ == "__main__":
    main()
