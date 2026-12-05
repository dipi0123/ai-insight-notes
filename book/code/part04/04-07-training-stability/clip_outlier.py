"""4.7장 §5: 정답이 크게 틀린 예제 하나가 든 batch가 만드는 큰 gradient와 gradient clipping.

예제 0의 정답을 1000으로 바꾼 regression 데이터로 10-32-1 MLP를 SGD로 3 epoch 학습한다.
clipping 없음, clip_grad_norm_(τ), clip_grad_norm_(10τ)를 비교한다. τ는 clipping 없는 실행에서
예제 0이 들지 않은 batch들의 gradient norm 평균이다(Pascanu 등의 평균 norm heuristic).
clean loss는 예제 1~999의 MSE다.
"""
import statistics

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_data(seed):
    torch.manual_seed(seed)
    X = torch.randn(1000, 10)
    y = X @ torch.randn(10, 1) + 0.1 * torch.randn(1000, 1)
    y[0] = 1000.0                                                   # 정답이 크게 틀린 예제 하나
    return X, y


def train(seed, max_norm=None, epochs=3):
    X, y = make_data(seed)
    torch.manual_seed(seed + 100)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    idx = torch.arange(1000)
    loader = DataLoader(TensorDataset(X, y, idx), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    clean = lambda: F.mse_loss(model(X[1:]), y[1:]).item()
    log = {"clean": [clean()], "gnorm": [], "outlier_steps": []}
    step = 0
    for _ in range(epochs):
        for xb, yb, ib in loader:
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()                                          # backward 뒤, step 전에 자른다
            g = nn.utils.clip_grad_norm_(model.parameters(), max_norm if max_norm else float("inf"))
            opt.step()
            log["gnorm"].append(g.item())                            # clip 전 norm
            log["clean"].append(clean())                             # step 뒤 clean loss
            if (ib == 0).any():
                log["outlier_steps"].append(step)
            step += 1
    return log


def main():
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    summary = {"none": [], "tau": [], "10tau": []}
    for seed in range(5):
        base = train(seed)
        out = set(base["outlier_steps"])
        tau = statistics.mean(g for t, g in enumerate(base["gnorm"]) if t not in out)
        first = base["outlier_steps"][0]
        print(f"seed {seed}: τ = {tau:.3f}, 예제 0이 든 step {base['outlier_steps']}, 그 step의 gradient norm "
              + " ".join(f"{base['gnorm'][t]:.1f}" for t in base["outlier_steps"]))
        for name, mn in (("none", None), ("tau", tau), ("10tau", 10 * tau)):
            log = base if mn is None else train(seed, mn)
            c = log["clean"]
            row = (c[first], c[first + 1], max(c[first + 1:]), c[-1])        # 직전, 직후, 그 뒤 최대, 끝
            summary[name].append(row)
            print(f"  {name:5s} clean loss 처음 {c[0]:.3f} | 첫 outlier step 직전 {row[0]:.3f} 직후 {row[1]:.3f} "
                  f"| 그 뒤 최대 {row[2]:.3f} | 3 epoch 뒤 {row[3]:.3f}")
    print("seed 0~4 평균 ± standard deviation")
    for name, rows in summary.items():
        cols = list(zip(*rows))
        print(f"  {name:5s} " + " | ".join(f"{lab} {statistics.mean(v):.3f}±{statistics.stdev(v):.3f}"
                                         for lab, v in zip(("직전", "직후", "그 뒤 최대", "끝"), cols)))


if __name__ == "__main__":
    main()
