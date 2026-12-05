"""4.10장 §2·§3·§5: patience와 지켜볼 지표에 따라 early stopping이 어디서 멈추고 무엇을 고르는지 잰다.

4.9장 설정 B(train 1,000개, MLP 20-256-256-5, Adam)를 200 epoch 학습하며 epoch마다 dev와 test를 잰다.
early stopping은 학습 경로를 바꾸지 않고 멈출 시점만 정하므로, 200 epoch의 기록을 EarlyStopping에 epoch 순서대로 넣어 재생한다.
"""
import argparse
import json
import statistics

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

EPOCHS = 200
PATIENCES = (1, 3, 5, 10, 20)


class EarlyStopping:
    """개선이 patience번 연달아 없으면 멈춘다. 개선은 min_delta보다 크게 나아진 것만 센다."""

    def __init__(self, patience=3, min_delta=0.0, mode="min"):
        self.patience, self.min_delta = patience, min_delta
        self.sign = 1 if mode == "min" else -1          # max mode는 부호를 바꿔 min으로 다룬다
        self.best, self.wait, self.improved = float("inf"), 0, False

    def step(self, value):
        v = self.sign * value
        self.improved = v < self.best - self.min_delta
        if self.improved:                               # best를 고치고 센 것을 지운다
            self.best, self.wait = v, 0
        else:
            self.wait += 1
        return self.wait >= self.patience               # True면 멈춘다


def make_data():
    g = torch.Generator().manual_seed(1234)                 # 4.9장과 같은 teacher와 데이터
    W1, W2 = torch.randn(16, 20, generator=g) / 20 ** 0.5, torch.randn(5, 16, generator=g) * 0.75
    Xd, X = torch.randn(5000, 20, generator=g), torch.randn(1000, 20, generator=g)
    Xt = torch.randn(10000, 20, generator=g)                # test. 4.9장에 없던 것을 맨 뒤에 뽑는다
    yd, y, yt = [(torch.relu(A @ W1.T) @ W2.T).argmax(1) for A in (Xd, X, Xt)]
    return X, y, {"dev5000": (Xd, yd), "dev500": (Xd[:500], yd[:500]), "test": (Xt, yt)}


def train(seed, X, y, evals):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 5))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(X, y), batch_size=50, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    log = {name: {"loss": [], "acc": []} for name in evals}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            for name, (A, b) in evals.items():
                Z = model(A)
                log[name]["loss"].append(F.cross_entropy(Z, b).item())
                log[name]["acc"].append((Z.argmax(1) == b).float().mean().item())
    return log


def replay(values, patience, mode):
    """기록을 epoch 순서대로 넣어 멈춘 epoch와 best epoch를 돌려준다(1부터 센다)."""
    es, best_epoch = EarlyStopping(patience=patience, mode=mode), None
    for epoch, v in enumerate(values, 1):
        stop = es.step(v)
        if es.improved:
            best_epoch = epoch                          # 실제 학습이라면 여기서 best checkpoint를 저장한다
        if stop:
            return epoch, best_epoch
    return len(values), best_epoch


def ms(xs, fmt):
    return f"{statistics.mean(xs):{fmt}} ± {statistics.stdev(xs):{fmt}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    X, y, evals = make_data()
    logs = [train(s, X, y, evals) for s in range(5)]
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(logs[0], f)

    t = [lg["test"] for lg in logs]
    print(f"early stopping 없이 epoch {EPOCHS}: test acc {ms([x['acc'][-1] for x in t], '.4f')}, "
          f"test loss {ms([x['loss'][-1] for x in t], '.4f')}")
    for lg in logs[:1]:
        d = lg["dev5000"]
        print("seed 0 dev5000 loss epoch 1~20", [round(v, 4) for v in d["loss"][:20]])
        print("seed 0 dev5000 acc  epoch 1~20", [round(v, 4) for v in d["acc"][:20]])
    for dev in ("dev5000", "dev500"):
        for metric, mode in (("loss", "min"), ("acc", "max")):
            print(f"[{dev} {metric} 지켜봄]")
            mins = [lg[dev][metric].index(min(lg[dev][metric]) if mode == "min" else max(lg[dev][metric])) + 1
                    for lg in logs]
            print(f"  200 epoch 안의 dev 최적 epoch(seed 0~4): {mins} | 그 epoch의 test acc "
                  f"{ms([lg['test']['acc'][e - 1] for lg, e in zip(logs, mins)], '.4f')} loss "
                  f"{ms([lg['test']['loss'][e - 1] for lg, e in zip(logs, mins)], '.4f')} | dev acc − test acc "
                  f"{ms([lg[dev]['acc'][e - 1] - lg['test']['acc'][e - 1] for lg, e in zip(logs, mins)], '+.4f')}")
            for p in PATIENCES:
                stops, bests, devb, tacc, tloss, tlast, gap = [], [], [], [], [], [], []
                for lg in logs:
                    stop, best = replay(lg[dev][metric], p, mode)
                    stops.append(stop)
                    bests.append(best)
                    devb.append(lg[dev][metric][best - 1])
                    tacc.append(lg["test"]["acc"][best - 1])
                    tloss.append(lg["test"]["loss"][best - 1])
                    tlast.append(lg["test"]["acc"][stop - 1])
                    gap.append(lg[dev]["acc"][best - 1] - lg["test"]["acc"][best - 1])
                print(f"  patience {p:2d}: 멈춤 {stops} best {bests} | dev {metric} {ms(devb, '.4f')} | "
                      f"best의 test acc {ms(tacc, '.4f')} loss {ms(tloss, '.4f')} | 멈춘 epoch의 test acc {ms(tlast, '.4f')} | "
                      f"dev acc − test acc {ms(gap, '+.4f')}")


if __name__ == "__main__":
    main()
