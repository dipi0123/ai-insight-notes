"""4.9장 §2·§4: 같은 합성 task에서 설정만 바꿔 learning curve의 대표 모양을 만든다.

설정 A~F를 seed 0~4로 돌려 epoch마다 train loss·dev loss·dev accuracy를 기록하고 요약을 출력한다.
--json 파일을 주면 seed 0의 epoch별 기록 전부를 그 파일에 쓴다(장의 그림용).
"""
import argparse
import json
import statistics as st

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

F = nn.functional
D, K, B = 20, 5, 50
SEEDS = range(5)


def make_data(m):
    """teacher network가 정답을 정하는 class 5개 task. dev 5000개는 m과 상관없이 같다."""
    g = torch.Generator().manual_seed(1234)
    W1 = torch.randn(16, D, generator=g) / D ** 0.5
    W2 = torch.randn(K, 16, generator=g) * 0.75
    Xd = torch.randn(5000, D, generator=g)
    X = torch.randn(m, D, generator=g)
    teach = lambda A: (torch.relu(A @ W1.T) @ W2.T).argmax(1)
    return X, teach(X), Xd, teach(Xd)


def make_ref(n=50000):
    """make_data와 같은 teacher로 정답을 붙이고, 학습·dev와 따로 뽑은 n개(dev_noise.py의 reference와 같다)."""
    g = torch.Generator().manual_seed(1234)
    W1 = torch.randn(16, D, generator=g) / D ** 0.5
    W2 = torch.randn(K, 16, generator=g) * 0.75
    Xr = torch.randn(n, D, generator=torch.Generator().manual_seed(777))
    return Xr, (torch.relu(Xr @ W1.T) @ W2.T).argmax(1)


def mlp(H, p=0.0):
    if H == 0:
        return nn.Linear(D, K)
    layers = [nn.Linear(D, H), nn.ReLU()]
    if p:
        layers.append(nn.Dropout(p))
    layers += [nn.Linear(H, H), nn.ReLU()]
    if p:
        layers.append(nn.Dropout(p))
    return nn.Sequential(*layers, nn.Linear(H, K))


SETTINGS = {
    "A": dict(m=16000, H=64, opt="adam", lr=1e-3, epochs=30),
    "B": dict(m=1000, H=256, opt="adam", lr=1e-3, epochs=200),
    "C": dict(m=16000, H=256, p=0.5, opt="adam", lr=1e-3, epochs=30),
    "D": dict(m=16000, H=64, opt="sgd", lr=0.05, epochs=60, milestones=[20, 40]),
    "E": dict(m=16000, H=64, opt="sgd", lr=0.25, epochs=30),
    "F": dict(m=16000, H=0, opt="adam", lr=1e-3, epochs=30),
}


def run(name, seed):
    c = SETTINGS[name]
    X, y, Xd, yd = make_data(c["m"])
    torch.manual_seed(seed)
    model = mlp(c["H"], c.get("p", 0.0))
    if c["opt"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=c["lr"], momentum=0.9)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, c["milestones"], 0.1) if "milestones" in c else None
    loader = DataLoader(TensorDataset(X, y), batch_size=B, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    major = torch.bincount(y, minlength=K).argmax()
    rec = []
    for epoch in range(1, c["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        lr_used = opt.param_groups[0]["lr"]
        if sched:
            sched.step()
        model.eval()
        with torch.no_grad():
            train_end = F.cross_entropy(model(X), y).item()
            Z = model(Xd)
            nll = F.cross_entropy(Z, yd, reduction="none")
            pred = Z.argmax(1)
            wrong = pred != yd
            conf = Z.softmax(1).max(1).values
        rec.append(dict(
            epoch=epoch, lr=lr_used, train_avg=total / len(X), train_end=train_end,
            dev_loss=nll.mean().item(), dev_acc=1 - wrong.float().mean().item(),
            n_wrong=int(wrong.sum()), nll_wrong=nll[wrong].mean().item() if wrong.any() else 0.0,
            conf_wrong=conf[wrong].mean().item() if wrong.any() else 0.0,
            share_wrong=(nll[wrong].sum() / nll.sum()).item(), nll_right=nll[~wrong].mean().item(),
            frac_major=(pred == major).float().mean().item(),
            conf_right=conf[~wrong].mean().item(), conf_all=conf.mean().item(),
        ))
    Xr, yr = make_ref()
    with torch.no_grad():                                # 끝 weight로: train과 dev의 차이와 그 standard error, reference loss
        lt = F.cross_entropy(model(X), y, reduction="none")
        ld = F.cross_entropy(model(Xd), yd, reduction="none")
        rec[-1].update(gap=(lt.mean() - ld.mean()).item(), gap_se=(lt.var() / len(lt) + ld.var() / len(ld)).sqrt().item(),
                       ref_loss=F.cross_entropy(model(Xr), yr).item())
    return rec


def ms(xs, f="{:.4f}"):
    xs = list(xs)
    return (f + " ± " + f).format(st.mean(xs), st.stdev(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    runs = {n: [run(n, s) for s in SEEDS] for n in SETTINGS}
    at = lambda r, e: r[e - 1]

    print("\n[A] 함께 내려감: m 16000, 20-64-64-5, Adam 0.001, 30 epoch")
    A = runs["A"]
    print("  끝 train loss", ms(r[-1]["train_end"] for r in A), " 끝 dev loss", ms(r[-1]["dev_loss"] for r in A),
          " 끝 dev acc", ms(r[-1]["dev_acc"] for r in A))
    print("  dev loss 최소 epoch(seed 0~4)", [min(r, key=lambda e: e["dev_loss"])["epoch"] for r in A])

    print("\n[B] 벌어짐: m 1000, 20-256-256-5, Adam 0.001, 200 epoch")
    Bs = runs["B"]
    best = [min(r, key=lambda e: e["dev_loss"]) for r in Bs]
    top = [max(r, key=lambda e: e["dev_acc"]) for r in Bs]
    print("  dev loss 최소 epoch", [b["epoch"] for b in best], " 값", ms(b["dev_loss"] for b in best),
          " epoch 200 dev loss", ms(r[-1]["dev_loss"] for r in Bs))
    print("  dev loss 최소 epoch의 dev acc", ms(b["dev_acc"] for b in best),
          " dev acc 최대 epoch", [t["epoch"] for t in top], " 값", ms(t["dev_acc"] for t in top),
          " epoch 200 dev acc", ms(r[-1]["dev_acc"] for r in Bs))
    print("  epoch 200 train loss", ms((r[-1]["train_end"] for r in Bs), "{:.6f}"))
    print("  epoch 200 confidence 평균: 맞힌 예측", ms((r[-1]["conf_right"] for r in Bs), "{:.3f}"),
          " 틀린 예측", ms((r[-1]["conf_wrong"] for r in Bs), "{:.3f}"), " 모든 예측", ms((r[-1]["conf_all"] for r in Bs), "{:.3f}"),
          " | dev acc", ms((r[-1]["dev_acc"] for r in Bs), "{:.3f}"))
    for label, pick in [("최소 epoch", lambda r, b: b), ("epoch 10", lambda r, b: at(r, 10)),
                        ("epoch 50", lambda r, b: at(r, 50)), ("epoch 200", lambda r, b: at(r, 200))]:
        es = [pick(r, b) for r, b in zip(Bs, best)]
        print(f"  {label}: dev loss {ms(e['dev_loss'] for e in es)}, 틀린 수 {ms((e['n_wrong'] for e in es), '{:.1f}')},"
              f" 틀린 NLL 평균 {ms((e['nll_wrong'] for e in es), '{:.3f}')}, 틀린 confidence {ms((e['conf_wrong'] for e in es), '{:.3f}')},"
              f" 맞힌 NLL 평균 {ms((e['nll_right'] for e in es), '{:.4f}')}, 틀린 몫 {ms((e['share_wrong'] for e in es), '{:.3f}')}")
    for s, r in enumerate(Bs):
        b = best[s]
        print(f"  seed {s}: 최소 epoch {b['epoch']} loss {b['dev_loss']:.4f} acc {b['dev_acc']:.4f}"
              f" | epoch 200 loss {r[-1]['dev_loss']:.4f} acc {r[-1]['dev_acc']:.4f}"
              f" | 틀린 confidence {b['conf_wrong']:.3f} → {r[-1]['conf_wrong']:.3f}")

    print("\n[C] dropout 0.5: m 16000, 20-256-256-5, Adam 0.001, 30 epoch")
    Cs = runs["C"]
    print("  epoch 평균 train loss > dev loss인 epoch 수", [sum(e["train_avg"] > e["dev_loss"] for e in r) for r in Cs])
    print("  epoch 끝 train loss(eval) < dev loss인 epoch 수", [sum(e["train_end"] < e["dev_loss"] for e in r) for r in Cs])
    print("  epoch 30: 평균 train(학습 모드)", ms(r[-1]["train_avg"] for r in Cs), " 끝 train(eval)",
          ms(r[-1]["train_end"] for r in Cs), " dev", ms(r[-1]["dev_loss"] for r in Cs))
    print("  epoch 1: 평균 train(학습 모드)", ms(r[0]["train_avg"] for r in Cs), " 끝 train(eval)",
          ms(r[0]["train_end"] for r in Cs), " dev", ms(r[0]["dev_loss"] for r in Cs))
    A1 = runs["A"]
    print("  (A, dropout 없음) epoch 1: 평균 train", ms(r[0]["train_avg"] for r in A1), " 끝 train", ms(r[0]["train_end"] for r in A1),
          " dev", ms(r[0]["dev_loss"] for r in A1), " | 평균 train > dev인 epoch 수", [sum(e["train_avg"] > e["dev_loss"] for e in r) for r in A1])

    print("\n[D] SGD 0.05 momentum 0.9, epoch 20·40 뒤 0.1배, 60 epoch")
    Ds = runs["D"]
    for e in (20, 21, 40, 41, 60):
        print(f"  epoch {e} (lr {at(Ds[0], e)['lr']:g}): train {ms(at(r, e)['train_end'] for r in Ds)}, dev {ms(at(r, e)['dev_loss'] for r in Ds)},"
              f" dev acc {ms(at(r, e)['dev_acc'] for r in Ds)}")
    print("  epoch 11~20 dev loss 범위(seed 0)", f"{min(e['dev_loss'] for e in Ds[0][10:20]):.4f}~{max(e['dev_loss'] for e in Ds[0][10:20]):.4f}")
    print("  dev loss 최소 epoch", [min(r, key=lambda e: e["dev_loss"])["epoch"] for r in Ds])

    print("\n[E] SGD 0.25 momentum 0.9, 30 epoch")
    Es = runs["E"]
    X, y, _, _ = make_data(16000)
    p = torch.bincount(y, minlength=K).float() / len(y)
    print("  train class 비율", [round(v, 4) for v in p.tolist()], " entropy", f"{-(p * p.log()).sum().item():.4f}")
    for e in (1, 5, 30):
        print(f"  epoch {e}: train {ms(at(r, e)['train_end'] for r in Es)}")
    print("  끝 dev acc", ms(r[-1]["dev_acc"] for r in Es), " 가장 흔한 class로 예측한 비율", ms(r[-1]["frac_major"] for r in Es))
    print("  epoch 1~30 train loss 최솟값(seed마다)", [round(min(e["train_end"] for e in r), 4) for r in Es])

    print("\n[F] linear 20-5, Adam 0.001, 30 epoch")
    Fs = runs["F"]
    print("  끝 train loss", ms(r[-1]["train_end"] for r in Fs), " 끝 dev loss", ms(r[-1]["dev_loss"] for r in Fs),
          " 끝 dev acc", ms(r[-1]["dev_acc"] for r in Fs))
    print("  epoch 10 train", ms(at(r, 10)["train_end"] for r in Fs), " epoch 20 train", ms(at(r, 20)["train_end"] for r in Fs))
    print("  끝 train - dev", ms(r[-1]["gap"] for r in Fs), " 그 차이의 standard error", ms(r[-1]["gap_se"] for r in Fs),
          " reference 50,000개 loss", ms(r[-1]["ref_loss"] for r in Fs))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({n: r[0] for n, r in runs.items()}, f)


if __name__ == "__main__":
    main()
