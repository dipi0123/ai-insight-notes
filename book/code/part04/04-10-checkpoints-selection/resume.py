"""4.10장 §1.2: checkpoint에서 무엇을 빠뜨리면 이어 학습이 어긋나는지 잰다.

끊지 않고 10 epoch 학습한 모델을 기준으로 두고, epoch 5 뒤에 끊었다가 이어 학습한 모델과 parameter를 비교한다.
이어 학습은 새 프로세스를 흉내 낸다. 같은 seed로 모델·optimizer·scheduler·generator를 처음과 같은 순서로 다시 만든 뒤,
checkpoint에서 경우마다 일부만 되살린다.
"""
import copy
import statistics

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

EPOCHS, STOP = 10, 5
CASES = {
    "모두 되살림": {"model", "optimizer", "scheduler", "rng", "generator"},
    "optimizer 상태 뺌": {"model", "scheduler", "rng", "generator"},
    "optimizer 상태 뺌, learning rate만 맞춤": {"model", "scheduler", "rng", "generator", "lr"},
    "scheduler 상태 뺌": {"model", "optimizer", "rng", "generator"},
    "torch 전역 RNG 뺌": {"model", "optimizer", "scheduler", "generator"},
    "generator 상태 뺌": {"model", "optimizer", "scheduler", "rng"},
    "model만": {"model"},
}


def make_data():
    g = torch.Generator().manual_seed(1234)                 # 4.9장과 같은 teacher와 데이터
    W1, W2 = torch.randn(16, 20, generator=g) / 20 ** 0.5, torch.randn(5, 16, generator=g) * 0.75
    Xd, X = torch.randn(5000, 20, generator=g), torch.randn(1000, 20, generator=g)
    yd, y = [(torch.relu(A @ W1.T) @ W2.T).argmax(1) for A in (Xd, X)]
    return X, y, Xd, yd


def build(seed, X, y):
    """새 프로세스가 스크립트 맨 위에서 하는 일: seed를 정하고 모든 객체를 처음과 같은 순서로 만든다."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 5))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X, y), batch_size=50, shuffle=True, generator=gen, num_workers=0)
    return model, opt, sched, gen, loader


def train_epochs(model, opt, sched, loader, first, last, lrs):
    for epoch in range(first, last + 1):
        model.train()
        lrs.append(opt.param_groups[0]["lr"])               # 이 epoch에 쓴 learning rate
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        sched.step()


def evaluate(model, Xd, yd):
    model.eval()
    with torch.no_grad():
        Z = model(Xd)
    return F.cross_entropy(Z, yd).item(), (Z.argmax(1) == yd).float().mean().item()


def max_diff(a, b):
    return max((p - q).abs().max().item() for p, q in zip(a.parameters(), b.parameters()))


def run(seed, X, y, Xd, yd):
    ref, opt, sched, gen, loader = build(seed, X, y)
    ref_lrs = []
    train_epochs(ref, opt, sched, loader, 1, EPOCHS, ref_lrs)

    model, opt, sched, gen, loader = build(seed, X, y)
    train_epochs(model, opt, sched, loader, 1, STOP, [])
    ckpt = copy.deepcopy({                                  # state_dict는 참조라 사본을 떠 둔다
        "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
        "epoch": STOP, "rng": torch.get_rng_state(), "generator": gen.get_state()})

    out = {}
    for name, keep in CASES.items():
        model, opt, sched, gen, loader = build(seed, X, y)   # 같은 seed로 새로 만든다
        model.load_state_dict(ckpt["model"])
        if "optimizer" in keep:
            opt.load_state_dict(ckpt["optimizer"])          # scheduler를 만든 뒤에 부른다
        if "lr" in keep:                                    # Adam의 moment는 빼고 learning rate만 옮긴다
            for group, saved in zip(opt.param_groups, ckpt["optimizer"]["param_groups"]):
                group["lr"] = saved["lr"]
        if "scheduler" in keep:
            sched.load_state_dict(ckpt["scheduler"])
        if "rng" in keep:
            torch.set_rng_state(ckpt["rng"])
        if "generator" in keep:
            gen.set_state(ckpt["generator"])
        lrs = []
        train_epochs(model, opt, sched, loader, ckpt["epoch"] + 1, EPOCHS, lrs)
        out[name] = (max_diff(ref, model), *evaluate(model, Xd, yd), lrs)
    ref_abs = max(p.abs().max().item() for p in ref.parameters())
    return out, evaluate(ref, Xd, yd), ref_lrs[STOP:], ref_abs


def main():
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    X, y, Xd, yd = make_data()
    rows = {name: [] for name in CASES}
    for seed in range(5):
        out, (ref_loss, ref_acc), ref_lrs, ref_abs = run(seed, X, y, Xd, yd)
        print(f"seed {seed}: 기준 dev loss {ref_loss:.4f} acc {ref_acc:.4f}, parameter 절댓값 최대 {ref_abs:.4f}")
        if seed == 0:
            print("  기준 epoch 6~10 learning rate", ref_lrs)
        for name, (d, loss, acc, lrs) in out.items():
            rows[name].append((d, loss - ref_loss, acc - ref_acc))
            line = f"  {name}: 최대 차이 {d:.3e}, dev loss {loss:.4f}, acc {acc:.4f}"
            if seed == 0:
                line += f", epoch 6~10 learning rate {lrs}"
            print(line)
    print("요약(seed 0~4): 최대 차이 범위 | dev loss 차이 평균 ± sd | dev acc 차이 평균 ± sd")
    for name, r in rows.items():
        d = [x[0] for x in r]
        dl, da = [x[1] for x in r], [x[2] for x in r]
        print(f"  {name}: {min(d):.3e}~{max(d):.3e} | {statistics.mean(dl):+.4f} ± {statistics.stdev(dl):.4f}"
              f" | {statistics.mean(da):+.4f} ± {statistics.stdev(da):.4f}")


if __name__ == "__main__":
    main()
