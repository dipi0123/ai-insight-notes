"""5.2장 §3: 깊은 plain network가 얕은 것보다 training loss도 높은지(degradation), residual connection이 그것을 바꾸는지 잰다.

MNIST 10,000장을 14×14로 줄여 plain-8, plain-20, residual-20을 seed 0~4로 2 epoch 학습하고,
마지막 epoch의 평균 training loss를 비교한다. 설정과 가설은 실행 전에 정해 두었다(README).
데이터는 4.11장과 같은 revision이다. 처음 한 번은 Hugging Face Hub에서 Parquet 파일 약 18MB를 받고,
그 뒤로는 HF_HUB_OFFLINE=1을 두면 캐시만 읽는다.
"""
import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REV = "77f3279092a1c1579b2250db8eafed0ad422088c"   # 2.6장·4.11장과 같은 revision
SEEDS, EPOCHS, BATCH, LR, N_TRAIN = range(5), 2, 64, 0.05, 10000
MODELS = [("plain-8", 3, False), ("plain-20", 9, False), ("residual-20", 9, True)]   # (이름, block 수, residual)


def load_data():
    ds = load_dataset("ylecun/mnist", revision=REV, split="train").with_format("torch")
    rows = ds[:]
    x, y = rows["image"].float().div(255), rows["label"]               # (60000, 1, 28, 28) 0~1
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(0))   # 4.11과 같은 순열
    x, y = x[perm[:N_TRAIN]], y[perm[:N_TRAIN]]                         # 4.11의 train 55,000 안의 앞 10,000장
    x = F.avg_pool2d(x, 2)                                              # (10000, 1, 14, 14)
    mean, std = x.mean().item(), x.std().item()
    return (x - mean) / std, y, mean, std


class Block(nn.Module):
    """3×3 conv-BN-ReLU-conv-BN 뒤 ReLU. residual이면 두 번째 BN 출력에 입력을 더한 뒤 ReLU."""

    def __init__(self, C, residual):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(C, C, 3, padding=1, bias=False), nn.BatchNorm2d(C), nn.ReLU(),
                               nn.Conv2d(C, C, 3, padding=1, bias=False), nn.BatchNorm2d(C))
        self.residual = residual

    def forward(self, x):
        return torch.relu(self.f(x) + x) if self.residual else torch.relu(self.f(x))


def make_model(n_blocks, residual, C=8):
    return nn.Sequential(nn.Conv2d(1, C, 3, padding=1, bias=False), nn.BatchNorm2d(C), nn.ReLU(),   # stem
                         *[Block(C, residual) for _ in range(n_blocks)],
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(C, 10))


def train(n_blocks, residual, x, y, seed):
    torch.manual_seed(seed)
    model = make_model(n_blocks, residual)
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9)
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    loss_fn = nn.CrossEntropyLoss()
    steps, epoch_loss = [], []
    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps.append(loss.item())
            total += loss.item() * len(yb)
        epoch_loss.append(total / len(y))
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(xb) for xb in x.split(1000)])
    return model, steps, epoch_loss, loss_fn(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓸 값(step마다 loss, seed마다 결과)을 쓸 파일")
    args = ap.parse_args()
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    x, y, mean, std = load_data()
    print(f"데이터 {tuple(x.shape)}, 픽셀 평균 {mean:.4f} standard deviation {std:.4f}, "
          f"label 수 {torch.bincount(y, minlength=10).tolist()}")
    rec = {"mean": mean, "std": std, "models": {}}
    for name, n_blocks, residual in MODELS:
        n_param = sum(p.numel() for p in make_model(n_blocks, residual).parameters())
        print(f"[{name}] block {n_blocks}개, parameter {n_param}")
        rec["models"][name] = {"param": n_param, "seeds": []}
        for seed in SEEDS:
            t0 = time.perf_counter()
            _, steps, epoch_loss, eval_loss, eval_acc = train(n_blocks, residual, x, y, seed)
            print(f"  seed {seed}: epoch 평균 training loss {[round(v, 4) for v in epoch_loss]}, "
                  f"학습 뒤 eval mode loss {eval_loss:.4f} accuracy {eval_acc:.4f}")
            print(f"  시간 seed {seed}: {time.perf_counter() - t0:.1f}s")
            rec["models"][name]["seeds"].append({"seed": seed, "steps": steps, "epoch_loss": epoch_loss,
                                                 "eval_loss": eval_loss, "eval_acc": eval_acc})
    last = {n: [s["epoch_loss"][-1] for s in rec["models"][n]["seeds"]] for n, _, _ in MODELS}
    print("요약: 마지막 epoch 평균 training loss, seed 0~4 평균 ± standard deviation (최솟값~최댓값)")
    for n, v in last.items():
        print(f"  {n:12s} {statistics.mean(v):.4f} ± {statistics.stdev(v):.4f} ({min(v):.4f}~{max(v):.4f})  "
              f"seed마다 {[round(a, 4) for a in v]}")
    h1 = sum(p20 > p8 for p8, p20 in zip(last["plain-8"], last["plain-20"]))
    h2 = sum(r20 < p20 for p20, r20 in zip(last["plain-20"], last["residual-20"]))
    print(f"H1 plain-20 > plain-8: {h1}/5 seed, H2 residual-20 < plain-20: {h2}/5 seed")
    ev = {n: [s["eval_loss"] for s in rec["models"][n]["seeds"]] for n, _, _ in MODELS}
    ea = {n: [s["eval_acc"] for s in rec["models"][n]["seeds"]] for n, _, _ in MODELS}
    for n, _, _ in MODELS:
        print(f"  학습 뒤 eval mode {n:12s} loss {statistics.mean(ev[n]):.4f} ± {statistics.stdev(ev[n]):.4f}, "
              f"accuracy {statistics.mean(ea[n]):.4f} ± {statistics.stdev(ea[n]):.4f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f)


if __name__ == "__main__":
    main()
