"""6.3장 §3: MNIST train 크기 2,000·10,000·55,000장에서 작은 ViT와 5.1장 CNN을 학습해 test accuracy를 잰다.

데이터는 4.11장과 같은 revision·split·standardize다. 처음 한 번은 Hugging Face Hub에서 Parquet 파일 약 18MB를 받고,
그 뒤로는 HF_HUB_OFFLINE=1을 두면 캐시만 읽는다. 장끼리 import하지 않으려고 4.11장 data.py와 5.1장 mnist_cnn.py에서
필요한 부분을 옮겨 왔다. --time-only를 주면 평가 없이 step당 시간만 잰다.
"""
import argparse
import json
import statistics
import time

import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REV = "77f3279092a1c1579b2250db8eafed0ad422088c"   # 2.6장·4.11장과 같은 revision
SEEDS, BATCH, LR = range(5, 10), 64, 1e-3
SIZES = {2000: 30, 10000: 6, 55000: 3}              # train 크기: epoch 수


def load_mnist():                                       # 4.11 data.py와 같고, (N, 1, 28, 28) 그대로 둔다
    ds = load_dataset("ylecun/mnist", revision=REV).with_format("torch")
    out = {}
    for split in ("train", "test"):
        rows = ds[split][:]
        out[split] = (rows["image"].float().div(255), rows["label"])   # (N, 1, 28, 28) 0~1, (N,)
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(0))   # split은 seed 0으로 고정
    x, y = out.pop("train")
    out["train"], out["val"] = (x[perm[:55000]], y[perm[:55000]]), (x[perm[55000:]], y[perm[55000:]])
    return out


def make_cnn():                                         # 5.1장 §7의 CNN
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # (B, 16, 14, 14)
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (B, 32, 7, 7)
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


class ViT(nn.Module):                                   # 6.3장 §1의 작은 ViT
    def __init__(self, size=28, patch=4, D=64, depth=4, n_h=4, d_ff=256, n_class=10, in_ch=1):
        super().__init__()
        n = (size // patch) ** 2                        # patch 수 N
        self.patch = nn.Conv2d(in_ch, D, kernel_size=patch, stride=patch)   # 5.4장 §3의 patch embedding
        self.cls = nn.Parameter(torch.zeros(1, 1, D))   # class token, 0으로 시작
        self.pos = nn.Parameter(torch.randn(1, n + 1, D) * 0.02)          # learned positional embedding
        layer = nn.TransformerEncoderLayer(D, n_h, d_ff, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)   # pre-norm block
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(D), enable_nested_tensor=False)
        self.head = nn.Linear(D, n_class)

    def forward(self, x):                               # x: (B, C, H, W)
        z = self.patch(x).flatten(2).transpose(1, 2)    # (B, N, D)
        z = torch.cat([self.cls.expand(len(x), -1, -1), z], dim=1) + self.pos   # (B, N + 1, D)
        return self.head(self.encoder(z)[:, 0])         # class token 자리의 출력 → (B, n_class)


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    pred = torch.cat([model(xb).argmax(1) for xb in x.split(1000)])
    return (pred == y).float().mean().item()


def train(make, x, y, epochs, seed, max_steps=None):
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=LR)   # weight decay 기본값 0.01
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    loss_fn = nn.CrossEntropyLoss()
    steps, last = 0, 0.0
    t0 = time.perf_counter()
    for _ in range(epochs):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n, steps = total + loss.item() * len(yb), n + len(yb), steps + 1
            if max_steps and steps >= max_steps:
                return model, steps, total / n, time.perf_counter() - t0
        last = total / n
    return model, steps, last, time.perf_counter() - t0


def summary(vals):
    return f"{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f} ({min(vals):.4f}~{max(vals):.4f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="결과를 쓸 파일")
    ap.add_argument("--time-only", action="store_true", help="seed 5, 모델마다 30 step만 돌려 step당 시간을 잰다")
    args = ap.parse_args()
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    data = load_mnist()
    mean, std = data["train"][0].mean().item(), data["train"][0].std().item()   # train 55,000으로만
    xtr, ytr = (data["train"][0] - mean) / std, data["train"][1]
    xte, yte = (data["test"][0] - mean) / std, data["test"][1]
    print(f"train 평균 {mean:.4f} standard deviation {std:.4f}, test {len(yte)}")
    models = {"cnn": make_cnn, "vit": ViT}
    for name, make in models.items():
        print(f"[{name}] parameter {sum(p.numel() for p in make().parameters())}")
    if args.time_only:
        for name, make in models.items():
            _, steps, _, sec = train(make, xtr[:2000], ytr[:2000], 1, 5, max_steps=30)
            print(f"시간 {name} {steps} step {sec:.2f}s, step당 {1000 * sec / steps:.1f}ms")
        return
    rec = {"mean": mean, "std": std, "runs": []}
    for n, epochs in SIZES.items():
        for name, make in models.items():
            for seed in SEEDS:
                model, steps, last, sec = train(make, xtr[:n], ytr[:n], epochs, seed)
                te, tr = accuracy(model, xte, yte), accuracy(model, xtr[:n], ytr[:n])
                print(f"n {n} {name} seed {seed}: epoch {epochs} step {steps}, 마지막 epoch train loss {last:.4f}, "
                      f"train acc {tr:.4f}, test acc {te:.4f}")
                print(f"시간 n {n} {name} seed {seed}: {sec:.1f}s")
                rec["runs"].append({"n": n, "model": name, "seed": seed, "epochs": epochs, "steps": steps,
                                    "train_loss": last, "train_acc": tr, "test_acc": te})
    print("요약(seed 5~9, 평균 ± standard deviation (최솟값~최댓값)):")
    for n in SIZES:
        acc = {m: [r["test_acc"] for r in rec["runs"] if r["n"] == n and r["model"] == m] for m in models}
        diff = [c - v for c, v in zip(acc["cnn"], acc["vit"])]
        print(f"  n {n}: cnn {summary(acc['cnn'])}, vit {summary(acc['vit'])}, "
              f"seed마다 cnn − vit {[round(d, 4) for d in diff]}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
