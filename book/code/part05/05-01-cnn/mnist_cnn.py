"""5.1장 §2·§7: MNIST에서 손으로 만든 edge filter의 feature map을 구하고, 작은 CNN과 4.11의 MLP를 3 epoch 학습해
옮긴 test 이미지에서 accuracy를 잰다. seed 0 CNN의 첫 layer filter와 feature map을 --json 파일에 쓴다.

데이터는 4.11장과 같은 revision·split·standardize다. 처음 한 번은 Hugging Face Hub에서 Parquet 파일 약 18MB를 받고,
그 뒤로는 HF_HUB_OFFLINE=1을 두면 캐시만 읽는다. 장끼리 import하지 않으려고 4.11의 data.py에서 필요한 부분을 옮겨 왔다.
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
SEEDS, EPOCHS, BATCH, LR = range(5), 3, 64, 1e-3
SHIFTS = [("오른쪽", 1, 0), ("왼쪽", -1, 0), ("아래", 0, 1), ("위", 0, -1)]   # (이름, dx, dy) 한 칸 방향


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


def shift(x, dx, dy):                                   # 원래 픽셀(0~1)을 옮기고 빈 칸은 0으로 채운다
    out = torch.zeros_like(x)
    H, W = x.shape[-2:]
    out[..., max(dy, 0):H + min(dy, 0), max(dx, 0):W + min(dx, 0)] = \
        x[..., max(-dy, 0):H + min(-dy, 0), max(-dx, 0):W + min(-dx, 0)]
    return out


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # (B, 16, 14, 14)
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # (B, 32, 7, 7)
        nn.Flatten(), nn.Linear(32 * 7 * 7, 10))


def make_mlp():                                         # 4.11의 784-128-10
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    pred = torch.cat([model(xb).argmax(1) for xb in x.split(1000)])
    return (pred == y).float().mean().item()


def train(make, data, seed, mean, std, log):
    torch.manual_seed(seed)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xtr, ytr = data["train"]
    loader = DataLoader(TensorDataset((xtr - mean) / std, ytr), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    loss_fn = nn.CrossEntropyLoss()
    hist, times = [], []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0, total, n = time.perf_counter(), 0.0, 0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item() * len(yb), n + len(yb)
        times.append(time.perf_counter() - t0)
        val = accuracy(model, (data["val"][0] - mean) / std, data["val"][1])
        hist.append({"epoch": epoch, "train_loss": total / n, "val_acc": val})
        log(f"  seed {seed} epoch {epoch}: train loss {total / n:.4f}, val acc {val:.4f}")
    return model, hist, times


def summary(vals):
    return f"{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f} ({min(vals):.4f}~{max(vals):.4f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓸 값(edge map, seed 0 filter와 feature map, 요약)을 쓸 파일")
    args = ap.parse_args()
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    data = load_mnist()
    mean, std = data["train"][0].mean().item(), data["train"][0].std().item()   # train 55,000으로만
    print(f"나눈 크기 train {len(data['train'][1])} val {len(data['val'][1])} test {len(data['test'][1])}, "
          f"train 평균 {mean:.4f} standard deviation {std:.4f}")
    xte, yte = data["test"]
    rec = {"mean": mean, "std": std}

    # §2 손으로 만든 edge filter: 왼쪽 이웃 빼기 [-1, 1]과 위 이웃 빼기(그 세로판)를 원래 픽셀에 건다
    img = xte[:1]                                                   # (1, 1, 28, 28)
    kv = torch.tensor([[[[-1.0, 1.0]]]])                            # (1, 1, 1, 2)
    kh = torch.tensor([[[[-1.0], [1.0]]]])                          # (1, 1, 2, 1)
    ev, eh = F.conv2d(img, kv)[0, 0], F.conv2d(img, kh)[0, 0]
    print(f"edge: test 번호 0 label {yte[0].item()}, 세로 edge map {tuple(ev.shape)} 범위 {ev.min().item():.4f}~{ev.max().item():.4f}, "
          f"가로 edge map {tuple(eh.shape)} 범위 {eh.min().item():.4f}~{eh.max().item():.4f}")
    rec["edge"] = {"label": yte[0].item(), "image": img[0, 0].tolist(), "vertical": ev.tolist(), "horizontal": eh.tolist()}

    # §7 이동: 크기 2에서 밀려나는 가장자리 2줄에 0이 아닌 픽셀이 있는 test 이미지 수
    edge_rows = {"오른쪽": xte[..., :, -2:], "왼쪽": xte[..., :, :2], "아래": xte[..., -2:, :], "위": xte[..., :2, :]}
    lost = {k: int((v.flatten(1) > 0).any(1).sum()) for k, v in edge_rows.items()}
    print("2픽셀 이동에서 밀려나는 가장자리에 획이 있는 test 이미지 수:", lost)
    rec["lost_ink"] = lost

    conds = ["이동 없음"] + [f"{n} {m}" for m in (1, 2) for n, _, _ in SHIFTS]
    inputs = {"이동 없음": (xte - mean) / std}
    for m in (1, 2):
        for n, dx, dy in SHIFTS:
            inputs[f"{n} {m}"] = (shift(xte, dx * m, dy * m) - mean) / std
    results = {}
    for name, make in [("cnn", make_cnn), ("mlp", make_mlp)]:
        n_param = sum(p.numel() for p in make().parameters())
        print(f"[{name}] parameter {n_param}")
        results[name] = {"param": n_param, "seeds": []}
        for seed in SEEDS:
            model, hist, times = train(make, data, seed, mean, std, print)
            accs = {c: accuracy(model, inputs[c], yte) for c in conds}
            print(f"  seed {seed} test acc " + ", ".join(f"{c} {a:.4f}" for c, a in accs.items()))
            print(f"  시간 seed {seed} epoch 학습 " + ", ".join(f"{t:.2f}s" for t in times))
            results[name]["seeds"].append({"seed": seed, "hist": hist, "acc": accs})
            if name == "cnn" and seed == 0:
                conv1 = model[0]
                with torch.no_grad():
                    fmap = torch.relu(conv1((img - mean) / std))[0]          # (16, 28, 28)
                rec["filters"] = {"weight": conv1.weight[:, 0].tolist(), "bias": conv1.bias.tolist(),
                                  "fmap": fmap.tolist()}
    print("요약(seed 0~4, 평균 ± standard deviation (최솟값~최댓값)):")
    for name, r in results.items():
        a = lambda c: [s["acc"][c] for s in r["seeds"]]
        mean_m = {m: [statistics.mean(s["acc"][f"{n} {m}"] for n, _, _ in SHIFTS) for s in r["seeds"]] for m in (1, 2)}
        print(f"  {name} parameter {r['param']}")
        print(f"    마지막 epoch val acc {summary([s['hist'][-1]['val_acc'] for s in r['seeds']])}")
        print(f"    test 이동 없음 {summary(a('이동 없음'))}")
        for m in (1, 2):
            print(f"    test {m}픽셀 네 방향 평균 {summary(mean_m[m])}")
            for n, _, _ in SHIFTS:
                print(f"      {n} {m}: {summary(a(f'{n} {m}'))}")
        r["summary"] = {"none": a("이동 없음"), "shift1": mean_m[1], "shift2": mean_m[2]}
    diff = [c - m for c, m in zip(results["cnn"]["summary"]["shift2"], results["mlp"]["summary"]["shift2"])]
    print(f"  2픽셀 네 방향 평균의 차이(CNN − MLP), seed마다: {[round(d, 4) for d in diff]}")
    rec["results"] = results
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f)


if __name__ == "__main__":
    main()
