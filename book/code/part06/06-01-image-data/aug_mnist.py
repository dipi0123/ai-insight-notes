"""6.1장 §2·§3·§5: MNIST 2,000장으로 5.1장의 작은 CNN을 학습해 해상도·전처리 불일치·augmentation의 효과를 잰다.

조건(실행 전에 고정): augmentation 없음·이동(±2, 0 채우기)·좌우 뒤집기(0.5)·180도 회전(0.5), 해상도 28·14·7.
모델 seed 5~9. 데이터는 4.11장과 같은 revision·split이고, 학습은 그 train 55,000의 앞 2,000장, 평가는 test 10,000장이다.
조건마다 test accuracy, class별 recall, confusion(다섯 seed 합)을 내고, 전처리 불일치로 해상도 28 모델에
standardize 없이 0~1·0~255 입력을, 해상도 14·7 모델에 학습과 다른 방식(antialias 없는 bilinear, nearest)으로 줄인 test를 넣는다.
처음 한 번은 Hugging Face Hub에서 Parquet 파일 약 18MB를 받고, 그 뒤로는 HF_HUB_OFFLINE=1을 두면 캐시만 읽는다.
장끼리 import하지 않으려고 4.11장 data.py의 읽기와 나누기 부분을 옮겨 왔다.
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
SEEDS, N_TRAIN, EPOCHS, BATCH, LR = range(5, 10), 2000, 15, 64, 1e-3
AUGS = ["없음", "이동", "좌우 뒤집기", "180도 회전"]
SIZES = [28, 14, 7]


def load_mnist():                                       # 4.11 data.py와 같은 호출, (N, 1, 28, 28) 그대로 둔다
    ds = load_dataset("ylecun/mnist", revision=REV).with_format("torch")
    out = {}
    for split in ("train", "test"):
        rows = ds[split][:]
        out[split] = (rows["image"].float().div(255), rows["label"])   # (N, 1, 28, 28) 0~1, (N,)
    perm = torch.randperm(60000, generator=torch.Generator().manual_seed(0))   # 4.11 split, seed 0 고정
    x, y = out["train"]
    tr = perm[:55000][:N_TRAIN]                         # train 55,000의 앞 2,000장
    out["train"] = (x[tr], y[tr])
    return out


def resize(x, size):                                    # 0~1 픽셀에서 줄인다
    if size == x.shape[-1]:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)


def augment(x, name, g):                                # x: (B, 1, H, W) 0~1 원래 픽셀, g: augmentation 생성기
    B, _, H, W = x.shape
    if name == "이동":                                  # 0을 2픽셀 덧댄 뒤 offset 0~4로 자르기 = ±2픽셀 이동
        xp = F.pad(x, (2, 2, 2, 2))
        off = torch.randint(0, 5, (B, 2), generator=g)
        return torch.stack([xp[i, :, oy:oy + H, ox:ox + W] for i, (oy, ox) in enumerate(off.tolist())])
    if name == "좌우 뒤집기":
        m = torch.rand(B, generator=g) < 0.5
        return torch.where(m[:, None, None, None], x.flip(-1), x)
    if name == "180도 회전":
        m = torch.rand(B, generator=g) < 0.5
        return torch.where(m[:, None, None, None], x.flip(-2, -1), x)
    return x


def make_cnn(size):                                     # 5.1장 §7의 CNN, 마지막 Linear 입력만 해상도에 맞춘다
    s = size // 2 // 2
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * s * s, 10))


def multiplications(size):                              # 이미지 한 장의 곱셈 수(5.1장 §4.4의 셈)
    a = size // 2
    s = a // 2
    return 16 * size * size * 1 * 9 + 32 * a * a * 16 * 9 + 32 * s * s * 10


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(xb).argmax(1) for xb in x.split(1000)])


def recall_per_class(pred, y):
    return [((pred == c) & (y == c)).sum().item() / (y == c).sum().item() for c in range(10)]


def train(xtr, ytr, size, aug, seed, mean, std, max_steps=None):
    torch.manual_seed(seed)
    model = make_cnn(size)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    g = torch.Generator().manual_seed(1000 + seed)       # augmentation 난수
    loss_fn = nn.CrossEntropyLoss()
    step, last = 0, None
    for epoch in range(EPOCHS):
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            xb = (augment(xb, aug, g) - mean) / std      # 원래 픽셀에서 바꾼 뒤 standardize
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n, step = total + loss.item() * len(yb), n + len(yb), step + 1
            if max_steps and step >= max_steps:
                return model, None
        last = total / n
    return model, last


def summary(vals):
    if len(vals) == 1:                                  # seed 하나면 standard deviation이 없다
        return f"{vals[0]:.4f}"
    return f"{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f} ({min(vals):.4f}~{max(vals):.4f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="모델 seed(기본 5~9)")
    ap.add_argument("--timing", action="store_true", help="평가 없이 조건마다 32 step만 돌려 시간을 잰다")
    ap.add_argument("--json", help="그림에 쓸 값(숫자 이미지 하나의 네 변환, 요약)을 쓸 파일")
    args = ap.parse_args()
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    data = load_mnist()
    xtr28, ytr = data["train"]
    xte28, yte = data["test"]
    print(f"학습 {len(ytr)}장, test {len(yte)}장, 학습 class별 개수 {torch.bincount(ytr, minlength=10).tolist()}")
    stats = {}
    for size in SIZES:
        xtr = resize(xtr28, size)
        stats[size] = (xtr.mean().item(), xtr.std().item())   # 학습 2,000장으로만
        n_param = sum(p.numel() for p in make_cnn(size).parameters())
        print(f"해상도 {size}: 학습 평균 {stats[size][0]:.4f} standard deviation {stats[size][1]:.4f}, "
              f"parameter {n_param}, 곱셈 {multiplications(size)}")
    if args.timing:
        mean, std = stats[28]
        for aug in AUGS:
            t0 = time.perf_counter()
            train(xtr28, ytr, 28, aug, args.seeds[0], mean, std, max_steps=32)
            print(f"시간 재기 seed {args.seeds[0]} {aug}: 32 step(1 epoch) {time.perf_counter() - t0:.2f}s")
        return
    runs = [(28, aug) for aug in AUGS] + [(size, "없음") for size in SIZES[1:]]
    res = {f"{size} {aug}": [] for size, aug in runs}
    for seed in args.seeds:
        for size, aug in runs:
            mean, std = stats[size]
            t0 = time.perf_counter()
            model, last = train(resize(xtr28, size), ytr, size, aug, seed, mean, std)
            sec = time.perf_counter() - t0
            xte = resize(xte28, size)
            pred = predict(model, (xte - mean) / std)
            acc = (pred == yte).float().mean().item()
            rec = recall_per_class(pred, yte)
            conf = torch.bincount(yte * 10 + pred, minlength=100).reshape(10, 10)   # (실제, 예측)
            r = {"seed": seed, "acc": acc, "recall": rec, "train_loss": last, "conf": conf.tolist()}
            if size == 28 and aug == "없음":                # M3: 전처리 불일치
                r["raw01"] = (predict(model, xte) == yte).float().mean().item()
                r["raw255"] = (predict(model, xte * 255) == yte).float().mean().item()
            if size < 28:                                    # M3': test를 학습과 다른 방식으로 줄인다
                for key, kw in [("no_aa", {"mode": "bilinear", "antialias": False}), ("nearest", {"mode": "nearest"})]:
                    xo = F.interpolate(xte28, size=(size, size), **kw)
                    r[key] = (predict(model, (xo - mean) / std) == yte).float().mean().item()
            res[f"{size} {aug}"].append(r)
            print(f"seed {seed} 해상도 {size} {aug}: 끝 train loss {last:.4f}, test acc {acc:.4f}, "
                  f"recall 6 {rec[6]:.4f} 9 {rec[9]:.4f}"
                  + (f", 0~1 입력 {r['raw01']:.4f}, 0~255 입력 {r['raw255']:.4f}" if "raw01" in r else "")
                  + (f", test를 antialias 없이 {r['no_aa']:.4f}, nearest로 {r['nearest']:.4f}" if "no_aa" in r else ""))
            print(f"  시간 seed {seed} 해상도 {size} {aug}: {sec:.2f}s")
    print(f"요약(seed {args.seeds[0]}~{args.seeds[-1]}, 평균 ± standard deviation (최솟값~최댓값)):")
    base = [r["acc"] for r in res["28 없음"]]
    for key, rs in res.items():
        accs = [r["acc"] for r in rs]
        print(f"  {key}: test acc {summary(accs)}")
        print(f"    seed별 " + ", ".join(f"{r['acc']:.4f}" for r in rs))
        if key != "28 없음" and key.startswith("28"):
            diff = [a - b for a, b in zip(accs, base)]
            print(f"    없음과의 차 seed별 " + ", ".join(f"{d:+.4f}" for d in diff)
                  + f", 없음보다 높은 seed {sum(d > 0 for d in diff)}개, 낮은 seed {sum(d < 0 for d in diff)}개")
        conf = torch.tensor([r["conf"] for r in rs]).sum(0)
        off = [(conf[a, b].item(), a, b) for a in range(10) for b in range(10) if a != b]
        top = sorted(off, reverse=True)[:3]
        print(f"    seed {len(rs)}개 합: 실제 6 → 예측 9 {conf[6, 9].item()}개, 실제 9 → 예측 6 {conf[9, 6].item()}개, "
              "많이 틀린 쌍 " + ", ".join(f"{a}→{b} {n}개" for n, a, b in top))
        rec = [statistics.mean(r["recall"][c] for r in rs) for c in range(10)]
        print("    class별 recall 평균 " + " ".join(f"{c}:{v:.3f}" for c, v in enumerate(rec)))
        if key == "28 없음":
            print(f"    M3 0~1 입력 {summary([r['raw01'] for r in rs])}")
            print(f"    M3 0~255 입력 {summary([r['raw255'] for r in rs])}")
        if "no_aa" in rs[0]:
            print(f"    M3' test를 bilinear antialias 없이 {summary([r['no_aa'] for r in rs])}")
            print(f"    M3' test를 nearest로 {summary([r['nearest'] for r in rs])}")
    if args.json:
        i6 = (yte == 6).nonzero()[0].item()               # test에서 처음 나오는 6
        x6 = xte28[i6:i6 + 1]
        shifted = F.pad(x6, (2, 2, 2, 2))[..., 0:28, 4:32]   # offset (0, 4): 아래로 2, 왼쪽으로 2
        views = {"원본": x6, "이동": shifted, "좌우 뒤집기": x6.flip(-1), "180도 회전": x6.flip(-2, -1)}
        out = {"index": i6, "views": {k: v[0, 0].tolist() for k, v in views.items()},
               "summary": {k: {"acc": [r["acc"] for r in rs], "recall": [r["recall"] for r in rs],
                               "conf": [r["conf"] for r in rs]} for k, rs in res.items()}}
        with open(args.json, "w") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
