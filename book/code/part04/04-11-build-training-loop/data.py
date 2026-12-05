"""4.11장 §1: MNIST를 받아 나누고, train 통계로 standardize하는 Dataset과 DataLoader를 만든다.

처음 한 번은 Hugging Face Hub에서 Parquet 파일 약 18MB를 받는다. 그 뒤로는 HF_HUB_OFFLINE=1을 두면 캐시만 읽는다.
그대로 실행하면 데이터의 shape, 나눈 크기, standardize 통계, class별 개수를 출력한다.
"""
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

REV = "77f3279092a1c1579b2250db8eafed0ad422088c"   # 2.6장과 같은 revision
N_VAL = 5000


def load_mnist():
    ds = load_dataset("ylecun/mnist", revision=REV).with_format("torch")
    out = {}
    for split in ("train", "test"):
        rows = ds[split][:]                                  # Image 열을 Pillow로 풀어 uint8 tensor로
        x = rows["image"].float().div(255).flatten(1)        # (N, 1, 28, 28) -> (N, 784), 0~1
        out[split] = (x, rows["label"])                      # label: (N,) int64
    return out


def split_train(x, y, n_val=N_VAL):
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))   # split은 seed 0으로 고정
    tr, va = perm[: len(y) - n_val], perm[len(y) - n_val:]
    return (x[tr], y[tr]), (x[va], y[va])


class MNISTVectors(Dataset):
    def __init__(self, x, y, mean, std):                    # x: (N, 784) 0~1, y: (N,)
        self.x, self.y, self.mean, self.std = x, y, mean, std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):                                # 예제 하나: (784,) float32, label
        return (self.x[i] - self.mean) / self.std, self.y[i]


def make_datasets():
    data = load_mnist()
    (xtr, ytr), (xva, yva) = split_train(*data["train"])
    mean, std = xtr.mean().item(), xtr.std().item()         # train 55,000으로만 구한다
    sets = {name: MNISTVectors(x, y, mean, std)
            for name, (x, y) in {"train": (xtr, ytr), "val": (xva, yva), "test": data["test"]}.items()}
    return sets, mean, std


def make_loader(ds, batch_size, seed=None):
    if seed is None:                                         # val·test: 섞지 않는다
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    gen = torch.Generator().manual_seed(seed)                # batch 순서는 이 generator만 정한다
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)


if __name__ == "__main__":
    raw = load_dataset("ylecun/mnist", revision=REV)
    ex = raw["train"][0]
    print("첫 예제:", type(ex["image"]).__module__ + "." + type(ex["image"]).__name__,
          "mode", ex["image"].mode, "size", ex["image"].size, "label", ex["label"])
    rows = raw.with_format("torch")["train"][:3]
    print("torch format:", tuple(rows["image"].shape), rows["image"].dtype, "값 범위",
          rows["image"].min().item(), "~", rows["image"].max().item())
    data = load_mnist()
    for split, (x, y) in data.items():
        print(split, tuple(x.shape), x.dtype, tuple(y.shape), y.dtype)
    sets, mean, std = make_datasets()
    print("나눈 크기:", {k: len(v) for k, v in sets.items()})
    print(f"train 평균 {mean:.4f}, standard deviation {std:.4f}")
    xb, yb = next(iter(make_loader(sets["train"], 64, seed=0)))
    print("첫 batch:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype,
          f"standardize한 train 첫 batch 평균 {xb.mean().item():.4f}")
    full = sets["train"].x
    z = (full - mean) / std
    print(f"standardize한 train 55,000 전체: 평균 {z.mean().item():.4f}, standard deviation {z.std().item():.4f}")
    for name, ds in [("train 60,000", None), ("train 55,000", sets["train"]), ("val 5,000", sets["val"]),
                     ("test 10,000", sets["test"])]:
        y = data["train"][1] if ds is None else ds.y
        print(name, "class별 개수", torch.bincount(y, minlength=10).tolist())
