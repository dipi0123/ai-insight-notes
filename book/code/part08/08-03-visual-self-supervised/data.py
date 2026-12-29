"""8.3장: MNIST를 읽고, probe에 쓸 label을 class마다 고른다.

데이터는 2.6장·4.11장·6.3장과 같은 revision이다. 처음 한 번은 Hugging Face Hub에서 Parquet 파일 약 18MB를 받고,
그 뒤로는 HF_HUB_OFFLINE=1을 두면 캐시만 읽는다. self-supervised 학습은 train 60,000장을 label 없이 쓰고,
label은 probe와 처음부터 supervised 학습에서만 쓴다.
"""
import torch
from datasets import load_dataset

REV = "77f3279092a1c1579b2250db8eafed0ad422088c"


def load_mnist():
    """((train 이미지, label), (test 이미지, label)). 이미지는 (N, 1, 28, 28), 0~1."""
    ds = load_dataset("ylecun/mnist", revision=REV).with_format("torch")
    out = []
    for split in ("train", "test"):
        rows = ds[split][:]
        out.append((rows["image"].float().div(255).reshape(-1, 1, 28, 28), rows["label"]))
    return out


def label_subset(y, n_per_class, seed):
    """class마다 n장을 무작위로 고른 index. 고르기는 seed로 정해진다."""
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in range(10):
        pool = (y == c).nonzero().flatten()
        idx.append(pool[torch.randperm(len(pool), generator=g)[:n_per_class]])
    return torch.cat(idx)


if __name__ == "__main__":
    (xtr, ytr), (xte, yte) = load_mnist()
    print(tuple(xtr.shape), tuple(xte.shape), xtr.min().item(), xtr.max().item())
    print("train class별 수", torch.bincount(ytr).tolist())
    print("label 10개/class 고르기(seed 5) 앞 5개", label_subset(ytr, 10, 5)[:5].tolist())
