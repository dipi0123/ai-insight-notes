"""8.3장 §6: 학습한 encoder의 feature를 고정하고 kNN과 linear probe로 잰다. 모두 CPU에서 계산한다.

- kNN: label을 고른 train feature 가운데 test feature와 cosine similarity가 가장 큰 20개의 다수결.
  동표면 작은 class 번호를 고른다.
- linear probe: 8.1장과 같다. 고른 쪽 feature의 평균·standard deviation으로 standardize하고 Linear(d, 10)을
  Adam(lr 1e-2, weight decay 1e-3)으로 full batch 300 step 학습한다.
- collapse_std: 출력을 l2 정규화한 뒤 차원마다 sample에 걸친 standard deviation을 내고 평균한다.
  출력이 상수 vector로 무너지면 0이고, 등방 Gaussian이면 1/√d에 가깝다.
"""
import torch
import torch.nn.functional as F

from data import label_subset

N_PER_CLASS = (10, 100, 5000)


def knn(ftr, ytr, fte, yte, k=20):
    a, b = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    correct = 0
    for i in range(0, len(b), 1000):
        near = (b[i:i + 1000] @ a.T).topk(k, dim=1).indices      # (1000, k)
        votes = F.one_hot(ytr[near], 10).sum(1)                   # (1000, 10)
        correct += (votes.argmax(1) == yte[i:i + 1000]).sum().item()
    return correct / len(b)


def linear_probe(ftr, ytr, fte, yte, seed, steps=300):
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    a, b = (ftr - mu) / sd, (fte - mu) / sd
    torch.manual_seed(seed)
    head = torch.nn.Linear(a.shape[1], 10)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(head(a), ytr).backward()
        opt.step()
    with torch.no_grad():
        return (head(b).argmax(1) == yte).float().mean().item()


def evaluate(ftr_all, ytr_all, fte, yte, seed):
    """label 10·100·5,000개/class마다 (kNN, linear)."""
    out = {}
    for n in N_PER_CLASS:
        idx = label_subset(ytr_all, n, seed)
        ftr, ytr = ftr_all[idx], ytr_all[idx]
        out[n] = {"knn": knn(ftr, ytr, fte, yte), "linear": linear_probe(ftr, ytr, fte, yte, seed)}
    return out


def collapse_std(z):
    return F.normalize(z, dim=1).std(0).mean().item()
