"""8.3장 §6 조건 (아): label이 적을 때 같은 CNN을 처음부터 supervised로 학습한다.

label 10·100개/class(probe와 같은 고르기, data.label_subset)만 쓴다. step마다 그 풀에서 복원 추출로 256장을 뽑고,
self-supervised 조건과 같은 augmentation을 건 뒤 cross-entropy로 encoder와 Linear(128, 10)을 함께 학습한다.
"""
import torch
import torch.nn.functional as F
from torch import nn

from augment import augment
from data import label_subset
from encoders import cnn_encoder

STEPS, BATCH, LR, WD = 500, 256, 1e-3, 1e-4


def train_and_test(xtr, ytr, xte, yte, n_per_class, seed, dev, steps=STEPS):
    idx = label_subset(ytr.cpu(), n_per_class, seed)
    xs, ys = xtr[idx.to(xtr.device)], ytr[idx].to(dev)
    torch.manual_seed(seed)
    model = nn.Sequential(cnn_encoder(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(0, len(xs), (BATCH,), generator=g).to(dev)
        loss = F.cross_entropy(model(augment(xs[b], g)), ys[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(xb.to(dev)).argmax(1).cpu() for xb in xte.split(1000)])
    return (pred == yte).float().mean().item(), loss.item()
