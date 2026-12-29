"""8.3장 §2·§3·§5: 두 view를 쓰는 self-supervised 학습 넷. 모두 같은 CNN encoder(encoders.py)를 쓴다.

- simclr: projector 128→128→64, NT-Xent(τ = 0.2). 같은 이미지의 다른 view가 positive, batch 안 나머지 2N − 2개가 negative
- poscos: 같은 projector, loss = −cos(z1, z2)의 평균. negative가 없다(§2의 collapse 시연)
- dino: student = encoder + head 128→128→256, teacher는 student의 EMA(λ = 0.996)이고 gradient를 받지 않는다.
  teacher 출력에서 center를 빼고 τ_t = 0.04로 sharpening, student는 τ_s = 0.1. center는 m = 0.9의 EMA
- dino_nc: dino에서 centering만 뺀다(center를 0으로 둔다)
"""
import copy

import torch
import torch.nn.functional as F

from augment import augment
from encoders import cnn_encoder, mlp

STEPS, BATCH, LR, WD = 1000, 256, 1e-3, 1e-4
TAU, TAU_S, TAU_T, LAM, M = 0.2, 0.1, 0.04, 0.996, 0.9


def nt_xent(z1, z2, tau=TAU):
    """view 2N개. view i의 정답은 같은 이미지의 다른 view, 자기 자신은 분모에서 뺀다. 두 방향을 모두 평균한다."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    s = z @ z.T / tau
    n = len(z1)
    s = s.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
    return F.cross_entropy(s, target)


def dino_loss(t1, t2, s1, s2, center):
    """H(t1, s2)/2 + H(t2, s1)/2. teacher 출력은 이미 gradient가 없다."""
    p1, p2 = F.softmax((t1 - center) / TAU_T, 1), F.softmax((t2 - center) / TAU_T, 1)
    l1, l2 = F.log_softmax(s1 / TAU_S, 1), F.log_softmax(s2 / TAU_S, 1)
    return (-(p1 * l2).sum(1).mean() - (p2 * l1).sum(1).mean()) / 2


def train(method, xtr, seed, dev, steps=STEPS):
    """학습한 (encoder, projector 또는 student head, 마지막 loss)를 돌려준다."""
    torch.manual_seed(seed)
    enc = cnn_encoder().to(dev)
    head = mlp(128, 128, 256 if method.startswith("dino") else 64).to(dev)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    if method.startswith("dino"):
        t_enc, t_head = copy.deepcopy(enc).requires_grad_(False), copy.deepcopy(head).requires_grad_(False)
        center = torch.zeros(256, device=dev)
    g = torch.Generator().manual_seed(seed)
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        x = xtr[torch.randint(0, len(xtr), (BATCH,), generator=g).to(dev)]
        v1, v2 = augment(x, g), augment(x, g)
        if method in ("simclr", "poscos"):
            z1, z2 = head(enc(v1)), head(enc(v2))
            loss = nt_xent(z1, z2) if method == "simclr" else -F.cosine_similarity(z1, z2, dim=1).mean()
        else:
            with torch.no_grad():
                t1, t2 = t_head(t_enc(v1)), t_head(t_enc(v2))
            loss = dino_loss(t1, t2, head(enc(v1)), head(enc(v2)), center)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if method.startswith("dino"):
            with torch.no_grad():                         # teacher: θ_t ← λθ_t + (1 − λ)θ_s, parameter만
                for pt, ps in zip([*t_enc.parameters(), *t_head.parameters()], params):
                    pt.mul_(LAM).add_(ps, alpha=1 - LAM)
                if method == "dino":                      # c ← m·c + (1 − m)·(두 view teacher 출력의 batch 평균)
                    center.mul_(M).add_(torch.cat([t1, t2]).mean(0), alpha=1 - M)
    return enc, head, loss.item()
