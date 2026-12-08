"""6.2장 §4의 점검: 작은 batch 하나를 외우는가(4.7장 §7의 3단계)와 parameter 수.

seed 5의 train loader가 내는 첫 batch 128장(augmentation 없음)을 학습과 같은 optimizer 설정(AdamW lr 0.001,
weight decay 0.05, schedule 없음)으로 200 step 학습한다. 첫 loss 점검은 train.py가 조건마다 출력한다.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load_splits                                 # noqa: E402
from models import build, by_hand, n_params                  # noqa: E402

SEED = 5

splits, mean, std = load_splits()
xtr, ytr = splits["train"]
loader = DataLoader(TensorDataset(xtr, ytr), batch_size=128, shuffle=True, drop_last=True,
                    generator=torch.Generator().manual_seed(SEED), num_workers=0)
xb, yb = next(iter(loader))
xb = (xb - mean[:, None, None]) / std[:, None, None]
print("batch", tuple(xb.shape), "class별 개수", torch.bincount(yb, minlength=10).tolist())
for arch in ("vgg", "resnet8"):
    model = build(arch, SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    model.train()
    log = []
    for step in range(1, 201):
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (1, 25, 50, 100, 200):
            log.append(f"{step}: {loss.item():.4f}")
    with torch.no_grad():
        acc_train = (model(xb).argmax(1) == yb).float().mean().item()
        model.eval()
        acc_eval = (model(xb).argmax(1) == yb).float().mean().item()
    print(f"{arch}: step별 loss " + ", ".join(log) + f" · 그 batch accuracy train mode {acc_train:.4f}, eval mode {acc_eval:.4f}")
vgg_h, res_h = by_hand()
print("parameter 수 numel", n_params(build("vgg", SEED)), n_params(build("resnet8", SEED)), "손 계산", vgg_h, res_h)
