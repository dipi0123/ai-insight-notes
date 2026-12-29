"""8.3장 §4: 작은 masked autoencoder(MAE). encoder는 encoders.PatchEncoder(6.3장 ViT의 patch·pos·encoder)다.

- 49 patch(4×4)에서 int(49 × (1 − 0.75)) = 12개만 encoder에 넣는다. 실제로 가리는 비율은 37/49 ≈ 0.755다
- 고르기는 patch마다 균등 난수를 argsort해 작은 값부터 남기고, 그 index를 다시 argsort한 ids_restore로 되돌린다
- decoder: Linear(64→32), 공유하는 mask token 하나, decoder position embedding(49행), pre-norm block 2개(D 32),
  Linear(32→16). 16은 patch 하나의 pixel 수다
- loss: 가린 patch에서만 pixel MSE. target은 정규화하지 않은 pixel(0~1)
"""
import torch
from torch import nn

from encoders import PatchEncoder

STEPS, BATCH, LR, WD, RATIO, P, DD = 2000, 256, 1e-3, 0.05, 0.75, 4, 32


def patchify(x):                                          # (B, 1, 28, 28) → (B, 49, 16), 왼쪽 위부터 행 순서
    B = len(x)
    return x.reshape(B, 7, P, 7, P).permute(0, 1, 3, 2, 4).reshape(B, 49, P * P)


def random_masking(B, N, g, dev):
    """(남길 index (B, keep), ids_restore (B, N), mask (B, N): 0 남김·1 지움, 원래 순서)."""
    keep = int(N * (1 - RATIO))
    ids_shuffle = torch.rand(B, N, generator=g).argsort(dim=1)
    ids_restore = ids_shuffle.argsort(dim=1)
    mask = torch.ones(B, N)
    mask[:, :keep] = 0
    mask = torch.gather(mask, 1, ids_restore)
    return ids_shuffle[:, :keep].to(dev), ids_restore.to(dev), mask.to(dev)


class Decoder(nn.Module):
    def __init__(self, N=49):
        super().__init__()
        self.inp = nn.Linear(64, DD)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, DD))
        self.pos = nn.Parameter(torch.randn(1, N, DD) * 0.02)
        layer = nn.TransformerEncoderLayer(DD, 4, 4 * DD, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(DD), enable_nested_tensor=False)
        self.out = nn.Linear(DD, P * P)

    def forward(self, h, ids_restore):                    # h: (B, keep, 64) → 모든 patch의 pixel (B, N, 16)
        z = self.inp(h)
        B, keep, _ = z.shape
        N = ids_restore.shape[1]
        z = torch.cat([z, self.mask_token.expand(B, N - keep, -1)], dim=1)       # 섞은 순서: 보이는 것 뒤에 mask token
        z = torch.gather(z, 1, ids_restore[..., None].expand(-1, -1, DD))         # unshuffle: 원래 patch 순서로
        return self.out(self.blocks(z + self.pos))


def train(xtr, seed, dev, steps=STEPS):
    torch.manual_seed(seed)
    enc, dec = PatchEncoder().to(dev), Decoder().to(dev)
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters()], lr=LR, weight_decay=WD)
    g = torch.Generator().manual_seed(seed)
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        x = xtr[torch.randint(0, len(xtr), (BATCH,), generator=g).to(dev)]
        keep_idx, ids_restore, mask = random_masking(BATCH, 49, g, dev)
        tok = enc.tokens(x)                                                        # (B, 49, 64)
        vis = torch.gather(tok, 1, keep_idx[..., None].expand(-1, -1, enc.D))     # (B, 12, 64): 보이는 patch만
        pred = dec(enc(vis), ids_restore)
        per_patch = ((pred - patchify(x)) ** 2).mean(-1)                           # (B, 49)
        loss = (per_patch * mask).sum() / mask.sum()                               # 가린 patch에서만 평균
        opt.zero_grad()
        loss.backward()
        opt.step()
    return enc, dec, loss.item()
