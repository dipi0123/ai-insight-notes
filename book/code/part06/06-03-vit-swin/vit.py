"""6.3장 §1·§3: 작은 ViT와 ViT-B/16을 조립해 parameter를 식과 대조하고, 직접 쓴 pre-norm block으로 forward를 다시 계산한다.
position embedding을 해상도에 맞춰 보간할 때 vector의 크기(L2 norm)가 어떻게 바뀌는지 mode마다 잰다.
무작위 tensor만 쓰고 내려받기는 없다.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class ViT(nn.Module):                                   # data_size.py와 같은 정의
    def __init__(self, size=28, patch=4, D=64, depth=4, n_h=4, d_ff=256, n_class=10, in_ch=1):
        super().__init__()
        n = (size // patch) ** 2
        self.patch = nn.Conv2d(in_ch, D, kernel_size=patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.randn(1, n + 1, D) * 0.02)
        layer = nn.TransformerEncoderLayer(D, n_h, d_ff, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(D), enable_nested_tensor=False)
        self.head = nn.Linear(D, n_class)

    def tokens(self, x):                                # (B, C, H, W) → z_0 (B, N + 1, D)
        z = self.patch(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls.expand(len(x), -1, -1), z], dim=1) + self.pos

    def forward(self, x):
        return self.head(self.encoder(self.tokens(x))[:, 0])


def formula(size, patch, D, depth, d_ff, n_class, in_ch):   # 부품마다 센 parameter 수
    n = (size // patch) ** 2
    block = 4 * D * D + 4 * D + 2 * D * d_ff + d_ff + D + 4 * D   # attention + FFN + LayerNorm 둘(5.6장 §6.1)
    parts = {"patch": in_ch * patch * patch * D + D, "cls": D, "pos": (n + 1) * D,
             "blocks": depth * block, "norm": 2 * D, "head": D * n_class + n_class}
    return parts, sum(parts.values())


def manual_forward(model, x):                           # 5.6장 §4.1의 pre-norm 식을 그대로 쓴다
    z = model.tokens(x)
    for blk in model.encoder.layers:
        a = blk.norm1(z)
        z = z + blk.self_attn(a, a, a, need_weights=False)[0]   # z' = MSA(LN(z)) + z
        z = z + blk.linear2(F.gelu(blk.linear1(blk.norm2(z))))  # z = MLP(LN(z')) + z'
    return model.head(model.encoder.norm(z)[:, 0])     # y = LN(z_L^0) → head


def smooth_table(g, D, fmax):                          # 이웃 위치끼리 비슷한 표: 행·열마다 sine·cosine
    i = torch.arange(g, dtype=torch.float32)
    freq = torch.linspace(fmax / (D // 4), fmax, D // 4)   # 격자 한 칸에 도는 각도(rad), 가장 빠른 것이 fmax
    row = torch.cat([torch.sin(i[:, None] * freq), torch.cos(i[:, None] * freq)], 1)   # (g, D/2)
    grid = torch.cat([row[:, None, :].expand(g, g, -1), row[None, :, :].expand(g, g, -1)], -1)   # (g, g, D)
    return grid.permute(2, 0, 1)[None] * 0.02          # (1, D, g, g), 원소 크기를 무작위 표(0.02)와 같게


def neighbor_cos(grid):                                 # 가로로 이웃한 두 위치 vector의 cosine similarity 평균
    return F.cosine_similarity(grid[..., :-1], grid[..., 1:], dim=1).mean().item()


def interp_norms(grid, new):                            # mode마다 보간한 vector의 평균 L2 norm / 원래 평균
    base = grid.flatten(2).norm(dim=1).mean().item()
    out = {}
    for mode in ("nearest", "bilinear", "bicubic"):
        kw = {} if mode == "nearest" else {"align_corners": False}
        g = F.interpolate(grid, size=(new, new), mode=mode, **kw)
        out[mode] = g.flatten(2).norm(dim=1).mean().item() / base
    return base, out


def main():
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    torch.manual_seed(0)
    for name, cfg in [("작은 ViT", dict(size=28, patch=4, D=64, depth=4, n_h=4, d_ff=256, n_class=10, in_ch=1)),
                      ("ViT-B/16", dict(size=224, patch=16, D=768, depth=12, n_h=12, d_ff=3072, n_class=1000, in_ch=3))]:
        model = ViT(**cfg)
        parts, total = formula(**{k: v for k, v in cfg.items() if k != "n_h"})
        counted = sum(p.numel() for p in model.parameters())
        print(f"{name}: numel {counted:,}, 식 {total:,}, 같은가 {counted == total}, head 빼면 {total - parts['head']:,}")
        print("  부품", {k: f"{v:,}" for k, v in parts.items()})
    model = ViT().eval()
    x = torch.randn(8, 1, 28, 28)
    with torch.no_grad():
        ref, mine = model(x), manual_forward(model, x)
    print(f"작은 ViT forward: nn.TransformerEncoder 대 직접 쓴 pre-norm 식, 최대 차이 {(ref - mine).abs().max().item():.3g}")
    print("position embedding 보간: 보간한 vector의 평균 L2 norm / 원래 표의 평균 L2 norm")
    D = 768
    for old, new in [(14, 28), (14, 24), (7, 14)]:
        rows, cos = [], []
        for seed in range(5):
            torch.manual_seed(seed)
            grid = torch.randn(1, D, old, old) * 0.02   # 이웃끼리 상관이 없는 무작위 표
            rows.append(interp_norms(grid, new)[1])
            cos.append(neighbor_cos(grid))
        rnd = {m: (min(r[m] for r in rows), max(r[m] for r in rows)) for m in rows[0]}
        print(f"  {old}×{old} → {new}×{new} 무작위 표(seed 0~4, 이웃 cosine {min(cos):.3f}~{max(cos):.3f}): "
              + ", ".join(f"{m} {lo:.3f}~{hi:.3f}" for m, (lo, hi) in rnd.items()))
        for fmax in (0.3, 1.0, 2.0):
            grid = smooth_table(old, D, fmax)
            _, sm = interp_norms(grid, new)
            print(f"  {old}×{old} → {new}×{new} 매끄러운 표(fmax {fmax}, 이웃 cosine {neighbor_cos(grid):.3f}): "
                  + ", ".join(f"{m} {v:.3f}" for m, v in sm.items()))

if __name__ == "__main__":
    main()
