"""6.7장 §4: SAM mask decoder의 마지막 계산(dynamic mask prediction)을 shape로 따라간다. 학습하지 않는다.

SAM 논문 부록의 숫자를 쓴다: image embedding (B, 256, 64, 64)을 2×2 stride 2 transposed convolution 두 번(256 → 64 → 32, GELU)으로
4배 키워 (B, 32, 256, 256)을 만들고, output token (B, T, 256)을 3-layer MLP로 길이 32 vector로 바꾼 뒤 위치마다 dot product를 한다.
MLP의 hidden 크기(256)와 activation(ReLU), bias 여부는 이 책이 고른 값이다. weight는 무작위이고 숫자의 뜻은 없다. shape만 본다.
그대로 실행하면 단계별 shape, parameter 수, einsum과 다른 두 계산의 최대 차이를 출력한다.
"""
import torch
from torch import nn

torch.manual_seed(0)
B, T, D, C_UP = 1, 4, 256, 32                               # batch, output token 수, embedding 차원, 키운 뒤 channel
upscale = nn.Sequential(nn.ConvTranspose2d(D, 64, 2, stride=2), nn.GELU(),
                        nn.ConvTranspose2d(64, C_UP, 2, stride=2), nn.GELU())
mlp = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D), nn.ReLU(), nn.Linear(D, C_UP))

emb = torch.randn(B, D, 64, 64)                             # mask decoder의 두 block을 지난 image embedding이라고 치자
tokens = torch.randn(B, T, D)                               # 같은 block을 지난 output token T개라고 치자
with torch.no_grad():
    up = upscale(emb)                                       # (B, 32, 256, 256)
    w = mlp(tokens)                                         # (B, T, 32): token마다 위치 공통의 linear classifier weight
    masks = torch.einsum("btc,bchw->bthw", w, up)           # (B, T, 256, 256): 위치마다 dot product
    loop = torch.stack([(w[:, t, :, None, None] * up).sum(1) for t in range(T)], 1)
    mm = (w @ up.flatten(2)).view(B, T, 256, 256)           # matrix 곱으로: (B, T, 32) @ (B, 32, 65536)
print("image embedding", tuple(emb.shape), "→ 4배 키운 embedding", tuple(up.shape))
print("output token", tuple(tokens.shape), "→ MLP 출력", tuple(w.shape), "→ mask logit", tuple(masks.shape))
print("parameter: upscaling", sum(p.numel() for p in upscale.parameters()), "· MLP", sum(p.numel() for p in mlp.parameters()))
print("einsum과 token별 합의 최대 차이", (masks - loop).abs().max().item(), "· matrix 곱과의 최대 차이", (masks - mm).abs().max().item())
y, x = 100, 37
print(f"위치 ({y}, {x})의 mask logit = token vector와 그 위치 embedding의 dot product:",
      torch.allclose(masks[0, :, y, x], w[0] @ up[0, :, y, x], atol=1e-5))
w2 = w.clone()
w2[:, 0] = -w2[:, 0]                                        # token 하나만 바꾸면 그 mask만 바뀐다(weight는 그대로)
masks2 = torch.einsum("btc,bchw->bthw", w2, up)
print("token 0만 부호를 바꿨을 때 바뀐 mask 번호", [t for t in range(T) if not torch.equal(masks2[:, t], masks[:, t])])
