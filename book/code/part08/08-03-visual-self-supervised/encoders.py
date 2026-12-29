"""8.3장 §3~§6: 실험이 쓰는 encoder와 projector.

- cnn_encoder: Conv 32-64-128 + BN + ReLU, MaxPool 둘, global average pooling(5.2장 §2.3) → (B, 128)
- mlp: projector(SimCLR)와 head(DINO). hidden layer 하나인 MLP
- PatchEncoder: 6.3장 vit.py의 ViT를 그대로 만들어 patch·pos·encoder만 쓴다. class token과 head는 쓰지 않는다.
  pos는 class token 자리(0행)를 빼고 patch 자리 49행만 더한다. feature는 마지막 LayerNorm 뒤 patch token 평균이다.
"""
from torch import nn

from vit import ViT


def cnn_encoder():
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*block(1, 32), nn.MaxPool2d(2), *block(32, 64), nn.MaxPool2d(2), *block(64, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten())


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class PatchEncoder(nn.Module):
    """ViT의 patch embedding·position embedding·Transformer encoder. 입력 patch 일부만 넣을 수 있다."""

    def __init__(self):
        super().__init__()
        vit = ViT(size=28, patch=4, D=64, depth=4, n_h=4, d_ff=256, n_class=10, in_ch=1)
        self.patch, self.pos, self.encoder = vit.patch, vit.pos, vit.encoder   # cls·head는 버린다
        self.D, self.N = 64, 49

    def tokens(self, x):                                  # (B, 1, 28, 28) → (B, 49, 64), 위치 정보를 더한 patch token
        return self.patch(x).flatten(2).transpose(1, 2) + self.pos[:, 1:]

    def forward(self, z):                                 # z: (B, n, 64), 보이는 patch token만 넣어도 된다
        return self.encoder(z)

    def features(self, x):                                # probe용: 모든 patch를 넣고 patch token 평균
        return self.encoder(self.tokens(x)).mean(1)


def count(m):
    return sum(p.numel() for p in m.parameters())

