"""6.7장 §2: 작은 backbone을 encoder로 쓰는 encoder-decoder. 픽셀마다 class 점수를 낸다.

encoder는 6.4장 작은 backbone의 C0~C3(stride 1·2·4·8)이고, decoder는 2배 upsampling을 세 번 해서 64×64로 돌아온다.
단계마다 [upsampling] → [skip이면 같은 해상도의 encoder feature를 channel 축으로 이어 붙이기] → 3×3 conv + BN + ReLU다.
  up="nearest"   nearest 2배 + 1×1 conv로 channel을 맞춘다(parameter는 1×1 conv에만)
  up="transpose" transposed convolution(kernel 2, stride 2)이 해상도와 channel을 함께 바꾼다
  skip=False     encoder feature를 이어 붙이지 않는다(C3에서 출발한 정보만 올라온다)
6.8장은 이 파일을 고치지 않고 복사해 쓴다. 이 파일은 같은 폴더의 backbone.py만 import한다.
그대로 실행하면 세 조건의 단계별 shape와 parameter 수를 출력한다.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from backbone import SmallBackbone                          # noqa: E402

ENC_CHANNELS = (16, 32, 64, 128)                            # C0~C3
DEC_CHANNELS = (64, 32, 16)                                 # 8→16, 16→32, 32→64 단계의 출력 channel
CONDITIONS = {"a": ("nearest", True), "b": ("transpose", True), "c": ("nearest", False)}
NAMES = {"a": "(가) nearest + 1×1, skip", "b": "(나) transposed conv, skip", "c": "(다) nearest + 1×1, skip 없음"}


class Up(nn.Module):
    """해상도를 2배로 키우고 channel을 c_in → c_out으로 바꾼다."""

    def __init__(self, c_in, c_out, mode):
        super().__init__()
        self.mode = mode
        if mode == "nearest":
            self.proj = nn.Conv2d(c_in, c_out, 1, bias=False)
        else:
            self.proj = nn.ConvTranspose2d(c_in, c_out, 2, stride=2, bias=False)

    def forward(self, x):
        if self.mode == "nearest":
            x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.proj(x)


class DecoderStage(nn.Module):
    def __init__(self, c_in, c_skip, c_out, mode, skip):
        super().__init__()
        self.up, self.skip = Up(c_in, c_out, mode), skip
        c_cat = c_out + c_skip if skip else c_out
        self.conv = nn.Sequential(nn.Conv2d(c_cat, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())

    def forward(self, x, enc):
        x = self.up(x)
        if self.skip:
            x = torch.cat([x, enc], dim=1)                     # U-Net처럼 이어 붙인다(더하지 않는다)
        return self.conv(x)


class SegNet(nn.Module):
    """입력 (B, 3, H, W) → logit (B, num_classes, H, W). H·W는 8의 배수."""

    def __init__(self, up="nearest", skip=True, num_classes=4):
        super().__init__()
        self.encoder = SmallBackbone()
        del self.encoder.c4                                     # C4는 쓰지 않는다
        c = ENC_CHANNELS
        self.dec = nn.ModuleList([DecoderStage(c[3], c[2], DEC_CHANNELS[0], up, skip),
                                  DecoderStage(DEC_CHANNELS[0], c[1], DEC_CHANNELS[1], up, skip),
                                  DecoderStage(DEC_CHANNELS[1], c[0], DEC_CHANNELS[2], up, skip)])
        self.classifier = nn.Conv2d(DEC_CHANNELS[2], num_classes, 1)

    def encode(self, x):
        feats = []
        for name in ("c0", "c1", "c2", "c3"):
            x = getattr(self.encoder, name)(x)
            feats.append(x)
        return feats                                            # [C0, C1, C2, C3]

    def forward(self, x, return_shapes=False):
        c0, c1, c2, c3 = self.encode(x)
        shapes = [("C3", tuple(c3.shape))]
        y = c3
        for stage, enc, name in zip(self.dec, (c2, c1, c0), ("16", "32", "64")):
            y = stage(y, enc)
            shapes.append((f"decoder {name}×{name}", tuple(y.shape)))
        logits = self.classifier(y)
        shapes.append(("logit", tuple(logits.shape)))
        return (logits, shapes) if return_shapes else logits


def build(cond, seed):
    """조건 cond('a'·'b'·'c')의 SegNet을 torch.manual_seed(seed) 바로 뒤에 만든다. 세 조건의 encoder 초기값이 같다."""
    up, skip = CONDITIONS[cond]
    torch.manual_seed(seed)
    return SegNet(up, skip)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    x = torch.zeros(2, 3, 64, 64)
    for cond in "abc":
        net = build(cond, 0).eval()
        _, shapes = net(x, return_shapes=True)
        dec = n_params(net.dec) + n_params(net.classifier)
        print(f"{NAMES[cond]}: encoder(C0~C3) {n_params(net.encoder):,} · decoder {dec:,} · 전체 {n_params(net):,}")
        print("   ", " → ".join(f"{n} {s}" for n, s in shapes))
        print("    단계별 decoder parameter", [n_params(s) for s in net.dec], "classifier", n_params(net.classifier))
