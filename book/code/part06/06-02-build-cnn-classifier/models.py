"""6.2장 §3: 크기를 맞춘 두 CNN, VGG형 w=16과 ResNet-8.

그대로 실행하면 stage마다의 출력 shape와 parameter 수(손 계산과 numel)를 출력한다.
"""
import torch
from torch import nn


def conv_bn_relu(c_in, c_out, stride=1):
    return [nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]


def vgg_small(w=16, K=10):
    """3×3 conv 두 개씩 세 stage(w, 2w, 4w channel), stage 끝마다 2×2 max pooling, GAP, linear."""
    layers, c = [], 3
    for c_out in (w, 2 * w, 4 * w):
        layers += conv_bn_relu(c, c_out) + conv_bn_relu(c_out, c_out) + [nn.MaxPool2d(2)]
        c = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, K))


class BasicBlock(nn.Module):
    """3×3 conv-BN-ReLU-conv-BN에 shortcut을 더한 뒤 ReLU(5.2장 §5). shape가 바뀌면 1×1 projection."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(*conv_bn_relu(c_in, c_out, stride),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        same = stride == 1 and c_in == c_out
        self.shortcut = nn.Identity() if same else nn.Sequential(
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))


def resnet_small(n=1, K=10):
    """He 등 CIFAR 구성의 6n+2층 꼴: stem 16, stage 16·32·64에 basic block n개씩, GAP, linear. n = 1이면 ResNet-8."""
    layers, c = conv_bn_relu(3, 16), 16
    for c_out, stride in ((16, 1), (32, 2), (64, 2)):
        for k in range(n):
            layers.append(BasicBlock(c, c_out, stride if k == 0 else 1))
            c = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, K))


def build(arch, seed):
    torch.manual_seed(seed)                                  # 바로 뒤에 만든다: 같은 seed면 같은 초기값
    return vgg_small() if arch == "vgg" else resnet_small()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def by_hand():
    """bias 없는 3×3 conv: 9·c_in·c_out, BN: 2·c, 1×1 conv: c_in·c_out, Linear(64, 10): 650."""
    conv = lambda a, b: 9 * a * b
    vgg = sum(conv(a, b) + 2 * b for a, b in [(3, 16), (16, 16), (16, 32), (32, 32), (32, 64), (64, 64)]) + 64 * 10 + 10
    blocks = [(16, 16, False), (16, 32, True), (32, 64, True)]
    res = conv(3, 16) + 2 * 16 + 64 * 10 + 10
    for a, b, proj in blocks:
        res += conv(a, b) + 2 * b + conv(b, b) + 2 * b + ((a * b + 2 * b) if proj else 0)
    return vgg, res


if __name__ == "__main__":
    x = torch.zeros(2, 3, 32, 32)
    for arch in ("vgg", "resnet8"):
        m = build(arch, 5).eval()
        h, shapes = x, []
        for layer in m:
            h = layer(h)
            if isinstance(layer, (nn.MaxPool2d, BasicBlock, nn.AdaptiveAvgPool2d, nn.Linear)):
                shapes.append(tuple(h.shape[1:]))
        print(arch, "stage별 출력", shapes)
    vgg_h, res_h = by_hand()
    print("parameter 수 vgg", n_params(build("vgg", 5)), "손 계산", vgg_h)
    print("parameter 수 resnet8", n_params(build("resnet8", 5)), "손 계산", res_h)
    r = resnet_small()
    print("resnet8 shortcut parameter", sum(n_params(b.shortcut) for b in r if isinstance(b, BasicBlock)))
    print("resnet20(n=3) parameter", n_params(resnet_small(3)))
