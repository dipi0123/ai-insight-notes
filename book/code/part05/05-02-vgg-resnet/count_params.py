"""5.2장 §2·§5·§6: VGG-16, ResNet-18/34/50과 block 몇 가지의 parameter 수와 곱셈 수를 센다.

모델은 meta device에 만들어 weight 값을 만들지 않는다(shape만 있다). 곱셈 수는 Conv2d와 Linear만 센다.
출력 원소 하나마다 C_in/groups × k_H × k_W번(Linear는 입력 수번) 곱하고, BN·ReLU·덧셈·pooling은 세지 않는다.
"""
import torch
from torch import nn

VGG_D = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]


def vgg16():                                            # Simonyan·Zisserman의 구성 D(weight layer 16개)
    layers, c = [], 3
    for v in VGG_D:
        if v == "M":
            layers.append(nn.MaxPool2d(2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
            c = v
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(512 * 7 * 7, 4096), nn.ReLU(),
                         nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 1000))


def conv_bn(c_in, c_out, k, stride=1):
    return [nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False), nn.BatchNorm2d(c_out)]


class Basic(nn.Module):                                 # 3×3 두 개, 입력을 더한 뒤 ReLU
    expansion = 1

    def __init__(self, c_in, c, stride=1, stride_in_1x1=False):
        super().__init__()
        self.f = nn.Sequential(*conv_bn(c_in, c, 3, stride), nn.ReLU(), *conv_bn(c, c, 3))
        self.short = nn.Identity() if stride == 1 and c_in == c else nn.Sequential(*conv_bn(c_in, c, 1, stride))

    def forward(self, x):
        return torch.relu(self.f(x) + self.short(x))


class Bottleneck(nn.Module):                            # 1×1로 줄이고 3×3, 1×1로 4배로 되돌린다
    expansion = 4

    def __init__(self, c_in, c, stride=1, stride_in_1x1=False):
        super().__init__()
        s1, s3 = (stride, 1) if stride_in_1x1 else (1, stride)
        self.f = nn.Sequential(*conv_bn(c_in, c, 1, s1), nn.ReLU(), *conv_bn(c, c, 3, s3), nn.ReLU(),
                               *conv_bn(c, 4 * c, 1))
        self.short = (nn.Identity() if stride == 1 and c_in == 4 * c
                      else nn.Sequential(*conv_bn(c_in, 4 * c, 1, stride)))

    def forward(self, x):
        return torch.relu(self.f(x) + self.short(x))


def resnet(block, counts, stride_in_1x1=False):
    layers = [*conv_bn(3, 64, 7, 2), nn.ReLU(), nn.MaxPool2d(3, stride=2, padding=1)]   # conv1, pool
    c_in = 64
    for i, (c, n) in enumerate(zip([64, 128, 256, 512], counts)):                        # conv2_x ~ conv5_x
        for j in range(n):
            stride = 2 if i > 0 and j == 0 else 1
            layers.append(block(c_in, c, stride, stride_in_1x1))
            c_in = c * block.expansion
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, 1000))


def count(model, shape):
    """(parameter 수, 곱셈 수). 곱셈은 Conv2d·Linear의 출력 원소 수 × 출력 원소 하나의 곱셈 수."""
    mults = []

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            per = m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
        else:
            per = m.in_features
        mults.append(out[0].numel() * per)              # batch 첫 원소 하나

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model.eval()(torch.zeros(1, *shape, device="meta"))
    for h in hs:
        h.remove()
    return sum(p.numel() for p in model.parameters()), sum(mults)


def main():
    with torch.device("meta"):
        print("[§2 VGG 구성 D, 224×224×3 입력]")
        v = vgg16()
        convs = [m for m in v if isinstance(m, nn.Conv2d)]
        fcs = [m for m in v if isinstance(m, nn.Linear)]
        n = lambda m: sum(p.numel() for p in m.parameters())
        for i, m in enumerate(convs + fcs, 1):
            kind = f"conv {m.in_channels}->{m.out_channels}" if isinstance(m, nn.Conv2d) else f"fc {m.in_features}->{m.out_features}"
            print(f"  layer {i:2d} {kind:16s} parameter {n(m):>11,}")
        p, mult = count(v, (3, 224, 224))
        n_conv, n_fc = sum(n(m) for m in convs), sum(n(m) for m in fcs)
        print(f"  conv 합 {n_conv:,}, fc 합 {n_fc:,}, 전체 {p:,}, fc 몫 {n_fc / p:.4f}, 첫 fc 몫 {n(fcs[0]) / p:.4f}")
        print(f"  곱셈 수 {mult:,} ({mult / 1e9:.2f} ×10⁹)")
        _, mult_feat = count(nn.Sequential(*list(v)[:31]), (3, 224, 224))   # conv·ReLU 26개와 pooling 5개
        print(f"  그중 conv 곱셈 {mult_feat:,}, fc 곱셈 {mult - mult_feat:,}")

        print("[§5 ResNet, 224×224×3 입력. He 등 Table 1의 FLOPs(multiply-add): 18층 1.8, 34층 3.6, 50층 3.8 ×10⁹]")
        for name, model in [("ResNet-18", resnet(Basic, [2, 2, 2, 2])), ("ResNet-34", resnet(Basic, [3, 4, 6, 3])),
                            ("ResNet-50(stride를 3×3에)", resnet(Bottleneck, [3, 4, 6, 3])),
                            ("ResNet-50(stride를 첫 1×1에)", resnet(Bottleneck, [3, 4, 6, 3], stride_in_1x1=True))]:
            p, mult = count(model, (3, 224, 224))
            weighted = sum(1 for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
            short = sum(1 for m in model.modules() if isinstance(m, nn.Sequential) and len(m) == 2
                        and isinstance(m[0], nn.Conv2d) and m[0].kernel_size == (1, 1))
            print(f"  {name:28s} parameter {p:>11,}  곱셈 {mult / 1e9:.2f} ×10⁹  "
                  f"Conv2d·Linear {weighted}개(그중 projection shortcut {short}개)")

        print("[§5 block 하나, 56×56]")
        for name, blk, shape in [("basic 64-d", Basic(64, 64), (64, 56, 56)),
                                 ("bottleneck 256-d", Bottleneck(256, 64), (256, 56, 56))]:
            p, mult = count(blk, shape)
            w = sum(m.weight.numel() for m in blk.modules() if isinstance(m, nn.Conv2d))
            print(f"  {name:18s} parameter {p:,} (conv weight {w:,}, BN {p - w:,})  곱셈 {mult:,}")
        proj = nn.Conv2d(256, 256, 1, bias=False)
        print(f"  bottleneck의 identity를 1×1 projection(256->256)으로 바꾸면 weight {proj.weight.numel():,}, "
              f"곱셈 {count(proj, (256, 56, 56))[1]:,}")

        print("[§6 C = 64, k = 3, 14×14, stride 1, padding 1, bias 없음]")
        C, k, H = 64, 3, 14
        std = nn.Conv2d(C, C, k, padding=1, bias=False)
        dw = nn.Conv2d(C, C, k, padding=1, groups=C, bias=False)
        pw = nn.Conv2d(C, C, 1, bias=False)
        (ps, ms), (pd, md), (pp, mp) = count(std, (C, H, H)), count(dw, (C, H, H)), count(pw, (C, H, H))
        print(f"  보통 parameter {ps:,} 곱셈 {ms:,} | 식 C·C·k² = {C * C * k * k:,}, ×H² = {C * C * k * k * H * H:,}")
        print(f"  depthwise parameter {pd:,} 곱셈 {md:,} | pointwise parameter {pp:,} 곱셈 {mp:,}")
        print(f"  depthwise separable 합 parameter {pd + pp:,} 곱셈 {md + mp:,}, 비 {(pd + pp) / ps:.4f}, "
              f"1/C + 1/k² = {1 / C + 1 / k**2:.4f}")
        t, d1, d2 = 6, 64, 64
        inv = nn.Sequential(*conv_bn(d1, t * d1, 1), nn.ReLU6(),
                            nn.Conv2d(t * d1, t * d1, k, padding=1, groups=t * d1, bias=False),
                            nn.BatchNorm2d(t * d1), nn.ReLU6(), *conv_bn(t * d1, d2, 1))
        p, mult = count(inv, (d1, H, H))
        w = sum(m.weight.numel() for m in inv.modules() if isinstance(m, nn.Conv2d))
        print(f"  inverted residual 64 -> {t * d1} -> 64: conv weight {w:,} (BN 포함 parameter {p:,}), 곱셈 {mult:,}, "
              f"Sandler 식 h·w·d′·t(d′ + k² + d″) = {H * H * d1 * t * (d1 + k * k + d2):,}")
        p, mult = count(Basic(64, 64), (64, H, H))
        print(f"  비교: basic block 64-d, 14×14: 곱셈 {mult:,}")


if __name__ == "__main__":
    main()
