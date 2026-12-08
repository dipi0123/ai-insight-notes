"""6.1장 §2: 크기를 줄이는 방식마다 가는 획과 촘촘한 줄무늬가 어떻게 남는지 재고, 해상도별 곱셈 수를 센다.

무작위 수도 내려받기도 없다. --json 파일을 주면 장의 그림(줄무늬 축소)에 쓴 값을 쓴다.
"""
import argparse
import json
import math

import torch
import torch.nn.functional as F
from torch import nn

METHODS = {                                             # 이름: F.interpolate 인자
    "nearest": {"mode": "nearest"},
    "nearest-exact": {"mode": "nearest-exact"},
    "bilinear": {"mode": "bilinear", "antialias": False},
    "bilinear+antialias": {"mode": "bilinear", "antialias": True},
    "area": {"mode": "area"},
}


def line_image(c, size=28):                             # 열 c에만 값 1인 세로 획 하나
    x = torch.zeros(1, 1, size, size)
    x[..., c] = 1.0
    return x


def chirp(width=96, height=8):                          # 오른쪽으로 갈수록 촘촘해지는 세로 줄무늬
    col = torch.arange(width) + 0.5                     # 픽셀 중심
    v = 0.5 + 0.5 * torch.cos(math.pi * col ** 2 / (2 * width))   # 오른쪽 끝에서 2픽셀 주기
    return v.expand(1, 1, height, width).clone()


def count_mults(model, size, ch=1):                           # Conv2d·Linear의 곱셈을 hook으로 센다
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += out.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1]
        else:
            total += out.numel() * m.in_features
    hs = [m.register_forward_hook(hook) for m in model if isinstance(m, (nn.Conv2d, nn.Linear))]
    model(torch.zeros(1, ch, size, size))
    for h in hs:
        h.remove()
    return total


def make_cnn(size):                                     # 5.1장 §7의 CNN, 마지막 Linear 입력만 해상도에 맞춘다
    s = size // 2 // 2
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * s * s, 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓸 값을 쓸 파일")
    args = ap.parse_args()
    print("torch", torch.__version__)

    print("[1] 1픽셀 세로 획을 28 → 7로 줄인 뒤 출력의 최댓값과 합(열 c = 0~27)")
    for name, kw in METHODS.items():
        mx = [F.interpolate(line_image(c), size=(7, 7), **kw).max().item() for c in range(28)]
        sm = [F.interpolate(line_image(c), size=(7, 7), **kw).sum().item() for c in range(28)]
        print(f"  {name:19s} c=12~15 최댓값 " + " ".join(f"{v:.4f}" for v in mx[12:16])
              + f" | 모든 c에서 최댓값 {min(mx):.4f}~{max(mx):.4f}, 합 {min(sm):.4f}~{max(sm):.4f}"
              + f", 획이 사라진(최댓값 0) c {sum(v == 0 for v in mx)}개")

    print("[2] 1픽셀 줄무늬(0, 1, 0, 1, …)를 28 → 14로 정확히 반으로 줄인 값")
    stripes = (torch.arange(28) % 2).float().expand(1, 1, 28, 28).clone()
    for name, kw in METHODS.items():
        y = F.interpolate(stripes, size=(14, 14), **kw)[0, 0, 0]
        print(f"  {name:19s} 첫 행 앞 6칸 {[round(v, 4) for v in y[:6].tolist()]}, 범위 {y.min().item():.4f}~{y.max().item():.4f}")

    print("[3] 촘촘해지는 줄무늬 96 → 24(4분의 1). 열 c의 주기는 192/c픽셀이라, 입력 열 24(출력 열 6)부터는"
          " 출력이 담을 수 있는 가장 짧은 주기 8픽셀(출력 두 칸)보다 촘촘하다")
    x = chirp()
    rec = {"input": x[0, 0, 0].tolist(), "out": {}, "limit_col": 24}
    for name, kw in METHODS.items():
        y = F.interpolate(x, size=(2, 24), **kw)[0, 0, 0]
        rec["out"][name] = y.tolist()
        right = y[6:]
        print(f"  {name:19s} 출력 열 6~23의 범위 {right.min().item():.4f}~{right.max().item():.4f}"
              f" (입력 열 24~95의 평균 {x[0, 0, 0, 24:].mean().item():.4f})")

    print("[4] 5.1장 CNN의 이미지 한 장 곱셈 수와 parameter 수")
    for size in (28, 14, 7):
        m = make_cnn(size)
        print(f"  해상도 {size}: 곱셈 {count_mults(m, size)}, parameter {sum(p.numel() for p in m.parameters())}")
    conv = nn.Conv2d(3, 64, 3, padding=1)
    for size in (224, 448):
        print(f"  Conv2d(3, 64, 3, padding=1) 입력 {size}×{size}: 곱셈 {count_mults(nn.Sequential(conv), size, ch=3)}"
              f", parameter {sum(p.numel() for p in conv.parameters())}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rec, f)


if __name__ == "__main__":
    main()
