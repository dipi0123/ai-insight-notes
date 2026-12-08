"""6.7장 §3: RoIAlign을 PyTorch만으로(F.grid_sample) 짜고 손 계산·반복문 구현과 대조한다. mask를 box 크기로 되돌려 본다.

좌표 약속: 이미지와 feature map 모두 픽셀(칸) j가 [j, j + 1)을 덮고 중심이 j + 0.5다(6.5장 §1.2의 약속).
표본 위치는 torchvision 소스의 식, RoI 시작 + bin 번호 × bin 크기 + (i + 0.5) × bin 크기 / 표본 수를 따른다.
이 좌표에서 grid_sample(align_corners=False)로 읽으면 torchvision roi_align의 aligned=True와 같은 위치를 읽는다.
그대로 실행하면 (1) 손 계산 (2) 반올림 판과의 비교 (3) 반복문 구현과의 최대 차이 (4) test mask의 m × m 왕복 IoU를 출력한다.
"""
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shapes import TEST_SEED, make_shapes                  # noqa: E402


def roi_align(feat, boxes, out, scale, sr):
    """feat (C, H, W), boxes (K, 4) 이미지 좌표 xyxy → (K, C, out, out). bin마다 sr × sr 표본의 평균."""
    C, H, W = feat.shape
    t = (torch.arange(out * sr, dtype=feat.dtype) + 0.5) / (out * sr)   # bin을 sr칸씩 나눈 칸의 중심, 0~1
    b = boxes * scale                                                     # 반올림하지 않는다
    xs = b[:, 0:1] + t * (b[:, 2:3] - b[:, 0:1])                          # (K, out·sr) feature map 좌표
    ys = b[:, 1:2] + t * (b[:, 3:4] - b[:, 1:2])
    gx = (2 * xs / W - 1)[:, None, :].expand(-1, out * sr, -1)            # grid_sample의 [-1, 1] 좌표
    gy = (2 * ys / H - 1)[:, :, None].expand(-1, -1, out * sr)
    grid = torch.stack([gx, gy], -1)                                      # (K, out·sr, out·sr, 2), 마지막 축 (x, y)
    s = F.grid_sample(feat.expand(len(boxes), -1, -1, -1), grid, mode="bilinear", align_corners=False)
    return F.avg_pool2d(s, sr)


def bilinear(feat, y, x):
    """칸 중심 좌표 (y, x)의 bilinear 값. 칸 i의 값이 i + 0.5에 있다(안쪽 점만)."""
    y, x = y - 0.5, x - 0.5                                               # torchvision 소스의 index 좌표
    y0, x0 = math.floor(y), math.floor(x)
    ly, lx = y - y0, x - x0
    return ((1 - ly) * (1 - lx) * feat[:, y0, x0] + (1 - ly) * lx * feat[:, y0, x0 + 1]
            + ly * (1 - lx) * feat[:, y0 + 1, x0] + ly * lx * feat[:, y0 + 1, x0 + 1])


def roi_align_loop(feat, box, out, scale, sr):
    """torchvision 소스(_roi_align)의 표본 식을 반복문으로 그대로 옮긴 판. 대조용."""
    x1, y1, x2, y2 = [float(v) * scale for v in box]
    bw, bh = (x2 - x1) / out, (y2 - y1) / out
    res = torch.zeros(feat.shape[0], out, out, dtype=torch.float64)
    for p in range(out):
        for q in range(out):
            acc = 0
            for iy in range(sr):
                for ix in range(sr):
                    yy = y1 + p * bh + (iy + 0.5) * bh / sr
                    xx = x1 + q * bw + (ix + 0.5) * bw / sr
                    acc = acc + bilinear(feat.double(), yy, xx)
            res[:, p, q] = acc / (sr * sr)
    return res


def roi_pool_rounded(feat, box, out, stride):
    """He 등이 설명한 반올림([x/16])을 따른 단순한 판: box 경계를 가장 가까운 칸 경계로 반올림하고 bin마다 max."""
    x1, y1, x2, y2 = [round(float(v) / stride) for v in box]
    res = torch.zeros(feat.shape[0], out, out)
    for p in range(out):
        for q in range(out):
            ya, yb = y1 + math.floor(p * (y2 - y1) / out), y1 + math.ceil((p + 1) * (y2 - y1) / out)
            xa, xb = x1 + math.floor(q * (x2 - x1) / out), x1 + math.ceil((q + 1) * (x2 - x1) / out)
            res[:, p, q] = feat[:, ya:yb, xa:xb].amax((1, 2))
    return res, (x1 * stride, y1 * stride, x2 * stride, y2 * stride)


def paste(mask_mm, box, size=64):
    """m × m mask 확률을 box 크기로 bilinear interpolate하고 0.5로 이진화해 이미지 크기 mask에 붙인다."""
    x1, y1, x2, y2 = [int(v) for v in box]
    m = F.interpolate(mask_mm[None, None], size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)[0, 0]
    full = torch.zeros(size, size, dtype=torch.bool)
    full[y1:y2, x1:x2] = m >= 0.5
    return full


if __name__ == "__main__":
    t0 = time.perf_counter()
    # (1) 손 계산: stride 16, 칸 (i, j)의 값 = 그 칸 중심의 이미지 x좌표 16j + 8
    stride = 16
    feat = (16 * torch.arange(8.0) + 8).expand(1, 8, 8).clone()           # (C = 1, 8, 8)
    box = torch.tensor([[37.0, 37.0, 101.0, 101.0]])
    print("손 계산 box", box[0].tolist(), "stride", stride)
    print("  RoIAlign 2×2(표본 2×2)", roi_align(feat, box, 2, 1 / stride, 2)[0, 0].tolist())
    print("  RoIAlign 2×2(표본 1×1)", roi_align(feat, box, 2, 1 / stride, 1)[0, 0].tolist())
    pooled, qbox = roi_pool_rounded(feat, box[0], 2, stride)
    print("  반올림 판 2×2(max)", pooled[0].tolist(), "반올림한 box", qbox)
    xs = torch.arange(0, 64 * 16 + 1) / 4                                 # 0.25픽셀 간격의 좌표
    print("  stride 16에서 반올림으로 생기는 경계 어긋남의 최대(픽셀)", (torch.round(xs / 16) * 16 - xs).abs().max().item())
    # (2) 반복문 구현과의 대조: 무작위 feature, feature map 안쪽 box
    g = torch.Generator().manual_seed(0)
    feat = torch.randn(2, 16, 16, generator=g)
    worst = 0.0
    for _ in range(200):
        x1, y1 = torch.empty(2).uniform_(8, 120, generator=g).tolist()   # 이미지 좌표, stride 8 → feature 16×16
        w, h = torch.empty(2).uniform_(4, 60, generator=g).tolist()
        b = torch.tensor([[x1, y1, min(x1 + w, 124.0), min(y1 + h, 124.0)]])
        for out in (7, 14):
            for sr in (1, 2, 4):
                diff = (roi_align(feat, b, out, 1 / 8, sr)[0].double() - roi_align_loop(feat, b[0], out, 1 / 8, sr)).abs().max()
                worst = max(worst, diff.item())
    print("grid_sample 판과 반복문 판의 최대 차이(box 200개 × 출력 7·14 × 표본 1·2·4)", worst)
    # (3) mask 왕복: 정답 mask → 정답 box로 m × m target → box 크기로 되돌려 0.5 이진화
    te = make_shapes(500, TEST_SEED)
    for m in (28, 14, 7):
        ious = []
        for masks, boxes in zip(te["masks"], te["boxes"]):
            for mk, bx in zip(masks, boxes):
                target = roi_align(mk.float()[None], bx[None], m, 1.0, 2)[0, 0]
                back = paste(target, bx)
                ious.append(((back & mk).sum() / (back | mk).sum()).item())
        v = torch.tensor(ious)
        print(f"m = {m}: test 정답 mask {len(v)}개의 왕복 IoU 평균 {v.mean():.5f} · 최소 {v.min():.4f} · "
              f"1.0인 비율 {(v == 1).float().mean():.4f}")
    print(f"시간: {time.perf_counter() - t0:.1f}초")
