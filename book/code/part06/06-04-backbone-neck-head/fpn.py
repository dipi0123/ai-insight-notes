"""6.4장 §4·§5: 작은 backbone의 C2~C4 위에 FPN을 짜고, backbone + FPN + 위치마다의 head를 조립한다.

학습은 하지 않는다. 그대로 실행하면 다음을 출력한다.
  1. 2배 nearest upsampling 네 방법(scale_factor·size·nearest-exact·repeat_interleave)의 최대 차이
  2. FPN 출력 P2~P4의 shape와 parameter 수(손 계산과 numel)
  3. backbone + FPN + 모든 level이 공유하는 head의 부품별 parameter와 level별 출력 shape
  4. 합성 도형(train seed 61)의 물체 크기와 level별 stride의 비, box·mask 넓이의 최댓값
"""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from backbone import SmallBackbone, n_params                # noqa: E402
from shapes import K, TRAIN_SEED, make_shapes               # noqa: E402


class FPN(nn.Module):
    """Lin 등 §3의 FPN. feats는 해상도가 높은 것부터 [C2, C3, C4], 출력도 같은 순서의 [P2, P3, P4], 모두 d channel."""

    def __init__(self, in_channels, d):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, d, 1) for c in in_channels])        # 1×1로 channel을 d로
        self.output = nn.ModuleList([nn.Conv2d(d, d, 3, padding=1) for _ in in_channels])   # 합마다 3×3

    def forward(self, feats):
        p = self.lateral[-1](feats[-1])                        # 가장 거친 level에서 시작
        outs = [self.output[-1](p)]
        for i in range(len(feats) - 2, -1, -1):                # 한 level씩 해상도가 높은 쪽으로
            p = self.lateral[i](feats[i]) + F.interpolate(p, scale_factor=2, mode="nearest")
            outs.insert(0, self.output[i](p))
        return outs


class DenseHead(nn.Module):
    """모든 level이 공유하는 위치마다의 head: 3×3 conv + ReLU + 1×1 conv → 위치마다 A(5 + K)개 숫자."""

    def __init__(self, d, A, K):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.ReLU(), nn.Conv2d(d, A * (5 + K), 1))

    def forward(self, ps):
        return [self.net(p) for p in ps]


class Detector(nn.Module):
    """backbone(C2~C4) → neck(FPN) → head. 6.5장의 detector가 아니라 shape를 보이는 조립 예다."""

    def __init__(self, d=64, A=3, K=K):
        super().__init__()
        self.backbone = SmallBackbone()
        self.neck = FPN([64, 128, 128], d)
        self.head = DenseHead(d, A, K)

    def forward(self, x):
        f = self.backbone(x)
        return self.head(self.neck([f["c2"], f["c3"], f["c4"]]))


if __name__ == "__main__":
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    torch.manual_seed(0)
    print("1. 2배 nearest upsampling 네 방법의 최대 차이")
    for s in (4, 8):
        p = torch.randn(2, 64, s, s)
        ref = F.interpolate(p, scale_factor=2, mode="nearest")
        alts = {"size=두 배": F.interpolate(p, size=(2 * s, 2 * s), mode="nearest"),
                "nearest-exact": F.interpolate(p, scale_factor=2, mode="nearest-exact"),
                "repeat_interleave": p.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)}
        print(f"  {s}×{s} → {tuple(ref.shape[-2:])}:", {k: (v - ref).abs().max().item() for k, v in alts.items()})

    print("2. FPN(d = 64)")
    torch.manual_seed(0)
    det = Detector()
    fpn = det.neck
    feats = det.backbone(torch.zeros(2, 3, 64, 64))
    ps = fpn([feats["c2"], feats["c3"], feats["c4"]])
    for name, p in zip(("P2", "P3", "P4"), ps):
        print(f"  {name} {tuple(p.shape)}")
    lat = [n_params(m) for m in fpn.lateral]
    out = [n_params(m) for m in fpn.output]
    hand_lat = [c * 64 + 64 for c in (64, 128, 128)]
    hand_out = [9 * 64 * 64 + 64] * 3
    print(f"  lateral numel {lat} 손 계산 {hand_lat}")
    print(f"  output 3×3 numel {out} 손 계산 {hand_out}")
    print(f"  FPN 전체 numel {n_params(fpn):,} 손 계산 {sum(hand_lat) + sum(hand_out):,}")

    print("3. 조립: backbone + FPN + 공유 head(A = 3, K = 3)")
    outs = det(torch.zeros(2, 3, 64, 64))
    parts = {"backbone": n_params(det.backbone), "neck(FPN)": n_params(det.neck), "head": n_params(det.head)}
    total = sum(parts.values())
    for k, v in parts.items():
        print(f"  {k} {v:,} ({v / total:.3f})")
    print(f"  전체 {total:,} = numel {n_params(det):,}")
    print("  head 손 계산", f"{9 * 64 * 64 + 64 + 64 * 24 + 24:,}")
    cells = 0
    for name, o in zip(("P2", "P3", "P4"), outs):
        cells += o.shape[-1] * o.shape[-2]
        print(f"  {name} 출력 {tuple(o.shape)}")
    print(f"  위치 {cells}개 × anchor 3 = 예측 {cells * 3}개, 예측 하나에 숫자 {5 + K}개")
    print("  C4 parameter(이 조립에서 FPN이 C4를 쓴다)", f"{n_params(det.backbone.c4):,}")

    print("4. 합성 도형(train seed 61, 4,000장)의 물체 크기")
    t = time.perf_counter()
    d = make_shapes(4000, TRAIN_SEED)
    b = torch.cat(d["boxes"])
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    side = (w * h).sqrt()
    qs = torch.tensor([0.1, 0.5, 0.9])
    print("  물체", len(b), "개, √(wh) 10·50·90% 분위", [round(v, 2) for v in torch.quantile(side, qs).tolist()])
    for s in (4, 8, 16):
        print(f"  √(wh) / stride {s}: 10·50·90% 분위", [round(v, 2) for v in torch.quantile(side / s, qs).tolist()])
    mask_area = torch.cat([m.flatten(1).sum(1) for m in d["masks"]])
    print("  box 넓이 최댓값", int((w * h).max()), "· mask 넓이 최댓값", int(mask_area.max()),
          "· box 폭·높이 최댓값", int(w.max()), int(h.max()), "· COCO small 경계 32² =", 32 * 32)
    print(f"시간: 데이터 생성 {time.perf_counter() - t:.1f}초")
