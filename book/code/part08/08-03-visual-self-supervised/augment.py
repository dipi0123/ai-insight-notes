"""8.3장 §1·§6: 한 이미지에서 두 view를 만드는 augmentation.

6.1장 §4.2와 같은 affine_grid·grid_sample 꼴이다. 무작위 값은 모두 CPU의 torch.Generator로 뽑아 장치로 옮기므로,
같은 seed면 MPS에서도 같은 변환이 나온다.
- 회전 ±20°, 크기 0.8~1.2배, 이동은 normalize한 좌표로 ±0.2(이미지 폭의 ±10%, 약 ±2.8픽셀)
- 이미지마다 50% 확률로 0.1 × N(0, 1) noise
"""
import math

import torch
import torch.nn.functional as F


def augment(x, g):
    """x: (B, 1, 28, 28). 이미지마다 다른 affine과 noise를 건 사본을 돌려준다."""
    B = len(x)
    ang = (torch.rand(B, generator=g) * 2 - 1) * math.radians(20)
    scale = 1 + (torch.rand(B, generator=g) * 2 - 1) * 0.2
    shift = (torch.rand(B, 2, generator=g) * 2 - 1) * 0.2
    noise_on = torch.rand(B, generator=g) < 0.5
    noise = torch.randn(x.shape, generator=g) * 0.1
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = torch.cos(ang) / scale                  # theta는 출력 좌표를 입력 좌표로 보낸다
    theta[:, 0, 1] = -torch.sin(ang) / scale                 # 그래서 1/scale을 곱하면 이미지가 scale배로 보인다
    theta[:, 1, 0] = torch.sin(ang) / scale
    theta[:, 1, 1] = torch.cos(ang) / scale
    theta[:, :, 2] = shift
    dev = x.device
    grid = F.affine_grid(theta.to(dev), list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out + noise.to(dev) * noise_on.to(dev)[:, None, None, None]


if __name__ == "__main__":
    g = torch.Generator().manual_seed(5)
    x = torch.zeros(4, 1, 28, 28)
    x[:, :, 10:18, 12:16] = 1.0
    v1, v2 = augment(x, g), augment(x, g)
    print(tuple(v1.shape), round((v1 - v2).abs().mean().item(), 4))
