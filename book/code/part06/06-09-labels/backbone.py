"""6.4장 §2: 6부가 끝까지 쓰는 작은 backbone. 이 파일이 backbone의 본 정의다.

stem(C0)과 5.2장 §5.2의 basic block 넷(C1~C4)으로 stride 1·2·4·8·16의 feature map을 dict로 돌려준다.
뒤 장은 이 파일을 고치지 않고 복사해 쓴다. 그대로 실행하면 stage별 shape와 parameter 수(손 계산과 numel),
receptive field(식과 gradient로 잰 값), 같은 seed로 만든 초기 weight의 sha256을 출력한다.
"""
import hashlib

import torch
from torch import nn


class BasicBlock(nn.Module):
    """5.2장 §5.2와 같은 block: 3×3 conv-BN-ReLU-conv-BN에 shortcut을 더한 뒤 ReLU."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        same = stride == 1 and c_in == c_out
        self.shortcut = nn.Identity() if same else nn.Sequential(   # shape가 바뀌면 1×1 projection
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))


class SmallBackbone(nn.Module):
    """입력 (B, 3, H, W) → {"c0": (B, 16, H, W), "c1": (B, 32, H/2, W/2), …, "c4": (B, 128, H/16, W/16)}."""

    CHANNELS = (16, 32, 64, 128, 128)

    def __init__(self):
        super().__init__()
        self.c0 = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())   # stem
        self.c1 = BasicBlock(16, 32, 2)
        self.c2 = BasicBlock(32, 64, 2)
        self.c3 = BasicBlock(64, 128, 2)
        self.c4 = BasicBlock(128, 128, 2)

    def forward(self, x):
        out = {}
        for name in ("c0", "c1", "c2", "c3", "c4"):
            x = out[name] = getattr(self, name)(x)
        return out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def block_params(c_in, c_out):
    """stride 2 basic block의 손 계산: 3×3 conv 둘 + 1×1 shortcut + BN 셋의 γ·β."""
    return 9 * c_in * c_out + 9 * c_out * c_out + c_in * c_out + 3 * 2 * c_out


def rf_formula():
    """5.1장 §5의 식 r_l = r_(l-1) + (k_l - 1) × (앞 stride의 곱)을 주 경로의 3×3 conv를 따라 센다."""
    layers = [("c0", 3, 1)] + [(f"c{i}", k, s) for i in range(1, 5) for k, s in ((3, 2), (3, 1))]
    r, jump, out = 1, 1, {}
    for name, k, s in layers:
        r, jump = r + (k - 1) * jump, jump * s
        out[name] = (r, jump)                                  # 같은 stage의 마지막 layer 값이 남는다
    return out


def rf_measured(size=160):
    """출력 가운데 한 칸만 backward해 입력 gradient가 0이 아닌 행의 폭을 잰다(5.1장 §5의 방법).

    값이 서로 지워지지 않게 conv weight를 모두 양수 1/(C_in·k²)로 두고, BN은 eval mode(저장된 통계 0·1)로 둔다.
    입력도 양수라 모든 ReLU가 값을 통과시킨다.
    """
    m = SmallBackbone().eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Conv2d):
                mod.weight.fill_(1.0 / mod.weight[0].numel())
    res = {}
    for name in ("c0", "c1", "c2", "c3", "c4"):
        x = torch.ones(1, 3, size, size, requires_grad=True)
        y = m(x)[name]
        c = y.shape[-1] // 2
        y[0, :, c, c].sum().backward()                         # 출력 가운데 한 칸(모든 channel)만
        rows = x.grad[0].abs().sum((0, 2)).nonzero()[:, 0]
        cols = x.grad[0].abs().sum((0, 1)).nonzero()[:, 0]
        res[name] = (int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1))
    return res


def weight_digest(seed):
    """torch.manual_seed(seed) 뒤 만든 backbone의 state_dict를 이어 붙인 sha256 앞 16자리. 복사본 확인용."""
    torch.manual_seed(seed)
    h = hashlib.sha256()
    for k, v in SmallBackbone().state_dict().items():
        h.update(k.encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    torch.manual_seed(0)
    m = SmallBackbone()
    feats = m(torch.zeros(2, 3, 64, 64))
    hand = {"c0": 3 * 16 * 9 + 2 * 16, "c1": block_params(16, 32), "c2": block_params(32, 64),
            "c3": block_params(64, 128), "c4": block_params(128, 128)}
    rf, rfm = rf_formula(), rf_measured()
    for name, f in feats.items():
        print(f"{name}: shape {tuple(f.shape)} · stride {64 // f.shape[-1]} · parameter numel {n_params(getattr(m, name)):,}"
              f" 손 계산 {hand[name]:,} · receptive field 식 {rf[name][0]} 잰 값 {rfm[name]}")
    print(f"전체 parameter numel {n_params(m):,} 손 계산 합 {sum(hand.values()):,}")
    print("C3까지(C0~C3) parameter", f"{sum(hand[k] for k in ('c0', 'c1', 'c2', 'c3')):,}")
    print("projection shortcut parameter", f"{sum(n_params(getattr(m, k).shortcut) for k in ('c1', 'c2', 'c3', 'c4')):,}")
    for s in (0, 5):
        print(f"seed {s}로 만든 초기 weight의 sha256 {weight_digest(s)}")
