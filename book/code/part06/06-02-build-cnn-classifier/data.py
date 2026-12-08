"""6.2장 §1: 코드가 seed로 만드는 컬러 이미지 10 class(B′)와 나누기, channel별 normalization 통계.

모양과 무늬가 class를 정하고, 색·밝기·위치·크기·방해 점·noise는 무작위다. 내려받는 파일이 없다.
그대로 실행하면 shape, class별 개수, train 통계, 생성 시간을 출력한다.
"""
import time

import torch

S = 32                      # 이미지 한 변
K = 10                      # class 수
PERIOD = 4                  # 무늬 주기(2픽셀 띠)
NAMES = ["원판", "정사각형", "삼각형", "고리", "더하기", "가로 줄무늬 원판", "세로 줄무늬 정사각형",
         "체크무늬 정사각형", "「/」 사선 원판", "「\\」 사선 원판"]
TRAIN_VAL_SEED, TEST_SEED = 6201, 6202

_j, _i = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="xy")   # 열 번호 j, 행 번호 i: (S, S)


def draw(c, r, cx, cy, ph):
    """class c의 물체 mask와 무늬 mask, 둘 다 (S, S) bool. 판정은 픽셀 중심 (j + 0.5, i + 0.5)."""
    dx, dy = _j + 0.5 - cx, _i + 0.5 - cy
    disk = dx ** 2 + dy ** 2 <= r * r
    sq = (dx.abs() <= 0.85 * r) & (dy.abs() <= 0.85 * r)
    tri = (dy >= -r) & (dy <= r) & (dx.abs() <= (dy + r) / 2)          # 꼭짓점 (cx, cy - r), 밑변 반폭 r
    ring = disk & (dx ** 2 + dy ** 2 >= (0.55 * r) ** 2)
    plus = ((dx.abs() <= 0.3 * r) & (dy.abs() <= r)) | ((dy.abs() <= 0.3 * r) & (dx.abs() <= r))
    m = [disk, sq, tri, ring, plus, disk, sq, sq, disk, disk][c]
    x, i, h = _j + ph, _i, PERIOD // 2                                   # 무늬는 가로로 ph만큼 민다
    p = [None, None, None, None, None, i // h, x // h, x // h + i // h, (x + i) // h, (x - i + 64) // h][c]
    return m, (m & (p % 2 == 1)) if p is not None else torch.zeros_like(m)


def make(n, seed):
    """B′ 이미지 n장. 같은 (n, seed)면 같은 tensor. 반환: X (n, 3, S, S) float32 0~1, Y (n,) int64."""
    g = torch.Generator().manual_seed(seed)
    U = lambda a, b: torch.empty(()).uniform_(a, b, generator=g).item()

    def far_from(ref):                                                   # 채널 평균 절대 차 0.25 이상인 색
        for _ in range(20):
            c = torch.rand(3, generator=g)
            if (c - ref).abs().mean() >= 0.25:
                return c
        return c

    Y = torch.randint(0, K, (n,), generator=g)
    X = torch.empty(n, 3, S, S)
    for k in range(n):
        r = U(6.0, 12.0)
        cx, cy = U(r, S - r), U(r, S - r)
        bg = torch.rand(3, generator=g)
        obj = far_from(bg)
        pat = far_from(obj)
        ph = int(torch.randint(0, PERIOD, (1,), generator=g))
        m, p = draw(int(Y[k]), r, cx, cy, ph)
        img = bg[:, None, None].repeat(1, S, S)
        img = torch.where(m, obj[:, None, None], img)
        img = torch.where(p, pat[:, None, None], img)
        for _ in range(int(torch.randint(1, 5, (1,), generator=g))):    # 방해 점 1~4개, 물체 위에도
            rr, px, py = U(1.0, 2.5), U(0.0, S), U(0.0, S)
            dot = (_j + 0.5 - px) ** 2 + (_i + 0.5 - py) ** 2 <= rr * rr
            img = torch.where(dot, torch.rand(3, generator=g)[:, None, None], img)
        img = img * U(0.7, 1.3)                                         # 밝기
        X[k] = (img + 0.15 * torch.randn(3, S, S, generator=g)).clamp(0, 1)
    return X, Y


def load_splits():
    """train 5,000·validation 1,000(seed 6201의 앞뒤), test 2,000(seed 6202)과 train의 channel 통계."""
    X, Y = make(6000, TRAIN_VAL_SEED)
    Xte, Yte = make(2000, TEST_SEED)
    splits = {"train": (X[:5000], Y[:5000]), "val": (X[5000:], Y[5000:]), "test": (Xte, Yte)}
    xtr = splits["train"][0]
    mean, std = xtr.mean(dim=(0, 2, 3)), xtr.std(dim=(0, 2, 3))         # channel마다 하나, (3,)
    return splits, mean, std


if __name__ == "__main__":
    t = time.perf_counter()
    splits, mean, std = load_splits()
    dt = time.perf_counter() - t
    for name, (x, y) in splits.items():
        print(name, tuple(x.shape), x.dtype, tuple(y.shape), y.dtype, "class별 개수", torch.bincount(y, minlength=K).tolist())
    print("train channel 평균", [round(v, 4) for v in mean.tolist()], "standard deviation", [round(v, 4) for v in std.tolist()])
    x = splits["train"][0]
    print("train 픽셀 값 범위", round(x.min().item(), 4), "~", round(x.max().item(), 4),
          "0인 비율", round((x == 0).float().mean().item(), 4), "1인 비율", round((x == 1).float().mean().item(), 4))
    X1, _ = make(6000, TRAIN_VAL_SEED)
    print("같은 seed로 다시 만들면 같은가", torch.equal(X1, torch.cat([splits["train"][0], splits["val"][0]])))
    print(f"시간: 8,000장 생성 {dt:.2f}초")
