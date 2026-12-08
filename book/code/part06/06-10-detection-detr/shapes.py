"""6.4장 §2: 6.4~6.10장이 함께 쓰는 합성 도형 데이터. 이 파일이 생성 규칙의 본 정의다.

64×64 컬러 이미지에 정사각형·원·삼각형(class 0·1·2)을 1~6개 그리고, 이미지마다 box·label·mask·semantic map·panoptic map을 낸다.
내려받는 파일이 없다. 같은 (장 수, seed)면 같은 tensor가 나온다. 뒤 장은 이 파일을 고치지 않고 복사해 쓴다.
그대로 실행하면 데이터 seed마다 tensor의 sha256과 통계, 생성 시간을 출력한다.
"""
import hashlib
import time

import torch

S = 64                      # 이미지 한 변
K = 3                       # class 수: 0 정사각형, 1 원, 2 삼각형
NAMES = ["정사각형", "원", "삼각형"]
TRAIN_SEED, VAL_SEED, TEST_SEED, PRETEXT_SEED = 61, 62, 63, 64

_j, _i = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="xy")   # 열 번호 j, 행 번호 i: (S, S)
_x, _y = _j + 0.5, _i + 0.5                                                 # 픽셀 중심


def shape_mask(c, r, cx, cy):
    """class c, 반지름(반변) r, 중심 (cx, cy)인 물체가 덮는 픽셀. (S, S) bool, 판정은 픽셀 중심."""
    dx, dy = _x - cx, _y - cy
    if c == 0:
        return (dx.abs() <= r) & (dy.abs() <= r)
    if c == 1:
        return dx ** 2 + dy ** 2 <= r * r
    return (dy >= -r) & (dy <= r) & (dx.abs() <= (dy + r) / 2)           # 꼭짓점 (cx, cy - r), 밑변 반폭 r


def mask_box(m):
    """보이는 mask의 경계 box xyxy(픽셀 경계, 정수 값)."""
    rows, cols = m.any(1).nonzero()[:, 0], m.any(0).nonzero()[:, 0]
    return [float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)]


def make_shapes(n, seed, num_objects=None):
    """합성 도형 n장. num_objects가 None이면 이미지마다 물체 수 U{1..6}, 정수면 그 수로 고정한다.

    반환 dict: images (n, 3, S, S) float32 0~1, semantic (n, S, S) int64(0 배경, label + 1),
    panoptic (n, S, S) int64(배경 0, 물체 (label + 1) × 1000 + j, j는 1부터), 그리고 이미지마다의 목록
    boxes [(M, 4) float32 xyxy], labels [(M,) int64], masks [(M, S, S) bool 보이는 픽셀].
    """
    g = torch.Generator().manual_seed(seed)
    U = lambda a, b: torch.empty(()).uniform_(a, b, generator=g).item()
    images = torch.empty(n, 3, S, S)
    semantic = torch.zeros(n, S, S, dtype=torch.int64)
    panoptic = torch.zeros(n, S, S, dtype=torch.int64)
    boxes, labels, masks = [], [], []
    for k in range(n):
        bg = torch.rand(3, generator=g)
        theta = U(0.0, 2 * torch.pi)
        M = int(torch.randint(1, 7, (1,), generator=g)) if num_objects is None else num_objects
        ramp = ((_x / S - 0.5) * torch.cos(torch.tensor(theta)) + (_y / S - 0.5) * torch.sin(torch.tensor(theta))) * 0.3
        img = (bg[:, None, None] + ramp).clamp(0, 1)
        objs = []                                                          # (class, 원래 mask, 원래 넓이, 색)
        visible = []
        for _ in range(60):
            if len(objs) == M:
                break
            c = int(torch.randint(0, K, (1,), generator=g))
            r = U(3.0, 12.0)
            cx, cy = U(r, S - r), U(r, S - r)
            for _ in range(10):                                            # 배경과 채널 평균 절대 차 0.25 이상인 색
                col = torch.rand(3, generator=g)
                if (col - bg).abs().mean() >= 0.25:
                    break
            m = shape_mask(c, r, cx, cy)
            area = int(m.sum())
            if area < 12:
                continue
            new_vis = [v & ~m for v in visible]                            # 새 물체가 앞 물체를 가린다
            if any(int(v.sum()) < max(12, 0.5 * o[2]) for v, o in zip(new_vis, objs)):
                continue
            objs.append((c, m, area, col))
            visible = new_vis + [m]
        for c, m, _, col in objs:                                          # 그린 순서대로 덮어 칠한다
            img = torch.where(m, col[:, None, None], img)
        images[k] = (img + 0.06 * torch.randn(3, S, S, generator=g)).clamp(0, 1)
        for j, ((c, _, _, _), v) in enumerate(zip(objs, visible), start=1):
            semantic[k][v] = c + 1
            panoptic[k][v] = (c + 1) * 1000 + j
        boxes.append(torch.tensor([mask_box(v) for v in visible], dtype=torch.float32).reshape(-1, 4))
        labels.append(torch.tensor([o[0] for o in objs], dtype=torch.int64))
        masks.append(torch.stack(visible) if visible else torch.zeros(0, S, S, dtype=torch.bool))
    return {"images": images, "semantic": semantic, "panoptic": panoptic,
            "boxes": boxes, "labels": labels, "masks": masks}


def digest(d):
    """images·semantic·panoptic과 box·label·mask 목록을 이어 붙인 sha256 앞 16자리. 복사본 확인용."""
    h = hashlib.sha256()
    for t in (d["images"], d["semantic"], d["panoptic"], *d["boxes"], *d["labels"], *d["masks"]):
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    t = time.perf_counter()
    train = make_shapes(4000, TRAIN_SEED)
    dt = time.perf_counter() - t
    for name, n, seed, num in (("train", 4000, TRAIN_SEED, None), ("validation", 500, VAL_SEED, None),
                               ("test", 500, TEST_SEED, None), ("사전 과제(물체 하나)", 4000, PRETEXT_SEED, 1)):
        d = train if seed == TRAIN_SEED else make_shapes(n, seed, num)
        cnt = torch.tensor([len(b) for b in d["labels"]])
        print(f"{name} seed {seed}: images {tuple(d['images'].shape)} sha256 {digest(d)} · 물체 {int(cnt.sum())}개 "
              f"(이미지당 평균 {cnt.float().mean():.2f}) · class별 {torch.bincount(torch.cat(d['labels']), minlength=K).tolist()}")
    again = make_shapes(4000, TRAIN_SEED)
    print("같은 seed로 다시 만들면 같은가", digest(again) == digest(train))
    cnt = torch.tensor([len(b) for b in train["labels"]])
    print("train 물체 수 1~6의 이미지 수", torch.bincount(cnt, minlength=7)[1:].tolist())
    b = torch.cat(train["boxes"])
    side = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sqrt()
    q = torch.quantile(side, torch.tensor([0.1, 0.5, 0.9]))
    print("train 보이는 box의 √(wh) 10·50·90% 분위", [round(v, 2) for v in q.tolist()],
          "최소·최대", round(side.min().item(), 2), round(side.max().item(), 2))
    print("train 배경 픽셀 비율", round((train["semantic"] == 0).float().mean().item(), 4))
    x = train["images"]
    print("train 픽셀 값 범위", round(x.min().item(), 4), "~", round(x.max().item(), 4))
    print(f"시간: train 4,000장 생성 {dt:.2f}초")
