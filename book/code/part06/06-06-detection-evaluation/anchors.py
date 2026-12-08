"""6.5장 §4: anchor 만들기, 정답에 배정하기, 데이터로 anchor 크기 고르기(k-means).

그대로 실행하면 본문 §4.2의 anchor 384개, 합성 도형 train(seed 61)의 정답 box에 돌린 k-means anchor,
손으로 고른 anchor와의 비교, §7 배정 규칙으로 센 positive·negative·무시 anchor 수를 출력한다.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from boxes import box_iou
from shapes import TRAIN_SEED, make_shapes


def grid_anchors(sizes_wh, grid=8, stride=8):
    """위치마다 (w, h) 모양 A개를 칸의 가운데에 놓는다. 순서는 (행 i, 열 j, anchor). 반환 (grid·grid·A, 4) xyxy."""
    wh = torch.as_tensor(sizes_wh, dtype=torch.float32)                     # (A, 2)
    c = (torch.arange(grid, dtype=torch.float32) + 0.5) * stride            # 칸 가운데
    cy, cx = torch.meshgrid(c, c, indexing="ij")                            # (grid, grid)
    ctr = torch.stack([cx, cy], -1)[:, :, None, :]                          # (grid, grid, 1, 2)
    return torch.cat([ctr - wh / 2, ctr + wh / 2], -1).reshape(-1, 4)


def sizes_ratios(sizes, ratios):
    """크기 s와 비율 r = 높이/너비에서 h = s·√r, w = s/√r(넓이 s², torchvision의 관례). 반환 [(w, h), …]."""
    return [(s / r ** 0.5, s * r ** 0.5) for s in sizes for r in ratios]


def assign(anchors, gt, pos=0.5, neg=0.4):
    """anchor마다 짝지은 정답 번호와 상태(1 positive, 0 negative, -1 무시)를 낸다.

    IoU 최대값 ≥ pos면 positive, < neg면 negative, 그 사이는 무시. 정답마다 IoU가 가장 높은 anchor 하나(동점이면 앞 index)는
    threshold와 상관없이 그 정답의 positive로 둔다(정답 순서대로, 겹치면 뒤 정답이 이긴다).
    """
    n = len(anchors)
    if len(gt) == 0:
        return torch.zeros(n, dtype=torch.int64), torch.zeros(n, dtype=torch.int64)
    iou = box_iou(anchors, gt)                                              # (anchor 수, 정답 수)
    best, idx = iou.max(1)
    state = torch.full((n,), -1, dtype=torch.int64)
    state[best < neg] = 0
    state[best >= pos] = 1
    for g, a in enumerate(iou.argmax(0).tolist()):                          # 정답마다 가장 잘 맞는 anchor
        state[a], idx[a] = 1, g
    return idx, state


def shape_iou(wh, centers):
    """(w, h)만으로 센 IoU. 두 box의 중심을 맞춰 겹쳐 놓는다. wh (N, 2), centers (k, 2) → (N, k)."""
    inter = torch.minimum(wh[:, None, 0], centers[None, :, 0]) * torch.minimum(wh[:, None, 1], centers[None, :, 1])
    return inter / (wh[:, 0:1] * wh[:, 1:2] + (centers[:, 0] * centers[:, 1])[None] - inter)


def kmeans_anchors(wh, k=3, iters=50, seed=0):
    """정답 box의 (w, h)에 거리 1 - IoU의 k-means. 초기값은 seed로 고른 box k개, 갱신은 w·h 각각의 중앙값, 횟수 고정."""
    g = torch.Generator().manual_seed(seed)
    centers = wh[torch.randperm(len(wh), generator=g)[:k]].clone()
    for _ in range(iters):
        near = shape_iou(wh, centers).argmax(1)                             # 거리 1 - IoU가 가장 작은 중심
        for c in range(k):
            if (near == c).any():                                           # 빈 cluster는 이전 값
                centers[c] = wh[near == c].median(0).values
    return centers[(centers[:, 0] * centers[:, 1]).argsort()]              # 넓이 순


if __name__ == "__main__":
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    hand = sizes_ratios([16, 32], [0.5, 1, 2])
    a384 = grid_anchors(hand)
    print("§4.2 손으로 고른 anchor: 위치마다", len(hand), "개, 전체", tuple(a384.shape))
    d = make_shapes(4000, TRAIN_SEED)
    boxes = torch.cat(d["boxes"])
    wh = torch.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], -1)
    print(f"train seed {TRAIN_SEED} 정답 {len(wh)}개의 너비·높이 10·50·90% 분위",
          torch.quantile(wh[:, 0], torch.tensor([0.1, 0.5, 0.9])).tolist(), torch.quantile(wh[:, 1], torch.tensor([0.1, 0.5, 0.9])).tolist())
    km = kmeans_anchors(wh)
    print("k-means anchor (w, h), 넓이 순:", [tuple(round(v, 2) for v in c) for c in km.tolist()],
          "· √(wh):", [round(v, 2) for v in (km[:, 0] * km[:, 1]).sqrt().tolist()])
    for name, cs in (("k-means 3개", km), ("손으로 고른 6개", torch.tensor(hand)), ("k-means 6개", kmeans_anchors(wh, k=6))):
        best = shape_iou(wh, cs).max(1).values
        print(f"{name}: 정답마다 가장 가까운 anchor 모양과의 IoU 평균 {best.mean():.4f} · 0.5 미만 비율 {(best < 0.5).float().mean():.4f}")
    anchors = grid_anchors(km.tolist())
    print("§7 anchor: 위치마다 3개, 전체", tuple(anchors.shape))
    n_pos = n_neg = n_ign = n_gt = forced = 0
    best_iou = []
    for b in d["boxes"]:
        idx, state = assign(anchors, b)
        n_pos += int((state == 1).sum()); n_neg += int((state == 0).sum()); n_ign += int((state == -1).sum())
        iou = box_iou(anchors, b)
        best_iou.append(iou.max(0).values)
        forced += int((iou.max(0).values < 0.5).sum())
        n_gt += len(b)
    bi = torch.cat(best_iou)
    n = len(d["boxes"]) * len(anchors)
    print(f"§7 배정(train 4,000장): 이미지당 positive {n_pos / 4000:.2f} · negative {n_neg / 4000:.2f} · 무시 {n_ign / 4000:.2f} anchor "
          f"(전체 {len(anchors)}개 중 positive 비율 {n_pos / n:.4f}), 정답 하나당 positive {n_pos / n_gt:.2f}개")
    print(f"정답마다 가장 잘 맞는 anchor의 IoU 10·50·90% 분위 {[round(v, 3) for v in torch.quantile(bi, torch.tensor([0.1, 0.5, 0.9])).tolist()]}"
          f" · 0.5 미만이라 「정답마다 최고 anchor」 규칙으로만 positive가 된 정답 {forced}개({forced / n_gt:.4f})")
