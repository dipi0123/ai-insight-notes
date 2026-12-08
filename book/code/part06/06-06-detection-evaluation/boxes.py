"""6.5장 §1·§2·§4·§6: box 표기 변환, IoU, GIoU, box 부호화.

box는 픽셀 단위 xyxy (x1, y1, x2, y2)가 기본이다. 원점은 왼쪽 위, 넓이는 (x2 - x1)(y2 - y1)이다.
그대로 실행하면 합성 도형 train(seed 61)의 정답 box로 변환 왕복 차이, 공식 IoU와 mask로 센 IoU의 차이,
GIoU 손 계산, 부호화 왕복 차이를 출력한다.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from shapes import S, TRAIN_SEED, make_shapes


def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b.unbind(-1)
    return torch.stack([x1, y1, x2 - x1, y2 - y1], -1)


def xywh_to_xyxy(b):
    x, y, w, h = b.unbind(-1)
    return torch.stack([x, y, x + w, y + h], -1)


def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], -1)


def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def box_area(b):
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])


def box_iou(a, b):
    """a (N, 4), b (M, 4) xyxy → IoU (N, M). broadcasting으로 모든 쌍을 한 번에 센다."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])          # 교집합의 왼쪽 위 (N, M, 2)
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])          # 교집합의 오른쪽 아래
    inter = (rb - lt).clamp(min=0).prod(-1)                     # 겹치지 않으면 너비나 높이가 0
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / union


def generalized_box_iou(a, b):
    """GIoU (N, M) = IoU - (C - 합집합) / C. C는 두 box를 둘러싸는 가장 작은 box의 넓이."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    c = (torch.maximum(a[:, None, 2:], b[None, :, 2:]) - torch.minimum(a[:, None, :2], b[None, :, :2])).prod(-1)
    return inter / union - (c - union) / c


CLIP = math.log(1000.0 / 16)                                    # 풀 때 tw·th의 위 한계(torchvision BoxCoder의 관례)


def encode(gt, anchors):
    """정답 box를 anchor에 대한 offset (tx, ty, tw, th)로. Faster R-CNN의 식, 둘 다 (N, 4) xyxy."""
    g, a = xyxy_to_cxcywh(gt), xyxy_to_cxcywh(anchors)
    return torch.stack([(g[:, 0] - a[:, 0]) / a[:, 2], (g[:, 1] - a[:, 1]) / a[:, 3],
                        torch.log(g[:, 2] / a[:, 2]), torch.log(g[:, 3] / a[:, 3])], -1)


def decode(t, anchors):
    """offset (..., 4)를 anchor (..., 4) xyxy 위에 풀어 xyxy box로."""
    a = xyxy_to_cxcywh(anchors)
    cx, cy = t[..., 0] * a[..., 2] + a[..., 0], t[..., 1] * a[..., 3] + a[..., 1]
    w, h = a[..., 2] * torch.exp(t[..., 2].clamp(max=CLIP)), a[..., 3] * torch.exp(t[..., 3].clamp(max=CLIP))
    return cxcywh_to_xyxy(torch.stack([cx, cy, w, h], -1))


def box_mask(b):
    """정수 좌표 xyxy box 하나가 덮는 픽셀 (S, S) bool. 픽셀 (i, j)는 [j, j+1) × [i, i+1)."""
    x1, y1, x2, y2 = (int(v) for v in b.tolist())
    m = torch.zeros(S, S, dtype=torch.bool)
    m[y1:y2, x1:x2] = True
    return m


if __name__ == "__main__":
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    d = make_shapes(4000, TRAIN_SEED)
    boxes = torch.cat(d["boxes"])
    print(f"train seed {TRAIN_SEED} 정답 box {len(boxes)}개, 좌표가 모두 정수인가", bool((boxes == boxes.round()).all()))
    r1 = (xywh_to_xyxy(xyxy_to_xywh(boxes)) - boxes).abs().max().item()
    r2 = (cxcywh_to_xyxy(xyxy_to_cxcywh(boxes)) - boxes).abs().max().item()
    print("왕복 변환 최대 차이 xyxy→xywh→xyxy", r1, "· xyxy→cxcywh→xyxy", r2)
    # 같은 이미지 안 정답 box의 모든 쌍: 공식 IoU와, box를 픽셀로 칠해 센 IoU
    n_pair, n_overlap, worst = 0, 0, 0.0
    for b in d["boxes"]:
        iou = box_iou(b, b)
        ms = torch.stack([box_mask(x) for x in b]).flatten(1).float()   # (M, S*S)
        inter = ms @ ms.T
        cnt = inter / (ms.sum(1)[:, None] + ms.sum(1)[None, :] - inter)
        off = ~torch.eye(len(b), dtype=torch.bool)
        n_pair += int(off.sum())
        n_overlap += int((iou[off] > 0).sum())
        worst = max(worst, (iou - cnt).abs().max().item())
    print(f"같은 이미지 안 box 쌍 {n_pair // 2}개(겹치는 쌍 {n_overlap // 2}개): 공식 IoU와 픽셀로 센 IoU의 최대 차이 {worst}")
    a = torch.tensor([[0.0, 0, 4, 4], [0, 0, 2, 2], [0, 0, 8, 8]])
    b = torch.tensor([[2.0, 2, 6, 6], [4, 0, 6, 2], [8, 0, 10, 2]])
    print("IoU (0,0,4,4)·(2,2,6,6)", round(box_iou(a[:1], b[:1]).item(), 6), "(0,0,8,8)·(2,2,6,6)", box_iou(a[2:], b[:1]).item())
    print("GIoU (0,0,4,4)·(2,2,6,6)", round(generalized_box_iou(a[:1], b[:1]).item(), 6),
          "(0,0,2,2)·(4,0,6,2)", round(generalized_box_iou(a[1:2], b[1:2]).item(), 6),
          "(0,0,2,2)·(8,0,10,2)", round(generalized_box_iou(a[1:2], b[2:]).item(), 6))
    anchors = boxes[torch.randperm(len(boxes), generator=torch.Generator().manual_seed(0))] + 0.5
    back = decode(encode(boxes, anchors), anchors)
    print("부호화 왕복(train box를 다른 box에 대해 부호화했다가 풀기) 최대 차이", (back - boxes).abs().max().item())
