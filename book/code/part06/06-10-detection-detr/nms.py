"""6.5장 §5: greedy non-maximum suppression(NMS)과 class별 NMS.

torchvision.ops.nms 문서의 정의를 따른다: 점수가 더 높은 box와 IoU가 threshold보다 큰(>) box를 지운다.
점수가 같으면 앞 index를 먼저 본다(안정 정렬, 이 책의 선택). 그대로 실행하면 손 계산 예와,
무작위 box에서 정의대로 짠 느린 구현·class마다 따로 돌린 결과와 같은지를 출력한다.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from boxes import box_iou


def nms(boxes, scores, thr):
    """boxes (N, 4) xyxy, scores (N,) → 남긴 index (점수 내림차순, int64)."""
    order = scores.argsort(descending=True, stable=True)
    iou = box_iou(boxes[order], boxes[order])
    keep = torch.ones(len(order), dtype=torch.bool)
    for i in range(len(order)):
        if keep[i]:
            keep[i + 1:] &= iou[i, i + 1:] <= thr                 # 남긴 box와 thr 넘게 겹치는 뒤 box를 지운다
    return order[keep]


def batched_nms(boxes, scores, labels, thr):
    """class별 NMS. class마다 box를 서로 겹치지 않는 곳으로 옮겨 놓고 nms를 한 번 돈다(torchvision의 offset 방법)."""
    if len(boxes) == 0:
        return torch.zeros(0, dtype=torch.int64)
    offset = labels.to(boxes) * (boxes.max() + 1)
    return nms(boxes + offset[:, None], scores, thr)


def nms_slow(boxes, scores, thr):
    """정의를 그대로: 남은 것 중 점수가 가장 높은 box를 고르고, 그 box와 thr 넘게 겹치는 box를 지우기를 반복."""
    left = list(range(len(boxes)))
    keep = []
    while left:
        top = max(left, key=lambda i: (scores[i].item(), -i))     # 동점이면 앞 index
        keep.append(top)
        left = [i for i in left if i != top and box_iou(boxes[top:top + 1], boxes[i:i + 1]).item() <= thr]
    return torch.tensor(keep, dtype=torch.int64)


if __name__ == "__main__":
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    b = torch.tensor([[10.0, 10, 30, 30], [12, 12, 32, 32], [25, 25, 45, 45]])
    s = torch.tensor([0.9, 0.8, 0.7])
    print("IoU 행렬", [[round(v, 4) for v in r] for r in box_iou(b, b).tolist()])
    for thr in (0.5, 0.7):
        print(f"NMS threshold {thr}: 남긴 index", nms(b, s, thr).tolist())
    g = torch.Generator().manual_seed(0)
    same, same_cls, n_trial = 0, 0, 200
    for _ in range(n_trial):
        n = int(torch.randint(1, 40, (1,), generator=g))
        xy = torch.rand(n, 2, generator=g) * 50
        wh = torch.rand(n, 2, generator=g) * 20 + 2
        bx = torch.cat([xy, xy + wh], 1).round()                  # 정수 좌표라 IoU 동점과 경계가 자주 생긴다
        sc = (torch.rand(n, generator=g) * 10).round() / 10       # 점수 동점도 자주 생긴다
        lb = torch.randint(0, 3, (n,), generator=g)
        same += torch.equal(nms(bx, sc, 0.5), nms_slow(bx, sc, 0.5))
        per = torch.cat([torch.nonzero(lb == c)[:, 0][nms(bx[lb == c], sc[lb == c], 0.5)] for c in range(3)])
        per = per[sc[per].argsort(descending=True, stable=True)]
        got = batched_nms(bx, sc, lb, 0.5)
        same_cls += torch.equal(got.sort().values, per.sort().values)
    print(f"무작위 {n_trial}번: nms = 정의대로 짠 느린 구현 {same}번, class별 nms(offset) = class마다 따로 {same_cls}번")
