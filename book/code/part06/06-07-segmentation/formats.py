"""6.7장 §1: 세 segmentation 출력(semantic map, instance 목록, panoptic map)을 서로 바꾼다.

instance 목록은 masks (M, H, W) bool과 labels (M,) int64, semantic map은 (H, W) int64(0 배경, label + 1),
panoptic map은 (H, W) int64(배경 0, 물체 (label + 1) × 1000 + j, j는 이미지 안 물체 번호 1부터)다. 번호 방식은 이 책의 약속이다.
그대로 실행하면 train 4,000장(데이터 seed 61)에서 다시 만든 map이 shapes.py의 것과 같은지, 되살린 instance 목록이 원래와 같은지 센다.
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shapes import TRAIN_SEED, make_shapes                 # noqa: E402

OFFSET = 1000


def to_semantic(masks, labels, size=64):
    sem = torch.zeros(size, size, dtype=torch.int64)
    for m, c in zip(masks, labels):
        sem[m] = c + 1
    return sem


def to_panoptic(masks, labels, size=64):
    pan = torch.zeros(size, size, dtype=torch.int64)
    for j, (m, c) in enumerate(zip(masks, labels), start=1):
        pan[m] = (c + 1) * OFFSET + j
    return pan


def from_panoptic(pan):
    """panoptic map → instance 목록(번호 순)과 semantic map. 배경(0)은 stuff라 instance가 아니다."""
    ids = sorted((int(v) for v in pan.unique() if v != 0), key=lambda v: v % OFFSET)   # 물체 번호 j 순
    masks = torch.stack([pan == v for v in ids]) if ids else torch.zeros(0, *pan.shape, dtype=torch.bool)
    labels = torch.tensor([v // OFFSET - 1 for v in ids], dtype=torch.int64)
    return masks, labels, pan // OFFSET


if __name__ == "__main__":
    t = time.perf_counter()
    d = make_shapes(4000, TRAIN_SEED)
    n_sem = n_pan = n_back = n_overlap = 0
    for k in range(4000):
        masks, labels = d["masks"][k], d["labels"][k]
        n_overlap += int((masks.sum(0) > 1).any())
        n_sem += torch.equal(to_semantic(masks, labels), d["semantic"][k])
        n_pan += torch.equal(to_panoptic(masks, labels), d["panoptic"][k])
        m2, l2, s2 = from_panoptic(d["panoptic"][k])
        n_back += torch.equal(m2, masks) and torch.equal(l2, labels) and torch.equal(s2, d["semantic"][k])
    print(f"train {len(d['masks'])}장 · 물체 {sum(len(l) for l in d['labels'])}개")
    print("instance mask가 서로 겹치는 이미지 수", n_overlap)
    print("instance 목록 → semantic map이 shapes.py와 같은 이미지 수", n_sem)
    print("instance 목록 → panoptic map이 shapes.py와 같은 이미지 수", n_pan)
    print("panoptic map → instance 목록·semantic map이 원래와 같은 이미지 수", n_back)
    print("panoptic 값의 종류 예(첫 이미지)", d["panoptic"][0].unique().tolist())
    print(f"시간: {time.perf_counter() - t:.1f}초")
