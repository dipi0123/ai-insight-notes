"""6.9장 §2: 합성 도형 dataset을 COCO 꼴 JSON으로 쓰고 다시 읽는다. 학습 없음, pycocotools 없이.

- images [{id, height, width}], categories [{id, name}],
  annotations [{id, image_id, category_id, bbox [x, y, w, h], area, iscrowd, segmentation}]
- segmentation은 압축하지 않은 RLE {"size": [h, w], "counts": [...]}: mask를 column 순서(열 우선)로 펴고,
  0의 run부터 시작해 값이 같은 구간의 길이를 번갈아 적는다(cocoapi mask.py·maskApi.c의 약속)
- area는 mask의 픽셀 수, bbox는 mask를 품는 가장 작은 box의 xywh

  python coco_io.py    # RLE 손 계산, test 500장 쓰고 읽기 왕복, 비연속 category id, area와 bbox 넓이
"""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from shapes import K, NAMES, TEST_SEED, make_shapes


def rle_encode(m):
    """(h, w) bool → counts 목록. column 순서로 펴고, 첫 count는 0의 길이(0일 수 있다)."""
    flat = m.t().reshape(-1).int()                     # 전치한 뒤 행 순서로 펴면 원래 mask의 column 순서다
    change = (flat[1:] != flat[:-1]).nonzero()[:, 0] + 1
    edges = [0] + change.tolist() + [len(flat)]
    counts = [b - a for a, b in zip(edges[:-1], edges[1:])]
    return counts if flat[0] == 0 else [0] + counts


def rle_decode(rle):
    """{"size": [h, w], "counts": [...]} → (h, w) bool."""
    h, w = rle["size"]
    vals = torch.arange(len(rle["counts"])) % 2        # 0, 1, 0, 1, … 의 run
    flat = torch.repeat_interleave(vals, torch.tensor(rle["counts"])).bool()
    return flat.reshape(w, h).t()                       # column 순서를 되돌린다


def rle_area(counts):
    """1의 run(0부터 셀 때 홀수 번째) 길이의 합. maskApi.c rleArea와 같은 셈."""
    return sum(counts[1::2])


def rle_to_box(rle):
    """RLE에서 바로 xywh. maskApi.c rleToBbox처럼 누적 위치 t에서 y = t mod h, x = t // h로 좌표를 얻는다."""
    h, _ = rle["size"]
    t, xs, ys, xe, ye = 0, None, None, None, None
    for k, c in enumerate(rle["counts"]):
        if k % 2 == 1 and c > 0:
            for p in (t, t + c - 1):                    # 1의 run의 처음과 끝
                x, y = p // h, p % h
                xs, xe = (x if xs is None else min(xs, x)), (x if xe is None else max(xe, x))
                ys, ye = (y if ys is None else min(ys, y)), (y if ye is None else max(ye, y))
            if c > 1 and (t // h) != ((t + c - 1) // h):  # run이 열을 넘어가면 그 사이 열은 위에서 아래까지 덮는다
                ys, ye = 0, h - 1
        t += c
    return [xs, ys, xe - xs + 1, ye - ys + 1]


def to_coco(data, cat_ids=(1, 2, 3)):
    """make_shapes의 결과 → COCO 꼴 dict. class index c의 category id는 cat_ids[c]."""
    n, _, h, w = data["images"].shape
    out = {"images": [], "annotations": [], "categories": [{"id": cat_ids[c], "name": NAMES[c]} for c in range(K)]}
    ann_id = 1
    for k in range(n):
        out["images"].append({"id": k + 1, "height": h, "width": w})
        for b, c, m in zip(data["boxes"][k].tolist(), data["labels"][k].tolist(), data["masks"][k]):
            out["annotations"].append({
                "id": ann_id, "image_id": k + 1, "category_id": cat_ids[c],
                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],                 # xyxy → xywh
                "area": int(m.sum()), "iscrowd": 0,
                "segmentation": {"size": [h, w], "counts": rle_encode(m)}})
            ann_id += 1
    return out


def from_coco(coco):
    """COCO 꼴 dict → 이미지 id 순서의 boxes (M, 4) xyxy, labels (M,), masks (M, h, w). category id는 정렬해 0부터 번호를 붙인다."""
    to_index = {cid: i for i, cid in enumerate(sorted(c["id"] for c in coco["categories"]))}
    imgs = sorted(coco["images"], key=lambda im: im["id"])
    per = {im["id"]: [] for im in imgs}
    for a in coco["annotations"]:
        per[a["image_id"]].append(a)
    boxes, labels, masks = [], [], []
    for im in imgs:
        anns = sorted(per[im["id"]], key=lambda a: a["id"])
        boxes.append(torch.tensor([[x, y, x + bw, y + bh] for x, y, bw, bh in (a["bbox"] for a in anns)],
                                  dtype=torch.float32).reshape(-1, 4))
        labels.append(torch.tensor([to_index[a["category_id"]] for a in anns], dtype=torch.int64))
        masks.append(torch.stack([rle_decode(a["segmentation"]) for a in anns]) if anns
                     else torch.zeros(0, im["height"], im["width"], dtype=torch.bool))
    return {"boxes": boxes, "labels": labels, "masks": masks}


def same(a, b):
    return all(torch.equal(x, y) for key in ("boxes", "labels", "masks") for x, y in zip(a[key], b[key]))


def main():
    t0 = time.perf_counter()
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    for v in ([0, 0, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1, 0]):            # cocoapi mask.py 주석의 두 예(벡터 = h × 1 mask)
        m = torch.tensor(v, dtype=torch.bool)[:, None]
        print("손 계산", v, "→ counts", rle_encode(m))
    m = torch.tensor([[0, 1, 1], [0, 0, 1]], dtype=torch.bool)          # 2 × 3 mask
    print("2×3 mask", m.int().tolist(), "→ column 순서 counts", rle_encode(m),
          "· 행 순서로 폈다면", rle_encode(m.t().contiguous()), "· 되돌리기 같음", torch.equal(rle_decode({"size": [2, 3], "counts": rle_encode(m)}), m))

    test = make_shapes(500, TEST_SEED)
    for cat_ids in ((1, 2, 3), (1, 5, 9)):
        coco = to_coco(test, cat_ids)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.json"
            path.write_text(json.dumps(coco))
            size = path.stat().st_size
            back = from_coco(json.loads(path.read_text()))
        print(f"category id {list(cat_ids)}: 이미지 {len(coco['images'])} · annotation {len(coco['annotations'])} · JSON {size:,} bytes"
              f" · 읽은 boxes·labels·masks가 원래와 같은가 {same(test, back)}")

    anns = to_coco(test)["annotations"]
    masks = [m for ms in test["masks"] for m in ms]
    ok_area = sum(a["area"] == rle_area(a["segmentation"]["counts"]) for a in anns)
    ok_box = sum(rle_to_box(a["segmentation"]) == [int(v) for v in a["bbox"]] for a in anns)
    print(f"annotation {len(anns)}개: RLE 넓이 = mask 픽셀 수 {ok_area}개 · RLE에서 구한 box = mask의 box {ok_box}개")
    for c in range(K):
        r = [a["area"] / (a["bbox"][2] * a["bbox"][3]) for a in anns if a["category_id"] == c + 1]
        print(f"  {NAMES[c]} {len(r)}개: area / bbox 넓이 평균 {statistics.mean(r):.4f} (최소 {min(r):.4f} · 최대 {max(r):.4f})")
    lens = [len(a["segmentation"]["counts"]) for a in anns]
    pix = [a["area"] for a in anns]
    print(f"물체당 counts 길이 평균 {statistics.mean(lens):.1f} (최대 {max(lens)}) · 픽셀 수 평균 {statistics.mean(pix):.1f} · mask 칸 수 {64 * 64}")
    print(f"시간: 전체 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
