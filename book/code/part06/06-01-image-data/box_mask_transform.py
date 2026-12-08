"""6.1장 §6: 기하 변환을 이미지·mask·box에 함께 걸고, 「변환한 box = 변환한 mask의 경계 box」인지 잰다.

공용 데이터 생성기를 쓰지 않고 이 파일 안에서 도형 mask를 그린다. box는 (x1, y1, x2, y2) 픽셀 단위이고,
픽셀 (i, j)는 [j, j+1) × [i, i+1)을 덮는다. 무작위 수는 seed를 준 생성기에서만 나온다. 내려받기는 없다.
--json 파일을 주면 장의 그림(뒤집기·자르기 전후의 box와 mask)에 쓴 값을 쓴다.
"""
import argparse
import json

import torch
import torch.nn.functional as F

H = W = 32


def box_of(m):                                          # mask (H, W) bool -> 경계 box, 빈 mask면 None
    ys, xs = m.nonzero(as_tuple=True)
    if len(xs) == 0:
        return None
    return torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()


def shape_mask(kind, cx, cy, r):                        # 픽셀 중심 (j + 0.5, i + 0.5)로 판정
    i, j = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    if kind == "타원":
        return ((j - cx) / r) ** 2 + ((i - cy) / (0.6 * r)) ** 2 <= 1
    return (i <= cy + r) & ((j - cx).abs() <= (i - (cy - r)) / 2)   # 꼭짓점이 위인 삼각형


def hflip(m, b):
    return m.flip(-1), torch.stack([W - b[2], b[1], W - b[0], b[3]])


def crop(m, b, left, top, w, h):                        # box는 좌표를 옮긴 뒤 새 canvas 안으로 자른다
    nb = (b - torch.tensor([left, top, left, top], dtype=b.dtype))
    nb = torch.stack([nb[0].clamp(0, w), nb[1].clamp(0, h), nb[2].clamp(0, w), nb[3].clamp(0, h)])
    return m[top:top + h, left:left + w], nb


def scale(m, b, s):                                     # mask는 nearest, box는 배율을 곱한다
    mm = F.interpolate(m[None, None].float(), scale_factor=s, mode="nearest")[0, 0] > 0.5
    return mm, b * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓸 값을 쓸 파일")
    args = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    worst = {"뒤집기": 0.0, "자르기": 0.0, "2배": 0.0, "0.5배": 0.0}
    crop_stat = {"mask와 box 모두 남음": 0, "box만 남음(mask 없음)": 0, "둘 다 없음": 0, "box가 mask보다 큼": 0}
    n = 0
    for t in range(200):                                # 무작위 도형 200개
        kind = "타원" if t % 2 == 0 else "삼각형"
        r = 3 + 6 * torch.rand(1, generator=g).item()
        cx, cy = (r + (W - 2 * r) * torch.rand(2, generator=g)).tolist()
        m = shape_mask(kind, cx, cy, r)
        b = box_of(m)
        if b is None:
            continue
        n += 1
        left, top = torch.randint(0, 17, (2,), generator=g).tolist()   # 16×16 자르기 위치
        for name, (mm, bb) in {"뒤집기": hflip(m, b), "자르기": crop(m, b, left, top, 16, 16),
                               "2배": scale(m, b, 2.0), "0.5배": scale(m, b, 0.5)}.items():
            mb = box_of(mm)
            if name == "자르기":
                has_box = ((bb[2] - bb[0]) * (bb[3] - bb[1])).item() > 0
                if mb is None:
                    crop_stat["box만 남음(mask 없음)" if has_box else "둘 다 없음"] += 1
                    continue
                crop_stat["mask와 box 모두 남음"] += 1
                if (mb - bb).abs().max().item() > 0:
                    crop_stat["box가 mask보다 큼"] += 1
            worst[name] = max(worst[name], (mb - bb).abs().max().item())
    print(f"도형 {n}개(타원·삼각형 번갈아), 16×16 자르기의 결과 {crop_stat}")
    print("변환한 box와 변환한 mask의 경계 box의 최대 차이:", {k: round(v, 4) for k, v in worst.items()})

    m = shape_mask("삼각형", 9.5, 15.5, 7)               # 그림에 쓸 도형 하나
    b = box_of(m)
    fm, fb = hflip(m, b)
    cm, cb = crop(m, b, 0, 0, 32, 14)                    # 위쪽 14줄만 남긴다
    print("그림의 도형: 원래 box", b.tolist(), "뒤집은 box", fb.tolist(), "자른 box(위쪽 14줄)", cb.tolist(),
          "자른 mask의 box", box_of(cm).tolist())
    area0 = ((b[2] - b[0]) * (b[3] - b[1])).item()
    area1 = ((cb[2] - cb[0]) * (cb[3] - cb[1])).item()
    print(f"  자르기 뒤 box 넓이 {area1:.0f} / 원래 {area0:.0f} = {area1 / area0:.4f}, "
          f"mask 픽셀 {int(cm.sum())} / 원래 {int(m.sum())} = {cm.sum().item() / m.sum().item():.4f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"mask": m.int().tolist(), "box": b.tolist(), "flip_mask": fm.int().tolist(),
                       "flip_box": fb.tolist(), "crop": [0, 0, 32, 14], "crop_mask": cm.int().tolist(),
                       "crop_box": cb.tolist()}, f)


if __name__ == "__main__":
    main()
