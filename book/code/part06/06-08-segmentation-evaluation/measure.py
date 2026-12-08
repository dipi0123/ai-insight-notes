"""6.8장 §6: 6.7장 §2.7의 (가) 조건(nearest + 1×1, skip)을 같은 설정으로 다시 학습하고 test에서 여러 지표로 잰다.

학습은 6.7장 segment.py의 (가)와 같다: train 4,000장(데이터 seed 61), 픽셀마다 cross-entropy, AdamW lr 0.001,
batch 32, 300 step, DataLoader generator와 모델을 같은 seed로. 그래서 mIoU(물체 3)가 6.7장 표의 (가) 값과 같아야 한다.
가설을 세운 실험이 아니라 측정이다. 「시간」으로 시작하는 줄 말고는 같은 환경에서 출력이 매번 같다.
  --seeds 5,6     모델 seed(기본 5,6,7,8,9)
  --time-only N   평가 없이 N step만 돌려 step당 시간을 잰다(seed는 첫 값 하나)
  --json FILE     seed별 결과를 FILE에 쓴다
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from metrics import boundary, confusion, from_confusion, per_image   # noqa: E402
from seg_net import build                                   # noqa: E402
from shapes import TEST_SEED, TRAIN_SEED, make_shapes      # noqa: E402

CFG = {"lr": 1e-3, "batch_size": 32, "steps": 300}
NC, IGNORE = 4, 255                                         # 배경 + 정사각형·원·삼각형, ignore 값
THINGS = [1, 2, 3]


def train(seed, data, steps):
    net = build("a", seed)                                  # (가). torch.manual_seed(seed) 바로 뒤에 만든다
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"])
    loader = DataLoader(TensorDataset(*data), batch_size=CFG["batch_size"], shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)

    def batches():
        while True:
            yield from loader

    net.train()
    t = time.perf_counter()
    for _, (xb, yb) in zip(range(steps), batches()):
        loss = F.cross_entropy(net(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, time.perf_counter() - t


def predict(net, x, bs=100):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def evaluate(pred, gt):
    """데이터 전체 누적, 이미지마다 집계, 경계 ignore 세 가지."""
    s = from_confusion(confusion(pred, gt, NC))
    out = {"iou": s["iou"].tolist(), "dice": s["dice"].tolist(),
           "miou_things": s["iou"][THINGS].mean().item(), "miou_all": s["miou"],
           "dice_things": s["dice"][THINGS].mean().item(), "dice_all": s["dice"].mean().item(),
           "pixel_acc": s["pixel_acc"], "mean_acc": s["mean_acc"], "fwiou": s["fwiou"]}
    out["img_miou_things"], out["img_n"] = per_image(pred, gt, NC, THINGS)
    out["img_miou_all"], _ = per_image(pred, gt, NC, list(range(NC)))
    out["img_dice_things"], _ = per_image(pred, gt, NC, THINGS, "dice")
    gi = gt.clone()
    gi[boundary(gt)] = IGNORE                               # 값이 다른 4-이웃이 있는 정답 픽셀(경계 양쪽 한 줄씩)을 뺀다
    si = from_confusion(confusion(pred, gi, NC, IGNORE))
    out["ign_miou_things"], out["ign_miou_all"] = si["iou"][THINGS].mean().item(), si["miou"]
    out["ign_iou"] = si["iou"].tolist()
    out["ign_pixels"] = int((gi == IGNORE).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--time-only", type=int, default=0)
    ap.add_argument("--json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    print("torch", torch.__version__, "thread", torch.get_num_threads(), "설정", CFG)
    t = time.perf_counter()
    tr, te = make_shapes(4000, TRAIN_SEED), make_shapes(500, TEST_SEED)
    data, (x_te, y_te) = (tr["images"], tr["semantic"]), (te["images"], te["semantic"])
    print(f"시간: 데이터 생성 {time.perf_counter() - t:.1f}초")
    if args.time_only:
        _, dt = train(seeds[0], data, args.time_only)
        print(f"시간: (가) {args.time_only} step {dt:.2f}초 · {1000 * dt / args.time_only:.0f} ms/step")
        return
    results = []
    for seed in seeds:
        net, dt = train(seed, data, CFG["steps"])
        r = evaluate(predict(net, x_te), y_te)
        r["seed"] = seed
        results.append(r)
        print(f"[seed {seed}] 데이터 전체 누적: mIoU(물체 3) {r['miou_things']:.4f} · mIoU(4) {r['miou_all']:.4f} · "
              f"Dice(물체 3) {r['dice_things']:.4f} · Dice(4) {r['dice_all']:.4f}")
        print(f"    class IoU(배경·정사각형·원·삼각형) {[round(v, 4) for v in r['iou']]} · "
              f"Dice {[round(v, 4) for v in r['dice']]}")
        print(f"    pixel acc {r['pixel_acc']:.4f} · mean acc {r['mean_acc']:.4f} · fwIoU {r['fwiou']:.4f}")
        print(f"    이미지마다 집계({r['img_n']}장): mIoU(물체 3) {r['img_miou_things']:.4f} · mIoU(4) {r['img_miou_all']:.4f} · "
              f"Dice(물체 3) {r['img_dice_things']:.4f}")
        print(f"    경계 ignore({r['ign_pixels']}픽셀): mIoU(물체 3) {r['ign_miou_things']:.4f} · mIoU(4) {r['ign_miou_all']:.4f} · "
              f"class IoU {[round(v, 4) for v in r['ign_iou']]}")
        print(f"시간: seed {seed} 학습 {dt:.1f}초")
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    if len(seeds) > 1:
        print("요약(seed", ",".join(map(str, seeds)), ") 평균 ± standard deviation (최소~최대)")
        for key in ("miou_things", "miou_all", "img_miou_things", "img_miou_all", "dice_things", "img_dice_things",
                    "pixel_acc", "mean_acc", "fwiou", "ign_miou_things", "ign_miou_all"):
            v = torch.tensor([r[key] for r in results], dtype=torch.float64)
            print(f"  {key}: {v.mean():.4f} ± {v.std():.4f} ({v.min():.4f}~{v.max():.4f})")


if __name__ == "__main__":
    main()
