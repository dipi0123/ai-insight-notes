"""6.7장 §2.7: encoder-decoder 세 조건을 합성 도형의 semantic segmentation으로 학습하고 test에서 잰다.

  (가) nearest + 1×1 conv로 키우고 같은 해상도의 encoder feature를 이어 붙인다(skip)
  (나) transposed convolution(2×2, stride 2)으로 키우고 skip
  (다) (가)와 같은 upsampling, skip 없음
가설을 세운 실험이 아니라 측정이다. 「시간」으로 시작하는 줄 말고는 같은 환경에서 출력이 매번 같다.
  --seeds 5,6     모델 seed를 고른다(기본 5,6,7,8,9)
  --time-only N   평가 없이 조건마다 N step만 돌려 step당 시간을 잰다(seed는 첫 값 하나)
  --json FILE     seed별 결과를 FILE에 쓴다
  --dump FILE     첫 seed의 세 조건에서 test 앞 8장의 예측 semantic map을 FILE에 쓴다(그림용)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from seg_net import NAMES, build, n_params                 # noqa: E402
from shapes import TEST_SEED, TRAIN_SEED, make_shapes      # noqa: E402

CFG = {"lr": 1e-3, "batch_size": 32, "steps": 300}
NC = 4                                                      # 배경 + 정사각형·원·삼각형


def batches(x, y, seed):
    """shuffle한 batch를 끝없이 낸다. 4,000장 = 125 × 32라 epoch마다 125 batch."""
    loader = DataLoader(TensorDataset(x, y), batch_size=CFG["batch_size"], shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    while True:
        yield from loader


def train(cond, seed, data, steps):
    net = build(cond, seed)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"])
    net.train()
    losses, t = [], time.perf_counter()
    for _, (xb, yb) in zip(range(steps), batches(*data, seed)):
        loss = F.cross_entropy(net(xb), yb)                     # logit (B, 4, 64, 64), 정답 (B, 64, 64): 픽셀마다 CE의 평균
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return net, losses, time.perf_counter() - t


def predict(net, x, bs=100):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def scores(pred, sem):
    """모든 test 픽셀의 4 × 4 confusion matrix(행 정답, 열 예측)에서 class별 IoU·Dice."""
    cm = torch.bincount(sem.flatten() * NC + pred.flatten(), minlength=NC * NC).reshape(NC, NC).double()
    tp, fp, fn = cm.diag(), cm.sum(0) - cm.diag(), cm.sum(1) - cm.diag()
    iou, dice = tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)
    return {"iou": iou.tolist(), "dice": dice.tolist(), "miou_things": iou[1:].mean().item(),
            "miou_all": iou.mean().item(), "dice_things": dice[1:].mean().item(),
            "pixel_acc": (tp.sum() / cm.sum()).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--time-only", type=int, default=0)
    ap.add_argument("--json")
    ap.add_argument("--dump")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    print("torch", torch.__version__, "thread", torch.get_num_threads(), "설정", CFG)
    t = time.perf_counter()
    tr, te = make_shapes(4000, TRAIN_SEED), make_shapes(500, TEST_SEED)
    train_data, (x_te, y_te) = (tr["images"], tr["semantic"]), (te["images"], te["semantic"])
    print(f"시간: 데이터 생성 {time.perf_counter() - t:.1f}초")
    print("test 픽셀 비율(배경·정사각형·원·삼각형)",
          [round(v, 4) for v in (torch.bincount(y_te.flatten(), minlength=NC) / y_te.numel()).tolist()])
    for cond in "abc":
        net = build(cond, 0)
        dec = n_params(net.dec) + n_params(net.classifier)
        print(f"{NAMES[cond]}: parameter encoder(C0~C3) {n_params(net.encoder):,} · decoder {dec:,} · 전체 {n_params(net):,}")
    if args.time_only:
        for cond in "abc":
            _, _, dt = train(cond, seeds[0], train_data, args.time_only)
            print(f"시간: {NAMES[cond]} {args.time_only} step {dt:.2f}초 · {1000 * dt / args.time_only:.0f} ms/step")
        return
    results, dump = [], {}
    for seed in seeds:
        res = {"seed": seed}
        for cond in "abc":
            net, losses, dt = train(cond, seed, train_data, CFG["steps"])
            pred = predict(net, x_te)
            s = scores(pred, y_te)
            s["loss_100"] = [statistics.mean(losses[i:i + 100]) for i in range(0, len(losses), 100)]
            s["loss_first10"], s["loss_last10"] = statistics.mean(losses[:10]), statistics.mean(losses[-10:])
            res[cond] = s
            print(f"[seed {seed}] {NAMES[cond]}: mIoU(물체 3) {s['miou_things']:.4f} · mIoU(4) {s['miou_all']:.4f} · "
                  f"Dice(물체 3) {s['dice_things']:.4f} · pixel acc {s['pixel_acc']:.4f}")
            print(f"    class IoU(배경·정사각형·원·삼각형) {[round(v, 4) for v in s['iou']]}")
            print(f"    loss 100 step 평균 {[round(v, 4) for v in s['loss_100']]} · 첫 10 step {s['loss_first10']:.4f}"
                  f" · 마지막 10 step {s['loss_last10']:.4f}")
            print(f"시간: seed {seed} {NAMES[cond]} 학습 {dt:.1f}초")
            if args.dump and seed == seeds[0]:
                dump[cond] = pred[:8].tolist()
        results.append(res)
    if args.dump:
        dump["truth"] = y_te[:8].tolist()
        Path(args.dump).write_text(json.dumps(dump))
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    if len(seeds) > 1:
        print("요약(seed", ",".join(map(str, seeds)), ") 평균 ± standard deviation")
        for cond in "abc":
            for key in ("miou_things", "miou_all", "dice_things"):
                v = [r[cond][key] for r in results]
                print(f"  {NAMES[cond]} {key}: {statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}"
                      f" ({min(v):.4f}~{max(v):.4f}) · seed별 {[round(x, 4) for x in v]}")


if __name__ == "__main__":
    main()
