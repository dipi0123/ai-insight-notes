"""6.4장 §3: 같은 backbone에 head만 바꿔 끼우기. 고정한 backbone 위에서 새 head가 얼마나 배우는지 잰다.

사전 과제(물체 하나짜리 이미지의 3 class 분류)로 backbone을 학습한 뒤, 새 과제(semantic segmentation, 배경 + 3 class)의
head만 학습한다. 네 조건을 모델 seed 5~9로 비교한다.
  (가) 사전 과제로 학습한 backbone을 고정하고 head만 학습
  (나) 무작위 초기값 backbone을 그대로 고정하고 head만 학습(BN running 통계가 초기값 평균 0·분산 1)
  (나′) 무작위 초기값 backbone의 BN running 통계만 새 과제 train 이미지로 다시 맞춘 뒤 고정하고 head만 학습
  (다) 무작위 초기값에서 backbone까지 새 과제로 학습
「시간」으로 시작하는 줄 말고는 같은 환경에서 출력이 매번 같다.
  --seeds 5,6   seed를 고른다(기본 5,6,7,8,9)
  --time-only   평가 없이 단계마다 20 step만 돌려 step당 시간을 잰다(seed는 첫 값 하나)
  --json FILE   seed별 결과를 FILE에 쓴다
  --swap        방향을 바꾼 head 교체: (다)를 다시 학습한 backbone을 고정하고 분류 head를 새로 단다((라)),
                무작위 backbone을 고정하고 같은 분류 head를 단다((마)). 물체 하나짜리 test 500장(seed 65)으로 잰다
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from backbone import SmallBackbone                          # noqa: E402
from shapes import K, PRETEXT_SEED, TEST_SEED, TRAIN_SEED, make_shapes   # noqa: E402

CFG = {"lr": 1e-3, "batch_size": 32, "steps_pretext": 2000, "steps_new": 600}
NAMES = {"a": "(가) 사전 과제 backbone 고정", "b": "(나) 무작위 backbone 고정", "b2": "(나′) 무작위 backbone, BN 통계 다시 맞춰 고정",
         "c": "(다) 무작위에서 전체 학습",
         "d": "(라) (다)의 backbone 고정 + 분류 head", "e": "(마) 무작위 backbone 고정 + 분류 head"}
SWAP_TEST_SEED = 65                                        # --swap에서만 쓰는 물체 하나짜리 test


def batches(x, y, seed):
    """shuffle한 batch를 끝없이 낸다. 4,000장 = 125 × 32라 epoch마다 125 batch."""
    loader = DataLoader(TensorDataset(x, y), batch_size=CFG["batch_size"], shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    while True:
        yield from loader


class SegHead(nn.Module):
    """C3 (B, 128, 8, 8) 위 1×1 conv로 class 점수 (B, K + 1, 8, 8)를 내고 8배 bilinear로 (B, K + 1, 64, 64)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(128, K + 1, 1)

    def forward(self, c3):
        return F.interpolate(self.conv(c3), scale_factor=8, mode="bilinear", align_corners=False)


def train_pretext(seed, data, steps):
    torch.manual_seed(seed)
    backbone, cls = SmallBackbone(), nn.Linear(128, K)
    params = list(backbone.parameters()) + list(cls.parameters())
    opt = torch.optim.AdamW(params, lr=CFG["lr"])
    backbone.train()
    t = time.perf_counter()
    for step, (xb, yb) in zip(range(steps), batches(*data, seed)):
        logits = cls(backbone(xb)["c4"].mean((2, 3)))          # C4를 GAP → (B, 128) → (B, 3)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return backbone, cls, time.perf_counter() - t


def recalibrate_bn(backbone, x, bs=32):
    """weight는 그대로 두고 BN running 통계만 x로 다시 센다. train mode·no_grad forward, 누적 평균(momentum=None)."""
    bns = [m for m in backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()                                # 평균 0·분산 1로 되돌리고 센 batch 수를 0으로
        m.momentum = None                                      # 지수 이동 평균 대신 모든 batch의 단순 평균
    backbone.train()
    with torch.no_grad():
        for i in range(0, len(x), bs):
            backbone(x[i:i + bs])
    for m in bns:
        m.momentum = 0.1                                       # PyTorch 기본값으로 되돌린다
    backbone.eval()


def train_new(cond, seed, backbone, data, steps):
    """새 head를 학습한다. cond가 'c'가 아니면 backbone을 고정한다."""
    torch.manual_seed(100 + seed)
    head = SegHead()
    frozen = cond != "c"
    if frozen:
        backbone.requires_grad_(False)
        backbone.eval()                                        # BN은 저장된 통계를 쓰고 바꾸지 않는다
        params = list(head.parameters())
    else:
        backbone.train()
        params = list(backbone.parameters()) + list(head.parameters())
    before = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=CFG["lr"])
    losses, t = [], time.perf_counter()
    x, y = data
    if frozen:                                                 # 고정한 backbone의 C3는 바뀌지 않으므로 한 번만 계산해 둔다
        with torch.no_grad():
            x = torch.cat([backbone(x[i:i + 100])["c3"] for i in range(0, len(x), 100)])
    t_feat, t = time.perf_counter() - t, time.perf_counter()  # C3 계산 시간(전체 학습이면 0에 가깝다)
    for step, (xb, yb) in zip(range(steps), batches(x, y, 100 + seed)):   # batch 순서는 이미지로 돌 때와 같다
        c3 = xb if frozen else backbone(xb)["c3"]
        loss = F.cross_entropy(head(c3), yb)                    # 픽셀마다 cross-entropy의 평균
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    dt = time.perf_counter() - t
    changed = sum(p.numel() for p, b in zip(params, before) if not torch.equal(p.detach(), b))
    return head, losses, changed, t_feat + dt, t_feat


def confusion(backbone, head, x, sem, bs=100):
    """eval mode에서 모든 test 픽셀의 (K + 1) × (K + 1) confusion matrix. 행 정답, 열 예측."""
    backbone.eval()
    n = K + 1
    cm = torch.zeros(n, n, dtype=torch.int64)
    with torch.no_grad():
        for i in range(0, len(x), bs):
            pred = head(backbone(x[i:i + bs])["c3"]).argmax(1)
            cm += torch.bincount(sem[i:i + bs].flatten() * n + pred.flatten(), minlength=n * n).reshape(n, n)
    return cm


def iou_from_cm(cm):
    """class마다 IoU = n_ii / (t_i + Σ_j n_ji − n_ii), Long 등의 mean IU."""
    tp = cm.diag().double()
    iou = tp / (cm.sum(1).double() + cm.sum(0).double() - tp)
    return iou.tolist(), iou.mean().item()


def accuracy(backbone, cls, x, y, bs=500):
    backbone.eval()
    with torch.no_grad():
        pred = torch.cat([cls(backbone(x[i:i + bs])["c4"].mean((2, 3))).argmax(1) for i in range(0, len(x), bs)])
    return (pred == y).float().mean().item()


def load_data():
    pre = make_shapes(4000, PRETEXT_SEED, num_objects=1)
    pre_y = torch.cat(pre["labels"])                            # 물체가 하나라 이미지마다 label 하나
    tr, te = make_shapes(4000, TRAIN_SEED), make_shapes(500, TEST_SEED)
    return (pre["images"], pre_y), (tr["images"], tr["semantic"]), (te["images"], te["semantic"])


def run_seed(seed, pre, train, test):
    res = {"seed": seed}
    backbone, cls, t_pre = train_pretext(seed, pre, CFG["steps_pretext"])
    res["pretext_train_acc"] = accuracy(backbone, cls, *pre)
    print(f"[seed {seed}] 사전 과제 train accuracy {res['pretext_train_acc']:.4f}")
    print(f"시간: seed {seed} 사전 과제 {t_pre:.1f}초")
    for cond in ("a", "b", "b2", "c"):
        if cond == "a":
            bb = backbone
        else:
            torch.manual_seed(seed)                             # 사전 과제 학습 전 backbone과 같은 초기값
            bb = SmallBackbone()
        if cond == "b2":
            t_bn = time.perf_counter()
            recalibrate_bn(bb, train[0])                         # 새 과제 train 4,000장, 난수를 쓰지 않는다
            print(f"시간: seed {seed} BN 통계 다시 세기 {time.perf_counter() - t_bn:.1f}초")
        head, losses, changed, dt, _ = train_new(cond, seed, bb, train, CFG["steps_new"])
        per, miou = iou_from_cm(confusion(bb, head, *test))
        res[cond] = {"miou": miou, "iou": per, "changed_params": changed, "last50_loss": statistics.mean(losses[-50:]),
                     "first_loss": losses[0]}
        line = (f"  {NAMES[cond]}: test mIoU {miou:.4f} · class별 IoU(배경, 정사각형, 원, 삼각형) "
                f"{[round(v, 4) for v in per]} · 바뀐 parameter {changed:,} · 첫 loss {losses[0]:.4f} · "
                f"마지막 50 step 평균 loss {res[cond]['last50_loss']:.4f}")
        if cond != "c":                                         # 고정한 backbone의 C3 크기(test 앞 100장, eval mode)
            res[cond]["c3_std"] = c3_std(bb, test[0][:100])
            line += f" · C3 standard deviation {res[cond]['c3_std']:.4f}"
        print(line)
        print(f"시간: seed {seed} {NAMES[cond]} {dt:.1f}초")
    return res


def time_only(seed, pre, train, steps=20):
    backbone, _, t_pre = train_pretext(seed, pre, steps)
    print(f"시간: 사전 과제 {1000 * t_pre / steps:.1f} ms/step")
    _, _, _, t_fz, t_feat = train_new("b", seed, backbone, train, steps)
    t_fz -= t_feat
    print(f"시간: 고정 backbone의 C3 계산 {t_feat:.1f}초 + head {1000 * t_fz / steps:.1f} ms/step")
    torch.manual_seed(seed)
    _, _, _, t_full, _ = train_new("c", seed, SmallBackbone(), train, steps)
    print(f"시간: 전체 학습 {1000 * t_full / steps:.1f} ms/step")
    est = (CFG["steps_pretext"] * t_pre + CFG["steps_new"] * (3 * t_fz + t_full)) / steps + 4 * t_feat
    print(f"시간: seed 하나 학습 어림 {est:.0f}초")


def train_cls_head(seed, backbone, data, steps):
    """backbone을 고정하고 C4 GAP 위 Linear(128, K) 분류 head만 학습한다."""
    torch.manual_seed(200 + seed)
    cls = nn.Linear(128, K)
    backbone.requires_grad_(False)
    backbone.eval()
    opt = torch.optim.AdamW(cls.parameters(), lr=CFG["lr"])
    t = time.perf_counter()
    for step, (xb, yb) in zip(range(steps), batches(*data, 200 + seed)):
        with torch.no_grad():
            f = backbone(xb)["c4"].mean((2, 3))
        loss = F.cross_entropy(cls(f), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return cls, time.perf_counter() - t


def recall_per_class(backbone, cls, x, y, bs=500):
    backbone.eval()
    with torch.no_grad():
        pred = torch.cat([cls(backbone(x[i:i + bs])["c4"].mean((2, 3))).argmax(1) for i in range(0, len(x), bs)])
    return (pred == y).float().mean().item(), [(pred[y == c] == c).float().mean().item() for c in range(K)]


def c3_std(backbone, x, train_mode=False):
    backbone.train(train_mode)
    with torch.no_grad():
        return backbone(x)["c3"].std().item()


def run_swap(seed, pre, train, test, swap_test):
    res = {"seed": seed}
    torch.manual_seed(seed)
    bb = SmallBackbone()
    head, _, _, dt, _ = train_new("c", seed, bb, train, CFG["steps_new"])
    _, miou = iou_from_cm(confusion(bb, head, *test))
    res["c_miou"] = miou
    print(f"[seed {seed}] (다) 다시 학습: test mIoU {miou:.4f}")
    print(f"시간: seed {seed} (다) {dt:.1f}초")
    torch.manual_seed(seed)
    rand = SmallBackbone()
    xs = test[0][:100]
    res["c3_std"] = {"random_eval": c3_std(rand, xs), "random_train_mode": c3_std(rand, xs, True),
                     "trained_eval": c3_std(bb, xs)}
    torch.manual_seed(seed)
    rand = SmallBackbone()                                     # train mode forward가 BN 통계를 바꿨으니 다시 만든다
    print("  C3 standard deviation(test 앞 100장): 무작위 eval {random_eval:.6f} · 무작위 train mode {random_train_mode:.4f}"
          " · (다)의 backbone eval {trained_eval:.4f}".format(**res["c3_std"]))
    for cond, b in (("d", bb), ("e", rand)):
        cls, dt = train_cls_head(seed, b, pre, CFG["steps_new"])
        acc, rec = recall_per_class(b, cls, *swap_test)
        res[cond] = {"acc": acc, "recall": rec}
        print(f"  {NAMES[cond]}: test accuracy {acc:.4f} · class별 recall(정사각형, 원, 삼각형) {[round(v, 4) for v in rec]}")
        print(f"시간: seed {seed} {NAMES[cond]} {dt:.1f}초")
    return res


def summarize_swap(results):
    print("요약(물체 하나짜리 test accuracy, seed별 · 평균 ± standard deviation · 최솟값~최댓값)")
    for cond in "de":
        v = [r[cond]["acc"] for r in results]
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        print(f"  {NAMES[cond]}: {[round(x, 4) for x in v]} · {statistics.mean(v):.4f} ± {sd:.4f} · {min(v):.4f}~{max(v):.4f}")
    d = [r["d"]["acc"] - r["e"]["acc"] for r in results]
    print(f"  d − e: {[round(x, 4) for x in d]} · 양수인 seed {sum(x > 0 for x in d)}/{len(d)}")


def summarize(results):
    print("요약(test mIoU, seed별 · 평균 ± standard deviation · 최솟값~최댓값)")
    for cond in ("a", "b", "b2", "c"):
        v = [r[cond]["miou"] for r in results]
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        print(f"  {NAMES[cond]}: {[round(x, 4) for x in v]} · {statistics.mean(v):.4f} ± {sd:.4f} · "
              f"{min(v):.4f}~{max(v):.4f}")
    acc = [r["pretext_train_acc"] for r in results]
    print(f"  사전 과제 train accuracy: {[round(x, 4) for x in acc]} · 0.9 이상인 seed {sum(x >= 0.9 for x in acc)}/{len(acc)}")
    for a, b in (("a", "b2"), ("a", "b"), ("b2", "b"), ("c", "a")):
        d = [r[a]["miou"] - r[b]["miou"] for r in results]
        print(f"  {a} − {b}: {[round(x, 4) for x in d]} · 양수인 seed {sum(x > 0 for x in d)}/{len(d)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--swap", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    print("torch", torch.__version__, "thread", torch.get_num_threads(), "설정", CFG)
    t = time.perf_counter()
    pre, train, test = load_data()
    print(f"시간: 데이터 생성 {time.perf_counter() - t:.1f}초")
    if args.time_only:
        time_only(seeds[0], pre, train)
        sys.exit()
    if args.swap:
        sw = make_shapes(500, SWAP_TEST_SEED, num_objects=1)
        swap_test = (sw["images"], torch.cat(sw["labels"]))
        results = [run_swap(s, pre, train, test, swap_test) for s in seeds]
        summarize_swap(results)
    else:
        results = [run_seed(s, pre, train, test) for s in seeds]
        summarize(results)
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1))
