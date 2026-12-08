"""6.2장 §2·§4·§5, 실행 결과: B′에서 작은 CNN 둘을 처음부터 학습하고 조건마다 test를 한 번 잰다.

조건 넷(a: VGG형·augmentation 없음, b: VGG형·자르기, c: VGG형·자르기 + 좌우 뒤집기, d: ResNet-8·자르기)을
모델 seed 5~9로 15 epoch씩 학습한다. epoch마다 validation accuracy가 가장 높은 epoch의 weight를 골라 test를 한 번 잰다.
「시간」으로 시작하는 줄 말고는 같은 환경에서 출력이 매번 같다.
  --seeds 5,6   seed를 고른다(기본 5,6,7,8,9)
  --conds abcd  조건을 고른다(기본 abcd)
  --timing      평가 없이 조건마다 20 step만 돌려 step당 시간을 잰다
  --json FILE   그림에 쓴 값(epoch별 기록, confusion matrix, test 예측)을 FILE에 쓴다
"""
import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from data import K, load_splits                             # noqa: E402
from models import build, n_params                          # noqa: E402

CONDS = {"a": ("(가)", "vgg", False, False), "b": ("(나)", "vgg", True, False),
         "c": ("(다)", "vgg", True, True), "d": ("(라)", "resnet8", True, False)}
CFG = {"lr": 1e-3, "weight_decay": 0.05, "batch_size": 128, "epochs": 15, "pad": 4, "flip_p": 0.5}


def random_crop(x, pad, g):
    """네 변에 0을 pad픽셀씩 덧댄 뒤 예제마다 따로 뽑은 offset에서 원래 크기로 자른다(6.1장 §4.2)."""
    B, _, H, W = x.shape
    p = F.pad(x, (pad, pad, pad, pad))
    oy, ox = torch.randint(0, 2 * pad + 1, (2, B), generator=g)
    return torch.stack([p[b, :, oy[b]:oy[b] + H, ox[b]:ox[b] + W] for b in range(B)])


def random_hflip(x, p, g):
    """예제마다 확률 p로 좌우 뒤집기. label은 그대로 둔다."""
    m = torch.rand(len(x), generator=g) < p
    return torch.where(m[:, None, None, None], x.flip(-1), x)


def augment(x, crop, flip, g):
    if crop:
        x = random_crop(x, CFG["pad"], g)
    if flip:
        x = random_hflip(x, CFG["flip_p"], g)
    return x


def train_one_epoch(model, loader, opt, sched, crop, flip, g, mean, std, max_steps=None):
    model.train()
    total, n, first, steps = 0.0, 0, None, 0
    for xb, yb in loader:                                    # xb (128, 3, 32, 32) 0~1
        xb = (augment(xb, crop, flip, g) - mean[:, None, None]) / std[:, None, None]
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()                                         # cosine schedule은 step마다
        first = loss.item() if first is None else first
        total, n, steps = total + loss.item() * len(yb), n + len(yb), steps + 1
        if max_steps is not None and steps >= max_steps:
            break
    return total / n, first, steps


def evaluate(model, x, y, mean, std, bs=500):
    """eval mode와 no_grad에서 loss, accuracy, confusion matrix(행 정답, 열 예측), 예측을 낸다."""
    model.eval()
    loss_sum, cm, preds = 0.0, torch.zeros(K, K, dtype=torch.int64), []
    with torch.no_grad():
        for i in range(0, len(y), bs):
            logits = model((x[i:i + bs] - mean[:, None, None]) / std[:, None, None])
            loss_sum += F.cross_entropy(logits, y[i:i + bs], reduction="sum").item()
            pred = logits.argmax(1)
            cm += torch.bincount(y[i:i + bs] * K + pred, minlength=K * K).reshape(K, K)
            preds.append(pred)
    return loss_sum / len(y), cm.diag().sum().item() / len(y), cm, torch.cat(preds)


def top_pair(cm):
    off = cm.clone()
    off.fill_diagonal_(0)
    k = int(off.argmax())                                    # 같은 값이 여럿이면 첫 위치
    return k // K, k % K, int(off.view(-1)[k])


def run(key, seed, splits, mean, std, timing=False):
    name, arch, crop, flip = CONDS[key]
    model = build(arch, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    xtr, ytr = splits["train"]
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=CFG["batch_size"], shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    total_steps = CFG["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=0.0)
    g_aug = torch.Generator().manual_seed(1000 + seed)
    if timing:
        t = time.perf_counter()
        _, _, steps = train_one_epoch(model, loader, opt, sched, crop, flip, g_aug, mean, std, max_steps=20)
        return (time.perf_counter() - t) / steps
    print(f"[{name} {arch}, 자르기 {int(crop)}, 뒤집기 {int(flip)} · seed {seed}]")
    hist, best, best_acc, first, t0 = [], None, -1.0, None, time.perf_counter()
    for epoch in range(1, CFG["epochs"] + 1):
        tr_loss, f, _ = train_one_epoch(model, loader, opt, sched, crop, flip, g_aug, mean, std)
        first = f if first is None else first
        va_loss, va_acc, _, _ = evaluate(model, *splits["val"], mean, std)
        star = va_acc > best_acc
        if star:                                             # 같으면 앞 epoch를 그대로 둔다
            best_acc, best = va_acc, (epoch, copy.deepcopy(model.state_dict()))
        hist.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "val_acc": va_acc})
        print(f"  epoch {epoch:2d}/{CFG['epochs']} · train loss {tr_loss:.4f} · val loss {va_loss:.4f} · "
              f"val acc {va_acc:.4f}{' *' if star else ''}")
    train_time = time.perf_counter() - t0
    model.load_state_dict(best[1])                           # 고른 epoch의 weight로 바꾼다
    _, tr_acc, _, _ = evaluate(model, *splits["train"], mean, std)
    te_loss, te_acc, cm, pred = evaluate(model, *splits["test"], mean, std)   # test는 여기서 한 번
    rec = (cm.diag() / cm.sum(1)).tolist()
    r07, r89 = sum(rec[:8]) / 8, (rec[8] + rec[9]) / 2
    a, b, cnt = top_pair(cm)
    print(f"  첫 loss {first:.4f} · 고른 epoch {best[0]} · val acc {best_acc:.4f} · train acc {tr_acc:.4f} · "
          f"test acc {te_acc:.4f} (loss {te_loss:.4f}) · 차이 {tr_acc - te_acc:+.4f}")
    print(f"  recall 0~7 평균 {r07:.4f} · 8·9 평균 {r89:.4f} · 가장 많이 헷갈린 쌍 {a}→{b} {cnt}개 · "
          f"class별 {[round(v, 3) for v in rec]}")
    print(f"시간: {name} seed {seed} 학습 {train_time:.1f}초")
    return {"cond": key, "seed": seed, "params": n_params(model), "first_loss": first, "best_epoch": best[0],
            "val_acc": best_acc, "train_acc": tr_acc, "test_acc": te_acc, "test_loss": te_loss,
            "recall": rec, "r07": r07, "r89": r89, "top_pair": [a, b, cnt], "cm": cm.tolist(),
            "hist": hist, "pred": pred.tolist(), "time": train_time}


def ms(v):
    return f"{statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def summary(res, seeds):
    print("\n요약(seed " + ",".join(map(str, seeds)) + ")")
    for key in CONDS:
        rs = [res[(key, s)] for s in seeds if (key, s) in res]
        if not rs:
            continue
        print(f"{CONDS[key][0]} parameter {rs[0]['params']:,} · test acc {ms([r['test_acc'] for r in rs])} · "
              f"train acc {ms([r['train_acc'] for r in rs])} · 차이 {ms([r['train_acc'] - r['test_acc'] for r in rs])} · "
              f"recall 0~7 {ms([r['r07'] for r in rs])} · 8·9 {ms([r['r89'] for r in rs])} · "
              f"고른 epoch {[r['best_epoch'] for r in rs]}")
    def per_seed(k1, k2, f):
        return [f(res[(k1, s)]) - f(res[(k2, s)]) for s in seeds if (k1, s) in res and (k2, s) in res]
    h1 = per_seed("c", "b", lambda r: r["r89"])
    if h1:
        ok = sum(d <= -0.3 for d in h1)
        print(f"H1 (다)의 8·9 recall이 (나)보다 0.3 이상 낮다: {ok}/{len(h1)} seed, 차이 {[round(d, 4) for d in h1]}")
    for label, k1, k2, f in [("M1 (나) − (가) test acc", "b", "a", lambda r: r["test_acc"]),
                             ("M2 (다) − (나) recall 0~7 평균", "c", "b", lambda r: r["r07"]),
                             ("M3 (라) − (나) test acc", "d", "b", lambda r: r["test_acc"])]:
        d = per_seed(k1, k2, f)
        if d:
            print(f"{label}: {ms(d)}, seed별 {[round(v, 4) for v in d]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--conds", default="abcd")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}, 설정 {CFG}")
    t = time.perf_counter()
    splits, mean, std = load_splits()
    print(f"시간: 데이터 8,000장 생성 {time.perf_counter() - t:.2f}초")
    if args.timing:
        for key in args.conds:
            print(f"시간: {CONDS[key][0]} {1000 * run(key, seeds[0], splits, mean, std, timing=True):.0f} ms/step")
        return
    res = {}
    for seed in seeds:
        for key in args.conds:
            res[(key, seed)] = run(key, seed, splits, mean, std)
    summary(res, seeds)
    if args.json:
        Path(args.json).write_text(json.dumps([dict(v) for v in res.values()], ensure_ascii=False))


if __name__ == "__main__":
    main()
