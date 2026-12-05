"""4.11장 §2~§7: MNIST 숫자 classifier를 학습하고, validation accuracy로 best checkpoint를 골라 test를 한 번 잰다.

MLP 784-128-10과 linear 784-10을 seed 0~4로 10 epoch씩 학습한다. 「시간」으로 시작하는 줄 말고는 같은 환경에서 출력이 매번 같다.
  --out DIR   checkpoint를 DIR에 남긴다(주지 않으면 임시 폴더에 쓰고 끝나면 지운다)
  --json FILE 그림에 쓴 값(seed 0의 epoch별 기록, class별 recall, 숫자 표본)을 FILE에 쓴다
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 data.py를 찾는다
from data import make_datasets, make_loader                 # noqa: E402

K = 10
DEFAULT = {"lr": 1e-3, "batch_size": 64, "hidden": 128, "dropout": 0.0, "epochs": 10}


class MLP(nn.Module):
    def __init__(self, D=784, D_h=128, K=10, p=0.0):
        super().__init__()
        self.hidden = nn.Linear(D, D_h)                     # weight (D_h, D)
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()
        self.out = nn.Linear(D_h, K)                        # weight (K, D_h)

    def forward(self, X):                                   # (B, D) -> logit (B, K)
        return self.out(self.drop(torch.relu(self.hidden(X))))


def build(kind, seed, train_ds, cfg):
    """seed를 정하고 모델 -> optimizer -> loader 순서로 만든다. 이어 학습도 같은 순서로 만든다."""
    torch.manual_seed(seed)
    model = MLP(D_h=cfg["hidden"], p=cfg["dropout"]) if kind == "mlp" else nn.Linear(784, K)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loader = make_loader(train_ds, cfg["batch_size"], seed=seed)
    return model, opt, loader


def train_one_epoch(model, loader, loss_fn, opt):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:                                   # xb (B, 784), yb (B,)
        loss = loss_fn(model(xb), yb)                       # batch 평균 loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        total, n = total + loss.item() * len(yb), n + len(yb)
    return total / n                                        # 예제 수로 가중한 epoch 평균


def evaluate(model, loader, K=K):
    model.eval()
    loss_sum, cm = 0.0, torch.zeros(K, K, dtype=torch.int64)    # cm[정답, 예측]
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss_sum += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
            cm += torch.bincount(yb * K + logits.argmax(1), minlength=K * K).reshape(K, K)
    n = cm.sum().item()
    return loss_sum / n, cm.diag().sum().item() / n, cm


def save_checkpoint(path, model, opt, loader, epoch, mean, std, cfg):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                "rng": torch.get_rng_state(), "generator": loader.generator.get_state(),
                "mean": mean, "std": std, "config": cfg}, path)


def first_batch_loss(kind, seed, train_ds, cfg):
    model, _, loader = build(kind, seed, train_ds, cfg)     # 학습에 쓰지 않는 사본으로 잰다
    xb, yb = next(iter(loader))
    with torch.no_grad():
        return nn.functional.cross_entropy(model(xb), yb).item()


def fit(kind, seed, sets, mean, std, cfg, ckpt_dir, val_loader, log=print):
    model, opt, loader = build(kind, seed, sets["train"], cfg)
    loss_fn, best_acc, best_epoch, path = nn.CrossEntropyLoss(), -1.0, None, Path(ckpt_dir) / f"{kind}-seed{seed}-best.pt"
    hist, train_time = [], []
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, loader, loss_fn, opt)
        train_time.append(time.perf_counter() - t0)
        val_loss, val_acc, _ = evaluate(model, val_loader)
        if val_acc > best_acc:                              # 동점이면 앞 epoch를 그대로 둔다
            best_acc, best_epoch = val_acc, epoch
            save_checkpoint(path, model, opt, loader, epoch, mean, std, cfg)
        hist.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        log(f"  epoch {epoch:2d}/{cfg['epochs']} · train loss {train_loss:.4f} · val loss {val_loss:.4f} · "
            f"val acc {val_acc:.4f}" + (" *" if best_epoch == epoch else ""))
    return model, path, best_epoch, best_acc, hist, train_time


def test_once(kind, path, test_loader):
    ckpt = torch.load(path)                                 # weights_only=True(기본): tensor·dict·숫자·문자열만
    model = MLP(D_h=ckpt["config"]["hidden"], p=ckpt["config"]["dropout"]) if kind == "mlp" else nn.Linear(784, K)
    model.load_state_dict(ckpt["model"])
    return evaluate(model, test_loader), ckpt["epoch"]


def ms(xs):
    return f"{statistics.mean(xs):.4f} ± {statistics.stdev(xs):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="checkpoint를 남길 폴더(없으면 임시 폴더)")
    ap.add_argument("--json", help="그림에 쓴 값을 쓸 파일")
    args = ap.parse_args()
    t_all = time.perf_counter()
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}, float32")
    t0 = time.perf_counter()
    sets, mean, std = make_datasets()
    print(f"시간 데이터 풀기·나누기 {time.perf_counter() - t0:.1f}초")
    print("크기:", {k: len(v) for k, v in sets.items()}, f"train 평균 {mean:.4f}, standard deviation {std:.4f}")
    cfg = dict(DEFAULT)
    val_loader, test_loader = make_loader(sets["val"], 1000), make_loader(sets["test"], 1000)
    for kind in ("linear", "mlp"):
        m, _, _ = build(kind, 0, sets["train"], cfg)
        print(kind, "parameter 수", sum(p.numel() for p in m.parameters()))
    print(f"학습 전 첫 batch loss (log 10 = {torch.log(torch.tensor(10.0)).item():.4f})")
    for kind in ("linear", "mlp"):
        print(f"  {kind}: seed 0~4 =", [round(first_batch_loss(kind, s, sets["train"], cfg), 4) for s in range(5)])

    results, js = {"linear": [], "mlp": []}, {}
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_dir = Path(args.out) if args.out else Path(tmp)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for seed in range(5):
            for kind in ("linear", "mlp"):
                print(f"[{kind} seed {seed}]")
                model, path, best_epoch, best_acc, hist, tt = fit(kind, seed, sets, mean, std, cfg, ckpt_dir, val_loader)
                (_, last_acc, _) = evaluate(model, test_loader)          # M1: 비교용으로만 잰다
                (test_loss, test_acc, cm), ep = test_once(kind, path, test_loader)
                recall = (cm.diag() / cm.sum(1)).tolist()
                n_train = len(sets["train"])
                print(f"  고른 epoch {ep}, val acc {best_acc:.4f} | test acc {test_acc:.4f}, loss {test_loss:.4f}"
                      f" | 마지막 epoch test acc {last_acc:.4f}")
                print(f"시간 {kind} seed {seed}: 학습 {sum(tt):.1f}초, epoch 중앙값 {statistics.median(tt):.2f}초, "
                      f"{n_train / statistics.median(tt):,.0f} samples/s")
                results[kind].append({"seed": seed, "best_epoch": ep, "val_acc": best_acc, "test_acc": test_acc,
                                      "test_loss": test_loss, "last_test_acc": last_acc, "recall": recall,
                                      "cm": cm.tolist(), "hist": hist})

    print("\n[요약] seed 0~4, test 10,000개의 accuracy (괄호는 고른 epoch)")
    print("seed  linear        MLP          MLP 마지막 epoch")
    for lin, mlp in zip(results["linear"], results["mlp"]):
        print(f"{lin['seed']}     {lin['test_acc']:.4f} ({lin['best_epoch']:2d})  {mlp['test_acc']:.4f} ({mlp['best_epoch']:2d})"
              f"  {mlp['last_test_acc']:.4f}")
    for kind in ("linear", "mlp"):
        r = results[kind]
        print(f"{kind:6s}  고른 epoch {ms([x['test_acc'] for x in r])}  마지막 {ms([x['last_test_acc'] for x in r])}")
    wins = sum(m["test_acc"] > l["test_acc"] for l, m in zip(results["linear"], results["mlp"]))
    diff = [m["test_acc"] - l["test_acc"] for l, m in zip(results["linear"], results["mlp"])]
    print(f"H1 MLP > linear: {wins}/5 seed, 차이 {ms(diff)} ({min(diff):.4f} ~ {max(diff):.4f})")
    for key, name in (("test_loss", "test loss(고른 epoch)"), ("val_acc", "val acc(고른 epoch)")):
        print(f"{name}: linear {ms([x[key] for x in results['linear']])}, mlp {ms([x[key] for x in results['mlp']])}")
    same = sum(x["best_epoch"] == 10 for x in results["mlp"])
    print(f"M1 MLP 고른 epoch = 마지막 epoch인 seed {same}/5, 고른 − 마지막 test acc "
          f"{ms([x['test_acc'] - x['last_test_acc'] for x in results['mlp']])}")

    print("\n[class별 test recall] seed 0 고른 checkpoint, seed 0~4 평균")
    print("class | linear seed 0 | MLP seed 0 | linear 평균 | MLP 평균 | test 개수")
    n_class = torch.tensor(results["mlp"][0]["cm"]).sum(1).tolist()
    for c in range(K):
        lin = [r["recall"][c] for r in results["linear"]]
        mlp = [r["recall"][c] for r in results["mlp"]]
        print(f"{c} | {lin[0]:.4f} | {mlp[0]:.4f} | {statistics.mean(lin):.4f} | {statistics.mean(mlp):.4f} | {n_class[c]}")
    for kind in ("linear", "mlp"):
        cm = torch.tensor(results[kind][0]["cm"])
        off = cm.clone().fill_diagonal_(0)
        top = torch.topk(off.flatten(), 5)
        pairs = [(i // K, i % K, v) for v, i in zip(top.values.tolist(), top.indices.tolist())]
        print(f"{kind} seed 0: 틀린 수 {off.sum().item()}, 많이 틀린 (정답, 예측, 개수)")
        print("  ", pairs)
    print(f"시간 전체 {time.perf_counter() - t_all:.1f}초")

    if args.json:
        firsts = {}
        for i, c in enumerate(sets["train"].y.tolist()):
            firsts.setdefault(c, i)
            if len(firsts) == K:
                break
        digits = [{"label": c, "index": firsts[c],
                   "pixels": [round(v * 255) for v in sets["train"].x[firsts[c]].tolist()]} for c in range(K)]
        js = {"mlp": results["mlp"][0], "linear": results["linear"][0], "digits": digits,
              "mean": mean, "std": std}
        Path(args.json).write_text(json.dumps(js))


if __name__ == "__main__":
    main()
