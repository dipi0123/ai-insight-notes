"""4.11장 「바꿔 보기」: 설정을 하나씩 바꿔 validation accuracy와 처리량을 본다. test는 재지 않는다.

기본 설정(Adam lr 1e-3, batch 64, hidden 128, dropout 0, 10 epoch, MLP)에서 한 번에 하나만 바꾸고 seed 0~2로 돌린다.
끝에 seed 0 기본 설정을 CPU와 MPS(있을 때만)에서 학습해 epoch당 시간을 비교한다.
「시간」으로 시작하는 줄 말고는 같은 환경에서 출력이 매번 같다.
"""
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import make_datasets, make_loader                 # noqa: E402
from train import DEFAULT, MLP, build, evaluate, fit, ms    # noqa: E402

GRID = [("기본", {}), ("lr 1e-4", {"lr": 1e-4}), ("lr 1e-2", {"lr": 1e-2}),
        ("batch 32", {"batch_size": 32}), ("batch 256", {"batch_size": 256}),
        ("hidden 32", {"hidden": 32}), ("hidden 512", {"hidden": 512}), ("dropout 0.2", {"dropout": 0.2})]
SEEDS = (0, 1, 2)


def device_run(device, sets, cfg):
    """seed 0 기본 설정을 device에서 학습한다. batch를 device로 옮기는 것 말고는 train.py와 같다."""
    model, opt, loader = build("mlp", 0, sets["train"], cfg)
    model.to(device)
    loss_fn, times, best = torch.nn.CrossEntropyLoss(), [], 0.0
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    for _ in range(cfg["epochs"]):
        model.train()
        sync()
        t0 = time.perf_counter()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sync()                                              # 계산이 끝나기를 기다린 뒤 시계를 멈춘다
        times.append(time.perf_counter() - t0)
        cpu_model = MLP(D_h=cfg["hidden"], p=cfg["dropout"])
        cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
        best = max(best, evaluate(cpu_model, make_loader(sets["val"], 1000))[1])
    return times, best


def main():
    t_all = time.perf_counter()
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}, float32, seed {list(SEEDS)}")
    sets, mean, std = make_datasets()
    val_loader = make_loader(sets["val"], 1000)
    n_train = len(sets["train"])
    print("설정 | parameter 수 | best val acc | best epoch(seed별) | epoch 10 val acc | epoch 10 train loss(epoch 평균)")
    with tempfile.TemporaryDirectory() as tmp:
        for name, change in GRID:
            cfg = {**DEFAULT, **change}
            rows, tps = [], []
            for seed in SEEDS:
                model, _, best_epoch, best_acc, hist, tt = fit("mlp", seed, sets, mean, std, cfg, tmp, val_loader,
                                                               log=lambda s: None)
                rows.append((best_acc, best_epoch, hist[-1]["val_acc"], hist[-1]["train_loss"]))
                tps.append(n_train / statistics.median(tt))
            n_param = sum(p.numel() for p in model.parameters())
            print(f"{name} | {n_param} | {ms([r[0] for r in rows])} | {[r[1] for r in rows]} | "
                  f"{ms([r[2] for r in rows])} | {ms([r[3] for r in rows])}")
            print(f"시간 {name}: 학습 처리량 {statistics.mean(tps):,.0f} samples/s (seed 평균)")

    print("\n[device] seed 0, 기본 설정")
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    if len(devices) == 1:
        print("MPS를 쓸 수 없어 CPU만 잰다")
    for dev in devices:
        times, best = device_run(dev, sets, dict(DEFAULT))
        print(f"{dev}: best val acc {best:.4f}")
        print(f"시간 {dev}: epoch 학습 시간 중앙값 {statistics.median(times):.2f}초, 첫 epoch {times[0]:.2f}초, "
              f"{n_train / statistics.median(times):,.0f} samples/s")
    print(f"시간 전체 {time.perf_counter() - t_all:.1f}초")


if __name__ == "__main__":
    main()
