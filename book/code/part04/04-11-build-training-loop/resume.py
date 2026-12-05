"""4.11장 §6: checkpoint에서 이어 간 학습이 끊지 않은 학습과 같은지 새 프로세스로 확인한다.

MLP 기본 설정, seed 0~4마다 프로세스 셋을 따로 띄운다.
  full:   끊지 않고 10 epoch 학습한다
  first:  5 epoch 학습하고 checkpoint(model·optimizer·torch 전역 RNG·DataLoader generator·epoch)를 저장한다
  second: 같은 seed와 순서로 모든 객체를 다시 만들고 checkpoint를 불러 epoch 6~10을 학습한다
full과 second의 parameter와 Adam 상태를 비교한다. 파일은 임시 폴더에 쓰고 끝나면 지운다.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import make_datasets, make_loader                 # noqa: E402
from train import DEFAULT, build, evaluate, save_checkpoint, train_one_epoch   # noqa: E402

STOP, KIND = 5, "mlp"


def run_epochs(model, opt, loader, val_loader, first, last):
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(first, last + 1):                    # train.py의 fit과 같은 호출 순서
        train_one_epoch(model, loader, loss_fn, opt)
        evaluate(model, val_loader)                         # 평가도 그대로 해야 RNG 사용이 같다


def resume(model, opt, loader, path):                       # 같은 seed와 순서로 만든 뒤에 부른다
    c = torch.load(path)
    model.load_state_dict(c["model"])
    opt.load_state_dict(c["optimizer"])
    torch.set_rng_state(c["rng"])
    loader.generator.set_state(c["generator"])
    return c["epoch"] + 1                                   # 다음에 돌 epoch


def part(name, seed, ckpt, save):
    cfg = dict(DEFAULT)
    sets, mean, std = make_datasets()
    val_loader = make_loader(sets["val"], 1000)
    model, opt, loader = build(KIND, seed, sets["train"], cfg)
    if name == "full":
        run_epochs(model, opt, loader, val_loader, 1, cfg["epochs"])
    elif name == "first":
        run_epochs(model, opt, loader, val_loader, 1, STOP)
        save_checkpoint(save, model, opt, loader, STOP, mean, std, cfg)
        return
    else:                                                   # second: 새 프로세스에서 이어 간다
        first = resume(model, opt, loader, ckpt)
        run_epochs(model, opt, loader, val_loader, first, cfg["epochs"])
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, save)


def max_diff(a, b):
    if isinstance(a, torch.Tensor):
        return (a.double() - b.double()).abs().max().item() if a.numel() else 0.0
    if isinstance(a, dict):
        return max([max_diff(a[k], b[k]) for k in a] or [0.0])
    if isinstance(a, (list, tuple)):
        return max([max_diff(x, y) for x, y in zip(a, b)] or [0.0])
    return 0.0 if a == b else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["full", "first", "second"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt")
    ap.add_argument("--save")
    args = ap.parse_args()
    if args.part:
        return part(args.part, args.seed, args.ckpt, args.save)
    flags = (["-I"] if sys.flags.isolated else []) + (["-B"] if sys.flags.dont_write_bytecode else [])
    me = [sys.executable, *flags, str(Path(__file__).resolve())]
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}, {KIND}, 끊는 곳: epoch {STOP} 뒤")
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(5):
            f = {k: str(Path(tmp) / f"{k}-{seed}.pt") for k in ("full", "ckpt", "resumed")}
            subprocess.run([*me, "--part", "full", "--seed", str(seed), "--save", f["full"]], check=True)
            subprocess.run([*me, "--part", "first", "--seed", str(seed), "--save", f["ckpt"]], check=True)
            subprocess.run([*me, "--part", "second", "--seed", str(seed), "--ckpt", f["ckpt"], "--save", f["resumed"]],
                           check=True)
            a, b = torch.load(f["full"]), torch.load(f["resumed"])
            print(f"seed {seed}: parameter 최대 절대 차이 {max_diff(a['model'], b['model'])}, "
                  f"Adam 상태 최대 절대 차이 {max_diff(a['optimizer'], b['optimizer'])}, "
                  f"가장 큰 |parameter| {max(v.abs().max().item() for v in a['model'].values()):.4f}")


if __name__ == "__main__":
    main()
