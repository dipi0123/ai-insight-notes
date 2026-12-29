"""8.6장의 학습 루프: 5.8장의 TinyTransformer를 TinyStories token 열로 처음부터 학습한다.

AdamW·warmup 5% + cosine·gradient clipping 1.0, step마다 train loss, 250 step마다 val NLL과 perplexity.
checkpoint에는 model·optimizer·scheduler 상태, step, RNG 상태, 이번 epoch의 창 순서, config를 담는다.
처음 돌릴 때(tokenizer와 S 200 step):
  book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/train.py --size S --steps 200
"""
import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import TokenWindows, collate                                # noqa: E402
from model import TinyTransformer                                        # noqa: E402
from tokenizer import SPECIALS, VOCAB, prepare                           # noqa: E402

OUT = HERE.parents[3] / "build" / "book-code" / "08-06-build-small-gpt"  # 저장소 맨 위의 build/ (git이 빼는 곳)
SIZES = {"S": {"D": 64, "L": 2, "h": 4}, "M": {"D": 128, "L": 4, "h": 4}, "L": {"D": 256, "L": 6, "h": 8}}
LR = {"S": 2e-3, "M": 2e-3, "L": 1e-3}
T, B, WD, BETAS = 256, 32, 0.1, (0.9, 0.95)


def config_of(size, seed, steps):
    c = SIZES[size]
    return {"size": size, "V": VOCAB, "D": c["D"], "L": c["L"], "h": c["h"], "d_ff": 4 * c["D"], "T": T,
            "pos": "learned", "specials": SPECIALS, "lr": LR[size], "weight_decay": WD, "betas": list(BETAS),
            "B": B, "steps": steps, "warmup": max(1, steps // 20), "clip": 1.0, "seed": seed}


def write_config(out, steps):
    """out/config.json: 세 크기와 모든 run이 같이 쓰는 설정. 크기·seed별 설정은 checkpoint의 config에 있다."""
    common = {k: v for k, v in config_of("S", 5, steps).items() if k not in ("size", "D", "L", "h", "d_ff", "lr", "seed")}
    Path(out, "config.json").write_text(json.dumps({"sizes": SIZES, "lr": LR, "d_ff": "4D", **common}, indent=1),
                                        encoding="utf-8")


def build(config, device="cpu"):
    torch.manual_seed(config["seed"])                 # 초기 weight는 CPU에서 seed로 정하고 장치로 옮긴다
    model = TinyTransformer(V=config["V"], D=config["D"], h=config["h"], L=config["L"], d_ff=config["d_ff"],
                            max_len=config["T"], pos=config["pos"])
    return model.to(device)


def lr_lambda(steps):
    warm = max(1, steps // 20)                        # warmup 5%, 그 뒤 cosine으로 0까지(8.2장과 같다)
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))


@torch.no_grad()
def nll(model, ds, idx, device, bs=64):
    """창 번호 idx의 모든 정답 token에 대한 평균 negative log-likelihood(nat)."""
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(idx), bs):
        x, y = collate(ds, idx[i:i + bs])
        logits = model(x.to(device))                  # (b, T, V)
        total += F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(), reduction="sum").item()
        n += y.numel()
    model.train()
    return total / n


def save(path, model, opt, sch, step, order, g, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sch.state_dict(),
                "step": step, "rng": torch.get_rng_state(),
                "data": {"order": order, "generator": g.get_state()}, "config": config}, path)


def train(size, seed, steps, tr, va, device, out=None, save_at=(), stop_at=None, resume=None, every=250, log=print):
    """학습하고 기록 dict를 돌려준다. out이 있으면 save_at의 step(과 stop_at)에 out/<size>/step<N>.pt를 쓴다."""
    config = config_of(size, seed, steps)
    model = build(config, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR[size], weight_decay=WD, betas=BETAS)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps))
    ds, dv = TokenWindows(tr, T), TokenWindows(va, T)
    per_epoch = len(ds) // B                          # 남는 창은 버린다
    val_idx = torch.arange(len(dv))
    g = torch.Generator().manual_seed(seed)           # 창 순서만 정하는 generator
    order, step = None, 0
    if resume:                                        # model·optimizer·scheduler를 만든 뒤에 상태를 넣는다
        c = torch.load(resume, map_location=device)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        sch.load_state_dict(c["scheduler"])
        torch.set_rng_state(c["rng"].cpu())
        g.set_state(c["data"]["generator"].cpu())
        order, step = c["data"]["order"].cpu(), c["step"]
    rec = {"size": size, "seed": seed, "steps": steps, "device": str(device), "lr": LR[size],
           "params": sum(p.numel() for p in model.parameters()), "per_epoch": per_epoch, "windows": len(ds),
           "val_windows": len(dv), "curve": [], "train_loss": [], "lrs": [], "train_sec": 0.0}
    if step == 0:
        rec["curve"].append((0, nll(model, dv, val_idx, device)))
        log(f"  {size} seed {seed} step     0: val NLL {rec['curve'][-1][1]:.4f}, "
            f"perplexity {math.exp(rec['curve'][-1][1]):.1f}")
    t0 = time.perf_counter()
    while step < steps:
        pos = step % per_epoch
        if pos == 0:                                  # epoch의 첫 step에서 창 순서를 새로 뽑는다
            order = torch.randperm(len(ds), generator=g)
        x, y = collate(ds, order[pos * B:(pos + 1) * B])
        logits = model(x.to(device))                  # (B, T, V)
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rec["lrs"].append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
        step += 1
        rec["train_loss"].append(loss.item())
        if step % every == 0 or step == steps:
            rec["train_sec"] += time.perf_counter() - t0
            v = nll(model, dv, val_idx, device)
            rec["curve"].append((step, v))
            recent = rec["train_loss"][-every:]
            log(f"  {size} seed {seed} step {step:>5}: train loss(최근 {len(recent)} step 평균) "
                f"{sum(recent) / len(recent):.4f}, val NLL {v:.4f}, perplexity {math.exp(v):.1f}", flush=True)
            t0 = time.perf_counter()
        if out and (step in save_at or step == stop_at):
            rec["train_sec"] += time.perf_counter() - t0
            save(Path(out) / size / f"step{step}.pt", model, opt, sch, step, order, g, config)
            t0 = time.perf_counter()
        if step == stop_at:
            break
    rec["train_sec"] += time.perf_counter() - t0
    rec["tok_per_sec"] = len(rec["train_loss"]) * B * T / rec["train_sec"]
    return model, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="S", choices=SIZES)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--tokenizer", help="이미 학습한 tokenizer.json. 없으면 학습해 --out에 쓴다")
    ap.add_argument("--save-at", default="", help="쉼표로 나눈 step. 비우면 마지막 step만")
    ap.add_argument("--stop-at", type=int, help="이 step에서 저장하고 끝낸다(이어 학습 확인용)")
    ap.add_argument("--resume", help="이어 갈 checkpoint")
    ap.add_argument("--quiet", action="store_true", help="step 기록을 찍지 않는다")
    a = ap.parse_args()
    torch.set_num_threads(6)
    t_all = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, tr, va, info = prepare(a.tokenizer)
    if not a.tokenizer:
        tok.save(str(out / "tokenizer.json"))
    print(f"데이터: train {info['train_tokens']:,} token, val {info['val_tokens']:,} token, "
          f"tokenizer {info['sec_tokenizer']:.1f}초, 장치 {a.device}")
    save_at = {int(s) for s in a.save_at.split(",") if s} or {a.steps}
    model, rec = train(a.size, a.seed, a.steps, tr, va, a.device, out, save_at, a.stop_at, a.resume,
                       log=(lambda *x, **k: None) if a.quiet else print)
    print(f"{a.size} seed {a.seed}: parameter {rec['params']:,}, 끝난 step {a.stop_at or a.steps}, "
          f"처리량 {rec['tok_per_sec']:,.0f} tok/s")
    write_config(out, a.steps)
    if a.stop_at is None:
        from generate import generate
        text, n, ended = generate(model, tok, "Once upon a time", max_new=40, device=a.device)
        print(f"greedy 생성 'Once upon a time' → {text!r}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    print(f"최대 메모리 {peak:.2f}GB(ru_maxrss), 전체 시간 {time.perf_counter() - t_all:.1f}초")


if __name__ == "__main__":
    main()
