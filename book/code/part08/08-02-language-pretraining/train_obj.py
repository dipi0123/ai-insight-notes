"""8.2장 실험: 같은 작은 Transformer·같은 데이터·같은 step으로 세 objective를 학습하고 비교한다.

(가) CLM  (나) MLM 15%, 80/10/10  (다) leak: 양방향 attention + next-token loss. seed 5~9, 1,500 step.
정답 수를 맞춘 MLM 한 run(10,000 step, seed 5)을 더한다. 설정은 실행 전에 정해 두었다(README).
--json 파일을 주면 그림에 쓴 값(같은 위치 top-1)을 그 파일에 쓴다.
"""
import argparse
import json
import math
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import VOCAB, load                                          # noqa: E402
from model import TinyTransformer, greedy                               # noqa: E402
from objectives import CAUSAL, IGNORE, loss_of, make_pair, same_position_top1, val_nll   # noqa: E402

MASK = VOCAB                                    # [MASK] id = 4096
V_OUT = VOCAB + 1                               # 입력 embedding 행과 출력 class: 4,097
T, B = 128, 32
POSITIONS = (8, 32, 64, 96, 120)
NAMES = {"clm": "(가) CLM", "mlm": "(나) MLM", "leak": "(다) leak"}
PROMPTS = ["## 2. ", "attention은 ", "> **핵심** "]


def build(cond, seed, device):
    torch.manual_seed(seed)                     # 세 조건이 같은 seed에서 같은 초기 weight를 쓴다
    return TinyTransformer(V=V_OUT, D=128, h=4, L=4, d_ff=512, max_len=T, pos="learned",
                           causal=CAUSAL[cond]).to(device)


def lr_lambda(steps):
    warm = max(1, steps // 20)                  # warmup 5%, 그 뒤 cosine으로 0까지
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))


def run(cond, seed, steps, tr, va, device, every=250):
    model = build(cond, seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps))
    g_data = torch.Generator().manual_seed(seed)          # 창의 시작 위치: 세 조건이 같다
    g_mask = torch.Generator().manual_seed(seed + 1000)   # MLM masking
    curve = [(0, val_nll(model, cond, va, T, VOCAB, MASK, device)[0])]
    answers, run_loss, t0 = [], [], time.perf_counter()
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(tr) - T, (B,), generator=g_data)
        w = tr[ix[:, None] + torch.arange(T + 1)]                     # (B, T + 1)
        x, y = make_pair(cond, w, VOCAB, MASK, g_mask)
        answers.append(int((y != IGNORE).sum()))
        loss = loss_of(model(x.to(device)), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        run_loss.append(loss.item())
        if step % every == 0 or step == steps:
            curve.append((step, val_nll(model, cond, va, T, VOCAB, MASK, device)[0]))
            print(f"  {NAMES[cond]} seed {seed} step {step:>5}: train loss(최근 {every} step 평균) "
                  f"{statistics.mean(run_loss[-every:]):.4f}, val NLL {curve[-1][1]:.4f}", flush=True)
    sec = time.perf_counter() - t0
    if cond in ("clm", "leak"):
        assert all(a == B * T for a in answers), "CLM의 step당 정답 수는 B·T여야 한다"
    else:
        assert abs(statistics.mean(answers) - 0.15 * B * T) < 2, statistics.mean(answers)
    res = {"cond": cond, "seed": seed, "steps": steps, "val_nll": curve[-1][1], "curve": curve,
           "answers_mean": statistics.mean(answers), "answers_total": sum(answers), "sec": sec}
    if cond in ("clm", "mlm"):
        res["top1"], res["windows"] = same_position_top1(model, cond, va, T, POSITIONS, MASK, device)
    return model, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="clm,mlm,leak")
    ap.add_argument("--seeds", default="5,6,7,8,9")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--long-steps", type=int, default=10000, help="정답 수를 맞춘 MLM run. 0이면 하지 않는다")
    ap.add_argument("--long-seed", type=int, default=5)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_num_threads(6)
    t_all = time.perf_counter()
    tok, tr, va, info = load()
    print(f"데이터: train {info['train_tokens']:,} token, val {info['val_tokens']:,} token, "
          f"vocabulary {VOCAB:,} + [MASK] = {V_OUT:,}, 장치 {a.device}")
    n_params = sum(p.numel() for p in build("clm", 5, "cpu").parameters())
    print(f"모델: TinyTransformer D=128 L=4 h=4 d_ff=512 T={T}, parameter {n_params:,}")
    conds, seeds = a.conds.split(","), [int(s) for s in a.seeds.split(",")]
    results, gens = [], {}
    for seed in seeds:
        for cond in conds:
            model, res = run(cond, seed, a.steps, tr, va, a.device)
            results.append(res)
            top = "" if "top1" not in res else " top-1 " + " ".join(f"{t}:{v:.3f}" for t, v in res["top1"].items())
            print(f"{NAMES[cond]} seed {seed}: val NLL {res['val_nll']:.4f}, step당 정답 {res['answers_mean']:.1f}, "
                  f"정답 합 {res['answers_total']:,}{top}", flush=True)
            print(f"  시간 {res['sec']:.1f}초", flush=True)
            if cond == "clm" and seed == seeds[0]:
                for p in PROMPTS:
                    ids = torch.tensor([tok.encode(p).ids], device=a.device)
                    out = greedy(model.eval(), ids, 40)[0].tolist()
                    gens[p] = tok.decode(out)
                    print(f"  생성 {p!r} → {gens[p]!r}")
    long = None
    if a.long_steps and "mlm" in conds:
        _, long = run("mlm", a.long_seed, a.long_steps, tr, va, a.device, every=2500)
        print(f"(나) MLM {a.long_steps:,} step seed {a.long_seed}: val NLL {long['val_nll']:.4f}, "
              f"정답 합 {long['answers_total']:,} top-1 " + " ".join(f"{t}:{v:.3f}" for t, v in long["top1"].items()))
        print(f"  시간 {long['sec']:.1f}초", flush=True)

    def by(cond):
        return {r["seed"]: r for r in results if r["cond"] == cond and r["steps"] == a.steps}
    clm, mlm, leak = by("clm"), by("mlm"), by("leak")
    print("판정")
    if clm and leak:
        h1 = all(leak[s]["val_nll"] < 1.0 and clm[s]["val_nll"] > 3.5 for s in seeds)
        print(f"  H1 leak val NLL {min(r['val_nll'] for r in leak.values()):.4f}~{max(r['val_nll'] for r in leak.values()):.4f}"
              f" < 1.0, CLM {min(r['val_nll'] for r in clm.values()):.4f}~{max(r['val_nll'] for r in clm.values()):.4f}"
              f" > 3.5: {'성립' if h1 else '성립하지 않음'}")
    if clm and mlm:
        gaps = [clm[s]["top1"][t] - mlm[s]["top1"][t] for s in seeds for t in POSITIONS]
        print(f"  H2 같은 위치 top-1 CLM − MLM 최소 {min(gaps):.3f}: {'성립' if min(gaps) >= 0.1 else '성립하지 않음'}")
        for t in POSITIONS:
            c = [clm[s]["top1"][t] for s in seeds]
            m = [mlm[s]["top1"][t] for s in seeds]
            print(f"    t={t:>3}: CLM 평균 {statistics.mean(c):.3f} ({min(c):.3f}~{max(c):.3f}), "
                  f"MLM 평균 {statistics.mean(m):.3f} ({min(m):.3f}~{max(m):.3f})")
    if long and a.long_seed in clm:
        g3 = [long["top1"][t] - clm[a.long_seed]["top1"][t] for t in POSITIONS]
        print(f"  H3 MLM {a.long_steps:,} step − CLM {a.steps:,} step(seed {a.long_seed}) 최소 {min(g3):.3f}: "
              f"{'성립' if min(g3) >= 0.1 else '성립하지 않음'}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # macOS는 byte 단위
    mps = f", MPS driver {torch.mps.driver_allocated_memory() / 2**30:.2f}GB" if a.device == "mps" else ""
    print(f"최대 메모리 {peak:.2f}GB(ru_maxrss){mps}")
    print(f"전체 시간 {time.perf_counter() - t_all:.1f}초")
    if a.json:
        Path(a.json).write_text(json.dumps({"positions": POSITIONS, "results": results, "long": long, "gens": gens,
                                            "info": info}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
