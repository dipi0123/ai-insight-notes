"""8.6장 실험 전체: 세 크기를 같은 데이터·같은 step으로 학습하고, val NLL과 checkpoint별 생성 글을 비교한다.

S·M·L을 seed 5로, S·M을 seed 6·7로 3,000 step씩 학습한다(MPS). seed 5 run은 step 250·1,000·3,000의 checkpoint를
--out/<크기>/에 남기고, 그 checkpoint마다 같은 prompt·같은 sampling seed로 생성한다. 끝으로 CPU에서 S를 300 step
끊지 않고 돌린 것과 150 step에서 끊고 새 프로세스에서 이어 간 것이 같은지 본다. 가설 H1·H2는 실행 전에 정했다(README).
  book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/compare.py --json /tmp/gpt.json
"""
import argparse
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import TokenWindows                                         # noqa: E402
from generate import generate, load_checkpoint                          # noqa: E402
from tokenizer import RESERVED, SPECIALS, VOCAB, prepare                 # noqa: E402
from train import OUT, T, WD, build, config_of, nll, train, write_config  # noqa: E402

PROMPTS = ["Once upon a time", "Tom and his mom went to the park.", "The little cat was sad because"]
CKPTS = (250, 1000, 3000)
LOG_V = math.log(VOCAB)


@torch.no_grad()
def reserved_check(model, size, rec, tok, va, device):
    """예약 token(id 1~3)의 입력 embedding 행과 LM head 행이 학습 뒤 어떻게 되었나."""
    init = build(config_of(size, 5, rec["steps"])).tok.weight[list(RESERVED)].double()
    shrink = math.prod(1 - lr * WD for lr in rec["lrs"])           # AdamW의 decay만 받았을 때의 배율
    final = model.tok.weight[list(RESERVED)].cpu().double()
    other = [i for i in range(len(SPECIALS), VOCAB)]
    bias = model.head.bias.cpu().double()
    x = va[: 64 * T].view(64, T).to(device)                        # val 앞쪽 64창
    p = torch.softmax(model(x).cpu().double(), dim=-1)[..., list(RESERVED)].sum(-1)   # 위치마다 예약 token 확률의 합
    return {"shrink": shrink, "diff_vs_decay": float((final - init * shrink).abs().max()),
            "diff_vs_init": float((final - init).abs().max()), "bias_reserved": bias[list(RESERVED)].tolist(),
            "bias_other_mean": float(bias[other].mean()), "bias_other_min": float(bias[other].min()),
            "p_reserved_mean": float(p.mean()), "p_reserved_max": float(p.max())}


def resume_check(tok_path, out):
    """CPU, S, seed 5, 300 step: (가) 끊지 않고 (나) 150 step에서 저장하고 끝 (다) 새 프로세스에서 이어 간다."""
    flags = (["-I"] if sys.flags.isolated else []) + (["-B"] if sys.flags.dont_write_bytecode else [])
    base = [sys.executable, *flags, str(HERE / "train.py"), "--size", "S", "--seed", "5", "--steps", "300", "--device", "cpu",
            "--tokenizer", str(tok_path), "--quiet"]
    a, b = out / "resume-check" / "straight", out / "resume-check" / "split"
    t0 = time.perf_counter()
    subprocess.run(base + ["--out", str(a)], check=True, capture_output=True)
    subprocess.run(base + ["--out", str(b), "--stop-at", "150"], check=True, capture_output=True)
    subprocess.run(base + ["--out", str(b), "--resume", str(b / "S" / "step150.pt")], check=True, capture_output=True)
    ca, cb = (torch.load(d / "S" / "step300.pt") for d in (a, b))
    d_param = max(float((ca["model"][k] - cb["model"][k]).abs().max()) for k in ca["model"])
    d_adam = max(float((sa[n] - sb[n]).abs().max()) for sa, sb in
                 zip(ca["optimizer"]["state"].values(), cb["optimizer"]["state"].values()) for n in sa)
    return d_param, d_adam, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--extra-seeds", default="6,7", help="S·M에 더 돌릴 seed. 비우면 seed 5만")
    ap.add_argument("--no-resume-check", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_num_threads(6)
    t_all = time.perf_counter()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, tr, va, info = prepare()
    tok.save(str(out / "tokenizer.json"))
    write_config(out, a.steps)
    print(f"데이터: train {info['train_stories']:,}편 {info['train_tokens']:,} token "
          f"({info['bytes_per_token']:.3f} byte/token), val {info['val_stories']:,}편 {info['val_tokens']:,} token")
    print(f"tokenizer: vocabulary {tok.get_vocab_size():,}, " + ", ".join(f"{s}={tok.token_to_id(s)}" for s in SPECIALS)
          + f", 학습 {info['sec_tokenizer']:.1f}초")
    for size in ("S", "M", "L"):
        c = config_of(size, 5, a.steps)
        D, L = c["D"], c["L"]
        hand = VOCAB * D + T * D + L * (12 * D * D + 13 * D) + 2 * D + D * VOCAB + VOCAB
        code = sum(p.numel() for p in build(c).parameters())
        share = (VOCAB * D + D * VOCAB + VOCAB) / code
        print(f"모델 {size}: D={D} L={L} h={c['h']} d_ff={c['d_ff']} T={T}, parameter 손 계산 {hand:,}, 코드 {code:,}, "
              f"token embedding과 LM head의 몫 {share:.3f}, 학습 token/parameter {a.steps * 32 * T / code:.1f}")
    n_win = (len(tr) - 1) // T
    print(f"train 창 {n_win:,}개, epoch당 {n_win // 32:,} step, {a.steps:,} step = {a.steps * 32 * T:,} token "
          f"= {a.steps / (n_win // 32):.2f} epoch")
    ckpts = sorted({c for c in CKPTS if c < a.steps} | {a.steps})
    runs = [("S", 5), ("M", 5), ("L", 5)] + [(s, int(k)) for k in a.extra_seeds.split(",") if k for s in ("S", "M")]
    results, gens, checks = [], {}, {}
    for size, seed in runs:
        save_at = set(ckpts) if seed == 5 else set()
        model, rec = train(size, seed, a.steps, tr, va, a.device, out if seed == 5 else None, save_at)
        ds, dv = TokenWindows(tr, T), TokenWindows(va, T)
        pick = torch.linspace(0, len(ds) - 1, len(dv)).long()      # train 창을 val 창 수만큼 고르게
        rec["train_nll"] = nll(model, ds, pick, a.device)
        rec["val_nll"] = rec["curve"][-1][1]
        results.append(rec)
        print(f"{size} seed {seed}: parameter {rec['params']:,}, lr {rec['lr']:g}, 첫 step train loss "
              f"{rec['train_loss'][0]:.4f}, step {a.steps} val NLL {rec['val_nll']:.4f} "
              f"(perplexity {math.exp(rec['val_nll']):.2f}), train NLL {rec['train_nll']:.4f}, "
              f"train − val {rec['train_nll'] - rec['val_nll']:+.4f}", flush=True)
        print(f"  처리량 {rec['tok_per_sec']:,.0f} tok/s({a.device}), 학습 {rec['train_sec']:.1f}초", flush=True)
        if seed != 5:
            continue
        checks[size] = reserved_check(model, size, rec, tok, va, a.device)
        c = checks[size]
        print(f"  예약 token 입력 행: decay 배율 {c['shrink']:.4f}, 초기값×배율과 최대 차이 {c['diff_vs_decay']:.2e}, "
              f"초기값과 최대 차이 {c['diff_vs_init']:.4f}")
        print(f"  예약 token head bias {', '.join(f'{b:.3f}' for b in c['bias_reserved'])} "
              f"(나머지 평균 {c['bias_other_mean']:.3f}, 최소 {c['bias_other_min']:.3f}), "
              f"val 64창에서 예약 token 확률 합 평균 {c['p_reserved_mean']:.2e}, 최대 {c['p_reserved_max']:.2e}")
        for step in ckpts:
            m, _ = load_checkpoint(out / size / f"step{step}.pt", a.device)
            for p in PROMPTS:
                text, n, ended = generate(m, tok, p, 80, 0.8, 40, seed=5, device=a.device)
                gens[f"{size}/{step}/{p}"] = text
                print(f"  생성 {size} step {step} sampling 80 {p!r} → {text!r} ({n} token{', 끝 token' if ended else ''})")
        for p in PROMPTS:
            text, n, ended = generate(model, tok, p, T, 0.8, 40, seed=5, device=a.device)
            gens[f"{size}/{a.steps}/full/{p}"] = text
            print(f"  생성 {size} step {a.steps} sampling 끝까지 {p!r} → {text!r} ({n} token{', 끝 token' if ended else ''})")
        for p in PROMPTS[:1]:
            text, n, ended = generate(model, tok, p, T, device=a.device)
            gens[f"{size}/{a.steps}/greedy/{p}"] = text
            print(f"  생성 {size} step {a.steps} greedy {p!r} → {text!r} ({n} token{', 끝 token' if ended else ''})")
    print("판정")
    v = {(r["size"], r["seed"]): r["val_nll"] for r in results}
    h1a = v[("L", 5)] < v[("M", 5)] < v[("S", 5)]
    extra = sorted({r["seed"] for r in results} - {5})
    h1b = all(v[("M", k)] < v[("S", k)] for k in extra)
    print(f"  H1 seed 5 val NLL L {v[('L', 5)]:.4f} < M {v[('M', 5)]:.4f} < S {v[('S', 5)]:.4f}: "
          f"{'성립' if h1a else '성립하지 않음'}")
    for k in extra:
        print(f"     seed {k}: M {v[('M', k)]:.4f} < S {v[('S', k)]:.4f}: {'성립' if v[('M', k)] < v[('S', k)] else '성립하지 않음'}")
    print(f"  H1 전체: {'성립' if h1a and h1b else '성립하지 않음'}")
    firsts = [(r["size"], r["seed"], r["curve"][0][1], r["train_loss"][0]) for r in results]
    h2 = all(abs(x - LOG_V) <= 0.3 and abs(y - LOG_V) <= 0.3 for _, _, x, y in firsts)
    print(f"  H2 log 4096 = {LOG_V:.4f}, step 0 val NLL {min(f[2] for f in firsts):.4f}~{max(f[2] for f in firsts):.4f}, "
          f"첫 step train loss {min(f[3] for f in firsts):.4f}~{max(f[3] for f in firsts):.4f}: "
          f"{'성립' if h2 else '성립하지 않음'}")
    if not a.no_resume_check:
        d_param, d_adam, sec = resume_check(out / "tokenizer.json", out)
        print(f"이어 학습(CPU, S seed 5, 300 step, 150에서 끊음): parameter 최대 절대 차이 {d_param}, "
              f"AdamW 상태 최대 절대 차이 {d_adam}")
        print(f"  시간 {sec:.1f}초")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    mps = f", MPS driver {torch.mps.driver_allocated_memory() / 2**30:.2f}GB" if a.device == "mps" else ""
    print(f"최대 메모리 {peak:.2f}GB(ru_maxrss){mps}")
    print(f"전체 시간 {time.perf_counter() - t_all:.1f}초")
    if a.json:
        slim = [{k: r[k] for k in ("size", "seed", "lr", "params", "curve", "val_nll", "train_nll", "tok_per_sec")}
                for r in results]
        Path(a.json).write_text(json.dumps({"results": slim, "gens": gens, "checks": checks, "info": info},
                                           ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
