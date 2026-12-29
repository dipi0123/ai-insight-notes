"""8.5장 실험: SmolLM2-135M을 이 책 1~6부 원고로 100 step 더 학습한다(continual pre-training).

조건 (A) lr 1e-4  (B) lr 1e-3  (C) lr 1e-3 + replay 2/8(TinyStories train). seed 5~7.
평가는 step 0·50·100에서 셋: 새 분야(7부 맨 앞 16,385 token, 7.1장 앞부분), (a) 자기 sample, (b) TinyStories val. 값은 token당 NLL(nat).
설정과 가설은 실행 전에 정해 두었다(README). --json 파일을 주면 그림에 쓸 값을 그 파일에 쓴다.
"""
import argparse
import hashlib
import json
import math
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM                          # noqa: E402

import data as D                                                        # noqa: E402
import samples as S                                                     # noqa: E402

STEPS = 100
CONDS = {"A": (1e-4, 0), "B": (1e-3, 0), "C": (1e-3, 2)}               # (learning rate, replay 행 수)
NAMES = {"A": "(A) lr 1e-4", "B": "(B) lr 1e-3", "C": "(C) lr 1e-3 + replay 2/8"}
EVALS = {"new": "새 분야", "self": "(a) 자기 sample", "ts": "(b) TinyStories"}
EVAL_AT = (50, 100)
PEAK = [0]                                      # MPS driver 할당의 최댓값(step마다 잰다)


def lr_lambda(steps):
    warm = max(1, steps // 10)                  # warmup 10%, 그 뒤 cosine으로 0까지
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))


def load_model(device):
    return AutoModelForCausalLM.from_pretrained(D.REPO, revision=D.REV, dtype=torch.float32,
                                                attn_implementation="sdpa").to(device)


@torch.no_grad()
def nll(model, windows, device, bs=8):
    """창마다 위치 t의 logits로 t + 1의 token을 맞힌 NLL을 모두 더해 정답 수로 나눈다."""
    model.eval()
    tot, cnt = 0.0, 0
    for i in range(0, len(windows), bs):
        x = windows[i:i + bs].to(device)
        logits = model(x).logits
        tot += F.cross_entropy(logits[:, :-1].flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
        cnt += x[:, 1:].numel()
    model.train()
    return tot / cnt


def evaluate(model, ev, device):
    return {k: nll(model, w, device) for k, w in ev.items()}


def run(cond, seed, d, ev, device, steps, do_eval=True):
    lr, r = CONDS[cond]
    model = load_model(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)   # 기본값 1e-2라 0을 준다
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps))
    batches = D.Batches(d["new_train"], d["ts_train"], seed, r)
    h = hashlib.sha256()
    curve, losses, t0 = {}, [], time.perf_counter()
    for step in range(1, steps + 1):
        x, starts = batches.next()
        h.update(starts.numpy().astype("<i8").tobytes())
        x = x.to(device)
        loss = model(x, labels=x).loss          # labels는 모델 안에서 한 칸 밀린다. 정답 B·T개의 평균
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        losses.append(loss.item())
        if device.type == "mps":
            PEAK[0] = max(PEAK[0], torch.mps.driver_allocated_memory())
        if do_eval and step in EVAL_AT:
            curve[step] = evaluate(model, ev, device)
            print(f"  {NAMES[cond]} seed {seed} step {step:>3}: "
                  + ", ".join(f"{EVALS[k]} {v:.4f}" for k, v in curve[step].items())
                  + f", train loss(최근 50 step 평균) {statistics.mean(losses[-50:]):.4f}", flush=True)
    sec = time.perf_counter() - t0
    tokens_new, tokens_rep = steps * (D.B - r) * D.T, steps * r * D.T
    print(f"  {NAMES[cond]} seed {seed}: 새 분야 창 시작 위치 열 sha256 {h.hexdigest()[:12]}, "
          f"학습 token 새 분야 {tokens_new:,}(새 분야 학습 글의 {tokens_new / len(d['new_train']):.3f}배) · "
          f"replay {tokens_rep:,}")
    print(f"  시간 {NAMES[cond]} seed {seed}: {sec:.1f}초", flush=True)
    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return {"cond": cond, "seed": seed, "curve": {str(k): v for k, v in curve.items()},
            "tokens_new": tokens_new, "tokens_replay": tokens_rep, "sec": sec}


def verdict(before, results, seeds):
    at = {(r["cond"], r["seed"]): r["curve"]["100"] for r in results}
    h1 = all(before["new"] - at[("A", s)]["new"] >= 0.2 for s in seeds)
    h2 = all(at[("B", s)]["new"] > at[("A", s)]["new"] for s in seeds)
    return h1, h2, at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="A,B,C")
    ap.add_argument("--seeds", default="5,6,7")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--no-eval", action="store_true", help="시간 재기: step 50·100 평가와 요약을 건너뛴다(자기 sample과 학습 전 평가는 한다)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(6)
    device = torch.device(args.device)
    conds, seeds = args.conds.split(","), [int(x) for x in args.seeds.split(",")]
    t_all = time.perf_counter()
    tok = D.tokenizer()
    d = D.load(tok)
    print(f"새 분야: 1~6부 {d['n_docs'][0]}장 → 학습 {len(d['new_train']):,} token, 7부 {d['n_docs'][1]}장 → "
          f"평가 창 {tuple(d['new_eval'].shape)}. TinyStories: train {d['n_docs'][2]:,}편 {len(d['ts_train']):,} token, "
          f"val {d['n_docs'][3]:,}편 → 평가 창 {tuple(d['ts_eval'].shape)}")
    t0 = time.perf_counter()
    own = S.make()
    dig = S.digest(own)
    same = "기록과 일치" if dig == S.SHA256 else f"기록({S.SHA256[:12]}…)과 다르다. 이 기계에서 만든 sample로 계속한다"
    print(f"(a) 자기 sample {tuple(own.shape)}(CPU, seed {S.SEED}), sha256 {dig[:12]}… {same}")
    print(f"  시간 자기 sample: {time.perf_counter() - t0:.1f}초")
    print(f"  첫 sample 앞 40 token: {tok.decode(own[0, 1:41])!r}")
    ev = {"new": d["new_eval"], "self": own, "ts": d["ts_eval"]}
    model = load_model(device)
    before = evaluate(model, ev, device)
    del model
    print(f"학습 전({device.type}): " + ", ".join(f"{EVALS[k]} {v:.4f}" for k, v in before.items()), flush=True)
    print(f"조건 {conds}, seed {seeds}, {args.steps} step, batch {D.B} × {D.T} token, 장치 {device.type}")
    results = [run(c, s, d, ev, device, args.steps, not args.no_eval) for s in seeds for c in conds]
    if not args.no_eval:
        print("요약: step 100의 NLL과 학습 전과의 차이(seed 평균, 괄호는 최솟값~최댓값)")
        for c in conds:
            rs = [r["curve"]["100"] for r in results if r["cond"] == c]
            cells = []
            for k in EVALS:
                v = [x[k] for x in rs]
                dv = [x - before[k] for x in v]
                cells.append(f"{EVALS[k]} {statistics.mean(v):.4f}({min(v):.4f}~{max(v):.4f}), "
                             f"차이 {statistics.mean(dv):+.4f}({min(dv):+.4f}~{max(dv):+.4f})")
            print(f"  {NAMES[c]}: " + "; ".join(cells))
        if set(conds) == set(CONDS):
            h1, h2, at = verdict(before, results, seeds)
            for s in seeds:
                a, b, c = at[("A", s)], at[("B", s)], at[("C", s)]
                print(f"  seed {s}: 새 분야 (A) − 학습 전 {a['new'] - before['new']:+.4f}, (B) − (A) {b['new'] - a['new']:+.4f}; "
                      f"(C) − (B): 새 분야 {c['new'] - b['new']:+.4f}, (a) {c['self'] - b['self']:+.4f}, "
                      f"(b) {c['ts'] - b['ts']:+.4f}; (C)의 (b) − 학습 전 {c['ts'] - before['ts']:+.4f}")
            print(f"판정: H1 {'성립' if h1 else '불성립'}, H2 {'성립' if h2 else '불성립'}")
    print(f"시간 전체 {time.perf_counter() - t_all:.1f}초")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mps = f", MPS driver 할당 최대 {PEAK[0] / 2 ** 30:.2f}GB" if device.type == "mps" else ""
    print(f"메모리 최대 {rss / 2 ** 30:.2f}GB{mps}")
    if args.json:
        Path(args.json).write_text(json.dumps({"before": before, "results": results}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
