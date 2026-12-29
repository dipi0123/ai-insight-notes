"""8.4장 §5 실험 E2: 두 분야의 혼합 비율을 바꾼다.

분야 A: 이 책 1~6부 원고(train), 7부(val). 분야 B: 이 책 코드에서 사본을 지우고 묶음 단위로 나눈 train·val(dedup_code.py).
tokenizer는 A train + B train으로 BPE 4,096을 한 번 학습해 모든 조건에 같게 둔다(§6의 효과를 뺀다).
batch 32행 가운데 B 행이 n_B ∈ {0, 2, 8, 16}개, 나머지는 A다. 창 시작 위치는 분야마다 따로 무작위로 뽑는다. 1,500 step.
모델·학습은 E1(rep_train.py)과 같다. 설정과 가설 H1~H3은 실행 전에 정해 두었다(README).
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import domain_a, encode_docs, n_bytes, train_bpe     # noqa: E402
from dedup_code import split_code                                   # noqa: E402
from rep_train import B, T, build, nll_windows, train               # noqa: E402

STEPS = 1500
NBS = (0, 2, 8, 16)


def eval_windows(ids):
    """겹치지 않는 창(길이 T + 1, 보폭 T) 전부."""
    return torch.stack([ids[i:i + T + 1] for i in range(0, len(ids) - T - 1, T)])


def prepare():
    t0 = time.perf_counter()
    a_tr, a_va = domain_a()
    b_tr, b_va, _ = split_code()
    tok = train_bpe(a_tr + b_tr, digits=True)
    data = {name: torch.tensor(encode_docs(tok, docs), dtype=torch.long)
            for name, docs in (("A_train", a_tr), ("A_val", a_va), ("B_train", b_tr), ("B_val", b_va))}
    nb = {"A_train": n_bytes(a_tr), "A_val": n_bytes(a_va), "B_train": n_bytes(b_tr), "B_val": n_bytes(b_va)}
    print("분야별 token: " + ", ".join(f"{k} {len(v):,}({nb[k] / len(v):.3f} byte/token)" for k, v in data.items())
          + f". 준비 {time.perf_counter() - t0:.1f}초")
    return data


def run(n_b, seed, data, device):
    A, Bt = data["A_train"], data["B_train"]
    g_a, g_b = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1000)

    def rows(src, n, g):
        ix = torch.randint(0, len(src) - T - 1, (n,), generator=g)
        return src[ix[:, None] + torch.arange(T + 1)]

    def batches(s):
        parts = [rows(A, B - n_b, g_a)] + ([rows(Bt, n_b, g_b)] if n_b else [])
        return torch.cat(parts)

    ev = {k: eval_windows(v) for k, v in data.items()}
    model = build(seed, device)
    curve = []

    def on_step(s):
        if s in (500, 1000):
            curve.append((s, nll_windows(model, ev["A_val"], device), nll_windows(model, ev["B_val"], device)))

    first, sec = train(model, batches, STEPS, device, on_step)
    res = {"n_b": n_b, "p": n_b / B, "seed": seed, "first_loss": first,
           "A_epochs": STEPS * (B - n_b) * T / len(A), "B_epochs": STEPS * n_b * T / len(Bt),
           "A_val": nll_windows(model, ev["A_val"], device), "B_val": nll_windows(model, ev["B_val"], device),
           "B_train": nll_windows(model, ev["B_train"], device), "curve": curve, "sec": sec}
    res["B_gap"] = res["B_val"] - res["B_train"]
    c = "; ".join(f"step {s} A {a:.4f} B {b:.4f}" for s, a, b in curve)
    print(f"  n_B {n_b:>2} seed {seed}: epoch A {res['A_epochs']:.2f}·B {res['B_epochs']:.2f}, 첫 loss {first:.4f}, "
          f"A val {res['A_val']:.4f}, B val {res['B_val']:.4f}, B train {res['B_train']:.4f}, "
          f"B val − train {res['B_gap']:.4f} ({c})", flush=True)
    print(f"  시간 n_B {n_b} seed {seed}: 학습(중간 평가 포함) {sec:.1f}초", flush=True)
    return res


def verdict(results, seeds):
    by = {(r["n_b"], r["seed"]): r for r in results}
    h1 = all(by[0, s]["B_val"] > by[2, s]["B_val"] > by[8, s]["B_val"] > by[16, s]["B_val"]
             and by[8, s]["B_val"] - by[16, s]["B_val"] < 0.5 * (by[2, s]["B_val"] - by[8, s]["B_val"]) for s in seeds)
    h2 = all(by[2, s]["B_gap"] <= 0.2 and by[16, s]["B_gap"] >= 0.45 for s in seeds)
    h3 = all(by[8, s]["A_val"] < by[0, s]["A_val"] for s in seeds)
    return h1, h2, h3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nbs", default="0,2,8,16")
    ap.add_argument("--seeds", default="5,6,7")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(6)
    device = torch.device(args.device)
    nbs, seeds = [int(x) for x in args.nbs.split(",")], [int(x) for x in args.seeds.split(",")]
    print(f"E2: batch {B}행 중 B 행 n_B {nbs}, {STEPS:,} step, seed {seeds}, 장치 {device.type}")
    data = prepare()
    t0 = time.perf_counter()
    results = [run(n, s, data, device) for s in seeds for n in nbs]
    print("요약: seed별 평균(최솟값~최댓값)")
    for n in nbs:
        rs = [r for r in results if r["n_b"] == n]
        cells = []
        for key in ("A_val", "B_val", "B_train", "B_gap"):
            v = [r[key] for r in rs]
            cells.append(f"{key} {sum(v) / len(v):.4f}({min(v):.4f}~{max(v):.4f})")
        print(f"  n_B {n:>2}(p {n / B:.4f}): " + ", ".join(cells))
    if set(nbs) == set(NBS):
        for s in seeds:
            d = {n: next(r for r in results if r["n_b"] == n and r["seed"] == s) for n in nbs}
            print(f"  seed {s}: B val 감소 0→2 {d[0]['B_val'] - d[2]['B_val']:.4f}, 2→8 {d[2]['B_val'] - d[8]['B_val']:.4f}, "
                  f"8→16 {d[8]['B_val'] - d[16]['B_val']:.4f}; A val n_B=8 − n_B=0 {d[8]['A_val'] - d[0]['A_val']:+.4f}")
        h1, h2, h3 = verdict(results, seeds)
        print(f"판정: H1 {'성립' if h1 else '불성립'}, H2 {'성립' if h2 else '불성립'}, H3 {'성립' if h3 else '불성립'}")
    print(f"시간 전체 {time.perf_counter() - t0:.1f}초")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mps = f", MPS driver {torch.mps.driver_allocated_memory() / 2 ** 30:.2f}GB" if device.type == "mps" else ""
    print(f"메모리 최대 {rss / 2 ** 30:.2f}GB{mps}")
    if args.json:
        Path(args.json).write_text(json.dumps({"results": results}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
