"""8.4장 §4 실험 E1: 반복 몫을 고정하고 반복 횟수 k만 바꾼다.

데이터는 (마1) train. 앞쪽 28,672창을 「나머지 흐름」, 맨 뒤 4,096창을 「반복 원천」으로 뗀다(창 길이 129, 보폭 128).
batch 32행 가운데 28행은 나머지 흐름에서 차례로(모든 조건에 같은 순서로) 오고, 4행(12.5%)은 반복 풀에서 온다.
반복 풀 = 반복 원천의 앞 4,096/k창을 바퀴마다 섞어 k번. 1,024 step이면 반복 행이 4,096개로 떨어진다.
k = 1은 나머지 노출을 같게 맞춘 「반복 없음」 대조다. 조건 사이에 다른 것은 반복 몫을 채우는 서로 다른 글의 수뿐이다.
설정과 가설 H1~H3은 실행 전에 정해 두었다(README). mix_train.py가 build·lr_lambda·train·nll_windows를 가져다 쓴다.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import VOCAB, encode_docs, n_bytes, tinystories, train_bpe   # noqa: E402
from model import TinyTransformer, greedy                                  # noqa: E402

T, B, REP_ROWS, STEPS = 128, 32, 4, 1024
KS = (1, 4, 16, 64)


def build(seed, device, V=VOCAB):
    torch.manual_seed(seed)
    return TinyTransformer(V=V, D=128, h=4, L=4, d_ff=512, max_len=T, pos="learned").to(device)


def lr_lambda(steps):
    warm = max(1, steps // 20)                  # warmup 5%, 그 뒤 cosine으로 0까지(8.2장과 같다)
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))


def windows(ids, n, start=0):
    """ids[start:]에서 길이 T + 1, 보폭 T인 창 n개 (n, T + 1)."""
    return torch.stack([ids[start + i * T: start + i * T + T + 1] for i in range(n)])


def train(model, batches, steps, device, on_step=None):
    """batches(step) -> (B, T + 1) 창. AdamW·warmup·cosine·clip 1.0. (첫 loss, 학습 초)."""
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.1, betas=(0.9, 0.95))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps))
    t0, first = time.perf_counter(), None
    for s in range(steps):
        x = batches(s).to(device)
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        if first is None:
            first = loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if on_step:
            on_step(s + 1)
    if device.type == "mps":
        torch.mps.synchronize()
    return first, time.perf_counter() - t0


@torch.no_grad()
def nll_windows(model, w, device, bs=64):
    """창 (N, T + 1)의 앞 T개를 넣고 뒤 T개를 맞힌 token당 평균 NLL(nat)."""
    model.eval()
    total = 0.0
    for i in range(0, len(w), bs):
        x = w[i:i + bs].to(device)
        total += F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
    model.train()
    return total / (len(w) * T)


@torch.no_grad()
def copy_rate(model, w, device, prompt=32, n=32):
    """창마다 앞 prompt개 token을 주고 greedy로 n개를 이었을 때 원문 다음 n개와 같은 token의 비율."""
    model.eval()
    out = greedy(model, w[:, :prompt].to(device), n).cpu()
    model.train()
    return (out == w[:, prompt:prompt + n]).float().mean().item()


def prepare():
    t0 = time.perf_counter()
    tr, va = tinystories()
    tok = train_bpe(tr)
    ids = torch.tensor(encode_docs(tok, tr), dtype=torch.long)
    val = torch.tensor(encode_docs(tok, va), dtype=torch.long)
    print(f"(마1) train {len(tr):,}편 → {len(ids):,} token({n_bytes(tr) / len(ids):.3f} byte/token), "
          f"val {len(va):,}편 → {len(val):,} token. BPE {tok.get_vocab_size():,}, 준비 {time.perf_counter() - t0:.1f}초")
    return ids, val


def run(k, seed, ids, val, device):
    n_rep, n_rest = REP_ROWS * STEPS, (B - REP_ROWS) * STEPS          # 4,096창, 28,672창
    rep_start = len(ids) - (n_rep * T + 1)
    assert n_rest * T + 1 <= rep_start, "나머지 흐름과 반복 원천이 겹친다"
    rest = windows(ids, n_rest)
    pool = windows(ids, n_rep // k, rep_start)                        # 반복 원천의 앞 4,096/k창
    rest_order = torch.randperm(n_rest, generator=torch.Generator().manual_seed(seed + 1000))   # k와 상관없다
    g = torch.Generator().manual_seed(seed)
    rep_order = torch.cat([torch.randperm(len(pool), generator=g) for _ in range(k)])           # 바퀴마다 섞어 k번
    assert len(rep_order) == n_rep and torch.bincount(rep_order).eq(k).all()

    def batches(s):
        r = B - REP_ROWS
        return torch.cat([rest[rest_order[s * r:(s + 1) * r]], pool[rep_order[s * REP_ROWS:(s + 1) * REP_ROWS]]])

    model = build(seed, device)
    first, sec = train(model, batches, STEPS, device)
    val_w = windows(val, (len(val) - 1) // T)
    common = pool[:64]                                                # 모든 조건의 풀에 드는 같은 64창
    res = {"k": k, "seed": seed, "pool_windows": len(pool), "first_loss": first,
           "common_nll": nll_windows(model, common, device), "pool_nll": nll_windows(model, pool, device),
           "val_nll": nll_windows(model, val_w, device), "copy_common": copy_rate(model, common, device),
           "copy_val": copy_rate(model, val_w[:64], device), "sec": sec, "val_windows": len(val_w)}
    print(f"  k {k:>2} seed {seed}: 풀 {len(pool):,}창, 첫 loss {first:.4f}, 공통 64창 NLL {res['common_nll']:.4f}, "
          f"풀 NLL {res['pool_nll']:.4f}, val NLL {res['val_nll']:.4f}, copy 공통 {res['copy_common']:.3f}, "
          f"copy val {res['copy_val']:.3f}", flush=True)
    print(f"  시간 k {k} seed {seed}: 학습 {sec:.1f}초", flush=True)
    return res


def verdict(results, seeds):
    by = {(r["k"], r["seed"]): r for r in results}
    h1 = all(by[1, s]["common_nll"] > by[4, s]["common_nll"] > by[16, s]["common_nll"] > by[64, s]["common_nll"]
             and by[1, s]["common_nll"] - by[64, s]["common_nll"] >= 1.5 for s in seeds)
    h2 = all(by[64, s]["val_nll"] - by[1, s]["val_nll"] >= 0.04 and abs(by[4, s]["val_nll"] - by[1, s]["val_nll"]) < 0.02
             for s in seeds)
    h3 = all(by[64, s]["copy_common"] >= 0.08 for s in seeds) and all(r["copy_val"] <= 0.06 for r in results)
    return h1, h2, h3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="1,4,16,64")
    ap.add_argument("--seeds", default="5,6,7")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(6)
    device = torch.device(args.device)
    ks, seeds = [int(x) for x in args.ks.split(",")], [int(x) for x in args.seeds.split(",")]
    print(f"E1: batch {B}행 = 나머지 {B - REP_ROWS} + 반복 {REP_ROWS}, {STEPS:,} step, k {ks}, seed {seeds}, 장치 {device.type}")
    ids, val = prepare()
    t0 = time.perf_counter()
    results = [run(k, s, ids, val, device) for s in seeds for k in ks]
    print("요약: seed별 평균(최솟값~최댓값)")
    for k in ks:
        rs = [r for r in results if r["k"] == k]
        cells = []
        for key, fmt in (("common_nll", ".4f"), ("pool_nll", ".4f"), ("val_nll", ".4f"),
                         ("copy_common", ".3f"), ("copy_val", ".3f")):
            v = [r[key] for r in rs]
            cells.append(f"{key} {sum(v) / len(v):{fmt}}({min(v):{fmt}}~{max(v):{fmt}})")
        print(f"  k {k:>2}: " + ", ".join(cells))
    if set(ks) == set(KS):
        for s in seeds:
            d = {k: next(r for r in results if r["k"] == k and r["seed"] == s) for k in ks}
            print(f"  seed {s}: val − val(k=1) = " + ", ".join(f"k {k} {d[k]['val_nll'] - d[1]['val_nll']:+.4f}" for k in ks[1:])
                  + f"; 공통 64창 k=1 − k=64 = {d[1]['common_nll'] - d[64]['common_nll']:.4f}")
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
