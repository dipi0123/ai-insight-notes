"""5.8장: 숫자 열 뒤집기를 세 조건 × seed 0~4로 학습하고 평가한다.

(가) 위치 정보 있음  (나) 위치 정보 없음  (다) attention 없음. 설정은 실행 전에 정해 두었다(README).
--json 파일을 주면 그림에 쓴 값(학습 곡선, (가) seed 0 첫 layer의 평균 attention weight)을 그 파일에 쓴다.
바꿔 보기용 인자: --no-causal, --pos, --post-norm, --D, --h, --L, --N, --max-len, --task, --no-repeat, --device.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import TinyTransformer, greedy              # noqa: E402

SEP = 10                                                # 구분 token id. 숫자는 0~9
CONDITIONS = {"가": dict(pos="learned"), "나": dict(pos=None), "다": dict(pos="learned", attention=False)}
NAMES = {"가": "(가) 위치 정보 있음", "나": "(나) 위치 정보 없음", "다": "(다) attention 없음"}


def make_batch(B, N, g, task="reverse", repeat=True):
    """입력 (B, 2N), 정답 (B, 2N). 열 = 숫자 N개 + 구분 token + 뒤집은(또는 그대로 둔) 숫자 N개."""
    if repeat:
        digits = torch.randint(0, 10, (B, N), generator=g)   # 서로 독립, 중복 허용
    else:
        digits = torch.stack([torch.randperm(10, generator=g)[:N] for _ in range(B)])
    tail = digits.flip(1) if task == "reverse" else digits
    seq = torch.cat([digits, torch.full((B, 1), SEP), tail], dim=1)   # (B, 2N + 1)
    x, y = seq[:, :-1], seq[:, 1:].clone()              # 한 칸 민 정답
    y[:, :N] = -100                                     # 앞 절반의 정답은 loss에서 뺀다(ignore_index)
    return x, y


def build(cond, seed, a):
    torch.manual_seed(seed)                             # 초기값
    kw = dict(CONDITIONS[cond])
    if kw.get("pos") == "learned" and a.pos != "learned":
        kw["pos"] = a.pos if a.pos != "none" else None
    return TinyTransformer(V=11, D=a.D, h=a.h, L=a.L, d_ff=4 * a.D, max_len=a.max_len or 2 * a.N, causal=not a.no_causal,
                           norm_first=not a.post_norm, **kw).to(a.device)


@torch.no_grad()
def evaluate(model, x, y, N):
    model.eval()
    logits = model(x)                                   # (n, 2N, V)
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
    tok_acc = (logits[:, N:].argmax(-1) == y[:, N:]).float().mean().item()
    gen = greedy(model, x[:, :N + 1], N)                # 숫자 N개와 구분 token만 주고 N개를 이어 쓴다
    seq_acc = (gen == y[:, N:]).all(dim=1).float().mean().item()
    return loss, tok_acc, seq_acc


@torch.no_grad()
def mirror_share(model, x, N):
    """첫 layer에서 출력 위치 N..2N-1의 query가 가장 큰 weight를 준 key가 거울 위치(N + i -> N - 1 - i)인 비율."""
    weights = []
    model.eval()
    model(x, weights)
    A = weights[0][:, :, N:]                            # (n, h, N, 2N): 출력 절반의 query 행
    mirror = torch.arange(N - 1, -1, -1, device=x.device)   # (N,)
    per_head = (A.argmax(-1) == mirror).float().mean(dim=(0, 2))   # (h,)
    mean_head = (A.mean(1).argmax(-1) == mirror).float().mean().item()
    return per_head.tolist(), mean_head, weights[0].mean(dim=0).tolist()   # 평균 weight (h, 2N, 2N)


def run(cond, seed, a, test):
    model = build(cond, seed, a)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)    # weight_decay 기본값 0.01
    loss_fn = nn.CrossEntropyLoss()                     # ignore_index 기본값 -100
    g = torch.Generator().manual_seed(seed)             # 학습 batch
    losses, first = [], None
    t0 = time.perf_counter()
    for step in range(a.steps):
        model.train()
        x, y = make_batch(a.batch, a.N, g, a.task, not a.no_repeat)
        x, y = x.to(a.device), y.to(a.device)
        loss = loss_fn(model(x).flatten(0, 1), y.flatten())   # (B·2N, V)와 (B·2N,)
        if first is None:
            first = loss.item()                         # 학습 전 첫 batch의 loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    seconds = time.perf_counter() - t0
    tx, ty = (t.to(a.device) for t in test)
    res = dict(cond=cond, seed=seed, params=n_params, first=first, losses=losses, seconds=seconds)
    res["test_loss"], res["tok_acc"], res["seq_acc"] = evaluate(model, tx, ty, a.N)
    if model.blocks[0].attn is not None:
        res["mirror_heads"], res["mirror_mean"], res["attn_map"] = mirror_share(model, tx, a.N)
    return res


def ms(v):
    return f"{statistics.mean(v):.4f} ± {statistics.stdev(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conditions", default="가나다")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--D", type=int, default=64)
    p.add_argument("--h", type=int, default=4)
    p.add_argument("--L", type=int, default=2)
    p.add_argument("--N", type=int, default=8)
    p.add_argument("--max-len", type=int, help="위치 표의 행 수. 주지 않으면 입력 길이 2N")
    p.add_argument("--pos", default="learned", choices=["learned", "sinusoidal", "none"])
    p.add_argument("--no-causal", action="store_true")
    p.add_argument("--post-norm", action="store_true")
    p.add_argument("--task", default="reverse", choices=["reverse", "copy"])
    p.add_argument("--no-repeat", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--json")
    a = p.parse_args()

    print(f"torch {torch.__version__}, device {a.device}, CPU thread {torch.get_num_threads()}")
    test = make_batch(2000, a.N, torch.Generator().manual_seed(99), a.task, not a.no_repeat)   # 모든 조건·seed가 같은 test
    print(f"test {tuple(test[0].shape)}, 첫 열 입력 {test[0][0].tolist()}")
    print(f"                  정답 {test[1][0].tolist()}")
    results, t_all = [], time.perf_counter()
    for cond in a.conditions:
        for seed in a.seeds:
            r = run(cond, seed, a, test)
            results.append(r)
            tail = statistics.mean(r["losses"][-100:])
            print(f"{NAMES[cond]} seed {seed}: parameter {r['params']:,} · 첫 loss {r['first']:.4f} · 마지막 100 step train loss {tail:.4f}"
                  f" · test loss {r['test_loss']:.4f} · token acc {r['tok_acc']:.4f} · sequence acc {r['seq_acc']:.4f}")
            if "mirror_heads" in r:
                heads = ", ".join(f"{v:.3f}" for v in r["mirror_heads"])
                print(f"    첫 layer 거울 위치 비율: head별 [{heads}] · head 평균 weight {r['mirror_mean']:.3f}")
            print(f"    시간 {r['seconds']:.1f}초")

    print(f"\n요약 (seed {a.seeds[0]}~{a.seeds[-1]}, 평균 ± standard deviation)   log 11 = {math.log(11):.4f}, log 10 = {math.log(10):.4f}")
    by = {c: [r for r in results if r["cond"] == c] for c in a.conditions}
    for c, rs in by.items():
        print(f"{NAMES[c]}: 첫 loss {ms([r['first'] for r in rs])} · test loss {ms([r['test_loss'] for r in rs])}"
              f" · token acc {ms([r['tok_acc'] for r in rs])} · sequence acc {ms([r['seq_acc'] for r in rs])}")
    if "가" in by:
        n = sum(r["tok_acc"] >= 0.99 for r in by["가"])
        print(f"H1 (가) token acc ≥ 0.99: {n}/{len(by['가'])} seed")
    if "다" in by:
        n = sum(abs(r["test_loss"] - math.log(10)) <= 0.05 for r in by["다"])
        print(f"H2 (다) |test loss - log 10| ≤ 0.05: {n}/{len(by['다'])} seed, 범위 {min(r['test_loss'] for r in by['다']):.4f} ~ {max(r['test_loss'] for r in by['다']):.4f}")
    if "나" in by:
        print(f"M1 (나) token acc 범위 {min(r['tok_acc'] for r in by['나']):.4f} ~ {max(r['tok_acc'] for r in by['나']):.4f}"
              f", sequence acc 범위 {min(r['seq_acc'] for r in by['나']):.4f} ~ {max(r['seq_acc'] for r in by['나']):.4f}")
    if "가" in by and "mirror_mean" in by["가"][0]:
        best = [max(r["mirror_heads"]) for r in by["가"]]
        print(f"M2 (가) 첫 layer 거울 위치 비율: head 가운데 가장 높은 값 {ms(best)} (범위 {min(best):.3f} ~ {max(best):.3f})"
              f", head 평균 weight {ms([r['mirror_mean'] for r in by['가']])}")
    print(f"시간 전체 {time.perf_counter() - t_all:.1f}초")
    if a.json:
        keep = ("cond", "seed", "params", "first", "losses", "test_loss", "tok_acc", "seq_acc", "mirror_heads", "mirror_mean")
        out = {"config": vars(a), "runs": [{k: r[k] for k in keep if k in r} for r in results]}
        first_a = next((r for r in results if r["cond"] == "가" and r["seed"] == a.seeds[0] and "attn_map" in r), None)
        if first_a:
            out["attn_map_seed0"] = first_a["attn_map"]
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
