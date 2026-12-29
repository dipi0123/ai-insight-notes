"""8.1장 §4 실험 E1: SmolLM2의 layer별 hidden state에서 현재·이전·다음 token이 선형으로 읽히나.

사전학습 weight와 같은 config의 무작위 초기화(seed마다 새로)를 같은 입력으로 비교한다.
- 입력: 1~7부마다 128-token 조각 200개(seed별로 고른다), 조각마다 위치 8개(1~126, 서로 다르게)
- 표현: hidden_states의 layer 0, 3, …, 30
- 대상: 현재·이전·다음 token. 대상마다 가장 잦은 token 30개만 class로 쓴다
- 나누기: 대상마다 seed별 무작위 절반이 학습, 나머지가 평가. 두 초기화에 같은 나누기
- 기준선: majority(학습 절반의 최빈 class), layer 0
가설(실행 전에 정함, 문턱은 시험 seed 0·1에서): H1·H2(이전 token), H3(다음 token). 판정을 출력한다.
사용: probe_tokens.py [--seeds 5 6 7 8 9] [--json 파일]
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I로 돌려도 같은 폴더를 찾는다
import corpus  # noqa: E402
from probe import LAYERS, hidden, linear_probe, load_model, tokenizer  # noqa: E402

T, PER_PART, N_POS, TOP = 128, 200, 8, 30
TARGETS = {"현재": 0, "이전": -1, "다음": 1}


def part_chunks(tok):
    """부마다 장들을 token으로 바꿔 이어 붙이고 겹치지 않는 T-token 조각으로 자른다."""
    chunks = {}
    for p, texts in corpus.by_part().items():
        ids = [i for t in texts for i in tok(t)["input_ids"]]
        chunks[p] = np.array([ids[i:i + T] for i in range(0, len(ids) - T + 1, T)])
    return chunks


def sample(chunks, seed):
    rng = np.random.default_rng(seed)
    X = np.concatenate([c[rng.choice(len(c), PER_PART, replace=False)] for c in chunks.values()])
    pos = np.stack([rng.permutation(T - 2)[:N_POS] + 1 for _ in range(len(X))])   # 위치 1~126
    return torch.tensor(X), torch.tensor(pos)


def targets(X, pos, seed):
    """대상마다 (쓸 행 index, class 0~29, 학습 행, 평가 행)."""
    rows = torch.arange(len(X))[:, None].expand_as(pos)
    out = {}
    for k, (name, shift) in enumerate(TARGETS.items()):
        tgt = X[rows, pos + shift].reshape(-1)                               # (N·P,)
        vals, cnt = torch.unique(tgt, return_counts=True)
        top = vals[torch.argsort(cnt, descending=True, stable=True)[:TOP]]
        idx = torch.nonzero(torch.isin(tgt, top)).squeeze(1)
        y = (tgt[idx][:, None] == top[None, :]).float().argmax(1)
        perm = torch.randperm(len(idx), generator=torch.Generator().manual_seed(seed * 10 + k))
        h = len(idx) // 2
        out[name] = (idx, y, perm[:h], perm[h:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--json")
    args = ap.parse_args()
    t0 = time.time()
    tok = tokenizer()
    chunks = part_chunks(tok)
    print("부별 조각 수", {p: len(c) for p, c in chunks.items()})
    res = {}
    for seed in args.seeds:
        X, pos = sample(chunks, seed)
        tg = targets(X, pos, seed)
        res[seed] = {}
        for init in ("pre", "rand"):
            ts = time.time()
            H = hidden(load_model(init, seed), X, pos).reshape(len(X) * N_POS, len(LAYERS), -1)
            fwd = time.time() - ts
            res[seed][init] = {}
            for name, (idx, y, a, b) in tg.items():
                maj = (y[b] == torch.bincount(y[a], minlength=TOP).argmax()).float().mean().item()
                acc = [linear_probe(H[idx[a], j], y[a], H[idx[b], j], y[b], TOP, seed)
                       for j in range(len(LAYERS))]
                res[seed][init][name] = {"majority": maj, "acc": acc, "n": [len(a), len(b)]}
                print(f"seed {seed} {init:4s} {name} 학습 {len(a)} 평가 {len(b)} majority {maj:.3f} | "
                      + " ".join(f"{v:.3f}" for v in acc), flush=True)
            print(f"seed {seed} {init} forward {fwd:.1f}초", flush=True)
    judge(res, args.seeds)
    print(f"전체 {time.time() - t0:.1f}초, 최대 메모리 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f}GB")
    if args.json:
        Path(args.json).write_text(json.dumps({"layers": LAYERS, "res": res}, ensure_ascii=False), encoding="utf-8")


def judge(res, seeds):
    li = {l: j for j, l in enumerate(LAYERS)}
    h1 = h2 = h3 = True
    for s in seeds:
        pp, rp = res[s]["pre"]["이전"]["acc"], res[s]["rand"]["이전"]["acc"]
        pn = res[s]["pre"]["다음"]["acc"]
        h1 &= pp[li[3]] >= 0.85 and all(pp[li[l]] - pp[0] >= 0.25 for l in LAYERS[1:])
        h2 &= all(rp[li[l]] <= 0.20 and pp[li[l]] - rp[li[l]] >= 0.5 for l in LAYERS if l >= 9)
        h3 &= pn[li[30]] - pn[0] >= 0.15
    print("판정 H1", "성립" if h1 else "불성립", "| H2", "성립" if h2 else "불성립", "| H3", "성립" if h3 else "불성립")
    for init in ("pre", "rand"):
        for name in TARGETS:
            a = np.array([res[s][init][name]["acc"] for s in seeds])
            m = [res[s][init][name]["majority"] for s in seeds]
            print(f"{init:4s} {name} 평균 " + " ".join(f"{v:.3f}" for v in a.mean(0))
                  + f" | seed 폭 최대 {(a.max(0) - a.min(0)).max():.3f} | majority {min(m):.3f}~{max(m):.3f}")


if __name__ == "__main__":
    main()
