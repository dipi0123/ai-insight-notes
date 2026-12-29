"""8.1장 §5 실험 E2: token 순서를 섞은 글을 적은 label로 알아볼 수 있나.

SmolLM2 사전학습 weight와 같은 config의 무작위 초기화(seed마다 새로)를 고정하고,
layer마다 위치 평균(mean-pool)한 hidden state 위에 linear probe만 학습한다.
- 입력: 1~7부 전체를 token으로 바꿔 자른 64-token 조각 800개(seed별), 조각마다 token 순서를 섞은 판
- 쌍 0~399가 학습 풀, 400~799가 평가(원래 400 + 섞은 400). 학습은 앞에서부터 쌍 4·16·64·400개
- label: 원래 0, 섞음 1
가설(실행 전에 정함, 문턱은 시험 seed 0·1에서): H4·H5와 C(layer 0은 0.50). 판정을 출력한다.
사용: probe_shuffle.py [--seeds 5 6 7 8 9]
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I로 돌려도 같은 폴더를 찾는다
import corpus  # noqa: E402
from probe import LAYERS, hidden, linear_probe, load_model, tokenizer  # noqa: E402

T, N_PAIRS, POOL = 64, 800, 400
SIZES = (4, 16, 64, 400)


def pairs(ids, seed):
    rng = np.random.default_rng(seed)
    chunks = np.array([ids[i:i + T] for i in range(0, len(ids) - T + 1, T)])
    orig = chunks[rng.choice(len(chunks), N_PAIRS, replace=False)]
    shuf = np.stack([c[rng.permutation(T)] for c in orig])
    return torch.tensor(np.concatenate([orig, shuf])), len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    args = ap.parse_args()
    t0 = time.time()
    tok = tokenizer()
    ids = [i for _, t in corpus.chapters() for i in tok(t)["input_ids"]]
    y = torch.tensor([0] * N_PAIRS + [1] * N_PAIRS)
    test = torch.cat([torch.arange(POOL, N_PAIRS), torch.arange(POOL, N_PAIRS) + N_PAIRS])
    res = {}
    for seed in args.seeds:
        X, n_chunks = pairs(ids, seed)
        res[seed] = {}
        for init in ("pre", "rand"):
            ts = time.time()
            H = hidden(load_model(init, seed), X)                         # (1600, L, D) 위치 평균
            gap = (H[:N_PAIRS, 0] - H[N_PAIRS:, 0]).abs().max().item()   # layer 0: 원래 판과 섞은 판
            assert gap <= 1e-5, f"layer 0 mean-pool이 순서에 따라 달라졌다: {gap}"
            res[seed][init] = {}
            for n in SIZES:
                train = torch.cat([torch.arange(n), torch.arange(n) + N_PAIRS])
                acc = [linear_probe(H[train, j], y[train], H[test, j], y[test], 2, seed)
                       for j in range(len(LAYERS))]
                res[seed][init][n] = acc
                print(f"seed {seed} {init:4s} 쌍 {n:3d} | " + " ".join(f"{v:.3f}" for v in acc), flush=True)
            print(f"seed {seed} {init} 조각 {n_chunks}개 중 {N_PAIRS}개, layer 0 원래-섞음 최대 차이 {gap:.2e}, "
                  f"forward {time.time() - ts:.1f}초", flush=True)
    judge(res, args.seeds)
    print(f"전체 {time.time() - t0:.1f}초, 최대 메모리 {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f}GB")


def judge(res, seeds):
    li = {l: j for j, l in enumerate(LAYERS)}
    h4 = all(res[s]["pre"][16][li[l]] >= 0.95 for s in seeds for l in LAYERS if 3 <= l <= 27)
    h5 = all(max(res[s]["rand"][400]) <= 0.65 for s in seeds)
    c = all(abs(res[s][i][n][0] - 0.5) < 1e-9 for s in seeds for i in ("pre", "rand") for n in SIZES)
    print("판정 H4", "성립" if h4 else "불성립", "| H5", "성립" if h5 else "불성립", "| C", "성립" if c else "불성립")
    for init in ("pre", "rand"):
        for n in SIZES:
            a = np.array([res[s][init][n] for s in seeds])
            print(f"{init:4s} 쌍 {n:3d} 최소 " + " ".join(f"{v:.3f}" for v in a.min(0))
                  + " | 최대 " + " ".join(f"{v:.3f}" for v in a.max(0)))


if __name__ == "__main__":
    main()
