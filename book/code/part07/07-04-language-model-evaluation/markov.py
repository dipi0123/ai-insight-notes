"""7.4장 §2: 정답 분포를 아는 Markov 원천에서 perplexity를 확인한다.

기호 8개의 1차 Markov chain을 seed마다 새로 만든다. 전이 행렬의 행마다 Dirichlet(농도 1.0)에서 뽑고,
정상 분포 μ에서 시작해 학습 열 20,000 token과 평가 열 20,000 token을 따로 만든다.
평가 열의 둘째 token부터 19,999개를 네 모델로 잰다(모두 바로 앞 기호를 볼 수 있다).
  참 모델      전이 행렬 그대로 p(x_t | x_{t-1})
  bigram       학습 열의 전이 횟수에 1을 더해 센 p(j | i) = (c(i, j) + 1) / (c(i) + 8)
  unigram      학습 열의 기호 횟수에 1을 더해 센 p(j) = (c(j) + 1) / (20,000 + 8). 앞 기호를 보지 않는다
  uniform      모든 기호에 1/8
entropy rate H = -Σ_i μ_i Σ_j P_ij log P_ij(nat). 참 모델의 평균 NLL은 이 값 근처여야 한다.
표준오차는 평가 NLL 19,999개를 앞에서부터 40묶음으로 나눈 묶음 평균들의 표준편차 / √40(batch means).
가설(실행 전에 정함): H1 참 모델의 평균 NLL과 H의 차이가 표준오차의 4배 안. H2 perplexity가 참 모델 < bigram < unigram.

python markov.py [--seeds 5 6 7 8 9] [--json 파일]
"""
import argparse
import json
import math

import numpy as np

K, N_TRAIN, N_EVAL, ALPHA, BATCHES = 8, 20_000, 20_000, 1.0, 40


def stationary(P):
    """μ P = μ인 확률 vector(고윳값 1의 왼쪽 고유벡터)."""
    w, v = np.linalg.eig(P.T)
    mu = np.real(v[:, np.argmin(np.abs(w - 1))])
    return mu / mu.sum()


def sample_chain(P, mu, n, rng):
    x = np.empty(n, dtype=np.int64)
    x[0] = rng.choice(K, p=mu)
    u = rng.random(n)
    cum = np.cumsum(P, axis=1)
    for t in range(1, n):
        x[t] = min(int(np.searchsorted(cum[x[t - 1]], u[t], side="right")), K - 1)
    return x


def run(seed):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.full(K, ALPHA), size=K)        # 행마다 하나의 분포 (K, K)
    mu = stationary(P)
    H = float(-(mu[:, None] * P * np.log(P)).sum())     # entropy rate(nat)
    train = sample_chain(P, mu, N_TRAIN, rng)
    ev = sample_chain(P, mu, N_EVAL, rng)
    prev, cur = ev[:-1], ev[1:]                         # 평가 token 19,999개와 그 앞 기호
    c2 = np.zeros((K, K))
    np.add.at(c2, (train[:-1], train[1:]), 1)
    bigram = (c2 + 1) / (c2.sum(1, keepdims=True) + K)
    c1 = np.bincount(train, minlength=K)
    unigram = (c1 + 1) / (N_TRAIN + K)
    nll = {"참 모델": -np.log(P[prev, cur]), "bigram": -np.log(bigram[prev, cur]),
           "unigram": -np.log(unigram[cur]), "uniform": np.full(len(cur), math.log(K))}
    out = {"seed": seed, "H": H, "exp_H": math.exp(H), "n": int(len(cur))}
    for name, v in nll.items():
        out[name] = {"nll": float(v.mean()), "ppl": math.exp(v.mean())}
    bm = np.array([b.mean() for b in np.array_split(nll["참 모델"], BATCHES)])
    out["se"] = float(bm.std(ddof=1) / math.sqrt(BATCHES))
    out["gap"] = out["참 모델"]["nll"] - H
    out["H1"] = abs(out["gap"]) < 4 * out["se"]
    out["H2"] = out["참 모델"]["ppl"] < out["bigram"]["ppl"] < out["unigram"]["ppl"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--json")
    args = ap.parse_args()
    rows = [run(s) for s in args.seeds]
    print(f"기호 {K}개, Dirichlet 농도 {ALPHA}, 학습 {N_TRAIN:,} token, 평가 token {rows[0]['n']:,}개")
    print("seed | H(nat) exp(H) | perplexity: 참 모델 bigram unigram uniform | NLL−H  표준오차  (NLL−H)/SE | H1 H2")
    for r in rows:
        ppl = " ".join(f"{r[m]['ppl']:.4f}" for m in ("참 모델", "bigram", "unigram", "uniform"))
        print(f"{r['seed']:>4} | {r['H']:.4f} {r['exp_H']:.4f} | {ppl} | "
              f"{r['gap']:+.4f} {r['se']:.4f} {r['gap'] / r['se']:+.2f} | {r['H1']} {r['H2']}")
    ratio = [r["참 모델"]["ppl"] / r["exp_H"] - 1 for r in rows]
    print(f"참 모델 perplexity / exp(H) − 1: 최소 {min(ratio):+.4f}, 최대 {max(ratio):+.4f}, "
          f"절댓값 최대 {max(abs(x) for x in ratio):.4f}")
    print(f"(NLL−H)/SE 절댓값 최대 {max(abs(r['gap'] / r['se']) for r in rows):.2f}")
    print(f"H1 성립 {sum(r['H1'] for r in rows)}/{len(rows)}, H2 성립 {sum(r['H2'] for r in rows)}/{len(rows)}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
