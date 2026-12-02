"""3.10 §6: pool-based active learning. uncertainty sampling과 random sampling을 비교한다.

pool 1000개에서 label 10개로 시작해 round마다 10개씩 label을 더하며 logistic regression을
다시 학습한다. seed 0~4로 돌려 label 수별 test accuracy의 평균과 standard deviation을 출력한다.
"""
import argparse
import json

import numpy as np

LR, STEPS = 0.1, 2000
START, STEP, BUDGET = 10, 10, 100


def train(X, y):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(STEPS):
        r = 1 / (1 + np.exp(-(X @ w + b))) - y
        w, b = w - LR * X.T @ r / len(y), b - LR * r.mean()
    return w, b


def make_data(seed):
    """x ~ Uniform([-4, 4]^2), y ~ Bernoulli(sigmoid(3 (x2 - 0.5 x1)))."""
    rng = np.random.default_rng(seed)
    out = []
    for n in (1000, 1000):                    # pool, test
        X = rng.uniform(-4, 4, (n, 2))
        p = 1 / (1 + np.exp(-3 * (X[:, 1] - 0.5 * X[:, 0])))
        out += [X, (rng.uniform(size=n) < p).astype(float)]
    return out


def run(P, py, T, ty, start, strategy, rng=None):
    lab = list(start)
    curve, picked = [], []
    while True:
        w, b = train(P[lab], py[lab])
        curve.append(np.mean((T @ w + b > 0) == ty))
        if len(lab) >= BUDGET:
            return curve, picked
        rest = np.setdiff1d(np.arange(len(P)), lab)
        if strategy == "uncertainty":
            q = 1 / (1 + np.exp(-(P[rest] @ w + b)))
            new = rest[np.argsort(np.abs(q - 0.5))[:STEP]]    # 확률이 0.5에 가장 가까운 10개
        else:
            new = rng.choice(rest, STEP, replace=False)
        picked += list(new)
        lab += list(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림용 값을 쓸 파일")
    args = ap.parse_args()
    res = {"uncertainty": [], "random": []}
    pos, fulls = {"uncertainty": [], "random": []}, []
    for seed in range(5):
        P, py, T, ty = make_data(seed)
        start = np.random.default_rng(seed + 1000).choice(len(P), START, replace=False)
        for s in res:
            rng = np.random.default_rng(seed + 2000) if s == "random" else None
            curve, picked = run(P, py, T, ty, start, s, rng)
            res[s].append(curve)
            pos[s].append(py[picked].mean())
        w, b = train(P, py)
        fulls.append(np.mean((T @ w + b > 0) == ty))
        print(f"seed {seed}  시작 10개의 class 1 수 {int(py[start].sum())}")
        for s in res:
            print(f"  {s:<12}" + " ".join(f"{a:.3f}" for a in res[s][-1]))
    sizes = list(range(START, BUDGET + 1, STEP))
    print("\nlabel 수      " + " ".join(f"{n:>13}" for n in sizes))
    for s in res:
        a = np.array(res[s])
        print(f"{s:<12} " + " ".join(f"{m:.3f}±{d:.3f}".rjust(13) for m, d in zip(a.mean(0), a.std(0))))
    diff = np.array(res["uncertainty"]) - np.array(res["random"])
    print("차이(uncertainty - random) 평균 " + " ".join(f"{m:+.3f}" for m in diff.mean(0)))
    print("uncertainty가 더 높은 seed 수 " + " ".join(str(int((d > 0).sum())) for d in diff.T))
    print(f"고른 90개 중 class 1 비율 평균: uncertainty {np.mean(pos['uncertainty']):.3f}, random {np.mean(pos['random']):.3f}")
    print(f"pool 1000개 모두 label: 평균 {np.mean(fulls):.3f} ± {np.std(fulls):.3f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"sizes": sizes, "full": float(np.mean(fulls)),
                       **{s: np.array(res[s]).mean(0).tolist() for s in res},
                       **{s + "_sd": np.array(res[s]).std(0).tolist() for s in res}}, f)


if __name__ == "__main__":
    main()
