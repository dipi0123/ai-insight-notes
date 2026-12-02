"""gradient descent가 반복할수록 train MSE와 test MSE가 어떻게 달라지는지 seed 0~4에서 잰다.

모델은 Gaussian basis function 40개 + bias인 linear model이고, 학습 예제는 15개다.
parameter(41개)가 예제보다 많아 학습을 오래 하면 noise까지 맞춘다.

실행: book/code/.venv/bin/python book/code/part03/03-05-overfitting-generalization/learning_curve.py
--json 파일을 주면 seed마다 기록한 반복 번호와 train·test MSE(그림용)를 그 파일에 쓴다.
"""
import argparse
import json

import numpy as np

SEEDS = range(5)
M_TRAIN, M_TEST, NOISE = 15, 1000, 0.3          # 학습 예제 15개, test 1000개, noise standard deviation 0.3
CENTERS, S = np.linspace(0, 1, 40), 0.05        # basis 중심 40개를 [0, 1]에 고르게, 폭 s = 0.05
MAX_ITER = 10_000
RECORD = np.unique(np.round(np.logspace(0, 4, 41)).astype(int))   # 반복 1~10^4를 로그 간격으로


def features(x):
    """Gaussian basis function 40개에 bias 열(1)을 붙인다. shape (m, 41)."""
    phi = np.exp(-((x[:, None] - CENTERS[None, :]) ** 2) / (2 * S ** 2))
    return np.hstack([phi, np.ones((len(x), 1))])


def make_data(rng, m):
    x = rng.uniform(0, 1, size=m)
    return x, np.sin(2 * np.pi * x) + rng.normal(0, NOISE, size=m)


def run(seed):
    rng = np.random.default_rng(seed)
    x, y = make_data(rng, M_TRAIN)
    xt, yt = make_data(rng, M_TEST)
    P, Pt = features(x), features(xt)
    lam_max = np.linalg.eigvalsh((2 / M_TRAIN) * P.T @ P).max()   # MSE의 Hessian의 가장 큰 eigenvalue
    eta = 0.5 * 2 / lam_max                                         # 발산 경계 2/λ_max의 절반
    theta = np.zeros(P.shape[1])
    rec = {"iter": [], "train": [], "test": []}
    for t in range(1, MAX_ITER + 1):
        r = P @ theta - y
        theta -= eta * (2 / M_TRAIN) * P.T @ r
        if t in RECORD:
            rec["iter"].append(t)
            rec["train"].append(float(np.mean((P @ theta - y) ** 2)))
            rec["test"].append(float(np.mean((Pt @ theta - yt) ** 2)))
    return eta, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="seed마다의 기록을 적을 파일")
    args = ap.parse_args()
    out = {}
    print("seed  learning rate  test 최저(반복)    반복 10^4의 train  test")
    for seed in SEEDS:
        eta, rec = run(seed)
        tr, te = np.array(rec["train"]), np.array(rec["test"])
        k = int(te.argmin())
        assert np.all(np.diff(tr) <= 0), "train MSE가 줄지 않은 구간이 있다"
        print(f"{seed:4d}  {eta:13.4f}  {te[k]:.4f}({rec['iter'][k]:5d})    {tr[-1]:.4f}             {te[-1]:.4f}")
        out[seed] = rec
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
