"""3.9장: 같은 두 반달 데이터에서 고전 machine learning 모델을 비교한다.

데이터 seed 0~4마다 학습 200개, test 1000개를 만들고, 모델마다 학습 accuracy와
test accuracy·F1(positive class는 1)을 잰다. 다섯 seed의 평균과 standard deviation을 출력한다.
--json 파일을 주면 seed 0에서 격자 100×100의 예측(그림에 쓴 값)을 그 파일에 쓴다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I로 돌려도 옆 파일을 찾게
from ensembles import Bagging, GradientBoosting, sigmoid  # noqa: E402
from tree import DecisionTree  # noqa: E402


def moons(n, rng, noise=0.3):
    """두 반달. 예제 i의 class는 i % 2라 두 class가 반씩이다."""
    y = np.arange(n) % 2
    t = rng.uniform(0, np.pi, n)
    x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x1, x2] + rng.normal(0, noise, (n, 2)), y


class LogisticRegression:
    """binary cross-entropy 평균을 full-batch gradient descent로 줄인다."""

    def __init__(self, eta=0.5, steps=2000):
        self.eta, self.steps = eta, steps

    def fit(self, X, y):
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for _ in range(self.steps):
            r = sigmoid(X @ self.w + self.b) - y          # 예측 확률 - 정답
            self.w -= self.eta * X.T @ r / len(y)
            self.b -= self.eta * r.mean()
        return self

    def predict(self, X):
        return (X @ self.w + self.b > 0).astype(int)      # sigmoid > 0.5와 같다


class KNN:
    """학습 데이터를 저장해 두고, Euclidean distance로 가까운 k개의 다수결로 정한다."""

    def __init__(self, k=15):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict(self, X):
        d2 = ((X[:, None, :] - self.X[None, :, :]) ** 2).sum(-1)   # (예측 수, 학습 수) 거리 제곱
        near = np.argsort(d2, axis=1, kind="stable")[:, :self.k]
        return (self.y[near].mean(1) > 0.5).astype(int)


def models(seed):
    rng = np.random.default_rng(seed + 1000)              # tree 묶음의 난수
    return {
        "logistic regression": LogisticRegression(),
        "tree 깊이 1": DecisionTree(max_depth=1),
        "tree 깊이 3": DecisionTree(max_depth=3),
        "tree 깊이 무제한": DecisionTree(),
        "bagging(tree 100)": Bagging(100, rng=rng),
        "random forest(tree 100)": Bagging(100, max_features=1, rng=rng),
        "gradient boosting(stump 100)": GradientBoosting(100, learning_rate=0.1, max_depth=1),
        "k-nearest neighbors(k=15)": KNN(15),
    }


def f1(y, pred):
    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    return 2 * tp / (2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="seed 0 격자 예측을 쓸 파일")
    args = ap.parse_args()
    start = time.perf_counter()
    rows = {}
    for seed in range(5):
        Xtr, ytr = moons(200, np.random.default_rng(seed))
        Xte, yte = moons(1000, np.random.default_rng(seed + 100))
        for name, model in models(seed).items():
            model.fit(Xtr, ytr)
            p_tr, p_te = model.predict(Xtr), model.predict(Xte)
            r = rows.setdefault(name, {"train": [], "test": [], "f1": [], "model0": None})
            r["train"].append(np.mean(p_tr == ytr))
            r["test"].append(np.mean(p_te == yte))
            r["f1"].append(f1(yte, p_te))
            if seed == 0:
                r["model0"] = model
    print("seed 0~4 평균 ± standard deviation(ddof=0). 학습 200개, test 1000개")
    print(f"{'모델':<28} {'학습 accuracy':>16} {'test accuracy':>16} {'test F1':>16}")
    for name, r in rows.items():
        cells = [f"{np.mean(r[k]):.3f} ± {np.std(r[k]):.3f}" for k in ("train", "test", "f1")]
        print(f"{name:<28} {cells[0]:>16} {cells[1]:>16} {cells[2]:>16}")
    print("seed별 test accuracy")
    for name, r in rows.items():
        print(f"  {name:<28} " + " ".join(f"{v:.3f}" for v in r["test"]))

    # feature 크기: x1을 1000배 하면 tree는 그대로, kNN은 달라진다(seed 0)
    Xtr, ytr = moons(200, np.random.default_rng(0))
    Xte, yte = moons(1000, np.random.default_rng(100))
    s = np.array([1000.0, 1.0])
    for name, make in (("tree 깊이 무제한", lambda: DecisionTree()), ("k-nearest neighbors(k=15)", lambda: KNN(15))):
        a = np.mean(make().fit(Xtr, ytr).predict(Xte) == yte)
        b = np.mean(make().fit(Xtr * s, ytr).predict(Xte * s) == yte)
        print(f"x1을 1000배: {name} test accuracy {a:.3f} -> {b:.3f}")
    t0 = rows["tree 깊이 무제한"]["model0"]
    print(f"seed 0의 깊이 무제한 tree: leaf {t0.n_leaves}개, 깊이 {t0.depth}")
    print(f"걸린 시간 {time.perf_counter() - start:.1f}초")

    if args.json:
        g1, g2 = np.linspace(-1.5, 2.5, 100), np.linspace(-1.0, 1.5, 100)
        G = np.array([(a, b) for b in g2 for a in g1])     # 행이 x2, 열이 x1인 격자
        out = {"g1": g1.tolist(), "g2": g2.tolist(), "X": Xtr.tolist(), "y": ytr.tolist(), "pred": {}}
        for name in ("logistic regression", "tree 깊이 무제한", "random forest(tree 100)", "gradient boosting(stump 100)"):
            out["pred"][name] = rows[name]["model0"].predict(G).astype(int).tolist()
            out.setdefault("test", {})[name] = rows[name]["test"][0]
        Path(args.json).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
