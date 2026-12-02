"""3.9장: NumPy로 만든 ensemble — bagging, random forest, gradient boosting.

decision tree는 같은 폴더의 tree.py를 쓴다. 직접 실행하면 3.9장 §5.5의 손 계산
(gradient boosting 두 걸음)과 bootstrap에서 빠지는 예제의 비율을 확인한다.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I로 돌려도 tree.py를 찾게
from tree import DecisionTree  # noqa: E402


class Bagging:
    """bootstrap sample마다 깊이 제한 없는 tree를 하나씩 학습하고 다수결로 합친다.

    max_features=None이면 bagging, 정수이면 node마다 feature를 그 수만큼 무작위로 골라
    그중에서만 나누는 random forest다.
    """

    def __init__(self, n_estimators=100, max_features=None, rng=None):
        self.n_estimators, self.max_features = n_estimators, max_features
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def fit(self, X, y):
        m = len(X)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = self.rng.integers(0, m, size=m)       # 복원 추출로 m개: bootstrap sample
            tree = DecisionTree(max_features=self.max_features, rng=self.rng)
            self.trees.append(tree.fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        votes = np.stack([t.predict(X) for t in self.trees])   # (tree 수, 예제 수), 0 또는 1
        return (votes.mean(0) > 0.5).astype(int)               # 다수결. 동점이면 class 0


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class GradientBoosting:
    """작은 regression tree를 음의 gradient에 하나씩 맞춰 더한다: F_t = F_{t-1} + nu * h_t.

    loss="squared"이면 L = (y - F)^2 / 2라 음의 gradient가 y - F다(3.2장의 residual F - y와 부호가 반대).
    loss="log"이면 binary log-loss이고 p = sigmoid(F), 음의 gradient가 y - p다.
    leaf 값은 그 leaf에 든 음의 gradient의 평균이다.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=1, loss="log"):
        self.n_estimators, self.nu, self.max_depth, self.loss = n_estimators, learning_rate, max_depth, loss

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if self.loss == "squared":
            self.F0 = y.mean()                         # squared loss를 가장 작게 하는 상수
        else:
            p = y.mean()
            self.F0 = np.log(p / (1 - p))              # log-loss를 가장 작게 하는 상수(log-odds)
        F = np.full(len(y), self.F0)
        self.trees = []
        for _ in range(self.n_estimators):
            g = y - F if self.loss == "squared" else y - sigmoid(F)   # 음의 gradient
            h = DecisionTree(max_depth=self.max_depth, task="regression").fit(X, g)
            F = F + self.nu * h.predict(X)
            self.trees.append(h)
        return self

    def decision_function(self, X, n_trees=None):
        trees = self.trees if n_trees is None else self.trees[:n_trees]
        return np.full(len(X), self.F0) + self.nu * sum(t.predict(X) for t in trees)

    def predict(self, X):
        F = self.decision_function(X)
        return F if self.loss == "squared" else (F > 0).astype(int)   # sigmoid(F) > 0.5와 같다


if __name__ == "__main__":
    # 3.9장 §5.5의 손 계산: 1차원 regression, 예제 4개, stump 두 개, nu = 1
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([1.0, 1.0, 3.0, 5.0])
    gb = GradientBoosting(n_estimators=2, learning_rate=1.0, max_depth=1, loss="squared").fit(X, y)
    print("F0", gb.F0)
    for k in range(3):
        F = gb.decision_function(X, n_trees=k)
        print(f"stump {k}개: F = {np.round(F, 4)}, y - F = {np.round(y - F, 4)}, MSE = {np.mean((y - F) ** 2):.4f}")
    for k, t in enumerate(gb.trees, 1):
        print(f"stump {k}: x <= {t.threshold[0]}이면 {t.value[t.left[0]][0]:.4f}, 아니면 {t.value[t.right[0]][0]:.4f}")

    # bootstrap sample에서 빠지는 예제의 비율: (1 - 1/m)^m, m이 크면 1/e에 가깝다
    rng = np.random.default_rng(0)
    for m in (10, 200, 10000):
        missing = [1 - len(np.unique(rng.integers(0, m, size=m))) / m for _ in range(200)]
        print(f"m = {m}: 빠진 비율 평균 {np.mean(missing):.4f}, (1 - 1/m)^m = {(1 - 1 / m) ** m:.4f}")
    print(f"1/e = {np.exp(-1):.4f}")
