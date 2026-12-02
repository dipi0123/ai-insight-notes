"""3.9장: NumPy로 만든 decision tree(CART).

classification은 Gini impurity로, regression은 squared error로 나눈다.
node마다 모든 feature와 모든 threshold(정렬한 서로 다른 값의 중점)를 전수 탐색해
두 자식의 impurity를 예제 수로 가중한 값이 가장 작은 질문을 고른다.

직접 실행하면 3.9장 §4의 손 계산(점 8개)과 극단 사례를 확인한다.
"""
import numpy as np


def gini(counts):                              # class별 수(..., K)에서 1 - sum p_k^2
    p = counts / np.maximum(counts.sum(-1, keepdims=True), 1)
    return 1.0 - (p ** 2).sum(-1)


def best_split(x, Y):                          # feature 하나 x(n,), one-hot 정답 Y(n, K)
    """돌려주는 값: (두 자식의 가중 Gini, threshold). 자를 곳이 없으면 (inf, None)."""
    order = np.argsort(x, kind="stable")
    xs, Ys = x[order], Y[order]
    left = np.cumsum(Ys, axis=0)[:-1]          # i번째 뒤에서 자르면 왼쪽 class별 수
    right = Ys.sum(0) - left                   # 오른쪽 class별 수
    n_left, n = np.arange(1, len(xs)), len(xs)
    score = (n_left * gini(left) + (n - n_left) * gini(right)) / n
    score[xs[:-1] == xs[1:]] = np.inf          # 같은 값 사이에서는 자를 수 없다
    i = int(np.argmin(score))
    if not np.isfinite(score[i]):
        return np.inf, None
    return float(score[i]), float((xs[i] + xs[i + 1]) / 2)   # 중점을 threshold로


def best_split_sse(x, r):
    """regression용: feature 하나 x(n,)와 target r(n,)로 squared error 합이 가장 작은 threshold."""
    order = np.argsort(x, kind="stable")
    xs, rs = x[order], r[order]
    n = len(xs)
    n_left = np.arange(1, n)
    s, s2 = np.cumsum(rs)[:-1], np.cumsum(rs ** 2)[:-1]
    S, S2 = rs.sum(), (rs ** 2).sum()
    sse = (s2 - s ** 2 / n_left) + ((S2 - s2) - (S - s) ** 2 / (n - n_left))
    score = sse / n                            # 두 자식의 MSE를 예제 수로 가중한 값
    score[xs[:-1] == xs[1:]] = np.inf
    i = int(np.argmin(score))
    if not np.isfinite(score[i]):
        return np.inf, None
    return float(score[i]), float((xs[i] + xs[i + 1]) / 2)


class DecisionTree:
    """CART decision tree. task는 "classification" 또는 "regression".

    max_depth: None이면 깊이 제한 없음. max_features: node마다 후보로 볼 feature 수(None이면 모두).
    한 class뿐인 node(regression이면 target이 모두 같은 node)는 나누지 않는다.
    """

    def __init__(self, max_depth=None, task="classification", max_features=None, rng=None, n_classes=2):
        self.max_depth, self.task, self.max_features = max_depth, task, max_features
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.n_classes = n_classes

    def _leaf_value(self, y):
        if self.task == "classification":
            return np.bincount(y, minlength=self.n_classes) / len(y)   # leaf의 class 비율
        return np.array([y.mean()])                                    # leaf의 평균

    def _impurity(self, y):
        if self.task == "classification":
            return float(gini(np.bincount(y, minlength=self.n_classes)))
        return float(y.var())

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        Y = np.eye(self.n_classes)[y] if self.task == "classification" else None
        self.feature, self.threshold, self.left, self.right, self.value = [], [], [], [], []
        stack = [(np.arange(len(X)), 0, self._new_node())]
        while stack:
            idx, depth, node = stack.pop()
            self.value[node] = self._leaf_value(y[idx])
            if self._impurity(y[idx]) == 0.0 or len(idx) < 2:
                continue                                   # 한 class뿐이면 leaf
            if self.max_depth is not None and depth >= self.max_depth:
                continue
            feats = np.arange(X.shape[1])
            if self.max_features is not None:
                feats = self.rng.choice(feats, size=self.max_features, replace=False)
            best = (np.inf, None, None)
            for j in feats:
                if self.task == "classification":
                    score, t = best_split(X[idx, j], Y[idx])
                else:
                    score, t = best_split_sse(X[idx, j], y[idx])
                if score < best[0]:
                    best = (score, int(j), t)
            if best[1] is None:
                continue                                   # 자를 곳이 없으면 leaf
            _, j, t = best
            go_left = X[idx, j] <= t
            self.feature[node], self.threshold[node] = j, t
            self.left[node], self.right[node] = self._new_node(), self._new_node()
            stack.append((idx[go_left], depth + 1, self.left[node]))
            stack.append((idx[~go_left], depth + 1, self.right[node]))
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)
        self.left, self.right = np.array(self.left), np.array(self.right)
        self.value = np.array(self.value)
        return self

    def _new_node(self):
        for a, v in ((self.feature, -1), (self.threshold, 0.0), (self.left, -1), (self.right, -1), (self.value, None)):
            a.append(v)
        return len(self.feature) - 1

    def apply(self, X):
        """예제마다 도착한 leaf 번호. 깊이만큼만 배열 연산을 반복한다(예제마다 도는 반복문 없음)."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        while True:
            f = self.feature[node]
            inner = np.flatnonzero(f >= 0)
            if len(inner) == 0:
                return node
            n = node[inner]
            go_left = X[inner, f[inner]] <= self.threshold[n]
            node[inner] = np.where(go_left, self.left[n], self.right[n])

    def predict_value(self, X):
        """classification이면 leaf의 class 비율(m, K), regression이면 leaf의 평균(m,)."""
        v = self.value[self.apply(X)]
        return v if self.task == "classification" else v[:, 0]

    def predict(self, X):
        return self.predict_value(X).argmax(1) if self.task == "classification" else self.predict_value(X)

    @property
    def n_leaves(self):
        return int((self.feature < 0).sum())

    @property
    def depth(self):
        d = np.zeros(len(self.feature), dtype=int)
        for i in range(len(self.feature)):               # 자식 번호는 언제나 부모보다 크다
            if self.feature[i] >= 0:
                d[self.left[i]] = d[self.right[i]] = d[i] + 1
        return int(d.max())


if __name__ == "__main__":
    # 3.9장 §4.2의 점 8개: (x1, x2)와 class
    X = np.array([[1, 3], [2, 1], [2, 4], [4, 1], [1, 2], [3, 2], [3, 4], [4, 3]], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    Y = np.eye(2)[y]
    print("root Gini", gini(np.bincount(y)))
    for j in (0, 1):
        score, t = best_split(X[:, j], Y)
        print(f"x{j + 1}로 가장 좋은 질문: x{j + 1} <= {t}, 두 자식의 가중 Gini {score:.4f}, 감소 {0.5 - score:.4f}")
    tree = DecisionTree(max_depth=1).fit(X, y)
    print(f"깊이 1 tree가 고른 질문: x{tree.feature[0] + 1} <= {tree.threshold[0]}")
    tree2 = DecisionTree(max_depth=2).fit(X, y)
    for i in range(len(tree2.feature)):
        if tree2.feature[i] >= 0:
            print(f"  node {i}: x{tree2.feature[i] + 1} <= {tree2.threshold[i]} -> 왼쪽 node {tree2.left[i]}, 오른쪽 node {tree2.right[i]}")
        else:
            print(f"  node {i}: leaf, class 비율 {tree2.value[i]}")
    print("깊이 2 tree의 학습 accuracy", (tree2.predict(X) == y).mean())

    # 극단 사례 1: 한 class뿐인 데이터는 나누지 않는다
    one = DecisionTree().fit(X, np.zeros(8, dtype=int))
    print("한 class뿐인 데이터: node 수", len(one.feature))
    # 극단 사례 2: 깊이 제한이 없으면 학습 데이터를 모두 맞힌다(같은 입력에 다른 class가 없을 때)
    rng = np.random.default_rng(0)
    Xr = rng.normal(size=(200, 2))
    yr = rng.integers(0, 2, 200)                          # 입력과 상관없는 무작위 label
    full = DecisionTree().fit(Xr, yr)
    print(f"무작위 label 200개, 깊이 제한 없음: 학습 accuracy {(full.predict(Xr) == yr).mean()}, "
          f"leaf {full.n_leaves}개, 깊이 {full.depth}")
