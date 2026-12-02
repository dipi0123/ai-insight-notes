"""3.10 §4: 두 task를 함께 배울 때와 차례로 배울 때.

task A와 B는 입력 평면의 다른 영역에 있고, 기울어진 직선 하나로 둘 다 가를 수 있다.
logistic regression으로 joint(함께), A → B(차례로), A → B + replay(A 학습 데이터 20개를 섞어)를
seed 0~4로 돌려 A·B test accuracy를 출력한다.
"""
import numpy as np

LR, STEPS = 0.1, 2000


def train(X, y, w=None, b=0.0):
    """(w, b)에서 시작해 binary cross-entropy를 full-batch gradient descent로 줄인다."""
    w = np.zeros(X.shape[1]) if w is None else w.copy()
    for _ in range(STEPS):
        r = 1 / (1 + np.exp(-(X @ w + b))) - y
        w, b = w - LR * X.T @ r / len(y), b - LR * r.mean()
    return w, b


def task(rng, n, mu0, mu1):
    """class 0과 1을 반씩, standard deviation 0.5인 Gaussian 두 무리."""
    X = np.vstack([rng.normal(mu0, 0.5, (n // 2, 2)), rng.normal(mu1, 0.5, (n // 2, 2))])
    return X, np.r_[np.zeros(n // 2), np.ones(n // 2)]


def acc(X, y, wb):
    w, b = wb
    return np.mean((X @ w + b > 0) == y)


def main():
    rows = {k: [] for k in ("A만 학습", "joint", "A → B", "A → B + replay")}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        XA, yA = task(rng, 200, [-4, -3], [-4, -1]); TA, tA = task(rng, 1000, [-4, -3], [-4, -1])
        XB, yB = task(rng, 200, [0, 1], [0, 3]); TB, tB = task(rng, 1000, [0, 1], [0, 3])
        joint = train(np.vstack([XA, XB]), np.r_[yA, yB])
        after_a = train(XA, yA)
        seq = train(XB, yB, *after_a)                                # A가 끝난 weight에서 B만
        keep = np.random.default_rng(seed + 1000).choice(200, 20, replace=False)
        rep = train(np.vstack([XB, XA[keep]]), np.r_[yB, yA[keep]], *after_a)
        for k, wb in (("A만 학습", after_a), ("joint", joint), ("A → B", seq), ("A → B + replay", rep)):
            rows[k].append((acc(TA, tA, wb), acc(TB, tB, wb)))
            if seed == 0:
                print(f"seed 0 {k:<15} w = {np.round(wb[0], 3)}, b = {wb[1]:.3f}")
    print()
    print(f"{'':<16}{'A test accuracy':<26}B test accuracy")
    for k, v in rows.items():
        a, bb = np.array(v).T
        print(f"{k:<16}{a.mean():.3f} ± {a.std():.3f} ({a.min():.3f}~{a.max():.3f})   "
              f"{bb.mean():.3f} ± {bb.std():.3f} ({bb.min():.3f}~{bb.max():.3f})")


if __name__ == "__main__":
    main()
