"""NumPy로 linear regression을 gradient descent로 학습하고 closed-form 해와 비교한다.

실행: book/code/.venv/bin/python book/code/part03/03-02-build-linear-regression/linear_regression.py
--json 파일을 주면 그림에 쓰는 값(데이터, 학습한 직선, loss 기록)을 그 파일에 쓴다.
"""
import argparse
import json

import numpy as np

W_TRUE, B_TRUE = (3.0,), 2.0           # 참 관계 y = 3x + 2 + noise
W_TRUE_3 = (3.0, -1.0, 0.5)            # D = 3 확인용
RECORD = (0, 10, 100, 1000)                        # loss와 parameter를 적는 반복


# x ~ U(0, 2)를 D개 feature로 뽑고 y = x·w + b + N(0, noise^2)를 만든다
def make_data(seed, m=100, w_true=(3.0,), b_true=2.0, noise=0.5):
    rng = np.random.default_rng(seed)
    w_true = np.asarray(w_true, dtype=np.float64)
    X = rng.uniform(0.0, 2.0, size=(m, w_true.size))           # (m, D)
    y = X @ w_true + b_true + rng.normal(0.0, noise, size=m)   # (m,)
    return X, y


def predict(X, w, b):
    return X @ w + b                       # (m, D) @ (D,) + scalar -> (m,)


def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)


def gradients(X, y, w, b):
    """평균 MSE의 gradient: dJ/dw = (2/m) X^T (y_hat - y), dJ/db = (2/m) Σ(y_hat - y)."""
    m = X.shape[0]
    r = predict(X, w, b) - y               # residual, (m,)
    return (2 / m) * X.T @ r, (2 / m) * r.sum()


def numerical_gradients(X, y, w, b, h=1e-6):
    """centered difference로 parameter마다 gradient를 어림한다(2.2장 §5)."""
    theta = np.append(w, b)
    J = lambda t: mse(predict(X, t[:-1], t[-1]), y)
    g = np.zeros_like(theta)
    for j in range(theta.size):
        e = np.zeros_like(theta)
        e[j] = h
        g[j] = (J(theta + e) - J(theta - e)) / (2 * h)
    return g[:-1], g[-1]


def train(X, y, eta, iters=1000, diverge_factor=1e6):
    """gradient descent. 발산(loss가 inf·nan이거나 처음의 diverge_factor배 초과)하면 멈춘다."""
    w, b = np.zeros(X.shape[1]), 0.0       # 시작 parameter
    losses = []
    with np.errstate(over="ignore", invalid="ignore"):   # 발산하는 실행의 overflow 경고는 판정으로 대신한다
        for it in range(iters + 1):
            loss = mse(predict(X, w, b), y)
            losses.append(loss)
            if not np.isfinite(loss) or loss > diverge_factor * losses[0]:
                return w, b, losses, it    # 발산한 반복 번호
            if it == iters:
                break
            gw, gb = gradients(X, y, w, b)
            w, b = w - eta * gw, b - eta * gb   # update rule
    return w, b, losses, None


def closed_form(X, y):
    """1로 된 열을 붙여 least squares 문제를 np.linalg.lstsq로 푼다."""
    Xt = np.hstack([X, np.ones((X.shape[0], 1))])   # (m, D+1)
    theta, *_ = np.linalg.lstsq(Xt, y)
    return theta[:-1], theta[-1]


def history(X, y, eta, iters=1000):
    """RECORD의 반복마다 (반복, loss, w, b)를 돌려준다."""
    w, b = np.zeros(X.shape[1]), 0.0
    rows = []
    for it in range(iters + 1):
        if it in RECORD:
            rows.append((it, mse(predict(X, w, b), y), w.copy(), b))
        gw, gb = gradients(X, y, w, b)
        w, b = w - eta * gw, b - eta * gb
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓸 값을 적을 파일")
    args = ap.parse_args()

    X, y = make_data(0)
    print(f"데이터: seed 0, X {X.shape}, y {y.shape}, 참값 w = {W_TRUE[0]}, b = {B_TRUE}")

    eta = 0.1
    print(f"\n[표 1] learning rate {eta}, D = 1")
    print(f"{'반복':>6} {'loss':>10} {'w':>8} {'b':>8}")
    for it, loss, w, b in history(X, y, eta):
        print(f"{it:>6} {loss:>10.4f} {w[0]:>8.4f} {b:>8.4f}")

    w_gd, b_gd, losses, _ = train(X, y, eta)
    w_cf, b_cf = closed_form(X, y)
    print("\n[세 줄 비교]")
    print(f"gradient descent  w = {w_gd[0]:.4f}  b = {b_gd:.4f}  loss = {losses[-1]:.4f}")
    print(f"closed-form       w = {w_cf[0]:.4f}  b = {b_cf:.4f}  loss = {mse(predict(X, w_cf, b_cf), y):.4f}")
    print(f"참값              w = {W_TRUE[0]:.4f}  b = {B_TRUE:.4f}  loss = {mse(predict(X, np.array(W_TRUE), B_TRUE), y):.4f}")
    print(f"gradient descent와 closed-form의 최대 차이: {max(abs(w_gd[0] - w_cf[0]), abs(b_gd - b_cf)):.1e}")

    X3, y3 = make_data(0, w_true=W_TRUE_3)
    w0, b0 = np.full(3, 0.5), 0.0
    gw, gb = gradients(X3, y3, w0, b0)
    nw, nb = numerical_gradients(X3, y3, w0, b0)
    print(f"\n[gradient 검산] D = 3, seed 0, w = {w0.tolist()}, b = {b0}")
    print("손 유도 gradient(w, b):", np.round(np.append(gw, gb), 6).tolist())
    print(f"centered difference와의 최대 절대 차이: {np.max(np.abs(np.append(gw - nw, gb - nb))):.1e}")
    w3, b3, _, _ = train(X3, y3, eta)
    w3cf, b3cf = closed_form(X3, y3)
    print("D = 3 gradient descent(1000번):", np.round(np.append(w3, b3), 4).tolist())
    print("D = 3 closed-form:            ", np.round(np.append(w3cf, b3cf), 4).tolist())

    if args.json:
        out = {"x": X[:, 0].tolist(), "y": y.tolist(), "w_gd": float(w_gd[0]), "b_gd": float(b_gd),
               "w_true": W_TRUE[0], "b_true": B_TRUE}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
