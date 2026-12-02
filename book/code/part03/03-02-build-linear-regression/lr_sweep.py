"""learning rate·feature 크기를 바꿔 gradient descent의 수렴·느림·발산을 seed 0~4에서 판정한다.

실행: book/code/.venv/bin/python book/code/part03/03-02-build-linear-regression/lr_sweep.py
--json 파일을 주면 seed 0의 loss 기록(그림용)을 그 파일에 쓴다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I로 돌려도 같은 폴더를 찾는다
from linear_regression import closed_form, make_data, train  # noqa: E402

SEEDS = range(5)
ITERS, TOL = 1000, 1e-3
GRID = {   # 조건마다 (이름, 절댓값 또는 ("rel", 배수))
    "원래 feature": [0.001, 0.01, 0.1, 0.3, 0.5, ("rel", 0.9), ("rel", 1.1)],
    "1000배 feature": [0.1, 1e-7, ("rel", 0.9), ("rel", 1.1)],
    "standardization": [0.001, 0.01, 0.1, 0.3, 0.5, ("rel", 0.9), ("rel", 1.1)],
}


def eigenvalues(X):
    """J의 Hessian (2/m) X̃^T X̃의 eigenvalue(오름차순). X̃는 1로 된 열을 붙인 X."""
    Xt = np.hstack([X, np.ones((X.shape[0], 1))])
    return np.linalg.eigvalsh((2 / X.shape[0]) * Xt.T @ Xt)


def eta_max(X):
    """발산 경계 2/λ_max."""
    return 2 / eigenvalues(X).max()


def features(X, cond):
    if cond == "1000배 feature":
        return X * 1000
    if cond == "standardization":
        return (X - X.mean(axis=0)) / X.std(axis=0)
    return X


def judge(X, y, eta):
    """판정: 수렴(1000번 뒤 모든 parameter가 closed-form에서 1e-3 이하), 발산, 느림."""
    w, b, losses, div_at = train(X, y, eta, ITERS)
    if div_at is not None:
        return "발산", div_at, None, None, losses
    w_cf, b_cf = closed_form(X, y)
    dw, db = float(np.max(np.abs(w - w_cf))), float(abs(b - b_cf))
    return ("수렴" if max(dw, db) <= TOL else "느림"), None, dw, db, losses


def label(e):
    return f"{e[1]}·η_max" if isinstance(e, tuple) else f"{e:g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="seed 0의 loss 기록을 적을 파일")
    args = ap.parse_args()
    curves = {}
    for cond, grid in GRID.items():
        print(f"\n== {cond}")
        for seed in SEEDS:
            X0, y = make_data(seed)
            lam = eigenvalues(features(X0, cond))
            print(f"seed {seed}: λ_min = {lam[0]:.4g}, λ_max = {lam[-1]:.4g}, η_max = 2/λ_max = {2 / lam[-1]:.4g}")
        print(f"{'learning rate':>14} | " + " | ".join(f"seed {s}" for s in SEEDS))
        for e in grid:
            cells = []
            for seed in SEEDS:
                X0, y = make_data(seed)
                X = features(X0, cond)
                eta = e[1] * eta_max(X) if isinstance(e, tuple) else e
                verdict, div_at, dw, db, losses = judge(X, y, eta)
                if verdict == "발산":
                    cells.append(f"발산({div_at})")
                else:
                    cells.append(f"{verdict} w{dw:.1e} b{db:.1e}")
                if seed == 0 and cond == "원래 feature":
                    curves[label(e)] = {"eta": eta, "verdict": verdict, "div_at": div_at,
                                        "losses": [float(v) for v in losses]}
            print(f"{label(e):>14} | " + " | ".join(cells))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(curves, f)


if __name__ == "__main__":
    main()
