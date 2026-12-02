"""3.10 §2: label 4개 + label 없는 예제 200개로 하는 self-training.

logistic regression을 label 데이터로 학습하고, 확신도가 threshold 이상인 label 없는 예제에
pseudo-label을 붙여 더한 뒤 다시 학습하기를 반복한다. 두 무리가 떨어진 설정과 겹치는 설정을
seed 0~4로 돌려 round별 test accuracy와 틀린 pseudo-label 수를 출력한다.
"""
import argparse

import numpy as np

LR, STEPS = 0.1, 2000          # learning rate, 학습 한 번의 gradient descent 횟수
SCALE = np.array([2.0, 0.5])   # x1 방향 standard deviation 2, x2 방향 0.5


def train(X, y):
    """w = 0, b = 0에서 binary cross-entropy를 full-batch gradient descent로 줄인다."""
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(STEPS):
        r = 1 / (1 + np.exp(-(X @ w + b))) - y      # sigmoid(점수) - 정답
        w, b = w - LR * X.T @ r / len(y), b - LR * r.mean()
    return w, b


def prob(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))


def make_data(seed, gap):
    """class 0은 (0, -gap), class 1은 (0, gap)이 평균. pool 102개씩, test 500개씩."""
    rng = np.random.default_rng(seed)
    blob = lambda n, mu: rng.normal(0, 1, (n, 2)) * SCALE + mu
    P = np.vstack([blob(102, [0, -gap]), blob(102, [0, gap])])
    py = np.r_[np.zeros(102), np.ones(102)]
    T = np.vstack([blob(500, [0, -gap]), blob(500, [0, gap])])
    ty = np.r_[np.zeros(500), np.ones(500)]
    lab = np.r_[rng.choice(102, 2, replace=False), 102 + rng.choice(102, 2, replace=False)]
    return P, py, T, ty, lab


def self_train(P, py, T, ty, lab, threshold=0.9, per_round=20, max_rounds=10):
    """round별 (test accuracy, 붙인 pseudo-label 수, 그중 틀린 수)를 돌려준다."""
    idx = list(lab)                          # 학습에 쓰는 예제의 pool 번호
    yl = list(py[lab])                       # 그 label(처음 4개는 참 label)
    rest = np.setdiff1d(np.arange(len(P)), lab)
    hist = []
    for rnd in range(max_rounds + 1):
        w, b = train(P[idx], np.array(yl))
        acc = np.mean((T @ w + b > 0) == ty)
        wrong = int(np.sum(np.array(yl[4:]) != py[idx[4:]]))
        hist.append((rnd, acc, len(idx) - 4, wrong))
        if rnd == max_rounds or len(rest) == 0:
            break
        q = prob(P[rest], w, b)
        conf = np.maximum(q, 1 - q)
        ok = np.where(conf >= threshold)[0]
        if len(ok) == 0:
            break
        pick = ok[np.argsort(-conf[ok])][:per_round]     # 확신도가 높은 순으로 최대 per_round개
        idx += list(rest[pick])
        yl += list((q[pick] > 0.5).astype(float))         # pseudo-label = 모델의 예측 class
        rest = np.delete(rest, pick)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.9)
    args = ap.parse_args()
    for name, gap in (("설정 1: 떨어진 두 무리", 1.5), ("설정 2: 겹치는 두 무리", 0.5)):
        print(f"== {name} (threshold {args.threshold})")
        finals, starts, fulls = [], [], []
        for seed in range(5):
            P, py, T, ty, lab = make_data(seed, gap)
            hist = self_train(P, py, T, ty, lab, threshold=args.threshold)
            w, b = train(P, py)                               # 204개 모두 참 label
            full = np.mean((T @ w + b > 0) == ty)
            line = " ".join(f"{acc:.3f}" for _, acc, _, _ in hist)
            print(f"seed {seed}  round별 test accuracy: {line}")
            print(f"        pseudo-label {hist[-1][2]}개 중 틀린 것 {hist[-1][3]}개, "
                  f"204개 모두 label {full:.3f}")
            starts.append(hist[0][1]); finals.append(hist[-1][1]); fulls.append(full)
        for label, v in (("label 4개만", starts), ("self-training 끝", finals), ("204개 모두 label", fulls)):
            print(f"  {label:<18} 평균 {np.mean(v):.3f}  standard deviation {np.std(v):.3f}")


if __name__ == "__main__":
    main()
