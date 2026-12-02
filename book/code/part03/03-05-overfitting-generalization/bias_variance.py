"""학습 세트 200개로 polynomial 차수 0·1·3·9의 bias²와 variance를 잰다.

학습 세트마다 x는 [0, 1]에 고르게 놓은 10개 점으로 같고, noise만 seed 0~199로 새로 뽑는다.
각 학습 세트로 맞춘 polynomial을 같은 test 입력 1000개에서 예측해 비교한다.
끝으로 같은 방식으로 예제만 100개로 늘린 차수 9를 잰다.

실행: book/code/.venv/bin/python book/code/part03/03-05-overfitting-generalization/bias_variance.py
"""
import numpy as np

N_SETS, M, NOISE = 200, 10, 0.3                  # 학습 세트 200개, 예제 10개, noise standard deviation 0.3
DEGREES = (0, 1, 3, 9)


def h(x):                                        # 데이터를 만든 참 함수
    return np.sin(2 * np.pi * x)


def fit_predict(x, y, degree, x_new):
    theta = np.linalg.lstsq(np.vander(x, degree + 1), y)[0]
    return np.vander(x_new, degree + 1) @ theta


def measure(m, degree, x_test):
    """학습 세트 N_SETS개로 bias², variance, 직접 잰 test MSE 평균을 돌려준다."""
    x = np.linspace(0, 1, m)
    preds, mses = [], []
    for seed in range(N_SETS):
        rng = np.random.default_rng(seed)
        y = h(x) + rng.normal(0, NOISE, size=m)
        p = fit_predict(x, y, degree, x_test)
        y_test = h(x_test) + rng.normal(0, NOISE, size=len(x_test))   # 새 noise의 test 정답
        preds.append(p)
        mses.append(np.mean((p - y_test) ** 2))
    preds = np.array(preds)                      # shape (200, 1000): 학습 세트 × test 입력
    mean_pred = preds.mean(axis=0)               # 학습 세트에 대한 평균 예측
    bias2 = np.mean((mean_pred - h(x_test)) ** 2)
    var = np.mean(preds.var(axis=0))
    return bias2, var, np.mean(mses)


def main():
    x_test = np.random.default_rng(1000).uniform(0, 1, size=1000)   # test 입력(모든 학습 세트에 같다)
    print("차수    bias²  variance     noise      합계   test MSE(직접 잰 값)")
    for degree in DEGREES:
        bias2, var, mse = measure(M, degree, x_test)
        total = bias2 + var + NOISE ** 2
        print(f"{degree:4d} {bias2:8.4f} {var:9.4f} {NOISE ** 2:9.4f} {total:9.4f} {mse:10.4f}")
    bias2, var, _ = measure(100, 9, x_test)      # 같은 방식으로 예제만 100개로 늘린다
    print(f"예제 100개, 차수 9: bias² {bias2:.4f}, variance {var:.4f}")


if __name__ == "__main__":
    main()
