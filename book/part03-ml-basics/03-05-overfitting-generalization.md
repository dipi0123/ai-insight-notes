# 3.5 overfitting과 generalization

> **수준** L2 · **선수** [3.2 직접 만들기: NumPy로 linear regression과 gradient descent](03-02-build-linear-regression.md), [3.4 데이터 나누기: train·dev·test](03-04-data-splits.md) · **이 장의 질문** 학습 점수는 오르는데 평가 점수가 떨어지는 까닭은? 편향과 분산은 무엇인가?

## 한눈에

- generalization(일반화)은 학습에 쓰지 않은 새 입력에서도 잘 동작하는 능력이다. 학습이 직접 줄이는 것은 training error(학습 오차)이고, 바라는 것은 새 입력에서의 error인 generalization error(일반화 오차)가 작은 것이다. training set(학습 세트)으로 parameter(파라미터)를 골랐으므로 training error는 새 데이터의 error보다 낮게 나오기 쉽다.
- training error가 충분히 낮지 않으면 underfitting(과소적합), training error와 test error의 차이가 너무 크면 overfitting(과적합)이다. $\sin(2\pi x)$에 noise(잡음)를 더한 예제 10개에 polynomial(다항식)을 맞추면 차수 9는 train mean squared error(MSE, 평균 제곱 오차)가 0이었지만 test MSE는 seed(시드) 0~4 평균 0.479로, 차수 3의 0.128보다 컸다.
- parameter가 예제보다 많은 모델을 gradient descent(경사 하강법)로 오래 학습하면 train MSE는 계속 줄었지만, test MSE는 다섯 seed 모두 반복 20~40번에서 가장 낮았다가 다시 커졌다. 이 장의 질문이 말하는 현상이다.
- squared loss(제곱 손실)의 expectation(기댓값)은 bias(편향)² + variance(분산) + noise로 나뉜다. bias는 training set을 바꿔 가며 학습한 예측의 평균이 참 함수에서 벗어난 정도이고, variance는 training set에 따라 예측이 흔들리는 정도다. training set 200개로 재면 차수 0은 bias²가, 차수 9는 variance가 컸고, 차수 3에서 합이 가장 작았다.
- 차이를 줄이는 기본 방법은 데이터를 더 모으기, capacity(용량)를 줄이기, regularization(규제), 학습을 일찍 멈추기다. weight decay(가중치 감쇠)는 weight(가중치)가 커지지 않게 loss에 penalty를 더하는 regularization이고, 차수 9의 test MSE 평균을 0.479에서 0.124로 낮췄다.

## 1. generalization: 새 데이터에서의 성능

[3.4장 §1](03-04-data-splits.md#1-셋의-역할)에서 generalization error를 새 입력에서의 error의 expectation으로 정의하고, test set(테스트 세트)으로 어림한다고 했다. 이 장은 그 error가 왜 학습 데이터의 error와 달라지는지, 무엇이 그 차이를 키우고 줄이는지를 본다.

이전에 보지 못한 입력에서 잘 동작하는 능력을 generalization이라 한다 [@Goodfellow2016]. 학습할 때는 training set에서 error를 계산할 수 있고, 이것을 training error라 한다 [@Goodfellow2016]. training error를 줄이는 것까지는 optimization(최적화) 문제일 뿐이다 [@Goodfellow2016]. machine learning(머신러닝)은 여기에 더해 generalization error도 작기를 바란다 [@Goodfellow2016]. generalization error는 test error라고도 부른다 [@Goodfellow2016]. 이 장의 test MSE도 학습 데이터와 같은 방식으로 따로 만든 test 예제 1000개의 MSE다.

두 error는 왜 달라질까? 데이터가 [independent and identically distributed(i.i.d., 독립 동일 분포) 가정](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)을 따른다고 하자. parameter를 데이터를 보기 전에 정해 두면, training set error의 expectation과 test set error의 expectation은 정확히 같다 [@Goodfellow2016]. 두 집합이 같은 과정으로 뽑히기 때문이다 [@Goodfellow2016]. 실제 학습은 이렇지 않다. training set을 뽑고, 그 training error를 줄이도록 parameter를 고른 다음에 test set을 뽑는다 [@Goodfellow2016]. 이 과정에서는 test error의 expectation이 training error의 expectation보다 크거나 같다 [@Goodfellow2016].

까닭은 [3.4장 §2](03-04-data-splits.md#2-고르면-점수가-부풀려진다)와 같다. 그 절에서는 test 점수로 모델 20개 가운데 하나를 고르자 그 점수가 부풀려졌다. 학습은 training set의 점수로 parameter를 고르는 일이다. 고른 parameter는 training set에 우연히 들어 있는 특징까지 맞추고, 그 우연은 새 데이터로 옮겨 가지 않는다. [1.3장 §2.5](../part01-big-picture/01-03-model-lifecycle.md#25-평가-학습에-쓰지-않은-데이터로-잰다)에서 학습에 쓴 데이터로 재면 점수가 부풀려진다고 한 것이 이 현상이다.

> **핵심** training error는 parameter를 고르는 데 쓴 데이터의 점수라 새 데이터의 error보다 낮게 나오기 쉽다. 새 데이터의 성능은 학습에도 고르기에도 쓰지 않은 데이터로만 잴 수 있다.

## 2. underfitting과 overfitting

### 2.1 두 가지 실패

알고리즘이 잘 동작하는지는 두 가지로 정해진다 [@Goodfellow2016]. training error를 작게 만드는 것, 그리고 training error와 test error의 차이를 작게 만드는 것이다 [@Goodfellow2016]. 이 둘이 machine learning의 두 중심 문제인 underfitting과 overfitting에 대응한다 [@Goodfellow2016]. underfitting은 모델이 training set에서 충분히 낮은 error를 얻지 못할 때 일어난다 [@Goodfellow2016]. overfitting은 training error와 test error의 차이가 너무 클 때 일어난다 [@Goodfellow2016].

| | training error | training error와 test error의 차이 | 읽는 법 |
|---|---|---|---|
| underfitting | 크다 | 작을 수 있다 | 모델이 학습 데이터의 모양조차 따라가지 못한다 |
| overfitting | 작다 | 크다 | 학습 데이터에만 있는 특징까지 맞췄다 |
| 알맞다 | 작다 | 작다 | 바라는 상태 |

### 2.2 polynomial로 보기

Bishop의 교과서는 $\sin(2\pi x)$에 Gaussian distribution, 곧 normal distribution(정규 분포)을 따르는 noise를 더한 synthetic data(합성 데이터)로 이 현상을 보인다 [@Bishop2006]. synthetic data를 쓰면 데이터를 만든 과정을 정확히 알기 때문에 학습한 모델과 비교할 수 있다 [@Bishop2006]. Bishop의 training set은 $[0, 1]$에 고르게 놓은 점 10개다 [@Bishop2006]. 이 절도 같은 모양의 데이터를 만든다. 입력 $x$는 $[0, 1]$에 고르게 놓은 10개, 정답은 $y = \sin(2\pi x) + \epsilon$이고 noise $\epsilon$은 평균 0, standard deviation(표준편차) 0.3인 [normal distribution](../part02-math-and-tools/02-03-probability-statistics.md#3-자주-쓰는-distribution)에서 뽑는다. test 예제는 Bishop의 100개 대신 1000개를 $[0, 1]$에서 무작위로 뽑아 같은 식으로 만든다 [@Bishop2006].

모델은 차수 $d$의 polynomial이다.

$$\hat{y} = w_d x^d + \cdots + w_1 x + b$$

$w_1, \dots, w_d$는 weight, $b$는 bias parameter다. 입력 $x$ 하나에서 $x, x^2, \dots, x^d$를 feature(특징)로 만들어 넣은 linear regression(선형 회귀)과 같다. 예측이 $x$에는 곡선이지만 parameter에 대해서는 linear라서, [3.2장 §6](03-02-build-linear-regression.md#6-답-맞춰-보기-closed-form)의 `np.linalg.lstsq`로 train MSE를 가장 작게 하는 parameter를 바로 구할 수 있다. `np.vander(x, d + 1)`은 열이 $x^d, \dots, x, 1$인 matrix(행렬)를 만들고, 마지막 1의 열이 bias 자리다. 다음 블록은 차수 0·1·3·9를 seed 0의 데이터에 맞추고, 같은 일을 seed 0~4에서 반복해 test MSE를 평균 낸다.

```python
import numpy as np

h = lambda x: np.sin(2 * np.pi * x)                  # 데이터를 만든 참 함수

def run(seed, degree):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 10)                        # 학습 예제 10개, [0, 1]에 고르게
    y = h(x) + rng.normal(0, 0.3, size=10)           # noise standard deviation 0.3
    x_te = rng.uniform(0, 1, size=1000)              # test 예제 1000개
    y_te = h(x_te) + rng.normal(0, 0.3, size=1000)
    X = np.vander(x, degree + 1)                     # 열: x^degree, ..., x, 1
    theta = np.linalg.lstsq(X, y)[0]                 # train MSE를 가장 작게 하는 parameter
    return (np.mean((X @ theta - y) ** 2),
            np.mean((np.vander(x_te, degree + 1) @ theta - y_te) ** 2))

for degree in (0, 1, 3, 9):
    tr, te = run(0, degree)
    te5 = [run(s, degree)[1] for s in range(5)]
    print(f"차수 {degree}: seed 0 train {tr:.4f}, test {te:.4f} | seed 0~4 test 평균 {np.mean(te5):.3f}")
```

```text
차수 0: seed 0 train 0.4227, test 0.5984 | seed 0~4 test 평균 0.585
차수 1: seed 0 train 0.1872, test 0.3018 | seed 0~4 test 평균 0.310
차수 3: seed 0 train 0.0174, test 0.1270 | seed 0~4 test 평균 0.128
차수 9: seed 0 train 0.0000, test 0.1578 | seed 0~4 test 평균 0.479
```

출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. 차수 0과 1은 seed 0의 train MSE부터 0.4227, 0.1872로 크다. 수평선과 직선으로는 sin 모양을 따라갈 수 없으니 underfitting이다. 차수 3은 train MSE 0.0174, test MSE 0.1270으로 둘 다 작다. 차수 9는 train MSE가 0(출력한 자리까지)인데 test MSE는 차수 3보다 크다. seed 0에서는 0.1578로 차수 3과의 차이가 작았지만, 다섯 seed 평균은 0.479로 차수 3의 0.128보다 훨씬 컸다.

![polynomial 차수 0, 1, 3, 9를 같은 학습 예제 10개에 맞춘 곡선](../figures/03-05-poly-fits.svg)

그림: seed 0의 학습 예제 10개(회색 점)에 차수 0·1·3·9를 맞춘 곡선(파란 실선)과 데이터를 만든 참 함수 $\sin(2\pi x)$(회색 점선). 차수 9는 점을 모두 지나면서 점 사이에서 참 함수와 어긋난다.

Bishop의 실험도 같은 모습이다. 차수 0과 1은 $\sin(2\pi x)$를 잘 나타내지 못하고, 차수 3이 가장 잘 맞는다 [@Bishop2006]. 차수 9는 모든 점을 정확히 지나 training error가 0이지만 곡선이 크게 출렁이며, Bishop은 이것을 over-fitting이라 부른다 [@Bishop2006]. 차수 9 polynomial은 coefficient(계수), 곧 weight 9개와 bias를 합쳐 10개라 예제 10개에 정확히 맞출 수 있다 [@Bishop2006]. 정답에는 noise가 섞여 있으니, 점을 정확히 지나는 곡선은 noise까지 맞춘 곡선이다. 유연한 polynomial일수록 정답에 섞인 random noise에 맞춰진다 [@Bishop2006].

![차수에 따른 train MSE와 test MSE](../figures/03-05-degree-mse.svg)

그림: 차수 0~9의 train MSE(파랑)와 test MSE(주황), seed 0~4 평균. train MSE는 차수가 커질수록 줄어 차수 9에서 0이 된다. test MSE는 차수 3에서 0.128로 가장 낮고, 차수 9에서 0.479로 다시 커진다.

차수를 키우면 train MSE는 줄고, test MSE는 대체로 줄어 차수 3에서 가장 낮고 차수 8·9에서 크게 커진다. Goodfellow 등도 capacity를 키우면 training error는 줄지만 training error와 generalization error의 차이는 커지고, generalization error는 capacity에 대해 U자 곡선을 그리는 것을 전형적인 관계로 든다 [@Goodfellow2016].

### 2.3 capacity

capacity를 바꾸면 모델이 overfitting하기 쉬운지 underfitting하기 쉬운지를 조절할 수 있다 [@Goodfellow2016]. 엄밀하지 않게 말하면 모델의 capacity는 다양한 함수를 맞추는 능력이다 [@Goodfellow2016]. capacity가 낮은 모델은 training set을 맞추기 어렵고, capacity가 높은 모델은 test set에 도움이 안 되는 training set의 성질까지 외워 overfitting할 수 있다 [@Goodfellow2016].

capacity를 조절하는 한 방법은 [hypothesis space(가설 공간)](03-01-model-loss-optimization.md#1-학습이-바꾸는-것-parameter), 곧 학습 알고리즘이 답으로 고를 수 있는 함수의 집합을 정하는 것이다 [@Goodfellow2016]. linear regression의 hypothesis space에 polynomial을 넣으면 capacity가 커진다 [@Goodfellow2016]. 차수 3의 hypothesis space는 차수 1의 hypothesis space를 포함한다. $x^2$과 $x^3$의 coefficient를 0으로 두면 직선이 되기 때문이다. 그래서 같은 데이터에서 train MSE를 가장 작게 하면 차수가 높은 쪽의 train MSE가 같거나 더 작다. 위 출력에서 train MSE가 차수와 함께 준 까닭이다.

알고리즘은 대개 capacity가 task(과제)의 실제 복잡도와 주어진 training data의 양에 맞을 때 가장 잘 동작한다 [@Goodfellow2016]. 필요보다 capacity가 높으면 overfitting할 수 있다 [@Goodfellow2016]. 모델의 틀이 정하는 함수족의 capacity를 representational capacity라 하고, optimization이 완전하지 않아서 실제로 학습이 닿는 effective capacity는 그보다 작을 수 있다 [@Goodfellow2016]. §3과 §5에서 보듯 같은 틀이라도 학습을 얼마나 오래 하는지, penalty를 더하는지에 따라 실제로 맞추는 함수가 달라진다.

차수는 capacity를 정하는 hyperparameter(하이퍼파라미터)라, [3.1장 §4.2](03-01-model-loss-optimization.md#42-왜-학습-데이터로-고르지-않나)에서 본 대로 training set으로 고르면 언제나 가장 큰 capacity를 골라 overfitting한다 [@Goodfellow2016]. 위 블록은 원리를 보이려고 test 예제로 차수를 비교했지만, 실제로 차수를 고를 때는 [3.4장](03-04-data-splits.md#1-셋의-역할)대로 validation set(검증 세트)이나 cross-validation(교차 검증)을 쓴다.

### 2.4 데이터를 늘리면

데이터 양도 overfitting을 좌우한다. Goodfellow 등은 training 예제 수가 늘 때 generalization error의 expectation은 결코 늘지 않는다고 쓴다 [@Goodfellow2016]. neural network(신경망)의 어떤 설정에서는 데이터를 늘리자 오히려 나빠진 경우도 보고되었다(§6). capacity가 알맞아도 training error와 generalization error의 차이가 클 수 있고, 이때는 training 예제를 더 모아 차이를 줄일 수 있다 [@Goodfellow2016]. Bishop의 실험에서도 같은 차수 9라도 데이터를 15개에서 100개로 늘리면 over-fitting 문제가 줄어든다 [@Bishop2006]. 다음 블록은 차수 9를 그대로 두고 학습 예제만 10개, 15개, 100개로 바꿔 seed 0~4로 돌린다.

```python
import numpy as np

h = lambda x: np.sin(2 * np.pi * x)

def run(seed, m):                                    # 차수 9 polynomial, 학습 예제 m개
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, m)
    y = h(x) + rng.normal(0, 0.3, size=m)
    x_te = rng.uniform(0, 1, size=1000)
    y_te = h(x_te) + rng.normal(0, 0.3, size=1000)
    X = np.vander(x, 10)
    theta = np.linalg.lstsq(X, y)[0]
    return (np.mean((X @ theta - y) ** 2),
            np.mean((np.vander(x_te, 10) @ theta - y_te) ** 2))

for m in (10, 15, 100):
    r = np.array([run(s, m) for s in range(5)])      # seed 0~4
    print(f"예제 {m:3d}개: train 평균 {r[:, 0].mean():.4f}, test 평균 {r[:, 1].mean():.4f}, test 최대 {r[:, 1].max():.4f}")
```

```text
예제  10개: train 평균 0.0000, test 평균 0.4790, test 최대 0.8771
예제  15개: train 평균 0.0324, test 평균 0.1505, test 최대 0.1775
예제 100개: train 평균 0.0802, test 평균 0.0936, test 최대 0.1015
```

예제가 늘자 train MSE는 0에서 0.0324, 0.0802로 커졌고 test MSE는 0.4790에서 0.1505, 0.0936으로 줄었다. 둘의 차이는 0.479, 0.118, 0.013으로 줄었다. coefficient 10개로 예제 100개를 모두 지날 수는 없으니, 학습이 noise 하나하나 대신 여러 예제가 함께 가리키는 모양을 맞추게 된다. 예제 100개의 test MSE 0.0936은 noise의 variance $0.3^2 = 0.09$에 가깝다. 참 함수 $\sin(2\pi x)$로 예측해도 test MSE의 expectation은 noise 때문에 0.09이고, 이것보다 낮출 수는 없다(§4).

> **핵심** underfitting은 training error가 큰 것, overfitting은 training error와 test error의 차이가 큰 것이다. capacity를 키우면 training error는 줄지만 차이는 커질 수 있고, 데이터를 늘리면 같은 capacity에서도 차이가 준다.

## 3. 학습이 진행될수록 벌어지는 차이

§2는 차수를 바꾸며 다 학습한 모델을 비교했다. 이 장의 질문은 학습을 하는 동안의 일이다. 반복할수록 학습 데이터의 점수는 좋아지는데 평가 점수는 나빠지는 현상이다. 이것을 보려면 gradient descent로 조금씩 학습하면서 반복마다 train MSE와 test MSE를 재야 한다.

### 3.1 basis function

polynomial 대신 다른 feature를 쓴다. 그 feature로 아래의 Gaussian 함수를 쓰는 것은 이 장이 고른 실험 설정이다. Bishop의 교과서는 입력에 고정된 함수 $\phi_j$들을 씌우고 그 값에 weight를 곱해 더하는 모델을 다룬다 [@Bishop2006].

$$\hat{y} = \sum_{j} w_j \phi_j(x) + b$$

$\phi_j$를 basis function(기저 함수)이라 한다. $\phi_j$가 nonlinear(비선형)여도 이 모델은 $\mathbf{w}$에 대해 linear라서 linear model(선형 모델)이라 부른다 [@Bishop2006]. §2의 polynomial은 $\phi_j(x) = x^j$인 경우다. polynomial basis는 입력 전체에 걸친 함수라서 한 영역의 변화가 다른 모든 영역에 영향을 준다 [@Bishop2006]. 반면 Gaussian basis function은 중심 근처에서만 큰 값을 낸다.

$$\phi_j(x) = \exp\!\left(-\frac{(x - \mu_j)^2}{2s^2}\right)$$

$\mu_j$는 basis function의 위치, $s$는 폭을 정한다 [@Bishop2006]. $\mu_j$에서 1이고 멀어질수록 0에 가까워지는 종 모양이다. normal distribution의 [probability density function(확률 밀도 함수)](../part02-math-and-tools/02-03-probability-statistics.md#23-continuous-probability-density-function)과 모양이 같지만 확률로 해석할 필요는 없고, weight $w_j$가 곱해지므로 그 앞에 곱하는 상수도 중요하지 않다 [@Bishop2006].

### 3.2 실험

설정은 다음과 같다. 학습 예제는 $[0, 1]$에서 무작위로 뽑은 15개이고, 정답은 §2와 같은 $\sin(2\pi x)$ + noise(standard deviation 0.3)다. basis function은 중심 $\mu_j$를 $[0, 1]$에 고르게 놓은 40개이고 폭은 $s = 0.05$다. bias까지 parameter가 41개로, 학습 예제 15개보다 많다. Goodfellow 등은 parameter가 예제보다 많은 차수 9 polynomial 예에서, 학습 점을 정확히 지나는 함수가 무수히 많아 그 가운데 잘 generalize하는 해를 고를 가능성이 낮다고 설명한다 [@Goodfellow2016]. §2의 차수 9는 parameter와 예제가 10개로 같았지만, 이 실험은 Goodfellow 등의 예처럼 parameter가 예제보다 많다. 학습은 [3.2장](03-02-build-linear-regression.md#5-학습-루프)과 같은 gradient descent이고 parameter는 0에서 시작한다. learning rate(학습률)는 [3.2장 「바꿔 보기」](03-02-build-linear-regression.md#바꿔-보기) 1의 발산 경계 $2/\lambda_{\max}$의 절반, 곧 $1/\lambda_{\max}$다. $\lambda_{\max}$는 loss의 curvature(곡률)를 담은 Hessian(헤세 행렬)의 가장 큰 eigenvalue(고윳값)다. 이 장의 MSE에서 Hessian은 다음과 같다.

$$\frac{2}{m}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$$

$m$은 학습 예제 수(여기서 15)이고, $\tilde{\mathbf{X}}$는 basis function 값 40열에 1의 열을 붙인 matrix다. 반복 1~10000에서 로그 간격으로 38개 지점을 골라 train MSE와 test MSE(1000개)를 기록한다. 코드는 [`learning_curve.py`](../code/part03/03-05-overfitting-generalization/learning_curve.py)에 있다.

```text
seed  learning rate  test 최저(반복)    반복 10^4의 train  test
   0         0.2780  0.1698(   32)    0.0070             1.0903
   1         0.2907  0.1828(   20)    0.0052             0.8646
   2         0.2846  0.1277(   20)    0.0014             0.2973
   3         0.2726  0.1215(   40)    0.0042             1.6664
   4         0.2821  0.1226(   40)    0.0191             0.9797
```

![반복에 따른 train MSE와 test MSE](../figures/03-05-iteration-mse.svg)

그림: seed 0~4의 train MSE(파랑)와 test MSE(주황). 가로축과 세로축 모두 로그 눈금이다. 주황 점은 seed마다 test MSE가 가장 낮은 반복이다.

다섯 seed 모두 train MSE는 기록한 모든 구간에서 줄었다(스크립트가 확인한다). test MSE는 반복 20~40번까지 줄어 가장 낮아진 뒤, 그다음부터는 기록한 모든 구간에서 커졌다. 반복 10000번의 test MSE는 가장 낮았을 때의 2.33~13.72배였다. 학습을 더 할수록 학습 데이터의 점수는 좋아지고 평가 점수는 나빠졌다.

train MSE가 어디까지 내려갔는지 보면 무엇을 맞췄는지 알 수 있다. 참 함수 $\sin(2\pi x)$로 정확히 예측해도 정답에 noise가 있으니 MSE의 expectation은 $0.3^2 = 0.09$다. 반복 10000번의 train MSE는 0.0014~0.0191로 이보다 훨씬 낮다. 참 함수보다 학습 데이터를 더 잘 맞췄다는 것은 15개에 섞인 noise까지 맞췄다는 뜻이고, 그 noise는 test 예제에는 없다. 곡선 모양으로 보면, 처음 몇십 번은 sin 모양을 맞추는 효과가 커서 test MSE도 함께 줄고, 그 뒤로는 noise를 맞추는 효과가 커져 test MSE가 커진다.

### 3.3 learning curve와 멈추는 시점

Goodfellow 등은 objective function(목적 함수)을 시간에 따라 그린 곡선을 learning curve(학습 곡선)라 부른다 [@Goodfellow2016]. 이 책은 위 그림처럼 반복에 따라 train과 test의 지표를 함께 그린 곡선도 learning curve라 부른다. 곡선의 여러 모양을 읽는 법은 [4.9장 §2](../part04-deep-learning/04-09-learning-curves.md#2-모양별로-읽기)에서 본다.

위 결과대로라면 test MSE가 가장 낮은 반복에서 멈추면 된다. 실제 학습 알고리즘도 보통 local minimum(지역 최솟값)에서 멈추지 않고, validation set에서 잰 loss로 정한 early stopping(조기 종료) 기준에 따라 멈춘다 [@Goodfellow2016]. 이 기준은 overfitting이 시작될 때 멈추도록 설계한다 [@Goodfellow2016]. 이 절은 원리를 보이려고 test MSE로 곡선을 그렸지만, 멈출 반복을 test MSE로 고르면 [3.4장 §2](03-04-data-splits.md#2-고르면-점수가-부풀려진다)처럼 test set이 고르기에 쓰인다. 멈출 시점은 validation set으로 고르고, 그 절차는 [4.10장 §3.1](../part04-deep-learning/04-10-checkpoints-selection.md#31-절차)에서 본다.

> **주의** 「오래 학습할수록 test error가 커진다」는 이 실험의 설정(parameter 41개, 예제 15개, noise standard deviation 0.3)에서 관찰한 것이다. 반복 횟수도 capacity처럼 결과를 바꾸는 hyperparameter이지만, 큰 neural network에서는 더 오래 학습하자 test error가 다시 줄어든 경우도 보고되었다(§6).

## 4. bias와 variance

overfitting한 모델은 training set이 바뀌면 크게 달라진다. 차수 9의 test MSE가 seed에 따라 0.1578(seed 0)에서 0.8771까지 흔들린 것이 그 예다. bias와 variance는 이 흔들림과 빗나감을 나눠 재는 통계 개념이고, generalization, underfitting, overfitting을 형식적으로 나타내는 데 쓰인다 [@Goodfellow2016].

### 4.1 estimator의 bias와 variance

데이터 $m$개에서 계산해 모르는 값 $\theta$를 어림한 값을 $\hat{\theta}_m$이라 하자. [3.2장](03-02-build-linear-regression.md#6-답-맞춰-보기-closed-form)의 closed-form solution(닫힌 형태의 해) $w$가 참값 3을 어림한 값이었던 것처럼, 이런 $\hat{\theta}_m$을 estimator(추정량)라 한다. 데이터가 random이니 $\hat{\theta}_m$도 random variable(확률 변수)이다. estimator의 bias는 다음과 같다 [@Goodfellow2016].

$$\mathrm{bias}(\hat{\theta}_m) = \mathbb{E}[\hat{\theta}_m] - \theta$$

expectation은 데이터에 대해 취한다 [@Goodfellow2016]. 같은 과정으로 데이터를 끝없이 다시 뽑아 어림했을 때 그 평균이 참값에서 얼마나 떨어지는지다. estimator의 variance는 $\mathrm{Var}(\hat{\theta}_m)$이고, 여기서 random variable은 training set이다 [@Goodfellow2016]. 데이터를 만드는 과정에서 dataset(데이터셋)을 independent(독립)하게 다시 뽑을 때 어림값이 얼마나 달라질지를 나타낸다 [@Goodfellow2016]. variance의 정의 자체는 [2.3장 §4.2](../part02-math-and-tools/02-03-probability-statistics.md#42-variance와-standard-deviation-얼마나-퍼지나)와 같다. 무엇이 흔들리는지가 다를 뿐이다. [3.2장 「바꿔 보기」](03-02-build-linear-regression.md#바꿔-보기) 4에서 seed마다 closed-form 해가 흔들리는 것을 보았다면, 그 흔들림의 크기가 variance다.

두 값은 estimator의 MSE에 함께 들어 있다 [@Goodfellow2016].

$$\mathbb{E}\big[(\hat{\theta}_m - \theta)^2\big] = \mathrm{bias}(\hat{\theta}_m)^2 + \mathrm{Var}(\hat{\theta}_m)$$

### 4.2 예측의 bias와 variance

같은 생각을 예측 함수에 쓴다. 데이터가 참 함수 $h$와 noise $\epsilon$으로 $y = h(x) + \epsilon$처럼 만들어진다고 보고 $h$를 모델 $\hat{f}$로 어림하면, $\hat{f}$는 함수를 어림한 estimator다 [@Goodfellow2016]. polynomial regression(다항 회귀)도 이렇게 볼 수 있다 [@Goodfellow2016].

Bishop은 bias와 variance를 사고 실험으로 정의한다. 같은 distribution(분포)에서 independent하게 뽑은 크기 $m$의 dataset이 아주 많다고 하자 [@Bishop2006]. dataset $\mathcal{D}$마다 학습한 예측 함수 $\hat{f}(x; \mathcal{D})$는 dataset에 따라 달라진다. 알고리즘은 dataset마다 학습한 $\hat{f}$의 squared loss를 이 dataset들에 대해 평균 내어 평가한다 [@Bishop2006]. 이 장에서 $h(x)$는 $\sin(2\pi x)$다. noise $\epsilon$의 variance를 $\sigma^2$, training set들에 대한 평균 예측을 $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}(x; \mathcal{D})]$라 하자. 입력 $x$ 하나에서 squared loss의 expectation은 세 항으로 나뉜다 [@Bishop2006].

$$\mathbb{E}\big[(\hat{f}(x; \mathcal{D}) - y)^2\big] = \big(\bar{f}(x) - h(x)\big)^2 + \mathbb{E}_{\mathcal{D}}\Big[\big(\hat{f}(x; \mathcal{D}) - \bar{f}(x)\big)^2\Big] + \sigma^2$$

왼쪽의 expectation은 training set $\mathcal{D}$와 새 정답의 noise에 대해 취한다. 오른쪽 첫 항이 bias², 둘째 항이 variance, 셋째 항이 noise다. Bishop은 이것을 expected loss = (bias)² + variance + noise로 정리하고, 입력 $x$에 대해서도 평균 낸 값으로 쓴다 [@Bishop2006].

이 분해는 두 번 전개해 유도한다. 먼저 $y = h(x) + \epsilon$을 넣고 전개한다.

$$(\hat{f} - y)^2 = (\hat{f} - h)^2 - 2(\hat{f} - h)\epsilon + \epsilon^2$$

새 정답의 noise $\epsilon$은 training set과 independent이고 평균이 0이라 가운데 항의 expectation이 0이 되고, $\epsilon^2$의 expectation이 $\sigma^2$로 남는다. 다음으로 $\hat{f} - h = (\hat{f} - \bar{f}) + (\bar{f} - h)$로 나눠 제곱하면, cross term(교차항) $2(\bar{f} - h)\,\mathbb{E}_{\mathcal{D}}[\hat{f} - \bar{f}]$는 $\bar{f}$가 $\hat{f}$의 평균이므로 0이다. 남은 $\mathbb{E}_{\mathcal{D}}[(\hat{f} - \bar{f})^2]$가 variance, $(\bar{f} - h)^2$이 bias²다. Bishop도 squared loss의 expectation을 두 항으로 쓴 식에서 출발해 이 분해를 유도한다 [@Bishop2006].

세 항의 뜻은 다음과 같다. squared bias는 모든 dataset에 대한 평균 예측이 참 함수에서 벗어난 정도다 [@Bishop2006]. variance는 dataset마다의 해가 그 평균 둘레에서 흔들리는 정도, 곧 예측이 어느 dataset을 받았는지에 얼마나 민감한지를 잰다 [@Bishop2006]. noise는 데이터에 원래 섞인 noise에서 오며, 모델이 무엇이든 expected loss를 그보다 낮출 수 없는 최솟값이다 [@Bishop2006].

### 4.3 training set 200개로 재기

사고 실험을 그대로 돌린다. [`bias_variance.py`](../code/part03/03-05-overfitting-generalization/bias_variance.py)는 §2와 같은 training set(입력 10개, noise standard deviation 0.3)을 seed 0~199로 200개 만든다. training set마다 차수 0·1·3·9를 맞추고, 같은 test 입력 1000개에서 예측한다. 200개 예측의 평균이 $\bar{f}(x)$이고, 그 평균과 참 함수의 차이 제곱이 bias², 200개 예측의 variance가 variance다. 둘 다 test 입력 1000개에 대해 평균 낸다. 마지막 열은 training set마다 새 noise로 만든 test 정답과의 MSE를 200개에 대해 평균 낸 값이다.

```text
차수    bias²  variance     noise      합계   test MSE(직접 잰 값)
   0   0.4983    0.0096    0.0900    0.5980     0.5959
   1   0.2244    0.0168    0.0900    0.3312     0.3299
   3   0.0061    0.0303    0.0900    0.1264     0.1260
   9   0.0031    0.5591    0.0900    0.6523     0.6508
예제 100개, 차수 9: bias² 0.0001, variance 0.0081
```

세 항의 합과 직접 잰 test MSE의 차이는 0.0021 이하다. 분해가 숫자로도 맞는다. 차수를 키우면 bias²는 0.4983에서 0.0031로 줄고, variance는 0.0096에서 0.5591로 커진다. 차수 0의 test MSE는 거의 bias²에서 오고, 차수 9의 test MSE는 거의 variance에서 온다. 차수 9는 평균 예측이 참 함수에 가까운데도(bias² 0.0031) training set 하나로 학습한 곡선은 크게 빗나간다. 합이 가장 작은 것은 차수 3이다.

이것이 bias-variance tradeoff(편향-분산 트레이드오프)다. 아주 유연한 모델은 bias가 낮고 variance가 높으며, 경직된 모델은 bias가 높고 variance가 낮다 [@Bishop2006]. Goodfellow 등도 generalization error를 MSE로 잴 때 capacity를 키우면 variance는 커지고 bias는 작아지는 경향이 있어 또 하나의 U자 곡선이 생긴다고 정리한다 [@Goodfellow2016]. §2의 underfitting은 bias가 큰 상태, overfitting은 variance가 큰 상태로 읽을 수 있다. 출력의 마지막 줄은 같은 방식으로 학습 예제만 100개로 늘린 차수 9다. 예제 10개에서 0.5591이던 variance가 0.0081로 줄었고, bias²도 0.0001로 작다.

§2의 차수 9 test MSE 0.479는 seed 다섯 개의 평균이고, 이 표의 0.6508은 training set 200개의 평균이다. 차수 9는 seed에 따라 test MSE가 0.1578에서 0.8771까지 흔들리므로, 다섯 개 평균과 200개 평균이 이만큼 다를 수 있다. 그래서 variance 0.5591이 0.479보다 커도 분해와 어긋나지 않는다. 같은 기준으로 비교하려면 이 표의 값끼리 비교한다.

이 측정은 synthetic data라서 할 수 있었다. 분해는 여러 dataset에 대한 평균에 기반하는데, 실제로는 관측한 dataset이 하나뿐이라 실용적 가치가 제한된다 [@Bishop2006]. 참 함수 $h(x)$도 모른다. 실무에서 bias-variance tradeoff를 다루는 가장 흔한 방법은 [cross-validation](03-04-data-splits.md#5-데이터가-적을-때-cross-validation)이다 [@Goodfellow2016]. capacity를 바꿔 가며 validation 점수를 보고, 점수가 가장 좋은 곳을 고른다.

> **표준과 관례** bias-variance 분해는 두 꼴로 쓰인다. Goodfellow 등은 parameter estimator의 MSE를 bias² + variance로 나눈다 [@Goodfellow2016]. Bishop은 예측의 squared loss의 expectation을 bias² + variance + noise로 나누고, noise 항은 정답 자체의 흔들림이다 [@Bishop2006]. 두 식 모두 squared loss에서 유도한 것이다. classification(분류)의 loss처럼 다른 loss에서 bias와 variance를 말하는 글을 읽을 때는 이 식을 그대로 옮기지 말고, 그 글이 두 말을 어떻게 정의했는지 확인한다.

## 5. 차이를 줄이는 방법

### 5.1 네 가지 방법

| 방법 | 무엇을 바꾸나 | 이 장의 결과(test MSE, seed 0~4 평균) | 자세히 |
|---|---|---|---|
| 데이터를 더 모은다 | 학습 예제 수 | 차수 9: 예제 10개 0.479 → 100개 0.094 | 데이터와 모델 크기의 관계는 12.5장 |
| capacity를 줄인다 | 차수, basis function 수, decision tree(결정 트리)의 깊이 | 예제 10개: 차수 9 0.479 → 차수 3 0.128 | tree 깊이는 [3.9장 §4.4](03-09-classical-ml.md#44-깊이는-hyperparameter다) |
| penalty를 더하는 regularization | loss에 penalty를 더한다(weight decay) | 차수 9: $\lambda = 0$ 0.479 → $\lambda = 10^{-5}$ 0.124 | 기법은 [4.6장](../part04-deep-learning/04-06-regularization-normalization.md) |
| 학습을 일찍 멈춘다 | 반복 횟수 | §3: test MSE가 반복 20~40번에서 가장 낮다 | early stopping 절차는 [4.10장 §3](../part04-deep-learning/04-10-checkpoints-selection.md#3-early-stopping) |

앞의 두 줄은 §2에서, 마지막 줄은 §3에서 보았다. 이 절은 penalty를 더하는 regularization을 본다. §5.2의 넓은 정의로는 학습을 일찍 멈추는 것도 regularization이다(§6).

### 5.2 regularization과 weight decay

regularization은 training error가 아니라 generalization error를 줄이려는 의도로 학습 알고리즘에 가하는 모든 수정이다 [@Goodfellow2016]. cost function에 regularizer라는 penalty를 더해 모델을 regularize할 수 있다 [@Goodfellow2016]. weight decay를 쓴 linear regression은 training MSE에 weight 제곱합의 $\lambda$배를 더한 값을 최소로 한다 [@Goodfellow2016].

$$J(\boldsymbol{\theta}) = \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}^{(i)} - y^{(i)}\big)^2 + \lambda \lVert\mathbf{w}\rVert^2$$

첫 항은 [3.1장](03-01-model-loss-optimization.md#22-예제-하나의-loss와-평균-j)의 평균 loss $J$이고, $\lVert\mathbf{w}\rVert^2 = \mathbf{w}^\top\mathbf{w}$는 weight 제곱의 합이다. weight decay의 regularizer는 $\mathbf{w}^\top\mathbf{w}$다 [@Goodfellow2016]. $\lambda$는 학습 전에 정하는 값이다 [@Goodfellow2016]. $\lambda = 0$이면 penalty가 없고, $\lambda$가 클수록 weight가 작아지게 강제한다 [@Goodfellow2016]. Bishop도 coefficient가 커지지 않게 error function에 penalty 항을 더하는 것을 regularization이라 부르고, 가장 단순한 형태로 coefficient 제곱합을 든다 [@Bishop2006]. 이런 제곱 regularizer를 통계에서는 ridge regression, neural network에서는 weight decay라 부른다 [@Bishop2006].

bias $b$는 penalty에서 뺐다. bias까지 penalty에 넣으면 결과가 정답 $y$의 원점을 어디로 잡느냐에 따라 달라지므로, bias $b$는 흔히 regularizer에서 빼거나 bias에만 쓰는 $\lambda$를 따로 둔다 [@Bishop2006]. 이 장의 코드도 bias 자리를 penalty에서 뺀다.

이 $J$도 $\boldsymbol{\theta}$의 이차식이라 closed-form solution이 있다 [@Bishop2006]. bias 열을 붙인 $\tilde{\mathbf{X}}$를 쓰고, bias 자리만 0이고 나머지 대각 원소가 1인 대각 matrix를 $\mathbf{D}$라 하면 penalty는 $\lambda\boldsymbol{\theta}^\top\mathbf{D}\boldsymbol{\theta}$다. $J$의 gradient(기울기)는 다음과 같다.

$$\nabla_{\boldsymbol{\theta}} J = \frac{2}{m}\tilde{\mathbf{X}}^\top(\tilde{\mathbf{X}}\boldsymbol{\theta} - \mathbf{y}) + 2\lambda\mathbf{D}\boldsymbol{\theta}$$

이것을 0으로 놓고 양변에 $\frac{m}{2}$를 곱해 정리하면 다음 식이 나온다.

$$\big(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} + m\lambda\mathbf{D}\big)\,\boldsymbol{\theta} = \tilde{\mathbf{X}}^\top\mathbf{y}$$

$\lambda = 0$이면 3.2장의 normal equations(정규 방정식)다. Bishop의 식은 오차의 평균 대신 합의 절반에 $\frac{\lambda}{2}\lVert\mathbf{w}\rVert^2$을 더하므로 [@Bishop2006], 같은 $\lambda$라도 두 책의 값을 그대로 비교할 수는 없다. 다음 블록은 §2의 차수 9 데이터에 $\lambda$ 세 값을 써서 seed 0~4로 돌린다.

```python
import numpy as np

h = lambda x: np.sin(2 * np.pi * x)
D = np.diag([1.0] * 9 + [0.0])                       # 차수 9. bias(마지막 coefficient)는 penalty에서 뺀다

def run(seed, lam):                                  # 데이터는 §2.2 블록의 차수 9와 같다
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 10)
    y = h(x) + rng.normal(0, 0.3, size=10)
    x_te = rng.uniform(0, 1, size=1000)
    y_te = h(x_te) + rng.normal(0, 0.3, size=1000)
    X = np.vander(x, 10)
    # J = (1/m) Σ (오차)² + λ‖w‖²의 gradient가 0인 점: (XᵀX + mλD) θ = Xᵀy
    theta = np.linalg.lstsq(X.T @ X + 10 * lam * D, X.T @ y)[0]
    return (np.mean((X @ theta - y) ** 2),
            np.mean((np.vander(x_te, 10) @ theta - y_te) ** 2), np.abs(theta[:9]).max())

for lam in (0.0, 1e-5, 1.0):
    r = np.array([run(s, lam) for s in range(5)])    # seed 0~4
    print(f"λ = {lam:g}: train 평균 {r[:, 0].mean():.4f}, test 평균 {r[:, 1].mean():.4f}, |w| 최대 {r[:, 2].max():.4g}")
```

```text
λ = 0: train 평균 0.0000, test 평균 0.4792, |w| 최대 7.665e+05
λ = 1e-05: train 평균 0.0538, test 평균 0.1242, |w| 최대 29.13
λ = 1: train 평균 0.4549, test 평균 0.4957, |w| 최대 0.1139
```

$\lambda = 0$은 §2의 차수 9와 같은 문제다. test MSE 평균이 0.4790이 아니라 0.4792로 조금 다른 것은 normal equations를 거쳐 풀면서 생긴 수치 오차다. weight의 절댓값이 최대 $7.665 \times 10^5$까지 커졌다. Bishop도 차수가 커질수록 coefficient의 크기가 대체로 커지고, 차수 9에서는 크기가 큰 양수와 음수 coefficient로 데이터에 맞춰진다고 보고한다 [@Bishop2006]. $\lambda = 10^{-5}$이면 weight가 최대 29.13으로 줄고, train MSE는 0.0538로 커졌지만 test MSE는 0.1242로 차수 3(0.128)과 비슷해졌다. $\lambda = 1$이면 weight가 최대 0.1139로 작아진다. 예측은 아직 상수가 아니지만 곡선이 $\sin(2\pi x)$의 모양을 따라가지 못해, train MSE와 test MSE가 모두 크다. 이번에는 underfitting이다.

Goodfellow 등의 그림도 같다. 차수 9에 $\lambda$가 아주 크면 상수 함수만 남아 underfitting하고, 중간 $\lambda$는 올바른 모양을 되찾고, $\lambda$가 0에 가까우면 크게 overfitting한다 [@Goodfellow2016]. Bishop의 차수 9 실험에서도 적당한 $\lambda$는 over-fitting을 억제하고, $\lambda$가 너무 크면 다시 나쁘게 맞는다 [@Bishop2006]. weight decay는 parameter의 개수를 바꾸지 않는다. coefficient 10개는 그대로이고, 큰 weight를 비싸게 만들어 실제로 맞추는 함수를 매끄러운 쪽으로 좁힌다.

### 5.3 $\lambda$는 어떻게 고르나

$\lambda$도 차수처럼 hyperparameter다 [@Goodfellow2016]. 학습 데이터로는 고를 수 없다. weight와 $\lambda$를 함께 regularized error가 가장 작게 고르면 $\lambda = 0$인, regularization이 없는 해가 나온다 [@Bishop2006]. 위 출력에서도 train MSE는 $\lambda = 0$일 때 가장 작다. 그래서 $\lambda$는 validation set이나 cross-validation으로 고른다.

어느 regularization이 가장 좋은지도 정해져 있지 않다. 가장 좋은 machine learning 알고리즘이 없듯이 가장 좋은 regularization도 없고, task에 맞는 형태를 골라야 한다 [@Goodfellow2016]. dropout, data augmentation(데이터 증강) 같은 다른 regularization 기법과 neural network에서의 weight decay는 [4.6장](../part04-deep-learning/04-06-regularization-normalization.md)에서 본다.

> **핵심** regularization은 training error를 조금 내주고 generalization error를 줄이려는 수정이다. weight decay는 weight 제곱합에 $\lambda$를 곱해 loss에 더하고, $\lambda$는 validation set으로 고른다.

## 6. (심화) 큰 neural network는 왜 일반화하나

§2~§5의 그림은 capacity가 커지면 variance가 커져 결국 test error가 나빠진다는 것이었다. 큰 neural network에서는 이 그림만으로 설명되지 않는 관찰이 있다.

Zhang 등은 image classification(이미지 분류)의 convolutional neural network(CNN, 합성곱 신경망)를 stochastic gradient descent(SGD, 확률적 경사 하강법) 계열 방법으로 학습하면 학습 데이터에 무작위로 붙인 label(라벨)도 쉽게 맞춘다는 것을 보였다 [@Zhang2017]. SGD는 데이터 일부로 gradient를 구하는 gradient descent이고, [4.5장 §1](../part04-deep-learning/04-05-optimizers-learning-rate.md#1-sgd-일부로-구한-gradient)에서 본다. label을 완전히 무작위로 바꿔도 training error가 0에 이르렀고, test error는 무작위로 찍는 것보다 낫지 않았다 [@Zhang2017]. 모델, 크기, hyperparameter, optimizer(옵티마이저)를 바꾸지 않고 label만 무작위로 바꿔도 test error와 training error의 차이를 크게 키울 수 있었다는 뜻이다 [@Zhang2017]. 이미지를 Gaussian noise로 바꾼 입력도 training error 0으로 맞췄다 [@Zhang2017]. neural network의 effective capacity가 dataset 전체를 외우기에 충분하다는 것이다 [@Zhang2017].

이 network들은 논문 당시(2017) 진짜 label로 학습하는 image classification에서 state-of-the-art였던 모델이다 [@Zhang2017]. 같은 모델과 학습 절차가 진짜 label에서는 쓸 만한 classifier(분류기)를 만들고 무작위 label은 외우기만 하니, 모델과 학습 절차만 보는 capacity 척도로는 두 경우를 가를 수 없다. 저자들은 이 관찰이 VC dimension, Rademacher complexity, uniform stability 같은 기존 이론으로 큰 neural network의 generalization을 설명할 수 없음을 보인다고 해석한다 [@Zhang2017]. weight decay, dropout, data augmentation 같은 explicit regularization은 generalization을 개선할 수 있지만, training error와 test error의 차이를 줄이는 데 필요하지도 그것만으로 충분하지도 않았다 [@Zhang2017]. regularization은 early stopping처럼 implicit일 수도 있다 [@Zhang2017].

Belkin 등은 capacity를 더 키우면 U자 곡선 너머에서 일이 달라진다고 보고한다. machine learning 실무에서는 neural network 같은 아주 풍부한 모델을 학습 데이터에 정확히 맞도록(interpolate) 학습하는데, 고전적으로는 overfitting으로 볼 이런 모델이 test data에서 높은 accuracy(정확도)를 낸다 [@Belkin2018]. 이 논문은 함수를 지정하는 데 필요한 parameter 수를 capacity로 본다 [@Belkin2018]. capacity가 학습 데이터를 정확히 맞추는 지점(interpolation threshold)보다 작을 때는 고전적인 U자 곡선이 나온다 [@Belkin2018]. 그 지점의 모델은 대개 risk(위험)가 높지만, capacity를 더 늘리면 risk가 다시 줄어 U자 곡선의 가장 좋은 지점보다 흔히 낮아진다 [@Belkin2018]. 저자들은 이 곡선을 double descent(이중 하강)라 부르고, 교과서의 U자 bias-variance 곡선을 그 안에 포함한다 [@Belkin2018]. 저자들이 드는 메커니즘의 하나는 더 큰 함수족에서 norm(노름)이 더 작은, 곧 더 매끄러운 함수를 찾을 수 있다는 것이다 [@Belkin2018]. §5에서 weight decay가 weight를 작게 만들어 test MSE를 낮춘 것과 같은 방향이다.

Nakkiran 등은 여러 deep learning(딥러닝) task에서 모델 크기를 키우면 성능이 처음엔 나빠졌다가 다시 좋아지는 double descent를 관찰했다 [@Nakkiran2019]. test error의 정점은 체계적으로 interpolation threshold에서 나타났다 [@Nakkiran2019]. double descent는 모델 크기만이 아니라 학습 epoch 수에 대해서도 나타났다 [@Nakkiran2019]. 큰 모델의 test error가 학습 초반에 줄고, 한동안 늘었다가, 학습 끝에 다시 줄었다 [@Nakkiran2019]. 더 오래 학습해 overfitting이 바로잡힐 수 있다는 것이다 [@Nakkiran2019]. §2.4의 교과 서술과 달리, 어떤 설정에서는 architecture(구조)와 학습 절차를 고정한 채 데이터를 늘리면 오히려 나빠지기도 했다 [@Nakkiran2019]. 이런 double descent는 모두 training set에 label noise가 있을 때 가장 강하게 관찰되었다 [@Nakkiran2019].

이 장의 실험은 작은 linear model에서 고전적인 그림을 보인 것이다. 큰 neural network에서는 parameter 수만으로 capacity를 재거나, 「더 크게, 더 오래 학습하면 언제나 나빠진다」고 결론 내릴 수 없다. 그래도 학습에 쓰지 않은 데이터로 재야 한다는 §1의 원칙은 그대로다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 통계의 bias와 bias parameter $b$ | bias(편향)는 training set을 바꿔 가며 학습한 예측(또는 어림값)의 평균이 참값에서 벗어난 정도다. bias parameter는 [2.1장 §4.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#42-dot-product-곱해서-더하기)에서 본, weight를 곱한 결과에 더하는 학습하는 숫자다. Bishop도 bias parameter를 통계의 bias와 혼동하면 안 된다고 적는다 [@Bishop2006] |
| 이 장의 variance와 2.3장의 variance | 정의는 같다. 이 장에서 흔들리는 값은 training set을 바꿀 때의 예측이고, 예제 하나하나의 값이 아니다 |
| overfitting과 data leakage | 두 개념의 비교는 [3.4장 「헷갈리기 쉬운 점」](03-04-data-splits.md#헷갈리기-쉬운-점)에 있다. 이 장에서 기억할 것은 overfitting이 training error와 test error의 차이로 드러나는데(§2.1), [data leakage(데이터 누수)](03-04-data-splits.md#6-data-leakage)가 있으면 test 점수가 부풀려져 그 차이가 가려진다는 점이다 |
| training error 0과 좋은 모델 | 차수 9는 train MSE가 0이었지만 test MSE는 차수 3보다 컸다. 무작위 label도 training error 0으로 맞출 수 있다(§6). training error 0은 데이터를 맞출 capacity가 있다는 뜻일 뿐이다 |
| capacity와 parameter 수 | parameter 수가 모델 복잡도의 가장 적절한 척도인 것은 아니다 [@Bishop2006]. 같은 coefficient 10개라도 weight decay를 쓰면 실제로 맞추는 함수가 달라진다(§5). Belkin 등은 parameter 수를 capacity로 보지만 이것은 그 논문의 정의다 |
| generalization error의 두 쓰임 | 이 책은 새 입력에서의 error의 expectation을 generalization error라 부른다 [@Goodfellow2016]. Zhang 등은 training error와 test error의 차이를 generalization error라 부른다 [@Zhang2017]. 논문을 읽을 때 어느 뜻인지 확인한다 |

## 정리

- generalization은 학습에 쓰지 않은 새 입력에서 잘 동작하는 능력이다. training set으로 parameter를 골랐으므로 test error의 expectation은 training error의 expectation보다 크거나 같다. 새 데이터의 성능은 학습과 고르기에 쓰지 않은 데이터로 잰다.
- training error가 충분히 낮지 않으면 underfitting, training error와 test error의 차이가 너무 크면 overfitting이다. $\sin(2\pi x)$ + noise의 예제 10개에서 차수 0·1은 underfitting, 차수 9는 train MSE 0에 test MSE 평균 0.479로 overfitting, 차수 3은 test MSE 0.128로 가장 좋았다.
- capacity는 다양한 함수를 맞추는 능력이다. 키우면 training error는 줄고, generalization error는 U자 곡선을 그린다. capacity를 정하는 hyperparameter는 training set으로 고르면 늘 가장 큰 값을 고르므로 validation set으로 고른다. 데이터를 늘리면 같은 capacity에서도 차이가 준다(차수 9, 예제 100개에서 test MSE 0.094).
- parameter 41개, 예제 15개인 모델을 gradient descent로 학습하자 train MSE는 계속 줄었지만 test MSE는 다섯 seed 모두 반복 20~40번에서 가장 낮았다가 커졌다. train MSE가 noise의 variance 0.09보다 낮아진 것은 noise까지 맞췄다는 뜻이다. 반복에 따른 이런 곡선이 learning curve이고, 읽는 법은 [4.9장](../part04-deep-learning/04-09-learning-curves.md), early stopping은 [4.10장 §3](../part04-deep-learning/04-10-checkpoints-selection.md#3-early-stopping)에서 본다.
- squared loss의 expectation은 bias² + variance + noise로 나뉜다. training set 200개로 재면 차수 0은 bias² 0.498, 차수 9는 variance 0.559가 대부분이었고, 세 항의 합이 직접 잰 test MSE와 맞았다. 실무에서는 cross-validation으로 bias-variance tradeoff를 다룬다.
- regularization은 training error가 아니라 generalization error를 줄이려는 수정이다. weight decay는 평균 loss에 $\lambda\lVert\mathbf{w}\rVert^2$을 더하고 linear model에서는 closed form으로 풀리며, $\lambda = 10^{-5}$에서 차수 9의 test MSE를 0.479에서 0.124로 낮췄다. $\lambda$가 너무 크면 underfitting한다.
- 논문 당시(2017) state-of-the-art였던 image classification neural network도 무작위 label을 training error 0으로 외웠다. capacity를 더 키우거나 더 오래 학습하면 test error가 다시 줄어드는 double descent도 보고되었다. 큰 neural network에서는 parameter 수만으로 generalization을 설명할 수 없다.

## 확인 문제

1. 모델 A는 train MSE 0.01, test MSE 0.9이고, 모델 B는 train MSE 0.5, test MSE 0.52다. 같은 task에서 MSE 0.1 정도는 나와야 쓸 만하다면, 각 모델은 어떤 상태이고 무엇을 먼저 해 보겠나?
2. 학습 예제를 늘리면 bias²와 variance 가운데 주로 어느 쪽이 줄까? 이 장의 실험에서 근거를 들라.
3. 차수 9에 weight decay를 쓰면서 $\lambda$를 아주 크게 하면 모델은 무엇을 예측하게 되나? 이것은 underfitting과 overfitting 중 어느 쪽인가?
4. 차수 0~9를 학습한 뒤 test MSE가 가장 낮은 차수를 골라, 그 test MSE를 보고서에 적었다. 무엇이 문제이고 어떻게 했어야 하나?

<details>
<summary>답</summary>

1. A는 training error와 test error의 차이가 0.89로 커서 overfitting이다. capacity를 줄이거나(차수, basis function 수), weight decay 같은 regularization을 더하거나, 데이터를 더 모은다. B는 차이가 0.02로 작지만 training error 0.5부터 목표보다 훨씬 커서 underfitting이다. capacity를 키우거나 더 알맞은 feature를 넣는다. 데이터를 늘려도 training error가 큰 문제는 잘 풀리지 않는다.
2. variance다. training set이 클수록 한 세트의 noise가 예측에 주는 영향이 줄어 training set마다의 차이가 작아진다. training set 200개로 잰 차수 9의 variance는 예제 10개에서 0.559, 예제 100개에서 0.008로 줄었고, bias²는 0.003, 0.0001로 둘 다 작았다(§4.3). 같은 데이터 증가에서 seed 0~4의 test MSE 평균도 0.479에서 0.094로 줄어 noise 항 0.09에 가까워졌다.
3. weight가 모두 0에 가까워지고 penalty에서 뺀 bias만 남아, 입력과 상관없이 학습 데이터 $y$의 평균에 가까운 상수를 예측한다. §5.2의 설정에서 $\lambda = 1000$이면 seed마다 $[0, 1]$에서 예측의 최댓값과 최솟값 차이가 0.0011 이하다. 차수 0과 같은 모델이 되므로 bias²가 큰 underfitting이다. $\lambda = 1$에서도 이미 train MSE 0.455, test MSE 0.496으로 underfitting이었다.
4. test set으로 차수를 골랐으므로 test set이 validation set 노릇을 했고, 그 점수는 [3.4장 §2](03-04-data-splits.md#2-고르면-점수가-부풀려진다)처럼 부풀려져 있다. 차수는 validation set이나 cross-validation으로 고르고, test set으로는 고른 차수 하나만 잰다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 5.2절, 5.2.2절, 5.3절, 5.4절. capacity와 underfitting·overfitting, 데이터 양에 따른 error, weight decay와 regularization의 정의, estimator의 bias와 variance를 정리한다
- [@Bishop2006] 1.1절, 3.1절, 3.2절. 이 장이 따른 $\sin(2\pi x)$ polynomial 실험, Gaussian basis function, ridge regression의 closed form, training set 여럿으로 bias와 variance를 재는 그림을 보인다
- [@Zhang2017] 무작위 label과 무작위 입력도 외우는 neural network로, capacity만으로 generalization을 설명하기 어렵다는 것을 보인다
- [@Belkin2018] U자 곡선 너머까지 capacity를 키운 double descent 곡선을 제안한다
- [@Nakkiran2019] 모델 크기·학습 epoch에 따른 double descent를 여러 deep learning task에서 보이고, 데이터를 늘리면 오히려 나빠지는 설정도 보인다
