# 3.2 직접 만들기: NumPy로 linear regression과 gradient descent

> **수준** L2 · **선수** [2.5 PyTorch로 계산하기: tensor·autograd·GPU](../part02-math-and-tools/02-05-pytorch-basics.md), [3.1 학습이란: 모델·loss·optimization](03-01-model-loss-optimization.md) · **이 장의 질문** 손실을 정의하고 기울기를 구해 가중치를 고치는 과정을 NumPy로 처음부터 짜면 어떤 모양인가? 학습률과 반복 횟수를 바꾸면 무엇이 달라지나?

## 한눈에

- 참 관계를 정해 두고 만든 synthetic data(합성 데이터)로 linear regression(선형 회귀)을 NumPy만으로 직접 짜서 학습한다. 예측은 `X @ w + b`, loss(손실)는 mean squared error(MSE, 평균 제곱 오차), gradient(기울기)는 손으로 유도한 $\frac{2}{m}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$로, 각각 한 줄이다.
- 손으로 유도한 gradient를 centered difference(중심 차분)와 PyTorch의 autograd로 검산한다. 이 장의 실행에서 최대 차이는 각각 $2.5 \times 10^{-9}$와 $8.9 \times 10^{-16}$이었다.
- gradient descent(경사 하강법)를 learning rate(학습률) 0.1로 1000번 돌리면 $w = 2.9673$, $b = 1.9963$이 나오고, normal equations(정규 방정식)로 바로 푼 closed-form solution(닫힌 형태의 해)과 $10^{-14}$ 안에서 같다. 참값 $w = 3$, $b = 2$와 다른 까닭은 학습 데이터의 noise(잡음)다. loss는 반복 100 근처에서 더 줄지 않았지만 $w$는 1000번까지 움직였으므로, 이 장은 convergence(수렴)를 loss가 아니라 $w$·$b$로 판정한다.
- learning rate가 작으면 1000번으로는 closed-form 해에 이르지 못하고, $2/\lambda_{\max}$를 넘으면 loss가 커져 발산한다. $\lambda_{\max}$는 loss의 curvature(곡률)를 담은 matrix(행렬)의 가장 큰 eigenvalue(고윳값)다. 다섯 seed(시드)에서 판정이 모두 같았다.
- feature(특징)를 1000배 하면 발산 경계가 60만 분의 1 안팎으로 줄어 learning rate 0.1이 첫 반복에 발산하고, 경계 아래의 learning rate로는 $b$가 거의 움직이지 않는다. standardization(표준화)하면 경계가 1이 되어, learning rate 0.5와 경계의 0.9배(0.9)에서도 학습이 수렴한다.

## 만들 것

[3.1장 §3](03-01-model-loss-optimization.md#3-gradient-descent-내려가는-절차)에서는 예제 하나로 gradient descent 세 걸음을 손으로 계산했다. 이 장은 같은 절차를 예제 100개짜리 데이터에서 1000번 도는 코드로 짠다. 부품은 넷이다. 데이터를 만들고, 예측하고, loss를 재고, gradient로 parameter(파라미터)를 고친다.

완성한 `linear_regression.py`는 데이터를 만들고, gradient descent로 학습하며 loss를 찍고, 학습한 $w$·$b$를 closed-form 해와 참값 옆에 출력한다. 출력 가운데 세 줄 비교는 다음과 같다.

```text
[세 줄 비교]
gradient descent  w = 2.9673  b = 1.9963  loss = 0.2350
closed-form       w = 2.9673  b = 1.9963  loss = 0.2350
참값              w = 3.0000  b = 2.0000  loss = 0.2370
```

함께 짜는 `lr_sweep.py`는 learning rate와 feature 크기를 바꿔 가며 다섯 seed에서 학습이 수렴하는지, 느린지, 발산하는지 판정한다. 그 결과는 「실행 결과」와 「바꿔 보기」에 있다.

## 준비물

| 항목 | 내용 |
|---|---|
| 선수 장 | [2.5장](../part02-math-and-tools/02-05-pytorch-basics.md)(NumPy 관례, autograd), [3.1장](03-01-model-loss-optimization.md)(update rule(갱신 규칙), MSE, closed-form solution) |
| 환경 | Python 3.14.6, NumPy 2.5.5. PyTorch 2.11.0은 §4.3의 검산 블록 하나에만 쓴다. 설치는 [예제 코드 안내](../code/README.md)를 따른다 |
| 하드웨어 | CPU. GPU(그래픽 처리 장치)는 쓰지 않는다 |
| 실행 시간 | Apple M5 Pro CPU에서 `linear_regression.py` 약 0.1초, `lr_sweep.py` 약 0.4초 |
| 데이터 | 코드 안에서 seed로 만드는 synthetic data. 내려받지 않는다. 실제 데이터는 [4.11장 §1.1](../part04-deep-learning/04-11-build-training-loop.md#11-mnist)의 MNIST부터 쓴다 |
| 코드 | [book/code/part03/03-02-build-linear-regression/](../code/part03/03-02-build-linear-regression/README.md)의 `linear_regression.py`, `lr_sweep.py` |

본문의 코드 블록은 각각 혼자 돌아간다. 스크립트의 함수와 같은 계산을 블록 안에 다시 적었기 때문이다. 적어 둔 출력은 모두 위 환경에서 돌린 결과다.

## 1. 데이터 만들기

실제 데이터에서는 정답 parameter를 모른다. 학습한 $w$가 3.02인지 2.97인지 나와도 비교할 기준이 없다. 그래서 참 관계를 정해 두고 그 관계로 데이터를 만든다. 그러면 학습이 그 관계를 얼마나 되찾았는지 숫자로 잴 수 있다.

참 관계는 $y = 3x + 2$다. 여기에 noise를 더한다.

$$x^{(i)} \sim U(0, 2), \qquad y^{(i)} = 3x^{(i)} + 2 + \epsilon^{(i)}, \qquad \epsilon^{(i)} \sim \mathcal{N}(0,\, 0.5^2), \qquad i = 1, \dots, m$$

$x^{(i)}$는 $i$번째 예제의 입력이고 0과 2 사이의 [uniform distribution(균등 분포)](../part02-math-and-tools/02-03-probability-statistics.md#3-자주-쓰는-distribution)에서 뽑는다. $\epsilon^{(i)}$는 평균 0, standard deviation(표준편차) 0.5인 normal distribution(정규 분포)에서 뽑은 noise이고, $m = 100$은 예제 수다. noise가 없으면 모든 점이 한 직선 위에 있어 closed-form 해가 참값과 정확히 같아지고, 학습 결과가 참값과 왜 다른지(§6) 볼 것이 없다. noise가 있어야 측정 오차가 섞인 실제 데이터와 비슷해진다.

NumPy의 `Generator.uniform(low, high, size)`는 반열린 구간 $[\text{low}, \text{high})$에 고르게 퍼진 표본을 낸다 [@NumPy2026]. `Generator.normal(loc, scale, size)`는 normal distribution에서 표본을 뽑고, `loc`이 평균, `scale`이 standard deviation이다 [@NumPy2026]. 생성기는 [2.5장 §2.4](../part02-math-and-tools/02-05-pytorch-basics.md#24-난수는-seed를-준-생성기로)대로 `np.random.default_rng(seed)`로 만든다.

```python
import numpy as np

def make_data(seed, m=100, w_true=(3.0,), b_true=2.0, noise=0.5):
    rng = np.random.default_rng(seed)
    w_true = np.asarray(w_true, dtype=np.float64)
    X = rng.uniform(0.0, 2.0, size=(m, w_true.size))           # (m, D)
    y = X @ w_true + b_true + rng.normal(0.0, noise, size=m)   # (m,)
    return X, y

X, y = make_data(0)
print(X.shape, y.shape)
print(X[:3, 0].round(3), y[:3].round(3))
X3, y3 = make_data(0, w_true=(3.0, -1.0, 0.5))
print(X3.shape, y3.shape)
```

```text
(100, 1) (100,)
[1.274 0.54  0.082] [5.151 2.918 2.497]
(100, 3) (100,)
```

`X`는 예제를 행마다 하나씩 쌓은 matrix로, shape가 `(m, D)`다. [3.1장 §2.2](03-01-model-loss-optimization.md#22-예제-하나의-loss와-평균-j)의 표기대로 `m`은 예제 수, `D`는 feature 수다. `y`는 예제마다 정답 하나라서 `(m,)`이다. 첫 예제는 $x = 1.274$이고, 참 관계로는 $3 \cdot 1.274 + 2 = 5.822$인데 실제 $y$는 5.151이다. 그 차이가 noise다.

`make_data`는 feature 수 `D`를 `w_true`의 길이로 정한다. 그래서 같은 함수로 두 데이터를 만든다. `D = 1`은 그림으로 볼 수 있어 본문의 실행에 쓰고, `D = 3`(참 weight(가중치) $(3, -1, 0.5)$, $b = 2$)은 §4에서 gradient가 vector(벡터)일 때도 맞는지 검산하는 데 쓴다.

## 2. 모델: 예측 한 줄

linear regression 모델은 입력 vector $\mathbf{x}$에 weight vector $\mathbf{w}$를 곱해 더하고 bias(편향) $b$를 더한다 [@Goodfellow2016].

$$\hat{y} = \mathbf{w}^\top\mathbf{x} + b$$

$\hat{y}$는 예측이다. [2.2장 §3.4](../part02-math-and-tools/02-02-derivatives-gradients.md#34-스팸-점수의-gradient)의 스팸 점수 $s = \mathbf{w}^\top\mathbf{x} + b$와 같은 식이다. 예제 $m$개를 한꺼번에 예측하려면 $\mathbf{x}^\top$를 행으로 쌓은 $\mathbf{X}$를 쓴다.

$$\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$$

코드로는 `X @ w + b` 한 줄이다. shape는 `(m, D) @ (D,)`가 `(m,)`이 되고([2.1장 §4.5](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#45-matrix-multiplication과-shape-규칙)), scalar(스칼라) `b`는 [broadcasting(브로드캐스팅)](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#53-broadcasting)으로 `m`개 예측 모두에 더해진다. 예제마다 도는 반복문이 없다. [2.5장 §2.1](../part02-math-and-tools/02-05-pytorch-basics.md#21-반복문-대신-배열-연산)의 vectorization(벡터화)이다.

이 모델에서 학습이 정하는 parameter는 $\mathbf{w}$와 $b$다. $b$를 bias parameter라 부르지만 통계의 bias와는 다른 개념이다 [@Goodfellow2016]. 둘의 차이는 [3.5장 「헷갈리기 쉬운 점」](03-05-overfitting-generalization.md#헷갈리기-쉬운-점)에서 정리한다.

## 3. loss: MSE

[3.1장 §2.3](03-01-model-loss-optimization.md#23-출력에-따라-다른-loss-regression과-classification)에서 regression(회귀)의 loss로 MSE를 정했다. 예측과 정답의 차이를 제곱해 평균한다 [@Goodfellow2016].

$$J(\mathbf{w}, b) = \frac{1}{m}\sum_{i=1}^{m}\big(\hat{y}^{(i)} - y^{(i)}\big)^2$$

코드로는 `np.mean((y_hat - y) ** 2)`다. 같은 값을 $\frac{1}{m}\lVert\hat{\mathbf{y}} - \mathbf{y}\rVert_2^2$로도 쓸 수 있어, 예측 vector와 정답 vector 사이의 Euclidean distance(유클리드 거리)가 커지면 MSE도 커진다 [@Goodfellow2016].

합이 아니라 평균을 쓰는 데는 까닭이 있다. 평균을 쓰면 gradient도 예제마다의 기여를 평균한 값이 되어, 예제 수 $m$에 비례해 커지지 않는다. 예제 둘($x = 1, 2$, $y = 5, 8$)에서 $w = 1$, $b = 0$의 $w$ 방향 gradient는 평균 MSE로 $-16$이다(§4.1에서 손으로 구한다). 같은 두 예제를 한 번 더 넣어 $m = 4$로 만들어도 $-16$ 그대로다. 제곱합을 loss로 쓰면 $-32$에서 $-64$로 두 배가 된다. 한 걸음의 크기는 learning rate와 gradient의 곱이므로, 제곱합을 쓰면 데이터를 늘릴 때마다 learning rate를 줄여야 같은 걸음이 된다.

다음 블록은 예측과 MSE를 함수로 만들고 위의 예제 둘로 돌린다.

```python
import numpy as np

def predict(X, w, b):
    return X @ w + b                       # (m, D) @ (D,) + scalar -> (m,)

def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)

X = np.array([[1.0], [2.0]])               # 예제 둘, feature 하나: (2, 1)
y = np.array([5.0, 8.0])
w, b = np.array([1.0]), 0.0
y_hat = predict(X, w, b)
print(y_hat.shape, y_hat, mse(y_hat, y))
```

```text
(2,) [1. 2.] 26.0
```

예측은 $(1, 2)$이고, 정답과의 차이 $(-4, -6)$을 제곱해 평균하면 $(16 + 36)/2 = 26$이다.

> **표준과 관례** 교과서마다 제곱 오차 앞의 상수가 다르다. Bishop의 교과서는 sum-of-squares error를 $E(\mathbf{w}) = \frac{1}{2}\sum_n \{y(\mathbf{x}_n, \mathbf{w}) - t_n\}^2$으로 정의하고, $\frac{1}{2}$은 나중의 편의를 위해 넣었다고 밝힌다 [@Bishop2006]. $t_n$은 $n$번째 예제의 정답, $y(\mathbf{x}_n, \mathbf{w})$는 그 예측으로, 이 장의 $y^{(i)}$·$\hat{y}^{(i)}$에 해당한다. $\mathbf{w}$에 linear한 모델에서 Bishop은 이 식의 gradient를 $\boldsymbol{\Phi}^\top\boldsymbol{\Phi}\mathbf{w} - \boldsymbol{\Phi}^\top\mathbf{t}$로 적는다 [@Bishop2006]. $\boldsymbol{\Phi}$는 예제마다 입력에서 만든 feature를 행으로 쌓은 matrix다. Bishop은 언제나 1인 feature $\phi_0 = 1$을 더해 bias를 $\mathbf{w}$ 안에 두므로 [@Bishop2006], $\boldsymbol{\Phi}$에서 1로 된 열을 빼면 이 장의 $\mathbf{X}$에 해당한다. $\mathbf{t}$는 정답 vector로 이 장의 $\mathbf{y}$에 해당한다. 미분에서 나오는 2가 $\frac{1}{2}$과 상쇄되어 앞에 상수가 없다. Google의 용어집은 MSE를 제곱 오차의 합을 예제 수로 나눈 예제당 평균 loss로 정의한다 [@Google2026]. 이 책은 평균 MSE를 쓴다. 양의 상수를 곱해도 loss가 가장 작은 parameter는 바뀌지 않는다([3.1장 §6](03-01-model-loss-optimization.md#6-심화-두-loss는-어디서-왔나)). 바뀌는 것은 gradient의 크기다. MSE에 $\frac{1}{2}$을 곱하면 gradient도 $\frac{1}{2}$배가 되므로, 같은 걸음을 가려면 learning rate가 두 배여야 한다. 다른 교과서의 learning rate를 옮겨 쓸 때는 loss 앞의 상수부터 확인한다.

## 4. gradient 유도와 검산

### 4.1 chain rule로 유도하기

[2.2장 §3.4](../part02-math-and-tools/02-02-derivatives-gradients.md#34-스팸-점수의-gradient)에서 $\hat{y} = \mathbf{w}^\top\mathbf{x} + b$의 gradient를 구했다. $\nabla_{\mathbf{w}}\hat{y} = \mathbf{x}$, $\frac{\partial \hat{y}}{\partial b} = 1$이다. 예제 하나의 loss $L = (\hat{y} - y)^2$은 $\hat{y}$로 미분하면 $2(\hat{y} - y)$다. [chain rule(연쇄 법칙)](../part02-math-and-tools/02-02-derivatives-gradients.md#41-이어-붙인-함수의-derivative는-곱이다)로 두 derivative(도함수)를 곱한다.

$$\nabla_{\mathbf{w}} L = 2(\hat{y} - y)\,\mathbf{x}, \qquad \frac{\partial L}{\partial b} = 2(\hat{y} - y)$$

$J$는 $L$의 평균이므로 gradient도 평균이다. 예측과 정답의 차이 $r^{(i)} = \hat{y}^{(i)} - y^{(i)}$를 residual(잔차)이라 부르고 $m$개를 모은 vector를 $\mathbf{r} = \hat{\mathbf{y}} - \mathbf{y}$로 두면 다음과 같다.

$$\nabla_{\mathbf{w}} J = \frac{2}{m}\sum_{i=1}^{m} r^{(i)}\mathbf{x}^{(i)} = \frac{2}{m}\mathbf{X}^\top\mathbf{r}, \qquad \frac{\partial J}{\partial b} = \frac{2}{m}\sum_{i=1}^{m} r^{(i)}$$

가운데 합이 $\mathbf{X}^\top\mathbf{r}$이 되는 것은 $\mathbf{X}^\top$의 열이 $\mathbf{x}^{(i)}$이기 때문이다. matrix와 vector의 곱은 열에 vector의 원소를 곱해 더한 것이다. shape로는 `(D, m) @ (m,)`이 `(D,)`가 되어 $\mathbf{w}$와 같은 shape다.

교과서의 식과 비교해 본다. Goodfellow 등은 $\frac{1}{m}$을 붙인 MSE의 gradient를 0으로 두고 정리해 $2\mathbf{X}^\top\mathbf{X}\mathbf{w} - 2\mathbf{X}^\top\mathbf{y} = 0$을 얻는다 [@Goodfellow2016]. 이 식의 왼쪽은 $2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) = 2\mathbf{X}^\top\mathbf{r}$이다. $b$가 없는 모델에서 위 식의 $\frac{2}{m}\mathbf{X}^\top\mathbf{r}$에 $m$을 곱한 것이고, 0과 같다고 두는 데는 상수가 상관없다. Goodfellow 등은 앞에 $\frac{1}{2}$을 붙인 꼴도 다루는데, 이 장의 기호로 쓰면 $\frac{1}{2}\lVert\mathbf{X}\mathbf{w} - \mathbf{y}\rVert_2^2$의 gradient가 $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$다 [@Goodfellow2016]. 셋은 앞의 상수만 다르다.

§3의 예제 둘로 손으로 계산해 본다. $\mathbf{r} = (1 - 5,\ 2 - 8) = (-4, -6)$, $m = 2$다.

$$\frac{\partial J}{\partial w} = \frac{2}{2}\big(1 \cdot (-4) + 2 \cdot (-6)\big) = -16, \qquad \frac{\partial J}{\partial b} = \frac{2}{2}(-4 - 6) = -10$$

둘 다 음수다. [3.1장 §3.1](03-01-model-loss-optimization.md#31-update-rule)대로 partial derivative(편미분)가 음수인 parameter는 늘리면 loss가 준다. 예측 $(1, 2)$가 정답 $(5, 8)$보다 작으니 $w$와 $b$를 키워야 한다는 뜻이고, 직관과 맞는다.

### 4.2 centered difference로 검산하기

손으로 유도한 식이 맞는지는 숫자로 확인한다. 직접 구현한 gradient가 맞는지 확인하는 한 방법은 finite difference(유한 차분)로 구한 derivative와 비교하는 것이다 [@Goodfellow2016]. [2.2장 §5.1](../part02-math-and-tools/02-02-derivatives-gradients.md#51-정의로-돌아가-어림하기)의 centered difference는 앞쪽으로만 움직이는 근사보다 정확하다 [@Goodfellow2016]. 다음 블록은 `D = 3` 데이터(§1)에서 $\mathbf{w} = (0.5, 0.5, 0.5)$, $b = 0$의 gradient를 두 방법으로 구해 비교한다.

```python
import numpy as np

def gradients(X, y, w, b):
    m = X.shape[0]
    r = X @ w + b - y                      # residual, (m,)
    return (2 / m) * X.T @ r, (2 / m) * r.sum()

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 2.0, size=(100, 3))
y = X @ np.array([3.0, -1.0, 0.5]) + 2.0 + rng.normal(0.0, 0.5, size=100)
J = lambda t: np.mean((X @ t[:3] + t[3] - y) ** 2)   # t = (w1, w2, w3, b)
theta, h = np.array([0.5, 0.5, 0.5, 0.0]), 1e-6
num = np.array([(J(theta + h * e) - J(theta - h * e)) / (2 * h) for e in np.eye(4)])
gw, gb = gradients(X, y, theta[:3], theta[3])
print(gw.shape, np.append(gw, gb).round(6))
print(np.abs(np.append(gw, gb) - num).max())
print(*gradients(np.array([[1.0], [2.0]]), np.array([5.0, 8.0]), np.array([1.0]), 0.0))
```

```text
(3,) [-8.756906 -5.713102 -6.452875 -6.15847 ]
2.4670594456210893e-09
[-16.] -10.0
```

`np.eye(4)`의 행은 parameter 하나만 1인 vector라, `theta + h * e`가 parameter 하나만 $h$만큼 옮긴다. 손 유도 gradient와 centered difference의 최대 차이는 $2.5 \times 10^{-9}$였다. 식을 잘못 유도했다면, 예를 들어 2를 빠뜨렸다면 gradient 전체가 절반이 되어 차이가 gradient의 절반(여기서는 최대 약 4.4)만큼 컸을 것이다. 마지막 줄은 앞의 손 계산 $-16$, $-10$과 같다.

$h = 10^{-6}$은 이 실험에서 정한 값이다. 입력을 옮기는 폭 $h$는 유한 정밀도 계산에서 반올림에 지워지지 않을 만큼 커야 한다 [@Goodfellow2016]. 크기를 어떻게 잡는지는 [2.2장 §5.2](../part02-math-and-tools/02-02-derivatives-gradients.md#52-h는-얼마로-잡나)에 있다.

### 4.3 autograd로 한 번 더

같은 gradient를 PyTorch의 autograd로도 구한다. [2.5장 §4](../part02-math-and-tools/02-05-pytorch-basics.md#4-autograd)에서 본 대로 `requires_grad=True`인 tensor(텐서)의 연산은 autograd가 기록하고, `.backward()`는 그 graph를 chain rule로 미분해 각 tensor의 `.grad`에 gradient를 넣는다 [@PyTorch2026]. 그러니 §4.1에서 손으로 한 일을 기계가 한 번 더 하는 셈이다.

dtype(데이터 타입)은 맞춰 둔다. PyTorch의 부동소수점 기본 dtype은 처음에 float32다 [@PyTorch2026]. NumPy 배열은 float64이고, [2.5장 §2.3](../part02-math-and-tools/02-05-pytorch-basics.md#23-기본-dtype-numpy는-float64-pytorch는-float32)에서 본 대로 `torch.from_numpy`는 그 dtype을 그대로 가져온다. weight도 `dtype=torch.float64`로 만들어 64-bit 부동소수점끼리 비교한다 [@PyTorch2026].

```python
import numpy as np
import torch

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 2.0, size=(100, 3))
y = X @ np.array([3.0, -1.0, 0.5]) + 2.0 + rng.normal(0.0, 0.5, size=100)
Xt, yt = torch.from_numpy(X), torch.from_numpy(y)            # float64 그대로
w = torch.full((3,), 0.5, dtype=torch.float64, requires_grad=True)
b = torch.zeros((), dtype=torch.float64, requires_grad=True)
loss = ((Xt @ w + b - yt) ** 2).mean()
loss.backward()                                               # autograd

r = X @ np.full(3, 0.5) - y                                   # 손 유도 식
hand = np.append((2 / 100) * X.T @ r, (2 / 100) * r.sum())
auto = np.append(w.grad.numpy(), b.grad.item())
print(w.grad.dtype, auto.round(6))
print(np.abs(hand - auto).max())
```

```text
torch.float64 [-8.756906 -5.713102 -6.452875 -6.15847 ]
8.881784197001252e-16
```

autograd의 gradient는 손 유도 식과 $8.9 \times 10^{-16}$까지 같았다. float64의 반올림 오차 수준이다. centered difference의 차이($2.5 \times 10^{-9}$)보다 훨씬 작은 까닭은, autograd는 손 유도와 같은 식을 정확히 계산하고 centered difference는 근사이기 때문이다([2.2장 §5.3](../part02-math-and-tools/02-02-derivatives-gradients.md#53-학습에는-쓰지-않는-까닭)). 세 값이 맞았으니 이제 손 유도 식을 믿고 학습 루프에 넣는다. 이 장의 나머지 코드는 PyTorch 없이 NumPy만 쓴다.

## 5. 학습 루프

부품이 다 모였다. 학습 루프는 한 반복마다 네 가지를 한다. 예측하고, loss를 기록하고, gradient를 구하고, [update rule](03-01-model-loss-optimization.md#31-update-rule)로 parameter를 고친다. gradient descent의 update는 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$이고, learning rate $\eta$는 걸음 크기를 정하는 양의 scalar다 [@Goodfellow2016]. 시작 값은 $\mathbf{w} = \mathbf{0}$, $b = 0$이고, learning rate는 0.1이다.

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 2.0, size=(100, 1))
y = X @ np.array([3.0]) + 2.0 + rng.normal(0.0, 0.5, size=100)

w, b, eta = np.zeros(1), 0.0, 0.1          # 시작 parameter와 learning rate
for it in range(1001):
    r = X @ w + b - y                      # 1. 예측과 residual
    if it in (0, 10, 100, 1000):           # 2. loss 기록
        print(it, round(np.mean(r ** 2), 4), w.round(4), round(b, 4))
    gw = (2 / len(y)) * X.T @ r            # 3. gradient
    gb = (2 / len(y)) * r.sum()
    w, b = w - eta * gw, b - eta * gb      # 4. update rule
```

출력은 반복 0, 10, 100, 1000에서의 loss와 $w$·$b$이고, 그 숫자는 「실행 결과」의 표 1에 있다.

데이터는 §1의 `make_data(0)`과 같은 순서로 같은 난수를 뽑으므로 같은 데이터다. 처음 loss는 31.035다. 예측이 모두 0이니 $y$의 제곱 평균이다. 10번 만에 0.2396으로 떨어지고, 100번에서 0.235가 된 뒤로는 출력한 자리에서 더 줄지 않는다.

loss가 멈춘 뒤에도 parameter는 움직였다. 반복 100에서 $w = 2.9607$이던 것이 1000에서 2.9673이 됐다. loss 바닥 근처에서는 parameter를 조금 옮겨도 loss가 거의 변하지 않기 때문이다. Google의 용어집은 반복마다 loss가 거의 또는 전혀 바뀌지 않는 상태를 convergence라 부른다 [@Google2026]. 이 실행처럼 loss만 보면 parameter가 아직 움직이는 중에도 수렴했다고 읽을 수 있다. 그래서 이 장은 수렴을 loss가 아니라 parameter로 판정한다(「실행 결과」).

이 루프의 한 반복은 데이터 100개를 모두 써서 gradient 하나를 만든다. 학습 데이터 전체를 한 번 도는 것을 epoch이라 하고, 반복 한 번에 함께 쓰는 예제 묶음을 batch(배치)라 하면 한 epoch은 (데이터 수 / batch 크기)번의 반복이다 [@Google2026]. batch가 데이터 전체이니 이 장에서는 한 반복이 곧 한 epoch이다. 데이터를 나눠 반복하는 경우는 [4.1장 §3.2](../part04-deep-learning/04-01-batch-step-epoch.md#32-epoch-데이터-전체를-한-번)에서 본다.

스크립트의 `train` 함수는 이 루프에 발산 판정을 더했다. 판정은 「실행 결과」에서 본다.

## 6. 답 맞춰 보기: closed-form

gradient descent가 찾은 값이 정말 loss를 가장 작게 하는지는 다른 길로 구한 답과 비교해 확인한다. [3.1장 §3.4](03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)에서 linear regression은 gradient가 0인 조건을 식으로 풀 수 있다고 했다. MSE를 최소로 하려면 gradient가 0인 곳을 풀면 된다 [@Goodfellow2016].

먼저 $b$를 $\mathbf{w}$ 안으로 넣는다. $\mathbf{x}$에 언제나 1인 원소를 하나 붙이면, 그 1에 곱해지는 weight가 bias 역할을 한다 [@Goodfellow2016]. $\mathbf{X}$에 1로 된 열을 붙인 matrix를 $\tilde{\mathbf{X}}$(shape `(m, D+1)`), parameter를 $\boldsymbol{\theta} = (\mathbf{w}, b)$로 두면 $\hat{\mathbf{y}} = \tilde{\mathbf{X}}\boldsymbol{\theta}$이고, §4.1의 gradient는 $\frac{2}{m}\tilde{\mathbf{X}}^\top(\tilde{\mathbf{X}}\boldsymbol{\theta} - \mathbf{y})$ 하나로 합쳐진다. 이것을 0으로 두면 다음 연립방정식이 나온다.

$$\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\,\boldsymbol{\theta} = \tilde{\mathbf{X}}^\top\mathbf{y} \qquad\Longrightarrow\qquad \boldsymbol{\theta} = \big(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\big)^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$$

$\mathbf{A}^{-1}$은 정방 matrix $\mathbf{A}$의 inverse matrix(역행렬)로, $\mathbf{A}\mathbf{A}^{-1} = \mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$를 만족하는 matrix다 [@Deisenroth2020]. $\mathbf{I}$는 [2.1장 §6](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#6-심화-rank와-low-rank)의 identity matrix(단위 행렬)이고, 모든 matrix에 inverse matrix가 있지는 않다 [@Deisenroth2020].

왼쪽 연립방정식을 normal equations라 하고, 오른쪽 식을 계산하는 것 자체가 단순한 학습 알고리즘이다 [@Goodfellow2016]. Bishop의 교과서도 같은 식을 least squares(최소 제곱법) 문제의 normal equations라 부른다 [@Bishop2006]. $\tilde{\mathbf{X}}$의 열들이 linearly independent(선형 독립)이면, 곧 rank(계수)가 열 수와 같으면 gradient가 0인 조건은 필요충분조건이어서 이 해가 global minimum(전역 최솟값)이다 [@Deisenroth2020]. 이때 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$에 inverse matrix가 있어 위 식의 해가 하나로 정해진다 [@Deisenroth2020].

식에는 inverse matrix가 있지만 코드에서는 inverse matrix를 직접 구하지 않는다. 수치 정밀도 때문에 연립방정식을 풀 때 inverse matrix를 직접 계산하는 것은 일반적으로 권하지 않는다 [@Deisenroth2020]. normal equations를 그대로 풀면 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$가 inverse matrix가 없는 matrix에 가까울 때, 곧 열들이 거의 같은 방향일 때 수치 문제가 생길 수 있다 [@Bishop2006]. NumPy 문서도 `np.linalg.inv`는 조건이 나쁜 matrix에서 오류 없이 부정확한 결과를 낼 수 있다고 적는다 [@NumPy2026]. 조건이 나쁘다는 것을 재는 condition number(조건수)는 「바꿔 보기」 3에서 본다.

대신 `np.linalg.lstsq(a, b)`를 쓴다. 이 함수는 matrix `a`와 vector `b`에 대해 `a @ x = b`의 least squares 해, 곧 `a @ x`와 `b`의 차이가 가장 작은 `x`를 돌려준다 [@NumPy2026]. `a`에 $\tilde{\mathbf{X}}$, `b`에 $\mathbf{y}$를 넣으면 `x` 자리에 $\lVert\mathbf{y} - \tilde{\mathbf{X}}\boldsymbol{\theta}\rVert$를 가장 작게 하는 $\boldsymbol{\theta}$가 나온다. 해 말고도 residual 제곱합과 `a`의 rank 등을 함께 돌려준다 [@NumPy2026]. NumPy 문서의 예제도 1로 된 열을 붙인 matrix로 직선의 $w$와 $b$에 해당하는 두 값을 맞춘다 [@NumPy2026].

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 2.0, size=(100, 1))
y = X @ np.array([3.0]) + 2.0 + rng.normal(0.0, 0.5, size=100)

Xt = np.hstack([X, np.ones((100, 1))])     # 1로 된 열을 붙인 X̃, (m, D+1)
theta, residuals, rank, sv = np.linalg.lstsq(Xt, y)
print(Xt.shape, theta.round(4), rank)
print(np.linalg.solve(Xt.T @ Xt, Xt.T @ y).round(4))   # normal equations
print(round(np.mean((Xt @ theta - y) ** 2), 4))
```

```text
(100, 2) [2.9673 1.9963] 2
[2.9673 1.9963]
0.235
```

`lstsq`의 해는 $w = 2.9673$, $b = 1.9963$이고, rank 2는 두 열이 linearly independent라는 뜻이다. 넷째 반환값 `sv`는 이 장에서 쓰지 않는다. normal equations를 `np.linalg.solve`로 바로 풀어도 출력한 자리까지 같다. `solve`는 정방이고 full rank인 matrix의 정확한 해를 구하는 함수다 [@NumPy2026]. 이 데이터는 조건이 좋아서 두 길이 같은 답을 냈다. 조건이 나쁜 데이터는 「바꿔 보기」 3에서 본다.

gradient descent, closed-form, 참값을 나란히 놓으면 다음과 같다(`linear_regression.py`의 출력).

| | $w$ | $b$ | 학습 데이터의 MSE |
|---|---|---|---|
| gradient descent(learning rate 0.1, 1000번) | 2.9673 | 1.9963 | 0.2350 |
| closed-form(`lstsq`) | 2.9673 | 1.9963 | 0.2350 |
| 참값 | 3.0000 | 2.0000 | 0.2370 |

gradient descent와 closed-form의 차이는 $8.7 \times 10^{-15}$였다. 두 방법이 같은 바닥에 닿았다. 반면 둘 다 참값과는 다르다. $w$는 0.033, $b$는 0.004만큼 떨어져 있다. closed-form 해는 학습 데이터의 MSE를 가장 작게 하는 해이지 참 관계가 아니다. 이 100개에 섞인 noise까지 조금 맞추느라 참값과 어긋났고, 그래서 학습 데이터에서는 참값보다 MSE가 작다(0.2350 대 0.2370). 데이터를 새로 뽑으면 noise가 달라 closed-form 해도 달라진다. [3.5장 §4.1](03-05-overfitting-generalization.md#41-estimator의-bias와-variance)은 이 흔들림의 크기를 variance(분산)라 부르고, [§4.3](03-05-overfitting-generalization.md#43-training-set-200개로-재기)은 다른 모델에서 학습 데이터를 200번 새로 뽑아 예측의 variance를 잰다.

> **핵심** 손으로 유도한 gradient는 숫자로 검산하고, gradient descent의 결과는 closed-form 해와 비교한다. 이 장의 두 검산은 각각 $2.5 \times 10^{-9}$와 $8.7 \times 10^{-15}$의 차이로 맞았다.

## 실행 결과

**실행 조건.** Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU. 데이터는 §1의 설정(예제 100개, $x \sim U(0, 2)$, $y = 3x + 2 + \epsilon$, $\epsilon \sim \mathcal{N}(0, 0.5^2)$)이고, 본문의 숫자는 데이터 seed 0, 판정은 seed 0~4로 확인했다. 시작 값은 $\mathbf{w} = \mathbf{0}$, $b = 0$, 반복은 최대 1000번이다. gradient descent 자체에는 난수가 없어서, 새 프로세스로 두 번 돌린 출력이 글자까지 같았다.

**표 1.** learning rate 0.1에서 반복에 따른 loss와 parameter(seed 0, `D = 1`).

| 반복 | loss | $w$ | $b$ |
|---|---|---|---|
| 0 | 31.0350 | 0.0000 | 0.0000 |
| 10 | 0.2396 | 2.8574 | 2.1305 |
| 100 | 0.2350 | 2.9607 | 2.0048 |
| 1000 | 0.2350 | 2.9673 | 1.9963 |

![seed 0 데이터 100개와 gradient descent로 학습한 직선, 참 관계 y = 3x + 2](../figures/03-02-fit-line.svg)

그림: seed 0으로 만든 데이터 100개(회색 점), gradient descent로 학습한 직선(파란 실선), 참 관계 $y = 3x + 2$(회색 점선). 두 선은 거의 겹친다.

feature가 셋인 데이터(`D = 3`, seed 0)에서도 learning rate 0.1로 1000번 돌린 결과가 closed-form 해와 출력한 자리까지 같았다.

$$
(w_1, w_2, w_3, b) = (3.0362, -0.9705, 0.3815, 2.0234)
$$

**판정 기준.** `lr_sweep.py`는 실행 전에 정한 다음 기준으로 판정한다. closed-form 해는 같은 feature로 구한다.

| 판정 | 기준 |
|---|---|
| 수렴 | 1000번 뒤 모든 $w_j$와 $b$가 closed-form 해에서 $10^{-3}$ 이내 |
| 발산 | 어느 반복에서든 loss가 `inf`·`nan`이거나 처음 loss의 $10^6$배를 넘음. 그 반복 번호를 기록하고 멈춘다 |
| 느림 | 둘 다 아님. 1000번 뒤 closed-form 해와의 차이를 기록한다 |

발산하는 실행에서는 NumPy가 overflow(오버플로) 경고를 낸다. 스크립트는 그 구간만 `np.errstate(over="ignore", invalid="ignore")`로 감싸고, 경고 대신 위의 판정으로 멈춘다. `np.errstate`는 부동소수점 오류 처리를 정하는 context manager이고, 블록을 나오면 이전 설정으로 되돌린다 [@NumPy2026].

**표 2.** learning rate별 판정(원래 feature, seed 0~4). $\eta_{\max} = 2/\lambda_{\max}$는 seed마다 계산한 발산 경계이고, 다섯 seed에서 0.4136, 0.4474, 0.4786, 0.4544, 0.4292였다(「바꿔 보기」 1).

| learning rate | 판정(seed 0~4) | 1000번 뒤 closed-form과의 최대 차이, 또는 발산한 반복 |
|---|---|---|
| 0.001 | 다섯 모두 느림 | 0.13~0.26 |
| 0.01 | 다섯 모두 느림 | 0.0089~0.024 |
| 0.1 | 다섯 모두 수렴 | $1.2 \times 10^{-12}$ 이하 |
| 0.3 | 다섯 모두 수렴 | $2.4 \times 10^{-15}$ 이하 |
| 0.5 | 다섯 모두 발산 | 반복 20, 33, 81, 38, 25 |
| $0.9\,\eta_{\max}$ | 다섯 모두 수렴 | $2.4 \times 10^{-15}$ 이하 |
| $1.1\,\eta_{\max}$ | 다섯 모두 발산 | 다섯 모두 반복 38 |

![learning rate 0.001, 0.01, 0.1, 0.5의 loss 곡선, 가로축 반복과 세로축 loss 모두 log 눈금](../figures/03-02-lr-loss-curves.svg)

그림: seed 0에서 learning rate별 학습 데이터의 loss. 두 축 모두 log 눈금이고, 점선은 closed-form 해의 loss 0.235다. 0.1은 10번 안팎에, 0.01은 100번 안팎에 바닥에 닿고, 0.001은 1000번에도 바닥보다 조금 위(0.2415)에 있다. 0.5는 loss가 커져 반복 20에서 발산으로 판정했다.

표 2에서 읽을 것은 셋이다.

- learning rate가 작을수록 같은 1000번 뒤 closed-form 해에서 더 멀다. 0.001은 0.1 이상, 0.01은 0.0089~0.024 떨어져 있고, 0.1부터는 $1.2 \times 10^{-12}$ 이하다. 방향은 맞지만 걸음이 작아 1000번으로는 다 가지 못한 것이다.
- 0.3까지는 수렴하고 0.5는 발산했다. 그 사이에 경계가 있다. 경계는 seed마다 0.41~0.48로 달랐지만, 경계의 0.9배는 다섯 seed 모두 수렴하고 1.1배는 모두 발산했다. 경계를 어떻게 계산하는지는 「바꿔 보기」 1에서 본다.
- 0.5가 발산한 반복은 seed마다 20에서 81까지 달랐다. 경계가 0.5에서 멀수록 일찍 발산했다. 경계가 0.4136으로 가장 먼 seed 0이 반복 20으로 가장 일렀고, 0.4786으로 가장 가까운 seed 2가 반복 81로 가장 늦었다. 경계를 조금 넘으면 loss가 천천히 커지고, 많이 넘으면 빨리 커진다.

판정은 learning rate마다 다섯 seed에서 모두 같았다. 1000배 feature와 standardization 조건도 seed 사이에 판정이 갈리지 않았다(「바꿔 보기」 3).

## 바꿔 보기

**1. learning rate.** `linear_regression.py`의 `eta = 0.1`을 0.001, 0.01, 0.3, 0.5로 바꿔 표 1이 어떻게 달라지는지 본다. 관찰할 것은 같은 반복에서 $w$·$b$가 closed-form 해에 얼마나 가까운지, 그리고 loss가 줄다가 언제 커지기 시작하는지다. Deisenroth 등은 learning rate를 step-size라고도 부른다 [@Deisenroth2020]. step-size가 너무 작으면 gradient descent가 느리고, 너무 크면 최솟값을 지나치거나 수렴하지 못하거나 발산할 수도 있다 [@Deisenroth2020]. 표 2가 그 두 끝을 보여 준다.

(심화) 경계 $2/\lambda_{\max}$는 어디서 나올까. 먼저 eigenvalue를 한 줄로 정의한다. 정방 matrix $\mathbf{A}$와 0이 아닌 vector $\mathbf{v}$가 $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$를 만족하면 실수 $\lambda$를 $\mathbf{A}$의 eigenvalue, $\mathbf{v}$를 eigenvector(고유벡터)라 한다 [@Deisenroth2020]. $\mathbf{A}$를 곱해도 같은 직선 위에 머물고 길이만 $\lambda$배가 되는 방향과 그 배율이다.

loss의 curvature는 Hessian(헤세 행렬), 곧 2차 partial derivative를 모은 matrix가 담는다. §6의 gradient $\frac{2}{m}\tilde{\mathbf{X}}^\top(\tilde{\mathbf{X}}\boldsymbol{\theta} - \mathbf{y})$를 $\boldsymbol{\theta}$로 한 번 더 미분하면 $J$의 Hessian은 $\mathbf{H} = \frac{2}{m}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$다. $\boldsymbol{\theta}$와 상관없는 상수 matrix이고, MSE는 $\boldsymbol{\theta}$의 2차 함수라서 그렇다. Hessian이 실수 대칭이면 eigenvalue가 실수이고 eigenvector끼리 orthogonal(직교)하며, eigenvector 방향의 2차 derivative가 그 eigenvalue다 [@Goodfellow2016]. 두 vector가 orthogonal하다는 것은 [dot product(내적)](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#42-dot-product-곱해서-더하기)가 0이라는 뜻이다 [@Deisenroth2020]. 곧 eigenvalue는 그 방향으로 loss가 얼마나 가파르게 휘는지를 잰다.

closed-form 해를 $\boldsymbol{\theta}^*$라 하면 gradient는 $\mathbf{H}(\boldsymbol{\theta} - \boldsymbol{\theta}^*)$로 쓸 수 있다. normal equations에서 $\tilde{\mathbf{X}}^\top\mathbf{y} = \tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\boldsymbol{\theta}^*$이므로 $\frac{2}{m}\tilde{\mathbf{X}}^\top(\tilde{\mathbf{X}}\boldsymbol{\theta} - \mathbf{y}) = \frac{2}{m}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}(\boldsymbol{\theta} - \boldsymbol{\theta}^*)$이기 때문이다. update rule에 넣으면 다음과 같다.

$$\boldsymbol{\theta} - \boldsymbol{\theta}^* \;\leftarrow\; (\mathbf{I} - \eta\mathbf{H})(\boldsymbol{\theta} - \boldsymbol{\theta}^*)$$

$\mathbf{I}$는 identity matrix다. 해와의 차이를 eigenvector 방향으로 나눠 보면, eigenvalue가 $\lambda$인 방향의 차이는 한 걸음마다 $(1 - \eta\lambda)$배가 된다. §6의 조건대로 $\tilde{\mathbf{X}}$의 열이 linearly independent이면 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$의 eigenvalue는 모두 양수이고 [@Deisenroth2020], $\mathbf{H}$는 여기에 양수 $\frac{2}{m}$을 곱한 것이니 $\lambda > 0$이다. 그래서 이 배율의 절댓값이 1보다 작을 조건은 $0 < \eta < 2/\lambda$다. 모든 방향에서 줄려면 가장 큰 eigenvalue에 대해서도 성립해야 하므로 $\eta < 2/\lambda_{\max}$가 경계다. $\eta = 0.9 \cdot 2/\lambda$이면 배율이 $-0.8$이라 부호를 바꿔 가며 줄고, $1.1 \cdot 2/\lambda$이면 $-1.2$라 부호를 바꿔 가며 커진다. [3.1장 §3.2](03-01-model-loss-optimization.md#32-손으로-세-걸음)에서 $w$가 바닥의 양쪽을 오가며 멀어진 것이 이 경우다.

이 경계식은 계산이고 표 2가 실행으로 확인한다. 경계의 0.9배는 다섯 seed 모두 수렴하고 1.1배는 모두 발산했다. 1.1배에서는 해와의 차이가 걸음마다 1.2배, loss는 1.44배쯤 커지므로 처음의 $10^6$배에 닿기까지 약 38번이 걸린다. 표 2에서 다섯 seed 모두 반복 38에서 발산 판정이 났다.

Goodfellow 등도 최소로 하려는 함수가 2차 함수로 잘 근사되면 Hessian의 eigenvalue가 learning rate의 규모를 정한다고 정리한다 [@Goodfellow2016]. learning rate가 크면 curvature 때문에 걸음이 바닥을 지나쳐 오히려 함수값을 올릴 수 있다 [@Goodfellow2016]. 같은 절에서 Goodfellow 등이 드는 $1/\lambda_{\max}$는 최악의 경우 2차 근사를 가장 많이 줄이는 최적 걸음이다 [@Goodfellow2016]. 발산 경계 $2/\lambda_{\max}$의 절반이므로 둘을 섞지 않는다.

$\lambda_{\max}$는 `np.linalg.eigvalsh`로 계산한다. 이 함수는 실수 대칭 matrix의 eigenvalue만 계산하고 eigenvector는 계산하지 않으며 [@NumPy2026], eigenvalue를 오름차순으로 돌려준다 [@NumPy2026]. 다음 블록은 seed 0 데이터의 Hessian eigenvalue를 세 가지 feature로 구한다. 셋째 줄은 「바꿔 보기」 3에서 쓴다.

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(0.0, 2.0, size=(100, 1))
Z = (X - X.mean(axis=0)) / X.std(axis=0)                  # standardization
for name, F in [("원래", X), ("1000배", X * 1000), ("standardization", Z)]:
    Xt = np.hstack([F, np.ones((100, 1))])
    lam = np.linalg.eigvalsh((2 / 100) * Xt.T @ Xt)       # 오름차순
    print(f"{name}: λ = {lam[0]:.4g}, {lam[1]:.4g}  η_max = 2/λ_max = {2 / lam[-1]:.4g}")
```

```text
원래: λ = 0.304, 4.836  η_max = 2/λ_max = 0.4136
1000배: λ = 0.4681, 3.14e+06  η_max = 2/λ_max = 6.37e-07
standardization: λ = 2, 2  η_max = 2/λ_max = 1
```

원래 feature에서 $\lambda_{\max} = 4.836$이라 경계가 0.4136이다. 표 2의 seed 0 경계와 같다.

**2. 반복 횟수와 멈추는 조건.** learning rate 0.01은 1000번 뒤 closed-form 해에서 0.0089 떨어져 있었다(seed 0). `train`의 `iters`를 늘려 몇 번이면 수렴 기준($10^{-3}$)에 드는지 본다. 반복 횟수도 학습이 고치지 않고 사람이 정하는 [hyperparameter(하이퍼파라미터)](03-01-model-loss-optimization.md#4-parameter와-hyperparameter)다. 정해진 횟수 대신 조건으로 멈출 수도 있다. gradient descent는 gradient의 모든 원소가 0에 아주 가까울 때 수렴한다([3.1장 §3.3](03-01-model-loss-optimization.md#33-언제-멈추나)). 「gradient의 norm(노름)이 어떤 값보다 작으면 멈춘다」와 「loss의 변화가 어떤 값보다 작으면 멈춘다」를 각각 넣어 보고, 표 1처럼 loss는 그대로인데 $w$는 아직 움직이는 구간에서 두 조건이 언제 멈추는지 비교한다.

**3. feature 크기.** `lr_sweep.py`는 같은 데이터의 $x$를 1000배 한 조건과, standardization한 조건을 함께 돌린다. standardization은 [2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)에서 본 대로 sample mean(표본 평균)을 빼고 standard deviation으로 나눠 평균 0, standard deviation 1로 맞추는 것이다. Google의 용어집은 이것을 Z-score normalization이라 부르고, feature 값을 그 feature의 평균에서 standard deviation 몇 개만큼 떨어졌는지로 바꾸는 scaling 기법으로 정의한다 [@Google2026]. closed-form 해는 각 조건의 feature로 다시 구한다.

**표 3.** feature 크기에 따른 판정(seed 0~4). 괄호 안은 발산한 반복이거나 1000번 뒤 closed-form과의 차이다.

| 조건 | $\eta_{\max}$(seed 0~4) | learning rate | 판정 |
|---|---|---|---|
| 1000배 | $6.4 \sim 8.0 \times 10^{-7}$ | 0.1 | 다섯 모두 발산(반복 1) |
| 1000배 | | $10^{-7}$ | 다섯 모두 느림($b$ 차이 2.0~2.1) |
| 1000배 | | $0.9\,\eta_{\max}$ | 다섯 모두 느림($b$ 차이 2.0~2.1) |
| 1000배 | | $1.1\,\eta_{\max}$ | 다섯 모두 발산(반복 38~39) |
| standardization | 다섯 모두 1 | 0.001 | 다섯 모두 느림 |
| standardization | | 0.01, 0.1, 0.3, 0.5 | 다섯 모두 수렴 |
| standardization | | $0.9\,\eta_{\max}$ / $1.1\,\eta_{\max}$ | 다섯 모두 수렴 / 다섯 모두 발산(반복 38) |

1000배 하면 경계가 원래의 60만~65만 분의 1로 줄었다. $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$에서 $x$끼리 곱한 원소가 $1000^2 = 10^6$배가 되어 $\lambda_{\max}$가 $3.14 \times 10^6$(seed 0)으로 커졌기 때문이다. 원래 잘 수렴하던 0.1은 첫 반복에 발산했다.

경계 아래로 learning rate를 줄여도 문제가 남는다. $0.9\,\eta_{\max}$로 1000번을 돌려도 $b$는 0에서 거의 움직이지 않아, closed-form의 $b$(약 2)와 여전히 약 2 차이가 났다. 1000배 feature에서는 $\mathbf{H}$의 $(w, w)$ 원소가 $(b, b)$ 원소(2)보다 백만 배쯤 커서, 큰 eigenvalue의 eigenvector는 거의 $w$ 축, 작은 eigenvalue의 eigenvector는 거의 $b$ 축이 된다(seed 0에서 $(7 \times 10^{-4}, -1)$). 가장 작은 eigenvalue는 0.4681(seed 0)로 원래 feature의 0.304와 같은 크기 정도인데 learning rate는 경계에 묶여 $10^{-7}$ 언저리로 작아졌으니, 그 방향의 차이는 한 걸음에 $1 - \eta\lambda_{\min} \approx 0.99999973$배밖에 줄지 않는다. 1000번 뒤에도 처음 차이의 99.97%가 남는다. 가장 큰 eigenvalue와 가장 작은 eigenvalue의 비 $\lambda_{\max}/\lambda_{\min}$을 condition number라 한다 [@Goodfellow2016]. seed 0에서 원래 feature는 15.9, 1000배 feature는 약 $6.7 \times 10^6$이었다.

Goodfellow 등은 Hessian의 condition number가 나쁘면 gradient descent가 잘 작동하지 않는다고 하고 [@Goodfellow2016], 까닭을 이렇게 설명한다. 걸음 크기는 curvature가 큰 방향에서 최솟값을 넘어 오르막으로 가지 않을 만큼 작아야 하는데, 그러면 curvature가 작은 방향에서는 너무 작아 진척이 느리다 [@Goodfellow2016]. 이 문제는 convex function(볼록 함수)을 최소로 할 때도 생긴다 [@Goodfellow2016]. 이 장의 loss도 convex인데 그대로 겪었다. Deisenroth 등도 gradient descent의 수렴 속도가 condition number에 달려 있다고 적는다 [@Deisenroth2020]. 다만 그 책은 condition number를 Hessian의 eigenvalue가 아니라 연립방정식의 matrix 자체에서 구하므로 이 장의 값과 숫자가 다르다 [@Deisenroth2020].

standardization하면 반대가 된다. 두 eigenvalue가 모두 2가 되어 condition number가 1이고, 경계가 1로 커졌다. 평균이 0이면 $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$에서 $x$와 1을 곱한 원소가 0이 되고, standard deviation이 1이면 $x$끼리 곱한 원소가 $m$이 되어 $\mathbf{H} = 2\mathbf{I}$이기 때문이다. 원래 feature에서 느리던 0.01이 수렴했고, 발산하던 0.5도 수렴했다. 경계의 1.1배는 여전히 발산했으니 경계식도 그대로 맞는다. feature 값의 범위를 표준 범위로 바꾸는 일을 normalization(정규화)이라 하고, standardization은 그 한 방법이다 [@Google2026]. Google의 Machine Learning Crash Course 자료는 feature마다 범위가 다르면 gradient descent가 튀어 수렴이 느려지므로 normalization이 학습을 빨리 수렴하게 돕는다고 설명한다 [@Google2026b]. 범위 차이가 아주 큰 feature를 normalize하지 않으면 학습이 훨씬 오래 걸리거나 아예 수렴하지 못할 수 있다고도 한다 [@Google2026b].

학습 때 feature를 normalize했으면 예측할 때도 같은 변환을 해야 한다 [@Google2026b]. 그래서 학습 데이터에서 구한 평균과 standard deviation을 저장해 두고 새 입력에도 그 값으로 변환한다. 평균과 standard deviation을 어느 데이터에서 구해야 하는지는 [3.4장 §6.5](03-04-data-splits.md#65-막는-규칙)에서, 입력을 normalization하는 기법은 [4.6장 §1.2](../part04-deep-learning/04-06-regularization-normalization.md#12-입력-normalization은-모델-밖에서-한다)과 [6.1장 §3.1](../part06-computer-vision/06-01-image-data.md#31-channel마다-train-통계로)에서 본다.

**4. noise와 예제 수.** `make_data`의 `noise`를 0.1과 1.0으로, `m`을 10과 1000으로 바꿔 closed-form 해와 참값의 차이가 어떻게 달라지는지 본다. seed를 0~4로 바꿔 가며 closed-form 해가 seed마다 얼마나 흔들리는지도 함께 본다. 이 흔들림을 재는 법은 [3.5장 §4.1](03-05-overfitting-generalization.md#41-estimator의-bias와-variance)에서 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 반복과 epoch | 반복은 parameter를 한 번 고치는 것이고, epoch은 학습 데이터 전체를 한 번 도는 것이다. 이 장은 반복마다 데이터 전체를 쓰므로 둘이 같다. 데이터를 나눠 쓰면 한 epoch이 여러 반복이다([4.1장 §3](../part04-deep-learning/04-01-batch-step-epoch.md#3-stepiterationepoch)) |
| 평균 MSE와 제곱합 | 같은 parameter에서 가장 작다. gradient의 크기는 $m$배 다르고 $\frac{1}{2}$을 붙이면 또 2배 달라, 같은 learning rate가 다른 걸음이 된다 |
| gradient descent 해와 closed-form 해 | 수렴하면 같은 해다(이 장에서 $10^{-14}$ 안). closed-form은 linear regression처럼 식으로 풀리는 모델에만 있고, neural network(신경망)에는 없어 반복법을 쓴다([3.1장 §3.4](03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)) |
| closed-form 해와 참값 | closed-form 해는 학습 데이터의 MSE를 가장 작게 하는 해다. noise 때문에 참값과 다르고, 학습 데이터에서는 참값보다 MSE가 작다 |
| 학습 loss가 0이 되지 않는 것 | 모델이 예측할 수 없는 noise가 $y$에 섞여 있어서다. noise의 variance가 $0.5^2 = 0.25$이고, 바닥 0.2350은 그 근처다. 참값으로 재도 0.2370이다 |
| bias parameter와 통계의 bias | $b$는 학습하는 parameter다. 통계의 bias는 데이터를 바꿔 가며 구한 어림값(예: §6의 closed-form 해 $w$)의 평균이 참값에서 벗어난 정도로, $b$와는 다른 개념이다([3.5장 §4.1](03-05-overfitting-generalization.md#41-estimator의-bias와-variance)) |

## 정리

- linear regression의 학습은 NumPy 몇 줄이다. 예측 `X @ w + b`, loss `np.mean((y_hat - y) ** 2)`, gradient `(2 / m) * X.T @ r`와 `(2 / m) * r.sum()`, update `w - eta * gw`다. 반복문은 학습 반복에만 있고 예제마다 돌지 않는다.
- gradient는 chain rule로 유도하고 centered difference와 autograd로 검산한다. 이 장의 차이는 $2.5 \times 10^{-9}$와 $8.9 \times 10^{-16}$이었다.
- 평균 MSE를 쓰면 gradient가 예제 수에 비례해 커지지 않는다. loss 앞의 상수($\frac{1}{2}$, $\frac{1}{m}$)는 최소가 되는 parameter는 바꾸지 않고, 알맞은 learning rate를 바꾼다.
- closed-form 해는 normal equations $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\boldsymbol{\theta} = \tilde{\mathbf{X}}^\top\mathbf{y}$의 해이고, 코드에서는 inverse matrix 대신 `np.linalg.lstsq`로 푼다. learning rate 0.1의 gradient descent는 1000번 뒤 이 해와 $10^{-14}$ 안에서 같았다. 참값과의 차이는 noise 때문이다.
- loss는 반복 100 근처에서 더 줄지 않았지만 $w$는 1000번까지 움직였다. loss만 보고 멈추면 이르므로 이 장은 parameter로 수렴을 판정했다.
- learning rate가 작으면 느리고, Hessian $\frac{2}{m}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$의 가장 큰 eigenvalue로 정한 경계 $2/\lambda_{\max}$를 넘으면 발산한다. 경계의 0.9배는 다섯 seed 모두 수렴, 1.1배는 모두 발산했다.
- feature 크기가 condition number를 바꾼다. 1000배 feature는 경계가 60만 분의 1 안팎으로 줄고 $b$가 거의 배우지 못했다. standardization하면 condition number가 1이 되어 넓은 learning rate에서 수렴했다.

## 확인 문제

1. 예제 둘 $x = (2, 1)$, $y = (3, 5)$, $w = 1$, $b = 1$에서 평균 MSE와 $\frac{\partial J}{\partial w}$, $\frac{\partial J}{\partial b}$를 손으로 구하라.
2. 학습 중 loss가 `nan`으로 찍혔다. 먼저 무엇을 확인하겠나?
3. feature를 1000배 하면 왜 learning rate를 줄여야 하나? 줄이면 문제가 다 풀리나?
4. 이 장의 데이터에서 학습 loss가 0.235 근처에서 더 줄지 않는다. 왜 0이 되지 않나?
5. 어떤 교과서는 loss를 $\frac{1}{2}$·MSE로 쓴다. 그 loss로 이 장의 learning rate 0.1과 똑같은 걸음을 가려면 learning rate를 얼마로 해야 하나?

<details>
<summary>답</summary>

1. 예측은 $(2 + 1,\ 1 + 1) = (3, 2)$이고 residual은 $(0, -3)$이다. MSE는 $(0 + 9)/2 = 4.5$다. $\frac{\partial J}{\partial w} = \frac{2}{2}(2 \cdot 0 + 1 \cdot (-3)) = -3$, $\frac{\partial J}{\partial b} = \frac{2}{2}(0 - 3) = -3$이다. 둘 다 음수이니 $w$와 $b$를 늘려야 loss가 준다.
2. 먼저 loss 기록을 거슬러 올라가 loss가 커지다가 `inf`를 거쳐 `nan`이 됐는지 본다. 그렇다면 learning rate가 발산 경계를 넘은 것이다. 표 2의 0.5처럼 경계를 조금 넘어도 수십 번 안에 발산한다. 그다음 feature의 크기를 본다. 큰 feature는 경계를 크게 줄여, 표 3의 1000배 feature에서는 0.1이 첫 반복에 발산했다.
3. Hessian $\frac{2}{m}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$의 $x$끼리 곱한 원소가 $10^6$배가 되어 $\lambda_{\max}$가 커지고, 경계 $2/\lambda_{\max}$가 이 장의 데이터에서 60만~65만 분의 1로 준다. 줄여도 다 풀리지는 않는다. Hessian의 $(b, b)$ 원소(2)는 1000배 해도 커지지 않아, 가장 작은 eigenvalue도 원래 feature와 같은 크기 정도(seed 0에서 0.4681)로 남는다. 그 eigenvector는 거의 $b$ 방향이다. learning rate가 경계에 묶여 $10^{-7}$ 언저리이니 그 방향은 거의 움직이지 않아, $0.9\,\eta_{\max}$로 1000번 돌려도 $b$가 closed-form에서 약 2 떨어져 있었다. condition number가 커진 것이 문제이고, standardization으로 고친다.
4. $y$에 standard deviation 0.5인 noise를 섞었기 때문이다. noise는 $x$로 예측할 수 없으므로 어떤 직선도 그 몫을 없애지 못한다. noise의 variance는 $0.5^2 = 0.25$이고, 참값으로 잰 loss도 0.2370으로 0이 아니다. closed-form 해의 0.2350이 이 데이터에서 linear regression 모델이 낼 수 있는 가장 작은 학습 loss다.
5. 0.2다. $\frac{1}{2}$·MSE의 gradient는 MSE gradient의 절반이므로, 걸음 $\eta \cdot$ gradient가 같으려면 learning rate가 두 배여야 한다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 4.3절과 4.3.1절, 5.1.4절, 8.2.1절. gradient descent와 Hessian의 eigenvalue로 본 learning rate, linear regression과 normal equations, condition number가 나쁠 때의 문제를 이 장보다 일반적인 꼴로 정리한다
- [@Bishop2006] 3.1.1~3.1.2절. least squares와 normal equations, 그리고 normal equations를 그대로 풀 때 생기는 수치 문제와 그 해결책을 다룬다
- [@Deisenroth2020] 7.1절, 9.2절. step-size와 condition number, linear regression의 maximum likelihood(최대 가능도) 해를 수학 쪽에서 정리한다
- [@Google2026b] feature를 비슷한 scale로 맞추는 normalization의 종류와 이점을 예와 함께 설명한다
