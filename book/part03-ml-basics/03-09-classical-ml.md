# 3.9 고전 machine learning 모델

> **수준** L2 · **선수** [3.2 직접 만들기: NumPy로 linear regression과 gradient descent](03-02-build-linear-regression.md), [3.5 overfitting과 generalization](03-05-overfitting-generalization.md), [3.7 confusion matrix·precision·recall·F1](03-07-precision-recall-f1.md) · **이 장의 질문** 선형·로지스틱 회귀, 결정 트리, 앙상블은 어떻게 동작하나? 딥러닝이 필요한 경우와 아닌 경우는?

## 한눈에

- logistic regression(로지스틱 회귀)은 linear regression(선형 회귀)의 점수 $\mathbf{w}^\top\mathbf{x} + b$에 sigmoid(시그모이드)를 씌워 class(클래스) 1의 확률로 읽는 classification(분류) 모델이다. binary cross-entropy(이진 교차 엔트로피)를 gradient descent(경사 하강법)로 줄이고, 그 gradient(기울기)는 linear regression과 같은 「예측과 정답의 차이 × 입력」 꼴이다. 두 반달 모양 synthetic data(합성 데이터)에서 test accuracy(정확도)가 0.852였다.
- 직선 하나로 가를 수 없는 XOR 데이터에서 logistic regression의 test accuracy는 seed(시드) 0~4에서 0.453~0.637로, 한 class만 답해도 나오는 약 0.5에서 크게 벗어나지 못했다. 두 좌표의 곱 $x_1x_2$를 feature(특징)로 더하자 0.944~0.988이 되었다. 쓸모 있는 feature를 사람이 만들 수 있으면 단순한 모델로 충분하고, 만들기 어려우면 feature까지 배우는 deep learning(딥러닝)이 필요해진다.
- decision tree(결정 트리)는 「이 feature가 이 값 이하인가?」라는 질문을 이어 붙여 입력 공간을 축에 평행한 직사각형으로 나눈다. 질문은 Gini impurity(지니 불순도)나 entropy(엔트로피)가 가장 많이 줄어드는 것을 고른다. 깊이를 제한하지 않으면 학습 데이터를 모두 맞혀 학습 accuracy가 1.0이 된다.
- ensemble(앙상블)은 여러 모델의 예측을 합친다. bagging(배깅)과 random forest(랜덤 포레스트)는 bootstrap(부트스트랩) sample로 따로 키운 tree들을 투표시켜 예측이 흔들리는 정도를 줄이고, boosting(부스팅)은 앞 모델이 틀린 만큼을 다음 모델이 고치도록 작은 모델을 차례로 더한다. 두 반달에서 tree 100개의 random forest는 test accuracy가 0.893으로, 깊이를 제한하지 않은 tree 하나의 0.878보다 높았다(seed 0~4 평균).
- tabular data(정형 데이터)에서 tree 기반 모델이 deep learning 모델보다 앞선 benchmark 결과가 있다. 다만 학습 데이터 약 1만 개, 열마다 성질이 다른 표, image·signal 데이터 제외라는 조건 안의 결과다. 입력이 image·음성처럼 사람이 feature를 만들기 어려운 것이면 deep learning을 먼저 본다.

## 1. 왜 고전 모델을 보나

[1.1장 §3.1](../part01-big-picture/01-01-ai-ml-dl.md#31-고전-machine-learning은-feature를-사람이-고른다)에서 고전 machine learning(머신러닝)은 사람이 feature를 고르고, deep learning은 feature까지 데이터에서 배운다고 했다. 같은 장은 deep learning이 아닌 machine learning 방법도 여전히 쓰인다고 했다. 이 장이 그 방법들이다. 이 책의 대부분이 deep learning을 다루는데도 이 장을 따로 두는 까닭은 셋이다.

첫째, 표로 된 데이터에서 강하다. 행이 예제이고 열마다 나이·금액·지역처럼 뜻이 다른 값이 들어 있는 데이터를 tabular data라 한다. Grinsztajn 등은 tabular dataset(데이터셋) 45개로 benchmark를 만들고, 학습 데이터가 약 1만 개인 중간 크기에서 tree 기반 모델이 deep learning 모델보다 앞선 state-of-the-art로 남았다고 보고했다 [@Grinsztajn2022]. 이 결과가 어떤 조건에서 나왔는지는 §7에서 본다.

둘째, baseline(기준선)으로 쓴다. [3.6장 §7.1](03-06-evaluation-design.md#71-무엇보다-나은가)에서 점수를 읽으려면 비교할 대상이 있어야 한다고 했다. Goodfellow 등은 nearest neighbor와 decision tree가 한계가 많지만 계산 자원이 제한될 때 쓸모 있다고 쓴다 [@Goodfellow2016]. 더 정교한 알고리즘을 k-nearest neighbors(k-최근접 이웃)나 decision tree baseline과 비교하면 그 알고리즘에 대한 직관을 얻을 수 있다고도 쓴다 [@Goodfellow2016].

셋째, 빠르고 읽기 쉽다. decision tree 하나는 입력 변수 하나씩에 대한 이진 결정을 이어 놓은 것이라 사람이 쉽게 해석할 수 있고, 그래서 의료 진단 같은 분야에서 인기가 있다 [@Bishop2006]. 학습한 decision tree로 예측하는 비용은 학습에 쓴 data point 수의 log에 비례한다 [@ScikitLearn2026d].

이 장은 logistic regression(§2·§3), decision tree(§4), ensemble(§5), k-nearest neighbors(§6)를 본다. 고전 모델은 이 밖에도 많다. support vector machine(서포트 벡터 머신)은 linear function $\mathbf{w}^\top\mathbf{x} + b$의 부호로 class를 정한다는 점에서 logistic regression과 비슷한 supervised learning(지도 학습) 방법이다 [@Goodfellow2016]. naive Bayes는 class가 주어지면 입력 변수들이 서로 independent(독립)하다고 가정하는 모델이다 [@Bishop2006]. 두 모델은 이름만 두고 이 장에서 다루지 않는다.

실험은 모두 같은 2차원 synthetic data를 쓴다. class 0인 점은 반원 $(\cos t, \sin t)$ 위에, class 1인 점은 그 반원을 뒤집어 옮긴 반원 위에 놓는다. 여기서 $t$는 0과 $\pi$ 사이에서 고르게 뽑는다. class 1 반원의 식은 다음과 같다.

$$(x_1, x_2) = (1 - \cos t,\ 0.5 - \sin t)$$

두 좌표에는 standard deviation(표준편차) 0.3인 Gaussian noise(잡음)를 더한다. 두 반달이 서로 파고드는 모양이라 직선 하나로는 가를 수 없다. 학습 예제는 200개, test 예제는 1000개이고 두 class가 반씩이다. 2차원이라 모델이 입력 평면을 어떻게 나누는지 그림으로 볼 수 있다(§5.6). 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. 20줄이 넘는 코드는 [`book/code/part03/03-09-classical-ml/`](../code/part03/03-09-classical-ml/README.md)에 있다.

## 2. linear regression에서 logistic regression으로

### 2.1 점수에 sigmoid를 씌운다

[3.2장 §2](03-02-build-linear-regression.md#2-모델-예측-한-줄)의 linear regression은 $\hat{y} = \mathbf{w}^\top\mathbf{x} + b$로 실수를 예측했고, mean squared error(MSE, 평균 제곱 오차)를 gradient descent로 줄여 $\mathbf{w}$와 $b$를 정했다. classification에서는 실수 대신 class 1일 확률이 필요하다. logistic regression은 linear function의 출력을 logistic sigmoid로 $(0, 1)$ 구간에 눌러 넣고, 그 값을 class 1의 확률로 읽는다 [@Goodfellow2016].

$$p(y = 1 \mid \mathbf{x}) = \sigma(z), \qquad z = \mathbf{w}^\top\mathbf{x} + b$$

$\sigma(z) = 1/(1 + e^{-z})$는 [2.3장 §8.4](../part02-math-and-tools/02-03-probability-statistics.md#84-class가-둘이면-sigmoid)의 sigmoid이고, $z$는 sigmoid에 들어가는 점수인 logit(로짓)이다. 이름에 regression(회귀)이 붙었지만 regression이 아니라 classification 모델이다 [@Bishop2006]. [1.1장 §2.2](../part01-big-picture/01-01-ai-ml-dl.md#22-데이터로-배우는-모델)의 스팸 점수 $-2 + 2x_1 + 0.5x_2$에 sigmoid를 씌우면 그대로 logistic regression이 된다.

### 2.2 binary cross-entropy를 gradient descent로 줄인다

loss(손실)는 [2.4장 §5.3](../part02-math-and-tools/02-04-information-theory.md#53-class가-둘이면-binary-cross-entropy)의 binary cross-entropy다. 정답이 0 또는 1인 데이터의 likelihood(가능도)에 음의 log를 취하면 이 loss가 된다 [@Bishop2006]. 예제 $m$개의 평균으로 쓰면 다음과 같다.

$$J(\mathbf{w}, b) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y^{(i)}\log q^{(i)} + (1 - y^{(i)})\log\big(1 - q^{(i)}\big)\Big]$$

$y^{(i)}$는 $i$번째 예제의 정답이고, $q^{(i)} = \sigma(\mathbf{w}^\top\mathbf{x}^{(i)} + b)$는 그 예제가 class 1일 확률의 예측이다.

gradient는 [chain rule(연쇄 법칙)](../part02-math-and-tools/02-02-derivatives-gradients.md#41-이어-붙인-함수의-derivative는-곱이다)로 구한다. 예제 하나의 loss를 $q$로 미분하면 $(q - y)/\big(q(1 - q)\big)$다. sigmoid의 derivative(도함수)는 sigmoid 자신으로 $\sigma(1 - \sigma)$라고 쓸 수 있다 [@Bishop2006]. 둘을 곱하면 분모가 지워져, loss를 점수 $z$로 미분한 값은 $q - y$가 된다. $z$를 $\mathbf{w}$로 미분하면 $\mathbf{x}$, $b$로 미분하면 1이므로 다음을 얻는다.

$$\nabla_{\mathbf{w}} J = \frac{1}{m}\mathbf{X}^\top(\mathbf{q} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}\big(q^{(i)} - y^{(i)}\big)$$

$\mathbf{X}$는 입력을 행으로 쌓은 shape `(m, D)` matrix(행렬), $\mathbf{q}$와 $\mathbf{y}$는 $q^{(i)}$와 $y^{(i)}$를 모은 vector(벡터)다. [3.2장 §4.1](03-02-build-linear-regression.md#41-chain-rule로-유도하기)의 linear regression gradient는 $\frac{2}{m}\mathbf{X}^\top\mathbf{r}$이었다. 예측과 정답의 차이에 입력을 곱해 평균한다는 꼴이 같다. Bishop도 sigmoid의 derivative 인자가 지워져 data point마다 「예측 − 정답」에 feature vector를 곱한 꼴이 된다고 적는다 [@Bishop2006]. 그리고 이것이 linear regression의 sum-of-squares error의 gradient와 정확히 같은 꼴이라고 적는다 [@Bishop2006]. 달라진 것은 예측이 $\mathbf{w}^\top\mathbf{x} + b$에서 $\sigma(\mathbf{w}^\top\mathbf{x} + b)$로 바뀐 것과, 앞의 상수뿐이다.

정답에 Gaussian noise가 더해진다고 가정한 linear regression은([3.1장 §6](03-01-model-loss-optimization.md#6-심화-두-loss는-어디서-왔나)) log-likelihood(로그 가능도)가 parameter(파라미터)의 이차식이라 gradient를 0으로 두고 풀면 closed-form solution(닫힌 형태의 해)을 얻지만, logistic regression은 sigmoid의 비선형성 때문에 그런 해가 없다 [@Bishop2006; @Goodfellow2016]. 그래서 negative log-likelihood(음의 로그 가능도)를 gradient descent로 최소화해 weight(가중치)를 찾는다 [@Goodfellow2016]. [3.1장 §3.4](03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)에서 본 반복법이다.

### 2.3 decision boundary

확률을 class로 바꾸려면 threshold(임곗값)가 필요하다. 이 장은 0.5를 쓴다. 0.5는 관례이고, 언제 맞는지와 어떻게 고르는지는 3.8장의 [§1.1](03-08-thresholds-curves.md#11-05는-관례다)과 [§6](03-08-thresholds-curves.md#6-threshold-고르기)에서 보았다. 3.8장 §1.1에서 본 대로 $\sigma(0) = 0.5$라서 $q > 0.5$는 $z > 0$과 같다. 그래서 두 class를 가르는 경계는 점수가 0인 점들이다.

$$\mathbf{w}^\top\mathbf{x} + b = 0$$

입력 공간에서 예측 class가 바뀌는 경계를 decision boundary(결정 경계)라 한다. Bishop은 linear discriminant $y(\mathbf{x}) = \mathbf{w}^\top\mathbf{x} + w_0$이 0 이상이면 class $C_1$로 정하므로 decision boundary가 $y(\mathbf{x}) = 0$이고, 이것이 $D$차원 입력 공간 안의 $(D - 1)$차원 hyperplane(초평면)이라고 쓴다 [@Bishop2006]. logistic regression에서도 $\sigma = 0.5$에 해당하는 hyperplane은 $\mathbf{w}^\top\mathbf{x} + b = 0$이다 [@Bishop2006]. hyperplane은 2차원 입력에서는 직선, 3차원에서는 평면이다.

[1.1장 §2.2](../part01-big-picture/01-01-ai-ml-dl.md#22-데이터로-배우는-모델)의 스팸 규칙이 이 경계다. 경계 $-2 + 2x_1 + 0.5x_2 = 0$은 '무료'가 있으면($x_1 = 1$) 링크 수 $x_2 = 0$에, 없으면($x_1 = 0$) $x_2 = 4$에 있다. 그래서 「'무료'가 있으면 링크가 하나만 있어도, 없으면 링크가 5개 이상이면 스팸」이 된다.

> **표준과 관례** Bishop은 $w_0$을 bias(편향)라 부르면서 통계에서 말하는 bias와 혼동하지 말라고 적고, bias의 음수를 threshold라고 부르기도 한다고 적는다 [@Bishop2006]. 이 책은 $b$를 bias라 부르고, threshold는 [3.7장 §3.1](03-07-precision-recall-f1.md#31-점수와-threshold)처럼 점수나 확률을 자르는 값에만 쓴다. 통계의 bias는 [3.5장 §4.1](03-05-overfitting-generalization.md#41-estimator의-bias와-variance)의 다른 개념이다.

### 2.4 코드로 학습하기

두 반달 데이터로 학습하고 test 예제 1000개에서 accuracy와 F1 score(F1 점수)를 잰다. F1은 [3.7장 §4](03-07-precision-recall-f1.md#4-f1)대로 class 1을 positive class(양성 클래스)로 둔 값이다.

```python
import numpy as np

def moons(n, rng, noise=0.3):             # 두 반달. 예제 i의 class는 i % 2
    y = np.arange(n) % 2
    t = rng.uniform(0, np.pi, n)
    x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x1, x2] + rng.normal(0, noise, (n, 2)), y

X, y = moons(200, np.random.default_rng(0))
Xt, yt = moons(1000, np.random.default_rng(100))
w, b, eta = np.zeros(2), 0.0, 0.5
for step in range(2000):
    r = 1 / (1 + np.exp(-(X @ w + b))) - y     # sigmoid(점수) - 정답
    w, b = w - eta * X.T @ r / len(y), b - eta * r.mean()   # gradient descent
pred = (Xt @ w + b > 0).astype(int)            # 점수가 0보다 크면 class 1
tp, fp, fn = [np.sum((pred == a) & (yt == c)) for a, c in ((1, 1), (1, 0), (0, 1))]
print("w", w.round(3), "b", round(b, 3))
print(f"test accuracy {np.mean(pred == yt):.3f}, F1 {2 * tp / (2 * tp + fp + fn):.3f}")
```

```text
w [ 1.444 -2.308] b -0.202
test accuracy 0.852, F1 0.850
```

루프는 [3.2장 §5](03-02-build-linear-regression.md#5-학습-루프)와 같다. 바뀐 것은 residual(잔차) 자리에 「sigmoid(점수) − 정답」이 들어간 줄과, gradient 앞의 상수가 $2/m$에서 $1/m$이 된 것이다. loss를 기록하는 줄은 뺐다. learning rate(학습률) 0.5와 반복 2000번은 실험 전에 정한 값이다. 학습한 decision boundary는 $1.444x_1 - 2.308x_2 - 0.202 = 0$이라는 직선이다. §5.6의 그림 왼쪽 위 패널이 이 직선이고, 같은 설정을 seed 0~4로 돌린 test accuracy의 평균은 0.849다.

### 2.5 class가 여럿이면

class가 $K$개면 class마다 linear function $a_k = \mathbf{w}_k^\top\mathbf{x} + b_k$를 두고 [2.3장 §8](../part02-math-and-tools/02-03-probability-statistics.md#8-softmax-점수를-distribution으로)의 softmax(소프트맥스)를 씌워 class별 확률을 낸다 [@Bishop2006]. Bishop은 이것을 multiclass logistic regression이라 부른다. weight를 곱해 더한 점수에 함수 하나를 씌우는 이 모양은 [4.2장 §1](../part04-deep-learning/04-02-neurons-mlp.md#1-neuron-하나)의 neuron에서 다시 만난다.

## 3. 선이 못 가르는 데이터와 feature engineering

decision boundary가 직선이면 직선으로 가를 수 없는 데이터를 모두 맞힐 수는 없다. 가장 작은 예가 XOR이다. XOR 함수는 두 binary 값 가운데 정확히 하나가 1일 때 1을, 아니면 0을 낸다 [@Goodfellow2016]. 네 점 $(0, 0)$과 $(1, 1)$은 class 0, $(0, 1)$과 $(1, 0)$은 class 1이라 같은 class가 대각선으로 마주 보고, 어떤 직선을 그어도 한쪽에 두 class가 섞인다. Goodfellow 등은 이 네 점에 linear model(선형 모델)을 MSE로 맞추면 모든 점에서 0.5를 내는 해가 나오며, linear model은 XOR 함수를 표현하지 못한다고 보인다 [@Goodfellow2016].

연속값으로 같은 문제를 만든다. 정사각형 $[-1, 1]^2$에서 점을 고르게 뽑고, 두 좌표 가운데 정확히 하나가 양수이면 class 1로 둔다. 곧 $x_1x_2 < 0$이면 class 1이다. 앞 200개로 학습하고 뒤 1000개로 잰다. 같은 logistic regression을 원래 feature $(x_1, x_2)$와, 곱 $x_1x_2$를 셋째 feature로 더한 $(x_1, x_2, x_1x_2)$에 각각 돌린다.

```python
import numpy as np
np.set_printoptions(suppress=True)            # w를 지수 표기 없이 출력

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(1200, 2))
y = (X[:, 0] * X[:, 1] < 0).astype(int)       # XOR: 두 좌표 가운데 정확히 하나가 양수이면 class 1

def fit_and_test(F, eta=0.5, steps=2000):      # 앞 200개로 학습, 뒤 1000개로 test accuracy
    w, b = np.zeros(F.shape[1]), 0.0
    for _ in range(steps):
        r = 1 / (1 + np.exp(-(F[:200] @ w + b))) - y[:200]
        w, b = w - eta * F[:200].T @ r / 200, b - eta * r.mean()
    print(f"test accuracy {np.mean((F[200:] @ w + b > 0) == y[200:]):.3f}, w {w.round(2)}")

fit_and_test(X)                                # feature x1, x2
fit_and_test(np.c_[X, X[:, 0] * X[:, 1]])      # feature x1, x2, x1x2
```

```text
test accuracy 0.637, w [-0.32 -0.45]
test accuracy 0.988, w [  0.01   0.02 -16.33]
```

원래 feature만 쓰면 0.637이다. 같은 설정을 seed 0~4로 돌리면 0.453에서 0.637 사이였고, test의 class 1 비율은 0.490에서 0.533이었다. 그래서 모두 class 1로 답해도 0.49에서 0.53이 나온다. 그보다 조금 나은 seed도, 못한 seed도 있어서, 곱 feature를 더한 결과와 비교하면 직선 하나로는 이 데이터의 규칙을 거의 배우지 못한 셈이다. 곱 feature를 더하자 0.988이 되었고, seed 0~4에서도 0.944에서 0.988이었다.

학습한 weight가 까닭을 보여 준다. $x_1x_2$의 weight가 −16.33이고 나머지 둘은 0에 가깝다. 점수가 거의 $-16.33\,x_1x_2$라서 $x_1x_2 < 0$일 때 양수가 된다. feature 공간 $(x_1, x_2, x_1x_2)$에서 경계는 여전히 평면 하나다. 모델은 그대로 logistic regression이고, 바뀐 것은 모델에 준 feature다. 원래 평면 $(x_1, x_2)$로 돌아와 보면 그 경계는 두 좌표축이라 직선 하나가 아니다. Goodfellow 등도 XOR의 한 가지 해법으로, linear model이 해를 표현할 수 있는 다른 feature space를 배우는 모델을 쓰는 방법을 든다 [@Goodfellow2016]. 그 모델이 [4.2장 §4](../part04-deep-learning/04-02-neurons-mlp.md#4-쌓기-multilayer-perceptron)의 neural network(신경망)다.

> **주의** 곱 feature를 더한 학습 데이터는 $x_1x_2 = 0$이라는 평면으로 완전히 갈린다. 이렇게 학습 데이터가 linearly separable하면 maximum likelihood 해에서 weight의 크기가 무한대로 가고 심한 overfitting(과적합)이 생길 수 있다 [@Bishop2006]. 같은 설정에서 반복을 500번, 2000번, 8000번, 32000번으로 늘리자 $x_1x_2$의 weight가 −8.85, −16.33, −28.61, −48.98로 계속 커졌다. loss에 penalty를 더하는 regularization(규제)을 쓰면 이것을 피할 수 있다 [@Bishop2006]. regularization은 [3.5장 §5.2](03-05-overfitting-generalization.md#52-regularization과-weight-decay)에서 보았다.

모델에 넣을 feature를 사람이 뽑고 고르는 일을 feature engineering(특징 공학)이라 한다. [1.3장 §1](../part01-big-picture/01-03-model-lifecycle.md#1-ml-lifecycle-한눈에)에서 ML lifecycle(ML 수명 주기)의 한 단계로 이름만 보았고, 곱 feature 하나가 그 실제 예다. 많은 artificial intelligence(AI, 인공지능) task(과제)는 그 task에 맞는 feature를 설계해 뽑은 뒤 단순한 machine learning 알고리즘에 주면 풀린다 [@Goodfellow2016]. 그러나 많은 task에서는 어떤 feature를 뽑아야 하는지 알기 어렵다 [@Goodfellow2016]. 이 예에서는 데이터를 만든 규칙을 알았기에 곱을 떠올릴 수 있었다. [1.1장 §3.1](../part01-big-picture/01-01-ai-ml-dl.md#31-고전-machine-learning은-feature를-사람이-고른다)의 사진 속 바퀴를 pixel 값으로 기술하기 어렵다는 예가 반대 경우다.

logistic regression은 feature가 결과와 어떻게 관련되는지 배우지만, feature가 어떻게 정의되는지에는 영향을 줄 수 없다 [@Goodfellow2016]. 복잡한 task의 feature를 손으로 설계하는 데는 사람의 시간과 노력이 많이 들고, 연구 공동체 전체가 수십 년을 들이기도 한다 [@Goodfellow2016]. 표현 자체를 데이터에서 찾는 representation learning(표현 학습)으로 배운 표현은 사람이 설계한 표현보다 훨씬 나은 성능을 내는 경우가 많다 [@Goodfellow2016]. 어느 쪽을 고를지는 §7에서 정리한다.

## 4. decision tree

### 4.1 질문을 이어 붙인 모델

decision tree는 질문을 이어 붙여 예측한다. root node에서 「이 feature가 이 값 이하인가?」에 답해 예이면 왼쪽, 아니오이면 오른쪽 자식으로 내려가고, 더 내려갈 곳이 없는 leaf에 닿으면 그 leaf의 값을 낸다. decision tree는 classification과 regression에 쓰는 non-parametric(비모수) supervised learning 방법이고, 데이터 feature에서 단순한 결정 규칙을 배워 target을 예측한다 [@ScikitLearn2026d]. non-parametric의 뜻은 §6에서 본다.

```mermaid
flowchart TD
  R["x2 ≤ 1.5 ?"] -->|예| A["leaf: class 0<br/>(class 0 둘)"]
  R -->|아니오| N["x1 ≤ 2.5 ?"]
  N -->|예| B["leaf: class 0<br/>(class 0 둘, class 1 하나)"]
  N -->|아니오| C["leaf: class 1<br/>(class 1 셋)"]
```

그림: §4.2의 점 8개로 키운 깊이 2 tree. `tree.py`가 고른 질문 그대로다. leaf는 그 영역에 든 학습 예제에서 가장 많은 class를 답한다.

점 $(3, 3)$이 오면 $x_2 \le 1.5$가 아니므로 오른쪽으로, $x_1 \le 2.5$도 아니므로 다시 오른쪽으로 가서 class 1을 답한다. 각 node는 입력 공간의 한 영역에 대응하고, 내부 node는 보통 축에 평행한 cut으로 그 영역을 자식마다 나눈다 [@Goodfellow2016]. leaf와 영역은 일대일로 대응하고, leaf는 영역의 모든 점에 같은 출력을 준다 [@Goodfellow2016]. 그래서 tree는 입력 공간을 축에 평행한 모서리를 가진 직육면체 영역으로 나누고, 영역마다 상수 같은 단순한 모델을 둔다 [@Bishop2006]. 입력이 2차원이면 영역은 직사각형이다. 위 tree는 평면을 $x_2 \le 1.5$인 띠, 그 위의 $x_1 \le 2.5$인 쪽, 나머지 셋으로 나눈다.

### 4.2 좋은 질문 재기: Gini impurity와 information gain

좋은 질문은 자식 node를 한 class에 가깝게 만든다. node가 얼마나 섞였는지를 재는 값을 impurity(불순도)라 한다. classification tree에서 흔히 쓰는 것이 Gini impurity다 [@ScikitLearn2026d].

$$G = \sum_{k} p_k(1 - p_k) = 1 - \sum_{k} p_k^2$$

$p_k$는 그 node에 든 예제 가운데 class $k$의 비율이다. Bishop과 scikit-learn 문서는 Gini를 가운데 꼴로 적는다 [@Bishop2006; @ScikitLearn2026d]. $\sum_k p_k = 1$이므로 $\sum_k p_k - \sum_k p_k^2$가 오른쪽 꼴이 된다. 한 class뿐이면 0이고, class 둘이 반반이면 $1 - 0.25 - 0.25 = 0.5$로 가장 크다. Bishop은 Gini와 함께 흔히 쓰는 척도로 $-\sum_k p_k \log p_k$를 들고 이것을 cross-entropy(교차 엔트로피)라 부른다 [@Bishop2006]. 이 값은 두 distribution(분포) 사이에서 재는 [2.4장 §3](../part02-math-and-tools/02-04-information-theory.md#3-cross-entropy)의 cross-entropy가 아니라 node 하나의 class 비율로 계산하므로, [2.4장 §2](../part02-math-and-tools/02-04-information-theory.md#2-entropy)의 entropy와 같은 식이다. 이 장은 이것을 entropy라 부른다. class가 둘일 때 한 class의 비율을 $p$라 하면, Gini와 entropy는 모두 $p = 0$과 $p = 1$에서 0, $p = 0.5$에서 가장 크며, 한 class의 비율이 높은 영역을 만들도록 이끈다 [@Bishop2006].

질문 하나로 node의 예제를 두 자식으로 나누는 것을 split이라 한다. 질문 하나가 $n$개인 node를 왼쪽 $n_L$개, 오른쪽 $n_R$개로 나누면, 두 자식의 impurity를 예제 수의 비율로 가중해 더한다.

$$G_{\text{split}} = \frac{n_L}{n}G_L + \frac{n_R}{n}G_R$$

$G_L$과 $G_R$는 왼쪽과 오른쪽 자식의 Gini다. scikit-learn은 이 값을 가장 작게 하는 질문을 고른다 [@ScikitLearn2026d]. 부모의 $G$는 질문과 상관없으므로, $G - G_{\text{split}}$, 곧 impurity가 줄어드는 양이 가장 큰 질문을 고르는 것과 같다.

![점 8개를 두 질문으로 나눈 그림](../figures/03-09-gini-splits.svg)

그림: class 0 넷(원)과 class 1 넷(네모). 질문 A는 4개씩 3:1과 1:3으로, 질문 B는 2개와 6개로 나눈다.

손으로 계산한다. root는 4:4라 Gini가 0.5다.

| 질문 | 왼쪽(class 0 : 1) | 오른쪽(class 0 : 1) | 자식의 Gini | $G_{\text{split}}$ | 감소 |
|---|---|---|---|---|---|
| A: $x_1 \le 2.5$ | 3:1 | 1:3 | 0.375, 0.375 | 0.375 | 0.125 |
| B: $x_2 \le 1.5$ | 2:0 | 2:4 | 0, 0.444 | 0.333 | 0.167 |

3:1인 node의 Gini는 $1 - (3/4)^2 - (1/4)^2 = 0.375$다. 2:4인 node는 $1 - (1/3)^2 - (2/3)^2 = 4/9 \approx 0.444$이고, 8개 가운데 6개라 $G_{\text{split}} = (6/8) \times (4/9) = 1/3$이다. B가 더 많이 줄인다. 왼쪽 자식이 두 개뿐이어도 한 class로 완전히 갈렸기 때문이다.

misclassification rate(오분류율)로 재면 이 차이가 보이지 않는다. 자식마다 많은 class로 답하면 A는 양쪽에서 하나씩, B는 오른쪽에서 둘을 틀려 둘 다 8개 가운데 2개, 0.25다. Bishop은 Gini와 entropy가 node의 확률에 더 민감해서 tree를 키울 때 misclassification rate보다 나은 척도라고 쓴다 [@Bishop2006].

Gini 대신 [2.4장 §2](../part02-math-and-tools/02-04-information-theory.md#2-entropy)의 entropy를 쓸 수도 있다. Mitchell의 교과서는 entropy를 예제 모음의 (불)순도를 나타내는 척도로 쓴다 [@Mitchell1997]. 모든 예제가 같은 class이면 entropy는 0이고, class 둘이 같은 수이면 1이다 [@Mitchell1997]. Mitchell은 밑이 2인 $\log_2$를 쓰고, $0 \log_2 0$은 0으로 정한다 [@Mitchell1997]. 밑을 바꾸면 모든 entropy 값에 같은 상수가 곱해질 뿐이라 어느 질문이 나은지는 그대로다. [2.4장 §2](../part02-math-and-tools/02-04-information-theory.md#2-entropy)에서 공정한 동전의 entropy가 0.693 nat이자 1 bit였던 것과 같다. 질문으로 나눴을 때 기대되는 entropy의 감소량을 information gain(정보 이득)이라 한다 [@Mitchell1997].

$$\mathrm{Gain}(S, A) = H(S) - \sum_{v} \frac{|S_v|}{|S|}H(S_v)$$

$S$는 node에 든 예제 집합, $A$는 질문, $S_v$는 질문의 답이 $v$인 예제들, $H$는 $\log_2$로 계산한 entropy다. 둘째 항은 나눈 부분 집합들의 entropy를 각 부분 집합에 든 예제의 비율로 가중해 더한 값이다 [@Mitchell1997]. Gini의 감소량과 같은 모양이다. ID3 알고리즘은 tree를 키우는 단계마다 information gain으로 후보 질문 가운데 하나를 고른다 [@Mitchell1997]. 점 8개에서 질문 A는 자식 entropy의 가중합이 0.811이라 information gain이 $1 - 0.811 = 0.189$이고, 질문 B는 $1 - (6/8) \times 0.918 = 0.311$이다. entropy로 재도 B다.

코드로는 feature마다 값을 정렬하고, 자를 수 있는 모든 자리의 class별 수를 누적합으로 한 번에 센다. 후보 threshold는 정렬한 서로 다른 값들의 중점이다.

```python
import numpy as np

def gini(counts):                              # class별 수(..., K)에서 1 - sum p_k^2
    p = counts / np.maximum(counts.sum(-1, keepdims=True), 1)
    return 1.0 - (p ** 2).sum(-1)

def best_split(x, Y):                          # feature 하나 x(n,), one-hot 정답 Y(n, K)
    order = np.argsort(x, kind="stable")
    xs, Ys = x[order], Y[order]
    left = np.cumsum(Ys, axis=0)[:-1]          # i번째 뒤에서 자르면 왼쪽 class별 수
    right = Ys.sum(0) - left                   # 오른쪽 class별 수
    n_left, n = np.arange(1, len(xs)), len(xs)
    score = (n_left * gini(left) + (n - n_left) * gini(right)) / n
    score[xs[:-1] == xs[1:]] = np.inf          # 같은 값 사이에서는 자를 수 없다
    i = int(np.argmin(score))
    return round(float(score[i]), 4), float((xs[i] + xs[i + 1]) / 2)   # 중점을 threshold로

X = np.array([[1, 3], [2, 1], [2, 4], [4, 1], [1, 2], [3, 2], [3, 4], [4, 3]], dtype=float)
Y = np.eye(2)[[0, 0, 0, 0, 1, 1, 1, 1]]        # 앞 넷은 class 0, 뒤 넷은 class 1
print("x1:", best_split(X[:, 0], Y), " x2:", best_split(X[:, 1], Y))
```

```text
x1: (0.375, 2.5)  x2: (0.3333, 1.5)
```

$x_1$에서 가장 좋은 질문은 A, $x_2$에서 가장 좋은 질문은 B이고, 손 계산과 값이 같다. `tree.py`의 `best_split`은 이 함수에 자를 곳이 없을 때의 처리를 더하고 출력용 반올림을 뺀 것이다.

> **핵심** decision tree는 node마다 모든 feature와 모든 threshold를 시험해, 두 자식의 impurity를 예제 수로 가중한 값이 가장 작은 질문을 고른다. Gini impurity와 entropy는 node가 한 class일 때 0이고, 섞일수록 크다.

### 4.3 tree를 키우는 법

질문 하나를 고르는 법을 알았으니 tree 전체를 정해야 한다. 최적의 decision tree를 배우는 문제는 여러 최적성 기준에서 NP-complete로 알려져 있다 [@ScikitLearn2026d]. 그래서 실제 알고리즘은 node마다 그 자리에서 가장 좋은 결정을 하는 greedy 방식에 기대고, 전역 최적을 보장하지 못한다 [@ScikitLearn2026d]. Bishop도 가능한 tree가 조합적으로 많아 최적 구조를 찾는 것은 보통 계산할 수 없으므로, root node 하나에서 시작해 node를 하나씩 더하는 greedy optimization(최적화)을 쓴다고 적는다 [@Bishop2006]. node마다 나눌 영역·입력 변수·threshold는 모든 후보를 빠짐없이 시험해 효율적으로 고를 수 있다 [@Bishop2006].

scikit-learn의 기본 방식은 모든 feature와, 정렬한 서로 다른 feature 값들의 중점인 모든 threshold를 greedy하게 빠짐없이 시험한다 [@ScikitLearn2026d]. 고른 질문으로 node를 나누고, 두 자식에서 같은 일을 반복한다. 최대 깊이에 닿거나, node의 예제 수가 정한 최솟값보다 작거나, impurity의 감소가 정한 값보다 작으면 멈춘다 [@ScikitLearn2026d]. ID3는 앞선 선택을 다시 고려하지 않는다 [@Mitchell1997]. 위에서 고른 질문은 아래가 어떻게 되든 그대로 남는다.

`tree.py`는 이 절차를 따른다. 한 class뿐인 node는 나누지 않는다. 그런 node는 Gini가 0이라 더 줄일 것이 없다. 섞인 node는 깊이 제한에 닿지 않았고 자를 곳이 있으면 나눈다. 그래서 깊이를 제한하지 않으면, 입력이 같은데 class가 다른 예제가 없는 한 모든 leaf가 한 class가 될 때까지 자란다. ID3도 tree가 학습 예제를 모두 맞히거나 쓸 feature(Mitchell은 attribute라 부른다)가 남지 않을 때까지 키운다 [@Mitchell1997]. `tree.py`를 직접 실행하면 이 두 극단을 확인한다. 한 class뿐인 데이터로 학습하면 node가 root 하나뿐이다. 입력과 상관없는 무작위 label(라벨) 200개로 학습해도 학습 accuracy가 1.0이고, 이때 leaf는 79개, 깊이는 21이었다.

> **표준과 관례** tree를 키우는 알고리즘에는 이름이 여럿 있다. ID3(Iterative Dichotomiser 3)는 1986년 Ross Quinlan이 개발했고, node마다 categorical feature 가운데 information gain이 가장 큰 것을 골라 갈림길이 여럿인 tree를 만든다 [@ScikitLearn2026d]. CART(Classification and Regression Trees)는 수치 target, 곧 regression도 지원하고, feature와 threshold로 node마다 둘로 나누는 binary tree를 만든다 [@ScikitLearn2026d]. scikit-learn은 CART를 개선한 버전을 쓰고, 지금은 categorical 변수를 지원하지 않는다 [@ScikitLearn2026d]. Bishop이 다루는 tree도 CART다 [@Bishop2006]. 이 장의 `tree.py`는 CART처럼 수치 feature를 threshold로 둘로 나눈다.

### 4.4 깊이는 hyperparameter다

tree가 깊을수록 결정 규칙이 복잡해지고 모델이 데이터에 더 맞는다 [@ScikitLearn2026d]. 깊이는 학습이 정하지 않고 학습 전에 사람이 정하므로 [3.1장 §4](03-01-model-loss-optimization.md#4-parameter와-hyperparameter)의 hyperparameter(하이퍼파라미터)다. 두 반달 데이터에서 깊이를 바꿔 본다(`compare.py`, seed 0~4의 평균 ± standard deviation).

| 깊이 | 학습 accuracy | test accuracy | test F1 |
|---|---|---|---|
| 1 | 0.836 ± 0.041 | 0.768 ± 0.036 | 0.739 ± 0.076 |
| 3 | 0.922 ± 0.022 | 0.879 ± 0.004 | 0.875 ± 0.007 |
| 제한 없음 | 1.000 ± 0.000 | 0.878 ± 0.016 | 0.878 ± 0.017 |

깊이 1은 질문 하나뿐이라 학습 데이터에서도 0.836이다. [3.5장 §2.1](03-05-overfitting-generalization.md#21-두-가지-실패)의 underfitting(과소적합)이다. 깊이를 제한하지 않으면 다섯 seed 모두 학습 accuracy가 1.0이지만, test accuracy는 깊이 3과 같은 수준이고 seed에 따른 흔들림은 0.016으로 깊이 3의 0.004보다 크다. seed 0의 깊이 무제한 tree는 leaf가 34개, 깊이가 10이었다. 학습 데이터의 noise까지 맞춘 overfitting이다. decision tree 학습기는 새 데이터에 잘 맞지 않는 지나치게 복잡한 tree를 만들 수 있고, 그래서 pruning(가지치기), leaf의 최소 예제 수, 최대 깊이 같은 제한이 필요하다 [@ScikitLearn2026d]. 깊이는 [3.5장 §2.3](03-05-overfitting-generalization.md#23-capacity)의 capacity(용량)를 정하는 손잡이이고, 실제로 고를 때는 [3.4장](03-04-data-splits.md#1-셋의-역할)대로 validation set(검증 세트)으로 고른다.

깊이를 정하지 않고 크게 키운 뒤 잘라 내는 방법도 있다. node를 더할 때 오차가 조금밖에 줄지 않는다고 멈추면, 몇 번 더 나눈 뒤에 올 큰 감소를 놓칠 수 있다 [@Bishop2006]. 그래서 큰 tree를 키운 뒤 오차와 leaf 수를 맞바꾸는 기준으로 pruning하는 것이 흔한 관행이다 [@Bishop2006]. scikit-learn 문서는 실무 팁으로 처음에는 최대 깊이 3으로 tree가 데이터에 어떻게 맞는지 보고 깊이를 늘리라고 권한다 [@ScikitLearn2026d]. 한 단계 깊어질 때마다 tree를 채우는 데 필요한 예제 수가 두 배가 된다는 까닭이다 [@ScikitLearn2026d].

### 4.5 tree의 성질

**feature 크기를 맞출 필요가 없다.** decision tree는 데이터 준비가 거의 필요 없고, 다른 기법은 흔히 data normalization(정규화)이 필요하다 [@ScikitLearn2026d]. 질문이 feature 하나의 대소만 보므로, 한 feature에 양수를 곱해도 같은 순서로 나뉘고 threshold만 같은 배율로 바뀐다. `compare.py`에서 $x_1$을 1000배 하자 깊이 무제한 tree의 test accuracy는 0.849 그대로였다(seed 0). §6의 k-nearest neighbors는 같은 변환에서 0.924가 0.714로 떨어졌다.

**경계가 축에 평행한 계단이다.** split이 feature 축에 평행하므로, 가장 좋은 decision boundary가 축과 45도를 이루면 축에 평행한 split이 많이 필요하다 [@Bishop2006]. Goodfellow 등은 positive class가 $x_2 > x_1$인 곳인 문제를 예로 든다. 이 경계는 logistic regression에게는 쉽지만, decision tree는 축에 평행하지 않은 경계를 많은 node로 계단처럼 근사해야 한다 [@Goodfellow2016]. §5.6의 그림에서 tree의 경계가 계단인 것도 이 때문이다.

**예측이 매끄럽지 않다.** tree의 예측은 매끄럽거나 연속이 아닌 piecewise constant 근사라서 extrapolation(외삽)에 약하다 [@ScikitLearn2026d]. regression tree는 split 경계에서 끊기는 계단 모양의 예측을 낸다 [@Bishop2006]. 학습 데이터의 범위 밖의 점도 가장자리 영역 가운데 하나에 들므로, 그 영역 leaf의 값이 그대로 나온다.

**데이터가 조금 바뀌면 다른 tree가 된다.** 학습된 tree 구조는 데이터의 세부에 아주 민감해서, 학습 데이터가 조금 바뀌어도 아주 다른 split이 나올 수 있다 [@Bishop2006]. scikit-learn 문서도 이 불안정성을 단점으로 들고, ensemble 안에서 쓰면 이 문제가 줄어든다고 적는다 [@ScikitLearn2026d]. 이것이 §5의 출발점이다.

## 5. ensemble: bagging·random forest·boosting

### 5.1 왜 모으나

ensemble method는 한 학습 알고리즘으로 만든 모델 여러 개의 예측을 합쳐, 모델 하나보다 generalization(일반화)과 robustness를 높인다 [@ScikitLearn2026d]. 여러 모델을 따로 학습하고 test 예제의 출력을 모든 모델이 투표하게 하는 일반 전략을 model averaging이라 하고, 이 전략을 쓰는 기법을 ensemble method라 한다 [@Goodfellow2016]. model averaging이 통하는 까닭은 서로 다른 모델이 test set(테스트 세트)에서 보통 같은 오류를 모두 똑같이 내지는 않기 때문이다 [@Goodfellow2016].

얼마나 나아지는지는 모델들의 오차가 얼마나 함께 움직이는지에 달렸다. 이것을 재는 값이 covariance(공분산)다.

$$\mathrm{Cov}(X, Y) = \mathbb{E}\big[(X - \mathbb{E}[X])(Y - \mathbb{E}[Y])\big]$$

$X$와 $Y$는 random variable(확률 변수)이고 $\mathbb{E}$는 [2.3장 §4.1](../part02-math-and-tools/02-03-probability-statistics.md#41-expectation-확률로-가중한-평균)의 expectation(기댓값)이다. covariance는 두 값이 선형으로 얼마나 관련되는지와 두 변수의 크기를 함께 나타낸다 [@Goodfellow2016]. 양수이면 두 변수가 동시에 큰 값을 갖는 경향이 있고, 음수이면 한쪽이 클 때 다른 쪽이 작은 경향이 있다 [@Goodfellow2016]. 자기 자신과의 covariance는 variance(분산)다 [@Goodfellow2016]. independent한 두 변수의 covariance는 0이지만, covariance가 0이어도 비선형으로 의존할 수는 있다 [@Goodfellow2016].

[2.3장 §4.3](../part02-math-and-tools/02-03-probability-statistics.md#43-variance의-두-규칙)에서 independent한 변수의 합은 variance가 더해진다고 했다. 일반적으로는 다음 식이 성립한다.

$$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$

independent하면 마지막 항이 0이라 그 규칙이 된다. 같은 절에서 주사위 눈 $X$를 자기 자신과 더한 $X + X$의 variance가 $\mathrm{Var}(X)$의 두 배가 아니라 네 배였던 것은 $\mathrm{Cov}(X, X) = \mathrm{Var}(X)$가 마지막 항으로 들어오기 때문이다.

모델 $k$개의 예측을 평균한다고 하자. Goodfellow 등은 regression 모델 $k$개의 오차 $\epsilon_i$가 평균 0인 multivariate normal distribution(다변량 정규 분포)을 따르고, 모든 모델에서 variance가 $\mathbb{E}[\epsilon_i^2] = v$, 두 모델 사이의 covariance가 $\mathbb{E}[\epsilon_i\epsilon_j] = c$라고 가정한다. 이때 평균 예측의 기대 제곱 오차는 다음과 같다 [@Goodfellow2016].

$$\mathbb{E}\Big[\Big(\frac{1}{k}\sum_{i=1}^{k}\epsilon_i\Big)^2\Big] = \frac{1}{k}v + \frac{k - 1}{k}c$$

오차가 완전히 상관되어 $c = v$이면 값이 $v$ 그대로라 model averaging이 전혀 도움이 되지 않는다 [@Goodfellow2016]. 오차가 완전히 무상관이어서 $c = 0$이면 $v/k$로 ensemble 크기에 반비례한다 [@Goodfellow2016]. $v = 1$, $k = 10$으로 넣으면 $c = 0$일 때 0.1, $c = 0.5$일 때 0.55, $c = 1$일 때 1이다. 이 가정대로 오차를 뽑아 20만 번 평균한 시뮬레이션도 0.0998, 0.5467, 1.0030으로 식과 맞았다. $k$를 키우면 첫 항은 0으로 가지만 둘째 항은 $c$로 남는다. $c = 0.5$이면 $k = 1000$에서도 0.5005다. 모델을 많이 모으는 것만으로는 부족하고, 서로 다르게 틀리는 모델을 모아야 한다.

이 가정 아래에서 ensemble은 평균적으로 구성원 어느 것보다 못하지 않고, 구성원의 오류가 independent하면 구성원보다 훨씬 낫다 [@Goodfellow2016]. Bishop도 regression에서 개별 모델들의 예측을 평균한 committee의 기대 제곱 오차가 구성 모델들의 기대 제곱 오차의 평균을 넘지 않는다고 적는다 [@Bishop2006]. 다만 실제로는 모델들의 오차가 보통 높게 상관되어 있어 줄어드는 폭이 대개 작다 [@Bishop2006]. 아래의 bagging과 random forest는 $c$를 낮추는 방법이다.

### 5.2 bagging

같은 데이터로 같은 알고리즘을 여러 번 돌리면 같은 tree가 나온다. 다른 모델을 얻으려면 데이터를 다르게 줘야 한다. dataset은 하나뿐이므로, 그 하나에서 여러 dataset을 만든다.

bagging은 원래 dataset과 예제 수가 같은 dataset $k$개를 복원 추출로 만든다 [@Goodfellow2016]. 그래서 각 dataset은 원래 예제 일부가 빠지고 몇몇이 중복된다 [@Goodfellow2016]. 모델 $i$는 dataset $i$로 학습한다 [@Goodfellow2016]. 이 복원 추출이 [3.6장 §8.2](03-06-evaluation-design.md#82-공식이-없는-metric-bootstrap)의 bootstrap이다. 3.6장에서는 다시 뽑은 test set마다 점수를 다시 계산해 그 흔들림을 쟀고, 여기서는 다시 뽑은 학습 데이터마다 모델을 하나씩 학습한다. 예제가 $m$개일 때 새 dataset에서 빠지는 예제의 비율은 $(1 - 1/m)^m$이고, $m$이 커지면 $1/e$로 다가간다 [@Goodfellow2016]. $m = 200$이면 0.367이고, `ensembles.py`로 200번 뽑아 센 평균도 0.366이었다.

Breiman은 bagging predictors를 predictor의 여러 버전을 만들어 합친 predictor를 얻는 방법으로 정의했다 [@Breiman1996]. 수치를 예측할 때는 버전들을 평균하고, class를 예측할 때는 다수결로 합친다 [@Breiman1996]. 여러 버전은 학습 데이터의 bootstrap 복제본을 만들어 각각을 새 학습 데이터로 써서 얻는다 [@Breiman1996]. 이름 bagging은 bootstrap aggregating, 곧 bootstrap으로 모은다는 뜻이다 [@Bishop2006].

bagging이 효과를 보는 핵심은 예측 방법의 불안정성이다. 학습 데이터를 조금 바꿨을 때 만들어지는 predictor가 크게 바뀌면 bagging이 accuracy를 높일 수 있다 [@Breiman1996]. Breiman은 앞선 연구에서 neural net, classification·regression tree, linear regression의 subset selection은 불안정하고 k-nearest neighbor 방법은 안정하다고 지적했다고 쓴다 [@Breiman1996]. 그 논문의 여러 dataset에서 classification tree를 bagging하자 test set의 misclassification rate가 dataset에 따라 원래 값의 6%에서 77%만큼 줄었다 [@Breiman1996]. §4.5에서 본 tree의 불안정성이 bagging에서는 장점이 된다. scikit-learn 문서도 bagging을 기본 모델의 variance를 줄이는 방법으로 소개하고, 완전히 키운 decision tree처럼 강하고 복잡한 모델에서 가장 잘 듣는다고 적는다 [@ScikitLearn2026d].

### 5.3 random forest

bootstrap만으로는 tree들이 여전히 비슷할 수 있다. 같은 데이터에서 가장 좋은 질문은 bootstrap sample이 달라도 자주 같기 때문이다. random forest는 여기에 무작위를 하나 더 넣는다.

Breiman은 random forest를 tree 구조 classifier(분류기)들의 모음으로 정의했다. 각 tree는 independent하고 같은 distribution에서 뽑은 random vector에 의존하고, 입력에서 가장 많이 나온 class에 한 표씩 던진다 [@Breiman2001]. random feature(무작위 feature)를 쓰는 random forest 가운데 그가 든 가장 단순한 것은 node마다 나눌 입력 변수 몇 개를 무작위로 고르고, CART 방법으로 tree를 pruning 없이 최대 크기까지 키운다 [@Breiman2001]. scikit-learn의 random forest도 각 tree를 학습 데이터에서 복원 추출한 bootstrap sample로 만들고, 나눌 때 feature의 무작위 부분 집합만 고려한다 [@ScikitLearn2026d]. 부분 집합의 크기는 `max_features`로 정한다 [@ScikitLearn2026d].

두 무작위의 목적은 forest의 variance를 줄이는 것이다 [@ScikitLearn2026d]. 개별 decision tree는 variance가 크고 overfitting하기 쉽다 [@ScikitLearn2026d]. 무작위로 예측 오류가 어느 정도 서로 다른 tree들을 평균하면 일부 오류가 상쇄된다 [@ScikitLearn2026d]. §5.1의 식으로 말하면 $c$를 낮추는 일이다. Breiman도 forest의 generalization error(일반화 오차)가 개별 tree의 강도와 tree 사이의 상관에 달려 있다고 보였다 [@Breiman2001]. 대가도 있다. random forest는 다양한 tree를 합쳐 variance를 줄이는 대신 bias가 조금 늘 때가 있고, 실제로는 variance 감소가 커서 전체적으로 더 나은 모델이 되는 경우가 많다 [@ScikitLearn2026d]. 여기서 bias와 variance는 [3.5장 §4.2](03-05-overfitting-generalization.md#42-예측의-bias와-variance)의 뜻이다.

`max_features`가 작을수록 variance는 더 줄고 bias는 더 는다 [@ScikitLearn2026d]. scikit-learn 문서가 실험으로 얻은 좋은 기본값으로 드는 것은 regression에서 모든 feature, classification에서 feature 수의 제곱근 크기의 부분 집합이다 [@ScikitLearn2026d]. 모든 feature를 쓰면 bagging한 tree와 같다 [@ScikitLearn2026d]. 이 장의 데이터는 feature가 2개라 $\sqrt{2}$를 내림한 1개를 쓴다. node마다 $x_1$과 $x_2$ 가운데 하나를 무작위로 골라 그 feature로만 나눈다.

> **표준과 관례** Breiman의 원 정의는 tree마다 class 하나에 표를 던진다 [@Breiman2001]. scikit-learn의 구현은 이와 달리 classifier들의 확률 예측을 평균해 합친다 [@ScikitLearn2026d]. 이 장의 `ensembles.py`는 원 정의처럼 다수결을 쓴다. 깊이를 제한하지 않은 tree는 leaf가 한 class라 두 방식이 거의 같지만, 얕은 tree를 모을 때는 결과가 다를 수 있다.

### 5.4 boosting

bagging의 tree들은 서로를 모른 채 나란히 학습한다. boosting은 차례로 학습해 앞 모델의 결과를 다음 모델에 반영한다.

boosting은 base classifier 여럿을 합쳐 어느 base classifier보다 훨씬 나을 수 있는 committee를 만드는 기법이다 [@Bishop2006]. base classifier가 무작위로 고르는 것보다 조금 나은 정도여도 좋은 결과를 낼 수 있어, base classifier를 weak learner(약한 학습기)라고도 부른다 [@Bishop2006]. bagging 같은 방법과 다른 핵심은 base classifier를 차례로 학습한다는 것이다 [@Bishop2006]. 각 classifier는 앞 classifier들의 성능에 따라 예제마다 비중을 달리한 데이터로 학습하고, 앞에서 틀린 예제에 더 큰 비중을 준다 [@Bishop2006]. 모든 classifier를 학습한 뒤에는 가중 다수결로 예측을 합친다 [@Bishop2006].

2006년에 나온 Bishop의 교과서는 가장 널리 쓰이는 boosting 알고리즘으로 AdaBoost(adaptive boosting)를 들고, Freund와 Schapire가 개발했다고 적는다 [@Bishop2006]. scikit-learn 문서는 AdaBoost를 이렇게 설명한다. 작은 decision tree처럼 무작위 추측보다 조금 나은 weak learner를, 반복해서 바꾼 데이터에 차례로 맞춘다. 처음에는 모든 예제의 weight가 $1/m$이고, 앞 단계에서 틀린 예제의 weight는 키우고 맞힌 예제의 weight는 줄인다. 그래서 맞히기 어려운 예제의 영향이 점점 커진다 [@ScikitLearn2026d]. 여기서 weight는 예제마다 loss에 곱하는 비중이고 모델의 weight와는 다르다. boosting은 원래 classification용으로 설계됐지만 regression으로도 넓힐 수 있다 [@Bishop2006].

bagging과 boosting은 노리는 것이 다르다. Goodfellow 등은 모든 ensemble 기법이 개별 모델보다 regularize된 ensemble을 만들려는 것은 아니라고 쓴다. boosting은 개별 모델보다 capacity가 큰 ensemble을 만든다 [@Goodfellow2016]. scikit-learn 문서는 bagging이 완전히 키운 tree 같은 강하고 복잡한 모델에서, boosting이 얕은 tree 같은 약한 모델에서 보통 가장 잘 듣는다고 적는다 [@ScikitLearn2026d]. random forest는 보통 개별로는 overfitting하는 깊은 tree를 쓰고, boosting은 개별로는 underfitting하는 얕은 tree를 쓴다 [@ScikitLearn2026d].

```mermaid
flowchart TD
  subgraph B["bagging·random forest: 나란히"]
    D1["학습 데이터"] --> S1["bootstrap sample 1"] --> T1["깊은 tree 1"]
    D1 --> S2["bootstrap sample 2"] --> T2["깊은 tree 2"]
    D1 --> S3["bootstrap sample k"] --> T3["깊은 tree k"]
    T1 --> V["투표나 평균"]
    T2 --> V
    T3 --> V
  end
  subgraph G["boosting: 차례로"]
    E1["학습 데이터"] --> H1["얕은 tree 1"]
    H1 -->|"틀린 것·남은 오차"| H2["얕은 tree 2"]
    H2 -->|"틀린 것·남은 오차"| H3["얕은 tree M"]
    H1 --> W["가중 합"]
    H2 --> W
    H3 --> W
  end
```

그림: bagging과 random forest는 bootstrap sample마다 깊은 tree를 따로 키워 합친다. boosting은 앞 tree가 남긴 오차를 보고 다음 얕은 tree를 맞추며, tree들을 가중해 더한다.

### 5.5 gradient boosting

gradient boosting(그레이디언트 부스팅)은 「앞 모델이 틀린 것」을 loss의 gradient로 정한다. scikit-learn 문서는 gradient tree boosting을 boosting을 미분 가능한 임의의 loss function으로 넓힌 것으로 소개하며 Friedman(2001)을 든다 [@ScikitLearn2026d]. 같은 문서는 이것을 regression과 classification 모두, 특히 tabular 데이터에 뛰어난 모델로 소개한다 [@ScikitLearn2026d].

예측은 weak learner $h_t$들의 합이다 [@ScikitLearn2026d].

$$F_T(\mathbf{x}) = F_0 + \sum_{t=1}^{T} h_t(\mathbf{x})$$

$F_0$은 처음 예측, $t$는 단계 순번, $T$는 weak learner의 수다. weak learner로는 크기를 정해 둔 작은 regression tree를 쓴다 [@ScikitLearn2026d]. tree를 $F_t = F_{t-1} + h_t$처럼 하나씩 greedy하게 더하고, 새 tree는 앞 ensemble에 더했을 때 loss의 합이 가장 작아지도록 맞춘다 [@ScikitLearn2026d]. 처음 모델 $F_0$은 loss를 가장 작게 하는 상수이고, least-squares loss에서는 target 값의 평균이다 [@ScikitLearn2026d].

새 tree를 어떻게 맞출까. 예측 $F$를 작은 $h$만큼 바꾸면 예제 하나의 loss $L$은 [2.2장 §2.1](../part02-math-and-tools/02-02-derivatives-gradients.md#21-정의와-직관)의 $f(x + \epsilon) \approx f(x) + \epsilon f'(x)$처럼 대략 $\frac{\partial L}{\partial F}h$만큼 변하므로, $h$를 음의 gradient 쪽으로 두면 loss가 준다. 이런 근사를 1차 Taylor 근사라 한다. 그래서 새 tree는 예제마다 loss의 $F$에 대한 음의 gradient를 예측하도록 맞추면 된다 [@ScikitLearn2026d]. 이 과정은 함수 공간에서 하는 일종의 gradient descent로 볼 수 있다 [@ScikitLearn2026d]. [3.1장 §3](03-01-model-loss-optimization.md#3-gradient-descent-내려가는-절차)의 gradient descent는 parameter를 음의 gradient 쪽으로 옮겼고, gradient boosting은 예측 $F$를 음의 gradient 쪽으로 옮기는 tree를 더한다.

squared loss로 계산해 본다. 예제 하나의 loss를 $L = \frac{1}{2}(y - F)^2$으로 두면 [2.2장 §2.3](../part02-math-and-tools/02-02-derivatives-gradients.md#23-자주-쓰는-규칙)의 규칙과 chain rule로 $\partial L/\partial F = -(y - F)$다. 음의 gradient $y - F$는 [3.2장 §4.1](03-02-build-linear-regression.md#41-chain-rule로-유도하기)의 residual $F - y$(예측 − 정답)의 부호를 바꾼 값, 곧 정답에서 지금 예측을 뺀 값이다. 그래서 squared loss의 gradient boosting은 매번 지금까지 남은 오차 $y - F$에 새 tree를 맞춘다. 앞 모델들이 틀린 만큼을 다음 tree가 맞추는 것이다.

1차원 regression으로 두 걸음을 손으로 간다. 입력 $x = 1, 2, 3, 4$에 정답 $y = 1, 1, 3, 5$이고, weak learner는 깊이 1인 tree, 곧 질문 하나에 leaf가 둘인 decision stump다. 이 손 계산에서는 tree의 예측을 줄이지 않고 그대로 더한다.

1. $F_0$은 평균 2.5다. 음의 gradient $y - F_0$은 $(-1.5, -1.5, 0.5, 2.5)$이고 MSE는 2.75다.
2. 음의 gradient에 stump를 맞춘다. 후보 질문 $x \le 1.5$, $x \le 2.5$, $x \le 3.5$의 제곱 오차 합은 8, 2, 8/3이다. $x \le 2.5$를 고르고, leaf는 각 쪽 음의 gradient의 평균 −1.5와 1.5다. 더하면 $F_1 = (1, 1, 4, 4)$, 음의 gradient는 $(0, 0, -1, 1)$, MSE는 0.5다.
3. 다시 음의 gradient에 stump를 맞춘다. 제곱 오차 합은 2, 2, 2/3이라 $x \le 3.5$를 고르고, leaf는 $-1/3$과 1이다. 더하면 $F_2 = (2/3, 2/3, 11/3, 5)$, 음의 gradient는 $(1/3, 1/3, -2/3, 0)$, MSE는 $1/6 \approx 0.167$이다.

stump 두 개로 MSE가 2.75에서 0.5, 0.167로 줄었다. `ensembles.py`를 직접 실행하면 같은 데이터로 이 두 걸음을 돌려 같은 질문과 값을 출력한다.

실제 구현은 tree의 기여를 줄여서 더한다. Friedman의 shrinkage는 각 weak learner의 기여를 상수 $\nu$로 줄여 $F_t = F_{t-1} + \nu h_t$로 더하고, $\nu$가 gradient descent의 걸음 길이를 줄이므로 learning rate라고도 부른다 [@ScikitLearn2026d]. learning rate가 작을수록 같은 training error(학습 오차)를 얻는 데 weak learner가 더 많이 필요하다 [@ScikitLearn2026d]. 실험에서는 작은 learning rate가 test error에 유리하고, learning rate를 0.1 이하로 두고 weak learner 수를 early stopping(조기 종료)이 걸릴 만큼 크게 잡으라는 권고가 있다 [@ScikitLearn2026d].

classification에서도 $h_t$는 classifier가 아니라 regressor다. 연속값인 음의 gradient를 예측하도록 학습하기 때문이다 [@ScikitLearn2026d]. class가 둘이면 binary log-loss를 쓰고, 확률은 $p(y = 1 \mid \mathbf{x}) = \sigma(F_T(\mathbf{x}))$로 낸다 [@ScikitLearn2026d]. 이 loss는 §2.2의 binary cross-entropy와 같아서, $F$에 대한 음의 gradient는 §2.2에서 구한 $q - y$의 부호를 바꾼 $y - \sigma(F)$다. `ensembles.py`는 각 stump를 이 값에 맞추고, leaf 값으로 그 leaf에 든 음의 gradient의 평균을 쓴다. 처음 값 $F_0$은 학습 데이터의 class 1 비율 $p$로 만든 $\log\frac{p}{1 - p}$이고, 이 상수가 log-loss를 가장 작게 한다. scikit-learn 문서의 예도 weak learner로 decision stump 100개를 쓰는 gradient boosting classifier다 [@ScikitLearn2026d].

실무에서는 라이브러리를 쓴다. XGBoost는 tree boosting을 위한 확장 가능한 machine learning 시스템이고 오픈 소스 패키지로 공개됐다 [@Chen2016]. 그 논문은 2015년 Kaggle 블로그에 실린 대회 우승 해법 29개 가운데 17개가 XGBoost를 썼다고 집계했다 [@Chen2016]. 같은 논문은 gradient tree boosting을 gradient boosting machine(GBM)이나 gradient boosted regression tree(GBRT)라고도 부른다고 적는다 [@Chen2016]. scikit-learn의 HistGradientBoosting 구현은 LightGBM에서 영감을 받았고, 예제가 수만 개를 넘으면 기본 GradientBoosting 구현보다 몇 자릿수 빠를 수 있다 [@ScikitLearn2026d].

> **핵심** gradient boosting은 예측 $F$를 loss의 음의 gradient 쪽으로 옮기는 작은 tree를 하나씩 더한다. squared loss에서 그 음의 gradient는 정답 − 예측 $y - F$라서, 각 tree는 앞 tree들이 남긴 오차를 맞춘다.

### 5.6 같은 데이터에서 비교하기

`compare.py`로 두 반달 데이터에서 여러 모델을 비교한다. 설정은 실험 전에 정했다. bagging과 random forest는 깊이 제한 없는 tree 100개, gradient boosting은 stump 100개와 shrinkage 0.1이다. k-nearest neighbors는 §6에서 본다. 값은 seed 0~4의 평균 ± standard deviation이다.

| 모델 | 학습 accuracy | test accuracy | test F1 |
|---|---|---|---|
| logistic regression | 0.877 ± 0.027 | 0.849 ± 0.010 | 0.848 ± 0.009 |
| decision tree(깊이 3) | 0.922 ± 0.022 | 0.879 ± 0.004 | 0.875 ± 0.007 |
| decision tree(깊이 제한 없음) | 1.000 ± 0.000 | 0.878 ± 0.016 | 0.878 ± 0.017 |
| bagging(tree 100개) | 1.000 ± 0.000 | 0.892 ± 0.014 | 0.892 ± 0.014 |
| random forest(tree 100개) | 1.000 ± 0.000 | 0.893 ± 0.011 | 0.892 ± 0.012 |
| gradient boosting(stump 100개) | 0.897 ± 0.022 | 0.851 ± 0.027 | 0.851 ± 0.026 |
| k-nearest neighbors($k = 15$) | 0.940 ± 0.024 | 0.908 ± 0.011 | 0.909 ± 0.010 |

![두 반달 데이터에서 네 모델이 입력 평면을 나눈 모양](../figures/03-09-decision-boundaries.svg)

그림: seed 0에서 학습한 네 모델의 decision boundary. 파란 영역은 class 0, 주황 영역은 class 1로 예측한 곳이고, 점은 학습 예제다(그림 범위 밖의 6개는 빠졌다). 패널의 test accuracy는 seed 0의 값이다. 이 seed에서는 gradient boosting이 random forest보다 높아, 다섯 seed 평균인 표와 순서가 다르다.

표를 읽는다.

- bagging과 random forest의 test accuracy는 깊이 제한 없는 tree 하나보다 다섯 seed 평균으로 0.014와 0.015 높다. 구성원인 tree는 각자 자기 bootstrap sample만 다 맞히고, 학습 데이터 200개 전체에서는 seed마다 평균 0.928~0.965를 맞혔다. 그래도 학습 예제 하나는 tree 100개 가운데 평균 약 63개(§5.2에서 빠지는 비율 0.367의 나머지)의 bootstrap sample에 들어, 그 tree들에게서 맞는 표를 받는다. 예제마다 그 수는 47~81개로 다르지만 나머지 tree의 표도 더해져, 다섯 seed 모두 모든 학습 예제가 100표 가운데 55표 이상을 받았다. 다수결로 합친 예측은 학습 데이터를 모두 맞히고(표의 1.000), 새 데이터에도 tree 하나보다 잘 맞는다. 그림에서 random forest의 경계는 축에 평행한 선분으로 이루어진 것은 같지만, tree 하나보다 잘게 꺾인다.
- 이 데이터에서는 random forest와 bagging의 차이가 작았다. 0.892와 0.893의 차이 0.001은 seed 사이의 standard deviation보다 훨씬 작아, 이 실험으로는 둘의 순서를 말할 수 없다. test 1000개에서 accuracy 0.89의 standard error(표준 오차)가 약 0.0099라는 것도 [3.6장 §8.1](03-06-evaluation-design.md#81-점수-하나의-흔들림)의 식으로 확인할 수 있다.
- gradient boosting은 test accuracy 0.851로 깊이 3 tree보다 낮았고, 학습 accuracy도 0.897로 깊이 3 tree의 0.922보다 낮다. stump는 feature 하나만 보므로, stump들의 합은 $x_1$만의 함수와 $x_2$만의 함수를 더한 꼴이다. 그림에서 boosting의 경계는 축에 평행한 큰 계단이다. 이 결과는 미리 정한 한 설정(stump 100개, shrinkage 0.1)의 값이고, boosting 일반의 성능을 말하지 않는다.
- 이 2차원 데이터에서 가장 높은 것은 k-nearest neighbors였다. 경계가 구불구불한 저차원 데이터라는 조건의 결과다. 어느 모델이 나은지는 데이터가 정하고, 그래서 validation set으로 비교해 고른다.

## 6. 거리로 고르는 모델: k-nearest neighbors

지금까지의 모델은 학습이 끝나면 weight나 tree만 남기고 학습 데이터는 버려도 된다. k-nearest neighbors는 반대다. linear regression이 길이가 정해진 weight vector를 갖는 것과 달리, nearest neighbor regression은 학습 데이터의 $\mathbf{X}$와 $\mathbf{y}$를 저장해 두고, test 점이 오면 가장 가까운 학습 예제의 target을 돌려준다 [@Goodfellow2016]. k-nearest neighbors는 classification과 regression에 쓰는 기법 모음이고, parameter 수가 정해져 있지 않은 non-parametric 알고리즘이다 [@Goodfellow2016].

이 대비를 parametric과 non-parametric이라 부른다. parametric 모델은 데이터를 보기 전에 크기가 유한하게 정해진 parameter vector로 함수를 나타내고, non-parametric 모델은 그런 제한이 없으며 복잡도를 학습 데이터 크기의 함수로 둘 수 있다 [@Goodfellow2016]. decision tree도 크기 제한 없이 키우게 하면 non-parametric으로 볼 수 있지만, 실제로는 보통 크기 제한으로 regularize해 parametric 모델이 된다 [@Goodfellow2016]. §4.4의 깊이 무제한 tree가 학습 데이터 200개에서 leaf 34개를 만든 것처럼, 제한이 없으면 모델의 크기가 데이터를 따라 커진다.

k-nearest neighbors에는 사실상 학습 단계가 없다. test 때 새 입력의 가장 가까운 이웃 $k$개를 학습 데이터에서 찾아 그 $y$ 값을 평균해 돌려준다 [@Goodfellow2016]. classification에서는 이웃들의 정답을 one-hot vector로 바꿔 평균하면 class 위의 probability distribution(확률 분포)으로 읽을 수 있다 [@Goodfellow2016]. 거리를 재는 방식은 여러 가지지만 표준 Euclidean distance(유클리드 거리)가 가장 흔한 선택이다 [@ScikitLearn2026]. class는 가장 가까운 이웃들의 단순 다수결로 정한다 [@ScikitLearn2026]. 학습 데이터를 모두 기억하기만 하므로 scikit-learn 문서는 이런 방법을 non-generalizing machine learning 방법이라고도 부른다 [@ScikitLearn2026].

```python
import numpy as np

def moons(n, rng, noise=0.3):                  # §2의 블록과 같은 두 반달
    y = np.arange(n) % 2
    t = rng.uniform(0, np.pi, n)
    x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))
    x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    return np.c_[x1, x2] + rng.normal(0, noise, (n, 2)), y

X, y = moons(200, np.random.default_rng(0))     # 「학습」은 이 둘을 저장하는 것뿐이다
Xt, yt = moons(1000, np.random.default_rng(100))

def knn(Q, k):                                  # Q의 점마다 가까운 k개 학습 예제의 다수결
    d2 = ((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1)    # (질의 수, 200) 거리 제곱
    near = np.argsort(d2, axis=1, kind="stable")[:, :k]
    return (y[near].mean(1) > 0.5).astype(int)

for k in (1, 15, 101):
    print(f"k = {k:3d}: 학습 accuracy {np.mean(knn(X, k) == y):.3f}, test accuracy {np.mean(knn(Xt, k) == yt):.3f}")
```

```text
k =   1: 학습 accuracy 1.000, test accuracy 0.842
k =  15: 학습 accuracy 0.900, test accuracy 0.924
k = 101: 학습 accuracy 0.790, test accuracy 0.798
```

$k$는 hyperparameter다. $k = 1$이면 학습 예제마다 가장 가까운 이웃이 자기 자신이라 학습 accuracy가 1.0이다. 깊이 무제한 tree와 같은 모양이고, test accuracy는 0.842에 그친다. $k = 101$은 학습 예제의 절반 넘게 투표하므로 경계가 뭉개져 학습 accuracy부터 0.790이다. 최적의 $k$는 데이터에 크게 달려 있고, 일반적으로 $k$가 클수록 noise의 영향을 줄이지만 class 사이 경계가 덜 뚜렷해진다 [@ScikitLearn2026]. 이 블록은 원리를 보이려고 test 예제로 $k$를 비교했다. 실제로 고를 때는 validation set이나 [3.4장 §5](03-04-data-splits.md#5-데이터가-적을-때-cross-validation)의 cross-validation(교차 검증)을 쓴다.

nearest neighbors는 non-parametric 방법이라 decision boundary가 아주 불규칙한 classification에서 잘 통할 때가 많다 [@ScikitLearn2026]. 대가는 계산이다. k-nearest neighbors는 capacity가 높아 학습 데이터가 크면 accuracy가 높지만, 계산 비용이 크고 학습 데이터가 작으면 새 데이터에서 아주 못할 수 있다 [@Goodfellow2016]. 모든 학습 예제와 거리를 재는 brute-force 방식은 query 시간이 예제 수 $m$과 차원 $D$에 대해 $O[Dm]$으로 늘어난다 [@ScikitLearn2026]. 위 블록은 test 예제 1000개마다 학습 예제 200개와의 거리, 곧 20만 개의 거리를 계산했다. 학습 데이터가 1000배가 되면 예측 하나에 드는 거리 계산도 1000배가 된다.

feature를 다루는 데도 약점이 있다. k-nearest neighbors는 한 feature가 다른 feature보다 더 구별력이 있다는 것을 배우지 못한다 [@Goodfellow2016]. Goodfellow 등은 100차원 입력 가운데 $x_1$만 출력과 관련된 예를 든다. 이때 이웃은 출력과 상관없는 나머지 99개 feature로 정해진다 [@Goodfellow2016]. feature의 크기에도 민감하다. §4.5에서 $x_1$을 1000배 하자 $k = 15$의 test accuracy가 0.924에서 0.714로 떨어졌다. 거리가 거의 $x_1$의 차이로만 정해지기 때문이다. 거리를 쓰는 모델에는 [3.2장 「바꿔 보기」](03-02-build-linear-regression.md#바꿔-보기)의 standardization(표준화)처럼 feature의 크기를 맞추는 전처리가 필요하다.

[3.4장 §6.3](03-04-data-splits.md#63-전처리-누수-전체-데이터로-고른-feature)의 nearest centroid classifier와 비교하면 차이가 분명하다. nearest centroid는 각 class를 소속 점들의 centroid 하나로 나타내고 [@ScikitLearn2026], k-nearest neighbors는 학습 예제를 모두 남긴다. nearest centroid는 centroid를 학습 데이터에서 구할 뿐 사람이 미리 정할 hyperparameter가 없어 좋은 baseline이지만, class가 convex하지 않거나 class별 variance가 크게 다를 때는 약하다 [@ScikitLearn2026]. 두 반달은 class마다 휘어진 모양이라, 평균점 하나로는 그 모양을 나타낼 수 없다.

## 7. deep learning이 필요한 경우와 아닌 경우

### 7.1 판단 기준

이 장의 모델로 충분한지, deep learning이 필요한지를 정하는 공식은 없다. 다음 질문들로 출발점을 정하고, 실제 선택은 [3.4장](03-04-data-splits.md#1-셋의-역할)의 validation set에서 비교해 정한다.

| 따져 볼 것 | 고전 모델부터 볼 때 | deep learning을 먼저 볼 때 | 이 책의 위치 |
|---|---|---|---|
| 입력의 종류 | 열마다 뜻이 다른 표(tabular data) | image·음성·글처럼 열이 같은 종류의 신호인 입력 | §7.2, 6·7부 |
| feature를 사람이 만들 수 있나 | 만들 수 있다(XOR의 곱처럼) | 어떤 feature를 뽑을지 알기 어렵다(사진 속 바퀴처럼) | §3, [1.1장 §3](../part01-big-picture/01-01-ai-ml-dl.md#3-deep-learning은-무엇이-더-다른가-feature까지-배운다) |
| 데이터 양 | 학습 데이터 약 1만 개인 tabular에서 tree 기반이 앞선 결과가 있다 | 이 장이 본 근거는 약 1만 개까지라 정하지 않는다. 데이터를 키울 때의 성능은 12.5장에서 본다 | §7.2, 12.5장 |
| 가져다 쓸 pre-trained model(사전학습 모델) | 비슷한 데이터로 사전학습한 모델이 없다 | 비슷한 입력으로 사전학습한 모델이 있다 | 9.1장 |
| 계산·지연·해석 | 예측이 빨라야 하거나 판단 근거를 사람이 읽어야 한다 | 그런 제약이 덜하다 | §1, 13.1·13.2장 |

표의 칸은 출발점이다. 「표면 언제나 tree」나 「데이터가 많으면 언제나 deep learning」 같은 규칙으로 읽지 않는다. 문제를 정의하고 구조·크기·데이터를 정하는 전체 순서는 14.2장에서 본다.

### 7.2 근거가 말하는 것과 말하지 않는 것

image와 음성은 오래 고전 모델의 영역 밖이었다. Goodfellow 등은 단순한 machine learning 알고리즘들이 여러 중요한 문제에서 잘 통하지만 음성 인식이나 물체 인식 같은 AI의 중심 문제는 풀지 못했다고 쓴다 [@Goodfellow2016]. deep learning의 발전은 부분적으로 전통 알고리즘이 그런 task에서 generalization이 잘 되지 않은 데서 동기를 얻었다 [@Goodfellow2016]. 고차원 데이터에서는 새 예제를 잘 예측하기가 지수적으로 어려워진다는 문제도 있다 [@Goodfellow2016].

tabular data에서는 결과가 다르다. §1의 Grinsztajn 등의 benchmark는 다음 조건으로 dataset을 골랐다.

- 열마다 성질이 다른 feature인 dataset만 골랐다. 열이 모두 같은 신호의 다른 센서 값인 image나 signal dataset은 뺐다 [@Grinsztajn2022].
- feature 수 $d$와 예제 수 $n$의 비 $d/n$이 1/10 미만이고 $d$가 500 미만인 것만 남겨 고차원 dataset을 뺐다 [@Grinsztajn2022].
- i.i.d.(독립 동일 분포) 데이터만 두려고 stream 형태의 dataset과 time series를 뺐다 [@Grinsztajn2022].
- feature가 4개 미만이거나 예제가 3,000개 미만인 너무 작은 dataset을 뺐다 [@Grinsztajn2022]. 단순한 모델의 점수가 기본 설정의 강한 모델과 상대 차이 5% 미만인 너무 쉬운 dataset도 뺐다 [@Grinsztajn2022].
- 중간 크기를 보려고 큰 dataset의 학습 데이터를 1만 개로 잘랐다 [@Grinsztajn2022]. missing data는 모두 지웠고, class가 여럿이면 가장 많은 두 class만 남겨 binary로 바꾸고 두 class를 반씩 맞췄다 [@Grinsztajn2022].
- 성능은 classification에서 test set accuracy, regression에서 [3.6장 §7.2](03-06-evaluation-design.md#72-regression과-loss의-baseline)의 $R^2$ score로 쟀다 [@Grinsztajn2022].

tree 기반 모델로는 scikit-learn의 RandomForest와 GradientBoostingTrees, 그리고 XGBoost를, deep 모델로는 multilayer perceptron(MLP, 다층 퍼셉트론)·Resnet·FT_Transformer·SAINT를 비교했다 [@Grinsztajn2022]. MLP는 가장 기본적인 neural network 구조로, [4.2장 §4.1](../part04-deep-learning/04-02-neurons-mlp.md#41-식과-이름)에서 다룬다. 이 benchmark의 Resnet은 이름이 같은 image 모델이 아니라 MLP를 조금 바꾼 모델이고, FT_Transformer와 SAINT는 Transformer를 바탕으로 한 tabular용 모델이다 [@Grinsztajn2022]. hyperparameter를 tuning해도 neural network가 앞서지 못했고, hyperparameter 조합을 무작위로 골라 시험하는 random search를 몇 번 돌리든 tree 기반 모델이 앞섰다 [@Grinsztajn2022]. 가장 좋은 방법들은 bagging인 random forest와 boosting인 XGBoost·gradient boosted tree였고, 그 안의 weak learner가 decision tree라는 공통점이 있었다 [@Grinsztajn2022].

저자들은 까닭을 데이터의 성질에서 찾았다. 이 분석은 수치 feature만 쓰는 classification task와 중간 크기 dataset으로 범위를 좁혀서 했다 [@Grinsztajn2022]. 한 실험에서는 학습 데이터의 target을 Gaussian kernel smoother로 매끄럽게 만들어, 모델이 target 함수의 불규칙한 패턴을 배울 수 없게 했다 [@Grinsztajn2022]. kernel의 length-scale(폭)이 작아 조금만 매끄럽게 했을 때도 tree 기반 모델의 accuracy는 크게 떨어졌고, neural network의 accuracy는 거의 그대로였다 [@Grinsztajn2022]. 저자들은 이것을 target 함수가 매끄럽지 않고, neural network가 그런 불규칙한 함수를 tree 기반 모델보다 잘 맞추지 못한다는 뜻으로 읽었다 [@Grinsztajn2022]. 정보가 없는 feature를 빼면 MLP와 tree 모델의 차이가 줄고 더하면 벌어져, MLP 계열이 정보 없는 feature에 덜 강건했다 [@Grinsztajn2022]. 또 MLP의 학습 절차는 feature를 회전해도 결과가 같은 rotation invariance를 갖지만, tree 기반 모델은 feature를 하나씩 따로 보므로 그렇지 않다 [@Grinsztajn2022]. §4.5에서 본 축에 평행한 split이 여기서는 열마다 뜻이 다른 표에 맞는 성질이 된다. 결론에서 저자들은 이 benchmark의 데이터에서 tree 기반 모델이 훨씬 적은 계산 비용으로 좋은 예측을 더 쉽게 냈다고 정리한다 [@Grinsztajn2022].

이 결과를 읽을 때는 조건을 함께 읽는다. 저자들은 작은 dataset이나 아주 큰 dataset, multi-class classification(다중 클래스 분류), 확률 예측을 평가하는 metric(평가 지표) 같은 다른 설정은 분석하지 않았다고 스스로 적는다 [@Grinsztajn2022]. time series와 image·signal도 위 조건에서 빠졌다. 그러니 이 결과는 「학습 데이터 약 1만 개, 열마다 뜻이 다르고 예제가 i.i.d.인 표, binary classification(이진 분류)이나 regression」에서 tree 기반 ensemble을 먼저 시도할 근거이지, 모든 표 데이터에서 deep learning이 진다는 근거가 아니다.

> **현업 사례** 제품 사진에서 흠집을 찾는 검사라면 입력이 pixel이다. 흠집을 pixel 값의 규칙으로 기술하기 어려우므로 사진에서 feature를 배우는 deep learning 모델이 출발점이다. 같은 공장의 설비 로그로 고장을 예측한다면 전류·진동·가동 시간처럼 열마다 뜻이 있는 표다. 이때는 logistic regression과 gradient boosting 같은 tree 기반 모델을 baseline으로 먼저 돌리고, 시간 순서대로 나눈 validation set([3.4장 §4.4](03-04-data-splits.md#44-시간-순서로-나누기))에서 deep learning 모델과 비교한다. 설비 로그는 시간 순서가 있는 데이터라 Grinsztajn 등이 둔 i.i.d.라는 조건과 다르다는 점도 기억한다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| logistic regression과 regression | 이름에 regression이 붙었지만 class 1의 확률을 내는 classification 모델이다. 점수 $z$가 [2.3장](../part02-math-and-tools/02-03-probability-statistics.md#84-class가-둘이면-sigmoid)의 logit이다(§2.1) |
| decision boundary와 threshold | threshold는 점수나 확률을 자르는 값 하나다. decision boundary는 그 threshold에서 예측 class가 바뀌는, 입력 공간의 점들의 모임이다. logistic regression에서 threshold 0.5는 경계 $\mathbf{w}^\top\mathbf{x} + b = 0$이 된다(§2.3) |
| tree의 깊이와 neural network의 깊이 | tree의 깊이는 root에서 가장 깊은 leaf까지 거치는 질문의 수이고, neural network의 깊이는 쌓은 layer(층)의 수다. 둘 다 hyperparameter지만 가리키는 것이 다르다 |
| bagging과 boosting | bagging은 bootstrap sample마다 깊은 tree를 나란히 키워 평균하고, 예측의 variance를 줄인다. boosting은 얕은 tree를 차례로 쌓아 개별 모델보다 capacity가 큰 ensemble을 만든다(§5.4) |
| bootstrap: 3.6장과 이 장 | 같은 복원 추출이다. 3.6장은 다시 뽑은 test set으로 점수의 흔들림을 재고, bagging은 다시 뽑은 학습 데이터로 모델을 하나씩 학습한다(§5.2) |
| random forest의 무작위와 seed | bootstrap과 feature 고르기의 무작위는 알고리즘의 일부다. seed를 고정하면 같은 forest가 다시 나오고, seed를 바꾸면 다른 forest가 된다. 결과를 보고할 때는 seed와 tree 수를 함께 적는다 |
| non-parametric과 parameter가 없다 | non-parametric은 parameter 수가 데이터를 보기 전에 정해져 있지 않다는 뜻이다. 깊이 무제한 tree도 학습으로 정하는 threshold와 leaf 값이 있다(§6) |

## 정리

- logistic regression은 점수 $\mathbf{w}^\top\mathbf{x} + b$에 sigmoid를 씌워 class 1의 확률로 읽는다. binary cross-entropy의 gradient는 $\frac{1}{m}\mathbf{X}^\top(\mathbf{q} - \mathbf{y})$로 linear regression과 같은 꼴이고, closed-form 해가 없어 gradient descent로 학습한다. decision boundary는 hyperplane $\mathbf{w}^\top\mathbf{x} + b = 0$이다.
- 직선으로 가를 수 없는 데이터도 알맞은 feature를 더하면 linear model로 가를 수 있다. XOR에서 원래 feature만 쓴 test accuracy는 한 class만 답하는 약 0.5에서 크게 벗어나지 못했지만, 곱 feature 하나를 더하자 0.944~0.988이 되었다(seed 0~4). 그런 feature를 사람이 만들기 어려운 task에서는 feature까지 배우는 deep learning이 필요해진다.
- decision tree는 node마다 모든 feature와 threshold를 빠짐없이 시험해, 두 자식의 Gini impurity(또는 entropy)를 예제 수로 가중한 값이 가장 작은 질문을 greedy하게 고른다. 깊이는 capacity를 정하는 hyperparameter이고, 제한하지 않으면 학습 accuracy 1.0까지 자라 overfitting한다. feature 크기를 맞출 필요가 없고, 경계는 축에 평행한 계단이며, 데이터가 조금 바뀌어도 다른 tree가 된다.
- ensemble 평균의 오차는 $\frac{1}{k}v + \frac{k - 1}{k}c$라서 모델들의 오차가 덜 상관될수록 좋아진다. bagging은 bootstrap sample로, random forest는 여기에 node마다 feature의 무작위 부분 집합을 더해 tree들을 서로 다르게 만든다. boosting은 얕은 모델을 차례로 쌓고, gradient boosting은 각 tree를 loss의 음의 gradient(squared loss에서는 정답 − 예측 $y - F$)에 맞춘다.
- k-nearest neighbors는 학습 데이터를 저장하고 가까운 $k$개의 다수결로 예측하는 non-parametric 모델이다. 모든 학습 예제와 거리를 재면 예측 비용이 학습 데이터 수에 비례하고, feature의 크기를 맞춰야 한다.
- tabular data에서 tree 기반 ensemble이 앞선 결과는 학습 데이터 약 1만 개, 열마다 뜻이 다르고 예제가 i.i.d.인 표라는 조건 안의 것이다. 입력의 종류, feature를 만들 수 있는지, 데이터 양, pre-trained model, 계산·해석의 제약으로 출발점을 정하고 validation set에서 비교해 고른다.

## 확인 문제

1. 수직선 위의 점 6개 $x = 1, 2, 3, 4, 5, 6$의 class가 차례로 0, 0, 1, 0, 1, 1이다. 질문 $x \le 2.5$와 $x \le 3.5$ 각각의 Gini 감소를 구하고, 어느 질문이 나은지 답하라.
2. 깊이를 제한하지 않은 decision tree의 학습 accuracy가 1.0이었다. 왜 그렇게 되는지, 그리고 이 숫자로 무엇을 알 수 없는지 설명하라. 학습 accuracy가 1.0이 되지 않는 경우도 하나 들어라.
3. 오차의 variance가 $v = 4$인 모델 $k = 5$개의 예측을 평균한다. 두 모델 사이 오차의 covariance가 $c = 0$일 때, $c = v$일 때, $c = 1$일 때 평균 예측의 기대 제곱 오차를 구하라(§5.1의 가정). 모델 수를 한없이 늘리면 $c = 1$일 때 어디로 가나?
4. 고객의 월별 거래 기록 5만 행(행마다 고객 한 명의 한 달, 열은 가입 기간·월 결제액·그달 접속 수 등)으로 다음 달 이탈 여부를 예측하려 한다. 무엇부터 시도하고 어떻게 평가할지 순서대로 적어라.

<details>
<summary>답</summary>

1. root는 3:3이라 Gini가 0.5다. $x \le 2.5$는 왼쪽 2:0(Gini 0), 오른쪽 1:3(Gini 0.375)이라 $G_{\text{split}} = (4/6) \times 0.375 = 0.25$, 감소는 0.25다. $x \le 3.5$는 왼쪽 2:1, 오른쪽 1:2로 둘 다 Gini $4/9$라 $G_{\text{split}} = 4/9 \approx 0.444$, 감소는 $1/18 \approx 0.056$이다. $x \le 2.5$가 낫다. 이 예에서는 $x \le 2.5$가 왼쪽 2개를 한 class로 완전히 가르고 오른쪽도 1:3으로 덜 섞여, Gini를 더 많이 줄였다.
2. 섞인 node는 나눌 수 있는 한 계속 나뉘므로, 모든 leaf가 한 class가 될 때까지 자란다. 그러면 학습 예제는 모두 자기 class의 leaf에 든다. 이 숫자는 학습 데이터를 외웠다는 것만 말하고, 새 데이터에서의 성능은 알려 주지 않는다. 입력과 상관없는 무작위 label에서도 1.0이 나왔다(§4.3). 새 데이터의 성능은 validation set이나 test set으로 재야 한다. 입력이 같은데 class가 다른 예제가 학습 데이터에 있으면, 어떤 질문으로도 둘을 가를 수 없어 1.0이 되지 않는다.
3. 식 $\frac{1}{k}v + \frac{k - 1}{k}c$에 넣는다. $c = 0$이면 $4/5 = 0.8$, $c = v = 4$이면 $0.8 + 3.2 = 4$로 모델 하나와 같다. $c = 1$이면 $0.8 + 0.8 = 1.6$이다. $k$를 한없이 늘리면 첫 항이 0으로 가서 $c = 1$로 다가간다. 오차가 상관된 만큼은 모델을 늘려도 줄지 않는다.
4. 예를 들면 다음 순서다. (1) 이탈 고객의 비율을 보고 majority baseline의 accuracy를 구한다. 이탈이 드물면 class imbalance(클래스 불균형)가 있으므로 이탈을 positive class로 둔 precision(정밀도)·recall(재현율)·F1을 함께 본다([3.7장](03-07-precision-recall-f1.md#2-precision과-recall)). threshold는 0.5로 두지 않고 validation set에서 비용이나 recall 제약에 맞춰 고른다([3.8장 §6](03-08-thresholds-curves.md#6-threshold-고르기)). (2) 거래 기록은 시간 순서가 있으므로 과거로 학습하고 나중 기간으로 validation·test를 나눈다([3.4장 §4.4](03-04-data-splits.md#44-시간-순서로-나누기)). 한 고객의 기록이 여러 달에 걸쳐 있으므로, 새 고객에서의 성능을 재려면 고객 단위로도 나눠 같은 고객의 기록이 학습·validation·test 데이터 가운데 한 곳에만 들어가게 한다([3.4장 §4.3](03-04-data-splits.md#43-group-단위로-나누기)). (3) logistic regression과 gradient boosting이나 random forest 같은 tree 기반 모델부터 돌린다. 열마다 뜻이 다른 표이고, logistic regression에 쓸 때는 feature의 크기를 맞춘다. (4) 그래도 부족하면 feature engineering(예: 접속 수의 월별 변화)이나 deep learning 모델을 같은 validation set에서 비교한다. Grinsztajn 등의 결과는 학습 데이터를 1만 개로 자르고 예제가 i.i.d.인 표의 결과라서, 시간 순서가 있는 5만 행에 그대로 옮길 수 없다. 출발점의 근거로만 쓴다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 5.7절은 logistic regression, support vector machine, k-nearest neighbors, decision tree를 짧게 비교하고, 7.11절은 bagging과 ensemble 오차의 식을 유도한다. 6.1절은 XOR을 neural network로 푸는 예다
- [@Bishop2006] 4.3절은 logistic regression의 likelihood와 gradient를, 14.2~14.4절은 bagging·boosting·tree 기반 모델을 다룬다
- [@Mitchell1997] 3장은 ID3로 decision tree를 키우는 과정과 entropy·information gain의 손 계산을 자세히 보인다
- [@ScikitLearn2026d] scikit-learn User Guide의 Decision Trees와 Ensembles 절. split 기준, 실무 팁, random forest와 gradient boosting의 수식과 hyperparameter를 정리한다
- [@Breiman1996] bagging을 제안한 논문. 예측 방법이 불안정할 때 bagging이 듣는다는 논리를 실험으로 보인다
- [@Breiman2001] random forest를 정의하고, generalization error가 tree의 강도와 tree 사이의 상관에 달려 있음을 보인다
- [@Chen2016] XGBoost의 설계. 큰 데이터에서 tree boosting을 빠르게 하는 방법을 다룬다
- [@Grinsztajn2022] tabular data에서 tree 기반 모델과 deep learning 모델을 비교한 benchmark와 그 조건
