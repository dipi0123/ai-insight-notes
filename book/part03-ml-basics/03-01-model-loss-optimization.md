# 3.1 학습이란: 모델·loss·optimization

> **수준** L2 · **선수** [1.3 ML lifecycle: 데이터에서 서비스까지](../part01-big-picture/01-03-model-lifecycle.md), [2.2 derivative와 gradient](../part02-math-and-tools/02-02-derivatives-gradients.md) · **이 장의 질문** 모델이 "배운다"는 것은 무엇을 바꾸는 것인가? 파라미터와 하이퍼파라미터는 어떻게 다른가?

## 한눈에

- 학습이 바꾸는 것은 parameter(파라미터)의 값뿐이다. 모델의 계산 모양, parameter의 개수, 학습 데이터, loss(손실)의 정의는 학습하는 동안 그대로다.
- 대부분의 machine learning(머신러닝) 알고리즘은 데이터, loss, optimization(최적화) 절차, 모델이라는 부품의 조합으로 설명할 수 있다. 학습은 학습 데이터의 평균 loss $J(\boldsymbol{\theta})$를 가장 작게 하는 parameter $\boldsymbol{\theta}$를 찾는 optimization 문제다.
- gradient descent(경사 하강법)는 loss의 gradient(기울기) 반대 방향으로 parameter를 옮기는 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} J$를 반복한다. learning rate(학습률) $\eta$가 작으면 loss가 조금씩 줄고, 너무 크면 오히려 커질 수 있다.
- hyperparameter(하이퍼파라미터)는 학습 알고리즘의 동작을 정하지만 학습이 고치지 않는 설정이다. learning rate, 반복 횟수, layer(층) 수가 그 예다. 다항식 차수처럼 표현력을 정하는 hyperparameter는 학습 데이터의 loss로 고르면 늘 큰 쪽을 고르므로, 따로 떼어 둔 데이터로 고른다.
- regression(회귀)에 흔히 쓰는 mean squared error(MSE, 평균 제곱 오차)와 classification(분류)에 쓰는 cross-entropy(교차 엔트로피)는 모두 maximum likelihood estimation(MLE, 최대 가능도 추정)에서 나온다.

## 1. 학습이 바꾸는 것: parameter

[1.1장 §2.2](../part01-big-picture/01-01-ai-ml-dl.md#22-데이터로-배우는-모델)에서 사람은 모델의 틀을 정하고, 그 안의 weight(가중치) 값은 학습이 정한다고 했다. 이 장은 그 말을 식으로 옮긴다.

모델은 입력 $\mathbf{x}$와 parameter $\boldsymbol{\theta}$를 받아 출력을 내는 함수 $f(\mathbf{x}; \boldsymbol{\theta})$로 쓴다 [@Goodfellow2016]. 세미콜론 앞은 예제마다 바뀌는 입력이고, 뒤는 학습이 정하는 값이다. 1.1장의 스팸 점수를 [2.1장 §4.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#42-dot-product-곱해서-더하기)처럼 $\hat{y} = \mathbf{w}^\top\mathbf{x} + b$로 쓰면, parameter는 weight vector(벡터) $\mathbf{w} = [w_1, w_2]$와 bias(편향) $b$를 모은 $\boldsymbol{\theta} = (w_1, w_2, b)$다. $\hat{y}$는 모델의 출력, 곧 예측이다. 출력이 실수인 linear model(선형 모델)을 linear regression(선형 회귀)이라 하는데(regression은 §2.3), 여기서도 bias $b$와 모든 weight $w_1, w_2, \dots$가 parameter다 [@Google2026].

틀을 정하면 그 틀로 만들 수 있는 함수의 모임이 정해진다. $\mathbf{w}^\top\mathbf{x} + b$라는 틀은 $\boldsymbol{\theta}$ 값마다 다른 함수를 하나씩 만든다. 학습 알고리즘이 해로 고를 수 있는 함수의 집합을 hypothesis space(가설 공간)라 한다 [@Goodfellow2016]. 예를 들어 linear regression의 hypothesis space는 입력의 linear function 전체다 [@Goodfellow2016]. Deisenroth 등의 교과서는 같은 것을 hypothesis class라 부른다 [@Deisenroth2020]. 그러면 학습은 hypothesis space 안에서 함수 하나를 고르는 일이고, 틀이 정해져 있으니 parameter 값을 고르는 일과 같다. Deisenroth 등도 machine learning의 「학습」은 결국 학습 데이터로 parameter를 추정하는 일이라고 정리한다 [@Deisenroth2020].

학습하는 동안 무엇이 바뀌고 무엇이 그대로인지 나눠 보면 다음과 같다.

| 학습 중에 | 무엇 | 스팸 점수에서 |
|---|---|---|
| 바뀐다 | parameter의 값 | $w_1$, $w_2$, $b$의 값 |
| 그대로다 | 모델의 계산 모양 | $\mathbf{w}^\top\mathbf{x} + b$라는 식 |
| 그대로다 | parameter의 개수와 shape | 셋. $\mathbf{w}$는 `(2,)`, $b$는 scalar(스칼라) |
| 그대로다 | 입력으로 쓰는 feature(특징) | '무료' 유무와 링크 수 |
| 그대로다 | 학습 데이터 | 모아 둔 메일과 label(라벨) |
| 그대로다 | loss의 정의 | §2에서 정한 식 |

표의 아래 다섯 줄은 사람이 정한다. 그것을 바꾸려면 다시 정하고 학습을 새로 돌린다. 학습이 parameter 가운데 일부만 바꾸게 할 수도 있다. 일부 layer의 weight를 고정하고 나머지만 학습하는 freezing(층 고정)이 그런 예다([1.4장 §2.3](../part01-big-picture/01-04-training-methods-map.md#23-바꾸는-범위-어느-weight를-바꾸나)).

> **핵심** 학습이 바꾸는 것은 parameter의 값뿐이다. 「이 모델이 배웠다」는 말은 「틀은 그대로이고 parameter 값이 바뀌었다」는 뜻이다.

## 2. 세 부품: 모델·loss·optimization

### 2.1 알고리즘은 부품의 조합이다

Goodfellow 등의 교과서는 거의 모든 deep learning(딥러닝) 알고리즘을 같은 방식으로 설명한다. 데이터, cost function, optimization 절차, 모델 네 가지를 정하는 것이다 [@Goodfellow2016]. 네 부품은 대개 서로 따로 바꿔 끼울 수 있고, 그 조합으로 여러 알고리즘이 나온다 [@Goodfellow2016]. Goodfellow 등은 deep learning만이 아니라 대부분의 machine learning 알고리즘이 이 방식을 쓴다고도 한다 [@Goodfellow2016]. 데이터는 [1.3장 §2.4](../part01-big-picture/01-03-model-lifecycle.md#24-학습-데이터로-weight를-정한다)의 학습 데이터이고, 나머지 셋이 이 장 제목의 모델·loss·optimization이다.

```mermaid
flowchart TD
  X["입력 x"] --> F["모델 f(x; θ)"]
  F --> P["예측 ŷ"]
  P --> J["loss J(θ)"]
  Y["정답 y"] --> J
  J --> G["gradient ∇J"]
  G --> U["update: θ ← θ − η∇J"]
  U -. "반복" .-> F
```

그림: 학습 루프. 모델이 입력으로 예측을 내고, loss가 예측과 정답을 비교하고, loss의 gradient로 parameter를 고친다. 1.3장의 세 단계에서 셋째 단계를 식 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$로 쓴 것이다.

### 2.2 예제 하나의 loss와 평균 $J$

이 장부터 3부는 다음 표기를 쓴다. 예제 수는 $m$이고, $i$번째 예제의 입력·정답·예측은 $\mathbf{x}^{(i)}$, $y^{(i)}$, $\hat{y}^{(i)}$다. 3부는 데이터 전체를 한 번에 쓰므로 배열의 맨 앞 축이 예제 수 `m`이다. [4.1장 §2.1](../part04-deep-learning/04-01-batch-step-epoch.md#21-batch-한-번에-함께-계산하는-예제-묶음)부터는 그 자리에 batch(배치) 크기 `B`를 쓴다. feature 수는 `D`이고, 입력을 행마다 예제 하나씩 쌓은 matrix(행렬) $\mathbf{X}$의 shape는 `(m, D)`다.

loss는 둘로 나눠 적는다. 예제 하나에서 예측이 정답과 얼마나 다른지를 잰 값이 예제별 loss $L$이다. 학습이 실제로 줄이는 값은 학습 데이터 전체에 대한 그 평균이다. cost function은 보통 학습 데이터의 예제별 loss를 평균한 값으로 쓸 수 있다 [@Goodfellow2016].

$$J(\boldsymbol{\theta}) = \frac{1}{m}\sum_{i=1}^{m} L\big(f(\mathbf{x}^{(i)}; \boldsymbol{\theta}),\, y^{(i)}\big)$$

$J$는 parameter $\boldsymbol{\theta}$의 함수다. 학습 데이터는 고정돼 있으므로 $\boldsymbol{\theta}$를 바꾸면 예측이 바뀌고, 그래서 $J$가 바뀐다. 학습은 $J(\boldsymbol{\theta})$가 가장 작은 $\boldsymbol{\theta}$를 찾는 일이다.

어떤 함수를 가장 작게 또는 크게 만드는 입력을 찾는 일을 optimization이라 한다 [@Goodfellow2016]. 대부분은 최소화로 쓰고, 최대화는 부호를 뒤집은 함수를 최소화해서 한다 [@Goodfellow2016]. 이때 최소나 최대로 하려는 함수를 objective function(목적 함수)이라 한다 [@Goodfellow2016].

### 2.3 출력에 따라 다른 loss: regression과 classification

예제별 loss $L$은 출력의 종류에 따라 고른다. regression은 입력이 주어질 때 수치 하나를 예측하는 task(과제)이고, classification은 입력이 $k$개 범주 가운데 어디에 속하는지 정하는 task다 [@Goodfellow2016]. 둘은 출력 형식만 다르다 [@Goodfellow2016]. 집값처럼 출력이 실수면 regression, 스팸·정상처럼 출력이 class(클래스)면 classification이다 [@Google2026].

| 과제 | 출력 | 흔히 쓰는 loss | 본 장 |
|---|---|---|---|
| regression | 실수 | MSE | 이 절, §6 |
| classification | class와 그 확률 | cross-entropy | [2.4장 §5](../part02-math-and-tools/02-04-information-theory.md#5-분류-loss로-쓰는-까닭) |

MSE는 예측과 정답의 차이를 제곱해 예제에 대해 평균한 값이다 [@Google2026].

$$J(\boldsymbol{\theta}) = \frac{1}{m}\sum_{i=1}^{m} \big(\hat{y}^{(i)} - y^{(i)}\big)^2$$

$\hat{y}^{(i)} = f(\mathbf{x}^{(i)}; \boldsymbol{\theta})$는 $i$번째 예제의 예측이다. 예제별 loss가 $L = (\hat{y} - y)^2$이고, $J$는 그 평균이다. linear regression을 학습하는 한 가지 직관적인 방법은 학습 데이터의 MSE를 최소로 하는 것이다 [@Goodfellow2016]. [2.2장 §1](../part02-math-and-tools/02-02-derivatives-gradients.md#1-weight를-고칠-방향이-필요하다)의 $L(w) = (wx - y)^2$은 예측이 $wx$이고 예제가 하나뿐인 MSE다. 예제가 하나면 평균 $J$와 예제별 $L$이 같다.

classification의 cross-entropy는 정답 class에 모델이 준 확률의 $-\log$였다([2.4장 §5](../part02-math-and-tools/02-04-information-theory.md#5-분류-loss로-쓰는-까닭)). 왜 regression에는 제곱을, classification에는 $-\log$를 쓰는지는 §6에서 같은 원리로 설명한다.

### 2.4 진짜 목표와 계산할 수 있는 목표

학습 데이터의 loss를 줄이는 것이 목표의 전부는 아니다. 바라는 것은 모델이 앞으로 만날 새 데이터에서 loss가 작은 것이다. 새 데이터도 학습 데이터를 만든 [data-generating distribution(데이터 생성 분포)](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)에서 나온다고 가정하면, 진짜로 줄이고 싶은 것은 그 distribution(분포)에 대한 loss의 expectation(기댓값)이다 [@Goodfellow2016]. 이 값을 risk(위험)라 한다 [@Goodfellow2016].

그런데 data-generating distribution은 모른다. 가진 것은 학습 데이터뿐이다. 그래서 가장 단순한 길을 택한다. 모르는 distribution 자리에 학습 데이터를 넣어, 학습 데이터의 평균 loss $J$를 최소로 한다. 이것을 empirical risk minimization(ERM, 경험적 위험 최소화)이라 한다 [@Goodfellow2016]. ERM은 risk를 직접 줄이는 대신 학습 데이터의 평균 loss를 줄이고, risk도 함께 크게 줄기를 기대한다 [@Goodfellow2016].

그 기대가 늘 맞지는 않는다. ERM은 overfitting(과적합)에 취약해서, 표현력이 큰 모델은 학습 데이터를 그냥 외울 수 있다 [@Goodfellow2016]. 학습 데이터의 loss는 작은데 새 데이터의 loss는 큰 모델이 나온다. 이 차이를 재려고 데이터를 나누는 법은 [3.4장](03-04-data-splits.md#4-나누는-법)에서, overfitting은 [3.5장 §2](03-05-overfitting-generalization.md#2-underfitting과-overfitting)에서 본다.

> **표준과 관례** loss·cost·objective는 문헌마다 쓰임이 조금 다르다. Goodfellow 등의 교과서는 최소 또는 최대로 하려는 함수를 objective function 또는 criterion이라 하고, 최소로 할 때는 cost function, loss function, error function이라고도 부른다 [@Goodfellow2016]. 이 교과서는 이 이름들을 섞어 쓰고, 일부 machine learning 문헌은 그중 몇에 특별한 뜻을 준다고 밝힌다 [@Goodfellow2016]. 이 책도 loss와 cost function을 섞어 쓴다. 예제 하나의 값과 평균은 말이 아니라 기호로 가른다. 예제 하나는 $L$, 학습 데이터 평균은 $J$다. objective function은 키우려는 함수까지 포함하는 더 넓은 말로 쓴다.

## 3. gradient descent: 내려가는 절차

### 3.1 update rule

[2.2장 §3.3](../part02-math-and-tools/02-02-derivatives-gradients.md#33-gradient가-가리키는-방향)에서 gradient의 반대 방향이 loss를 가장 빨리 줄이는 방향이라고 했다. 그 방향으로 조금씩 옮겨 가는 방법이 gradient descent다. 음의 gradient 방향으로 움직여 함수를 줄이는 이 방법을 steepest descent라고도 한다 [@Goodfellow2016]. 한 걸음은 다음 식이다 [@Goodfellow2016].

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})$$

$\leftarrow$는 오른쪽 값으로 왼쪽을 바꾼다는 뜻이다. $\nabla_{\boldsymbol{\theta}} J$는 $J$의 gradient로, $\boldsymbol{\theta}$와 shape가 같다. $\eta$는 learning rate이고, 걸음 크기를 정하는 양수 scalar다 [@Goodfellow2016]. 지금 parameter와 gradient로 다음 parameter를 정하는 이런 식을 update rule(갱신 규칙)이라 부른다. parameter마다 보면 $\theta_j \leftarrow \theta_j - \eta \frac{\partial J}{\partial \theta_j}$다. partial derivative(편미분)가 양수인 parameter, 곧 늘리면 loss가 커지는 parameter는 줄인다. partial derivative가 음수인 parameter, 곧 늘리면 loss가 작아지는 parameter는 늘린다.

learning rate를 고르는 흔한 방법은 작은 상수로 두는 것이다 [@Goodfellow2016]. 여러 값으로 objective를 계산해 보고 가장 작은 값을 주는 것을 고르는 방법도 있고, 이것을 line search라 한다 [@Goodfellow2016].

### 3.2 손으로 세 걸음

[2.2장 §1](../part02-math-and-tools/02-02-derivatives-gradients.md#1-weight를-고칠-방향이-필요하다)의 예를 그대로 쓴다. 예제는 $x = 3$, $y = 1$ 하나이고, weight $w$ 하나로 $wx$를 예측한다. loss는 $L(w) = (3w - 1)^2$이고, derivative(도함수)는 [2.2장 §2.1](../part02-math-and-tools/02-02-derivatives-gradients.md#21-정의와-직관)에서 구한 $L'(w) = 18w - 6$이다. 시작 값은 $w = 2$, learning rate는 $\eta = 0.01$이다.

첫 걸음에서 $w = 2$의 gradient는 $18 \cdot 2 - 6 = 30$이다. update rule로 $w \leftarrow 2 - 0.01 \cdot 30 = 1.7$이다. 새 예측은 $3 \cdot 1.7 = 5.1$이고 loss는 $(5.1 - 1)^2 = 16.81$이다. 25에서 줄었다. 같은 계산을 두 번 더 하면 다음 표가 된다.

| 걸음 | $w$ | 예측 $3w$ | loss $(3w - 1)^2$ | gradient $18w - 6$ | $\eta \cdot$ gradient |
|---|---|---|---|---|---|
| 0 | 2 | 6 | 25 | 30 | 0.3 |
| 1 | 1.7 | 5.1 | 16.81 | 24.6 | 0.246 |
| 2 | 1.454 | 4.362 | 11.303 | 20.172 | 0.2017 |
| 3 | 1.2523 | 3.7568 | 7.6002 | 16.541 | — |

걸음마다 loss가 준다. 바닥은 $w = 1/3$이다([2.2장 §2.2](../part02-math-and-tools/02-02-derivatives-gradients.md#22-부호와-크기가-알려-주는-것)). 바닥에 가까워질수록 gradient가 작아지므로, learning rate가 그대로여도 걸음이 0.3, 0.246, 0.2017로 짧아진다.

learning rate를 $\eta = 0.12$로 키우면 첫 걸음부터 달라진다.

| learning rate | 걸음 0의 $w$와 loss | 걸음 1의 $w$와 loss |
|---|---|---|
| 0.01 | 2, loss 25 | 1.7, loss 16.81 |
| 0.12 | 2, loss 25 | −1.6, loss 33.64 |

$0.12 \cdot 30 = 3.6$만큼 움직이니 $w$가 바닥 $1/3$을 훌쩍 넘어 반대편 −1.6에 떨어지고, loss는 오히려 33.64로 커졌다. 방향은 맞았지만 걸음이 너무 컸다. 같은 식을 코드로 세 걸음 돌려 본다. 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다.

```python
import numpy as np

x, y = np.float64(3.0), np.float64(1.0)    # 2.2장 §1의 예제 하나

def loss(w):
    return (w * x - y) ** 2

def grad(w):
    return 2 * (w * x - y) * x             # dL/dw

for eta in (0.01, 0.12):                   # learning rate 두 값
    w = np.float64(2.0)                    # 시작 parameter
    print(f"eta={eta}  w={w:.4f}  loss={loss(w):.4f}")
    for step in range(1, 4):
        w = w - eta * grad(w)              # update rule
        print(f"  step {step}  w={w:.4f}  loss={loss(w):.4f}")
```

```text
eta=0.01  w=2.0000  loss=25.0000
  step 1  w=1.7000  loss=16.8100
  step 2  w=1.4540  loss=11.3030
  step 3  w=1.2523  loss=7.6002
eta=0.12  w=2.0000  loss=25.0000
  step 1  w=-1.6000  loss=33.6400
  step 2  w=2.5760  loss=45.2660
  step 3  w=-2.2682  loss=60.9099
```

`grad`는 chain rule(연쇄 법칙)로 구한 $2(wx - y) \cdot x$이고, $x = 3$을 넣으면 $18w - 6$과 같다. $\eta = 0.01$의 세 줄은 손 계산 표와 같다. $\eta = 0.12$에서는 $w$가 바닥의 양쪽을 오가며 점점 멀어지고, loss가 33.64, 45.266, 60.9099로 커진다.

![learning rate 0.01과 0.12로 밟은 gradient descent 세 걸음](../figures/03-01-descent-steps.svg)

그림: loss 곡선 $L(w) = (3w - 1)^2$ 위의 세 걸음. 위는 $\eta = 0.01$로 바닥 쪽으로 조금씩 내려가고, 아래는 $\eta = 0.12$로 바닥을 넘어 양쪽을 오가며 loss가 커진다. 점 옆의 숫자는 걸음 번호다.

learning rate가 어디부터 너무 큰지, 데이터가 많을 때 learning rate와 반복 횟수를 바꾸면 무엇이 달라지는지는 [3.2장](03-02-build-linear-regression.md#실행-결과)에서 직접 돌려 본다.

### 3.3 언제 멈추나

gradient descent는 gradient의 모든 원소가 0, 실제로는 0에 아주 가까울 때 수렴한다 [@Goodfellow2016]. gradient가 0이면 update rule이 parameter를 더 바꾸지 않기 때문이다. 이 장의 코드처럼 반복 횟수를 미리 정해 두고 그만큼 돌린 뒤 멈추기도 한다. 그 횟수 역시 학습이 아니라 사람이 정하는 값이다(§4).

### 3.4 왜 한 번에 풀지 않고 반복하나

gradient가 0인 자리를 찾는 것이 목표라면, $\nabla J = 0$을 식으로 풀어 그 자리로 바로 가면 된다. 경우에 따라서는 실제로 그렇게 할 수 있다 [@Goodfellow2016]. 이 장의 예라면 $18w - 6 = 0$에서 $w = 1/3$이다. 이렇게 반복 없이 식을 풀어 얻은 답을 closed-form solution(닫힌 형태의 해)이라 한다. linear regression은 gradient가 0인 조건을 연립방정식으로 풀 수 있고, 그 식을 계산하는 것 자체가 단순한 학습 알고리즘이다 [@Goodfellow2016]. 그 식과 gradient descent의 결과를 비교하는 것은 [3.2장 §6](03-02-build-linear-regression.md#6-답-맞춰-보기-closed-form)에서 한다.

모델을 nonlinear로 바꾸면 사정이 달라진다. 대부분의 cost function을 closed form으로 풀 수 없게 되어, gradient descent 같은 반복 수치 optimization을 써야 한다 [@Goodfellow2016]. neural network(신경망)가 그렇다. 그래서 deep learning의 학습은 반복법이다.

반복법으로 찾은 바닥이 가장 낮은 바닥인지도 따져야 한다. convex function(볼록 함수)은 그래프 위 두 점을 잇는 선분이 그 두 점 사이에서 언제나 그래프보다 아래로 내려가지 않는 함수다 [@Deisenroth2020]. 이 장의 $L(w) = (3w - 1)^2$ 같은 포물선이 그렇다. local minimum(지역 최솟값)은 가까운 주변의 모든 점보다 함수 값이 낮은 점이고, global minimum(전역 최솟값)은 전체에서 함수 값이 가장 낮은 점이다. convex function에서는 모든 local minimum이 global minimum이다 [@Goodfellow2016]. 곧 convex인 loss에서는 local minimum까지 내려가기만 하면 그곳이 가장 낮은 곳이다. learning rate가 너무 크거나(§3.2) 반복을 일찍 멈추면(§3.3) 거기까지 가지 못할 수 있다. 여기서 convex인지 따지는 대상은 parameter의 함수로 본 loss $J(\boldsymbol{\theta})$이고, 그 모양은 loss의 식과 모델이 함께 정한다. linear regression 같은 linear model은 closed form으로 풀거나, convex function을 최소로 하는 optimization 기법으로 효율적이고 안정적으로 학습할 수 있다 [@Goodfellow2016]. 반면 neural network는 nonlinearity 때문에 흔히 쓰는 loss 대부분이 parameter에 대해 convex가 아니게 된다 [@Goodfellow2016]. neural network의 loss에는 local minimum이 여럿 있을 수 있다 [@Goodfellow2016]. 이것이 학습에 어떤 문제를 일으키는지는 [4.7장 §6](../part04-deep-learning/04-07-training-stability.md#6-local-minimumsaddle-pointplateau)에서 본다.

### 3.5 이 절이 다루지 않는 것

이 장의 gradient descent는 학습 데이터 전체로 gradient를 구해 한 걸음을 간다. 데이터가 많을 때 gradient를 구하는 단위(mini-batch·step·epoch)는 [4.1장](../part04-deep-learning/04-01-batch-step-epoch.md)에서, 걸음을 정하는 여러 방법(stochastic gradient descent(SGD, 확률적 경사 하강법), Adam 등)은 [4.5장](../part04-deep-learning/04-05-optimizers-learning-rate.md)에서 본다. 코드에서 update rule을 담은 객체가 optimizer(옵티마이저)다([2.5장 §4.4](../part02-math-and-tools/02-05-pytorch-basics.md#44-grad는-더해진다)).

> **핵심** gradient descent의 한 걸음은 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$다. 방향은 gradient가 정하고, 걸음 크기는 learning rate와 gradient의 크기가 함께 정한다. learning rate가 너무 크면 바닥을 넘어가 loss가 커질 수 있다.

## 4. parameter와 hyperparameter

### 4.1 정의

§3의 learning rate $\eta$는 gradient descent가 고치지 않았다. update rule은 $w$만 바꾸고, $\eta$는 처음 정한 값 그대로였다. 이런 값을 hyperparameter라 한다. hyperparameter는 학습 알고리즘의 동작을 조절하는 설정이고, 그 값은 학습 알고리즘 자신이 고치지 않는다 [@Goodfellow2016]. machine learning 알고리즘은 대부분 학습 알고리즘 밖에서 정해야 하는 hyperparameter를 가진다 [@Goodfellow2016]. Google의 용어집은 hyperparameter를 학습을 여러 번 돌리는 사이에 사람이나 hyperparameter tuning 서비스가 조정하는 변수로, parameter를 모델이 학습 중에 배우는 weight와 bias로 정의한다 [@Google2026].

| | parameter | hyperparameter |
|---|---|---|
| 누가 정하나 | 학습 알고리즘(gradient descent 등) | 사람, 또는 hyperparameter를 찾는 다른 절차 |
| 언제 정하나 | 학습 중에 걸음마다 바뀐다 | 학습을 시작하기 전에 정하고, 학습 중에는 그대로다 |
| 예 | weight, bias | learning rate, 반복 횟수, layer 수, 다항식 모델의 차수 |
| 학습이 끝나면 | 모델 파일에 남는다(§5) | 구조 설정은 설정 파일에 남고, learning rate 같은 학습 설정은 따로 기록하지 않으면 사라질 수 있다(§5) |

표의 예 가운데 다항식 모델의 차수는 Goodfellow 등의 교과서가 드는 예다 [@Goodfellow2016]. layer 수는 학습이 바꾸지 않는 모델 구조의 설정이므로 정의대로 hyperparameter다. [1.2장 §2.6](../part01-big-picture/01-02-naming-axes.md#26-규모와-활용-얼마나-크고-어떻게-쓰나)의 「8B」 같은 숫자는 parameter의 개수다. 그 개수는 layer 수나 hidden 크기 같은 구조 설정이 정하고, 학습은 parameter의 개수가 아니라 값을 바꾼다. batch 크기는 [4.1장 §2.3](../part04-deep-learning/04-01-batch-step-epoch.md#23-batch-크기는-hyperparameter다), decision tree(결정 트리)의 깊이는 [3.9장 §4.4](03-09-classical-ml.md#44-깊이는-hyperparameter다)에서 hyperparameter로 다시 만난다.

hyperparameter라고 해서 원리상 학습할 수 없는 것은 아니다. 다른 학습 알고리즘이 hyperparameter를 배우게 하는 중첩된 절차를 짤 수도 있다 [@Goodfellow2016]. 핵심은 「이 학습 알고리즘이 고치지 않는다」는 것이다.

### 4.2 왜 학습 데이터로 고르지 않나

hyperparameter도 이것저것 바꿔 보고 학습 데이터의 loss가 가장 작은 것을 고르면 되지 않을까? 어떤 설정은 optimization이 어려워서 hyperparameter로 남겨 두지만, 더 흔한 까닭은 그 설정을 학습 데이터로 정하는 것이 맞지 않기 때문이다 [@Goodfellow2016].

다항식 모델의 차수로 생각해 본다. 차수가 높을수록 모델은 더 구불구불한 곡선을 만들 수 있어 학습 데이터를 더 잘 맞춘다. 차수를 학습 데이터의 loss로 고르면 언제나 가장 높은 차수를 고르게 되고, 모델은 overfitting한다 [@Goodfellow2016]. 학습 데이터의 loss는 줄지만 새 데이터의 loss는 커진다(§2.4).

그래서 학습 알고리즘이 보지 않은 예제로 hyperparameter를 고른다. 이 예제 모음이 [1.3장 §2.4](../part01-big-picture/01-03-model-lifecycle.md#24-학습-데이터로-weight를-정한다)의 validation set(검증 세트)이고, 학습 데이터에서 떼어 내 만든다 [@Goodfellow2016]. 데이터를 어떻게 나누는지는 [3.4장](03-04-data-splits.md#4-나누는-법)에서, hyperparameter를 체계적으로 찾는 법은 12.3장에서 본다.

> **주의** 다항식 차수처럼 모델의 표현력을 정하는 hyperparameter는 「학습 데이터의 loss가 가장 작은 설정」으로 고를 수 없다 [@Goodfellow2016]. 표현력을 키우는 쪽의 설정이 학습 데이터에서는 언제나 이기기 때문이다 [@Goodfellow2016].

## 5. 학습이 끝나면 무엇이 남나

학습 중이나 학습이 끝난 뒤 모델 parameter의 상태를 담은 데이터가 [checkpoint(체크포인트)](../part01-big-picture/01-03-model-lifecycle.md#24-학습-데이터로-weight를-정한다)다 [@Google2026]. §1의 표대로 학습이 바꾼 것은 parameter 값뿐이므로, 학습의 결과물도 parameter 값이다.

그런데 parameter 값만으로는 모델을 돌릴 수 없다. 그 값을 어떤 계산 모양에 넣을지도 알아야 한다. [2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)에서 본 대로 transformers 라이브러리에서는 모델 코드가 설정 파일의 layer 수, vocabulary(어휘) 크기 같은 속성으로 architecture(구조)를 만들고, checkpoint는 그 architecture에 채울 weight다 [@HuggingFace2026e].

[2.6장 §4.1](../part02-math-and-tools/02-06-dev-environment.md#41-git-저장소로-두는-모델과-dataset)에서 본 SmolLM2-135M 저장소에도 `config.json`과 `model.safetensors`가 따로 있다 [@HuggingFace2025]. 이 장의 말로 나누면 다음과 같다.

| 파일 | 담은 것 | 이 장의 말로 |
|---|---|---|
| `model.safetensors` | tensor(텐서)로 저장한 weight([2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)) | parameter 값. 학습이 정했다 |
| `config.json` | layer 수, hidden 크기, vocabulary 크기 같은 구조 설정 | 구조를 정하는 hyperparameter. 사람이 정했다 |

고정한 버전(revision 93efa2f)의 SmolLM2-135M `config.json`에는 구조 설정은 있지만 learning rate나 optimizer 항목은 없다 [@HuggingFace2025]. 이 모델의 학습에 관한 정보(학습한 token(토큰) 수, 수치 형식, 학습 프레임워크)는 model card(모델 카드) 본문에 적혀 있다 [@HuggingFace2025].

학습을 다시 돌려 같은 결과를 얻으려면 learning rate, 반복 횟수 같은 학습 hyperparameter도 알아야 한다. 이 모델처럼 모델 파일 밖에 적혀 있을 수 있으니, 직접 학습할 때는 학습 설정을 함께 기록해 둔다. 실험을 기록하는 법은 12.2장에서 본다.

## 6. (심화) 두 loss는 어디서 왔나

§2.3에서 regression에는 MSE를, classification에는 cross-entropy를 쓴다고 했다. 두 loss는 따로 고안한 것이 아니라 같은 원리에서 나온다. 그 원리가 [2.3장 §7](../part02-math-and-tools/02-03-probability-statistics.md#7-likelihood와-maximum-likelihood)의 MLE다.

classification 쪽은 이미 보았다. 모델이 class마다 확률을 내면, 데이터의 negative log-likelihood(NLL, 음의 로그 가능도)를 줄이는 것이 정답 class 확률의 $-\log$를 줄이는 것이었다([2.4장 §5](../part02-math-and-tools/02-04-information-theory.md#5-분류-loss로-쓰는-까닭)). machine learning에서 가장 흔한 cost function이 NLL이고, 그것을 최소로 하는 것이 MLE다 [@Goodfellow2016].

regression도 모델이 확률을 낸다고 보면 같은 길을 간다. 모델이 출력을 정확히 맞히지는 못하고, 정답은 예측을 중심으로 [normal distribution(정규 분포)](../part02-math-and-tools/02-03-probability-statistics.md#3-자주-쓰는-distribution)을 따라 흩어진다고 가정한다. 곧 입력 $\mathbf{x}$가 주어질 때 정답 $y$의 distribution을, 평균이 예측 $\hat{y}(\mathbf{x}; \mathbf{w})$이고 variance(분산)가 미리 정한 상수 $\sigma^2$인 normal distribution으로 둔다 [@Goodfellow2016].

$$p(y \mid \mathbf{x}) = \mathcal{N}\big(y;\, \hat{y}(\mathbf{x}; \mathbf{w}),\, \sigma^2\big)$$

예제 $m$개가 independent and identically distributed(i.i.d., 독립 동일 분포)이면 conditional log-likelihood(조건부 로그 가능도)는 예제마다의 log 확률의 합이고, normal distribution의 식을 넣어 정리하면 다음과 같다 [@Goodfellow2016].

$$\sum_{i=1}^{m} \log p\big(y^{(i)} \mid \mathbf{x}^{(i)}\big) = -m \log \sigma - \frac{m}{2}\log(2\pi) - \sum_{i=1}^{m} \frac{\big(\hat{y}^{(i)} - y^{(i)}\big)^2}{2\sigma^2}$$

$\hat{y}^{(i)}$는 $i$번째 예제의 예측이고, $\sigma$는 정답이 예측을 중심으로 흩어진 정도를 정하는 standard deviation(표준편차)이다. 이 값을 가장 크게 하는 $\mathbf{w}$를 찾는다. 첫 두 항은 $\mathbf{w}$와 상관없으니 빼도 된다 [@Bishop2006]. 남은 항은 제곱합에 양의 상수 $\frac{1}{2\sigma^2}$를 곱하고 부호를 뒤집은 것이다. 양의 상수를 곱해도 가장 크거나 작은 자리는 바뀌지 않고, 부호를 뒤집어 최대화를 최소화로 바꿔도 같다 [@Bishop2006]. 그러니 log-likelihood를 최대로 하는 $\mathbf{w}$는 제곱합 $\sum_i (\hat{y}^{(i)} - y^{(i)})^2$을 최소로 하는 $\mathbf{w}$다. 제곱합을 $m$으로 나눈 것이 MSE이므로, 둘은 값은 다르지만 같은 parameter를 고른다 [@Goodfellow2016].

이것이 MSE를 MLE 절차로 쓸 수 있는 근거다 [@Goodfellow2016]. Bishop의 교과서도 Gaussian noise(잡음)를 가정하면 likelihood(가능도) 최대화가 제곱합 오차 최소화와 같다는 것을 곡선 맞추기와 linear model에서 보인다 [@Bishop2006].

| 과제 | 출력의 distribution 가정 | NLL에서 나오는 loss |
|---|---|---|
| regression | 평균이 예측이고 variance가 고정된 normal distribution | MSE |
| classification(class 둘) | Bernoulli distribution(베르누이 분포) | binary cross-entropy(이진 교차 엔트로피) |
| classification(class 여럿) | categorical distribution(범주형 분포) | cross-entropy |

같은 원리의 두 경우라는 것은 실용적인 뜻이 있다. 출력에 맞는 distribution을 하나 정하면 loss는 그 distribution의 NLL로 따라 나온다. 반대로 MSE를 maximum likelihood로 읽으면, 정답이 어느 입력에서나 같은 variance로 예측을 중심으로 종 모양으로 흩어진다고 가정한 것이다. 이 가정이 데이터와 맞지 않을 때 다른 loss를 고르는 법은 [4.4장 §2](../part04-deep-learning/04-04-loss-functions.md#2-regression-msemaehuber)에서 본다. 넓은 뜻에서 MSE도 cross-entropy라고 부를 수 있다는 것은 [2.4장 §5.3](../part02-math-and-tools/02-04-information-theory.md#53-class가-둘이면-binary-cross-entropy)의 「표준과 관례」에서 보았다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| parameter와 hyperparameter | parameter는 학습 알고리즘이 걸음마다 고치는 값이다(weight, bias). hyperparameter는 학습 알고리즘의 동작을 정하지만 학습이 고치지 않는 설정이다(learning rate, 반복 횟수, layer 수) |
| parameter의 값과 parameter의 개수 | 학습은 값을 바꾼다. 개수는 사람이 정한 구조가 정하고, 학습하는 동안 그대로다 |
| loss와 평가 점수 | loss는 학습이 gradient를 구해 줄이는 값이다. accuracy(정확도)처럼 사람이 성능을 읽는 점수는 [3.6장 §2](03-06-evaluation-design.md#2-loss와-metric은-다르다)에서 본다. 둘은 다를 수 있다. 맞힘·틀림만 세는 0-1 loss(0-1 손실)는 쓸모 있는 derivative가 없어 gradient descent로 직접 줄이기 어렵다 [@Goodfellow2016] |
| 학습 데이터의 loss와 새 데이터의 loss | 학습이 줄이는 것은 학습 데이터의 평균 loss(ERM)다. 바라는 것은 새 데이터의 loss(risk)가 작은 것이다. 둘의 차이는 [3.4장](03-04-data-splits.md#2-고르면-점수가-부풀려진다)과 [3.5장](03-05-overfitting-generalization.md#1-generalization-새-데이터에서의-성능)에서 잰다 |
| gradient descent와 optimizer | gradient descent는 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$라는 절차다. optimizer는 update rule을 구현한 코드 객체이고, gradient descent 말고도 여러 규칙이 있다([4.5장](../part04-deep-learning/04-05-optimizers-learning-rate.md)) |
| 학습과 inference(추론) | 학습은 parameter 값을 바꾼다. inference는 정해진 parameter로 출력만 계산한다([1.3장 §3](../part01-big-picture/01-03-model-lifecycle.md#3-학습과-inference)) |

## 정리

- 모델은 $f(\mathbf{x}; \boldsymbol{\theta})$다. 틀이 hypothesis space를 정하고, 학습은 그 안에서 parameter 값을 고른다. 학습하는 동안 구조, parameter 개수, 데이터, loss의 정의는 그대로다.
- 학습은 학습 데이터의 평균 loss $J(\boldsymbol{\theta}) = \frac{1}{m}\sum_i L^{(i)}$를 최소로 하는 optimization이다. 진짜 목표인 새 데이터의 loss 대신 이것을 줄이는 것을 ERM이라 한다.
- gradient descent는 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$를 반복한다. $L(w) = (3w - 1)^2$에서 $\eta = 0.01$이면 loss가 25, 16.81, 11.303, 7.6002로 줄고, $\eta = 0.12$이면 33.64로 커진다.
- closed-form solution이 있는 모델도 있지만 neural network는 없어서 반복법을 쓴다. convex function이면 local minimum이 곧 global minimum이라 그곳까지 내려가면 가장 낮은 곳이고, neural network에서는 흔히 쓰는 loss 대부분이 parameter에 대해 convex가 아니다.
- hyperparameter는 학습 알고리즘이 고치지 않는 설정이다. 다항식 차수처럼 표현력을 정하는 hyperparameter는 학습 데이터의 loss로 고르면 늘 큰 쪽을 고르므로, hyperparameter는 validation set으로 고른다.
- 학습 뒤 남는 것은 parameter 값(checkpoint)이다. 구조 설정은 설정 파일에 함께 두지만 학습 hyperparameter는 따로 기록해야 할 수 있다.
- MSE와 cross-entropy는 모두 출력 distribution의 NLL에서 나온다. 정답이 예측을 중심으로 normal distribution으로 흩어진다고 가정하면, 그 NLL과 MSE는 상수와 양의 배율만 달라 같은 parameter를 고른다.

## 확인 문제

1. §3.2의 예($x = 3$, $y = 1$, $L(w) = (3w - 1)^2$)에서 $w = 2$, $\eta = 0.05$로 gradient descent를 한 걸음 가라. 새 $w$와 loss는 얼마인가?
2. 다음 설정을 parameter와 hyperparameter로 나누라. (a) 첫 layer의 weight matrix (b) learning rate (c) 반복 횟수 (d) 마지막 layer의 bias (e) layer 수
3. 다항식 모델의 차수를 1, 3, 9 가운데서 고른다. 셋을 학습 데이터로 학습하고 학습 데이터의 loss가 가장 작은 차수를 고르면 무엇이 문제인가?
4. 학습하는 동안 바뀌지 않는 것을 셋 들라.
5. (심화) MSE를 maximum likelihood로 보려면 정답 $y$에 대해 어떤 가정을 해야 하나? 그 가정에서 log-likelihood의 어느 항이 빠지고, 왜 빠져도 되나?

<details>
<summary>답</summary>

1. gradient는 $18 \cdot 2 - 6 = 30$이다. $w \leftarrow 2 - 0.05 \cdot 30 = 0.5$이고, loss는 $(3 \cdot 0.5 - 1)^2 = 0.25$다. $\eta = 0.01$의 첫 걸음(16.81)보다 훨씬 많이 줄었다.
2. parameter는 (a)와 (d)다. 학습이 걸음마다 고친다. hyperparameter는 (b), (c), (e)다. 학습을 시작하기 전에 정하고 학습이 고치지 않는다.
3. 차수가 높을수록 학습 데이터를 더 잘 맞추므로 언제나 9를 고른다. 그 모델은 학습 데이터를 외워 새 데이터에서 loss가 클 수 있다(overfitting). 학습에 쓰지 않은 validation set의 loss로 골라야 한다.
4. 예: 모델의 계산 모양, parameter의 개수와 shape, 학습 데이터, loss의 정의, learning rate 같은 hyperparameter. 바뀌는 것은 parameter의 값뿐이다.
5. 입력이 주어질 때 정답이 예측을 평균으로 하고 variance가 고정된 normal distribution을 따른다고 가정한다. 예제는 i.i.d.로 본다. $-m\log\sigma$와 $-\frac{m}{2}\log(2\pi)$는 parameter와 상관없는 상수라 빠지고, 남은 항의 양의 배수 $\frac{1}{2\sigma^2}$도 최댓값을 주는 parameter를 바꾸지 않는다. 그래서 log-likelihood의 최대화가 제곱합, 곧 MSE의 최소화와 같아진다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 4.3절, 5.1~5.5절, 5.10절, 8.1절. gradient descent, hypothesis space와 hyperparameter, maximum likelihood로 본 MSE, 알고리즘을 부품으로 나누는 관점, empirical risk minimization을 이 장보다 일반적인 꼴로 정리한다
- [@Bishop2006] 1.2.5절과 3.1.1절. Gaussian noise 가정에서 제곱합 오차가 나오는 과정을 곡선 맞추기와 linear model로 보인다
- [@Deisenroth2020] 7장과 8.2절. convex optimization과 empirical risk minimization을 수학 쪽에서 정리한다
