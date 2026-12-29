# 3.3 학습 신호: supervised·unsupervised·self-supervised·reinforcement learning

> **수준** L2 · **선수** [3.1 학습이란: 모델·loss·optimization](03-01-model-loss-optimization.md) · **이 장의 질문** 정답은 어디서 오나? 라벨이 없어도 학습할 수 있나?

## 한눈에

- 학습 신호는 objective(목적 함수)가 모델의 출력을 무엇과 비교하느냐로 가른다. supervised learning(지도 학습)은 사람이 붙인 label(라벨)과, self-supervised learning(자기지도 학습)은 데이터에서 떼어 낸 정답과 비교한다. unsupervised learning(비지도 학습)에는 비교할 정답이 없고, reinforcement learning(RL, 강화 학습)은 정답 대신 reward(보상)라는 점수를 받는다.
- label이 없어도 학습할 수 있다. k-means(k-평균)는 점과 가장 가까운 중심 사이 거리 제곱의 합을 줄이는 objective만으로 데이터를 cluster(군집)로 나눈다.
- self-supervised learning은 label 없는 데이터에서 (입력, 정답) 쌍을 만들어 supervised learning과 같은 loss(손실)로 배운다. 사람이 label을 붙이지 않으니 데이터를 크게 모을 수 있어 pre-training(사전학습)의 신호가 된다.
- reinforcement learning은 무엇이 정답인지 듣지 않고, 해 본 action(행동)의 결과로 reward를 받는다. reward는 늦게 올 수 있고, 더 나은 action을 찾으려면 아직 해 보지 않은 action도 시도해야 한다.
- weak supervision(약한 지도)은 정답의 질을 낮추고 양을 크게 늘리는 선택이다. 인터넷 자막, 이미지에 붙은 글, hashtag, 사람이 짠 규칙이 그런 정답이다.

## 1. 정답은 loss 안 어디에 있나

[3.1장 §2.2](03-01-model-loss-optimization.md#22-예제-하나의-loss와-평균-j)의 평균 loss에는 정답 $y^{(i)}$가 들어갈 자리가 있다.

$$J(\boldsymbol{\theta}) = \frac{1}{m}\sum_{i=1}^{m} L\big(f(\mathbf{x}^{(i)}; \boldsymbol{\theta}),\, y^{(i)}\big)$$

$\hat{y}^{(i)} = f(\mathbf{x}^{(i)}; \boldsymbol{\theta})$가 예측이고, 예제별 loss $L$은 그 예측을 $y^{(i)}$와 비교한다. 이 장은 그 자리를 무엇이 채우는지 묻는다. 학습 신호의 이름들은 [1.4장 §2.1](../part01-big-picture/01-04-training-methods-map.md#21-학습-신호-정답이-어떤-형태로-오나)에서 표로 보았다. 여기서는 이름 대신 objective가 모델의 출력을 무엇과 비교하는지를 본다.

Goodfellow 등의 교과서는 machine learning(머신러닝) 알고리즘을 학습 중에 어떤 experience(경험)를 할 수 있느냐에 따라 크게 unsupervised와 supervised로 나눈다 [@Goodfellow2016]. 여기서 experience는 학습 데이터의 모양이다. 데이터의 모양이 정해지면 objective가 비교할 대상도 정해진다.

| 신호 | 학습 데이터의 모양 | objective가 출력을 비교하는 것 | 신호를 만드는 쪽 |
|---|---|---|---|
| supervised | (입력 $\mathbf{x}$, 정답 $y$) 쌍 | 사람이 붙인 label $y$ | 사람 |
| unsupervised | 입력 $\mathbf{x}$만 | 비교할 정답이 없다. 데이터와 모델이 찾은 구조가 얼마나 잘 맞는지를 잰다 | 없음 |
| self-supervised | $\mathbf{x}$에서 만든 (입력 $\mathbf{x}'$, 정답 $y'$) 쌍 | 데이터에서 떼어 낸 정답 $y'$ | 데이터 자신 |
| reinforcement | 모델이 한 action과 돌아온 reward | 정답이 없다. reward를 키운다 | environment(환경) |

![네 학습 신호에서 objective가 출력을 비교하는 대상](../figures/03-03-signal-comparison.svg)

그림: 네 학습 신호에서 objective가 모델의 출력을 무엇과 비교하나. supervised와 self-supervised는 예측을 정답과 비교하고, unsupervised는 정답 없이 데이터와 찾은 구조가 얼마나 잘 맞는지를 재며, 맨 아래 reinforcement learning은 action을 environment에 보내고 reward를 받는다.

표의 넷은 서로 깔끔하게 갈리지 않는다. supervised와 unsupervised는 형식적으로 정의된 용어가 아니고, 둘의 경계는 자주 흐려진다 [@Goodfellow2016]. 어떤 값이 입력의 일부인지, 누군가 준 정답인지를 가르는 객관적인 기준이 없기 때문이다 [@Goodfellow2016]. §3 끝에서 그 흐린 경계의 대표적인 예를 본다.

## 2. supervised learning: 사람이 붙인 label

### 2.1 (입력, 정답) 쌍으로 배운다

supervised learning의 학습 데이터는 예제마다 label이나 target이 붙은 dataset(데이터셋)이다 [@Goodfellow2016]. 3부의 표기로는 쌍 $(\mathbf{x}^{(i)}, y^{(i)})$가 $m$개 있다. 정답 $y$가 실수면 regression(회귀), class(클래스)면 classification(분류)이다([3.1장 §2.3](03-01-model-loss-optimization.md#23-출력에-따라-다른-loss-regression과-classification)). loss는 예측 $\hat{y}^{(i)}$를 바로 이 $y^{(i)}$와 비교한다. regression이면 mean squared error(MSE, 평균 제곱 오차), classification이면 cross-entropy(교차 엔트로피)다.

확률로 말하면 supervised learning은 입력 $\mathbf{x}$와 정답 $y$를 보고, 대개 $p(y \mid \mathbf{x})$를 추정해 $\mathbf{x}$로 $y$를 예측하도록 배운다 [@Goodfellow2016]. 이 conditional probability(조건부 확률)를 maximum likelihood estimation(MLE, 최대 가능도 추정)으로 맞추는 것이 [2.3장 §7.3](../part02-math-and-tools/02-03-probability-statistics.md#73-학습은-log-likelihood를-키운다)의 내용이었다. supervised라는 이름은 가르치는 사람이 정답 $y$를 주며 기계에게 할 일을 보여 준다는 관점에서 왔다 [@Goodfellow2016].

이 신호의 대가는 label이다. 예제마다 누군가 정답을 붙여야 한다([1.3장 §2.3](../part01-big-picture/01-03-model-lifecycle.md#23-labeling-정답을-붙인다)). 2017년의 Snorkel 논문은 학습 데이터에 label을 붙이는 일이 machine learning 시스템을 배포하는 데 점점 가장 큰 병목이 되고 있다고 지적했다 [@Ratner2017]. §4와 §6은 이 비용을 줄이는 두 길이다.

### 2.2 대표 dataset: ImageNet

supervised learning의 대표 dataset이 ImageNet이다. [1.5장 §2.1](../part01-big-picture/01-05-landmark-models.md#21-resnet-아주-깊은-cnn을-학습할-수-있게)에서 ImageNet의 분류 체계와 전체 규모, 그리고 ResNet이 그 1000개 class 부분집합으로 배웠다는 것을 보았다. 여기서는 그 부분집합이 supervised dataset으로 어떻게 짜여 있는지를 본다.

ImageNet Large Scale Visual Recognition Challenge(ILSVRC)의 image classification(이미지 분류) task(과제)에서 2012~2014년에 쓴 dataset은 다음과 같다 [@Russakovsky2015].

| split | 이미지 수 | class당 |
|---|---|---|
| training | 1,281,167 | 732~1300 |
| validation | 50,000 | 50 |
| test | 100,000 | 100 |

class는 1000개다 [@Russakovsky2015]. 1000개 class는 해마다 바뀌었지만, 같은 해의 image classification task와 single-object localization(단일 객체 위치 찾기) task에서는 같았다 [@Russakovsky2015].

눈여겨볼 것은 test split이다. 공개한 dataset은 사람이 주석을 단 training 이미지와, 주석 없이 공개한 test 이미지로 되어 있다 [@Russakovsky2015]. 참가자는 test 이미지에 예측을 달아 evaluation server에 내고 점수만 받는다 [@Russakovsky2015]. 2010년 test 주석은 나중에 공개했지만, 그 뒤로는 test 주석을 숨겨 왔다 [@Russakovsky2015]. 주최 측은 test 주석까지 공개하면 test 데이터에 overfitting(과적합)할 여지가 너무 크다고 보았다 [@Russakovsky2015]. 대회가 끝난 뒤에도 evaluation server로 평가할 수 있게 했고, test 데이터에 parameter(파라미터)를 맞추는 일을 막으려고 팀당 제출을 주 2회로 제한했다 [@Russakovsky2015]. [1.3장 §2.5](../part01-big-picture/01-03-model-lifecycle.md#25-평가-학습에-쓰지-않은-데이터로-잰다)의 test set(테스트 세트)을 공개 대회에서 지키는 한 방법이다. 데이터를 어떻게 나누고 지키는지는 [3.4장](03-04-data-splits.md)에서 본다.

사람이 붙인 label이라도 모두 맞지는 않는다. 널리 쓰는 dataset의 평가용 데이터에서 틀린 label이 발견된 일은 [1.3장 §2.3](../part01-big-picture/01-03-model-lifecycle.md#23-labeling-정답을-붙인다)의 「주의」에서 보았다. label을 붙이는 기준과 검수 같은 생산 과정은 [6.9장](../part06-computer-vision/06-09-labels.md#6-label-생산)에서 본다. 기준 label이 틀린 곳에서 점수가 무엇을 재게 되는지는 [3.6장 §4](03-06-evaluation-design.md#4-기준-label을-모델이-만들었다면)에서 본다. 그 절은 기준 label을 모델이 만든 경우로 계산하지만, 사람이 붙인 label이 틀린 경우에도 같은 결과가 나온다.

## 3. unsupervised learning: 비교할 정답이 없다

### 3.1 무엇을 배우나

unsupervised learning의 학습 데이터는 입력 $\mathbf{x}$뿐이다. 알고리즘은 feature(특징)가 많은 dataset을 보고 그 구조의 쓸모 있는 성질을 배운다 [@Goodfellow2016]. deep learning(딥러닝)에서는 보통 dataset을 만든 probability distribution(확률 분포) 전체를 배우려 한다 [@Goodfellow2016]. 일부 알고리즘은 dataset을 비슷한 예제끼리 모은 cluster로 나누는 clustering(군집화)을 한다 [@Goodfellow2016].

비공식적으로 unsupervised learning은 사람이 예제에 주석을 다는 노동 없이 distribution(분포)에서 정보를 뽑으려는 시도 대부분을 가리킨다 [@Goodfellow2016]. 정답 $y$가 없으니 objective는 예측과 정답을 비교할 수 없다. 대신 데이터와 모델이 찾은 구조가 얼마나 잘 맞는지를 잰다. clustering의 대표 알고리즘 k-means로 그 모양을 본다.

### 3.2 k-means의 objective

k-means는 데이터를 서로 가까운 예제들로 이루어진 $K$개의 cluster로 나눈다 [@Goodfellow2016]. cluster마다 중심 $\boldsymbol{\mu}_k$를 하나씩 두고, 각 점과 그 점이 배정된 중심 사이의 거리 제곱을 모두 더한 값을 가장 작게 하는 배정과 중심을 찾는다 [@Bishop2006]. 점 $\mathbf{x}^{(i)}$가 cluster $k$에 배정되면 $r_{ik} = 1$, 아니면 $r_{ik} = 0$으로 적는다 [@Bishop2006]. 그러면 objective는 다음과 같다 [@Bishop2006].

$$J = \sum_{i=1}^{m}\sum_{k=1}^{K} r_{ik}\,\big\lVert \mathbf{x}^{(i)} - \boldsymbol{\mu}_k \big\rVert^2$$

$m$은 점의 수, $K$는 cluster의 수다. $r_{ik}$는 점 하나에 대해 $k$ 가운데 하나만 1이므로, 안쪽 합은 그 점이 배정된 중심까지의 거리 제곱 하나다. $\lVert \cdot \rVert^2$는 vector(벡터) 원소의 제곱합이다.

이 식을 [3.1장 §2.1](03-01-model-loss-optimization.md#21-알고리즘은-부품의-조합이다)의 부품으로 읽어 본다. 데이터는 label 없는 $\mathbf{x}^{(i)}$들이다. 모델의 parameter는 중심 $\boldsymbol{\mu}_1, \dots, \boldsymbol{\mu}_K$다. 배정 $r_{ik}$도 $J$를 줄이며 고르지만, 중심이 정해지면 점마다 가장 가까운 중심으로 정해지므로 학습이 끝난 뒤 남기는 값은 중심뿐이다. objective는 $J$다. 3.1장의 $J$처럼 줄이려는 값이지만 평균이 아니라 합이다. 어디에도 정답 $y$가 없다. 그래도 $J$를 줄이는 일은 parameter를 고르는 optimization(최적화)이고, 그래서 학습이다.

### 3.3 두 단계를 번갈아

$J$를 줄이는 방법은 gradient descent(경사 하강법)가 아니다. 중심의 초깃값을 정한 뒤 두 단계를 번갈아 한다 [@Bishop2006].

1. 배정: 중심을 고정하고, 각 점을 가장 가까운 중심의 cluster에 배정한다 [@Bishop2006].
2. 갱신: 배정을 고정하고, 각 중심을 그 cluster에 배정된 점들의 평균으로 옮긴다 [@Bishop2006].

갱신 단계는 $J$를 $\boldsymbol{\mu}_k$로 미분해 0으로 둔 결과다.

$$\frac{\partial J}{\partial \boldsymbol{\mu}_k} = 2\sum_{i=1}^{m} r_{ik}\,\big(\boldsymbol{\mu}_k - \mathbf{x}^{(i)}\big) = \mathbf{0} \quad\Rightarrow\quad \boldsymbol{\mu}_k = \frac{\sum_{i} r_{ik}\,\mathbf{x}^{(i)}}{\sum_{i} r_{ik}}$$

분모 $\sum_i r_{ik}$는 cluster $k$에 배정된 점의 수이고, 분자는 그 점들의 합이다. $J$는 $\boldsymbol{\mu}_k$의 이차함수라서 그 해가 cluster에 배정된 점의 평균으로 나오고, 이것이 k-means라는 이름의 유래다 [@Bishop2006]. [3.1장 §3.4](03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)의 closed-form solution(닫힌 형태의 해)을 한 단계 안에서 쓰는 셈이다. 두 단계를 배정이 더 바뀌지 않을 때까지(또는 정한 최대 반복 수까지) 반복한다 [@Bishop2006]. Bishop의 그림은 반복을 여러 번 보여 주려고 초기 중심을 일부러 나쁘게 골랐고, 실제로는 데이터 점 $K$개를 무작위로 골라 초기 중심으로 삼는 편이 낫다고 한다 [@Bishop2006].

1차원 점 6개를 cluster 2개로 나눠 본다. 점은 $1, 2, 4, 7, 9, 10$이고, 초기 중심은 데이터 점에서 고른 $\mu_1 = 1$, $\mu_2 = 4$다.

첫 배정에서 각 점의 두 중심까지 거리 제곱을 비교한다. 점 2는 $(2 - 1)^2 = 1$과 $(2 - 4)^2 = 4$이므로 cluster 1이다. 점 7은 $(7 - 1)^2 = 36$과 $(7 - 4)^2 = 9$이므로 cluster 2다. 이렇게 하면 cluster 1은 $\{1, 2\}$, cluster 2는 $\{4, 7, 9, 10\}$이다. 이때 $J = 0 + 1 + 0 + 9 + 25 + 36 = 71$이다.

갱신에서 중심을 평균으로 옮긴다. $\mu_1 = (1 + 2)/2 = 1.5$, $\mu_2 = (4 + 7 + 9 + 10)/4 = 7.5$다. 배정은 그대로 두고 새 중심으로 $J$를 다시 재면 다음과 같다.

$$
J = 0.25 + 0.25 + 12.25 + 0.25 + 2.25 + 6.25 = 21.5
$$

| 단계 | $\mu_1$ | $\mu_2$ | cluster 1 | cluster 2 | $J$ |
|---|---|---|---|---|---|
| 1회 배정 | 1 | 4 | 1, 2 | 4, 7, 9, 10 | 71 |
| 1회 갱신 | 1.5 | 7.5 | 1, 2 | 4, 7, 9, 10 | 21.5 |
| 2회 배정 | 1.5 | 7.5 | 1, 2, 4 | 7, 9, 10 | 15.5 |
| 2회 갱신 | 2.333 | 8.667 | 1, 2, 4 | 7, 9, 10 | 9.333 |
| 3회 배정 | 2.333 | 8.667 | 1, 2, 4 | 7, 9, 10 | 9.333 |

2회 배정에서 점 4가 cluster 1로 옮긴다. 거리 제곱이 $(4 - 1.5)^2 = 6.25$로 $(4 - 7.5)^2 = 12.25$보다 작기 때문이다. 3회 배정에서는 바뀌는 점이 없어서 멈춘다. $J$는 71, 21.5, 15.5, 9.333으로 한 번도 늘지 않았다. 최종 중심 2.333과 8.667은 데이터에 있는 점이 아니다. cluster의 중심은 보통 그 cluster에 있는 예제가 아니다 [@Google2026].

### 3.4 NumPy로 돌려 보기

2차원 점으로 같은 절차를 돌린다. 참 중심이 $(0, 0)$, $(4, 0)$, $(2, 3)$인 세 무리에서 점을 20개씩 만들고, label은 버린 채 $K = 3$으로 k-means를 돌린다. 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다.

```python
import numpy as np

rng = np.random.default_rng(0)
means = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.0]])     # 세 무리의 참 중심
X = np.concatenate([rng.normal(m, 0.7, size=(20, 2)) for m in means])  # (60, 2), label 없음
K = 3
mu = X[rng.choice(len(X), size=K, replace=False)]           # 초기 중심: 데이터 점 K개

for it in range(1, 11):
    d2 = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(axis=2)  # (60, K) 거리 제곱
    r = d2.argmin(axis=1)                                     # 배정: 가장 가까운 중심
    J = d2[np.arange(len(X)), r].sum()
    new = np.array([X[r == k].mean(axis=0) for k in range(K)])  # 갱신: 배정된 점의 평균
    print(f"iter {it}  J={J:.3f}  크기={np.bincount(r, minlength=K)}")
    if np.allclose(new, mu):
        break
    mu = new
print(np.round(mu, 2))
```

```text
iter 1  J=332.023  크기=[ 8 23 29]
iter 2  J=123.563  크기=[19 20 21]
iter 3  J=51.093  크기=[20 20 20]
iter 4  J=50.709  크기=[20 20 20]
[[ 1.9   3.1 ]
 [-0.19  0.1 ]
 [ 4.28  0.14]]
```

`d2`는 broadcasting(브로드캐스팅)으로 만든 `(60, K)` 배열로, 점마다 세 중심까지의 거리 제곱이다. `r`이 손 계산의 배정이고, `new`가 갱신이다. 출력의 `J`는 배정 직후의 값이다. 4번째 반복에서 중심이 더 움직이지 않아 멈췄고, 세 cluster가 20개씩 나뉘었다. 찾은 중심 $(1.9, 3.1)$, $(-0.19, 0.1)$, $(4.28, 0.14)$는 점을 만든 참 중심 근처에 있다. 다만 k-means는 세 무리 가운데 어느 것이 몇 번 cluster인지를 정하지 않는다. cluster 번호에는 뜻이 없다.

![2차원 점 60개에 k-means를 돌린 첫 반복과 수렴 결과](../figures/03-03-kmeans-iterations.svg)

그림: 위는 첫 반복이다. 흰 원이 초기 중심이고, 점의 색은 가장 가까운 초기 중심에 배정된 결과이며, 화살표는 중심이 배정된 점의 평균으로 옮겨 간 것이다. 초기 중심 둘이 위쪽 무리 안에 떨어졌다. 아래는 4번째 반복에서 멈춘 결과다.

### 3.5 한계: local minimum과 $K$

두 단계는 각각 $J$를 줄이므로 k-means는 반드시 수렴한다 [@Bishop2006]. 하지만 $J$의 global minimum(전역 최솟값)이 아니라 local minimum(지역 최솟값)에 수렴할 수 있다 [@Bishop2006]. local minimum은 [3.1장 §3.4](03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)에서 본 개념이다. 위 코드의 데이터는 그대로 두고 초기 중심을 뽑는 seed(시드)만 100부터 119까지 바꿔 스무 번 돌리면, 17번은 $J = 50.709$에서 멈추고 3번은 $J$가 174.164, 177.053, 177.32인 자리에서 멈췄다. 뒤의 셋은 배정이 더 바뀌지 않는데도 $J$가 세 배를 넘는다. 세 번 모두 중심 하나가 $(0, 0)$과 $(2, 3)$ 두 무리의 점 40개를 함께 맡고, 나머지 두 중심이 $(4, 0)$ 무리 하나를 나눠 가진 상태다. $J$는 같은 데이터 위에서 비교할 수 있는 값이므로, 초기 중심을 바꿔 여러 번 돌리고 $J$가 가장 작은 결과를 고를 수 있다.

cluster 수 $K$는 학습이 정하지 않는다. Bishop의 교과서도 $K$가 주어졌다고 놓고 시작한다 [@Bishop2006]. $K$는 [3.1장 §4.1](03-01-model-loss-optimization.md#41-정의)의 hyperparameter(하이퍼파라미터)다. 그리고 $J$로 $K$를 고를 수는 없다. 점마다 자기 자리에 중심을 두는 $K = m$이면 $J = 0$이기 때문이다. [3.1장 §4.2](03-01-model-loss-optimization.md#42-왜-학습-데이터로-고르지-않나)에서 다항식 차수를 학습 데이터의 loss로 고르면 늘 큰 쪽을 고르던 것과 같은 사정이다.

더 근본적인 한계도 있다. clustering은 본래 ill-posed(잘 정의되지 않은) 문제다 [@Goodfellow2016]. 나눈 결과가 실제 세계와 얼마나 맞는지 재는 단일한 기준이 없고, 중심과 점 사이의 평균 거리 같은 성질만 잴 수 있다 [@Goodfellow2016]. Goodfellow 등은 빨간 트럭, 빨간 승용차, 회색 트럭, 회색 승용차의 이미지를 예로 든다 [@Goodfellow2016]. cluster 두 개를 찾게 하면 한 알고리즘은 트럭과 승용차로, 다른 알고리즘은 빨간색과 회색으로 나눌 수 있다 [@Goodfellow2016]. 둘 다 타당하지만 풀려는 task와는 상관없을 수 있다. clustering은 관련 있는 예제를 묶을 뿐이고, 각 cluster의 뜻은 묶은 뒤 사람이 붙일 수 있다 [@Google2026].

### 3.6 그 밖의 unsupervised learning

clustering 말고도 unsupervised learning으로 흔히 묶는 일이 둘 있다.

- density estimation(밀도 추정)은 데이터의 distribution 자체를 배운다. 알고리즘은 함수 $p_{\text{model}}(\mathbf{x})$를 배우고, 이 값은 $\mathbf{x}$가 연속이면 probability density function(확률 밀도 함수), 이산이면 probability mass function(확률 질량 함수)으로 읽는다 [@Goodfellow2016]. 다른 task를 돕는 density estimation은 보통 unsupervised learning으로 본다 [@Goodfellow2016].
- dimensionality reduction(차원 축소)은 $\mathbf{x}$에 관한 정보를 될 수 있는 한 많이 담은 채 더 적은 수의 숫자로 압축한다 [@Goodfellow2016]. 대표 알고리즘이 principal component analysis(PCA, 주성분 분석)로, 원래 입력보다 낮은 차원의 표현을 배우는 unsupervised learning 알고리즘으로 볼 수 있다 [@Goodfellow2016].

### 3.7 $p(\mathbf{x})$를 supervised 문제로 쪼개기

unsupervised와 supervised의 경계가 흐리다는 것(§1)을 보여 주는 예가 있다. unsupervised learning은 $\mathbf{x}$만 보고 $p(\mathbf{x})$나 그 성질을 배우고, supervised learning은 $\mathbf{x}$와 $y$를 보고 $p(y \mid \mathbf{x})$를 배운다 [@Goodfellow2016]. 그런데 [2.3장 §5](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)의 chain rule of probability(확률의 연쇄 법칙)로 $\mathbf{x} \in \mathbb{R}^n$의 joint probability(결합 확률)를 쪼갤 수 있다 [@Goodfellow2016].

$$p(\mathbf{x}) = \prod_{i=1}^{n} p(x_i \mid x_1, \dots, x_{i-1})$$

$x_i$는 $\mathbf{x}$의 $i$번째 원소다. 이 식의 오른쪽 인수 하나하나는 「앞의 원소들을 입력으로 받아 다음 원소를 맞히는」 supervised 문제다. 그래서 겉보기에 unsupervised인 $p(\mathbf{x})$ 모델링을 $n$개의 supervised learning 문제로 나눠 풀 수 있다 [@Goodfellow2016]. 반대로 supervised 문제 $p(y \mid \mathbf{x})$를 unsupervised 기법으로 $p(\mathbf{x}, y)$를 배운 뒤 풀 수도 있다 [@Goodfellow2016].

$\mathbf{x}$가 문장이고 $x_i$가 token(토큰)이면 이 분해가 language model(언어 모델)이다. GPT의 pre-training objective는 앞 token들이 주어질 때 다음 token의 log 확률의 합이었다([2.3장 §7.3](../part02-math-and-tools/02-03-probability-statistics.md#73-학습은-log-likelihood를-키운다)). GPT 논문은 이 단계를 label 없는 글로 하는 「unsupervised pre-training」이라 부른다 [@Radford2018]. 데이터에 사람이 붙인 label이 없고 목표가 글의 distribution이라는 쪽에서 본 이름이다. 같은 학습을 앞 단어들로 다음 단어를 맞히는 self-supervised learning이라고도 부른다 [@Bommasani2021]. 인수마다 입력과 정답이 있는 supervised 문제라는 쪽에서 본 이름이다. 둘 다 맞는 설명이고, 이 책은 [1.4장](../part01-big-picture/01-04-training-methods-map.md#21-학습-신호-정답이-어떤-형태로-오나)대로 self-supervised로 부른다. 그 신호가 §4다.

## 4. self-supervised learning: 데이터에서 정답을 만든다

### 4.1 pretext task

self-supervised learning은 label 없는 데이터만으로 학습 task를 만든다 [@Kolesnikov2019]. 이 task를 pretext task라 하고, 그 target은 사람의 감독 없이 계산할 수 있다 [@Kolesnikov2019]. pretext task를 푸는 것 자체가 목적은 아니다. pretext task의 정답 신호를 자동으로 만들어, 실제로 풀려는 task에 쓸모 있는 representation(표현)을 배우려는 것이다 [@Kolesnikov2019].

정답을 만드는 규칙은 사람이 정하지만, 예제마다 정답을 붙이지는 않는다. 규칙을 데이터에 적용하면 (입력, 정답) 쌍이 나온다. 쌍이 생기면 그다음은 §2와 같다. 모델은 입력으로 정답을 예측하고, loss는 그 예측을 만든 정답과 비교한다. 정답이 token이나 class처럼 이산이면 loss는 cross-entropy다([2.4장 §5.2](../part02-math-and-tools/02-04-information-theory.md#52-데이터-전체로-보면-maximum-likelihood와-같다)).

### 4.2 세 가지 예

| 예 | 입력 | 만든 정답 | 쓰는 모델 |
|---|---|---|---|
| next-token prediction(다음 토큰 예측) | 앞 token들 | 바로 다음 token | GPT |
| masked language modeling(마스크 언어 모델링) | 일부 token을 가린 문장 | 가린 자리의 원래 token | BERT |
| 이미지와 글 맞히기 | 이미지와 글 여럿 | 어느 글이 어느 이미지에 붙어 있었나 | CLIP |

next-token prediction은 §3.7의 분해 그대로다. 앞 단어들로 다음 단어를 맞히는 이 학습이 GPT 같은 모델을 낳았다 [@Bommasani2021]. token id(토큰 ID) 열 하나에서 입력과 정답을 만드는 일은 한 줄이다.

```python
import numpy as np

ids = np.array([5, 9, 2, 7])     # token id 열 하나(label 없음)
x, y = ids[:-1], ids[1:]         # 입력과 정답: 한 칸씩 어긋나게
print(x, y)
for t in range(len(x)):
    print(f"입력 {ids[:t + 1]} -> 정답 {y[t]}")
```

```text
[5 9 2] [9 2 7]
입력 [5] -> 정답 9
입력 [5 9] -> 정답 2
입력 [5 9 2] -> 정답 7
```

token 4개짜리 열 하나에서 학습 예제 3개가 나왔다. `x`와 `y`는 같은 열 `ids`를 한 칸 어긋나게 자른 것이고, 위치 `t`의 정답은 `ids`에서 그다음 token이다. 각 위치에서 모델은 그 위치까지의 token을 보고 다음 token의 확률을 내고, cross-entropy가 그 확률을 정답 token과 비교한다.

```mermaid
flowchart TD
  S["label 없는 token id 열<br/>5 9 2 7"] --> X["입력 ids[:-1]<br/>5 9 2"]
  S --> Y["정답 ids[1:]<br/>9 2 7"]
  X --> M["모델: 위치마다<br/>다음 token의 확률"]
  M --> L["cross-entropy"]
  Y --> L
```

그림: label 없는 token 열 하나에서 (입력, 다음 token) 쌍을 만들어 loss를 계산하는 흐름. 정답은 사람이 아니라 열 자신에서 나온다.

masked language modeling은 BERT의 pre-training objective다. 입력 token 일부를 무작위로 가리고, 문맥만으로 가린 단어의 원래 vocabulary(어휘) id를 맞힌다 [@Devlin2019]. BERT의 입력 sequence(시퀀스)는 한 문장이거나 두 문장을 이어 붙인 token 열이고, BERT는 sequence마다 token의 15%를 무작위로 골라 예측할 자리로 삼았다 [@Devlin2019]. 고른 자리의 token은 80%를 `[MASK]` token으로, 10%를 무작위 token으로 바꾸고, 10%는 그대로 둔다 [@Devlin2019]. 그리고 가린 자리의 출력으로 원래 token을 cross-entropy loss로 예측한다 [@Devlin2019]. BERT의 구조는 [1.5장 §3.1](../part01-big-picture/01-05-landmark-models.md#31-bert-encoder로-앞뒤-문맥을-함께-읽는다)에서 보았다.

CLIP은 어느 글이 어느 이미지에 붙는지 맞히는 task로 pre-training했다 [@Radford2021]. 학습 데이터는 인터넷의 여러 공개 출처에서 모은 (이미지, 글) 쌍 4억 개다 [@Radford2021]. 정답은 「이 글은 원래 이 이미지와 함께 있었다」는 사실이고, 사람이 따로 붙이지 않았다. 맞는 쌍과 틀린 쌍을 가리는 이 방식이 contrastive learning(대조 학습)이며 [8.3장](../part08-pretraining/08-03-visual-self-supervised.md#3-contrastive-learning-simclr)과 11.1장에서 본다. 다만 그 글 자체는 사람이 쓴 것이라, 같은 방식을 §6의 weak supervision으로 볼 수도 있다(「표준과 관례」).

### 4.3 왜 pre-training의 신호가 되나

self-supervised task는 label 없는 데이터에만 기대므로 규모를 키우기 쉽다 [@Bommasani2021]. 또 입력의 일부를 예측하게 만들 수 있어서, 제한된 label 공간으로 배운 모델보다 더 풍부한 것을 배울 수 있다 [@Bommasani2021]. 사진 한 장에 class 하나를 붙인 label은 1000개 가운데 하나를 고르는 정보지만, 다음 token을 맞히는 task는 글의 모든 위치가 정답이 된다. 그래서 인터넷 규모의 글과 이미지로 먼저 넓게 배우는 pre-training의 신호로 쓴다. pre-training은 [8.1장](../part08-pretraining/08-01-pretraining-representation.md#2-왜-큰-데이터로-넓게-배우나)에서 본다.

## 5. reinforcement learning: 정답 대신 reward

[1.4장 §5](../part01-big-picture/01-04-training-methods-map.md#5-reinforcement-learning과-preference-learning은-왜-함께-묶이나)에서 reinforcement learning을 모델이 action을 하고 그 결과에 대한 reward를 받아 reward가 커지도록 배우는 방식으로 보았다. Sutton과 Barto의 교과서는 reinforcement learning을, 어떤 상황에서 어떤 action을 할지를 수치로 된 reward를 최대로 하도록 배우는 것이라 정의한다 [@Sutton1998]. supervised learning과 다른 점이 셋 있다.

| | supervised learning | reinforcement learning |
|---|---|---|
| 받는 것 | 이 입력의 정답 | 한 action의 점수 |
| 신호가 오는 때 | 예제마다 바로 | 늦게 올 수 있다 |
| 데이터 | 고정된 dataset | 모델의 action이 다음 데이터를 바꾼다 |

첫째, 정답을 알려 주지 않는다. supervised learning은 지식 있는 외부의 감독자가 준 예제로 배운다 [@Sutton1998]. reinforcement learning의 학습자는 어떤 action을 할지 듣지 않고, 어떤 action이 reward를 가장 많이 주는지 직접 해 보며 찾아야 한다 [@Sutton1998]. reward는 무엇을 이루기를 바라는지를 전할 뿐, 어떻게 이루기를 바라는지는 전하지 않는다 [@Sutton1998]. 상호작용하는 문제에서는 옳으면서 모든 상황을 대표하는 바람직한 행동의 예를 모으기가 흔히 비현실적이다 [@Sutton1998]. 그래서 정답 대신 점수로 배운다.

둘째, reward가 늦게 올 수 있다. action은 당장의 reward뿐 아니라 다음 상황과 그 뒤의 모든 reward에 영향을 줄 수 있다 [@Sutton1998]. 시행착오로 찾는 것과 늦게 오는 reward가 reinforcement learning을 가르는 가장 중요한 두 특징이다 [@Sutton1998]. 그래서 목표는 당장의 reward가 아니라 오래 쌓인 reward의 총량이다 [@Sutton1998]. 정확히는 앞으로 받을 reward 합의 expectation(기댓값)을 최대로 하며, 가장 단순한 경우 그 합은 reward를 그냥 더한 것이다 [@Sutton1998].

셋째, exploration(탐색)과 exploitation(활용) 사이의 맞바꿈이 있다. reward를 많이 얻으려면 이미 효과를 본 action을 골라야 하지만, 그런 action을 찾으려면 아직 해 보지 않은 action을 시도해야 한다 [@Sutton1998]. 해 본 것을 쓰는 쪽이 exploitation, 해 보지 않은 것을 시도하는 쪽이 exploration이다. 이 균형 문제는 보통의 supervised learning에서는 아예 생기지 않는다 [@Sutton1998]. supervised learning은 dataset이 정해져 있지만, reinforcement learning은 고정된 dataset만 보지 않고 environment와 상호작용하므로 학습 시스템과 그 experience 사이에 feedback loop(피드백 루프)가 있다 [@Goodfellow2016]. 모델이 어떤 action을 하느냐가 어떤 데이터를 보느냐를 정한다.

reward는 모델 안이 아니라 environment에서 계산된다 [@Sutton1998]. supervised learning의 loss는 모델의 출력과 정답으로 만든 식이라, [2.2장](../part02-math-and-tools/02-02-derivatives-gradients.md)의 chain rule(연쇄 법칙)로 parameter에 대한 gradient(기울기)를 구할 수 있었다. reward는 environment라는 바깥의 계산을 거쳐 나온다. 그 계산은 대개 모델이 미분할 수 있는 식으로 가진 것이 아니고(대국의 승패, 사람의 평가), action은 여럿 가운데 하나를 고르는 이산적인 선택이라, parameter를 조금 바꿀 때 reward가 어떻게 바뀌는지를 같은 방식으로 바로 적을 수 없다. 이 문제를 어떻게 푸는지와 reinforcement learning의 정식 개념은 10.1장과 10.2장에서 본다.

> **주의** reward는 loss의 부호를 바꾼 것이 아니다. supervised learning의 loss는 정답과 비교해 예제마다 바로 나오고 모델의 식으로 미분할 수 있다. reward는 정답 없이 environment가 매긴 점수이고, 늦게 올 수 있으며, 어떤 action을 했느냐에 따라 받는 데이터부터 달라진다.

## 6. 정답의 질과 양: weak supervision

### 6.1 덜 깨끗하지만 훨씬 많은 정답

[1.5장 §4.3](../part01-big-picture/01-05-landmark-models.md#43-whisper-인터넷-자막으로-배운-음성-인식)의 Whisper는 인터넷에서 자막과 짝지어진 음성으로 학습했다 [@Radford2023]. 그 양은 label이 붙은 음성 68만 시간이다 [@Radford2023]. Whisper 논문은 이렇게 더 잡음이 많은 데이터로 규모를 키우는 weakly supervised 접근에서, 질과 양을 맞바꾸는 것이 흔히 옳은 선택이라고 본다 [@Radford2023].

일반화하면 weak supervision은 label을 얻는 더 싸지만 잡음이 많거나 heuristic인 출처로 배우는 것이다 [@Ratner2017]. 이런 출처는 싸지만 맞는 비율과 적용 범위가 제한된 경우가 많다 [@Ratner2017]. 신호의 모양은 supervised와 같다. 정답이 붙은 예제에서는 loss가 예측을 그 정답과 비교한다. 다른 것은 정답의 질이다. 그래서 weak supervision은 [1.4장 §2.1](../part01-big-picture/01-04-training-methods-map.md#21-학습-신호-정답이-어떤-형태로-오나)의 학습 신호 축에 놓인다.

| 약한 정답 | 예 | 어디서 오나 |
|---|---|---|
| 인터넷 자막 | Whisper | 음성과 함께 올라온 글 [@Radford2023] |
| 이미지에 붙은 글 | CLIP | 인터넷의 (이미지, 글) 쌍 [@Radford2021] |
| hashtag | Instagram 이미지의 classification | 사용자가 이미지에 단 hashtag [@Mahajan2018] |
| labeling function | Snorkel | 사람이 짠 규칙과 heuristic [@Ratner2017] |
| pseudo-label | 큰 모델이 작은 모델을 가르치기 | 다른 모델의 예측([1.4장 §2.4](../part01-big-picture/01-04-training-methods-map.md#24-신호를-만드는-쪽-누가-가르치나), 9.6장) |

### 6.2 이미지에 붙은 글과 hashtag

CLIP 논문은 글로 된 감독이 image classification의 표준 crowd-sourced labeling(라벨링)보다 규모를 키우기 훨씬 쉽다고 본다 [@Radford2021]. 주석이 「정해진 class 가운데 하나」라는 형식일 필요가 없고, 인터넷의 방대한 글에 담긴 정보에서 그대로 배울 수 있기 때문이다 [@Radford2021].

hashtag를 쓰는 까닭도 같다. hashtag가 붙은 social media 이미지는 크고 계속 늘어나며, 손으로 label을 붙일 필요가 없어 주석 비용이 들지 않는다 [@Mahajan2018]. 반면 hashtag는 학습 신호로 쓰기에는 잡음이 너무 많을 수 있고, 이미지 distribution이 치우쳐 있을 수도 있다 [@Mahajan2018]. Mahajan 등은 표준 convolutional neural network(CNN, 합성곱 신경망)를 최대 35억 장의 공개 Instagram 이미지에서 hashtag를 맞히도록 학습했다 [@Mahajan2018]. 손으로 dataset을 고르거나 정교하게 정제하지 않았다 [@Mahajan2018]. 이렇게 pre-training한 모델을 ImageNet-1k(§2.2에서 본 1000개 class의 ILSVRC classification dataset)에 옮겨 쓰는 transfer learning(전이 학습)으로 평가하면, 이미지마다 한 번만 잘라 평가하는 single-crop top-1 accuracy(정확도)가 85.4%였다 [@Mahajan2018]. 같은 모델을 ImageNet-1k로 학습하거나 pre-training하면 79.8%였다 [@Mahajan2018]. top-1 같은 accuracy의 변형은 [3.6장 §6.2](03-06-evaluation-design.md#62-top-k-accuracy)에서 본다. 대규모 hashtag 데이터로 하는 학습은 뜻밖에 label의 잡음에 강했다 [@Mahajan2018]. Whisper 논문도 이 연구를 들어, ImageNet 같은 사람이 공들인 dataset을 넘어 훨씬 크지만 약한 정답이 붙은 dataset으로 가면 모델이 더 robust(강건)해지고 새 데이터에도 더 잘 맞는다고 정리한다 [@Radford2023].

### 6.3 labeling function

정답을 사람이 짠 규칙으로 만들 수도 있다. Snorkel에서는 손으로 label을 붙이는 대신 사용자가 임의의 heuristic을 표현하는 labeling function을 쓴다 [@Ratner2017]. labeling function은 예제 하나를 받아 label을 내거나 판단을 보류한다 [@Ratner2017]. 예를 들어 스팸 classification이라면 「제목에 '무료'가 있으면 스팸」 같은 규칙 하나가 labeling function 하나가 될 수 있다. 이런 함수들이 얼마나 맞는지와 서로의 상관관계는 미리 알 수 없다 [@Ratner2017].

Snorkel은 labeling function들을 label 없는 데이터에 적용하고, 그 출력을 통계 모델로 합쳐 확률적인 label을 만든 뒤, 그 label로 classification 모델을 학습한다 [@Ratner2017]. 함수들이 얼마나 맞는지 추정하는 단계는 정답 데이터를 쓰지 않고 labeling function끼리 일치하고 엇갈리는 모양에서 배운다 [@Ratner2017]. 마지막 classification 모델은 labeling function을 넘어 일반화해, 함수들이 판단하지 못하던 처음 보는 데이터까지 적용 범위를 넓히고 더 robust해질 수 있다 [@Ratner2017].

### 6.4 맞바꿈의 값

weak supervision이 「아무 정답이나 많이」를 뜻하지는 않는다. Whisper 연구진은 음성 품질이 다양한 것은 모델을 robust하게 하는 데 도움이 되지만 자막 품질이 다양한 것은 그렇지 않다고 보고, 자막 품질을 높이는 자동 filtering 방법을 여럿 만들었다 [@Radford2023]. 인터넷 자막의 상당수는 사람이 아니라 기존 음성 인식 시스템이 만든 것이라, 이런 자막을 찾아 학습 데이터에서 빼는 heuristic도 썼다 [@Radford2023]. 양을 늘리되 질이 떨어지는 방향은 골라서 막은 것이다.

학습 데이터의 label이 덜 깨끗한 것과 평가 데이터의 label이 틀린 것은 다른 문제다. 학습 데이터의 잡음은 양으로 어느 정도 견딜 수 있다는 결과가 있지만(§6.2), 평가 데이터의 label이 틀리면 점수 자체를 믿기 어렵다. 그 label을 누가 붙였든, 기준이 틀린 곳에서 점수가 어떻게 어긋나는지는 [3.6장 §4](03-06-evaluation-design.md#4-기준-label을-모델이-만들었다면)에서 본다(§2.2).

정답이 일부 예제에만 있고 나머지에는 없는 경우는 semi-supervised learning(준지도 학습)이라 부른다 [@Goodfellow2016]. weak supervision이 정답을 어디서 얻느냐의 문제라면, semi-supervised learning은 정답 없는 예제를 학습에 함께 쓰느냐의 문제다. semi-supervised learning은 [3.10장 §2](03-10-other-learning-paradigms.md#2-semi-supervised-learning)에서 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| self-supervised learning과 unsupervised learning | self-supervised learning은 데이터에서 만든 정답과 예측을 비교한다. unsupervised learning에는 비교할 정답이 없고 objective가 데이터의 구조를 잰다. 다만 같은 language model pre-training을 두 이름으로 모두 부른다(§3.7) |
| weak supervision과 semi-supervised learning | weak supervision은 정답을 싸지만 잡음이 많거나 heuristic인 출처에서 얻는다. 출처에 따라 정답이 붙지 않는 예제도 생긴다. semi-supervised learning은 정답이 일부 예제에만 있고 나머지에는 아예 없는 설정이다. 하나는 정답을 어디서 얻느냐, 하나는 정답 없는 예제를 학습에 함께 쓰느냐의 문제다 |
| reward와 loss | supervised learning의 loss는 정답과 비교해 줄이는 값이고 모델의 식으로 바로 미분한다. reward는 environment가 매긴 점수이고 키우는 값이며, 늦게 올 수 있다 |
| clustering과 classification | classification은 미리 정한 class와 label로 배우고 새 입력에 그 class를 붙인다. clustering은 label 없이 비슷한 예제를 묶고, cluster의 뜻은 사람이 나중에 붙인다 |
| pretext task와 실제 task | pretext task(다음 token, 가린 token)는 정답을 자동으로 만들 수 있어서 고른 task다. 실제로 풀려는 task는 그 학습으로 얻은 representation을 가져다 쓴다 |

> **표준과 관례** supervised와 unsupervised는 형식적으로 정의된 용어가 아니다 [@Goodfellow2016]. self-supervised learning의 자리도 문헌마다 다르다. Kolesnikov 등은 이미지의 representation을 배우는 self-supervised learning을 unsupervised learning의 하위 분야로 본다 [@Kolesnikov2019]. Google의 용어집은 self-supervised learning을 label 없는 예제에서 대리 label을 만들어 unsupervised 문제를 supervised 문제로 바꾸는 기법으로 정의하면서 [@Google2026], semi-supervised learning 접근의 하나라고도 적는다 [@Google2026]. GPT 논문은 자기 방법을 unsupervised pre-training과 supervised fine-tuning(SFT, 지도 파인튜닝)을 합친 semi-supervised 접근이라 부른다 [@Radford2018]. CLIP 논문은 이미지와 짝지은 글로 배우는 방법들을 저자마다 unsupervised, self-supervised, weakly supervised, supervised로 달리 부른다고 짚는다 [@Radford2021]. 이 책은 [1.4장](../part01-big-picture/01-04-training-methods-map.md#21-학습-신호-정답이-어떤-형태로-오나)의 분류를 따른다. 정답을 데이터에서 규칙으로 만들면 self-supervised, 사람이 쓴 덜 깨끗한 정답이면 weak supervision이다. 문헌을 읽을 때는 이름보다 objective가 무엇과 비교하는지를 본다.

## 정리

- 학습 신호는 objective가 모델의 출력을 무엇과 비교하느냐로 가른다. 사람이 붙인 label(supervised), 데이터에서 만든 정답(self-supervised), 비교할 정답 없음(unsupervised), 정답 대신 reward(reinforcement learning)다.
- supervised learning은 $(\mathbf{x}, y)$ 쌍으로 $p(y \mid \mathbf{x})$를 배운다. 대가는 label이다. ImageNet의 ILSVRC 2012~2014 image classification task는 training 1,281,167장, validation 50,000장, test 100,000장이고, test 주석은 공개하지 않고 evaluation server로만 평가한다.
- k-means는 거리 제곱의 합 $J$를 배정과 평균 갱신의 두 단계로 줄인다. $J$는 늘지 않고 반드시 수렴하지만 local minimum에 멈출 수 있다. $K$는 hyperparameter이고, $K = m$이면 $J = 0$이라 $J$로는 고를 수 없다.
- chain rule of probability로 $p(\mathbf{x})$를 다음 원소 예측의 곱으로 쪼개면 unsupervised 문제가 supervised 문제들이 된다. 그래서 language model pre-training을 unsupervised로도 self-supervised로도 부른다.
- self-supervised learning은 pretext task로 정답을 자동으로 만들고, supervised와 같은 방식의 loss(정답이 token처럼 이산이면 cross-entropy)로 배운다. label이 필요 없어 규모를 키우기 쉬워서 pre-training의 신호가 된다.
- reinforcement learning은 정답 대신 environment가 매긴 reward로 배운다. reward는 늦게 올 수 있고, exploration과 exploitation 사이를 맞바꿔야 하며, 모델의 action이 다음 데이터를 바꾼다.
- weak supervision은 정답의 질을 낮추고 양을 늘린다. 인터넷 자막, 이미지에 붙은 글, hashtag, labeling function이 그런 정답이다. Whisper는 질이 떨어지는 쪽을 filtering으로 줄였다.

## 확인 문제

1. 다음 네 상황에 학습 신호의 이름을 붙이라. (a) 고객의 구매 기록만 있고, 비슷한 고객끼리 묶고 싶다. (b) 사진마다 「흠집 있음·없음」을 사람이 붙인 데이터로 흠집 검사 모델을 만든다. (c) 위키백과 글에서 단어 15%를 가리고 가린 단어를 맞히게 한다. (d) 바둑을 두게 하고 이기면 1, 지면 −1을 준다.
2. 1차원 점 $0, 1, 5, 6$을 $K = 2$로 나눈다. 초기 중심이 $\mu_1 = 0$, $\mu_2 = 1$일 때 k-means를 한 번 반복(배정, 갱신)하라. 배정 직후와 갱신 직후의 $J$는 각각 얼마인가?
3. token 셋으로 된 문장 「I like cats」에서 next-token prediction의 (입력, 정답) 쌍을 모두 적으라.
4. Whisper는 사람이 검증한 깨끗한 자막 대신 인터넷 자막 68만 시간을 골랐다. 무엇을 얻고 무엇을 내주었나? 내준 것을 줄이려고 무엇을 했나?

<details>
<summary>답</summary>

1. (a) unsupervised learning(clustering). 비교할 정답이 없다. (b) supervised learning. 사람이 붙인 label과 비교한다. (c) self-supervised learning. 가린 단어라는 정답을 글 자신에서 만든다. BERT의 masked language modeling과 같은 방식이다. (d) reinforcement learning. 수마다 정답 대신 대국이 끝난 뒤의 점수를 받으니 reward가 늦게 온다.
2. 배정: 0은 $\mu_1$까지 0, $\mu_2$까지 1이라 cluster 1이다. 1, 5, 6은 $\mu_2$가 더 가까워 cluster 2다. 배정 직후 $J = 0 + 0 + 16 + 25 = 41$이다. 갱신: $\mu_1 = 0$, $\mu_2 = (1 + 5 + 6)/3 = 4$다. 갱신 직후 $J = 0 + 9 + 1 + 4 = 14$다. 다음 배정에서 1은 $\mu_1 = 0$이 더 가까워 cluster 1로 옮긴다.
3. 입력 「I」 → 정답 「like」, 입력 「I like」 → 정답 「cats」. token이 셋이면 쌍은 둘이다. 코드로는 `x = ids[:-1]`, `y = ids[1:]`이다.
4. 얻은 것은 양이다. 사람이 자막을 붙이지 않아도 되니 훨씬 많은 데이터로 배울 수 있다. 내준 것은 정답의 질이다. 인터넷 자막에는 틀린 자막과 기존 음성 인식 시스템이 만든 자막이 섞여 있다. 연구진은 자막 품질을 높이는 자동 filtering과 기계가 만든 자막을 찾아 빼는 heuristic으로 질이 떨어지는 쪽을 줄였다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 5.1.3절과 5.8절. supervised와 unsupervised의 경계, $p(\mathbf{x})$의 분해, PCA와 k-means를 짧게 정리한다
- [@Bishop2006] 9.1절. k-means의 objective와 두 단계를 식과 그림으로 유도하고, 같은 절차를 EM 알고리즘과 잇는다
- [@Russakovsky2015] ILSVRC의 split 구성과 test 주석을 숨긴 까닭을 대회를 연 쪽에서 설명한다
- [@Sutton1998] 1.1절. reinforcement learning이 supervised learning과 어떻게 다른지, exploration과 exploitation의 맞바꿈을 처음 읽기 좋은 말로 설명한다
- [@Radford2023] 1장과 2.1절. weak supervision으로 규모를 키우는 까닭과 인터넷 자막을 걸러 낸 방법
- [@Ratner2017] labeling function으로 학습 데이터를 만드는 Snorkel의 설계
