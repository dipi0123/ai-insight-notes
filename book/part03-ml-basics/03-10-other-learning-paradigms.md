# 3.10 그 밖의 학습 방법: semi-supervised·multi-task·continual·federated·active learning

> **수준** L2 · **선수** [3.3 학습 신호: supervised·unsupervised·self-supervised·reinforcement learning](03-03-learning-signals.md), [3.9 고전 machine learning 모델](03-09-classical-ml.md) · **이 장의 질문** 라벨이 일부만 있을 때, 여러 과제를 한 모델로 배울 때, 데이터가 계속 들어오거나 여러 곳에 흩어져 있을 때, 라벨 붙일 데이터를 골라야 할 때는 각각 어떻게 배우나? 각 방법은 어떤 문제를 풀려고 나왔나?

## 한눈에

- 다섯 방법은 보통의 supervised learning(지도 학습)에서 무언가 하나가 모자랄 때 쓴다. label(라벨)이 일부 예제에만 있으면 semi-supervised learning(준지도 학습), task(과제)가 여럿이면 multi-task learning(다중 과제 학습), 데이터가 차례로 오면 continual learning(연속 학습), 데이터를 한곳에 모을 수 없으면 federated learning(연합 학습), label을 붙일 예산이 적으면 active learning(능동 학습)이다.
- 방법마다 바뀌는 곳이 다르다. semi-supervised learning과 active learning은 weight(가중치)를 고치는 방식이 supervised learning과 같고, 학습 데이터를 만드는 방식이 다르다. multi-task learning은 여러 task가 weight 일부를 함께 쓰고, continual learning은 같은 weight를 새 task가 덮어쓰며, federated learning은 여러 기기가 같은 weight의 사본을 고친 뒤 server가 평균한다.
- self-training(자기 학습)은 모델이 확신하는 예측을 pseudo-label로 삼아 학습 데이터에 더한다. 이 장의 시연에서는 label 4개만으로 test accuracy(정확도)가 이미 평균 0.991이었고 self-training 뒤에는 0.975로 오히려 낮았다. 또 두 무리가 겹치는 설정에서는 틀린 pseudo-label이 쌓이며 평균 0.650에서 0.622로 떨어졌다. label 없는 데이터가 성능을 올린다는 보장은 없다.
- 두 task를 함께 배우면 둘 다 0.9 넘게 맞히는 logistic regression(로지스틱 회귀)이, A를 배운 뒤 B만으로 이어 배우자 A의 test accuracy가 0.500으로 떨어졌다. 이것이 catastrophic forgetting(파국적 망각)이다. A의 학습 데이터 20개를 B에 섞어 다시 보게 하는 replay로는 A가 평균 0.860이었다.
- federated averaging(FedAvg)은 기기마다 자기 데이터로 weight를 몇 걸음 고치게 한 뒤 예제 수로 weighted average(가중 평균)를 낸다. uncertainty sampling(불확실성 샘플링)은 확률이 0.5에 가까운 예제부터 label을 붙인다. 이 장의 시연에서 uncertainty sampling은 random sampling(무작위 샘플링)보다 label 20개에서 평균 0.027 높았고, 50개부터는 차이가 0.006 미만이었다.

## 1. 다섯 상황 한눈에

[1.4장 §2.1](../part01-big-picture/01-04-training-methods-map.md#21-학습-신호-정답이-어떤-형태로-오나)과 [§2.5](../part01-big-picture/01-04-training-methods-map.md#25-데이터가-들어오는-방식)에서 다섯 방법의 이름과 한 줄 정의를 보았다. 이 장은 같은 틀로 하나씩 본다. 무엇이 모자라서 나왔나, 아이디어는 무엇인가, 어느 weight를 바꾸고 무엇을 공유하거나 그대로 두나, 가장 단순한 알고리즘은 무엇인가, 작은 시연에서 어떻게 되나, 어디서 틀리나.

| 방법 | 모자란 것 | 어느 weight를 바꾸고 무엇을 공유·고정하나 | 이 장 | 뒤에서 |
|---|---|---|---|---|
| semi-supervised learning | label이 일부 예제에만 있다 | supervised learning과 같다. 바뀌는 것은 학습 데이터다(label 없는 예제에 모델이 붙인 label) | §2 | 9.6 |
| multi-task learning | task마다 따로 배우면 다른 task의 학습 신호를 쓰지 못한다 | 공유 layer(층)는 모든 task의 loss(손실)로, task별 head는 자기 task의 loss로만 바뀐다 | §3 | [6.4 §3.2](../part06-computer-vision/06-04-backbone-neck-head.md#32-feature는-얼마나-옮겨지나), [6.5 §6](../part06-computer-vision/06-05-detection-classic.md#6-loss)(한 detector 안의 여러 loss) |
| continual learning | 옛 데이터를 다시 모두 쓸 수 없다 | 하나의 weight를 새 task의 loss가 덮어쓴다 | §4 | 9.5, 13.6 |
| federated learning | 데이터를 한곳에 모을 수 없다 | 기기마다 같은 weight의 사본을 고치고, server가 그것들을 평균한다 | §5 | distributed training(분산 학습)과의 차이는 12.7 |
| active learning | label을 붙일 예산이 적다 | supervised learning과 같다. 바뀌는 것은 label을 붙일 예제의 선택이다 | §6 | 14.4 |

![다섯 방법이 풀려는 상황](../figures/03-10-five-situations.svg)

그림: 다섯 방법이 풀려는 상황. 색이 칠해진 점은 label이 있는 예제, 회색 점은 label이 없는 예제다. multi-task learning은 공유 layer에서 task마다 head가 갈라지고, continual learning은 task가 시간 순서로 오며, federated learning은 server와 기기 사이에 데이터가 아니라 weight가 오가고, active learning은 label을 물어볼 예제를 고른다.

다섯은 서로 배타적이지 않다. 한 시스템이 둘 이상을 함께 쓰기도 한다(§7). 세 시연(§2.3·§4.3·§6.3)은 모두 [3.9장 §2](03-09-classical-ml.md#2-linear-regression에서-logistic-regression으로)의 logistic regression을 쓰고, 데이터는 코드 안에서 seed(시드)로 만드는 2차원 synthetic data(합성 데이터)다. neural network(신경망)가 아니라 linear model(선형 모델) 하나로 원리만 본다. 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. 20줄이 넘는 코드는 [`book/code/part03/03-10-other-learning-paradigms/`](../code/part03/03-10-other-learning-paradigms/README.md)에 있다.

## 2. semi-supervised learning

### 2.1 label 없는 데이터가 무엇을 주나

semi-supervised learning은 label이 있는 데이터와 없는 데이터를 함께 써서 배우는 machine learning(머신러닝)의 분야이고, 개념상 supervised learning과 unsupervised learning(비지도 학습) 사이에 놓인다 [@VanEngelen2020]. 흔히 label 데이터는 적고 label 없는 데이터는 많다 [@VanEngelen2020]. Goodfellow 등은 이를 $P(\mathbf{x})$에서 온 label 없는 예제와 $P(\mathbf{x}, y)$에서 온 label 예제를 함께 써서 $P(y \mid \mathbf{x})$를 추정하는 일로 적는다 [@Goodfellow2016]. classification(분류)에서 목표는 label 데이터만 써서 얻은 학습기보다 성능이 나은 학습기를 만드는 것이다 [@VanEngelen2020].

label 없는 예제는 정답을 주지 않는다. 대신 입력이 어디에 몰려 있고 어디가 비어 있는지를 보여 준다. 이 정보가 정답에 대해 무언가를 말하려면 입력의 distribution(분포)과 정답 사이에 관계가 있다고 가정해야 한다. van Engelen과 Hoos의 survey는 가장 널리 인정되는 가정으로 다음 셋을 들고, 대부분의 semi-supervised 알고리즘이 이 가운데 하나 이상에 기댄다고 쓴다 [@VanEngelen2020].

| 가정 | 내용 |
|---|---|
| smoothness assumption | 입력 공간에서 가까운 두 sample은 label이 같아야 한다 [@VanEngelen2020] |
| low-density assumption | decision boundary(결정 경계)는 입력 공간에서 데이터 밀도가 낮은 곳을 지나야 한다 [@VanEngelen2020] |
| manifold assumption | 데이터 점은 모두 입력 공간 안의 낮은 차원 manifold(다양체) 여러 개 위에 놓이고, 같은 manifold 위의 점은 label이 같다 [@VanEngelen2020] |

manifold는 높은 차원 공간 안에 놓인 낮은 차원의 곡면이다. 3차원 공간에 휘어 놓인 종이 한 장처럼, 공간은 3차원이어도 그 위의 위치는 좌표 두 개로 말할 수 있다.

smoothness assumption은 label 없는 점을 거쳐 이어서 쓸 수 있다 [@VanEngelen2020]. label이 있는 $\mathbf{x}_1$이 label 없는 $\mathbf{x}_2$와 가깝고 $\mathbf{x}_2$가 $\mathbf{x}_3$과 가까우면, $\mathbf{x}_1$과 $\mathbf{x}_3$이 멀어도 $\mathbf{x}_3$은 $\mathbf{x}_1$과 같은 label일 것으로 본다 [@VanEngelen2020]. label 없는 예제가 label을 멀리까지 이어 주는 다리 노릇을 하는 셈이다. 같은 survey는 같은 cluster(군집)의 점은 같은 class(클래스)라는 cluster assumption을 세 가정을 아우르는 더 넓은 가정으로 본다 [@VanEngelen2020]. cluster는 [3.3장 §3](03-03-learning-signals.md#3-unsupervised-learning-비교할-정답이-없다)에서 k-means(k-평균)로 본 그 cluster다.

가정이 틀리면 label 없는 데이터가 오히려 해가 될 수 있다. label 없는 데이터를 넣어도 성능이 떨어지지 않는다는 보장은 없고, 실제로 떨어진 경우가 관찰됐다 [@VanEngelen2020]. supervised classifier(분류기)만으로 성능이 좋은 경우에는 semi-supervised learning으로 얻을 이득보다 잃을 수 있는 성능이 훨씬 크다 [@VanEngelen2020]. §2.3의 시연이 그 두 경우를 보여 준다.

### 2.2 self-training

가장 단순한 방법은 모델이 스스로 label을 붙이게 하는 것이다. self-training(self-learning이라고도 한다)은 pseudo-labeling 방법 가운데 가장 기본적인 것으로, supervised classifier 하나를 label 데이터와 앞 반복에서 pseudo-label을 붙인 데이터로 반복해 학습한다 [@VanEngelen2020]. pseudo-label은 사람이 아니라 모델이 예측해 붙인 label이다([1.4장 §2.4](../part01-big-picture/01-04-training-methods-map.md#24-신호를-만드는-쪽-누가-가르치나)). 절차는 다음과 같다 [@VanEngelen2020].

1. label 데이터만으로 classifier를 학습한다.
2. label 없는 데이터를 예측하고, 가장 확신하는 예측을 label 데이터에 더한다.
3. 원래 label 데이터와 pseudo-label 데이터로 다시 학습한다.
4. 보통 label 없는 데이터가 남지 않을 때까지 2와 3을 반복한다.

survey는 self-training을 Yarowsky(1995)가 문맥으로 단어의 뜻을 고르는 word sense disambiguation에 처음 제안했다고 적는다 [@VanEngelen2020]. 이런 방법을 wrapper method라 부르는데, 최종 학습기는 원래 label과 pseudo-label을 구분하지 못하는 순수한 supervised 학습 알고리즘이다 [@VanEngelen2020]. 그래서 대부분 어떤 supervised 학습 알고리즘에도 붙일 수 있다 [@VanEngelen2020].

weight 쪽에서 보면 바뀌는 것이 없다. 학습 알고리즘은 3.9장의 logistic regression 그대로이고, gradient(기울기)도 같은 식이다. [3.3장 §1](03-03-learning-signals.md#1-정답은-loss-안-어디에-있나)에서 loss에는 정답 $y^{(i)}$가 들어갈 자리가 있다고 했다. self-training은 그 자리의 일부를 사람의 label 대신 모델 자신의 예측으로 채운다. 다음 블록은 그 한 round다. label이 있는 4개로 학습하고, label 없는 4개 가운데 확신도가 threshold(임곗값) 0.9 이상인 것만 pseudo-label을 붙여 더한다. 확신도는 두 class 확률 가운데 큰 쪽, 곧 $\max(q, 1 - q)$다.

```python
import numpy as np

def train(X, y, lr=0.1, steps=2000):            # logistic regression(3.9장 §2)
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        r = 1 / (1 + np.exp(-(X @ w + b))) - y
        w, b = w - lr * X.T @ r / len(y), b - lr * r.mean()
    return w, b

XL = np.array([[-2.0, -1.5], [1.0, -1.2], [2.0, 1.4], [-1.0, 1.7]])   # label 있는 4개
yL = np.array([0.0, 0.0, 1.0, 1.0])
XU = np.array([[3.5, -1.6], [-3.0, 1.2], [0.5, 0.1], [0.0, 2.5]])    # label 없는 4개
w, b = train(XL, yL)
q = 1 / (1 + np.exp(-(XU @ w + b)))             # class 1일 확률
keep = np.maximum(q, 1 - q) >= 0.9              # 확신도가 threshold 이상인 것만
print("q", q.round(3), "keep", keep)
XL, yL = np.vstack([XL, XU[keep]]), np.r_[yL, (q[keep] > 0.5).astype(float)]
print(f"{len(yL)}개로 다시 학습한 w {train(XL, yL)[0].round(3)}, 처음 w {w.round(3)}")
```

```text
q [0.002 0.981 0.531 1.   ] keep [ True  True False  True]
7개로 다시 학습한 w [-0.253  4.106], 처음 w [0.224 4.17 ]
```

label 없는 4개 가운데 3개가 threshold를 넘어 pseudo-label을 받았다. 두 class 사이 가운데쯤의 $(0.5, 0.1)$은 확률이 0.531이라 남았다. pseudo-label은 확률이 0.5보다 크면 1, 아니면 0이다. 7개로 다시 학습하자 weight가 바뀌었다. 학습 알고리즘은 3.9장과 같은 `train` 함수이고, 그 함수는 어느 label이 사람의 것이고 어느 것이 모델의 것인지 모른다.

### 2.3 시연: label 4개와 label 없는 예제 200개

같은 절차를 round 여러 번으로 돌린다. 설정은 실험 전에 정했다. 두 class는 2차원 Gaussian 무리이고, standard deviation(표준편차)이 $x_1$ 방향으로 2, $x_2$ 방향으로 0.5라서 옆으로 길게 퍼져 있다. 두 무리의 평균만 다르게 해서 두 설정을 만든다.

| 설정 | class 0의 평균 | class 1의 평균 |
|---|---|---|
| 1. 떨어진 두 무리 | $(0, -1.5)$ | $(0, 1.5)$ |
| 2. 겹치는 두 무리 | $(0, -0.5)$ | $(0, 0.5)$ |

학습에 쓸 수 있는 예제는 204개이고, 그중 class마다 2개씩 무작위로 고른 4개만 label을 쓴다. 나머지 200개는 label 없이 쓴다. round마다 남은 label 없는 예제를 예측해, 확신도가 0.9 이상인 것 가운데 확신도가 높은 순으로 최대 20개에 pseudo-label을 붙인다. 한 번 붙인 pseudo-label은 고치지 않는다. 그다음 처음 4개와 지금까지의 pseudo-label 전체로 weight를 0에서 다시 학습한다. threshold를 넘는 예제가 없으면 멈추고, 최대 10 round다. 학습은 learning rate(학습률) 0.1로 2000번이다. test 예제 1000개로 accuracy를 재고, seed 0~4로 반복한다. 비교를 위해 204개 모두에 참 label을 쓴 모델도 학습한다. 코드는 [`self_training.py`](../code/part03/03-10-other-learning-paradigms/self_training.py)에 있다.

| 설정 | label 4개만(round 0) | self-training 끝 | 204개 모두 label |
|---|---|---|---|
| 1. 떨어진 두 무리 | 0.991 ± 0.016 | 0.975 ± 0.049 | 0.999 ± 0.001 |
| 2. 겹치는 두 무리 | 0.650 ± 0.207 | 0.622 ± 0.123 | 0.836 ± 0.008 |

표의 값은 test accuracy의 다섯 seed 평균 ± standard deviation이다. seed마다 처음과 끝의 test accuracy, 그리고 붙인 pseudo-label 가운데 틀린 것의 수는 다음과 같다.

| seed | 설정 1: 처음 → 끝 | 틀린 pseudo-label | 설정 2: 처음 → 끝 | 틀린 pseudo-label |
|---|---|---|---|---|
| 0 | 1.000 → 1.000 | 0 / 195 | 0.762 → 0.658 | 42 / 151 |
| 1 | 1.000 → 1.000 | 0 / 196 | 0.839 → 0.813 | 11 / 142 |
| 2 | 0.998 → 0.998 | 0 / 196 | 0.275 → 0.473 | 96 / 164 |
| 3 | 0.960 → 0.876 | 18 / 177 | 0.579 → 0.505 | 79 / 164 |
| 4 | 0.997 → 0.999 | 0 / 194 | 0.795 → 0.662 | 32 / 135 |

두 설정 모두 self-training이 label 4개만 쓴 모델보다 평균을 올리지 못했다.

설정 1에서는 label 4개만으로도 거의 모든 test 예제를 맞혔다. 두 무리 사이에 빈 띠가 넓어서 점 4개로 그은 직선도 대부분 그 띠를 지난다. 다섯 seed 가운데 넷은 틀린 pseudo-label이 하나도 없었고, 끝의 accuracy도 처음과 거의 같았다. seed 3은 0.960에서 시작해 0.876으로 끝났다. §2.1의 경고대로, supervised classifier만으로 성능이 좋을 때는 얻을 것보다 잃을 것이 크다.

설정 2는 두 무리가 겹친다. 204개 모두에 참 label을 써도 0.836이다. 다섯 seed 가운데 넷에서 self-training 뒤에 accuracy가 떨어졌다. 붙인 pseudo-label의 7.7~58.5%가 틀렸다. seed 2만 0.275에서 0.473으로 올랐지만, 처음 모델이 절반 넘게 틀리는 경계에서 출발한 경우이고 끝의 값도 0.5에 못 미친다.

### 2.4 함정: confirmation bias

network가 예측한 틀린 pseudo-label에 overfitting(과적합)하는 것을 confirmation bias(확증 편향)라 한다 [@Arazo2019]. 틀린 예측을 label 없는 sample의 label로 쓰면 그 틀림이 강화된다 [@Arazo2019]. Arazo 등은 deep learning(딥러닝)의 image classification(이미지 분류)에서 단순한 pseudo-labeling이 confirmation bias 때문에 틀린 pseudo-label에 overfitting함을 보였다 [@Arazo2019]. data augmentation(데이터 증강)은 입력을 조금 바꾼 사본을 학습 데이터에 더하는 기법이다. mini-batch는 한 번의 update에 쓰는 학습 데이터의 일부 묶음이다([4.1장 §2](../part04-deep-learning/04-01-batch-step-epoch.md#2-batch와-mini-batch)). confirmation bias를 줄이는 regularization(규제)으로는 두 sample과 그 label을 일정 비율로 섞어 학습하는 mixup이라는 data augmentation과, mini-batch마다 최소 개수의 label sample을 두는 것이 효과가 있었다 [@Arazo2019]. label sample이 label 없는 sample보다 훨씬 적으면 pseudo-label에 맞추는 항이 loss를 지배하기 때문이다 [@Arazo2019].

설정 1의 seed 3에서 그 과정을 볼 수 있다. 두 무리는 평균이 $x_1$ 방향으로 같고 퍼진 모양도 같으므로 가장 잘 가르는 경계는 가로선 $x_2 = 0$, 곧 slope가 0인 직선이다. slope는 직선이 $x_1$ 방향으로 1만큼 갈 때 $x_2$가 바뀌는 양 $dx_2/dx_1$이다. label 4개로 학습한 경계는 slope가 $+0.358$이었고 test accuracy는 0.960이었다. round 1과 2의 경계는 slope가 0.565, 0.687로 커졌고 test accuracy는 0.893, 0.848로 내려갔다. 이 두 모델이 학습한 pseudo-label 40개는 모두 맞았다. 모델이 확신하는 예제는 자기 경계에서 먼 예제다. 경계가 오른쪽으로 갈수록 올라가게 기울어 있으면, 경계에서 먼 class 1 점은 왼쪽 위에, class 0 점은 오른쪽 아래에 몰린다. round 0에서 더한 pseudo-label의 $x_1$ 평균은 class 1이 $-2.79$, class 0이 $+3.66$이었고, label 없는 예제 200개 전체에서는 두 class 모두 0 근처($+0.01$, $+0.05$)였다. label은 맞아도 학습 데이터에 실제로는 없는 「$x_1$이 작을수록 class 1」이라는 관계가 생겨, 경계가 더 기운다. round 3에서는 slope가 0.750, test accuracy가 0.831이 되었다. 경계가 기울어 있는 동안 round 2부터 틀린 pseudo-label이 섞여 들어왔고, 끝까지 18개가 쌓였다. survey가 확신도 추정의 품질, 곧 예측 확률의 순위가 실제 확신 순위를 반영하는지가 self-training의 성능을 크게 좌우한다고 쓴 것이 이 지점이다 [@VanEngelen2020].

threshold를 낮추면 더 많은 예측이 pseudo-label이 된다. 같은 실행에서 threshold를 0.5로 낮추면 모든 예측이 통과해 200개 모두가 pseudo-label을 받았다. 설정 2의 seed 4에서는 틀린 pseudo-label이 32개에서 86개로 늘고, 끝의 accuracy가 0.662에서 0.559로 내려갔다.

> **주의** self-training은 label 없는 데이터를 공짜 label로 바꾸지 않는다. 모델의 실수가 그대로 정답이 된다. 처음 모델이 좋으면 더할 것이 적고, 나쁘면 실수가 굳는다. 쓰기 전에 label 데이터에서 떼어 둔 validation set(검증 세트)으로 self-training을 한 모델과 하지 않은 모델을 비교한다.

### 2.5 FixMatch: 확신도와 augmentation을 함께 쓴다

FixMatch는 약하게 증강한 label 없는 이미지에 대한 모델 예측으로 pseudo-label을 만들고, 모델이 높은 확신으로 예측할 때만 그 pseudo-label을 남긴다 [@Sohn2020]. 그다음 같은 이미지를 강하게 증강한 입력이 그 pseudo-label을 예측하도록 학습한다 [@Sohn2020]. weak augmentation(약한 증강)은 표준적인 뒤집기와 이동이고, strong augmentation(강한 증강)에는 RandAugment·CTAugment와 Cutout을 쓴다 [@Sohn2020]. strong augmentation 입력의 예측을 pseudo-label에 맞출 때는 cross-entropy(교차 엔트로피) loss를 쓴다 [@Sohn2020]. data augmentation은 [4.6장 §3](../part04-deep-learning/04-06-regularization-normalization.md#3-data-augmentation)과 [6.1장 §4](../part06-computer-vision/06-01-image-data.md#4-이미지-augmentation)에서 자세히 본다.

pseudo-label을 남길 확신도 threshold $\tau$는 scalar(스칼라) hyperparameter(하이퍼파라미터)다 [@Sohn2020]. ImageNet을 뺀 실험에서 FixMatch는 label 수와 dataset(데이터셋)에 관계없이 같은 hyperparameter를 썼고, threshold는 $\tau = 0.95$였다 [@Sohn2020]. 학습 초기에는 최대 예측 확률이 보통 $\tau$보다 낮고, 학습이 진행되어 예측이 더 확신에 차면 $\tau$를 넘는 경우가 잦아진다 [@Sohn2020]. 그래서 threshold를 고정해 두어도 학습이 진행될수록 pseudo-label을 받는 예제가 늘어난다.

FixMatch는 CIFAR-10에서 label 250개로 accuracy 94.93%, class마다 4개인 label 40개로 88.61%를 냈다 [@Sohn2020]. 논문 시점의 benchmark(벤치마크) 결과이고, image classification용 neural network와 strong augmentation을 쓴 조건의 값이다. §2.3의 linear model 시연과 나란히 비교할 수 없다.

큰 모델이 작은 모델에게 pseudo-label을 붙여 주는 학습은 9.6장에서 본다.

## 3. multi-task learning

### 3.1 공유 layer와 task별 head

같은 입력에서 여러 가지를 예측해야 할 때가 있다. 사진 한 장에서 물체의 종류와 위치를 함께 내거나, 음성 하나에서 글과 언어를 함께 내는 경우다. task마다 모델을 따로 두면 한 task의 데이터는 그 모델만 가르친다.

Caruana는 multitask learning을 관련된 task들의 학습 신호에 담긴 정보를 써서 generalization(일반화)을 높이는 방법으로 정의하고, 공유 representation(표현)을 쓰며 task들을 함께 학습해 이를 한다고 쓴다 [@Caruana1997]. 그의 multitask network는 모든 task로 함께 학습되는 공유 hidden layer(은닉층: 입력과 출력 사이에 있는 layer)를 써서, 각 task를 위해 배운 것이 다른 task를 더 잘 배우게 도울 수 있다 [@Caruana1997]. 가장 단순한 방법은 backpropagation(역전파)으로 학습하는 network에 task, 곧 출력을 더하는 것이다 [@Caruana1997]. Ruder의 정리도 같다. 관련된 task들 사이에서 representation을 공유하면 원래 task에서 더 잘 generalize할 수 있고, 이것을 Multi-Task Learning(MTL)이라 한다 [@Ruder2017].

neural network에서 가장 흔한 방법은 hard parameter sharing이다 [@Ruder2017]. hidden layer를 모든 task가 공유하고, task마다 output layer(출력층: 최종 출력을 내는 layer)를 따로 둔다 [@Ruder2017]. 이 task별 출력 부분이 [1.4장 §2.3](../part01-big-picture/01-04-training-methods-map.md#23-바꾸는-범위-어느-weight를-바꾸나)의 head다. task마다 모델을 따로 두고 모델 parameter(파라미터) 사이의 거리를 regularize해 비슷하게 만드는 soft parameter sharing도 있다 [@Ruder2017].

```mermaid
flowchart TD
  X["입력 x"] --> S["공유 layer<br/>θ_s"]
  S --> HA["head A<br/>θ_A"]
  S --> HB["head B<br/>θ_B"]
  HA --> LA["평균 loss J_A"]
  HB --> LB["평균 loss J_B"]
  LA --> J["J = λ_A J_A + λ_B J_B"]
  LB --> J
```

그림: hard parameter sharing. 입력은 공유 layer를 지나 task마다 다른 head로 갈라지고, task별 loss를 가중합한 $J$를 줄인다.

### 3.2 loss와 gradient: 어느 weight가 무엇으로 바뀌나

task가 $T$개면 task마다 평균 loss $J_t$가 하나씩 있다. 이것들을 하나의 objective(목적 함수)로 묶는 가장 단순한 방법은 가중합이다.

$$J(\boldsymbol{\theta}_{\text{s}}, \boldsymbol{\theta}_1, \dots, \boldsymbol{\theta}_T) = \sum_{t=1}^{T} \lambda_t\, J_t(\boldsymbol{\theta}_{\text{s}}, \boldsymbol{\theta}_t)$$

$\boldsymbol{\theta}_{\text{s}}$는 공유 layer의 parameter, $\boldsymbol{\theta}_t$는 task $t$의 head의 parameter, $J_t$는 task $t$의 예제로 잰 평균 loss다. $\lambda_t$는 task $t$의 loss에 얼마나 무게를 둘지 정하는 0 이상의 수이고, 이 책은 학습 전에 정하는 hyperparameter로 둔다. task별 비중을 학습으로 정하는 방법도 있다. Ruder가 소개하는 Kendall 등의 방법은 task별 불확실성을 고려해 cost function에서 각 task의 상대 비중을 정한다 [@Ruder2017]. Ruder는 loss function을 둘 이상 함께 줄이고 있다면 사실상 multi-task learning을 하는 것이라고까지 넓게 본다 [@Ruder2017].

gradient를 parameter별로 나눠 보면 무엇이 공유되는지 드러난다. $J_t$는 자기 head $\boldsymbol{\theta}_t$와 공유 $\boldsymbol{\theta}_{\text{s}}$에만 기대므로 다음이 된다.

$$\nabla_{\boldsymbol{\theta}_{\text{s}}} J = \sum_{t=1}^{T} \lambda_t \nabla_{\boldsymbol{\theta}_{\text{s}}} J_t, \qquad \nabla_{\boldsymbol{\theta}_t} J = \lambda_t \nabla_{\boldsymbol{\theta}_t} J_t$$

공유 layer는 모든 task의 gradient를 더한 방향으로 바뀌고, head는 자기 task의 gradient로만 바뀐다. Goodfellow 등도 같은 말을 한다. task별 parameter는 자기 task의 예제에서만 이득을 얻고, 모든 task가 공유하는 parameter는 모든 task의 데이터를 모은 것에서 이득을 얻는다 [@Goodfellow2016].

작은 숫자로 보면, 공유 weight 두 개에 대한 task A의 gradient가 $(0.2, -0.4)$, task B의 gradient가 $(-0.6, -0.2)$이고 $\lambda_A = 1$, $\lambda_B = 0.5$라고 하자. 공유 weight의 gradient는 다음과 같다.

$$1 \times (0.2, -0.4) + 0.5 \times (-0.6, -0.2) = (-0.1, -0.5)$$

첫째 weight에서 A는 줄이는 쪽, B는 늘리는 쪽을 원하고, 합은 B 쪽으로 기운다. 둘째 weight에서는 둘이 같은 쪽을 원해 서로 힘을 보탠다. 공유 layer는 task들의 요구를 $\lambda_t$로 가중해 절충한다. 요구가 자주 엇갈리면 공유가 도리어 손해일 수 있고, 그것이 §3.3의 negative transfer(부정적 전이)다.

### 3.3 언제 돕고 언제 해치나

공유가 왜 도움이 되나? 모델의 일부가 task들 사이에서 공유되면 그 부분은 좋은 값 쪽으로 더 강하게 제약된다 [@Goodfellow2016]. Ruder는 Baxter(1997)의 결과를 전하며, 공유 parameter가 overfitting할 위험이 task별 parameter보다 task 수 $T$배 정도(order $T$) 작다고 쓴다 [@Ruder2017]. 여러 task의 데이터가 함께 공유 layer를 가르치므로, 한 task의 데이터만으로 맞추는 것보다 우연한 잡음에 덜 끌린다.

그 이득에는 조건이 있다. 공유 parameter로 generalization이 좋아지는 것은 task들 사이에 정말로 공유되는 무언가가 있을 때뿐이다 [@Goodfellow2016]. 관련 없는 task와 정보를 공유하면 오히려 성능이 나빠질 수 있고, 이를 negative transfer라 한다 [@Ruder2017]. hard parameter sharing은 task들이 가깝게 관련되지 않았거나 서로 다른 수준의 reasoning(추론)을 요구하면 쉽게 효과를 잃는다 [@Ruder2017].

[1.5장 §4.3](../part01-big-picture/01-05-landmark-models.md#43-whisper-인터넷-자막으로-배운-음성-인식)의 Whisper가 큰 규모의 예다. Whisper는 다국어 음성 인식, 음성 번역, 언어 식별, 음성 구간 검출 같은 여러 음성 처리 task로 학습한 sequence-to-sequence Transformer 하나이고, 모든 task를 decoder(디코더)가 예측할 token(토큰) 열로 나타내며 특수 token이 task를 지정한다 [@Radford2023]. 언어 token 다음에 `<|transcribe|>`나 `<|translate|>` token을 두어 무엇을 할지 정한다 [@Radford2023]. task별 head를 따로 두지 않고, 출력의 형식으로 task를 나눈 것이다.

Whisper 논문은 transfer가 규모에 따라 달라짐을 보였다. 적당한 compute(계산량)로 학습한 작은 모델에서는 task와 언어 사이에 negative transfer가 있어, 같은 compute의 English 전용 모델보다 여러 task를 함께 배운 모델이 못했다 [@Radford2023]. 규모가 커지면 multitask·multilingual 모델이 더 좋아져, 가장 큰 모델들은 English 전용 학습보다 나았다 [@Radford2023]. 논문은 이를 다른 task에서 온 positive transfer(긍정적 전이)로 본다 [@Radford2023]. 이 비교는 zero-shot English 음성 인식 benchmark의 평균으로 쟀다 [@Radford2023]. 함께 배운 모델은 compute의 65%만 English 음성 인식 task에 썼으므로, 그만큼 맞춰 비교했다 [@Radford2023].

backbone과 head로 나눈 이미지 모델은 [6.4장](../part06-computer-vision/06-04-backbone-neck-head.md#1-세-부품), 여러 loss를 함께 쓰는 detection model(검출 모델)은 [6.5장](../part06-computer-vision/06-05-detection-classic.md#6-loss)에서 본다.

## 4. continual learning

### 4.1 무엇이 다른가

continual learning은 앞에서 배운 task를 수행하는 법을 잊지 않고 연속된 task를 배우는 능력이다 [@Kirkpatrick2017]. lifelong learning, sequential learning, incremental learning이라고도 부르며, 핵심 기준은 학습이 차례로 일어나고 한 번에 한두 task의 데이터 일부만 쓸 수 있다는 것이다 [@DeLange2021]. 정적인 모델은 새 데이터가 생길 때마다 처음부터 다시 학습해야 하는데, 데이터가 stream으로 오거나 저장 제약·privacy 때문에 데이터를 잠시만 쓸 수 있으면 이 방식은 곧 감당할 수 없게 된다 [@DeLange2021].

비슷한 이름 둘과의 관계는 다음과 같다. [1.3장 §2.7](../part01-big-picture/01-03-model-lifecycle.md#27-모니터링-배포한-뒤에도-지켜본다)의 concept drift는 입력과 정답의 관계가 시간이 지나며 바뀌는 현상이고, continual learning은 그렇게 바뀌어 가는 데이터로 배우는 방법의 하나다. [1.4장 §2.5](../part01-big-picture/01-04-training-methods-map.md#25-데이터가-들어오는-방식)의 online learning(온라인 학습)은 쓰는 동안 새로 들어오는 데이터로 모델을 계속 고치는 방식이다. De Lange 등의 survey가 주로 다루는 설정에서는 데이터가 task 단위의 묶음으로 차례로 오고, 한 task의 데이터는 한꺼번에 주어져 여러 번 반복해 학습할 수 있다 [@DeLange2021]. task·class·domain의 구분 없이 임의의 데이터 stream으로 배우는 더 일반적인 설정도 continual learning에 든다 [@DeLange2021].

### 4.2 catastrophic forgetting

continual learning의 핵심 문제는 catastrophic forgetting 없이 배우는 것이다 [@DeLange2021]. catastrophic forgetting은 task B의 정보를 받아들이는 동안 앞서 배운 task A의 지식을 갑자기 잃는 현상이다 [@Kirkpatrick2017]. network를 여러 task에 차례로 학습할 때, task A에 중요한 weight가 task B의 objective에 맞게 바뀌어서 생긴다 [@Kirkpatrick2017].

학습 중에 여러 task의 데이터를 섞으면 network weight를 모든 task에 함께 맞출 수 있어 forgetting이 일어나지 않는다 [@Kirkpatrick2017]. §3의 multi-task learning 방식이다. 문제는 task가 차례로 올 때다. 그때 이 방식을 쓰려면 옛 데이터를 저장해 두었다가 다시 보여 주는 replay를 해야 하는데, 저장하고 다시 볼 양이 task 수에 비례해 task가 많으면 비현실적이다 [@Kirkpatrick2017].

더 일반적으로는 neural network의 stability-plasticity dilemma에서 나오는 문제다 [@DeLange2021]. plasticity는 새 지식을 받아들이는 능력, stability는 옛 지식을 지키는 능력이다 [@DeLange2021]. 같은 weight로 둘을 다 해야 하니 한쪽을 키우면 다른 쪽이 줄기 쉽다.

### 4.3 시연: 함께 배우기와 차례로 배우기

설정은 실험 전에 정했다. task A와 B는 둘 다 2차원 binary classification(이진 분류)이고, 입력 평면의 다른 영역에 있다. class마다 standard deviation 0.5인 Gaussian 무리 하나다.

| task | class 0의 평균 | class 1의 평균 | 두 class를 가르는 곳 |
|---|---|---|---|
| A | $(-4, -3)$ | $(-4, -1)$ | $x_2 = -2$ 근처 |
| B | $(0, 1)$ | $(0, 3)$ | $x_2 = 2$ 근처 |

task마다 학습 예제 200개, test 예제 1000개이고 두 class가 반씩이다. A는 $x_1 = -4$에서 $x_2 = -2$ 근처, B는 $x_1 = 0$에서 $x_2 = 2$ 근처를 가르면 되므로, 그 두 점을 지나는 기울어진 직선 $x_2 = x_1 + 2$ 하나로 둘 다 가를 수 있다. 모델은 logistic regression이고, 학습 단계마다 learning rate 0.1로 2000번 gradient descent(경사 하강법)를 한다. 세 가지로 학습한다.

- joint: A와 B의 학습 데이터 400개를 합쳐 weight 0에서 학습한다.
- A → B: A로 학습한 뒤, 그 weight에서 B만으로 이어 학습한다.
- A → B + replay: 같은 A weight에서, B의 200개에 A 학습 데이터 가운데 무작위로 고른 20개(10%)를 섞어 이어 학습한다.

seed 0~4로 반복하고 A와 B의 test accuracy를 잰다. 코드는 [`forgetting.py`](../code/part03/03-10-other-learning-paradigms/forgetting.py)에 있다.

| 학습 | A test accuracy | B test accuracy |
|---|---|---|
| A만(B를 배우기 전) | 0.972 ± 0.001 | 0.504 ± 0.001 |
| joint | 0.925 ± 0.007 | 0.919 ± 0.006 |
| A → B | 0.500 ± 0.000 | 0.975 ± 0.004 |
| A → B + replay | 0.860 ± 0.016 | 0.936 ± 0.008 |

다섯 seed 모두에서 joint는 A·B를 0.9 넘게 맞혔다(A 0.918~0.937, B 0.914~0.930). 그러니 A와 B를 모두 푸는 weight가 이 모델 안에 있다. 그런데 A → B에서는 다섯 seed 모두 A가 0.500이 되었다. 두 class가 반씩인 test set(테스트 세트)이므로 한 class만 답해도 나오는 값이다. B를 배우기 전에는 A를 0.972 맞혔으니, 모델은 A를 배웠다가 잃었다. 이것이 catastrophic forgetting이다.

replay는 A를 평균 0.860으로 지켰다. 다섯 seed 모두 A → B의 0.500보다 높고 joint보다 낮다(0.833~0.877). A 학습 데이터 20개만 섞었는데도 덜 잊었다.

B 쪽은 반대 순서다. A → B의 B는 0.975로 joint의 0.919보다 높다. B만 맞추면 되니 경계를 B에 가장 알맞게 둘 수 있었다. joint는 직선 하나로 두 task를 함께 맞추느라 양쪽에서 조금씩 양보했다. 이 양보는 차례로 배워서 생긴 것이 아니라 모델의 한계에서 온다. stability-plasticity의 맞바꿈은 차례로 배우는 두 줄에서 보인다. A → B는 plasticity를 다 써서 B를 0.975 맞히고 A를 잃었고, replay는 B를 0.936으로 조금 내주는 대신 A를 0.860으로 지켰다.

### 4.4 왜 잊나: 같은 weight를 덮어쓴다

seed 0의 weight로 경계 $\mathbf{w}^\top\mathbf{x} + b = 0$을 풀어 보면 무슨 일이 있었는지 보인다([3.9장 §2.3](03-09-classical-ml.md#23-decision-boundary)). 경계를 $x_2$에 대해 풀어, task A가 있는 $x_1 = -4$와 task B가 있는 $x_1 = 0$에서 그 높이를 계산한다.

| 학습 | $\mathbf{w}$ | $b$ | 경계의 slope | $x_1 = -4$에서 경계 | $x_1 = 0$에서 경계 |
|---|---|---|---|---|---|
| A만 | $(-2.180, 5.159)$ | 1.375 | $+0.423$ | $x_2 = -1.957$ | $x_2 = -0.267$ |
| joint | $(-2.806, 3.089)$ | $-5.454$ | $+0.908$ | $x_2 = -1.868$ | $x_2 = 1.766$ |
| A → B | $(-0.278, 3.610)$ | $-6.962$ | $+0.077$ | $x_2 = 1.620$ | $x_2 = 1.929$ |
| A → B + replay | $(-2.627, 3.118)$ | $-5.865$ | $+0.843$ | $x_2 = -1.489$ | $x_2 = 1.881$ |

A를 배운 경계는 $x_1 = -4$에서 $x_2 = -1.957$을 지나 A의 두 class 사이에 있었다. B만으로 이어 배우자 경계가 거의 가로선이 되었고, $x_1 = -4$에서 $x_2 = 1.620$으로 올라갔다. A의 점은 $x_2$가 $-3$과 $-1$ 근처에 모여 있어 이 경계보다 한참 아래에 있다. 그래서 A의 점이 모두 class 0으로 예측되고 accuracy가 0.500이 된다.

까닭은 B의 loss에 있다. [3.9장 §2.2](03-09-classical-ml.md#22-binary-cross-entropy를-gradient-descent로-줄인다)의 gradient $\frac{1}{m}\mathbf{X}^\top(\mathbf{q} - \mathbf{y})$에서 $\mathbf{X}$와 $\mathbf{y}$는 지금 학습하는 데이터다. B만으로 학습하면 이 식에 A의 예제가 하나도 없다. B의 loss는 A를 가르는 데 필요한 방향을 지키라고 요구하지 않는다. weight는 B의 loss가 줄어드는 쪽으로만 움직이고, 그 weight가 A를 가르던 바로 그 weight다. A와 B가 같은 $\mathbf{w}$와 $b$를 쓰므로, B에 맞게 고친 만큼 A의 경계가 덮어써진다. replay가 A 예제 20개를 섞으면 그 20개의 항이 gradient에 남아, A의 경계를 지키는 쪽으로 weight를 당긴다. replay의 경계가 $x_1 = -4$에서 $x_2 = -1.489$로 A의 class 1 쪽에 치우친 것은 A의 20개가 B의 200개보다 약하게 당기기 때문으로 볼 수 있다.

이 시연은 parameter 3개짜리 linear model이다. 여러 layer로 된 neural network에서 왜 같은 weight를 덮어쓰면 잃는지, fine-tuning(파인튜닝)에서 그것을 어떻게 막는지는 9.5장에서 본다.

### 4.5 대책의 세 계열

De Lange 등은 continual learning 방법을 task별 정보를 어떻게 저장하고 쓰는지에 따라 세 계열로 나눈다 [@DeLange2021].

| 계열 | 하는 일 | 대가 |
|---|---|---|
| replay | sample을 원래 형태로 저장하거나 generative model(생성 모델)로 만든 sample로, 새 task를 배울 때 옛 task sample을 다시 써서 forgetting을 줄인다 [@DeLange2021] | class 수가 늘 때 확장성이 제한된다 [@DeLange2021] |
| regularization 기반 | 원래 입력을 저장하지 않고, loss function에 regularization 항을 더해 새 데이터를 배울 때 옛 지식을 굳힌다 [@DeLange2021] | 옛 데이터를 보지 않고 weight만으로 옛 task를 지켜야 한다 |
| parameter isolation | task마다 다른 parameter를 배정한다. 새 task에 가지를 키우고 이전 task의 parameter를 고정하거나, 고정된 구조 안에서 task마다 쓸 부분을 나눈다 [@DeLange2021] | 예측할 때 어느 task인지 알려 주는 정보가 보통 필요해, task마다 head를 따로 두는 설정에 묶인다 [@DeLange2021] |

replay는 §4.3에서 시험한 A → B + replay다. 저장한 sample 일부로 다시 학습하는 방법의 성능은 이전 task와 현재 task를 함께 학습한 joint training이 상한이다 [@DeLange2021]. 시연에서도 replay의 A는 joint를 넘지 못했다.

regularization 기반의 대표가 elastic weight consolidation(EWC)이다. EWC는 옛 task에 중요한 weight의 학습을 선택적으로 늦춰 옛 task를 기억한다 [@Kirkpatrick2017]. task B를 배울 때 줄이는 objective는 다음과 같다 [@Kirkpatrick2017].

$$J(\boldsymbol{\theta}) = J_B(\boldsymbol{\theta}) + \sum_i \frac{\lambda}{2} F_i \left(\theta_i - \theta^*_{A,i}\right)^2$$

$J_B$는 task B의 예제로 잰 평균 loss, $\theta_i$는 $i$번째 parameter, $\theta^*_{A,i}$는 task A를 배운 뒤의 그 값이다. $F_i$는 parameter $i$가 task A에 얼마나 중요한지를 재는 값으로, EWC는 Fisher information matrix(피셔 정보 행렬)의 대각 성분을 쓴다 [@Kirkpatrick2017]. $\lambda$는 옛 task를 새 task에 비해 얼마나 중요하게 볼지 정한다 [@Kirkpatrick2017]. 이 항은 parameter를 task A에서 찾은 값에 묶어 두는 용수철로 볼 수 있고, 용수철의 세기는 task A에 중요한 parameter일수록 크다 [@Kirkpatrick2017].

[3.5장 §5.2](03-05-overfitting-generalization.md#52-regularization과-weight-decay)의 weight decay(가중치 감쇠)는 모든 weight를 0 쪽으로 같은 세기로 당겼다. EWC는 0이 아니라 task A를 배운 뒤의 값 $\theta^*_{A,i}$ 쪽으로, parameter마다 다른 세기로 당긴다. 같은 세기를 고집하면 문제가 생긴다. Kirkpatrick 등의 permuted MNIST 실험은 손글씨 숫자 image dataset인 MNIST에서 task마다 고정된 무작위 순서를 정해 모든 image의 pixel을 섞는 식으로 task 여럿을 만든다 [@Kirkpatrick2017]. 이 실험에서, 모든 weight에 같은 세기의 이차 제약을 걸자 task A의 성능은 덜 떨어졌지만 모든 weight를 똑같이 지키는 바람에 task B를 제대로 배우지 못했다 [@Kirkpatrick2017]. EWC는 MNIST 기반 classification task들과 Atari 2600 게임 여러 개를 차례로 학습하는 실험으로 시연됐다 [@Kirkpatrick2017].

비교 기준도 정해져 있다. 이전 task 모델에서 시작해 이전 task 성능을 고려하지 않고 각 task를 학습하는 fine-tuning은 catastrophic forgetting을 일으키며 성능의 최소 기준이 된다 [@DeLange2021]. task sequence의 모든 데이터를 한꺼번에 쓰는 joint training은 continual learning의 설정을 어기지만 목표로 삼을 기준 성능을 준다 [@DeLange2021]. §4.3의 A → B가 앞의 것, joint가 뒤의 것이다.

pre-trained model(사전학습 모델)을 새 분야의 데이터로 더 배우는 continual pre-training(추가 사전학습)은 [8.5장](../part08-pretraining/08-05-continual-pretraining.md#1-무엇을-더-학습하나), 배포한 모델을 새 데이터로 다시 학습하는 운영은 13.6장에서 본다.

## 5. federated learning

### 5.1 데이터를 모을 수 없을 때

지금까지의 학습은 데이터를 한곳에 모아 두고 했다. 휴대폰 키보드의 다음 단어 예측을 생각해 보자. language model(언어 모델)은 터치스크린 키보드의 다음 단어 예측을 개선해 텍스트 입력을 좋게 할 수 있는데, 그 학습 데이터는 사용자가 입력한 모든 것이라 비밀번호·URL·메시지까지 들어 있어 privacy에 민감하다 [@McMahan2017]. 한편 입력한 텍스트는 그 자체로 language model 학습의 label이 되므로 label을 따로 붙일 필요가 없다 [@McMahan2017]. 학습할 데이터가 기기마다 이미 있는데, 그것을 server로 올리기 어렵다.

federated learning은 학습 데이터를 모바일 기기에 둔 채, 기기에서 계산한 update를 모아 공유 모델을 학습하는 방식이다 [@McMahan2017]. 이름은 중앙 server가 조율하는, 느슨하게 연합한 참여 기기, 곧 client들이 학습 문제를 푼다는 데서 왔다 [@McMahan2017]. client마다 server에 올리지 않는 자기 몫의 학습 데이터가 있고, client는 server가 가진 현재 global model에 대한 update만 계산해 보낸다 [@McMahan2017]. Kairouz 등의 survey는 원 데이터를 local에 두고 교환·전송하지 않으며, 학습 task에 필요한 최소한의 정보만 담은 update를 보내 바로 집계한다는 점을 정의에 넣는다 [@Kairouz2019]. 이 정의는 중앙 server 없이 기기끼리 주고받는 peer-to-peer 학습과 federated learning을 구분한다 [@Kairouz2019]. federated learning이라는 말은 2016년 McMahan 등이 처음 썼다 [@Kairouz2019]. 같은 survey의 2021년 버전은 Google이 Gboard 모바일 키보드에 federated learning을 널리 쓴다고 적는다 [@Kairouz2019].

### 5.2 federated averaging

학습은 통신 round로 진행된다 [@McMahan2017]. round마다 client의 일정 비율을 무작위로 골라 server가 현재 모델 parameter를 보내고, 고른 client가 그 parameter와 자기 데이터로 계산한 update를 보내면 server가 그것을 반영한다 [@McMahan2017].

```mermaid
flowchart TD
  S["server: global weight θ"] -->|"θ를 보낸다"| C1["client 1<br/>데이터 n₁개"]
  S -->|"θ를 보낸다"| C2["client 2<br/>데이터 n₂개"]
  C1 -->|"local update로 θ₁"| A["server: weighted average<br/>(n₁θ₁ + n₂θ₂) / (n₁ + n₂)"]
  C2 -->|"local update로 θ₂"| A
  A -->|"다음 round"| S
```

그림: federated averaging의 한 round. 데이터는 client에 남고, server와 client 사이에는 weight만 오간다.

전체 objective는 client $k$의 평균 loss $J_k$에 그 client의 데이터 비율 $n_k / n$을 곱해 더한 것이다 [@McMahan2017].

$$J(\boldsymbol{\theta}) = \sum_{k=1}^{K} \frac{n_k}{n} J_k(\boldsymbol{\theta})$$

$K$는 client 수, $n_k$는 client $k$의 예제 수, $n$은 전체 예제 수다. 이 절의 세 기호는 McMahan 등의 것을 따랐고, 3부의 다른 곳에서 예제 수는 $m$이다 [@McMahan2017]. 이 식은 모든 데이터를 모아 평균한 loss와 같다. 각 client가 현재 모델에서 자기 데이터로 gradient descent를 한 걸음 가고 server가 그 결과 모델들을 $n_k / n$으로 weighted average를 내면, 모은 데이터로 한 걸음 간 것과 같은 update가 된다 [@McMahan2017]. 평균 내기 전에 client에서 local update를 여러 번 반복하는 방식을 FederatedAveraging(FedAvg)이라 부른다 [@McMahan2017]. 계산량은 세 hyperparameter로 정한다. round마다 계산하는 client의 비율 $C$, round마다 client가 자기 데이터를 도는 횟수 $E$, client update의 mini-batch 크기 $B$다 [@McMahan2017].

손으로 한 번 해 본다. client가 둘이고, client 1의 예제가 100개, client 2가 300개다. local update 뒤 client 1의 weight가 $(1.0, 2.0)$, client 2가 $(3.0, 0.0)$이라면 비중은 $100/400 = 0.25$와 $300/400 = 0.75$다.

$$0.25 \times (1.0, 2.0) + 0.75 \times (3.0, 0.0) = (0.25 + 2.25,\ 0.5 + 0) = (2.5, 0.5)$$

단순 평균 $(2.0, 1.0)$과 다르다. 데이터가 세 배 많은 client 2 쪽으로 세 배 당긴다.

다음 블록은 linear regression(선형 회귀)으로 FedAvg를 5 round 돌린다. 참 weight는 $(2, -1)$이고, client마다 자기 데이터로 mean squared error(MSE, 평균 제곱 오차)의 gradient descent를 5걸음 간 뒤 server가 예제 수로 평균한다. client의 데이터는 server로 가지 않는다.

```python
import numpy as np

rng = np.random.default_rng(0)
w_true = np.array([2.0, -1.0])
clients = []                                    # client마다 자기 데이터(server로 보내지 않는다)
for n in (100, 300):
    X = rng.normal(size=(n, 2))
    clients.append((X, X @ w_true + rng.normal(0, 0.1, n)))
n_k = np.array([len(y) for _, y in clients])
w = np.zeros(2)                                 # server의 global model
for rnd in range(1, 6):
    local = []
    for X, y in clients:                        # 각 client: global weight에서 local update 5걸음
        v = w.copy()
        for _ in range(5):
            v -= 0.1 * 2 * X.T @ (X @ v - y) / len(y)
        local.append(v)
    w = n_k @ np.array(local) / n_k.sum()       # server: 예제 수로 weighted average
    print(f"round {rnd}: client {np.round(local, 3).tolist()} -> 평균 {w.round(3)}")
```

```text
round 1: client [[1.234, -0.512], [1.3, -0.661]] -> 평균 [ 1.283 -0.624]
round 2: client [[1.721, -0.813], [1.747, -0.875]] -> 평균 [ 1.741 -0.86 ]
round 3: client [[1.896, -0.925], [1.907, -0.956]] -> 평균 [ 1.904 -0.949]
round 4: client [[1.958, -0.967], [1.964, -0.987]] -> 평균 [ 1.962 -0.982]
round 5: client [[1.98, -0.982], [1.984, -0.999]] -> 평균 [ 1.983 -0.995]
```

round 1의 평균은 손 계산과 같은 식이다.

$$0.25 \times (1.234, -0.512) + 0.75 \times (1.3, -0.661) \approx (1.283, -0.624)$$

round마다 server의 weight가 참 weight $(2, -1)$에 다가간다. 두 client의 데이터가 같은 distribution에서 나왔으므로 local weight도 서로 비슷하다. update는 [3.2장 §5](03-02-build-linear-regression.md#5-학습-루프)의 학습 루프와 같은 MSE gradient descent다.

평균이 잘 작동하려면 같은 출발점이 중요하다. McMahan 등은 서로 다른 seed로 초기화해 따로 학습한 두 MNIST 모델의 parameter를 평균하면 loss가 나빠졌지만, 같은 초기값에서 시작한 두 모델을 평균하면 전체 학습 데이터의 loss가 어느 부모 모델보다도 크게 줄었다고 보고했다 [@McMahan2017]. FedAvg는 round마다 그 round에 고른 client를 모두 같은 global weight에서 출발시킨다. McMahan 등의 실험(모델 구조 5개, dataset 4개)에서 FedAvg는 동기식 stochastic gradient descent(SGD, 확률적 경사 하강법)보다 필요한 통신 round 수를 10~100배 줄였다 [@McMahan2017]. SGD는 데이터 일부로 구한 gradient로 parameter를 고치는 gradient descent이고, [4.5장 §1](../part04-deep-learning/04-05-optimizers-learning-rate.md#1-sgd-일부로-구한-gradient)에서 자세히 본다. 비교 기준인 동기식 SGD를 논문은 FederatedSGD(FedSGD)라 부르고, FedAvg에서 client마다 자기 데이터 전체로 한 걸음만 가는 경우가 정확히 FedSGD다 [@McMahan2017]. 앞에서 본, client마다 한 걸음 간 뒤 server가 평균하는 방식이다.

### 5.3 non-IID와 통신

federated learning이 보통의 distributed optimization(분산 최적화)과 다른 성질이 있다. 첫째는 non-IID다. client의 학습 데이터는 특정 사용자의 기기 사용에 기대므로 한 사용자의 데이터가 전체 distribution을 대표하지 않는다 [@McMahan2017]. 데이터를 client에 무작위로 고르게 나누면 각 client의 loss $J_k$의 expectation(기댓값)이 전체 objective와 같은데(IID), 이것이 성립하지 않는 경우를 non-IID 설정이라 부른다 [@McMahan2017]. [2.3장 §5](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)의 i.i.d.(독립 동일 분포) 가정에서 「같은 distribution」이 client 단위로 깨진 것이다. 둘째는 불균형이다. 사용자마다 서비스를 쓰는 양이 달라 client별 데이터 양이 다르다 [@McMahan2017]. 이 밖에 참여 client 수가 client당 평균 예제 수보다 훨씬 많고, 기기가 자주 오프라인이거나 느리고 비싼 연결에 있다 [@McMahan2017].

통신이 가장 비싸다. data center 안의 optimization에서는 계산 비용이 지배하지만 federated optimization에서는 통신 비용이 지배한다 [@McMahan2017]. 그래서 FedAvg는 client에서 계산을 더 하고 통신 round를 줄인다. McMahan 등은 MNIST를 숫자 label로 정렬해 300개짜리 묶음 200개로 나누고 client 100개에 2개씩 주어, 대부분의 client가 숫자 두 개의 예제만 갖는 극단적인 non-IID partition을 만들었다 [@McMahan2017]. IID partition에서는 client당 계산을 늘리자 목표 accuracy까지의 round 수가 두 모델에서 35배와 46배 줄었고, 극단적인 non-IID partition에서는 줄어든 폭이 2.8~3.7배로 작았지만 여전히 컸다 [@McMahan2017].

### 5.4 update도 정보를 드러낸다

데이터를 보내지 않는다고 privacy가 저절로 지켜지지는 않는다. update가 local 데이터 전체 loss의 gradient이고 feature(특징)가 단어의 등장 여부를 늘어놓은 sparse vector(희소 벡터: 성분 대부분이 0인 vector)이면, 0이 아닌 gradient가 사용자가 입력한 단어를 그대로 드러낸다 [@McMahan2017]. [3.9장 §2.2](03-09-classical-ml.md#22-binary-cross-entropy를-gradient-descent로-줄인다)의 gradient $\frac{1}{m}\mathbf{X}^\top(\mathbf{q} - \mathbf{y})$에서 입력이 0인 feature의 성분은 0이므로, 0이 아닌 성분의 위치가 곧 입력에 있던 단어의 위치다. McMahan 등의 논문은 secure multiparty computation·differential privacy(DP, 차분 프라이버시)와의 결합 가능성을 끝에서 짧게 다룬다 [@McMahan2017].

여기서는 기법 셋이 무엇을 하는지만 적어 둔다. Kairouz 등은 secure multiparty computation을 흩어진 비공개 데이터로 어떤 함수든 비공개로 계산하는 일반적인 해법으로 두고, 특정 기능에 맞추면 더 효율적인 방법이 가능하다며 secure aggregation을 그런 기능의 하나로 든다 [@Kairouz2019]. secure aggregation은 client들이 값을 내되 server는 그 값들의 집계(보통 합)만 알게 하는 기능이다 [@Kairouz2019]. DP는 내놓는 모델에 사용자 한 명의 기여를 가릴 만큼의 불확실성을 넣는 것을 목표로 하고, 그 세기를 두 값 $(\varepsilon, \delta)$로 정량화한다 [@Kairouz2019]. 값이 작을수록 privacy가 강하다 [@Kairouz2019]. 한 data center 안에서 여러 GPU(그래픽 처리 장치)로 나눠 학습하는 distributed training은 12.7장에서 본다.

## 6. active learning

### 6.1 pool-based loop

label 없는 데이터는 많고 label은 비싸다면, 어느 예제에 label을 붙일지를 고를 수 있다. active learning은 학습 알고리즘이 사용자에게 label 없는 점의 label을 물어볼 수 있는 분야로, label 붙이기가 비싸므로 label이 가장 정보가 될 점을 고르는 것이 핵심 문제다 [@VanEngelen2020]. van Engelen과 Hoos는 active learning을 semi-supervised learning과 관련된 다른 분야로 본다 [@VanEngelen2020]. Ren 등의 survey는 active learning이 label 없는 데이터에서 가장 쓸모 있는 sample을 골라 oracle(예: 사람 annotator)에게 label을 받아, 성능을 지키면서 labeling(라벨링) 비용을 줄이려 한다고 쓴다 [@Ren2020].

적용 상황에 따라 세 가지로 나뉜다. membership query synthesis, stream-based selective sampling(선택적 샘플링), pool-based다 [@Ren2020]. membership query synthesis에서는 학습기가 입력 공간의 어떤 label 없는 sample이든, 학습기가 직접 만든 sample까지 label을 물을 수 있다 [@Ren2020]. stream-based는 stream의 sample마다 label을 물을지 따로 판단하고, pool-based는 전체 데이터를 평가해 순위를 매긴 뒤 가장 좋은 sample을 고른다 [@Ren2020]. 이 장은 pool-based를 본다. 처음에는 label 없는 pool에서 sample을 무작위로 몇 개 골라 label을 받고 supervised learning으로 학습한다 [@Ren2020]. 그 모델로 다음 sample을 골라 label을 받아 더하고 다시 학습하기를, label 예산이 다하거나 종료 조건에 이를 때까지 반복한다 [@Ren2020].

```mermaid
flowchart TD
  P["label 없는 pool"] --> Q["모델로 pool 전체를 예측"]
  Q --> K["가장 불확실한 예제 몇 개를 고른다"]
  K --> O["사람이 label을 붙인다"]
  O --> L["label 데이터에 더한다"]
  L --> T["label 데이터 전체로 다시 학습"]
  T --> Q
```

그림: pool-based active learning의 loop. 예산이 다할 때까지 예측, 고르기, label 붙이기, 다시 학습을 돈다.

Lewis와 Gale은 통계적 classifier를 학습하는 동안 예제를 차례로 고르는 알고리즘을 만들어 uncertainty sampling이라 불렀다 [@Lewis1994]. 사람이 예제에 label을 붙이고, 그 예제로 classifier를 학습하고, 그 classifier로 class 소속이 불분명한 새 예제를 고르기를 반복한다 [@Lewis1994]. 그림의 loop와 같다. 이 알고리즘은 class를 예측하고 그 예측이 얼마나 확실한지 값도 내는 classifier면 어떤 종류에도 쓸 수 있다 [@Lewis1994].

### 6.2 무엇을 고르나: 불확실성 척도

binary classification에서 가장 불확실한 예제는 class 1일 확률 $q$가 0.5에 가까운 예제다. Lewis와 Gale의 binary classification 실험에서 uncertainty sampling은 확률이 0.5에 가까운 예제를 골랐다 [@Lewis1994]. class가 여럿이면 척도가 여럿이다. margin sampling의 margin은 sample의 가장 높은 예측 확률과 두 번째로 높은 예측 확률의 차이이고, margin이 작을수록 불확실하므로 margin이 가장 작은 sample부터 한 번에 label을 물을 개수만큼 고른다 [@Ren2020]. entropy(엔트로피)를 척도로 쓸 때는 class 확률로 다음 값을 계산해 entropy가 가장 큰 sample부터 같은 개수만큼 고른다 [@Ren2020].

$$H(\mathbf{x}) = -\sum_i P(y_i \mid \mathbf{x}) \log P(y_i \mid \mathbf{x})$$

$y_i$는 $i$번째 class, $P(y_i \mid \mathbf{x})$는 모델이 $\mathbf{x}$에 대해 낸 그 class의 확률이다. entropy는 [2.4장 §2](../part02-math-and-tools/02-04-information-theory.md#2-entropy)에서 본, distribution이 고르게 퍼질수록 커지는 값이다.

binary classification에서는 두 척도가 같은 예제를 고른다. 두 확률이 $q$와 $1 - q$이므로 margin은 $|q - (1 - q)| = 2|q - 0.5|$이고, entropy도 $q$가 0.5에서 멀어질수록 작아진다.

| 예측 | margin | entropy |
|---|---|---|
| $q = 0.55$ | 0.10 | 0.688 |
| $q = 0.30$ | 0.40 | 0.611 |
| $q = 0.90$ | 0.80 | 0.325 |

어느 척도로도 0.55, 0.30, 0.90 순으로 불확실하다. class가 셋이면 갈릴 수 있다. 예측 $(0.5, 0.49, 0.01)$은 margin이 0.01, entropy가 0.742다. 예측 $(0.4, 0.3, 0.3)$은 margin이 0.10, entropy가 1.089다. margin은 앞의 것을, entropy는 뒤의 것을 더 불확실하다고 본다. margin은 1·2등 두 class 사이에서 망설이는 정도를, entropy는 class 전체에 퍼진 정도를 잰다.

척도는 모델의 확률을 믿는다는 전제 위에 있다. Ren 등은 deep learning 모델의 softmax(소프트맥스) 출력이 지나치게 확신하는 경향이 있어 확신도 척도로 믿기 어렵고, 이를 쓴 방법이 random sampling보다 못할 수 있다는 연구를 든다 [@Ren2020]. 확률이 얼마나 믿을 만한지는 [2.3장 §9.2](../part02-math-and-tools/02-03-probability-statistics.md#92-calibration-09라고-하면-90-맞나)의 calibration(보정)이다. 또 deep learning은 데이터를 많이 요구해 고전 active learning이 주는 적은 label로는 부족하고, sample을 하나씩 묻는 방식도 맞지 않는다 [@Ren2020]. 그래서 여러 개를 한 번에 고를 때 정보량만이 아니라 그 묶음 안 sample들의 다양성도 함께 보는 연구가 많다 [@Ren2020].

### 6.3 시연: uncertainty sampling 대 random sampling

설정은 실험 전에 정했다. 입력 $\mathbf{x}$는 $[-4, 4]^2$에서 고르게 뽑고, 정답은 경계 $x_2 = 0.5x_1$에서의 거리에 따라 확률적으로 정한다. class 1일 확률은 $\sigma\big(3(x_2 - 0.5x_1)\big)$이고 $\sigma$는 sigmoid(시그모이드)다. 경계에서 class 1 쪽으로 수직 거리 0.1인 점은 class 1일 확률이 0.583, 1.0인 점은 0.966이다. 경계 가까이에서만 class가 섞이는 데이터다. pool은 1000개, test는 1000개다.

두 전략 모두 pool에서 무작위로 고른 같은 10개로 시작한다. round마다 label 데이터로 logistic regression을 weight 0에서 다시 학습하고, 남은 pool에서 10개를 골라 label을 더한다. label이 100개가 될 때까지 9 round다. uncertainty sampling은 $|q - 0.5|$가 가장 작은 10개를 고르고, random sampling은 남은 pool에서 10개를 아무렇게나 고른다. seed 0~4로 반복한다. 코드는 [`active_learning.py`](../code/part03/03-10-other-learning-paradigms/active_learning.py)에 있다.

| label 수 | 10 | 20 | 30 | 40 | 50 | 100 |
|---|---|---|---|---|---|---|
| uncertainty | 0.874 | 0.914 | 0.931 | 0.935 | 0.937 | 0.938 |
| random | 0.874 | 0.888 | 0.924 | 0.924 | 0.932 | 0.937 |
| 차이 | +0.000 | +0.027 | +0.008 | +0.011 | +0.005 | +0.001 |

「차이」 행은 반올림하기 전의 평균끼리 뺀 값이라, 위 두 행의 값끼리 빼면 0.001 어긋날 수 있다.

![label 수에 따른 uncertainty sampling과 random sampling의 test accuracy](../figures/03-10-active-vs-random.svg)

그림: label 수(가로축)에 따른 test accuracy(세로축, 0.86부터)의 다섯 seed 평균. 파란 실선은 uncertainty sampling, 주황 점선은 random sampling, 회색 점선은 pool 1000개 모두에 label을 붙여 학습한 평균 0.939다.

차이는 작았다. 가장 큰 차이는 label 20개에서 평균 0.027이었고, 이때 random sampling 쪽의 standard deviation이 0.051로 컸다. 50개부터는 차이가 0.006 미만이었고, seed마다 어느 쪽이 높은지도 바뀌었다. uncertainty sampling은 label 30~40개에서 1000개 모두를 쓴 0.939에 0.01 안으로 다가갔다. random sampling은 50개에서 그렇게 되었다. 이 데이터는 직선 하나로 가르는 쉬운 문제라 무작위로 고른 수십 개로도 경계를 꽤 잘 찾는다. 고를 여지가 큰 문제에서는 차이가 커질 수 있다.

Lewis와 Gale이 보고한 차이는 훨씬 컸다. AP newswire 기사 제목을 category 10개 각각에 대해 binary classification을 한 실험에서, uncertainty sampling은 같은 효과에 이르는 데 사람이 label을 붙여야 할 학습 데이터를 일부 category에서 최대 500배 줄였다 [@Lewis1994]. 대부분의 경우 random sampling이 학습 예제 10만 개 이상에서야 이른 효과를 uncertainty sampling은 1000개 미만으로 이뤘다 [@Lewis1994]. Lewis와 Gale은 고르는 일이 왜 필요한지를 드문 class로 설명한다. class 구성원이 1000개에 1개뿐이고 500개만 label할 수 있으면, 무작위 sample에는 보통 negative 500개만 있고 positive는 없어 classifier를 학습할 수조차 없다 [@Lewis1994]. 찾을 것이 드물면 무작위로는 label 예산을 거의 다 흔한 class에 쓰게 된다.

### 6.4 함정: 첫 모델과 평가

고르는 모델이 나쁘면 고르는 것도 나쁘다. 첫 classifier가 중요하다. 그것이 없으면 드문 class의 예제를 우연히 만날 때까지 오래 random sampling을 해야 할 수 있다 [@Lewis1994]. Lewis와 Gale의 실험에서도 처음 고른 positive 예제 3개가 category를 잘 대표하지 못하면 첫 classifier가 효과가 없었고, uncertainty sampling이 positive 예제를 더 찾기 시작할 때까지 상당히 늦어졌다 [@Lewis1994]. 이 장의 시연은 class 비율이 반반에 가까워 처음 10개에 두 class가 다 들어 있었지만(class 1이 3~6개), 드문 class를 찾는 문제라면 처음 몇 개를 어떻게 모을지부터 정해야 한다.

active learning으로 고른 데이터를 test set으로 쓰면 안 된다. 고른 예제는 일부러 경계 근처에 몰려 있어, 서비스에서 만날 입력의 distribution을 대표하지 않는다. 그런 데이터로 잰 점수는 실제 성능을 말해 주지 않는다. [3.4장 §1](03-04-data-splits.md#1-셋의-역할)대로 test set은 고르기와 상관없이 무작위로 떼어 두고, 고르기에 쓰는 모델도 그 test set을 보지 않게 한다.

어느 데이터에 얼마의 label 예산을 쓸지 정하는 labeling 계획은 14.4장에서 본다.

## 7. 섞어 쓰기와 고르기

다섯 방법은 함께 쓸 수 있다. active learning은 label을 붙일 예제를 고르고, semi-supervised learning은 남은 label 없는 예제를 쓴다. Ren 등은 label이 모자란 문제를 풀려고 확신이 높은 sample에 pseudo-label을 붙여 label 데이터를 늘리거나, active learning의 loop 안에서 supervised와 semi-supervised 학습을 함께 쓰는 연구를 든다 [@Ren2020]. 불확실한 예제는 사람에게 묻고 확신하는 예제는 모델이 붙이는 분담이다. federated learning에서도 기기의 데이터가 시간에 따라 바뀌면 continual learning의 문제를 함께 안는다.

처음 무엇을 볼지는 모자란 것에서 출발한다.

| 상황 | 먼저 볼 것 |
|---|---|
| label 데이터만으로 이미 성능이 충분하다 | label 없는 데이터를 더해도 얻을 것이 적다. 더하려면 validation set에서 비교한다(§2.4) |
| label이 적고 label 없는 데이터는 많다 | self-training 같은 semi-supervised learning. 틀린 pseudo-label의 비율을 따로 확인한다(§2.4) |
| label을 더 붙일 수 있지만 예산이 적다 | active learning. 찾으려는 class가 드물면 random sampling으로는 그 class를 모으기 어렵다(§6.3) |
| 관련된 task가 여럿이고 입력이 같다 | 공유 layer와 task별 head. 한 task가 나빠지면 negative transfer를 의심한다(§3.3) |
| task나 데이터가 차례로 오고 옛 데이터를 다 둘 수 없다 | joint training을 상한, fine-tuning(§4.3의 A → B)을 하한으로 두고 replay부터 시험한다(§4.5) |
| 데이터를 한곳에 모을 수 없다 | FedAvg. client의 데이터가 non-IID인지, 통신 round가 얼마나 드는지 본다(§5.3) |

> **현업 사례** 제품 사진에서 흠집을 찾는 검사 모델을 만든다고 하자. 사진은 매일 수만 장 쌓이지만 검사원이 label을 붙일 수 있는 양은 적고, 흠집은 드물다. 무작위로 고른 사진에 label을 붙이면 대부분 정상 사진이라 흠집 예제가 거의 모이지 않는다. 먼저 알려진 흠집 사진 몇 장으로 첫 모델을 만들고, 그 모델이 망설이는 사진을 검사원에게 보내는 active learning이 출발점이다. 모델이 매우 확신하는 정상 사진에는 pseudo-label을 붙여 쓸 수 있지만, 틀린 pseudo-label의 비율을 따로 재 본다. 평가용 사진은 고르기와 상관없이 무작위로 떼어 두고 검사원이 모두 label을 붙인다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| semi-supervised learning과 weak supervision | semi-supervised learning은 정답이 일부 예제에만 있고 나머지에는 없는 설정이다. weak supervision(약한 지도)은 정답을 싸지만 잡음이 많은 출처에서 얻는다. 앞은 label이 일부 예제에만 있다는 축이고, 뒤는 label의 질이 낮다는 축이다. pseudo-label은 사람이 아니라 모델의 예측에서 얻어 틀릴 수 있는 정답이라 [3.3장 §6.1](03-03-learning-signals.md#61-덜-깨끗하지만-훨씬-많은-정답) 표에서는 weak supervision의 한 출처로 나온다. self-training은 정답 없는 예제를 그 pseudo-label로 채워 함께 쓰므로 semi-supervised learning이다. 한 방법이 두 축에 함께 걸칠 수 있다. 자세한 비교는 [3.3장 「헷갈리기 쉬운 점」](03-03-learning-signals.md#헷갈리기-쉬운-점)에 있다 |
| self-training과 self-supervised learning | self-training의 정답은 모델 자신의 예측(pseudo-label)이고, 모델이 틀리면 정답도 틀린다. self-supervised learning(자기지도 학습)의 정답은 데이터에서 규칙으로 떼어 낸 것이라 모델의 예측과 상관없다([3.3장 §4](03-03-learning-signals.md#4-self-supervised-learning-데이터에서-정답을-만든다)) |
| continual learning과 online learning | online learning은 쓰는 동안 새 데이터로 모델을 계속 고치는 방식이다. continual learning은 앞서 배운 것을 잊지 않으면서 이어서 배우는 것을 문제로 삼는다. task 단위로 데이터를 받아 여러 번 반복해 학습하는 설정이 흔하다(§4.1) |
| multi-task learning과 여러 loss의 합 | 이 책의 multi-task learning은 공유 parameter로 여러 task를 함께 배우는 것이다. 한 task 안에서 여러 loss를 더하는 경우(예: 검출의 위치 loss와 class loss)는 [4.4장 §5](../part04-deep-learning/04-04-loss-functions.md#5-여러-loss를-더하기)와 [6.5장](../part06-computer-vision/06-05-detection-classic.md#65-한-detector의-loss-합치기)에서 본다. Ruder처럼 둘을 같은 이름으로 넓게 부르는 문헌도 있다(「표준과 관례」) |
| federated learning과 distributed training | federated learning은 데이터를 기기에 둔 채 weight만 모은다. 데이터가 non-IID이고 통신이 비싸다. distributed training은 한 data center 안에서 데이터와 계산을 여러 장치로 나눠 빨리 학습하는 것이다(12.7장) |
| active learning과 reinforcement learning의 exploration | active learning은 어느 예제에 label을 물을지 고르고, 받은 label로 supervised learning을 한다. reinforcement learning(RL, 강화 학습)의 exploration(탐색)은 reward(보상)를 더 얻으려고 해 보지 않은 action(행동)을 시도하는 것이다([3.3장 §5](03-03-learning-signals.md#5-reinforcement-learning-정답-대신-reward)) |
| replay와 joint training | joint training은 모든 task의 데이터를 처음부터 함께 쓴다. replay는 새 task를 배울 때 옛 데이터의 일부만 다시 섞는다. replay의 성능은 joint training이 상한이다(§4.5) |

> **표준과 관례** 이름이 문헌마다 다르다. continual learning은 lifelong learning, sequential learning, incremental learning이라고도 부른다 [@DeLange2021]. Caruana는 multitask learning, Ruder는 Multi-Task Learning이라 쓰고, Ruder는 loss를 둘 이상 함께 줄이면 사실상 multi-task learning이라고 넓게 본다 [@Caruana1997; @Ruder2017]. 이 책은 [용어집](../appendix/glossary.md)의 표기대로 multi-task learning이라 쓰고, 공유 parameter로 여러 task를 함께 배우는 뜻으로만 쓴다. self-training은 self-learning이라고도 한다 [@VanEngelen2020]. federated averaging의 원래 이름은 FederatedAveraging이고 줄여서 FedAvg라 한다 [@McMahan2017].

## 정리

- 다섯 방법은 supervised learning에서 모자란 것 하나를 메운다. label이 일부(semi-supervised), task가 여럿(multi-task), 데이터가 차례로(continual), 데이터가 흩어짐(federated), label 예산이 적음(active)이다.
- semi-supervised learning은 smoothness·low-density·manifold 같은 가정에 기대어 label 없는 데이터를 쓴다. self-training은 모델이 확신하는 예측을 pseudo-label로 더해 다시 학습한다. 시연에서는 label 4개만으로 이미 좋을 때 나아지지 않았고, 두 무리가 겹칠 때는 틀린 pseudo-label이 쌓여 평균이 떨어졌다. 모델의 실수가 정답으로 굳는 confirmation bias를 조심한다.
- multi-task learning의 hard parameter sharing에서 공유 layer는 모든 task의 gradient를 $\lambda_t$로 가중해 더한 방향으로, head는 자기 task의 gradient로만 바뀐다. task가 관련 있을 때 돕고, 관련 없으면 negative transfer로 해칠 수 있다. Whisper에서는 작은 모델에서 negative transfer, 큰 모델에서 positive transfer가 나타났다.
- continual learning에서 같은 weight를 새 task의 loss만으로 고치면 옛 task의 경계가 덮어써진다. 시연에서 joint로는 A·B를 모두 0.9 넘게 맞힌 모델이 A → B에서 A를 0.500으로 잃었고, A 데이터 20개를 replay하자 평균 0.860을 지켰다. 대책은 replay, EWC 같은 regularization, parameter isolation의 세 계열이다.
- federated learning은 데이터를 기기에 두고 weight만 모은다. FedAvg는 client마다 local update를 여러 번 한 뒤 예제 수 $n_k / n$으로 weighted average를 낸다. client 데이터가 non-IID이고 통신이 비싸며, update도 정보를 드러낼 수 있다.
- active learning은 label을 붙일 예제를 고른다. binary classification에서는 확률이 0.5에 가까운 예제를 고르고, class가 여럿이면 margin과 entropy가 다른 예제를 고를 수 있다. 시연에서 random sampling과의 차이는 작았다. Lewis와 Gale의 실험에서는 큰 효과가 보고되었고, 찾을 class가 드물면 고르는 일이 더 필요하다. 고른 데이터로 test set을 만들지 않는다.

## 확인 문제

1. 다음 상황에 이 장의 방법을 하나씩 붙이라. (a) 병원 다섯 곳의 진료 기록으로 모델을 만들고 싶지만 기록을 병원 밖으로 보낼 수 없다. (b) 사진 한 장에서 차종과 색을 함께 예측하는 모델을 하나로 만든다. (c) label 붙은 문장 500개와 label 없는 문장 10만 개가 있다. (d) 의료 영상 판독 전문가가 하루 50장만 label을 붙일 수 있다. (e) 매달 새 제품군이 추가되는데, 옛 제품군의 사진을 모두 보관할 수는 없다.
2. §2.3의 self-training에서 threshold를 0.9에서 0.5로 낮추면 무엇이 달라지나? 시연 결과로 답하라.
3. client 셋의 예제 수가 50, 50, 400이다. FedAvg에서 각 client의 weight에 곱하는 비중은 얼마인가? 세 client의 local weight가 차례로 1, 1, 0인 scalar라면 weighted average와 단순 평균은 각각 얼마인가?
4. active learning으로 고른 예제 500개에 label을 붙였다. 이 500개를 둘로 나눠 반은 학습에, 반은 test set으로 쓰면 무엇이 문제인가?
5. §4.3에서 A → B의 B test accuracy(0.975)가 joint의 B(0.919)보다 높았다. 왜 그런가? 이것을 보고 「차례로 배우는 편이 낫다」고 말할 수 있나?

<details>
<summary>답</summary>

1. (a) federated learning. 기록은 병원에 두고 weight만 모은다. 병원마다 환자층이 다르면 non-IID다. (b) multi-task learning. 공유 layer에 차종 head와 색 head를 단다. (c) semi-supervised learning. 예: label 500개로 학습한 모델로 self-training을 한다. 단 label 500개만으로 이미 좋다면 이득이 없을 수 있으니 validation set에서 비교한다. (d) active learning. 모델이 가장 망설이는 영상부터 전문가에게 보낸다. (e) continual learning. 옛 제품군 사진 일부를 남겨 replay하는 방법부터 시험한다.
2. 확신도 $\max(q, 1 - q)$는 0.5보다 작을 수 없으므로, threshold 0.5면 모든 예측이 통과한다. 그래서 round마다 20개씩 채워 200개 모두가 pseudo-label을 받았다(threshold 0.9에서는 seed마다 135~196개). 확신이 낮은 예측까지 정답이 되니 틀린 pseudo-label이 늘었다. 설정 2의 seed 4는 틀린 것이 32개에서 86개로 늘고 끝의 accuracy가 0.662에서 0.559로 떨어졌다.
3. 전체가 500개이므로 비중은 $50/500 = 0.1$, $0.1$, $400/500 = 0.8$이다. weighted average는 $0.1 \times 1 + 0.1 \times 1 + 0.8 \times 0 = 0.2$, 단순 평균은 $2/3 \approx 0.667$이다. 데이터가 많은 셋째 client 쪽으로 당긴다.
4. 고른 예제는 모델이 망설인 경계 근처에 몰려 있어, 서비스에서 만날 입력의 distribution과 다르다. 그런 test set의 점수는 실제 성능을 말해 주지 않는다. 또 loop 안에서 그 예제들은 label을 받자마자 학습에 쓰였고 다음 예제를 고르는 데도 쓰였으므로, test set이 모델 만들기에 쓰인 셈이다([3.4장 §2](03-04-data-splits.md#2-고르면-점수가-부풀려진다)). test set은 고르기와 상관없이 무작위로 따로 떼어 둔다.
5. A → B는 마지막에 B만 맞추면 되니 경계를 B에 가장 알맞게 두었다. joint는 직선 하나로 A와 B를 함께 맞추느라 양쪽에서 조금씩 양보했다. 대신 A → B는 A를 0.500으로 잃었다. 두 task를 모두 풀어야 한다면 joint가 낫고, 차례로 배우는 편이 낫다고 말할 수 없다. B 하나만 놓고 본 점수가 높은 것은 plasticity를 다 쓰고 stability를 버린 결과다.

</details>

## 더 읽을거리

- [@VanEngelen2020] semi-supervised learning의 가정, self-training을 비롯한 wrapper method, label 없는 데이터가 성능을 떨어뜨릴 수 있는 조건을 정리한 survey
- [@Arazo2019] pseudo-labeling에서 confirmation bias가 생기는 까닭과 이를 줄이는 방법
- [@Sohn2020] 확신도 threshold와 약한·강한 augmentation을 합친 FixMatch의 설계와 실험
- [@Ruder2017] hard·soft parameter sharing, 공유가 왜 효과가 있는지, negative transfer를 개관한다
- [@Caruana1997] 공유 hidden layer로 여러 task를 함께 배우는 multitask learning의 원리를 설명한다
- [@Goodfellow2016] 7.6절과 7.7절. semi-supervised learning과 multitask learning을 regularization의 관점에서 짧게 다룬다
- [@Kirkpatrick2017] catastrophic forgetting의 원인과 EWC
- [@DeLange2021] continual learning 방법의 세 계열과 비교 기준을 정리한 survey
- [@McMahan2017] FedAvg를 제안한 논문. non-IID partition 실험과 parameter 평균이 잘 작동하는 조건을 보인다
- [@Kairouz2019] federated learning의 정의, secure aggregation, differential privacy를 포함한 열린 문제를 정리한 survey
- [@Lewis1994] uncertainty sampling을 제안한 논문. text classification(텍스트 분류) 실험으로 random sampling과의 차이를 보인다
- [@Ren2020] deep learning에서 active learning을 쓸 때의 문제와 방법을 정리한 survey
