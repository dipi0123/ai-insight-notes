# 4.9 learning curve 읽기

> **수준** L3 · **선수** [3.5 overfitting과 generalization](../part03-ml-basics/03-05-overfitting-generalization.md), [4.6 regularization과 normalization](04-06-regularization-normalization.md), [4.7 학습 안정성과 문제 진단](04-07-training-stability.md) · **이 장의 질문** train loss와 dev 지표의 곡선은 어떻게 읽나? dev 지표가 epoch마다 오르내리는 것은 문제인가? 곡선의 모양은 각각 무엇을 뜻하나?

## 한눈에

- learning curve(학습 곡선)는 학습량(step이나 epoch)에 따라 loss(손실)나 evaluation metric(평가 지표)을 그린 곡선이다. train loss와 validation set(검증 세트), 곧 dev set의 지표를 한 그림에 그리고 두 곡선의 관계로 읽는다. 먼저 점 하나가 무엇으로 잰 값인지, smoothing을 했는지 확인한다. smoothing한 곡선은 변화에 늦게 반응한다.
- 같은 합성 task(과제)에서 설정만 바꿔 여섯 모양을 만들었다. train 1,000개에 큰 multilayer perceptron(MLP, 다층 퍼셉트론)을 학습하자 dev loss는 epoch 9~12에 가장 낮았다가 epoch 200에 두 배 넘게 올랐다. 그동안 dev accuracy(정확도)는 떨어지지 않고 0.798에서 0.805로 조금 올랐다. 늘어난 dev loss는 모두 틀린 예측에서 왔고, 맞힌 예측의 loss는 오히려 줄었다. 틀린 예측의 confidence score(신뢰도 점수)는 0.67에서 0.88로 커졌다.
- dropout(드롭아웃)을 쓴 모델은 학습 모드에서 모은 epoch 평균 train loss가 모든 epoch에서 dev loss보다 높았다. 같은 weight(가중치)를 eval 모드로 다시 재면 train loss가 dev loss보다 낮았다. learning rate(학습률)를 처음 0.1배로 줄인 직후에는 train loss와 dev loss가 함께 계단처럼 떨어졌다. 두 번째로 줄였을 때는 거의 바뀌지 않았다.
- dev 지표가 epoch마다 오르내리는 것은 평가의 흔들림일 수 있다. 같은 모델을 dev 200개로 재면 epoch 사이 accuracy 변화의 standard deviation(표준편차)이 0.013이었다. 참 accuracy를 어림한 50,000개에서는 0.0025였고, dev 200개의 standard error(표준 오차)는 0.017이었다.
- 모양 하나가 원인 하나를 가리키지는 않는다. 모양으로 원인 후보를 좁히고 먼저 해 볼 것을 고른다(§4).

## 1. 무엇을 어떻게 그리나

### 1.1 learning curve

[3.5장 §3.3](../part03-ml-basics/03-05-overfitting-generalization.md#33-learning-curve와-멈추는-시점)에서 반복에 따라 train과 test의 지표를 함께 그린 곡선을 learning curve라 불렀다. Goodfellow 등의 그림 7.3도 negative log-likelihood(NLL, 음의 로그 가능도) loss가 epoch에 따라 어떻게 바뀌는지 보여 주는 learning curve다 [@Goodfellow2016]. 문서에 따라 loss curve나 generalization curve(일반화 곡선)라고도 부른다 [@Google2026]. 이름의 차이는 아래 「표준과 관례」에 모았다.

논문도 이런 그림을 싣는다. He 등의 ResNet 논문 그림 4는 ImageNet 학습의 training error(학습 오차)를 가는 곡선으로, validation error를 굵은 곡선으로 함께 그린다 [@He2016]. Goodfellow 등은 learning rate를 시행착오로 고를 수도 있지만 objective function(목적 함수)을 시간의 함수로 그린 learning curve를 보며 고르는 것이 대개 가장 좋다고 쓴다 [@Goodfellow2016]. 같은 책은 이 일이 정해진 이론보다 해 보며 익히는 요령에 가깝고, 이에 관한 지침 대부분은 어느 정도 의심하며 받아들여야 한다고 덧붙인다 [@Goodfellow2016]. Google의 Machine Learning Crash Course(MLCC)도 loss curve는 흔히 해석하기 어렵다고 쓴다 [@Google2026h]. 이 장은 읽는 법을 모양별로 정리한다. train loss와 함께 그리는 곡선은 학습에 쓰지 않은 validation set으로 재고, 이 장은 같은 집합을 [3.4장 §3](../part03-ml-basics/03-04-data-splits.md#3-이름-validation-set과-dev-set)에서 본 다른 이름인 dev set이라고 부른다.

### 1.2 점 하나는 무엇으로 잰 값인가

곡선을 읽기 전에 점 하나가 무엇으로 잰 값인지 확인한다. [4.1장 §6](04-01-batch-step-epoch.md#6-로그-읽기)의 로그 항목 가운데 곡선으로 그리는 것은 다음과 같다.

| 항목 | 무엇으로 잰 값인가 | 읽을 때 |
|---|---|---|
| train loss(epoch 평균) | 그 epoch 동안 step마다 잰 loss의 평균. weight가 바뀌는 중에, 학습 모드로 잰다 | 같은 epoch 끝의 weight로 잰 값보다 높게 나오기 쉽다. dropout이 있으면 켜진 채 잰 값이다(§2.4) |
| train loss(epoch 끝) | epoch 끝의 weight로 train set 전체를 eval 모드에서 다시 잰 값 | dev loss와 같은 조건이다. train set을 한 번 더 도는 계산이 든다 |
| dev loss | epoch 끝의 weight로 dev set을 eval 모드에서 잰 loss | 학습이 줄이는 것과 같은 함수다 |
| dev 지표 | 최종 목표로 삼는 metric. 예: accuracy | loss와 다른 epoch에서 가장 좋을 수 있다(§2.3) |
| learning rate | 그 step이나 epoch에 쓴 learning rate | 곡선의 꺾임이 schedule과 맞는지 본다(§2.5) |
| gradient norm | step마다 잰 gradient(기울기)의 norm(노름) | train loss의 이상을 가를 때 쓴다([4.7장 §6](04-07-training-stability.md#6-local-minimumsaddle-pointplateau)) |

epoch 평균과 epoch 끝 값의 차이는 [4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)에서 보았다. epoch 평균은 epoch 초반의 덜 학습된 weight로 잰 loss까지 섞으므로, 학습이 빨리 진행되는 동안에는 epoch 끝 값보다 크다. eval 모드는 dropout 같은 layer(층)를 평가 때의 동작으로 바꾸는 것이고([4.6장 §2.3](04-06-regularization-normalization.md#23-modeltrain과-modeleval)), gradient 계산은 `torch.no_grad()`로 따로 끈다. 이 장의 그림에서 train loss는 따로 밝히지 않으면 epoch 끝 값이다.

dev 지표는 loss와 따로 그린다. 학습이 줄이는 loss와 최종적으로 신경 쓰는 metric은 다를 수 있다([3.6장 §2](../part03-ml-basics/03-06-evaluation-design.md#2-loss와-metric은-다르다)). §2.3에서 두 곡선이 다른 방향으로 가는 경우를 본다.

### 1.3 가로축과 세로축

가로축은 step이나 epoch다. Google의 용어집은 loss curve의 가로축을 학습 iteration 수로 두고 [@Google2026], Goodfellow 등의 그림 7.3은 epoch을 쓴다 [@Goodfellow2016]. batch(배치) 크기가 다른 두 실행을 나란히 놓을 때 step 수로 그리면, 같은 step까지 본 예제 수가 두 batch 크기의 비만큼 다르다(32와 128이면 4배). 이때는 epoch이나 지금까지 본 예제 수로 그려야 같은 양의 데이터를 본 지점끼리 비교된다. learning rate schedule(학습률 스케줄)을 step마다 바꿨는지 epoch마다 바꿨는지도 가로축과 맞춰 둔다([4.5장 §5.4](04-05-optimizers-learning-rate.md#54-step마다-부르나-epoch마다-부르나)).

loss가 몇 자릿수에 걸쳐 줄면 세로축을 log 눈금으로 그려야 뒤쪽이 보인다. [3.5장 §3.2](../part03-ml-basics/03-05-overfitting-generalization.md#32-실험)의 그림이 그 예다. 일반 눈금에서는 학습 초반의 큰 변화가 세로축을 차지해 뒤쪽의 0.01과 0.001이 모두 바닥에 붙는다. log 눈금에서는 같은 높이 차이가 같은 배율을 뜻한다. 1에서 0.1로 준 것과 0.01에서 0.001로 준 것이 같은 높이로 보이므로, 뒤쪽 변화를 크게 읽지 않도록 눈금을 확인한다.

### 1.4 smoothing은 늦게 반응한다

step마다 잰 loss는 batch마다 흔들린다([4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)). 그래서 곡선을 그릴 때 흔히 moving average(이동 평균)나 exponential moving average(지수 이동 평균)로 smoothing한다. exponential moving average는 새 값 $x$가 올 때마다 평균 $r$을 다음처럼 고친다([4.5장 §3.2](04-05-optimizers-learning-rate.md#32-rmsprop-오래된-gradient를-잊는다)).

$$r \leftarrow \rho r + (1 - \rho)x$$

$\rho$는 0과 1 사이의 수이고, 1에 가까울수록 지난 값의 비중이 크다. 흔들림을 줄이는 대신 변화에 늦게 반응한다. step 200에서 loss가 1.0에서 0.5로 한 번에 떨어지는 값에 씌워 본다.

```python
import torch

loss = torch.cat([torch.full((200,), 1.0), torch.full((300,), 0.5)])   # step 200에서 1.0 → 0.5
for rho in (0.9, 0.99):
    ema, out = loss[0].item(), []
    for v in loss.tolist():
        ema = rho * ema + (1 - rho) * v                   # exponential moving average
        out.append(ema)
    half = next(t for t, v in enumerate(out) if v < 0.75)   # 가운데 값 아래로 처음 내려온 step
    print(rho, [round(out[t], 3) for t in (199, 200, 210, 250, 400)], half - 200)
```

```text
0.9 [1.0, 0.95, 0.657, 0.502, 0.5] 6
0.99 [1.0, 0.995, 0.948, 0.799, 0.566] 68
```

리스트는 step 199, 200, 210, 250, 400의 smoothing한 값이고, 끝의 수는 떨어진 뒤 가운데 값 0.75 아래로 처음 내려오기까지 걸린 step이다. $\rho = 0.9$는 6 step, $\rho = 0.99$는 68 step 늦었다. 떨어진 뒤 $k$번 고치면 smoothing한 값은 $0.5 + 0.5\rho^{k}$이므로, 가운데까지는 $\log 0.5 / \log\rho$번이 걸린다. $\rho = 0.99$이면 68.97번이다. step 200의 값으로 하는 update가 떨어진 뒤 첫 번째 update이므로 69번째 update는 step 268이고, 코드가 출력한 68은 step 200부터 센 차이다. $\rho = 0.99$의 곡선은 step 400에도 0.566으로, 이미 0.5가 된 loss를 아직 따라잡지 못했다. 직전 $w$ step을 같은 비중으로 평균하는 moving average라면 떨어진 뒤 $w$ step이 지나야 새 값만 남는다.

그래서 smoothing한 곡선에서 꺾인 지점은 실제로 바뀐 지점보다 뒤에 보이고, 짧게 튄 값은 낮게 보인다. 모양이 바뀐 시점을 정확히 봐야 할 때는 원래 값을 옅게 함께 그리거나 원래 값으로 확인한다. smoothing의 강도는 step 수가 아니라 예제 수로 생각한다는 것은 [4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)에서 보았다.

> **핵심** 곡선을 읽기 전에 점 하나가 무엇인지 확인한다. train loss가 epoch 평균인지 epoch 끝에 eval 모드로 다시 잰 값인지, 가로축이 step인지 epoch인지, smoothing을 했는지다. smoothing한 곡선은 변화를 늦게, 작게 보여 준다.

## 2. 모양별로 읽기

같은 task에서 설정만 바꿔 대표적인 모양을 만든다. 입력은 standard normal distribution(표준 정규 분포)에서 뽑은 20차원 vector(벡터)이고 class(클래스)는 5개다. 정답은 무작위 weight로 고정해 둔 작은 rectified linear unit(ReLU) network(20-16-5)가 낸 점수 가운데 가장 큰 class로 정한다. 정답을 뒤집는 noise(잡음)는 없다. dev set 5,000개는 모든 설정이 같다. 학습은 batch 크기 50, loss는 cross-entropy(교차 엔트로피)이고, seed(시드) 0~4가 초기값·shuffle 순서·dropout mask(마스크)를 정한다. 데이터는 seed와 상관없이 고정이다. 설정은 실행 전에 정해 두었다.

| 설정 | train 예제 | 모델 | optimizer(옵티마이저)와 learning rate | epoch | 모양 |
|---|---|---|---|---|---|
| A | 16,000 | MLP 20-64-64-5 | Adam, 0.001 | 30 | 함께 내려감 |
| B | 1,000 | MLP 20-256-256-5 | Adam, 0.001 | 200 | 벌어짐, dev loss↑·dev accuracy↑ |
| C | 16,000 | MLP 20-256-256-5, hidden layer(은닉층)마다 dropout 0.5 | Adam, 0.001 | 30 | dev가 train보다 낮음 |
| D | 16,000 | MLP 20-64-64-5 | stochastic gradient descent(SGD, 확률적 경사 하강법), 0.05, momentum(모멘텀) 0.9, epoch 20·40 뒤 0.1배 | 60 | 계단 |
| E | 16,000 | MLP 20-64-64-5 | SGD, 0.25, momentum 0.9 | 30 | train loss가 올라 높게 남음 |
| F | 16,000 | linear model(선형 모델) 20-5 | Adam, 0.001 | 30 | 둘 다 높게 평평 |

MLP의 hidden layer는 ReLU를 쓴다. SGD·momentum·Adam은 [4.5장](04-05-optimizers-learning-rate.md)에서 보았다. D의 learning rate는 `MultiStepLR`로 epoch 20과 40을 마친 뒤 0.1배씩 줄인다.

![같은 task에서 설정을 바꿔 만든 learning curve의 여섯 모양](../figures/04-09-shapes.svg)

그림: ①은 설정 A, ②와 ③은 설정 B, ④는 C, ⑤는 D, ⑥은 E와 F이고 모두 seed 0이다. 가로축은 epoch, 세로축은 loss(③만 dev accuracy)이고 패널마다 범위가 다르다. 파랑은 train loss, 주황은 dev loss다. ②의 주황 점은 dev loss가 가장 낮은 epoch이고, ③의 세로 점선은 같은 epoch, 초록 점은 dev accuracy가 가장 높은 epoch이다. ③의 세로축은 0.76~0.82라, 그보다 낮은 처음 몇 epoch의 값은 아래 끝에 붙여 그렸다. ④의 파란 실선은 학습 모드에서 모은 epoch 평균, 파란 점선은 epoch 끝에 eval 모드로 다시 잰 train loss다. ⑤의 세로 점선은 learning rate를 0.1배로 줄인 곳이다. ⑥은 train loss만 그렸다. 빨강은 E, 보라는 F이고, 회색 점선은 §2.6에서 계산하는 기준값 1.3728이다.

실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32다. 여섯 설정을 다섯 seed로 돌리는 데 1분 36초가 걸렸고, 새 프로세스로 두 번 돌려 출력이 같았다. 아래의 수는 따로 밝히지 않으면 seed 0~4의 평균 ± standard deviation(seed 수 − 1로 나눔)이다. 코드는 [`book/code/part04/04-09-learning-curves/`](../code/part04/04-09-learning-curves/README.md)에 있다.

### 2.1 함께 내려간다

설정 A는 train 16,000개로 작은 MLP를 학습한다. 30 epoch 뒤 train loss는 $0.052 \pm 0.008$, dev loss는 $0.130 \pm 0.011$, dev accuracy는 $0.948 \pm 0.004$였다. dev loss가 가장 낮은 epoch은 다섯 seed에서 26~30이었다. 기록한 30 epoch 동안 dev loss가 대체로 계속 내려갔다는 뜻이다. MLCC는 잘 맞는 모델이면 training loss와 validation loss의 두 곡선이 비슷한 모양을 보인다고 쓴다 [@Google2026h].

dev loss가 train loss보다 높은 것 자체는 이상이 아니다. parameter(파라미터)를 train set으로 골랐으니 train set의 점수가 더 좋게 나오기 쉽다([3.5장 §1](../part03-ml-basics/03-05-overfitting-generalization.md#1-generalization-새-데이터에서의-성능)). 읽을 것은 두 곡선이 함께 내려가는지, 차이가 커지는지다. 끝에서도 dev loss가 내려가고 있으면 더 오래 학습해 볼 여지가 있다.

### 2.2 벌어진다

설정 B는 train을 1,000개로 줄이고 모델을 키웠다. train loss는 epoch 200에 $7.0 \times 10^{-5}$까지 내려갔다. dev loss는 epoch 9~12에 $0.517 \pm 0.007$로 가장 낮았다가 epoch 200에 $1.118 \pm 0.031$이 되었다. 가장 낮을 때의 2.16배다. 그림 ②의 모양이다.

[3.5장 §3](../part03-ml-basics/03-05-overfitting-generalization.md#3-학습이-진행될수록-벌어지는-차이)에서 parameter가 예제보다 많은 linear model로 본 overfitting(과적합)이 neural network(신경망)에서도 나왔다. Goodfellow 등은 overfitting할 만큼 representational capacity(표현 용량)가 큰 모델을 학습하면 training error는 시간에 따라 꾸준히 줄지만 validation set error는 다시 오르는 것을 흔히 보며, 이 현상이 꾸준히 나타난다고 쓴다 [@Goodfellow2016].

Goodfellow 등은 validation set error가 가장 낮았던 시점의 parameter로 돌아가면 validation set error가 더 나은 모델을 얻을 수 있다고 쓴다 [@Goodfellow2016]. 그 시점을 골라 학습을 멈추는 early stopping(조기 종료)은 [4.10장 §3](04-10-checkpoints-selection.md#3-early-stopping)에서 본다.

dev가 나빠졌다가 더 오래 학습하면 다시 좋아지는 경우도 보고되었다 [@Nakkiran2019]. 그 조건은 [3.5장 §6](../part03-ml-basics/03-05-overfitting-generalization.md#6-심화-큰-neural-network는-왜-일반화하나)에서 보았다. 설정 B의 seed 0에서는 dev loss가 epoch 200에 가장 높았다.

### 2.3 dev loss는 오르는데 dev accuracy는 오른다

같은 설정 B의 dev accuracy가 그림 ③이다. dev loss가 가장 낮은 epoch의 dev accuracy는 $0.798 \pm 0.004$였고, epoch 200에는 $0.805 \pm 0.003$이었다. 다섯 seed 모두 epoch 200의 accuracy가 dev loss가 가장 낮은 epoch보다 높았다. dev accuracy가 가장 높은 epoch은 다섯 seed에서 16, 17, 21, 91, 101로 흩어졌다. dev loss가 두 배 넘게 오르는 동안 dev accuracy는 떨어지지 않은 것이다.

두 지표는 다른 것을 센다. cross-entropy loss는 정답 class에 준 확률의 $-\log$, 곧 NLL을 예제마다 평균한다([4.4장 §4.1](04-04-loss-functions.md#41-cross-entropy는-nat로-잰다)). accuracy는 가장 큰 확률을 준 class가 정답인지만 센다. 그래서 틀린 예측이 더 확신에 차 틀리면 accuracy는 그대로인데 loss는 커진다. dev loss를 맞힌 예측과 틀린 예측의 몫으로 나눠 본다. 설정 B의 seed 0을 그대로 다시 돌린다.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

g = torch.Generator().manual_seed(1234)                 # 정답을 정하는 고정 network와 데이터
W1, W2 = torch.randn(16, 20, generator=g) / 20 ** 0.5, torch.randn(5, 16, generator=g) * 0.75
Xd, X = torch.randn(5000, 20, generator=g), torch.randn(1000, 20, generator=g)   # dev, train
yd, y = [(torch.relu(A @ W1.T) @ W2.T).argmax(1) for A in (Xd, X)]               # class 5개
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 5))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loader = DataLoader(TensorDataset(X, y), batch_size=50, shuffle=True, generator=torch.Generator().manual_seed(0))
for epoch in range(1, 201):
    for xb, yb in loader:
        opt.zero_grad()
        nn.functional.cross_entropy(model(xb), yb).backward()
        opt.step()
    if epoch in (10, 50, 200):
        nll, wrong = nn.functional.cross_entropy(Z := model(Xd).detach(), yd, reduction="none"), Z.argmax(1) != yd
        print(epoch, f"dev loss {nll.mean():.3f} acc {1 - wrong.float().mean():.4f} | 틀린 {wrong.sum()}개 NLL 평균 {nll[wrong].mean():.2f}, loss의 {nll[wrong].sum() / nll.sum():.1%}")
```

```text
10 dev loss 0.554 acc 0.7886 | 틀린 1057개 NLL 평균 2.02, loss의 77.0%
50 dev loss 0.782 acc 0.8078 | 틀린 961개 NLL 평균 3.84, loss의 94.3%
200 dev loss 1.109 acc 0.8064 | 틀린 968개 NLL 평균 5.58, loss의 97.4%
```

`reduction="none"`은 batch 평균을 내지 않고 예제마다의 loss를 돌려준다([4.4장 §4.3](04-04-loss-functions.md#43-reduction-무엇으로-나누나)). epoch 10에서 200으로 가는 동안 틀린 예측은 1,057개에서 968개로 89개 줄어 accuracy가 0.0178 올랐다. 그런데 틀린 예측 하나의 NLL 평균은 2.02에서 5.58로 커졌고, dev loss에서 틀린 예측이 차지하는 몫은 77.0%에서 97.4%가 되었다. 확률 여러 개의 $-\log$ 평균이 $a$이면, 확률들을 모두 곱해 개수만큼 거듭제곱근을 씌운 geometric mean(기하평균)은 $e^{-a}$다. $\log$의 평균이 곱의 $\log$를 개수로 나눈 값이기 때문이다. 그러니 NLL 평균 5.58은 틀린 예측들이 정답 class에 준 확률의 geometric mean이 $e^{-5.58} \approx 0.004$라는 뜻이다. epoch 10에는 $e^{-2.02} \approx 0.13$이었다.

다섯 seed로 보아도 같다. epoch 200에 dev loss에서 틀린 예측이 차지하는 몫은 $0.976 \pm 0.002$였다. 틀린 예측에서 모델이 고른 class의 확률, 곧 confidence score의 평균은 dev loss가 가장 낮은 epoch의 $0.666 \pm 0.015$에서 epoch 200의 $0.883 \pm 0.005$로 커졌다. 맞힌 예측의 NLL 평균은 같은 동안 $0.153 \pm 0.012$에서 $0.033 \pm 0.002$로 줄었다. 모델이 맞힌 예측에도 틀린 예측에도 더 확신하게 되었고, 틀린 쪽의 loss 증가가 맞힌 쪽의 감소보다 컸다. epoch 200에 confidence의 평균은 맞힌 예측에서 $0.972 \pm 0.002$, 모든 예측에서 $0.955 \pm 0.002$로 dev accuracy 0.805보다 높았다. 모델이 낸 confidence가 평균적으로 실제 정답률보다 높으니 [2.3장 §9.2](../part02-math-and-tools/02-03-probability-statistics.md#92-calibration-09라고-하면-90-맞나)의 과신이다.

Guo 등도 같은 현상을 보고한다. 모델이 training sample을 (거의) 모두 맞힌 뒤에도 예측의 confidence를 키워 NLL을 더 줄일 수 있고, capacity가 커지면 training NLL이 낮아져 평균적으로 더 과신하게 된다 [@Guo2017]. 저자들은 neural network가 0-1 loss(0-1 손실)에는 overfit하지 않으면서 NLL에는 overfit할 수 있다고 설명한다 [@Guo2017]. CIFAR-100으로 학습한 110층 ResNet에서는 NLL이 overfit하는 구간에 test error(일반화 오차)가 29%에서 27%로 떨어졌다 [@Guo2017]. 저자들은 capacity가 큰 모델도 overfitting에서 반드시 자유로운 것은 아니며, 그 overfitting이 classification(분류) error보다 확률의 오차로 드러난다고 쓴다 [@Guo2017].

이 모양에서 읽을 것은 둘이다. 첫째, dev loss만 보면 epoch 9~12에 멈추라고 하고 dev accuracy만 보면 그 뒤까지 가라고 한다. 어느 지표로 checkpoint(체크포인트)를 고르는지는 [4.10장 §2](04-10-checkpoints-selection.md#2-best-checkpoint의-지표)에서 본다. 둘째, accuracy가 유지되어도 확률은 망가지고 있다. 모델의 확률을 그대로 쓸 계획이면 [2.3장 §9.3](../part02-math-and-tools/02-03-probability-statistics.md#93-calibration을-재는-법)의 방법으로 calibration(보정)을 따로 잰다.

> **핵심** dev loss가 오르는데 dev accuracy는 유지되거나 오를 수 있다. 늘어난 loss는 틀린 예측이 정답 class에 주는 확률이 0에 가까워지는 데서 온다. loss와 metric은 서로 다른 epoch를 가장 좋다고 가리킬 수 있다.

### 2.4 dev가 train보다 낮다

설정 C는 train 16,000개로 큰 MLP를 학습하되 hidden layer마다 dropout 0.5를 둔다. 학습 모드에서 모은 epoch 평균 train loss는 다섯 seed 모두 30 epoch 내내 dev loss보다 높았다. epoch 30에 epoch 평균 train loss는 $0.273 \pm 0.004$, dev loss는 $0.217 \pm 0.004$였다. 같은 weight로 train set을 eval 모드에서 다시 재면 $0.155 \pm 0.005$로, 이번에는 모든 epoch에서 dev loss보다 낮았다. 그림 ④의 세 곡선이다.

까닭은 두 값이 다른 network로 잰 것이라는 데 있다. PyTorch의 `nn.Dropout`은 학습 중에는 원소 일부를 확률 $p$로 0으로 만들고 evaluation 중에는 입력을 그대로 내보낸다 [@PyTorch2026g]. Srivastava 등도 test 때는 dropout 없는 network 하나를 사용한다고 밝힌다 [@Srivastava2014]. 학습 모드의 train loss는 neuron(뉴런)을 확률 0.5로 끈 network들의 loss이고, dev loss는 모든 neuron을 켠 network의 loss다([4.6장 §2](04-06-regularization-normalization.md#2-dropout)). data augmentation(데이터 증강)도 train set에만 걸므로([4.6장 §3.2](04-06-regularization-normalization.md#32-train-set에만-건다)) 같은 차이를 만들 수 있다.

epoch 평균도 한몫한다. dropout이 없는 설정 A에서도 epoch 평균 train loss가 dev loss보다 높은 epoch이 처음 3~4개 있었다. epoch 1에는 epoch 평균 train loss가 $0.838 \pm 0.014$, epoch 끝 train loss가 $0.507 \pm 0.016$, dev loss가 $0.508 \pm 0.015$였다. 학습이 빨리 진행되는 동안에는 epoch 평균이 늦게 따라온다(§1.2). 설정 A에서는 이것만으로 처음 몇 epoch 동안 dev가 train보다 낮았고, 설정 C에서는 dropout까지 겹쳐 끝까지 그랬다.

그러니 dev가 train보다 낮으면 먼저 같은 조건으로 잰 값끼리 비교한다. train set을 eval 모드로 다시 재어 dev보다 낮으면, 학습 모드의 측정이 만든 차이다. eval 모드로 재도 dev가 낮다면 dev set이 train set과 다른 distribution(분포)에서 왔거나 너무 작아 우연히 쉬운 예제가 많이 든 것은 아닌지 본다(§3).

### 2.5 learning rate를 줄인 뒤 계단

설정 D는 momentum SGD를 learning rate 0.05로 시작해 epoch 20과 40을 마친 뒤 0.1배씩 줄인다. epoch 20까지 train loss와 dev loss는 epoch마다 크게 오르내렸다. seed 0에서 epoch 11~20의 dev loss는 0.206~0.295 사이를 오갔다. learning rate가 0.005가 된 첫 epoch에 두 곡선이 함께 떨어졌다.

| epoch | learning rate | train loss | dev loss | dev accuracy |
|---|---|---|---|---|
| 20 | 0.05 | 0.1514 ± 0.0237 | 0.2697 ± 0.0162 | 0.9104 ± 0.0036 |
| 21 | 0.005 | 0.0589 ± 0.0017 | 0.1665 ± 0.0134 | 0.9389 ± 0.0041 |
| 40 | 0.005 | 0.0105 ± 0.0010 | 0.1564 ± 0.0124 | 0.9540 ± 0.0033 |
| 41 | 0.0005 | 0.0097 ± 0.0005 | 0.1556 ± 0.0124 | 0.9538 ± 0.0026 |
| 60 | 0.0005 | 0.0086 ± 0.0004 | 0.1572 ± 0.0123 | 0.9544 ± 0.0032 |

표의 learning rate는 그 epoch에 쓴 값이다. 첫 번째로 줄인 뒤 한 epoch 만에 train loss는 0.39배, dev loss는 0.62배가 되었다. 두 번째로 줄였을 때는 거의 바뀌지 않았다. dev loss가 가장 낮은 epoch은 seed마다 25~32였고, 그 뒤로는 조금씩 올랐다.

[4.5장 §5.1](04-05-optimizers-learning-rate.md#51-줄이면-바닥에-머문다)에서 learning rate를 고정하면 parameter가 바닥 근처에서 batch마다 다른 방향으로 계속 움직였다. 줄이면 그 움직임이 작아져 더 낮은 곳에 머문다. epoch 20까지의 흔들림과 epoch 21의 계단은 그 두 상태다. Guo 등의 그림 3에서도 learning rate를 낮춘 epoch 250에 test error와 NLL이 곧바로 떨어진다 [@Guo2017]. 다만 남은 학습 동안 NLL은 overfit한다 [@Guo2017]. 이 그림은 CIFAR-100으로 학습한 110층 ResNet이고 learning rate를 epoch 250과 375에 10배씩 줄였다.

이 모양은 버그가 아니라 schedule이 낸 결과다. 계단이 나온 epoch이 learning rate를 바꾼 epoch과 맞는지 확인하고, 그 뒤 dev loss가 다시 오르는지 본다. 줄이는 시점은 미리 정할 수도 있고 곡선을 보고 정할 수도 있다. He 등의 ImageNet 학습은 learning rate를 0.1에서 시작해 error가 더 줄지 않고 정체하면 10으로 나눴다 [@He2016]. validation error가 정체할 때마다 줄이는 방식도 [4.5장 §5.2](04-05-optimizers-learning-rate.md#52-step-decay와-cosine)에서 보았다. PyTorch의 `ReduceLROnPlateau`는 지정한 metric의 개선이 멈추면 learning rate를 줄이는 scheduler이고, 문서는 학습이 정체되면 learning rate를 2~10배 줄이는 것으로 모델이 흔히 이득을 본다고 쓴다 [@PyTorch2026i]. 기본값은 `mode='min'`, `factor=0.1`, `patience=10`이고, `patience` epoch 동안 개선이 없으면 learning rate에 `factor`를 곱한다 [@PyTorch2026i]. 문서의 예제는 `validate()`로 잰 값을 `step()`에 넘긴다 [@PyTorch2026i]. 정체를 보고 learning rate를 줄이는 결정을 scheduler가 대신하는 셈이다.

### 2.6 train loss가 높게 남는다

train loss만으로 보이는 이상은 [4.7장](04-07-training-stability.md)이 다룬다. 이 절은 두 곡선의 관계로 무엇을 덧붙여 읽을 수 있는지만 본다.

설정 E는 D와 같은 모델을 learning rate 0.25의 momentum SGD로 학습한다. train loss는 epoch 1에 $0.739 \pm 0.111$이었다가 오히려 올라 epoch 30에 $1.386 \pm 0.018$이 되었다. train set의 class 비율로 계산한 entropy(엔트로피)는 1.3728이다. 30 epoch 뒤 다섯 seed 모두 dev 예제 5,000개 가운데 4,999개 이상을 train에서 가장 흔한 class로 예측했고, dev accuracy는 dev에서 그 class가 차지하는 비율 0.472와 같거나 거의 같았다. [4.7장 §7](04-07-training-stability.md#7-진단-순서)의 2단계에서 본 대로, loss가 이 entropy 근처에 머물면 입력을 쓰지 않고 class 비율만 배운 모델보다 나을 것이 없다. [4.5장 §5.1](04-05-optimizers-learning-rate.md#51-줄이면-바닥에-머문다)에서 처음 learning rate가 너무 크면 learning curve가 격렬하게 진동한다는 Goodfellow 등의 서술을 보았다. E는 그처럼 계속 진동하기보다, seed 0에서 train loss가 epoch 12까지 오르내리며 오른 뒤 epoch 13부터 1.37~1.42에 머물렀다. 이 실행 안에서 무엇이 망가졌는지는 재지 않았다. 원인을 가르는 법은 [4.7장 §2](04-07-training-stability.md#2-learning-rate와-발산)에 있다.

설정 F는 linear model이다. 30 epoch 뒤 train loss는 $0.6088 \pm 0.0001$, dev loss는 $0.5958 \pm 0.0003$, dev accuracy는 $0.7666 \pm 0.0005$였다. 두 곡선이 함께 높은 값에서 평평해지고 차이가 작다. dropout도 없고 epoch 끝 값끼리 비교했는데 train loss가 dev loss보다 0.013 높다. 이 차이는 두 데이터의 예제가 달라서 생기는 흔들림과 비슷한 크기다. 평균 하나의 standard error는 [2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)대로 예제마다의 standard deviation을 예제 수의 제곱근으로 나눈 값이다. 두 평균은 서로 다른 예제로 잰 것이라 independent(독립)하다고 보면, 차이의 variance(분산)는 두 평균의 variance를 더한 값이다([2.3장 §4.3](../part02-math-and-tools/02-03-probability-statistics.md#43-variance의-두-규칙)). 예제마다 잰 loss의 standard deviation을 train에서 $s_t$, dev에서 $s_d$라 하면 차이의 standard error는 다음과 같다.

$$\sqrt{\frac{s_t^2}{16000} + \frac{s_d^2}{5000}} \approx 0.013$$

따로 뽑은 50,000개로 재면 loss는 약 0.607로 train과 dev 사이에 온다. train과 dev의 차이가 거의 없는 모델에서는 이런 표본 차이만으로 순서가 뒤집힐 수 있다. [3.5장 §2.1](../part03-ml-basics/03-05-overfitting-generalization.md#21-두-가지-실패)의 underfitting(과소적합)이다. 같은 데이터에서 MLP를 쓴 설정 A는 train loss 0.052, dev loss 0.130까지 내려갔으니, 이 task에서 F에게 모자란 것은 capacity다. Goodfellow 등은 training set(학습 세트) error가 목표보다 높으면 capacity를 늘릴 수밖에 없고, regularization(규제)을 쓰지 않고 optimization(최적화) 알고리즘이 바르게 동작한다고 확신하면 layer나 hidden unit을 더한다고 쓴다 [@Goodfellow2016].

E와 F는 둘 다 train loss가 높게 끝났다. 곡선이 올랐는지 줄다가 멈췄는지가 다르다. 끝 값 하나가 아니라 곡선 전체를 보는 까닭이다.

## 3. dev 지표의 오르내림

### 3.1 dev set 하나로 잰 점수도 흔들린다

dev accuracy는 dev 예제마다 맞히면 1, 틀리면 0인 값의 평균이다. [3.6장 §8.1](../part03-ml-basics/03-06-evaluation-design.md#81-점수-하나의-흔들림)에서 본 대로 이런 평균은 dev set을 새로 뽑을 때마다 달라지고, accuracy $p$를 예제 $m$개로 잰 값의 standard error는 다음과 같다.

$$\mathrm{SE} = \sqrt{\frac{p(1-p)}{m}}$$

참 accuracy가 0.9인 모델을 dev 200개와 2,000개로 각각 1,000번 잰다고 보고 시뮬레이션한다.

```python
import torch

torch.manual_seed(0)
p = 0.9                                                  # 참 accuracy가 0.9인 모델
for m in (200, 2000):
    acc = torch.bernoulli(torch.full((1000, m), p)).mean(1)   # dev set m개를 1000번 새로 뽑아 잰 accuracy
    se = (p * (1 - p) / m) ** 0.5
    print(m, f"standard deviation {acc.std():.4f}, SE {se:.4f}, 범위 {acc.min():.3f}~{acc.max():.3f}")
```

```text
200 standard deviation 0.0211, SE 0.0212, 범위 0.840~0.960
2000 standard deviation 0.0066, SE 0.0067, 범위 0.881~0.922
```

`torch.bernoulli`는 원소마다 확률 $p$로 1을 뽑는다. 1,000번 잰 accuracy의 standard deviation은 standard error 식과 거의 같았다. 같은 모델이라도 dev 200개로 재면 0.84가 나오기도 0.96이 나오기도 했다. 2,000개면 범위가 0.881~0.922로 좁다. 예제 수를 10배로 늘리면 흔들림은 $\sqrt{10} \approx 3.2$배 줄어든다.

### 3.2 학습의 흔들림과 평가의 흔들림

학습 중에는 dev set을 바꾸지 않고 같은 dev set으로 epoch마다 잰다. 그래도 accuracy는 오르내린다. 모델이 바뀌어서일 수도 있고, 모델이 조금 바뀌어도 작은 dev set에서는 점수가 크게 움직여서일 수도 있다. 둘을 가르려고 설정 A의 학습(seed 0~4)을 epoch마다 세 데이터로 쟀다. dev 200개, dev 2,000개, 그리고 참 accuracy를 어림하려고 따로 뽑은 50,000개(아래 reference)다. dev 두 개는 seed마다 새로 뽑았다. 아래 수는 학습 초반의 큰 변화를 뺀 epoch 11~30에서 잰 것이다.

| 데이터 | epoch 사이 변화의 standard deviation | reference와의 RMS 차이 | standard error |
|---|---|---|---|
| dev 200개 | $0.0134 \pm 0.0014$ | $0.0141 \pm 0.0045$ | $0.0172 \pm 0.0007$ |
| dev 2,000개 | $0.0049 \pm 0.0006$ | $0.0072 \pm 0.0034$ | $0.0054 \pm 0.0002$ |
| reference 50,000개 | $0.0025 \pm 0.0005$ | — | — |

epoch 사이 변화는 이웃한 두 epoch의 accuracy 차이다. root mean square(RMS, 제곱평균제곱근) 차이는 같은 epoch에서 dev와 reference의 accuracy 차이를 제곱해 평균한 뒤 제곱근을 씌운 값이다. standard error는 seed마다 reference accuracy의 epoch 11~30 평균을 $p$로 넣어 계산했다.

![dev set 크기에 따른 epoch별 accuracy의 흔들림](../figures/04-09-dev-noise.svg)

그림: 설정 A의 seed 0을 epoch마다 세 데이터로 잰 accuracy다. 주황 띠는 reference accuracy에서 dev 200개의 standard error의 1.96배를 더하고 뺀 범위다. 세로축은 0.86~0.98이고, 그보다 낮은 첫 epoch들의 값은 아래 끝에 붙여 그렸다.

reference의 accuracy도 epoch 사이에 0.0025쯤 움직였다. learning rate를 고정한 학습에서 모델이 실제로 바뀐 양에 가깝다. 같은 모델을 dev 200개로 재면 epoch 사이 변화가 그 5.4배인 0.0134였고, seed마다 한 번에 0.025~0.030까지 움직인 epoch이 있었다. 예제 하나가 accuracy를 1/200 = 0.005 바꾸므로, 몇 개의 예측만 바뀌어도 점수가 크게 움직인다. dev 2,000개에서는 변화가 0.0049로 reference의 약 2배였다. dev 200개의 epoch 사이 변화 0.0134는 standard error 0.0172와 비슷한 크기다. 그래서 곡선에 찍힌 값만 보고 읽을 때는 standard error를 첫 잣대로 쓴다. 그림에서도 dev 200개의 곡선은 대부분 주황 띠 안에서 움직인다. 띠 안의 오르내림만으로는 모델이 좋아졌는지 나빠졌는지 말할 수 없다. 표의 RMS 차이는 dev set의 점수가 참 accuracy에서 벗어난 정도다. 같은 dev set이면 이 벗어남의 일부는 epoch마다 그대로 남으므로, 두 epoch의 차이에서는 지워진다.

같은 dev set에서 두 epoch을 비교하는 일은 [3.6장 §8.3](../part03-ml-basics/03-06-evaluation-design.md#83-두-모델의-차이)에서 같은 데이터로 잰 두 모델을 비교한 것과 같다. 두 epoch이 둘 다 맞히거나 둘 다 틀린 예제는 차이에 보태지 않고, 다르게 답한 예제가 $k$개이면 차이가 작을 때 차이의 standard error는 대략 $\sqrt{k}/m$이다. 예제마다의 예측을 epoch마다 남겨 두면 이 값으로 두 epoch을 더 정확하게 비교할 수 있다.

학습의 흔들림은 seed 사이에서도 보인다. epoch 30의 reference accuracy는 다섯 seed에서 $0.945 \pm 0.005$였다. seed만 바꿔도 dev 2,000개의 standard error만큼 다르다는 뜻이다. 여러 seed로 두 설정을 비교하는 법은 12.2장에서 본다.

dev set을 키우면 흔들림이 줄지만 평가에 시간이 든다. Goodfellow 등은 주기적으로 validation set을 평가하는 비용을 training set보다 작은 validation set을 쓰거나 덜 자주 평가해서 줄일 수 있고, 그 대가로 가장 좋은 학습 시간을 더 낮은 해상도로 어림하게 된다고 쓴다 [@Goodfellow2016].

### 3.3 그래서 어떻게 읽나

dev 지표가 epoch마다 오르내리면 먼저 그 폭을 standard error와 비교한다. dev 200개로 잰 accuracy가 0.93에서 0.95가 되었다면, 그 차이 0.02는 standard error 0.017과 비슷한 크기다. 이것만으로는 좋아졌다고 말하기 어렵다. 다음으로 한 epoch이 아니라 여러 epoch의 추세를 본다. 흔들림이 standard error보다 훨씬 크거나 한쪽으로 계속 움직이면 모델이 실제로 바뀌고 있을 가능성이 크다. dev 지표로 checkpoint를 고르거나 학습을 멈출 계획이면 dev set을 그 결정에 충분할 만큼 크게 둔다.

> **핵심** 작은 dev set에서 epoch마다 점수가 오르내리는 것은 대부분 평가의 흔들림일 수 있다. 오르내림의 폭을 standard error와 비교하고, 한 epoch의 값이 아니라 추세로 읽는다.

## 4. 모양에서 행동으로

지금까지 본 모양을 원인 후보와 먼저 해 볼 것으로 정리한다. 모양과 원인 후보를 잇는 방식은 이 장이 고른 정리다. 한 모양에 원인이 여럿일 수 있고, 한 실행에 여러 모양이 겹칠 수 있다.

| 모양 | 원인 후보 | 먼저 해 볼 것 |
|---|---|---|
| train과 dev가 함께 높게 평평하고 차이가 작다(F) | capacity가 모자람. learning rate가 너무 작음. 구현 버그. 데이터의 품질 | [4.7장 §7](04-07-training-stability.md#7-진단-순서)의 순서로 버그를 먼저 배제한다. 모델을 키운다. learning rate를 바꿔 본다 |
| train은 내려가고 dev는 바닥을 찍고 오른다(B) | 데이터에 비해 capacity가 큼 | 데이터를 더 모은다. regularization을 더한다([4.6장](04-06-regularization-normalization.md)). 모델을 줄인다. dev가 가장 좋은 곳에서 멈춘다([4.10장 §3](04-10-checkpoints-selection.md#3-early-stopping)). train과 dev가 같은 distribution인지 본다 |
| dev loss는 오르는데 dev 지표는 유지되거나 오른다(B) | 틀린 예측의 과신 | 무엇으로 checkpoint를 고를지 정한다([4.10장 §2](04-10-checkpoints-selection.md#2-best-checkpoint의-지표)). 확률을 쓸 계획이면 calibration을 잰다 |
| dev가 train보다 낮다(C, F) | train 쪽을 dropout·augmentation을 켠 채 쟀음. epoch 평균. dev set이 작거나 distribution이 다름. train과 dev의 차이가 거의 없는 모델에서 두 데이터의 표본 차이 | train을 eval 모드로 다시 잰다. dev set의 크기와 출처를 본다 |
| learning rate를 줄인 직후 둘 다 떨어진다(D) | schedule의 효과 | 계단이 schedule과 맞는지 본다. 그 뒤 dev loss가 다시 오르는지 본다 |
| dev 지표만 epoch마다 오르내린다(§3) | 평가의 흔들림 | standard error와 비교한다. 여러 epoch의 추세를 본다. dev set을 키운다 |
| train loss가 커지거나 튀거나 높은 값에서 멈춘다(E) | [4.7장 §1](04-07-training-stability.md#1-증상으로-나누기)의 표 | [4.7장](04-07-training-stability.md) |

표의 몇 칸은 출처가 받친다. Goodfellow 등은 training set 성능이 나쁘면 학습 알고리즘이 이미 있는 training data를 쓰지 못하는 것이므로 데이터를 더 모을 까닭이 없고, layer나 hidden unit을 늘려 모델을 키우거나 learning rate 같은 학습 알고리즘을 조정해 보라고 쓴다 [@Goodfellow2016]. 큰 모델과 잘 조정한 optimization 알고리즘으로도 잘 되지 않으면 training data에 noise가 너무 많거나 정답 예측에 필요한 입력이 없는 것처럼 데이터의 품질이 문제일 수 있다 [@Goodfellow2016]. training set 성능이 받아들일 만하고 test set(테스트 세트) 성능이 그보다 훨씬 나쁘면 데이터를 더 모으는 것이 가장 효과적인 해법 가운데 하나다 [@Goodfellow2016]. 간단한 대안은 모델 크기를 줄이거나, weight decay(가중치 감쇠) coefficient 같은 hyperparameter(하이퍼파라미터)를 조정하거나 dropout 같은 regularization 전략을 더하는 것이다 [@Goodfellow2016]. 같은 책은 learning rate 밖의 hyperparameter를 조정하려면 training error와 test error를 함께 보아 overfitting인지 underfitting인지 진단해야 한다고 쓴다 [@Goodfellow2016]. test error는 training error에 두 error의 차이를 더한 것이고, 차이를 줄이려면 dropout이나 weight decay 같은 regularization hyperparameter를 바꿔 effective capacity를 줄인다 [@Goodfellow2016].

MLCC는 test loss가 training loss에서 벌어지는 곡선을 training set에 overfitting한 것일 가능성이 높다고 보고, 해법으로 feature(특징)를 줄여 모델을 단순하게 하기, regularization rate(regularization의 세기를 정하는 계수)를 올리기, training set과 test set이 통계적으로 같은지 확인하기를 든다 [@Google2026h]. 같은 해설은 learning rate가 너무 높았다면 training loss curve가 그렇게 움직이지 않았을 것이라며 벌어짐의 원인에서 learning rate를 뺀다 [@Google2026h]. train loss가 진동하는 곡선에는 data schema(데이터가 지켜야 할 형식과 값의 범위를 적은 정의)와 대조해 나쁜 예를 빼거나 learning rate를 줄여 보라고 하고, learning rate를 줄이는 것이 학습 문제를 디버깅할 때 흔히 좋은 생각이라고 쓴다 [@Google2026h]. loss가 갑자기 치솟는 곡선의 원인 후보로는 입력 데이터의 NaN과 잘못된 batch shuffle로 한 batch에 outlier(이상치)가 몰린 경우를 든다 [@Google2026h]. outlier가 몰린 batch의 피해를 줄이는 gradient clipping(기울기 클리핑)은 [4.7장 §5](04-07-training-stability.md#5-gradient-clipping)에서 보았다. 입력의 NaN은 clipping으로 막지 못한다. gradient에 NaN이 하나라도 있으면 `clip_grad_norm_`이 잰 norm도 NaN이 되고, 자른 뒤의 gradient는 모두 NaN이었다. 입력의 NaN은 데이터를 검사해 찾아 고치고, `nan`이 처음 생기는 연산을 찾는 도구는 [4.7장 §2](04-07-training-stability.md#2-learning-rate와-발산)에 있다.

> **주의** 표는 원인을 정해 주지 않는다. 곡선이 평평하다고 끝난 것도 아니다. Google의 용어집은 deep learning(딥러닝)에서 loss가 많은 iteration 동안 거의 일정하다가 마침내 내려가기도 하므로, 긴 평평한 구간에서 잠시 수렴했다는 잘못된 느낌을 받을 수 있다고 쓴다 [@Google2026]. 후보 하나를 바꿔 보고 곡선이 예상대로 바뀌는지로 확인한다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 학습량 축의 learning curve와 데이터 수 축의 learning curve | 이 장의 곡선은 가로축이 step이나 epoch다. scikit-learn 문서는 training 샘플 수를 바꿔 가며 validation score와 training score를 보이는 것을 learning curve라 부르고, 데이터를 더 넣어 얻는 이득을 알아보는 도구로 쓴다 [@ScikitLearn2026g]. Goodfellow 등의 그림 5.4에서는 training set이 커지면 2차 모델의 training error는 커지고 test error는 줄었다 [@Goodfellow2016]. 5차 polynomial(다항식)에 noise를 더한 합성 regression(회귀)의 예다. [3.5장 §2.4](../part03-ml-basics/03-05-overfitting-generalization.md#24-데이터를-늘리면)에서 예제를 늘렸을 때 train mean squared error(MSE, 평균 제곱 오차)가 커지고 test MSE가 준 것과 같은 모양이다. 데이터 수 축의 곡선은 데이터를 얼마나 더 모을지 정하는 데 쓴다. Goodfellow 등은 training set 크기와 generalization error의 관계를 그린 곡선을 외삽해 목표 성능에 필요한 데이터 양을 어림할 수 있고, 예제를 조금 더해서는 효과가 잘 보이지 않으므로 training set 크기를 실험마다 두 배씩처럼 log 척도로 바꿔 보라고 쓴다 [@Goodfellow2016] |
| loss 곡선과 metric 곡선 | loss는 확률이 얼마나 맞는지까지 재고, accuracy는 가장 큰 확률의 class만 본다. 같은 실행에서 둘이 반대로 갈 수 있다(§2.3) |
| epoch 평균 train loss와 epoch 끝 train loss | epoch 평균은 weight가 바뀌는 중에 학습 모드로 모은 값이고, epoch 끝 값은 한 weight로 eval 모드에서 다시 잰 값이다. dev와 비교할 것은 뒤의 값이다(§2.4) |
| smoothing한 곡선과 원래 값 | smoothing은 흔들림을 줄이는 대신 변화를 늦게, 작게 보여 준다(§1.4) |
| 평가의 흔들림과 학습의 흔들림 | 평가의 흔들림은 dev set이 유한해서 생기고 예제 수의 제곱근에 반비례해 준다. 학습의 흔들림은 모델 자체가 바뀌는 것이다(§3.2) |

> **표준과 관례** learning curve가 가리키는 그림은 문서마다 조금 다르다. Goodfellow 등은 objective function을 시간의 함수로 그린 곡선을 learning curve라 부른다 [@Goodfellow2016]. Google의 용어집은 loss를 학습 iteration 수에 따라 그린 그래프를 loss curve, training loss와 validation loss를 함께 그린 것을 generalization curve라 부른다 [@Google2026]. scikit-learn 문서의 learning curve는 가로축이 training 샘플 수이고 [@ScikitLearn2026g], hyperparameter를 가로축에 둔 것은 validation curve라 부른다 [@ScikitLearn2026g]. 이 책은 학습량을 가로축에 둔 곡선을 learning curve라 부르고, 데이터 수를 가로축에 두면 그렇다고 밝힌다.

## 정리

- learning curve는 학습량에 따라 loss나 지표를 그린 곡선이다. train loss와 dev 지표를 한 그림에 그리고 두 곡선의 관계로 읽는다. 먼저 train loss가 epoch 평균인지 epoch 끝에 eval 모드로 다시 잰 값인지, 가로축이 step인지 epoch인지 확인한다. exponential moving average로 smoothing하면 $\rho = 0.99$에서 한 번에 떨어진 loss의 가운데 값까지 68 step 늦게 따라온다.
- 같은 task에서 train 16,000개의 작은 MLP는 train loss와 dev loss가 함께 내려갔다. train 1,000개의 큰 MLP는 train loss가 0에 가까워지는 동안 dev loss가 epoch 9~12에 가장 낮았다가 epoch 200에 2.16배가 되었다.
- 같은 실행에서 dev accuracy는 떨어지지 않고 0.798에서 0.805로 조금 올랐다. 늘어난 dev loss는 모두 틀린 예측에서 왔다. epoch 200에는 dev loss의 97.6%가 틀린 예측의 몫이었고, 맞힌 예측의 NLL 평균은 오히려 줄었다. 틀린 예측의 confidence는 0.67에서 0.88로 커졌다. loss와 metric은 서로 다른 epoch를 가장 좋다고 가리킬 수 있다.
- dropout을 쓰면 학습 모드에서 모은 epoch 평균 train loss가 dev loss보다 높게 나올 수 있다. 설정 C에서는 30 epoch 내내 그랬고, eval 모드로 다시 재면 train loss가 dev loss보다 낮았다. dropout이 없어도 학습 초반에는 epoch 평균이 늦게 따라와 같은 일이 생긴다.
- learning rate를 처음 0.1배로 줄인 첫 epoch에 train loss는 0.39배, dev loss는 0.62배가 되었다. 계단이 schedule과 맞으면 정상이다. 정체를 보고 줄이는 일은 `ReduceLROnPlateau`가 대신할 수 있다.
- 작은 dev set의 점수는 크게 흔들린다. 같은 모델을 dev 200개로 재면 epoch 사이 accuracy 변화가 0.0134로, 모델이 실제로 바뀐 양 0.0025의 약 5.4배였다. 오르내림의 폭은 standard error와 비교하고 추세로 읽는다.
- 모양은 원인 후보를 좁힐 뿐이다. 후보 하나를 바꿔 보고 곡선이 예상대로 바뀌는지로 확인한다.

## 확인 문제

1. dev set이 500개이고 dev accuracy가 0.9 근처다. epoch마다 0.89, 0.91, 0.90, 0.92, 0.90이 찍혔다. 이 오르내림을 모델이 좋아졌다 나빠졌다 하는 것으로 읽어도 되나?
2. 학습이 진행되면서 train loss는 계속 줄고, dev loss는 epoch 10부터 오르며, dev accuracy는 epoch 40까지 오른다. 무슨 일이 일어나고 있을 수 있나? 어느 epoch의 checkpoint를 써야 하나?
3. dropout을 쓴 모델의 로그에서 epoch 평균 train loss가 0.27, dev loss가 0.22다. dev가 train보다 낮은 것은 이상한가? 무엇부터 확인하나?
4. 첫 epoch부터 train loss와 dev loss가 둘 다 높은 값에서 거의 평평하고, 둘의 차이도 작다. 원인 후보는 무엇이고 무엇부터 해 보나?

<details>
<summary>답</summary>

1. 먼저 standard error를 계산한다.

    $$\mathrm{SE} = \sqrt{0.9 \times 0.1 / 500} \approx 0.0134$$

    95% 구간의 반폭은 그 1.96배인 0.026이다. 0.89~0.92의 오르내림은 이 폭 안에 있으므로 평가의 흔들림만으로도 나올 수 있다. 같은 dev set으로 epoch마다 재는 경우에도 §3.2에서 dev 200개의 epoch 사이 변화(0.013)는 standard error(0.017)와 비슷한 크기였다. 이 값들만으로 좋아졌다 나빠졌다를 말할 수 없다. 여러 epoch의 추세를 보거나 dev set을 키운다.
2. §2.3의 모양이다. 모델이 dev 예제의 대부분은 계속 맞히거나 조금 더 맞히면서, 틀린 예측에는 점점 더 확신을 갖게 되었을 수 있다. 예제마다의 dev loss를 맞힌 것과 틀린 것으로 나눠 확인한다. 어느 checkpoint를 쓸지는 최종 목표가 무엇이냐에 달려 있다. accuracy만 중요하면 dev accuracy로, 모델의 확률을 그대로 쓸 계획이면 dev loss나 calibration도 함께 본다. 고르는 절차는 [4.10장 §2](04-10-checkpoints-selection.md#2-best-checkpoint의-지표)에서 본다. 이 그림을 test set으로 그렸다면 그것으로 고르면 안 된다([3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)).
3. 이상하지 않을 수 있다. epoch 평균 train loss는 dropout을 켠 학습 모드에서, weight가 바뀌는 중에 모은 값이고, dev loss는 epoch 끝의 weight로 dropout을 끈 eval 모드에서 잰 값이다. §2.4의 설정 C가 이 숫자와 비슷했다(0.273과 0.217). 먼저 train set을 eval 모드로 다시 재어 dev와 같은 조건으로 비교한다. 그래도 dev가 낮으면 dev set이 작거나 train과 다른 distribution에서 왔는지 본다.
4. 두 곡선이 함께 높고 차이가 작으면 underfitting 쪽이다. 원인 후보는 모델의 capacity 부족(§2.6의 설정 F), 너무 작은 learning rate, 구현 버그, 데이터 품질이다. 첫 epoch부터 평평하다면 버그를 먼저 의심한다. [4.7장 §7](04-07-training-stability.md#7-진단-순서)의 순서대로 데이터와 label(라벨)을 직접 보고, 첫 loss가 class $K$개면 $\log K$ 근처인지 보고, 아주 작은 데이터를 외우는지 본다. 그다음 모델을 키우거나 learning rate를 바꿔 본다. 데이터를 더 모으는 것은 training set 성능이 나쁠 때의 해법이 아니다 [@Goodfellow2016].

</details>

## 더 읽을거리

- [@Goodfellow2016] 7장 §7.8(early stopping과 learning curve), 8장 §8.3.1(learning curve를 보며 learning rate 고르기), 11장 §11.3·§11.4.1(데이터를 더 모을지, training error와 test error로 hyperparameter를 조정하기)
- [@Google2026h] 이상한 loss curve 네 개를 보여 주고 원인과 대처를 묻는 연습 문제가 있다
- [@Guo2017] §3과 그림 3. NLL과 classification error가 다른 epoch에서 가장 좋아지는 현상과 calibration의 관계
- [@ScikitLearn2026g] 데이터 수를 가로축에 둔 learning curve와 hyperparameter를 가로축에 둔 validation curve
