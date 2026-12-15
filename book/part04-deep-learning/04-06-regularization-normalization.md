# 4.6 regularization과 normalization

> **수준** L3 · **선수** [3.5 overfitting과 generalization](../part03-ml-basics/03-05-overfitting-generalization.md), [4.5 optimizer와 learning rate](04-05-optimizers-learning-rate.md) · **이 장의 질문** dropout·weight decay·데이터 증강은 과적합을 어떻게 줄이나? BatchNorm과 LayerNorm은 무엇이 다른가? 규제(regularization)와 정규화(normalization)는 어떻게 다른가?

## 한눈에

- regularization(규제)은 generalization error(일반화 오차)를 줄이려고 학습에 가하는 수정이고, normalization(정규화)은 값의 평균과 크기를 정해진 범위로 맞추는 변환이다. 이름이 비슷하지만 목적이 다르다. dropout(드롭아웃)·data augmentation(데이터 증강)·weight decay(가중치 감쇠)는 앞의 무리이고, batch normalization(BatchNorm, 배치 정규화)과 layer normalization(LayerNorm, 층 정규화)은 모델 안에서 layer(층) 사이의 값을 normalize하는 뒤의 무리다.
- dropout은 학습 때 원소를 확률 $p$로 0으로 만들고 남은 값을 $1/(1-p)$배 한다. 평가 때는 아무것도 하지 않는다. label(라벨)을 점마다 확률 0.1로 뒤집어 100개 중 18개가 틀린 학습 데이터로 2-256-256-1 multilayer perceptron(MLP, 다층 퍼셉트론)을 600 epoch 학습하자 끝 test loss(손실)가 dropout 없이 1.161, $p = 0.5$로 0.527이었다(seed(시드) 0~4 평균).
- data augmentation은 label을 바꾸지 않는 변환으로 학습 입력을 늘린다. 원점에서의 거리로 class(클래스)가 정해지는 데이터 50개에 회전을 걸자 test accuracy(정확도)가 다섯 seed 모두에서 올라 평균 0.947에서 0.967이 되었다.
- BatchNorm은 batch(배치) 축으로 feature(특징)마다 평균과 variance(분산)를 구해 normalize하고, 학습되는 $\gamma$·$\beta$로 다시 크기를 정한다. 학습 때는 batch 통계를, eval 때는 학습 중 모은 running 통계를 쓴다. $\gamma$·$\beta$는 optimizer(옵티마이저)가 고치는 parameter(파라미터)이고, running 통계는 forward가 고치는 buffer다. LayerNorm은 예제 하나 안에서 feature 축으로 normalize하므로 batch와 상관없고 학습과 eval의 계산이 같다.
- weight decay는 neural network(신경망)에서 보통 weight(가중치)가 담긴 matrix(행렬)에 걸고 bias(편향)에는 걸지 않는다. normalization layer의 $\gamma$·$\beta$를 빼는 설정도 있지만 도구마다 다르다. 같은 실험에서 weight matrix에만 건 AdamW의 weight decay 1.0은 끝 test loss를 1.161에서 0.488로 낮췄고, 기본값 0.01은 1.135로 거의 차이를 내지 않았다.

## 1. 이름부터: regularization과 normalization

### 1.1 목적이 다른 두 무리

[3.5장 §5.2](../part03-ml-basics/03-05-overfitting-generalization.md#52-regularization과-weight-decay)에서 regularization을 training error(학습 오차)가 아니라 generalization error를 줄이려는 의도로 학습 알고리즘에 가하는 수정으로 정의했다. Goodfellow 등은 regularization을 다루는 7장 첫머리에서 이 정의를 다시 든다 [@Goodfellow2016]. 그 전략으로는 parameter 값에 제약을 거는 것, objective function(목적 함수)에 parameter 값에 대한 약한 제약에 해당하는 항을 더하는 것 등을 든다 [@Goodfellow2016]. 3.5장의 weight decay가 뒤의 예다.

normalization은 이름이 비슷하지만 하는 일이 다르다. Google의 용어집은 normalization을 넓게 변수의 실제 값 범위를 −1~+1, 0~1, Z-score 같은 표준 범위로 바꾸는 과정으로 정의한다 [@Google2026]. Z-score는 평균을 빼고 standard deviation(표준편차)으로 나눈 값으로, §1.2의 standardization(표준화)이 만드는 값이다. 값의 위치와 크기를 맞추는 변환이고, 그 자체로 generalization(일반화)을 목표로 삼지 않는다. 번역어 「규제」와 「정규화」는 글자가 비슷해 섞이기 쉬우므로 이 책은 영어 이름으로 부른다.

| 무리 | 목적 | 이 장의 예 | 바꾸는 것 |
|---|---|---|---|
| regularization | 학습에 쓰지 않은 데이터에서의 error를 줄인다 | dropout(§2), data augmentation(§3), weight decay(§6) | 학습 절차, 학습 데이터, loss나 update rule(갱신 규칙) |
| normalization | 값의 평균과 크기를 맞춘다 | 입력 standardization(§1.2), BatchNorm(§4), LayerNorm(§5) | 모델에 넣는 입력, layer 사이의 값 |

두 무리가 깔끔하게 갈리지는 않는다. Goodfellow 등은 batch normalization의 주 목적이 optimization(최적화)을 돕는 것이지만 학습 때 생기는 noise(잡음)가 regularization 효과를 낼 수 있다고 쓴다 [@Goodfellow2016]. BatchNorm의 regularization 효과는 §4.6에서 본다.

### 1.2 입력 normalization은 모델 밖에서 한다

[2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)의 standardization은 데이터에서 sample mean(표본 평균)을 빼고 standard deviation으로 나눠 평균 0, standard deviation 1로 맞추는 일이었다. [3.2장 「바꿔 보기」](../part03-ml-basics/03-02-build-linear-regression.md#바꿔-보기)에서는 feature 하나를 1000배 했을 때 standardization이 condition number(조건수)를 1로 만들어 learning rate(학습률)의 경계를 넓히는 것을 보았다.

이런 입력 normalization은 모델에 넣기 전의 전처리다. 평균과 standard deviation도 데이터에서 배우는 값이므로 training set(학습 세트)에서만 구하고, 같은 값을 validation set(검증 세트)·test set(테스트 세트)·배포 입력에 그대로 쓴다([3.4장 §6.5](../part03-ml-basics/03-04-data-splits.md#65-막는-규칙)). 이미지의 channel(채널)마다 쓰는 normalization 값은 [6.1장 §3.1](../part06-computer-vision/06-01-image-data.md#31-channel마다-train-통계로)에서 본다.

normalization layer는 모델 안에 있다. forward pass(순전파)마다 layer 사이의 값, 곧 activation을 normalize하고, 학습되는 parameter를 가진다. [2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)에서 checkpoint(체크포인트) 파일 안에 본 normalization weight가 이 layer의 parameter다. 이 장의 §4·§5가 이 layer를 본다.

### 1.3 이 장이 다루지 않는 regularization

Goodfellow 등의 7장은 이 장의 세 기법 말고도 여러 regularization을 다룬다. 출력 target에 noise를 넣는 것을 포함한 noise 주입과, early stopping(조기 종료)을 따로 절로 둔다 [@Goodfellow2016].

| 기법 | 하는 일 | 어디서 보나 |
|---|---|---|
| early stopping | validation set에서 잰 성능이 나빠지기 시작할 때 학습을 멈춘다 | [3.5장 §3.3](../part03-ml-basics/03-05-overfitting-generalization.md#33-learning-curve와-멈추는-시점), [4.10장 §3](04-10-checkpoints-selection.md#3-early-stopping) |
| label smoothing(라벨 스무딩) | 정답 target을 uniform distribution(균등 분포)과 섞어 조금 평평하게 한다 | [4.4장 §3.6](04-04-loss-functions.md#36-label-smoothing) |
| 입력이나 중간 값에 noise 주입 | 학습 입력이나 중간 값에 noise를 더한다 | §3.1에서 data augmentation의 한 형태로 본다 |

label smoothing의 식과 효과는 [4.4장 §3.6](04-04-loss-functions.md#36-label-smoothing)에서 보았다. regularization으로 보면 이렇다. Goodfellow 등은 label smoothing을 softmax(소프트맥스) 출력의 target에 noise를 넣는 꼴로 모델을 regularize하는 방법으로 7장에 싣는다 [@Goodfellow2016].

## 2. dropout

### 2.1 unit을 무작위로 끈다

Srivastava 등의 dropout 논문에 따르면 dropout은 학습 중 unit을 그 연결과 함께 무작위로 떨어뜨린다 [@Srivastava2014]. 저자들은 이것이 unit들이 서로에게 지나치게 맞춰지는 것(co-adapt)을 막는다고 쓴다 [@Srivastava2014]. unit은 [4.2장 §1](04-02-neurons-mlp.md#1-neuron-하나)의 neuron(뉴런)이다. affine 변환과 nonlinearity로 된 network에서는 unit의 출력에 0을 곱하면 그 unit을 network에서 없앤 것과 같다 [@Goodfellow2016]. 예제를 mini-batch(미니배치)에 넣을 때마다 입력 unit과 hidden unit마다 binary mask(마스크)를 새로 뽑고, unit마다의 mask는 다른 unit과 상관없이 따로 뽑는다 [@Goodfellow2016].

왜 이것이 regularization이 되는지는 ensemble(앙상블)로 설명한다. unit이 $n$개인 neural network는 weight를 공유하는 $2^n$개의 thinned network(일부 unit을 지운 network) 모음으로 볼 수 있고, parameter 수는 그래도 $O(n^2)$ 이하다 [@Srivastava2014]. Goodfellow 등은 dropout을 매우 많은 큰 neural network의 ensemble에 bagging(배깅)을 실용적으로 쓰는 방법으로, 지수적으로 많은 network의 bagging을 싸게 어림하는 방법으로 설명한다 [@Goodfellow2016]. bagging은 [3.9장 §5.2](../part03-ml-basics/03-09-classical-ml.md#52-bagging)에서 본 대로 복원 추출로 만든 dataset(데이터셋)마다 모델을 따로 학습해 예측을 합친다. dropout에서는 예제마다 mask를 따로 뽑으므로, 한 step에는 예제마다 다른 mask가 고른 subnetwork(위의 thinned network)가 각자 그 예제 하나로 학습된다 [@Goodfellow2016]. 가능한 subnetwork 가운데 아주 일부만 각각 한 step씩 학습되지만, 모든 subnetwork가 같은 weight를 나눠 쓰므로 나머지 subnetwork도 좋은 parameter 값에 이른다 [@Goodfellow2016]. 그래서 hidden unit 하나는 다른 hidden unit이 있든 없든 잘 동작하도록 학습된다 [@Goodfellow2016].

### 2.2 학습 때 배율을 맞춘다

학습 때 unit의 일부를 끄고 평가 때 모두 켜면, 다음 layer가 받는 입력의 크기가 학습 때와 달라진다. Srivastava 등은 학습 때 unit을 확률 $q$로 남겼다면 test 때 그 unit에서 나가는 weight에 $q$를 곱하고, 그러면 hidden unit의 test 출력이 학습 때 출력의 expectation(기댓값)과 같다고 쓴다 [@Srivastava2014]. 이 절에서는 남길 확률을 $q$로 쓴다. Goodfellow 등은 inference(추론) 때 이렇게 weight를 줄이는 것을 weight scaling inference rule이라 부르고, 목적이 unit 출력의 expectation을 맞추는 것이라고 설명한다 [@Goodfellow2016]. 깊은 nonlinear network에서 이 규칙이 정확하다는 이론적 논증은 아직 없지만, 경험적으로 매우 잘 동작한다 [@Goodfellow2016].

배율은 학습 쪽에서 맞춰도 된다. 학습 때 남은 activation에 $1/q$를 곱하고 test 때는 weight를 건드리지 않아도, 각 층의 learning rate와 weight 초기화를 알맞게 맞추면 같은 효과를 낸다 [@Srivastava2014]. PyTorch의 `nn.Dropout`이 이 방식이다. 학습 때 입력 tensor(텐서)의 원소를 확률 $p$로 0으로 만들고, 0이 될 원소는 forward 호출마다 Bernoulli distribution(베르누이 분포)에서 서로 상관없이 뽑는다 [@PyTorch2026g]. 학습 때 출력에 $1/(1-p)$를 곱하므로 evaluation 때는 입력을 그대로 내보내는 함수다 [@PyTorch2026g]. 식으로 쓰면 다음과 같다.

$$\tilde{\mathbf{h}} = \frac{\mathbf{m} \odot \mathbf{h}}{1 - p}, \qquad m_i \sim \mathrm{Bernoulli}(1 - p)$$

$\mathbf{h}$는 dropout에 들어가는 값, $\mathbf{m}$은 원소마다 1일 확률이 $1 - p$인 mask, $\odot$는 원소마다의 곱, $\tilde{\mathbf{h}}$는 학습 때의 출력이다. 원소 하나의 expectation은 다음과 같이 입력과 같다.

$$\mathrm{E}\big[\tilde{h}_i\big] = (1 - p) \cdot \frac{h_i}{1 - p} + p \cdot 0 = h_i$$

$p = 0.5$이고 입력이 1이면 출력은 절반의 확률로 2, 절반의 확률로 0이고 expectation은 1이다.

직접 짜서 `nn.Dropout`과 대조한다. 같은 seed에서 같은 방식으로 mask를 뽑으면 출력이 같아야 한다.

```python
import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(2, 6)                                   # (B, D)
p = 0.5                                                 # PyTorch의 p: 0으로 만들 확률
drop = nn.Dropout(p)                                    # 만들면 학습 모드
torch.manual_seed(1)
ref = drop(X)
torch.manual_seed(1)                                    # 같은 난수로 직접 구현
mask = torch.empty_like(X).bernoulli_(1 - p)            # 확률 1 - p로 1(남긴다)
mine = X * mask / (1 - p)
print(mask)
print((mine - ref).abs().max().item())
drop.eval()                                             # evaluation 모드
print((drop(X) - X).abs().max().item())
big = nn.Dropout(0.2)(torch.ones(100_000))              # 학습 모드, 값이 모두 1인 입력
print((big == 0).float().mean().item(), big.unique(), big.mean().item())
```

```text
tensor([[1., 1., 1., 1., 0., 1.],
        [1., 0., 0., 1., 0., 1.]])
0.0
0.0
0.2011300027370453 tensor([0.0000, 1.2500]) 0.9985874891281128
```

직접 짠 dropout은 `nn.Dropout`과 최대 차이 0.0으로 같았다. 이 seed에서는 원소 12개 중 4개가 꺼졌다. evaluation 모드의 `nn.Dropout`은 입력을 그대로 돌려주었다(차이 0.0). 마지막 줄은 $p = 0.2$에 값이 모두 1인 입력 10만 개를 넣은 것이다. 0이 된 비율은 0.2011로 $p$에 가깝고, 남은 값은 $1/(1 - 0.2) = 1.25$이며, 평균은 0.9986으로 입력의 1에 가깝다. 끄는 것과 키우는 것이 함께 expectation을 지킨다.

> **표준과 관례** dropout의 $p$는 문서마다 뜻이 반대다. Srivastava 등의 $p$는 unit을 network에 남길 확률이고 [@Srivastava2014], Goodfellow 등도 unit을 포함할 확률로 쓴다 [@Goodfellow2016]. PyTorch `nn.Dropout`의 `p`는 원소가 0이 될 확률이고 기본값은 0.5다 [@PyTorch2026g]. Goodfellow 등은 흔히 입력 unit을 확률 0.8로, hidden unit을 확률 0.5로 포함한다고 쓰고 [@Goodfellow2016], Srivastava 등의 MNIST 실험도 hidden unit에 0.5, 입력 unit에 0.8을 썼다 [@Srivastava2014]. PyTorch의 `p`로는 hidden 0.5, 입력 0.2다. 문헌의 수를 코드로 옮길 때는 1에서 빼야 하는지 먼저 확인한다.

### 2.3 model.train()과 model.eval()

dropout처럼 학습 때와 평가 때 다르게 동작하는 layer가 있으므로 모델은 지금 어느 모드인지 알아야 한다. `model.eval()`은 module을 evaluation 모드로 바꾸고 `model.train(False)`와 같으며, 이 모드는 Dropout·BatchNorm 같은 일부 module에만 영향을 준다 [@PyTorch2026d]. `train(mode=True)`의 `mode`는 학습 모드(True)와 evaluation 모드(False)를 고르고 기본값은 True다 [@PyTorch2026d].

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Dropout(0.5), nn.Linear(4, 1))
print(model.training, model[2].training)                # 만들면 학습 모드
model.eval()
print(model.training, model[2].training)                # 하위 module까지 바뀐다
print(model(torch.ones(2, 3)).requires_grad)            # graph는 여전히 기록한다
with torch.no_grad():
    print(model(torch.ones(2, 3)).requires_grad)
model.train()
print(model[2].training)
```

```text
True True
False False
True
False
True
```

module은 만들면 학습 모드이고, 바깥 module에 `eval()`을 부르면 안에 든 `nn.Dropout`까지 evaluation 모드가 된다. 셋째 줄이 중요하다. evaluation 모드에서도 출력의 `requires_grad`가 True다. PyTorch 문서는 evaluation 모드가 gradient(기울기) 계산을 끄는 기능이 아니며, `module.eval()`은 no-grad 모드와 완전히 별개라고 적는다 [@PyTorch2026]. gradient를 끄는 것은 [2.5장 §4.5](../part02-math-and-tools/02-05-pytorch-basics.md#45-gradient가-필요-없을-때-no_grad와-detach)의 `torch.no_grad()`이고, 넷째 줄이 그 결과다. 평가할 때는 둘을 함께 쓴다. 같은 문서는 모드에 따라 다르게 동작하는 module이 있으면 `model.train()`과 `model.eval()`을 부를 책임이 사용자에게 있다고 하고, 학습 때는 `model.train()`, 평가 때는 `model.eval()`을 늘 부르라고 권한다 [@PyTorch2026]. 평가 뒤 학습을 이어 갈 때 `model.train()`을 다시 부르지 않으면 dropout이 꺼진 채로 학습된다.

### 2.4 실험: 작은 데이터의 큰 MLP

dropout이 overfitting(과적합)을 얼마나 줄이는지 본다. 설정은 실행 전에 정해 두었다.

- 데이터: [3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)의 XOR을 2,100점 뽑고, 점마다 확률 0.1로 label을 뒤집었다. 앞 100개가 train, 뒤 2,000개가 test다. train 100개 가운데 18개, test 2,000개 가운데 207개의 label이 뒤집혔다. 데이터는 seed 0으로 고정했다.
- 모델: 2-256-256-1 MLP, rectified linear unit(ReLU). 두 hidden layer(은닉층)의 ReLU 뒤에 `nn.Dropout(p)`을 둔다. parameter는 66,817개로 학습 예제보다 훨씬 많다.
- 학습: `torch.optim.AdamW`(learning rate 0.001, 이 절에서는 weight decay 0이라 Adam과 같다), batch 20, 600 epoch(3,000 step). 10 epoch마다 `model.eval()`로 train 100개 전체와 test의 loss를 잰다. seed 0~4가 초기값, shuffle 순서, dropout mask를 정한다.

| dropout $p$ | 끝 train loss | 끝 test loss | 끝 test accuracy | 끝 $\sum\lVert\mathbf{W}\rVert^2$ |
|---|---|---|---|---|
| 0 | 0.1666 ± 0.0078 | 1.1610 ± 0.0554 | 0.7311 ± 0.0052 | 3776 ± 275 |
| 0.2 | 0.2777 ± 0.0106 | 0.7019 ± 0.0363 | 0.7729 ± 0.0040 | 2111 ± 279 |
| 0.5 | 0.4025 ± 0.0053 | 0.5269 ± 0.0143 | 0.7883 ± 0.0052 | 868 ± 73 |

값은 seed 0~4의 평균 ± standard deviation(seed 수 − 1로 나눔)이다. loss는 logit(로짓)을 받는 binary cross-entropy(이진 교차 엔트로피)이고, $\sum\lVert\mathbf{W}\rVert^2$는 세 weight matrix 원소의 제곱합이다.

![dropout과 weight decay에 따른 train loss와 test loss](../figures/04-06-dropout-curves.svg)

그림: 위는 train loss, 아래는 test loss의 seed 평균이다. 보라 점선은 §6.4의 weight decay $\lambda = 0.1$이다.

읽을 것은 셋이다.

- **regularization이 없으면 test loss가 다시 오른다.** train loss는 끝까지 대체로 내려가 0.167에 이르렀다. test loss는 epoch 60에 0.473으로 가장 낮았다가 1.161까지 올랐다. [3.5장 §3](../part03-ml-basics/03-05-overfitting-generalization.md#3-학습이-진행될수록-벌어지는-차이)의 overfitting이다. 참 확률 0.9와 0.1을 그대로 내는 모델이라면 label이 18개 틀린 이 train 100개에서 loss가 0.5009다. train loss가 그보다 훨씬 낮은 0.167이라는 것은 모델이 틀린 label까지 맞춰 가고 있다는 뜻이다.
- **dropout은 train loss를 덜 내리고 test loss를 덜 올린다.** $p = 0.5$의 끝 train loss는 0.403으로 높고, 끝 test loss는 0.527, test accuracy는 0.788로 regularization 없음(0.731)보다 좋았다. 다섯 seed 모두에서 $p$가 클수록 끝 test loss가 낮았다. weight 제곱합도 3776에서 868로 작았다.
- **가장 좋은 지점은 거의 같았다.** seed 평균 test loss의 최솟값은 $p = 0$이 epoch 60의 0.4729, $p = 0.2$가 epoch 60의 0.4763, $p = 0.5$가 epoch 170의 0.4750이었다. 이 설정에서 dropout은 test loss의 바닥을 낮추지 못했고, 바닥 뒤에 오르는 속도를 늦췄다. 멈출 때를 고르는 early stopping은 [4.10장 §3](04-10-checkpoints-selection.md#3-early-stopping)에서 본다. 이 최솟값은 곡선을 읽으려고 test set에서 찾은 것이고, 실제로 멈출 때는 validation set으로 고른다([3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)).

비교할 바닥도 있다. label이 점마다 확률 0.1로 뒤집히는 데이터에서 참 확률 0.9와 0.1을 아는 모델의 기대 loss는 다음과 같다.

$$-(0.9\log 0.9 + 0.1\log 0.1) = 0.3251$$

이 test set에서 참 규칙으로 맞히는 비율은 0.8965다. test loss의 최솟값은 모든 조건에서 0.47대였고 끝 test accuracy는 가장 높은 §6.4의 $\lambda = 1.0$도 0.795여서, 데이터 100개로는 어느 조건도 참 규칙을 다 찾지 못했다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, NumPy 2.5.5, CPU thread 6개, float32이고, 30번의 학습(§6.4의 조건 포함)에 36초 걸렸다. 새 프로세스로 두 번 돌려 출력이 같았다. 코드는 [`book/code/part04/04-06-regularization-normalization/`](../code/part04/04-06-regularization-normalization/README.md)에 있다.

> **주의** 이 결과는 이 데이터와 모델에서 본 것이다. Srivastava 등은 MNIST에서 무작위로 고른 100개와 500개로 학습할 때 dropout이 개선을 주지 못했고, 데이터가 늘면 이득이 어느 지점까지 커졌다가 줄었다고 보고한다 [@Srivastava2014]. 데이터가 극히 적으면 dropout의 noise가 있어도 모델이 학습 데이터에 overfit할 만큼 parameter가 많다는 것이 저자들의 해석이다 [@Srivastava2014]. 이 실험의 데이터에서는 100개에서도 끝 test loss가 낮아졌다. 데이터 수에 따른 dropout의 효과를 이 실험 하나로 넓혀 말하지 않는다.

### 2.5 대가와 한계

dropout은 공짜가 아니다. Goodfellow 등에 따르면 dropout은 모델의 effective capacity(용량)를 줄이므로 이를 메우려면 모델을 키워야 하고, validation set error는 크게 낮아지지만 더 큰 모델과 더 많은 학습 반복이라는 비용이 든다 [@Goodfellow2016]. Srivastava 등은 dropout network가 같은 구조의 표준 network보다 학습에 보통 2~3배 오래 걸리고, 주된 원인은 parameter update가 매우 noisy하다는 것이라고 쓴다 [@Srivastava2014]. step 하나의 계산 비용은 매우 싸다 [@Goodfellow2016]. 느려지는 것은 같은 지점까지 가는 데 step이 더 많이 들기 때문이다. 위 실험에서도 $p$가 클수록 train loss가 높게 남았지만, 여기에는 틀린 label을 덜 외운 regularization 효과도 섞여 있어 이 실험만으로는 느린 학습과 가를 수 없다.

데이터의 크기도 효과를 바꾼다. 데이터가 매우 크면 regularization이 generalization error를 별로 줄이지 못해, dropout과 큰 모델의 계산 비용이 이득보다 클 수 있다 [@Goodfellow2016]. label이 있는 학습 예제가 극히 적을 때도 dropout은 덜 효과적이다 [@Goodfellow2016].

$p$도 hyperparameter(하이퍼파라미터)다. Srivastava 등은 구조를 고정하고 남길 확률을 바꿔 보았다. 남길 확률이 작으면 켜지는 unit이 너무 적어 training error도 높은 underfitting(과소적합)이 생기고, 커질수록 error가 줄었다 [@Srivastava2014]. test error는 남길 확률 0.4~0.8에서 평평했고 1에 가까워지면 다시 올랐다 [@Srivastava2014]. PyTorch의 `p`로는 0.2~0.6이다. 이 범위는 MNIST에서 784-2048-2048-2048-10 network에 입력 dropout 없이 잰 것이다. 남길 확률은 validation set으로 고르거나 0.5로 두면 넓은 범위의 network와 task(과제)에서 최적에 가깝다고 저자들은 쓴다 [@Srivastava2014]. 입력 unit의 최적 남길 확률은 보통 0.5보다 1에 가깝다 [@Srivastava2014].

> **핵심** dropout은 학습 때만 원소를 확률 $p$로 끄고 남은 값을 $1/(1-p)$배 해 expectation을 지킨다. weight를 공유하는 지수적으로 많은 subnetwork를 함께 학습하는 ensemble의 어림이다. 평가 때는 `model.eval()`로 끄고, gradient는 `torch.no_grad()`로 따로 끈다.

## 3. data augmentation

### 3.1 label을 바꾸지 않는 변환

Goodfellow 등은 모델이 더 잘 generalize하게 하는 가장 좋은 방법이 더 많은 데이터로 학습하는 것이고, 데이터가 한정되어 있을 때 한 방법은 가짜 데이터를 만들어 training set에 더하는 것이라고 쓴다 [@Goodfellow2016]. Google의 용어집은 data augmentation을 기존 예제를 변환해 추가 예제를 만들어 학습 예제의 범위와 수를 인위적으로 늘리는 것으로 정의한다 [@Google2026].

classification(분류)이 가장 쉽다. classifier(분류기)는 여러 변환에 대해 같은 답을 내야 하므로, training set의 입력 $\mathbf{x}$를 변환해 새 $(\mathbf{x}, y)$ 쌍을 쉽게 만들 수 있다 [@Goodfellow2016]. object recognition(객체 인식)에서는 학습 이미지를 몇 pixel 옮기는 것이 generalization을 크게 높이는 경우가 많았고, 회전·크기 조절도 꽤 효과적이었다 [@Goodfellow2016]. 조건이 하나 있다. 정답 class를 바꾸는 변환은 쓰지 말아야 한다 [@Goodfellow2016]. 문자 인식은 b와 d, 6과 9를 구별해야 하므로 좌우 뒤집기와 180도 회전이 알맞지 않다 [@Goodfellow2016]. density estimation(밀도 추정) 같은 다른 task에는 이 방법을 바로 쓰기 어렵다. 문제를 이미 풀지 않고는 새 가짜 데이터를 만들기 어렵기 때문이다 [@Goodfellow2016].

noise도 augmentation으로 볼 수 있다. neural network의 입력에 noise를 넣는 것은 data augmentation의 한 형태이고, hidden unit에 noise를 넣는 것은 여러 추상 수준에서의 augmentation으로 볼 수 있다 [@Goodfellow2016]. §2의 dropout도 noise를 곱해 새 입력을 만드는 과정으로 볼 수 있다 [@Goodfellow2016].

변환이 label을 지키는지 숫자로 본다. 원점에서 0.65 안에 있으면 class 1인 데이터에 회전과 크기 바꾸기를 건다.

```python
import math
import torch

g = torch.Generator().manual_seed(0)
X = torch.rand(10_000, 2, generator=g) * 2 - 1          # [-1, 1]²에서 고르게
label = lambda X: (X.norm(dim=1) < 0.65).float()        # 원점에서 0.65 안이면 class 1
t = torch.rand(10_000, generator=g) * 2 * math.pi       # 점마다 다른 각도
c, s = torch.cos(t), torch.sin(t)
rot = torch.stack([c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1]], dim=1)
scaled = X * (0.7 + 0.6 * torch.rand(10_000, 1, generator=g))   # 0.7~1.3배
print((label(rot) != label(X)).float().mean().item())
print((label(scaled) != label(X)).float().mean().item())
```

```text
0.0
0.11050000041723251
```

회전은 원점에서의 거리를 바꾸지 않으므로 label이 하나도 바뀌지 않았다. 크기를 0.7~1.3배 하면 11.05%의 점에서 label이 바뀌었다. class 1인 점은 거리 $r$이 $0.65/1.3 = 0.5$ 이상일 때, class 0인 점은 $r$이 $0.65/0.7 = 0.9286$보다 작을 때 경계를 넘을 수 있다. 이 데이터에서 회전은 label을 지키는 변환이고, 크기 바꾸기는 경계 근처에서 label을 틀리게 만드는 변환이다.

### 3.2 train set에만 건다

augmentation은 training set을 늘리는 일이다. validation set과 test set은 모델이 실제로 받을 입력을 대표해야 하므로 변환하지 않는다. 변환의 종류와 세기도 hyperparameter라 다른 hyperparameter처럼 validation set으로 고르고, test set으로는 고르지 않는다([3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)). 아래 실험은 변환을 batch를 만들 때마다 새로 뽑는다. 그러면 같은 예제가 epoch마다 다른 모습으로 들어가고, 저장해 둔 데이터의 크기는 그대로다.

augmentation은 결과를 크게 바꾸므로 비교 실험에서 조건을 맞춰야 한다. Goodfellow 등은 두 학습 알고리즘을 비교할 때 통제된 실험이 되려면 둘 다 같은 hand-designed augmentation으로 평가해야 한다고 쓴다 [@Goodfellow2016]. augmentation이 generalization error를 크게 줄일 수 있기 때문이다 [@Goodfellow2016]. 한쪽만 augmentation을 쓰면 알고리즘의 차이와 augmentation의 효과가 섞인다. [3.10장 §2.5](../part03-ml-basics/03-10-other-learning-paradigms.md#25-fixmatch-확신도와-augmentation을-함께-쓴다)의 FixMatch는 augmentation을 label 없는 데이터에 쓰는 예였다. 이미지의 자르기·뒤집기·색 바꾸기와 어떤 변환이 해로운지는 [6.1장 §4](../part06-computer-vision/06-01-image-data.md#4-이미지-augmentation)·[§5](../part06-computer-vision/06-01-image-data.md#5-어떤-augmentation이-언제-해로운가)에서 본다.

### 3.3 실험: 회전 대칭이 있는 데이터

§3.1의 데이터로 학습한다. 설정은 실행 전에 정해 두었다. $[-1, 1]^2$에서 2,050점을 뽑아 앞 50개로 학습하고 뒤 2,000개로 잰다. 50개 가운데 class 1은 18개다. 모델은 2-64-64-1 MLP(ReLU), optimizer는 `AdamW`(learning rate 0.003, weight decay 0), batch 10으로 300 epoch(1,500 step)이다. 조건은 셋이다. augmentation 없음, batch마다 예제마다 각도를 $[0, 2\pi)$에서 새로 뽑는 회전, 크기를 0.7~1.3배에서 새로 뽑는 크기 바꾸기다. 두 augmentation 모두 원래 label을 그대로 쓰고, test 데이터에는 걸지 않는다.

| augmentation | test accuracy | test loss | seed별 test accuracy(seed 0~4) |
|---|---|---|---|
| 없음 | 0.947 ± 0.005 | 0.1345 ± 0.0162 | 0.950, 0.946, 0.948, 0.939, 0.953 |
| 회전 | 0.967 ± 0.006 | 0.0672 ± 0.0215 | 0.969, 0.976, 0.964, 0.960, 0.965 |
| 크기 바꾸기 | 0.956 ± 0.007 | 0.1106 ± 0.0078 | 0.943, 0.959, 0.959, 0.960, 0.961 |

회전은 다섯 seed 모두에서 test accuracy를 올렸고, test loss를 평균 0.1345에서 0.0672로 절반쯤 줄였다. 데이터 50개만으로는 경계가 원이라는 것을 다 알 수 없지만, 회전한 사본은 「원점에서의 거리만 중요하다」는 성질을 모델에 직접 보여 준다. 크기 바꾸기는 §3.1에서 본 대로 경계 근처의 일부 예제에 틀린 label을 붙이는데도 평균 test accuracy가 0.956으로 없음보다 높았고, seed 0에서만 낮았다. 이 데이터에서는 틀린 label의 해보다 입력을 흔든 효과가 컸던 것으로 보인다. 다만 회전보다는 낮았다. 실행 조건은 §2.4와 같고 15번의 학습에 5초 걸렸다.

> **핵심** data augmentation은 정답을 바꾸지 않는 변환으로 학습 입력을 늘려, 모델이 그 변환에 대해 같은 답을 내도록 가르친다. 어떤 변환이 정답을 지키는지는 task가 정한다. augmentation은 training set에만 건다. 비교 실험에서는 양쪽에 같게 건다.

## 4. batch normalization

### 4.1 식: batch 축으로 normalize하고 다시 크기를 정한다

Goodfellow 등은 batch normalization을 optimization 알고리즘이 아니라 adaptive reparametrization으로 소개한다 [@Goodfellow2016]. 모델이 나타낼 수 있는 함수 집합은 그대로 두고 parameter를 바꿔 다시 나타내는 방법이다(아래 $\gamma$·$\beta$ 문단) [@Goodfellow2016]. 이 방법은 매우 깊은 모델을 학습하기 어렵다는 데서 나왔다 [@Goodfellow2016]. 깊은 network가 왜 어려운지는 [4.7장 §3](04-07-training-stability.md#3-vanishingexploding-gradient와-꺼진-relu-unit)에서 본다. Ioffe·Szegedy는 normalization을 모델 구조의 일부로 넣고 학습 mini-batch마다 normalization을 한다 [@Ioffe2015].

layer의 출력 `X`가 shape `(B, D)`라고 하자. 이 장은 `(B, C, H, W)`의 `H`와 섞이지 않게 activation matrix를 `X`로 쓴다. 행 $i$가 예제, 열 $j$가 feature다. Ioffe·Szegedy의 알고리즘 1은 mini-batch에서 activation마다, 곧 열마다 평균과 variance를 구해 normalize하고 다시 scale과 shift를 한다 [@Ioffe2015]. 이 책의 기호로 쓰면 다음과 같다.

$$\mu_j = \frac{1}{B}\sum_{i=1}^{B} x_{ij}, \qquad \sigma_j^2 = \frac{1}{B}\sum_{i=1}^{B}\big(x_{ij} - \mu_j\big)^2$$

$$\hat{x}_{ij} = \frac{x_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}, \qquad y_{ij} = \gamma_j\,\hat{x}_{ij} + \beta_j$$

$B$는 batch 크기, $x_{ij}$는 예제 $i$의 feature $j$, $\mu_j$와 $\sigma_j^2$는 feature $j$의 batch 평균과 variance다. variance는 $B - 1$이 아니라 $B$로 나눈다. $\epsilon$은 수치 안정을 위해 variance에 더하는 작은 상수다 [@Ioffe2015]. $\gamma_j$와 $\beta_j$는 feature마다 학습되는 scale과 shift이고, 원래 model parameter와 함께 학습된다 [@Ioffe2015]. Ioffe·Szegedy는 batch 크기를 $m$으로 쓴다.

feature 하나, batch 4개로 손 계산을 해 본다. 값이 $[1, 2, 3, 6]$이면 평균은 3, variance는 $(4 + 1 + 0 + 9)/4 = 3.5$, 그 제곱근은 1.8708이다. $\epsilon$을 무시하면 다음과 같고, $\hat{x}$의 평균은 0, variance는 1이다.

$$\hat{x} = [-1.069,\ -0.5345,\ 0,\ 1.6036]$$

PyTorch 기본값 $\epsilon = 10^{-5}$를 넣어도 넷째 자리까지 같다. $\gamma = 2$, $\beta = 1$이면 출력은 다음과 같고 평균 1, standard deviation 2가 된다.

$$y = [-1.1381,\ -0.069,\ 1,\ 4.2071]$$


normalize만 하지 않고 $\gamma$·$\beta$를 두는 까닭이 있다. 층의 입력을 normalize만 하면 그 층이 나타낼 수 있는 것이 바뀔 수 있다 [@Ioffe2015]. 예를 들어 sigmoid(시그모이드)의 입력을 normalize하면 입력이 sigmoid의 linear 영역에 갇힌다 [@Ioffe2015]. 평균 0, variance 1로 normalize한 값은 0 근처에 모인다. sigmoid는 −1과 1 사이에서 0에서의 접선 $1/2 + x/4$와의 차이가 0.019를 넘지 않는 거의 직선이다([4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)). 그래서 이 구간에서는 nonlinearity가 거의 일하지 않는다. 그래서 activation마다 $\gamma$·$\beta$를 두어 변환이 identity도 나타낼 수 있게 하고, $\gamma = \sqrt{\mathrm{Var}[x]}$, $\beta = \mathrm{E}[x]$로 두면 원래 activation을 되찾는다 [@Ioffe2015]. 위의 예에서 $\gamma = 1.8708$, $\beta = 3$이면 $y = [1, 2, 3, 6]$이다. Goodfellow 등은 이 새 parametrization이 예전과 같은 함수 집합을 나타내지만 학습 dynamics가 다르다고 설명한다 [@Goodfellow2016]. 예전에는 출력의 평균이 아래 layer parameter들의 복잡한 상호작용으로 정해졌지만, 이제는 $\beta$ 하나로 정해진다 [@Goodfellow2016].

**앞 layer의 bias는 필요 없다.** batch normalization을 $\mathbf{W}\mathbf{u} + \mathbf{b}$에 걸면 $\mathbf{b}$의 효과는 평균 빼기로 지워지므로 $\mathbf{b}$를 없앨 수 있고, 그 역할은 $\beta$가 맡는다 [@Ioffe2015]. 그래서 BatchNorm 바로 앞의 `nn.Linear`는 `bias=False`로 만들어도 된다. §4.5의 코드가 그렇게 했다.

PyTorch의 `nn.BatchNorm1d`도 같은 식을 계산한다. 평균과 standard deviation은 mini-batch에 걸쳐 feature마다 구하고, $\gamma$·$\beta$는 크기가 feature 수인 학습 parameter vector(벡터)이며 기본 초기값은 $\gamma = 1$, $\beta = 0$이다 [@PyTorch2026g]. `eps`의 기본값은 $10^{-5}$, $\gamma$·$\beta$를 둘지 정하는 `affine`의 기본값은 True다 [@PyTorch2026g].

### 4.2 학습 모드와 eval 모드

학습 때 쓰는 batch 통계는 같은 batch에 든 다른 예제에 따라 달라진다. Ioffe·Szegedy는 mini-batch에 기대는 normalization이 학습을 효율적으로 하지만 inference에서는 필요하지도 바람직하지도 않고, inference 출력은 입력에만 결정적으로 기대야 한다고 쓴다 [@Ioffe2015]. 그래서 학습이 끝나면 mini-batch 통계 대신 population 통계로 normalize한다 [@Ioffe2015]. population 통계 대신 moving average(이동 평균)를 쓰면 학습하는 동안에도 모델의 accuracy를 따라갈 수 있다 [@Ioffe2015].

PyTorch는 기본 설정에서 학습 중 구한 평균과 variance의 running 추정을 유지하고 evaluation 때 그것으로 normalize한다 [@PyTorch2026g]. running 통계는 forward마다 다음처럼 고친다 [@PyTorch2026g].

$$\hat{\mu} \leftarrow (1 - \text{momentum})\,\hat{\mu} + \text{momentum}\cdot\mu_{\mathcal{B}}$$

$\hat{\mu}$는 running 추정, $\mu_{\mathcal{B}}$는 지금 batch의 통계, `momentum`의 기본값은 0.1이다 [@PyTorch2026g]. variance도 같은 식으로 고친다. 이 `momentum`은 [4.5장 §2](04-05-optimizers-learning-rate.md#2-momentum)의 optimizer momentum(모멘텀)과 다른 것이다 [@PyTorch2026g]. 식의 모양은 4.5장의 exponential moving average(지수 이동 평균)이고, 새 값의 비중이 `momentum`이다. variance는 두 곳에서 다르게 계산한다. 학습 때 forward의 normalize에는 $B$로 나눈 biased 추정을 쓰고, running 통계에 저장하는 값은 $B - 1$로 나눈 unbiased 추정이다 [@PyTorch2026g]. $B$로 나누면 그 값의 expectation이 참 variance의 $(B - 1)/B$배로 작아지고(biased), $B - 1$로 나누면 참 variance와 같아진다(unbiased). $(B - 1)/B$는 $B = 2$면 0.5, $B = 8$이면 0.875다. Ioffe·Szegedy도 inference에 쓰는 variance로 unbiased 추정을 쓴다 [@Ioffe2015]. §4.1의 batch가 처음 들어오면 running 평균은 0에서 $0.9 \times 0 + 0.1 \times 3 = 0.3$이 되고, running variance는 1에서 unbiased variance $14/3 = 4.6667$을 섞어 1.3667이 된다.

직접 짜서 두 모드 모두 `nn.BatchNorm1d`와 대조한다.

```python
import torch
from torch import nn

def my_bn(X, run_mean, run_var, gamma, beta, training, momentum=0.1, eps=1e-5):
    if training:                                        # batch 축(0)으로 feature마다
        mean, var = X.mean(0), X.var(0, correction=0)
        run_mean.mul_(1 - momentum).add_(momentum * mean)
        run_var.mul_(1 - momentum).add_(momentum * X.var(0, correction=1))
    else:                                               # 저장해 둔 running 통계
        mean, var = run_mean, run_var
    return (X - mean) / torch.sqrt(var + eps) * gamma + beta

torch.manual_seed(0)
bn, rm, rv = nn.BatchNorm1d(3), torch.zeros(3), torch.ones(3)
for _ in range(3):                                      # 학습 모드로 batch 셋
    X = torch.randn(8, 3) * 2 + 5                       # (B, D) = (8, 3)
    print((my_bn(X, rm, rv, bn.weight, bn.bias, True) - bn(X)).abs().max().item())
print((rm - bn.running_mean).abs().max().item(), (rv - bn.running_var).abs().max().item())
bn.eval()
print((my_bn(X, rm, rv, bn.weight, bn.bias, False) - bn(X)).abs().max().item(), rm)
```

```text
4.76837158203125e-07
2.384185791015625e-07
4.76837158203125e-07
1.1920928955078125e-07 1.1920928955078125e-07
4.76837158203125e-07 tensor([1.3619, 1.4015, 1.2960])
```

학습 모드의 세 batch에서 출력의 최대 차이는 $4.8 \times 10^{-7}$ 이하, running 평균과 running variance의 차이는 $1.2 \times 10^{-7}$이었다. float32의 반올림만큼이다. 넷째 줄은 eval 모드의 비교로, 역시 $4.8 \times 10^{-7}$이다. running 평균은 데이터의 평균 5가 아니라 1.3~1.4다. 0에서 시작해 batch 셋만 섞었기 때문이다. 처음 batch 셋 동안 running 평균에 들어간 비중은 $1 - 0.9^3 = 0.271$뿐이다. 학습을 충분히 하기 전에 eval 모드로 재면 이렇게 덜 따라온 통계로 normalize한다.

inference 때는 평균과 variance가 고정되므로 normalization은 activation마다 scale과 shift가 하나씩인 affine 변환이고, $\gamma$·$\beta$와 합쳐 affine 변환 하나로 바꿀 수 있다 [@Ioffe2015]. PyTorch의 두 설정도 알아 둔다. `momentum=None`이면 running 통계로 단순 평균(cumulative moving average)을 쓴다 [@PyTorch2026g]. `track_running_stats=False`면 running 추정을 두지 않고 evaluation 때도 batch 통계를 쓴다 [@PyTorch2026g].

### 4.3 출력이 batch의 다른 예제에 기댄다

BatchNorm의 출력은 그 학습 예제뿐 아니라 같은 mini-batch의 다른 예제에도 기댄다 [@Ioffe2015]. 예제 하나를 다른 예제들과 무작위로 묶어 여러 번 넣고, 그 예제의 출력이 얼마나 흔들리는지 잰다.

```python
import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(1000, 3) * 2 + 5                        # 예제 1000개, feature 3개
bn = nn.BatchNorm1d(3)
with torch.no_grad():
    for B in (2, 8, 64):                                # 예제 0을 다른 예제 B - 1개와 묶는다
        outs = [bn(torch.cat([X[:1], X[1 + torch.randperm(999)[:B - 1]]]))[0, 0] for _ in range(500)]
        print(B, round(torch.stack(outs).std().item(), 4), torch.stack(outs)[:4].numpy().round(3))
    bn.eval()
    outs = [bn(torch.cat([X[:1], X[1 + torch.randperm(999)[:63]]]))[0, 0] for _ in range(500)]
    print("eval", torch.stack(outs).std().item())
    try:
        bn.train()(X[:1])                               # 학습 모드에서 batch 1
    except ValueError as e:
        print(e)
```

```text
2 0.6407 [-1.  1. -1. -1.]
8 0.3951 [-1.404 -1.162 -0.572 -0.465]
64 0.1493 [-1.02  -1.113 -1.092 -1.083]
eval 1.1932867494124366e-07
Expected more than 1 value per channel when training, got input size torch.Size([1, 3])
```

같은 예제의 출력이 500번 동안 흔들린 standard deviation은 $B = 2$에서 0.6407, 8에서 0.3951, 64에서 0.1493이었다. batch가 작을수록 batch 평균과 variance가 그때그때 뽑힌 예제에 따라 크게 달라지기 때문이다. $B = 2$의 출력은 $-1$ 아니면 1이다. 두 값 $a$, $b$의 평균은 $(a + b)/2$이고 variance는 $((a - b)/2)^2$이라, $\epsilon$을 무시하면 다음이 된다.

$$\hat{x}_1 = \frac{a - (a + b)/2}{|a - b|/2} = \pm 1$$

$a = 3$, $b = 7$이면 $\hat{x} = -1$과 1이다. batch 2에서 BatchNorm의 출력은 「같이 묶인 예제보다 큰가 작은가」만 남긴다. eval 모드에서는 running 통계를 쓰므로 같은 예제의 출력이 묶인 예제와 상관없이 같았다($1.2 \times 10^{-7}$은 반올림 차이다). 학습 모드에서 batch 1을 넣으면 PyTorch는 channel마다 값이 하나보다 많아야 한다는 오류를 낸다.

이 의존 때문에 batch가 작으면 문제가 된다. Ba 등은 batch normalization의 효과가 mini-batch 크기에 기대고 recurrent neural network(RNN, 순환 신경망)에 어떻게 쓸지 분명하지 않다고 지적한다 [@Ba2016]. Wu·He는 batch가 작아지면 batch 통계 추정이 부정확해져 BatchNorm의 error가 빠르게 커진다고 쓴다 [@Wu2018]. §5의 layer normalization과 group normalization(GroupNorm, 그룹 정규화)이 이 문제를 피하는 방법이다.

### 4.4 이미지에서는 channel마다 (B, H, W)로

convolution 층의 출력은 `(B, C, H, W)`다. `C`는 channel 수, `H`와 `W`는 이미지의 세로와 가로 크기다. convolution 층은 channel마다 작은 창의 같은 weight를 이미지의 모든 위치에 적용하고, channel 하나가 내는 $H \times W$ 값의 묶음을 feature map이라 한다([5.1장 §3](../part05-architectures/05-01-cnn.md#3-channel과-feature-map)). PyTorch 문서는 batch 축을 `N`으로 쓴다. Ioffe·Szegedy는 convolution 층에서 같은 feature map의 다른 위치가 같은 방식으로 normalize되도록 mini-batch와 공간 위치 전체에 걸쳐 함께 normalize한다 [@Ioffe2015]. batch 크기가 $B$이고 feature map이 $H \times W$면 유효 mini-batch 크기는 $B \cdot H \cdot W$다 [@Ioffe2015]. $\gamma$·$\beta$는 activation마다가 아니라 feature map마다 한 쌍을 학습한다 [@Ioffe2015]. PyTorch의 `nn.BatchNorm2d`도 4차원 입력에서 channel마다 `(B, H, W)` 조각으로 통계를 구하고, $\gamma$·$\beta$의 크기는 `C`다 [@PyTorch2026g]. `nn.BatchNorm1d`에 길이 축 `L`이 붙은 `(B, C, L)`을 넣으면 channel마다 `(B, L)` 조각으로 통계를 구한다 [@PyTorch2026g].

```python
import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(4, 3, 5, 5) * 3 + 1                     # (B, C, H, W)
bn = nn.BatchNorm2d(3)                                  # channel 수 C = 3
mean = X.mean(dim=(0, 2, 3), keepdim=True)              # channel마다 B·H·W = 100개의 평균
var = X.var(dim=(0, 2, 3), keepdim=True, correction=0)
mine = (X - mean) / torch.sqrt(var + bn.eps)
print(tuple(mean.shape), (mine - bn(X)).abs().max().item())
print([tuple(p.shape) for p in bn.parameters()], tuple(bn.running_mean.shape))
```

```text
(1, 3, 1, 1) 4.76837158203125e-07
[(3,), (3,)] (3,)
```

batch·세로·가로의 세 축(0, 2, 3)으로 평균을 내자 channel마다 하나씩 평균 3개가 남았고, `nn.BatchNorm2d`와 $4.8 \times 10^{-7}$만큼 달랐다. 평균 하나에 $4 \times 5 \times 5 = 100$개의 값이 들어간다. $\gamma$·$\beta$와 running 평균도 channel마다 하나씩 `(3,)`이다. ResNet 같은 convolutional neural network(CNN, 합성곱 신경망)에서 이 layer를 쓰는 모습은 [5.2장](../part05-architectures/05-02-vgg-resnet.md#51-basic-block과-bn의-자리)에서 본다.

### 4.5 parameter와 buffer

BatchNorm에는 학습으로 정해지는 값이 두 종류 있다. $\gamma$·$\beta$는 loss의 gradient로 optimizer가 고친다. running 평균과 running variance는 gradient와 상관없이 학습 모드의 forward가 고친다. PyTorch는 뒤의 것을 buffer로 둔다. buffer는 model parameter로 보지 않을 상태를 등록하는 데 쓰고, BatchNorm의 `running_mean`이 그 예다 [@PyTorch2026d]. buffer는 기본적으로 persistent여서 parameter와 함께 저장된다 [@PyTorch2026d]. `state_dict()`는 module의 상태 전체를 담은 dict를 돌려주고, parameter와 persistent buffer가 모두 들어간다 [@PyTorch2026d]. `named_buffers()`는 buffer의 이름과 buffer를 함께 낸다 [@PyTorch2026d].

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(4, 3, bias=False), nn.BatchNorm1d(3), nn.ReLU(), nn.Linear(3, 1))
for name, p in model.named_parameters():
    print("parameter", name, tuple(p.shape))
for name, b in model.named_buffers():
    print("buffer   ", name, tuple(b.shape), b.requires_grad)
print(list(model.state_dict().keys()))
for p in model.parameters():
    p.requires_grad_(False)                             # parameter를 모두 고정해도
model(torch.randn(8, 4) + 2)                            # 학습 모드 forward 한 번, optimizer 없음
print(model[1].running_mean, model[1].num_batches_tracked)
```

```text
parameter 0.weight (3, 4)
parameter 1.weight (3,)
parameter 1.bias (3,)
parameter 3.weight (1, 3)
parameter 3.bias (1,)
buffer    1.running_mean (3,) False
buffer    1.running_var (3,) False
buffer    1.num_batches_tracked () False
['0.weight', '1.weight', '1.bias', '1.running_mean', '1.running_var', '1.num_batches_tracked', '3.weight', '3.bias']
tensor([-0.1019,  0.0691, -0.0318]) tensor(1)
```

PyTorch는 $\gamma$를 `weight`, $\beta$를 `bias`라는 이름으로 둔다. 둘은 `named_parameters()`에 나오므로 `model.parameters()`를 받은 optimizer가 고친다. `running_mean`·`running_var`·`num_batches_tracked`는 `named_buffers()`에만 나오고 `requires_grad`가 False다. optimizer는 buffer를 받지 않는다. 그런데도 `state_dict()`에는 parameter와 buffer가 모두 들어 있다. 마지막 두 줄은 parameter를 모두 고정하고 optimizer 없이 학습 모드로 forward만 한 번 한 것이다. running 평균이 0에서 바뀌었고 `num_batches_tracked`가 1이 되었다. buffer는 학습 모드의 forward가 고친다.

이 구분은 뒤 장에서 쓰인다. checkpoint에 `state_dict()`를 저장하면 buffer도 함께 저장되고, buffer를 빠뜨리면 eval 모드의 출력이 달라진다([4.10장 §1.1](04-10-checkpoints-selection.md#11-이어-학습용과-배포용)). pre-trained model(사전학습 모델)의 일부를 고정하고 fine-tuning(파인튜닝)할 때 parameter의 `requires_grad`를 끄더라도, 학습 모드로 forward하면 BatchNorm의 running 통계는 계속 바뀐다([6.4장 §3.3](../part06-computer-vision/06-04-backbone-neck-head.md#33-고정한다는-것), 9.1장). [4.2장 §6.3](04-02-neurons-mlp.md#63-직접-구현과-대조)의 `state_dict()`에 parameter만 있었던 것은 그 module에 buffer가 없었기 때문이다.

### 4.6 왜 돕나: 설명이 갈린다

batch normalization이 학습을 돕는다는 보고가 있지만, 왜 돕는지는 문헌마다 다르다.

**원 논문의 설명.** Ioffe·Szegedy는 학습 중 앞 층의 parameter가 바뀌어 각 층 입력의 distribution(분포)이 바뀌는 현상을 internal covariate shift라 부르고, 이것이 낮은 learning rate와 조심스러운 초기화를 요구해 학습을 느리게 한다고 주장했다 [@Ioffe2015]. batch normalization은 이것을 줄이려고 제안되었다. 원 논문은 batch normalization이 훨씬 높은 learning rate를 쓰게 하고, 초기화에 덜 신경 쓰게 하며, 어떤 경우 dropout을 불필요하게 한다고 보고했다 [@Ioffe2015]. 당시 최고 수준의 image classification(이미지 분류) 모델에 넣자 같은 accuracy에 학습 step이 14배 적게 들었다 [@Ioffe2015]. 이 수치는 ImageNet에서 Inception과, batch normalization을 넣은 BN-x5가 72.2% accuracy에 닿는 step을 비교한 것이다.

**다른 설명.** Santurkar 등은 층 입력 distribution의 안정성이 BatchNorm의 성공과 거의 관계가 없다고 주장한다 [@Santurkar2018]. 실험에서 BatchNorm 층 뒤에 step마다 바뀌는, 평균이 0이 아니고 variance가 1이 아닌 noise를 넣어 일부러 distribution을 흔들었다 [@Santurkar2018]. 그래도 보통 BatchNorm network와 성능 차이가 거의 없었고, 둘 다 BatchNorm이 없는 network보다 훨씬 나았다 [@Santurkar2018]. 이 실험은 CIFAR-10의 VGG에서 했다. 저자들은 BatchNorm이 optimization landscape(parameter에 따라 loss가 그리는 면)를 훨씬 매끄럽게 하고, 그 매끄러움이 gradient를 더 예측 가능하고 안정되게 해 학습을 빠르게 한다고 설명한다 [@Santurkar2018]. 이 효과는 BatchNorm에만 있는 것이 아니라 다른 normalization 기법도 비슷하거나 때로 더 강하게 보였다고 쓴다 [@Santurkar2018].

**구조에서 나오는 성질.** 두 설명과 별개로 식에서 바로 나오는 성질도 있다. Goodfellow 등은 평균과 standard deviation을 구하고 normalize하는 연산까지 거쳐 backpropagation(역전파)으로 gradient를 구한다는 점을 짚는다 [@Goodfellow2016]. 그래서 unit의 평균이나 standard deviation만 키우는 변경은 normalize가 그 효과를 지우고, gradient에서 그 방향의 성분은 0이 되어 gradient가 그쪽을 가리키지 않는다 [@Goodfellow2016]. Ioffe·Szegedy는 scalar(스칼라) $a$에 대해 BatchNorm의 출력이 weight를 $a$배 해도 같으므로 층을 지나는 backpropagation이 parameter의 scale에 영향을 받지 않는다고 보인다 [@Ioffe2015]. §4.1의 손 계산에서도 $[1, 2, 3, 6]$을 10배 한 $[10, 20, 30, 60]$은 평균 30, standard deviation 18.708로 같은 $\hat{x}$가 된다. 같은 절에서 Ioffe·Szegedy는 weight를 $a$배 하면 그 weight에 대한 gradient는 $1/a$배가 되므로, 큰 learning rate로 weight가 커져도 gradient가 따라 커지지 않고 batch normalization이 parameter의 성장을 안정시킨다고 쓴다 [@Ioffe2015].

**regularization 효과.** 원 논문은 BN-Inception에서 dropout을 빼자 validation accuracy가 올랐다고 보고하고, 한 예제의 activation이 같은 mini-batch에 무작위로 뽑힌 예제들에 영향을 받으므로 batch normalization이 dropout과 비슷한 regularization 이득을 준다고 추측했다 [@Ioffe2015]. 같은 실험에서 L2 weight regularization을 5분의 1로 줄였고 그것이 held-out validation accuracy를 높였다 [@Ioffe2015]. 그러면서도 batch normalization의 regularization 성질은 더 연구가 필요하다고 결론에 적었다 [@Ioffe2015]. Goodfellow 등은 batch normalization의 주 목적은 optimization 개선이지만 학습 때 hidden unit에 들어가는 noise(더하는 noise와 곱하는 noise)가 regularization 효과를 낼 수 있고, 때로 dropout을 불필요하게 한다고 쓴다 [@Goodfellow2016]. Wu·He도 batch 통계의 확률적 불확실성이 generalization에 도움이 되는 regularizer 역할을 한다고 쓴다 [@Wu2018]. §4.3에서 잰 출력의 흔들림이 그 noise다.

> **주의** batch normalization이 왜 학습을 돕는지는 하나로 정리되지 않았다. internal covariate shift를 줄인다는 원 논문의 설명, landscape를 매끄럽게 한다는 Santurkar 등의 설명, batch 통계의 noise가 regularization이 된다는 설명이 서로 다른 실험 조건에서 나왔다. 확실한 것은 식이 하는 일(batch 축으로 normalize하고 $\gamma$·$\beta$로 되돌린다)과 그 결과(출력이 batch에 기대고, 학습과 eval의 계산이 다르다)다.

## 5. layer normalization

### 5.1 예제 하나 안에서 normalize한다

Ba 등의 layer normalization은 normalization에 쓰는 평균과 variance를 batch가 아니라 한 학습 예제 안에서, 한 층의 neuron들에 들어가는 summed input, 곧 [4.2장 §2](04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 pre-activation $\mathbf{z}$ 전체로 구한다 [@Ba2016]. 그래서 한 층의 hidden unit은 모두 같은 평균과 variance를 쓰고, 학습 예제마다 다른 평균과 variance를 쓴다 [@Ba2016]. batch normalization처럼 neuron마다 학습되는 bias와 gain을 두며, normalization 뒤·nonlinearity 앞에 적용한다 [@Ba2016]. gain과 bias는 BatchNorm의 $\gamma$·$\beta$에 해당한다.

계산에 batch가 들어가지 않으므로 두 가지가 따라온다. batch normalization과 달리 layer normalization은 학습 때와 test 때 정확히 같은 계산을 한다 [@Ba2016]. mini-batch 크기에 제약이 없어 batch 크기 1의 순수 online 학습에도 쓸 수 있다 [@Ba2016]. RNN에는 time step마다 normalization 통계를 따로 구해 쉽게 적용할 수 있다 [@Ba2016].

PyTorch의 `nn.LayerNorm`은 `normalized_shape`로 준 마지막 몇 개 축에서 평균과 standard deviation을 구한다 [@PyTorch2026g]. 정수 하나를 주면 마지막 축 하나로 normalize한다 [@PyTorch2026g]. 문서의 natural language processing(NLP, 자연어 처리) 예는 `(batch, sentence_length, embedding_dim)` 입력에 `nn.LayerNorm(embedding_dim)`을 건다 [@PyTorch2026g]. 이 책의 `(B, T, D)`로 쓰면 token(토큰) 위치마다 `D`개 값으로 평균 하나를 구하므로 평균은 $B \cdot T$개다. 학습 parameter도 다르다. BatchNorm은 channel마다 scalar scale과 bias를 쓰지만 LayerNorm은 `elementwise_affine`으로 원소마다 scale과 bias를 쓰고, 그 shape는 `normalized_shape`이며 초기값은 1과 0이다 [@PyTorch2026g]. LayerNorm은 학습 모드와 evaluation 모드 모두에서 입력 데이터로 구한 통계를 쓴다 [@PyTorch2026g].

![BatchNorm1d·BatchNorm2d·LayerNorm이 평균 하나를 구하는 값](../figures/04-06-norm-axes.svg)

그림: 주황 칸이 평균과 variance 하나를 함께 구하는 값의 묶음이다. ①은 feature마다 batch의 $B$개 값, ②는 channel마다 모든 예제의 모든 위치($B \cdot H \cdot W$개 값), ③은 예제 하나의 위치 하나에서 $D$개 값이다.

Transformer에서 LayerNorm을 어디에 두는지(pre-norm과 post-norm)는 [5.6장 §4](../part05-architectures/05-06-transformer.md#4-pre-norm과-post-norm), 평균을 빼지 않고 크기만 맞추는 RMSNorm은 [7.5장 §2](../part07-language-models/07-05-modern-llm-architecture.md#21-평균을-빼지-않는다)에서 본다. LayerNorm이 모든 구조에서 BatchNorm만큼 잘 되는 것은 아니다. Ba 등의 convolutional network 예비 실험에서 layer normalization은 normalization이 없는 기준보다 빨랐지만 batch normalization이 더 나았다 [@Ba2016]. 저자들은 convolution 층에서 이미지 가장자리 근처의 hidden unit이 드물게 켜져 같은 층의 다른 unit과 통계가 크게 다르므로, 층의 unit이 비슷하게 기여한다는 가정이 맞지 않는다고 설명한다 [@Ba2016].

### 5.2 직접 구현과 group normalization

```python
import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(2, 5, 8) * 3 + 1                        # (B, T, D)
ln = nn.LayerNorm(8)                                    # 마지막 축 D = 8로
mean = X.mean(dim=-1, keepdim=True)                     # 예제·위치마다 하나
var = X.var(dim=-1, keepdim=True, correction=0)
mine = (X - mean) / torch.sqrt(var + ln.eps) * ln.weight + ln.bias
print(tuple(mean.shape), mean.numel(), (mine - ln(X)).abs().max().item())
out_train = ln(X)
ln.eval()
print((ln(X) - out_train).abs().max().item(), [n for n, _ in ln.named_buffers()])
I = torch.randn(4, 6, 5, 5)                             # (B, C, H, W)
gn, ln2 = nn.GroupNorm(1, 6), nn.LayerNorm([6, 5, 5])   # group 1개 = channel 전체
print((gn(I) - ln2(I)).abs().max().item())
```

```text
(2, 5, 1) 10 2.384185791015625e-07
0.0 []
4.76837158203125e-07
```

`(2, 5, 8)`의 마지막 축으로 평균을 내자 shape `(2, 5, 1)`, 곧 $B \cdot T = 10$개가 나왔고, `nn.LayerNorm`과 $2.4 \times 10^{-7}$만큼 달랐다. 학습 모드와 eval 모드의 출력은 차이가 0.0으로 같았고, buffer는 없었다. BatchNorm과 달리 저장해 둘 running 통계가 없다.

Wu·He의 group normalization은 channel을 group으로 나누고 group마다 평균과 variance를 구해 normalize하며, 계산이 batch 크기와 무관하다 [@Wu2018]. group 수 $G$는 미리 정하는 hyperparameter이고 논문의 기본값은 32다 [@Wu2018]. $G = 1$이면 layer normalization이 되고, group마다 channel이 하나면 instance normalization이 된다 [@Wu2018]. 위 코드의 마지막 줄이 $G = 1$인 `nn.GroupNorm`과 channel·세로·가로 셋으로 normalize하는 `nn.LayerNorm([C, H, W])`를 비교한 것이고, 차이는 $4.8 \times 10^{-7}$이었다. `nn.GroupNorm`은 channel 수가 group 수로 나누어떨어져야 하고, $\gamma$·$\beta$는 channel마다 두며, 학습·evaluation 모드 모두 입력의 통계를 쓴다 [@PyTorch2026g]. Wu·He는 ImageNet의 ResNet-50에서 graphics processing unit(GPU, 그래픽 처리 장치)당 batch 크기 2일 때 GroupNorm의 error rate(오류율)가 BatchNorm보다 10.6 percentage point 낮았고(BatchNorm 34.7%, GroupNorm 24.1%), 흔한 batch 크기에서는 BatchNorm과 비슷했다고 보고한다 [@Wu2018].

> **핵심** BatchNorm은 batch 축으로, LayerNorm은 예제 하나 안의 feature 축으로 normalize한다. 그래서 BatchNorm의 출력은 batch에 기대고 학습과 eval의 계산이 다르지만, LayerNorm은 batch와 상관없고 두 모드의 계산이 같다.

## 6. weight decay는 어느 parameter에 거나

### 6.1 되짚기

[3.5장 §5.2](../part03-ml-basics/03-05-overfitting-generalization.md#52-regularization과-weight-decay)는 loss에 weight 제곱합의 $\lambda$배를 더하는 weight decay가 polynomial의 weight를 작게 해 test error를 낮추는 것을 보았다. Goodfellow 등도 이 L2 parameter norm(노름) penalty를 흔히 weight decay라 부른다고 쓴다 [@Goodfellow2016]. [4.5장 §4](04-05-optimizers-learning-rate.md#4-adamw-weight-decay를-분리한다)는 이 penalty가 momentum 없는 stochastic gradient descent(SGD, 확률적 경사 하강법)에서는 매 step weight를 일정 비율로 줄이는 것과 같지만 Adam에서는 다르다는 것을 보았다. Loshchilov·Hutter의 정리대로 L2 regularization과 weight decay는 SGD에서는 (learning rate로 다시 맞추면) 같지만 Adam 같은 adaptive gradient 알고리즘에서는 같지 않다 [@Loshchilov2019]. 그래서 AdamW는 weight decay를 gradient 계산과 떼어 둔다. 이 절은 neural network의 어느 parameter에 weight decay를 거는지를 본다.

### 6.2 bias와 normalization parameter

Goodfellow 등은 neural network에서 보통 각 층 affine 변환의 weight에만 norm penalty를 걸고 bias는 regularize하지 않는다고 쓴다 [@Goodfellow2016]. 까닭은 bias가 weight보다 적은 데이터로도 정확히 맞춰진다는 데 있다 [@Goodfellow2016]. weight 하나는 두 변수의 상호작용을 정하므로 여러 조건에서 두 변수를 다 관찰해야 잘 맞지만, bias는 한 변수만 다루므로 regularize하지 않아도 variance가 크게 늘지 않는다 [@Goodfellow2016]. 오히려 bias parameter를 regularize하면 상당한 underfitting이 생길 수 있다 [@Goodfellow2016]. 3.5장의 코드가 bias를 penalty에서 뺀 것도 같은 방향이다.

normalization layer의 $\gamma$·$\beta$는 문서마다 다르게 다룬다.

> **표준과 관례** 어느 parameter에서 weight decay를 빼는지는 출처마다 범위가 다르다. (1) Goodfellow 등은 bias를 빼는 것을 neural network의 보통 방식으로 쓴다 [@Goodfellow2016]. (2) Goyal 등은 ImageNet의 ResNet-50을 학습하며 weight decay $\lambda = 0.0001$을 쓰되, 학습되는 BatchNorm의 $\gamma$·$\beta$에는 weight decay를 걸지 않았다 [@Goyal2017]. (3) Hugging Face Transformers의 `Trainer`는 weight decay를 걸 parameter 이름을 고를 때 LayerNorm 계열 층과, 이름에 bias나 norm이 든 parameter를 뺀다 [@HuggingFace2026h]. `TrainingArguments`의 `weight_decay`(기본 0)도 bias와 LayerNorm parameter에서는 자동으로 빠진다 [@HuggingFace2026h]. (4) PyTorch의 optimizer는 스스로 고르지 않는다. `torch.optim` 문서는 `parameters()`가 bias처럼 다른 penalty를 원할 수 있는 parameter까지 모두 내므로, 이름에 bias가 든 parameter를 따로 param group으로 묶어 `weight_decay`를 0으로 주는 예를 든다 [@PyTorch2026c]. `torch.optim.AdamW`의 `weight_decay` 기본값은 0.01이고, param group으로 나누지 않으면 넘긴 parameter 전체에 같은 값이 걸린다 [@PyTorch2026f]. bias를 빼는 까닭은 Goodfellow 등이 설명하지만, normalization parameter를 빼는 까닭을 설명한 1차 출처는 이 책이 확인하지 못했다. 쓰는 코드나 논문의 설정을 그대로 따르고, 바꿀 때는 validation set으로 확인한다.

### 6.3 param group으로 나누기

[4.5장 §6.4](04-05-optimizers-learning-rate.md#64-param-group-parameter마다-다른-설정)의 param group으로 weight matrix와 나머지를 나눈다. module의 종류를 보고 normalization layer가 아닌 module의 `weight`만 decay group에 넣는다.

```python
import torch
from torch import nn

NORMS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)
model = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.ReLU(), nn.Linear(32, 4))
decay, no_decay = [], []
for module in model.modules():
    for name, p in module.named_parameters(recurse=False):
        if name == "weight" and not isinstance(module, NORMS):
            decay.append(p)                             # Linear의 weight matrix
        else:
            no_decay.append(p)                          # bias와 normalization의 γ·β
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}], lr=1e-3)
for g in opt.param_groups:
    print(g["weight_decay"], [tuple(p.shape) for p in g["params"]], sum(p.numel() for p in g["params"]))
```

```text
0.1 [(32, 16), (4, 32)] 640
0.0 [(32,), (32,), (32,), (4,)] 100
```

decay group에는 두 `nn.Linear`의 weight matrix `(32, 16)`과 `(4, 32)`가 들어갔고 parameter는 640개다. 나머지 group에는 첫 Linear의 bias `(32,)`, LayerNorm의 $\gamma$·$\beta$ `(32,)` 둘, 마지막 Linear의 bias `(4,)`가 들어갔다. `named_parameters(recurse=False)`는 그 module이 직접 가진 parameter만 내므로 parameter마다 한 번씩만 센다. LayerNorm의 $\gamma$도 이름이 `weight`이므로, 이름만 보고 `weight`를 고르면 normalization의 $\gamma$가 decay group에 섞인다. module의 종류를 함께 보는 까닭이다. 이 코드가 고르는 것은 위 「표준과 관례」의 (2)·(3)에 가까운 설정이다.

### 6.4 실험: weight decay의 세기

[4.5장 §6.2](04-05-optimizers-learning-rate.md#62-같은-문제에서-비교)의 실험에서 AdamW의 기본 weight decay 0.01은 거의 차이를 내지 않았다. 그 실험은 학습 데이터 1,000개로 640 step만 돌렸고 overfitting이 거의 없었다. 이 절은 §2.4의 overfitting하는 실험에서 dropout 대신 weight decay를 건다. weight matrix에만 $\lambda$를 걸고 bias에는 걸지 않았다(§6.3). 나머지 설정은 §2.4와 같다.

| weight decay $\lambda$ | 끝 train loss | 끝 test loss | 끝 test accuracy | 끝 $\sum\lVert\mathbf{W}\rVert^2$ |
|---|---|---|---|---|
| 0 | 0.1666 ± 0.0078 | 1.1610 ± 0.0554 | 0.7311 ± 0.0052 | 3776 ± 275 |
| 0.01 | 0.1699 ± 0.0077 | 1.1348 ± 0.0500 | 0.7302 ± 0.0052 | 3679 ± 288 |
| 0.1 | 0.2001 ± 0.0105 | 0.9265 ± 0.0477 | 0.7374 ± 0.0092 | 3107 ± 215 |
| 1.0 | 0.4223 ± 0.0064 | 0.4878 ± 0.0097 | 0.7950 ± 0.0113 | 731 ± 36 |

PyTorch의 `AdamW`는 step마다 weight에 1 − learning rate × $\lambda$를 곱한다. 곧 learning rate × $\lambda$ × weight만큼 줄인다([4.5장 §4.3](04-05-optimizers-learning-rate.md#43-adamw)). loss의 gradient가 없다고 치면 3,000 step 동안 weight에 곱해지는 배율은 다음과 같다.

$$(1 - 0.001\lambda)^{3000} = 0.9704,\ 0.7408,\ 0.0497 \quad (\lambda = 0.01,\ 0.1,\ 1)$$

- **$\lambda = 0.01$은 이 학습에서도 약했다.** 3,000 step을 다 곱해도 0.97배라 weight 제곱합이 3776에서 3679로 조금 줄었을 뿐이고, 끝 test loss도 1.135로 거의 같았다.
- **$\lambda = 1.0$은 dropout $p = 0.5$만큼 효과가 컸다.** 끝 test loss는 0.488, test accuracy는 0.795로 §2.4의 $p = 0.5$(0.527, 0.788)와 비슷하거나 조금 나았다. weight 제곱합은 731로 가장 작았고, train loss는 0.422로 가장 높았다. [3.5장 §5.2](../part03-ml-basics/03-05-overfitting-generalization.md#52-regularization과-weight-decay)의 polynomial처럼, weight를 작게 해 맞추는 함수를 좁히고 training error를 조금 내주는 것이다.
- **바닥은 여기서도 같았다.** seed 평균 test loss의 최솟값은 네 조건 모두 epoch 60의 0.473~0.477이었다. $\lambda$가 클수록 바닥 뒤에 오르는 폭이 줄었다. $\lambda = 0.01$·0.1에서는 끝 test loss가 1.135·0.927까지 올랐고, $\lambda = 1.0$에서만 끝 값 0.488이 바닥 0.477 가까이에 머물렀다.

$\lambda$를 고르는 기준은 [3.5장 §5.3](../part03-ml-basics/03-05-overfitting-generalization.md#53-lambda는-어떻게-고르나)대로 validation set이다. 이 표는 효과의 크기를 보이려고 test set으로 쟀다. 같은 숫자 $\lambda$라도 SGD·Adam·AdamW에서 뜻이 다르므로([4.5장 §4.3](04-05-optimizers-learning-rate.md#43-adamw)의 「표준과 관례」), 다른 설정의 값을 옮길 때는 어느 optimizer의 값인지 확인한다.

> **핵심** neural network에서 weight decay는 보통 weight matrix에만 건다. bias는 적은 데이터로도 맞춰지므로 빼고, normalization layer의 $\gamma$·$\beta$도 빼는 설정이 흔하지만 도구마다 다르다. PyTorch optimizer는 넘긴 parameter 모두에 같은 값을 걸므로, 빼려면 param group으로 직접 나눈다.

## 7. 축과 모드로 정리

| 기법 | 하는 일 | 계산하는 단위 | 학습 parameter | buffer | 학습과 eval | batch에 기대나 |
|---|---|---|---|---|---|---|
| dropout | 원소를 확률 $p$로 0, 남은 값을 $1/(1-p)$배 | 원소마다 | 없음 | 없음 | eval에서는 그대로 통과 | 아니다 |
| data augmentation | 정답을 지키는 변환으로 학습 입력을 늘린다 | 예제마다, 모델 밖 | 없음 | 없음 | training set에만 | 아니다 |
| weight decay | weight를 일정 비율로 줄인다 | optimizer의 update | 없음 | 없음 | 학습에만 | 아니다 |
| BatchNorm1d | feature마다 batch 축으로 normalize | `(B, D)`의 열마다 $B$개 | $\gamma$·$\beta$ `(D,)` | running 평균·variance | 학습은 batch 통계, eval은 running 통계 | 그렇다 |
| BatchNorm2d | channel마다 normalize | channel마다 $B \cdot H \cdot W$개 | $\gamma$·$\beta$ `(C,)` | running 평균·variance | 학습은 batch 통계, eval은 running 통계 | 그렇다 |
| LayerNorm | 예제 하나 안에서 마지막 축으로 normalize | `(B, T, D)`의 위치마다 $D$개 | $\gamma$·$\beta$ `(D,)` | 없음 | 같다 | 아니다 |
| GroupNorm | channel group마다 normalize | group마다 $(C/G) \cdot H \cdot W$개 | $\gamma$·$\beta$ `(C,)` | 없음 | 같다 | 아니다 |

앞의 세 줄이 regularization, 뒤의 네 줄이 normalization layer다. 이 책에서는 BatchNorm을 [5.2장](../part05-architectures/05-02-vgg-resnet.md)의 ResNet block과 실험에서, LayerNorm과 dropout을 [5.6장 §3](../part05-architectures/05-06-transformer.md#3-residual-connectionlayernormdropout)의 Transformer에서, 이미지 augmentation을 [6.1장 §4](../part06-computer-vision/06-01-image-data.md#4-이미지-augmentation)에서 다시 쓴다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| regularization과 normalization | regularization은 generalization error를 줄이려는 학습의 수정이다(dropout, weight decay, augmentation). normalization은 값의 평균과 크기를 맞추는 변환이다(standardization, BatchNorm, LayerNorm). BatchNorm에 regularization 효과가 따라올 수 있다는 보고는 있지만 목적이 다르다(§4.6) |
| 입력 normalization과 normalization layer | 입력 normalization은 모델 밖의 전처리이고 통계를 training set에서 한 번 구해 고정한다. normalization layer는 모델 안에서 forward마다 layer 사이의 값을 normalize하고 학습되는 $\gamma$·$\beta$를 가진다 |
| dropout의 $p$와 남길 확률 | PyTorch의 `p`는 0으로 만들 확률이다. Srivastava 등과 Goodfellow 등의 $p$는 남길(포함할) 확률이다. 문헌의 0.8(입력)·0.5(hidden)는 PyTorch로 0.2·0.5다 |
| `model.eval()`과 `torch.no_grad()` | `eval()`은 dropout·BatchNorm의 동작을 평가용으로 바꾸고 gradient 기록은 그대로 둔다. `no_grad()`는 gradient 기록을 끄고 layer의 동작은 바꾸지 않는다. 평가할 때는 둘 다 쓴다 |
| BatchNorm의 eval을 잊는 버그 | 평가 때 `eval()`을 부르지 않으면 BatchNorm은 평가 batch의 통계로 normalize하고 running 통계도 평가 데이터로 고친다. 출력이 batch 구성에 따라 달라지고, 다음 평가에도 영향을 준다 |
| parameter와 buffer | parameter($\gamma$·$\beta$, weight)는 loss의 gradient로 optimizer가 고친다. buffer(running 평균·variance)는 학습 모드의 forward가 고치고 optimizer는 받지 않는다. 둘 다 `state_dict()`에 들어간다 |
| BatchNorm의 momentum과 optimizer의 momentum | BatchNorm의 `momentum`은 running 통계에서 새 batch 통계의 비중이다(기본 0.1). optimizer의 momentum은 지난 velocity(속도)를 남기는 비율이다([4.5장 §2](04-05-optimizers-learning-rate.md#2-momentum)) |
| data augmentation과 synthetic data | augmentation은 가진 예제를 정답이 바뀌지 않게 변환한 사본이다. synthetic data(합성 데이터)는 모델이나 프로그램으로 새로 만들어 낸 학습 데이터로, 12.4장에서 본다 |

## 정리

- regularization은 generalization error를 줄이려는 학습의 수정이고, normalization은 값의 평균과 크기를 맞추는 변환이다. 입력 normalization은 training set의 통계로 하는 모델 밖의 전처리이고, normalization layer는 모델 안에서 forward마다 동작한다. early stopping은 [4.10장 §3](04-10-checkpoints-selection.md#3-early-stopping)에서 보고, label smoothing은 [4.4장 §3.6](04-04-loss-functions.md#36-label-smoothing)에서 보았다.
- dropout은 학습 때 원소를 확률 $p$로 끄고 남은 값을 $1/(1-p)$배 해 expectation을 지키며, weight를 공유하는 많은 subnetwork의 ensemble을 어림한다. 직접 짠 dropout은 같은 난수에서 `nn.Dropout`과 같았다. noise가 섞인 데이터 100개의 2-256-256-1 MLP에서 $p = 0.5$는 끝 test loss를 1.161에서 0.527로 낮췄지만 test loss의 최솟값(약 0.47)은 낮추지 못했다.
- `model.eval()`은 dropout·BatchNorm을 평가 동작으로 바꿀 뿐 gradient를 끄지 않는다. gradient는 `torch.no_grad()`로 끈다.
- data augmentation은 정답을 지키는 변환으로 학습 입력을 늘리고 training set에만 건다. 원점에서의 거리로 class가 정해지는 데이터 50개에서 회전은 test accuracy를 0.947에서 0.967로 올렸다. 정답을 바꾸는 변환은 쓰지 않는다.
- BatchNorm은 batch 축으로 feature마다(이미지는 channel마다 `(B, H, W)`로) 평균과 variance를 구해 normalize하고 $\gamma$·$\beta$로 다시 크기를 정한다. 학습 때는 batch 통계로, eval 때는 running 통계로 normalize한다. 같은 예제의 출력이 batch 2에서는 $\pm 1$로 흔들렸고 batch 64에서는 standard deviation 0.15로 흔들렸다. $\gamma$·$\beta$는 parameter, running 통계는 buffer이고 둘 다 `state_dict()`에 든다. 왜 학습을 돕는지는 설명이 갈린다.
- LayerNorm은 예제 하나 안에서 마지막 축으로 normalize하므로 `(B, T, D)`에서 평균이 $B \cdot T$개이고, batch와 상관없이 학습과 eval의 계산이 같다. GroupNorm은 channel group마다 normalize하고, group이 하나면 LayerNorm과 같다.
- weight decay는 보통 weight matrix에만 걸고 bias는 뺀다. normalization의 $\gamma$·$\beta$를 빼는 설정은 도구마다 다르고, PyTorch에서는 param group으로 직접 나눈다. AdamW의 weight decay 1.0은 같은 실험에서 끝 test loss를 0.488로 낮췄고, 기본값 0.01은 3,000 step에도 거의 효과가 없었다.

## 확인 문제

1. PyTorch에서 `nn.Dropout(p=0.2)`를 학습 모드로 쓴다. 0이 되지 않은 원소에는 얼마를 곱하나? 이 배율이 없으면 eval 때 무엇이 어긋나나?
2. 입력이 `(B, D)`인 `nn.BatchNorm1d`가 든 모델을 batch 크기 1로 학습하려 한다. 무엇이 일어나나? §4.1의 식으로 계산하면 출력은 무엇이 되나? 대신 무엇을 쓸 수 있나?
3. `(B, T, D) = (32, 128, 512)`인 tensor에 `nn.LayerNorm(512)`를 건다. 평균을 몇 개 구하고, 평균 하나에는 몇 개의 값이 들어가나? 같은 수를 `(B, C, H, W) = (32, 64, 28, 28)`에 건 `nn.BatchNorm2d(64)`에 대해 답하라.
4. regularization의 예와 normalization의 예를 이 장에서 하나씩 들고, 각각 무엇을 바꾸는지 말하라.
5. dropout과 BatchNorm이 든 모델을 `model.eval()` 없이 test set에서 평가했다. 결과에 어떤 문제가 생기나?

<details>
<summary>답</summary>

1. $1/(1 - 0.2) = 1.25$를 곱한다. 원소의 80%가 남아 1.25배가 되므로 expectation은 $0.8 \times 1.25 = 1$배로 입력과 같다(§2.2의 실행에서 평균 0.9986). 배율이 없으면 학습 때 다음 layer가 받는 입력의 expectation이 0.8배였다가 eval 때 1배로 바뀌어, 학습 때와 다른 크기의 입력을 받는다. Srivastava 등의 방식처럼 test 때 weight에 남길 확률을 곱해도 맞출 수 있다.
2. PyTorch는 학습 모드에서 channel마다 값이 하나보다 많아야 한다는 `ValueError`를 낸다(§4.3). 식으로는 $B = 1$이면 평균이 그 값 자신이고 variance가 0이라 $\hat{x} = 0/\sqrt{\epsilon} = 0$, 출력은 입력과 상관없이 $\beta$다. 입력의 정보가 모두 사라진다. batch 크기와 상관없는 LayerNorm이나 GroupNorm을 쓸 수 있다(§5).
3. LayerNorm은 예제·위치마다 하나씩 $32 \times 128 = 4{,}096$개의 평균을 구하고, 평균 하나에 $D = 512$개의 값이 들어간다. BatchNorm2d는 channel마다 하나씩 64개의 평균을 구하고, 평균 하나에 $32 \times 28 \times 28 = 25{,}088$개의 값이 들어간다.
4. regularization의 예: dropout(학습 때 원소를 무작위로 꺼서 학습 절차를 바꾼다), weight decay(update에서 weight를 줄인다), data augmentation(학습 데이터를 바꾼다). normalization의 예: 입력 standardization(모델에 넣는 입력의 평균과 크기를 바꾼다), BatchNorm·LayerNorm(layer 사이 값의 평균과 크기를 바꾼다).
5. dropout이 켜진 채라 같은 입력에도 원소가 무작위로 꺼져 예측이 매번 달라진다. BatchNorm은 running 통계 대신 test batch의 통계로 normalize하므로 예측이 같이 묶인 test 예제에 따라 달라지고, batch가 작으면 더 크게 흔들린다(§4.3). 또 학습 모드의 forward가 running 통계를 test 데이터로 고쳐 버린다. PyTorch 문서도 validation 데이터로 BatchNorm의 running 통계를 고치지 않으려면 `eval()`을 불러야 한다고 적는다 [@PyTorch2026].

</details>

## 더 읽을거리

- [@Goodfellow2016] 7장 §7.1(parameter norm penalty), §7.4(data augmentation), §7.12(dropout)와 8장 §8.7.1(batch normalization). regularization을 한 틀에서 정리하고 dropout을 bagging의 어림으로 설명한다
- [@Srivastava2014] dropout 원 논문. 남길 확률·데이터 크기에 따른 효과와 학습 시간의 대가를 실험으로 보인다
- [@Ioffe2015] batch normalization 원 논문. 알고리즘 1, inference 때의 population 통계, convolution 층에서 channel마다 normalize하는 법이 있다
- [@Santurkar2018] batch normalization이 internal covariate shift가 아니라 optimization landscape를 매끄럽게 해서 돕는다는 반론과 실험
- [@Ba2016] layer normalization 원 논문. batch normalization과의 차이, RNN에 쓰는 법, convolutional network에서의 한계
- [@Wu2018] group normalization. batch가 작을 때 batch normalization의 문제와 layer normalization·instance normalization과의 관계
- [@PyTorch2026g] `nn.Dropout`·`nn.BatchNorm1d`·`nn.BatchNorm2d`·`nn.LayerNorm`·`nn.GroupNorm` 문서. 기본값과 running 통계의 식이 있다
