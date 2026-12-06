# 4.7 학습 안정성과 문제 진단

> **수준** L3 · **선수** [4.4 loss function](04-04-loss-functions.md), [4.5 optimizer와 learning rate](04-05-optimizers-learning-rate.md), [4.6 regularization과 normalization](04-06-regularization-normalization.md) · **이 장의 질문** loss가 발산하거나 멈추는 원인은? 기울기 소실·폭주, 초기화, 기울기 클리핑은 무엇인가?

## 한눈에

- 한 실행 안에서 train loss(손실)가 보이는 이상은 크게 넷이다. 커지다가 `inf`·`nan`이 되거나, 처음부터 줄지 않거나, 높은 값에서 멈추거나, 갑자기 튄다. 증상마다 먼저 의심할 원인이 다르다. train loss와 dev 지표의 관계로 읽는 모양은 [4.9장 §2](04-09-learning-curves.md#2-모양별로-읽기)에서 본다.
- learning rate(학습률)가 너무 크면 loss가 오히려 커진다. 작은 multilayer perceptron(MLP, 다층 퍼셉트론)에서 learning rate 1.0은 step 5에 loss를 $1.58 \times 10^{18}$까지 키웠고, step 6에 `inf`, step 7부터 `nan`을 냈다.
- 입력 쪽 layer(층)의 gradient(기울기)는 뒤 layer들의 weight(가중치)와 activation function(활성화 함수) derivative(도함수)를 곱해 온다. 그 곱이 depth(깊이)만큼 쌓이면 gradient가 사라지거나(vanishing gradient, 기울기 소실) 커진다(exploding gradient, 기울기 폭주). hidden layer(은닉층) 20개짜리 MLP에서 sigmoid(시그모이드)는 네 가지 초기화 모두 layer 1의 weight gradient norm(노름)이 layer 20의 $10^{-8}$배보다 작았고, rectified linear unit(ReLU)은 초기값의 크기에 따라 gradient가 사라지거나 $10^{7}$대로 커졌다.
- weight initialization(가중치 초기화)은 무작위 값으로 unit 사이의 대칭을 깨고, layer를 지나도 신호의 variance(분산)가 유지되도록 scale을 고른다. Xavier initialization은 activation function이 linear에 가깝다고 보고, He initialization은 ReLU가 pre-activation의 절반을 0으로 만드는 것을 반영해 variance를 정한다. PyTorch `nn.Linear`의 기본값은 bias(편향)를 빼고 보면 ReLU를 지날 때마다 activation의 제곱 평균을 1/6로 줄인다.
- gradient clipping(기울기 클리핑)은 gradient norm이 threshold(임곗값)를 넘으면 방향은 두고 norm만 줄인다. `backward()`와 `step()` 사이에서 `clip_grad_norm_`을 부른다. 정답이 크게 틀린 예제 하나가 만든 큰 gradient의 피해를 줄였지만, 폭주에 대한 대처일 뿐 소실에는 소용이 없다.

## 1. 증상으로 나누기

학습이 잘못되었다는 첫 신호는 보통 로그의 train loss다([4.1장 §6](04-01-batch-step-epoch.md#6-로그-읽기)). 이 장은 한 실행 안에서 train loss가 보이는 이상과 그 원인을 다룬다. train loss와 dev 지표가 벌어지거나 dev 지표가 오르내리는 것처럼 두 곡선의 관계에서 읽는 모양은 [4.9장 §2](04-09-learning-curves.md#2-모양별로-읽기)의 몫이다.

원인을 찾기는 생각보다 어렵다. Goodfellow 등은 machine learning(머신러닝) 시스템의 성능이 나쁠 때 그것이 알고리즘 자체의 한계인지 구현의 버그인지 가리기 어렵다고 쓴다 [@Goodfellow2016]. 적응하는 부분이 여럿이라, 한 부분이 망가져도 다른 부분이 적응해 대충 받아들일 만한 성능을 낼 수 있기 때문이다 [@Goodfellow2016]. 같은 책은 training error(학습 오차)와 test error(일반화 오차)가 모두 높으면 software 결함인지 underfitting(과소적합)인지 가리기 어렵다고 덧붙인다 [@Goodfellow2016]. 그래서 증상부터 나눠 본다.

| 증상 | 먼저 의심할 것 | 절 |
|---|---|---|
| loss가 step마다 커지다가 `inf`나 `nan`이 된다 | learning rate가 너무 크다. gradient가 폭주한다 | §2, §3, §5 |
| 학습 초부터 loss가 거의 줄지 않는다 | 구현 버그. 초기값 때문에 activation이 saturate(포화)하거나 gradient가 사라진다. learning rate가 너무 작다 | §3, §4, §7 |
| 줄다가 높은 값에서 멈춘다 | saturate하거나 꺼진 unit. gradient가 작은 평평한 영역 | §3, §6 |
| 잘 줄다가 갑자기 튄다 | 큰 gradient 하나가 parameter(파라미터)를 멀리 보냈다 | §2, §5 |

표의 칸은 이 장이 고른 정리다. 증상 하나에 원인이 하나만 있지는 않고, 한 실행에 여러 원인이 겹칠 수 있다. 각 칸의 근거는 해당 절에서 출처와 실행으로 본다.

> **주의** 「loss가 높다」는 것만으로는 원인을 가리지 못한다. loss가 커지는 발산, 줄다가 높은 값에서 멈추는 정체, 버그는 모두 train loss가 높게 끝난다. loss가 시간에 따라 어떻게 움직였는지, gradient norm이 어땠는지를 함께 남겨야 증상을 나눌 수 있다.

## 2. learning rate와 발산

[3.2장 「바꿔 보기」](../part03-ml-basics/03-02-build-linear-regression.md#바꿔-보기)에서 linear regression(선형 회귀)의 learning rate가 $2/\lambda_{\max}$를 넘으면 해와의 차이가 걸음마다 커져 발산하는 것을 보았다. $\lambda_{\max}$는 Hessian(헤세 행렬)의 가장 큰 eigenvalue(고윳값)다. neural network(신경망)에서도 같은 일이 일어난다. Goodfellow 등은 learning rate가 너무 크면 gradient descent(경사 하강법)가 training error를 줄이지 않고 오히려 늘릴 수 있고, 이상적인 2차 함수에서는 learning rate가 최적값의 2배 이상일 때 그렇다고 쓴다 [@Goodfellow2016]. 3.2장에서 최적 걸음 $1/\lambda_{\max}$의 2배가 발산 경계 $2/\lambda_{\max}$였던 것과 같은 이야기다.

입력 10개의 합에 비례하는 값을 맞히는 regression(회귀) 데이터에서, 10-32-1 MLP를 같은 초기값으로 두고 learning rate만 바꿔 momentum(모멘텀) 없는 stochastic gradient descent(SGD, 확률적 경사 하강법)로 50 step 학습한다. loss는 mean squared error(MSE, 평균 제곱 오차)다. 출력은 learning rate, 처음 8 step의 loss, step 49의 loss, loss가 처음으로 유한하지 않은 step이다.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
X = torch.randn(256, 10)
y = 0.5 * X.sum(1, keepdim=True) + 0.1 * torch.randn(256, 1)
for lr in (0.01, 0.1, 1.0):
    torch.manual_seed(1)                                # lr마다 같은 초기값
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for step in range(50):
        loss = nn.functional.mse_loss(model(X), y)
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
    bad = next((t for t, v in enumerate(losses) if not math.isfinite(v)), None)
    print(lr, [f"{v:.3g}" for v in losses[:8]], f"{losses[49]:.3g}", bad)
```

```text
0.01 ['1.99', '1.97', '1.95', '1.93', '1.92', '1.9', '1.88', '1.86'] 1.08 None
0.1 ['1.99', '1.81', '1.63', '1.46', '1.27', '1.09', '0.9', '0.724'] 0.0296 None
1.0 ['1.99', '0.777', '12.9', '293', '1.1e+06', '1.58e+18', 'inf', 'nan'] nan 6
```

learning rate 0.01은 50 step 동안 1.99에서 1.08로 천천히 줄었고, 0.1은 0.0296까지 줄었다. 1.0은 첫 step에 0.777로 줄었다가 12.9, 293, $1.1 \times 10^{6}$, $1.58 \times 10^{18}$로 커지더니 step 6에 `inf`, step 7부터 `nan`이 되었다. loss가 한 step에 커지는 배율도 약 17배, 23배, 3,800배로 점점 커졌다. 3.2장의 2차 함수에서는 경계를 넘은 learning rate가 방향마다 해와의 차이를 걸음마다 같은 배율 $(1 - \eta\lambda)$로 키웠지만, 이 실행에서는 배율 자체가 step마다 커졌다. neural network의 loss는 2차 함수가 아니어서 3.2장의 경계를 그대로 옮길 수 없고, 이 network의 발산 경계는 재지 않았다.

`inf`에서 `nan`이 되는 것은 부동소수점의 규칙이다. float32가 담을 수 있는 가장 큰 수는 약 $3.4 \times 10^{38}$이고, 이보다 큰 값은 `inf`가 된다([2.5장 §3.2](../part02-math-and-tools/02-05-pytorch-basics.md#32-dtype과-메모리)). `inf`끼리 빼거나 `inf`에 0을 곱하면 `nan`이 되고, `nan`이 들어간 계산은 다시 `nan`을 낸다. 같은 실행을 다시 돌려 세어 보니, loss가 `inf`가 된 step 6에 gradient 125개가 `nan`이 되었고, 그 gradient로 고친 parameter 125개가 step 7에 `nan`이 되었다. step 8부터는 parameter 385개 가운데 363개가 `nan`이었고, loss는 step 49까지 계속 `nan`이었다. float16은 가장 큰 수가 65504라 훨씬 일찍 넘친다. float16 학습에서 작은 gradient가 0이 되지 않게 loss에 큰 수를 곱하는 loss scaling(손실 스케일링)과, gradient에 `inf`나 `nan`이 생긴 step을 건너뛰는 `GradScaler`는 [4.8장 §5.3](04-08-gpu-memory.md#53-loss-scaling과-gradscaler)에서 본다.

발산을 만나면 먼저 learning rate를 줄여 본다. Goodfellow 등은 learning rate가 아마 가장 중요한 hyperparameter(하이퍼파라미터)라고 쓴다([4.5장 §6.1](04-05-optimizers-learning-rate.md#61-흔한-출발값)). 처음 몇 step에서만 터진다면 learning rate를 낮게 시작해 올리는 warmup(워밍업)도 후보다. 다만 warmup이 학습을 도왔다는 근거는 [4.5장 §5.3](04-05-optimizers-learning-rate.md#53-warmup)에서 본 두 논문의 조건 안에서 나온 것이다. 잘 줄던 loss가 어느 step에서 갑자기 튀었다가 돌아오는 경우는 큰 gradient 하나가 원인일 수 있다. §5에서 그런 batch(배치)를 만들어 본다.

backward에서 `nan`이 어디서 처음 생기는지 찾는 도구도 있다. PyTorch의 `torch.autograd.detect_anomaly`를 켜면 backward에서 실패한 연산을 만든 forward 연산의 traceback을 보여 주고, `check_nan=True`(기본값)이면 backward 계산이 `nan`을 만들 때 오류를 낸다 [@PyTorch2026e]. 검사 때문에 느려지므로 디버깅할 때만 켠다 [@PyTorch2026e]. §5의 `clip_grad_norm_`도 `error_if_nonfinite=True`를 주면 전체 gradient norm이 `nan`이나 `inf`일 때 오류를 낸다 [@PyTorch2026h].

> **핵심** learning rate가 너무 크면 loss가 커지다가 `inf`를 거쳐 `nan`이 된다. `nan`은 한 번 생기면 몇 step 만에 parameter 대부분으로 번지므로, 로그에서 loss가 처음 비정상이 된 step과 그 직전의 값을 본다.

## 3. vanishing·exploding gradient와 꺼진 ReLU unit

### 3.1 곱이 쌓인다

[4.3장 §7](04-03-backpropagation.md#7-곱으로-전해지는-gradient)에서 입력 쪽 layer의 gradient는 뒤 layer들의 weight와 activation function derivative $\phi'$을 곱해서 온다는 것을 보았다. layer마다 unit이 하나라면 그 곱은 다음과 같았다.

$$\delta^{(1)} = \delta^{(L)}\prod_{\ell=2}^{L} w^{(\ell)}\,\phi'\big(z^{(\ell-1)}\big)$$

$\delta^{(\ell)}$은 layer $\ell$의 pre-activation $z^{(\ell)}$에 대한 loss의 derivative, $w^{(\ell)}$은 layer $\ell$의 weight 하나다. 곱하는 항이 $L - 1$개이므로, 한 항의 크기가 1에서 조금만 벗어나도 depth가 깊으면 곱이 지수적으로 작아지거나 커진다. sigmoid의 $\phi'$은 가장 커도 $1/4$이라, hidden layer 20개를 지나는 곱은 weight가 모두 1이면 아무리 커도 $(1/4)^{20} \approx 9.1 \times 10^{-13}$이다.

Goodfellow 등은 이 현상을 vanishing and exploding gradient problem이라 부른다 [@Goodfellow2016]. vanishing gradient는 입력 쪽으로 갈수록 gradient가 사라져, loss를 줄이려면 parameter를 어느 쪽으로 움직여야 할지 알기 어렵게 한다 [@Goodfellow2016]. exploding gradient는 gradient가 커져 학습을 불안정하게 만들 수 있다 [@Goodfellow2016]. Pascanu 등은 recurrent neural network(RNN, 순환 신경망)에서 exploding gradients problem을 학습 중 gradient norm이 크게 늘어나는 현상으로, vanishing gradients problem을 먼 시간의 성분이 지수적으로 빠르게 norm 0으로 가는 현상으로 정의했다 [@Pascanu2013]. RNN에서 생기는 이 문제는 [5.3장](../part05-architectures/05-03-rnn.md#4-시간을-거꾸로-bptt와-vanishing-gradient)에서 본다.

feedforward network는 같은 matrix(행렬)를 거듭 곱하는 RNN과 다르다. Goodfellow 등은 layer마다 다른 weight matrix를 쓰는 feedforward network는 아주 깊어도 이 문제를 대체로 피할 수 있다고 쓴다 [@Goodfellow2016]. 같은 책은 그 근거로, layer마다의 gain(초기 weight에 곱하는 배율)을 알맞게 두기만 해도 1,000층 network를 학습시킬 수 있었다는 Sussillo(2014)의 결과를 전한다 [@Goodfellow2016]. 반대로 He 등은 신호가 layer마다 $\beta$배 되면 $L$개 layer 뒤에는 $\beta^L$배가 되어, $L$이 클 때 $\beta > 1$이면 발산하고 $\beta < 1$이면 줄어들어 학습이 멈춘다고 분석한다 [@He2015]. 두 서술은 모순이 아니다. layer마다의 배율을 1 근처로 맞추면 깊어도 되고, 맞추지 못하면 깊을수록 나빠진다. 그 배율을 정하는 것이 초기값의 크기이고(§4), 다음 실험이 그것을 잰다.

### 3.2 depth 20의 MLP에서 재기

hidden layer 20개, 폭 64인 MLP에 standard normal distribution(표준 정규 분포)에서 뽑은 입력 256개를 넣고, 학습 전에 forward와 backward를 한 번 한다. loss는 무작위 정답에 대한 MSE다. activation function 셋과 초기화 넷을 바꿔 가며 layer마다 activation의 standard deviation(표준편차)과 weight gradient의 norm을 잰다. 초기화는 PyTorch `nn.Linear`의 기본값, Xavier, He, 그리고 일부러 크게 잡은 standard deviation $2/\sqrt{n_{\text{in}}}$이다. $n_{\text{in}}$은 layer의 입력 수다. Xavier와 He가 무엇인지는 §4에서 본다. 아래 블록은 그중 넷을 seed(시드) 0에서 잰다.

```python
import torch
import torch.nn.functional as F
from torch import nn

act = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu}
for name, init in [("sigmoid", "기본"), ("tanh", "기본"), ("relu", "기본"), ("relu", "He")]:
    torch.manual_seed(0)
    X, y = torch.randn(256, 64), torch.randn(256, 1)
    layers = [nn.Linear(64, 64) for _ in range(20)] + [nn.Linear(64, 1)]
    if init == "He":
        for lin in layers:
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")   # std √(2/64)
            nn.init.zeros_(lin.bias)
    h = X
    for lin in layers[:-1]:
        h = act[name](lin(h))                           # hidden layer 20개
    F.mse_loss(layers[-1](h), y).backward()
    g = [lin.weight.grad.norm().item() for lin in layers]
    print(f"{name:7s} {init}  h20 std {h.std().item():.3g}  grad norm l1 {g[0]:.2e}  l20 {g[19]:.2e}")
```

```text
sigmoid 기본  h20 std 0.0768  grad norm l1 6.59e-18  l20 8.04e-02
tanh    기본  h20 std 0.0854  grad norm l1 8.31e-06  l20 4.06e-02
relu    기본  h20 std 0.0454  grad norm l1 1.88e-08  l20 1.63e-02
relu    He  h20 std 0.222  grad norm l1 8.85e-01  l20 1.62e+00
```

`h20 std`는 마지막 hidden layer activation의 standard deviation, `l1`과 `l20`은 첫째와 스무째 hidden layer의 weight gradient norm이다. norm은 원소를 모두 제곱해 더한 값의 제곱근이다([2.1장 §4.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#43-norm과-cosine-similarity)). sigmoid는 layer 1의 gradient norm이 $6.6 \times 10^{-18}$로 layer 20의 $8.0 \times 10^{-2}$보다 $10^{16}$배쯤 작다. 기본값의 tanh와 ReLU도 layer 1이 layer 20보다 각각 약 5천 배, 약 87만 배 작았다. He를 쓴 ReLU에서는 두 layer의 gradient norm이 0.89와 1.62로 같은 규모다.

전체 조건을 seed 0~4로 돌려 평균한 것이 다음 두 그림이다. 코드는 [`book/code/part04/04-07-training-stability/deep_mlp.py`](../code/part04/04-07-training-stability/README.md)에 있다.

![depth 20의 MLP에서 layer별 activation standard deviation](../figures/04-07-activation-std.svg)

그림: layer마다 activation의 standard deviation(seed 0~4 평균, log 눈금). 위에서부터 sigmoid, tanh, ReLU이고, 선은 초기화 넷이다.

![depth 20의 MLP에서 layer별 weight gradient norm](../figures/04-07-grad-norm.svg)

그림: 같은 MLP에서 backward 한 번으로 구한 layer마다의 weight gradient norm(seed 0~4 평균, log 눈금). panel마다 세로축의 범위가 다르다.

두 그림에서 읽을 것은 넷이다.

- **sigmoid는 초기화와 상관없이 gradient가 사라졌다.** 네 초기화 모두 layer 1의 gradient norm이 layer 20보다 $10^{8}$배 넘게 작았다. 기본값에서는 평균 $8.4 \times 10^{-18}$ 대 $0.23$이다. activation의 standard deviation은 0.07~0.32 사이에 머물러 사라지지 않았는데 gradient만 사라졌다. layer마다 곱해지는 $\phi'$이 $1/4$을 넘지 못하기 때문이다(§3.1). weight 쪽 배율은 unit 64개에서 gradient가 모이므로 대략 $\sqrt{64} \times$(weight의 standard deviation)이고, 네 초기화 가운데 가장 큰 $2/\sqrt{n_{\text{in}}}$에서도 2다. 그래서 layer마다의 곱이 $2 \times 1/4 = 1/2$을 넘지 못했고, 그 초기화에서 잰 gradient norm은 layer마다 약 0.37배씩 줄었다.
- **tanh는 초기화에 따라 갈렸다.** 기본값에서는 layer 5부터 activation이 0.08~0.10으로 작아지고 gradient가 입력 쪽으로 줄었다(seed마다 잰 layer 1과 layer 20의 비가 평균 $3.2 \times 10^{-4}$). Xavier와 He에서는 gradient norm이 layer에 따라 거의 바뀌지 않았다. standard deviation $2/\sqrt{n_{\text{in}}}$에서는 activation의 standard deviation이 0.72~0.80으로, 값이 $(-1, 1)$ 안에 있는 tanh로서는 크다. gradient는 오히려 입력 쪽이 더 컸다. weight 쪽 배율이 2이고 $\phi'$의 크기가 layer 5부터 제곱 평균의 제곱근으로 약 0.58이라, layer마다의 곱이 1을 조금 넘었기 때문이다(잰 배율은 layer당 약 1.1배). saturate해도 gradient가 언제나 사라지지는 않는다.
- **ReLU는 초기값의 크기에 따라 사라지거나 커졌다.** 기본값에서는 activation이 layer 5부터 0.04~0.05에 머물고 gradient가 입력 쪽으로 줄었다(같은 비가 평균 $7.9 \times 10^{-7}$). Xavier에서는 activation이 layer마다 줄어 layer 20에서 $8.2 \times 10^{-4}$였고, gradient norm은 layer에 따라 평평했지만 $10^{-3}$ 안팎으로 작았다. He에서는 activation이 0.76~1.06에 머물고, gradient norm은 layer에 따라 3.5~39였다. standard deviation $2/\sqrt{n_{\text{in}}}$에서는 activation이 layer마다 커져 layer 20에서 859, gradient norm은 $10^{6}$~$10^{7}$대였다. 이때는 layer 1의 gradient norm이 layer 20보다 오히려 작았다(평균 $4.5 \times 10^{6}$ 대 $5.0 \times 10^{7}$). weight gradient는 그 layer의 $\delta$와 입력 activation을 곱해 모은 것이다([4.3장 §3.3](04-03-backpropagation.md#33-weight-gradient는-outer-product의-합이다)). $\delta$의 norm은 입력 쪽으로 갈수록 커졌지만(layer 20의 469에서 layer 1의 $4.6 \times 10^{5}$), 입력 activation의 norm은 출력 쪽으로 갈수록 커져(128에서 $8.6 \times 10^{4}$) 둘이 대부분 상쇄했다. 두 norm의 곱은 seed마다 layer 1이 layer 20의 0.72~2.7배로 같은 규모였다(seed 평균 norm끼리 곱하면 약 1.45배). 그런데도 layer 1의 weight gradient가 더 작았던 것은 예제마다의 outer product(외적)가 같은 방향으로 더해지는 정도가 달라서다. 합의 norm을 두 norm의 곱으로 나눈 비가 다섯 seed 평균으로 layer 1에서 약 0.07, layer 20에서 약 0.8이었다. 폭주는 layer 사이의 비율이 아니라 gradient의 크기 자체에서 드러났다.
- **seed마다 흔들림이 크다.** He를 쓴 ReLU의 layer 20 activation은 다섯 seed 평균 0.84에 standard deviation 0.37이었고, 위 블록의 seed 0은 0.222였다. 폭 64는 좁아서, expectation(기댓값)으로는 유지되는 크기도 한 번의 초기화에서는 흔들린다.

activation의 크기와 gradient의 크기는 다른 것을 잰다. sigmoid는 activation을 유지하면서 gradient를 잃었고, Xavier를 쓴 ReLU는 layer 사이의 gradient 비율은 유지했지만 activation이 작아져 gradient 자체가 작았다. 그래서 둘 다 본다. Goodfellow 등은 초기 scale을 고르는 좋은 경험칙으로 mini-batch(미니배치) 하나에서 activation이나 gradient의 범위와 standard deviation을 보라고 권한다 [@Goodfellow2016].

원 논문들의 관찰도 같은 쪽이다. Glorot·Bengio는 sigmoid activation의 hidden layer 네 개짜리 망에서 마지막 hidden layer의 activation이 학습 초기에 빠르게 0으로 saturate했고, 다섯 개짜리 모델은 학습 내내 그 상태를 벗어나지 못했다고 보고했다 [@Glorot2010]. 저자들은 sigmoid가 random initialization의 깊은 망에 맞지 않는다고 보고, saturate한 unit이 느리게 스스로 벗어나는 현상이 학습에서 가끔 보이는 plateau(gradient가 0에 가까운 넓고 평평한 loss 영역, [§6](#6-local-minimumsaddle-pointplateau))를 설명한다고 해석했다 [@Glorot2010]. 이 결과는 그 논문의 합성 이미지 데이터(Shapeset-3×2)와 당시의 흔한 초기화에서 나온 것이다. sigmoid를 hidden layer에 쓰지 않는 까닭은 [4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)에서 보았다.

### 3.3 꺼진 ReLU unit

ReLU는 pre-activation이 0 이하인 예제에서 출력도 derivative도 0이라, [4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)에서 본 대로 그런 예제에서는 gradient로 배울 수 없다. 어떤 hidden unit의 pre-activation이 학습 예제 모두에서 0 이하라면, chain rule(연쇄 법칙)에서 그 unit으로 들어오는 weight와 bias의 gradient에는 언제나 0이 곱해진다. Goodfellow 등은 디버깅 때 이런 unit, 곧 언제나 꺼져(always off) 있는 unit이 있는지 보라고 권한다 [@Goodfellow2016]. 이 장은 그 말을 따라 이런 unit을 「꺼진 unit」이라 쓴다.

[4.2장 §5.2](04-02-neurons-mlp.md#52-hidden-크기와-activation-function을-바꾸면)에서 hidden unit 8개짜리 2-8-1 MLP는 같은 데이터에서도 초기값의 seed 0과 1이 train accuracy(정확도) 0.785와 0.870에서 멈췄다. 같은 설정을 다시 돌려 hidden unit마다 학습 예제 200개 가운데 몇 개에서 켜졌는지, 끝 loss와 gradient norm을 잰다. 멈춘 seed 0과 풀린 seed 2다.

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(0)                          # 4.2 §4.3과 같은 데이터
X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
y = (X[:, 0] * X[:, 1] < 0).float()
for init_seed in (0, 2):                                # 4.2 §5.2에서 멈춘 seed와 풀린 seed
    torch.manual_seed(init_seed)
    model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(2001):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(X[:200]).squeeze(1), y[:200])
        loss.backward()
        if step < 2000:
            opt.step()
    on = (model[0](X[:200]) > 0).float().mean(0)        # unit마다 켜진 학습 예제 비율
    g = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
    print(init_seed, on.numpy().round(2), f"loss {loss.item():.4f} grad norm {g.item():.2e}")
```

```text
0 [0.87 1.   0.   0.5  0.87 1.   0.49 1.  ] loss 0.4105 grad norm 2.49e-03
2 [0.52 0.   0.54 0.54 0.   0.54 0.54 0.42] loss 0.0330 grad norm 4.34e-03
```

첫 배열은 hidden unit 8개가 켜진 학습 예제의 비율이다. 0은 꺼진 unit, 1은 학습 예제 모두에서 켜진 unit이다. 멈춘 seed 0은 꺼진 unit이 하나, 풀린 seed 2는 둘이다. 초기값 seed 0~4와 hidden 크기 8·16을 모두 잰 결과는 다음과 같다. 코드는 `dead_units.py`이고, test accuracy는 4.2장 §5.2에서 데이터를 seed 0으로 고정하고 초기값만 바꾼 실행의 값과 같다.

| `D_h` | 초기값 seed(데이터 seed 0 고정) | 꺼진 unit(step 0 → 2000) | 끝 train loss | 끝 gradient norm | test accuracy |
|---|---|---|---|---|---|
| 8 | 0 | 1 → 1 | 0.4105 | $2.5 \times 10^{-3}$ | 0.825 |
| 8 | 1 | 3 → 3 | 0.2632 | $4.9 \times 10^{-4}$ | 0.831 |
| 8 | 2 | 1 → 2 | 0.0330 | $4.3 \times 10^{-3}$ | 0.980 |
| 8 | 3 | 1 → 2 | 0.0322 | $4.4 \times 10^{-3}$ | 0.981 |
| 8 | 4 | 0 → 0 | 0.0322 | $4.1 \times 10^{-3}$ | 0.979 |
| 16 | 0 | 6 → 6 | 0.0320 | $4.1 \times 10^{-3}$ | 0.980 |
| 16 | 1~4 | 1~3 → 2~3 | 0.0319~0.0328 | $4.1$~$4.2 \times 10^{-3}$ | 0.973~0.980 |

읽을 것은 셋이다.

- **꺼진 unit의 gradient는 정확히 0이었고, 다시 켜지지 않았다.** 모든 실행의 끝 상태에서 꺼진 unit으로 들어오는 weight와 bias의 gradient는 모두 0이었다. 꺼진 unit의 수는 잰 step 사이에서 줄어든 적이 없었다. 이 network에서 hidden layer의 입력은 고정된 데이터이고 꺼진 unit의 parameter는 gradient를 받지 못하므로, momentum 없는 SGD로는 다시 켜질 길이 없다.
- **꺼진 unit만으로는 멈춘 것을 설명하지 못했다.** 멈춘 seed 0의 꺼진 unit은 하나로, 풀린 seed 2·3의 둘보다 적다. hidden unit 16개의 seed 0은 여섯 개가 꺼졌는데도 풀렸다. seed 0에서는 대신 세 unit이 학습 예제 모두에서 켜져 있었다. 이런 unit은 학습 데이터에서 꺾이지 않으므로 linear function과 같다. 그래도 이것이 멈춘 원인이라고 이 측정만으로 말할 수는 없다.
- **멈춘 실행은 높은 loss에서 거의 움직이지 않았다.** seed 0의 loss는 step 500에서 2000까지 0.4122에서 0.4105로, seed 1은 0.2656에서 0.2632로만 줄었다. 그동안 gradient norm은 $10^{-4}$~$10^{-3}$대였다. 그러나 풀린 실행의 끝 gradient norm도 $4 \times 10^{-3}$ 안팎이라, gradient norm만으로는 둘을 가르지 못했다. 가른 것은 loss의 값이다. 그 자리가 local minimum(지역 최솟값)인지 평평한 영역인지는 이 실험으로 가리지 않았다. 그런 자리는 §6에서 본다.

hidden unit이 16개면 다섯 seed 모두 풀렸다. 꺼진 unit이 여섯 개여도 남은 unit이 충분했던 셈이다. Glorot 등(2011)은 ReLU의 0에서의 hard saturation(음수 쪽에서 출력과 derivative가 정확히 0이 되는 것으로, derivative가 0에 가까워질 뿐 0이 되지는 않는 sigmoid의 saturation과 다르다)이 optimization(최적화)을 해칠 것이라는 가설을 세웠지만, 실험 결과는 그 반대 쪽이었다 [@Glorot2011]. 그들은 각 layer에서 일부 hidden unit이 0이 아니어서 gradient가 어떤 경로로든 전해지는 한 hard nonlinearity는 해치지 않는다는 가설을 내놓는다 [@Glorot2011].

꺼진 unit을 줄이는 방법으로 Goodfellow 등은 ReLU 앞 affine transformation(아핀 변환)의 bias를 0.1 같은 작은 양수로 초기화하는 것을 든다 [@Goodfellow2016]. 그러면 ReLU가 처음에 training set(학습 세트) 대부분의 입력에서 켜져 derivative를 통과시킬 가능성이 매우 크다 [@Goodfellow2016]. 다만 이 방법은 bias에서 큰 입력이 오지 않는다고 보고 짠 weight 초기화 방식과는 맞지 않아, 같은 책은 Sussillo(2014)의 random walk initialization과 함께 쓰는 것을 권하지 않는다 [@Goodfellow2016]. 음수 쪽 slope를 0이 아닌 값으로 두는 ReLU 변형도 있다. leaky ReLU는 음수 쪽 slope(PyTorch 인자 이름은 `negative_slope`) $a$를 0.01 같은 작은 값으로 고정하고, PReLU는 $a$를 학습하는 parameter로 둔다 [@Goodfellow2016]. 그래서 [4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)에서 본 대로 이런 변형은 모든 곳에서 gradient를 받는다.

> **핵심** 깊은 망에서 입력 쪽 gradient는 layer마다의 배율을 곱한 것이라 사라지거나 커진다. activation의 standard deviation과 layer별 gradient norm을 함께 재면 어느 쪽인지 보인다. 꺼진 ReLU unit은 gradient가 0이라 스스로 돌아오지 못하지만, 그 수만으로 학습의 성패가 정해지지는 않았다.

## 4. 초기화

### 4.1 모두 같은 값으로 시작하면

weight를 왜 무작위로 뽑는지부터 본다. Goodfellow 등은 초기화에 대해 완전히 확실하게 알려진 거의 유일한 성질이 unit 사이의 대칭을 깨야 한다는 것이라고 쓴다 [@Goodfellow2016]. 같은 activation function을 쓰고 같은 입력에 이어진 두 hidden unit의 초기 parameter가 같으면, 결정적인 학습 알고리즘은 두 unit을 언제까지나 똑같이 고친다 [@Goodfellow2016]. [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)의 XOR 데이터에서 2-4-1 MLP를 두 가지로 시작해 200 step 학습한다. (가)는 weight와 bias가 모두 0이고, (나)는 weight가 모두 0.5, bias가 0이다.

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(0)                          # 4.2 §4.3과 같은 데이터
X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
y = (X[:, 0] * X[:, 1] < 0).float()
for w0 in (0.0, 0.5):
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1))
    for p in model.parameters():                        # weight는 모두 w0, bias는 0
        nn.init.constant_(p, w0 if p.dim() == 2 else 0.0)
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(200):
        loss = nn.functional.binary_cross_entropy_with_logits(model(X[:200]).squeeze(1), y[:200])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("w0", w0, "loss", round(loss.item(), 4))
    print(model[0].weight.detach().numpy().round(4))   # hidden weight 4행
    print(model[2].weight.detach().numpy().round(4), model[2].bias.detach().numpy().round(4))
```

```text
w0 0.0 loss 0.6907
[[0. 0.]
 [0. 0.]
 [0. 0.]
 [0. 0.]]
[[0. 0. 0. 0.]] [0.1402]
w0 0.5 loss 0.5673
[[0.827  0.7237]
 [0.827  0.7237]
 [0.827  0.7237]
 [0.827  0.7237]]
[[-1.0191 -1.0191 -1.0191 -1.0191]] [0.737]
```

(가)는 200 step 뒤에도 weight가 모두 0이고, 출력 bias만 0.1402로 움직였다. hidden layer의 출력이 모두 0이라 출력 weight의 gradient가 0이고, 출력 weight가 0이라 hidden weight의 gradient도 0이기 때문이다. 출력 bias만 배워서, 모델은 모든 입력에 같은 확률 $\sigma(0.1402) = 0.535$를 낸다. 이것은 학습 예제 200개의 class(클래스) 1 비율 0.535와 같고, 끝 loss 0.6907은 그 비율로 계산한 entropy(엔트로피)와 같다. (나)는 학습이 되기는 했지만 hidden weight의 네 행이 끝까지 똑같았다. hidden unit 넷이 한 unit처럼 움직였으니 2-1-1 MLP와 다를 바 없고, 200 step 뒤 loss는 0.5673이었다.

그래서 weight는 무작위로 뽑는다. Goodfellow 등은 보통 bias는 heuristic으로 고른 상수로 두고 weight만 무작위로 초기화한다고 쓴다 [@Goodfellow2016]. bias를 0으로 두는 것은 대부분의 weight 초기화 방식과 맞는다 [@Goodfellow2016]. weight는 거의 언제나 Gaussian이나 uniform distribution(균등 분포)에서 뽑고, 둘 중 무엇을 고르는지는 크게 중요해 보이지 않지만 철저히 연구되지는 않았다 [@Goodfellow2016]. 반면 초기 distribution(분포)의 scale은 optimization의 결과와 generalization(일반화) 모두에 큰 영향을 준다 [@Goodfellow2016]. 초기값이 너무 크면 forward나 backward에서 값이 폭주하거나 activation function에 saturation을 일으켜 gradient를 완전히 잃을 수 있다 [@Goodfellow2016]. Goodfellow 등은 초기점이 수렴 여부 자체를 정할 수 있고, 어떤 초기점은 너무 불안정해 수치 문제로 학습이 완전히 실패한다고까지 쓴다 [@Goodfellow2016]. 그 scale을 정하는 것이 다음 절이다.

### 4.2 variance를 유지하는 조건: Xavier와 He

[2.3장 §4.4](../part02-math-and-tools/02-03-probability-statistics.md#44-dot-product의-variance는-차원에-비례한다)에서 평균 0, variance 1인 성분 $D$개의 dot product(내적)는 variance가 $D$라는 것을 보았다. layer 하나의 pre-activation $z_i = \sum_j W_{ij} h_j$도 같은 셈을 한다. weight가 평균 0이고 입력과 independent(독립)이면 다음이 성립한다.

$$\mathrm{Var}(z_i) = n_{\text{in}}\,\mathrm{Var}(W)\,\mathbb{E}\big[h_j^2\big]$$

$n_{\text{in}}$은 입력 수, $\mathrm{Var}(W)$는 weight 원소 하나의 variance, $\mathbb{E}[h_j^2]$는 입력 원소의 제곱 평균이다. bias는 0으로 둔다. 입력의 평균이 0이면 $\mathbb{E}[h_j^2]$는 입력의 variance와 같다. 이 배율 $n_{\text{in}}\mathrm{Var}(W)$가 1이 아니면, layer를 지날 때마다 그 배율이 곱해진다.

**Xavier initialization.** Glorot·Bengio는 forward pass(순전파) 관점에서는 layer마다 activation의 variance가 같기를, backward pass 관점에서는 layer마다 back-propagated gradient의 variance가 같기를 바란다 [@Glorot2010]. 분석은 초기화 시점에 activation function이 linear regime(0에서 미분값이 1인 대칭 함수의 0 근처)에 있다는 가정 위에 선다 [@Glorot2010]. 두 조건은 모든 layer에서 $n_{\text{in}}\mathrm{Var}(W) = 1$과 $n_{\text{out}}\mathrm{Var}(W) = 1$이고, 둘의 절충으로 다음을 제안한다 [@Glorot2010].

$$\mathrm{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$

$n_{\text{out}}$은 layer의 출력 수다. 논문이 실제로 쓴 꼴은 이 variance를 갖는 uniform distribution이다 [@Glorot2010].

$$W \sim U\!\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}},\ \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\,\right]$$

uniform distribution $U(-a, a)$의 variance는 $a^2/3$이므로 위 두 식의 variance가 같다. 논문은 이것을 normalized initialization이라 부르고, 당시 흔히 쓰던 $U[-1/\sqrt{n}, 1/\sqrt{n}]$를 standard initialization이라 부른다 [@Glorot2010]. standard initialization은 $n\mathrm{Var}(W) = 1/3$이 되어 back-propagated gradient의 variance가 layer에 따라 줄어든다 [@Glorot2010]. tanh 망에서 학습을 시작할 때 standard initialization은 gradient의 variance가 입력 쪽 layer로 갈수록 작아졌지만, normalized initialization에서는 그런 감소가 보이지 않았다 [@Glorot2010]. He 등은 이 초기화가 Caffe에서 「Xavier」 초기화라 불린다고 적는다 [@He2015]. Goodfellow 등은 이 식이 nonlinearity 없는 matrix multiplication(행렬 곱)의 사슬이라는 가정으로 유도됐고, 실제 망은 이 가정을 어기지만 linear model(선형 모델)용으로 만든 많은 전략이 nonlinear 망에서도 꽤 잘 동작한다고 쓴다 [@Goodfellow2016].

**He initialization.** He 등은 Xavier의 유도가 activation이 linear라는 가정에 기대고, 이 가정이 ReLU에 맞지 않는다고 지적한다 [@He2015]. ReLU의 출력은 평균이 0이 아니다. weight가 0을 중심으로 대칭이고 bias가 0이면 pre-activation이 0을 중심으로 대칭이 되어, ReLU는 그 절반을 0으로 만든다. 그래서 $\mathbb{E}[h^2]$이 앞 layer pre-activation variance의 절반이 되고, 다음 관계를 얻는다 [@He2015].

$$\mathrm{Var}\big(z^{(\ell)}\big) = \tfrac{1}{2}\, n_{\text{in}}\,\mathrm{Var}(W)\,\mathrm{Var}\big(z^{(\ell-1)}\big)$$

신호를 지수적으로 줄이거나 키우지 않을 충분조건은 $\tfrac{1}{2}n_{\text{in}}\mathrm{Var}(W) = 1$이고, 여기서 평균 0, standard deviation $\sqrt{2/n_{\text{in}}}$인 Gaussian 초기화를 얻는다 [@He2015]. bias는 0으로 둔다 [@He2015]. backward pass 쪽 조건은 $n_{\text{in}}$ 대신 출력 쪽 연결 수를 쓴 $\tfrac{1}{2}n_{\text{out}}\mathrm{Var}(W) = 1$이고, He 등은 두 식 가운데 하나만 써도 충분하다고 쓴다 [@He2015]. 음수 쪽 slope가 $a$인 PReLU로 넓히면 조건은 $\tfrac{1}{2}(1 + a^2)n_{\text{in}}\mathrm{Var}(W) = 1$이 되고, $a = 0$이면 ReLU, $a = 1$이면 linear인 Xavier의 경우가 된다 [@He2015].

He 등은 Xavier를 ReLU 망에 쓰면 $L$개 layer 뒤의 standard deviation이 자기들 방식의 $1/\sqrt{2}^{\,L}$이 된다고 계산한다 [@He2015]. §3.2의 ReLU에서 Xavier의 activation이 layer 1의 0.592에서 layer 20의 $8.2 \times 10^{-4}$로 준 것이 이 계산과 맞는다. 19개 layer를 지나며 $1/\sqrt{2}$씩 줄면 $0.592 \times (1/\sqrt{2})^{19} = 8.2 \times 10^{-4}$이다. standard deviation $2/\sqrt{n_{\text{in}}}$은 배율이 $\tfrac{1}{2} \cdot 4 = 2$라 standard deviation이 layer마다 $\sqrt{2}$배가 되어, $1.18 \times (\sqrt{2})^{19} \approx 854$로 측정값 859에 가깝다. ImageNet의 ReLU 모델에서 22층 모델은 두 초기화 모두 수렴했지만 He 초기화가 오류를 더 일찍 줄이기 시작했고, 30층 모델은 He 초기화만 수렴하고 Xavier는 학습이 완전히 멈췄다 [@He2015]. 다만 accuracy를 비교한 논문 표 2의 ReLU 모델에서는 두 초기화의 오류가 비슷해 어느 쪽도 뚜렷이 낫지 않았다 [@He2015].

> **주의** 이 조건들은 초기화 시점의 계산이다. Glorot·Bengio는 학습이 진행되면 weight가 activation과 independent하지 않게 되고 linearity 가정도 깨지므로, 초기화 때의 단순한 variance 계산을 학습 중의 동역학에는 쓸 수 없다고 쓴다 [@Glorot2010]. Goodfellow 등도 초기 weight의 최적 기준이 최적 성능으로 이어지지 않는 일이 많아, 실제로는 weight scale을 이론이 예측한 값 근처에 최적값이 있는 hyperparameter로 다루는 것이 보통이라고 쓴다 [@Goodfellow2016].

### 4.3 PyTorch의 기본값과 nn.init

[4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)에서 본 대로 `nn.Linear`는 weight와 bias를 모두 $U(-\sqrt{k}, \sqrt{k})$, $k = 1/n_{\text{in}}$에서 뽑는다 [@PyTorch2026]. 소스의 `Linear.reset_parameters`는 weight에 `init.kaiming_uniform_(weight, a=math.sqrt(5))`를 부르고, 주석은 이것이 $U(-1/\sqrt{n_{\text{in}}}, 1/\sqrt{n_{\text{in}}})$와 같다고 적는다 [@PyTorch2026h]. 이 기본값은 Xavier도 He도 아니다. standard deviation이 $1/\sqrt{3n_{\text{in}}}$이라 $n_{\text{in}}\mathrm{Var}(W) = 1/3$이고, weight는 Glorot·Bengio의 standard initialization과 같은 꼴이다. bias를 빼고 보면 ReLU를 지날 때마다 activation의 제곱 평균이 $\tfrac{1}{2} \cdot \tfrac{1}{3} = 1/6$배가 된다.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
w = nn.Linear(256, 256).weight                          # 기본 초기값
print(f"{w.std().item():.4f} {1 / math.sqrt(3 * 256):.4f} {w.abs().max().item():.4f}")
g = nn.init.calculate_gain
print(g("relu"), g("leaky_relu"), g("tanh"), g("leaky_relu", math.sqrt(5)))
torch.manual_seed(0)
mine = torch.randn(256, 256) * math.sqrt(2 / 256)      # 직접 짠 He 초기화, fan_in = 256
torch.manual_seed(0)
ref = nn.init.kaiming_normal_(torch.empty(256, 256), nonlinearity="relu")
print((mine - ref).abs().max().item(), f"{ref.std().item():.4f} {math.sqrt(2 / 256):.4f}")
```

```text
0.0360 0.0361 0.0625
1.4142135623730951 1.4141428569978354 1.6666666666666667 0.5773502691896257
0.0 0.0883 0.0884
```

첫 줄은 `nn.Linear(256, 256)`이 뽑은 weight의 standard deviation 0.0360과 계산값 $1/\sqrt{3 \cdot 256} = 0.0361$, 절댓값의 최댓값 0.0625($= 1/\sqrt{256}$)다. 둘째 줄은 `calculate_gain`이 돌려주는 권장 gain이다. 문서의 표는 ReLU에 $\sqrt{2}$, tanh에 $5/3$, leaky ReLU에 $\sqrt{2/(1 + \text{negative\_slope}^2)}$를 준다 [@PyTorch2026h]. `leaky_relu`에 slope를 주지 않으면 0.01로 계산하므로 $\sqrt{2}$보다 조금 작다 [@PyTorch2026h]. slope $\sqrt{5}$를 주면 gain이 $\sqrt{1/3} = 0.5774$다. `kaiming_uniform_`은 $\text{std} = \text{gain}/\sqrt{\text{fan}}$을 구한 뒤 uniform의 경계를 $\sqrt{3} \times \text{std}$로 잡으므로 [@PyTorch2026h], 경계는 $\sqrt{1/3} \cdot \sqrt{3}/\sqrt{n_{\text{in}}} = 1/\sqrt{n_{\text{in}}}$이다. `a=math.sqrt(5)`가 기본값을 만드는 방식이 이것이다. 셋째 줄은 직접 짠 He 초기화 $\sqrt{2/n_{\text{in}}} \cdot \mathcal{N}(0, 1)$과 `nn.init.kaiming_normal_`의 비교다. 같은 seed에서 최대 차이가 0.0이다.

이제 직접 짠 He 초기화와 기본값으로 ReLU layer 20개를 쌓아 activation의 standard deviation을 비교한다. 두 경우 모두 bias는 0이다.

```python
import math
import torch
from torch import nn

for init in ("기본", "He"):
    torch.manual_seed(0)
    h = torch.randn(256, 64)                            # (B, D) = (256, 64), standard deviation 1
    stds = []
    for layer in range(20):
        W = nn.Linear(64, 64).weight.detach()           # 기본: U(±1/8), standard deviation 1/√(3·64)
        if init == "He":
            W = torch.randn(64, 64) * math.sqrt(2 / 64) # 직접 짠 He: standard deviation √(2/64)
        h = torch.relu(h @ W.T)                         # bias 0
        stds.append(h.std().item())
    print(init, [f"{stds[l - 1]:.3g}" for l in (1, 5, 10, 20)])
```

```text
기본 ['0.335', '0.00793', '9.03e-05', '1.12e-08']
He ['0.826', '0.571', '0.58', '0.229']
```

기본값은 layer 1의 0.335에서 layer 20의 $1.12 \times 10^{-8}$로 줄었다. layer마다 제곱 평균이 1/6배이므로 standard deviation은 $1/\sqrt{6} \approx 0.408$배씩 준다. 계산으로 어림한 layer 20의 값 $1.4 \times 10^{-8}$과 같은 규모다. He는 0.826에서 시작해 0.571, 0.58, 0.229였다. expectation으로는 크기가 유지되지만 폭 64에서는 한 번의 초기화가 흔들린다(§3.2). §3.2의 그림에서 기본값의 activation이 0에 가까워지지 않고 0.04~0.05에 머문 것은 bias 때문이다. 기본값의 bias도 $U(\pm 1/8)$에서 뽑으므로, layer마다 standard deviation 0.072짜리 값이 pre-activation에 더해진다. 그러면 pre-activation의 variance는 layer마다 $1/6$배가 된 뒤 $1/192$이 더해져, 입력과 상관없이 0.00625로 다가간다. 그때 ReLU 출력의 standard deviation은 0.046으로, 측정값과 맞는다. 깊은 layer의 activation 크기는 입력이 아니라 bias가 정하는 셈이다.

`torch.nn.init`의 함수는 다음과 같다. 모두 parameter 초기화용이라 `torch.no_grad()` 모드에서 돌고 autograd에 기록되지 않는다 [@PyTorch2026h].

| 함수 | 뽑는 distribution | 기본 인자 |
|---|---|---|
| `xavier_uniform_` | $U(-a, a)$, $a = \text{gain}\sqrt{6/(\text{fan\_in} + \text{fan\_out})}$ | `gain=1.0` |
| `xavier_normal_` | $\mathcal{N}(0, \text{std}^2)$, $\text{std} = \text{gain}\sqrt{2/(\text{fan\_in} + \text{fan\_out})}$ | `gain=1.0` |
| `kaiming_uniform_` | $U(-b, b)$, $b = \text{gain}\sqrt{3/\text{fan\_mode}}$ | `a=0`, `mode='fan_in'`, `nonlinearity='leaky_relu'` |
| `kaiming_normal_` | $\mathcal{N}(0, \text{std}^2)$, $\text{std} = \text{gain}/\sqrt{\text{fan\_mode}}$ | `kaiming_uniform_`과 같다 |

표의 식과 기본 인자는 PyTorch 2.11 문서의 것이다 [@PyTorch2026h]. `kaiming_*`의 기본 `nonlinearity='leaky_relu'`는 `a=0`과 함께 쓰이므로 gain이 $\sqrt{2/(1 + 0)} = \sqrt{2}$로, ReLU와 같다. 문서는 `mode='fan_in'`(기본)이 forward pass에서, `mode='fan_out'`이 backward pass에서 weight variance의 크기를 보존한다고 적는다 [@PyTorch2026h]. 뜻은 §4.2의 두 조건이다. `fan_in`은 $n_{\text{in}}$으로 나눠 layer를 지나는 activation의 variance를, `fan_out`은 $n_{\text{out}}$으로 나눠 back-propagated gradient의 variance를 유지한다. fan_in과 fan_out은 `Linear`처럼 weight를 `x @ w.T`로 쓰고 shape가 `[fan_out, fan_in]`이라고 가정해 계산하므로, `x @ w`로 쓰는 `[fan_in, fan_out]` weight에는 `w.T`를 넘겨야 한다 [@PyTorch2026h]. 이 책의 weight는 `(out, in)`이라 그대로 넘기면 된다.

> **표준과 관례** 이름이 문서마다 다르다. Glorot·Bengio의 normalized initialization을 He 등은 Caffe의 이름을 따라 「Xavier」 초기화라 적고 [@He2015], PyTorch는 `xavier_uniform_`이 쓰는 방법을 Glorot initialization이라고도 부른다 [@PyTorch2026h]. He 등의 방법은 PyTorch에서 `kaiming_*`이고 He initialization이라고도 부른다 [@PyTorch2026h]. Glorot·Bengio는 uniform distribution을 썼고 forward와 backward 조건을 평균했지만, He 등은 그 결론을 Gaussian distribution이나 한쪽 조건에만 쓰는 것은 간단하다고 적는다 [@He2015]. PyTorch `nn.Linear`의 기본값은 둘 다 아니고 $U(\pm 1/\sqrt{n_{\text{in}}})$이다 [@PyTorch2026].

깊은 망을 학습시키는 다른 길도 있다. layer 안에서 activation을 normalize하는 normalization(정규화) layer는 [4.6장 §4](04-06-regularization-normalization.md#4-batch-normalization)와 [§5](04-06-regularization-normalization.md#5-layer-normalization)에서 보았다. layer 몇 개를 건너뛰어 입력을 출력에 더하는 residual connection(잔차 연결)은 [5.2장](../part05-architectures/05-02-vgg-resnet.md#4-residual-connection)에서 본다. 이미 학습된 weight에서 시작하는 경우는 「헷갈리기 쉬운 점」에서 짚는다.

## 5. gradient clipping

### 5.1 norm을 자르기와 원소를 자르기

§2의 발산은 모든 step에서 걸음이 너무 큰 경우였다. 대부분의 step은 괜찮은데 가끔 아주 큰 gradient가 나오는 경우도 있다. Goodfellow 등은 layer가 많은 neural network에 큰 weight 여러 개가 곱해져 생기는 절벽 같은 아주 가파른 영역(cliff)이 있고, 그 벽면에서의 gradient update는 parameter를 아주 멀리 보낼 수 있다고 쓴다 [@Goodfellow2016]. gradient는 아주 작은 영역 안에서의 최적 방향을 알려 줄 뿐 최적의 step 크기는 알려 주지 않는다는 것이 gradient clipping의 기본 생각이다 [@Goodfellow2016]. 그래서 걸음이 너무 크면 크기를 줄인다.

자르는 방식은 둘이다. 하나는 mini-batch에서 구한 parameter gradient를 update 바로 전에 원소마다 자르는 것이고, 다른 하나는 gradient 전체의 norm $\lVert\mathbf{g}\rVert$를 자르는 것이다 [@Goodfellow2016]. Pascanu 등이 제안한 norm clipping은 norm이 threshold $v$를 넘으면 다음과 같이 줄인다 [@Pascanu2013; @Goodfellow2016].

$$\mathbf{g} \leftarrow \frac{v}{\lVert\mathbf{g}\rVert}\,\mathbf{g} \qquad \text{if } \lVert\mathbf{g}\rVert > v$$

$\mathbf{g}$는 모든 parameter의 gradient를 이어 붙인 vector(벡터), $v$는 정해 둔 threshold다. 크기만 $v$로 줄고 방향은 그대로다. Goodfellow 등은 norm clipping이 weight와 bias를 포함한 모든 parameter의 gradient를 한 배율로 함께 줄이므로 각 step이 여전히 gradient 방향이라는 장점이 있지만, 실험으로는 두 방식이 비슷하게 동작한다고 쓴다 [@Goodfellow2016]. Pascanu 등도 원소마다 자르는 Mikolov의 방식과 자기들의 방식이 실제로 비슷하게 동작한다고 적는다 [@Pascanu2013].

PyTorch에서는 두 함수가 이 일을 한다.

- `torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None)`은 모든 parameter gradient를 한 vector로 이어 붙인 것처럼 전체 norm을 계산하고 gradient를 제자리에서 고치며, 그 전체 norm을 돌려준다 [@PyTorch2026h]. 곱하는 배율은 다음과 같다. 배율을 1.0에서 막아, 전체 norm이 `max_norm`을 넘을 때만 gradient를 줄인다 [@PyTorch2026h].

    $$\min\!\left(\frac{\texttt{max\_norm}}{\texttt{total\_norm} + 10^{-6}},\ 1\right)$$

- `torch.nn.utils.clip_grad_value_(parameters, clip_value)`는 gradient를 원소마다 $[-\texttt{clip\_value}, \texttt{clip\_value}]$ 범위로 자르고 제자리에서 고친다 [@PyTorch2026h].

부르는 자리는 `loss.backward()`와 `opt.step()` 사이다. gradient가 계산된 뒤, parameter를 고치기 전이어야 한다. 직접 짠 norm clipping과 `clip_grad_norm_`을 같은 gradient에 적용해 비교한다.

```python
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
loss = nn.functional.mse_loss(model(torch.randn(64, 10)), 10 * torch.randn(64, 1))
grads = torch.autograd.grad(loss, list(model.parameters()))
total = torch.cat([g.flatten() for g in grads]).norm()  # 모든 gradient를 한 vector로 본 L2 norm
coef = min(1.0 / (total.item() + 1e-6), 1.0)            # 직접 구현: max_norm 1.0을 넘을 때만 줄인다
for p, g in zip(model.parameters(), grads):
    p.grad = g.clone()
ref = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
diff = max((g * coef - p.grad).abs().max().item() for g, p in zip(grads, model.parameters()))
after = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
print(f"{total.item():.4f} {ref.item():.4f} {diff} {after.item():.4f}")
for p, g in zip(model.parameters(), grads):
    p.grad = g.clone()
nn.utils.clip_grad_value_(model.parameters(), clip_value=0.1)   # 원소마다 [-0.1, 0.1]로
v = torch.cat([p.grad.flatten() for p in model.parameters()])
print(f"{v.max().item():.4f} {v.min().item():.4f} {v.norm().item():.4f}")
```

```text
10.0176 10.0176 0.0 1.0000
0.1000 -0.1000 1.6407
```

첫 줄은 직접 계산한 전체 norm, `clip_grad_norm_`이 돌려준 norm, 두 방식으로 자른 gradient의 최대 차이, 자른 뒤의 norm이다. 전체 norm 10.0176을 `max_norm` 1.0으로 줄이려고 모든 원소에 약 0.0998을 곱했고, 두 방식의 차이는 0.0이다. 돌려주는 값은 자르기 전의 norm이라는 점을 기억한다. 둘째 줄은 같은 gradient에 `clip_grad_value_(0.1)`을 적용한 결과다. 원소는 $\pm 0.1$ 안에 들어왔지만 전체 norm은 1.6407이다. 원소마다 따로 자르므로 원소 사이의 비율이 바뀌고, gradient의 방향도 바뀐다.

threshold는 hyperparameter가 하나 더 느는 것이다 [@Pascanu2013]. Pascanu 등은 충분히 많은 update에서 평균 gradient norm을 보는 것을 threshold를 정하는 heuristic 하나로 들고, 그들의 경험으로는 그 평균의 절반에서 열 배까지의 값도 수렴했다고 쓴다 [@Pascanu2013]. 그 논문의 합성 task(과제) 실험은 threshold를 1로 두었지만 [@Pascanu2013], 이것은 그 실험의 설정이지 정해진 관례값이 아니다.

### 5.2 큰 gradient를 만드는 batch

정답이 크게 틀린 예제 하나가 섞인 regression 데이터로 큰 gradient를 만들어 본다. 입력 10개짜리 데이터 1,000개 가운데 예제 0의 정답만 1000으로 바꾸고, 10-32-1 MLP를 SGD(learning rate 0.01, batch 32)로 학습한다. 학습 상태는 예제 0을 뺀 999개의 MSE로 잰다. 아래 블록은 예제 0이 든 batch 하나로 한 step만 가 본다.

```python
import torch
from torch import nn

torch.manual_seed(0)                                    # clip_outlier.py의 seed 0 데이터
X = torch.randn(1000, 10)
y = X @ torch.randn(10, 1) + 0.1 * torch.randn(1000, 1)
y[0] = 1000.0                                           # 정답이 크게 틀린 예제 하나
mse = nn.functional.mse_loss
for max_norm in (None, 1.0):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    clean = lambda: round(mse(model(X[1:]), y[1:]).item(), 3)   # 예제 1~999의 loss
    before = clean()
    opt.zero_grad()
    mse(model(X[:32]), y[:32]).backward()               # 예제 0이 든 batch
    g = nn.utils.clip_grad_norm_(model.parameters(), max_norm or float("inf"))
    opt.step()
    print(max_norm, round(g.item(), 1), before, clean())
```

```text
None 139.0 16.682 19.98
1.0 139.0 16.682 16.691
```

출력은 `max_norm`, 자르기 전 gradient norm, step 전후의 loss다. 이 batch의 gradient norm은 139.0이다. clipping 없이 한 step을 가자 예제 0을 뺀 loss가 16.682에서 19.98로 올랐다. `max_norm` 1.0으로 자르면 같은 방향으로 $1/139 \approx 0.0072$배만 가므로 16.691로 거의 그대로다.

정답을 바꾼 예제 0 같은 예제를 outlier(이상치)라 하고, 아래 표는 예제 0이 든 batch로 가는 step을 outlier step이라 적는다. 3 epoch 동안 학습하며 clipping 없음, threshold $\tau$, $10\tau$를 seed 0~4로 비교했다. $\tau$는 clipping 없는 실행에서 예제 0이 들지 않은 batch들의 gradient norm 평균으로, Pascanu 등의 heuristic을 따랐다. 설정은 실행 전에 정해 두었고, 코드는 `clip_outlier.py`다.

| 조건 | 첫 outlier step 직전 | 직후 | 그 뒤 최댓값 | 3 epoch 뒤 |
|---|---|---|---|---|
| clipping 없음 | 9.22 ± 3.31 | 198 ± 411 | 653 ± 937 | 5.17 ± 2.22 |
| $10\tau$ | 9.22 ± 3.31 | 16.2 ± 10.8 | 34.3 ± 50.9 | 1.37 ± 0.94 |
| $\tau$ | 9.22 ± 3.31 | 9.39 ± 3.16 | 9.39 ± 3.16 | 0.196 ± 0.062 |

값은 예제 0을 뺀 999개의 MSE이고, 다섯 seed의 평균 ± standard deviation(seed 수 − 1로 나눔)이다. $\tau$는 seed마다 8.7~35.0이었고, 예제 0이 든 step의 gradient norm은 149~1229로 그 seed의 $\tau$의 13~56배였다.

clipping이 없으면 예제 0이 든 step마다 loss가 튀었다. seed 0에서는 첫 outlier step 직후 6.81에서 933으로, 그 뒤 최댓값은 2304였다. 평균과 standard deviation이 큰 것은 seed마다 튀는 크기가 크게 달라서다. $\tau$로 자르면 튀는 일이 없었고 3 epoch 뒤 loss도 가장 낮았다. $10\tau$는 그 사이였다. 다만 $\tau$는 보통 batch의 평균 norm이라, norm이 평균보다 큰 보통 batch도 함께 잘린다. 이 실험은 그 효과를 outlier에 대한 효과와 따로 떼어 재지 않았다. Goodfellow 등은 여러 mini-batch에서 norm을 자른 gradient의 평균이, 예제 전체로 구한 gradient의 norm을 자른 것과 같지 않다고 쓴다 [@Goodfellow2016]. 그래서 norm clipping은 gradient를 한쪽으로 치우치게 하는데(원문의 heuristic bias), 같은 책은 그 치우침이 경험적으로 쓸모 있다고 본다 [@Goodfellow2016].

이 실험의 큰 gradient는 데이터의 잘못된 정답에서 왔다. clipping은 그 피해를 줄였을 뿐 정답을 고치지는 않는다. 정답에 outlier가 섞이는 문제를 loss로 다루는 법은 [4.4장 §2.2](04-04-loss-functions.md#22-huber-loss)에 있고, 데이터를 먼저 보는 것은 §7의 첫 단계다.

clipping이 무엇을 못 하는지도 분명하다. Goodfellow 등은 gradient clipping이 exploding gradient에는 도움이 되지만 vanishing gradient에는 도움이 되지 않는다고 쓴다 [@Goodfellow2016]. 줄이기만 하고 키우지는 않기 때문이다. 폭주가 심해 gradient가 수치적으로 `inf`나 `nan`이 되면, 크기 $v$의 무작위 step을 밟아 수치적으로 불안정한 위치를 벗어나는 방법도 있다고 같은 책은 적는다 [@Goodfellow2016]. Pascanu 등은 RNN 실험에서 training error와 test error가 함께 좋아진 것을 근거로, clipping이 regularizer가 아니라 optimization 문제를 푼다고 해석한다 [@Pascanu2013].

> **핵심** gradient clipping은 `backward()` 뒤 `step()` 전에 gradient norm이 threshold를 넘을 때만 크기를 줄인다. 가끔 나오는 큰 gradient에서 parameter가 멀리 튀는 것을 막지만, 사라지는 gradient는 키우지 못한다.

## 6. local minimum·saddle point·plateau

[3.1장 §3.4](../part03-ml-basics/03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)에서 neural network의 loss는 convex가 아니라 local minimum이 여럿 있을 수 있다고 했다. 학습이 높은 loss에서 멈추면 흔히 local minimum에 갇혔다고 말하지만, Goodfellow 등은 그 밖에도 학습을 막는 지형을 여럿 든다 [@Goodfellow2016]. 이 절은 그것들을 출처가 말하는 범위 안에서 본다. gradient가 0인 점을 critical point(임계점)라 하고, local minimum·local maximum·saddle point(안장점)가 모두 여기에 든다 [@Goodfellow2016].

**local minimum.** 한 layer에서 unit $i$와 $j$의 들어오는 weight와 나가는 weight를 함께 맞바꿔도 같은 모델이다 [@Goodfellow2016]. 그래서 local minimum 하나를 찾으면 그 unit 순서를 바꾼 점들도 모두 같은 loss의 local minimum이다. unit $n$개짜리 layer가 $m$개면 hidden unit을 $n!^m$가지로 배열할 수 있고, 이렇게 생기는 local minimum들은 loss가 모두 같아 문제가 되는 non-convexity가 아니다 [@Goodfellow2016]. loss가 높은 local minimum이 실용적인 망에 많은지, 알고리즘이 그것을 만나는지는 열린 문제다 [@Goodfellow2016]. 같은 책은 충분히 큰 망에서는 대부분의 local minimum이 loss가 낮다고 전문가들이 「짐작한다(suspect)」고 쓴다 [@Goodfellow2016]. 확정된 사실이 아니라 짐작이다. 그 대신 local minimum이 문제인지 배제하는 검사를 하나 준다. gradient norm을 시간에 따라 그려서, norm이 무시할 만큼 작아지지 않으면 문제는 local minimum도 다른 critical point도 아니다 [@Goodfellow2016]. 반대로 고차원에서 local minimum이 문제라고 확정하기는 매우 어렵다 [@Goodfellow2016].

**saddle point.** gradient가 0인 점 가운데 Hessian이 양과 음의 eigenvalue를 모두 갖는 점이 saddle point다 [@Goodfellow2016]. 한 단면에서는 local minimum처럼, 다른 단면에서는 local maximum처럼 보인다 [@Goodfellow2016]. Goodfellow 등은 많은 random function 부류에서 저차원에서는 local minimum이 흔하지만 고차원에서는 드물고 saddle point가 흔하며, saddle point 대 local minimum 수의 기대 비가 차원에 지수적으로 늘어난다고 쓴다 [@Goodfellow2016]. Dauphin 등은 고차원 non-convex optimization의 더 깊은 어려움이 높은 오류의 local minimum보다 saddle point가 아주 많다는 데서 온다고 주장한다 [@Dauphin2014]. saddle point는 높은 오류의 plateau로 둘러싸여 학습을 크게 늦추고, local minimum이 있는 것 같은 착각을 줄 수 있다 [@Dauphin2014]. 그들의 실험은 down-sample한 MNIST와 CIFAR-10으로 학습한 작은 MLP에서 Newton's method(Hessian을 써서 gradient가 0인 점을 찾는 방법)로 critical point를 찾아 잰 것이고, 이론은 random Gaussian error function에 대한 결과다 [@Dauphin2014]. 실험의 작은 MLP보다 훨씬 큰 망에 그대로 넓혀 읽지 않는다.

gradient만 쓰는 방법에 saddle point가 주는 영향도 분명하지 않다 [@Goodfellow2016]. saddle point 근처에서 gradient가 아주 작아질 수 있지만, gradient descent는 경험적으로 많은 경우 saddle point를 벗어나는 것으로 보인다 [@Goodfellow2016]. Dauphin 등은 gradient descent가 음의 곡률 방향을 따라 saddle point에서 밀려나지만 그 밀려남이 plateau 때문에 느릴 수 있다고 쓴다 [@Dauphin2014]. 반면 Newton's method는 바로 그런 점을 찾도록 설계되어, 알맞게 고치지 않으면 saddle point로 뛰어들 수 있다 [@Goodfellow2016].

작은 함수로 그 느림을 본다. $J(x, y) = x^2 + y^4/4 - y^2/2$는 $(0, 0)$에서 gradient가 0이고 Hessian이 $\mathrm{diag}(2, -1)$이라 saddle point다. minimum은 $(0, \pm 1)$이고 거기서 $J = -1/4$다. saddle point 바로 옆 $(1, 10^{-6})$에서 learning rate 0.1로 gradient descent를 한다.

```python
import torch

J = lambda p: p[0] ** 2 + p[1] ** 4 / 4 - p[1] ** 2 / 2  # (0, 0)은 saddle point, (0, ±1)이 minimum
p = torch.tensor([1.0, 1e-6], dtype=torch.float64, requires_grad=True)
for step in range(201):
    loss = J(p)
    (g,) = torch.autograd.grad(loss, p)
    if step % 50 == 0:
        print(step, f"J {loss.item():.4f}  grad norm {g.norm().item():.2e}  p {p.detach().numpy().round(4)}")
    with torch.no_grad():
        p -= 0.1 * g                                     # gradient descent, learning rate 0.1
```

```text
0 J 1.0000  grad norm 2.00e+00  p [1. 0.]
50 J -0.0000  grad norm 1.21e-04  p [0.     0.0001]
100 J -0.0001  grad norm 1.38e-02  p [0.     0.0138]
150 J -0.2358  grad norm 2.08e-01  p [0.     0.8727]
200 J -0.2500  grad norm 4.70e-06  p [0. 1.]
```

$x$는 step마다 $1 - 0.1 \cdot 2 = 0.8$배로 빨리 줄고, $y$는 0 근처에서 약 $1 + 0.1 = 1.1$배로 천천히 는다. step 50에서 $J$는 0, gradient norm은 $1.2 \times 10^{-4}$로, loss가 멈춘 것처럼 보인다. 그러나 이곳은 minimum이 아니다. step 100까지도 $J$는 거의 0이다가, step 150에 $-0.2358$로 내려가 step 200에 minimum의 $-0.25$에 닿았다. $y$가 $10^{-6}$에서 0.1까지 크는 데만 $\log(10^5)/\log(1.1) \approx 121$ step이 필요하다. saddle point에 가까이 들어올수록 빠져나오는 데 오래 걸린다.

**plateau와 cliff.** gradient와 Hessian이 모두 0인 넓고 평평한 영역은 모든 수치 optimization 알고리즘에 큰 문제이고, 일반적인 optimization 문제에서는 그런 영역이 objective function(목적 함수) 값이 높은 곳일 수 있다 [@Goodfellow2016]. 이 장은 gradient가 0에 가까운 넓고 평평한 loss 영역을 plateau라 부른다. 반대 극단의 cliff는 §5에서 보았다.

**ill-conditioning.** Hessian의 condition number(조건수)가 크면 gradient descent가 느리다는 것은 [4.5장 §2.1](04-05-optimizers-learning-rate.md#21-좁은-골짜기에서-gradient-descent가-느린-까닭)에서 보았다. Goodfellow 등은 ill-conditioning이 아주 작은 step도 loss를 올리게 만들어 SGD가 「멈춘」 것처럼 보이게 할 수 있다고 쓴다 [@Goodfellow2016]. gradient를 $\mathbf{g}$라 하면, gradient의 반대 방향으로 learning rate $\eta$만큼 가는 gradient descent의 한 step $-\eta\mathbf{g}$는 2차까지 어림해 loss를 다음만큼 바꾼다 [@Goodfellow2016].

$$\tfrac{1}{2}\eta^2\mathbf{g}^\top\mathbf{H}\mathbf{g} - \eta\,\mathbf{g}^\top\mathbf{g}$$

$\mathbf{H}$는 Hessian이고, 앞 항은 곡률 때문에 loss가 느는 양, 뒤 항은 gradient를 따라 loss가 주는 양이다. 앞 항이 뒤 항보다 커지면 그 step은 loss를 올린다 [@Goodfellow2016]. 많은 경우 gradient norm은 학습 내내 크게 줄지 않는데 곡률 항 $\mathbf{g}^\top\mathbf{H}\mathbf{g}$가 10배 넘게 커져, learning rate를 줄여야 하므로 gradient가 커도 학습이 아주 느려진다 [@Goodfellow2016].

이 모두가 critical point에 도착하는 것을 전제로 하지도 않는다. Goodfellow 등은 gradient descent가 어떤 critical point에도 이르지 않는 일이 많다고 쓰고, object detection(객체 검출)용 convolutional neural network(CNN, 합성곱 신경망)에서 학습 내내 gradient norm이 늘었는데도 validation set(검증 세트)의 classification(분류) 오류는 낮게 내려간 예를 든다 [@Goodfellow2016].

> **주의** 「local minimum에 갇혔다」는 말은 확인하기 어렵다. 높은 loss에서 멈췄다면 먼저 gradient norm을 본다. norm이 작지 않으면 local minimum은 원인이 아니다. norm이 작아도 saddle point 근처의 plateau일 수 있다. saddle point가 고차원에서 local minimum보다 흔하다는 주장은 random function과 작은 망에서 나온 것이다.

## 7. 진단 순서

loss가 줄지 않거나 높은 값에서 멈출 때 이 장은 다음 순서를 권한다. 데이터나 구현에 문제가 남아 있으면 layer별 통계나 learning rate를 바꾼 결과를 읽기 어려우므로, 앞 단계에서 잡히는 원인부터 없앤다. loss가 커지다 `inf`·`nan`이 되는 발산이면 이 순서 대신 §2대로 learning rate부터 본다. 순서 자체는 이 장이 고른 정리이고, 각 단계의 근거는 아래에 적었다.

```mermaid
flowchart TD
    A["1 데이터와 label(라벨)을 직접 본다"] --> B["2 첫 loss가 기준값 근처인가"]
    B --> C["3 아주 작은 데이터를 외우는가"]
    C --> D["4 gradient checking(기울기 검사)<br/>backward를 직접 짰을 때"]
    D --> E["5 layer별 activation·gradient 통계"]
    E --> F["6 learning rate를 바꿔 본다"]
```

그림: loss가 줄지 않거나 멈출 때 이 장이 권하는 진단 순서. 위에서 문제가 잡히면 고치고 처음부터 다시 본다.

1. **데이터와 label.** 입력과 정답이 제대로 묶였는지, 정답이 이상한 값이 아닌지 몇 개를 직접 본다. §5.2처럼 정답 하나가 틀려도 큰 gradient가 생긴다.
2. **첫 loss.** 학습 전 loss가 고르게 찍을 때의 값 근처인지 본다. class $K$개 classification이면 class 비율과 상관없이 $\log K$다. 모든 class에 $1/K$를 주는 모델의 loss는 정답이 무엇이든 $\log K$이기 때문이다([4.4장 §4.1](04-04-loss-functions.md#41-cross-entropy는-nat로-잰다)). class 비율로 찍을 때의 entropy는 다른 기준이다. 입력을 쓰지 않고 class 비율만 배운 모델의 loss라, 학습한 loss가 이 값에서 멈추면 입력을 쓰지 않는 모델보다 나을 것이 없다. §4.1의 0 초기화가 학습 뒤 낸 0.6907이 그 값이었다. Goodfellow 등은 output unit의 bias를 training set 출력의 marginal 통계(입력과 상관없이 본 출력의 분포, classification이면 class 비율)에 맞게 초기화하면 이로운 경우가 많다고 쓴다 [@Goodfellow2016]. weight가 작아 출력이 bias로 정해지는 동안에는 그렇게 초기화한 모델의 첫 loss가 그 entropy 근처에서 시작한다. 첫 loss가 기준에서 크게 벗어나면 출력의 크기나 loss에 넘긴 값을 의심한다.
3. **아주 작은 데이터.** Goodfellow 등은 training set의 error가 높으면 아주 작은 dataset(데이터셋)을 맞춰 보라고 한다 [@Goodfellow2016]. 보통은 작은 모델도 충분히 작은 dataset은 맞출 수 있고, 예제 하나도 맞히도록 학습시키지 못하면 대개 training set에서의 optimization을 막는 software 결함이 있다 [@Goodfellow2016]. 이 검사는 예제 몇 개로 넓힐 수 있다 [@Goodfellow2016].
4. **gradient checking.** backward를 직접 짰다면 back-propagation으로 구한 derivative를 finite difference(유한 차분)로 구한 수치 derivative와 비교한다 [@Goodfellow2016]. 방법은 [4.3장 §5.3](04-03-backpropagation.md#53-centered-difference로-검산)에 있다. autograd만 쓴다면 건너뛴다.
5. **layer별 통계.** Goodfellow 등은 activation과 gradient의 histogram을 모아 보라고 권한다 [@Goodfellow2016]. hidden unit의 pre-activation으로 saturation 여부를 알 수 있고, ReLU는 얼마나 자주 꺼지는지와 항상 꺼진 unit이 있는지, tanh는 pre-activation 절댓값의 평균을 본다 [@Goodfellow2016]. 같은 책은 Bottou(2015)의 제안을 따라, mini-batch 한 번의 update 크기가 parameter 크기의 1% 정도이기를 바라고 50%나 0.001%이기를 바라지 않는다고 전한다 [@Goodfellow2016]. §3.2의 측정이 이 단계다.
6. **learning rate.** 위에서 문제가 없으면 learning rate를 바꿔 본다. learning rate가 너무 크면 training error가 오르고(§2), 너무 작으면 학습이 느릴 뿐 아니라 높은 training error에 영구히 멈출 수도 있다 [@Goodfellow2016]. 같은 책은 이 효과가 잘 이해되지 않았고 convex loss에서는 일어나지 않는다고 덧붙인다 [@Goodfellow2016].

### 7.1 오류 없이 틀리는 버그

다음 버그들은 오류를 내지 않고 loss만 나쁘게 만든다. 3단계의 작은 데이터 검사는 optimization을 막는 결함을 드러낼 수 있지만, 결함이 외우기를 오히려 도우면 통과한다. `zero_grad()` 누락은 4.11장의 무작위 label 256개 외우기 검사에서 loss를 오히려 더 빨리 줄였다([4.11장 「확인 문제」](04-11-build-training-loop.md#확인-문제)의 2번). 그런 버그는 정상 루프나 다른 설정과의 비교로 잡는다.

| 버그 | 무슨 일이 생기나 | 볼 곳 |
|---|---|---|
| `zero_grad()`를 빠뜨림 | `.grad`가 step마다 더해져, 지난 gradient까지 합친 방향으로 간다 | [2.5장 §4.4](../part02-math-and-tools/02-05-pytorch-basics.md#44-grad는-더해진다), 아래 블록 |
| softmax(소프트맥스)를 씌운 뒤 `nn.CrossEntropyLoss`에 넣음 | loss가 softmax를 한 번 더 씌워, loss 값이 좁은 범위에 갇히고 확신한 오답의 gradient가 거의 0이 된다 | [4.4장 §3.3](04-04-loss-functions.md#33-softmax를-먼저-씌우면) |
| 평가 때 `model.eval()`을 부르지 않음 | dropout(드롭아웃)과 batch normalization(BatchNorm, 배치 정규화)이 학습 때처럼 동작한다 | [4.6장 §2.3](04-06-regularization-normalization.md#23-modeltrain과-modeleval)·[§4.2](04-06-regularization-normalization.md#42-학습-모드와-eval-모드) |
| shape가 다른 두 tensor(텐서)를 빼거나 곱함 | broadcasting(브로드캐스팅)이 오류 없이 뜻하지 않은 계산을 한다 | [2.1장 §5.4](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#54-오류-없이-틀리는-broadcasting) |
| update 식에서 gradient를 빠뜨림 | 예: $b \leftarrow b - \eta$($\eta$는 learning rate). 입력 분포에 따라서는 다른 parameter가 적응해 성능이 그럭저럭 나올 수 있다 | Goodfellow 등의 예 |

`Tensor.backward`는 leaf tensor의 gradient를 누적하므로 부르기 전에 `.grad`를 0으로 만들어야 할 수 있다 [@PyTorch2026]. `nn.CrossEntropyLoss`의 입력은 class마다의 normalize하지 않은 logit(로짓)이어야 한다 [@PyTorch2026e]. `Module.eval()`은 module을 evaluation mode로 두고, 이것은 Dropout·BatchNorm 같은 특정 module에만 영향을 준다 [@PyTorch2026d]. 마지막 행은 Goodfellow 등이 bias update에서 gradient를 빠뜨린 버그로 드는 예다 [@Goodfellow2016]. [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)의 XOR 학습에서 `zero_grad()`만 빼 본다.

```python
import numpy as np
import torch
from torch import nn

rng = np.random.default_rng(0)                          # 4.2 §4.3과 같은 데이터와 모델
X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
y = (X[:, 0] * X[:, 1] < 0).float()
for zero_grad in (True, False):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(2000):
        loss = nn.functional.binary_cross_entropy_with_logits(model(X[:200]).squeeze(1), y[:200])
        if zero_grad:
            opt.zero_grad()
        loss.backward()                                 # zero_grad가 없으면 .grad에 계속 더해진다
        opt.step()
    acc = ((model(X[200:]).squeeze(1) > 0).float() == y[200:]).float().mean()
    print(zero_grad, round(loss.item(), 4), round(acc.item(), 3))
```

```text
True 0.032 0.98
False 0.5724 0.625
```

`zero_grad()`가 있으면 4.2장과 같은 0.032와 0.98이다. 빼면 오류 없이 끝나지만 loss가 0.5724, test accuracy가 0.625다. 숫자만 보면 학습이 「조금 덜 된」 것처럼 보인다는 점이 이런 버그의 위험이다. 같은 누락이 4.11장의 검사(Adam, 무작위 label 256개)에서는 loss를 더 빨리 줄였으므로, 이 누락이 결과를 어느 쪽으로 바꾸는지는 optimizer(옵티마이저)와 데이터 같은 설정에 따라 다르다.

> **핵심** loss가 줄지 않거나 멈추면 데이터를 보고, 첫 loss를 기준값과 비교하고, 아주 작은 데이터를 외우게 해 본 뒤에 layer별 통계와 learning rate로 간다. 발산이면 learning rate부터 본다. 작은 데이터를 외우게 하는 검사는 오류 없이 optimization을 막는 결함을 드러낼 수 있지만, 외우기를 오히려 돕는 결함(4.11장의 검사에서 `zero_grad()` 누락)과 평가 때만 드러나는 버그(`model.eval()`을 부르지 않음)는 통과한다. 그런 버그는 정상 루프나 다른 설정과의 비교로 잡는다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 발산과 underfitting | 발산은 loss가 step을 따라 커지는 것이다(§2). underfitting은 training error가 충분히 낮아지지 않은 상태다([3.5장 §2.1](../part03-ml-basics/03-05-overfitting-generalization.md#21-두-가지-실패)). 둘 다 train loss가 높게 끝나지만, 곡선이 커졌는지 줄다가 멈췄는지가 다르다 |
| gradient 소실과 수렴 | 둘 다 gradient가 작다. vanishing gradient는 입력 쪽 layer의 gradient만 출력 쪽보다 훨씬 작은 것이라 layer별로 본다(§3.2). 수렴했다면 loss가 더는 줄지 않는다. §6의 예에서 step 50과 step 200은 gradient norm이 둘 다 작았지만 $J$는 0과 −0.25였다 |
| gradient clipping과 learning rate 낮추기 | learning rate를 낮추면 모든 step의 걸음이 준다. norm clipping은 norm이 threshold를 넘는 step만 줄이고 방향은 둔다(§5) |
| 꺼진 unit과 vanishing gradient | 꺼진 ReLU unit은 그 unit으로 들어오는 parameter의 gradient가 정확히 0이다(§3.3). vanishing gradient는 layer마다의 배율이 곱해져 입력 쪽 gradient가 작아지는 것이다 |
| 초기화와 pre-trained weight | 이 장의 초기화는 학습을 무작위 시작값에서 시작할 때의 일이다. pre-trained model(사전학습 모델)의 weight에서 시작하는 fine-tuning(파인튜닝)은 9.1장에서 본다 |

## 정리

- train loss의 이상은 발산(커지다 `inf`·`nan`), 시작부터 정체, 높은 값에서 멈춤, 갑작스러운 튐으로 나눠 원인 후보를 좁힌다. train과 dev의 관계는 [4.9장](04-09-learning-curves.md)에서 본다.
- learning rate가 너무 크면 loss가 커진다. 작은 MLP에서 learning rate 1.0은 step 6에 `inf`, step 7에 `nan`을 냈고, `nan`은 몇 step 만에 parameter 대부분으로 번졌다. learning rate를 먼저 줄여 본다.
- 입력 쪽 gradient는 layer마다의 weight와 $\phi'$을 곱한 것이라 depth만큼 사라지거나 커진다. hidden layer 20개 MLP에서 sigmoid는 초기화와 상관없이 gradient가 사라졌고, ReLU는 기본값에서 사라지고 He에서 유지되고 standard deviation $2/\sqrt{n_{\text{in}}}$에서 activation과 gradient norm이 함께 아주 커졌다.
- 꺼진 ReLU unit은 들어오는 parameter의 gradient가 정확히 0이라 다시 켜지지 않았다. 그러나 4.2장의 멈춘 seed는 꺼진 unit의 수로 설명되지 않았고, 높은 loss에서 작은 gradient norm으로 머물렀다.
- weight는 대칭을 깨려고 무작위로 뽑는다. 모두 0이면 출력 bias만 배우고, 모두 같으면 hidden unit이 한 unit처럼 움직인다. Xavier는 $\mathrm{Var}(W) = 2/(n_{\text{in}} + n_{\text{out}})$, He는 $2/n_{\text{in}}$이다. `nn.Linear`의 기본값은 $U(\pm 1/\sqrt{n_{\text{in}}})$로 둘 다 아니다.
- gradient clipping은 `backward()`와 `step()` 사이에서 norm이 threshold를 넘을 때만 줄인다. 정답이 틀린 예제 하나가 만든 튐을 막았지만, vanishing gradient에는 소용이 없다.
- 높은 loss에서 멈추면 local minimum을 단정하기 전에 gradient norm을 본다. saddle point 근처에서는 gradient norm이 작아 멈춘 것처럼 보이다가 한참 뒤에 빠져나온다.
- loss가 줄지 않거나 멈추면 진단은 데이터 → 첫 loss → 작은 데이터 외우기 → gradient checking → layer별 통계 → learning rate 순서로 한다. 발산이면 learning rate부터 본다.

## 확인 문제

1. hidden layer 20개, 층마다 unit 하나인 network에서 activation function이 sigmoid이고 weight가 모두 1이다. 출력에서 첫 layer의 pre-activation까지 전해지는 gradient는 출력 쪽 gradient의 최대 몇 배인가? weight가 모두 4라면?
2. 2-4-1 MLP의 weight와 bias를 모두 0으로 두고 SGD로 학습하면 무엇이 바뀌고 무엇이 그대로인가? 모두 0.5로 두면?
3. 입력 256개를 받는 ReLU layer의 weight를 He initialization(Gaussian)으로 뽑을 때 standard deviation은 얼마인가? 같은 variance의 uniform distribution이면 경계는? PyTorch `nn.Linear(256, 256)`의 기본값과 비교하면?
4. 학습 로그에서 loss가 몇 step 동안 커지더니 `nan`이 되었다. 무엇부터 보나?

<details>
<summary>답</summary>

1. 곱해지는 항은 layer마다 $w\,\phi'(z)$이고 sigmoid의 $\phi'$은 $z = 0$에서 가장 커도 $1/4$이다. 20개를 곱하면 최대 $(1/4)^{20} \approx 9.1 \times 10^{-13}$배다. weight가 4이면 $4 \cdot 1/4 = 1$이라 최대 1배다. 다만 $\phi'$이 $1/4$이 되는 것은 $z$가 정확히 0일 때뿐이고, weight가 크면 $|z|$도 커져 saturate하기 쉽다. 그래서 weight만 키워 소실을 막기는 어렵다([4.3장 §7](04-03-backpropagation.md#7-곱으로-전해지는-gradient)의 블록은 $z = 0$이 되도록 bias를 맞춘 경우다).
2. 모두 0이면 hidden 출력이 0이라 출력 weight의 gradient가 0이고, 출력 weight가 0이라 hidden weight의 gradient도 0이다. 출력 bias만 배워 모든 입력에 class 1 비율과 같은 확률을 낸다(§4.1의 0.535). 모두 0.5면 학습은 되지만 hidden unit 넷이 언제나 같은 gradient를 받아 같은 weight를 유지하므로 unit 하나와 같다.
3. $\sqrt{2/256} \approx 0.0884$다. uniform의 경계는 $\sqrt{3} \times 0.0884 \approx 0.153$이다. `nn.Linear(256, 256)`은 $U(\pm 1/16)$, 곧 경계 0.0625에 standard deviation $1/\sqrt{3 \cdot 256} \approx 0.0361$로, He의 약 0.41배다. ReLU를 지날 때 activation의 제곱 평균이 He에서는 유지되고 기본값에서는 1/6배가 된다.
4. 먼저 loss가 유한하지 않게 된 첫 step과 그 직전 몇 step의 loss·gradient norm을 본다. step마다 커졌다면 learning rate가 너무 큰지 본다(§2). 잘 줄다가 한 step에서 튀었다면 그 batch의 데이터와 gradient norm을 보고 clipping을 검토한다(§5). backward 계산에서 `nan`을 처음 만든 연산은 `torch.autograd.detect_anomaly`로 찾을 수 있다(§2). float16을 쓰고 있다면 표현 범위(최대 65504)를 넘었는지도 본다([4.8장 §5.3](04-08-gpu-memory.md#53-loss-scaling과-gradscaler)).

</details>

## 더 읽을거리

- [@Goodfellow2016] 8장 §8.2(학습을 막는 지형: ill-conditioning, local minimum, saddle point, cliff, vanishing·exploding gradient)와 §8.4(초기화), 11장 §11.5(디버깅 전략). 이 장의 진단 단계 대부분이 여기서 왔다
- [@Glorot2010] sigmoid·tanh 망에서 activation saturation과 gradient variance를 재고 normalized initialization을 유도한다
- [@He2015] ReLU에 맞춘 초기화를 유도하고 깊은 ReLU 망에서 Xavier와 비교한다
- [@Pascanu2013] RNN의 exploding·vanishing gradient를 분석하고 gradient norm clipping을 제안한다
- [@Dauphin2014] 고차원 non-convex optimization에서 saddle point의 역할을 이론과 작은 망의 실험으로 다룬다
