# 4.4 loss function

> **수준** L3 · **선수** [2.4 information theory: entropy와 cross-entropy](../part02-math-and-tools/02-04-information-theory.md), [4.1 batch·step·epoch: training loop의 단위](04-01-batch-step-epoch.md), [4.2 neuron과 multilayer perceptron](04-02-neurons-mlp.md), [4.3 backpropagation](04-03-backpropagation.md) · **이 장의 질문** 회귀와 분류에서는 각각 무엇을 최소화하나? 손실 값의 크기는 무엇을 뜻하나? 여러 손실을 더해 쓰는 이유는? class 비율이 크게 다르면 손실을 어떻게 바꾸나?

## 한눈에

- loss function(손실 함수)은 학습이 줄이는 값이면서, 모델이 결국 무엇을 예측하게 될지를 정한다. 상수 하나를 맞추면 mean squared error(MSE, 평균 제곱 오차)는 평균으로, mean absolute error(MAE, 평균 절대 오차)는 median(중앙값)으로 간다. MSE의 gradient(기울기)는 residual(잔차)에 비례하고, MAE의 gradient는 부호만 남기 때문이다.
- regression(회귀)에서 MSE는 outlier(이상치)에 크게 끌린다. Huber loss(후버 손실)는 작은 오차에서는 MSE처럼, 큰 오차에서는 MAE처럼 동작해 예제 하나의 gradient를 $\pm\delta$로 자른다. 학습 예제 5%의 정답에 10을 더한 실험에서 참값 1인 절편이 MSE로는 1.50, MAE로는 1.00, Huber로는 1.05로 학습됐다.
- classification(분류)의 `nn.CrossEntropyLoss`와 `nn.BCEWithLogitsLoss`는 확률이 아니라 logit(로짓)을 받는다. `nn.CrossEntropyLoss`는 log-softmax와 negative log-likelihood(NLL, 음의 로그 가능도)를 한 번에 계산해, 틀리게 확신한 예제에서도 gradient가 줄지 않는다. softmax(소프트맥스)를 먼저 씌우거나 sigmoid(시그모이드) 출력에 MSE를 쓰면 그 gradient가 0에 가까워진다.
- cross-entropy(교차 엔트로피) 값은 정답 class(클래스) 확률의 $-\log$ 평균이고 단위는 nat이다. class $K$개에 고르게 찍으면 $\log K$라, 학습 전 첫 loss가 그 근처인지가 첫 점검이다. `reduction`과 `ignore_index`는 무엇으로 나누는지를 바꾸고, 그래서 gradient의 크기를 바꾼다.
- 여러 loss를 더하면 공유 weight(가중치)에 큰 gradient를 만드는 쪽이 update를 차지한다. 그래서 각 loss의 비중은 loss 값이 아니라 gradient의 크기로 본다. class 비율이 크게 다르면 `pos_weight`나 oversampling(오버샘플링)으로 드문 class의 비중을 키운다. positive가 2%인 실험에서 둘 다 threshold(임곗값) 0.5의 recall(재현율)을 0.40에서 0.89 안팎으로 올리고 precision(정밀도)을 0.74에서 0.16 안팎으로 낮췄다. average precision(AP, 평균 정밀도)은 크게 바뀌지 않았고, 평균 예측 확률은 실제 positive 비율 0.02에서 0.12~0.16으로 벗어났다.

## 1. loss가 정하는 것

학습은 loss를 줄이는 쪽으로 parameter(파라미터)를 고친다([3.1장 §3.1](../part03-ml-basics/03-01-model-loss-optimization.md#31-update-rule)). 그래서 무엇을 loss로 두느냐가 모델이 결국 무엇을 예측하게 될지를 정한다. [3.6장 §5.3](../part03-ml-basics/03-06-evaluation-design.md#53-두-metric은-서로-다른-값을-좋아한다)에서는 모든 입력에 같은 값 $c$를 예측할 때 MSE를 가장 작게 하는 $c$가 평균이고 MAE를 가장 작게 하는 $c$가 median이라는 것을 격자로 찾아 보았다. 같은 다섯 정답에서 $c$를 gradient descent(경사 하강법)로 학습해도 같은 곳에 닿는다.

```python
import torch
import torch.nn.functional as F

y = torch.tensor([3.0, 1.0, 2.0, 27.0, 4.0])            # 3.6장 §5.2의 정답, outlier 27
for name, loss_fn in [("MSE", F.mse_loss), ("MAE", F.l1_loss)]:
    c = torch.zeros(1, requires_grad=True)              # 모든 입력에 같은 값 c를 예측한다
    opt = torch.optim.SGD([c], lr=0.01)
    for step in range(3000):
        loss = loss_fn(c.expand(5), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(name, round(c.item(), 2))
print("평균", round(y.mean().item(), 2), "median", y.median().item())
```

```text
MSE 7.4
MAE 3.0
평균 7.4 median 3.0
```

`c.expand(5)`는 값 하나를 예제 다섯 개의 예측으로 늘린다. optimizer(옵티마이저)는 [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)처럼 momentum(모멘텀) 없는 `torch.optim.SGD`다. 왜 이 두 곳에 닿는지는 gradient에서 보인다. 예제 하나의 loss를 예측 $\hat{y}$로 미분하면 다음과 같다($\hat{y} \ne y$일 때).

$$\frac{\partial}{\partial \hat{y}}(\hat{y} - y)^2 = 2(\hat{y} - y), \qquad \frac{\partial}{\partial \hat{y}}\lvert\hat{y} - y\rvert = \mathrm{sign}(\hat{y} - y)$$

$y$는 정답이고, $\hat{y} - y$가 residual이다. $\mathrm{sign}$은 양수에서 1, 음수에서 −1인 함수다. MSE에서는 예제마다 residual에 비례하는 힘으로 $c$를 당긴다. 그 합이 0이 되는 곳은 residual의 합이 0인 곳, 곧 평균이다. MAE에서는 예제마다 크기가 1인 힘으로만 당긴다. 그래서 $c$보다 큰 정답과 작은 정답의 수가 같아지는 곳, 곧 median에서 멈춘다. outlier 27은 MSE에서는 residual의 크기만큼 세게 당기지만, MAE에서는 다른 정답과 똑같이 1만큼만 당긴다.

입력이 있는 모델에서도 같은 일이 입력마다 일어난다. Goodfellow 등은 데이터가 무한히 많고 모델이 나타낼 수 있는 함수 안에 답이 있다는 조건에서, MSE를 최소화한 함수가 입력 $\mathbf{x}$마다 정답의 조건부 평균 $\mathbb{E}[y \mid \mathbf{x}]$를 예측한다고 보인다 [@Goodfellow2016]. 같은 조건에서 절대 오차의 expectation(기댓값)을 최소화하면 $\mathbf{x}$마다 $y$의 median을 예측하는 함수가 되고, 이 cost function을 흔히 mean absolute error라 부른다 [@Goodfellow2016]. Bishop은 오차의 $q$제곱을 쓰는 Minkowski loss로 이를 넓혀, 최솟값이 $q = 2$이면 조건부 평균, $q = 1$이면 조건부 median, $q \to 0$이면 조건부 mode(최빈값)라고 적는다 [@Bishop2006].

loss를 고르는 것은 정답 distribution(분포)의 어느 값을 예측할지 고르는 일이다. Bishop은 regression에서 squared loss만이 가능한 선택은 아니며, 조건부 distribution $p(y \mid \mathbf{x})$가 봉우리를 여럿 가질 때처럼 squared loss가 아주 나쁜 결과를 내는 상황이 있다고 적는다 [@Bishop2006]. 같은 입력에서 정답이 −1이나 1로 반반씩 나온다면, MSE가 고르는 조건부 평균 0은 한 번도 나오지 않는 값이다.

학습이 줄이는 loss와 평가에서 읽는 evaluation metric(평가 지표)이 다를 수 있다는 것은 [3.6장 §2](../part03-ml-basics/03-06-evaluation-design.md#2-loss와-metric은-다르다)에서 보았다. classification의 cross-entropy가 0-1 loss(0-1 손실) 대신 줄이는 surrogate loss(대리 손실)라는 것도 거기서 보았다. 이 장은 학습 쪽, 곧 gradient를 만들어 parameter를 움직이는 함수로서 loss를 본다.

> **핵심** loss를 고르면 모델이 예측할 값이 정해진다. MSE는 평균, MAE는 median 쪽으로 간다. 그 차이는 예제 하나의 gradient가 residual을 얼마나 세게 반영하는지에서 나온다.

## 2. regression: MSE·MAE·Huber

### 2.1 MSE와 MAE

MSE가 어디서 왔는지는 [3.1장 §6](../part03-ml-basics/03-01-model-loss-optimization.md#6-심화-두-loss는-어디서-왔나)에서 보았다. 정답이 예측을 중심으로 variance(분산)가 고정된 normal distribution(정규 분포)을 따른다고 가정하면, NLL을 줄이는 것이 MSE를 줄이는 것이 된다. Goodfellow 등은 이 동치가 평균을 예측하는 함수가 무엇이든 성립한다고 적는다 [@Goodfellow2016]. neural network(신경망)의 출력에 MSE를 쓸 때도 같은 가정을 하는 셈이다.

MAE도 같은 방식으로 해석할 수 있다. Goodfellow 등의 교과서는 Laplace distribution(라플라스 분포)을 다음과 같이 쓰고, 임의의 점 $\mu$에 뾰족한 확률 봉우리를 두는 distribution으로 소개한다 [@Goodfellow2016].

$$\mathrm{Laplace}(y; \mu, \gamma) = \frac{1}{2\gamma}\exp\left(-\frac{\lvert y - \mu\rvert}{\gamma}\right)$$

$\mu$는 봉우리의 자리, $\gamma > 0$은 퍼진 정도다. $\mu$ 자리에 예측 $\hat{y}$를 넣고 $-\log$를 취하면 다음이 된다.

$$-\log \mathrm{Laplace}(y; \hat{y}, \gamma) = \frac{\lvert y - \hat{y}\rvert}{\gamma} + \log 2\gamma$$

$\gamma$를 상수로 두면 둘째 항은 parameter와 상관없고, 첫째 항은 절대 오차의 양수배다. 그래서 MAE를 줄이는 것은 정답이 예측을 중심으로 Laplace distribution을 따른다고 가정한 NLL을 줄이는 것과 같은 parameter를 고른다. 3.1장 §6의 표에 「Laplace distribution → MAE」 한 줄을 더하는 셈이다.

PyTorch에서는 두 loss가 `nn.MSELoss`와 `nn.L1Loss`다. `nn.MSELoss`는 원소마다 $(x_n - y_n)^2$을 계산하고, 기본값 `reduction='mean'`은 모든 원소에 걸쳐 평균을 내 전체 원소 수로 나눈다 [@PyTorch2026e]. $x_n$은 예측, $y_n$은 정답이다. `nn.L1Loss`는 원소마다 $\lvert x_n - y_n\rvert$인 MAE를 잰다 [@PyTorch2026e]. Google의 용어집은 정답과 예측의 차이의 절댓값을 L1 loss라 부르고 MAE를 예제당 평균 L1 loss로 정의하며, L1 loss가 L2 loss(차이의 제곱)보다 outlier에 덜 민감하다고 적는다 [@Google2026].

> **주의** 예측이 `(B, 1)`이고 정답이 `(B,)`이면 [2.1장 §5.4](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#54-오류-없이-틀리는-broadcasting)의 broadcasting(브로드캐스팅)으로 차이가 `(B, B)`가 되어 엉뚱한 평균이 나온다. 예측 $[1, 2, 3, 4]$와 정답 $[1.5, 2, 2.5, 4]$를 이 shape로 `F.mse_loss`에 넣으면 2.125가 나오고, shape를 맞추면 0.125다. PyTorch 2.11은 이때 크기가 다르다는 `UserWarning`을 내지만 값은 그대로 돌려준다. `model(X)`가 `(B, 1)`을 내면 `.squeeze(1)`로 정답과 shape를 맞춘다.

### 2.2 Huber loss

MSE와 MAE는 장단점이 맞물린다. MSE는 0 근처에서 매끄럽지만 outlier 하나에 크게 끌리고, MAE는 outlier에 덜 끌리지만 0에서 꺾인다. Huber loss는 둘을 이어 붙인다. PyTorch의 `nn.HuberLoss`는 원소마다의 오차 $r = x_n - y_n$에 대해 다음을 쓴다 [@PyTorch2026e].

$$\ell_\delta(r) = \begin{cases} \frac{1}{2}r^2 & \lvert r\rvert < \delta \\ \delta\left(\lvert r\rvert - \frac{1}{2}\delta\right) & \text{그 밖} \end{cases}$$

$\delta$는 두 구간을 가르는 경계이고, 양수여야 하며 기본값은 1.0이다 [@PyTorch2026e]. 문서는 $\delta$배 L1 구간 때문에 `MSELoss`보다 outlier에 덜 민감하고, L2 구간 때문에 0 근처에서 `L1Loss`보다 매끄럽다고 적는다 [@PyTorch2026e]. 두 구간은 $\lvert r\rvert = \delta$에서 값 $\frac{1}{2}\delta^2$와 derivative(도함수) $\delta$가 같게 이어진다. 그래서 예측에 대한 derivative는 $\lvert r\rvert < \delta$에서 $r$, 그 밖에서 $\delta \cdot \mathrm{sign}(r)$이다. residual을 $-\delta$와 $\delta$ 사이로 자른 값이다.

0 근처의 매끄러움은 학습의 마지막 걸음에서 드러난다. MAE의 derivative는 residual이 아무리 작아도 크기가 1이라, learning rate(학습률)를 고정한 gradient descent는 최솟값 근처에서도 걸음이 줄지 않는다. Huber의 L2 구간과 MSE에서는 residual이 줄수록 derivative도 줄어 걸음이 작아진다. §1의 학습을 같은 설정으로 Huber($\delta = 1$)까지 돌려 마지막 다섯 step을 보면, MAE는 2.9981과 3.0001 사이를 0.002씩 오갔고 Huber와 MSE는 걸음이 0이었다.

![MSE·MAE·Huber loss의 값과 derivative](../figures/04-04-regression-losses.svg)

그림: 위는 residual $r$(예측 − 정답)이 −3에서 3일 때 예제 하나의 loss, 아래는 예측에 대한 derivative다. MSE의 derivative $2r$는 residual에 비례해 끝없이 커지고, MAE는 −1이나 1, Huber($\delta = 1$)는 residual을 $[-1, 1]$로 자른 값이다.

```python
import torch
from torch import nn

r = torch.tensor([-20.0, -2.0, -0.5, 0.5, 2.0, 20.0], requires_grad=True)   # 예측 - 정답
zero = torch.zeros(6)
for name, fn in [("MSE", nn.MSELoss(reduction="sum")), ("L1", nn.L1Loss(reduction="sum")),
                 ("Huber", nn.HuberLoss(delta=1.0, reduction="sum"))]:
    (g,) = torch.autograd.grad(fn(r, zero), r)          # 예제마다의 derivative
    print(f"{name:5s}", g.tolist())

def my_huber(r, delta):                                 # 원소마다, reduction 없이
    a = r.abs()
    return torch.where(a < delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))

d = r.detach()
for delta in [1.0, 2.0]:
    ref = nn.HuberLoss(delta=delta, reduction="none")(d, zero)
    smooth = nn.SmoothL1Loss(beta=delta, reduction="none")(d, zero)
    print(delta, (my_huber(d, delta) - ref).abs().max().item(), (ref / smooth).tolist())
```

```text
MSE   [-40.0, -4.0, -1.0, 1.0, 4.0, 40.0]
L1    [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]
Huber [-1.0, -1.0, -0.5, 0.5, 1.0, 1.0]
1.0 0.0 [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
2.0 0.0 [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
```

정답을 0으로 두었으니 예측 `r`이 곧 residual이다. `reduction="sum"`으로 더한 loss를 미분하면 예제마다의 derivative가 나온다. residual 20인 예제는 MSE에서 40으로, residual 0.5인 예제의 40배로 당긴다. Huber에서는 1로 0.5인 예제의 2배이고, L1에서는 0.5인 예제와 같은 1이다. `my_huber`는 위 식을 `torch.where`로 그대로 짠 것이고, `nn.HuberLoss`와의 최대 차이는 0.0이다.

마지막 두 줄은 이름이 비슷한 `nn.SmoothL1Loss`와의 관계다. Smooth L1 loss는 $\lvert r\rvert < \beta$이면 $0.5r^2/\beta$, 아니면 $\lvert r\rvert - 0.5\beta$이고, $\beta$의 기본값은 1.0이다 [@PyTorch2026e]. 문서는 Smooth L1이 Huber를 $\beta$로 나눈 것과 같다고 적는다 [@PyTorch2026e]. 그래서 $\delta = \beta = 1$이면 둘이 같고, 2이면 Huber가 원소마다 2배다. 실행에서도 그 비가 1.0과 2.0이었다.

> **표준과 관례** Huber loss와 Smooth L1 loss는 이름과 배율이 다르다. PyTorch 문서에 따르면 두 loss는 $\delta = 1$일 때 같고, 일반적으로는 $\delta$(Smooth L1에서는 $\beta$)배만큼 다르다 [@PyTorch2026e]. L1 구간의 derivative는 Smooth L1에서 언제나 1이고 Huber에서는 $\delta$다 [@PyTorch2026e]. 경계를 0으로 보내면 Smooth L1은 `L1Loss`가 되고 Huber는 상수 0이 된다 [@PyTorch2026e]. 무한대로 보내면 Smooth L1은 상수 0이 되고, 문서는 Huber가 `MSELoss`로 수렴한다고 적는다 [@PyTorch2026e]. 위 식대로라면 Huber는 모든 $r$에서 $\frac{1}{2}r^2$, 곧 `MSELoss`의 절반이 되고, PyTorch 2.11에서 $\delta = 10^6$으로 재어도 그 비가 0.5였다. 그래서 경계 hyperparameter(하이퍼파라미터)의 값이 같아도 1이 아니면, 어느 loss의 것인지에 따라 loss의 배율과 L1 구간의 derivative가 다르다.

PyTorch 문서는 Smooth L1이 `MSELoss`보다 outlier에 덜 민감하고 어떤 경우에는 gradient가 폭주하는 것을 막는다고 적으며, Fast R-CNN 논문을 예로 든다 [@PyTorch2026e]. 물체의 위치를 맞추는 detection loss는 [6.5장](../part06-computer-vision/06-05-detection-classic.md#61-class-loss와-위치-loss)에서 본다.

### 2.3 실험: 정답의 5%가 outlier일 때

세 loss가 outlier에 얼마나 끌리는지 재어 본다. 설정은 실행 전에 정해 두었다. 학습 예제 200개의 $x$는 −1과 1 사이의 uniform distribution(균등 분포) $U(-1, 1)$에서 뽑고 정답을 $y = 2x + 1 + 0.1\epsilon$으로 만든다. $\epsilon$은 standard normal distribution에서 뽑은 noise(잡음)다. 그 가운데 무작위로 고른 10개(5%)의 정답에 10을 더해 한쪽으로 치우친 outlier를 만든다. test 1,000개는 outlier 없이 같은 식으로 만든다. 모델은 `nn.Linear(1, 1)`이고, 세 loss가 같은 초기값에서 시작해 학습 200개를 한 batch(배치)로 learning rate 0.1의 `torch.optim.SGD`로 3000 step 학습한다. seed(시드) 0~4는 데이터와 초기값을 함께 정한다.

| loss | slope $w$(참값 2) | 절편 $b$(참값 1) | outlier 없는 test의 MSE |
|---|---|---|---|
| MSE | 2.008 ± 0.272 | 1.503 ± 0.015 | 0.284 ± 0.037 |
| MAE(`L1Loss`) | 1.998 ± 0.013 | 1.004 ± 0.016 | 0.010 ± 0.001 |
| Huber($\delta = 1$) | 2.000 ± 0.029 | 1.051 ± 0.010 | 0.013 ± 0.002 |
| MSE, outlier 없는 학습 데이터 | 1.999 ± 0.011 | 0.997 ± 0.010 | 0.010 ± 0.001 |

값은 seed 다섯 개의 평균 ± standard deviation(표준편차)이고, standard deviation은 seed 수 − 1로 나눈 값이다. 읽을 것은 셋이다.

- **MSE는 평균을 따라 올라갔다.** 정답 200개 중 10개에 10을 더했으니 정답의 평균은 $10 \times 10 / 200 = 0.5$ 오른다. MSE는 §1대로 조건부 평균을 따라가므로 절편이 1.50이 됐다. slope도 seed마다 1.547에서 2.243까지 흔들렸다. outlier가 어느 $x$에 놓였는지에 따라 직선이 기울어진 것이다.
- **MAE는 거의 움직이지 않았다.** 절편 1.004, slope 1.998이다. 예제의 95%가 정상이면 median은 거의 움직이지 않는다. test MSE도 outlier 없이 학습한 MSE와 같은 0.010이다.
- **Huber는 그 사이에 있다.** outlier 10개는 residual이 $\delta = 1$을 넘으므로 저마다 크기 1로만 당긴다. 정상 예제 190개는 L2 구간에서 residual에 비례해 반대쪽으로 당긴다. 둘이 맞서는 곳은 정상 예제의 residual 합이 10, 곧 평균 residual이 $10/190 \approx 0.053$인 곳이다. 직선이 정상 예제보다 평균 0.053 위에 있으니 절편은 약 1.053이 된다. 실행 결과 1.051과 가깝다. 이 실험에서는 절편이 MAE에서 Huber보다 참값에 가까웠고, test MSE도 MAE가 더 작았다. Huber가 MAE보다 나은 점으로 문서가 드는 것은 0 근처의 매끄러움이고, 이 실험은 그것을 재지 않았다.

실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32이고, 새 프로세스로 두 번 돌려 출력이 같았다. 코드는 [`book/code/part04/04-04-loss-functions/`](../code/part04/04-04-loss-functions/README.md)의 `outlier_regression.py`다.

### 2.4 (심화) variance도 예측하는 GaussianNLLLoss

MSE의 가정은 정답이 어느 입력에서나 같은 variance로 흩어진다는 것이었다(3.1장 §6). 입력에 따라 흩어진 정도가 다르면 그 variance도 모델이 예측하게 할 수 있다. PyTorch의 `nn.GaussianNLLLoss`는 정답을 neural network가 예측한 평균(`input`)과 양의 variance(`var`)를 갖는 Gaussian의 표본으로 보고 다음 loss를 쓴다 [@PyTorch2026e].

$$\frac{1}{2}\left(\log\max(\mathrm{var}, \epsilon) + \frac{(\mathrm{input} - \mathrm{target})^2}{\max(\mathrm{var}, \epsilon)}\right) + \mathrm{const}$$

상수 항은 `full=True`일 때만 넣고, $\epsilon$(기본 $10^{-6}$)은 계산을 안정하게 하려고 `var`를 아래에서 자른다 [@PyTorch2026e]. `forward`는 `(input, target, var)`를 받고, `var`가 `input`과 크기가 다르면 마지막 차원이 1이거나 차원이 하나 적어야 broadcast되며 scalar(스칼라)여도 된다 [@PyTorch2026e]. 식을 읽으면 동작이 보인다. 모델이 어느 예제의 `var`를 크게 내면 그 예제의 제곱 오차가 그만큼 나뉘어 gradient가 약해진다. 대신 $\log \mathrm{var}$ 항이 커지므로 모든 예제에서 `var`를 키워 버릴 수는 없다. `var`를 1로 고정하면 $\log 1 = 0$이라 기본값(`full=False`)에서 식은 제곱 오차의 절반, 곧 MSE의 절반이 된다.

## 3. classification: logit을 받는 loss

### 3.1 출력과 loss의 조합

[2.4장 §5](../part02-math-and-tools/02-04-information-theory.md#5-분류-loss로-쓰는-까닭)에서 class마다 확률을 내는 모델의 NLL이 cross-entropy이고, binary classification(이진 분류)이면 binary cross-entropy(이진 교차 엔트로피)라는 것을 보았다. Bishop은 문제 유형마다 출력의 activation function(활성화 함수)과 error function에 자연스러운 조합이 있다고 정리한다 [@Bishop2006].

| 과제 | 출력 | loss | PyTorch |
|---|---|---|---|
| regression | linear 출력 | sum-of-squares error(MSE) | `nn.MSELoss` |
| binary classification, multi-label classification(다중 라벨 분류) | logistic sigmoid | cross-entropy | `nn.BCEWithLogitsLoss` |
| multi-class classification(다중 클래스 분류) | softmax | multiclass cross-entropy | `nn.CrossEntropyLoss` |

Bishop은 activation function에 들어가는 값이 parameter의 linear 함수인 모델에서, 이 세 조합 모두 데이터 점 하나의 error를 parameter로 미분하면 「예측 − 정답」에 feature(특징) vector(벡터)를 곱한 같은 꼴이 된다고 적는다 [@Bishop2006]. 그리고 이것이 정답의 조건부 distribution을 exponential family(지수족)에서 고르고 출력의 activation function을 그 distribution에 맞춰 고를 때의 일반적인 결과임을 보인다 [@Bishop2006]. 통계에서는 activation function의 역함수를 link function(연결 함수)이라 부르고, 이렇게 맞춰 고른 것을 canonical link function(정준 연결 함수)이라 한다 [@Bishop2006]. exponential family는 normal distribution과 Bernoulli distribution(베르누이 분포)을 포함하는 넓은 distribution 집합이다 [@Bishop2006]. [3.9장 §2.2](../part03-ml-basics/03-09-classical-ml.md#22-binary-cross-entropy를-gradient-descent로-줄인다)에서 logistic regression(로지스틱 회귀)의 gradient가 $\frac{1}{m}\mathbf{X}^\top(\mathbf{q} - \mathbf{y})$로 linear regression(선형 회귀)과 같은 꼴이었던 것이 그 한 경우다. neural network에서 Bishop이 같은 꼴을 보이는 것은 parameter가 아니라 출력의 activation function에 들어가는 값(classification에서는 logit, regression에서는 출력 자체)에 대한 derivative다 [@Bishop2006]. 출력 logit $\mathbf{Z}$로 쓰면 softmax와 cross-entropy를 묶은 batch 평균 loss의 gradient는 $\partial J / \partial \mathbf{Z} = (\mathbf{Q} - \mathbf{Y})/B$다. $\mathbf{Q}$는 softmax 확률, $\mathbf{Y}$는 one-hot 정답, $B$는 batch 크기다. 이 식은 [4.3장 §5.1](04-03-backpropagation.md#51-softmax와-cross-entropy의-backward)에서 유도했다. Szegedy 등은 예제 하나의 cross-entropy에서 logit $z_k$에 대한 gradient가 class $k$의 모델 확률에서 정답 확률을 뺀 값으로 단순하고, −1과 1 사이로 유계라고 적는다 [@Szegedy2016].

### 3.2 nn.CrossEntropyLoss는 logit을 받는다

`nn.CrossEntropyLoss`의 입력은 class마다의 logit을 합이 1이 되게 바꾸지 않은 그대로여야 한다. 양수일 필요도, 합이 1일 필요도 없다 [@PyTorch2026e]. 입력 shape는 `(N, C)`이고, 이미지의 pixel마다 loss를 구할 때는 `(N, C, d_1, …, d_K)`처럼 class 축을 batch 축 다음에 둔다 [@PyTorch2026e]. 이 책의 기호로는 `(B, K)`다. 정답이 class 번호이면 shape는 `(N)`, 값은 $[0, C)$ 범위, dtype(데이터 타입)은 `long`이어야 한다 [@PyTorch2026e]. 문서는 이 경우가 입력에 `LogSoftmax`를 씌운 뒤 `NLLLoss`를 적용한 것과 같다고 적는다 [@PyTorch2026e]. `nn.LogSoftmax`는 $\log\big(\exp(x_i) / \sum_j \exp(x_j)\big)$를 계산해 입력과 같은 shape에 $[-\infty, 0)$ 범위의 값을 돌려주고 [@PyTorch2026e], `nn.NLLLoss`는 class마다의 log-probability를 입력으로 받아 정답 자리 값의 부호를 바꾼다 [@PyTorch2026e].

softmax에 log를 씌운 함수를 log-softmax라 한다. [2.3장 §8.3](../part02-math-and-tools/02-03-probability-statistics.md#83-overflow를-피하는-계산)에서 본 대로 다음과 같이 정리되고, 둘째 항이 logsumexp다.

$$
\log\mathrm{softmax}(\mathbf{z})_i = z_i - \log\sum_j \exp(z_j)
$$

`torch.logsumexp`는 이 값을 수치적으로 안정하게 계산한다 [@PyTorch2026e]. 이것으로 cross-entropy를 직접 짜서 PyTorch와 대조한다.

```python
import torch
import torch.nn.functional as F

def my_cross_entropy(Z, y):                             # Z: logit (B, K), y: 정수 class (B,)
    return (torch.logsumexp(Z, dim=1) - Z[torch.arange(len(y)), y]).mean()

torch.manual_seed(0)
Z = torch.randn(4, 3)
y = torch.tensor([0, 2, 1, 1])
ref = F.cross_entropy(Z, y)
print(ref.item(), (my_cross_entropy(Z, y) - ref).abs().item())
print((F.nll_loss(F.log_softmax(Z, dim=1), y) - ref).abs().item())
big = torch.tensor([[0.0, 200.0, 0.0]])                  # 정답 class 0의 logit이 훨씬 작다
print(-torch.log(torch.softmax(big, dim=1)[0, 0]).item())   # softmax 뒤 log
print(my_cross_entropy(big, torch.tensor([0])).item())
```

```text
1.1303539276123047 0.0
0.0
inf
200.0
```

직접 짠 cross-entropy와 `F.cross_entropy`(`nn.CrossEntropyLoss`의 함수 버전 [@PyTorch2026e])의 차이는 0.0이고, `log_softmax` 뒤에 `nll_loss`를 쓴 것도 같다. 마지막 두 줄이 logit을 받는 까닭이다. 정답 class의 logit이 다른 class보다 200만큼 작으면 그 확률은 $e^{-200}$ 정도라 float32에서 0으로 underflow(언더플로)하고, 그 log는 $-\infty$가 된다. logsumexp 꼴로는 같은 loss가 $-0 + \log(e^{0} + e^{200} + e^{0})$이다. 이 식을 그대로 계산하면 $e^{200}$이 float32의 가장 큰 수(약 $3.4 \times 10^{38}$)를 넘어 overflow(오버플로)한다. [2.3장 §8.3](../part02-math-and-tools/02-03-probability-statistics.md#83-overflow를-피하는-계산)처럼 가장 큰 값 200을 먼저 빼면 $200 + \log(e^{-200} + e^{0} + e^{-200}) \approx 200$이 되고, `torch.logsumexp`로 짠 함수도 200.0을 냈다. Goodfellow 등도 sigmoid 출력의 NLL을 확률이 아니라 logit의 함수로 쓰는 것이 낫다고 적는다 [@Goodfellow2016]. sigmoid가 0으로 underflow하면 확률의 log가 음의 무한대가 되기 때문이다 [@Goodfellow2016].

logit을 받는 데는 gradient 쪽 까닭도 있다. Goodfellow 등은 log-softmax의 첫째 항 $z_i$가 cost에 직접 기여하고 saturation(포화)이 일어나지 않으므로, 둘째 항의 기여가 아주 작아져도 학습이 나아간다고 설명한다 [@Goodfellow2016]. NLL은 logit이 가장 큰 틀린 class를 언제나 강하게 벌한다 [@Goodfellow2016]. 정답이 이미 가장 큰 logit이면 $-z_i$와 $\log\sum_j \exp(z_j) \approx \max_j z_j$가 거의 상쇄되어, 그 예제는 cost에 거의 기여하지 않는다 [@Goodfellow2016].

### 3.3 softmax를 먼저 씌우면

흔한 실수는 모델 끝에 softmax를 두고 그 출력을 `nn.CrossEntropyLoss`에 넣는 것이다. 오류는 나지 않는다. `nn.CrossEntropyLoss`는 받은 값을 logit으로 보고 softmax를 한 번 더 씌운다. class 10개에서 정답 class 0을 강하게 맞게 확신한 경우와, class 1을 틀리게 확신한 경우를 비교한다.

```python
import math
import torch
import torch.nn.functional as F

y = torch.tensor([0])                                    # 정답은 class 0, K = 10
for k in [0, 1]:                                         # class k의 logit만 10: 맞게 확신, 틀리게 확신
    Z = torch.zeros(1, 10)
    Z[0, k] = 10.0
    Z.requires_grad_()
    for name, f in [("logit", lambda Z: Z), ("softmax 뒤", lambda Z: torch.softmax(Z, dim=1))]:
        loss = F.cross_entropy(f(Z), y)
        (g,) = torch.autograd.grad(loss, Z)               # 원래 logit에 대한 gradient
        print(k, name, round(loss.item(), 4), round(g.norm().item(), 4))
print(round(math.log(1 + 9 / math.e), 4), round(math.log(math.e + 9), 4))   # 확률을 넣을 때의 범위
```

```text
0 logit 0.0004 0.0004
0 softmax 뒤 1.4615 0.0004
1 logit 10.0004 1.4139
1 softmax 뒤 2.461 0.0001
1.4612 2.4612
```

두 가지가 망가진다. 하나는 loss 값이다. 0과 1 사이의 확률을 logit으로 넣으면 class 10개에서 loss는 아무리 맞혀도 $\log(1 + 9/e) \approx 1.461$ 아래로 내려가지 않고, 아무리 틀려도 $\log(e + 9) \approx 2.461$을 넘지 않는다. 정답에 확률 1을 준 경우의 loss는 아래 식이고, 다른 class에 1을 준 경우는 $-0 + \log(e^1 + 9e^0)$이기 때문이다.

$$
-1 + \log(e^1 + 9e^0) = \log\big((e + 9)/e\big) = \log(1 + 9/e)
$$

다른 하나는 gradient다. 틀리게 확신한 둘째 경우, 올바른 사용에서는 loss 10.0과 gradient norm(노름) 1.41로 크게 고치려 한다. softmax를 먼저 씌우면 gradient norm이 0.0001이다. 앞의 softmax가 이미 saturate해서 그 derivative가 거의 0이기 때문이다. 확신한 채 틀린 예제를 고치지 못하는 것이다. 모델은 logit을 내고, 확률이 필요하면 loss 밖에서 따로 softmax를 씌운다([4.2장 §3.3](04-02-neurons-mlp.md#33-gelu와-output-layer)).

### 3.4 class가 둘이거나 label이 여럿이면

class가 둘이면 흔히 logit 하나를 내고 `nn.BCEWithLogitsLoss`를 쓴다. 출력 두 개에 softmax를 쓰는 길도 있어서 [@Bishop2006], 그때는 logit 두 개를 `nn.CrossEntropyLoss`에 넘긴다. `nn.BCEWithLogitsLoss`는 `Sigmoid` layer(층)와 `BCELoss`를 PyTorch 클래스 하나로 합친 것이고, 두 연산을 합쳐 logsumexp 기법을 쓰므로 `Sigmoid` 뒤에 `BCELoss`를 따로 쓰는 것보다 수치적으로 안정하다 [@PyTorch2026e]. 예제 $n$의 loss는 아래 식이고, 정답 $y_n$은 0과 1 사이의 수이며 입력과 같은 shape다 [@PyTorch2026e].

$$
l_n = -w_n\big[y_n \log\sigma(x_n) + (1 - y_n)\log(1 - \sigma(x_n))\big]
$$

$x_n$은 logit, $w_n$은 §6에서 볼 weight다. [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)이 `F.logsigmoid`로 짠 binary cross-entropy가 이 계산이다.

예제 하나에 class를 여러 개 붙일 수 있는 multi-label classification도 같은 loss를 쓴다. Bishop은 서로 다른 binary classification $K$개를 할 때 출력 $K$개가 저마다 logistic sigmoid를 갖는 network를 쓰고, 입력이 주어졌을 때 class label(라벨)끼리 independence(독립)를 가정한다고 적는다 [@Bishop2006]. 코드에서는 logit `(B, K)`와 0·1로 된 float 정답 `(B, K)`를 `nn.BCEWithLogitsLoss`에 넘긴다. class마다 「붙는가」를 따로 묻는 binary classification $K$개다. 한 예제의 class가 정확히 하나인 multi-class classification은 softmax로 class들이 확률을 나눠 갖게 하고 `nn.CrossEntropyLoss`에 정수 정답 `(B,)`를 넘긴다.

### 3.5 sigmoid 출력에 MSE를 쓰지 않는 까닭

class가 둘일 때 sigmoid로 낸 확률 $q = \sigma(z)$에 MSE $(q - y)^2$를 쓰면 어떨까. 값의 범위도 맞고 계산도 된다. 문제는 gradient다. Goodfellow 등은 sigmoid 출력을 확률로 쓰는 Bernoulli distribution의 likelihood(가능도)를 최대로 하는 loss를 $J = -\log\sigma\big((2y - 1)z\big)$로 쓰고, 이 loss는 모델이 이미 맞힌 경우에만 saturate한다고 보인다 [@Goodfellow2016]. 예를 들어 $y = 1$이고 $z$가 아주 큰 양수일 때다. $z$의 부호가 틀린 채 $\lvert z\rvert$가 커지면 이 loss의 derivative는 $\mathrm{sign}(z)$에 다가가, 아주 틀린 $z$에서도 gradient가 줄지 않는다 [@Goodfellow2016]. 반대로 MSE 같은 다른 loss를 쓰면 $\sigma(z)$가 saturate할 때마다 loss도 saturate해, 모델이 맞든 틀리든 gradient가 학습에 쓸 수 없을 만큼 작아질 수 있다 [@Goodfellow2016]. 그래서 sigmoid 출력은 거의 언제나 maximum likelihood(최대 가능도)로 학습한다 [@Goodfellow2016].

```python
import torch
import torch.nn.functional as F

z = torch.tensor([-6.0, -3.0, 0.0, 3.0], requires_grad=True)   # logit, 정답은 모두 1
t = torch.ones(4)
ce = F.binary_cross_entropy_with_logits(z, t, reduction="sum")
mse = ((torch.sigmoid(z) - t) ** 2).sum()                # sigmoid 출력에 MSE
(g_ce,) = torch.autograd.grad(ce, z)
(g_mse,) = torch.autograd.grad(mse, z)
print("q  ", torch.sigmoid(z).detach().numpy().round(4))
print("CE ", g_ce.numpy().round(4))
print("MSE", g_mse.numpy().round(4))
```

```text
q   [0.0025 0.0474 0.5    0.9526]
CE  [-0.9975 -0.9526 -0.5    -0.0474]
MSE [-0.0049 -0.0861 -0.25   -0.0043]
```

정답이 1인데 $z = -6$이면 모델은 정답에 0.0025만 준, 아주 틀린 상태다. binary cross-entropy의 $z$에 대한 derivative는 $\sigma(z) - 1 = -0.9975$로 거의 −1이다. sigmoid + MSE의 derivative는 chain rule(연쇄 법칙)로 $2(q - 1) \cdot q(1 - q)$이고, $q(1 - q)$가 0.0025 정도라 −0.0049다. 200배 넘게 작다. 가장 틀린 곳에서 가장 약하게 고치는 셈이다. MSE의 derivative는 $z = 0$에서도 −0.25로 cross-entropy의 절반이고, 맞힌 쪽 $z = 3$에서는 둘 다 0에 가깝다.

![정답이 1일 때 cross-entropy와 sigmoid + MSE의 logit에 대한 값과 derivative](../figures/04-04-logit-gradient.svg)

그림: 정답이 1일 때 logit $z$에 따른 loss(위)와 derivative(아래). cross-entropy는 $z$가 음수로 갈수록 곧게 커지고 derivative가 −1에 다가간다. sigmoid + MSE는 loss가 1을 넘지 못하고, derivative는 $z$가 아주 음수일 때도 0으로 돌아온다.

softmax에서도 같다. Goodfellow 등은 log로 softmax의 exp를 상쇄하지 않는 objective function(목적 함수)은 exp의 인자가 아주 음수가 될 때 gradient가 사라져 학습하지 못한다고 적는다 [@Goodfellow2016]. 특히 squared error는 softmax 출력에 나쁜 loss라서, 모델이 확신을 갖고 틀릴 때도 출력을 바꾸도록 학습시키지 못할 수 있다 [@Goodfellow2016]. 같은 책은 MSE와 MAE를 saturate하는 출력과 함께 쓰면 gradient가 매우 작아져 gradient 기반 optimization(최적화)에서 흔히 결과가 나쁘고, 이것이 distribution 전체를 추정할 필요가 없을 때도 cross-entropy가 더 많이 쓰이는 까닭의 하나라고 적는다 [@Goodfellow2016].

> **핵심** classification loss에는 logit을 넘긴다. `nn.CrossEntropyLoss`와 `nn.BCEWithLogitsLoss`는 loss 안에서 log-softmax나 log-sigmoid를 계산해, exp를 log로 상쇄한다. 그래서 확신한 채 틀린 예제에서도 gradient가 크게 남는다.

### 3.6 label smoothing

정답 class 하나만 1인 hard target으로 학습하면 모델은 확률 1에 다가가려고 logit을 계속 키운다. Goodfellow 등은 softmax가 확률을 정확히 0이나 1로 낼 수 없어서, hard target으로 maximum likelihood 학습을 하면 weight를 점점 키우며 갈수록 극단적인 예측을 하고 수렴하지 않을 수 있다고 적는다 [@Goodfellow2016]. Szegedy 등은 정답 label 하나로 학습하면 cross-entropy의 최솟값 0은 유한한 logit으로는 닿지 않고, 정답 logit이 다른 모든 logit보다 훨씬 커질 때 다가간다고 설명한다 [@Szegedy2016]. 그리고 이것이 overfitting(과적합)을 부를 수 있고, 모델이 예측에 지나치게 확신하게 만든다고 적는다 [@Szegedy2016].

label smoothing(라벨 스무딩)은 정답 distribution을 조금 평평하게 만든다. Szegedy 등은 정답 label $y$의 distribution $\delta_{k,y}$를 고정 distribution $u(k)$와 $1 - \epsilon$, $\epsilon$의 비중으로 섞은 $q'(k) = (1 - \epsilon)\delta_{k,y} + \epsilon u(k)$로 바꾸고 [@Szegedy2016], 실험에서는 $u(k)$로 uniform distribution $1/K$를 썼다 [@Szegedy2016].

$$q'(k) = (1 - \epsilon)\,\delta_{k,y} + \frac{\epsilon}{K}$$

$\delta_{k,y}$는 $k = y$이면 1, 아니면 0이다. $\epsilon$은 섞는 양, $K$는 class 수다. Müller 등도 같은 식의 target과 network 출력 사이의 cross-entropy를 최소화하는 것으로 label smoothing을 정의한다 [@Muller2019]. PyTorch의 `nn.CrossEntropyLoss`는 `label_smoothing` 인자로 $[0.0, 1.0]$의 smoothing 양을 받고(기본 0.0), 이때 target이 원래 정답과 uniform distribution의 mixture(혼합)가 된다고 적는다 [@PyTorch2026e]. 문서는 식을 따로 적지 않으므로 어느 식인지 실행으로 확인한다. `nn.CrossEntropyLoss`는 정답으로 class 확률을 받을 수도 있다 [@PyTorch2026e].

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
Z, y, eps, K = torch.randn(3, 4), torch.tensor([0, 3, 1]), 0.1, 4
ref = F.cross_entropy(Z, y, label_smoothing=eps)
onehot = F.one_hot(y, K).float()
szegedy = (1 - eps) * onehot + eps / K                   # (1 - ε)·정답 + ε/K
goodfellow = (1 - eps) * onehot + eps / (K - 1) * (1 - onehot)   # 나머지에 ε/(K - 1)
print(round(ref.item(), 4))
print((F.cross_entropy(Z, szegedy) - ref).abs().item())   # 확률 target
print((F.cross_entropy(Z, goodfellow) - ref).abs().item())
```

```text
0.9447
1.1920928955078125e-07
0.030678987503051758
```

PyTorch의 `label_smoothing=0.1`은 Szegedy 등의 식으로 만든 확률 target과 $1.2 \times 10^{-7}$만큼, 곧 float32 반올림만큼 달랐다. 정답에 $1 - \epsilon$, 나머지에 $\epsilon/(K - 1)$을 주는 다른 식과는 0.031 달랐다. Szegedy 등은 이렇게 섞은 target의 cross-entropy가 원래 정답과의 cross-entropy에 $1 - \epsilon$을, $u$와의 cross-entropy에 $\epsilon$을 곱해 더한 것과 같다고 보인다 [@Szegedy2016]. 그래서 label smoothing은 loss 하나를 둘로 바꾸는 것과 같고, 둘째 loss는 모델의 예측 distribution이 고정 distribution $u$에서 벗어나는 것을 벌한다고 설명한다 [@Szegedy2016]. [2.4장 §4](../part02-math-and-tools/02-04-information-theory.md#4-kl-divergence)에서 본 대로 cross-entropy는 target 쪽 distribution의 entropy(엔트로피)보다 작아지지 않는다. 그래서 이때 loss는 0까지 내려가지 않고, 섞은 target의 entropy가 하한이다.

> **표준과 관례** label smoothing의 식은 문헌마다 다르다. Szegedy 등과 Müller 등은 정답 distribution과 uniform distribution을 섞어 틀린 class마다 $\epsilon/K$, 정답에 $1 - \epsilon + \epsilon/K$를 준다 [@Szegedy2016; @Muller2019]. Goodfellow 등은 출력이 $K$개인 softmax 모델에서 target 0과 1을 각각 $\epsilon/(K - 1)$과 $1 - \epsilon$으로 바꾼다 [@Goodfellow2016]. PyTorch 2.11의 `label_smoothing`은 위의 실행에서 앞의 식과 같았다. 같은 $\epsilon$이라도 식이 다르면 target이 다르다.

Szegedy 등은 class가 1000개인 ImageNet 실험(ILSVRC 2012)에서 $u(k) = 1/1000$, $\epsilon = 0.1$을 썼고, top-1 error와 top-5 error가 모두 약 0.2%(절대) 꾸준히 나아졌다고 보고한다 [@Szegedy2016]. Müller 등은 그들이 실험한 image classification(이미지 분류)과 번역 모델에서 label smoothing이 학습한 모델의 calibration(보정)을 암묵적으로 맞춰 confidence가 accuracy(정확도)와 더 맞게 된다는 것을 보였다 [@Muller2019]. 대가도 있다. 같은 연구는 teacher(교사)를 label smoothing으로 학습하면 그 teacher로 distillation(증류)한 student(학생)의 성능이 더 나쁘다고 보였고 [@Muller2019], label smoothing이 같은 class의 학습 예제 representation(표현)을 촘촘한 cluster(군집)로 모아 class 사이의 similarity(유사도) 정보가 logit에서 사라지게 한다고 설명한다 [@Muller2019]. Goodfellow 등은 label smoothing을 regularization(규제) 방법의 하나로 다룬다([4.6장 §1.3](04-06-regularization-normalization.md#13-이-장이-다루지-않는-regularization)의 표) [@Goodfellow2016]. distillation은 9.6장에서 본다.

## 4. loss 값의 크기

### 4.1 cross-entropy는 nat로 잰다

cross-entropy 값은 정답 class에 모델이 준 확률의 $-\log$를 평균한 것이다([2.4장 §5.1](../part02-math-and-tools/02-04-information-theory.md#51-정답이-one-hot이면-정답-class의--log-q)). 자연로그이므로 단위는 nat이다. 평균 loss는 확률의 평균이 아니라 log 확률의 평균이다. 정답에 0.99와 0.01을 준 두 예제의 평균 loss는 $(0.010 + 4.605)/2 \approx 2.31$로, 두 예제 모두에 0.1을 준 loss $-\log 0.1 \approx 2.30$과 거의 같다. 확률의 평균은 0.5인데도 그렇다. 정답에 확률을 거의 주지 않은 예제 몇이 평균 loss를 크게 끌어올린다.

모든 class에 $1/K$를 주는 모델의 loss는 정답이 무엇이든 $\log K$다. class가 10개이면 $\log 10 \approx 2.3026$이다. 학습 전 모델의 loss가 이 값과 얼마나 가까운지 본다. 784-128-10 multilayer perceptron(MLP, 다층 퍼셉트론)을 PyTorch 기본 초기값으로 만들어 무작위 입력에 넣는다.

```python
import math
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))   # 학습 전
X, y = torch.randn(256, 784), torch.randint(0, 10, (256,))
with torch.no_grad():
    Z = model(X)
print(round(F.cross_entropy(Z, y).item(), 4), round(math.log(10), 4))
print(round(Z.abs().max().item(), 3), round(torch.softmax(Z, dim=1).max().item(), 3))
```

```text
2.3304 2.3026
0.838 0.21
```

첫 loss는 2.3304로 $\log 10$과 가깝다. logit의 절댓값은 가장 커도 0.838이고 softmax 확률도 가장 커야 0.21이라, 예측이 거의 고르다. [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)의 binary classification도 학습 전 loss가 0.6838로 $\log 2 = 0.6931$ 근처였다. 그래서 첫 loss는 쉬운 점검이 된다. 첫 loss가 $\log K$보다 훨씬 크면 정답 확률이 $1/K$보다 훨씬 작은 예측, 곧 크게 확신한 채 틀린 예측이 섞여 있다는 뜻이다. 그럴 때 무엇을 의심하는지는 [4.7장 §7](04-07-training-stability.md#7-진단-순서)에서 본다. language model(언어 모델)의 loss를 perplexity로 읽는 법은 [7.4장 §2.2](../part07-language-models/07-04-language-model-evaluation.md#22-손-계산-평균-선택지-수)에서 본다.

### 4.2 MSE는 정답 단위의 제곱이다

MSE의 단위는 정답 단위의 제곱이다([3.6장 §5.1](../part03-ml-basics/03-06-evaluation-design.md#51-세-가지-정의)). 정답을 m에서 cm로 바꾸면 같은 모델의 MSE는 $100^2 = 10^4$배가 되고, 예측에 대한 derivative $2(\hat{y} - y)$는 100배가 된다. 그래서 MSE 값의 크기는 정답의 단위와 범위를 함께 적어야 읽을 수 있고, 다른 loss와 더할 때 문제가 된다(§5).

### 4.3 reduction: 무엇으로 나누나

`nn.CrossEntropyLoss`의 `reduction`은 기본값이 `'mean'`이다. `'sum'`은 예제마다의 loss를 더하기만 하고, `'none'`은 예제마다의 값을 돌려준다 [@PyTorch2026e]. 합을 쓰면 gradient가 batch 크기 $B$배로 커지므로, 같은 learning rate가 $B$배 큰 걸음이 된다. 평균 MSE와 제곱합의 관계를 [3.2장 §3](../part03-ml-basics/03-02-build-linear-regression.md#3-loss-mse)에서 본 것과 같다. 로그에 찍힌 loss가 무엇의 평균인지는 [4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)에서 보았다.

평균의 분모가 batch 크기와 다를 때도 있다. `nn.MSELoss`의 `'mean'`은 batch가 아니라 모든 원소의 수로 나눈다 [@PyTorch2026e]. 정답이 `(B, 3)`이면 $3B$로 나눈다. `nn.CrossEntropyLoss`의 `ignore_index`는 무시할 정답 값을 정하고(기본 −100), 그 정답은 입력 gradient에 기여하지 않으며 평균도 무시하지 않은 정답에 대해서만 낸다 [@PyTorch2026e]. 이 인자는 정답이 class 번호일 때만 쓸 수 있다 [@PyTorch2026e].

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
Z = torch.randn(6, 5)                                    # 위치 6개, class 5개
y = torch.tensor([1, 0, 4, -100, 2, -100])               # -100: 기본 ignore_index
per = F.cross_entropy(Z, y, reduction="none")
print(per.numpy().round(4))                              # 무시한 자리는 0
mean = F.cross_entropy(Z, y)                             # 기본 reduction="mean"
keep = y != -100
print(round(mean.item(), 4), round((per.sum() / keep.sum()).item(), 4))
print(round(F.cross_entropy(Z[keep], y[keep]).item(), 4))   # 무시한 자리를 빼고 계산
print(round(F.cross_entropy(Z, y, reduction="sum").item(), 4), round(per.sum().item(), 4))
```

```text
[2.6347 0.8144 2.2502 0.     2.253  0.    ]
1.9881 1.9881
1.9881
7.9522 7.9522
```

정답이 −100인 두 자리는 loss가 0이다. 평균 1.9881은 합 7.9522를 6이 아니라 무시하지 않은 4로 나눈 값이고, 그 네 자리만 뽑아 계산한 값과 같다. 9.3장에서 답 부분의 token(토큰)만 loss에 넣을 때 이 인자를 쓴다. batch마다 무시하지 않은 위치의 수가 다르면, batch마다의 평균을 다시 평균한 값이 전체 위치의 평균과 달라진다. 그 문제는 [4.8장 §6.2](04-08-gpu-memory.md#62-평균에-든-원소-수가-다르면)에서 본다.

## 5. 여러 loss를 더하기

모델 하나를 여러 목표로 학습할 때는 loss를 하나로 합친다. 가장 흔한 꼴은 가중합이다.

$$J = \sum_{i} \lambda_i J_i$$

$J_i$는 목표 $i$의 loss, $\lambda_i \ge 0$은 그 비중을 정하는 수다. optimizer가 따라가는 것은 scalar 하나의 gradient이고, 그 gradient는 $\sum_i \lambda_i \nabla J_i$다. 여러 이름으로 이미 만났다.

- **penalty.** Goodfellow 등은 neural network를 학습하는 전체 cost function이 흔히 기본 cost function 하나에 regularization 항을 더한 것이라고 적는다 [@Goodfellow2016]. regularize한 objective는 $\tilde{J}(\boldsymbol{\theta}) = J(\boldsymbol{\theta}) + \alpha\Omega(\boldsymbol{\theta})$이고, $\alpha$는 penalty $\Omega$의 상대적 기여를 정하는 hyperparameter다 [@Goodfellow2016]. weight decay(가중치 감쇠)가 그 예다([3.5장 §5.2](../part03-ml-basics/03-05-overfitting-generalization.md#52-regularization과-weight-decay)).
- **multi-task learning(다중 과제 학습).** task(과제)마다의 loss를 더하면 공유 layer는 모든 task의 gradient를 더한 방향으로 바뀌고 head는 자기 task의 gradient로만 바뀐다([3.10장 §3.2](../part03-ml-basics/03-10-other-learning-paradigms.md#32-loss와-gradient-어느-weight가-무엇으로-바뀌나)).
- **distillation.** Hinton 등은 정답 label을 알면 높은 temperature(온도)에서 soft target과의 cross-entropy와, temperature 1에서 정답 label과의 cross-entropy를 weighted average(가중 평균)하는 것이 낫고, 둘째에 상당히 낮은 weight를 줄 때 대체로 결과가 가장 좋았다고 적는다 [@Hinton2015]. temperature $T$에서 soft target이 만드는 gradient의 크기는 $1/T^2$로 줄어들므로, 둘을 함께 쓸 때 $T^2$를 곱해야 temperature를 바꿔도 두 target의 상대 기여가 대략 유지된다 [@Hinton2015]. 9.6장에서 본다.
- **그 밖.** 물체의 class와 위치를 함께 맞추는 detection model(검출 모델)은 [6.5장](../part06-computer-vision/06-05-detection-classic.md#6-loss), KL divergence(KL 발산) 항을 더하는 variational autoencoder(VAE, 변분 오토인코더)는 11.4장에서 본다([2.4장 §6](../part02-math-and-tools/02-04-information-theory.md#6-뒤에서-다시-만나는-곳)).

Hinton 등의 $T^2$는 이 절의 요점을 보여 준다. loss를 더할 때 중요한 것은 loss 값의 크기가 아니라 각 loss가 공유 parameter에 만드는 gradient의 크기다. 단위가 다른 두 loss를 그대로 더하면 큰 쪽이 공유 weight의 gradient를 차지한다. 위치를 픽셀로 맞추는 MSE와 class를 맞추는 cross-entropy를 한 공유 layer 위에 둔다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
X = torch.randn(64, 4)
pos, cls = torch.rand(64, 1) * 200, torch.randint(0, 3, (64,))   # 위치(픽셀)와 class
shared, head_pos, head_cls = nn.Linear(4, 8), nn.Linear(8, 1), nn.Linear(8, 3)
H = torch.relu(shared(X))
for scale in [1.0, 200.0]:                               # 위치 정답을 그대로, 또 200으로 나눠서
    J_pos = F.mse_loss(head_pos(H), pos / scale)
    J_cls = F.cross_entropy(head_cls(H), cls)
    g_pos = torch.autograd.grad(J_pos, shared.weight, retain_graph=True)[0].norm()
    g_cls = torch.autograd.grad(J_cls, shared.weight, retain_graph=True)[0].norm()
    print(scale, round(J_pos.item(), 2), round(J_cls.item(), 4), round(g_pos.item(), 3), round(g_cls.item(), 4))
```

```text
1.0 11679.61 1.1852 42.46 0.1644
200.0 0.19 1.1852 0.174 0.1644
```

출력은 차례로 나눈 수, 위치 MSE, class cross-entropy, 공유 weight에 대한 두 gradient의 norm이다. 정답이 0~200 픽셀이면 학습 전 위치 MSE는 11,679.61이고 cross-entropy는 1.19다. 공유 weight의 gradient norm은 42.46과 0.164로 약 258배 차이다. 그대로 더하면 공유 layer는 거의 위치만 보고 바뀐다. 위치 정답을 200으로 나눠 0~1로 맞추자 MSE는 0.19, gradient norm은 0.174와 0.164로 비슷해졌다. loss 값의 비(약 9,850배)와 gradient norm의 비(약 258배)도 같지 않았다. 비중을 맞출 때는 loss 값보다 각 loss가 공유 parameter에 만드는 gradient의 크기를 본다.

정답의 단위를 맞춘 뒤에도 $\lambda_i$를 무엇으로 둘지는 정해지지 않는다. $\lambda_i$는 학습이 고치지 않는 hyperparameter이므로 validation set(검증 세트)에서 고른다([3.1장 §4](../part03-ml-basics/03-01-model-loss-optimization.md#4-parameter와-hyperparameter)). task마다의 비중을 학습으로 정하는 방법도 있다는 것은 3.10장 §3.2에서 보았다.

## 6. class 비율이 치우친 데이터

### 6.1 무엇이 문제인가

class imbalance(클래스 불균형)가 accuracy를 어떻게 속이는지는 [3.6장 §6.3](../part03-ml-basics/03-06-evaluation-design.md#63-class-imbalance-언제나-정상이면-099)에서 보았다. 이 절은 학습 쪽을 본다. Google의 용어집은 class-balanced dataset과 class-imbalanced dataset(데이터셋) 사이에 정해진 경계는 없고, 그 구분은 아주 불균형한 dataset으로 학습한 모델이 수렴하지 못할 때 중요해진다고 적는다 [@Google2026].

Google의 Machine Learning Crash Course는 까닭을 batch에서 찾는다. 학습하려면 batch에 positive와 negative가 충분히 있어야 하는데, 심한 불균형 dataset에는 제대로 학습할 만큼의 minority class(소수 클래스) 예제가 없을 수 있다 [@Google2026g]. majority class(다수 클래스) 200개, minority class 2개인 dataset에서 batch 크기가 20이면 대부분의 batch에 minority 예제가 없고, 100이면 batch마다 평균 하나뿐이다 [@Google2026g]. 같은 자료는 모델이 class마다 feature가 어떻게 생겼는지와 class가 얼마나 흔한지를 함께 배워야 하는데 표준 학습은 둘을 뒤섞는다고 적는다 [@Google2026g]. loss로 보면 이렇다. batch 평균 loss에서 positive의 비중은 batch 안의 positive 비율만큼이다. positive가 2%면 negative를 맞히는 것만으로 평균 loss의 대부분을 줄일 수 있다.

손실을 바꾸는 길은 둘이다. 드문 class의 예제가 loss에 더 크게 들어가게 class weight(클래스 가중치)를 주거나, 드문 class의 예제를 더 자주 뽑는다(resampling).

### 6.2 class weight

`nn.CrossEntropyLoss`의 선택 인자 `weight`는 class마다 weight를 주는 크기 $C$의 1D tensor(텐서)이고, training set(학습 세트)의 class가 불균형할 때 특히 쓸모가 있다 [@PyTorch2026e]. 이때 `reduction='mean'`은 weighted average다. 예제마다의 loss $l_n = -w_{y_n}\log q_{n, y_n}$을 더해 예제 수가 아니라 그 예제들의 $w_{y_n}$ 합으로 나눈다 [@PyTorch2026e].

binary classification의 `nn.BCEWithLogitsLoss`는 `pos_weight`로 positive 예제에 weight를 주어 recall과 precision을 맞바꿀 수 있다 [@PyTorch2026e]. positive 항에 $p_c$를 곱하고, $p_c > 1$이면 recall이, $p_c < 1$이면 precision이 올라간다 [@PyTorch2026e]. 문서의 예로, 한 class에 positive 100개와 negative 300개가 있으면 `pos_weight`는 $300/100 = 3$이고 loss는 positive가 $3 \times 100 = 300$개인 것처럼 동작한다 [@PyTorch2026e]. `pos_weight`는 정답과 broadcast되는 tensor이고 class 축의 크기가 class 수와 같아야 한다 [@PyTorch2026e]. 같은 함수의 `weight` 인자는 class마다가 아니라 batch 원소마다의 loss에 곱하는 weight다 [@PyTorch2026e].

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
z, t = torch.randn(4), torch.tensor([1.0, 0.0, 0.0, 0.0])         # positive 1개, negative 3개
pw = F.binary_cross_entropy_with_logits(z, t, pos_weight=torch.tensor(3.0), reduction="sum")
z3 = torch.cat([z[:1].repeat(3), z[1:]])                            # positive를 세 번 넣는다
t3 = torch.cat([t[:1].repeat(3), t[1:]])
print(round(pw.item(), 4), round(F.binary_cross_entropy_with_logits(z3, t3, reduction="sum").item(), 4))
Z, y, w = torch.randn(4, 2), torch.tensor([1, 0, 0, 0]), torch.tensor([1.0, 3.0])   # class 1에 3배
per = F.cross_entropy(Z, y, weight=w, reduction="none")             # 예제마다 w[y]를 곱한 값
mean = F.cross_entropy(Z, y, weight=w)                              # 기본 reduction="mean"
print(round(mean.item(), 4), round((per.sum() / w[y].sum()).item(), 4), round(per.mean().item(), 4))
```

```text
2.2638 2.2638
0.9235 0.9235 1.3853
```

`pos_weight=3`의 합은 positive 예제를 세 번 넣은 합과 같다. 「300개인 것처럼」이 이 뜻이다. 평균을 내면 둘의 분모(4와 6)가 달라 값이 달라진다. 아래 줄은 `nn.CrossEntropyLoss`의 `weight`다. 기본 평균 0.9235는 weight를 곱한 loss의 합을 weight의 합 $3 + 1 + 1 + 1 = 6$으로 나눈 값이고, 예제 수 4로 나눈 1.3853이 아니다.

weight는 모델이 내는 확률을 바꾼다. 입력 하나에서 정답이 positive일 참 확률을 $\pi$라 하자. `pos_weight`가 $w$이면 그 입력에서 기대되는 loss는 $-\big[w\pi\log q + (1 - \pi)\log(1 - q)\big]$이고, $q$는 모델이 낸 확률이다. 이것을 $q$로 미분해 0으로 두면 가장 작게 하는 $q$가 나온다.

$$q^* = \frac{w\pi}{w\pi + 1 - \pi}, \qquad \frac{q^*}{1 - q^*} = w \cdot \frac{\pi}{1 - \pi}$$

$\pi/(1 - \pi)$는 odds(오즈)다. weight $w$는 odds를 $w$배로 부풀린다. 그래서 모델이 이 최적에 닿는다면, 가중한 모델의 threshold 0.5는 가중하지 않은 모델의 threshold $1/(1 + w)$와 같은 결정을 낸다. $q^* = 0.5$가 되는 $\pi$가 $1/(1 + w)$이기 때문이다. $w = 49$이면 $1/50 = 0.02$다. [3.8장 §6.1](../part03-ml-basics/03-08-thresholds-curves.md#61-비용과-calibration된-확률이-있을-때)의 비용 threshold $c_{FP}/(c_{FP} + c_{FN})$에 $c_{FN}/c_{FP} = w$를 넣은 값과 같다. positive를 놓치는 비용을 $w$배로 두는 것을 threshold 대신 loss에서 한 셈이다. 또 $q^*$는 $\pi$가 클수록 커지므로, odds를 $w$배 해도 예제를 점수 순으로 늘어놓은 순서는 바뀌지 않는다. 그래서 모델이 최적에 닿는다면 threshold를 모두 훑는 AP처럼 순서만 보는 지표는 그대로이고, 바뀌는 것은 threshold 0.5의 결정이다. 대가는 확률이다. 가중한 모델이 내는 $q$는 더는 positive일 확률이 아니다. Google의 용어집은 예측의 평균이 label 평균에서 얼마나 떨어져 있는지를 prediction bias(예측 편향)라 부른다 [@Google2026].

### 6.3 resampling

resampling은 학습에 쓰는 예제의 비율 자체를 바꾼다. oversampling은 class-imbalanced dataset에서 더 균형 잡힌 training set을 만들려고 minority class의 예제를 여러 번 다시 쓰는 것이고 [@Google2026], oversampling할 때는 overfitting을 조심해야 한다 [@Google2026]. 같은 minority class 예제를 여러 번 보므로 모델이 그 예제들을 외우기 쉬워서다. undersampling(언더샘플링)은 majority class의 예제를 빼는 것이고, 그렇게 만든 training set은 더 좋은 모델을 낼 수도 있고 예제가 모자랄 수도 있다 [@Google2026].

PyTorch에서는 `WeightedRandomSampler(weights, num_samples, replacement=True, generator=None)`가 $[0, \dots, \text{len(weights)} - 1]$의 index를 주어진 비중으로 뽑는다 [@PyTorch2026c]. `weights`는 합이 1일 필요가 없고, `num_samples`는 뽑을 개수다 [@PyTorch2026c]. `replacement=True`(기본)이면 복원 추출이다 [@PyTorch2026c]. `DataLoader`에 `sampler`를 주면 `shuffle`을 함께 주면 안 된다 [@PyTorch2026c]. 예제마다 비중을 「그 class의 예제 수 분의 1」로 주면, 뽑힌 예제는 expectation으로 두 class가 반반이다.

oversampling과 class weight는 expectation으로 보면 같은 objective의 상수배다. positive $n_+$개, negative $n_-$개, 모두 $N$개라 하자. 위처럼 뽑으면 기대 loss는 positive 평균 loss와 negative 평균 loss를 반반 섞은 것이다. `pos_weight` $= n_-/n_+$로 평균을 내면 $(n_-/N)$×(positive 평균 loss + negative 평균 loss)가 된다. positive 2%면 둘의 비는 $0.98/0.5 = 1.96$이라, 방향은 같고 크기만 약 두 배 다르다. 다른 것은 batch에 무엇이 들어가느냐다. oversampling은 같은 positive를 여러 번 보이고, class weight는 드문 positive 하나에 큰 gradient를 준다.

Google의 자료는 두 길을 함께 쓰는 기법을 소개한다. downsampling은 undersampling처럼 majority class를 줄이는 일로, majority class 예제의 적은 비율만 학습에 쓰는 것이고, batch마다 minority 예제가 충분히 들어갈 확률을 크게 높인다 [@Google2026g]. majority 99%, minority 1%인 dataset에서 majority를 25분의 1로 줄이면 majority 80%, minority 20%가 된다 [@Google2026g]. 그런데 downsampling은 실제보다 class가 균형 잡힌 세계를 모델에 보여 주어 prediction bias를 만들므로, 줄인 배율만큼 majority class의 loss에 weight를 준다(25분의 1로 줄였으면 25를 곱한다) [@Google2026g]. 용어집은 이것을 upweighting이라 부른다 [@Google2026]. 문서는 이렇게 하면 모델이 feature와 label의 관계와 실제 class distribution을 모두 알게 되고, minority class를 더 자주 보아 더 빨리 수렴한다고 적는다 [@Google2026g]. 얼마나 줄이고 키울지는 다른 hyperparameter처럼 배율을 바꿔 가며 실험해서 정한다 [@Google2026g]. §6.2의 식으로 보면, downsampling으로 부풀린 odds를 upweighting이 되돌리는 것이다.

### 6.4 실험: positive 2%에서 weight와 oversampling

설정은 실행 전에 정해 두었다. 입력은 10차원이고, 정답은 확률 0.02로 positive다. negative의 입력은 standard normal distribution에서, positive의 입력은 평균만 앞 3차원에서 1.5 옮긴 normal distribution에서 뽑는다. train 20,000개(positive 402~444개), test 50,000개(positive 956~1,076개)를 seed 0~4마다 새로 뽑는다. 모델은 rectified linear unit(ReLU)을 쓴 10-32-1 MLP이고 logit 하나를 낸다. 세 조건은 seed마다 같은 데이터와 같은 초기값에서 시작해, batch 128, learning rate 0.1의 `torch.optim.SGD`로 20 epoch 학습한다.

- **weight 없음**: `nn.BCEWithLogitsLoss()`, `DataLoader(shuffle=True)`.
- **`pos_weight`**: train의 negative 수/positive 수(44.05~48.75)를 `pos_weight`로 준다.
- **oversampling**: 예제마다 「그 class의 train 수 분의 1」을 비중으로 `WeightedRandomSampler`가 epoch마다 20,000개를 복원 추출한다. loss는 weight 없음과 같다.

지표는 test에서 잰다. threshold 0.5의 precision과 recall, threshold를 모두 훑는 AP([3.8장 §3.2](../part03-ml-basics/03-08-thresholds-curves.md#32-average-precision)), 평균 예측 확률이다. positive 예측이 하나도 없으면 precision을 「정해지지 않음」으로 두기로 했지만([3.7장 §3.4](../part03-ml-basics/03-07-precision-recall-f1.md#34-양-끝)), 이 실행에서 그런 seed는 없었다.

| 조건 | precision(0.5) | recall(0.5) | AP | 평균 예측 확률 |
|---|---|---|---|---|
| weight 없음 | 0.655~0.792 | 0.404 ± 0.026 | 0.597 ± 0.020 | 0.019~0.022 |
| `pos_weight` | 0.124~0.193 | 0.885 ± 0.014 | 0.580 ± 0.022 | 0.12~0.16 |
| oversampling | 0.141~0.189 | 0.888 ± 0.018 | 0.588 ± 0.023 | 0.13~0.16 |

precision과 평균 예측 확률은 다섯 seed의 범위, 나머지는 평균 ± standard deviation이다. test의 실제 positive 비율은 0.019~0.022였다. 판정 기준도 실행 전에 정했다.

- **H1(threshold 0.5의 recall은 오르고 precision은 내린다): 그대로 나왔다.** `pos_weight`와 oversampling 모두 다섯 seed 전부에서 recall이 weight 없음보다 높고 precision이 낮았다. recall은 0.40에서 0.89 안팎으로, precision은 0.74에서 0.16 안팎(평균)으로 움직였다.
- **H2(AP는 크게 바뀌지 않는다): 기준으로는 그대로 나왔다.** 같은 seed끼리 뺀 AP 차이의 평균 절댓값은 `pos_weight` 0.0185, oversampling 0.0100이고, weight 없음 AP의 seed 간 standard deviation 0.0201보다 작았다. 다만 방향은 있었다. 차이는 `pos_weight`가 −0.024, −0.017, −0.004, −0.043, +0.005, oversampling이 −0.012, −0.015, −0.006, −0.014, +0.003으로, 둘 다 다섯 seed 중 넷에서 AP가 조금 낮았다. 이 설정에서는 class weight가 예제의 순서를 낫게 만들지 않았다.

함께 잰 값이 둘 더 있다. weight 없는 모델을 threshold $1/(1 + w)$(0.020~0.022)로 자르면 precision 0.146~0.178, recall 0.879~0.906이었다. `pos_weight` 모델의 threshold 0.5(precision 0.124~0.193, recall 0.869~0.897)와 비슷하다. §6.2의 식대로, class weight는 이 실험에서 threshold를 옮긴 것과 비슷한 결정을 냈다. 그리고 확률이 달라졌다. weight 없는 모델의 평균 예측 확률 0.019~0.022는 실제 비율과 거의 같았지만, `pos_weight`와 oversampling 모델은 0.12~0.16으로 seed마다 실제 비율의 6~9배였다. 두 모델의 출력은 [2.3장 §9.2](../part02-math-and-tools/02-03-probability-statistics.md#92-calibration-09라고-하면-90-맞나)의 뜻에서 calibration이 맞지 않고, 확률로 읽으려면 다시 맞춰야 한다. 학습 데이터와 쓸 곳의 class 비율이 다를 때 확률을 고치는 식은 [3.8장 §6.1](../part03-ml-basics/03-08-thresholds-curves.md#61-비용과-calibration된-확률이-있을-때)에서 보았다.

정리하면, 이 크기의 데이터에서 weight 없는 모델도 batch마다 positive를 평균 2.6개쯤 보며 순서를 잘 배웠다(AP 0.60). class weight와 oversampling이 바꾼 것은 주로 threshold 0.5의 자리와 확률의 calibration이었다. 그 자리가 목적이라면 [3.8장 §6](../part03-ml-basics/03-08-thresholds-curves.md#6-threshold-고르기)처럼 학습 뒤 validation set에서 threshold를 고르는 길도 있다. 불균형이 더 심해 batch에 minority가 거의 들어가지 않을 때 무엇이 달라지는지는 이 실험으로 가리지 않았다. 실행 조건은 §2.3과 같고, 새 프로세스로 두 번 돌려 출력이 같았다. 다섯 seed를 모두 도는 데 약 12초 걸렸다. 코드는 같은 폴더의 `class_imbalance.py`다. focal loss는 [6.5장](../part06-computer-vision/06-05-detection-classic.md#64-focal-loss)에서 본다.

> **핵심** class weight와 oversampling은 드문 class의 비중을 키워 threshold 0.5의 recall을 올리고 precision을 낮춘다. 그 대신 모델의 출력은 더는 class 확률이 아니다. 비슷한 결정은 weight 없는 모델의 threshold를 옮겨서도 얻을 수 있었다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| loss와 metric | loss는 학습이 gradient를 구해 줄이는 값, metric은 성능을 읽는 값이다([3.6장 §2](../part03-ml-basics/03-06-evaluation-design.md#2-loss와-metric은-다르다)). class weight나 label smoothing을 넣은 loss 값은 넣지 않은 loss 값과 바로 비교할 수 없다 |
| `CrossEntropyLoss`와 `NLLLoss` | `CrossEntropyLoss`는 logit을 받아 log-softmax와 NLL을 함께 계산한다. `NLLLoss`는 이미 log-softmax를 거친 log-probability를 받는다. `NLLLoss(LogSoftmax(z))`가 `CrossEntropyLoss(z)`다 |
| logit을 받는 함수와 확률을 받는 함수 | `CrossEntropyLoss`·`BCEWithLogitsLoss`는 logit, `NLLLoss`는 log-probability, `BCELoss`는 sigmoid를 거친 확률을 받는다. softmax 출력을 `CrossEntropyLoss`에 넣으면 오류 없이 틀린다(§3.3) |
| multi-class와 multi-label | multi-class는 예제마다 class가 하나라 softmax와 `CrossEntropyLoss`, 정수 정답 `(B,)`를 쓴다. multi-label은 class마다 따로 붙는지 묻는 binary classification $K$개라 `BCEWithLogitsLoss`, float 정답 `(B, K)`를 쓴다 |
| `weight`와 `pos_weight` | `CrossEntropyLoss`의 `weight`는 class마다의 weight이고 평균의 분모도 weight 합이 된다. `BCEWithLogitsLoss`의 `weight`는 원소마다의 weight, `pos_weight`는 class마다 positive 항에 곱하는 weight다 |
| loss가 작으면 잘 맞힌다? | 평균 cross-entropy가 작아도 몇 예제는 크게 틀릴 수 있고, accuracy가 같아도 loss는 다를 수 있다. loss 값은 `reduction`, weight, 정답의 단위, label smoothing에 따라 달라지므로 같은 설정끼리만 비교한다 |

## 정리

- loss는 모델이 예측할 값을 정한다. MSE는 조건부 평균, MAE는 조건부 median 쪽으로 간다. 예측에 대한 derivative가 MSE는 $2(\hat{y} - y)$로 residual에 비례하고 MAE는 $\mathrm{sign}(\hat{y} - y)$로 크기가 1이기 때문이다. MSE는 Gaussian, MAE는 Laplace distribution을 가정한 NLL과 같은 parameter를 고른다.
- Huber loss는 $\lvert r\rvert < \delta$에서 $\frac{1}{2}r^2$, 그 밖에서 $\delta(\lvert r\rvert - \frac{1}{2}\delta)$이고, 예제 하나의 gradient를 $\pm\delta$로 자른다. Smooth L1은 Huber를 $\beta$로 나눈 것이다. 정답 5%에 10을 더한 실험에서 참값 1인 절편이 MSE로는 1.50, MAE로는 1.00, Huber로는 1.05로 학습됐다.
- classification loss 가운데 `nn.CrossEntropyLoss`와 `nn.BCEWithLogitsLoss`는 logit을 받는다. `nn.CrossEntropyLoss`는 logit `(B, K)`와 정수 정답 `(B,)`로 log-softmax + NLL을 계산하고, binary·multi-label은 `nn.BCEWithLogitsLoss`다. softmax를 먼저 씌우면 class 10개에서 loss가 1.461~2.461에 갇히고, sigmoid 출력에 MSE를 쓰면 확신한 채 틀린 예제의 gradient가 0에 가까워진다. batch 평균 cross-entropy의 logit gradient는 $(\mathbf{Q} - \mathbf{Y})/B$다.
- label smoothing은 정답을 $(1 - \epsilon)\delta_{k,y} + \epsilon/K$로 바꾸며, PyTorch의 `label_smoothing`은 이 식이다. 문헌에 따라 $\epsilon/(K - 1)$을 쓰는 식도 있다.
- cross-entropy 값은 정답 확률의 $-\log$ 평균(nat)이고, 고르게 찍으면 $\log K$다. 학습 전 첫 loss가 $\log K$ 근처인지 본다. MSE는 정답 단위의 제곱이다. `reduction='sum'`은 gradient를 $B$배로 키우고, `ignore_index`와 `weight`는 평균의 분모를 바꾼다.
- 여러 loss의 합 $\sum_i \lambda_i J_i$에서는 gradient의 크기가 비중을 정한다. 정답 단위를 맞추고 $\lambda_i$는 validation set에서 고른다.
- class weight와 oversampling은 expectation으로 같은 방향의 objective다. 모델이 최적에 닿는다면, weight $w$는 odds를 $w$배로 부풀려 threshold $1/(1 + w)$로 자른 것과 같은 결정을 낸다. positive 2% 실험에서 둘 다 recall을 올리고 precision을 낮췄지만 AP는 크게 바뀌지 않았고, 평균 예측 확률은 실제 비율의 6~9배가 됐다.

## 확인 문제

1. class가 10개인 classification 모델을 학습하기 전에 첫 batch의 평균 cross-entropy를 쟀다. 몇 근처가 나와야 하나? 15가 나왔다면 정답 확률은 평균적으로 어떤 크기인가?
2. 모델 끝에 `nn.Softmax`를 두고 그 출력을 `nn.CrossEntropyLoss`에 넣었다. class가 10개일 때 loss는 어느 범위에 갇히고, 왜 학습이 잘 되지 않나?
3. 정답 $[2, 3, 4, 5, 6]$에 상수 하나를 예측한다. 마지막 정답을 56으로 바꾸면 MSE와 MAE를 가장 작게 하는 상수는 각각 어떻게 바뀌나? 상수 4에서 56인 예제 하나의 loss를 예측으로 미분한 값은 MSE와 MAE에서 각각 얼마인가?
4. 위치를 맞추는 MSE가 class를 맞추는 cross-entropy보다 값이 100배 크다. 공유 layer의 gradient도 100배 크다고 할 수 있나? 어떻게 맞추나?

<details>
<summary>답</summary>

1. 고르게 찍으면 $\log 10 \approx 2.303$이므로 그 근처여야 한다(§4.1). $-\log q = 15$이면 $q = e^{-15} \approx 3.1 \times 10^{-7}$이다. 평균이 15라는 것은 정답 확률의 log 평균이 −15라는 뜻이다. 정답에 아주 작은 확률을 주며 확신한 채 크게 틀린 예측이 섞여 있다. 출력의 크기나 label이 맞는지 의심할 이유가 된다([4.7장 §7](04-07-training-stability.md#7-진단-순서)).
2. 확률은 0과 1 사이라 다시 logit으로 쓰이면 차이가 1을 넘지 않는다. 정답에 확률 1을 주어도 loss는 $\log(1 + 9/e) \approx 1.461$, 다른 class에 1을 주어도 $\log(e + 9) \approx 2.461$이다(§3.3). 또 앞의 softmax가 saturate하면 그 derivative가 거의 0이라, 확신한 채 틀린 예제의 gradient norm이 0.0001까지 줄었다. 모델은 logit을 내고 `nn.CrossEntropyLoss`에 그대로 넘긴다.
3. MSE의 상수는 평균이라 4에서 14로 옮겨 가고, MAE의 상수는 median이라 4 그대로다. 상수 4에서 56인 예제의 derivative는 MSE가 $2(4 - 56) = -104$, MAE가 $\mathrm{sign}(4 - 56) = -1$이다. MSE에서는 이 예제 하나가 residual 1인 예제의 52배로 예측을 끌어올리고, MAE에서는 다른 예제와 같은 1로만 끈다.
4. 그렇게 말할 수 없다. §5의 실행에서 loss 값은 약 9,850배 차이였지만 공유 weight의 gradient norm은 약 258배 차이였다. 비중을 정하는 것은 gradient의 크기이므로 loss마다 공유 parameter에 대한 gradient norm을 따로 재어 본다. 위치 정답을 이미지 크기로 나누는 것처럼 단위와 범위를 먼저 맞추고, 남은 비중 $\lambda_i$는 hyperparameter로 validation set에서 고른다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 6장 §6.2.1~§6.2.2. cost function을 maximum likelihood에서 유도하고, 출력(linear·sigmoid·softmax)과 cost function의 조합, saturation과 gradient를 이 장보다 자세히 다룬다
- [@Bishop2006] §1.5.5와 §5.2. regression의 loss가 조건부 평균·median·mode를 고르는 것과, 문제 유형마다의 출력의 activation function과 error function의 조합을 보인다
- [@PyTorch2026e] `torch.nn.CrossEntropyLoss`·`BCEWithLogitsLoss`·`HuberLoss`·`SmoothL1Loss`·`GaussianNLLLoss` 문서. 입력 shape와 `reduction`·`ignore_index`·`weight`·`pos_weight`의 식이 있다
- [@Szegedy2016] §7. label-smoothing regularization(LSR)을 정의한 절로, 식과 cross-entropy를 두 항으로 나누는 해석이 있다
- [@Muller2019] label smoothing이 calibration·representation·distillation에 주는 영향을 실험으로 보인다
- [@Google2026g] Machine Learning Crash Course의 class-imbalanced dataset 절. batch에 minority가 모자라는 문제와 downsampling·upweighting을 예로 설명한다
