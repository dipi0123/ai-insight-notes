# 4.5 optimizer와 learning rate

> **수준** L3 · **선수** [4.1 batch·step·epoch: training loop의 단위](04-01-batch-step-epoch.md), [4.3 backpropagation](04-03-backpropagation.md) · **이 장의 질문** SGD·모멘텀·Adam·AdamW는 무엇이 다른가? warmup과 학습률 스케줄은 왜 쓰나?

## 한눈에

- stochastic gradient descent(SGD, 확률적 경사 하강법)는 batch(배치) 하나로 구한 gradient(기울기)로 한 걸음을 간다. 그 gradient는 데이터 전체 gradient의 치우치지 않은 어림이고, 흩어진 정도는 batch 크기 $B$의 제곱근에 반비례한다. 최소점에서도 이 흩어짐은 0이 되지 않아서 learning rate(학습률)를 줄여 가야 한다.
- momentum(모멘텀)은 지난 gradient를 velocity(속도)에 쌓아 그 방향으로 간다. 부호가 계속 같은 방향으로는 걸음이 커지고, 부호가 바뀌며 오가는 방향에서는 velocity가 쌓이지 않아 걸음이 커지지 않는다. condition number(조건수) 100인 2차 함수에서 같은 learning rate로 판정 기준에 닿는 데 gradient descent(경사 하강법)는 336 step, momentum 0.9는 129 step이 걸렸다.
- RMSProp과 Adam은 parameter(파라미터)마다 지난 gradient 제곱을 평균한 값의 제곱근으로 걸음을 나눈다. Adam은 여기에 momentum을 더하고, 0에서 시작한 평균을 bias correction(편향 보정)으로 바로잡는다. 그래서 첫 step의 크기가 gradient의 크기와 상관없이 거의 learning rate와 같다.
- momentum 없는 SGD에서는 loss(손실)에 L2 penalty를 더하는 것과 매 step weight(가중치)를 일정 비율로 줄이는 weight decay(가중치 감쇠)가 같다. Adam에서는 penalty의 gradient까지 나눠지므로 둘이 달라진다. AdamW는 weight decay를 gradient 계산과 떼어 모든 weight를 같은 비율로 줄인다.
- learning rate schedule(학습률 스케줄)은 learning rate를 step에 따라 바꾼다. 줄여 가면 batch 하나의 gradient가 흩어져 생기는 흔들림이 줄고, 처음 몇 step에서 learning rate를 낮게 시작해 올리는 warmup(워밍업)은 큰 batch 학습과 Transformer 학습에서 쓰였다. scheduler는 부르는 횟수를 세므로, schedule의 길이를 부르는 단위와 맞춘다.

## 1. SGD: 일부로 구한 gradient

### 1.1 batch 하나로 한 걸음

[4.1장 §1](04-01-batch-step-epoch.md#1-데이터-전체로-한-걸음은-비싸다)에서 데이터 전체로 gradient를 구하면 한 걸음이 비싸서, 무작위로 뽑은 batch 하나로 gradient를 어림한다고 했다. 이렇게 어림한 gradient로 [3.1장 §3.1](../part03-ml-basics/03-01-model-loss-optimization.md#31-update-rule)의 update rule(갱신 규칙)을 그대로 쓰는 방법이 SGD다.

Goodfellow 등의 알고리즘 8.1은 SGD의 update를 이렇게 적는다. learning rate의 schedule $\epsilon_1, \epsilon_2, \dots$를 받고, 반복마다 training set(학습 세트)에서 batch를 뽑아 평균 gradient $\hat{\mathbf{g}}$를 구한 뒤, $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \epsilon_k\hat{\mathbf{g}}$로 고치고 $k$를 1 늘린다 [@Goodfellow2016]. 이 책의 기호로 쓰면 다음과 같다.

$$\mathbf{g} = \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}), \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta_t\,\mathbf{g}$$

$J$는 batch 하나에서 평균한 loss이고, $\mathbf{g}$는 그 gradient로 $\boldsymbol{\theta}$와 shape가 같다. $\eta_t$는 step $t$의 learning rate다. Goodfellow 등은 learning rate를 $\epsilon$으로 쓰고, 이 책은 $\eta$로 쓴다. learning rate가 step마다 달라도 되도록 $t$를 붙였다. 줄여 가는 까닭은 §1.3에서 본다.

SGD에서 가장 중요한 성질은 update 한 번의 계산 시간이 training example 수에 따라 늘지 않는다는 것이다 [@Goodfellow2016]. 예제가 1만 개든 1억 개든 batch 크기 $B$가 같으면 step 하나의 비용은 같다. 대신 batch 하나로 구한 $\mathbf{g}$는 데이터 전체의 gradient와 다르다. 얼마나 다른지 잰다.

### 1.2 batch gradient는 전체 gradient의 어림이다

Goodfellow 등은 data-generating distribution(데이터 생성 분포)에서 i.i.d.(independent and identically distributed, 독립 동일 분포)로 뽑은 $B$개 예제의 batch에서 평균 gradient를 구하면 gradient의 unbiased(치우치지 않은) 어림이 된다고 쓴다 [@Goodfellow2016]. unbiased는 batch를 여러 번 뽑아 평균하면 참값에 다가간다는 뜻이다. 어림이 흩어진 정도는 [2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)의 standard error(표준 오차)로 잰다. 예제 하나의 값이 standard deviation(표준편차) $\sigma$로 퍼져 있으면 $B$개 평균의 standard error는 $\sigma/\sqrt{B}$다. Goodfellow 등은 예제 100개와 10,000개를 비교해, 계산은 100배 들지만 standard error는 10배만 준다고 쓴다 [@Goodfellow2016]. batch를 키우면 gradient가 더 정확해지지만 그 이득은 선형보다 작다 [@Goodfellow2016].

linear regression(선형 회귀)으로 확인한다. 데이터는 2차원 입력 1만 개이고 정답은 $y = 2x_1 - x_2 + 0.5 + \text{noise}$다. loss는 batch 평균 mean squared error(MSE, 평균 제곱 오차)이고, gradient는 [3.2장 §6](../part03-ml-basics/03-02-build-linear-regression.md#6-답-맞춰-보기-closed-form)의 식 $\frac{2}{B}\tilde{\mathbf{X}}^\top(\tilde{\mathbf{X}}\boldsymbol{\theta} - \mathbf{y})$로 계산한다. 두 점에서 잰다. 하나는 $\boldsymbol{\theta} = \mathbf{0}$이고, 다른 하나는 데이터 전체의 MSE를 최소로 하는 $\boldsymbol{\theta}^*$다. 점마다 batch를 2만 개 뽑고, batch 안의 예제는 데이터에서 복원 추출해 서로 independent(독립)하게 한다.

```python
import torch

torch.manual_seed(0)
m = 10000
X = torch.cat([torch.randn(m, 2), torch.ones(m, 1)], dim=1)      # (m, 3), 마지막 열은 bias 자리
y = X @ torch.tensor([2.0, -1.0, 0.5]) + torch.randn(m)
grad = lambda Xb, yb, th: 2 / Xb.shape[-2] * (Xb.transpose(-1, -2) @ (Xb @ th - yb).unsqueeze(-1)).squeeze(-1)
theta_star = torch.linalg.lstsq(X, y.unsqueeze(1)).solution.squeeze(1)   # MSE를 최소로 하는 θ
g = torch.Generator().manual_seed(0)
for name, th in [("θ = 0", torch.zeros(3)), ("θ = θ*", theta_star)]:
    print(name, f"전체 gradient의 w1 성분 {grad(X, y, th)[0].item():.2e}")
    for B in (1, 8, 64):
        idx = torch.randint(0, m, (20000, B), generator=g)       # batch 2만 개, 예제는 복원 추출
        gb = grad(X[idx], y[idx], th)[:, 0]                       # batch gradient의 w1 성분
        print(f"  B={B:2d}  평균 {gb.mean():.4f}  std {gb.std(correction=0):.4f}")
```

```text
θ = 0 전체 gradient의 w1 성분 -4.00e+00
  B= 1  평균 -3.9631  std 6.5516
  B= 8  평균 -3.9944  std 2.3170
  B=64  평균 -4.0019  std 0.8242
θ = θ* 전체 gradient의 w1 성분 -7.32e-08
  B= 1  평균 -0.0053  std 1.9731
  B= 8  평균 0.0001  std 0.7095
  B=64  평균 0.0006  std 0.2539
```

`idx`는 shape `(20000, B)`라서 `X[idx]`는 `(20000, B, 3)`이고, `grad`는 batch 2만 개의 gradient를 한 번에 계산한다. 출력은 $w_1$ 성분만 보인다. 읽을 것은 셋이다.

- **평균은 전체 gradient와 같다.** $\boldsymbol{\theta} = \mathbf{0}$에서 데이터 전체의 gradient는 $-4.00$이고, batch gradient의 평균은 $B$에 상관없이 $-3.96$~$-4.00$이다. 어느 batch 크기든 치우치지 않았다.
- **흩어짐은 $\sqrt{B}$로 준다.** $B = 1$의 standard deviation 6.5516을 $\sqrt{8} = 2.828$로 나누면 2.3163이고, 8로 나누면 0.8189다. 실행 값 2.3170과 0.8242가 이와 거의 같다. $B$를 64배로 키워도 흩어짐은 8분의 1로 준다. [4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)에서 batch가 작을수록 step loss가 크게 흔들린 까닭이 이것이다.
- **최소점에서도 흩어진다.** $\boldsymbol{\theta}^*$에서 데이터 전체의 gradient는 $-7.32 \times 10^{-8}$로, float32 반올림 수준의 0이다. 그래도 batch gradient의 standard deviation은 $B = 64$에서 0.2539다. 최소점에 서 있어도 batch마다 다른 방향을 가리킨다.

### 1.3 그래서 learning rate를 줄여 간다

마지막 줄이 SGD의 learning rate를 정하는 법을 바꾼다. Goodfellow 등은 실제로는 SGD의 learning rate를 시간에 따라 점점 줄여야 한다고 쓴다 [@Goodfellow2016]. batch를 무작위로 뽑아 생기는 gradient 어림의 noise(잡음)가 minimum에 닿아도 사라지지 않기 때문이다 [@Goodfellow2016]. 데이터 전체를 쓰는 gradient descent는 minimum에서 참 gradient가 0이 되므로 learning rate를 고정해도 된다 [@Goodfellow2016]. 같은 책은 SGD의 수렴을 보장하는 충분조건으로 다음 두 식을 든다 [@Goodfellow2016].

$$\sum_{t=1}^{\infty}\eta_t = \infty, \qquad \sum_{t=1}^{\infty}\eta_t^2 < \infty$$

$\eta_t$는 $t$번째 step의 learning rate다. 첫 식은 걸음을 모두 더하면 어디든 닿을 만큼 길어야 한다는 것이고, 둘째 식은 걸음이 결국 충분히 빨리 작아져야 한다는 것이다. learning rate를 줄여 가는 실제 방법과 그 효과는 §5에서 본다.

batch가 아주 작으면 learning rate를 키우기도 어렵다. Goodfellow 등은 batch 크기 1처럼 작은 batch로 학습하면 gradient 어림의 variance(분산)가 커서 안정을 위해 작은 learning rate가 필요할 수 있고, 그만큼 step이 많아져 총 실행 시간이 매우 길어질 수 있다고 쓴다 [@Goodfellow2016]. batch 크기와 learning rate를 함께 바꾸는 규칙은 §6.3에서 본다.

> **핵심** batch 하나로 구한 gradient는 전체 gradient의 치우치지 않은 어림이고, 흩어짐은 $1/\sqrt{B}$로 준다. 최소점에서도 이 흩어짐이 남아서 SGD는 learning rate를 줄여 가야 바닥에 머문다.

## 2. momentum

### 2.1 좁은 골짜기에서 gradient descent가 느린 까닭

[3.2장 「바꿔 보기」 3](../part03-ml-basics/03-02-build-linear-regression.md#바꿔-보기)에서 Hessian(헤세 행렬)의 condition number가 크면 gradient descent가 느려지는 것을 보았다. learning rate는 가장 가파른 방향에서 발산하지 않도록 $2/\lambda_{\max}$보다 작아야 하는데, 그 learning rate는 완만한 방향에서는 너무 작다. Goodfellow 등은 poorly conditioned 2차 함수의 모양이 길고 좁은 골짜기 같아서, gradient step이 좁은 축을 따라 왔다 갔다 하며 시간을 버린다고 설명한다 [@Goodfellow2016].

이 장은 두 축으로 단순하게 만든 2차 함수에서 본다.

$$J(\boldsymbol{\theta}) = \frac{1}{2}\big(\theta_1^2 + 100\,\theta_2^2\big)$$

Hessian은 대각 원소가 1과 100인 대각 matrix(행렬)이고, eigenvalue(고윳값)가 1과 100이라 condition number가 100이다. 최소점은 $(0, 0)$이고, 발산 경계는 $2/\lambda_{\max} = 0.02$다. 경계의 0.95배인 $\eta = 0.019$로 gradient descent를 하면, 3.2장의 $(1 - \eta\lambda)$ 배율이 방향마다 다르다. 가파른 $\theta_2$ 방향은 step마다 $1 - 0.019 \times 100 = -0.9$배라 부호를 바꾸며 오가고, 완만한 $\theta_1$ 방향은 $1 - 0.019 = 0.981$배라 천천히 다가간다. 시작점 $(-8, 1)$에서 $J$가 처음 값의 $10^{-6}$배 아래로 내려갈 때까지 336 step이 걸렸다. 이 판정 기준과 시작점은 이 장의 실험에서 정한 것이다. 336 step은 거의 $\theta_1$ 방향의 0.981배가 정한다. $J$의 처음 값 82 가운데 $\theta_1$ 몫은 $\frac{1}{2} \times 8^2 = 32$이고 step마다 $0.981^2$배로 준다. $32 \times 0.981^{2t} = 82 \times 10^{-6}$을 풀면 $t \approx 335.6$, 곧 336이다. $\theta_2$ 몫은 step마다 $0.9^2 = 0.81$배로 훨씬 빨리 사라진다.

### 2.2 velocity를 쌓는다

momentum은 이 문제를 겨냥한 방법이다. Goodfellow 등은 momentum(Polyak 1964)을 curvature(곡률)가 큰 곳, 작지만 일정한 gradient, noisy gradient에서 학습을 가속하려는 방법으로 소개한다 [@Goodfellow2016]. momentum은 지난 gradient를 오래된 것일수록 지수적으로 작은 비중으로 평균한 값을 쌓고, 그 방향으로 계속 움직인다 [@Goodfellow2016]. 같은 책은 momentum이 주로 풀려는 문제로 Hessian의 poor conditioning과 stochastic gradient의 variance 둘을 든다 [@Goodfellow2016].

update는 velocity $\mathbf{v}$를 두고 두 줄로 쓴다 [@Goodfellow2016].

$$\mathbf{v} \leftarrow \alpha\mathbf{v} - \eta\,\mathbf{g}, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{v}$$

$\mathbf{v}$는 $\boldsymbol{\theta}$와 shape가 같고 0에서 시작한다. $\mathbf{g}$는 batch gradient, $\eta$는 learning rate다. hyperparameter(하이퍼파라미터) $\alpha \in [0, 1)$는 지난 gradient의 기여가 얼마나 빨리 지수적으로 줄어드는지 정한다 [@Goodfellow2016]. $\alpha = 0$이면 §1의 SGD와 같다. Goodfellow 등은 learning rate를 $\epsilon$으로 쓰고, 알고리즘 8.2도 같은 두 줄이다 [@Goodfellow2016].

두 줄을 몇 step 풀어 보면 하는 일이 보인다. $\mathbf{v}$가 0에서 시작하면 $t$번째 step의 velocity는 지난 gradient에 $\alpha$의 거듭제곱을 곱해 더한 것이다.

$$\mathbf{v}_t = -\eta\big(\mathbf{g}_t + \alpha\,\mathbf{g}_{t-1} + \alpha^2\,\mathbf{g}_{t-2} + \cdots + \alpha^{t-1}\mathbf{g}_1\big)$$

어느 방향에서 gradient의 부호가 계속 같으면 이 합의 항들이 같은 쪽으로 더해져 걸음이 커진다. 부호가 step마다 바뀌면 항들이 서로 상쇄되어 velocity가 쌓이지 않으므로 걸음이 커지지 않는다. 오가는 것이 더 빨리 잦아든다는 뜻은 아니다(§2.3). Sutskever 등은 이 momentum을 classical momentum이라 부르고, classical momentum이 반복에 걸쳐 objective function(목적 함수)이 꾸준히 줄어드는 방향으로 velocity를 쌓으며 그런 방향은 반복마다 유지되어 증폭된다고 설명한다 [@Sutskever2013]. 2차 함수에서는 부호가 바뀌며 오가는 쪽이 가파른 $\theta_2$, 꾸준히 같은 쪽이 완만한 $\theta_1$이다.

얼마나 커지는지도 계산된다. Goodfellow 등에 따르면 늘 같은 gradient $\mathbf{g}$를 보는 momentum은 $-\mathbf{g}$ 방향으로 가속하다 종단 속도에 이르고, 그때 한 step의 크기는 $\eta\lVert\mathbf{g}\rVert/(1 - \alpha)$다 [@Goodfellow2016]. 그래서 momentum hyperparameter를 $1/(1 - \alpha)$로 생각하면 도움이 되고, $\alpha = 0.9$는 최대 속도를 gradient descent의 10배로 만든다 [@Goodfellow2016]. $\alpha$가 0.5, 0.9, 0.99이면 $1/(1 - \alpha)$는 2, 10, 100이다.

Sutskever 등은 Polyak(1964)의 결과를 이렇게 전한다. classical momentum은 local minimum(지역 최솟값)으로의 수렴을 크게 빠르게 해서, momentum 계수를 알맞게 두면 steepest descent(이 장의 gradient descent)보다 $\sqrt{R}$배 적은 반복으로 같은 수준까지 오차를 줄인다 [@Sutskever2013]. $R$은 minimum에서 curvature의 condition number다 [@Sutskever2013].

### 2.3 2차 함수에서 보기

§2.1의 2차 함수에서 learning rate를 0.019로 두고 momentum 계수만 바꾼다. PyTorch의 `torch.optim.SGD`는 `momentum` 인자로 momentum을 켠다 [@PyTorch2026d].

```python
import torch

lam = torch.tensor([1.0, 100.0])                          # Hessian의 eigenvalue, condition number 100
J = lambda th: 0.5 * (lam * th ** 2).sum()

def steps_to_converge(**kw):                              # J가 처음의 10⁻⁶배 아래로 내려간 step
    th = torch.tensor([-8.0, 1.0], requires_grad=True)
    opt = torch.optim.SGD([th], lr=0.019, **kw)           # 경계 2/100 = 0.02의 0.95배
    J0 = J(th).item()
    for t in range(1, 2001):
        opt.zero_grad()
        J(th).backward()
        opt.step()
        if J(th).item() < 1e-6 * J0:
            return t
    return f">2000, 끝 J = {J(th).item():.3g}"

for kw in [{}, {"momentum": 0.5}, {"momentum": 0.9}, {"momentum": 0.99}, {"momentum": 0.9, "nesterov": True}]:
    print(kw, steps_to_converge(**kw))
```

```text
{} 336
{'momentum': 0.5} 161
{'momentum': 0.9} 129
{'momentum': 0.99} 921
{'momentum': 0.9, 'nesterov': True} >2000, 끝 J = nan
```

momentum이 없으면 336 step, 0.5면 161 step, 0.9면 129 step이었다. 같은 learning rate에서 momentum 0.9가 2.6배쯤 빨랐다. §2.2의 $\sqrt{R} = 10$배는 momentum 계수를 알맞게 둔 경우의 결과이고, 여기서는 learning rate를 gradient descent의 값 그대로 두고 계수만 바꿨다. 0.99는 921 step으로 오히려 느렸다. velocity가 너무 오래 남아서 최소점을 지나친 뒤에도 한참 같은 방향으로 가기 때문이다. momentum 계수는 클수록 좋은 값이 아니다.

![condition number 100인 2차 함수에서 gradient descent, momentum 0.9, Adam이 지나간 처음 150 step의 궤적](../figures/04-05-quadratic-paths.svg)

그림: $J(\boldsymbol{\theta}) = \frac{1}{2}(\theta_1^2 + 100\theta_2^2)$의 등고선 위에 $(-8, 1)$에서 시작한 처음 150 step을 그렸다. 두 축의 눈금 간격이 다르다. 위는 gradient descent, 가운데는 momentum 0.9(learning rate는 둘 다 0.019), 아래는 §3.5의 Adam(learning rate 0.1)이다.

그림 위의 gradient descent는 $\theta_2$ 방향으로 부호를 바꾸며 오가는 동안 $\theta_1$ 방향으로 조금씩만 가서, 150 step 뒤에도 $\theta_1$이 약 $-0.45$다. 가운데의 momentum은 $\theta_2$ 방향으로 gradient descent보다 오래 오간다. step 20에서 $|\theta_2|$는 gradient descent가 0.12, momentum이 0.35였다. momentum에서 $\theta_2$는 두 step마다 $-0.9$배가 되어(다음 문단에서 계산한다), step당 평균 배율 $\sqrt{0.9} \approx 0.949$가 gradient descent의 0.9보다 1에 가깝기 때문이다. 그래도 $\theta_1$ 방향의 velocity가 쌓이면서 골짜기를 따라 빠르게 내려간다. 최소점을 지나 $\theta_1 \approx 2.3$까지 갔다가 되돌아오고, 150 step 뒤에는 최소점에서 0.003 안에 있다. Goodfellow 등의 그림 8.5도 같은 모양의 골짜기에서 momentum이 골짜기를 길이 방향으로 지난다고 설명한다 [@Goodfellow2016].

$\theta_2$ 성분의 두 줄에 숫자를 넣으면 이 배율이 나온다. $\theta_2$ 방향의 gradient는 $100\theta_2$라 $\eta\lambda = 0.019 \times 100 = 1.9$다. classical momentum은 $v \leftarrow 0.9v - 1.9\theta_2$, $\theta_2 \leftarrow \theta_2 + v$이고, $v_t = \theta_{2,t} - \theta_{2,t-1}$이므로 다음이 된다.

$$
\theta_{2,t+1} = \theta_{2,t} + 0.9(\theta_{2,t} - \theta_{2,t-1}) - 1.9\theta_{2,t} = -0.9\,\theta_{2,t-1}
$$

그래서 $\theta_2$는 1, −0.9, −0.9, 0.81, 0.81, −0.729로 $-0.9$배와 그대로를 번갈아 하고, step당 평균 배율은 $\sqrt{0.9} \approx 0.949$다.

**Nesterov momentum.** 위 코드 출력의 마지막 줄은 Nesterov momentum이다. Goodfellow 등에 따르면 Nesterov momentum은 Sutskever 등(2013)이 도입한 것으로, gradient를 현재 velocity를 적용한 뒤의 점 $\boldsymbol{\theta} + \alpha\mathbf{v}$에서 계산한다는 점만 classical momentum과 다르다 [@Goodfellow2016]. Sutskever 등도 Nesterov's accelerated gradient의 update를 velocity update만 classical momentum과 다른 꼴로 다시 쓴다 [@Sutskever2013]. excess error는 지금의 cost가 가능한 가장 작은 cost보다 큰 정도, 곧 $J(\boldsymbol{\theta}) - \min_{\boldsymbol{\theta}} J(\boldsymbol{\theta})$다 [@Goodfellow2016]. convex(볼록) 함수에서 데이터 전체로 구한 gradient(full batch)를 쓰면 Nesterov momentum이 $t$ step 뒤의 excess error를 $1/t$에 비례하는 속도($O(1/t)$)에서 $1/t^2$에 비례하는 속도($O(1/t^2)$)로 줄이지만, batch 하나로 구한 stochastic gradient에서는 수렴률을 개선하지 않는다 [@Goodfellow2016].

이 실행에서는 $J$가 `nan`이 되었다. 같은 learning rate와 계수에서 $\theta_2$가 1, −2.61, 5.27, −11.1, 23.3으로 step마다 약 −2.1배가 되어 step 10에 약 2,000이 되었다. $J$는 $\theta_2$의 제곱을 따라 커져서 10 step 만에 처음 값의 $10^6$배를 넘었다. 앞으로 간 점의 gradient를 쓰면 가파른 $\theta_2$ 방향에서 이 learning rate가 너무 크다.

왜 −2.1배인지는 classical momentum처럼 $\theta_2$ 성분에 숫자를 넣으면 보인다. Nesterov는 gradient를 $\theta_2 + 0.9v$에서 구하므로 $v_{t+1} = 0.9v_t - 1.9(\theta_{2,t} + 0.9v_t)$이고, 같은 방법으로 다음이 된다.

$$
\theta_{2,t+1} = (1 - 1.9)\big(\theta_{2,t} + 0.9(\theta_{2,t} - \theta_{2,t-1})\big) = -1.71\,\theta_{2,t} + 0.81\,\theta_{2,t-1}
$$

이 식은 $v$가 0에서 시작하는 Goodfellow 등의 꼴로 세웠으므로, 손으로 돌리면 $\theta_2$가 1, −0.9, 2.35, −4.75로 실행의 값과 다르다. PyTorch의 `nesterov=True`는 식의 꼴이 달라 첫 step부터 값이 다르지만, step 2부터는 같은 식을 따른다. 이웃한 두 값의 비가 일정한 값 $x$에 다가간다면 $x^2 = -1.71x + 0.81$이어야 하고, 절댓값이 큰 근은 다음과 같다.

$$
x = (-1.71 - \sqrt{1.71^2 + 4 \times 0.81})/2 \approx -2.096
$$

위 실행의 비 −2.61, −2.02, −2.11, −2.10이 이 값에 다가간다. 같은 이름의 계수라도 발산하지 않는 learning rate의 범위가 다르다.

### 2.4 PyTorch의 momentum과 직접 구현

PyTorch의 `torch.optim.SGD`는 momentum을 Goodfellow 등과 다른 꼴로 쓴다.

> **표준과 관례** PyTorch 문서에 따르면 `torch.optim.SGD`의 momentum은 $\mathbf{v}_{t+1} = \mu\mathbf{v}_t + \mathbf{g}_{t+1}$, $\mathbf{p}_{t+1} = \mathbf{p}_t - \text{lr}\cdot\mathbf{v}_{t+1}$로 update해서, $\mathbf{v}_{t+1} = \mu\mathbf{v}_t + \text{lr}\cdot\mathbf{g}_{t+1}$, $\mathbf{p}_{t+1} = \mathbf{p}_t - \mathbf{v}_{t+1}$을 쓰는 Sutskever 등이나 다른 프레임워크와 미묘하게 다르다 [@PyTorch2026d]. $\mu$는 momentum 계수, $\mathbf{p}$는 parameter다. 또 momentum buffer의 처음 값은 첫 step의 gradient로, 0으로 초기화하는 다른 프레임워크와 다르다 [@PyTorch2026d]. learning rate가 바뀌지 않으면 PyTorch의 buffer는 Goodfellow 등의 velocity를 $-\eta$로 나눈 것과 같아서 궤적이 같다. Goodfellow 등의 꼴에서 0에서 시작한 velocity는 첫 step에 $-\eta\mathbf{g}_1$이 되고, PyTorch의 buffer는 $\mathbf{g}_1$에서 시작하기 때문이다. learning rate가 step마다 바뀌면 둘이 갈린다. Goodfellow 등의 꼴은 지난 gradient를 그때의 $\eta$로 곱해 velocity에 쌓아 두지만, PyTorch의 꼴은 쌓인 buffer 전체에 지금의 lr을 곱한다.

momentum SGD를 tensor(텐서) 연산으로 짜서 `torch.optim.SGD`와 대조한다. loss는 convex가 아닌 작은 함수이고, 직접 짠 쪽은 gradient도 손으로 쓴 식으로 구한다.

```python
import torch

torch.manual_seed(0)
A, p0 = torch.randn(5, 3), torch.randn(3)
loss = lambda p: (torch.sin(A @ p) ** 2).sum()            # convex가 아닌 loss
grad = lambda p: A.T @ torch.sin(2 * (A @ p))             # 위 loss의 gradient를 손으로 쓴 것
p = p0.clone().requires_grad_()
opt = torch.optim.SGD([p], lr=0.1, momentum=0.9)
q, v, eta, alpha, diff = p0.clone(), torch.zeros(3), 0.1, 0.9, 0.0
for t in range(20):
    opt.zero_grad()
    loss(p).backward()
    opt.step()                                            # PyTorch의 momentum SGD
    v = alpha * v - eta * grad(q)                         # 직접 짠 것: v ← αv − ηg
    q = q + v                                             # θ ← θ + v
    diff = max(diff, (p.detach() - q).abs().max().item())
print(round(loss(p0).item(), 4), round(loss(q).item(), 4), diff)
```

```text
1.568 0.0266 1.341104507446289e-07
```

$\sin^2 u$의 derivative(도함수)는 $2\sin u\cos u = \sin 2u$이므로, loss $\sum_i \sin^2(\mathbf{a}_i^\top\mathbf{p})$의 gradient는 $\mathbf{A}^\top\sin(2\mathbf{A}\mathbf{p})$다. $\mathbf{a}_i^\top$는 $\mathbf{A}$의 $i$번째 행이다. loss는 1.568에서 20 step 뒤 0.0266으로 줄었고, 그동안 두 구현의 parameter는 최대 $1.3 \times 10^{-7}$만큼 달랐다. float32의 반올림 수준이다. PyTorch의 buffer는 첫 gradient에서 시작하고 직접 짠 velocity는 0에서 시작했지만, 위의 상자대로 궤적은 같다.

> **핵심** momentum은 지난 gradient를 $\alpha$의 거듭제곱으로 줄여 가며 더한 velocity로 간다. 부호가 계속 같은 방향으로는 최대 $1/(1 - \alpha)$배까지 걸음이 커지고, 오가는 방향에서는 velocity가 쌓이지 않는다. 계수가 너무 크면 지나쳐서 오히려 느려진다.

## 3. parameter마다 다른 걸음: RMSProp과 Adam

§2의 2차 함수에서 문제는 두 방향에 같은 learning rate를 쓴다는 것이었다. Goodfellow 등은 cost가 parameter 공간의 어떤 방향에는 민감하고 어떤 방향에는 둔감하며 그 방향이 어느 정도 축에 정렬되어 있다면, parameter마다 따로 learning rate를 두고 학습 중에 자동으로 맞추는 것이 이치에 맞다고 쓴다 [@Goodfellow2016]. §2의 2차 함수는 가파른 방향과 완만한 방향이 정확히 두 축이다.

### 3.1 AdaGrad: 지난 gradient 제곱을 모두 더한다

AdaGrad는 모든 parameter의 learning rate를 그 parameter의 지난 gradient 제곱 합의 제곱근에 반비례하게 조정한다 [@Goodfellow2016]. partial derivative(편미분)가 큰 parameter는 learning rate가 빨리 줄고 작은 parameter는 덜 줄어, 완만한 방향으로 더 많이 나아간다 [@Goodfellow2016]. Goodfellow 등의 알고리즘 8.4로 쓰면 다음과 같다 [@Goodfellow2016].

$$\mathbf{r} \leftarrow \mathbf{r} + \mathbf{g}\odot\mathbf{g}, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \frac{\eta}{\delta + \sqrt{\mathbf{r}}}\odot\mathbf{g}$$

$\mathbf{r}$은 0에서 시작해 gradient 제곱을 원소마다 쌓는 vector(벡터)이고, $\odot$은 원소마다의 곱이다. 나눗셈과 제곱근도 원소마다 한다. $\delta$는 0으로 나누지 않게 하는 작은 상수로, Goodfellow 등은 $10^{-7}$ 정도를 든다 [@Goodfellow2016]. $\eta/(\delta + \sqrt{r_j})$가 parameter $j$의 실제 learning rate다.

AdaGrad를 제안한 Duchi 등은 이 방법이 자주 나오는 feature(특징)에는 아주 낮은 learning rate를, 드문 feature에는 높은 learning rate를 준다고 설명한다 [@Duchi2011]. 드물지만 예측에 쓸모가 큰 feature를 찾기 쉽게 하려는 것이다 [@Duchi2011].

약점은 처음부터 모두 더한다는 데 있다. Goodfellow 등은 deep neural network(심층 신경망) 학습에서 학습 처음부터 gradient 제곱을 누적하는 탓에 실제 learning rate가 너무 이르게, 너무 많이 줄 수 있다고 쓰고, AdaGrad는 일부 deep learning(딥러닝) 모델에서만 잘 된다고 적는다 [@Goodfellow2016].

### 3.2 RMSProp: 오래된 gradient를 잊는다

RMSProp은 AdaGrad의 gradient 누적을 지수적으로 가중한 평균으로 바꿔 convex가 아닌 문제에서 더 잘 되게 한 것이다 [@Goodfellow2016]. AdaGrad는 gradient 제곱의 이력 전체로 learning rate를 줄여 국소적으로 convex한 그릇 모양 영역에 닿기 전에 learning rate를 너무 작게 만들 수 있다 [@Goodfellow2016]. RMSProp은 먼 과거의 이력을 지수적으로 줄여 버리므로, 그런 영역을 찾은 뒤 빨리 수렴할 수 있다 [@Goodfellow2016]. Goodfellow 등의 알고리즘 8.5는 decay rate $\rho$로 다음을 한다 [@Goodfellow2016].

$$\mathbf{r} \leftarrow \rho\,\mathbf{r} + (1 - \rho)\,\mathbf{g}\odot\mathbf{g}, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \frac{\eta}{\sqrt{\delta + \mathbf{r}}}\odot\mathbf{g}$$

$\delta$는 보통 $10^{-6}$이다 [@Goodfellow2016]. $\mathbf{r}$의 update 꼴이 exponential moving average(지수 이동 평균)다. [4.1장 §6.1](04-01-batch-step-epoch.md#61-진행률)의 moving average(이동 평균)는 직전 몇 개를 같은 비중으로 평균했다. exponential moving average는 지난 값 모두를 쓰되 오래된 값일수록 비중을 지수적으로 줄인다. Kingma·Ba는 $\mathbf{r}$에 해당하는 exponential moving average를 지난 모든 step의 gradient로 이렇게 풀어 쓴다 [@Kingma2015].

$$\mathbf{r}_t = (1 - \rho)\sum_{i=1}^{t}\rho^{\,t-i}\,\mathbf{g}_i\odot\mathbf{g}_i$$

$\mathbf{r}$은 0에서 시작하고, $\mathbf{g}_i$는 $i$번째 step의 gradient다. $i$번째 gradient의 비중은 $(1 - \rho)\rho^{\,t-i}$이고, 한 step 오래될 때마다 $\rho$배가 된다. AdaGrad와 비교해 RMSProp은 평균하는 길이를 정하는 hyperparameter $\rho$가 새로 생긴다 [@Goodfellow2016]. RMSProp은 경험적으로 효과적이고 실용적인 deep neural network optimization(최적화) 방법으로 쓰인다 [@Goodfellow2016]. PyTorch의 `torch.optim.RMSprop`은 $\rho$를 `alpha`라 부르고 기본값이 0.99이며, learning rate 기본값은 0.01이다 [@PyTorch2026f].

### 3.3 Adam: momentum과 RMSProp을 합친다

Adam이라는 이름은 adaptive moments에서 왔다 [@Goodfellow2016]. Kingma·Ba는 Adam이 gradient의 1차·2차 moment(적률) 어림으로 parameter마다 다른 adaptive learning rate를 계산한다고 쓰고, 이름은 adaptive moment estimation에서 왔다고 밝힌다 [@Kingma2015]. 저자들은 sparse gradient(희소 gradient, 대부분의 원소가 대부분의 step에서 0인 gradient로, §3.1의 드문 feature에 붙은 weight의 gradient가 그렇다)에서 잘 되는 AdaGrad와 on-line(데이터가 차례로 들어오는)·non-stationary(objective가 학습 중에 바뀌는) 설정에서 잘 되는 RMSProp의 장점을 합치도록 Adam을 설계했다 [@Kingma2015]. Goodfellow 등은 Adam을 RMSProp과 momentum을 결합한 변형으로 보는 것이 가장 낫다고 하고, momentum은 gradient의 1차 moment 어림으로 직접 들어간다고 쓴다 [@Goodfellow2016].

Goodfellow 등의 알고리즘 8.7은 1차·2차 moment 변수 $\mathbf{s} = \mathbf{0}$, $\mathbf{r} = \mathbf{0}$, time step $t = 0$에서 시작해 반복마다 다음을 한다 [@Goodfellow2016]. 먼저 $t$를 1 늘리고 두 moment를 exponential moving average로 고친다.

$$\mathbf{s} \leftarrow \rho_1\mathbf{s} + (1 - \rho_1)\,\mathbf{g}, \qquad \mathbf{r} \leftarrow \rho_2\mathbf{r} + (1 - \rho_2)\,\mathbf{g}\odot\mathbf{g}$$

그다음 0에서 시작한 탓을 바로잡고(§3.4) parameter를 고친다.

$$\hat{\mathbf{s}} = \frac{\mathbf{s}}{1 - \rho_1^{\,t}}, \qquad \hat{\mathbf{r}} = \frac{\mathbf{r}}{1 - \rho_2^{\,t}}, \qquad \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,\frac{\hat{\mathbf{s}}}{\sqrt{\hat{\mathbf{r}}} + \delta}$$

$\mathbf{s}$는 gradient의 exponential moving average로 momentum 역할을 하고, $\mathbf{r}$은 gradient 제곱의 exponential moving average로 RMSProp의 $\mathbf{r}$과 같다. $\rho_1, \rho_2 \in [0, 1)$은 두 moment 어림의 지수 감소율이고, $\delta$는 수치 안정용 상수, $\eta$는 learning rate(Goodfellow 등의 step size $\epsilon$)다. 연산은 모두 원소마다 한다. 제안 기본값은 $\eta = 0.001$, $\rho_1 = 0.9$, $\rho_2 = 0.999$, $\delta = 10^{-8}$이다 [@Goodfellow2016]. Kingma·Ba의 알고리즘 1도 같은 계산이고, 시험한 문제들에 좋은 기본 설정으로 같은 네 값을 제시한다 [@Kingma2015]. 문헌과 코드는 같은 것을 다른 기호로 쓴다.

| 이 책(Goodfellow 등) | Kingma·Ba | PyTorch `torch.optim.Adam` |
|---|---|---|
| learning rate $\eta$(Goodfellow 등은 $\epsilon$) | $\alpha$ | `lr` |
| $\rho_1$, $\rho_2$ | $\beta_1$, $\beta_2$ | `betas` |
| 1차 moment $\mathbf{s}$ | $m$ | `exp_avg` |
| 2차 moment $\mathbf{r}$ | $v$ | `exp_avg_sq` |
| $\delta$ | $\epsilon$ | `eps` |

PyTorch 2.11의 `torch.optim.Adam`은 기본값도 같은 네 값이고, update를 $\boldsymbol{\theta}_t \leftarrow \boldsymbol{\theta}_{t-1} - \gamma\,\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$로 적는다($\gamma$가 lr) [@PyTorch2026f]. 구현은 parameter마다 상태 `step`, `exp_avg`(gradient의 exponential moving average), `exp_avg_sq`(gradient 제곱의 exponential moving average)를 두고, 두 평균을 parameter와 같은 shape의 0으로 처음 만든다 [@PyTorch2026f].

### 3.4 bias correction과 첫 step

$\mathbf{s}$와 $\mathbf{r}$을 0에서 시작하면 처음 몇 step의 어림이 0 쪽으로 치우친다. Kingma·Ba는 exponential moving average를 0 vector로 초기화하므로 moment 어림이 0 쪽으로 치우치고, 특히 초기 step에서, 그리고 $\beta$(이 책의 $\rho$)가 1에 가까울 때 그렇다고 쓴다 [@Kingma2015]. 2차 moment에 expectation(기댓값)을 취하면 $\mathbb{E}[\mathbf{r}_t] = \mathbb{E}[\mathbf{g}_t\odot\mathbf{g}_t](1 - \rho_2^{\,t}) + \zeta$이고, 참 2차 moment가 시간에 따라 변하지 않으면 $\zeta = 0$이다 [@Kingma2015]. $(1 - \rho_2^{\,t})$는 exponential moving average를 0으로 초기화한 탓에 생긴 항이므로 알고리즘이 이 항으로 나눠 치우침을 보정한다 [@Kingma2015]. 1차 moment의 유도도 같다 [@Kingma2015].

보정 인자의 크기를 기본값으로 계산하면 다음과 같다.

| step $t$ | $1 - 0.9^t$ | $1 - 0.999^t$ |
|---|---|---|
| 1 | 0.1 | 0.001 |
| 10 | 0.6513 | 0.0100 |
| 100 | 1.0000 | 0.0952 |
| 1000 | 1.0000 | 0.6323 |

$\rho_1 = 0.9$의 보정은 수십 step이면 거의 1이 되지만, $\rho_2 = 0.999$의 보정은 1000 step에도 0.63이다. 보정 없이 쓰면 $\mathbf{r}$이 오래 작게 어림된다.

**첫 step 손 계산.** $t = 1$에서 $\mathbf{s}_1 = 0.1\,\mathbf{g}_1$, $\mathbf{r}_1 = 0.001\,\mathbf{g}_1\odot\mathbf{g}_1$이다. 보정하면 $\hat{\mathbf{s}}_1 = \mathbf{g}_1$, $\hat{\mathbf{r}}_1 = \mathbf{g}_1\odot\mathbf{g}_1$이 되어, 원소 하나의 update는 다음과 같다.

$$\Delta\theta = -\eta\,\frac{g}{|g| + \delta}$$

$\delta$를 무시하면 $-\eta$에 $g$의 부호를 곱한 것이다. gradient가 0.001이든 1000이든 첫 step의 크기는 거의 $\eta$다. 보정하지 않으면 $|\Delta\theta| = \eta \cdot 0.1|g| / \sqrt{0.001\,g^2} = 3.16\,\eta$로, 첫 step이 learning rate의 세 배를 넘는다. Kingma·Ba도 sparse gradient처럼 2차 moment를 믿을 만하게 어림하려면 많은 gradient를 평균해야 하는 경우에, 초기화로 생긴 치우침을 보정하지 않으면 초기 step이 훨씬 커진다고 쓴다 [@Kingma2015].

```python
import torch

p = torch.zeros(3, requires_grad=True)
opt = torch.optim.Adam([p], lr=0.001)
(p * torch.tensor([1e-3, 1.0, 1e3])).sum().backward()    # gradient가 1e-3, 1, 1e3인 세 원소
opt.step()
print(p.detach().numpy())
print(opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])
```

```text
[-0.00099999 -0.001      -0.001     ]
tensor([1.0000e-04, 1.0000e-01, 1.0000e+02]) tensor([1.0000e-09, 1.0000e-03, 1.0000e+03])
```

gradient가 백만 배씩 다른 세 원소가 모두 약 0.001만큼 움직였다. gradient가 0.001인 원소는 $0.001 \times 0.001/(0.001 + 10^{-8}) = 0.00099999$로, $\delta$ 때문에 조금 덜 움직였다. 상태 `exp_avg`는 $0.1\,g$, `exp_avg_sq`는 $0.001\,g^2$로, 보정하기 전의 $\mathbf{s}_1$과 $\mathbf{r}_1$이다. PyTorch는 보정 전의 값을 상태로 두고 update할 때 보정한다.

이 성질은 첫 step에만 있지 않다. Kingma·Ba는 $\epsilon = 0$이라 하면 effective step이 $\alpha\hat{\mathbf{m}}_t/\sqrt{\hat{\mathbf{v}}_t}$이고, 흔한 경우 한 step의 크기가 대략 step size $\alpha$로 묶인다고 쓴다 [@Kingma2015]. 저자들은 이를 현재 parameter 주위의 trust region, 곧 그 밖으로는 지금의 gradient 어림이 충분한 정보를 주지 못하는 범위로 해석한다 [@Kingma2015]. 또 gradient를 $c$배 하면 $\hat{\mathbf{m}}_t$는 $c$배, $\hat{\mathbf{v}}_t$는 $c^2$배가 되어 상쇄되므로, effective step은 gradient의 크기 배율에 불변이다 [@Kingma2015]. learning rate가 parameter가 한 step에 움직이는 거리의 상한을 거의 직접 정하는 셈이다. 실제 걸음은 §3.5에서 보듯 그보다 훨씬 작을 수 있다. 그래도 Goodfellow 등은 Adam이 hyperparameter 선택에 꽤 robust하다고 여겨지지만 learning rate는 제안된 기본값에서 바꿔야 할 때가 있다고 쓴다 [@Goodfellow2016].

Goodfellow 등은 RMSProp도 2차 moment를 어림하지만 보정 인자가 없어서, Adam과 달리 그 어림이 학습 초기에 크게 치우칠 수 있다고 덧붙인다 [@Goodfellow2016].

### 3.5 직접 구현과 3.2장의 1000배 feature

Adam을 tensor 연산으로 짜서 `torch.optim.Adam`과 대조한다. loss와 시작점은 §2.4의 블록과 같다.

```python
import torch

torch.manual_seed(0)
A, p0 = torch.randn(5, 3), torch.randn(3)
loss = lambda p: (torch.sin(A @ p) ** 2).sum()            # 앞 블록과 같은 loss
grad = lambda p: A.T @ torch.sin(2 * (A @ p))
p = p0.clone().requires_grad_()
opt = torch.optim.Adam([p], lr=0.01)                      # betas=(0.9, 0.999), eps=1e-8
q, s, r, diff = p0.clone(), torch.zeros(3), torch.zeros(3), 0.0
eta, rho1, rho2, delta = 0.01, 0.9, 0.999, 1e-8
for t in range(1, 21):
    opt.zero_grad()
    loss(p).backward()
    opt.step()                                            # PyTorch의 Adam
    g = grad(q)
    s = rho1 * s + (1 - rho1) * g                         # 1차 moment
    r = rho2 * r + (1 - rho2) * g * g                     # 2차 moment
    q = q - eta * (s / (1 - rho1 ** t)) / ((r / (1 - rho2 ** t)).sqrt() + delta)   # bias correction
    diff = max(diff, (p.detach() - q).abs().max().item())
print(round(loss(q).item(), 4), diff, (opt.state[p]["exp_avg"] - s).abs().max().item())
```

```text
0.716 2.9802322387695312e-08 3.5762786865234375e-07
```

20 step 동안 두 구현의 parameter는 최대 $3.0 \times 10^{-8}$, 1차 moment는 $3.6 \times 10^{-7}$만큼 달랐다. 둘 다 float32의 반올림 수준이다. momentum SGD는 parameter마다 buffer 하나를, Adam은 `exp_avg`와 `exp_avg_sq` 둘을 더 저장한다. [2.6장 §1.1](../part02-math-and-tools/02-06-dev-environment.md#11-메모리-학습에-필요한-것이-다-들어가나)의 표에서 Adam의 optimizer(옵티마이저) 상태를 parameter당 8바이트로 센 까닭이 이 두 tensor다. 실제 메모리는 [4.8장 §3.1](04-08-gpu-memory.md#31-weightgradientadam-상태)에서 잰다.

이제 parameter마다 다른 걸음이 무엇을 푸는지 본다. [3.2장 「바꿔 보기」 3](../part03-ml-basics/03-02-build-linear-regression.md#바꿔-보기)에서 feature를 1000배 하자 condition number가 약 $6.7 \times 10^6$이 되어, 발산 경계의 0.9배로 1000번을 돌려도 $b$가 거의 움직이지 않았다. 같은 데이터에 Adam을 쓴다.

```python
import numpy as np
import torch

rng = np.random.default_rng(0)                            # 3.2장의 seed 0 데이터
X = rng.uniform(0.0, 2.0, size=(100, 1))
y = X[:, 0] * 3 + 2 + rng.normal(0.0, 0.5, size=100)
Xt = np.hstack([X * 1000, np.ones((100, 1))])             # feature를 1000배, bias 열
best = np.linalg.lstsq(Xt, y)[0]                          # closed-form 해 (w*, b*)
eta = 0.9 * 2 / np.linalg.eigvalsh(2 / 100 * Xt.T @ Xt)[-1]   # 경계 2/λmax의 0.9배
Xf, yf = torch.tensor(Xt, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
SGD, Adam = torch.optim.SGD, torch.optim.Adam
for name, cls, kw in [("GD", SGD, {"lr": eta}), ("momentum 0.9", SGD, {"lr": eta, "momentum": 0.9}),
                      ("Adam 0.1", Adam, {"lr": 0.1}), ("Adam 0.01", Adam, {"lr": 0.01})]:
    th = torch.zeros(2, requires_grad=True)
    opt = cls([th], **kw)
    for _ in range(1000):
        opt.zero_grad()
        ((Xf @ th - yf) ** 2).mean().backward()
        opt.step()
    print(f"{name:13s} |w - w*| {abs(th[0].item() - best[0]):.2e}  |b - b*| {abs(th[1].item() - best[1]):.4f}")
```

```text
GD            |w - w*| 1.39e-03  |b - b*| 1.9957
momentum 0.9  |w - w*| 1.39e-03  |b - b*| 1.9910
Adam 0.1      |w - w*| 8.71e-05  |b - b*| 0.1246
Adam 0.01     |w - w*| 2.88e-05  |b - b*| 0.0412
```

closed-form 해는 $w^* = 0.002967$, $b^* = 1.9963$이다. gradient descent는 1000 step 뒤에도 $b$가 해에서 1.9957 떨어져 있어 3.2장의 표 3과 같은 크기다. momentum 0.9를 더해도 1.9910으로 거의 같다. learning rate가 $5.7 \times 10^{-7}$이라 velocity가 10배로 커져도 $b$ 방향의 걸음이 여전히 작다. Adam은 learning rate 0.01에서 $b$를 0.0412 안까지 옮겼다. 3.2장에서 본 대로 이 Hessian의 eigenvector(고유벡터)는 거의 $w$ 축과 $b$ 축이라, 좌표마다 걸음을 나누는 Adam의 가정이 잘 맞는다. Adam의 한 step은 대략 learning rate를 넘지 않으므로, $b$를 2만큼 옮기려면 learning rate 0.01에서 적어도 200 step이 든다. 실제로는 1000 step 뒤에도 0.0412가 남았고, learning rate 0.1은 0.1246으로 더 멀리 남았다. learning rate 0.1에서는 첫 step에 $w$가 거의 learning rate만큼 움직여 해를 크게 넘어갔다($w - w^* \approx 0.1$). feature가 1000배라(평균 약 1100) 이 오차만으로 예측이 정답보다 평균 약 100 커지고, MSE에서 $b$의 gradient는 그 차이 평균의 2배라서 step 2에 209로 가장 컸다. $\rho_2 = 0.999$라 $\hat{\mathbf{r}}$이 그 큰 제곱을 천천히 잊으므로, $b$의 걸음은 step 100~1000에서 learning rate의 0.006~0.028배였다. learning rate 0.01에서는 $b$의 gradient가 최대 11.5였고, 걸음이 step 100~500에서 learning rate의 0.22~0.34배였다.

§2.3의 그림 아래 panel은 같은 일을 2차 함수에서 보인다. Adam(learning rate 0.1)은 처음 몇 step 동안 두 좌표가 모두 step마다 약 0.1씩 움직인다. $\theta_2$는 0을 지나 $-0.27$까지 갔다가 오가며 줄고, $\theta_1$은 오가지 않고 곧게 다가간다. 판정 기준에 닿는 데 learning rate 0.1은 190 step, 1.0은 112 step이 걸렸고, 0.01은 2000 step 안에 닿지 못했다. 한 step이 대략 learning rate를 넘지 않으므로 0.01로는 $\theta_1$의 거리 8을 가는 데 적어도 800 step이 드는데, 실제로는 더 느렸다. $\theta_1$은 step 800에 $-2.07$, step 2000에 $-0.032$로 오가지 않고 다가가는 중이었고, 2000 step 뒤의 $J$는 $5.1 \times 10^{-4}$로 판정 기준 $82 \times 10^{-6} = 8.2 \times 10^{-5}$보다 컸다. $\theta_1$의 gradient가 작아져도 $\hat{\mathbf{r}}$은 $\rho_2 = 0.999$라 지난 큰 gradient 제곱을 천천히 잊는다. step 1000에서 $\theta_1$의 $|\hat{s}|$는 1.32인데 $\sqrt{\hat{r}}$는 3.98이라, 걸음이 learning rate의 0.33배였다. Adam도 learning rate를 문제에 맞춰야 한다.

> **핵심** Adam은 parameter마다 gradient의 exponential moving average를 gradient 제곱의 exponential moving average의 제곱근으로 나눠 걷는다. 한 step의 크기는 대략 learning rate 안으로 묶이고, bias correction 덕분에 첫 step부터 그렇다. gradient를 몇 배 하든 분자와 분모가 같은 배율로 커지므로 걸음은 그 배율에 영향을 받지 않는다. 가파른 방향과 완만한 방향이 parameter 축과 맞을 때 특히 효과가 크다.

## 4. AdamW: weight decay를 분리한다

### 4.1 SGD에서는 L2 penalty가 곧 weight decay다

[3.5장 §5.2](../part03-ml-basics/03-05-overfitting-generalization.md#52-regularization과-weight-decay)에서 weight decay를 loss에 weight 제곱합의 $\lambda$배를 더하는 regularization(규제)으로 보았다. 이렇게 loss에 더하는 penalty를 이 장에서는 L2 penalty라 부른다. penalty를 더하면 update rule에 무엇이 생기는지 본다. Goodfellow 등은 L2 parameter norm(노름) penalty를 objective에 더하면 learning rule이 매 step 보통의 gradient update 직전에 weight vector를 상수배로 줄이는 것으로 바뀐다고 쓴다 [@Goodfellow2016].

penalty를 $\frac{\lambda'}{2}\lVert\boldsymbol{\theta}\rVert^2$로 쓰면 그 gradient는 $\lambda'\boldsymbol{\theta}$이고, SGD의 한 step은 다음과 같다.

$$\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\big(\mathbf{g} + \lambda'\boldsymbol{\theta}\big) = (1 - \eta\lambda')\,\boldsymbol{\theta} - \eta\,\mathbf{g}$$

$\mathbf{g}$는 penalty를 뺀 loss의 gradient다. 오른쪽은 parameter를 먼저 $(1 - \eta\lambda')$배로 줄이고 보통의 gradient step을 하는 것이다. $\eta = 0.1$, $\lambda' = 0.01$이면 매 step 0.999배로 준다.

Loshchilov·Hutter는 이렇게 매 step parameter를 일정 비율로 줄이는 것을 weight decay라 부르고, Hanson·Pratt(1988)의 꼴 $\boldsymbol{\theta}_{t+1} = (1 - \lambda)\boldsymbol{\theta}_t - \alpha\nabla f_t(\boldsymbol{\theta}_t)$로 적는다 [@Loshchilov2019]. 여기서 $\alpha$는 learning rate, $\lambda$는 step마다 줄이는 비율, $f_t$는 loss다. 이들의 명제 1에 따르면 learning rate $\alpha$의 표준 SGD에서 weight decay $\lambda$는 $f_t(\boldsymbol{\theta}) + \frac{\lambda'}{2}\lVert\boldsymbol{\theta}\rVert^2$을 weight decay 없이 줄이는 것과 같고, $\lambda' = \lambda/\alpha$다 [@Loshchilov2019]. 위의 식에서 $\lambda = \eta\lambda'$인 것과 같은 말이다. 같은 논문은 두 방법이 같아지려면 L2 계수를 $\lambda' = \lambda/\alpha$로 두어야 하므로 가장 좋은 L2 계수가 learning rate와 강하게 묶인다고 지적하고, 이 결합을 풀려고 weight decay step을 따로 두자고 한다 [@Loshchilov2019].

### 4.2 Adam에서는 다르다

Loshchilov·Hutter는 L2 regularization과 weight decay가 표준 SGD에서는 (learning rate로 다시 맞추면) 같지만 Adam 같은 adaptive gradient algorithm에서는 같지 않다고 정리한다 [@Loshchilov2019]. Adam에 L2 penalty를 쓰면 penalty의 gradient $\lambda'\boldsymbol{\theta}$가 loss의 gradient와 더해져 $\mathbf{s}$와 $\mathbf{r}$에 들어가고, 함께 $\sqrt{\hat{\mathbf{r}}}$로 나눠진다. 그래서 loss의 gradient가 큰 weight는 penalty 몫도 큰 수로 나눠져 덜 줄어든다. Loshchilov·Hutter도 L2 regularization에서는 loss gradient와 regularizer gradient의 합이 adapt되므로 전형적인 gradient가 큰 weight가 상대적으로 덜 regularize되고, decoupled weight decay는 모든 weight를 같은 비율 $\lambda$로 줄인다고 설명한다 [@Loshchilov2019]. 이들의 명제 2는 더 일반적이다. update가 $\boldsymbol{\theta}_{t+1} \leftarrow \boldsymbol{\theta}_t - \alpha\mathbf{M}_t\nabla f_t(\boldsymbol{\theta}_t)$이고 $\mathbf{M}_t$가 단위 matrix의 상수배가 아닌 optimizer에는 weight decay와 같아지는 L2 계수가 없다 [@Loshchilov2019]. Adam은 원소마다 다른 수로 나누므로 $\mathbf{M}_t$가 대각 원소가 서로 다른 대각 matrix인 경우다.

parameter 두 원소로 확인한다. loss의 gradient는 첫 원소에 언제나 100, 둘째 원소에 언제나 0이다. 같은 learning rate 0.01로 10 step을 돌리고, `weight_decay` 0.01을 Adam과 AdamW에 각각 준다.

```python
import torch

def run(cls, steps=10, **kw):                             # gradient가 늘 (100, 0)인 parameter 둘
    p = torch.tensor([1.0, 1.0], requires_grad=True)
    opt = cls([p], **kw)
    for _ in range(steps):
        opt.zero_grad()
        (p * torch.tensor([100.0, 0.0])).sum().backward()
        opt.step()
    return p.detach()

base = run(torch.optim.Adam, lr=0.01)                     # weight decay 없음
print("Adam             ", base.numpy())
for name, cls in [("Adam(L2) 0.01  ", torch.optim.Adam), ("AdamW 0.01     ", torch.optim.AdamW)]:
    p = run(cls, lr=0.01, weight_decay=0.01)
    print(name, p.numpy(), "decay가 줄인 양", (base - p).numpy())
q = torch.tensor([1.0, 1.0])
for _ in range(10):
    q = (1 - 0.1 * 0.01) * q - 0.1 * torch.tensor([100.0, 0.0])   # θ ← (1 − ηλ)θ − ηg
print("SGD", (run(torch.optim.SGD, lr=0.1, weight_decay=0.01) - q).abs().max().item())
```

```text
Adam              [0.9000001 1.       ]
Adam(L2) 0.01   [0.9000001 0.9003497] decay가 줄인 양 [0.         0.09965032]
AdamW 0.01      [0.89904547 0.9990003 ] decay가 줄인 양 [0.00095463 0.00099969]
SGD 5.960464477539063e-08
```

weight decay가 없으면 첫 원소는 step마다 약 0.01씩 줄어 0.9가 되고, gradient가 0인 둘째 원소는 1 그대로다. 「decay가 줄인 양」은 weight decay가 없을 때와의 차이다.

- **Adam의 `weight_decay`(L2).** gradient가 큰 첫 원소는 decay가 줄인 양이 0이다. $100 + 0.01\theta$를 Adam이 자기 크기로 나누면 거의 1이라 step이 그대로이기 때문이다. gradient가 0인 둘째 원소는 penalty의 gradient $0.01\theta$만 남는데, Adam이 이것을 자기 크기로 나누므로 step마다 거의 learning rate 0.01씩 줄어 10 step에 0.0997이 줄었다. 줄어드는 양이 $\lambda$와 $\theta$가 아니라 그 weight의 loss gradient 크기에 달려 있다.
- **AdamW.** 두 원소 모두 step마다 learning rate × weight decay × $\theta$, 곧 약 $0.01 \times 0.01 \times 1 = 0.0001$씩 줄어 10 step에 약 0.001이 줄었다. 첫 원소의 0.00095는 그동안 $\theta$가 1에서 0.9로 작아졌기 때문이다. loss의 gradient와 상관없이 같은 비율로 준다.
- **SGD.** `torch.optim.SGD`의 `weight_decay`는 gradient에 $\lambda\boldsymbol{\theta}$를 더하는 L2 penalty다 [@PyTorch2026d]. 그 결과가 손으로 쓴 decoupled 식 $\boldsymbol{\theta} \leftarrow (1 - \eta\lambda)\boldsymbol{\theta} - \eta\mathbf{g}$와 $6.0 \times 10^{-8}$ 안에서 같았다. SGD에서는 두 방법이 같다는 §4.1의 식대로다.

### 4.3 AdamW

Loshchilov·Hutter의 알고리즘 2(AdamW)는 기본값을 Adam과 같게 두고, weight decay를 moment 계산 밖에서 한다 [@Loshchilov2019]. L2 버전은 $g_t$에 $\lambda\boldsymbol{\theta}_{t-1}$을 더하지만, AdamW는 마지막 줄에서 다음과 같이 parameter를 고친다 [@Loshchilov2019].

$$\boldsymbol{\theta}_t \leftarrow \boldsymbol{\theta}_{t-1} - c_t\left(\eta\,\frac{\hat{\mathbf{s}}_t}{\sqrt{\hat{\mathbf{r}}_t} + \delta} + \lambda\,\boldsymbol{\theta}_{t-1}\right)$$

$\eta$는 learning rate, $c_t$는 §5의 schedule이 step $t$에 정하는 배율이고, $\hat{\mathbf{s}}_t$·$\hat{\mathbf{r}}_t$·$\delta$는 §3.3의 Adam과 같다(논문은 $c_t$를 $\eta_t$, $\eta$를 $\alpha$, $\hat{\mathbf{s}}_t$·$\hat{\mathbf{r}}_t$·$\delta$를 $\hat{\mathbf{m}}_t$·$\hat{\mathbf{v}}_t$·$\epsilon$으로 쓴다). decay 항 $\lambda\boldsymbol{\theta}_{t-1}$은 moment를 거치지 않으므로 모든 weight가 같은 비율로 준다.

PyTorch의 `torch.optim.AdamW`는 weight decay가 momentum과 variance에 누적되지 않는 버전이고, moment를 고치기 전에 $\boldsymbol{\theta}_t \leftarrow \boldsymbol{\theta}_{t-1} - \gamma\lambda\boldsymbol{\theta}_{t-1}$로 learning rate $\gamma$와 weight decay $\lambda$의 곱만큼 parameter를 줄인다 [@PyTorch2026f]. `torch.optim.Adam`의 `weight_decay`는 L2 penalty이고, $\lambda \ne 0$이면 moment를 계산하기 전에 $g_t \leftarrow g_t + \lambda\boldsymbol{\theta}_{t-1}$을 한다 [@PyTorch2026f]. `Adam`에 `decoupled_weight_decay=True`를 주면 `AdamW`와 같아진다 [@PyTorch2026f]. 기본값도 다르다. `AdamW`의 `weight_decay` 기본값은 0.01이고, `Adam`은 0이다 [@PyTorch2026f].

Loshchilov·Hutter는 흔한 Adam 구현들이 L2 regularization을 쓰면서 그것을 흔히 「weight decay」라고 부르는데, 두 방법이 같지 않으므로 이 이름이 오해를 부를 수 있다고 지적한다 [@Loshchilov2019]. 위 블록의 `Adam(weight_decay=0.01)`이 그 예다.

> **표준과 관례** weight decay라는 말과 그 계수는 문서마다 뜻이 다르다. (1) 3.5장은 loss에 $\lambda\lVert\mathbf{w}\rVert^2$을 더했다. 그 gradient는 $2\lambda\mathbf{w}$다. PyTorch의 `weight_decay` $\lambda$는 gradient에 $\lambda\boldsymbol{\theta}$를 더하므로 penalty $\frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert^2$에 해당하고, 같은 숫자라도 3.5장의 $\lambda$보다 절반 세기다. (2) `torch.optim.SGD`와 `torch.optim.Adam`의 `weight_decay`는 L2 penalty이고 [@PyTorch2026d; @PyTorch2026f], `torch.optim.AdamW`의 `weight_decay`는 decoupled weight decay다 [@PyTorch2026f]. (3) Loshchilov·Hutter의 알고리즘 2는 decay 항에 schedule 배율 $c_t$만 곱하고 learning rate $\eta$는 곱하지 않지만, PyTorch의 `AdamW`는 learning rate(문서의 $\gamma$)와 $\lambda$의 곱만큼 줄인다 [@Loshchilov2019; @PyTorch2026f]. 그래서 같은 $\lambda = 0.01$이라도 learning rate 0.001의 PyTorch `AdamW`는 step마다 $1 - 0.001 \times 0.01 = 0.99999$배로 줄이고, $c_t = 1$인 알고리즘 2는 $1 - 0.01 = 0.99$배로 줄인다. 다른 코드나 논문의 weight decay 값을 옮길 때는 어느 식인지 먼저 확인한다.

decoupled weight decay가 실제로 무엇을 바꾸었는지도 논문이 보고한다. 저자들의 실험에서 decoupled weight decay를 쓴 Adam은 L2 regularization을 쓴 Adam보다 test set(테스트 세트)에서 잰 error가 상대적으로 15% 낮았다 [@Loshchilov2019]. 이 비교는 CIFAR-10과 ImageNet32x32에서 100~1800 epoch을 fixed·drop-step·cosine annealing schedule로 학습한 실험이다. 또 decoupled weight decay가 learning rate의 최적값과 weight decay 계수의 최적값이 서로 훨씬 덜 얽히게 해서 hyperparameter를 고르기 쉽게 한다고 보고한다 [@Loshchilov2019]. weight decay가 generalization(일반화)에 주는 효과는 3.5장에서 보았고, 어느 parameter에 거는지는 [4.6장 §6](04-06-regularization-normalization.md#6-weight-decay는-어느-parameter에-거나)에서 본다.

> **핵심** Adam에 L2 penalty를 더하면 penalty의 gradient도 Adam이 나눠서, loss의 gradient가 큰 weight는 거의 줄지 않고 gradient가 0인 weight는 step마다 learning rate만큼 준다. AdamW는 weight decay를 gradient 계산 밖에서 해 모든 weight를 같은 비율로 줄인다. PyTorch에서 `Adam(weight_decay=)`는 L2, `AdamW(weight_decay=)`는 decoupled weight decay다.

## 5. learning rate schedule과 warmup

[4.1장 §5](04-01-batch-step-epoch.md#5-training-loop의-모양)에서 학습 중에 learning rate를 바꾸는 계획을 schedule, 그 계획대로 learning rate를 바꾸는 객체를 scheduler라 했다. 이 절은 왜 바꾸는지와 흔한 모양을 본다.

### 5.1 줄이면 바닥에 머문다

§1.3에서 SGD는 최소점에서도 batch gradient가 흩어지므로 learning rate를 줄여 가야 한다고 했다. 그대로 두면 어떻게 되는지 잰다. 데이터는 §1.2와 같은 꼴의 linear regression 1,000개이고, `nn.Linear(2, 1)`을 batch 크기 8, learning rate 0.05로 10 epoch(1,250 step) 학습한다. 한 번은 learning rate를 고정하고, 한 번은 `CosineAnnealingLR`(§5.2)로 1,250 step에 걸쳐 0까지 줄인다. 고정은 언제나 1을 곱하는 `LambdaLR`로 써서 두 경우의 코드를 맞췄다. `LambdaLR`은 각 parameter group(param group, §6.4)의 learning rate를 처음 learning rate × (함수가 돌려주는 배율)로 둔다 [@PyTorch2026f].

```python
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(1000, 2)
y = X @ torch.tensor([2.0, -1.0]) + 0.5 + torch.randn(1000)
sol = torch.linalg.lstsq(torch.cat([X, torch.ones(1000, 1)], dim=1), y.unsqueeze(1)).solution.squeeze(1)
for name in ("고정", "cosine"):                            # θ* = (w1, w2, b)는 MSE를 최소로 하는 값
    torch.manual_seed(1)
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    sched = CosineAnnealingLR(opt, T_max=1250) if name == "cosine" else LambdaLR(opt, lambda t: 1.0)
    loader = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))
    for xb, yb in [b for _ in range(10) for b in loader]:  # 10 epoch = 1250 step
        opt.zero_grad()
        ((model(xb).squeeze(1) - yb) ** 2).mean().backward()
        opt.step()
        sched.step()                                      # step마다 한 칸
    print(name, f"‖θ − θ*‖ = {(torch.cat([model.weight[0], model.bias]) - sol).norm():.4f}")
```

```text
고정 ‖θ − θ*‖ = 0.1791
cosine ‖θ − θ*‖ = 0.0076
```

`[b for _ in range(10) for b in loader]`는 loader를 열 번 돌아 10 epoch의 batch를 차례로 모은다. epoch마다 다시 섞는 것은 바깥 loop로 쓸 때와 같다. learning rate를 고정한 학습은 끝에 최소점에서 0.1791 떨어져 있었고, cosine으로 줄인 학습은 0.0076 떨어져 있었다. shuffle seed(시드)를 0~4로 바꿔 같은 설정을 돌리면(`noise_decay.py`), 고정은 $0.1234 \pm 0.0511$, cosine은 $0.0063 \pm 0.0014$다(평균 ± standard deviation, seed 수 − 1로 나눔). 데이터 전체 MSE가 최소값보다 큰 정도는 고정이 $0.01806 \pm 0.01366$, cosine이 $0.00004 \pm 0.00002$였다. learning rate를 고정하면 parameter가 바닥 근처에서 batch마다 다른 방향으로 계속 움직인다. [4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)에서 epoch 끝 loss가 오르내린 까닭도 이것이다.

반대쪽 끝도 있다. Goodfellow 등은 처음 learning rate가 너무 크면 learning curve(학습 곡선)가 격렬하게 진동하고 cost가 크게 오르기도 하며, 너무 작으면 학습이 느리고 높은 cost에서 멈출 수 있다고 쓴다 [@Goodfellow2016]. 그래서 흔한 schedule은 큰 값에서 시작해 줄여 간다.

### 5.2 step decay와 cosine

Goodfellow 등은 실무에서 iteration $\tau$까지 learning rate를 선형으로 줄이는 일이 흔하다고 쓴다 [@Goodfellow2016]. $\eta_t = (1 - a)\eta_0 + a\,\eta_\tau$, $a = t/\tau$로 줄이고 $\tau$ 뒤로는 일정하게 두며, $\eta_\tau$는 대략 $\eta_0$의 1%로 둔다 [@Goodfellow2016]. 같은 책은 기본 모델의 감소 방식으로 고정 최소값까지 선형 감소, 지수 감소, validation error가 정체할 때마다 2~10배로 줄이기 등을 든다 [@Goodfellow2016].

**step decay.** 정해 둔 간격마다 일정 배율로 곱해 계단처럼 줄인다. PyTorch의 `StepLR`은 `step_size` epoch마다 각 param group의 learning rate에 `gamma`(기본 0.1)를 곱한다 [@PyTorch2026f]. 문서 예는 learning rate 0.05, `step_size=30`으로, epoch 30 전에는 0.05, 30~59는 0.005, 60~89는 0.0005다 [@PyTorch2026f]. Goyal 등의 ImageNet 실험도 learning rate를 30·60·80번째 epoch에 1/10로 줄이며 90 epoch을 학습했다 [@Goyal2017].

**cosine.** Loshchilov·Hutter의 SGDR은 batch마다 learning rate를 cosine annealing으로 줄인다 [@Loshchilov2017].

$$\eta_t = \eta_{\min} + \frac{1}{2}\big(\eta_{\max} - \eta_{\min}\big)\left(1 + \cos\frac{\pi T_{\text{cur}}}{T_i}\right)$$

$T_{\text{cur}}$는 마지막 restart 뒤 지난 epoch 수이고, batch마다 갱신되므로 0.1 같은 소수 값을 가진다 [@Loshchilov2017]. $T_i$는 $i$번째 구간의 epoch 수다. $T_{\text{cur}} = 0$이면 $\eta_{\max}$, $T_{\text{cur}} = T_i$이면 $\eta_{\min}$이다 [@Loshchilov2017]. 가운데 $T_{\text{cur}} = T_i/2$에서는 $\cos(\pi/2) = 0$이라 $\frac{1}{2}(\eta_{\max} + \eta_{\min})$이다. 처음과 끝에서는 천천히, 가운데에서는 빨리 준다. SGDR의 warm restart는 처음부터 다시 학습하는 것이 아니라, $T_i$ epoch마다 learning rate를 다시 올리고 직전의 parameter 값을 그대로 이어서 쓴다 [@Loshchilov2017]. 처음 $T_i$를 작게 두고 restart마다 $T_{\text{mult}}$배로 늘리는 선택지도 있다 [@Loshchilov2017].

PyTorch의 `CosineAnnealingLR`은 SGDR의 식을 restart 없이 쓴다. `step()`을 부를 때마다 $T_{\text{cur}}$가 하나씩 늘고, $T_{\max}$는 「최대 iteration 수」이며, `eta_min` 기본값은 0이다 [@PyTorch2026f]. restart까지 하는 것은 `CosineAnnealingWarmRestarts`이고, batch update마다 `epoch + i/iters` 같은 소수 epoch으로 `step`을 부를 수 있다 [@PyTorch2026f].

세 모양을 `lr_scheduler`로 뽑는다. 처음 learning rate를 1로 두어 배율을 그대로 보이고, 1,000 step 동안 step마다 그 step에 쓰인 learning rate를 기록한다. 셋째는 §5.3의 warmup을 붙인 것이다.

```python
import torch
from torch.optim import lr_scheduler as S

def lrs(make, steps=1000):                                # step마다 쓰인 learning rate
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    sched, out = make(opt), []
    for _ in range(steps):
        out.append(sched.get_last_lr()[0])
        opt.step()                                        # 학습의 update 자리
        sched.step()                                      # 그 뒤에 schedule을 한 칸
    return out

warm = lambda o: S.SequentialLR(o, [S.LinearLR(o, start_factor=0.01, total_iters=100),
                                    S.CosineAnnealingLR(o, T_max=900)], milestones=[100])
for name, make in [("step", lambda o: S.StepLR(o, step_size=300, gamma=0.1)),
                   ("cosine", lambda o: S.CosineAnnealingLR(o, T_max=1000)), ("warmup+cosine", warm)]:
    v = lrs(make)
    print(f"{name:13s}", " ".join(f"{v[t]:.4f}" for t in (0, 50, 100, 300, 500, 900, 999)))
```

```text
step          1.0000 1.0000 1.0000 0.1000 0.1000 0.0010 0.0010
cosine        1.0000 0.9938 0.9755 0.7939 0.5000 0.0245 0.0000
warmup+cosine 0.0100 0.5050 1.0000 0.8830 0.5868 0.0302 0.0000
```

열은 step 0, 50, 100, 300, 500, 900, 999다. step decay는 300 step마다 10분의 1이 된다. cosine은 step 500에서 정확히 0.5이고, step 999에서는 $\frac{1}{2}(1 + \cos(0.999\pi)) = 2.5 \times 10^{-6}$이라 0.0000으로 찍혔다. warmup + cosine은 step 0에서 0.01로 시작해 step 50에 $0.01 + 0.99 \times 50/100 = 0.505$, step 100에 1이 되고, 그 뒤 900 step의 cosine에서 step 500은 $T_{\text{cur}} = 400$이라 $\frac{1}{2}(1 + \cos(4\pi/9)) = 0.5868$이다.

![세 learning rate schedule: step decay, cosine, warmup + cosine의 1000 step 동안의 배율](../figures/04-05-schedules.svg)

그림: 가로축은 step, 세로축은 처음 learning rate에 곱하는 배율이다. step decay(파랑)는 계단으로, cosine(초록 점선)은 매끄럽게 0까지 내려간다. warmup + cosine(빨강)은 처음 100 step 동안 0.01에서 1까지 직선으로 오른 뒤 cosine으로 내려간다.

### 5.3 warmup

warmup은 학습 처음 몇 step 동안 learning rate를 낮게 시작해 목표값까지 올리는 것이다. 여기서는 warmup을 쓴 두 논문이 그 조건에서 무엇을 했는지만 적는다.

**큰 batch의 SGD.** Goyal 등은 batch 크기를 $k$배 하면 learning rate도 $k$배 하는 규칙(§6.3)의 근거가 $k$ step 동안 gradient가 거의 변하지 않는다는 가정이라고 설명하고, 이 가정이 네트워크가 빠르게 변하는 학습 초기에는 성립하지 않는다고 쓴다 [@Goyal2017]. warmup은 학습 초기에 덜 공격적인 learning rate를 쓰는 전략이고, 큰 batch에서 이 문제를 완화한다 [@Goyal2017]. 처음 5 epoch 동안 낮은 learning rate $\eta$를 쓰고 목표값 $k\eta$로 한 번에 돌아가는 constant warmup은 $k$가 크면 충분하지 않았고, 낮은 learning rate 구간에서 벗어날 때 training error(학습 오차)가 튀었다 [@Goyal2017]. 그래서 $\eta$에서 시작해 iteration마다 일정량씩 올려 5 epoch 뒤 $\hat{\eta} = k\eta$에 닿게 하는 gradual warmup을 썼고, 결과는 warmup 길이에 robust했다 [@Goyal2017]. 이 결과는 ImageNet의 ResNet-50을 momentum SGD로 학습한 실험의 것이다.

**Transformer의 Adam.** Vaswani 등은 Transformer를 Adam($\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$)으로 학습하면서 learning rate를 step에 따라 다음에 비례하게 바꿨다 [@Vaswani2017].

$$\eta_t \propto \min\big(t^{-0.5},\ t \cdot w^{-1.5}\big)$$

$t$는 step 번호, $w$는 warmup step 수다. 처음 $w$ step 동안 learning rate를 선형으로 올리고, 그 뒤로는 step 수의 역제곱근에 비례해 줄인다 [@Vaswani2017]. 두 항은 $t = w$에서 모두 $w^{-0.5}$로 같아지므로, 그때가 가장 큰 learning rate다. 그 학습에서 $w = 4000$이었다 [@Vaswani2017]. 이 schedule은 기계 번역 Transformer의 학습 설정이다.

PyTorch에서는 warmup을 scheduler 둘로 잇는다. `LinearLR`은 learning rate에 곱하는 배율을 `start_factor`(기본 1/3)에서 `end_factor`(기본 1.0)까지 `total_iters`(기본 5)번에 걸쳐 선형으로 바꾼다 [@PyTorch2026f]. `SequentialLR`은 scheduler 목록을 `milestones` 지점에 따라 차례로 부르고, 문서 예는 처음 20 epoch 동안 learning rate를 0.1배로 두는 `ConstantLR` 뒤에 `ExponentialLR`을 `milestones=[20]`으로 잇는다 [@PyTorch2026f]. §5.2의 셋째 schedule이 이 둘을 쓴 것이다. 식을 직접 쓰려면 `LambdaLR`에 step을 받아 배율을 돌려주는 함수를 준다 [@PyTorch2026f].

> **주의** warmup이 학습을 돕는다는 근거는 위 두 논문의 조건(큰 batch의 momentum SGD로 학습한 ImageNet ResNet-50, Adam으로 학습한 기계 번역 Transformer) 안에서 나온 것이다. 다른 모델·optimizer에서도 같은 까닭으로 필요하다고 넓혀 읽지 않는다. warmup 길이도 그 논문의 값(5 epoch, 4000 step)을 그대로 옮기지 말고 실험으로 정한다.

### 5.4 step마다 부르나 epoch마다 부르나

[4.1장 §5](04-01-batch-step-epoch.md#5-training-loop의-모양)에서 scheduler는 부르는 단위가 정해져 있다고 했다. scheduler 자신은 epoch인지 step인지 모르고, `step()`을 부른 횟수를 센다. `CosineAnnealingLR`의 $T_{\text{cur}}$가 `step()`을 부를 때마다 하나씩 느는 것이 그 예다 [@PyTorch2026f]. 10 epoch에 맞춰 `T_max=10`을 주고 step마다 부르면 어떻게 되는지 본다.

```python
import torch

opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)   # 10 epoch에 맞춘 schedule
seen = []
for k in range(21):                                       # 그런데 step마다 부르면
    seen.append(round(sched.get_last_lr()[0], 4))
    opt.step()
    sched.step()
print([seen[k] for k in (0, 5, 10, 15, 20)])
```

```text
[1.0, 0.5, 0.0, 0.5, 1.0]
```

`step()`을 10번 부르자 learning rate가 0이 되었고, 계속 부르니 다시 올라 20번째에 처음 값 1로 돌아왔다. epoch당 step이 수백 개인 학습이라면 첫 epoch 안에 learning rate가 0과 처음 값 사이를 여러 번 오간다. 오류는 나지 않는다. schedule의 길이 `T_max`나 `total_iters`는 `step()`을 부를 횟수로 준다. step마다 부르면 epoch 수 × `len(loader)`이고([4.1장 §5](04-01-batch-step-epoch.md#5-training-loop의-모양)), epoch마다 부르면 epoch 수다. 로그에 learning rate를 함께 찍으면([4.1장 §6.1](04-01-batch-step-epoch.md#61-진행률)) 이런 실수가 바로 보인다.

> **핵심** SGD는 learning rate를 줄여 가야 바닥에 머문다. step decay는 계단으로, cosine은 매끄럽게 줄이고, warmup은 처음 몇 step을 낮게 시작해 올린다. scheduler는 `step()`을 부른 횟수를 세므로 schedule의 길이를 부르는 단위로 정한다.

## 6. 고르기와 param group

### 6.1 흔한 출발값

Goodfellow 등은 learning rate가 아마 가장 중요한 hyperparameter이고, hyperparameter 하나만 조정할 시간이 있다면 learning rate를 조정하라고 쓴다 [@Goodfellow2016]. 같은 책은 어느 optimization algorithm을 골라야 하는지 합의가 없고, 많이 쓰이는 것은 SGD, momentum SGD, RMSProp, momentum RMSProp, AdaDelta, Adam이며, 선택은 주로 사용자가 그 알고리즘에 익숙한지에 달린 것으로 보인다고 적는다 [@Goodfellow2016]. 기본 모델로는 learning rate를 줄여 가는 momentum SGD가 합리적이고 Adam도 합리적인 대안이라고 권한다 [@Goodfellow2016].

> **표준과 관례** 다음 값은 문헌과 문서가 기본값이나 예로 든 출발점이다. 그 문제에서 다시 고르는 값이지 정답이 아니다.
>
> | optimizer | 출발값 | 출처 |
> |---|---|---|
> | Adam | learning rate 0.001, $\rho_1 = 0.9$, $\rho_2 = 0.999$, $\delta = 10^{-8}$ | Goodfellow 등과 Kingma·Ba의 제안 기본값, PyTorch 기본값 [@Goodfellow2016; @Kingma2015; @PyTorch2026f] |
> | AdamW | Adam과 같고 weight decay 0.01 | PyTorch 기본값 [@PyTorch2026f] |
> | momentum SGD | momentum 0.5, 0.9, 0.99. 문서 예는 learning rate 0.1, momentum 0.9 | Goodfellow 등이 든 흔한 값, PyTorch 문서 예 [@Goodfellow2016; @PyTorch2026d] |
> | SGD | `torch.optim.SGD`의 기본값은 learning rate 0.001, momentum 0, weight decay 0 | PyTorch 기본값 [@PyTorch2026d] |
> | RMSProp | learning rate 0.01, $\rho$(`alpha`) 0.99 | PyTorch 기본값 [@PyTorch2026f] |
>
> momentum 계수는 시간에 따라 바꿀 수도 있고 보통 작게 시작해 키우지만, 이것은 learning rate를 줄이는 것보다 덜 중요하다 [@Goodfellow2016]. Sutskever 등은 잘 설계한 무작위 초기화와 천천히 키우는 momentum 계수 schedule을 함께 쓰면 momentum SGD가 deep network와 recurrent neural network(RNN, 순환 신경망)를 curvature 정보를 쓰는 2차 방법인 Hessian-Free optimization으로만 가능하던 수준까지 학습할 수 있다고 보였고, 초기화와 momentum 둘 다 결정적이었다고 쓴다 [@Sutskever2013]. `torch.optim.SGD`의 기본 learning rate 0.001은 문서 예의 0.1보다 100배 작다. 기본값을 그대로 믿지 않고 learning rate를 고르는 까닭이다.

### 6.2 같은 문제에서 비교

실험으로 optimizer와 learning rate의 관계를 본다. 데이터는 [3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)의 XOR을 2,000점으로 늘린 것이다(앞 1,000개는 train, 뒤 1,000개는 validation set(검증 세트)). 모델은 hidden layer(은닉층) 둘에 rectified linear unit(ReLU)을 쓴 2-32-32-1 multilayer perceptron(MLP, 다층 퍼셉트론)이고 loss는 logit(로짓)을 받는 binary cross-entropy(이진 교차 엔트로피)다([4.4장 §3.4](04-04-loss-functions.md#34-class가-둘이거나-label이-여럿이면)). batch 32로 20 epoch(640 step)을 schedule 없이 학습했다. optimizer 넷을 learning rate 8개에서 seed 0~4로 돌렸다. seed는 초기값과 shuffle 순서를 정하고 데이터는 고정했다. 설정은 실행 전에 정해 두었다.

표의 값은 마지막 epoch 끝에 train 전체로 잰 loss의 다섯 seed 평균이다. 발산(`nan`·`inf`)한 실행은 없었다.

| learning rate | SGD | momentum 0.9 | Adam | AdamW 0.01 |
|---|---|---|---|---|
| 0.0003 | 0.6936 | 0.6804 | 0.2777 | 0.2782 |
| 0.001 | 0.6898 | 0.6459 | 0.0750 | 0.0756 |
| 0.003 | 0.6802 | 0.4200 | **0.0362** | **0.0371** |
| 0.01 | 0.6444 | 0.0840 | 0.0422 | 0.0409 |
| 0.03 | 0.4039 | **0.0476** | 0.0475 | 0.0426 |
| 0.1 | 0.0895 | 0.0540 | 0.0425 | 0.0679 |
| 0.3 | **0.0854** | 0.1477 | 0.5951 | 0.2629 |
| 1 | 0.1241 | 0.6989 | 0.6782 | 0.6076 |

굵은 칸이 optimizer마다 평균이 가장 작은 learning rate다. 그 learning rate에서 끝 train loss와 validation set의 loss·accuracy(정확도)는 다음과 같다.

| optimizer | learning rate | 끝 train loss | validation loss | validation accuracy |
|---|---|---|---|---|
| SGD | 0.3 | 0.0854 ± 0.0476 | 0.0924 ± 0.0433 | 0.960 ± 0.019 |
| momentum 0.9 | 0.03 | 0.0476 ± 0.0091 | 0.0562 ± 0.0113 | 0.977 ± 0.008 |
| Adam | 0.003 | 0.0362 ± 0.0044 | 0.0376 ± 0.0057 | 0.988 ± 0.006 |
| AdamW 0.01 | 0.003 | 0.0371 ± 0.0044 | 0.0385 ± 0.0056 | 0.988 ± 0.006 |

± 뒤는 standard deviation(seed 수 − 1로 나눔)이다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, NumPy 2.5.5, CPU thread 6개, float32이고, 160번의 학습에 두 번 재어 18.4초와 17.7초가 걸렸다. 새 프로세스로 두 번 돌려 출력이 같았다. 코드는 [`book/code/part04/04-05-optimizers-learning-rate/`](../code/part04/04-05-optimizers-learning-rate/README.md)에 있다.

![네 optimizer가 고른 learning rate에서 epoch마다 잰 train loss의 seed 평균](../figures/04-05-optimizer-curves.svg)

그림: 가로축은 epoch, 세로축은 epoch 끝에 train 전체로 잰 loss의 seed 0~4 평균(log 눈금)이다. Adam(초록)과 AdamW(보라 점선)는 거의 겹친다.

읽을 것은 넷이다.

- **momentum은 좋은 learning rate를 10분의 1로 옮겼다.** SGD는 0.3, momentum 0.9는 0.03에서 가장 좋았다. 격자가 약 3배 간격이라 정확한 비는 아니지만 §2.2의 종단 속도 배율 $1/(1 - 0.9) = 10$과 어긋나지 않는다. momentum 0.9를 켜면서 learning rate를 그대로 두면 실제 걸음이 10배쯤 커진다고 보고 learning rate를 다시 고른다.
- **Adam은 넓은 범위에서 잘 됐다.** 끝 loss가 0.13보다 작은 learning rate는 Adam이 0.001~0.1의 다섯 값, SGD가 0.1~1의 세 값, momentum이 0.01~0.1의 세 값이었다. 이 설정에서 Adam이 learning rate에 덜 민감했다는 뜻이고, 다른 문제에서도 그렇다는 근거는 아니다.
- **learning rate가 너무 크면 Adam도 나빠진다.** Adam의 learning rate 0.3은 평균 0.5951이었다. seed 2의 끝 loss는 2.30으로, 모든 예측을 0.5로 하는 모델의 $\log 2 = 0.693$보다 컸다. 그림에서 SGD(0.3)가 epoch 17에 0.22로 튄 것도 큰 learning rate에서의 흔들림이다.
- **AdamW의 weight decay 0.01은 이 학습에서 거의 차이를 내지 않았다.** learning rate 0.003에서 step마다 $1 - 0.003 \times 0.01$배이고, 640 step을 모두 곱해도 0.981배다. weight decay의 효과를 보려면 더 길게 학습하거나 더 큰 값이 필요하다. 그 실험은 [4.6장 §6.4](04-06-regularization-normalization.md#64-실험-weight-decay의-세기)에서 한다.

이 표는 optimizer마다 learning rate 하나를 고르는 데 train loss를 썼다. optimization이 얼마나 잘 되었는지를 비교하려는 것이라서다. 모델을 고를 때는 validation set으로 고르고([3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)), 이 표는 이 데이터·모델·학습 길이에서의 비교일 뿐이다.

generalization까지 보면 문헌 사이에 다툼이 있다. Loshchilov·Hutter는 Wilson 등(2017)이 adaptive gradient method가 image classification(이미지 분류) 등 여러 task(과제)에서 momentum SGD만큼 generalize하지 못한다고 제안했고, 그 원인으로 여러 가설이 연구되었다고 전한다 [@Loshchilov2019].

### 6.3 batch 크기와 learning rate

batch 크기를 바꾸면 learning rate도 다시 골라야 한다. Goyal 등의 Linear Scaling Rule은 batch 크기를 $k$배 하면 learning rate도 $k$배 하고, 나머지 hyperparameter(weight decay 등)는 그대로 두는 것이다 [@Goyal2017]. 예를 들어 batch 256에서 learning rate 0.1이었다면 batch 1024에서는 0.4다. Goyal 등이 이 규칙을 검증한 조건은 ImageNet의 ResNet-50을 momentum SGD로 여러 device(장치)에 나눠 동기 학습한 것이다. 같은 논문은 이 규칙의 가정이 학습 초기에 깨지고, batch 크기도 무한정 키울 수 없어 ImageNet 실험에서 약 8k를 넘으면 accuracy가 빠르게 나빠졌다고 쓴다 [@Goyal2017]. §5.3의 gradual warmup과 함께 쓴 이 실험에서 batch 크기 8192까지는 accuracy 손실 없이 학습했다고 보고한다 [@Goyal2017]. learning rate와 batch 크기를 함께 찾는 절차는 12.3장에서 본다.

### 6.4 param group: parameter마다 다른 설정

지금까지는 모든 parameter에 같은 learning rate와 weight decay를 주었다. PyTorch의 optimizer에 parameter 대신 dict의 iterable을 넘기면 dict마다 별도의 param group이 된다 [@PyTorch2026c]. 각 dict는 `params` 키를 갖고, 다른 키는 그 group의 optimization option이 되어 layer(층)마다 다른 learning rate를 줄 수 있다 [@PyTorch2026c]. 키워드 인자로 준 값은 그 option을 덮어쓰지 않은 group의 기본값으로 쓰인다 [@PyTorch2026c].

```python
import torch

torch.manual_seed(0)
model = torch.nn.Linear(2, 1)
opt = torch.optim.SGD([
    {"params": [model.weight], "lr": 0.1, "weight_decay": 0.1},   # group 0
    {"params": [model.bias], "weight_decay": 0.0},                # group 1: lr은 기본값을 쓴다
], lr=0.01)
for g in opt.param_groups:
    print(g["lr"], g["weight_decay"], [tuple(p.shape) for p in g["params"]])
w0, b0 = model.weight.detach().clone(), model.bias.detach().clone()
opt.zero_grad()
(0 * model(torch.ones(1, 2))).sum().backward()            # loss의 gradient는 0
opt.step()
print((model.weight.detach() / w0).numpy(), (model.bias.detach() - b0).numpy())
```

```text
0.1 0.1 [(1, 2)]
0.01 0.0 [(1,)]
[[0.99       0.98999995]] [0.]
```

`opt.param_groups`는 group마다 설정을 담은 dict의 list다. weight group은 learning rate 0.1과 weight decay 0.1을 자기 값으로 쓰고, bias(편향) group은 learning rate를 키워드 인자의 0.01로 받았다. loss의 gradient를 0으로 두고 한 step을 가자, weight는 $1 - 0.1 \times 0.1 = 0.99$배가 되었고 bias는 그대로였다. weight decay만 걸린 것이다. PyTorch 문서도 `parameters()`가 bias처럼 다른 penalty를 원할 수 있는 parameter까지 모두 돌려준다고 하고, bias만 따로 group으로 나눠 weight decay 0을 주는 예를 든다 [@PyTorch2026c]. 어느 parameter에 weight decay를 걸지 않는 것이 관례인지는 normalization(정규화) layer를 본 뒤 [4.6장 §6](04-06-regularization-normalization.md#6-weight-decay는-어느-parameter에-거나)에서 다시 본다.

group은 학습 도중에 더할 수도 있다. `Optimizer.add_param_group`은 optimizer의 `param_groups`에 group을 더하고, pre-trained network를 fine-tuning(파인튜닝)할 때 고정했던 layer를 학습 도중에 학습하도록 풀어 더하는 데 쓸 수 있다 [@PyTorch2026f]. layer마다 다른 learning rate와 layer를 고정하는 일은 9.1장에서 다시 쓴다. scheduler는 group마다 learning rate를 따로 바꾼다. `StepLR`이 각 param group의 learning rate에 `gamma`를 곱한 것이 그 예다(§5.2).

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| optimizer와 gradient descent | gradient descent는 $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$라는 update rule 하나다. optimizer는 update rule을 구현한 객체이고, momentum·RMSProp·Adam처럼 상태(velocity, moment)를 두고 걸음을 바꾸는 규칙도 있다([3.1장 §3.1](../part03-ml-basics/03-01-model-loss-optimization.md#31-update-rule)) |
| momentum 계수와 learning rate | learning rate는 gradient 한 번에 곱하는 크기이고, momentum 계수 $\alpha$는 지난 velocity를 얼마나 남기는지다. 둘이 함께 실제 걸음을 정해서, momentum 0.9를 켜면 같은 learning rate의 걸음이 최대 10배가 된다(§2.2, §6.2) |
| moving average와 exponential moving average | moving average는 직전 $k$개를 같은 비중으로 평균한다([4.1장 §6.1](04-01-batch-step-epoch.md#61-진행률)). exponential moving average는 지난 값을 모두 쓰되 한 step 오래될 때마다 비중을 $\rho$배로 줄인다(§3.2) |
| Adam의 `weight_decay`와 AdamW | `Adam(weight_decay=)`는 gradient에 $\lambda\boldsymbol{\theta}$를 더하는 L2 penalty라서 Adam이 함께 나눈다. `AdamW(weight_decay=)`는 moment 밖에서 parameter를 lr × $\lambda$만큼 줄인다. 기본값도 0과 0.01로 다르다(§4) |
| scheduler의 `step()`과 optimizer의 `step()` | optimizer의 `step()`은 parameter를 한 번 고친다. scheduler의 `step()`은 learning rate schedule을 한 칸 옮긴다. scheduler는 optimizer의 update 뒤에 부르고, 부른 횟수로 schedule을 센다(§5.4) |
| warmup과 2.5장의 warm-up | 이 장의 warmup은 학습 처음에 learning rate를 낮게 시작해 올리는 schedule이다. [2.5장 §5.5](../part02-math-and-tools/02-05-pytorch-basics.md#55-시간-재기-warm-up과-동기화)의 warm-up은 시간을 재기 전에 계산을 몇 번 미리 돌려 두는 일로, 학습과 관계없다 |

## 정리

- SGD는 batch 하나로 구한 gradient로 update rule을 쓴다. batch gradient의 평균은 전체 gradient와 같고, standard deviation은 $1/\sqrt{B}$로 줄었다($B = 1, 8, 64$에서 6.55, 2.32, 0.82). 최소점에서도 batch gradient가 흩어지므로 learning rate를 줄여 가야 한다.
- momentum은 $\mathbf{v} \leftarrow \alpha\mathbf{v} - \eta\mathbf{g}$, $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \mathbf{v}$로, 꾸준한 방향은 최대 $1/(1 - \alpha)$배로 키우고 오가는 방향에서는 velocity를 쌓지 않는다. condition number 100인 2차 함수에서 판정 기준까지 gradient descent는 336 step, momentum 0.9는 129 step이었고, 0.99는 921 step으로 오히려 느렸다. PyTorch의 momentum은 식의 꼴이 다르지만 learning rate가 고정이면 궤적이 같다.
- AdaGrad는 gradient 제곱을 모두 더해 parameter마다 걸음을 줄이고, RMSProp은 그것을 exponential moving average로 바꾼다. Adam은 gradient의 exponential moving average $\mathbf{s}$를 gradient 제곱의 exponential moving average $\mathbf{r}$의 제곱근으로 나누고, 두 평균을 $1 - \rho^t$로 나눠 0에서 시작해 생긴 치우침을 보정한다. 첫 step의 크기는 gradient 크기와 상관없이 거의 learning rate다. 3.2장의 1000배 feature에서 gradient descent가 1000 step 뒤에도 옮기지 못한 $b$를 Adam은 해에서 약 0.04까지 옮겼다.
- momentum 없는 SGD에서 L2 penalty와 weight decay는 learning rate로 다시 맞추면 같지만, Adam에서는 penalty의 gradient까지 나눠져서 loss gradient가 큰 weight는 덜 줄어든다. AdamW는 weight decay를 moment 밖에서 해 모든 weight를 같은 비율로 줄인다. PyTorch의 `Adam(weight_decay=)`는 L2, `AdamW(weight_decay=)`는 decoupled이고, AdamW 논문과 PyTorch는 decay 항에 곱하는 값이 다르다.
- learning rate schedule에는 step decay, cosine, warmup이 흔하다. batch 크기 8의 SGD에서 learning rate를 고정하면 끝 parameter가 최소점에서 평균 0.12 떨어져 있었고, cosine으로 줄이면 0.006이었다. warmup의 근거는 큰 batch의 momentum SGD(Goyal 등)와 Transformer의 Adam(Vaswani 등)이라는 조건 안에서 읽는다. scheduler는 `step()`을 부른 횟수를 세므로 `T_max`를 부르는 단위로 정한다.
- 흔한 출발값(Adam 0.001, momentum 0.9 등)은 출발점일 뿐이고 learning rate는 문제마다 다시 고른다. 합성 XOR의 MLP에서 가장 좋은 learning rate는 SGD 0.3, momentum 0.9가 0.03, Adam 0.003이었다. param group으로 layer나 parameter마다 learning rate와 weight decay를 따로 줄 수 있다.

## 확인 문제

1. Adam(learning rate 0.001, 기본값)으로 학습을 시작한다. 어떤 parameter의 첫 gradient가 $-50$이다. 첫 step에서 이 parameter는 얼마나, 어느 쪽으로 움직이나? bias correction을 하지 않으면 얼마나 움직이나?
2. batch 크기 32에서 batch gradient의 한 성분의 standard deviation이 0.4였다. batch를 128로 키우면 얼마가 될 것으로 보나? 이때 계산량은 몇 배가 되나?
3. gradient가 언제나 0인 weight 하나가 값 2.0으로 시작한다. learning rate 0.01, weight decay 0.1로 한 step을 간다. (가) PyTorch의 `AdamW`와 (나) `Adam(weight_decay=0.1)`에서 이 weight는 각각 얼마가 되나? 두 결과가 다른 까닭은?
4. 10,000 step을 학습한다. 처음 500 step은 learning rate를 0에서 최댓값 $\eta_{\max}$까지 선형으로 올리고(step $t$의 배율 $t/500$), 나머지 9,500 step은 cosine으로 0까지 내린다(step $t$의 배율 $\frac{1}{2}(1 + \cos(\pi(t - 500)/9500))$). step 5,000의 learning rate는 $\eta_{\max}$의 몇 배인가? 이 schedule을 `CosineAnnealingLR`로 쓰면서 step마다 `scheduler.step()`을 부른다면 `T_max`는 얼마로 주나?

<details>
<summary>답</summary>

1. 첫 step에서 $\hat{s}_1 = g = -50$, $\hat{r}_1 = g^2 = 2500$이므로 update는 $-0.001 \times (-50)/(50 + 10^{-8}) \approx +0.001$이다. gradient의 반대 방향, 곧 값이 커지는 쪽으로 약 0.001 움직인다. gradient의 크기 50은 걸음에 거의 영향이 없다(§3.4). 보정하지 않으면 $s_1 = -5$, $r_1 = 2.5$라 $0.001 \times 5/\sqrt{2.5} = 0.00316$, 곧 learning rate의 3.16배를 움직인다.
2. standard deviation은 $1/\sqrt{B}$로 준다. $B$가 4배이므로 $0.4/\sqrt{4} = 0.2$로 절반이 될 것으로 본다. 계산량은 step마다 예제가 4배이므로 약 4배다. 계산을 4배 써서 흩어짐을 절반으로 줄이는 것이다(§1.2).
3. (가) AdamW는 moment와 상관없이 다음과 같다.

    $$
    \theta \leftarrow \theta - \text{lr}\cdot\lambda\cdot\theta = 2.0 - 0.01 \times 0.1 \times 2.0 = 1.998
    $$

    loss의 gradient가 0이므로 Adam 부분의 update도 0이다. (나) Adam의 L2는 gradient를 $0 + 0.1 \times 2.0 = 0.2$로 만들고, 첫 step에서 Adam은 이를 자기 크기로 나누므로 거의 $-0.01$을 움직여 약 1.99가 된다. AdamW는 weight에 비례해 lr × $\lambda$ 비율(0.1%)로 줄이고, Adam의 L2는 penalty의 gradient까지 자기 크기로 나눠서 그 크기와 상관없이 learning rate만큼 줄인다(§4.2).
4. step 5,000은 warmup 뒤 4,500 step째이므로 배율은 다음과 같다.

    $$
    \frac{1}{2}(1 + \cos(4500\pi/9500)) = \frac{1}{2}(1 + 0.0826) = 0.5413
    $$

    곧 $\eta_{\max}$의 약 0.54배다. 가운데인 step 5,250($T_{\text{cur}} = 4750$)에서 정확히 0.5가 되므로, 그보다 조금 앞인 step 5,000은 0.5보다 조금 크다. cosine 구간은 9,500 step 동안 step마다 부르므로 `T_max=9500`이다. 10,000을 주면 warmup 구간만큼 cosine이 덜 내려간 채로 학습이 끝난다. epoch마다 부르는 경우라면 epoch 수로 준다(§5.4).

</details>

## 더 읽을거리

- [@Goodfellow2016] 8장 §8.3과 §8.5. SGD·momentum·Nesterov momentum·AdaGrad·RMSProp·Adam의 알고리즘을 같은 기호로 정리하고, optimizer를 고르는 법에 합의가 없다는 것까지 다룬다
- [@Kingma2015] Adam 원 논문. 알고리즘 1, step 크기가 learning rate로 묶이는 성질, bias correction의 유도가 있다
- [@Loshchilov2019] L2 regularization과 weight decay가 SGD에서는 같고 Adam에서는 다르다는 것을 보이고 AdamW를 제안한다
- [@Loshchilov2017] cosine annealing과 warm restart(SGDR)의 식과 실험
- [@Goyal2017] 큰 batch에서 learning rate를 batch 크기에 비례해 키우는 규칙과 gradual warmup
- [@PyTorch2026f] `torch.optim.Adam`·`AdamW`와 `torch.optim.lr_scheduler`의 scheduler 문서. 각 식과 기본값이 있다
