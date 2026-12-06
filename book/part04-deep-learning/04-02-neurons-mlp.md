# 4.2 neuron과 multilayer perceptron

> **수준** L3 · **선수** [2.1 vector·matrix·tensor](../part02-math-and-tools/02-01-vectors-matrices-tensors.md), [3.2 직접 만들기: NumPy로 linear regression과 gradient descent](../part03-ml-basics/03-02-build-linear-regression.md) · **이 장의 질문** 층·가중치·편향·활성화 함수는 무엇인가? 층을 쌓으면 무엇이 좋아지나?

## 한눈에

- neuron(뉴런)은 입력에 weight(가중치)를 곱해 더하고 bias(편향)를 더한 점수 $z = \mathbf{w}^\top\mathbf{x} + b$에 activation function(활성화 함수) $\phi$를 씌우는 계산 하나다. $\phi$가 sigmoid(시그모이드)면 [3.9장](../part03-ml-basics/03-09-classical-ml.md)의 logistic regression(로지스틱 회귀)과 같다.
- layer(층)는 같은 입력을 받는 neuron을 나란히 둔 것이다. neuron마다의 weight vector(벡터)를 행으로 쌓으면 shape `(out, in)`인 weight matrix(행렬)가 되고, layer 하나의 계산은 `H @ W.T + b` 한 줄이다.
- activation function이 없으면 layer를 몇 개 쌓아도 layer 하나와 같은 계산이 된다. sigmoid와 tanh는 입력이 크거나 작으면 saturation(포화)이 일어나 derivative(도함수)가 0에 가까워진다. rectified linear unit(ReLU)은 양수 쪽 derivative가 1이고, hidden layer(은닉층)의 기본 선택으로 권장된다.
- layer를 쌓은 multilayer perceptron(MLP, 다층 퍼셉트론)은 3.9장의 XOR 데이터를 사람이 만든 곱 feature(특징) 없이 푼다. 2-16-1 MLP의 test accuracy(정확도)는 seed(시드) 0~4에서 0.974~0.989로, 곱 feature를 준 logistic regression의 0.944~0.988과 비슷했다. hidden layer가 학습으로 만든 feature를 output layer(출력층)가 linear하게 가른 것이다.
- universal approximation theorem(보편 근사 정리)은 hidden layer가 하나라도 충분히 넓으면 많은 함수를 원하는 만큼 가깝게 나타낼 수 있다고 말한다. 다만 얼마나 넓어야 하는지와 학습이 그 weight를 찾아내는지는 말하지 않는다. 같은 실험에서도 hidden layer가 좁으면 seed에 따라 학습 데이터조차 맞추지 못한 채 끝났다.

## 1. neuron 하나

[3.9장 §2.1](../part03-ml-basics/03-09-classical-ml.md#21-점수에-sigmoid를-씌운다)의 logistic regression은 입력 $\mathbf{x}$에 weight를 곱해 더한 점수 $z = \mathbf{w}^\top\mathbf{x} + b$에 sigmoid를 씌워 class(클래스) 1의 확률로 읽었다. 같은 장 §2.5는 이 모양을 neuron에서 다시 만난다고 했다. neural network(신경망)의 계산 단위가 바로 이 모양이다.

Goodfellow 등은 layer 하나를 vector에서 vector로 가는 함수 하나로 보는 대신, 각각 vector를 받아 scalar(스칼라) 하나를 내는 unit 여럿이 나란히 동작하는 것으로 볼 수 있다고 설명한다 [@Goodfellow2016]. unit 하나는 여러 입력을 받아 자기 값 하나를 계산한다는 점에서 neuron을 닮았다 [@Goodfellow2016]. Google의 용어집도 neuron을 입력 값과 weight의 weighted sum을 계산하고 그 값을 activation function에 넣는 두 단계로 설명한다 [@Google2026].

$$h = \phi(z), \qquad z = \mathbf{w}^\top\mathbf{x} + b$$

$\mathbf{x}$는 입력 vector이고 shape는 `(D,)`다. $\mathbf{w}$는 입력과 shape가 같은 weight vector, $b$는 scalar bias, $\phi$는 정해 둔 함수인 activation function, $h$는 neuron의 출력이다. unit은 neuron의 다른 이름이다.

$\phi$를 바꾸면 앞에서 본 모델이 나온다. $\phi$가 sigmoid면 3.9장의 logistic regression이고, $\phi$가 입력을 그대로 내보내는 함수면 [3.2장 §2](../part03-ml-basics/03-02-build-linear-regression.md#2-모델-예측-한-줄)의 linear regression(선형 회귀)이다. 두 모델 모두 neuron 하나였던 셈이다.

![neuron 하나와 2-3-1 multilayer perceptron의 도식](../figures/04-02-neuron-mlp.svg)

그림: 위는 neuron 하나다. 입력마다 weight를 곱해 더하고 bias를 더한 $z$에 $\phi$를 씌운다. 아래는 입력 2개, hidden neuron 3개, 출력 1개인 multilayer perceptron이다(§4). 모든 입력이 hidden layer의 모든 neuron에, hidden layer의 모든 neuron이 출력에 이어진다.

### 1.1 weight와 bias

weight는 입력 하나하나가 점수에 얼마나 들어갈지를 정한다. bias는 입력과 상관없이 점수 전체를 옮긴다. [2.1장 §4.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#42-dot-product-곱해서-더하기)에서 본 대로, 언제나 1인 입력을 하나 덧붙이면 그 입력의 weight가 bias 역할을 한다. Google의 용어집은 bias를 원점에서의 intercept나 offset으로 설명하고, 모든 모델이 원점 $(0, 0)$에서 시작하지는 않기 때문에 bias가 있다고 쓴다 [@Google2026].

bias가 없으면 무엇이 안 되는지 숫자로 본다. [3.9장 §2.3](../part03-ml-basics/03-09-classical-ml.md#23-decision-boundary)의 스팸 점수는 $z = 2x_1 + 0.5x_2 - 2$였다. $x_1$은 '무료'가 있으면 1, $x_2$는 링크 수다. decision boundary(결정 경계) $z = 0$은 $(1, 0)$과 $(0, 4)$를 지나고, '무료'도 링크도 없는 메일 $(0, 0)$은 $z = -2$, 확률 $\sigma(-2) = 0.119$로 스팸이 아니다.

bias를 빼면 점수는 $z = 2x_1 + 0.5x_2$다. 원점에서는 weight가 무엇이든 $z = \mathbf{w}^\top\mathbf{0} = 0$이라 확률이 0.5다. 경계 $\mathbf{w}^\top\mathbf{x} = 0$은 언제나 원점을 지난다. 이 예에서는 $x_1$과 $x_2$가 0 이상이라, $(0, 0)$이 아닌 메일은 모두 $z > 0$이 되어 스팸이 된다. 링크 하나인 메일도 $z = 0.5$, 확률 0.622다. bias가 있어야 경계를 원점에서 떼어 데이터에 맞는 자리로 옮길 수 있다.

### 1.2 perceptron이라는 이름

multilayer perceptron이라는 이름의 perceptron(퍼셉트론)은 역사적인 모델 이름이다. Goodfellow 등에 따르면 1943년의 McCulloch-Pitts neuron은 $f(\mathbf{x}, \mathbf{w}) = x_1w_1 + \cdots + x_nw_n$이 양수인지 음수인지로 두 범주를 가리는 linear model(선형 모델)이었고, weight는 사람이 정해야 했다 [@Goodfellow2016]. 1950년대의 perceptron(Rosenblatt 1958)은 범주마다의 입력 예로부터 weight를 학습할 수 있는 첫 모델이 되었다 [@Goodfellow2016]. 이런 linear model은 XOR 함수를 배우지 못한다는 것으로 가장 유명하고, 이 결함을 지적한 비판(Minsky·Papert 1969)이 neural network 인기의 첫 큰 하락을 불렀다 [@Goodfellow2016]. XOR이 어떤 함수이고 왜 직선으로 가를 수 없는지는 [3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)에서 보았다. 이 장의 §4가 그 XOR을 layer를 쌓아 푼다.

> **표준과 관례** perceptron이 가리키는 것은 문서마다 다르다. Goodfellow 등은 perceptron을 weight를 학습하는 역사적 linear model로 쓴다 [@Goodfellow2016]. 같은 책에서 multilayer perceptron은 feedforward deep network와 같은 말이다 [@Goodfellow2016]. Google의 용어집은 perceptron을 입력의 weighted sum에 함수 하나를 적용해 값 하나를 내는 시스템으로 정의하고, 그 함수는 보통 ReLU·sigmoid·tanh 같은 nonlinear(비선형) 함수이며 perceptron이 곧 neural network의 neuron이라고 쓴다 [@Google2026]. 이 책은 계산 단위를 neuron이라 부르되, Goodfellow 등의 예와 결과를 다루는 곳에서는 원문대로 unit이라고도 쓴다. perceptron은 역사적 모델과 multilayer perceptron이라는 이름에만 쓴다.

## 2. layer: neuron을 나란히

같은 입력 $\mathbf{x}$를 neuron 여러 개가 받는다고 하자. neuron $j$의 weight vector를 $\mathbf{w}_j$, bias를 $b_j$라 하면 neuron마다 점수 $z_j = \mathbf{w}_j^\top\mathbf{x} + b_j$를 따로 낸다. $\mathbf{w}_j^\top$를 $j$번째 행으로 쌓으면 weight matrix $\mathbf{W}$가 되고, bias도 neuron마다 하나씩 모아 vector $\mathbf{b}$가 된다. 이렇게 같은 입력을 받아 나란히 계산하는 neuron의 묶음이 layer다. $\mathbf{W}\mathbf{x} + \mathbf{b}$처럼 matrix를 곱한 뒤 상수 vector를 더하는 변환을 affine transformation(아핀 변환)이라 한다. PyTorch의 `nn.Linear`라는 이름처럼 bias가 있는 이 계산도 흔히 linear라고 부르고, 이 책도 그렇게 부른다. Goodfellow 등도 vector에서 vector로 가는 affine transformation에는 bias가 vector 하나만큼 필요하다고 적는다 [@Goodfellow2016].

이 책은 layer에 번호 $\ell = 1, \dots, L$을 붙이고 입력을 $\mathbf{h}^{(0)} = \mathbf{x}$로 쓴다. layer $\ell$은 앞 layer의 출력 $\mathbf{h}^{(\ell-1)}$을 받아 다음을 계산한다.

$$\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)}, \qquad \mathbf{h}^{(\ell)} = \phi\big(\mathbf{z}^{(\ell)}\big)$$

$\mathbf{W}^{(\ell)}$는 shape `(out, in)`인 weight matrix로, 행 하나가 neuron 하나의 weight다. $\mathbf{b}^{(\ell)}$은 shape `(out,)`인 bias vector, $\mathbf{z}^{(\ell)}$은 activation function에 넣기 전의 값으로, pre-activation이라 부른다. $\mathbf{h}^{(\ell)}$은 그 layer의 출력이고, 이 값을 activation이라 부른다. $\phi$는 vector의 원소마다 따로 적용한다. Goodfellow 등도 activation function을 보통 원소마다 적용하는 함수로 고른다고 쓴다 [@Goodfellow2016]. 같은 책은 weight를 `(in, out)`으로 두고 $\mathbf{W}^\top\mathbf{x}$로 쓴다 [@Goodfellow2016]. 이 책의 $\mathbf{W}^{(\ell)}$은 그 transpose(전치)이고, [2.1장 §4.6](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#46-layer-하나-수식의-mathbfwmathbfx와-코드의-x--wt)의 `nn.Linear`와 같은 `(out, in)`이다.

코드에서는 입력 $B$개를 행으로 쌓은 `(B, in)` matrix `H`를 한 번에 계산한다. 2.1장 §4.6대로 `Z = H @ W.T + b`이고 결과는 `(B, out)`이다. neuron을 하나씩 계산해 이어 붙인 것과 같은지 확인한다.

```python
import torch

W = torch.tensor([[1.0, 2.0], [0.0, -1.0], [3.0, 1.0]])   # (out, in) = (3, 2), 행 하나가 neuron 하나
b = torch.tensor([0.5, 1.0, -2.0])                        # (out,)
X = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]])   # (B, in) = (4, 2)
Z_loop = torch.stack([X @ W[j] + b[j] for j in range(3)], dim=1)     # neuron마다 따로
Z = X @ W.T + b                                                       # layer 하나로
print(Z)
print(Z.shape, (Z - Z_loop).abs().max().item())
```

```text
tensor([[ 1.5000,  1.0000,  1.0000],
        [ 2.5000,  0.0000, -1.0000],
        [ 3.5000,  0.0000,  2.0000],
        [ 0.5000,  2.0000,  3.0000]])
torch.Size([4, 3]) 0.0
```

`Z`의 $j$번째 열이 neuron $j$의 점수다. 첫 행 $\mathbf{x} = [1, 0]$에서 neuron 0은 $1 \cdot 1 + 2 \cdot 0 + 0.5 = 1.5$를 냈다. 하나씩 계산한 것과의 최대 차이는 0.0이다. layer 하나는 neuron의 수만큼 dot product(내적)를 한 번에 하는 matrix multiplication(행렬 곱)이다.

이 layer처럼 모든 입력이 모든 neuron에 이어진 layer를 fully connected layer(완전 연결 층)라 한다. Goodfellow 등은 matrix $\mathbf{W}$로 나타내는 기본 layer에서는 모든 입력 unit이 모든 출력 unit과 이어진다고 쓴다 [@Goodfellow2016]. Google의 용어집은 같은 것을 dense layer라고도 부른다 [@Google2026]. PyTorch에서는 입력에 affine linear transformation을 적용하는 `nn.Linear`가 이 layer다 [@PyTorch2026]. Goodfellow 등은 뒤 장의 특수한 network가 연결을 줄여 parameter(파라미터)와 계산을 줄인다고 쓴다 [@Goodfellow2016]. 이미지를 다루는 그런 layer는 [5.1장](../part05-architectures/05-01-cnn.md)에서 본다.

**parameter 수.** layer 하나의 parameter 수는 2.1장 §4.6대로 weight의 행 × 열에 bias 수를 더한 것이다. 입력 784개, hidden neuron 128개, 출력 10개인 network는 다음과 같다.

| layer | weight shape | weight 수 | bias 수 | 합 |
|---|---|---|---|---|
| 1 (입력 → hidden) | `(128, 784)` | 100,352 | 128 | 100,480 |
| 2 (hidden → 출력) | `(10, 128)` | 1,280 | 10 | 1,290 |
| 모두 | | | | 101,770 |

첫 layer만의 100,480개는 2.1장 확인 문제 3의 답이다. weight가 거의 다를 차지하고, 첫 layer의 weight 수는 입력 크기 784에 비례한다. §6에서 PyTorch로 같은 수를 센다.

## 3. activation function

### 3.1 없으면 layer 하나와 같다

[2.1장 §6](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#6-심화-rank와-low-rank)에서 activation function이 없는 두 layer는 결합법칙으로 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$가 되어 weight matrix 하나와 같다고 보았다. bias가 있어도 같다.

$$\mathbf{W}^{(2)}\big(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}\big) + \mathbf{b}^{(2)} = \big(\mathbf{W}^{(2)}\mathbf{W}^{(1)}\big)\mathbf{x} + \big(\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}\big)$$

오른쪽은 weight가 $\mathbf{W}^{(2)}\mathbf{W}^{(1)}$, bias가 $\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$인 layer 하나다. 숫자로 확인한다.

```python
import torch

torch.manual_seed(0)
X = torch.randn(5, 3)                                   # (B, D) = (5, 3)
W1, b1 = torch.randn(4, 3), torch.randn(4)              # 첫 layer (4, 3)
W2, b2 = torch.randn(2, 4), torch.randn(2)              # 둘째 layer (2, 4)
two = (X @ W1.T + b1) @ W2.T + b2                       # activation function 없이 두 layer
W, b = W2 @ W1, W2 @ b1 + b2                            # 하나로 접은 layer (2, 3)
one = X @ W.T + b
print(W.shape, (two - one).abs().max().item())
relu = torch.relu(X @ W1.T + b1) @ W2.T + b2            # 사이에 ReLU를 넣으면
print((relu - one).abs().max().item())
```

```text
torch.Size([2, 3]) 9.5367431640625e-07
1.738698124885559
```

두 layer와 접은 layer 하나의 최대 차이는 $9.5 \times 10^{-7}$이다. 계산 순서가 달라 float32의 반올림이 조금 다를 뿐 같은 계산이다. 사이에 ReLU를 넣으면 같은 $\mathbf{W}$와 $\mathbf{b}$로는 1.74만큼 달라져, 위의 접기 식이 더는 성립하지 않는다. 다른 어떤 layer 하나로도 나타낼 수 없는 함수가 생긴다는 것은 §4.2의 XOR이 보인다.

Goodfellow 등도 XOR 예에서 hidden layer까지 linear이면 network 전체가 입력의 linear function으로 남는다고 보인다 [@Goodfellow2016]. 그래서 대부분의 neural network는 학습하는 parameter가 정하는 affine transformation 뒤에 activation function이라 부르는 고정된 nonlinear 함수를 둔다 [@Goodfellow2016]. 다만 모든 layer가 linear이면 network 전체가 linear일 뿐, 일부 layer가 linear인 것은 괜찮다 [@Goodfellow2016]. activation function 없는 두 layer로 weight 수를 줄이는 대신 rank(계수)가 낮은 변환만 나타내게 되는 것은 2.1장 §6에서 보았고, 9.4장의 low-rank adaptation(LoRA)이 이 성질을 쓴다.

### 3.2 sigmoid·tanh·ReLU

이 절은 activation function 셋을 본다. Goodfellow 등은 현대 neural network의 기본 권장을 $\max\{0, z\}$로 정의하는 rectified linear unit(ReLU)이라고 쓴다 [@Goodfellow2016]. ReLU가 나오기 전 대부분의 neural network는 logistic sigmoid $\sigma(z)$나 hyperbolic tangent $\tanh(z)$를 썼고, 둘은 $\tanh(z) = 2\sigma(2z) - 1$로 이어져 있다 [@Goodfellow2016].

| activation function | 식 | derivative | 값의 범위 |
|---|---|---|---|
| sigmoid | $\sigma(z) = 1/(1 + e^{-z})$ | $\sigma(z)\big(1 - \sigma(z)\big)$ | $(0, 1)$ |
| tanh | $\tanh(z) = (e^{z} - e^{-z})/(e^{z} + e^{-z})$ | $1 - \tanh^2(z)$ | $(-1, 1)$ |
| ReLU | $\max\{0, z\}$ | $z < 0$에서 0, $z > 0$에서 1 | $[0, \infty)$ |

sigmoid의 식과 $(0, 1)$ 범위, derivative $\sigma(1 - \sigma)$는 Goodfellow 등의 3장에 있다 [@Goodfellow2016]. sigmoid는 [2.3장 §8.4](../part02-math-and-tools/02-03-probability-statistics.md#84-class가-둘이면-sigmoid)에서 logit(로짓)을 확률로 바꾸는 함수로 보았다. tanh의 식은 PyTorch의 `nn.Tanh` 문서가 적는 것이다 [@PyTorch2026d]. tanh의 범위와 derivative는 $\tanh(z) = 2\sigma(2z) - 1$에서 바로 나온다. $\sigma$가 $(0, 1)$에 있으니 $2\sigma - 1$은 $(-1, 1)$에 있다. chain rule(연쇄 법칙)로 미분하면 $4\sigma(2z)\big(1 - \sigma(2z)\big)$이고, $\tanh = 2\sigma - 1$을 넣어 정리하면 $1 - \tanh^2$이다. ReLU의 derivative는 음수 쪽에서 0, 양수 쪽에서 1이다 [@Goodfellow2016].

ReLU는 $z = 0$에서 미분할 수 없다. 왼쪽 derivative는 0, 오른쪽은 1이고, 학습 소프트웨어는 보통 오류를 내는 대신 한쪽 값 하나를 돌려준다 [@Goodfellow2016]. PyTorch의 autograd 문서는 함수가 그 점에서 미분할 수 없고 국소적으로 convex이면 norm(노름)이 가장 작은 sub-gradient를 쓴다고 적는다 [@PyTorch2026]. sub-gradient는 미분할 수 없는 점에서 derivative 대신 쓰는 값으로, ReLU처럼 한 점에서 꺾인 1차원 convex 함수라면 그 점의 왼쪽 derivative와 오른쪽 derivative 사이의 값이다. $z = 0$에서 ReLU의 sub-gradient는 0과 1 사이의 값이고 그중 norm이 가장 작은 것은 0이다. 아래 코드가 그 값을 보여 준다. Goodfellow 등은 그래도 실제로 gradient descent(경사 하강법)가 충분히 잘 동작하며, hidden unit activation function의 미분할 수 없는 점은 안전하게 무시할 수 있다고 쓴다 [@Goodfellow2016]. 학습이 보통 gradient(기울기)가 정확히 0인 점에 닿지 않는다는 것이 까닭의 하나다 [@Goodfellow2016].

```python
import torch

z = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
for name, f in [("sigmoid", torch.sigmoid), ("tanh", torch.tanh), ("relu", torch.relu)]:
    h = f(z)
    (g,) = torch.autograd.grad(h.sum(), z)              # 원소마다의 derivative
    print(name, h.detach().numpy().round(4), g.numpy().round(4))
s, t = torch.sigmoid(z).detach(), torch.tanh(z).detach()
print((s * (1 - s)).numpy().round(4), (1 - t ** 2).numpy().round(4))
print("gelu", torch.nn.functional.gelu(z).detach().numpy().round(4))
```

```text
sigmoid [0.1192 0.5    0.8808] [0.105 0.25  0.105]
tanh [-0.964  0.     0.964] [0.0707 1.     0.0707]
relu [0. 0. 2.] [0. 0. 1.]
[0.105 0.25  0.105] [0.0707 1.     0.0707]
gelu [-0.0455  0.      1.9545]
```

`torch.autograd.grad`는 [2.5장 §4](../part02-math-and-tools/02-05-pytorch-basics.md#4-autograd)의 autograd로 derivative를 구한다. 원소마다 따로 적용하는 함수라 출력의 합을 미분하면 원소마다의 derivative가 나온다. 넷째 줄은 표의 derivative 식으로 직접 계산한 값이고, autograd의 값과 같다. ReLU는 $z = 0$에서 0을 냈다.

![sigmoid·tanh·ReLU·GELU의 값과 sigmoid·tanh·ReLU의 derivative](../figures/04-02-activations.svg)

그림: 위는 $z$가 −4에서 4일 때 activation function의 값, 아래는 sigmoid·tanh·ReLU의 derivative다. 점선은 §3.3의 GELU이고 값만 그렸다.

**sigmoid와 tanh는 saturate한다.** 그림 아래 그래프에서 sigmoid의 derivative는 $z = 0$에서 가장 커도 0.25이고, tanh는 1이다. 둘 다 $|z|$가 커지면 0에 가까워진다. Goodfellow 등은 sigmoid 계열 unit이 정의역 대부분에서 saturate한다고 쓴다 [@Goodfellow2016]. $z$가 매우 크면 높은 값에, 매우 작으면 낮은 값에 붙어 버리고, $z$가 0 근처일 때만 입력에 크게 반응한다 [@Goodfellow2016]. 이 넓은 saturation은 gradient를 쓰는 학습을 매우 어렵게 할 수 있어서, feedforward network의 hidden unit으로 쓰는 것은 이제 권하지 않는다 [@Goodfellow2016]. 까닭은 [2.2장 §4.1](../part02-math-and-tools/02-02-derivatives-gradients.md#41-이어-붙인-함수의-derivative는-곱이다)의 chain rule에서 나온다. $h = \phi(z)$, $z = \mathbf{w}^\top\mathbf{x} + b$이면 $\partial h / \partial \mathbf{w} = \phi'(z)\,\mathbf{x}$라, 이 unit 앞 weight의 gradient에는 언제나 $\phi$의 derivative $\phi'(z)$가 곱해진다. $\phi'(z)$가 0에 가까우면 gradient도 0에 가까워 그 weight가 거의 바뀌지 않는다. 이 곱이 layer마다 거듭될 때의 일은 [4.3장 §7](04-03-backpropagation.md#7-곱으로-전해지는-gradient)과 [4.7장 §3](04-07-training-stability.md#3-vanishingexploding-gradient와-꺼진-relu-unit)에서 본다. sigmoid 계열을 꼭 써야 하면 tanh가 보통 logistic sigmoid보다 낫다 [@Goodfellow2016]. $\tanh(0) = 0$이고 $\sigma(0) = 1/2$이라 tanh가 0 근처에서 입력을 그대로 내보내는 함수에 더 가깝기 때문이다 [@Goodfellow2016].

**ReLU가 기본인 까닭.** Goodfellow 등은 ReLU가 hidden unit의 훌륭한 기본 선택이라고 쓴다 [@Goodfellow2016]. 까닭은 ReLU가 linear function과 매우 비슷하다는 데 있다. 다른 점은 정의역의 절반에서 0을 낸다는 것뿐이고, 그래서 unit이 active일 때는 derivative가 크게 유지된다 [@Goodfellow2016]. derivative가 클 뿐 아니라 일정하다. active인 곳에서 derivative는 언제나 1이고, 2차 derivative는 거의 모든 곳에서 0이다 [@Goodfellow2016]. 같은 책은 ReLU가 linear에 가까워서, linear model을 gradient 기반 optimization(최적화)으로 다루기 쉽게 하는 성질과 generalization(일반화)을 잘 하게 하는 성질을 많이 보존한다고 설명한다 [@Goodfellow2016]. Glorot 등은 ReLU를 쓴 network가 $z = 0$에서 매끄럽지 않게 꺾이고(원문의 hard non-linearity) 미분할 수 없는데도 tanh network와 같거나 더 나은 성능을 냈다고 보고했다 [@Glorot2011]. 이 비교는 그 논문의 image와 sentiment 분석 실험에서 나온 것이다.

ReLU에도 약점이 있다. activation이 0인 예제에서는 그 unit이 gradient로 배울 수 없다 [@Goodfellow2016]. ReLU를 고친 여러 함수(leaky ReLU 등)는 모든 곳에서 gradient를 받게 만든다 [@Goodfellow2016]. 이 약점이 학습에서 어떻게 드러나는지는 [4.7장 §3](04-07-training-stability.md#3-vanishingexploding-gradient와-꺼진-relu-unit)에서 본다. 어떤 hidden unit이 가장 잘 될지 미리 맞히기는 보통 불가능해서, unit을 바꿔 학습하고 validation set(검증 세트)에서 평가해 보는 시행착오로 고른다 [@Goodfellow2016].

### 3.3 GELU와 output layer

GELU는 ReLU와 비슷한 모양이지만 0 근처에서 매끄러운 activation function이다. Hendrycks·Gimpel은 Gaussian error linear unit(GELU)을 $z\Phi(z)$로 정의한다 [@Hendrycks2016]. $\Phi$는 standard normal distribution(표준 정규 분포)의 cumulative distribution function(누적 분포 함수)이다 [@Hendrycks2016]. ReLU가 입력을 부호에 따라 통과시키거나 막는 것과 달리, GELU는 입력에 $\Phi(z)$를 곱해, 값이 클수록 더 많이 통과시킨다 [@Hendrycks2016]. 위 코드의 $\mathrm{GELU}(2) = 2\Phi(2) = 1.9545$와 $\mathrm{GELU}(-2) = -0.0455$가 그 모양이다. PyTorch의 `nn.GELU`는 기본값 `approximate='none'`에서 이 식을 계산하고, `approximate='tanh'`면 tanh를 쓴 어림식을 쓴다 [@PyTorch2026d]. GELU는 [5.6장 §2.3](../part05-architectures/05-06-transformer.md#23-크기와-activation-function)의 Transformer에서 다시 나온다.

activation function은 hidden layer에 둔다. 이 장에서 classification(분류)을 하는 network는 output layer에 activation function을 두지 않고 logit을 낸다. PyTorch 튜토리얼도 network의 마지막 linear layer가 $-\infty$에서 $\infty$ 사이의 값인 logit을 돌려주고, 확률이 필요하면 softmax(소프트맥스)에 넘긴다고 설명한다 [@PyTorch2026d]. output layer에 sigmoid를 쓰는 것도 알맞은 loss(손실)가 sigmoid의 saturation을 상쇄하면 gradient 학습과 잘 맞는다 [@Goodfellow2016]. 이 장은 logit에서 바로 binary cross-entropy(이진 교차 엔트로피)를 계산한다. sigmoid에는 $1 - \sigma(z) = \sigma(-z)$라는 성질이 있다 [@Goodfellow2016]. 그래서 class 1의 확률 $q = \sigma(z)$에 대해 $\log q = \log\sigma(z)$이고 $\log(1 - q) = \log\sigma(-z)$다. 코드는 이 두 log를 `F.logsigmoid`로 계산한다. loss가 왜 logit을 받는지와 PyTorch loss 함수에 무엇을 넘기는지는 [4.4장 §3](04-04-loss-functions.md#3-classification-logit을-받는-loss)에서 본다.

> **핵심** activation function이 없으면 layer를 쌓아도 layer 하나와 같다. hidden layer에는 ReLU를 기본으로 쓰고, sigmoid와 tanh는 넓게 saturate해 derivative가 0에 가까워진다. 이 장의 output layer는 logit을 내고, sigmoid는 loss 안에서 계산한다.

## 4. 쌓기: multilayer perceptron

### 4.1 식과 이름

§2의 layer를 차례로 이으면 multilayer perceptron이 된다. Goodfellow 등은 deep feedforward network를 feedforward neural network 또는 multilayer perceptron(MLP)이라고도 부르며 deep learning(딥러닝)의 전형적인 모델이라고 쓴다 [@Goodfellow2016]. feedforward라는 이름은 정보가 입력에서 중간 계산을 거쳐 출력으로 한 방향으로만 흐르고, 출력이 모델 자신에게 다시 들어가는 feedback 연결이 없기 때문에 붙었다 [@Goodfellow2016]. feedback 연결을 더한 recurrent neural network(RNN, 순환 신경망)는 [5.3장](../part05-architectures/05-03-rnn.md#2-rnn-cell)에서 본다.

network는 여러 함수를 이은 합성 함수다. 함수 셋을 이은 $f(\mathbf{x}) = f^{(3)}(f^{(2)}(f^{(1)}(\mathbf{x})))$에서 $f^{(1)}$을 첫째 layer, $f^{(2)}$를 둘째 layer라 부르고, 이 사슬의 길이가 모델의 depth(깊이)다 [@Goodfellow2016]. 마지막 layer는 output layer다 [@Goodfellow2016]. 학습 데이터는 output layer가 낼 값만 직접 정해 주고 그 앞 layer들이 낼 값은 보여 주지 않으므로, 그런 layer를 hidden layer라 부른다 [@Goodfellow2016]. hidden layer의 차원이 모델의 width(너비)를 정한다 [@Goodfellow2016].

이 책의 기호로 $L$개의 layer를 쌓은 MLP는 다음과 같다. $\mathbf{h}^{(0)} = \mathbf{x}$에서 시작해 $\ell = 1, \dots, L - 1$에 대해 hidden layer를 계산한다.

$$\mathbf{h}^{(\ell)} = \phi\big(\mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)}\big)$$

이 장의 output layer는 activation function 없이 logit을 낸다.

$$\mathbf{z}^{(L)} = \mathbf{W}^{(L)}\mathbf{h}^{(L-1)} + \mathbf{b}^{(L)}$$

Goodfellow 등도 layer를 사슬로 잇는 구조를 같은 모양으로 쓴다(weight만 transpose) [@Goodfellow2016]. 이 장은 MLP를 크기만 늘어놓아 부른다. 2-16-1은 입력 2개, hidden layer 하나에 neuron 16개, 출력 1개다. hidden 크기는 `D_h`로 쓴다. 입력에서 출력 쪽으로 이 식을 한 번 따라가는 계산이 forward pass(순전파)다. Goodfellow 등은 입력 $\mathbf{x}$에서 출력 $\hat{\mathbf{y}}$까지 정보가 network를 앞으로 흐르는 이 계산을 forward propagation이라 부르고, 학습 중에는 scalar loss $J$를 낼 때까지 이어진다고 쓴다 [@Goodfellow2016].

### 4.2 손 계산: XOR 네 점을 푸는 2-2-1 network

Goodfellow 등은 6장 첫머리에서 XOR 네 점 $\{(0, 0), (0, 1), (1, 0), (1, 1)\}$만 맞히면 되는 문제를 푼다 [@Goodfellow2016]. generalization은 다루지 않고 네 점으로 모두 학습하며, 식을 단순하게 하려고 regression(회귀) 문제로 보고 mean squared error(MSE, 평균 제곱 오차)를 쓴다 [@Goodfellow2016]. 같은 책은 실제 응용에서 MSE가 binary data에 보통 알맞은 loss가 아니라고 덧붙인다 [@Goodfellow2016]. linear model을 이 네 점에 맞추면 모든 곳에서 0.5를 낸다는 것은 [3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)에서 보았다. linear model은 $x_2$에 곱하는 weight가 하나로 고정되어 있어서, $x_1$의 값에 따라 $x_2$의 효과를 바꿀 수 없다 [@Goodfellow2016]. $x_1 = 0$일 때는 $x_2$가 커지면 출력이 커져야 하고, $x_1 = 1$일 때는 작아져야 한다 [@Goodfellow2016].

Goodfellow 등은 hidden unit 두 개짜리 hidden layer 하나를 둔 network로 이 문제를 푼다 [@Goodfellow2016]. activation function은 ReLU이고, 같은 책이 제시하는 해를 이 책의 표기로 옮기면 다음과 같다 [@Goodfellow2016].

$$\mathbf{W}^{(1)} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}, \quad \mathbf{b}^{(1)} = \begin{bmatrix} 0 \\ -1 \end{bmatrix}, \quad \mathbf{W}^{(2)} = \begin{bmatrix} 1 & -2 \end{bmatrix}, \quad b^{(2)} = 0$$

$\mathbf{W}^{(1)}$은 `(D_h, D)` = `(2, 2)`, $\mathbf{W}^{(2)}$는 `(1, 2)`다. Goodfellow 등의 표기로는 hidden layer의 weight $\mathbf{W}$, bias $\mathbf{c}$, 출력 weight $\mathbf{w}$, 출력 bias $b$다. 이 책의 $\mathbf{W}^{(1)}$은 그 $\mathbf{W}$의 transpose이지만 원소가 모두 1이라 값이 같고, $\mathbf{W}^{(2)}$는 $\mathbf{w}^\top$다.

$(1, 0)$을 손으로 넣어 본다. $\mathbf{z}^{(1)} = [1 + 0 + 0,\ 1 + 0 - 1] = [1, 0]$이고, ReLU를 거친 $\mathbf{h}^{(1)}$도 $[1, 0]$이다. 출력은 $1 \cdot 1 + (-2) \cdot 0 + 0 = 1$이다. 네 점을 모두 넣으면 다음 표가 된다. $\mathbf{z}^{(1)}$, $\mathbf{h}^{(1)}$, 출력의 세 열은 Goodfellow 등이 네 점을 한 matrix로 쌓아 한꺼번에 계산해 보인 값과 같다 [@Goodfellow2016].

| $\mathbf{x}$ | XOR | $\mathbf{z}^{(1)} = \mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}$ | $\mathbf{h}^{(1)} = \mathrm{ReLU}(\mathbf{z}^{(1)})$ | 출력 $\mathbf{W}^{(2)}\mathbf{h}^{(1)} + b^{(2)}$ |
|---|---|---|---|---|
| $(0, 0)$ | 0 | $[0, -1]$ | $[0, 0]$ | 0 |
| $(0, 1)$ | 1 | $[1, 0]$ | $[1, 0]$ | 1 |
| $(1, 0)$ | 1 | $[1, 0]$ | $[1, 0]$ | 1 |
| $(1, 1)$ | 0 | $[2, 1]$ | $[2, 1]$ | 0 |

```python
import numpy as np
import torch

W1 = torch.tensor([[1.0, 1.0], [1.0, 1.0]])             # (D_h, D) = (2, 2)
b1 = torch.tensor([0.0, -1.0])
W2, b2 = torch.tensor([[1.0, -2.0]]), torch.tensor([0.0])   # (1, D_h), (1,)
net = lambda X: torch.relu(X @ W1.T + b1) @ W2.T + b2
X4 = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
print(X4 @ W1.T + b1)                                   # Z1
print(torch.relu(X4 @ W1.T + b1))                       # H
print(net(X4).squeeze(1))                               # 출력
rng = np.random.default_rng(0)                          # 3.9 §3의 연속 XOR, seed 0
X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
y = (X[:, 0] * X[:, 1] < 0).float()
pred = (net(X[200:]).squeeze(1) > 0.5).float()          # 0.5보다 크면 class 1
print(round((pred == y[200:]).float().mean().item(), 3))
```

```text
tensor([[ 0., -1.],
        [ 1.,  0.],
        [ 1.,  0.],
        [ 2.,  1.]])
tensor([[0., 0.],
        [1., 0.],
        [1., 0.],
        [2., 1.]])
tensor([0., 1., 1., 0.])
0.379
```

앞의 세 출력이 표와 같다. 네 점 모두에 정답을 냈다 [@Goodfellow2016].

![XOR 네 점의 입력 공간과 hidden 공간, 그리고 학습한 2-16-1 MLP의 decision region](../figures/04-02-xor.svg)

그림: ①은 네 점과 hidden unit 두 개가 꺾이는 선 $x_1 + x_2 = 0$, $x_1 + x_2 = 1$이다. ②는 같은 네 점의 hidden 출력 $\mathbf{h}^{(1)}$이다. ③은 §4.3에서 학습한 2-16-1 MLP(seed 0)가 class 1로 예측한 영역(주황)과 test 점 300개다.

그림 ①②가 이 network가 하는 일을 보여 준다. ReLU 앞의 $\mathbf{z}^{(1)}$에서는 네 점이 직선 $z_2 = z_1 - 1$ 위에 있고, 그 직선을 따라 출력이 0에서 1로 올랐다가 다시 0으로 내려와야 해서 linear model로는 풀 수 없다 [@Goodfellow2016]. ReLU를 거친 $\mathbf{h}^{(1)}$에서는 네 점이 더는 한 직선 위에 있지 않다 [@Goodfellow2016]. 출력이 1이어야 하는 $(0, 1)$과 $(1, 0)$은 hidden 공간의 한 점 $[1, 0]$으로 모이고, output layer는 $h_1$에 대해 커지고 $h_2$에 대해 작아지는 linear function으로 두 class를 가른다 [@Goodfellow2016]. 그림 ②의 직선 $h_1 - 2h_2 = 0.5$가 출력 0.5인 경계다.

이 해는 손으로 따라가기 좋게 고른 것이다. Goodfellow 등은 이 해가 loss의 global minimum(전역 최솟값)이라 gradient descent가 여기로 갈 수도 있지만, 같은 일을 하는 다른 해도 있고 어디로 가는지는 parameter의 초기값에 달려 있으며, 실제 gradient descent는 이렇게 깔끔한 정수 해를 보통 찾지 않는다고 쓴다 [@Goodfellow2016].

**두 XOR은 다른 문제다.** Goodfellow 등의 XOR은 0과 1로 된 네 점을 MSE로 맞추는 regression이다. [3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)의 XOR은 정사각형 $[-1, 1]^2$에서 고르게 뽑은 점에 $x_1x_2 < 0$이면 class 1을 주는 classification이다. 둘은 이렇게 이어진다. 네 점의 좌표를 $2x - 1$로 옮기면 $(\pm 1, \pm 1)$이 되고, 그 네 점에 3.9장의 규칙을 적용하면 XOR과 같은 class가 나온다. 0을 음수 쪽, 1을 양수 쪽으로 보면 3.9장의 데이터는 XOR을 연속값으로 넓힌 것이다. 그러나 위의 weight는 원래 좌표의 네 점에 맞춘 것이다. 코드의 마지막 줄은 같은 weight를 3.9장의 test 점 1000개에 넣고 출력이 0.5보다 크면 class 1로 본 accuracy이고, 0.379다.

출력을 보면 까닭이 보인다. 두 hidden unit은 모두 $s = x_1 + x_2$만 본다. 출력은 $s < 0$에서 0, $0 \le s \le 1$에서 $s$, $s > 1$에서 $2 - s$이고, 0.5보다 큰 곳은 $0.5 < s < 1.5$인 대각선 띠다. 3.9장의 데이터에서 class 1은 둘째와 넷째 사분면이므로 이 띠와 맞지 않는다. 3.9장의 데이터는 weight를 학습해서 풀어야 한다.

### 4.3 학습: 3.9장의 XOR을 feature 없이

3.9장 §3과 같은 데이터를 쓴다. NumPy 생성기에 seed를 주고 정사각형 $[-1, 1]^2$에서 1,200점을 뽑아, 앞 200개로 학습하고 뒤 1000개로 잰다. 모델은 2-16-1 MLP이고 hidden layer는 ReLU, 출력은 logit 하나다. 초기값은 PyTorch `nn.Linear`의 기본값과 같은 distribution(분포)에서 뽑는다. `nn.Linear`는 weight와 bias를 모두 $U(-\sqrt{k}, \sqrt{k})$, $k = 1/\text{in}$에서 뽑는다 [@PyTorch2026]. 초기값을 어떻게 고르는지는 [4.7장 §4](04-07-training-stability.md#4-초기화)에서 본다. loss는 §3.3대로 logit에서 계산한 binary cross-entropy이고, 학습 200개를 한 batch(배치)로 써서 2000 step 고친다. learning rate(학습률) 0.5와 step 수는 3.9장의 logistic regression과 같은 값으로 정해 두었다.

parameter를 고치는 일은 이 장부터 PyTorch의 optimizer(옵티마이저) 객체에 맡긴다. `torch.optim.SGD`는 고칠 parameter를 담은 iterable과 learning rate를 받아 만든다 [@PyTorch2026c]. momentum(모멘텀)과 weight decay(가중치 감쇠)가 기본값 0이면 그 update는 $\boldsymbol{\theta}_t \leftarrow \boldsymbol{\theta}_{t-1} - \eta\nabla_{\boldsymbol{\theta}} J_t(\boldsymbol{\theta}_{t-1})$다 [@PyTorch2026d]. $t$는 step 번호, $\boldsymbol{\theta}_t$는 step $t$를 마친 뒤의 parameter 전체, $\eta$는 learning rate, $J_t$는 step $t$에서 잰 batch 평균 loss다. PyTorch 문서는 learning rate를 $\gamma$로, 줄일 objective를 $f$로 쓴다 [@PyTorch2026d]. step 번호를 떼면 [3.1장 §3.1](../part03-ml-basics/03-01-model-loss-optimization.md#31-update-rule)의 update rule(갱신 규칙) $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla_{\boldsymbol{\theta}} J$와 같으니, 그 update rule을 코드 객체로 만든 것이다. stochastic gradient descent(SGD, 확률적 경사 하강법)라는 이름의 뜻과 다른 update rule은 [4.5장](04-05-optimizers-learning-rate.md)에서 본다.

training loop(학습 루프)는 step마다 세 줄을 부른다. 이 책에서 세 줄을 실제로 돌리는 것은 여기가 처음이다.

| 줄 | 하는 일 |
|---|---|
| `opt.zero_grad()` | 앞 step의 `.grad`를 비운다. `.grad`는 `backward()`마다 더해지기 때문이다([2.5장 §4.4](../part02-math-and-tools/02-05-pytorch-basics.md#44-grad는-더해진다)) |
| `loss.backward()` | loss에서 parameter마다의 gradient를 구해 `.grad`에 둔다. 그 원리인 backpropagation(역전파)은 [4.3장](04-03-backpropagation.md)에서 본다 |
| `opt.step()` | `.grad`로 parameter를 한 번 고친다. gradient를 `backward()`로 구한 뒤에 부른다 [@PyTorch2026c] |

`step()`은 기본 설정에서 `torch.no_grad()` 안에서 실행된다 [@PyTorch2026d]. parameter를 고치는 계산 자체는 graph에 기록하지 않는다는 뜻이다([2.5장 §4.5](../part02-math-and-tools/02-05-pytorch-basics.md#45-gradient가-필요-없을-때-no_grad와-detach)). PyTorch 문서의 예는 `zero_grad()`를 forward 앞에 둔다 [@PyTorch2026c]. 아래 코드는 forward와 loss 뒤에 두었는데, `backward()`보다 앞이면 결과는 같다.

```python
import numpy as np
import torch
import torch.nn.functional as F

rng = np.random.default_rng(0)                          # 3.9 §3과 같은 데이터, seed 0
X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
y = (X[:, 0] * X[:, 1] < 0).float()                     # 앞 200개 학습, 뒤 1000개 test
torch.manual_seed(0)
u = lambda *shape, n: torch.empty(*shape).uniform_(-n ** -0.5, n ** -0.5).requires_grad_()
W1, b1, W2, b2 = u(16, 2, n=2), u(16, n=2), u(1, 16, n=16), u(1, n=16)   # n: 입력 수
f = lambda X: (torch.relu(X @ W1.T + b1) @ W2.T + b2).squeeze(1)   # 2-16-1 MLP, logit (B,)
bce = lambda z, t: -(t * F.logsigmoid(z) + (1 - t) * F.logsigmoid(-z)).mean()
opt = torch.optim.SGD([W1, b1, W2, b2], lr=0.5)         # momentum 0
for step in range(2000):
    loss = bce(f(X[:200]), y[:200])                     # forward pass와 batch 평균 loss
    opt.zero_grad()                                     # .grad를 비운다
    loss.backward()                                     # gradient를 구한다(원리는 4.3장)
    opt.step()                                          # parameter를 한 번 고친다
acc = ((f(X[200:]) > 0).float() == y[200:]).float().mean()
print(round(loss.item(), 4), round(acc.item(), 3))
```

```text
0.032 0.98
```

parameter는 tensor(텐서) 넷이다. `u`는 shape와 입력 수 `n`을 받아 $U(-1/\sqrt{n}, 1/\sqrt{n})$에서 값을 뽑고 `requires_grad`를 켠다. 첫 출력은 마지막 step에서 잰 train loss이고, 학습 전의 loss는 0.6838이었다. 모든 예측이 0.5일 때의 $\log 2 = 0.6931$에 가깝다. test accuracy는 0.98이다. logit이 0보다 크면 class 1로 보았고, 이것은 확률 0.5를 threshold(임곗값)로 쓴 것과 같다.

같은 설정을 seed 0~4로 돌리면 test accuracy가 0.974~0.989다. 3.9장의 logistic regression과 나란히 놓는다. 데이터, learning rate, step 수가 같다.

| 모델 | 입력 | test accuracy(seed 0~4) |
|---|---|---|
| logistic regression | $x_1, x_2$ | 0.453~0.637 |
| logistic regression | $x_1, x_2$와 사람이 만든 $x_1x_2$ | 0.944~0.988 |
| 2-16-1 MLP(ReLU) | $x_1, x_2$ | 0.974~0.989 |

3.9장에서는 seed가 데이터만 정했고 초기값은 언제나 0이었다. 이 장의 seed는 데이터와 초기값을 함께 정한다. logistic regression의 두 줄은 3.9장의 값이고, 이 장에서 같은 코드를 다시 돌려 같은 값을 얻었다. MLP는 곱 feature를 받지 않고도 그 feature를 준 logistic regression과 비슷한 accuracy를 냈다. 다만 parameter 수는 다르다. logistic regression은 weight와 bias를 합쳐 3개나 4개이고, 2-16-1 MLP는 65개다. 그림 ③의 decision region은 두 좌표축을 따라 네 사분면을 가른다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, NumPy 2.5.5, CPU thread 6개, float32이고, 새 프로세스로 두 번 돌려 출력이 같았다. 다섯 seed와 다른 hidden 크기를 함께 돌리는 코드는 [`book/code/part04/04-02-neurons-mlp/`](../code/part04/04-02-neurons-mlp/README.md)에 있다.

## 5. 층을 쌓으면 무엇이 좋아지나

### 5.1 hidden layer가 feature를 배운다

output layer만 떼어 보면 hidden 출력 $\mathbf{h}^{(1)}$을 입력으로 받는 logistic regression이다. 그래서 hidden 공간에서 decision boundary는 hyperplane(초평면) $\mathbf{W}^{(2)}\mathbf{h}^{(1)} + b^{(2)} = 0$ 하나다. [3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)에서 곱 feature를 더했을 때도 feature 공간 $(x_1, x_2, x_1x_2)$의 경계는 평면 하나였고, 원래 평면으로 돌아오면 두 좌표축이었다. 구조가 같다. 다른 것은 feature를 누가 만들었느냐다. 3.9장에서는 사람이 $x_1x_2$를 만들었고, MLP에서는 $\mathbf{h}^{(1)} = \mathrm{ReLU}(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)})$의 weight를 학습이 정했다.

학습한 2-16-1 MLP(seed 0)의 logit을 몇 점에서 보면 곱 feature와 닮았다.

| 점 | $x_1x_2$ | logit |
|---|---|---|
| $(0.5, 0.5)$ | 0.25 | −20.25 |
| $(0.5, -0.5)$ | −0.25 | 18.86 |
| $(-0.5, 0.5)$ | −0.25 | 21.79 |
| $(-0.5, -0.5)$ | 0.25 | −19.2 |
| $(0.5, 0.05)$ | 0.025 | −1.56 |
| $(0.05, 0.5)$ | 0.025 | −2.66 |

logit의 부호는 $x_1x_2$와 반대이고, 축에 가까워 $x_1x_2$가 작은 점에서는 logit의 크기도 작다. 3.9장에서 곱 feature를 받은 logistic regression의 점수는 거의 $-16.33\,x_1x_2$였다. MLP는 $x_1x_2$를 받지 않았지만 비슷하게 행동하는 함수를 hidden layer로 만들었다.

Goodfellow 등은 이것을 representation(표현)을 고르는 세 가지 길로 정리한다. 입력을 feature로 바꾸는 함수를 아주 일반적인 것으로 쓰거나, 사람이 손으로 설계하거나, 학습한다 [@Goodfellow2016]. 첫째 길의 예는 radial basis function kernel을 쓰는 kernel machine이 암묵적으로 쓰는 무한 차원의 feature다 [@Goodfellow2016]. 이런 feature는 차원이 충분히 높으면 학습 데이터를 언제나 맞출 수 있지만 generalization은 나쁜 경우가 많다 [@Goodfellow2016]. kernel machine은 이 책에서 다루지 않는다. deep learning의 전략은 세 번째이고, 세 길 가운데 이것만 학습 문제의 convexity를 포기한다 [@Goodfellow2016]. 3.9장의 곱 feature는 둘째 길, 이 장의 hidden layer는 셋째 길이다. XOR 예에서 feature 공간을 배우는 목적은 training set(학습 세트)을 맞출 만큼 capacity(용량)를 키우는 것뿐이지만, 더 현실적인 응용에서는 배운 representation이 generalization에도 도움이 될 수 있다 [@Goodfellow2016].

포기한 것도 있다. neural network의 nonlinearity 때문에 실제로 쓰는 loss 대부분이 convex가 아니게 되고, 그래서 반복하는 gradient 기반 optimizer로 학습한다 [@Goodfellow2016]. convex가 아닌 loss에 SGD를 쓰면 수렴이 보장되지 않고 초기 parameter 값에 민감하다 [@Goodfellow2016]. [3.1장 §3.4](../part03-ml-basics/03-01-model-loss-optimization.md#34-왜-한-번에-풀지-않고-반복하나)에서 본 대로, convex가 아니면 local minimum(지역 최솟값)이 global minimum이 아닐 수 있다. 다음 절의 실험이 이 민감함을 보여 준다.

### 5.2 hidden 크기와 activation function을 바꾸면

같은 데이터와 같은 학습 설정에서 hidden 크기 `D_h`만 바꿔 seed 0~4로 돌렸다. 설정은 실행 전에 정해 두었다.

| `D_h` | test accuracy(데이터·초기값 seed 0, 1, 2, 3, 4) | 평균 ± standard deviation(표준편차) | train accuracy(같은 seed) |
|---|---|---|---|
| 2 | 0.826, 0.660, 0.725, 0.680, 0.490 | 0.676 ± 0.122 | 0.780, 0.650, 0.770, 0.690, 0.520 |
| 4 | 0.956, 0.978, 0.973, 0.842, 0.986 | 0.947 ± 0.060 | 0.980, 0.985, 0.975, 0.865, 0.985 |
| 8 | 0.825, 0.825, 0.987, 0.842, 0.986 | 0.893 ± 0.086 | 0.785, 0.805, 0.995, 0.865, 0.985 |
| 16 | 0.980, 0.974, 0.989, 0.980, 0.984 | 0.981 ± 0.006 | 0.995, 0.995, 0.995, 1.000, 0.980 |
| 32 | 0.979, 0.978, 0.989, 0.980, 0.985 | 0.982 ± 0.005 | 0.995, 1.000, 1.000, 1.000, 0.985 |

standard deviation은 seed 수 − 1로 나눈 값이다. 읽을 것은 둘이다.

- **좁으면 seed에 따라 갈린다.** `D_h` = 8에서 seed 2와 4는 0.986~0.987이었지만 seed 0과 1은 0.825, seed 3은 0.842에서 끝났다. 이때 train accuracy도 0.785~0.865였다. test에서만 나빠진 overfitting(과적합)이 아니라, 2000 step 뒤에도 학습 데이터를 다 맞추지 못한 경우다. `D_h` = 4의 seed 3도 같았다. 표에서 `D_h` = 4의 평균이 8보다 높은 것도, train accuracy가 0.9 아래에서 끝난 seed가 4에서는 하나, 8에서는 셋이었기 때문이다. seed 다섯 개로는 두 크기의 순서를 말할 수 없다. seed는 데이터와 초기값을 함께 바꾸므로, 데이터를 seed 0으로 고정하고 초기값의 seed만 0~4로 바꿔 다시 돌렸다. `D_h` = 8에서 초기값 seed 0과 1은 test accuracy 0.825와 0.831(train accuracy 0.785와 0.870)에서 끝났고, 초기값 seed 2~4는 0.979~0.981이었다. 같은 데이터에서도 초기값에 따라 결과가 갈린 것이다. 같은 조건의 `D_h` = 16은 다섯 초기값 모두 0.973~0.980이었다. 멈춘 초기값 seed가 꺼진 ReLU unit, 곧 학습 예제 모두에서 0을 내는 unit 때문에 멈췄는지는 [4.7장 §3.3](04-07-training-stability.md#33-꺼진-relu-unit)에서 다시 잰다.
- **넓으면 흔들림이 줄었다.** `D_h` = 16과 32는 다섯 seed 모두 0.974~0.989였다. `D_h` = 2는 0.490~0.826이었다. 네 점 XOR을 푼 2-2-1과 같은 크기이지만, 이 설정에서는 3.9장의 데이터를 풀지 못했다. 그 크기로 이 데이터를 나타낼 수 없어서인지 학습이 찾지 못해서인지는 이 실험으로 가리지 않았다.

이 표는 설명을 위해 test accuracy를 나란히 놓은 것이다. 실제로 `D_h`를 고를 때는 test set(테스트 세트)이 아니라 validation set으로 고른다([3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)). Goodfellow 등도 task(과제)에 맞는 architecture(구조)는 validation set error를 보며 실험으로 찾아야 한다고 쓴다 [@Goodfellow2016].

hidden activation function만 바꾼 결과도 있다(`D_h` = 16, seed 0~4).

| hidden activation function | test accuracy 범위 | 평균 ± standard deviation | 끝 train loss 범위 |
|---|---|---|---|
| ReLU | 0.974~0.989 | 0.981 ± 0.006 | 0.0270~0.0503 |
| tanh | 0.950~0.974 | 0.967 ± 0.010 | 0.0431~0.0638 |
| sigmoid | 0.914~0.950 | 0.934 ± 0.013 | 0.1201~0.1622 |

같은 2000 step에서 seed마다 train loss가 ReLU, tanh, sigmoid 순으로 작았다. §3.2에서 본 Goodfellow 등의 권장(hidden unit에는 ReLU, sigmoid 계열을 써야 하면 tanh)과 같은 순서다. 다만 learning rate와 step 수를 activation function마다 맞추지 않았으므로, 이 표는 이 설정에서의 비교일 뿐이다.

### 5.3 universal approximation theorem

hidden layer 하나로 어디까지 할 수 있을까. Goodfellow 등은 universal approximation theorem을 이렇게 옮긴다. linear output layer와, logistic sigmoid처럼 양쪽으로 saturate하는 activation function을 쓴 hidden layer를 적어도 하나 가진 feedforward network는, hidden unit이 충분히 많으면 유한 차원 공간 사이의 Borel measurable function을 원하는 만큼 작은(0보다 큰) 오차로 근사할 수 있다 [@Goodfellow2016]. 같은 책은 이 정리를 Hornik 등(1989)과 Cybenko(1989)의 것으로 소개한다 [@Goodfellow2016]. 이 책의 목적으로는 $\mathbb{R}^n$의 닫히고 유계인 부분집합 위의 연속 함수가 여기에 든다고 보면 충분하다 [@Goodfellow2016]. 처음 정리는 양쪽으로 saturate하는 activation function을 가정했지만, 지금 흔히 쓰는 ReLU를 포함한 더 넓은 activation function에도 정리가 증명되었다 [@Goodfellow2016].

이 정리가 말하지 않는 것이 더 중요하다.

- **학습이 찾아낸다는 보장이 없다.** 정리는 큰 MLP가 그 함수를 나타낼 수 있다는 뜻일 뿐, 학습 알고리즘이 그 함수를 학습한다는 보장은 없다 [@Goodfellow2016]. 실패하는 길은 둘이다. optimization이 그 parameter 값을 찾지 못할 수 있고, overfitting으로 엉뚱한 함수를 고를 수 있다 [@Goodfellow2016]. §5.2의 `D_h` = 8은 앞의 경우를 보여 준다. 같은 데이터에서 초기값 seed 2~4는 test accuracy 0.979~0.981에 닿았으니, 초기값 seed 0과 1은 그 크기로 나타낼 수 있는 함수를 이 설정의 2000 step 안에 학습이 찾지 못한 것이다.
- **얼마나 넓어야 하는지 말하지 않는다.** 정리는 원하는 만큼 가깝게 근사하는 network가 있다고만 말하고 그 크기는 말하지 않는다 [@Goodfellow2016]. 최악의 경우 hidden unit이 지수적으로 많이 필요할 수 있다 [@Goodfellow2016].

Goodfellow 등은 이렇게 요약한다. layer 하나짜리 feedforward network로 어떤 함수든 나타낼 수 있지만 그 layer가 실행할 수 없을 만큼 클 수 있고, 제대로 학습되지 않거나 generalization이 되지 않을 수 있다 [@Goodfellow2016]. 많은 경우 더 깊은 모델이 필요한 unit 수와 generalization error(일반화 오차)를 줄인다 [@Goodfellow2016].

### 5.4 depth: linear region과 optimization의 어려움

ReLU를 쓴 network는 입력 공간을 여러 조각으로 나누고, 조각마다 linear function이다. 이 조각 하나하나를 linear region이라 한다. hidden layer가 하나면 unit 하나는 $\mathbf{w}_j^\top\mathbf{x} + b_j = 0$인 직선(입력이 2차원일 때)에서 꺾이고, unit마다 출력이 0인지 아닌지가 정해진 조각 안에서는 network 전체가 linear function이다. §4.2의 network는 두 unit이 평행한 두 선 $x_1 + x_2 = 0$과 $x_1 + x_2 = 1$에서 꺾이므로, 입력 평면을 세 조각으로 나눈다. 출력이 0, $s$, $2 - s$인 세 조각이다.

ReLU를 쓴 network를 rectifier network라고도 부른다. Montúfar 등은 모델이 나타낼 수 있는 함수의 linear region 수를 그 모델의 유연성을 재는 한 척도로 본다 [@Montufar2014]. hidden unit이 모두 $N$개인 rectifier network가 만드는 linear region은 $2^N$개를 넘지 않는다 [@Montufar2014]. linear region 하나가 hidden unit들의 0인지 아닌지의 조합 하나에 대응하기 때문이다 [@Montufar2014]. §4.2의 network는 $N = 2$라 상한이 4이고, 실제로는 두 선이 평행해서 3이다. 같은 논문은 hidden layer마다 unit을 입력 수 이상 둔 rectifier network에서 linear region 최대 수의 하한을 보인다 [@Montufar2014]. 그 결과로, 이 수가 hidden layer 수에는 지수적으로, width에는 다항식으로 늘어 hidden unit 수가 같은 shallow 모델보다 훨씬 빠르게 는다고 정리한다 [@Montufar2014]. Goodfellow 등은 이 결과를 deep rectifier network가 나타내는 함수 가운데 hidden layer 하나짜리 network로는 hidden unit이 지수적으로 많이 필요한 것이 있을 수 있다는 뜻으로 소개한다 [@Goodfellow2016]. 같은 책은 절댓값을 activation function으로 쓴 unit을 예로 이 직관을 보인다 [@Goodfellow2016]. 각 hidden unit은 입력 공간을 어디서 접어 절댓값의 양쪽에 거울처럼 같은 응답을 낼지 정하고, 이런 접기를 거듭하면 linear region이 지수적으로 많아진다 [@Goodfellow2016]. 1차원에서 숫자로 보면 이렇다. $u_1 = |x|$는 $x$와 $-x$를 같은 값으로 보내므로 $[-1, 1]$을 0에서 반으로 접고, 조각은 2개다. 그 위의 $u_2 = |u_1 - 0.5|$는 접힌 $[0, 1]$을 다시 0.5에서 접어, 원래의 $x$에서는 $-0.5$, 0, 0.5에서 꺾이는 조각 4개가 된다. $|u - 0.25|$, $|u - 0.125|$로 두 번 더 접으면 조각은 8개, 16개다. 한 번 접을 때마다 앞에서 만든 조각이 모두 둘로 나뉘는 것이다. 다만 machine learning(머신러닝)에서 배우려는 함수가 이런 성질을 가진다는 보장은 없다 [@Goodfellow2016].

실험 쪽 근거도 있다. Goodfellow 등에 따르면 실험 결과로는 depth가 클수록 여러 task에서 generalization이 더 좋은 것으로 보인다 [@Goodfellow2016]. 주소 사진에서 여러 자리 숫자를 옮겨 적는 task에서는 hidden layer를 3개에서 11개로 늘리자 test set accuracy가 꾸준히 올랐다 [@Goodfellow2016]. 같은 task에서 깊은 모델이 나은 것은 모델이 커서만은 아니었다 [@Goodfellow2016].

대가도 있다. hidden layer 하나짜리 network도 training set을 맞추기에는 충분하다 [@Goodfellow2016]. 더 깊은 network는 layer마다의 unit 수와 전체 parameter 수를 훨씬 적게 쓰고도 test set에서 generalization이 잘 되는 경우가 많지만, optimization이 더 어려운 경향이 있다 [@Goodfellow2016]. 깊은 network를 학습시키는 방법은 [4.7장 §4](04-07-training-stability.md#4-초기화)의 초기화와 [5.2장](../part05-architectures/05-02-vgg-resnet.md#4-residual-connection)의 residual connection(잔차 연결)에서 본다. layer $i$에서 $i + 2$ 이상으로 건너뛰는 연결은 output layer의 gradient가 입력 쪽 layer까지 흐르기 쉽게 한다 [@Goodfellow2016].

> **핵심** hidden layer는 입력을 output layer가 linear하게 가를 수 있는 feature로 바꾸는 법을 학습한다. hidden layer 하나로도 충분히 넓으면 많은 함수를 나타낼 수 있지만, 학습이 그 weight를 찾는다는 보장은 없다. depth는 같은 unit 수로 더 많은 linear region을 만들 수 있게 하지만 optimization을 어렵게 할 수 있다.

## 6. PyTorch로 짜기

### 6.1 nn.Module

§4.3은 parameter tensor 넷을 손으로 만들었다. layer가 늘면 tensor를 일일이 다루기 어렵다. PyTorch는 이 묶음을 `nn.Module`로 다룬다. `torch.nn.Module`은 모든 neural network module의 base class이고, 모델도 이 class를 상속한다 [@PyTorch2026d]. module은 다른 module을 attribute로 담아 tree 모양으로 중첩할 수 있다 [@PyTorch2026d]. PyTorch 튜토리얼은 `__init__`에서 layer를 만들고 입력에 하는 계산은 `forward`에 쓰는 모양으로 network를 정의한다 [@PyTorch2026d].

```python
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self, D, D_h):
        super().__init__()                              # 하위 module을 두기 전에 부른다
        self.hidden = nn.Linear(D, D_h)                 # weight (D_h, D), bias (D_h,)
        self.out = nn.Linear(D_h, 1)

    def forward(self, X):                               # (B, D) -> logit (B,)
        return self.out(torch.relu(self.hidden(X))).squeeze(1)

torch.manual_seed(0)
model = MLP(2, 16)
for name, p in model.named_parameters():
    print(name, tuple(p.shape))
print(sum(p.numel() for p in model.parameters()), model(torch.zeros(3, 2)).shape)
seq = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
print(sum(p.numel() for p in seq.parameters()))
```

```text
hidden.weight (16, 2)
hidden.bias (16,)
out.weight (1, 16)
out.bias (1,)
65 torch.Size([3])
101770
```

코드의 규칙은 셋이다.

- attribute로 둔 하위 module은 등록되고, 하위 module을 두기 전에 부모 class의 `__init__()`을 먼저 불러야 한다 [@PyTorch2026d].
- `forward()`는 호출마다 할 계산을 정하고 하위 class가 다시 정의한다 [@PyTorch2026d]. 다만 `forward()`를 직접 부르지 말고 `model(X)`처럼 module을 불러야 등록된 hook이 함께 실행된다 [@PyTorch2026d]. hook은 module을 부를 때 `forward()`의 앞이나 뒤에 실행되도록 module에 등록해 두는 함수다 [@PyTorch2026d].
- `named_parameters()`는 parameter의 이름과 parameter를 함께 내고, `parameters()`는 보통 optimizer에 넘긴다 [@PyTorch2026d]. `nn.Module`을 상속하면 모델 안에 둔 layer의 parameter를 모두 따라가 이 두 함수로 꺼낼 수 있다 [@PyTorch2026d].

출력의 이름 `hidden.weight`는 attribute 이름 `hidden`과 `nn.Linear`의 `weight`를 이은 것이다. shape는 §2의 `(out, in)`이고, 합 65는 $2 \cdot 16 + 16 + 16 \cdot 1 + 1$이다. `nn.Sequential`은 넘긴 순서대로 module을 담아, 입력을 첫 module에 넣고 그 출력을 다음 module의 입력으로 차례로 넘기는 container다 [@PyTorch2026d]. `forward`를 쓰지 않아도 되는 단순한 사슬에 쓴다. 784-128-10 network의 parameter 수 101,770은 §2에서 손으로 센 값과 같다.

### 6.2 §4.3의 학습을 module로

§4.3의 학습을 `nn.Sequential`로 다시 쓰면 optimizer에 `model.parameters()`를 넘기면 된다.

```python
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

rng = np.random.default_rng(0)                          # §4.3과 같은 데이터
X = torch.from_numpy(rng.uniform(-1, 1, size=(1200, 2))).float()
y = (X[:, 0] * X[:, 1] < 0).float()
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
bce = lambda z, t: -(t * F.logsigmoid(z) + (1 - t) * F.logsigmoid(-z)).mean()
opt = torch.optim.SGD(model.parameters(), lr=0.5)
for step in range(2000):
    loss = bce(model(X[:200]).squeeze(1), y[:200])
    opt.zero_grad()
    loss.backward()
    opt.step()
acc = ((model(X[200:]).squeeze(1) > 0).float() == y[200:]).float().mean()
print(round(loss.item(), 4), round(acc.item(), 3))
```

```text
0.032 0.98
```

§4.3과 같은 0.032와 0.98이 나왔다. §4.3의 `u`는 `nn.Linear`와 같은 distribution에서 같은 순서(weight, bias, 다음 layer의 weight, bias)로 값을 뽑았고, 따로 확인해 보니 같은 seed에서 초기값이 원소까지 같았다. 2000 step 뒤 두 코드의 parameter는 최대 $1.4 \times 10^{-6}$만큼 달랐다. 같은 식이라도 다른 함수 호출로 계산하면 float32의 반올림이 달라질 수 있다. 출력한 자리에서는 같다.

### 6.3 직접 구현과 대조

`nn.Linear`가 하는 일을 tensor 연산으로 짜서 같은지 확인한다. 4부의 L3 장은 이렇게 구성 요소를 직접 짜고, PyTorch 구현과 같은 입력에서 출력의 최대 절대 차이를 잰다.

```python
import torch
from torch import nn

class MyLinear(nn.Module):                              # tensor 연산으로 짠 fully connected layer
    def __init__(self, D_in, D_out):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(D_out, D_in))   # (out, in)
        self.bias = nn.Parameter(torch.zeros(D_out))

    def forward(self, X):                               # (B, in) -> (B, out)
        return X @ self.weight.T + self.bias

torch.manual_seed(0)
ref, mine = nn.Linear(3, 2), MyLinear(3, 2)
mine.load_state_dict(ref.state_dict())                  # 같은 weight와 bias
X = torch.randn(4, 3)
print(mine(X).shape, (mine(X) - ref(X)).abs().max().item())
print([name for name, _ in mine.named_parameters()])
```

```text
torch.Size([4, 2]) 0.0
['weight', 'bias']
```

`MyLinear`는 weight와 bias를 `nn.Parameter`로 두고 `forward`에서 §2의 `X @ W.T + b`를 계산한다. `nn.Parameter`로 감싼 tensor를 attribute로 두면 module의 parameter로 등록되어 `named_parameters()`·`parameters()`에 나오고 `requires_grad`가 켜져 있다. 감싸지 않은 tensor를 attribute로 두면 등록되지 않아 두 함수에 나오지 않고, `parameters()`로 넘기는 optimizer도 그 tensor를 고치지 않는다. `state_dict()`는 module의 상태를 이름을 key로 담은 dict를 돌려주고(이 장의 module에서는 parameter가 전부다), `load_state_dict()`는 그 dict의 값을 module에 복사한다 [@PyTorch2026d]. 저장에 쓰는 법은 [4.10장 §1.3](04-10-checkpoints-selection.md#13-저장하고-불러오는-법)에서 본다. `load_state_dict`로 `nn.Linear`의 값을 그대로 옮겨 같은 입력을 넣자 최대 차이가 0.0이었다. 두 tensor는 `named_parameters()`에 `weight`와 `bias`로 나온다. `nn.Linear`도 문서대로 $\mathbf{x}\mathbf{A}^\top + \mathbf{b}$를 계산하고, weight shape `(out_features, in_features)`와 bias shape `(out_features)`도 같다 [@PyTorch2026]. 다른 것은 초기값이다. `MyLinear`는 0에서 시작하고, `nn.Linear`는 §4.3의 uniform distribution(균등 분포)에서 뽑는다 [@PyTorch2026].

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| activation과 activation function | activation function은 $\phi$, 곧 layer가 쓰는 함수다. activation은 그 함수를 거쳐 layer가 내놓은 값 $\mathbf{h}^{(\ell)}$이다. 학습 중 메모리에 저장되는 activation은 [4.8장 §3.2](04-08-gpu-memory.md#32-저장한-activation)에서 본다 |
| layer 수를 세는 법 | 2-16-1은 입력·hidden·출력의 크기다. weight matrix는 2개, hidden layer는 1개다. 세는 법은 문서마다 다르다(아래 「표준과 관례」) |
| bias(parameter)와 bias(통계) | 이 장의 bias는 layer가 더하는, 학습으로 정하는 숫자다. [3.5장 §4.1](../part03-ml-basics/03-05-overfitting-generalization.md#41-estimator의-bias와-variance)의 bias는 estimator(추정량)의 평균이 참값에서 벗어난 정도로, 다른 개념이다 |
| neuron과 생물학의 neuron | neural network라는 이름은 neuroscience에서 느슨하게 영감을 받았지만, 목표는 뇌를 완벽하게 모델링하는 것이 아니다 [@Goodfellow2016]. 실제 neuron은 ReLU와 매우 다른 함수를 계산한다 [@Goodfellow2016]. Goodfellow 등은 feedforward network를 통계적 generalization을 위한 function approximation 기계로 보는 것이 가장 낫다고 쓴다 [@Goodfellow2016] |
| MLP·fully connected layer·dense layer·`nn.Linear` | fully connected layer와 dense layer는 같은 layer이고, PyTorch에서는 `nn.Linear`다. MLP는 fully connected layer를 activation function을 사이에 두고 쌓은 network다 |

> **표준과 관례** layer 수와 depth를 세는 법에는 하나의 정답이 없다. Goodfellow 등은 계산 graph에서 무엇을 한 단계로 치느냐에 따라 depth가 달라진다고 보인다 [@Goodfellow2016]. logistic regression $\sigma(\mathbf{w}^\top\mathbf{x})$는 곱셈·덧셈·sigmoid를 하나씩 세면 depth 3, logistic regression 전체를 하나로 치면 depth 1이다 [@Goodfellow2016]. 같은 책은 architecture의 depth에 하나의 정답이 없고 얼마나 깊어야 deep인지에 대한 합의도 없다고 쓴다 [@Goodfellow2016]. Google의 용어집은 depth를 hidden layer 수에 output layer 수와 embedding(임베딩) layer 수를 더한 값으로 정의하고, input layer는 세지 않는다 [@Google2026]. Glorot 등의 논문은 hidden layer가 3개 이상인 network를 deep architecture라 부른다 [@Glorot2011]. 이 책은 MLP를 2-16-1처럼 layer마다의 크기로 적고, 「hidden layer 몇 개」로 깊이를 말한다.

## 정리

- neuron은 $\phi(\mathbf{w}^\top\mathbf{x} + b)$다. $\phi$가 sigmoid면 logistic regression, 입력을 그대로 내보내면 linear regression이다. bias가 없으면 decision boundary가 언제나 원점을 지난다.
- layer는 같은 입력을 받는 neuron의 묶음이다. weight matrix $\mathbf{W}^{(\ell)}$은 `(out, in)`이고, 코드는 `H @ W.T + b`로 batch 전체를 한 번에 계산한다. 모든 입력이 모든 neuron에 이어진 이 layer가 fully connected layer, PyTorch의 `nn.Linear`다. 784-128-10의 parameter는 101,770개다.
- activation function이 없으면 두 layer는 weight $\mathbf{W}^{(2)}\mathbf{W}^{(1)}$, bias $\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$인 layer 하나와 같다. sigmoid와 tanh는 넓게 saturate하고, ReLU는 active일 때 derivative가 1이라 hidden layer의 기본 선택이다. 이 장의 output layer는 logit을 낸다.
- MLP는 hidden layer로 feature를 학습한다. Goodfellow 등의 2-2-1 network는 class 1인 두 점 $(0, 1)$·$(1, 0)$을 hidden 공간의 한 점으로 모아 네 점을 linear하게 가를 수 있게 바꾸어 풀고, 2-16-1 MLP는 3.9장의 연속 XOR을 곱 feature 없이 seed 0~4에서 test accuracy 0.974~0.989로 풀었다. 학습은 `zero_grad()`·`backward()`·`step()` 세 줄로 돌고, momentum 없는 `torch.optim.SGD`는 3.1장의 update rule이다.
- universal approximation theorem은 hidden layer 하나로 충분히 넓으면 나타낼 수 있다는 존재 정리일 뿐, 크기와 학습 성공을 보장하지 않는다. 실험에서도 좁은 hidden layer는 seed에 따라 학습 데이터를 맞추지 못한 채 끝났다. depth는 linear region을 지수적으로 늘릴 수 있지만 optimization을 어렵게 할 수 있다.
- PyTorch에서는 `nn.Module`을 상속해 `__init__`에 layer를 두고 `forward`에 계산을 쓴다. `named_parameters()`로 shape와 개수를 확인하고, `parameters()`를 optimizer에 넘긴다.

## 확인 문제

1. 입력 784개, hidden layer 하나에 neuron 128개, 출력 10개인 MLP의 parameter는 모두 몇 개인가? hidden neuron을 256개로 늘리면?
2. 입력 $D$개를 받아 hidden $D_h$개를 거쳐 출력 $K$개를 내는 두 layer에서 activation function을 빼면, 왜 layer 하나와 같아지나? 그 layer의 weight와 bias는 무엇인가?
3. §4.2의 Goodfellow 등의 XOR network에 $(1, 1)$을 넣으면 $\mathbf{z}^{(1)}$, $\mathbf{h}^{(1)}$, 출력은 각각 얼마인가?
4. binary classification(이진 분류)을 하는 network의 output layer에 ReLU를 두고, 그 출력을 logit으로 써서 sigmoid로 확률을 낸다. 무엇이 문제인가?

<details>
<summary>답</summary>

1. 첫 layer는 weight $784 \times 128 = 100{,}352$개에 bias 128개로 100,480개, 둘째 layer는 $128 \times 10 + 10 = 1{,}290$개라 모두 101,770개다. 256개면 $784 \times 256 + 256 = 200{,}960$개와 $256 \times 10 + 10 = 2{,}570$개로 203,530개다. 첫 layer의 수 $785 \times D_h$는 hidden 크기에 비례해 정확히 두 배가 되고, 둘째 layer의 bias 10개만 hidden 크기와 상관없어 전체는 거의 두 배다.
2. 두 번째 layer는 $\mathbf{W}^{(2)}(\mathbf{W}^{(1)}\mathbf{x} + \mathbf{b}^{(1)}) + \mathbf{b}^{(2)}$를 계산하고, matrix multiplication의 분배법칙과 결합법칙으로 $(\mathbf{W}^{(2)}\mathbf{W}^{(1)})\mathbf{x} + (\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)})$가 된다. weight는 `(K, D)`인 $\mathbf{W}^{(2)}\mathbf{W}^{(1)}$, bias는 $\mathbf{W}^{(2)}\mathbf{b}^{(1)} + \mathbf{b}^{(2)}$다. 2.1장 §6대로 이 weight의 rank는 $D_h$를 넘지 못한다.
3. $\mathbf{z}^{(1)} = [1 + 1 + 0,\ 1 + 1 - 1] = [2, 1]$, $\mathbf{h}^{(1)} = [2, 1]$, 출력은 $1 \cdot 2 + (-2) \cdot 1 + 0 = 0$이다. XOR$(1, 1) = 0$과 같다.
4. ReLU의 출력은 0 이상이라 logit이 0 이상이고, sigmoid를 씌운 확률이 언제나 0.5 이상이다. logit이 정확히 0인 예제는 이 장의 규칙(logit이 0보다 크면 class 1)으로 class 0이 되지만, 그때도 확률은 0.5다. class 0 예제에 0.5보다 낮은 확률을 줄 수 없으니, class 0 예제의 binary cross-entropy는 $\log 2 = 0.6931$ 아래로 줄지 않는다. 또 ReLU 앞의 값이 음수인 예제에서는 출력이 0이고 derivative가 0이라, 그 예제에서는 gradient로 배울 수 없다(§3.2). 그래서 이 장의 output layer는 activation function 없이 logit을 낸다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 6장 §6.1~§6.4. XOR network의 손 계산, hidden unit 고르기(ReLU·sigmoid·tanh), universal approximation theorem과 depth를 이 장보다 자세히 다룬다
- [@Glorot2011] ReLU를 deep network의 hidden unit으로 쓴 실험과 그 성질(sparsity, active 경로의 gradient)을 tanh·softplus와 비교한다
- [@Montufar2014] ReLU network가 만드는 linear region의 수가 depth와 width에 따라 어떻게 늘어나는지 보인다
- [@PyTorch2026d] `torch.nn.Module`·`nn.Sequential` 문서와 튜토리얼 「Build the Neural Network」. module을 정의하고 parameter를 꺼내는 법이 있다
