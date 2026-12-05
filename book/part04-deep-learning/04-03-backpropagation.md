# 4.3 backpropagation

> **수준** L3 · **선수** [2.2 derivative와 gradient](../part02-math-and-tools/02-02-derivatives-gradients.md), [4.2 neuron과 multilayer perceptron](04-02-neurons-mlp.md) · **이 장의 질문** 오차는 어떻게 각 가중치까지 전달되나? 자동 미분은 이 계산을 어떻게 대신하나?

## 한눈에

- backpropagation(역전파)은 loss(손실)에서 출발해 layer(층)를 거꾸로 한 번 내려오며 모든 weight(가중치)의 gradient(기울기)를 함께 구한다. 비용은 forward pass(순전파)의 상수배이고, 그 대가로 forward의 중간값을 backward가 쓸 때까지 저장해 둔다.
- layer 하나 $\mathbf{Z} = \mathbf{H}\mathbf{W}^\top + \mathbf{b}$의 backward는 식 셋이다. 위에서 $\mathbf{G} = \partial J/\partial\mathbf{Z}$가 내려오면 $\partial J/\partial\mathbf{W} = \mathbf{G}^\top\mathbf{H}$, $\partial J/\partial\mathbf{b}$는 $\mathbf{G}$를 batch(배치) 축으로 더한 합, 앞 layer로 넘길 $\partial J/\partial\mathbf{H} = \mathbf{G}\mathbf{W}$다. activation function(활성화 함수)을 지날 때는 그 derivative(도함수)를 원소마다 곱한다.
- 오차 신호 $\boldsymbol{\delta}^{(\ell)} = \partial J/\partial\mathbf{z}^{(\ell)}$는 $\mathbf{W}^{(\ell)\top}$을 곱해 앞 layer로 가고, 각 layer의 weight는 자기 $\boldsymbol{\delta}$와 자기 입력의 outer product(외적)를 gradient로 받는다. softmax(소프트맥스)와 cross-entropy(교차 엔트로피)를 이으면 출력 쪽 신호가 $(\mathbf{Q} - \mathbf{Y})/B$로 단순해진다.
- 직접 짠 2-layer multilayer perceptron(MLP, 다층 퍼셉트론)의 backward는 float64에서 autograd와 $10^{-16}$ 수준, centered difference(중심 차분)와 $10^{-10}$ 수준으로 맞았다. autograd는 연산마다 정해 둔 backward 규칙을 거꾸로 불러 가는 reverse mode automatic differentiation(자동 미분)이고, 새 연산의 규칙은 `torch.autograd.Function`으로 더한다.
- 앞 layer의 gradient에는 뒤 layer들의 weight와 activation function의 derivative가 곱해져 있다. sigmoid(시그모이드)의 derivative는 1/4을 넘지 않아, weight가 1이면 열 번 곱한 값이 $10^{-6}$보다 작다.

## 1. 거꾸로 한 번의 비용

[2.2장 §5.3](../part02-math-and-tools/02-02-derivatives-gradients.md#53-학습에는-쓰지-않는-까닭)에서 finite difference(유한 차분)는 parameter(파라미터)가 $n$개면 gradient 하나에 loss를 $2n$번 계산해야 하고, automatic differentiation은 parameter마다 loss를 다시 계산하지 않는다고 보았다. [4.2장 §2](04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 784-128-10 network는 parameter가 101,770개라, centered difference로는 gradient 하나에 loss를 203,540번 계산해야 한다. 학습 step에서 [4.2장 §4.1](04-02-neurons-mlp.md#41-식과-이름)의 forward pass 다음에, loss에서 출발해 출력에서 입력 쪽으로 거슬러 가며 gradient를 계산하는 단계를 backward pass라 하고, 이 장은 줄여 backward라고도 쓴다. 이 장은 거꾸로 한 번 내려오는 계산이 무엇을 하고, 얼마나 들고, 무엇을 대가로 치르는지 본다.

Goodfellow 등은 back-propagation 알고리즘이 cost에서 나온 정보를 network에서 거꾸로 흘려 gradient를 계산하게 한다고 쓰고, 줄여서 backprop이라고도 부른다 [@Goodfellow2016]. gradient의 해석적 식을 쓰는 일은 쉬워도 그 식을 수치로 계산하는 일은 비쌀 수 있는데, back-propagation은 단순하고 싼 절차로 그 계산을 한다 [@Goodfellow2016]. 이 책은 용어집 표기대로 backpropagation이라 쓴다.

**비용은 forward의 상수배다.** edge마다 partial derivative(편미분)를 상수 시간에 구할 수 있다면, backpropagation의 계산량은 computational graph(계산 그래프)의 edge 수에 비례하고 forward pass의 계산 수와 같은 차수다 [@Goodfellow2016]. reverse mode는 derivative를 출력에서 입력 쪽으로 거꾸로 전하는 automatic differentiation 방식이고, backpropagation이 이 방식이다(forward mode와의 비교는 [§4.5](#45-forward-mode와-비교)). Baydin 등은 연산 수로 센 reverse mode의 비용을 출력 하나당 원래 함수 연산 수의 $c$배로 적고(loss처럼 출력이 하나면 전체가 $c$배), Griewank·Walther(2008)를 인용해 $c$는 6보다 작음이 보장되며 보통 2~3이라고 쓴다 [@Baydin2018].

MLP에서는 곱셈 수를 직접 셀 수 있다. Goodfellow 등은 MLP의 계산 비용을 matrix multiplication(행렬 곱)이 좌우하고, backward는 weight matrix(행렬)마다 그 transpose(전치)를 곱해 forward와 같은 비용이 든다고 쓴다 [@Goodfellow2016]. §3에서 보듯 backward는 layer마다 그 곱 말고도 weight gradient를 구하는 같은 크기의 곱을 하나 더 한다. batch 크기 $B = 64$에서 784-128-10의 matrix multiplication 곱셈 수를 세면 forward는 6,504,448번이다. backward는 weight gradient에 6,504,448번, 둘째 layer에서 첫 layer로 넘길 gradient에 81,920번이다. 입력 $\mathbf{X}$의 gradient는 학습에 필요 없으니 구하지 않아도 되고, 그러면 backward의 곱셈 수는 forward의 1.01배다. 첫 layer에서 입력의 gradient까지 구하면 2배가 된다.

**대가는 메모리다.** backward는 forward에서 계산한 값을 쓴다. gradient 식에는 같은 부분식이 여러 번 나오므로, gradient를 계산하는 절차는 그 부분식을 저장할지 여러 번 다시 계산할지 골라야 한다 [@Goodfellow2016]. backpropagation은 dynamic programming(동적 계획법)처럼 중간 결과를 저장해 두고 다시 써서 이 재계산을 피한다 [@Goodfellow2016]. Baydin 등은 reverse mode의 장점에 저장 공간이 늘어나는 대가가 따르고, 그 공간이 최악의 경우 함수의 연산 수에 비례해 는다고 쓴다 [@Baydin2018]. 저장 대신 다시 계산하는 쪽도 chain rule(연쇄 법칙)의 올바른 구현이고, 메모리가 모자랄 때 쓸모 있다 [@Goodfellow2016]. 저장하는 값이 얼마나 되고 다시 계산해서 무엇을 아끼는지는 [4.8장 §7](04-08-gpu-memory.md#7-activation-checkpointing)에서 본다.

> **핵심** backpropagation은 parameter 수와 상관없이 거꾸로 한 번 내려와 gradient 전체를 얻는다. 그 비용은 forward의 상수배이고, 대가로 forward의 중간값을 저장한다.

## 2. neuron 하나를 손으로

[3.9장 §2.2](../part03-ml-basics/03-09-classical-ml.md#22-binary-cross-entropy를-gradient-descent로-줄인다)에서 logistic regression(로지스틱 회귀)의 binary cross-entropy(이진 교차 엔트로피)를 점수 $z$로 미분하면 $q - y$가 된다고 보았다. 이 절은 같은 계산을 [4.2장 §1](04-02-neurons-mlp.md#1-neuron-하나)의 sigmoid neuron(뉴런) 하나에서 숫자로 따라가며, 거꾸로 내려오는 계산이 어떤 모양인지 본다.

입력 $\mathbf{x} = [1, 2]$, weight $\mathbf{w} = [0.5, -0.5]$, bias(편향) $b = 0.5$, 정답 $y = 1$이다. 앞으로 계산하면 다음과 같다.

$$z = \mathbf{w}^\top\mathbf{x} + b = 0, \qquad q = \sigma(z) = 0.5, \qquad J = -\log q = 0.693$$

$z = 0.5 - 1 + 0.5$는 점수, $q$는 class(클래스) 1의 확률이다. $J$는 binary cross-entropy $-[y\log q + (1 - y)\log(1 - q)]$에 $y = 1$을 넣은 값이고, 예제가 하나라 batch 평균 loss가 곧 이 예제의 loss다. 코드는 [4.2장 §3.3](04-02-neurons-mlp.md#33-gelu와-output-layer)처럼 $\log(1 - q) = \log\sigma(-z)$를 써서 둘째 항을 `F.logsigmoid(-z)`로 계산한다.

이제 거꾸로 내려온다. 단계마다 위에서 받은 derivative에 그 단계의 derivative를 곱한다.

1. $J$를 $q$로 미분하면 $\partial J/\partial q = -y/q + (1 - y)/(1 - q)$이고, 여기서는 $-2$다. 정리하면 $(q - y)/\big(q(1 - q)\big)$다.
2. sigmoid의 derivative는 $\sigma(z)\big(1 - \sigma(z)\big)$다 [@Goodfellow2016]. 여기서는 $\partial q/\partial z = 0.5 \cdot 0.5 = 0.25$이고, $\partial J/\partial z = -2 \cdot 0.25 = -0.5$다. 1의 식에 $q(1 - q)$를 곱하면 분모가 지워져 언제나 $q - y$가 남고, 실제로 $0.5 - 1 = -0.5$다.
3. $z = \mathbf{w}^\top\mathbf{x} + b$에서 $\partial z/\partial w_i = x_i$, $\partial z/\partial b = 1$이다. 그래서 $\partial J/\partial \mathbf{w} = (q - y)\,\mathbf{x} = [-0.5, -1]$이고 $\partial J/\partial b = -0.5$다.

autograd로 확인한다.

```python
import torch
import torch.nn.functional as F

x, y = torch.tensor([1.0, 2.0]), 1.0
w = torch.tensor([0.5, -0.5], requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
z = w @ x + b                                           # 점수
q = torch.sigmoid(z)                                    # class 1의 확률
J = -(y * F.logsigmoid(z) + (1 - y) * F.logsigmoid(-z)) # binary cross-entropy
J.backward()
print(z.item(), q.item(), round(J.item(), 4))
q = q.item()
dJ_dq, dq_dz = -(y / q) + (1 - y) / (1 - q), q * (1 - q)
print(dJ_dq, dq_dz, dJ_dq * dq_dz, q - y)               # dJ/dz = q - y
print((q - y) * x, w.grad)                              # dJ/dw = (q - y) x
print(q - y, b.grad.item())                             # dJ/db = q - y
```

```text
0.0 0.5 0.6931
-2.0 0.25 -0.5 -0.5
tensor([-0.5000, -1.0000]) tensor([-0.5000, -1.0000])
-0.5 -0.5
```

손으로 단계마다 곱한 값과 autograd의 `w.grad`·`b.grad`가 같다. 이 계산에서 볼 것은 둘이다.

- **backward는 forward의 값을 쓴다.** $\partial J/\partial \mathbf{w}$를 구하려면 forward에서 쓴 입력 $\mathbf{x}$가, $\partial J/\partial z$를 구하려면 forward의 결과 $q$가 다시 필요하다. forward의 값을 저장해 두는 까닭이다.
- **단계마다 아는 것이 적어도 된다.** $\partial J/\partial z = -0.5$를 받은 단계는 그 위의 loss가 어떤 식이었는지 몰라도 $\mathbf{w}$와 $b$의 gradient를 낸다. layer가 많아져도 이 일을 layer마다 하면 된다.

## 3. layer 하나의 backward

### 3.1 식 셋

layer 하나를 [4.2장 §2](04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 batch 꼴로 쓴다.

$$\mathbf{Z} = \mathbf{H}\mathbf{W}^\top + \mathbf{b}$$

$\mathbf{H}$는 앞 layer의 출력을 예제마다 행으로 쌓은 `(B, in)` matrix, $\mathbf{W}$는 `(out, in)` weight matrix, $\mathbf{b}$는 `(out,)` bias vector(벡터)이고 행마다 더한다. $\mathbf{Z}$는 `(B, out)`이다.

이 layer 뒤의 계산이 무엇이든, scalar(스칼라) loss $J$를 $\mathbf{Z}$로 미분한 $\mathbf{G} = \partial J/\partial \mathbf{Z}$가 위에서 내려온다고 하자. $\mathbf{G}$는 $\mathbf{Z}$와 같은 `(B, out)`이다. layer가 할 일은 자기 parameter의 gradient 둘과 앞 layer로 넘길 gradient 하나를 내는 것이다.

$$\frac{\partial J}{\partial \mathbf{W}} = \mathbf{G}^\top\mathbf{H}, \qquad \frac{\partial J}{\partial \mathbf{b}} = \sum_{i=1}^{B} \mathbf{g}_i, \qquad \frac{\partial J}{\partial \mathbf{H}} = \mathbf{G}\mathbf{W}$$

$\mathbf{g}_i$는 $\mathbf{G}$의 $i$번째 행이다. $\partial J/\partial \mathbf{W}$는 `(out, B)`와 `(B, in)`의 곱이라 `(out, in)`, $\partial J/\partial \mathbf{b}$는 $\mathbf{G}$를 batch 축으로 더한 합이라 `(out,)`, $\partial J/\partial \mathbf{H}$는 `(B, out)`과 `(out, in)`의 곱이라 `(B, in)`이다. [2.2장 §3.2](../part02-math-and-tools/02-02-derivatives-gradients.md#32-gradient-partial-derivative를-모은-vector)대로 gradient는 그 변수와 shape가 같다.

**원소 하나로 유도하기.** 원소로 쓰면 $Z_{ij} = \sum_k H_{ik}W_{jk} + b_j$다. $i$는 예제, $j$는 출력, $k$는 입력의 번호다. $W_{jk}$는 batch의 모든 예제 $i$에서 $Z_{ij}$를 만드는 데 쓰인다. [2.2장 §4.3](../part02-math-and-tools/02-02-derivatives-gradients.md#43-한-값이-여러-곳에-쓰이면-더한다)대로 한 값이 여러 곳에 쓰이면 경로마다의 곱을 더하므로 다음을 얻는다.

$$\frac{\partial J}{\partial W_{jk}} = \sum_{i=1}^{B} \frac{\partial J}{\partial Z_{ij}}\,\frac{\partial Z_{ij}}{\partial W_{jk}} = \sum_{i=1}^{B} G_{ij}H_{ik} = \big(\mathbf{G}^\top\mathbf{H}\big)_{jk}$$

$b_j$도 모든 예제의 $Z_{ij}$에 쓰이고 $\partial Z_{ij}/\partial b_j = 1$이라 gradient가 $\sum_i G_{ij}$다. $H_{ik}$는 예제 $i$의 모든 출력 $Z_{ij}$에 $W_{jk}$만큼 들어가므로 다음과 같다.

$$\frac{\partial J}{\partial H_{ik}} = \sum_{j} G_{ij}W_{jk} = \big(\mathbf{G}\mathbf{W}\big)_{ik}$$

**shape로 맞추기.** 식을 잊었을 때는 shape로 되살릴 수 있다. $\partial J/\partial\mathbf{W}$는 `(out, in)`이어야 하고, 재료는 `(B, out)`인 $\mathbf{G}$와 `(B, in)`인 $\mathbf{H}$다. batch 축을 없애며 `(out, in)`을 만드는 곱은 $\mathbf{G}^\top\mathbf{H}$다. $\partial J/\partial\mathbf{H}$는 `(B, in)`이어야 하고, $\mathbf{G}$와 `(out, in)`인 $\mathbf{W}$로 만들 수 있는 곱은 $\mathbf{G}\mathbf{W}$다. 다만 shape가 맞는다고 식이 맞지는 않는다. in과 out이 같으면 틀린 식 $\mathbf{G}\mathbf{W}^\top$도 shape가 맞는다.

**출처의 식과 비교하기.** Goodfellow 등은 matrix multiplication $\mathbf{C} = \mathbf{A}\mathbf{B}$에서 $\mathbf{C}$의 gradient가 $\mathbf{G}$이면 $\mathbf{A}$의 gradient는 $\mathbf{G}\mathbf{B}^\top$, $\mathbf{B}$의 gradient는 $\mathbf{A}^\top\mathbf{G}$라고 적는다 [@Goodfellow2016]. $\mathbf{A} = \mathbf{H}$, $\mathbf{B} = \mathbf{W}^\top$을 넣으면 $\partial J/\partial\mathbf{H} = \mathbf{G}\mathbf{W}$이고, $\mathbf{W}^\top$의 gradient $\mathbf{H}^\top\mathbf{G}$를 transpose하면 $\mathbf{G}^\top\mathbf{H}$다. PyTorch 문서의 예시도 같은 꼴이다. 직접 정의한 linear 연산의 backward가 입력의 gradient로 `grad_output.mm(weight)`, weight의 gradient로 `grad_output.t().mm(input)`, bias의 gradient로 `grad_output.sum(0)`을 돌려준다 [@PyTorch2026e]. `grad_output`이 이 절의 $\mathbf{G}$다.

**$1/B$가 들어오는 곳.** 학습의 $J$는 보통 예제마다의 loss를 batch로 평균한 값이다. 그러면 $\mathbf{G}$에 이미 $1/B$가 들어 있고, 위 식에서 batch 축으로 더하는 합이 그 $1/B$와 만나 예제마다의 gradient를 평균한 값이 된다. 위 식에 $1/B$를 따로 쓰지 않는 까닭이다. loss에서 $1/B$가 어떻게 들어오는지는 §5.1에서 본다.

세 식을 autograd와 비교한다. $\mathbf{Z}$와 같은 shape의 고정된 matrix $\mathbf{C}$를 원소마다 곱해 더한 값을 $J$로 두면, $\partial J/\partial\mathbf{Z} = \mathbf{C}$라 $\mathbf{G}$를 알고 시작할 수 있다.

```python
import torch

torch.manual_seed(0)
B, D_in, D_out = 4, 3, 2
H = torch.randn(B, D_in, requires_grad=True)            # 앞 layer의 출력 (B, in)
W = torch.randn(D_out, D_in, requires_grad=True)        # (out, in)
b = torch.randn(D_out, requires_grad=True)              # (out,)
C = torch.randn(B, D_out)                               # J = (Z * C).sum()이면 G = C
Z = H @ W.T + b
(Z * C).sum().backward()
G = C
print(tuple(W.grad.shape), (G.T @ H - W.grad).abs().max().item())   # dJ/dW = GᵀH
print(tuple(b.grad.shape), (G.sum(0) - b.grad).abs().max().item())  # dJ/db = G의 batch 합
print(tuple(H.grad.shape), (G @ W - H.grad).abs().max().item())     # dJ/dH = GW
```

```text
(2, 3) 0.0
(2,) 0.0
(4, 3) 0.0
```

세 gradient의 shape가 `W`·`b`·`H`와 같고, 식으로 계산한 값과 autograd의 값이 최대 차이 0.0으로 같다.

### 3.2 activation function

activation function은 원소마다 따로 적용한다. $\mathbf{H} = \phi(\mathbf{Z})$에서 $H_{ij}$는 $Z_{ij}$ 하나에만 의존하므로 다음과 같다.

$$\frac{\partial J}{\partial \mathbf{Z}} = \frac{\partial J}{\partial \mathbf{H}} \odot \phi'(\mathbf{Z})$$

$\odot$는 element-wise product(원소별 곱)이고, $\phi'(\mathbf{Z})$는 $\phi$의 derivative를 원소마다 계산한 matrix로 $\mathbf{Z}$와 shape가 같다. rectified linear unit(ReLU)의 derivative는 $Z_{ij} > 0$인 곳에서 1, $Z_{ij} < 0$인 곳에서 0이므로([4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)), 위에서 온 gradient를 양수 자리에서만 통과시키고 나머지는 0으로 만든다. Goodfellow 등의 예시도 ReLU의 규칙으로, 입력이 0보다 작은 원소에 해당하는 gradient를 0으로 만든다 [@Goodfellow2016].

### 3.3 weight gradient는 outer product의 합이다

$\mathbf{G}^\top\mathbf{H}$를 예제마다 나누어 쓰면 다음과 같다.

$$\mathbf{G}^\top\mathbf{H} = \sum_{i=1}^{B} \mathbf{g}_i\mathbf{h}_i^\top$$

$\mathbf{g}_i$는 $\mathbf{G}$의 $i$번째 행을 열 vector로 세운 것으로 `(out,)`, $\mathbf{h}_i$는 $\mathbf{H}$의 $i$번째 행으로 `(in,)`이다. 열 vector와 행 vector의 곱 $\mathbf{g}\mathbf{h}^\top$처럼, 두 vector의 원소를 하나씩 골라 곱한 값을 모두 늘어놓은 matrix를 outer product라 한다. outer product의 열은 모두 $\mathbf{g}$의 배수라 rank(계수)가 1 이하다([2.1장 §6](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#6-심화-rank와-low-rank)). rank가 1 이하인 matrix $B$개를 더하면 rank가 $B$를 넘지 못한다. 그래서 batch 하나의 weight gradient는 `(out, in)`이 아무리 커도 rank가 $B$ 이하다. Goodfellow 등이 예제 하나로 쓴 알고리즘에서도 weight gradient가 $\mathbf{g}\mathbf{h}^\top$ 꼴이다 [@Goodfellow2016].

```python
import torch

torch.manual_seed(0)
G, H = torch.randn(2, 8), torch.randn(2, 8)             # B = 2, out = in = 8
dW = G.T @ H                                            # (8, 8)
print(torch.linalg.matrix_rank(dW).item())
print(torch.linalg.matrix_rank(torch.outer(G[0], H[0])).item())   # 예제 하나는 rank 1
```

```text
2
1
```

`(8, 8)` weight gradient의 rank가 batch 크기 2이고, 예제 하나의 outer product는 rank 1이다.

## 4. network 전체: 거꾸로 한 번

### 4.1 알고리즘

§3의 layer를 [4.2장 §4.1](04-02-neurons-mlp.md#41-식과-이름)의 MLP처럼 쌓는다. 예제 하나로 쓰면 forward는 $\mathbf{h}^{(0)} = \mathbf{x}$에서 시작해 $\ell = 1, \dots, L$에 대해 다음을 계산하되 $\mathbf{h}^{(\ell)}$은 $\ell < L$에서만 계산하고, 마지막 $\mathbf{z}^{(L)}$에서 loss $J$를 낸다.

$$\mathbf{z}^{(\ell)} = \mathbf{W}^{(\ell)}\mathbf{h}^{(\ell-1)} + \mathbf{b}^{(\ell)}, \qquad \mathbf{h}^{(\ell)} = \phi\big(\mathbf{z}^{(\ell)}\big)$$

[4.2장 §4](04-02-neurons-mlp.md#4-쌓기-multilayer-perceptron)처럼 output layer(출력층)에는 activation function을 두지 않고 $\mathbf{z}^{(L)}$을 logit(로짓)으로 쓴다. backward는 오차 신호 $\boldsymbol{\delta}^{(\ell)} = \partial J/\partial \mathbf{z}^{(\ell)}$를 출력에서 입력 쪽으로 넘긴다. loss에서 $\boldsymbol{\delta}^{(L)}$을 구한 뒤 $\ell = L, L-1, \dots, 1$ 순서로 layer마다 다음을 계산한다.

$$\frac{\partial J}{\partial \mathbf{W}^{(\ell)}} = \boldsymbol{\delta}^{(\ell)}\mathbf{h}^{(\ell-1)\top}, \qquad \frac{\partial J}{\partial \mathbf{b}^{(\ell)}} = \boldsymbol{\delta}^{(\ell)}$$

$\ell > 1$이면 앞 layer의 오차 신호를 만든다.

$$\boldsymbol{\delta}^{(\ell-1)} = \big(\mathbf{W}^{(\ell)\top}\boldsymbol{\delta}^{(\ell)}\big) \odot \phi'\big(\mathbf{z}^{(\ell-1)}\big)$$

$\boldsymbol{\delta}^{(\ell)}$은 layer $\ell$의 출력 수만큼의 열 vector다. 셋째 식은 §3.1의 $\mathbf{G}\mathbf{W}$에 §3.2의 activation function derivative를 곱한 것을 예제 하나로 쓴 것이다. 코드에서는 예제 $B$개의 $\boldsymbol{\delta}^{(\ell)}$을 행으로 쌓은 `(B, out)` matrix를 `dZ`라 부르고 §3의 $\mathbf{G}$ 자리에 둔다. 예제마다의 $\boldsymbol{\delta}\mathbf{h}^\top$을 batch로 더한 것이 §3.3의 $\mathbf{G}^\top\mathbf{H}$다.

Goodfellow 등의 알고리즘 6.3·6.4가 같은 순서다 [@Goodfellow2016]. 알고리즘 6.4는 출력에 대한 gradient에서 시작해 $k = l, l-1, \dots, 1$로 내려오며 activation function의 derivative를 원소마다 곱하고, bias와 weight의 gradient를 구한 뒤 $\mathbf{W}^{(k)\top}$을 곱해 앞 layer로 넘긴다 [@Goodfellow2016]. 그 책의 $k$·$l$·$\mathbf{a}^{(k)}$·$f$가 이 책의 $\ell$·$L$·$\mathbf{z}^{(\ell)}$·$\phi$이고, 그 책은 output layer에도 activation function을 두고 regularization(규제) 항을 더한 꼴로 쓴다. Goodfellow 등은 이 예시가 예제 하나만 쓰며 실제로는 mini-batch(미니배치)를 써야 한다고 덧붙인다 [@Goodfellow2016].

**오차가 weight까지 가는 길.** 이 장의 첫 질문에 답하면 이렇다. 출력에서 생긴 오차 신호 $\boldsymbol{\delta}^{(L)}$은 layer를 하나 거슬러 오를 때마다 그 layer의 $\mathbf{W}^{(\ell)\top}$을 곱해 앞 layer 출력의 gradient가 되고, 거기에 activation function의 derivative가 곱해져 $\boldsymbol{\delta}^{(\ell-1)}$이 된다. 각 layer의 weight는 자기 $\boldsymbol{\delta}$와 자기 입력의 outer product를 gradient로 받는다. Goodfellow 등은 layer마다 얻는 오차 신호 $\boldsymbol{\delta}$, 곧 그 책의 $\mathbf{a}^{(k)}$에 대한 gradient를, 오차를 줄이려면 그 layer의 $\mathbf{z}^{(\ell)}$이 어떻게 바뀌어야 하는지를 나타내는 것으로 읽을 수 있다고 쓰고, 이 gradient에서 parameter의 gradient를 얻는다고 잇는다 [@Goodfellow2016]. weight gradient로 weight를 고치는 일은 [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)의 optimizer(옵티마이저)가 한다.

### 4.2 손 계산: 2-2-1 network

입력 2개, ReLU hidden unit 2개, logit 하나인 network에 $\mathbf{x} = [1, 2]$, $y = 1$을 넣는다. loss는 §2와 같은 binary cross-entropy다.

$$\mathbf{W}^{(1)} = \begin{bmatrix} 1 & -1 \\ 0.5 & 0.5 \end{bmatrix}, \quad \mathbf{b}^{(1)} = \begin{bmatrix} 0.5 \\ -1 \end{bmatrix}, \quad \mathbf{W}^{(2)} = \begin{bmatrix} 1 & 2 \end{bmatrix}, \quad b^{(2)} = -1$$

forward는 다음과 같다.

$$
\mathbf{z}^{(1)} = [1 - 2 + 0.5,\ 0.5 + 1 - 1] = [-0.5, 0.5]
$$

그리고 $\mathbf{h}^{(1)} = [0, 0.5]$, $z^{(2)} = 1 \cdot 0 + 2 \cdot 0.5 - 1 = 0$이고, $q = 0.5$, $J = 0.693$이다. backward는 위 알고리즘을 그대로 따른다.

1. 출력에서 §2와 같이 $\delta^{(2)} = q - y = -0.5$다. 출력 layer의 gradient는 $\partial J/\partial \mathbf{W}^{(2)} = \delta^{(2)}\mathbf{h}^{(1)\top} = [0, -0.25]$, $\partial J/\partial b^{(2)} = -0.5$다.
2. hidden layer(은닉층)의 출력으로 넘기면 $\partial J/\partial \mathbf{h}^{(1)} = \mathbf{W}^{(2)\top}\delta^{(2)} = [-0.5, -1]$이다.
3. ReLU를 지난다. $\mathbf{z}^{(1)} = [-0.5, 0.5]$에서 derivative가 $[0, 1]$이라 $\boldsymbol{\delta}^{(1)} = [0, -1]$이다.
4. hidden layer의 gradient는 $\partial J/\partial \mathbf{b}^{(1)} = \boldsymbol{\delta}^{(1)} = [0, -1]$이고, weight는 다음과 같다.

    $$\frac{\partial J}{\partial \mathbf{W}^{(1)}} = \boldsymbol{\delta}^{(1)}\mathbf{x}^\top = \begin{bmatrix} 0 & 0 \\ -1 & -2 \end{bmatrix}$$

![2-2-1 network의 computational graph와 forward·backward 값](../figures/04-03-backprop-graph.svg)

그림: 위에서 아래로 forward 값(검정)을 계산하고, loss에서 위로 거슬러 오르며 backward 값(주황)을 계산한다. 첫 hidden unit은 $z^{(1)}_1 = -0.5$라 ReLU에서 0이 되었고, 그 unit의 $\delta$와 weight gradient도 0이다.

첫 hidden unit은 이 예제에서 ReLU의 출력이 0이었다. 그 unit의 $\delta$가 0이라 weight 행과 bias의 gradient도 모두 0이고, 이 예제로는 그 unit의 weight가 바뀌지 않는다. [4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)에서 본 ReLU의 약점, activation이 0인 예제에서는 그 unit이 gradient로 배울 수 없다는 것이 이 0이다.

autograd로 확인한다. `retain_grad()`는 중간 결과 tensor(텐서)의 gradient도 backward 중에 `.grad`에 채워지게 한다 [@PyTorch2026e].

```python
import torch
import torch.nn.functional as F

x = torch.tensor([1.0, 2.0], requires_grad=True)
W1 = torch.tensor([[1.0, -1.0], [0.5, 0.5]], requires_grad=True)   # (D_h, D) = (2, 2)
b1 = torch.tensor([0.5, -1.0], requires_grad=True)
W2 = torch.tensor([[1.0, 2.0]], requires_grad=True)                # (1, D_h)
b2 = torch.tensor([-1.0], requires_grad=True)
z1 = W1 @ x + b1
h1 = torch.relu(z1)
z2 = W2 @ h1 + b2                                                   # logit, y = 1
J = -F.logsigmoid(z2).sum()                                         # y = 1의 binary cross-entropy
for t in (z1, z2):
    t.retain_grad()                                                 # 중간값의 gradient도 남긴다
J.backward()
print(z1.tolist(), h1.tolist(), z2.item(), round(J.item(), 4))
print(z2.grad.tolist(), W2.grad.tolist(), b2.grad.tolist())         # δ⁽²⁾와 출력 layer
print(z1.grad.tolist(), W1.grad.tolist(), b1.grad.tolist())         # δ⁽¹⁾와 hidden layer
print(x.grad.tolist())
```

```text
[-0.5, 0.5] [0.0, 0.5] 0.0 0.6931
[-0.5] [[-0.0, -0.25]] [-0.5]
[0.0, -1.0] [[0.0, 0.0], [-1.0, -2.0]] [0.0, -1.0]
[-0.5, -0.5]
```

둘째 줄부터가 손 계산의 1~4와 같다. `-0.0`은 음수 $-0.5$에 0을 곱한 결과로, 값은 0이다. 마지막 줄은 입력의 gradient $\partial J/\partial \mathbf{x} = \mathbf{W}^{(1)\top}\boldsymbol{\delta}^{(1)} = [-0.5, -0.5]$다. 학습에는 필요 없지만 Baydin 등이 쓰듯 입력에 대한 gradient도 같은 backward pass에서 얻을 수 있다 [@Baydin2018].

### 4.3 forward가 저장하고 backward가 쓴다

알고리즘에서 layer $\ell$의 backward는 weight gradient에 $\mathbf{h}^{(\ell-1)}$을, activation function의 derivative에 $\mathbf{z}^{(\ell-1)}$을 쓴다. 이 값은 forward 때 이미 계산했으니 버리지 않고 저장해 둔다. 2-layer MLP에서 forward의 각 단계가 무엇을 남기고 backward의 어느 단계가 그것을 쓰는지 그리면 다음과 같다.

```mermaid
flowchart TD
  F1["forward ①<br/>Z⁽¹⁾ = XW⁽¹⁾ᵀ + b⁽¹⁾"] --> F2["forward ②<br/>H⁽¹⁾ = ReLU(Z⁽¹⁾)"]
  F2 --> F3["forward ③<br/>Z⁽²⁾ = H⁽¹⁾W⁽²⁾ᵀ + b⁽²⁾"]
  F3 --> F4["forward ④<br/>J = cross-entropy"]
  F4 --> B1["backward ①<br/>dZ⁽²⁾ = (Q − Y)/B"]
  B1 --> B2["backward ②<br/>dW⁽²⁾ = dZ⁽²⁾ᵀH⁽¹⁾<br/>dH⁽¹⁾ = dZ⁽²⁾W⁽²⁾"]
  B2 --> B3["backward ③<br/>dZ⁽¹⁾ = dH⁽¹⁾ ⊙ ReLU′(Z⁽¹⁾)"]
  B3 --> B4["backward ④<br/>dW⁽¹⁾ = dZ⁽¹⁾ᵀX"]
  F3 -. "Z⁽²⁾" .-> B1
  F2 -. "H⁽¹⁾" .-> B2
  F1 -. "Z⁽¹⁾" .-> B3
  F1 -. "X" .-> B4
```

그림: 실선은 계산 순서이고, 점선은 forward가 저장한 값이 backward의 어느 단계에서 쓰이는지를 가리킨다. 먼저 저장한 값일수록 backward의 늦은 단계에서 쓰인다. backward ①의 $(\mathbf{Q} - \mathbf{Y})/B$는 softmax 확률 $\mathbf{Q}$와 정답 $\mathbf{Y}$로 쓴 logit의 gradient이고, §5.1에서 유도한다.

backward의 계산은 forward의 계산 순서를 정확히 거꾸로 진행한다 [@Goodfellow2016]. 그래서 forward에서 가장 먼저 저장한 첫 layer의 값이 backward의 마지막까지 남는다. Goodfellow 등은 MLP 예시에서 주된 메모리 비용이 hidden layer activation function의 입력, 곧 이 장의 $\mathbf{Z}$를 저장하는 것이고, 그 값은 계산된 때부터 backward pass가 같은 지점에 돌아올 때까지 저장된다고 쓴다 [@Goodfellow2016]. 그 예시에서 메모리 비용은 mini-batch의 예제 수와 hidden unit 수의 곱에 비례한다 [@Goodfellow2016]. 저장한 값의 바이트 수와 줄이는 법은 [4.8장 §3.2](04-08-gpu-memory.md#32-저장한-activation)에서 본다.

### 4.4 Jacobian을 만들지 않는다

[2.2장 §6](../part02-math-and-tools/02-02-derivatives-gradients.md#6-심화-vector를-내는-함수와-jacobian)에서 backpropagation은 graph의 연산마다 Jacobian(야코비 행렬)과 gradient의 곱을 계산하고, PyTorch에서 연산의 backward가 정하는 것이 vector-Jacobian product라고 보았다. layer 하나에서 그 곱이 $\mathbf{G}\mathbf{W}$다.

Jacobian 자체를 만들면 얼마나 큰지 세 본다. `nn.Linear(784, 128)`에 $B = 64$를 넣으면 $\mathbf{Z}$의 원소는 $64 \cdot 128 = 8{,}192$개, $\mathbf{H}$의 원소는 $64 \cdot 784 = 50{,}176$개다. $\partial\mathbf{Z}/\partial\mathbf{H}$ Jacobian은 `(8192, 50176)`이고 원소가 411,041,792개라, float32로 1.64 GB다. 그런데 예제 $i$의 출력은 예제 $i$의 입력에만 의존하므로 0이 아닐 수 있는 원소는 그중 $1/B$, 곧 64분의 1뿐이다. 그 원소들도 $\mathbf{W}$의 원소를 예제마다 다시 적은 것이다. $\mathbf{G}\mathbf{W}$는 이 matrix를 만들지 않고 `(64, 784)` 결과를 바로 낸다. Baydin 등도 reverse mode가 transpose한 Jacobian과 vector의 곱을 matrix를 만들지 않고 계산한다고 쓴다 [@Baydin2018].

### 4.5 forward mode와 비교

Baydin 등은 automatic differentiation을 forward mode와 reverse mode로 나눈다. forward mode는 중간 변수마다 입력 하나에 대한 derivative를 붙여 원래 값과 나란히 앞으로 계산하고, forward pass 한 번에 Jacobian의 열 하나를 얻는다 [@Baydin2018]. reverse mode는 먼저 코드를 앞으로 실행해 중간 변수를 채우고 의존 관계를 기록한 뒤, derivative를 출력에서 입력 쪽으로 거꾸로 전한다 [@Baydin2018]. 입력 $n$개에서 scalar 하나를 내는 함수의 gradient는 reverse mode로는 한 번에 얻지만 forward mode로는 $n$번 계산해야 한다 [@Baydin2018]. [2.2장 §6](../part02-math-and-tools/02-02-derivatives-gradients.md#6-심화-vector를-내는-함수와-jacobian)의 $\mathbf{f}(x_1, x_2) = [x_1^2, x_1x_2]$를 점 $(1, 2)$에서 보면, forward mode는 입력 방향 $[1, 0]$을 붙여 앞으로 한 번 계산해 Jacobian의 첫 열 $[2, 2]$를 얻고, 둘째 열 $[0, 1]$은 방향 $[0, 1]$로 한 번 더 계산해야 얻는다. 2.2장 §6의 $\mathbf{J}^\top[1, 3] = [8, 3]$은 출력 쪽 vector $[1, 3]$에서 거꾸로 한 번 계산하는 reverse mode로 얻는 값이다.

학습의 loss는 parameter 전체를 입력으로 받아 scalar 하나를 내는 함수다. 784-128-10이면 forward mode는 gradient 하나에 pass를 101,770번 해야 한다. Baydin 등은 machine learning(머신러닝)이 주로 많은 parameter에 대한 scalar objective function(목적 함수)의 gradient를 다루기 때문에 backpropagation 형태의 reverse mode가 중심 기법이 된다고 쓴다 [@Baydin2018].

Goodfellow 등은 두 방식의 차이를 Jacobian matrix의 곱을 어느 끝부터 곱하느냐로 설명한다 [@Goodfellow2016]. [2.2장 §6](../part02-math-and-tools/02-02-derivatives-gradients.md#6-심화-vector를-내는-함수와-jacobian)에서 본, 끝에서부터 거꾸로 곱해 matrix와 vector의 곱만 쓰는 순서를 그 책은 backward mode라 부르고, 이것이 reverse mode다 [@Goodfellow2016]. 반대 끝부터 곱하면 matrix끼리의 곱이 이어져 훨씬 비싸다 [@Goodfellow2016]. graph의 출력이 입력보다 많을 때는 forward mode가 나을 때가 있다 [@Goodfellow2016]. PyTorch 논문도 출력이 입력보다 많은 함수에는 forward mode가 더 효율적이지만 machine learning에서는 덜 흔한 경우라고 쓴다 [@Paszke2019]. PyTorch 2.11에는 forward mode automatic differentiation API(`torch.autograd.forward_ad`)가 beta 단계로 있다 [@PyTorch2026e].

> **핵심** backward는 forward의 순서를 거꾸로 밟으며 layer마다 $\mathbf{G}\mathbf{W}$로 오차 신호를 앞 layer에 넘기고 $\mathbf{G}^\top\mathbf{H}$로 weight gradient를 낸다. Jacobian을 만들지 않고, scalar loss의 gradient를 parameter 전체에 대해 한 번에 얻는다.

## 5. 직접 구현과 검산

### 5.1 softmax와 cross-entropy의 backward

classification(분류) network의 마지막은 logit $\mathbf{z}$에 softmax를 씌운 확률 $\mathbf{q}$와 정답의 cross-entropy다. 정답 class를 $c$, class 수를 $K$라 하면, [2.4장 §5.1](../part02-math-and-tools/02-04-information-theory.md#51-정답이-one-hot이면-정답-class의--log-q)에서 예제 하나의 loss를 logit으로 이렇게 썼다. 예제 하나($B = 1$)이므로 batch 평균 loss $J$가 곧 이 값이다.

$$J = -\log q_c = -z_c + \log \sum_{j=1}^{K} \exp(z_j)$$

logit $z_k$로 미분한다. 첫 항은 $k = c$일 때만 $-1$이고 나머지에서는 0이다. 둘째 항의 derivative는 $\exp(z_k)/\sum_j \exp(z_j)$, 곧 softmax 출력 $q_k$다. 정답을 one-hot encoding(원-핫 인코딩)으로 쓴 vector $\mathbf{y}$로 나타내면($y_k$는 $k = c$일 때 1, 아니면 0) 다음을 얻는다.

$$\frac{\partial J}{\partial z_k} = q_k - y_k$$

Goodfellow 등도 softmax와 cross-entropy를 이으면 $z_i$에 대한 derivative가 $q_i - p_i$라는 단순한 꼴이 된다고 적는다 [@Goodfellow2016]. 그 책의 $p_i$가 이 책의 $y_i$다. §2의 $q - y$는 class가 둘일 때의 같은 모양이다.

batch에서는 예제마다의 $\mathbf{q}$와 $\mathbf{y}$를 행으로 쌓은 `(B, K)` matrix를 $\mathbf{Q}$와 $\mathbf{Y}$라 쓴다. PyTorch의 `nn.CrossEntropyLoss`는 class마다 softmax를 거치지 않은 logit을 입력으로 받고, `reduction`의 기본값 `'mean'`으로 batch 평균을 낸다 [@PyTorch2026e]. 평균의 $1/B$가 붙으므로, logit `(B, K)`인 $\mathbf{Z}$에 대해 다음과 같다.

$$\frac{\partial J}{\partial \mathbf{Z}} = \frac{1}{B}(\mathbf{Q} - \mathbf{Y})$$

2.4장의 logit $[2.0, 1.0, 0.1]$에서 정답이 첫째 class이면 $\mathbf{q} = [0.659, 0.242, 0.099]$이고 $\mathbf{q} - \mathbf{y} = [-0.341, 0.242, 0.099]$다. 원소의 합은 0이다. $\mathbf{q}$와 $\mathbf{y}$가 모두 합이 1이기 때문이다. logit을 직접 고칠 수 있는 변수로 보고 gradient의 반대 방향으로 한 step 움직인다면, 정답 class의 logit은 $1 - q_c$에 비례해 커지고 나머지 logit은 자기 확률 $q_k$에 비례해 작아진다. 실제 학습 step이 바꾸는 것은 parameter이고 logit은 그 결과로 움직이므로, network에서는 class마다 이 비례가 그대로 성립하지 않는다. $\mathbf{q} - \mathbf{y}$는 §4.1의 $\boldsymbol{\delta}^{(L)}$로서 parameter gradient를 계산하는 출발점이다.

Goodfellow 등은 backpropagation 알고리즘 자체는 gradient를 이렇게 단순하게 만들지 못하고, 원래 graph의 log와 exp 연산을 모두 거쳐 gradient를 전한다고 쓴다 [@Goodfellow2016]. 직접 구현할 때는 이 단순한 꼴을 바로 쓴다. PyTorch의 loss가 확률이 아니라 logit을 받는 까닭은 [4.4장 §3](04-04-loss-functions.md#3-classification-logit을-받는-loss)에서 본다.

### 5.2 2-layer MLP를 직접 짜기

`D`-`D_h`-`K` MLP(여기서는 4-5-3)의 backward를 tensor 연산으로 짜고 autograd와 비교한다. forward는 $\mathbf{Z}^{(1)} = \mathbf{X}\mathbf{W}^{(1)\top} + \mathbf{b}^{(1)}$, $\mathbf{H}^{(1)} = \mathrm{ReLU}(\mathbf{Z}^{(1)})$, $\mathbf{Z}^{(2)} = \mathbf{H}^{(1)}\mathbf{W}^{(2)\top} + \mathbf{b}^{(2)}$이다. backward는 §5.1의 `dZ2`에서 시작해 §3의 식을 두 번 쓴다. 비교는 float64로 한다. float32의 반올림 오차가 구현의 차이를 가리지 않게 하려는 것이다.

```python
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)                  # 비교하는 계산은 float64로
torch.manual_seed(0)
B, D, D_h, K = 8, 4, 5, 3
X, y = torch.randn(B, D), torch.randint(0, K, (B,))
W1, b1, W2, b2 = [torch.randn(s, requires_grad=True) for s in [(D_h, D), (D_h,), (K, D_h), (K,)]]
Z1 = X @ W1.T + b1                                      # forward: Z1, H1, Z2를 남겨 둔다
H1 = torch.relu(Z1)
Z2 = H1 @ W2.T + b2                                     # logit (B, K)
Z2.retain_grad()
torch.nn.CrossEntropyLoss()(Z2, y).backward()           # autograd, batch 평균
with torch.no_grad():                                   # 직접 구현한 backward
    dZ2 = (Z2.softmax(dim=1) - F.one_hot(y, K)) / B     # (Q - Y)/B
    dW2, db2 = dZ2.T @ H1, dZ2.sum(0)
    dZ1 = (dZ2 @ W2) * (Z1 > 0)                         # dH1에 ReLU의 derivative를 곱한다
    dW1, db1 = dZ1.T @ X, dZ1.sum(0)
for mine, ref in zip([dZ2, dW1, db1, dW2, db2], [Z2, W1, b1, W2, b2]):
    print(tuple(mine.shape), (mine - ref.grad).abs().max().item())
```

```text
(8, 3) 1.3877787807814457e-17
(5, 4) 2.0816681711721685e-17
(5,) 5.551115123125783e-17
(3, 5) 5.551115123125783e-17
(3,) 2.220446049250313e-16
```

다섯 줄은 차례로 `dZ2`, `W1`, `b1`, `W2`, `b2`의 gradient이고, 각 줄은 shape와 autograd 값과의 최대 절대 차이다. 첫 줄은 $(\mathbf{Q} - \mathbf{Y})/B$를 `Z2.grad`와 바로 비교한 것이다. 모든 차이가 $2.3 \times 10^{-16}$보다 작아 float64의 반올림 수준이다. `(Z1 > 0)`은 참·거짓 tensor이고, 곱하면 1과 0으로 쓰여 §3.2의 ReLU derivative가 된다. `with torch.no_grad():` 안의 계산은 graph에 기록하지 않는다([2.5장 §4.5](../part02-math-and-tools/02-05-pytorch-basics.md#45-gradient가-필요-없을-때-no_grad와-detach)).

### 5.3 centered difference로 검산

autograd와 같다는 것만으로는 둘이 같은 실수를 했을 가능성을 지우지 못한다. derivative의 정의로 돌아가 직접 재는 검산도 한다. Goodfellow 등은 gradient 계산을 직접 구현하거나 미분 라이브러리에 새 연산을 더할 때 흔한 오류가 gradient 식을 잘못 구현하는 것이고, 구현한 derivative를 finite difference로 계산한 derivative와 비교해 확인할 수 있다고 쓴다 [@Goodfellow2016]. 이 책은 이 확인을 gradient checking(기울기 검사)이라 부른다.

```python
import torch

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
B, D, D_h, K = 8, 4, 5, 3
X, y = torch.randn(B, D), torch.randint(0, K, (B,))
P = [torch.randn(s, requires_grad=True) for s in [(D_h, D), (D_h,), (K, D_h), (K,)]]
J = lambda W1, b1, W2, b2: torch.nn.CrossEntropyLoss()(torch.relu(X @ W1.T + b1) @ W2.T + b2, y)
J(*P).backward()                                        # autograd
eps = 1e-6
for k, idx in [(0, (2, 1)), (1, (3,)), (2, (0, 4)), (3, (1,))]:   # W1, b1, W2, b2에서 원소 하나씩
    plus = [p.detach().clone() for p in P]
    minus = [p.detach().clone() for p in P]
    plus[k][idx] += eps
    minus[k][idx] -= eps
    num = (J(*plus) - J(*minus)) / (2 * eps)            # centered difference
    print(k, idx, round(num.item(), 6), f"{abs(P[k].grad[idx] - num).item():.1e}")
```

```text
0 (2, 1) -0.131787 1.4e-10
1 (3,) 0.394282 2.7e-11
2 (0, 4) 2.062734 2.7e-10
3 (1,) -0.219386 1.2e-10
```

§5.2와 같은 데이터와 parameter다. 각 줄은 parameter 번호, 원소의 위치, centered difference로 잰 derivative, autograd 값과의 차이다. 차이는 $3 \times 10^{-10}$보다 작다. 근사이므로 §5.2의 $10^{-16}$ 수준까지는 맞지 않는다.

검산의 설정에는 까닭이 있다.

- **float64로 한다.** 숫자를 유한한 자릿수로 계산하므로, 입력에 더하는 작은 변화는 반올림되어 사라지지 않을 만큼 커야 한다 [@Goodfellow2016]. [2.2장 §5.2](../part02-math-and-tools/02-02-derivatives-gradients.md#52-h는-얼마로-잡나)에서 $h$를 너무 줄이면 반올림 오차가 커지는 것을 보았다. PyTorch의 `gradcheck`도 기본값이 double(float64) 입력에 맞춰져 있어, float32처럼 자릿수가 적은 입력에서는 실패하기 쉽다고 문서에 적혀 있다 [@PyTorch2026e].
- **ReLU가 꺾이는 점을 피한다.** ReLU는 $z = 0$에서 미분할 수 없다. 미분할 수 없는 점에서는 finite difference로 계산한 gradient가 해석적 gradient와 달라 검사가 실패할 수 있고, 둘 중 하나가 틀렸기 때문은 아닐 수 있다 [@PyTorch2026e]. 이 예의 ReLU 입력 `Z1`은 0에서 가장 가까운 원소도 0.0796 떨어져 있어, $\pm 10^{-6}$ 옮겨도 꺾이는 점을 넘지 않는다.
- **원소 몇 개만 고른다.** finite difference는 한 번에 derivative 하나만 구한다 [@Goodfellow2016]. 원소마다 loss를 두 번 계산하므로 모든 원소를 재려면 2.2장 §5.3의 $2n$번이 든다.

[`book/code/part04/04-03-backpropagation/`](../code/part04/04-03-backpropagation/README.md)의 스크립트는 같은 직접 구현을 2-16-3 MLP에 쓴다. 데이터는 2차원 점을 원점에서의 거리로 세 class로 나눈 synthetic data(합성 데이터)이고, 앞 400개로 학습하고 뒤 200개로 잰다. 초기값에서 float64로 재면 직접 구현과 autograd의 최대 차이가 $2.8 \times 10^{-17}$, parameter 99개 모두를 centered difference로 잰 값과의 최대 차이가 $2.3 \times 10^{-10}$이었고, 이때 loss를 198번 계산했다. 직접 구현한 gradient로 parameter를 고친 학습과 autograd에 momentum(모멘텀) 없는 `torch.optim.SGD`를 쓴 학습도 비교했다. 설정은 둘 다 float32, 학습 예제 400개 전부를 한 batch로, learning rate(학습률) 0.5, 1000 step이다. 마지막 step의 train loss는 둘 다 0.0709, test accuracy(정확도)는 둘 다 0.970이었다. 두 쪽 parameter의 차이는 최대 $1.7 \times 10^{-6}$이었다. 같은 식이라도 연산 순서가 다르면 float32의 반올림이 조금씩 달라진다. 이 스크립트와 이 장의 본문 코드 블록의 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개이고, 새 프로세스로 두 번 돌려 출력이 같았다.

## 6. autograd가 대신하는 것

### 6.1 연산마다 backward 규칙

[2.5장 §4.2](../part02-math-and-tools/02-05-pytorch-basics.md#42-forward에서-쌓고-backward에서-거꾸로)에서 autograd는 forward를 실행하며 graph를 기록하고, `backward()`가 그 graph를 거꾸로 따라간다고 보았다. 거꾸로 따라가며 하는 일이 §3~§5의 계산이다. PyTorch 문서는 autograd를 reverse automatic differentiation 시스템이라 부른다 [@PyTorch2026].

Goodfellow 등은 연산마다 bprop이라는 backward 연산이 딸려 있고, backpropagation 알고리즘 자체는 미분 규칙을 알 필요 없이 각 연산의 bprop을 알맞은 인자로 부르기만 한다고 쓴다 [@Goodfellow2016]. 두 개 이상의 경로로 닿는 node에서는 경로마다 온 gradient를 더한다 [@Goodfellow2016]. 2.2장 §4.3의 규칙 그대로다. deep learning(딥러닝) 라이브러리는 보통 연산과 그 bprop을 함께 제공하고, 라이브러리에 새 연산을 더하려는 사용자는 그 bprop을 보통 손으로 유도해야 한다 [@Goodfellow2016]. PyTorch에서 그 자리가 `torch.autograd.Function`이다.

### 6.2 autograd.Function으로 ReLU 정의하기

PyTorch 문서에 따르면 autograd에 연산을 더하려면 연산마다 `Function` 하위 클래스를 구현한다 [@PyTorch2026e]. `forward()`는 연산을 하는 코드이고 `backward()`는 gradient 식을 정한다 [@PyTorch2026e]. `backward()`는 출력마다 그 출력에 대한 gradient를 받아, 입력마다 그 입력에 대한 gradient를 돌려준다 [@PyTorch2026e]. backward에 필요한 tensor는 `ctx.save_for_backward()`로 저장하고 `ctx.saved_tensors`로 꺼낸다 [@PyTorch2026]. 이렇게 저장하면 그 Function의 backward가 끝나는 즉시 지울 수 있다 [@PyTorch2026e]. 쓸 때는 `forward()`를 직접 부르지 않고 class method `apply`를 부른다 [@PyTorch2026e].

```python
import torch

class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)                        # backward가 쓸 입력을 저장한다
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):                     # 출력의 gradient를 받아
        (x,) = ctx.saved_tensors
        return grad_output * (x > 0)                    # 입력의 gradient를 돌려준다

torch.manual_seed(0)
x = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
(g_mine,) = torch.autograd.grad(MyReLU.apply(x).sum(), x)
(g_ref,) = torch.autograd.grad(torch.relu(x).sum(), x)
print((g_mine - g_ref).abs().max().item())
print(torch.autograd.gradcheck(MyReLU.apply, (x,)))
```

```text
0.0
True
```

`MyReLU`의 backward는 §3.2의 식 그대로, 받은 gradient에 $x > 0$인 자리의 1을 곱한다. gradient가 `torch.relu`와 최대 차이 0.0으로 같았다. PyTorch 문서는 직접 짠 backward를 `torch.autograd.gradcheck()`로 확인하기를 권한다 [@PyTorch2026e]. `gradcheck`는 backward로 계산한 Jacobian과 finite difference로 계산한 Jacobian을 원소마다 비교한다 [@PyTorch2026e]. 기본값은 `eps=1e-06`, `atol=1e-05`, `rtol=0.001`이다 [@PyTorch2026e]. 결과 `True`는 이 기준을 통과했다는 뜻이다. 입력에서 0에 가장 가까운 원소도 0.0200 떨어져 있어, `eps`만큼 옮겨도 꺾이는 점을 넘지 않았다.

**무엇을 저장할지는 연산마다 다르다.** 어떤 연산은 backward를 하려고 forward 중에 중간 결과를 저장해야 한다. 예를 들어 $x \mapsto x^2$은 gradient 계산을 위해 입력 $x$를 저장한다 [@PyTorch2026]. PyTorch가 정의한 연산은 필요한 tensor를 자동으로 저장하고, 무엇을 저장했는지는 `grad_fn`의 `_saved`로 시작하는 속성으로 살펴볼 수 있다 [@PyTorch2026]. 문서의 예로 `x.pow(2)`는 `_saved_self`에 입력을, `x.exp()`는 `_saved_result`에 결과를 둔다 [@PyTorch2026]. 문서는 이 속성을 교육이나 디버깅을 위해 살펴보는 용도로 든다 [@PyTorch2026].

```python
import torch

x = torch.tensor([-1.0, 0.5, 2.0], requires_grad=True)
sq, ex, re = x ** 2, x.exp(), torch.relu(x)
print(type(sq.grad_fn).__name__, torch.equal(sq.grad_fn._saved_self, x))     # 입력을 저장
print(type(ex.grad_fn).__name__, torch.equal(ex.grad_fn._saved_result, ex))  # 결과를 저장
print(type(re.grad_fn).__name__, torch.equal(re.grad_fn._saved_result, re))  # 결과를 저장
```

```text
PowBackward0 True
ExpBackward0 True
ReluBackward0 True
```

$x^2$의 derivative $2x$에는 입력이 필요하고, $e^x$의 derivative는 $e^x$ 자신이라 결과만 있으면 된다. PyTorch 2.11의 내장 ReLU는 입력이 아니라 결과를 저장했다. ReLU의 결과는 입력이 양수인 자리에서만 양수라, 결과로도 입력이 양수였던 자리를 가리키는 같은 참·거짓 tensor를 만들 수 있다. 위의 `MyReLU`가 입력을 저장한 것은 한 가지 선택이다.

**언제 직접 짜나.** PyTorch 문서는 미분할 수 없는 계산이나 NumPy처럼 PyTorch 밖의 라이브러리를 쓰면서 autograd와 이어야 할 때, 또는 연산을 합쳐 backward용으로 저장하는 buffer를 줄이고 싶을 때 `Function`을 직접 짜라고 한다 [@PyTorch2026e]. PyTorch 내장 연산으로 쓸 수 있는 함수는 backward graph가 대개 이미 기록되므로 backward를 직접 구현할 필요가 없다 [@PyTorch2026e]. 이 장의 `MyReLU`는 원리를 보려고 짠 것이고, 실제 모델에서는 `torch.relu`를 쓴다.

### 6.3 backpropagation과 automatic differentiation

Goodfellow 등은 그 책이 설명한 backpropagation 알고리즘이 automatic differentiation의 한 방법이고, reverse mode accumulation이라는 더 넓은 기법의 특수한 경우라고 쓴다 [@Goodfellow2016]. Baydin 등도 machine learning의 backpropagation이 network를 계산하는 함수와 objective function을 합성한 함수에 reverse mode automatic differentiation을 적용한 것과 본질적으로 같고, reverse mode가 backpropagation의 생각을 더 넓은 계산으로 넓힌다고 쓴다 [@Baydin2018]. 2.2장 §5.3의 「backpropagation은 automatic differentiation의 한 경우」를 더 정확히 말하면, neural network(신경망)의 gradient를 구하는 reverse mode다. Goodfellow 등은 현대 소프트웨어 구현이 어떤 computational graph도 다루는 일반적인 꼴의 backpropagation에 기반한다고 쓴다 [@Goodfellow2016]. PyTorch의 autograd도 layer가 아니라 실행한 연산 하나하나를 graph에 기록하고 거꾸로 따라간다.

## 7. 곱으로 전해지는 gradient

§4.1의 $\boldsymbol{\delta}^{(\ell-1)}$ 식을 layer 1까지 펼치면, $\boldsymbol{\delta}^{(1)}$에는 뒤 layer들의 $\mathbf{W}^{(\ell)\top}$과 그 앞 layer의 $\phi'(\mathbf{z}^{(\ell-1)})$이 차례로 곱해져 있다. layer마다 unit이 하나인 network라면 matrix가 숫자가 되어 곱이 그대로 보인다.

$$\delta^{(1)} = \delta^{(L)}\prod_{\ell=2}^{L} w^{(\ell)}\,\phi'\big(z^{(\ell-1)}\big)$$

$w^{(\ell)}$은 layer $\ell$의 weight 하나, $z^{(\ell-1)}$은 layer $\ell - 1$의 pre-activation 하나다. sigmoid의 derivative $\sigma(z)\big(1 - \sigma(z)\big)$는 $z = 0$에서 가장 커도 $1/4$이다([4.2장 §3.2](04-02-neurons-mlp.md#32-sigmoidtanhrelu)). weight가 모두 1이고 sigmoid를 열 번 지나면 이 곱은 아무리 커도 $(1/4)^{10} = 9.54 \times 10^{-7}$이다. 입력에서 출력까지 sigmoid unit 10개를 잇고, layer마다의 $z$가 0이 되도록 bias를 맞춰 확인한다.

```python
import torch

for w in [1.0, 4.0, 8.0]:
    x = torch.tensor(0.0, requires_grad=True)
    h = torch.sigmoid(w * x)                            # 첫 layer: z = 0
    for layer in range(9):
        h = torch.sigmoid(w * h - w / 2)                # h = 0.5라 z가 다시 0
    h.backward()
    print(w, x.grad.item(), (w / 4) ** 10)              # sigmoid′(0) = 1/4
```

```text
1.0 9.5367431640625e-07 9.5367431640625e-07
4.0 1.0 1.0
8.0 1024.0 1024.0
```

layer마다 $z = 0$이라 $\phi'$이 최댓값 $1/4$이고, 출력의 입력에 대한 derivative는 $(w/4)^{10}$이다. weight가 1이면 $9.5 \times 10^{-7}$로 사라질 만큼 작고, 4면 $\phi'$의 $1/4$을 상쇄해 1이 되고, 8이면 1024로 커진다. 출력 쪽에서 보면 입력 쪽 layer의 gradient가 뒤 layer들의 weight와 $\phi'$의 곱에 따라 줄거나 커진다는 뜻이다.

이 장은 gradient가 layer마다의 곱으로 전해진다는 데서 멈춘다. [4.7장 §3](04-07-training-stability.md#3-vanishingexploding-gradient와-꺼진-relu-unit)에서 이 현상의 이름과 대처를 본다.

> **핵심** 앞 layer의 gradient는 뒤 layer들의 weight와 activation function derivative의 곱을 거쳐 온다. 이 곱이 1보다 훨씬 작거나 크면 입력 쪽 layer의 gradient가 사라지거나 커진다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| backpropagation과 gradient descent(경사 하강법) | backpropagation은 gradient를 계산하는 방법만 가리키고, 그 gradient로 학습하는 일은 stochastic gradient descent(SGD, 확률적 경사 하강법) 같은 다른 알고리즘이 한다 [@Goodfellow2016]. 코드에서는 `loss.backward()`가 앞의 일, `opt.step()`이 뒤의 일이다([4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)) |
| backward pass와 backpropagation | backward pass는 §1에서 정의한 계산 단계의 이름이다. Baydin 등은 reverse mode의 두 단계 가운데 둘째 단계에서 derivative를 계산한다고 쓴다 [@Baydin2018]. backpropagation은 이 단계에서 하는 계산 방법의 이름이다 |
| automatic differentiation·symbolic differentiation(기호 미분)·numerical differentiation(수치 미분) | Baydin 등은 프로그램에서 derivative를 구하는 방법을 손으로 유도해 코딩하기, finite difference를 쓰는 numerical differentiation, 컴퓨터 대수 시스템의 symbolic differentiation, automatic differentiation으로 나눈다 [@Baydin2018]. symbolic differentiation은 derivative 식을 만들고, 그 식이 원래 식보다 지수적으로 커질 수 있다 [@Baydin2018]. automatic differentiation은 식이 아니라 derivative의 수치를 내고 그 계산에 미분 규칙을 쓰지만, numerical differentiation도 symbolic differentiation도 아니다 [@Baydin2018] |
| `.grad`가 비어 있는 tensor | backward pass에서 `.grad`에 gradient가 쌓이는 것은 `requires_grad=True`인 leaf tensor뿐이다 [@PyTorch2026]. 중간 결과인 `Z1`·`Z2`의 `.grad`는 비어 있고(None), 보려면 backward 전에 `retain_grad()`를 부른다 [@PyTorch2026e]. §5.2가 `dZ2`를 비교한 방법이다 |
| 직접 구현한 backward와 `gradcheck` | 직접 구현한 backward는 식을 계산하고, `gradcheck`는 그 식을 finite difference와 비교해 확인한다. 학습에는 앞의 것을 쓰고, 뒤의 것은 구현을 검사할 때만 쓴다 |

> **표준과 관례** backpropagation이 가리키는 범위는 문서마다 다르다. Goodfellow 등은 이 말이 gradient를 계산하는 방법만을 가리킨다고 쓴다 [@Goodfellow2016]. Rumelhart·Hinton·Williams의 1986년 Nature 논문 초록은 back-propagation을, network의 실제 출력과 원하는 출력의 차이를 줄이도록 연결 weight를 반복해서 조정하는 새 학습 절차로 기술한다 [@Rumelhart1986]. Google의 용어집은 backpropagation을 neural network에서 gradient descent를 구현하는 알고리즘으로 정의한다 [@Google2026]. 이 책은 Goodfellow 등처럼 gradient 계산까지를 backpropagation이라 하고, weight를 고치는 일은 optimizer의 일로 나눈다. Goodfellow 등과 Baydin 등은 모두 Rumelhart 등이 이 방법을 널리 알렸다고 쓴다 [@Goodfellow2016; @Baydin2018].

## 정리

- finite difference는 parameter $n$개에 loss를 $2n$번 계산하고, forward mode automatic differentiation은 gradient 하나에 $n$번 계산한다. backpropagation은 reverse mode라 forward 한 번과 backward 한 번으로 gradient 전체를 얻고, 비용은 forward의 상수배다. 대가로 forward의 중간값을 backward가 쓸 때까지 저장한다.
- layer 하나 $\mathbf{Z} = \mathbf{H}\mathbf{W}^\top + \mathbf{b}$는 $\mathbf{G} = \partial J/\partial\mathbf{Z}$를 받아 $\mathbf{G}^\top\mathbf{H}$ `(out, in)`, $\mathbf{G}$의 batch 축 합 `(out,)`, $\mathbf{G}\mathbf{W}$ `(B, in)`을 낸다. activation function은 $\odot\,\phi'(\mathbf{Z})$다. 식은 원소 하나로 유도하거나 shape로 맞춰 되살릴 수 있다.
- weight gradient는 예제마다의 $\boldsymbol{\delta}$와 layer 입력의 outer product를 더한 것이라 rank가 $B$ 이하다.
- 오차 신호 $\boldsymbol{\delta}^{(\ell)}$는 $\mathbf{W}^{(\ell)\top}$을 곱하고 $\phi'$을 곱해 앞 layer로 간다. ReLU에서 0이 된 unit은 그 예제에서 gradient를 받지 못한다. backward는 forward의 순서를 정확히 거꾸로 밟고, Jacobian을 만들지 않는다.
- softmax와 cross-entropy를 이은 batch 평균 loss를 logit으로 미분하면 $\partial J/\partial\mathbf{Z} = (\mathbf{Q} - \mathbf{Y})/B$다. 이 식으로 짠 2-layer MLP의 backward는 autograd와 float64 반올림 수준으로, centered difference와 $10^{-10}$ 수준으로 맞았고, 그 gradient로 학습한 결과도 autograd와 같았다.
- autograd는 연산마다의 backward 규칙을 거꾸로 부르는 reverse mode automatic differentiation이다. 새 연산은 `torch.autograd.Function`의 `forward`·`backward`로 정의하고, `ctx.save_for_backward`로 필요한 값을 저장하며, `gradcheck`로 float64에서 확인한다.
- 앞 layer의 gradient는 뒤 layer들의 weight와 $\phi'$의 곱이다. sigmoid는 $\phi' \le 1/4$이라 weight가 1이면 열 번에 $10^{-6}$ 아래로 준다.

## 확인 문제

1. 입력 `(B, in) = (32, 100)`을 받아 `(32, 10)`을 내는 layer에 $\mathbf{G} = \partial J/\partial\mathbf{Z}$가 내려왔다. $\partial J/\partial\mathbf{W}$, $\partial J/\partial\mathbf{b}$, $\partial J/\partial\mathbf{H}$의 식과 shape는 무엇인가? $\partial J/\partial\mathbf{W}$의 rank는 최대 얼마인가?
2. ReLU를 `torch.autograd.Function`으로 짤 때 forward에서 무엇을 저장해야 하나? 입력 대신 출력을 저장해도 되는가?
3. §4.2의 2-2-1 network에서 $\mathbf{x} = [1, 2]$와 parameter는 그대로 두고 정답만 $y = 0$으로 바꾸면 $\delta^{(2)}$, $\boldsymbol{\delta}^{(1)}$, $\partial J/\partial\mathbf{W}^{(1)}$은 얼마인가?
4. parameter가 100만 개인 network에서 loss의 gradient를 forward mode, reverse mode, centered difference로 구하면 각각 계산을 몇 번 해야 하나? 학습에서 reverse mode를 쓰는 까닭은 무엇인가?

<details>
<summary>답</summary>

1. $\partial J/\partial\mathbf{W} = \mathbf{G}^\top\mathbf{H}$로 `(10, 32)`와 `(32, 100)`의 곱이라 `(10, 100)`, $\partial J/\partial\mathbf{b}$는 $\mathbf{G}$를 batch 축으로 더한 `(10,)`, $\partial J/\partial\mathbf{H} = \mathbf{G}\mathbf{W}$로 `(32, 10)`과 `(10, 100)`의 곱이라 `(32, 100)`이다. 각각 $\mathbf{W}$·$\mathbf{b}$·$\mathbf{H}$와 shape가 같다. $\mathbf{G}^\top\mathbf{H}$는 outer product 32개의 합이라 rank가 32를 넘지 못한다. 또 열이 모두 10차원 vector라 linearly independent(선형 독립)한 열이 10개를 넘을 수 없으므로, rank는 최대 10이다.
2. backward는 받은 gradient에 입력이 양수인 자리의 1을 곱하므로, 입력이 양수였는지를 알 수 있는 것을 저장하면 된다. 입력을 저장해도 되고, ReLU의 출력은 입력이 양수인 자리에서만 양수라 출력을 저장해도 입력이 양수였던 자리를 가리키는 같은 참·거짓 tensor를 만들 수 있다. §6.2의 `MyReLU`는 입력을, PyTorch 2.11의 내장 ReLU는 결과를 저장했다.
3. forward는 그대로라 $q = 0.5$이고 $\delta^{(2)} = q - y = 0.5$다. $\partial J/\partial\mathbf{h}^{(1)} = \mathbf{W}^{(2)\top}\delta^{(2)} = [0.5, 1]$이고, ReLU derivative $[0, 1]$을 곱하면 $\boldsymbol{\delta}^{(1)} = [0, 1]$이다. $\partial J/\partial\mathbf{W}^{(1)} = \boldsymbol{\delta}^{(1)}\mathbf{x}^\top$은 첫 행이 $[0, 0]$, 둘째 행이 $[1, 2]$다. $y = 1$일 때와 부호만 반대이고, 첫 hidden unit은 이번에도 gradient가 0이다.
4. forward mode는 입력 방향마다 한 번이라 1,000,000번, reverse mode는 forward 한 번과 backward 한 번, centered difference는 loss를 2,000,000번 계산한다. loss는 parameter 전체를 받아 scalar 하나를 내는 함수라, 출력이 하나일 때 한 번에 gradient 전체를 주는 reverse mode가 가장 싸다. reverse mode의 비용은 forward의 상수배이고, 대신 forward의 중간값을 저장한다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 6.5절. computational graph 위의 일반 backpropagation, 저장과 다시 계산의 선택, MLP의 forward·backward 알고리즘(6.3·6.4), forward mode와의 관계를 이 장보다 일반적인 꼴로 다룬다. 11.5절은 backpropagation으로 구한 derivative를 finite difference와 비교하는 법을 다룬다
- [@Baydin2018] automatic differentiation을 numerical·symbolic differentiation과 비교하고, forward mode와 reverse mode의 계산 과정과 비용, backpropagation과의 관계를 정리한 survey다
- [@PyTorch2026e] Extending PyTorch의 「Extending torch.autograd」. `torch.autograd.Function`을 짜는 단계와 `save_for_backward`, `gradcheck`로 확인하는 법, linear 연산의 예시가 있다
