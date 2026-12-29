# 5.5 attention

> **수준** L3 · **선수** [2.3 probability와 statistics](../part02-math-and-tools/02-03-probability-statistics.md), [5.3 recurrent neural network(RNN)과 sequence](05-03-rnn.md), [5.4 embedding과 token](05-04-embeddings-tokens.md) · **이 장의 질문** query·key·value는 무엇인가? self-attention과 cross-attention은 어떻게 다른가? 계산량은 입력 길이에 따라 어떻게 늘어나나?

## 한눈에

- attention은 query(쿼리) 하나를 모든 key(키)와 맞춰 본 점수로 value(값)의 weighted average(가중 평균)를 내는 계산이다. 점수는 query와 key의 dot product(내적)를 $\sqrt{d_k}$로 나눈 것이고, 비중은 그 점수의 softmax(소프트맥스)다. 여러 query를 matrix(행렬)로 묶으면 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$ 한 줄이고, tensor(텐서) 연산으로 짠 구현은 PyTorch의 `F.scaled_dot_product_attention`과 최대 $2.4 \times 10^{-7}$ 차이로 맞았다.
- $\sqrt{d_k}$로 나누는 까닭을 원 논문은 「dot product가 커지면 softmax가 gradient(기울기)가 아주 작은 영역으로 밀린다」고 추정한다. 무작위 query·key로 재면 나누지 않을 때 $d_k = 1024$에서 가장 큰 weight(가중치)가 평균 0.964로 거의 하나에 몰렸고 score에 대한 gradient norm(노름)은 $d_k = 16$일 때의 6분의 1쯤이었다. 나누면 두 값 모두 $d_k$와 거의 상관없었다.
- query·key·value가 모두 같은 sequence(시퀀스)에서 오면 self-attention, query는 한 sequence에서 오고 key·value는 다른 sequence에서 오면 cross-attention이다. cross-attention의 attention weight는 `(T_q, T_k)`라 두 길이가 다르면 정사각형이 아니다. causal mask는 score의 대각선 위를 softmax 전에 $-\infty$로 막는다. 그러면 뒤 위치의 입력을 바꿔도 앞 위치의 출력은 전혀 달라지지 않는다(최대 차이 0.0).
- multi-head attention은 `(B, T, D)`를 head $h$개의 `(B, h, T, d_h)`로 나눠 attention을 따로 하고 다시 이어 붙인 뒤 $\mathbf{W}_O$를 곱한다. parameter(파라미터)는 $4D^2 + 4D$개다. score는 `(B, h, T, T)`라서 곱셈 수와 메모리가 길이 $T$의 제곱으로 늘어난다. $D = 512$에서 attention의 곱셈 수는 $T = 1024$에서 projection(투영)과 같아지고, CPU에서 잰 시간은 $T$가 두 배일 때 projection이 약 2배, attention 핵심이 약 4배로 늘었다.

## 1. 필요한 위치를 골라 보기

[5.3장 §6](05-03-rnn.md#6-rnn의-한계)에서 recurrent neural network(RNN, 순환 신경망)의 한계 둘을 보았다. 하나는 sequence 축으로 나란히 계산할 수 없다는 것이고, 다른 하나는 encoder(인코더)가 입력 전체를 고정 크기 vector(벡터) 하나에 담는다는 것이다. 이 장은 둘째 한계에서 출발한다.

[5.3장 §3](05-03-rnn.md#3-입력과-출력의-모양)의 encoder-decoder(인코더-디코더) 구조에서 decoder(디코더)는 encoder의 마지막 hidden state(은닉 상태) 하나만 보고 번역 전체를 만든다. Goodfellow 등은 60단어쯤 되는 긴 문장의 의미를 고정 크기 representation(표현) 하나에 다 담기는 매우 어렵다고 쓰고, 출력 단어를 하나씩 만들 때마다 입력 문장의 다른 부분에 초점을 두는 더 효율적인 길을 처음 낸 것이 Bahdanau 등이라고 소개한다 [@Goodfellow2016].

**Bahdanau 등의 alignment.** 그 무렵 neural machine translation(신경망 기계 번역) 모델은 대개 원문 문장을 고정 크기 vector 하나로 encode하고 decoder가 거기서 번역을 만드는 encoder-decoder였다 [@Bahdanau2015]. Bahdanau 등은 이 고정 크기 vector(원문은 fixed-length vector)가 성능 향상의 병목이라고 추측했다 [@Bahdanau2015]. 그들이 제안한 모델은 입력 문장을 vector 하나가 아니라 vector의 sequence로 encode하고, 번역을 decode하는 동안 그 가운데 필요한 것을 골라 쓴다 [@Bahdanau2015]. 목표 단어 $i$마다 context vector $\mathbf{c}_i$를 두고, 이것을 encoder가 위치 $j$마다 만든 vector $\mathbf{h}_j$의 가중합 $\mathbf{c}_i = \sum_j \alpha_{ij}\mathbf{h}_j$로 계산한다 [@Bahdanau2015]. 비중 $\alpha_{ij}$는 점수 $e_{ij}$의 softmax이고, $e_{ij}$는 입력 위치 $j$ 주변과 출력 위치 $i$가 얼마나 잘 맞는지 매기는 alignment model이 낸다 [@Bahdanau2015]. 이 alignment model은 feedforward neural network, 곧 [4.2장 §4.1](../part04-deep-learning/04-02-neurons-mlp.md#41-식과-이름)의 multilayer perceptron(다층 퍼셉트론)이고 나머지 부분과 함께 학습한다 [@Bahdanau2015]. 이렇게 입력 위치마다 비중을 주는 soft alignment를 직접 계산하므로, gradient가 그것을 거쳐 backpropagation(역전파)될 수 있다 [@Bahdanau2015]. Bahdanau 등은 이것을 decoder 안에 attention 메커니즘을 구현한 것이라고 설명한다 [@Bahdanau2015]. decoder가 원문의 어느 부분에 주의를 기울일지 정하므로, 정보가 encoder vector의 sequence 전체에 퍼진 채로 decoder가 골라 꺼내 쓸 수 있다 [@Bahdanau2015].

**사전 찾기와 weighted average.** 이 계산을 사전 찾기에 빗대어 본다. 프로그램의 dict는 key가 정확히 맞는 항목 하나의 value를 꺼낸다. attention은 찾는 쪽이 낸 query를 모든 key와 맞춰 점수를 매기고, 점수에 비례하는 비율로 모든 value를 섞는다. Google의 용어집도 self-attention이 query·key·value 같은 사전 찾기 용어를 쓴다고 설명한다 [@Google2026]. Goodfellow 등은 Bahdanau 등이 도입한 attention 메커니즘을 본질적으로 weighted average라고 쓴다 [@Goodfellow2016]. 비중은 보통 0과 1 사이의 값이고, 모델의 다른 부분이 낸 relevance score에 softmax를 씌워 만든다 [@Goodfellow2016]. 원하는 항목 하나를 index로 바로 꺼내는 편이 계산은 싸지만, index로 꺼내는 연산은 gradient descent(경사 하강법)로 학습할 수 없다 [@Goodfellow2016]. weighted average는 미분 가능한 매끄러운 근사라 보통의 optimization(최적화) 알고리즘으로 학습할 수 있다 [@Goodfellow2016]. dict에서 key 하나만 맞는 경우는 비중 하나가 1이고 나머지가 0인 극단이다.

> **핵심** attention은 정확히 맞는 항목 하나를 꺼내는 대신, query와 모든 key의 점수로 모든 value의 weighted average를 낸다. weighted average라 미분이 가능하고, 그래서 어느 위치를 볼지까지 학습으로 정해진다.

## 2. query·key·value

### 2.1 정의

Vaswani 등은 attention 함수를 query 하나와 key-value 쌍의 집합을 출력 하나로 보내는 함수로 기술하고, query·key·value·출력이 모두 vector라고 쓴다 [@Vaswani2017]. 출력은 value의 가중합이고, 각 value의 비중은 query와 그 value에 대응하는 key로 계산한다 [@Vaswani2017]. Google의 용어집도 전형적인 attention 메커니즘을 입력 집합의 가중합으로 설명하고, 입력마다의 비중은 neural network(신경망)의 다른 부분이 계산한다고 쓴다 [@Google2026].

Vaswani 등은 자기들이 쓴 attention을 scaled dot-product attention이라 부른다 [@Vaswani2017]. 입력은 차원 $d_k$의 query·key와 차원 $d_v$의 value다 [@Vaswani2017]. query와 모든 key의 dot product를 계산하고, 각각을 $\sqrt{d_k}$로 나눈 뒤 softmax를 적용해 value에 줄 비중을 얻는다 [@Vaswani2017]. 실제로는 여러 query를 matrix $\mathbf{Q}$로, key와 value를 matrix $\mathbf{K}$·$\mathbf{V}$로 묶어 한꺼번에 계산한다 [@Vaswani2017].

$$\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

$\mathbf{Q}$는 query를 행으로 쌓은 `(T_q, d_k)`, $\mathbf{K}$는 key를 행으로 쌓은 `(T_k, d_k)`, $\mathbf{V}$는 value를 행으로 쌓은 `(T_k, d_v)`다. key와 value는 쌍이라 행 수 $T_k$가 같다. softmax는 행마다, 곧 key 쪽 축을 따라 씌운다. 이 식은 원 논문의 식 (1)이다 [@Vaswani2017].

식을 셋으로 나눠 이름을 붙인다.

| 단계 | 식 | shape | 이름 |
|---|---|---|---|
| 1 | $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top/\sqrt{d_k}$ | `(T_q, T_k)` | score. 행 $i$는 query $i$와 모든 key의 dot product를 나눈 값 |
| 2 | $\mathbf{A} = \mathrm{softmax}(\mathbf{S})$ | `(T_q, T_k)` | attention weight. 행마다 합이 1 |
| 3 | $\mathbf{A}\mathbf{V}$ | `(T_q, d_v)` | 출력. 행 $i$는 value의 weighted average |

1단계는 [2.1장 §4.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#42-dot-product-곱해서-더하기)의 dot product를 query와 key의 모든 쌍에 대해 한 번에 한 것이다. 2단계는 [2.3장 §8](../part02-math-and-tools/02-03-probability-statistics.md#8-softmax-점수를-distribution으로)의 softmax를 행마다 씌운 것이라 행마다 0 이상이고 합이 1이다. 3단계의 행 $i$는 $\sum_j A_{ij}\mathbf{v}_j$로, attention weight를 비중으로 쓴 value의 weighted average다. 비중의 합이 1이라, 이 장에서 value의 가중합이라 하는 것은 곧 weighted average다. 이 책은 $\mathbf{A}$의 원소를 attention weight라 부른다. 학습으로 정해지는 모델의 weight와 달리, attention weight는 입력이 바뀔 때마다 새로 계산되는 값이다.

**Q·K·V는 어디서 오나.** 길이 $T$인 입력 `(B, T, D)`를 $\mathbf{X}$라 하자. [5.4장 §1](05-04-embeddings-tokens.md#1-token에서-vector로)에서 본 대로 token(토큰) 열을 embedding(임베딩)으로 바꾼 것이 이런 tensor다. query·key·value는 $\mathbf{X}$에 서로 다른 weight 셋을 곱해 만든다.

$$\mathbf{Q} = \mathbf{X}\mathbf{W}_Q^\top, \qquad \mathbf{K} = \mathbf{X}\mathbf{W}_K^\top, \qquad \mathbf{V} = \mathbf{X}\mathbf{W}_V^\top$$

$\mathbf{W}_Q$와 $\mathbf{W}_K$는 `(d_k, D)`, $\mathbf{W}_V$는 `(d_v, D)`인 weight matrix이고 학습으로 정해진다. 이렇게 weight matrix를 곱해 vector를 다른 크기나 방향의 vector로 옮기는 계산을 이 장은 projection이라 부른다. 모양은 [2.1장 §4.6](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#46-layer-하나-수식의-mathbfwmathbfx와-코드의-x--wt)의 `nn.Linear`와 같은 `(out, in)`이고, PyTorch의 `nn.Linear`도 $\mathbf{x}\mathbf{A}^\top + \mathbf{b}$를 계산한다 [@PyTorch2026]. 같은 위치의 vector가 세 가지 역할을 맡는 셈이다. query로는 「무엇을 찾나」를, key로는 「무엇으로 찾아지나」를, value로는 「찾아지면 무엇을 내주나」를 나타낸다. 세 weight가 따로 있으므로 찾는 방식과 내주는 내용을 학습이 따로 정할 수 있다.

![입력 X에서 Q·K·V를 거쳐 출력까지 shape 흐름](../figures/05-05-qkv-shapes.svg)

그림: batch(배치)를 포함한 입력 `(B, T, D)`에 weight 셋을 곱해 Q·K·V를 만들고, Q와 K로 score `(B, T, T)`를, 행마다 softmax로 attention weight를, 그것과 V의 곱으로 출력 `(B, T, d_v)`를 만든다. batch 축 $B$는 처음부터 끝까지 그대로 간다.

### 2.2 손 계산

$T = 3$, $d_k = d_v = 2$인 예를 손으로 따라간다. projection은 이미 마쳤다고 보고 $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$를 바로 준다.

$$
\mathbf{Q} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \quad
\mathbf{K} = \begin{bmatrix} 2 & 0 \\ 0 & 2 \\ 0 & 0 \end{bmatrix}, \quad
\mathbf{V} = \begin{bmatrix} 10 & 0 \\ 0 & 10 \\ 5 & 5 \end{bmatrix}
$$

query 0 $= [1, 0]$과 세 key의 dot product는 $2, 0, 0$이다. $\sqrt{2} = 1.414$로 나누면 score는 $[1.414, 0, 0]$이다. softmax의 세 분자는 $e^{\sqrt{2}} = 4.113$, $e^0 = 1$, $e^0 = 1$이고, 분모는 $4.113 + 1 + 1 = 6.113$이다. attention weight는 $[0.673, 0.164, 0.164]$이고 합이 1이다. 출력은 value의 weighted average다.

$$0.673 \cdot [10, 0] + 0.164 \cdot [0, 10] + 0.164 \cdot [5, 5] \approx [7.546, 2.454]$$

query 0은 key 0과 방향이 같아 그 value $[10, 0]$을 가장 많이 가져왔다. query 2 $= [1, 1]$은 key 0과 key 1에 같은 점수 $2/\sqrt{2}$를 주므로 두 value를 같은 비율 0.446으로 섞고, key 2에는 0.108을 준다. 출력은 $[5, 5]$다. 코드로 확인한다.

```python
import math
import torch

Q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])    # (T, d_k) = (3, 2)
K = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]])    # (T, d_k)
V = torch.tensor([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])  # (T, d_v)
S = Q @ K.T / math.sqrt(2)                                # score (T, T)
A = torch.softmax(S, dim=-1)                              # attention weight, 행마다 softmax
print(S.round(decimals=4))
print(A.round(decimals=4))
print(A.sum(dim=-1))
print((A @ V).round(decimals=4))                          # 출력 (T, d_v)
```

```text
tensor([[1.4142, 0.0000, 0.0000],
        [0.0000, 1.4142, 0.0000],
        [1.4142, 1.4142, 0.0000]])
tensor([[0.6728, 0.1636, 0.1636],
        [0.1636, 0.6728, 0.1636],
        [0.4458, 0.4458, 0.1084]])
tensor([1., 1., 1.])
tensor([[7.5463, 2.4537],
        [2.4537, 7.5463],
        [5.0000, 5.0000]])
```

손으로 구한 값과 같다. `dim=-1`은 마지막 축, 곧 key 쪽 축이다. 행마다 합이 1인 것은 셋째 줄이 보여 준다. 이 attention weight는 §5의 causal mask를 건 것과 함께 아래 그림에 있다.

![손 계산 예의 attention weight와, 같은 score에 causal mask를 건 weight](../figures/05-05-weights.svg)

그림: 행은 query, 열은 key이고 진할수록 weight가 크다. ①은 위 코드의 $\mathbf{A}$다. ②는 §5의 causal mask로 대각선 위 칸을 막은 결과로, 막은 칸은 0이고 남은 칸끼리 합이 1이 되도록 다시 나뉜다.

### 2.3 직접 구현과 PyTorch

batch가 있는 일반적인 경우를 tensor 연산으로 짜고 PyTorch의 `F.scaled_dot_product_attention`(줄여서 SDPA)과 비교한다. 이 함수의 시그니처는 `(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)`다 [@PyTorch2026p]. 문서의 참고 구현은 `scale`을 주지 않으면 배율을 $1/\sqrt{\text{query의 마지막 축 크기}}$로 두고, query와 key의 transpose(전치)를 곱한 값에 배율을 곱하고 마지막 축으로 softmax한 뒤 value를 곱한다 [@PyTorch2026p]. shape는 query `(N, ..., L, E)`, key `(N, ..., S, E)`, value `(N, ..., S, E_v)`이고 출력은 `(N, ..., L, E_v)`다 [@PyTorch2026p]. 문서는 $L$을 target sequence 길이, $S$를 source sequence 길이라 부른다 [@PyTorch2026p]. 이 장의 $T_q$와 $T_k$다. 앞의 축 `...`은 몇 개든 된다.

```python
import math
import torch
import torch.nn.functional as F

def attention(Q, K, V):                                   # (..., T_q, d_k), (..., T_k, d_k), (..., T_k, d_v)
    S = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))   # score (..., T_q, T_k)
    A = torch.softmax(S, dim=-1)                          # 마지막 축(key 쪽)으로 합 1
    return A @ V, A

torch.manual_seed(0)
B, T, D = 2, 5, 8
X = torch.randn(B, T, D)
W_Q, W_K, W_V = (torch.randn(D, D) / math.sqrt(D) for _ in range(3))   # (out, in)
Q, K, V = X @ W_Q.T, X @ W_K.T, X @ W_V.T                 # 각 (B, T, D)
out, A = attention(Q, K, V)
print(tuple(Q.shape), tuple(A.shape), tuple(out.shape))
print(A.sum(dim=-1).min().item(), A.sum(dim=-1).max().item())
ref = F.scaled_dot_product_attention(Q, K, V)
print((out - ref).abs().max().item())
```

```text
(2, 5, 8) (2, 5, 5) (2, 5, 8)
0.9999998807907104 1.0000001192092896
2.384185791015625e-07
```

`K.transpose(-2, -1)`은 마지막 두 축만 바꾸므로 batch 축이 몇 개든 그대로 둔다. 이 코드는 $d_k = d_v = D$로 두었다. shape는 `(B, T, D)` → `(B, T, T)` → `(B, T, D)`이고, score의 batch 축 하나마다 `(T, T)` matrix가 하나씩 있다. 행 합은 float32의 반올림 안에서 1이다. PyTorch 구현과의 최대 차이는 $2.4 \times 10^{-7}$이다. PyTorch 문서는 어느 backend 구현을 고르느냐에 따라 부동소수점 연산을 합치는 방식이 달라 이 함수의 출력이 달라질 수 있다고 적는다 [@PyTorch2026p].

> **표준과 관례** 같은 projection을 문헌마다 다르게 쓴다. Vaswani 등은 $\mathbf{Q}\mathbf{W}_i^Q$처럼 입력 오른쪽에 weight를 곱하고, $\mathbf{W}_i^Q$의 shape를 $d_{\text{model}} \times d_k$로 둔다 [@Vaswani2017]. 이 책은 `nn.Linear`의 `(out, in)` 모양을 따르므로 같은 계산을 $\mathbf{X}\mathbf{W}_Q^\top$로 쓰고, $\mathbf{W}_Q$는 Vaswani 등의 $\mathbf{W}^Q$의 transpose다. 원 논문의 $d_{\text{model}}$은 이 책의 `D`다. 배율 $1/\sqrt{d_k}$는 원 논문의 정의이고, PyTorch의 `F.scaled_dot_product_attention`은 `scale` 인자로 이 값을 바꿀 수 있다 [@PyTorch2026p].

## 3. 왜 $\sqrt{d_k}$로 나누나

### 3.1 원 논문의 설명

[2.3장 §4.4](../part02-math-and-tools/02-03-probability-statistics.md#44-dot-product의-variance는-차원에-비례한다)에서 성분이 서로 independent(독립)하고 평균 0, variance(분산) 1인 두 vector의 dot product는 variance가 $d_k$이고, $\sqrt{d_k}$로 나누면 1이 된다는 것을 보았다. 이 절은 그 결과가 softmax에서 무엇을 바꾸는지 본다.

Vaswani 등은 가장 널리 쓰이는 attention 함수로 additive attention과 dot-product attention 둘을 들고, dot-product attention은 배율 $1/\sqrt{d_k}$만 빼면 자기들의 알고리즘과 같다고 쓴다 [@Vaswani2017]. additive attention은 hidden layer(은닉층) 하나인 feedforward network로 query와 key의 점수를 매기는 방식이고, 원 논문은 그 출처로 §1의 Bahdanau 등을 든다 [@Vaswani2017]. 두 방식은 이론적 복잡도가 비슷하지만, dot-product attention은 아주 빠르게 다듬어 둔 matrix multiplication(행렬 곱) 코드로 구현할 수 있어 실제로 훨씬 빠르고 공간 효율이 좋다 [@Vaswani2017]. $d_k$가 작으면 두 방식의 성능이 비슷하지만, $d_k$가 크면 배율 없는 dot-product attention보다 additive attention이 낫다는 관찰을 원 논문은 선행 연구를 인용해 적는다 [@Vaswani2017].

그 까닭에 대해 Vaswani 등은 $d_k$가 크면 dot product의 크기가 커져 softmax를 gradient가 극히 작은 영역으로 밀어 넣는다고 추정한다(원문 "We suspect") [@Vaswani2017]. 이 효과를 상쇄하려고 dot product에 $1/\sqrt{d_k}$를 곱한다 [@Vaswani2017]. dot product가 커지는 까닭은 각주에서 예로 든다. query와 key의 성분이 평균 0, variance 1이고 서로 independent한 random variable(확률 변수)이라면 dot product의 평균은 0이고 variance는 $d_k$다 [@Vaswani2017]. 원 논문의 이 절에는 softmax의 gradient를 잰 결과가 없다. 아래는 이 추정이 가리키는 메커니즘을 직접 잰다.

### 3.2 softmax가 한쪽으로 몰리면 gradient가 작아진다

softmax 출력 $\mathbf{a} = \mathrm{softmax}(\mathbf{s})$의 원소 $a_i = e^{s_i}/\sum_k e^{s_k}$를 score $s_j$로 미분하면 다음과 같다.

$$\frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j)$$

$\delta_{ij}$는 $i = j$이면 1, 아니면 0이다. $i = j$이면 $a_i(1 - a_i)$, $i \ne j$이면 $-a_i a_j$다. 이 식을 autograd로 구한 Jacobian(야코비 행렬)과 대조하면 최대 차이가 $1.5 \times 10^{-8}$이다. softmax와 cross-entropy(교차 엔트로피)를 이었을 때 이 식이 $q_k - y_k$($q_k$는 softmax 출력, $y_k$는 one-hot 정답)로 정리되는 것은 [4.3장 §5.1](../part04-deep-learning/04-03-backpropagation.md#51-softmax와-cross-entropy의-backward)에서 보았다. attention의 softmax는 loss(손실)에 바로 이어지지 않으므로 이 Jacobian이 그대로 gradient에 곱해진다.

weight 하나가 1에 가깝고 나머지가 0에 가까우면, $a_i(1 - a_i)$도 $a_i a_j$도 모두 0에 가깝다. 그래서 score를 어느 쪽으로 움직여도 attention weight가 거의 바뀌지 않고, score로 돌아가는 gradient가 작아진다. 점수 $[1, 2, 0.5]$의 softmax는 $[0.231, 0.629, 0.140]$이고 Jacobian 원소의 절댓값은 가장 커도 0.233이다. 같은 점수를 열 배 한 $[10, 20, 5]$는 softmax가 $[0.00005, 0.99995, 0.0000003]$이 되고, Jacobian 원소는 가장 커도 $4.6 \times 10^{-5}$다. 이것이 [4.2장 §3.2](../part04-deep-learning/04-02-neurons-mlp.md#32-sigmoidtanhrelu)에서 본 sigmoid(시그모이드)의 saturation(포화)과 같은 종류의 현상이다. sigmoid는 [2.3장 §8.4](../part02-math-and-tools/02-03-probability-statistics.md#84-class가-둘이면-sigmoid)대로 logit(로짓) 두 개의 softmax이기도 하다.

$d_k$가 커질수록 나누지 않은 score가 실제로 이렇게 되는지 잰다. 성분이 평균 0, standard deviation(표준편차) 1인 normal distribution(정규 분포)을 따르는 query 하나와 key 16개의 쌍을 512개 뽑아, 나누지 않을 때와 $\sqrt{d_k}$로 나눌 때 가장 큰 attention weight의 평균과 score에 대한 gradient norm의 평균을 낸다. gradient는 뒤 layer(층)에서 돌아오는 값 대신 같은 distribution(분포)에서 뽑은 난수 $\mathbf{g}$를 두고 loss를 $\sum_i a_i g_i$로 정해 구한다.

```python
import math
import torch

torch.manual_seed(0)
T = 16                                                     # key 수
for d_k in (16, 64, 256, 1024):
    q, k = torch.randn(512, 1, d_k), torch.randn(512, T, d_k)   # query 하나와 key 16개, 512쌍
    raw = (q @ k.transpose(-2, -1)).squeeze(1)             # 나누기 전 score (512, T)
    g = torch.randn(512, T, generator=torch.Generator().manual_seed(1))   # 뒤에서 온 gradient 대신
    row = []
    for scale in (1.0, 1 / math.sqrt(d_k)):                # 나누지 않음, sqrt(d_k)로 나눔
        s = (raw * scale).requires_grad_()
        a = torch.softmax(s, dim=-1)
        (a * g).sum().backward()
        row += [a.max(dim=-1).values.mean().item(), s.grad.norm(dim=-1).mean().item()]
    print(d_k, [round(v, 4) for v in row])
```

```text
16 [0.6868, 0.2262, 0.2438, 0.2807]
64 [0.8463, 0.1447, 0.2504, 0.2868]
256 [0.9181, 0.0844, 0.2479, 0.2832]
1024 [0.9592, 0.0381, 0.2425, 0.2823]
```

줄마다 $d_k$, 나누지 않을 때의 가장 큰 weight와 gradient norm, 나눌 때의 가장 큰 weight와 gradient norm이다. key가 16개이므로 weight가 고르면 모두 $1/16 = 0.0625$다. 나누지 않으면 $d_k$가 16에서 1024로 커지는 동안 가장 큰 weight가 0.687에서 0.959로 올라 거의 key 하나에 몰리고, gradient norm은 0.226에서 0.038로 약 6분의 1이 됐다. $\sqrt{d_k}$로 나누면 가장 큰 weight는 0.242~0.250, gradient norm은 0.281~0.287로 $d_k$와 거의 상관없다. §2.2의 손 계산에서도 나누지 않으면 query 0의 weight가 $[0.787, 0.107, 0.107]$로 나눴을 때의 $[0.673, 0.164, 0.164]$보다 더 몰린다.

같은 측정을 seed(시드) 0~4로 돌린 [`scaling.py`](../code/part05/05-05-attention/README.md)의 결과는 다음과 같다. 값은 다섯 seed의 평균 ± standard deviation이다.

| $d_k$ | 나누지 않음: 가장 큰 weight | 나누지 않음: gradient norm | 나눔: 가장 큰 weight | 나눔: gradient norm |
|---|---|---|---|---|
| 16 | 0.6878 ± 0.0058 | 0.234 ± 0.0095 | 0.2429 ± 0.0028 | 0.2827 ± 0.0031 |
| 64 | 0.8422 ± 0.0114 | 0.152 ± 0.0086 | 0.2456 ± 0.0030 | 0.2893 ± 0.0039 |
| 256 | 0.9196 ± 0.0068 | 0.0802 ± 0.0091 | 0.2458 ± 0.0011 | 0.2858 ± 0.0040 |
| 1024 | 0.9641 ± 0.0023 | 0.0404 ± 0.0046 | 0.2494 ± 0.0051 | 0.2880 ± 0.0045 |

실행 전에 정해 둔 가설은 「나누지 않으면 $d_k = 1024$에서 가장 큰 weight의 평균이 0.9 이상이고 gradient norm이 $d_k = 16$보다 작다, 나누면 두 값의 네 $d_k$ 사이 최대/최소 비가 1.2 이하다」였고, 다섯 seed 모두에서 그대로 나왔다. 나눴을 때의 최대/최소 비는 표의 다섯 seed 평균으로 보면 가장 큰 weight가 1.03, gradient norm이 1.02이고, seed마다 낸 비는 가장 큰 경우에도 각각 1.06, 1.04다. 이 측정은 Vaswani 등의 각주와 같은 가정, 곧 성분이 independent하고 평균 0, variance 1인 무작위 vector에서 한 것이다. 학습 중인 모델의 query와 key가 이 가정을 따른다는 보장은 없다. 측정이 보여 주는 것은 원 논문이 추정한 메커니즘, 곧 score가 커지면 softmax가 몰리고 score로 가는 gradient가 작아진다는 것이 이 조건에서 실제로 일어난다는 데까지다.

> **핵심** dot product의 크기는 $\sqrt{d_k}$에 비례해 커지고, softmax는 큰 score 하나에 몰리면 Jacobian이 0에 가까워져 gradient를 거의 넘기지 않는다. $\sqrt{d_k}$로 나누면 score의 크기가 $d_k$와 상관없어진다. 원 논문은 이 메커니즘을 추정으로 적었고, 무작위 vector에서는 측정으로 확인된다.

## 4. self-attention과 cross-attention

Q·K·V를 어디서 가져오느냐에 따라 이름이 갈린다.

**self-attention.** 지금까지의 예처럼 query·key·value가 모두 같은 $\mathbf{X}$에서 오면 self-attention이다. Vaswani 등은 self-attention layer에서는 key·value·query가 모두 같은 곳, 곧 encoder에서는 앞 layer의 출력에서 온다고 쓴다 [@Vaswani2017]. Google의 용어집은 self-attention을 embedding의 sequence를 다른 embedding의 sequence로 바꾸는 layer로 정의하고, 「self」는 sequence가 다른 문맥이 아니라 자기 자신에 attention한다는 뜻이라고 쓴다 [@Google2026]. 그래서 출력은 입력과 같은 길이 $T$이고, 위치마다 같은 sequence의 모든 위치를 섞은 vector다.

**cross-attention.** query는 한 sequence에서 오고 key와 value는 다른 sequence에서 오면 cross-attention이다. Vaswani 등의 encoder-decoder attention layer에서는 query가 앞 decoder layer에서 오고, key와 value는 encoder의 출력에서 온다 [@Vaswani2017]. 그래서 decoder의 모든 위치가 입력 sequence의 모든 위치를 볼 수 있다 [@Vaswani2017]. §1의 Bahdanau 등도 decoder 쪽 state와 encoder 쪽 vector의 쌍에 점수를 매겼다. 두 sequence의 길이는 달라도 된다. query 쪽 길이를 $T_q$, key·value 쪽 길이를 $T_k$라 하면 score와 attention weight는 `(B, T_q, T_k)`이고, 두 길이가 다르면 정사각형이 아니다. 출력은 query마다 하나씩이라 `(B, T_q, d_v)`다.

| | query | key·value | attention weight | 출력 |
|---|---|---|---|---|
| self-attention | $\mathbf{X}$ | 같은 $\mathbf{X}$ | `(B, T, T)` | `(B, T, d_v)` |
| cross-attention | $\mathbf{X}_q$ (길이 $T_q$) | 다른 $\mathbf{X}_{kv}$ (길이 $T_k$) | `(B, T_q, T_k)` | `(B, T_q, d_v)` |

PyTorch의 `nn.MultiheadAttention`은 `forward(query, key, value)`로 세 입력을 따로 받는다. `batch_first=True`일 때 query는 `(N, L, E_q)`, key는 `(N, S, E_k)`, value는 `(N, S, E_v)`이고, $L$과 $S$가 달라도 된다 [@PyTorch2026p]. 이 module은 `kdim`·`vdim`이 `embed_dim`과 같으면 $\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$를 `in_proj_weight` 하나 `(3·embed_dim, embed_dim)`에 담는다 [@PyTorch2026p]. 이 weight는 0번 축을 따라 q, k, v 순서로 쌓여 있다 [@PyTorch2026p]. 출력 쪽 projection $\mathbf{W}_O$는 `out_proj`라는 `embed_dim` → `embed_dim`의 `nn.Linear`다 [@PyTorch2026p]. head 수를 1로 두고, 이 weight를 꺼내 직접 짠 cross-attention과 비교한다. head를 여럿 두는 경우는 §6에서 본다.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
D = 8
x_dec, x_enc = torch.randn(2, 3, D), torch.randn(2, 5, D)  # (B, T_q, D), (B, T_k, D)
mha = nn.MultiheadAttention(D, num_heads=1, batch_first=True)
W_Q, W_K, W_V = mha.in_proj_weight.chunk(3)                # 각 (D, D), q·k·v 순서로 쌓여 있다
b_Q, b_K, b_V = mha.in_proj_bias.chunk(3)
Q = x_dec @ W_Q.T + b_Q                                    # query는 x_dec에서
K, V = x_enc @ W_K.T + b_K, x_enc @ W_V.T + b_V            # key·value는 x_enc에서
A = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(D), dim=-1)   # (B, T_q, T_k)
out = mha.out_proj(A @ V)                                  # W_O를 거쳐 (B, T_q, D)
ref, ref_A = mha(x_dec, x_enc, x_enc)                      # query, key, value 순서
print(tuple(A.shape), tuple(out.shape), tuple(ref_A.shape))
print((out - ref).abs().max().item(), (A - ref_A).abs().max().item())
```

```text
(2, 3, 5) (2, 3, 8) (2, 3, 5)
1.7881393432617188e-07 2.9802322387695312e-08
```

$T_q = 3$, $T_k = 5$에서 attention weight는 `(2, 3, 5)`, 출력은 `(2, 3, 8)`이다. 출력 길이는 query 쪽 길이 3을 따르고, key·value 쪽 길이 5는 attention weight의 마지막 축에만 남는다. `nn.MultiheadAttention`과 출력은 $1.8 \times 10^{-7}$, attention weight는 $3.0 \times 10^{-8}$ 차이로 맞았다. 이 module이 돌려주는 attention weight는 기본으로 head에 걸쳐 평균한 `(N, L, S)`라서 [@PyTorch2026p], head가 하나인 여기서는 head 축 없이 `(2, 3, 5)`로 나왔다.

cross-attention은 뒤 장에서 다시 나온다. encoder와 decoder를 Transformer로 만든 구조는 [5.7장 §4](05-07-encoder-decoder.md#4-encoder-decoder-t5형), object detection(객체 검출)을 하는 DETR은 [6.10장 §3.1](../part06-computer-vision/06-10-detection-detr.md#31-세-부품), vision-language model(VLM, 비전-언어 모델)은 11.2장에서 본다.

> **핵심** self-attention과 cross-attention은 같은 계산이다. 다른 것은 query와 key·value를 어디서 가져오느냐다. attention weight는 `(T_q, T_k)`이고 출력 길이는 query 쪽을 따른다.

## 5. mask

### 5.1 causal mask

글을 앞에서부터 한 token씩 만드는 모델은 위치 $t$를 계산할 때 뒤 위치를 보면 안 된다. 학습 때 정답 문장 전체를 한 번에 넣더라도, 위치 $t$가 위치 $t + 1$의 token을 보면 다음 token을 맞히는 문제가 베끼는 문제가 된다. Vaswani 등은 decoder의 self-attention에서 각 위치가 자기 위치까지(자기 포함)의 위치만 보게 하고, autoregressive(자기회귀) 성질([1.2장](../part01-big-picture/01-02-naming-axes.md))을 지키려고 왼쪽으로 흐르는 정보, 곧 뒤 위치에서 앞 위치로 가는 정보를 막아야 한다고 쓴다 [@Vaswani2017]. 이 막기는 scaled dot-product attention 안에서 허용되지 않는 연결에 해당하는 softmax 입력값을 $-\infty$로 두는 masking으로 구현한다 [@Vaswani2017]. 이렇게 앞 위치만 보게 하는 mask(마스크)를 causal mask라 부른다. `nn.MultiheadAttention`의 문서는 `is_causal`을 `attn_mask`가 causal mask라는 힌트로 설명한다 [@PyTorch2026p].

score matrix에서 행은 query 위치, 열은 key 위치다. 위치 $i$의 query가 볼 수 없는 key는 $j > i$, 곧 대각선 위 칸이다. 그 칸을 $-\infty$로 바꾼 뒤 softmax를 하면 $e^{-\infty} = 0$이라 weight가 정확히 0이 되고, 남은 칸끼리 합이 1이 되도록 나뉜다. §2.2의 손 계산에 걸면 query 0은 key 0만 보므로 weight $[1, 0, 0]$이고 출력이 value 0 $= [10, 0]$ 그대로다. query 1은 key 0과 key 1의 score $[0, 1.414]$만 남아 $[0.196, 0.804, 0]$이 된다. 앞 그림의 ②가 이것이다. 마지막 query 2는 모든 key를 볼 수 있으므로 mask가 없을 때와 같다.

PyTorch로는 `torch.triu`로 막을 칸을 만든다. `torch.triu`는 matrix의 위 삼각형(대각선과 그 위)만 남기고, `diagonal`에 양수 $k$를 주면 $j - i \ge k$인 칸만 남긴다 [@PyTorch2026p]. `diagonal=1`이면 대각선을 뺀 위 삼각형, 곧 $j > i$인 칸이 남는다. `masked_fill`은 mask가 True인 원소를 주어진 값으로 채우고, mask의 shape는 대상 tensor의 shape로 broadcast될 수 있어야 한다 [@PyTorch2026p]. 그래서 `(T, T)` mask 하나를 `(B, h, T, T)` score에 바로 쓸 수 있다. [2.1장 §5.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#53-broadcasting)의 broadcasting(브로드캐스팅)이 앞의 두 축을 채운다. 아래 코드는 head 축까지 둔 `(B, h, T, d_h)` 모양으로 계산한다. head는 §6에서 보고, 여기서는 batch 축이 하나 더 있다고 읽으면 된다.

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, h, T, d_h = 2, 2, 5, 4
q, k, v = (torch.randn(B, h, T, d_h) for _ in range(3))
blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # (T, T), 대각선 위가 True
def causal(q, k, v):                                       # (T, T) mask가 (B, h, T, T)로 broadcast된다
    S = (q @ k.transpose(-2, -1) / math.sqrt(d_h)).masked_fill(blocked, float("-inf"))
    return torch.softmax(S, dim=-1) @ v
out = causal(q, k, v)
print((out - F.scaled_dot_product_attention(q, k, v, attn_mask=~blocked)).abs().max().item(),
      (out - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item())
q2, k2, v2 = q.clone(), k.clone(), v.clone()
for t in (q2, k2, v2):
    t[:, :, 3:] = torch.randn(B, h, 2, d_h)                # 위치 3, 4만 바꾼다
diff = (causal(q2, k2, v2) - out).abs()
print(diff[:, :, :3].max().item(), diff[:, :, 3:].max().item())
```

```text
1.1920928955078125e-07 1.1920928955078125e-07
0.0 1.363011121749878
```

첫 줄은 직접 구현이 PyTorch와 맞는지 본다. `F.scaled_dot_product_attention`에 boolean mask를 줄 때는 True가 attention에 참여하는 칸이다 [@PyTorch2026p]. 그래서 막을 칸이 True인 `blocked`를 뒤집은 `~blocked`를 넘겼다. 문서의 참고 구현도 boolean `attn_mask`의 False인 칸을 $-\infty$로 채운 tensor로 바꿔 score에 더한다 [@PyTorch2026p]. `is_causal=True`를 주면 mask를 만들지 않아도 된다. 참고 구현은 이때 `(L, S)` 크기의 아래 삼각형(대각선 포함) boolean matrix를 만들어 그 밖의 칸을 $-\infty$로 채운다 [@PyTorch2026p]. 두 방법 모두 직접 구현과 $1.2 \times 10^{-7}$ 차이다. 문서는 `attn_mask`와 `is_causal`을 함께 주면 오류가 난다고 쓴다 [@PyTorch2026p]. 둘은 함께 주지 않는다.

둘째 줄이 causal mask의 성질이다. 위치 3과 4의 q·k·v를 모두 바꿨더니, 위치 0~2의 출력은 최대 차이가 정확히 0.0이었다. 막은 칸의 weight가 0이라 바뀐 key와 value가 앞 위치의 출력에 0을 곱해 더해질 뿐이기 때문이다. 바꾼 위치 3과 4의 출력은 1.36까지 달라졌다. 이 성질 덕분에 길이 $T$인 정답 열을 한 번에 넣고도 위치마다 「앞만 보고 다음을 맞히는」 문제 $T$개를 동시에 학습할 수 있다. 이 성질을 쓰는 구조는 [5.7장 §3.1](05-07-encoder-decoder.md#31-causal-self-attention만-쌓은-구조)에서, 학습 목표는 [8.2장](../part08-pretraining/08-02-language-pretraining.md#61-구조가-쓸-수-있는-objective를-정한다), 생성은 [7.2장 §2](../part07-language-models/07-02-llm-generation.md#2-한-token씩-이어-쓰기)에서 본다.

`is_causal=True`는 score가 정사각형이 아닐 때, 곧 $T_q \ne T_k$일 때 위 왼쪽에 맞춘 causal mask가 된다 [@PyTorch2026p]. 위 왼쪽에 맞춘다는 것은 query $i$가 key 0~$i$만 본다는 뜻이다. $T_q = 2$, $T_k = 4$에서 돌려 보면 query 0은 key 0에만, query 1은 key 0과 1에만 0보다 큰 weight를 주었다. query가 key 열의 마지막 $T_q$개 위치에 해당한다면 오른쪽 아래에 맞춰 query 0이 key 0~2를, query 1이 key 0~3을 봐야 한다. query와 key의 길이가 다를 때 어느 칸을 막아야 하는지는 쓰임새에 따라 다르므로, 그런 경우에는 mask를 직접 만들어 확인한다.

### 5.2 padding mask

batch 안의 sequence는 길이가 다를 수 있다. 같은 shape의 tensor로 묶으려면 짧은 sequence의 뒤를 의미 없는 token으로 채운다. 이렇게 채우는 것을 padding(패딩)이라 한다. [5.1장 §4.1](05-01-cnn.md#41-padding)에서 convolution(합성곱) 입력의 가장자리에 값을 덧댄 것과 같은 이름이고, 여기서는 sequence 뒤에 token을 덧댄다. 이 채운 위치를 key로 보지 않게 막는 mask를 padding mask라 부른다 [@PyTorch2026p]. [5.4장 §2.2](05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)에서 padding id의 embedding 행이 gradient를 받지 않게 한 것이 embedding 쪽의 처리라면, padding mask는 attention 쪽의 처리다. 막는 것은 key 쪽, 곧 score의 열이다. `(B, T)` 모양의 padding 표시를 `(B, 1, 1, T)`로 바꾸면 head 축과 query 축으로 broadcast되어 `(B, h, T, T)` score의 열을 막는다. `F.scaled_dot_product_attention`의 `attn_mask`는 attention weight의 shape `(N, ..., L, S)`로 broadcast될 수 있으면 된다 [@PyTorch2026p].

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, h, T, d_h = 2, 2, 4, 4
q, k, v = (torch.randn(B, h, T, d_h) for _ in range(3))
pad = torch.tensor([[False, False, False, True],          # True = padding으로 채운 위치
                    [False, False, True, True]])
keep = ~pad[:, None, None, :]                             # (B, 1, 1, T): 참여할 key가 True
S = q @ k.transpose(-2, -1) / math.sqrt(d_h)              # (B, h, T, T)
A = torch.softmax(S.masked_fill(~keep, float("-inf")), dim=-1)
print(A[1, 0].round(decimals=3))                          # 둘째 sequence, head 0
right = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
wrong = F.scaled_dot_product_attention(q, k, v, attn_mask=pad[:, None, None, :])   # 뒤집지 않은 실수
print((A @ v - right).abs().max().item(), (A @ v - wrong).abs().max().item())
```

```text
tensor([[0.1960, 0.8040, 0.0000, 0.0000],
        [0.7670, 0.2330, 0.0000, 0.0000],
        [0.4600, 0.5400, 0.0000, 0.0000],
        [0.7090, 0.2910, 0.0000, 0.0000]])
1.1920928955078125e-07 2.8011932373046875
```

둘째 sequence는 앞의 두 위치만 실제 token이다. 모든 query 행에서 key 2와 3의 weight가 0이고, 남은 둘끼리 합이 1이다. padding 위치의 query 행(행 2, 3)도 계산은 되지만, 그 출력은 loss를 계산할 때 빼야 하는 값이다. 직접 구현과 올바른 mask를 준 SDPA는 $1.2 \times 10^{-7}$ 차이로 맞았다. padding 표시 `pad`를 그대로 넘긴 `wrong`은 오류 없이 돌았지만 실제 token 대신 padding만 보고 계산해서 2.80만큼 달랐다.

> **주의** boolean mask의 True가 무엇을 뜻하는지는 함수마다 다르다. `F.scaled_dot_product_attention`의 `attn_mask`에서 True는 그 원소가 attention에 참여한다는 뜻이다 [@PyTorch2026p]. `nn.MultiheadAttention`의 `attn_mask`에서 True는 그 위치에 attention할 수 없다는 뜻이고 [@PyTorch2026p], `key_padding_mask`에서 True는 그 key를 무시(padding으로 취급)한다는 뜻이다 [@PyTorch2026p]. PyTorch 문서도 두 함수의 boolean 뜻이 반대라고 밝히고, `nn.MultiheadAttention`에서 옮겨 올 때는 `~mask`처럼 뒤집으라고 안내한다 [@PyTorch2026p]. 위의 `wrong`처럼 뜻을 거꾸로 넣어도 오류가 나지 않는다. 어느 칸의 weight가 0인지 한 번 출력해 확인한다. `is_causal`도 함수마다 다르다. SDPA의 `is_causal=True`는 mask를 직접 걸지만, `nn.MultiheadAttention`·`nn.TransformerEncoderLayer`의 `is_causal`은 힌트라 mask를 따로 넘겨야 한다([5.8장 §4.2](05-08-build-transformer.md#42-c3-nntransformerencoderlayer와-대조)) [@PyTorch2026p; @PyTorch2026q].

`nn.MultiheadAttention`의 `attn_mask`는 2차원 `(L, S)`이거나 3차원 `(N·num_heads, L, S)`여야 하고, 2차원 mask는 batch 전체에 broadcast된다 [@PyTorch2026p]. `key_padding_mask`는 `(N, S)`다 [@PyTorch2026p]. 이 module의 내부 구현도 boolean mask를 True 칸이 $-\infty$인 float mask로 바꿔 쓰므로, 위의 직접 구현과 같은 일을 한다 [@PyTorch2026p].

> **핵심** mask는 softmax 전에 막을 칸을 $-\infty$로 바꿔 그 칸의 weight를 정확히 0으로 만든다. causal mask는 대각선 위를, padding mask는 padding인 key 열을 막는다. 막는 칸이 True인지 참여하는 칸이 True인지는 함수마다 다르다.

## 6. multi-head attention

### 6.1 head로 나눠 따로 attention

Vaswani 등은 $d_{\text{model}}$ 차원의 query·key·value로 attention을 한 번 하는 대신, 서로 다른 학습된 linear projection으로 $h$번 투영해 각각 $d_k$·$d_k$·$d_v$ 차원으로 보내는 것이 이롭다는 것을 발견했다고 쓴다 [@Vaswani2017]. 투영한 query·key·value마다 attention을 나란히 계산해 $d_v$ 차원 출력을 얻고, 이것들을 이어 붙인 뒤 한 번 더 투영한다 [@Vaswani2017]. 이렇게 나란히 계산하는 attention 하나하나를 attention head라 부른다. Google의 용어집은 multi-head self-attention을 입력 sequence의 각 위치에 self-attention을 여러 번 적용하는 확장으로 설명한다 [@Google2026].

$$\mathrm{MultiHead}(\mathbf{X}) = \mathrm{Concat}(\text{head}_1, \dots, \text{head}_h)\,\mathbf{W}_O^\top, \qquad \text{head}_i = \mathrm{Attention}(\mathbf{Q}_i, \mathbf{K}_i, \mathbf{V}_i)$$

$\mathbf{Q}_i$, $\mathbf{K}_i$, $\mathbf{V}_i$는 head $i$의 query·key·value로 각각 `(T, d_h)`이고, Concat은 head $h$개의 출력을 마지막 축으로 이어 붙여 `(T, h·d_h)`를 만든다. $\mathbf{W}_O$는 `(D, h·d_h)`인 출력 projection이다. 원 논문은 $h = 8$개 head를 쓰고 각 head에 $d_k = d_v = d_{\text{model}}/h = 64$를 쓴다 [@Vaswani2017]. 이 책은 head 하나의 차원을 $d_h = D/h$로 쓴다. 이렇게 하면 $h \cdot d_h = D$라서 입력과 출력의 크기가 같다. head마다 차원이 줄어들기 때문에 전체 계산 비용은 전체 차원으로 head 하나를 쓸 때와 비슷하다 [@Vaswani2017].

head 수가 무엇을 바꾸는지에 대해 원 논문은 이렇게 설명한다. multi-head attention은 모델이 서로 다른 위치에서 서로 다른 representation subspace(표현 부분 공간)의 정보를 함께 볼 수 있게 하고, head가 하나면 평균이 이것을 막는다 [@Vaswani2017]. 여기서 subspace는 head마다의 projection이 $D$차원 입력을 옮겨 간 $d_h$차원 공간이고, 평균은 attention이 내는 weighted average다. 이것은 원 논문이 제시한 동기이고, 이 절은 측정으로 확인하지 않는다. head가 하나면 한 위치의 출력은 모든 위치를 한 가지 비중으로 섞은 weighted average 하나뿐이다. head를 $h$개 두면 같은 위치가 서로 다른 weight로 섞은 결과 $h$개를 함께 낼 수 있다.

### 6.2 shape를 따라가기

코드에서는 head마다 projection을 따로 두지 않는다. `(D, D)` weight 하나로 `(B, T, D)`를 만든 뒤 마지막 축을 `(h, d_h)`로 나누면, head $i$의 projection은 그 weight의 행 $i \cdot d_h$부터 $d_h$개를 쓴 것과 같다. 나누고 돌리는 것은 [2.5장 §3.3](../part02-math-and-tools/02-05-pytorch-basics.md#33-shape-바꾸기와-합치기)의 `view`·`permute`다.

| 단계 | 연산 | shape |
|---|---|---|
| projection | `X @ W_Q.T` 등 | `(B, T, D)` |
| head로 나누기 | `view(B, T, h, d_h)` | `(B, T, h, d_h)` |
| head를 batch 쪽으로 | `permute(0, 2, 1, 3)` | `(B, h, T, d_h)` |
| score와 attention weight | `Q @ K.transpose(-2, -1)` 등 | `(B, h, T, T)` |
| head마다 가중합 | `A @ V` | `(B, h, T, d_h)` |
| 다시 이어 붙이기 | `permute(0, 2, 1, 3).reshape(B, T, D)` | `(B, T, D)` |
| 출력 projection | $\mathbf{W}_O$ | `(B, T, D)` |

`permute` 뒤에는 데이터가 연속으로 놓여 있지 않으므로, 이어 붙일 때는 `view`가 아니라 `reshape`를 쓴다. 2.5장 §3.3에서 `permute`한 tensor의 `view`가 실패한 것과 같은 까닭이다. head 축을 batch 축 옆에 두면 §2.3의 `attention` 함수를 그대로 쓸 수 있다. `Q @ K.transpose(-2, -1)`이 앞의 두 축 `(B, h)`를 batch로 보고 matrix 곱을 한꺼번에 하기 때문이다.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
B, T, D, h = 2, 5, 8, 2
d_h = D // h
x = torch.randn(B, T, D)
mha = nn.MultiheadAttention(D, h, batch_first=True)
Q, K, V = (x @ mha.in_proj_weight.T + mha.in_proj_bias).chunk(3, dim=-1)   # 각 (B, T, D)
split = lambda t: t.view(B, T, h, d_h).permute(0, 2, 1, 3)  # (B, h, T, d_h)
Q, K, V = split(Q), split(K), split(V)
A = torch.softmax(Q @ K.transpose(-2, -1) / math.sqrt(d_h), dim=-1)   # (B, h, T, T)
heads = (A @ V).permute(0, 2, 1, 3).reshape(B, T, D)       # head를 다시 이어 붙인다
out = mha.out_proj(heads)                                  # W_O
ref, ref_A = mha(x, x, x, average_attn_weights=False)
print(tuple(A.shape), tuple(heads.shape), tuple(out.shape))
print((out - ref).abs().max().item(), (A - ref_A).abs().max().item())
print(sum(p.numel() for p in mha.parameters()), 4 * D * D + 4 * D)
```

```text
(2, 2, 5, 5) (2, 5, 8) (2, 5, 8)
0.0 0.0
288 288
```

attention weight는 head마다 하나씩 `(B, h, T, T)` = `(2, 2, 5, 5)`이고, 이어 붙인 결과와 출력은 `(B, T, D)`로 돌아왔다. `nn.MultiheadAttention`과 출력·attention weight 모두 최대 차이가 0.0이다. `average_attn_weights=False`를 주면 head마다의 weight `(N, num_heads, L, S)`를 돌려준다 [@PyTorch2026p]. 이 module에서 `embed_dim`은 `num_heads`개 head로 나뉘어 각 head의 차원이 `embed_dim // num_heads`가 된다 [@PyTorch2026p]. 나누어떨어지지 않으면 「embed_dim must be divisible by num_heads」 오류를 낸다 [@PyTorch2026p]. 내부 구현도 head 축을 batch 축과 합쳐(reshape해) 같은 계산을 한다 [@PyTorch2026p].

**parameter 수.** 출력의 마지막 줄은 parameter 수다. $\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$·$\mathbf{W}_O$가 각각 `(D, D)`이고 bias(편향)가 `D`개씩이라 $4D^2 + 4D$다. $D = 8$이면 $256 + 32 = 288$이다. `in_proj_bias`는 길이 $3 \cdot$`embed_dim`이고 `out_proj`도 bias가 있다 [@PyTorch2026p]. 이 수는 head 수 $h$와 상관없다. head를 늘리면 같은 weight를 더 잘게 나눠 쓸 뿐이다. 원 논문의 $D = 512$이면 $4 \cdot 512^2 + 4 \cdot 512 = 1{,}050{,}624$개다. 이 네 weight의 이름과 shape는 9.4장의 LoRA에서 다시 쓴다.

`nn.MultiheadAttention`에서 알아 둘 기본값이 셋 있다. `batch_first`의 기본값은 False라 입력과 출력이 `(seq, batch, feature)` 순서이고 [@PyTorch2026p], `dropout`은 attention weight에 거는 확률로 기본값이 0.0이다 [@PyTorch2026p]. `need_weights`의 기본값은 True라 attention weight도 돌려주며, 더 빠른 `scaled_dot_product_attention` 경로로 돌리려면 False로 둔다 [@PyTorch2026p]. PyTorch 문서는 이 layer가 「Attention Is All You Need」의 원래 구조를 구현한 참고 구현이고, 기초를 이해하는 데 쓰라는 의도라 새로운 구조에 비해 기능이 제한적이라고 밝힌다 [@PyTorch2026p]. [5.8장](05-08-build-transformer.md#4-block)은 이 장의 직접 구현을 바탕으로 block 전체를 짠다.

> **핵심** multi-head attention은 `(B, T, D)`를 `(B, h, T, d_h)`로 나눠 head마다 attention을 하고, `(B, T, D)`로 이어 붙여 $\mathbf{W}_O$를 곱한다. parameter는 head 수와 상관없이 $4D^2 + 4D$개이고, attention weight는 head마다 하나씩 `(B, h, T, T)`다.

## 7. 길이에 따른 계산량과 메모리

### 7.1 곱셈 수

[2.1장 §4.5](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#45-matrix-multiplication과-shape-규칙)에서 `(m, n)`과 `(n, p)`의 matrix multiplication에 곱셈이 $m \cdot n \cdot p$번 든다고 셌다. batch 하나의 multi-head self-attention 한 번을 같은 방법으로 센다.

| 계산 | matrix 곱 | 곱셈 수 |
|---|---|---|
| projection 넷($\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$·$\mathbf{W}_O$) | `(T, D)` × `(D, D)` 네 번 | $4TD^2$ |
| score $\mathbf{Q}\mathbf{K}^\top$ | head마다 `(T, d_h)` × `(d_h, T)` | $h \cdot T^2 d_h = T^2 D$ |
| 가중합 $\mathbf{A}\mathbf{V}$ | head마다 `(T, T)` × `(T, d_h)` | $h \cdot T^2 d_h = T^2 D$ |

projection은 길이 $T$에 비례하고, score와 가중합은 $T^2$에 비례한다. 둘의 비는 다음과 같다.

$$\frac{2T^2D}{4TD^2} = \frac{T}{2D}$$

$T = 2D$에서 두 쪽의 곱셈 수가 같고, $T$가 그보다 길면 attention 쪽이 더 많다. head 수 $h$는 이 비에 들어가지 않는다. Vaswani 등도 layer 하나의 복잡도를 self-attention $O(n^2 \cdot d)$, recurrent layer $O(n \cdot d^2)$로 비교한다 [@Vaswani2017]. $n$은 sequence 길이, $d$는 representation 차원이다 [@Vaswani2017]. 같은 표는 순차로 해야 하는 연산 수와 두 위치 사이 최대 경로 길이를 self-attention $O(1)$, recurrent layer $O(n)$으로 적는다 [@Vaswani2017]. 경로 길이는 한 위치의 신호가 다른 위치에 닿기까지 network 안에서 거쳐야 하는 길이이고, 최대 경로 길이는 모든 입력·출력 위치 쌍에서 그 가운데 가장 긴 값이다 [@Vaswani2017]. [5.3장](05-03-rnn.md)의 RNN에서는 위치 1의 정보가 위치 $n$에 닿으려면 hidden state를 $n - 1$번 거쳐야 하고, self-attention에서는 한 layer 안에서 모든 위치가 바로 닿는다. 원 논문은 이 길이가 짧을수록 먼 위치 사이의 관계를 배우기 쉽다고 쓴다 [@Vaswani2017]. 계산 복잡도로 보면 $n$이 $d$보다 작을 때 self-attention layer가 recurrent layer보다 빠르고, 원 논문 당시 machine translation의 문장 표현이 대개 그런 경우였다 [@Vaswani2017]. 이 비교는 recurrent layer와 비교한 것이고 $O$ 표기는 상수를 빼므로, 위에서 같은 layer 안의 projection과 곱셈 수를 세어 얻은 $T = 2D$와는 기준이 다르다. 이런 계산량을 부르는 이름(FLOP)과 세는 관례, 모델 전체의 계산량 어림은 14.1장에서 본다.

### 7.2 score 메모리

score와 attention weight는 `(B, h, T, T)` tensor다. float32는 원소 하나가 4바이트이므로([2.5장 §3.2](../part02-math-and-tools/02-05-pytorch-basics.md#32-dtype과-메모리)) 하나의 크기는 다음과 같다.

$$4BhT^2 \text{ 바이트}$$

$T$가 두 배가 되면 네 배다. projection의 출력 `(B, T, D)`가 $T$에 비례하는 것과 다르다. 원 논문의 $D = 512$, $h = 8$로 곱셈 수와 score 바이트를 몇 길이에서 계산한다.

```python
D, h, B = 512, 8, 1
for T in (128, 512, 2048, 8192):
    proj = 4 * T * D * D                                   # W_Q, W_K, W_V, W_O
    attn = 2 * T * T * D                                   # Q K^T와 A @ V
    score = 4 * B * h * T * T                              # float32 score (B, h, T, T)의 바이트
    print(T, f"{proj:,}", f"{attn:,}", attn / proj, f"{score / 2**20:,.1f} MiB")
```

```text
128 134,217,728 16,777,216 0.125 0.5 MiB
512 536,870,912 268,435,456 0.5 8.0 MiB
2048 2,147,483,648 4,294,967,296 2.0 128.0 MiB
8192 8,589,934,592 68,719,476,736 8.0 2,048.0 MiB
```

넷째 열이 $T/(2D)$다. $T = 128$에서는 attention 쪽 곱셈이 projection의 8분의 1이지만, $T = 8192$에서는 8배다. score 하나는 $T = 8192$에서 batch 하나, layer 하나인데도 2 GiB다.

학습에서는 이 크기가 activation 메모리로 이어진다. [4.8장 §1](../part04-deep-learning/04-08-gpu-memory.md#1-무엇이-메모리를-차지하나)에서 activation은 backward 계산에 쓰려고 저장한 값이고 batch 크기와 sequence 길이에 따라 커진다고 보았다. §3.2의 Jacobian $a_i(\delta_{ij} - a_j)$에 attention weight가 들어 있으므로, softmax의 backward에는 `(B, h, T, T)`인 attention weight가 필요하다. 저장해 두거나 backward에서 다시 계산해야 한다. 저장하면 layer마다 $T^2$에 비례하는 메모리가 쌓이고, [4.8장 §4.1](../part04-deep-learning/04-08-gpu-memory.md#41-최고점이-메모리-크기를-넘을-때)에서 본 대로 sequence 길이가 길어지면 모델 자체는 들어가도 out of memory(메모리 부족)가 날 수 있다.

### 7.3 CPU에서 재기

[`length_time.py`](../code/part05/05-05-attention/README.md)는 $D = 512$, $h = 8$, batch 1인 attention을 길이 $T = 256$부터 4096까지 두 배씩 늘리며 CPU에서 잰다. 잰 것은 projection 넷(`nn.Linear(512, 512)` 네 번), 직접 구현한 attention 핵심(score, softmax, 가중합), 같은 q·k·v에 `F.scaled_dot_product_attention`이다. [2.5장 §5.5](../part02-math-and-tools/02-05-pytorch-basics.md#55-시간-재기-warm-up과-동기화)대로 길이마다 세 번 먼저 돌린 뒤 여러 번 재어 중앙값을 냈다. 한 번 실행한 결과다.

| $T$ | projection 넷 (ms) | attention 핵심 (ms) | SDPA (ms) | score 크기 (MiB) |
|---|---|---|---|---|
| 256 | 0.511 | 0.296 | 0.168 | 2 |
| 512 | 0.893 | 1.091 | 0.580 | 8 |
| 1024 | 1.598 | 4.112 | 2.285 | 32 |
| 2048 | 3.149 | 15.054 | 8.765 | 128 |
| 4096 | 6.671 | 65.035 | 33.123 | 512 |

![길이 T에 따른 attention의 시간과 score 메모리](../figures/05-05-length.svg)

그림: ①은 위 표의 시간을 두 축 모두 log 눈금으로 그렸다. 회색 점선은 slope가 1(시간이 $T$에 비례)과 2(시간이 $T^2$에 비례)인 비교용 선이다. slope는 가로축의 log 값이 1 늘 때 세로축의 log 값이 느는 양이다. ②는 직접 구현이 만든 score tensor의 크기로, $4BhT^2$ 바이트와 정확히 같았다.

시간은 기계와 그때의 부하에 따라 달라지므로 $T$가 두 배일 때의 배율로 읽는다. 두 축이 log 눈금인 그래프에서는 배율의 $\log_2$가 slope다. 같은 스크립트를 세 번 돌린 기록에서 $T$를 두 배로 할 때 attention 핵심의 slope는 1.84~2.13, SDPA는 1.77~2.04로 시간이 약 4배씩 늘었다. 같은 세 번에서 projection 넷은 0.73~1.08이었고, 한 번은 $T = 2048$에서 4096으로 갈 때 1.71이 나왔다. 실행 전에 세운 가설 「큰 $T$에서 attention 핵심의 slope가 projection보다 크다」는 세 번 모두 그대로였다. 다시 돌린 여섯 번에서 $T = 256$에서 512로 가는 구간의 attention 핵심 slope는 1.54~1.77로 앞의 범위보다 작게 나오기도 했고, $T = 512$ 이상의 구간은 1.83~2.07이었다. 곱셈 수의 비 $T/(2D)$대로라면 두 쪽은 $T = 1024$에서 같아야 하지만, 이 기계에서 attention 핵심이 projection보다 느려진 것은 $T = 512$부터였다. 곱셈 수는 시간이 길이에 따라 어떻게 늘지를 어림하는 도구이고, 실제 시간은 재어 봐야 안다. 위 표에서 SDPA는 같은 길이의 직접 구현보다 1.7~2.0배 빨랐지만 slope는 비슷했다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32다.

### 7.4 $T^2$를 피하는 길

긴 sequence에서는 이 $T^2$가 비용의 중심이 된다. Dao 등은 self-attention의 시간과 메모리 복잡도가 sequence 길이의 제곱이라 Transformer가 긴 sequence에서 느리고 메모리를 많이 쓴다고 쓴다 [@Dao2022]. 피하는 길은 여럿이다.

- **보는 범위를 줄인다.** Vaswani 등은 아주 긴 sequence에서는 self-attention이 출력 위치를 중심으로 한 크기 $r$의 주변만 보도록 제한할 수 있다고 쓴다 [@Vaswani2017]. 그러면 최대 경로 길이가 $O(n/r)$로 늘어나고, 원 논문은 이것을 후속 연구로 남겼다 [@Vaswani2017]. 이미지를 겹치지 않는 창으로 나눠 창 안의 위치끼리만 보는 구조는 [6.3장 §4](../part06-computer-vision/06-03-vit-swin.md#4-swin-창-안에서만-attention)에서 본다.
- **score를 메모리에 다 두지 않는다.** FlashAttention은 계산을 작은 조각으로 나눠, 큰 $T \times T$ attention matrix를 graphics processing unit(GPU, 그래픽 처리 장치)의 주 메모리에 쓰고 읽지 않는 exact attention 알고리즘으로, 근사가 아니다 [@Dao2022]. forward에서 softmax의 분모에 해당하는 값을 저장해 두고 backward에서 attention을 다시 계산하므로, 표준 attention보다 메모리를 덜 쓰고 그 메모리가 sequence 길이 $T$에 선형이다 [@Dao2022]. §7.2의 「저장하거나 다시 계산한다」에서 다시 계산하는 쪽을 고른 셈이다. 이런 구현은 13.2장에서 본다. §7.3과 같은 조건의 CPU 실행을 `torch.profiler`로 보면, PyTorch 2.11.0의 SDPA는 CPU용 flash attention 연산 `aten::_scaled_dot_product_flash_attention_for_cpu`를 불렀다. 근사 없이 모든 score를 계산하므로, §7.3에서 SDPA 시간의 slope도 직접 구현처럼 2에 가까웠다.
- **생성에서 앞 계산을 다시 쓴다.** 한 token씩 생성할 때 쓰는 KV cache는 [7.2장 §4](../part07-language-models/07-02-llm-generation.md#4-kv-cache)에서 본다.
- **attention을 쓰지 않는다.** 길이에 따라 state를 차례로 갱신하는 state space model(상태 공간 모델)은 [5.9장 §8](05-09-other-architectures.md#8-rnntransformerssm-비교)에서 attention과 비교한다.

> **핵심** projection은 $4TD^2$로 길이에 비례하고, score와 가중합은 $2T^2D$로 길이의 제곱에 비례한다. 둘은 $T = 2D$에서 같아진다. score 하나는 $4BhT^2$ 바이트라 $T$가 두 배면 메모리가 네 배이고, CPU에서 잰 attention 핵심의 시간도 $T$가 두 배일 때 약 4배로 늘었다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| attention weight와 모델의 weight | 모델의 weight($\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$·$\mathbf{W}_O$)는 학습으로 정해지고 입력과 상관없이 고정된다. attention weight $\mathbf{A}$는 입력마다 새로 계산되는 `(T_q, T_k)` 값으로, 학습하는 parameter가 아니다 |
| self-attention과 cross-attention | 계산은 같다. self-attention은 query·key·value가 모두 같은 sequence에서 오고, cross-attention은 query와 key·value가 다른 sequence에서 온다. cross-attention의 weight는 `(T_q, T_k)`라 정사각형일 필요가 없다 |
| $d_k$·$d_h$·`D` | `D`는 모델의 hidden 크기다. $d_k$는 query와 key의 차원으로 $\sqrt{d_k}$의 그 값이다. multi-head에서는 head 하나의 차원 $d_h = D/h$가 $d_k$다. 그래서 multi-head attention은 $\sqrt{D}$가 아니라 $\sqrt{d_h}$로 나눈다 |
| attention head와 head | attention head는 multi-head attention 안에서 나란히 계산하는 attention 하나다. 용어집의 head는 모델 끝에서 최종 출력을 만드는 부분으로, 다른 개념이다 |
| mask의 True | `F.scaled_dot_product_attention`의 `attn_mask`는 True가 참여, `nn.MultiheadAttention`의 `attn_mask`와 `key_padding_mask`는 True가 막음이다(§5.2) |
| attention의 mask와 segmentation의 mask | attention의 mask는 score의 어느 칸을 softmax 전에 막을지 정하는 입력이다. segmentation(분할)이 출력하는 mask는 사진에서 한 물체나 한 class(클래스)에 속한 픽셀을 표시한 것으로([6.7장](../part06-computer-vision/06-07-segmentation.md#11-세-출력-tensor)), 다른 개념이다 |
| attention weight를 설명으로 읽기 | Vaswani 등은 self-attention이 더 해석하기 쉬운 모델을 낳을 수 있다고 쓰고 head마다 다른 일을 하는 듯한 attention 분포를 예로 보인다 [@Vaswani2017]. Jain·Wallace는 RNN encoder를 쓴 text classification(텍스트 분류) 등의 task(과제)에서 학습된 attention weight가 gradient 기반 중요도와 자주 상관이 없고, 매우 다른 attention 분포가 같은 예측을 낼 수 있다고 보고했다 [@Jain2019]. Wiegreffe·Pinter는 그 결론이 설명의 정의와 실험 가정에 달려 있다고 반론했다 [@Wiegreffe2019]. 두 논문의 실험은 주로 RNN 기반 모델에서 한 것이다. 모델의 판단을 설명하는 방법은 15.3장에서 본다 |

> **표준과 관례** attention의 이름과 기호는 문헌마다 다르다. Vaswani 등은 학습한 projection 뒤의 scaled dot-product attention과 그것을 $h$번 나란히 한 multi-head attention을 나눠 부르고, query·key 차원을 $d_k$, value 차원을 $d_v$로 쓴다 [@Vaswani2017]. PyTorch는 query 길이를 $L$, key·value 길이를 $S$로 쓰고 [@PyTorch2026p], `nn.MultiheadAttention`의 이름에는 self-attention인지 cross-attention인지가 들어 있지 않다. 원 논문은 query가 decoder에서, key·value가 encoder 출력에서 오는 layer를 encoder-decoder attention이라 부르고 [@Vaswani2017], 이 책은 query와 key·value가 다른 sequence에서 오는 attention을 모두 cross-attention이라 부른다. 이 책은 head 하나의 차원을 $d_h = D/h$, query 쪽 길이를 $T_q$, key·value 쪽 길이를 $T_k$로 쓴다. causal mask와 padding mask는 PyTorch 문서도 쓰는 이름이고 [@PyTorch2026p], 원 논문은 앞의 것을 masking으로 부른다 [@Vaswani2017]. PyTorch의 인자 이름은 `is_causal`과 `key_padding_mask`다 [@PyTorch2026p].

## 정리

- attention은 query와 모든 key의 점수로 value의 weighted average를 낸다. scaled dot-product attention은 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$이고, score와 attention weight는 `(T_q, T_k)`, 출력은 `(T_q, d_v)`다. Q·K·V는 입력에 서로 다른 weight를 곱해 만든다. 직접 구현은 `F.scaled_dot_product_attention`과 $2.4 \times 10^{-7}$ 차이로 맞았다.
- Bahdanau 등은 고정 크기 vector 하나 대신 encoder의 vector 열을 두고, decoder가 출력마다 그 열의 softmax 가중합을 쓰게 했다. weighted average는 index로 꺼내는 것과 달리 미분이 가능하다.
- $\sqrt{d_k}$로 나누는 까닭을 원 논문은 큰 dot product가 softmax를 gradient가 아주 작은 영역으로 민다고 추정한다. 무작위 vector에서 나누지 않으면 $d_k = 1024$에서 가장 큰 weight가 평균 0.964, score gradient norm이 $d_k = 16$의 약 6분의 1이었고, 나누면 두 값이 $d_k$와 거의 상관없었다.
- self-attention은 query·key·value가 같은 sequence에서, cross-attention은 query와 key·value가 다른 sequence에서 온다. cross-attention의 weight는 `(B, h, T_q, T_k)`다.
- causal mask는 대각선 위 score를, padding mask는 padding인 key 열을 softmax 전에 $-\infty$로 막는다. causal mask를 걸면 뒤 위치를 바꿔도 앞 위치 출력의 차이가 정확히 0.0이다. boolean mask의 True 뜻은 SDPA(참여)와 `nn.MultiheadAttention`(막음)이 반대다.
- multi-head attention은 `(B, T, D)` → `(B, h, T, d_h)`로 나눠 head마다 attention을 하고 이어 붙여 $\mathbf{W}_O$를 곱한다. parameter는 $4D^2 + 4D$개로 head 수와 상관없다. 직접 구현은 `nn.MultiheadAttention`과 최대 차이 0.0이었다.
- projection의 곱셈은 $4TD^2$, score와 가중합은 $2T^2D$라 $T = 2D$에서 같아진다. score 하나는 $4BhT^2$ 바이트다. CPU에서 $T$를 두 배로 할 때 attention 핵심의 시간은 약 4배, projection은 약 2배로 늘었다.

## 확인 문제

1. $T = 4$, `D = 8`, $h = 2$인 multi-head self-attention에 batch 1을 넣는다. 입력, head로 나눈 Q, score, head마다의 가중합, 이어 붙인 결과, 출력의 shape를 차례로 적어라.
2. $d_k = 1024$인 query와 key의 성분이 평균 0, variance 1이고 independent하다. $\sqrt{d_k}$로 나누지 않으면 score의 standard deviation은 얼마인가? softmax 결과에는 어떤 일이 생기고, 학습에는 왜 나쁜가?
3. 길이 $T = 2048$, $h = 8$, batch 1인 float32 score tensor는 몇 MiB인가? $T$를 4096으로 늘리면?
4. decoder 쪽 길이 7, encoder 쪽 길이 12인 cross-attention을 head 4개로 계산한다. batch가 2이면 attention weight와 출력의 shape는? `D = 64`라 하자.
5. `D = 768`인 `nn.MultiheadAttention`의 parameter는 몇 개인가? head 수를 12에서 24로 늘리면 몇 개가 되나?

<details>
<summary>답</summary>

1. $d_h = 8/2 = 4$다. 입력 `(1, 4, 8)`, head로 나눈 Q `(1, 2, 4, 4)`, score `(1, 2, 4, 4)`, head마다의 가중합 `(1, 2, 4, 4)`, 이어 붙인 결과 `(1, 4, 8)`, $\mathbf{W}_O$를 거친 출력 `(1, 4, 8)`이다. score의 마지막 두 축은 $(T, T)$이고 head 차원과 상관없다. 여기서는 $T = d_h = 4$라 Q와 score의 shape가 같아 보일 뿐이다.
2. variance가 $d_k = 1024$이므로 standard deviation은 $\sqrt{1024} = 32$다. score 차이가 수십씩 나므로 softmax가 가장 큰 score 하나에 거의 1을 주고 나머지에 0에 가까운 값을 준다. 두 score가 32만큼 다르면 작은 쪽의 weight는 큰 쪽의 $e^{-32} \approx 1.3 \times 10^{-14}$배다. 그러면 softmax의 Jacobian $a_i(\delta_{ij} - a_j)$가 0에 가까워 score에 대한 gradient가 아주 작아지고, attention weight가 학습 신호에 거의 반응하지 않는다(§3.2). 나누면 standard deviation이 1이 된다.
3. 크기는 다음과 같다.

    $$4 \cdot 1 \cdot 8 \cdot 2048^2 = 134{,}217{,}728 \text{ 바이트} = 128 \text{ MiB}$$

    $T$가 두 배면 네 배인 512 MiB다.
4. attention weight는 `(B, h, T_q, T_k)` = `(2, 4, 7, 12)`이고, 출력은 query 쪽 길이를 따라 `(2, 7, 64)`다.
5. 다음과 같다.

    $$4 \cdot 768^2 + 4 \cdot 768 = 2{,}359{,}296 + 3{,}072 = 2{,}362{,}368$$

    head 수를 바꿔도 $\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$·$\mathbf{W}_O$는 모두 `(768, 768)`이라 같은 2,362,368개다. 바뀌는 것은 head 하나의 차원 $d_h$(64에서 32)와 score tensor의 크기(head 수에 비례)다.

</details>

## 더 읽을거리

- [@Vaswani2017] §3.2와 §4. scaled dot-product attention, $\sqrt{d_k}$를 쓰는 까닭의 추정, multi-head attention, decoder의 masking, layer 종류마다의 복잡도 비교표가 있다
- [@Bahdanau2015] 고정 크기 vector의 병목을 지적하고, decoder가 출력마다 입력 위치를 골라 보는 alignment model을 제안한 논문이다
- [@Goodfellow2016] 12장 §12.4.5.1. attention 메커니즘을 weighted average로 설명하고, machine translation에서 attention이 하는 일을 그림으로 보인다
- [@Dao2022] attention의 메모리 읽기·쓰기를 줄여 score matrix를 메모리에 두지 않는 FlashAttention을 제안한다
- [@Jain2019] · [@Wiegreffe2019] attention weight를 모델의 설명으로 읽을 수 있는지에 대한 주장과 반론이다
- [@PyTorch2026p] `torch.nn.functional.scaled_dot_product_attention`과 `torch.nn.MultiheadAttention` 문서. 참고 구현, mask의 뜻, shape, weight를 담는 방식이 있다
