# 5.9 그 밖의 구조: graph neural network와 state space model

> **수준** L4 · **선수** [5.3 recurrent neural network(RNN)과 sequence](05-03-rnn.md), [5.6 Transformer block](05-06-transformer.md) · **이 장의 질문** 그래프처럼 연결된 데이터는 어떻게 다루나? 상태 공간 모델은 RNN·Transformer와 무엇이 같고 무엇이 다른가?

## 한눈에

- graph(그래프)는 node와 node 쌍을 잇는 edge(에지)로 이뤄진 데이터다. node에는 정해진 순서가 없어서, graph 위의 연산은 node 순서에 기대면 안 된다. graph neural network(GNN, 그래프 신경망)의 layer(층)는 이웃의 feature(특징)를 합·평균처럼 순서와 상관없는 연산으로 모은 뒤 node 표현을 갱신한다. graph convolutional network(GCN)는 self-loop를 더한 adjacency matrix(인접 행렬)를 양 끝 node의 degree(차수) 제곱근으로 나눠 normalization(정규화)한 $\hat{\mathbf{A}}$를 layer마다 곱한다.
- node 200개인 stochastic block model(SBM) graph에서 label(라벨)이 있는 node 40개로 학습하면, 2층 GCN의 test accuracy(정확도)가 seed(시드) 0~4 모두 같은 크기의 multilayer perceptron(MLP, 다층 퍼셉트론)보다 높았다(평균 0.9713 대 0.7113). 반대로 weight(가중치) 없이 $\hat{\mathbf{A}}$만 32번 곱하면 가장 큰 connected component(연결 성분) 안에서 class(클래스)가 다른 node 쌍의 평균 cosine similarity(코사인 유사도)도 0.9943이 되어, node를 class로 가르기 어려워졌다. 이것이 over-smoothing이다.
- attention에 adjacency를 mask(마스크)로 걸면 이웃만 보는 graph attention이 된다. mask 없는 self-attention은 모든 node가 서로 이어진 complete graph(완전 그래프) 위의 GNN으로 볼 수 있다.
- state space model(SSM, 상태 공간 모델)의 이산 식 $\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1} + \bar{\mathbf{B}}x_t$는 [5.3장](05-03-rnn.md)의 recurrent neural network(RNN, 순환 신경망) 식에서 tanh를 뺀 linear recurrence다. parameter(파라미터)가 time step마다 같으면 recurrence를 펼쳐 kernel(커널) 하나의 convolution(합성곱)으로 쓸 수 있다. 한 step씩 돈 출력과 fast Fourier transform(FFT, 고속 푸리에 변환) convolution의 출력은 최대 $4.8 \times 10^{-7}$ 차이로 같았다. selective SSM은 $\Delta$·$\mathbf{B}$·$\mathbf{C}$를 입력에 따라 바꾸므로 고정 kernel이 없어지고 scan으로만 계산한다.
- RNN·Transformer·SSM은 학습 때 길이 축으로 나란히 계산할 수 있는지, 길이 $T$에 따라 계산량이 어떻게 느는지, 생성 때 무엇을 들고 가는지가 다르다. CPU에서 같은 스크립트를 세 번 돌려 $T$를 2048에서 4096으로 늘릴 때 시간의 slope(시간 배율의 $\log_2$)를 재면, attention은 2에 가깝고 FFT convolution과 recurrence는 1 근처였다. 생성 한 step의 시간은 recurrence가 길이와 상관없이 4 µs 안팎이었고, attention은 앞 위치가 256개에서 4096개로 늘 때 3~5배가 되었다.

## 1. graph 데이터

5부의 앞 장들은 데이터의 모양을 구조에 넣었다. [5.1장](05-01-cnn.md)의 convolution은 이미지의 이웃 픽셀이 격자로 놓여 있다는 것을, [5.3장](05-03-rnn.md)의 RNN은 token(토큰)이 한 줄로 놓여 있다는 것을 썼다. 그런데 연결이 격자도 한 줄도 아닌 데이터가 있다.

- 분자: Gilmer 등은 원자를 node로, 원자 종류 등을 node feature로 두고, 거리 정보가 없을 때 adjacency의 항을 단일·이중·삼중·방향족 결합 종류로 두어 분자 성질을 예측한다 [@Gilmer2017].
- 소셜 네트워크: 사용자가 node, 친구 관계가 edge이고, 나이 같은 사용자 속성이 node feature다 [@Bronstein2021].
- 도로망: 교차로를 node, 교차로를 잇는 도로를 edge로 볼 수 있다.

이런 데이터에서 node마다 이웃의 수가 다르고, 이웃 사이에 왼쪽·오른쪽 같은 방향도 없다. 이 장의 앞 절반(§1~§4)은 이런 데이터를 다루는 구조를, 뒤 절반(§5~§8)은 RNN의 recurrence를 다른 방식으로 계산하는 구조를 본다. 둘 다 5부의 블록이 다루지 못하거나 비용이 큰 문제, 곧 격자나 한 줄이 아닌 연결과, attention의 비용이 길이의 제곱으로 느는 아주 긴 sequence(시퀀스)에서 출발한다.

> **주의** 이 장은 같은 글자를 두 뜻으로 쓴다. §1~§4의 $\mathbf{A}$는 graph의 adjacency matrix이고 $\mathbf{H}$는 node 표현을 행으로 쌓은 matrix(행렬)다. §5~§7의 $\mathbf{A}$는 SSM의 state matrix이고 $\mathbf{h}$는 SSM의 state다. 각 절의 첫머리에 다시 밝힌다.

### 1.1 node·edge·adjacency matrix

graph $G = (V, E)$는 node의 집합 $V$와 node 쌍 사이 edge의 집합 $E \subseteq V \times V$다 [@Bronstein2021]. node는 vertex, edge는 link나 relation이라고도 부른다 [@Bronstein2021]. 이 장은 node 수를 $n$, node feature의 차원을 $F$로 쓴다. node feature를 행으로 쌓으면 shape `(n, F)`인 matrix $\mathbf{X}$가 된다 [@Bronstein2021].

연결은 shape `(n, n)`인 adjacency matrix $\mathbf{A}$로 나타낸다. node $i$와 $j$ 사이에 edge가 있으면 $A_{ij} = 1$, 없으면 0이다. edge에 방향이 없는 undirected graph에서는 $A_{ij} = A_{ji}$라 $\mathbf{A}$가 대칭이다. 행 $i$의 합 $\sum_j A_{ij}$는 node $i$의 이웃 수이고, 이것을 degree라 한다. 코드에서는 edge를 node 번호 쌍의 목록(edge list)으로 받는 일이 많다. node 5개, edge 5개인 graph를 edge list에서 adjacency matrix로 바꾼다.

```python
import torch

edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]          # edge list, node 5개
A = torch.zeros(5, 5)
for i, j in edges:
    A[i, j] = A[j, i] = 1.0                                # undirected라 대칭
print(A)
print(A.sum(dim=1))                                        # degree: 이웃 수
perm = torch.tensor([4, 2, 0, 3, 1])                       # 새 번호 k의 node = 옛 번호 perm[k]
P = torch.eye(5)[perm]                                     # permutation matrix
old_to_new = torch.argsort(perm)
A_new = torch.zeros(5, 5)
for i, j in edges:                                         # 새 번호로 edge list를 다시 읽는다
    a, b = old_to_new[i], old_to_new[j]
    A_new[a, b] = A_new[b, a] = 1.0
print((P @ A @ P.T - A_new).abs().max().item())
```

```text
tensor([[0., 1., 1., 0., 0.],
        [1., 0., 1., 0., 0.],
        [1., 1., 0., 1., 0.],
        [0., 0., 1., 0., 1.],
        [0., 0., 0., 1., 0.]])
tensor([2., 2., 3., 2., 1.])
0.0
```

![node 5개 graph와 adjacency matrix](../figures/05-09-graph.svg)

그림: 위는 위 코드의 graph다. node 0의 이웃은 1과 2이고, node 3은 node 0에서 edge 두 개(2 hop), node 4는 세 개(3 hop) 떨어져 있다. 아래는 같은 graph의 adjacency matrix로, 파란 칸이 1이고 오른쪽 열이 행 합(degree)이다. §2~§4의 코드는 모두 이 graph를 쓴다.

출력의 둘째 줄이 degree 2, 2, 3, 2, 1이다. adjacency matrix는 node 수의 제곱만큼 칸이 있지만 대부분이 0이다. 그래서 Kipf·Welling은 $\mathbf{A}$를 sparse matrix로 두어 메모리가 edge 수에 비례하게 하고, 계산도 edge 수에 비례하게 한다 [@Kipf2017]. 이 장의 코드는 graph가 작아 0까지 모두 저장하는 dense matrix로 계산한다.

### 1.2 node 순서는 정해져 있지 않다

graph의 핵심 구조적 성질은 node에 정해진 순서가 없다는 것이고, 그래서 graph 위의 연산은 node 순서에 기대지 않아야 한다 [@Bronstein2021]. 그런데 node feature를 $\mathbf{X}$의 행으로 쌓는 순간 순서를 하나 정한 셈이 된다 [@Bronstein2021]. 같은 분자를 원자 번호를 다르게 매겨 저장해도 같은 분자다. 모델이 번호를 매긴 방식에 따라 다른 답을 내면 안 된다.

순서를 바꾸는 것은 shape `(n, n)`인 permutation matrix(순열 행렬) $\mathbf{P}$로 $\mathbf{X}$의 행 순서를 바꾸는 것이다 [@Bronstein2021]. $\mathbf{P}$는 identity matrix(단위 행렬)의 행 순서를 바꾼 matrix이고, 위 코드에서는 `torch.eye(5)[perm]`이다. node 순서를 바꾸면 adjacency의 행과 열도 같이 바뀌어 $\mathbf{P}\mathbf{A}\mathbf{P}^\top$가 된다 [@Bronstein2021]. 위 코드의 마지막 줄은 이 식으로 바꾼 $\mathbf{A}$가 새 번호로 edge list를 다시 읽어 만든 $\mathbf{A}$와 정확히 같다는 것(최대 차이 0.0)을 보인다.

### 1.3 격자와 한 줄도 graph다

Bronstein 등은 격자(grid)를 graph의 특수한 경우로 본다 [@Bronstein2021]. 이미지의 픽셀을 node로, 이웃 픽셀 사이를 edge로 두면 격자 graph가 된다. 주기 경계 조건, 곧 끝과 처음이 이어져 있다고 가정하면, 1차원 격자는 node $u$가 $u - 1$, $u + 1$과 이어진 ring graph로 볼 수 있다 [@Bronstein2021]. 경계를 잇지 않으면 token 열은 앞뒤 token끼리만 이어진 한 줄짜리 graph다. 격자에서는 node 순서가 고정되어 있어서 이런 모델은 순서 바꾸기를 신경 쓸 필요가 없고, 대신 이동(translation)에 대한 더 강한 가정을 쓴다 [@Bronstein2021]. [5.1장 §6.2](05-01-cnn.md#62-이동에-대해-equivariance와-invariance)의 translation equivariance가 그 가정이다. edge가 하나도 없는 graph는 집합(set)이다 [@Bronstein2021].

같은 책의 구조-영역 표는 convolutional neural network(CNN, 합성곱 신경망)를 Grid, long short-term memory(LSTM, 장단기 메모리)를 1D Grid, GNN을 Graph, Transformer를 Complete Graph에 놓는다 [@Bronstein2021]. 앞 장의 구조들이 각자 정해진 모양의 graph를 가정했다면, GNN은 graph의 모양을 입력으로 받는다. Transformer가 complete graph에 놓이는 까닭은 §4에서 본다.

## 2. message passing과 순서 무관성

### 2.1 이웃의 message를 모은다

Gilmer 등은 앞선 문헌의 graph 모델 적어도 여덟 가지를 Message Passing Neural Network(MPNN)라는 하나의 틀로 기술했다 [@Gilmer2017]. forward pass(순전파)는 message passing 단계와 readout 단계로 나뉘고, message passing 단계는 message 함수 $M_t$와 update 함수 $U_t$로 $T$ step 돈다 [@Gilmer2017]. 이 $T$는 message passing을 반복하는 횟수이고, 이 장 뒤쪽에서 sequence 길이로 쓰는 $T$와는 다르다. node $v$의 이웃 집합을 $N(v)$라 하면 한 step은 다음과 같다 [@Gilmer2017].

$$\mathbf{m}_v^{t+1} = \sum_{w \in N(v)} M_t\big(\mathbf{h}_v^t, \mathbf{h}_w^t, \mathbf{e}_{vw}\big), \qquad \mathbf{h}_v^{t+1} = U_t\big(\mathbf{h}_v^t, \mathbf{m}_v^{t+1}\big)$$

$\mathbf{h}_v^t$는 step $t$에서 node $v$의 상태, $\mathbf{e}_{vw}$는 edge의 feature, $\mathbf{m}_v^{t+1}$은 이웃에게서 모은 message다. $M_t$와 $U_t$는 학습하는 미분 가능한 함수다 [@Gilmer2017]. graph 전체에 대한 답(예: 분자 하나의 성질)이 필요하면 readout 함수 $R$이 마지막 step의 node 상태 전체에서 vector(벡터) 하나 $\hat{\mathbf{y}} = R(\{\mathbf{h}_v^T \mid v \in G\})$를 만든다 [@Gilmer2017].

식을 말로 읽으면, node마다 이웃 하나하나에게서 message를 계산해 더하고, 그 합과 자기 상태로 새 상태를 정한다. step을 한 번 돌면 이웃의 정보가, 두 번 돌면 이웃의 이웃 정보까지 들어온다. Bronstein 등은 이런 계산을 하는 layer를 GNN layer라 부르고, 이 국소 함수를 diffusion·propagation·message passing이라고도 부른다고 쓴다 [@Bronstein2021].

### 2.2 모으는 연산은 순서와 상관없어야 한다

식의 $\sum_{w \in N(v)}$는 이웃을 어떤 순서로 더해도 같다. 이것이 §1.2의 요구를 채우는 자리다. 모으는 연산은 보통 합·평균·최댓값처럼 parameter가 없는 연산이다 [@Bronstein2021]. 이웃을 번호 순서대로 이어 붙여(concatenate) 다른 weight를 곱하면 번호를 매긴 방식이 결과를 바꾼다. 이웃 수가 node마다 달라서 이어 붙인 길이도 일정하지 않다.

node마다 출력을 내는 함수 $\Phi$가 $\Phi(\mathbf{P}\mathbf{X}) = \mathbf{P}\Phi(\mathbf{X})$를 만족하면 permutation equivariance를 가진다 [@Bronstein2021]. [5.6장 §5.1](05-06-transformer.md#51-순서를-모르는-block)에서 위치 정보가 없는 Transformer block이 가진 그 성질이다. graph에서는 adjacency도 함께 바뀌므로 조건이 다음과 같다 [@Bronstein2021].

$$\Phi\big(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top\big) = \mathbf{P}\Phi(\mathbf{X}, \mathbf{A}) \quad \text{(모든 permutation matrix } \mathbf{P}\text{)}$$

graph 전체에 하나의 답을 내는 함수 $f$에는 $f(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top) = f(\mathbf{X}, \mathbf{A})$, 곧 permutation invariance(순열 불변)를 요구한다 [@Bronstein2021]. Gilmer 등도 readout 함수는 node 상태의 순서 바꾸기에 invariant해야 한다고 쓴다 [@Gilmer2017].

message passing layer 하나를 짜서 확인한다. message는 이웃 상태에 weight를 곱한 것으로, update는 자기 상태에 다른 weight를 곱해 message 합과 더한 뒤 rectified linear unit(ReLU)을 씌우는 것으로 둔다. 이웃의 message를 모두 더하는 일은 `A @ msg(X)` 한 번이다. $\mathbf{A}$의 행 $v$는 이웃 자리만 1이라, 그 행과의 곱이 이웃 message의 합이 되기 때문이다.

```python
import torch
from torch import nn

torch.manual_seed(0)
A = torch.zeros(5, 5)
for i, j in [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]:
    A[i, j] = A[j, i] = 1.0
X = torch.randn(5, 3)                                      # node feature (n, F) = (5, 3)
msg, upd = nn.Linear(3, 4, bias=False), nn.Linear(3, 4)


def layer(X, A):
    m = A @ msg(X)                                         # 이웃 message의 합 (n, 4)
    return torch.relu(upd(X) + m)                          # update: 자기 상태와 모은 message


P = torch.eye(5)[torch.tensor([4, 2, 0, 3, 1])]
out, out_p = layer(X, A), layer(P @ X, P @ A @ P.T)
print(tuple(out.shape), (out_p - P @ out).abs().max().item())          # equivariance
print((out_p.sum(dim=0) - out.sum(dim=0)).abs().max().item())          # 합 readout은 invariance
```

```text
(5, 4) 1.1920928955078125e-07
2.384185791015625e-07
```

node 순서를 바꿔 넣은 출력은 원래 출력의 행 순서를 같은 $\mathbf{P}$로 바꾼 것과 최대 $1.2 \times 10^{-7}$ 차이다. node 출력을 모두 더한 readout은 순서와 상관없이 $2.4 \times 10^{-7}$ 차이로 같다. 0이 아닌 것은 순서를 바꾸면 같은 수를 더하는 순서가 달라져 float32의 반올림이 달라지기 때문이다. 이 layer의 weight `msg`와 `upd`는 node마다 같은 것을 쓴다. 그래서 parameter 수는 node 수와도, graph의 모양과도 상관없고, 학습 때 보지 못한 크기의 graph에도 같은 weight를 걸 수 있다.

> **핵심** GNN layer는 node마다 이웃의 message를 순서와 상관없는 연산으로 모으고, 그 결과로 node 상태를 갱신한다. 그래서 node 순서를 바꾸면 출력도 같은 순서로 바뀔 뿐이다.

## 3. GCN과 그 한계

### 3.1 식: normalize한 adjacency를 곱한다

Kipf·Welling은 다음 layer 식을 쓰는 다층 모델을 graph convolutional network라 불렀다 [@Kipf2017]. 이 책의 표기로 옮기면 다음과 같다.

$$\mathbf{H}^{(\ell)} = \phi\big(\hat{\mathbf{A}}\mathbf{H}^{(\ell-1)}\mathbf{W}^{(\ell)\top}\big)$$

$$\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$$

$\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}$는 각 node에 자기 자신으로 가는 edge(self-loop)를 더한 adjacency이고, $\tilde{\mathbf{D}}$는 대각선에 $\tilde{\mathbf{A}}$의 행 합 $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$를 둔 대각 matrix다 [@Kipf2017]. $\mathbf{H}^{(0)} = \mathbf{X}$이고, $\mathbf{H}^{(\ell)}$은 layer $\ell$의 출력으로 shape `(n, F_ℓ)`이다. $\mathbf{W}^{(\ell)}$은 [4.2장 §2](../part04-deep-learning/04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 `nn.Linear`와 같은 `(out, in)` weight이고, $\phi$는 ReLU 같은 activation function(활성화 함수)이다. $\hat{\mathbf{A}}$는 graph가 정해지면 바뀌지 않으므로 전처리 단계에서 한 번 계산한다 [@Kipf2017].

$\hat{\mathbf{A}}$의 원소로 쓰면 무엇을 하는지 보인다. $\tilde{d}_i = \tilde{D}_{ii}$라 하면 $\hat{A}_{ij} = \tilde{A}_{ij} / \sqrt{\tilde{d}_i \tilde{d}_j}$다. 그래서 node $i$의 새 표현은 자기 자신과 이웃 $j$의 $\mathbf{W}\mathbf{h}_j$를 $1/\sqrt{\tilde{d}_i \tilde{d}_j}$로 줄여 더한 것이다. Gilmer 등은 Kipf·Welling 모델을 message 함수가 $M_t(\mathbf{h}_v, \mathbf{h}_w) = c_{vw}\mathbf{h}_w$, $c_{vw} = (\deg(v)\deg(w))^{-1/2}A_{vw}$인 MPNN으로 적는다 [@Gilmer2017]. Bronstein 등은 이렇게 graph 구조에서 정한 고정 계수로 이웃을 모으는 layer를 convolutional 종류에 넣고, Kipf·Welling을 그 예로 든다 [@Bronstein2021].

normalization이 없으면 이웃을 그냥 더하게 되어, 이웃이 많은 node일수록 값이 커진다. self-loop를 normalize 전에 더하는 것(renormalization trick)에는 따로 까닭이 있다. Kipf·Welling이 graph 위의 국소 spectral filter를 1차로 근사해 얻은 연산자(이 절 끝 「주의」)는 $\mathbf{I} + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$다 [@Kipf2017]. $\mathbf{D}$는 self-loop를 더하기 전 $\mathbf{A}$의 degree를 대각선에 둔 대각 matrix라, 이 연산자는 이미 degree로 normalize한 꼴이다. 그런데 eigenvalue(고윳값)가 $[0, 2]$ 범위라, 깊은 모델에서 거듭 곱하면 수치가 불안정해지고 exploding gradient(기울기 폭주)와 vanishing gradient(기울기 소실)로 이어질 수 있다 [@Kipf2017]. eigenvalue가 1보다 큰 방향의 성분은 곱할 때마다 커지므로, [5.3장 §4.2](05-03-rnn.md#42-같은-matrix를-거듭-곱한다)에서 같은 matrix를 거듭 곱한 것과 같은 일이 생긴다. 그래서 Kipf·Welling은 self-loop를 먼저 더한 $\tilde{\mathbf{A}}$를 $\tilde{\mathbf{D}}$로 normalize하는 $\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$로 바꾼다 [@Kipf2017].

**손 계산.** §1의 graph에 self-loop를 더하면 degree는 2, 2, 3, 2, 1에서 $\tilde{d} = 3, 3, 4, 3, 2$가 된다. node 0의 행은 $\hat{A}_{00} = 1/3$, $\hat{A}_{01} = 1/\sqrt{3 \cdot 3} = 0.3333$, $\hat{A}_{02} = 1/\sqrt{3 \cdot 4} = 0.2887$이고 나머지는 0이다. 이웃이 더 많은 node 2에서 오는 값을 조금 더 줄인다.

이런 layer를 $k$개 쌓으면 한 node의 출력은 $k$ hop 안의 node에만 달려 있다 [@Kipf2017]. layer 하나가 이웃 한 칸만 섞으므로 당연한 결과다. 2층 GCN에서 node 0의 출력이 2 hop 떨어진 node 3과 3 hop 떨어진 node 4의 feature에 달려 있는지 확인한다.

```python
import torch
from torch import nn

torch.manual_seed(0)
A = torch.zeros(5, 5)
for i, j in [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]:
    A[i, j] = A[j, i] = 1.0
A_tilde = A + torch.eye(5)                                 # self-loop를 더한다
d = A_tilde.sum(dim=1)                                     # D̃의 대각선
A_hat = A_tilde / torch.sqrt(d[:, None] * d[None, :])      # D̃^{-1/2} Ã D̃^{-1/2}
print(d, A_hat[0])
W0, W1 = nn.Linear(3, 4, bias=False), nn.Linear(4, 2, bias=False)
gcn = lambda X: A_hat @ W1(torch.relu(A_hat @ W0(X)))      # 2층 GCN
X = torch.randn(5, 3)
for node in (3, 4):                                        # node 0에서 2 hop, 3 hop
    X2 = X.clone()
    X2[node] += 1.0
    print(node, (gcn(X2)[0] - gcn(X)[0]).abs().max().item())
```

```text
tensor([3., 3., 4., 3., 2.]) tensor([0.3333, 0.3333, 0.2887, 0.0000, 0.0000])
3 0.021497998386621475
4 0.0
```

첫 줄은 손 계산의 $\tilde{d}$와 $\hat{\mathbf{A}}$의 node 0 행이다. node 3의 feature를 바꾸면 node 0의 출력이 0.0215만큼 달라지고, node 4를 바꾸면 정확히 0.0만큼 달라진다. [5.1장 §5](05-01-cnn.md#5-receptive-field)의 receptive field(수용 영역)가 layer마다 넓어진 것처럼, GCN에서 node 하나가 보는 범위는 layer마다 1 hop씩 넓어진다.

> **표준과 관례** Kipf·Welling은 layer 식을 $\mathbf{H}\mathbf{W}$로 쓰고 weight를 shape `(in, out)`으로 둔다 [@Kipf2017]. 이 책은 `nn.Linear`의 `(out, in)`을 따라 $\mathbf{H}\mathbf{W}^\top$로 쓴다. 계산은 같다. 원 논문은 node 수를 $N$으로 쓰지만, 이 장은 $N$을 §5부터 SSM의 state 크기로 쓰므로 node 수를 $n$으로 쓴다. 원 논문의 식에는 bias(편향)가 없고, 이 장의 GCN 코드도 bias를 두지 않는다.

> **주의** GCN의 convolution은 [5.1장](05-01-cnn.md)의 convolution과 이름만 같다. 5.1장의 kernel은 창 안의 상대 위치마다 weight가 다르다. GCN은 이웃 모두에 같은 $\mathbf{W}$를 곱하고, 이웃마다 다른 것은 graph에서 정한 계수 $\hat{A}_{ij}$뿐이다. convolution이라는 이름은 graph 위의 국소 spectral filter를 1차로 근사한 데서 왔다 [@Kipf2017]. graph 전체에서 같은 filter parameter를 쓴다는 점은 같다 [@Kipf2017].

### 3.2 실험: SBM graph에서 GCN과 MLP

Kipf·Welling이 다룬 문제는 label이 node의 일부에만 있는 graph에서 나머지 node의 class를 맞히는 것으로, graph를 쓰는 semi-supervised learning(준지도 학습)이다 [@Kipf2017]. loss(손실)는 label이 있는 node들의 cross-entropy(교차 엔트로피)이고, 학습은 step마다 graph 전체를 쓰는 full batch(배치)다 [@Kipf2017]. citation network(논문을 node, 인용 관계를 edge로 둔 graph) 실험에서는 class마다 label 20개만 쓰고 feature는 모든 node 것을 쓴다 [@Kipf2017]. 같은 꼴의 문제를 작은 합성 graph로 만들어, graph를 쓰는 GCN과 쓰지 않는 MLP를 비교한다.

stochastic block model은 cluster(군집)를 심어 둔 random graph model로, clustering(군집화)과 community detection 연구의 표준 모델로 널리 쓰인다 [@Abbe2018]. 정의는 이렇다: node마다 community(이 실험의 class)를 정하고, 두 node를 다른 쌍과 상관없이 그 두 community로 정한 확률에 따라 잇는다 [@Abbe2018]. Abbe의 정의는 node의 community를 확률로 뽑지만, community 크기를 고정하는 정의도 있고 그 논문의 목적에서는 본질적으로 같다고 쓴다 [@Abbe2018]. 이 실험은 크기를 100개씩으로 고정한다. 모든 쌍의 확률이 같으면 Erdős–Rényi random graph가 되어 community를 의미 있게 찾아낼 수 없다 [@Abbe2018]. 이 실험은 같은 class끼리 열 배 잘 이어지게 한다.

**설정.** 아래 값은 실행 전에 정해 두었다.

| 항목 | 값 |
|---|---|
| graph | node 200개, class 2개(100개씩). 같은 class 쌍은 확률 0.05, 다른 class 쌍은 0.005로 잇는다. undirected, self-loop 없음 |
| feature | 16차원. class마다 평균 vector를 성분의 standard deviation(표준편차) 0.3으로 뽑고, node마다 standard normal noise(잡음)를 더한다 |
| 나누기 | class마다 20개씩 학습 node 40개, 나머지 160개가 test |
| 모델 | 2층, hidden 16, ReLU, bias 없음. GCN은 layer마다 $\hat{\mathbf{A}}$를 곱하고, MLP는 곱하지 않는다. 두 모델은 같은 초기 weight에서 시작한다 |
| 학습 | Adam, learning rate(학습률) 0.01, 200 step, full batch, 학습 node의 cross-entropy |
| 반복 | seed 0~4. seed마다 graph를 새로 만든다 |

이 설정에서 node 하나의 degree의 expectation(기댓값)은 같은 class 이웃 $99 \times 0.05 = 4.95$개와 다른 class 이웃 $100 \times 0.005 = 0.5$개를 더한 5.45다. edge 수의 expectation은 같은 class 쌍 9,900개 × 0.05 = 495개와 다른 class 쌍 10,000개 × 0.005 = 50개를 더한 545개다. degree가 0인 고립 node가 나올 확률은 node 하나에 $0.95^{99} \times 0.995^{100} = 0.0038$이라, node 200개에서 평균 0.76개쯤 나온다. 결과 표의 connected component는 edge를 따라 서로 오갈 수 있는 node를 모두 모은 묶음이고, 다른 component의 node와는 edge가 없다.

**가설(실행 전에 정함).** H1: GCN의 test accuracy가 MLP보다 높다, seed 0~4 모두.

**결과.** [`gcn_vs_mlp.py`](../code/part05/05-09-other-architectures/README.md)를 돌린 결과다.

| seed | edge 수 | 고립 node | connected component 수 | 가장 큰 component | GCN test | MLP test |
|---|---|---|---|---|---|---|
| 0 | 568 | 1 | 2 | 199 | 0.9750 | 0.8125 |
| 1 | 566 | 1 | 2 | 199 | 0.9688 | 0.6000 |
| 2 | 572 | 0 | 1 | 200 | 0.9500 | 0.7063 |
| 3 | 537 | 2 | 3 | 198 | 0.9750 | 0.7437 |
| 4 | 560 | 1 | 2 | 199 | 0.9875 | 0.6938 |

test accuracy는 GCN이 평균 0.9713(standard deviation 0.0137), MLP가 평균 0.7113(standard deviation 0.0775)이었다. 학습 node accuracy는 GCN이 다섯 seed 모두 1.000, MLP는 seed 3의 0.975를 빼면 1.000이었다. connected component 수는 고립 node 수에 1을 더한 값이었다. 곧 고립 node를 빼면 모든 node가 component 하나로 이어져 있었다.

**판정.** H1은 다섯 seed 모두에서 성립했다.

**읽는 법.** MLP는 학습 node 40개를 거의 다 맞히고도 test에서는 0.60~0.81에 그쳤다. node 하나의 feature에는 class 평균(성분의 standard deviation 0.3)보다 큰 noise(standard deviation 1)가 섞여 있어서, 40개만 보고 가르는 선을 정하면 noise까지 외운다. GCN은 이웃의 feature를 함께 보는데, 이 graph에서 edge의 89~94%가 같은 class 사이에 있었다. 같은 class 이웃의 feature를 평균하면 noise는 줄고 class 평균은 남는다. Li 등은 GCN의 계산을 node의 새 feature를 자신과 이웃 feature의 weighted average(가중 평균)로 계산하는 Laplacian smoothing으로 보고, 같은 cluster의 node는 촘촘히 이어지는 경향이 있어 feature가 비슷해진다고 설명한다 [@Li2018]. Bronstein 등도 edge가 같은 class를 시사하는 graph에서는 고정 계수로 모으는 convolutional 종류가 흔히 훨씬 나은 선택이라고 쓴다 [@Bronstein2021].

이 결과의 범위도 분명히 해 둔다. 이 실험의 graph는 같은 class끼리 잘 이어지도록 만든 것이다. edge가 class와 상관없이 놓인 graph라면 이웃을 평균하는 것이 도움이 된다는 보장이 없다. node 200개짜리 합성 graph의 숫자이므로 실제 citation network의 accuracy와 비교하지 않는다. Li 등은 Cora citation network(class마다 label 20개)에서 1층 GCN도 1층 fully connected network를 큰 차이로 앞섰다고 보고한다 [@Li2018].

### 3.3 over-smoothing: layer를 쌓으면

이웃 평균이 도움이 된다면 layer를 더 쌓아 더 멀리 평균하면 어떨까. Li 등은 convolution layer가 많은 깊은 GCN에서는 출력 feature가 over-smoothing되어 다른 cluster의 node를 구별할 수 없게 될 수 있다는 우려를 제기했다 [@Li2018]. $\hat{\mathbf{A}}\mathbf{X}$는 Laplacian smoothing의 한 꼴(symmetric Laplacian smoothing)과 같다 [@Li2018]. 이 smoothing을 아주 여러 번 거듭하면 graph의 각 connected component 안 node feature가 한 값으로 수렴하고, symmetric Laplacian smoothing이면 degree의 제곱근에 비례하는 값으로 수렴한다(Li 등의 Theorem 1) [@Li2018]. 이 정리는 weight와 nonlinearity 없이 smoothing 연산자만 거듭 곱하는 경우를 다루고, bipartite graph(이분 그래프)인 component가 없는 graph를 가정한다 [@Li2018]. bipartite graph는 모든 edge가 서로 다른 그룹의 node를 잇도록 node를 두 그룹으로 나눌 수 있는 graph다. self-loop는 한 node를 자기 자신과 잇는 edge라 두 끝이 늘 같은 그룹에 있다. 그래서 모든 node에 self-loop를 더한 GCN의 graph에는 bipartite component가 없어 이 조건을 채운다 [@Li2018]. 값이 degree의 제곱근에 비례한다는 것은 connected component 안 node 표현이 모두 같은 방향을 가리킨다는 뜻이고, 그러면 node 사이 cosine similarity가 1이다. Li 등은 이렇게 feature를 구별할 수 없게 되면 classification(분류) accuracy가 떨어진다고 쓴다 [@Li2018].

정리는 connected component 안의 이야기다. 서로 이어지지 않은 component 사이에는 smoothing이 정보를 옮기지 않는다. 그래서 이 측정은 §3.2와 같은 graph에서 가장 큰 connected component의 node만 본다. 그 component는 node 198~200개였다.

**설정.** seed 0~4마다 §3.2와 같은 graph와 feature에서, layer 수 $\ell = 1, \dots, 32$의 출력을 세 가지로 잰다.

- (가) 학습 전 GCN: PyTorch 기본 초기값의 `nn.Linear(16, 16, bias=False)` 32개로 $\mathbf{Z}^{(\ell)} = \hat{\mathbf{A}}\mathbf{H}^{(\ell-1)}\mathbf{W}^{(\ell)\top}$, $\mathbf{H}^{(\ell)} = \mathrm{ReLU}(\mathbf{Z}^{(\ell)})$를 계산하고 $\mathbf{Z}^{(\ell)}$을 잰다.
- (나) 대조: 같은 weight에서 $\hat{\mathbf{A}}$만 뺀 학습 전 MLP.
- (다) weight와 ReLU 없이 $\hat{\mathbf{A}}$만 $\ell$번 곱한 $\hat{\mathbf{A}}^\ell\mathbf{X}$. Li 등의 Theorem 1이 다루는 경우다.

잴 값은 가장 큰 connected component 안 서로 다른 node 쌍의 cosine similarity 평균이다. (나)는 depth(깊이)만 늘린 효과를 $\hat{\mathbf{A}}$의 효과와 가르려고 둔 대조다.

**가설(실행 전에 정함).** H2: (가)의 평균 cosine이 $\ell = 32$에서 0.99 이상이고 $\ell = 1$보다 크다. H3: (다)의 평균 cosine이 $\ell = 32$에서 0.99 이상이다. H4: (나)의 $\ell = 32$ 값이 (가)의 $\ell = 32$ 값보다 작다. 셋 다 seed 0~4 모두에서 성립하는지 본다.

**결과.** [`oversmoothing.py`](../code/part05/05-09-other-architectures/README.md)로 잰 seed 다섯 개의 평균이다.

| layer 수 $\ell$ | (가) 학습 전 GCN | (나) 대조 MLP | (다) $\hat{\mathbf{A}}^\ell\mathbf{X}$ |
|---|---|---|---|
| 1 | 0.1697 | 0.0348 | 0.1876 |
| 2 | 0.6144 | 0.3338 | 0.3550 |
| 4 | 0.8357 | 0.5152 | 0.5863 |
| 8 | 0.9905 | 0.8687 | 0.8048 |
| 16 | 0.9979 | 0.9021 | 0.9529 |
| 32 | 0.9997 | 0.9868 | 0.9970 |

$\ell = 32$에서 seed 범위는 (가) 0.9987~1.0000, (나) 0.9376~0.9999, (다) 0.9899~0.9994였다.

**판정.** H2는 다섯 seed 모두에서 성립했다. H3은 네 seed에서 성립했고, seed 4는 0.9899로 0.99에 조금 못 미쳤다. H4는 다섯 seed 모두에서 성립했다.

![layer 수에 따른 over-smoothing](../figures/05-09-oversmoothing.svg)

그림: ①은 위 표의 세 가지를 $\ell = 1$~32 전체로 그렸고, 가로축은 log 눈금이다. ②는 (다)를 같은 class 쌍과 다른 class 쌍으로 나눈 평균이다.

**읽는 법.** (가)는 $\ell = 8$에서 이미 평균 0.9905로, 가장 큰 connected component의 node 표현이 거의 한 방향으로 모였다. 그런데 대조 (나)도 $\ell = 32$에서 평균 0.9868까지 올라갔다. 이 측정에서는 학습 전 network를 깊게 쌓는 것만으로도 node 표현의 방향이 서로 비슷해졌다. 그래서 학습 전 GCN의 평균 cosine 하나만 보고 그것을 $\hat{\mathbf{A}}$의 smoothing 탓으로 돌릴 수는 없다. 다섯 seed의 $\ell = 1$~32 모두에서 (가)가 같은 depth의 (나)보다 높았고, 그 가운데 $\ell = 32$의 비교가 H4였다. 이 측정이 말해 주는 것은 여기까지다.

$\hat{\mathbf{A}}$만의 효과는 (다)가 보여 준다. 그림 ②에서 같은 class 쌍의 평균 cosine은 $\ell = 1$에서 0.3483, 다른 class 쌍은 0.0285였다. $\ell = 4$에서는 각각 0.8396과 0.3355로 둘의 차가 오히려 커졌다. seed마다 보면 차가 가장 큰 곳은 $\ell = 3$이나 4였다. $\ell = 32$에서는 0.9997과 0.9943으로 차가 거의 사라졌다. $\ell = 2$의 차가 $\ell = 1$보다 크고 $\ell = 32$의 차가 $\ell = 1$보다 작은 것은 다섯 seed 모두 같았다. 몇 번의 smoothing은 같은 class끼리 모아 class를 가르기 쉽게 만들고, 너무 많은 smoothing은 다른 class까지 한 방향으로 모은다. Li 등도 조건은 다르지만 비슷한 모양을 보고했다: 학습 전 GCN을 1~5층으로 쌓아 karate club graph(node 34개, class 2개)의 출력을 그려 보면 smoothing 한 번은 잘 갈리지 않고, 두 번은 비교적 잘 갈리며, 더 거듭하면 두 class가 섞였다 [@Li2018].

학습한 모델에서도 depth는 득이 되지 않았다: Kipf·Welling의 depth 실험(Cora·Citeseer·Pubmed, label 전부 사용, 5-fold cross-validation(교차 검증), 400 epoch)에서 가장 좋은 결과는 2층이나 3층에서 나왔다 [@Kipf2017]. 같은 실험에서 7층보다 깊으면 residual connection(잔차 연결) 없이는 학습이 어려워질 수 있다고 관찰했다 [@Kipf2017]. Li 등도 깊은 GCN은 학습이 훨씬 어렵다고 쓴다 [@Li2018]. 반대로 graph convolution은 국소 filter라, label이 적을 때 얕은 GCN은 label 정보를 graph 전체로 충분히 퍼뜨리지 못한다 [@Li2018]. 얕으면 멀리 못 보고 깊으면 표현이 뭉개진다는 이 긴장이 GCN의 depth를 정할 때의 기준이다.

> **주의** 이 실험의 고립 node(seed마다 0~2개)는 측정에서 뺐다. 고립 node는 $\hat{A}_{ii} = 1$이라 자기 feature만 계속 쓰기 때문이다.

### 3.4 GCN이 하지 않는 것

Kipf·Welling은 스스로 몇 가지 한계를 적었다: mini-batch(미니배치) 학습을 정확하게 하려면 $K$층 GCN이 보는 $K$ hop 이웃을 모두 메모리에 두어야 하고, edge feature를 자연스럽게 다루지 못하며 undirected graph에 한정되고, 자기 자신과 이웃 edge의 중요도가 같다고 암묵적으로 가정한다 [@Kipf2017]. 마지막 가정을 푸는 것이 §4의 attention이다.

그전의 node embedding(임베딩) 방법 대부분은 학습 때 graph의 모든 node가 있어야 하는 transductive 방식이었다 [@Hamilton2017]. GraphSAGE는 node마다 embedding을 따로 배우는 대신 국소 이웃에서 feature를 sampling(샘플링)해 모으는 함수를 배워, 학습 때 보지 못한 node에도 쓸 수 있게 했다 [@Hamilton2017]. 이웃 전체 대신 크기가 정해진 이웃 집합을 uniform하게 뽑고, 이웃을 모으는 layer(원 논문 Algorithm 1의 depth $k$)마다 새로 뽑는다 [@Hamilton2017]. 큰 graph의 이웃 sampling과 sparse 연산, graph 라이브러리는 이 장에서 코드로 다루지 않는다.

## 4. attention과 graph

### 4.1 이웃끼리만 attention: GAT

graph attention network(GAT)는 GCN과 달리 같은 이웃 안의 node들에 서로 다른 중요도를 줄 수 있다 [@Velickovic2018]. graph attentional layer는 먼저 모든 node에 같은 linear transformation $\mathbf{W}$를 걸고, attention mechanism $a$로 node $j$의 feature가 node $i$에 얼마나 중요한지 나타내는 점수 $e_{ij} = a(\mathbf{W}\mathbf{h}_i, \mathbf{W}\mathbf{h}_j)$를 계산한다 [@Velickovic2018]. 가장 일반적인 꼴에서는 모든 node가 다른 모든 node를 보는데, 그러면 graph 구조 정보를 모두 버린다 [@Velickovic2018]. 그래서 graph 구조는 masked attention으로 넣는다: $e_{ij}$를 $i$의 이웃 $N_i$에 속한 $j$에 대해서만 계산한다 [@Velickovic2018]. 원 논문의 모든 실험에서 $N_i$는 $i$의 1 hop 이웃에 $i$ 자신을 더한 것이다 [@Velickovic2018].

점수를 이웃에 걸쳐 softmax(소프트맥스)로 normalize한 $\alpha_{ij}$로 이웃의 $\mathbf{W}\mathbf{h}_j$를 weighted average해 출력을 낸다 [@Velickovic2018]. 원 논문의 attention mechanism은 다음과 같다 [@Velickovic2018].

$$e_{ij} = \mathrm{LeakyReLU}\big(\mathbf{a}^\top[\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_j]\big)$$

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in N_i}\exp(e_{ik})}, \qquad \mathbf{h}'_i = \sigma\Big(\sum_{j \in N_i}\alpha_{ij}\mathbf{W}\mathbf{h}_j\Big)$$

$\mathbf{W}$는 shape `(F', F)`인 공유 weight, $\mathbf{a}$는 크기 $2F'$인 weight vector, $\|$는 두 vector를 이어 붙이는 것이고, $\sigma$는 출력에 씌우는 nonlinearity다 [@Velickovic2018]. 원 논문은 leaky ReLU의 음수 쪽 slope를 0.2로 둔다 [@Velickovic2018]. 이 장은 attention weight를 $\alpha_{ij}$로 쓴다. [5.5장](05-05-attention.md)은 attention weight matrix를 $\mathbf{A}$로 썼는데, 이 절의 $\mathbf{A}$는 adjacency라서다.

$\mathbf{a}$를 앞 절반 $\mathbf{a}_1$과 뒤 절반 $\mathbf{a}_2$로 나누면 $\mathbf{a}^\top[\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_j] = \mathbf{a}_1^\top\mathbf{W}\mathbf{h}_i + \mathbf{a}_2^\top\mathbf{W}\mathbf{h}_j$다. 그래서 점수 matrix 전체를 broadcasting(브로드캐스팅) 한 번으로 만들 수 있다. 이웃이 아닌 칸은 [5.5장 §5.1](05-05-attention.md#51-causal-mask)의 causal mask처럼 softmax 전에 $-\infty$로 막는다. 막을 칸을 정하는 것이 위치 순서가 아니라 adjacency라는 것만 다르다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(2)
A = torch.zeros(5, 5)
for i, j in [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]:
    A[i, j] = A[j, i] = 1.0
X = torch.randn(5, 3)
W = torch.randn(4, 3)                                      # 모든 node에 같은 W, (F', F) = (4, 3)
a1, a2 = torch.randn(4), torch.randn(4)                    # a = [a1; a2], 크기 2F'
Wh = X @ W.T                                               # (n, F') = (5, 4)
e = F.leaky_relu((Wh @ a1)[:, None] + (Wh @ a2)[None, :], 0.2)   # e_ij (n, n)
keep = (A + torch.eye(5)) > 0                              # 이웃과 자기 자신만
alpha = torch.softmax(e.masked_fill(~keep, float("-inf")), dim=1)
out = alpha @ Wh                                           # σ를 씌우기 전: Σ_j α_ij W h_j
print(alpha.round(decimals=4))
print(alpha.sum(dim=1), alpha[~keep].abs().max().item(), tuple(out.shape))
```

```text
tensor([[0.3347, 0.3109, 0.3544, 0.0000, 0.0000],
        [0.3308, 0.2287, 0.4405, 0.0000, 0.0000],
        [0.2436, 0.2262, 0.2579, 0.2723, 0.0000],
        [0.0000, 0.0000, 0.4173, 0.4580, 0.1247],
        [0.0000, 0.0000, 0.0000, 0.7860, 0.2140]])
tensor([1., 1., 1., 1., 1.]) 0.0 (5, 4)
```

node 0의 행은 자기 자신과 이웃 1, 2에만 0.3347, 0.3109, 0.3544를 주고, 막은 칸은 모두 정확히 0이다. 행마다 합은 1이다. GCN이었다면 node 0의 행은 graph만으로 정해진 $1/3$, $1/3$, $0.2887$이었을 것이다. GAT의 비중은 node의 feature에서 계산되므로 입력이 바뀌면 같이 바뀐다.

원 논문은 [5.5장 §6](05-05-attention.md#6-multi-head-attention)처럼 따로 계산하는 attention $K$개를 나란히 돌려 결과를 이어 붙이는 multi-head attention을 쓰고, 마지막 layer에서는 이어 붙이는 대신 head의 평균을 낸다 [@Velickovic2018]. head 하나의 시간 복잡도는 $O(|V|FF' + |E|F')$로 GCN과 비슷한 수준이다 [@Velickovic2018]. GAT는 이웃 전체를 쓰고 이웃 안의 어떤 순서도 가정하지 않는다 [@Velickovic2018]. softmax의 분모가 이웃 전체의 합이므로 §2.2의 순서 무관성도 그대로다.

### 4.2 self-attention은 complete graph 위의 GNN이다

Bronstein 등은 GNN layer 문헌의 대부분을 이웃을 모으는 계수의 종류로 convolutional(고정 계수), attentional(feature로 계산한 계수), message-passing(일반 함수) 셋으로 나누고, 표현력은 convolutional ⊆ attentional ⊆ message-passing의 포함 관계라고 쓴다 [@Bronstein2021]. §3의 GCN이 첫째, §4.1의 GAT가 둘째에 해당한다.

사전 지식이 없어 어떤 연결도 미리 배제하지 않으면 모든 node가 서로 이어진 complete graph를 가정한다 [@Bronstein2021]. Bronstein 등은 complete graph 위의 attentional GNN이 Transformer의 핵심인 self-attention 연산이 된다고 쓴다 [@Bronstein2021]. 위 코드에서 `keep`을 모두 `True`로 두고 점수를 query(쿼리)·key(키)의 scaled dot product(내적)로 바꾸면 [5.5장 §2.1](05-05-attention.md#21-정의)의 self-attention이다. softmax로 normalize한 attention 계수는 0과 1 사이에 있으므로, self-attention은 입력에서 soft adjacency matrix를 계산해 내는 것으로도 볼 수 있다 [@Bronstein2021].

sequence를 다룰 때는 node가 자기 위치를 알아야 하는데 complete graph에서 모으는 연산은 위치를 무시하므로, Transformer는 node feature에 위치를 담는 positional encoding(위치 인코딩)을 더해 이 문제를 푼다 [@Bronstein2021]. [5.6장 §5](05-06-transformer.md#5-위치-정보)의 위치 정보가 바로 이것이다. graph의 말로 하면, Transformer는 연결을 모두 열어 두고 위치 정보로 「이 node들이 한 줄로 놓여 있다」는 구조 정보를 따로 준다. graph의 Laplacian은 §3.1의 대각 matrix $\mathbf{D}$(대각선에 degree)에서 adjacency를 뺀 $\mathbf{L} = \mathbf{D} - \mathbf{A}$로 정의한다 [@Li2018]. Bronstein 등은 이 관점을 유망한 방향으로 소개하며, Transformer의 positional encoding이 원형 격자 graph의 Laplacian eigenvector(고유벡터)와 관련되고, 더 일반적인 graph에서는 그 graph의 Laplacian eigenvector를 위치 정보로 쓸 수 있다고 쓴다 [@Bronstein2021].

> **핵심** GCN은 graph에서 정한 고정 계수로 이웃을 모은다. GAT는 이웃끼리만 attention을 해서 계수를 feature로 계산한다. mask 없는 self-attention은 complete graph 위의 GAT 같은 것이고, 빠진 구조 정보는 위치 정보가 채운다.

## 5. state space model: 연속에서 이산으로

> **주의** 이 절부터 §7까지 기호는 Gu·Dao의 Mamba 논문 §2를 따른다. $\mathbf{A}$·$\mathbf{B}$·$\mathbf{C}$는 SSM의 matrix이고, §1~§4의 adjacency $\mathbf{A}$와 상관없다. $\mathbf{B}$도 batch 크기 `B`가 아니다. 이 절의 식과 코드는 batch 축 없이 sequence 하나를 다룬다. $\mathbf{h}_t$는 SSM의 state이고, [5.3장](05-03-rnn.md)의 hidden state(은닉 상태) $\mathbf{h}_t$와 같은 자리에 놓인다. 코드에서는 matrix를 `A_mat`·`B_mat`·`C_mat`으로 쓴다.

### 5.1 RNN과 attention 사이

[5.3장 §6](05-03-rnn.md#6-rnn의-한계)에서 RNN은 time step $t$가 $t - 1$을 기다려야 해서 sequence 축으로 나란히 계산할 수 없었다. [5.5장 §7](05-05-attention.md#7-길이에-따른-계산량과-메모리)에서 attention은 나란히 계산되는 대신 score가 길이의 제곱으로 늘었다. state space model은 RNN처럼 크기가 정해진 state를 한 step씩 넘기면서도, 학습 때는 길이 축으로 한 번에 계산할 수 있는 구조다.

state space model이라는 말은 원래 latent state가 있는 recurrent 과정 전반을 뜻하는 넓은 말로, control theory의 Kalman filter, hidden Markov model 같은 여러 분야에서 쓰인다 [@Gu2023]. Mamba 논문은 이 말을 S4 계열의 structured SSM에만 쓰고, 이 장도 그렇게 쓴다 [@Gu2023].

### 5.2 연속 식과 discretization

structured SSM은 1차원 입력 $x(t)$를 크기 $N$인 latent state $\mathbf{h}(t)$를 거쳐 1차원 출력 $y(t)$로 보낸다 [@Gu2023]. 연속 시간의 식은 다음과 같다 [@Gu2023].

$$\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t), \qquad y(t) = \mathbf{C}\mathbf{h}(t)$$

$\mathbf{h}'(t)$는 state의 시간에 대한 derivative(도함수)이고, $\mathbf{A}$는 shape `(N, N)`인 state matrix, $\mathbf{B}$는 `(N, 1)`, $\mathbf{C}$는 `(1, N)`이다 [@Gu2023]. state는 입력이 들어오는 만큼($\mathbf{B}x$) 바뀌고, 입력이 없어도 $\mathbf{A}$를 따라 스스로 바뀐다. $\mathbf{A}$가 대각이고 대각선 값이 모두 음수면, 입력이 끊긴 뒤 state가 지수적으로 0에 다가간다.

token 열은 연속 함수가 아니라 이산 sequence이므로, 입력의 해상도를 나타내는 step 크기 $\Delta$로 discretization(이산화)해 $x_t = x(t\Delta)$처럼 다룬다 [@Gu2022]. Mamba 논문은 zero-order hold(ZOH) discretization을 쓴다 [@Gu2023]. ZOH는 길이 $\Delta$인 step 하나 동안 입력이 바뀌지 않고 그대로라고 보고, 그 구간에서 연속 식을 푼 결과를 이산 식의 계수로 쓴다. 입력이 없으면 state는 $\Delta$ 시간 동안 $\exp(\Delta\mathbf{A})$배가 되고, 그 값이 아래의 $\bar{\mathbf{A}}$다. 식은 다음과 같다 [@Gu2023].

$$\bar{\mathbf{A}} = \exp(\Delta\mathbf{A}), \qquad \bar{\mathbf{B}} = (\Delta\mathbf{A})^{-1}\big(\exp(\Delta\mathbf{A}) - \mathbf{I}\big)\cdot\Delta\mathbf{B}$$

$\exp$는 matrix exponential이고, $\mathbf{A}$가 대각이면 대각선 원소마다의 지수 함수다. discretization한 식은 다음과 같다 [@Gu2023].

$$\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1} + \bar{\mathbf{B}}x_t, \qquad y_t = \mathbf{C}\mathbf{h}_t$$

모델은 네 parameter $(\Delta, \mathbf{A}, \mathbf{B}, \mathbf{C})$로 정해지고, 계산 절차로만 보면 discretization은 forward pass 계산의 첫 단계다 [@Gu2023]. 곧 $\Delta$도 학습하는 parameter이고, forward마다 $(\Delta, \mathbf{A}, \mathbf{B})$에서 $(\bar{\mathbf{A}}, \bar{\mathbf{B}})$를 다시 계산한다. S4 논문은 같은 자리에 bilinear discretization을 쓴다 [@Gu2022]. 식이 다를 뿐 연속 parameter에서 이산 parameter를 만드는 단계라는 것은 같다.

### 5.3 손 계산: 숫자 하나짜리 SSM 세 step

[5.3장 §2.3](05-03-rnn.md#23-손-계산-숫자-하나짜리-rnn-세-step)과 같은 입력 $x_1 = 1$, $x_2 = 0$, $x_3 = 0$을 state 크기 $N = 1$인 SSM에 넣는다. $A = -1$, $B = C = 1$, $\Delta = 0.5$, $h_0 = 0$으로 둔다. ZOH로 $\bar{A} = e^{-0.5} = 0.6065$, $\bar{B} = (e^{-0.5} - 1)/(-1) = 1 - e^{-0.5} = 0.3935$다.

| $t$ | $x_t$ | $h_t = 0.6065\,h_{t-1} + 0.3935\,x_t$ | $y_t = h_t$ |
|---|---|---|---|
| 1 | 1 | $0.6065 \cdot 0 + 0.3935 \cdot 1 = 0.3935$ | 0.3935 |
| 2 | 0 | $0.6065 \cdot 0.3935 \approx 0.2387$ | 0.2387 |
| 3 | 0 | $0.6065 \cdot 0.2387 \approx 0.1447$ | 0.1447 |

표에는 넷째 자리까지 반올림한 값을 적었지만, 곱은 반올림하기 전 값으로 계산했다. 그래서 $t = 3$ 행은 표의 두 수를 곱한 0.14477이 아니라 0.1447이고, 아래 코드의 출력과 같다.

```python
import torch

A_mat, B_mat, C_mat = torch.tensor([[-1.0]]), torch.tensor([[1.0]]), torch.tensor([[1.0]])   # N = 1
delta = 0.5
dA = delta * A_mat
A_bar = torch.linalg.matrix_exp(dA)                                    # exp(ΔA)
B_bar = torch.linalg.solve(dA, A_bar - torch.eye(1)) @ (delta * B_mat)   # (ΔA)^{-1}(exp(ΔA) - I)ΔB
print(A_bar.item(), B_bar.item())
h = torch.zeros(1, 1)                                                  # h_0 = 0
for x_t in (1.0, 0.0, 0.0):                                            # 5.3장 §2.3과 같은 입력
    h = A_bar @ h + B_bar * x_t                                        # tanh가 없다
    print(round(h.item(), 4), round((C_mat @ h).item(), 4))
```

```text
0.6065306663513184 0.39346933364868164
0.3935 0.3935
0.2387 0.2387
0.1447 0.1447
```

matrix 식 그대로 계산한 $\bar{A}$·$\bar{B}$와 세 step의 state가 손 계산과 같다. 입력이 끊긴 뒤 state는 step마다 정확히 $\bar{A}$배가 되어, $h_3/h_1 = \bar{A}^2 = 0.3679$다. 5.3장의 RNN은 같은 입력에서 $h_2/h_1 = 0.3537/0.4621 = 0.765$, $h_3/h_2 = 0.2757/0.3537 = 0.779$로, 줄어드는 비율이 step마다 tanh를 거치며 조금씩 달랐다. 두 모델은 앞 state에 곱하는 weight가 달라서(RNN은 0.8, 이 SSM은 $\bar{A} = 0.6065$) 비율의 크기끼리는 비교하지 않는다. SSM은 state를 linear하게만 바꾸므로 흔적이 줄어드는 비율이 입력과 상관없이 $\bar{\mathbf{A}}$로 정해진다.

### 5.4 RNN 식과 나란히

[5.3장 §2.2](05-03-rnn.md#22-식)의 RNN 식과 SSM의 이산 식을 나란히 놓는다.

| 자리 | RNN(5.3장) | SSM의 이산 식 |
|---|---|---|
| state 갱신 | $\mathbf{h}_t = \tanh(\mathbf{W}_{ih}\mathbf{x}_t + \mathbf{b}_{ih} + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_{hh})$ | $\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1} + \bar{\mathbf{B}}x_t$ |
| 앞 state에 곱하는 것 | $\mathbf{W}_{hh}$ | $\bar{\mathbf{A}}$ |
| 입력에 곱하는 것 | $\mathbf{W}_{ih}$ | $\bar{\mathbf{B}}$ |
| nonlinearity | tanh | 없음 |
| 출력 | 다음 layer가 $\mathbf{h}_t$를 쓴다 | $y_t = \mathbf{C}\mathbf{h}_t$ |
| weight가 정해지는 방식 | 직접 학습한다 | $(\Delta, \mathbf{A}, \mathbf{B})$를 학습하고 discretization으로 만든다 |

S4 논문도 이산 SSM의 state 식은 recurrence라서 RNN처럼 계산할 수 있고, state를 transition matrix가 $\bar{\mathbf{A}}$인 hidden state로 볼 수 있다고 쓴다 [@Gu2022]. 가장 큰 차이는 tanh가 없다는 것이다. §6이 보이듯, 이 차이 때문에 recurrence를 펼쳐 한 번에 계산할 수 있다.

structured SSM은 계산을 빠르게 하려고 $\mathbf{A}$에 구조를 두고, 가장 흔한 구조는 대각이며 Mamba도 대각 $\mathbf{A}$를 써서 $\mathbf{A}$·$\mathbf{B}$·$\mathbf{C}$를 각각 숫자 $N$개로 나타낸다 [@Gu2023]. 입력이 channel(채널) $D$개면 SSM을 channel마다 따로 적용하므로 입력 하나의 state는 $DN$차원이고, sequence 전체를 계산하는 데 batch 크기·길이·$D$·$N$의 곱에 비례하는 시간과 메모리가 든다 [@Gu2023]. Mamba 논문은 길이를 $L$로 쓰는데, 이 장은 5부의 표기대로 $T$로 쓴다.

이 기본 SSM은 그대로 쓰면 실제 성능이 매우 나쁘다 [@Gu2022]. S4 논문의 직관적 설명은, linear 1차 미분 방정식의 해가 지수 함수라 gradient(기울기)가 길이에 따라 지수적으로 커지거나 작아질 수 있다는 것이다 [@Gu2022]. [5.3장 §4.2](05-03-rnn.md#42-같은-matrix를-거듭-곱한다)에서 같은 $\mathbf{W}_{hh}$를 거듭 곱해 gradient가 줄거나 커진 것과 같은 모양이다. HiPPO는 SSM에 넣으면 state가 입력의 이력을 기억하게 하는 $\mathbf{A}$의 한 부류를 정한다 [@Gu2022]. S4 논문은 선행 연구 LSSL에서 $\mathbf{A}$를 random matrix에서 HiPPO matrix로 바꾸자 sequential MNIST 성능이 60%에서 98%로 올랐다고 인용한다 [@Gu2022]. sequential MNIST는 MNIST 이미지를 픽셀 하나씩의 1차원 sequence로 넣어 class를 맞히는 task(과제)다 [@Gu2022]. HiPPO matrix의 식과 유도는 이 장에서 다루지 않는다.

## 6. 같은 모델의 두 계산: recurrence와 convolution

### 6.1 recurrence를 펼친다

초기 state를 0으로 두고 이산 식을 펼치면 출력은 다음과 같다 [@Gu2022].

$$y_t = \mathbf{C}\bar{\mathbf{A}}^t\bar{\mathbf{B}}x_0 + \mathbf{C}\bar{\mathbf{A}}^{t-1}\bar{\mathbf{B}}x_1 + \cdots + \mathbf{C}\bar{\mathbf{B}}x_t$$

이 식에서는 첫 입력을 $x_0$으로 센다. $x_s$에 곱하는 계수 $\mathbf{C}\bar{\mathbf{A}}^{t-s}\bar{\mathbf{B}}$는 두 위치의 간격 $t - s$에만 달려 있다. 그래서 간격마다의 계수를 모은 SSM kernel $\bar{\mathbf{K}}$ 하나로 출력 전체를 convolution으로 쓸 수 있다 [@Gu2023].

$$\bar{\mathbf{K}} = \big(\mathbf{C}\bar{\mathbf{B}},\ \mathbf{C}\bar{\mathbf{A}}\bar{\mathbf{B}},\ \dots,\ \mathbf{C}\bar{\mathbf{A}}^{T-1}\bar{\mathbf{B}}\big), \qquad \mathbf{y} = \mathbf{x} * \bar{\mathbf{K}}$$

$\bar{\mathbf{K}}$의 원소 $k$는 간격이 $k$인 입력에 곱하는 scalar(스칼라)이고, $*$는 kernel을 입력 위로 옮기며 곱해 더하는 convolution이다. 이렇게 펼칠 수 있는 것은 $(\Delta, \mathbf{A}, \mathbf{B}, \mathbf{C})$와 그것으로 만든 $(\bar{\mathbf{A}}, \bar{\mathbf{B}})$가 모든 time step에서 같기 때문이고, 이 성질을 linear time invariance(LTI, 선형 시불변)라 한다 [@Gu2023]. tanh가 있으면 $\mathbf{h}_t$를 앞 입력들의 합으로 떼어 쓸 수 없어 이 펼침이 안 된다. 이산 parameter를 만든 뒤 모델은 linear recurrence와 global convolution 두 방식으로 계산할 수 있다 [@Gu2023].

```mermaid
flowchart TD
    P["연속 parameter (Δ, A, B, C)"] --> Z["discretization(ZOH): Ā, B̄"]
    Z --> R["recurrence: h_t = Ā h_(t-1) + B̄ x_t"]
    Z --> K["kernel K̄ = (CB̄, CĀB̄, …)"]
    R --> RO["한 step씩, state 하나만 들고 간다"]
    K --> KO["convolution y = x * K̄, FFT로 한 번에"]
    RO --> Y["같은 출력 y"]
    KO --> Y
```

그림: LTI SSM의 두 계산 경로. discretization까지는 같고, 그 뒤 recurrence로 한 step씩 돌 수도, kernel을 만들어 convolution 한 번으로 계산할 수도 있다.

### 6.2 세 계산이 같은지 확인

대각 $\mathbf{A}$, $N = 4$, $\Delta = 0.1$, 길이 $T = 32$인 SSM으로 세 계산을 비교한다. (1)은 한 step씩 도는 recurrence, (2)는 kernel을 만들어 직접 계산한 convolution, (3)은 FFT로 계산한 convolution이다. (2)에서 `F.conv1d`는 [5.1장 §2.1](05-01-cnn.md#21-정의와-손-계산)에서 본 대로 kernel을 뒤집지 않는 cross-correlation(교차 상관)을 계산하므로, kernel을 뒤집어 넣는다. 왼쪽에 0을 $T - 1$개 붙이는 것은 $y_t$가 $x_t$와 그 앞 입력만 보게 하려는 것이다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, N, delta = 32, 4, 0.1
A_mat = torch.diag(-torch.arange(1, N + 1.0))              # (N, N)
B_mat, C_mat, x = torch.randn(N, 1), torch.randn(1, N), torch.randn(T)
A_bar = torch.linalg.matrix_exp(delta * A_mat)             # ZOH
B_bar = torch.linalg.solve(delta * A_mat, A_bar - torch.eye(N)) @ (delta * B_mat)
h, y_rec = torch.zeros(N, 1), []
for t in range(T):                                         # (1) recurrence: 한 step씩
    h = A_bar @ h + B_bar * x[t]
    y_rec.append((C_mat @ h).item())
y_rec = torch.tensor(y_rec)
K = torch.stack([(C_mat @ torch.linalg.matrix_power(A_bar, k) @ B_bar)[0, 0] for k in range(T)])
y_conv = F.conv1d(F.pad(x, (T - 1, 0))[None, None], K.flip(0)[None, None])[0, 0]    # (2)
y_fft = torch.fft.irfft(torch.fft.rfft(x, n=2 * T) * torch.fft.rfft(K, n=2 * T), n=2 * T)[:T]   # (3)
print(K[:4])
print((y_conv - y_rec).abs().max().item(), (y_fft - y_rec).abs().max().item())
```

```text
tensor([-0.1585, -0.1434, -0.1293, -0.1164])
7.450580596923828e-08 5.960464477539063e-08
```

kernel의 앞 네 값은 $\mathbf{C}\bar{\mathbf{B}}$부터 $\mathbf{C}\bar{\mathbf{A}}^3\bar{\mathbf{B}}$까지로, 간격이 멀수록 절댓값이 줄어 0에 가까워진다. recurrence와 직접 convolution의 최대 차이는 $7.5 \times 10^{-8}$, FFT convolution과는 $6.0 \times 10^{-8}$이다. [`ssm_check.py`](../code/part05/05-09-other-architectures/README.md)로 seed 0~4와 $T = 32$, 1024에서 재면 세 계산의 최대 차이는 $4.8 \times 10^{-7}$을 넘지 않았다. 실행 전에 세운 가설 H5의 앞부분은 「세 계산의 최대 차이가 $10^{-4}$ 이하」였다. 결과는 그대로였다.

### 6.3 FFT convolution과 zero-padding

(3)이 왜 convolution과 같은지부터 본다. Fourier transform(푸리에 변환)은 신호를 주파수(진동의 빠르기)마다의 진동 성분을 더한 것으로 나타내는 변환이다 [@Bronstein2021]. 두 신호의 convolution은 Fourier transform을 거치면 두 변환의 주파수마다의 곱이 되고, 이것을 convolution theorem(합성곱 정리)이라 한다 [@Bronstein2021]. 그래서 두 신호를 변환해 곱한 뒤 역변환하면 convolution이 나온다. FFT는 길이 $T$인 이산 Fourier transform을 $O(T \log T)$ 연산에 계산하는 알고리즘이다 [@Gu2022].

SSM의 출력은 circular convolution(원형 합성곱, 아래에서 본다)이 아닌 보통의 convolution 하나이고, $\bar{\mathbf{K}}$를 알면 FFT로 아주 효율적으로 계산할 수 있다 [@Gu2022]. Mamba 논문의 비교에 쓴 PyTorch 표준 구현도 입력과 filter를 FFT하고 주파수 영역에서 곱한 뒤 inverse FFT한다 [@Gu2023]. 직접 계산하면 출력 $T$개마다 최대 $T$개를 곱해 더하므로 $T^2$에 비례한다.

PyTorch의 `torch.fft.rfft`는 실수 입력의 1차원 Fourier transform을 계산하고, 실수 신호의 FFT는 대칭이라 양의 주파수 쪽만 출력한다 [@PyTorch2026r]. `torch.fft.irfft`는 그 역변환이고 출력이 실수다 [@PyTorch2026r]. `rfft`의 `n`을 주면 입력을 그 길이로 zero-padding하거나 잘라 낸 뒤 FFT를 계산한다 [@PyTorch2026r]. `irfft`의 `n`은 출력 신호 길이이고, 기본값으로는 홀수 길이 신호가 그대로 돌아오지 않으므로 늘 넘기라고 권한다 [@PyTorch2026r]. 기본 normalization(`norm="backward"`)에서는 `irfft`가 $1/n$로 normalize해 정확한 역변환이 된다 [@PyTorch2026r].

다만 주파수 영역에서 곱해 얻는 FFT convolution은 circular convolution이다. 신호의 끝이 처음과 이어진 것처럼 계산되어, 뒤쪽 입력이 앞쪽 출력에 섞여 든다. 그래서 위 코드는 `n=2 * T`로 길이를 두 배로 늘려 뒤에 0을 채웠다. 같은 계산을 `n=T`로, 곧 zero-padding 없이 하면 recurrence와의 최대 차이가 seed와 길이에 따라 0.0125~0.245로 커졌다. 이것도 실행 전에 「$10^{-2}$보다 크다」로 세운 H5의 뒷부분 그대로였다.

### 6.4 학습은 convolution으로, 생성은 recurrence로

흔히 학습은 입력 sequence 전체를 미리 보는 convolution 방식으로 나란히 계산하고, 입력을 한 step씩 받는 autoregressive inference(추론)는 recurrence 방식으로 한다 [@Gu2023]. S4 논문은 순차적인 recurrence는 현대 하드웨어에서 학습에 실용적이지 않다고 쓴다 [@Gu2022]. 학습 때는 정답 sequence 전체가 있으므로 kernel을 만들어 길이 축으로 한 번에 계산한다. 생성 때는 다음 입력이 앞 출력에 달려 있어 어차피 한 step씩 가야 하고, 그때는 크기 $N$인 state 하나만 들고 가면 된다. 같은 parameter로 두 경우에 다른 계산을 고를 수 있다는 것이 LTI SSM의 장점이다.

Mamba 논문은 계산량도 비교한다: recurrence는 batch·길이·channel·state 크기의 곱 $BTDN$에 비례하고 convolution은 $BTD\log T$에 비례하는데, 앞쪽의 상수가 작아서 길이가 길고 $N$이 크지 않으면 recurrence의 계산량이 더 적을 수 있다 [@Gu2023]. 여기서 $B$는 batch 크기이고 이 절의 $\mathbf{B}$와 다르다. 계산량이 적다는 것과 빠르다는 것은 다르다. §8.2에서 CPU의 시간을 잰다.

S4 논문은 $\bar{\mathbf{K}}$를 알면 FFT로 빠르지만 $\bar{\mathbf{K}}$를 계산하는 일 자체가 쉽지 않고, 그것이 S4의 기술적 기여라고 쓴다 [@Gu2022]. 이 장의 `ssm_check.py`와 `length_time.py`는 대각 $\mathbf{A}$라 $\bar{\mathbf{A}}^k$를 대각선 원소마다의 거듭제곱으로 바로 구했다.

## 7. selective SSM

### 7.1 고정 kernel의 한계

Mamba 논문은 그전의 structured SSM이 효율 때문에 모두 LTI였고, LTI 모델은 어떤 종류의 데이터를 다루는 데 근본적인 한계가 있다고 본다 [@Gu2023]. Copying task는 recurrent 모델의 기억력을 시험하려고 만든 합성 task로, 표준판은 입력 token과 그것을 다시 내야 하는 출력 사이의 간격이 일정하다 [@Gu2023]. Mamba 논문이 예로 든 Selective Copying task는 Copying task에서 기억할 token의 위치를 바꾼 것으로, 관련 있는 token은 기억하고 관련 없는 token은 걸러 내는 내용 인식을 요구한다 [@Gu2023]. global convolution은 시간만 알면 되는 Copying은 풀지만 Selective Copying은 어려워하는데, 입력과 출력 사이 간격이 예제마다 달라 고정 convolution kernel로 나타낼 수 없기 때문이다 [@Gu2023]. §6.1에서 본 대로 LTI SSM에서 $x_s$가 $y_t$에 들어가는 비중은 간격 $t - s$로만 정해진다. 그 token이 무엇인지는 비중을 바꾸지 못한다.

### 7.2 Δ·B·C를 입력에 따라 바꾼다

selection mechanism은 $\Delta$·$\mathbf{B}$·$\mathbf{C}$를 입력의 함수로 만든다: 이 parameter들이 길이 축을 갖게 되어 모델이 time-invariant에서 time-varying으로 바뀐다 [@Gu2023]. Mamba는 $\mathbf{B}_t$와 $\mathbf{C}_t$를 입력에 fully connected layer(완전 연결 층)를 걸어 만들고, $\Delta_t$는 fully connected layer의 출력에 softplus를 씌워 만든다 [@Gu2023]. softplus는 $\mathrm{softplus}(z) = \log(1 + e^z)$로 늘 양수를 내므로, step 크기인 $\Delta_t$가 언제나 양수가 된다. 그러면 지금 token에 따라 정보를 sequence 축으로 골라서 넘기거나 잊을 수 있다 [@Gu2023]. 대신 time-varying이 되면 §6의 convolution과의 동등성을 잃는다 [@Gu2023]. 그래서 원 논문의 Algorithm 2(S6)는 recurrence, 곧 scan으로만 계산한다 [@Gu2023]. scan은 sequence를 앞에서부터 한 step씩 훑으며 state를 갱신하는 계산이다.

channel 하나, $N = 4$, 길이 $T = 6$인 selective SSM을 반복문 scan으로 계산한다. 같은 출력을 $\mathbf{y} = \mathbf{M}\mathbf{x}$로 쓸 때의 계수 $M_{ts} = \mathbf{C}_t\big(\prod_{r=s+1}^{t}\bar{\mathbf{A}}_r\big)\bar{\mathbf{B}}_s$도 만든다. LTI라면 $M_{ts}$는 간격 $t - s$에만 달려 있어 같은 대각선의 값이 모두 같다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
T, N = 6, 4
a = -torch.arange(1, N + 1.0)                              # 대각 A_mat의 대각선 (N,)
x, w_B, w_C, w_d = torch.randn(T), torch.randn(N), torch.randn(N), torch.randn(())
delta = F.softplus(w_d * x)                                # Δ_t: 입력마다 다르다 (T,)
B_t, C_t = w_B * x[:, None], w_C * x[:, None]              # B_t, C_t: (T, N)
A_bar = torch.exp(delta[:, None] * a)                      # Ā_t (T, N)
B_bar = (A_bar - 1) / a * B_t                              # ZOH, 원소마다
h, ys, M = torch.zeros(N), [], torch.zeros(T, T)
for t in range(T):                                         # scan: 한 step씩
    h = A_bar[t] * h + B_bar[t] * x[t]
    ys.append((C_t[t] * h).sum())
for t in range(T):                                         # y = M x로 쓴 계수 M_ts
    for s in range(t + 1):
        M[t, s] = (C_t[t] * A_bar[s + 1:t + 1].prod(dim=0) * B_bar[s]).sum()
print((M @ x - torch.stack(ys)).abs().max().item())
print(M.diagonal(-1))                                      # 간격 1인 계수 C_t Ā_t B̄_{t-1}
```

```text
7.450580596923828e-08
tensor([ 0.0035, -0.0075,  0.0918,  0.0098, -0.0455])
```

$\mathbf{A}$가 대각이면 ZOH의 $\bar{\mathbf{B}}$는 원소마다 $(\bar{a} - 1)/a \cdot b$라, 코드에서 `(A_bar - 1) / a * B_t`로 썼다. scan의 출력과 $\mathbf{M}\mathbf{x}$는 $7.5 \times 10^{-8}$ 차이로 같다. 그런데 간격이 1인 계수 다섯 개는 0.0035, −0.0075, 0.0918, 0.0098, −0.0455로 모두 다르다. `ssm_check.py`에서 같은 계산을 $\Delta$·$\mathbf{B}$·$\mathbf{C}$를 고정한 LTI로 바꾸면 이 대각선 값의 최대와 최소의 차가 seed 0~4 모두 0.0이었다. selective에서는 같은 차가 0.0529~0.4737이었다. 실행 전에 세운 가설 H6(「selective의 차는 $10^{-3}$보다 크고, LTI는 $10^{-6}$ 이하」)이 다섯 seed 모두에서 성립했다. $\mathbf{M}$은 입력 $\mathbf{x}$에서 계산되었으므로, 입력이 바뀌면 계수도 바뀐다. 모든 입력에 같은 kernel 하나를 쓰는 convolution으로는 이 계산을 쓸 수 없다.

### 7.3 Δ는 무엇을 고르나

$\Delta$가 크면 state를 다시 정하고 지금 입력에 집중하며, $\Delta$가 작으면 state를 유지하고 지금 입력을 무시한다 [@Gu2023]. ZOH 식으로 보면, $a < 0$일 때 $\Delta$가 크면 $\bar{a} = e^{\Delta a}$가 0에 가까워져 앞 state가 거의 지워지고, $\Delta$가 0에 가까우면 $\bar{a}$가 1에 가깝고 $\bar{b}$가 0에 가까워져 state가 그대로 넘어간다. 저자들은 $\mathbf{A}$가 $\bar{\mathbf{A}} = \exp(\Delta\mathbf{A})$로 $\Delta$를 거쳐서만 모델에 영향을 주므로 $\Delta$의 선택성만으로 $(\bar{\mathbf{A}}, \bar{\mathbf{B}})$가 선택적이 된다고 쓴다 [@Gu2023]. $\mathbf{A}$까지 선택적으로 만들어도 성능이 비슷할 것이라는 것은 저자들의 가설이다 [@Gu2023]. $\mathbf{B}$와 $\mathbf{C}$를 선택적으로 만들면 입력 $x_t$를 state에 들일지, state를 출력 $y_t$로 낼지를 더 세밀하게 조절할 수 있다 [@Gu2023].

Mamba 논문의 Theorem 1은 RNN의 gate(게이트)가 selection의 한 경우라고 보인다: $N = 1$, $\mathbf{A} = -1$, $\mathbf{B} = 1$이고 $\Delta_t$를 fully connected layer와 softplus로 만들면 selective SSM의 recurrence가 $g_t = \sigma(\mathrm{Linear}(x_t))$, $h_t = (1 - g_t)h_{t-1} + g_t x_t$가 된다 [@Gu2023]. 여기서 $\sigma$는 sigmoid(시그모이드) $\sigma(z) = 1/(1 + e^{-z})$다. 원 논문 부록의 증명은 §5.2의 ZOH 식에 값을 넣는 것이다: $N = 1$, $A = -1$, $B = 1$이면 $\bar{a}_t = e^{-\Delta_t}$, $\bar{b}_t = 1 - e^{-\Delta_t}$이고, $z_t = \mathrm{Linear}(x_t)$, $\Delta_t = \mathrm{softplus}(z_t)$이면 $e^{-\Delta_t} = 1/(1 + e^{z_t}) = 1 - \sigma(z_t)$라 $\bar{b}_t = \sigma(z_t) = g_t$, $\bar{a}_t = 1 - g_t$가 된다 [@Gu2023]. [5.3장 §5.5](05-03-rnn.md#55-gru)의 gated recurrent unit(GRU, 게이트 순환 유닛)이 gate로 앞 hidden state와 새 후보를 섞는 것과 같은 모양이다. selective SSM은 gate가 있는 RNN처럼 무엇을 남길지를 입력으로 정하되, 그 recurrence가 state에 대해서는 여전히 linear하다.

### 7.4 출처로만 다루는 것: 빠른 scan과 Mamba

recurrence 방식은 state $\mathbf{h}$를 batch·길이·channel·$N$ 크기로, 곧 입력보다 $N$배 크게 만들어야 한다 [@Gu2023]. Mamba 논문은 이 효율 문제를 kernel fusion·parallel scan·recomputation 세 기법으로 다루고, state를 graphics processing unit(GPU, 그래픽 처리 장치)의 빠른 메모리 계층에서만 만든다 [@Gu2023]. 이 장의 반복문 scan은 그 계산이 무엇을 하는지만 보이고, 빠르게 하는 방법은 보이지 않는다. Mamba는 selective SSM을 attention도 MLP block도 없는 단순한 구조에 넣은 모델이다 [@Gu2023]. Dao·Gu는 SSM 전체를 §7.2의 $\mathbf{y} = \mathbf{M}\mathbf{x}$처럼 matrix 곱 하나로 쓰고, 그 $\mathbf{M}$이 semiseparable matrix라는 matrix의 한 부류에 속한다는 것을 보였다 [@Dao2024]. 이 관점에서 두 저자는 SSM과 attention 변형이 structured semiseparable matrix의 여러 분해로 밀접하게 이어진다는 이론 틀인 state space duality(SSD)를 세웠다 [@Dao2024]. 그 틀로 설계한 Mamba-2의 핵심 layer는 Mamba의 selective SSM을 다듬은 것으로, 저자들은 2~8배 빠르고 language modeling에서 Transformer와 계속 경쟁력이 있다고 쓴다 [@Dao2024].

> **핵심** LTI SSM은 parameter가 모든 time step에서 같아서 recurrence와 convolution 두 방식으로 계산할 수 있다. selective SSM은 $\Delta$·$\mathbf{B}$·$\mathbf{C}$를 입력에 따라 바꿔 내용으로 고르는 대신 고정 kernel을 잃고, scan으로 계산한다.

## 8. RNN·Transformer·SSM 비교

### 8.1 설계 선택의 비교표

경량 모델의 sequence 블록을 고를 때 묻게 되는 다섯 가지로 비교한다.

| 물음 | RNN(5.3장) | self-attention(5.5장) | LTI SSM(§6) | selective SSM(§7) |
|---|---|---|---|---|
| 한 step의 계산 | tanh를 지나는 state 갱신 | state 없이 모든 위치를 score로 섞는다 | $\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1} + \bar{\mathbf{B}}x_t$, 고정 parameter | 같은 식, $\bar{\mathbf{A}}_t$·$\bar{\mathbf{B}}_t$·$\mathbf{C}_t$가 입력에 따라 바뀐다 |
| 학습 때 길이 축으로 나란히 | 안 된다 | 된다 | 된다: convolution으로 | 고정 convolution이 없다. GPU에서 parallel scan |
| 길이 $T$에 대한 학습 계산량 | $T$에 비례 | $T^2$에 비례 | FFT로 $T \log T$에 비례 | $T$에 비례 |
| 생성 때 token 하나 | hidden state 하나를 갱신, $T$와 상관없다 | 앞 위치 전부의 key·value(값)를 본다, $T$에 비례 | state 하나를 갱신, $T$와 상관없다 | state 하나를 갱신, $T$와 상관없다 |
| 먼 위치의 정보를 고르는 법 | 고정 크기 hidden state에 압축 | 모든 위치를 score로 직접 고른다, 압축하지 않는다 | 간격으로만 정해진 kernel, 내용과 상관없다 | 입력에 따라 state에 들일지·남길지를 고른다 |

RNN과 self-attention 열의 계산량은 [5.5장 §7.1](05-05-attention.md#71-곱셈-수)에서 센 것이다. 그 절에서 attention의 score와 가중합은 $2T^2D$로 길이의 제곱에 비례했다. decoder-only Transformer의 attention은 학습 때 길이에 대해 이차로 늘고, autoregressive 생성 때는 길이에 비례하는 크기의 cache가 필요하다 [@Dao2024]. 생성 때 앞 위치의 key·value를 저장해 두고 다시 쓰는 KV cache는 [7.2장 §4](../part07-language-models/07-02-llm-generation.md#4-kv-cache)에서 본다. Mamba 논문은 이것을 sequence 모델링을 context 압축으로 보는 관점에서 정리한다: attention은 context를 압축하지 않아서 효과적이지만 비효율적이고, 생성 때 context 전체를 저장해야 한다 [@Gu2023]. recurrent 모델은 state 크기가 유한해 생성의 한 step이 상수 시간이고 학습이 선형 시간이지만, 효과는 state가 context를 얼마나 잘 압축하느냐에 달려 있다 [@Gu2023].

channel $D = 64$, state $N = 16$인 layer 하나가 생성 때 들고 가는 SSM state는 $DN = 1{,}024$개 숫자다. 같은 폭 64의 attention layer가 앞 위치 4,096개의 key와 value를 모두 들고 가면 $2 \cdot 4096 \cdot 64 = 524{,}288$개로, 512배다. Mamba 논문도 생성 throughput(처리량)이 높은 까닭으로 KV cache가 없어 batch를 크게 쓸 수 있다는 점을 든다(§8.3) [@Gu2023]. 긴 문맥을 다루는 다른 방법들은 [7.5장 §7.2](../part07-language-models/07-05-modern-llm-architecture.md#72-구조로-다루는-방법들)에서 본다.

### 8.2 실험: CPU에서 잰 세 계산

§6과 §7의 계산량 비교가 실제 시간으로 어떻게 나타나는지 잰다. 길이 $T$를 두 배로 늘릴 때 시간이 몇 배가 되는지를 보고, 그 배율의 $\log_2$를 slope라 한다([5.5장 §7.3](05-05-attention.md#73-cpu에서-재기)). 시간이 $T$에 비례하면 slope가 1, $T^2$에 비례하면 2다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- sequence 하나(batch 축 없음), channel $D = 64$, state $N = 16$, 대각 $\mathbf{A}$, $\Delta = 0.01$, ZOH, float32, CPU, `torch.no_grad()`.
- 길이 $T \in \{256, 512, 1024, 2048, 4096\}$마다 같은 실행에서 세 계산을 잰다: (a) Python 반복문으로 state `(D, N)`을 한 step씩 갱신하는 recurrence, (b) kernel 계산까지 포함한 FFT convolution(`n = 2T`), (c) 크기 64인 query·key·value의 causal attention 핵심(score, mask, softmax, 가중합).
- 생성 한 step도 잰다: (d) recurrence 한 step, (e) query 하나와 앞 $T$개 key·value의 attention.
- [2.5장 §5.5](../part02-math-and-tools/02-05-pytorch-basics.md#55-시간-재기-warm-up과-동기화)대로 세 번 먼저 돌린 뒤(warm-up) 여러 번 재어 중앙값을 낸다. 같은 스크립트를 세 번 돌린다.

**가설(실행 전에 정함).** H7: $T = 2048$에서 4096으로 가는 구간에서 (c)의 slope가 (a)와 (b)의 slope보다 크다. H8: (d)의 $T = 4096$ 시간이 $T = 256$ 시간의 1.5배보다 작고, (e)는 1.5배보다 크다. 둘 다 세 번 모두에서 성립하는지 본다.

**결과.** [`length_time.py`](../code/part05/05-09-other-architectures/README.md)를 세 번 돌린 가운데 첫 실행의 표다.

| $T$ | (a) recurrence (ms) | (b) FFT conv (ms) | (c) attention (ms) | (d) 한 step (µs) | (e) 한 step (µs) |
|---|---|---|---|---|---|
| 256 | 0.906 | 0.408 | 0.128 | 3.5 | 5.8 |
| 512 | 1.862 | 0.772 | 0.221 | 3.5 | 7.2 |
| 1024 | 3.920 | 1.485 | 0.605 | 3.7 | 9.9 |
| 2048 | 7.602 | 2.988 | 2.180 | 3.5 | 15.8 |
| 4096 | 15.096 | 6.496 | 9.728 | 3.9 | 26.9 |

![길이에 따른 recurrence·FFT convolution·attention의 시간](../figures/05-09-length.svg)

그림: ①은 위 표의 (a)~(c)를 두 축 모두 log 눈금으로 그렸고, 회색 점선은 slope 1과 2인 비교용 선이다. ②는 생성 한 step의 시간 (d)·(e)다.

**판정.** 세 번 모두에서 2048 → 4096 구간의 slope는 (c) 2.14~2.18, (b) 1.12~1.36, (a) 0.99~1.08이라 H7이 성립했다. (d)의 시간 비는 1.01~1.11, (e)는 4.52~4.65라 H8도 세 번 모두 성립했다. recurrence와 FFT convolution의 출력은 모든 길이에서 최대 $1.9 \times 10^{-6}$ 차이로 같았다.

**읽는 법.** 시간은 기계와 그때의 부하에 따라 달라지므로 값보다 $T$가 두 배일 때의 배율과 그 $\log_2$인 slope로 읽는다. [5.5장 §7.3](05-05-attention.md#73-cpu에서-재기)의 attention 핵심은 $D = 512$, head 8개, mask 없이 잰 것이라, 그 표의 ms 값은 (c)와 비교하지 않고 slope만 비교한다. attention의 slope는 짧은 구간(256 → 512)에서 0.79~0.84였다가 긴 구간에서 2에 가까워졌다. 짧을 때는 길이와 상관없는 고정 비용이 시간의 대부분이고, 길어지면 $T^2$에 비례하는 score 계산이 시간을 정한다. 이 기계에서 attention은 $T = 2048$까지는 셋 가운데 가장 빨랐고, $T = 4096$에서 처음으로 FFT convolution보다 1.29~1.50배 느려졌다. recurrence는 slope가 1 근처로 가장 곧았지만 $T = 4096$의 시간은 FFT convolution의 2.1~2.4배였다. Python 반복문이 step마다 작은 연산을 따로 부르기 때문이다. 이 범위들도 실행 때마다 흔들린다. 같은 기계에서 다른 때에 세 번을 더 돌리면 2048 → 4096 구간의 attention slope는 1.90~2.33, (e)의 시간 비는 3.73~3.97로 위 범위 밖에도 나왔지만, H7·H8은 세 번 모두 성립했다. 계산량의 차수는 길이가 늘 때 시간이 어떻게 느는지를 말해 줄 뿐, 어느 길이에서 어느 쪽이 빠른지는 구현과 하드웨어를 재어 봐야 안다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32다.

### 8.3 논문이 보고한 결과와 그 조건

성능은 원 논문이 잰 조건 안에서만 읽는다. 아래 결과는 데이터·크기·하드웨어가 서로 달라 나란히 비교하지 않는다.

| 결과 | 측정 조건 | 출처 |
|---|---|---|
| Mamba-3B가 같은 크기 Transformer보다 낫고 두 배 크기 Transformer와 비슷하다(pre-training(사전학습)과 downstream 평가) | Pile로 pre-training, zero-shot downstream 평가 | [@Gu2023] |
| 강한 Transformer recipe(Transformer++)의 성능에 맞먹은 첫 attention-free 모델이고, sequence가 길수록 특히 그렇다 | 약 125M~1.3B parameter, Pile, Chinchilla protocol의 scaling law 실험 | [@Gu2023] |
| 생성 throughput이 비슷한 크기 Transformer의 4~5배다. KV cache가 없어 batch를 훨씬 크게 쓸 수 있어서다 | prompt(프롬프트) 2048·생성 128 token, batch 1~128, Mamba 1.4B와 학습하지 않은 6.9B 대 Transformer 1.3B·6.7B, A100 80GB PCIe | [@Gu2023] |
| scan이 길이 2K를 넘으면 FlashAttention-2보다 빠르고, PyTorch 표준 scan 구현보다 최대 20~40배 빠르다 | scan 연산만, $N = 16$, $D = 1024$, batch 1, bfloat16, A100 80GB PCIe | [@Gu2023] |
| induction heads task에서 학습 길이의 4000배인 약 100만 길이까지 완벽히 일반화했고, 다른 방법은 2배를 넘지 못했다 | 2층 모델, 학습 길이 256, vocabulary(어휘) 16. attention 모델은 메모리 한계로 길이 16384까지만 시험 | [@Gu2023] |
| S4가 Long Range Arena의 Path-X task를 푼 첫 모델로 accuracy 88% | Path-X, 길이 16384 | [@Gu2022] |

조건 칸의 말 몇 가지를 푼다. Chinchilla protocol은 학습 token 수를 모델 크기에 비례해 늘리라는 Chinchilla scaling law에 맞춰 모델마다 학습 step과 token 수를 대략 정하는 방식이다 [@Gu2023]. scaling law는 12.5장에서 본다. FlashAttention은 [5.5장 §7.4](05-05-attention.md#74-t2를-피하는-길)에서 보았고, FlashAttention-2는 Mamba 논문의 저자들이 아는 가장 빠른 attention 구현이라 비교에 쓴 것이다 [@Gu2023]. induction heads task는 sequence 앞쪽에서 본 token 쌍(예: 「Harry Potter」)을 기억했다가 앞 token이 다시 나오면 뒤 token을 내야 하는 task다 [@Gu2023]. Long Range Arena는 긴 거리의 의존성을 다루는 능력을 재는 task 모음이고, 그 가운데 Path-X는 그림 속 두 표시가 경로로 이어져 있는지 가리는 task다 [@Gu2022].

Mamba 논문의 저자들은 실험이 강한 공개 대형 모델보다 작은 크기에 한정되어, 더 큰 크기에서도 Mamba가 유리한지는 아직 평가해야 한다고 쓴다 [@Gu2023]. 또 selection mechanism은 text·DNA 같은 이산 modality(모달리티)의 약점을 풀지만, LTI SSM이 잘하는 오디오 같은 연속 신호에서는 성능을 해칠 수 있다고 쓴다 [@Gu2023]. 그래서 이 표에서 「어느 구조가 언제나 낫다」는 결론은 나오지 않는다. 경량 모델을 설계할 때는 데이터의 길이, 생성이 필요한지, 쓸 하드웨어와 구현이 있는지를 §8.1의 물음에 대입해 고른다.

### 8.4 PyTorch로 보인 범위와 출처로만 다룬 범위

이 장에서 코드로 직접 확인한 것과 원 논문의 서술로만 다룬 것을 나눈다.

| 주제 | PyTorch로 보였다 | 출처로만 다뤘다 |
|---|---|---|
| graph 표현과 순서 | edge list → dense adjacency, $\mathbf{P}\mathbf{A}\mathbf{P}^\top$, message passing의 permutation equivariance(§1·§2) | sparse 연산과 graph 라이브러리 |
| GCN | $\hat{\mathbf{A}}$ 손 계산, 2 hop 범위, SBM에서 MLP와 비교(§3.1·§3.2) | spectral filter에서의 유도, Cora 같은 benchmark(벤치마크) 수치 |
| depth | 학습 전 GCN·대조 MLP·$\hat{\mathbf{A}}^\ell\mathbf{X}$의 cosine(§3.3) | Li 등의 Theorem 1 증명, 학습한 깊은 GCN의 결과 |
| attention과 graph | adjacency mask를 건 GAT 점수(§4.1) | multi-head GAT 학습, Laplacian eigenvector 위치 정보, 큰 graph의 이웃 sampling(GraphSAGE) |
| LTI SSM | ZOH 손 계산, recurrence·직접 convolution·FFT convolution이 같다는 것, zero-padding(§5·§6) | HiPPO와 구조화한 $\mathbf{A}$의 유도, $\bar{\mathbf{K}}$를 빠르게 계산하는 S4의 방법 |
| selective SSM | 반복문 scan, 입력마다 다른 계수 $\mathbf{M}$(§7.2) | hardware-aware parallel scan과 GPU kernel, Mamba block, Mamba-2(SSD) |
| 비교 | CPU에서 세 계산과 생성 한 step의 시간(§8.2) | language modeling·Long Range Arena 수치(§8.3) |

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 이 장의 graph와 [2.2장](../part02-math-and-tools/02-02-derivatives-gradients.md)의 computational graph(계산 그래프) | 둘 다 node와 연결로 그린다. computational graph는 계산의 순서를 나타내는 그림이고, 이 장의 graph는 모델에 넣는 데이터다 |
| GCN의 convolution과 5.1장의 convolution | 이름만 같다. 무엇이 다른지는 [§3.1](#31-식-normalize한-adjacency를-곱한다) 끝의 주의 상자에 있다 |
| graph의 attention과 Transformer의 attention | softmax로 normalize한 가중합으로 모으는 것은 같고, 점수는 GAT가 $\mathbf{a}^\top[\mathbf{W}\mathbf{h}_i \,\|\, \mathbf{W}\mathbf{h}_j]$의 LeakyReLU, self-attention이 scaled dot product다. GAT는 adjacency로 이웃만 남기고, self-attention은 모든 위치를 보며 순서는 위치 정보로 준다 |
| SSM의 state와 RNN의 hidden state | 둘 다 time step마다 넘기는 고정 크기 vector다. SSM은 tanh 없이 linear하게 갱신하고 그 weight를 $(\Delta, \mathbf{A}, \mathbf{B})$에서 discretization으로 만든다 |
| deep learning(딥러닝)의 SSM과 control theory의 state space model | 넓게는 같은 말이다. 이 장의 SSM은 그 가운데 S4 계열의 structured SSM이다 |
| Mamba와 selective SSM | selective SSM은 $\Delta$·$\mathbf{B}$·$\mathbf{C}$를 입력에 따라 바꾸는 방법이고, Mamba는 그것을 attention·MLP block 없는 구조에 넣은 모델이다 |
| SSM의 kernel $\bar{\mathbf{K}}$, 5.1장의 kernel, GPU kernel | $\bar{\mathbf{K}}$는 학습하는 값이 아니라 $(\bar{\mathbf{A}}, \bar{\mathbf{B}}, \mathbf{C})$에서 계산하고, 길이가 sequence 전체 $T$다. §7.4의 kernel fusion과 §8.4의 GPU kernel에서 kernel은 GPU에서 한 번에 실행되는 함수를 말한다 |
| §1~§4의 $\mathbf{A}$와 §5~§7의 $\mathbf{A}$ | 앞은 graph의 adjacency `(n, n)`, 뒤는 SSM의 state matrix `(N, N)`이다 |
| over-smoothing과 학습 전 깊은 network의 정렬 | 이 장의 측정에서는 $\hat{\mathbf{A}}$가 없는 깊은 MLP도 node 표현의 방향이 비슷해졌다. $\hat{\mathbf{A}}$의 효과는 weight 없이 $\hat{\mathbf{A}}$만 곱한 경우나 class 쌍의 비교로 본다 |

## 정리

- graph는 node와 edge로 된 데이터이고 node에 순서가 없다. node feature는 `(n, F)`, 연결은 adjacency `(n, n)`이고, 순서를 바꾸면 $\mathbf{P}\mathbf{X}$와 $\mathbf{P}\mathbf{A}\mathbf{P}^\top$가 된다.
- GNN layer는 이웃 message를 순서와 상관없는 연산으로 모아 node 상태를 갱신하므로 permutation equivariance를 가진다. GCN은 $\mathbf{H}' = \phi(\hat{\mathbf{A}}\mathbf{H}\mathbf{W}^\top)$이고, layer $k$개면 $k$ hop까지 본다.
- 같은 class끼리 잘 이어진 SBM graph에서 2층 GCN은 다섯 seed 모두 MLP보다 test accuracy가 높았다. $\hat{\mathbf{A}}$를 거듭 곱하면 connected component 안에서 class가 다른 node 쌍까지 한 방향으로 모이는 over-smoothing이 생겼다.
- GAT는 adjacency를 mask로 쓴 attention이고, mask 없는 self-attention은 complete graph 위의 GNN이다.
- SSM은 $\mathbf{h}_t = \bar{\mathbf{A}}\mathbf{h}_{t-1} + \bar{\mathbf{B}}x_t$인 linear recurrence이고, LTI면 kernel $\bar{\mathbf{K}}$의 convolution으로도 계산된다. 학습은 convolution으로, 생성은 state 하나로 한다.
- selective SSM은 $\Delta$·$\mathbf{B}$·$\mathbf{C}$를 입력으로 정해 내용으로 고르는 대신 고정 kernel을 잃고 scan으로 계산한다.
- sequence 블록을 고를 때는 학습 때 나란히 계산되는지, 길이에 따른 계산량, 생성 때 들고 가는 상태, 먼 정보를 고르는 방식을 비교하고, 성능은 원 논문의 조건 안에서만 읽는다.

## 확인 문제

1. node 순서를 바꾼 $\mathbf{P}\mathbf{X}$와 $\mathbf{P}\mathbf{A}\mathbf{P}^\top$를 2층 GCN에 넣으면 출력은 원래 출력과 어떤 관계인가? graph 전체의 답을 내려면 마지막에 무엇을 해야 하나?
2. 2층 GCN에서 node 하나의 출력은 graph의 어느 범위에 달려 있나? §1의 graph에서 node 0의 출력을 바꾸지 못하는 node는 무엇인가?
3. LTI SSM을 convolution으로 계산할 수 있는 까닭은 무엇인가? selective SSM은 왜 그렇게 할 수 없나?
4. 생성 때 token 하나를 만드는 계산이 앞 위치의 수와 상관없는 구조는 이 장의 비교표에서 어느 것인가? self-attention은 무엇이 길이에 따라 늘어나나?

<details>
<summary>답</summary>

1. 출력은 원래 출력의 행 순서를 같은 $\mathbf{P}$로 바꾼 것이다(permutation equivariance). $\hat{\mathbf{A}}$도 $\mathbf{P}\hat{\mathbf{A}}\mathbf{P}^\top$로 바뀌고 weight는 node마다 같기 때문이다. graph 전체의 답에는 node 출력을 합·평균처럼 순서와 상관없는 연산으로 모으는 readout을 붙여 permutation invariance를 만든다.
2. 2 hop 안의 node에 달려 있다. §1의 graph에서 node 4는 node 0에서 3 hop이라, feature를 바꿔도 node 0의 출력이 정확히 0.0만큼 달라졌다.
3. parameter가 모든 time step에서 같아(LTI), recurrence를 펼치면 $x_s$의 계수가 간격 $t - s$에만 달린 $\mathbf{C}\bar{\mathbf{A}}^{t-s}\bar{\mathbf{B}}$가 되기 때문이다. 그 계수를 모은 것이 kernel $\bar{\mathbf{K}}$다. selective SSM은 $\Delta$·$\mathbf{B}$·$\mathbf{C}$가 입력에 따라 time step마다 달라 계수가 위치와 입력에 달리므로, 하나의 고정 kernel로 쓸 수 없다. §7.2의 코드에서 간격 1인 계수 다섯 개가 모두 달랐다.
4. RNN·LTI SSM·selective SSM이다. 셋 다 크기가 정해진 state 하나만 갱신한다. self-attention은 앞 위치 전부의 key·value를 보므로, 들고 가는 cache와 token 하나의 계산이 길이에 비례해 는다. §8.2에서 recurrence 한 step은 앞 위치 수와 상관없이 4 µs 안팎이었고, query 하나의 attention은 앞 위치가 256개에서 4096개로 늘 때 3~5배가 되었다.

</details>

## 더 읽을거리

- [@Kipf2017] GCN의 식과 renormalization trick, semi-supervised node classification 실험과 depth 실험.
- [@Gilmer2017] 여러 graph 모델을 message와 update 함수로 묶은 MPNN 틀과 분자 성질 예측.
- [@Velickovic2018] 이웃끼리만 attention을 하는 GAT layer와 multi-head 구성.
- [@Li2018] GCN을 Laplacian smoothing으로 보는 분석과 over-smoothing의 정리.
- [@Bronstein2021] 격자·graph·sequence를 대칭성으로 묶는 관점, permutation equivariance, GNN의 세 종류와 Transformer.
- [@Abbe2018] stochastic block model의 정의와 community detection 이론.
- [@Hamilton2017] 이웃 sampling으로 보지 못한 node에도 쓰는 GraphSAGE.
- [@Gu2022] S4: SSM의 recurrence·convolution 두 계산, HiPPO, 구조화한 $\mathbf{A}$.
- [@Gu2023] Mamba: selective SSM, ZOH discretization, hardware-aware scan과 실험.
- [@Dao2024] Mamba-2와 SSM·attention을 잇는 state space duality.
- [@PyTorch2026r] `torch.fft.rfft`·`irfft`의 길이 인자와 normalization.
