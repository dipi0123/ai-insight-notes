# 6.3 Vision Transformer와 Swin Transformer

> **수준** L3 · **선수** [5.6 Transformer block](../part05-architectures/05-06-transformer.md) · **이 장의 질문** 이미지를 패치로 잘라 Transformer에 넣으면 무엇이 좋고 무엇이 어렵나? Swin의 윈도 attention은 무엇을 바꾸나?

## 한눈에

- Vision Transformer(ViT)는 [5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)의 patch embedding 열 맨 앞에 classification token을 붙이고, 위치마다 학습하는 embedding(임베딩)인 position embedding을 더해 pre-norm Transformer block을 쌓은 뒤, classification token 자리의 출력에 head를 단다. ViT-B/16은 224×224 이미지를 `(B, 197, 768)`로 바꾸고, 부품마다 세면 class(클래스) 1000개의 head를 빼고 85,798,656개로 논문 표의 86M과 맞는다.
- 좋은 점은 natural language processing(NLP, 자연어 처리)의 Transformer를 거의 그대로 쓴다는 것과 큰 데이터에서의 성능이다. ImageNet으로만 pre-training(사전학습)한 ViT-B/16은 ImageNet top-1 77.91%였지만, JFT-300M으로 pre-training하면 84.15%였다. 둘 다 ImageNet에서 384 해상도로 fine-tuning(파인튜닝)한 뒤의 값이다.
- 어려운 점은 셋이다. convolutional neural network(CNN, 합성곱 신경망)가 모든 layer(층)에 넣는 locality(지역성)와 translation equivariance가 ViT에는 거의 없어 데이터가 적으면 generalization(일반화)이 약하다. 이 장의 MNIST 측정에서도 train 2,000장에서 CNN(20,490개)의 test accuracy(정확도)가 0.957~0.961, 작은 ViT(205,066개)가 0.821~0.870이었고, train이 커질수록 차이가 줄었다(이 설정에서). 해상도를 두 배로 하면 token(토큰)이 4배, attention의 score 곱셈이 16배가 되고, 학습한 position embedding은 새 격자로 interpolation(보간)해야 한다.
- Swin Transformer는 patch(패치) token을 $M \times M$ window로 나눠 그 안에서만 attention해 계산을 token 수에 선형으로 만들고, 다음 block에서 window를 $\lfloor M/2 \rfloor$칸 옮겨 window 사이를 잇고, patch merging으로 token 격자를 줄여 CNN처럼 stride 4·8·16·32의 feature map을 낸다. 56×56 token, $C = 96$, $M = 7$에서 attention 항은 64분의 1이 된다.
- shifted window를 그대로 나누면 window가 늘지만(8×8 token·$M = 4$에서 4개 → 9개, 56×56 token·$M = 7$에서 64개 → 81개), cyclic shift와 mask(마스크)로 계산하면 원래 수의 window로 같은 결과를 낸다. 직접 짠 두 계산의 최대 차이는 본문의 8×8 예에서 0.0이었고, 다른 입력과 크기·head 수에서는 최대 약 $1.3 \times 10^{-6}$으로 float32 반올림 크기였다.

## 1. ViT 조립

### 1.1 patch embedding에 더하는 부품 셋

Dosovitskiy 등의 ViT는 원래 Transformer를 최대한 그대로 따른다 [@Dosovitskiy2021]. 이미지 patch를 NLP의 token과 같은 방식으로 다루는 것이다 [@Dosovitskiy2021]. 입력 쪽은 [5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)에서 만들었다. 이미지 `(B, C, H, W)`를 $P \times P$ patch $N = HW/P^2$개로 잘라 펴고, 모든 patch에 같은 linear projection(투영)을 걸어 `(B, N, D)`를 얻는다. [5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)은 patch 한 변을 $p$로 썼지만 이 장은 원 논문처럼 $P$로 쓰고, attention head 수는 이미지 높이 $H$와 겹치지 않게 $n_h$로 쓴다. ViT는 이 열에 부품 셋을 더한다.

**classification token.** [5.7장 §2](../part05-architectures/05-07-encoder-decoder.md#2-encoder-only-bert형)에서 BERT는 모든 sequence(시퀀스)의 맨 앞에 classification token `[CLS]`를 두고, 그 자리의 마지막 출력을 문장 classification(분류)에 썼다. ViT도 BERT의 `[class]` token처럼 학습하는 embedding 하나를 patch embedding 열의 맨 앞에 붙이고, Transformer encoder(인코더) 출력에서 그 자리의 상태를 이미지 표현으로 쓴다 [@Dosovitskiy2021]. 이미지에는 vocabulary(어휘)가 없으므로 이 token은 embedding 표의 한 행이 아니라 parameter(파라미터) vector(벡터) 하나다. ViT 공식 구현은 이것을 0으로 초기화한다 [@Google2026l]. DeiT 논문은 이 token을 class token이라 부르고 [@Touvron2021], 이 장도 그렇게 줄여 쓴다. DeiT의 설명대로, 학습 때 정답에서 오는 신호는 class token 자리의 출력에서만 들어오므로 self-attention이 patch token과 class token 사이에 정보를 퍼뜨리게 된다 [@Touvron2021]. mask 없는 encoder라 위치 0도 모든 patch를 보기 때문이다.

**position embedding.** ViT는 patch embedding에 학습하는 1차원 position embedding을 더한다 [@Dosovitskiy2021]. [5.6장 §5.3](../part05-architectures/05-06-transformer.md#53-learned-positional-embedding)의 learned positional embedding이고, 행이 class token까지 $N + 1$개다. patch는 왼쪽 위부터 행 순서로 늘어놓으므로 2차원 격자의 위치가 1차원 번호 하나로 바뀐다. 저자들은 2차원 구조를 고려한 더 복잡한 position embedding에서 의미 있는 이득을 보지 못해 이 단순한 방식을 썼다 [@Dosovitskiy2021]. few-shot linear accuracy는 학습 이미지 일부의 고정한(frozen) representation(표현)을 정답 vector로 보내는 regularized least-squares regression(회귀)을 풀어 잰 accuracy이고, fine-tuning이 너무 비쌀 때 빠르게 비교하려고 쓴다 [@Dosovitskiy2021]. 부록의 비교에서 ViT-B/16의 ImageNet 5-shot linear accuracy는 position embedding이 없을 때 0.61382, 1차원 0.64206, 2차원 0.64001, 상대 위치 방식 0.64032였다 [@Dosovitskiy2021]. 없을 때만 낮고 세 방식은 비슷하다. 위치 정보가 없으면 입력은 patch의 순서 없는 모음으로 취급된다 [@Dosovitskiy2021]. [5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)에서 본 permutation equivariance 때문이다. 공식 구현은 position embedding을 standard deviation(표준편차) 0.02인 normal distribution(정규 분포)으로 초기화한다 [@Google2026l].

**pre-norm encoder와 head.** ViT의 Transformer encoder는 multi-head self-attention(MSA) block과 multilayer perceptron(MLP, 다층 퍼셉트론) block이 번갈아 있고, 모든 block 앞에 layer normalization(LayerNorm, 층 정규화)을, 뒤에 residual connection(잔차 연결)을 둔다 [@Dosovitskiy2021]. [5.6장 §4](../part05-architectures/05-06-transformer.md#4-pre-norm과-post-norm)의 pre-norm이다. MLP는 두 layer와 Gaussian error linear unit(GELU)으로 이뤄진다 [@Dosovitskiy2021]. 마지막 layer의 위치 0 출력에 classification head를 붙인다. head는 pre-training 때 hidden layer(은닉층) 하나인 MLP이고, fine-tuning 때 fully connected layer(완전 연결 층) 하나다 [@Dosovitskiy2021]. 원 논문 실험의 MLP head는 hidden layer의 비선형 함수로 tanh를 썼다 [@Dosovitskiy2021].

논문은 이 계산을 식 넷으로 쓴다 [@Dosovitskiy2021].

$$\mathbf{z}_0 = [\mathbf{x}_{\text{class}};\ \mathbf{x}_p^1\mathbf{E};\ \cdots;\ \mathbf{x}_p^N\mathbf{E}] + \mathbf{E}_{\text{pos}}$$

$$\mathbf{z}'_\ell = \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}$$

$$\mathbf{z}_\ell = \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell$$

$$\mathbf{y} = \mathrm{LN}(\mathbf{z}_L^0)$$

$\mathbf{x}_p^i$는 $i$번째 patch를 편 행 vector로 길이가 $P^2C$이고, $\mathbf{E}$는 `(P²C, D)` projection matrix(행렬)다. $\mathbf{x}_{\text{class}}$는 class token, $\mathbf{E}_{\text{pos}}$는 `(N + 1, D)` position embedding이다. $[\,\cdot\,;\,\cdot\,]$는 위치 축으로 이어 붙이기다. LN은 LayerNorm, MSA는 multi-head self-attention, MLP는 위의 2층 network다. 가운데 두 식은 block 번호 $\ell = 1, \dots, L$마다 거듭하고, $\mathbf{z}_L^0$은 마지막 block 출력의 위치 0, 곧 class token 자리다. $\mathbf{y}$가 head에 들어간다. 원 논문은 행 vector 표기라 $\mathbf{E}$가 이 책 `nn.Linear` weight(가중치)의 transpose(전치)다.

### 1.2 ViT-B/16의 shape

원 논문의 ViT-Base는 layer 12, hidden 크기 $D = 768$, MLP 크기 3072, head 12개이고 parameter가 86M이다 [@Dosovitskiy2021]. Base와 Large의 설정은 BERT에서 그대로 가져왔다 [@Dosovitskiy2021]. 이름 ViT-B/16은 Base 변형에 16×16 patch를 쓴다는 뜻이다 [@Dosovitskiy2021]. pre-training 해상도는 224다 [@Dosovitskiy2021]. 그러면 patch가 $224 \cdot 224 / 16^2 = 196$개이고, shape는 다음처럼 바뀐다.

$$(B, 3, 224, 224) \rightarrow (B, 196, 768) \rightarrow (B, 197, 768) \rightarrow (B, 1000)$$

![ViT-B/16의 shape 흐름](../figures/06-03-vit-flow.svg)

그림: 위에서 아래로 계산한다. token 줄의 주황 칸이 class token, 파란 칸이 patch token이다. block을 몇 개 지나도 shape는 `(B, 197, 768)`이고, head에는 위치 0의 vector만 들어간다. 마지막 shape의 1000은 ImageNet class 수에 맞춘 예다.

### 1.3 작은 ViT를 PyTorch로

MNIST 크기(28×28, channel(채널) 하나)의 작은 ViT를 PyTorch 부품으로 조립한다. patch 4로 자르면 $7 \times 7 = 49$개이고, $D = 64$, block 4개, $n_h = 4$, MLP 안쪽 크기 $4D = 256$이다. patch embedding은 [5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)에서 같다고 확인한 kernel(커널)과 stride가 $P$인 `nn.Conv2d`로 쓴다. ViT 공식 구현도 patch 자르기와 linear embedding을 convolution(합성곱) 하나로 합쳐 계산한다 [@Google2026l].

```python
import torch
from torch import nn

torch.manual_seed(0)
B, P, D, L, n_h, K = 2, 4, 64, 4, 4, 10                       # patch 4, D 64, block 4, head 4, class 10
x = torch.randn(B, 1, 28, 28)                                 # MNIST 크기 이미지 묶음 (B, C, H, W)
patch = nn.Conv2d(1, D, kernel_size=P, stride=P)              # 5.4장 §3의 patch embedding
cls = nn.Parameter(torch.zeros(1, 1, D))                      # class token
pos = nn.Parameter(torch.randn(1, (28 // P) ** 2 + 1, D) * 0.02)   # learned positional embedding
layer = nn.TransformerEncoderLayer(D, n_h, 4 * D, dropout=0.0, activation="gelu",
                                   batch_first=True, norm_first=True)   # pre-norm block
encoder = nn.TransformerEncoder(layer, L, norm=nn.LayerNorm(D), enable_nested_tensor=False)
head = nn.Linear(D, K)
z = patch(x).flatten(2).transpose(1, 2)                       # (B, N, D)
z0 = torch.cat([cls.expand(B, -1, -1), z], dim=1) + pos       # 맨 앞에 class token, 위치마다 더하기
y = encoder(z0)                                               # (B, N + 1, D)
logits = head(y[:, 0])                                        # class token 자리의 출력만 head로
print(tuple(z.shape), tuple(z0.shape), tuple(y.shape), tuple(logits.shape))
params = [*patch.parameters(), cls, pos, *encoder.parameters(), *head.parameters()]
print(sum(p.numel() for p in params))
```

```text
(2, 49, 64) (2, 50, 64) (2, 50, 64) (2, 10)
205066
```

patch embedding을 지나면 `(2, 49, 64)`, class token을 붙이면 `(2, 50, 64)`다. encoder는 shape를 바꾸지 않고, head는 위치 0만 받아 `(2, 10)`을 낸다. `nn.TransformerEncoderLayer`의 `norm_first=True`는 LayerNorm을 attention과 feedforward 앞에 두는 pre-norm이고 [@PyTorch2026q], `activation`은 문자열 `"gelu"`로 줄 수 있다 [@PyTorch2026q]. `batch_first=True`면 입력과 출력이 `(batch, seq, feature)`다 [@PyTorch2026q]. `nn.TransformerEncoder`의 `norm`은 [5.6장 §4.2](../part05-architectures/05-06-transformer.md#42-직접-조립과-norm_first)에서 본 대로 쌓은 block 뒤의 마지막 LayerNorm이고, 식의 $\mathbf{y} = \mathrm{LN}(\mathbf{z}_L^0)$에 해당한다.

parameter는 205,066개다. 부품마다 세면 patch embedding $16 \cdot 64 + 64 = 1{,}088$, class token 64, position embedding $50 \cdot 64 = 3{,}200$, block 넷 $4 \times 49{,}984 = 199{,}936$(block 하나가 $12 \cdot 64^2 + 13 \cdot 64$), 마지막 LayerNorm 128, head $64 \cdot 10 + 10 = 650$이다. block 하나의 $12D^2 + 13D$는 [5.6장 §6.1](../part05-architectures/05-06-transformer.md#61-block-하나의-parameter)의 식이다. [`vit.py`](../code/part06/06-03-vit-swin/README.md)는 같은 모델의 forward를 `nn.TransformerEncoder` 대신 위의 식 넷을 그대로 옮긴 코드로 다시 계산하고, 두 결과의 최대 차이는 0이었다.

### 1.4 ViT-B/16의 parameter 세기

같은 방법으로 ViT-B/16을 센다. head는 ImageNet fine-tuning처럼 fully connected layer 하나에 class 1000개로 둔다.

```python
from torch import nn

D, d_ff, L, P, K = 768, 3072, 12, 16, 1000                    # ViT-B/16, 224×224 입력, class 1000
N = (224 // P) ** 2                                           # patch 수
block = nn.TransformerEncoderLayer(D, 12, d_ff)               # 5.6장의 block, bias 포함
per_block = sum(p.numel() for p in block.parameters())
parts = {"patch embedding": 3 * P * P * D + D, "class token": D, "position embedding": (N + 1) * D,
         "block 12개": L * per_block, "마지막 LayerNorm": 2 * D, "head": D * K + K}
for name, n in parts.items():
    print(name, f"{n:,}")
print(N, per_block == 12 * D * D + 13 * D)
total = sum(parts.values())
print(f"{total:,} {total - parts['head']:,}")
```

```text
patch embedding 590,592
class token 768
position embedding 151,296
block 12개 85,054,464
마지막 LayerNorm 1,536
head 769,000
196 True
86,567,656 85,798,656
```

모두 더하면 86,567,656개, head를 빼면 85,798,656개다. 논문 표의 86M은 반올림한 값이고 head를 넣었는지 적혀 있지 않다. head를 뺀 85,798,656개는 86M으로 반올림되고, class 1000개 head를 넣은 86,567,656개는 87M으로 반올림된다. block 12개가 head를 뺀 전체의 99.1%다. block 하나는 $12D^2 + 13D = 7{,}087{,}872$개로, [5.7장 §2](../part05-architectures/05-07-encoder-decoder.md#2-encoder-only-bert형)에서 센 BERT-base의 block과 같은 수다. 설정을 BERT에서 가져왔기 때문이다. 다른 곳은 입력 쪽이다. BERT-base는 block 밖 parameter의 대부분이 vocabulary 표인 token embedding이었지만([5.7장 §2](../part05-architectures/05-07-encoder-decoder.md#2-encoder-only-bert형)), ViT-B/16의 patch embedding은 590,592개다. vocabulary 표 대신 patch를 vector로 바꾸는 projection 하나뿐이기 때문이다.

> **핵심** ViT는 patch embedding 열의 맨 앞에 class token을 붙이고, 위치마다 학습하는 position embedding을 더해 pre-norm Transformer block을 쌓은 뒤, class token 자리의 출력에 head를 단다. block은 텍스트 Transformer와 같고, parameter도 거의 다 block에 있다.

## 2. 무엇이 좋은가

### 2.1 텍스트의 Transformer를 거의 그대로 쓴다

ViT가 원래 Transformer를 최대한 따른 덕에, 확장 가능한 NLP Transformer 구조와 효율적인 구현을 거의 그대로 쓸 수 있다 [@Dosovitskiy2021]. §1.3의 코드도 [5.6장](../part05-architectures/05-06-transformer.md)의 `nn.TransformerEncoderLayer`를 고치지 않고 썼다. 이미지에만 쓰는 부분은 patch를 자르는 첫 layer와 position embedding의 행 수뿐이다. 그래서 patch를 token으로 바꾸기만 하면 이미지와 글을 같은 종류의 block으로 다룰 수 있다. 이미지와 글을 함께 다루는 모델은 [1.5장 §4](../part01-big-picture/01-05-landmark-models.md#4-modality를-잇는-모델-clipstable-diffusionwhisper)에서 보았고, 11.1장에서 다시 본다.

### 2.2 큰 데이터로 pre-training하면 앞선다

Dosovitskiy 등은 ImageNet(class 1k, 1.3M장), 그 상위 집합인 ImageNet-21k(class 21k, 14M장), Google 내부의 JFT(class 18k, 303M장)로 pre-training한 뒤 다른 데이터로 옮겨 쟀다 [@Dosovitskiy2021]. 아래 표의 ViT-B/16과 ViT-L/16은 pre-training 데이터가 커질수록 ImageNet 결과가 올랐다 [@Dosovitskiy2021].

| pre-training 데이터 | ViT-B/16 | ViT-L/16 |
|---|---|---|
| ImageNet (1.3M장) | 77.91% | 76.53% |
| ImageNet-21k (14M장) | 83.97% | 85.15% |
| JFT-300M (303M장) | 84.15% | 87.12% |

값은 각 데이터로 pre-training한 뒤 ImageNet에서 384 해상도로 fine-tuning한 top-1 accuracy다 [@Dosovitskiy2021]. ImageNet으로만 pre-training하면 더 큰 ViT-L/16이 ViT-B/16보다 못하고, ImageNet-21k에서는 비슷하며, JFT-300M에서야 큰 모델의 이점이 온전히 보였다 [@Dosovitskiy2021]. 같은 실험에서 ImageNet으로 pre-training하면 BiT라는 ResNet 계열 CNN이 ViT보다 나았지만, 더 큰 데이터에서는 ViT가 앞섰다 [@Dosovitskiy2021].

가장 큰 설정에서는 성능이 높은 CNN과도 비교했다. JFT-300M으로 pre-training한 ViT-H/14는 ImageNet top-1 88.55%, 같은 데이터의 BiT-L(ResNet152x4)은 87.54%였다 [@Dosovitskiy2021]. 이 비교는 fine-tuning 해상도를 높이고(ViT-H/14는 518) 세 번 fine-tuning한 평균을 낸 조건이다 [@Dosovitskiy2021]. pre-training에 든 계산은 TPUv3 core 수와 학습 일수를 곱한 TPUv3-core-days로 ViT-H/14가 2.5k, BiT-L이 9.9k였다 [@Dosovitskiy2021]. 저자들은 JFT-300M으로 pre-training한 ViT가 그 표의 모든 데이터에서 ResNet 기반 기준을 앞서면서 pre-training 계산은 훨씬 적게 들었다고 쓴다 [@Dosovitskiy2021]. 계산량을 맞춘 scaling 실험에서도 ViT는 같은 성능에 ResNet보다 약 2~4배 적은 계산을 썼다 [@Dosovitskiy2021]. 저자들은 이것을 큰 규모의 학습이 inductive bias를 이긴다고 요약한다 [@Dosovitskiy2021]. inductive bias는 §3.1에서 본다.

> **주의** 위의 우위는 모두 1,400만~3억 장(ImageNet-21k·JFT-300M)으로 pre-training한 뒤 옮긴 결과다. ImageNet 하나로 training from scratch(처음부터 학습)한 ViT의 결과는 §3.2에서 본다. 표의 수치끼리도 fine-tuning 해상도와 기법이 다르면 나란히 놓지 않는다.

### 2.3 첫 layer부터 멀리 본다

self-attention은 한 layer 안에서 모든 위치가 바로 닿는다([5.5장 §7.1](../part05-architectures/05-05-attention.md#71-곱셈-수)). Dosovitskiy 등은 attention weight를 바탕으로 정보가 모이는 이미지 공간의 평균 거리를 attention distance라 부르고, CNN의 receptive field(수용 영역) 크기에 해당한다고 본다 [@Dosovitskiy2021]. 그들의 그림에서 가장 낮은 layer부터 어떤 head는 이미지 대부분에 attend하고, 다른 head는 작은 거리를 보였다 [@Dosovitskiy2021]. attention distance는 network가 깊어질수록 커졌고 [@Dosovitskiy2021], 후반 layer에서는 대부분의 head가 token 전체에 넓게 attend했다 [@Dosovitskiy2021]. 3×3 convolution을 쌓은 CNN은 layer마다 receptive field가 조금씩 넓어진다([5.1장 §5](../part05-architectures/05-01-cnn.md#5-receptive-field)). ViT는 첫 layer부터 넓게 볼 수 있고, 좁게 볼지는 학습이 정한다. 저자들은 낮은 layer의 좁은 attention이 CNN의 초기 convolution layer와 비슷한 기능을 할 수 있다고 추측한다 [@Dosovitskiy2021]. 이런 내부를 들여다보는 방법은 15.3장에서 본다.

> **핵심** ViT의 좋은 점은 텍스트와 같은 block을 그대로 쓴다는 것과, 큰 데이터로 pre-training했을 때 ResNet 기반 기준을 앞서면서 pre-training 계산이 적었다는 것이다. 다만 그 우위는 1,400만 장 이상의 pre-training이라는 조건 위에 있다 [@Dosovitskiy2021].

## 3. 무엇이 어려운가

### 3.1 inductive bias가 적다

학습은 같은 데이터에서도 모델의 구조에 따라 다른 함수를 찾는다. 이 장은 데이터를 보기 전에 구조가 미리 정해 두는 가정을 inductive bias라 부른다. [5.1장 §6.2](../part05-architectures/05-01-cnn.md#62-이동에-대해-equivariance와-invariance)의 convolution은 kernel 하나를 모든 위치에 쓰므로 입력을 옮기면 출력도 같이 옮겨지는 translation equivariance를 구조로 가진다. kernel이 작은 창만 보므로 가까운 픽셀끼리 먼저 계산한다는 가정, 곧 locality도 들어 있다.

Dosovitskiy 등은 ViT의 이미지 특유 inductive bias가 CNN보다 훨씬 적다고 쓴다 [@Dosovitskiy2021]. CNN에서는 locality, 2차원 이웃 구조, translation equivariance가 모델 전체의 모든 layer에 들어 있다 [@Dosovitskiy2021]. locality가 가까운 것끼리 먼저 본다는 가정이라면, 2차원 이웃 구조는 위·아래·옆이 이웃이라는 격자 관계 자체다. §1.1처럼 patch를 1차원 번호로 늘어놓으면 이 관계는 번호에 드러나지 않는다. ViT에서는 MLP layer만 local하고 translation equivariant하며, self-attention layer는 전역이다 [@Dosovitskiy2021]. MLP는 위치마다 같은 weight로 거는 FFN이라([5.6장 §2](../part05-architectures/05-06-transformer.md#2-position-wise-feed-forward-network)) 위치 하나만 보기 때문이다. 2차원 이웃 구조는 처음에 이미지를 patch로 자를 때와 fine-tuning 때 해상도에 맞춰 position embedding을 조절할 때만 쓰인다 [@Dosovitskiy2021]. 초기화 때의 position embedding은 patch의 2차원 위치 정보를 담지 않으므로, patch 사이의 공간 관계는 모두 학습으로 처음부터 익혀야 한다 [@Dosovitskiy2021]. 학습이 끝난 position embedding에서는 가까운 patch일수록 position embedding이 비슷했고, 같은 행·열의 patch끼리도 비슷했다 [@Dosovitskiy2021]. CNN이 구조로 받는 이웃 관계를 ViT는 데이터에서 배워 낸 것이다.

### 3.2 데이터가 적으면

ImageNet 같은 중간 크기 데이터로 강한 regularization(규제) 없이 학습하면 ViT는 비슷한 크기의 ResNet보다 accuracy가 몇 %p 낮다 [@Dosovitskiy2021]. 저자들은 Transformer에 CNN 고유의 inductive bias가 없어서 데이터가 부족하면 generalization이 잘 되지 않는다고 해석한다 [@Dosovitskiy2021]. ImageNet에서 training from scratch할 때는 강한 regularization이 결정적이었고, 그 설정은 300 epoch, weight decay(가중치 감쇠) 0.3, dropout(드롭아웃) 0.1이었다 [@Dosovitskiy2021].

데이터 크기만 바꾼 실험도 있다. JFT-300M에서 무작위로 뽑은 9M·30M·90M장과 전체로 추가 regularization 없이 학습하면, 작은 데이터에서 ViT가 계산량이 비슷한 ResNet보다 더 overfitting(과적합)했다 [@Dosovitskiy2021]. ViT-B/32는 ResNet50보다 조금 빠르지만 9M장에서는 훨씬 나빴고, 90M장 이상에서는 나았다 [@Dosovitskiy2021]. 저자들은 이 결과가 convolution의 inductive bias는 작은 데이터에 유용하고, 큰 데이터에서는 데이터에서 직접 패턴을 배우는 것으로 충분하며 오히려 이롭다는 직관을 뒷받침한다고 쓴다 [@Dosovitskiy2021].

### 3.3 DeiT: ImageNet만으로 학습하기

Touvron 등의 DeiT는 구조를 거의 바꾸지 않고 학습 방법으로 이 문제에 답했다. DeiT의 구조는 Dosovitskiy 등의 ViT와 같고, 차이는 학습 전략과 distillation(증류) token뿐이다 [@Touvron2021]. DeiT-B는 ViT-B와 같은 구조다 [@Touvron2021]. 8-GPU node 하나에서 2~3일(논문이 pre-training이라 부르는 ImageNet 학습 53시간, 선택적인 fine-tuning 20시간)에 학습되고, ImageNet만을 학습 데이터로 쓴다 [@Touvron2021]. 외부 데이터 없이 ImageNet으로 학습한 top-1은 DeiT-B가 81.8%(224 해상도), 384로 fine-tuning한 DeiT-B↑384가 83.1%이고, 같은 표의 ViT-B/16(384)은 77.9%다 [@Touvron2021].

무엇을 바꿨나. 저자들은 convolution처럼 prior(사전 가정, §3.1의 inductive bias를 가리킨다)를 더 넣은 모델에 비해 Transformer는 더 많은 데이터가 필요하므로, 같은 크기의 데이터로 학습하려고 광범위한 data augmentation(데이터 증강)에 기댄다고 쓴다 [@Touvron2021]. data augmentation은 [4.6장 §3](../part04-deep-learning/04-06-regularization-normalization.md#3-data-augmentation)에서 본 label(라벨)을 바꾸지 않는 변환이다. 평가한 augmentation은 거의 모두 유용했고, Transformer에는 강한 data augmentation이 필요했다 [@Touvron2021]. 두 학습 이미지를 섞고 label도 섞은 비율대로 섞는 Mixup·CutMix([6.1장 §4.4](06-01-image-data.md#44-지우기와-섞기)) 같은 regularization도 성능을 높였다 [@Touvron2021]. AdamW에서는 ViT보다 훨씬 작은 weight decay가 가장 좋았다 [@Touvron2021]. Swin 논문도 ViT는 잘 동작하려면 JFT-300M 같은 대규모 데이터가 필요했고, DeiT가 더 작은 ImageNet-1K로도 효과적이게 하는 학습 전략을 도입했다고 정리한다 [@Liu2021]. distillation token은 class token과 같은 역할을 하되 teacher(교사) 모델이 추정한 label을 따라 하도록 학습하는 token이고 [@Touvron2021], distillation은 9.6장에서 본다.

### 3.4 이 책의 측정: MNIST에서 train 크기 바꾸기

작은 데이터에서 무엇이 일어나는지 이 책의 환경에서 직접 본다. §1.3의 작은 ViT와 [5.1장 §7.1](../part05-architectures/05-01-cnn.md#71-mnist에-작은-cnn)의 CNN을 같은 MNIST로 학습하되, train 크기만 바꾼다. 데이터는 [4.11장](../part04-deep-learning/04-11-build-training-loop.md)과 같은 split이고, train 55,000장의 앞 2,000·10,000·55,000장을 쓴다. 두 모델 모두 AdamW([4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw), learning rate(학습률) 0.001, weight decay 기본값), batch(배치) 64이고, data augmentation·dropout·learning rate schedule(학습률 스케줄)은 없다. epoch는 step 수가 비슷하도록 2,000장에서 30, 10,000장에서 6으로 두었고, 55,000장은 3이다. 마지막 epoch의 모델로 test 10,000장을 잰다. 설정은 실행 전에 정해 두었고, 모델 seed(시드) 5~9로 돌렸다. [6.1장 §2.4](06-01-image-data.md#24-해상도가-바꾸는-것-정보와-계산)도 같은 CNN을 같은 2,000장으로 학습했지만 Adam·15 epoch·그 2,000장의 평균과 standard deviation으로 standardize한 설정이라, AdamW·30 epoch·train 55,000장의 평균과 standard deviation으로 standardize한 이 장과 수치가 조금 다르다.

| train 크기 | epoch · step | CNN(20,490개) | ViT(205,066개) | CNN − ViT(seed마다) |
|---|---|---|---|---|
| 2,000 | 30 · 960 | 0.9587 ± 0.0017 (0.9569~0.9614) | 0.8503 ± 0.0182 (0.8210~0.8696) | 0.0883~0.1379 |
| 10,000 | 6 · 942 | 0.9778 ± 0.0013 (0.9761~0.9791) | 0.9148 ± 0.0132 (0.8990~0.9321) | 0.0470~0.0795 |
| 55,000 | 3 · 2,580 | 0.9861 ± 0.0018 (0.9848~0.9890) | 0.9584 ± 0.0083 (0.9473~0.9668) | 0.0188~0.0375 |

값은 test accuracy의 다섯 seed 평균 ± standard deviation(최솟값~최댓값)이고, standard deviation은 seed 수 − 1로 나눈 값이다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32이고, 새 프로세스로 두 번 돌려 시간 줄을 뺀 출력이 같았다. 코드는 [`data_size.py`](../code/part06/06-03-vit-swin/README.md)이고, seed 하나에 CNN이 약 40초, ViT가 약 90~100초 걸렸다.

다섯 seed 모두에서, 세 크기 모두 CNN의 test accuracy가 ViT보다 높았다. 그 차이는 다섯 seed 모두에서 train이 커질수록 줄었다. ViT는 seed에 따른 흔들림도 컸다. standard deviation이 ViT는 0.0083~0.0182, CNN은 0.0013~0.0018이었다.

같은 n장으로 잰 train accuracy를 함께 보면 차이의 성격이 크기마다 다르다.

- **2,000장.** CNN은 train을 모두 맞혔고(1.0000), ViT도 train accuracy가 0.9585~0.9985로 거의 다 맞혔다. 그런데 train과 test의 차이는 CNN이 0.039~0.043, ViT가 0.128~0.143이었다. 이 설정의 ViT는 같은 2,000장에서 더 overfitting했다. §3.2에서 본 Dosovitskiy 등의 관찰과 같은 방향이다.
- **10,000장과 55,000장.** ViT의 train accuracy가 0.9229~0.9717로 CNN의 0.9872~0.9920보다 낮았다. 정해 둔 step 안에 train 데이터조차 덜 맞힌 것이라, 이 두 크기의 차이에는 덜 학습된 몫이 섞여 있다.

> **주의** 이 측정은 한 예일 뿐이다. 두 모델은 parameter 수가 약 10배 다르고, 55,000장은 3 epoch만 학습해 둘 다 덜 학습됐을 수 있다. learning rate·epoch를 모델마다 고르지 않았고, ViT에 DeiT 같은 augmentation도 쓰지 않았다. 그래서 이 표로 말할 수 있는 것은 「이 설정에서」의 비교까지다. 28×28 흑백 숫자는 ImageNet과 크기도 성격도 다르고, 큰 데이터에서 ViT가 앞선다는 것은 §2.2의 출처로만 안다.

### 3.5 token 수와 해상도

patch 크기를 그대로 두고 해상도를 높이면 token이 늘어난다. Dosovitskiy 등은 pre-training보다 높은 해상도로 fine-tuning하는 것이 흔히 유리하고, 그때 patch 크기는 그대로 두므로 sequence 길이가 길어진다고 쓴다 [@Dosovitskiy2021]. patch 크기와 sequence 길이의 관계는 [5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)에서 보았다. 224를 patch 16으로 자르면 196개, 448이면 784개다. block 안 multi-head self-attention의 곱셈을 [5.5장 §7.1](../part05-architectures/05-05-attention.md#71-곱셈-수)처럼 센다. projection 넷은 $4TD^2$, score와 가중합은 $2T^2D$이고, $T$는 class token을 포함한 길이다. block에는 FFN도 있어 $d_{\text{ff}} = 4D$면 위치마다 $8D^2$, 모두 $8TD^2$를 더 곱한다. FFN은 projection처럼 $T$에 비례하므로 이 비교에서는 뺐다.

```python
D, P = 768, 16                                                # ViT-B/16
mult = {}
for side in (224, 448):
    T = (side // P) ** 2 + 1                                  # patch 수 + class token
    mult[side] = (4 * T * D * D, 2 * T * T * D)               # projection 넷, score와 가중합
    print(side, T, f"{mult[side][0]:,}", f"{mult[side][1]:,}")
print(round(mult[448][0] / mult[224][0], 2), round(mult[448][1] / mult[224][1], 2))
```

```text
224 197 464,781,312 59,610,624
448 785 1,852,047,360 946,521,600
3.98 15.88
```

한 변을 두 배로 하면 projection의 곱셈은 3.98배, score와 가중합은 15.88배가 된다. class token 하나 때문에 4배와 16배보다 조금 작다. 224에서는 attention 쪽이 projection의 12.8%였지만, 448에서는 51.1%로 커진다. [5.5장 §7.1](../part05-architectures/05-05-attention.md#71-곱셈-수)의 비 $T/(2D)$대로다. 메모리도 같다. score tensor(텐서) `(B, n_h, T, T)`는 $T^2$에 비례하므로([5.5장 §7.2](../part05-architectures/05-05-attention.md#72-score-메모리)) 해상도가 두 배면 16배에 가깝다. 이미지에 self-attention을 그대로 적용해 모든 픽셀이 모든 픽셀에 attend하면 비용이 픽셀 수의 제곱이라 현실적인 입력 크기로 확장되지 않는다 [@Dosovitskiy2021]. ViT는 픽셀 대신 patch를 token으로 써서 $T$를 줄였지만, 해상도에 따른 제곱 증가는 그대로 남는다. 이것을 바꾸는 것이 §4의 Swin이다.

### 3.6 position embedding을 새 해상도에 맞추기

해상도를 바꾸면 position embedding도 문제가 된다. ViT는 메모리가 허락하는 한 길이가 다른 열도 처리할 수 있지만, pre-training에서 학습한 position embedding은 더는 의미가 없을 수 있다 [@Dosovitskiy2021]. 224에서 배운 표는 행이 197개인데 448에는 785개가 필요하다. 저자들은 pre-trained position embedding을 원래 이미지에서의 위치에 따라 2차원으로 interpolation한다 [@Dosovitskiy2021]. DeiT도 같은 이유로 positional embedding만 맞추면 되고, Transformer block과 class token 구조 때문에 나머지 모델과 classifier(분류기)는 고칠 필요가 없다고 쓴다 [@Touvron2021]. 이 조정은 §3.1에서 본, ViT가 이미지의 2차원 구조를 쓰는 두 곳 가운데 하나다.

interpolation은 다음 순서다. class token 몫 한 행은 떼어 두고, 나머지 196행을 14×14 격자로 되돌린다. 격자를 28×28로 늘린 뒤 다시 펴서 class token 행 뒤에 붙인다. [6.1장 §2.1](06-01-image-data.md#21-크기를-바꾸는-방식)에서 본 `F.interpolate`는 입력을 `(mini-batch, channels, [depth], [height], width)`로 해석하므로 [@PyTorch2026l], `D`를 channel 자리에 둔다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
D, g_old, g_new = 768, 14, 28                                 # 224 → 448, patch 16
pos = torch.randn(1, 1 + g_old * g_old, D) * 0.02             # (1, 1 + 196, D) 학습한 표라고 치자
cls_pos, grid = pos[:, :1], pos[:, 1:]                        # class token 몫은 떼어 둔다
grid = grid.reshape(1, g_old, g_old, D).permute(0, 3, 1, 2)   # (1, D, 14, 14): channel 자리에 D
for mode in ("bilinear", "bicubic"):
    new = F.interpolate(grid, size=(g_new, g_new), mode=mode, align_corners=False)   # (1, D, 28, 28)
    new = new.permute(0, 2, 3, 1).reshape(1, g_new * g_new, D)
    out = torch.cat([cls_pos, new], dim=1)                    # (1, 1 + 784, D)
    print(mode, tuple(out.shape), round(new.norm(dim=-1).mean().item(), 4))
print("원래", round(grid.flatten(2).norm(dim=1).mean().item(), 4))
```

```text
bilinear (1, 785, 768) 0.3593
bicubic (1, 785, 768) 0.478
원래 0.5541
```

두 방식 모두 `(1, 785, 768)`을 만든다. 오른쪽 숫자는 위치마다 vector의 L2 norm(노름)을 구해 평균한 값이다. 원래 표의 0.5541이 bilinear interpolation 뒤에는 0.3593, bicubic 뒤에는 0.478로 줄었다. 새 격자의 점 대부분은 원래 격자 점 사이에 놓여 이웃 vector의 weighted average(가중 평균)가 된다. 이 표처럼 이웃 vector끼리 상관이 없으면 평균을 낼 때 서로 상쇄되어 크기가 줄어든다. DeiT 논문은 바로 이 문제를 짚는다. bilinear interpolation은 vector의 L2 norm을 이웃보다 줄여 pre-trained Transformer에 맞지 않고 fine-tuning 없이 쓰면 accuracy가 크게 떨어지므로, norm을 대략 보존하는 bicubic interpolation을 쓴 뒤 fine-tuning한다는 것이다 [@Touvron2021].

이 코드의 표는 무작위라 이웃끼리 비슷하지 않은 극단이다. [`vit.py`](../code/part06/06-03-vit-swin/README.md)로 seed 0~4의 무작위 표를 14×14 → 28×28로 늘리면 평균 norm의 비율이 bilinear 0.648~0.651, bicubic 0.862~0.864였다. 이웃한 위치의 cosine similarity(코사인 유사도)가 0.725인 매끄러운 표에서는 bilinear 0.899, bicubic 0.994였고, 0.992인 표에서는 bilinear 0.997이었다. §3.1에서 본 대로 학습한 position embedding은 가까운 patch끼리 비슷하므로 무작위 표보다 덜 줄어들 것이다. 얼마나 줄어드는지는 실제 학습한 표로 재어야 안다.

> **표준과 관례** interpolation 방식은 하나로 정해져 있지 않다. ViT 논문은 「2D interpolation」이라고만 쓴다 [@Dosovitskiy2021]. ViT 공식 구현은 class token 몫을 떼어 두고 나머지를 격자로 바꿔 `scipy.ndimage.zoom`에 `order=1`을 주어 늘린다 [@Google2026l]. `zoom`은 지정한 order의 spline으로 interpolation하므로 이것은 1차 spline이다. 1차 spline은 이웃한 격자 점 사이를 직선으로 잇는 선형 interpolation이라 본문의 bilinear와 같은 종류다. DeiT는 norm을 보존하려고 bicubic을 쓴다 [@Touvron2021]. Swin은 학습한 relative position bias(§4.5)를 다른 window 크기로 옮길 때 bi-cubic interpolation을 쓴다 [@Liu2021]. `F.interpolate`의 `mode` 기본값과 bicubic이 입력 범위를 벗어난 값을 내는 일은 [6.1장 §2.1](06-01-image-data.md#21-크기를-바꾸는-방식)에서 보았다. 이 장의 코드는 bilinear와 bicubic을 나란히 보였을 뿐 어느 하나를 권하지 않는다.

> **핵심** ViT의 어려움은 셋이다. 이미지의 2차원 구조를 patch 자르기와 position embedding 조절에만 쓰므로 데이터가 적으면 CNN보다 generalization이 약하다. token 수가 해상도의 제곱에 비례하고 attention 곱셈은 token 수의 제곱이라, 한 변을 두 배로 하면 score 곱셈이 약 16배다. 해상도를 바꾸면 학습한 position embedding을 새 격자로 interpolation해야 하고, interpolation은 vector의 크기를 바꿀 수 있다.

## 4. Swin: 창 안에서만 attention

### 4.1 계층과 window

Liu 등의 Swin Transformer는 shifted window로 표현을 계산하는 hierarchical(계층형) Transformer다 [@Liu2021]. 이 계층 구조는 여러 scale을 다룰 수 있고, 계산 복잡도가 이미지 크기에 선형이다 [@Liu2021]. 출발점은 ViT의 두 약점이다. Swin 논문은 ViT가 해상도가 낮은 단일 feature map을 내고 이미지 크기에 따라 계산이 제곱으로 늘어서, dense prediction이나 고해상도 입력의 범용 backbone(백본)으로 쓰기에 맞지 않는다고 쓴다 [@Liu2021]. dense prediction은 detection이나 segmentation(분할)처럼 위치마다 답을 내는 task(과제)로 [6.5장](06-05-detection-classic.md#1-검출-모델의-출력)과 [6.7장](06-07-segmentation.md#1-세-task와-출력)에서 본다. backbone은 [5.2장 §6.3](../part05-architectures/05-02-vgg-resnet.md#63-inverted-residual)의 끝에서 한 줄로 정의했고 [6.4장](06-04-backbone-neck-head.md#1-세-부품)에서 본다.

Swin은 두 가지를 바꾼다.

- **window 안에서만 attention.** token 격자를 겹치지 않게 고르게 나눈 window 안에서만 self-attention을 계산한다 [@Liu2021]. window 하나에 $M \times M$ patch가 있다 [@Liu2021]. 이것을 window attention이라 부르고, 논문은 W-MSA라고 쓴다.
- **깊어질수록 patch를 합친다.** 깊은 layer에서 이웃한 patch를 합쳐 계층형 feature map을 만든다 [@Liu2021]. 이 부분이 §4.4의 patch merging이다.

입력 쪽은 ViT와 같다. RGB 이미지를 겹치지 않는 patch로 나누고 각 patch를 token으로 다루는데, patch 크기가 4×4라 patch 하나의 feature(특징)가 $4 \cdot 4 \cdot 3 = 48$차원이다 [@Liu2021]. 여기에 linear embedding layer(임베딩 층)를 걸어 임의의 차원 $C$로 보낸다 [@Liu2021]. 이 $C$가 ViT의 $D$에 해당하고, §1에서 이미지 channel 수로 쓴 $C$와는 다른 값이다. block의 나머지는 표준 Transformer block과 같다. MSA를 window 기반 MSA로 바꾸고, 그 뒤에 GELU를 사이에 둔 2층 MLP, 각 MSA와 MLP 앞에 LayerNorm, 각 module 뒤에 residual connection을 둔다 [@Liu2021]. ViT와 같은 pre-norm 꼴이다.

이 장은 Swin 논문의 patch 격자 크기 $h \times w$를 $H_p \times W_p$로 쓴다. 이미지 높이 $H$와 구별하고, 앞의 head 수 $n_h$와 겹치지 않게 하려는 것이다. 224×224 이미지를 patch 4로 자르면 $H_p = W_p = 56$이다.

### 4.2 계산량: 제곱에서 선형으로

Swin 논문은 $H_p \times W_p$ patch의 feature map에서 전역 MSA와 window MSA의 계산 복잡도를 이렇게 쓴다 [@Liu2021].

$$\Omega(\mathrm{MSA}) = 4H_pW_pC^2 + 2(H_pW_p)^2C$$

$$\Omega(\text{W-MSA}) = 4H_pW_pC^2 + 2M^2H_pW_pC$$

$C$는 token vector의 차원, $M$은 window 한 변의 patch 수다. 앞 항은 projection 넷의 곱셈으로 둘이 같다. 뒤 항이 score와 가중합인데, 전역 MSA는 token마다 $H_pW_p$개 전부와, W-MSA는 같은 window의 $M^2$개와만 계산한다. 이 셈은 [5.5장 §7.1](../part05-architectures/05-05-attention.md#71-곱셈-수)의 $4TD^2 + 2T^2D$에서 $T = H_pW_p$, $D = C$로 둔 것과 같다. 복잡도는 softmax(소프트맥스) 계산을 빼고 센 것이다 [@Liu2021]. 앞의 식은 patch 수 $H_pW_p$의 제곱이고, 뒤의 식은 $M$을 고정하면 선형이며 $M$의 기본값은 7이다 [@Liu2021].

Swin-T의 첫 stage 크기 $H_p = W_p = 56$, $C = 96$, $M = 7$을 넣는다.

```python
h = w = 56                                                    # 224 입력, patch 4 → 56 × 56 token
C, M = 96, 7                                                  # Swin-T 첫 stage channel, window 한 변
proj = 4 * h * w * C * C                                      # 두 식에 같은 항
msa = 2 * (h * w) ** 2 * C                                    # 전역 attention: 모든 token 쌍
wmsa = 2 * M * M * h * w * C                                  # window 안 attention: token마다 M² 개
print(f"{proj:,} {msa:,} {wmsa:,}")
print(f"{proj + msa:,} {proj + wmsa:,} {(proj + msa) / (proj + wmsa):.1f}")
print(h * w // M ** 2, msa // wmsa)                           # window 수, 줄어든 배율 hw / M²
```

```text
115,605,504 1,888,223,232 29,503,488
2,003,828,736 145,108,992 13.8
64 64
```

token이 3,136개라 전역 attention 항은 18.9억으로 projection 항의 16배가 넘고 전체의 94%다. window 안으로 제한하면 token 하나가 3,136개 대신 49개와만 계산하므로 attention 항이 $H_pW_p / M^2 = 64$분의 1인 2,950만이 된다. 이제 projection 항이 $\Omega(\text{W-MSA})$의 80%이고, MSA module 전체는 13.8분의 1이다. block의 FFN 곱셈은 window와 상관없이 그대로이므로, block 전체로 보면 줄어드는 비율이 이보다 작다. window는 $8 \times 8 = 64$개다.

![해상도에 따른 attention 곱셈 수](../figures/06-03-resolution.svg)

그림: 한 변이 224에서 1120까지일 때 layer 하나의 attention 곱셈(score와 가중합, projection 제외)이다. 세로축은 log 눈금이다. 파랑은 ViT-B/16(patch 16)의 전역 attention, 빨강은 Swin-T 첫 stage(patch 4)에서 전역 attention을 했을 때, 초록은 같은 stage의 window attention이다. 파랑은 class token을 빼고 patch 수 $N$만으로 셌다. 한 변이 두 배가 될 때 파랑과 빨강은 16배, 초록은 4배씩 는다.

[`swin_window.py`](../code/part06/06-03-vit-swin/README.md)로 같은 식을 셈하면 $\Omega(\mathrm{MSA}) / \Omega(\text{W-MSA})$는 한 변 224에서 13.8, 448에서 52.8, 1120에서 326.1이었다. 이미지가 클수록 window의 이득이 커진다. ViT-B/16은 patch가 16이라 같은 이미지에서 token이 Swin 첫 stage의 16분의 1이다. token 차원 $D = 768$이 $C = 96$의 8배여도 곱셈은 $8 / 16^2 = 1/32$이므로 전역 attention으로도 빨강보다 아래에 있지만, log 눈금에서 선의 slope는 빨강과 같다.

### 4.3 shifted window와 cyclic shift

window 기반 self-attention module만 쓰면 window 사이에 연결이 없어 모델링 능력이 제한된다 [@Liu2021]. 같은 stage 안에서는 한 window의 token이 바로 옆 window의 token을 몇 block을 지나도 볼 수 없다. §4.4의 patch merging으로 격자를 줄인 다음 stage에 가서야 window 하나가 앞 stage의 window 여러 개를 덮는다. 그래서 Swin은 이어지는 두 block에서 window 나누기 두 가지를 번갈아 쓴다 [@Liu2021]. 첫 module은 왼쪽 위 픽셀에서 시작하는 일반 window 나누기를 쓰고, 다음 module은 window를 $(\lfloor M/2 \rfloor, \lfloor M/2 \rfloor)$만큼 옮긴 나누기를 쓴다 [@Liu2021]. 공식 구현도 stage 안 block을 번갈아 이동량 0과 `window_size // 2`로 둔다 [@Microsoft2026b]. 두 block을 식으로 쓰면 다음과 같다 [@Liu2021].

$$\hat{\mathbf{z}}^\ell = \text{W-MSA}(\mathrm{LN}(\mathbf{z}^{\ell-1})) + \mathbf{z}^{\ell-1}, \quad \mathbf{z}^\ell = \mathrm{MLP}(\mathrm{LN}(\hat{\mathbf{z}}^\ell)) + \hat{\mathbf{z}}^\ell$$

$$\hat{\mathbf{z}}^{\ell+1} = \text{SW-MSA}(\mathrm{LN}(\mathbf{z}^\ell)) + \mathbf{z}^\ell, \quad \mathbf{z}^{\ell+1} = \mathrm{MLP}(\mathrm{LN}(\hat{\mathbf{z}}^{\ell+1})) + \hat{\mathbf{z}}^{\ell+1}$$

$\mathbf{z}^\ell$은 block $\ell$의 출력, $\hat{\mathbf{z}}^\ell$은 그 안에서 attention을 지난 값이다. W-MSA는 일반 window, SW-MSA는 shifted window의 multi-head self-attention이다. ViT의 식과 비교하면 MSA 자리만 바뀌었다.

shifted window 나누기를 그대로 하면 window 수가 다음처럼 늘고, 일부 window는 $M \times M$보다 작아진다 [@Liu2021].

$$\lceil H_p/M \rceil \times \lceil W_p/M \rceil \;\rightarrow\; (\lceil H_p/M \rceil + 1) \times (\lceil W_p/M \rceil + 1)$$

$\lceil \cdot \rceil$는 올림이다. 작은 window를 $M \times M$으로 padding(패딩)하고 padding을 mask하는 단순한 방법은 window 수가 적을 때 계산이 크게 는다. 2×2 window가 3×3이 되면 2.25배다 [@Liu2021]. Swin은 대신 feature map을 왼쪽 위 방향으로 cyclic shift한 뒤 window로 나눈다 [@Liu2021]. cyclic shift는 `torch.roll`처럼 밀려난 행과 열을 반대쪽으로 다시 넣는 이동이다 [@PyTorch2026t]. 그러면 한 window 안에 원래 feature map에서 이웃하지 않은 여러 조각이 섞일 수 있으므로, masking으로 self-attention을 각 조각 안으로 제한한다 [@Liu2021]. 이렇게 하면 계산하는 window 수가 일반 나누기와 같게 유지된다 [@Liu2021].

![window, shifted window, cyclic shift](../figures/06-03-windows.svg)

그림: 8×8 token, $M = 4$, 이동 2인 예다. 칸의 숫자는 window 번호다. ①은 일반 나누기로 window가 4개다. ②는 경계를 2칸씩 옮긴 나누기로 window가 9개이고 가장자리 window가 작다. ③은 ②의 번호를 그대로 둔 채 feature map을 왼쪽 위로 2칸 cyclic shift한 모습이다. 굵은 선의 window 4개만 계산하고, 한 window 안에서 번호가 다른 칸끼리는 mask로 막는다.

먼저 window 나누기와 window attention을 짠다. 나누기는 공식 구현처럼 `(B, H_p, W_p, C)`를 `view`와 `permute`로 `(window 수 × B, M, M, C)`로 바꾸고, 되돌리기는 그 역순이다 [@Microsoft2026b]. window마다 attention한 결과가, 같은 window끼리만 보게 mask를 건 전체 attention과 같은지 본다. `F.scaled_dot_product_attention`의 bool `attn_mask`는 True인 원소가 attention에 참여한다 [@PyTorch2026p].

```python
import torch
import torch.nn.functional as F

def partition(x, M):                                          # (B, H, W, C) → (B·window 수, M·M, C)
    B, H, W, C = x.shape
    return x.view(B, H // M, M, W // M, M, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, M * M, C)

def reverse(win, M, B, H, W):                                 # partition의 역
    x = win.view(B, H // M, W // M, M, M, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, -1)

torch.manual_seed(0)
B, H, W, C, M = 2, 8, 8, 16, 4
q, k, v = torch.randn(3, B, H, W, C)
print(tuple(partition(q, M).shape), torch.equal(reverse(partition(q, M), M, B, H, W), q))
win = reverse(F.scaled_dot_product_attention(*(partition(t, M) for t in (q, k, v))), M, B, H, W)
wid = (torch.arange(H)[:, None] // M * (W // M) + torch.arange(W) // M).flatten()   # 위치마다 window 번호
same = wid[:, None] == wid[None, :]                           # 같은 window끼리만 True, (HW, HW)
full = F.scaled_dot_product_attention(*(t.reshape(B, H * W, C) for t in (q, k, v)), attn_mask=same)
print((win - full.reshape(B, H, W, C)).abs().max().item(), same.float().mean().item())
```

```text
(8, 16, 16) True
0.0 0.25
```

batch 2의 8×8 격자가 4×4 window 8개, 각 16 token으로 나뉘었고, 되돌리면 원래와 같다. window마다 한 attention과 mask를 건 전체 attention의 최대 차이는 0.0이다. window attention은 같은 window끼리만 True인 mask를 건 전체 attention이다. 코드의 `same`은 token을 행 순서로 늘어놓은 mask라 그대로는 아니지만, token을 window 순서로 다시 늘어놓으면 대각선의 $M^2 \times M^2$ 덩어리만 True인 block-diagonal mask가 된다. mask에서 True인 칸은 25%뿐이다. 전체 attention은 그 나머지 75%도 계산한 뒤 버리지만, window로 나누면 처음부터 계산하지 않는다. 이것이 §4.2의 $2M^2H_pW_pC$다.

이제 공식 구현의 SW-MSA를 그대로 짜고, 원래 좌표에서 shifted window를 직접 나눈 결과와 비교한다. 공식 구현은 `torch.roll(shifts=(−s, −s), dims=(1, 2))`로 cyclic shift한 feature에서 window attention을 하고, 끝나면 `+s`로 되돌린다 [@Microsoft2026b]. `torch.roll`은 tuple로 준 축마다 대응하는 값만큼 cyclic shift한다 [@PyTorch2026t]. mask는 이렇게 만든다. cyclic shift한 좌표의 격자를 세로·가로 각각 `0:−M`, `−M:−s`, `−s:` 세 구간으로 나눠 영역 번호 0~8을 매긴다. window로 나눈 뒤 두 위치의 번호가 다르면 막는다 [@Microsoft2026b]. 공식 구현은 막을 칸에 −100.0을 더하는 float mask를 쓰지만 [@Microsoft2026b], 여기서는 같은 뜻의 bool mask를 쓴다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
H, W, C, M, s = 8, 8, 16, 4, 2                                # 그림 2의 예: window 4 × 4, 이동 2
q, k, v = torch.randn(3, 1, H, W, C)
part = lambda t: t.view(1, H // M, M, W // M, M, -1).permute(0, 1, 3, 2, 4, 5).reshape(-1, M * M, t.shape[-1])
img, slices = torch.zeros(1, H, W, 1), (slice(0, -M), slice(-M, -s), slice(-s, None))
for i, hs in enumerate(slices):                               # 공식 구현의 영역 번호 0~8
    for j, ws in enumerate(slices):
        img[:, hs, ws] = 3 * i + j
ids = part(img)[..., 0]                                       # (window 4개, M·M)
roll = lambda t: part(torch.roll(t, shifts=(-s, -s), dims=(1, 2)))   # 왼쪽 위로 cyclic shift 뒤 나누기
out = F.scaled_dot_product_attention(roll(q), roll(k), roll(v), attn_mask=ids[:, :, None] == ids[:, None, :])
out = out.view(1, H // M, W // M, M, M, C).permute(0, 1, 3, 2, 4, 5).reshape(1, H, W, C)
out = torch.roll(out, shifts=(s, s), dims=(1, 2)).reshape(1, H * W, C)   # 원래 자리로
g = (torch.arange(H) + M - s) // M                            # 원래 좌표에서 shifted window의 행·열 번호 0~2
sid = (g[:, None] * 3 + g[None, :]).flatten()                 # shifted window 3 × 3 = 9개
ref = F.scaled_dot_product_attention(*(t.reshape(1, H * W, C) for t in (q, k, v)), attn_mask=sid[:, None] == sid)
print(ids.shape[0], sid.unique().numel(), (out - ref).abs().max().item())
```

```text
4 9 0.0
```

계산한 window는 4개, 원래 좌표의 shifted window는 9개다. 두 결과의 최대 차이는 0.0이다. cyclic shift한 feature map의 한 window에 섞여 들어온 조각들은 원래 좌표에서는 반대쪽 가장자리끼리라 이웃이 아니고, 영역 번호 mask가 바로 그 쌍을 막는다. 그래서 window 4개만 계산하고도 shifted window 9개를 따로 계산한 것과 같은 결과가 나온다. [`swin_window.py`](../code/part06/06-03-vit-swin/README.md)로 $(H_p, W_p, M, s)$ = (8, 8, 4, 2), (14, 14, 7, 3), (56, 56, 7, 3), (8, 12, 4, 2)와 head 1·3개에서 W-MSA와 SW-MSA를 모두 대조하면 최대 차이는 $3.6 \times 10^{-7}$~$1.3 \times 10^{-6}$으로 float32 반올림 크기였다. 56×56에서는 계산한 window 64개가 shifted window 81개를 대신했다.

shifted window의 효과는 Swin 논문의 비교에 있다. Swin-T에서 shifted window를 쓰면 stage마다 한 가지 나누기만 쓸 때보다 ImageNet-1K top-1이 1.1%p 높았다 [@Liu2021]. cyclic 구현은 단순 padding보다 하드웨어 효율이 높아 Swin-T·S·B 전체를 13%·18%·18% 빠르게 했다 [@Liu2021].

### 4.4 patch merging과 stage

Swin은 [5.2장 §2.2](../part05-architectures/05-02-vgg-resnet.md#22-stage-반으로-줄이고-두-배로-늘린다)의 CNN stage처럼 깊어질수록 격자를 줄이고 channel을 늘린다. 첫 patch merging layer는 이웃한 2×2 patch 묶음마다 feature를 이어 붙여 $4C$차원을 만들고 linear layer를 건다 [@Liu2021]. token 수가 4분의 1로 줄고(해상도 2배 downsampling) 출력 차원은 $2C$로 둔다 [@Liu2021]. 공식 구현은 `x[:, 0::2, 0::2]`, `x[:, 1::2, 0::2]`, `x[:, 0::2, 1::2]`, `x[:, 1::2, 1::2]`를 channel 축으로 이어 붙이고 LayerNorm($4C$) 뒤에 bias(편향) 없는 `Linear(4C, 2C)`를 건다 [@Microsoft2026b].

```python
import torch
from torch import nn

class PatchMerging(nn.Module):                                # 이웃 2 × 2 token을 하나로
    def __init__(self, C):
        super().__init__()
        self.norm, self.reduction = nn.LayerNorm(4 * C), nn.Linear(4 * C, 2 * C, bias=False)

    def forward(self, x):                                     # (B, H, W, C) → (B, H/2, W/2, 2C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))                   # 4C → 2C

torch.manual_seed(0)
x = torch.randn(1, 56, 56, 96)                                # 224 입력, patch 4, C = 96
for C in (96, 192, 384):
    merge = PatchMerging(C)
    x = merge(x)
    print(tuple(x.shape), sum(p.numel() for p in merge.parameters()))
```

```text
(1, 28, 28, 192) 74496
(1, 14, 14, 384) 296448
(1, 7, 7, 768) 1182720
```

56×56×96이 세 번의 merging으로 28×28×192, 14×14×384, 7×7×768이 된다. parameter는 LayerNorm의 $8C$와 Linear의 $4C \cdot 2C = 8C^2$이라 $C = 96$에서 74,496개다. Swin은 patch merging과 block을 반복해 Stage 2·3·4의 출력 해상도가 $H/8 \times W/8$, $H/16 \times W/16$, $H/32 \times W/32$가 된다 [@Liu2021]. Stage 1은 4×4 patch라 $H/4 \times W/4$다 [@Liu2021]. 이 계층 표현은 VGG·ResNet 같은 전형적인 CNN과 같은 feature map 해상도를 가지므로, 여러 vision task의 기존 방법에서 backbone을 쉽게 바꿔 끼울 수 있다 [@Liu2021]. 이렇게 feature map을 말할 때 stride는 kernel을 옮기는 칸 수가 아니라, feature map 한 칸이 입력에서 몇 픽셀 간격으로 놓이는지를 뜻한다. $H/4 \times W/4$이면 stride 4다. stride 4·8·16·32의 feature map을 어떻게 쓰는지는 [6.4장 §2](06-04-backbone-neck-head.md#21-stage-출력과-stride)·[§4](06-04-backbone-neck-head.md#4-neck-크기가-다른-물체와-fpn)에서 본다.

모델 크기는 첫 stage의 channel $C$와 stage별 block 수로 정한다. Swin-T는 $C = 96$·block {2, 2, 6, 2}, Swin-S는 96·{2, 2, 18, 2}, Swin-B는 128·{2, 2, 18, 2}, Swin-L은 192·{2, 2, 18, 2}다 [@Liu2021]. window 크기는 기본값이 $M = 7$이고, head 하나의 query(쿼리) 차원 32와 MLP 확장 비율 4는 모든 실험에서 같다 [@Liu2021]. 공식 구현의 기본 설정은 Swin-T와 같은 `embed_dim=96`, `depths=[2, 2, 6, 2]`, `num_heads=[3, 6, 12, 24]`, `window_size=7`이다 [@Microsoft2026b]. stage마다 head 수를 두 배로 늘려 head 하나의 차원을 $96/3 = 32$로 유지하는 셈이다. 마지막 stage의 7×7 격자에서 window가 하나뿐이면 W-MSA는 전역 attention과 같다. 공식 구현도 입력 해상도가 window 크기 이하이면 window로 나누지 않고 이동량을 0으로 둔다 [@Microsoft2026b]. classification에는 마지막 stage 출력을 global average pooling(GAP, 전역 평균 풀링)한 뒤 linear classifier를 둔다 [@Liu2021].

### 4.5 relative position bias

Swin은 입력에 position embedding을 더하는 대신 attention score에 상대 위치에 따른 값을 더한다. head마다 relative position bias $\mathbf{B} \in \mathbb{R}^{M^2 \times M^2}$를 유사도에 더하는 것이다 [@Liu2021].

$$\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{SoftMax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}} + \mathbf{B}\right)\mathbf{V}$$

$\mathbf{Q}$·$\mathbf{K}$·$\mathbf{V}$는 window 하나의 `(M², d)` query·key(키)·value(값)이고 $d$는 query·key 차원이다 [@Liu2021]. window 안 두 위치의 상대 위치는 축마다 $-M + 1$부터 $M - 1$까지이므로, $(2M - 1) \times (2M - 1)$ 크기의 작은 표를 parameter로 두고 $\mathbf{B}$의 값은 그 표에서 꺼낸다 [@Liu2021]. 공식 구현은 이 표를 `((2M − 1)(2M − 1), head 수)` parameter로 둔다 [@Microsoft2026b]. 그리고 두 위치의 상대 좌표로 만든 index로 `(M², M²)` bias를 꺼내 head마다 attention logit(로짓)에 더한다 [@Microsoft2026b]. $M = 7$이면 표는 169칸이다. `swin_window.py`로 index를 만들어 보면 169칸이 모두 쓰이고, 상대 위치가 같은 쌍은 모두 같은 칸을 가리켰다.

relative position bias를 쓴 Swin-T는 position 정보가 없을 때보다 ImageNet-1K top-1이 1.2%p, absolute position embedding을 쓸 때보다 0.8%p 높았다 [@Liu2021]. position 정보가 없는 모델에 ViT처럼 absolute position embedding만 더하면 classification은 0.4%p 올랐지만 detection과 segmentation은 떨어졌다 [@Liu2021]. relative position bias에 absolute position embedding을 더 더하면 classification은 같고 detection과 segmentation은 낮아져, Swin 구현은 이것을 쓰지 않는다 [@Liu2021]. Liu 등은 ViT·DeiT가 classification에서 translation invariance(이동 불변)를 버렸지만, 어느 정도의 translation invariance를 북돋는 inductive bias(§3.1)가 범용 vision 모델, 특히 dense prediction에서 여전히 낫다고 해석한다 [@Liu2021].

### 4.6 결과는 조건과 함께

Swin 논문의 대표 결과를 조건과 함께 적는다. ImageNet-1K만으로 학습한 224 입력에서 Swin-T는 top-1 81.3%로 DeiT-S의 79.8%보다 1.5%p 높았다 [@Liu2021]. 두 모델의 크기와 계산량은 Swin-T 29M·4.5G FLOPs, DeiT-S 22M·4.6G FLOPs다 [@Liu2021]. FLOPs는 [5.2장 「헷갈리기 쉬운 점」](../part05-architectures/05-02-vgg-resnet.md#헷갈리기-쉬운-점)에서 본 multiply-add 수로 센 계산량이고, 14.1장에서 다시 본다.

dense prediction에서는 계층형 feature map이 차이를 만든다. Swin과 ResNe(X)t는 계층형 feature map 덕에 여러 detection framework에 바로 쓸 수 있지만, DeiT는 단일 해상도 feature map만 내서 바로 쓸 수 없어 저자들은 논문이 deconvolution layer라 부르는 layer로 계층 feature map을 만들어 비교했다 [@Liu2021]. deconvolution이라는 이름이 여러 계산을 가리킨다는 것은 [5.1장 §4.5](../part05-architectures/05-01-cnn.md#45-transposed-convolution과-upsampling-심화)에서 보았다. COCO detection에서 Swin-T는 네 detection framework 모두에서 ResNet-50보다 bounding box(경계 상자)로 잰 average precision(AP, 평균 정밀도)이 3.4~4.2 높았다 [@Liu2021]. detection의 AP는 [6.6장](06-06-detection-evaluation.md#3-detection의-ap)에서 정의한다. detection framework의 하나인 Cascade Mask R-CNN에서 Swin-T는 DeiT-S보다 box AP가 2.5 높고 inference(추론)가 초당 처리하는 이미지 수인 frames per second(FPS)로 15.3 대 10.4로 빨랐는데, 저자들은 DeiT가 느린 주된 까닭을 입력 이미지 크기에 제곱인 복잡도로 본다 [@Liu2021].

> **핵심** Swin은 $M \times M$ window 안에서만 attention해 attention 곱셈을 token 수에 선형으로 만들고, 이어지는 block에서 window를 $\lfloor M/2 \rfloor$칸 옮겨 window 사이를 잇는다. shifted window는 cyclic shift와 영역 번호 mask로 계산해 window 수를 늘리지 않는다. patch merging으로 stride 4·8·16·32의 계층형 feature map을 내므로 CNN backbone 자리에 그대로 들어간다.

## 5. CNN·ViT·Swin 비교

세 구조를 같은 물음으로 나란히 놓는다. 성능 수치는 조건이 달라 표에 넣지 않았다.

| 물음 | CNN(ResNet 등) | ViT | Swin |
|---|---|---|---|
| 구조에 넣은 이미지 가정 | 모든 layer에 locality·2차원 이웃·translation equivariance | patch 자르기와 해상도를 바꿀 때의 position embedding 조절뿐 | window 안의 locality, 계층(patch merging), 상대 위치 bias(§4의 부품을 이 장이 묶은 것) |
| 첫 layer가 보는 범위 | kernel 크기(예: 3×3)에서 layer마다 넓어진다 | 모든 token(전역) | $M \times M$ window. 다음 block의 shifted window로 이웃 window와 이어진다 |
| 한 변이 두 배일 때 계산 | 위치 수에 비례해 4배([5.1장 §4.4](../part05-architectures/05-01-cnn.md#44-곱셈-수)) | attention 곱셈 약 16배 | window attention 곱셈 4배 |
| feature map | stage마다 해상도를 줄이는 계층 | 단일 해상도(patch 16이면 stride 16) | stride 4·8·16·32의 계층 |
| backbone으로 쓰기 | 그대로 | 계층 feature map을 따로 만들어야 한다 | CNN backbone 자리에 그대로 |
| 데이터가 적을 때 | 구조의 가정이 돕는다 | 큰 pre-training이나 강한 augmentation이 필요하다 | 이 장에 작은 데이터 비교는 없다. ImageNet-1K만으로 학습할 때 DeiT의 augmentation·regularization 대부분을 썼다 |

Swin의 ImageNet-1K 학습은 AdamW 300 epoch, cosine annealing([4.5장 §5.2](../part04-deep-learning/04-05-optimizers-learning-rate.md#52-step-decay와-cosine)), warmup(워밍업) 20 epoch, batch 1024, learning rate 0.001, weight decay 0.05였고, DeiT의 augmentation과 regularization을 대부분 쓰되 성능을 높이지 않은 두 기법은 뺐다 [@Liu2021]. 표의 마지막 행 Swin 칸이 이것이다.

> **핵심** CNN은 이미지의 가정을 모든 layer에 넣고, ViT는 거의 넣지 않고 데이터에서 배우며, Swin은 window와 계층으로 그 가운데에 선다. 고르는 기준은 데이터의 양, 입력 해상도, 그리고 detection·segmentation처럼 여러 해상도의 feature map이 필요한가다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| class token과 global average pooling | class token은 열 맨 앞에 붙인 학습하는 vector이고, 그 자리의 출력이 head로 간다. GAP는 patch token 출력의 평균을 head에 넣는다. ViT 부록은 둘이 비슷하게 잘 동작하며, 처음 GAP가 나빴던 것은 필요한 learning rate가 달랐기 때문이라고 쓴다. ViT 공식 구현은 둘을 설정으로 고르고, Swin은 GAP를 쓴다 |
| patch 크기와 window 크기 | patch 크기 $P$는 token 하나가 덮는 픽셀 수다(Swin은 4×4 픽셀). window 크기 $M$은 attention을 함께 하는 token의 수다(7×7 token). Swin 첫 stage의 window 하나는 28×28 픽셀을 덮는다 |
| ViT-B/16의 16 | Base 변형은 block과 head가 모두 12개라 이름의 숫자를 그런 개수로 읽기 쉽다. 16은 §1.2에서 본 patch 한 변이다 |
| position embedding과 relative position bias | ViT의 position embedding은 입력 token에 더하는 위치마다의 vector이고, 행 수가 token 수와 같다. Swin의 relative position bias는 attention score에 더하는 값이고, 두 위치의 상대 위치로 꺼내므로 window 안 어디서나 같은 표를 쓴다 |
| window와 convolution kernel | 둘 다 작은 영역만 보지만, kernel의 weight는 학습한 뒤 고정이고 창을 stride만큼씩 옮긴다. window attention의 attention weight(softmax로 낸 비중)는 입력에 따라 매번 계산되고(projection weight는 학습한 뒤 고정), window는 겹치지 않게 나눈다. 그래서 window 경계의 token은 옆 window를 못 보고, shifted window가 그것을 잇는다 |
| 「ViT가 CNN보다 낫다」 | 1,400만~3억 장(ImageNet-21k·JFT-300M)으로 pre-training했을 때의 결과다. ImageNet만으로 training from scratch하면 강한 regularization 없이는 ResNet보다 낮았다. 이 장의 MNIST 측정에서는 세 train 크기 모두 CNN이 앞섰지만, 크기와 학습 길이가 다른 「이 설정에서」의 비교다 |

class token과 GAP의 비교는 ViT 부록의 그림에 있다 [@Dosovitskiy2021]. 공식 구현은 classifier 설정이 'token'이면 출력의 첫 위치를, 'gap'이면 token 평균을 쓴다 [@Google2026l]. Swin 논문도 GAP가 class token을 더 두는 것만큼 정확했다고 쓴다 [@Liu2021].

> **표준과 관례** 기호는 문서마다 다르다. ViT 논문은 patch 크기를 $P$, head 수를 $k$, hidden 크기를 $D$로 쓰고 [@Dosovitskiy2021], Swin 논문은 patch 격자를 $h \times w$, channel을 $C$, window를 $M$으로 쓴다 [@Liu2021]. 이 장은 head 수를 $n_h$, Swin의 $h \times w$를 $H_p \times W_p$로 바꿔 썼다. 이름도 다르다. 이 장의 classification token을 ViT 논문은 `[class]` token, DeiT 논문은 class token, BERT는 `[CLS]`라 부른다. position embedding은 [5.6장](../part05-architectures/05-06-transformer.md)의 learned positional embedding이다. Swin의 W-MSA·SW-MSA는 각각 일반 window와 shifted window의 multi-head self-attention이다.

## 정리

- ViT는 [5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)의 patch embedding 열 앞에 class token을 붙이고, 학습하는 1차원 position embedding을 더해 pre-norm Transformer block을 쌓은 뒤, 마지막 LayerNorm을 지난 class token 자리의 출력에 head를 단다. ViT-B/16은 `(B, 3, 224, 224)` → `(B, 196, 768)` → `(B, 197, 768)` → `(B, 1000)`이고, 부품마다 센 parameter는 head를 빼고 85,798,656개로 논문의 86M과 맞는다. 그 99.1%가 block이다.
- 좋은 점은 NLP의 Transformer와 구현을 거의 그대로 쓴다는 것과 큰 데이터에서의 성능이다. ViT-B/16의 ImageNet top-1은 ImageNet pre-training 77.91%에서 JFT-300M pre-training 84.15%로 올랐고, 계산량을 맞춘 비교에서 ResNet보다 약 2~4배 적은 계산으로 같은 성능을 냈다.
- ViT는 2차원 구조를 patch 자르기와 position embedding 조절에만 쓴다. 그래서 데이터가 적으면 비슷한 크기의 ResNet보다 낮았고, DeiT는 같은 구조에 강한 augmentation과 regularization으로 ImageNet만으로 학습했다. 이 장의 MNIST 측정에서는 train 2,000·10,000·55,000장 모두 다섯 seed에서 CNN이 ViT보다 test accuracy가 높았고, 차이는 train이 클수록 줄었다(seed마다 0.0883~0.1379에서 0.0188~0.0375로). parameter 수와 학습 길이가 다른 「이 설정에서」의 결과다.
- 해상도를 두 배로 하면 token이 4배, score와 가중합 곱셈이 약 16배다. 학습한 position embedding은 새 격자로 interpolation하는데, 이웃끼리 상관이 없는 무작위 표에서는 bilinear interpolation이 vector의 평균 norm을 0.648배로 줄였고 bicubic은 0.863배로 덜 줄였다.
- Swin은 $M \times M$ window 안에서만 attention해 attention 항을 $2(H_pW_p)^2C$에서 $2M^2H_pW_pC$로 바꾼다. 56×56, $C = 96$, $M = 7$에서 64분의 1이다. 이어지는 block에서 window를 $\lfloor M/2 \rfloor$칸 옮겨 window 사이를 잇고, cyclic shift와 영역 번호 mask로 window 수를 늘리지 않는다. 직접 짠 SW-MSA는 shifted window를 따로 계산한 결과와 본문의 8×8 예에서 최대 차이 0.0이었고, 다른 입력과 크기·head 수에서도 float32 반올림 크기였다.
- patch merging은 2×2 token을 이어 붙여 $4C$를 $2C$로 줄이고, Swin은 stride 4·8·16·32의 계층형 feature map을 내 CNN backbone 자리에 들어간다. relative position bias는 window 안 상대 위치 $(2M - 1)^2$가지마다 head별 값을 attention score에 더한다.

## 확인 문제

1. 224×224 이미지를 patch 14로 자르면 ViT의 token은 class token을 포함해 몇 개인가? ViT-H/14의 이름에서 14는 무엇인가?
2. ViT-B/16의 입력을 224에서 448로 바꾸면 block 하나의 score와 가중합 곱셈은 약 몇 배가 되나? 같은 변화에서 Swin의 window attention 항은 몇 배가 되나?
3. Swin-T 첫 stage($H_p = W_p = 56$, $C = 96$, $M = 7$)에서 $\Omega(\mathrm{MSA})$와 $\Omega(\text{W-MSA})$의 두 항 가운데 어느 항이 얼마나 줄어드나?
4. Swin이 window를 옮기지 않고 모든 block에서 같은 window 나누기를 쓰면 무엇을 못 하게 되나? cyclic shift를 쓰지 않고 shifted window를 그대로 계산하면 무엇이 늘어나나?
5. 이 장의 MNIST 측정에서 데이터가 적을 때 CNN이 ViT보다 test accuracy가 높았다. 이 결과로 「작은 데이터에서는 CNN이 ViT보다 낫다」고 말할 수 있나? 무엇이 다른가?

<details>
<summary>답</summary>

1. patch가 $224 \cdot 224 / 14^2 = 16 \cdot 16 = 256$개이고 class token을 더해 257개다. 14는 patch 한 변의 픽셀 수다(ViT-L/16의 16과 같은 뜻). patch가 작을수록 token이 많아 계산이 크다.
2. token이 $196 \to 784$로 4배라 score와 가중합 $2T^2D$는 약 16배다. class token을 넣으면 $T = 197 \to 785$라 15.88배다(§3.5). Swin의 window attention 항 $2M^2H_pW_pC$는 $H_pW_p$에 비례하므로 4배다.
3. projection 항 $4H_pW_pC^2$는 두 식에 같다(115,605,504). attention 항은 다음처럼 64분의 1로 준다.

    $$2(H_pW_p)^2C = 1{,}888{,}223{,}232$$

    $$2M^2H_pW_pC = 29{,}503{,}488$$

    배율은 $H_pW_p / M^2 = 3136 / 49 = 64$다. MSA module 전체는 13.8분의 1이 된다.
4. 같은 나누기만 쓰면 window 사이에 연결이 없어, 같은 stage 안에서는 한 window의 token이 몇 block을 지나도 옆 window의 token을 볼 수 없다. Swin 논문은 이것이 모델링 능력을 제한한다고 쓰고, shifted window가 Swin-T의 ImageNet-1K top-1을 1.1%p 높였다. 옮긴 window를 그대로 계산하면 window 수가 다음처럼 늘고 일부는 작아진다.

    $$\lceil H_p/M \rceil \times \lceil W_p/M \rceil \;\rightarrow\; (\lceil H_p/M \rceil + 1) \times (\lceil W_p/M \rceil + 1)$$

    작은 window를 채우는 방법은 2×2 → 3×3에서 계산이 2.25배다. cyclic shift는 window 수를 그대로 두고 mask로 같은 결과를 낸다.
5. 할 수 없다. 이 장의 결론은 「이 설정에서」로 한정된다. 두 모델은 parameter 수가 약 10배 다르고(20,490 대 205,066), learning rate·epoch를 모델마다 고르지 않았으며, 55,000장은 3 epoch만 학습했다. ViT에 DeiT 같은 augmentation도 쓰지 않았다. 데이터도 28×28 흑백 숫자 하나다. 작은 데이터에서 inductive bias가 돕는다는 해석은 Dosovitskiy 등이 JFT 부분집합 실험으로 뒷받침한 직관이고, DeiT는 같은 ViT 구조를 학습 방법으로 ImageNet만으로 끌어올렸다. 모델 크기를 맞추거나 학습 설정을 모델마다 고른 비교가 더 필요하다.

</details>

## 더 읽을거리

- [@Dosovitskiy2021] §3의 ViT 식 1~4와 inductive bias 문단, §4의 데이터 크기별 결과(그림 3·4, 표 2·5)와 attention distance(그림 7), 부록 D.3·D.4의 class token과 GAP, position embedding 비교가 있다
- [@Touvron2021] DeiT. ViT와 같은 구조를 ImageNet만으로 학습한 방법, 해상도를 바꿀 때 bicubic interpolation을 쓰는 까닭, distillation token이 있다
- [@Liu2021] Swin Transformer. §3의 patch merging, window attention의 복잡도 식, shifted window와 cyclic shift(그림 2·4), relative position bias, 표 4의 ablation이 있다
- [@Microsoft2026b] Swin 공식 구현 `models/swin_transformer.py`. `window_partition`, SW-MSA mask, `PatchMerging`, relative position index를 코드로 볼 수 있다
- [@Google2026l] ViT 공식 구현. class token과 position embedding의 초기화, position embedding interpolation 함수 `interpolate_posembed`가 있다
