# 5.6 Transformer block

> **수준** L3 · **선수** [4.6 regularization과 normalization](../part04-deep-learning/04-06-regularization-normalization.md), [5.2 대표 CNN: VGG에서 ResNet까지](05-02-vgg-resnet.md), [5.5 attention](05-05-attention.md) · **이 장의 질문** Transformer 한 층은 무엇으로 이뤄지나? 위치 정보는 어떻게 넣나?

## 한눈에

- Transformer block은 sublayer 둘, 곧 multi-head self-attention과 feed-forward network(FFN)를 각각 residual connection(잔차 연결)과 layer normalization(LayerNorm, 층 정규화)으로 감싼 것이다. 입력과 출력이 같은 `(B, T, D)`라서 block을 몇 개든 그대로 쌓을 수 있다. 원 논문의 encoder(인코더)는 이 block을 6개 쌓았다.
- FFN은 위치마다 같은 weight(가중치)로 거는 2층 network다. 원 논문은 `D = 512`, 안쪽 크기 $d_{\text{ff}} = 2048$과 rectified linear unit(ReLU)을 썼고, GPT와 BERT는 Gaussian error linear unit(GELU)을 썼다. FFN을 `(B, T, D)` 전체에 한 번 건 결과와 위치마다 따로 건 결과는 최대 차이 0.0으로 같았다.
- LayerNorm을 덧셈 뒤에 두면 post-norm, sublayer 앞에 두면 pre-norm이다. pre-norm은 덧셈 경로에 normalization(정규화)이 없어, 학습 전 block 출력의 norm(노름)이 12개 block을 지나며 평균 8.25에서 11.7로 커졌다. 그래서 쌓은 block 뒤에 LayerNorm을 하나 더 둔다. Xiong 등은 단순화한 조건에서 post-norm의 출력 쪽 gradient(기울기)가 크다는 것을 warmup(워밍업)이 필요한 까닭의 하나로 분석했다.
- attention과 FFN은 위치를 보지 않는다. mask(마스크) 없는 block에 행 순서를 바꾼 입력을 넣으면 출력도 같은 순서로 바뀔 뿐이라(최대 차이 $4.8 \times 10^{-7}$), 위치 정보를 따로 넣어야 한다. 원 논문은 sine·cosine으로 만든 positional encoding(위치 인코딩)을 embedding(임베딩)에 더했고, GPT와 BERT는 위치마다 학습하는 표를 썼다. 학습하는 표는 행 수가 곧 받을 수 있는 최대 길이다.
- block 하나의 parameter(파라미터)는 $d_{\text{ff}} = 4D$일 때 $12D^2 + 13D$개, 곧 약 $12D^2$개다. `D = 512`이면 3,152,384개로 PyTorch `nn.TransformerEncoderLayer`가 센 수와 같다. SmolLM2의 layer(층) 하나에 든 tensor(텐서) 9개는 원래 block의 attention projection(투영) 넷, FFN, normalization 둘에 대응한다.

## 1. block 한 장의 그림

[5.5장](05-05-attention.md)에서 attention 한 번을 계산했다. 이 장은 그것을 부품 삼아 Transformer의 한 층을 조립한다.

Vaswani 등의 원 논문에서 encoder는 똑같은 layer $N = 6$개를 쌓은 것이다 [@Vaswani2017]. 각 layer는 sub-layer 둘로 이뤄진다. 첫째는 [5.5장 §6](05-05-attention.md#6-multi-head-attention)의 multi-head self-attention이고, 둘째는 위치마다 따로 적용하는 단순한 fully connected feed-forward network다 [@Vaswani2017]. 두 sub-layer는 각각 residual connection으로 감싸고 그 뒤에 layer normalization을 둔다 [@Vaswani2017]. 곧 sub-layer마다의 출력은 다음과 같다 [@Vaswani2017].

$$\mathrm{LayerNorm}(\mathbf{x} + \mathrm{Sublayer}(\mathbf{x}))$$

$\mathrm{Sublayer}(\mathbf{x})$는 그 sub-layer가 구현한 함수, 곧 attention이나 FFN이다 [@Vaswani2017]. $\mathbf{x}$는 sub-layer의 입력이고, 위치 하나로 보면 `D`차원 vector(벡터)다. residual connection으로 더할 수 있도록 원 논문은 모델 안의 모든 sub-layer와 embedding layer(임베딩 층)의 출력 차원을 $d_{\text{model}} = 512$로 맞췄다 [@Vaswani2017]. $d_{\text{model}}$은 이 책의 `D`다. decoder(디코더)도 같은 layer 6개를 쌓되 encoder 출력에 attention하는 셋째 sub-layer를 더한다 [@Vaswani2017]. 그 구조는 [5.7장 §1.1](05-07-encoder-decoder.md#11-원래-transformer의-encoder와-decoder)에서 본다.

이 책은 이 layer 하나를 Transformer block이라 부르고, 그 안의 attention과 FFN을 sublayer라 부른다. Xiong 등도 Transformer layer를 vector의 sequence(시퀀스) 하나를 받아 같은 shape의 새 vector sequence를 내는 것으로 정리한다 [@Xiong2020]. 입력과 출력이 같은 `(B, T, D)`이므로 block의 출력을 다음 block의 입력으로 그대로 넣을 수 있다. 그래서 block 수 $L$은 모델을 키우는 축 하나가 된다. 이 책에서 Transformer는 이 block을 쌓아 만든 모델 구조 전체를 가리킨다.

![post-norm block과 pre-norm block](../figures/05-06-blocks.svg)

그림: 위에서 아래로 계산한다. 가운데 줄에서 갈라져 왼쪽 세로선을 따라 ⊕로 들어가는 길이 residual connection이다. ①이 원 논문의 block으로, 덧셈 뒤에 LayerNorm이 있다. ②는 LayerNorm을 sublayer 앞으로 옮긴 꼴로 §4에서 본다.

PyTorch의 `nn.TransformerEncoderLayer`가 이 block이다. PyTorch 문서는 이 layer도 [5.5장 §6.2](05-05-attention.md#62-shape를-따라가기)의 `nn.MultiheadAttention`처럼 원래 구조의 참고 구현으로 소개한다 [@PyTorch2026q]. 부품과 shape를 본다.

```python
import torch
from torch import nn

torch.manual_seed(0)
layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True)
print([name for name, _ in layer.named_children()])
x = torch.randn(2, 10, 512)                                # (B, T, D)
stack = nn.TransformerEncoder(layer, num_layers=6)         # layer 6개를 쌓는다
print(tuple(layer(x).shape), tuple(stack(x).shape))
w = [blk.linear1.weight for blk in stack.layers]
print(all(torch.equal(w[0], wi) for wi in w), any(wi is layer.linear1.weight for wi in w))
```

```text
['self_attn', 'linear1', 'dropout', 'linear2', 'norm1', 'norm2', 'dropout1', 'dropout2']
(2, 10, 512) (2, 10, 512)
True False
```

자식 module은 self-attention(`self_attn`), FFN의 두 fully connected layer(완전 연결 층)인 `linear1`·`linear2`, LayerNorm 둘(`norm1`·`norm2`), dropout(드롭아웃) 셋이다. 입력 `(2, 10, 512)`는 block 하나를 지나도, 6개를 쌓은 `nn.TransformerEncoder`를 지나도 `(2, 10, 512)`다. `nn.TransformerEncoder`는 encoder layer $N$개를 쌓은 것이다 [@PyTorch2026q]. 셋째 줄은 쌓는 방식을 보여 준다. 6개 layer의 `linear1.weight`는 값이 모두 같고, 넘겨준 `layer`의 weight와는 다른 객체다. 넘겨준 layer를 복사해 쌓은 것이다. PyTorch 문서도 이 module의 모든 layer가 같은 parameter로 초기화되므로 만든 뒤에 layer를 직접 초기화하라고 권한다 [@PyTorch2026q]. §4.4의 측정은 그래서 layer를 하나씩 따로 만든다.

이름이 비슷한 transformers는 [2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)에서 쓴 Python 라이브러리의 이름이다. Transformer는 구조의 이름이고, 둘은 대소문자 하나로 갈린다([2.6장의 헷갈리기 쉬운 점](../part02-math-and-tools/02-06-dev-environment.md#헷갈리기-쉬운-점)).

> **핵심** Transformer block은 multi-head self-attention과 FFN을 각각 residual connection과 LayerNorm으로 감싼 것이다. 입력과 출력이 같은 `(B, T, D)`라 block을 그대로 쌓을 수 있고, 원 논문의 encoder는 6개를 쌓았다.

## 2. position-wise feed-forward network

### 2.1 위치마다 거는 2층 network

attention의 출력은 위치마다 value(값)의 weighted average(가중 평균)다([5.5장 §2.1](05-05-attention.md#21-정의)). attention이 위치 사이에서 정보를 모은다면, FFN은 위치마다 그 vector를 따로 바꾼다. Vaswani 등은 encoder와 decoder의 각 layer에 attention sub-layer 말고도 fully connected feed-forward network를 두고, 이 network를 각 위치에 따로, 똑같이 적용한다고 쓴다 [@Vaswani2017]. 두 linear 변환 사이에 ReLU activation을 둔 것이다 [@Vaswani2017]. 이 책의 표기로 쓰면 다음과 같다.

$$\mathrm{FFN}(\mathbf{x}) = \mathbf{W}_2\,\phi(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$$

$\mathbf{x}$는 위치 하나의 `D`차원 vector, $\mathbf{W}_1$은 `(d_ff, D)`, $\mathbf{b}_1$은 길이 $d_{\text{ff}}$, $\mathbf{W}_2$는 `(D, d_ff)`, $\mathbf{b}_2$는 길이 `D`다. $\phi$는 activation function(활성화 함수)이고 원 논문에서는 ReLU다. $d_{\text{ff}}$는 안쪽 layer의 크기다. weight는 [4.2장 §2](../part04-deep-learning/04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 `nn.Linear`와 같은 `(out, in)` 모양이고, 코드로는 `phi(X @ W1.T + b1) @ W2.T + b2`다. 곧 hidden layer(은닉층)가 하나인 [4.2장 §4.1](../part04-deep-learning/04-02-neurons-mlp.md#41-식과-이름)의 multilayer perceptron(MLP, 다층 퍼셉트론)이다. 원 논문은 같은 식을 행 vector로 $\max(0, \mathbf{x}\mathbf{W}_1 + \mathbf{b}_1)\mathbf{W}_2 + \mathbf{b}_2$로 쓴다 [@Vaswani2017]. 원 논문의 $\mathbf{W}_1$은 이 책의 $\mathbf{W}_1$의 transpose(전치)다.

두 linear 변환은 위치끼리는 같지만 layer마다 다른 parameter를 쓴다 [@Vaswani2017]. 원 논문의 크기는 입력과 출력이 $d_{\text{model}} = 512$, 안쪽 layer가 $d_{\text{ff}} = 2048$이다 [@Vaswani2017]. 이름의 position-wise는 위치마다라는 뜻이다. attention은 한 위치의 출력을 만들 때 다른 위치를 보지만, FFN은 위치 $t$의 출력을 위치 $t$의 입력만으로 만든다.

### 2.2 위치마다 같은 weight

FFN을 `(B, T, D)` 전체에 한 번 거는 것과 위치마다 따로 거는 것이 같은지 확인한다. Vaswani 등은 이 network를 kernel(커널) 크기 1인 convolution(합성곱) 두 개로도 기술할 수 있다고 쓴다 [@Vaswani2017]. [5.2장 §2.3](05-02-vgg-resnet.md#23-11-convolution과-global-average-pooling)에서 1×1 convolution이 위치마다 같은 fully connected layer를 거는 것과 같다고 본 것과 같은 이야기를 1차원 sequence에서 하는 셈이다.

```python
import torch
from torch import nn

torch.manual_seed(0)
D, d_ff = 8, 32
ffn = nn.Sequential(nn.Linear(D, d_ff), nn.GELU(), nn.Linear(d_ff, D))   # 위치마다 거는 2층 network
X = torch.randn(2, 5, D)                                   # (B, T, D)
Y = ffn(X)
one_by_one = torch.stack([ffn(X[:, t]) for t in range(5)], dim=1)   # 위치를 하나씩 넣는다
conv1, conv2 = nn.Conv1d(D, d_ff, 1), nn.Conv1d(d_ff, D, 1)       # kernel 크기 1인 convolution 둘
with torch.no_grad():
    for conv, lin in ((conv1, ffn[0]), (conv2, ffn[2])):
        conv.weight.copy_(lin.weight[:, :, None])          # (out, in) → (out, in, 1)
        conv.bias.copy_(lin.bias)
Z = conv2(nn.functional.gelu(conv1(X.transpose(1, 2)))).transpose(1, 2)   # Conv1d는 (B, D, T)를 받는다
print(tuple(Y.shape), (Y - one_by_one).abs().max().item(), (Y - Z).abs().max().item())
print(sum(p.numel() for p in ffn.parameters()), 2 * D * d_ff + d_ff + D)
```

```text
(2, 5, 8) 0.0 8.940696716308594e-08
552 552
```

출력은 입력과 같은 `(2, 5, 8)`이다. 위치를 하나씩 넣은 결과와의 최대 차이는 0.0이고, 같은 weight를 옮겨 담은 kernel 크기 1의 `nn.Conv1d` 둘과는 $8.9 \times 10^{-8}$ 차이다. `nn.Conv1d`는 channel(채널) 축이 가운데인 `(B, D, T)`를 받으므로 transpose해서 넣고 다시 돌렸다. parameter는 $\mathbf{W}_1$의 $D \cdot d_{\text{ff}}$개, $\mathbf{b}_1$의 $d_{\text{ff}}$개, $\mathbf{W}_2$의 $d_{\text{ff}} \cdot D$개, $\mathbf{b}_2$의 `D`개를 더한 다음 수다.

$$2Dd_{\text{ff}} + d_{\text{ff}} + D$$

`D = 8`, $d_{\text{ff}} = 32$이면 $512 + 32 + 8 = 552$개로 코드가 센 수와 같다. 위치마다 같은 weight를 쓰므로 이 수는 길이 $T$와 상관없다. 길이가 5이든 1000이든 FFN의 weight는 같은 552개다. [5.1장 §1](05-01-cnn.md#1-이미지에-fully-connected-layer를-쓰면)에서 convolution이 kernel 하나를 모든 위치에 쓰던 parameter sharing(파라미터 공유)을 sequence의 위치에 적용한 것이다.

### 2.3 크기와 activation function

FFN의 안쪽 크기 $d_{\text{ff}}$는 모델마다 정한다. 대표 모델의 설정을 본다. GPT는 12개 layer의 Transformer(768차원 state, attention head 12개)이고 position-wise feed-forward network의 안쪽 state를 3072차원으로 썼다 [@Radford2018]. BERT는 모든 경우에 feed-forward 크기를 hidden 크기 $H$의 4배로 두었다 [@Devlin2019]. BERT 논문의 $H$는 이 책의 `D`로, 768이면 3072, 1024이면 4096이다 [@Devlin2019]. PyTorch `nn.TransformerEncoderLayer`의 `dim_feedforward`는 feedforward network의 차원이고 기본값이 2048이다 [@PyTorch2026q]. SmolLM2-135M의 `config.json`에는 `hidden_size` 576, `intermediate_size` 1536이 적혀 있다 [@HuggingFace2025].

activation function도 모델마다 다르다. 원 논문은 ReLU를 썼고(§2.1), GPT는 GELU를 썼다 [@Radford2018]. BERT는 GPT를 따라 표준 ReLU 대신 GELU를 쓴다 [@Devlin2019]. GELU는 [4.2장 §3.3](../part04-deep-learning/04-02-neurons-mlp.md#33-gelu와-output-layer)에서 본 $z\Phi(z)$로, ReLU와 비슷하지만 0 근처에서 매끄럽다. Transformer block에서 activation function이 들어가는 곳은 FFN의 안쪽뿐이다. transformers 라이브러리의 BERT 설정도 기본값으로 `intermediate_size` 3072와 `hidden_act` "gelu"를 둔다 [@HuggingFace2026m]. PyTorch의 `nn.TransformerEncoderLayer`는 `activation` 인자의 기본값이 relu이고, 문자열 "relu"나 "gelu" 또는 단항 callable을 줄 수 있다 [@PyTorch2026q].

| 모델·구현 | `D` | $d_{\text{ff}}$ | activation function |
|---|---|---|---|
| Vaswani 등 base | 512 | 2048 | ReLU |
| GPT | 768 | 3072 | GELU |
| BERT | 768·1024 | 3072·4096(= $4D$) | GELU |
| PyTorch `nn.TransformerEncoderLayer` | 인자로 받는다 | 기본값 2048 | 기본값 ReLU |
| SmolLM2-135M | 576 | 1536 | sigmoid linear unit(SiLU), matrix(행렬) 셋(§6.2) |

> **표준과 관례** $d_{\text{ff}} = 4D$는 원 논문(512·2048), GPT(768·3072), BERT(768·3072와 1024·4096)의 설정이 같은 데서 나온 관례값이다. 이 책은 이것을 정의가 아니라 흔한 출발값으로 다룬다. SmolLM2-135M은 576과 1536으로 약 2.67배이고 FFN에 matrix를 셋 쓴다(§6.2). PyTorch의 `dim_feedforward` 기본값 2048은 `D`와 상관없이 고정된 수라서, `d_model`을 바꾸면 비율도 바뀐다.

> **핵심** FFN은 hidden layer 하나인 MLP를 위치마다 같은 weight로 건 것이고, kernel 크기 1인 convolution 둘과 같다. parameter는 $2Dd_{\text{ff}} + d_{\text{ff}} + D$개로 길이와 상관없다. $d_{\text{ff}} = 4D$와 ReLU·GELU는 모델마다 고른 설정이다.

## 3. residual connection·LayerNorm·dropout

block을 감싸는 세 부품은 모두 앞 장에서 보았다. 이 절은 block 안에서의 자리만 본다.

**residual connection.** [5.2장 §4.1](05-02-vgg-resnet.md#41-입력을-출력에-더한다)에서 residual connection은 layer 몇 개의 출력 $\mathcal{F}(\mathbf{x})$에 그 입력 $\mathbf{x}$를 그대로 더하는 것이었다. Transformer block에서는 $\mathcal{F}$ 자리에 attention이나 FFN이 들어간다. 더하려면 sublayer의 출력이 입력과 같은 크기여야 하므로, 원 논문은 모든 sub-layer와 embedding의 출력 차원을 512로 맞췄다(§1). 덧셈 뒤에 다른 연산이 없으면 그 덧셈의 Jacobian(야코비 행렬)에 identity matrix(단위 행렬) $\mathbf{I}$가 더해진다는 것([5.2장 §4.2](05-02-vgg-resnet.md#42-덧셈은-gradient에-무엇을-더하나))은 §4에서 LayerNorm의 자리와 함께 다시 본다.

**LayerNorm.** [4.6장 §5.1](../part04-deep-learning/04-06-regularization-normalization.md#51-예제-하나-안에서-normalize한다)에서 본 대로 `nn.LayerNorm(D)`는 `(B, T, D)`의 위치마다 `D`개 값으로 평균과 standard deviation(표준편차)을 구해 normalize한다. 그래서 block 안의 LayerNorm도 FFN처럼 위치마다 따로 계산하고, batch(배치)의 다른 예제나 다른 위치에 기대지 않는다. PyTorch의 `nn.LayerNorm`은 학습되는 weight와 bias(편향)를 `normalized_shape` 모양으로 두고 각각 1과 0으로 초기화한다 [@PyTorch2026g]. 그래서 LayerNorm 하나에 parameter가 $2D$개다. 초기값 그대로라면 출력은 위치마다 평균 0, variance(분산) 1에 가까운 `D`개 값이고, 그 L2 norm은 $\sqrt{D}$에 가깝다. 이 값은 §4.4의 측정에서 다시 나온다.

**dropout.** dropout 자체는 [4.6장 §2](../part04-deep-learning/04-06-regularization-normalization.md#2-dropout)에서 보았다. 원 논문은 각 sub-layer의 출력에 dropout을 걸고, 그 뒤에 sub-layer 입력에 더해 normalize한다 [@Vaswani2017]. encoder와 decoder stack 모두에서 embedding과 positional encoding의 합에도 dropout을 건다 [@Vaswani2017]. base 모델의 rate는 $P_{\text{drop}} = 0.1$이다 [@Vaswani2017]. GPT는 regularization(규제)으로 residual·embedding·attention dropout을 rate 0.1로 썼다 [@Radford2018]. 원 논문은 sub-layer 출력과 embedding·positional encoding의 합에 거는 두 dropout을 Residual Dropout이라는 문단 하나에 적었고 [@Vaswani2017], GPT 논문은 세 dropout의 자리를 따로 적지 않았다.

PyTorch 구현은 자리를 코드로 보여 준다. PyTorch 2.11 소스에서 `nn.TransformerEncoderLayer`의 feedforward 경로는 `linear1` → `activation` → `dropout` → `linear2`를 차례로 거친 뒤 다시 `dropout2`를 씌운 것이다 [@PyTorch2026q]. self-attention 경로는 `nn.MultiheadAttention`의 출력에 `dropout1`을 씌우고, `nn.MultiheadAttention`도 같은 dropout 값을 받는다 [@PyTorch2026q]. `nn.MultiheadAttention`의 dropout은 attention weight에 거는 확률이다([5.5장 §6.2](05-05-attention.md#62-shape를-따라가기)). `dropout`의 기본값은 0.1이다 [@PyTorch2026q].

| | 원 논문 | GPT | PyTorch `nn.TransformerEncoderLayer` |
|---|---|---|---|
| 적힌 자리 | sub-layer 출력(더하기 전), embedding과 positional encoding의 합 | 이름만 있다(residual·embedding·attention dropout) | sublayer 출력 둘(`dropout1`·`dropout2`), FFN 안쪽(`dropout`), attention weight(`nn.MultiheadAttention`) |
| rate | 0.1(base) | 0.1 | 기본값 0.1 |

dropout은 학습 모드에서만 값을 지우고, `model.eval()`이면 입력을 그대로 내보낸다([4.6장 §2.3](../part04-deep-learning/04-06-regularization-normalization.md#23-modeltrain과-modeleval)). 이 장의 비교 코드는 결과가 무작위로 흔들리지 않게 `dropout=0.0`으로 만든다.

> **핵심** residual connection은 sublayer 출력을 입력에 더하므로 모든 sublayer의 출력이 `D`차원이다. LayerNorm은 위치마다 `D`개 값으로 normalize한다. 원 논문은 sublayer 출력과 embedding의 합에 dropout을 걸었고, PyTorch 구현은 FFN 안쪽과 attention weight에도 건다.

## 4. pre-norm과 post-norm

### 4.1 LayerNorm의 두 자리

Xiong 등에 따르면 원래 설계된 Transformer는 layer normalization을 residual block(잔차 블록) 사이에 두고, 이것을 흔히 Post-LN Transformer라 부른다 [@Xiong2020]. 원래의 Transformer와 BERT가 이 순서, 곧 sublayer → residual connection → layer normalization을 따른다 [@Xiong2020]. Xiong 등이 Pre-LN Transformer라 부르는 다른 꼴은 layer normalization을 residual connection 안쪽, 다른 모든 비선형 변환 앞에 두고, 예측 직전에 마지막 layer normalization을 하나 더 둔다 [@Xiong2020]. Xiong 등은 이 구조를 앞선 여러 연구가 제안한 것으로 적는다 [@Xiong2020]. 이 책은 두 꼴을 post-norm과 pre-norm이라 부른다. block 하나를 식으로 쓰면 다음과 같다 [@Xiong2020]. post-norm은 이렇다.

$$
\begin{aligned}
\mathbf{h} &= \mathrm{LN}(\mathbf{x} + \mathrm{Attn}(\mathbf{x})) \\
\mathbf{y} &= \mathrm{LN}(\mathbf{h} + \mathrm{FFN}(\mathbf{h}))
\end{aligned}
$$

pre-norm은 이렇다.

$$
\begin{aligned}
\mathbf{h} &= \mathbf{x} + \mathrm{Attn}(\mathrm{LN}(\mathbf{x})) \\
\mathbf{y} &= \mathbf{h} + \mathrm{FFN}(\mathrm{LN}(\mathbf{h}))
\end{aligned}
$$

$\mathbf{x}$는 block의 입력, $\mathbf{h}$는 첫 sublayer를 지난 값, $\mathbf{y}$는 block의 출력이고 모두 `(B, T, D)`다. LN은 LayerNorm, Attn은 multi-head self-attention, FFN은 §2의 network다. 한 block 안의 LN 둘은 서로 다른 parameter를 쓴다.

차이는 LayerNorm의 자리 하나다. post-norm은 더한 결과를 normalize하므로 block의 출력이 언제나 LayerNorm을 지난다. pre-norm은 sublayer 쪽 경로, 곧 [5.2장 §4.2](05-02-vgg-resnet.md#42-덧셈은-gradient에-무엇을-더하나)의 residual branch만 normalize하고, 덧셈 경로 $\mathbf{x} \to \mathbf{h} \to \mathbf{y}$에는 normalization이 없다. 그래서 pre-norm block을 $L$개 쌓으면 입력 $\mathbf{x}_0$에서 출력 $\mathbf{x}_L$까지 덧셈만 이어진다. 덧셈 경로를 비워 두는 것은 [5.2장 §5.5](05-02-vgg-resnet.md#55-pre-activation-덧셈-뒤를-비운다)의 pre-activation block이 batch normalization(BN, 배치 정규화)과 ReLU를 weight layer 앞으로 옮긴 것과 같은 설계다. 5.2장에서는 덧셈 뒤에 BN을 두자 shortcut을 지나는 신호가 바뀌어 결과가 나빠졌고, post-norm은 그 자리에 BN 대신 LayerNorm을 둔 꼴이다.

$$\mathbf{x}_L = \mathbf{x}_0 + \sum_{j=1}^{2L} \mathbf{r}_j$$

$\mathbf{r}_j$는 $j$번째 sublayer가 자기 LN을 거쳐 더한 값이다. [5.2장 §4.3](05-02-vgg-resnet.md#43-여러-block을-지나면)에서 덧셈 뒤에 아무것도 없는 residual block을 쌓을 때 본 $\mathbf{x}_L = \mathbf{x}_l + \sum \mathcal{F}$와 같은 꼴이다. post-norm은 덧셈 뒤에 LayerNorm이 있어 이 꼴이 되지 않는다. 5.2장에서 덧셈 뒤의 ReLU가 그 식을 근사로 만든 것과 같은 자리다.

gradient로 보면 차이가 더 분명하다. pre-norm에서는 5.2장 §4.3의 Jacobian 곱처럼 $\partial\mathbf{x}_L/\partial\mathbf{x}_0$에 $\mathbf{I}$ 항이 남는다. 출력의 gradient가 normalization을 거치지 않고 입력까지 가는 경로가 있다는 뜻이다. post-norm에서는 덧셈마다 그 뒤 LayerNorm의 Jacobian이 곱해져 이 $\mathbf{I}$ 항이 그대로 남지 않는다.

pre-norm의 합에는 normalization이 걸리지 않으므로 block을 지날수록 크기가 쌓일 수 있다. Xiong 등의 Lemma 2는 초기화 시점에 Pre-LN에서 block 사이를 오가는 값, 곧 hidden state(은닉 상태)의 norm 제곱의 expectation(기댓값)이 depth(깊이)에 따라 선형으로 커지고, Post-LN에서는 depth와 상관없이 같다고 한다 [@Xiong2020]. 이 hidden state는 [5.3장](05-03-rnn.md)에서 time step마다 넘기던 hidden state와는 다른 뜻이다. pre-norm이 쌓은 block 뒤에 두는 마지막 LayerNorm은 이 합을 출력 layer에 넘기기 전에 normalize하는 자리다.

### 4.2 직접 조립과 norm_first

PyTorch `nn.TransformerEncoderLayer`의 `norm_first`가 True면 layer norm을 attention과 feedforward 연산 앞에서 하고, 아니면 뒤에서 한다 [@PyTorch2026q]. 기본값은 False(뒤)다 [@PyTorch2026q]. 소스에서 `norm_first`가 True면 `x = x + _sa_block(norm1(x))`, 이어서 `x = x + _ff_block(norm2(x))`다 [@PyTorch2026q]. False면 `x = norm1(x + _sa_block(x))`, 이어서 `x = norm2(x + _ff_block(x))`다 [@PyTorch2026q]. `_sa_block`과 `_ff_block`은 dropout까지 포함한 두 sublayer이고, 위의 두 식과 같은 순서다. §1~§3의 부품으로 block을 직접 조립해 이 module과 비교한다.

```python
import torch
from torch import nn

torch.manual_seed(0)
ref = nn.TransformerEncoderLayer(16, 4, 64, dropout=0.0, batch_first=True)   # norm_first=False가 기본값
x = torch.randn(2, 5, 16)                                  # (B, T, D)
attn = lambda z: ref.self_attn(z, z, z, need_weights=False)[0]   # 5.5장의 multi-head self-attention
ffn = lambda z: ref.linear2(torch.relu(ref.linear1(z)))   # position-wise FFN
h = ref.norm1(x + attn(x))                                 # post-norm: 더한 뒤 LayerNorm
post = ref.norm2(h + ffn(h))
print((post - ref(x)).abs().max().item())
ref.norm_first = True                                      # 같은 weight로 자리만 바꾼다
h = x + attn(ref.norm1(x))                                 # pre-norm: LayerNorm한 뒤 sublayer, 그리고 더한다
pre = h + ffn(ref.norm2(h))
print((pre - ref(x)).abs().max().item(), (pre - post).abs().max().item())
```

```text
0.0
0.0 0.7441573143005371
```

post-norm으로 조립한 결과와 `ref(x)`의 최대 차이는 0.0이다. 같은 module의 `norm_first`를 True로 바꾸고 pre-norm으로 조립한 결과도 최대 차이 0.0으로 같았다. 두 경우 모두 같은 weight를 쓰는데도 post-norm과 pre-norm의 출력은 최대 0.744만큼 다르다. LayerNorm의 자리만 바꿔도 다른 함수가 된다. `need_weights=False`는 attention weight 없이 출력만 받는 인자다([5.5장 §6.2](05-05-attention.md#62-shape를-따라가기)).

pre-norm의 마지막 LayerNorm은 block 안이 아니라 쌓은 block 뒤에 있다. PyTorch에서는 `nn.TransformerEncoder`의 선택 인자 `norm`이 그 자리다. 이 인자에 layer normalization 구성 요소를 주면 마지막 layer 출력에 그것을 적용한다 [@PyTorch2026q]. 소스에서도 모든 layer를 지난 뒤 `self.norm`이 있으면 `output = self.norm(output)`을 한다 [@PyTorch2026q].

### 4.3 Xiong 등의 분석

LayerNorm의 자리는 학습의 안정성과 이어진다. Xiong 등은 초기화 시점의 Post-LN Transformer에서 출력 layer 근처 parameter의 기대 gradient가 크다는 것을 증명했다고 쓴다 [@Xiong2020]. 그래서 그 gradient에 큰 learning rate(학습률)를 쓰면 학습이 불안정해지고, warmup 단계가 이 문제를 피하는 데 실용적으로 도움이 된다는 것이다 [@Xiong2020]. 같은 이론은 layer normalization을 residual block 안에 두면 초기화 시점의 gradient가 잘 행동한다는 것도 보이며, 이것이 Pre-LN에서 warmup을 없애 보는 동기가 됐다 [@Xiong2020]. warmup과 원 논문의 learning rate schedule(학습률 스케줄)은 [4.5장 §5.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#53-warmup)에서 보았다.

**이론의 조건.** 이 분석은 단순화한 설정에서 한 것이다. multi-head 대신 single-head attention을 쓰고, 모든 layer의 $\mathbf{W}^Q$·$\mathbf{W}^K$·$\mathbf{W}^V$·$\mathbf{W}^1$·$\mathbf{W}^2$를 $d \times d$로 둔다 [@Xiong2020]. $d$는 hidden 차원으로 이 책의 `D`다. self-attention의 $\mathbf{W}^Q$·$\mathbf{W}^K$를 0 matrix로 초기화해 처음의 attention이 uniform distribution(균등 분포)이 되게 하고, 입력 vector도 같은 normal distribution(정규 분포)에서 뽑는다고 가정한다 [@Xiong2020]. weight는 [4.7장 §4.2](../part04-deep-learning/04-07-training-stability.md#42-variance를-유지하는-조건-xavier와-he)의 Xavier initialization으로, bias는 0, LayerNorm의 scale은 1로 둔다 [@Xiong2020]. 이 가정과 hidden state의 norm에 대한 가정 아래, Theorem 1은 높은 확률로 다음이 성립한다고 한다 [@Xiong2020]. Frobenius norm은 matrix의 모든 원소를 제곱해 더한 값의 제곱근이다.

- $L$층 Post-LN의 마지막 layer FFN weight $\mathbf{W}^{2,L}$에 대한 gradient의 Frobenius norm은

    $$O\big(d\sqrt{\ln d}\big) \text{ 이하}$$

- Pre-LN의 같은 값은

    $$O\big(d\sqrt{\ln d / L}\big) \text{ 이하}$$

Post-LN 쪽 상한은 $L$과 상관없고, Pre-LN 쪽 상한은 그보다 훨씬 작다 [@Xiong2020]. Xiong 등이 gradient를 엄밀하게 증명한 것은 마지막 FFN sublayer뿐이다. 다른 layer에 대해서는 예비 분석으로, Post-LN의 gradient norm은 출력에 가까운 parameter에서 크고 layer index가 작아질수록 줄 가능성이 높으며 Pre-LN은 layer와 상관없이 비슷할 가능성이 높다고 쓴다 [@Xiong2020]. 증명은 본문에 없고 arXiv 버전의 부록에 있다 [@Xiong2020].

**실험.** IWSLT14 De-En 번역의 encoder 6층·decoder 6층 모델에서, 초기화 시점에 FFN $\mathbf{W}^1$·$\mathbf{W}^2$의 기대 gradient의 Frobenius norm을 layer별로 재면 Post-LN은 layer index를 따라 커지고 Pre-LN은 layer마다 거의 같았다 [@Xiong2020]. 6-6부터 14-14까지 크기를 바꾼 모델에서 마지막 FFN $\mathbf{W}^2$의 gradient norm은 Post-LN에서 약 1.6으로 유지되고 Pre-LN에서는 층 수가 늘수록 줄었다 [@Xiong2020]. 학습에서는, 같은 데이터에서 Post-LN을 Adam으로 학습할 때 warmup 없이는 번역 점수 BLEU가 8.45에 그쳤고 warmup을 쓰면 약 34에 이르렀다 [@Xiong2020]. Pre-LN은 warmup 없이 학습해도 BLEU 약 34에 이르러 warmup을 쓴 Post-LN과 비슷했다 [@Xiong2020]. BERT base 설정에서 Post-LN은 10k step의 warmup과 최대 learning rate $10^{-4}$로 학습했고, 더 큰 learning rate(예: $3 \times 10^{-4}$)를 쓰면 optimization(최적화)이 발산했다 [@Xiong2020]. 저자들은 모든 실험에서 Pre-LN Transformer가 learning rate warmup에 기대지 않고 Post-LN보다 훨씬 빨리 학습될 수 있었다고 요약한다 [@Xiong2020].

> **주의** Xiong 등이 gradient에 대해 증명한 것은 위의 단순화 조건에서 초기화 시점의 마지막 FFN layer gradient의 상한이다. gradient의 크기가 Post-LN에 세심한 learning rate scheduling이 필요한 까닭 가운데 하나라는 것은 저자들이 세운 가설이다 [@Xiong2020]. 실험도 IWSLT14 De-En, WMT14 En-De 번역과 BERT pre-training(사전학습)에서 나온 결과다 [@Xiong2020]. 「pre-norm이면 warmup이 필요 없다」를 모든 모델에 통하는 규칙으로 읽지 않는다. 층 수가 늘면 Pre-LN이 Post-LN보다 낫다는 것은 Wang 등(2019)이 제안했다고 Xiong 등이 인용한 주장이라, 위의 증명이나 실험이 보인 것이 아니다 [@Xiong2020].

### 4.4 학습 전 gradient norm 재기

Xiong 등의 예비 분석이 말한 layer별 모습을 작은 모델에서 본다. 12개 block(`D = 64`, head 4개, $d_{\text{ff}} = 256$, dropout 0)을 post-norm과 pre-norm으로 만들되, 같은 seed(시드)로 만들어 weight를 같게 한다. pre-norm에만 마지막 LayerNorm을 둔다. 무작위 입력 `(32, 16, 64)`와 class(클래스) 10개의 무작위 label(라벨)로 cross-entropy(교차 엔트로피)를 계산해 한 번 backward하고, layer마다 FFN $\mathbf{W}_2$(`linear2.weight`)의 gradient Frobenius norm을 잰다. [5.2장 §4.4](05-02-vgg-resnet.md#44-학습-전-gradient-norm-재기)는 block 입력에 대한 gradient를 쟀지만, 여기서는 Xiong 등의 정리와 실험이 다루는 FFN weight의 gradient를 잰다. 학습은 하지 않는다. Xiong 등의 $\mathbf{W}^2$는 행 vector 표기라 이 책의 $\mathbf{W}_2$의 transpose지만 Frobenius norm은 같다.

```python
import torch
from torch import nn

L, D, B, T, V = 12, 64, 32, 16, 10
for norm_first in (False, True):
    torch.manual_seed(0)                                   # 두 모델의 weight가 같다
    blocks = nn.ModuleList(nn.TransformerEncoderLayer(D, 4, 256, dropout=0.0, batch_first=True,
                                                      norm_first=norm_first) for _ in range(L))
    final_norm = nn.LayerNorm(D) if norm_first else nn.Identity()   # pre-norm만 마지막 LayerNorm
    head = nn.Linear(D, V)
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(B, T, D, generator=g), torch.randint(0, V, (B, T), generator=g)
    for blk in blocks:
        x = blk(x)
    nn.functional.cross_entropy(head(final_norm(x)).reshape(-1, V), y.reshape(-1)).backward()
    w2 = [blk.linear2.weight.grad.norm().item() for blk in blocks]   # layer마다 FFN W_2의 gradient norm
    print("pre " if norm_first else "post", " ".join(f"{v:.3f}" for v in w2))
```

```text
post 0.306 0.285 0.283 0.271 0.287 0.308 0.310 0.319 0.314 0.301 0.322 0.296
pre  0.299 0.273 0.261 0.243 0.243 0.247 0.235 0.234 0.219 0.203 0.209 0.188
```

layer 1부터 12까지의 값이다. 이 seed에서 post-norm은 0.27~0.32 사이에서 오르내렸고, pre-norm은 0.299에서 0.188로 출력 쪽으로 갈수록 줄었다. 마지막 layer의 값은 post-norm이 더 컸다. [`grad_norm.py`](../code/part05/05-06-transformer/README.md)로 seed 0~4에서 $\mathbf{W}_1$(`linear1.weight`)과 $\mathbf{W}_2$의 gradient norm, block 출력의 위치별 L2 norm을 모두 재면 다음과 같다. 값은 다섯 seed의 평균 ± standard deviation이다.

| layer | post-norm $\mathbf{W}_1$ | post-norm $\mathbf{W}_2$ | pre-norm $\mathbf{W}_1$ | pre-norm $\mathbf{W}_2$ |
|---|---|---|---|---|
| 1 | 0.0775 ± 0.0081 | 0.345 ± 0.066 | 0.0814 ± 0.0052 | 0.313 ± 0.027 |
| 4 | 0.0907 ± 0.0092 | 0.325 ± 0.058 | 0.0816 ± 0.0048 | 0.262 ± 0.032 |
| 8 | 0.108 ± 0.015 | 0.317 ± 0.053 | 0.0792 ± 0.0028 | 0.224 ± 0.017 |
| 12 | 0.124 ± 0.017 | 0.307 ± 0.051 | 0.0773 ± 0.0034 | 0.197 ± 0.016 |

![학습 전 layer별 gradient norm과 block 출력 norm](../figures/05-06-grad-norm.svg)

그림: 점은 다섯 seed의 평균, 세로 막대는 최솟값~최댓값이다. ①은 FFN $\mathbf{W}_1$, ②는 $\mathbf{W}_2$의 gradient norm, ③은 block 출력의 위치별 L2 norm이다.

실행 전에 정해 둔 가설은 넷이었다. 첫째, post-norm에서 layer 12의 $\mathbf{W}_2$ gradient norm이 layer 1보다 크다. 둘째, pre-norm에서 12개 layer의 $\mathbf{W}_2$ gradient norm은 최대/최소 비가 2 이하다. 셋째, layer 12의 $\mathbf{W}_2$ gradient norm은 post-norm이 pre-norm보다 크다. 넷째, pre-norm의 block 출력 norm은 layer 12가 layer 1보다 크고, post-norm의 block 출력 norm은 모든 layer에서 $\sqrt{D} = 8$과 1% 안으로 같다. 둘째부터 넷째까지는 다섯 seed 모두 그대로 나왔고, 첫째는 다섯 seed 모두 틀렸다.

- **post-norm.** $\mathbf{W}_2$의 layer 12/layer 1 비는 0.73~0.97로, 출력 쪽이 오히려 조금 작았다. $\mathbf{W}_1$은 출력 쪽으로 갈수록 커져 layer 12/layer 1 비가 1.32~1.97이었다. 이 설정에서 「출력 쪽 gradient가 크다」는 모습은 $\mathbf{W}_1$에서만 나타났다.
- **pre-norm.** $\mathbf{W}_1$은 layer마다 거의 같아 최대/최소 비가 1.08~1.18이었다. $\mathbf{W}_2$는 출력 쪽으로 갈수록 줄어 layer 12/layer 1 비가 0.59~0.69였고, 최대/최소 비는 1.55~1.69였다.
- **마지막 layer.** $\mathbf{W}_2$의 gradient norm은 post-norm이 pre-norm의 1.30~1.76배였다.
- **block 출력.** post-norm은 모든 layer에서 8.00이었다. §3에서 본 대로 초기값의 LayerNorm을 막 지난 값이기 때문이다. pre-norm은 다섯 seed 평균으로 layer 1의 8.25에서 layer 12의 11.7로 커졌다. seed별로는 8.20~8.29와 11.19~12.28이었다.

이 측정은 Xiong 등의 그림과 값을 나란히 비교할 수 없다. 그들은 실제 번역 데이터의 여러 mini-batch(미니배치)로 기대 gradient를 구했고 모델도 encoder-decoder(인코더-디코더)였다. 이론은 $\mathbf{W}^Q$·$\mathbf{W}^K$를 0으로, 나머지 weight를 Xavier initialization으로 두었다. 이 측정에서 attention의 $\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$(`in_proj_weight`)는 `nn.MultiheadAttention`이 Xavier uniform으로 초기화하지만 0은 아니고 [@PyTorch2026p], FFN 등 나머지 `nn.Linear` weight는 PyTorch 기본 초기값을 썼다. [4.7장 §4.3](../part04-deep-learning/04-07-training-stability.md#43-pytorch의-기본값과-nninit)에서 본 대로 그 값은 Xavier도 He도 아니다. 여기서 말할 수 있는 것은 같은 weight에서 LayerNorm의 자리만 바꿔도 layer별 gradient의 모습이 달라진다는 것, 그리고 그 모습이 논문의 예비 분석과 모두 같지는 않았다는 데까지다. 이 차이가 학습 결과를 어떻게 바꾸는지는 이 측정이 보이지 않는다.

③은 §4.1의 마지막 LayerNorm이 왜 필요한지 보여 준다. pre-norm의 block 출력은 덧셈만 거치므로 다섯 seed 평균으로 layer마다 커졌고, Lemma 2가 말하는 방향과 같다. 마지막 LayerNorm이 없으면 출력 layer는 쌓은 block 수에 따라 크기가 다른 입력을 받는다. post-norm은 block 출력이 이미 LayerNorm을 지났으므로 따로 둘 필요가 없다.

> **핵심** post-norm은 덧셈 뒤에, pre-norm은 sublayer 앞에 LayerNorm을 둔다. pre-norm은 덧셈 경로에 normalization이 없어 block을 지날수록 크기가 쌓이므로, 쌓은 block 뒤에 LayerNorm을 하나 더 둔다. Xiong 등은 단순화한 조건에서 post-norm의 출력 쪽 gradient가 크다는 것을 warmup이 필요한 까닭의 하나로 분석했다. 같은 weight로 잰 학습 전 gradient는 LayerNorm의 자리에 따라 layer별 모습이 달랐지만, 논문의 예비 분석과 모두 같지는 않았다.

## 5. 위치 정보

### 5.1 순서를 모르는 block

Vaswani 등은 원 모델에 recurrence도 convolution도 없으므로, 모델이 sequence의 순서를 쓰게 하려면 token(토큰)의 상대적이거나 절대적인 위치 정보를 넣어 줘야 한다고 쓴다 [@Vaswani2017]. [5.3장](05-03-rnn.md)의 recurrent neural network(RNN, 순환 신경망)는 위치를 차례로 읽으므로 순서가 계산에 들어 있다. convolution은 kernel 안의 상대 위치마다 weight가 다르다. block의 부품을 다시 보면 어디에도 위치 번호가 들어가지 않는다. FFN과 LayerNorm은 위치마다 같은 계산을 한다(§2·§3). attention은 query(쿼리) 하나에 대해 모든 key(키)·value를 score로 섞을 뿐, 그 key가 몇 번째 위치인지는 보지 않는다.

그래서 입력의 행 순서를 바꾸면 출력도 같은 순서로 바뀔 뿐이다. [5.1장 §6.2](05-01-cnn.md#62-이동에-대해-equivariance와-invariance)에서 함수 $f$가 변환 $g$에 대해 $f(g(x)) = g(f(x))$이면 equivariant하다고 했다. 여기서 $g$는 위치의 순서 바꾸기이고, 이 성질을 permutation equivariance라 부른다. convolution의 translation equivariance가 이동에 대한 성질이었다면 이것은 순서 바꾸기에 대한 성질이다. 확인한다.

```python
import torch
from torch import nn

torch.manual_seed(0)
emb = nn.Embedding(3, 16)                                  # token 0: dog, 1: bites, 2: man
block = nn.TransformerEncoderLayer(16, 4, 64, dropout=0.0, batch_first=True)
a = block(emb(torch.tensor([[0, 1, 2]])))                  # dog bites man
b = block(emb(torch.tensor([[2, 1, 0]])))                  # man bites dog
print((a[:, [2, 1, 0]] - b).abs().max().item())           # 순서만 뒤집혔나
print((a.mean(dim=1) - b.mean(dim=1)).abs().max().item())   # 위치 평균은 같나
x, perm = torch.randn(2, 10, 16), torch.randperm(10)       # 무작위 입력과 무작위 순서
print((block(x)[:, perm] - block(x[:, perm])).abs().max().item())
```

```text
4.76837158203125e-07
2.384185791015625e-07
3.5762786865234375e-07
```

`dog bites man`과 `man bites dog`은 token이 같고 순서만 다르다. block에 넣은 두 출력은 순서를 맞춰 놓으면 최대 $4.8 \times 10^{-7}$ 차이로 같고, 위치 평균은 $2.4 \times 10^{-7}$ 차이다. 무작위 입력 10개 위치의 순서를 무작위로 바꿔도 $3.6 \times 10^{-7}$이다. 0이 아닌 것은 attention이 key를 더하는 순서가 바뀌어 float32의 반올림이 달라지기 때문이다. 이 block에게 두 문장은 같은 token의 모음이다. 문장 전체를 위치 평균 하나로 요약하면 누가 누구를 무는지가 사라진다.

[`positions.py`](../code/part05/05-06-transformer/README.md)로 seed 0~4에서 재면 위치 정보가 없을 때의 차이는 $2.4 \times 10^{-7}$~$4.8 \times 10^{-7}$이었다. 같은 block에 [5.5장 §5.1](05-05-attention.md#51-causal-mask)의 causal mask를 걸면 차이가 0.57~1.01로 커졌다. causal mask는 위치 $i$가 자기와 앞 위치만 보게 하므로, 순서를 바꾸면 각 token이 볼 수 있는 범위가 달라진다. 이 절의 성질은 mask 없는 block의 것이다.

### 5.2 sinusoidal positional encoding

Vaswani 등은 encoder와 decoder stack 맨 아래에서 input embedding에 positional encoding을 더한다 [@Vaswani2017]. positional encoding은 embedding과 같은 차원 $d_{\text{model}}$이라 둘을 더할 수 있다 [@Vaswani2017]. 위치 정보를 주는 vector에는 학습하는 것과 고정된 것 등 여러 선택이 있다 [@Vaswani2017]. 원 논문은 진동수가 다른 sine·cosine 함수를 쓴다 [@Vaswani2017].

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/D}}\right)$$

$$PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/D}}\right)$$

$pos$는 위치, $i$는 차원의 번호다 [@Vaswani2017]. 이 책은 $pos$를 0부터 세고, $i$를 $0 \le i < D/2$인 차원 쌍의 번호로 읽는다. `D`는 원 논문의 $d_{\text{model}}$이다. 짝수 차원 $2i$와 홀수 차원 $2i+1$이 같은 진동수 $\omega_i = 10000^{-2i/D}$의 sine과 cosine을 나눠 갖는다. 각 차원은 sinusoid 하나에 대응하고, 파장은 $2\pi$에서 $10000 \cdot 2\pi$까지 등비수열을 이룬다 [@Vaswani2017]. `D = 512`이면 가장 짧은 파장은 $2\pi \approx 6.28$, 가장 긴 파장은 $10000^{510/512} \cdot 2\pi \approx 60{,}612$다.

손으로 계산해 본다. `D = 16`에서 위치 0은 모든 sine이 0, cosine이 1이라 $[0, 1, 0, 1, \dots]$이다. 위치 1의 앞 네 원소는 $\omega_0 = 1$, $\omega_1 = 10000^{-2/16} = 0.3162$로 다음과 같다.

$$[\sin 1,\ \cos 1,\ \sin 0.3162,\ \cos 0.3162] = [0.8415,\ 0.5403,\ 0.3110,\ 0.9504]$$

**offset은 회전이다.** 저자들은 고정된 offset $k$마다 $PE_{pos+k}$를 $PE_{pos}$의 linear function으로 나타낼 수 있어서, 모델이 상대 위치에 따라 attention을 주는 법을 쉽게 배우리라고 가설을 세웠다 [@Vaswani2017]. 그 linear function은 삼각함수의 덧셈 정리에서 나온다. 차원 쌍 $i$에서 $a = pos \cdot \omega_i$, $b = k \cdot \omega_i$라 하면 다음과 같다.

$$\begin{bmatrix} \sin(a+b) \\ \cos(a+b) \end{bmatrix} = \begin{bmatrix} \cos b & \sin b \\ -\sin b & \cos b \end{bmatrix} \begin{bmatrix} \sin a \\ \cos a \end{bmatrix}$$

가운데 2×2 matrix는 $k$와 $\omega_i$로만 정해지고 $pos$와 상관없다. 차원 쌍마다 이런 회전을 곱하면 모든 위치에서 $PE_{pos}$가 $PE_{pos+k}$로 옮겨진다. 코드로 확인한다.

```python
import torch
from torch import nn

def sinusoidal(T, D):                                      # (T, D) 표
    pos = torch.arange(T, dtype=torch.float32)[:, None]    # (T, 1)
    freq = 10000 ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)   # 차원 쌍마다 ω_i, (D/2,)
    pe = torch.zeros(T, D)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe, freq

pe, freq = sinusoidal(64, 16)
print(pe[0, :4].tolist(), [round(v, 4) for v in pe[1, :4].tolist()])
k = 5
c, s = torch.cos(k * freq), torch.sin(k * freq)            # 위치와 상관없이 k로만 정해진다
shifted = torch.stack([c * pe[:, 0::2] + s * pe[:, 1::2], -s * pe[:, 0::2] + c * pe[:, 1::2]], dim=-1)
print((shifted.flatten(1)[:-k] - pe[k:]).abs().max().item())   # 회전으로 만든 PE[pos + k]
torch.manual_seed(0)
block = nn.TransformerEncoderLayer(16, 4, 64, dropout=0.0, batch_first=True)
x, perm = torch.randn(2, 10, 16), torch.randperm(10)
print((block(x + pe[:10])[:, perm] - block(x[:, perm] + pe[:10])).abs().max().item())
```

```text
[0.0, 1.0, 0.0, 1.0] [0.8415, 0.5403, 0.311, 0.9504]
1.4901161193847656e-06
1.7816134691238403
```

첫 줄이 위의 손 계산이다. `torch.stack(…, dim=-1)` 뒤의 `flatten(1)`은 sine·cosine 쌍을 짝수·홀수 차원 순서로 다시 끼워 넣는다. 회전으로 만든 $PE_{pos+5}$는 표와 최대 $1.5 \times 10^{-6}$ 차이로 같다. [`positions.py`](../code/part05/05-06-transformer/README.md)로 `D = 512`, 위치 2,048개에서 $k = 1, 10, 100$을 재면 최대 차이는 $1.2 \times 10^{-4}$였다. 위치가 클수록 각도가 커져 float32로 계산한 sine·cosine의 반올림 오차가 커진다. 마지막 줄은 positional encoding을 더한 입력의 순서를 바꾼 결과로, 1.78만큼 달라졌다. 위치 표는 순서를 바꾸지 않고 더하므로 같은 token도 위치가 바뀌면 다른 vector가 되고, 그래서 block이 순서를 가려낼 수 있다. seed 0~4에서 이 차이는 1.64~2.14였다.

![sinusoidal positional encoding 표](../figures/05-06-sinusoidal.svg)

그림: `D = 64`, 위치 0~63의 표다. 행 하나가 한 위치의 vector이고 주황은 +1, 파랑은 −1이다. 왼쪽 차원은 진동수가 커서 위치마다 빨리 바뀌고, 오른쪽으로 갈수록 느려져 64개 위치 안에서는 거의 바뀌지 않는다.

원 논문은 learned positional embedding으로 바꿔서도 실험했고, 두 방식은 거의 같은 결과를 냈다 [@Vaswani2017]. 영어-독일어 번역의 development set(검증 세트, validation set의 다른 이름, [3.4장 §3](../part03-ml-basics/03-04-data-splits.md#3-이름-validation-set과-dev-set))에서 sinusoid 대신 positional embedding을 쓴 모델은 perplexity(모델이 정답 token에 준 확률로 계산하는 지표로 낮을수록 좋다, [7.4장 §2.1](../part07-language-models/07-04-language-model-evaluation.md#21-정의-cross-entropy의-exp)) 4.92·BLEU 25.7이고, base 모델은 4.92·25.8이다 [@Vaswani2017]. sinusoidal 버전을 고른 까닭은 학습 때 본 것보다 긴 sequence에도 통할지도 모르기 때문이다 [@Vaswani2017]. 원 논문은 이것을 「may」로 쓴 추측으로 남겼고 측정하지 않았다.

### 5.3 learned positional embedding

위치마다 vector를 학습하는 방법도 있다. GPT는 원 논문의 sinusoidal 버전 대신 learned position embedding을 썼다 [@Radford2018]. GPT의 입력은 token embedding matrix로 만든 값과 position embedding matrix를 더한 것이다 [@Radford2018]. BERT의 입력 embedding은 token embedding, segment embedding, position embedding의 합이다 [@Devlin2019]. 위치 번호를 id로 삼아 [5.4장 §2.1](05-04-embeddings-tokens.md#21-학습하는-lookup-table)의 embedding layer에서 행을 꺼내는 것이다. transformers 라이브러리의 BERT 구현은 position embedding을 `nn.Embedding`으로 만들고, 행 수는 `config.max_position_embeddings`, 열 수는 `config.hidden_size`다 [@HuggingFace2026m]. `max_position_embeddings`의 기본값은 512다 [@HuggingFace2026m]. 표의 행 수가 받을 수 있는 위치의 수다. 표에 없는 위치를 넣어 본다.

```python
import torch
from torch import nn

torch.manual_seed(0)
pos_emb = nn.Embedding(512, 16)                            # 위치 512개의 표 (max_len, D)
print(tuple(pos_emb(torch.arange(512)).shape))
try:
    pos_emb(torch.arange(1000))                            # 길이 1000
except IndexError as e:
    print(type(e).__name__, e)
```

```text
(512, 16)
IndexError index out of range in self
```

행 512개인 표는 위치 0~511을 받아 `(512, 16)`을 내고, 위치 1,000개를 넣으면 `IndexError`가 난다. 위치 512~999에는 꺼낼 행이 없다. 표를 늘려도 새 행은 학습되지 않은 초기값이다. 학습 데이터의 길이도 중요하다. BERT는 pre-training step의 90%를 sequence 길이 128로 학습하고 나머지 10%를 길이 512로 학습해 positional embedding을 배운다 [@Devlin2019]. [5.4장 §2.2](05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)에서 본 대로 embedding은 쓰인 행만 gradient를 받으므로, 위치 128~511의 행은 그 10%의 step에서만 학습된다.

원 논문이 embedding weight에 $\sqrt{d_{\text{model}}}$을 곱한다는 것은 [5.4장 §6.2](05-04-embeddings-tokens.md#62-weight-tying)에서 보았고, 논문은 그 까닭을 적지 않았다. 위치 정보를 넣는 다른 방법, 곧 상대 위치를 쓰는 방법과 rotary position embedding(RoPE)은 [7.5장 §4](../part07-language-models/07-05-modern-llm-architecture.md#4-rope)에서 본다.

> **핵심** attention과 FFN은 위치를 보지 않아, mask 없는 block은 입력의 순서를 바꾸면 출력의 순서를 똑같이 바꿀 뿐이다. 그래서 embedding에 위치 정보를 더한다. sinusoidal positional encoding은 진동수가 다른 sine·cosine이고, offset $k$만큼의 이동이 차원 쌍마다의 회전이다. learned positional embedding은 위치마다 학습한 표라서 표의 행 수가 최대 길이다.

## 6. parameter 세기와 실물 모델

### 6.1 block 하나의 parameter

부품마다 센다. multi-head attention은 [5.5장 §6.2](05-05-attention.md#62-shape를-따라가기)에서 센 대로 $4D^2 + 4D$개, FFN은 §2.2의 $2Dd_{\text{ff}} + d_{\text{ff}} + D$개, LayerNorm 둘은 $2 \times 2D = 4D$개다. 합은 다음과 같다.

$$4D^2 + 2Dd_{\text{ff}} + d_{\text{ff}} + 9D$$

$d_{\text{ff}} = 4D$이면 다음과 같다.

$$4D^2 + 8D^2 + 4D + 9D = 12D^2 + 13D$$

`D`가 수백 이상이면 $13D$는 $12D^2$에 비해 작아서, block 하나가 약 $12D^2$개다. 그 가운데 FFN이 약 3분의 2, attention이 약 3분의 1이다. PyTorch로 센다.

```python
from torch import nn

def block_params(D, d_ff):                                 # attention + FFN + LayerNorm 둘
    return (4 * D * D + 4 * D) + (2 * D * d_ff + d_ff + D) + 4 * D

layer = nn.TransformerEncoderLayer(512, 8, dim_feedforward=2048)
for name, p in layer.named_parameters():
    print(name, tuple(p.shape))
print(sum(p.numel() for p in layer.parameters()), block_params(512, 2048), 12 * 512 ** 2)
print(block_params(1024, 4096), block_params(576, 1536))
```

```text
self_attn.in_proj_weight (1536, 512)
self_attn.in_proj_bias (1536,)
self_attn.out_proj.weight (512, 512)
self_attn.out_proj.bias (512,)
linear1.weight (2048, 512)
linear1.bias (2048,)
linear2.weight (512, 2048)
linear2.bias (512,)
norm1.weight (512,)
norm1.bias (512,)
norm2.weight (512,)
norm2.bias (512,)
3152384 3152384 3145728
12596224 3103296
```

`in_proj_weight`의 `(1536, 512)`는 [5.5장 §4](05-05-attention.md#4-self-attention과-cross-attention)에서 본 대로 $\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$를 쌓은 `(3·512, 512)`다 [@PyTorch2026p]. `linear1`은 $\mathbf{W}_1$ `(2048, 512)`, `linear2`는 $\mathbf{W}_2$ `(512, 2048)`다. 합은 3,152,384개로 식과 같고, $12D^2 = 3{,}145{,}728$보다 $13D = 6{,}656$개 많다. 원 논문의 big 모델은 $d_{\text{model}} = 1024$, $d_{\text{ff}} = 4096$이고 [@Vaswani2017], 이 크기의 block 하나는 12,596,224개다.

원 논문 Table 3의 base 모델은 $N = 6$, $d_{\text{model}} = 512$, $d_{\text{ff}} = 2048$, $h = 8$, $P_{\text{drop}} = 0.1$이고 parameter가 $65 \times 10^6$개다 [@Vaswani2017]. encoder block 6개만 세면 $6 \times 3{,}152{,}384 = 18{,}914{,}304$개로 그 약 29%다. 나머지는 decoder와 embedding 등이다. 표는 이 수를 나눠 적지 않으므로 여기서 더 맞추지 않는다. block당 parameter 셈은 12.5장과 14.1장에서 모델 전체의 크기와 계산량을 어림할 때 다시 쓴다.

### 6.2 SmolLM2의 layer 하나

[2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)에서 SmolLM2-135M의 weight 파일에 tensor가 272개 있고, 그 가운데 270개가 layer 30개에 9개씩이라고 보았다. 그 9개를 원래 block과 맞춰 본다. 2.6장에서 받은 파일을 쓰고, 캐시에 없으면 약 270MB를 받는다. header만 읽고 weight 숫자는 메모리에 올리지 않는다.

```python
import json
import math
import struct
from huggingface_hub import hf_hub_download

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
path = hf_hub_download(REPO, "model.safetensors", revision=REV)
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))                         # 2.6장 §4.4와 같은 header만 읽는다
layer0 = {k: v for k, v in header.items() if k.startswith("model.layers.0.")}
for name in sorted(layer0):
    print(name.removeprefix("model.layers.0."), layer0[name]["shape"], layer0[name]["dtype"])
print(len(layer0), sum(math.prod(t["shape"]) for t in layer0.values()))
print(sorted(k for k in header if not k.startswith(("model.layers.", "__"))))
```

```text
input_layernorm.weight [576] BF16
mlp.down_proj.weight [576, 1536] BF16
mlp.gate_proj.weight [1536, 576] BF16
mlp.up_proj.weight [1536, 576] BF16
post_attention_layernorm.weight [576] BF16
self_attn.k_proj.weight [192, 576] BF16
self_attn.o_proj.weight [576, 576] BF16
self_attn.q_proj.weight [576, 576] BF16
self_attn.v_proj.weight [192, 576] BF16
9 3540096
['model.embed_tokens.weight', 'model.norm.weight']
```

[2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)에서 SmolLM2는 transformers의 `LlamaForCausalLM`으로 만들어졌다. Transformers v5.24.1의 Llama 구현에서 decoder layer는 self-attention, MLP, 두 normalization `input_layernorm`·`post_attention_layernorm`으로 이뤄진다 [@HuggingFace2026m]. forward는 `residual + self_attn(input_layernorm(h))`를 하고, 다시 `residual + mlp(post_attention_layernorm(h))`를 한다 [@HuggingFace2026m]. normalization이 sublayer 앞에 있으니 pre-norm 꼴이다. 모델은 모든 layer를 지난 뒤 마지막 `norm`을 한 번 더 한다 [@HuggingFace2026m]. 위 출력의 layer 밖 tensor `model.norm.weight`가 그 마지막 normalization이다.

| SmolLM2 tensor | shape | 원래 block에서 |
|---|---|---|
| `input_layernorm.weight` | `[576]` | attention 앞의 LayerNorm(pre-norm 자리) |
| `self_attn.q_proj.weight` | `[576, 576]` | $\mathbf{W}_Q$ |
| `self_attn.k_proj.weight` | `[192, 576]` | $\mathbf{W}_K$ |
| `self_attn.v_proj.weight` | `[192, 576]` | $\mathbf{W}_V$ |
| `self_attn.o_proj.weight` | `[576, 576]` | $\mathbf{W}_O$ |
| `post_attention_layernorm.weight` | `[576]` | FFN 앞의 LayerNorm(pre-norm 자리) |
| `mlp.gate_proj.weight` | `[1536, 576]` | FFN의 `D` → $d_{\text{ff}}$ matrix |
| `mlp.up_proj.weight` | `[1536, 576]` | FFN의 `D` → $d_{\text{ff}}$ matrix |
| `mlp.down_proj.weight` | `[576, 1536]` | FFN의 $\mathbf{W}_2$ |

자리는 같지만 원래 block과 다른 것이 다섯 있다. 이름과 shape만 적고, 왜 이렇게 바꾸는지는 [7.5장](../part07-language-models/07-05-modern-llm-architecture.md#1-원래-block에서-smollm2-block까지)에서 본다.

- **bias가 없다.** `config.json`의 `attention_bias`는 false이고 [@HuggingFace2025], LlamaConfig의 `mlp_bias` 기본값도 False다 [@HuggingFace2026m]. 위 출력의 tensor 9개도 모두 `weight`다.
- **$\mathbf{W}_K$·$\mathbf{W}_V$가 작다.** `config.json`은 `num_attention_heads` 9, `num_key_value_heads` 3이다 [@HuggingFace2025]. LlamaConfig는 `head_dim`이 주어지지 않으면 `hidden_size // num_attention_heads`로 정하므로 [@HuggingFace2026m], head 하나의 차원은 $576 / 9 = 64$다. `k_proj`·`v_proj`의 출력 크기는 `num_key_value_heads`와 `head_dim`의 곱이고 [@HuggingFace2026m], $3 \cdot 64 = 192$다. 원래 block의 $\mathbf{W}_K$·$\mathbf{W}_V$는 `(D, D)`다.
- **FFN의 matrix가 셋이다.** `LlamaMLP`의 출력은 `down_proj(act_fn(gate_proj(x)) * up_proj(x))`다 [@HuggingFace2026m]. activation function은 `config.json`의 `hidden_act`인 silu다 [@HuggingFace2025]. SiLU는 $z\,\sigma(z)$이고, $\sigma$는 [4.2장 §3.2](../part04-deep-learning/04-02-neurons-mlp.md#32-sigmoidtanhrelu)의 sigmoid(시그모이드)다 [@PyTorch2026p]. $d_{\text{ff}} = 1536$은 `D`의 약 2.67배다.
- **normalization이 RMSNorm이다.** `LlamaRMSNorm`은 weight 하나만 가지고, 마지막 축 값의 제곱 평균에 작은 epsilon을 더한 값의 제곱근, 곧 root mean square(RMS, 제곱평균제곱근)로 나눈 뒤 weight를 곱한다 [@HuggingFace2026m]. 평균을 빼지 않고 bias가 없다 [@HuggingFace2026m]. 그래서 normalization마다 tensor가 `[576]` 하나다.
- **위치 정보를 표로 더하지 않는다.** Llama 구현은 위치 정보를 `LlamaRotaryEmbedding`으로 넣는다 [@HuggingFace2026m]. 위 출력에서 layer 밖 tensor가 `embed_tokens`와 `norm` 둘뿐이고 위치 표가 없는 것도 그래서다.

parameter로 보면 layer 하나는 3,540,096개다. 같은 `D = 576`, $d_{\text{ff}} = 1536$으로 원래 block을 만들면 3,103,296개다(§6.1 코드 출력의 마지막 값). FFN matrix 하나(884,736개)가 더해지고, $\mathbf{W}_K$·$\mathbf{W}_V$가 작아지고(442,368개), attention·FFN의 bias와 LayerNorm의 bias가 빠져(5,568개) 다음과 같이 맞는다.

$$3{,}103{,}296 + 884{,}736 - 442{,}368 - 5{,}568 = 3{,}540{,}096$$

layer 30개면 106,202,880개이고, embedding 28,311,552개와 마지막 normalization 576개를 더하면 134,515,008개다. 2.6장에서 header로 센 수와 같다.

> **핵심** block 하나의 parameter는 $4D^2 + 2Dd_{\text{ff}} + d_{\text{ff}} + 9D$이고, $d_{\text{ff}} = 4D$면 약 $12D^2$이며 그 3분의 2가 FFN이다. SmolLM2의 layer 하나도 attention의 projection 넷, FFN, sublayer 앞의 normalization 둘로 된 pre-norm block이다. bias 없음, 작은 $\mathbf{W}_K$·$\mathbf{W}_V$, FFN matrix 셋, RMSNorm, rotary position embedding이 원래 block과 다르다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| Transformer block·Transformer·transformers | Transformer block은 한 층이다. Transformer는 block을 쌓은 모델 구조이고, transformers는 Hugging Face의 Python 라이브러리다 |
| layer와 sublayer | 원 논문의 layer가 이 책의 Transformer block이고, sublayer는 그 안의 attention과 FFN이다. FFN 안의 `nn.Linear`도 layer라 불리므로 「layer」가 무엇을 가리키는지 문맥으로 본다 |
| FFN과 MLP | FFN은 hidden layer 하나인 MLP를 위치마다 같은 weight로 건 것이다. 계산은 MLP와 같고, `(B, T, D)`의 모든 위치에 같은 weight로 건다는 것이 이름의 position-wise다 |
| positional encoding과 learned positional embedding | sinusoidal positional encoding은 식으로 정한 고정값이라 parameter가 없고 어느 위치든 계산된다. learned positional embedding은 위치마다 학습하는 `(최대 길이, D)` 표다. 둘 다 embedding에 더한다 |
| pre-norm과 post-norm | post-norm은 $\mathrm{LN}(\mathbf{x} + F(\mathbf{x}))$, pre-norm은 $\mathbf{x} + F(\mathrm{LN}(\mathbf{x}))$다. pre-norm은 쌓은 block 뒤에 LayerNorm을 하나 더 둔다. PyTorch의 기본값은 post-norm(`norm_first=False`)이다 |
| `D`와 $d_{\text{ff}}$ | `D`는 block의 입력·출력과 residual connection 경로의 크기로 모든 sublayer가 같다. $d_{\text{ff}}$는 FFN 안쪽에서만 쓰는 크기라 block 밖에서는 보이지 않는다 |

> **표준과 관례** 같은 구조를 문서마다 다른 이름으로 부른다. 원 논문은 이 책의 block을 layer, 그 안의 attention과 FFN을 sub-layer라 부른다 [@Vaswani2017]. Xiong 등은 두 꼴을 Post-LN·Pre-LN Transformer라 부르고 [@Xiong2020], PyTorch는 `norm_first` 인자 하나로 가른다 [@PyTorch2026q]. 이 책은 post-norm·pre-norm으로 쓴다. Llama 구현은 RMSNorm을 쓰면서도 두 normalization을 `input_layernorm`·`post_attention_layernorm`이라 부른다 [@HuggingFace2026m]. positional encoding은 원 논문의 말이고 [@Vaswani2017], GPT는 learned position embedding [@Radford2018], BERT는 position embedding이라 부른다 [@Devlin2019]. 이 책은 식으로 정한 것을 positional encoding, 학습하는 표를 learned positional embedding이라 부른다.

## 정리

- Transformer block은 multi-head self-attention과 FFN 두 sublayer를 각각 residual connection과 LayerNorm으로 감싼 것이다. 입력과 출력이 같은 `(B, T, D)`라 그대로 쌓을 수 있고, 원 논문의 encoder는 6개를 쌓았다. `nn.TransformerEncoder`는 넘겨준 layer를 복사해 쌓으므로 모든 layer가 같은 초기값에서 시작한다.
- FFN은 $\mathbf{W}_2\,\phi(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$를 위치마다 같은 weight로 건 것이다. 전체에 건 결과와 위치마다 건 결과는 최대 차이 0.0이고, kernel 크기 1인 convolution 둘과도 같다. $d_{\text{ff}} = 4D$와 ReLU·GELU는 모델마다 고른 설정이다.
- 원 논문은 sublayer 출력과 embedding의 합에 dropout을 걸었고, PyTorch 구현은 FFN 안쪽과 attention weight에도 건다. block 안의 LayerNorm은 위치마다 `D`개 값으로 normalize한다.
- post-norm은 $\mathrm{LN}(\mathbf{x} + F(\mathbf{x}))$, pre-norm은 $\mathbf{x} + F(\mathrm{LN}(\mathbf{x}))$다. 직접 조립한 두 block은 `norm_first`를 맞춘 `nn.TransformerEncoderLayer`와 최대 차이 0.0이었다. pre-norm은 덧셈 경로에 normalization이 없어 학습 전 block 출력 norm이 layer 1의 8.25에서 layer 12의 11.7로 커졌고, 그래서 마지막 LayerNorm을 둔다.
- Xiong 등은 단순화한 조건에서 Post-LN의 마지막 FFN layer gradient 상한이 층 수와 상관없고 Pre-LN은 더 작다는 것을 증명하고, 그것을 warmup이 필요한 까닭의 하나로 가설을 세웠다. 같은 weight로 잰 학습 전 측정에서 마지막 layer의 $\mathbf{W}_2$ gradient norm은 post-norm이 pre-norm의 1.30~1.76배였지만, post-norm에서 출력 쪽이 커지는 모습은 $\mathbf{W}_1$에서만 나왔다.
- mask 없는 block은 순서를 바꾼 입력에 순서를 바꾼 출력을 낼 뿐이라(최대 차이 $4.8 \times 10^{-7}$) 위치 정보를 넣어야 한다. sinusoidal positional encoding은 offset $k$만큼의 이동이 차원 쌍마다의 회전이고, learned positional embedding은 표의 행 수가 최대 길이라 행 512개의 표에 길이 1000을 넣으면 `IndexError`가 났다.
- block 하나의 parameter는 $4D^2 + 2Dd_{\text{ff}} + d_{\text{ff}} + 9D$이고 $d_{\text{ff}} = 4D$면 약 $12D^2$다. `D = 512`이면 3,152,384개다. SmolLM2의 layer 하나는 tensor 9개, 3,540,096개의 pre-norm block이고, bias 없음·작은 $\mathbf{W}_K$·$\mathbf{W}_V$·FFN matrix 셋·RMSNorm·rotary position embedding이 원래 block과 다르다.

## 확인 문제

1. `D = 512`, $d_{\text{ff}} = 2048$인 원래 Transformer block(bias 포함, LayerNorm 둘)의 parameter는 몇 개인가? $12D^2$와 얼마나 다른가?
2. 단어 하나가 token 하나인 tokenizer(토크나이저)로 `dog bites man`과 `man bites dog`을 token 열로 바꾼다. 위치 정보 없이 mask 없는 Transformer block에 넣으면 두 출력은 어떤 관계인가? 위치 평균을 문장 vector로 쓰면 두 문장을 가려낼 수 있나?
3. pre-norm block을 쌓은 모델은 출력 layer 앞에 마지막 LayerNorm을 두고, post-norm block을 쌓은 모델은 두지 않는다. 왜인가?
4. 행 512개인 learned positional embedding을 쓰는 모델에 길이 1000의 입력을 넣으면 어떻게 되나? 표를 1024행으로 늘리면 해결되나?
5. SmolLM2의 `self_attn.k_proj.weight`는 `[192, 576]`이다. `config.json`의 어느 값들에서 192가 나오나?

<details>
<summary>답</summary>

1. 부품마다 더한다.

    $$\underbrace{1{,}050{,}624}_{\text{attention}} + \underbrace{2{,}099{,}712}_{\text{FFN}} + \underbrace{2{,}048}_{\text{LayerNorm 둘}} = 3{,}152{,}384$$

    attention은 $4D^2 + 4D$, FFN은 $2Dd_{\text{ff}} + d_{\text{ff}} + D$, LayerNorm 둘은 $4D$다. $12D^2 = 3{,}145{,}728$보다 $13D = 6{,}656$개 많다. §6.1에서 `nn.TransformerEncoderLayer`가 센 수와 같다.
2. 두 출력은 같은 vector들이 순서만 뒤집혀 나온다. attention과 FFN이 위치 번호를 보지 않기 때문이다(§5.1의 측정에서 최대 차이 $4.8 \times 10^{-7}$). 위치 평균은 순서와 상관없으므로 두 문장의 문장 vector가 같아지고, 누가 누구를 무는지 가려낼 수 없다. positional encoding을 더하면 같은 token도 위치마다 다른 vector가 되어 가려낼 수 있다.
3. pre-norm은 sublayer 쪽 residual branch만 normalize하고 덧셈 경로에는 normalization이 없다. 그래서 출력이 $\mathbf{x}_0 + \sum_j \mathbf{r}_j$로 쌓이고, 학습 전 측정에서도 block 출력 norm이 다섯 seed 평균으로 layer마다 커졌다(8.25에서 11.7). Xiong 등의 Lemma 2도 같은 방향이다. 마지막 LayerNorm이 이 합을 출력 layer에 넘기기 전에 normalize한다. post-norm은 block의 출력이 언제나 LayerNorm을 지나므로(측정에서 모든 layer 8.00) 따로 둘 필요가 없다.
4. 위치 512~999에는 꺼낼 행이 없어 `IndexError`가 난다(§5.3). 표를 1024행으로 늘리면 오류는 사라지지만, 새 행 512~1023은 학습된 적 없는 초기값이라 위치 정보로 쓸 수 없다. 긴 입력으로 그 행을 학습해야 한다. sinusoidal positional encoding은 식으로 어느 위치든 계산되지만, 학습 때보다 긴 길이에서 잘 되는지는 원 논문도 측정하지 않은 추측이다.
5. `num_attention_heads` 9와 `hidden_size` 576에서 head 하나의 차원이 $576 / 9 = 64$이고, `k_proj`의 출력 크기는 `num_key_value_heads`와 그 차원의 곱 $3 \cdot 64 = 192$다. 원래 block이었다면 $\mathbf{W}_K$는 `(576, 576)`이다.

</details>

## 더 읽을거리

- [@Vaswani2017] §3.1·§3.3~§3.5·§5.4와 Table 3. block의 구성, position-wise FFN, sinusoidal positional encoding과 그 가설, dropout의 자리, base·big 모델의 크기가 있다
- [@Xiong2020] layer normalization의 자리에 따른 초기화 시점의 gradient를 분석하고, Pre-LN Transformer를 warmup 없이 학습한 실험을 보인다
- [@Radford2018] §4.1. GPT의 크기, GELU, learned position embedding, dropout 설정이 있다
- [@Devlin2019] BERT의 입력 embedding 구성, feed-forward 크기 $4H$(이 책의 $4D$), positional embedding을 배운 길이가 있다
- [@PyTorch2026q] `torch.nn.TransformerEncoderLayer`·`torch.nn.TransformerEncoder` 문서와 소스. `norm_first`, dropout의 자리, 같은 초기값에 대한 경고가 있다
- [@HuggingFace2026m] transformers 라이브러리의 Llama 구현 소스. SmolLM2가 쓰는 pre-norm decoder layer, RMSNorm, matrix 셋으로 된 MLP가 있다
