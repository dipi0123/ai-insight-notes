# 5.4 embedding과 token

> **수준** L3 · **선수** [2.1 vector·matrix·tensor](../part02-math-and-tools/02-01-vectors-matrices-tensors.md), [4.2 neuron과 multilayer perceptron](../part04-deep-learning/04-02-neurons-mlp.md), [4.4 loss function](../part04-deep-learning/04-04-loss-functions.md), [5.1 convolutional neural network(CNN)](05-01-cnn.md) · **이 장의 질문** 단어나 이미지 조각은 어떻게 벡터가 되나? 임베딩 공간의 거리는 무엇을 뜻하나?

## 한눈에

- 글은 tokenizer(토크나이저)가 token(토큰)으로 나누고 token id(토큰 ID)로 바꾼다. SmolLM2-135M의 tokenizer는 "The cat sat on the mat."을 token 7개로, " tokenization"을 " token"과 "ization" 둘로 나눴다. embedding layer(임베딩 층)는 weight(가중치) `(V, D)`에서 id의 행을 꺼내 `(B, T)`를 `(B, T, D)`로 바꾼다. 이 weight는 학습하는 parameter(파라미터)이고, batch(배치) 하나의 backward에서 gradient(기울기)를 받는 행은 그 batch에 나온 id의 행뿐이다.
- 이미지는 $p \times p$ patch(패치)로 잘라 펴고, 모든 patch에 같은 fully connected layer(완전 연결 층, PyTorch의 `nn.Linear`)를 걸어 vector(벡터)로 만든다. `(B, C, H, W)`가 `(B, N, C·p²)`를 거쳐 `(B, N, D)`가 되고, $N = HW/p^2$이다. 이 patch embedding은 kernel(커널)과 stride가 $p$인 convolution(합성곱)과 같은 계산이어서, 같은 weight를 넣자 출력의 최대 차이가 0.0이었다.
- embedding(임베딩) 사이의 거리는 학습이 만든다. 비슷한 문맥에 자주 나오는 단어는 embedding 공간에서 가깝고, 그래서 뜻이 비슷한 단어가 이웃이 되는 일이 많다. SmolLM2에서 " seven"과 cosine similarity(코사인 유사도)가 가장 큰 token은 " eight"(0.89)였다. 뜻이 같은 단어가 아니라 비슷하게 쓰이는 단어다. 다음 token의 group이 앞 token의 group으로 정해지는 synthetic data(합성 데이터)로 작은 모델을 학습하자, 같은 group의 embedding끼리 평균 cosine similarity가 학습 전 0 근처에서 0.739 ± 0.030(seed(시드) 0~4)으로 올랐다.
- 출력 layer(층)의 weight도 `(V, D)`라서 행마다 token 하나의 vector다. weight tying은 이 weight를 입력 embedding과 같은 tensor(텐서) 하나로 쓰고, logit(로짓)을 $\mathbf{H}\mathbf{E}^\top$로 계산한다. SmolLM2는 두 weight가 같은 메모리를 쓰고, 묶지 않았다면 parameter가 28,311,552개 더 많았다.

## 1. token에서 vector로

[2.1장 §3.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#32-문장-token-id에서-vector-열로)에서 글이 vector 열이 되는 길을 보았다. 글을 token으로 나누고, token마다 vocabulary(어휘) 안의 번호인 token id를 붙이고, id로 embedding matrix(행렬)의 행을 꺼낸다. one-hot vector에 embedding matrix를 곱한 것과 그 행을 바로 꺼낸 것은 같았다. Google의 용어집은 token을 language model(언어 모델)이 학습하고 예측하는 원자 단위로 정의하고, 흔히 word·character·subword 가운데 하나라고 쓴다 [@Google2026]. 이 장은 그 matrix의 값이 어떻게 정해지는지(§2, §5), 이미지도 같은 모양의 vector 열이 되는지(§3), 그 vector 사이의 거리가 무엇을 뜻하는지(§4~§6)를 본다.

실제 language model로 확인한다. [2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)에서 불러 본 SmolLM2-135M을 같은 revision으로 쓴다. model card(모델 카드)의 사용 예처럼 tokenizer는 `AutoTokenizer.from_pretrained`로 불러온다 [@HuggingFace2025]. embedding만 필요하므로 모델 전체를 만들지 않고 [2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)의 `safe_open`으로 embedding tensor 하나만 읽는다. 이 revision의 `model.safetensors`는 269MB이고, 같은 저장소에 tokenizer 파일이 함께 있다 [@HuggingFace2025]. 캐시가 없으면 이 장의 SmolLM2 블록이 처음 실행될 때 그 파일들을 받는다. 이 장의 출력은 캐시만 읽도록 `HF_HUB_OFFLINE=1`을 붙여 돌린 것이다.

```python
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
for text in ["The cat sat on the mat.", " tokenization"]:
    ids = tok(text)["input_ids"]
    print(ids, [tok.decode([i]) for i in ids])
batch = tok(["The cat sat on the mat."], return_tensors="pt")["input_ids"]   # (B, T)
path = hf_hub_download(REPO, "model.safetensors", revision=REV)
with safe_open(path, framework="pt") as f:
    E = f.get_tensor("model.embed_tokens.weight").float()   # (V, D)
print(tuple(batch.shape), tuple(E.shape), tuple(E[batch].shape))
```

```text
[504, 2644, 2643, 335, 260, 1171, 30] ['The', ' cat', ' sat', ' on', ' the', ' mat', '.']
[9624, 1237] [' token', 'ization']
(1, 7) (49152, 576) (1, 7, 576)
```

문장 하나가 token 7개가 됐다. 둘째 token부터는 앞의 띄어쓰기가 token에 붙어 `' cat'`처럼 나오고, 마침표는 따로 token 하나다. 단어 하나가 token 하나라는 보장은 없다. `' tokenization'`은 `' token'`과 `'ization'` 둘로 나뉘었다. 글을 어떤 규칙으로 나누는지는 [7.1장 §3.3](../part07-language-models/07-01-tokenization.md#33-smollm2가--tokenization을-나누는-순서)에서 본다. 이 장에서 중요한 것은 그 결과가 정수 id의 열이라는 점이다.

마지막 줄이 shape의 흐름이다. id는 `(B, T)` = `(1, 7)`이고, embedding matrix `E`는 `(V, D)` = `(49152, 576)`이다. `E[batch]`처럼 id tensor로 행을 꺼내면 id 하나가 길이 576인 vector 하나로 바뀌어 `(B, T, D)` = `(1, 7, 576)`이 된다. 이 행 꺼내기가 embedding layer가 하는 일 전부다. 다음 절은 이 matrix가 무엇을 담는지, 학습이 이 matrix의 어디를 바꾸는지 본다.

## 2. embedding layer는 무엇을 배우나

### 2.1 학습하는 lookup table

[2.1장 §3.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#32-문장-token-id에서-vector-열로)에서 본 대로 one-hot vector 공간에서는 서로 다른 두 token의 Euclidean distance(유클리드 거리)가 모두 $\sqrt{2}$다. Goodfellow 등은 one-hot 공간에서 모든 단어가 서로 같은 거리에 있어서 language model이 「이웃」에서 정보를 거의 끌어오지 못하고, 문맥이 글자 그대로 반복된 학습 예만 국소적인 generalization(일반화)에 쓸모 있다고 쓴다 [@Goodfellow2016]. 이를 넘으려면 language model이 한 단어와 뜻이 비슷한 다른 단어 사이에 지식을 공유할 수 있어야 한다 [@Goodfellow2016].

Goodfellow 등은 단어의 distributed representation(분산 표현, 단어마다 학습한 실수 vector)으로 이 문제를 넘으려는 language model 계열을 neural language model이라 부른다 [@Goodfellow2016]. Bengio 등의 neural probabilistic language model은 vocabulary의 단어마다 실수 vector를 하나씩 두고, 단어 열의 확률을 이 vector로 나타내며, vector와 확률 함수의 parameter를 함께 배운다 [@Bengio2003]. 논문은 단어 $i$를 vector $C(i) \in \mathbb{R}^m$으로 보내는 mapping $C$를 실제로는 $|V| \times m$ 크기의 parameter matrix로 둔다 [@Bengio2003]. 원문의 $|V|$는 vocabulary 크기로 이 장의 $V$이고, $m$은 이 장의 $D$다. 행 $i$가 단어 $i$의 vector다 [@Bengio2003]. 입력 단어의 id로 이 matrix에서 행을 찾아 쓰고(table look-up), 문맥의 모든 단어가 같은 matrix를 함께 쓴다 [@Bengio2003]. 이 matrix에는 nonlinearity(비선형성)가 없다 [@Bengio2003]. vector의 차원 $m$(실험에서 30, 60, 100)은 vocabulary 크기(예: 17,000)보다 훨씬 작다 [@Bengio2003]. 이 모델의 free parameter 수는 vocabulary 크기에 linear하게만 늘어난다 [@Bengio2003]. 단어 열의 확률을 표로 그대로 두는 것과 비교하면 차이가 크다. 같은 논문은 vocabulary가 100,000개인 언어에서 연속한 단어 10개의 joint distribution(결합 분포)을 그대로 모델링하면 free parameter가 잠재적으로 $100{,}000^{10} - 1 = 10^{50} - 1$개라고 셈한다 [@Bengio2003]. 이 vector는 사전 지식으로 초기화할 수도 있지만 학습으로 정한다 [@Bengio2003].

이 matrix가 지금의 embedding layer다. Google의 용어집은 embedding layer를 고차원 categorical feature(범주형 특징)에서 더 낮은 차원의 embedding vector를 점차 배우는 특수한 hidden layer(은닉층)로 정의한다 [@Google2026]. PyTorch의 `nn.Embedding`은 정해진 크기의 사전에 대한 embedding을 담는 lookup table이다 [@PyTorch2026]. 그 weight `(num_embeddings, embedding_dim)`, 곧 `(V, D)`는 학습하는 parameter이고, 기본으로 standard normal distribution(표준 정규 분포) $\mathcal{N}(0, 1)$에서 초기화된다 [@PyTorch2026]. [4.2장 §4.3](../part04-deep-learning/04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)의 `nn.Linear`가 $U(-\sqrt{k}, \sqrt{k})$($k$는 입력 수의 역수)에서 시작하는 것과 기본값이 다르다. 함수 버전 `F.embedding`은 weight matrix와 index를 받아 행을 꺼내는 같은 계산을 한다 [@PyTorch2026o].

**parameter 수.** embedding layer 하나는 $V \cdot D$개다. SmolLM2-135M은 $49{,}152 \times 576 = 28{,}311{,}552$개로, [2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)에서 센 대로 전체 134,515,008개의 21%다. 이 크기는 layer 수와 상관없이 vocabulary 크기와 $D$로만 정해진다. 작은 language model을 설계할 때 vocabulary를 크게 잡으면 parameter의 많은 몫이 여기에 간다.

### 2.2 쓰인 행만 gradient를 받는다

학습이 이 matrix의 어디를 바꾸는지 실행으로 본다. vocabulary 10개, $D = 4$인 embedding에 id 셋이 든 batch를 넣고, 출력 원소를 모두 더해 backward한다. id 0은 `padding_idx`로 정했다. 여기서는 길이가 다른 문장을 한 batch에 묶을 때 빈 자리를 채우는 id로 쓴다고 하자. PyTorch 문서는 `padding_idx`의 행이 gradient에 기여하지 않아 학습 중 갱신되지 않고, 새로 만든 `nn.Embedding`에서 이 행은 기본으로 모두 0이라고 적는다 [@PyTorch2026].

```python
import torch
from torch import nn

torch.manual_seed(0)
emb = nn.Embedding(10, 4, padding_idx=0)                # V = 10, D = 4, id 0은 padding
print(emb.weight[0].tolist(), emb.weight.requires_grad)
ids = torch.tensor([[3, 5, 3], [7, 0, 0]])              # (B, T) = (2, 3), 끝의 0은 padding
out = emb(ids)                                          # (B, T, D) = (2, 3, 4)
out.sum().backward()                                    # 출력 원소마다 gradient 1
nonzero = emb.weight.grad.abs().sum(dim=1).nonzero().flatten()
print(tuple(out.shape), nonzero.tolist())               # gradient가 0이 아닌 행
print(emb.weight.grad[[3, 5, 7]])                       # 두 번 나온 id 3의 행은 2
```

```text
[0.0, 0.0, 0.0, 0.0] True
(2, 3, 4) [3, 5, 7]
tensor([[2., 2., 2., 2.],
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]])
```

weight는 `requires_grad`가 켜진 parameter이고, padding(패딩) 행은 0으로 시작했다. backward 뒤 gradient가 0이 아닌 행은 3, 5, 7뿐이다. batch에 나오지 않은 id 1·2·4·6·8·9의 행과 padding id 0의 행은 gradient가 0이다. 두 번 나온 id 3의 행은 gradient가 2로, 나온 자리마다의 gradient가 더해졌다.

까닭은 lookup을 one-hot vector의 matrix multiplication(행렬 곱)으로 보면 나온다. 위치 $BT$개의 one-hot vector를 행으로 쌓은 `(BT, V)` matrix를 $\mathbf{X}$, 출력 `(BT, D)`에 대한 loss(손실)의 gradient를 $\mathbf{G}$라 하자. 출력이 $\mathbf{X}\mathbf{E}$이므로 embedding matrix의 gradient는 [4.3장 §3.3](../part04-deep-learning/04-03-backpropagation.md#33-weight-gradient는-outer-product의-합이다)의 weight gradient와 같은 꼴이다.

$$\frac{\partial L}{\partial \mathbf{E}} = \mathbf{X}^\top\mathbf{G}, \qquad \left(\frac{\partial L}{\partial \mathbf{E}}\right)_{i} = \sum_{t:\ \mathrm{id}_t = i} \mathbf{g}_t$$

$L$은 scalar(스칼라) loss, $\mathbf{E}$는 `(V, D)` embedding matrix, $\mathrm{id}_t$는 위치 $t$의 token id, $\mathbf{g}_t$는 $\mathbf{G}$의 $t$번째 행이다. $\mathbf{X}^\top$의 $i$번째 행은 id가 $i$인 위치에서만 1이므로, 행 $i$의 gradient는 id $i$가 나온 위치의 gradient를 모두 더한 것이다. 나오지 않은 id의 행은 더할 것이 없어 0이다. 위 코드에서 $\mathbf{g}_t$가 모두 1이라 id 3의 행이 2가 됐다.

Bengio 등도 예 하나를 본 뒤에는 parameter의 많은 부분을 갱신할 필요가 없고, 입력 window에 나오지 않은 단어의 vector가 그렇다고 쓴다 [@Bengio2003]. Press·Wolf는 출력 layer와 묶지 않은 모델을 stochastic gradient descent(SGD, 확률적 경사 하강법)로 학습하면 입력 embedding에서 매 step 갱신되는 행이 현재 입력 단어의 행뿐이라, 드문 단어의 vector는 학습 내내 몇 번밖에 갱신되지 않는다고 지적한다 [@Press2017].

> **주의** gradient가 0인 행과 바뀌지 않는 행은 다르다. 아래는 첫 step에 id 1이 나오고 둘째 step에는 나오지 않는 학습이다. 둘째 step에서 행 1의 gradient는 0이다.

```python
import torch
from torch import nn

for name in ["SGD", "Adam"]:
    torch.manual_seed(0)
    emb = nn.Embedding(10, 4)
    opt = getattr(torch.optim, name)(emb.parameters(), lr=0.1)
    for ids in [torch.tensor([1, 2]), torch.tensor([3])]:   # 둘째 step의 batch에는 id 1이 없다
        before = emb.weight[1].detach().clone()
        opt.zero_grad()
        emb(ids).pow(2).sum().backward()
        opt.step()
    print(name, emb.weight.grad[1].abs().max().item(), (emb.weight[1] - before).abs().max().item())
```

```text
SGD 0.0 0.0
Adam 0.0 0.06700587272644043
```

두 optimizer(옵티마이저) 모두 둘째 step에서 행 1의 gradient가 0이었다. momentum(모멘텀) 없는 SGD는 그 행을 그대로 두었지만, Adam은 행 1을 최대 0.067만큼 옮겼다. Adam은 지난 gradient의 exponential moving average(지수 이동 평균)로 걸음을 정하므로([4.5장 §3.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#33-adam-momentum과-rmsprop을-합친다)), 첫 step에 쌓인 값이 둘째 step에도 행 1을 움직인다. weight decay(가중치 감쇠)도 gradient와 상관없이 모든 행을 줄인다([4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)). 위 두 step을 `AdamW`(기본 `weight_decay` 0.01)로 돌리면, 한 번도 나오지 않은 id 0·4~9의 행도 최대 0.0037만큼 바뀌어 있었다. 「batch에 없는 행은 gradient가 0이다」는 backward에 대한 말이고, 「갱신되지 않는다」는 optimizer까지 보아야 하는 말이다.

> **핵심** embedding layer는 `(V, D)` weight에서 id의 행을 꺼내는 layer이고, 그 weight는 학습하는 parameter다. backward에서 gradient를 받는 행은 batch에 나온 id의 행뿐이고, 여러 번 나온 id는 나온 자리의 gradient를 더해 받는다.

## 3. 이미지 조각을 vector로

token 열을 받는 구조에 이미지를 넣으려면 이미지도 vector 열로 바꿔야 한다. Dosovitskiy 등의 Vision Transformer(ViT)가 그렇게 한다. 표준 Transformer는 token embedding의 1차원 열을 입력으로 받으므로, 2차원 이미지를 펴진 patch의 열로 reshape한다 [@Dosovitskiy2021]. 이 장에서 $p$는 patch 한 변의 픽셀 수다([5.1장 §4.1](05-01-cnn.md#41-padding)의 padding이 아니다).

이미지 `(C, H, W)`를 겹치지 않는 $p \times p$ 조각으로 자르면 조각은 $N = HW/p^2$개다. 이 수가 Transformer가 받는 입력 열의 길이가 된다 [@Dosovitskiy2021]. 조각 하나는 channel(채널)마다 $p^2$개씩, 모두 $C p^2$개의 숫자이고, 이것을 한 줄로 편다. Transformer는 모든 layer에서 같은 크기 $D$의 vector를 쓰므로(까닭은 [5.6장 §1](05-06-transformer.md#1-block-한-장의-그림)에서 본다), 펴진 patch를 학습하는 linear projection(투영)으로 $D$차원에 보낸다 [@Dosovitskiy2021]. 이 projection의 출력을 patch embedding이라 부른다 [@Dosovitskiy2021]. batch를 붙인 shape로 쓰면 다음과 같다.

$$(B, C, H, W) \;\rightarrow\; (B, N, C p^2) \;\rightarrow\; (B, N, D)$$

원 논문은 이미지를 $H \times W \times C$ 순서로, patch 크기를 $P$로, projection matrix를 $(P^2 \cdot C) \times D$ 크기의 $\mathbf{E}$로 쓴다 [@Dosovitskiy2021]. 이 책은 PyTorch 순서 `(B, C, H, W)`와 `nn.Linear`의 `(out, in)` weight를 쓴다.

![이미지를 patch로 잘라 펴고 같은 Linear로 vector를 만드는 과정](../figures/05-04-patches.svg)

그림: (3, 32, 32) 이미지를 $p = 8$로 자르면 patch가 $4 \times 4 = 16$개다. 왼쪽 위부터 행 순서로 늘어놓고, patch 하나의 숫자 $3 \cdot 8 \cdot 8 = 192$개를 channel 순서로 편 뒤, 모든 patch에 같은 `Linear(192, D)`를 건다.

§1의 token은 id로 행을 꺼냈지만 patch는 행을 꺼낼 id가 없다. 픽셀 값 자체가 입력이라 linear layer로 곱한다. 두 길 모두 출력은 위치마다 $D$개 숫자인 vector 열이다.

**convolution과 같은 계산이다.** 겹치지 않는 창마다 같은 weight로 dot product(내적)를 하는 것은 [5.1장 §3](05-01-cnn.md#3-channel과-feature-map)의 convolution이 stride를 창 크기와 같게 둔 경우다. `nn.Conv2d`는 weight와 입력의 cross-correlation(교차 상관)을 계산하고, stride가 창이 옮겨 가는 보폭을 정한다 [@PyTorch2026]. weight shape는 `(out_channels, in_channels/groups, kernel_size[0], kernel_size[1])`다 [@PyTorch2026]. 그래서 `Linear(C·p², D)`의 weight `(D, C·p²)`를 `(D, C, p, p)`로 바꿔 넣은 `Conv2d(C, D, kernel_size=p, stride=p)`는 patch마다 같은 값을 낼 것이다. 실행으로 확인한다.

```python
import torch
from torch import nn

torch.manual_seed(0)
B, C, H, W, p, D = 2, 3, 32, 32, 8, 16
x = torch.randn(B, C, H, W)
patches = (x.reshape(B, C, H // p, p, W // p, p)
           .permute(0, 2, 4, 1, 3, 5)                   # (B, H/p, W/p, C, p, p)
           .reshape(B, -1, C * p * p))                  # (B, N, C·p²)
proj = nn.Linear(C * p * p, D)                          # patch 하나를 D차원 vector로
z = proj(patches)                                       # (B, N, D)
conv = nn.Conv2d(C, D, kernel_size=p, stride=p)
with torch.no_grad():                                   # 같은 weight를 (D, C, p, p)로 옮긴다
    conv.weight.copy_(proj.weight.reshape(D, C, p, p))
    conv.bias.copy_(proj.bias)
zc = conv(x).flatten(2).transpose(1, 2)                 # (B, D, H/p, W/p) → (B, N, D)
print(tuple(patches.shape), tuple(z.shape), tuple(zc.shape))
print((z - zc).abs().max().item())
```

```text
(2, 16, 192) (2, 16, 16) (2, 16, 16)
0.0
```

`reshape`와 `permute`([2.5장 §3.3](../part02-math-and-tools/02-05-pytorch-basics.md#33-shape-바꾸기와-합치기))가 이미지를 patch 16개로 잘랐다. `(B, C, H/p, p, W/p, p)`로 나눈 뒤 patch 위치 축 둘을 앞으로 보내고, 나머지 `(C, p, p)`를 한 줄로 편다. 펴는 순서가 conv weight의 `(C, p, p)` 순서와 같아야 같은 weight를 쓸 수 있다. 두 길의 출력은 둘 다 `(2, 16, 16)`이고 최대 차이는 0.0이다. conv 출력의 높이는 [5.1장 §4.3](05-01-cnn.md#43-출력-크기-식)의 식에 padding 0을 넣은 $\lfloor (32 - 8)/8 \rfloor + 1 = 4$로, $H/p$와 같다. projection의 parameter는 $192 \cdot 16 + 16 = 3{,}088$개이고, patch 수와 상관없다.

**ViT는 이 뒤에 무엇을 더하나.** Dosovitskiy 등은 patch embedding에 position embedding을 더해 위치 정보를 남긴다 [@Dosovitskiy2021]. 위치를 vector에 넣는 법은 [5.6장 §5](05-06-transformer.md#5-위치-정보), ViT 전체는 [6.3장 §1](../part06-computer-vision/06-03-vit-swin.md#1-vit-조립)에서 본다. 같은 논문은 이미지의 2차원 이웃 구조가 모델 처음에 이미지를 patch로 자를 때와 fine-tuning(파인튜닝) 때 해상도가 다른 이미지에 맞춰 position embedding을 조절할 때만 쓰인다고 쓴다 [@Dosovitskiy2021]. 모든 layer가 이웃 픽셀끼리 계산하는 [5.1장](05-01-cnn.md)의 convolutional neural network(CNN, 합성곱 신경망)와 다른 점이다. CNN의 feature map에서 patch를 뽑아 같은 projection을 거는 hybrid 구조도 있고, 그때 patch 크기는 1×1일 수도 있다 [@Dosovitskiy2021].

**patch 크기는 열의 길이를 정한다.** 열의 길이는 patch 크기의 제곱에 반비례하므로, patch가 작은 모델일수록 계산 비용이 크다 [@Dosovitskiy2021]. 224×224 이미지에서 $p = 32$이면 $N = 224 \cdot 224 / 1024 = 49$이고, $p = 14$이면 $N = 256$이다. 이름 ViT-L/16은 「Large」 변형에 16×16 patch를 쓴다는 뜻이다 [@Dosovitskiy2021]. 열이 길어지면 attention의 계산이 어떻게 늘어나는지는 [5.5장 §7](05-05-attention.md#7-길이에-따른-계산량과-메모리)에서 본다.

> **핵심** 이미지는 $p \times p$ patch로 잘라 펴고 모든 patch에 같은 linear layer를 걸어 vector 열 `(B, N, D)`가 된다. $N = HW/p^2$이고, 이 계산은 kernel과 stride가 $p$인 convolution과 같다.

## 4. 거리는 무엇을 뜻하나

### 4.1 비슷함을 재는 법

embedding을 비교할 때는 [2.1장 §4.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#43-norm과-cosine-similarity)의 cosine similarity를 흔히 쓴다. 두 vector의 dot product를 두 norm(노름)의 곱으로 나눈 값으로, 길이와 상관없이 방향이 같은 정도를 −1에서 1 사이로 잰다. Google의 용어집은 embedding 공간에서 두 embedding의 dot product를 비슷함의 척도로 든다 [@Google2026]. Mikolov 등은 단어 관계를 물을 때 vector 공간에서 cosine으로 잰 거리가 가장 가까운 단어를 찾는다 [@Mikolov2013].

세 척도는 길이를 1로 맞추면 하나로 모인다. 길이가 1인 두 vector는 dot product가 곧 cosine similarity이고, Euclidean distance는 그 값으로 정해진다.

$$\lVert\mathbf{a} - \mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\,\mathbf{a}^\top\mathbf{b} = 2 - 2\cos\theta$$

$\mathbf{a}$와 $\mathbf{b}$는 길이 1인 vector, $\theta$는 둘 사이의 각이다. cosine similarity가 0.9이면 거리의 제곱은 $2 - 1.8 = 0.2$, 거리는 0.447이고, 0.5이면 거리가 1이다. 그래서 길이를 1로 맞춘 embedding에서는 cosine similarity가 큰 순서와 Euclidean distance가 작은 순서가 같다. PyTorch의 `F.normalize`는 지정한 축을 따라 vector를 Euclidean norm으로 나누고 [@PyTorch2026o], `F.cosine_similarity`는 지정한 축을 따라 cosine similarity를 계산한다 [@PyTorch2026o].

### 4.2 무엇이 가까워지나

Goodfellow 등은 §2.1에서 본, 단어마다 학습한 vector를 word embedding(단어 임베딩)이라 부른다 [@Goodfellow2016]. one-hot vector로 나타낸 단어는 vocabulary 크기 차원 공간의 점이고, word embedding은 그 점들을 더 낮은 차원의 feature 공간에 놓는다 [@Goodfellow2016]. embedding 공간에서는 비슷한 문맥에 자주 나오는 단어가 서로 가깝다 [@Goodfellow2016]. 그 결과 뜻이 비슷한 단어가 이웃이 되는 일이 많다 [@Goodfellow2016]. 「많다」이지 「언제나」가 아니다. Google의 Machine Learning Crash Course도 단어의 문맥을 예측하도록 학습한 모델은 비슷한 문맥에 나오는 단어가 뜻으로도 관련 있다고 가정한다고 쓴다 [@Google2026j]. 거리가 「비슷하게 쓰인다」를 재고, 뜻의 비슷함은 그 결과로 따라오는 경우가 많다는 것이다.

그렇게 되면 무엇이 좋은가. neural language model은 한 단어(와 그 문맥)와 비슷한 다른 단어·문맥 사이에 통계적 근거를 공유한다 [@Goodfellow2016]. 예를 들어 dog와 cat의 표현이 많은 속성을 공유하면, cat이 든 문장이 dog가 든 문장의 예측에 도움이 되고 그 반대도 같다 [@Goodfellow2016]. Bengio 등은 처음 보는 단어 열이라도 본 문장의 단어와 표현이 가까운 단어로 이뤄지면 높은 확률을 받아 generalization이 된다고 설명한다 [@Bengio2003]. 확률 함수가 feature 값의 매끄러운 함수라서 feature가 조금 바뀌면 확률도 조금만 바뀌기 때문이다 [@Bengio2003].

### 4.3 SmolLM2의 이웃

실제 language model의 embedding에서 이웃을 찾아본다. 먼저 한 가지를 짚는다. SmolLM2는 `config.json`의 `tie_word_embeddings`가 true다 [@HuggingFace2025]. 그래서 아래 matrix는 출력 layer와 같은 weight이고([2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일), 자세히는 §6), 입력 쪽 학습과 출력 쪽 학습이 함께 만든 값이다.

embedding의 행을 모두 길이 1로 맞추면 matrix와 vector의 곱 한 번으로 한 token과 vocabulary 전체의 cosine similarity가 나온다. `torch.topk`는 지정한 축에서 가장 큰 $k$개의 값과 위치를 돌려준다 [@PyTorch2026o]. 상위 6개에서 자기 자신을 빼고 이웃 5개를 본다.

```python
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
path = hf_hub_download(REPO, "model.safetensors", revision=REV)
with safe_open(path, framework="pt") as f:
    E = f.get_tensor("model.embed_tokens.weight").float()   # (V, D) = (49152, 576)
En = F.normalize(E, dim=1)                              # 행마다 길이 1
for w in [" Monday", " seven", " Paris", " king"]:
    (i,) = tok.encode(w)                                # token 하나여야 풀린다
    sim, idx = (En @ En[i]).topk(6)                     # cosine similarity 상위 6개
    print(repr(w), [(tok.decode(j), round(s, 2)) for s, j in zip(sim.tolist()[1:], idx.tolist()[1:])])
```

```text
' Monday' [(' Tuesday', 0.92), (' Wednesday', 0.9), (' Thursday', 0.9), (' Saturday', 0.85), (' Friday', 0.84)]
' seven' [(' eight', 0.89), (' six', 0.89), (' nine', 0.88), (' five', 0.84), (' four', 0.79)]
' Paris' [('Paris', 0.83), (' London', 0.6), (' Berlin', 0.59), (' Montreal', 0.58), (' France', 0.58)]
' king' [(' King', 0.84), ('King', 0.73), (' kings', 0.72), (' queen', 0.62), (' Queen', 0.62)]
```

네 단어는 모두 token 하나였다. 읽을 것은 셋이다.

- **이웃이 같은 뜻의 단어만은 아니다.** " Monday"의 이웃 다섯은 모두 다른 요일이고, " seven"의 이웃은 " eight"·" six"·" nine"·" five"·" four"다. 월요일과 화요일, 7과 8은 뜻이 다르다. 문장에서 서로 바꿔 넣을 수 있는 자리에 쓰이는 단어다. §4.2의 「비슷한 문맥에 자주 나오는 단어가 가깝다」와 맞는다.
- **표기만 다른 token이 따로 있고 서로 가깝다.** " king"의 가장 가까운 이웃은 대문자 " King"(0.84)이고, 띄어쓰기가 없는 "King"(0.73)과 복수형 " kings"(0.72)가 뒤를 잇는다. " Paris"와 띄어쓰기 없는 "Paris"도 0.83이다. tokenizer에게는 서로 다른 id이므로 embedding도 따로 배운다.
- **비슷함에는 여러 종류가 있다.** " Paris"의 이웃에는 다른 도시(" London"·" Berlin"·" Montreal")와 Paris가 속한 나라(" France")가 함께 있다. Mikolov 등은 단어끼리 여러 정도의 비슷함을 가질 수 있다고 보고 [@Mikolov2013], Goodfellow 등은 차원이 높은 embedding이 단어 사이의 여러 종류의 비슷함을 동시에 담을 수 있다고 쓴다 [@Goodfellow2016].

### 4.4 2차원으로 그려 보기

576차원은 그릴 수 없으니 2차원으로 줄여 본다. 요일·수·도시·왕족 단어 넷씩 16개의 행을 길이 1로 맞추고, 16개의 평균을 뺀 뒤 principal component analysis(PCA, 주성분 분석)의 앞 두 성분으로 projection했다. Goodfellow 등은 PCA를 최소제곱 재구성 오차 기준으로 정보를 가장 많이 남기는 dimensionality reduction(차원 축소) 방법으로 설명하고 [@Goodfellow2016], 평균을 뺀 데이터 matrix에 singular value decomposition(SVD, 특잇값 분해)을 하면 principal component를 얻는다고 쓴다 [@Goodfellow2016]. SVD는 matrix 하나를 세 matrix의 곱으로 나누는 계산이고, PyTorch에서는 `torch.linalg.svd`가 한다 [@PyTorch2026o]. 계산은 [코드 폴더](../code/part05/05-04-embeddings-tokens/README.md)의 `nbr_projection.py`에 있다.

![SmolLM2 input embedding에서 단어 16개를 2차원으로 projection한 그림](../figures/05-04-projection.svg)

그림: 요일(파랑 원)과 수(주황 사각형)는 범주마다 따로 모이고, 도시(초록 삼각형)와 왕족(보라 마름모)은 아래 왼쪽에 서로 붙어 있다. 앞 두 성분이 담은 것은 평균을 뺀 16개 vector의 제곱합 가운데 52%다.

16개끼리의 cosine similarity는 같은 범주끼리 평균 0.672, 다른 범주끼리 평균 0.190이었다. 그림에서 요일과 수가 따로 모인 것도 같은 내용이다. 그러나 이 그림은 보기 위한 것이다. 두 성분이 담은 것이 52%이니 나머지 절반은 그림에 없다. Goodfellow 등도 책의 2차원 embedding 그림이 보기 위한 것이고, 실제 응용의 embedding은 보통 차원이 더 높다고 쓴다 [@Goodfellow2016]. 그림의 축에도 뜻을 붙이지 않는다. Google의 Machine Learning Crash Course는 embedding 공간의 개별 차원이 사람이 이해할 수 있는 뜻을 갖는 일은 드물다고 쓴다 [@Google2026j].

### 4.5 input embedding과 hidden state

§4.3의 이웃은 문맥이 없다. 행 하나는 token 하나에 고정되어, " bank"가 은행이든 강둑이든 같은 vector다. Peters 등은 이전의 word vector 학습법이 단어마다 문맥과 상관없는 표현 하나만 허용한다고 지적하고 [@Peters2018], 자신들의 ELMo 표현은 전통적인 word type embedding(단어 종류마다 vector가 하나인 embedding)과 달리, 문장에 나온 단어 하나하나에 입력 문장 전체의 함수인 표현을 준다고 쓴다 [@Peters2018]. Google의 Machine Learning Crash Course는 단어마다 vector가 하나인 것을 static embedding이라 부르고 [@Google2026j], contextual embedding은 주변 단어의 정보를 담아 한 단어를 여러 embedding으로 나타낸다고 쓴다 [@Google2026j].

language model 안에서는 [2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)의 hidden state(은닉 상태), 곧 token마다 모델 본체가 내는 vector가 문맥을 반영한다. [5.3장 §2.1](05-03-rnn.md#21-hidden-state)의 recurrent neural network(RNN, 순환 신경망)가 time step마다 넘기는 hidden state와 같은 이름이지만, 여기서는 layer가 위치마다 내는 vector를 말한다. " bank"로 끝나는 두 문장을 SmolLM2에 넣어, 입력 embedding과 마지막 hidden state를 비교한다. 이 블록은 모델 전체를 float32로 불러온다.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
E = model.get_input_embeddings().weight                 # (V, D)
first, last = [], []
for text in ["I deposited money at the bank", "We sat on the river bank"]:
    batch = tok(text, return_tensors="pt")
    with torch.no_grad():
        hs = model(**batch, output_hidden_states=True).hidden_states
    i = batch["input_ids"][0, -1]
    first.append(hs[0][0, -1])                          # 입력 embedding
    last.append(hs[-1][0, -1])                          # 마지막 hidden state
    print(repr(tok.decode(i)), (hs[0][0, -1] - E[i]).abs().max().item())
print(F.cosine_similarity(*first, dim=0).item(), F.cosine_similarity(*last, dim=0).item())
```

```text
' bank' 0.0
' bank' 0.0
1.0 0.6849147081375122
```

두 문장의 마지막 token은 모두 " bank"였다. `hidden_states`의 첫 값은 embedding의 그 행과 최대 차이 0.0으로 같고, 두 문장 사이의 cosine similarity도 1.0이다. 입력 embedding은 문맥을 보지 않는다. 마지막 hidden state는 두 문장 사이의 cosine similarity가 0.685로, 같은 token이라도 앞의 문맥에 따라 달라졌다. [1.5장 §2.3](../part01-big-picture/01-05-landmark-models.md#23-sam-prompt로-찾을-대상을-정한다)에서 본 넓은 뜻의 embedding은 hidden state나 encoder(인코더) 출력까지 가리킨다. 이 장의 「embedding」은 그 가운데 입력 쪽 matrix의 행, 곧 문맥과 상관없는 vector를 가리킨다. 위치 정보를 더하는 법은 [5.6장 §5](05-06-transformer.md#5-위치-정보), layer를 거치며 쌓이는 representation은 [8.1장](../part08-pretraining/08-01-pretraining-representation.md#4-layer마다-쌓이는-것), 이미지와 글을 한 공간에 놓는 embedding은 11.1장에서 본다.

> **핵심** embedding 사이의 거리는 학습이 만든다. 비슷한 문맥에 자주 나오는 token이 가까워지고, 그래서 뜻이 비슷한 token이 이웃이 되는 일이 많지만 언제나는 아니다. 입력 embedding은 token마다 하나로 고정되고, 문맥은 그 뒤의 layer가 반영한다.

## 5. 학습이 만드는 구조

§4의 이웃이 학습에서 나왔다는 것을 직접 본다. 실제 글 대신, 무엇이 비슷해야 하는지 미리 아는 synthetic data를 만든다.

**설정.** token 24개를 group 4개로 나눈다. id 0~5가 group 0, 6~11이 group 1이다. 열은 group 0 → 1 → 2 → 3 → 0 순서로 돌고, group 안에서는 6개 중 하나를 고르게 무작위로 고른다. 그래서 다음 token의 group은 앞 token의 group이 정하고, 같은 group의 token은 다음에 올 token의 distribution이 같다. 모델은 앞 token 하나로 다음 token을 맞히는 `Embedding(24, 8)` → `Linear(8, 24)`이고, loss는 [4.4장 §3.2](../part04-deep-learning/04-04-loss-functions.md#32-nncrossentropyloss는-logit을-받는다)의 cross-entropy(교차 엔트로피)다. 출력 layer는 embedding과 묶지 않았다. 20,000쌍 전체를 batch 하나로 Adam(learning rate(학습률) 0.05)으로 300 step 학습하고, 학습 전후에 embedding 행끼리의 cosine similarity를 같은 group 안과 group 밖으로 나눠 평균한다. 설정과 「학습 뒤 group 안 평균이 group 밖 평균보다 크다」는 가설은 실행 전에 정해 두었다.

```python
import torch
from torch import nn

V, D, n_pairs = 24, 8, 20000                            # token 24개(group 4개 × 6), embedding 차원 8
g = torch.Generator().manual_seed(0)
seq = torch.arange(n_pairs + 1) % 4 * 6 + torch.randint(0, 6, (n_pairs + 1,), generator=g)   # group 0→1→2→3→0…
torch.manual_seed(0)
model = nn.Sequential(nn.Embedding(V, D), nn.Linear(D, V))   # 앞 token → 다음 token의 logit
opt = torch.optim.Adam(model.parameters(), lr=0.05)
same = (torch.arange(V) // 6)[:, None] == (torch.arange(V) // 6)[None]   # 같은 group인 쌍
def cos_in_out(E):                                      # group 안·밖 평균 cosine(자기 자신 쌍은 뺀다)
    C = nn.functional.cosine_similarity(E[:, None], E[None], dim=-1).fill_diagonal_(float("nan"))
    return round(C[same].nanmean().item(), 3), round(C[~same].mean().item(), 3)
for step in range(301):                                 # 20,000쌍 전체를 batch 하나로
    loss = nn.functional.cross_entropy(model(seq[:-1]), seq[1:])
    if step % 300 == 0:                                 # 학습 전(0)과 300 step 뒤
        print(step, round(loss.item(), 4), cos_in_out(model[0].weight.detach()))
    opt.zero_grad()
    loss.backward()
    opt.step()
```

```text
0 3.4315 (0.022, 0.007)
300 1.7883 (0.772, -0.249)
```

학습 전에는 group 안 평균이 0.022, 밖이 0.007로 둘 다 0 근처다. 300 step 뒤에는 group 안이 0.772, 밖이 −0.249다. 같은 group의 token은 서로 비슷한 방향을, 다른 group의 token과는 조금 반대 방향을 향하게 됐다.

**loss로 점검한다.** 학습 전 loss 3.4315는 [4.4장 §4.1](../part04-deep-learning/04-04-loss-functions.md#41-cross-entropy는-nat로-잰다)의 첫 loss 기준 $\log 24 = 3.1781$보다 조금 크다. 다음 token은 6개 중 하나를 고르게 고르므로, 이 task(과제)에서 기대할 수 있는 가장 작은 loss는 $\log 6 = 1.7918$이다. 끝 loss 1.7883은 그보다 조금 작다. 20,000쌍에서 실제로 센 빈도가 정확히 1/6씩은 아니어서, 이 데이터 자체의 최소 loss(앞 token마다 다음 token의 빈도로 계산한 조건부 entropy(엔트로피))가 1.7883이기 때문이다. 모델은 이 데이터가 허락하는 가장 낮은 loss에 닿았다.

같은 설정을 seed 0~4로 돌린 결과다.

| 잰 것 | 학습 전 | 300 step 뒤 |
|---|---|---|
| group 안 평균 cosine similarity | 0.000 ± 0.033 (−0.034~0.041) | 0.739 ± 0.030 (0.704~0.772) |
| group 밖 평균 cosine similarity | −0.012 ± 0.019 (−0.032~0.007) | −0.232 ± 0.019 (−0.252~−0.210) |
| loss | 3.2727~3.4315 | 1.789 ± 0.001 (1.788~1.790) |

± 뒤는 standard deviation(표준편차, seed 수 − 1로 나눔)이고 괄호는 최솟값~최댓값이다. 다섯 seed 모두에서 학습 뒤 group 안 평균이 0.70을 넘고 group 밖 평균이 0 아래였다. 데이터 최소 loss도 seed마다 계산했는데 1.788~1.789였고, 끝 loss와의 차이는 seed마다 0.0003 이하였다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32이고, 새 프로세스로 두 번 돌려 출력이 같았다. 다섯 seed를 함께 돌리는 코드는 [코드 폴더](../code/part05/05-04-embeddings-tokens/README.md)의 `group_embedding.py`에 있다.

![작은 학습 전후의 embedding cosine similarity matrix](../figures/05-04-group-cosine.svg)

그림: seed 0에서 embedding 24개끼리의 cosine similarity matrix다. 주황은 양수, 파랑은 음수이고, 선이 group 경계다. 학습 전(왼쪽)에는 대각선 말고는 무늬가 없고, 300 step 뒤(오른쪽)에는 대각선을 따라 6×6 주황 블록 넷이 생겼다.

**왜 같은 group이 모이나.** embedding 행 $\mathbf{e}_i$가 받는 gradient를 따라가 본다. logit은 $\mathbf{z} = \mathbf{W}\mathbf{e}_i + \mathbf{b}$이고, softmax(소프트맥스)와 cross-entropy를 묶은 loss의 logit gradient는 $\mathbf{q} - \mathbf{y}$다([4.3장 §5.1](../part04-deep-learning/04-03-backpropagation.md#51-softmax와-cross-entropy의-backward)). $\mathbf{W}$는 출력 layer의 `(V, D)` weight, $\mathbf{b}$는 bias(편향), $\mathbf{q}$는 softmax 확률, $\mathbf{y}$는 다음 token의 one-hot 정답이다. 그래서 $\mathbf{e}_i$의 gradient는 §2.2의 식대로 token $i$가 나온 자리마다의 $\mathbf{W}^\top(\mathbf{q} - \mathbf{y})$를 더한 것이다. 같은 group의 token은 정답 $\mathbf{y}$가 같은 6개 token 위에 고르게 퍼져 있다. 출력 layer $\mathbf{W}$도 모든 token이 함께 쓴다. 그래서 같은 group의 행들은 비슷한 gradient를 받고, 학습은 이 행들을 gradient의 반대 방향, 곧 다음 group의 token에 더 높은 확률을 주는 쪽으로 함께 옮긴다. 첫 step의 embedding gradient끼리 cosine similarity를 재 보면 seed 0~4에서 같은 group 안이 0.723 ± 0.086, group 밖이 −0.218 ± 0.032였다.

이 실험의 「비슷하다」는 「다음에 올 token의 distribution이 같다」는 뜻이다. 거리의 뜻은 학습 목표가 정한다. Google의 Machine Learning Crash Course도 embedding은 보통 task마다 달라서, 「Cereal」과 「breakfast sausage」가 시간대나 계절에 맞춰 요리를 추천하는 모델에서는 가깝지만 채식 여부를 가리는 모델에서는 멀 것이라고 쓴다 [@Google2026j]. neural network(신경망) 안에서 embedding을 학습하면 embedding layer의 weight는 비슷한 예의 embedding vector가 서로 가까워지는 쪽으로 학습된다 [@Google2026j]. 무엇이 비슷한 예인지를 정하는 것이 학습 목표다.

**word2vec.** word2vec은 이렇게 문맥을 맞히는 학습으로 문서 모음에서 단어마다 embedding 하나를 얻는다 [@Google2026j]. Mikolov 등은 두 구조를 제안했다. continuous bag-of-words(CBOW)는 문맥으로 현재 단어를 예측하고, Skip-gram은 현재 단어로 주변 단어를 예측한다 [@Mikolov2013]. §2.1의 Bengio 등 모델은 matrix에서 꺼낸 단어 vector들을 tanh hidden layer에 넣어 다음 단어의 확률을 계산한다 [@Bengio2003]. CBOW는 이 모델과 비슷하지만 nonlinear hidden layer를 없애고, 문맥 단어들의 vector를 평균해 쓰는 구조다 [@Mikolov2013]. 저자들은 16억 단어 데이터에서 좋은 word vector를 배우는 데 하루가 걸리지 않았다고 보고한다 [@Mikolov2013]. Skip-gram의 학습 목표는 문장이나 문서에서 주변 단어를 예측하는 데 쓸모 있는 단어 표현을 찾는 것이다 [@Mikolov2013b]. neural network만 embedding을 만드는 것은 아니다. Deerwester 등(1990)의 embedding은 SVD로 배운 것이었고, 뒤에 neural network가 그 일을 넘겨받았다 [@Goodfellow2016]. PCA 같은 dimensionality reduction 기법으로도 word embedding을 만들어 왔다 [@Google2026j].

> **핵심** embedding 공간의 거리는 학습 목표가 정한다. 같은 쪽으로 쓰이는 token은 비슷한 방향의 gradient를 받아 함께 움직인다. 다음 token을 맞히는 목표라면 「비슷하다」는 「다음에 올 token의 distribution이 비슷하다」는 뜻이다.

## 6. 출력 쪽의 embedding

### 6.1 출력 layer의 행도 token마다 vector다

language model의 출력 layer를 다시 본다. 마지막 hidden state $\mathbf{h}$(길이 $D$)를 vocabulary 크기 $V$의 logit으로 바꾸는 `nn.Linear(D, V)`의 weight는 `(V, D)`다([4.2장 §2](../part04-deep-learning/04-02-neurons-mlp.md#2-layer-neuron을-나란히)). 행 $j$와 $\mathbf{h}$의 dot product가 token $j$의 logit이다. 입력 embedding과 shape가 같고, 행마다 token 하나에 붙은 vector다.

Press·Wolf는 이 두 matrix에 이름을 붙인다. 흔한 neural network language model에서 현재 입력 단어는 word embedding matrix로 dense한 표현이 되고, 두 번째 matrix가 activation을 vocabulary 단어마다 점수 하나인 vector로 보낸다 [@Press2017]. 이들은 첫째 matrix를 input embedding, 둘째 matrix를 output embedding이라 부르고(원문 기호는 $U$와 $V$이고, 그 $V$는 vocabulary 크기가 아니다), 두 matrix 모두 비슷한 단어의 행이 비슷하기를 기대한다 [@Press2017]. output embedding에서는 서로 바꿔 쓸 수 있는 단어의 점수가 비슷해야 하기 때문이다 [@Press2017]. word2vec의 Skip-gram도 단어마다 「input」 vector와 「output」 vector를 따로 둔다 [@Mikolov2013b]. 두 matrix 모두에서 단어 표현을 배우고, 학습이 끝나면 input embedding을 돌려준다 [@Press2017].

갱신되는 방식은 다르다. §2.2에서 본 대로 input embedding은 매 step 현재 입력 단어의 행만 gradient를 받는다 [@Press2017]. output embedding은 매 step 모든 행이 갱신된다 [@Press2017]. softmax가 모든 token의 logit을 함께 쓰므로, 정답이 아닌 token의 행도 gradient를 받기 때문이다.

### 6.2 weight tying

Press·Wolf는 output embedding도 유효한 word embedding이라며, language model을 학습할 때 input embedding과 output embedding을 묶기를 권한다 [@Press2017]. 이것을 weight tying이라 한다. 묶은 모델은 두 matrix를 같은 matrix 하나로 두고, 그 matrix의 각 행은 input embedding 역할과 output embedding 역할에서 온 갱신의 합을 받는다 [@Press2017]. 같은 matrix를 $\mathbf{E}$라 하면 logit은 다음과 같다.

$$\mathbf{Z} = \mathbf{H}\mathbf{E}^\top$$

$\mathbf{H}$는 마지막 hidden state를 행으로 쌓은 `(T, D)` matrix, $\mathbf{E}$는 `(V, D)` embedding matrix, $\mathbf{Z}$는 `(T, V)` logit이다. 출력 layer에 bias가 없는 경우의 식이다. token $j$의 logit은 hidden state와 token $j$의 embedding의 dot product이므로, 다음 token의 점수가 §4의 「embedding과의 비슷함」으로 계산되는 셈이다.

```mermaid
flowchart TD
  A["token id (B, T)"] --> B["E에서 행 꺼내기<br/>(B, T, D)"]
  B --> C["block 여러 개"]
  C --> D["마지막 hidden state<br/>(B, T, D)"]
  D --> F["Eᵀ 곱하기<br/>logit (B, T, V)"]
  E["embedding matrix E<br/>(V, D)"] -.-> B
  E -.-> F
```

그림: weight tying을 한 language model. 같은 `(V, D)` matrix $\mathbf{E}$를 입력에서는 행을 꺼내는 데, 출력에서는 logit을 계산하는 데 쓴다. 사이의 block은 [5.6장 §1](05-06-transformer.md#1-block-한-장의-그림)에서 본다.

Press·Wolf의 실험에서 묶은 embedding은 묶지 않은 모델의 input embedding보다 output embedding에 더 비슷하게 변했다 [@Press2017]. tying은 word2vec에서는 해롭지만 neural network language model에서는 성능을 높였다 [@Press2017]. Penn Treebank의 word 단위 test perplexity(language model 평가 지표로 낮을수록 좋다, [7.4장 §3.1](../part07-language-models/07-04-language-model-evaluation.md#31-tokenizer와-단위))에서, 2층 long short-term memory(LSTM, 장단기 메모리, [5.3장](05-03-rnn.md))로 층마다 hidden 크기가 1,500인 Zaremba 등의 large 모델은 parameter 66M에 test perplexity 78.4였고, weight tying을 더하면 parameter 51M에 74.3이었다 [@Press2017]. neural network로 만든 machine translation(기계 번역) 모델에서는 성능을 해치지 않으면서 parameter 수를 원래의 절반 아래로 줄일 수 있었다 [@Press2017]. Transformer를 제안한 Vaswani 등은 학습한 embedding으로 입력 token과 출력 token을 $d_{\text{model}}$차원(이 장의 $D$) vector로 바꾼다 [@Vaswani2017]. 이 두 embedding layer와 softmax 앞 linear 변환이 같은 weight matrix를 함께 쓰고, embedding layer에서는 그 weight에 $\sqrt{d_{\text{model}}}$을 곱한다 [@Vaswani2017].

### 6.3 SmolLM2에서 확인하기

[2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)에서 본 SmolLM2의 weight 파일에는 출력 layer weight가 없었다. 불러온 모델에서 두 weight가 정말 같은 tensor인지 본다. `Tensor.data_ptr()`는 tensor 첫 원소의 주소를 돌려주고 [@PyTorch2026o], `Tensor.untyped_storage()`는 tensor 밑의 storage를 돌려준다 [@PyTorch2026o].

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
E, U = model.model.embed_tokens.weight, model.lm_head.weight
print(tuple(E.shape), tuple(U.shape), E.data_ptr() == U.data_ptr())
print(E.untyped_storage().data_ptr() == U.untyped_storage().data_ptr())
print(sum(p.numel() for p in model.parameters()))       # 같은 tensor는 한 번만 나온다
batch = tok(["The capital of France is"], return_tensors="pt")
with torch.no_grad():
    out = model(**batch, output_hidden_states=True)
h = out.hidden_states[-1]                               # (B, T, D)
print((h @ E.T - out.logits).abs().max().item())       # logit = h E^T
```

```text
(49152, 576) (49152, 576) True
True
134515008
0.0
```

입력 embedding `embed_tokens.weight`와 출력 layer `lm_head.weight`는 둘 다 `(49152, 576)`이고, 첫 원소의 주소와 storage가 같다. 같은 메모리를 쓰는 tensor 하나다. `parameters()`는 같은 parameter를 한 번만 내므로 원소 수의 합은 134,515,008로, 2.6장에서 weight 파일의 header로 센 수와 같다. 마지막 hidden state에 $\mathbf{E}^\top$를 곱한 값은 모델이 낸 logit과 최대 차이 0.0이었다.

묶지 않았다면 출력 layer의 weight $49{,}152 \times 576 = 28{,}311{,}552$개가 더해져 전체가 162,826,560개였을 것이다. weight tying이 그 가운데 17%를 줄인 셈이다. vocabulary가 크고 모델이 작을수록 이 몫이 크다. Goodfellow 등도 큰 vocabulary에서는 hidden representation을 출력 공간으로 보내는 weight matrix가 출력 차원이 vocabulary 크기 $V$라 매우 크고, 메모리와 곱셈 비용이 크다고 쓴다 [@Goodfellow2016].

> **핵심** 출력 layer의 weight `(V, D)`도 행마다 token 하나의 vector다. weight tying은 이것을 입력 embedding과 같은 matrix $\mathbf{E}$로 두고 logit을 $\mathbf{H}\mathbf{E}^\top$로 계산해 parameter를 $V \cdot D$개 줄인다. 묶은 행은 입력 역할과 출력 역할의 gradient를 함께 받는다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| token·token id·embedding | token은 글을 나눈 조각(`' cat'`), token id는 그 조각의 vocabulary 번호(2644), embedding은 그 번호로 꺼낸 vector(길이 576)다 |
| embedding·embedding layer·embedding model | embedding은 vector 하나, embedding layer는 그 vector들을 행으로 담은 `(V, D)` weight와 행 꺼내기다. 이 책에서 embedding model은 embedding을 내는 것 자체가 목적인 모델을 가리키고, 검색에 쓰는 것은 13.3장에서 본다 |
| one-hot의 거리와 학습한 거리 | one-hot vector는 서로 다른 두 token이면 언제나 거리 $\sqrt{2}$라서 비슷함을 담지 못한다. 학습한 embedding의 거리는 학습 목표가 정한 비슷함을 담는다 |
| cosine similarity·dot product·Euclidean distance | cosine similarity는 방향만, dot product는 방향과 길이를 함께 본다. 길이를 1로 맞추면 dot product가 cosine similarity와 같고, Euclidean distance의 제곱은 $2 - 2\cos\theta$라 순서가 같다 |
| input embedding과 hidden state | input embedding은 token마다 하나로 고정된 행이다. hidden state는 layer를 거치며 문맥이 반영된 vector라, 같은 token도 문장마다 다르다. RNN이 time step마다 넘기는 hidden state(5.3장)와는 다른 뜻이다 |
| gradient가 0인 행과 바뀌지 않는 행 | batch에 없는 id의 행은 gradient가 0이다. 그래도 앞서 gradient를 받은 행은 momentum이나 Adam의 exponential moving average 때문에, 모든 행은 weight decay 때문에 바뀔 수 있다 |
| token embedding과 patch embedding | token embedding은 id로 행을 꺼내고, patch embedding은 픽셀 값에 linear layer를 곱한다. 둘 다 위치마다 $D$차원 vector 열을 낸다 |

> **표준과 관례** weight tying을 할지는 모델마다 다르다. transformers의 `LlamaConfig`에서는 `tie_word_embeddings`가 weight tying 여부를 정하고, 기본값은 False다 [@HuggingFace2026l]. 같은 구조 계열인 SmolLM2-135M은 `config.json`에서 이 값을 true로 둔다 [@HuggingFace2025]. 그래서 같은 구조 이름이라도 설정 파일을 열어 봐야 출력 layer가 따로 있는지 안다. `LlamaConfig`의 `vocab_size` 기본값은 32000이고, input_ids로 나타낼 수 있는 서로 다른 token 수를 정한다 [@HuggingFace2026l]. SmolLM2는 이 값이 49152다 [@HuggingFace2025].

## 정리

- 글은 tokenizer가 token으로 나누고 id로 바꾼다. 단어 하나가 token 하나라는 보장은 없다(" tokenization" → " token" + "ization"). embedding layer는 `(V, D)` weight에서 id의 행을 꺼내 `(B, T)`를 `(B, T, D)`로 바꾼다. SmolLM2-135M에서 이 weight는 28,311,552개로 전체의 21%다.
- embedding weight는 학습하는 parameter다. backward에서 gradient를 받는 행은 batch에 나온 id의 행뿐이고, 여러 번 나온 id는 gradient가 더해진다. `padding_idx` 행은 gradient를 받지 않는다. 다만 Adam은 앞서 gradient를 받은 행이면 이번 gradient가 0이어도 움직이고, 한 번도 gradient를 받지 않은 행은 weight decay가 없으면 그대로 둔다.
- 이미지는 $p \times p$ patch로 잘라 펴서 `(B, N, C·p²)`로 만들고, 모든 patch에 같은 linear layer를 걸어 `(B, N, D)` patch embedding을 얻는다. $N = HW/p^2$이고, kernel과 stride가 $p$인 convolution과 같은 계산이다.
- embedding 사이의 거리는 학습이 만든다. 비슷한 문맥에 자주 나오는 token이 가까워져 뜻이 비슷한 token이 이웃이 되는 일이 많지만, " seven"과 " eight"처럼 뜻이 다른 이웃도 있다. synthetic data에서 다음 token의 distribution이 같은 token끼리 평균 cosine similarity가 0 근처에서 0.739 ± 0.030으로 올랐다. 거리의 뜻은 학습 목표가 정한다.
- 입력 embedding은 token마다 하나로 고정되고, 문맥은 hidden state가 반영한다. 출력 layer의 `(V, D)` weight도 token마다의 vector이고, weight tying은 이것을 입력 embedding과 같은 matrix로 두어 logit을 $\mathbf{H}\mathbf{E}^\top$로 계산한다.

## 확인 문제

1. vocabulary가 32,000개이고 $D = 768$인 language model이 있다. 출력 layer에 bias가 없다고 할 때, weight tying을 하지 않으면 묶었을 때보다 parameter가 몇 개 더 많은가?
2. `nn.Embedding(1000, 64)`에 id 열 `[5, 9, 5]` 하나를 넣고 loss를 backward했다. weight의 gradient에서 행 9와 행 100은 어떻게 되나? 그 뒤 Adam으로 몇 step을 더 학습하는데 id 100은 한 번도 나오지 않았다면, 행 100은 처음 값 그대로인가?
3. 224×224 컬러 이미지(channel 3)를 16×16 patch로 자르면 patch는 몇 개이고, patch 하나를 펴면 숫자가 몇 개인가? 이것을 $D = 768$로 보내는 patch embedding의 parameter(bias 포함)는 몇 개인가?
4. 어떤 language model의 input embedding에서 두 token의 cosine similarity가 0.9였다. 두 token은 뜻이 같다고 말할 수 있나?

<details>
<summary>답</summary>

1. 묶지 않으면 출력 layer의 weight `(V, D)`가 따로 있으므로 $32{,}000 \times 768 = 24{,}576{,}000$개가 더 많다. 묶으면 이 weight가 입력 embedding과 같은 tensor다.
2. 행 9는 id 9가 나온 자리 하나의 gradient를 받고, 행 5는 두 자리의 gradient를 더해 받는다. 행 100은 batch에 없으니 gradient가 0이다. 처음 값 그대로인지는 optimizer에 달려 있다. id 100이 한 번도 나오지 않았으면 Adam의 exponential moving average도 그 행에서는 계속 0이라, weight decay가 없는 `Adam`이면 행 100은 그대로다. weight decay가 있는 `AdamW`라면 gradient와 상관없이 매 step 줄어든다. 처음에 나왔다가 그 뒤로 나오지 않는 행은 weight decay가 없어도 Adam의 exponential moving average 때문에 한동안 움직인다(§2.2).
3. $N = 224 \cdot 224 / (16 \cdot 16) = 196$개이고, 펴진 길이는 $3 \cdot 16 \cdot 16 = 768$이다. projection은 `Linear(768, 768)`이므로 parameter는 $768 \cdot 768 + 768 = 590{,}592$개다. patch 수 196과는 상관없다.
4. 말할 수 없다. 거리가 가깝다는 것은 그 모델의 학습 목표에서 비슷하게 쓰였다는 뜻이다. 비슷한 문맥에 자주 나오는 단어가 가까워지고 그 결과 뜻이 비슷한 단어가 이웃이 되는 일이 많지만, SmolLM2에서 " seven"과 " eight"도 0.89였다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 12장 §12.4. one-hot 표현의 한계에서 neural language model과 word embedding으로 넘어가는 흐름, 큰 vocabulary의 출력 layer 비용을 다룬다
- [@Bengio2003] 단어마다 학습하는 vector와 단어 열의 확률을 함께 배우는 neural probabilistic language model의 원 논문이다
- [@Mikolov2013] CBOW와 Skip-gram 구조, 단어 vector의 비슷함을 재는 실험이 있다
- [@Press2017] input embedding과 output embedding을 나누어 보고, weight tying이 왜 language model에서 돕는지 갱신 방식으로 설명한다
- [@Dosovitskiy2021] §3.1. 이미지를 patch 열로 바꾸는 patch embedding과 ViT의 입력이 있다
