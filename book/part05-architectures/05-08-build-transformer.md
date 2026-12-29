# 5.8 직접 만들기: Transformer를 처음부터

> **수준** L3 · **선수** [4.11 직접 만들기: training loop와 숫자 classifier](../part04-deep-learning/04-11-build-training-loop.md), [5.7 encoder·decoder·encoder-decoder](05-07-encoder-decoder.md) · **이 장의 질문** attention과 Transformer 블록을 고수준 라이브러리 없이 PyTorch로 구현하면 어떤 모양인가? 각 단계에서 텐서의 shape는 어떻게 바뀌나?

## 한눈에

- `nn.Linear`·`nn.Embedding`·`nn.LayerNorm`과 tensor(텐서) 연산만으로 decoder-only Transformer(`D = 64`, head 4개, block 2개, parameter(파라미터) 102,539개)를 짜고, 숫자 8개를 거꾸로 쓰는 task(과제)를 학습한다. token id(토큰 ID) `(B, 16)`은 `(B, 16, 64)`가 되고, attention 안에서 score `(B, 4, 16, 16)`을 거쳐, 마지막에 logit(로짓) `(B, 16, 11)`이 된다.
- 학습 전에 세 가지를 확인한다. 직접 짠 attention은 PyTorch의 `F.scaled_dot_product_attention`과 최대 $1.2 \times 10^{-7}$ 차이였고, 입력의 뒤 위치를 바꿔도 앞 위치의 logit은 최대 차이가 정확히 0.0이었다. 직접 짠 block은 weight(가중치)를 복사한 `nn.TransformerEncoderLayer`와 최대 $4.8 \times 10^{-7}$ 차이였다.
- accuracy(정확도)는 두 가지로 잰다. token accuracy는 정답을 내야 하는 위치 8개에서 맞힌 token(토큰)의 비율이고, sequence accuracy는 앞 9개만 주고 뒤 8개를 스스로 이어 써서 8개를 모두 맞힌 sequence(시퀀스)의 비율이다. 위치 정보를 넣은 모델은 1,500 step 학습 뒤 seed(시드) 0~4 모두 test에서 두 지표가 1.0000이었다. 첫 layer(층)의 attention은 출력 위치마다 거꾸로 대응하는 입력 위치에 가장 큰 weight를 주었다.
- 위치 정보를 뺀 모델은 token accuracy 0.9365 ± 0.0103, sequence accuracy 0.6163 ± 0.0567로 다섯 seed 모두 위치 정보가 있는 모델보다 낮았지만 못 풀지는 않았다. attention을 뺀 모델의 test loss(손실)는 다섯 seed 모두 $\log 10 \approx 2.303$에서 0.003 안이었다. 다음 숫자를 고르게 찍는 것보다 나을 수 없다는 뜻이다.

## 만들 것

[5.4장](05-04-embeddings-tokens.md)부터 [5.7장](05-07-encoder-decoder.md)까지 Transformer의 부품을 하나씩 보았다. token embedding(임베딩)은 [5.4장 §2.1](05-04-embeddings-tokens.md#21-학습하는-lookup-table), causal mask와 multi-head attention은 [5.5장 §5.1](05-05-attention.md#51-causal-mask)과 [§6](05-05-attention.md#6-multi-head-attention), layer normalization(LayerNorm, 층 정규화)을 sublayer 앞에 두는 pre-norm block과 learned positional embedding은 [5.6장 §4.1](05-06-transformer.md#41-layernorm의-두-자리)과 [§5.3](05-06-transformer.md#53-learned-positional-embedding), decoder-only 구조는 [5.7장 §3.1](05-07-encoder-decoder.md#31-causal-self-attention만-쌓은-구조)에서 보았다. 이 장은 그 부품을 고수준 라이브러리 없이 한 모델로 조립하고, [4.11장](../part04-deep-learning/04-11-build-training-loop.md)의 training loop(학습 루프)로 학습한다.

[2.6장 §5.3](../part02-math-and-tools/02-06-dev-environment.md#53-무엇을-대신하고-무엇을-가리나)에서 `from_pretrained` 한 줄이 가리는 것 가운데 「구조의 세부」가 있었다. 이 장이 그것을 연다. PyTorch에는 `nn.TransformerEncoderLayer`가 있지만, PyTorch 문서는 이 layer도 [5.5장 §6.2](05-05-attention.md#62-shape를-따라가기)의 `nn.MultiheadAttention`처럼 기능이 제한적인 참고 구현이라고 쓴다 [@PyTorch2026q]. 이 장은 그 layer를 모델에 쓰지 않고, 직접 짠 block이 맞는지 대조하는 데만 쓴다.

모델이 할 일은 숫자 열 뒤집기다. `3 1 4 1 5 9 2 6`을 읽고 구분 token 뒤에 `6 2 9 5 1 4 1 3`을 쓴다. 다음 그림은 모델 안에서 shape가 바뀌는 순서다.

```mermaid
flowchart TD
    A["token id<br/>(B, 16)"] --> B["token embedding (B, 16, 64)<br/>+ 위치 표 (16, 64)"]
    B --> C["block 1: LayerNorm → attention → 더하기<br/>score (B, 4, 16, 16)"]
    C --> D["block 1: LayerNorm → FFN → 더하기<br/>안쪽 (B, 16, 256)"]
    D --> E["block 2: 같은 계산<br/>(B, 16, 64)"]
    E --> F["마지막 LayerNorm<br/>(B, 16, 64)"]
    F --> G["출력 linear<br/>logit (B, 16, 11)"]
    G --> H["정답 위치 8~15만<br/>loss"]
```

그림: 이 장 모델의 shape 흐름이다. §2가 첫 두 칸, §3이 attention, §4가 block, §5가 마지막 두 칸, §6이 loss와 학습이다.

완성한 `train.py`는 세 조건을 seed 0~4로 학습해 test에서 잰다. (가)는 위의 모델, (나)는 위치 표를 뺀 모델, (다)는 attention을 뺀 모델이다. 출력의 요약 가운데 세 줄은 다음과 같다.

```text
(가) 위치 정보 있음: 첫 loss 2.5774 ± 0.0681 · test loss 0.0001 ± 0.0000 · token acc 1.0000 ± 0.0000 · sequence acc 1.0000 ± 0.0000
(나) 위치 정보 없음: 첫 loss 2.5743 ± 0.0438 · test loss 0.1702 ± 0.0267 · token acc 0.9365 ± 0.0103 · sequence acc 0.6163 ± 0.0567
(다) attention 없음: 첫 loss 2.5323 ± 0.0364 · test loss 2.3043 ± 0.0007 · token acc 0.1004 ± 0.0038 · sequence acc 0.0000 ± 0.0000
```

값은 다섯 seed의 평균 ± standard deviation(표준편차)이다. 「token acc」는 정답을 내야 하는 8개 위치에서 맞힌 token의 비율이고, 「sequence acc」는 앞 9개 token만 주고 모델이 뒤 8개를 스스로 이어 썼을 때 8개를 모두 맞힌 열의 비율이다. 두 지표의 차이는 §6에서 본다.

## 준비물

| 항목 | 내용 |
|---|---|
| 선수 장 | [4.11장](../part04-deep-learning/04-11-build-training-loop.md)(training loop, 첫 loss 점검), [5.7장](05-07-encoder-decoder.md)(decoder-only). [5.4장](05-04-embeddings-tokens.md)~[5.6장](05-06-transformer.md)의 부품, [4.4장](../part04-deep-learning/04-04-loss-functions.md)의 `ignore_index`, [4.5장](../part04-deep-learning/04-05-optimizers-learning-rate.md)의 AdamW를 링크로 빌려 쓴다 |
| 환경 | Python 3.14.6, PyTorch 2.11.0. 다른 라이브러리는 쓰지 않는다. 버전은 `book/code/requirements.txt`에 고정돼 있고, 설치는 [예제 코드 안내](../code/README.md)를 따른다 |
| 데이터 | 코드가 seed로 만드는 숫자 열이다. 내려받는 파일이 없다 |
| 하드웨어 | CPU에서 학습한다. graphics processing unit(GPU, 그래픽 처리 장치)은 필요 없다 |
| 실행 시간 | Apple M5 Pro CPU(PyTorch CPU thread 6개)에서 `checks.py` 약 0.5초, `train.py`(세 조건 × seed 다섯 × 1,500 step) 약 2분. 학습 한 번은 (가)·(나)가 약 10초, (다)가 약 3초다. 시간은 「실행 결과」에 있다 |
| 코드 | [book/code/part05/05-08-build-transformer/](../code/part05/05-08-build-transformer/README.md)의 `model.py`(모델), `checks.py`(학습 전 확인), `train.py`(학습과 평가) |

`model.py`는 모델 정의만 담고 학습 코드와 떨어져 있다. [8.6장](../part08-pretraining/08-06-build-small-gpt.md#2-모델-세-크기)은 이 파일을 가져가 실제 글로 작은 language model(언어 모델)을 학습한다. 본문의 python 코드 블록은 각각 혼자 돌아가고, 필요한 함수를 블록 안에 다시 적었다. 학습 결과와 확인 값은 스크립트의 출력에서만 옮겼고, 모두 위 환경에서 돌린 것이다.

## 1. 데이터: 숫자 열 뒤집기

### 1.1 열 하나의 모양

열 하나는 숫자 8개, 구분 token, 그 숫자를 거꾸로 쓴 8개로 이루어진 길이 17의 token 열이다. 숫자 0~9가 token id 0~9이고, 구분 token은 id 10이다. 그래서 vocabulary(어휘)는 11개다. 숫자는 0~9에서 서로 independent(독립)하게, 같은 숫자가 다시 나와도 되게 뽑는다. 이 성질이 「실행 결과」에서 조건 (다)를 읽는 전제가 된다.

모델은 위치마다 다음 token을 맞힌다. 위치 $t$의 출력이 위치 $t + 1$의 token을 맞히게 하고, causal mask로 위치 $t$가 자기와 앞 위치만 보게 하면, 길이 $T + 1$인 열에서 입력 $T$개와 한 칸 민 정답 $T$개를 만들어 다음 token 맞히기 $T$개를 한 번에 학습할 수 있다([5.7장 §3.1](05-07-encoder-decoder.md#31-causal-self-attention만-쌓은-구조)). 그래서 입력은 열의 앞 16개 token이고, 정답은 한 칸 민 뒤 16개 token이다.

정답 16개 가운데 앞 절반, 곧 정답 위치 0~7은 loss에서 뺀다. 정답 위치 0~6은 둘째부터 여덟째 숫자다. 이 숫자들은 앞 숫자와 independent하게 뽑았으니 아무리 잘 배워도 맞힐 수 없다. 정답 위치 7은 구분 token이라 맞힐 수 있지만, 이 장은 앞 절반을 통째로 뺀다. 빼는 방법은 정답 값을 −100으로 바꾸는 것이다. `nn.CrossEntropyLoss`의 `ignore_index` 기본값이 −100이고, 이 값인 정답은 gradient(기울기)에 기여하지 않으며 평균도 나머지 정답으로만 낸다 [@PyTorch2026e]. 이 인자의 뜻은 [4.4장 §4.3](../part04-deep-learning/04-04-loss-functions.md#43-reduction-무엇으로-나누나)에서 보았다.

```python
import torch

SEP, N = 10, 8                                             # 구분 token id, 숫자 개수

def make_batch(B, g):
    digits = torch.randint(0, 10, (B, N), generator=g)     # 숫자 0~9, 서로 independent, 중복 허용
    seq = torch.cat([digits, torch.full((B, 1), SEP), digits.flip(1)], dim=1)   # (B, 2N + 1)
    x, y = seq[:, :-1], seq[:, 1:].clone()                 # 입력과 한 칸 민 정답, 각 (B, 2N)
    y[:, :N] = -100                                        # 앞 절반의 정답은 loss에서 뺀다
    return x, y

x, y = make_batch(2, torch.Generator().manual_seed(0))
print(tuple(x.shape), tuple(y.shape))
print(x[0].tolist())
print(y[0].tolist())
```

```text
(2, 16) (2, 16)
[4, 9, 3, 0, 3, 9, 7, 3, 10, 3, 7, 9, 3, 0, 3, 9]
[-100, -100, -100, -100, -100, -100, -100, -100, 3, 7, 9, 3, 0, 3, 9, 4]
```

입력 `x[0]`의 위치 0~7이 숫자 `4 9 3 0 3 9 7 3`, 위치 8이 구분 token 10, 위치 9~15가 거꾸로 쓴 숫자의 앞 일곱 개다. 마지막 숫자 4는 입력에 없다. 열의 마지막 token이라 정답에만 있다. 정답 `y[0]`은 앞 8개가 −100이고, 위치 8의 정답이 3이다. 구분 token을 읽은 위치 8은 거꾸로 쓴 첫 숫자, 곧 입력 위치 7의 숫자 3을 내야 한다는 뜻이다. 위치 15의 정답 4는 입력 위치 0의 숫자다.

### 1.2 무엇을 배워야 하나

식으로 쓰면 입력 위치 $8 + i$($i = 0, \dots, 7$)의 정답은 입력 위치 $7 - i$의 숫자다. 이 책은 이 대응을 거울 위치라 부른다. 위치 8은 7을, 위치 9는 6을, 위치 15는 0을 봐야 한다.

이 task는 attention이 있어야 풀리고, 위치는 어떤 길로든 알아내야 풀리게 골랐다. 정답 숫자가 무엇인지는 내용과 상관없이 「몇 번째 위치에 있는 token인가」로만 정해진다. 위치마다 따로 계산하는 feed-forward network(FFN)와 LayerNorm만으로는 다른 위치의 token을 가져올 수 없으니 attention이 있어야 한다. attention이 있어도 위치 정보가 없으면 첫 layer의 score는 token의 내용으로만 정해진다. 거울 위치는 내용이 아니라 위치로 정해지므로, 위치 정보를 넣거나 다른 길로 위치를 알아내야 한다. 그런 다른 길이 있는지가 조건 (나)의 물음이다.

학습 batch(배치)는 step마다 새로 뽑는다. `torch.Generator`는 pseudo random number를 만드는 알고리즘의 state를 관리하는 객체이고 [@PyTorch2026j], 이 장은 seed를 준 generator 하나로 학습 내내 batch를 뽑는다. batch 64개로 1,500 step이면 학습이 보는 열은 96,000개다. 숫자 8개로 만들 수 있는 열은 $10^8$개이므로 그 0.096%다. test는 seed 99의 generator로 한 번 뽑은 2,000개를 모든 조건과 seed가 함께 쓴다. 학습 데이터가 사실상 매번 새로 나오므로 validation set(검증 세트)으로 epoch를 고르는 일은 하지 않고, 마지막 step의 모델을 test에서 한 번 잰다.

## 2. embedding과 위치

token id를 vector(벡터)로 바꾸는 것은 [5.4장 §2.1](05-04-embeddings-tokens.md#21-학습하는-lookup-table)의 embedding layer(임베딩 층)다. `nn.Embedding`은 정해진 크기의 사전에 embedding을 저장하는 단순한 lookup table이고 [@PyTorch2026], weight는 `(num_embeddings, embedding_dim)` shape이며 $N(0, 1)$에서 초기화한다 [@PyTorch2026]. 이 장의 token embedding은 `(V, D) = (11, 64)`다.

위치 정보는 위치마다 학습하는 표, 곧 [5.6장 §5.3](05-06-transformer.md#53-learned-positional-embedding)의 learned positional embedding으로 넣는다. GPT가 원 논문의 sinusoidal 버전 대신 쓴 방식이다 [@Radford2018]. 위치 번호 0~15를 id로 삼아 `nn.Embedding(16, 64)`에서 행을 꺼내 token embedding에 더한다. 원 논문도 positional encoding(위치 인코딩)을 embedding과 같은 차원으로 두어 둘을 더한다 [@Vaswani2017]. 표의 행 수 16은 입력 길이 16과 같다. 행 수가 곧 받을 수 있는 최대 길이라는 것도 5.6장 §5.3에서 보았다.

```python
import torch
from torch import nn

torch.manual_seed(0)
B, T, V, D = 2, 16, 11, 64
tok, pos = nn.Embedding(V, D), nn.Embedding(T, D)          # (V, D) 표와 (T, D) 표
ids = torch.randint(0, V, (B, T))                          # token id (B, T)
e, p = tok(ids), pos(torch.arange(T))                      # (B, T, D)와 (T, D)
x = e + p                                                  # p가 batch 축으로 broadcast된다
print(tuple(e.shape), tuple(p.shape), tuple(x.shape))
print(torch.equal(x[1, 3], tok.weight[ids[1, 3]] + pos.weight[3]))
seven = tok(torch.tensor(7))                               # token 7의 vector (D,)
print((seven + pos.weight[2] - (seven + pos.weight[5])).abs().max().item())
```

```text
(2, 16, 64) (16, 64) (2, 16, 64)
True
3.8316352367401123
```

token embedding은 `(2, 16, 64)`, 위치 embedding은 `(16, 64)`다. 위치 표에는 batch 축이 없지만 [2.1장 §5.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#53-broadcasting)의 broadcasting(브로드캐스팅)이 앞 축을 채워 합이 `(2, 16, 64)`가 된다. 둘째 줄은 batch 1, 위치 3의 vector가 그 token의 행과 위치 3의 행을 더한 것과 정확히 같다는 뜻이다. 셋째 줄은 같은 token 7이라도 위치 2에 놓일 때와 위치 5에 놓일 때 vector가 최대 3.83만큼 다르다는 뜻이다. 두 위치 표 행이 모두 $N(0, 1)$에서 뽑혔으니 학습 전에도 차이가 이만큼 크다. 이 차이 덕분에 뒤 layer가 위치를 가려낼 수 있다.

조건 (나)는 위치 표를 만들지 않고 token embedding만 넣는다. 이때 block의 부품 가운데 위치를 아는 것은 causal mask뿐이다. mask(마스크) 없는 block은 입력의 순서를 바꾸면 출력의 순서를 똑같이 바꿀 뿐이지만, causal mask를 걸면 순서를 바꿀 때 출력이 달라진다는 것을 [5.6장 §5.1](05-06-transformer.md#51-순서를-모르는-block)에서 보았다. (나)의 결과는 「실행 결과」에서 본다.

## 3. causal multi-head self-attention

attention 하나의 계산은 [5.5장 §2.3](05-05-attention.md#23-직접-구현과-pytorch)과 [§5.1](05-05-attention.md#51-causal-mask)에서, head로 나누는 법은 [§6.2](05-05-attention.md#62-shape를-따라가기)에서 짰다. 이 장은 그것을 이 모델의 크기 `D = 64`, $h = 4$, $d_h = 16$, `T = 16`에 맞춰 한 단계씩 shape를 출력한다. $\mathbf{W}_Q$·$\mathbf{W}_K$·$\mathbf{W}_V$는 `nn.Linear(D, 3 * D)` 하나에 쌓아 한 번에 곱하고 나눈다.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
B, T, D, h = 2, 16, 64, 4
d_h = D // h
x = torch.randn(B, T, D)
qkv, out = nn.Linear(D, 3 * D), nn.Linear(D, D)            # W_Q·W_K·W_V를 쌓은 (3D, D), W_O (D, D)
q, k, v = qkv(x).split(D, dim=-1)                          # 각 (B, T, D)
q, k, v = (t.view(B, T, h, d_h).transpose(1, 2) for t in (q, k, v))   # 각 (B, h, T, d_h)
S = q @ k.transpose(-2, -1) / math.sqrt(d_h)               # score (B, h, T, T)
blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)  # True = 막는 칸
A = torch.softmax(S.masked_fill(blocked, float("-inf")), dim=-1)
heads = A @ v                                              # (B, h, T, d_h)
y = out(heads.transpose(1, 2).reshape(B, T, D))            # 이어 붙여 W_O, (B, T, D)
print(tuple(q.shape), tuple(S.shape), tuple(heads.shape), tuple(y.shape))
print(A[0, 0, :4, :4].round(decimals=3))
```

```text
(2, 4, 16, 16) (2, 4, 16, 16) (2, 4, 16, 16) (2, 16, 64)
tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.4800, 0.5200, 0.0000, 0.0000],
        [0.3040, 0.3230, 0.3730, 0.0000],
        [0.2470, 0.1510, 0.2820, 0.3190]], grad_fn=<RoundBackward1>)
```

shape를 따라가면 이렇다. `qkv(x)`는 `(2, 16, 192)`이고 마지막 축을 64씩 나누면 q·k·v가 각각 `(2, 16, 64)`다. head 4개로 나눠 head 축을 앞으로 보내면 `(2, 4, 16, 16)`이다. 이 장은 $d_h$와 `T`가 둘 다 16이라 q의 shape와 score의 shape가 같은 숫자로 찍혔다. 앞의 것은 `(B, h, T, d_h)`, 뒤의 것은 `(B, h, T, T)`다. 가중합 `A @ v`는 다시 `(B, h, T, d_h)`이고, head를 이어 붙여 $\mathbf{W}_O$를 곱하면 입력과 같은 `(2, 16, 64)`로 돌아온다.

둘째 출력은 `A[0, 0]`, 곧 batch의 첫 열과 첫 head의 attention weight 가운데 앞 4×4다. 대각선 위가 모두 0이다. 위치 0은 자기만 보므로 weight가 $[1, 0, 0, 0]$이고, 위치 3은 위치 0~3에 weight를 나눠 준다. 행마다 합이 1이다. 학습 전이라 weight가 고르게 퍼져 있다. 학습 뒤의 모습은 「실행 결과」의 그림에 있다.

Q·K·V를 linear 하나로 만든 것은 PyTorch의 `nn.MultiheadAttention`과 같은 구성이다. 이 module은 key(키)와 value(값)의 차원이 `embed_dim`과 같으면 [5.5장 §4](05-05-attention.md#4-self-attention과-cross-attention)에서 본 대로 세 projection(투영) weight를 `in_proj_weight` 하나에 q, k, v 순서로 쌓는다 [@PyTorch2026p]. 이 장의 `qkv.weight`도 행 0~63이 $\mathbf{W}_Q$, 64~127이 $\mathbf{W}_K$, 128~191이 $\mathbf{W}_V$다. §4에서 weight를 그대로 옮겨 비교할 수 있는 까닭이다.

**C1: PyTorch와 대조.** `checks.py`는 `model.py`의 `CausalSelfAttention`이 낸 출력을, 같은 `qkv`·출력 projection 사이에 `F.scaled_dot_product_attention`(줄여서 SDPA)을 넣은 출력과 비교한다. `is_causal=True`를 주면 SDPA의 참고 구현은 아래 삼각형(대각선 포함) boolean matrix(행렬)를 만들어 그 밖의 칸을 $-\infty$로 채운다 [@PyTorch2026p]. [5.5장 §5.1](05-05-attention.md#51-causal-mask)에서 함수 하나로 한 대조를 이 장의 module에 다시 하는 것이다.

```text
C1 직접 구현 vs SDPA(is_causal=True) 최대 차이: 1.192e-07
```

최대 차이는 $1.2 \times 10^{-7}$로, 미리 정한 기준 $10^{-5}$ 아래다. 부동소수점 덧셈과 곱셈은 결합법칙이 성립하지 않아, 같은 식이라도 연산 순서가 다르면 결과의 마지막 자리가 달라질 수 있다([2.5장 §5.4](../part02-math-and-tools/02-05-pytorch-basics.md#54-cpu와-mps의-결과는-같은가)). $1.2 \times 10^{-7}$은 1.0과 그다음 float32 수의 간격인 `eps` $1.19 \times 10^{-7}$([2.5장 §3.2](../part02-math-and-tools/02-05-pytorch-basics.md#32-dtype과-메모리))과 같은 크기라, 이 차이는 반올림에서 온 것으로 본다.

## 4. block

### 4.1 pre-norm block 하나

block은 [5.6장 §4.1](05-06-transformer.md#41-layernorm의-두-자리)의 pre-norm 꼴이다. LayerNorm을 거친 값으로 attention을 계산해 입력에 더하고, 다시 LayerNorm을 거친 값으로 FFN을 계산해 더한다. FFN은 `Linear(64, 256)`, Gaussian error linear unit(GELU), `Linear(256, 64)`다. GPT도 activation function(활성화 함수)으로 GELU를 썼다 [@Radford2018]. `nn.GELU`의 `approximate` 기본값은 `'none'`이고, 이때 $\mathrm{GELU}(x) = x\,\Phi(x)$다 [@PyTorch2026d]. $\Phi(x)$는 평균 0, variance(분산) 1인 normal distribution(정규 분포)을 따르는 값이 $x$ 이하일 확률이다 [@PyTorch2026d]. dropout(드롭아웃)은 쓰지 않는다.

```python
import torch
from torch import nn

class Block(nn.Module):                                    # pre-norm: x + Attn(LN(x)), x + FFN(LN(x))
    def __init__(self, D=64, h=4, d_ff=256):
        super().__init__()
        self.h, self.ln1, self.ln2 = h, nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ffn = nn.Sequential(nn.Linear(D, d_ff), nn.GELU(), nn.Linear(d_ff, D))
    def attn(self, x):                                     # §3과 같은 계산, (B, T, D) -> (B, T, D)
        q, k, v = (t.unflatten(-1, (self.h, -1)).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1))
        S = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5    # (B, h, T, T)
        S = S.masked_fill(torch.ones_like(S, dtype=torch.bool).triu(1), float("-inf"))
        return self.out((torch.softmax(S, dim=-1) @ v).transpose(1, 2).flatten(2))
    def forward(self, x):
        x = x + self.attn(self.ln1(x))                     # 첫 sublayer
        return x + self.ffn(self.ln2(x))                   # 둘째 sublayer
torch.manual_seed(0)
blk, x = Block(), torch.randn(2, 16, 64)
print(tuple(blk(x).shape), sum(p.numel() for p in blk.parameters()))
```

```text
(2, 16, 64) 49984
```

`attn`은 §3의 계산을 shape 이름 없이 줄여 쓴 것이다. `unflatten(-1, (h, -1))`이 마지막 축을 `(h, d_h)`로 나누고, `flatten(2)`가 head를 다시 이어 붙인다. `torch.triu`는 matrix 여러 개를 쌓은 tensor에서도 마지막 두 축마다 위 삼각형을 남기므로 `(B, h, T, T)` 모양의 mask를 바로 만든다 [@PyTorch2026p]. block의 출력은 입력과 같은 `(2, 16, 64)`라서 block을 몇 개든 그대로 쌓을 수 있다. parameter는 49,984개로 [5.6장 §6.1](05-06-transformer.md#61-block-하나의-parameter)의 식 $12D^2 + 13D$에 `D = 64`를 넣은 값과 같다.

$$12 \times 64^2 + 13 \times 64 = 49{,}152 + 832 = 49{,}984$$

`model.py`의 `Block`은 같은 계산을 §3의 `CausalSelfAttention`과 `FFN` module로 나눠 쓴다. 「실행 결과」의 조건 (다)에 쓰려고 attention을 빼는 선택을, 바꿔 보기 3에 쓰려고 post-norm 선택을 넣었다.

### 4.2 C3: nn.TransformerEncoderLayer와 대조

`nn.TransformerEncoderLayer`에 `norm_first=True`를 주면 LayerNorm을 attention과 FFN 앞에서 한다 [@PyTorch2026q]. 소스에서는 이때 `x = x + _sa_block(norm1(x), …)`, 이어서 `x = x + _ff_block(norm2(x))`를 계산한다 [@PyTorch2026q]. `activation`에는 문자열 `"relu"`·`"gelu"`를 줄 수 있고 [@PyTorch2026q], 소스는 `"gelu"`를 `F.gelu`로 바꾼다 [@PyTorch2026q]. 기본값은 `dropout` 0.1, `activation` relu, `batch_first` False, `norm_first` False다 [@PyTorch2026q]. 그래서 이 장의 block과 같은 계산을 하려면 `dropout=0.0`, `activation="gelu"`, `batch_first=True`, `norm_first=True`를 모두 줘야 한다. 먼저 weight의 이름과 shape를 본다.

```python
import torch
from torch import nn

torch.manual_seed(0)
T = 16
layer = nn.TransformerEncoderLayer(64, 4, 256, dropout=0.0, activation="gelu", batch_first=True, norm_first=True).eval()
for name, p in layer.named_parameters():
    print(name, tuple(p.shape))
x = torch.randn(3, T, 64)
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # True = 막는 칸
with torch.no_grad():
    masked, hint, plain = layer(x, src_mask=mask), layer(x, is_causal=True), layer(x)
print((hint - plain).abs().max().item(), (hint - masked).abs().max().item())
```

```text
self_attn.in_proj_weight (192, 64)
self_attn.in_proj_bias (192,)
self_attn.out_proj.weight (64, 64)
self_attn.out_proj.bias (64,)
linear1.weight (256, 64)
linear1.bias (256,)
linear2.weight (64, 256)
linear2.bias (64,)
norm1.weight (64,)
norm1.bias (64,)
norm2.weight (64,)
norm2.bias (64,)
0.0 0.9924404621124268
```

weight 12개가 이 장의 block과 하나씩 대응한다.

| `nn.TransformerEncoderLayer` | 이 장의 `Block` | shape |
|---|---|---|
| `self_attn.in_proj_weight`·`in_proj_bias` | `attn.qkv` | `(192, 64)`, `(192,)` |
| `self_attn.out_proj` | `attn.out`($\mathbf{W}_O$) | `(64, 64)`, `(64,)` |
| `linear1` | `ffn.fc1`($\mathbf{W}_1$) | `(256, 64)`, `(256,)` |
| `linear2` | `ffn.fc2`($\mathbf{W}_2$) | `(64, 256)`, `(64,)` |
| `norm1`, `norm2` | `ln1`, `ln2` | `(64,)` 넷 |

shape가 모두 같고 `in_proj_weight`는 §3에서 본 대로 q, k, v 순서라, 이름만 맞춰 값을 복사하면 된다. `checks.py`는 그렇게 복사한 뒤 같은 입력을 넣어 비교한다.

```text
C3 block vs nn.TransformerEncoderLayer(src_mask=causal) 최대 차이: no_grad 4.768e-07 · grad 켬 3.576e-07
```

`torch.no_grad()` 안에서 잰 차이가 $4.8 \times 10^{-7}$, gradient를 켠 채 잰 차이가 $3.6 \times 10^{-7}$로 둘 다 기준 $10^{-5}$ 아래다. 두 경우를 따로 잰 까닭은 아래의 주의에 있다. 이 대조로 직접 짠 block이 PyTorch의 참고 구현과 같은 함수라는 것을 확인했다.

mask의 뜻도 맞췄다. `nn.MultiheadAttention`의 boolean `attn_mask`에서 True는 그 위치에 attention할 수 없다는 뜻이다 [@PyTorch2026p]. SDPA의 boolean mask는 True가 참여하는 칸이라 뜻이 반대다 [@PyTorch2026p]. 이 장의 `mask`는 대각선 위가 True인 「막는 칸」이라 `src_mask`에 그대로 넘겼다. [5.5장 §5.2](05-05-attention.md#52-padding-mask)의 주의에서 본 차이다.

> **주의** 위 블록의 마지막 줄을 보면, `src_mask` 없이 `is_causal=True`만 준 결과(`hint`)는 mask를 주지 않은 결과와 최대 차이가 0.0이고 causal mask를 준 결과와는 0.99만큼 달랐다. 이 환경에서 causal mask가 걸리지 않은 것이다. 이 module은 autograd가 꺼져 있고(`torch.no_grad`) eval mode이고 `batch_first=True`인 batch 입력 같은 조건이 모두 맞으면 따로 만든 빠른 구현(fast path)을 쓴다 [@PyTorch2026q]. 소스에서 fast path는 `src_mask`와 padding(패딩) mask를 합친 mask로 계산을 부르며, 이 호출에는 `is_causal`이 넘어가지 않는다 [@PyTorch2026q]. 문서도 `is_causal`을 `src_mask`가 causal mask라는 힌트로 설명하고, 잘못된 힌트는 잘못된 실행을 낳을 수 있다고 경고한다 [@PyTorch2026q]. fast path를 타지 않는 경로는 반대로 오류를 낸다. 소스의 `multi_head_attention_forward`는 `is_causal=True`인데 mask가 없으면 「Need attn_mask if specifying the is_causal hint.」 RuntimeError를 낸다 [@PyTorch2026p]. 이 장의 환경에서도 같은 호출이 gradient를 켠 eval mode와 `torch.no_grad()` 안의 train mode에서는 이 오류로 멈췄다. 같은 인자가 경로에 따라 오류가 되기도 하고 조용히 무시되기도 한다. 그래서 causal mask는 `src_mask`로 직접 넘긴다.

## 5. 모델과 parameter 수

### 5.1 조립

`model.py`의 `TinyTransformer`는 부품을 이 순서로 잇는다.

1. token embedding `(11, 64)`에서 `(B, T, 64)`를 꺼내고 위치 표 `(16, 64)`의 앞 `T`행을 더한다(§2).
2. block 2개를 차례로 지난다(§4). shape는 `(B, T, 64)` 그대로다.
3. 마지막 LayerNorm을 하나 더 지난다. pre-norm은 덧셈 경로에 normalization(정규화)이 없어 쌓은 block 뒤에 이것을 둔다([5.6장 §4.1](05-06-transformer.md#41-layernorm의-두-자리)).
4. 출력 linear `nn.Linear(64, 11)`로 위치마다 logit 11개를 낸다. `nn.Linear`는 $\mathbf{y} = \mathbf{x}\mathbf{A}^\top + \mathbf{b}$를 계산하고 weight $\mathbf{A}$의 shape는 `(out_features, in_features)`다 [@PyTorch2026]. 그래서 출력 weight는 `(11, 64)`이고 bias(편향)는 11개다.

출력 linear의 weight `(11, 64)`는 token embedding `(11, 64)`와 shape가 같다. [5.4장 §6.2](05-04-embeddings-tokens.md#62-weight-tying)의 weight tying으로 둘을 하나로 쓸 수도 있지만, 이 장은 따로 둔다.

### 5.2 parameter 손 계산

부품마다 센다. block 하나는 §4.1의 49,984개이고, 그 안은 attention $4D^2 + 4D = 16{,}640$, FFN

$$2 \cdot D \cdot d_{\text{ff}} + d_{\text{ff}} + D = 33{,}088$$

과 LayerNorm 둘 $2 \times 2D = 256$이다. 모델 전체는 다음과 같다.

$$\underbrace{11 \cdot 64}_{704} + \underbrace{16 \cdot 64}_{1{,}024} + 2 \times 49{,}984 + \underbrace{2 \cdot 64}_{128} + \underbrace{64 \cdot 11 + 11}_{715} = 102{,}539$$

차례로 token embedding, 위치 표, block 둘, 마지막 LayerNorm, 출력 linear다. `torch.numel`은 tensor의 원소 총수를 돌려준다 [@PyTorch2026i]. `checks.py`가 모델의 parameter마다 `numel`을 더해 비교한다.

```text
parameter 손 계산: embedding 704 + 위치 1024 + block 49984 × 2 + 마지막 LayerNorm 128 + 출력 715 = 102539
parameter numel 합: 102539 · block 하나 49984 · nn.TransformerEncoderLayer 49984
```

손 계산과 `numel` 합이 102,539로 같다. 전체의 97.5%가 block 둘에 있다. 조건 (나)는 위치 표가 없어 101,515개, 조건 (다)는 block마다 attention과 그 앞 LayerNorm($16{,}640 + 128$개)이 없어 69,003개다.

### 5.3 C2: 앞 위치는 뒤 위치를 보지 않는다

causal mask가 모델 전체에서 지켜지는지 logit으로 확인한다. `checks.py`는 학습 전 모델에 token id `(3, 16)`을 넣고, 위치 10~15만 다른 token으로 바꾼 입력도 넣어 위치마다 logit의 최대 차이를 잰다.

```text
C2 위치 0~9의 logits 최대 차이: 0.0 · 위치 10~15: 0.853 ~ 1.342
```

바꾸지 않은 위치 0~9의 logit은 최대 차이가 정확히 0.0이고, 바꾼 위치 10~15는 0.85~1.34만큼 달라졌다. attention은 막은 칸에 weight 0을 주고, FFN·LayerNorm·위치 표는 위치마다 따로 계산하므로, 위치 0~9의 계산에는 위치 10~15의 값이 0의 weight로만 들어간다. [5.7장 §3.2](05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)에서 SmolLM2로 본 성질이 직접 짠 모델에서도 성립한다. 이 확인이 실패하면 학습 때 위치 $t$가 정답 token을 입력에서 베낄 수 있게 된다.

### 5.4 첫 loss 점검

학습 전 첫 loss가 class(클래스) $K$개에 고르게 찍은 값 $\log K$ 근처인지가 첫 점검이다([4.4장 §4.1](../part04-deep-learning/04-04-loss-functions.md#41-cross-entropy는-nat로-잰다), [4.11장 §3](../part04-deep-learning/04-11-build-training-loop.md#3-loss와-optimizer)). 이 모델의 출력 class는 11개다. 정답에는 숫자 0~9만 나오고 구분 token은 나오지 않지만, 학습 전 모델은 그것을 모른다. 그래서 기준은 $\log 10$이 아니라 $\log 11$이다.

```python
import math
import torch
from torch import nn

B, T, V, N = 64, 16, 11, 8
y = torch.randint(0, 10, (B, T), generator=torch.Generator().manual_seed(0))   # 정답은 숫자 0~9
y[:, :N] = -100                                            # 앞 절반은 뺀다
logits = torch.zeros(B, T, V)                              # 11개 class에 고르게 찍는 모델
loss_fn = nn.CrossEntropyLoss()
print(tuple(logits.flatten(0, 1).shape), (y != -100).sum().item())
print(round(loss_fn(logits.flatten(0, 1), y.flatten()).item(), 4), round(math.log(11), 4))
logits[..., 10] = float("-inf")                            # 구분 token은 답이 아니라는 것만 안다면
print(round(loss_fn(logits.flatten(0, 1), y.flatten()).item(), 4), round(math.log(10), 4))
```

```text
(1024, 11) 512
2.3979 2.3979
2.3026 2.3026
```

`CrossEntropyLoss`는 class 축을 둘째 축(dim 1)으로 받는다. 입력은 `(minibatch, C)`이거나 `(minibatch, C, d_1, …, d_K)`다 [@PyTorch2026e]. `(B, T, V)`는 class 축이 마지막이라, `(B·T, V) = (1024, 11)`로 펴서 `(minibatch, C)` 꼴로 준다. 그 가운데 −100이 아닌 정답은 $64 \times 8 = 512$개이고, 평균은 이 512개로 낸다. logit이 모두 0이면 loss는 정확히 $\log 11 = 2.3979$다. 구분 token의 logit만 $-\infty$로 두면 남은 10개에 고르게 찍는 셈이라 $\log 10 = 2.3026$이다.

실제 학습 전 모델의 첫 loss는 이보다 높았다. `checks.py`가 seed 0의 초기값과 첫 batch로 잰 값은 다음과 같다.

```text
학습 전 첫 loss 2.5175 (log 11 = 2.3979, log 10 = 2.3026) · 출력 절반에서 구분 token 확률 평균 0.0771
```

seed 0~4의 첫 loss는 2.5159~2.6770, 평균 2.5774로 $\log 11$보다 0.12~0.28 높았다. seed 0에서 정답 위치 8~15의 출력이 구분 token에 준 확률은 평균 0.077로 $1/11 \approx 0.091$ 근처였다. 학습 전 모델은 구분 token을 따로 배제하지 않는다. $\log 11$보다 높은 까닭은 logit이 0에 모여 있지 않고 퍼져 있기 때문이다. 이 크기를 어림할 수 있다. 마지막 LayerNorm의 weight는 1, bias는 0으로 초기화되므로 [@PyTorch2026g] 학습 전 출력 linear에 들어가는 vector는 원소의 제곱 평균이 1이다. `nn.Linear`의 weight와 bias는 $k = 1/\text{in\_features}$일 때 $U(-\sqrt{k}, \sqrt{k})$에서 뽑고 [@PyTorch2026], 그 variance는 $k/3$이다. 그래서 logit 하나의 variance는 대략 다음과 같다.

$$64 \times \frac{1}{3 \cdot 64} + \frac{1}{3 \cdot 64} \approx 0.3385, \qquad \sqrt{0.3385} \approx 0.58$$

앞 항이 weight, 뒤 항이 bias의 몫이다. 첫 batch의 출력 절반에서 잰 logit의 standard deviation은 seed 0~4에서 0.553~0.612, 평균 0.580으로 어림과 맞았다. [4.11장 §3](../part04-deep-learning/04-11-build-training-loop.md#3-loss와-optimizer)의 linear 모델에서 logit이 퍼져 첫 loss가 $\log 10$보다 높았던 것과 같은 현상이다. 첫 batch에서 logit의 절댓값은 가장 커도 1.83~2.49였다. 크게 확신한 채 틀린 예측이 섞일 만큼 큰 logit은 없었으므로, 이 점검은 통과로 본다.

## 6. 학습과 평가

### 6.1 학습 루프

training loop는 [4.11장 §4](../part04-deep-learning/04-11-build-training-loop.md#4-학습-루프)의 모양 그대로다. step마다 batch 64개를 새로 뽑고, logit `(64, 16, 11)`과 정답 `(64, 16)`을 펴서 loss를 계산하고, `zero_grad`·`backward`·`step`으로 parameter를 고친다. optimizer(옵티마이저)는 [4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)의 AdamW다. PyTorch `torch.optim.AdamW`의 기본값은 learning rate(학습률) 0.001, betas (0.9, 0.999), eps $10^{-8}$, weight decay(가중치 감쇠) 0.01이다 [@PyTorch2026f]. 이 장은 learning rate만 $3 \times 10^{-3}$으로 바꾸고 나머지는 기본값을 쓴다. warmup(워밍업), learning rate schedule(학습률 스케줄), gradient clipping(기울기 클리핑)은 쓰지 않는다.

`train.py`의 루프에서 step 하나의 핵심은 다음 다섯 줄이다.

1. `x, y = make_batch(64, 8, g)`: 입력 `(64, 16)`, 정답 `(64, 16)`
2. `loss = loss_fn(model(x).flatten(0, 1), y.flatten())`: `(1024, 11)`과 `(1024,)`
3. `opt.zero_grad()`
4. `loss.backward()`
5. `opt.step()`

batch를 매번 새로 뽑으므로, step마다 잰 train loss는 거의 모두 그 step의 weight가 아직 보지 않은 열에서 잰 값이다. seed마다 학습 열 96,000개 가운데 앞 step에 이미 나온 열은 38~54개였다. 같은 데이터를 epoch마다 다시 보는 [4.11장](../part04-deep-learning/04-11-build-training-loop.md)과 달리, 이 장에서는 train loss가 내려가는 것 자체가 처음 보는 열에서 맞힌다는 뜻이 된다.

### 6.2 평가: token accuracy와 sequence accuracy

평가는 학습이 끝난 모델 하나로, eval mode와 `torch.no_grad()` 안에서 한다. 지표는 셋이다.

- **test loss**: test 2,000개의 입력 16개 token을 한 번에 넣고 정답 위치 8~15의 cross-entropy(교차 엔트로피)를 평균한다.
- **token accuracy**: 같은 계산에서 정답 위치 8~15마다 logit이 가장 큰 token이 정답인 비율이다. 2,000 × 8 = 16,000개 token으로 잰다.
- **sequence accuracy**: 앞 9개 token(숫자 8개와 구분 token)만 주고 모델이 뒤 8개를 스스로 이어 쓰게 한 뒤, 8개가 모두 맞은 열의 비율이다.

sequence accuracy의 이어 쓰기는 greedy decoding이다. greedy decoding은 매번 마지막 위치에서 logit이 가장 큰 token 하나를 골라 열 뒤에 붙이는 방법이다. token을 고르는 여러 방법과 greedy의 한계는 [7.3장](../part07-language-models/07-03-decoding.md)에서 본다. `model.py`의 `greedy`는 앞 9개 token부터 시작해 길이 9, 10, …, 16인 열 전체를 차례로 모델에 넣는다(8번). 앞 위치의 계산을 저장해 두고 다시 쓰는 KV cache는 쓰지 않는다. 생성과 KV cache는 [7.2장 §4](../part07-language-models/07-02-llm-generation.md#4-kv-cache)에서 본다. 마지막으로 넣는 열이 16개라 위치 표 16행 안에서 끝난다.

두 accuracy는 앞 위치에 무엇이 들어가느냐가 다르다. token accuracy는 위치 9~15에 정답 token이 들어 있는 채로 잰다. 학습 때와 같은 조건이다. sequence accuracy는 모델이 앞에서 낸 token이 들어간다. 한 번 틀리면 그 틀린 token이 다음 위치의 입력이 된다. 정답 token을 앞 위치에 넣고 학습하는 것이 [5.3장 §3](05-03-rnn.md#3-입력과-출력의-모양)의 teacher forcing이고, token accuracy는 그 조건에서, sequence accuracy는 모델 출력을 이어 넣는 조건에서 잰다.

### 6.3 attention이 보는 위치

조건 (가)의 모델이 거울 위치를 찾는지 재기 위해, 첫 layer의 attention weight를 test 2,000개에서 모은다. 출력 위치 8~15의 query(쿼리) 행마다, head마다 weight가 가장 큰 key 위치가 거울 위치와 같은 비율을 낸다(M2). head 4개의 weight를 평균한 뒤의 비율도 함께 낸다. 이 측정은 실행 전에 방법만 정하고 기준값은 두지 않았다.

## 실행 결과

**실행 조건.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32. 데이터는 §1의 뒤집기(숫자 8개, 서로 independent, 중복 허용), 학습 batch는 step마다 seed를 준 generator로 새로, test는 seed 99의 2,000개다. 모델은 `D = 64`, $h = 4$, $L = 2$, $d_{\text{ff}} = 256$, GELU, pre-norm, learned positional embedding 16행, dropout 0이다. 학습은 AdamW(learning rate $3 \times 10^{-3}$, weight decay 0.01), batch 64, 1,500 step이고, loss는 정답 위치 8~15만으로 냈다. 모델 초기값과 batch generator의 seed는 0~4다. 설정과 가설은 실행 전에 적어 두었다. `train.py`와 `checks.py`를 깨끗한 새 프로세스로 두 번씩 돌려 「시간」 줄을 뺀 출력이 글자까지 같았다.

**표 1.** 세 조건의 결과(seed 0~4, 평균 ± standard deviation).

| 조건 | parameter 수 | 첫 loss | test loss | token accuracy | sequence accuracy |
|---|---|---|---|---|---|
| (가) 위치 정보 있음 | 102,539 | 2.5774 ± 0.0681 | 0.0001 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| (나) 위치 정보 없음 | 101,515 | 2.5743 ± 0.0438 | 0.1702 ± 0.0267 | 0.9365 ± 0.0103 | 0.6163 ± 0.0567 |
| (다) attention 없음 | 69,003 | 2.5323 ± 0.0364 | 2.3043 ± 0.0007 | 0.1004 ± 0.0038 | 0.0000 ± 0.0000 |

standard deviation은 다섯 seed의 값으로 구했고 seed 수 − 1로 나눴다. (가)의 token accuracy와 sequence accuracy는 다섯 seed 모두 1.0000이었고, 반올림하지 않은 값도 1.0이었다.

![세 조건의 step별 train loss](../figures/05-08-curves.svg)

그림: 세 조건의 learning curve(학습 곡선)다. 25 step마다 평균한 train loss를 다시 seed 0~4로 평균한 선이고, 옅은 띠는 다섯 seed의 최솟값~최댓값이다. 점선 둘은 $\log 11$과 $\log 10$이다.

표 1과 그림에서 읽을 것은 넷이다.

- **H1이 성립했다.** 실행 전에 「(가)의 test token accuracy가 다섯 seed 모두 0.99 이상」이라는 가설을 세웠다. 다섯 seed 모두 1.0000이었다. 학습은 빨랐다. 25 step마다의 평균 train loss가 처음 0.01 아래로 내려간 구간은 다섯 seed 모두 step 50~74였다. step 74까지 학습이 본 열은 $75 \times 64 = 4{,}800$개로, 만들 수 있는 열 $10^8$개의 극히 일부다. 열을 외운 것이 아니라 뒤집는 규칙을 배웠다는 뜻이다.
- **H2가 성립했다.** 실행 전에 「(다)의 test loss가 다섯 seed 모두 $\log 10 \approx 2.303$에서 0.05 안」이라는 가설을 세웠다. 다섯 seed의 test loss는 2.3036~2.3053으로 모두 그 안이었다. attention이 없으면 위치마다 자기 token과 자기 위치만 본다. 출력 위치 $8 + i$가 맞혀야 할 입력 위치 $7 - i$의 숫자는 다른 숫자와 independent하게 뽑았으니, 자기 token을 보아도 그 숫자에 대한 정보가 없다. 그래서 학습할 수 있는 최선은 숫자 10개에 고르게 찍는 것이고 그 loss가 $\log 10$이다. token accuracy 0.1004 ± 0.0038도 찍기의 0.1과 같은 크기다. 모델이 배운 것은 첫 loss의 $\log 11$에서 $\log 10$으로 가는 몫, 곧 구분 token은 답이 아니라는 것뿐이다.
- **M1: 위치 정보가 없어도 꽤 풀었다.** (나)의 token accuracy는 0.9261~0.9474, sequence accuracy는 0.5565~0.6775였다. 다섯 seed 모두 (가)보다 낮았지만 찍기와는 거리가 멀다. sequence accuracy가 token accuracy보다 훨씬 낮은 것은 8개를 모두 맞혀야 하기 때문이다. 위치마다 independent하게 맞힌다고 치면 평균 token accuracy 0.9365의 8제곱은 0.59이고, 잰 sequence accuracy의 평균은 0.616이었다. learning curve에서도 (나)의 train loss는 step 300~324의 평균이 0.59, 마지막 25 step의 평균이 0.176으로 (가)보다 훨씬 천천히 내려갔다.
- **M2: 첫 layer가 거울 위치를 본다.** (가)의 첫 layer에서 head마다 출력 위치 8~15의 query가 가장 큰 weight를 준 key가 거울 위치인 비율은 0.907~1.000이었다. 다섯 seed 모두 그 비율이 1.000인 head가 적어도 하나 있었고, head 4개의 weight를 평균하면 다섯 seed 모두 비율이 1.000이었다.

![위치 정보가 있는 모델의 첫 layer attention weight를 head마다 한 칸씩 그린 그림](../figures/05-08-attention.svg)

그림: (가) seed 0 모델의 첫 layer다. head마다 test 2,000개의 attention weight를 평균해 head 1~4를 한 칸씩 그렸다. 행은 query 위치, 열은 key 위치이고 진할수록 weight가 크다. 빨간 테두리가 거울 위치이고, 점선 아래가 정답을 내야 하는 query 8~15다.

그림의 아래 절반에서 진한 칸이 오른쪽 위에서 왼쪽 아래로 이어지는 대각선을 이룬다. query 8이 key 7을, query 15가 key 0을 본다. 네 head 모두 query 8~15의 8개 행에서 평균 weight가 가장 큰 칸이 거울 위치였다. 거울 칸의 평균 weight는 head 2가 모든 행에서 0.91 이상이었고, head 1은 가장 작은 행이 0.29였다. 위쪽 절반, 곧 loss에 들지 않는 query 0~7의 무늬는 head마다 다르다. 거기서 무엇을 계산하는지는 이 장에서 재지 않았다.

(나)의 결과는 위치 정보를 넣지 않으면 못 푼다는 직관과 다르다. Haviv 등은 명시적 positional encoding이 없는 causal Transformer language model도 표준 모델과 비슷한 성능을 낸다고 보고했다 [@Haviv2022]. 차이는 작지만 위치 정보가 없는 모델이 언제나 조금 나빴다 [@Haviv2022]. 그 측정은 WikiText-103과 the Pile 일부에서 잰 language modeling 성능이었다 [@Haviv2022]. 저자들은 causal attention이 있으면 모델이 각 token이 attend할 수 있는 앞 token의 수를 알아내고, 그것으로 절대 위치를 어림한다고 추측한다 [@Haviv2022]. 증명이 아니라 추측이다. 같은 논문에서 masked language modeling(마스크 언어 모델링)으로 학습한, causal mask가 없는 모델은 위치 정보 없이 수렴하지 못했다 [@Haviv2022]. 이 장의 실험은 그 추측을 시험하지 않았다. (나)의 첫 layer에서 head 평균 weight의 거울 위치 비율은 0.008~0.135로 낮았다는 것만 덧붙인다. (나)가 어떻게 풀었는지는 이 장의 측정으로 말할 수 없다.

**C1~C3.** 학습 전 확인은 모두 기준 안이었다. C1(SDPA와 대조) $1.2 \times 10^{-7}$, C2(뒤 위치를 바꾼 앞 위치 logit) 정확히 0.0, C3(`nn.TransformerEncoderLayer`와 대조) `torch.no_grad()`에서 $4.8 \times 10^{-7}$, gradient를 켠 채 $3.6 \times 10^{-7}$이다.

**시간.** `train.py` 한 번이 네 번의 실행에서 119.7~126.0초 걸렸다. 학습 한 번(1,500 step과 평가)은 (가)·(나)가 9.8~11.0초, (다)가 2.7~3.0초였다. `checks.py`는 약 0.5초였다. 시간은 실행마다 조금씩 다르다.

## 바꿔 보기

`train.py`는 기본 설정에서 하나씩 바꿀 수 있는 인자를 받는다. `--conditions 가 --seeds 0`처럼 조건과 seed를 줄이면 한 번에 10초 안팎이다. 2와 5는 실행한 결과를 적었고, 나머지는 무엇을 관찰할지만 적는다.

**1. sinusoidal 위치.** `--pos sinusoidal`로 학습하는 표 대신 [5.6장 §5.2](05-06-transformer.md#52-sinusoidal-positional-encoding)의 sine·cosine 표를 더한다. 관찰할 것은 test token accuracy와 train loss가 0.01 아래로 내려가는 step이다. 원 논문은 번역 실험에서 두 방식이 거의 같은 결과를 냈다고 보고했다 [@Vaswani2017]. 이 task에서도 그런지 본다.

**2. causal mask 빼기.** `--no-causal`로 attention의 mask를 뺀다. 조건 (가) 설정에서 seed 0~4를 돌렸다. 마지막 100 step의 train loss는 평균 0.00006~0.00007로 (가)와 같은 크기였다. step 0~9부터 step 1,400~1,499까지 비교한 여섯 구간에서는 다섯 seed 모두 mask를 뺀 쪽의 평균 train loss가 (가)보다 낮았다. 차이가 가장 큰 것은 앞쪽으로, step 10~24의 평균이 (가) 1.358, mask 없음 1.131이었다. test token accuracy도 다섯 seed 모두 1.0000이었다. 그런데 greedy로 이어 쓴 sequence accuracy는 seed 0과 4가 1.0000, 나머지가 0.9975, 0.9630, 0.9940으로 떨어졌다. 관찰할 것은 이 차이의 까닭이다. mask가 없으면 학습 때 입력 위치 $8 + i$($i \le 6$)는 정답인 위치 $9 + i$의 token을 입력에서 바로 볼 수 있다. 생성 때는 그 뒤 token이 아직 없다. 학습 때와 생성 때 각 위치가 보는 것이 달라진다. seed마다 첫 layer의 거울 위치 비율도 출력되니 (가)와 비교한다.

**3. post-norm.** `--post-norm`으로 LayerNorm을 덧셈 뒤로 옮긴다. 이때 마지막 LayerNorm은 두지 않는다. 관찰할 것은 처음 100 step의 train loss다. warmup 없이 learning rate $3 \times 10^{-3}$에서 시작하는 이 설정이 post-norm에서도 pre-norm만큼 빨리 내려가는지 본다. pre-norm과 post-norm의 학습 안정성 분석은 [5.6장 §4.3](05-06-transformer.md#43-xiong-등의-분석)에서 보았다.

**4. `D`·$h$·$L$.** `--D`, `--h`, `--L`로 크기를 바꾼다. `--D 32`, `--L 1`처럼 줄여 가며 (가)가 언제부터 1.0000에 못 미치는지 찾는다. parameter 수가 block마다 $12D^2 + 13D$로 바뀌는 것을 출력으로 확인한다. `D`가 $h$로 나누어떨어지게 head 수 $h$를 골라야 한다. PyTorch의 `nn.MultiheadAttention`도 `embed_dim`을 `num_heads`개 head로 나눠 각 head의 차원을 `embed_dim // num_heads`로 둔다 [@PyTorch2026p]. `model.py`는 나누어떨어지지 않으면 `assert`에서 멈춘다.

**5. 숫자 9개.** `--N 9 --max-len 16`으로 열을 길이 19로 늘리되 위치 표는 16행으로 둔다. 입력 길이가 18이 되어 위치 16·17을 꺼내야 한다. 이 장의 환경에서는 첫 step에서 `IndexError: index out of range in self`로 멈췄다. [5.6장 §5.3](05-06-transformer.md#53-learned-positional-embedding)에서 본 대로 표에 없는 위치에는 꺼낼 행이 없다. `--max-len`을 빼면 표가 입력 길이 18행으로 늘어난다. 그렇게 다시 학습해 1,500 step으로 충분한지 본다.

**6. 그대로 베끼기.** `--task copy`로 구분 token 뒤에 숫자를 뒤집지 않고 그대로 쓰게 한다. 관찰할 것은 「실행 결과」의 attention 그림이 어떻게 바뀌는지다. 출력 위치 $8 + i$가 봐야 할 입력 위치를 먼저 손으로 적어 보고, `train.py --json`의 `attn_map_seed0`으로 확인한다.

**7. 중복 없이 뽑기.** `--no-repeat`로 숫자 8개를 서로 다르게 뽑는다. 관찰할 것은 조건 (다)의 test loss가 $\log 10$보다 낮아지는지, 낮아진다면 왜인지다. 숫자가 서로 다르면 출력 위치 $8 + i$가 보는 자기 token에 대해 무엇을 알 수 있는지 생각해 보고, loss의 바닥을 손으로 어림해 맞춰 본다.

**8. device.** `--device mps`로 macOS의 MPS device(장치)에서 학습한다(있을 때만). 관찰할 것은 학습 한 번의 시간과 test 결과가 CPU와 같은지다. 작은 모델에서 두 device의 시간 비교와 결과가 갈리는 까닭은 [4.11장 「바꿔 보기」 6](../part04-deep-learning/04-11-build-training-loop.md#바꿔-보기)과 [2.5장 §5.4](../part02-math-and-tools/02-05-pytorch-basics.md#54-cpu와-mps의-결과는-같은가)에서 보았다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 직접 짠 block과 `nn.Transformer`·`nn.TransformerEncoderLayer` | 이 장은 부품의 shape를 보려고 직접 짰고, PyTorch layer는 같은 함수인지 대조하는 데만 썼다([§4.2](#42-c3-nntransformerencoderlayer와-대조)의 C3) |
| 학습 때 모든 위치를 한 번에, 생성 때 하나씩 | 학습은 정답 열 16개를 한 번에 넣고 causal mask로 위치마다 앞만 보게 해 16개 위치를 동시에 계산한다. greedy 생성은 token 하나를 붙일 때마다 열 전체를 다시 넣는다. 위치 $t$의 출력이 앞 위치로만 정해지므로(C2) 두 방식이 같은 모델로 돈다 |
| `ignore_index`로 뺀 위치와 mask로 가린 위치 | `ignore_index`는 loss에서 정답 위치를 빼는 것이라 출력 쪽이다. 그 위치도 계산은 되고 뒤 위치의 attention이 그 위치를 본다. causal mask는 attention에서 key 위치를 가리는 것이라 입력 쪽이다 |
| token accuracy와 sequence accuracy | token accuracy는 앞 위치에 정답 token을 넣은 채([5.3장 §3](05-03-rnn.md#3-입력과-출력의-모양)의 teacher forcing 조건) 위치마다 맞힌 비율이다. sequence accuracy는 모델이 낸 token을 이어 넣으며 8개를 모두 맞힌 열의 비율이다. (나)에서 0.9365와 0.6163으로 크게 달랐다 |
| 첫 loss 기준 $\log 11$과 (다)의 바닥 $\log 10$ | $\log 11$은 출력 class 11개에 고르게 찍은 값이고, $\log 10$은 정답에 실제로 나오는 class 10개에 고르게 찍은 값이다. 학습 전 모델은 구분 token이 답이 아니라는 것을 모른다 |
| `src_mask`와 `is_causal` | `nn.TransformerEncoderLayer`에서 `is_causal`은 `src_mask`가 causal mask라는 힌트다 [@PyTorch2026q]. 이 장의 환경에서 `torch.no_grad()`와 eval mode로 `is_causal=True`만 주면 mask가 걸리지 않았다. mask는 `src_mask`로 준다 |

## 정리

- 뒤집기 task는 숫자 8개, 구분 token, 거꾸로 쓴 8개로 된 길이 17의 열이다. 입력은 앞 16개, 정답은 한 칸 민 16개이고, 정답의 앞 절반은 −100으로 바꿔 loss에서 뺐다. 출력 위치 $8 + i$는 거울 위치 $7 - i$의 숫자를 내야 한다.
- 모델은 token embedding `(11, 64)`과 위치 표 `(16, 64)`의 합, pre-norm block 2개, 마지막 LayerNorm, 출력 linear `(11, 64)`다. shape는 `(B, 16)` → `(B, 16, 64)` → score `(B, 4, 16, 16)` → `(B, 16, 64)` → logit `(B, 16, 11)`이다. parameter는 손 계산과 `numel` 모두 102,539개였다.
- 학습 전에 직접 짠 attention을 SDPA와(C1, $1.2 \times 10^{-7}$), 앞 위치 logit이 뒤 위치와 무관한지(C2, 0.0), block을 `nn.TransformerEncoderLayer`와(C3, $4.8 \times 10^{-7}$) 대조했다. 첫 loss는 logit이 0에 모이지 않고 퍼져 있어 $\log 11$보다 0.12~0.28 높았다.
- 위치 정보가 있는 모델은 다섯 seed 모두 test token accuracy와 sequence accuracy가 1.0000이었고(H1), 첫 layer의 attention이 거울 위치를 보았다(M2). attention을 뺀 모델의 test loss는 다섯 seed 모두 $\log 10$에서 0.003 안이었다(H2).
- 위치 정보를 뺀 모델은 token accuracy 0.9365 ± 0.0103, sequence accuracy 0.6163 ± 0.0567로, 다섯 seed 모두 위치 정보가 있는 모델보다 낮았지만 찍기보다 훨씬 나았다(M1).

## 확인 문제

1. `B = 64`, `T = 16`, `D = 64`, $h = 4$일 때 score tensor의 shape와 원소 수는?
2. 이 장 모델의 parameter 102,539개를 부품별로 나눠 보라.
3. 바꿔 보기 2에서 causal mask를 빼면 앞쪽 step의 train loss가 다섯 seed 모두 더 낮았다. 왜 그런가?
4. 정답의 앞 절반(정답 위치 0~7)도 loss에 넣으면 무엇이 달라지나?
5. 학습 전 첫 loss의 기준이 $\log 10$이 아니라 $\log 11$인 까닭은?

<details>
<summary>답</summary>

1. score는 head마다 query 위치 × key 위치의 matrix라 `(B, h, T, T) = (64, 4, 16, 16)`이다. 원소는

    $$64 \times 4 \times 16 \times 16 = 65{,}536$$

    개이고, float32로 262,144바이트다. `D`는 score의 shape에 들어가지 않는다. head마다 `D / h = 16`차원 vector끼리 dot product(내적)를 하고 그 결과는 scalar(스칼라) 하나이기 때문이다.

2. token embedding $11 \times 64 = 704$, 위치 표 $16 \times 64 = 1{,}024$, block 둘 $2 \times 49{,}984$, 마지막 LayerNorm 128, 출력 linear $64 \times 11 + 11 = 715$다. block 하나는 attention $4D^2 + 4D = 16{,}640$, FFN 33,088, LayerNorm 둘 256이다. 합은 102,539다.
3. mask가 없으면 입력 위치 $8 + i$($i = 0, \dots, 6$)가 자기 정답, 곧 열의 위치 $9 + i$에 있는 token을 입력에서 직접 볼 수 있다. 그 token은 입력 위치 $9 + i$에 그대로 들어 있다. 거울 위치를 찾는 대신 바로 다음 위치의 token을 베끼면 되므로 배우기가 더 쉽다. 정답이 입력에 없는 것은 마지막 위치 15뿐이다. 생성 때는 뒤 token이 없어 베낄 수 없으므로, 이렇게 낮아진 train loss는 생성 성능을 말해 주지 않는다. 실제로 sequence accuracy가 세 seed에서 1.0000 아래였다.
4. 정답 위치 0~6은 independent하게 뽑은 숫자라 맞힐 수 없고, 잘 배워도 위치마다 $\log 10$이 남는다. 위치 7(구분 token)은 맞힐 수 있다. loss는 16개 위치의 평균이 되어 바닥이 0이 아니라

    $$\frac{7 \log 10}{16} \approx 1.007$$

    근처가 된다. loss 값으로 학습이 잘 됐는지 읽기 어려워지고, 맞힐 수 없는 위치의 gradient가 숫자 10개에 고르게 찍는 쪽으로 계속 섞인다. token accuracy를 정답 위치 8~15로만 재면 그 지표는 그대로 읽을 수 있다.
5. 출력 class가 숫자 10개와 구분 token을 합한 11개이기 때문이다. 정답 위치 8~15에는 숫자만 나오지만, 학습 전 모델은 그것을 모르고 11개 logit에 비슷한 값을 낸다. logit이 모두 같으면 loss는 정확히 $\log 11 = 2.398$이다.

</details>

## 더 읽을거리

- [@Vaswani2017] §3. encoder(인코더)·decoder(디코더) block, scaled dot-product attention과 multi-head attention, decoder의 masking, positional encoding을 정의한다
- [@Radford2018] §3.1과 §4.1. decoder-only Transformer에 learned position embedding과 GELU를 쓴 GPT의 입력 식과 모델 설정을 적는다
- [@PyTorch2026q] `torch.nn.TransformerEncoderLayer` 문서와 소스. `norm_first`, `activation`, `src_mask`와 `is_causal`, fast path의 조건이 있다
- [@PyTorch2026p] `torch.nn.functional.scaled_dot_product_attention`과 `torch.nn.MultiheadAttention` 문서. 참고 구현과 boolean mask의 뜻이 있다. Q·K·V projection weight를 쌓는 순서는 소스 `torch/nn/functional.py`에 있다
- [@Haviv2022] 명시적 positional encoding 없는 causal language model이 위치 정보를 얻는다는 측정과 저자들의 추측을 보고한다
