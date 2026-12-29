# 5.7 encoder·decoder·encoder-decoder

> **수준** L3 · **선수** [5.6 Transformer block](05-06-transformer.md) · **이 장의 질문** BERT형·GPT형·T5형은 구조와 쓰임이 어떻게 다른가?

## 한눈에

- 원래 Transformer는 encoder(인코더)와 decoder(디코더)를 모두 둔 encoder-decoder(인코더-디코더)다. encoder는 mask(마스크) 없는 self-attention으로 입력 전체를 읽고, decoder는 causal mask를 건 self-attention에 encoder 출력을 보는 cross-attention을 더한 block을 쌓는다. encoder만 남긴 것이 encoder-only, decoder만 남긴 것이 decoder-only다.
- 세 구조를 가르는 주요 요소는 각 위치가 어느 위치를 보게 하느냐, 곧 mask다. 같은 block 하나에 mask만 바꿔 넣고 마지막 위치의 입력을 바꾸면, mask가 없을 때는 6개 위치의 출력이 모두 바뀌고 causal mask에서는 마지막 위치만 바뀌었다.
- encoder-only(BERT형)는 위치마다 앞뒤 문맥을 모두 본 vector(벡터)를 낸다. 맨 앞에 둔 classification(분류)용 token(토큰)의 vector로 문장을 분류하고, 위치마다의 vector로 token마다 label(라벨)을 붙인다. BERT-base는 block 12개, `D = 768`, head 12개로 parameter(파라미터)가 약 110M이다.
- decoder-only(GPT형)는 위치마다 그 위치까지만 보고 다음 token의 logit(로짓)을 낸다. SmolLM2-135M에 마지막 token만 다른 두 입력을 넣으면 앞 다섯 위치의 logits 최대 차이가 0.0이고 마지막 위치만 11.335였다.
- encoder-decoder(T5형)는 encoder가 입력을 한 번 읽고, decoder가 cross-attention으로 그 출력을 보며 출력을 만든다. T5와 Whisper가 이 구조다. T5 논문은 block을 $L$개씩 둔 encoder-decoder가 block $2L$개인 decoder-only와 parameter 수는 거의 같고 계산 비용은 block $L$개인 decoder-only와 거의 같다고 어림한다.

## 1. 같은 block, 다른 연결

[5.6장 §1](05-06-transformer.md#1-block-한-장의-그림)에서 multi-head self-attention과 feed-forward network(FFN)를 residual connection(잔차 연결)과 layer normalization(LayerNorm, 층 정규화)으로 감싼 Transformer block을 조립했다. 이 장은 그 block을 어떻게 이어 쌓느냐에 따라 갈리는 세 구조를 본다.

### 1.1 원래 Transformer의 encoder와 decoder

Vaswani 등은 sequence(시퀀스)를 다른 sequence로 바꾸는 neural network(신경망) 모델 가운데 당시 경쟁력 있는 것 대부분이 encoder-decoder 구조라는 데서 출발한다 [@Vaswani2017]. encoder는 입력 기호 표현의 sequence $(x_1, \dots, x_n)$을 연속 표현의 sequence $\mathbf{z} = (\mathbf{z}_1, \dots, \mathbf{z}_n)$으로 바꾼다 [@Vaswani2017]. decoder는 $\mathbf{z}$를 받아 출력 기호의 sequence $(y_1, \dots, y_m)$을 한 번에 한 원소씩 만든다 [@Vaswani2017]. 단계마다 앞서 만든 기호를 입력으로 더 받으므로 autoregressive하다 [@Vaswani2017]. [1.2장 §2.4](../part01-big-picture/01-02-naming-axes.md#24-방식-출력을-어떤-방법으로-만들어-내나)의 autoregressive model(자기회귀 모델) 방식이다. 원 논문의 주 실험은 WMT 2014의 영어→독일어 번역과 영어→프랑스어 번역이었다 [@Vaswani2017].

Transformer는 encoder와 decoder 모두에 self-attention과 위치마다 거는 fully connected layer(완전 연결 층)를 쌓아 이 구조를 따른다 [@Vaswani2017]. [5.6장 §1](05-06-transformer.md#1-block-한-장의-그림)에서 본 대로 encoder는 multi-head self-attention과 FFN 두 sub-layer로 된 layer(층), 곧 이 책의 Transformer block을 $N = 6$개 쌓는다 [@Vaswani2017]. 이 $N$이 이 책의 block 수 $L$이다. decoder도 layer 6개를 쌓되, 두 sub-layer에 더해 encoder stack(block을 쌓은 묶음)의 출력에 multi-head attention을 하는 셋째 sub-layer를 끼운다 [@Vaswani2017]. decoder의 self-attention은 각 위치가 뒤 위치를 보지 못하도록 고쳐져 있다 [@Vaswani2017]. 또 decoder 입력은 출력 embedding(임베딩) 열을 오른쪽으로 한 칸 민 것이라, 위치 $i$에는 $i$번째보다 앞의 출력만 들어간다. 이 masking과 한 칸 밀기가 합쳐져, 위치 $i$의 예측은 $i$보다 앞 위치의 알려진 출력에만 기댄다 [@Vaswani2017].

원 논문은 multi-head attention을 세 가지 방식으로 쓴다고 정리한다 [@Vaswani2017]. query(쿼리)·key(키)·value(값)를 어디서 가져오느냐와 mask로 나누면 다음과 같다.

| 쓰는 곳 | query | key·value | 볼 수 있는 위치 |
|---|---|---|---|
| encoder의 self-attention | encoder 앞 layer의 출력 | 같은 곳 | encoder 앞 layer의 모든 위치(mask 없음) |
| decoder의 self-attention | decoder 앞 layer의 출력 | 같은 곳 | 자기 위치까지(causal mask) |
| encoder-decoder attention | 같은 decoder block에서 causal self-attention sublayer를 지난 출력 | encoder의 출력 | 입력 sequence의 모든 위치 |

encoder의 self-attention에서는 key·value·query가 모두 encoder 앞 layer의 출력에서 오고, 각 위치가 앞 layer의 모든 위치를 볼 수 있다 [@Vaswani2017]. decoder의 self-attention은 각 위치가 자기 위치까지(자기 포함)의 모든 위치를 보게 하고, autoregressive 성질을 지키려고 뒤 위치에서 앞 위치로 가는 정보를 막는다 [@Vaswani2017]. 막는 방법은 [5.5장 §5.1](05-05-attention.md#51-causal-mask)의 causal mask다. encoder-decoder attention에서는 query가 decoder 쪽에서 오고 key와 value는 encoder의 출력에서 온다 [@Vaswani2017]. decoder block 안에서는 self-attention sublayer 뒤에 이 attention이 오므로 [@Raffel2020], query는 같은 block에서 causal self-attention sublayer를 지난 출력이다. 그래서 decoder의 모든 위치가 입력 sequence의 모든 위치를 볼 수 있다 [@Vaswani2017]. 이것이 [5.5장 §4](05-05-attention.md#4-self-attention과-cross-attention)의 cross-attention이다. decoder의 마지막 출력은 학습된 linear 변환과 softmax(소프트맥스)를 거쳐 다음 token 확률이 된다 [@Vaswani2017].

### 1.2 한쪽만 남기기

block을 쌓는 방식은 이것만이 아니다. T5 논문은 원래 Transformer가 sequence-to-sequence(seq2seq) task(과제)를 위한 encoder-decoder였고, Transformer layer stack 하나로 된 모델도 language modeling(언어 모델링)이나 classification, 글에서 답이 되는 구간을 찾는 span 예측에 흔히 쓴다고 쓴다 [@Raffel2020]. BERT의 구조는 다층 양방향 Transformer encoder이고 [@Devlin2019], GPT는 다층 Transformer decoder다 [@Radford2018]. 이 책은 encoder 쪽 block만 쌓은 구조를 encoder-only, decoder 쪽 block만 쌓은 구조를 decoder-only라 부른다. decoder-only에는 encoder가 없으므로 decoder block에 cross-attention도 없다.

![encoder-only, decoder-only, encoder-decoder의 block 연결](../figures/05-07-structures.svg)

그림: 점선 상자가 $L$개 쌓는 block 하나다. ①은 mask 없는 self-attention, ②는 causal mask를 건 self-attention만 쓴다. ③의 decoder block은 sublayer가 셋이고, encoder의 마지막 출력이 cross-attention의 key·value로 들어간다. 각 sublayer를 감싼 residual connection과 LayerNorm은 생략했다.

### 1.3 각 위치가 보는 곳을 정하는 mask

세 구조의 block은 부품이 거의 같다. T5 논문은 구조를 가르는 주요 요소가 모델 안 attention들이 쓰는 mask라고 쓴다 [@Raffel2020]. 그 그림 3은 mask 세 가지를 보인다 [@Raffel2020]. fully-visible mask는 모든 출력 위치에서 입력 전체를 보게 하고, causal mask는 $i$번째 출력이 뒤 입력에 기대지 않게 하며, prefix가 있는 causal mask는 입력 앞부분에만 fully-visible mask를 쓴다 [@Raffel2020]. 이 책은 마지막 것을 prefix mask라 부르고 §3.3에서 쓴다.

![세 가지 attention mask](../figures/05-07-masks.svg)

그림: 행은 query 위치, 열은 key 위치다. 색칠한 칸이 볼 수 있는 key이고, 빗금 칸은 softmax 전에 $-\infty$로 막는다. ③은 앞 3개 위치가 prefix다.

mask가 무엇을 바꾸는지 같은 block 하나로 확인한다. `nn.TransformerEncoderLayer` 하나에 세 mask를 차례로 넣고, 한 위치의 입력만 바꿨을 때 어느 위치의 출력이 달라지는지 본다. 이 module의 boolean mask는 True가 막는 칸이다([5.5장 §5.2](05-05-attention.md#52-padding-mask)의 주의).

```python
import torch
from torch import nn

torch.manual_seed(0)
T = 6
layer = nn.TransformerEncoderLayer(16, 4, 64, dropout=0.0, batch_first=True)
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # True = 막는다
prefix = causal.clone()
prefix[:3, :3] = False                                     # 앞 3개 위치끼리는 서로 본다
x = torch.randn(1, T, 16)
for name, mask in (("fully-visible", None), ("causal", causal), ("prefix", prefix)):
    for pos in (5, 1):                                     # 이 위치의 입력만 바꾼다
        x2 = x.clone()
        x2[0, pos] = torch.randn(16)
        diff = (layer(x, src_mask=mask) - layer(x2, src_mask=mask)).abs().amax(dim=-1)[0]
        print(f"{name:13} 위치 {pos} 바꿈:", [int(d > 0) for d in diff])
```

```text
fully-visible 위치 5 바꿈: [1, 1, 1, 1, 1, 1]
fully-visible 위치 1 바꿈: [1, 1, 1, 1, 1, 1]
causal        위치 5 바꿈: [0, 0, 0, 0, 0, 1]
causal        위치 1 바꿈: [0, 1, 1, 1, 1, 1]
prefix        위치 5 바꿈: [0, 0, 0, 0, 0, 1]
prefix        위치 1 바꿈: [1, 1, 1, 1, 1, 1]
```

1은 그 위치의 출력이 달라졌다는 뜻이고, 0은 최대 차이가 정확히 0이라는 뜻이다. mask가 없으면 어느 위치를 바꾸든 6개 위치가 모두 달라진다. 모든 위치가 모든 위치를 보기 때문이다. causal mask에서는 위치 5를 바꾸면 위치 5만, 위치 1을 바꾸면 위치 1~5가 달라지고 위치 0은 그대로다. 위치 $i$의 출력이 위치 0~$i$의 입력으로만 정해진다는 뜻이다. prefix mask에서는 뒤쪽 위치 5를 바꾸면 위치 5만 달라지지만, prefix 안의 위치 1을 바꾸면 6개 위치가 모두 달라진다. prefix 안에서는 양쪽을 보고, 그 뒤로는 causal로 이어지기 때문이다. seed(시드) 0~4에서 돌려도 다섯 번 모두 같은 0·1 패턴이었다.

weight(가중치)는 세 경우 모두 같다. 같은 block이 mask 하나로 encoder-only의 block도 되고 decoder-only의 block도 된다. encoder-decoder의 decoder block은 여기에 cross-attention을 더한 것이다(§4).

> **핵심** 원래 Transformer의 encoder는 mask 없는 self-attention, decoder는 causal self-attention과 cross-attention을 쓴다. encoder만 남긴 것이 encoder-only, decoder만 남긴 것이 decoder-only다. block의 부품은 거의 같고, 각 위치가 어디를 보느냐는 mask가 정한다.

## 2. encoder-only: BERT형

[1.5장 §3.1](../part01-big-picture/01-05-landmark-models.md#31-bert-encoder로-앞뒤-문맥을-함께-읽는다)에서 BERT를 앞뒤 문맥을 함께 읽는 encoder로 소개했다. BERT의 구조는 Vaswani 등의 원래 구현에 기반한 다층 양방향 Transformer encoder다 [@Devlin2019]. 양방향이란 각 위치가 왼쪽과 오른쪽 문맥을 모두 본다는 뜻이다. T5 논문도 BERT가 fully-visible mask를 쓰고, classification token의 출력으로 입력을 분류한다고 정리한다 [@Raffel2020]. 그래서 encoder-only의 출력은 입력과 같은 길이의 vector 열이고, 각 vector는 문장 전체를 본 결과다. §1.3에서 본 대로 어느 한 token이 바뀌면 모든 위치의 vector가 달라진다.

**출력을 어떻게 쓰나.** BERT에서 모든 sequence의 첫 token은 특별한 classification token `[CLS]`이고, 이 token의 마지막 layer 출력을 classification task를 위한 sequence 전체의 representation(표현)으로 쓴다 [@Devlin2019]. fine-tuning(파인튜닝)에서는 위치마다의 token representation을 sequence tagging(시퀀스 태깅, token마다 label 붙이기)이나 question answering(질의응답) 같은 token 단위 task의 출력 layer에 넣고, `[CLS]` representation을 entailment(함의 판단, 한 문장이 다른 문장을 뒷받침하는지 가리기)나 sentiment analysis(감성 분석) 같은 classification의 출력 layer에 넣는다 [@Devlin2019]. 두 쓰임을 shape로 본다. 위치 정보는 생략했다([5.6장 §5](05-06-transformer.md#5-위치-정보)).

```python
import torch
from torch import nn

torch.manual_seed(0)
V, D, CLS = 100, 16, 0                                     # vocabulary 크기, 차원, classification token의 id
emb = nn.Embedding(V, D)
layer = nn.TransformerEncoderLayer(D, 4, 64, dropout=0.0, batch_first=True)
encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)   # mask 없는 block 2개
ids = torch.randint(1, V, (2, 6))
ids[:, 0] = CLS                                            # 맨 앞에 classification token
out = encoder(emb(ids))                                    # (B, T, D)
cls_head, tag_head = nn.Linear(D, 3), nn.Linear(D, 5)
print(tuple(out.shape), tuple(cls_head(out[:, 0]).shape), tuple(tag_head(out).shape))
base = nn.TransformerEncoderLayer(768, 12, 3072)           # BERT-base 크기 block 하나
print(sum(p.numel() for p in base.parameters()) * 12)
```

```text
(2, 6, 16) (2, 3) (2, 6, 5)
85054464
```

encoder의 출력 `out`은 `(B, T, D)` = `(2, 6, 16)`이다. 위치 0의 vector `out[:, 0]`에 class(클래스) 3개짜리 linear layer를 씌우면 문장마다 logit 3개 `(2, 3)`이 나오고, `out` 전체에 tag 5개짜리 linear layer를 씌우면 token마다 logit 5개 `(2, 6, 5)`가 나온다. 앞의 것이 문장 classification, 뒤의 것이 token마다 label을 붙이는 task다. classification token은 vocabulary(어휘)의 다른 token과 같은 방식으로 embedding을 꺼내고 같은 block을 지난다. mask가 없으므로 위치 0의 출력도 문장의 모든 token을 본 vector가 된다. 문장 하나를 vector 하나로 나타내 검색에 쓰는 방법은 13.3장에서 본다.

**크기.** BERT 논문은 layer(Transformer block) 수를 $L$, hidden 크기를 $H$, self-attention head 수를 $A$로 적는다 [@Devlin2019]. 이 책의 $L$·`D`·$h$다. BERT-base는 $L = 12$, $H = 768$, $A = 12$이고 전체 parameter가 110M이다 [@Devlin2019]. BERT-large는 $L = 24$, $H = 1024$, $A = 16$이고 340M이다 [@Devlin2019]. feed-forward 크기는 모든 경우 $4H$다 [@Devlin2019]. BERT-base는 비교를 위해 OpenAI GPT와 같은 모델 크기로 골랐다 [@Devlin2019].

[5.6장 §6.1](05-06-transformer.md#61-block-하나의-parameter)의 식 $12D^2 + 13D$로 block만 세면 BERT-base는 block 하나가 7,087,872개, 12개가 85,054,464개다. 위 코드의 마지막 줄도 같은 수다. 논문의 110M의 약 77%이고, 나머지 약 25M은 block 밖의 parameter다. 그 대부분은 token embedding이다. BERT의 vocabulary는 30,000 token이라 [@Devlin2019] token embedding만 $30{,}000 \times 768 \approx 23$M이다. BERT-large는 block 24개가 302,309,376개로 340M의 약 89%다. 110M과 340M은 논문이 적은 반올림 값이라 이 비율도 어림이다.

**앞뒤를 보는 구조와 학습 목표.** 일반적인 조건부 language model(LM, 언어 모델)은 왼쪽→오른쪽이나 오른쪽→왼쪽으로만 학습할 수 있다 [@Devlin2019]. 양방향으로 조건을 주면 각 단어가 간접적으로 자기 자신을 「볼」 수 있기 때문이다 [@Devlin2019]. layer를 여러 개 쌓으면 첫 layer에서 위치 $t$의 token 정보가 이웃 위치의 출력에 섞이고, 다음 layer에서 위치 $t$가 그 이웃을 보며 자기 token을 되돌려 받는다. 다음 token을 맞히는 문제에서 정답 token이 입력에 보이면 베끼는 문제가 된다는 [5.5장 §5.1](05-05-attention.md#51-causal-mask)의 이야기와 같다. 그래서 BERT는 입력 token의 일부를 무작위로 가리고 가린 token을 맞히게 했고, 실험에서는 sequence마다 token의 15%를 가렸다 [@Devlin2019]. 이 학습 목표가 masked language modeling(마스크 언어 모델링)이고 [8.2장](../part08-pretraining/08-02-language-pretraining.md#3-masked-language-modeling)에서 본다. 구조가 mask 없는 encoder라서 학습 목표도 다음 token 맞히기가 아닌 다른 것을 골라야 했던 셈이다.

> **핵심** encoder-only는 mask 없는 block을 쌓아 위치마다 앞뒤 문맥을 모두 본 vector를 낸다. classification token의 vector로 문장을 분류하고, 위치마다의 vector로 token마다 label을 붙인다. 앞뒤를 모두 보면 다음 token 맞히기가 정답을 베끼는 문제가 되므로 BERT는 가린 token 맞히기를 썼다.

## 3. decoder-only: GPT형

### 3.1 causal self-attention만 쌓은 구조

[1.5장 §3.2](../part01-big-picture/01-05-landmark-models.md#32-gpt-decoder로-다음-token을-맞힌다)의 GPT는 language model로 다층 Transformer decoder를 쓴다 [@Radford2018]. 입력 문맥 token에 multi-head self-attention을 하고 position-wise feed-forward layer를 거쳐 target token에 대한 출력 probability distribution(확률 분포)을 낸다 [@Radford2018]. 그 probability distribution은 마지막 layer의 출력 $\mathbf{h}_n$과 token embedding matrix(행렬) $\mathbf{W}_e$로 계산한 $\mathrm{softmax}(\mathbf{h}_n\mathbf{W}_e^\top)$다 [@Radford2018]. 입력 embedding을 출력 쪽에 다시 쓰는 [5.4장 §6.2](05-04-embeddings-tokens.md#62-weight-tying)의 weight tying 꼴이다. GPT는 masked self-attention head를 쓰는 decoder-only Transformer이고 [@Radford2018], layer 수와 차원 같은 크기는 [5.6장 §2.3](05-06-transformer.md#23-크기와-activation-function)에서 보았다.

BERT 논문은 두 구조를 이렇게 대비한다. BERT의 Transformer는 양방향 self-attention을 쓰고, GPT의 Transformer는 각 token이 왼쪽 문맥만 볼 수 있는 제한된 self-attention을 쓴다 [@Devlin2019]. GPT의 「decoder」는 원 논문의 decoder에서 cross-attention을 뺀 것이다. 볼 encoder 출력이 없으니 block은 causal mask를 건 self-attention과 FFN뿐이고, 모양은 5.6장의 block에 causal mask를 건 것과 같다. T5 논문도 encoder 없는 Transformer decoder를 다음 step 예측만으로 학습한 language model로 쓸 수 있다고 쓴다 [@Raffel2020].

**출력.** 위치마다 그 위치까지의 token만 보고 다음 token의 logit을 낸다. §1.3에서 본 대로 위치 $t$의 출력은 위치 0~$t$의 입력으로만 정해지므로, 위치 $t$의 출력으로 위치 $t + 1$의 token을 맞히게 해도 정답을 베낄 수 없다. 그래서 길이 $T$인 열 하나로 다음 token 맞히기 $T$개를 한 번에 계산한다([5.5장 §5.1](05-05-attention.md#51-causal-mask)). 이 학습 목표가 next-token prediction(다음 토큰 예측)이고 [8.2장](../part08-pretraining/08-02-language-pretraining.md)에서 본다. 학습한 모델로 token을 하나씩 이어 만드는 과정과 그때 앞 계산을 다시 쓰는 KV cache는 [7.2장 §2](../part07-language-models/07-02-llm-generation.md#2-한-token씩-이어-쓰기)와 [§4](../part07-language-models/07-02-llm-generation.md#4-kv-cache)에서 본다.

**GPT-2와 GPT-3.** GPT-2는 GPT의 세부를 대체로 따르되 몇 가지를 고쳤다 [@Radford2019]. layer normalization을 각 sub-block의 입력으로 옮기고, 마지막 self-attention block 뒤에 layer normalization을 하나 더했다 [@Radford2019]. [5.6장 §4.1](05-06-transformer.md#41-layernorm의-두-자리)의 pre-norm과 마지막 LayerNorm이다. vocabulary는 50,257개로, context 크기(모델이 한 번에 받는 token 수)는 512에서 1024 token으로 늘렸다 [@Radford2019]. 보고서의 표 2는 parameter 117M·345M·762M·1542M, layer 12·24·36·48, $d_{\text{model}}$ 768·1024·1280·1600인 네 크기를 적는다 [@Radford2019]. GPT-3는 일부 layer의 attention 패턴만 빼면 GPT-2와 같은 모델·구조를 쓴다 [@Brown2020].

### 3.2 실물 decoder-only: SmolLM2

[2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)에서 SmolLM2-135M을 `from_pretrained`로 불러 `LlamaForCausalLM`과 `(B, T, V)` logits를 보았고, [5.6장 §6.2](05-06-transformer.md#62-smollm2의-layer-하나)에서 그 layer 하나가 pre-norm block이라는 것을 보았다. model card(모델 카드)는 구조를 Transformer decoder로 적는다 [@HuggingFace2025]. layer 안의 tensor(텐서) 9개 가운데 cross-attention에 해당하는 것은 없다. 이 모델로 causal 성질을 확인한다.

[2.6장 §5.1](../part02-math-and-tools/02-06-dev-environment.md#51-transformers-설정에서-구조를-파일에서-weight를)에서 본 대로 data type(dtype, 데이터 타입)을 주지 않으면 `from_pretrained`는 `config.json`의 dtype으로 불러오고, 이 모델의 `config.json`에는 `torch_dtype`이 bfloat16으로 적혀 있다 [@HuggingFace2025]. 이때 쓰이는 `dtype` 기본값은 `"auto"`이고, `config.json`에 dtype 항목이 없으면 checkpoint(체크포인트)에서 처음 나오는 floating-point weight의 dtype을 쓴다 [@HuggingFace2026n]. 2.6장에서 받은 파일을 쓰고, 캐시에 없으면 약 270MB를 받는다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
print(AutoModelForCausalLM.from_pretrained(REPO, revision=REV).dtype)   # dtype을 주지 않으면
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
print(model.dtype)
a = tok(["The cat sat on the mat"], return_tensors="pt")["input_ids"]   # (B, T)
b = a.clone()
b[0, -1] = tok(" dog")["input_ids"][0]                     # 마지막 token만 바꾼다
with torch.no_grad():
    la, lb = model(a).logits, model(b).logits              # (B, T, V)
print(a.tolist(), b.tolist(), tuple(la.shape))
print([round(d, 3) for d in (la - lb).abs().amax(dim=(0, 2)).tolist()])   # 위치별 최대 차이
```

```text
torch.bfloat16
torch.float32
[[504, 2644, 2643, 335, 260, 1171]] [[504, 2644, 2643, 335, 260, 2767]] (1, 6, 49152)
[0.0, 0.0, 0.0, 0.0, 0.0, 11.335]
```

dtype을 주지 않으면 `config.json`대로 `torch.bfloat16`, `dtype=torch.float32`를 주면 `torch.float32`다. 이 장의 다른 코드와 같은 float32로 비교하려고 뒤의 모델을 썼다. 「The cat sat on the mat」는 token 6개이고, 마지막 token 「 mat」(1171)만 「 dog」(2767)로 바꿨다. logits는 `(1, 6, 49152)`, 곧 위치마다 vocabulary 49,152개의 logit이다. 위치별 최대 차이는 앞 다섯 위치가 정확히 0.0이고 마지막 위치만 11.335다.

30개 layer를 지나는데도 앞 위치가 정확히 같은 까닭은 layer마다 같은 성질이 이어지기 때문이다. attention은 causal mask 때문에 위치 $t$의 출력에 위치 $t$보다 뒤의 값을 0의 weight로만 섞고, FFN과 normalization(정규화)은 위치마다 따로 계산한다. 그래서 첫 layer에서 위치 0~4의 출력이 같으면 다음 layer의 입력도 위치 0~4가 같고, 이것이 마지막 layer까지 간다. 「마지막 token만 바꾸면 앞 위치의 logits가 그대로」는 decoder-only라면 layer가 몇 개든 성립한다. §1.3에서 본 대로 mask 없는 block이었다면 마지막 token 하나에 모든 위치가 달라진다.

### 3.3 입력과 출력을 한 열에

decoder-only에는 입력을 따로 읽을 encoder가 없다. 번역처럼 입력과 출력이 따로 있는 task는 둘을 한 열로 이어 붙여 다룬다. GPT는 문장 쌍처럼 구조가 있는 입력을 pre-trained model(사전학습 모델)이 처리할 수 있게 순서 있는 sequence 하나로 바꿔 넣었다 [@Radford2018]. GPT-2 보고서는 언어로 task·입력·출력을 모두 기호의 sequence로 쓸 수 있어서, 번역 학습 예를 (translate to french, english text, french text) 같은 sequence로 쓸 수 있다고 한다 [@Radford2019]. T5 논문의 예도 같다. language model도 입력과 target을 이어 붙이면 text-to-text task에 쓸 수 있다 [@Raffel2020]. text-to-text는 모든 task를 글을 받아 새 글을 내는 꼴로 다루는 T5의 틀이다 [@Raffel2020]. 「translate English to German: That is good. target: Das ist gut.」로 다음 step 예측을 학습하고, 「… target:」까지를 준 뒤 나머지를 만들게 한다 [@Raffel2020].

이 방식에서 자주 드는 단점은 causal mask 때문에 입력 $i$번째의 표현이 $i$번째까지에만 기대어, 입력 부분의 표현이 불필요하게 제한된다는 것이다 [@Raffel2020]. §1.3의 causal mask에서 위치 1의 출력이 위치 2~5의 입력을 보지 못한 것과 같다. T5 논문의 prefix LM은 입력 부분을 예측 전에 주어지는 문맥으로 두고, target 부분을 맞히는 데에만 causal mask를 쓴다 [@Raffel2020]. 입력 부분에서는 다음 token을 맞히게 하지 않으므로 그 안에서는 앞뒤를 다 봐도 베낄 정답이 없다. 그래서 prefix LM은 sequence의 prefix 부분에만 causal mask 대신 fully-visible mask를 쓴다 [@Raffel2020]. 이렇게 두 mask를 합친 것이 §1.3의 prefix mask다. T5 논문은 prefix LM이 encoder와 decoder가 parameter를 공유하고 encoder-decoder attention을 입력·target 전체에 대한 attention으로 바꾼 encoder-decoder와 비슷하다고 쓴다 [@Raffel2020]. block 하나와 mask 하나로 encoder-decoder에 가까운 일을 하는 셈이다.

> **핵심** decoder-only는 causal self-attention과 FFN만 쌓아 위치마다 다음 token의 logit을 낸다. 위치 $t$의 출력은 위치 0~$t$로만 정해져서, SmolLM2에서 마지막 token만 바꾸면 앞 위치의 logits 최대 차이가 정확히 0.0이었다. 입력이 따로 있는 task는 입력과 출력을 한 열에 이어 붙이고, 입력 부분만 서로 보게 하는 것이 prefix mask다.

## 4. encoder-decoder: T5형

### 4.1 encoder가 한 번 읽고 decoder가 보며 만든다

encoder-decoder에서는 encoder가 입력 전체를 mask 없이 한 번 읽어 위치마다의 vector 열을 만든다. decoder는 block마다 causal self-attention으로 앞서 만든 출력을 보고, cross-attention으로 encoder 출력 전체를 본 뒤 FFN을 거친다. T5의 decoder도 각 self-attention layer 뒤에 encoder 출력을 보는 표준 attention을 두고, decoder의 self-attention은 과거 출력만 보는 causal self-attention이다 [@Raffel2020]. 마지막 decoder block의 출력은 softmax 출력을 내는 dense layer로 들어가고, 그 weight는 입력 embedding matrix와 공유된다 [@Raffel2020].

```mermaid
flowchart TD
  X["입력 token 열 (길이 T_enc)"] --> E["encoder: mask 없는 block × L"]
  E --> M["encoder 출력 (B, T_enc, D)"]
  Y["앞서 만든 출력 token (길이 T_dec)"] --> S["decoder block: causal self-attention"]
  S --> C["cross-attention<br/>query는 decoder, key·value는 encoder 출력"]
  M --> C
  C --> F["FFN"]
  F --> P["출력 linear layer (D → V)"]
  P --> O["위치마다 다음 token logit (B, T_dec, V)"]
```

그림: encoder 출력은 한 번만 계산하고 decoder의 모든 block이 cross-attention으로 같은 값을 본다. decoder block을 $L$개 쌓은 것을 하나로 줄여 그렸다.

PyTorch의 `nn.TransformerDecoderLayer`가 이 decoder block이다. encoder block과 decoder block을 하나씩 두고, shape와 어느 입력이 어느 출력을 바꾸는지 본다. decoder의 self-attention에는 §1.3과 같은 causal mask를 준다.

```python
import torch
from torch import nn

torch.manual_seed(0)
D, T_enc, T_dec = 16, 7, 4
enc = nn.TransformerEncoderLayer(D, 4, 64, dropout=0.0, batch_first=True)
dec = nn.TransformerDecoderLayer(D, 4, 64, dropout=0.0, batch_first=True)
print([name for name, _ in dec.named_children()][:4])
causal = torch.triu(torch.ones(T_dec, T_dec, dtype=torch.bool), diagonal=1)   # True = 막는다
src, tgt = torch.randn(1, T_enc, D), torch.randn(1, T_dec, D)
run = lambda s, t: dec(t, enc(s), tgt_mask=causal)        # encoder 출력이 decoder의 memory
_, w = dec.multihead_attn(tgt, enc(src), enc(src))         # shape만 본다. block 안에서는 self-attention을 지난 값이 query
print(tuple(run(src, tgt).shape), tuple(w.shape))
src2, tgt2 = src.clone(), tgt.clone()
src2[0, -1], tgt2[0, -1] = torch.randn(D), torch.randn(D)  # 각각 마지막 위치만 바꾼다
for name, s, t in (("입력 마지막", src2, tgt), ("decoder 마지막", src, tgt2)):
    diff = (run(src, tgt) - run(s, t)).abs().amax(dim=-1)[0]
    print(name, [round(d, 3) for d in diff.tolist()])
```

```text
['self_attn', 'multihead_attn', 'linear1', 'dropout']
(1, 4, 16) (1, 4, 7)
입력 마지막 [0.072, 0.171, 0.054, 0.116]
decoder 마지막 [0.0, 0.0, 0.0, 2.524]
```

첫 줄은 decoder block의 자식 module 가운데 앞 넷이다. 5.6장의 encoder block에 있던 `self_attn` 다음에 `multihead_attn`이 하나 더 있다. 이것이 셋째 sublayer인 cross-attention이다. decoder의 출력은 decoder 쪽 길이를 따라 `(1, 4, 16)`이고, cross-attention weight는 `(B, T_dec, T_enc)` = `(1, 4, 7)`이다. 이 module은 기본으로 head에 걸쳐 평균한 weight를 돌려주므로 [@PyTorch2026p] head 축이 없다([5.5장 §4](05-05-attention.md#4-self-attention과-cross-attention)). [5.5장 §4](05-05-attention.md#4-self-attention과-cross-attention)에서 본 대로 출력 길이는 query 쪽을, weight의 마지막 축은 key·value 쪽 길이를 따른다.

아래 두 줄이 볼 수 있는 범위다. encoder 입력의 마지막 위치를 바꾸면 decoder의 4개 위치가 모두 달라진다. decoder의 모든 위치가 cross-attention으로 입력의 모든 위치를 보기 때문이다. decoder 입력의 마지막 위치를 바꾸면 decoder 위치 3만 달라지고 위치 0~2는 정확히 0.0이다. decoder 쪽은 causal이다. seed 0~4에서도 다섯 번 모두 같은 패턴이었다. 정리하면 decoder의 위치 $t$는 입력 전체와 decoder 위치 0~$t$를 본다. 이 장 코드의 출력은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개에서 냈고, 새 프로세스로 두 번 돌려 같았다.

### 4.2 RNN seq2seq와 같은 틀

이 구조는 [5.3장 §3](05-03-rnn.md#3-입력과-출력의-모양)의 recurrent neural network(RNN, 순환 신경망) seq2seq와 같은 틀이다.

다른 것은 decoder가 입력을 무엇으로 받느냐다. RNN seq2seq의 decoder는 입력 전체를 담은 vector 하나를 받고, [5.3장 §6](05-03-rnn.md#6-rnn의-한계)에서 본 대로 그 고정 크기가 한계였다. Transformer의 decoder는 cross-attention으로 encoder가 낸 위치마다의 vector를 모두 보고, 출력 위치마다 어느 입력 위치를 볼지 attention weight로 정한다. [5.5장 §1](05-05-attention.md#1-필요한-위치를-골라-보기)에서 본 attention의 출발점이 이것이다.

### 4.3 T5와 Whisper

**T5.** T5의 기본 모델은 표준 encoder-decoder Transformer이고, 저자들은 이 구조가 생성 task와 classification task 모두에서 좋은 결과를 냈다고 쓴다 [@Raffel2020]. base 모델은 encoder와 decoder가 각각 BERT-base 크기의 stack으로, 둘 다 block 12개다 [@Raffel2020]. $d_{\text{model}} = 768$, $d_{\text{ff}} = 3072$, head 12개, head 차원 64다 [@Raffel2020]. parameter는 약 220M으로, stack이 둘이라 BERT-base의 대략 두 배다 [@Raffel2020]. 그 밖에 Small(약 60M), Large(약 770M), 3B, 11B 크기도 학습했다 [@Raffel2020].

**parameter와 계산.** T5 논문은 block을 $L$개씩 둔 encoder-decoder가 block $2L$개인 language model과 parameter 수는 거의 같지만, 계산 비용은 block $L$개인 language model과 거의 같다고 어림한다 [@Raffel2020]. encoder는 입력에만, decoder는 출력에만 적용되기 때문이다 [@Raffel2020]. 비교하는 language model은 §3.3처럼 입력과 출력을 한 열로 이어 넣는다. block 하나가 위치 하나를 처리하는 일을 한 단위로 세어 본다. $L = 12$, 입력과 출력이 각각 512 token이면 다음과 같다.

| 구조 | block 수(parameter) | 처리하는 (block, 위치) 쌍 |
|---|---|---|
| encoder-decoder, $L + L$ | 24 | $12 \times 512 + 12 \times 512 = 12{,}288$ |
| decoder-only, $2L$ | 24 | $24 \times 1024 = 24{,}576$ |
| decoder-only, $L$ | 12 | $12 \times 1024 = 12{,}288$ |

같은 block 24개라도 encoder-decoder는 위치마다 block 12개만 지나므로 처리하는 쌍이 decoder-only의 절반이다. 이 셈은 cross-attention의 parameter와 attention 계산이 길이에 따라 늘어나는 몫([5.5장 §7](05-05-attention.md#7-길이에-따른-계산량과-메모리))을 넣지 않은 어림이다. denoising(잡음 제거) 목표는 입력 token 일부를 지우거나 망가뜨리고 원래 token을 맞히게 하는 학습 목표이고, §2의 masked language modeling도 이 종류다 [@Raffel2020]. 자세한 것은 [8.2장](../part08-pretraining/08-02-language-pretraining.md)에서 본다. T5 논문의 구조 비교에서는 이 목표로 학습한 encoder-decoder가 모든 task에서 가장 좋았다 [@Raffel2020]. 다만 BERT-base 크기의 stack, 그 논문의 pre-training(사전학습) 데이터와 목표, 그 논문이 고른 평가 task라는 조건의 결과라 구조의 일반적인 우열로 읽지 않는다.

**Whisper.** Whisper는 연구 결과가 모델 구조를 고친 효과와 뒤섞이지 않도록 기성 구조를 쓰기로 하고, 규모를 키워도 안정적이라고 검증된 encoder-decoder Transformer를 골랐다 [@Radford2023]. 음성 인식·음성 번역·언어 식별 같은 여러 task를 모두 decoder가 예측할 token sequence로 함께 나타낸다 [@Radford2023]. encoder와 decoder는 폭과 block 수가 같다 [@Radford2023]. 입력이 글이 아닌 음성이라도 encoder가 위치마다의 vector 열을 만들면 decoder 쪽은 같은 틀로 글의 token을 만든다. 모델 계열은 39M에서 1550M parameter까지다 [@Radford2023]. 음성을 vector 열로 바꾸는 앞단과 학습은 11.7장에서 본다. encoder-decoder는 object detection(객체 검출) 모델 DETR([6.10장 §3.1](../part06-computer-vision/06-10-detection-detr.md#31-세-부품))에서도 다시 나온다.

> **핵심** encoder-decoder는 encoder가 입력 전체를 한 번 읽고, decoder가 causal self-attention으로 앞서 만든 출력을, cross-attention으로 입력 전체를 본다. RNN seq2seq와 틀은 같고, decoder가 vector 하나가 아니라 입력의 모든 위치를 본다는 것이 다르다. block $L + L$개의 encoder-decoder는 parameter가 decoder-only $2L$개와 비슷하고 계산은 $L$개와 비슷하다.

## 5. 구조와 쓰임 비교

§2~§4를 한 표로 모은다. 학습 목표는 [8.2장](../part08-pretraining/08-02-language-pretraining.md), 학습한 모델로 출력을 만드는 inference(추론)는 [7.2장 §2](../part07-language-models/07-02-llm-generation.md#2-한-token씩-이어-쓰기), 대표 모델의 자리는 [1.5장 §5](../part01-big-picture/01-05-landmark-models.md#5-여덟-모델을-한-지도에)에서 본다.

| | encoder-only (BERT형) | decoder-only (GPT형) | encoder-decoder (T5형) |
|---|---|---|---|
| block | mask 없는 self-attention + FFN | causal self-attention + FFN | encoder는 mask 없음, decoder는 causal self-attention + cross-attention + FFN |
| 위치 $t$가 보는 곳 | 모든 위치 | 위치 0~$t$ | encoder는 모든 입력 위치, decoder는 입력 전체와 decoder 위치 0~$t$ |
| 출력 | 위치마다 앞뒤를 본 vector | 위치마다 다음 token logit | decoder 위치마다 다음 token logit |
| 대표 쓰임 | 문장 classification, token마다 label 붙이기 | 글 이어 쓰기, 입력과 출력을 이어 붙인 task | 번역, 음성 인식처럼 입력과 출력이 따로 있는 task |
| 학습 목표의 예([8.2장](../part08-pretraining/08-02-language-pretraining.md)) | 가린 token 맞히기(masked language modeling) | next-token prediction | decoder 쪽에서 출력 token 맞히기(T5는 span corruption, denoising 목표의 하나) |
| inference([7.2장 §2](../part07-language-models/07-02-llm-generation.md#2-한-token씩-이어-쓰기)) | 입력을 한 번 계산한다 | token을 하나씩 이어 만든다 | encoder는 한 번, decoder가 token을 하나씩 이어 만든다 |
| 대표 모델 | BERT | GPT, SmolLM2 | 원래 Transformer, T5, Whisper |

Zhao 등은 large language model(LLM, 대규모 언어 모델) 서베이에서 주류 구조를 대략 encoder-decoder, causal decoder, prefix decoder 셋으로 나눈다 [@Zhao2023]. causal decoder는 단방향 attention mask로 각 token이 과거 token과 자기 자신만 보게 하고, GPT 계열이 이 구조다 [@Zhao2023]. prefix decoder는 prefix token에는 양방향 attention을, 생성하는 token에는 단방향 attention만 하도록 mask를 바꾸고, 입력을 읽는 쪽과 출력을 만드는 쪽이 같은 parameter를 공유한다 [@Zhao2023]. §3.3의 prefix LM과 같은 mask다. 같은 서베이의 arXiv v19(2026년 3월 버전)는 encoder-decoder로 만든 LLM은 소수라고 쓰고 [@Zhao2023], 대부분의 LLM이 causal decoder 구조로 개발되지만 다른 구조보다 나은 까닭에 대한 이론적 분석은 아직 없다고 쓴다 [@Zhao2023].

> **표준과 관례** BERT형·GPT형·T5형은 그 구조의 대표 모델 이름으로 부르는 관례이고, 정해진 이름이 아니다. Zhao 등은 encoder-decoder·causal decoder·prefix decoder로 나누고, causal decoder와 prefix decoder를 둘 다 decoder-only 구조로 묶는다 [@Zhao2023]. 문헌에서 따로 밝히지 않고 decoder-only라 하면 주로 causal decoder를 가리킨다 [@Zhao2023]. T5 논문은 같은 mask를 fully-visible·causal·prefix가 있는 causal mask로 부르고 prefix decoder에 해당하는 모델을 prefix LM이라 부른다 [@Raffel2020]. BERT 논문은 문헌에서 양방향 Transformer를 흔히 「Transformer encoder」, 왼쪽 문맥만 쓰는 버전을 글을 만드는 데 쓸 수 있어 「Transformer decoder」라 부른다고 적는다 [@Devlin2019]. 곧 decoder-only의 「decoder」는 cross-attention이 있다는 뜻이 아니라 왼쪽 문맥만 본다는 뜻으로 붙은 이름이다. 이 책은 encoder-only·decoder-only·encoder-decoder로 쓴다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| Transformer의 encoder·decoder와 autoencoder | autoencoder(오토인코더)는 입력을 작게 압축하는 encoder와 그것에서 입력을 되살리는 decoder를 함께 학습한 모델이다(11.4장). Transformer의 encoder는 입력을 같은 길이의 vector 열로 바꾸고, decoder는 그것을 보며 다른 sequence를 만든다. 압축과 복원이 목표가 아니다 |
| 1.5장의 image encoder와 Transformer encoder | [1.5장 §4.1](../part01-big-picture/01-05-landmark-models.md#41-clip-이미지와-글을-같은-공간에-놓는다)의 CLIP image encoder는 「입력을 숫자 배열로 바꾸는 부분」이라는 넓은 뜻의 encoder이고 convolutional neural network(CNN, 합성곱 신경망)일 수도 있다. 이 장의 encoder는 mask 없는 Transformer block을 쌓은 것이다 |
| decoder-only와 autoregressive | decoder-only는 구조의 이름이고, autoregressive는 앞서 만든 출력을 받아 하나씩 이어 만드는 방식의 이름이다([1.2장 §2.4](../part01-big-picture/01-02-naming-axes.md#24-방식-출력을-어떤-방법으로-만들어-내나)). encoder-decoder인 T5와 Whisper의 decoder도 출력을 autoregressive하게 만든다 |
| decoder-only의 decoder와 원 논문의 decoder | 원 논문의 decoder block에는 encoder 출력을 보는 cross-attention이 있다. decoder-only에는 encoder가 없어 cross-attention도 없고, causal self-attention과 FFN뿐이다 |
| encoder-only로 글을 이어 쓸 수 있나 | BERT는 다음 token의 probability distribution을 내도록 학습하지 않았다. 또 mask가 없어 뒤에 token이 붙으면 앞 위치의 출력도 모두 바뀐다(§1.3). 글을 이어 쓰는 데 쓰는 것은 왼쪽 문맥만 보는 decoder 쪽이다 |
| causal mask와 prefix mask | causal mask는 모든 위치가 자기와 앞 위치만 본다. prefix mask는 prefix 안의 위치끼리는 서로 모두 보고, prefix 뒤의 위치만 causal이다 |

## 정리

- 원래 Transformer는 encoder-decoder다. encoder는 mask 없는 self-attention과 FFN의 block을, decoder는 causal self-attention·cross-attention·FFN의 block을 6개씩 쌓았다. encoder만 남긴 것이 encoder-only, decoder만 남긴 것이 decoder-only이고, decoder-only에는 cross-attention이 없다.
- 구조를 가르는 주요 요소는 mask다. 같은 block에 mask만 바꿔 넣으면, mask가 없을 때는 한 위치의 입력이 모든 출력을 바꾸고, causal mask에서는 그 위치와 뒤 위치만 바꿨다. prefix mask는 prefix 안만 서로 보게 한다.
- encoder-only(BERT형)는 위치마다 앞뒤를 본 vector를 내고, classification token의 vector로 문장을 분류하고 위치마다의 vector로 token에 label을 붙인다. BERT-base는 $L = 12$, $H = 768$, $A = 12$, 약 110M이다. block만 세면 85,054,464개다. 앞뒤를 다 보므로 가린 token 맞히기로 학습했다.
- decoder-only(GPT형)는 위치마다 그 위치까지만 보고 다음 token의 logit을 낸다. SmolLM2-135M에서 마지막 token만 바꾸면 앞 다섯 위치의 logits 최대 차이가 정확히 0.0이었다.
- decoder-only로 입력이 따로 있는 task를 하려면 입력과 출력을 한 열로 이어 붙인다. 입력 부분에만 fully-visible mask를 쓰는 prefix LM은 parameter를 공유한 encoder-decoder와 비슷하다.
- encoder-decoder(T5형)는 encoder가 입력을 한 번 읽고 decoder가 cross-attention으로 입력 전체를 본다. decoder의 위치 $t$는 입력 전체와 decoder 위치 0~$t$를 보았다. RNN seq2seq와 같은 틀에서 고정 크기 vector 대신 입력의 모든 위치를 본다. T5 base는 block 12 + 12개, 약 220M이고, block $L + L$개는 parameter가 decoder-only $2L$개와 비슷하며 계산은 $L$개와 비슷하다.

## 확인 문제

1. 영화 감상평 한 문장을 긍정·부정으로 분류하려 한다. 세 구조 가운데 무엇이 가장 바로 맞고, 출력의 어느 vector를 쓰나?
2. decoder-only 모델에 길이 6인 token 열을 넣는다. 위치 번호를 0부터 셀 때 위치 2의 출력은 어느 위치의 입력에 기대나? 위치 5의 token을 바꾸면 위치 2의 logits는 어떻게 되나?
3. 영어 문장을 독일어로 번역하는 데 decoder-only language model을 쓰려면 입력을 어떻게 만들고 무엇을 생성하게 하나? 이때 causal mask가 입력 부분에 주는 제약과 그것을 푸는 mask는 무엇인가?
4. encoder-decoder의 cross-attention에서 query와 key·value는 각각 어디서 오나? 입력이 7 token이고 decoder 쪽이 4 token이면 cross-attention weight의 shape는?
5. block을 12개씩 둔 encoder-decoder와 block 24개인 decoder-only가 있다. 입력과 출력이 각각 512 token일 때 parameter와 처리하는 (block, 위치) 쌍의 수를 비교하라. cross-attention과 attention의 길이 의존 몫은 무시한다.

<details>
<summary>답</summary>

1. encoder-only다. 문장 전체를 앞뒤로 모두 본 vector가 필요하고 새 글을 만들 필요가 없다. BERT처럼 맨 앞에 classification token을 두고, 그 위치의 마지막 layer 출력에 class 2개짜리 linear layer를 씌우고, label이 붙은 감상평으로 fine-tuning한다(§2). mask가 없어 위치 0의 vector도 문장의 모든 token을 본다.
2. 위치 0, 1, 2의 입력에만 기댄다. causal mask가 위치 $i$에게 0~$i$만 보게 하기 때문이다. 위치 5의 token을 바꿔도 위치 2의 logits는 정확히 같다. SmolLM2에서 마지막 token만 바꿨을 때 앞 다섯 위치의 최대 차이가 0.0이었다(§3.2).
3. 입력과 출력을 한 열로 이어 붙인다. 예: 「translate English to German: That is good. target: Das ist gut.」로 다음 token 맞히기를 학습하고, 「… target:」까지를 넣은 뒤 나머지를 만들게 한다(§3.3). causal mask 때문에 입력 부분의 위치도 자기보다 뒤의 입력을 보지 못해 입력의 표현이 제한된다. 입력 부분에서는 다음 token을 맞히게 하지 않고 target만 맞히게 하면, 그 부분에만 fully-visible mask를 쓰는 prefix mask로 이 제약을 풀 수 있다. 이 구조가 prefix LM이다.
4. query는 decoder 쪽(같은 decoder block에서 causal self-attention sublayer를 지난 출력)에서, key와 value는 encoder의 출력에서 온다. weight는 `(B, T_dec, T_enc)` = `(B, 4, 7)`이고 출력은 decoder 쪽 길이를 따라 `(B, 4, D)`다(§4.1).
5. 둘 다 block이 24개라 parameter가 거의 같다. 처리하는 쌍의 수는 다르다.

    $$12 \times 512 + 12 \times 512 = 12{,}288$$

    $$24 \times (512 + 512) = 24{,}576$$

    위가 encoder-decoder, 아래가 decoder-only다. encoder-decoder는 입력 위치를 encoder block 12개, 출력 위치를 decoder block 12개만 지나므로 decoder-only 24개의 절반이고, block 12개인 decoder-only와 같다. T5 논문의 어림과 같은 결론이다(§4.3).

</details>

## 더 읽을거리

- [@Vaswani2017] §3·§3.1·§3.2.3. encoder와 decoder의 구성, attention을 쓰는 세 가지 방식, decoder의 masking이 있다
- [@Devlin2019] §3. 양방향 Transformer encoder인 BERT의 크기, classification token, 가린 token 맞히기를 고른 까닭이 있다
- [@Radford2018] §3.1·§4.1. GPT의 decoder 구조, 출력 probability distribution의 식, 구조가 있는 입력을 sequence 하나로 바꾸는 법이 있다
- [@Radford2019] §2·§2.3. GPT-2가 GPT에서 바꾼 점과 네 크기, task를 기호 sequence로 쓰는 생각이 있다
- [@Raffel2020] §3.2. 세 mask, encoder-decoder·language model·prefix LM의 비교, parameter와 계산의 어림이 있다
- [@Zhao2023] §4.2. LLM의 구조를 encoder-decoder·causal decoder·prefix decoder로 나눈 서베이다
- [@Radford2023] §2.2. 음성 인식에 encoder-decoder Transformer를 고른 까닭과 구성이 있다
- [@HuggingFace2026n] `PreTrainedModel.from_pretrained`의 `dtype` 인자와 `"auto"`의 동작이 있다
