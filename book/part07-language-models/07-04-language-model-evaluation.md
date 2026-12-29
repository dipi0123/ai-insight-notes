# 7.4 language model의 평가

> **수준** L3 · **선수** [2.4 information theory: entropy와 cross-entropy](../part02-math-and-tools/02-04-information-theory.md), [3.6 평가 설계의 기본](../part03-ml-basics/03-06-evaluation-design.md), [7.3 decoding: 다음 token을 고르는 방법](07-03-decoding.md) · **이 장의 질문** perplexity는 무엇을 재나? BLEU·ROUGE, 벤치마크 정답률, 사람 평가, LLM 평가는 각각 언제 쓰나?

## 한눈에

- language model(언어 모델)의 평가는 무엇과 비교하느냐로 네 종류로 나뉜다. 정답 글에 모델이 준 확률(perplexity), 참조 글과의 단어 겹침(BLEU·ROUGE), benchmark(벤치마크) 문항의 정답률, 사람이나 다른 모델의 판단(human evaluation(사람 평가), LLM-as-a-judge)이다. 앞의 셋은 정답이나 참조가 있어야 하고, 넷째는 정답이 하나로 정해지지 않은 답에 쓴다.
- perplexity는 token(토큰)마다 정답 token에 준 확률의 −log를 평균해 exp한 값, 곧 cross-entropy(교차 엔트로피)의 exp다. 모든 token에 $1/K$를 주는 모델은 정확히 $K$라 「평균 선택지 수」로 읽는다. 정답 distribution(분포)을 아는 8기호 Markov chain(마르코프 연쇄)에서 참 모델의 perplexity는 seed(시드) 5~9 모두 원천의 entropy(엔트로피)로 구한 exp(entropy rate)와 0.8% 안에서 맞았고, 참 모델 < bigram < unigram 순서가 다섯 seed 모두 성립했다.
- 같은 모델의 perplexity도 평가 규칙에 따라 다르다. 이 책 5부 원고 corpus(말뭉치) 379,698 token에서 SmolLM2-135M은 window 256에서 6.543, window 1,024에서 5.147, window 1,024 stride 256에서 4.572였다. window 1,024 stride 256에서 token당 perplexity는 한국어 token 3.260, 영어 token 37.245로 열 배 넘게 달랐지만, bits per byte(BPB)로는 1.415와 1.199였다. tokenizer(토크나이저)·단위·window가 다른 perplexity는 나란히 놓지 않는다.
- BLEU는 참조 글과 겹친 n-gram의 precision(정밀도)을 corpus 전체에서 모아 기하 평균하고 짧은 출력에 penalty를 준다. ROUGE는 참조 쪽에서 센 recall(재현율)이다. 둘 다 뜻이 같은 다른 표현을 알아보지 못하고, 단어로 나누는 규칙과 참조 수가 바뀌면 같은 출력의 점수가 바뀐다.
- 객관식 정답률은 채점 규칙에 달려 있다. 정답 길이를 일부러 섞어 쓴 30문항에서 log 확률 합으로 고르면 0.633, token 수로 나누면 0.733, 글자 수로 나누면 0.667이었다. 합은 정답이 가장 짧은 10문항을 모두, 가장 긴 10문항을 하나만 맞혔다. 규칙 쌍의 정답률 차이는 paired bootstrap(부트스트랩) 95% 구간이 모두 0을 포함해, 30문항으로는 어느 규칙이 더 맞히는지 말할 수 없었다. human evaluation과 large language model(LLM, 대규모 언어 모델) 평가는 기준·판단자·순서를 함께 밝혀야 읽힌다.

## 1. 무엇을 재나: 네 종류

### 1.1 다섯 부품을 대입하면

[3.6장 §1](../part03-ml-basics/03-06-evaluation-design.md#1-평가를-이루는-다섯-부품)은 평가를 데이터·기준 label(라벨)·metric(평가 지표)·비교 대상·불확실성의 다섯 부품으로 나눴다. language model에 대입하면 둘째 부품이 가장 크게 달라진다. classification(분류)의 기준 label은 예제마다 하나다. 글을 만드는 모델의 답은 하나로 정해지지 않는다. 「프랑스의 수도는」 뒤에 올 글은 「파리다」도 「파리이고, 인구는…」도 될 수 있다. 그래서 무엇을 기준으로 삼느냐에 따라 평가 방법이 갈린다.

### 1.2 네 종류

| 종류 | 필요한 것 | 재는 것 | 쓰는 곳 | 약점 |
|---|---|---|---|---|
| 정답 글에 준 확률(perplexity, §2·§3) | 평가 글, 모델이 낸 확률 | 모델이 그 글을 얼마나 그럴듯하게 보나 | pre-training(사전학습) 중 비교, 같은 tokenizer의 모델 비교, 학습 진행 확인 | 확률을 내는 모델만 잴 수 있다. tokenizer·window가 다르면 비교할 수 없다. 낮다고 생성한 글이 좋다는 뜻은 아니다 |
| 참조 글과의 겹침(BLEU·ROUGE, §4) | 사람이 쓴 참조 글 | 출력과 참조의 n-gram·부분열이 얼마나 겹치나 | 번역·요약처럼 답의 폭이 좁은 생성 | 뜻이 같은 다른 표현을 놓친다. 단어 나누는 규칙과 참조 수에 따라 값이 바뀐다 |
| 문항 정답률(benchmark, §5) | 정답이 정해진 문항 | 정답을 고르거나 그대로 만들어 내나 | 지식·reasoning(추론) 능력 비교, 모델 고르기 | 채점 규칙과 prompt(프롬프트) 형식에 따라 값이 바뀐다. 문항이 학습 데이터에 섞일 수 있다 |
| 사람이나 모델의 판단(human evaluation, LLM-as-a-judge, §6) | 판단 기준, 판단자 | 답이 기준에 비추어 얼마나 좋은가 | 정답이 하나로 정해지지 않은 대화·글쓰기 | 비용이 크다(사람). 판단자의 bias(편향)가 섞인다(모델) |

이 표가 「각각 언제 쓰나」의 답이다. 위로 갈수록 정답 쪽 정보가 많이 필요하고 계산이 기계적이다. 아래로 갈수록 정답이 열려 있는 답을 다룰 수 있지만 판단자의 성질이 점수에 들어온다. 참조 없이 생성한 글만으로 재는 반복·다양성 같은 통계는 [7.3장 §6](07-03-decoding.md#6-측정-방법마다-반복과-다양성)에서 보았다.

> **핵심** language model의 평가는 「무엇과 비교하나」로 고른다. 정답 글의 확률, 참조 글과의 겹침, 문항의 정답, 판단자의 판단이다. 어느 것을 골랐든 그 기준이 점수의 뜻을 정한다.

## 2. perplexity

### 2.1 정의: cross-entropy의 exp

평가 글이 token 열 $x_1, \dots, x_N$으로 주어졌다고 하자. language model은 위치마다 앞부분 $x_{<t}$를 보고 다음 token의 distribution $p_\theta(\cdot \mid x_{<t})$를 낸다([7.2장 §1.3](07-02-llm-generation.md#13-logits의-위치와-다음-token)). 그 distribution이 실제 다음 token $x_t$에 준 확률을 본다. 확률이 높을수록 모델이 그 글을 잘 예측한 것이다.

[2.4장 §3](../part02-math-and-tools/02-04-information-theory.md#3-cross-entropy)의 cross-entropy를 그대로 쓴다. 정답 distribution이 실제 token 하나에 몰려 있으면 cross-entropy는 $-\log p_\theta(x_t \mid x_{<t})$, 곧 모델이 정답 token에 준 확률의 negative log-likelihood(NLL, 음의 로그 가능도)다([2.4장 §5](../part02-math-and-tools/02-04-information-theory.md#5-분류-loss로-쓰는-까닭)). 이것을 평가 글의 token마다 구해 평균하고 exp한 것이 perplexity다.

$$\mathrm{PPL} = \exp\Big(-\frac{1}{N}\sum_{t=1}^{N} \log p_\theta(x_t \mid x_{<t})\Big)$$

$N$은 점수를 매긴 token 수, $p_\theta(x_t \mid x_{<t})$는 모델이 앞 token을 보고 $x_t$에 준 확률이다. log는 자연로그이고 괄호 안의 평균 NLL은 nat 단위다. Bengio 등은 perplexity를 각 단어에 준 conditional probability(조건부 확률)의 역수 $1/\hat{P}(w_t \mid w_1^{t-1})$의 기하 평균으로 정의하고, 이것이 평균 negative log-likelihood의 exp라고 쓴다 [@Bengio2003]. Transformers 문서도 perplexity를 sequence(시퀀스)의 평균 negative log-likelihood의 exp로 정의하고, 데이터와 모델 예측 사이 cross-entropy의 exp와 같다고 쓴다 [@HuggingFace2026x]. language model의 학습은 이 평균 NLL을 줄이는 것이므로([2.4장 §5.2](../part02-math-and-tools/02-04-information-theory.md#52-데이터-전체로-보면-maximum-likelihood와-같다)), perplexity는 학습 loss(손실)를 평가 글에서 다시 재 exp한 값이다.

perplexity는 다음 token을 왼쪽부터 예측하는 autoregressive(자기회귀) language model에 쓰는 지표다. Transformers 문서는 masked language modeling(마스크 언어 모델링)으로 학습한 BERT 같은 모델에서는 perplexity가 잘 정의되지 않는다고 쓴다 [@HuggingFace2026x]. 가운데를 가린 token을 양쪽 문맥으로 맞히는 모델은 글 전체의 확률을 [2.3장 §5](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)의 chain rule of probability(확률의 연쇄 법칙)로 분해해 내지 않기 때문이다.

### 2.2 손 계산: 평균 선택지 수

모델이 정답 token 넷에 0.5, 0.5, 0.25, 0.125를 줬다고 하자. NLL은 $\log 2$, $\log 2$, $\log 4$, $\log 8$이고 평균은 $1.75 \log 2 \approx 1.213$ nat이다. perplexity는 $e^{1.213} = 2^{1.75} \approx 3.364$다.

```python
import math

p = [0.5, 0.5, 0.25, 0.125]                     # 모델이 정답 token마다 준 확률
nll = [-math.log(x) for x in p]                 # token마다 −log p (nat)
mean = sum(nll) / len(nll)
print("NLL", [round(v, 4) for v in nll], "평균", round(mean, 4))
print("perplexity", round(math.exp(mean), 4), "= 2 **", round(mean / math.log(2), 4))
print("기하 평균의 역수", round(1 / math.prod(p) ** (1 / len(p)), 4))
for K in (8, 49152):                            # 모든 token에 1/K를 주는 모델
    print(f"uniform K={K}: 평균 NLL {math.log(K):.4f}, perplexity {math.exp(math.log(K)):.1f}")
```

```text
NLL [0.6931, 0.6931, 1.3863, 2.0794] 평균 1.213
perplexity 3.3636 = 2 ** 1.75
기하 평균의 역수 3.3636
uniform K=8: 평균 NLL 2.0794, perplexity 8.0
uniform K=49152: 평균 NLL 10.8027, perplexity 49152.0
```

출력의 세 값은 같은 수를 세 길로 구한 것이다. 평균 NLL의 exp, 밑을 2로 바꾼 평균 bit의 2제곱, 확률의 기하 평균의 역수다. 모든 token에 $1/K$를 주는 모델은 NLL이 언제나 $\log K$라 perplexity가 정확히 $K$다. 그래서 perplexity 3.364는 「매 step 고르게 퍼진 후보 3.364개 가운데서 고르는 것만큼 헷갈린다」로 읽는다. 위의 네 token 가운데 둘은 후보 2개, 하나는 4개, 하나는 8개에서 고른 셈인데, 평균은 산술 평균 4가 아니라 기하 평균 3.364다.

SmolLM2의 vocabulary(어휘)는 49,152개다 [@HuggingFace2025]. 모든 token에 같은 확률을 주는 모델의 perplexity는 49,152이고 평균 NLL은 $\log 49152 \approx 10.80$ nat이다. weight(가중치)를 무작위로 둔 학습 전 모델은 이 근처에서 시작한다. 학습 전 출력이 거의 고르다는 것은 [4.4장 §4.1](../part04-deep-learning/04-04-loss-functions.md#41-cross-entropy는-nat로-잰다)과 [5.8장 §5.4](../part05-architectures/05-08-build-transformer.md#54-첫-loss-점검)에서 첫 loss가 $\log K$ 근처인 것으로 보았다. language model의 loss를 읽을 때도 같다. 학습 중 loss 2.0은 perplexity $e^{2.0} \approx 7.4$이고, 처음의 49,152개 후보가 평균 7.4개로 좁혀졌다는 뜻이다.

### 2.3 직접 구현: 위치를 맞춰 모은 log 확률

language model은 위치 $t$의 logits(로짓)로 다음 위치 $x_{t+1}$의 확률을 낸다([7.2장 §1.3](07-02-llm-generation.md#13-logits의-위치와-다음-token)). 그래서 길이 $T$의 열을 한 번 넣으면 점수를 매길 수 있는 token은 둘째부터 $T - 1$개다. 첫 token은 앞에 아무것도 없어 예측된 적이 없다. 직접 모은 log 확률, `F.cross_entropy`, transformers의 `model(ids, labels=ids).loss`를 두 문장짜리 영어 글에서 비교한다.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
text = "The library opens at nine in the morning. Students come early to find a quiet seat near the window."
ids = tok(text, return_tensors="pt")["input_ids"]                # (1, T), BOS를 붙이지 않는다
with torch.no_grad():
    out = model(ids, labels=ids)                                   # transformers가 안에서 한 칸 민다
logp = torch.log_softmax(out.logits[0, :-1], dim=-1)               # 위치 t의 logits ↔ x_{t+1}
lp = logp.gather(-1, ids[0, 1:, None])[:, 0]                       # 점수를 매긴 token T − 1개
print("T", ids.shape[1], "점수를 매긴 token", len(lp))
print("직접 계산 평균 NLL", round(-lp.mean().item(), 6))
print("F.cross_entropy  ", round(F.cross_entropy(out.logits[0, :-1], ids[0, 1:]).item(), 6))
print("labels=ids loss  ", round(out.loss.item(), 6))
print("perplexity", round(torch.exp(-lp.mean()).item(), 3))
print("위치를 밀지 않으면", round(F.cross_entropy(out.logits[0], ids[0]).item(), 3))
```

```text
T 21 점수를 매긴 token 20
직접 계산 평균 NLL 3.464002
F.cross_entropy   3.464003
labels=ids loss   3.464003
perplexity 31.945
위치를 밀지 않으면 10.415
```

21 token 글에서 점수를 매긴 token은 20개다. 직접 모은 평균 NLL, `F.cross_entropy`, `labels=ids`의 loss가 소수 다섯째 자리까지 같고, 여섯째 자리의 1 차이는 계산 경로의 반올림 차이다. perplexity는 $e^{3.464} \approx 31.9$다. 마지막 줄은 위치를 밀지 않고 위치 $t$의 logits를 $x_t$ 자신과 짝지은 잘못된 계산이다. 모델은 위치 $t$에서 다음 token을 예측하므로, 이미 입력으로 받은 token에는 확률을 거의 주지 않는다. 평균 NLL이 10.415로 고른 distribution의 10.80 가까이 올라간다. 위치 하나를 잘못 맞추면 숫자가 이만큼 틀어진다.

transformers가 안에서 하는 일은 소스로 확인된다. `LlamaForCausalLM.forward`는 labels가 주어지면 logits·labels·vocabulary 크기를 `self.loss_function`에 넘긴다 [@HuggingFace2026m]. class(클래스) 이름이 `ForCausalLM`으로 끝나는 모델은 `ForCausalLMLoss`를 쓴다 [@HuggingFace2026m]. 이 함수는 labels 오른쪽 끝에 무시할 값(`ignore_index`) 하나를 덧붙인 뒤 한 칸 앞으로 당긴다 [@HuggingFace2026m]. 그래서 위치 $t$의 logits는 labels의 $t + 1$번째 token과 짝지어지고, 마지막 위치는 무시된다 [@HuggingFace2026m]. 그다음 `num_items_in_batch`를 넘기지 않으면 reduction을 `"mean"`으로 두고 `nn.functional.cross_entropy`를 부른다 [@HuggingFace2026m]. PyTorch의 `cross_entropy`는 기본값이 `ignore_index=-100`, `reduction='mean'`이다 [@PyTorch2026e]. `ignore_index`로 지정한 target은 무시되고, 평균은 무시되지 않은 target에 대해서만 낸다 [@PyTorch2026e]. 결과적으로 `labels=ids`의 loss는 둘째 token부터 $T - 1$개의 평균 NLL이고, 위에서 손으로 모은 값과 같은 수를 같은 분모로 나눈 것이다.

> **주의** labels를 손으로 한 칸 밀어 넘기면 transformers가 한 번 더 밀어, 위치 $t$의 logits가 $x_{t+2}$와 짝지어진다. `labels=ids`는 「labels를 밀지 않고 그대로 넘긴다」는 뜻이다. 반대로 logits를 직접 다룰 때는 위 블록의 `[:-1]`과 `[1:]`처럼 직접 밀어야 한다. next-token 학습 목표는 [8.2장](../part08-pretraining/08-02-language-pretraining.md#22-글-하나에서-나오는-정답-수)에서, 응답 token에만 loss를 걸고 나머지를 `ignore_index`로 빼는 일은 9.3장에서 본다.

### 2.4 정답 분포를 아는 원천에서 확인하기

실제 글은 정답 distribution을 모르므로 perplexity가 「얼마나 낮아야 하는지」를 알 수 없다. 정답 distribution을 정해 두고 거기서 글을 만들면 확인할 수 있다. 기호 8개짜리 1차 Markov chain을 쓴다. 다음 기호의 distribution이 바로 앞 기호 하나로 정해지는 원천이다. transition matrix(전이 행렬) $\mathbf{P}$의 $i$행은 앞 기호가 $i$일 때 다음 기호의 distribution이다. 행마다 Dirichlet distribution에서 뽑는다. Dirichlet distribution은 원소가 모두 양수이고 합이 1인 vector(벡터) 위의 distribution이고, 밀도는 $\prod_i x_i^{\alpha_i - 1}$에 비례한다 [@NumPy2026]. $\alpha_i$는 이 distribution의 parameter(파라미터)이고 concentration parameter라 부르는 양수다. 이 장처럼 $\alpha_i$를 모두 1.0으로 두면 밀도가 상수라, 합이 1인 vector를 고르게 뽑는다.

이 원천이 매 step 갖는 불확실성은 [2.4장 §2](../part02-math-and-tools/02-04-information-theory.md#2-entropy)의 entropy로 셀 수 있다. 앞 기호가 $i$이면 다음 기호의 entropy는 $-\sum_j P_{ij} \log P_{ij}$다. 열이 오래 이어지면 앞 기호가 $i$일 비율은 stationary distribution(정상 분포) $\mu_i$로 정해진다. stationary distribution은 $\boldsymbol{\mu} \mathbf{P} = \boldsymbol{\mu}$를 만족하는 확률 vector $\boldsymbol{\mu}$(행 vector)이고, 이 장의 열은 여기서 시작한다. 둘을 합친 값이 이 Markov chain의 entropy rate다.

$$H = -\sum_{i} \mu_i \sum_{j} P_{ij} \log P_{ij}$$

$\mu_i$는 앞 기호가 $i$일 확률, $P_{ij}$는 그 뒤에 $j$가 올 확률이다. 참 모델은 정확히 $P_{ij}$로 예측하므로, stationary distribution에서 시작한 열의 한 위치에서 참 모델의 NLL $-\log P_{x_{t-1} x_t}$의 expectation(기댓값)이 바로 $H$다. 그러니 참 모델의 perplexity는 $e^H$ 근처에 와야 한다. 다른 모델의 평균 NLL도 expectation으로는 $H$ 아래로 내려가지 못한다. [2.4장 §4](../part02-math-and-tools/02-04-information-theory.md#4-kl-divergence)에서 본 대로 cross-entropy는 정답 distribution의 entropy보다 작아질 수 없기 때문이다.

예제 폴더의 `markov.py`가 seed마다 transition matrix와 열을 새로 만든다. 학습 열과 평가 열은 각각 20,000 token이고, 평가 열의 둘째 token부터 19,999개를 네 모델로 잰다.

- **참 모델**: $P_{ij}$ 그대로.
- **bigram**: 학습 열에서 「$i$ 다음 $j$」 횟수를 세고 1을 더해 $(c(i, j) + 1)/(c(i) + 8)$로 둔다. 학습 열에 한 번도 없던 쌍도 확률 0이 되지 않게 이 장이 고른 설정이다.
- **unigram**: 앞 기호를 보지 않고 기호마다의 횟수에 1을 더해 센다.
- **uniform**: 모든 기호에 1/8.

평가 NLL의 평균이 얼마나 흔들리는지도 같이 잰다. 이웃한 token의 NLL은 서로 independence(독립)가 성립하지 않으므로 [2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)의 $\sigma/\sqrt{m}$을 그대로 쓰지 않는다. 평가 NLL 19,999개를 앞에서부터 40묶음으로 나누고, 묶음 평균 40개의 standard deviation(표준편차)을 $\sqrt{40}$으로 나눈 값을 standard error(표준 오차)로 쓴다. 묶음 하나가 약 500 token으로 길어서, 묶음 평균끼리는 independence가 거의 성립한다고 볼 수 있기 때문이다.

**가설(실행 전에 정함).** H1: 다섯 seed 모두 참 모델의 평균 NLL과 $H$의 차이가 standard error의 4배 안이다. H2: 다섯 seed 모두 perplexity가 참 모델 < bigram < unigram이다. 두 가설은 위의 이론에서 세웠다. 허용 폭 4배는 확인 seed와 겹치지 않는 seed 100~119의 모의 실행으로 크기만 확인했다. 그 20번에서 (평균 NLL − $H$)/standard error의 절댓값은 가장 커야 1.57이었고, standard error는 약 0.004~0.006 nat이었다.

| seed | $e^H$ | 참 모델 | bigram | unigram | uniform | (NLL − $H$)/SE |
|---|---|---|---|---|---|---|
| 5 | 5.8445 | 5.8267 | 5.8354 | 7.7473 | 8.0000 | −0.71 |
| 6 | 5.3278 | 5.3280 | 5.3341 | 6.6412 | 8.0000 | +0.01 |
| 7 | 5.5930 | 5.6073 | 5.6152 | 7.3752 | 8.0000 | +0.51 |
| 8 | 5.6571 | 5.6977 | 5.7056 | 7.5513 | 8.0000 | +1.34 |
| 9 | 5.4986 | 5.5053 | 5.5140 | 7.6183 | 8.0000 | +0.22 |

![seed마다 세 모델의 perplexity와 exp(entropy rate)](../figures/07-04-markov.svg)

그림: 가로줄이 seed마다의 $e^H$다. 참 모델(파란 점)과 bigram(주황 원)은 그 줄 위에 겹치고, unigram(초록 사각형)은 위로 떨어져 uniform의 8 아래에 있다.

**판정.** 참 모델의 perplexity는 다섯 seed 모두 $e^H$와 −0.30%~+0.72% 안에서 맞았고, 평균 NLL과 $H$의 차이는 standard error의 1.34배 안이었다. H1이 성립했다. perplexity는 다섯 seed 모두 참 모델 < bigram < unigram이었다. H2도 성립했다. 같은 스크립트를 새 프로세스로 한 번 더 돌린 출력은 처음과 같았다.

표에서 읽을 것이 셋 있다. 첫째, 참 모델도 perplexity가 1이 아니다. 원천 자체가 매 step 5~6개 기호만큼 불확실하기 때문이다. 실제 글의 perplexity가 1에 가까워질 수 없는 것도 같은 까닭이다(perplexity는 모든 token에 확률 1을 줄 때만 1이다). 다만 평균 NLL이 $H$ 아래로 내려가지 못한다는 것은 expectation의 성질이다. 평가 열이 유한해 평균 NLL이 standard error 안팎으로 흔들리므로, seed 5처럼 참 모델(5.8267)과 bigram(5.8354)이 $e^H$(5.8445)보다 조금 낮게 나오기도 한다. 둘째, 학습 열 20,000 token으로 센 bigram은 참 모델보다 0.006~0.009 높았을 뿐이다. 모델이 원천과 같은 구조(앞 기호 하나만 본다)를 가졌고, 셀 칸이 64개뿐이라 20,000 token이면 확률을 꽤 정확히 셀 수 있었다. 셋째, unigram은 앞 기호를 보지 않아 6.64~7.75였다. 앞 문맥을 쓰지 않는 모델이 얼마나 손해를 보는지가 perplexity에 그대로 드러난다.

> **핵심** perplexity는 평균 NLL의 exp이고, 모든 token에 $1/K$를 주는 모델에서 정확히 $K$다. 정답 distribution을 아는 원천에서 참 모델의 perplexity는 exp(entropy rate)와 맞았다. expectation으로 보면 원천의 entropy rate $H$가 평균 NLL의 바닥이고, perplexity의 바닥은 $e^H$다.

## 3. perplexity를 비교할 수 있는 조건

### 3.1 tokenizer와 단위

perplexity의 분모 $N$은 token 수다. tokenizer가 다르면 같은 글이 다른 수의 token으로 나뉘고, token 하나가 담는 글의 양도 달라진다. Transformers 문서는 tokenization(토큰화) 절차가 perplexity에 직접 영향을 주므로 서로 다른 모델을 비교할 때 언제나 고려해야 한다고 쓴다 [@HuggingFace2026x]. Biderman 등도 tokenizer가 다른 모델의 perplexity는 문서당 token 수와 다음 token 예측의 평균 난도가 달라 비교하기 어렵다고 쓴다 [@Biderman2024].

[7.1장 §6](07-01-tokenization.md#6-언어마다-token-수가-다른-까닭)에서 SmolLM2 tokenizer는 한국어 글을 영어보다 훨씬 많은 token으로 나눴다. 한국어 한 음절은 UTF-8로 3 byte이고, 그 byte가 token 여러 개로 나뉘는 일이 많다. chain rule of probability대로 음절 하나의 NLL은 그 음절을 이루는 token들의 NLL의 합이다. 같은 불확실성이 token 여러 개로 나뉘면 token 하나하나의 NLL은 작아지고, token당 perplexity도 낮게 나온다. 같은 모델, 같은 글이라도 token당 값은 단위에 따라 크게 달라진다.

단위를 tokenizer에 묶이지 않는 것으로 바꾸면 비교할 수 있다. Radford 등은 language modeling 결과를 보통 문자·byte·단어 같은 정해진 예측 단위당 평균 negative log 확률로, 또는 그 exp로 보고하며, dataset(데이터셋)의 log 확률을 구해 그 단위 수로 나눠 같은 양을 계산했다고 쓴다 [@Radford2019]. The Pile 논문은 bits per UTF-8 encoded byte(BPB)를 선호하는 지표로 삼았다 [@Gao2020]. tokenization 방식에 따라 변하지 않고, Unicode에서 글자 수를 세는 모호함이 없어서 bits per character나 perplexity보다 낫다는 것이다 [@Gao2020].

$$\mathrm{BPB} = \frac{\sum_{t=1}^{N} -\log p_\theta(x_t \mid x_{<t})}{\ln 2 \cdot N_{\mathrm{byte}}}$$

분자는 평가 글의 token마다 구한 NLL(nat)의 합, $N_{\mathrm{byte}}$는 같은 글의 UTF-8 byte 수다. $\ln 2$로 나눠 nat을 bit로 바꾼다. Gao 등은 같은 값을 token당 NLL $\ell$(nat), token 수 $L_T$, UTF-8 byte 수 $L_B$로 다음과 같이 쓴다 [@Gao2020]. 이 기호는 원 논문 기호다.

$$\mathrm{BPB} = \frac{L_T}{L_B} \cdot \frac{\ell}{\ln 2}$$

$\ell L_T$가 NLL의 합이므로 위의 식과 같다. lm-evaluation-harness는 어떤 benchmark든 어떤 모델에서든 재현할 수 있게 돌리도록 만든 language model 평가 라이브러리다 [@Biderman2024]. 이 라이브러리도 `bits_per_byte`를 log-likelihood(로그 가능도) 합을 byte 합으로 나누고 −1을 곱한 뒤 $\ln 2$로 나눠 모은다 [@EleutherAI2026]. word 단위 perplexity는 같은 NLL 합을 단어 수로 나눠 exp한 것이다. lm-evaluation-harness의 `word_perplexity`는 공백마다 나눈 조각 수를, `byte_perplexity`와 `bits_per_byte`는 UTF-8 byte 수를 분모로 쓴다 [@EleutherAI2026]. [5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying)에서 본 Penn Treebank의 test perplexity가 이 word 단위다.

같은 뜻의 영어·한국어 문장을 SmolLM2로 재어 단위를 바꿔 본다. 앞에 `<|endoftext|>`(id 0)를 하나 붙여 글의 첫 token에도 점수를 매겼다.

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
for text in ["The weather was nice today, so I went for a walk in the park with my dog.",
             "오늘은 날씨가 좋아서 강아지와 함께 공원에 산책을 갔다."]:
    ids = tok(text, return_tensors="pt")["input_ids"]
    x = torch.cat([torch.tensor([[tok.bos_token_id]]), ids], dim=1)   # 앞에 <|endoftext|>를 붙여 첫 token도 잰다
    with torch.no_grad():
        nll = model(x, labels=x).loss.item() * ids.shape[1]           # 글의 모든 token의 NLL 합(nat)
    n_tok, n_byte, n_word = ids.shape[1], len(text.encode("utf-8")), len(text.split())
    print(f"token {n_tok}, byte {n_byte}, 공백으로 나눈 단어 {n_word}, NLL 합 {nll:.2f}")
    print(f"  token당 perplexity {math.exp(nll / n_tok):.2f}, 단어당 {math.exp(nll / n_word):.1f}, "
          f"bits per byte {nll / (math.log(2) * n_byte):.3f}")
```

```text
token 19, byte 73, 공백으로 나눈 단어 17, NLL 합 41.08
  token당 perplexity 8.69, 단어당 11.2, bits per byte 0.812
token 67, byte 77, 공백으로 나눈 단어 8, NLL 합 101.25
  token당 perplexity 4.53, 단어당 313768.4, bits per byte 1.897
```

token당으로는 한국어 문장이 4.53으로 영어 8.69보다 낮다. 그런데 글 전체의 NLL 합은 한국어가 101.25로 영어 41.08의 2.5배다. 한국어 문장은 byte 77개가 token 67개로 나뉘어 token 하나가 거의 byte 하나이고, NLL이 많은 token에 나뉘어 token당 값이 낮아졌다. byte당으로 바꾸면 순서가 뒤집혀 한국어 1.897, 영어 0.812 bit다. 공백으로 나눈 단어당은 더 맞지 않는다. 한국어는 조사가 붙은 어절 8개뿐이라 NLL 합을 8로 나눠 exp하면 31만이 넘는다. word 단위도 언어마다 단어의 크기가 달라 언어 사이 비교에는 쓸 수 없다. 이 두 줄은 문장 하나씩의 값이라 모델의 언어별 능력을 말하는 근거가 아니고, 같은 확률이 단위에 따라 어떻게 다르게 읽히는지만 보인다.

> **표준과 관례** 「perplexity」라고만 쓴 수치는 단위가 token인지 word인지부터 확인한다. 정의는 어느 단위든 평균 NLL의 exp이지만, 분모가 바뀌면 숫자가 바뀐다. Radford 등은 표준 dataset의 tokenization·preprocessing(전처리) 흔적(떨어진 구두점, `<UNK>` 등)을 되돌릴 수 있게 없애는 invertible de-tokenizer를 써서 dataset의 log 확률을 그대로 계산했고 [@Radford2019], de-tokenizer를 쓰면 GPT-2의 perplexity가 2.5~5 좋아졌다 [@Radford2019]. 평가 글을 어떻게 preprocessing했는지도 같은 모델의 perplexity를 바꾼다.

### 3.2 context: window·stride·첫 token

chain rule of probability대로라면 $x_t$의 확률은 앞의 모든 token을 조건으로 해야 한다. 그런데 모델이 한 번에 받을 수 있는 token 수에는 한계가 있다(context window). 모델의 최대 입력 길이를 $W$라 하자(Transformers 문서의 기호로는 $k$다). Transformers 문서는 이때 $x_t$의 확률을 앞의 전체 문맥 대신 바로 앞 $W - 1$개 token만 조건으로 근사한다고 쓴다 [@HuggingFace2026x]. 긴 글을 재려면 글을 window(창)로 잘라 넣어야 하고, 자르는 방법이 값을 바꾼다.

가장 간단한 방법은 겹치지 않게 자르는 것이다. Transformers 문서는 이 방법이 빠르지만 대부분의 예측에서 문맥이 짧아 완전한 분해의 나쁜 근사가 되고, 보통 더 높은 perplexity가 나온다고 쓴다 [@HuggingFace2026x]. window의 첫 token은 문맥이 없고, 둘째 token은 하나만 본다. 그래서 문서는 sliding window를 권한다. window를 겹치게 옮기며 새로 들어온 token만 점수에 넣는 방법이고, 한 token씩이 아니라 더 큰 stride로 옮기는 것이 계산 속도와 문맥 길이 사이의 실용적 절충이다 [@HuggingFace2026x]. stride를 최대 입력 길이와 같게 두면 겹치지 않는 window와 같고, stride가 작을수록 각 예측의 문맥이 길어져 보고되는 perplexity가 보통 더 좋아진다 [@HuggingFace2026x]. 이 sliding window는 평가 규칙이고, attention이 보는 범위를 줄이는 구조 sliding window attention([7.5장 §7.2](07-05-modern-llm-architecture.md#72-구조로-다루는-방법들))과 다르다. 열 개짜리 token 열에서 그 규칙을 따라간다.

```python
def windows(n, window, stride):                  # Transformers 문서의 반복문과 같은 규칙
    out, prev_end = [], 0
    for begin in range(0, n, stride):
        end = min(begin + window, n)
        out.append((begin, end, end - prev_end))     # window [begin, end)에서 끝의 trg_len개만 점수에 넣는다
        prev_end = end
        if end == n:
            break
    return out


for window, stride in [(4, 4), (4, 2)]:
    print(f"window {window}, stride {stride}")
    scored = []
    for b, e, trg in windows(10, window, stride):
        keep = list(range(max(e - trg, b + 1), e))   # window의 첫 위치는 앞 token이 없어 예측되지 않는다
        scored += keep
        print(f"  window {list(range(b, e))}: 점수 {keep}, 위치마다 본 앞 token 수 {[t - b for t in keep]}")
    print("  점수를 매기지 않은 위치", sorted(set(range(10)) - set(scored)))
```

```text
window 4, stride 4
  window [0, 1, 2, 3]: 점수 [1, 2, 3], 위치마다 본 앞 token 수 [1, 2, 3]
  window [4, 5, 6, 7]: 점수 [5, 6, 7], 위치마다 본 앞 token 수 [1, 2, 3]
  window [8, 9]: 점수 [9], 위치마다 본 앞 token 수 [1]
  점수를 매기지 않은 위치 [0, 4, 8]
window 4, stride 2
  window [0, 1, 2, 3]: 점수 [1, 2, 3], 위치마다 본 앞 token 수 [1, 2, 3]
  window [2, 3, 4, 5]: 점수 [4, 5], 위치마다 본 앞 token 수 [2, 3]
  window [4, 5, 6, 7]: 점수 [6, 7], 위치마다 본 앞 token 수 [2, 3]
  window [6, 7, 8, 9]: 점수 [8, 9], 위치마다 본 앞 token 수 [2, 3]
  점수를 매기지 않은 위치 [0]
```

stride가 window와 같으면(4, 4) window마다 첫 위치가 예측되지 않아 0·4·8번 token이 점수에서 빠지고, window 안의 위치는 앞 token을 1~3개만 본다. stride 2로 겹치게 옮기면 둘째 window부터는 새 token 둘만 점수에 넣고, 그 token들은 앞 token을 2~3개 본다. 빠지는 것은 글의 첫 token 하나뿐이다. 겹친 부분은 문맥으로만 다시 계산하므로 계산량은 window ÷ stride배쯤 늘어난다.

> **주의** 점수를 매긴 token 수 $N$은 규칙마다 다르다. `trg_len`은 window마다 새로 들어온 token 수, 곧 위 코드의 `trg`(`end - prev_end`)다. 위 블록처럼 window 하나에서 점수에 들어가는 token은 `trg_len`개와 (window 길이 − 1)개 가운데 작은 쪽이다. window 전체가 새 token인 첫 window와 겹치지 않는 window에서는 첫 위치가 빠져 `trg_len - 1`개이고, 겹치는 window에서는 새 token의 바로 앞 위치가 window 안에 있어 `trg_len`개 모두다. 문서의 예제 코드는 모델이 labels를 안에서 왼쪽으로 한 칸 밀기 때문에 window마다 `trg_len - 1`개에 대해서만 loss가 계산된다고 적는다. 그래서 -100으로 가리지 않은 label 수에서 batch(배치) 크기를 빼고, 그 수를 곱해 NLL 합을 모은다 [@HuggingFace2026x]. 가리지 않은 label은 window마다 새로 들어온 `trg_len`개이므로, sequence 하나로 된 batch에서 이 수는 `trg_len - 1`이다. 이 셈은 겹치는 window에서 window마다 하나씩 덜 센다. §2.3의 21 token 글을 window 8, stride 4로 재면 window마다 loss에 실제로 들어간 token은 7·4·4·4·1개인데 문서식으로는 7·3·3·3·0개이고, window마다의 loss를 실제 수로 모으면 3.847인 평균 NLL이 문서식 수로 모으면 3.988이 된다. 이 장의 `perplexity.py`는 window마다 실제 수로 센다.

### 3.3 측정: 책 원고에서 SmolLM2

예제 폴더의 `perplexity.py`가 SmolLM2-135M(float32)으로 이 책 5부 아홉 장의 원고를 잰다. 원고는 `corpus.py`가 커밋 `90c4cfc`에서 읽어 경로 이름 순으로 이어 붙이고 sha256을 대조한다([7.1장 §1](07-01-tokenization.md#1-단어도-글자도-아닌-까닭)이 tokenizer 학습에 쓴 글과 같다). 이 글은 한국어 본문에 영어 용어·코드·수식이 섞인 기술 문서이고 이 책 자신이다. 일반 한국어·영어 글을 대표하지 않으므로, 언어와 단위의 효과를 나눠 보이는 재료로만 쓰고 모델의 성능 주장으로 쓰지 않는다. 언어의 효과에 기술 문서라는 영역의 효과가 섞여 있다는 점도 함께 읽어야 한다.

설정 셋은 window 256, window 1,024(둘 다 겹치지 않음), window 1,024 stride 256이다. window를 옮기는 규칙은 위 블록과 같다. 설정마다 token별 NLL을 한 번 기록하고, 그 기록을 token의 종류로 나눠 모은다. 한글 음절·자모의 byte를 하나라도 담은 token은 한국어 token, 한글 없이 영문자를 담은 token은 영어 token, 나머지(숫자·기호·공백·수식)는 나머지 token이다. 종류마다 따로 돌리지 않으므로, 한국어 token도 영어 문맥을 보고 예측되고 그 반대도 같다.

**가설(실행 전에 정함).** H3: perplexity가 window 256 > window 1,024 > window 1,024 stride 256이고, 한국어 token과 영어 token 각각에서도 같은 순서다. 이 가설은 Transformers 문서의 서술과, 구성 단계의 시험 실행(5부 한 장의 4,096 token)에서 세웠다. 측정 전에 [5.4장](../part05-architectures/05-04-embeddings-tokens.md) 원고 하나(34,954 token)로 시간을 재며 같은 방향을 보았고, 그 장은 확인 데이터의 일부다. 그래서 이 확인은 따로 떼어 둔 데이터에서의 검증이 아니다.

| 설정 | 점수를 매긴 token | 전체 perplexity | 전체 bits per byte | 한국어 token perplexity | 한국어 bits per byte | 영어 token perplexity | 영어 bits per byte |
|---|---|---|---|---|---|---|---|
| window 256 | 378,214 | 6.543 | 1.723 | 3.776 | 1.590 | 142.701 | 1.644 |
| window 1,024 | 379,327 | 5.147 | 1.503 | 3.425 | 1.474 | 57.718 | 1.345 |
| window 1,024 stride 256 | 379,697 | 4.572 | 1.394 | 3.260 | 1.415 | 37.245 | 1.199 |

글은 413,135자, 597,302 byte, 379,698 token이다. 이 token 수는 `AutoTokenizer`로 나눈 수이고, `tokenizer.json` 그대로 나누면 379,641이다([7.1장 §6.1](07-01-tokenization.md#61-같은-뜻-다른-token-수)). 그 가운데 한국어 token이 248,884개(299,963 byte), 영어 token이 40,856개(177,766 byte), 나머지가 89,958개(119,573 byte)다. bits per byte의 분모는 점수를 매긴 token의 byte 수다. 실행 조건은 Apple M5 Pro CPU(torch thread 6), PyTorch 2.11.0, transformers 5.24.1, float32다.

![window·stride별 perplexity와 종류별 bits per byte](../figures/07-04-windows.svg)

그림: 위는 글 전체의 token당 perplexity, 아래는 종류별 bits per byte다. 막대 이름은 window / stride(같으면 생략)이다.

**판정.** perplexity는 전체 6.543 > 5.147 > 4.572, 한국어 token 3.776 > 3.425 > 3.260, 영어 token 142.701 > 57.718 > 37.245로 셋 모두 가설의 순서였다. H3이 성립했다. 무작위가 없는 측정이고, 새 프로세스로 한 번 더 돌린 출력은 시간과 메모리 줄을 빼면 처음과 같았다.

**같은 모델, 같은 글, 다른 숫자.** 모델과 글은 그대로인데 window를 자르는 규칙만으로 perplexity가 6.543에서 4.572로 30% 낮아졌다. 점수를 매긴 token 수도 다르다. 겹치지 않는 window는 window마다 첫 token이 빠져 window 256에서 1,484개, window 1,024에서 371개가 점수에 들어가지 않았다. stride 256은 글의 첫 token 하나만 뺐다. 대신 첫 window 뒤로는 각 token을 최소 768개의 앞 token과 함께 예측하려고, 같은 글을 네 번씩 forward pass(순전파)에 넣었다. window 수가 1,481개로 window 1,024(371개)의 약 4배이고, 이 기계에서 잰 시간도 두 번의 실행에서 2.2배와 4.2배로 늘었다(다른 작업과 겹쳐 시간은 흔들렸다).

**token당 값과 byte당 값.** 같은 설정에서도 한국어 token과 영어 token의 perplexity는 11~38배 달랐다. §3.1대로 한국어 글자 하나의 불확실성이 token 여러 개로 나뉘었기 때문이다. byte당으로 바꾸면 두 종류가 1.199~1.644 bit 안에 모인다. 그래도 순서는 설정에 따라 뒤집혔다. window 256에서는 한국어가 1.590, 영어가 1.644로 한국어가 낮았고, window 1,024 stride 256에서는 1.415와 1.199로 영어가 낮았다. 영어 token은 문맥이 길어질 때 더 많이 좋아졌다(perplexity 142.701 → 37.245). 이 원고에서 영어 token은 대부분 기술 용어와 코드이고, 같은 용어가 앞에서 이미 나왔을 가능성이 크다. 문맥이 길수록 그것을 볼 기회가 커진다고 짐작할 수 있지만, 이 측정은 그 까닭을 따로 확인하지 않았다. 「이 모델은 영어보다 한국어를 잘한다」 같은 결론은 이 표에서 나오지 않는다. 기술 문서라는 영역, 한국어와 영어가 섞여 서로의 문맥이 된다는 점, window 설정이 모두 값에 섞여 있다.

config 길이 밖 위치에서 token당 NLL이 어떻게 되는지는 위치 표현의 구조에 달려 있어 [7.5장 §7](07-05-modern-llm-architecture.md#7-긴-문맥)에서 본다. 그 장은 이 장의 정의를 이어받되, 값을 perplexity 대신 token당 NLL(nat)로 쓴다.

### 3.4 평가 글과 contamination

perplexity는 평가 글이 정한다. 같은 모델도 어떤 글에서는 낮고 어떤 글에서는 높다. The Pile 논문은 dataset마다 문서를 하나씩 따로 평가해 perplexity를 계산했고, 큰 corpus에서 흔한 것처럼 모든 문서를 이어 붙이지 않았다 [@Gao2020]. 문서를 이어 붙이면 앞 문서가 다음 문서의 문맥이 된다. 이 장의 원고도 아홉 장을 이어 붙였으므로, 장의 첫머리가 앞 장의 끝을 문맥으로 본다.

평가 글이 학습 데이터에 이미 들어 있으면 모델은 외운 글을 예측하는 셈이다. Radford 등은 흔히 쓰는 language modeling dataset의 test set(테스트 세트)이 GPT-2의 학습 데이터 WebText와 8-gram 기준 1~6%, 평균 3.2% 겹친다고 쟀다 [@Radford2019]. Brown 등은 pre-training 데이터와 13-gram이 겹치는 예를 뺀 clean 버전 benchmark를 만들어 점수를 비교했고, 대부분 성능 변화가 무시할 만했다 [@Brown2020]. 이처럼 평가 데이터가 학습 데이터에 들어가 있는 것을 contamination(오염)이라 하고, Brown 등은 test set contamination이라 부른다 [@Brown2020]. 겹침을 어떻게 재고 contamination이 점수에 준 영향을 어떻게 판단하는지는 12.1장에서 본다. test set을 오래 고르는 데 쓰면 점수가 낙관적이 되는 문제는 [3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)에서 보았다.

> **핵심** perplexity는 tokenizer, 단위(token·word·byte), window·stride와 첫 token 처리, 평가 글이 같을 때만 나란히 놓는다. 같은 모델·같은 글에서도 이 장의 설정 셋은 6.543에서 4.572까지 달랐다. tokenizer가 다른 모델은 bits per byte처럼 글에 묶인 단위로 비교한다.

## 4. 참조 글과의 겹침: BLEU·ROUGE

### 4.1 BLEU: 잘라 센 n-gram precision

번역처럼 답의 폭이 좁은 생성은 사람이 쓴 참조 글과 얼마나 겹치는지로 잴 수 있다. Papineni 등은 이 방법을 bilingual evaluation understudy, 줄여서 BLEU라 불렀다 [@Papineni2002]. 출발점은 후보 글의 단어 가운데 참조에 나온 것의 비율, 곧 precision이다. 그런데 이대로면 「the the the the the the the」처럼 흔한 단어만 반복해도 점수가 높다. Papineni 등의 예에서 이 후보의 보통 unigram precision은 7/7이다 [@Papineni2002].

그래서 modified n-gram precision을 쓴다. 후보의 단어마다 그 개수를, 참조 하나에 나온 최대 개수로 자른(clip) 뒤 더하고, 후보 단어 총수로 나눈다 [@Papineni2002]. 참조 「The cat is on the mat.」에 the가 두 번 나오므로, 위의 후보는 modified unigram precision이 2/7이 된다 [@Papineni2002]. 연속한 단어 $n$개, 곧 n-gram에도 같은 방식을 쓴다 [@Papineni2002].

여러 문장이 있으면 문장마다 따로 평균하지 않는다. 문장마다 clip한 n-gram 수를 corpus 전체에서 더하고, 후보 n-gram 총수로 나눈 것이 $p_n$이다 [@Papineni2002]. precision만 보면 짧게 쓸수록 유리하다. 그래서 brevity penalty(BP)를 곱한다. BP도 문장마다가 아니라 corpus 전체에서 계산한다 [@Papineni2002].

$$\mathrm{BP} = \begin{cases} 1 & c > r \\ e^{1 - r/c} & c \le r \end{cases}, \qquad \mathrm{BLEU} = \mathrm{BP} \cdot \exp\Big(\sum_{n=1}^{n_{\max}} w_n \log p_n\Big)$$

$c$는 후보 corpus의 총길이, $r$은 후보 문장마다 길이가 가장 가까운 참조의 길이를 더한 effective reference length다 [@Papineni2002]. $n_{\max}$는 셀 n-gram의 최대 길이이고, 기준 설정은 $n_{\max} = 4$, $w_n = 1/n_{\max}$이다 [@Papineni2002]. $\log p_n$을 같은 weight로 평균하는 것은 $p_1 \sim p_4$의 기하 평균이다 [@Papineni2002]. BLEU는 0에서 1 사이 값이고, 참조와 똑같지 않으면 1을 얻기 어려워 사람 번역가도 반드시 1을 받지는 않는다 [@Papineni2002]. §4.5의 Post 수치처럼 100을 곱해 0~100으로 적는 경우도 있다.

### 4.2 손 계산: 두 문장 corpus BLEU

후보 두 문장과 참조 하나씩이다.

| | 후보 | 참조 |
|---|---|---|
| 문장 1 | the cat sat on the mat | the cat is on the mat |
| 문장 2 | there is a dog | there is a dog in the garden |

문장 1의 unigram은 6개다. the(2)·cat·on·mat이 참조에 있고 sat은 없어 5개가 맞는다. 문장 2의 4개는 모두 맞는다. $p_1 = (5 + 4)/(6 + 4) = 9/10$이다. bigram은 문장 1에서 the cat·on the·the mat의 3/5, 문장 2에서 3/3이라 $p_2 = 6/8$이다. trigram은 문장 1에서 on the mat 하나(1/4), 문장 2에서 2/2라 $p_3 = 3/6$이다. 4-gram은 문장 1에서 0/3, 문장 2에서 1/1이라 $p_4 = 1/4$이다. 후보 길이 $c = 10$, 참조 길이 $r = 6 + 7 = 13$이므로 $\mathrm{BP} = e^{1 - 13/10} = e^{-0.3} \approx 0.7408$이다.

$$\mathrm{BLEU} = 0.7408 \times \Big(\frac{9}{10} \cdot \frac{6}{8} \cdot \frac{3}{6} \cdot \frac{1}{4}\Big)^{1/4} \approx 0.7408 \times 0.5390 \approx 0.3993$$

```python
import math
from collections import Counter


def ngrams(t, n):
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


cands = [x.split() for x in ["the cat sat on the mat", "there is a dog"]]
refs = [x.split() for x in ["the cat is on the mat", "there is a dog in the garden"]]
c, r, logp = sum(map(len, cands)), sum(map(len, refs)), 0.0
for n in range(1, 5):
    hit = sum(min(k, ngrams(y, n)[g]) for x, y in zip(cands, refs)
              for g, k in ngrams(x, n).items())          # 문장마다 clip한 수를 corpus에서 더한다
    tot = sum(sum(ngrams(x, n).values()) for x in cands)
    print(f"p_{n} = {hit}/{tot}")
    logp += math.log(hit / tot) / 4
bp = 1.0 if c > r else math.exp(1 - r / c)
print(f"c {c}, r {r}, BP {bp:.4f}, BLEU {bp * math.exp(logp):.4f}")
```

```text
p_1 = 9/10
p_2 = 6/8
p_3 = 3/6
p_4 = 1/4
c 10, r 13, BP 0.7408, BLEU 0.3993
```

`min(k, ...)`이 clip이다. 후보의 n-gram 개수 `k`를 참조의 개수로 자른다. 문장 2는 4-gram까지 모두 맞았는데도 너무 짧아(4 대 7) BP가 BLEU를 크게 깎았다. 예제 폴더의 `bleu_rouge.py`는 참조가 여럿인 경우(참조마다의 개수 가운데 최대로 clip)까지 같은 식으로 구현하고, 이 계산과 Papineni 등의 clipping 예(2/7)를 다시 낸다.

### 4.3 문장 BLEU와 smoothing

같은 계산을 문장 1 하나에만 하면 0이 된다. 4-gram이 하나도 맞지 않아 $p_4 = 0/3$이고, $\log 0$이 기하 평균 전체를 0으로 만든다. Chen·Cherry는 BLEU가 n-gram precision의 기하 평균이라 한 문장에서 $n$이 큰 precision이 0이면 1·2-gram이 아무리 맞아도 그 문장의 BLEU가 0이 되고, 그래서 문장 단위 BLEU의 smoothing 기법들이 제안됐다고 쓴다 [@Chen2014]. 원래 BLEU는 문서 단위로 설계되어 어떤 문장에는 4-gram 일치가 있기 마련이라 smoothing이 필요 없었다 [@Chen2014]. Papineni 등도 어느 precision이 0이면 기하 평균이 가혹하지만 적당한 크기의 corpus에서는 매우 드물다고 쓴다 [@Papineni2002].

Chen·Cherry는 문장 단위 BLEU의 smoothing 일곱 가지를 비교했고, 가장 단순한 Smoothing 1은 맞은 n-gram 수가 0이면 그 자리에 작은 양수 $\epsilon$을 넣는다 [@Chen2014]. $\epsilon$은 경험적으로 정한다 [@Chen2014]. `bleu_rouge.py`에서 $\epsilon = 0.1$로 두면 문장 1의 $p_4$가 $0.1/3$이 되어 BLEU가 0.2541이다. 이 값은 고른 $\epsilon$에 따라 달라진다. 문장 하나의 점수는 사람의 판단과도 자주 어긋난다. Papineni 등은 BLEU가 test corpus 전체로 평균했을 때 사람 판단과 맞으면 되고, 문장 하나의 점수는 사람 판단과 자주 어긋난다고 쓴다 [@Papineni2002].

### 4.4 ROUGE-N·ROUGE-L: 참조 쪽에서 세기

요약은 참조 요약의 내용을 얼마나 담았느냐가 중요하다. Lin은 이 지표를 recall-oriented understudy for gisting evaluation, 줄여서 ROUGE라 불렀다 [@Lin2004]. ROUGE-N은 후보 요약과 참조 요약 사이의 n-gram recall이다 [@Lin2004]. 분자는 후보와 참조에 함께 나온 n-gram의 최대 개수, 분모는 참조 쪽 n-gram 총수다 [@Lin2004]. Lin은 ROUGE-N을 recall 계열로, BLEU를 후보 쪽 n-gram 비율을 재는 precision 계열로 대비한다 [@Lin2004]. 분모가 참조 쪽이므로 참조를 더하면 식의 분모가 늘어난다 [@Lin2004].

ROUGE-L은 longest common subsequence(LCS, 최장 공통 부분열)를 쓴다. 부분열은 연속하지 않아도 순서만 맞으면 되는 일치다. 그래서 n-gram 길이를 미리 정할 필요가 없다 [@Lin2004]. 참조 $X$(길이 $m$)와 후보 $Y$(길이 $n$)에서 다음과 같다 [@Lin2004].

$$R_{\mathrm{lcs}} = \frac{\mathrm{LCS}(X, Y)}{m}, \qquad P_{\mathrm{lcs}} = \frac{\mathrm{LCS}(X, Y)}{n}, \qquad F_{\mathrm{lcs}} = \frac{(1 + \beta^2) R_{\mathrm{lcs}} P_{\mathrm{lcs}}}{R_{\mathrm{lcs}} + \beta^2 P_{\mathrm{lcs}}}$$

$\beta$는 recall에 주는 무게다. Lin은 DUC 평가에서 $\beta$를 매우 크게 두어 사실상 $R_{\mathrm{lcs}}$만 본다고 쓴다 [@Lin2004]. $\beta = 1$이면 [3.7장 §4](../part03-ml-basics/03-07-precision-recall-f1.md#4-f1)의 F1 score(F1 점수)와 같은 꼴이다. Lin의 예를 따라간다. 참조 「police killed the gunman」에 대해 후보 「police kill the gunman」과 「the gunman kill police」는 ROUGE-2가 같지만, $\beta = 1$인 ROUGE-L은 3/4 = 0.75와 2/4 = 0.5다 [@Lin2004].

```python
from collections import Counter


def lcs(a, b):                                       # 최장 공통 부분열의 길이(동적 계획법)
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


ref = "police killed the gunman".split()
for cand in ["police kill the gunman", "the gunman kill police"]:
    c = cand.split()
    hit = Counter(zip(c, c[1:])) & Counter(zip(ref, ref[1:]))    # 함께 나온 bigram
    l = lcs(ref, c)
    R, P = l / len(ref), l / len(c)
    print(f"{cand!r}: ROUGE-2 {sum(hit.values()) / (len(ref) - 1):.4f}, LCS {l}, "
          f"ROUGE-L(β = 1) {2 * R * P / (R + P):.4f}")
```

```text
'police kill the gunman': ROUGE-2 0.3333, LCS 3, ROUGE-L(β = 1) 0.7500
'the gunman kill police': ROUGE-2 0.3333, LCS 2, ROUGE-L(β = 1) 0.5000
```

두 후보 모두 참조의 bigram 셋 가운데 「the gunman」 하나만 맞아 ROUGE-2가 1/3이다. 첫 후보는 police·the·gunman이 참조와 같은 순서로 나와 LCS가 3이고, 둘째 후보는 순서가 뒤집혀 「the gunman」 2뿐이다. 둘째 후보는 뜻이 반대인데 bigram으로는 구별되지 않았고, 순서를 보는 ROUGE-L이 그 차이를 잡았다.

### 4.5 단어로 나누는 규칙과 참조 수

BLEU와 ROUGE는 글을 단어로 나눈 뒤에 센다. 나누는 규칙이 바뀌면 셀 n-gram이 바뀐다. Post는 BLEU가 하나의 지표가 아니라 parameter가 있는 지표이고, 그 parameter가 자주 보고되지 않아 논문 사이의 BLEU 점수를 바로 비교할 수 없다고 쓴다 [@Post2018]. 흔히 쓰는 설정 사이에서 BLEU 차이가 최대 1.8까지 났고, 주된 원인은 참조에 적용한 서로 다른 tokenization과 normalization(정규화)이었다 [@Post2018]. BLEU를 계산할 때 시스템 출력과 참조는 언제나 tokenize되며, 「tokenized/detokenized BLEU」는 참조 preprocessing을 사용자가 했는지 지표 코드 안에서 했는지를 가리킨다 [@Post2018].

`bleu_rouge.py`의 예 [4]는 다음 두 문장 쌍을 두 규칙으로 나눈다.

| | 후보 | 참조 |
|---|---|---|
| 문장 1 | The cat sat on the mat. | The cat was sitting on the mat. |
| 문장 2 | It is raining, so take an umbrella with you. | It is raining so take an umbrella with you. |

공백으로만 나누면 「raining,」과 「raining」이 다른 단어가 되어 $p_1$이 13/15이고 BLEU는 0.5137이다. 소문자로 바꾸고 문장부호를 떼어 내면 「raining」이 참조와 맞고 떼어 낸 마침표 둘도 맞는 token이 되어 $p_1$이 16/18, BLEU는 0.6312다. 출력은 그대로인데 0.12가 달라졌다. 원래 BLEU는 precision 계산 전에 대소문자 통일만 text normalization으로 했다 [@Papineni2002]. Post는 점수를 공유할 때 WMT처럼 지표가 정한 참조 tokenization만 쓰자고 제안하고, 쓴 parameter를 기록한 version string을 함께 보고하는 SacreBLEU를 내놓았다 [@Post2018].

참조 수도 parameter다. BLEU의 parameter에는 참조 수, 참조가 여럿일 때 길이 penalty 계산, 최대 n-gram 길이, 0개 n-gram의 smoothing이 있다 [@Post2018]. WMT 2017 영어-핀란드어에서 online-B 시스템을 참조 하나로 채점하면 BLEU 22.04, 둘로 채점하면 25.25였다 [@Post2018]. 참조가 많을수록 맞을 n-gram의 후보가 늘기 때문이다.

### 4.6 약점: 뜻이 아니라 겹침을 센다

BLEU와 ROUGE는 단어가 겹치는지를 센다. 뜻이 같은지는 보지 않는다. `bleu_rouge.py`의 예 [5]에서 참조 「the movie was excellent」에 대해, 뜻이 같은 「the film was great」은 ROUGE-1이 0.5, bigram까지 본 BLEU($n_{\max} = 2$)가 0이다. 뜻이 반대인 「the movie was not excellent」는 ROUGE-1이 1.0, BLEU($n_{\max} = 2$)가 0.6325다. 예 [6]에서 참조 「the film was really great」을 하나 더하면 같은 후보의 BLEU($n_{\max} = 2$)가 0에서 0.8165로 오른다. 참조 하나만으로는 「같은 뜻의 다른 표현」을 알 길이 없다.

그래서 이 지표들은 답의 폭이 좁은 task(과제)에 맞는다. 번역과 요약은 출력이 입력에 묶여 있어 좋은 답들이 비슷한 단어를 쓴다. 이어 쓰기나 대화처럼 좋은 답이 여러 모양일 수 있는 task에서는 참조와 겹치지 않는 좋은 답이 낮은 점수를 받는다. 두 시스템의 BLEU 차이가 우연인지 보는 paired bootstrap은 [3.6장 §8.3](../part03-ml-basics/03-06-evaluation-design.md#83-두-모델의-차이)에서 보았다.

> **핵심** BLEU는 clip한 n-gram precision을 corpus에서 모아 기하 평균하고 brevity penalty를 곱한다. ROUGE-N은 참조 쪽 n-gram recall, ROUGE-L은 최장 공통 부분열의 F-measure다. 둘 다 뜻이 아니라 겹침을 세고, 단어로 나누는 규칙과 참조 수가 점수를 바꾼다. 문장 하나의 BLEU는 0이 되기 쉬워 smoothing이 필요하다.

## 5. benchmark 정답률

### 5.1 객관식을 log 확률로 채점하기

benchmark의 문항이 객관식이면 language model에게 답을 쓰게 하지 않고도 채점할 수 있다. 선택지마다 「질문 뒤에 이 선택지가 올 확률」을 재서 가장 큰 것을 모델의 답으로 본다. Biderman 등은 log-likelihood 기반 객관식 채점이 Brown 등의 방식대로 답 문자열마다 $\log P(a_i \mid x)$를 구해 가장 큰 것을 모델의 답으로 고른다고 쓴다 [@Biderman2024]. 선택지 $a_i$의 log 확률은 [7.3장 §1.3](07-03-decoding.md#13-응답의-sequence-log-확률)의 응답 sequence log 확률과 같은 꼴이다. 질문을 조건으로 선택지 token의 log 확률만 더한다.

lm-evaluation-harness의 `multiple_choice` task는 선택지마다 (문맥, `target_delimiter` + 선택지) 쌍의 log-likelihood를 요청한다 [@EleutherAI2026]. `target_delimiter`의 기본값은 공백 한 칸이다 [@EleutherAI2026]. `acc`는 log-likelihood가 가장 큰 선택지가 정답이면 1이다 [@EleutherAI2026].

문제는 길이다. log 확률은 모두 0 이하라 token이 많을수록 합이 내려간다. [7.3장 §3.4](07-03-decoding.md#34-length-normalization)에서 beam search(빔 서치)가 길이가 다른 열을 비교할 때 본 것과 같은 문제다. Biderman 등은 log-likelihood가 token log 확률의 합이라 답 길이가 다르면 length normalization(길이 정규화) 없는 채점이 짧은 답을 고르는 쪽으로 자주 기운다고 쓴다 [@Biderman2024]. normalization 방법으로는 token 길이로 나누기, tokenizer에 의존하지 않는 byte 길이로 나누기, 문맥 대신 빈 문자열이나 「Answer:」 같은 placeholder 문자열만 앞에 두고 잰 선택지의 log 확률을 빼기가 있다 [@Biderman2024]. 마지막 방법은 문맥이 그 선택지의 확률을 얼마나 올렸는지를 보는 것이라 pointwise mutual information(PMI, 점별 상호 정보량)의 한 형태로 볼 수 있다 [@Biderman2024]. GPT-3 논문은 대부분의 task에서 길이를 normalize하려고 token당 likelihood(가능도)를 비교했고, ARC·OpenBookQA·RACE에서는 문맥 뒤에 이어 붙인 답의 확률을 「Answer: 」 같은 일반 문자열 뒤에서 잰 같은 답의 확률로 나눴다 [@Brown2020]. lm-evaluation-harness v0.4.13의 `acc_norm`은 log-likelihood를 선택지 문자열의 Python 길이, 곧 글자 수(구분 공백 제외)로 나눈 값의 argmax로 채점한다 [@EleutherAI2026]. UTF-8 byte 수로 나누는 `acc_bytes`는 따로 있다 [@EleutherAI2026]. Biderman 등은 lm-evaluation-harness가 byte 길이 normalization을 `acc_norm`으로 제공한다고 적지만 [@Biderman2024], 이 장이 확인한 v0.4.13 소스에서는 글자 수였다. 영어 ASCII 선택지에서는 둘이 같다. `acc_mutual_info`는 선택지마다 $\log P(\text{선택지} \mid \text{문맥}) - \log P(\text{선택지})$로 고른다 [@EleutherAI2026].

한 문항에서 세 규칙을 비교한다. 정답은 가장 긴 넷째 선택지다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ctx = tok("Question: Why do people use umbrellas?\nAnswer:")["input_ids"]
for choice in ["to eat", "to sing", "to swim", "to stay dry when it rains outside"]:   # 정답은 넷째
    cont = tok(" " + choice)["input_ids"]                          # 구분 공백 + 선택지
    with torch.no_grad():
        logits = model(torch.tensor([ctx + cont])).logits[0]
    logp = torch.log_softmax(logits[len(ctx) - 1:-1], dim=-1)       # 선택지 token을 맞히는 위치
    ll = logp.gather(-1, torch.tensor(cont)[:, None]).sum().item()
    print(f"{choice!r:38} 합 {ll:7.2f}  token {len(cont)}개 평균 {ll / len(cont):6.2f}  "
          f"글자 {len(choice)}개 평균 {ll / len(choice):6.3f}")
```

```text
'to eat'                               합  -16.55  token 2개 평균  -8.28  글자 6개 평균 -2.758
'to sing'                              합  -16.83  token 2개 평균  -8.42  글자 7개 평균 -2.404
'to swim'                              합  -15.24  token 2개 평균  -7.62  글자 7개 평균 -2.177
'to stay dry when it rains outside'    합  -19.33  token 7개 평균  -2.76  글자 33개 평균 -0.586
```

합으로 고르면 「to swim」(−15.24)이 답이 된다. 정답은 token 7개라 각 token의 log 확률이 높아도 합이 −19.33으로 가장 낮다. token 수로 나누면 정답이 −2.76으로 다른 선택지(−7.62 이하)보다 훨씬 높고, 글자 수로 나눠도 정답이 가장 높다. 같은 확률에서 규칙만 바꿨는데 답이 바뀌었다. 이 문항은 §5.3의 30문항 가운데 11번이다.

### 5.2 생성형 채점: exact match

선택지 없이 답을 쓰게 하고, 쓴 답이 정답 문자열과 똑같은지 보는 채점도 있다. exact match다. GPT-3 논문은 자유 형식 completion task를 beam width(빔 너비) 4, length penalty $\alpha = 0.6$으로 생성하고 F1, BLEU, exact match 중 하나로 채점했다 [@Brown2020]. log 확률로 같은 것을 볼 수도 있다. Biderman 등은 exact match를 정답 문자열의 모든 token이 각 위치에서 argmax token과 같은지, 곧 greedy로 생성하면 그대로 나오는지로 설명한다 [@Biderman2024]. lm-evaluation-harness의 `multiple_choice`도 정답 선택지가 greedy decoding(탐욕 디코딩)으로 그대로 나오는지로 `exact_match`를 채점한다 [@EleutherAI2026]. 선택지 가운데 상대적으로 가장 그럴듯한지(`acc`)와, 모델이 혼자서 그 답을 그대로 쓸지(exact match)는 다른 질문이다.

### 5.3 측정: 직접 쓴 30문항

예제 폴더의 `multiple_choice.py`는 직접 쓴 영어 객관식 30문항(선택지 넷)을 SmolLM2로 채점한다. 이 문항은 benchmark가 아니다. 채점 규칙의 효과를 보이려고 정답 길이를 일부러 섞어 썼다. 10문항은 정답이 글자 수로 가장 짧은 선택지(S), 10문항은 가장 긴 선택지(L), 10문항은 그 사이(M)다. 질문은 「What color is the sky on a clear day?」처럼 쉬운 상식이고, 입력은 lm-evaluation-harness와 같은 꼴로 「Question: …\nAnswer:」 뒤에 공백 한 칸과 선택지를 붙인다. 선택지마다 따로 점수를 매기므로 선택지의 순서는 결과에 영향이 없다.

세 규칙은 합(`acc`), token 수로 나눈 평균, 글자 수로 나눈 평균(v0.4.13의 `acc_norm`)이다. 규칙 쌍마다 정답률 차이의 불확실성을 [3.6장 §8.3](../part03-ml-basics/03-06-evaluation-design.md#83-두-모델의-차이)의 paired bootstrap으로 잰다. 30문항에서 복원 추출로 30문항을 뽑아 두 규칙의 정답률을 같은 표본에서 계산하기를 1,000번 하고(seed 5), 차이의 2.5·97.5 percentile을 95% 구간으로 쓴다. Koehn도 test 문장을 복원 추출해 가상 test set을 여러 번(예: 1000번) 만들고, 매번 두 시스템의 지표를 함께 계산한다 [@Koehn2004].

**가설(실행 전에 정함).** H4: L 10문항에서는 합의 정답률이 글자 평균보다 낮고, S 10문항에서는 글자 평균 이상이다. 합이 짧은 답 쪽으로 기운다는 §5.1의 서술에서 세웠고, 이 문항으로 돌린 것은 이 확인 실행이 처음이다.

| 규칙 | 정답률(30문항) | S(정답이 가장 짧다) | L(정답이 가장 길다) | M |
|---|---|---|---|---|
| 합(`acc`) | 0.633 | 10/10 | 1/10 | 8/10 |
| token 수로 나눔 | 0.733 | 4/10 | 10/10 | 8/10 |
| 글자 수로 나눔(`acc_norm`) | 0.667 | 3/10 | 10/10 | 7/10 |
| exact match | 0.067 | | | |

| 규칙 쌍(앞 → 뒤) | 답이 바뀐 문항 | 앞만 맞힘 | 뒤만 맞힘 | 정답률 차이 | paired bootstrap 95% 구간 |
|---|---|---|---|---|---|
| 합 → token 평균 | 16 | 6 | 9 | +0.100 | −0.167 ~ +0.333 |
| 합 → 글자 평균 | 19 | 8 | 9 | +0.033 | −0.233 ~ +0.300 |
| token 평균 → 글자 평균 | 4 | 2 | 0 | −0.067 | −0.167 ~ 0.000 |

![채점 규칙별 맞힌 수와 규칙 쌍의 정답률 차이](../figures/07-04-scoring.svg)

그림: 위는 규칙마다 맞힌 문항 수를 그룹(S·L·M)별로 쌓은 것이다. 아래는 규칙 쌍의 정답률 차이(점)와 paired bootstrap 95% 구간(선)이다.

**판정.** L 10문항에서 합은 1문항, 글자 평균은 10문항을 맞혔다. S 10문항에서 합은 10문항, 글자 평균은 3문항을 맞혔다. H4가 성립했다. 같은 스크립트를 새 프로세스로 한 번 더 돌린 출력은 처음과 같았다.

규칙이 바뀌면 답이 많이 바뀌었다. 합과 글자 평균 사이에서 30문항 가운데 19문항의 답이 달랐다. 그런데 전체 정답률은 0.633과 0.667로 거의 같다. 합이 S에서 얻은 것을 L에서 잃고, 글자 평균은 그 반대였기 때문이다. 문항의 정답 길이 구성이 다르면, 예를 들어 L 같은 문항이 많은 문항 묶음이라면 같은 모델의 정답률이 규칙에 따라 크게 갈린다. 정답률 하나만 보고는 이것이 보이지 않는다.

**결론에 구간이 들어간다.** 세 쌍 모두 95% 구간이 0을 포함한다. 다만 token 평균 → 글자 평균은 맞고 틀림이 갈린 문항이 2개뿐이고 둘 다 token 평균이 맞혀, 어떤 bootstrap 표본에서도 차이가 0보다 클 수 없어 구간의 상한이 0에 닿았다. 합 → token 평균은 정답률이 0.100 올랐지만 구간이 −0.167~+0.333이다. 30문항에서는 한 문항이 0.033이라, 두 규칙이 다르게 맞힌 15문항(6과 9)의 흔들림이 구간을 넓힌다. 그래서 이 측정이 말하는 것은 「규칙에 따라 어느 문항을 맞히는지가 크게 바뀐다」이고, 「어느 규칙이 더 정확하다」는 이 30문항으로 말할 수 없다. exact match는 2문항뿐이었다. 정답 선택지가 다른 선택지보다 그럴듯해도, 모델이 「Answer:」 뒤에 그 글을 그대로 쓰는 경우는 드물었다. 135M base model(베이스 모델)이고, 문항이 쉬운 영어 상식이라는 조건의 결과다.

### 5.4 실제 benchmark

실제 benchmark는 문항이 훨씬 많고, 무엇을 재는지와 채점 방식이 정해져 있다. Hendrycks 등의 MMLU는 인문·사회·과학 등 57개 task의 객관식 문항 15,908개로, 과목당 5문항의 few-shot development set, 1,540문항의 validation set(검증 세트), 14,079문항의 test set으로 나뉜다 [@Hendrycks2021]. 나눈 부분을 더하면 57 × 5 + 1,540 + 14,079 = 15,904로, 원 논문이 적은 총수와 4 다르다. 선택지가 넷이라 무작위로 고를 때의 accuracy(정확도)는 25%다 [@Hendrycks2021]. 평가 prompt는 「The following are multiple choice questions (with answers) about [subject].」로 시작해 few-shot이면 답이 달린 예를 최대 5개 붙이고 「Answer: 」로 끝낸 뒤, token "A"·"B"·"C"·"D"의 확률 중 가장 큰 것을 예측으로 삼는다 [@Hendrycks2021]. 선택지 글 전체가 아니라 기호 하나의 확률로 고르므로, §5.3의 길이 문제는 이 방식에는 생기지 않는다.

Zellers 등의 HellaSwag는 사건 설명이 주어졌을 때 가장 그럴듯한 다음 내용을 고르는 상식 natural language inference(자연어 추론) task다 [@Zellers2019]. 오답 선택지는 Adversarial Filtering으로 만든다. 기계가 생성한 다음 내용과 실제 다음 내용을 가려내는 discriminator(판별기) 여럿이 생성된 오답 가운데 가려내기 어려운 것을 반복해 고른다 [@Zellers2019]. 7만 문항이고 사람의 accuracy는 95.6%다 [@Zellers2019]. 선택지가 이어질 내용의 글이라 선택지마다 길이가 다를 수 있고, 그러면 §5.1의 normalization이 점수를 바꿀 수 있다.

prompt 형식도 점수를 바꾼다. Biderman 등은 prompt 문자열이 공백 하나까지도 성능을 크게 바꿀 수 있고 few-shot 예의 선택도 성능을 바꾸며, ARC·MMLU에서 흔한 두 prompt 형식 사이에 점수가 크게(일부는 20%p 넘게) 달라졌고 가장 좋은 형식이 모델마다 달랐다고 보고한다 [@Biderman2024]. 평가 방법의 중요한 세부가 대부분의 논문에 충분히 보고되지 않으며, 전체 prompt 공개는 재현에 필요하지만 충분하지 않다고도 쓴다 [@Biderman2024]. prompt와 few-shot은 9.2장에서, benchmark 수치를 읽는 법은 12.1장에서 본다.

> **핵심** 객관식 정답률은 채점 규칙(log 확률 합, token·글자·byte로 나눈 평균, 기호 하나의 확률), prompt 형식, shot 수에 달려 있다. log 확률 합은 짧은 선택지 쪽으로 기운다. 문항이 적으면 규칙 사이의 차이도 구간이 넓어 결론을 내기 어렵다.

## 6. human evaluation과 LLM 평가

### 6.1 human evaluation

대화나 글쓰기처럼 좋은 답이 하나로 정해지지 않는 곳에서는 사람이 답을 읽고 판단한다. 이것이 human evaluation이다. Clark 등은 자연어 생성에서 human evaluation이 보통 gold standard로 여겨진다고 쓴다 [@Clark2021]. 방식은 크게 둘이다. 답 하나에 점수를 매기는 절대 평가와, 두 답을 나란히 놓고 나은 쪽을 고르는 비교 평가다. 어느 쪽이든 먼저 기준을 글로 적는다. 「정확한가」「지시를 따랐나」「해로운 내용이 없나」처럼 무엇을 보는지가 정해져야 평가자끼리 같은 것을 판단한다.

평가자끼리 얼마나 같은 판단을 하는지는 [3.6장 §3](../part03-ml-basics/03-06-evaluation-design.md#3-기준-label-사람이-붙인-정답)의 inter-annotator agreement(평가자 간 일치도)로 잰다. 연구 사이에 비교할 수 있는 일치도를 얻으려면 관측 agreement를 우연 일치로 보정해야 한다 [@Artstein2008]. 그런 보정을 한 일치도 지표의 하나가 [3.6장 §3.2](../part03-ml-basics/03-06-evaluation-design.md#32-일치-비율과-우연)의 Cohen's kappa(코헨 카파)다. 사람이라고 언제나 믿을 만한 것도 아니다. Clark 등의 실험에서 훈련받지 않은 비전문가 평가자는 GPT-3가 쓴 글과 사람이 쓴 글을 무작위 수준으로만 구별했고, 짧은 훈련으로도 accuracy가 최대 55%에 그쳐 이야기·뉴스·요리법 세 영역에서 유의하게 나아지지 않았다 [@Clark2021].

### 6.2 두 답 비교를 모은 순위

비교 평가를 많이 모으면 모델의 순위를 만들 수 있다. Chatbot Arena에서는 사용자가 질문하면 익명의 두 LLM이 답하고, 사용자가 더 나은 답에 투표한 뒤에야 모델 이름이 드러난다 [@Chiang2024]. 입력 prompt를 미리 정하지 않아 사용자가 아무 prompt나 넣는다 [@Chiang2024]. 투표를 순위로 바꿀 때는 Bradley-Terry model을 쓴다 [@Chiang2024]. 이것은 모델마다 coefficient(계수) 하나를 두고 한 모델이 다른 모델을 이길 확률을 두 coefficient 차이에 sigmoid(시그모이드)를 씌운 값으로 둔 뒤, 투표 결과에 가장 잘 맞는 coefficient를 추정한다 [@Chiang2024]. Chatbot Arena는 통계적 추정에 더 낫다는 이유로 이전에 쓰던 Elo 점수 대신 이 coefficient로 순위를 낸다 [@Chiang2024]. 2024년 논문 기준으로 약 9만 명의 사용자에게서 24만 표 넘게 모았고 [@Chiang2024], crowdsourcing으로 모은 투표는 전문가 평가자의 투표와 잘 일치했다 [@Chiang2024]. 정해진 문항이 없으므로 「사람들이 실제로 묻는 것」에서의 선호를 재지만, 어떤 질문이 들어왔는지와 투표한 사람이 누구인지가 순위에 섞인다.

### 6.3 LLM-as-a-judge

사람 대신 강한 language model에게 답을 읽고 판단하게 하는 것이 LLM-as-a-judge다. Zheng 등은 그 방식을 셋으로 나눈다. 두 답 중 나은 쪽을 고르는 pairwise comparison, 답 하나에 점수를 주는 single answer grading, 참조 풀이를 함께 주는 reference-guided grading이다 [@Zheng2023]. pairwise comparison은 비교할 쌍이 모델 수의 제곱으로 늘어 확장성이 떨어질 수 있고, single answer grading은 미세한 차이를 가리지 못할 수 있으며 judge 모델이 바뀌면 절대 점수가 상대 결과보다 더 흔들리기 쉽다 [@Zheng2023].

사람 판단과 얼마나 맞느냐가 이 방법의 근거다. Zheng 등의 MT-bench 평가는 80개 질문에 여섯 모델의 답을 만들어 LLM judge가 모든 쌍을 판정하게 했고, 주로 대학원생인 전문가 수준 사람 평가자 58명이 약 3천 표를 냈다 [@Zheng2023]. 두 종류 judge 사이의 agreement는 각 종류에서 무작위로 고른 (같지 않은) 개인 둘이 무작위로 고른 질문에서 같은 판정을 낼 확률로 정의했다 [@Zheng2023]. 무승부를 뺀 설정에서 GPT-4와 사람의 agreement는 85%로 사람끼리의 81%보다 높았다 [@Zheng2023]. 이 agreement는 비교하는 두 모델의 성능 차이가 클수록 70%에서 거의 100%까지 높아졌다 [@Zheng2023]. 차이가 뚜렷한 쌍은 누가 판단해도 같고, 비슷한 쌍에서 judge와 사람이 갈린다.

[3.6장 §4](../part03-ml-basics/03-06-evaluation-design.md#4-기준-label을-모델이-만들었다면)에서 모델이 만든 기준 label로 잰 점수는 그 모델과의 agreement라는 것을 보았다. LLM-as-a-judge의 점수도 같다. judge가 높은 점수를 줬다는 것은 「이 judge가 좋다고 본다」이고, 사람 판단과의 일치는 위처럼 따로 재야 알 수 있다. 이 장은 SmolLM2로 judge를 재현하지 않는다. 135M base model은 지시를 따르도록 학습하지 않아, 기준을 읽고 판정을 내는 judge 역할을 시험할 수준이 아니기 때문이다.

### 6.4 judge의 bias

Zheng 등은 LLM judge의 bias 셋을 쟀다.

- **position bias.** 특정 위치의 답을 선호하는 경향이다. 비슷한 두 답으로 시험했을 때 세 LLM judge 모두 강한 position bias를 보였고 대부분 첫 위치를 선호했으며, 순서를 바꿔도 같은 판정을 낸 비율이 60%를 넘은 것은 GPT-4뿐이었다 [@Zheng2023]. 이 시험은 MT-bench 첫 turn 질문에 GPT-3.5가 temperature(온도) 0.7로 두 번 만든 비슷한 답을 쓴 것이다 [@Zheng2023].
- **verbosity bias.** 더 명확하거나 정확하지 않아도 길고 장황한 답을 선호하는 경향이다. 목록을 새 정보 없이 바꿔 써 앞에 덧붙이는 공격에 모든 LLM judge가 넘어갈 수 있었고, GPT-4가 가장 잘 버텼다 [@Zheng2023].
- **self-enhancement bias.** judge가 자기가 만든 답을 선호하는 효과다. 사람 판정에 비해 GPT-4는 자기 답의 승률을 10%, Claude-v1은 25% 높게 주었다 [@Zheng2023]. 그러나 두 judge는 다른 모델의 답도 선호했고, GPT-3.5는 자기 답을 선호하지 않았다 [@Zheng2023]. 데이터가 적고 차이가 작아 Zheng 등은 이 bias가 있는지 판단할 수 없었다 [@Zheng2023].

LLM judge는 수학·reasoning 문제 채점에도 약하고, GPT-4가 따로 물으면 풀 수 있는 기초 수학 문제에서도 주어진 답에 끌려 잘못 판정한 예가 있다 [@Zheng2023].

자기 답 선호는 다른 연구가 더 직접 쟀다. Panickssery 등은 self-preference를 사람 평가자가 같은 품질로 보는데도 LLM 평가자가 자기 출력에 다른 출력보다 높은 점수를 주는 bias로 정의한다 [@Panickssery2024]. 요약 task의 두 dataset(XSUM, CNN/DailyMail)에서 GPT-3.5 Turbo, GPT-4, Llama 2는 자기가 쓴 요약을 다른 LLM이나 사람의 요약보다 지나치게 선호했다 [@Panickssery2024]. human evaluation에서 세 LLM 요약의 품질 차이는 LLM이 보인 self-preference보다 훨씬 작았다 [@Panickssery2024]. 세 평가 모델 모두 position bias도 보여, 선택지 순서를 뒤집으면 GPT-4·GPT-3.5·Llama가 각각 25%·58%·89%의 비율로 선호를 뒤집었다 [@Panickssery2024]. 저자들은 이 연구가 요약 task 하나에서만 실험했다고 한계를 밝히고 [@Panickssery2024], 모델 기반 benchmark에서 어떤 모델의 점수가 단지 평가 모델과 비슷하다는 이유로 부풀 수 있다고 논의한다 [@Panickssery2024]. 이 마지막 문장은 위험으로 제시한 것이고, 그들이 잰 것은 self-preference다.

bias를 줄이는 방법도 판단 절차에 넣는다. Zheng 등은 position bias의 보수적 대처로 두 답의 순서를 바꿔 judge를 두 번 부르고, 두 순서 모두에서 이긴 답만 이긴 것으로 하며 결과가 엇갈리면 무승부로 한다 [@Zheng2023]. few-shot judge는 GPT-4의 순서 일관성을 65.0%에서 77.5%로 높였지만, 일관성이 높다고 정확하다는 뜻은 아니다 [@Zheng2023]. 답을 만든 모델과 같은 계열의 judge를 쓰지 않는 것, 길이가 다른 답을 비교할 때 길이를 함께 보고하는 것도 위의 bias에서 바로 나오는 주의다.

> **핵심** human evaluation은 기준을 글로 정하고 평가자 사이의 일치도를 함께 보고한다. LLM-as-a-judge의 점수는 judge와의 agreement이고, 사람과의 일치는 따로 재야 한다. judge에는 위치·길이·자기 답 쪽의 bias가 있으므로 순서를 바꿔 두 번 판단하고, judge와 답을 만든 모델을 밝힌다.

## 7. 평가 수치를 읽고 쓰기

### 7.1 함께 밝힐 것

[6.6장 §6.1](../part06-computer-vision/06-06-detection-evaluation.md#61-함께-밝힐-것)이 object detection(객체 검출)의 average precision(AP, 평균 정밀도)에 대해 한 정리를 language model에 옮긴다. 같은 모델의 같은 능력도 아래 칸이 바뀌면 숫자가 바뀐다.

| 지표 | 함께 밝힐 것 | 이 장에서 바꿔 본 것 |
|---|---|---|
| perplexity | tokenizer, 단위(token·word·byte), window·stride와 첫 token 처리, 평가 글과 preprocessing | window·stride 셋에서 전체 6.543~4.572. window 1,024 stride 256의 token당 한국어 3.260·영어 37.245, bits per byte 1.415·1.199 |
| BLEU·ROUGE | 단어로 나누는 규칙과 normalization, 참조 수, 최대 n-gram, smoothing, corpus 단위인지 문장 단위인지, 구현 | 나누는 규칙 둘에서 0.5137·0.6312, 참조 1·2개에서 0·0.8165 |
| 정답률 | 채점 규칙(합·normalization·기호 하나), prompt 형식, shot 수, 문항 수와 구간 | 규칙 셋에서 0.633·0.733·0.667, 차이의 95% 구간이 모두 0을 포함 |
| 사람·LLM 평가 | 기준, 판단자(사람 수, judge 모델), 절대·비교, 순서를 바꿨는지, 일치도 | 출처로만 |

### 7.2 이 장이 직접 보인 범위

| 범위 | 이 장에서 |
|---|---|
| PyTorch와 transformers로 직접 보인 것 | perplexity 정의와 직접 구현(labels=ids와 비교), Markov 원천에서의 확인, window·stride·단위에 따른 SmolLM2 perplexity, BLEU·ROUGE 직접 구현과 손 계산, 객관식 세 규칙과 paired bootstrap |
| 출처로만 다룬 것 | MMLU·HellaSwag의 구성과 채점, prompt 형식의 효과, human evaluation의 신뢰도, Chatbot Arena, LLM-as-a-judge의 일치도와 bias, contamination의 측정 |

출처로만 다룬 것은 이 책의 코드로 재현하지 않았으므로, 그 수치는 원 논문의 모델·데이터·조건에서 나온 것으로 읽는다. 공개 leaderboard의 수치를 내 문제의 목표로 쓰는 일은 12.1장에서, 학습 중 perplexity를 쓰는 일은 [8.6장](../part08-pretraining/08-06-build-small-gpt.md#7-크기와-학습량-비교)과 12.5장에서 다시 만난다.

> **핵심** 평가 수치는 그것을 만든 규칙과 함께 쓴다. perplexity는 tokenizer·단위·window, BLEU·ROUGE는 tokenization·참조 수, 정답률은 채점 규칙·prompt·문항 수와 구간, 판단 평가는 기준·판단자·순서다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| perplexity와 loss | language model의 loss가 평균 NLL(nat)이면 perplexity는 그 exp다. loss 2.0은 perplexity 약 7.4다 |
| token당 perplexity와 word당 perplexity | 같은 NLL 합을 token 수로 나누느냐 단어 수로 나누느냐다. 단어가 token보다 적으면 word당 값이 더 크다 |
| perplexity와 bits per byte | perplexity는 token당 평균 NLL의 exp, bits per byte는 NLL 합을 UTF-8 byte 수와 ln 2로 나눈 값이다. tokenizer가 다르면 bits per byte로 비교한다 |
| 평가의 sliding window와 sliding window attention | 평가의 sliding window는 perplexity를 잴 때 window를 stride만큼 겹쳐 옮기며 새로 들어온 token만 점수에 넣는 규칙이고, 모델은 그대로다. sliding window attention은 attention이 각 token 주변의 고정 크기 window 안만 보도록 줄인 구조다([7.5장 §7.2](07-05-modern-llm-architecture.md#72-구조로-다루는-방법들)) |
| perplexity와 생성 품질 | perplexity는 주어진 글에 준 확률이다. 모델이 직접 쓴 글이 좋은지는 따로 재야 한다. 확률이 높은 글만 고르면 반복이 늘 수 있다([7.3장 §6](07-03-decoding.md#6-측정-방법마다-반복과-다양성)) |
| BLEU와 precision | BLEU의 $p_n$은 clip한 n-gram precision이고, BLEU는 그 기하 평균에 brevity penalty를 곱한 것이다 |
| ROUGE와 recall | ROUGE-N은 참조 쪽 n-gram recall이다. ROUGE-L은 LCS의 recall·precision으로 만든 F-measure다 |
| corpus BLEU와 문장 BLEU | corpus BLEU는 n-gram 수와 길이를 corpus 전체에서 모은 뒤 한 번 계산한다. 문장 BLEU를 평균한 것과 다르고, 문장 하나는 $p_4 = 0$으로 0이 되기 쉽다 |
| `acc`와 `acc_norm` | `acc`는 log 확률 합의 argmax, `acc_norm`은 길이(lm-evaluation-harness v0.4.13에서는 글자 수)로 나눈 값의 argmax다 |
| benchmark와 test set | benchmark는 여러 모델을 같은 데이터와 지표로 비교하도록 공개한 평가 set이다. 공개되어 오래 쓰일수록 학습 데이터에 섞이거나 고르는 데 쓰여 낙관적이 될 수 있다 |
| LLM-as-a-judge와 reward model(보상 모델) | LLM-as-a-judge는 평가하려고 language model에게 판단을 시키는 것이다. reward model은 답에 점수를 매기도록 따로 학습해 reinforcement learning from human feedback(RLHF)의 학습 신호로 쓰는 모델이다(10.4장) |
| human evaluation의 일치도와 정답률 | 일치도는 평가자끼리 같은 판단을 하는 정도다. 높아도 그 판단이 옳다는 보장은 아니다 |

## 정리

- language model의 평가는 정답 글에 준 확률(perplexity), 참조 글과의 겹침(BLEU·ROUGE), 문항 정답률(benchmark), 사람이나 모델의 판단(human evaluation, LLM-as-a-judge)으로 나뉜다. 무엇과 비교하느냐가 점수의 뜻을 정한다.
- perplexity는 token마다 정답 token에 준 확률의 평균 NLL을 exp한 값이고, cross-entropy의 exp다. 모든 token에 $1/K$를 주면 $K$라 평균 선택지 수로 읽는다. 정답 distribution을 아는 Markov 원천에서 참 모델의 perplexity는 exp(entropy rate)와 맞았고, bigram·unigram은 참 모델보다 높았다.
- transformers의 `labels=ids` loss는 안에서 labels를 한 칸 밀어 둘째 token부터 $T - 1$개의 평균 NLL을 낸다. 직접 모은 log 확률과 같은 값이다. 첫 token은 점수에 들어가지 않는다.
- perplexity는 tokenizer·단위·window·stride·평가 글이 같을 때만 비교한다. 책 원고에서 SmolLM2의 perplexity는 window 설정에 따라 6.543~4.572였고, 한국어 token과 영어 token의 token당 값은 11~38배 달랐지만 bits per byte는 비슷했다.
- BLEU는 clip한 n-gram precision의 기하 평균에 brevity penalty를 곱하고, ROUGE는 참조 쪽 recall이다. 둘 다 뜻이 아니라 겹침을 세며, 단어로 나누는 규칙과 참조 수가 점수를 바꾼다.
- 객관식 정답률은 채점 규칙에 달려 있다. log 확률 합은 짧은 선택지로 기운다. 정답 길이를 일부러 섞어 쓴 30문항에서 규칙에 따라 19문항까지 답이 바뀌었지만, 30문항으로는 정답률 차이의 구간이 넓어 어느 규칙이 낫다고 말할 수 없었다.
- human evaluation은 기준과 일치도를, LLM-as-a-judge는 judge 모델과 순서 처리를 함께 밝힌다. judge의 점수는 judge와의 agreement이고 위치·길이·자기 답 쪽 bias가 있다.

## 확인 문제

1. 모델이 정답 token 넷에 0.5, 0.25, 0.25, 0.125를 줬다. perplexity를 구하라. 평균 bit로 바꾸면 얼마인가?
2. vocabulary가 32,000개인 모델 A와 100,000개인 모델 B가 같은 글에서 token당 perplexity 8과 12를 받았다. A가 낫다고 말할 수 있나? 비교하려면 무엇을 재야 하나?
3. 후보 「the dog ran in the park」, 참조 「the dog played in the park」로 $n_{\max} = 2$인 BLEU($w_1 = w_2 = 1/2$)를 손으로 구하라.
4. 객관식에서 log 확률 합으로 답을 고르면 짧은 선택지에 유리한 까닭은 무엇인가? 이것을 막는 방법 두 가지를 들라.
5. 어떤 모델이 LLM judge에게서 높은 점수를 받았다. 이것이 뜻하는 것과 뜻하지 않는 것을 말하라.

<details>
<summary>답</summary>

1. NLL은 $\log 2$, $\log 4$, $\log 4$, $\log 8$이고 평균은 $2 \log 2 \approx 1.386$ nat이다. perplexity는 $e^{2 \log 2} = 4$다. bit로는 1, 2, 2, 3의 평균 2 bit이고 $2^2 = 4$로 같다. 확률의 기하 평균 $(0.5 \cdot 0.25 \cdot 0.25 \cdot 0.125)^{1/4} = 1/4$의 역수로도 4다.
2. 말할 수 없다. vocabulary가 다르면 같은 글이 다른 수의 token으로 나뉘고 token 하나가 담는 글의 양이 달라, token당 perplexity의 분모가 다르다. 같은 평가 글에서 NLL 합을 구하고 UTF-8 byte 수로 나눈 bits per byte(또는 같은 규칙으로 센 단어 수로 나눈 word 단위 perplexity)로 비교한다. window·stride와 첫 token 처리도 맞춘다.
3. unigram은 the(2)·dog·in·park가 맞고 ran이 틀려 $p_1 = 5/6$이다. bigram은 the dog·in the·the park가 맞고 dog ran·ran in이 틀려 $p_2 = 3/5$이다. 길이가 6으로 같아 BP = 1이다.

    $$\mathrm{BLEU} = \sqrt{\frac{5}{6} \cdot \frac{3}{5}} = \sqrt{0.5} \approx 0.707$$

4. 선택지의 log 확률은 token마다의 log 확률을 더한 것이고, 각 항은 0 이하다. token이 많은 선택지일수록 음수가 더 많이 더해져 합이 내려간다. 막는 방법은 token 수로 나누기, 글자 수로 나누기(v0.4.13의 `acc_norm`)나 byte 수로 나누기(`acc_bytes`), 문맥 없이 잰 log 확률 $\log P(\text{선택지})$를 빼기(pointwise mutual information), 또는 MMLU처럼 선택지에 붙인 기호 하나의 확률로 고르기다.
5. 뜻하는 것: 그 judge가 정해진 기준과 prompt로 판단했을 때 이 모델의 답을 좋게 본다는 것, 곧 judge와의 agreement다. 뜻하지 않는 것: 사람도 같은 판단을 한다는 것(사람과의 일치는 따로 재야 한다), 답이 사실로 맞다는 것(judge는 수학·reasoning 채점에 약할 수 있다), 공정한 비교라는 것(judge에는 위치·길이·자기 답 쪽의 bias가 있을 수 있다). 순서를 바꿔 두 번 판단했는지, judge와 답을 만든 모델이 같은 계열인지, 답의 길이가 어땠는지를 함께 봐야 한다.

</details>

## 더 읽을거리

- [@HuggingFace2026x] Transformers 문서 「Perplexity of fixed-length models」. 겹치지 않는 window와 sliding window의 차이를 GPT-2로 보이고, labels를 -100으로 가려 문맥만 주는 코드가 있다.
- [@Gao2020] §3.1. bits per byte를 선호하는 까닭과 token당 loss에서 바꾸는 식을 준다.
- [@Papineni2002] §2. modified n-gram precision, corpus 단위 계산, brevity penalty를 예와 함께 정의한다.
- [@Lin2004] §2·§3. ROUGE-N과 LCS 기반 ROUGE-L을 정의한다.
- [@Post2018] BLEU가 parameter가 있는 지표라는 것과, tokenization 차이가 점수를 얼마나 바꾸는지를 보인다.
- [@Biderman2024] 부록 B. 객관식 log-likelihood 채점, length normalization, exact match, perplexity의 tokenization과 sliding window를 한곳에 정리한다.
- [@Zheng2023] §3·§4. LLM-as-a-judge의 세 방식, bias와 대처, 사람 판단과의 agreement를 잰다.
- [@Panickssery2024] LLM 평가자의 self-preference를 정의하고 요약 task에서 잰다.
