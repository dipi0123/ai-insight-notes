# 7.3 decoding: 다음 token을 고르는 방법

> **수준** L3 · **선수** [7.2 LLM이 글을 만드는 과정](07-02-llm-generation.md) · **이 장의 질문** greedy·beam search·temperature·top-p는 출력을 어떻게 바꾸나?

## 한눈에

- decoding(디코딩)은 language model(언어 모델)이 낸 다음 token(토큰)의 distribution(분포)에서 token 하나를 고르는 규칙이다. 모델과 weight(가중치)는 그대로 두고 규칙만 바꿔도 출력이 달라진다. 규칙은 두 종류다. 확률이 높은 열을 찾는 search(탐색)와, distribution에서 무작위로 뽑는 sampling(샘플링)이다.
- greedy decoding(탐욕 디코딩)은 매 step 확률이 가장 큰 token을 고른다. 손으로 지은 트리에서 greedy가 고른 열의 확률은 0.20인데, 첫 token의 확률이 더 작은 열이 0.36이었다. beam search(빔 서치)는 부분 열 $B$개를 들고 가며 이런 열을 찾는다. 그래도 가장 그럴듯한 열을 보장하지 않는다. SmolLM2-135M의 한 prompt(프롬프트)에서는 beam 4가 greedy보다 확률이 낮은 열을 냈다.
- temperature(온도) $\tau$는 logit(로짓)을 나눠 distribution의 모양을 바꾼다. top-k sampling은 확률이 큰 $k$개만, top-p sampling(nucleus sampling)은 누적 확률이 $p$에 닿는 가장 작은 집합만 남기고 뽑는다. 6-token distribution에서 top-k 3은 언제나 3개를 남겼고, top-p 0.9는 $\tau$에 따라 3·4·5개를 남겼다.
- SmolLM2에서 prompt 다섯, 새 token 64개로 재면 greedy와 beam 4의 rep-4(같은 4-gram의 반복 비율)는 0.570·0.413, sampling 네 조건은 0.000~0.030이었다. 원래 모델 distribution으로 매긴 응답 token당 평균 log 확률은 beam 4가 −0.582로 가장 높고, 자르지 않은 $\tau = 1$이 −3.312~−2.821로 가장 낮았다. 확률이 높은 글일수록 반복이 많았다. 이 결과는 이 135M 영어 모델과 이 prompt 다섯의 경향이다.

## 1. 고르는 규칙의 두 종류

### 1.1 distribution을 token 하나로

[7.2장 §1.2](07-02-llm-generation.md#12-글이-logits가-되는-길)에서 SmolLM2-135M은 마지막 위치에서 vocabulary(어휘) 49,152개 전체에 확률을 냈다. 「The capital of France is」 뒤의 다음 token은 `' the'`가 0.262, `' Paris'`가 0.094였다. 생성 루프는 이 distribution에서 token 하나를 골라 열에 붙이고 다시 넣는다([7.2장 §2.1](07-02-llm-generation.md#21-고르고-붙이고-다시-넣는다)). 이 「고른다」를 정하는 규칙이 decoding이다.

decoding은 모델의 일부가 아니다. 같은 모델, 같은 weight, 같은 prompt에서도 규칙을 바꾸면 다른 글이 나온다. 그래서 생성 결과를 보고할 때는 모델과 함께 decoding 규칙과 그 설정을 적어야 한다.

> **주의** 이름이 비슷한 네 말을 가른다. decoder(디코더)는 모델 구조의 한 부분이다([5.7장 §3](../part05-architectures/05-07-encoder-decoder.md#3-decoder-only-gpt형)). 7.2장의 decode 단계는 prefill 뒤에 새 token을 하나씩 넣는 생성의 둘째 단계다([7.2장 §3.3](07-02-llm-generation.md#33-prefill과-decode)). tokenizer(토크나이저)의 decode는 token id(토큰 ID) 열을 다시 글로 되돌리는 일이다([7.1장 §2.1](07-01-tokenization.md#21-네-단계)). 이 장의 코드가 부르는 `tok.decode`가 이것이다. 이 장의 decoding은 decode 단계의 매 step에서 distribution으로부터 token을 고르는 규칙이다.

### 1.2 search와 sampling

규칙은 두 종류로 나뉜다.

| 종류 | 무엇을 하나 | 이 장의 방법 | 같은 prompt를 다시 넣으면 |
|---|---|---|---|
| search | 확률이 높은 열을 찾는다 | greedy decoding, beam search | 같은 열이 나온다 |
| sampling | distribution에서 무작위로 뽑는다 | temperature, top-k, top-p | seed(시드)가 다르면 다른 열이 나올 수 있다 |

search 쪽의 이상은 열 전체의 확률이 가장 큰 열을 찾는 것이다. 그런데 이것은 현실적인 계산으로는 정확히 풀 수 없다. 새 token $N$개의 열은 $V^N$가지다. SmolLM2에서 새 token 20개만 해도 $49{,}152^{20}$가지이고, 아래 블록이 셈한 대로 94자리 수다. Holtzman 등은 recurrent neural network(RNN, 순환 신경망)·Transformer language model에서 argmax 열을 정확히 찾는 일이 다룰 수 없을 만큼 어려워 흔히 beam search를 쓴다고 정리한다 [@Holtzman2020]. Welleck 등도 prefix가 주어질 때 최적의 이어 쓰기를 찾는 일은 다룰 수 없어, 근사적인 결정적·확률적 decoding을 쓴다고 쓴다 [@Welleck2019]. greedy와 beam search는 이 search의 근사다.

### 1.3 응답의 sequence log 확률

방법을 비교하려면 「이 열이 모델에게 얼마나 그럴듯한가」를 재는 값이 필요하다. prompt $x$를 조건으로 응답 $y = (y_1, \dots, y_N)$의 log 확률을 더한 값을 쓴다.

$$\log p_\theta(y \mid x) = \sum_{t=1}^{N} \log p_\theta(y_t \mid x, y_{<t})$$

$y_t$는 응답의 $t$번째 token, $y_{<t}$는 그 앞의 응답 token이다. $p_\theta$는 모델이 정한 확률이다. [7.2장 §1.1](07-02-llm-generation.md#11-생성은-chain-rule-of-probability를-왼쪽부터-채우는-것)의 chain rule of probability(확률의 연쇄 법칙)와 같은 분해이고, 다른 점은 prompt token의 확률을 더하지 않는다는 것뿐이다. 확률을 곱하면 금방 0에 가까워지므로 [2.3장 §6](../part02-math-and-tools/02-03-probability-statistics.md#6-exp와-log)대로 log 확률을 더한다. 이 값을 응답 token 수 $N$으로 나누면 token당 평균 log 확률이 된다. 이 장에서 「sequence(시퀀스) log 확률」은 이 조건부 합을 가리킨다. 9.3장의 supervised fine-tuning(SFT, 지도 파인튜닝), 10부의 preference learning(선호 학습)과 12.6장이 같은 꼴을 쓴다.

계산은 forward pass(순전파) 한 번이다. prompt와 응답을 이어 넣으면 각 위치의 logits가 그다음 위치 token의 distribution이므로 응답 token을 맞히는 위치는 prompt의 마지막 위치부터 응답의 끝에서 둘째 위치까지다.

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
print(f"새 token 20개의 열: 10의 {20 * math.log10(model.config.vocab_size):.1f}제곱가지")
x = tok("The capital of France is", return_tensors="pt")["input_ids"][0]   # prompt (T0,)
for text in [" Paris.", " the capital of the country."]:
    y = tok(text, return_tensors="pt")["input_ids"][0]                      # 응답 (N,)
    with torch.no_grad():
        logits = model(torch.cat([x, y])[None]).logits[0]                   # (T0 + N, V)
    logp = torch.log_softmax(logits[len(x) - 1:-1], dim=-1)                 # 응답 token을 맞히는 위치들
    lp = logp.gather(-1, y[:, None])[:, 0]                                  # log p(y_t | x, y_<t)
    print(repr(text), len(y), [round(v, 3) for v in lp.tolist()])
    print("   합", round(lp.sum().item(), 3), "token당 평균", round(lp.mean().item(), 3))
```

```text
새 token 20개의 열: 10의 93.8제곱가지
' Paris.' 2 [-2.366, -0.865]
   합 -3.231 token당 평균 -1.616
' the capital of the country.' 6 [-1.341, -2.437, -0.279, -0.743, -2.167, -1.065]
   합 -8.032 token당 평균 -1.339
```

이 장의 SmolLM2 블록은 7.2장과 같은 revision을 float32로 불러오고, 캐시만 읽도록 `HF_HUB_OFFLINE=1`을 붙여 돌렸다. `' Paris'`의 log 확률 −2.366은 [7.2장 §1.2](07-02-llm-generation.md#12-글이-logits가-되는-길)의 값과 같다. 두 응답을 비교하면 sequence log 확률의 성질 하나가 보인다. token마다의 평균은 긴 응답이 −1.339로 더 높지만, 합은 짧은 응답이 −3.231로 더 높다. log 확률은 모두 0 이하라 token이 늘수록 합이 내려가기 때문이다. 그래서 합으로 비교하면 짧은 응답이 유리하다(§3.4).

> **핵심** decoding은 distribution에서 token을 고르는 규칙이고, 모델은 그대로 둔다. search는 확률이 높은 열을 찾고, sampling은 무작위로 뽑는다. 열이 얼마나 그럴듯한지는 prompt를 조건으로 응답 token의 log 확률만 더한 $\log p_\theta(y \mid x)$로 잰다.

## 2. greedy decoding

### 2.1 매 step 가장 큰 것 하나

[5.8장 §6.2](../part05-architectures/05-08-build-transformer.md#62-평가-token-accuracy와-sequence-accuracy)의 greedy decoding은 매번 마지막 위치에서 logit이 가장 큰 token 하나를 골라 붙인다. softmax(소프트맥스)는 순서를 바꾸지 않으므로 logit이 가장 큰 token이 확률도 가장 크다. Welleck 등의 식으로는 매 step $x_t = \arg\max p_\theta(x_t \mid x_{<t})$이다 [@Welleck2019]. Welleck 등의 기호에서 $x_t$는 prefix(이 장의 prompt)와 그 뒤에 이어 쓴 token을 한 열로 본 $t$번째 token이고, $x_{<t}$는 그 앞의 token들이다 [@Welleck2019]. Transformers 문서는 greedy search를 `generate`의 기본 decoding 전략이라 부른다 [@HuggingFace2026u]. `do_sample`을 쓰지 않으면 greedy decoding이다 [@HuggingFace2026u]. 무작위가 없으므로 같은 모델·prompt·환경에서는 언제나 같은 열이 나온다.

### 2.2 첫 token이 작아도 더 그럴듯한 열

greedy는 step마다 그 자리에서 가장 좋은 것을 고를 뿐, 열 전체를 보지 않는다. 손으로 지은 트리로 따라간다. prompt 뒤 첫 token의 distribution과, 첫 token마다 둘째 token의 distribution을 정해 두었다.

![첫 token 셋과 각각의 둘째 token 셋으로 된 손 계산 트리](../figures/07-03-tree.svg)

그림: 줄 옆의 수는 그 step의 conditional probability(조건부 확률)이고, 화살표 뒤의 수는 두 확률을 곱한 열의 확률이다. 주황은 greedy가 고른 열, 파랑은 beam 폭 2가 찾은 열이다.

| 열 | 첫 token | 둘째 token | 열의 확률 | log 확률 |
|---|---|---|---|---|
| greedy: `" nice."` | 0.5 | 0.4 | 0.20 | −1.609 |
| 가장 그럴듯한 열: `" very nice"` | 0.4 | 0.9 | 0.36 | −1.022 |

첫 step에서 greedy는 0.5인 `" nice"`를 고른다. 그 뒤의 distribution은 0.4·0.3·0.3으로 퍼져 있어 가장 큰 것이 0.4이고, 열의 확률은 $0.5 \times 0.4 = 0.20$이다. 첫 step에서 0.4로 밀린 `" very"` 뒤에는 `" nice"`가 0.9로 몰려 있어 열의 확률이 $0.4 \times 0.9 = 0.36$이다. 아홉 열을 모두 곱해 보면 이것이 가장 크다. greedy는 첫 step에서 `" very"`를 버렸으므로 이 열을 다시 볼 기회가 없다. 첫 token의 확률만 보고는 그 뒤의 distribution이 퍼져 있는지 몰려 있는지 알 수 없기 때문이다.

### 2.3 반복

greedy의 더 흔한 문제는 반복이다. [7.2장 §2.1](07-02-llm-generation.md#21-고르고-붙이고-다시-넣는다)의 직접 짠 루프에서 SmolLM2는 「The capital of France is」 뒤에 「the capital of the country.」와 prompt 문장을 64 token 동안 반복했다. Transformers 문서도 greedy search가 출력이 짧은 task(과제)에는 잘 맞지만 긴 열을 만들면 반복하기 시작해 무너진다고 쓴다 [@HuggingFace2026u]. Keskar 등은 다음 token을 greedy로 고르면 잘 학습된 큰 모델에서도 구절·문장의 반복이 생긴다고 알려져 있다고 쓴다 [@Keskar2019].

반복이 이어지는 까닭 하나를 Holtzman 등이 보였다. 그들이 GPT-2 Large에서 시험한 구절 대부분은 반복할수록 그 구절의 확률이 커져, 양의 되먹임 고리를 만들었다 [@Holtzman2020]. 한 번 반복하면 다시 반복할 확률이 올라가고, greedy는 그 확률이 가장 큰 쪽을 계속 고른다.

> **핵심** greedy decoding은 step마다 확률이 가장 큰 token을 고른다. 결과는 정해져 있지만 열 전체로 가장 그럴듯한 열을 보장하지 않는다. 첫 token의 확률이 조금 작아도 그 뒤가 몰려 있는 열을 놓친다. 긴 글에서는 반복에 빠지기 쉽다.

## 3. beam search

### 3.1 부분 열 B개를 들고 간다

greedy가 첫 step에서 버린 후보를 조금 더 들고 가면 §2.2의 열을 찾을 수 있다. Sutskever 등은 번역을 만들 때 부분 가설(번역의 접두사) $B$개를 유지하는 왼쪽→오른쪽 beam search decoder를 썼다 [@Sutskever2014]. 매 step 각 가설에 vocabulary의 모든 단어를 붙여 넓힌 뒤, 모델의 log 확률이 가장 큰 $B$개만 남긴다 [@Sutskever2014]. 가설에 `<EOS>` token이 붙으면 beam에서 빼서 완성된 가설 집합에 넣는다 [@Sutskever2014]. Welleck 등은 greedy search를 beam search의 특수한 경우로 볼 수 있다고 쓴다 [@Welleck2019].

이 장도 폭을 $B$로 쓴다. 한 step은 다음과 같다.

1. 열린 부분 열 $B$개마다 마지막 위치의 log 확률 `(B, V)`를 구한다.
2. 각 열의 log 확률 합에 더해 후보 $B \cdot V$개를 만든다. SmolLM2에서 $B = 4$면 196,608개다.
3. 후보 가운데 합이 큰 $B$개를 남긴다. 같은 부분 열에서 나온 후보가 여럿 남을 수도 있고, 어떤 부분 열은 자손 없이 사라질 수도 있다.

$B = 1$이면 매 step 하나만 남기므로 greedy와 같다. Transformers 문서도 `num_beams`가 1이면 greedy search와 같다고 쓴다 [@HuggingFace2026u]. beam search는 여러 열을 추적하므로 첫 token들의 확률이 낮아도 전체 확률이 더 높은 열을 고를 수 있다 [@HuggingFace2026u].

### 3.2 손 계산 트리에서

§2.2의 트리에 폭 1과 2를 걸어 step마다 남는 열을 본다.

```python
import math

tree = {(): {" nice": 0.5, " very": 0.4, " cold": 0.1},              # 첫 token
        (" nice",): {".": 0.4, " and": 0.3, ",": 0.3},               # 첫 token 뒤의 distribution
        (" very",): {" nice": 0.9, " cold": 0.05, " warm": 0.05},
        (" cold",): {".": 0.6, " and": 0.2, ",": 0.2}}


def beam(B, steps=2):                                    # B = 1이면 greedy
    beams = [((), 0.0)]                                  # (열, log 확률 합)
    for _ in range(steps):
        cand = [(s + (w,), lp + math.log(p)) for s, lp in beams for w, p in tree[s].items()]
        beams = sorted(cand, key=lambda c: -c[1])[:B]    # 후보 가운데 합이 큰 B개
        print(" ", B, [("".join(s), round(math.exp(lp), 2)) for s, lp in beams])
    return beams[0]


for B in (1, 2):
    seq, lp = beam(B)
    print(f"B={B}: {''.join(seq)!r} 확률 {math.exp(lp):.3f}, log 확률 {lp:.3f}")
```

```text
  1 [(' nice', 0.5)]
  1 [(' nice.', 0.2)]
B=1: ' nice.' 확률 0.200, log 확률 -1.609
  2 [(' nice', 0.5), (' very', 0.4)]
  2 [(' very nice', 0.36), (' nice.', 0.2)]
B=2: ' very nice' 확률 0.360, log 확률 -1.022
```

폭 2는 첫 step에서 `" nice"`(0.5)와 `" very"`(0.4)를 모두 남긴다. 둘째 step의 후보는 $2 \times 3 = 6$개이고, 그 가운데 `" very nice"`(0.36)가 `" nice."`(0.20)를 앞선다. 아홉 열을 모두 센 최댓값과 같다.

그래도 beam search는 근사다. [코드 폴더](../code/part07/07-03-decoding/README.md)의 `toy_tree.py`는 두 번째 트리도 돈다. 첫 token이 P 0.4, Q 0.35, R 0.25이고, 둘째 token의 최대 확률이 P 뒤 0.5, Q 뒤 0.6, R 뒤 1.0이다. greedy는 P로 0.20, 폭 2는 P·Q를 남겨 Q로 0.21을 찾지만, 가장 그럴듯한 열은 첫 step에서 버린 R의 0.25다. Sutskever 등도 자기 beam search decoder를 근사라고 부르고, 번역 실험에서는 beam 크기 1에서도 잘 동작했으며 크기 2가 beam search 이득의 대부분을 냈다고 쓴다 [@Sutskever2014].

### 3.3 직접 구현과 transformers

§3.1의 세 단계를 SmolLM2에 그대로 짜서 transformers의 `num_beams`와 비교한다. 코드 폴더의 `beam.py`다. 직접 구현은 매 step 열린 beam마다 log_softmax를 걸고 누적 점수를 더한 후보에서 4개를 남긴다. 후보는 열린 beam이 prompt 하나뿐인 첫 step에 $V$개, 둘째 step부터 $4 \cdot V$개다. 새 token이 20개가 될 때까지 EOS의 log 확률을 $-\infty$로 막아, 모든 열의 길이를 20으로 맞췄다.

transformers의 구현에는 직접 구현에 없는 처리가 몇 있다. 아래의 logits processor는 생성 중에 다음 token의 점수를 받아 고친 점수를 돌려주는 transformers의 객체이고, 여러 개를 목록으로 묶어 차례로 건다 [@HuggingFace2026w]. 그 가운데 temperature·top-k·top-p처럼 sampling에서만 거는 것은 warper라고도 부른다(§5.4) [@HuggingFace2026w]. 소스를 따라가면 다음과 같다.

- 마지막 위치 logits에 log_softmax를 먼저 걸고 logits processor를 적용한 뒤, beam마다의 누적 점수를 더해 batch(배치)마다 `num_beams × vocab_size`개 후보를 한 줄로 편다 [@HuggingFace2026w].
- 후보에서 `num_beams`개가 아니라 $\max(2, 1 + \text{EOS 수}) \times$ `num_beams`개를 모은다. 모두 EOS를 골라도 열린 beam이 `num_beams`개 남게 하려는 것이다 [@HuggingFace2026w].
- 첫 step에 같은 token을 여러 beam이 고르지 않도록, 첫 beam의 점수는 0, 나머지는 $-10^9$로 시작한다 [@HuggingFace2026w].
- 다음 step에 이어 갈 beam은 멈춤 조건에 닿은 열을 뺀 뒤 누적 log 확률이 큰 `num_beams`개다. 이때 길이로 나누지 않는다 [@HuggingFace2026w].
- 열이 끝나면 누적 log 확률을 (prompt를 뺀 생성 길이)의 `length_penalty` 제곱으로 나눈 값으로 완성 열끼리 비교한다 [@HuggingFace2026w].

`early_stopping`은 beam 방법의 멈춤 조건이다. `"never"`는 더 나은 후보가 있을 수 없을 때만 멈추는 표준 beam search이고, 기본값 `False`는 더 나은 후보를 찾을 가능성이 매우 낮을 때 멈추는 휴리스틱이다 [@HuggingFace2026u]. 소스의 설명에 따르면 표준 beam search는 `early_stopping="never"`와 `length_penalty=0.0`으로 재현할 수 있지만 기본값은 아니다 [@HuggingFace2026w]. 그래서 두 설정과 모두 비교했다. 이 실험에서는 EOS를 막아 모든 열이 같은 step에 끝나므로, EOS·`length_penalty`·멈춤 휴리스틱이 순서를 바꿀 자리가 없다.

| 대조(prompt 다섯, 새 token 20개, 폭 4) | 결과 |
|---|---|
| 직접 구현 대 표준 설정(`early_stopping="never"`, `length_penalty=0.0`)의 열 | 다섯 모두 같다 |
| 직접 구현의 log 확률 합 대 표준 설정의 `sequences_scores` | 다섯 모두 소수 넷째 자리까지 같다 |
| 직접 구현 대 기본 설정(`early_stopping=False`, `length_penalty=1.0`)의 열 | 다섯 모두 같다 |
| 기본 설정의 `sequences_scores` | 다섯 모두 직접 구현의 합 ÷ 20과 같다 |

기본 설정의 `sequences_scores`가 합을 20으로 나눈 값인 것은 문서의 설명과 맞는다. 문서의 `num_beams=4` 예는 beam의 열 점수가 생성한 token의 점수 합을 출력 길이의 `length_penalty` 제곱으로 나눈 값이고, 이 출력 길이에 입력 길이가 들어가지 않는다고 보인다 [@HuggingFace2026u]. EOS를 허용하면 열마다 끝나는 step이 달라지고, 그때는 `length_penalty`와 멈춤 규칙이 결과를 바꿀 수 있다. 그 경우는 이 대조가 다루지 않는다. 점수가 같은 후보의 순서도 두 구현이 같다는 보장은 없다. 이 다섯 prompt에서는 그런 차이가 열을 가르지 않았다.

### 3.4 length normalization

§1.3에서 본 대로 log 확률의 합은 token이 늘 때마다 내려간다. Wu 등은 length normalization(길이 정규화)이 없으면 step마다 음수 log 확률이 더해져 긴 문장의 점수가 낮아지므로, 보통의 beam search는 평균적으로 짧은 결과를 선호한다고 쓴다 [@Wu2016]. EOS가 열린 상태라면 EOS로 일찍 끝난 짧은 열이 합에서 유리하다.

Google의 번역 모델 GNMT를 만든 Wu 등은 처음에 길이로 나눴고, 다음에 length$^\alpha$($0 < \alpha < 1$)로 나누는 쪽으로 고쳤다 [@Wu2016]. 이 단계의 $\alpha$는 validation set(검증 세트)에서 정했고, $[0.6, 0.7]$이 대개 가장 좋았다 [@Wu2016]. 마지막에는 coverage penalty를 더한 다음 점수 식을 만들었다 [@Wu2016].

$$s(Y, X) = \frac{\log P(Y \mid X)}{lp(Y)} + cp(X; Y), \qquad lp(Y) = \frac{(5 + |Y|)^\alpha}{(5 + 1)^\alpha}$$

$X$는 입력 문장, $Y$는 번역 후보, $|Y|$는 그 길이다. $lp$는 length normalization 항이고 그 세기를 $\alpha$가 정한다 [@Wu2016]. $cp$는 attention으로 보아 입력 문장을 덜 옮긴 번역의 점수를 깎아(값이 0 이하다) 빠짐없이 옮긴 번역을 유리하게 하는 coverage penalty이고, 그 세기를 $\beta$가 정한다 [@Wu2016]. $\alpha = 0$이고 $\beta = 0$이면 확률만 쓰는 순수 beam search로 돌아간다 [@Wu2016]. 저자들은 내부 데이터에서 조정한 결과로 이 식의 실험에 $\alpha = 0.2$, $\beta = 0.2$를 썼다 [@Wu2016].

transformers의 `length_penalty`는 열 길이에 지수로 걸어 그 값으로 열의 점수(음수인 log-likelihood(로그 가능도))를 나눈다 [@HuggingFace2026u]. 0보다 크면 긴 열을, 0보다 작으면 짧은 열을 돕는다 [@HuggingFace2026u]. 기본값 1.0은 길이로 나누는 것, 곧 token당 평균이다.

§1.3의 두 응답에 대어 보면 length normalization을 어떻게 하느냐에 따라 고르는 쪽이 바뀐다.

| 점수 | `" Paris."`(2 token) | `" the capital of the country."`(6 token) | 고르는 쪽 |
|---|---|---|---|
| 합(`length_penalty` 0) | −3.231 | −8.032 | 짧은 응답 |
| 합 ÷ 길이(`length_penalty` 1) | −1.616 | −1.339 | 긴 응답 |
| GNMT의 $lp$, $\alpha = 0.2$, $cp$ 없음($\beta = 0$) | −3.133 | −7.115 | 짧은 응답 |

어느 length normalization이 맞다고 정해진 것은 없다. Wu 등은 번역 데이터에서 조정해 $\alpha$를 골랐고, transformers는 `length_penalty`를 사용자가 정하게 둔다 [@Wu2016; @HuggingFace2026u]. 이 장의 §3.3·§6 실험은 길이를 고정해 이 문제를 피했다.

### 3.5 SmolLM2에서 greedy와 beam 4

`beam.py`는 prompt 다섯에서 새 token 20개를 greedy와 beam 4로 만들고, 응답의 sequence log 확률을 원래 모델 distribution으로 매겼다. 표의 마지막 칸은 greedy의 열이 beam 4가 남긴 네 열에서 처음 빠진 step이다.

| prompt | greedy $\log p_\theta(y \mid x)$ | beam 4 | greedy 열이 beam에서 빠진 step |
|---|---|---|---|
| The capital of France is | −17.645 | −17.604 | 2 |
| Once upon a time, there was a little | −13.128 | −11.578 | 20 |
| The best way to learn a new language is | **−15.890** | −22.279 | 5 |
| In the morning, I usually | −34.760 | −21.962 | 4 |
| Scientists have discovered that | −32.358 | −28.847 | 4 |

다섯 가운데 넷은 beam 4가 greedy보다 그럴듯한 열을 찾았다. 그런데 셋째 prompt에서는 beam 4의 열(−22.279)이 greedy의 열(−15.890)보다 확률이 훨씬 낮다. greedy 열은 「to practice it.」 뒤에 prompt 문장을 반복하는 열이다. 그 접두사는 다섯째 step에서 beam 4가 남긴 네 열 밖으로 밀려났다. 그 step까지는 다른 네 부분 열의 합이 더 컸지만, 그 뒤로 greedy 쪽 접두사에서는 확률이 높은 token이 이어진 것이다. 버린 열은 다시 살아나지 않으므로, 폭을 넓혔다고 결과가 greedy보다 낫다는 보장이 없다. §3.2의 두 번째 트리와 같은 일이 실제 모델에서도 일어났다.

### 3.6 확률이 높은 글이 좋은 글은 아니다

beam search가 확률이 높은 열을 더 잘 찾는다고 해서 글이 좋아지는 것은 아니다. Holtzman 등은 language model이 대체로 잘 짜인 글에 높은 점수를 주지만, 긴 글에서 가장 높은 점수를 받는 글은 흔히 평범하고 반복적이고 어색하다고 쓴다 [@Holtzman2020]. 그들은 beam search 같은 최대화 기반 decoding이 정답이 정해지지 않은 open-ended 생성에서 밋밋하거나, 앞뒤가 맞지 않거나, 반복 고리에 빠지는 글을 낳는다고 보고, 이를 degeneration(퇴화)이라 부른다 [@Holtzman2020]. 그 예는 GPT-2 Large 같은 당시 최고 모델에서도 나왔다 [@Holtzman2020].

사람 글은 다르게 생겼다. GPT-2 Large에서 사람 글의 token당 확률은 평균적으로 beam search가 만든 글보다 훨씬 낮았다 [@Holtzman2020]. 자연어는 여러 step 연달아 높은 확률 구간에 머무는 일이 드물고, 확률은 낮지만 정보가 많은 token으로 옮겨 간다 [@Holtzman2020]. 저자들은 이것을 사람이 뻔한 말을 피하기 때문이라고 추측한다 [@Holtzman2020]. Fan 등도 이야기 생성에서 beam search가 학습 데이터의 흔한 구절과 반복 글을 내는 경향이 있었다고 쓴다 [@Fan2018].

beam search가 잘 맞는 곳도 있다. Holtzman 등은 번역·요약처럼 출력이 입력에 묶인 directed generation에서는 보통 beam search로 생성하고, 출력이 입력에 좁게 묶여 반복과 평범함이 덜 문제가 된다고 쓴다 [@Holtzman2020]. Transformers 문서도 beam search가 이미지 설명이나 음성 인식처럼 입력에 근거한 task에 가장 잘 맞는다고 쓴다 [@HuggingFace2026u]. 답의 폭이 좁으면 「가장 그럴듯한 답」이 곧 원하는 답에 가깝다. 이어 쓰기처럼 답의 폭이 넓으면 그렇지 않다.

> **핵심** beam search는 매 step 부분 열 $B$개를 남겨 greedy가 놓친 열을 찾는다. $B = 1$이면 greedy다. 그래도 근사라서 가장 그럴듯한 열을 보장하지 않고, 실제로 greedy보다 낮은 열을 내기도 한다. log 확률 합은 짧은 열을 선호해 length normalization을 두기도 한다. 확률이 높은 열을 잘 찾을수록 open-ended 생성에서는 반복과 평범함이 따라오기 쉽다.

## 4. sampling과 temperature

[2.3장 §8.5](../part02-math-and-tools/02-03-probability-statistics.md#85-temperature)는 temperature를 $T$로 썼다. 이 장은 sequence 길이 $T$와 겹치지 않게 $\tau$로 쓴다.

### 4.1 distribution에서 뽑기

search는 확률이 높은 열을 찾는다. sampling은 distribution을 그대로 따라 뽑는다. Transformers 문서의 multinomial sampling은 vocabulary 전체의 확률 distribution에 따라 token을 무작위로 골라, 확률이 0이 아닌 모든 token이 뽑힐 기회를 갖는다 [@HuggingFace2026u]. 문서는 sampling 전략이 반복을 줄이고 더 창의적이고 다양한 출력을 낼 수 있다고 하며, `do_sample=True`와 `num_beams=1`로 켠다고 쓴다 [@HuggingFace2026u]. 소스의 sampling 생성은 마지막 위치의 logits에 logits processor를 적용하고 softmax로 확률을 만든 뒤, `torch.multinomial(probs, num_samples=1)`로 다음 token을 뽑는다 [@HuggingFace2026w].

`torch.multinomial`은 input의 각 행이 나타내는 확률 distribution에서 `num_samples`개의 index를 뽑는다 [@PyTorch2026v]. 행의 합이 1일 필요는 없고 weight로 쓰이며, 값은 음수가 아니고 유한하며 합이 0이 아니어야 한다 [@PyTorch2026v]. 기본은 비복원 추출이다 [@PyTorch2026v]. 생성은 step마다 하나만 뽑으므로 이 기본값이 문제 되지 않는다. 난수는 seed로 정한다. `torch.manual_seed`는 모든 device(장치)의 난수 seed를 정한다 [@PyTorch2026].

[2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)에서 NumPy로 categorical distribution(범주형 분포)에서 뽑을 때는 더해서 1인 확률 `p`를 넘겼고, NumPy 문서는 `p`를 그 합으로 나눈 뒤 넘기라고 권한다. 다음 블록은 손 계산에 쓸 6-token distribution에서 PyTorch로 뽑는다. logit은 3.0부터 0.5씩 줄어드는 여섯 값이고, token 이름은 설명을 위해 붙였다.

```python
import torch

logits = torch.tensor([3.0, 2.5, 2.0, 1.5, 1.0, 0.5])   # cat dog horse bird fish frog
probs = torch.softmax(logits, dim=-1)
torch.manual_seed(5)
draws = torch.multinomial(probs, num_samples=10_000, replacement=True)
print([round(x, 3) for x in probs.tolist()])
print([round(x, 3) for x in (torch.bincount(draws, minlength=6) / 10_000).tolist()])
torch.manual_seed(5)                                     # 같은 seed로 다시
again = torch.multinomial(probs, num_samples=10_000, replacement=True)
print(draws[:10].tolist(), torch.equal(draws, again))
torch.manual_seed(6)                                     # 다른 seed
print(torch.multinomial(probs, num_samples=10, replacement=True).tolist())
torch.manual_seed(5)                                     # 합이 1이 아닌 가중치 exp(logit)를 넣어도
print(torch.multinomial(logits.exp(), num_samples=10, replacement=True).tolist())
```

```text
[0.414, 0.251, 0.152, 0.092, 0.056, 0.034]
[0.42, 0.254, 0.148, 0.09, 0.053, 0.035]
[1, 0, 0, 0, 0, 3, 1, 2, 3, 1] True
[1, 3, 3, 0, 1, 2, 0, 2, 4, 4]
[1, 0, 0, 0, 0, 3, 1, 2, 3, 1]
```

만 번 뽑은 비율은 확률에 가깝다. 같은 seed 5로 다시 뽑으면 만 개가 모두 같고, seed 6이면 다른 열이 나온다. 합으로 나누지 않은 weight $e^{\text{logit}}$을 넣어도 seed 5의 첫 열 개가 같았다. 확률이 0.414인 첫 token이 열 번 가운데 네 번만 나온 것처럼, 가장 큰 token이 언제나 뽑히지는 않는다. 그래서 sampling은 같은 prompt에서도 seed마다 다른 글을 낼 수 있다.

transformers의 `generate(do_sample=True)`도 같은 일을 한다. 코드 폴더의 `samplers.py`는 cache를 쓰며 step마다 softmax 뒤 `torch.multinomial`을 한 번 부르는 루프를 직접 짜서, seed 5에서 `generate`와 비교했다. top-p 0.9와 $\tau = 0.7$ 두 조건, prompt 다섯, 새 token 최대 32개에서 열 10개가 모두 같았다.

seed를 고정해도 언제나 같은 결과가 나오는 것은 아니다. PyTorch 문서는 PyTorch 버전·commit·platform이 다르면 완전히 같은 결과를 보장하지 않고, 같은 seed라도 CPU와 graphics processing unit(GPU, 그래픽 처리 장치)의 결과가 다를 수 있다고 쓴다 [@PyTorch2026]. batch로 계산한 결과의 한 원소가 같은 계산을 따로 한 결과와 bit 단위로 같다는 보장도 없다 [@PyTorch2026]. 이 장의 실행은 같은 기계, 같은 버전에서 새 프로세스로 두 번 돌려 같았다.

### 4.2 temperature

[2.3장 §8.5](../part02-math-and-tools/02-03-probability-statistics.md#85-temperature)에서 본 temperature를 생성에 쓴다. Holtzman 등의 식으로 logit $u_l$에 temperature $\tau$를 걸면 다음과 같다 [@Holtzman2020].

$$p(x = V_l \mid x_{1:i-1}) = \frac{\exp(u_l / \tau)}{\sum_{l'} \exp(u_{l'} / \tau)}$$

$V_l$은 vocabulary의 $l$번째 token, $u_l$은 그 logit, $x_{1:i-1}$은 앞 token들이다. 이 식과 §5의 $V^{(k)}$·$V^{(p)}$는 Holtzman 등의 기호를 따라 $V$로 vocabulary라는 token 집합을 나타낸다. 이 장의 다른 곳에서 $V$는 vocabulary 크기다. $\tau$를 $[0, 1)$로 두면 distribution이 확률 높은 쪽으로 쏠려 tail(확률이 낮은 token이 모인 끝부분)의 질량이 줄어든다 [@Holtzman2020]. Keskar 등은 $\tau \to 0$이면 봉우리를 키워 greedy에 가까워지고 $\tau \to \infty$면 distribution이 평평해진다고 쓴다 [@Keskar2019]. transformers의 `TemperatureLogitsWarper`는 점수를 temperature로 나눈다 [@HuggingFace2026w].

나눗셈은 logit의 차이를 바꾼다. 6-token distribution에서 이웃한 logit의 차이는 0.5이고, `cat`과 `dog`의 확률 비는 $e^{0.5} \approx 1.649$다. $\tau = 0.5$면 차이가 1.0이 되어 확률 비가 $e^{1.0} \approx 2.718$로 커진다.

**$\tau = 0$과 greedy.** $\tau$를 0에 가깝게 하면 가장 큰 logit만 남아, 동점이 없으면 sampling이 greedy와 같은 token을 고른다. transformers의 docstring도 temperature 0을 확률 질량을 모두 가장 그럴듯한 token에 옮기는 것과 같다고 설명한다 [@HuggingFace2026w]. 그러나 실제로 0을 넣지는 못한다. `TemperatureLogitsWarper`는 temperature가 엄격히 양수여야 하며, 0이면 오류를 내고 greedy decoding을 원하면 `do_sample=False`로 두라고 안내한다 [@HuggingFace2026w]. 0으로 나눌 수 없기 때문이다.

### 4.3 SmolLM2에서 τ를 바꾸면

실제 다음 token distribution에 $\tau$를 걸어 entropy(엔트로피)와 최대 확률, 그리고 확률이 큰 순으로 더해 0.9에 닿는 데 드는 token 수를 잰다. entropy는 distribution이 고르게 퍼질수록 크다([2.4장 §2](../part02-math-and-tools/02-04-information-theory.md#2-entropy)). 값이 $V$개이면 최대 $\log V$이고, SmolLM2에서는 $\log 49152 \approx 10.80$ nat이다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
for text in ["The capital of France is", "Once upon a time, there was a little"]:
    ids = tok(text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        logits = model(ids).logits[0, -1].double()               # 마지막 위치 (V,), 누적합은 float64로
    for tau in (0.5, 1.0, 1.5):
        logp = torch.log_softmax(logits / tau, dim=-1)
        p = logp.exp()
        H = -(p * logp).sum().item()                             # entropy(nat)
        n90 = int((p.sort(descending=True).values.cumsum(0) < 0.9).sum()) + 1
        print(f"{text[:12]!r} τ={tau}: entropy {H:.2f}, 최대 확률 {p.max():.3f}, 누적 0.9까지 {n90}개")
```

```text
'The capital ' τ=0.5: entropy 0.93, 최대 확률 0.772, 누적 0.9까지 3개
'The capital ' τ=1.0: entropy 4.41, 최대 확률 0.262, 누적 0.9까지 406개
'The capital ' τ=1.5: entropy 7.80, 최대 확률 0.050, 누적 0.9까지 6491개
'Once upon a ' τ=0.5: entropy 0.25, 최대 확률 0.946, 누적 0.9까지 1개
'Once upon a ' τ=1.0: entropy 2.57, 최대 확률 0.556, 누적 0.9까지 52개
'Once upon a ' τ=1.5: entropy 6.58, 최대 확률 0.142, 누적 0.9까지 3127개
```

$\tau = 0.5$면 「The capital of France is」의 최대 확률이 0.262에서 0.772로 커지고, 0.9를 채우는 데 token 3개면 된다. $\tau = 1.5$면 최대 확률이 0.050으로 낮아지고 6,491개가 필요하다. entropy는 0.93 → 4.41 → 7.80 nat으로 늘어 최대 10.80에 다가간다. 두 prompt는 $\tau = 1$에서 이미 모양이 다르다. 「Once upon a time, there was a little」 뒤에는 0.556인 token이 있어 52개로 0.9를 채우지만, 「The capital of France is」 뒤에는 406개가 든다. 같은 $\tau$라도 문맥에 따라 0.9를 채우는 후보의 수가 여덟 배쯤 다르다.

### 4.4 tail의 문제

$\tau = 1$로 자르지 않고 뽑는 것을 Holtzman 등은 pure sampling이라 부른다. 그들은 모델이 예측한 확률에서 그대로 뽑으면 앞뒤가 맞지 않고 문맥과 거의 상관없는 글이 나온다고 쓴다 [@Holtzman2020]. 까닭으로는 확률이 낮은 후보 수만 개로 이루어진 「unreliable tail」이 모이면 지나치게 큰 몫을 차지한다는 것을 든다 [@Holtzman2020]. 위 블록에서 「The capital of France is」 뒤의 상위 406개 바깥에는 나머지 48,746개 token이 확률 약 0.1을 나눠 갖고 있다. 하나하나는 작아도, 64 token을 만드는 동안 그 가운데 하나가 뽑힐 기회는 여러 번 온다. 한 번 엉뚱한 token이 들어가면 그 token이 다음 step의 조건이 된다. 이것은 [7.2장 §5.3](07-02-llm-generation.md#53-copy-task로-재기)에서 틀린 단어 하나가 그 뒤를 바꾼 것과 같은 구조다.

temperature를 낮추면 tail이 줄지만 대가가 있다. Holtzman 등은 temperature를 낮추면 생성 품질은 나아지지만 다양성이 줄어든다는 앞선 분석을 인용한다 [@Holtzman2020]. Fan 등은 완전한 무작위 sampling이 매우 드문 단어를 끌어들여 생성을 망칠 수 있다고 보고, 다음 절의 top-k로 그 위험을 줄였다 [@Fan2018].

> **핵심** sampling은 distribution을 따라 무작위로 뽑아, 같은 prompt에서도 seed마다 다른 글을 낼 수 있다. temperature $\tau$는 logit을 나눠 모양을 바꾼다. $\tau$가 1보다 작으면 큰 쪽으로 몰리고 0에 가까워지면 greedy를 닮으며, 1보다 크면 평평해진다. 자르지 않고 뽑으면 확률이 낮은 token 수만 개의 tail에서 엉뚱한 token이 나올 수 있다.

## 5. top-k와 top-p

### 5.1 top-k sampling

top-k sampling은 확률이 큰 $k$개만 남겨 확률을 다시 나눈 뒤 그 안에서 뽑는다. Fan 등은 이야기 생성에서 매 step 모델이 낸 확률 가운데 가장 그럴듯한 $k = 10$개 후보에서 무작위로 뽑았다 [@Fan2018]. 이 sampling은 beam search보다 훨씬 효과적이었고 [@Fan2018], 가장 그럴듯한 10개로 제한하면 드문 단어가 생성을 망칠 위험이 줄었다 [@Fan2018]. 그들은 모델마다 softmax의 temperature도 조정했다 [@Fan2018].

Holtzman 등의 정리로는, top-k sampling은 확률 합이 가장 큰 크기 $k$의 집합 $V^{(k)}$를 고르고 그 안의 확률을 다시 나눠 뽑는다 [@Holtzman2020]. 문제는 $k$가 고정이라는 것이다. distribution이 평평한 문맥에서는 작은 $k$가 밋밋한 글을 낳고, 뾰족한 문맥에서는 큰 $k$가 부적절한 후보를 다시 나눈 확률로 키운다 [@Holtzman2020]. 고정된 $k$가 문맥마다 맞지 않는 것이다 [@Holtzman2020]. 같은 $\tau = 1$에서도 0.9를 채우는 token 수는 문맥마다 크게 다르다. §4.3의 두 prompt는 52개와 406개였다. 코드 폴더의 `samplers.py`로 §3.5의 prompt 다섯을 세면 「The best way to learn a new language is」 뒤는 4개, 「Scientists have discovered that」 뒤는 2,428개였다. $k = 50$은 4개면 되는 문맥에서는 너무 많고 2,428개가 드는 문맥에서는 너무 적다.

> **주의** top-k sampling은 [3.6장 §6.2](../part03-ml-basics/03-06-evaluation-design.md#62-top-k-accuracy)의 top-k accuracy와 다르다. top-k accuracy는 정답이 점수 상위 $k$개 안에 들면 맞힌 것으로 세는 evaluation metric(평가 지표)이다. top-k sampling은 상위 $k$개 안에서 다음 token을 뽑는 decoding 규칙이다. 「상위 $k$개」라는 말만 같다.

### 5.2 top-p sampling

top-p sampling은 $k$ 대신 확률 질량으로 자른다. Holtzman 등은 다음 token의 distribution에서 확률 합이 $p$ 이상이 되는 가장 작은 token 집합을 top-p vocabulary $V^{(p)}$로 정의한다 [@Holtzman2020].

$$\sum_{x \in V^{(p)}} P(x \mid x_{1:i-1}) \ge p$$

이 조건을 만족하는 집합 가운데 가장 작은 것이 $V^{(p)}$다. 그 안의 확률 합을 $p'$이라 하면, $V^{(p)}$ 안의 token은 원래 확률을 $p'$으로 나누고 밖의 token은 0으로 둔 새 distribution에서 다음 token을 뽑는다 [@Holtzman2020]. 실제로는 확률이 큰 token부터 누적 확률이 $p$에 닿을 때까지 고른다 [@Holtzman2020]. 고른 집합을 nucleus라 부르고, 그래서 nucleus sampling이라고도 한다. 그 크기는 step마다 distribution 모양에 따라 바뀐다 [@Holtzman2020]. Holtzman 등은 nucleus sampling의 핵심 직관으로, step마다 확률 질량 대부분이 이 작은 부분집합에 몰리고 그 크기가 대략 1개에서 천 개 사이라고 든다 [@Holtzman2020]. 이 장의 SmolLM2에서는 §5.1에서 본 「Scientists have discovered that」처럼 $\tau = 1$, $p = 0.9$에 2,428개가 드는 문맥도 있었다.

Holtzman 등은 top-p가 고정된 top-k나 temperature 대신 후보 수를 step마다 늘이고 줄인다는 점을 핵심으로 든다 [@Holtzman2020]. 두 방법은 모두 잘라 낸 distribution에서 뽑고, 어디서 자르느냐만 다르다 [@Holtzman2020]. Welleck 등도 둘을 한 틀로 쓴다. 확률적 decoding은 vocabulary의 부분집합 $U$로 sampling을 제한하고 $U$ 안의 확률을 그 합으로 나누며, top-k는 질량이 가장 큰 크기 $k$의 $U$, nucleus는 질량이 $p$ 이상인 가장 작은 $U$다 [@Welleck2019].

> **주의** top-p는 「확률이 $p$ 이상인 token」을 고르는 것이 아니다. $p = 0.9$에서 확률이 0.9 이상인 token은 보통 하나도 없다. 확률이 큰 순으로 더한 합이 0.9에 닿을 때까지의 token을 고른다.

### 5.3 손 계산: 6-token distribution

§4.1의 6-token distribution에 $\tau$ = 0.5·1·1.5를 걸고, top-k 3과 top-p 0.9가 남기는 token을 센다. 직접 짠 top-p를 transformers의 warper와 맞춰 본다.

```python
import torch
from transformers.generation.logits_process import (TemperatureLogitsWarper, TopKLogitsWarper,
                                                    TopPLogitsWarper)

logits = torch.tensor([[3.0, 2.5, 2.0, 1.5, 1.0, 0.5]])  # cat dog horse bird fish frog
ids = torch.zeros((1, 1), dtype=torch.long)              # warper가 받는 앞 token 자리(여기서는 안 쓴다)


def top_p(lg, p):                                        # 합이 p 이상이 되는 가장 작은 집합만 남긴다
    probs, order = lg.softmax(-1).sort(descending=True)
    drop = (probs.cumsum(-1) - probs) >= p               # 앞 token까지 이미 p에 닿았으면 뺀다
    return lg.masked_fill(torch.zeros_like(drop).scatter(-1, order, drop), float("-inf"))


for tau in (0.5, 1.0, 1.5):
    mine = top_p(logits / tau, 0.9)
    ref = TopPLogitsWarper(0.9)(ids, TemperatureLogitsWarper(tau)(ids, logits))
    k3 = TopKLogitsWarper(3)(ids, logits / tau).isfinite().sum().item()
    print(f"τ={tau}", [round(x, 3) for x in (logits / tau).softmax(-1)[0].tolist()], "top-k 3:", k3, "개")
    print("   top-p 0.9:", int(mine.isfinite().sum()), "개", torch.equal(mine, ref), [round(x, 3) for x in mine.softmax(-1)[0].tolist()])
```

```text
τ=0.5 [0.634, 0.233, 0.086, 0.032, 0.012, 0.004] top-k 3: 3 개
   top-p 0.9: 3 개 True [0.665, 0.245, 0.09, 0.0, 0.0, 0.0]
τ=1.0 [0.414, 0.251, 0.152, 0.092, 0.056, 0.034] top-k 3: 3 개
   top-p 0.9: 4 개 True [0.455, 0.276, 0.167, 0.102, 0.0, 0.0]
τ=1.5 [0.328, 0.235, 0.168, 0.121, 0.086, 0.062] top-k 3: 3 개
   top-p 0.9: 5 개 True [0.349, 0.25, 0.179, 0.129, 0.092, 0.0]
```

![temperature 셋에서 6-token distribution의 확률과 top-k 3·top-p 0.9가 남기는 token](../figures/07-03-truncation.svg)

그림: 막대는 temperature를 건 확률이다. 진한 막대가 top-p 0.9가 남기는 token, 빨간 점선의 왼쪽이 top-k 3이 남기는 token이다.

$\tau = 1$을 손으로 따라간다. 확률이 큰 순으로 더하면 0.414, 0.665, 0.818, 0.910이다. 셋째까지는 0.9에 못 미치고 넷째에서 0.9를 넘으므로 nucleus는 `cat`·`dog`·`horse`·`bird` 4개다. 합 $p' = 0.910$으로 나누면 `cat`은 $0.414 / 0.910 \approx 0.455$가 된다. $\tau = 0.5$면 0.634, 0.867, 0.953이라 3개, $\tau = 1.5$면 0.328, 0.563, 0.731, 0.852, 0.938이라 5개다. top-k 3은 어느 $\tau$에서나 3개를 남긴다. 같은 $p$라도 distribution이 뾰족하면 적게, 평평하면 많이 남는다. 직접 짠 함수는 세 경우 모두 transformers의 결과와 `torch.equal`로 같았다.

### 5.4 처리 순서와 transformers의 구현

여러 규칙을 함께 걸면 순서가 결과를 바꾼다. transformers의 `generate`는 sampling일 때 정해진 순서로 warper를 붙인다 [@HuggingFace2026w]. 이 장에서 다룬 것만 추리면 다음 순서다.

1. `TemperatureLogitsWarper`(temperature가 1.0이 아니면)
2. `TopKLogitsWarper`(`top_k`가 0이 아니면)
3. `TopPLogitsWarper`(`top_p`가 1.0보다 작으면)
4. `MinPLogitsWarper`

예전에 LogitsWarper라 부르던 이 processor들은 sampling 전략에서만 쓰이고, 다른 processor 뒤에 붙는다 [@HuggingFace2026w]. temperature를 먼저 걸므로 top-p는 temperature로 바뀐 distribution에서 누적합을 센다. §5.3의 그림이 그 순서다.

> **주의** `generate(do_sample=True)`에 `top_k`를 주지 않으면 top-k 50이 걸린다. `GenerationConfig`의 `top_k`는 모델의 `generation_config.json`에 없으면 기본값 50이다 [@HuggingFace2026u]. 그래서 「temperature만」이나 「top-p만」을 원하면 `top_k=0`을 함께 준다. 이 장의 §6 실험도 그렇게 했다.

직접 짠 필터와 transformers의 구현은 경계에서 다를 수 있다. 두 곳이 있다.

- **top-k의 동점.** `TopKLogitsWarper`는 $k$번째로 큰 점수보다 작은 token만 $-\infty$로 바꾸므로, $k$번째 점수와 같은 token은 모두 남는다 [@HuggingFace2026w]. 정렬 순서로 정확히 $k$개를 자르는 구현과는 동점이 있을 때 다르다.
- **top-p의 누적합.** `TopPLogitsWarper`는 점수를 오름차순으로 정렬해 softmax 누적합을 구하고, 누적합이 $1 - p$ 이하인 token을 지운다 [@HuggingFace2026w]. 적어도 1개는 남긴다 [@HuggingFace2026w]. 수학적으로는 Holtzman 등의 정의와 같은 집합이지만, 작은 확률 수만 개를 어느 쪽부터 더하느냐에 따라 float32 반올림이 달라진다.

`samplers.py`가 SmolLM2의 prompt 다섯에서 직접 짠 필터와 transformers warper를 비교했다. $\tau = 0.7$, top-k 50, top-p 0.9, $\tau = 0.7$과 top-p 0.9를 함께 건 네 설정이다. 남은 자리의 logit 차이는 모두 0이었고, 남은 token 집합은 스무 경우 가운데 열아홉 경우가 같았다. 다른 한 경우는 「The capital of France is」의 top-p 0.9였다. 직접 구현은 405개, transformers는 406개를 남겼고, 갈린 token은 확률 0.000157인 `' behind'` 하나였다. float64로 다시 세면 두 구현 모두 406개였다. 이 token의 앞까지 누적 확률이 0.9와 float32 반올림 오차만큼만 떨어져 있어, 내림차순으로 더한 float32 합은 0.9를 넘고 정확한 합은 넘지 않은 것이다. §4.3의 블록이 누적합을 float64로 센 까닭이다. 이런 차이는 확률이 아주 작은 token 하나라 뽑힐 일이 드물지만, 직접 구현을 라이브러리와 비교할 때는 집합의 크기가 하나 다를 수 있음을 알아 둔다.

다른 자르기 규칙도 있다. transformers의 `min_p`는 가장 확률 높은 token의 확률을 곱해 조정하는 최소 token 확률이다 [@HuggingFace2026u]. `MinPLogitsWarper`는 확률이 `min_p` × (가장 큰 token 확률)보다 작은 token을 지운다 [@HuggingFace2026w]. 문서는 0.01~0.2가 보통이고 top-p 0.99~0.8과 비슷한 정도라고 쓴다 [@HuggingFace2026u].

> **핵심** top-k는 확률 상위 $k$개를, top-p는 확률이 큰 순으로 더해 $p$에 닿는 가장 작은 집합을 남기고 확률을 다시 나눠 뽑는다. top-k는 언제나 $k$개를, top-p는 distribution 모양에 따라 다른 수를 남긴다. transformers는 temperature → top-k → top-p 순서로 걸고, `do_sample=True`면 `top_k`의 기본값 50이 걸린다.

## 6. 측정: 방법마다 반복과 다양성

### 6.1 무엇을 재나

같은 모델에 방법 여섯을 걸어 생성한 글을 세 값으로 잰다. 정답 글 없이 생성한 글만으로 재는 통계다. 정답 글과 비교하는 평가는 [7.4장 §4](07-04-language-model-evaluation.md#4-참조-글과의-겹침-bleurouge)에서 본다.

- **rep-4.** 응답 하나 안에서 4-gram(연속한 token 4개)이 얼마나 반복되는지다. Welleck 등은 생성한 열 안의 중복 n-gram 비율 seq-rep-n을 1.0에서 「이어 쓰기의 서로 다른 n-gram 수 ÷ n-gram 수」를 뺀 값으로 재고, 이어 쓰기마다 구해 평균한다 [@Welleck2019]. 반복 n-gram이 없으면 0이고 반복할수록 1.0에 가까워지며, prompt가 아니라 이어 쓰기에서만 계산한다 [@Welleck2019]. 이 장은 이 식을 $n = 4$, token 단위로 쓴다. 64 token 응답에는 4-gram이 61개 있다.

    $$\text{rep-4}(y) = 1 - \frac{\left|\{\text{서로 다른 4-gram}\}\right|}{61}$$

- **distinct-2.** 응답 여럿이 얼마나 다른 말을 쓰는지다. Li 등은 생성한 응답의 서로 다른 unigram(단어 1개)·bigram(연속한 단어 2개) 수를 생성한 단어 총수로 나눈 값을 distinct-1·distinct-2라 부른다 [@Li2016]. 긴 문장에 유리하지 않도록 생성한 token 총수로 나눠 보고한다 [@Li2016]. 이 장은 한 조건·한 seed의 응답 다섯에서 나온 bigram(한 응답 안에서 이웃한 token 2개이고, 응답 경계를 넘는 쌍은 만들지 않는다)을 한데 모아 서로 다른 것의 수를 세고, 생성 token 총수 320으로 나눈다.
- **응답 token당 평균 log 확률.** §1.3의 $\log p_\theta(y \mid x)$를 응답 길이 64로 나눈 값이고, prompt 다섯의 평균이다. 어느 방법으로 만들었든 원래 모델 distribution $p_\theta$($\tau = 1$, 자르지 않음)로 매긴다. top-k나 $\tau = 0.7$로 바꾼 distribution으로 매기면 방법마다 다른 자로 재는 셈이 되기 때문이다.

> **표준과 관례** rep-4는 Welleck 등의 seq-rep-n 식(그들의 식 (10))에 $n = 4$를 넣은 것이다 [@Welleck2019]. 원 논문은 prefix 50 token, 이어 쓰기 100 token으로 쟀고 [@Welleck2019], 이 장은 직접 쓴 prompt와 64 token이다. distinct-2는 Li 등이 말로 준 정의를 따랐다 [@Li2016]. Holtzman 등의 반복 지표는 처음 200 token 안에서 길이 2 이상의 구절이 생성 끝에서 세 번 이상 반복되면 반복으로 세는 다른 정의라 [@Holtzman2020], 그 수치를 rep-4와 나란히 놓지 않는다.

### 6.2 설정

[코드 폴더](../code/part07/07-03-decoding/README.md)의 `compare_methods.py`다. 아래 값은 실행 전에 정해 두었다.

- SmolLM2-135M, float32, CPU. 직접 쓴 영어 prompt 다섯(「The capital of France is」, 「Once upon a time, there was a little」, 「The best way to learn a new language is」, 「In the morning, I usually」, 「Scientists have discovered that」) 뒤에 새 token 64개를 만든다. `min_new_tokens`와 `max_new_tokens`를 모두 64로 두어, 모든 조건에서 64 token 전에는 EOS가 막힌다.
- 조건 여섯: greedy, beam 4(기본 설정), $\tau = 0.7$, $\tau = 1.0$, top-k 50, top-p 0.9. sampling 넷은 따로 적지 않은 값을 끈다(`top_k=0`, `top_p=1.0`, top-k 50과 top-p 0.9는 $\tau = 1$).
- sampling은 생성마다 `torch.manual_seed`를 부르고 seed 5~9로 다섯 번 돈다. greedy와 beam 4는 무작위가 없어 한 번이다.

**가설(실행 전에 정함).** H1: greedy와 beam 4의 rep-4 평균이 sampling 네 조건 모두보다 크다(seed 5~9 모두). H2: $\tau = 1.0$의 응답 token당 평균 log 확률이 여섯 조건 가운데 가장 낮다(seed 5~9 모두). 두 가설은 본 실행 전의 시험 실행(seed 0·1)에서 정했고, 확인 실행은 시험과 같은 prompt 다섯에서 seed만 5~9로 바꿨다. 그래서 이 확인은 seed가 바뀌어도 성립하는지를 보는 것이지, 새 prompt에서 성립한다는 증거가 아니다.

### 6.3 결과

seed 5~9의 결과다. greedy와 beam 4는 값 하나이고, sampling 넷은 다섯 seed의 최솟값~최댓값이다.

| 조건 | rep-4(prompt 다섯 평균) | distinct-2 | 응답 token당 평균 log 확률 |
|---|---|---|---|
| greedy | 0.570 | 0.378 | −0.653 |
| beam 4 | 0.413 | 0.506 | −0.582 |
| $\tau = 0.7$ | 0.003~0.030 | 0.809~0.891 | −1.775~−1.611 |
| $\tau = 1.0$ | 0.000~0.016 | 0.891~0.950 | −3.312~−2.821 |
| top-k 50 | 0.000~0.010 | 0.875~0.934 | −2.576~−2.225 |
| top-p 0.9 | 0.000~0.013 | 0.903~0.928 | −2.670~−2.178 |

![방법별 distinct-2와 응답 token당 평균 log 확률](../figures/07-03-scatter.svg)

그림: 점 하나가 한 조건·한 seed의 응답 다섯이다. 오른쪽일수록 응답들이 다양하고, 위쪽일수록 원래 모델 distribution에서 그럴듯하다.

**판정.** sampling 네 조건의 rep-4는 가장 큰 것이 0.030이고, greedy와 beam 4는 0.570·0.413이라 H1이 다섯 seed 모두에서 성립했다. $\tau = 1.0$의 평균 log 확률은 다섯 seed 모두 여섯 조건 가운데 가장 낮았고, 다음으로 낮은 조건과의 차이는 0.220~0.961이었다. H2도 성립했다. 같은 스크립트를 새 프로세스로 한 번 더 돌린 출력은 처음과 같았다.

prompt별로 보면 평균이 가리는 것이 있다. 「Once upon a time, there was a little」에서는 greedy와 beam 4의 rep-4도 0이었다. 64 token 안에서 같은 4-gram이 반복되지 않은 것이다. 나머지 넷에서는 greedy가 0.639~0.787, beam 4가 0.262~0.738이었다. H1은 prompt 다섯의 평균에 대한 가설이고, 모든 prompt에서 search가 반복한다는 뜻은 아니다.

「The capital of France is」의 응답 앞부분이다(sampling은 seed 5).

| 조건 | 응답(64 token 중 앞부분) |
|---|---|
| greedy | the capital of the country. The capital of France is the capital of the country. The capital of France is … |
| beam 4 | called Paris. It is the largest city in France and the capital of the department of the department of the department of … |
| $\tau = 0.7$ | the city of Paris. It is the capital of the autonomous department of the department of Alsace. … |
| $\tau = 1.0$ | the city of Paris and the Mediterranean sea. • A major part of possessions in Africa and the Middle East belong to France; … |
| top-p 0.9 | the city of Paris and the Mediterranean sea. • A major part of France is in the Pyrenees Mountains, … |

beam 4는 「called Paris.」로 반복 없이 시작했지만, 뒤에서는 「of the department」를 끝까지 반복했다. $\tau = 1.0$과 top-p 0.9는 같은 seed라 앞부분이 같다가 갈라졌다. 자르지 않은 쪽은 뒤로 갈수록 「The Carrier Trekking of Africa」처럼 앞 문맥과 이어지지 않는 말이 섞였다.

### 6.4 읽는 법

**확률과 반복이 함께 움직였다.** 원래 distribution으로 매긴 평균 log 확률은 beam 4 > greedy > $\tau = 0.7$ > top-k 50·top-p 0.9 > $\tau = 1.0$ 순이었고, rep-4는 대체로 그 반대 순서였다. 확률이 높은 열을 고를수록 반복이 많았다. beam 4는 greedy보다 평균 log 확률이 높으면서 rep-4는 낮았지만, sampling과 비교하면 여전히 열 배 이상 반복했다. §2.3에서 본 대로 반복된 구절은 반복할수록 확률이 커진다. 확률이 높은 열을 찾는 방법은 그 고리 쪽으로 끌려간다.

**$\tau = 1$은 가장 덜 그럴듯하다.** $\tau = 1.0$은 distinct-2가 가장 높은 쪽이고 평균 log 확률은 가장 낮았다. 응답 token 확률의 geometric mean(기하평균)이 $e^{-3} \approx 0.05$ 정도인 셈이다. tail에서 뽑힌 token이 섞였기 때문이다. top-k 50과 top-p 0.9는 tail을 잘라 distinct-2를 거의 잃지 않으면서 평균 log 확률을 끌어올렸다. $\tau = 0.7$은 그보다 더 확률 쪽으로 옮겨 갔고, rep-4가 sampling 가운데 가장 컸다. Holtzman 등도 모든 확률적 방법이 $\tau$·$k$·$p$ 같은 값을 너무 낮게 두면 지나치게 잘라 greedy를 닮게 되어 반복 문제를 겪는다고 쓴다 [@Holtzman2020].

**큰 모델의 결과는 그 조건으로 읽는다.** Holtzman 등은 GPT-2 Large(762M parameter(파라미터))로 WebText 보류분 문서의 첫 단락을 조건으로 5,000개 글을 생성했다 [@Holtzman2020]. 문서 끝 token이나 최대 200 token에서 멈췄다 [@Holtzman2020]. 그들의 표 1에서 반복 비율(위 「표준과 관례」의 정의)은 greedy 73.66%, beam(폭 16) 28.94%, pure sampling 0.22%, top-k 40 0.78%, nucleus $p = 0.95$ 0.36%, 사람 글 0.28%였다 [@Holtzman2020]. 생성한 글을 그 모델로 잰 perplexity는 greedy 1.50, beam 1.48, pure sampling 22.73, top-k 40 6.88, nucleus 13.13, 사람 글 12.38이었다 [@Holtzman2020]. perplexity는 $\exp(-\text{token당 평균 log 확률})$이라 token당 평균 log 확률이 높을수록 낮다. 자세한 정의는 [7.4장 §2.1](07-04-language-model-evaluation.md#21-정의-cross-entropy의-exp)에서 본다. 저자들은 좋은 생성 방법이 사람 글과 비슷한 perplexity의 글을 내야 한다고 보고, 더 낮은 perplexity의 글은 다양성이 낮고 반복 고리에 빠지기 쉽다고 쓴다 [@Holtzman2020]. Welleck 등은 Wikitext-103으로 학습한 Transformer language model에서 greedy로 이어 쓴 글의 반복 n-gram 비율이 평균 43%로, 사람 글 0.5%를 크게 넘었다고 보고한다 [@Welleck2019]. GPT-2에서는 greedy뿐 아니라 top-k·nucleus sampling도 $k$·$p$를 어떤 값으로 두면 반복을 보였고, greedy가 가장 심했다 [@Welleck2019]. 이 장의 측정과 방향이 같지만 모델·데이터·지표·길이가 모두 다르므로 수치를 나란히 비교하지 않는다.

**이 측정이 말하지 않는 것.** 135M 영어 base model(베이스 모델), 직접 쓴 prompt 다섯, 64 token의 결과다. 「top-p 0.9가 가장 좋다」 같은 품질 판정은 하지 않았다. rep-4와 distinct-2는 반복과 다양성을 잴 뿐이고, 글이 맞는지·읽을 만한지는 재지 않는다. 그런 판단에는 사람이나 다른 평가가 필요하다([7.4장 §6](07-04-language-model-evaluation.md#6-human-evaluation과-llm-평가)).

> **핵심** SmolLM2-135M, prompt 다섯, 64 token에서 greedy와 beam 4는 rep-4가 0.570·0.413으로 sampling(0.000~0.030)보다 훨씬 많이 반복했고, 원래 distribution으로 매긴 평균 log 확률은 가장 높았다. 자르지 않은 $\tau = 1$은 가장 덜 그럴듯했다. top-k 50과 top-p 0.9는 평균 log 확률이 그 사이에 있었고, distinct-2는 $\tau = 1$과 범위가 겹쳤다.

## 7. 멈춤·반복 제어와 고르는 기준

### 7.1 멈춤

생성은 EOS가 나오거나 `max_new_tokens`에 닿으면 멈춘다([7.2장 §2.1](07-02-llm-generation.md#21-고르고-붙이고-다시-넣는다)의 직접 짠 루프에서 본 멈춤 단계다). `EosTokenCriteria`는 end-of-sequence token이 생성되면 멈추며, 기본으로 `model.generation_config.eos_token_id`를 쓴다 [@HuggingFace2026w]. 멈춤을 조절하는 인자가 둘 더 있다.

- **`min_new_tokens`.** prompt를 빼고 생성할 최소 token 수다 [@HuggingFace2026u]. `MinNewTokensLengthLogitsProcessor`가 새 token 수가 이 값에 못 미치는 동안 EOS의 점수를 $-\infty$로 두어 확률을 0으로 만든다 [@HuggingFace2026w]. §3.3과 §6의 실험이 이것으로 길이를 고정했다.
- **`stop_strings`.** 모델이 출력하면 생성을 끝낼 문자열이다 [@HuggingFace2026u]. `StopStringCriteria`는 멈춤 문자열을 완성하는 token이 생성되는 즉시 멈추고, 문자열이 token 경계에 걸쳐도 잡는다 [@HuggingFace2026w]. 쓰려면 `generate`에 tokenizer를 넘겨야 한다 [@HuggingFace2026w]. 「다음 질문」 같은 형식 표시가 나오면 끊어야 하는 생성에 쓴다.

### 7.2 반복을 막는 규칙

§6에서 본 반복을 decoding 쪽에서 직접 막는 규칙도 있다. 둘 다 logits processor이고, sampling이든 아니든 `repetition_penalty`가 1.0이 아니거나 `no_repeat_ngram_size`가 0보다 크면 목록에 들어간다 [@HuggingFace2026w].

**repetition penalty.** Keskar 등의 CTRL 논문은 이미 생성한 token의 점수를 깎아 반복을 막는 penalized sampling을 쓰고, 이것을 학습에는 쓰지 않는다 [@Keskar2019]. 생성한 token 목록 $g$에 대해 다음과 같다 [@Keskar2019].

$$p_i = \frac{\exp\big(x_i / (\tau \cdot I(i \in g))\big)}{\sum_j \exp\big(x_j / (\tau \cdot I(j \in g))\big)}$$

$x_i$는 token $i$의 점수, $I(c)$는 $c$가 참이면 $\theta$, 아니면 1이다. 이 $\theta$는 원 논문의 기호로 penalty 값이고, $p_\theta$의 모델 parameter와 다르다. 이미 나온 token의 점수를 $\theta$로 한 번 더 나누는 것이다. 저자들은 greedy sampling과 $\theta \approx 1.2$가 사실에 맞는 생성과 반복 없음 사이의 균형이 좋았다고 쓰고, $\theta = 1$이면 penalty가 없는 식과 같다 [@Keskar2019]. transformers의 `repetition_penalty`도 CTRL 논문을 가리키고 1.0이면 벌점이 없다 [@HuggingFace2026u].

> **표준과 관례** repetition penalty의 정의는 논문과 라이브러리가 다르다. CTRL 논문의 식은 생성한 token의 점수를 $\theta$로 나눈다 [@Keskar2019]. 점수가 음수면 나눌 때 오히려 커진다. transformers의 `RepetitionPenaltyLogitsProcessor`는 이미 나온 token의 점수가 음수면 penalty를 곱하고 양수면 penalty로 나누어, 어느 쪽이든 점수를 깎는다 [@HuggingFace2026w]. 또 대부분의 large language model(LLM, 대규모 언어 모델) 같은 decoder-only 모델에서는 기본으로 prompt token도 대상에 든다 [@HuggingFace2026w]. 같은 「repetition penalty 1.2」라도 구현마다 결과가 다를 수 있다.

**no_repeat_ngram_size.** 0보다 크게 두면 그 크기의 n-gram은 한 번만 나올 수 있다 [@HuggingFace2026u]. `NoRepeatNGramLogitsProcessor`는 이미 나온 n-gram을 다시 완성할 token의 점수를 $-\infty$로 두고, decoder-only 모델에서는 prompt도 n-gram에 넣는다 [@HuggingFace2026w].

### 7.3 기본값은 어디서 오나

`generate`에 decoding 인자를 주지 않으면 무엇이 쓰이나. SmolLM2의 `generation_config.json`에는 bos·eos id 0만 있다 [@HuggingFace2025]. 아래 블록은 모델의 생성 설정을 읽고, greedy 32 token을 반복 제어 없이, `repetition_penalty=1.2`로, `no_repeat_ngram_size=3`으로 만든다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
gc = model.generation_config                             # 모델이 정한 생성 설정
print({k: getattr(gc, k) for k in ("eos_token_id", "do_sample", "temperature", "top_k", "top_p")})
ids = tok("The capital of France is", return_tensors="pt")["input_ids"]
for kw in ({}, {"repetition_penalty": 1.2}, {"no_repeat_ngram_size": 3}):
    out = model.generate(ids, do_sample=False, max_new_tokens=32, **kw)   # 모두 greedy
    print(kw, repr(tok.decode(out[0, ids.size(1):])))
```

```text
{'eos_token_id': 0, 'do_sample': None, 'temperature': None, 'top_k': None, 'top_p': None}
{} ' the capital of the country.\n\nThe capital of France is the capital of the country.\n\nThe capital of France is the capital of the country.'
{'repetition_penalty': 1.2} " the city of Paris. It has a population of 10 million people and it’s one of Europe's most important cities, with its famous museums such"
{'no_repeat_ngram_size': 3} ' the capital of the country.\n\nThe capital is the largest city in France. It is the seat of the French government and the seat for the French Parliament'
```

모델의 설정에서 `do_sample`·`temperature`·`top_k`·`top_p`는 `None`이다. 값이 비어 있으면 `generate` 안에서 기본값이 들어간다. 소스가 「모델도 사용자도 정하지 않았을 때」 쓰는 값은 `max_length` 20, `do_sample` False, `num_beams` 1, `temperature` 1.0, `top_k` 50, `top_p` 1.0, `repetition_penalty` 1.0, `length_penalty` 1.0, `no_repeat_ngram_size` 0, `early_stopping` False 등이다 [@HuggingFace2026w]. `stop_strings`와 `min_p`는 따로 주지 않으면 `None`이다 [@HuggingFace2026w]. 문서도 따로 정하지 않으면 greedy search로 새 token을 최대 20개 만든다고 쓴다 [@HuggingFace2026u]. SmolLM2의 설정 파일은 이 값들을 바꾸지 않으므로, 인자 없이 `generate`를 부르면 이 동작이 된다. 모델마다 `generation_config.json`이 다른 값을 적어 둘 수 있으므로, 같은 `generate` 호출이라도 모델에 따라 decoding이 달라질 수 있다.

반복 제어 없이는 7.2장과 같은 반복이다. `repetition_penalty=1.2`면 이미 나온 token(prompt의 「capital」·「France」 포함)의 점수가 깎여 「the city of Paris.」로 시작하는 다른 글이 나왔다. `no_repeat_ngram_size=3`이면 「the capital of the country.」까지는 같지만, 그 뒤에 이미 나온 3-gram을 다시 쓰지 못해 「The capital is the largest city…」로 갈라졌다. 두 규칙 모두 반복을 막았을 뿐이고, 만든 문장의 내용이 맞는지는 보장하지 않는다.

`num_beams`와 `do_sample`로 고르는 생성 방식에는 greedy(§2.1)·beam search(§3.3)·multinomial sampling(§4.1) 말고도, 둘을 함께 켠(`num_beams>1`, `do_sample=True`) beam-search multinomial sampling이 있다 [@HuggingFace2026u]. 이 방식은 매 step 후보 가운데 누적 log 확률이 큰 것을 고르는 대신, 누적 점수에 softmax를 건 distribution에서 후보를 비복원으로 뽑는다 [@HuggingFace2026w].

### 7.4 고르는 기준

방법을 고르는 기준은 task에서 나온다. 다음 표는 이 장의 측정과 위 출처에서 나온 정리다.

| 상황 | 고르는 법 | 까닭 |
|---|---|---|
| 답이 하나에 가까운 task(짧은 답, 형식이 정해진 출력, 번역처럼 입력에 묶인 생성) | greedy, beam search, 또는 낮은 $\tau$ | 가장 그럴듯한 답이 원하는 답에 가깝다. 입력에 묶인 생성에서는 beam search를 흔히 쓴다(§3.6) |
| 긴 자유 글 | top-p(흔히 0.9 이상 1 미만)나 top-k로 tail을 자르고 뽑는다 | search는 반복에 빠지기 쉽고, 자르지 않은 sampling은 tail의 엉뚱한 token을 섞는다(§6) |
| 같은 prompt에서 여러 답을 만들어 고르기 | seed를 바꿔 가며 sampling | search는 같은 답만 낸다. 여러 답에서 고르는 방법은 12.6장 |
| 결과를 다시 내야 함 | greedy, 또는 seed와 환경을 고정한 sampling | 같은 버전·같은 기계에서만 같은 결과를 기대할 수 있다(§4.1) |

Holtzman 등은 실제로 $k$가 100보다 큰 경우는 드물고 $p$는 보통 $[0.9, 1)$ 범위라고 쓴다 [@Holtzman2020]. 이 값들은 관례이지 정답이 아니다. 작은 language model을 직접 만들 때는 decoding 기본값도 tokenizer처럼 모델과 함께 정해 적어 둘 설정이다. 그 결정은 14.3장에서 다시 모은다. prompt의 형식이 결과를 바꾸는 일은 9.2장에서 본다.

decoding을 바꾸지 않고 생성을 빠르게 하는 방법도 있다. Leviathan 등은 큰 autoregressive model(자기회귀 모델)에서 token $K$개를 decoding하려면 모델을 $K$번 차례로 돌려야 한다고 쓰고 [@Leviathan2023], 여러 token을 병렬로 계산해 출력 distribution을 바꾸지 않고 더 빨리 sampling하는 speculative decoding을 제안했다 [@Leviathan2023]. T5-XXL에서 표준 T5X 구현보다 2~3배 빨랐고 출력은 같았다 [@Leviathan2023]. 이 방법은 13.2장에서 본다.

> **핵심** 생성은 EOS, `max_new_tokens`, `stop_strings`로 멈추고, `min_new_tokens`로 최소 길이를 강제한다. repetition penalty와 `no_repeat_ngram_size`는 반복을 decoding 쪽에서 막지만 정의가 구현마다 다르다. 인자를 주지 않으면 `generation_config.json`과 transformers의 기본값(`top_k` 50 등)이 쓰인다. 답이 하나에 가까우면 search나 낮은 $\tau$를, 긴 자유 글이면 tail을 자른 sampling을 고른다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| decoding과 decoder | decoder는 모델 구조의 한 부분이다. decoding은 모델이 낸 distribution에서 token을 고르는 규칙이고, 모델 밖에 있다 |
| decode 단계, tokenizer의 decode와 decoding | decode 단계는 prefill 뒤에 새 token을 하나씩 넣는 생성 단계다(7.2장). tokenizer의 decode는 token id 열을 글로 되돌리는 일이다(7.1장). decoding은 decode 단계의 매 step에서 token을 고르는 법이다 |
| beam search와 sampling | beam search는 확률이 높은 열을 찾는 search라 같은 입력에 같은 열을 낸다. sampling은 무작위로 뽑아 seed마다 다른 열을 낼 수 있다 |
| temperature 0과 greedy | $\tau \to 0$의 극한은 동점이 없으면 greedy와 같은 선택이다. transformers는 temperature 0을 오류로 막고 `do_sample=False`를 쓰게 한다 |
| top-k sampling과 top-k accuracy | top-k sampling은 상위 $k$개 안에서 뽑는 decoding 규칙이다. top-k accuracy는 정답이 상위 $k$개 안에 들면 맞힌 것으로 세는 evaluation metric이다(3.6장) |
| top-p와 「확률이 p 이상인 token」 | top-p는 확률이 큰 순으로 더한 합이 $p$에 닿는 가장 작은 집합이다. 확률 $p$ 이상인 token을 고르는 것이 아니다 |
| sequence log 확률과 평균 log 확률 | 합 $\log p_\theta(y \mid x)$는 응답이 길수록 내려간다. 응답 길이로 나눈 평균은 길이가 다른 응답을 비교할 때 쓴다 |
| 고른 distribution의 확률과 원래 distribution의 확률 | $\tau$·top-k·top-p는 뽑을 때의 distribution을 바꾼다. 방법끼리 비교하는 log 확률은 원래 distribution $p_\theta$로 매긴다 |
| beam 폭을 넓히면 더 좋은 열 | 넓은 beam이 대체로 더 그럴듯한 열을 찾지만 보장은 없다. SmolLM2의 한 prompt에서 beam 4가 greedy보다 낮은 열을 냈다 |
| seed 고정과 재현 | 같은 버전·같은 기계에서는 같은 seed가 같은 token을 냈다. PyTorch는 버전·platform·CPU와 GPU 사이의 재현을 보장하지 않는다 |

## 정리

- decoding은 language model이 낸 다음 token의 distribution에서 token을 고르는 규칙이다. 모델은 그대로 두고 규칙만 바꿔도 출력이 달라진다. 확률이 높은 열을 찾는 search(greedy, beam search)와 무작위로 뽑는 sampling이 있다.
- 열이 얼마나 그럴듯한지는 prompt를 조건으로 응답 token의 log 확률만 더한 $\log p_\theta(y \mid x)$로 잰다. 이 합은 응답이 길수록 내려가므로, 길이가 다른 열을 비교하는 beam search는 length normalization을 두기도 한다.
- greedy decoding은 step마다 가장 큰 token을 골라 첫 token은 작아도 뒤가 몰린 열을 놓친다. beam search는 부분 열 $B$개를 들고 가 그런 열을 찾지만 근사다. EOS를 막아 길이를 같게 한 조건에서 직접 짠 beam search는 transformers와 열·점수가 같았고, 한 prompt에서는 beam 4가 greedy보다 낮은 열을 냈다.
- temperature $\tau$는 logit을 나눠 distribution을 뾰족하게 하거나 평평하게 한다. top-k는 상위 $k$개, top-p는 누적 확률이 $p$에 닿는 가장 작은 집합을 남겨 뽑는다. transformers는 temperature → top-k → top-p 순서로 걸고, `do_sample=True`의 `top_k` 기본값은 50이다.
- SmolLM2-135M에서 greedy와 beam 4는 rep-4 0.570·0.413으로 sampling(0.000~0.030)보다 훨씬 많이 반복했고, 원래 distribution으로 매긴 평균 log 확률은 가장 높았다. 자르지 않은 $\tau = 1$은 가장 덜 그럴듯했고, distinct-2는 top-k 50·top-p 0.9와 범위가 겹쳤다. 이것은 이 모델과 이 prompt 다섯의 경향이다.
- 생성은 EOS, `max_new_tokens`, `stop_strings`로 멈춘다. repetition penalty와 `no_repeat_ngram_size`는 반복을 decoding 쪽에서 막지만 정의가 구현마다 다르다. 답이 하나에 가까우면 search나 낮은 $\tau$를, 긴 자유 글이면 tail을 자른 sampling을 고른다.

## 확인 문제

1. §2.2의 트리에서 greedy와 폭 2의 beam search가 고르는 열과 그 확률을 구하라.
2. 다음 token의 distribution이 $[0.5, 0.2, 0.15, 0.1, 0.05]$일 때 top-p $p = 0.8$의 nucleus는 어느 token들이고, 다시 나눈 확률은 얼마인가?
3. 두 token의 logit 차이가 0.5다. $\tau = 0.5$를 걸면 logit 차이와 두 token의 확률 비는 어떻게 바뀌나?
4. 「The capital of France is」에서 beam 4는 64 token 동안 「of the department」를 반복했다. greedy보다 확률이 높은 열을 찾는 beam search가 반복을 줄이지 못한 까닭은 무엇인가?
5. 같은 질문에 대한 답을 여러 개 만들어 그 가운데서 고르려 한다. greedy decoding을 쓰지 않는 까닭은 무엇인가?

<details>
<summary>답</summary>

1. greedy는 첫 step에서 0.5인 `" nice"`를, 둘째 step에서 0.4인 `"."`를 골라 `" nice."`를 낸다. 확률은 $0.5 \times 0.4 = 0.20$, log 확률은 −1.609다. 폭 2는 첫 step에서 `" nice"`와 `" very"`를 남기고, 둘째 step의 후보 6개 가운데 `" very nice"`($0.4 \times 0.9 = 0.36$)와 `" nice."`(0.20)를 남긴다. 고르는 열은 `" very nice"`, 확률 0.36, log 확률 −1.022다. 아홉 열 가운데 최댓값과 같다.
2. 확률이 큰 순으로 더하면 0.5, 0.7, 0.85다. 둘째까지는 0.8에 못 미치고 셋째에서 0.8을 넘으므로 nucleus는 처음 세 token이다. 합 $p' = 0.85$로 나눈다.

    $$\frac{0.5}{0.85} \approx 0.588, \quad \frac{0.2}{0.85} \approx 0.235, \quad \frac{0.15}{0.85} \approx 0.176$$

    나머지 두 token은 0이 된다.
3. logit을 0.5로 나누므로 차이도 2배인 1.0이 된다. softmax에서 두 token의 확률 비는 logit 차이의 exp이므로 $e^{0.5} \approx 1.649$에서 $e^{1.0} \approx 2.718$로 커진다. 큰 쪽으로 더 몰린다.
4. beam search는 log 확률의 합이 큰 열을 찾는다. 반복에는 벌점을 주지 않는다. Holtzman 등이 보인 대로 반복된 구절은 반복할수록 확률이 커지므로, 한 번 반복이 시작되면 그 열의 합이 높게 유지된다. 확률이 높은 열을 더 잘 찾는 방법일수록 이 고리 쪽으로 끌려간다. §6에서도 beam 4는 greedy보다 평균 log 확률이 높았지만 rep-4는 0.413으로 sampling보다 훨씬 컸다. 반복을 줄이려면 sampling으로 tail을 자르거나 repetition penalty·`no_repeat_ngram_size` 같은 규칙을 따로 걸어야 한다.
5. greedy에는 무작위가 없어 같은 모델·prompt·환경에서는 몇 번을 돌려도 같은 답 하나만 나온다. 여러 답에서 고르려면 답들이 서로 달라야 하므로 sampling을 seed를 바꿔 가며 돌린다. §6에서 sampling 조건은 seed마다 다른 응답을 냈다. 여러 답을 만들어 고르는 방법은 12.6장에서 본다.

</details>

## 더 읽을거리

- [@Holtzman2020] §1·§3·§4. 확률이 높은 글이 왜 사람 글과 다른지, top-k의 고정된 $k$가 왜 문맥마다 맞지 않는지를 보이고 nucleus sampling을 제안한다. 표 1에서 decoding 방법마다 perplexity와 반복을 비교한다
- [@Fan2018] §5.4. 이야기 생성에서 top-k sampling을 쓰고 beam search와 비교한다
- [@Welleck2019] §2·§4·§6.1. 결정적·확률적 decoding을 한 틀로 정리하고, seq-rep-n 같은 반복 지표를 정의한다
- [@Li2016] §5.2. 응답의 다양성을 재는 distinct-1·distinct-2를 정의한다
- [@Wu2016] §7. beam search의 length normalization과 coverage penalty를 설명한다
- [@Keskar2019] §4.1. temperature를 건 sampling과, 이미 나온 token의 점수를 깎는 penalized sampling을 설명한다
- [@HuggingFace2026u] transformers의 「Generation strategies」와 `GenerationConfig`. decoding 인자의 뜻과 기본값을 정리한다
