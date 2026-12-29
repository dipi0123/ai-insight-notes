# 7.2 LLM이 글을 만드는 과정

> **수준** L3 · **선수** [5.7 encoder·decoder·encoder-decoder](../part05-architectures/05-07-encoder-decoder.md), [7.1 tokenization](07-01-tokenization.md) · **이 장의 질문** decoder-only 언어 모델은 입력을 받아 어떻게 다음 토큰을 고르나? KV cache는 무엇을 아끼나?

## 한눈에

- decoder-only language model(언어 모델)은 token(토큰) 열을 받아 위치마다 vocabulary(어휘) 크기의 logit(로짓)을 낸다. 위치 $t$의 logits는 다음 token $x_{t+1}$의 distribution(분포)을 정하고, 글을 만들 때는 마지막 위치의 distribution만 쓴다. SmolLM2-135M에 「The capital of France is」를 넣으면 다음 token은 `' the'`가 0.262, `' Paris'`가 0.094였다.
- 생성은 distribution에서 token 하나를 고르고, 열 끝에 붙이고, 다시 넣기를 end-of-sequence token(EOS)이나 길이 제한까지 반복한다. 새 token 하나에 forward pass(순전파)가 한 번 든다. 직접 짠 greedy 루프는 `model.generate`와 token 열이 같았고, 64 token 동안 같은 문장을 반복했다.
- cache 없이 step마다 열 전체를 다시 넣으면 앞 위치의 계산을 매번 반복한다. prompt(프롬프트) 512 token 뒤에 32 token을 만들 때 넣는 token은 16,880개, 곱셈은 약 2.1조 번이다. 처음에 prompt 전체를 한 번 넣는 prefill과 새 token 하나씩 넣는 decode로 나누면 넣는 token은 543개다.
- KV cache는 layer(층)마다 앞 위치의 key(키)·value(값)를 저장해 decode step이 새 token 하나만 계산하게 한다. causal mask 때문에 앞 위치의 key·value가 뒤 token에 따라 바뀌지 않아서 가능하다. SmolLM2에서 token 열은 cache가 있든 없든 같았고, 시간은 prompt 512 token에서 9.4배 줄었다. 대가는 메모리다. float32에서 token 하나에 46,080바이트, 8,192 token이면 377,487,360바이트다.
- 학습은 정답 열을 한 번에 넣어 모든 위치를 함께 맞히고(teacher forcing), 생성은 모델 자신의 출력을 넣는다. 이 입력의 차이를 exposure bias라 부른다. 단어 옮겨 쓰기 task(과제)에서 첫 오류 뒤 위치의 accuracy(정확도)는 정답 접두사를 넣으면 0.80~0.83, 자기 접두사를 넣으면 0.02~0.03이었다. 이 차이가 일반적인 생성 품질을 얼마나 해치는지는 문헌 사이에 다툼이 있다.

## 1. 글에서 다음 token의 distribution까지

### 1.1 생성은 chain rule of probability를 왼쪽부터 채우는 것

[2.3장 §5](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)에서 chain rule of probability(확률의 연쇄 법칙)로 문장의 확률을 「앞 token이 주어질 때 다음 token의 확률」의 곱으로 쪼갰다. token 열 $x_1, \dots, x_T$에 쓰면 다음과 같다.

$$p_\theta(x_1, \dots, x_T) = \prod_{t=1}^{T} p_\theta(x_t \mid x_{<t})$$

$x_t$는 위치 $t$의 token id(토큰 ID), $x_{<t}$는 그 앞의 $x_1, \dots, x_{t-1}$이다($t = 1$이면 비어 있다). $p_\theta$는 parameter(파라미터) $\theta$를 가진 모델이 정하는 확률이다. Radford 등도 언어에 자연스러운 순서가 있어 기호 열의 joint probability(결합 확률)를 conditional probability(조건부 확률)의 곱으로 분해하는 것이 흔하다고 쓴다 [@Radford2019]. 이 분해 덕분에 $p(x)$에서 sampling(샘플링)과 확률 추정을 다루기 쉬워진다 [@Radford2019].

글을 만드는 일은 이 곱을 왼쪽부터 하나씩 채우는 것이다. prompt $x_1, \dots, x_{T_0}$가 주어지면 $p_\theta(\cdot \mid x_{\le T_0})$에서 $x_{T_0+1}$을 고르고, 그것을 조건에 더해 $x_{T_0+2}$를 고른다. 새로 만드는 token 수를 $N$이라 하면 열은 $T = T_0 + N$까지 자란다. 확률을 곱해 가면 금방 0에 가까워지므로, 코드는 [2.3장 §6](../part02-math-and-tools/02-03-probability-statistics.md#6-exp와-log)대로 log 확률을 더해 가며 들고 다닌다.

$$\log p_\theta(x_1, \dots, x_T) = \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

응답 부분의 log 확률만 더한 값이 decoding(디코딩, distribution에서 다음 token을 고르는 규칙)에서 어떻게 쓰이는지는 [7.3장 §1.3](07-03-decoding.md#13-응답의-sequence-log-확률)에서, 학습에서는 9.3장과 10부에서 본다.

### 1.2 글이 logits가 되는 길

모델 안에서 이 distribution이 나오는 길을 SmolLM2-135M으로 따라간다. [5.7장 §3.2](../part05-architectures/05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)에서 본 decoder-only 모델이다.

```mermaid
flowchart TD
  A["글: The capital of France is"] --> B["tokenizer(토크나이저)<br/>token id (B, T)"]
  B --> C["embedding(임베딩)<br/>(B, T, D)"]
  C --> D["decoder(디코더) block × L<br/>causal self-attention + FFN<br/>(B, T, D)"]
  D --> E["마지막 normalization(정규화)<br/>(B, T, D)"]
  E --> F["LM head: linear D → V<br/>logits (B, T, V)"]
  F --> G["마지막 위치 logits (B, V)<br/>softmax(소프트맥스) → 다음 token의 distribution"]
```

그림: 글에서 다음 token의 distribution까지. SmolLM2-135M은 $D = 576$, $L = 30$, $V = 49152$다. 위치마다 logits가 나오지만 글을 만들 때는 마지막 위치만 쓴다.

[7.1장](07-01-tokenization.md#2-tokenizer의-파이프라인)의 tokenizer가 글을 id 열 `(B, T)`로 바꾼다. Llama 구현의 token embedding은 `nn.Embedding(vocab_size, hidden_size)`이고 [@HuggingFace2026m], id마다 `(V, D)` matrix(행렬)의 행을 꺼내 `(B, T, D)`를 만든다. decoder layer를 차례로 지난 hidden state(은닉 상태)에는 마지막 normalization이 한 번 더 걸린다 [@HuggingFace2026m]. 그 결과를 bias(편향) 없는 `nn.Linear(hidden_size, vocab_size)`인 `lm_head`에 넣어 logits를 만든다 [@HuggingFace2026m]. transformers 소스의 출력 설명은 이 logits를 language modeling head의 예측 점수, 곧 softmax 전의 vocabulary token별 점수라고 적고 [@HuggingFace2026w], shape를 `(batch_size, sequence_length, config.vocab_size)`로 적는다 [@HuggingFace2026w]. 이 마지막 linear 변환을 LM head(language modeling head)라 부른다.

원 Transformer도 decoder 출력을 학습한 linear 변환과 softmax로 다음 token 확률로 바꿨고, 입력 embedding과 softmax 앞 linear 변환이 같은 weight(가중치) matrix를 공유했다 [@Vaswani2017]. GPT도 마지막 layer의 hidden state $\mathbf{h}$에 token embedding matrix $\mathbf{W}_e$의 transpose(전치)를 곱해 softmax로 distribution을 만든다 [@Radford2018]. [5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying)의 weight tying이다. SmolLM2의 `config.json`도 `tie_word_embeddings`를 true로 둔다 [@HuggingFace2025].

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ids = tok("The capital of France is", return_tensors="pt")["input_ids"]   # (B, T)
with torch.no_grad():
    logits = model(ids).logits                                  # (B, T, V)
print(tuple(ids.shape), tuple(logits.shape), tuple(model.lm_head.weight.shape))
logp = torch.log_softmax(logits[0, -1], dim=-1)                 # 마지막 위치: 다음 token의 distribution
top = logp.topk(5)
for lp, i in zip(top.values, top.indices):
    print(repr(tok.decode(i)), round(lp.exp().item(), 4), round(lp.item(), 3))
print(model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())
```

```text
(1, 5) (1, 5, 49152) (49152, 576)
' the' 0.2617 -1.341
' Paris' 0.0938 -2.366
' located' 0.0731 -2.616
' called' 0.0439 -3.127
' a' 0.0392 -3.239
True
```

이 블록과 이 장의 다른 SmolLM2 블록은 [5.7장 §3.2](../part05-architectures/05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)와 같은 revision을 float32로 불러오고, 캐시만 읽도록 `HF_HUB_OFFLINE=1`을 붙여 돌렸다. prompt는 token 5개이고 logits는 `(1, 5, 49152)`다. `lm_head`의 weight는 `(V, D)` = `(49152, 576)`이고 embedding과 같은 메모리를 가리킨다. 마지막 위치의 distribution에서 가장 큰 것은 `' the'`(0.2617)이고 `' Paris'`는 0.0938로 둘째다. 모델은 답 하나가 아니라 vocabulary 49,152개 전체에 확률을 낸다. 이 가운데 무엇을 고를지는 따로 정하는 규칙이고, [7.3장](07-03-decoding.md)에서 본다. 셋째 열은 같은 확률의 log다. 상위 다섯 확률을 더해도 0.512라 나머지 0.488이 다른 token 49,147개에 흩어져 있다.

### 1.3 logits의 위치와 다음 token

logits는 위치마다 하나씩 나온다. 위치 $t$의 logits는 softmax를 거쳐 $x_1, \dots, x_t$를 본 뒤의 다음 token, 곧 $x_{t+1}$의 distribution이 된다. 코드의 index는 0부터이므로 `logits[:, i]`가 `ids[:, i + 1]`을 맞힌다. 이 정렬이 decoder-only language model의 출력을 읽는 법이다.

- **학습은 모든 위치를 쓴다.** 정답 열 하나를 넣으면 위치 1~$T - 1$의 logits가 각각 다음 정답 token을 맞히는 문제가 된다. causal mask 덕분에 위치 $t$는 $x_{t+1}$을 보지 못한다([5.7장 §3.1](../part05-architectures/05-07-encoder-decoder.md#31-causal-self-attention만-쌓은-구조)). 이 정렬로 loss(손실)를 거는 학습 목표는 [8.2장](../part08-pretraining/08-02-language-pretraining.md#22-글-하나에서-나오는-정답-수)에서 본다.
- **생성은 마지막 위치만 쓴다.** 마지막 위치의 logits만이 아직 없는 token의 distribution을 정한다. 그 위치의 hidden state는 causal self-attention으로 앞 위치 전체를 본 vector(벡터)다. [5.7장 §3.2](../part05-architectures/05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)에서 마지막 token만 바꾸면 마지막 위치의 logits만 달라졌던 것이 그 뜻이다.

transformers의 `slice_logits_to_keep`은 정수 `logits_to_keep`이 주어지면 마지막 그만큼의 위치만 남기고, 0이면 모두 남긴다 [@HuggingFace2026m]. `generate`는 다음 token만 필요하므로 forward가 이 인자를 받으면 `logits_to_keep=1`을 넣는다 [@HuggingFace2026w]. LM head는 $D \to V$ linear(weight `(V, D)`)라 위치 하나에 곱셈이 $576 \times 49152 = 28{,}311{,}552$번 든다. 학습에는 모든 위치의 logits가 필요하고, 생성 한 step에는 하나면 된다.

모델이 한 번에 조건으로 볼 수 있는 token 수에는 상한이 있다. GPT 논문은 앞 $k$개 token을 조건으로 한 다음 token의 log 확률 합을 학습 목표로 쓰고, $k$를 context window의 크기라 부른다 [@Radford2018]. GPT-2는 context 크기를 512에서 1024 token으로 늘렸다 [@Radford2019]. SmolLM2의 `config.json`은 `max_position_embeddings`를 8192로 두고 [@HuggingFace2025], tokenizer 설정의 `model_max_length`도 8192다 [@HuggingFace2025]. prompt와 만든 token을 합한 길이가 이 안에 있어야 config가 정한 위치 범위 안이다. SmolLM2 논문은 135M 모델이 학습한 문맥 길이를 적지 않는다 [@Allal2025]. config 길이를 넘는 위치를 다루는 구조 변경은 [7.5장 §7](07-05-modern-llm-architecture.md#7-긴-문맥)에서 본다.

이 과정은 모델의 크기와 상관없다. Transformers 문서는 large language model(LLM, 대규모 언어 모델)이 prompt와 자기가 만든 출력을 이어 받아 다음 token을 만든다고 설명한다 [@HuggingFace2026u]. 135M인 SmolLM2가 LLM이라 불리는지는 이 장의 내용과 상관없다. 몇 개부터 「large」인지 정한 경계가 없다는 것은 [1.2장 §3.4](../part01-big-picture/01-02-naming-axes.md#34-같은-이름도-가리키는-범위가-다르다)에서 보았다.

> **핵심** decoder-only language model은 token id `(B, T)`를 embedding → decoder block $L$개 → 마지막 normalization → LM head로 보내 logits `(B, T, V)`를 낸다. 위치 $t$의 logits는 $x_{t+1}$의 distribution을 정한다. 학습은 모든 위치를, 생성은 마지막 위치만 쓴다.

## 2. 한 token씩 이어 쓰기

### 2.1 고르고, 붙이고, 다시 넣는다

원 Transformer의 decoder는 출력 열을 한 번에 한 원소씩 만들고, 각 step에서 앞서 만든 기호를 다음 기호를 만들 때 추가 입력으로 쓴다 [@Vaswani2017]. 앞에서 만든 출력을 보고 다음 조각을 하나씩 이어 붙이는 이런 모델을 autoregressive model(자기회귀 모델)이라 한다. 글을 받아 이어지는 글을 만드는 이 task를 text generation(텍스트 생성)이라 한다. Transformers 문서에 따르면 생성은 미리 정한 길이에 닿거나 EOS token에 닿을 때까지 이어진다 [@HuggingFace2026u].

```mermaid
flowchart TD
  A["prompt token 열 (1, T0)"] --> B["forward pass<br/>logits (1, t, V)"]
  B --> C["마지막 위치 logits (1, V)"]
  C --> D["고르기<br/>greedy면 argmax, 규칙은 7.3장"]
  D --> E{"EOS이거나<br/>새 token이 N개?"}
  E -- "아니오" --> F["열 끝에 붙인다<br/>(1, t + 1)"]
  F --> B
  E -- "예" --> G["끝"]
```

그림: 생성 루프. 루프 한 번에 forward pass 한 번, 새 token 하나다. cache가 없으면 B에 열 전체를 다시 넣는다.

루프 한 번은 세 단계다.

1. **고른다.** 마지막 위치의 logits에서 token 하나를 고른다. 가장 단순한 규칙은 [5.8장 §6.2](../part05-architectures/05-08-build-transformer.md#62-평가-token-accuracy와-sequence-accuracy)의 greedy decoding(탐욕 디코딩)으로, logit이 가장 큰 token을 고른다. 아래에서 직접 짠 루프는 이 argmax를 쓴다. 고르는 규칙과 `generate`의 기본값은 [7.3장 §2.1](07-03-decoding.md#21-매-step-가장-큰-것-하나)에서 본다.
2. **붙인다.** 고른 token을 열 끝에 붙인다 [@HuggingFace2026w].
3. **멈출지 본다.** EOS가 나오거나 새 token 수가 정한 길이에 닿으면 멈춘다. 아니면 늘어난 열을 다시 넣는다.

EOS는 열이 끝났다는 것을 나타내는 special token(특수 토큰)이다([7.1장 §7.1](07-01-tokenization.md#71-special-token)). SmolLM2의 `config.json`은 `eos_token_id`와 `bos_token_id`를 둘 다 0으로 둔다 [@HuggingFace2025]. `generation_config.json`은 model config에서 가져온 bos·eos id 0만 담고, 길이나 sampling은 정하지 않는다 [@HuggingFace2025]. `generate`가 EOS로 멈추는 조건은 [7.3장 §7.1](07-03-decoding.md#71-멈춤)에서 본다.

길이는 `max_new_tokens`로 정한다. `max_new_tokens`는 prompt의 token 수를 빼고 새로 만들 token의 최대 수다 [@HuggingFace2026u]. `max_length`는 하위 호환을 위해 남은 인자이고, 문서는 `max_new_tokens`를 권한다 [@HuggingFace2026u]. 둘의 관계는 소스에 있다. `max_new_tokens`를 주면 `max_length`를 `max_new_tokens` + 입력 길이로 다시 정하고 [@HuggingFace2026w], 길이로 멈추는 조건인 `MaxLengthCriteria`의 `max_length`는 decoder-only 모델에서 처음 prompt token을 포함한 길이다 [@HuggingFace2026w]. 아무 길이도 정하지 않으면 `generate`는 새 token 20개를 만든다 [@HuggingFace2026w].

이 루프를 직접 짜서 `generate`와 비교한다. cache는 쓰지 않고, step마다 늘어난 열 전체를 다시 넣는다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ids = tok("The capital of France is", return_tensors="pt")["input_ids"]
T0 = ids.size(1)
with torch.no_grad():
    ref = model.generate(ids, do_sample=False, max_new_tokens=64)
    for _ in range(64):
        nxt = model(ids).logits[:, -1].argmax(dim=-1, keepdim=True)   # 고르기: logit이 가장 큰 token
        ids = torch.cat([ids, nxt], dim=1)                            # 붙이기: 다음 step에 열 전체를 다시 넣는다
        if nxt.item() == tok.eos_token_id:                            # EOS가 나오면 멈춘다
            break
print(T0, ids.size(1) - T0, torch.equal(ids, ref))
print(repr(tok.decode(ids[0, T0:])))
```

```text
5 64 True
' the capital of the country.\n\nThe capital of France is the capital of the country.\n\nThe capital of France is the capital of the country.\n\nThe capital of France is the capital of the country.\n\nThe capital of France is the capital of the country.\n\nThe capital of France'
```

직접 짠 루프가 만든 64 token이 `generate`의 결과와 `torch.equal`로 같았다. `generate`는 decoder-only 모델에서 처음 prompt도 함께 돌려주므로 [@HuggingFace2026u], prompt를 포함한 열끼리 비교했다. 만든 글은 「The capital of France is the capital of the country.」를 반복한다. 반복을 줄이는 고르기 규칙은 [7.3장](07-03-decoding.md)의 주제다.

[코드 폴더](../code/part07/07-02-llm-generation/README.md)의 `generate_loop.py`는 prompt 셋으로 같은 비교를 한다. 셋 모두 `generate`와 같았다. `"def fibonacci(n):"`는 56번째 token으로 EOS를 내고 멈췄고, `"Once upon a time, there was a little"`은 64 token 안에서 같은 문장을 반복하지 않았다. 반복은 prompt에 따라 나오기도 하고 안 나오기도 한다.

새 token 하나에 forward pass가 한 번 든다. 그래서 답 하나를 만드는 데 forward pass가 답의 token 수만큼 든다([1.3장 §3](../part01-big-picture/01-03-model-lifecycle.md#3-학습과-inference)). 학습한 weight를 고정하고 출력을 계산하는 inference(추론)에서, language model은 이 루프를 돈다. 위 코드는 forward pass마다 열 전체를 넣었다. 그 비용은 §3에서 센다.

### 2.2 encoder-decoder에서는

[5.7장 §4.1](../part05-architectures/05-07-encoder-decoder.md#41-encoder가-한-번-읽고-decoder가-보며-만든다)의 encoder-decoder(인코더-디코더)는 encoder(인코더)가 입력을 한 번 읽고 decoder가 cross-attention으로 그 결과를 본다. 생성 루프를 도는 것은 decoder뿐이다. encoder 출력은 처음에 한 번 계산해 두고, decoder가 위 루프로 출력 token을 하나씩 이어 만든다. 원 Transformer의 decoder가 한 원소씩 만든다는 위의 설명도 이 구조에 대한 것이다 [@Vaswani2017].

### 2.3 길이가 다른 prompt를 한 번에: 왼쪽 padding

prompt 여럿을 한 batch(배치)로 만들려면 길이를 맞춰야 한다. 짧은 prompt에 뜻 없는 token을 덧대는 padding(패딩)과, 덧댄 자리를 가리는 attention mask(마스크)를 함께 넣는다([5.5장 §5.2](../part05-architectures/05-05-attention.md#52-padding-mask)). 생성에서는 덧대는 방향이 중요하다. Transformers 문서는 LLM이 padding token 뒤에서 생성을 이어가도록 학습되지 않았으므로 `padding_side`를 left로 둬야 한다고 쓴다 [@HuggingFace2026u]. 소스도 decoder-only 모델의 batch 생성은 왼쪽 padding을 써야 한다고 적고, attention mask의 마지막 열이 0인 행이 있으면 오른쪽 padding으로 보고 경고한다 [@HuggingFace2026w].

SmolLM2에는 pad token이 없다. `special_tokens_map.json`은 bos·eos·unk를 모두 `<|endoftext|>`로 두고 pad 항목이 없으며 [@HuggingFace2025], [7.1장 §7.1](07-01-tokenization.md#71-special-token)에서도 `tok.pad_token`이 `None`이었다. 문서의 왼쪽 padding 예는 pad token이 없는 tokenizer에 `tokenizer.pad_token = tokenizer.eos_token`을 넣는다 [@HuggingFace2026u]. `generate`도 pad id가 없고 eos id가 있으면 첫 eos id를 pad id로 쓴다 [@HuggingFace2026w].

`generate_loop.py`는 길이가 다른 prompt 둘(token 5개와 7개)을 EOS로 padding해 한 batch로 greedy 16 token을 만들고, prompt 하나씩 만든 결과와 비교했다.

| padding | 짧은 prompt의 attention mask | `"Hello, my name is"` | `"The weather today is very nice and"` |
|---|---|---|---|
| 왼쪽 | `[0, 0, 1, 1, 1, 1, 1]` | 하나씩 만든 열과 같다 | 같다 |
| 오른쪽 | `[1, 1, 1, 1, 1, 0, 0]` | 다르다(`' preservator! I am…'`) | 같다 |

오른쪽 padding에서는 짧은 prompt의 마지막 위치가 pad token이라, 모델은 pad 뒤에서 이어 쓴다. 결과가 달라졌고, transformers가 오른쪽 padding을 감지했다는 경고를 냈다. 왼쪽 padding에서는 두 행의 마지막 위치가 모두 진짜 token이다. 위치 번호도 맞춰야 한다. `generate`는 attention mask가 있으면 position id를 attention mask의 누적합 − 1로 만들고 padding 자리는 0으로 채운다 [@HuggingFace2026w]. 그래서 왼쪽 padding된 행도 실제 첫 token이 위치 0이 된다. 많은 요청을 묶어 처리하는 serving(서빙)의 batching은 13.2장에서 본다.

> **핵심** 생성은 마지막 위치의 distribution에서 token 하나를 고르고, 열 끝에 붙이고, 다시 넣기를 EOS나 `max_new_tokens`까지 반복한다. 새 token 하나에 forward pass 한 번이다. 여러 prompt를 한 batch로 만들 때 decoder-only 모델은 왼쪽 padding을 쓴다.

## 3. prefill과 decode: 한 step의 비용

### 3.1 cache 없이 다시 계산하면

§2.1의 루프는 step마다 지금까지의 열 전체를 넣었다. [5.8장 §6.2](../part05-architectures/05-08-build-transformer.md#62-평가-token-accuracy와-sequence-accuracy)의 `greedy`도 이 방식이다. 첫 step에 $T_0$개, 다음 step에 $T_0 + 1$개, …, 마지막 step에 $T_0 + N - 1$개를 넣으므로 넣는 token은 모두 다음과 같다.

$$\sum_{k=0}^{N-1} (T_0 + k) = N T_0 + \frac{N(N-1)}{2}$$

$T_0 = 512$, $N = 32$면 $16{,}384 + 496 = 16{,}880$개다. 그런데 이 가운데 새로운 계산이 필요한 것은 첫 step의 prompt $T_0$개와, 그 뒤 step마다 마지막 token 하나뿐이다. causal mask 때문에 위치 $j$의 hidden state는 위치 1~$j$의 token으로만 정해지고([5.7장 §3.2](../part05-architectures/05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)), 뒤에 token이 붙어도 바뀌지 않는다. 앞 step에서 이미 계산한 값을 매번 다시 계산하는 셈이다.

![prompt 8 token, 새 token 6개일 때 step마다 넣는 위치](../figures/07-02-cache-steps.svg)

그림: 줄이 step, 칸이 위치다. ①은 cache 없이 step마다 열 전체를 넣어 63개를 계산한다. ②는 첫 step에 prompt 8개를 넣고, 그다음부터 새 token 하나만 넣어 13개를 계산한다. 회색 칸은 §4의 KV cache에서 key·value를 읽기만 하는 위치다.

### 3.2 곱셈 수로 보면

layer 하나의 곱셈을 [5.5장 §7.1](../part05-architectures/05-05-attention.md#71-곱셈-수)과 [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)의 shape로 센다. token $n$개를 넣고 그때 열 길이가 $t$라 하자.

- **projection(투영)과 FFN** 은 넣는 token마다 따로 하는 matrix 곱이라 $n$에 비례한다. SmolLM2 layer 하나에서 token 하나당 $\mathbf{W}_Q$·$\mathbf{W}_O$ `(576, 576)` 둘, $\mathbf{W}_K$·$\mathbf{W}_V$ `(192, 576)` 둘, FFN matrix 셋 `(1536, 576)`의 곱셈을 더하면 3,538,944번이다. layer의 parameter 3,540,096개에서 normalization weight 576개 둘을 뺀 수와 같다. matrix 곱 하나는 weight 하나마다 곱셈 하나다.
- **score와 가중합** 은 새 query(쿼리) $n$개가 key $t$개와 dot product(내적)를 하고 value $t$개를 섞으므로 $2 \cdot n \cdot t \cdot h \cdot d_h$번이다. $h \cdot d_h = D$이므로 $2ntD$다. 열 전체를 넣으면 $n = t$라 $2t^2D$가 되어 5.5장의 $2T^2D$와 같다.

Pope 등은 parameter가 $P$개인 decoder-only 모델의 forward가 token 하나에 약 $2P$ matmul(matrix 곱) floating point operations(FLOPs)를 쓴다고 어림한다 [@Pope2022]. matmul은 입력 token과 parameter 값의 쌍마다 곱셈 하나와 덧셈 하나를 하므로 2가 붙는다 [@Pope2022]. [5.2장](../part05-architectures/05-02-vgg-resnet.md#헷갈리기-쉬운-점)처럼 곱셈과 덧셈 한 쌍을 하나로 세면, 곧 곱셈만 세면 token 하나에 약 $P$번이다. SmolLM2에서 token 하나가 layer 30개의 projection·FFN과 LM head를 지나는 곱셈은 $3{,}538{,}944 \times 30 + 28{,}311{,}552 = 134{,}479{,}872$번으로, [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 센 parameter 134,515,008개와 normalization weight 35,136개만큼만 다르다. FLOPs를 세는 관례와 모델 전체의 비용 어림은 14.1장에서 본다. $T_0 = 512$, $N = 32$로 두 방식의 합을 센다.

```python
D, L, h, h_kv, d_h, d_ff, V = 576, 30, 9, 3, 64, 1536, 49152   # SmolLM2-135M


def mults(n, t):                                 # layer 하나에 token n개를 넣고, 그때 열 길이가 t
    lin = n * D * (2 * D + 2 * h_kv * d_h)       # W_Q·W_O는 (D, D), W_K·W_V는 (h_kv·d_h, D)
    lin += n * 3 * D * d_ff                      # FFN의 matrix 셋
    attn = 2 * n * t * h * d_h                   # score와 가중합(causal mask로 가린 칸도 센다)
    return lin, attn


T0, N = 512, 32
plans = {"cache 없음": [(t, t) for t in range(T0, T0 + N)],                 # step마다 열 전체
         "KV cache": [(T0, T0)] + [(1, t) for t in range(T0 + 1, T0 + N)]}   # prefill, 그다음 하나씩
for name, feeds in plans.items():
    lin = L * sum(mults(n, t)[0] for n, t in feeds)
    attn = L * sum(mults(n, t)[1] for n, t in feeds)
    head = N * D * V                             # LM head는 step마다 마지막 위치 하나
    print(f"{name}: 넣은 token {sum(n for n, _ in feeds)}, linear {lin:.3e}, attention {attn:.3e}, 합 {lin + attn + head:.3e}")
```

```text
cache 없음: 넣은 token 16880, linear 1.792e+12, attention 3.078e+11, 합 2.101e+12
KV cache: 넣은 token 543, linear 5.765e+10, attention 9.625e+09, 합 6.818e+10
```

cache 없이는 곱셈이 약 2.1조 번이고, 앞 계산을 다시 쓰면 약 682억 번으로 30.8분의 1이 된다. 둘째 줄은 다음 절의 방식이다. 첫 step에 prompt 512개를 한 번 넣고, 그다음 31 step은 새 token 하나씩만 넣어 543개다. 새 token 하나를 넣는 step에서도 attention은 앞 $t$개 key와 dot product를 해야 해서, 그 몫은 열 길이 $t$에 비례한다. [5.9장 §8.2](../part05-architectures/05-09-other-architectures.md#82-실험-cpu에서-잰-세-계산)의 (e)에서 query 하나와 앞 $T$개 key·value의 attention 시간이 길이와 함께 늘었던 것이 이것이다. 생성 한 step의 비용을 RNN(recurrent neural network, 순환 신경망)·SSM(state space model, 상태 공간 모델)과 비교한 표는 [5.9장 §8.1](../part05-architectures/05-09-other-architectures.md#81-설계-선택의-비교표)에 있다.

### 3.3 prefill과 decode

이렇게 생성은 성격이 다른 두 단계로 나뉜다. Pope 등은 inference 시간을 시작 때 있는 입력 token을 처리하는 시간과 출력 token을 autoregressive하게 만드는 시간으로 나눈다 [@Pope2022]. 입력 token은 처음부터 모두 있으므로 batch의 모든 입력 token을 한 번의 forward pass에서 병렬로 처리할 수 있고, 이 단계를 prefill이라 부른다 [@Pope2022]. 출력 token은 순차 루프로 만들고, 각 step은 forward 한 번 뒤 예마다 새 token 하나를 고른다. 이 루프를 generation 또는 decode라 부른다 [@Pope2022]. prefill은 입력 길이에 대해 병렬로, decode는 생성 길이에 대해 순차로 돌아야 하므로 두 단계는 성능 특성이 다르다 [@Pope2022].

vLLM 논문은 같은 두 단계를 prompt phase와 autoregressive generation phase로 부른다. prompt phase는 prompt 전체를 받아 첫 새 token의 확률을 계산하고 그 과정에서 key·value vector를 만든다 [@Kwon2023]. prompt token은 모두 알려져 있으므로 이 계산은 matrix-matrix 곱으로 병렬화된다 [@Kwon2023]. generation phase는 iteration마다 token 하나를 넣고, 앞 위치의 key·value는 앞 iteration에서 저장해 두었으므로 새 key·value만 계산한다 [@Kwon2023]. transformers의 생성 루프도 먼저 prompt 전체를 한 번 forward하는 prefill 단계를 돌고 [@HuggingFace2026w], 그 뒤 cache를 쓰면 step마다 마지막 token 하나만, 쓰지 않으면 열 전체를 다시 넣는다 [@HuggingFace2026w].

> **표준과 관례** 두 단계의 이름은 문서마다 다르다. Pope 등은 prefill과 decode(generation)로 [@Pope2022], vLLM 논문은 prompt phase와 generation phase로 부른다 [@Kwon2023]. transformers 소스는 앞 단계를 prefill이라 부른다 [@HuggingFace2026w]. 이 책은 prefill과 decode로 쓴다. decode 단계는 7.3장의 decoding과 다르다(구별은 [7.3장 §1.1](07-03-decoding.md#11-distribution을-token-하나로)).

### 3.4 CPU에서 재기

곱셈 수의 차이가 시간으로 어떻게 나타나는지 잰다. [코드 폴더](../code/part07/07-02-llm-generation/README.md)의 `kv_cache_smollm2.py`가 세 조건을 같은 prompt로 돌린다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- SmolLM2-135M, float32, CPU, batch 1. prompt는 seed(시드) 5로 뽑은 무작위 token 열(id 17~49151, added token 17개를 뺀다)의 앞 $T_0$개이고, $T_0$ = 64·512·2,048, $N = 32$다. 무작위 token이라 글로서의 뜻은 없고 시간과 token 열의 같음만 본다.
- (가) cache 없음: step마다 열 전체를 넣는다. (나) 직접 짠 cache 루프: prefill 한 번, 그다음 새 token 하나씩(§4.3). (다) `model.generate(do_sample=False, max_new_tokens=32, min_new_tokens=32)`. (가)·(나)도 logits는 마지막 위치만 계산하고(`logits_to_keep=1`), 새 token이 32개가 될 때까지 EOS의 logit을 $-\infty$로 둔다. `min_new_tokens`가 하는 일과 같은 규칙이다 [@HuggingFace2026w].
- warm-up을 한 번 돌린 뒤 $T_0$마다 세 조건을 세 번씩 재어 중앙값을 낸다.

**가설(실행 전에 정함).** H1: 세 조건의 token 열이 모든 $T_0$에서 같다. H2: $T_0 = 512$에서 (나)의 시간이 (가)의 3분의 1보다 작다(세 번 모두). H2의 기준은 본 실행 전의 시험 실행($T_0 = 512$ 한 번)에서 정했다.

**결과.** 첫 실행의 표다(시간은 세 번의 중앙값).

| $T_0$ | (가) cache 없음 (초) | (나) cache 루프 (초) | (다) `generate` (초) | (가)/(나), 세 번 | prefill (ms) | decode step (ms) |
|---|---|---|---|---|---|---|
| 64 | 1.164 | 0.290 | 0.305 | 4.0·3.9·4.1 | 34.7 | 8.2 |
| 512 | 4.008 | 0.428 | 0.444 | 9.4·9.4·9.5 | 122.1 | 9.9 |
| 2,048 | 17.024 | 0.896 | 0.946 | 18.7·18.3·19.1 | 527.6 | 11.9 |

![prompt 길이에 따른 cache 없음과 KV cache의 생성 시간](../figures/07-02-time.svg)

그림: 새 token 32개를 만드는 시간(세 번의 중앙값). 세로축은 log 눈금이다.

**판정.** H1은 모든 $T_0$, 세 번 모두에서 성립했다(§4.3). $T_0 = 512$에서 (가)/(나)는 9.4~9.5배라 H2도 세 번 모두 성립했다. 같은 스크립트를 새 프로세스로 한 번 더 돌린 기록은 [README](../code/part07/07-02-llm-generation/README.md)에 있다.

**읽는 법.** 시간 배율은 $T_0$가 길수록 커졌다(4.0 → 9.4 → 18.7). (가)는 $T_0$가 32배가 되는 동안 14.6배 느려졌고, (나)는 3.1배였다. 그런데 배율은 곱셈 수의 비보다 작다. §3.2의 식으로 센 곱셈 수의 비는 $T_0$ = 64·512·2,048에서 24.8·30.8·31.8이다. 표의 마지막 두 열이 까닭의 실마리다. $T_0 = 512$에서 prefill은 token 512개를 122.1 ms에 처리해 token당 0.24 ms였지만, decode step은 token 하나에 9.9 ms가 들었다. 이 CPU에서는 token 하나만 넣는 forward가 token 수에 비례할 만큼 빨라지지 않는다. decode step 시간은 $T_0$가 64에서 2,048로 32배가 되는 동안 8.2 ms에서 11.9 ms로 1.45배 늘었다. 앞 key를 읽는 attention 몫이 길이에 비례해 는다는 §3.2의 셈과 같은 방향이다.

decode step이 왜 token 수만큼 빨라지지 않는지는 이 측정이 가리지 않는다. 출처들은 자기 조건 안에서 답한다. vLLM 논문은 GPU(graphics processing unit, 그래픽 처리 장치) serving에서 generation 단계가 데이터 의존성 때문에 iteration끼리 병렬화되지 않고 matrix-vector 곱을 써서 GPU의 계산 능력을 제대로 쓰지 못하며, memory-bound가 된다고 쓴다 [@Kwon2023]. Pope 등은 accelerator(가속기)에서 weight와 KV cache를 forward pass마다 메모리에서 계산 core로 옮겨야 하고, batch와 길이가 작으면 weight를 읽는 시간이 지배한다고 쓴다 [@Pope2022]. decode를 key·value를 읽는 비용으로 본 설명은 [7.5장 §5.1](07-05-modern-llm-architecture.md#51-긴-열큰-batch에서-keyvalue-읽기가-decode-비용이-된다)에서, serving에서의 대응은 13.2장에서 본다. 시간은 기계와 그때의 부하에 따라 달라지므로 값보다 배율로 읽는다. [5.5장 §7.3](../part05-architectures/05-05-attention.md#73-cpu에서-재기)·[5.9장 §8.2](../part05-architectures/05-09-other-architectures.md#82-실험-cpu에서-잰-세-계산)의 표와는 조건이 달라 ms 값을 나란히 놓지 않는다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개, float32, attention 구현 `sdpa`다.

> **핵심** cache 없이 step마다 열 전체를 넣으면 넣는 token이 $NT_0 + N(N-1)/2$개다. prompt를 한 번에 넣는 prefill과 새 token 하나씩 넣는 decode로 나누면 $T_0 + N - 1$개다. SmolLM2에서 $T_0 = 512$일 때 곱셈은 30.8분의 1, CPU 시간은 9.4분의 1이었다.

## 4. KV cache

### 4.1 무엇을 저장하나

decode step이 새 token 하나만 넣으려면, 그 token의 attention이 볼 앞 위치의 key와 value가 이미 있어야 한다. KV cache는 앞서 처리한 token들의 attention layer에서 나온 key·value 쌍을 저장해 뒤 token에 다시 쓰고, 다시 계산하지 않게 한다 [@HuggingFace2026v]. attention은 layer마다 따로 계산되므로 cache도 layer마다 둔다 [@HuggingFace2026v]. Pope 등도 layer마다의 attention key·value tensor(텐서)를 KV cache라 부르고, 생성(decode) 내내 메모리에 둬야 한다고 쓴다 [@Pope2022].

저장하는 것과 저장하지 않는 것을 가른다.

| 값 | 저장하나 | 까닭 |
|---|---|---|
| layer마다 앞 위치의 key·value | 한다 | 새 token의 query가 앞 위치 전부와 dot product를 하고 value를 섞어야 한다 |
| 앞 위치의 query | 안 한다 | 앞 위치의 출력은 이미 계산했고 다시 쓸 일이 없다. 다음 token을 예측하는 데는 마지막 token의 query만 있으면 된다 [@HuggingFace2026v] |
| attention weight | 안 한다 | 새 query마다 새로 계산하는 값이다 |
| 앞 위치의 hidden state·logits | 안 한다 | key·value를 만들고 나면 다음 step에 쓰지 않는다 |

이것이 가능한 까닭은 causal mask다. Transformers 문서는 causal attention에서 mask 때문에 한 번 처리한 token의 표현이 뒤 token에 따라 바뀌지 않으므로 과거 K·V를 cache해 다시 쓸 수 있다고 쓴다 [@HuggingFace2026v]. 원 Transformer 논문의 말로는 위치 $i$의 예측이 $i$보다 앞선 위치의 알려진 출력에만 의존하게 하는 masking이다 [@Vaswani2017]. 위치 $j$의 key·value는 layer마다 위치 $j$의 입력으로 계산하고, 그 입력은 §3.1에서 본 대로 위치 1~$j$의 token으로만 정해진다([5.7장 §3.2](../part05-architectures/05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)). 그래서 위치 $j$보다 뒤에 무엇이 붙든 위치 $j$의 key·value는 그대로다.

attention head 하나로 확인한다. 길이 6인 입력을 한 번에 넣은 causal attention과, 위치를 하나씩 넣으며 새 위치의 key·value만 계산해 cache에 붙인 attention을 비교한다.

```python
import torch

torch.manual_seed(5)
d, T = 8, 6
Wq, Wk, Wv = (torch.randn(d, d) for _ in range(3))
X = torch.randn(T, d)                                       # 위치 6개의 입력 (T, d)
S = (X @ Wq.T) @ (X @ Wk.T).T / d ** 0.5                    # 한 번에: score (T, T)
S = S.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
full = torch.softmax(S, dim=-1) @ (X @ Wv.T)                # (T, d)
K, Vc, rows = torch.empty(0, d), torch.empty(0, d), []
for t in range(T):                                          # 하나씩: 새 위치의 key·value만 계산해 붙인다
    x = X[t:t + 1]                                          # (1, d)
    K, Vc = torch.cat([K, x @ Wk.T]), torch.cat([Vc, x @ Wv.T])   # cache (t + 1, d)
    a = torch.softmax((x @ Wq.T) @ K.T / d ** 0.5, dim=-1)  # query는 새 위치 하나, mask가 필요 없다
    rows.append(a @ Vc)
print(tuple(K.shape), (full - torch.cat(rows)).abs().max().item())
```

```text
(6, 8) 3.5762786865234375e-07
```

두 계산의 최대 차이는 $3.6 \times 10^{-7}$이다. 연산 순서가 달라 float32 반올림이 조금 다를 뿐 같은 계산이다. 하나씩 넣는 쪽에는 mask가 없다. 새 query는 지금까지의 key만 보는데, cache에는 앞 위치와 자기 위치의 key만 있으니 가릴 뒤 위치가 없다. cache는 위치마다 한 행씩 자라 마지막에 `(6, 8)`이다.

KV cache는 [4.8장 §1](../part04-deep-learning/04-08-gpu-memory.md#1-무엇이-메모리를-차지하나)의 activation과 다르다. activation은 학습 때 backward 계산에 쓰려고 forward 중간값을 남겨 두는 것이고, KV cache는 inference 때 다음 token의 attention에 쓰려고 key·value를 남겨 두는 것이다. Transformers 문서는 cache를 inference에만 쓰라고 하고, 학습 중에 켜면 예상하지 못한 오류가 날 수 있다고 경고한다 [@HuggingFace2026v].

### 4.2 직접 짠 decoder에 붙이기

head 하나에서 모델 전체로 넓힌다. 코드 폴더의 `kv_cache_scratch.py`는 [5.8장](../part05-architectures/05-08-build-transformer.md)과 같은 꼴의 작은 decoder-only 모델을 다시 짜고 cache를 붙인다. pre-norm block 2개, $D = 32$, head 4개, $V = 50$, 위치마다 학습하는 positional embedding 64행이고, weight는 seed 5의 무작위 값이다. attention 모듈이 layer마다 dict 하나를 받아, 새로 계산한 key·value를 앞의 것 뒤에 이어 붙인다.

| 확인 | 결과 |
|---|---|
| token 12개를 한 번에 넣은 logits와, prompt 8개를 prefill한 뒤 4개를 하나씩 넣은 logits의 최대 차이 | $2.861 \times 10^{-6}$ |
| prompt 8개 뒤 greedy 20 token: cache 없음과 cache의 token 열 | 같다 |
| 마지막 cache 길이(layer 0 key) | 27 = 8 + 20 − 1 |
| 9번째 token을 넣을 때 위치 번호를 8 대신 0으로 매긴 logits의 최대 차이 | 14.904 |

마지막 cache 길이가 $T_0 + N$이 아니라 $T_0 + N - 1$인 것은 마지막에 고른 token은 아직 넣지 않았기 때문이다. 다음 token이 필요할 때 그 token을 넣으며 그 key·value가 cache에 붙는다.

**위치 번호는 cache 길이에서 잇는다.** 코드의 position id는 0부터 센다. 수식에서 1부터 센 위치 $t$는 position id $t - 1$이다. 새 token 하나만 넣으면 입력의 길이가 1이다. 위치 번호를 입력 안에서 0부터 매기면 그 token은 열의 맨 앞에 있는 것처럼 계산된다. 이 모델은 위치 embedding 표의 0번째 행을 더하게 되어 logits가 14.9만큼 달라졌다. 새 token의 위치는 cache에 이미 든 길이여야 한다. transformers의 Llama 구현은 position id가 주어지지 않으면 cache에 이미 든 길이를 `past_seen_tokens`로 잡고 [@HuggingFace2026m], position id를 그 값부터 이어지는 `arange`로 만든다 [@HuggingFace2026m]. SmolLM2는 위치 정보를 표로 더하지 않고 attention 안에서 넣지만([5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나), 원리는 [7.5장 §4](07-05-modern-llm-architecture.md#4-rope)), 위치 번호가 틀리면 결과가 달라지는 것은 같다. 아래 §4.3에서 확인한다.

### 4.3 SmolLM2의 cache

transformers v5.24.1에서 cache는 객체다. `generate`는 따로 정하지 않으면 `DynamicCache`를 만들어 모델에 넘긴다 [@HuggingFace2026w]. `DynamicCache`는 token을 만들수록 자라는 cache이고 생성에 쓰는 모델의 기본값이다 [@HuggingFace2026w]. `Cache`는 모델 layer마다 하나씩인 cache layer 객체의 목록이고 [@HuggingFace2026w], `DynamicLayer`는 key·value를 `[batch_size, num_heads, seq_len, head_dim]` 모양의 tensor로 저장한다 [@HuggingFace2026w]. 그 `update`는 새 key·value를 길이 축(`dim=-2`)으로 이어 붙이고 전체를 돌려준다 [@HuggingFace2026w].

forward의 인자와 출력 필드 이름은 `cache`다. v5.24.1의 Llama forward에는 옛 이름 `past_key_values`를 `cache`로 바꾸는 표시가 달려 있어 [@HuggingFace2026m], 다른 코드나 문서에서는 같은 것을 `past_key_values`라는 이름으로 만날 수 있다. 출력 `CausalLMOutputWithPast`는 logits와 함께 `cache` 필드에 Cache 객체를 담는다 [@HuggingFace2026w]. 이 장의 코드는 `cache` 이름으로 쓰고 경고 없이 돈다. 문서의 직접 짠 생성 루프 예도 `model(**inputs, cache=cache, use_cache=True)`를 부르고, 마지막 위치 logits의 argmax를 붙인 뒤 새 token 하나와 늘린 attention mask를 다음 입력으로 넣는다 [@HuggingFace2026v]. 아래 코드는 batch 1에 padding이 없어 attention mask를 생략했다. 같은 꼴로 짜서 prompt를 prefill하고 10 token을 이어 만든 뒤, cache 없이 열 전체를 넣은 결과와 비교한다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ids = tok("The capital of France is", return_tensors="pt")["input_ids"]
cache = DynamicCache(config=model.config)
with torch.no_grad():
    logits = model(ids, cache=cache, use_cache=True).logits[:, -1]   # prefill: prompt 전체
    for _ in range(10):                                              # decode: 새 token 하나씩
        nxt = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        logits = model(nxt, cache=cache, use_cache=True).logits[:, -1]
    full = model(ids, use_cache=False).logits[:, -1]                 # cache 없이 열 전체
print(len(cache.layers), tuple(cache.layers[0].keys.shape), cache.get_seq_length(), ids.size(1))
print(sum(l.keys.nbytes + l.values.nbytes for l in cache.layers), 46080 * ids.size(1))
top2 = full.topk(2).values[0]
print(f"{(logits - full).abs().max().item():.2e}", round((top2[0] - top2[1]).item(), 3))
```

```text
30 (1, 3, 15, 64) 15 15
691200 691200
4.48e-05 1.842
```

cache layer는 30개이고 layer 0의 key는 `(1, 3, 15, 64)`, 곧 `(B, h_kv, T, d_h)`다. head 수가 9가 아니라 3인 것은 SmolLM2가 key·value head를 3개만 두기 때문이다. `k_proj`·`v_proj`의 출력 크기가 `num_key_value_heads` × `head_dim`이고 [@HuggingFace2026m], `num_key_value_heads`는 3이다 [@HuggingFace2025]. `LlamaAttention.forward`는 attention 구현을 부르기 전에 `cache.update`를 부르므로, cache에는 head 수를 늘리기 전의 값이 들어간다 [@HuggingFace2026m]. eager 구현에서는 그 뒤 attention을 계산할 때 `repeat_kv`가 key·value를 query head 9개에 맞게 늘린다 [@HuggingFace2026m]. 이 루프는 열 번째로 고른 token도 넣어 다음 logits를 계산했으므로 cache 길이는 열 길이와 같은 $T_0 + N = 15$다. §4.2에서 $T_0 + N - 1$이었던 것은 마지막에 고른 token을 넣지 않고 끝냈기 때문이다. 셋째 줄은 두 값을 함께 보인다. cache로 계산한 마지막 logits와 열 전체를 넣은 logits의 최대 차이는 $4.48 \times 10^{-5}$로 0이 아니다. 두 계산은 같은 식이지만 넣는 shape가 달라 matrix 곱의 연산 순서가 다르다. 그 위치에서 1위와 2위 logit의 차이는 1.842라, 이 정도 차이로는 argmax가 바뀌지 않는다.

그래서 cache의 정확성은 logits가 아니라 token 열의 같음으로 확인한다. §3.4 실험의 H1이 그 확인이다. 세 조건의 32 token 열은 모든 $T_0$, 세 번 모두에서 같았다. step마다 (가)·(나)의 마지막 logits를 비교한 값은 다음과 같다.

| $T_0$ | (가)·(나) logits 최대 차이(32 step 중 최대) | 1·2위 logit 차이(32 step 중 최소) |
|---|---|---|
| 64 | $2.83 \times 10^{-4}$ | 0.015 |
| 512 | $1.23 \times 10^{-4}$ | 0.109 |
| 2,048 | $6.68 \times 10^{-5}$ | 0.034 |

$T_0 = 64$의 한 step에서 1·2위 차이가 0.015까지 좁았다. 같은 $T_0$의 최대 logits 차이보다 50배쯤 크지만, 두 후보가 이보다 더 붙어 있는 step이 있었다면 열이 갈릴 수 있다. cache 유무로 열이 갈리면 그 step의 1·2위 차이를 먼저 본다. 계산 순서 차이로 생긴 갈림이면 그 차이가 logits 차이 크기와 비슷할 것이다.

위치 번호를 SmolLM2에서 확인한다. prompt 5 token(위치 0~4)을 prefill한 cache에 `' Paris'`를 넣으면서 position id를 기본값과 0으로 준다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ids = tok("The capital of France is", return_tensors="pt")["input_ids"]   # 위치 0~4
nxt = tok(" Paris", return_tensors="pt")["input_ids"]                    # 위치 5에 올 token
with torch.no_grad():
    full = model(torch.cat([ids, nxt], dim=1)).logits[:, -1]             # cache 없이 열 전체
    for pos in [None, torch.tensor([[0]])]:            # 기본: cache 길이에서 잇는다 / 0으로 다시 매긴다
        cache = DynamicCache(config=model.config)
        model(ids, cache=cache, use_cache=True)
        out = model(nxt, cache=cache, use_cache=True, position_ids=pos).logits[:, -1]
        print(pos, round((out - full).abs().max().item(), 4),
              repr(tok.decode(out.argmax(-1))), repr(tok.decode(full.argmax(-1))))
```

```text
None 0.0 '.' '.'
tensor([[0]]) 15.3646 'ian' '.'
```

기본값이면 위치 5로 계산되어, 열 전체를 넣은 것과 넷째 자리까지 같고 다음 token도 `'.'`로 같다. 위치를 0으로 주면 logits가 15.36까지 달라지고 다음 token이 `'ian'`이 된다. 「Parisian」처럼 이어 쓴 것이다. key·value는 cache에 제대로 있어도, 새 token이 자기 자리를 모르면 다른 distribution이 나온다. `generate`는 attention mask가 있으면 그 누적합으로 position id를 만들고 [@HuggingFace2026w], 다음 step에는 앞 position id의 마지막 값에 이어 붙인다 [@HuggingFace2026w]. §2.3의 왼쪽 padding에서 실제 첫 token이 위치 0이 되는 것도 이 규칙이다.

### 4.4 메모리: 길이에 비례한다

cache의 크기는 layer마다 key와 value 두 tensor, 각각 `(B, h_kv, T, d_h)`이므로 다음과 같다.

$$M = 2 \cdot L \cdot h_{kv} \cdot d_h \cdot T \cdot B \cdot b$$

$L$은 layer 수, $h_{kv}$는 key·value head 수, $d_h$는 head 하나의 차원, $T$는 cache에 든 token 수, $B$는 batch 크기, $b$는 숫자 하나의 바이트 수다. SmolLM2는 `num_hidden_layers` 30, `num_key_value_heads` 3이고 [@HuggingFace2025], `head_dim`이 따로 없어 `hidden_size // num_attention_heads` = $576 / 9 = 64$다 [@HuggingFace2026m]. float32($b = 4$)로 token 하나에 다음과 같다.

$$2 \cdot 30 \cdot 3 \cdot 64 \cdot 4 = 46{,}080\ \text{바이트}$$

위 블록에서 15 token의 cache가 $46{,}080 \times 15 = 691{,}200$바이트였다. `max_position_embeddings`와 같은 8,192 token이면 377,487,360바이트(0.38 GB, GB는 $10^9$바이트)다. `kv_cache_smollm2.py`가 무작위 token 8,192개를 prefill해 cache tensor의 `nbytes`를 더한 값도 377,487,360이었다.

| 조건(batch 1, 8,192 token) | cache 크기(바이트) |
|---|---|
| float32 | 377,487,360 |
| bfloat16 | 188,743,680 |
| float32, key·value head가 query head와 같은 9개였다면 | 1,132,462,080 |
| 참고: SmolLM2 weight 134,515,008개를 float32로 | 538,060,032 |

bfloat16이면 $b = 2$라 절반이다. 원래 Transformer처럼 key·value head가 query head 수만큼 있었다면 3배가 된다. key·value head를 줄이는 구조의 이유는 [7.5장 §5](07-05-modern-llm-architecture.md#5-keyvalue를-나눠-쓰기-mqa와-gqa)에서 본다. batch 1, float32에서 8,192 token의 cache는 weight의 0.70배다. cache는 batch 크기 $B$에 비례하지만 weight는 batch와 상관없다. Pope 등도 attention 계산량은 작아도 KV cache는 weight와 달리 batch의 열마다 따로 있어 메모리 capacity(용량)와 bandwidth(대역폭) 비용의 큰 몫을 차지할 수 있다고 쓴다 [@Pope2022]. 같은 논문은 multi-head attention을 쓰는 500B+ 모델에서 batch 512, context 2048이면 KV cache가 3TB로 parameter 크기의 3배가 된다고 적는다 [@Pope2022]. vLLM 논문은 13B OPT 모델에서 token 하나의 KV cache를 2(key·value) × 5120(hidden 크기) × 40(layer 수) × 2(FP16 바이트)로 셈해 800KB로 적고 [@Kwon2023], 2048 token까지 만들면 요청 하나의 KV cache가 1.6GB까지 된다고 적는다 [@Kwon2023]. 이 곱은 819,200바이트이므로, 논문의 KB와 GB는 이 장과 달리 1,024배씩 올라가는 단위로 읽어야 맞는다. NVIDIA A100 40GB에서 13B 모델을 serving할 때 메모리의 약 65%는 weight, 30% 가까이는 요청마다의 동적 상태인 KV cache에 쓰였다 [@Kwon2023]. 조건이 모두 다른 수치이므로 서로, 그리고 이 장의 값과 나란히 비교하지 않는다. Transformers 문서도 KV cache가 메모리의 큰 부분을 차지해 긴 문맥 생성의 병목이 될 수 있다고 쓴다 [@HuggingFace2026v].

### 4.5 아끼는 것과 아끼지 못하는 것

| | cache 없음 | KV cache |
|---|---|---|
| decode step에 넣는 token | 열 전체 $t$개 | 새 token 1개 |
| projection·FFN 곱셈(step당) | $t$에 비례 | token 하나 몫 |
| score·가중합 곱셈(step당) | $t^2$에 비례 | $t$에 비례 |
| 더 드는 메모리 | 없다 | $2 \cdot L \cdot h_{kv} \cdot d_h \cdot b$바이트 × $t$ |

Transformers 문서도 같은 비교를 적는다. cache가 없으면 step마다 앞의 모든 K·V를 다시 계산하고 step당 attention 비용이 열 길이에 대해 제곱이다 [@HuggingFace2026v]. cache가 있으면 step마다 현재 K·V만 계산하고 step당 attention 비용이 길이에 선형이며, 메모리가 선형으로 자란다 [@HuggingFace2026v].

KV cache가 아끼는 것은 앞 위치에 대한 같은 계산의 반복이다. 아끼지 못하는 것이 둘 있다. 하나는 attention이 step마다 앞 $t$개 key를 모두 읽는 일이라, 열이 길수록 decode step이 느려진다(§3.4의 8.2 → 11.9 ms). 다른 하나는 cache 자체의 메모리로, 길이와 batch에 비례해 자란다. 이 메모리를 조각으로 나눠 관리하는 vLLM의 PagedAttention은 운영체제의 가상 메모리와 paging에서 착안한 attention 알고리즘이다 [@Kwon2023]. 이런 serving 기법은 13.2장에서 본다. key·value cache를 들고 가는 attention과 달리 생성 때 고정 크기 state만 갱신하는 구조와의 비교는 [5.9장 §8.1](../part05-architectures/05-09-other-architectures.md#81-설계-선택의-비교표)에 있다.

> **핵심** KV cache는 layer마다 앞 위치의 key·value를 저장한다. query·attention weight·hidden state는 저장하지 않는다. causal mask 때문에 앞 위치의 key·value가 뒤 token에 따라 바뀌지 않아서 가능하다. 새 token의 위치 번호는 cache 길이에서 잇는다. 크기는 $2 \cdot L \cdot h_{kv} \cdot d_h \cdot T \cdot B \cdot b$바이트로, SmolLM2 float32에서 token 하나에 46,080바이트다.

## 5. 학습 때와 생성 때

### 5.1 학습은 한 번에, 생성은 하나씩

[5.3장 §3](../part05-architectures/05-03-rnn.md#3-입력과-출력의-모양)의 teacher forcing은 maximum likelihood(최대 가능도) 기준에서 나오는 절차로, 학습 중 시각 $t$의 정답 출력을 시각 $t + 1$의 입력으로 넣는다 [@Goodfellow2016]. decoder-only Transformer에서는 정답 열 전체를 한 번에 넣는 것이 곧 teacher forcing이다. 위치 $t$의 입력은 언제나 정답 $x_t$이고, causal mask가 위치 $t$에 $x_{t+1}$ 이후를 가리므로 모든 위치를 한 번의 forward에서 함께 맞힌다([5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask)).

생성은 다르다. 위치 $t + 1$의 입력은 모델이 위치 $t$에서 고른 token이고, 그 token을 고르기 전에는 다음 위치를 계산할 수 없어 하나씩 돌아야 한다. Pope 등은 Transformer 생성이 학습보다 병렬화가 훨씬 덜 되는 것을 inference의 어려움으로 든다 [@Pope2022]. 순서만이 아니라 입력도 다르다. 학습에서는 앞 위치에 정답이, 생성에서는 모델 자신의 출력이 들어간다. Goodfellow 등은 엄격한 teacher forcing의 단점이 망을 나중에 출력(또는 출력 distribution에서 뽑은 값)을 입력으로 되먹이는 방식으로 쓸 때 생긴다고 쓴다 [@Goodfellow2016]. 그때 학습 중 본 입력과 test 때 볼 입력이 꽤 다를 수 있다 [@Goodfellow2016]. 학습 목표로서의 next-token prediction(다음 토큰 예측)은 [8.2장](../part08-pretraining/08-02-language-pretraining.md#23-무엇을-배우나)에서 본다.

### 5.2 exposure bias

Ranzato 등은 n-gram·feed-forward·RNN language model이 앞의 정답 단어를 입력으로 다음 단어를 맞히도록 학습되지만, test 때는 한 단어씩 만들어 만든 단어를 다음 입력으로 되먹인다고 정리한다 [@Ranzato2016]. 그리고 모델이 학습 데이터 distribution에만 노출되고 자기 예측에는 노출되지 않아 생기는 이 차이를 exposure bias라 부른다 [@Ranzato2016]. 저자들은 학습 입력(데이터에서 뽑은 단어)과 생성 입력(모델에서 뽑은 단어)의 distribution이 달라 도중의 오류가 빠르게 쌓인다고 주장한다 [@Ranzato2016]. Bengio 등도 RNN이 inference 때 모르는 앞 token을 모델이 만든 token으로 바꾸며, 이 학습-inference 차이가 생성 열을 따라 빠르게 쌓이는 오류를 낼 수 있다고 쓴다 [@Bengio2015]. 한편 Schmidt는 exposure bias를 학습 때 정답 문맥만, test 때 생성한 문맥을 쓰는 데서 「생기는 것처럼 보이는」 학습-test 차이라고 표현한다 [@Schmidt2019]. 이 표현의 까닭은 §5.4에서 본다.

### 5.3 copy task로 재기

차이를 직접 잰다. 생성 글은 정답이 여럿일 수 있어 「모델 접두사 뒤에 틀렸다」를 말하기 어렵다. 그래서 답이 하나뿐인 task를 고른다. 단어 40개를 그대로 옮겨 쓰는 일이다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 단어 32개 목록(apple, river, stone, … 코드 안에 있다)은 앞에 띄어쓰기를 붙이면 모두 SmolLM2의 token 하나다. 실행 첫 줄에서 확인한다. 그래서 정답 이어 쓰기 40단어는 정확히 40 token이다.
- 문항마다 `random.Random(seed)`로 목록에서 40단어를 두 번 뽑아 예시 열과 대상 열을 만든다. prompt는 `"Copy the words exactly.\nInput: {예시}\nOutput: {예시}\n\nInput: {대상}\nOutput:"`이다. 데이터 seed 5~9, seed마다 20문항이다.
- (ㄱ) 정답 접두사: prompt 뒤에 정답 40 token을 붙여 한 번 forward하고, 정답 위치마다 argmax가 정답인지 본다. teacher forcing과 같은 입력이다. (ㄴ) 자기 접두사: greedy로 40 token을 만든다(`min_new_tokens` = `max_new_tokens` = 40).
- greedy 열에서 처음 틀린 위치를 첫 오류라 하고, 그 뒤 위치에서 (ㄱ)과 (ㄴ)의 accuracy를 비교한다. 같은 위치끼리 비교하므로, 오류가 나기 쉬운 위치를 고른 효과는 두 쪽에 같다.

**가설(실행 전에 정함).** H3: 다섯 seed 모두, 첫 오류 뒤 위치에서 (ㄱ)의 accuracy가 (ㄴ)보다 0.3 이상 높다. 기준은 본 실행 전의 시험 실행(seed 0·1)에서 정했다.

**결과.** [`exposure_copy.py`](../code/part07/07-02-llm-generation/README.md)의 출력이다.

| seed | teacher forcing accuracy(전체 위치) | 오류 난 문항 | 첫 오류 위치 중앙값 | 첫 오류 뒤 위치 수 | (ㄱ) 정답 접두사 | (ㄴ) 자기 접두사 | 첫 오류 바로 다음 token (ㄱ) | 같은 자리 (ㄴ) |
|---|---|---|---|---|---|---|---|---|
| 5 | 0.836 | 19/20 | 5 | 612 | 0.817 | 0.023 | 12/18 | 1/18 |
| 6 | 0.812 | 20/20 | 5 | 662 | 0.804 | 0.029 | 16/20 | 1/20 |
| 7 | 0.830 | 20/20 | 4 | 665 | 0.826 | 0.026 | 16/20 | 1/20 |
| 8 | 0.821 | 20/20 | 4 | 651 | 0.811 | 0.018 | 15/20 | 1/20 |
| 9 | 0.826 | 20/20 | 5 | 622 | 0.809 | 0.034 | 18/20 | 1/20 |

첫 오류 위치는 0부터 센다. seed 5의 한 문항은 마지막 위치 39에서 처음 틀려 바로 다음 token이 없으므로 그 열의 분모가 18이다.

![seed별 첫 오류 뒤 위치의 accuracy](../figures/07-02-copy.svg)

그림: 첫 오류 뒤 위치에서 정답 접두사(ㄱ)와 자기 접두사(ㄴ)를 넣었을 때 다음 token accuracy. 같은 위치끼리 잰 값이다.

**판정.** (ㄱ) − (ㄴ)은 0.775~0.800으로 다섯 seed 모두 0.3을 넘어 H3이 성립했다.

**읽는 법.** teacher forcing으로 잰 위치별 accuracy는 0.81~0.84인데, greedy로 40단어를 끝까지 맞게 옮긴 문항은 100개 가운데 하나뿐이었다. [5.8장 §6.2](../part05-architectures/05-08-build-transformer.md#62-평가-token-accuracy와-sequence-accuracy)의 token accuracy와 sequence(시퀀스) accuracy가 앞 위치에 정답을 넣느냐 모델 출력을 넣느냐로 갈렸던 것과 같은 대비다. 첫 오류까지는 두 접두사가 같으므로 (ㄱ)과 (ㄴ)의 예측도 같았다(다섯 seed에서 다른 위치 0개). 곧 첫 오류 자체는 정답 접두사를 넣어도 나는 오류다. 달라지는 것은 그 뒤다. 정답 접두사를 넣으면 모델은 다음 위치에서 다시 0.80~0.83을 맞혔고, 첫 오류 바로 다음 token도, 다음 token이 있는 98문항 가운데 77개를 맞혔다. 자기 접두사를 넣으면 같은 자리를 5개만 맞혔다. 틀린 단어가 입력에 들어간 뒤에는 옮겨 쓰기로 돌아오지 못한 것이다.

오류 뒤에 같은 단어를 반복한 열도 있었다. seed 5에서 같은 단어가 가장 길게 이어진 문항은 첫 단어부터 틀렸다.

```text
정답: storm tiger seven green paper horse train dance storm
생성: money ' flower' ' flower' ' flower' ' flower' ' flower' ' flower' ' flower' ' flower'
```

`' flower'`는 목록에 없는 단어이고, 이 문항의 생성 열은 `money` 뒤에 `' flower'`를 39번 이어 썼다. §2.1의 「The capital of France is」가 같은 문장을 반복한 것과 같은 모습이다. 반복과 고르기 규칙의 관계는 [7.3장 §6](07-03-decoding.md#6-측정-방법마다-반복과-다양성)에서 본다.

**위치를 맞춘 비교의 한계.** 이 측정은 같은 위치의 token을 비교한다. 모델이 단어 하나를 건너뛰거나 끼워 넣은 뒤 나머지를 맞게 옮겼다면, 위치가 한 칸 어긋나 (ㄴ)은 모두 틀린 것으로 셈해진다. 그런 경우가 얼마나 되는지 따로 셌다. 첫 오류 99개 가운데 생성 token이 정답의 다음 단어인 것(건너뜀)은 15개, 앞 단어인 것은 7개, 나머지 77개는 둘 다 아니었다. 첫 오류 뒤의 (ㄴ) 열을 정답과 한 칸 어긋나게 맞춰도 일치율은 0.015~0.080(건너뜀 쪽)과 0.020~0.032(끼워 넣음 쪽)였다. 이 task에서 (ㄴ)이 낮은 것은 대부분 한 칸 밀린 옮겨 쓰기 때문이 아니다. 그래도 위치를 맞춘 비교는 삽입·삭제 오류 뒤에 (ㄴ)을 낮게 잰다는 것을 기억해 둔다.

이 결과는 135M base 모델, 예시 하나를 준 단어 옮겨 쓰기 task, greedy decoding에서 나온 것이다. exposure bias가 생성 품질을 일반적으로 얼마나 해치는지를 이 측정으로 말하지 않는다. 실행 조건은 §3.4와 같고, 새 프로세스로 두 번 돌려 출력이 같았다.

### 5.4 문헌은 무엇을 말하나

exposure bias가 실제 생성 품질에 얼마나 해로운지는 문헌 사이에 다툼이 있다. 각자의 조건 안에서 읽는다.

- **오류가 쌓인다는 쪽.** Ranzato 등과 Bengio 등은 학습-생성 입력의 차이로 오류가 생성 열을 따라 빠르게 쌓인다고 주장했다(§5.2) [@Ranzato2016; @Bengio2015].
- **왜곡이 제한적이라는 쪽.** He 등은 정답이 정해지지 않은 이어 쓰기인 open-ended language generation에서 exposure bias의 영향을 quality·diversity·consistency로 재는 지표를 냈다 [@He2021]. 모델이 만든 접두사 대신 데이터의 정답 접두사를 넣고 이어 쓰게 하면 접두사의 학습-생성 차이가 없어지므로 성능이 훨씬 좋아져야 한다는 생각이다 [@He2021]. 실험마다 모델이 다르다. 실제 데이터로 잰 자동 지표 실험은 wiki-103 학습 데이터의 절반으로 학습한 16층 Transformer-XL을 썼고, 3층 LSTM(long short-term memory, 장단기 메모리) language model도 따로 학습했다 [@He2021]. human evaluation(사람 평가)의 대상은 wiki-103 전체로 학습한 16층 Transformer-XL이었다 [@He2021]. 결과는 통념과 달리 접두사 차이가 일으키는 왜곡이 제한적이었고, 생성 중에 점점 커지는 것으로 보이지 않았다 [@He2021]. human evaluation에서 두 접두사 사이의 차이는 quality에서 상대 약 1%, consistency에서 약 3%였고 [@He2021], 접두사 길이가 늘어도 차이가 뚜렷이 커지지 않았다 [@He2021]. 저자들은 자신들이 고려한 설정에서 성능 손실이 제한적이라고 결론짓고 [@He2021], 분석에서 드러난 LM의 self-recovery 능력이 exposure bias의 해로운 효과를 상쇄한다는 가설을 세운다 [@He2021]. 같은 논문은 데이터 접두사와 모델 접두사의 생성을 비교하는 자기 방법론을 쓸 때 조심해야 한다고도 밝힌다 [@He2021]. 대화나 번역처럼 주어진 정답 하나만 놓고 재는 seq2seq task에서는 정답 접두사를 주면 모델이 나머지를 맞히기 훨씬 쉬워져, 결과가 크게 오도될 수 있다는 것이다 [@He2021].
- **generalization 문제라는 쪽.** Schmidt는 exposure bias가 test 때 log-likelihood(로그 가능도) 평가와 제대로 분리된 적이 없어, log-likelihood의 작은 개선이 bias 감소의 유일한 신호로 쓰여 왔다고 지적한다 [@Schmidt2019]. 그리고 test 성능을 높이는 데 가장 중요한 것은 더 나은 generalization(일반화)을 위한 regularization(규제)이라고 주장하며 [@Schmidt2019], 입력 조건 없이 글을 만드는 unconditional generation을 그 기본 benchmark(벤치마크)로 제안한다 [@Schmidt2019]. 번역처럼 입력이 주어지는 conditional task에서는 생성 과정이 아니라 입력에서 출력으로 가는 mapping을 regularize하는 것으로 보통 충분하다고 본다 [@Schmidt2019].

§5.3의 copy 측정은 He 등의 생각처럼 두 접두사를 비교하지만, 정답이 하나뿐인 옮겨 쓰기라 오류 하나가 그 뒤의 모든 위치를 바꿀 수 있는 task다. open-ended 생성에서는 정답 접두사에서 벗어나도 말이 되는 이어 쓰기가 많다. 두 결과는 task와 지표가 달라 서로를 뒤집지 않는다.

### 5.5 scheduled sampling

학습-생성 차이를 학습 쪽에서 줄이려는 방법도 있다. Bengio 등의 scheduled sampling은 학습 중 예측할 token마다 동전을 던져, 확률 $\epsilon_i$로 정답 앞 token을, $1 - \epsilon_i$로 모델의 추정(distribution에서 뽑은 token이나 argmax)을 입력으로 쓴다 [@Bengio2015]. $i$는 mini-batch(미니배치) 번호다. $\epsilon_i = 1$이면 기존 학습과 같고 $\epsilon_i = 0$이면 inference와 같은 설정이며, 학습 초반에는 정답을, 후반에는 모델 출력을 더 자주 쓰도록 $\epsilon_i$를 줄여 간다 [@Bengio2015]. 실험에서는 token마다 동전을 던졌고, 열마다 한 번 던지면 결과가 훨씬 나빴다 [@Bengio2015]. Goodfellow 등도 teacher-forced 입력과, 모델 출력을 다음 입력으로 넣는 free-running 입력을 함께 학습하거나, 생성 값과 실제 값을 무작위로 골라 입력하며 생성 값을 점점 더 쓰는 방법을 완화책으로 든다 [@Goodfellow2016].

> **핵심** 학습은 정답 열을 한 번에 넣어 모든 위치를 함께 맞히고, 생성은 모델 자신의 출력을 넣으며 하나씩 만든다. 이 입력의 차이가 exposure bias다. copy task에서 첫 오류 뒤 accuracy는 정답 접두사 0.80~0.83, 자기 접두사 0.02~0.03이었다. 이 차이가 일반적인 생성 품질을 얼마나 해치는지는 문헌의 조건에 따라 결론이 다르다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| logits의 모든 위치와 마지막 위치 | logits는 위치마다 나오고 위치 $t$의 logits는 $x_{t+1}$의 distribution을 정한다. 학습은 모든 위치를, 생성은 마지막 위치만 쓴다 |
| inference와 decoding | inference는 weight를 고정하고 출력을 계산하는 일 전체다. decoding은 그 안에서 distribution으로부터 token을 고르는 규칙이다([7.3장](07-03-decoding.md)) |
| prefill과 decode | prefill은 prompt 전체를 한 번에 넣어 cache를 채우고 첫 distribution을 낸다. decode는 새 token 하나씩 넣는다. SmolLM2 CPU에서 prompt 512 token의 prefill은 122.1 ms, decode step은 9.9 ms였다 |
| KV cache와 activation | activation은 학습 때 backward를 위해 남기는 forward 중간값이다. KV cache는 inference 때 다음 token의 attention을 위해 남기는 key·value다 |
| KV cache와 attention weight | cache는 key·value만 담는다. attention weight는 새 query마다 새로 계산하고 저장하지 않는다 |
| `max_new_tokens`와 `max_length` | `max_new_tokens`는 prompt를 빼고 새로 만들 token 수다. `max_length`는 prompt를 포함한 전체 길이이고 하위 호환을 위해 남았다 |
| 학습의 병렬과 생성의 순차 | 학습은 정답 열을 한 번에 넣어 모든 위치를 함께 계산한다. 생성은 고른 token이 다음 입력이라 step을 하나씩 돈다 |
| 오른쪽 padding과 왼쪽 padding | 오른쪽 padding이면 짧은 prompt의 마지막 위치가 pad라 그 뒤에 이어 쓴다. decoder-only의 batch 생성은 왼쪽 padding을 쓴다 |
| SmolLM2의 bos와 eos | 둘 다 id 0인 같은 special token이다. 생성은 이 id가 나오면 멈춘다 |

## 정리

- decoder-only language model은 token id `(B, T)`를 embedding, decoder block $L$개, 마지막 normalization, LM head에 차례로 넣어 logits `(B, T, V)`를 낸다. 위치 $t$의 logits는 $x_{t+1}$의 distribution을 정하고, 생성은 마지막 위치만 쓴다. SmolLM2의 LM head는 embedding과 같은 `(49152, 576)` weight를 쓴다.
- 생성은 chain rule of probability를 왼쪽부터 채우는 일이다. 마지막 위치의 distribution에서 token 하나를 고르고, 붙이고, 다시 넣기를 EOS나 `max_new_tokens`까지 반복하며, 새 token 하나에 forward pass 한 번이 든다. 직접 짠 greedy 루프는 `generate`와 같은 열을 냈다. batch 생성은 왼쪽 padding을 쓴다.
- cache 없이 step마다 열 전체를 넣으면 넣는 token이 $NT_0 + N(N-1)/2$개다. prefill과 decode로 나누면 $T_0 + N - 1$개다. SmolLM2에서 $T_0 = 512$, $N = 32$일 때 곱셈은 30.8분의 1, CPU 시간은 9.4분의 1이었다. decode step은 token 수에 비례할 만큼 빨라지지 않았다.
- KV cache는 layer마다 앞 위치의 key·value를 저장하고, query·attention weight·hidden state는 저장하지 않는다. causal mask로 앞 key·value가 뒤 token에 따라 바뀌지 않아서 가능하다. 새 token의 위치 번호는 cache 길이에서 잇는다. cache 유무의 logits 차이는 0이 아니므로 정확성은 token 열의 같음과 1·2위 logit 차이로 본다.
- cache 크기는 $2 \cdot L \cdot h_{kv} \cdot d_h \cdot T \cdot B \cdot b$바이트다. SmolLM2 float32에서 token 하나에 46,080바이트, 8,192 token이면 377,487,360바이트로 weight의 0.70배다.
- 학습은 teacher forcing으로 모든 위치를 한 번에, 생성은 자기 출력을 넣으며 하나씩 한다. 그 입력 차이가 exposure bias다. copy task에서 첫 오류 뒤 accuracy가 정답 접두사 0.80~0.83, 자기 접두사 0.02~0.03이었지만, open-ended 생성에서 그 영향이 제한적이었다는 연구도 있다.

## 확인 문제

1. prompt가 10 token이고 새 token 5개를 cache 없이 만든다. step마다 넣는 token 수의 합은?
2. 1번을 prefill과 KV cache로 바꾸면 넣는 token 수의 합은? 다섯 번째 token을 고른 뒤 cache에 든 token 수는?
3. SmolLM2-135M을 bfloat16으로 돌릴 때 batch 1, 4,096 token의 KV cache는 몇 바이트인가? $L = 30$, $h_{kv} = 3$, $d_h = 64$다.
4. KV cache는 key와 value만 저장하고 query는 저장하지 않는다. 왜 query는 필요 없나?
5. teacher forcing으로 잰 다음 token accuracy가 0.8을 넘는 모델이 greedy 생성에서는 거의 매번 망가질 수 있다. 이 장의 copy 측정으로 까닭을 설명하라.

<details>
<summary>답</summary>

1. step마다 지금까지의 열 전체를 넣으므로 10, 11, 12, 13, 14개를 넣는다. 합은 $10 + 11 + 12 + 13 + 14 = 60$이고, $NT_0 + N(N-1)/2 = 50 + 10$과 같다.
2. prefill에 10개를 넣어 첫 token을 고르고, 첫째~넷째 token을 하나씩 넣어 둘째~다섯째 token을 고른다. 합은 $10 + 4 = 14$개다. 다섯 번째 token은 아직 넣지 않았으므로 cache에는 $10 + 4 = 14$개 위치의 key·value가 있다.
3. bfloat16은 숫자 하나에 2바이트다. token 하나에 다음과 같다.

    $$2 \cdot 30 \cdot 3 \cdot 64 \cdot 2 = 23{,}040\ \text{바이트}$$

    4,096 token이면 $23{,}040 \times 4{,}096 = 94{,}371{,}840$바이트(약 0.094 GB)다. float32의 절반이다.
4. query는 그 위치가 앞 위치들을 볼 때만 쓴다. 앞 위치의 출력은 이미 계산했고, causal mask 때문에 뒤 token이 붙어도 바뀌지 않으므로 다시 계산할 일이 없다. 새 token의 다음 distribution을 내는 데는 새 위치의 query 하나와 앞 위치 전부의 key·value만 있으면 된다. 그래서 다시 쓰는 key·value만 저장한다.
5. teacher forcing accuracy는 앞 위치에 언제나 정답을 넣고 잰다. 생성에서는 모델이 한 번 틀리면 그 틀린 token이 다음 입력이 된다. copy 측정에서 첫 오류 뒤 위치의 accuracy는 정답 접두사를 넣으면 0.80~0.83이었지만, 자기 접두사를 넣으면 0.02~0.03이었다. 틀린 단어 뒤에 같은 단어를 반복하는 등 옮겨 쓰기로 돌아오지 못했다. 그래서 위치별 accuracy가 0.81~0.84인데도 40단어를 끝까지 맞게 옮긴 문항은 100개 중 하나였다. 이 차이를 exposure bias라 부른다. 다만 이것은 이 모델과 이 task의 결과다.

</details>

## 더 읽을거리

- [@Pope2022] §2. inference를 prefill과 decode로 나누고, KV cache의 메모리와 weight·cache를 읽는 비용이 batch와 길이에 따라 어떻게 바뀌는지 분석한다
- [@Kwon2023] §2·§3. prompt phase와 generation phase, token 하나의 KV cache 크기 셈, serving에서 cache 메모리가 왜 문제인지를 설명하고 PagedAttention을 제안한다
- [@HuggingFace2026v] transformers의 「How caching works」. cache가 무엇을 저장하는지, cache 객체의 모양, 직접 짠 생성 루프의 예를 싣는다
- [@Ranzato2016] §1. exposure bias라는 이름과, 학습과 생성의 입력 차이를 문제로 보는 관점을 낸다
- [@He2021] 정답 접두사와 모델 접두사의 이어 쓰기를 비교해 exposure bias의 영향을 재고, 그 영향이 제한적이었다고 보고한다
- [@Schmidt2019] §1. exposure bias를 generalization의 문제로 다시 보는 논증이다
- [@Bengio2015] §2.4. 학습 중 정답 입력과 모델 출력 입력을 섞는 scheduled sampling을 제안한다
