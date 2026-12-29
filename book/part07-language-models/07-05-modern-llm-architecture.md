# 7.5 현대 LLM의 구조 변형: RMSNorm·RoPE·MoE·long context

> **수준** L4 · **선수** [7.2 LLM이 글을 만드는 과정](07-02-llm-generation.md) · **이 장의 질문** 현대 LLM 블록은 원래 Transformer와 무엇이 다른가(RMSNorm·SwiGLU·RoPE 등)? MoE는 왜 토큰당 계산량을 크게 늘리지 않고 파라미터를 늘릴 수 있나? 긴 문맥은 어떤 구조 변경으로 다루나?

## 한눈에

- SmolLM2-135M의 layer(층)는 원래 Transformer block과 다섯 곳이 다르다. bias(편향)가 없고, normalization(정규화)이 RMSNorm이고, feed-forward network(FFN)가 SwiGLU이고, 위치 정보를 rotary position embedding(RoPE, 회전 위치 임베딩)으로 넣고, key(키)·value(값) head가 query(쿼리) head보다 적다. 이 다섯 부품을 직접 짜서 layer 0을 다시 계산하면 transformers의 출력과 최대 $1.05 \times 10^{-5}$ 차이였다. 같은 모델을 두 attention 구현으로 돌린 차이와 같은 크기다.
- 각 변경의 근거는 원 논문이 자기 조건 안에서 보고한 결과이고, 까닭을 설명하지 않은 것도 있다. RMSNorm은 평균 빼기를 버려 계산을 줄이고, SwiGLU는 gate(게이트)를 단 FFN으로 parameter(파라미터)를 맞춘 T5 실험에서 log-perplexity(모델이 정답에 준 확률의 $-\log$ 평균, §3.3)가 더 낮았다. RoPE는 query·key를 위치만큼 회전해 점수가 위치로는 상대 위치 $m - n$에만 달리게 하고, grouped-query attention(GQA)은 key-value cache(KV cache)와 decode 때 읽는 양을 $h_{kv}/h$로 줄인다.
- mixture of experts(MoE, 전문가 혼합)는 FFN 자리에 expert $E$개와 router를 두고 token(토큰)마다 $k$개만 계산한다. 전체 parameter는 expert 수와 함께, token 하나의 계산은 $k$와 함께 자란다. Mixtral 논문 표 1의 값으로 세면 전체 약 46.6B, token 하나가 쓰는 것은 약 12.7B다.
- 긴 문맥을 막는 것은 셋이다. attention 계산이 길이의 제곱으로 늘고, KV cache가 길이에 비례해 자라고, 학습 때 보지 못한 위치가 나온다. sliding window attention·GQA·RoPE scaling·ALiBi·state space model(SSM, 상태 공간 모델)은 이 가운데 서로 다른 것을 줄인다.
- SmolLM2에 config 길이 8,192의 두 배인 16,384 token을 넣으면 위치 12,288~16,383의 token당 negative log-likelihood(NLL, 음의 로그 가능도)가 8,192씩 끊어 읽은 기준보다 4.1~4.9 nat 컸다. transformers의 dynamic RoPE scaling을 켜면 그 차이가 −0.09~0.04 nat였다. linear scaling은 fine-tuning(파인튜닝) 없이는 모든 위치에서 약 3 nat 나빴다.

## 1. 원래 block에서 SmolLM2 block까지

### 1.1 다섯 변경

[5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 SmolLM2-135M의 layer 하나를 tensor(텐서) 이름과 shape로 원래 block에 맞춰 보았다. 자리는 같고 다른 것이 다섯이었다.

| 변경 | 5.6장 §6.2에서 본 것 | 이 장에서 보는 까닭 |
|---|---|---|
| bias 없음 | layer의 tensor 9개가 모두 `weight` | §2.3 |
| RMSNorm | 평균을 빼지 않고 root mean square(RMS, 제곱평균제곱근)로만 나눈다 | §2.1·§2.2 |
| SwiGLU | FFN matrix(행렬)가 셋, `down_proj(act_fn(gate_proj(x)) * up_proj(x))` | §3 |
| RoPE | 위치 표가 없다 | §4 |
| key·value head 3개 | `k_proj`·`v_proj`가 `(192, 576)` | §5 |

![원래 Transformer block과 SmolLM2 block](../figures/07-05-blocks.svg)

그림: 왼쪽은 원래 Transformer block(post-norm), 오른쪽은 SmolLM2 block(pre-norm)이다. 색칠한 칸이 원래 block과 다른 부품이다.

이 변경들은 SmolLM2가 처음 한 것이 아니다. 논문과 설정 파일에 적힌 것만 모으면 다음과 같다. 빈 칸(—)은 그 출처에서 확인하지 않은 것이다.

| 모델 | normalization | FFN | 위치 정보 | key·value head |
|---|---|---|---|---|
| Transformer [@Vaswani2017] | sublayer 출력에 더한 뒤 layer normalization(LayerNorm, 층 정규화) | ReLU, matrix 둘과 bias, $d_{\text{ff}} = 2048 = 4 \cdot 512$ | sine·cosine으로 만든 positional encoding(위치 인코딩)을 입력에 더한다 | — |
| GPT-2 [@Radford2019; @Radford2018] | sub-block 입력 쪽으로 옮기고, 마지막 block 뒤에 하나 더 | GPT를 대체로 따른다. GPT는 GELU | GPT를 대체로 따른다. GPT는 learned positional embedding | — |
| LLaMA [@Touvron2023] | sublayer 입력에 RMSNorm | SwiGLU, 크기 $\tfrac{2}{3} \cdot 4D$($D$는 원 논문의 $d$) | layer마다 RoPE | — |
| SmolLM2-135M [@HuggingFace2025] | RMSNorm, `rms_norm_eps` 1e-5 | `hidden_act` silu, `intermediate_size` 1,536 | `rope_theta` 100000 | 3개(query head 9개) |
| Mistral 7B [@Jiang2023] | — | `hidden_dim` 14,336(`dim` 4,096) | — | 8개(query head 32개), window 4,096 |
| Mixtral 8x7B [@Jiang2024] | — | FFN 자리에 expert 8개, token마다 2개 | — | 8개(query head 32개) |

원 Transformer는 sublayer마다 출력을 입력에 더한 뒤 LayerNorm을 거는 꼴이다 [@Vaswani2017]. GPT-2는 LayerNorm을 각 sub-block의 입력 쪽으로 옮기고 마지막 self-attention block 뒤에 하나를 더했다 [@Radford2019]. 그 밖에는 GPT의 세부를 대체로 따른다 [@Radford2019]. GPT는 activation function(활성화 함수)으로 GELU를, 위치 정보로 원 논문의 sinusoidal 대신 learned positional embedding을 썼다 [@Radford2018]. LLaMA는 학습 안정성을 높이려고 sublayer의 출력 대신 입력을 normalize하고, 그 함수로 RMSNorm을 쓴다 [@Touvron2023]. 같은 논문은 ReLU를 SwiGLU로 바꾸고, absolute positional embedding을 없애고 layer마다 RoPE를 더한다 [@Touvron2023]. SmolLM2-135M은 SmolLM2-1.7B와 같은 구조에 GQA를 쓴다고 논문이 적는다 [@Allal2025]. Mistral 7B는 빠른 inference(추론)를 위해 GQA를, 긴 sequence(시퀀스)를 줄어든 inference 비용으로 다루려고 sliding window attention을 쓴다 [@Jiang2023]. Mixtral 8x7B는 Mistral 7B와 같은 구조에서 layer마다 FFN을 8개로 두고, token마다 router가 둘을 골라 출력을 합친다 [@Jiang2024].

### 1.2 SmolLM2 layer를 손으로 다시 계산하기

다섯 부품을 이해했는지 확인하는 한 방법은 직접 짜서 같은 값이 나오는지 보는 것이다. [코드 폴더](../code/part07/07-05-modern-llm-architecture/README.md)의 `layer_by_hand.py`는 transformers의 모듈에서 weight(가중치)만 꺼내고, 계산은 직접 짠 함수 넷으로 한다. RMSNorm은 §2.1, SwiGLU는 §3.1, RoPE는 §4.1, key·value head를 나눠 쓰는 attention은 §5.2의 코드와 같은 식이다. 영어 문장 하나(14 token)의 embedding을 넣어 layer 0의 출력을 모델이 낸 값과 비교하고, layer 30개와 마지막 RMSNorm, LM head까지 모두 손으로 돌려 logits(로짓)도 비교한다.

```text
config: 576 30 9 3 1536 1e-05 100000 silu default
token 14 layer 0 출력 shape (1, 14, 576)
layer 0 최대 차이 1.049041748046875e-05 | 출력 값의 최대 크기 22.68156623840332
30 layer + norm + LM head logits 최대 차이 9.012222290039062e-05
다음 token 같음 True
참고: eager 구현과 sdpa 구현의 layer 0 최대 차이 1.049041748046875e-05 | 손 계산과 eager의 차이 1.9073486328125e-06
```

layer 0의 출력은 최대 $1.05 \times 10^{-5}$ 차이로 같았다. 출력 값의 크기가 22.7까지 가므로 float32 반올림 수준의 차이다. 같은 모델의 attention 구현을 `sdpa`에서 `eager`로 바꾸기만 해도 같은 자리의 차이가 $1.05 \times 10^{-5}$였고, 손 계산과 `eager`의 차이는 $1.9 \times 10^{-6}$이었다. 손 계산의 attention은 `eager`처럼 score matrix를 만들어 softmax(소프트맥스)를 거는 식이라 그쪽과 더 가깝다. 30개 layer를 모두 지난 logits의 최대 차이는 $9.0 \times 10^{-5}$였고, 14개 위치의 다음 token은 모두 같았다. 이 장의 나머지 절은 이 부품들을 하나씩 떼어 「왜 이렇게 바꿨나」를 본다.

> **핵심** SmolLM2의 layer는 pre-norm block에 다섯 변경을 더한 것이다. bias를 빼고, LayerNorm 대신 RMSNorm을, matrix 둘의 FFN 대신 SwiGLU를, 위치 표 대신 RoPE를 쓰고, key·value head를 3개만 둔다. 이 다섯을 직접 짜면 transformers와 같은 출력이 나온다.

## 2. RMSNorm과 bias 제거

### 2.1 평균을 빼지 않는다

[4.6장 §5](../part04-deep-learning/04-06-regularization-normalization.md#5-layer-normalization)의 LayerNorm은 한 예제 안에서 평균을 빼고 standard deviation(표준편차)으로 나눈 뒤 학습하는 $\boldsymbol{\gamma}$·$\boldsymbol{\beta}$로 크기와 위치를 다시 정한다. RMSNorm의 정의와 transformers 구현은 [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 보았다. 여기서는 평균 빼기를 버린 까닭을 본다.

Zhang·Sennrich는 LayerNorm의 re-centering invariance(불변성)가 없어도 된다는 가설을 세우고 RMSNorm을 제안했다 [@Zhang2019b]. re-centering invariance는 입력이나 weight matrix를 어떤 양만큼 옮겨도(shift) LayerNorm 뒤의 summed input이 그대로인 성질이다 [@Zhang2019b]. 저자들은 평균을 빼는 normalization이 hidden state(은닉 상태)나 gradient(기울기)의 variance(분산)를 줄이지 않는다고 주장하고 [@Zhang2019b], LayerNorm이 성공한 까닭은 re-centering이 아니라 re-scaling invariance라고 가설을 세운다 [@Zhang2019b]. 그래서 summed input을 RMS로만 normalize한다 [@Zhang2019b].

$$\bar{a}_i = \frac{a_i}{\mathrm{RMS}(\mathbf{a})} g_i$$

$$\mathrm{RMS}(\mathbf{a}) = \sqrt{\frac{1}{n} \sum_{i=1}^{n} a_i^2}$$

$\mathbf{a}$는 한 layer의 summed input vector(벡터)이고 $a_i$는 그 $i$번째 원소, $n$은 원소 수, $g_i$는 학습하는 gain이다 [@Zhang2019b]. LayerNorm과 비교하면 평균 $\mu$를 빼는 단계와 더하는 bias $\boldsymbol{\beta}$가 없다. 평균을 빼지 않으면 $\mathrm{RMS}$는 standard deviation이 아니라 원점에서 잰 크기다. 평균이 0이면 둘이 같다.

두 invariance를 코드로 가른다. 입력을 3배로 하는 것은 re-scaling이고, 모든 원소에 2를 더하는 것은 re-centering이 지우는 이동이다. 직접 짠 RMSNorm을 PyTorch의 `nn.RMSNorm`, transformers의 `LlamaRMSNorm`과도 비교한다.

```python
import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaRMSNorm

torch.manual_seed(5)
x = torch.randn(4, 576)                                     # 위치 4개, D = 576
w = torch.rand(576) + 0.5                                   # 1이 아닌 weight
mine = lambda v: w * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5)
ref, llama = nn.RMSNorm(576, eps=1e-5), LlamaRMSNorm(576, eps=1e-5)
ref.weight.data, llama.weight.data = w.clone(), w.clone()
print((mine(x) - ref(x)).abs().max().item(), (mine(x) - llama(x)).abs().max().item())
ln = nn.LayerNorm(576, eps=1e-5)
ln.weight.data = w.clone()
for name, f in [("RMSNorm", mine), ("LayerNorm", ln)]:
    scale = (f(3 * x) - f(x)).abs().max().item()            # 입력을 3배로
    shift = (f(x + 2) - f(x)).abs().max().item()            # 입력의 모든 원소에 2를 더한다
    print(name, f"{scale:.1e}", f"{shift:.3f}")
print(sum(p.numel() for p in ref.parameters()), sum(p.numel() for p in ln.parameters()))
```

```text
4.76837158203125e-07 4.76837158203125e-07
RMSNorm 2.6e-05 4.265
LayerNorm 2.7e-05 0.000
576 1152
```

직접 짠 식은 `nn.RMSNorm`·`LlamaRMSNorm`과 최대 $4.8 \times 10^{-7}$ 차이로 같다. 입력을 3배로 하면 둘 다 출력이 거의 그대로다. $2.6 \times 10^{-5}$가 남는 것은 분모의 epsilon 때문이다. epsilon은 입력과 함께 3배가 되지 않으므로 re-scaling invariance는 epsilon만큼 깨진다. 모든 원소에 2를 더하면 LayerNorm은 평균을 빼서 그 이동을 지우지만, RMSNorm의 출력은 4.265까지 달라졌다. 원 논문도 RMSNorm이 입력의 re-scaling에는 invariant하지만 re-centering하지 않으므로 모든 이동에 invariant하지는 않다고 적는다 [@Zhang2019b]. weight matrix 전체를 scale하는 것에도 invariant하지만, weight vector마다 다른 scale에는 그렇지 않다 [@Zhang2019b]. parameter는 RMSNorm이 weight 576개, LayerNorm이 weight와 bias 1,152개다.

> **표준과 관례** epsilon의 기본값은 구현마다 다르다. PyTorch 2.11의 `nn.RMSNorm`은 논문의 식에 epsilon을 더한 $\sqrt{\epsilon + \frac{1}{n}\sum_i x_i^2}$로 나누고 [@PyTorch2026x], `eps`를 주지 않으면 계산 형의 machine epsilon(float32면 `torch.finfo(torch.float32).eps`)을 쓴다 [@PyTorch2026x]. transformers의 `LlamaRMSNorm`은 생성자 기본값이 1e-6이고, 입력을 float32로 바꿔 계산한 뒤 원래 dtype(데이터 타입)으로 되돌려 weight를 곱한다 [@HuggingFace2026m]. SmolLM2의 `config.json`은 `rms_norm_eps`를 1e-5로 둔다 [@HuggingFace2025]. 그래서 위 코드는 셋 모두에 1e-5를 직접 주었다. transformers 소스는 `LlamaRMSNorm`이 T5의 `T5LayerNorm`과 같다고 적는다 [@HuggingFace2026m]. `nn.RMSNorm`은 1로 초기화한 원소별 weight만 학습하고 bias 인자가 없다 [@PyTorch2026x].

### 2.2 계산을 줄인다: 논문이 잰 조건

평균을 구하고 빼는 단계가 없으니 계산이 단순하다. 저자들은 그래서 RMSNorm이 LayerNorm보다 효율적이라고 말한다 [@Zhang2019b]. 여러 task(과제)와 구조에서 LayerNorm과 비슷한 성능을 내면서 running time을 모델에 따라 7%~64% 줄였다고 보고한다 [@Zhang2019b]. 이 수치의 조건은 다음과 같다. 따로 적지 않으면 TITAN X(Pascal) 한 장에서 재고 세 번 평균을 냈으며, TensorFlow·PyTorch·Theano 구현으로 실험했다 [@Zhang2019b].

| 모델 | 결과 | 조건 |
|---|---|---|
| gated recurrent unit(GRU, 게이트 순환 유닛) RNNSearch(TensorFlow, Nematus) | LayerNorm은 normalization 없는 기준보다 약 67% 느렸고, RMSNorm은 LayerNorm보다 약 25% 빨랐다 [@Zhang2019b] | WMT14 영어-독일어, 1k step당 시간 |
| Theano·PyTorch 번역 모델 | LayerNorm과 비슷한 번역 품질에 11%~34% 빨랐다 [@Zhang2019b] | Theano·PyTorch 구현의 번역 모델 |
| Transformer base(사내 TensorFlow 구현) | normalization 없이는 학습이 실패했고, RMSNorm은 LayerNorm과 비슷한 BLEU에 7%~9% 빨랐다 [@Zhang2019b] | WMT14 영어-독일어, 300K step |

이 속도 비율은 2019년의 graphics processing unit(GPU, 그래픽 처리 장치)과 당시 구현에서 잰 것이다. 이 책은 RMSNorm의 시간을 재지 않았고, 위 수치를 이 장의 CPU 실행과 나란히 놓지 않는다.

### 2.3 bias를 빼기

SmolLM2의 `config.json`은 `attention_bias`를 false로 두고 [@HuggingFace2025], transformers의 `LlamaConfig`는 `attention_bias`·`mlp_bias`의 기본값을 False로 둔다 [@HuggingFace2026m]. 이 계열의 앞선 예는 T5다. T5는 sub-component 입력마다 LayerNorm을 걸되, activation을 rescale만 하고 additive bias는 쓰지 않는 단순화한 버전을 쓴다 [@Raffel2020]. SwiGLU를 낸 GLU Variants 논문도 T5 codebase를 따라 bias 없는 FFN을 기준으로 쓴다 [@Shazeer2020]. 까닭을 적은 것은 PaLM이다. PaLM은 fully connected layer(완전 연결 층)의 weight matrix(논문은 dense kernel이라 부른다)와 LayerNorm 어디에도 bias를 쓰지 않았고, 그것이 큰 모델의 학습 안정성을 높였다고 보고한다 [@Chowdhery2023]. 그 항목에는 근거 수치나 ablation이 없다 [@Chowdhery2023]. 이 장이 확인한 출처 가운데 bias를 뺀 효과를 잰 것은 없으므로, 이 변경은 「쓰는 모델들이 이렇게 한다」 이상으로 읽지 않는다.

parameter 수로는 작다. [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 센 대로 SmolLM2 크기의 원래 block에서 attention·FFN·LayerNorm의 bias를 빼면 layer 하나에 5,568개가 준다. layer의 parameter 3,540,096개의 0.16%다.

> **핵심** RMSNorm은 LayerNorm에서 평균 빼기와 bias $\boldsymbol{\beta}$를 버리고 RMS로만 나눈다. 입력을 몇 배로 해도 출력이 그대로인 re-scaling invariance는 남고, 입력을 옮겨도 그대로인 re-centering invariance는 버린다. 원 논문은 이것으로 비슷한 품질에 계산 시간을 줄였다고 보고했고, 그 수치는 2019년 GPU 구현의 조건 안에서만 읽는다.

## 3. SwiGLU

### 3.1 gate를 단 FFN

[5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 SmolLM2의 FFN은 `down_proj(act_fn(gate_proj(x)) * up_proj(x))`이고, `act_fn`은 SiLU $z\,\sigma(z)$였다. 원래 FFN([5.6장 §2](../part05-architectures/05-06-transformer.md#2-position-wise-feed-forward-network))과 달리 matrix가 셋이고, 둘의 출력을 원소마다 곱한다. 이 꼴은 gate에서 왔다.

Dauphin 등은 layer 출력 $\mathbf{X} * \mathbf{W} + \mathbf{b}$를 gate $\sigma(\mathbf{X} * \mathbf{V} + \mathbf{c})$로 원소마다 조절하는 구조를 gated linear unit(GLU)이라 부른다 [@Dauphin2017].

$$h(\mathbf{X}) = (\mathbf{X} * \mathbf{W} + \mathbf{b}) \otimes \sigma(\mathbf{X} * \mathbf{V} + \mathbf{c})$$

$*$는 원 논문에서 convolution(합성곱)이고, $\otimes$는 element-wise product(원소별 곱), $\sigma$는 sigmoid(시그모이드)다 [@Dauphin2017]. 저자들은 GLU가 gradient에 linear한 경로를 주어 깊은 구조의 vanishing gradient(기울기 소실)를 줄이면서 비선형 능력을 지킨다고 말한다 [@Dauphin2017]. $\mathbf{X}$의 gradient를 $\nabla\mathbf{X}$라 하면 $\mathbf{X} \otimes \sigma(\mathbf{X})$의 gradient에는 켜진 gate에서 줄어들지 않는 항 $\nabla\mathbf{X} \otimes \sigma(\mathbf{X})$가 있어, 곱셈 꼴의 residual connection(잔차 연결)처럼 볼 수 있다는 것이다 [@Dauphin2017]. gate는 다음 단어를 맞히는 데 어떤 feature(특징)가 관련 있는지 모델이 고르게 한다고도 말한다 [@Dauphin2017]. perplexity는 정답 token에 모델이 준 확률의 $-\log$를 평균 내 exp를 씌운 값으로, 낮을수록 정답에 높은 확률을 준 것이다(정의와 계산은 [7.4장 §2.1](07-04-language-model-evaluation.md#21-정의-cross-entropy의-exp)에서 본다). parameter 수를 비슷하게 맞춘 gated convolutional language model(언어 모델) 비교에서, GLU network는 WikiText-103에서 다른 gate나 ReLU·Tanh보다 낮은 perplexity로 수렴했다 [@Dauphin2017].

Shazeer는 이 GLU를 두 linear projection(투영)의 element-wise product(하나는 sigmoid를 거친다)으로 소개하고, sigmoid 자리에 다른 함수를 쓴 변형을 Transformer FFN에서 시험했다 [@Shazeer2020]. 그 가운데 SwiGLU는 sigmoid 자리에 $\mathrm{Swish}_\beta(x) = x\,\sigma(\beta x)$를 쓴 것이다 [@Shazeer2020]. FFN 변형은 bias를 빼고 다음과 같이 쓴다 [@Shazeer2020].

$$\mathrm{FFN}_{\mathrm{SwiGLU}}(\mathbf{x}) = \big(\mathrm{Swish}_1(\mathbf{x}\mathbf{W}) \otimes \mathbf{x}\mathbf{V}\big)\mathbf{W}_2$$

$\mathbf{x}$는 위치 하나의 행 vector `(D,)`, $\mathbf{W}$·$\mathbf{V}$는 `(D, d_ff)`, $\mathbf{W}_2$는 `(d_ff, D)`다. $\mathrm{Swish}_1(z) = z\,\sigma(z)$가 SiLU다. transformers의 `LlamaMLP`에서 $\mathbf{W}$는 `gate_proj`, $\mathbf{V}$는 `up_proj`, $\mathbf{W}_2$는 `down_proj`이고, 계산은 `down_proj(act_fn(gate_proj(x)) * up_proj(x))`다 [@HuggingFace2026m]. `nn.Linear`의 weight는 `(out, in)`으로 저장되므로 코드에서는 transpose(전치)해서 곱한다.

```python
import torch
import torch.nn.functional as F
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaMLP

torch.manual_seed(5)
mlp = LlamaMLP(LlamaConfig(hidden_size=576, intermediate_size=1536, hidden_act="silu"))   # 무작위 weight
x = torch.randn(4, 576)
gate, up, down = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
mine = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T           # SiLU(x W_gate) ⊙ (x W_up) → W_down
print((mine - mlp(x)).abs().max().item())
z = torch.linspace(-4, 4, 9)
print((F.silu(z) - z * torch.sigmoid(z)).abs().max().item())
print([tuple(p.shape) for p in mlp.parameters()], sum(p.numel() for p in mlp.parameters()))
D = 576
print(2 * D * 4 * D, 8 * D * D, 2 / 3 * 4 * D)              # d_ff = 4D인 FFN의 weight 수, 8D², 맞추는 d_ff
```

```text
0.0
2.384185791015625e-07
[(1536, 576), (1536, 576), (576, 1536)] 2654208
2654208 2654208 1536.0
```

직접 쓴 식은 `LlamaMLP`와 차이가 0.0이다. `F.silu`는 $z\,\sigma(z)$와 $2.4 \times 10^{-7}$ 안에서 같다. matrix 셋은 `(1536, 576)` 둘과 `(576, 1536)` 하나이고 parameter는 2,654,208개다.

### 3.2 $d_{\text{ff}}$를 3분의 2로

SwiGLU FFN은 matrix가 셋이라, 같은 $d_{\text{ff}}$면 원래 FFN보다 parameter가 1.5배다. Shazeer는 parameter 수와 계산량을 같게 하려고 GLU 변형의 $d_{\text{ff}}$를 3분의 2로 줄여 비교했다 [@Shazeer2020]. 실험의 T5 base는 $d_{\text{model}} = 768$, $d_{\text{ff}} = 3072$이고, GLU 변형은 $d_{\text{ff}}$를 2,048로 줄였다 [@Shazeer2020]. matrix 둘의 $2 \cdot 768 \cdot 3072$와 matrix 셋의 $3 \cdot 768 \cdot 2048$은 둘 다 4,718,592다. LLaMA도 SwiGLU를 쓰면서 FFN 차원을 PaLM의 $4D$ 대신 $\tfrac{2}{3} \cdot 4D$로 쓴다(원 논문은 모델 차원을 $d$로 쓴다) [@Touvron2023].

SmolLM2에 대 보면 $\tfrac{2}{3} \cdot 4 \cdot 576 = 1536$으로 `intermediate_size`와 정확히 같다. 위 코드의 마지막 줄처럼 parameter도 $3 \cdot 576 \cdot 1536 = 2{,}654{,}208$로, $d_{\text{ff}} = 4D$인 ReLU FFN의 $2 \cdot 576 \cdot 2304$, 곧 $8D^2$와 같다. [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)가 「$d_{\text{ff}}$가 `D`의 약 2.67배」라 적은 2.67이 $\tfrac{8}{3}$이다. 그래서 SwiGLU로 바꿔도 [5.6장 §6.1](../part05-architectures/05-06-transformer.md#61-block-하나의-parameter)의 「FFN이 block parameter의 약 3분의 2」라는 어림은 그대로다. token 하나의 FFN 곱셈 수도 weight 수와 같으니 바뀌지 않는다.

### 3.3 보고된 개선과 그 조건

Shazeer의 실험은 C4의 span-filling 목표로 524,288 step pre-training(사전학습)했다. batch(배치)는 example 128개, 입력은 512 token이고 pre-training에 dropout(드롭아웃)이 없다 [@Shazeer2020]. held-out C4 log-perplexity(§3.1의 perplexity의 log)는 $\mathrm{FFN}_{\mathrm{ReLU}}$ 1.677, $\mathrm{FFN}_{\mathrm{GEGLU}}$ 1.633, $\mathrm{FFN}_{\mathrm{SwiGLU}}$ 1.636이고, GEGLU와 SwiGLU가 가장 좋았다 [@Shazeer2020]. GLUE·SuperGLUE·SQuAD fine-tuning 결과는 noisy하지만 새 GLU 변형이 대부분의 task에서 가장 좋았다고 보고한다 [@Shazeer2020]. PaLM은 이 결과를 근거로 multilayer perceptron(MLP, 다층 퍼셉트론)에 SwiGLU를 쓰고, matrix가 셋이 되지만 계산을 맞춘 실험에서 품질이 나아졌다고 적는다 [@Chowdhery2023].

왜 잘 되는지는 원 논문도 설명하지 않는다. 저자는 결론에서 이 구조들의 성공을 「divine benevolence」 덕으로 돌린다고 적는다 [@Shazeer2020]. Dauphin 등의 gradient 경로 설명(§3.1)은 convolutional language model에서 나온 것이고, Transformer FFN에서 그 설명을 따로 확인한 출처는 이 장에 없다.

> **핵심** SwiGLU는 FFN의 첫 matrix 출력에 SiLU를 건 것을 둘째 matrix 출력에 원소마다 곱하는 gate 구조다. matrix가 셋이라 $d_{\text{ff}}$를 $\tfrac{2}{3} \cdot 4D$로 줄이면 parameter와 곱셈 수가 원래 FFN과 같다. SmolLM2의 1,536이 그 값이다. 품질 개선은 T5 base에서 parameter·계산을 맞춘 조건의 보고이고, 원 논문은 까닭을 설명하지 않는다.

## 4. RoPE

### 4.1 위치가 상대 위치로만 점수에 들어가게

[5.6장 §5.2](../part05-architectures/05-06-transformer.md#52-sinusoidal-positional-encoding)에서 sinusoidal positional encoding은 위치를 일정한 거리만큼 옮기는 일이 차원 쌍마다의 회전이었다. 그 표는 embedding에 더해졌다. RoPE는 회전을 더하지 않고 query와 key에 직접 건다. 그 절의 진동수 $\omega_i = 10000^{-2i/D}$가 아래 $\theta_i$의 자리이고, RoPE는 head마다 query·key에 걸므로 지수의 분모가 $D$가 아니라 $d_h$다.

RoFormer를 낸 Su 등은 query·key의 dot product(내적)가 두 token의 embedding $\mathbf{x}_m$·$\mathbf{x}_n$과 상대 위치 $m - n$만의 함수가 되기를 요구한다 [@Su2021]. 2차원에서는 affine transformation(아핀 변환)한 word embedding(단어 임베딩) vector를 위치 index의 배수만큼의 각도로 회전하면 된다 [@Su2021]. $d_h$가 짝수이면 $d_h$차원을 $d_h/2$개의 2차원 부분공간으로 나눠 각각 회전하고, 쌍 $i$의 각속도는 다음과 같다 [@Su2021].

$$\theta_i = b^{-2i/d_h}, \quad i = 0, 1, \dots, d_h/2 - 1$$

$b$는 밑으로 원 논문은 10000이고, $d_h$는 head 하나의 차원(원 논문의 $d$)이다. 원 논문은 $i$를 1부터 세어 지수를 $-2(i-1)/d$로 적고 [@Su2021], 이 장은 코드와 같이 0부터 센다. 위치 $m$의 query는 쌍 $i$를 각도 $m\theta_i$만큼, 위치 $n$의 key는 $n\theta_i$만큼 돌린다. 이 회전을 matrix $\mathbf{R}_m$으로 쓰면 query는 $\mathbf{q}_m = \mathbf{R}_m \mathbf{W}_q \mathbf{x}_m$, key는 $\mathbf{k}_n = \mathbf{R}_n \mathbf{W}_k \mathbf{x}_n$이고 [@Su2021], 두 회전이 합쳐져 상대 회전 하나만 남는다.

$$\mathbf{q}_m^\top \mathbf{k}_n = \mathbf{x}_m^\top \mathbf{W}_q^\top \mathbf{R}_m^\top \mathbf{R}_n \mathbf{W}_k \mathbf{x}_n = \mathbf{x}_m^\top \mathbf{W}_q^\top \mathbf{R}_{n-m} \mathbf{W}_k \mathbf{x}_n$$

$\mathbf{W}_q$·$\mathbf{W}_k$는 query·key projection이고, $\mathbf{R}_{n-m} = \mathbf{R}_m^\top\mathbf{R}_n$은 위치 차이만큼의 회전 matrix다 [@Su2021]. 원 논문 식 (16)은 마지막 변에서 $\mathbf{W}_q$의 transpose를 생략해 적는다 [@Su2021]. 회전 matrix는 orthogonal(직교)이라 vector의 크기를 바꾸지 않고, 저자들은 그래서 위치 정보를 넣는 과정이 안정적이라고 쓴다 [@Su2021]. 앞선 방법들이 position embedding을 더하는(additive) 것과 달리 RoPE는 곱하는(multiplicative) 방식이다 [@Su2021].

![RoPE의 회전과 밑에 따른 파장](../figures/07-05-rope.svg)

그림: 위는 한 차원 쌍에서 query와 key를 위치만큼 돌린 모습이다. $(m, n) = (5, 2)$와 $(8, 5)$는 위치가 달라도 두 vector 사이 각이 $3\theta$로 같다. 아래는 $d_h = 64$일 때 차원 쌍 $i$마다 한 바퀴 도는 데 드는 위치 수 $2\pi/\theta_i$이고, 세로축은 log 눈금이다.

SmolLM2의 head 차원 $d_h = 64$와 밑 100000으로 확인한다. 같은 query·key를 위치 쌍만 바꿔 넣는다.

```python
import torch

d, b = 64, 100000.0                                         # SmolLM2의 head 차원과 밑
theta = b ** (-torch.arange(0, d, 2) / d)                   # θ_i, (d/2,)


def rope(x, m):                                             # rotate_half 꼴: 차원 i와 i + d/2가 쌍
    c, s = torch.cos(m * theta).repeat(2), torch.sin(m * theta).repeat(2)
    return x * c + torch.cat([-x[d // 2:], x[:d // 2]]) * s


torch.manual_seed(5)
q, k = torch.randn(d), torch.randn(d)
for m, n in [(3, 0), (10, 7), (100, 97), (5000, 4997), (50, 0)]:
    print(m, n, round((rope(q, m) @ rope(k, n)).item(), 4))
print(round((q @ k).item(), 4), round((rope(q, 100).norm() - q.norm()).item(), 6))
```

```text
3 0 -2.6811
10 7 -2.6811
100 97 -2.6811
5000 4997 -2.6814
50 0 -1.3511
-0.5929 0.0
```

$m - n = 3$인 쌍 넷은 위치가 0에서 5000까지 달라도 점수가 소수 셋째 자리까지 $-2.681$로 같다. 5000에서 넷째 자리가 다른 것은 각도가 커져 float32로 계산한 cosine·sine의 반올림이 커지기 때문이다. `rope.py`가 seed(시드) 5~9로 같은 네 쌍을 재면 점수의 최대 차이는 $2.3 \times 10^{-5}$~$1.95 \times 10^{-4}$였다. $m - n = 50$이면 점수가 $-1.3511$로 다르고, 회전하지 않은 $\mathbf{q}^\top\mathbf{k}$는 $-0.5929$다. 회전은 vector의 길이를 바꾸지 않는다(마지막 값 0.0).

저자들은 $\theta_i$를 이렇게 두면 상대 위치가 커질수록 dot product가 줄어드는 long-term decay 성질이 있다고 말한다 [@Su2021]. PaLM은 RoPE가 긴 sequence 길이에서 더 좋은 성능을 보였다는 이유로 absolute·relative position embedding 대신 RoPE를 쓴다고 적는다 [@Chowdhery2023].

### 4.2 두 가지 꼴과 밑

원 논문은 회전 matrix가 sparse해서 matrix 곱 대신 원소마다 곱해 계산하는 꼴을 주는데, 그 꼴에서는 이웃한 두 성분 $(x_1, x_2), (x_3, x_4), \dots$가 같은 $\theta$를 쓰는 쌍이다 [@Su2021]. transformers의 Llama 구현은 다르게 묶는다. `rotate_half`는 마지막 축을 앞뒤 절반 $\mathbf{x}_1$·$\mathbf{x}_2$로 나눠 `cat(-x2, x1)`을 돌려주고 [@HuggingFace2026m], `apply_rotary_pos_emb`는 `q * cos + rotate_half(q) * sin`을 계산한다 [@HuggingFace2026m]. cos·sin은 `freqs = position · inv_freq`(`inv_freq`는 차원 쌍마다의 $\theta_i$)를 `cat(freqs, freqs)`로 이어 붙여 만들므로 차원 $i$와 $i + d_h/2$가 같은 각도를 쓴다 [@HuggingFace2026m]. 두 꼴이 차원 순서만 다른 같은 회전인지 확인한다.

```python
import torch

d, b, m = 8, 10000.0, 3
theta = b ** (-torch.arange(0, d, 2) / d)                   # 차원 쌍 넷의 θ_i
c, s = torch.cos(m * theta), torch.sin(m * theta)
torch.manual_seed(5)
x = torch.randn(d)
pairs = torch.stack([x[0::2] * c - x[1::2] * s, x[0::2] * s + x[1::2] * c], dim=-1).flatten()
perm = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])   # 짝수 자리를 앞 절반으로
y = x[perm]
half = y * torch.cat([c, c]) + torch.cat([-y[d // 2:], y[:d // 2]]) * torch.cat([s, s])
print(perm.tolist())
print((pairs[perm] - half).abs().max().item())
```

```text
[0, 2, 4, 6, 1, 3, 5, 7]
0.0
```

이웃 쌍 꼴로 돌린 결과의 차원 순서를 `[0, 2, 4, 6, 1, 3, 5, 7]`로 바꾸면, 같은 순서로 바꾼 입력을 절반 쌍 꼴로 돌린 결과와 차이가 0.0이다. query와 key의 차원을 같은 순서로 바꿔도 dot product는 그대로이므로 점수도 같다. `rope.py`에서 seed 5~9로 잰 두 꼴의 점수 차이는 $9.6 \times 10^{-7}$ 이하였다. 다만 두 꼴은 같은 weight로 바꿔 쓸 수 없다. 한 꼴로 학습한 $\mathbf{W}_Q$·$\mathbf{W}_K$를 다른 꼴의 구현에 쓰려면 그 출력 차원의 순서를 위의 `perm`처럼 바꿔야 한다.

> **표준과 관례** RoPE의 정의는 원 논문의 회전이고, 차원을 어떻게 쌍으로 묶는지는 구현이 정한다. 원 논문의 원소별 계산은 이웃 쌍이고 [@Su2021], transformers Llama 구현은 앞뒤 절반의 쌍이다 [@HuggingFace2026m]. SmolLM2의 `config.json`에는 `rope_interleaved: false`가 있다 [@HuggingFace2025]. 설치된 transformers 5.24.1의 `configuration_llama.py`·`modeling_llama.py`·`modeling_rope_utils.py`에서 이 키 이름을 찾으면 한 번도 나오지 않는다(`rope.py`). 이 값과 상관없이 Llama 구현은 절반 쌍으로 계산한다.

밑 $b$는 모델마다 다르다. 원 논문은 10000이고 [@Su2021], SmolLM2는 `rope_theta`를 100000으로 둔다 [@HuggingFace2025]. transformers의 기본 RoPE는 `inv_freq`를 `1 / (rope_theta ** (arange(0, dim, 2) / dim))`로 만든다 [@HuggingFace2026m]. `rope.py`가 이 식으로 만든 cos·sin은 SmolLM2 설정으로 만든 `LlamaRotaryEmbedding`의 값과 위치 0~8,191에서 차이가 0.0이었다. 위 그림의 아래 칸이 밑의 효과다. 첫 쌍은 어느 밑이든 $\theta = 1$이라 약 6.28 위치마다 한 바퀴 돈다. 마지막 쌍($i = d_h/2 - 1 = 31$)은 $b = 10000$이면 약 47,117 위치, $b = 100000$이면 약 438,460 위치에 한 바퀴다. 밑이 크면 느리게 도는 쌍이 많아진다. SmolLM2 논문은 1.7B 모델의 문맥 길이를 2k에서 8k token으로 늘리면서 RoPE 값을 130k로 두고 이어 학습했다고 적는다 [@Allal2025]. 135M의 밑 100000을 어떻게 정했는지는 이 장이 확인한 출처에 없다.

### 4.3 KV cache에는 회전한 key가 들어간다

[7.2장 §4](07-02-llm-generation.md#4-kv-cache)의 KV cache는 앞 위치의 key를 저장했다. transformers의 `LlamaAttention`은 query·key에 `apply_rotary_pos_emb`를 먼저 하고, 그 뒤에 `cache.update`로 key·value를 cache에 넣는다 [@HuggingFace2026m]. 그래서 cache에는 자기 위치만큼 이미 회전한 key가 들어 있다. 새 token의 query는 그 token의 위치만큼 돌리면 된다. 점수는 위치로는 $m - n$에만 달리므로, 앞 key를 다시 돌릴 필요가 없다. 대신 새 token의 위치 번호가 맞아야 한다. [7.2장 §4.3](07-02-llm-generation.md#43-smollm2의-cache)에서 cache 뒤 새 token의 position id를 0으로 주자 logits가 15.36까지 달라진 것이 이 회전 각도가 틀린 경우다.

### 4.4 다른 길: 점수에 위치 bias를 더하기, 위치 정보 없이

RoPE 말고도 상대 위치를 쓰는 방법이 있다. [6.3장 §4.5](../part06-computer-vision/06-03-vit-swin.md#45-relative-position-bias)의 relative position bias는 두 위치의 상대 위치에 따라 정해지는 학습 값을 attention score에 더한다.

- **T5.** key-query offset마다 학습한 scalar(스칼라) 하나를 attention logit에 더한다 [@Raffel2020]. 이 값은 모든 layer가 공유하고 layer 안에서는 head마다 다르다 [@Raffel2020]. embedding은 32개이고, 범위는 offset 128까지 log 크기로 넓어지며, 128 너머는 모두 같은 embedding을 쓴다 [@Raffel2020].
- **ALiBi(attention with linear biases).** word embedding에 positional embedding을 더하지 않고, query-key score에 거리에 비례하는 penalty를 준다 [@Press2022]. network 어디에도 position embedding이 없고, dot product 뒤에 학습하지 않는 bias $m \cdot [-(i-1), \dots, -2, -1, 0]$을 더한다 [@Press2022]. $m$은 학습 전에 정한 head별 slope로, head가 8개면 $1/2^1, \dots, 1/2^8$이다 [@Press2022]. 이 글머리표에서만 $m$은 slope이고 $i$는 query의 위치다. 저자들은 길이 1024로 학습한 1.3B ALiBi 모델이 길이 2048 입력에서, 2048로 학습한 sinusoidal 모델과 같은 perplexity를 내면서 학습은 11% 빠르고 메모리는 11% 덜 썼다고 보고한다 [@Press2022].
- **위치 정보 없이.** Haviv 등은 positional encoding이 전혀 없는 causal Transformer language model도 표준 모델에 뒤지지 않는다고 보고한다 [@Haviv2022]. causal mask만 걸어도 block이 순서를 구별한다는 것(순서를 바꾸면 각 token이 볼 수 있는 앞 위치가 달라진다)은 [5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)에서 보았다.

> **핵심** RoPE는 query·key의 차원 쌍마다 위치에 비례하는 각도로 회전한다. 회전 둘이 합쳐져 점수는 위치로는 상대 위치 $m - n$에만 달린다. 원 논문은 이웃 쌍을, transformers Llama는 앞뒤 절반 쌍을 묶는데 차원 순서만 다른 같은 회전이다. cache에는 회전한 key가 들어가므로 새 token의 위치 번호가 맞아야 한다.

## 5. key·value를 나눠 쓰기: MQA와 GQA

### 5.1 긴 열·큰 batch에서 key·value 읽기가 decode 비용이 된다

decode step에서 key·value를 읽는 비용이 커지는 것은 열이 길고 batch가 클 때다. Pope 등은 accelerator(가속기)에서 forward pass(순전파)마다 weight와 KV cache를 메모리에서 계산 core로 옮겨야 하고, batch와 길이가 작으면 weight를, 2048 token 이상의 길이에 batch 512 이상처럼 크면 KV cache를 읽는 시간이 지배한다고 쓴다 [@Pope2022]. [7.2장 §3.4](07-02-llm-generation.md#34-cpu에서-재기)의 CPU 측정(batch 1, $T_0 \le 2{,}048$)은 decode step이 느린 까닭을 가려내지 않았다. 그 조건에서 SmolLM2의 float32 cache는 2,048 token에 94,371,840바이트로, weight 538,060,032바이트의 약 0.18배다. 두 값은 [7.2장 §4.4](07-02-llm-generation.md#44-메모리-길이에-비례한다)의 token 하나에 46,080바이트인 cache 식과 weight 표로 셈한 것이다. 그러니 그 측정을 아래 설명의 사례로 읽지 않는다. Shazeer는 token을 하나씩 만드는 incremental inference(7.2장의 decode step을 거듭하는 것)가 sequence 길이 방향으로 병렬화할 수 없고, 큰 key·value tensor를 거듭 읽는 memory bandwidth(메모리 대역폭) 비용 때문에 느리다고 쓴다 [@Shazeer2019]. 그래서 key와 value를 모든 head가 공유하는 multi-query attention(MQA)을 제안했다 [@Shazeer2019]. MQA는 multi-head attention(MHA)과 같되, head들이 key·value 한 벌을 나눠 쓴다 [@Shazeer2019]. key·value tensor가 작아지므로 incremental decoding(디코딩)의 memory bandwidth 요구가 크게 준다 [@Shazeer2019]. 논문의 이론 분석에서 incremental MQA의 메모리 접근과 연산의 비는 $\Theta(1/D + T/(Dh) + 1/B)$로, multi-head의 $T/D$ 항을 $h$배 줄인다 [@Shazeer2019]. 여기서 $T$는 열 길이, $D$는 모델 차원, $h$는 head 수, $B$는 batch 크기이고, 원 논문은 $T$·$D$·$B$를 $n$·$d$·$b$로 쓴다. 논문은 이 비가 1에 가까우면 memory bandwidth가 성능의 큰 병목이 된다고 적는다 [@Shazeer2019]. decode가 메모리 읽기에 묶이는 조건과 serving(서빙)에서의 대응은 13.2장에서 본다.

### 5.2 GQA: 묶음마다 한 벌

Ainslie 등의 GQA는 둘 사이다. query head를 $G$개 묶음으로 나누고, 묶음마다 key head·value head 하나를 공유한다 [@Ainslie2023]. 묶음이 하나인 GQA-1은 MQA이고, 묶음 수가 head 수 $h$인 GQA-$h$는 MHA와 같다(원 논문은 head 수를 $H$로 쓴다) [@Ainslie2023]. 이 책의 기호로 쓰면 query head $h$개가 key·value head $h_{kv}$개를 나눠 쓰고, key·value head 하나를 $h/h_{kv}$개의 query head가 본다. SmolLM2는 $h = 9$, $h_{kv} = 3$이라 query head 3개가 한 묶음이다.

계산은 key·value를 query head 수만큼 늘린 뒤 보통의 attention을 하는 것과 같다. transformers의 `LlamaAttention`은 `num_key_value_groups`를 `num_attention_heads // num_key_value_heads`로 정하고 [@HuggingFace2026m], `repeat_kv`는 `(batch, num_key_value_heads, seqlen, head_dim)`을 `(batch, num_attention_heads, seqlen, head_dim)`으로 늘린다 [@HuggingFace2026m]. 소스는 이것이 `torch.repeat_interleave(x, dim=1, repeats=n_rep)`와 같다고 적는다 [@HuggingFace2026m]. PyTorch 2.11의 `scaled_dot_product_attention`은 `enable_gqa` 인자를 두고, 참조 구현은 이 인자가 참이면 key·value를 head 축으로 `repeat_interleave`한다 [@PyTorch2026p]. 두 방식을 비교한다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(5)
h, h_kv, T, d = 9, 3, 16, 64                                # SmolLM2의 head 수와 head 차원
q = torch.randn(1, h, T, d)
k, v = torch.randn(1, h_kv, T, d), torch.randn(1, h_kv, T, d)   # cache에 드는 것은 이 크기
r = h // h_kv
k9, v9 = k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)   # (1, 9, T, d)
a = F.scaled_dot_product_attention(q, k9, v9, is_causal=True)
b = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
print([torch.equal(k9[0, j], k[0, j // r]) for j in range(h)].count(True))
print(tuple(a.shape), (a - b).abs().max().item())
for n_kv in (9, 3, 1):                                      # MHA, SmolLM2의 GQA, MQA
    print(n_kv, 2 * 30 * n_kv * d * 4, "byte/token")
```

```text
9
(1, 9, 16, 64) 0.0
9 138240 byte/token
3 46080 byte/token
1 15360 byte/token
```

늘린 key의 head $j$는 9개 모두 원래 head $\lfloor j/3 \rfloor$와 같다. query head 0~2가 key·value head 0을, 3~5가 1을, 6~8이 2를 본다. 늘려서 계산한 것과 `enable_gqa=True`의 차이는 0.0이다. PyTorch 2.11 문서는 GQA를 실험 기능으로 적고, CUDA tensor의 Flash attention과 math kernel에서만 동작한다고 쓴다 [@PyTorch2026p]. 이 CPU 실행에서도 경고 없이 돌았고 결과가 같았다. `gqa.py`는 늘리지 않고 query를 `(h_kv, h/h_kv)` 묶음으로 나눠 key·value와 바로 곱하는 셋째 계산도 했다. seed 5~9, $h_{kv}$ = 9·3·1 모두에서 늘린 계산과의 최대 차이가 $4.8 \times 10^{-7}$ 이하였다. key·value를 늘리는 것은 계산을 쓰는 한 방법일 뿐이고, 저장해야 하는 것은 $h_{kv}$개다. transformers는 조건이 맞으면 `enable_gqa=True`로, 아니면 `repeat_kv`로 key·value를 늘려 계산한다(query가 token 하나이면 query를 묶음으로 나누는 길도 있다) [@HuggingFace2026m]. 버전과 실행 환경에 따른 조건은 [코드 폴더 README](../code/part07/07-05-modern-llm-architecture/README.md)의 「transformers의 GQA 경로」 문단에 있다.

### 5.3 무엇을 줄이나

MHA에서 MQA로 가면 key·value head $h$개가 하나가 되어 KV cache 크기와 읽어야 할 데이터가 $h$배 준다 [@Ainslie2023]. GQA는 $h/h_{kv}$배 준다. 위 출력의 마지막 세 줄이 [7.2장 §4.4](07-02-llm-generation.md#44-메모리-길이에-비례한다)의 식 $2 \cdot L \cdot h_{kv} \cdot d_h \cdot b$로 센 SmolLM2의 token 하나당 cache다. 여기서 $b$는 숫자 하나의 바이트 수로, §4의 밑 $b$와 다르다. float32에서 $h_{kv}$ = 9·3·1이면 138,240·46,080·15,360바이트이고, 8,192 token이면 1,132,462,080·377,487,360·125,829,120바이트다. SmolLM2의 3개는 MHA의 3분의 1, MQA의 3배다. 줄어드는 것은 cache와 decode 때 읽는 양이고, query head 수와 attention score 계산량은 그대로다. parameter도 준다. [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 센 대로 $\mathbf{W}_K$·$\mathbf{W}_V$가 `(192, 576)`이라 원래 block보다 layer 하나에 442,368개가 적다.

품질에 대한 주장은 원 논문의 조건 안에서만 읽는다.

- **MQA.** Shazeer의 실험은 WMT14 영어-독일어 encoder-decoder(인코더-디코더, 6 layer, $d_{\text{model}} = 1024$, $d_{\text{ff}} = 4096$, head 8개, $d_k = d_v = 128$, 211M parameter)였고, MQA 모델은 parameter 수를 맞추려고 FFN을 5,440으로 넓혔다 [@Shazeer2019]. dev BLEU·perplexity에서 MQA는 기준보다 조금 나빴지만 head 수나 차원을 줄인 다른 대안보다는 훨씬 가까웠다 [@Shazeer2019]. TPUv2 한 대(8 core), batch 1,024, 길이 128의 incremental greedy inference에서 decoder의 token당 시간은 기준 46µs, MQA 3.8µs였다 [@Shazeer2019]. PaLM은 MQA가 품질과 학습 속도에는 중립적이었고 autoregressive decoding 비용을 크게 줄였다고 적는다 [@Chowdhery2023].
- **GQA.** Ainslie 등은 MQA가 품질 저하와 학습 불안정을 낳을 수 있고, inference용 모델을 따로 학습하는 것이 바람직하지 않을 수 있다고 쓴다 [@Ainslie2023]. 그래서 multi-head checkpoint(체크포인트)의 key·value projection을 묶음 안에서 평균 내 합친 뒤, 원래 pre-training step의 비율 $\alpha$만큼 같은 recipe로 더 학습하는 uptraining을 쓴다 [@Ainslie2023]. 실험은 공개 T5.1.1 checkpoint(Large·XXL)에 $\alpha = 0.05$였고, MQA·GQA는 decoder의 self-attention과 cross-attention에만 걸었다 [@Ainslie2023]. 이 조건에서 uptrain한 GQA-8 XXL은 MHA-XXL에 가까운 품질을 MQA에 가까운 속도로 냈다 [@Ainslie2023]. 저자들은 training from scratch(처음부터 학습)한 GQA와 비교하지 않았고 encoder-decoder 모델에서만 평가했다는 것을 한계로 적는다 [@Ainslie2023].
- **쓰는 모델.** Mistral 7B 저자들은 GQA가 inference를 크게 빠르게 하고 decoding 때 메모리 요구를 줄여 더 큰 batch를 쓸 수 있게 한다고 적는다 [@Jiang2023]. 표 1의 값은 query head 32개, key·value head 8개다 [@Jiang2023].

> **핵심** MQA는 모든 query head가 key·value 한 벌을, GQA는 묶음마다 한 벌을 나눠 쓴다. 계산은 key·value를 늘린 보통의 attention과 같고, cache와 decode 때 읽는 양은 $h_{kv}/h$로 준다. SmolLM2는 $h_{kv} = 3$이라 MHA의 3분의 1이다. 품질 주장은 T5 encoder-decoder를 uptrain한 조건의 보고다.

## 6. mixture of experts

### 6.1 FFN 자리에 expert 여럿

지금까지의 변경은 같은 크기에서 무엇을 바꾸는가였다. MoE는 parameter를 늘리면서 token 하나의 계산은 거의 그대로 두는 방법이다. Shazeer 등의 Sparsely-Gated MoE layer는 feed-forward sub-network인 expert 여럿과, 입력마다 expert의 sparse한 조합을 고르는 학습 가능한 gating network로 이뤄진다 [@Shazeer2017]. 출력은 gate 값으로 expert 출력을 가중합한 것이다 [@Shazeer2017].

$$\mathbf{y} = \sum_{i=1}^{E} G(\mathbf{x})_i \, E_i(\mathbf{x})$$

$E_i$는 $i$번째 expert, $G(\mathbf{x})_i$는 그 gate 값, $E$는 expert 수다. $G(\mathbf{x})_i = 0$인 expert는 계산하지 않아 계산을 아낀다 [@Shazeer2017]. gate는 router의 logit에서 나온다. Switch Transformer에서 router weight $\mathbf{W}_r$가 logit $h(\mathbf{x}) = \mathbf{W}_r \cdot \mathbf{x}$를 만들고, 그 layer의 expert에 대해 softmax로 합이 1이 되게 나눠 gate 값 $p_i(\mathbf{x})$를 얻는다 [@Fedus2022]. Mixtral은 fully connected layer가 낸 logit 가운데 상위 $k$개에만(원 논문은 $K$로 쓴다) softmax를 걸고 나머지는 $-\infty$로 둔다 [@Jiang2024].

$$G(\mathbf{x}) = \mathrm{Softmax}(\mathrm{TopK}(\mathbf{x} \cdot \mathbf{W}_g))$$

Shazeer 등의 Noisy Top-K gating은 softmax 전에 조절 가능한 Gaussian noise(잡음)를 더하고, 상위 $k$개 값만 남겨 나머지를 $-\infty$로 둔다 [@Shazeer2017]. Mixtral은 expert로 SwiGLU를 쓰고 $k = 2$로 두어 token마다 SwiGLU sub-block 둘로 보낸다 [@Jiang2024]. MoE layer는 token마다 따로 적용되고 Transformer block의 FFN sub-block을 대신한다 [@Jiang2024; @Fedus2022].

```mermaid
flowchart TD
  A["위치 하나의 hidden state x (D,)"] --> B["router: logit x · W_g (E,)"]
  B --> C["상위 k개 고르기, 그 logit에만 softmax<br/>gate 값 k개"]
  C --> D["고른 expert k개만 계산<br/>각각 SwiGLU (D → d_ff → D)"]
  A --> D
  C --> E["gate 값으로 가중합 (D,)"]
  D --> E
  E --> F["residual connection으로 입력에 더한다"]
```

그림: MoE layer 하나. FFN 자리에 들어가고 위치마다 따로 돈다. 고르지 않은 $E - k$개 expert는 이 token에서 계산하지 않는다.

attention head와 expert는 둘 다 「여럿을 나란히 둔다」는 점이 같지만 다르다. attention head는 모든 token에서 모두 계산하고 결과를 이어 붙인다. expert는 token마다 일부만 계산하고 gate 값으로 가중합한다.

### 6.2 parameter와 token당 계산

expert 하나가 SwiGLU FFN이고 router가 `(E, D)`라 하자. layer 하나의 parameter와 token 하나가 쓰는 것은 다음과 같다.

| | MoE layer 전체 | token 하나가 쓰는 것 |
|---|---|---|
| parameter | $E \cdot 3Dd_{\text{ff}} + ED$ | $k \cdot 3Dd_{\text{ff}} + ED$ |
| 곱셈(token 하나) | — | $k \cdot 3Dd_{\text{ff}} + ED$ |

전체 parameter는 dense FFN 하나의 약 $E$배이고, token 하나의 곱셈은 약 $k$배에 router의 $ED$를 더한 것이다. Mixtral 논문도 expert 수 $E$를 늘리고 $k$를 고정하면 계산 비용을 거의 그대로 둔 채 parameter를 늘릴 수 있다고 쓴다 [@Jiang2024]. 전체 parameter 수는 $E$와 함께, token 하나를 처리하는 데 쓰는 active parameter 수는 $k$와 함께 자란다 [@Jiang2024]. Switch Transformer 논문은 MoE를 입력마다 다른 parameter를 골라, parameter 수는 엄청나지만 계산 비용은 일정한 sparsely-activated 모델이라 부른다 [@Fedus2022]. `moe.py`의 작은 layer($E = 8$, $k = 2$, $D = 16$, $d_{\text{ff}} = 32$)는 전체 12,416개, token 하나가 쓰는 것은 3,200개이고, 같은 크기의 dense SwiGLU는 1,536개다. token 하나의 곱셈도 router 128번과 expert 둘의 3,072번을 더한 3,200번이다.

Mixtral 논문 표 1의 값은 `dim` 4,096, layer 32개, `head_dim` 128, `hidden_dim` 14,336, query head 32개, key·value head 8개, vocabulary(어휘) 32,000, expert 8개, token마다 2개다 [@Jiang2024]. 이 값으로 `moe.py`가 센 결과는 다음과 같다.

| 부분 | parameter |
|---|---|
| expert 하나 $3 \cdot 4096 \cdot 14336$ | 176,160,768 |
| expert 전체(8개 × 32 layer) | 45,097,156,608 |
| token 하나가 쓰는 expert(2개 × 32 layer) | 11,274,289,152 |
| attention·router·normalization(32 layer) + 마지막 normalization | 1,343,492,096 |
| embedding 한 벌 $32000 \cdot 4096$ | 131,072,000 |

embedding을 한 벌로 세면 전체 46,571,720,704개, token 하나가 쓰는 것 12,748,853,248개다. 입력 embedding과 LM head를 따로 두어 두 벌로 세면 46,702,792,704개와 12,879,925,248개다. 논문 초록은 token 하나가 47B parameter에 접근하지만 inference 때 쓰는 active parameter는 13B라고 적는다 [@Jiang2024]. 이 셈과 어림이 맞지만, 논문은 embedding·attention을 어떻게 셌는지 적지 않으므로 같은 셈이라고 보지 않는다. 전체가 active의 약 3.6~3.7배인 것은 expert 부분만 4배이고 attention·embedding은 모든 token이 함께 쓰기 때문이다.

계산이 $k$에 비례한다고 메모리도 그런 것은 아니다. 다음 token이 어느 expert를 고를지 모르므로, inference에도 모든 expert의 weight가 메모리에 있어야 한다. Mixtral로 세면 token 하나의 계산은 약 12.7B parameter 모델의 것이지만 메모리에는 약 46.6B가 있어야 한다. 크기와 비용의 어림은 14.1장에서 본다.

### 6.3 직접 구현: 두 계산이 같은가

token마다 반복문을 돌면 이해하기는 쉽지만 느리다. 이 장의 구현은 expert마다 맡은 token을 모아 한 번에 계산한다. 그 계산이 모든 expert를 계산하고 고르지 않은 gate를 0으로 둔 정의와 같은지 확인한다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(5)
E, k, D, d_ff, T = 8, 2, 16, 32, 64
Wr = torch.randn(E, D) / D ** 0.5                           # router
Wg, Wu = torch.randn(E, d_ff, D) / D ** 0.5, torch.randn(E, d_ff, D) / D ** 0.5
Wd = torch.randn(E, D, d_ff) / d_ff ** 0.5                  # expert마다 SwiGLU matrix 셋
x = torch.randn(T, D)
top = (x @ Wr.T).topk(k, dim=-1)                            # token마다 상위 k개 expert
w = torch.softmax(top.values, dim=-1)                       # 고른 k개의 logit에만 softmax, (T, k)
y = torch.zeros(T, D)
for e in range(E):                                          # expert마다 맡은 token만 모아 계산
    tok, slot = (top.indices == e).nonzero(as_tuple=True)
    out = (F.silu(x[tok] @ Wg[e].T) * (x[tok] @ Wu[e].T)) @ Wd[e].T
    y.index_add_(0, tok, w[tok, slot, None] * out)
print(torch.bincount(top.indices.flatten(), minlength=E).tolist())
every = (F.silu(x @ Wg.mT) * (x @ Wu.mT)) @ Wd.mT           # 모든 expert를 모든 token에, (E, T, D)
G = torch.zeros(T, E).scatter(1, top.indices, w)            # 고르지 않은 expert의 gate는 0
print(tuple(every.shape), (y - (G.T[:, :, None] * every).sum(0)).abs().max().item())
```

```text
[17, 15, 17, 21, 15, 10, 11, 22]
(8, 64, 16) 3.5762786865234375e-07
```

token 64개가 expert 둘씩 골라 배정이 128개이고, expert마다 10~22개를 맡았다. expert마다 모아 계산한 출력은 모든 expert를 모든 token에 계산해 gate로 가중합한 것과 $3.6 \times 10^{-7}$ 차이로 같다. 뒤쪽 계산은 곱셈을 $E/k = 4$배 쓴다. MoE가 계산을 아끼는 것은 앞쪽처럼 고른 expert만 계산할 때다. `moe.py`는 token마다 반복문으로도 계산해 seed 5~9에서 비교했고, 최대 차이는 $7.2 \times 10^{-7}$ 이하였다. 학습하지 않은 무작위 router에서도 expert별 token 수는 고르지 않았다. seed 6에서는 한 expert가 6개, seed 7에서는 한 expert가 29개를 맡았다.

### 6.4 부하 쏠림과 load balancing loss

학습하면 쏠림이 커질 수 있다. Shazeer 등은 gating network가 늘 같은 몇몇 expert에 큰 weight를 주는 상태로 수렴하는 경향이 있고, 선택된 expert가 더 빨리 학습되어 더 자주 선택되므로 이 불균형이 스스로 강해진다고 쓴다 [@Shazeer2017]. 그래서 batch에서 expert별 gate 값의 합을 구하고, 그 coefficient of variation(standard deviation을 평균으로 나눈 값으로, 합이 모두 같으면 0이다)의 제곱에 계수를 곱한 loss(손실)를 더한다 [@Shazeer2017].

Shazeer 등은 expert별 gate 값의 합을 importance라 부르고, 이 loss를 $\mathcal{L}_{\text{importance}}$로 쓴다 [@Shazeer2017]. 이 loss로 importance가 같아져도, 한 expert는 gate 값이 큰 예제 몇 개를, 다른 expert는 gate 값이 작은 예제 여럿을 받아 expert마다 받는 예제 수가 크게 다를 수 있다 [@Shazeer2017]. 그래서 그들은 expert마다의 load(부하, 받는 예제 수)를 고르게 하는 둘째 loss $\mathcal{L}_{\text{load}}$를 더한다 [@Shazeer2017]. Switch Transformer는 importance 쪽과 load 쪽 loss를 따로 둔 이 설계를 단순하게 바꾼다 [@Fedus2022]. Shazeer 등은 router에 의미 있는 gradient를 주려면 $k > 1$이어야 한다고 추측했지만 [@Fedus2022], Switch Transformer는 token을 expert 하나로만 보내며($k = 1$), 이 단순화가 품질을 지키고 routing 계산을 줄인다고 보인다 [@Fedus2022]. 그 load balancing auxiliary loss(보조 손실)는 다음과 같다 [@Fedus2022].

$$\mathcal{L}_{\text{aux}} = \alpha \cdot E \cdot \sum_{i=1}^{E} f_i \cdot P_i$$

$E$는 expert 수(원 논문의 $N$), $f_i$는 expert $i$로 보낸 token의 비율, $P_i$는 batch에서 expert $i$에 준 router 확률의 평균, $\alpha$는 계수다(§5.3의 uptraining 비율 $\alpha$와 다르다) [@Fedus2022]. 이 loss는 고르게 나뉠 때 가장 작고, $f$는 미분할 수 없지만 $P$는 미분할 수 있으며, $E$를 곱해 expert 수가 바뀌어도 크기가 같게 한다 [@Fedus2022]. 고르게 나뉘면 $f_i = P_i = 1/E$라 $E \cdot \sum_i f_i P_i = 1$이다. Switch Transformer 실험은 $\alpha$를 $10^{-1}$~$10^{-5}$에서 10배씩 훑어 $10^{-2}$로 정했다 [@Fedus2022]. `moe.py`가 무작위 router에서 $\alpha$를 곱하지 않고 $E \cdot \sum_i f_i P_i$를 재면 seed 5~9에서 1.042~1.148이었다. Switch는 $k = 1$의 식이므로 $f_i$는 1위 expert로 셌다. 학습에서는 이 값을 1 쪽으로 끌어내리는 gradient가 router weight로 간다.

한 expert가 한 번에 받을 수 있는 token 수에는 상한을 두기도 한다. Switch Transformer의 expert capacity는 batch의 token 수를 expert 수로 나눈 값에 capacity factor를 곱한 것이다 [@Fedus2022]. capacity factor가 1보다 크면 token이 고르게 나뉘지 않을 때를 위한 여유가 생기지만, 너무 크면 계산과 메모리를 낭비한다 [@Fedus2022]. 넘친 token은 그 layer의 계산을 건너뛰고 residual connection으로 다음 layer에 그대로 간다 [@Fedus2022]. 실험에서 그렇게 버려진 token은 보통 1% 미만이었다 [@Fedus2022]. MoE를 여러 device(장치)에 나눠 학습하는 일은 12.7장에서 본다.

> **핵심** MoE는 FFN 자리에 expert $E$개와 router를 두고, token마다 상위 $k$개 expert만 계산해 gate 값으로 가중합한다. 전체 parameter는 약 $E$배, token 하나의 계산은 약 $k$배에 router가 더해진다. 그래서 계산을 크게 늘리지 않고 parameter를 늘릴 수 있지만, 모든 expert가 메모리에 있어야 하고 token이 몇몇 expert로 쏠리지 않도록 load balancing loss를 더한다.

## 7. 긴 문맥

### 7.1 길이를 막는 셋

긴 입력을 다루기 어려운 까닭은 셋이다.

1. **attention 계산.** score와 가중합의 곱셈은 $2T^2D$번으로 길이의 제곱에 비례하고, float32 score 하나는 $4BhT^2$바이트다([5.5장 §7](../part05-architectures/05-05-attention.md#7-길이에-따른-계산량과-메모리)).
2. **KV cache.** 생성 때 cache는 $2 \cdot L \cdot h_{kv} \cdot d_h \cdot T \cdot B \cdot b$바이트로 길이에 비례해 자란다([7.2장 §4.4](07-02-llm-generation.md#44-메모리-길이에-비례한다)).
3. **학습 때 보지 못한 위치.** learned positional embedding은 표에 없는 위치에서 `IndexError`가 났다([5.6장 §5.3](../part05-architectures/05-06-transformer.md#53-learned-positional-embedding)). RoPE는 어느 위치든 각도를 계산할 수 있지만, Chen 등은 학습 길이 너머로 extrapolation(외삽)하면 attention score가 파국적으로 커져 self-attention을 망칠 수 있다고 말한다 [@Chen2023].

모델에는 한 번에 볼 수 있는 길이가 정해져 있다. LLaMA 입력은 2,048 token보다 짧아야 한다 [@Chen2023]. SmolLM2-135M의 `config.json`은 `max_position_embeddings`를 8,192로 둔다 [@HuggingFace2025]. 이것은 설정 값이고 학습한 문맥 길이를 적은 것은 아니다. SmolLM2 논문은 1.7B 모델을 2k에서 8k token으로 늘린 일을 적지만 135M의 학습 문맥 길이는 적지 않는다 [@Allal2025]. 그래서 이 장은 8,192를 「config 길이」라 부른다.

### 7.2 구조로 다루는 방법들

셋 가운데 무엇을 줄이는지로 나눈다.

| 방법 | 줄이는 것 | 대가와 조건 | 이 장 |
|---|---|---|---|
| sliding window attention | 계산과 cache. 앞 $W$개 token만 본다 | 창 밖 token은 layer를 거쳐 간접으로만 닿는다 | 아래 |
| GQA·MQA | cache와 decode 때 읽는 양($h_{kv}/h$) | 계산량은 그대로. 품질은 출처 조건 안에서 | §5 |
| RoPE scaling | 보지 못한 위치 | 대부분 fine-tuning을 함께 쓴다. 계산·cache는 그대로 | 아래, §7.3 |
| ALiBi | 보지 못한 위치(짧게 학습해 길게 읽기) | 처음부터 그렇게 학습한 모델 | §4.4 |
| SSM | 계산(길이에 선형)과 생성 때 cache. 고정 크기 state만 들고 간다 | attention이 아닌 다른 구조 | [5.9장 §8](../part05-architectures/05-09-other-architectures.md#8-rnntransformerssm-비교) |

**sliding window attention.** [5.5장 §7.4](../part05-architectures/05-05-attention.md#74-t2를-피하는-길)에서 self-attention이 출력 위치 주변만 보도록 제한할 수 있다고 했고, [6.3장 §4](../part06-computer-vision/06-03-vit-swin.md#4-swin-창-안에서만-attention)의 Swin은 이미지를 창으로 나눴다. Longformer의 sliding window attention은 고정 크기 window $w$로 token마다 양쪽 $w/2$개씩을 보고, 계산 복잡도가 $O(n \times w)$다 [@Beltagy2020]. 그래서 attention이 sequence 길이에 선형으로 늘어난다 [@Beltagy2020]. layer $\ell$개를 쌓으면 맨 위 layer의 receptive field(수용 영역)는 $\ell \times w$다 [@Beltagy2020]. decoder인 Mistral 7B에서는 각 token이 앞 layer의 token을 최대 $W$개 보고, attention layer $\ell$개를 지나면 정보가 최대 $\ell \times W$ token 앞으로 간다 [@Jiang2023]. 그래서 window 밖 token도 다음 단어 예측에 영향을 준다 [@Jiang2023]. $W = 4096$이면 마지막 layer의 이론적인 attention 범위는 약 131K token이다 [@Jiang2023]. layer 32개에 $32 \times 4096 = 131{,}072$다.

창이 있으면 cache도 창 크기로 묶인다. Mistral의 rolling buffer cache는 cache 크기를 $W$로 고정하고, 시점 $i$의 key·value를 cache의 $i \bmod W$ 자리에 넣는다 [@Jiang2023]. $i$가 $W$보다 크면 옛 값을 덮어써 cache가 더 자라지 않는다 [@Jiang2023]. 저자들은 32k token sequence에서 이것이 cache 메모리를 8배 줄였고 모델 품질에는 영향이 없었다고 적는다 [@Jiang2023]. $32768 / 4096 = 8$이다. prompt(프롬프트)가 길면 조각으로 나눠 cache를 미리 채우며, 조각 크기로 window 크기를 쓸 수 있다 [@Jiang2023]. 속도로는 sequence 길이 16K, $W = 4096$에서 FlashAttention과 xFormers를 고쳐 보통 attention보다 2배 빨랐다고 적는다 [@Jiang2023].

**RoPE scaling.** 학습한 위치 범위 밖의 각도를 쓰지 않도록 위치나 각도를 줄이는 방법들이다.

- **position interpolation(PI, 위치 보간).** Chen 등은 학습 길이를 넘는 위치로 extrapolation하는 대신, 입력 위치 index를 원래 context window 크기에 맞게 선형으로 줄인다 [@Chen2023]. RoPE 함수 $f$를 $f'(\mathbf{x}, m) = f(\mathbf{x}, mL/L')$로 바꿔 위치 $[0, L')$을 $[0, L)$로 줄인다 [@Chen2023]. $L$은 원래 window, $L'$은 늘린 window다(이 글머리표와 다음 글머리표의 $L$은 layer 수가 아니다). LLaMA 7B~65B의 window를 최대 32,768로 늘리는 데 fine-tuning 1,000 step 이내면 되었다고 보고한다 [@Chen2023]. 더 긴 window로 그냥 fine-tuning하면 10,000 batch 넘게 학습해도 effective context window가 2,048에서 2,560으로만 늘었다고 적는다 [@Chen2023]. PI로 늘린 모델은 원래 2,048 window에서 Proof-pile perplexity가 0.01~0.05 나빠졌는데, 저자들은 원래 범위의 위치가 더 좁은 영역에 몰리기 때문이라 본다 [@Chen2023].
- **NTK-aware interpolation과 YaRN.** Peng 등은 RoPE embedding을 가리지 않고 늘이면 가깝고 비슷한 token을 구별하는 데 필요한 고주파 정보를 잃는다고 말한다 [@Peng2023]. NTK는 neural tangent kernel의 약어로, 저자들은 이 이론으로 낮은 차원 입력의 고주파 정보를 network가 배우기 어렵다고 보인 선행 연구를 근거로 든다 [@Peng2023]. NTK-aware interpolation은 모든 차원을 같은 배율로 늘이지 않고 고주파는 덜, 저주파는 더 늘이며, 가장 단순하게는 밑을 $b' = b \cdot s^{d_h/(d_h-2)}$로 바꾼다 [@Peng2023]. $s$는 늘이는 배율, $d_h$는 head 차원(Peng 등의 $|D|$)이다. Dynamic Scaling은 forward마다 배율을 현재 길이에 맞춰 $s = \max(1, l'/L)$로 바꾸는 inference 방법이다 [@Peng2023]. NTK-aware와 합치면 Dynamic NTK이고, 저자들은 fine-tuning 없이도 pre-trained 모델에서 특히 잘 된다고 적는다 [@Peng2023]. YaRN은 attention softmax 앞 logit에 temperature(온도)를 거는 attention scaling과, 고주파 차원은 늘이지 않고 저주파 차원만 늘이는 NTK-by-parts를 합친 것이다 [@Peng2023]. 저자들은 앞선 방법보다 token은 10배, training step은 2.5배 적게 써서 window를 늘린다고 보고한다 [@Peng2023].

transformers v5.24.1 문서는 RoPE 종류로 default, linear, dynamic, yarn, longrope, llama3 등을 소개하고 [@HuggingFace2026y], 설정은 config의 `rope_parameters` 필드(`rope_type`, `rope_theta`, `factor` 등)로 한다 [@HuggingFace2026y]. config의 옛 이름 `rope_scaling`은 `rope_parameters`로 옮겨진다 [@HuggingFace2026m]. 문서는 대부분의 scaling에서 `factor` $x$가 원래 최대 학습 길이의 $x$배 sequence를 다루게 한다고 적는다 [@HuggingFace2026y]. 이 장의 실험이 쓰는 두 종류의 소스는 다음과 같다.

- **linear.** `inv_freq`를 `factor`로 나눈다 [@HuggingFace2026m]. 소스 주석은 원래 position id를 scale했지만 `inv_freq`와 position id의 곱이라 같다고 적는다 [@HuggingFace2026m]. PI와 같은 일이다.
- **dynamic.** forward 때 position id의 최댓값 + 1이 `inv_freq`를 계산해 둔 길이(`max_seq_len_cached`)를 넘으면 `inv_freq`를 다시 계산하고, 원래 길이보다 짧아지면 원래 값으로 되돌린다 [@HuggingFace2026m]. 다시 계산할 때는 밑을 다음으로 바꾼다 [@HuggingFace2026m].

$$b' = b \cdot \left(\frac{\text{factor} \cdot \text{seq\_len}}{\text{max\_position\_embeddings}} - (\text{factor} - 1)\right)^{d_h/(d_h-2)}$$

$d_h$는 head 차원, `seq_len`은 지금 길이와 `max_position_embeddings` 가운데 큰 값이다 [@HuggingFace2026m]. 괄호 안이 Peng 등의 $s$ 자리지만 $l'/L$과 같은 식은 아니다. 소스 docstring은 linear와 dynamic 식의 출처를 Reddit 사용자 게시물로 적는다 [@HuggingFace2026m]. 이 장의 dynamic은 이 구현의 식을 가리킨다. SmolLM2 설정으로 두 종류의 `inv_freq`를 기본값과 비교한다. weight는 읽지 않는다.

```python
import torch
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
base = LlamaRotaryEmbedding(AutoConfig.from_pretrained(REPO, revision=REV)).inv_freq
for kind in ["linear", "dynamic"]:
    rp = {"rope_type": kind, "factor": 2.0, "rope_theta": 100000.0}
    emb = LlamaRotaryEmbedding(AutoConfig.from_pretrained(REPO, revision=REV, rope_parameters=rp))
    for T in [8192, 16384]:
        emb(torch.zeros(1), torch.arange(T)[None])          # dynamic은 여기서 길이를 보고 다시 계산한다
        ratio = emb.inv_freq / base                         # 차원 쌍마다 기본 θ_i에 대한 비
        print(kind, T, round(ratio[0].item(), 4), round(ratio[-1].item(), 4))
b_new = 100000 * (2 * 16384 / 8192 - 1) ** (64 / 62)       # transformers dynamic 식의 새 밑
print(round(b_new), round((100000 / b_new) ** (62 / 64), 4))
```

```text
linear 8192 0.5 0.5
linear 16384 0.5 0.5
dynamic 8192 1.0 1.0
dynamic 16384 1.0 0.3333
310822 0.3333
```

linear는 길이와 상관없이 모든 차원 쌍의 $\theta_i$가 절반이다. 위치 $m$이 $m/2$인 것처럼 돌므로 16,383은 8,191.5가 되고, 8,191 안의 위치도 모두 절반 각도로 돈다. dynamic은 8,192까지는 기본값 그대로이고, 16,384를 넣으면 괄호 안이 $2 \cdot 2 - 1 = 3$이라 밑이 310,822가 된다. 그러면 첫 쌍(고주파)은 그대로이고, 뒤 쌍으로 갈수록 더 느려져 마지막 쌍(저주파)은 3분의 1이 된다. 마지막 쌍의 각속도는 $b^{-(d_h-2)/d_h}$라 밑을 $3^{d_h/(d_h-2)}$배 하면 정확히 3분의 1이 된다. 고주파는 덜, 저주파는 더 늘인다는 NTK-aware의 생각이 이 숫자로 보인다.

**그 밖에.** FlashAttention은 tiling으로 GPU memory(GPU 메모리) 읽기·쓰기를 줄이는 IO-aware exact attention 알고리즘이다 [@Dao2022]. 같은 attention을 다르게 계산하는 구현이라 모델 구조는 그대로다. [5.5장 §7.4](../part05-architectures/05-05-attention.md#74-t2를-피하는-길)에서 보았고, serving 구현은 13.2장에서 본다. Mamba는 selective SSM으로 만든 attention 없는 구조로 sequence 길이에 선형으로 늘어난다 [@Gu2023]. 비교는 [5.9장 §8](../part05-architectures/05-09-other-architectures.md#8-rnntransformerssm-비교)에 있다. 학습으로 문맥을 늘리는 일은 [8.5장](../part08-pretraining/08-05-continual-pretraining.md#6-긴-문맥으로-늘리는-학습)에서 본다.

**길게 넣을 수 있어도 다 쓰지는 않는다.** Liu 등은 multi-document QA와 key-value retrieval에서, 관련 정보가 입력의 처음이나 끝에 있을 때 성능이 가장 높고 가운데 있으면 크게 떨어지며 긴 문맥 전용 모델도 그렇다고 보고한다 [@Liu2024]. 관련 정보가 가운데 있을 때 GPT-3.5-Turbo의 multi-document QA 성능은 문서 없이 답할 때(56.1%)보다 낮았다 [@Liu2024]. 문맥을 늘린 버전의 모델이 원래 모델과 성능이 같은 경우가 많아, 문맥을 늘린 모델이 입력을 더 잘 쓰는 것은 아니라고도 적는다 [@Liu2024].

### 7.3 실험: SmolLM2에 config 길이의 두 배를 넣기

SmolLM2-135M에 16,384 token을 넣어 위치마다 token당 NLL을 잰다. 값은 정답 token에 모델이 준 확률의 $-\log$, 곧 NLL이고 단위는 nat이다. 그 평균의 exp가 perplexity다([7.4장 §2.1](07-04-language-model-evaluation.md#21-정의-cross-entropy의-exp)). 평가 규칙이 값을 바꾸는 일은 [7.4장 §3](07-04-language-model-evaluation.md#3-perplexity를-비교할-수-있는-조건)에서 본다. 이 절은 평가 규칙이 아니라 config 길이 밖 위치에서 RoPE 구조가 값을 어떻게 바꾸는지를 본다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 글: [7.1장](07-01-tokenization.md)과 같은 고정 원고(커밋 `90c4cfc`의 5부 아홉 장, sha256 대조)다. SmolLM2 tokenizer(토크나이저)로 바꾸면 379,698 token이다(`AutoTokenizer`로 나눈 수, `tokenizer.json` 그대로는 379,641, [7.1장 §6.1](07-01-tokenization.md#61-같은-뜻-다른-token-수)). 16,384 token씩 자르면 구간 0~22가 나오고, 그 가운데 5~9를 쓴다. 책 자신의 기술 문서이므로 평가 대상이 아니라 긴 입력의 재료로만 쓴다.
- 모델: SmolLM2-135M, float32, `attn_implementation="sdpa"`, CPU.
- 조건: (가) 그대로 16,384 token을 한 번 넣는다. (나) dynamic scaling(`factor` 2)으로 한 번. (다) linear scaling(`factor` 2, fine-tuning 없음)으로 한 번. (라) 기준: 8,192 token씩 두 번 넣고 앞 조각의 문맥은 넘기지 않는다. (라)의 둘째 조각 첫 위치는 앞 문맥이 없어 점수에서 뺀다.
- 계산: 마지막 hidden state를 1,024 위치씩 LM head에 넣어 token별 NLL을 모은다. 16,384 × 49,152 float32 logits(약 3.2GB)를 한 번에 만들지 않기 위해서다.

**가설(실행 전에 정함).** H1: 위치 12,288~16,383의 평균 NLL이 (가)가 (라)보다 1 nat 이상 크다(다섯 구간 모두). H2: 같은 위치에서 (나) − (라) ≤ 0.3 nat다(다섯 구간 모두). 두 기준은 본 실행 전의 시험 실행(구간 0 하나)에서 정했다. 함께 재는 것은 M1: 위치 1~8,191에서 (나)와 (가)의 차이, M2: (다)의 위치별 NLL, M3: 1,024 위치 블록별 곡선이다.

**결과.** [`long_context.py`](../code/part07/07-05-modern-llm-architecture/README.md)의 출력이다.

| 구간 | (가) 그대로 | (나) dynamic | (다) linear | (라) 8,192씩 | (가) − (라) | (나) − (라) | M1: 1~8,191의 (나) − (가) |
|---|---|---|---|---|---|---|---|
| 5 | 5.915 | 1.472 | 4.832 | 1.456 | 4.459 | 0.016 | 0.0255 |
| 6 | 6.093 | 1.174 | 4.507 | 1.190 | 4.902 | −0.016 | 0.0260 |
| 7 | 5.490 | 1.265 | 4.104 | 1.351 | 4.139 | −0.086 | 0.0258 |
| 8 | 5.616 | 1.387 | 4.473 | 1.351 | 4.265 | 0.036 | 0.0249 |
| 9 | 5.882 | 1.459 | 4.397 | 1.449 | 4.432 | 0.010 | 0.0348 |

넷째까지의 열은 위치 12,288~16,383의 평균 NLL(nat)이다.

![위치에 따른 token당 NLL, 네 조건](../figures/07-05-nll.svg)

그림: 1,024 위치 블록마다의 평균 NLL을 다섯 구간에서 평균했다. 점선이 config 길이 8,192다.

**판정.** (가) − (라)는 4.139~4.902 nat로 다섯 구간 모두 1을 넘어 H1이 성립했다. (나) − (라)는 −0.086~0.036 nat로 다섯 구간 모두 0.3 이하라 H2도 성립했다. 실행에 쓴 dynamic의 밑은 310,822, (다)의 `inv_freq`는 모든 차원에서 기본값의 0.5000배였다. 깨끗한 새 프로세스로 두 번 돌리자 시간 줄과 최대 메모리 줄(3.95GB, 3.79GB) 말고는 출력이 같았다.

**읽는 법.**

- **(가) 그대로.** 블록 번호는 0부터 센다. 블록 0~7(위치 0~8,191)의 평균 NLL은 1.18~1.83이었다. 8,192를 넘어도 바로 나빠지지는 않았다. 다섯 구간 평균으로 블록 9(위치 9,216~10,239)는 1.38로 (라)보다 오히려 낮았고, 블록 10에서 1.71, 블록 11에서 2.46으로 오르기 시작해 마지막 블록은 8.05였다. 이 모델은 config 길이를 조금 넘는 위치까지는 견디고, 그 너머에서 무너졌다.
- **(라) 기준.** 블록 8(위치 8,192~9,215)이 1.71로 앞뒤보다 높다. 둘째 조각을 새로 시작해 앞 문맥이 짧기 때문이다. 이 기준은 「config 길이 안에서만 읽은 값」이지 같은 문맥을 다 본 값이 아니다.
- **(나) dynamic.** 마지막 4,096 위치에서 (라)와 0.1 nat 안으로 같았다. 대가는 앞쪽에 있다. dynamic은 forward 길이로 밑을 한 번 정하므로, 16,384를 넣으면 위치 0~8,191도 바뀐 각도로 계산한다. 그래서 그 범위의 NLL이 (가)보다 0.025~0.035 nat 컸다(M1).
- **(다) linear.** `inv_freq`가 절반이라 모든 위치가 학습 때와 다른 각도로 돈다. 위치 1~8,191에서도 (가)보다 3.02~3.30 nat 컸고, 블록 평균은 3.24~5.18이었다(M2). fine-tuning 없이 쓰면 이 모델에서는 모든 위치가 망가졌다. PI 논문은 fine-tuning과 함께 쓰는 방법이고, 조건이 달라 그 수치를 이 결과와 나란히 놓지 않는다.

H2는 「이 transformers 구현의 dynamic scaling으로, fine-tuning 없이, 이 모델과 이 글에서」의 결과다. 또 이 실험은 cache 없이 한 번에 forward했다. dynamic scaling을 KV cache와 함께 쓰는 생성은 재지 않았다. Peng 등은 Dynamic Scaling에 KV cache를 쓰면 배율이 바뀔 때 모든 token의 RoPE가 바뀌므로 RoPE를 걸기 전의 key를 cache해야 맞다고 적는다 [@Peng2023]. transformers Llama는 RoPE를 건 key를 cache에 넣는다(§4.3) [@HuggingFace2026m]. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개, float32다. 두 실행에서 구간 하나에 네 조건이 46~58초, 다섯 구간의 합이 4분 21초와 4분 44초 걸렸고 최대 메모리는 3.79~3.95GB였다.

> **핵심** 긴 문맥을 막는 것은 attention의 $T^2$, 길이에 비례하는 KV cache, 학습 때 보지 못한 위치다. sliding window는 앞의 둘을 창 크기로 묶고, GQA는 cache를 줄이고, RoPE scaling은 위치를 학습한 범위로 줄인다. SmolLM2에 16,384 token을 그대로 넣으면 마지막 4,096 위치의 NLL이 4 nat 넘게 커졌고, transformers의 dynamic scaling은 fine-tuning 없이 그 차이를 0.1 nat 안으로 줄였다.

## 8. 설계 비교와 범위

### 8.1 설계 비교표

| 변경 | 바꾸는 것 | 얻는 것(출처의 조건) | 대가 | parameter | token 하나의 계산 | KV cache |
|---|---|---|---|---|---|---|
| bias 제거 | linear·normalization의 bias | 큰 모델의 학습 안정성(PaLM, 수치 없음) | 확인한 것 없음 | layer당 수천 개 적다 | 거의 같다 | 같다 |
| RMSNorm | 평균 빼기와 $\boldsymbol{\beta}$를 뺀다 | 비슷한 품질에 7%~64% 빠름(2019년 GPU) | re-centering invariance가 없다 | normalization마다 $D$개 적다 | 조금 적다 | 같다 |
| SwiGLU | FFN에 gate matrix | 낮은 log-perplexity(T5 base, parameter 맞춤) | 까닭이 설명되지 않았다 | $d_{\text{ff}} = \tfrac{2}{3} \cdot 4D$면 같다 | 같다 | 같다 |
| RoPE | 위치를 query·key 회전으로 | 점수가 위치로는 상대 위치에만 달린다 | 위치 번호를 정확히 이어야 한다 | 위치 표가 없다 | 회전 곱셈만 더 | 회전한 key |
| GQA·MQA | key·value head 수 | decode 빠름, cache 작음(T5 uptraining 조건) | 품질 저하 가능 | $\mathbf{W}_K$·$\mathbf{W}_V$가 $h_{kv}/h$ | attention 곱셈은 같다 | $h_{kv}/h$배 |
| MoE | FFN을 expert $E$개와 router로 | 같은 계산에 더 많은 parameter | 모든 expert의 메모리, 쏠림 | FFN이 약 $E$배 | FFN이 약 $k$배 + router | 같다 |
| sliding window | attention이 보는 범위 | 길이에 선형인 계산, 고정 크기 cache | 창 밖은 간접으로만 | 같다 | 길이와 상관없다 | 창 크기 $W$로 묶인다 |
| RoPE scaling | RoPE 각도 | config 길이 밖 위치 | 길이 안 위치도 바뀐다(dynamic M1, linear) | 같다 | 같다 | 같다 |

### 8.2 논문이 보고한 결과와 그 조건

아래 결과는 데이터·크기·하드웨어가 서로 달라 나란히 비교하지 않는다.

| 결과 | 측정 조건 | 출처 |
|---|---|---|
| RMSNorm이 LayerNorm과 비슷한 성능에 running time 7%~64% 감소 | TITAN X(Pascal) 한 장, TensorFlow·PyTorch·Theano, 세 번 평균 | [@Zhang2019b] |
| C4 log-perplexity: ReLU 1.677, GEGLU 1.633, SwiGLU 1.636 | T5 base, 524,288 step, parameter·계산을 맞춤 | [@Shazeer2020] |
| ALiBi 1.3B가 길이 2048에서 2048로 학습한 sinusoidal 모델과 같은 perplexity, 학습 11% 빠름 | 길이 1024로 학습, 저자들의 LM 실험 | [@Press2022] |
| MQA decoder의 token당 시간 46µs → 3.8µs | TPUv2 8 core, batch 1,024, 길이 128, incremental greedy | [@Shazeer2019] |
| uptrain한 GQA-8 XXL이 MHA-XXL에 가까운 품질, MQA에 가까운 속도 | T5.1.1 XXL, $\alpha = 0.05$, 요약·번역·QA | [@Ainslie2023] |
| 같은 계산 자원에서 pre-training 최대 7배 빠름 | T5-Base·Large 바탕의 Switch Transformer, C4 | [@Fedus2022] |
| Mixtral이 Llama 2 70B와 GPT-3.5를 평가한 모든 benchmark(벤치마크)에서 앞서거나 같다 | 저자들이 고른 benchmark, 자체 평가 | [@Jiang2024] |
| rolling buffer cache가 cache 메모리를 8배 줄이고 품질 영향 없음 | Mistral 7B, sequence 32k, $W = 4096$ | [@Jiang2023] |
| PI로 window를 32,768까지, fine-tuning 1,000 step 이내 | LLaMA 7B~65B, Pile fine-tuning | [@Chen2023] |
| YaRN이 앞선 방법보다 token 10배·step 2.5배 적게 window를 늘림 | LLaMA·Llama 2 fine-tuning | [@Peng2023] |
| 관련 정보가 가운데 있을 때 성능이 크게 떨어짐 | multi-document QA, key-value retrieval, 저자들이 평가한 모델 | [@Liu2024] |

표의 조건 칸 하나를 풀고, 표에 넣지 않은 MoE 결과 하나를 덧붙인다. Mixtral 논문은 결과를 저자들이 고른 benchmark에서 스스로 평가한 것으로 보고한다 [@Jiang2024]. benchmark 수치를 읽는 법은 12.1장에서 본다. Shazeer 등의 2017년 MoE는 long short-term memory(LSTM, 장단기 메모리) layer 사이에 위치마다 MoE를 두었고, MoE parameter는 최대 137B였다 [@Shazeer2017]. 저자들은 conditional computation(입력마다 network의 일부만 계산하는 방식)으로 model capacity(모델 용량, 이 논문은 parameter 수로 잰다)를 1000배 넘게 늘리면서 GPU cluster에서 계산 효율 손실은 작았다고 보고한다 [@Shazeer2017]. 이 장의 Mixtral·Switch 수치와는 구조가 달라 함께 놓지 않는다.

### 8.3 PyTorch로 보인 범위와 출처로만 다룬 범위

| 주제 | PyTorch로 보였다 | 출처로만 다뤘다 |
|---|---|---|
| layer 전체 | SmolLM2 layer 0과 30 layer logits의 손 재현(§1.2) | 각 변경을 하나씩 뺀 학습 비교 |
| RMSNorm·bias | `nn.RMSNorm`·`LlamaRMSNorm`과 같은 식, re-scaling과 이동에 대한 반응(§2.1) | 속도 이득, bias 제거의 안정성 효과 |
| SwiGLU | `LlamaMLP`와 같은 식, $\tfrac{2}{3} \cdot 4D$의 parameter 셈(§3) | 품질 개선과 그 까닭 |
| RoPE | 점수가 위치로는 $m - n$에만 달린다, 두 꼴이 같은 회전, 밑의 파장(§4) | long-term decay, 긴 sequence에서의 성능 |
| GQA | `repeat_interleave`·`enable_gqa`·묶음 계산이 같다, cache 셈(§5) | uptraining, 품질과 속도 |
| MoE | 반복문·expert별 묶음·dense 가중합이 같다, parameter 셈, 무작위 router의 쏠림(§6) | MoE 학습, router 학습의 안정성, capacity와 버려진 token, 분산 |
| 긴 문맥 | linear·dynamic의 `inv_freq`, SmolLM2 16,384 token의 위치별 NLL(§7) | sliding window와 rolling buffer, PI·YaRN의 fine-tuning, 긴 문맥 benchmark |

### 8.4 경량 language model을 설계할 때 물을 것

14.3장에서 작은 language model을 설계할 때 이 장의 변경은 다음 물음이 된다.

- normalization과 bias: 같은 크기에서 RMSNorm과 bias 제거를 따르면 parameter가 조금 줄고, 쓰는 모델들과 같은 구현을 그대로 쓸 수 있다. 품질 차이는 직접 재지 않았다.
- FFN: SwiGLU를 쓰면 $d_{\text{ff}}$를 $\tfrac{2}{3} \cdot 4D$로 두어 parameter와 계산을 원래 FFN에 맞출 수 있다.
- 위치: 쓸 최대 길이가 얼마이고, 그 길이로 학습할 수 있나. RoPE의 밑을 얼마로 둘지, 학습 길이 밖을 dynamic scaling으로 읽을지 fine-tuning으로 늘릴지.
- $h_{kv}$: 생성 길이와 batch에서 KV cache가 메모리의 얼마를 차지하나. $h_{kv}$를 줄이면 cache가 $h_{kv}/h$로 준다.
- MoE: parameter를 늘릴 메모리는 있지만 token 하나의 계산은 늘리고 싶지 않은가. 작은 모델에서는 모든 expert를 메모리에 두는 대가와 쏠림을 다룰 학습 비용을 함께 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| RMSNorm과 LayerNorm | LayerNorm은 평균을 빼고 standard deviation으로 나눈 뒤 $\boldsymbol{\gamma}$·$\boldsymbol{\beta}$를 쓴다. RMSNorm은 평균을 빼지 않고 RMS로만 나눈 뒤 weight 하나를 곱한다. 입력을 옮기면 LayerNorm 출력은 그대로, RMSNorm 출력은 바뀐다 |
| GLU·SwiGLU·SiLU·Swish | GLU는 한 linear 출력을 다른 linear 출력의 sigmoid로 원소마다 조절하는 구조다. SwiGLU는 그 sigmoid 자리에 $\mathrm{Swish}_1$을 쓴 변형이다. $\mathrm{Swish}_\beta(z) = z\,\sigma(\beta z)$이고 $\beta = 1$인 것이 SiLU다. SiLU는 activation function이고 SwiGLU는 FFN 구조다 |
| RoPE와 sinusoidal positional encoding | sinusoidal은 위치 vector를 입력 embedding에 한 번 더한다. RoPE는 layer마다 query·key를 위치만큼 회전하고 value와 입력 embedding에는 걸지 않는다 |
| MHA·GQA·MQA | key·value head가 각각 $h$개, $h_{kv}$개, 1개다. query head 수와 attention 계산량은 셋이 같고, cache와 $\mathbf{W}_K$·$\mathbf{W}_V$가 다르다 |
| MoE의 expert와 attention head | head는 모든 token에서 모두 계산해 이어 붙인다. expert는 token마다 고른 $k$개만 계산해 gate 값으로 가중합한다 |
| 전체 parameter와 active parameter | 전체는 메모리에 두어야 하는 수, active는 token 하나를 처리할 때 쓰는 수다. MoE에서만 크게 다르다 |
| context window와 학습 길이와 config 길이 | context window는 한 번에 조건으로 보는 최대 token 수다. 학습 길이는 학습 때 실제로 넣은 길이이고, config의 `max_position_embeddings`는 설정 값이다. SmolLM2-135M은 config 값만 확인된다 |
| interpolation과 extrapolation | extrapolation은 학습 범위 밖 위치를 그대로 쓰는 것, interpolation은 위치나 각도를 줄여 학습 범위 안으로 넣는 것이다 |
| linear와 dynamic RoPE scaling | linear는 모든 차원 쌍의 각도를 같은 배율로 줄이고 길이와 상관없다. dynamic(transformers)은 길이가 config 값을 넘을 때만 밑을 키워, 고주파는 거의 두고 저주파를 많이 줄인다 |
| FlashAttention과 sliding window attention | FlashAttention은 같은 attention을 메모리를 덜 쓰게 계산하는 구현이고 결과가 같다. sliding window는 보는 범위를 줄이는 구조 변경이라 결과가 달라진다 |

## 정리

- SmolLM2 layer는 원래 block과 다섯 곳이 다르다: bias 없음, RMSNorm, SwiGLU, RoPE, key·value head 3개. 이 다섯을 직접 짜서 layer 0을 다시 계산하면 transformers와 최대 $1.05 \times 10^{-5}$ 차이로 같았다.
- RMSNorm은 평균 빼기와 bias를 버리고 RMS로만 나눈다. re-scaling invariance는 남고 이동에 대한 invariance는 없다. 원 논문은 비슷한 품질에 계산 시간을 줄였다고 보고했다. bias 제거의 까닭으로 출처가 댄 것은 PaLM의 학습 안정성뿐이고 수치가 없다.
- SwiGLU는 SiLU를 지난 gate로 다른 linear 출력을 원소마다 조절하는 FFN이다. $d_{\text{ff}} = \tfrac{2}{3} \cdot 4D$면 parameter와 곱셈이 원래 FFN과 같고, SmolLM2의 1,536이 그 값이다. 품질 개선은 T5 base 조건의 보고이고 까닭은 설명되지 않았다.
- RoPE는 query·key를 위치에 비례하는 각도로 회전해 점수가 위치로는 $m - n$에만 달리게 한다. 원 논문의 이웃 쌍과 transformers의 절반 쌍은 차원 순서만 다른 같은 회전이다. cache에는 회전한 key가 들어간다.
- MQA·GQA는 key·value head를 줄여 KV cache와 decode 때 읽는 양을 $h_{kv}/h$로 줄인다. 계산은 key·value를 늘린 보통의 attention과 같다.
- MoE는 FFN 자리에 expert $E$개와 router를 두고 token마다 $k$개만 계산한다. 전체 parameter는 약 $E$배, token 하나의 계산은 약 $k$배다. Mixtral 표 1로 세면 전체 약 46.6B, active 약 12.7B다. 모든 expert가 메모리에 있어야 하고 쏠림을 막는 load balancing loss를 쓴다.
- 긴 문맥은 attention의 $T^2$, KV cache, 보지 못한 위치가 막는다. SmolLM2에 16,384 token을 그대로 넣으면 마지막 4,096 위치의 NLL이 8,192씩 읽은 기준보다 4.1~4.9 nat 컸다. transformers의 dynamic scaling은 fine-tuning 없이 그 차이를 −0.09~0.04 nat로 줄였고, linear scaling은 fine-tuning 없이 모든 위치를 약 3 nat 나쁘게 했다.

## 확인 문제

1. `D = 576`, $d_{\text{ff}} = 1536$인 SwiGLU FFN(bias 없음)의 parameter 수는? $d_{\text{ff}} = 4D$인 ReLU FFN(bias 없음)과 비교하라.
2. $h = 32$, $h_{kv} = 8$, $d_h = 128$, $L = 32$인 모델의 float16 KV cache는 token 하나에 몇 바이트인가? key·value head가 32개였다면?
3. RoPE에서 query와 key의 위치 차이 $m - n$이 같으면 위치가 달라도 점수가 같은 까닭은 무엇인가?
4. expert가 모두 같은 크기인 $E = 8$, $k = 2$ MoE layer에서 expert parameter의 전체와 active의 비는? 모델 전체의 비가 이보다 작아지는 까닭은?
5. 학습 길이 8,192인 RoPE 모델을 linear scaling(`factor` 2)으로 16,384까지 읽으면, 학습 길이 안의 위치(예: 위치 1,000)에는 무슨 일이 생기나?

<details>
<summary>답</summary>

1. matrix 셋이 `(1536, 576)` 둘과 `(576, 1536)` 하나라 다음과 같다.

    $$3 \cdot 576 \cdot 1536 = 2{,}654{,}208$$

    ReLU FFN은 matrix 둘에 $d_{\text{ff}} = 2304$라 $2 \cdot 576 \cdot 2304 = 2{,}654{,}208$로 같다. $1536 = \tfrac{2}{3} \cdot 4 \cdot 576$이기 때문이다.
2. 숫자 하나가 2바이트이므로 다음과 같다.

    $$2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = 131{,}072\ \text{바이트}$$

    key·value head가 32개면 $2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 = 524{,}288$바이트로 4배다. 이 값들은 Mistral 7B 표 1의 크기다.
3. 위치 $m$의 query는 각 차원 쌍에서 $m\theta_i$만큼, 위치 $n$의 key는 $n\theta_i$만큼 회전한다. 두 vector의 dot product는 두 회전의 차이, 곧 $(n - m)\theta_i$만큼의 회전 하나만 남긴다. 회전 matrix는 orthogonal이라 $\mathbf{R}_m^\top\mathbf{R}_n = \mathbf{R}_{n-m}$이기 때문이다. §4.1에서 $(3, 0)$·$(10, 7)$·$(100, 97)$은 점수가 $-2.6811$로 같았고, $(5000, 4997)$의 $-2.6814$는 float32 반올림 차이다.
4. 전체는 expert 8개, active는 2개라 4배다. 모델 전체에는 attention·embedding·normalization처럼 모든 token이 쓰는 parameter가 있어 분자와 분모에 같은 양이 더해지므로 비가 4보다 작다. Mixtral 표 1로 센 값은 약 3.6~3.7배였다.
5. linear scaling은 모든 차원 쌍의 $\theta_i$를 절반으로 줄이므로 위치 1,000이 위치 500처럼 회전한다. 학습 길이 안의 위치도 학습 때와 다른 각도가 된다. 같은 상대 위치의 점수가 학습 때의 절반 위치 차이의 점수가 되는 셈이다. config 길이가 8,192인 SmolLM2(학습 길이는 확인되지 않았다)에서 fine-tuning 없이 linear scaling을 쓰자 위치 1~8,191의 NLL도 3.02~3.30 nat 커졌다. PI 논문은 이 방법을 fine-tuning과 함께 쓴다.

</details>

## 더 읽을거리

- [@Zhang2019b] §4. RMSNorm의 정의와 invariance 분석, §6의 속도 측정 조건.
- [@Shazeer2020] GLU 변형들을 T5 FFN에 넣고 parameter를 맞춰 비교한 짧은 논문. $d_{\text{ff}}$를 3분의 2로 줄이는 셈이 §2에 있다.
- [@Su2021] §3. RoPE의 유도, 회전 matrix, 원소별 계산 꼴.
- [@Ainslie2023] GQA의 정의와 multi-head checkpoint를 uptrain하는 방법, 그 한계.
- [@Fedus2022] §2. top-1 routing, expert capacity, load balancing loss.
- [@Jiang2024] §2. Mixtral의 gate와 전체·active parameter.
- [@Jiang2023] §2. sliding window attention과 rolling buffer cache.
- [@Chen2023] PI와 그 fine-tuning 결과.
- [@Peng2023] §3. NTK-aware, Dynamic Scaling, YaRN을 한 틀에서 비교한다.
