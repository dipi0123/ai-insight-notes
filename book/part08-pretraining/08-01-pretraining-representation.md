# 8.1 pre-training과 representation learning

> **수준** L3 · **선수** [3.3 학습 신호: supervised·unsupervised·self-supervised·reinforcement learning](../part03-ml-basics/03-03-learning-signals.md), [5.6 Transformer block](../part05-architectures/05-06-transformer.md) · **이 장의 질문** 왜 먼저 큰 데이터로 넓게 배우나? 층마다 어떤 표현이 쌓이기에 사전학습한 모델을 다른 과제로 옮겨 쓸 수 있나?

## 한눈에

- pre-training(사전학습)은 학습 방법의 이름이 아니라 두 단계 학습에서 앞 단계의 이름이다. 큰 데이터로 weight(가중치)를 먼저 배우고, 그 weight에서 출발해 새 task(과제)를 배운다. 앞 단계의 신호로는 사람이 붙인 label(라벨), 사용자가 단 hashtag 같은 weak supervision(약한 지도), 데이터에서 정답을 만드는 self-supervised learning(자기지도 학습)이 모두 쓰인다.
- 큰 데이터로 넓게 배우는 까닭은 둘이다. self-supervised 신호에는 사람의 labeling(라벨링)이 들지 않으므로 데이터 크기가 사람 시간에 묶이지 않는다. 또 여러 분야의 글로 학습한 language model(언어 모델)은 task별 학습 없이도 질의응답·번역 같은 task를 풀기 시작했다 [@Radford2019].
- representation(표현)은 layer(층)의 출력 vector(벡터)다. 표현이 좋은지는 표현을 고정한 채 linear layer(완전 연결 층) 하나만 학습하는 linear probe로 새 task를 풀 수 있는지로 잰다. 값은 가장 흔한 class(클래스)만 답하는 majority와 embedding(임베딩)만 쓴 layer 0, 두 baseline(기준선)과 함께 읽는다.
- SmolLM2-135M에서 앞 위치의 token(토큰)은 pre-trained weight의 layer 3 출력에서 0.941로 선형으로 읽혔다. layer 0은 0.378, majority는 0.085~0.099였다. 같은 구조를 무작위로 초기화한 모델은 깊어질수록 majority 쪽으로 내려가 layer 30에서 0.076이었다. 다음 token은 pre-trained weight에서 깊을수록 늘어 layer 30에서 0.588이었다(seed(시드) 5개 평균, CPU).
- token 순서를 섞은 글을 알아보는 task에서 pre-trained 표현은 label 쌍 16개로 layer 3~30 모두 0.959 이상이었고, 무작위 초기화 표현은 400쌍으로도 0.594 이하였다(seed 5개의 최솟값·최댓값, CPU). pre-training은 embedding·모든 block·마지막 root mean square layer normalization(RMSNorm)·language modeling head(LM head)를 바꾸고, linear probe는 그 전부를 고정한 채 새 linear layer 하나만 바꾼다.

## 1. pre-training: 두 단계 학습의 앞 단계

### 1.1 먼저 배우고 옮겨 쓴다

[1.4장 §2.2](../part01-big-picture/01-04-training-methods-map.md#22-단계-모델-개발의-어디에서-하나)에서 학습 방법 이름의 한 축은 단계였고, pre-training은 그 맨 앞 단계였다. 이 장은 그 단계가 무엇을 남기는지 본다.

GPT는 두 단계로 학습한다. 먼저 label 없는 데이터에 language modeling objective(목적 함수)를 걸어 network의 초기 parameter(파라미터)를 배우고, 다음에 그 parameter를 목표 task의 supervised objective로 맞춘다 [@Radford2018]. BERT의 틀도 두 단계다. pre-training에서는 label 없는 데이터로 학습하고, fine-tuning(파인튜닝)에서는 pre-trained parameter로 초기화한 뒤 새 task의 label 데이터로 모든 parameter를 고친다 [@Devlin2019]. task마다 따로 fine-tune한 모델을 두지만 모두 같은 pre-trained parameter에서 시작한다 [@Devlin2019]. 출력 layer를 빼면 두 단계의 구조가 같다 [@Devlin2019].

두 단계 사이에 넘어가는 것은 weight다. [2.6장 §4](../part02-math-and-tools/02-06-dev-environment.md#4-hugging-face-hub-모델과-dataset)에서 본 Hub의 model repository(모델 저장소)에는 weight 파일, 구조를 정하는 config, tokenizer(토크나이저) 파일이 함께 있다. 이 묶음이 pre-trained model(사전학습 모델)이다. config만 있으면 같은 구조를 만들 수 있다. pre-training이 남긴 것은 weight 값이다. 다음 코드는 SmolLM2-135M을 두 번 만든다. 한 번은 Hub의 weight를 불러오고, 한 번은 같은 config로 만들기만 한다.

```python
import math
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
cfg = AutoConfig.from_pretrained(REPO, revision=REV)
pre = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
torch.manual_seed(5)
rand = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)       # 같은 config, weight는 불러오지 않는다
ids = tok("The cat sat on the mat because it was tired.", return_tensors="pt")["input_ids"]
for name, m in (("사전학습", pre), ("무작위", rand)):
    with torch.no_grad():
        logits = m(ids).logits                                            # (1, T, V)
    loss = F.cross_entropy(logits[0, :-1], ids[0, 1:]).item()             # 다음 token loss, 위치 평균(nat)
    n, std = sum(p.numel() for p in m.parameters()), m.get_input_embeddings().weight.std().item()
    print(f"{name}: parameter {n:,}, embedding 표준편차 {std:.4f}, loss {loss:.4f}")
print(f"token {ids.shape[1]}개, log V = {math.log(cfg.vocab_size):.4f}")
```

```text
사전학습: parameter 134,515,008, embedding 표준편차 0.1347, loss 3.7734
무작위: parameter 134,515,008, embedding 표준편차 0.0417, loss 10.9662
token 11개, log V = 10.8027
```

이 장의 코드 블록은 모두 §4.2의 실행 조건에서 새 프로세스로 두 번 돌려 출력이 같았다. 두 모델의 parameter는 134,515,008개로 같다. [5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)에서 센 SmolLM2-135M의 parameter 수다. `from_config`는 weight를 불러오지 않고 config만 반영한다 [@HuggingFace2026m]. 그래서 둘째 모델의 linear·embedding weight는 transformers의 기본 초기화대로 평균 0, standard deviation(표준편차)이 `initializer_range`인 normal distribution(정규 분포)에서 뽑은 값이고, RMSNorm의 weight는 1이다 [@HuggingFace2026m]. SmolLM2 config의 `initializer_range`는 1/24이고 [@HuggingFace2025], 무작위 모델의 embedding standard deviation 0.0417이 그 값이다. 같은 문장의 다음 token loss(손실)는 pre-trained weight가 3.7734 nat, 무작위 weight가 10.9662 nat였다. 무작위 모델의 값은 vocabulary(어휘) 49,152개에 확률을 고르게 나눈 모델의 loss인 $\log V = 10.8027$에 가깝다. 구조는 같고 weight만 다른 이 두 모델을 이 장 끝까지 비교한다.

### 1.2 세 가지 신호

pre-training의 신호는 하나로 정해져 있지 않다. 신호의 정의와 예는 3.3장에 있다. 아래 표는 3.3장에 없는 칸만 채운다. 정답을 누가 만드는지, 규모를 키우는 데 무엇이 드는지, 그 신호로 만든 대표 pre-trained model이다.

| 신호 | 정답을 누가 만드나 | 규모를 키우는 데 드는 것 | 대표 pre-trained model |
|---|---|---|---|
| [supervised learning(지도 학습)](../part03-ml-basics/03-03-learning-signals.md#22-대표-dataset-imagenet) | 사람이 이미지마다 확인해 붙인다. ILSVRC는 보수를 받는 작업자에게 일을 맡기는 Amazon Mechanical Turk로 붙였다 [@Russakovsky2015] | 사람의 labeling 시간. ImageNet보다 몇 자릿수 큰 데이터는 모으고 labeling하기 어렵다 [@Mahajan2018] | ImageNet-1k classification(분류)으로 학습한 convolutional neural network(CNN, 합성곱 신경망). 2018년 무렵 시각 모델의 사실상 표준 pre-training이었다 [@Mahajan2018]. ImageNet-21k(class 21k, 이미지 14M)로 학습한 ViT [@Dosovitskiy2021] |
| [weak supervision(약한 지도)](../part03-ml-basics/03-03-learning-signals.md#62-이미지에-붙은-글과-hashtag) | 사용자가 사진에 단 hashtag. 따로 labeling하지 않는다 [@Mahajan2018] | labeling 비용 없이 데이터가 크다. 대신 hashtag에 noise(잡음)가 많거나 이미지 distribution(분포)이 치우칠 수 있다 [@Mahajan2018]. 35억 장 학습에 graphics processing unit(GPU, 그래픽 처리 장치) 336개로 약 22일 [@Mahajan2018] | Instagram hashtag를 예측하게 학습한 ResNeXt-101 [@Mahajan2018]. 음성에서는 인터넷에서 자막이 붙은 음성 68만 시간으로 학습한 Whisper [@Radford2023] ([1.5장 §4.3](../part01-big-picture/01-05-landmark-models.md#43-whisper-인터넷-자막으로-배운-음성-인식)). 구조는 11.7장에서 본다 |
| [self-supervised learning](../part03-ml-basics/03-03-learning-signals.md#4-self-supervised-learning-데이터에서-정답을-만든다) | 데이터 자신. 다음 token이나 가린 token이 정답이다 | 데이터를 모으고 거르는 일과 계산. BERT_BASE·BERT_LARGE는 tensor processing unit(TPU, 텐서 처리 장치) chip 16개·64개로 각각 4일 [@Devlin2019], SmolLM2-135M은 2T token을 H100 64개로 [@Allal2025; @HuggingFace2025] | GPT-2 [@Radford2019], BERT [@Devlin2019], SmolLM2-135M [@Allal2025] |

세 행의 차이는 「규모를 키우는 데 드는 것」 칸에 있다. Bommasani 등은 ImageNet처럼 label을 붙인 데이터로 pre-training해 옮겨 쓰는 일이 2021년 기준 적어도 10년 동안 흔한 관행이었지만, labeling 비용이 pre-training으로 얻는 이득에 현실적인 한계를 둔다고 쓴다 [@Bommasani2021]. hashtag는 그 비용을 없애는 대신 noise를 받아들인다. self-supervised 신호에서는 사람이 정답을 만들지 않으므로 남는 비용이 데이터를 모으고 거르는 일과 계산이다. 거르는 일에도 사람이 들 수 있다. GPT-2를 만든 Radford 등은 웹 전체를 사람이 거르는 것은 너무 비싸서, Reddit에서 karma 3 이상을 받은 외부 링크처럼 사람이 이미 고른 쪽만 긁었다 [@Radford2019].

> **표준과 관례** pre-training은 단계의 이름이고 신호나 방법의 이름이 아니다. 신호가 supervised든 self-supervised든, 뒤에 다른 task로 옮길 weight를 먼저 배우는 단계면 pre-training이라 부른다. Bommasani 등은 모델을 다른 task로 먼저 학습한 뒤 fine-tuning으로 관심 있는 task에 맞추는 pre-training이 deep learning(딥러닝)에서 transfer learning(전이 학습)의 사실상 표준 방법이라고 쓴다 [@Bommasani2021]. 그래서 「ImageNet pre-training」은 supervised learning이고, 「self-supervised pre-training」은 신호와 단계를 함께 밝힌 이름이다.

## 2. 왜 큰 데이터로 넓게 배우나

### 2.1 label이 데이터 크기를 묶지 않는다

[3.3장 §4.3](../part03-ml-basics/03-03-learning-signals.md#43-왜-pre-training의-신호가-되나)에서 본 대로 다음 token을 맞히는 task는 글의 모든 위치가 정답이다. 글 하나에서 정답이 몇 개 나오는지는 [8.2장 §2](08-02-language-pretraining.md#2-next-token-prediction)에서 센다. 여기서 중요한 것은 그 정답을 만드는 데 사람이 들지 않는다는 점이다. label 없는 큰 글 corpus(말뭉치)는 풍부하지만 특정 task를 배울 label 데이터는 드물다는 것이 GPT pre-training의 출발점이었다 [@Radford2018].

supervised pre-training에서 데이터를 열 배로 늘리려면 labeling도 열 배로 해야 한다. ImageNet보다 몇 자릿수 큰 데이터로 하는 pre-training이 거의 연구되지 않은 까닭도 그런 데이터를 모으고 labeling하기 어렵기 때문이었다 [@Mahajan2018]. self-supervised 신호에서는 데이터를 늘리면 정답도 함께 는다. 그래서 데이터 크기는 사람 시간이 아니라 모을 수 있는 데이터와 계산에 묶인다(§1.2의 표).

데이터가 크면 구조가 미리 갖지 않은 가정을 데이터에서 배워 메우기도 한다. ViT는 CNN보다 이미지 특유의 inductive bias가 훨씬 적은 구조다([6.3장 §3.1](../part06-computer-vision/06-03-vit-swin.md#31-inductive-bias가-적다)) [@Dosovitskiy2021]. ViT가 큰 데이터로 pre-training했을 때 CNN을 앞선다는 측정은 [6.3장 §2.2](../part06-computer-vision/06-03-vit-swin.md#22-큰-데이터로-pre-training하면-앞선다)의 표에 있다.

### 2.2 넓게: task를 정하지 않고 배운다

데이터가 넓어야 하는 까닭은 GPT-2 논문이 보였다. Radford 등은 이전 language model이 뉴스·Wikipedia·소설처럼 한 분야의 글로 주로 학습했다고 보고, 여러 분야와 맥락에서 task가 자연스럽게 시연된 글을 모으려고 되도록 크고 다양한 데이터를 만들었다 [@Radford2019]. 수행할 task를 미리 가정하지 않으려 한 것이다 [@Radford2019]. 그렇게 만든 WebText는 문서 800만 개 남짓, 40GB였다 [@Radford2019]. task가 시연된 글의 예로, 저자들은 WebText 곳곳에서 영어 글 안에 프랑스어 문장과 그 번역이 함께 적힌 대목을 찾아 보인다 [@Radford2019].

그 데이터로 학습한 language model은 따로 정답을 주지 않아도 질의응답·번역·독해·요약 같은 task를 배우기 시작했다고 저자들은 보고한다 [@Radford2019]. 평가는 zero-shot으로 했다. parameter나 구조를 전혀 바꾸지 않고 language model이 task를 수행하게 한 것이다 [@Radford2019]. CoQA는 문서 하나와 그 문서를 두고 묻고 답한 대화를 묶은 것으로, 앞 대화에 기대는 질문에도 답해야 한다 [@Radford2019]. 문서와 질문을 조건으로 주면 CoQA에서 F1 score(F1 점수) 55에 이르러, 그 dataset(데이터셋)의 학습 예 127,000여 개를 쓰지 않고도 baseline 4개 가운데 3개와 같거나 앞섰다 [@Radford2019].

조건이 있다. 모델 크기는 parameter 117M부터 1542M까지 넷이었다 [@Radford2019]. 저자들은 language model의 capacity(용량)가 zero-shot 전이의 성공에 결정적이고, capacity를 늘리면 task 전반에서 성능이 log-linear하게 오른다고 쓴다 [@Radford2019]. 성능이 capacity의 log에 대해 linear하다는 뜻이라, capacity를 같은 배수로 늘릴 때마다 성능이 비슷한 폭씩 오른다. 요약 같은 task에서는 성능이 아직 초보적이었고, 질의응답과 번역에서도 capacity가 클 때에야 단순한 baseline을 넘기 시작했다 [@Radford2019]. 저자들의 결론은 충분히 다양한 글 corpus의 likelihood(가능도)를 최대로 하도록 학습한 capacity가 큰 모델이 따로 정답 없이 놀랄 만큼 많은 task를 수행하는 법을 배우기 시작한다는 것이다 [@Radford2019]. 「크게」와 「넓게」가 함께 조건이다. 규모와 성능의 관계는 12.5장에서 본다.

넓게 배운 모델 몇 개가 여러 task의 출발점이 되기도 한다. Bommasani 등에 따르면 2021년 기준 최고 성능의 natural language processing(NLP, 자연어 처리) 모델은 거의 모두 BERT·RoBERTa·BART·T5 같은 몇 개 모델에서 맞춰 만들어졌다 [@Bommasani2021]. 저자들은 그 모델 하나를 고치면 여럿이 곧바로 이득을 볼 수 있지만, 모두가 그 모델의 같은 문제적 편견을 물려받을 수도 있다고 쓴다 [@Bommasani2021]. 여러 reasoning 문제가 비슷한 잠재 구조를 가져서 모델이 task 사이에 heuristic을 나눠 쓸 수 있다는 것은 저자들이 믿는다고 밝힌 주장이고 측정한 결과는 아니다 [@Bommasani2021].

### 2.3 넓어도 덮지 못하는 입력

[1.3장 §2.2](../part01-big-picture/01-03-model-lifecycle.md#22-데이터-수집-서비스에서-만날-입력을-닮게)에서 데이터는 서비스에서 만날 입력을 닮아야 했다. pre-training도 같다. Erhan 등은 unsupervised pre-training이 더 잘 generalization(일반화)하는 쪽으로 학습을 이끈다고 보고, 결과가 pre-training을 regularization(규제)으로 보는 설명을 뒷받침한다고 썼다 [@Erhan2010]. 이 실험은 Deep Belief Network와 stacked denoising autoencoder(잡음 제거 오토인코더)로 했다 [@Erhan2010]. 저자들은 그 효과가 입력의 distribution $P(\mathbf{x})$를 배우는 것이 $P(y \mid \mathbf{x})$를 배우는 데 도움이 되는 만큼으로 제한된다고 주장한다 [@Erhan2010]. 여기서 한 걸음 더 가면, 새 task의 입력이 pre-training 데이터와 동떨어질 때 앞 단계가 배운 것이 덜 쓸모 있으리라고 짐작할 수 있다. 이미지에서 두 task가 멀수록 옮긴 feature(특징)의 성능이 더 떨어진다는 측정은 [6.4장 §3.2](../part06-computer-vision/06-04-backbone-neck-head.md#32-feature는-얼마나-옮겨지나)에 있다.

이 장의 실험에도 이 조건이 걸린다. SmolLM2 모델은 주로 영어를 이해하고 생성하는데 [@HuggingFace2025], §4와 §5에서 넣는 글은 이 책 1~7부의 한국어 기술 문서다. 「먼저 배우면 새 task에 label이 덜 든다」는 주장은 §5에서 직접 잰다.

## 3. representation을 재는 법

### 3.1 representation은 layer의 출력이다

[1.1장 §3.2](../part01-big-picture/01-01-ai-ml-dl.md#32-deep-learning은-feature를-layer마다-쌓아-배운다)에서 deep learning은 feature를 layer마다 쌓아 배웠다. feature를 사람이 고르지 않고 이렇게 데이터에서 배우게 하는 일을 representation learning(표현 학습)이라 한다. pre-training은 그 학습을 큰 데이터로 먼저 해 두는 단계다. [5.4장 §4.5](../part05-architectures/05-04-embeddings-tokens.md#45-input-embedding과-hidden-state)에서는 문맥을 보지 않는 입력 embedding과 문맥을 반영한 hidden state(은닉 상태)를 갈랐다. 이 장에서 representation은 layer 하나의 출력, 곧 위치마다 하나씩인 vector를 가리킨다. SmolLM2에서는 `(B, T, D)` tensor(텐서)이고 $D = 576$이다.

transformers는 `output_hidden_states=True`면 embedding 출력 하나와 layer마다 출력 하나를 tuple로 돌려준다 [@HuggingFace2026w]. SmolLM2는 layer가 30개라서 31개다 [@HuggingFace2025]. 두 끝은 따로 확인한다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ids = tok("The cat sat on the mat", return_tensors="pt")["input_ids"]   # (1, 6)
with torch.no_grad():
    out = model(ids, output_hidden_states=True)
    hs = out.hidden_states                                     # layer 0~30의 출력
    emb = model.model.embed_tokens(ids)                        # 입력 embedding의 행
    last = model.model(ids).last_hidden_state                  # 마지막 norm을 지난 값
    logits = model.lm_head(hs[30])
print(len(hs), [tuple(h.shape) for h in (hs[0], hs[15], hs[30])])
print((hs[0] - emb).abs().max().item(), (hs[30] - last).abs().max().item(),
      (logits - out.logits).abs().max().item())
```

```text
31 [(1, 6, 576), (1, 6, 576), (1, 6, 576)]
0.0 0.0 0.0
```

- `hidden_states[0]`은 첫 layer의 입력, 곧 `embed_tokens`의 출력이다 [@HuggingFace2026m]. 둘째 줄의 첫 값 0.0이 그것을 확인한다. SmolLM2 구조에서 위치 정보인 rotary position embedding(RoPE, 회전 위치 임베딩)은 attention 안의 query(쿼리)와 key(키)에만 걸리므로([7.5장 §4.1](../part07-language-models/07-05-modern-llm-architecture.md#41-위치가-상대-위치로만-점수에-들어가게)) [@HuggingFace2026m], 이 vector에는 위치도 문맥도 없다. token마다 정해진 embedding matrix(행렬)의 행이다.
- `hidden_states[30]`은 마지막 layer의 출력 그대로가 아니라 마지막 RMSNorm을 거친 `last_hidden_state`다. transformers 5.24.1은 language model의 `hidden_states[-1]`을 이 값으로 덮어쓴다 [@HuggingFace2026m]. 둘째 값 0.0이 그것이다. LM head는 이 값에 걸려 logits(로짓)를 낸다 [@HuggingFace2026m]. 셋째 값 0.0은 `lm_head(hs[30])`이 모델이 낸 logits와 같다는 뜻이다.

그래서 이 장의 「layer $l$」은 $l = 0$이면 embedding, $1 \le l \le 29$이면 $l$번째 block의 출력, $l = 30$이면 마지막 RMSNorm을 지난 LM head의 입력이다.

### 3.2 좋은 표현: 단순한 head로 풀리나

모델 전체로 보면 forward는 입력에 없던 정보를 더하지 않는다. 뒤 layer가 가진 정보는 앞 layer보다 많을 수 없다 [@Alain2016]. 그런데도 모델이 학습한 task의 label은 뒤 layer일수록 linear classifier(분류기)로 읽기 쉬워지므로, Alain·Bengio는 neural network(신경망)가 정보를 늘리는 것이 아니라 계산에 쓸모 있는 표현을 뽑아낸다고 정리한다 [@Alain2016]. 그래서 「정보가 들어 있나」보다 「표현을 고정한 채 단순한 head로 새 task를 풀 수 있나」가 실용 기준이 된다. Transformer에서는 하나를 더 본다. 위치 하나의 vector는 attention으로 다른 위치의 정보를 받으므로, 위치 하나만 떼어 보면 뒤 layer에 정보가 늘 수 있다. §4의 앞 token 측정이 그 경우다.

가장 단순한 head는 linear layer, 곧 [4.2장](../part04-deep-learning/04-02-neurons-mlp.md)의 fully connected layer 하나다. 표현 $\mathbf{h}$를 고정하고 class $K$개의 점수를 다음처럼 낸다.

$$\mathbf{z} = \mathbf{W}\mathbf{h} + \mathbf{b}$$

$\mathbf{h}$는 길이 $D$인 한 위치의 표현, $\mathbf{W}$는 `(K, D)` weight matrix, $\mathbf{b}$는 길이 $K$인 bias(편향), $\mathbf{z}$는 class별 logit이다. softmax(소프트맥스)와 cross-entropy(교차 엔트로피)로 $\mathbf{W}$와 $\mathbf{b}$만 학습하고, 표현을 만든 모델은 건드리지 않는다. 이것이 linear probe다. [3.9장 §2.5](../part03-ml-basics/03-09-classical-ml.md#25-class가-여럿이면)의 class가 여럿인 logistic regression(로지스틱 회귀)을 고정한 표현 위에 거는 것과 같다. Alain·Bengio는 모델과 완전히 따로 학습하는 이런 linear classifier를 「probe」라 부르고, layer마다 feature가 classification에 얼마나 알맞은지 쟀다 [@Alain2016]. probe는 모델 학습에 영향을 주지 않고 그 layer의 feature가 선형으로 얼마나 나뉘는지만 잰다 [@Alain2016]. softmax cross-entropy로 linear classifier를 학습하는 것은 loss가 convex function(볼록 함수)인 문제라 local minimum(지역 최솟값) 문제도 피한다 [@Alain2016].

학습하는 parameter가 아예 없는 probe도 있다. [3.9장 §6](../part03-ml-basics/03-09-classical-ml.md#6-거리로-고르는-모델-k-nearest-neighbors)의 k-nearest neighbors(k-NN, k-최근접 이웃)는 학습 예제를 저장해 두고 가장 가까운 $k$개의 다수결로 답한다. 표현 위에 k-NN을 두면 표현 공간의 거리만으로 task가 풀리는지를 본다. Wu 등은 nearest neighbor classifier가 feature 사이 거리에 직접 기대므로 표현의 질을 더 잘 반영할 수 있다고 쓴다 [@Wu2018b]. 그들의 classifier는 평가 예제와 cosine similarity(코사인 유사도)가 가장 큰 학습 예제 200개를 고르고, 이웃마다 $\exp(s/\tau)$만큼의 표를 주어 class를 정한다 [@Wu2018b]. $s$는 그 이웃과의 cosine similarity이고, $\tau$는 similarity를 나누는 temperature(온도)로 0.07이다 [@Wu2018b].

두 probe는 다른 것을 잰다. 다음 코드는 4차원 무작위 점을 고정한 표현으로 치고, 두 task를 linear probe와 k-NN으로 푼다.

```python
import torch
import torch.nn.functional as F

def linear_probe(Xtr, ytr, Xte, yte, steps=300):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6                   # 학습 쪽 통계로만 표준화한다
    head = torch.nn.Linear(Xtr.shape[1], 2)                   # 학습하는 것은 이 layer 하나
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(head((Xtr - mu) / sd), ytr).backward()
        opt.step()
    return (head((Xte - mu) / sd).argmax(1) == yte).float().mean().item()

torch.manual_seed(5)
X = torch.randn(2000, 4)                                      # 고정된 표현이라고 치자. 앞 1000개가 학습 쪽
for name, y in (("x0 > 0", (X[:, 0] > 0).long()), ("x0·x1 > 0", (X[:, 0] * X[:, 1] > 0).long())):
    major = (y[1000:] == y[:1000].mode().values).float().mean().item()       # 학습 쪽 최빈 class만 답한다
    near = torch.cdist(X[1000:], X[:1000]).topk(15, largest=False).indices   # 가까운 학습 예제 15개
    knn = ((y[:1000][near].float().mean(1) > 0.5).long() == y[1000:]).float().mean().item()
    print(f"{name}: majority {major:.3f}, linear {linear_probe(X[:1000], y[:1000], X[1000:], y[1000:]):.3f}, kNN {knn:.3f}")
```

```text
x0 > 0: majority 0.501, linear 0.998, kNN 0.963
x0·x1 > 0: majority 0.476, linear 0.476, kNN 0.898
```

첫 task는 첫 좌표의 부호라 linear layer 하나로 0.998을 맞혔다. 둘째 task는 두 좌표의 부호가 같은지를 묻는다. 4차원 공간의 어떤 hyperplane(초평면)으로도 두 class가 나뉘지 않으므로 linear probe는 majority와 같은 0.476에 멈췄다. 정보는 표현 안에 그대로 있고, 가까운 점의 label을 보는 k-NN은 0.898로 풀었다. linear probe가 baseline에 머문다는 것은 「선형으로 읽히지 않는다」는 뜻이지 「정보가 없다」는 뜻이 아니다. Kolesnikov 등도 linear model(선형 모델)로 표현을 평가하려면 필요한 정보가 선형으로 나뉘어야 하지만, 그것이 쓸모 있는 표현의 필요조건은 아니라고 쓴다 [@Kolesnikov2019].

그러면 왜 더 강한 probe를 쓰지 않나. probe가 강할수록 표현이 아니라 probe가 task를 배울 수 있다. 표현이 정보를 잃지 않은 encoding이라면, 표현력이 충분한 probe는 학습 데이터만 넉넉하면 그 위에서 어떤 task든 배울 수 있다 [@Hewitt2019]. Hewitt·Liang은 ELMo 표현 위에서 단어의 part-of-speech(품사)를 맞히는 task를 재고, 같은 단어에 늘 같은 무작위 출력을 붙여 probe가 외워야만 풀 수 있게 만든 task와 비교했다 [@Hewitt2019]. ELMo 첫 layer에 기본 hyperparameter(하이퍼파라미터)로 잰 값에서 linear probe는 part-of-speech task 97.2, 외우는 task 71.2로 차이가 26.0이었고, hidden layer(은닉층)가 하나인 multilayer perceptron(MLP, 다층 퍼셉트론) probe는 part-of-speech task 97.3이었지만 차이가 4.50이었다 [@Hewitt2019]. MLP probe가 외우는 task에서도 92.8을 맞혔다는 뜻이다(97.3 − 4.50). probe가 표현의 성질과 상관없이 외워서 답할 수 있을수록, 원래 task를 맞힌 값은 표현의 성질을 덜 보여 준다 [@Hewitt2019]. 그래서 Hewitt·Liang은 원래 task는 잘 맞히고 외우는 task는 못 맞혀 두 값의 차이가 큰 probe를 좋은 probe로 본다 [@Hewitt2019]. Kolesnikov 등은 시각 표현을 MLP로 평가해도 linear 평가보다 조금만 나아지고 설정들의 순위는 거의 같았다며, linear model이 평가에 알맞다고 결론짓는다 [@Kolesnikov2019].

### 3.3 baseline 둘

probe 값 하나만으로는 높다 낮다를 말할 수 없다. 이 장은 baseline 둘을 함께 둔다.

- **majority.** probe 학습 쪽에서 가장 흔한 class를 평가 쪽 모든 예제에 답한 accuracy(정확도)다. 표현이 아무것도 주지 않을 때의 값이다.
- **layer 0.** embedding만 쓴 표현이다. block을 하나도 지나지 않고 token마다 정해진 vector에서 읽히는 몫이다.

probing 논문들도 probe가 무엇을 재는지 불확실하다는 것을 인정하고 무작위 표현의 baseline과 함께 accuracy를 읽는다 [@Hewitt2019]. 이 장에서는 §1.1의 무작위 초기화 모델이 그런 무작위 표현이다. 다만 같은 구조에 weight만 다른 비교 조건이라 baseline 둘과 따로 둔다. probe 값은 언제나 두 baseline에서 얼마나 오르는지로 읽는다.

> **표준과 관례** probe로 표현을 재는 규칙은 논문마다 다르다. Alain·Bengio는 feature가 너무 많으면 무작위로 고른 같은 부분 집합만 쓰거나 이미지 feature를 channel(채널)마다 pooling(풀링)해 줄였다 [@Alain2016]. Mahajan 등은 L2 regularization을 건 logistic regression을 stochastic gradient descent(SGD, 확률적 경사 하강법)로 [@Mahajan2018], Kolesnikov 등은 마지막 logits 바로 앞 표현에 logistic regression을 [@Kolesnikov2019], Wu 등은 weighted k-NN을 쓴다 [@Wu2018b]. Kolesnikov 등은 SGD로 학습하는 linear 평가가 learning rate(학습률) schedule에 민감하고 수렴에 epoch이 많이 들 수 있다고 쓴다 [@Kolesnikov2019]. 그래서 다른 규칙으로 잰 probe 수치는 바로 비교하지 않는다. 이 장은 학습 쪽 평균·standard deviation으로 standardization(표준화)한 뒤 Adam으로 full batch(배치) 300 step을 학습하고, 열 하나를 vector 하나로 줄일 때는 위치 평균을 쓴다.

> **주의** probe가 맞힌다는 것은 그 정보가 표현에서 선형으로 읽힌다는 뜻이다. 모델이 자기 task를 할 때 그 정보를 쓴다는 뜻은 아니다. Ravichander 등은 모델이 학습 task에 필요하지 않은 언어 성질도 표현에 담을 수 있음을 보이고, probe가 찾은 정보가 실제로 쓰이는지 묻는다 [@Ravichander2021]. 그들이 본 natural language inference(자연어 추론) 모델에서는 그런 성질을 담는 데 학습 task 자체보다 pre-trained word embedding(단어 임베딩)이 큰 몫을 했다 [@Ravichander2021]. 통제한 합성 task에서는 언어 성질을 task와 상관없는 무작위 noise로 데이터에 퍼뜨려도, probe가 모델 표현에서 그 성질을 찍기보다 꽤 높게 맞혔다 [@Ravichander2021]. 저자들은 이 결과로 probing 결과의 절대적인 해석에 의문을 던진다 [@Ravichander2021]. 높은 accuracy가 표현의 성질인지 probe가 task를 배운 것인지도 따로 물어야 한다 [@Hewitt2019]. 이 장은 「선형으로 읽힌다」까지만 쓴다. probing이 알려 주는 것과 알려 주지 못하는 것은 15.3장에서 본다.

## 4. layer마다 쌓이는 것

### 4.1 앞서 잰 것들

이미지 모델에서 앞 layer의 feature는 여러 task에 두루 쓰이고 뒤로 갈수록 원래 task에 맞춰진다는 측정은 [6.4장 §3.2](../part06-computer-vision/06-04-backbone-neck-head.md#32-feature는-얼마나-옮겨지나)에서 보았다 [@Yosinski2014]. layer 2~5가 각각 무엇에 반응하는지 시각화한 결과는 [5.1장 §7.3](../part05-architectures/05-01-cnn.md#73-첫-layer-filter)에 있다 [@Zeiler2014]. probe로는 Alain·Bengio가 Inception v3와 ResNet-50에서 ImageNet class를 대상으로 feature가 선형으로 나뉘는 정도가 depth(깊이)를 따라 단조롭게 커지는 것을 보았다 [@Alain2016].

글을 다루는 모델에서도 layer마다 다른 것이 읽혔다. Peters 등은 ELMo의 양방향 language model에서 아래쪽 long short-term memory(LSTM, 장단기 메모리) state는 part-of-speech 같은 문법의 측면을, 위쪽 state는 문맥에 따라 달라지는 단어 뜻을 담는다고 보였다 [@Peters2018]. part-of-speech를 맞히는 linear classifier는 첫 layer에서 맨 위 layer보다 accuracy가 높았다 [@Peters2018]. 저자들은 layer마다 다른 종류의 정보를 나타내므로 모든 layer를 쓰는 것이 중요하다고 결론짓는다 [@Peters2018]. Tenney 등은 24-layer BERT-large에서 part-of-speech처럼 기본적인 문법 정보는 network 앞쪽에서, coreference(상호참조)처럼 높은 수준의 의미 정보는 위 layer에서 나타난다고 보고했다 [@Tenney2019]. 이 측정은 linear probe가 아닌 edge probing이라는 다른 probe로 했다 [@Tenney2019]. GPT 논문은 pre-training에서 옮겨 오는 layer 수를 바꿔 보았다 [@Radford2018]. embedding만 옮겨도 성능이 올랐다 [@Radford2018]. transformer layer를 하나씩 더 옮길 때마다 성능이 더 올라, 문장 쌍의 관계를 맞히는 natural language inference task인 MultiNLI에서는 모두 옮기면 최대 9% 이득이었다 [@Radford2018].

이 측정들은 모델·probe·데이터가 달라 아래 실험의 수치와 나란히 놓지 않는다.

### 4.2 실험: SmolLM2의 layer별 token probe

이 절의 실험을 E1이라 부른다. SmolLM2는 decoder-only 구조다([5.7장 §3.2](../part05-architectures/05-07-encoder-decoder.md#32-실물-decoder-only-smollm2)). 위치 $t$의 vector는 위치 $t$까지의 token만 보고 만든다. 이 vector에서 세 가지를 읽어 본다. 현재 token은 그 위치의 입력이다. 이전 token은 attention이 위치 $t - 1$에서 옮겨 와야 들어온다. 다음 token은 입력에 없고, pre-training objective가 맞히려는 값이다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 글: 이 책 1~7부 57장의 원고(커밋 `3e429bd`, sha256 대조)다. 부마다 장들을 SmolLM2 tokenizer로 바꿔 이어 붙이고, 겹치지 않는 128-token 조각으로 잘라 부마다 200개, 모두 1,400개를 고른다. 조각마다 위치 1~126 가운데 서로 다른 8개를 고른다. 책 자신의 원고이므로 평가 대상이 아니라 probe 입력의 재료로만 쓴다.
- 모델: SmolLM2-135M pre-trained weight와, 같은 config를 `torch.manual_seed(seed)` 뒤 `from_config`로 만든 무작위 초기화. 두 모델에 같은 조각을 넣는다. float32, attention 구현 `sdpa`, CPU.
- 표현: `hidden_states`의 layer 0, 3, 6, …, 30(11곳)에서 고른 위치의 vector.
- 대상: 현재·이전·다음 token. 대상마다 고른 위치 전체에서 가장 잦은 token 30개를 class로 하고, 대상이 그 30개에 드는 위치만 쓴다.
- 나누기: 대상마다 무작위 절반이 probe 학습, 나머지가 평가다. 두 모델에 같은 나누기를 쓴다.
- probe: linear(576 → 30). 학습 쪽 평균·standard deviation으로 standardization하고 Adam(learning rate $10^{-2}$, weight decay(가중치 감쇠) $10^{-3}$)으로 full batch 300 step을 학습한다. Adam의 `weight_decay`는 L2 penalty다 [@PyTorch2026f].
- seed: 5~9. 조각·위치 고르기, 무작위 초기화, 나누기가 seed마다 바뀐다.
- baseline: majority, layer 0.

**가설(실행 전에 정함).** 다섯 seed에서 모두 성립해야 성립으로 본다. 문턱은 본 실행 전 seed 0·1의 시험 실행에서 정했다.

- H1. 이전 token: pre-trained layer 3이 0.85 이상이고, layer 3~30이 모두 layer 0보다 0.25 이상 높다.
- H2. 이전 token: 무작위 초기화 layer 9~30이 모두 0.20 이하이고, 같은 layer의 pre-trained 값보다 0.5 이상 낮다.
- H3. 다음 token: pre-trained layer 30이 layer 0보다 0.15 이상 높다.

가설 없이 재는 것은 M1: 두 모델의 현재 token 곡선, M2: 무작위 초기화의 seed 사이 폭이다.

**결과.** [`probe_tokens.py`](../code/part08/08-01-pretraining-representation/README.md)의 출력에서 다섯 seed의 평균이다. 대상마다 쓴 위치는 6,532~6,736개였고 절반씩 나눴다. majority는 seed·대상에 따라 0.083~0.099였다.

| layer | 이전, pre-trained | 이전, 무작위 | 다음, pre-trained | 다음, 무작위 | 현재, pre-trained | 현재, 무작위 |
|---|---|---|---|---|---|---|
| 0 | 0.378 | 0.376 | 0.375 | 0.370 | 1.000 | 1.000 |
| 3 | 0.941 | 0.189 | 0.520 | 0.150 | 1.000 | 0.877 |
| 6 | 0.913 | 0.139 | 0.537 | 0.119 | 1.000 | 0.758 |
| 9 | 0.893 | 0.118 | 0.544 | 0.104 | 1.000 | 0.657 |
| 12 | 0.896 | 0.104 | 0.547 | 0.091 | 0.999 | 0.586 |
| 15 | 0.871 | 0.100 | 0.553 | 0.089 | 0.997 | 0.525 |
| 18 | 0.915 | 0.094 | 0.554 | 0.087 | 0.997 | 0.478 |
| 21 | 0.838 | 0.088 | 0.577 | 0.079 | 0.996 | 0.439 |
| 24 | 0.816 | 0.082 | 0.582 | 0.073 | 0.995 | 0.399 |
| 27 | 0.777 | 0.080 | 0.586 | 0.074 | 0.978 | 0.372 |
| 30 | 0.737 | 0.076 | 0.588 | 0.073 | 0.958 | 0.336 |

![layer별 이전 token·다음 token linear probe accuracy](../figures/08-01-probe-layers.svg)

그림: ① 이전 token, ② 다음 token의 layer별 linear probe accuracy다. 선은 다섯 seed의 평균, 세로 막대는 seed 사이의 최솟값~최댓값, 점선은 majority baseline의 평균이다.

**판정.** pre-trained layer 3의 이전 token은 다섯 seed에서 최소 0.934였고, layer 3~30과 layer 0의 차이는 최소 0.330이었다. H1이 성립했다. 무작위 초기화 layer 9~30의 이전 token은 최대 0.127, 같은 layer의 pre-trained 값과의 차이는 최소 0.652였다. H2도 성립했다. 다음 token의 layer 30 − layer 0은 seed마다 0.201~0.224라 H3도 성립했다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개, float32, attention 구현 `sdpa`다. 새 프로세스로 두 번 돌려 시간 줄을 빼면 출력이 같았고, 다섯 seed 전체가 두 실행에서 7분 2초와 12분 39초 걸렸다. 최대 메모리는 2.94~3.14GB였다.

**읽는 법.**

- **layer 0.** 이전 token이 0.378, 다음 token이 0.375로 majority보다 훨씬 높고, 무작위 초기화도 0.376, 0.370으로 거의 같다. layer 0의 vector에는 현재 token밖에 없다. probe는 현재 token을 보고 그 앞이나 뒤에 흔히 오는 token을 짐작한 것이다. 이 몫은 token끼리 함께 나오는 경향에서 오고, token마다 다른 vector이기만 하면 무작위 embedding으로도 읽힌다. 그래서 layer 0을 baseline으로 두고 그 위로 얼마나 오르는지를 본다.
- **이전 token.** pre-trained weight에서는 layer 3에서 0.941로 뛰고, 그 뒤로는 천천히 내려가 layer 30에서 0.737이었다. feed-forward network(FFN)와 RMSNorm은 위치마다 따로 계산하므로([5.6장 §2.2](../part05-architectures/05-06-transformer.md#22-위치마다-같은-weight)·[§5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)) 앞 위치의 token을 이 위치로 가져올 수 있는 것은 attention뿐이다. 처음 세 block의 attention이 그 일을 하도록 학습되었다. 무작위 초기화는 layer 3에서 이미 0.189로 layer 0보다 낮고, 깊을수록 내려가 layer 18부터는 이전 token의 majority 범위(0.085~0.099) 안이나 그 아래였다. 같은 구조라도 앞 위치를 골라 가져오는 것은 학습한 weight가 한 일이다.
- **다음 token.** pre-trained weight에서 깊을수록 늘어 layer 3에서 0.520, layer 30에서 0.588이었다. pre-training objective는 위치마다 다음 token을 맞히는 것이고, LM head는 layer 30의 vector만 읽는다(§3.1). objective가 마지막 표현을 다음 token 쪽으로 맞춘다는 것과 어긋나지 않는 결과다. 무작위 초기화는 layer 12부터 다음 token의 majority 범위(0.085~0.097) 안으로 내려왔고, layer 21부터는 그 아래였다. layer 30에서 0.073이었다. Alain·Bengio는 feature가 너무 많아 probe가 feature에 overfitting(과적합)하는 상황을 피해야 한다고 쓴다 [@Alain2016]. 정보가 거의 없는 feature 576개에 맞춘 probe도 학습 쪽의 우연한 패턴을 외울 수 있다. 그러면 평가 쪽에서는 최빈 class만 답하는 것보다 못할 수도 있다.
- **현재 token(M1).** pre-trained weight는 layer 24까지 0.995 이상을 지키고 layer 27·30에서 0.978·0.958로 조금 내려갔다. 무작위 초기화는 layer 3에서 0.877, layer 30에서 0.336으로 계속 떨어졌다. 무작위 block을 지날수록 현재 token이 선형으로 덜 읽힌다는 측정이다. 왜 그런지는 이 실험이 가리지 않는다.
- **seed 사이 폭(M2).** 같은 layer에서 다섯 seed의 최댓값 − 최솟값은 무작위 초기화의 현재 token이 최대 0.106으로 가장 컸고, 나머지 곡선은 모두 0.04 아래였다. 조각·나누기·초기화가 seed마다 함께 바뀐 폭이다.

> **핵심** representation은 layer의 출력 vector이고, 그 좋음은 표현을 고정한 채 단순한 head로 읽히는 정도로 잰다. SmolLM2 pre-trained weight에서 이전 token은 처음 세 block을 지나며 평균 0.378에서 0.941로 올랐고, 다음 token은 깊을수록 늘었다. 같은 구조의 무작위 weight는 깊을수록 majority 쪽으로 내려갔다.

## 5. 옮겨 쓰기

### 5.1 같은 weight에 새 head를 단다

pre-trained model을 다른 task로 옮길 때 보통 바뀌는 곳은 출력 쪽 끝이다. 마지막 block까지의 출력은 task와 상관없이 `(B, T, D)`이고, head의 weight만 `(K, D)`처럼 task의 class 수 $K$로 모양이 정해지기 때문이다([6.4장 §3.1](../part06-computer-vision/06-04-backbone-neck-head.md#31-head는-shape만-약속한다)). SmolLM2의 LM head는 vocabulary 49,152개를 class로 두는 `(49152, 576)`이다. GPT는 마지막 block의 출력에 새 linear 출력 layer $\mathbf{W}_y$를 붙이고, fine-tuning에서 더하는 parameter는 $\mathbf{W}_y$와 구분 token의 embedding뿐이었다 [@Radford2018]. ViT는 pre-training의 예측 head를 떼고 0으로 초기화한 $D \times K$ layer를 붙인다 [@Dosovitskiy2021]. hashtag로 학습한 모델은 hashtag용 classification layer를 떼고, 새 task의 class마다 출력 하나인 무작위 초기화 classification layer로 바꾼다 [@Mahajan2018].

새 head 아래의 weight를 어디까지 다시 학습하는지는 정도의 문제다. Mahajan 등은 pre-trained model을 판정하는 두 protocol을 적는다. 그들이 full network finetuning이라 부르는 protocol은 pre-training을 정교한 weight 초기화로 보고 새 task에서 다시 학습한 성능으로 판정하고, feature transfer는 network parameter를 바꾸지 않고 그 feature가 새 task에 얼마나 쓸모 있는지로 판정한다 [@Mahajan2018]. 두 방법은 다시 학습하는 weight의 비율이 전부에서 0까지인 범위의 양 끝이다 [@Mahajan2018]. hashtag로 배운 feature에 linear classifier만 올려 ImageNet-1k top-1 83.6%를 냈고, fine-tuning하면 84.2%였다 [@Mahajan2018]. ResNeXt-101 32×16d를 Instagram 이미지 35억 장과 hashtag 17k개로 학습한 결과다 [@Mahajan2018].

BERT 논문은 같은 비교를 글에서 했다. CoNLL-2003 named entity recognition(NER, 개체명 인식)에서 BERT를 fine-tune하지 않고 위 네 hidden layer의 token 표현을 이어 붙인 feature가 dev set(검증 세트) F1 96.1로, 전체 fine-tuning(BERT_BASE 96.4)보다 0.3 낮았다 [@Devlin2019]. embedding만 쓰면 91.0, 마지막 hidden layer만 쓰면 94.9였다 [@Devlin2019]. 이 feature 위에는 linear layer가 아니라 무작위 초기화한 2-layer 양방향 LSTM과 classification layer를 올렸다 [@Devlin2019]. 저자들은 고정 feature의 이점으로, 비싼 표현을 한 번 미리 계산해 두고 그 위에서 싼 모델로 여러 실험을 할 수 있다는 점을 든다 [@Devlin2019].

어느 layer를 고정하고 learning rate를 얼마로 할지는 9.1장에서 다룬다. 작은 CNN backbone(백본)을 고정하고 새 head만 학습한 측정은 [6.4장 §3.4](../part06-computer-vision/06-04-backbone-neck-head.md#34-측정-고정한-backbone-위의-새-head)에 있다. 이 절은 범위의 한쪽 끝, 모든 weight를 고정하고 linear layer 하나만 학습하는 경우로 label이 몇 개 필요한지를 잰다.

### 5.2 실험: 순서를 섞은 글을 적은 label로 알아보기

이 절의 실험을 E2라 부른다. task는 64-token 조각이 원래 순서인지, token 순서를 무작위로 섞은 것인지 맞히는 것이다. 순서 정보가 있어야 풀린다. 표현은 layer마다 모든 위치의 vector를 평균한 vector 하나다. 그래서 layer 0은 구조상 이 task를 풀 수 없다. embedding은 token마다 정해진 행이고 위치 정보가 없으며(§3.1), 같은 token들의 평균은 순서와 상관없다. 짧은 문장 하나로 확인한다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
ids = tok("The cat sat on the mat because it was tired.", return_tensors="pt")["input_ids"]
torch.manual_seed(5)
shuf = ids[:, torch.randperm(ids.shape[1])]                    # 같은 token, 다른 순서
with torch.no_grad():
    a = model(ids, output_hidden_states=True).hidden_states
    b = model(shuf, output_hidden_states=True).hidden_states
print(repr(tok.decode(shuf[0])))
for l in (0, 3, 30):
    gap = (a[l].mean(1) - b[l].mean(1)).abs().max().item()     # 위치 평균의 최대 차이
    print(f"layer {l:2d}: 위치 평균의 최대 차이 {gap:.2e}")
```

```text
' tired matThe was. sat on because it cat the'
layer  0: 위치 평균의 최대 차이 0.00e+00
layer  3: 위치 평균의 최대 차이 3.26e+00
layer 30: 위치 평균의 최대 차이 1.14e+01
```

layer 0의 위치 평균은 원래 문장과 섞은 문장에서 정확히 같았고, layer 3과 layer 30에서는 달랐다. [5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)의 mask(마스크)도 위치 정보도 없는 block은 순서를 바꾸면 출력도 같은 순서로 바뀔 뿐이라 위치 평균이 그대로였다. SmolLM2의 block은 다르다. causal mask 때문에 위치마다 앞의 token만 보고([5.7장 §1.3](../part05-architectures/05-07-encoder-decoder.md#13-각-위치가-보는-곳을-정하는-mask)), RoPE가 query와 key에 위치를 넣는다. 그래서 block을 지난 vector의 평균은 순서에 따라 달라진다. 이것은 표현에 순서 정보가 들어갈 수 있다는 것이지, 그 정보가 몇 개의 label로 선형으로 읽힌다는 것은 아니다. 그것을 잰다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 글: 같은 57장을 한 줄로 이어 SmolLM2 tokenizer로 바꾸고 겹치지 않는 64-token 조각 35,263개로 자른 뒤, seed마다 800개를 고른다. 조각마다 token 순서를 섞은 조각을 만든다. 원래 조각과 섞은 조각이 한 쌍이다. 쌍 0~399가 probe 학습 풀이고, 쌍 400~799의 원래 조각 400개와 섞은 조각 400개가 평가다.
- 표현: 모든 layer hidden state의 위치 평균, layer 0, 3, …, 30.
- probe: linear(576 → 2), E1과 같은 standardization·optimizer(옵티마이저)·step. 학습 쌍은 풀의 앞에서부터 4·16·64·400개다. 쌍마다 두 조각을 넣으므로 학습 예제는 그 두 배다.
- 모델: E1과 같은 두 모델. 무작위 초기화는 seed마다 새로 만든다. seed 5~9, CPU.

**가설(실행 전에 정함).** 다섯 seed에서 모두 성립해야 성립으로 본다. 문턱은 본 실행 전 seed 0·1의 시험 실행에서 정했다.

- H4. pre-trained layer 3~27은 쌍 16개에서 0.95 이상이다.
- H5. 무작위 초기화는 쌍 400개에서도 모든 layer가 0.65 이하다. 예제마다 맞으면 1, 틀리면 0으로 보면 accuracy가 0.5일 때 variance(분산)는 $0.5 \times 0.5 = 0.25$다. 평가 예제 800개에서 accuracy 0.5의 standard error(표준 오차)는 $\sqrt{0.25/800} \approx 0.018$이라 여유를 넉넉히 두었다.
- C. layer 0은 두 모델 모두 0.50이다. 원래 조각과 섞은 조각의 layer 0 위치 평균이 같은지(최대 차이 $10^{-5}$ 이하)를 코드가 단언한다.

**결과.** [`probe_shuffle.py`](../code/part08/08-01-pretraining-representation/README.md)의 출력이다. 가설의 방향에 맞춰 pre-trained 쪽은 다섯 seed의 최솟값, 무작위 초기화는 최댓값을 적었다.

| layer | pre-trained 쌍 4개 | 쌍 16개 | 쌍 64개 | 쌍 400개 | 무작위 쌍 400개 |
|---|---|---|---|---|---|
| 0 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| 3 | 0.779 | 0.959 | 0.985 | 0.991 | 0.594 |
| 6 | 0.836 | 0.978 | 0.988 | 0.995 | 0.570 |
| 9 | 0.881 | 0.981 | 0.996 | 0.998 | 0.560 |
| 12 | 0.971 | 0.985 | 0.995 | 0.999 | 0.565 |
| 15 | 0.962 | 0.994 | 0.999 | 0.999 | 0.559 |
| 18 | 0.950 | 0.990 | 1.000 | 0.999 | 0.565 |
| 21 | 0.985 | 0.988 | 0.999 | 1.000 | 0.572 |
| 24 | 0.974 | 0.976 | 0.991 | 0.998 | 0.584 |
| 27 | 0.970 | 0.974 | 0.983 | 0.999 | 0.581 |
| 30 | 0.934 | 0.971 | 0.981 | 0.995 | 0.567 |

무작위 초기화의 최댓값은 쌍 4개에서 0.535, 16개에서 0.553, 64개에서 0.556이었다.

**판정.** pre-trained layer 3~27은 쌍 16개에서 최소 0.959라 H4가 성립했다. 무작위 초기화는 쌍 400개에서 최대 0.594라 H5도 성립했다. layer 0은 두 모델, 모든 seed, 모든 쌍 수에서 0.500이었고 원래 조각과 섞은 조각의 위치 평균 차이는 최대 $2.98 \times 10^{-8}$이었다(C 성립). 실행 조건은 E1과 같다. 새 프로세스로 두 번 돌려 시간 줄을 빼면 출력이 같았고, 다섯 seed 전체가 3분 59초와 5분 44초 걸렸다. 최대 메모리는 1.62~1.76GB였다.

**읽는 법.**

- **적은 label.** pre-trained 표현은 쌍 4개, 곧 예제 8개만으로 layer 12~27에서 0.950 이상이었다. 쌍 16개면 layer 3~30 모두 0.959 이상이었다. 같은 구조, 같은 probe에 쌍 400개를 준 무작위 초기화 표현은 0.594를 넘지 못했다. 다른 것은 weight 값뿐이다.
- **layer 3의 쌍 4개.** 0.779로 가장 낮았고, 쌍 16개에서는 0.959로 올랐다. 예제 8개로는 깊은 layer에서 더 잘 맞혔다는 측정이다. 까닭은 이 실험이 가리지 않는다.
- **layer 0.** 0.500은 표현이 원래 조각과 섞은 조각에서 같으니 probe가 둘에 같은 답을 낸 결과다. 이 통제가 0.5에서 벗어났다면 실험의 다른 곳에서 순서가 새어 들어간 것이다.

label이 적을 때의 이득은 논문에서도 보고되었다. ULMFiT는 Wikipedia 글 28,595개, 1억 300만 단어로 pre-train한 language model에서 출발한다 [@Howard2018]. 여기서 보는 두 task는 영화 리뷰의 긍정·부정을 가르는 sentiment analysis(감성 분석) dataset IMDb와 뉴스의 주제를 가르는 AG news(AG)다 [@Howard2018]. Howard·Ruder는 label 예 100개만 쓰고 그 예로 language model도 더 학습한 경우가 IMDb와 AG에서 각각 10배·20배 데이터로 training from scratch(처음부터 학습)한 성능에 맞먹었고, label 없는 예까지 쓰면 AG 50배·IMDb 100배에 맞먹었다고 보고한다 [@Howard2018]. probe가 아니라 language model까지 더 학습한 결과이고 지표도 검증 error rate(오류율)라 위 표와 수치를 맞대지 않는다.

> **핵심** pre-training이 남긴 weight 위에서는 새 task를 label 몇 개로 풀 수 있었다. pre-trained 표현은 순서 섞기를 쌍 16개로 layer 3~30 모두 0.959 이상 맞혔고, 같은 구조의 무작위 표현은 400쌍으로도 0.594 이하였다. 고정할지 얼마나 다시 학습할지는 9.1장에서 정한다.

## 구조와의 연결

학습 방법을 다루는 장은 이 절에서 세 물음에 답한다. 어떤 구조의 성질 때문에 그 방법이 가능한가, 그 방법이 왜 필요한가, 학습이 어느 weight를 바꾸고 무엇을 그대로 두나. pre-training은 맨 앞 단계라, 이 장은 둘째 물음을 pre-training 없이 학습하면 무엇이 모자라나로 묻는다.

**어떤 성질 때문에 가능한가.** 첫째, layer마다 출력의 모양이 같다. block의 입력과 출력은 같은 `(B, T, D)`이고([5.6장 §1](../part05-architectures/05-06-transformer.md#1-block-한-장의-그림)), residual connection(잔차 연결)으로 더하려면 모든 sublayer의 출력이 $D$차원이어야 한다([5.6장 §3](../part05-architectures/05-06-transformer.md#3-residual-connectionlayernormdropout)). 그래서 SmolLM2의 31곳 출력은 모두 `(B, T, 576)`이고, 같은 모양의 head를 어느 layer에나 붙일 수 있었다(E1·E2의 11곳). 둘째, FFN과 RMSNorm은 위치마다 같은 weight로 따로 계산하고([5.6장 §2.2](../part05-architectures/05-06-transformer.md#22-위치마다-같은-weight)·[§5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)), 위치 사이로 정보를 옮기는 것은 attention뿐이다. 그래서 이전 token이 layer 3에서 읽힌 것(E1)은 attention을 거쳐 들어온 정보다. causal mask와 RoPE가 있어 block을 지난 위치 평균은 무작위 weight에서도 순서에 따라 달라지지만(§5.2), 그 차이가 label 16쌍으로 선형으로 읽힌 것은 pre-trained weight에서뿐이었다(E2). 어느 weight가 그 몫을 했는지는 E2가 가르지 않는다. RoPE가 query와 key에만 걸리므로 layer 0에는 위치가 없고, 그것이 E2의 통제가 되었다. 셋째, 위치마다 같은 weight를 쓰므로 모든 위치의 다음 token loss가 같은 weight에 gradient(기울기)를 보탠다. label 없는 글의 위치 하나하나가 모델 전체를 고치는 정답이 된다. LM head는 마지막 RMSNorm 뒤의 vector만 읽으므로(§3.1) objective가 직접 맞추는 곳은 마지막 표현이고, 중간 layer는 residual connection의 덧셈 경로로 바로 오는 gradient와 위 block을 거쳐 온 gradient를 함께 받아 바뀐다([5.2장 §4.2](../part05-architectures/05-02-vgg-resnet.md#42-덧셈은-gradient에-무엇을-더하나)). 다음 token이 깊을수록 잘 읽힌 것(E1)이 이와 어긋나지 않는다.

**왜 필요한가: pre-training 없이는 무엇이 모자라나.** training from scratch는 [4.11장 §4](../part04-deep-learning/04-11-build-training-loop.md#4-학습-루프)와 [5.8장 §6](../part05-architectures/05-08-build-transformer.md#6-학습과-평가)처럼 무작위 weight에서 시작해 새 task의 label만으로 모든 weight를 정한다. 무작위 초기화 모델 위의 linear probe는 그 출발점의 표현을 본 것이다. E2에서 이 표현은 label 400쌍으로도 0.594 이하였고, pre-trained 표현은 같은 probe로 16쌍에서 0.959 이상이었다. training from scratch에서는 순서 정보가 선형으로 읽히는 표현까지 그 task의 label만으로 만들어야 한다. Howard·Ruder의 보고에서도 label 100개로 pre-train한 모델을 맞춘 결과가 10~20배 데이터로 training from scratch한 결과와 맞먹었다(§5.2) [@Howard2018]. pre-training이 필요한 까닭은 여기에 있다. 새 task의 label이 적을 때, 표현을 만드는 데 드는 정보를 label 없는 큰 데이터에서 미리 가져온다.

**바꾸는 weight와 그대로 두는 weight.** pre-training은 embedding·30개 block·마지막 RMSNorm·LM head를 모두 next-token prediction(다음 토큰 예측) loss의 gradient로 바꾼다. SmolLM2는 LM head와 입력 embedding이 같은 matrix를 쓰는 weight tying 모델이다 [@HuggingFace2025] ([5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying)). linear probe는 그 전부를 freezing(층 고정)하고 새 linear layer만 학습한다. SmolLM2의 normalization(정규화)은 weight 하나만 가진 RMSNorm이라([5.6장 §6.2](../part05-architectures/05-06-transformer.md#62-smollm2의-layer-하나)) running 통계가 없다. 그래서 [6.4장 §3.3](../part06-computer-vision/06-04-backbone-neck-head.md#33-고정한다는-것)의 batch normalization(BN, 배치 정규화)과 달리 gradient만 막아도 모든 값이 그대로다(아래 코드의 `state_dict` 비교). fine-tuning이 어느 weight를 얼마나 바꾸는지는 9.1장에서 정한다. 아래 그림의 ③은 모든 weight를 바꾸는 경우다.

![단계마다 바뀌는 weight](../figures/08-01-weights.svg)

그림: 행은 weight 묶음 넷, 열은 ① pre-training, ② linear probe, ③ 모든 weight를 바꾸는 fine-tuning이다. block 행에는 마지막 RMSNorm을 함께 넣었다. LM head와 embedding은 같은 matrix여서, ②·③에서 「버림」은 그 matrix를 출력 projection(투영)으로 쓰지 않고 입력 embedding으로만 쓴다는 뜻이다.

LM head는 pre-training의 objective를 위한 head다. 생성에 쓸 때는 그대로 둔다. GPT-2의 zero-shot 평가가 parameter를 하나도 바꾸지 않은 것이 그 경우다 [@Radford2019]. 다른 task로 옮길 때는 떼고 새 head를 단다 [@Dosovitskiy2021; @Mahajan2018]. 코드로 linear probe의 경계를 확인한다.

```python
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
model.requires_grad_(False)                                    # 사전학습한 weight는 모두 고정
torch.manual_seed(5)
head = torch.nn.Linear(576, 2)                                 # 새 task head
opt = torch.optim.Adam(head.parameters(), lr=1e-2)
before = {k: v.clone() for k, v in model.state_dict().items()}
ids = torch.randint(0, 49152, (4, 16))
h = model(ids, output_hidden_states=True).hidden_states[15].mean(1)   # (4, 576) layer 15 위치 평균
F.cross_entropy(head(h), torch.tensor([0, 1, 0, 1])).backward()
opt.step()
print(sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad))
print(sum(p.numel() for p in head.parameters()), all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))
print(model.lm_head.weight is model.model.embed_tokens.weight, tuple(model.lm_head.weight.shape))
```

```text
134515008 0
1154 True
True (49152, 576)
```

모델의 parameter 134,515,008개 가운데 학습하는 것은 0개다. 새 head는 $576 \times 2 + 2 = 1{,}154$개이고, optimizer step 뒤에도 모델의 `state_dict`는 모든 값이 같았다. `lm_head.weight`는 `embed_tokens.weight`와 같은 `(49152, 576)` 객체다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| pre-training과 training from scratch | 둘 다 무작위 weight에서 시작해 모든 weight를 학습할 수 있다. pre-training은 다른 task로 옮길 weight를 만드는 앞 단계이고, training from scratch는 pre-trained weight 없이 바로 그 task의 모델을 만드는 것이다. 바뀌는 것은 목적과 그다음에 하는 일이다 |
| representation과 embedding | 이 장의 embedding은 입력 쪽 matrix의 행으로 문맥이 없다. representation은 어느 layer의 출력이든 가리키고, block을 지난 것은 앞 문맥을 담는다. 넓은 뜻의 embedding은 hidden state까지 가리키기도 한다 |
| linear probe accuracy와 fine-tuning accuracy | linear probe는 고정한 표현에서 선형으로 읽히는 정도를 잰다. fine-tuning은 표현까지 고친다. hashtag 모델의 ImageNet-1k에서는 83.6%와 84.2%였지만 [@Mahajan2018], 차이는 모델·task마다 다르다 |
| pre-trained model과 foundation model(파운데이션 모델) | pre-trained model은 pre-training을 마친 모델 전부다. foundation model은 넓은 데이터로 대규모 학습해 여러 task에 맞춰 쓸 수 있는 모델을 가리키는 Bommasani 등의 용어이고 BERT·GPT-3·CLIP을 예로 든다 [@Bommasani2021]. 저자들은 기존 이름이 기술 측면만 담는다고 보고 패러다임 변화를 가리키려고 새 이름을 들였다 [@Bommasani2021] |
| ImageNet pre-training과 self-supervised pre-training | ImageNet pre-training은 사람이 붙인 label로 하는 supervised learning이다. 「pre-training」이라는 말만으로는 신호를 알 수 없다 |
| transfer learning과 continual pre-training | transfer learning은 한 task에서 학습한 것을 다른 task에 옮겨 쓰는 일이다. continual pre-training(추가 사전학습)은 pre-trained model을 특정 분야 데이터로 pre-training과 같은 방식으로 더 학습하는 것이다([8.5장](08-05-continual-pretraining.md#1-무엇을-더-학습하나)) |
| probe accuracy와 baseline | E1의 이전 token 0.378은 layer 0의 값이라 block이 만든 표현이 아니라 token이 함께 나오는 경향을 읽은 몫이다. 표현의 몫은 baseline 위로 오른 만큼이다 |

## 정리

- pre-training은 두 단계 학습의 앞 단계 이름이다. 큰 데이터로 weight를 먼저 배우고 그 weight에서 새 task를 시작한다. 신호는 사람 label(ImageNet), weak supervision(hashtag), self-supervised(다음 token·가린 token) 모두 쓰인다. 규모를 키우는 비용이 셋에서 다르다.
- self-supervised 신호는 정답을 데이터에서 만들므로 데이터 크기가 labeling 시간에 묶이지 않는다. 다양한 웹 글로 학습한 GPT-2는 parameter를 바꾸지 않고도 여러 task를 풀기 시작했고, 그 성공은 모델의 capacity에 달려 있었다. 새 task의 입력이 pre-training 데이터와 동떨어지면 앞 단계가 배운 것이 덜 쓸모 있으리라 짐작할 수 있고, 이미지에서는 두 task가 멀수록 옮긴 feature의 성능이 떨어졌다.
- representation은 layer의 출력 vector다. 좋음은 표현을 고정한 채 linear probe나 k-NN으로 새 task가 풀리는 정도로 재고, majority와 layer 0 두 baseline과 함께 읽는다. linear probe가 baseline에 머물러도 정보가 없다는 뜻은 아니고, probe가 맞혀도 모델이 그 정보를 쓴다는 뜻은 아니다.
- SmolLM2-135M pre-trained weight에서 이전 token은 layer 3에서 0.941로 읽혀 layer 0(0.378)보다 크게 올랐고, 무작위 초기화는 깊을수록 majority 쪽으로 내려갔다. 다음 token은 pre-trained weight에서 깊을수록 늘어 layer 30에서 0.588이었다. H1~H3은 다섯 seed 모두에서 성립했다.
- 순서 섞기 task에서 pre-trained 표현은 쌍 16개로 layer 3~30 모두 0.959 이상, 무작위 초기화 표현은 400쌍으로도 0.594 이하였다. layer 0은 위치 평균이 순서와 상관없어 두 모델 모두 0.500이었다.
- 모든 layer의 출력이 같은 `(B, T, D)`라 어느 layer에나 같은 모양의 head를 붙여 표현을 재고 옮겨 쓸 수 있다. 위치 사이의 정보는 attention을 거쳐서만 들어온다. 위치마다 같은 weight를 쓰므로 label 없는 글의 모든 위치의 다음 token loss가 같은 weight를 고친다. pre-training은 embedding·block·마지막 RMSNorm·LM head를 바꾸고, linear probe는 그 전부를 고정해 새 linear layer만 바꾼다. LM head는 생성에는 그대로 쓰고 다른 task로 옮길 때는 뗀다.

## 확인 문제

1. E1에서 layer 0의 이전 token probe는 0.378로 majority(0.085~0.099)보다 높았고, 무작위 초기화도 0.376으로 거의 같았다. 왜 그런가?
2. linear probe가 0.5(찍기 수준)인데 그 정보가 표현에 없다고 할 수 없는 경우를 들어라.
3. layer 0의 위치 평균으로는 순서 섞기를 풀 수 없는 까닭은 무엇인가? SmolLM2의 layer 3에서는 왜 위치 평균이 순서에 따라 달라지나?
4. pre-training에서 바뀌고 linear probe에서 고정되는 부품을 들어라. weight tying한 SmolLM2에서 linear probe를 하면 LM head의 matrix는 어떻게 되나?
5. pre-trained 표현은 label 16쌍으로 푸는 task를 같은 구조의 무작위 초기화 표현은 400쌍으로도 풀지 못했다. 이것이 training from scratch에 대해 말하는 것은?

<details>
<summary>답</summary>

1. layer 0의 vector는 현재 token의 embedding 행뿐이라 앞 token의 정보가 들어 있지 않다. probe는 현재 token을 보고 그 앞에 흔히 오는 token을 짐작했다. 이 몫은 token끼리 함께 나오는 경향에서 오고, 576차원 무작위 vector도 token마다 달라서 같은 짐작을 할 수 있다. 그래서 두 모델이 거의 같고, 표현의 몫은 layer 0 위로 오른 만큼으로 읽는다.
2. 정보가 선형으로 나뉘지 않는 꼴로 들어 있는 경우다. §3.2의 코드에서 두 좌표의 부호가 같은지 묻는 task는 linear probe가 majority와 같은 0.476이었지만, 같은 표현에서 k-NN은 0.898이었다. linear probe가 재는 것은 선형으로 읽히는 정도다.
3. layer 0은 token마다 정해진 embedding 행이고 위치 정보가 없다. RoPE는 attention 안의 query·key에만 걸린다. 같은 token들의 평균은 순서를 바꿔도 같으므로 원래 조각과 섞은 조각의 표현이 같고, probe는 둘에 같은 답을 내 0.500이 된다. layer 3까지 오면 causal mask로 위치마다 앞의 token만 보고 RoPE가 query·key에 위치를 넣으므로, 같은 token이라도 순서에 따라 vector가 달라지고 그 평균도 달라진다.
4. pre-training은 embedding, 30개 block 전부, 마지막 RMSNorm, LM head를 next-token loss의 gradient로 바꾼다. linear probe는 그 전부를 고정하고 새 linear layer(SmolLM2에서 576 → $K$)만 학습한다. SmolLM2는 LM head와 embedding이 같은 `(49152, 576)` matrix이므로, linear probe에서 그 matrix는 고정된 채 입력 embedding으로만 쓰이고 출력 projection으로는 쓰이지 않는다.
5. training from scratch는 무작위 초기화 표현에서 출발하므로, 순서 정보가 선형으로 읽히는 표현까지 그 task의 label만으로 만들어야 한다. 무작위 표현 위의 linear probe는 400쌍으로도 0.594 이하였다. 같은 구조에서 다른 것은 weight 값뿐이고, pre-trained weight는 그 표현을 label 없는 글에서 미리 만들어 두었다. 새 task의 label이 적을 때 pre-training에서 출발하는 까닭이 여기에 있다. 다만 이 실험은 training from scratch를 직접 돌린 것이 아니라 그 출발점의 표현을 잰 것이다.

</details>

## 더 읽을거리

- [@Alain2016] linear classifier probe의 정의와, forward가 정보를 더하지 않는데도 선형으로 읽기 쉬워진다는 관점.
- [@Hewitt2019] probe가 표현을 재는지 probe 자신이 task를 배우는지 가르는 방법. linear와 MLP probe의 비교.
- [@Ravichander2021] probe가 찾은 정보를 모델이 쓰는지 묻는 통제 실험.
- [@Radford2019] §2·§3. 크고 다양한 웹 글로 학습한 language model의 zero-shot 전이와 그 조건.
- [@Mahajan2018] §3. hashtag weak supervision의 규모와, 원 논문이 full network finetuning·feature transfer라 부르는 두 protocol.
- [@Peters2018] §5.3. language model의 layer마다 다른 정보가 담긴다는 내재 평가.
- [@Howard2018] §5. label이 적을 때 pre-train한 language model에서 출발하는 이득.
- [@Erhan2010] unsupervised pre-training이 왜 돕는지에 대한 초기 분석.
