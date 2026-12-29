# 8.5 continual pre-training과 domain adaptation

> **수준** L4 · **선수** [7.5 현대 LLM의 구조 변형: RMSNorm·RoPE·MoE·long context](../part07-language-models/07-05-modern-llm-architecture.md), [8.4 pre-training 데이터: 수집·정제·혼합](08-04-pretraining-data.md) · **이 장의 질문** 사전학습한 모델을 특정 분야 데이터로 더 사전학습(continual pre-training)하면 무엇이 달라지나? 언제 필요하고 무엇을 조심하나?

## 한눈에

- continual pre-training(추가 사전학습)은 pre-trained model(사전학습 모델)을 특정 분야의 label(라벨) 없는 글로, pre-training(사전학습)과 같은 objective(목적 함수)로 더 학습하는 일이다. 공개된 weight(가중치)에 optimizer(옵티마이저) 상태가 늘 있는 것은 아니라서(SmolLM2-135M에는 없다) 새 optimizer로 시작하기도 하고, learning rate schedule(학습률 스케줄)도 다시 짠다.
- 분야마다 따로 둔 parameter(파라미터)가 없어서, 새 분야 글의 gradient(기울기)가 원래 분야를 맡던 같은 weight를 바꾼다. 새 분야의 negative log-likelihood(NLL, 음의 로그 가능도)가 내려가는 것과 원래 분야의 NLL이 오르는 catastrophic forgetting(파국적 망각)이 같은 성질에서 나온다.
- §3에서 SmolLM2-135M을 이 책 1~6부 원고로 100 step 더 학습했다. learning rate(학습률) $10^{-4}$에서는 7부 원고 앞부분의 NLL이 세 seed(시드) 평균 0.27 nat 내려갔고, $10^{-3}$에서는 약 0.2만 내려갔다. 학습 전 모델이 스스로 낸 글(자기 sample)의 NLL은 $10^{-4}$에서 0.05, $10^{-3}$에서 약 0.6 올랐다. SmolLM2가 밝힌 학습 데이터에 없는 TinyStories를 replay로 섞자, 원래 분야를 대신 재는 두 글 가운데 TinyStories의 NLL만 학습 전보다 내려갔고 자기 sample NLL은 replay 없이 학습할 때와 비슷하게 올랐다.
- 분야 글은 많은데 원래 모델이 그 분야를 잘 맞히지 못하고 task(과제)의 label은 적을 때 쓴다. 출처의 사례로는 네 분야의 domain-adaptive pretraining(DAPT)과 code 모델 Code Llama가 있다 [@Gururangan2020; @Roziere2023]. 조심할 것은 learning rate를 다시 올리고 내리는 법과 그 크기, 원래 분야 글을 섞는 replay의 비율, 바꾸지 않는 tokenizer(토크나이저), 평가 글과의 겹침, forgetting을 잴 글이다.
- context window를 늘리는 일도 continual pre-training으로 한다. 위치를 줄이거나 rotary position embedding(RoPE, 회전 위치 임베딩)의 밑을 키운 모델을 늘린 길이의 글로 이어 학습한다 [@Chen2023; @Roziere2023; @Xiong2024].

## 1. 무엇을 더 학습하나

### 1.1 같은 objective, 분야를 좁힌 글

[1.4장 §2.2](../part01-big-picture/01-04-training-methods-map.md#22-단계-모델-개발의-어디에서-하나)의 표에서 continual pre-training은 pre-trained model을 특정 분야 데이터로, pre-training과 같은 방식으로 더 학습하는 단계였다. Gupta 등도 continual pre-training을 처음부터 다시 학습하는 대신 pre-trained model을 새 데이터로 갱신하는 일로 정의한다 [@Gupta2023]. 이 장은 그 정의 위에서, 이미 학습한 weight에서 다시 시작할 때 생기는 일을 본다.

같은 방식이라는 말은 objective와 데이터의 꼴이 같다는 뜻이다. decoder-only language model(언어 모델)이면 [8.2장 §2](08-02-language-pretraining.md#2-next-token-prediction)의 next-token prediction(다음 토큰 예측)을 그대로 쓰고, 데이터는 label 없는 글이다. 바뀌는 것은 글의 distribution(분포)이다. 글의 domain(도메인)은 흔히 특정 주제나 장르를 특징짓는 글의 distribution을 가리키는 말로 쓰인다 [@Gururangan2020].

한 분야에서 학습한 모델을 다른 분야에 맞추는 일을 domain adaptation(도메인 적응)이라 한다. Muandet 등은 domain adaptation을 training domain에서 학습한 classifier(분류기)를 주어진 test domain에서 generalization error(일반화 오차)가 작아지도록 맞추는 일로 쓴다 [@Muandet2013]. Ganin·Lempitsky의 domain adaptation은 source domain의 label 있는 데이터와 target domain의 label 없는 데이터로 학습하고, target의 label은 필요하지 않다 [@Ganin2015]. language model의 continual pre-training은 target domain의 label 없는 글만으로 모델 전체를 그 분야에 맞추는 domain adaptation이다.

Gururangan 등은 이것을 DAPT라 부른다. DAPT는 이미 pre-training한 RoBERTa를 그 분야의 label 없는 큰 corpus(말뭉치)로 계속 pre-training하는 것이고, RoBERTa의 masked language modeling(MLM, 마스크 언어 모델링) objective를 그대로 쓴다 [@Gururangan2020]. 같은 논문의 task-adaptive pretraining(TAPT)은 그 task의 training set(학습 세트)에서 label을 뺀 글로 pre-training한다. DAPT보다 훨씬 작지만 task와 더 직접 관련된 corpus다 [@Gururangan2020].

| | DAPT | TAPT | 이 장의 실험(§3) |
|---|---|---|---|
| 데이터 | 분야의 label 없는 큰 corpus. 분야마다 2.11B~8.10B token(토큰) [@Gururangan2020] | 그 task training set의 글 [@Gururangan2020] | 이 책 1~6부 원고 1,991,189 token |
| 길이 | 분야마다 12.5K step, 분야 dataset(데이터셋)을 한 번 지나는 양 [@Gururangan2020] | 100 epoch, epoch마다 다른 단어를 확률 0.15로 가린다 [@Gururangan2020] | 100 step, 새 분야 글의 약 0.21배 |
| 모델과 objective | RoBERTa-base, MLM [@Gururangan2020] | 같다 | SmolLM2-135M, next-token prediction |

표: Gururangan 등의 두 방식과 이 장의 실험. 이 장 실험의 token 수는 SmolLM2 tokenizer로 센 값이다.

> **표준과 관례** domain adaptation은 분야 사이의 차이를 다루는 문제 전체를 부르는 넓은 말이다. DAPT와 TAPT는 Gururangan 등이 정한 이름이다. 같은 논문은 train과 test distribution이 다른 같은 task에서는 이 논문의 TAPT에 해당하는 것을 DAPT라고 부르는 연구도 있다고 적는다 [@Gururangan2020]. Gupta 등은 앞 pre-training 데이터를 upstream, 이어 학습하는 새 데이터를 downstream이라 부른다 [@Gupta2023]. [8.4장](08-04-pretraining-data.md)에서 pre-training 뒤에 풀 task를 가리킨 downstream과 뜻이 다르다. 이 논문은 fine-tuning(파인튜닝)과 downstream continual pre-training을 같은 뜻으로 쓰되, 그 downstream dataset은 앞 pre-training dataset만큼 크다고 밝힌다 [@Gupta2023]. 이름보다 데이터(label이 있나, 어느 distribution인가, 얼마나 큰가)와 objective를 보고 가른다.

### 1.2 이미 학습한 weight에서 시작할 때만 있는 것

pre-training을 처음 할 때와 다른 것이 셋 있다.

**optimizer 상태가 없을 수 있다.** [4.10장 §1.1](../part04-deep-learning/04-10-checkpoints-selection.md#11-이어-학습용과-배포용)에서 이어 학습용 checkpoint(체크포인트)에는 optimizer 상태까지 담아야 했다. 공개 weight가 그런 checkpoint라는 보장은 없다. SmolLM2-135M의 revision `93efa2f`에는 파일이 열 개 있고, 그 가운데 optimizer 상태 파일은 없다 [@HuggingFace2025]. Ibrahim 등도 Hugging Face의 open-weight 모델처럼 optimizer 상태가 늘 있는 것은 아니라서, 학습 단계를 시작할 때마다 optimizer 상태를 초기화했다 [@Ibrahim2024]. 그러면 Adam의 moment(적률)가 0에서 다시 쌓인다. [4.5장 §3.4](../part04-deep-learning/04-05-optimizers-learning-rate.md#34-bias-correction과-첫-step)에서 bias correction(편향 보정)을 거친 Adam의 첫 step은 원소마다 거의 learning rate만큼 움직였다. 이미 학습한 약 1억 3,452만 개의 weight에서도 그런지 CPU에서 본다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
before = {n: p.detach().clone() for n, p in model.named_parameters()}
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)           # 새 optimizer
ids = tok("사전학습한 모델을 이 책의 원고로 더 학습한다.", return_tensors="pt")["input_ids"]
print(f"step 전 optimizer 상태 {len(opt.state)} · token {ids.shape[1]}개, 서로 다른 token {ids.unique().numel()}개")
model(ids, labels=ids).loss.backward()
opt.step()
d = {n: (p.detach() - before[n]).abs() for n, p in model.named_parameters()}     # 원소마다 |변화|
emb, used = d.pop("model.embed_tokens.weight"), torch.zeros(49152, dtype=torch.bool)
used[ids[0]] = True                                                               # 입력에 나온 token의 행
groups = {"block·마지막 norm": torch.cat([v.flatten() for v in d.values()]), "embedding, 나온 token 행": emb[used], "embedding, 나머지 행": emb[~used]}
for name, x in groups.items():
    print(f"{name}: 원소 {x.numel():,}개, 바뀐 비율 {(x > 0).float().mean().item():.4f}, |변화| ≥ 0.99·lr 비율 {(x >= 0.99e-4).float().mean().item():.4f}")
print(f"step 뒤 optimizer 상태 {len(opt.state)} · |weight| median {torch.cat([v.abs().flatten() for v in before.values()]).median().item():.4f}")
```

```text
step 전 optimizer 상태 0 · token 51개, 서로 다른 token 32개
block·마지막 norm: 원소 106,203,456개, 바뀐 비율 1.0000, |변화| ≥ 0.99·lr 비율 0.9921
embedding, 나온 token 행: 원소 18,432개, 바뀐 비율 1.0000, |변화| ≥ 0.99·lr 비율 1.0000
embedding, 나머지 행: 원소 28,293,120개, 바뀐 비율 0.9977, |변화| ≥ 0.99·lr 비율 0.0256
step 뒤 optimizer 상태 272 · |weight| median 0.1074
```

새 optimizer는 상태가 비어 있다가, 첫 step에서 parameter tensor(텐서) 272개마다 상태를 만들었다. `named_parameters()`는 묶인 weight를 한 번만 세므로 세 묶음의 원소를 더하면 134,515,008개다. 30개 block과 마지막 root mean square layer normalization(RMSNorm)의 원소는 바뀐 비율이 1.0000으로 반올림될 만큼 거의 모두 바뀌었고, 99.21%가 learning rate의 0.99배 이상 움직였다. 입력에 나온 token 32개의 embedding(임베딩) 행도 모두 그만큼 움직였다.

입력에 나오지 않은 embedding 행도 99.77%가 조금이라도 바뀌었다. SmolLM2는 입력 embedding과 language modeling head(LM head)가 같은 matrix(행렬)인 weight tying 모델이라([5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying)), softmax(소프트맥스)를 거친 LM head 쪽 gradient가 모든 행에 닿는다. 다만 그 gradient는 아주 작아서 Adam의 $\delta = 10^{-8}$에 가려지는 원소가 많고, learning rate만큼 움직인 것은 2.56%였다. [4.5장 §3.4](../part04-deep-learning/04-05-optimizers-learning-rate.md#34-bias-correction과-첫-step)에서 gradient가 0.001인 원소가 조금 덜 움직인 것과 같은 까닭이다.

weight 절댓값의 median이 0.1074이므로, learning rate $10^{-4}$의 첫 step은 median 크기의 weight를 그 크기의 약 0.09%만큼 gradient 부호의 반대쪽으로 민다. $10^{-3}$이면 약 0.93%다. gradient가 $\delta$보다 충분히 큰 weight는 gradient의 크기와 상관없이 learning rate만큼 움직이고 block에서는 그런 원소가 99.21%였으므로, 이어 학습의 첫 step들은 learning rate가 정하는 만큼 weight를 흔든다. §3의 실험은 warmup(워밍업) 10 step을 두어, lr $10^{-3}$ 조건의 첫 step이 이 블록과 같은 $10^{-4}$다. warmup의 쓰임은 §5.1에서 본다.

**learning rate schedule을 다시 짠다.** pre-training의 schedule은 학습 끝에 learning rate를 줄여 둔다. SmolLM2-1.7B는 warmup stable decay(WSD) schedule로 학습했다. 2,000 step warmup, 최대 learning rate $5.0 \times 10^{-4}$를 유지하는 stable 단계, 전체 step의 10%에 걸쳐 learning rate를 0까지 줄이는 decay 단계다 [@Allal2025]. SmolLM2-135M은 20% decay의 WSD schedule과 learning rate $3.0 \times 10^{-3}$으로 학습했다 [@Allal2025]. 그 끝에서 이어 학습할 때 learning rate를 어떻게 다시 올리고 줄이는지가 §5.1의 주제다.

**데이터의 양은 보통 그 사이에 있다.** 분야 글이 pre-training 데이터보다 작고 task의 label 데이터보다는 크다는 뜻이다. Gururangan 등의 분야 corpus는 2.11B~8.10B token이고 RoBERTa의 학습 corpus는 160GB였다 [@Gururangan2020]. 같은 논문의 task training set은 label 있는 예 515~115,251개였다 [@Gururangan2020]. Gupta 등의 이어 학습 데이터(SlimPajama 297B token)는 앞 pre-training 데이터(Pile 300B token)만큼 컸다 [@Gupta2023]. 양에는 정해진 선이 없다. fine-tuning과 가르는 것은 양보다 objective와 label 없는 글이고, 두 방법의 비교는 9.1장에서 한다.

> **핵심** continual pre-training은 보통 objective·구조·tokenizer를 pre-training 그대로 두고 데이터의 distribution을 바꿔 이어 학습한다(tokenizer나 RoPE 설정을 바꾸는 변형은 §2.2·§6). optimizer 상태 없이 새 Adam으로 시작하면, 첫 step은 block weight의 거의 모두를 learning rate만큼 움직인다.

## 2. 무엇이 달라지나

### 2.1 새 분야는 내려가고 원래 분야는 오를 수 있다

새 분야의 글로 학습하면 그 글의 loss(손실)가 내려간다. 같은 학습이 원래 분야의 loss를 올릴 수 있다. Gururangan 등은 DAPT 전후의 masked LM loss를 두 쪽에서 쟀다.

| 분야 | 그 분야 held-out 문서: RoBERTa → DAPT | RoBERTa 학습 corpus와 비슷한 표본: RoBERTa → 그 분야 DAPT |
|---|---|---|
| BioMed(생의학 논문) | 1.32 → 0.99 | 1.19 → 1.63 |
| CS(컴퓨터 과학 논문) | 1.63 → 1.34 | 1.19 → 1.82 |
| News(뉴스) | 1.08 → 1.16 | 1.19 → 1.33 |
| Reviews(리뷰) | 2.10 → 1.93 | 1.19 → 2.07 |

표: DAPT 전후의 masked LM loss(낮을수록 잘 맞는다). 왼쪽 열은 분야마다 held-out 문서 50K개, 오른쪽 열은 RoBERTa 학습 corpus와 비슷한 출처의 표본이다 [@Gururangan2020].

분야 쪽 loss는 네 분야 가운데 News만 조금 오르고 셋에서 내려갔다 [@Gururangan2020]. 원래 쪽 표본의 loss는 네 DAPT 모델 모두 RoBERTa보다 높았다 [@Gururangan2020]. 차이는 +0.14(News)에서 +0.88(Reviews)까지다. 새 분야에 맞출수록 원래 분야를 덜 맞히게 되는 것이 [3.10장 §4.2](../part03-ml-basics/03-10-other-learning-paradigms.md#42-catastrophic-forgetting)의 catastrophic forgetting이다. [3.10장 §4.4](../part03-ml-basics/03-10-other-learning-paradigms.md#44-왜-잊나-같은-weight를-덮어쓴다)에서 그 까닭은 두 task가 같은 weight를 써서 새 task의 loss가 앞 task를 가르던 weight를 덮어쓰는 데 있었다. 원리와 대책은 9.5장에서 다룬다.

### 2.2 tokenizer와 vocabulary는 그대로다

continual pre-training은 보통 tokenizer를 바꾸지 않는다. SmolLM2-135M의 tokenizer는 vocabulary(어휘) 49,152다 [@HuggingFace2025]. SmolLM2 논문이 1.7B 학습 설정에서 밝힌 tokenizer 학습 혼합은 FineWeb-Edu가 70%다 [@Allal2025] ([7.1장 §6.1](../part07-language-models/07-01-tokenization.md#61-같은-뜻-다른-token-수)). model card(모델 카드)는 SmolLM2 모델이 주로 영어를 이해하고 생성한다고 밝힌다 [@HuggingFace2025]. 그래서 이 tokenizer는 [7.1장 §6](../part07-language-models/07-01-tokenization.md#6-언어마다-token-수가-다른-까닭)에서 본 것처럼 한국어를 영어보다 훨씬 많은 token으로 나눈다. 이어 학습해도 이 나눔은 그대로다.

나눔이 다르면 token당 NLL의 뜻도 달라진다. 뜻이 비슷한 영어 문장과 한국어 문장 하나씩에서, 학습 전 SmolLM2의 token당 NLL과 bits per byte(BPB)를 잰다. 두 단위는 [7.4장 §3.1](../part07-language-models/07-04-language-model-evaluation.md#31-tokenizer와-단위)에서 보았다.

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
texts = {"영어": "A pre-trained model can be trained further on text from a new domain. Its loss on that text goes down.",
         "한국어": "사전학습한 모델은 새 분야의 글로 더 학습할 수 있다. 그러면 그 글의 손실이 내려간다."}
for name, s in texts.items():
    ids = torch.tensor([[0] + tok(s)["input_ids"]])                    # 맨 앞 <|endoftext|>(0)를 문맥으로 두어 글의 token을 모두 맞힌다
    with torch.no_grad():
        loss = model(ids, labels=ids).loss.item()                      # 정답 n개의 평균(nat)
    n, n_byte = ids.shape[1] - 1, len(s.encode("utf-8"))
    print(f"{name}: {n_byte} byte → token {n}개({n_byte / n:.3f} byte/token), "
          f"token당 NLL {loss:.4f}, bits per byte {loss * n / (math.log(2) * n_byte):.4f}")
```

```text
영어: 102 byte → token 24개(4.250 byte/token), token당 NLL 4.2037, bits per byte 1.4270
한국어: 117 byte → token 93개(1.258 byte/token), token당 NLL 1.3637, bits per byte 1.5638
```

`labels`에 `input_ids`를 그대로 주면 transformers가 모델 안에서 한 칸 밀어, 위치 $t$의 logit(로짓)으로 $t + 1$의 token을 맞힌 loss의 평균을 낸다 [@HuggingFace2026m]. token당 NLL만 보면 한국어가 1.3637로 영어 4.2037의 약 3분의 1이다. byte당으로 바꾸면 한국어가 1.5638 bit로 영어 1.4270보다 높다. 한국어 문장은 byte 하나에 token 0.8개꼴로 나뉘어, 한 음절의 불확실성이 token 여러 개에 나눠 들어갔다. 문장 하나씩이라 두 언어의 차이를 잰 것은 아니다. 같은 모델이라도 token당 값은 나눔에 따라 크게 달라진다는 것만 본다. 그래서 §3은 같은 글에서 학습 전과 후의 변화만 비교하고, 글끼리 token당 NLL을 나란히 놓지 않는다.

tokenizer를 바꾸는 길도 있다. [7.1장 §7.2](../part07-language-models/07-01-tokenization.md#72-규칙을-바꾸는-것과-token을-덧붙이는-것)에서 본 것처럼 규칙을 다시 학습하면 모델을 다시 학습해야 하고, token을 덧붙이면 embedding과 출력 layer(층)에 행이 늘어난다. Code Llama는 Llama·Llama 2와 같은 byte pair encoding(BPE, 바이트 쌍 인코딩) tokenizer를 썼다 [@Roziere2023]. 그리고 주변 문맥으로 프로그램의 빠진 부분을 맞히는 code infilling을 학습하려고, 문서를 앞(prefix)·가운데(middle)·뒤(suffix)로 나눈 각 부분의 시작과 infilling의 끝을 표시하는 special token(특수 토큰) 네 개만 더했다 [@Roziere2023]. 이 장은 tokenizer를 바꾸지 않는다.

## 3. 측정: SmolLM2를 책 원고로

### 3.1 원래 분야를 무엇으로 재나

forgetting을 재려면 원래 분야의 글이 있어야 한다. SmolLM2-135M의 model card는 135M을 FineWeb-Edu, DCLM, The Stack과 새로 거른 dataset을 섞은 2조 token으로 학습했다고 적는다 [@HuggingFace2025]. 이 장은 그 글을 쓰지 않고, 원래 분야를 대신 재는 proxy 글 둘을 쓴다.

- **(a) 자기 sample.** 학습 전 모델이 스스로 낸 글이다. CPU float32에서 `<|endoftext|>`(id 0) 하나로 시작해, temperature(온도) 1로 softmax 확률 전체에서 256 token씩 16개를 seed 5로 한 번 뽑는다. 이 글은 학습 전 모델이 높은 확률을 준 영역의 표본이라, 학습 뒤 이 글의 NLL이 오르면 모델이 원래 distribution에서 멀어진 것이다. forgetting의 주된 proxy로 쓴다. 뽑은 token id(토큰 ID) 열의 sha256을 기록해 두고 매번 대조한다.
- **(b) TinyStories val.** [8.4장 §4.2](08-04-pretraining-data.md#42-실험-e1-반복-몫을-고정하고-반복-횟수만-바꾼다)의 실험 E1과 같은 파일 `TinyStoriesV2-GPT4-valid.txt`를 같은 규칙으로 나눠, val 1,381편을 (b)로, train 26,249편을 replay 원천으로 둔다. replay는 원래 분야 글을 새 분야 글에 섞어 함께 학습하는 일이고([3.10장 §4.5](../part03-ml-basics/03-10-other-learning-paradigms.md#45-대책의-세-계열)), §3.2의 (C)가 쓴다. (b)는 replay와 같은 distribution이라 forgetting 판단에는 쓰지 않고 따로 읽는다.

transformers의 `generate`는 따로 정하지 않으면 `do_sample` False, `top_k` 50을 기본값으로 쓴다 [@HuggingFace2026w]. SmolLM2-135M의 `generation_config.json`에는 bos·eos id만 있고 sampling(샘플링) 설정이 없다 [@HuggingFace2025]. distribution 전체에서 뽑으려면 `do_sample=True`와 `top_k=0`을 함께 줘야 한다 [@HuggingFace2026w]. 이 장의 [`samples.py`](../code/part08/08-05-continual-pretraining/README.md)는 `generate`를 쓰지 않고 softmax 확률에서 직접 뽑는다.

이 책의 코드는 proxy로 쓰지 않는다. [8.4장 §5.3](08-04-pretraining-data.md#53-실험-e2-두-분야의-비율)에서 보았듯이 이 책의 코드는 원고 속 코드 블록과 겹친다. 그런 글은 새 분야를 학습하면 함께 좋아질 수 있다. proxy를 고를 때 볼 것은 §5.3에서 정리한다.

### 3.2 설정

아래 값은 실행 전에 정해 두었다.

- 새 분야: 커밋 `3e429bd`의 이 책 원고다. 1~6부 52장을 학습에 쓰고(SmolLM2 tokenizer로 1,991,189 token), 7부 5장을 앞에서부터 512 token 간격으로 잘라 다음 token 하나를 더 붙인 513-token 창 32개로 평가한다. 32개는 7부를 이어 붙인 글의 맨 앞 16,385 token이라, 모두 7.1장의 앞부분(그 장 token의 약 32%)이다. 원래 분야와 언어(한국어)도 꼴(markdown·표·수식·코드 블록)도 다르다. 이 실험은 분야와 언어가 함께 바뀐 domain adaptation을 재고, 둘의 효과를 가르지 않는다.
- 원래 분야 proxy: §3.1의 (a) 16 × 257 token(맨 앞 `<|endoftext|>` 하나와 뽑은 256 token), (b) TinyStories val의 513-token 창 32개.
- 모델: SmolLM2-135M(revision `93efa2f`), float32, Mac의 graphics processing unit(GPU, 그래픽 처리 장치)을 쓰는 MPS. 자기 sample만 CPU에서 만든다.
- 학습: AdamW, weight decay(가중치 감쇠) 0, warmup 10 step 뒤 cosine으로 0까지, gradient clipping(기울기 클리핑) 1.0, batch(배치) 8 × 512 token, 100 step. PyTorch AdamW의 `weight_decay` 기본값은 $10^{-2}$라서 0을 따로 준다 [@PyTorch2026f]. 행마다 학습 글에서 513-token 창의 시작 위치를 무작위로 뽑는다.
- 조건: (A) lr $10^{-4}$, (B) lr $10^{-3}$, (C) lr $10^{-3}$ + replay 2/8. (C)는 batch 8행 가운데 2행을 TinyStories train에서 뽑는다.
- 측정: 학습 전과 step 50·100에서 세 평가 글의 token당 NLL(nat).
- seed: 5, 6, 7. seed가 행마다 창 시작 위치를 정한다. 셋만 쓴 것은 실행 시간 때문이다. 다른 GPU·CPU 작업이 함께 돈 Apple M5 Pro에서 `cpt.py` 한 번에 41분 43초와 37분 43초가 걸렸다. 가장 빠른 run의 163초로 어림하면 9 run에 약 24.5분이다(코드 README). 모델은 매번 같은 공개 weight에서 시작한다.

replay는 Ibrahim 등의 compute-equivalent replay처럼 짠다. replay한 원래 분야 token 수만큼 새 분야 token을 예산에서 빼서 전체 학습 token 수를 맞추는 방식이다 [@Ibrahim2024]. (B)와 (C)의 차이가 replay에서만 오도록, 새 분야 난수는 세 조건이 같은 열을 쓰고 (C)는 그 앞 6행만 쓴다. replay 난수는 따로 둔다. 작은 token 열로 batch 만들기를 확인한다.

```python
import torch

T, B, R, STEPS = 512, 8, 2, 100
new, old = torch.arange(10_000), torch.arange(10_000) + 100_000     # 새 분야와 원래 분야(replay 원천)의 token 열이라고 치자
offs = torch.arange(T + 1)                                          # 창 하나: 입력 T개 + 마지막 정답 1개

def batches(replay_rows, seed=5):
    g_new, g_old = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1000)
    for _ in range(STEPS):
        s = torch.randint(0, len(new) - T, (B,), generator=g_new)    # 새 분야는 늘 B개를 뽑는다
        rows = [new[s[:B - replay_rows, None] + offs]]
        if replay_rows:
            rows.append(old[torch.randint(0, len(old) - T, (replay_rows, 1), generator=g_old) + offs])
        yield torch.cat(rows)                                        # (B, T + 1)

for r in (0, R):
    ys = [x[:, 1:] for x in batches(r)]                              # 정답 token
    print(f"replay {r}행: 정답 {sum(y.numel() for y in ys):,}개 중 원래 분야 {sum(int((y >= 100_000).sum()) for y in ys):,}개")
same = all(torch.equal(a[:B - R], b[:B - R]) for a, b in zip(batches(0), batches(R)))
print("replay batch의 새 분야 6행이 replay 없는 batch의 앞 6행과 같다:", same)
```

```text
replay 0행: 정답 409,600개 중 원래 분야 0개
replay 2행: 정답 409,600개 중 원래 분야 102,400개
replay batch의 새 분야 6행이 replay 없는 batch의 앞 6행과 같다: True
```

어느 조건이든 100 step 동안 정답 token 409,600개로 학습한다. 새 분야 학습 글의 약 0.21배다. (C)는 그 가운데 102,400개(25%)가 원래 분야 쪽이고, 새 분야 쪽은 307,200개로 줄어든다. 새 분야 행의 시작 위치는 세 조건에서 같다. [`cpt.py`](../code/part08/08-05-continual-pretraining/README.md)는 이 열을 `data.py`의 `Batches`로 만들어, 시작 위치 열의 sha256으로 조건마다 같은 열을 썼는지 출력한다.

**가설(실행 전에 정함).** 가설과 문턱은 본 실행 전 seed 0의 시험 실행에서 정했다. 각 가설은 세 seed에서 모두 성립해야 성립으로 본다.

- H1. (A)의 새 분야 NLL이 학습 전보다 0.2 nat 이상 낮다.
- H2. (B)의 새 분야 NLL이 (A)보다 높다. learning rate가 10배 큰 쪽이 새 분야도 덜 맞힌다는 가설이다.

H2는 §5.1의 출처와 반대 방향이다. Gupta 등과 Ibrahim 등은 최대 learning rate를 키우면 새 데이터에 더 맞춰지고 forgetting도 커진다고 보고한다 [@Gupta2023; @Ibrahim2024]. 그 결과는 410M·405M 모델을 수백 B token 이어 학습한 것이고, 이 실험은 135M 모델을 409,600 token 학습한다. 두 결과를 같은 조건의 비교로 읽지 않는다.

측정할 것은 가설로 두지 않은 것이 셋 있다.

- M1. (a) 자기 sample NLL이 조건마다 얼마나 변하나.
- M2. (C) − (B)를 (a)와 (b)에서 따로 본다. (C)의 (b)가 학습 전 값 아래로 갔나.
- M3. step 50과 100의 세 평가 NLL.

### 3.3 결과

학습 전 모델의 NLL은 새 분야 1.7455, (a) 자기 sample 3.9737, (b) TinyStories val 2.0116이다. 자기 sample의 sha256은 기록과 같았고, 세 조건은 seed마다 같은 새 분야 시작 위치 열을 썼다.

| 조건 | step | 새 분야(7.1장 앞부분) | (a) 자기 sample | (b) TinyStories val |
|---|---|---|---|---|
| 학습 전 | 0 | 1.7455 | 3.9737 | 2.0116 |
| (A) lr $10^{-4}$ | 50 | 1.5115 (1.5028~1.5166) | 4.0163 (4.0141~4.0198) | 2.0465 (2.0398~2.0526) |
| (A) lr $10^{-4}$ | 100 | 1.4760 (1.4714~1.4825) | 4.0220 (4.0197~4.0250) | 2.0513 (2.0461~2.0541) |
| (B) lr $10^{-3}$ | 50 | 1.6919 (1.6750~1.7206) | 4.6379 (4.5845~4.7379) | 2.5312 (2.4289~2.6104) |
| (B) lr $10^{-3}$ | 100 | 1.5611 (1.5424~1.5718) | 4.6174 (4.5914~4.6399) | 2.5184 (2.4380~2.5807) |
| (C) lr $10^{-3}$ + replay 2/8 | 50 | 1.7135 (1.6912~1.7321) | 4.6249 (4.6134~4.6341) | 1.9253 (1.9137~1.9332) |
| (C) lr $10^{-3}$ + replay 2/8 | 100 | 1.5763 (1.5592~1.5907) | 4.6046 (4.5949~4.6095) | 1.7802 (1.7769~1.7825) |

표: 세 평가 글의 token당 NLL(nat). seed 5~7의 평균이고, 괄호는 최솟값~최댓값이다. 학습 전 값은 seed와 관계없다. 첫 실행의 값이고, 같은 명령을 다시 돌리면 (A)는 거의 같고 (B)·(C)는 최대 0.0532 달랐다(§3.4).

![step 0·50·100의 세 평가 NLL](../figures/08-05-curves.svg)

그림: 첫 실행에서 ①은 새 분야(7.1장 앞부분), ②는 (a) 자기 sample, ③은 (b) TinyStories val의 NLL이다. 점은 세 seed의 평균, 검은 세로 선은 최솟값~최댓값이다. 세 조건의 점이 겹치지 않게 가로로 조금씩 옮겼다. 세 그림의 세로축 범위가 다르다.

![step 100에서 새 분야 NLL 변화와 자기 sample NLL 변화](../figures/08-05-tradeoff.svg)

그림: 첫 실행의 step 100에서 학습 전과의 차이. 가로는 새 분야, 세로는 (a) 자기 sample이고, 점 하나가 seed 하나다. 왼쪽 아래일수록 새 분야를 많이 맞히면서 자기 sample을 덜 잃었다.

### 3.4 판정과 읽는 법

두 가설은 모두 성립했다.

| seed | (A) − 학습 전, 새 분야 | (B) − (A), 새 분야 | (C) − (B), 새 분야 | (C) − (B), (a) | (C) − (B), (b) | (C) − 학습 전, (b) |
|---|---|---|---|---|---|---|
| 5 | −0.2714 | +0.0951 | +0.0215 | −0.0304 | −0.7541 | −0.2291 |
| 6 | −0.2741 | +0.0710 | +0.0168 | +0.0036 | −0.6611 | −0.2347 |
| 7 | −0.2630 | +0.0894 | +0.0072 | −0.0117 | −0.7995 | −0.2303 |

표: step 100의 NLL 차이(nat). 반올림 전 값으로 뺐다.

- H1 성립. (A)의 새 분야 NLL은 세 seed 모두 학습 전보다 0.2630~0.2741 낮았다.
- H2 성립. (B)의 새 분야 NLL은 세 seed 모두 (A)보다 0.0710~0.0951 높았다.
- M1. (a) 자기 sample NLL은 (A)에서 +0.0460~+0.0513, (B)에서 +0.6176~+0.6661, (C)에서 +0.6212~+0.6357 올랐다. learning rate가 10배인 (B)의 평균 상승은 (A)의 약 13배다(첫 실행 13.3배, 둘째 실행 12.8배).
- M2. (C) − (B)는 (a)에서 −0.0304~+0.0036으로 부호가 seed마다 달랐고, (b)에서 −0.6611~−0.7995였다. (C)의 (b)는 세 seed 모두 학습 전보다 0.2291~0.2347 낮아졌다. 새 분야는 (C)가 (B)보다 0.0072~0.0215 높았다.
- M3. (A)는 step 100까지 내려간 새 분야 NLL의 약 87%를 step 50에 이미 내려갔다. (B)는 step 50에 (a)가 이미 +0.6642 올랐는데 새 분야는 0.0536만 내려갔고, 나머지는 뒤 50 step에 내려갔다. step 50의 learning rate는 최대의 약 0.60배이고 step 100에서는 거의 0이다.

**읽는 법.**

- 이 설정에서는 learning rate를 10배로 키우자 새 분야도 덜 낮추고 자기 sample NLL은 크게 올랐다. 새 분야를 얻는 쪽과 잃는 쪽이 함께 나빠졌으므로, 이 범위에서는 learning rate를 키우면 forgetting이 커지는 대신 새 분야를 더 맞히는 관계가 보이지 않았다. 원인은 가르지 않았다. 학습 길이·warmup·최대 learning rate를 더 바꾼 비교는 하지 않았다.
- (A)에서도 (a)와 (b)는 조금 올랐다. 작은 learning rate에서도 forgetting은 0이 아니다. 다만 (a)의 상승은 (B)보다 훨씬 작았다(M1).
- (C)는 (b)를 학습 전 아래로 내렸지만 (a)의 상승은 거의 줄이지 않았다((C) − (B)의 (a)는 실행 사이 차이와 크기가 같다, 아래). TinyStories는 SmolLM2가 밝힌 학습 데이터에 없으므로, (b)가 내려간 것은 원래 능력을 지킨 것이 아니라 replay distribution을 배운 것이다(§5.3). 원래 학습 글을 replay한 Ibrahim 등의 결과(§5.2)와 같은 실험이 아니다.
- (C)의 새 분야는 두 실행의 여섯 쌍 모두 (B)보다 높았다. 새 분야 token이 25% 적은 것과 맞는 방향이지만, 그 크기는 실행 사이의 차이와 같아 이 실험으로 가를 수 없다(아래).
- 범위는 135M 모델 하나, 100 step(409,600 token), seed 3개, replay 원천 하나와 비율 하나다. 새 분야 평가는 7부를 이어 붙인 글의 맨 앞 16,385 token(7.1장 앞부분)뿐이다. 같은 명령을 새 프로세스로 한 번 더 돌리자 데이터·자기 sample·학습 전 NLL·시작 위치 열은 같았고, (A)는 한 칸의 마지막 자리만 달랐다. learning rate $10^{-3}$인 (B)·(C)는 seed와 시작 위치 열이 같은데도 NLL이 달랐고, 그 차이는 최대 새 분야 0.0167, (a) 0.0532, (b) 0.0353이었다. MPS에서 왜 달라지는지는 확인하지 않았다. 두 실행을 합치면 (C) − (B)는 새 분야에서 +0.0071~+0.0382, (a)에서 −0.0304~+0.0558이어서, 실행 사이의 차이와 크기가 같다. 그 두 비교는 이 실험으로 가를 수 없다. H1·H2의 판정은 두 실행에서 같았다. §3.3과 이 절의 표·그림·목록 값은 첫 실행의 것이다.

## 4. 언제 필요한가

### 4.1 분야 글은 많고 label은 적을 때

Gururangan 등은 네 분야(생의학 논문, 컴퓨터 과학 논문, 뉴스, 리뷰)의 classification(분류) task 여덟 개에서 DAPT와 TAPT를 비교했다 [@Gururangan2020]. baseline(기준선)은 공개된 RoBERTa-base를 task마다 fine-tuning만 한 것이다 [@Gururangan2020]. DAPT는 네 분야 모두에서 그 baseline보다 나았다. 예를 들어 CS 분야의 ACL-ARC는 63.0에서 75.4로, BioMed 분야의 ChemProt는 81.9에서 84.2로 올랐다 [@Gururangan2020]. 값은 seed 5개 평균의 test F1 score(F1 점수)이고, ChemProt·RCT는 micro average(마이크로 평균), 나머지 task는 macro average(매크로 평균)로 냈다 [@Gururangan2020]. task label이 5K개 이하이고 따로 쓸 label 없는 데이터도 없는 task를 저자들은 low-resource로 둔다 [@Gururangan2020]. DAPT가 baseline보다 나은 양상은 label이 그보다 많은 high-resource task와 low-resource task에서 같았다 [@Gururangan2020]. DAPT 뒤에 TAPT를 하는 조합이 모든 task에서 가장 좋거나 그와 같았다(Hyperpartisan은 TAPT와 standard deviation(표준편차) 안) [@Gururangan2020].

분야가 맞아야 한다. 관계없는 분야로 DAPT한 모델은 대개 RoBERTa보다도 나빴고, 저자들은 분야 관련성을 따지지 않고 데이터만 더 보이는 것은 대개 해롭다고 결론짓는다 [@Gururangan2020]. SciERC와 ACL-ARC는 예외로 조금 나았다 [@Gururangan2020]. 여기까지는 DAPT 분야가 task 분야와 맞는가였다. 다른 거리는 DAPT 분야가 RoBERTa의 pre-training 분야와 얼마나 먼가이다. 분야마다 상위 단어의 겹침을 보면, RoBERTa의 pre-training 분야와 덜 닮은 CS·BioMed일수록 DAPT로 얻을 여지가 크다고 저자들은 본다 [@Gururangan2020]. 저자들은 수억 parameter 모델도 한 분야 글의 복잡함조차 다 담지 못한다고 결론에서 말한다 [@Gururangan2020].

비용도 따진다. 저자들은 RCT의 학습 데이터에서 label 500개만 남기고 나머지를 label 없는 글로 둔 RCT-500으로 low-resource 설정을 흉내 냈다 [@Gururangan2020]. 따로 쓸 label 없는 글이 있다는 점에서 위 정의의 low-resource와 다르다. 이 설정에서 TAPT는 DAPT보다 학습이 약 60배 빠르고, DAPT의 저장 요구량은 TAPT의 5.8M배다 [@Gururangan2020]. 분야 language model을 training from scratch(처음부터 학습)한 연구와 달리 이미 강한 language model을 이어 pre-training하므로 비용 면에서 낫다고 저자들은 말한다 [@Gururangan2020].

### 4.2 code 분야: Code Llama

Llama 2는 2T token의 글로 학습했고, 그 가운데 code는 80B token(4%)뿐이었다 [@Roziere2023]. Code Llama는 모든 모델을 Llama 2 weight로 초기화해 code 위주 데이터 500B token으로 학습했다(70B만 1T token) [@Roziere2023]. 데이터는 code 85%, code 관련 자연어 8%, 자연어 7%이고, 자연어 이해 능력을 지키도록 일부 batch를 자연어 dataset에서 뽑았다 [@Roziere2023]. 학습은 AdamW($\beta_1 = 0.9$, $\beta_2 = 0.95$), warmup 1,000 step의 cosine schedule, 최대의 1/30로 끝나는 learning rate, 4,096-token sequence(시퀀스)로 batch 4M token이다 [@Roziere2023].

이어 학습이 training from scratch보다 나았다. 같은 data mixture(데이터 혼합)로 training from scratch한 7B 모델은 학습이 끝났을 때의 loss가 Code Llama 7B의 학습 절반쯤, 곧 240B token을 덜 본 때의 loss와 같았고 그 차이는 갈수록 커졌다 [@Roziere2023]. 이것은 학습 loss로 비교한 것이다. Python code 생성 benchmark(벤치마크)에서는 Llama 2 70B가 Code Llama 7B와 대략 같은 수준이었다 [@Roziere2023].

### 4.3 다른 길과 비교

| 길 | 쓰는 데이터 | 드는 계산 | 출처가 보고한 것 |
|---|---|---|---|
| fine-tuning만 | task의 label 있는 데이터 | 셋 가운데 가장 적다 | Gururangan 등의 baseline. 네 분야 모두에서 DAPT보다 낮았다 [@Gururangan2020] |
| continual pre-training 뒤 fine-tuning | 분야의 label 없는 글 + task label | 분야 글을 지나는 계산(DAPT는 분야 dataset 한 번) | DAPT와 DAPT + TAPT가 나았다. 원래 쪽 표본의 loss는 올랐다 [@Gururangan2020] |
| training from scratch | 분야 글(+ 일반 글) 전부 | 가장 크다 | 같은 혼합으로 training from scratch한 7B의 학습 loss가 Code Llama 7B보다 뒤처졌다 [@Roziere2023] |

표: 분야 모델을 얻는 세 길. 계산 칸은 같은 모델 크기에서의 상대 비교다.

이어 학습으로 training from scratch와 같은 결과를 낼 수도 있다. Ibrahim 등은 learning rate를 다시 올렸다 줄이는 re-warming·re-decaying(§5.1)과 이전 데이터 replay의 단순한 조합만으로, 모든 데이터를 합쳐 처음부터 다시 학습한 것과 같은 최종 loss와 benchmark 평균을 냈다 [@Ibrahim2024]. 405M 모델에서는 Pile로 학습한 뒤 SlimPajama로 옮기는 약한 변화와 독일어로 옮기는 강한 변화를 함께 쟀다 [@Ibrahim2024]. 정리하면 이 장은 세 조건이 겹칠 때를 continual pre-training을 쓸 자리로 본다. 분야 글이 많고, 원래 모델이 그 분야를 잘 맞히지 못하며, task label은 적다. 세 조건은 꼭 넘어야 할 문턱이 아니다. Gururangan 등의 DAPT는 label이 많은 high-resource task 넷 가운데 셋에서도 baseline보다 나았다 [@Gururangan2020]. 거꾸로 하나라도 빠지면 fine-tuning만으로 충분한 경우가 있다. 나머지 하나인 AGNews는 RoBERTa의 pre-training 분야와 단어가 많이 겹치는 News 분야의 task이고 label이 115,000개인데, DAPT 전후 F1이 93.9로 같았다 [@Gururangan2020].

## 5. 무엇을 조심하나

### 5.1 learning rate: 다시 올리고 다시 줄인다

Ibrahim 등의 가설은 이렇다. 성능 좋은 공개 large language model(LLM, 대규모 언어 모델)은 대부분 학습 끝에 learning rate를 작은 값으로 줄여 두므로, 새 데이터에 맞추려면 learning rate를 다시 올렸다가 다시 줄여야 한다 [@Ibrahim2024]. 저자들이 정리한 경험 규칙은 다음과 같다. pre-training에서 cosine으로 줄였다면 $O(\eta_{\max})$로 다시 올렸다가 $O(\eta_{\min})$으로 다시 줄이는 편이 작은 learning rate로 계속하는 것보다 새 데이터에 더 잘 맞춘다 [@Ibrahim2024]. $\eta_{\max}$·$\eta_{\min}$은 처음 dataset으로 pre-training할 때 cosine으로 줄인 learning rate의 최대·최소값이다 [@Ibrahim2024]. 최대 learning rate를 낮추면 forgetting이 줄고 높이면 새 데이터에 더 맞춰진다 [@Ibrahim2024]. 다시 올리는 것을 re-warming, 다시 줄이는 것을 re-decaying이라 부른다.

Gupta 등은 Pile(300B token)로 pre-training한 Pythia 410M을 SlimPajama(297B token)로 linear warmup + cosine decay로 이어 학습하고 validation perplexity로 쟀다 [@Gupta2023]. replay는 쓰지 않고 Pile로 학습한 tokenizer를 그대로 썼다 [@Gupta2023]. 최대 learning rate는 $\{1.5, 3, 6\} \times 10^{-4}$이고 cosine으로 최대의 0.1배까지 줄였다 [@Gupta2023]. 결과는 셋이다.

- learning rate를 다시 올리면 처음에는 upstream·downstream loss가 함께 오르지만, 길게 보면 downstream 성능이 나아져 training from scratch한 모델보다 낫다 [@Gupta2023]. 같은 Pile로 다시 올려도 loss가 올랐으므로, 저자들은 distribution shift(분포 변화)만이 아니라 learning rate re-warming 자체가 성능 저하의 큰 원인이라고 본다 [@Gupta2023].
- 최대 learning rate를 키우면 downstream(SlimPajama)에 더 맞춰지고, 작게 하면 upstream(Pile) 성능을 더 지킨다 [@Gupta2023]. 작은 고정 learning rate($3 \times 10^{-5}$)로 학습하고 early stopping(조기 종료)하는 것은 upstream 성능을 지키며 새 distribution에 맞추는 경제적인 방법이라고 적는다 [@Gupta2023].
- warmup 길이(0%·0.5%·1%·2%)는 두 validation loss에 뚜렷한 영향이 없었다 [@Gupta2023]. 다만 warmup 없이 최대 learning rate로 바로 시작하면 처음 몇 step에 loss가 튀었다 [@Gupta2023].

Ibrahim 등도 같은 방향을 보고한다. re-warm·re-decay하는 모델 사이에서 다시 올리는 최대 learning rate가 크면 forgetting과 새 데이터 쪽 개선이 함께 늘고 작으면 반대였고, pre-training의 $\eta_{\min}$으로 계속하는 고정 learning rate baseline은 forgetting이 가장 적었다 [@Ibrahim2024]. linear warmup 길이는 forgetting과 새 데이터 쪽 개선에 영향이 없어 보이지만 초반의 일시적인 loss spike는 막을 수 있다 [@Ibrahim2024]. 저자들은 warmup이 없으면 새 distribution의 잡음이 많은 gradient와 초기화한 optimizer 상태가 큰 초기 learning rate와 겹쳐 spike가 생긴다고 설명한다 [@Ibrahim2024]. §1.2의 블록이 보인 것, 곧 새 Adam의 첫 step이 block weight의 거의 모두를 learning rate만큼 미는 일이 그 겹침의 한 부분이다. 크기에 대해서는 다른 보고도 있다. Code Llama는 이어 학습 단계에 pre-training보다 낮은 learning rate를 쓰는 관례와 달리 Llama 2 base의 원래 learning rate를 유지할 때 가장 좋았고, 13B·34B·70B에 $3 \times 10^{-4}$·$1.5 \times 10^{-4}$·$1.5 \times 10^{-4}$를 썼다 [@Roziere2023].

조건을 함께 읽는다. Ibrahim 등은 결과가 LLM이 dataset $D_0, D_1, \dots$을 차례로 pre-training하고 각 dataset이 100B token 이상인 설정에 적용된다고 밝힌다 [@Ibrahim2024]. Gupta 등의 두 데이터도 수백 B token이다 [@Gupta2023]. Gupta 등은 upstream과 downstream 데이터가 겹칠 만큼 비슷해서, language model을 새 분야에 맞추는 domain adaptation pre-training(Gururangan 등의 DAPT 같은)처럼 distribution shift가 다른 설정에는 결과가 들어맞지 않을 수 있다고 한계를 밝힌다 [@Gupta2023]. §3의 실험은 135M 모델, 100 step, 언어까지 다른 분야이고, 두 learning rate가 모두 SmolLM2-135M의 pre-training learning rate $3.0 \times 10^{-3}$ [@Allal2025]보다 작다. 그 실험에서 큰 learning rate가 새 분야도 덜 낮춘 것을 출처의 결과와 맞서는 증거로 읽지 않는다.

### 5.2 replay: 원래 분야 글을 섞는다

Ibrahim 등은 405M 모델에서 replay 비율을 바꿔 가며 두 validation loss를 쟀다.

| replay 비율 | 독일어로: Pile val | 독일어로: 독일어 val | SlimPajama로: Pile val |
|---|---|---|---|
| 0% | 3.56 | 1.11 | 2.44 |
| 0.5% | — | — | 2.27 |
| 1% | 2.83 | 1.12 | 2.26 |
| 5% | 2.57 | 1.12 | 2.23 |
| 10% | 2.46 | 1.13 | 2.21 |
| 25% | 2.33 | 1.16 | — |
| 50% | 2.24 | 1.22 | 2.16 |
| 합친 데이터로 처음부터 | 2.26 | 1.25 | 2.17 |

표: 405M 모델을 Pile 300B token으로 학습한 뒤 독일어 200B token 또는 SlimPajama 300B token으로 이어 학습한 최종 validation loss [@Ibrahim2024]. —는 그 변화에서 쓰지 않은 비율이다. SlimPajama로 이어 학습한 모델의 SlimPajama validation loss는 2.50~2.54였다(처음부터 2.53) [@Ibrahim2024].

두 변화에 모두 둔 가장 작은 비율인 1% replay도 replay가 없는 기준보다 Pile forgetting을 크게 줄였다 [@Ibrahim2024]. 독일어 쪽에서는 Pile val이 3.56에서 2.83으로 0.73 내려갔고 독일어 val은 1.11에서 1.12로 거의 그대로였다. 1%·5%·10% replay는 새 데이터 쪽 loss에 거의 영향이 없었고, 50%에서는 새 데이터에 눈에 띄게 덜 맞춰졌다 [@Ibrahim2024]. 강한 변화(독일어)는 같은 정도로 forgetting을 줄이는 데 replay가 더 필요했다 [@Ibrahim2024]. 저자들은 replay 비율의 차이가 학습 초반에 드러나므로 작은 token 예산으로 여러 비율을 시험해 보라고 권한다 [@Ibrahim2024]. Code Llama도 일반 code·언어 능력이 떨어지지 않도록 Instruct 모델을 학습할 때 code dataset(6%)과 자연어 dataset(2%)을 조금 섞었다 [@Roziere2023].

replay에는 원래 분야의 글이 있어야 한다. 학습 데이터가 weight와 함께 공개되지 않으면 쓸 수 없다. 이전 sample이 없을 때의 대안으로 pseudo rehearsal이 있다. De Lange 등의 개관은 이것을 얕은 neural network(신경망)를 쓴 초기 연구의 전략으로 소개하는데, 이전 모델에 무작위 입력을 넣은 출력으로 이전 task의 sample을 근사한다 [@DeLange2021]. §3의 자기 sample은 이것과 다르다. 무작위 입력이 아니라 모델이 생성한 글이고, 학습에 섞지 않고 평가에만 쓴다. §3의 (C)가 섞은 TinyStories도 SmolLM2가 밝힌 학습 데이터에 없다. (C)는 원래 분야를 되돌려 보이는 replay라기보다 다른 영어 distribution을 함께 섞는 실험이다.

### 5.3 무엇으로 forgetting을 재나

원래 분야의 성능은 그 분야를 대표하는 글이나 task로 잰다. 원래 학습 글이 없으면 proxy를 고른다. Gururangan 등은 RoBERTa 학습 corpus와 비슷한 출처의 표본으로 쟀다(§2.1). 고를 때 두 가지를 본다. 새 분야와 겹치는 proxy는 새 분야를 배우면 함께 좋아져서 forgetting을 가린다. replay와 같은 distribution의 proxy는 replay를 배우면 좋아져서, 원래 능력을 지켰는지가 아니라 replay distribution을 배웠는지를 잰다. §3은 그래서 (a)와 (b)를 따로 읽었다.

평가 글이 새 분야 학습 글에 이미 들어 있으면 새 분야의 이득도 부풀려진다. 평가 데이터가 학습 데이터에 들어가 있는 contamination(오염)은 [7.4장 §3.4](../part07-language-models/07-04-language-model-evaluation.md#34-평가-글과-contamination)에서 보았고, 학습 데이터에서 평가 문항을 거르는 일은 [8.4장 §2.3](08-04-pretraining-data.md#23-거르기가-빼는-것)에서 보았다. 분야 글과 그 분야의 평가 글은 같은 출처에서 올 수 있다. §3은 7부를 평가에, 1~6부를 학습에 두었고, 두 쪽의 같은 문단은 [8.4장 §3.5](08-04-pretraining-data.md#35-이-책-코드의-사본)에서 재 보았다. 7부의 40자 이상 문단 735개 가운데 1~6부에 글자까지 같은 것은 9개(byte 0.18%)였고, 모두 코드 블록이었다.

> **주의** forgetting의 크기는 무엇으로 재느냐에 달려 있다. proxy의 출처와 새 분야·replay와의 겹침을 결과와 함께 적는다.

## 6. 긴 문맥으로 늘리는 학습

### 6.1 위치를 줄인 뒤 왜 더 학습하나

[7.5장 §7.2](../part07-language-models/07-05-modern-llm-architecture.md#72-구조로-다루는-방법들)에서 position interpolation(PI, 위치 보간)은 입력 위치를 원래 context window 크기에 맞게 선형으로 줄였다. 그 절에는 fine-tuning 1,000 step 이내로 window를 늘렸다는 보고와, 더 긴 window로 그냥 fine-tuning한 모델은 effective context window가 조금만 늘었다는 보고가 있다. 학습 없이 config 길이의 두 배를 넣어 본 측정은 [7.5장 §7.3](../part07-language-models/07-05-modern-llm-architecture.md#73-실험-smollm2에-config-길이의-두-배를-넣기)에 있다. 이 절은 그 fine-tuning이 무엇이고 왜 필요한지를 본다. 이 장은 문맥 늘리기를 따로 재지 않는다.

PI로 늘린 모델은 늘린 window 크기에서 Pile 같은 pre-training corpus로 next-token prediction을 써서 더 학습한다 [@Chen2023]. 데이터와 objective가 pre-training과 같으니 continual pre-training이다. 학습 설정은 다음과 같다. AdamW($\beta_1 = 0.9$, $\beta_2 = 0.95$), 최대 learning rate의 10%에서 시작하는 20 step linear warmup, learning rate $2 \times 10^{-5}$(7B·13B)·$10^{-5}$(33B·65B), weight decay 0이다 [@Chen2023]. PI는 1,000 step, 비교한 직접 fine-tuning은 10,000 step 학습했다 [@Chen2023].

왜 학습이 필요한가. PI는 이웃한 정수 위치 사이를 interpolation(보간)하므로 RoPE의 회전을 정수가 아닌 위치에서 계산한다 [@Chen2023]. pre-training은 정수 위치만 보였다. 저자들은 interpolation한 attention score의 상한이 extrapolation(외삽)보다 훨씬 작아 안정적이므로, 모델이 interpolation한 위치에 맞춰 가기 쉽다고 말한다 [@Chen2023]. 맞춰 가기 쉽다는 것이지 학습이 필요 없다는 것은 아니다.

[7.5장 §4.1](../part07-language-models/07-05-modern-llm-architecture.md#41-위치가-상대-위치로만-점수에-들어가게)의 식으로 보면 무엇이 바뀌었는지 보인다. RoPE에서 위치 $m$의 query(쿼리)와 위치 $n$의 key(키)의 점수는 다음과 같다.

$$\mathbf{x}_m^\top \mathbf{W}_q^\top \mathbf{R}_{n-m} \mathbf{W}_k \mathbf{x}_n$$

$\mathbf{x}_m$·$\mathbf{x}_n$은 두 위치의 입력 vector(벡터), $\mathbf{W}_q$·$\mathbf{W}_k$는 query·key를 만드는 weight, $\mathbf{R}_{n-m}$은 두 위치의 차이 $n - m$만큼 돌리는 회전 matrix다. 점수는 그 회전에 달려 있다. PI는 원래 window $L$을 $L'$으로 늘릴 때 모든 위치에 $L/L'$을 곱하므로, 바로 옆 token도 $\mathbf{R}_{L/L'}$만큼만 돈다. 학습 때는 한 칸 차이가 늘 $\mathbf{R}_1$이었다. 같은 거리의 token 쌍이 학습 때와 다른 회전을 받으니 점수도 달라진다. $\mathbf{W}_q$·$\mathbf{W}_k$와 그 뒤의 weight는 $\mathbf{R}_1$ 간격에서 나온 점수에 맞춰 학습되었으므로, 바뀐 점수에는 맞춰져 있지 않다. 늘린 길이의 글로 이어 학습하면 모델 전체가 이 새 간격에 맞춰진다. Chen 등도 PI 뒤 full fine-tuning(전체 파인튜닝)으로 모든 weight를 학습했다 [@Chen2023]. 어느 weight가 얼마나 바뀌는지는 이 장의 출처가 재지 않았다. Peng 등은 PI로 늘린 뒤 짧은 context의 perplexity가 조금 오르는 것이 고주파 정보의 손실과 관련될 수 있다는 가설을 둔다 [@Peng2023].

얼마나 학습하면 되나. 저자들은 PI 뒤 fine-tuning이 수만~수십만 개의 예면 되고 어떤 예를 고르는지에 민감하지 않다고 적는다 [@Chen2023]. 모델이 새 지식을 얻는 것이 아니라 좋은 초기값에서 새 context window에 맞춰 가기 때문일 수 있다고 본다 [@Chen2023]. PI로 16,384까지 늘린 LLaMA 7B는 평가 window를 2,048에서 16,384로 넓히자 perplexity가 PG19에서 0.28, Proof-pile에서 0.5 내려갔다 [@Chen2023]. 직접 fine-tuning으로 늘린 모델은 더 긴 window에서 perplexity가 나빠지거나(최대 +0.48) 조금만 좋아졌다(최대 −0.12) [@Chen2023]. PI fine-tuning은 200 step에서 이미 원래 모델이 2,048 window에서 낸 perplexity보다 낮아졌고 1,000 step까지 꾸준히 나아졌다 [@Chen2023]. YaRN은 원래 pre-training 데이터의 약 0.1% 미만으로 fine-tuning해 context window를 늘린다고 보고한다 [@Peng2023].

### 6.2 RoPE의 밑을 키우고 긴 글로 이어 학습한다

위치를 줄이는 대신 RoPE의 밑 $b$를 키울 수도 있다. [7.5장 §4.1](../part07-language-models/07-05-modern-llm-architecture.md#41-위치가-상대-위치로만-점수에-들어가게)에서 차원 쌍 $i$는 위치 하나마다 $\theta_i = b^{-2i/d_h}$만큼 돌았고($d_h$는 head 하나의 차원), 밑은 모델마다 달랐다([7.5장 §4.2](../part07-language-models/07-05-modern-llm-architecture.md#42-두-가지-꼴과-밑)). $b$를 키우면 $i > 0$인 쌍이 모두 더 느리게 돌아, 같은 거리에서 회전각이 작아진다.

- **Code Llama의 long context fine-tuning(LCFT).** Llama 2와 첫 code 학습의 4,096 token 대신 16,384 token sequence를 보인다 [@Roziere2023]. Chen 등처럼 주파수를 선형으로 줄이는 대신 RoPE의 밑 $b$(Code Llama 논문이 base period $\theta$라 부르는 값)를 10,000에서 1,000,000으로 키웠고, 최대 100,000 token sequence에서도 안정적이었다고 보고한다 [@Roziere2023]. learning rate $2 \times 10^{-5}$, batch 2M token(7B·13B), 기본 10,000 gradient step이다 [@Roziere2023]. 13B면 약 20B token이고, 3,000 step으로 줄인 7B는 약 6B token이다. 긴 sequence 학습을 이 단계로 한정해 학습 비용을 크게 늘리지 않고 긴 거리 능력을 얻는다 [@Roziere2023].
- **Xiong 등의 긴 문맥 continual pre-training.** Llama 2에서 더 긴 training sequence와 긴 글을 upsample한 데이터로 continual pre-training해 effective context window가 최대 32,768 token인 모델을 만들었다 [@Xiong2024]. batch당 token 수는 Llama 2와 같게 두고 sequence를 늘려 모두 400B token, 100,000 step 이어 학습했다 [@Xiong2024]. learning rate는 7B·13B가 $2 \times 10^{-5}$에 warmup 2,000 step의 cosine schedule이고, 34B·70B는 더 작은 $10^{-5}$다 [@Xiong2024]. 구조는 거의 그대로 두고 더 먼 곳을 보는 데 필요한 RoPE 설정만 고쳤다 [@Xiong2024]. RoPE의 밑 $b$를 10,000에서 500,000으로 키워(RoPE with adjusted base frequency, RoPE ABF) $i > 0$인 쌍의 회전각을 줄이고, 먼 token일수록 attention score가 줄어드는 long-term decay([7.5장 §4.1](../part07-language-models/07-05-modern-llm-architecture.md#41-위치가-상대-위치로만-점수에-들어가게))를 약하게 했다 [@Xiong2024].

Xiong 등의 ablation(제거 실험)은 데이터와 비용도 본다. pre-training 데이터에 긴 글이 많은 것 자체가 강한 성능의 열쇠는 아니었고 [@Xiong2024], 긴 문맥 continual pre-training에서는 글의 길이보다 데이터 품질이 더 중요한 경우가 많았다 [@Xiong2024]. 7B를 처음부터 32,768 길이로 학습한 것과 4,096으로 시작해 20%·40%·80% 지점에서 32,768로 바꾼 것을 비교하면, 짧은 문맥 모델에서 이어 학습해 floating point operations(FLOPs)를 약 40% 아끼고 성능 손실은 거의 없었다 [@Xiong2024]. 저자들은 긴 문맥 continual pre-training이 처음부터 긴 sequence로 pre-training하는 것보다 효율적이고 효과는 비슷하다고 보고한다 [@Xiong2024]. 작은 모델의 예도 있다. [7.5장 §7.1](../part07-language-models/07-05-modern-llm-architecture.md#71-길이를-막는-셋)에서 본 SmolLM2-1.7B의 문맥 늘리기(2k → 8k)는 stage 4의 중간 checkpoint에서 RoPE 값 130k로 이어 학습했고, 혼합에 8k token 이상의 긴 문서를 40%(DCLM 10%, FineWeb-Edu 10%, Dolma books 20%) 넣었다 [@Allal2025].

| 방법 | 위치에서 바꾸는 것 | 이어 학습 | 출처 |
|---|---|---|---|
| PI | 위치 index를 $L/L'$배 | 늘린 window, Pile 등, 1,000 step | [@Chen2023] |
| RoPE 밑 키우기(LCFT) | 밑 10,000 → 1,000,000 | 16,384 token sequence, 기본 10,000 step | [@Roziere2023] |
| RoPE ABF | 밑 10,000 → 500,000 | 긴 글을 upsample, 400B token | [@Xiong2024] |

표: 학습으로 context window를 늘린 세 사례. 셋 모두 RoPE의 위치나 밑을 바꾼 뒤 next-token prediction으로 이어 학습한다.

> **핵심** 위치를 줄이든 밑을 키우든, 모델은 학습 때 보지 못한 회전 간격을 받는다. 늘린 길이의 글로 모델 전체를 그 간격에 맞춰 이어 학습하는 것이 continual pre-training이다.

## 7. 설계 비교와 범위

### 7.1 설계 비교표

| 방법 | 데이터 | 바꾸는 것 | 위험 |
|---|---|---|---|
| continual pre-training(DAPT) | 분야의 label 없는 글 | 모든 weight | 원래 분야의 forgetting(§2.1). 관계없는 분야면 오히려 나빠진다(§4.1) |
| TAPT | task training set의 글 | 모든 weight | task 글이 작아 여러 epoch을 돈다. 분야 전체를 덮지 못한다 |
| re-warming·re-decaying | DAPT 행과 같다 | learning rate schedule | 다시 올리는 동안 loss가 오른다. 최대 learning rate가 크면 forgetting도 크다(§5.1) |
| replay | 분야 글 + 원래 분야 글 | 섞는 비율 | 원래 글이 있어야 한다. 비율이 크면 새 분야를 덜 맞힌다(§5.2) |
| 문맥 늘리기 | 늘린 길이의 글 | 모든 weight + RoPE 설정 | 짧은 context의 perplexity가 조금 나빠질 수 있다(§6.1) |
| vocabulary 늘리기 | 새 token이 든 글 | embedding·LM head의 새 행 + 모든 weight | 새 행은 학습 전까지 의미가 없다([7.1장 §7.2](../part07-language-models/07-01-tokenization.md#72-규칙을-바꾸는-것과-token을-덧붙이는-것)) |

### 7.2 논문이 보고한 결과와 그 조건

| 결과 | 조건 | 출처 |
|---|---|---|
| DAPT가 fine-tuning만 한 baseline보다 네 분야에서 나았다. DAPT + TAPT가 가장 좋거나 그와 같았다 | RoBERTa-base, 분야 2.11B~8.10B token, 12.5K step, classification task 여덟 개 | [@Gururangan2020] |
| 관계없는 분야로 DAPT하면 대개 baseline보다 나빴다 | 같다 | [@Gururangan2020] |
| re-warming은 처음에 loss를 올리지만 길게 보면 training from scratch보다 낫다 | Pythia 410M, Pile 300B → SlimPajama 297B, replay 없음 | [@Gupta2023] |
| 최대 learning rate가 클수록 새 데이터 쪽 개선도 forgetting도 크다 | 410M·405M, 다시 올리는 최대 learning rate $1.5$~$6 \times 10^{-4}$ | [@Gupta2023; @Ibrahim2024] |
| 1% replay로도 forgetting이 크게 준다. 50%는 새 데이터 쪽 개선을 줄인다 | 405M, 약한 변화와 강한 변화, 100B token 이상 | [@Ibrahim2024] |
| re-warm·re-decay + replay가 합친 데이터로 training from scratch한 것과 같다 | 405M, Pile → SlimPajama·독일어, 최종 loss와 LM benchmark 평균 | [@Ibrahim2024] |
| training from scratch한 7B가 Code Llama 7B의 학습 절반 때 loss에 머물렀다 | 같은 code 혼합, 학습 loss | [@Roziere2023] |
| PI로 16,384까지 늘린 모델은 평가 window를 2,048에서 16,384로 넓히면 perplexity가 내려갔다 | LLaMA 7B, PG19·Proof-pile | [@Chen2023] |
| 짧은 문맥에서 긴 문맥으로 이어 학습해 약 40% FLOPs를 아낀다 | 7B, 4,096에서 32,768로 | [@Xiong2024] |

### 7.3 PyTorch로 보인 범위와 출처로만 다룬 범위

| 범위 | 이 장에서 |
|---|---|
| 새 optimizer의 첫 step이 이미 학습한 weight를 얼마나 움직이나 | SmolLM2-135M, CPU(§1.2) |
| tokenizer를 바꾸지 않을 때 token당 NLL과 bits per byte | 문장 두 개, CPU(§2.2) |
| learning rate 두 값과 replay 2/8의 100 step continual pre-training | SmolLM2-135M, 이 책 원고, seed 3개, MPS(§3) |
| compute-equivalent replay의 batch 만들기 | 작은 token 열(§3.2) |
| 수백 B token의 re-warming·re-decaying과 replay 비율 | 출처로만(§5.1·§5.2) |
| 분류 task에서 DAPT·TAPT의 효과 | 출처로만(§4.1) |
| code 분야 continual pre-training | 출처로만(§4.2) |
| 학습으로 context window 늘리기 | 출처로만(§6). 학습 없는 측정은 [7.5장 §7.3](../part07-language-models/07-05-modern-llm-architecture.md#73-실험-smollm2에-config-길이의-두-배를-넣기) |

## 구조와의 연결

학습 방법을 다루는 장은 이 절에서 세 물음에 답한다. 어떤 구조의 성질 때문에 그 방법이 가능한가, 그 방법이 왜 필요한가, 학습이 어느 weight를 바꾸고 무엇을 그대로 두나.

**어떤 성질 때문에 가능한가.** objective·구조·tokenizer가 pre-training과 같아서 그 학습을 그대로 이어 돌릴 수 있다. 새 분야 글도 같은 tokenizer로 같은 vocabulary의 id가 되고, 같은 loss로 학습한다. 분야마다 따로 둔 parameter는 없다. 모든 위치가 같은 block weight를 쓰고([5.6장 §2.2](../part05-architectures/05-06-transformer.md#22-위치마다-같은-weight)), 같은 LM head로 다음 token의 확률을 낸다. 입력 embedding은 token마다 자기 행을 쓰지만([5.4장 §2.2](../part05-architectures/05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)), SmolLM2에서는 그 matrix가 LM head이기도 해서 모든 행에 LM head 쪽 gradient가 닿는다([5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying), §1.2). 그래서 새 분야 글의 gradient가 원래 분야를 맡던 바로 그 weight를 바꾼다([3.10장 §4.4](../part03-ml-basics/03-10-other-learning-paradigms.md#44-왜-잊나-같은-weight를-덮어쓴다)). Kirkpatrick 등도 catastrophic forgetting을 task를 차례로 학습할 때 task A에 중요한 weight가 task B의 objective에 맞게 바뀌어 생기는 일로 설명한다 [@Kirkpatrick2017]. 새 분야로 옮겨 가는 것과 forgetting은 같은 성질의 두 얼굴이다. §1.2에서 한 step이 block의 거의 모든 원소를 움직인 것, §3에서 새 분야 NLL을 낮춘 학습이 자기 sample NLL을 함께 올린 것이 이 성질을 보인다.

**왜 필요한가: 앞 단계만으로 무엇이 모자라나.** 처음 pre-training의 혼합([8.4장 §5](08-04-pretraining-data.md#5-혼합-비율))이 그 분야를 적게 담았으면, 그 분야 token의 확률을 정하는 weight는 그 분야에 덜 맞춰져 있다. 혼합 비율은 분야별 평균 loss의 무게였다. Llama 2의 학습 글에서 code는 4%였고(§4.2), SmolLM2는 model card가 주로 영어를 이해하고 생성한다고 밝힌다(§2.2). fine-tuning(9.1장·9.3장)은 task의 label이나 형식을 갖춘 데이터가 필요하고 양이 적어, 분야 글의 distribution을 다 담지 못한다. continual pre-training은 그 사이를 메운다. label 없는 분야 글을 pre-training과 같은 방식으로 많이 보여, 분야의 token distribution에 weight를 다시 맞춘다.

**바꾸는 weight와 그대로 두는 weight.** 보통 모든 weight를 바꾸고 tokenizer·vocabulary·구조·config는 그대로 둔다. 원래 분야를 만든 weight도 같은 weight라 함께 바뀌고, 그것이 forgetting이다. replay는 바꾸는 weight가 아니라 gradient를 만드는 데이터를 바꾼다. 원래 분야의 행이 batch에 남아, 그 분야의 loss가 오르는 쪽을 gradient가 함께 막는다.

| 방법 | 바꾸는 것 | 그대로 두는 것 |
|---|---|---|
| continual pre-training | 모든 weight(embedding·block·마지막 RMSNorm·LM head) | tokenizer·vocabulary·구조·config |
| continual pre-training + replay | 같다. 데이터의 distribution만 다르다 | 같다 |
| 문맥 늘리기(출처로만) | 모든 weight + RoPE 설정(위치 배율이나 밑) | tokenizer·vocabulary·나머지 구조 |
| vocabulary 늘리기([7.1장 §7.2](../part07-language-models/07-01-tokenization.md#72-규칙을-바꾸는-것과-token을-덧붙이는-것)) | embedding·LM head에 새 행 + 모든 weight | 기존 token의 id와 나머지 구조 |

표: continual pre-training의 변형마다 바꾸는 것과 그대로 두는 것.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| continual pre-training과 continual learning | continual learning(연속 학습)은 여러 task나 데이터를 차례로 배우면서 앞의 것을 잃지 않으려는 문제 전체다([3.10장 §4](../part03-ml-basics/03-10-other-learning-paradigms.md#4-continual-learning)). continual pre-training은 pre-trained model을 분야 글로 한 번 더 pre-training하는 단계다. 그 단계에서 forgetting이 생기므로 continual learning의 대책을 빌려 쓴다 |
| domain adaptation과 domain generalization(도메인 일반화) | domain adaptation은 주어진 target domain에 맞춰 다시 학습하므로 새 domain마다 그 과정을 반복한다. domain generalization은 여러 관련 domain에서 얻은 지식으로, 다시 학습하지 않고 학습 때 보지 못한 domain에 적용하려 한다 [@Muandet2013] |
| continual pre-training과 fine-tuning | continual pre-training은 label 없는 분야 글로 pre-training의 objective를 그대로 쓴다. fine-tuning은 task의 label이나 형식을 갖춘 데이터로 그 task의 loss를 쓴다. Gupta 등처럼 둘을 같은 뜻으로 쓰는 문헌도 있다(§1.1). 비교는 9.1장 |
| replay와 data mixture | data mixture(데이터 혼합)는 분야별 비율을 정해 batch를 채우는 일이다. [8.4장 §5](08-04-pretraining-data.md#5-혼합-비율)는 처음 pre-training의 혼합을 다뤘고, Code Llama처럼 이어 학습할 때도 혼합을 정한다. replay는 이미 학습한 모델에 새 분야를 더할 때 원래 분야 글을 섞는 일이다. 둘 다 batch 안의 비율을 정하지만, replay는 forgetting을 줄이려는 것이다 |
| 학습 길이와 context window | 두 말의 구분은 [7.5장 헷갈리기 쉬운 점](../part07-language-models/07-05-modern-llm-architecture.md#헷갈리기-쉬운-점)에 있다. config의 `max_position_embeddings`를 늘려도 그 길이로 학습하지 않으면 모델은 그 위치를 다룰 줄 모른다(§6) |
| replay distribution을 배운 것과 기억을 지킨 것 | replay에 쓴 distribution의 평가 글은 replay를 학습하면 좋아진다. 그 글의 NLL이 학습 전보다 낮아지면 원래 능력을 지킨 것이 아니라 그 distribution을 새로 배운 것이다(§3.4의 (b)) |

## 정리

- continual pre-training은 pre-trained model을 분야의 label 없는 글로 pre-training과 같은 objective로 더 학습한다. domain adaptation의 한 방법이고, Gururangan 등은 이것을 DAPT, task training set의 글로 하는 것을 TAPT라 불렀다.
- 공개 weight에 optimizer 상태가 늘 있는 것은 아니다(SmolLM2-135M에는 없다). 새 Adam의 첫 step은 SmolLM2-135M block 원소의 99.21%를 learning rate의 0.99배 이상 움직였다. learning rate schedule도 다시 짠다.
- 새 분야의 loss는 내려가고 원래 분야의 loss는 오를 수 있다. DAPT 뒤 RoBERTa 학습 corpus와 비슷한 표본의 masked LM loss는 네 분야 모두에서 올랐다. tokenizer는 그대로라, 영어 위주 tokenizer의 token당 NLL은 언어마다 단위가 다르다.
- SmolLM2-135M을 이 책 원고로 100 step 이어 학습하자 learning rate $10^{-4}$에서 새 분야 NLL이 세 seed 모두 0.26 nat 넘게 내려갔고 자기 sample NLL은 0.05쯤 올랐다. $10^{-3}$은 새 분야를 덜 낮추고 자기 sample NLL을 평균 약 0.6 올렸다. SmolLM2가 밝힌 학습 데이터에 없는 TinyStories를 replay로 섞으면, 원래 분야 proxy 가운데 그 글의 NLL만 학습 전보다 내려가고 자기 sample NLL은 replay 없이 학습할 때와 비슷하게 올랐다.
- 분야 글이 많고, 원래 모델이 그 분야를 잘 맞히지 못하며, task label이 적을 때 쓴다. 관계없는 분야로 이어 학습하면 오히려 나빠질 수 있다.
- 출처에서는 learning rate를 다시 올렸다 줄이는 것이 새 데이터에 맞추는 데 필요하고, 최대 learning rate가 클수록 새 데이터 쪽 개선과 forgetting이 함께 커졌으며, 1% replay도 forgetting을 크게 줄였다. 모두 수백 B token 규모의 결과다. forgetting은 새 분야나 replay와 겹치지 않는 proxy로 잰다.
- context window를 늘릴 때도 위치를 줄이거나 RoPE의 밑을 키운 뒤 늘린 길이의 글로 이어 학습한다. 그 학습이 모델 전체를 바뀐 회전 간격에 맞춘다.

## 확인 문제

1. §3의 학습은 100 step, batch 8행, 행마다 정답 512 token이다. 학습한 정답 token은 몇 개이고, 새 분야 학습 글(1,991,189 token)의 몇 배인가?
2. (C)는 batch 8행 가운데 2행을 replay로 채웠다. 100 step 동안 원래 분야 쪽 정답 token은 몇 개이고, 새 분야 쪽은 몇 개인가? 이렇게 짜면 (B)와의 비교에서 무엇이 같고 무엇이 다른가?
3. 원래 분야 proxy가 ① 새 분야와 겹칠 때, ② replay와 같은 distribution일 때 forgetting의 판단이 각각 어떻게 틀어지나?
4. 공개 weight에서 이어 학습하는데 optimizer 상태가 없다. 무엇을 처음부터 다시 쌓게 되고, 그 때문에 첫 step들에서 어떤 일이 생기나? 무엇으로 그 영향을 줄이나?
5. PI로 위치를 줄인 모델을 늘린 길이의 글로 더 학습해야 하는 까닭을 RoPE의 점수 식으로 설명하라.

<details>
<summary>답</summary>

1. 학습한 정답 token과 새 분야 학습 글에 대한 배수는 다음과 같다.

    $$100 \times 8 \times 512 = 409{,}600, \qquad \frac{409{,}600}{1{,}991{,}189} \approx 0.206$$

    새 분야 글의 약 5분의 1만 한 번 본다. 행마다 시작 위치를 무작위로 뽑으므로 정확히 그 몫을 고르게 덮는 것은 아니다.

2. 원래 분야 쪽과 새 분야 쪽 정답 token은 다음과 같다.

    $$100 \times 2 \times 512 = 102{,}400, \qquad 100 \times 6 \times 512 = 307{,}200$$

    전체 학습 token 수와 learning rate, 새 분야 행의 시작 위치(앞 6행)는 (B)와 같다. 다른 것은 batch의 2행이 replay라는 것과, 그만큼 새 분야 token이 25% 적다는 것이다(compute-equivalent replay).
3. ① 새 분야를 배우면 그 proxy도 함께 좋아져서, 원래 분야를 잃은 만큼이 가려진다. ② replay를 배우면 그 proxy가 좋아져서, 원래 능력을 지켰는지가 아니라 replay distribution을 배운 정도를 잰다. §3의 (C)에서 TinyStories val이 학습 전보다 낮아진 것이 그 예다.
4. Adam의 1·2차 moment가 0에서 다시 쌓인다. bias correction 때문에 첫 step은 gradient가 $\delta$보다 충분히 큰 weight를 gradient의 크기와 상관없이 learning rate만큼 gradient 부호의 반대쪽으로 민다. §1.2에서는 block 원소의 99.21%가 그랬다. 새 distribution의 잡음이 많은 gradient와 겹치면 loss가 튈 수 있다. warmup으로 첫 step들의 learning rate를 작게 두고, 최대 learning rate를 너무 크게 잡지 않는다(§5.1).
5. RoPE의 점수는 다음 식으로, 위치 차이만큼의 회전에 달려 있다.

    $$\mathbf{x}_m^\top \mathbf{W}_q^\top \mathbf{R}_{n-m} \mathbf{W}_k \mathbf{x}_n$$

    PI는 위치에 $L/L'$을 곱하므로 바로 옆 token도 $\mathbf{R}_{L/L'}$만큼만 돌고, 정수가 아닌 위치가 생긴다. 그래서 같은 거리의 token 쌍이 학습 때와 다른 회전을 받아 점수가 달라진다. $\mathbf{W}_q$·$\mathbf{W}_k$와 그 뒤의 weight는 한 칸이 $\mathbf{R}_1$인 간격에서 나온 점수로 학습되었으므로, 늘린 길이의 글로 모델 전체를 이어 학습해 새 간격에 맞춘다. Chen 등은 interpolation한 점수의 상한이 extrapolation보다 훨씬 작아 모델이 interpolation한 위치에 맞춰 가기 쉽다고 말한다.

</details>

## 더 읽을거리

- [@Gururangan2020] §3·§4와 부록 E. 네 분야의 DAPT와 TAPT, 분야 vocabulary 겹침, 원래 쪽 표본의 loss.
- [@Ibrahim2024] §2의 rule of thumb과 §6. re-warming·re-decaying과 replay 비율을 약한 변화와 강한 변화에서 비교한다.
- [@Gupta2023] §4. warmup 길이, 최대 learning rate, re-warming이 일으키는 loss 상승을 Pythia 410M으로 본다.
- [@Roziere2023] §2와 §3.4. Llama 2에서 code로 이어 학습하는 data mixture, 긴 문맥 fine-tuning, training from scratch와의 비교.
- [@Xiong2024] §2와 §4. 긴 문맥 continual pre-training의 데이터, RoPE ABF, 이어 학습의 계산 절약.
- [@Chen2023] §2.3과 §3. position interpolation 뒤의 학습 설정과 결과.
