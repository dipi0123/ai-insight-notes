# 8.2 언어 pre-training objective: next-token prediction과 masked prediction

> **수준** L3 · **선수** [7.2 LLM이 글을 만드는 과정](../part07-language-models/07-02-llm-generation.md), [8.1 pre-training과 representation learning](08-01-pretraining-representation.md) · **이 장의 질문** 다음 토큰 예측과 마스크 예측은 모델에게 무엇을 배우게 하나? BERT형과 GPT형은 왜 다른 목표로 학습하나?

## 한눈에

- language model(언어 모델)의 pre-training(사전학습) objective(목적 함수)는 세 칸으로 정해진다. 입력을 어떻게 가리나, 어느 위치에서 무엇을 맞히나, attention mask(마스크)로 어디를 보게 하나다. next-token prediction(다음 토큰 예측)은 입력을 가리지 않고 모든 위치에서 다음 token(토큰)을 맞히며 causal mask를 쓴다. masked language modeling(MLM, 마스크 언어 모델링)은 token 일부(BERT는 15%)를 골라 가리고 그 자리의 원래 token을 맞히며, causal mask 없이 앞뒤를 모두 본다.
- next-token prediction은 길이 $T + 1$인 창 하나에서 정답 $T$개를 얻고, 위치마다 다음 token의 distribution(분포)을 배운다. 그 distribution이 그대로 생성에 쓰인다. MLM은 정답이 가린 token(BERT는 15%)뿐이지만, 위치마다 앞뒤 문맥을 함께 본 representation(표현)을 배운다. MLM의 출력은 왼쪽부터 한 token씩 이어 쓰는 데 그대로 쓸 수 없다.
- 같은 작은 Transformer를 같은 데이터·같은 1,500 step으로 두 objective로 학습하고 validation set(검증 세트)의 같은 위치 token을 맞히게 했다. 같은 위치 top-1의 seed(시드) 5개 평균은 위치에 따라 next-token 모델이 0.253~0.274, MLM 모델이 0.050~0.075였다. step마다 loss(손실)를 받은 정답은 next-token 모델이 4,096개, MLM 모델이 평균 약 614개였다. 정답 수를 맞추려고 MLM을 10,000 step 학습한 모델(seed 하나, forward·backward 6.7배)은 0.467~0.487로 앞섰다.
- 양방향 attention에 next-token loss를 걸면 정답이 입력에 보인다. 이 조합의 validation negative log-likelihood(NLL, 음의 로그 가능도)는 1,500 step 뒤 0.047~0.049 nat였고, causal mask를 건 next-token 모델은 3.96~3.99 nat였다. 모델이 다음 token을 예측하지 않고 입력에서 베꼈다. 그래서 causal mask 없는 encoder(인코더)인 BERT는 가린 token 맞히기를, causal mask를 건 decoder(디코더)인 GPT는 다음 token 맞히기를 쓴다.
- 두 objective 모두 embedding(임베딩)·모든 block·language modeling head(LM head)를 바꾼다. 다른 것은 weight(가중치)가 아니라 세 칸(입력 가리기, 정답과 그 위치, attention mask)이다. 입력과 출력 weight를 묶지 않으면, MLM이 vocabulary(어휘)에 더한 [MASK]의 입력 embedding 행은 입력에 [MASK]가 있을 때만 gradient(기울기)를 받는다. GPT형은 LM head를 생성에 그대로 쓰고, BERT형은 다른 task(과제)로 옮길 때 가린 token을 맞히던 MLM head를 떼고 새 head를 단다.

## 1. objective를 이루는 세 칸

[3.3장 §4.2](../part03-ml-basics/03-03-learning-signals.md#42-세-가지-예)에서 label(라벨) 없는 글로 정답을 만드는 self-supervised learning(자기지도 학습)의 예로 다음 token 맞히기와 가린 token 맞히기를 보았다. [8.1장 §1.1](08-01-pretraining-representation.md#11-먼저-배우고-옮겨-쓴다)에서는 pre-training이 다음 단계에 weight를 넘긴다는 것을 보았다. 이 장은 그 weight를 무엇으로 학습하는지, 곧 objective를 본다.

objective를 정하는 것은 세 가지다. 입력에 무엇을 넣나, 어느 위치의 출력에서 무엇을 맞히나, attention에서 각 위치가 어느 위치를 볼 수 있나. 앞의 둘은 데이터에서 (입력, 정답)을 만드는 규칙이고, 셋째는 모델 안의 attention mask다. loss는 아래 표의 세 경우 모두 맞힐 token에 대한 cross-entropy(교차 엔트로피)다.

| | 입력 | 맞히는 것 | attention mask | 대표 모델 |
|---|---|---|---|---|
| next-token prediction | 글 그대로 | 모든 위치에서 다음 token | causal mask: 자기와 앞 위치만 본다 | GPT |
| masked language modeling | token 일부를 골라 가린다. BERT는 15%를 골라 80%는 [MASK], 10%는 무작위 token, 10%는 그대로 | 고른 위치에서 원래 token | causal mask 없음: 모든 위치를 본다 | BERT |
| leak(이 장의 대조 조건) | 글 그대로 | 모든 위치에서 다음 token | causal mask 없음: 모든 위치를 본다 | 없음 |

[5.7장 §1.3](../part05-architectures/05-07-encoder-decoder.md#13-각-위치가-보는-곳을-정하는-mask)에서 같은 block이 mask 하나로 encoder-only의 block도 되고 decoder-only의 block도 되는 것을 보았다. 세 칸 가운데 모델 안에 있는 것은 attention mask뿐이다. 그래서 같은 구조의 모델을 그대로 두고 세 칸만 바꿔 다른 objective로 학습할 수 있다. 셋째 행은 쓰이는 objective가 아니다. 칸을 잘못 맞추면 무엇이 되는지 보려고 넣은 조합이고, 정답이 입력에 새어 들어간다는 뜻으로 이 장에서 leak이라 부른다(§4).

![세 objective의 attention mask와 loss 위치](../figures/08-02-objectives.svg)

그림: 길이 6인 입력 열에서 행은 query(쿼리) 위치, 열은 key(키) 위치이고, 오른쪽 열이 그 위치의 출력이 맞히는 정답이다. ③의 빨간 테두리는 그 행의 정답 token이 key로 보이는 칸이다.

> **표준과 관례** next-token prediction은 문헌마다 이름이 다르다. GPT 논문은 이것을 표준 language modeling objective라 부른다 [@Radford2018]. Hugging Face Transformers 문서는 language modeling을 causal과 masked 두 종류로 나눈다 [@HuggingFace2026zc]. 그 causal language modeling(CLM, 인과 언어 모델링)이 next-token prediction이다. BERT 논문은 가린 token 맞히기를 masked LM(MLM)이라 부르고, 문헌에서는 흔히 Cloze task(빈칸 채우기 문제)라 부른다고 적는다 [@Devlin2019]. 이 책은 용어집대로 next-token prediction과 masked language modeling(줄여 MLM)으로 쓰고, CLM은 실험의 조건 이름으로만 쓴다. objective는 [3.1장 §2.2](../part03-ml-basics/03-01-model-loss-optimization.md#22-예제-하나의-loss와-평균-j)의 objective function(목적 함수)과 같은 말로, 학습이 최소화하거나 최대화하는 함수다. 이 장은 그 함수를 정하는 세 칸을 묶어 objective라 부른다.

## 2. next-token prediction

### 2.1 chain rule of probability의 인수마다 loss를 건다

[7.2장 §1.1](../part07-language-models/07-02-llm-generation.md#11-생성은-chain-rule-of-probability를-왼쪽부터-채우는-것)에서 chain rule of probability(확률의 연쇄 법칙)로 글의 확률을 「앞 token이 주어질 때 다음 token의 확률」의 곱으로 쪼갰다. next-token prediction은 그 곱의 인수 하나하나를 학습 문제로 쓴다. GPT 논문은 label 없는 token $u_1, \dots, u_n$의 열 $\mathcal{U}$에 다음 objective를 걸어 최대화한다 [@Radford2018].

$$L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)$$

$k$는 context window의 크기, $\Theta$는 network의 parameter(파라미터)다 [@Radford2018]. 코드에서는 합 대신 평균을 최소화한다. 길이 $T$인 token 열 $x_1, \dots, x_T$ 하나의 loss는 다음과 같다.

$$\mathcal{L}(\theta) = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid x_{\le t})$$

$x_{\le t}$는 $x_1, \dots, x_t$이고, $p_\theta(x_{t+1} \mid x_{\le t})$는 위치 $t$의 출력 distribution이 정답 $x_{t+1}$에 준 확률이다. $\theta$는 모델의 parameter다. $L_1$과는 부호와 평균만 다르므로, 이 loss를 줄이는 것이 $L_1$을 키우는 것이다. 각 항은 정답이 one-hot인 cross-entropy이고, 데이터 전체로 보면 maximum likelihood(최대 가능도)와 같다([2.4장 §5.2](../part02-math-and-tools/02-04-information-theory.md#52-데이터-전체로-보면-maximum-likelihood와-같다)). chain rule of probability에 따라 위치마다의 log 확률을 더하면 열 전체의 log 확률이 된다.

$$\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid x_{\le t}) = \log p_\theta(x_2, \dots, x_T \mid x_1)$$

위치마다 loss를 따로 건 것이 열 전체의 log 확률을 키우는 일이 된다.

### 2.2 글 하나에서 나오는 정답 수

정답은 위치마다 하나다. 길이 $T$인 글 하나에서는 위치 1~$T-1$이 정답 $T - 1$개를 낸다. 마지막 위치는 맞힐 다음 token이 없다. §4의 학습 코드는 길이 $T + 1$인 창을 잘라 앞 $T$개를 입력, 뒤 $T$개를 정답으로 쓴다. 그러면 창 하나에서 정답 $T$개가 나오고, 창 $B$개를 묶은 한 step에서 $B \cdot T$개가 나온다. §4의 실험은 $B = 32$, $T = 128$이라 step마다 4,096개다. [3.3장 §4.3](../part03-ml-basics/03-03-learning-signals.md#43-왜-pre-training의-신호가-되나)의 「글의 모든 위치가 정답이 된다」를 센 수다.

한 batch(배치)의 loss를 세 방법으로 계산해 같은지 본다. `F.cross_entropy`는 class(클래스) 축이 둘째인 `(N, C, d_1, …)` 꼴의 logit(로짓)과 `(N, d_1, …)` 꼴의 정답 index를 받는다 [@PyTorch2026e]. language model의 logits는 `(B, T, V)`로 class 축이 마지막이라, `(B·T, V)`로 펴거나 `(B, V, T)`로 축을 바꿔 넘긴다. 셋째 방법은 위치마다 log 확률을 꺼내 직접 더한다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(5)
B, T, V = 2, 6, 10
ids = torch.randint(0, V, (B, T))                        # token 열 둘(label 없음)
logits = torch.randn(B, T, V)                            # 모델 출력이라고 치자 (B, T, V)
flat = F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))
moved = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:])   # class 축을 둘째로
total = 0.0
for b in range(B):
    for t in range(T - 1):                               # 위치 t의 logits ↔ 정답 x_{t+1}
        total -= torch.log_softmax(logits[b, t], dim=-1)[ids[b, t + 1]].item()
print(round(flat.item(), 6), round(moved.item(), 6), round(total / (B * (T - 1)), 6))
print("정답 수", ids[:, 1:].numel())
```

```text
2.510831 2.510831 2.510831
정답 수 10
```

이 장의 코드 블록은 모두 §4의 실행 조건에서 CPU로, 새 프로세스로 두 번 돌려 출력이 같았다. 세 값이 같다. `logits[:, :-1]`과 `ids[:, 1:]`이 위치 $t$의 logits를 $x_{t+1}$과 맞춘다. 길이 6인 열 둘에서 정답은 $2 \times 5 = 10$개다. transformers의 `ForCausalLMLoss`는 이 밀기를 loss 함수 안에서 한다 [@HuggingFace2026m]. labels를 손으로 밀어 넘기면 생기는 일은 [7.4장 §2.3](../part07-language-models/07-04-language-model-evaluation.md#23-직접-구현-위치를-맞춰-모은-log-확률)의 주의 상자에서 보았다.

### 2.3 무엇을 배우나

모델이 위치마다 내는 것은 정답 token 하나가 아니라 vocabulary 전체에 대한 distribution이다. loss는 그중 정답의 확률만 보지만, softmax(소프트맥스)가 확률의 합을 1로 묶으므로 정답의 확률을 올리면 다른 token의 확률이 함께 내려간다. 같은 앞 문맥 뒤에 여러 token이 올 수 있으면, cross-entropy의 평균을 가장 작게 하는 distribution은 데이터에서 그 문맥 뒤에 각 token이 나온 비율이다. cross-entropy가 entropy(엔트로피)에 KL divergence(KL 발산)를 더한 것이고 KL divergence는 두 distribution이 같을 때만 0이기 때문이다([2.4장 §4](../part02-math-and-tools/02-04-information-theory.md#4-kl-divergence)). 그래서 next-token prediction은 위치마다 「이 앞 문맥 다음에 어떤 token이 얼마나 올 법한가」를 배운다.

이 distribution은 생성에서 다음 token을 고르는 바로 그 distribution이다([7.2장 §1.3](../part07-language-models/07-02-llm-generation.md#13-logits의-위치와-다음-token)). 학습과 생성이 같은 conditional probability(조건부 확률) $p_\theta(x_{t+1} \mid x_{\le t})$를 쓰므로, pre-training이 끝난 LM head를 그대로 생성에 쓴다. Radford 등은 joint probability(결합 확률)를 conditional probability의 곱으로 나누는 이 분해가 sampling(샘플링)과 확률 추정을 다루기 쉽게 한다고 쓴다 [@Radford2019]. 다만 학습 때 위치 $t$에는 언제나 정답 token이 들어가고, 생성 때는 모델이 고른 token이 들어간다. 이 차이는 [7.2장 §5.1](../part07-language-models/07-02-llm-generation.md#51-학습은-한-번에-생성은-하나씩)에서 보았다.

GPT 논문은 language model pre-training이 다른 task에 도움이 되는 까닭에 대해 가설을 세웠다. 바탕이 되는 generative model(생성 모델)이 language modeling 능력을 높이려고 평가 task 여럿을 배운다는 것이다 [@Radford2018]. 예를 들어 영어 문장 뒤에 그 프랑스어 번역이 이어지는 글에서 번역 부분의 다음 token을 잘 맞히려면 번역을 할 줄 알아야 한다. 그런 글이 많으면 다음 token 맞히기가 여러 task를 함께 배우게 한다는 뜻으로 읽을 수 있다. 이 가설을 받치는 결과와 그 한계는 §6.2에서 본다.

> **핵심** next-token prediction은 chain rule of probability의 인수 $p_\theta(x_{t+1} \mid x_{\le t})$마다 cross-entropy를 건다. 길이 $T + 1$인 창 하나가 정답 $T$개를 주고, 모델은 위치마다 다음 token의 distribution을 배운다. 그 distribution이 생성에 그대로 쓰인다.

## 3. masked language modeling

### 3.1 가린 자리만 맞힌다

[3.3장 §4.2](../part03-ml-basics/03-03-learning-signals.md#42-세-가지-예)에서 BERT가 sequence(시퀀스)마다 token의 15%를 골라 80%를 [MASK]로, 10%를 무작위 token으로 바꾸고 10%는 그대로 둔다는 것을 보았다. 왜 가려야 하는지, 곧 양방향 attention에 다음 token loss를 걸면 각 단어가 자기 자신을 보게 된다는 것은 [5.7장 §2](../part05-architectures/05-07-encoder-decoder.md#2-encoder-only-bert형)에서 보았다. 이 절은 그 규칙의 까닭과 구현을 본다.

BERT는 가린 token 자리의 마지막 hidden state(은닉 상태)를 표준 language model처럼 vocabulary 위의 출력 softmax에 넣는다 [@Devlin2019]. 고른 위치마다 그 hidden state로 원래 token을 cross-entropy loss로 예측한다 [@Devlin2019]. 입력 전체를 복원하지 않고 가린 단어만 예측한다 [@Devlin2019]. 고르지 않은 위치에는 loss가 없다.

**80/10/10의 까닭.** [MASK] token은 fine-tuning(파인튜닝) 때 입력에 나타나지 않는다 [@Devlin2019]. 그래서 pre-training과 fine-tuning 사이에 불일치가 생기고, 이를 줄이려고 고른 token을 늘 [MASK]로 바꾸지는 않는다 [@Devlin2019]. 10%를 바꾸지 않고 두는 목적은 표현을 실제로 관찰된 단어 쪽으로 치우치게 하는 것이다 [@Devlin2019]. 저자들은 이 절차의 이점을 이렇게 쓴다. encoder는 어느 단어를 예측하게 될지, 어느 단어가 무작위 단어로 바뀌었는지 모르므로 모든 입력 token에 대해 문맥에 따른 표현을 유지해야 한다 [@Devlin2019]. 무작위로 바뀌는 것은 전체 token의 1.5%(15%의 10%)뿐이라 모델의 언어 이해를 해치지 않는 것으로 보인다고도 적는다 [@Devlin2019].

**직접 구현.** `torch.rand`는 $[0, 1)$ 구간의 uniform distribution(균등 분포)에서 뽑은 수로 tensor(텐서)를 채우고 [@PyTorch2026z], `torch.randint`는 low 이상 high 미만의 정수를 균등하게 뽑는다 [@PyTorch2026u]. `torch.where`는 조건에 따라 두 tensor 가운데 한쪽의 원소를 고른다 [@PyTorch2026z]. 아래 함수는 위치마다 수 하나로 고를지를 정하고(15%), 다른 수 하나를 $[0, 0.8)$·$[0.8, 0.9)$·$[0.9, 1)$로 나눠 세 처리 가운데 하나를 고른다. 무작위 token은 0~4,095에서 뽑으므로 [MASK] id 4,096은 나오지 않는다. §4의 실험과 같은 크기의 batch 1,000개를 만들어 센다.

```python
import torch

def mask_tokens(x, n_vocab, mask_id, g, p=0.15):
    sel = torch.rand(x.shape, generator=g) < p               # 예측할 위치
    r = torch.rand(x.shape, generator=g)
    rnd = torch.randint(0, n_vocab, x.shape, generator=g)    # 0 ~ n_vocab - 1: [MASK] id는 나오지 않는다
    inp = torch.where(sel & (r < 0.8), mask_id, x)           # 80%: [MASK]
    inp = torch.where(sel & (r >= 0.8) & (r < 0.9), rnd, inp)   # 10%: 무작위 token, 나머지 10%: 그대로
    return inp, torch.where(sel, x, -100)                    # 고르지 않은 위치는 loss에서 뺀다

g = torch.Generator().manual_seed(5)
V, MASK = 4096, 4096
x = torch.randint(0, V, (1000, 32, 128), generator=g)       # batch 1,000개, B = 32, T = 128
inp, labels = mask_tokens(x, V, MASK, g)
sel = labels != -100
n = sel.sum((1, 2)).float()
print(f"batch당 정답 {n.mean():.1f}(최소 {n.min():.0f}, 최대 {n.max():.0f}), 비율 {sel.float().mean():.4f}")
m, kept = (inp == MASK)[sel].float().mean(), (inp == x)[sel].float().mean()
print(f"고른 위치 중 [MASK] {m:.4f}, 바뀐 무작위 token {1 - m - kept:.4f}, 원래 token {kept:.4f}")
print("고르지 않은 위치가 바뀐 수", (inp != x)[~sel].sum().item(), "· 전체 token 중 [MASK]", f"{(inp == MASK).float().mean():.4f}")
```

```text
batch당 정답 614.5(최소 536, 최대 684), 비율 0.1500
고른 위치 중 [MASK] 0.7999, 바뀐 무작위 token 0.0998, 원래 token 0.1003
고르지 않은 위치가 바뀐 수 0 · 전체 token 중 [MASK] 0.1200
```

batch 하나($32 \times 128 = 4{,}096$ token)에서 정답은 평균 614.5개였다. expectation(기댓값)은 $0.15 \times 4{,}096 = 614.4$다. 위치마다 따로 고르므로 batch마다 536~684개로 흔들린다. 고른 위치 가운데 [MASK]가 0.7999, 다른 token으로 바뀐 것이 0.0998, 원래 token이 0.1003이었다. 무작위로 뽑은 token이 원래 token과 같을 확률이 1/4,096이라, 「원래 token」에는 그런 위치가 조금 섞인다. 고르지 않은 위치는 하나도 바뀌지 않았다. 전체 token 가운데 [MASK]는 $0.15 \times 0.8 = 0.12$다.

transformers의 `DataCollatorForLanguageModeling`도 기본값이 선택 확률 0.15, [MASK] 0.8, 무작위 token 0.1이다 [@HuggingFace2026m]. 그 구현은 고른 위치에 먼저 확률 0.8로 [MASK]를 넣고, 남은 위치에서 확률 0.1/0.2 = 0.5로 무작위 token을 넣는다 [@HuggingFace2026m]. 남은 20%의 절반이 10%이므로 확률로는 위 코드와 같다. 고르지 않은 위치의 label은 −100이고 [@HuggingFace2026m], 이것은 `F.cross_entropy`의 `ignore_index` 기본값이다. 그 정답은 gradient에 기여하지 않고, 평균도 남은 정답으로만 낸다 [@PyTorch2026e]. 평균을 무엇으로 나누는지는 [4.4장 §4.3](../part04-deep-learning/04-04-loss-functions.md#43-reduction-무엇으로-나누나)에서 보았다. 그래서 MLM의 loss는 batch마다 약 614개 위치의 평균이다.

### 3.2 [MASK]는 vocabulary에 행 하나를 더한다

[MASK]는 글의 조각이 아니라 역할을 표시하려고 vocabulary에 따로 둔 special token(특수 토큰)이다([7.1장 §7.1](../part07-language-models/07-01-tokenization.md#71-special-token)). §4의 실험에서는 byte pair encoding(BPE, 바이트 쌍 인코딩) vocabulary 4,096개 뒤에 id 4,096을 [MASK]로 더해, 입력 embedding과 출력 layer(층)가 모두 4,097행이다. 이 행이 언제 학습되는지는 [5.4장 §2.2](../part05-architectures/05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)와 [§6.1](../part05-architectures/05-04-embeddings-tokens.md#61-출력-layer의-행도-token마다-vector다)의 규칙이 정한다. 입력 embedding은 그 step의 입력에 쓰인 행만 gradient를 받고, 출력 layer는 softmax 때문에 모든 행이 gradient를 받는다. 작은 embedding과 출력 layer로 확인한다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(5)
V, D, MASK = 10, 4, 10                                   # token id 0~9, [MASK] id 10
emb, head = nn.Embedding(V + 1, D), nn.Linear(D, V + 1)  # 둘 다 행이 V + 1개
target = torch.tensor([3, 5, 7])
for name, ids in (("[MASK] 없음", torch.tensor([3, 5, 7])), ("[MASK] 있음", torch.tensor([3, MASK, 7]))):
    emb.zero_grad()
    head.zero_grad()
    F.cross_entropy(head(emb(ids)), target).backward()
    rows = emb.weight.grad.abs().sum(1).nonzero().flatten().tolist()
    print(f"{name}: gradient를 받은 입력 행 {rows}, 출력 [MASK] 행 {head.weight.grad[MASK].abs().sum():.4f}")
```

```text
[MASK] 없음: gradient를 받은 입력 행 [3, 5, 7], 출력 [MASK] 행 0.1745
[MASK] 있음: gradient를 받은 입력 행 [3, 7, 10], 출력 [MASK] 행 0.1333
```

입력 [MASK] 행(id 10)은 [MASK]가 입력에 들어간 둘째 경우에만 gradient를 받았다. 출력 [MASK] 행은 두 경우 모두 받았다. 정답은 언제나 원래 token이라 [MASK]가 정답인 위치는 없다. 그래서 출력 [MASK] 행이 받는 gradient는 언제나 [MASK]의 확률을 낮추는 방향이다. fine-tuning에서는 입력에 [MASK]가 없으므로, 입력 [MASK] 행은 pre-training에서만 학습되고 그 뒤로는 쓰이지 않는다. transformers의 `BertForMaskedLM`은 가린 token을 맞히는 MLM head의 출력 weight를 word embedding(단어 임베딩) weight와 묶는다 [@HuggingFace2026m]. [5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying)의 weight tying이다. 묶으면 두 행이 같은 tensor라, [MASK] 행도 출력 쪽에서 매 step gradient를 받는다. MLM head의 구성은 [구조와의 연결](#구조와의-연결)에서 본다.

### 3.3 무엇을 배우나

MLM으로 학습한 encoder는 모든 layer에서 위치마다 왼쪽과 오른쪽 문맥을 함께 본다. BERT 논문은 ELMo·GPT·BERT를 비교하며, 세 모델 가운데 BERT의 표현만 모든 layer에서 왼쪽과 오른쪽 문맥을 함께 조건으로 삼는다고 쓴다 [@Devlin2019]. ELMo는 따로 학습한 left-to-right·right-to-left long short-term memory(LSTM, 장단기 메모리)의 출력을 이어 붙여 feature(특징)를 만들고, GPT는 left-to-right Transformer를 쓴다 [@Devlin2019]. 가린 자리의 token은 양쪽 문맥을 함께 쓸수록 잘 맞힐 수 있고, encoder는 어느 자리를 예측하게 될지 모르므로 모든 위치에서 그런 표현을 만들어 둔다(§3.1).

그 대신 MLM의 출력은 글을 만드는 데 그대로 쓸 수 없다. MLM이 배우는 것은 양쪽 문맥이 주어질 때 가린 자리 하나의 distribution이다. 조건에 오른쪽 문맥이 들어 있으므로 chain rule of probability의 인수 $p(x_{t+1} \mid x_{\le t})$가 아니다. 그래서 [7.2장 §2](../part07-language-models/07-02-llm-generation.md#2-한-token씩-이어-쓰기)처럼 왼쪽부터 한 token씩 이어 쓰는 데 필요한 distribution을 학습하지 않는다. 글 끝에 [MASK]를 두고 넣어도 출력은 나온다. 그 자리가 학습 때 언제나 오른쪽 문맥이 있던 위치라면, 그 distribution은 학습이 맞추도록 한 것이 아니다. 또 causal mask가 없어 뒤에 token이 붙으면 앞 위치의 출력도 모두 바뀐다([5.7장 헷갈리기 쉬운 점](../part05-architectures/05-07-encoder-decoder.md#헷갈리기-쉬운-점)). BERT 논문도 왼쪽 문맥만 보는 버전을 글을 만드는 데 쓸 수 있어 「Transformer decoder」라 부른다고 적는다 [@Devlin2019].

### 3.4 비율과 규칙은 정해진 답이 아니다

**정답 수.** 표준 language model 학습과 달리 BERT의 MLM은 batch마다 token의 15%만 예측하므로, 수렴에 pre-training step이 더 필요할 수 있다 [@Devlin2019]. BERT 논문 부록은 pre-training step 수가 다른 checkpoint(체크포인트)마다 fine-tuning한 뒤 MNLI의 validation set accuracy(정확도)를 잰다(BERT-BASE) [@Devlin2019]. MNLI는 둘째 문장이 첫째 문장에서 따라 나오는지, 어긋나는지, 상관없는지를 가리는 classification(분류) task다 [@Devlin2019]. 이 비교에서 MLM 모델은 left-to-right(LTR) 모델보다 약간 느리게 수렴했지만, 절대 accuracy로는 거의 처음부터 LTR 모델을 앞섰다 [@Devlin2019]. 재는 것이 fine-tuning한 task의 성능이라 §4의 같은 위치 token 맞히기와는 다른 값이다.

**가리는 비율.** Wettig 등은 BERT가 15%를 고른 근거를 이렇게 정리한다. 너무 많이 가리면 좋은 표현을 배울 수 없고 너무 적게 가리면 학습이 비효율적이라는 판단이었고, 15%는 그 뒤 모델 크기·masking 전략·optimization(최적화) 방법과 상관없이 두루 쓰였다 [@Wettig2023]. 비율을 올리면 두 효과가 함께 생긴다. 손상이 늘어 예측이 어려워지고, 예측할 자리가 늘어 optimization에 이롭다 [@Wettig2023]. 그들의 설정은 BERT-large 구조에 learning rate(학습률) 2e-3, batch 4,096, sequence 길이 128, 적은 학습 step을 쓰고 next sentence prediction(NSP, 다음 문장 예측)은 하지 않는다 [@Wettig2023]. 이 설정에서 40% masking이 BERT-large 크기 모델의 GLUE와 SQuAD fine-tuning 성능으로 15%를 앞섰다 [@Wettig2023]. GLUE와 SQuAD는 문장 이해와 question answering(질의응답) benchmark(벤치마크)다. 최적 비율은 평균적으로 large(354M parameter) 40%, base(124M) 20%, medium(51M) 15%였다 [@Wettig2023]. large 모델은 입력 token의 80%를 가려도 표현이 15% masking 대비 fine-tuning 성능의 95% 넘게 유지했다 [@Wettig2023].

**80/10/10의 효과.** 설정마다 결과가 다르다. BERT 논문의 ablation(제거 실험)에서 fine-tuning은 masking 전략에 놀라울 만큼 강건했다 [@Devlin2019]. [MASK]만 쓰는 전략은 fine-tuning 없이 표현을 꺼내 쓰는 feature-based 방식으로 named entity recognition(NER, 개체명 인식)을 할 때 문제가 됐고, 무작위 token만 쓰는 전략은 80/10/10보다 훨씬 나빴다 [@Devlin2019]. ELECTRA 논문의 비교에서는 [MASK] 대신 작은 다른 모델이 뽑은 token으로 바꾼 자리를 맞히는 변형이 BERT보다 약간 나았다 [@Clark2020]. 저자들은 무작위 10%·그대로 10%라는 단순한 방법으로는 불일치를 다 풀지 못한다고 본다 [@Clark2020]. 반대로 Wettig 등의 40% masking 설정에서는 80/10/10이 SST-2(영화 평 문장의 감정을 가리는 이진 classification)를 빼고는 모두 [MASK]로 바꾸는 것보다 나빴다 [@Wettig2023]. 그들은 바꾸지 않은 token을 맞히는 loss가 매우 작아 보조 regularization(규제)으로 봐야 한다고 쓴다 [@Wettig2023]. 세 결과는 모델 크기·비율·평가 task가 달라 하나로 합치지 않는다.

**가리는 시점.** 원래 BERT 구현은 데이터 preprocessing(전처리) 때 한 번 가려 static mask 하나를 만들었다. 같은 mask를 피하려고 데이터를 10번 복제해 sequence마다 10가지로 가렸다 [@Liu2019]. RoBERTa는 sequence를 모델에 넣을 때마다 새로 가리는 dynamic masking을 쓰고 [@Liu2019], 그들의 재구현에서 dynamic masking은 static과 비슷하거나 약간 나았다 [@Liu2019]. transformers의 `DataCollatorForLanguageModeling`도 batch를 만들 때마다 가린다 [@HuggingFace2026zc]. §4의 실험도 batch마다 새로 가린다.

**NSP.** BERT는 MLM과 함께 NSP로도 학습했다. 문장 A 뒤의 문장 B가 50%는 실제 다음 문장이고 50%는 corpus(말뭉치)의 무작위 문장인 이진 task다 [@Devlin2019]. BERT 논문의 ablation에서는 NSP를 빼면 QNLI(질문과 문장 쌍에서 그 문장이 답을 담았는지 가리는 이진 classification)·MNLI·SQuAD 1.1 성능이 크게 떨어졌다 [@Devlin2019]. RoBERTa 실험에서는 NSP loss를 빼도 fine-tuning한 task의 성능이 같거나 약간 올랐고, 저자들은 이를 Devlin 등과 반대인 결과로 적는다 [@Liu2019]. 그들은 원래 BERT의 비교가 두 문장을 잇는 입력 꼴은 그대로 둔 채 NSP loss만 뺐을 수 있다고 본다 [@Liu2019]. 입력 꼴이 다른 두 결과라 이 장은 NSP의 쓸모를 판정하지 않고, 실험에도 넣지 않는다.

> **핵심** BERT식 MLM은 token 15%를 골라 80%는 [MASK], 10%는 무작위 token으로 바꾸고 10%는 그대로 둔 뒤, 고른 자리에서만 원래 token을 맞힌다. 고르지 않은 자리의 정답은 −100으로 loss에서 빠진다. 위치마다 앞뒤를 함께 본 표현을 배우지만, 그 출력은 왼쪽부터 이어 쓰는 생성에 쓸 수 없다.

## 4. 같은 모델, 두 objective

§2와 §3에서 next-token prediction은 step마다 정답을 많이 받고, MLM은 정답이 적은 대신 양쪽 문맥을 본다고 했다. 같은 token을 맞히는 데는 어느 쪽이 더 많이 배우는지 같은 모델로 잰다. 두 objective의 validation NLL은 서로 다른 문제의 값이라 비교할 수 없으므로(아래 주의), 같은 위치의 같은 token을 두 모델에 묻는다. 칸을 잘못 맞춘 leak 조건도 함께 돌린다.

### 4.1 설정과 가설

**설정.** 아래 값은 실행 전에 정해 두었다.

- 데이터: 이 책 1~7부 57장의 원고(커밋 `3e429bd`)를 경로 순으로 이어 붙인 2,297,403자다. 95% 지점 앞의 문단 경계에서 train과 validation으로 나눴다. tokenizer(토크나이저)는 train 부분으로만 학습한 byte-level BPE이고 vocabulary는 4,096이다([7.1장 §3.2](../part07-language-models/07-01-tokenization.md#32-직접-구현으로-bpetrainer와-맞추기)). train은 1,010,122 token, validation은 57,965 token이고, validation은 7.3장 안에서 시작한다. [MASK]를 id 4,096으로 더해 세 조건 모두 vocabulary가 4,097이다. 한국어 본문에 영어 용어·코드·수식이 섞인 이 책 자신의 기술 문서라 일반 글을 대표하지 않는다. 두 objective를 같은 데이터로 비교하는 재료로만 쓴다.
- 조건: (가) CLM, (나) MLM 15%·80/10/10, (다) leak(양방향 attention + next-token loss).
- 모델: [5.8장 §5.1](../part05-architectures/05-08-build-transformer.md#51-조립)의 `TinyTransformer`를 그대로 쓴다. $D = 128$, $L = 4$, $h = 4$, $d_{\text{ff}} = 512$, $T = 128$, learned positional embedding이고 parameter는 1,862,657개다. (가)는 causal mask를 걸고 (나)·(다)는 걸지 않는다. 같은 seed에서 세 조건은 같은 초기 weight와 같은 창 순서를 쓴다.
- 학습: AdamW(learning rate 2e-3, weight decay(가중치 감쇠) 0.1, betas (0.9, 0.95)), warmup(워밍업) 5% 뒤 cosine으로 0까지([4.5장 §5](../part04-deep-learning/04-05-optimizers-learning-rate.md#5-learning-rate-schedule과-warmup)), gradient clipping(기울기 클리핑) 기준 norm(노름) 1.0, $B = 32$, 1,500 step. train에서 길이 129인 창을 무작위로 뽑는다. (가)·(다)는 앞 128개를 입력, 뒤 128개를 정답으로 쓰고, (나)는 앞 128개를 가려 입력으로 쓴다. MLM은 batch마다 새로 가린다.
- 평가: 각 조건의 validation NLL은 validation을 128 token 간격으로 잘라 다음 token 하나를 더 붙인 129-token 창 452개로, 그 조건의 학습 규칙으로 잰다(창끼리 입력과 정답은 겹치지 않는다). MLM의 평가 mask는 seed를 고정해 매번 같다. 같은 위치 top-1은 validation을 겹치지 않는 128-token 창 452개로 자르고, 창마다 0부터 센 위치 $t \in \{8, 32, 64, 96, 120\}$의 token을 맞힌 비율이다. (가)에는 앞 $t$개 token만 넣고 마지막 위치의 argmax를 본다. (나)에는 창 전체를 넣되 위치 $t$ 하나만 [MASK]로 바꾸고 그 위치의 argmax를 본다. 두 모델에 같은 정답 token을 묻고, 다른 것은 각 objective가 허락하는 문맥이다.
- seed: 5~9(초기화와 창 순서). MLM의 mask는 seed + 1,000으로 따로 뽑는다.
- 정답 수를 맞춘 run: (나)를 seed 5로 10,000 step 학습한다. 정답이 약 614만 개로, (가) 1,500 step의 6,144,000개와 같은 규모다. warmup도 5%(500 step)다.

**가설(실행 전에 정함).** 문턱은 본 실행 전 seed 0·1의 시험 실행에서 정했다. H1·H2는 다섯 seed에서 모두 성립해야 성립으로 본다.

- H1. (다)의 validation NLL이 1.0 nat보다 작고, (가)는 3.5 nat보다 크다.
- H2. 같은 1,500 step에서 모든 위치 $t$의 top-1이 (가)가 (나)보다 0.1 이상 높다.
- H3. 정답 수를 맞춘 (나) 10,000 step의 top-1이 모든 $t$에서 같은 seed 5의 (가) 1,500 step보다 0.1 이상 높다. seed 하나다.
- C. step당 정답 수는 (가)가 매 step $B \cdot T = 4{,}096$이고, (나)는 1,500 step 평균이 614.4에서 2 안쪽이다. 코드가 단언한다.

### 4.2 결과

**결과.** [`train_obj.py`](../code/part08/08-02-language-pretraining/README.md)의 출력이다. (가)·(나) 1,500 step 두 열은 다섯 seed의 평균이고 괄호는 최솟값~최댓값이다. 오른쪽 두 열은 seed 5 하나의 값이다.

| 위치 $t$ | (가) CLM 1,500 step | (나) MLM 1,500 step | (나) MLM 10,000 step, seed 5 | (가) CLM 1,500 step, seed 5 |
|---|---|---|---|---|
| 8 | 0.261 (0.246~0.272) | 0.068 (0.053~0.080) | 0.469 | 0.272 |
| 32 | 0.274 (0.263~0.290) | 0.075 (0.071~0.080) | 0.487 | 0.265 |
| 64 | 0.263 (0.259~0.268) | 0.057 (0.049~0.062) | 0.487 | 0.259 |
| 96 | 0.273 (0.261~0.285) | 0.075 (0.066~0.084) | 0.467 | 0.265 |
| 120 | 0.253 (0.241~0.265) | 0.050 (0.040~0.060) | 0.469 | 0.261 |

![같은 위치 top-1: CLM과 MLM](../figures/08-02-top1.svg)

그림: 위치마다 막대 셋이다. 파란 막대와 주황 막대는 1,500 step 다섯 seed의 평균이고 검은 세로 선은 최솟값~최댓값이다. 초록 막대는 정답 수를 맞춘 MLM 10,000 step(seed 5) 하나다.

| 조건 | validation NLL(nat), 1,500 step | step당 정답(평균) | 학습 중 정답 합 |
|---|---|---|---|
| (가) CLM | 3.9634~3.9905 | 4,096 | 6,144,000 |
| (나) MLM | 5.8165~5.8795 | 613.8~614.6 | 920,644~921,845 |
| (다) leak | 0.0473~0.0494 | 4,096 | 6,144,000 |
| (나) MLM 10,000 step, seed 5 | 2.9582(10,000 step) | 614.4 | 6,143,971 |

**판정.** (다)의 validation NLL은 다섯 seed에서 0.0473~0.0494, (가)는 3.9634~3.9905라 H1이 성립했다. 같은 위치 top-1의 (가) − (나)는 다섯 seed·다섯 위치에서 최소 0.177(창 452개 가운데 80개)이라 H2가 성립했다. 정답 수를 맞춘 (나)와 (가)의 차이는 다섯 위치에서 최소 0.197(452개 가운데 89개)이라 H3도 성립했다. step당 정답 수의 단언(C)도 모든 run에서 통과했다. 실행 조건은 Apple M5 Pro, Python 3.14.6, PyTorch 2.11.0, tokenizers 0.23.3, MPS float32, CPU thread 6개다. 새 프로세스로 두 번 돌리자, 시간 줄과 최대 메모리 줄을 빼고는 (나) seed 8의 학습 중 validation NLL 두 값만 넷째 자리에서 0.0001 달랐다. 위 표와 판정에 쓴 값은 두 번이 모두 같았다. 실행 전에 정한 규칙대로 그 조건만 CPU로 두 번 다시 돌리자 두 출력은 같았지만, 값은 MPS와 조금 달랐다(validation NLL 5.8434, 위치별 top-1 차이 0.005 이하). 그 값으로 바꿔도 H2의 최소 차이는 0.175다. 전체 실행은 MPS에서 20~22분 걸렸고, 프로세스의 최대 메모리는 1.46GB 이하였다.

**읽는 법.**

- **정답 수(C).** (가)는 step마다 4,096개, (나)는 평균 약 614개의 정답에서 loss를 받았다. 1,500 step 동안 6,144,000개와 약 92만 개로, 약 6.7배 차이다.
- **같은 step(H2).** 같은 위치의 같은 token을 묻자 모든 위치·seed에서 (가)가 높았고, 차이는 최소 0.177이었다. (나)는 앞뒤 127개 token을 보고 맞히는데도, 앞 8개만 본 (가)의 $t = 8$보다 낮았다. 같은 update 수에서는 양쪽 문맥이 있어도 정답을 6.7배 적게 받은 (나)가 낮았다.
- **정답 수를 맞추면(H3).** (나)를 10,000 step 돌려 정답 6,143,971개를 받게 하자 top-1이 0.467~0.487이 되어, 같은 seed의 (가)보다 모든 위치에서 높았고 차이는 최소 0.197이었다. 정답 수가 같으면 양쪽 문맥을 본 쪽이 같은 token을 더 잘 맞혔다. 다만 seed 하나의 결과다. (나)는 forward·backward를 6.7배 더 했고, train을 평균 약 40번 본 셈이다((가) 1,500 step은 약 6번). 정답 수와 함께 update 수도 6.7배라, 차이 가운데 양쪽 문맥의 몫과 학습량의 몫을 가르지 않는다. 계산을 맞춘 비교가 아니다.
- **leak(H1).** (다)의 validation NLL은 step 250에서 4.3865~4.6976이었다가 step 500에서 0.1609~0.1904로 떨어졌다. 같은 next-token 문제를 causal mask로 푼 (가)는 step 500에 4.3629~4.3768이었다. (다)에서는 128개 위치 가운데 마지막을 뺀 127개에서 정답 $x_{t+1}$이 같은 입력의 다음 위치에 있고, 모델은 attention으로 그것을 가져오는 법을 배웠다. 마지막 위치의 정답, 곧 창의 129번째 token은 입력에 없다. 나머지 127개 위치는 학습 때 언제나 다음 입력 위치에서 정답을 베낄 수 있었지만, 생성할 때는 입력의 마지막 위치 뒤에 아직 token이 없어 베낄 곳이 없다.
- **생성.** (가) seed 5로 prompt(프롬프트) 셋 뒤에 새 token 40개를 greedy decoding(탐욕 디코딩)으로 이었다.

```text
'## 2. ' → '1.1장의 1.1.1로\n\n### 2.2 직접 구현\n\n[1.1장 §2.1](../part01-big-picture/'
'attention은 ' → '1000000000000000000000000000000000000000'
'> **핵심** ' → '1.1장의 block은 1.1로 0.5로 0.01로 0.01로 커졌다.\n\n### 2.1\n\n'
```

parameter 186만 개짜리 모델이 원고의 형식인 절 번호, 링크 꼴, 「핵심」 상자 뒤의 서술을 이었지만 뜻은 없다. 같은 숫자를 이어 붙인 둘째 줄은 [7.3장 §2.3](../part07-language-models/07-03-decoding.md#23-반복)의 greedy 반복이다. (나)와 (다)에는 생성을 시키지 않았다. (나)는 왼쪽부터 이어 쓰는 데 필요한 distribution을 학습하지 않고(§3.3), (다)는 창 끝이 아닌 위치가 학습 때 기댄 조건, 곧 정답이 다음 입력 위치에 있다는 것이 생성 때 성립하지 않는다.

> **주의** 두 수를 비교할 수 있는지는 정답 집합과 지표가 같은지로 가린다. (가)의 3.96~3.99 nat와 (나)의 5.82~5.88 nat는 둘 다 정답 token의 평균 NLL이지만 정답 집합이 다르다. (나)는 고른 15% 자리만 맞히고 그 자리의 입력은 80%가 [MASK]다. (가)는 모든 자리의 다음 token을 맞힌다. 그래서 어느 objective가 더 잘 배웠는지 이 수로 말하지 않는다. 같은 위치 top-1은 두 모델에 같은 정답 2,260개(창 452개 × 위치 5개)를 묻고, 다른 것은 각 objective가 허락하는 문맥뿐이다. (가)와 (다)도 정답 집합이 같고 다른 것은 정답이 입력에 보이는지뿐이라, H1이 그 차이를 잰다. (나)는 10,000 step에서 2.9582로, 같은 seed의 1,500 step 5.8795보다 낮았다.

> **핵심** 같은 모델·데이터·step에서 next-token 모델은 정답을 6.7배 많이 받았고, 같은 위치 token을 최소 0.177 더 잘 맞혔다. 정답 수를 맞춘 MLM은 최소 0.197 앞섰지만(seed 하나), update도 6.7배라 양쪽 문맥만의 몫으로 가르지 않는다. 양방향 attention에 next-token loss를 걸면 validation NLL이 0.05 nat 안팎으로 떨어져 답을 베꼈다.

## 5. 그 밖의 objective

next-token prediction과 MLM 말고도 세 칸을 다르게 채운 objective가 있다. [5.7장 §4.3](../part05-architectures/05-07-encoder-decoder.md#43-t5와-whisper)에서 입력 token 일부를 지우거나 망가뜨리고 원래 token을 맞히게 하는 학습 목표를 denoising(잡음 제거) 목표라 불렀고, MLM도 이 종류였다. 아래 표는 대표적인 넷을 같은 칸으로 놓는다. 모두 이 장에서 돌려 보지 않았고, 칸의 내용은 원 논문의 서술이다.

| objective | 입력 손상 | 맞히는 것 | attention mask | 바로 생성 | 쓰는 모델 |
|---|---|---|---|---|---|
| span corruption | token 15%를 골라 지우고, 이어진 span마다 sentinel token 하나로 바꾼다 | 지운 span들을 sentinel로 나눠 이어 붙인 열 | encoder는 fully-visible, decoder는 causal | decoder가 만든다 | T5 |
| denoising(BART) | 임의의 noising: token masking·deletion·text infilling·문장 섞기·문서 회전 | 원래 문서 전체 | encoder는 양방향, decoder는 left-to-right | decoder가 만든다 | BART |
| replaced token detection | 작은 generator가 일부 token을 그럴듯한 token으로 바꾼다 | 모든 위치에서 원래 token인지 바뀐 token인지 | causal mask 없음: 모든 위치를 본다(encoder) | 아니다 | ELECTRA |
| prefix LM | 없음. 열을 무작위 지점에서 prefix와 target으로 나눈다 | target 부분의 다음 token | prefix는 fully-visible, target은 causal | target을 만든다 | T5 논문의 비교 실험 |

**span corruption.** T5의 baseline(기준선) objective는 입력 sequence의 token 15%를 무작위로 골라 지우고, 이어서 지운 token span마다 sentinel token 하나로 바꾼다 [@Raffel2020]. target은 입력에 쓴 sentinel로 나눈 지운 span들과 끝을 표시하는 마지막 sentinel이다 [@Raffel2020]. sentinel은 vocabulary에 더한 special token이고 글의 어느 조각(token)에도 대응하지 않는다 [@Raffel2020]. 예를 들어 token 8개 $x_1, \dots, x_8$에서 $x_3$·$x_4$와 $x_7$을 지우면 입력과 target은 아래와 같다. 보기 쉽게 비율을 15%보다 키웠고, `<S0>`·`<S1>`·`<S2>`는 서로 다른 sentinel이다.

```text
입력:   x1 x2 <S0> x5 x6 <S1> x8
target: <S0> x3 x4 <S1> x7 <S2>
```

지운 token만 맞히게 한 것은 pre-training의 계산 비용을 줄이려는 선택이다 [@Raffel2020]. T5의 최종 설정은 평균 span 길이 3, 원래 sequence의 15%를 망가뜨리는 span corruption objective다 [@Raffel2020].

**BART.** BART는 임의의 noising 함수로 글을 망가뜨리고 원래 글을 복원하도록 sequence-to-sequence(seq2seq) 모델을 학습하는 denoising autoencoder(잡음 제거 오토인코더)다 [@Lewis2020]. 망가진 글을 읽는 bidirectional encoder와 left-to-right autoregressive(자기회귀) decoder로 되어 있고, 원래 문서의 NLL을 최소화한다 [@Lewis2020]. 실험한 손상은 BERT식 token masking, token deletion, text infilling, 마침표 기준 문장 섞기, 무작위 token에서 시작하도록 돌리는 document rotation이다 [@Lewis2020]. text infilling은 길이를 Poisson distribution(푸아송 분포, $\lambda = 3$)에서 뽑은 span 여러 개를 각각 [MASK] token 하나로 바꾼다 [@Lewis2020]. $\lambda$는 Poisson distribution의 평균이라 span 길이는 평균 3 token이다. 큰 BART는 text infilling과 문장 섞기를 함께 써서 문서 token의 30%를 가리고 모든 문장을 섞는다 [@Lewis2020]. autoregressive decoder가 있어 요약 같은 생성 task에 바로 fine-tuning할 수 있다 [@Lewis2020].

**replaced token detection.** ELECTRA는 MLM이 example마다 token의 15%에서만 배워 계산 비용이 크다고 지적한다 [@Clark2020]. 대신 작은 generator network가 뽑은 그럴듯한 token으로 입력 일부를 바꾸고, discriminator(판별 모델)가 token마다 바뀌었는지 맞힌다 [@Clark2020]. task가 가린 일부가 아니라 모든 입력 token 위에 정의되므로 MLM보다 효율적이라는 주장이다 [@Clark2020]. generator는 maximum likelihood로 학습하고, pre-training 뒤 generator는 버리고 discriminator만 fine-tuning한다 [@Clark2020]. loss를 가린 15%에서만 받게 한 변형은 ELECTRA보다 훨씬 나빴고, 저자들은 개선의 큰 몫을 모든 token에서 배우는 데 돌린다 [@Clark2020].

**prefix LM.** prefix LM은 Transformer language model의 mask 패턴만 바꾼 것이다 [@Raffel2020]. sequence의 prefix 부분에는 fully-visible mask를, target 예측에는 causal mask를 쓴다 [@Raffel2020]. language modeling objective로 학습할 때는 label 없는 데이터에서 span을 뽑아 무작위 지점에서 prefix와 target으로 나눈다 [@Raffel2020]. mask의 모양은 [5.7장 §1.3](../part05-architectures/05-07-encoder-decoder.md#13-각-위치가-보는-곳을-정하는-mask)의 prefix mask다.

**비교 결과.** T5 논문의 objective 비교에서 가장 큰 차이는 denoising objective가 language modeling과 token 순서를 되돌리는 deshuffling보다 나았다는 것이고, denoising 변형끼리의 차이는 크지 않아 계산 비용으로 고르면 된다고 결론짓는다 [@Raffel2020]. 다만 그 비교의 「BERT-style」 objective는 망가뜨린 token의 90%를 mask token, 10%를 무작위 token으로 바꾸고 encoder-decoder(인코더-디코더)에서 원래 sequence 전체를 target으로 쓰는 변형이다 [@Raffel2020]. BERT의 80/10/10과 같지 않다. BART 논문의 비교에서는 MLM과 permuted language model(token 1/6을 골라 무작위 순서로 autoregressive하게 생성하는 objective)이 생성 task에서 다른 objective보다 덜 좋았고, 이 둘만 pre-training에 left-to-right autoregressive language modeling을 넣지 않은 모델이었다 [@Lewis2020]. 반대로 left-to-right decoder만으로는 SQuAD에서 성능이 나빴고, 저자들은 classification 판단에 미래 문맥이 중요하기 때문이라고 쓴다 [@Lewis2020].

## 6. BERT형과 GPT형이 다른 objective를 쓰는 까닭

### 6.1 구조가 쓸 수 있는 objective를 정한다

§3.1에서 본 대로 causal mask 없는 encoder에 next-token loss를 걸면 각 단어가 자기 자신을 보게 된다. §4의 leak 조건은 그 가운데 가장 직접적인 경우, 곧 정답 $x_{t+1}$이 다음 위치의 입력에 그대로 있어 attention 한 번으로 닿는 경우를 숫자로 보였다([5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask)). 정답이 입력에 있으면 validation NLL이 0.05 nat 안팎까지 떨어지고, 그 모델은 다음 token을 예측하지 않는다. ELECTRA 저자들도 generator의 대체 없이 모든 위치의 token을 맞히게 하면, 모델이 [MASK] 자리에서만 vocabulary를 예측하고 나머지 자리에서는 입력을 그대로 베끼는 것을 쉽게 배운다고 쓴다 [@Clark2020]. 그래서 앞뒤를 모두 보는 구조에는 입력을 그대로 베끼는 것으로는 답이 되지 않게 정답을 건다. BERT는 고른 자리의 90%를 지우거나 바꾸고, 그대로 둔 10%도 어느 자리인지 모르게 섞는다(§3.1). ELECTRA는 token이 바뀌었는지를 맞히게 해 모든 위치에 정답을 건다(§5).

causal mask를 건 decoder는 반대다. 위치 $t$의 출력은 위치 1~$t$의 입력으로만 정해지므로 다음 token을 볼 수 없다([5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask)). 그래서 입력을 가리지 않고 모든 위치에 정답을 걸 수 있다. 구조와 objective는 따로 고르는 것이 아니라, mask가 허용하는 정답의 위치로 맞물린다.

### 6.2 GPT형: 같은 head로 생성하고 task를 글로 준다

GPT형이 얻는 것은 학습한 그대로 생성할 수 있다는 것이다(§2.3). Radford 등은 언어가 task·입력·출력을 모두 기호의 sequence로 지정하는 유연한 방법을 준다고 쓴다 [@Radford2019]. 그들이 WebText로 학습한 language model은 명시적 지도 없이 question answering·번역·요약 같은 task를 배우기 시작했고, 가장 큰 GPT-2(1.5B parameter)는 zero-shot으로 시험한 language modeling dataset(데이터셋) 8개 가운데 7개에서 그 시점 최고 성능을 냈다 [@Radford2019]. 같은 논문은 실용 면에서 GPT-2의 zero-shot 성능이 아직 쓸 만한 수준과 거리가 멀다고도 적는다 [@Radford2019]. GPT-3 논문은 language model을 키우면 task를 가리지 않는(task-agnostic) few-shot 성능이 크게 오른다고 보고하고 [@Brown2020], 모든 task에 gradient 갱신이나 fine-tuning 없이 글로만 task와 시연을 준다 [@Brown2020].

GPT-3 저자들은 그 설계의 까닭과 대가를 함께 적는다. autoregressive language model은 sample과 likelihood 계산이 모두 쉬워서 이 모델 종류에서 in-context learning을 탐구했고, 그래서 양방향 구조나 denoising 같은 다른 training objective는 넣지 않았다 [@Brown2020]. 그 대가로 빈칸 채우기, 두 내용을 돌아보며 비교하기, 긴 글을 다시 읽고 짧은 답 내기처럼 양방향이 실제로 이로운 task에서 성능이 나쁠 수 있다고 쓴다 [@Brown2020]. 큰 양방향 모델이 fine-tuning에서는 GPT-3보다 강할 것이라는 추측도 적는다 [@Brown2020]. 대부분의 large language model(LLM, 대규모 언어 모델)이 causal decoder 구조로 개발된다는 서베이의 정리는 [5.7장 §5](../part05-architectures/05-07-encoder-decoder.md#5-구조와-쓰임-비교)에서 보았다.

### 6.3 BERT형: 앞뒤를 본 표현을 옮겨 쓴다

BERT형이 얻는 것은 위치마다 앞뒤를 본 표현이다. 모든 sequence의 첫 token은 classification token `[CLS]`이고, 그 마지막 hidden state를 classification task에서 sequence 전체의 표현으로 쓴다 [@Devlin2019]. GLUE fine-tuning에서 새로 들어가는 parameter는 classification layer의 weight $\mathbf{W}$($K \times H$)뿐이다 [@Devlin2019]. $K$는 label 수, $H$는 hidden 크기다. pre-trained BERT는 출력 layer 하나만 더해 fine-tuning해 11개 task에서 그 시점 최고 성능을 냈다 [@Devlin2019].

오른쪽 문맥의 몫은 같은 논문의 ablation이 보인다. 왼쪽 문맥만 쓰는 LTR & No NSP 모델은 MLM 모델보다 모든 task에서 나빴고, MRPC(뉴스 문장 쌍이 같은 뜻인지 가리는 task)와 SQuAD에서 크게 떨어졌다 [@Devlin2019]. SQuAD에서는 token 단위 hidden state에 오른쪽 문맥이 없기 때문이라고 설명한다 [@Devlin2019]. 검색에도 같은 표현을 쓴다. dense passage retrieval(DPR)은 질문 encoder와 passage encoder로 weight를 공유하지 않는 BERT 둘을 쓰고, [CLS] token의 표현을 출력으로 삼아 두 vector(벡터)의 dot product(내적)로 유사도를 잰다 [@Karpukhin2020]. 비교 대상인 BM25는 keyword가 겹치는 정도로 passage를 찾는 전통적인 sparse 검색 방식으로, inverted index로 keyword를 효율적으로 맞춘다 [@Karpukhin2020]. 여러 open-domain 질의응답 dataset에서 이 dense retriever는 Lucene으로 구현한 BM25보다 top-20 passage retrieval accuracy가 9~19%p 높았다 [@Karpukhin2020].

> **핵심** 앞뒤를 모두 보는 encoder에 next-token loss를 걸면 정답을 베끼므로, BERT는 가린 자리만 맞히는 MLM을 쓴다. 앞만 보는 decoder는 모든 위치에 다음 token 정답을 걸 수 있고, 그 출력을 그대로 생성에 쓴다. GPT형은 생성과 글로 주는 task를 얻고 양방향이 필요한 task에서 손해를 볼 수 있다. BERT형은 앞뒤를 본 표현을 classification·질의응답·검색에 옮겨 쓰지만 바로 생성하지 못한다.

## 구조와의 연결

학습 방법을 다루는 장은 이 절에서 세 물음에 답한다. 어떤 구조의 성질 때문에 그 방법이 가능한가, 그 방법이 왜 필요한가, 학습이 어느 weight를 바꾸고 무엇을 그대로 두나. 세 경우의 attention mask와 정답 위치는 §1의 그림에 있다.

**어떤 성질 때문에 가능한가.** 첫째, attention mask 하나가 위치마다 볼 수 있는 곳을 정한다. 같은 block이 causal mask를 걸면 앞만 보고, 걸지 않으면 앞뒤를 본다([5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask), [5.7장 §1.3](../part05-architectures/05-07-encoder-decoder.md#13-각-위치가-보는-곳을-정하는-mask)). 위치 사이로 정보를 옮기는 것은 attention뿐이라([5.6장 §2.2](../part05-architectures/05-06-transformer.md#22-위치마다-같은-weight)), 정답이 다른 위치의 입력에 있으면 그 정답이 흘러들 길이 있는지를 mask가 정한다. leak 조건은 그 길을 열어 둔 경우다. 자기 위치의 입력은 mask로 막을 수 없다. residual connection(잔차 연결)이 입력을 그대로 더하고([5.6장 §3](../part05-architectures/05-06-transformer.md#3-residual-connectionlayernormdropout)), causal mask도 자기 위치는 보게 두기 때문이다([5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask)). 그래서 BERT식 MLM은 맞힐 자리의 90%를 가리거나 바꾸고(§3.1), next-token prediction은 정답을 한 칸 밀어 다음 token으로 건다. 둘째, 모든 위치의 출력이 같은 LM head를 지나 vocabulary 크기의 logit을 낸다([5.4장 §6.1](../part05-architectures/05-04-embeddings-tokens.md#61-출력-layer의-행도-token마다-vector다)). 그래서 어느 위치에든 token 하나를 정답으로 걸 수 있고, 그 위치를 고르는 것이 objective의 둘째 칸이다. 셋째, 정답은 글 자체에서 나온다. 다음 token이든 가린 token이든 사람이 붙인 label이 없다([3.3장 §4.3](../part03-ml-basics/03-03-learning-signals.md#43-왜-pre-training의-신호가-되나)).

**왜 필요한가: 앞 단계만으로 무엇이 모자라나.** [8.1장 §2](08-01-pretraining-representation.md#2-왜-큰-데이터로-넓게-배우나)는 큰 데이터로 먼저 넓게 배운다는 데서 멈췄다. 「pre-training한다」만으로는 어느 위치에서 무엇을 맞히게 할지 정해지지 않는다. 그 선택이 표현의 성질을 정한다. 앞만 본 표현은 LM head를 지나 다음 token의 distribution이 되도록 학습되어 생성에 그대로 쓰이고, 앞뒤를 본 표현은 가린 자리를 양쪽 문맥으로 맞히도록 학습된다. 정답 수를 맞춘 MLM run(seed 하나)은 같은 위치를 더 잘 맞혔다(H3). 다만 step을 6.7배 더 돌린 run이라 그 차이를 양쪽 문맥만의 몫으로 가르지 못한다. 칸을 잘못 맞추면 학습이 답을 베끼는 법을 배운다(H1).

**바꾸는 weight와 그대로 두는 weight.** 두 objective 모두 embedding·모든 block·LM head를 바꾼다. 다른 것은 weight가 아니라 세 칸(입력 가리기, 정답과 그 위치, attention mask)이다. 작은 모델의 부품마다 gradient를 받는지 확인한다. MLM 쪽은 위치 2 하나만 [MASK]로 가리고 그 자리만 맞힌다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(5)
V, D, T, MASK = 50, 16, 8, 50                            # token id 0~49, [MASK] id 50
parts = {"embedding": nn.Embedding(V + 1, D), "position": nn.Embedding(T, D),
         "block": nn.TransformerEncoderLayer(D, 4, 64, dropout=0.0, batch_first=True, norm_first=True),
         "LM head": nn.Linear(D, V + 1)}
w = torch.randint(0, V, (4, T + 1))                      # 창 4개, 길이 T + 1
causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
x_mlm, y_mlm = w[:, :-1].clone(), torch.full((4, T), -100)
y_mlm[:, 2], x_mlm[:, 2] = w[:, 2], MASK                 # 위치 2 하나만 가리고 그 자리만 맞힌다
for name, x, y, mask in (("CLM", w[:, :-1], w[:, 1:], causal), ("MLM", x_mlm, y_mlm, None)):
    for m in parts.values():
        m.zero_grad()
    h = parts["block"](parts["embedding"](x) + parts["position"](torch.arange(T)), src_mask=mask)
    F.cross_entropy(parts["LM head"](h).transpose(1, 2), y).backward()
    got = {k: all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()) for k, m in parts.items()}
    print(name, got, "[MASK] 입력 행:", parts["embedding"].weight.grad[MASK].abs().sum().item() > 0)
```

```text
CLM {'embedding': True, 'position': True, 'block': True, 'LM head': True} [MASK] 입력 행: False
MLM {'embedding': True, 'position': True, 'block': True, 'LM head': True} [MASK] 입력 행: True
```

loss를 한 위치에만 걸어도 모든 부품의 모든 parameter tensor가 gradient를 받았다. 위치 2의 출력은 attention으로 모든 위치의 입력을 보고, 모든 위치의 embedding과 같은 block weight를 거쳐 나오기 때문이다. 두 objective에서 weight는 같고, 다른 것은 세 칸이다. 입력(위치 2의 [MASK]), 정답(다음 token인가 그 자리의 원래 token인가)과 그 위치, 그리고 `src_mask`다. 이 블록의 `TransformerEncoderLayer`는 [5.8장 §4.2](../part05-architectures/05-08-build-transformer.md#42-c3-nntransformerencoderlayer와-대조)에서 직접 짠 block과 대조한 것과 같은 class다. `activation` 인자는 기본값(`relu`)으로 두어, `nn.GELU`를 쓰는 5.8장의 block과 같은 함수는 아니다. 이 블록이 보는 것은 부품마다 gradient를 받는가뿐이다.

| 부품 | next-token prediction(GPT형) | masked language modeling(BERT형) |
|---|---|---|
| 입력 | 글 그대로. weight가 아니다 | 고른 자리를 가리거나 바꾼다(BERT는 15%, 80/10/10). weight가 아니다 |
| token embedding | 바뀐다 | 바뀐다. [MASK] 입력 행이 입력 쪽 gradient를 받는 것은 입력에 [MASK]가 있을 때뿐이다(묶은 BERT는 출력 쪽에서 매 step 받는다, §3.2. AdamW는 gradient가 0인 행도 움직인다, [5.4장 §2.2](../part05-architectures/05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)) |
| learned positional embedding, 모든 block, 마지막 layer normalization(층 정규화) | 바뀐다 | 바뀐다 |
| LM head | 바뀐다. 생성에 그대로 쓴다 | 바뀐다. 다른 task로 옮길 때 떼고 새 head를 단다 |
| attention mask | causal. weight가 아니다 | causal mask 없음. weight가 아니다 |
| loss를 거는 위치 | 모든 위치(다음 token) | 고른 15%(원래 token) |

마지막 layer normalization은 §4의 `TinyTransformer`가 pre-norm이라 쌓은 block 뒤에 하나 더 두는 `ln_f`다([5.6장 §4.1](../part05-architectures/05-06-transformer.md#41-layernorm의-두-자리)). post-norm인 BERT는 block 출력이 이미 layer normalization을 지나므로 이 부품이 필요 없다([5.6장 §4.1](../part05-architectures/05-06-transformer.md#41-layernorm의-두-자리)·[§4.4](../part05-architectures/05-06-transformer.md#44-학습-전-gradient-norm-재기)). 위 코드 블록의 `parts`에는 이 부품이 없다.

BERT의 MLM head는 fully connected layer(완전 연결 층)·activation function(활성화 함수)·layer normalization 뒤에 vocabulary 크기의 출력 layer를 둔 것이고, 그 출력 weight는 word embedding과 묶여 있다 [@HuggingFace2026m]. 문장 classification으로 옮기는 `BertForSequenceClassification`은 MLM head 없이 BERT 본체 위에 `nn.Linear(hidden_size, num_labels)` classifier(분류기)를 새로 둔다 [@HuggingFace2026m]. MLM head를 뗀다는 것은 head의 fully connected layer·layer normalization과 token마다의 출력 bias(편향)를 버리고, 묶인 weight를 출력 projection(투영)으로 쓰지 않는다는 뜻이다 [@HuggingFace2026m]. 묶인 weight는 입력 embedding으로 남는다. 새 head와 본체를 얼마나 바꾸는지는 9.1장에서 정한다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| MLM의 validation NLL과 next-token validation NLL | 둘 다 정답 token의 평균 NLL이지만 정답 집합이 다르다. MLM은 가린 15% 자리를 양쪽 문맥으로, next-token은 모든 자리를 앞 문맥으로 맞힌다. §4의 5.82~5.88 nat와 3.96~3.99 nat는 비교하지 않는다. 두 모델에 같은 정답을 묻는 같은 위치 top-1만 비교한다 |
| masking과 attention mask | MLM의 masking은 입력 token을 [MASK]·무작위 token으로 바꾸는 데이터 쪽 일이다. attention mask는 attention에서 key 위치를 막는 모델 쪽 일이다. MLM은 masking을 하고 causal mask는 걸지 않는다. padding(패딩)이 있으면 padding mask는 건다([5.5장 §5.2](../part05-architectures/05-05-attention.md#52-padding-mask)). next-token prediction은 masking 없이 causal mask를 건다. loss에서 위치를 빼는 `ignore_index`는 또 다른 일이다([5.8장 헷갈리기 쉬운 점](../part05-architectures/05-08-build-transformer.md#헷갈리기-쉬운-점)) |
| BERT의 bidirectional과 bidirectional RNN | bidirectional RNN(양방향 RNN)은 앞에서 읽는 recurrent neural network(RNN, 순환 신경망)와 끝에서 거꾸로 읽는 RNN을 함께 쓴다([5.3장 §3](../part05-architectures/05-03-rnn.md#3-입력과-출력의-모양)) [@Goodfellow2016]. ELMo도 따로 학습한 두 방향 LSTM의 출력을 이어 붙인다. BERT는 하나의 encoder가 모든 layer에서 양쪽 문맥을 함께 본다 [@Devlin2019] |
| denoising autoencoder와 MLM | denoising autoencoder는 망가진 data point를 받아 원래의 data point를 예측하도록 학습한 autoencoder(오토인코더)다 [@Goodfellow2016]. BERT의 MLM은 입력 전체를 복원하지 않고 가린 단어만 예측한다 [@Devlin2019]. BART는 원래 문서 전체를 복원한다(§5) |
| MLM의 −100과 응답에만 거는 loss | 둘 다 `ignore_index`로 위치를 loss에서 뺀다. MLM은 무작위로 고르지 않은 85% 위치를 빼고, causal mask는 걸지 않는다. 9.3장에서 볼, 응답 token에만 loss를 거는 학습은 causal mask를 그대로 두고 prompt 위치를 뺀다. transformers의 `LOSS_MAPPING`에서 `"ForCausalLM"`에 대응하는 loss는 `ForCausalLMLoss`이고, 이 loss는 labels가 −100인 위치를 뺀다 [@HuggingFace2026m]. 그래서 prompt 위치의 labels를 −100으로 두면 같은 loss가 응답 위치에만 걸린다. 세 칸으로 보면 모델 안의 칸인 causal mask와 loss 함수는 next-token prediction과 같다. 다른 것은 학습 글과, 데이터에서 (입력, 정답)을 만드는 규칙 가운데 loss를 거는 위치(둘째 칸)다. next-token prediction에서는 transformers의 data collator가 `mlm=False`면 label을 입력과 같게 두고 padding 자리만 −100으로 뺀다 [@HuggingFace2026m]. 다음 token으로 미는 일은 loss 함수가 한다(§2.2) |
| causal language modeling과 causal inference | causal language modeling의 「causal」은 위치마다 왼쪽 token에만 attend해 뒤를 보지 못한다는 뜻이다 [@HuggingFace2026zc]. Goodfellow 등도 시각 $t$의 상태가 과거와 현재 입력의 정보만 담는 recurrent network를 「causal」 구조라 부른다 [@Goodfellow2016]. 원인과 결과를 추정하는 causal inference(인과 추론)와는 상관없는 말이다 |

## 정리

- objective는 입력을 어떻게 가리나, 어느 위치에서 무엇을 맞히나, attention이 어디를 보나 세 칸으로 정해진다. 모델 쪽에서는 attention mask만 바꾸고, 나머지 두 칸은 데이터에서 (입력, 정답)을 만드는 규칙으로 바꾼다. 그래서 같은 구조의 모델로 두 objective를 모두 학습할 수 있다.
- next-token prediction은 chain rule of probability의 인수마다 cross-entropy를 걸어 길이 $T + 1$ 창 하나에서 정답 $T$개를 얻는다. 위치마다 다음 token의 distribution을 배우고, 그 distribution과 LM head가 그대로 생성에 쓰인다.
- BERT식 MLM은 token 15%를 골라 80/10/10으로 바꾸고 고른 자리만 맞힌다. [MASK]가 fine-tuning에 나오지 않는 불일치를 줄이려는 규칙이고, 그 효과와 알맞은 비율은 설정마다 다르게 보고된다. 위치마다 앞뒤를 본 표현을 배우지만 그대로 생성하지 못한다. 입력과 출력 weight를 묶지 않으면 [MASK]의 입력 embedding 행은 입력에 [MASK]가 있을 때만 gradient를 받는다.
- 같은 작은 Transformer·데이터·1,500 step에서 같은 위치 top-1은 next-token 모델이 MLM 모델보다 모든 위치·seed에서 0.1 넘게 높았다. 정답 수를 맞춘 MLM 모델(seed 하나, forward·backward 6.7배)은 next-token 모델보다 모든 위치에서 0.1 넘게 높았다. 양방향 attention에 next-token loss를 건 leak 조건은 validation NLL이 0.05 nat 안팎으로 떨어져 답을 베꼈다.
- span corruption·BART식 denoising·replaced token detection·prefix LM도 세 칸을 다르게 채운 objective다. GPT형은 생성과 글로 주는 task를 얻는 대신 양방향이 이로운 task에서 손해를 볼 수 있고, BERT형은 앞뒤를 본 표현을 classification·질의응답·검색에 옮겨 쓴다.

## 확인 문제

1. $B = 32$, $T = 128$인 batch에서 step마다 loss를 받는 정답 수는 next-token prediction과 MLM(15%)에서 각각 얼마인가? 1,500 step 동안에는?
2. 80/10/10 규칙을 따르면 입력 token 전체의 몇 %가 [MASK]가 되나? 무작위 token으로 바뀌는 것은?
3. 양방향 attention을 쓰는 모델에 next-token loss를 걸면 무엇이 되나? validation NLL은 어떻게 움직이고, 그 모델로 생성할 수 있나?
4. MLM으로 학습한 모델로 글을 왼쪽부터 바로 이어 쓰지 못하는 까닭은 무엇인가?
5. [MASK] token의 입력 embedding 행은 언제 gradient를 받나? 출력 layer의 [MASK] 행과는 어떻게 다른가?

<details>
<summary>답</summary>

1. next-token prediction은 위치마다 정답이 하나라 step마다 다음 개수다.

    $$B \cdot T = 32 \times 128 = 4{,}096$$

    MLM은 그중 15%를 고르므로 expectation이 $0.15 \times 4{,}096 = 614.4$개이고, 위치마다 따로 고르므로 step마다 흔들린다(§3.1의 batch 1,000개에서 536~684개). 1,500 step 동안 MLM은 약 92만 개(§4의 실행에서 920,644~921,845개)이고, next-token prediction은 다음과 같다.

    $$4{,}096 \times 1{,}500 = 6{,}144{,}000$$

2. 고른 15% 가운데 80%가 [MASK]이므로 $0.15 \times 0.8 = 0.12$, 곧 12%다. 무작위 token으로 바뀌는 것은 $0.15 \times 0.1 = 0.015$, 곧 1.5%이고 BERT 논문이 적은 값과 같다. 무작위로 뽑은 token이 우연히 원래 token과 같으면 바뀌지 않으므로, 실제로 다른 token이 되는 비율은 그보다 아주 조금 작다.
3. 마지막 위치를 뺀 모든 위치 $t$에서 정답 $x_{t+1}$이 같은 입력의 $t + 1$번째 위치에 있고, causal mask가 없어 attention이 그 위치를 본다. 모델은 다음 token을 예측하지 않고 입력에서 베끼는 법을 배운다. §4에서 validation NLL이 1,500 step 뒤 0.0473~0.0494 nat까지 떨어졌다. 이 낮은 값은 좋은 language model이라는 뜻이 아니다. 생성할 때는 입력의 마지막 위치 뒤에 아직 token이 없으므로, 마지막을 뺀 위치에서 배운 베끼기는 쓸 곳이 없다.
4. MLM이 배운 것은 양쪽 문맥이 주어질 때 가린 자리 하나의 distribution이고, 왼쪽 문맥만 주어질 때 다음 token의 distribution $p(x_{t+1} \mid x_{\le t})$가 아니다. 생성은 chain rule of probability의 이 인수를 왼쪽부터 하나씩 채우는 일인데, MLM은 그 distribution을 학습하지 않는다. 글 끝에 [MASK]를 두고 넣으면 출력은 나오지만, 그 자리가 학습 때 언제나 오른쪽 문맥이 있던 위치라면 학습이 맞추도록 한 distribution이 아니다. 또 causal mask가 없어 token을 하나 붙일 때마다 앞 위치의 출력도 모두 바뀐다.
5. 입력 embedding은 그 step의 입력에 쓰인 행만 gradient를 받으므로, [MASK] 입력 행은 MLM pre-training에서 입력에 [MASK]가 들어간 step에만 받는다. fine-tuning에서는 입력에 [MASK]가 없어 받지 않는다. 출력 layer의 행은 softmax가 모든 logit을 함께 쓰므로 매 step 모두 받는다. [MASK]는 정답이 되는 일이 없어, 출력 [MASK] 행의 gradient는 언제나 그 확률을 낮추는 방향이다. 입력과 출력 weight를 묶은 모델이면 같은 행이 출력 쪽 gradient를 매 step 받는다.

</details>

## 더 읽을거리

- [@Devlin2019] §3.1과 부록 A.1·C.2. MLM의 80/10/10 규칙의 까닭과 masking 전략 ablation.
- [@Radford2018] §3.1·§5. next-token objective의 식과, pre-training이 왜 다른 task에 도움이 되는지에 대한 가설.
- [@Raffel2020] §3.2·§3.3. 같은 조건에서 구조(mask)와 objective를 나란히 바꾼 비교.
- [@Clark2020] §3.5. ELECTRA가 MLM보다 나은 까닭이 어디서 오는지 가르는 ablation과 replaced token detection.
- [@Wettig2023] §3·§7. masking 비율을 모델 크기별로 다시 잰 결과와, 40% masking에서 80/10/10 규칙을 다시 본 비교.
- [@Brown2020] §5. autoregressive objective를 고른 까닭과 그 대가.
