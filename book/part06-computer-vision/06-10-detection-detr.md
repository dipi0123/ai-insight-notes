# 6.10 object detection II: DETR 계열

> **수준** L4 · **선수** [5.6 Transformer block](../part05-architectures/05-06-transformer.md), [5.7 encoder·decoder·encoder-decoder](../part05-architectures/05-07-encoder-decoder.md), [6.6 detection 평가: 예측-정답 matching과 AP·mAP](06-06-detection-evaluation.md), [6.7 image segmentation](06-07-segmentation.md) · **이 장의 질문** 검출을 집합 예측으로 보면 무엇이 달라지나? object query와 Hungarian 매칭은 무엇인가? 같은 방식이 분할(Mask2Former)로 어떻게 이어지나?

## 한눈에

- DETR은 object detection(객체 검출)을 set prediction(집합 예측)으로 본다. decoder(디코더)가 크기가 정해진 $N_q$개의 예측 집합을 한 번에 내고, 정답 집합을 no object(∅, 물체 없음)로 채워 같은 크기로 맞춘 뒤, 둘을 일대일로 대응시키는 bipartite matching(이분 매칭)으로 loss(손실)를 센다. 원 논문은 이렇게 해서 anchor 생성과 non-maximum suppression(NMS, 비최대 억제) 같은 손으로 짠 부품이 필요 없어진다고 주장한다. 이 주장은 COCO에서 300~500 epoch 학습한 모델의 결과다.
- matching(매칭)은 cost matrix(비용 행렬)에서 정답마다 서로 다른 query(쿼리)를 골라 비용 합을 가장 작게 하는 assignment problem(할당 문제)이다. 할당은 $N_q!/(N_q - M)!$가지이고, query 10개·정답 6개면 151,200가지라 모두 세어 볼 수 있다. DETR은 이 할당을 Hungarian algorithm으로 푼다. 학습의 matching은 이미지 하나의 정답 전체를 한꺼번에 보고 비용 합을 최소로 하며, [6.6장](06-06-detection-evaluation.md#12-coco-평가-코드의-규칙)의 평가 matching은 score 순으로 하나씩 정하는 greedy 절차다.
- object query는 decoder에 넣는 학습하는 vector(벡터) $N_q$개다. query들은 self-attention으로 서로를 보고 cross-attention으로 이미지 feature(특징)를 본다. 일대일 matching에서는 같은 물체를 가리킨 둘째 query가 ∅를 배우므로, 중복을 지우는 일을 NMS 대신 학습이 맡는다.
- 작은 DETR(query 10개)과 6.5장의 anchor detector(검출기)를 합성 도형에서 다섯 seed(시드)씩 학습했다. NMS 없이 이미지당 중복 예측은 작은 DETR이 적었고(0.93 대 1.44), NMS가 올린 AP50(IoU 0.5에서 잰 average precision(AP, 평균 정밀도))도 작았다(+0.022 대 +0.172). 다만 1,500 step의 작은 DETR은 덜 학습되어 중복이 남았고, NMS를 더한 AP50도 0.666으로 anchor detector의 0.893보다 낮았다. 여기서 중복은 정답을 보지 않고, score 순으로 앞선 같은 class(클래스) 예측과 IoU가 0.5보다 큰 예측을 센 것이라 6.5장 §7의 중복(이미 맞힌 정답을 또 가리킨 예측)과 정의가 다르다.
- MaskFormer와 Mask2Former는 query마다 class 하나와 mask(마스크) 하나를 내는 mask classification(마스크 분류)으로 같은 틀을 segmentation(분할)에 쓴다. mask는 query embedding(임베딩)에서 만든 mask embedding과 위치마다의 pixel embedding의 dot product(내적)에 sigmoid(시그모이드)를 씌운 것이다. Mask2Former는 cross-attention을 앞 layer(층)가 예측한 mask 안으로 제한하는 masked attention으로 semantic segmentation(의미론적 분할), instance segmentation(인스턴스 분할), panoptic segmentation(파놉틱 분할)을 한 구조로 다룬다.

## 1. 검출을 set prediction으로

[6.5장 §7](06-05-detection-classic.md#7-작은-detector-학습)의 anchor detector는 위치마다 둔 anchor box(앵커 박스)를 IoU로 정답에 배정했다([6.5장 §4.3](06-05-detection-classic.md#43-정답에-배정하기)). 정답 하나에 positive anchor가 여럿일 수 있는 다대일 배정이라, 학습한 detector는 한 물체에 비슷한 bounding box(경계 상자)를 여러 개 내고 그 중복을 NMS가 지웠다([6.5장 §5](06-05-detection-classic.md#5-nms)). 배정 규칙과 NMS threshold(임곗값)는 모두 사람이 정한 값이다.

DETR(DEtection TRansformer)은 object detection을 직접적인 set prediction 문제로 본다 [@Carion2020]. decoder를 한 번 통과해 크기가 정해진 $N$개(원 논문의 기호로, 이 장은 §2.1부터 $N_q$로 쓴다)의 예측 집합을 내고, $N$은 이미지 안 보통의 물체 수보다 훨씬 크게 잡는다 [@Carion2020]. 그러면 정답 집합이 예측 집합보다 작다. 그래서 정답 집합 $y$도 ∅로 채워 크기 $N$의 집합으로 본다 [@Carion2020]. 학습 중 bipartite matching이 예측과 정답 box를 하나씩 고유하게 대응시키고, 대응되는 정답이 없는 예측은 ∅ class를 내야 한다 [@Carion2020]. [1.2장 §3.3](../part01-big-picture/01-02-naming-axes.md#33-같은-축의-이름끼리만-비교할-수-있다)에서 convolutional neural network(CNN, 합성곱 신경망)에 Transformer를 더한 detector의 예로 든 모델이 이것이다.

집합에는 순서가 없다. 정답 물체 세 개를 어떤 순서로 적어도 같은 정답이고, 예측 $N$개의 자리 하나하나를 slot이라 하면, 어느 slot이 어느 물체를 맡을지도 미리 정해져 있지 않다. 그래서 set prediction의 loss는 예측의 순서를 바꿔도 값이 같아야 한다 [@Carion2020]. 보통은 Hungarian algorithm(§2.3)으로 정답과 예측 사이의 bipartite matching을 찾는 loss를 설계하며, 이것이 순서와 상관없는 loss와 정답마다 고유한 대응을 보장한다 [@Carion2020]. DETR의 matching loss는 예측 하나를 정답 하나에 고유하게 배정하고 예측의 순서와 상관없어서, 예측을 병렬로 낼 수 있다 [@Carion2020].

이 관점에서 저자들은 두 가지를 주장한다. 대부분의 detector는 거의 같은 중복 예측을 피하려고 NMS 같은 후처리를 쓰지만, direct set prediction에는 후처리가 없다 [@Carion2020]. 그리고 DETR은 spatial anchor나 NMS처럼 task(과제)에 대한 사전 지식을 담은 hand-designed component를 빼서 검출 파이프라인을 단순하게 한다 [@Carion2020]. 같은 논문의 COCO 실험에서 DETR은 크게 다듬은 Faster R-CNN baseline(기준선)과 비슷한 결과를 낸다 [@Carion2020]. 이 결과는 ImageNet으로 pre-training(사전학습)한 ResNet backbone(백본)에 500 epoch를 학습한 조건의 것이고, ablation은 300 epoch로 학습했다(§6). 이 장 §5는 작은 DETR을 CPU에서 몇 분 학습해 NMS의 효과가 어떻게 달라지는지 잰다.

> **핵심** DETR은 예측 $N$개의 집합과 ∅로 채운 정답 집합을 일대일로 matching해 loss를 센다. matching은 순서와 상관없어야 하므로, slot에 정해진 역할이 없고 어느 query가 어느 물체를 맡을지는 matching이 이미지마다 정한다.

## 2. 일대일 matching

### 2.1 assignment problem

이미지 하나에 정답이 $M$개, query가 $N_q$개 있다고 하자. Carion 등의 식과 표가 query 수를 $N$으로 쓰는데, 이 장의 $N_q$와 같은 양이다. 정답 $j$와 query $i$의 비용 $C_{ji}$를 모아 shape `(M, N_q)`인 cost matrix를 만든다. 비용이 작을수록 그 query의 예측이 그 정답과 잘 맞는다는 뜻이다(비용의 식은 §4). 일대일 matching은 정답마다 서로 다른 query를 하나씩 골라, 고른 칸의 비용 합을 가장 작게 하는 것이다. 이것을 assignment problem이라 한다.

Carion 등은 이것을 ∅로 채운 크기 $N$의 두 집합 사이에서 pair-wise matching cost의 합이 가장 작은 순열 $\hat{\sigma}$를 찾는 것으로 쓴다 [@Carion2020].

$$\hat{\sigma} = \underset{\sigma \in \mathfrak{S}_N}{\arg\min} \sum_{i=1}^{N} \mathcal{L}_{\text{match}}\big(y_i, \hat{y}_{\sigma(i)}\big)$$

$\mathfrak{S}_N$은 $N$개 원소의 순열 전체, $y_i$는 $i$번째 정답(∅일 수도 있다), $\hat{y}_{\sigma(i)}$는 순열 $\sigma$가 그 정답에 준 예측, $\mathcal{L}_{\text{match}}$는 정답과 예측 한 쌍의 비용이다. 정답이 ∅인 칸의 비용은 예측에 의존하지 않는 상수다 [@Carion2020]. 그래서 ∅ 칸이 어느 query에 가든 합이 같고, 실제로 고르는 것은 진짜 정답 $M$개에 줄 query $M$개다. 이 장의 matcher는 처음부터 ∅를 넣지 않고 `(M, N_q)` cost matrix에서 고른다. DETR 공식 구현도 효율을 위해 정답에 ∅를 넣지 않고, 정답과 가장 좋은 예측들을 1:1로 matching한 뒤 나머지를 ∅로 취급한다 [@Carion2020].

할당의 가짓수는 정답 0에 줄 query를 $N_q$개 가운데 고르고, 정답 1에는 남은 $N_q - 1$개 가운데 고르는 식이므로 다음과 같다.

$$N_q \times (N_q - 1) \times \cdots \times (N_q - M + 1) = \frac{N_q!}{(N_q - M)!}$$

정답 2개와 query 4개의 cost matrix로 손 계산을 한다. 가짓수는 $4 \times 3 = 12$다.

| | query 0 | query 1 | query 2 | query 3 |
|---|---|---|---|---|
| 정답 0 | 0.2 | 0.9 | 0.5 | 0.8 |
| 정답 1 | 0.1 | 0.7 | 0.9 | 0.6 |

두 정답 모두 query 0이 가장 싸다. 정답 0에 query 0을 주면 정답 1은 남은 것 가운데 query 3(0.6)을 받아 합이 0.8이다. 정답 1에 query 0을 주면 정답 0은 query 2(0.5)를 받아 합이 0.6이다. 나머지 열 가지는 이보다 크다. 정답을 차례로 보며 남은 query 가운데 가장 싼 것을 주는 greedy 방식은 정답 0부터 보면 0.8을 고른다. 정답 0이 query 0을 먼저 가져간 탓에 정답 1이 비싼 query를 받는다. 최적 할당은 정답 하나만 보고 정할 수 없고, 정답 전체를 함께 봐야 한다.

```python
import itertools
import math
import torch

cost = torch.tensor([[0.2, 0.9, 0.5, 0.8],                 # 정답 0의 query 0~3 비용
                     [0.1, 0.7, 0.9, 0.6]])                # 정답 1
M, N_q = cost.shape
perms = torch.tensor(list(itertools.permutations(range(N_q), M)))   # 모든 할당 (가짓수, M)
total = cost[torch.arange(M), perms].sum(-1)              # 할당마다 비용 합
print(len(perms), math.perm(N_q, M), perms[total.argmin()].tolist(), round(total.min().item(), 4))
greedy, used = [], set()                                  # 정답 순서대로 남은 query 중 가장 싼 것
for j in range(M):
    q = min((c, i) for i, c in enumerate(cost[j].tolist()) if i not in used)[1]
    greedy.append(q)
    used.add(q)
print(greedy, round(sum(cost[j, q].item() for j, q in enumerate(greedy)), 4))
print(math.perm(10, 6), math.perm(100, 3))
```

```text
12 12 [2, 0] 0.6
[0, 3] 0.8
151200 970200
```

`perms`의 행 하나가 할당 하나다. 행의 $j$번째 값이 정답 $j$에 준 query 번호다. `cost[torch.arange(M), perms]`는 모든 할당의 고른 칸을 한 번에 꺼내 `(12, 2)`를 만들고, 행마다 더하면 할당마다의 비용 합이다. 최적 할당은 정답 0에 query 2, 정답 1에 query 0이고 합이 0.6이다. greedy는 [0, 3]으로 0.8이다. 마지막 줄은 query 10개·정답 6개와 query 100개·정답 3개의 가짓수다.

### 2.2 직접 구현: 모든 할당을 세는 matcher

이 장 §5의 작은 DETR은 query가 10개이고 합성 도형([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형))의 정답은 이미지당 1~6개다. 할당은 많아야 151,200가지다. [`matcher.py`](../code/part06/06-10-detection-detr/README.md)는 $(N_q, M)$마다 위 코드의 `perms` 표를 한 번 만들어 두고, 학습 step마다 gather 한 번으로 모든 할당의 비용 합을 센 뒤 가장 작은 것을 고른다. 정답 수가 같은 이미지끼리 묶으면 표 하나로 묶음 전체를 센다. 최소값이 같은 할당이 여럿이면 표의 앞 행을 고른다.

구현이 정의와 같은지 정의 그대로의 느린 구현과 대조했다. 무작위 cost matrix 200개(정답 0~5개·query 1~8개(정답 수 이상)인 180개와 정답 6개·query 10개인 20개)에서 itertools로 모든 할당을 돌며 float64로 합을 센 구현과 비교하면 최소 비용과 할당이 200개 모두 같았고 비용 합의 차이는 최대 0이었다. 정답 6개·query 10개인 cost matrix 32개 묶음 하나를 푸는 데 17.9 ms가 걸렸다(Apple M5 Pro CPU, torch thread 6개).

이 방법은 query가 적을 때만 쓸 수 있다. query 100개·정답 3개면 970,200가지이고, COCO 2017 train에는 한 이미지에 물체가 63개까지 있다 [@Carion2020]. 그런 이미지에서는 모든 할당을 셀 수 없다.

### 2.3 Hungarian algorithm

DETR은 선행 연구를 따라 이 최적 할당을 Hungarian algorithm으로 효율적으로 계산한다 [@Carion2020]. 공식 구현은 cost matrix를 CPU로 옮겨 이미지마다 `scipy.optimize.linear_sum_assignment`로 할당을 푼다 [@Carion2020]. matcher는 이미지마다 (예측 index, 정답 index) 쌍을 돌려주고, 그 길이는 $\min(N_q, M)$이다 [@Carion2020]. 이 장은 Hungarian algorithm을 구현하지 않는다. assignment problem을 모든 할당을 세지 않고 푸는 방법이 있다는 것과, 그 방법이 내는 할당이 §2.2의 matcher와 같은 최소 비용 할당이라는 것만 쓴다. 최소값이 같은 할당이 여럿일 때 어느 것을 고르는지는 구현마다 다를 수 있다.

### 2.4 학습의 matching과 평가의 matching

matching이라는 이름은 [6.6장 §1](06-06-detection-evaluation.md#1-예측과-정답-맞추기)의 평가에도 나왔다. 둘은 하는 일이 다르다.

| | 학습의 matching(이 장) | 평가의 matching(6.6장) |
|---|---|---|
| 목적 | loss를 셀 때 어느 query가 어느 정답을 배울지 정한다 | 예측이 맞았는지(true positive(TP, 참 양성)인지 false positive(FP, 거짓 양성)인지) 판정한다 |
| 단위 | 이미지 하나, class 구분 없이 정답 전체 | (이미지, class) 쌍마다 따로 |
| 기준 | class 확률과 box 거리로 만든 비용 합의 최소 | score 순으로 하나씩, IoU threshold 이상인 남은 정답 중 IoU 최대 |
| 방식 | 정답 전체를 함께 보는 최적 할당 | greedy, 먼저 본 예측이 정답을 차지한다 |
| 대응되는 것이 없으면 | ∅를 배운다 | FP 또는 false negative(FN, 거짓 음성)가 된다 |

공통점도 있다. 둘 다 정답 하나에 예측 하나만 대응시킨다. Carion 등은 학습의 matching이 proposal이나 anchor를 쓰는 detector가 그것을 정답에 배정하는 heuristic 규칙과 같은 역할을 하지만, 중복 없이 set prediction을 직접 하려고 일대일 matching을 찾는다는 점이 다르다고 쓴다 [@Carion2020]. 6.5장의 anchor 배정은 학습 쪽 규칙이라 이 표의 「학습의 matching」 열과 같은 자리에 있고, 다대일이라는 것이 다르다.

> **핵심** 학습의 matching은 정답 전체를 함께 보고 비용 합이 가장 작은 일대일 할당을 고른다. 평가의 matching은 score 순 greedy다. 이름은 같아도 목적과 규칙이 다르다.

## 3. DETR의 구조와 object query

### 3.1 세 부품

DETR은 feature를 뽑는 CNN backbone, encoder-decoder(인코더-디코더) Transformer, 최종 검출을 내는 단순한 feed-forward network(FFN) 세 부품으로 되어 있다 [@Carion2020]. backbone은 입력 $3 \times H_0 \times W_0$에서 $C \times H \times W$ feature map을 만들고, 보통 $C = 2048$, $H = H_0/32$, $W = W_0/32$다 [@Carion2020]. [6.4장 §2.1](06-04-backbone-neck-head.md#21-stage-출력과-stride)의 이름으로는 stride 32인 $C_5$다.

encoder(인코더) 앞에서 1×1 convolution(합성곱)이 channel(채널)을 $C$에서 더 작은 $d$로 줄인다 [@Carion2020]. encoder는 sequence(시퀀스)를 받으므로 공간 차원을 하나로 펼쳐 $d \times HW$로 만든다 [@Carion2020]. feature map의 위치 하나가 token(토큰) 하나가 되는 셈이다. [6.3장 §1.1](06-03-vit-swin.md#11-patch-embedding에-더하는-부품-셋)의 ViT가 patch(패치)를 token으로 삼았다면, DETR은 CNN이 이미 줄여 놓은 feature map의 위치를 token으로 삼는다. encoder layer는 multi-head self-attention과 FFN으로 된 표준 구조다 [@Carion2020]. [5.6장 §1](../part05-architectures/05-06-transformer.md#1-block-한-장의-그림)의 block 그대로다.

decoder는 [5.7장 §4.1](../part05-architectures/05-07-encoder-decoder.md#41-encoder가-한-번-읽고-decoder가-보며-만든다)의 decoder block을 쌓은 것이다. 다만 원래 Transformer처럼 한 위치씩 차례로 만들지 않고, 각 decoder layer에서 $N_q$개 물체를 병렬로 decode한다 [@Carion2020]. causal mask가 없다. decoder의 cross-attention은 [5.5장 §4](../part05-architectures/05-05-attention.md#4-self-attention과-cross-attention)의 것으로, query는 decoder 쪽 $N_q$개에서, key(키)·value(값)는 encoder 출력 $HW$개에서 온다. attention weight는 `(N_q, HW)`다.

### 3.2 2차원 sinusoidal positional encoding

[5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)에서 본 대로 Transformer block은 위치를 보지 않는다. Carion 등도 transformer가 permutation-invariant이므로 고정 positional encoding(위치 인코딩)을 각 attention layer의 입력에 더한다고 쓴다 [@Carion2020]. 원 논문이 permutation-invariant라 부른 이 성질, 곧 입력 순서를 바꾸면 출력도 같은 순서로 바뀔 뿐인 성질을 이 책은 5.6장에서처럼 permutation equivariance라 부른다. 이미지의 위치는 (행, 열) 두 좌표다. DETR의 spatial positional encoding은 원 Transformer의 encoding을 2차원으로 넓힌 고정 절대 encoding이다. 두 공간 좌표 각각에 주파수가 다른 sine·cosine $d/2$개를 따로 쓰고 이어 붙여 $d$ channel을 만든다 [@Carion2020]. 공식 구현은 세로 encoding을 먼저, 가로 encoding을 뒤에 channel 축으로 이어 붙여 `(B, d, H, W)`를 만든다 [@Carion2020].

[5.6장 §5.2](../part05-architectures/05-06-transformer.md#52-sinusoidal-positional-encoding)의 1차원 식을 행 번호와 열 번호에 따로 쓰면 된다.

```python
import torch

def sine_1d(n, dim):                                       # 5.6장 §5.2의 표 (n, dim)
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = 10000 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    pe = torch.zeros(n, dim)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe

def sine_2d(h, w, d):                                      # 세로·가로에 d/2씩, 이어 붙여 (d, h, w)
    py, px = sine_1d(h, d // 2), sine_1d(w, d // 2)
    pe = torch.cat([py[:, None, :].expand(h, w, -1), px[None, :, :].expand(h, w, -1)], dim=-1)
    return pe.permute(2, 0, 1)

pe = sine_2d(8, 8, 128)
print(tuple(pe.shape))
print((pe[:64, 3, 0] - pe[:64, 3, 7]).abs().max().item(), (pe[64:, 0, 5] - pe[64:, 6, 5]).abs().max().item())
print((pe[:64, 2, 4] - pe[:64, 5, 4]).abs().max().item(), (pe[64:, 2, 1] - pe[64:, 2, 6]).abs().max().item())
```

```text
(128, 8, 8)
0.0 0.0
1.8682217597961426 1.819112777709961
```

8×8 격자에 $d = 128$이면 shape가 `(128, 8, 8)`이다. 앞 64 channel은 행 번호만으로 정해져서, 같은 행의 0열과 7열에서 정확히 같다. 뒤 64 channel은 열 번호만으로 정해져서, 같은 열의 0행과 6행에서 같다. 셋째 줄은 행이 다르면 앞 절반이, 열이 다르면 뒤 절반이 달라진다는 것이다. 위치 하나의 vector는 「몇째 행인가」의 sinusoid와 「몇째 열인가」의 sinusoid를 이어 붙인 것이다. 공식 구현은 기본으로 좌표를 이미지 안 위치의 비율로 바꿔 0~$2\pi$ 범위에 놓는 normalize를 하고 [@Carion2020], 이 코드는 5.6장처럼 정수 위치를 그대로 쓴다.

이것은 [6.3장 §3.6](06-03-vit-swin.md#36-position-embedding을-새-해상도에-맞추기)의 2차원 interpolation(보간)과 다른 일이다. 그쪽은 학습한 위치 표를 새 해상도의 격자에 맞춰 늘리는 것이고, 여기서는 식으로 정한 고정 encoding을 두 축에 따로 만드는 것이다. 공식 구현에는 행·열 embedding을 이어 붙이는 학습하는 절대 위치 embedding도 선택지로 있다 [@Carion2020]. 원 논문의 ablation(ResNet-50, COCO val)에서는 학습하는 spatial encoding을 attention마다 넣어도 고정 sine과 비슷했다 [@Carion2020]. spatial encoding을 모두 빼고 object query만 넣으면 baseline보다 7.8 AP 낮았고, sine encoding을 입력에 한 번만 넣으면 1.4 AP 낮았다 [@Carion2020]. 이 장의 작은 DETR(§3.5)은 learned positional embedding `(64, 128)`을 encoder 입력에 한 번 더한다.

### 3.3 object query

decoder도 query 축에 대해 permutation equivariance를 가지므로, $N_q$개의 입력 embedding이 서로 달라야 서로 다른 결과를 낸다. 이 입력 embedding은 이 책의 말로 learned positional embedding이다. 원 논문은 이것을 learnt positional encoding이라 부르고, object query라는 이름을 붙인다 [@Carion2020]. object query는 encoder의 positional encoding처럼 decoder의 각 attention layer 입력에 더한다 [@Carion2020]. 공식 구현에서 decoder 입력은 0으로 시작하고, object query는 위치처럼 따로 넘겨 layer마다 더한다 [@Carion2020]. self-attention에서는 query·key에 object query를 더하고 value는 그대로 두며, cross-attention에서는 query에 object query를, key에 encoder 쪽 spatial positional encoding을 더하고 value는 encoder 출력 그대로다 [@Carion2020].

query가 모두 같은 값이라면 무엇이 문제인가. decoder의 모든 연산은 query 축의 순서를 보지 않으므로([5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)), 같은 vector $N_q$개를 넣으면 같은 출력 $N_q$개가 나온다. 예측 $N_q$개가 모두 같은 box를 가리키게 된다. object query가 서로 다르기 때문에 slot마다 다른 예측이 나온다. 이 vector는 이미지와 상관없는 parameter(파라미터)이고 학습으로 정해진다. 어느 slot이 어느 물체를 맡을지는 미리 정해 두지 않고, 학습 중 이미지마다 matching이 정한다.

slot 수가 예측의 상한이다. DETR은 설계상 query slot 수보다 많은 물체를 예측할 수 없고 [@Carion2020], 원 논문의 모델은 모두 $N_q = 100$으로 학습했다 [@Carion2020]. COCO 2017은 이미지당 평균 7개, train에서 최대 63개 instance가 있다 [@Carion2020].

### 3.4 head와 출력 형식

최종 예측 FFN은 둘이다. box는 ReLU를 쓰고 hidden 차원이 $d$인 3층 multilayer perceptron(MLP, 다층 퍼셉트론)이 내고, class는 softmax(소프트맥스)를 거는 fully connected layer(완전 연결 층)가 낸다 [@Carion2020]. box는 입력 이미지 크기에 대한 비율로 나타낸 중심 좌표와 height(높이)·width(너비)다 [@Carion2020]. 공식 구현은 box 출력에 sigmoid를 씌워 0~1로 만든다 [@Carion2020]. class에는 slot에 물체가 없음을 나타내는 특별한 class ∅를 더하고, 이 class는 표준 검출의 background class와 비슷한 역할을 한다 [@Carion2020]. 그래서 class 출력은 $K + 1$개다.

공식 구현의 출력 `pred_logits`는 shape `[batch_size × num_queries × (num_classes + 1)]`이고, `pred_boxes`는 이미지마다 크기에 대해 $[0, 1]$로 normalize한 좌표다 [@Carion2020]. transformers 라이브러리의 DETR 출력도 같은 관례다. `logits`는 ∅를 포함한 class logit(로짓)으로 shape가 `(batch_size, num_queries, num_classes + 1)`이고 [@HuggingFace2026q], `pred_boxes`는 `(batch_size, num_queries, 4)`의 (center_x, center_y, width, height)로 이미지 크기에 대해 $[0, 1]$로 normalize한 좌표다 [@HuggingFace2026q]. 픽셀 단위 box는 `post_process_object_detection()`으로 얻는다 [@HuggingFace2026q]. pre-trained detector를 내 데이터에 맞추는 일은 9.7장에서 보는데, 그때 받는 출력이 이 모양이다.

출력을 [6.5장 §1.1](06-05-detection-classic.md#11-고정-크기-출력에서-길이가-다른-목록으로)의 예측 목록으로 바꿔 본다. ∅를 뺀 class 확률의 최댓값을 score로 쓰고, cxcywh를 픽셀 단위 xyxy로 바꾼다([6.5장 §1.2](06-05-detection-classic.md#12-box를-적는-세-방식)).

```python
import torch

logits = torch.tensor([[[2.0, 0.1, -1.0, 0.5], [0.0, 0.2, 0.1, 3.0]]])   # (B, N_q, K + 1), 마지막이 ∅
boxes = torch.tensor([[[0.25, 0.5, 0.2, 0.3], [0.7, 0.7, 0.1, 0.1]]])    # (B, N_q, 4) cxcywh 0~1
prob = logits.softmax(-1)
scores, labels = prob[..., :-1].max(-1)                                  # ∅를 뺀 K개 class 중 최댓값
cx, cy, w, h = (boxes * 64).unbind(-1)                                   # 64×64 이미지
xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
print([round(v, 4) for v in prob[0, :, -1].tolist()])                    # query마다 ∅ 확률
print([round(v, 4) for v in scores[0].tolist()], labels[0].tolist())
print([[round(v, 1) for v in box] for box in xyxy[0].tolist()])   # 픽셀 xyxy
```

```text
[0.1569, 0.8579]
[0.703, 0.0522] [0, 1]
[[9.6, 22.4, 22.4, 41.6], [41.6, 41.6, 48.0, 48.0]]
```

query 0은 class 0의 확률이 가장 높아 score 0.703로 남고, query 1은 ∅ 확률이 0.8579라 score가 0.0522밖에 안 된다. score threshold를 0.5로 걸면 query 1이 빠지지만, §5.1에서 쓰는 0.05에서는 남는다. Carion 등은 inference(추론) 때 ∅를 낸 slot을 버리는 대신 둘째로 높은 class와 그 confidence로 바꾸면 AP가 2 오른다고 보고한다 [@Carion2020]. ∅를 뺀 class 가운데 최댓값을 score로 쓰는 위 코드가 그 처리다. 낮은 score의 예측도 목록에 남아야 AP 계산의 recall(재현율)이 늘어날 수 있기 때문이다([6.6장 §3.1](06-06-detection-evaluation.md#31-38장의-ap와-같은-것과-다른-것)).

> **표준과 관례** 공식 구현의 forward docstring은 `pred_boxes`를 (center_x, center_y, height, width)로 적지만, 같은 구현의 `box_cxcywh_to_xyxy`는 (x_c, y_c, w, h) 순서로 풀어 $(x_c - w/2, y_c - h/2, x_c + w/2, y_c + h/2)$를 만든다 [@Carion2020]. transformers 문서는 (center_x, center_y, width, height)로 적는다 [@HuggingFace2026q]. 실제 순서는 width가 먼저다. 문서의 글보다 변환 코드를 보고 확인한다.

### 3.5 작은 DETR

§5에서 학습할 작은 DETR을 원 DETR과 나란히 놓는다.

| 부품 | 원 DETR(COCO) | 이 장의 작은 DETR |
|---|---|---|
| backbone | ImageNet pre-trained ResNet-50, $C_5$(stride 32) [@Carion2020] | [6.4장 §2.2](06-04-backbone-neck-head.md#22-이-부의-작은-backbone)의 작은 backbone, $C_3$(stride 8), pre-training 없이 학습 |
| token | $HW = H_0 W_0/32^2$개 | 64×64 입력에서 8×8 = 64개 |
| 폭 $d$, head 수, FFN | 256, 8, 2048 [@Carion2020] | 128, 4, 256 |
| encoder·decoder layer | 6·6 [@Carion2020] | 2·3 |
| object query | 100 [@Carion2020] | 10 |
| 위치 | 고정 2차원 sine, encoder self-attention의 query·key와 decoder cross-attention의 key에 [@Carion2020] | 학습하는 embedding `(64, 128)`, encoder 입력에 한 번 |
| object query를 더하는 곳 | self-attention의 query·key와 cross-attention의 query(value에는 더하지 않는다) [@Carion2020] | decoder layer마다 입력 전체 |
| dropout(드롭아웃) | 0.1 [@Carion2020] | 0 |

위치와 object query를 더하는 곳이 원 DETR과 다른 까닭은 PyTorch의 layer에 있다. `nn.TransformerDecoderLayer.forward`는 decoder 입력 `tgt`와 encoder 마지막 layer의 출력 `memory`, mask 인자를 받고 [@PyTorch2026q], 위치 encoding을 따로 받는 인자가 없다. 그래서 이 장은 layer 안을 고치지 않고, 위치 embedding은 encoder 입력에, object query는 decoder layer마다 입력에 더한다. 원 DETR처럼 query·key에만 더하려면 attention layer를 직접 짜야 한다. decoder 3층은 하나씩 따로 만든다. `nn.TransformerDecoder`로 layer를 쌓으면 모든 layer가 같은 parameter로 초기화되므로, 문서는 만든 뒤 직접 초기화하기를 권한다 [@PyTorch2026q].

![작은 DETR의 tensor(텐서) 흐름](../figures/06-10-detr-flow.svg)

그림: 작은 DETR의 tensor 흐름이다. encoder 출력 memory는 decoder 3층 모두에서 cross-attention의 key·value로 쓰이고, 세 layer의 출력마다 같은 head가 예측을 낸다.

shape를 따라간다. 폭 $d$를 코드와 아래 parameter 식에서는 5.6장처럼 $D$로 쓴다. backbone 대신 무작위 $C_3$를 넣는다.

```python
import torch
from torch import nn

torch.manual_seed(0)
B, D, N_q, K = 2, 128, 10, 3
c3 = torch.randn(B, 128, 8, 8)                              # 작은 backbone의 C3 자리
pos, query = nn.Embedding(64, D), nn.Embedding(N_q, D)      # 위치 embedding, object query
enc = nn.TransformerEncoderLayer(D, 4, 256, dropout=0.0, batch_first=True)
dec = nn.TransformerDecoderLayer(D, 4, 256, dropout=0.0, batch_first=True)
mem = enc(nn.Conv2d(128, D, 1)(c3).flatten(2).transpose(1, 2) + pos.weight)   # (B, 64, D)
q = query.weight.expand(B, -1, -1)                          # (B, N_q, D)
h = dec(torch.zeros_like(q) + q, mem)                       # decoder 입력 0에 object query를 더한다
logits, boxes = nn.Linear(D, K + 1)(h), nn.Linear(D, 4)(h).sigmoid()
_, w = dec.multihead_attn(h, mem, mem)                      # cross-attention weight의 shape만 본다
print(tuple(mem.shape), tuple(h.shape), tuple(logits.shape), tuple(boxes.shape), tuple(w.shape))
```

```text
(2, 64, 128) (2, 10, 128) (2, 10, 4) (2, 10, 4) (2, 10, 64)
```

memory는 token 64개의 `(2, 64, 128)`, decoder 출력은 query 10개의 `(2, 10, 128)`이다. class는 $K + 1 = 4$개, box는 4개 숫자다. cross-attention weight(가중치) `(2, 10, 64)`는 query 10개가 token 64개를 보는 비중이다. 이 module은 head에 걸쳐 평균한 weight를 돌려준다([5.7장 §4.1](../part05-architectures/05-07-encoder-decoder.md#41-encoder가-한-번-읽고-decoder가-보며-만든다)).

parameter를 센다. encoder layer는 [5.6장 §6.1](../part05-architectures/05-06-transformer.md#61-block-하나의-parameter)의 식 $4D^2 + 2Dd_{\text{ff}} + d_{\text{ff}} + 9D$ 그대로이고, decoder layer는 cross-attention 하나($4D^2 + 4D$)와 LayerNorm(층 정규화) 하나($2D$)가 더 있다.

```python
from torch import nn

D, d_ff = 128, 256
enc = nn.TransformerEncoderLayer(D, 4, d_ff, dropout=0.0, batch_first=True)
dec = nn.TransformerDecoderLayer(D, 4, d_ff, dropout=0.0, batch_first=True)
n = lambda m: sum(p.numel() for p in m.parameters())
attn, ffn, ln = 4 * D * D + 4 * D, 2 * D * d_ff + d_ff + D, 2 * D
print(n(enc), attn + ffn + 2 * ln)                         # self-attention, FFN, LayerNorm 둘
print(n(dec), 2 * attn + ffn + 3 * ln)                     # cross-attention과 LayerNorm 하나가 더
print([name for name, _ in dec.named_children()][:4])
```

```text
132480 132480
198784 198784
['self_attn', 'multihead_attn', 'linear1', 'dropout']
```

encoder layer 하나가 132,480개, decoder layer 하나가 198,784개로 식과 같다. decoder layer의 `multihead_attn`이 cross-attention이다. [`detr.py`](../code/part06/06-10-detection-detr/README.md)의 작은 DETR 전체는 1,536,536개이고, 그 가운데 작은 backbone이 614,928개, encoder 2층이 264,960개, decoder 3층이 596,352개다.

## 4. 학습: Hungarian loss

### 4.1 matching 비용과 loss

matching의 비용은 class 예측과 box 유사도를 함께 본다. 정답 $i$의 class가 $c_i$, box가 $b_i$이고 예측 $\sigma(i)$의 class 확률이 $\hat{p}_{\sigma(i)}$, box가 $\hat{b}_{\sigma(i)}$이면 다음과 같다 [@Carion2020].

$$\mathcal{L}_{\text{match}} = -\mathbb{1}_{\{c_i \ne \varnothing\}}\,\hat{p}_{\sigma(i)}(c_i) + \mathbb{1}_{\{c_i \ne \varnothing\}}\,\mathcal{L}_{\text{box}}\big(b_i, \hat{b}_{\sigma(i)}\big)$$

$\mathbb{1}_{\{c_i \ne \varnothing\}}$는 정답이 ∅가 아니면 1, ∅면 0이다. 그래서 ∅ 칸의 비용은 0이고, §2.1에서 말한 대로 예측과 상관없는 상수다. class 항은 log-probability가 아니라 확률 그 자체다. 그래야 class 항이 $\mathcal{L}_{\text{box}}$와 비교할 만한 크기가 되고, 실험에서도 더 나았다고 한다 [@Carion2020].

box 항은 L1 loss와 generalized IoU(GIoU)의 linear combination(선형 결합)이다. 흔히 쓰는 L1 loss는 상대 오차가 같아도 작은 box와 큰 box에서 크기가 다르므로, scale에 무관한 GIoU loss를 함께 쓴다 [@Carion2020]. GIoU는 [6.5장 §6.2](06-05-detection-classic.md#62-iou를-loss로-giou)에서 정의했다.

$$\mathcal{L}_{\text{box}}\big(b_i, \hat{b}_{\sigma(i)}\big) = \lambda_{\text{iou}}\,\mathcal{L}_{\text{iou}}\big(b_i, \hat{b}_{\sigma(i)}\big) + \lambda_{\text{L1}}\,\big\lVert b_i - \hat{b}_{\sigma(i)} \big\rVert_1$$

$\mathcal{L}_{\text{iou}} = 1 - \mathrm{GIoU}$이고, $\lambda$는 hyperparameter(하이퍼파라미터)다 [@Carion2020]. 원 논문은 $\lambda_{\text{L1}} = 5$, $\lambda_{\text{iou}} = 2$를 쓴다 [@Carion2020]. 공식 구현의 matcher는 class 항을 $-\hat{p}$로, GIoU 항을 $1 - \mathrm{GIoU}$ 대신 $-\mathrm{GIoU}$로 쓴다 [@Carion2020]. 상수 1을 빼도 모든 할당에서 같은 값이 빠지므로 고르는 할당은 같다. 기본 weight는 class 1, L1 5, GIoU 2다 [@Carion2020].

matching으로 $\hat{\sigma}$를 정하면 loss는 matching된 모든 쌍에 대해 다음을 더한 것이다. 이것을 Hungarian loss라 부른다 [@Carion2020].

$$\mathcal{L}_{\text{Hungarian}}(y, \hat{y}) = \sum_{i=1}^{N}\Big[-\log \hat{p}_{\hat{\sigma}(i)}(c_i) + \mathbb{1}_{\{c_i \ne \varnothing\}}\,\mathcal{L}_{\text{box}}\big(b_i, \hat{b}_{\hat{\sigma}(i)}\big)\Big]$$

class 항은 [4.4장 §3](../part04-deep-learning/04-04-loss-functions.md#3-classification-logit을-받는-loss)의 cross-entropy(교차 엔트로피)이고, ∅와 matching된 query도 「∅」라는 정답의 cross-entropy를 받는다. $c_i = \varnothing$인 항은 class imbalance(클래스 불균형) 때문에 log-probability를 10배 낮춘다 [@Carion2020]. 공식 구현은 길이 $K + 1$인 class weight(클래스 가중치) vector의 마지막(∅) 값을 0.1로 둔다 [@Carion2020]. [4.4장 §6.2](../part04-deep-learning/04-04-loss-functions.md#62-class-weight)의 class weight와 같은 처리다. 저자들은 이것을 Faster R-CNN이 positive·negative proposal을 subsampling으로 맞추는 것과 비슷하다고 본다 [@Carion2020]. 이 장의 작은 DETR은 query 10개에 정답이 이미지당 평균 3.5개라, query의 약 3분의 2가 ∅와 matching된다.

> **표준과 관례** 원 논문 부록은 모든 loss를 batch(배치) 안 물체 수로 normalize한다고 쓴다 [@Carion2020]. 공식 구현에서는 box의 L1·GIoU loss만 matching된 쌍에 대해 합한 뒤 정답 box 수로 나누고 [@Carion2020], class loss는 모든 query에 대해 class weight를 준 `F.cross_entropy`의 기본 reduction으로 센다 [@Carion2020]. PyTorch의 `CrossEntropyLoss`는 class weight가 있으면 reduction `'mean'`이 $\sum l_n$을 $\sum w_{y_n}$으로 나누는 weighted mean이다 [@PyTorch2026e]. 이 장의 코드는 공식 구현을 따른다.

### 4.2 어느 출력이 무엇을 배우나

matching이 끝나면 query마다 할 일이 정해진다. 정답과 matching된 query의 class 출력은 그 정답 class 쪽으로, box 출력은 그 정답 box 쪽으로 gradient(기울기)를 받는다. ∅와 matching된 query는 class 출력만 「∅」 쪽으로 gradient를 받고, box 출력은 loss에 들어가지 않는다. [6.5장 §6.1](06-05-detection-classic.md#61-class-loss와-위치-loss)에서 negative anchor의 offset 출력이 위치 loss를 받지 않은 것과 같은 구조다. 다른 것은 누가 positive가 되느냐다. anchor detector는 학습 전에 정한 IoU 규칙으로 정답 하나에 anchor 여럿을 줄 수 있었고, DETR은 그 순간의 예측으로 matching을 다시 해서 정답 하나에 query 하나만 준다.

이 차이가 중복을 다루는 방식을 바꾼다. 두 query가 같은 물체에 비슷한 box를 냈다고 하자. matching은 둘 가운데 비용이 작은 하나만 그 물체와 대응시킨다. 다른 하나는 다른 정답이 남아 있지 않으면 ∅와 matching되어, 「여기는 물체가 없다」를 배운다. 그 query가 자기 box가 중복인지 알려면 다른 query가 무엇을 냈는지 봐야 한다. decoder의 self-attention이 그 통로다. Carion 등은 첫 decoder layer 하나로는 출력 원소 사이의 상관을 계산할 수 없어 같은 물체에 여러 예측을 내기 쉽고, 둘째 layer부터는 self-attention이 중복 예측을 억제한다고 해석한다 [@Carion2020]. 공식 구현에서 decoder 입력은 0에서 시작하므로(§3.3), 첫 layer의 self-attention이 보는 것은 이미지와 상관없는 object query뿐이고 다른 query가 무엇을 예측했는지는 아직 담겨 있지 않다. §5는 이 해석과 같은 방향의 차이가 작은 모델에서도 보이는지 잰다.

학습하는 weight는 모두 같은 loss에서 gradient를 받는다. backbone, 1×1 convolution, 위치 embedding, encoder·decoder, object query, head가 모두 그렇다. object query도 matching을 거쳐 정해진 loss의 gradient로 바뀌는 parameter다.

### 4.3 auxiliary loss

auxiliary loss(보조 손실)는 중간 layer 출력에도 최종 목표를 직접 걸어 그 layer까지의 weight에 gradient를 더 보내는 loss다. DETR은 학습 중 각 decoder layer 뒤에 prediction FFN과 Hungarian loss를 더한다. 모든 prediction FFN은 parameter를 공유하고, 여러 layer의 입력을 normalize하는 공유 LayerNorm을 하나 더 둔다 [@Carion2020]. 저자들은 이 auxiliary decoding loss가 특히 class마다 올바른 물체 수를 내는 데 도움이 되었다고 쓴다 [@Carion2020]. 공식 구현은 중간 decoder layer의 출력마다 matcher를 다시 돌려 그 layer의 matching으로 같은 loss를 세고 [@Carion2020], loss weight는 마지막 layer와 같은 값을 쓴다 [@Carion2020]. 그래서 같은 정답이 layer마다 다른 query와 matching될 수 있다. 이 장의 작은 DETR도 decoder 3층의 출력마다 같은 head를 붙여 loss 셋을 더한다. 그 덕에 §5에서 layer마다 예측을 따로 평가할 수 있다.

### 4.4 점검: query 순서를 섞어도 loss가 같다

§1의 요구대로라면 query의 순서를 바꿔도 loss가 같아야 한다. 출력의 query 축을 섞으면 matching이 고르는 query 번호도 같이 바뀌어, matching되는 (예측, 정답) 쌍의 집합은 그대로이기 때문이다. query 4개와 정답 2개로 확인한다. box 항은 L1만 쓴다.

```python
import itertools
import torch
import torch.nn.functional as F

torch.manual_seed(0)
logits, boxes = torch.randn(4, 4), torch.rand(4, 4)          # query 4개: class 3 + ∅, box
gl, gb = torch.tensor([2, 0]), torch.rand(2, 4)              # 정답 2개의 class와 box

def loss(logits, boxes):
    cost = -logits.softmax(-1)[:, gl].T + 5 * torch.cdist(gb, boxes, p=1)   # (M, N_q)
    q = list(min(itertools.permutations(range(4), 2), key=lambda p: cost[[0, 1], list(p)].sum().item()))
    target = torch.full((4,), 3)                             # 정답이 없는 query는 ∅(3)
    target[q] = gl
    ce = F.cross_entropy(logits, target, weight=torch.tensor([1, 1, 1, 0.1]))
    return ce + 5 * (boxes[q] - gb).abs().sum() / 2, q

perm = torch.tensor([3, 1, 0, 2])
(a, qa), (b, qb) = loss(logits, boxes), loss(logits[perm], boxes[perm])
print(round(a.item(), 6), qa, round(b.item(), 6), qb, perm[qb].tolist())
```

```text
6.212842 [3, 1] 6.212842 [0, 1] [3, 1]
```

섞기 전에는 query 3과 1이, 섞은 뒤에는 query 0과 1이 골라졌다. 섞은 순서 `perm`으로 되돌리면 섞은 뒤의 query 0과 1은 원래의 query 3과 1이라 같은 query가 같은 정답과 matching되었고, loss도 6.212842로 같다.

[`train.py`](../code/part06/06-10-detection-detr/README.md)의 점검은 decoder layer 셋, 이미지 넷(정답 0·2·4·6개), 무작위 출력에서 query 순서를 20번 섞었고, loss의 최대 차이가 0이었다. 같은 출력에 고정 순서 배정, 곧 정답을 box 중심의 x 순서로 놓고 query 0, 1, …에 차례로 주는 배정(§5.1의 (다))을 쓰면 섞기 전 28.053066, 섞은 뒤 26.872843로 loss가 달라진다. 고정 순서 배정은 query 번호에 역할을 미리 정해 두는 것이라 순서와 상관없는 loss가 아니다.

### 4.5 학습 설정

원 논문은 AdamW로 학습하고 transformer learning rate(학습률) $10^{-4}$, backbone $10^{-5}$, weight decay(가중치 감쇠) $10^{-4}$를 쓴다. transformer weight는 Xavier로 초기화하고, backbone은 ImageNet pre-trained ResNet이다 [@Carion2020]. gradient clipping(기울기 클리핑)은 최대 gradient norm(노름) 0.1이다 [@Carion2020]. norm으로 자르는 gradient clipping은 [4.7장 §5](../part04-deep-learning/04-07-training-stability.md#5-gradient-clipping)에서 보았다. transformer는 dropout 0.1로 학습한다 [@Carion2020]. 이 장의 설정은 §5에 있다.

## 5. 실험: 작은 DETR과 anchor detector

§3.5의 작은 DETR이 6.5장 §7의 anchor detector보다 중복 예측을 적게 내는지, 그래서 NMS를 더했을 때 얻는 것이 적은지 잰다. 코드는 [`train.py`](../code/part06/06-10-detection-detr/README.md)다.

### 5.1 설정

**설정**

- 데이터: 합성 도형 train 4,000장(데이터 seed 61)으로 학습하고 test 500장(seed 63)으로 잰다. 이미지는 64×64이고 이미지당 물체가 1~6개, class가 셋(정사각형·원·삼각형)이다([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)).
- (가) 작은 DETR: §3.5의 모델. matching 비용과 Hungarian loss는 §4.1의 weight(class 1, L1 5, GIoU 2, ∅ 0.1)이고 decoder layer 셋의 loss를 더한다. AdamW(learning rate 3e-4, weight decay 1e-4), batch 32, 1,500 step(12 epoch), schedule 없음, gradient clipping 최대 norm 0.1이다. backbone도 pre-training 없이 무작위 초기값에서 학습한다.
- (나) anchor detector: 6.5장 §7의 detector를 고치지 않고 600 step 학습한다.
- (다) 고정 순서 배정: (가)와 같은 모델·설정에서 matching만 §4.4의 고정 순서 배정으로 바꾼다. 시간 때문에 모델 seed 5 하나만 돌린다.
- 후처리: (가)는 ∅를 뺀 class 확률의 최댓값을 score로 하고(§3.4), 두 detector 모두 score 0.05 이상만 남긴다. 「NMS 있음」은 class별 NMS(IoU 0.5 초과를 지운다)다.
- 측정: AP는 6.6장의 COCO 규칙 101점 AP(AP50·AP75·AP@[.5:.95])다([6.6장 §4.1](06-06-detection-evaluation.md#41-class-평균과-iou-threshold-평균)). 중복은 이미지마다 score 0.5 이상인 예측을 score 순으로 놓고, 앞에 있는 같은 class 예측과 IoU가 0.5보다 큰 예측의 수다. 정답을 보지 않는 정의라 6.5장 §7의 중복(이미 맞힌 정답을 또 가리킨 예측)과 다르다. (가)는 마지막 decoder layer의 출력으로 잰다.
- 모델 seed 5~9, 두 detector가 같은 seed를 쓴다. Apple M5 Pro CPU(torch thread 6개), Python 3.14, PyTorch 2.11.0이다.

(나)의 seed 5 결과는 NMS 뒤 AP50 0.8792, precision(정밀도) 0.9550·recall 0.7314로 6.5장·6.6장에서 같은 detector를 잰 값과 같다. seed 5를 새 프로세스로 한 번 더 돌리면 시간을 뺀 출력이 모두 같았다.

**가설(실행 전에 정함)**

- H1: score 0.5 이상 예측의 이미지당 중복이 (나)의 NMS 없는 출력보다 (가)의 마지막 decoder layer에서 적다.
- H2: NMS를 더해 오르는 AP50(NMS 있음 − NMS 없음)이 (나)보다 (가)의 마지막 decoder layer에서 작다.
- 판정 기준은 seed 5~9 다섯 모두에서 성립하는 것이다. 두 가설은 같은 설정을 train·test 데이터 seed 91·93과 모델 seed 0·1로 돌린 예비 실행에서 세웠다. 예비 실행의 (가)는 NMS를 더해도 AP50이 (나)보다 크게 낮았으므로, 「DETR에는 NMS가 필요 없다」는 가설로 세우지 않았다.

### 5.2 실행 결과

**실행 결과**

먼저 AP다. 다섯 seed의 평균 ± standard deviation(표준편차)이고, standard deviation은 seed 수 − 1로 나눴다.

| detector | AP50 | AP75 | AP@[.5:.95] |
|---|---|---|---|
| (가) NMS 없음 | 0.644 ± 0.016 | 0.286 ± 0.012 | 0.321 ± 0.010 |
| (가) NMS 있음 | 0.666 ± 0.019 | 0.277 ± 0.012 | 0.324 ± 0.011 |
| (나) NMS 없음 | 0.721 ± 0.013 | 0.519 ± 0.037 | 0.450 ± 0.023 |
| (나) NMS 있음 | 0.893 ± 0.010 | 0.542 ± 0.049 | 0.512 ± 0.024 |

다음은 NMS 없는 출력의 중복과 NMS가 올린 AP50이다. 「예측」은 이미지당 score 0.5 이상 예측 수, 「중복 비율」은 그 가운데 중복의 비율이다.

| detector | 중복/이미지 | 예측 | 중복 비율 | NMS 이득(AP50) |
|---|---|---|---|---|
| (가) | 0.929 ± 0.097 | 4.90 | 0.190 | +0.022 ± 0.008 |
| (나) | 1.444 ± 0.140 | 4.16 | 0.346 | +0.172 ± 0.007 |

![NMS 전후 AP50과 이미지당 중복](../figures/06-10-nms-gain.svg)

그림: seed마다 NMS 전후의 AP50(위)과 NMS 없는 출력의 이미지당 중복(아래)이다. 파랑이 (가) 작은 DETR의 마지막 decoder layer, 주황이 (나) anchor detector다.

seed마다 보면 (가)의 중복은 0.830~1.058, (나)는 1.250~1.584였고, NMS 이득은 (가) +0.015~+0.031, (나) +0.167~+0.184였다. (가)의 AP75는 NMS를 더하면 다섯 seed 모두에서 0.008~0.011 내려갔다. AP@[.5:.95]는 한 seed에서 0.0002 내려가고 네 seed에서 올랐다.

decoder layer마다 따로 평가한 결과는 다음과 같다(NMS 없는 출력, 다섯 seed 평균 ± standard deviation).

| decoder layer | AP50 | 중복/이미지 | NMS 이득(AP50) |
|---|---|---|---|
| 1 | 0.640 ± 0.029 | 0.822 ± 0.061 | +0.021 ± 0.005 |
| 2 | 0.646 ± 0.018 | 0.906 ± 0.113 | +0.022 ± 0.007 |
| 3 | 0.644 ± 0.016 | 0.929 ± 0.097 | +0.022 ± 0.008 |

다섯 seed 모두에서 layer 3의 중복이 layer 1보다 많았다. NMS 이득이 layer 1보다 layer 3에서 작은 것은 다섯 seed 가운데 둘(seed 7·8)이었다.

matching이 실제로 무엇을 정했는지 test 한 장에서 본다.

![matching 전과 뒤의 query 예측과 cost matrix](../figures/06-10-matching.svg)

그림: 모델 seed 5의 마지막 decoder layer가 test 0번 이미지에 낸 query 10개의 예측과 matching 결과다. 아래 표는 matching 비용이고, 노란 칸이 고른 할당이다.

정답 셋에 query 0·9·2가 matching되었고 나머지 일곱은 ∅와 matching된다. 정답 2(초록 삼각형)를 두고 query 2와 query 5의 비용이 −2.096으로 소수 셋째 자리까지 같다. 두 query는 거의 같은 box를 내고, query 5의 score는 0.82로 query 2의 0.56보다 높다. 비용은 −class 확률에 box 항(L1·GIoU)을 더한 것이라(§4.1), class 항에서는 query 5가 약 0.25 유리하지만 box 항에서 그만큼 불리해 합이 같아졌다. 학습 중이라면 query 5는 이 이미지에서 ∅를 배운다. 1,500 step 뒤에도 이런 query가 남아 있고, 이것이 (가)의 중복으로 세어진다.

![NMS 없이 본 두 detector의 예측](../figures/06-10-duplicates.svg)

그림: 같은 test 0번 이미지에서 NMS 없이 score 0.5 이상인 예측이다. 굵은 점선이 중복으로 센 예측이다. 이 이미지에서는 (가)의 중복이 3개로 (나)의 2개보다 많다. test 첫 8장을 합하면 중복은 (나) 15개, (가) 14개였다.

(다) 고정 순서 배정의 마지막 layer AP50은 NMS 없이 0.264, NMS를 더해 0.276이었다. 같은 seed의 matching 학습은 0.650·0.681이었다. 마지막 100 step의 평균 loss는 고정 순서 배정이 8.02, matching이 3.93이었다.

학습 시간은 1,500 step에 (가)가 약 199~218초(133~145 ms/step), 600 step에 (나)가 약 53~59초였다. 다른 작업과 함께 돌린 seed 5의 첫 실행만 (가)가 251초 걸렸다. seed 하나에 4~5분이다.

**판정**

- H1: 성립. 다섯 seed 모두에서 (가)의 마지막 layer의 중복이 (나)보다 적었다.
- H2: 성립. 다섯 seed 모두에서 (가)의 마지막 layer의 NMS 이득이 (나)보다 작았다.

**읽는 법**

두 가설 모두 다섯 seed에서 성립했다. 일대일 matching으로 학습한 (가)는 다대일 배정의 (나)보다 한 물체에 겹치는 예측을 덜 냈고, 그만큼 NMS로 얻는 AP50이 작았다. 그렇다고 이 작은 DETR이 더 나은 detector인 것은 아니다. NMS를 더한 AP50은 (가) 0.666, (나) 0.893이고, AP75는 (가)가 0.3 안팎이다. (가)는 12 epoch, (나)는 4.8 epoch 학습했지만 (가)의 box 위치가 아직 덜 맞는다.

중복이 사라지지도 않았다. (가)의 score 0.5 이상 예측 가운데 약 19%가 중복이었고, NMS는 다섯 seed 모두에서 AP50을 0.015~0.031 올렸다. 위의 matching 그림처럼 같은 물체를 가리키는 두 query 가운데 하나가 ∅를 배우는 데까지 학습이 이르지 못한 것으로 보이지만, 이 장은 그 원인을 따로 재지 않았고 학습을 더 했을 때 중복이 주는지도 재지 않았다. 원 논문은 COCO에서 긴 schedule로 학습한 6층 decoder에서, NMS가 첫 decoder layer의 AP는 올리지만 마지막 layer들에서는 맞는 예측을 지워 AP를 조금 낮춘다고 보고한다 [@Carion2020]. 이 장의 작은 모델에서는 layer가 깊어져도 중복이 줄지 않았고 NMS 이득도 줄지 않았다. 학습량, decoder layer 수, 데이터가 모두 다르므로 두 결과를 수치로 비교하지 않는다.

고정 순서 배정은 같은 seed에서 AP50이 matching의 절반에 못 미쳤다. 정답의 x 순서로 query 번호를 정하면, 같은 query가 이미지마다 크기·모양·class가 다른 물체를 맡아야 하고 그 물체가 몇째인지는 물체 수에 따라 달라진다. matching은 그 순간의 예측과 정답 사이에서 비용 합이 가장 작은 일대일 할당을 고르므로, query가 맡는 물체가 순서 규칙이 아니라 그 이미지에서 query가 낸 예측에 맞춰 정해진다. seed 하나의 결과이므로 차이의 크기를 다른 seed로 넓혀 말하지 않는다.

> **주의** 이 실험은 「DETR에는 NMS가 필요 없다」를 보이지 않는다. 덜 학습한 작은 DETR에서는 NMS가 여전히 AP50을 올렸다. 원 논문의 관찰은 COCO·ResNet-50·긴 schedule 조건의 것이다. 또 여기서 센 중복은 정답을 보지 않고 「같은 class이고 IoU가 0.5보다 큰 예측 쌍」을 센 것이라, 서로 겹친 두 물체를 각각 맞힌 예측도 중복으로 셀 수 있다. 두 detector에 같은 정의를 썼으므로 비교에는 쓸 수 있지만, 중복 수 자체를 오류 수로 읽지 않는다.

## 6. 느린 학습과 그 뒤

### 6.1 원 DETR의 한계

DETR의 학습은 길다. 원 논문의 ablation은 300 epoch(200 epoch 뒤 learning rate 1/10)로 학습하고, baseline을 graphics processing unit(GPU, 그래픽 처리 장치) V100 16개에서 300 epoch 학습하는 데 3일이 걸렸다(GPU당 이미지 4장, 전체 batch 64) [@Carion2020]. Faster R-CNN과 비교한 긴 schedule은 500 epoch이고, 짧은 schedule보다 1.5 AP 높다 [@Carion2020]. Deformable DETR 논문은 DETR이 COCO에서 수렴하는 데 500 epoch가 필요해 Faster R-CNN보다 약 10~20배 느리다고 쓴다 [@Zhu2021].

작은 물체도 약하다. COCO 2017 val에서 ResNet-50 backbone의 DETR은 같은 parameter 수의 Faster R-CNN과 42 AP로 경쟁하지만, 큰 물체 AP(APL)는 7.8 높고 작은 물체 AP(APS)는 5.5 낮다 [@Carion2020]. 비교한 Faster R-CNN은 GIoU loss, 같은 random crop augmentation, 109 epoch를 더한 baseline이다 [@Carion2020]. DETR의 해상도를 2배로 올리는 DC5(마지막 stage에 dilation([6.7장 §2.5](06-07-segmentation.md#25-dilated-convolution))을 쓰고 stride를 없앤다)는 작은 물체 성능을 올리지만 encoder self-attention 비용이 16배, 전체 계산이 2배가 된다 [@Carion2020]. encoder self-attention의 복잡도는 $O(d^2HW + d(HW)^2)$로 위치 수의 제곱이 들어 있다 [@Carion2020]. 해상도를 2배로 하면 $HW$가 4배, $(HW)^2$이 16배다. [5.5장 §7](../part05-architectures/05-05-attention.md#7-길이에-따른-계산량과-메모리)의 $T^2$ 비용이 이미지의 위치 수로 나타난 것이다.

Zhu 등은 두 문제의 원인을 이렇게 본다. 초기화 때 attention은 feature map의 모든 픽셀에 거의 균일한 weight를 주므로, 의미 있는 몇몇 위치에 집중하도록 배우는 데 긴 학습이 필요하다 [@Zhu2021]. 작은 물체를 잘 찾으려는 detector는 고해상도 feature map을 쓰는데, 고해상도 feature map을 쓰면 DETR의 계산량이 감당하기 어렵게 커진다 [@Zhu2021].

### 6.2 Deformable DETR

Deformable DETR의 attention module은 reference point 주위의 적은 key sampling(샘플링) point만 본다 [@Zhu2021]. query마다 2차원 기준 위치인 reference point가 있고, 그 주위에서 값을 읽을 점들의 offset과 attention weight를 query feature에서 linear projection(투영)으로 구한다 [@Zhu2021]. 그래서 sampling point는 무작위로 뽑는 점이 아니라 query가 정하는 위치다. feature map의 공간 크기와 상관없이 query마다 적은 고정 수의 key만 배정해 수렴과 해상도 문제를 줄인다 [@Zhu2021]. sampling point가 가능한 모든 위치를 돌면 Transformer attention과 같아진다 [@Zhu2021]. encoder에 쓰면 복잡도가 공간 크기에 선형이고, decoder cross-attention에 쓰면 $HW$와 무관하다 [@Zhu2021]. 여러 해상도도 쓴다. ResNet의 $C_3 \sim C_5$를 1×1 convolution으로 바꾼 것과 $C_5$에 3×3 stride 2 convolution을 한 $C_6$의 네 level을 두고, [6.4장 §4.3](06-04-backbone-neck-head.md#43-fpn의-세-경로)의 FPN 같은 top-down 구조는 쓰지 않는다. multi-scale deformable attention이 해상도 사이의 정보를 교환한다 [@Zhu2021].

저자들은 Deformable DETR이 10배 적은 학습 epoch로 DETR보다 (특히 작은 물체에서) 더 나은 성능을 낸다고 주장한다 [@Zhu2021]. 기본 학습은 50 epoch이고 [@Zhu2021], box classification(분류)에 focal loss를 쓰며 object query를 100에서 300으로 늘린 설정이다 [@Zhu2021].

그 뒤의 DETR 계열 가운데 둘만 이름을 든다. DINO는 contrastive denoising 학습, mixed query selection, look forward twice로 DETR 계열을 개선해 COCO에서 ResNet-50 backbone과 multi-scale feature로 12 epoch 학습해 49.4 AP를 낸다고 초록에 보고한다 [@Zhang2022]. RT-DETR 논문은 YOLO 계열 detector가 NMS 때문에 느려지고 accuracy(정확도)도 나빠진다고 관찰하고, NMS를 없애는 DETR이 대안이지만 계산 비용이 크다고 쓴 뒤 실시간 DETR을 제안한다 [@Zhao2024]. 글로 찾을 대상을 정하는 open-vocabulary detection과 Grounding DINO 같은 모델은 11.3장에서, 배포 때 attention과 후처리의 비용은 13.2장에서 본다.

## 7. Mask2Former: query로 mask를

### 7.1 mask classification

[6.7장 §2](06-07-segmentation.md#2-픽셀마다-분류-fcn과-u-net)의 semantic segmentation은 픽셀마다 class를 예측했다. mask classification은 픽셀마다 class를 예측하는 대신 binary mask의 집합을 예측하고 mask마다 class 예측 하나를 붙여, 이미지를 나누는 일과 class를 정하는 일을 떼어 놓는다 [@Cheng2021]. 출력은 $N$개의 (확률, mask) 쌍이고(MaskFormer 논문의 기호로, 이 장의 $N_q$와 같은 양이다), 확률은 $K$개 category에 ∅를 더한 $K + 1$개 값의 distribution(분포)이다 [@Cheng2021]. DETR의 box 자리에 mask가 들어간 것이다.

학습은 DETR과 같다. 예측 수 $N$(MaskFormer 논문의 기호)이 정답 수 이상이라고 가정하고, 일대일 matching을 위해 정답 집합을 ∅로 채운다 [@Cheng2021]. MaskFormer의 matching 비용은 box 대신 class와 mask 예측으로 $-p_i(c_j^{\text{gt}}) + \mathcal{L}_{\text{mask}}(m_i, m_j^{\text{gt}})$를 쓴다 [@Cheng2021]. $i$는 예측, $j$는 정답, $p_i(c_j^{\text{gt}})$는 예측 $i$가 정답 $j$의 class에 준 확률, $m_i$와 $m_j^{\text{gt}}$는 예측 mask와 정답 mask다. §4.1과 달리 첨자 $i$가 예측을 가리킨다. 학습 loss는 matching된 예측마다 cross-entropy classification loss와, 정답이 ∅가 아니면 binary mask loss를 더한다 [@Cheng2021]. mask loss는 DETR 논문이 panoptic segmentation용 mask head에 쓴 것과 같은 focal loss와 Dice loss([6.7장 §2.6](06-07-segmentation.md#26-loss-픽셀마다-cross-entropy))의 linear combination이고 [@Cheng2021], weight는 $\lambda_{\text{focal}} = 20$, $\lambda_{\text{dice}} = 1$, ∅의 class weight는 DETR을 따라 0.1이다 [@Cheng2021].

mask는 어떻게 내나. MaskFormer의 transformer module은 표준 Transformer decoder로 image feature와 query $N$개(원 논문의 표현으로 learnable positional embedding)에서 segment embedding $N$개를 계산하고, DETR처럼 모든 예측을 병렬로 낸다 [@Cheng2021]. 그 embedding을 MLP에 넣어 mask embedding을 만들고, $i$번째 mask embedding과 위치마다의 per-pixel embedding의 dot product 뒤 sigmoid가 mask다 [@Cheng2021]. per-pixel embedding은 backbone의 image feature를 점차 upsampling(업샘플링)해 위치마다의 embedding을 뽑는 pixel decoder가 낸다 [@Cheng2021].

$$m_i[h, w] = \mathrm{sigmoid}\big(\mathcal{E}_{\text{mask}}[:, i]^\top \cdot \mathcal{E}_{\text{pixel}}[:, h, w]\big)$$

$\mathcal{E}_{\text{mask}}$는 shape `(D, N)`인 mask embedding(원 논문의 축 순서이고, 아래 코드는 `(B, N_q, D)`로 둔다), $\mathcal{E}_{\text{pixel}}$은 `(D, H, W)`인 per-pixel embedding이다. MaskFormer는 둘 다 256 channel로 둔다 [@Cheng2021]. [6.7장 §4.3](06-07-segmentation.md#43-mask-decoder)의 SAM mask decoder에서 output token이 MLP를 지나 위치 공통의 classifier(분류기) weight가 된 것과 같은 계산이다. SAM의 token 자리에 object query가 있다.

```python
import torch

torch.manual_seed(0)
B, N_q, D, H, W, K = 2, 10, 32, 16, 16, 3
query = torch.randn(B, N_q, D)                             # decoder와 MLP를 지난 mask embedding
pixel = torch.randn(B, D, H, W)                            # 위치마다의 per-pixel embedding
logit = torch.einsum("bqd,bdhw->bqhw", query, pixel)       # query마다 mask logit 하나
cls = torch.nn.Linear(D, K + 1)(query)                     # query마다 class(+∅)
print(tuple(logit.shape), tuple(cls.shape))
print(torch.allclose(logit[1, 3, 5, 7], query[1, 3] @ pixel[1, :, 5, 7]))
```

```text
(2, 10, 16, 16) (2, 10, 4)
True
```

mask logit은 `(B, N_q, H, W)`로 query마다 이미지 크기의 mask 하나이고, class는 `(B, N_q, K + 1)`이다. 위치 (5, 7)의 값은 그 위치의 pixel embedding과 query embedding의 dot product와 같다.

matching은 §2와 같은 matcher에 mask 비용을 넣으면 된다. [`mask_query.py`](../code/part06/06-10-detection-detr/README.md)는 mask 비용을 픽셀 평균 binary cross-entropy(이진 교차 엔트로피)와 Dice 비용의 합으로 두고(이 책의 선택), 학습 없이 matching만 확인한다. 합성 도형 test 첫 이미지의 정답 mask 3개로 pixel embedding을 만들고, query 10개 가운데 무작위로 고른 query가 섞은 순서로 정답 하나씩을 가리키게 두었다. pixel embedding은 channel 0을 배경, channel $k + 1$을 물체 $k$로 둔 one-hot이고, 정답 $k$를 가리킬 query는 channel $k + 1$만 1, 나머지 query는 channel 0만 1인 vector라 dot product가 곧 물체 $k$의 mask(나머지 query는 배경 mask)가 된다. 정답 0·1·2를 가리키게 둔 query는 1·4·9였고, matcher도 정답 0·1·2에 query 1·4·9를 주었다. matching된 쌍의 비용은 0.2337·0.1778·0.1635이고, 정답 0의 둘째로 작은 비용은 1.3286이다. 정답을 가리키지 않은 query 일곱은 모두 배경 3,543픽셀을 mask로 낸다.

mask classification은 같은 class의 mask를 여러 개 낼 수 있으므로 semantic segmentation과 instance segmentation([6.7장 §1](06-07-segmentation.md#1-세-task와-출력)) 모두에 쓸 수 있다 [@Cheng2021]. 저자들은 이것이 두 수준의 segmentation을 똑같은 모델·loss·학습 절차로 풀 만큼 일반적이라고 본다 [@Cheng2021]. semantic segmentation에서는 query 수가 class 수와 같으면 고정 matching도 할 수 있지만, 실험에서는 bipartite matching 배정이 더 나았다 [@Cheng2021]. mask 예측끼리는 softmax로 서로 배타적으로 만들지 않는 편이 실험에서 나았다 [@Cheng2021]. decoder는 기본 6층·query 100개이고 decoder layer마다 같은 loss를 단다 [@Cheng2021]. semantic segmentation은 decoder 1층으로도 경쟁력이 있지만, instance 수준에서는 최종 예측의 중복을 없애려면 여러 층이 필요했다 [@Cheng2021]. §4.2에서 본 self-attention의 역할과 같은 관찰이다.

```mermaid
flowchart TD
  I["이미지"] --> P["backbone + pixel decoder"]
  P --> E["per-pixel embedding (B, D, H, W)"]
  P --> F["image feature"]
  Q["object query N_q개"] --> T["Transformer decoder"]
  F --> T
  T --> S["query embedding (B, N_q, D)"]
  S --> C["class (B, N_q, K + 1)"]
  S --> M["mask embedding (B, N_q, D)"]
  M --> X["dot product"]
  E --> X
  X --> O["mask logit (B, N_q, H, W)"]
```

그림: mask classification에서 query 하나가 class 하나와 mask 하나를 낸다. mask는 query 쪽 embedding과 위치마다의 pixel embedding의 dot product다. MaskFormer는 image feature와 per-pixel embedding을 낸 쪽이 다르고, 이 그림은 둘을 한 상자로 줄였다.

### 7.2 Mask2Former와 masked attention

Mask2Former는 panoptic·instance·semantic 어느 segmentation task든 다루는 구조다 [@Cheng2022]. 핵심 부품인 masked attention은 cross-attention을 예측한 mask 영역 안으로 제한해 국소 feature를 뽑는다 [@Cheng2022]. query마다 자기가 예측한 mask의 foreground 영역 안에서만 attend한다 [@Cheng2022].

$$\mathbf{X}_l = \mathrm{softmax}\big(\mathcal{M}_{l-1} + \mathbf{Q}_l\mathbf{K}_l^\top\big)\mathbf{V}_l + \mathbf{X}_{l-1}$$

$\mathbf{X}_l$은 $l$번째 decoder layer의 query feature, $\mathbf{Q}_l$은 query feature에서, $\mathbf{K}_l$·$\mathbf{V}_l$은 image feature에서 만든다. attention mask $\mathcal{M}_{l-1}$은 위치의 mask 값이 1이면 0, 아니면 $-\infty$다. mask는 앞 $(l-1)$번째 decoder layer의 mask 예측을 $\mathbf{K}_l$의 해상도로 resize해 0.5로 이진화한 것이다 [@Cheng2022]. [5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask)의 causal mask처럼 softmax 전에 막는데, 막을 칸을 위치 순서가 아니라 앞 layer의 예측 mask가 정한다. 원 논문 식에는 score를 나누는 scaling이 적혀 있지 않고, 아래 코드는 [5.5장 §3](../part05-architectures/05-05-attention.md#3-왜-sqrtd_k로-나누나)처럼 $\sqrt{D}$로 나눈다.

```python
import torch

torch.manual_seed(0)
B, N_q, H, W, D = 1, 3, 4, 4, 8
prev = torch.randn(B, N_q, H, W)                           # 앞 layer의 mask logit
allow = prev.sigmoid().flatten(2) >= 0.5                   # (B, N_q, HW): 0.5로 이진화한 mask
bias = torch.zeros(B, N_q, H * W).masked_fill(~allow, float("-inf"))   # 0 또는 −∞
q, k = torch.randn(B, N_q, D), torch.randn(B, H * W, D)
w = torch.softmax(q @ k.transpose(1, 2) / D ** 0.5 + bias, dim=-1)   # (B, N_q, HW)
print(allow.sum(-1).tolist(), (w[~allow] == 0).all().item())
print([round(v, 4) for v in w.sum(-1)[0].tolist()])
```

```text
[[8, 9, 10]] True
[1.0, 1.0, 1.0]
```

query 셋이 위치 16개 가운데 각각 8·9·10개만 볼 수 있다. 막힌 칸의 attention weight는 모두 정확히 0이고, 나머지 칸의 weight 합은 query마다 1이다. 앞 layer의 mask가 모든 위치에서 0.5 미만이면 한 행이 모두 $-\infty$가 되어 softmax가 정의되지 않는다. 이 예에서는 그런 query가 없었고, 이 코드는 그 경우를 따로 처리하지 않는다. 실제 구현은 그런 행을 어떻게 다룰지 정해 두어야 한다.

저자들은 Transformer 기반 모델의 느린 수렴이 cross-attention의 global context 때문이라는 선행 연구를 들어, query 갱신에는 국소 feature로 충분하고 문맥은 self-attention으로 모을 수 있다고 가정한다 [@Cheng2022]. 모든 위치에 attend하는 표준 cross-attention과 비교해 masked attention이 더 빠른 수렴과 성능 향상을 가져온다고 주장한다 [@Cheng2022]. ablation에서는 masked attention이 모든 task에서 가장 큰 향상을 주었고, 향상은 semantic보다 instance·panoptic에서 더 컸다 [@Cheng2022].

나머지 설계도 앞에서 본 부품의 조합이다.

- 고해상도 feature는 특히 작은 물체에서 성능을 올리지만 계산이 많이 든다 [@Cheng2022]. 그래서 pixel decoder가 낸 1/32, 1/16, 1/8 해상도의 feature를 연속한 decoder layer에 하나씩 돌아가며(round robin) 넣고, 해상도마다 sinusoidal positional encoding과 학습하는 scale-level embedding을 더한다 [@Cheng2022].
- 3층 묶음을 $L$번 반복해 decoder는 $3L$층이고, 기본은 $L = 3$(9층), query 100개다. auxiliary loss를 모든 중간 decoder layer와 decoder 앞의 학습하는 query feature에 단다 [@Cheng2022].
- self-attention과 cross-attention(masked attention)의 순서를 바꾸고, query feature $\mathbf{X}_0$도 학습하며, decoder에서 dropout을 없앤다 [@Cheng2022].
- mask loss는 MaskFormer의 focal loss 대신 binary cross-entropy와 Dice loss로 $\lambda_{\text{ce}} = 5$, $\lambda_{\text{dice}} = 5$이고, class loss weight는 정답과 matching된 예측에 2.0, ∅에 0.1이다 [@Cheng2022].
- matching 비용에는 모든 mask에 같은 균일 표본 12,544(112×112)개 점을, 최종 loss에는 예측과 정답의 쌍마다 따로 고른 점을 써서 mask loss를 센다. 학습 메모리가 이미지당 18GB에서 6GB로 3배 준다 [@Cheng2022].

결과는 조건과 함께 읽는다. MaskFormer는 semantic segmentation ADE20K 55.6 mIoU, panoptic segmentation COCO 52.7 PQ를 [@Cheng2021], Mask2Former는 panoptic COCO 57.8 PQ, instance COCO 50.1 AP, semantic ADE20K 57.7 mIoU를 보고한다 [@Cheng2022]. 모두 각 논문 초록에 적힌 값이고, 그 값을 낸 backbone과 학습 설정은 각 논문에서 함께 확인한다. mIoU는 [6.8장 §2](06-08-segmentation-evaluation.md#2-class별-iou와-miou), PQ는 [6.8장 §4](06-08-segmentation-evaluation.md#4-panoptic-quality)에서 정의했다. 두 논문의 숫자끼리, 그리고 이 장의 숫자와 나란히 비교하지 않는다.

[6.7장 §5](06-07-segmentation.md#5-panoptic-둘을-합치기)는 따로 학습한 semantic 모델과 instance 모델의 결과를 규칙으로 합쳐 panoptic 출력을 만들었다. mask classification에서는 things와 stuff가 모두 (class, mask) 쌍이라, 한 모델이 둘을 함께 낸다.

> **핵심** mask classification은 query마다 (class, mask) 하나를 낸다. mask는 query embedding에서 만든 mask embedding과 per-pixel embedding의 dot product에 sigmoid를 씌운 것이고, 학습은 DETR과 같은 일대일 matching이다. Mask2Former는 cross-attention을 앞 layer의 예측 mask 안으로 제한하는 masked attention을 더해 세 segmentation을 한 구조로 다룬다.

## 8. 설계 비교

### 8.1 detector 설계의 비교표

6.5장과 이 장의 detector를 설계 선택으로 나란히 놓는다. 학습 길이·작은 물체·inference 시간의 원 논문 수치는 데이터·backbone·하드웨어가 달라 표에 넣지 않았다.

| 구조 | 후보를 어디서 | 정답 배정 | NMS |
|---|---|---|---|
| two-stage(Faster R-CNN + FPN) | RPN의 anchor에서 고른 proposal | anchor·proposal을 IoU로, 다대일 | 쓴다 |
| one-stage(RetinaNet·YOLO) | 위치마다의 anchor나 격자 칸 | IoU나 칸 규칙으로, 다대일 | 쓴다 |
| DETR | object query $N_q$개 | matching, 일대일 | 쓰지 않는다 |
| Deformable DETR | object query(300개) | matching, 일대일 | 쓰지 않는다 |
| Mask2Former | object query(100개) | mask 비용 matching, 일대일 | 쓰지 않는다 |

| 구조 | attention이 보는 곳 | 출력 |
|---|---|---|
| two-stage(Faster R-CNN + FPN) | attention 없음 | box·class |
| one-stage(RetinaNet·YOLO) | attention 없음 | box·class |
| DETR | encoder: 모든 위치, decoder: 모든 위치 | box·class(+∅) |
| Deformable DETR | reference point 주위의 몇 점, 여러 해상도 | box·class |
| Mask2Former | query마다 앞 layer의 예측 mask 안 | mask·class(+∅) |

two-stage와 one-stage 행은 [6.5장 §3](06-05-detection-classic.md#3-two-stage와-one-stage-r-cnn에서-retinanet까지)·[§4](06-05-detection-classic.md#4-anchor)·[§5](06-05-detection-classic.md#5-nms), DETR 행은 이 장 §1~§4, Deformable DETR은 §6.2, Mask2Former는 §7.2에 근거가 있다. 표가 말하는 것은 설계의 자리다. 다대일 배정을 쓰면 한 물체에 예측이 여럿 나오기 쉬워 NMS가 필요하고, 일대일 matching을 쓰면 중복을 지우는 일이 학습과 query 사이의 self-attention으로 옮겨 간다. 그 대신 DETR은 모든 위치에 attention을 거는 비용과 긴 학습을 치렀고(§6.1), Deformable DETR과 Mask2Former는 attention이 보는 곳을 줄이는 쪽으로 그것을 풀었다.

경량 detector를 직접 설계한다면 다음을 정한다. 물체 수의 상한은 얼마인가(query 수는 그 이상이어야 한다, §3.3). 학습 예산이 짧은가(§5와 §6.1). 작은 물체가 많은가(§6.1). 배포 환경에서 NMS 같은 후처리를 돌리기 어려운가(13.2장). 이 장의 실험은 그 판단의 근거 하나일 뿐이고, 실제 사진에서의 결과는 위의 논문 조건 안에서만 읽는다.

### 8.2 PyTorch로 보인 범위와 출처로만 다룬 범위

| 주제 | PyTorch로 보였다 | 출처로만 다뤘다 |
|---|---|---|
| matching | 모든 할당을 세는 matcher, itertools로 모든 할당을 센 구현과의 대조, greedy와의 차이(§2) | Hungarian algorithm의 단계·증명·복잡도 |
| loss | 비용과 Hungarian loss, query 순서를 바꿔도 loss가 같다는 것, 고정 순서 배정과의 차이(§4) | COCO 규모의 학습 |
| 구조 | 작은 DETR의 조립, shape, parameter 수, 2차원 sine encoding의 shape(§3) | 2차원 sine encoding으로 학습한 결과, 원 DETR의 query·key에만 위치를 더하는 attention |
| 실험 | 작은 DETR의 학습, layer별 평가, 중복 세기, NMS 유무 비교(§5) | COCO의 AP와 학습 길이, 작은 물체 AP |
| 뒤의 모델 | — | deformable attention 구현, DINO·RT-DETR |
| segmentation | mask logit의 shape, mask 비용 matching, masked attention의 mask(§7) | Mask2Former 학습과 benchmark(벤치마크) 수치 |

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| object query와 attention의 query | attention의 query는 입력에 weight를 곱해 만드는 vector이고([5.5장 §2.1](../part05-architectures/05-05-attention.md#21-정의)), object query는 decoder에 넣는 학습하는 입력 embedding $N_q$개다. object query도 decoder 안에서 attention의 query를 만드는 데 쓰인다 |
| 학습의 matching과 평가의 matching | 학습은 이미지의 정답 전체를 보고 비용 합이 최소인 일대일 할당을 고른다. 평가는 (이미지, class)마다 score 순 greedy로 TP·FP를 정한다(§2.4) |
| ∅와 배경 anchor | 둘 다 「물체 없음」을 배운다. 배경 anchor는 위치와 IoU 규칙으로 학습 전에 정해지고, ∅ query는 그 순간의 예측으로 matching이 정한다. 같은 물체를 가리킨 둘째 query도 ∅가 된다 |
| auxiliary loss와 multi-task loss | auxiliary loss는 중간 decoder layer 출력에 같은 목표의 loss를 거는 것이고, multi-task loss는 서로 다른 목표의 loss를 더하는 것이다. DETR은 layer마다 Hungarian loss를 다시 센다 |
| 「end-to-end」의 범위 | DETR의 end-to-end는 set loss로 matching까지 포함해 학습하고 NMS 같은 후처리가 없다는 뜻이다 [@Carion2020]. backbone은 ImageNet pre-trained이고, inference의 score threshold와 box 좌표 변환은 여전히 있다 |
| MaskFormer와 Mask2Former | 둘 다 mask classification이다. Mask2Former는 masked attention, 여러 해상도 feature의 round robin, mask loss와 sampling 등을 바꿨다(§7.2) |
| 2차원 sinusoidal encoding과 learned positional embedding | sine encoding은 식으로 정한 고정값을 두 축에 따로 만들어 이어 붙인다. learned embedding은 위치마다 학습한 표다. 이 장의 작은 DETR은 learned embedding을 쓴다 |
| 6.3장의 2차원 interpolation | 학습한 위치 표를 새 해상도로 늘리는 일이다. 2차원 sine encoding을 만드는 일과 다르다 |

## 정리

- DETR은 검출을 set prediction으로 본다. 예측 $N_q$개의 집합과 ∅로 채운 정답 집합을 일대일로 matching해 loss를 세고, loss는 예측의 순서와 상관없다. 원 논문은 anchor와 NMS가 필요 없어진다고 주장하며, 그 결과는 COCO·ResNet-50·300~500 epoch 조건의 것이다.
- matching은 cost matrix `(M, N_q)`에서 정답마다 서로 다른 query를 골라 비용 합을 최소로 하는 assignment problem이다. 가짓수는 $N_q!/(N_q - M)!$이다. 이 장은 query 10개라 모든 할당(최대 151,200가지)을 세었고, DETR은 Hungarian algorithm으로 푼다. 평가의 score 순 greedy matching과 다르다.
- DETR은 CNN backbone의 feature map 위치를 token으로 삼아 encoder에 넣고, 학습하는 object query $N_q$개를 decoder에 넣어 병렬로 decode한다. 위치는 두 축의 sine·cosine을 이어 붙인 2차원 encoding이다. 출력은 class logit `(B, N_q, K + 1)`과 0~1로 normalize한 cxcywh box `(B, N_q, 4)`이고, transformers의 출력도 같은 관례다.
- Hungarian loss는 matching된 쌍에 class cross-entropy(∅ weight 0.1)와 L1·GIoU box loss를 더한다. 중복 예측을 낸 둘째 query는 ∅를 배우므로, 중복을 지우는 일이 NMS에서 학습으로 옮겨 간다. decoder layer마다 같은 loss를 거는 auxiliary loss를 쓴다.
- 합성 도형 실험에서 작은 DETR은 다섯 seed 모두 anchor detector보다 정답을 보지 않고 센 이미지당 중복이 적었고 NMS로 얻는 AP50도 작았다. 덜 학습한 작은 DETR에는 중복이 남아 NMS가 여전히 AP50을 올렸으며, matching 대신 고정 순서로 배정하면 AP50이 크게 낮았다(seed 하나).
- DETR은 학습이 길고 작은 물체에 약했다. Deformable DETR은 reference point 주위의 몇 점만 보는 attention과 여러 해상도로 이것을 줄였다.
- MaskFormer·Mask2Former는 query마다 (class, mask)를 내는 mask classification으로 같은 틀을 segmentation에 쓴다. Mask2Former의 masked attention은 cross-attention을 앞 layer의 예측 mask 안으로 제한한다.

## 확인 문제

1. object query가 100개이고 이미지의 정답이 3개다. 일대일 할당은 몇 가지인가?
2. 정답 2개와 query 3개의 비용이 정답 0에 (0.3, 0.4, 0.9), 정답 1에 (0.2, 0.9, 0.8)이다. 최적 할당과 그 비용 합을 구하라. 정답 0부터 차례로 가장 싼 query를 주는 greedy는 어떤 할당을 고르나?
3. DETR의 출력에 NMS를 더하면 언제 도움이 되나? 원 논문의 관찰과 이 장 §5의 측정을 조건과 함께 답하라.
4. 640×640 이미지를 stride 32인 backbone에 넣으면 encoder의 token은 몇 개인가? encoder self-attention의 attention score는 이미지 하나, head 하나에 몇 개인가? DC5처럼 stride를 16으로 줄이면?
5. mask classification이 semantic segmentation과 instance segmentation을 한 구조로 다룰 수 있는 까닭은 무엇인가?

<details>
<summary>답</summary>

1. $100 \times 99 \times 98 = 970{,}200$가지다. 정답 0에 줄 query를 100개 가운데, 정답 1에는 남은 99개 가운데, 정답 2에는 남은 98개 가운데 고른다(§2.1).
2. 여섯 가지를 모두 센다. (정답 0, 정답 1)에 준 query가 (0, 1)이면 0.3 + 0.9 = 1.2, (0, 2)면 0.3 + 0.8 = 1.1, (1, 0)이면 0.4 + 0.2 = 0.6, (1, 2)면 0.4 + 0.8 = 1.2, (2, 0)이면 0.9 + 0.2 = 1.1, (2, 1)이면 0.9 + 0.9 = 1.8이다. 최적은 정답 0에 query 1, 정답 1에 query 0이고 합이 0.6이다. greedy는 정답 0에 가장 싼 query 0(0.3)을 주고, 정답 1에 남은 query 1·2 가운데 싼 query 2(0.8)를 줘 합이 1.1이다.
3. 일대일 matching이 아직 중복을 없애지 못한 출력에서 도움이 된다. 원 논문(COCO, 긴 schedule, 6층 decoder)에서는 첫 decoder layer의 예측에 NMS를 하면 AP가 올랐고, 마지막 layer들에서는 맞는 예측을 지워 AP가 조금 낮아졌다(§5.2). 이 장의 작은 DETR(1,500 step, 3층)은 마지막 layer에서도 score 0.5 이상 예측의 약 19%가 중복이었고, NMS가 다섯 seed 모두에서 AP50을 0.015~0.031 올렸다. 다만 그 이득은 anchor detector(약 0.17)보다 훨씬 작았다.
4. 640/32 = 20이라 token은 $20 \times 20 = 400$개이고, attention score는 $400 \times 400 = 160{,}000$개다. stride 16이면 $40 \times 40 = 1{,}600$개 token에 $1{,}600^2 = 2{,}560{,}000$개로 16배다. 해상도 2배가 token 4배, score 16배가 된다(§6.1의 DC5).
5. mask classification의 출력은 픽셀마다의 class가 아니라 (class, mask) 쌍의 집합이고, 같은 class의 mask를 여러 개 낼 수 있다(§7.1). 그래서 mask 하나가 물체 하나를 맡으면 instance segmentation이 되고, mask가 class의 영역을 맡으면 semantic segmentation이 된다. 출력 형식이 task에 따라 바뀌지 않으므로 Cheng 등은 두 segmentation을 똑같은 모델·loss·학습 절차로 풀 수 있다고 본다(§7.1).

</details>

## 더 읽을거리

- [@Carion2020] DETR. set prediction loss와 matching 비용(§3.1), 구조와 object query·auxiliary loss(§3.2), decoder layer별 NMS 실험(§4.2, 그림 4), 2차원 위치 encoding과 학습 설정(부록 A.3·A.4)이 있다. 공식 구현의 `matcher.py`·`detr.py`에서 비용과 loss의 세부를 확인할 수 있다
- [@Zhu2021] Deformable DETR. DETR의 느린 수렴과 작은 물체 문제의 분석, deformable attention과 multi-scale 구성
- [@Cheng2021] MaskFormer. per-pixel classification과 mask classification의 비교, query와 pixel embedding의 dot product
- [@Cheng2022] Mask2Former. masked attention, 여러 해상도 feature의 round robin, 점 sampling으로 줄인 학습 메모리
- [@Zhang2022] DINO와 [@Zhao2024] RT-DETR. DETR 계열의 학습 효율과 실시간 inference
- [@HuggingFace2026q] transformers의 DETR 설정과 출력 형식(`DetrConfig`, `DetrObjectDetectionOutput`)
- [@PyTorch2026q] `nn.TransformerDecoderLayer`·`nn.TransformerDecoder`의 인자와 forward, layer를 쌓을 때의 초기화 주의
