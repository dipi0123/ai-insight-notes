# 8.3 시각 self-supervised pre-training: contrastive learning·MAE·DINO

> **수준** L4 · **선수** [6.3 Vision Transformer와 Swin Transformer](../part06-computer-vision/06-03-vit-swin.md), [8.1 pre-training과 representation learning](08-01-pretraining-representation.md), [8.2 언어 pre-training objective: next-token prediction과 masked prediction](08-02-language-pretraining.md) · **이 장의 질문** 라벨 없이 이미지 특징을 어떻게 배우나? 대조 학습·MAE·DINO·DINOv2는 무엇을 맞히도록 학습하나?

## 한눈에

- 이미지에는 다음 token(토큰) 같은 정해진 정답이 없어서, self-supervised learning(자기지도 학습)은 무엇을 맞힐지부터 정한다. 이 장은 세 방식을 본다. 같은 이미지의 두 view(뷰)인 positive를 가깝게 하고 다른 이미지의 view인 negative와는 멀게 하는 contrastive learning(대조 학습)의 SimCLR, 가린 patch(패치)의 pixel을 되살리는 masked autoencoder(MAE), 같은 구조의 teacher(교사)가 낸 distribution(분포)을 맞히는 self-distillation with no labels(DINO)다. 셋 모두 학습이 끝나면 encoder(인코더)만 남긴다.
- 두 view의 출력을 같게만 하면 모든 이미지에 같은 출력을 내는 해가 loss(손실)의 최솟값이 된다. 이것을 representation collapse라 한다. MNIST에서 positive만 맞힌 조건은 loss가 $-1.0000$이 되고 출력의 standard deviation(표준편차)이 0.0002~0.0005로 한 점에 모였다. negative를 둔 SimCLR은 0.1190~0.1210이었다. 두 값 모두 다섯 seed(시드)에서 MPS로 잰 범위다. collapse는 negative, student(학생)의 exponential moving average(EMA, 지수 이동 평균)로 만든 teacher와 centering·sharpening, 이미지마다 다른 정답으로 막는다.
- MNIST에서 class(클래스)마다 label(라벨)을 10개만 쓸 때, SimCLR encoder 위의 linear probe는 0.888~0.906이었고 무작위 초기화한 convolutional neural network(CNN, 합성곱 신경망)는 0.687~0.752였다. 같은 label로 같은 CNN을 처음부터 supervised로 학습하면 0.697~0.923으로 seed마다 흔들렸고, SimCLR의 linear probe가 처음부터 supervised보다 0.1 이상 앞선다는 가설은 성립하지 않았다. 같은 label 수에서, 같은 ViT 구조의 MAE는 무작위 초기화보다 linear probe가 0.391~0.488 높았다.
- DINOv2는 DINO의 image-level objective(목적 함수)에 가린 patch 자리에서 teacher distribution을 맞히는 iBOT objective를 더하고, 정제한 이미지 1억 4,200만 장으로 parameter(파라미터) 11억 개의 ViT-g를 학습한 뒤 작은 모델로 distillation(증류)한다 [@Oquab2024]. 이 장은 DINOv2를 출처로만 다룬다.
- pre-training(사전학습)은 encoder와 그 위에 덧붙인 head·decoder(디코더)를 gradient(기울기)로 바꾸고, DINO의 teacher parameter는 gradient 없이 student의 EMA로만 바꾼다. 옮길 때는 encoder만 남기고 나머지는 버린다.

## 1. 이미지에서 정답을 만드는 세 방식

### 1.1 무엇을 맞히게 하나

self-supervised learning은 label 없는 데이터에서 정답 노릇을 할 것을 만들어 supervised learning(지도 학습)처럼 배운다([3.3장 §4.1](../part03-ml-basics/03-03-learning-signals.md#41-pretext-task)). [8.1장 §1.2](08-01-pretraining-representation.md#12-세-가지-신호)에서 pre-training의 신호 셋 가운데 하나였다. 글에서는 정답이 이미 데이터에 있다. 다음 token이나 가린 token이 정답이고, 그것은 vocabulary(어휘)의 한 class다([8.2장 §2](08-02-language-pretraining.md#2-next-token-prediction)·[§3](08-02-language-pretraining.md#3-masked-language-modeling)). 이미지에는 그런 정답이 없다. pixel 값은 연속이고, 같은 물체가 각도·크기·조명에 따라 다른 pixel로 찍힌다. 그래서 이미지의 self-supervised pre-training은 「무엇을 맞히게 할지」부터 정해야 한다.

예전 방법은 사람이 고른 pretext task를 풀게 했다. 이미지의 context(주변)를 예측하거나 회전을 예측하는 task(과제)가 그 예다 [@Kolesnikov2019]. rotation pretext는 이미지 하나를 0°·90°·180°·270°로 돌린 사본 넷을 만들고, 어느 회전을 걸었는지 맞히는 4-class classification(분류)이다 [@Kolesnikov2019]. 이 장이 보는 세 방식은 정답을 다르게 만든다.

| 방식 | 정답 | collapse를 막는 수단(§2) | 이 장의 방법 |
|---|---|---|---|
| 두 view를 가깝게, 다른 이미지와는 멀게 | 같은 이미지에서 나온 다른 view | 다른 이미지의 view(negative). SimCLR은 batch(배치)에서, MoCo는 queue에서 얻는다 | SimCLR(§3), MoCo |
| 가린 patch 되살리기 | 가린 patch의 pixel 값 | 정답이 이미지마다 다른 pixel이다 | MAE(§4) |
| teacher의 distribution 맞히기 | 같은 구조의 teacher network가 다른 view에 낸 probability distribution(확률 분포) | EMA teacher, stop-gradient, centering과 sharpening | DINO(§5), DINOv2 |

표의 세 방식은 이 장이 고른 정리다. collapse는 모든 입력에 같은 출력을 내는 해이고 §2에서 본다. 셋 모두 학습이 끝나면 encoder만 남겨 다른 task로 옮긴다. 정답을 만들려고 붙인 부품은 버린다.

### 1.2 data augmentation이 「같다」를 정한다

SimCLR은 예제 하나에 무작위 data augmentation(데이터 증강)을 두 번 걸어 얻은 두 view를 positive pair로 둔다 [@Chen2020]. 이 장의 view는 augmentation을 건 이미지 사본이다. [2.5장](../part02-math-and-tools/02-05-pytorch-basics.md)에서 본 tensor(텐서)의 `view`와는 다른 말이다. 같은 이미지의 두 view가 가까워지도록 배우면, 표현은 두 view 사이에서 달라진 것을 무시하게 된다. 그래서 어떤 augmentation을 거느냐가 「무엇이 같은가」를 정한다. [6.1장 §4.1](../part06-computer-vision/06-01-image-data.md#41-종류-모델에게-무엇이-같다고-가르치나)에서 supervised 학습의 augmentation을 같은 눈으로 보았다.

SimCLR의 augmentation은 random crop 뒤 원래 크기로 resize, random color distortion, random Gaussian blur를 차례로 건다 [@Chen2020]. 저자들은 random crop과 color distortion의 조합이 좋은 성능에 결정적이라고 보고한다 [@Chen2020]. 까닭도 든다. 저자들은 crop만 쓰면 한 이미지에서 자른 대부분의 patch가 비슷한 색 distribution을 공유하므로, network가 색 histogram만 보고 positive를 맞히는 지름길을 쓸 수 있다고 추측한다 [@Chen2020]. 지름길로 positive를 맞힐 수 있으면 network가 색 말고 다른 특징을 배울 필요가 줄어든다.

이 장의 실험은 흑백 MNIST라 색이 없다. 대신 무작위 affine 변환(회전 ±20°, 크기 0.8~1.2배, 이동은 이미지 폭의 ±10%)을 걸고, 이미지마다 50% 확률로 standard deviation 0.1인 Gaussian noise(잡음)를 더한다. 구현은 [6.1장 §4.2](../part06-computer-vision/06-01-image-data.md#42-직접-구현-자르기뒤집기회전)와 같은 `affine_grid`·`grid_sample`이다. 회전을 크게 두지 않은 것은 숫자가 큰 회전에 같은 class로 남지 않기 때문이다([6.1장 §5.2](../part06-computer-vision/06-01-image-data.md#52-실험-mnist의-이동뒤집기회전)).

## 2. collapse: 같게만 하면 모두 한 점으로

### 2.1 positive만 쓰는 loss

두 view의 출력을 가깝게 하는 가장 단순한 loss는 두 출력의 cosine similarity(코사인 유사도)에 부호를 바꾼 것이다. 이미지마다 두 view의 출력 $\mathbf{z}_1$, $\mathbf{z}_2$를 내고 $-\cos(\mathbf{z}_1, \mathbf{z}_2)$를 batch에서 평균한다. 최솟값은 $-1$이고, 모든 이미지에서 두 출력의 방향이 같으면 닿는다. 모든 이미지에 같은 상수 vector(벡터)를 내는 network도 여기에 닿는다. 그 출력은 입력에 대해 아무것도 말하지 않는다.

BYOL 논문은 이것을 이렇게 쓴다. 한 view의 표현으로 다른 view의 표현을 직접 예측하면, view에 걸쳐 상수인 표현이 언제나 자기 자신을 완전히 예측하므로 collapse될 수 있다 [@Grill2020]. Jing 등은 모든 입력을 같은 상수 vector로 보내는 trivial solution(자명한 해)이 있다는 것을 collapsing problem이라 부르고, 방법마다 다른 수단으로 이것을 막는다고 정리한다 [@Jing2022]. 이 책은 이 현상을 representation collapse라 부르고 줄여서 collapse라 쓴다.

다음 코드는 이미지 8장의 출력 세 경우에 positive만 쓰는 loss와 §3의 InfoNCE를 함께 잰다. InfoNCE는 batch 안의 다른 이미지도 쓰는 loss이고 식은 §3.2에서 본다.

```python
import torch
import torch.nn.functional as F

def positive_only(z1, z2):                                 # 두 view의 cosine을 키운다: −cos의 평균
    return -F.cosine_similarity(z1, z2, dim=1).mean().item()

def info_nce(z1, z2, tau=0.2):                             # 정답은 같은 이미지의 다른 view, 나머지 view는 negative
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    s = (z @ z.T / tau).fill_diagonal_(float("-inf"))      # 자기 자신은 뺀다
    n = len(z1)
    return F.cross_entropy(s, torch.cat([torch.arange(n, 2 * n), torch.arange(n)])).item()

torch.manual_seed(5)
N, d = 8, 4                                                # 이미지 8장, 출력 4차원
a = torch.randn(N, d)
cases = {"무작위": (a, torch.randn(N, d)), "이미지마다 다르고 두 view가 같다": (a, a.clone()),
         "모든 이미지가 같은 상수": (torch.ones(N, d), torch.ones(N, d))}
for name, (z1, z2) in cases.items():
    print(f"{name}: positive만 {positive_only(z1, z2):.4f}, InfoNCE {info_nce(z1, z2):.4f}")
print(f"log(2N − 1) = {torch.tensor(2.0 * N - 1).log():.4f}")
```

```text
무작위: positive만 -0.2109, InfoNCE 4.0986
이미지마다 다르고 두 view가 같다: positive만 -1.0000, InfoNCE 0.9255
모든 이미지가 같은 상수: positive만 -1.0000, InfoNCE 2.7081
log(2N − 1) = 2.7081
```

positive만 쓰는 loss는 이미지마다 다른 출력과 모두 같은 상수 출력에 똑같이 최솟값 $-1.0000$을 준다. loss만으로는 둘을 구별할 수 없다. InfoNCE는 상수 출력에 $\log(2N - 1) = \log 15 = 2.7081$을 준다. 모든 view가 같은 점이면 정답 view와 나머지 view가 구별되지 않아, $2N - 1 = 15$개 가운데 고르는 classification이 찍기와 같아지기 때문이다. 이미지마다 다른 출력은 0.9255로 더 낮다.

### 2.2 collapse를 재는 법

loss 값만으로 collapse를 알 수 없으니 출력을 직접 본다. SimSiam 논문은 출력 $\mathbf{z}$에 ℓ2 normalization(정규화)을 건 $\mathbf{z}/\lVert\mathbf{z}\rVert$의 channel(채널)별 standard deviation을 쓴다. 출력이 상수 vector로 collapse하면 모든 sample에 걸친 각 channel의 standard deviation이 0이다 [@Chen2020b]. 출력 $\mathbf{z}$가 평균 0의 등방 Gaussian이면 이 값은 $1/\sqrt{d}$이다 [@Chen2020b]. $d$는 출력 차원이다. 이 장은 channel별 값을 $d$개 channel에서 평균한 하나의 수로 적는다. $d = 64$면 기준값은 $1/\sqrt{64} = 0.125$이다.

collapse에는 정도가 있다. 모든 vector가 한 점으로 줄어드는 complete collapse와 달리, dimensional collapse는 embedding(임베딩) vector가 쓸 수 있는 공간 전체가 아니라 더 낮은 차원의 subspace(부분 공간)만 차지하는 것이다 [@Jing2022]. Jing 등은 negative를 쓰는 contrastive learning에서도 dimensional collapse가 생긴다는 것을 보인다 [@Jing2022]. 위의 standard deviation은 complete collapse를 잡는 지표이고, 이 장의 실험도 그것만 잰다.

> **주의** 이 지표를 CNN encoder의 출력에 바로 걸면 안 된다. 이 장의 encoder는 ReLU 뒤에 global average pooling(전역 평균 풀링)을 하므로 feature(특징)의 모든 성분이 0 이상이다. 게다가 이미지마다 feature가 비슷한 양수 성분을 공유해서, ℓ2 normalize한 vector가 학습하지 않은 무작위 CNN에서도 평균 feature와 거의 같은 방향에 모이므로 collapse하지 않아도 standard deviation이 작게 나온다. 그래서 §6은 projector와 head의 출력에만 이 지표를 쓰고, encoder feature는 probe로 읽는다.

### 2.3 막는 길 셋

collapse를 막는 수단은 방법마다 다르다. Jing 등의 정리로는 contrastive 방법(SimCLR, MoCo)은 positive와 negative pair를 달리 다루고, non-contrastive 방법(BYOL, SimSiam)은 stop-gradient와 추가 predictor로 negative 없이 collapse를 막으며, clustering(군집화) 단계나 두 출력 사이의 중복 정보 줄이기를 쓰는 방법도 있다 [@Jing2022]. 이 장은 세 길을 본다.

1. **negative.** contrastive 방법은 예측을 같은 이미지와 다른 이미지를 구별하는 discrimination(판별)으로 바꿔 collapse를 피한다 [@Grill2020]. 위 코드의 InfoNCE가 상수 출력을 벌한 것이 이것이다(§3).
2. **비대칭.** 두 출력을 다르게 다룬다. BYOL은 online·target 두 network를 두고, online network가 다른 view에 대한 target network의 표현을 예측하게 하며, target network는 online network parameter의 느린 EMA로 갱신한다 [@Grill2020]. 예측은 online network가 encoder와 projector(§3.1) 위에 하나 더 둔 predictor가 맡는다. predictor는 target network의 projector 출력을 예측하고 online 쪽에만 있어서, 두 network의 구조가 비대칭이 된다 [@Grill2020]. 이 objective function은 collapse한 해를 허용하지만 실험에서 BYOL은 그리로 가지 않았다. 저자들은 online network의 predictor와 EMA target의 조합이 collapse를 피하게 한다고 가설을 세운다 [@Grill2020]. stop-gradient는 한쪽 출력을 상수로 다뤄, 그 출력을 낸 network로 gradient가 흐르지 않게 하는 연산이다(PyTorch 구현은 §5.2) [@Chen2020b]. momentum(모멘텀) encoder는 parameter를 gradient로 바꾸지 않고 다른 encoder parameter의 EMA로 바꾸는 encoder다(§3.5) [@He2020; @Caron2021]. SimSiam은 negative pair·큰 batch·momentum encoder 없이 배우며, collapse 해가 실제로 있지만 stop-gradient가 그것을 막는 데 결정적이라고 보고한다 [@Chen2020b]. stop-gradient만 빼면 optimizer(옵티마이저)가 곧 degenerate solution(퇴화한 해)을 찾아 가능한 최소 loss $-1$에 닿는다 [@Chen2020b]. predictor·batch normalization(BN, 배치 정규화)·ℓ2 normalization 같은 구조는 그대로 두어도 stop-gradient를 빼면 collapse를 막지 못했다 [@Chen2020b]. DINO는 여기에 출력 distribution을 다루는 연산 둘을 더한다(§5).
3. **다른 것을 되살리기.** MAE의 정답은 가린 patch의 pixel이다(§4). 정답이 이미지마다 다르므로 모든 입력에 같은 출력을 내면 loss가 커진다. 상수 출력이 최솟값이 되지 않는다.

## 3. contrastive learning: SimCLR

### 3.1 encoder와 projector

SimCLR의 network는 두 부품이다. encoder $f$는 view를 representation(표현) $\mathbf{h} = f(\tilde{\mathbf{x}})$로 바꾸고, SimCLR은 ResNet의 average pooling(평균 풀링) layer(층) 뒤 출력을 $\mathbf{h}$로 쓴다 [@Chen2020]. 그 위의 projection head $g$는 hidden layer(은닉층) 하나인 multilayer perceptron(MLP, 다층 퍼셉트론)으로 $\mathbf{z} = \mathbf{W}^{(2)}\sigma(\mathbf{W}^{(1)}\mathbf{h})$를 내고($\sigma$는 ReLU), contrastive loss는 $\mathbf{h}$가 아니라 $\mathbf{z}$에 거는 편이 낫다 [@Chen2020]. 학습이 끝나면 projection head를 버리고 encoder와 $\mathbf{h}$를 downstream task에 쓴다 [@Chen2020]. 이 장은 projection head를 projector라고도 부른다.

이 장의 실험 encoder는 작은 CNN이다. convolution(합성곱) 32·64·128 channel, 그 뒤마다 BN과 ReLU, 앞 둘 뒤에 max pooling을 두고 마지막에 [5.2장 §2.3](../part05-architectures/05-02-vgg-resnet.md#23-11-convolution과-global-average-pooling)의 global average pooling으로 128차원 $\mathbf{h}$를 낸다. projector는 128 → 128 → 64인 MLP다. encoder는 parameter 93,120개, projector는 24,768개다.

### 3.2 InfoNCE

SimCLR은 negative를 따로 뽑지 않는다. 이미지 $N$개의 mini-batch(미니배치)에서 view $2N$개를 만들고, positive pair 하나마다 batch 안의 나머지 $2(N-1)$개 view를 negative로 쓴다 [@Chen2020]. 유사도 $\mathrm{sim}(\mathbf{u}, \mathbf{v})$는 ℓ2 normalize한 $\mathbf{u}$와 $\mathbf{v}$의 dot product(내적), 곧 cosine similarity다 [@Chen2020]. 같은 이미지의 두 view $i$, $j$에 대한 loss는 다음과 같다 [@Chen2020].

$$\ell_{i,j} = -\log \frac{\exp(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_j)/\tau)}{\sum_{k=1}^{2N} \mathbb{1}_{[k \neq i]} \exp(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau)}$$

$\mathbf{z}_i$는 view $i$의 projector 출력이고, $\tau$는 temperature(온도)다. $\mathbb{1}_{[k \neq i]}$는 $k \neq i$일 때 1, 아니면 0이라 분모에서 자기 자신을 뺀다. 분모의 항은 positive 하나와 negative $2(N-1)$개, 모두 $2N - 1$개다. 최종 loss는 batch의 모든 positive pair에 대해 $(i, j)$와 $(j, i)$ 두 방향을 다 계산해 평균한다 [@Chen2020]. SimCLR은 이 loss가 앞선 연구에서 쓰였다고 밝히고 normalized temperature-scaled cross entropy loss(NT-Xent)라 부른다 [@Chen2020].

같은 꼴을 CPC는 InfoNCE라 부른다 [@VanDenOord2018]. positive sample 하나와 negative sample $M - 1$개, 모두 $M$개로 된 집합에서 positive를 고르게 하는 loss이고, positive를 맞게 분류하는 categorical cross-entropy(교차 엔트로피)다 [@VanDenOord2018]. CPC 논문은 집합 크기를 $N$으로 쓰지만, 이 장은 batch의 이미지 수 $N$과 겹치지 않게 $M$으로 쓴다. SimCLR의 view 하나에서는 분모의 항이 $M = 2N - 1$개다.

mutual information(상호 정보량)은 한 변수를 알면 다른 변수의 불확실성이 얼마나 줄어드는지를 재는 양이다. CPC는 두 변수 $x$와 $c$의 mutual information을 다음처럼 쓴다 [@VanDenOord2018].

$$I(x; c) = \sum_{x, c} p(x, c) \log \frac{p(x \mid c)}{p(x)}$$

$x$와 $c$가 서로 관계없으면 $p(x \mid c) = p(x)$라 log 안이 1이 되고 $I(x; c) = 0$이다. 저자들은 집합 크기 $M$의 InfoNCE loss 값을 $L_M$이라 할 때 $I(x; c) \ge \log M - L_M$이고, 이 하한은 $M$이 클수록 조여진다고 보인다 [@VanDenOord2018]. 그래서 이 loss를 최소화하면 mutual information의 하한을 최대화한다 [@VanDenOord2018].

MoCo는 contrastive learning을 dictionary(사전) 찾기로 본다. encode한 query(쿼리)는 그와 맞는 key(키)와 비슷하고 나머지 key와는 달라야 한다 [@He2020]. 같은 이미지에서 나온 query와 key가 positive pair다 [@He2020]. 이 query·key는 [5.5장](../part05-architectures/05-05-attention.md)의 attention이 쓰는 query·key와는 다른 말이다. MoCo도 같은 loss를 positive 하나와 negative $K$개에 걸쳐 쓰고, 이것을 query를 positive key로 분류하려는 $(K+1)$-way softmax(소프트맥스) classifier(분류기)의 log loss로 설명한다 [@He2020]. 이 $K$는 MoCo 논문의 기호이고, §5에서 볼 DINO의 출력 차원 $K$와는 다른 수다. 이 장은 식의 이름으로 InfoNCE를 쓴다.

classification의 cross-entropy라는 말은 구현을 바로 알려 준다. 행 $i$의 logit(로짓)을 $\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_k)/\tau$로 두고 대각선을 $-\infty$로 막은 뒤, 정답 class를 positive의 번호로 주면 `F.cross_entropy`가 위 식이 된다. `F.cross_entropy`의 target은 정답 class index일 수 있고 [@PyTorch2026e], `F.normalize`는 기본으로 dim 1의 Euclidean norm(유클리드 노름)으로 vector를 나눈다 [@PyTorch2026o]. 식 그대로의 반복문과 대조한다.

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(5)
N, d, tau = 4, 8, 0.2                                      # 이미지 N장 → view 2N개, view i와 i + N이 같은 이미지
z = F.normalize(torch.randn(2 * N, d), dim=1)
sim = z @ z.T                                              # cosine similarity (2N, 2N)
pos = torch.cat([torch.arange(N, 2 * N), torch.arange(N)])  # view마다 positive의 번호
logits = (sim / tau).masked_fill(torch.eye(2 * N, dtype=torch.bool), float("-inf"))
ce = F.cross_entropy(logits, pos, reduction="none")       # (2N,) view마다 하나의 loss
loop = []
for i in range(2 * N):                                     # 식 그대로: 분모는 k ≠ i인 2N − 1개
    den = sum(math.exp(sim[i, k].item() / tau) for k in range(2 * N) if k != i)
    loop.append(-math.log(math.exp(sim[i, pos[i]].item() / tau) / den))
print(tuple(ce.shape), f"{ce.mean().item():.4f}", f"{sum(loop) / len(loop):.4f}")
print(f"최대 차이 {max(abs(a - b) for a, b in zip(ce.tolist(), loop)):.1e}")
print(f"view 하나의 negative {2 * N - 2}개, 분모의 항 {2 * N - 1}개")
```

```text
(8,) 1.9700 1.9700
최대 차이 1.5e-07
view 하나의 negative 6개, 분모의 항 7개
```

두 꼴의 평균은 1.9700으로 같고, view마다의 최대 차이는 $1.5 \times 10^{-7}$로 float32 반올림 수준이다. `ce`의 view $i$ 하나가 $\ell_{i,\,\mathrm{pos}(i)}$이므로 그 평균이 두 방향을 모두 평균한 최종 loss다. 이 장의 실험은 $N = 256$이라 view 하나의 negative가 $2 \times 255 = 510$개다.

InfoNCE가 무엇을 하는지는 두 성질로 나눠 보기도 한다. Wang·Isola는 positive pair의 feature가 가까운 alignment와, normalize한 feature가 hypersphere(초구) 위에 고르게 퍼지는 uniformity를 들고, contrastive loss가 점근적으로 두 성질을 함께 최적으로 만든다는 것을 증명한다 [@Wang2020]. 분자는 alignment를, 분모는 uniformity를 맡는다고 읽을 수 있다. §2.1의 상수 출력은 alignment는 완벽하지만 uniformity가 없는 경우다.

### 3.3 temperature

$\tau$는 similarity를 softmax 앞에서 나누는 값이다. SimCLR은 ℓ2 normalization과 temperature가 예제마다 gradient의 가중을 달리하고, 적절한 temperature가 구별하기 어려운 negative에서 배우도록 돕는다고 gradient를 분석해 설명한다 [@Chen2020]. SimCLR 논문의 linear evaluation은 고정한 base network 위에 linear classifier만 학습하는 평가로 [@Chen2020], [8.1장 §3.2](08-01-pretraining-representation.md#32-좋은-표현-단순한-head로-풀리나)의 linear probe와 같은 절차다. ImageNet linear evaluation에서 $\tau = 0.05$·0.1·0.5·1의 top-1은 59.7·64.4·60.7·58.0%였다(batch 4096, 100 epoch) [@Chen2020]. 너무 작아도 너무 커도 떨어진다. 이 장의 실험은 $\tau = 0.2$로 두었고 고르지 않았다.

### 3.4 projector 앞의 feature를 쓴다

nonlinear projection head를 써서 학습한 경우에도 projection head 앞의 $\mathbf{h}$가 뒤의 $\mathbf{z} = g(\mathbf{h})$보다 linear evaluation에서 10% 넘게 낫다 [@Chen2020]. 저자들은 $\mathbf{z}$가 data transformation에 invariant(불변)하도록 학습되므로 $g$가 downstream에 쓸모 있는 정보를 지울 수 있기 때문이라고 추측한다 [@Chen2020]. 예를 들어 회전에 invariant하게 학습한 $\mathbf{z}$에는 회전 정보가 없다. 그 정보가 필요한 task라면 $\mathbf{h}$에 남은 것을 써야 한다. 이 장의 probe도 encoder 출력 $\mathbf{h}$에 건다.

### 3.5 batch 크기와 MoCo

negative가 batch에서 오므로 batch 크기가 negative 수를 정한다. memory bank는 dataset(데이터셋)의 모든 sample의 표현을 모아 두고, mini-batch마다 dictionary를 거기서 무작위로 뽑는 방법이다 [@He2020]. SimCLR은 memory bank 없이 batch 크기를 256~8192로 바꿔 학습했고, batch 8192면 positive pair 하나당 negative가 16,382개다 [@Chen2020]. 학습 epoch이 적을 때(예: 100 epoch)는 큰 batch가 크게 유리했다 [@Chen2020]. batch를 무작위로 다시 뽑는 한, step과 epoch을 늘릴수록 batch 크기 사이의 차이가 줄거나 사라졌다 [@Chen2020]. 저자들은 큰 batch가 negative를 더 주어 수렴을 돕는다고 설명한다 [@Chen2020].

batch에 기대는 곳이 하나 더 있다. [4.6장 §4.3](../part04-deep-learning/04-06-regularization-normalization.md#43-출력이-batch의-다른-예제에-기댄다)에서 본 대로 BN의 출력은 batch의 다른 예제에 기댄다. 여러 device(장치)에 batch를 나눠 학습할 때 BN의 평균·variance(분산)를 device마다 따로 모으면 positive pair가 같은 device에서 계산되므로, 모델은 그 국소 정보 누출로 표현을 좋게 하지 않고도 positive를 맞힐 수 있다 [@Chen2020]. SimCLR은 BN 통계를 모든 device에 걸쳐 모은다(Global BN) [@Chen2020].

MoCo는 negative를 batch에서 떼어 놓는다. 저자들은 dictionary가 커야 하고, query와의 비교가 일관되도록 dictionary의 key가 같거나 비슷한 encoder로 만들어져야 한다고 본다 [@He2020]. 현재 mini-batch를 dictionary로 쓰는 end-to-end 방식은 key가 일관되지만 dictionary 크기가 mini-batch 크기, 곧 graphics processing unit(GPU, 그래픽 처리 장치)의 memory에 묶인다 [@He2020]. MoCo는 dictionary를 queue로 두어 현재 mini-batch의 key를 넣고 가장 오래된 mini-batch를 빼므로 dictionary 크기가 mini-batch 크기와 떨어진다 [@He2020]. key를 만드는 encoder는 backpropagation(역전파)이 아니라 $\theta_k \leftarrow m\theta_k + (1 - m)\theta_q$로 갱신하고, backpropagation으로 바뀌는 것은 query encoder parameter $\theta_q$뿐이다 [@He2020]. queue의 key는 여러 mini-batch에 걸쳐 그때그때의 key encoder가 만든 것이지만, 이 갱신으로 $\theta_k$가 $\theta_q$보다 천천히 변하므로 그 encoder들 사이의 차이를 작게 둘 수 있다 [@He2020]. 큰 momentum(기본 $m = 0.999$)이 $m = 0.9$보다 훨씬 잘 되어, 저자들은 천천히 변하는 key encoder가 queue를 쓰는 데 핵심이라고 본다 [@He2020]. query·key 표현은 ResNet encoder의 global average pooling 뒤 fully connected layer(완전 연결 층)가 낸 128차원 출력을 ℓ2 normalize한 것이고, temperature는 0.07이다 [@He2020]. 이 갱신 꼴은 §5의 DINO teacher에서 다시 나온다.

## 4. MAE: 가린 patch 되살리기

### 4.1 많이 가려야 task가 된다

masked autoencoder(MAE)는 입력 이미지의 무작위 patch를 가리고 빠진 pixel을 되살린다 [@He2021b]. [4.4장 §2.1](../part04-deep-learning/04-04-loss-functions.md#21-mse와-mae)의 mean absolute error(평균 절대 오차)도 MAE로 줄여 쓰지만 다른 말이다. 이 장의 MAE는 언제나 masked autoencoder다. 가리고 맞힌다는 점에서, 입력 일부를 가리고 그 자리를 맞히는 [8.2장 §3](08-02-language-pretraining.md#3-masked-language-modeling)의 masked prediction과 같은 생각이다. 다른 점은 가리는 비율이다. 높은 비율, 예를 들어 75%를 가려야 쉽지 않고 의미 있는 pretext task가 된다 [@He2021b]. 저자들은 흔히 15%를 쓰는 BERT와 대조되고 computer vision(컴퓨터 비전)의 관련 연구(20%~50%)보다도 훨씬 높다고 쓴다 [@He2021b].

까닭은 신호의 성질에 있다. 언어는 사람이 만든 정보 밀도 높은 신호이고, 이미지는 공간 중복이 큰 자연 신호라 빠진 patch를 이웃 patch에서 고수준 이해가 거의 없어도 되살릴 수 있다 [@He2021b]. 높은 비율로 무작위로 가리면 중복이 크게 사라져, 보이는 이웃 patch에서 extrapolation(외삽)하는 것으로는 쉽게 풀 수 없는 task가 된다 [@He2021b]. 고르는 방법도 정해져 있다. ViT처럼 이미지를 겹치지 않는 patch로 나누고, uniform distribution(균등 분포)으로 비복원 추출한 patch만 남긴다 [@He2021b]. uniform distribution으로 뽑으면 가린 patch가 이미지 가운데에 몰리는 center bias(중심 편향)를 막는다 [@He2021b]. ViT-L/16을 ImageNet-1K로 학습한 실험에서 75%가 linear probing과 fine-tuning(파인튜닝) 모두에 좋았다 [@He2021b].

### 4.2 비대칭 encoder–decoder

MAE는 encoder와 decoder의 크기와 입력이 다르다. encoder는 ViT이지만 보이는 patch에만 적용된다. 표준 ViT처럼 patch를 linear layer로 embedding하고 position embedding을 더해 Transformer block에 넣는다 [@He2021b]. 다만 전체의 작은 부분(예: 25%)만 처리한다 [@He2021b]. 가린 patch는 지우고 mask(마스크) token도 쓰지 않는다 [@He2021b]. decoder의 입력은 encode된 보이는 patch와 mask token을 합친 전체 token이고, mask token은 되살릴 빠진 patch가 있음을 나타내는 공유된 학습 vector 하나다 [@He2021b]. decoder는 전체 token에 position embedding을 더한다. 그러지 않으면 mask token은 이미지 안 자기 위치를 알 수 없다 [@He2021b].

이 비대칭은 [6.3장 §1.1](../part06-computer-vision/06-03-vit-swin.md#11-patch-embedding에-더하는-부품-셋)의 ViT가 patch를 token 열로 다루기 때문에 가능하다. Transformer block의 부품은 어디에도 위치 번호를 쓰지 않고, attention은 key가 몇 번째 위치인지 보지 않으며, 위치 정보는 token에 더한 position embedding으로만 들어온다([5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)). weight(가중치) 수도 token 수와 상관없다([5.6장 §2.2](../part05-architectures/05-06-transformer.md#22-위치마다-같은-weight)). 그래서 position embedding을 더한 뒤 token 몇 개를 빼도 block에는 더 짧은 token 모음일 뿐이고, 보이는 patch만 넣어도 된다. 이 장의 실험에서는 49개 가운데 12개다(§4.4). position embedding은 지우기 전에 49개 token 모두에 더하므로, 남은 12개도 자기 위치 정보를 지닌다(§4.5 실험 코드 `encoders.py`의 `PatchEncoder.tokens`). convolution은 kernel(커널) 안의 상대 위치마다 weight가 달라([5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)) 이웃이 격자의 제자리에 있다고 보고 계산한다. MAE 논문도 convolution은 regular grid에서 동작해 mask token이나 position embedding 같은 표지를 넣기가 쉽지 않았고, ViT가 그 구조 간극을 없앴다고 본다 [@He2021b]. [6.7장 §4.2](../part06-computer-vision/06-07-segmentation.md#42-세-부품)의 SAM image encoder가 MAE 방식으로 pre-train한 ViT였다.

decoder는 pre-training의 복원에만 쓰이고 인식용 표현은 encoder만 만든다. 그래서 decoder 구조를 encoder와 따로 정할 수 있다 [@He2021b]. 기본 decoder는 8 block, 폭 512이고 token당 floating point operations(FLOPs)가 ViT-L(24 block, 1024)의 9%다 [@He2021b]. encoder가 patch의 약 25%만 처리하므로 전체 pre-training 시간을 3배 이상 줄일 수 있고 메모리도 준다 [@He2021b]. encoder에서 mask token을 빼면 전체 학습 FLOPs가 3.3배 준다 [@He2021b]. accuracy(정확도)에도 차이가 난다. encoder가 mask token을 쓰면 linear probing accuracy가 14% 떨어졌다 [@He2021b]. pre-training 입력에는 mask token이 많지만 실제 이미지에는 없는 간극 때문이라고 저자들은 설명한다 [@He2021b]. decoder를 가볍게 둔다고 아무렇게나 만들어도 되는 것은 아니다. 충분히 깊은 decoder가 linear probing에 중요했고, 저자들은 pixel 복원 task와 인식 task 사이의 간극으로 설명한다 [@He2021b].

### 4.3 loss는 가린 patch에서만

decoder의 마지막 layer는 patch 하나의 pixel 수만큼 출력 channel을 둔 linear projection(투영)이다. loss는 pixel 공간에서 복원과 원 이미지 사이의 mean squared error(MSE, 평균 제곱 오차)를 가린 patch에서만 계산한다 [@He2021b]. 공식 구현은 $(\hat{\mathbf{x}} - \mathbf{x})^2$을 patch 안에서 평균한 뒤 가린 patch에서만 평균한다 [@Meta2026b]. 식으로 쓰면 다음과 같다.

$$L = \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \frac{1}{P^2 C} \lVert \hat{\mathbf{x}}_i - \mathbf{x}_i \rVert^2$$

$\mathcal{M}$은 가린 patch 번호의 집합이고 $|\mathcal{M}|$은 그 수다. $\mathbf{x}_i$는 $i$번째 patch의 pixel을 편 길이 $P^2C$의 vector, $\hat{\mathbf{x}}_i$는 decoder가 그 자리에 낸 vector다. $P$는 patch 한 변, $C$는 channel 수다. MSE 자체는 [4.4장 §2.1](../part04-deep-learning/04-04-loss-functions.md#21-mse와-mae)에서 보았다.

가린 patch에서만 loss를 거는 것은 결과를 보고 고른 것으로, 모든 pixel에 loss를 걸면 accuracy가 조금(약 0.5%) 떨어졌다 [@He2021b]. 모든 pixel에 loss를 거는 고전 denoising autoencoder(잡음 제거 오토인코더)와 다른 점이다 [@He2021b]. patch마다 그 pixel들의 평균과 standard deviation으로 normalize한 값을 target으로 쓰면 표현 품질이 올랐다 [@He2021b]. 공식 구현에서는 이 normalization이 `norm_pix_loss` 인자로 켜지고 기본은 꺼져 있다 [@Meta2026b]. 이 장의 실험은 끈 채로 둔다.

### 4.4 섞어서 자르고, 되돌려 채운다

보이는 patch만 고르는 일은 sparse 연산 없이 된다. 모든 patch의 token을 만들고 token 목록을 무작위로 섞은 뒤, masking 비율만큼 끝 부분을 지운다. 이것은 patch를 비복원 추출하는 것과 같다 [@He2021b]. encoding 뒤에는 mask token 목록을 붙이고 전체 목록을 unshuffle(섞기의 역)해 token을 target 위치에 맞춘다 [@He2021b].

공식 저장소의 `random_masking`은 sample마다 균등 난수 noise를 `argsort`해 작은 값의 patch를 남기고 큰 값의 patch를 지우며, 그 순서를 다시 `argsort`한 `ids_restore`로 순서를 되돌린다 [@Meta2026b]. `torch.rand`는 [0, 1)의 균등 난수를, `torch.argsort`는 오름차순으로 정렬하는 index를, `torch.gather`는 index가 가리키는 값을 모아 돌려준다 [@PyTorch2026zb]. 남길 patch 수는 `len_keep = int(L * (1 - mask_ratio))`로 계산하므로 소수 부분을 버린다 [@Meta2026b]. 28×28 이미지를 한 변 4인 patch로 자르면 $7 \times 7 = 49$개이고, 75%를 가리면 남길 수는 $\lfloor 49 \times 0.25 \rfloor = \lfloor 12.25 \rfloor = 12$개다. 실제로 가리는 비율은 다음과 같다.

$$\frac{49 - 12}{49} = \frac{37}{49} \approx 0.755$$

코드로 확인한다. patch마다 자기 번호를 값으로 넣어 두면 되돌린 순서를 바로 볼 수 있다.

```python
import torch

torch.manual_seed(5)
B, L, ratio = 2, 49, 0.75                                  # 28×28을 patch 4로 자르면 L = 7 × 7 = 49개
x = torch.arange(B * L, dtype=torch.float32).reshape(B, L, 1)   # patch마다 자기 번호를 값으로
keep_n = int(L * (1 - ratio))                              # 남길 수: 소수 부분을 버린다
ids_shuffle = torch.rand(B, L).argsort(dim=1)              # patch마다 균등 난수, 작은 값부터
ids_restore = ids_shuffle.argsort(dim=1)                   # 섞은 순서 → 원래 순서
visible = torch.gather(x, 1, ids_shuffle[:, :keep_n, None])   # encoder 입력 (B, keep_n, 1)
mask = torch.ones(B, L)
mask[:, :keep_n] = 0                                       # 섞은 순서에서 0이 남김, 1이 지움
mask = torch.gather(mask, 1, ids_restore)                  # 원래 patch 순서로
full = torch.cat([visible, torch.full((B, L - keep_n, 1), -1.0)], dim=1)   # 뒤에 mask token(여기서는 −1)
back = torch.gather(full, 1, ids_restore[..., None])       # unshuffle: decoder 입력의 순서
print(keep_n, tuple(visible.shape), mask.sum(1).tolist(), f"{mask.mean().item():.4f}")
print(torch.equal(back[mask == 0], x[mask == 0]), bool((back[mask == 1] == -1).all()))
```

```text
12 (2, 12, 1) [37.0, 37.0] 0.7551
True True
```

encoder 입력은 이미지마다 12개이고, 지운 patch는 이미지마다 37개, 비율은 0.7551이다. 공식 저장소의 mask도 0이 남김, 1이 지움이고 `ids_restore`로 gather해 원래 patch 순서로 되돌린다 [@Meta2026b]. 마지막 줄은 unshuffle 뒤 보이는 자리에는 원래 값이, 지운 자리에는 mask token이 들어갔음을 보인다. 이 장에서 75%는 논문과 공식 코드의 명목 비율이고, 이 실험에서 실제로 가린 비율은 75.5%다.

### 4.5 이 장의 작은 MAE

이 장의 MAE encoder는 [6.3장 §1.3](../part06-computer-vision/06-03-vit-swin.md#13-작은-vit를-pytorch로)의 작은 ViT(patch 4, $D = 64$, block 4개, attention head 4개)를 그대로 복사해 `patch`·`pos`·`encoder`만 쓴다. class token과 classification head는 쓰지 않고, position embedding은 class token 자리를 뺀 patch 자리 49행만 더한다. probe에 쓰는 feature는 encoder의 마지막 layer normalization(층 정규화) 뒤 patch token 49개의 평균(64차원)이다. decoder는 64 → 32 linear layer, mask token 하나, 학습하는 decoder position embedding 49행, pre-norm block 2개(폭 32, attention head 4개), 32 → 16 linear layer다. 16은 4×4 patch 하나의 pixel 수다. encoder는 parameter 204,352개, decoder는 29,680개다. encoder의 수에는 쓰지 않는 class token 자리의 position embedding 64개가 들어 있어, forward에 쓰는 것은 204,288개다.

> **표준과 관례** MAE 논문은 encoder의 feature를 linear probing과 fine-tuning에 쓴다 [@He2021b]. ViT의 class token 설계에 맞추려고 pre-training 때 보조 dummy token을 붙여 class token처럼 쓴다 [@He2021b]. 이 token 없이 average pooling으로도 비슷하게 잘 된다 [@He2021b]. 공식 linear probing 스크립트는 기본이 `global_pool=False`, 곧 class token 출력을 쓴다 [@Meta2026b]. 논문의 linear probing은 encoder feature와 linear classifier 사이에 affine이 없는 BatchNorm layer를 두고, 이 layer는 학습 뒤 classifier에 흡수되어 linear 성질을 깨지 않는다 [@He2021b]. encoder와 decoder 입력에는 sine-cosine position embedding을 쓴다 [@He2021b]. 공식 저장소 README는 그 코드가 논문의 PyTorch/GPU 재구현이라고 밝힌다 [@Meta2026b]. 이 장은 class token 없이 patch token 평균을 쓰고, feature를 probe 학습 쪽의 평균과 standard deviation으로 standardize(표준화)하며, 6.3장 ViT의 학습하는 position embedding을 그대로 쓴다.

## 5. DINO와 DINOv2

### 5.1 같은 구조의 teacher를 맞힌다

self-distillation with no labels(DINO)는 Caron 등이 label 없는 self-distillation의 한 형태로 해석해 붙인 self-supervised 방법의 이름이다 [@Caron2021]. [6.10장 §6.2](../part06-computer-vision/06-10-detection-detr.md#62-deformable-detr)에서 이름만 든 DETR 계열 detector(검출기) DINO와는 다른 모델이다. knowledge distillation은 student network가 주어진 teacher network의 출력에 맞추도록 학습하는 방식이고 [@Caron2021], [1.4장](../part01-big-picture/01-04-training-methods-map.md)에서 distillation으로 처음 보았다. 보통의 distillation은 이미 학습한 큰 teacher의 출력을 작은 student가 따라 한다. DINO의 student와 teacher는 같은 구조이고 parameter만 다르며 [@Caron2021], teacher는 미리 주어지지 않고 학습 중에 student로부터 만들어진다(§5.2).

두 network는 입력마다 $K$차원 probability distribution $P_s$·$P_t$를 내고, 각각 출력을 temperature softmax로 normalize한 것이다 [@Caron2021]. 이 장의 기호로 쓰면 다음과 같다.

$$P_s(\mathbf{x}) = \mathrm{softmax}\!\left(\frac{g_{\theta_s}(\mathbf{x})}{\tau_s}\right), \qquad P_t(\mathbf{x}) = \mathrm{softmax}\!\left(\frac{g_{\theta_t}(\mathbf{x}) - \mathbf{c}}{\tau_t}\right)$$

$g_{\theta_s}$와 $g_{\theta_t}$는 student와 teacher network이고 parameter가 각각 $\theta_s$, $\theta_t$다. §5는 원 논문의 기호대로 $g$를 network 전체로, §5.4의 $h$를 그 안의 projection head로 쓴다(§3.1에서는 $g$가 projection head, 굵은 $\mathbf{h}$가 representation이었다). $\tau_s$와 $\tau_t$는 두 network의 temperature, $\mathbf{c}$는 §5.3의 center vector다. softmax는 $K$개 출력 차원에 걸쳐 한다. teacher를 고정한 채 student parameter $\theta_s$에 대해 cross-entropy $H(P_t, P_s)$를 최소화해 두 distribution을 맞추고, $H(\mathbf{a}, \mathbf{b}) = -\sum_k a_k \log b_k$다 [@Caron2021]. 두 network에는 같은 이미지의 다른 view가 들어간다. multi-crop(여러 크기의 crop, §5.4)을 뺀 의사코드에서 loss는 두 view의 student·teacher 출력으로 $H(\mathbf{t}_1, \mathbf{s}_2)/2 + H(\mathbf{t}_2, \mathbf{s}_1)/2$이다 [@Caron2021]. $\mathbf{t}_1$은 view 1의 teacher distribution, $\mathbf{s}_2$는 view 2의 student distribution이다. cross-entropy와 entropy(엔트로피)는 [2.4장 §3](../part02-math-and-tools/02-04-information-theory.md#3-cross-entropy)에서 보았다.

### 5.2 teacher는 student의 EMA

DINO는 teacher에 stop-gradient를 걸어 gradient가 student로만 흐르게 하고, teacher parameter는 student parameter의 EMA로 갱신한다 [@Caron2021]. EMA는 [4.5장 §3.2](../part04-deep-learning/04-05-optimizers-learning-rate.md#32-rmsprop-오래된-gradient를-잊는다)에서 RMSProp의 update 꼴로 보았다. 갱신 식은 다음과 같다 [@Caron2021].

$$\theta_t \leftarrow \lambda\,\theta_t + (1 - \lambda)\,\theta_s$$

$\lambda$는 학습 동안 cosine schedule로 0.996에서 1로 간다 [@Caron2021]. §3.5의 MoCo key encoder와 같은 꼴이고, MoCo의 $m$이 여기의 $\lambda$에 해당한다. [4.5장 §3.2](../part04-deep-learning/04-05-optimizers-learning-rate.md#32-rmsprop-오래된-gradient를-잊는다)의 식에서는 $\rho$ 자리다. [4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)의 $\lambda$는 weight decay(가중치 감쇠) 계수라 이 절의 $\lambda$와 다르다. 저자들은 student weight를 그대로 teacher로 복사하면 수렴하지 않고, teacher를 한 epoch 동안 고정해도 놀랍도록 잘 된다고 보고한다 [@Caron2021]. MoCo는 queue를 쓰려고 momentum encoder로 key encoder를 천천히 바꿨다(§3.5) [@He2020]. DINO에는 queue도 contrastive loss도 없어서, 저자들은 그 역할이 self-training(자기 학습)에서 쓰는 teacher의 역할에 더 가까울 수 있다고 본다 [@Caron2021]. self-training은 [3.10장 §2.2](../part03-ml-basics/03-10-other-learning-paradigms.md#22-self-training)에서 보았다. EMA teacher는 학습 내내 student보다 성능이 좋아 더 좋은 target feature로 student를 이끈다 [@Caron2021]. 저자들은 이것을 exponential decay(지수 감쇠)를 둔 Polyak-Ruppert averaging과 비슷한 model ensemble(앙상블)로 본다 [@Caron2021]. 위 갱신 식을 거듭 풀면 teacher parameter는 지난 student parameter를 나중 것일수록 크게 가중한 평균이다.

stop-gradient는 PyTorch에서 teacher의 forward를 `torch.no_grad` 안에서 하거나 출력을 `detach`하는 것이다. `torch.no_grad`는 gradient 계산을 끄는 context manager이고 [@PyTorch2026], `Tensor.detach`는 현재 computational graph(계산 그래프)에서 떼어 낸, gradient를 요구하지 않는 새 tensor를 돌려준다 [@PyTorch2026zb]. teacher parameter에 `requires_grad_(False)`를 걸어도 된다. [6.4장 §3.3](../part06-computer-vision/06-04-backbone-neck-head.md#33-고정한다는-것)에서 backbone(백본)을 고정할 때 쓴 방법이다. 어느 방법이든 teacher parameter에는 gradient가 쌓이지 않는다. 이 장의 실험 코드 `two_views.py`는 `requires_grad_(False)`와 `torch.no_grad`를 함께 쓴다. 구조와의 연결에서 코드로 확인한다.

### 5.3 centering과 sharpening

EMA teacher만으로는 collapse를 막지 못한다. DINO가 말하는 collapse는 두 형태다. 입력과 상관없이 출력이 모든 차원에서 uniform이거나, 한 차원이 지배하는 것이다 [@Caron2021]. DINO는 teacher 출력에 두 연산을 건다. centering은 한 차원이 지배하는 것을 막지만 uniform distribution으로의 collapse를 부추기고, sharpening은 반대 효과를 낸다 [@Caron2021]. 둘을 함께 쓰면 효과가 균형을 이뤄 momentum teacher가 있을 때 collapse를 피하기에 충분하다 [@Caron2021].

centering은 teacher 출력에서 center $\mathbf{c}$를 빼는 것이다. center는 1차 batch 통계, 곧 batch 평균에만 기대고, 다음 EMA로 갱신한다 [@Caron2021].

$$\mathbf{c} \leftarrow m\,\mathbf{c} + (1 - m)\,\frac{1}{B}\sum_{i=1}^{B} g_{\theta_t}(\mathbf{x}_i)$$

$m$은 지난 center를 남기는 비율이고(0.9면 새 batch 평균은 0.1만 반영된다), §5.2에서 $\lambda$와 짝지은 MoCo의 $m$과는 글자만 같다. $B$는 batch 크기다. 공식 구현의 `center_momentum` 기본값은 0.9다 [@Meta2026c]. 저자들은 center를 EMA로 갱신하므로 batch 크기가 달라도 잘 된다고 쓴다 [@Caron2021]. centering은 batch의 1차 통계에만 기대므로, 이 방법은 안정성을 내주는 대신 batch에 덜 기댄다고도 쓴다 [@Caron2021]. sharpening은 teacher softmax의 temperature $\tau_t$를 낮게 두는 것이다 [@Caron2021].

두 연산이 무엇을 하는지는 teacher distribution의 entropy로 본다. 다음 코드는 한 차원이 모든 입력에서 큰 teacher 출력을 만들고, 두 연산을 하나씩 켜서 distribution의 entropy와 입력마다 가장 큰 차원이 몇 종류인지 센다. 학습은 하지 않는다. 한 batch의 출력에 두 연산을 거는 것만 본다.

```python
import torch
import torch.nn.functional as F

def entropy(p):                                            # 행마다 −Σ p log p (nat)
    return -(p * p.clamp_min(1e-12).log()).sum(1)

torch.manual_seed(5)
B, K = 64, 16                                              # 입력 64개, teacher 출력 16차원
t = 0.1 * torch.randn(B, K)                                # 입력마다 조금씩 다른 teacher 출력
t[:, 3] += 1.0                                             # 한 차원이 모든 입력에서 크다
c = t.mean(0)                                              # center: batch 평균
for name, logit, tau in (("그대로, τ_t = 1", t, 1.0), ("centering만, τ_t = 1", t - c, 1.0),
                         ("sharpening만, τ_t = 0.04", t, 0.04), ("둘 다, τ_t = 0.04", t - c, 0.04)):
    p = F.softmax(logit / tau, dim=1)                      # teacher 분포 (B, K)
    print(f"{name}: entropy 평균 {entropy(p).mean():.3f}, 가장 큰 차원의 종류 {p.argmax(1).unique().numel()}개")
print(f"log K = {torch.tensor(float(K)).log():.3f}")
```

```text
그대로, τ_t = 1: entropy 평균 2.717, 가장 큰 차원의 종류 1개
centering만, τ_t = 1: entropy 평균 2.768, 가장 큰 차원의 종류 16개
sharpening만, τ_t = 0.04: entropy 평균 0.000, 가장 큰 차원의 종류 1개
둘 다, τ_t = 0.04: entropy 평균 1.414, 가장 큰 차원의 종류 16개
log K = 2.773
```

sharpening만 걸면 모든 입력의 distribution이 차원 3 하나에 몰려 entropy가 0.000이다. 한 차원이 지배하는 collapse다. centering만 걸면 차원 3의 우세는 사라지지만 distribution이 거의 평평해 entropy가 $\log K = 2.773$에 가까운 2.768이다. uniform collapse 쪽이다. 둘을 함께 걸어야 입력마다 다른 차원이 뾰족하게 서서, 가장 큰 차원이 16종류이고 entropy가 1.414다. student가 이 distribution을 맞히려면 입력을 구별해야 한다.

DINO 논문은 학습 중의 같은 현상을 cross-entropy를 둘로 나눠 본다 [@Caron2021].

$$H(P_t, P_s) = H(P_t) + D_{\mathrm{KL}}(P_t \,\|\, P_s)$$

$H(P_t)$는 teacher distribution의 entropy이고(논문은 $h(P_t)$로 쓴다) [@Caron2021], $D_{\mathrm{KL}}$은 [2.4장 §4](../part02-math-and-tools/02-04-information-theory.md#4-kl-divergence)의 KL divergence(KL 발산)로 두 distribution이 같을 때만 0이다. 저자들은 KL이 0인 것을 출력이 상수가 된 것, 곧 collapse의 표시로 읽고, centering이나 sharpening 가운데 하나를 빼면 학습 중 KL이 0으로 수렴했다고 보고한다 [@Caron2021]. 한 연산을 뺄 때 teacher target의 entropy는 centering이 없으면 0으로, sharpening이 없으면 $-\log(1/K) = \log K$로 수렴했다 [@Caron2021]. 두 연산이 서로 다른 collapse를 막는 것이다. §6의 실험에서 centering을 뺀 조건이 이것을 MNIST에서 본다.

### 5.4 설정: 논문, 공식 구현, 이 장

DINO의 network $g$는 backbone $f$(ViT 또는 ResNet)와 projection head $h$의 합성 $g = h \circ f$이고, downstream task에는 backbone $f$의 출력을 쓴다 [@Caron2021]. projection head는 hidden 차원 2048인 3-layer MLP 뒤에 ℓ2 normalization과 $K$차원 fully connected layer를 둔 것이다 [@Caron2021]. predictor를 쓰지 않으므로 student와 teacher의 구조가 똑같다 [@Caron2021]. ViT는 기본으로 batch normalization을 쓰지 않으므로, DINO를 ViT에 걸 때 projection head에도 BN을 쓰지 않아 시스템 전체가 BN-free다 [@Caron2021].

multi-crop은 한 이미지에서 global view 둘과 해상도가 더 작은 local view 여럿을 만들고, 모든 crop은 student에, global view만 teacher에 넣는다 [@Caron2021]. student가 이미지의 일부만 보고 전체를 본 teacher의 distribution을 맞히게 하는 「local-to-global」 대응이다 [@Caron2021]. 기본은 원본의 넓은 영역(예: 50% 넘게)을 덮는 224² global view 둘과 좁은 영역(예: 50% 미만)을 덮는 96² local view 여럿이다 [@Caron2021].

> **표준과 관례** 논문은 $\tau_s = 0.1$로 두고, $\tau_t$는 처음 30 epoch 동안 0.04에서 0.07로 linear warmup(워밍업)한다 [@Caron2021]. 여기서 warmup은 learning rate(학습률)가 아니라 teacher temperature를 처음에 낮게 두었다가 올리는 것이다. 공식 구현의 기본값은 `teacher_temp` 0.04에 `warmup_teacher_temp_epochs` 0이라, 기본값으로는 teacher temperature가 처음부터 0.04다 [@Meta2026c]. 공식 구현의 teacher EMA $\lambda$ 기본값은 0.996이고 cosine scheduler로 1까지 올리며 [@Meta2026c], head 출력 차원 $K$의 기본값은 65536이다 [@Meta2026c]. 이 장의 실험은 multi-crop 없이 view 둘로, $\tau_s = 0.1$, $\tau_t = 0.04$, $\lambda = 0.996$, $m = 0.9$를 모두 고정하고, head는 128 → 128 → 256인 2-layer MLP(parameter 49,536개)로 줄였다. teacher도 train mode로 forward해 BN은 batch 통계를 쓰고, EMA는 parameter에만 건다.

### 5.5 DINOv2

DINOv2는 DINO와 iBOT loss를 SwAV의 centering과 결합한 discriminative self-supervised 방법에, feature를 퍼뜨리는 regularizer와 짧은 고해상도 학습 단계를 더한 것이다 [@Oquab2024]. 이 장은 DINOv2를 출처로만 다룬다. 무엇을 맞히는지는 둘로 나뉜다.

- **image-level(DINO).** 같은 이미지의 다른 crop에서 얻은 student·teacher ViT class token feature 사이의 cross-entropy이고, teacher head는 지난 student의 EMA로 만든다 [@Oquab2024].
- **patch-level(iBOT).** student 입력 patch의 일부만 가리고 teacher에는 가리지 않은 입력을 준 뒤, student iBOT head를 mask token 자리에, teacher iBOT head를 그에 대응하는 보이는 teacher patch token에 걸어 cross-entropy를 계산한다 [@Oquab2024]. MAE처럼 가린 자리를 맞히지만, 정답이 pixel이 아니라 teacher의 distribution이다.

두 loss의 head weight는 따로 둔다. 큰 규모에서는 공유가 더 나빴다 [@Oquab2024]. teacher의 softmax-centering은 SwAV의 Sinkhorn-Knopp centering으로 바꾸고, Sinkhorn-Knopp 알고리즘을 3회 반복한다 [@Oquab2024]. student에는 softmax normalization을 쓴다 [@Oquab2024]. 원문은 이 단계를 Sinkhorn-Knopp batch normalization이라고도 부르지만, DINO의 centering 자리에서 teacher 출력에 거는 normalization 단계이고 [4.6장 §4](../part04-deep-learning/04-06-regularization-normalization.md#4-batch-normalization)의 BN layer와는 다르다. SwAV는 batch마다 고르게 나뉘는 제약 아래 온라인으로 clustering을 하고, 그 제약을 Sinkhorn-Knopp 변환으로 푼다 [@Chen2020b]. KoLeo regularizer는 batch 안 feature가 고르게 퍼지도록 장려한다 [@Oquab2024]. §3.2의 uniformity와 같은 방향의 항이다.

데이터도 바꿨다. LVD-142M은 큰 uncurated pool에서 여러 curated dataset의 이미지에 가까운 이미지를 retrieval해 모은 정제 dataset(1억 4,200만 장)이다 [@Oquab2024]. 그 uncurated 원천은 공개된 web crawl 저장소의 web page에서 image URL을 뽑아 받은 뒤 deduplication(중복 제거)·NSFW 거르기·얼굴 흐리기를 거친 이미지 12억 장이다 [@Oquab2024]. 거의 같은 이미지를 지우는 copy detection을 걸고, 평가에 쓰는 benchmark(벤치마크)의 test·validation 이미지와 거의 같은 이미지도 지운다 [@Oquab2024]. 이런 수집·정제는 [8.4장](08-04-pretraining-data.md)에서 본다. 가장 큰 ViT-g backbone은 parameter 11억 개이고 [@Oquab2024], 작은 모델은 training from scratch(처음부터 학습)를 하지 않고 ViT-g에서 distillation한다 [@Oquab2024]. 이때의 distillation은 9.6장에서 본다.

## 6. MNIST에서 비교

### 6.1 설정과 가설

§3~§5의 세 방법과 collapse 조건 둘을 같은 데이터에서 학습하고, label 수를 바꿔 가며 encoder feature를 probe로 잰다. probe는 [8.1장 §3.2](08-01-pretraining-representation.md#32-좋은-표현-단순한-head로-풀리나)의 linear probe와 [3.9장 §6](../part03-ml-basics/03-09-classical-ml.md#6-거리로-고르는-모델-k-nearest-neighbors)의 k-nearest neighbors(k-NN, k-최근접 이웃)다. 비교 기준은 학습하지 않은 무작위 encoder와, 같은 label만으로 같은 CNN을 처음부터 supervised로 학습한 모델이다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 데이터: MNIST는 train 60,000장, test 10,000장이고 이미지는 28×28 회색조, class는 10개다 [@LeCun2024]. self-supervised 조건은 train 60,000장을 label 없이 쓴다. label은 probe와 (아)에서만 쓴다. pixel은 255로 나눠 0~1로 두고 standardize하지 않는다.
- 조건 여덟:

| 조건 | 학습 | encoder | step |
|---|---|---|---|
| (가) 무작위 CNN | 없다 | CNN(§3.1) | 0 |
| (나) SimCLR | InfoNCE, $\tau = 0.2$, projector 128 → 128 → 64 | CNN | 1,000 |
| (다) positive만 | $-\cos(\mathbf{z}_1, \mathbf{z}_2)$, (나)와 같은 projector | CNN | 1,000 |
| (라) DINO | $\tau_s = 0.1$, $\tau_t = 0.04$, $\lambda = 0.996$, $m = 0.9$, head 출력 256(§5.4) | CNN | 1,000 |
| (마) centering 없는 DINO | (라)에서 center를 0으로 둔다 | CNN | 1,000 |
| (바) MAE | 명목 75%, 보이는 patch 12개, decoder 폭 32·block 2(§4.5) | ViT(§4.5) | 2,000 |
| (사) 무작위 ViT | 없다 | ViT | 0 |
| (아) 처음부터 supervised | label 10·100개/class만으로 CNN과 linear layer(128 → 10)를 cross-entropy로 함께 학습 | CNN | 500 |

- 학습: [4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)의 AdamW, learning rate $10^{-3}$, batch 256, weight decay $10^{-4}$(MAE는 0.05)다. batch는 step마다 train에서 복원 추출하고, (아)는 고른 label 풀에서 뽑는다. (나)~(마)는 두 view에, (아)는 뽑은 이미지에 한 번 §1.2의 augmentation을 걸고, MAE는 augmentation 없이 masking만 한다. 학습과 feature 계산은 MPS float32이고, 난수는 모두 CPU의 seed 고정 생성기에서 뽑는다.
- 평가: encoder를 eval mode로 두고 feature를 뽑는다. CNN은 global average pooling 출력(128차원), ViT는 patch token 평균(64차원)이다. label은 train에서 class마다 10·100·5,000장을 학습 seed로 고른다. k-NN은 고른 feature 가운데 cosine similarity가 가장 큰 20개의 다수결이다. label 10개/class면 이웃 20개 가운데 적어도 10개는 다른 class에서 오므로, k-NN 10은 feature가 좋아도 낮게 나오기 쉽다. linear probe는 [8.1장 §3.2](08-01-pretraining-representation.md#32-좋은-표현-단순한-head로-풀리나)와 같다. 고른 쪽 feature의 평균과 standard deviation으로 standardize하고 linear layer 하나를 Adam(learning rate $10^{-2}$, weight decay $10^{-3}$)으로 full batch 300 step 학습한다. 평가는 test 10,000장 전부이고 probe는 CPU에서 계산한다. collapse 지표는 §2.2의 standard deviation을 test 10,000장의 projector·head 출력으로 잰다. (아)는 probe가 아니라 학습한 모델 전체의 test accuracy다.
- seed: 5~9. seed가 초기값, batch, augmentation, mask, label 고르기, probe 초기값을 정한다.

**가설(실행 전에 정함).** 다섯 seed에서 모두 성립해야 성립으로 본다. 문턱은 본 실행 전 seed 0의 시험 실행에서 정했다.

- H1. label 10개/class에서 (나)의 linear probe가 (아)보다 0.1 이상 높다.
- H2. (다)와 (마)의 projector·head 출력 standard deviation은 0.01 미만이고, (나)는 0.05보다 크다.
- H3. label 5,000개/class에서 (나)의 k-NN이 (가)보다 높다.

가설 없이 잰 것도 셋이다. M1은 (라)의 standard deviation과 probe, M2는 같은 ViT 구조인 (바)와 (사)의 차이, M3은 collapse한 (다)의 encoder feature probe다.

### 6.2 결과

[`run.py`](../code/part08/08-03-visual-self-supervised/README.md)의 출력이다. accuracy는 다섯 seed의 평균이고, standard deviation 칸은 다섯 seed의 최솟값~최댓값이다.

| 조건 | linear 10 | linear 100 | linear 5,000 | k-NN 10 | k-NN 100 | k-NN 5,000 | 출력 standard deviation |
|---|---|---|---|---|---|---|---|
| (가) 무작위 CNN | 0.722 | 0.875 | 0.929 | 0.387 | 0.695 | 0.887 | — |
| (나) SimCLR | 0.899 | 0.963 | 0.978 | 0.562 | 0.859 | 0.960 | 0.1190~0.1210 |
| (다) positive만 | 0.733 | 0.878 | 0.896 | 0.271 | 0.584 | 0.875 | 0.0002~0.0005 |
| (라) DINO | 0.881 | 0.955 | 0.970 | 0.520 | 0.822 | 0.941 | 0.0392~0.0436 |
| (마) centering 없는 DINO | 0.838 | 0.943 | 0.960 | 0.457 | 0.736 | 0.912 | 0.0073~0.0140 |
| (아) 처음부터 supervised | 0.860 | 0.934 | — | — | — | — | — |
| (바) MAE | 0.789 | 0.883 | 0.903 | 0.710 | 0.832 | 0.907 | — |
| (사) 무작위 ViT | 0.335 | 0.507 | 0.555 | 0.249 | 0.315 | 0.415 | — |

열 이름의 숫자는 class당 label 수다. (아)의 두 칸은 같은 label 수로 학습한 모델의 test accuracy다. CNN 조건(위 여섯 행)과 ViT 조건(아래 두 행)은 encoder가 달라 행끼리 비교하지 않는다.

![class당 label 수별 linear probe test accuracy](../figures/08-03-label-probe.svg)

그림: 위는 CNN encoder 조건과 처음부터 supervised, 아래는 ViT encoder 조건의 linear probe test accuracy다. 선은 다섯 seed의 평균, 세로 막대는 seed 사이의 최솟값~최댓값이고, 겹치지 않게 조건마다 가로 위치를 조금씩 비켰다. 두 패널의 세로축 범위가 다르다. (마)는 그림에 넣지 않고 표에만 둔다.

**판정.**

- H1은 성립하지 않았다. label 10개/class에서 (나) linear − (아)는 seed마다 $-0.017 \sim 0.191$이었다. (아)는 0.697~0.923으로 seed에 따라 크게 흔들렸고, (나)는 0.888~0.906이었다. 다섯 seed 가운데 둘에서는 (아)가 (나)보다 높았다.
- H2도 성립하지 않았다. (다)는 0.0002~0.0005로 0.01 미만이었고 (나)는 0.1190~0.1210이었다. (마)는 0.0073~0.0140이었고, 다섯 seed 가운데 셋이 0.01 이상(0.0123, 0.0140, 0.0123)이었다.
- H3은 성립했다. label 5,000개/class의 k-NN에서 (나) − (가)는 0.064~0.086이었다.

실행 조건은 Apple M5 Pro, 학습과 feature 계산은 MPS float32, probe는 CPU, Python 3.14.6, PyTorch 2.11.0이다. 새 프로세스로 두 번 돌려 시간 줄과 메모리 줄을 빼면 출력이 같았다. 다섯 seed 전체는 두 번의 실행에서 각각 24분과 20분 걸렸고, 그동안 다른 무거운 작업이 함께 돌았다. 프로세스의 최대 메모리는 1.66GB였다(1GB = $2^{30}$ byte).

### 6.3 읽는 법

- **collapse.** (다)는 다섯 seed 모두 마지막 step의 loss가 $-1.0000$이었고 projector 출력의 standard deviation이 0.0002~0.0005였다. 64차원의 등방 기준값 $1/\sqrt{64} = 0.125$에 가까운 (나)의 0.1190~0.1210과 비교하면 출력이 거의 한 점으로 모였다. §2.1의 코드에서 본 최솟값을 MNIST 학습이 실제로 찾아간 것이다.
- **collapse한 projector 앞의 encoder(M3).** (다)의 encoder feature를 같은 seed의 무작위 CNN과 비교하면, linear probe는 label 10·100개/class에서 seed에 따라 위아래였고(차이 $-0.016 \sim 0.052$) 5,000개/class에서는 다섯 seed 모두 0.020~0.045 낮았다. k-NN은 label 10·100개/class에서 다섯 seed 모두 무작위 CNN보다 낮았다. projector 출력이 한 점으로 모여도 encoder feature까지 한 점이 되지는 않았지만, 학습이 무작위 encoder보다 나은 거리 구조를 만들지도 못했다.
- **centering을 뺀 DINO.** (마)의 standard deviation은 0.0073~0.0140으로 (라)의 0.0392~0.0436보다 훨씬 작았다. 마지막 step의 loss도 (마)가 0.0028~0.3191, (라)가 0.9601~1.3558이었다. §5.3에서 cross-entropy는 teacher entropy와 KL의 합이고 둘 다 0 이상이므로, loss가 0에 가깝다는 것은 두 항이 모두 작다는 뜻이다. DINO 논문이 centering을 뺄 때 본 방향과 같다. 다만 이 실험의 1,000 step에서는 다섯 seed 모두 0.01 아래까지 무너지지는 않았다. H2는 이 부분에서 깨졌다.
- **DINO(M1).** (라)의 standard deviation 0.0392~0.0436은 256차원 기준값 $1/\sqrt{256} = 0.0625$보다 작지만 (마)보다 크다. linear probe는 0.881·0.955·0.970으로 (나)보다 조금 낮았다. 이 장의 DINO는 multi-crop이 없고 설정을 고르지 않았으므로 두 방법의 우열로 읽지 않는다.
- **적은 label과 training from scratch.** label 10개/class, 곧 100장으로도 augmentation을 건 supervised 학습이 평균 0.860에 이르렀다. MNIST가 쉬운 데이터라 적은 label의 불리함이 작았다. 가설에 없던 관찰로, label 100개/class에서는 (나)의 linear probe가 (아)보다 다섯 seed 모두에서 0.008~0.036 높았다. label 10개/class에서 두 평균의 차이는 0.039였고, seed 사이 범위의 폭은 (아)가 0.226, (나)가 0.018이었다. (아)의 넓은 폭은 한 seed의 0.697에서 왔고 나머지 넷은 0.879~0.923이었으므로, 다섯 seed로는 training from scratch가 얼마나 자주 이렇게 흔들리는지 말할 수 없다.
- **MAE(M2).** 같은 ViT 구조에서 (바)는 (사)보다 linear probe가 label 10개/class에서 0.391~0.488, 5,000개/class에서 0.261~0.421 높았다. 학습 전의 출발점도 encoder마다 달랐다. 무작위 ViT의 linear probe는 label 5,000개/class에서도 0.497~0.631이었고, 무작위 CNN은 0.920~0.936이었다. feature 차원도 다르므로 우열로 읽지 않지만, convolution은 무작위 weight로도 이웃 pixel을 묶는 구조를 갖고 ViT는 그런 inductive bias가 적다는 [6.3장 §3.1](../part06-computer-vision/06-03-vit-swin.md#31-inductive-bias가-적다)과 같은 방향이다.
- **이 데이터의 한계.** MNIST에서는 무작위 CNN도 label 5,000개/class의 linear probe가 0.929였다. 위 결과는 28×28 숫자와 작은 encoder에서의 비교이고, 큰 데이터의 결과는 §7.2의 출처로만 안다.

## 7. 설계 비교와 범위

### 7.1 설계 비교표

| 방법 | 정답 | negative | collapse를 막는 수단 | encoder 제약 | batch 의존 | 옮길 때 버리는 부품 |
|---|---|---|---|---|---|---|
| SimCLR | 같은 이미지의 다른 view | batch 안 $2(N-1)$개 | negative | 없다(논문은 ResNet) | negative 수가 batch 크기로 정해진다 | projector |
| MoCo | 같은 이미지의 다른 view에서 낸 key | queue의 key $K$개 | negative | 없다 | dictionary 크기가 batch와 떨어진다. queue를 쓰려면 key encoder가 천천히 변해야 한다 | 마지막 fully connected layer, 두 encoder 가운데 하나 |
| BYOL·SimSiam | 다른 view의 표현 | 없다 | predictor와 stop-gradient(BYOL은 EMA target도) | 없다 | 덜 민감하다 | BYOL은 online encoder 말고 모두(projector, predictor, target network) |
| MAE | 가린 patch의 pixel | 없다 | 이미지마다 다른 pixel을 되살린다 | 보이는 patch만 받는 token 열 encoder(ViT) | loss가 이미지마다 따로다 | decoder, mask token |
| DINO | teacher distribution | 없다 | EMA teacher, stop-gradient, centering·sharpening | 없다(ViT와 ResNet) | center가 batch 평균이다 | head, 두 network 가운데 하나 |
| DINOv2 | teacher distribution(이미지 하나·가린 patch) | 없다 | EMA teacher에, centering 대신 Sinkhorn-Knopp, 그리고 KoLeo | ViT(class token과 patch token) | Sinkhorn-Knopp가 batch에 걸린다 | DINO head와 iBOT head |

표의 「batch 의존」과 「encoder 제약」 칸은 각 방법의 설계에서 이 장이 읽어 낸 것이다. BYOL은 contrastive 방법보다 batch 크기와 augmentation 구성의 변화에 덜 민감하다고 보고되었고, random crop만 쓸 때 SimCLR보다 성능 하락이 훨씬 작았다 [@Grill2020]. MAE의 제약은 §4.2의 비대칭에서 온다. encoder가 보이는 patch만 받으려면, Transformer block처럼 위치 번호를 쓰지 않는 block으로 token 모음을 받고 위치는 token에 더한 position embedding으로만 다루는 encoder여야 한다([5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)). kernel 안의 상대 위치마다 weight가 다른 convolution은 regular grid에 기댄다(§4.2).

### 7.2 논문이 보고한 결과와 그 조건

| 결과 | 측정 조건 | 출처 |
|---|---|---|
| SimCLR ImageNet linear top-1 69.3%, top-5 89.0% | ResNet-50(1×), 1000 epoch pre-training, linear evaluation | [@Chen2020] |
| SimCLR ImageNet linear top-1 76.5% | ResNet-50(4×), 1000 epoch, 당시 supervised ResNet-50과 맞먹는다 | [@Chen2020] |
| SimCLR label 1% fine-tuning top-5 85.8% | ResNet-50(4×), ImageNet label 1%(class마다 약 12.8장) | [@Chen2020] |
| MoCo ImageNet linear 60.6% | ResNet-50, ImageNet train 200 epoch·mini-batch 256, $K = 65536$, $m = 0.999$, 고정한 global average pooling feature 위 linear classifier 100 epoch | [@He2020] |
| BYOL ImageNet linear top-1 74.3% | ResNet-50, linear evaluation protocol | [@Grill2020] |
| DINO linear 75.3%, k-NN 67.5% | ResNet-50, ImageNet val top-1(표 2) | [@Caron2021] |
| DINO linear 77.0%, k-NN 74.5% | ViT-S/16, ImageNet val top-1(표 2) | [@Caron2021] |
| DINO linear 80.1%, k-NN 77.4% | ViT-B/8, ImageNet val top-1 | [@Caron2021] |
| MAE linear probing 73.5%, 마지막 block만 fine-tuning 81.0% | ViT-L/16, ImageNet-1K, 800 epoch, top-1 | [@He2021b] |
| MAE fine-tuning 87.8% | ViT-H, 1600 epoch pre-training, normalized pixel target, 448 해상도로 fine-tuning, ImageNet-1K만 | [@He2021b] |
| DINOv2 linear 86.5%, k-NN 83.5% | ViT-g/14, LVD-142M, 고정한 feature, 224×224, ImageNet-1K val | [@Oquab2024] |
| DINOv2 linear 81.1%, k-NN 79.0% | ViT-S/14(ViT-g에서 distillation), 같은 평가 | [@Oquab2024] |

encoder 크기·epoch·평가 규칙이 행마다 달라 위아래 행의 수치를 그대로 비교하지 않는다. MoCo의 60.6%는 SimCLR 논문의 표에도 같은 값으로 실렸고, 같은 표에서 ResNet-50(1×) SimCLR은 69.3%다 [@Chen2020]. DINO의 k-NN이 linear에 거의 맞먹는 성질은 ViT와 DINO를 함께 쓸 때만 나타났다 [@Caron2021]. DINO의 k-NN은 고정한 feature에서 가장 가까운 $k$개가 label에 투표하는 weighted nearest neighbor classifier이고, $k = 20$이 대부분의 run에서 가장 좋았다 [@Caron2021]. 공식 k-NN 평가는 feature를 ℓ2 normalize해 cosine similarity로 이웃을 고르고, 이웃의 표를 $\exp(\text{similarity}/\tau)$로 가중하며 $\tau$의 기본값은 0.07이다 [@Meta2026c]. 이 스크립트는 기본으로 teacher의 weight를 읽어 잰다 [@Meta2026c]. DINOv2는 linear evaluation에서, 논문이 비교한 당시 최고 결과인 ImageNet-22k로 학습한 iBOT ViT-L/16보다 4.2% 높았다 [@Oquab2024].

linear probe와 fine-tuning은 다른 것을 잰다. MAE 논문은 두 결과가 대체로 상관이 없다고 보고한다 [@He2021b]. MAE 논문은 ViT-L 결과가 있는 contrastive 방법인 MoCo v3와도 비교한다 [@He2021b]. partial fine-tuning은 마지막 몇 layer만 fine-tuning하고 나머지는 고정하는 평가이고, 위 표의 「마지막 block만 fine-tuning」이 그 한 경우다 [@He2021b]. MoCo v3는 MAE보다 linear probing accuracy가 높지만 partial fine-tuning 결과는 모두 MAE보다 낮았고, 저자들은 MAE 표현이 덜 linearly separable([3.9장 §3](../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering))하지만 더 강한 nonlinear feature라고 읽는다 [@He2021b]. MAE의 linear probing은 end-to-end fine-tuning과 아주 다른 설정이 필요했고, regularization(규제)은 대체로 해로워 mixup·CutMix·color jittering 같은 흔한 regularization을 끄고 weight decay를 0으로 두었다 [@He2021b].

### 7.3 PyTorch로 보인 범위와 출처로만 다룬 범위

| 주제 | PyTorch로 보였다 | 출처로만 다뤘다 |
|---|---|---|
| collapse | positive만 쓰는 loss의 최솟값과 InfoNCE의 값(§2.1), MNIST 학습 뒤 projector 출력의 standard deviation(§6) | dimensional collapse, BYOL·SimSiam의 stop-gradient 실험 |
| contrastive learning | InfoNCE의 `cross_entropy` 꼴과 반복문 꼴의 일치(§3.2), MNIST SimCLR 학습과 probe(§6) | temperature 표, batch 크기의 효과, Global BN, MoCo의 queue |
| MAE | masking의 내림과 unshuffle(§4.4), 작은 MAE 학습과 무작위 ViT 비교(§6) | 75%를 고른 근거, decoder depth(깊이), mask token 실험, normalize한 pixel target, 큰 모델의 결과 |
| DINO | centering과 sharpening을 한 batch에 걸기(§5.3), EMA teacher 갱신(구조와의 연결), centering을 뺀 학습(§6) | multi-crop, temperature warmup, $\lambda$ schedule, k-NN이 linear에 맞먹는 성질 |
| DINOv2 | 없다 | objective function 둘, Sinkhorn-Knopp, KoLeo, LVD-142M, distillation, 결과 |

이 장의 실험은 28×28 흑백 숫자에서 작은 encoder를 1,000~2,000 step 학습한 것이다. 큰 데이터와 큰 모델에서 어느 방법이 앞서는지는 위 표의 출처로만 안다.

## 구조와의 연결

학습 방법을 다루는 장은 이 절에서 세 물음에 답한다. 어떤 구조의 성질 때문에 그 방법이 가능한가, 그 방법이 왜 필요한가, 학습이 어느 weight를 바꾸고 무엇을 그대로 두나.

**어떤 성질 때문에 가능한가.** 첫째, encoder는 view가 어떻게 바뀌든 이미지 하나를 같은 길이의 vector 하나로 만든다. CNN은 [5.2장 §2.3](../part05-architectures/05-02-vgg-resnet.md#23-11-convolution과-global-average-pooling)의 global average pooling이 `(B, C, H, W)`를 `(B, C)`로 줄이고, ViT는 class token 자리의 출력([6.3장 §1.1](../part06-computer-vision/06-03-vit-swin.md#11-patch-embedding에-더하는-부품-셋))이나, 이 장의 MAE처럼 patch token의 평균(§4.5)이 그 vector가 된다. 그래서 두 view를 cosine similarity(SimCLR)나 $K$차원 softmax distribution(DINO)으로 바로 비교할 수 있고, 해상도가 다른 view끼리도 비교할 수 있다. DINO의 multi-crop이 224² global view와 96² local view를 함께 쓰는 것이 그 예다(§5.4). ViT는 길이가 다른 token 열을 받지만, 학습한 position embedding은 새 해상도의 격자에 맞춰 interpolation(보간)해야 한다([6.3장 §3.6](../part06-computer-vision/06-03-vit-swin.md#36-position-embedding을-새-해상도에-맞추기)). DINO도 multi-crop에서 bicubic interpolation으로 position embedding을 crop 크기에 맞춘다 [@Caron2021]. 이 장의 두 view는 모두 28×28이다. 둘째, ViT는 이미지를 patch token의 열로 다루고([5.4장 §3](../part05-architectures/05-04-embeddings-tokens.md#3-이미지-조각을-vector로)), 위치는 position embedding으로 token에 들어간다. Transformer block의 부품은 위치 번호를 쓰지 않으므로([5.6장 §5.1](../part05-architectures/05-06-transformer.md#51-순서를-모르는-block)), position embedding을 49개 token에 먼저 더한 뒤 보이는 patch 12개만 encoder에 넣을 수 있다. kernel 안의 상대 위치마다 weight가 다른 convolution은 regular grid에 기대므로 이렇게 하기가 쉽지 않다(§4.2). decoder는 mask token에 그 자리의 position embedding을 더해 빈자리를 알아본다(§4.2). 셋째, DINO의 student와 teacher는 같은 구조라 parameter마다 shape가 같다. 그래서 $\theta_t \leftarrow \lambda\theta_t + (1 - \lambda)\theta_s$를 원소마다 계산할 수 있다. 넷째, DINO의 teacher 출력은 softmax 앞의 $K$차원 vector라, 차원마다 center $\mathbf{c}$를 빼는 centering과 temperature $\tau_t$를 낮추는 sharpening을 softmax 앞에 바로 걸어 distribution의 모양을 정할 수 있다(§5.1, §5.3).

**왜 필요한가: 앞 단계만으로 무엇이 모자라나.** [8.1장 §1.2](08-01-pretraining-representation.md#12-세-가지-신호)의 supervised pre-training은 사람이 붙인 label에 묶인다. [8.2장](08-02-language-pretraining.md)의 두 objective function은 label 없이 되지만, 출력 layer가 vocabulary 크기 $V$의 logit을 내고([5.4장 §6.1](../part05-architectures/05-04-embeddings-tokens.md#61-출력-layer의-행도-token마다-vector다)) 정답이 데이터에 고정된 token 하나라는 데 기댄다. 이미지에는 그런 이산 정답이 없다. MAE는 가린 곳을 맞힌다는 점에서 [8.2장 §3](08-02-language-pretraining.md#3-masked-language-modeling)과 같지만, 이미지는 공간 중복이 커서 높은 비율로 가려야 task가 되고(§4.1), 정답이 연속인 pixel이라 $V$개의 logit 대신 patch 하나의 pixel 수만큼 값을 내는 linear projection과 가린 patch의 MSE를 쓴다(§4.3). 다른 view의 출력을 정답으로 삼으면 정답도 같은 network(SimCLR은 같은 weight, DINO는 그 EMA)가 내므로, weight를 바꾸면 정답까지 함께 바뀐다. 두 view의 출력을 같게만 하는 loss라면 §2.1처럼 모든 입력에 같은 출력을 내는 것도 최솟값이 된다. SimCLR은 negative를 loss에 넣어, DINO는 centering과 sharpening으로 이 해를 막는다(§2.3). 그래서 이미지의 objective는 무엇을 맞힐지와 함께 collapse를 막는 수단을 정해야 한다. 이 장의 MNIST 실험에서 positive만 맞힌 (다)의 projector 출력은 다섯 seed 모두 standard deviation 0.0002~0.0005로 한 점에 모였고, negative를 둔 (나)는 0.1190~0.1210이었다(§6.2). label 쪽의 모자람은 이 데이터에서는 작았다. label 10개/class로 같은 CNN을 무작위 초기값에서 학습한 (아)도 평균 0.860에 이르렀다. label 없는 60,000장으로 먼저 배운 (나)의 linear probe가 (아)보다 높은 seed는 다섯 가운데 셋이었고, H1은 성립하지 않았다(§6.2). 다섯 seed 모두에서 (나)가 높았던 것은 가설에 없던 관찰인 label 100개/class의 차이(0.008~0.036)다(§6.3).

**바꾸는 weight와 그대로 두는 weight.** 아래 그림과 표가 세 방법의 부품을 정리한다.

![세 방법의 computational graph](../figures/08-03-ssl-graphs.svg)

그림: 세 방법이 무엇을 비교하고 어느 부품을 어떻게 바꾸는지 그린 computational graph다. 파란 칸은 gradient로 바뀌고 초록 칸의 parameter는 EMA로만 바뀌며, 주황 점선 테두리는 옮길 때 버리는 부품이다. SimCLR의 위아래 encoder·projector는 같은 weight이고, DINO의 teacher 쪽에는 stop-gradient(sg)가 있다. DINO의 두 encoder는 옮길 때 하나만 남기고, 이 장은 student를 쟀다.

| 부품 | pre-training에서 | 옮길 때 |
|---|---|---|
| encoder(SimCLR, MAE, DINO의 student) | gradient로 바뀐다 | 남긴다. linear probe에서는 고정한다 |
| projector(SimCLR) | gradient로 바뀐다 | 버린다 |
| decoder와 mask token(MAE) | gradient로 바뀐다 | 버린다 |
| head(DINO의 student) | gradient로 바뀐다 | 버린다 |
| teacher encoder와 head(DINO) | parameter는 gradient 없이 student의 EMA로만 바뀐다. BN의 running 통계는 teacher 자신의 forward로 바뀐다(아래 BN 행) | 이 장의 실험은 student encoder를 재고 teacher는 버린다. 공식 k-NN 평가는 기본으로 teacher weight를 읽는다(§7.2) |
| center $\mathbf{c}$(DINO) | teacher 출력의 batch 평균의 EMA로 바뀐다. parameter가 아니다 | 버린다 |
| BN의 running mean·running var(CNN encoder) | train mode의 forward마다 바뀐다([4.6장 §4.2](../part04-deep-learning/04-06-regularization-normalization.md#42-학습-모드와-eval-모드)) | encoder와 함께 남긴다. linear probe에서는 eval mode로 두어 running 통계도 고정한다([6.4장 §3.3](../part06-computer-vision/06-04-backbone-neck-head.md#33-고정한다는-것)) |
| linear probe의 linear layer | 없다 | 새로 달아 gradient로 학습한다 |

이 장의 DINO 구현은 teacher의 BN running 통계를 EMA로 옮기지 않고 teacher 자신의 forward로 갱신한다. teacher가 gradient를 받지 않고 EMA로만 바뀌는지, §5.2의 방법 가운데 `requires_grad_(False)`로 코드로 확인한다.

```python
import copy
import torch
from torch import nn

torch.manual_seed(5)
student = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
teacher = copy.deepcopy(student).requires_grad_(False)     # 같은 구조·같은 값에서 시작, gradient를 받지 않는다
opt = torch.optim.SGD(student.parameters(), lr=0.5)        # optimizer에는 student만
lam, x = 0.996, torch.randn(32, 4)
for step in range(3):
    p_t = (teacher(x) / 0.04).softmax(1)                   # teacher 분포(τ_t = 0.04): graph에 들어가지 않는다
    loss = -(p_t * (student(x) / 0.1).log_softmax(1)).sum(1).mean()   # H(P_t, P_s), τ_s = 0.1
    opt.zero_grad()
    loss.backward()
    opt.step()                                             # student: gradient로 바뀐다
    with torch.no_grad():                                  # teacher: θ_t ← λθ_t + (1 − λ)θ_s
        for pt, ps in zip(teacher.parameters(), student.parameters()):
            pt.mul_(lam).add_(ps, alpha=1 - lam)
    gap = max((pt - ps).abs().max().item() for pt, ps in zip(teacher.parameters(), student.parameters()))
    print(step, f"loss {loss.item():.4f}", p_t.requires_grad, all(p.grad is None for p in teacher.parameters()), f"{gap:.4f}")
```

```text
0 loss 0.0437 False True 0.0435
1 loss 0.0332 False True 0.0521
2 loss 0.0338 False True 0.1102
```

세 step 모두 teacher distribution은 gradient를 요구하지 않았고(`False`), teacher parameter에는 gradient가 하나도 쌓이지 않았다(`True`). 마지막 칸은 teacher와 student parameter의 최대 차이다. 처음에는 같은 값이었지만, student가 gradient로 움직인 만큼 teacher는 $1 - \lambda = 0.004$의 비율로만 따라가므로 차이가 벌어진다. teacher가 student를 늦게, 평균 내며 따라가는 것이 §5.2의 EMA teacher다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| self-supervised DINO와 detector DINO | 이 장의 DINO는 label 없이 teacher distribution을 맞히는 self-supervised pre-training 방법이다. [6.10장 §6.2](../part06-computer-vision/06-10-detection-detr.md#62-deformable-detr)에서 이름만 든 DINO는 DETR 계열 object detector다. 이름만 같고 하는 일이 다르다 |
| contrastive learning과 CLIP | 이 장의 contrastive learning은 같은 이미지의 두 view를 positive로 둔다. CLIP은 이미지와 그 이미지에 붙은 글을 positive pair로 둔다([3.3장 §4.2](../part03-ml-basics/03-03-learning-signals.md#42-세-가지-예)). 두 modality(모달리티)를 잇는 쪽은 11.1장에서 본다 |
| MAE와 autoencoder | MAE는 [1.5장 §4.2](../part01-big-picture/01-05-landmark-models.md#42-stable-diffusion-v1-압축한-공간에서-noise를-제거한다)에서 본 autoencoder(오토인코더)의 한 형태지만, encoder가 보이는 patch만 보고 loss를 가린 patch에만 건다. MAE 논문은 자신을 denoising autoencoding의 한 형태로 두면서 고전 denoising autoencoder와 여러모로 다르다고 쓴다 [@He2021b] |
| MAE와 mean absolute error | 같은 약어다. 이 장의 MAE는 masked autoencoder이고, mean absolute error는 [4.4장 §2.1](../part04-deep-learning/04-04-loss-functions.md#21-mse와-mae)의 regression(회귀) loss다 |
| self-distillation과 distillation | distillation은 이미 학습한 teacher의 출력을 student가 따라 한다(9.6장). DINO의 self-distillation은 teacher가 student와 같은 구조이고 미리 학습되지 않았으며, student의 EMA로 학습 중에 만들어진다 |
| BN과 DINO의 centering | BN은 network 안의 layer로, batch의 평균과 variance로 feature를 normalize하고 학습하는 $\gamma$·$\beta$로 크기를 다시 정한다([4.6장 §4](../part04-deep-learning/04-06-regularization-normalization.md#4-batch-normalization)). DINO의 centering은 teacher 출력에서만 batch 평균의 EMA를 빼고, variance로 나누지 않으며 학습하는 parameter가 없다 |
| collapse와 overfitting | collapse는 학습 데이터에서도 출력이 입력을 구별하지 않는 상태이고, loss가 최솟값이어도 생긴다. overfitting(과적합)은 학습 데이터에는 잘 맞지만 새 데이터에서 성능이 떨어지는 것이다 |
| projector 출력과 encoder feature | collapse 지표는 loss가 걸리는 projector·head 출력에서 잰다. 그 앞의 CNN encoder feature는 collapse하지 않아도 ℓ2 normalize한 vector가 한 방향 근처에 모여 이 지표가 작게 나오므로(§2.2의 주의), probe로 따로 잰다(§6) |
| linear probe accuracy와 fine-tuning accuracy | linear probe는 고정한 표현에서 선형으로 읽히는 정도다. MAE 논문은 두 결과가 대체로 상관이 없다고 보고한다(§7.2) |
| 명목 mask 비율과 실제 비율 | 75%는 논문과 공식 코드의 설정값이다. 남길 수를 내림하므로 49 patch에서는 12개를 남겨 실제로 37/49 ≈ 75.5%를 가린다(§4.4) |

## 정리

- 이미지의 self-supervised pre-training은 정답을 만드는 방식에서 갈린다. 같은 이미지의 두 view를 맞히거나(contrastive learning), 가린 patch를 되살리거나(MAE), 같은 구조의 teacher distribution을 맞힌다(DINO). augmentation이 두 view 사이에서 무엇을 같다고 볼지 정한다.
- 두 view를 같게만 하는 loss는 상수 출력에서도 최솟값 $-1$이다. collapse는 loss로는 보이지 않으므로 ℓ2 normalize한 출력의 standard deviation 같은 지표로 직접 잰다. MNIST에서 positive만 맞힌 projector 출력은 0.0002~0.0005로 한 점에 모였다.
- SimCLR은 batch 안 다른 이미지의 view $2(N-1)$개를 negative로 두는 InfoNCE를 쓴다. InfoNCE는 positive를 고르는 $(2N-1)$-way cross-entropy이고, 상수 출력에는 $\log(2N-1)$을 준다. 학습 뒤에는 projector를 버리고 그 앞의 feature를 쓴다.
- MAE는 patch의 75%를 가리고 encoder에는 보이는 patch만 넣으며, 가벼운 decoder가 mask token과 position embedding으로 빈자리를 채워 가린 patch의 pixel MSE를 줄인다. 공식 코드는 남길 수를 내림하므로 49 patch에서는 12개를 남기고 실제로 37/49 ≈ 75.5%를 가린다.
- DINO는 student가 EMA teacher의 distribution을 cross-entropy로 맞힌다. teacher에는 stop-gradient가 걸린다. centering은 한 차원의 지배를, sharpening은 uniform distribution으로의 collapse를 막고, 하나를 빼면 다른 쪽 collapse가 생긴다. MNIST에서 centering을 빼면 head 출력의 standard deviation이 0.0073~0.0140으로 DINO의 0.0392~0.0436보다 훨씬 작았다.
- MNIST에서 SimCLR·DINO 표현은 무작위 CNN보다 적은 label로 잘 읽혔지만, augmentation을 건 처음부터의 supervised 학습도 label 10개/class에서 평균 0.860이었다. 큰 데이터의 결과는 모델·epoch·평가 규칙과 함께 출처로 읽는다.
- encoder가 이미지 하나를 고정 길이 vector로 만들고, ViT의 Transformer block이 위치 번호를 쓰지 않고 위치를 token에 더한 position embedding으로만 받아 보이는 patch만 받을 수 있으며, student와 teacher가 같은 구조라는 성질이 세 방법을 가능하게 한다. 학습은 encoder와 덧붙인 부품을 gradient로 바꾸고, 옮길 때는 encoder만 남긴다.

## 확인 문제

1. SimCLR을 이미지 256장의 batch로 학습한다. view 하나에 대해 InfoNCE 분모의 항은 몇 개이고 그 가운데 negative는 몇 개인가?
2. 두 view의 출력에 $-\cos(\mathbf{z}_1, \mathbf{z}_2)$만 거는 loss를 최소로 만드는 출력은 무엇인가? 같은 출력에 InfoNCE는 어떤 값을 주나?
3. 28×28 이미지를 4×4 patch로 나누고 공식 MAE 코드의 방식으로 75%를 가린다. encoder가 처리하는 patch는 몇 개이고 실제로 가리는 비율은 얼마인가?
4. DINO의 teacher parameter는 어떻게 바뀌나? 무엇이 teacher에 gradient가 흐르지 않게 하나?
5. DINO에서 centering을 빼면 무엇이 무너지나? 이 장의 실험에서는 어떻게 나타났나?

<details>
<summary>답</summary>

1. 이미지 $N = 256$장에서 view $2N = 512$개가 나온다. view 하나의 분모에는 자기 자신을 뺀 $2N - 1 = 511$개 항이 있고, 그 가운데 하나가 positive, 나머지 $2(N - 1) = 510$개가 negative다.
2. 모든 이미지에서 두 view의 출력 방향이 같으면 최솟값 $-1$이다. 모든 이미지에 같은 상수 vector를 내는 출력도 여기에 든다. 그 출력에 InfoNCE는 $\log(2N - 1)$을 준다. 모든 view가 같은 점이라 positive와 negative가 구별되지 않기 때문이다. §2.1의 $N = 8$에서는 $\log 15 = 2.7081$이었다.
3. patch는 $7 \times 7 = 49$개다. 남길 수는 `int(49 * 0.25)` $= \lfloor 12.25 \rfloor = 12$개이므로 encoder는 12개를 처리한다. 가리는 수는 37개이고 비율은

    $$\frac{37}{49} \approx 0.755$$

    이다. 명목 75%보다 조금 많이 가린다.
4. 매 step student가 gradient로 바뀐 뒤 $\theta_t \leftarrow \lambda\theta_t + (1 - \lambda)\theta_s$로 바뀐다. 논문은 $\lambda$를 0.996에서 1까지 cosine schedule로 올린다. teacher에는 stop-gradient가 걸려 있다. 구현에서는 teacher의 forward를 `torch.no_grad` 안에서 하거나, 출력을 `detach`하거나, teacher parameter에 `requires_grad_(False)`를 걸고, optimizer에도 student parameter만 넣는다. 그래서 loss가 teacher의 parameter를 바꾸지 못하고, teacher는 student의 느린 평균으로만 움직인다.
5. 한 차원이 모든 입력에서 지배하는 collapse가 생긴다. sharpening만 남으면 teacher distribution이 그 차원에 몰려 entropy가 0으로 가고, student가 그것을 그대로 따라가면 cross-entropy가 0 쪽으로 내려간다. DINO 논문에서 centering을 빼면 teacher target의 entropy가 0으로, KL이 0으로 수렴했다. 이 장의 (마)에서는 head 출력의 standard deviation이 0.0073~0.0140으로 (라)의 0.0392~0.0436보다 훨씬 작았고, 마지막 step의 loss는 0.0028~0.3191로 (라)의 0.9601~1.3558보다 낮았다. 다만 1,000 step 안에 다섯 seed 모두가 0.01 아래로 무너지지는 않았다.

</details>

## 더 읽을거리

- [@Balestriero2023] self-supervised learning의 방법들을 계열별로 정리한 개관. 이 장의 세 방식을 더 넓은 지도에 놓아 볼 수 있다.
- [@Chen2020] §3~§5. augmentation 조합, projection head, temperature, batch 크기를 하나씩 바꾼 ablation(제거 실험).
- [@He2021b] §3·§4. masking 비율, decoder depth, mask token, reconstruction target의 ablation과 linear probing·fine-tuning의 차이.
- [@Caron2021] §3·§5.3. EMA teacher, centering과 sharpening, collapse의 두 형태를 entropy와 KL로 본 분석.
- [@Oquab2024] §3·§4. data cleaning(데이터 정제) pipeline과 image-level·patch-level objective function의 결합.
- [@Grill2020], [@Chen2020b]. negative 없이 collapse를 피하는 BYOL과 SimSiam, stop-gradient의 역할.
- [@Jing2022], [@Wang2020]. dimensional collapse, 그리고 alignment·uniformity로 본 contrastive loss.
- [@He2020]. queue와 momentum encoder로 negative를 batch에서 떼어 낸 MoCo.
