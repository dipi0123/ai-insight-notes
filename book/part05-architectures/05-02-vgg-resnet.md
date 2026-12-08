# 5.2 대표 CNN: VGG에서 ResNet까지

> **수준** L3 · **선수** [4.6 regularization과 normalization](../part04-deep-learning/04-06-regularization-normalization.md), [4.7 학습 안정성과 문제 진단](../part04-deep-learning/04-07-training-stability.md), [5.1 convolutional neural network(CNN)](05-01-cnn.md) · **이 장의 질문** 층을 깊게 쌓을수록 생기는 문제는? 잔차 연결(residual connection)은 그것을 어떻게 푸나? 가벼운 CNN은 어떤 block으로 parameter와 계산을 줄이나?

## 한눈에

- VGG는 3×3 convolution(합성곱)만 쌓고, max pooling(최대 풀링)으로 가로세로를 반으로 줄일 때마다 channel(채널)을 두 배로 늘린다(512에서 멈춘다). 3×3 두 층은 5×5 한 층과 receptive field(수용 영역)가 같은데 weight(가중치)는 입력·출력 channel이 $C$일 때 $18C^2$ 대 $25C^2$로 적다. VGG-16의 parameter(파라미터) 138,357,544개 가운데 89.4%가 끝의 fully connected layer(완전 연결 층) 셋에 있다.
- 깊게 쌓으면 training error(학습 오차)까지 높아지는 degradation problem이 있다. He 등은 이것이 overfitting(과적합) 때문이 아니라고 보고했다. MNIST 10,000장으로 2 epoch 학습한 작은 실험에서도, block을 그냥 쌓은 20층 network(plain-20)의 마지막 epoch 평균 training loss(학습 손실)가 0.6768 ± 0.0724로 8층(plain-8)의 0.3515 ± 0.0350보다 다섯 seed(시드) 모두 높았다.
- residual connection(잔차 연결)은 layer(층) 몇 개의 출력 $\mathcal{F}(\mathbf{x})$에 입력 $\mathbf{x}$를 더한다. 덧셈 뒤에 activation function(활성화 함수)이 없으면 block의 Jacobian(야코비 행렬)은 $\mathbf{I} + \partial\mathcal{F}/\partial\mathbf{x}$이고, 여러 block을 지나도 gradient(기울기)가 weight layer를 거치지 않고 바로 전해지는 항이 남는다. 같은 실험에서 plain-20에 덧셈만 더한 residual-20은 0.2744 ± 0.0290으로 다섯 seed 모두 plain-20보다 낮았다.
- ResNet은 같은 해상도에서 이어지는 block 묶음인 stage마다 이 block을 쌓고 끝을 global average pooling(전역 평균 풀링)과 fully connected layer 하나로 마친다. ResNet-50은 1×1, 3×3, 1×1의 bottleneck block을 쓴다.
- 가벼운 convolutional neural network(CNN, 합성곱 신경망)는 보통 convolution을 입력 channel마다 따로 거는 depthwise convolution과 1×1 pointwise convolution으로 나눈다. channel 64, 3×3에서 weight가 36,864개에서 4,672개로 7.89분의 1이 된다.

## 1. 더 깊게: ImageNet 대회의 CNN

[1.5장 §2.1](../part01-big-picture/01-05-landmark-models.md#21-resnet-아주-깊은-cnn을-학습할-수-있게)에서 ResNet이 ImageNet의 1000개 class(클래스)로 학습한 image classification(이미지 분류) 모델이라는 것을 보았다. 이 장은 ImageNet으로 겨룬 대회인 ImageNet Large Scale Visual Recognition Challenge(ILSVRC, [3.3장 §2.2](../part03-ml-basics/03-03-learning-signals.md#22-대표-dataset-imagenet))에서 CNN이 어떻게 깊어졌는지에서 출발한다. ILSVRC classification(분류) task(과제)의 데이터는 해마다 같은 규모로, object category 1000개와 학습 이미지 약 120만 장이었다 [@Russakovsky2015]. 대회가 시작된 2010년부터 2014년까지 image classification의 오류는 28.2%에서 6.7%로 4.2배 줄었다 [@Russakovsky2015]. dataset(데이터셋)이 바뀌지 않은 2012년 이후만 보아도 16.4%에서 6.7%로 2.4배 줄었다 [@Russakovsky2015]. 두 값은 대회가 제공한 학습 데이터만 쓴 팀을 기준으로 한 top-5 error다. top-5 error는 [3.6장 §6.2](../part03-ml-basics/03-06-evaluation-design.md#62-top-k-accuracy)에서 보았다.

그 사이에 나온 세 network의 depth(깊이)를 본다.

| 모델 | 대회 | 학습되는 layer 수 | 이 장에서 보는 것 |
|---|---|---|---|
| Krizhevsky 등 | ILSVRC-2012 | 8(convolutional 5, fully connected 3) | depth가 결과에 중요하다는 관찰 |
| VGG(Simonyan·Zisserman) | ILSVRC-2014 | 11~19(weight layer) | 3×3만 쌓는 설계 규칙(§2) |
| ResNet(He 등) | ILSVRC 2015 | 18~152 | residual connection(§4·§5) |

Krizhevsky 등의 network는 parameter 6천만 개, neuron(뉴런) 65만 개이고 convolutional layer(합성곱 층) 5개와 fully connected layer 3개로 이뤄진다 [@Krizhevsky2012]. 이 모델의 변형이 ILSVRC-2012의 test set(테스트 세트)에서 top-5 error 15.3%로 우승했고, 2위는 26.2%였다 [@Krizhevsky2012]. 15.3%는 CNN 7개의 예측을 평균한 값이고, 그중 2개는 ImageNet Fall 2011 전체로 먼저 학습했다 [@Krizhevsky2012]. 저자들은 가운데 convolutional layer 하나를 빼면 top-1 성능이 약 2% 떨어져, depth가 결과에 중요하다고 보았다 [@Krizhevsky2012].

Simonyan·Zisserman은 3×3 convolution만 쓰는 구조에서 depth를 16~19 weight layer로 늘려 이전 구성보다 크게 나아졌다고 보고했다 [@Simonyan2015]. 이 결과로 ImageNet Challenge 2014에서 물체의 위치까지 맞히는 localization task 1위, classification 2위를 했다 [@Simonyan2015]. classification에서는 모델 7개의 ensemble(앙상블)로 test set의 error 7.3%를 얻었고, 대회 제출 뒤 모델 2개로 6.8%까지 낮췄다 [@Simonyan2015]. 그해 우승은 6.7%의 GoogLeNet이었다 [@Simonyan2015]. VGG는 이 논문을 낸 팀의 이름이다.

He 등은 depth가 다른 모델 6개의 ensemble로 ImageNet test set의 top-5 error 3.57%를 얻어 ILSVRC 2015 classification에서 1위를 했다 [@He2016]. 152층 ResNet 하나의 top-5 validation error는 4.49%다 [@He2016].

> **주의** 위의 error rate(오류율)는 조건이 서로 달라 한 줄로 세워 비교하지 않는다. ensemble인지 모델 하나인지, test set인지 validation set(검증 세트)인지, 대회가 준 데이터만 썼는지가 다르다. 해마다 같은 조건으로 모은 추세는 Russakovsky 등의 28.2%에서 6.7%로의 감소다. 이 장이 세 network에서 가져가는 것은 error rate가 아니라 구조다.

## 2. VGG의 설계 규칙

### 2.1 3×3만 쌓는다

Simonyan·Zisserman은 3×3을 좌우·위아래·가운데라는 개념을 잡을 수 있는 가장 작은 크기라서 골랐다 [@Simonyan2015]. convolution stride는 1로 고정하고, 3×3 layer의 padding(패딩)을 1로 두어 convolution 뒤에도 공간 해상도가 그대로다 [@Simonyan2015]. [5.1장 §4.3](05-01-cnn.md#43-출력-크기-식)의 출력 크기 식으로 $\lfloor (H + 2 - 3)/1 \rfloor + 1 = H$다. 해상도를 줄이는 일은 max pooling layer 5개가 맡고, 2×2 창에 stride 2로 한다 [@Simonyan2015]. 모든 hidden layer(은닉층)에 rectified linear unit(ReLU)을 쓴다 [@Simonyan2015].

왜 큰 kernel(커널) 하나 대신 3×3을 여러 층 쌓나. 사이에 pooling이 없는 3×3 conv layer 두 개의 effective receptive field는 5×5, 세 개는 7×7이다 [@Simonyan2015]. 여기서 effective는 쌓은 층 전체가 입력에서 보는 영역이라는 뜻으로, [5.1장 §5](05-01-cnn.md#5-receptive-field)의 receptive field와 같다. [5.1장 §5](05-01-cnn.md#5-receptive-field)에서 Luo 등의 이름으로 본 effective receptive field(그 영역 안에서 영향이 큰 부분)와는 다른 뜻이다. [5.1장](05-01-cnn.md#5-receptive-field)의 식 $r_\ell = r_{\ell-1} + (k_\ell - 1)\prod_{i<\ell} s_i$에 stride 1을 넣으면 $1 \to 3 \to 5 \to 7$로 층마다 2씩 넓어진다.

논문은 7×7 한 층 대신 3×3 세 층을 쓸 때 얻는 것을 두 가지로 든다.

- **ReLU가 하나가 아니라 셋 들어간다.** 저자들은 이렇게 하면 decision function(결정 함수)이 class를 더 잘 가르게 된다고 쓴다 [@Simonyan2015]. decision function은 입력을 받아 어느 class인지 정하는 함수로, 여기서는 network 전체가 나타내는 함수다.
- **weight가 적다.** 입력·출력 channel이 모두 $C$일 때 3×3 세 층은 weight가 $3 \cdot 3^2 C^2 = 27C^2$개, 7×7 한 층은 $7^2 C^2 = 49C^2$개로 81% 더 많다 [@Simonyan2015]. 저자들은 이것을 7×7 filter가 (사이에 non-linearity를 넣은) 3×3 filter들로 분해되도록 강제하는 regularization(규제)으로 볼 수 있다고 쓴다 [@Simonyan2015].

같은 셈을 3×3 두 층과 5×5 한 층에 하면 다음과 같다. 이 비교는 논문이 아니라 이 책의 계산이다. bias(편향)를 빼고 channel이 $C$로 같으면 weight는 $2 \cdot 9C^2 = 18C^2$ 대 $25C^2$이다. $C = 64$면 73,728개 대 102,400개다. 같은 receptive field를 weight는 더 적게 쓰고 activation function은 하나 더 넣어 얻는 셈이다. 논문의 실험도 같은 쪽을 가리킨다. 3×3 두 층의 쌍을 5×5 한 층으로 바꾼 얕은 network는 top-1 error가 원래보다 7% 높았다 [@Simonyan2015]. 이 비교는 ILSVRC-2012 validation set에서 했고, 이미지 가운데에서 잘라 낸 조각 하나로 평가하는 center crop이었다.

### 2.2 stage: 반으로 줄이고 두 배로 늘린다

conv layer의 channel 수는 첫 layer 64에서 시작해 max pooling을 지날 때마다 2배가 되어 512에서 멈춘다 [@Simonyan2015]. convolution 묶음 뒤에는 fully connected layer 3개가 오며, 앞의 둘은 출력이 4096개, 셋째는 class 수인 1000개이고 끝은 softmax(소프트맥스)다 [@Simonyan2015]. 이 장은 같은 해상도에서 이어지는 layer 묶음을 stage라 부른다. VGG에서는 pooling과 pooling 사이가 한 stage다.

구성 A~E는 depth만 다르며 A는 weight layer 11개(conv 8 + FC 3), E는 19개(conv 16 + FC 3)다 [@Simonyan2015]. 논문 부록은 구성 D(weight layer 16개)와 E(19개)를 Net-D(16 layers)·Net-E(19 layers)로 적는다 [@Simonyan2015]. 이 장은 D와 E를 VGG-16과 VGG-19라 부른다. He 등도 VGG-16/19라는 이름을 쓴다 [@He2016]. 논문의 표는 구성별 parameter 수를 A 133M, B 133M, C 134M, D 138M, E 144M(백만 단위)으로 적는다 [@Simonyan2015]. 이 값은 224×224 RGB 입력과 1000 class에서의 값이다. 구성 D의 layer를 목록으로 만들어 차례로 통과시키며 stage마다의 shape와 parameter 수를 센다. weight 값은 필요 없으므로 shape만 갖는 meta device(장치)에 만든다.

```python
import torch
from torch import nn

cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]  # 구성 D
with torch.device("meta"):                               # weight 값을 만들지 않고 shape만 둔다
    layers, c = [], 3
    for v in cfg:
        layers += [nn.MaxPool2d(2)] if v == "M" else [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
        c = c if v == "M" else v
    fc = [nn.Linear(512 * 7 * 7, 4096), nn.Linear(4096, 4096), nn.Linear(4096, 1000)]
    x, shapes = torch.zeros(1, 3, 224, 224), []
    for m in layers:
        x = m(x)
        shapes += [tuple(x.shape[1:])] if isinstance(m, nn.MaxPool2d) else []   # pooling 뒤 (C, H, W)
print(shapes)
n = lambda ms: sum(p.numel() for m in ms for p in m.parameters())
total = n(layers) + n(fc)
print(f"conv {n(layers):,} fc {n(fc):,} 전체 {total:,}")
print(f"fc 몫 {n(fc) / total:.3f}, 첫 fc 몫 {n(fc[:1]) / total:.3f}")
```

```text
[(64, 112, 112), (128, 56, 56), (256, 28, 28), (512, 14, 14), (512, 7, 7)]
conv 14,714,688 fc 123,642,856 전체 138,357,544
fc 몫 0.894, 첫 fc 몫 0.743
```

![VGG-16의 stage마다 shape: (3, 224, 224)에서 (512, 7, 7)까지, 그리고 fully connected layer 셋](../figures/05-02-vgg-stages.svg)

그림: 파란 상자 하나가 stage 하나다. 상자 안은 그 stage의 3×3 convolution 수와 출력 channel 수이고, 오른쪽은 그 stage를 마치고 2×2 max pooling을 지난 `(C, H, W)`다. 아래 막대는 parameter 수의 몫이고, 진한 주황이 첫 fully connected layer다.

전체 138,357,544개는 논문의 D 138M과 같다. 해상도는 224에서 7까지 다섯 번 반이 되고, channel은 64에서 512까지 늘었다. 그런데 parameter는 convolution 13층에 14,714,688개, fully connected layer 3층에 123,642,856개가 있다. 89.4%가 fully connected layer에 있고, 그중 첫 layer 하나가 전체의 74.3%다. 첫 fully connected layer는 마지막 feature map $512 \times 7 \times 7 = 25{,}088$개 숫자를 모두 4096개 neuron에 이으므로 weight와 bias가 102,764,544개다. [5.1장 §4.4](05-01-cnn.md#44-곱셈-수)에서 convolution의 parameter 수에는 $H$와 $W$가 없다고 했다. 반대로 feature map을 펴서 받는 fully connected layer는 $H \times W$에 비례해 커진다.

계산은 반대다. [코드 폴더](../code/part05/05-02-vgg-resnet/README.md)의 `count_params.py`로 224×224 한 장의 곱셈 수를 세면 convolution이 15,346,630,656번, fully connected layer가 123,633,664번이다. parameter는 fully connected layer에, 곱셈은 convolution에 몰려 있다. He 등은 VGG-16을 15.3 billion FLOPs로 적는다 [@He2016]. He 등이 쓰는 FLOPs는 곱셈과 덧셈 한 쌍(multiply-add)의 수라서 이 장의 곱셈 수와 같은 것을 센다. 계산량의 이름과 세는 관례는 14.1장에서 본다.

depth가 깊은 구성을 학습시키는 데는 손이 갔다. 저자들은 깊은 network에서 gradient가 불안정해 나쁜 초기화가 학습을 멈출 수 있다고 보고, 얕은 구성 A를 먼저 학습해 깊은 구성의 일부 layer를 초기화했다 [@Simonyan2015]. 논문을 제출한 뒤에는 Glorot·Bengio의 random 초기화를 쓰면 이런 사전 학습 없이도 초기화할 수 있음을 알았다 [@Simonyan2015]. 그 초기화는 [4.7장 §4.2](../part04-deep-learning/04-07-training-stability.md#42-variance를-유지하는-조건-xavier와-he)의 Xavier initialization이다. 결과는 depth가 A(11층)에서 E(19층)로 늘수록 classification error가 줄었고 19층에서 더 줄지 않았다 [@Simonyan2015]. 19층에서 멈춘 이 흐름이 §3의 질문으로 이어진다.

### 2.3 1×1 convolution과 global average pooling

**1×1 convolution.** kernel이 1×1이면 창이 한 위치만 본다. 그 위치의 입력 channel $C_{\text{in}}$개를 weight와 곱해 더하는 일을 출력 channel마다 하므로, 위치마다 같은 linear layer를 거는 것과 같다. Simonyan·Zisserman은 1×1 convolution filter를 입력 channel의 linear transformation(뒤에 non-linearity가 붙는다)으로 볼 수 있다고 쓴다 [@Simonyan2015]. 그들의 구성 C는 1×1 conv layer를 넣어 receptive field를 바꾸지 않고 decision function의 non-linearity를 늘렸다 [@Simonyan2015]. Lin 등의 Network In Network(NIN)는 channel 사이를 섞는 parametric pooling layer가 1×1 convolution kernel을 쓴 convolution layer와 같다고 쓴다 [@Lin2013]. parameter 수는 [5.1장 §3](05-01-cnn.md#3-channel과-feature-map)의 식에 $k = 1$을 넣은 $C_{\text{out}} C_{\text{in}} + C_{\text{out}}$이다.

**global average pooling.** Lin 등은 CNN 끝의 fully connected layer가 overfitting되기 쉬워 dropout(드롭아웃)에 크게 기댄다고 쓴다 [@Lin2013]. 그 대신 내놓은 global average pooling은 마지막 layer에서 class마다 feature map 하나를 만들고 각 feature map의 평균을 내어, 그 vector(벡터)를 바로 softmax에 넣는다 [@Lin2013]. optimize할 parameter가 없어서 이 layer에서는 overfitting이 생기지 않는다 [@Lin2013]. 저자들은 공간 정보를 합쳐 없애므로 입력의 공간 이동에 더 강하다고도 주장한다 [@Lin2013]. `nn.AdaptiveAvgPool2d`는 입력 크기와 상관없이 출력 크기를 정해 둔 $H \times W$로 맞추는 average pooling이고, 출력 feature(특징) 수는 입력 channel 수와 같다 [@PyTorch2026n]. `(B, C, H_in, W_in)`을 넣으면 `(B, C, S_0, S_1)`이 나온다 [@PyTorch2026n]. 출력 크기를 1로 두면 feature map마다의 평균, 곧 global average pooling이다.

두 layer를 직접 구현과 비교한다. 1×1 convolution은 channel 축을 마지막으로 보낸 tensor(텐서) `(B, H, W, C)`에 `F.linear`를 걸어 짜고, global average pooling은 $H$와 $W$ 축의 평균으로 짠다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
x = torch.randn(2, 512, 7, 7)                            # (B, C, H, W)
conv = nn.Conv2d(512, 1000, 1)                           # 1×1 convolution
W, b = conv.weight[:, :, 0, 0], conv.bias                # (1000, 512), (1000,)
mine = F.linear(x.permute(0, 2, 3, 1), W, b).permute(0, 3, 1, 2)   # 위치마다 같은 linear layer
print(tuple(conv.weight.shape), tuple(mine.shape), (mine - conv(x)).abs().max().item())
gap = nn.AdaptiveAvgPool2d(1)(x)                         # (2, 512, 1, 1)
print(tuple(gap.shape), (gap.flatten(1) - x.mean(dim=(2, 3))).abs().max().item())
```

```text
(1000, 512, 1, 1) (2, 1000, 7, 7) 1.0728836059570312e-06
(2, 512, 1, 1) 0.0
```

`Conv2d(512, 1000, 1)`의 weight는 `(1000, 512, 1, 1)`이다. 마지막 두 축을 떼어 낸 `(1000, 512)`를 [4.2장 §2](../part04-deep-learning/04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 `(out, in)` weight로 쓰고, `permute`로 channel 축을 마지막에 두어 $7 \times 7$ 위치마다 같은 linear layer를 걸었다. 결과는 `nn.Conv2d`와 $1.1 \times 10^{-6}$만큼 달랐다. 더하는 순서가 달라 생기는 float32 반올림 차이다. global average pooling은 `x.mean(dim=(2, 3))`과 정확히 같았다.

VGG-16의 끝을 바꿔 보면 크기 차이가 드러난다. `(512, 7, 7)`을 펴서 4096개로 보내는 첫 fully connected layer는 102,764,544개였다. global average pooling으로 `(512,)`를 만든 뒤 `Linear(512, 1000)`으로 class 점수를 내면 parameter가 513,000개로, 첫 fully connected layer의 약 200분의 1이다. ResNet은 끝을 이렇게 만든다(§5).

> **핵심** VGG는 3×3 convolution(stride 1, padding 1)만 쌓아 해상도를 지키고, 2×2 max pooling으로 해상도를 반으로 줄일 때마다 channel을 두 배로 늘린다(512에서 멈춘다). 3×3 두 층은 5×5 한 층과 receptive field가 같고 weight는 $18C^2$ 대 $25C^2$다. VGG-16의 parameter는 대부분 끝의 fully connected layer에 있다. 1×1 convolution은 위치마다 같은 linear layer이고, global average pooling은 feature map마다 평균을 내는 parameter 없는 layer다.

## 3. 깊게 쌓으면 생기는 문제

### 3.1 수렴은 하는데 training error가 높다

[4.7장 §3](../part04-deep-learning/04-07-training-stability.md#3-vanishingexploding-gradient와-꺼진-relu-unit)에서 깊은 network의 gradient가 layer마다의 곱으로 사라지는 vanishing gradient(기울기 소실)와 커지는 exploding gradient(기울기 폭주)를 보았다. 대책으로 He initialization([4.7장 §4.2](../part04-deep-learning/04-07-training-stability.md#42-variance를-유지하는-조건-xavier와-he))과 batch normalization(BN, 배치 정규화, [4.6장 §4](../part04-deep-learning/04-06-regularization-normalization.md#4-batch-normalization))을 보았다. He 등도 이 문제가 normalized initialization과 중간 normalization(정규화) layer로 대부분 해결되어, 수십 층 network도 stochastic gradient descent(SGD, 확률적 경사 하강법)로 수렴을 시작할 수 있다고 쓴다 [@He2016].

그런데 깊은 network가 수렴하기 시작하자 다른 문제가 드러났다. He 등은 depth를 늘리면 accuracy(정확도)가 더 오르지 않다가 빠르게 떨어지는 현상을 degradation problem이라 불렀다 [@He2016]. 이 현상은 overfitting 때문이 아니고, 알맞게 깊은 모델에 layer를 더 쌓으면 training error가 더 높아진다 [@He2016]. [3.5장 §2.1](../part03-ml-basics/03-05-overfitting-generalization.md#21-두-가지-실패)의 overfitting은 training error가 낮은데 test set의 error가 높은 것이었다. degradation에서는 training error부터 높다.

He 등은 training error가 높아질 까닭이 없다는 것을 해를 직접 만들어 보인다. 얕은 모델을 복사하고 더한 layer는 입력을 그대로 내보내는 identity mapping으로 두면, 깊은 모델이 얕은 모델과 같은 함수를 계산한다. 이런 해가 있으니 깊은 모델의 training error가 얕은 모델보다 높을 까닭이 없다 [@He2016]. 그런데 저자들의 실험에서는 그들이 쓴 solver, 곧 SGD 같은 optimizer(옵티마이저)가 그만큼 좋은 해를 (적당한 시간 안에) 찾지 못했다 [@He2016]. 문제는 표현할 수 있느냐가 아니라 optimization(최적화)이 그 해를 찾느냐다.

보고된 결과는 다음과 같다.

- **CIFAR-10.** 20층과 56층 plain network를 비교하면 더 깊은 network의 training error가 더 높고 그래서 test set의 error도 높다 [@He2016]. plain network는 residual connection이 없는, layer를 그냥 쌓은 network를 이 논문이 부르는 이름이다. 20·32·44·56층에서 깊은 plain network일수록 training error가 높았다 [@He2016].
- **ImageNet.** 34층 plain network는 18층 plain network의 해 공간을 포함하는데도 학습 내내 training error가 더 높았다 [@He2016]. 10-crop으로 잰 validation top-1 error는 plain-18이 27.94%, plain-34가 28.54%였다 [@He2016]. 10-crop은 He 등이 Krizhevsky 등을 따라 쓴 평가로, 이미지의 네 모서리와 가운데에서 잘라 낸 조각 다섯과 그 좌우 반전, 모두 10개 조각의 예측을 평균한다 [@He2016; @Krizhevsky2012].
- **MNIST.** He 등은 이 현상이 ImageNet과, 다른 논문이 보고한 MNIST에서와 비슷하다며 이런 optimization의 어려움이 근본적인 문제임을 시사한다고 쓴다 [@He2016]. MNIST 결과는 He 등의 실험이 아니라 그들이 인용한 highway network 논문의 것이다. highway network는 gate(게이트)로 shortcut을 조절하는 network이고(§4.1), gate는 입력에 따라 0~1 사이 값을 원소마다 곱해 신호를 얼마나 통과시킬지 정하는 vector다([5.3장 §5.1](05-03-rnn.md#51-gate와-cell-state)).

vanishing gradient가 원인일까. 저자들은 그럴 가능성이 낮다고 본다 [@He2016]. BN으로 학습해 forward 신호의 variance(분산)가 0이 아니고, backward로 전해진 gradient의 norm(노름)도 정상 범위였다 [@He2016]. 학습 iteration을 3배로 늘려도 degradation이 남아, 오래 학습하는 것만으로는 풀리지 않았다 [@He2016]. 저자들은 깊은 plain network의 수렴이 지수적으로 느릴 수 있다고 추측하고, 원인은 앞으로 연구할 일로 남겼다 [@He2016].

### 3.2 작은 실험: MNIST에서 plain-8, plain-20, residual-20

같은 방향의 차이가 작은 설정에서도 나타나는지 잰다. 설정과 가설은 실행 전에 정해 두었다.

| 항목 | 값 |
|---|---|
| 데이터 | [4.11장 §1](../part04-deep-learning/04-11-build-training-loop.md#1-데이터-받기와-나누기)과 같은 MNIST. train 60,000을 seed 0의 순열로 섞은 앞 10,000장(4.11장의 train 55,000 안). 픽셀을 0~1로 바꾸고 `avg_pool2d(2)`로 14×14로 줄인 뒤, 그 10,000장의 평균 0.1309와 standard deviation(표준편차) 0.2804로 standardize |
| 첫 layer | 3×3 convolution(1 → 8 channel, padding 1, bias 없음), BatchNorm2d, ReLU |
| block | 3×3 conv - BN - ReLU - 3×3 conv - BN 뒤 ReLU. channel 8, 14×14 그대로. residual-20은 두 번째 BN 출력에 block 입력을 더한 뒤 ReLU(§4.1에서 basic block이라 부르는 꼴). shortcut은 모두 identity |
| 끝 | global average pooling, `Linear(8, 10)` |
| 비교 | plain-8(block 3개, weight layer $1 + 6 + 1$), plain-20(block 9개, $1 + 18 + 1$), residual-20(block 9개). parameter 3,730개, 10,834개, 10,834개 |
| 학습 | SGD(momentum(모멘텀) 0.9, learning rate(학습률) 0.05), batch(배치) 64, 2 epoch, `CrossEntropyLoss`, PyTorch 기본 초기값. seed 0~4마다 `torch.manual_seed`와 `DataLoader`의 `generator`, `num_workers=0` |
| 잰 값 | 둘째(마지막) epoch의 평균 training loss(train mode에서 batch loss를 예제 수로 가중 평균) |
| 가설 | H1. plain-20 > plain-8, seed 0~4 모두. H2. residual-20 < plain-20, seed 0~4 모두 |

residual-20은 plain-20에 덧셈만 더했으므로 parameter 수가 같다. 코드는 [`degradation.py`](../code/part05/05-02-vgg-resnet/README.md)다. 실행은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, CPU thread 6개, float32이고, 새 프로세스로 두 번 돌려 시간 줄을 뺀 출력이 같았다. seed 하나의 학습은 plain-8이 5.7~6.1초, 20층 둘이 15.8~16.1초였다. [5.1장 §7.1](05-01-cnn.md#71-mnist에-작은-cnn)의 MNIST 실험(train 55,000장, 28×28, Adam, 3 epoch)과는 설정이 다르다. 세 모델을 다섯 seed씩 모두 15번 학습해야 해서, 실행 전체가 CPU에서 4분 안에 끝나도록 데이터를 10,000장, 해상도를 14×14, 학습을 2 epoch로 줄여 실행 전에 정했다(실제 실행은 약 3분 10초였다).

| 모델 | parameter 수 | 첫 epoch 평균 training loss | 마지막 epoch 평균 training loss |
|---|---|---|---|
| plain-8 | 3,730 | 1.2391~1.3352 | 0.3515 ± 0.0350 (0.3036~0.3916) |
| plain-20 | 10,834 | 1.5039~1.6326 | 0.6768 ± 0.0724 (0.6000~0.7543) |
| residual-20 | 10,834 | 0.7779~0.9916 | 0.2744 ± 0.0290 (0.2401~0.3049) |

마지막 열은 seed 0~4의 평균 ± standard deviation(seed 수 − 1로 나눔)이고 괄호는 최솟값~최댓값이다. 첫 epoch 열은 다섯 seed의 범위다.

![MNIST 10,000장에서 plain-8, plain-20, residual-20의 training loss 곡선](../figures/05-02-degradation.svg)

그림: step마다 batch loss를 seed 0~4로 평균하고, 앞에서부터 10 step씩 다시 평균했다. 314 step을 10 step씩 나누므로 마지막 점만 끝의 4 step 평균이다. 가운데 세로 점선이 epoch 경계다.

두 가설 모두 다섯 seed에서 성립했다. plain-20은 plain-8보다 마지막 epoch loss가 seed마다 0.2262~0.4227 높았다. weight layer를 12개 더 쌓았더니 같은 2 epoch 동안 training loss가 덜 내려간 것이다. 덧셈만 더한 residual-20은 plain-20보다 0.2955~0.4918 낮았다. residual-20은 plain-8보다도 평균이 낮았지만, seed 0에서는 0.3045 대 0.3036으로 거의 같았다. 곡선을 보면 차이가 학습 내내 있다. plain-20은 처음 10 step의 평균 loss가 2.295로 다른 둘과 비슷하게 시작했지만 마지막 10 step의 평균이 0.534로, plain-8의 0.298과 residual-20의 0.235보다 높게 끝났다.

이 실험은 작은 설정이다. channel 8, 14×14 입력, 10,000장, 2 epoch에서 「같은 방향의 차이가 이 설정에서도 나타났다」는 것까지만 말한다. 더 오래 학습하면 plain-20이 따라잡는지는 재지 않았다. 학습이 끝난 뒤 eval mode([4.6장 §4.2](../part04-deep-learning/04-06-regularization-normalization.md#42-학습-모드와-eval-모드))로 같은 10,000장의 loss를 다시 재면 seed마다 크게 흔들렸다(세 모델 모두 0.21~1.81 사이). 비교는 실행 전에 정한 대로 train mode의 epoch 평균으로 했다. eval mode 값이 흔들린 까닭은 이 실험에서 나눠 재지 않았다. BN을 뺀 plain-20을 같은 설정으로 학습해 보는 것도 바꿔 볼 거리다. §4.4에서 그 모델의 gradient를 잰다.

> **핵심** degradation은 깊은 plain network의 training error가 얕은 것보다 높아지는 현상이다. 더한 layer가 identity이면 얕은 모델과 같은 함수가 되므로 표현력의 문제가 아니라 optimization의 문제다. 작은 MNIST 실험에서도 plain-20의 training loss가 plain-8보다 높았고, 덧셈만 더한 residual-20은 plain-20보다 낮았다.

## 4. residual connection

### 4.1 입력을 출력에 더한다

[1.5장 §2.1](../part01-big-picture/01-05-landmark-models.md#21-resnet-아주-깊은-cnn을-학습할-수-있게)에서 residual connection은 layer 몇 개를 건너뛰어 그 입력을 출력에 그대로 더하는 지름길이라고 했다. 이 절은 그것이 무엇을 바꾸는지 식으로 본다.

He 등의 출발점은 §3.1에서 본 논증, 곧 더한 layer를 identity로 두면 깊은 모델이 얕은 모델과 같은 함수가 된다는 것이다. 쌓은 layer 몇 개가 맞춰야 할 mapping을 $\mathcal{H}(\mathbf{x})$라 하자. 쌓은 layer가 $\mathcal{H}$를 직접 맞추는 대신 $\mathcal{F}(\mathbf{x}) := \mathcal{H}(\mathbf{x}) - \mathbf{x}$를 맞추게 하고, 원래 mapping은 $\mathcal{F}(\mathbf{x}) + \mathbf{x}$로 다시 쓴다 [@He2016]. $\mathcal{F}$를 residual(잔차) mapping이라 한다. 저자들은 residual mapping이 원래 mapping보다 optimize하기 쉽다고 가정했다 [@He2016]. 극단적으로 identity mapping이 최적이라면, 비선형 layer 여럿으로 identity를 맞추는 것보다 residual을 0으로 보내는 편이 쉽다는 것이다 [@He2016]. 저자들은 degradation이 optimizer가 여러 비선형 layer로 identity mapping을 근사하기 어려울 수 있음을 시사한다고 해석한다 [@He2016].

$\mathcal{F}(\mathbf{x}) + \mathbf{x}$는 shortcut connection으로 만든다. shortcut connection은 layer 하나 이상을 건너뛰는 연결이고, ResNet의 shortcut은 identity mapping을 해서 그 출력을 쌓은 layer의 출력에 더한다 [@He2016]. building block은 다음과 같다 [@He2016].

$$\mathbf{y} = \mathcal{F}(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{x}$$

$\mathbf{x}$와 $\mathbf{y}$는 block의 입력과 출력, $\mathcal{F}$는 학습할 residual mapping, $\{\mathbf{W}_i\}$는 그 안의 weight다. layer가 둘이면 $\mathcal{F} = \mathbf{W}_2\,\sigma(\mathbf{W}_1\mathbf{x})$이고 $\sigma$는 ReLU다. bias는 생략했다. 두 번째 ReLU는 덧셈 뒤에 둔다 [@He2016]. convolutional layer에서 덧셈은 두 feature map 사이에 channel마다 원소별로 한다 [@He2016]. 그래서 $\mathcal{F}(\mathbf{x})$와 $\mathbf{x}$의 shape가 같아야 한다. shape가 다를 때는 §5.2에서 본다. 이렇게 입력을 출력에 더하는 block을 이 장은 residual block(잔차 블록)이라 부른다. 그 가운데 layer가 3×3 convolution 둘이고 두 번째 ReLU를 덧셈 뒤에 두는 ResNet의 block을 basic block이라 부르고, BN의 자리와 함께 §5.1에서 다시 본다.

![plain block과 residual block: residual block은 입력을 두 번째 BN 출력에 더한 뒤 ReLU를 건다](../figures/05-02-blocks.svg)

그림: 왼쪽은 layer를 그냥 쌓은 plain block, 오른쪽은 같은 layer에 shortcut을 더한 residual block(basic block)이다. 두 block의 weight는 같고, 다른 것은 ⊕의 덧셈 하나다.

몇 가지가 함께 따라온다.

- **identity shortcut은 parameter와 계산을 더하지 않는다** [@He2016]. §3.2에서 plain-20과 residual-20의 parameter 수가 10,834개로 같았다.
- **$\mathcal{F}$가 layer 하나뿐이면 이점이 없었다.** 그때 식은 linear layer $\mathbf{y} = \mathbf{W}_1\mathbf{x} + \mathbf{x}$와 비슷해, 저자들은 이점을 관찰하지 못했다 [@He2016].
- **학습한 residual은 작다.** 학습된 residual function은 대체로 출력이 작아, 저자들은 identity mapping이 학습의 합리적인 출발점(preconditioning)이 된다고 보았다 [@He2016]. CIFAR-10에서 각 3×3 layer 출력(BN 뒤, ReLU 앞)의 standard deviation을 잰 결과다.
- **highway network와 다르다.** highway network의 shortcut은 입력 데이터에 따라 달라지고 parameter가 있는 gate를 쓰지만, ResNet의 identity shortcut은 parameter가 없다 [@He2016].

### 4.2 덧셈은 gradient에 무엇을 더하나

[4.3장 §7](../part04-deep-learning/04-03-backpropagation.md#7-곱으로-전해지는-gradient)에서 plain network의 gradient는 layer마다의 weight와 activation function derivative(도함수)의 곱으로 전해졌다. block 하나로 보면, 입력이 바뀔 때 출력이 얼마나 바뀌는지가 [2.2장 §6](../part02-math-and-tools/02-02-derivatives-gradients.md#6-심화-vector를-내는-함수와-jacobian)의 Jacobian이고, backward는 출력 쪽 gradient에 이 Jacobian의 transpose(전치)를 곱해 입력 쪽 gradient를 만든다. plain block $\mathbf{y} = \mathcal{F}(\mathbf{x})$의 Jacobian은 $\partial\mathcal{F}/\partial\mathbf{x}$ 하나다.

residual block에서 덧셈 뒤에 activation function이 없으면, 곧 $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$이면 다음과 같다.

$$\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \mathbf{I} + \frac{\partial \mathcal{F}}{\partial \mathbf{x}}$$

$\mathbf{I}$는 [2.1장 §6](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#6-심화-rank와-low-rank)의 identity matrix(단위 행렬)이고, $\partial\mathcal{F}/\partial\mathbf{x}$는 residual branch의 Jacobian이다. $\mathbf{x}$를 그대로 더했으므로 그 미분이 $\mathbf{I}$로 붙는다. 원래 basic block은 덧셈 뒤에 ReLU를 둔다. 그러면 ReLU의 derivative가 원소마다 곱해진다.

$$\frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \mathbf{D}\left(\mathbf{I} + \frac{\partial \mathcal{F}}{\partial \mathbf{x}}\right)$$

$\mathbf{D}$는 덧셈 결과 $\mathcal{F}(\mathbf{x}) + \mathbf{x}$가 양수인 자리에 1, 아닌 자리에 0을 둔 대각 matrix(행렬)다. 두 식을 autograd로 확인한다. channel 하나의 3×3 map을 9개 숫자로 펴서 $\mathcal{F}$(3×3 convolution, ReLU, 3×3 convolution)의 Jacobian과 두 block의 Jacobian을 구한다.

```python
import torch
from torch import nn
from torch.autograd.functional import jacobian

torch.manual_seed(0)
branch = nn.Sequential(nn.Conv2d(1, 1, 3, padding=1, bias=False), nn.ReLU(),
                       nn.Conv2d(1, 1, 3, padding=1, bias=False))   # residual branch F
x = torch.randn(9)                                       # 3×3 map 하나를 9개 숫자로 편다
f = lambda v: branch(v.reshape(1, 1, 3, 3)).reshape(9)
J_F = jacobian(f, x)                                     # (9, 9)
J_add = jacobian(lambda v: f(v) + v, x)                  # 덧셈 뒤 activation function이 없을 때
J_relu = jacobian(lambda v: torch.relu(f(v) + v), x)     # 원래 basic block처럼 더한 뒤 ReLU
D = torch.diag((f(x) + x > 0).float())                   # ReLU의 derivative를 대각에
I = torch.eye(9)
print((J_add - (I + J_F)).abs().max().item(), (J_relu - D @ (I + J_F)).abs().max().item())
print(int(D.diag().sum().item()), "/ 9 위치에서 ReLU가 켜졌다")
```

```text
0.0 0.0
5 / 9 위치에서 ReLU가 켜졌다
```

두 식 모두 autograd와 정확히 같았다. 이 입력에서 덧셈 결과가 양수인 위치는 9곳 가운데 5곳이었다. 나머지 4곳에서는 $\mathbf{D}$가 0이라, 덧셈 경로의 $\mathbf{I}$까지 그 자리에서 끊긴다.

### 4.3 여러 block을 지나면

block을 둘 이으면 Jacobian은 곱이 된다. 덧셈 뒤 activation function이 없을 때 $\mathbf{x}_0 \to \mathbf{x}_1 \to \mathbf{x}_2$의 Jacobian은 다음과 같다.

$$\frac{\partial \mathbf{x}_2}{\partial \mathbf{x}_0} = (\mathbf{I} + \mathbf{J}_1)(\mathbf{I} + \mathbf{J}_0) = \mathbf{I} + \mathbf{J}_0 + \mathbf{J}_1 + \mathbf{J}_1\mathbf{J}_0$$

$\mathbf{J}_i$는 block $i$의 residual branch의 Jacobian $\partial\mathcal{F}_i/\partial\mathbf{x}_i$다. plain block 둘이면 $\mathbf{J}_1\mathbf{J}_0$ 한 항뿐이다. residual block에서는 곱을 풀면 weight를 하나도 거치지 않는 $\mathbf{I}$, 하나만 거치는 항, 둘 다 거치는 항이 함께 나온다. $\mathbf{J}$들이 아무리 작아도 $\mathbf{I}$ 항은 남는다.

He 등의 후속 논문은 이것을 일반형으로 쓴다 [@He2016b]. 이 논문은 ResNet을 이루는 residual block을 Residual Unit이라 부른다 [@He2016b]. [4.2장 §1](../part04-deep-learning/04-02-neurons-mlp.md#1-neuron-하나)의 unit(neuron)과는 다른 말이다. Residual Unit을 $\mathbf{y}_l = h(\mathbf{x}_l) + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$, $\mathbf{x}_{l+1} = f(\mathbf{y}_l)$로 두면, 원래 ResNet에서 $h$는 identity mapping, $f$는 ReLU다 [@He2016b]. $f$는 원소별 덧셈 뒤의 연산이다 [@He2016b]. $f$도 identity이면 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$이고, 이것을 거듭 적용하면 임의의 깊은 block $L$과 얕은 block $l$에 대해 다음이 성립한다 [@He2016b].

$$\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)$$

이와 달리 plain network에서 $\mathbf{x}_L$은 (BN과 ReLU를 무시하면) $\prod_{i} \mathbf{W}_i \mathbf{x}_0$, 곧 matrix-vector 곱의 연속이다 [@He2016b]. loss $E$의 gradient는 chain rule(연쇄 법칙)로 다음과 같다 [@He2016b].

$$\frac{\partial E}{\partial \mathbf{x}_l} = \frac{\partial E}{\partial \mathbf{x}_L}\left(1 + \frac{\partial}{\partial \mathbf{x}_l}\sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)\right)$$

이 식은 논문의 표기를 그대로 옮긴 것이고, $\mathbf{x}$가 vector일 때 괄호 안의 1은 $\mathbf{I}$에 해당한다. gradient는 weight layer를 거치지 않고 바로 전해지는 항과 weight layer를 거치는 항, 두 덧셈 항으로 나뉜다 [@He2016b]. 첫 항 $\partial E/\partial \mathbf{x}_L$은 정보가 어느 얕은 block으로든 바로 거꾸로 전해지게 한다 [@He2016b]. 괄호 안이 0이 되려면 둘째 항이 −1이어야 하는데, 둘째 항이 mini-batch(미니배치)의 모든 sample에서 늘 −1일 수는 없으므로 gradient가 상쇄되기 어렵고, 그래서 weight가 아무리 작아도 layer의 gradient가 사라지지 않는다고 저자들은 쓴다 [@He2016b].

**식의 조건.** 이 식들은 두 identity mapping, 곧 $h(\mathbf{x}_l) = \mathbf{x}_l$인 identity skip connection과 $f$가 identity라는 조건 위에 선다 [@He2016b]. 조건이 깨지는 경우가 둘 있다.

- **덧셈 뒤 ReLU.** 원래 basic block은 $f$가 ReLU다. 저자들 스스로 원래 설계대로 $f$가 ReLU인 실험에서는 식 (5), 곧 위의 gradient 식이 근사일 뿐이라고 쓴다 [@He2016b]. $f$가 ReLU이면 음수 신호가 잘리고, Residual Unit이 많으면 이 영향이 커져 식이 좋은 근사가 아니다 [@He2016b]. 반대로 1001층보다 층이 적은 ResNet(예: 164층)에서는 그 영향이 심하지 않았다 [@He2016b]. §4.2의 $\mathbf{D}$가 이 자리에서 곱해지는 것이다.
- **차원을 바꾸는 block.** 차원을 늘리고 feature map을 줄이는 Residual Unit에서는 $h$가 identity가 아니라 이 유도가 엄밀히 성립하지 않는다 [@He2016b]. 저자들은 그런 block이 CIFAR 모델에 2개, ImageNet 모델에 3개뿐이라고 덧붙인다 [@He2016b].

shortcut을 identity가 아닌 것으로 바꾸면 어떤가. shortcut을 $h(\mathbf{x}_l) = \lambda_l \mathbf{x}_l$로 바꾸면 첫 항에 $\prod \lambda_i$가 곱해져, network가 매우 깊으면 $\lambda_i > 1$일 때 지수적으로 커지고 $\lambda_i < 1$일 때 지수적으로 작아져 사라진다 [@He2016b]. gating이나 1×1 convolution 같은 더 복잡한 shortcut에서는 첫 항이 $h$의 미분들의 곱이 되어 정보 전달을 막을 수 있다 [@He2016b]. CIFAR-10의 110층 ResNet 실험에서 identity shortcut이 조사한 변형 가운데 오류가 가장 빨리 줄고 training loss가 가장 낮았으며, scaling·gating·1×1 convolution shortcut은 모두 training loss와 오류가 더 높았다 [@He2016b]. 결과는 구조마다 5회 실행의 중앙값이다 [@He2016b]. 이 비교는 $f$가 ReLU인 원래 block으로 한 것이다.

비슷한 덧셈 경로는 데이터를 한 위치씩 차례로 처리하는 network에도 있다. [5.3장 §5](05-03-rnn.md#5-lstm과-gru)에서 볼 long short-term memory(LSTM, 장단기 메모리)는 다음 위치로 넘기는 state에 weight matrix를 곱하지 않는 경로를 두고, 그 경로에 곱하는 값을 입력에 따라 0과 1 사이로 정한다 [@Goodfellow2016]. residual connection의 경로는 layer를 따라 이어지고, $h$와 $f$가 identity이면 곱하는 값이 언제나 $\mathbf{I}$다.

> **주의** 위의 식은 「gradient가 바로 전해지는 항이 있다」는 것을 보일 뿐, residual connection이 왜 학습을 돕는지를 하나로 정리한 설명은 아니다. He 등의 첫 논문은 residual이 optimize하기 쉽다는 것을 가설로 두었고, 깊은 plain network의 어려움의 원인은 앞으로 연구할 일로 남겼다 [@He2016]. 후속 논문은 위의 직접 전달 경로로 설명한다 [@He2016b]. Veit 등은 residual network를 길이가 다른 여러 path의 모음으로 보는 해석을 내놓았다 [@Veit2016]. residual module $n$개를 펼치면 module마다 지나가거나 건너뛰므로 입력에서 출력까지 $2^n$개의 path가 있다 [@Veit2016]. CIFAR-10의 110층 residual network에서 gradient 대부분은 layer 10~34개만 지나는 짧은 path에서 왔고 [@Veit2016], test 때 layer 하나를 빼도 성능이 눈에 띄게 변하지 않았지만 VGG에서는 크게 떨어졌다 [@Veit2016]. 저자들은 residual network가 짧은 path를 만들어 vanishing gradient를 피한다고 결론지었다 [@Veit2016]. 세 설명은 모두 저자들의 해석이다.

### 4.4 학습 전 gradient norm 재기

식이 말하는 것을 §3.2의 모델에서 잰다. 학습 전의 plain-20과 residual-20을 같은 seed로 만들면 weight가 같고, 다른 것은 block 안의 덧셈뿐이다. 무작위 입력 64장과 무작위 label(라벨)로 loss를 한 번 backward하고, block마다 그 입력 $\mathbf{x}_l$에 대한 gradient의 norm을 잰다. block은 §3.2와 같이 덧셈 뒤에 ReLU를 둔다. BN을 뺀 모델도 함께 잰다.

```python
import torch
from torch import nn

conv = lambda c_in, bn: [nn.Conv2d(c_in, 8, 3, padding=1, bias=False)] + ([nn.BatchNorm2d(8)] if bn else [])

for bn in (False, True):
    for residual in (False, True):
        torch.manual_seed(0)                             # plain과 residual의 weight가 같다
        stem = nn.Sequential(*conv(1, bn), nn.ReLU())
        fs = [nn.Sequential(*conv(8, bn), nn.ReLU(), *conv(8, bn)) for _ in range(9)]   # block 9개의 F
        g = torch.Generator().manual_seed(0)
        h, xs = stem(torch.randn(64, 1, 14, 14, generator=g)), []
        for f in fs:
            h.retain_grad()
            xs.append(h)                                 # block 입력 x_l
            h = torch.relu(f(h) + h) if residual else torch.relu(f(h))   # 더한 뒤 ReLU
        logits = nn.Linear(8, 10)(h.mean(dim=(2, 3)))                    # global average pooling + linear
        nn.functional.cross_entropy(logits, torch.randint(0, 10, (64,), generator=g)).backward()
        g1, g9 = xs[0].grad.norm().item(), xs[-1].grad.norm().item()
        print(f"BN {bn!s:5} {'residual' if residual else 'plain':8}  block 1 {g1:.2e}  block 9 {g9:.2e}  비 {g1 / g9:.3g}")
```

```text
BN False plain     block 1 4.53e-10  block 9 7.20e-04  비 6.29e-07
BN False residual  block 1 4.76e-03  block 9 5.54e-03  비 0.858
BN True  plain     block 1 1.23e-01  block 9 8.30e-03  비 14.9
BN True  residual  block 1 6.03e-02  block 9 6.18e-03  비 9.75
```

`비`는 가장 앞 block의 입력 gradient norm을 가장 뒤 block의 것으로 나눈 값이다. 1보다 작으면 입력 쪽으로 갈수록 gradient가 작아진 것이다. [`grad_norm.py`](../code/part05/05-02-vgg-resnet/README.md)로 seed 0~4를 모두 재면 다음과 같다.

| 조건 | 모델 | block 1 / block 9 입력 gradient norm | 이웃한 block 사이의 비 |
|---|---|---|---|
| BN 없음 | plain-20 | $3.5 \times 10^{-7}$~$9.9 \times 10^{-7}$ | 0.126~0.223 |
| BN 없음 | residual-20 | 0.824~0.955 | 0.878~1.094 |
| BN 있음 | plain-20 | 14.9~26.2 | 1.202~1.641 |
| BN 있음 | residual-20 | 8.84~11.1 | 1.078~1.969 |

범위는 seed 0~4의 최솟값~최댓값이다. 이웃한 block 사이의 비는 block $l$ 입력의 norm을 block $l+1$ 입력의 norm으로 나눈 여덟 값을 다섯 seed에서 모은 범위다.

**BN이 없으면 plain만 사라졌다.** plain block의 backward는 block 안 layer들의 Jacobian $\partial\mathcal{F}/\partial\mathbf{x}$와 ReLU의 derivative를 곱하는 것뿐이다(§4.2). plain-20에서는 그 곱이 block 하나를 거꾸로 지날 때마다 gradient norm을 0.126~0.223배로 만들어, block 9에서 block 1까지 여덟 번 지나는 동안 $10^{-6}$배 아래로 줄었다. 이 측정의 convolution은 PyTorch 기본 초기값을 썼다. [4.7장 §4.3](../part04-deep-learning/04-07-training-stability.md#43-pytorch의-기본값과-nninit)에서 `nn.Linear`의 기본 초기값이 Xavier도 He도 아니고 ReLU를 지날 때마다 activation의 제곱 평균을 줄이는 크기라는 것을 보았다. `nn.Conv2d`도 groups가 1이면 weight를 $U(-1/\sqrt{C_{\text{in}} k^2}, 1/\sqrt{C_{\text{in}} k^2})$에서 뽑아 [@PyTorch2026], `nn.Linear`의 $n_{\text{in}}$ 자리에 $C_{\text{in}} k^2$이 들어간 같은 꼴이다. 같은 weight에 덧셈만 더한 residual-20은 block 사이의 비가 1 근처(0.878~1.094)였고, block 1과 block 9의 비도 0.824~0.955였다. weight를 거치는 항이 작아도 §4.3의 $\mathbf{I}$ 항이 gradient를 전한 것이다. 후속 논문이 weight가 아무리 작아도 gradient가 사라지지 않는다고 한 경우와 같은 모습이다 [@He2016b].

**BN이 있으면 둘 다 사라지지 않았다.** 두 모델 모두 입력 쪽 block의 gradient가 오히려 더 컸다. He 등이 BN을 쓴 plain network에서 gradient norm이 정상 범위였다고 한 것과 같은 쪽이다. 그런데도 §3.2의 plain-20은 BN을 쓰고도 plain-8보다 training loss가 높았다. 이 측정만으로는 degradation을 gradient의 크기로 설명할 수 없다. block 1과 block 9의 비는 residual-20이 plain-20보다 1에 가까웠다. 다만 이것이 학습 결과의 차이를 만든 원인인지는 이 측정이 보이지 않는다.

> **핵심** residual block은 $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$로 입력을 출력에 더한다. 덧셈 뒤에 activation function이 없으면 Jacobian은 $\mathbf{I} + \partial\mathcal{F}/\partial\mathbf{x}$이고, block을 여럿 지나도 weight를 거치지 않는 $\mathbf{I}$ 항이 남는다. 원래 basic block처럼 덧셈 뒤에 ReLU를 두면 이 식은 근사다. 학습 전 측정에서 BN이 없는 plain-20의 gradient는 block 9에서 block 1까지 $10^{-6}$배 아래로 줄었고, 덧셈만 더한 residual-20은 1 근처를 지켰다.

## 5. ResNet의 block과 stage

### 5.1 basic block과 BN의 자리

He 등은 BN을 각 convolution 바로 뒤, activation function 앞에 둔다 [@He2016]. 원래 Residual Unit을 다시 쓰면, 각 weight layer 뒤에 BN, BN 뒤에 ReLU를 두되 마지막 ReLU만 원소별 덧셈 뒤에 둔다 [@He2016b]. §4.1에서 basic block이라 부른 것이 3×3 convolution 둘로 된 이 block이다. [4.6장 §4.4](../part04-deep-learning/04-06-regularization-normalization.md#44-이미지에서는-channel마다-b-h-w로)의 BatchNorm2d가 이 자리에서 출력 channel마다 `(B, H, W)`로 통계를 낸다. 이 장의 코드는 BN 바로 앞 convolution의 bias를 끈다(`bias=False`). BN이 channel마다 평균을 빼고 $\beta$를 더하므로, 그 앞에서 channel마다 더한 상수는 BN 출력을 바꾸지 못하기 때문이다. ImageNet 학습에서 dropout은 쓰지 않는다 [@He2016].

### 5.2 shape가 바뀔 때: projection shortcut

stage가 바뀌면 해상도가 반이 되고 channel이 두 배가 된다(§5.3). 그때는 $\mathcal{F}(\mathbf{x})$와 $\mathbf{x}$의 shape가 달라 그대로 더할 수 없다. He 등은 $\mathbf{x}$와 $\mathcal{F}$의 차원이 다르면 shortcut에서 linear projection(투영) $\mathbf{W}_s$로 차원을 맞춘다 [@He2016]. projection은 vector에 matrix를 곱해 다른 차원으로 옮기는 것이다.

$$\mathbf{y} = \mathcal{F}(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{W}_s\mathbf{x}$$

identity mapping만으로 degradation을 푸는 데 충분하고 경제적이어서, $\mathbf{W}_s$는 차원을 맞출 때만 쓴다 [@He2016]. 차원이 늘 때의 선택지는 둘이다. (A) 늘어난 차원을 0으로 채운 identity shortcut은 parameter가 없고, (B) 1×1 convolution으로 하는 projection shortcut이 있다 [@He2016]. 두 선택지 모두 크기가 다른 feature map을 건너는 shortcut은 stride 2로 한다 [@He2016]. ResNet-34에서 A, B, 그리고 모든 shortcut을 projection으로 한 C의 차이는 작아, projection shortcut은 degradation을 푸는 데 필수가 아니었다 [@He2016].

basic block을 `nn.Module`([4.2장 §6.1](../part04-deep-learning/04-02-neurons-mlp.md#61-nnmodule))로 짠다. shape가 그대로면 shortcut은 `nn.Identity()`, 바뀌면 1×1 convolution과 BN이다.

```python
import torch
from torch import nn

class BasicBlock(nn.Module):                             # 3×3 conv-BN-ReLU-conv-BN, 입력을 더한 뒤 ReLU
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        same = stride == 1 and c_in == c_out
        self.shortcut = nn.Identity() if same else nn.Sequential(   # shape가 바뀌면 1×1 projection
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))

torch.manual_seed(0)
n = lambda m: sum(p.numel() for p in m.parameters())
x = torch.randn(2, 64, 56, 56)
for blk in [BasicBlock(64, 64), BasicBlock(64, 128, stride=2)]:
    print(tuple(blk(x).shape), n(blk), n(blk.shortcut))
```

```text
(2, 64, 56, 56) 73984 0
(2, 128, 28, 28) 230144 8448
```

첫 block은 shape가 그대로이고 shortcut의 parameter가 0개다. 73,984개는 3×3 convolution 둘의 weight $2 \cdot 9 \cdot 64 \cdot 64 = 73{,}728$개와 BN 둘의 $\gamma$·$\beta$ 256개다. 둘째 block은 첫 convolution이 stride 2로 56×56을 28×28로 줄이고 channel을 128로 늘린다. shortcut도 stride 2인 1×1 convolution으로 같은 shape `(2, 128, 28, 28)`을 만들어 더한다. shortcut의 8,448개는 weight $64 \cdot 128 = 8{,}192$개와 BN의 256개다.

### 5.3 stage와 ResNet-18/34/50

plain baseline(기준선)은 VGG의 철학을 따라, 출력 feature map 크기가 같으면 filter 수를 같게 하고 feature map 크기가 반이 되면 filter 수를 두 배로 해서 layer당 time complexity를 유지한다 [@He2016]. 해상도를 반으로 줄이면 위치 수가 4분의 1이 되고 channel이 두 배면 위치마다의 곱셈이 4배가 되므로, convolution 하나의 곱셈 수가 그대로다. [5.1장 §4.4](05-01-cnn.md#44-곱셈-수)의 곱셈 수 $C_{\text{out}} H_{\text{out}} W_{\text{out}} \cdot C_{\text{in}} k^2$에 $H$와 $W$를 반, $C_{\text{in}}$과 $C_{\text{out}}$을 두 배로 넣으면 $\tfrac{1}{4} \cdot 4 = 1$배다. downsampling은 pooling이 아니라 stride 2 convolution으로 하고, network 끝은 global average pooling과 1000-way fully connected layer(softmax)다 [@He2016]. ImageNet 모델은 7×7, 64 channel, stride 2의 conv1과 stride 2의 3×3 max pool로 시작하고, conv3_1·conv4_1·conv5_1이 stride 2로 해상도를 줄인다 [@He2016]. Table 1은 conv1 뒤의 block 묶음을 conv2_x~conv5_x라 부른다 [@He2016]. 이 장은 conv3_1을 conv3_x 묶음의 첫 block으로 읽는다. 이 묶음이 이 장의 stage다.

stage마다 block 수는 18층이 [2, 2, 2, 2], 34층과 50층이 [3, 4, 6, 3], 101층이 [3, 4, 23, 3], 152층이 [3, 8, 36, 3]이다 [@He2016]. 18·34층은 basic block, 50층 이상은 다음 절의 bottleneck block을 쓴다. He 등의 Table 1에 적힌 FLOPs는 18·34·50·101·152층 순으로 $1.8$, $3.6$, $3.8$, $7.6$, $11.3 \times 10^9$이다 [@He2016]. 34층 baseline은 3.6 billion FLOPs로 VGG-19(19.6 billion FLOPs)의 18%다 [@He2016]. 이 구성을 [`count_params.py`](../code/part05/05-02-vgg-resnet/README.md)로 만들어 224×224 한 장에서 센다. shape가 바뀌는 shortcut은 projection(B), convolution은 bias 없음으로 두었다. 곱셈은 Conv2d와 Linear만 세고 BN·ReLU·덧셈·pooling은 세지 않았다.

| 모델 | block | parameter 수 | 곱셈 수(이 책의 셈) | He 등 Table 1의 FLOPs |
|---|---|---|---|---|
| ResNet-18 | basic, [2, 2, 2, 2] | 11,689,512 | $1.81 \times 10^9$ | $1.8 \times 10^9$ |
| ResNet-34 | basic, [3, 4, 6, 3] | 21,797,672 | $3.66 \times 10^9$ | $3.6 \times 10^9$ |
| ResNet-50 | bottleneck, [3, 4, 6, 3] | 25,557,032 | $3.86 \times 10^9$ 또는 $4.09 \times 10^9$ | $3.8 \times 10^9$ |

parameter 수와 곱셈 수는 이 구성으로 만든 모델에서 센 값이다. ResNet-18(1.81)과 ResNet-34(3.66)의 곱셈 수는 Table 1의 1.8, 3.6과 앞 두 자리가 같다. ResNet-50의 두 값은 stride 2를 bottleneck block의 첫 1×1에 두느냐(3.86) 3×3에 두느냐(4.09)의 차이다. Table 1의 설명은 conv3_1·conv4_1·conv5_1이 stride 2라고 적으므로, 이 셈에서는 block 안의 어느 convolution에 둘지를 정해야 했다. 3.8에 가까운 것은 첫 1×1에 둔 쪽이다. ResNet-34의 parameter는 VGG-16의 0.158배로 6분의 1이 안 되는데, depth는 두 배가 넘는다. 152층 ResNet(11.3 billion FLOPs)도 VGG-16/19(15.3/19.6 billion FLOPs)보다 복잡도가 낮다 [@He2016].

이렇게 쌓은 34층에서 degradation이 사라졌다. 10-crop으로 잰 ImageNet validation top-1 error는 ResNet-18이 27.88%, ResNet-34가 25.03%였다 [@He2016]. 이 비교의 ResNet은 option A(0으로 채우기)라 plain network와 parameter 수가 같다. 34층 ResNet은 18층보다 2.8% 낫고, 같은 depth의 plain network보다 top-1 error가 3.5% 낮다 [@He2016]. 18층에서는 plain과 residual의 accuracy가 비슷했지만 ResNet이 초반에 더 빨리 수렴했다 [@He2016]. CIFAR-10 모델은 모든 shortcut이 identity(option A)라 residual 모델의 depth·width(너비)·parameter 수가 plain과 정확히 같다 [@He2016]. §3.2의 실험도 같은 조건이다.

### 5.4 bottleneck block

ResNet-50부터는 block의 모양이 다르다. bottleneck 설계에서 residual function은 1×1, 3×3, 1×1 convolution 세 층이고, 앞의 1×1이 차원을 줄였다가 뒤의 1×1이 되돌려서 3×3이 작은 입력·출력 차원을 갖는다 [@He2016]. 저자들은 64 channel의 basic block과 256 channel 입력의 bottleneck block의 time complexity가 비슷하다고 쓴다 [@He2016]. 손으로 세면 basic block의 weight는 $2 \cdot 9 \cdot 64 \cdot 64 = 73{,}728$개다. bottleneck block은 $256 \cdot 64 + 9 \cdot 64 \cdot 64 + 64 \cdot 256$, 곧 $16{,}384 + 36{,}864 + 16{,}384$ $= 69{,}632$개다. 56×56에서 곱셈 수는 각각 231,211,008번과 218,365,952번이다. bottleneck은 입력과 출력이 네 배 넓은데도 parameter와 곱셈이 basic block보다 조금 적다.

bottleneck에서 shortcut이 중요해지는 까닭이 있다. identity shortcut을 projection으로 바꾸면 shortcut이 고차원의 양 끝을 이어 time complexity와 model size가 두 배가 된다 [@He2016]. 256→256의 1×1 projection은 weight가 65,536개라, 더하면 block이 69,632개에서 135,168개로 1.94배가 된다. 저자들이 bottleneck 설계를 쓰는 까닭은 주로 학습 시간이라는 실용적인 고려다 [@He2016]. 34층 network의 2층 block을 모두 3층 bottleneck block으로 바꾸면 50층 ResNet이 되고, 차원이 늘 때는 option B를 쓴다 [@He2016]. 저자들은 plain network의 degradation이 bottleneck 설계에서도 나타난다고 덧붙인다 [@He2016].

ResNet-50의 「50」은 weight를 가진 layer의 수다. conv1 하나, bottleneck block $3 + 4 + 6 + 3 = 16$개 × 3층, 끝의 fully connected layer 하나로 $1 + 48 + 1 = 50$이다. projection shortcut의 1×1 convolution 4개는 세지 않는다. 같은 셈으로 18·34·101·152층도 나온다.

### 5.5 pre-activation: 덧셈 뒤를 비운다

§4.3의 식은 $f$가 identity일 때만 정확했다. He 등의 후속 논문은 activation function의 자리를 옮겨 이 조건을 맞춘다 [@He2016b]. 먼저 덧셈 뒤를 바꾸는 시도는 나빴다. 덧셈 뒤에 BN을 두면 BN이 shortcut을 지나는 신호를 바꿔 정보 전달을 막고, 결과가 원래 block의 6.61%보다 상당히 나빠졌다(8.17%) [@He2016b]. ReLU를 덧셈 앞, 곧 $\mathcal{F}$ 안으로 옮기면 $\mathcal{F}$의 출력이 음수가 될 수 없어 forward 신호가 단조 증가하고, 결과가 6.61%보다 나빠졌다(7.84%) [@He2016b]. 두 결과는 CIFAR-10의 110층 ResNet에서 잰 것이다.

그래서 activation function을 $\mathcal{F}$ 쪽에만 둔다. activation function $\hat{f}$를 residual branch에만 두는 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\hat{f}(\mathbf{x}_l), \mathcal{W}_l)$에서는 덧셈 뒤 activation function이 identity mapping이 되고, 이는 activation function을 다음 block의 weight layer 앞(pre-activation)으로 옮긴 것과 같다 [@He2016b]. plain network에서는 activation function을 weight layer 뒤(post-activation)에 둔 것으로 보든 앞(pre-activation)에 둔 것으로 보든 차이가 없지만, 덧셈으로 합쳐지는 가지가 있으면 activation function의 자리가 중요하다 [@He2016b]. full pre-activation은 BN과 ReLU를 모두 weight layer 앞에 둔다 [@He2016b]. 그러면 block은 BN - ReLU - conv - BN - ReLU - conv이고, 덧셈 뒤에는 아무것도 없다. §4.3의 식이 shortcut이 identity인 block에서 그대로 성립한다.

CIFAR-10 test set의 error는 원래 block 대 pre-activation block이 ResNet-110에서 6.61% 대 6.37%, ResNet-164에서 5.93% 대 5.46%, ResNet-1001에서 7.61% 대 4.92%였다 [@He2016b]. 5회 실행의 중앙값이다. 원래 block에서는 1001층이 164층보다 나빴는데, pre-activation에서는 1001층이 가장 좋았다. 저자들은 pre-activation의 효과를 둘로 본다. $f$가 identity라 optimization이 더 쉬워지고, BN을 pre-activation으로 쓰면 regularization이 좋아진다 [@He2016b].

> **핵심** ResNet은 basic block(3×3 둘)이나 bottleneck block(1×1, 3×3, 1×1)을 stage마다 쌓는다. stage가 바뀌는 block은 stride 2로 해상도를 반으로 줄이고 channel을 두 배로 늘리며, shortcut은 1×1 projection이나 0 채우기로 shape를 맞춘다. 끝은 global average pooling과 fully connected layer 하나다. pre-activation block은 BN과 ReLU를 weight layer 앞으로 옮겨 덧셈 뒤를 identity로 둔다.

## 6. 가벼운 CNN block

### 6.1 「channel마다」의 두 뜻

[5.1장 §3](05-01-cnn.md#3-channel과-feature-map)의 보통 convolution에서 출력 channel 하나의 filter는 `(C_in, k, k)`로 입력 channel을 모두 보고 더했다. 「channel마다 filter」는 출력 channel마다 filter 하나라는 뜻이었다. 다른 뜻의 「channel마다」가 있다. depthwise convolution은 입력 channel마다 filter 하나를 따로 건다 [@Howard2017]. 입력 channel $c$의 출력은 입력 channel $c$만 보고, 다른 channel과 섞지 않는다.

PyTorch에서는 `nn.Conv2d`의 `groups`로 이것을 정한다. `groups`는 입력과 출력의 연결을 정하며, `in_channels`와 `out_channels`는 모두 `groups`로 나누어떨어져야 한다 [@PyTorch2026]. `groups=1`이면 모든 입력이 모든 출력으로 convolution되고, `groups=2`이면 입력 channel 절반씩을 보는 conv layer 두 개를 나란히 둔 뒤 출력을 이어 붙인 것과 같다 [@PyTorch2026]. `groups=in_channels`이면 입력 channel마다 자기 filter 묶음(크기 `out_channels/in_channels`)으로 convolution된다 [@PyTorch2026]. `groups == in_channels`이고 `out_channels`가 `in_channels`의 $K$배이면 이 연산을 depthwise convolution이라고도 한다 [@PyTorch2026]. weight shape는 `(out_channels, in_channels/groups, kernel_size[0], kernel_size[1])`이다 [@PyTorch2026]. 그래서 `groups=C`인 `Conv2d(C, C, 3)`의 weight는 `(C, 1, 3, 3)`이다.

### 6.2 depthwise separable convolution

Howard 등은 보통 convolution이 입력을 거르는 일(filtering)과 거른 값을 섞어 새 출력을 만드는 일(combining)을 한 번에 한다고 본다. depthwise separable convolution은 이 두 일을 layer 둘로 나눠 계산과 모델 크기를 크게 줄인다 [@Howard2017]. 보통 convolution을 depthwise convolution과 pointwise convolution(1×1)으로 나눈 것이다 [@Howard2017]. depthwise convolution은 입력 channel을 거르기만 하고 합치지 않으므로, 1×1 convolution으로 그 출력의 linear combination(선형 결합)을 만드는 layer가 더 필요하다 [@Howard2017]. Sandler 등도 pointwise convolution이 입력 channel의 linear combination으로 새 feature를 만든다고 쓴다 [@Sandler2018]. §2.3의 1×1 convolution이 여기서 합치는 일을 맡는다.

**parameter 수.** Howard 등의 기호로 입력 channel이 $M$, 출력 channel이 $N$, kernel이 $D_K \times D_K$다. 이 책의 기호로는 $M$이 $C_{\text{in}}$, $N$이 $C_{\text{out}}$, $D_K$가 $k$이고([5.1장 §3](05-01-cnn.md#3-channel과-feature-map)), 아래 곱셈 수의 $D_F \times D_F$는 $H_{\text{out}} \times W_{\text{out}}$이다([5.1장 §4.4](05-01-cnn.md#44-곱셈-수)). 보통 convolutional layer의 kernel은 $D_K \times D_K \times M \times N$이다 [@Howard2017]. depthwise convolution의 kernel은 $D_K \times D_K \times M$이다 [@Howard2017]. 여기에 pointwise의 $M \times N$을 더하면, bias를 빼고 다음과 같다.

$$\underbrace{D_K^2 M N}_{\text{보통}} \quad\text{대}\quad \underbrace{D_K^2 M + M N}_{\text{depthwise + pointwise}}$$

**곱셈 수.** 출력 feature map이 입력과 같은 $D_F \times D_F$ 크기라고 하자. 보통 convolution의 계산 비용은 $D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F$이다 [@Howard2017]. depthwise convolution은 $D_K \cdot D_K \cdot M \cdot D_F \cdot D_F$이다 [@Howard2017]. depthwise separable convolution의 비용은 둘을 더한 $D_K \cdot D_K \cdot M \cdot D_F \cdot D_F$ $+ M \cdot N \cdot D_F \cdot D_F$이고, 보통 convolution에 대한 비는 다음과 같다 [@Howard2017].

$$\frac{D_K^2 M D_F^2 + M N D_F^2}{D_K^2 M N D_F^2} = \frac{1}{N} + \frac{1}{D_K^2}$$

이 책의 기호로 쓰면 $1/C_{\text{out}} + 1/k^2$이다. $D_F^2$가 위아래에서 지워지므로 parameter 수의 비도 같다. $M = N = 64$, $D_K = 3$이면 다음과 같다.

- 보통: $9 \cdot 64 \cdot 64 = 36{,}864$개
- depthwise separable: $9 \cdot 64 + 64 \cdot 64$ $= 576 + 4{,}096$ $= 4{,}672$개
- 비: $1/64 + 1/9$ $= 0.0156 + 0.1111$ $= 0.1267$, 곧 7.89분의 1

PyTorch로 확인하고, depthwise convolution을 입력 channel마다 따로 건 `F.conv2d`와 비교한다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
C, k = 64, 3
full = nn.Conv2d(C, C, k, padding=1, bias=False)         # 보통 convolution
dw = nn.Conv2d(C, C, k, padding=1, groups=C, bias=False) # depthwise: 입력 channel마다 filter 하나
pw = nn.Conv2d(C, C, 1, bias=False)                      # pointwise: 1×1 convolution
n = lambda m: sum(p.numel() for p in m.parameters())
print(tuple(full.weight.shape), tuple(dw.weight.shape), tuple(pw.weight.shape))
print(n(full), n(dw) + n(pw), round((n(dw) + n(pw)) / n(full), 4), round(1 / C + 1 / k**2, 4))
x = torch.randn(2, C, 14, 14)
mine = torch.cat([F.conv2d(x[:, c:c + 1], dw.weight[c:c + 1], padding=1) for c in range(C)], dim=1)
print((mine - dw(x)).abs().max().item(), tuple(pw(dw(x)).shape))
```

```text
(64, 64, 3, 3) (64, 1, 3, 3) (64, 64, 1, 1)
36864 4672 0.1267 0.1267
0.0 (2, 64, 14, 14)
```

depthwise의 weight는 `(64, 1, 3, 3)`으로, filter마다 입력 channel 하나만 본다. 보통 convolution의 `(64, 64, 3, 3)`과 비교하면 둘째 축이 64에서 1로 줄었다. parameter 수 4,672와 비 0.1267이 손 계산과 같다. 입력 channel 하나씩을 떼어 `F.conv2d`로 건 결과를 이어 붙이면 `groups=C`와 정확히 같았다(최대 차이 0.0). 14×14에서 곱셈 수는 보통 7,225,344번, depthwise 112,896번과 pointwise 802,816번을 더해 915,712번이다. 곱셈의 87.7%가 pointwise에 있다. Howard 등도 MobileNet이 계산 시간의 95%를 1×1 convolution에 쓰고 parameter의 75%도 거기 있으며, 나머지 parameter는 거의 fully connected layer에 있다고 쓴다 [@Howard2017].

Howard 등에 따르면 MobileNet의 3×3 depthwise separable convolution은 보통 convolution보다 계산이 8~9배 적고 accuracy는 조금만 줄어든다 [@Howard2017]. 이 비교는 그 논문의 ImageNet 실험이다. Sandler 등은 kernel $k$, 출력 channel $d_j$일 때 정확히는 $k^2 d_j/(k^2 + d_j)$배 줄어든다고 쓴다 [@Sandler2018]. $k = 3$, $d_j = 64$를 넣으면 $576/73 = 7.89$로 위의 비와 같다. MobileNet은 depthwise와 pointwise 두 layer 모두에 BN과 ReLU를 쓴다 [@Howard2017]. 첫 layer만 보통 convolution이고 나머지는 depthwise separable이다 [@Howard2017]. downsampling은 첫 layer와 depthwise convolution의 stride로 하고, 끝은 average pooling 뒤 fully connected layer다 [@Howard2017]. depthwise와 pointwise를 따로 세면 28층이다 [@Howard2017].

### 6.3 inverted residual

Sandler 등의 MobileNetV2는 shortcut connection이 얇은 bottleneck layer 사이에 있는 inverted residual 구조다 [@Sandler2018]. inverted residual with linear bottleneck은 저차원 입력을 고차원으로 넓히고, depthwise convolution으로 거른 뒤, linear convolution으로 저차원에 다시 projection한다 [@Sandler2018]. block은 크기 $H \times W$, channel $d'$인 입력을 1×1 conv와 non-linearity로 $t d'$ channel로 넓히고, 3×3 depthwise(stride $s$)와 non-linearity를 거쳐, linear 1×1 conv로 $d''$ channel을 낸다 [@Sandler2018]. $t$는 expansion factor다. 마지막 1×1에는 non-linearity가 없다. 저자들은 좁은 layer에서 non-linearity를 빼야 표현력이 유지된다고 보고했다 [@Sandler2018]. kernel은 늘 3×3이다 [@Sandler2018].

§5.4의 bottleneck block과 비교하면 이름의 뜻이 보인다. classical residual은 channel이 많은 layer끼리 잇고, inverted residual은 bottleneck끼리 잇는다 [@Sandler2018]. bottleneck에 필요한 정보가 다 있고 넓히는 layer는 구현의 세부라는 직관에서, shortcut을 bottleneck 사이에 바로 둔다 [@Sandler2018]. shortcut을 넣는 동기는 classical residual과 같이 gradient가 여러 layer를 건너 전해지는 능력을 높이려는 것이다 [@Sandler2018]. inverted 설계는 메모리 효율이 훨씬 좋고 실험에서 조금 더 낫다 [@Sandler2018]. expansion factor $t$가 1보다 작으면 classical residual convolutional block이 되고, 저자들은 1보다 큰 값이 가장 유용하다고 보였다 [@Sandler2018]. 주요 실험의 expansion factor는 6으로, 64 channel 입력·128 channel 출력이면 가운데 layer는 384 channel이다 [@Sandler2018].

덧셈은 두 tensor의 shape가 같아야 하므로, shortcut을 그대로 더할 수 있는 것은 stride 1이고 입력과 출력 channel이 같은 block이다. MobileNetV2의 표에서 같은 block을 $n$번 반복하는 각 줄은 첫 layer만 stride $s$이고 나머지는 stride 1이다 [@Sandler2018].

**셈.** 크기 $H \times W$, expansion factor $t$, kernel $k$, 입력 $d'$·출력 $d''$ channel인 block의 multiply-add 수는 $H \cdot W \cdot d' \cdot t(d' + k^2 + d'')$이다 [@Sandler2018]. 14×14, $d' = d'' = 64$, $t = 6$, $k = 3$을 넣는다.

$$14 \cdot 14 \cdot 64 \cdot 6 \cdot (64 + 9 + 64) = 10{,}311{,}168$$

parameter는 bias와 BN을 빼고 $64 \cdot 384 + 384 \cdot 9 + 384 \cdot 64$ $= 24{,}576 + 3{,}456 + 24{,}576$ $= 52{,}608$개다. `count_params.py`가 layer마다 센 곱셈 수도 10,311,168번으로 식과 같았다. 같은 14×14에서 64 channel의 basic block은 weight 73,728개에 곱셈 14,450,688번이다. inverted residual은 가운데를 여섯 배로 넓혔는데도 basic block보다 parameter와 곱셈이 적다. 넓힌 쪽의 3×3이 depthwise라서다.

이 장은 가벼운 block의 셈까지만 한다. 어느 block이 같은 계산에서 더 높은 accuracy를 내는지는 비교하지 않았다. classification head(끝에서 class 점수를 내는 global average pooling과 fully connected layer)를 뗀 stage 묶음을 다른 task의 feature를 뽑는 데 쓸 때 backbone이라 부르고, backbone·neck·head는 [6.4장](../part06-computer-vision/06-04-backbone-neck-head.md#1-세-부품)에서 본다. 모델을 줄이는 다른 방법은 13.1장에서, 문제에 맞춰 backbone을 고르는 일은 14.4장에서 본다.

> **핵심** 보통 convolution의 filter는 입력 channel을 모두 보고, depthwise convolution(`groups=C`)은 입력 channel마다 따로 건다. depthwise separable convolution은 depthwise로 거르고 1×1 pointwise로 합쳐, parameter와 곱셈을 $1/N + 1/D_K^2$배로 줄인다. inverted residual은 1×1로 넓히고 depthwise로 거른 뒤 linear 1×1로 줄이며, 좁은 쪽끼리 shortcut으로 잇는다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| degradation과 overfitting | overfitting은 training error가 낮은데 test set의 error가 높은 것이다. degradation은 깊은 모델의 training error부터 얕은 모델보다 높은 것이다(§3.1) |
| residual connection·shortcut connection·skip connection | 이 장은 셋을 같은 덧셈 연결로 쓴다. He 등의 첫 논문은 shortcut connection, 후속 논문은 identity skip connection이라 쓴다. residual은 연결이 아니라 $\mathcal{F}$가 맞추는 $\mathcal{H}(\mathbf{x}) - \mathbf{x}$를 가리킨다(§4.1) |
| identity shortcut과 projection shortcut | identity는 입력을 그대로 더하고 parameter가 없다. projection은 shape가 바뀔 때 1×1 convolution(stride 2)으로 맞춘다. 0으로 채워 맞추는 option A도 parameter가 없다(§5.2) |
| 회귀의 residual과 residual block | [3.2장 §4.1](../part03-ml-basics/03-02-build-linear-regression.md#41-chain-rule로-유도하기)의 residual은 예측과 정답의 차이다. residual block의 residual은 block이 학습하는 $\mathcal{F}(\mathbf{x}) = \mathcal{H}(\mathbf{x}) - \mathbf{x}$다 |
| pre-activation 두 뜻 | [4.2장 §2](../part04-deep-learning/04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 pre-activation은 activation function에 넣기 전의 값 $\mathbf{z}$다. §5.5의 pre-activation은 BN과 ReLU를 weight layer 앞에 두는 block 구성이다 |
| ResNet-50의 「50」 | weight를 가진 layer 수다. conv1, bottleneck block 16개의 convolution 48개, fully connected layer 1개를 세고, projection shortcut은 세지 않는다(§5.4) |
| bottleneck block과 inverted residual | bottleneck block은 넓은 입력을 1×1로 좁혔다가 되돌리고, 넓은 쪽끼리 shortcut으로 잇는다. inverted residual은 좁은 입력을 넓혔다가 좁히고, 좁은 쪽끼리 잇는다. 가운데 3×3이 bottleneck에서는 보통 convolution, inverted residual에서는 depthwise다(§5.4, §6.3) |
| 곱셈 수와 FLOPs | He 등이 FLOPs로 적는 값은 multiply-add 수다. 곱셈 하나마다 덧셈 하나가 쌍을 이루므로 이 장의 곱셈 수와 같은 것을 센다. Howard 등·Sandler 등의 계산 비용도 multiply-add로 센다. 계산량의 이름과 세는 관례는 14.1장에서 본다 |

> **표준과 관례** 같은 이름의 ResNet이라도 block 안의 세부를 어떻게 정하느냐에 따라 수치가 달라진다. 곱셈 수는 bottleneck block의 stride 2 자리에 따라(§5.3), parameter 수는 shortcut의 option에 따라(§5.2) 달라진다. 같은 이름의 모델이라도 수치를 비교할 때는 구성을 함께 확인한다.

## 정리

- ILSVRC의 CNN은 8층(Krizhevsky 등)에서 16~19층(VGG), 152층(ResNet)으로 깊어졌다. 대회 error rate는 ensemble 여부와 평가 set이 달라 그대로 비교하지 않는다.
- VGG는 3×3 convolution(stride 1, padding 1)만 쌓고 2×2 max pooling으로 해상도를 반으로 줄일 때마다 channel을 두 배로 늘린다(512에서 멈춘다). 3×3 세 층은 7×7 한 층보다 weight가 적고 ReLU가 많다($27C^2$ 대 $49C^2$). VGG-16의 parameter 138,357,544개 가운데 89.4%가 fully connected layer에 있다. 1×1 convolution은 위치마다 같은 linear layer이고, global average pooling은 parameter 없이 feature map마다 평균을 낸다.
- degradation은 깊은 plain network의 training error가 얕은 것보다 높아지는 optimization의 문제다. MNIST의 작은 실험에서 마지막 epoch training loss가 plain-20 0.6768, plain-8 0.3515, residual-20 0.2744였고, 두 가설이 다섯 seed 모두에서 성립했다.
- residual block $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$의 Jacobian은 덧셈 뒤 activation function이 없으면 $\mathbf{I} + \partial\mathcal{F}/\partial\mathbf{x}$이고, 여러 block을 지나도 weight를 거치지 않는 항이 남는다. 덧셈 뒤에 ReLU가 있으면 이 식은 근사이고, shortcut이 projection이면 엄밀히 성립하지 않는다. BN이 없는 학습 전 측정에서 block 1과 block 9의 gradient norm 비는 plain-20이 $3.5 \times 10^{-7}$~$9.9 \times 10^{-7}$, residual-20이 0.824~0.955였다.
- ResNet은 basic block이나 bottleneck block을 stage마다 쌓고, stride 2 convolution으로 해상도를 줄이며, 끝을 global average pooling과 fully connected layer 하나로 마친다. 셈으로 ResNet-18/34/50의 parameter는 11,689,512개, 21,797,672개, 25,557,032개였다. pre-activation block은 덧셈 뒤를 비워 §4의 식을 그대로 성립하게 한다.
- depthwise separable convolution은 depthwise(`groups=C`)와 1×1 pointwise로 나눠 parameter와 곱셈을 출력 channel 수 $C_{\text{out}}$과 kernel 크기 $k$로 $1/C_{\text{out}} + 1/k^2$배로 줄인다. channel 64, 3×3에서 36,864개가 4,672개가 되었다. inverted residual은 좁게-넓게-좁게 짜고 좁은 쪽끼리 shortcut으로 잇는다.

## 확인 문제

1. 입력·출력 channel이 모두 64인 3×3 convolution 두 층과 5×5 convolution 한 층의 weight 수(bias 제외)는 각각 얼마인가? receptive field는 어떻게 다른가?
2. basic block의 입력이 `(B, 64, 56, 56)`이고 출력이 `(B, 128, 28, 28)`이다. shortcut을 어떻게 만들어야 하나? projection shortcut이면 weight는 몇 개인가?
3. 덧셈 뒤에 activation function이 없는 residual block 두 개를 이었다. $\mathbf{x}_0$에서 $\mathbf{x}_2$까지의 Jacobian을 쓰고, 그 식이 성립하려면 무엇이 필요한지 말하라.
4. 56층 plain network의 test set error가 20층보다 높다. 이것을 overfitting이 아니라 degradation이라고 말하려면 무엇을 확인해야 하나?
5. 입력·출력 channel이 모두 64이고 kernel이 3×3일 때, 보통 convolution과 depthwise separable convolution의 parameter 수(bias 제외)는 각각 얼마인가?

<details>
<summary>답</summary>

1. 3×3 두 층은 $2 \cdot 9 \cdot 64^2$ $= 73{,}728$개, 5×5 한 층은 $25 \cdot 64^2$ $= 102{,}400$개다. receptive field는 둘 다 5×5로 같다. 3×3 두 층은 그 사이에 ReLU가 하나 더 들어간다.
2. 해상도가 반이 되고 channel이 두 배가 되므로 입력을 그대로 더할 수 없다. 1×1 convolution(64 → 128, stride 2)으로 projection하거나(option B), stride 2로 줄인 뒤 늘어난 channel을 0으로 채운다(option A). projection의 weight는 $64 \cdot 128 = 8{,}192$개이고, 뒤에 BN을 두면 $\gamma$·$\beta$ 256개가 더해진다.
3. 다음과 같다.

    $$\frac{\partial \mathbf{x}_2}{\partial \mathbf{x}_0} = \mathbf{I} + \mathbf{J}_0 + \mathbf{J}_1 + \mathbf{J}_1\mathbf{J}_0$$

    $\mathbf{J}_i$는 block $i$의 residual branch의 Jacobian이다. shortcut이 identity이고(shape가 바뀌지 않고) 덧셈 뒤에 activation function이 없어야 한다. 덧셈 뒤에 ReLU가 있으면 각 block의 괄호 앞에 ReLU의 derivative를 담은 대각 matrix $\mathbf{D}$가 곱해진다(§4.2).
4. training error를 본다. 깊은 모델의 training error가 얕은 모델보다 낮은데 test set의 error만 높으면 overfitting 쪽이다. 깊은 모델의 training error부터 높으면 degradation이다. He 등의 CIFAR-10 그림에서 56층 plain network는 training error도 더 높았다.
5. 보통 convolution은 $9 \cdot 64 \cdot 64 = 36{,}864$개다. depthwise separable은 $9 \cdot 64 + 64 \cdot 64$ $= 4{,}672$개다. 비는 $1/64 + 1/9 \approx 0.127$이다.

</details>

## 더 읽을거리

- [@He2016] degradation problem, residual learning의 동기, ImageNet·CIFAR-10의 plain과 ResNet 비교, bottleneck block과 ResNet 구성(Table 1)을 다룬다
- [@He2016b] Residual Unit의 일반형과 gradient 식, shortcut과 activation function의 자리를 바꾼 실험, pre-activation block을 다룬다
- [@Simonyan2015] 3×3 convolution을 쌓는 설계, 구성 A~E와 depth에 따른 결과를 보인다
- [@Lin2013] channel 사이를 섞는 parametric pooling이 1×1 convolution과 같다는 관찰과 global average pooling을 내놓았다
- [@Howard2017] depthwise separable convolution의 계산 비용과 MobileNet 구조를 다룬다
- [@Sandler2018] inverted residual과 linear bottleneck, 그 계산 비용을 다룬다
- [@Veit2016] residual network를 짧은 path들의 모음으로 보는 해석과 layer를 빼는 실험을 보인다
