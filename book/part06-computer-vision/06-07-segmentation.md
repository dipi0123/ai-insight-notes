# 6.7 image segmentation

> **수준** L3 · **선수** [6.5 object detection I: box·IoU·anchor·NMS](06-05-detection-classic.md) · **이 장의 질문** semantic·instance·panoptic 분할은 어떻게 다른가? semantic segmentation 모델은 픽셀마다 class를 어떻게 내나? Mask R-CNN과 SAM은 mask를 어떻게 내나?

## 한눈에

- segmentation(분할)의 세 task(과제)는 출력 tensor(텐서)가 다르다. semantic segmentation(의미론적 분할)은 픽셀마다 class(클래스) 번호 하나인 `(H, W)` map, instance segmentation(인스턴스 분할)은 물체마다 mask(마스크) 하나인 `(N, H, W)`와 class 목록, panoptic segmentation(파놉틱 분할)은 픽셀마다 class와 물체 번호를 함께 적은 `(H, W)` map을 낸다. 셀 수 있는 물체의 class를 things, 잔디·하늘처럼 셀 수 없는 영역의 class를 stuff라 부르고, panoptic은 things에만 물체 번호를 준다.
- semantic segmentation 모델은 classification(분류) network의 fully connected layer(완전 연결 층)를 convolution(합성곱)으로 바꿔 위치마다 class 점수를 내고, 줄어든 해상도를 upsampling(업샘플링)으로 되돌린다. 이것이 fully convolutional network(FCN)다. 거친 출력을 다듬으려고 얕은 layer(층)를 잇는 skip을 두고, U-Net은 같은 해상도의 encoder(인코더) feature(특징)를 decoder(디코더)에 이어 붙인다. 학습은 픽셀마다의 cross-entropy(교차 엔트로피)다.
- 이 장의 합성 도형에서 작은 backbone(백본)을 encoder로 쓰고 decoder 세 조건을 300 step 학습해 재면, nearest upsampling에 skip을 둔 decoder가 skip 없는 decoder보다 물체 3 class의 intersection over union(IoU)을 평균한 mean intersection over union(mIoU)이 높은 seed(시드)가 다섯 중 넷이었다. transposed convolution decoder는 다섯 seed 중 둘에서 삼각형을 거의 내지 못해 결과가 가장 크게 흔들렸다. 세 조건 모두 loss(손실)가 아직 줄고 있던 덜 학습된 상태의 비교다.
- Mask R-CNN은 Faster R-CNN의 region of interest(RoI, 관심 영역)마다 작은 FCN으로 class마다 $m \times m$ mask를 내고, bounding box(경계 상자) head가 고른 class의 mask 하나만 쓴다. RoI의 feature는 좌표를 반올림하지 않고 bilinear interpolation(쌍선형 보간)으로 읽는 RoIAlign으로 뽑는다. stride 16에서 RoI pooling의 반올림은 box 경계를 최대 8픽셀 옮긴다.
- SAM은 image encoder가 이미지마다 한 번 만든 embedding(임베딩)과, 점·box prompt(프롬프트)를 나타낸 token(토큰)을 mask decoder의 두 방향 cross-attention으로 섞는다. mask prompt는 token이 되지 않고, convolution으로 줄여 image embedding에 원소마다 더한다. 마지막에 output token 하나가 길이 32의 vector(벡터)가 되어 키운 image embedding과 위치마다 dot product(내적)를 해 mask 하나를 낸다. prompt가 모호하면 mask 셋과 예측 IoU를 내고, class 이름은 내지 않는다.

## 1. 세 task와 출력

### 1.1 세 출력 tensor

[1.2장 §5](../part01-big-picture/01-02-naming-axes.md#5-task별-출력-classificationdetectionsegmentation)에서 세 segmentation을 한 줄씩 보았다. semantic segmentation은 픽셀마다 class를 주고 같은 class의 물체끼리는 구별하지 않으며, instance segmentation은 물체마다 mask와 class를, panoptic segmentation은 둘을 합쳐 모든 픽셀에 class를 매기고 셀 수 있는 물체에는 번호까지 매긴다. 이 장은 세 출력이 코드에서 어떤 tensor인지부터 정한다. 6.4장부터 쓰는 합성 도형([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형))은 이미지마다 세 출력의 정답을 모두 낸다.

| task | 출력 | shape와 dtype(데이터 타입) | 합성 도형의 약속 |
|---|---|---|---|
| semantic segmentation | semantic map | `(H, W)` int64 | 0 배경, 물체는 label(라벨) + 1 |
| instance segmentation | mask 목록과 class 목록 | masks `(N, H, W)` bool, labels `(N,)` int64 | 보이는 픽셀만 True |
| panoptic segmentation | panoptic map | `(H, W)` int64 | 0 배경, 물체는 $(\text{label} + 1) \times 1000 + j$ |

$N$은 이미지 안 물체 수이고, $j$는 그 이미지에서 물체의 번호(1부터)다. 모델이 내는 것도 같은 꼴이다. semantic segmentation 모델은 픽셀마다 class 점수인 logit(로짓) `(B, K + 1, H, W)`를 내고, 픽셀마다 점수가 가장 큰 class를 골라 `(B, H, W)` map을 만든다. $K$는 물체 class 수이고 $K + 1$은 배경을 더한 수다. instance segmentation 모델은 [6.5장 §1.1](06-05-detection-classic.md#11-고정-크기-출력에서-길이가-다른-목록으로)의 검출 목록에 물체마다 mask를 하나씩 더해 낸다.

![세 segmentation의 출력](../figures/06-07-outputs.svg)

그림: test(데이터 seed 63)의 한 장이다. semantic map은 같은 class의 원 셋을 같은 색으로 칠해 서로 구별하지 않는다. instance mask는 물체 여섯을 따로 칠했지만 배경에는 아무것도 적지 않는다. panoptic map은 모든 픽셀에 값이 있고, 원 셋은 2002·2005·2006처럼 class는 같고 번호가 다르다.

### 1.2 things와 stuff

panoptic segmentation은 셀 수 있는 것과 셀 수 없는 것을 나눈다. Kirillov 등은 사람·동물·도구처럼 셀 수 있는 물체를 things라 부른다 [@Kirillov2019]. 잔디·하늘·도로처럼 질감이나 재질이 비슷하고 형태가 정해지지 않은 영역은 stuff다 [@Kirillov2019]. panoptic segmentation은 픽셀 $i$마다 semantic class $l_i$와 instance 번호 $z_i$의 쌍 $(l_i, z_i)$를 정한다 [@Kirillov2019]. stuff 픽셀에서는 instance 번호가 뜻이 없어 같은 class의 픽셀이 모두 한 덩어리이고, things 픽셀에서는 $(l_i, z_i)$가 같은 픽셀끼리 한 물체다 [@Kirillov2019]. 모호하거나 class 목록 밖인 픽셀에는 void label을 줄 수 있다 [@Kirillov2019].

어느 class를 stuff로, 어느 class를 things로 할지는 dataset(데이터셋)을 만드는 쪽이 정한다 [@Kirillov2019]. 이 부의 합성 도형은 배경이 stuff 한 class이고, 정사각형·원·삼각형이 things다. semantic segmentation은 thing class도 stuff처럼 다루는 task다 [@Kirillov2019]. 그래서 정답에 instance가 없거나 모든 class가 stuff이면 panoptic 형식은 semantic 형식과 같아진다 [@Kirillov2019].

instance segmentation과 panoptic segmentation은 겹침에서도 다르다. instance segmentation은 segment끼리 겹쳐도 되지만, panoptic segmentation은 픽셀마다 semantic label 하나와 instance 번호 하나만 주므로 정의상 겹칠 수 없다 [@Kirillov2019]. COCO의 instance segmentation 정답 주석에도 겹침이 있다 [@Kirillov2019]. panoptic segmentation은 semantic segmentation처럼 segment마다 confidence score(신뢰도 점수)를 요구하지 않는다는 점도 instance segmentation과 다르다 [@Kirillov2019].

### 1.3 확인: 서로 바꾸기

instance 목록에서 두 map을 만들고, panoptic map에서 instance 목록을 되살려 본다. 물체 둘은 같은 class(정사각형)이고 옆으로 맞닿아 있다.

```python
import torch

masks = torch.zeros(2, 6, 6, dtype=torch.bool)               # instance 목록: 물체 2개의 mask (N, H, W)
masks[0, 1:4, 0:3] = True                                    # 물체 1: 정사각형(label 0)
masks[1, 2:5, 3:6] = True                                    # 물체 2: 정사각형(label 0), 물체 1과 맞닿는다
labels = torch.tensor([0, 0])                                # (N,) int64
semantic = torch.zeros(6, 6, dtype=torch.int64)              # (H, W), 0은 배경
panoptic = torch.zeros(6, 6, dtype=torch.int64)
for j, (m, c) in enumerate(zip(masks, labels), start=1):
    semantic[m] = c + 1                                      # class만 적는다
    panoptic[m] = (c + 1) * 1000 + j                         # class와 물체 번호를 함께 적는다
print(semantic)
print(panoptic)
ids = [v for v in panoptic.unique().tolist() if v != 0]      # panoptic map에서 instance 목록 되살리기
print(ids, [v // 1000 - 1 for v in ids], torch.equal(torch.stack([panoptic == v for v in ids]), masks))
print(torch.equal(panoptic // 1000, semantic))               # panoptic map → semantic map
```

```text
tensor([[0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 0, 0]])
tensor([[   0,    0,    0,    0,    0,    0],
        [1001, 1001, 1001,    0,    0,    0],
        [1001, 1001, 1001, 1002, 1002, 1002],
        [1001, 1001, 1001, 1002, 1002, 1002],
        [   0,    0,    0, 1002, 1002, 1002],
        [   0,    0,    0,    0,    0,    0]])
[1001, 1002] [0, 0] True
True
```

semantic map에서 두 정사각형은 값 1인 한 덩어리가 되어, 어디까지가 물체 1인지 알 수 없다. semantic map만으로는 맞닿은 같은 class 물체를 셀 수 없다. panoptic map은 1001과 1002로 둘을 가르므로, 1000으로 나눈 몫으로 class를, 값마다 모은 픽셀로 mask를 되살린다. 겹침이 없는 이 예에서는 instance 목록과 panoptic map이 같은 정보를 담고, semantic map은 panoptic map에서 몫만 남긴 것이다. instance 출력은 서로 겹치는 mask와 mask마다의 confidence score도 담을 수 있어서, 그런 출력을 panoptic map으로 바꾸면 그 정보를 잃는다(§1.2) [@Kirillov2019]. 이 장의 [`formats.py`](../code/part06/06-07-segmentation/README.md)로 train 4,000장 전부를 같은 방법으로 바꾸면, instance 목록으로 만든 두 map이 `shapes.py`의 map과 4,000장 모두 같았고 panoptic map에서 되살린 instance 목록과 semantic map도 4,000장 모두 원래와 같았다. instance mask가 서로 겹치는 이미지는 없었다. 합성 도형은 가려지고 남은 픽셀만 mask로 두기 때문이다.

> **표준과 관례** class 번호에 1000을 곱하고 물체 번호를 더하는 방식은 이 책의 약속이다. Cityscapes의 도구도 비슷한 꼴을 쓴다. instance 이미지의 픽셀 값을 1000으로 나눈 몫이 class ID, 나머지가 instance ID다 [@Cityscapes2026]. car의 class ID가 26이면 개별 car는 26000, 26001, 26002…를 받고, 하나하나 구분하지 못한 car 무리는 26을 받는다 [@Cityscapes2026]. instance 주석이 없는 class는 원래 class ID 그대로다(예: building은 11) [@Cityscapes2026]. 번호가 0부터인지 1부터인지, 무리를 어떻게 적는지가 이 책과 다르므로 dataset을 바꿀 때는 그 도구의 규칙을 확인한다.

> **핵심** semantic map은 `(H, W)`의 class 번호, instance 출력은 `(N, H, W)` mask와 `(N,)` class, panoptic map은 `(H, W)`에 class와 물체 번호를 함께 적는다. things는 셀 수 있는 물체, stuff는 셀 수 없는 영역이고, panoptic은 things에만 번호를 준다.

## 2. 픽셀마다 분류: FCN과 U-Net

semantic segmentation 모델은 픽셀마다 class를 어떻게 낼까. [6.4장 §3.1](06-04-backbone-neck-head.md#31-head는-shape만-약속한다)에서 backbone의 $C_3$ 위에 1×1 convolution과 8배 interpolation을 달아 `(B, K + 1, 64, 64)`를 냈다. 이 절은 그 head를 FCN과 U-Net의 생각으로 다듬는다.

### 2.1 fully connected layer를 convolution으로

VGG처럼 마지막 feature map을 펴서 fully connected layer에 넣는 classification network는 정해진 크기의 입력만 받는다. [5.2장 §2.3](../part05-architectures/05-02-vgg-resnet.md#23-11-convolution과-global-average-pooling)의 global average pooling(전역 평균 풀링)으로 끝나는 network는 크기가 다른 입력도 받지만, 이미지마다 답을 하나만 낸다. Long 등은 fully connected layer를 입력 영역 전체를 덮는 kernel(커널)의 convolution으로 볼 수 있다고 지적한다 [@Long2015]. 그렇게 바꾸면 network가 어떤 크기의 입력이든 받아 classification map을 내는 fully convolutional network가 된다 [@Long2015]. fully convolutional의 뜻은 [6.4장 §4.3](06-04-backbone-neck-head.md#43-fpn의-세-경로)에서 보았다.

```python
import torch
from torch import nn

torch.manual_seed(0)
fc = nn.Linear(8 * 4 * 4, 3)                                 # 4×4 feature map 전체(C·h·w = 128)를 받아 class 3개
conv = nn.Conv2d(8, 3, kernel_size=4)                        # 같은 weight를 입력 영역 전체를 덮는 4×4 kernel로
with torch.no_grad():
    conv.weight.copy_(fc.weight.view(3, 8, 4, 4))
    conv.bias.copy_(fc.bias)
x = torch.randn(1, 8, 4, 4)
print(fc(x.flatten(1)).detach(), conv(x).flatten(1).detach())   # 같은 계산이다
big = torch.randn(1, 8, 7, 9)                                # 더 큰 입력: fc는 받지 못한다
print(tuple(conv(big).shape))                                # 위치마다 class 점수의 map
```

```text
tensor([[0.0457, 0.5903, 0.4756]]) tensor([[0.0457, 0.5903, 0.4756]])
(1, 3, 4, 6)
```

`nn.Linear`의 weight(가중치) `(3, 128)`을 `(3, 8, 4, 4)`로 접어 4×4 kernel에 넣으면 4×4 입력에서 두 layer의 출력이 같다. 7×9 입력을 넣으면 `nn.Linear`는 받지 못하지만 convolution은 4×4 창을 옮겨 가며 위치 $4 \times 6$개에서 class 점수를 낸다. 크기는 [5.1장 §4.3](../part05-architectures/05-01-cnn.md#43-출력-크기-식)의 식대로 $(7 - 4 + 1) \times (9 - 4 + 1)$이다. Long 등의 그림 2도 이렇게 바꾼 classification network가 고양이 사진에서 class 점수의 heatmap을 내는 모습이다 [@Long2015].

이 map은 입력보다 거칠다. 바꾼 network의 출력은 subsampling 때문에 해상도가 줄고, 줄어드는 배율은 출력 칸 receptive field(수용 영역)의 픽셀 stride와 같다 [@Long2015]. 이 stride는 [6.3장 §4.4](06-03-vit-swin.md#44-patch-merging과-stage)에서 본 대로 이웃한 두 출력 칸이 입력에서 몇 픽셀 간격으로 놓이는지, 곧 두 칸의 receptive field가 서로 몇 픽셀 떨어져 있는지다. Chen 등은 DCNN(deep convolutional neural network, 깊은 합성곱 신경망)에서 max pooling(최대 풀링)과 stride를 반복하면 feature map의 해상도가 각 방향으로 보통 32배 줄어든다고 쓴다 [@Chen2018]. VGG16 기반 FCN에서는 마지막 예측 layer의 stride 32픽셀이 키운 출력의 세부를 제한한다 [@Long2015]. 32×32 픽셀마다 점수가 하나뿐이라, 그보다 작은 모양(가는 부분, 모서리, 작은 물체)은 키운 map에 잘 나타나지 않는다.

### 2.2 해상도를 되돌리는 upsampling

거친 map을 입력 크기로 되돌리는 것이 upsampling이다. [5.1장 §4.5](../part05-architectures/05-01-cnn.md#45-transposed-convolution과-upsampling-심화)에서 parameter(파라미터) 없는 interpolation과 weight를 배우는 transposed convolution을 보았다. FCN 논문은 둘을 모두 쓴다.

Long 등은 배율 $f$의 upsampling을 입력 stride가 $1/f$인 convolution으로 보고, $f$가 정수이면 output stride가 $f$인 backwards convolution으로 upsampling한다 [@Long2015]. 이 연산을 deconvolution이라고도 부른다 [@Long2015]. convolution의 forward pass(순전파)와 backward pass(역전파)를 뒤바꾼 것이라 구현이 쉽다 [@Long2015]. 5.1장의 transposed convolution과 같은 연산이다. PyTorch 문서도 `nn.ConvTranspose2d`를 deconvolution이라고도 부르지만 실제 deconvolution 연산은 아니라고 적는다 [@PyTorch2026l]. 그 filter는 bilinear upsampling처럼 고정할 필요 없이 학습할 수 있다 [@Long2015]. 다른 길은 interpolation이다. bilinear interpolation은 출력 하나를 가장 가까운 입력 네 개에서, 입력과 출력 칸의 상대 위치에만 의존하는 linear 사상으로 계산한다 [@Long2015]. Long 등의 실험은 마지막 deconvolution filter를 bilinear interpolation으로 고정하고, 중간 upsampling layer는 bilinear로 초기화한 뒤 학습한다 [@Long2015].

DeepLab은 다른 길을 고른다. 뒤의 §2.5에서 볼 atrous convolution으로 feature map의 밀도를 4배 높여 32픽셀이 아니라 8픽셀마다 feature를 계산하고, bilinear interpolation으로 8배 더 키워 원래 해상도로 되돌린다 [@Chen2018]. FCN식 deconvolution layer와 달리 학습할 parameter가 늘지 않는다 [@Chen2018]. Chen 등은 deconvolution layer가 해상도를 일부 되찾지만 메모리와 시간이 더 든다고 본다 [@Chen2018].

### 2.3 FCN의 skip: 32s·16s·8s

upsampling만으로는 잃은 세부가 돌아오지 않는다. stride 32의 map을 32배로 키워도 32픽셀 간격의 정보만 있다. Long 등은 이것을 풀려고 마지막 예측 layer를 stride가 더 촘촘한 아래 layer와 잇는 skip을 더한다 [@Long2015].

FCN-16s는 stride 16인 pool4 위에 1×1 convolution layer를 더해 class 예측을 하나 더 낸다 [@Long2015]. 이 예측을 conv7(convolution으로 바꾼 fc7, stride 32)의 예측을 2배 upsampling한 것과 더해서(summing) 합치고, 합친 stride 16의 예측을 다시 이미지 크기로 upsampling한다 [@Long2015]. 이 2배 upsampling은 bilinear interpolation으로 초기화하고 parameter를 학습하게 둔다 [@Long2015]. 예측을 더하기 대신 최댓값(max)으로 합치면 gradient(기울기)가 한쪽으로만 가는 switching 때문에 학습이 어려웠다 [@Long2015]. FCN-8s는 stride 8인 pool3의 예측을 pool4·conv7을 합친 예측의 2배 upsampling과 다시 합친다 [@Long2015]. FCN-32s는 FCN-VGG16을 stride가 드러나게 이름만 바꾼 것이고, 32s·16s·8s는 마지막 예측의 stride다 [@Long2015].

| 망 | 합치는 예측 | 마지막 예측의 stride | validation mean IU |
|---|---|---|---|
| FCN-32s | conv7 | 32 | 59.4 |
| FCN-16s | conv7 + pool4 | 16 | 62.4 [@Long2015] |
| FCN-8s | conv7 + pool4 + pool3 | 8 | 62.7 [@Long2015] |

조건은 VGG16 기반, PASCAL VOC 2011 segval의 부분집합이다(Long 등의 표 2). FCN-16s의 skip은 mean IU를 3.0 올려 62.4로 만들었으므로 [@Long2015], FCN-32s는 $62.4 - 3.0 = 59.4$다. FCN-8s는 62.7로 조금 더 올랐고, 그보다 낮은 layer를 더 합치는 것은 이득이 줄어 하지 않았다 [@Long2015]. mean IU(mean intersection over union, mIoU)는 class마다 정답 픽셀과 예측 픽셀의 IoU를 구해 평균한 값이고, [6.4장 §3.4](06-04-backbone-neck-head.md#34-측정-고정한-backbone-위의-새-head)에서 한 줄로 정의했다. 자세한 계산은 [6.8장](06-08-segmentation-evaluation.md#2-class별-iou와-miou)에서 본다.

FCN의 skip은 class 점수끼리 더한다. 얕은 layer의 feature를 그대로 넘기지 않고, 1×1 convolution으로 class 점수 map을 만든 뒤 더한다. 다음 U-Net은 feature map 자체를 넘긴다.

### 2.4 U-Net: 대칭 경로와 이어 붙이기

Ronneberger 등의 U-Net은 context를 잡는 contracting path와, 정확한 localization을 가능하게 하는 대칭의 expanding path로 이루어진다 [@Ronneberger2015]. FCN의 생각을 이어받아, contracting path의 고해상도 feature를 upsampling한 출력과 결합하고 뒤의 convolution layer가 이것을 바탕으로 더 정밀한 출력을 만든다 [@Ronneberger2015]. upsampling 쪽에도 feature channel(채널)을 많이 두어 context를 고해상도 layer로 전달하고, 그래서 expanding path가 contracting path와 거의 대칭인 U자 구조가 된다 [@Ronneberger2015]. 이 장의 말로는 contracting path가 encoder, expanding path가 decoder다.

원 논문의 층은 다음과 같다.

- **contracting path.** padding(패딩) 없는 3×3 convolution과 ReLU를 두 번 한 뒤, stride 2의 2×2 max pooling으로 해상도를 줄인다 [@Ronneberger2015]. 줄일 때마다 feature channel 수를 두 배로 늘린다 [@Ronneberger2015].
- **expanding path.** 단계마다 feature map을 upsampling한 뒤 channel 수를 절반으로 줄이는 2×2 convolution(원 논문의 이름은 up-convolution)을 건다 [@Ronneberger2015]. 이어서 contracting path에서 같은 단계의 feature map을 잘라(crop) 이어 붙이고(concatenation), 3×3 convolution과 ReLU를 두 번 한다 [@Ronneberger2015]. 자르는 까닭은 padding 없는 convolution마다 가장자리 픽셀을 잃기 때문이다 [@Ronneberger2015].
- **끝.** 마지막 1×1 convolution이 64차원 feature vector를 원하는 class 수로 바꾼다 [@Ronneberger2015]. fully connected layer가 없고 [@Ronneberger2015], 전체 convolution layer는 23개다 [@Ronneberger2015].

이 장의 encoder-decoder(인코더-디코더)는 같은 생각을 작은 backbone 위에 올린다. encoder는 [6.4장 §2.2](06-04-backbone-neck-head.md#22-이-부의-작은-backbone)의 $C_0 \sim C_3$이고, decoder는 2배 upsampling을 세 번 하며 단계마다 같은 해상도의 $C_2$·$C_1$·$C_0$을 이어 붙인다. 모든 3×3 convolution에 padding 1을 두어 크기가 줄지 않으므로 자를 필요가 없다.

![encoder-decoder와 skip](../figures/06-07-encoder-decoder.svg)

그림: 왼쪽 열이 encoder, 오른쪽 열이 decoder다. 괄호는 (channel, H, W)다. decoder는 $C_3$에서 출발해 2배씩 세 번 키우고, 단계마다 가로 점선으로 같은 해상도의 encoder feature를 이어 붙인다. 마지막 1×1 convolution이 4 class의 logit을 낸다.

**이어 붙이기와 더하기.** U-Net은 encoder feature를 channel 축으로 이어 붙이고, [5.2장 §4.1](../part05-architectures/05-02-vgg-resnet.md#41-입력을-출력에-더한다)의 residual connection(잔차 연결)과 [6.4장 §4.3](06-04-backbone-neck-head.md#43-fpn의-세-경로)의 FPN은 원소마다 더한다. ResNet의 shortcut은 두 feature map을 channel마다 원소별로 더해 $F(\mathbf{x}) + \mathbf{x}$를 만든다 [@He2016]. 두 연산의 shape와, 이어 붙인 뒤 convolution을 거는 것이 무엇과 같은지 본다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
up, enc = torch.randn(2, 64, 16, 16), torch.randn(2, 64, 16, 16)   # decoder가 키운 feature와 같은 해상도의 encoder feature
cat = torch.cat([up, enc], dim=1)                            # U-Net: channel 축으로 이어 붙인다
add = up + enc                                               # ResNet의 residual connection, FPN: 원소마다 더한다
print(tuple(cat.shape), tuple(add.shape))
conv = nn.Conv2d(128, 64, 3, padding=1, bias=False)          # 이어 붙인 뒤의 3×3 convolution
w = conv.weight                                              # (64, 128, 3, 3)
split = F.conv2d(up, w[:, :64], padding=1) + F.conv2d(enc, w[:, 64:], padding=1)
print(tuple(w.shape), (conv(cat) - split).abs().max().item())
```

```text
(2, 128, 16, 16) (2, 64, 16, 16)
(64, 128, 3, 3) 2.6226043701171875e-06
```

이어 붙이면 channel이 64 + 64 = 128이 되고, 더하면 64 그대로다. 이어 붙인 128 channel에 3×3 convolution을 거는 것은, weight를 앞 64 channel과 뒤 64 channel로 나눠 두 feature에 따로 convolution을 건 뒤 더한 것과 같다(최대 차이 $2.6 \times 10^{-6}$은 float32 계산 순서의 차이다). 그래서 이어 붙이기는 「두 feature에 서로 다른 weight를 걸어 더하기」이고, 더하기는 두 feature에 같은 변환을 걸고 더하는 특수한 경우다. 대가는 그 convolution의 parameter가 두 배라는 것이다.

> **표준과 관례** 「skip」은 문헌마다 가리키는 연산이 다르다. Long 등은 얕은 layer의 class 예측을 더하는 연결을 skip이라 부른다 [@Long2015]. U-Net 논문은 같은 해상도의 feature를 잘라 이어 붙인다고 쓴다 [@Ronneberger2015]. ResNet의 shortcut은 원소마다 더한다 [@He2016]. 이 책의 용어집은 residual connection의 다른 이름에 skip connection을 적어 둔다. 문헌에서 skip connection을 만나면 더하는지 이어 붙이는지를 함께 확인한다.

### 2.5 dilated convolution

해상도를 줄이지 않고 넓게 보는 길도 있다. Chen 등의 atrous convolution은 1차원에서 다음과 같다 [@Chen2018].

$$y[i] = \sum_{k} x[i + r \cdot k]\, w[k]$$

$x$는 입력, $w$는 filter, $k$는 filter 안의 위치이고, rate $r$은 입력을 읽는 간격이다 [@Chen2018]. $r = 1$이면 보통 convolution이다 [@Chen2018]. rate $r$의 atrous convolution은 filter 값 사이에 0을 $r - 1$개 넣은 것과 같아서, $k \times k$ filter의 실효 크기를 $k + (k - 1)(r - 1)$로 키우면서 parameter 수와 계산량은 그대로 둔다 [@Chen2018]. 뒤에 다른 저자들은 같은 연산을 dilated convolution이라 불렀다 [@Chen2018]. PyTorch의 `nn.Conv2d`에서는 `dilation` 인자가 kernel 점 사이의 간격이고, 문서는 이것을 à trous algorithm이라고도 한다 [@PyTorch2026].

```python
import torch
from torch import nn

x = torch.zeros(1, 1, 9, 9)
x[0, 0, 4, 4] = 1.0                                          # 가운데 한 픽셀만 1
for d in (1, 2):
    conv = nn.Conv2d(1, 1, 3, dilation=d, padding=d, bias=False)
    nn.init.ones_(conv.weight)                               # weight 9개를 모두 1로
    y = conv(x)[0, 0].detach()
    print(f"dilation {d}: weight {conv.weight.numel()}개, 출력 {tuple(y.shape)}, 0이 아닌 칸 {int((y != 0).sum())}개")
    print(y[2:7, 2:7].int())                                 # 가운데 5×5만
```

```text
dilation 1: weight 9개, 출력 (9, 9), 0이 아닌 칸 9개
tensor([[0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0]], dtype=torch.int32)
dilation 2: weight 9개, 출력 (9, 9), 0이 아닌 칸 9개
tensor([[1, 0, 1, 0, 1],
        [0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1],
        [0, 0, 0, 0, 0],
        [1, 0, 1, 0, 1]], dtype=torch.int32)
```

픽셀 하나가 닿는 출력 칸은 두 경우 모두 weight 수와 같은 9개다. dilation 1은 3×3으로 붙어 있고, dilation 2는 한 칸씩 건너 5×5에 퍼진다. 실효 크기는 $3 + 2 \cdot (2 - 1) = 5$다. padding을 $d$로 두면 출력 크기도 9×9 그대로다. 이렇게 Chen 등은 filter의 field-of-view(filter가 한 번에 덮는 입력 범위)를 조절해, 작은 field-of-view의 정확한 localization과 큰 field-of-view의 context 반영 사이를 고른다 [@Chen2018]. 칸 사이를 건너뛰므로, 한 layer만 보면 건너뛴 픽셀은 그 출력에 들어가지 않는다.

DeepLab이 이 연산을 두는 자리는 해상도를 줄이던 layer의 뒤다. feature의 밀도를 두 배로 하려면 해상도를 줄이는 마지막 pooling 또는 convolution layer(VGG-16의 pool5)의 stride를 1로 두고, 그 뒤의 convolution layer를 모두 rate 2의 atrous convolution으로 바꾼다 [@Chen2018]. stride를 없애면 뒤 layer의 입력 feature map이 가로세로 두 배가 되어, 같은 kernel이 덮는 범위가 입력 이미지 기준으로 원래 network의 절반 폭이 된다. kernel 점 사이를 두 칸으로 벌리면 원래 network와 같은 범위를 덮으면서 출력은 두 배 촘촘해진다. Chen 등의 VGG-16 실험은 마지막 두 max pooling layer에 stride를 두지 않는다 [@Chen2018]. stride 2를 두 번 없애므로 feature의 밀도는 $2 \times 2 = 4$배가 되고, stride가 32에서 8로 줄어든다. §2.2의 「4배」가 이것이다.

### 2.6 loss: 픽셀마다 cross-entropy

픽셀마다 class를 고르는 것은 픽셀 하나하나가 classification 문제라는 뜻이다. FCN은 픽셀마다의 multinomial logistic loss, 곧 픽셀마다 softmax(소프트맥스) cross-entropy로 학습한다 [@Long2015]. U-Net도 마지막 feature map에 픽셀마다 softmax를 하고 cross-entropy를 건다 [@Ronneberger2015]. [4.4장 §3](../part04-deep-learning/04-04-loss-functions.md#3-classification-logit을-받는-loss)의 `nn.CrossEntropyLoss`는 입력 `(N, C, d_1, …, d_K)`를 받을 수 있어, 2D 이미지에서 픽셀마다 cross-entropy를 구하는 데 쓴다 [@PyTorch2026e].

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
logits = torch.randn(2, 4, 8, 8)                             # (B, K + 1, H, W): 픽셀마다 배경 + 3 class의 logit
target = torch.randint(0, 4, (2, 8, 8))                      # (B, H, W) int64: 픽셀마다 정답 class 번호
loss = F.cross_entropy(logits, target)                       # 픽셀 2 × 8 × 8 = 128개의 평균
by_hand = -logits.log_softmax(dim=1).gather(1, target[:, None]).mean()   # class 축(1)으로 softmax
per_pixel = F.cross_entropy(logits, target, reduction="none")
print(round(loss.item(), 6), round(by_hand.item(), 6), tuple(per_pixel.shape))
print(tuple(logits.argmax(1).shape))                         # 예측 semantic map: 픽셀마다 logit이 가장 큰 class
```

```text
1.733316 1.733316 (2, 8, 8)
(2, 8, 8)
```

class 축이 1번이라 softmax도 1번 축으로 하고, 정답은 class 축 없이 `(B, H, W)`다. 기본 reduction은 모든 픽셀의 평균이고, `reduction="none"`이면 픽셀마다의 loss `(B, H, W)`가 나온다.

**배경이 대부분이다.** 픽셀을 하나하나 세면 class 비율이 크게 치우친다. 합성 도형 test 500장의 픽셀은 85.16%가 배경이고, 정사각형·원·삼각형은 5.66%·5.47%·3.71%다. 모든 픽셀을 배경이라 답해도 pixel accuracy(픽셀 정확도)가 0.85다. [6.4장 §3.4](06-04-backbone-neck-head.md#34-측정-고정한-backbone-위의-새-head)에서 고정한 무작위 backbone 위의 head가 정확히 그렇게 해서, 물체 class의 IoU가 모두 0이었다. [4.4장 §6](../part04-deep-learning/04-04-loss-functions.md#6-class-비율이-치우친-데이터)의 class imbalance(클래스 불균형)가 픽셀 단위로 나타난 것이다. 대책 둘을 출처로 본다.

- **픽셀 weight.** U-Net은 픽셀마다 weight map $w(\mathbf{x})$를 곱한 cross-entropy를 쓴다 [@Ronneberger2015]. weight map은 정답마다 미리 계산하고, class마다 다른 픽셀 빈도를 바로잡으며 맞닿은 세포 사이의 얇은 경계를 학습시키는 데 쓴다 [@Ronneberger2015].
- **Dice loss.** Milletari 등은 Dice coefficient에 기반한 objective function(목적 함수)을 제안한다 [@Milletari2016]. 관심 구조가 작은 영역만 차지하면 학습이 배경 쪽 예측에 빠져 전경을 놓치기 쉽고, 이전 방법은 전경에 weight를 주는 sample re-weighting을 썼다 [@Milletari2016]. 예측 $p_i$와 정답 $g_i$의 Dice coefficient $D$는 다음과 같다 [@Milletari2016].

    $$D = \frac{2\sum_i p_i g_i}{\sum_i p_i^2 + \sum_i g_i^2}$$

    $i$는 픽셀(3차원 의료 영상에서는 voxel)이다. 이 식은 미분 가능해서 예측에 대한 gradient를 구할 수 있다 [@Milletari2016]. $D$는 0과 1 사이이고, 학습은 $D$를 크게 만든다 [@Milletari2016]. $p_i$를 전경 확률로 보면, 정답이 배경인 픽셀($g_i = 0$)은 분자에 들어가지 않고 분모에 $p_i^2$로만 들어간다. 그래서 배경 픽셀을 배경이라 맞혀도 $D$는 오르지 않고, 배경을 전경이라 답한 만큼 분모가 커져 $D$가 내려갈 뿐이다. 반면 픽셀마다의 cross-entropy 평균에는 맞힌 배경 픽셀도 하나하나 같은 무게로 들어가서, test 500장처럼 픽셀의 85.16%가 배경이면 물체 픽셀의 loss는 평균하는 항의 15%가 안 된다. 이 objective function을 쓰면 전경과 배경의 균형을 위한 class별 sample weight가 필요 없다 [@Milletari2016]. evaluation metric(평가 지표)으로서의 Dice는 픽셀 단위로 세면 [3.7장 §4.5](../part03-ml-basics/03-07-precision-recall-f1.md#45-f1이-보지-않는-칸)의 F1과 같고, [6.8장](06-08-segmentation-evaluation.md#3-dice)에서 다룬다.

이 장의 실험(§2.7)은 weight 없는 cross-entropy만 쓴다.

### 2.7 실험: upsampling 방식과 skip

§2.2~§2.4의 두 선택, 곧 upsampling을 무엇으로 할지와 encoder feature를 이어 붙일지를 합성 도형에서 재어 본다. 가설을 세운 실험이 아니라 측정이다. encoder는 [6.4장 §2.2](06-04-backbone-neck-head.md#22-이-부의-작은-backbone)의 작은 backbone에서 $C_0 \sim C_3$만 쓰고(parameter 302,864개), decoder는 위 그림의 구조로 세 조건을 둔다.

| 조건 | upsampling | skip | decoder parameter |
|---|---|---|---|
| (가) | nearest 2배 + 1×1 convolution | $C_2$·$C_1$·$C_0$을 이어 붙인다 | 107,812 |
| (나) | transposed convolution(2×2, stride 2) | $C_2$·$C_1$·$C_0$을 이어 붙인다 | 140,068 |
| (다) | nearest 2배 + 1×1 convolution | 없음 | 59,428 |

단계마다 upsampling 뒤에(skip이면 이어 붙인 뒤에) 3×3 convolution + batch normalization(BN, 배치 정규화) + ReLU를 하나 두고, 마지막 1×1 convolution이 4 class의 logit을 낸다. (가)·(다)의 1×1 convolution은 nearest로 키운 feature의 channel을 그 단계의 출력 수(64·32·16)로 줄이고, nearest 자체에는 parameter가 없다. (나)의 transposed convolution은 해상도와 channel을 함께 바꾼다. 학습은 train 4,000장(데이터 seed 61)에서 픽셀마다 cross-entropy, AdamW(learning rate(학습률) 0.001), batch(배치) 32, 300 step이고, test 500장(seed 63)의 모든 픽셀로 잰다. 모델 seed 5~9 다섯 번을 돌렸다. 같은 seed의 세 조건은 encoder 초기값과 batch 순서가 같다. 모든 설정은 [`segment.py`](../code/part06/06-07-segmentation/README.md)의 README에 있다. mIoU(물체 3)는 정사각형·원·삼각형 IoU의 평균이고, 배경은 넣지 않았다. 배경 IoU는 모든 실행에서 0.95 이상이라 넣으면 차이가 흐려진다. [6.4장 §3.4](06-04-backbone-neck-head.md#34-측정-고정한-backbone-위의-새-head)의 (다) 전체 학습은 같은 backbone에 1×1 convolution head를 달아 600 step 학습하고 배경을 포함한 네 class로 평균했으므로, 그 수치와 나란히 놓지 않는다.

| 조건 | mIoU(물체 3), seed 5·6·7·8·9 | 평균 ± standard deviation(표준편차) | 마지막 10 step loss 평균 |
|---|---|---|---|
| (가) | 0.8552 · 0.8535 · 0.7177 · 0.8513 · 0.7450 | 0.8045 ± 0.0675 | 0.1123 |
| (나) | 0.8411 · 0.5726 · 0.8293 · 0.8147 · 0.4196 | 0.6954 ± 0.1901 | 0.1252 |
| (다) | 0.7806 · 0.7851 · 0.7650 · 0.7243 · 0.6733 | 0.7457 ± 0.0470 | 0.1355 |

standard deviation은 seed 수 − 1로 나눈 값이다. 같은 seed끼리 비교하면 다음과 같다.

- **skip.** (가)가 (다)보다 mIoU가 높은 seed가 다섯 중 넷이다. seed 7에서만 (다)가 높았다. 배경 IoU 평균도 (가) 0.9865, (다) 0.9725로 (다)가 낮았다.
- **upsampling.** (가)가 (나)보다 높은 seed가 다섯 중 넷이다. (나)는 seed 5·7·8에서 0.81~0.84로 (가)와 비슷했지만, seed 6과 9에서 0.5726과 0.4196으로 떨어졌다. 두 seed에서 (나)의 삼각형 IoU가 0.1946과 0.0001로, 삼각형을 거의 내지 못했다. 다섯 seed의 범위가 (나)는 0.4196~0.8411, (다)는 0.6733~0.7851이라 이 측정에서는 (나)의 결과가 seed에 따라 가장 크게 흔들렸다.

이 숫자를 「transposed convolution이 nearest보다 나쁘다」로 읽으면 안 된다. 300 step은 2 epoch 남짓이고, 세 조건 모두 100 step마다의 평균 loss가 끝까지 줄고 있었다. seed 5의 (가)는 0.742 → 0.285 → 0.124였다. 덜 학습된 상태의 비교이므로, 이 결과는 「300 step 학습에서 이 seed들로는 이랬다」까지만 말한다. (나)의 마지막 10 step loss는 삼각형을 거의 내지 못한 seed 6·9에서 0.1428·0.1657로, 삼각형을 낸 나머지 13번 실행의 범위 0.0830~0.1544와 겹치거나 조금 높은 정도였다. 삼각형 픽셀은 test의 3.71%뿐이라, 한 class를 놓쳐도 픽셀 평균 loss에는 작게 드러난다. 그래서 loss나 pixel accuracy 하나만 보지 말고 class별 IoU를 함께 본다.

![세 조건의 test 예측](../figures/06-07-predictions.svg)

그림: 모델 seed 5로 학습한 세 조건이 test 이미지 세 장에 낸 예측 semantic map이다. 왼쪽부터 입력, 정답, (가), (나), (다)다. 틀린 픽셀 수는 위 행부터 (가)·(나)·(다)가 104·155·157, 125·182·188, 363·417·356이다.

## 3. Mask R-CNN: box마다 mask

### 3.1 Faster R-CNN에 mask branch를 더한다

instance segmentation은 이미지의 모든 물체를 바르게 검출하면서 물체마다 정밀하게 mask를 그려야 하므로, object detection(객체 검출)과 semantic segmentation의 요소를 함께 가진다 [@He2017]. He 등의 Mask R-CNN은 [6.5장 §3.3](06-05-detection-classic.md#33-faster-r-cnn-proposal도-network로)의 Faster R-CNN에 bounding box를 인식하는 branch와 나란히 object mask를 예측하는 branch를 더한다 [@He2017]. 구조는 Faster R-CNN과 같은 두 단계이고 첫 단계 region proposal(영역 제안) network(RPN)도 같다 [@He2017]. 두 번째 단계에서 class와 box offset을 예측하면서, 나란히 RoI마다 binary mask를 낸다 [@He2017].

학습할 때는 표본으로 뽑은 RoI마다 multi-task loss를 정의한다 [@He2017].

$$L = L_{\text{cls}} + L_{\text{box}} + L_{\text{mask}}$$

$L_{\text{cls}}$와 $L_{\text{box}}$는 Fast R-CNN의 것과 같다 [@He2017]. $L_{\text{mask}}$는 positive RoI, 곧 정답 box와 IoU가 0.5 이상인 RoI에서만 정의된다 [@He2017]. mask의 target은 RoI와 그에 짝지은 정답 mask의 교집합이다 [@He2017]. torchvision의 Mask R-CNN도 정답 mask를 proposal box로 RoIAlign(§3.3)해 $M \times M$ target을 만든다 [@Torchvision2026c]. inference(추론) 때는 box branch와 non-maximum suppression(NMS, 비최대 억제)을 거친 점수 상위 100개 box에만 mask branch를 적용한다 [@He2017]. NMS는 [6.5장 §5](06-05-detection-classic.md#5-nms)에서 보았다.

### 3.2 class마다 $m \times m$ mask

mask branch는 RoI마다 $Km^2$차원 출력, 곧 $K$개 class 각각의 $m \times m$ binary mask를 낸다 [@He2017]. 출력에 픽셀마다 sigmoid(시그모이드)를 걸고, $L_{\text{mask}}$는 평균 binary cross-entropy(이진 교차 엔트로피)다 [@He2017]. 정답 class가 $k$인 RoI에서는 $k$번째 mask에서만 $L_{\text{mask}}$를 정의하고, 다른 mask 출력은 loss에 들어가지 않는다 [@He2017]. sigmoid와 binary cross-entropy를 함께 쓰는 법은 [4.4장 §3.4](../part04-deep-learning/04-04-loss-functions.md#34-class가-둘이거나-label이-여럿이면)에서 보았고, PyTorch의 `BCEWithLogitsLoss`가 sigmoid와 `BCELoss`를 한 class로 합친 것이다 [@PyTorch2026e]. torchvision의 mask loss도 정답 label에 해당하는 channel의 mask logit과 target 사이의 `binary_cross_entropy_with_logits`다 [@Torchvision2026c].

이렇게 하면 mask는 class끼리 경쟁하지 않고 만들어지고, 어느 class의 mask를 낼지는 따로 있는 classification branch가 정한다 [@He2017]. He 등은 이것을 mask 예측과 class 예측의 분리라 부른다. semantic segmentation에 FCN을 쓰는 흔한 방식은 픽셀마다 softmax와 multinomial cross-entropy를 쓰고, 그 경우에는 class끼리 mask가 경쟁한다 [@He2017]. Mask R-CNN을 픽셀마다 softmax와 multinomial loss로 바꾸면 mask로 잰 average precision(AP, 평균 정밀도), 곧 mask AP가 5.5점 떨어졌다 [@He2017]. class와 무관한 mask 하나만 예측해도 거의 같아서, mask AP가 29.7로 class별 mask의 30.3과 비슷했다 [@He2017]. 두 결과 모두 ResNet-50-C4 backbone을 COCO trainval35k로 학습하고 minival로 평가한 값이다. AP의 정의는 [6.6장](06-06-detection-evaluation.md#41-class-평균과-iou-threshold-평균)에서, mask로 잰 AP의 계산은 [6.8장 §1.4](06-08-segmentation-evaluation.md#14-mask-ap)에서 본다.

inference 때 mask branch는 RoI마다 $K$개 mask를 낼 수 있지만, classification branch가 예측한 class $k$의 mask 하나만 쓴다 [@He2017]. torchvision도 mask logit에 sigmoid를 하고 예측 class의 mask를 고른다 [@Torchvision2026c].

**mask head는 작은 FCN이다.** He 등은 RoI마다 $m \times m$ mask를 FCN으로 예측해, 각 layer가 $m \times m$ 공간 구조를 vector로 펴지 않고 유지한다 [@He2017]. fully connected layer로 mask를 예측하는 방식보다 parameter가 적고 정확하다 [@He2017]. head의 convolution은 출력 convolution(1×1)을 빼면 모두 3×3이고, deconvolution은 2×2 stride 2이며, hidden layer(은닉층)에 ReLU를 쓴다 [@He2017]. FPN backbone의 mask head는 14×14×256 RoI feature에서 COCO 80 class의 28×28×80 mask를 내고 [@He2017], ResNet-C4 backbone의 head는 14×14×80 mask를 낸다 [@He2017]. 28×28은 논문 그림 3의 숫자다.

### 3.3 RoI pooling의 반올림과 RoIAlign

[6.5장 §3.2](06-05-detection-classic.md#32-fast-r-cnn-feature는-한-번-roi마다-pooling)의 RoI pooling은 크기가 다른 RoI를 고정 크기 feature로 바꾼다. 그런데 좌표를 두 번 반올림한다. RoIPool은 실수 좌표의 RoI를 feature map 격자로 양자화하고(stride 16이면 $[x/16]$, $[\cdot]$은 반올림), bin으로 나눌 때도 다시 양자화한 뒤 bin 안의 값을 보통 max pooling으로 모은다 [@He2017]. 이 양자화가 RoI와 뽑은 feature 사이를 어긋나게 한다 [@He2017]. 조금 옮겨져도 괜찮은 classification에는 영향이 적을 수 있지만, 픽셀 단위로 정확해야 하는 mask 예측에는 크게 해롭다 [@He2017].

RoIAlign은 RoI 경계와 bin을 양자화하지 않는다. $[x/16]$ 대신 $x/16$을 그대로 쓴다 [@He2017]. 그리고 bin마다 규칙적으로 놓은 네 표본 위치에서 입력 feature 값을 bilinear interpolation으로 계산해 max나 average로 모은다 [@He2017]. bin 중심 한 점만 interpolation해도 거의 같은 효과이고, bin마다 네 점보다 많이 sampling(샘플링)하면 이득이 줄어든다 [@He2017].

![RoI pooling의 반올림과 RoIAlign의 표본 위치](../figures/06-07-roialign.svg)

그림: 회색 격자는 stride 16인 feature map의 칸이다. 이미지 좌표 box (37, 37, 101, 101)(아래 그림의 파란 box, 위 그림의 점선)를 반올림하면 칸 경계 (32, 32, 96, 96)(위 그림의 빨간 box)로 옮겨진다. RoIAlign은 box를 그대로 두고 2×2 bin마다 2×2개의 표본 위치(점)에서 값을 interpolation한다.

stride 16에서 box 경계 $x$를 가장 가까운 칸 경계로 반올림하면 $\lvert 16\,\mathrm{round}(x/16) - x\rvert$만큼 옮겨진다. 이 값은 $x$가 칸 경계 사이의 한가운데일 때 가장 커서 $0.5 \times 16 = 8$픽셀이다. 그림의 37은 $37/16 = 2.3125$가 2로 반올림되어 32가 되니 5픽셀 옮겨졌다. 0부터 256까지 0.25픽셀 간격의 $x$ 1,025개에서 재어도 최댓값은 8.0이었다. 이 합성 도형의 물체는 보이는 box의 $\sqrt{wh}$가 중앙값 14픽셀이므로([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)), 그런 stride에서는 8픽셀이 물체 크기의 절반을 넘는다.

He 등은 RoIAlign의 효과를 COCO minival의 mask AP로 쟀다. stride 16인 ResNet-50-C4에서 RoIAlign은 RoIPool보다 AP를 약 3점 높였고, 이득의 상당 부분이 높은 IoU 기준(AP75)에서 나왔다 [@He2017]. max와 average pooling의 차이에는 둔감했다 [@He2017]. stride 32인 ResNet-50-C5 feature에서는 mask AP를 7.3점, mask AP75를 10.5점 올렸다 [@He2017]. bilinear로 sampling하지만 RoI를 양자화하는 RoIWarp는 RoIPool과 비슷하고 RoIAlign보다 훨씬 나빴다 [@He2017]. interpolation 자체보다 반올림하지 않는 정렬(alignment)이 핵심이라는 뜻이다.

### 3.4 직접 구현: grid_sample로 RoIAlign

RoIAlign을 PyTorch만으로 짠다. 표본 위치를 계산한 뒤 `F.grid_sample`로 한 번에 interpolation한다. `grid_sample`은 입력 `(N, C, H_in, W_in)`과 grid `(N, H_out, W_out, 2)`를 받아 `(N, C, H_out, W_out)`을 내고, `grid[n, h, w]`의 두 값이 interpolation할 입력 위치 $x$, $y$다 [@PyTorch2026s]. grid는 입력 크기로 normalize한 위치라 대부분 $[-1, 1]$ 안에 있고, $(-1, -1)$이 입력의 왼쪽 위 픽셀, $(1, 1)$이 오른쪽 아래 픽셀이다 [@PyTorch2026s]. `align_corners=False`(기본값)이면 $-1$과 $1$이 모서리 픽셀의 바깥 꼭짓점을 가리킨다 [@PyTorch2026s]. 그래서 칸 $j$가 $[j, j + 1)$을 덮는 이 책의 좌표 $u$는 $2u/W - 1$로 바꾸면 된다. 기본 mode는 `'bilinear'`다 [@PyTorch2026s].

표본 위치는 torchvision 소스의 식을 따른다. RoI 시작 + bin 번호 × bin 크기 + $(i + 0.5)$ × bin 크기 / 표본 수, 곧 bin을 표본 수만큼 나눈 칸의 중심이고, 표본 값의 합을 표본 수로 나눠 평균한다 [@Torchvision2026c].

손으로 따라갈 수 있게 feature map 칸 $(i, j)$의 값을 그 칸 중심의 이미지 $x$좌표 $16j + 8$로 둔다. 값이 $x$에 대해 선형이라, bilinear 표본의 평균은 bin 중심의 $x$좌표와 같다.

```python
import torch
import torch.nn.functional as F

def roi_align(feat, box, out, scale, sr):                    # feat (C, H, W), box는 이미지 좌표 xyxy
    x1, y1, x2, y2 = [v * scale for v in box]                # feature map 좌표로. 반올림하지 않는다
    t = (torch.arange(out * sr) + 0.5) / (out * sr)          # bin을 sr칸씩 나눈 칸의 중심(0~1)
    xs, ys = x1 + t * (x2 - x1), y1 + t * (y2 - y1)          # 칸 j의 중심이 j + 0.5인 좌표
    H, W = feat.shape[-2:]
    gy, gx = torch.meshgrid(2 * ys / H - 1, 2 * xs / W - 1, indexing="ij")
    s = F.grid_sample(feat[None], torch.stack([gx, gy], -1)[None], align_corners=False)
    return F.avg_pool2d(s, sr)[0]                            # bin마다 sr × sr 표본의 평균

feat = (16 * torch.arange(8.0) + 8).expand(1, 8, 8)          # stride 16, 칸 값 = 그 칸 중심의 이미지 x좌표
print(roi_align(feat, (37.0, 37.0, 101.0, 101.0), out=2, scale=1 / 16, sr=2))
a, b = round(37 / 16), round(101 / 16)                       # 반올림: 칸 2부터 칸 6 앞까지
print(a, b, feat[0, 0, a:b].view(2, 2).amax(1))              # 반올림한 칸을 bin 둘로 나눠 max pooling
```

```text
tensor([[[53., 85.],
         [53., 85.]]])
2 6 tensor([56., 88.])
```

손 계산과 맞춘다. box의 $x$ 범위 37~101(폭 64)을 bin 2개로 나누면 bin 중심은 $37 + 16 = 53$과 $37 + 48 = 85$다. bin마다 표본 2개는 bin을 둘로 나눈 칸의 중심이라 $x$좌표가 45·61과 77·93이고, 값의 평균이 $(45 + 61)/2 = 53$, $(77 + 93)/2 = 85$다. RoIAlign의 출력은 bin 중심의 좌표를 그대로 돌려준다.

반올림한 쪽은 box가 칸 2~5, 곧 이미지 좌표 32~96이 된다. 칸 넷을 bin 둘로 나누면 칸 2·3과 칸 4·5이고, max pooling은 각 bin의 오른쪽 칸 값 $16 \cdot 3 + 8 = 56$과 $16 \cdot 5 + 8 = 88$을 고른다. 반올림한 bin의 중심은 48과 80이라 실제 bin 중심 53·85에서 5픽셀씩 왼쪽으로 옮겨져 있다. 출력이 「box의 왼쪽 절반」을 대표한다고 믿고 쓰지만, 실제로는 옮겨진 영역에서 읽은 값이다.

[`roi_align.py`](../code/part06/06-07-segmentation/README.md)는 같은 표본 식을 반복문과 bilinear 식으로 그대로 옮긴 구현과 이 `grid_sample` 구현을 비교한다. 무작위 feature map `(2, 16, 16)`과 feature map 안쪽의 무작위 box 200개, 출력 7×7·14×14, 표본 1·2·4개에서 최대 차이가 $4.2 \times 10^{-6}$이었다. 반복문 구현은 float64, `grid_sample` 구현은 float32로 계산하므로 float32의 반올림 오차 크기다.

> **표준과 관례** torchvision의 `ops.roi_align`은 Mask R-CNN에 기술된 RoIAlign을 average pooling으로 하고, `(K, C, output_size[0], output_size[1])`을 돌려준다 [@Torchvision2026c]. box는 $(x_1, y_1, x_2, y_2)$이고 `spatial_scale`이 box 좌표를 feature map 좌표로 바꾸는 배율이다(224 이미지의 box를 112 feature map에 쓰면 0.5) [@Torchvision2026c]. `sampling_ratio`가 양수이면 bin마다 정확히 그 수의 제곱만큼 sampling하고, 0 이하(기본 −1)이면 RoI 폭을 출력 폭으로 나눈 값의 올림으로 정한다 [@Torchvision2026c]. `aligned=False`(기본값)는 예전 구현이고, `True`이면 box 좌표를 −0.5픽셀 옮겨 이웃 픽셀 index와 더 잘 맞춘다 [@Torchvision2026c]. torchvision 소스는 칸 $j$의 값이 좌표 $j$에 있다고 보므로, −0.5 옮긴 `aligned=True`가 칸 중심을 $j + 0.5$로 보는 이 장의 좌표와 같은 위치를 읽는다. `aligned=False`이면 RoI의 폭·높이를 최소 1로 자르기도 한다 [@Torchvision2026c].

### 3.5 mask를 box 크기로 되돌리기

mask head는 box 크기와 상관없이 $m \times m$ mask를 낸다. 이것을 이미지에 놓으려면 box 크기로 되돌려야 한다. He 등은 $m \times m$ 실수 mask 출력을 RoI 크기로 resize하고 threshold(임곗값) 0.5로 이진화한다 [@He2017]. torchvision은 고정 크기 mask를 box 크기로 bilinear interpolate(`align_corners=False`)하고, 이미지 크기의 0 tensor에서 box 자리에 붙인다 [@Torchvision2026c].

$m$이 작으면 이 왕복에서 모양을 잃는다. `roi_align.py`로 test 500장의 정답 mask 1,828개마다 정답 box로 $m \times m$ target을 RoIAlign(표본 2×2)으로 만들고, box 크기로 되돌려 0.5로 이진화한 뒤 원래 mask와의 IoU를 재었다. 학습 없이 표현만 재는 계산이다.

| $m$ | 왕복 IoU 평균 | 최소 | IoU가 1.0인 mask 비율 |
|---|---|---|---|
| 28 | 0.99998 | 0.9894 | 0.9967 |
| 14 | 0.99765 | 0.8889 | 0.7675 |
| 7 | 0.97382 | 0.7593 | 0.4021 |

이 데이터의 box는 한 변이 24픽셀 이하라 28×28이면 box보다 촘촘해 거의 잃지 않는다. 7×7이면 평균 0.974이고 가장 나쁜 mask는 0.759다. 실제 사진의 큰 물체는 box가 수백 픽셀이라 28×28로도 경계가 거칠어진다. $m$은 head의 계산량과 mask의 세부 사이에서 고르는 값이다.

> **표준과 관례** torchvision의 `paste_mask_in_image`는 box 폭을 $x_2 - x_1 + 1$로 센다(소스의 `TO_REMOVE = 1`) [@Torchvision2026c]. 픽셀 경계로 적은 정수 box에서 넓이를 $(x_2 - x_1)(y_2 - y_1)$로 세는 이 책의 약속([6.5장 §1.2](06-05-detection-classic.md#12-box를-적는-세-방식))과 다르다. 위 계산은 이 책의 약속대로 $x_2 - x_1$을 썼다.

> **핵심** Mask R-CNN은 RoI마다 class별 $m \times m$ mask를 sigmoid와 binary cross-entropy로 학습하고, box head가 고른 class의 mask 하나를 box 크기로 되돌려 0.5로 자른다. RoI의 feature는 좌표를 반올림하지 않는 RoIAlign으로 뽑는다.

## 4. SAM: prompt로 mask

### 4.1 promptable segmentation

[1.5장 §2.3](../part01-big-picture/01-05-landmark-models.md#23-sam-prompt로-찾을-대상을-정한다)에서 SAM이 이미지와 prompt를 받아 mask를 내는 모델이고, image encoder·prompt encoder·mask decoder 세 부품과 data engine으로 만들어졌다는 것을 보았다. 이 절은 mask를 내는 계산을 따라간다.

Kirillov 등은 SAM이 푸는 task를 promptable segmentation이라 부른다. prompt가 어떤 것이든, 곧 전경·배경 점이든 대략의 box나 mask든 자유 글이든 무엇을 잘라 낼지 가리키면, 유효한 segmentation mask를 돌려주는 task다 [@Kirillov2023]. 「유효하다」는 것은 prompt가 모호해 여러 물체를 가리킬 수 있어도, 그중 적어도 하나에는 합리적인 mask라는 뜻이다 [@Kirillov2023]. 셔츠 위의 점 하나는 셔츠를 가리킬 수도 사람을 가리킬 수도 있다.

prompt를 다른 모델이 만들어도 된다. 고양이 box detector(검출기)가 있으면 그 box 출력을 SAM의 prompt로 주어 고양이 instance segmentation을 풀 수 있다 [@Kirillov2023]. §3의 Mask R-CNN이 box와 mask를 한 network에서 함께 낸다면, 이 조합은 box를 내는 모델과 mask를 내는 모델을 따로 둔다.

### 4.2 세 부품

```mermaid
flowchart TD
  I["이미지 1024×1024"] --> IE["image encoder<br/>ViT-H/16<br/>이미지마다 한 번"]
  IE --> EMB["image embedding<br/>(256, 64, 64)"]
  P["prompt<br/>점 · box"] --> PE["prompt encoder<br/>positional encoding(위치 인코딩)<br/>+ 학습 embedding"]
  PE --> TOK["prompt token<br/>256차원 vector 여럿"]
  MP["mask prompt"] --> CONV["convolution으로 줄여<br/>embedding에 더한다"]
  CONV --> EMB
  EMB --> MD["mask decoder<br/>두 방향 cross-attention 2 layer"]
  TOK --> MD
  MD --> OUT["mask 셋 + 예측 IoU"]
```

그림: SAM의 세 부품과 tensor의 shape다. 숫자는 SAM 논문 부록의 설정이다. 무거운 image encoder는 이미지마다 한 번 돌고, prompt가 바뀔 때는 prompt encoder와 mask decoder만 다시 돈다.

**image encoder.** masked autoencoder(MAE) 방식으로 pre-training(사전학습)한 ViT를 고해상도 입력에 맞게 조금 고친 것이고, 이미지마다 한 번 돌며 prompt를 주기 전에 미리 돌려 둘 수 있다 [@Kirillov2023]. MAE는 이미지의 patch(패치)를 가리고 그것을 복원하도록 학습하는 autoencoder(오토인코더) 방식이고, [8.3장](../part08-pretraining/08-03-visual-self-supervised.md#4-mae-가린-patch-되살리기)에서 본다. [3.6장](../part03-ml-basics/03-06-evaluation-design.md)의 mean absolute error(MAE, 평균 절대 오차)와는 다른 말이다. 부록에 따르면 14×14 windowed attention과 균등한 간격의 global attention block 넷을 쓰는 ViT-H/16이고, 출력은 입력보다 16배 작은 embedding이다 [@Kirillov2023]. 입력은 1024×1024(rescale한 뒤 짧은 변을 padding)라 image embedding이 64×64이고, 1×1과 3×3 convolution으로 channel을 256으로 줄인다 [@Kirillov2023]. ViT 자체는 [6.3장 §1.1](06-03-vit-swin.md#11-patch-embedding에-더하는-부품-셋)에서 보았다.

**prompt encoder.** prompt는 sparse(점·box·글)와 dense(mask)로 나뉜다 [@Kirillov2023]. 점과 box는 positional encoding에 prompt 종류마다 학습한 embedding을 더해 나타내고, 글은 CLIP의 text encoder로 나타낸다 [@Kirillov2023]. sparse prompt는 256차원 vector가 된다 [@Kirillov2023].

- 점 하나는 그 위치의 positional encoding에, 전경인지 배경인지 나타내는 학습 embedding 둘 가운데 하나를 더한 것이다 [@Kirillov2023].
- box 하나는 embedding 한 쌍이다. 왼쪽 위 꼭짓점의 positional encoding에 「왼쪽 위 꼭짓점」 학습 embedding을 더한 것과, 오른쪽 아래 꼭짓점의 같은 구조다 [@Kirillov2023].
- mask prompt는 convolution으로 embedding해 image embedding에 원소마다 더한다 [@Kirillov2023]. 입력 이미지보다 4배 낮은 해상도로 넣고, 출력 channel 4·16인 2×2 stride 2 convolution 둘로 4배 더 줄인 뒤 1×1 convolution으로 256 channel을 만든다 [@Kirillov2023]. mask prompt가 없으면 「no mask」를 나타내는 학습 embedding을 image embedding의 모든 위치에 더한다 [@Kirillov2023].

positional encoding은 [5.6장 §5](../part05-architectures/05-06-transformer.md#5-위치-정보)의 위치 정보와 같은 일을 하되, 여기서는 2차원 이미지 위의 위치를 나타낸다. CLIP의 text encoder는 11.1장, 글로 찾을 대상을 정하는 검출은 11.3장에서 본다.

### 4.3 mask decoder

mask decoder는 Transformer decoder block을 고친 것과 dynamic mask prediction head로 되어 있다 [@Kirillov2023]. decoder에 넣기 전에 prompt embedding 집합에 학습된 output token embedding을 더 넣는데, [6.3장 §1.1](06-03-vit-swin.md#11-patch-embedding에-더하는-부품-셋)에서 본 ViT의 class token과 비슷한 역할이다 [@Kirillov2023]. 아래에서 token이라 하면 이 output token과 prompt token을 함께 가리킨다.

decoder layer 하나는 네 단계다 [@Kirillov2023].

1. token끼리 self-attention.
2. token이 query(쿼리)인 cross-attention(token → image embedding).
3. token마다 multilayer perceptron(MLP, 다층 퍼셉트론).
4. image embedding이 query인 cross-attention(image embedding → token).

cross-attention에서 image embedding은 64²개의 256차원 vector 집합으로 다뤄진다 [@Kirillov2023]. [5.5장 §4](../part05-architectures/05-05-attention.md#4-self-attention과-cross-attention)의 cross-attention을 두 방향으로 거는 셈이다. 2단계에서는 query가 token이라 출력도 token 수만큼이고, 4단계에서는 query가 image embedding의 4,096개 위치라 출력도 4,096개다. 이렇게 prompt 정보가 image embedding으로, 이미지 정보가 token으로 오간다. decoder는 이런 layer 두 개다 [@Kirillov2023].

두 layer 뒤에는 image embedding을 키우고, MLP가 output token을 dynamic linear classifier(분류기)로 바꿔 이미지 위치마다 mask의 전경 확률을 계산한다 [@Kirillov2023]. 부록의 설정은 다음과 같다.

- transposed convolution 두 개(2×2, stride 2, 출력 channel 64·32, GELU)로 image embedding을 4배 키운다. 입력 이미지보다 4배 작은 크기다 [@Kirillov2023].
- 갱신된 output token embedding을 3-layer MLP에 넣어, 키운 image embedding의 channel 수와 같은 길이의 vector를 만든다 [@Kirillov2023].
- 그 vector와 키운 image embedding을 위치마다 곱해(spatially point-wise product) mask를 예측한다 [@Kirillov2023].

shape로 따라간다. 숫자는 부록의 것을 쓰고, MLP의 hidden 크기와 activation function(활성화 함수), weight는 이 책이 임의로 정했다.

```python
import torch
from torch import nn

torch.manual_seed(0)
B, T, D = 1, 4, 256                                          # batch, output token 수, embedding 차원
emb = torch.randn(B, D, 64, 64)                              # image embedding (B, 256, 64, 64)
tokens = torch.randn(B, T, D)                                # decoder block을 지난 output token (B, T, 256)
upscale = nn.Sequential(nn.ConvTranspose2d(D, 64, 2, stride=2), nn.GELU(),
                        nn.ConvTranspose2d(64, 32, 2, stride=2), nn.GELU())
mlp = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 32))
with torch.no_grad():
    up = upscale(emb)                                        # (B, 32, 256, 256)
    w = mlp(tokens)                                          # (B, T, 32): token마다 classifier weight 하나
    masks = torch.einsum("btc,bchw->bthw", w, up)            # 위치마다 dot product
print(tuple(up.shape), tuple(w.shape), tuple(masks.shape))
print(torch.allclose(masks[0, :, 100, 37], w[0] @ up[0, :, 100, 37], atol=1e-5))
```

```text
(1, 32, 256, 256) (1, 4, 32) (1, 4, 256, 256)
True
```

64×64를 2배씩 두 번 키워 256×256이 되고 channel은 32다. token 하나는 길이 32의 vector `w[:, t]`가 되고, 이것과 256×256 위치마다의 32차원 vector가 dot product를 해 mask logit 하나가 나온다. 위치 (100, 37)의 mask logit은 그 위치 vector와 token vector의 dot product와 같았다. [6.4장 §3.1](06-04-backbone-neck-head.md#31-head는-shape만-약속한다)의 segmentation head가 위치마다 같은 1×1 convolution, 곧 같은 linear classifier를 거는 것과 계산은 같다. 다른 것은 그 classifier의 weight가 학습된 고정값이 아니라 prompt에 따라 token에서 그때그때 만들어진다는 점이다. 그래서 「dynamic」이다. [`dynamic_mask.py`](../code/part06/06-07-segmentation/README.md)에서 token 하나의 vector만 부호를 바꾸면 그 token의 mask만 바뀌었다.

mask decoder의 계산량은 image encoder의 1%가 안 된다 [@Kirillov2023]. image embedding을 미리 계산해 두면 prompt encoder와 mask decoder는 웹 브라우저의 CPU에서 약 50ms에 돈다 [@Kirillov2023].

### 4.4 모호한 prompt: mask 셋과 예측 IoU

출력이 하나뿐이면 모호한 prompt에서 모델이 여러 유효한 mask를 평균내 버린다 [@Kirillov2023]. 셔츠 위의 점에 셔츠 mask와 사람 mask의 중간쯤을 내는 식이다. 그래서 SAM은 prompt 하나에 mask를 여러 개 낸다. 겹친 mask는 대개 전체·부분·작은 부분의 세 단계까지라 흔한 경우는 셋으로 충분했다 [@Kirillov2023].

- **학습.** mask 셋을 동시에 예측하고, 정답과 각 mask의 loss를 구해 가장 낮은 mask의 loss로만 backpropagation(역전파)을 한다 [@Kirillov2023]. 셋이 같은 정답으로 끌려가지 않고 서로 다른 해석을 맡을 수 있다.
- **순위.** mask마다 confidence score, 곧 추정 IoU를 예측해 순위를 매긴다 [@Kirillov2023]. 예측 mask와 물체의 IoU를 추정하는 작은 head는 추가 output token 위에서 돈다 [@Kirillov2023]. 예측 IoU와 실제 IoU 사이의 mean squared error(MSE, 평균 제곱 오차)로 학습하고, mask loss에 배율 1.0으로 더한다 [@Kirillov2023].
- **prompt가 여럿이면.** 넷째 output token의 mask 하나만 돌려준다. prompt가 하나이면 이 넷째 mask는 돌려주지 않는다 [@Kirillov2023]. 위 코드에서 token을 4개로 둔 까닭이다.

mask loss는 focal loss와 Dice loss를 20:1로 선형으로 더한 것이다 [@Kirillov2023]. focal loss는 [6.5장 §6.4](06-05-detection-classic.md#64-focal-loss), Dice는 §2.6에서 보았다. 학습은 기하 prompt를 섞어 쓰고, mask마다 prompt를 11 round 무작위로 뽑아 사람이 점을 더 찍어 가며 고치는 interactive segmentation을 흉내 낸다 [@Kirillov2023].

**class 이름이 없다.** §4.3~§4.4에서 본 대로 mask decoder의 출력은 mask와 예측 IoU다. data engine의 첫 단계(assisted-manual stage)에서도 annotator에게 이름 붙이거나 설명할 수 있는 물체를 label하라고 권했지만 그 이름과 설명은 모으지 않았고, annotator는 semantic 제약 없이 stuff와 things를 모두 label했다 [@Kirillov2023]. 그래서 SAM의 출력에는 「고양이」 같은 class가 없다. class가 필요하면 §4.1의 예처럼 class를 아는 detector의 box를 prompt로 주거나, mask에 class를 따로 붙여야 한다.

> **핵심** SAM은 image embedding을 이미지마다 한 번 만들고, prompt마다 가벼운 mask decoder만 돌린다. output token이 MLP를 지나 위치 공통의 linear classifier weight가 되고, 키운 image embedding과의 dot product가 mask다. 모호하면 mask 셋과 예측 IoU를 내며, class 이름은 내지 않는다.

## 5. panoptic: 둘을 합치기

panoptic segmentation의 출력은 semantic segmentation과 instance segmentation의 결과를 합쳐서도 만들 수 있다. Kirillov 등은 baseline(기준선)으로 두 단계를 쓴다.

1. **instance 출력의 겹침을 없앤다.** NMS와 비슷한 절차다. segment를 confidence 순으로 정렬하고 점수가 낮은 것을 버린다. 가장 확신하는 것부터, 앞에서 배정된 픽셀을 빼고 남은 비율이 충분하면 남은 부분을 받고 아니면 segment 전체를 버린다 [@Kirillov2019]. threshold들은 panoptic quality(PQ)가 가장 좋게 grid search로 정한다 [@Kirillov2019]. PQ는 [6.8장](06-08-segmentation-evaluation.md#4-panoptic-quality)에서 본다.
2. **semantic 결과와 합친다.** 그렇게 만든 instance segment와 semantic segmentation 결과를 합치되, thing과 stuff가 겹치는 픽셀은 thing의 label과 instance 번호를 준다 [@Kirillov2019]. 저자들은 이것을 불완전하지만 baseline으로 충분한 heuristic이라 부른다 [@Kirillov2019].

작은 예로 따라간다. 남은 비율의 threshold는 설명을 위해 0.5로 두었다.

```python
import torch

inst = torch.zeros(3, 6, 6, dtype=torch.bool)                # instance 예측 3개, 서로 겹칠 수 있다
inst[0, 0:3, 0:3] = True                                     # score 0.9, label 0
inst[1, 1:4, 1:4] = True                                     # score 0.8, label 0, 0번과 4픽셀 겹친다
inst[2, 2:4, 1:3] = True                                     # score 0.6, label 1, 앞의 둘에 다 덮인다
scores, labels = torch.tensor([0.9, 0.8, 0.6]), torch.tensor([0, 0, 1])
pan = torch.zeros(6, 6, dtype=torch.int64)                   # semantic 예측의 stuff: 여기서는 모두 배경(0)
taken, j = torch.zeros(6, 6, dtype=torch.bool), 0
for k in scores.argsort(descending=True).tolist():           # 점수가 높은 것부터
    free = inst[k] & ~taken                                  # 앞에서 배정된 픽셀을 뺀다
    ratio = (free.sum() / inst[k].sum()).item()
    if ratio < 0.5:                                          # 남은 비율이 threshold보다 작으면 segment를 버린다
        print("버림", k, round(ratio, 2))
        continue
    j += 1
    pan[free] = (labels[k] + 1) * 1000 + j                   # thing이 stuff 위에 놓인다
    taken |= free
print(pan)
```

```text
버림 2 0.0
tensor([[1001, 1001, 1001,    0,    0,    0],
        [1001, 1001, 1001, 1002,    0,    0],
        [1001, 1001, 1001, 1002,    0,    0],
        [   0, 1002, 1002, 1002,    0,    0],
        [   0,    0,    0,    0,    0,    0],
        [   0,    0,    0,    0,    0,    0]])
```

0번(9픽셀)이 먼저 모두 받는다. 1번(9픽셀)은 0번과 겹친 4픽셀을 빼고 5픽셀이 남아 비율 $5/9 \approx 0.56$이라 받는다. 2번(4픽셀)은 앞의 둘에 모두 덮여 남은 비율이 0이라 버린다. 결과에는 겹치는 픽셀이 없고, 1번은 L자 모양이 되었다. 점수가 낮은 예측은 남은 부분만 받으므로, 순서가 결과를 정한다.

이렇게 따로 학습한 두 모델의 결과를 규칙으로 합치는 대신, 한 모델이 things와 stuff의 mask를 함께 내는 방법도 있다. 픽셀마다 class를 매기는 대신 binary mask의 집합을 내고 mask마다 class 하나를 붙이는 방식을 mask classification(마스크 분류)이라 한다 [@Cheng2021]. 정의는 [6.10장 §7.1](06-10-detection-detr.md#71-mask-classification)에서 보고, 이 방식으로 세 segmentation을 한 구조로 푸는 Mask2Former는 [6.10장 §7.2](06-10-detection-detr.md#72-mask2former와-masked-attention)에서 본다.

## 6. 방식 비교

| | FCN·U-Net | Mask R-CNN | SAM |
|---|---|---|---|
| task | semantic segmentation | instance segmentation | promptable segmentation |
| 출력 | 픽셀마다 class logit `(B, K + 1, H, W)` | RoI마다 box, class, class별 $m \times m$ mask | prompt마다 mask 셋과 예측 IoU |
| 필요한 label | semantic map | 물체마다 box·class·mask | mask(학습 때 prompt는 정답에서 뽑는다) |
| prompt | 없음 | 없음 | 점·box·mask(글은 CLIP text encoder) |
| class 이름 | 낸다(정해 둔 $K$개) | 낸다(정해 둔 $K$개) | 내지 않는다 |
| 해상도를 얻는 법 | upsampling과 skip | RoIAlign과 $m \times m$ mask를 box 크기로 | 4배 키운 embedding(입력의 1/4)과 dot product |
| 같은 class의 두 물체 | 구별하지 않는다 | 따로 낸다 | prompt마다 하나씩 |

표의 FCN·U-Net 출력은 이 장의 표기이고, Mask R-CNN의 mask는 $m = 28$(FPN head)이다. SAM의 「필요한 label」은 학습 방법(§4.4)에서 읽은 것이다. 세 방식은 맞는 문제가 다르다. 픽셀마다 정해 둔 class를 매기면 되는 문제는 semantic segmentation 모델로 충분하다. 물체를 세고 물체마다 모양이 필요하면 instance 모델이 필요하다. class 목록이 정해지지 않았거나 사람이 가리킨 대상만 자르면 되는 문제에는 SAM 같은 promptable 모델이 맞다. box·polygon(다각형)·mask label의 형식과 만드는 절차는 [6.9장](06-09-labels.md#1-boxpolygonmask)에서 다룬다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| segmentation의 mask와 attention의 mask | 이 장의 mask는 한 물체나 한 class의 픽셀을 표시한 출력이다. attention의 mask는 score의 어느 칸을 softmax 전에 막을지 정하는 입력이다([5.5장 §5](../part05-architectures/05-05-attention.md#5-mask)) |
| semantic과 instance | semantic은 픽셀마다 class만 적어 같은 class의 맞닿은 물체를 가르지 못한다. instance는 물체마다 mask를 따로 내지만 배경 같은 stuff에는 아무것도 적지 않는다 |
| things와 stuff | things는 셀 수 있는 물체, stuff는 형태가 정해지지 않은 영역이다. 어느 class가 어느 쪽인지는 dataset이 정한다 |
| mask logit과 mask 확률 | network가 내는 것은 logit이다. semantic은 class 축의 softmax(또는 argmax), Mask R-CNN과 SAM은 sigmoid로 확률을 만들고 Mask R-CNN은 0.5로 자른다. loss 함수에는 logit을 넣는다 |
| RoI pooling과 RoIAlign | RoI pooling은 box와 bin 경계를 칸에 맞춰 반올림하고 bin 안을 max pooling한다. RoIAlign은 반올림하지 않고 표본 위치에서 bilinear로 읽어 평균한다 |
| U-Net의 이어 붙이기와 ResNet의 더하기 | U-Net은 같은 해상도의 encoder feature를 channel 축으로 이어 붙여 channel이 는다. ResNet과 FPN은 원소마다 더해 shape가 그대로다. 이어 붙인 뒤의 convolution은 두 feature에 다른 weight를 걸어 더한 것과 같다 |
| FCN의 skip과 U-Net의 skip | FCN은 얕은 layer에서 만든 class 점수 map을 더한다. U-Net은 feature map 자체를 이어 붙이고 그 뒤의 convolution이 섞는다 |
| SAM의 image encoder와 6.4장의 backbone | 둘 다 이미지마다 한 번 돌아 이미지를 feature map(embedding)으로 바꾼다. 6.4장의 backbone은 stride 1~16의 $C_0 \sim C_4$ 여럿을 내고 neck과 head가 그중 필요한 것을 쓴다. SAM의 image encoder는 MAE로 pre-training한 ViT-H/16이고 stride 16의 `(256, 64, 64)` embedding 하나를 낸다. mask decoder의 계산량이 그 1%가 안 되어(§4.3), embedding을 미리 계산해 두고 prompt마다 decoder만 다시 돌린다 |
| transposed convolution과 dilated convolution | transposed convolution은 해상도를 키운다. dilated convolution은 kernel 점 사이를 벌려 해상도와 parameter 수는 그대로 두고 덮는 폭을 넓힌다 |

## 정리

- 세 segmentation은 출력이 다르다. semantic은 `(H, W)` class map, instance는 `(N, H, W)` mask와 `(N,)` class, panoptic은 `(H, W)`에 class와 물체 번호를 함께 적는다. things에만 번호를 주고 stuff는 class만 매긴다. panoptic map은 겹칠 수 없고, 1000으로 나눈 몫이 semantic map이다.
- FCN은 fully connected layer를 입력 영역 전체를 덮는 convolution으로 바꿔 위치마다 class 점수를 내고, upsampling(학습하는 deconvolution 또는 bilinear interpolation)으로 해상도를 되돌린다. stride 32의 거친 예측을 stride 16·8의 예측과 더하는 skip이 VOC 2011 부분집합에서 mean IU를 59.4에서 62.4·62.7로 올렸다.
- U-Net은 대칭인 encoder와 decoder에서 같은 해상도의 encoder feature를 decoder에 이어 붙인다. 이어 붙인 뒤의 convolution은 두 feature에 다른 weight를 걸어 더한 것과 같다. dilated convolution은 parameter 수를 그대로 두고 $k \times k$ kernel이 덮는 폭을 $k + (k - 1)(r - 1)$로 넓힌다.
- 학습은 픽셀마다 cross-entropy다. 합성 도형 test 픽셀의 85%가 배경이라 모두 배경이라 답해도 pixel accuracy가 0.85이고, U-Net의 weight map과 Dice loss가 이런 불균형을 다루는 예다.
- 합성 도형에서 300 step 학습한 decoder 세 조건을 다섯 seed로 재면, skip을 둔 (가)가 skip 없는 (다)보다 mIoU(물체 3)가 높은 seed가 넷이었다(평균 0.8045, 0.7457). transposed convolution의 (나)는 두 seed에서 삼각형을 거의 내지 못해 0.4196~0.8411로 흔들렸다. 덜 학습된 상태의 측정이라 방식의 우열로 읽지 않는다.
- Mask R-CNN은 RoI마다 작은 FCN이 class별 $m \times m$ mask를 내고, sigmoid와 binary cross-entropy로 정답 class의 mask에만 loss를 건다. inference 때는 box head의 class로 mask 하나를 골라 box 크기로 되돌리고 0.5로 자른다. RoIAlign은 좌표를 반올림하지 않고 bilinear로 값을 읽는다. stride 16의 반올림은 경계를 최대 8픽셀 옮긴다.
- SAM은 image encoder가 이미지마다 한 번 만든 `(256, 64, 64)` embedding과 prompt token을 두 방향 cross-attention 두 layer로 섞는다. output token이 MLP를 지나 길이 32의 vector가 되고, 4배 키운 embedding과 위치마다 dot product를 해 mask가 된다. 모호한 prompt에는 mask 셋과 예측 IoU를 내고, class 이름은 내지 않는다.
- panoptic 출력은 instance 결과의 겹침을 점수 순으로 없앤 뒤 semantic 결과와 합쳐서도 만든다. thing과 stuff가 겹치면 thing을 준다.

## 확인 문제

1. 64×64 이미지에서 물체 3 class와 배경을 semantic segmentation하는 모델의 logit shape는(batch $B$)? `F.cross_entropy`에 넣을 정답의 shape와 dtype은?
2. 고양이 두 마리가 서로 맞닿아 있고 뒤에 잔디와 하늘이 있는 사진이다. semantic, instance, panoptic segmentation의 출력은 각각 무엇을 담나? 잔디와 하늘은 things인가 stuff인가?
3. stride 16인 feature map에서 RoI pooling식으로 box 경계를 가장 가까운 칸 경계로 반올림하면, 경계는 이미지에서 최대 몇 픽셀 옮겨지나? 경계 $x = 37$은 몇 픽셀 옮겨지나?
4. Mask R-CNN이 픽셀마다 softmax로 class를 고르지 않고, class마다 sigmoid mask를 따로 내고 box head의 class로 하나를 고르는 까닭은?
5. SAM이 prompt 하나에 mask를 셋 내는 까닭은? 셋 가운데 무엇을 쓸지는 어떻게 정하나?

<details>
<summary>답</summary>

1. logit은 픽셀마다 배경을 더한 4개 class의 점수라 `(B, 4, 64, 64)`다. 정답은 class 축 없이 픽셀마다 class 번호를 적은 `(B, 64, 64)` int64이고, `F.cross_entropy`는 1번 축을 class로 보고 모든 픽셀의 평균을 낸다(§2.6).
2. semantic은 `(H, W)` map에 고양이 픽셀을 모두 「고양이」, 잔디와 하늘을 각자의 class로 적는다. 맞닿은 두 고양이는 한 덩어리가 된다. instance는 고양이 둘의 mask `(2, H, W)`와 class 「고양이」 둘을 내고, 잔디와 하늘에는 아무것도 내지 않는다. panoptic은 모든 픽셀에 class를 적고 고양이 픽셀에만 물체 번호를 더해 두 고양이를 가른다. 잔디와 하늘은 형태가 정해지지 않은 영역이라 stuff다 [@Kirillov2019].
3. 경계가 칸 경계 사이의 한가운데일 때 가장 많이 옮겨지고, 반 칸이라 $0.5 \times 16 = 8$픽셀이다. $x = 37$은 $37/16 = 2.3125$가 2로 반올림되어 32가 되므로 5픽셀 옮겨진다(§3.3).
4. mask 예측과 class 예측을 분리하려는 것이다. 픽셀마다 softmax를 하면 class끼리 mask가 경쟁하지만, sigmoid mask는 정답 class의 mask에만 binary cross-entropy를 걸어 다른 class와 경쟁하지 않는다. 어느 class인지는 RoI 전체를 보는 classification branch가 정한다. He 등의 COCO 실험에서 픽셀마다 softmax로 바꾸면 mask AP가 5.5점 떨어졌다 [@He2017].
5. 점 하나는 셔츠를 가리킬 수도 사람을 가리킬 수도 있다. 출력이 하나면 모델이 여러 유효한 mask를 평균내 버린다. 그래서 셋을 내고, 학습 때는 정답과 loss가 가장 낮은 mask의 loss로만 backpropagation을 해 셋이 서로 다른 해석을 맡게 한다. 쓸 때는 mask마다 함께 내는 예측 IoU로 순위를 매긴다 [@Kirillov2023].

</details>

## 더 읽을거리

- [@Long2015] FCN. fully connected layer를 convolution으로 보는 §3.1, upsampling을 backwards convolution으로 하는 §3.3, skip으로 예측을 합치는 §4.2와 표 2가 있다
- [@Ronneberger2015] U-Net. 대칭 구조와 crop·concatenation(§2), weight map을 곱한 cross-entropy(§3)가 있다
- [@Chen2018] DeepLab. atrous convolution의 정의와 field-of-view(§3.1), bilinear interpolation으로 해상도를 되돌리는 구성이 있다
- [@He2017] Mask R-CNN. mask branch와 loss(§3), RoIAlign(§3과 표 2c·2d), class별 mask와 softmax의 비교(표 2b), head 구조(그림 3)가 있다
- [@Kirillov2019] panoptic segmentation. things·stuff의 정의(§1·§3)와 semantic·instance 결과를 합치는 heuristic(§7)이 있다
- [@Kirillov2023] SAM. promptable segmentation task(§2), 세 부품과 모호성 처리(§3), data engine(§4)이 있고, arXiv 버전 부록 A에 부품의 shape와 loss가 있다
- [@Milletari2016] V-Net. Dice coefficient를 objective function으로 쓰는 까닭과 식(§3)이 있다
- [@Torchvision2026c] torchvision의 `ops.roi_align`과 Mask R-CNN 소스(`roi_heads.py`). 표본 위치·`aligned`·mask를 이미지에 붙이는 구현을 이 장의 코드와 대조할 수 있다
