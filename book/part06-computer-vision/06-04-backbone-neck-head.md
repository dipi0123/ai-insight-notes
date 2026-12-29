# 6.4 backbone·neck·head

> **수준** L3 · **선수** [5.2 대표 CNN: VGG에서 ResNet까지](../part05-architectures/05-02-vgg-resnet.md), [6.3 Vision Transformer와 Swin Transformer](06-03-vit-swin.md) · **이 장의 질문** 비전 모델은 어떤 부품으로 조립되나? 같은 backbone에 head만 바꿔 다른 과제를 푸는 것은 어떻게 가능한가? FPN은 크기가 다른 물체를 어떻게 다루나?

## 한눈에

- 비전 모델은 흔히 세 부품으로 나눠 부른다. backbone(백본)은 이미지를 feature map으로 바꾸고, neck은 backbone의 여러 stage에서 나온 feature map을 모아 다듬고, head는 task(과제)의 출력을 낸다. 이 구분은 YOLOv4 논문과 MMDetection 같은 detection 문헌·도구의 관례이고 공식 표준이 아니다. neck 없이 backbone 위에 head를 바로 다는 모델도 있다.
- ResNet 같은 convolutional neural network(CNN, 합성곱 신경망) backbone은 흔히 stage마다 해상도를 반으로 줄이며 stride가 다른 feature map을 낸다. ResNet의 $C_2 \sim C_5$는 stride 4·8·16·32다. 이 부가 끝까지 쓰는 작은 backbone은 stem과 basic block 넷으로 64×64 입력에서 $C_0 \sim C_4$(stride 1·2·4·8·16)를 내고, parameter(파라미터)는 614,928개, stage별 receptive field(수용 영역)는 3·9·21·45·93픽셀이다.
- head를 바꿔 끼울 수 있는 것은 backbone의 출력이 위치를 지닌 `(B, C, H, W)` feature map이라 head가 그 shape만 약속하면 되기 때문이다. 같은 feature(특징)에 global average pooling(GAP, 전역 평균 풀링)과 fully connected layer(완전 연결 층)를 달면 이미지 하나에 답 하나, 1×1 크기의 convolution(합성곱)을 달면 위치마다 답을 낸다. 다만 고정한 backbone 위의 head는 backbone이 이미 가진 feature만큼만 배운다. 이 장의 측정에서 classification(분류)으로 2,000 step 학습한 backbone을 고정하고 segmentation(분할) head만 학습하면, 다섯 seed(시드) 모두 값의 크기를 맞춘 무작위 backbone 위의 head보다 나았지만 backbone까지 학습한 경우에는 크게 못 미쳤다. 거꾸로 segmentation으로 학습한 backbone을 고정하고 classification head만 달면 다섯 seed 모두 무작위 backbone보다 accuracy(정확도)가 0.466~0.562 높았다.
- feature pyramid network(FPN)는 깊고 거친 feature map을 2배씩 키워 내려오며(top-down pathway), 같은 크기의 얕은 feature map을 1×1 convolution으로 맞춰 더하고(lateral connection), 합마다 3×3 convolution을 걸어 모든 level에서 channel(채널)이 같은 $P_\ell$을 낸다. 작은 물체는 해상도가 높은 level이, 큰 물체는 거친 level이 맡는다. Lin 등은 물체가 있을 만한 영역인 region of interest(RoI, 관심 영역)를 그 크기로 level에 배정한다. 폭 $w$, 높이 $h$인 RoI의 크기 $\sqrt{wh}$가 반이 될 때마다 해상도가 한 단계 높은 level로 보낸다.

## 1. 세 부품

### 1.1 이름은 관례다

[5.2장 §6.3](../part05-architectures/05-02-vgg-resnet.md#63-inverted-residual)의 끝에서, classification head를 뗀 stage 묶음을 다른 task의 feature를 뽑는 데 쓸 때 backbone이라 부른다고 했다. head는 [1.4장 §2.3](../part01-big-picture/01-04-training-methods-map.md#23-바꾸는-범위-어느-weight를-바꾸나)에서 본, 모델 끝에서 최종 출력을 만드는 부분이다. 이 장은 둘 사이에 neck을 더하고, 세 이름이 어디서 왔는지부터 본다.

Bochkovskiy 등의 YOLOv4 논문은 object detection(객체 검출)의 detector(검출기)를 이렇게 정리한다. 현대 detector는 보통 ImageNet에서 pre-training(사전학습)한 backbone과, class(클래스)와 bounding box(경계 상자)를 예측하는 head 두 부분으로 이뤄진다 [@Bochkovskiy2020]. 그 무렵(2020년)의 detector는 backbone과 head 사이에 여러 stage의 feature map을 모으는 layer(층)를 끼우곤 하는데, 이것을 detector의 neck이라 부를 수 있다 [@Bochkovskiy2020]. neck은 보통 bottom-up 경로 여럿과 top-down 경로 여럿으로 이뤄지고, FPN(§4)·PAN(PANet, §4.6)·BiFPN·NAS-FPN이 그 예다 [@Bochkovskiy2020]. 이 논문의 정리에서 neck은 다시 추가 block(SPP 등)과 경로를 모으는 block(FPN·PAN·BiFPN 등)으로, head는 dense prediction(one-stage)과 sparse prediction(two-stage)으로 나뉜다 [@Bochkovskiy2020]. one-stage와 two-stage의 차이는 [6.5장](06-05-detection-classic.md#3-two-stage와-one-stage-r-cnn에서-retinanet까지)에서 본다.

detection 도구 MMDetection도 같은 이름을 쓴다. MMDetection은 detection framework를 여러 구성 요소로 나누는 modular design을 내세운다 [@Chen2019]. detector마다 구조는 달라도 공통 구성 요소가 있어 몇 가지로 정리된다는 것이다 [@Chen2019]. 그 가운데 Backbone은 이미지를 feature map으로 바꾸는 부분이고, 예는 마지막 fully connected layer를 뺀 ResNet-50이다 [@Chen2019]. Neck은 backbone과 head를 잇는 부분으로, backbone이 낸 feature map을 다듬거나 다시 짠다. 예는 FPN이다 [@Chen2019]. head는 둘로 나뉜다. DenseHead는 feature map의 조밀한 위치마다 작동하고 [@Chen2019], RoIHead는 RoI마다 feature를 받아 box의 class·위치나 mask(마스크) 같은 task별 예측을 낸다 [@Chen2019].

§4에서 쓸 FPN 논문의 detector 부품도 이름만 잡아 둔다. region proposal network(RPN)는 feature map 위를 창처럼 훑으며 class를 가리지 않고 물체인지 아닌지와 box를 예측하는 detector이고 [@Lin2017], 물체가 있을 만한 box 후보인 region proposal(영역 제안)을 만드는 데 쓴다 [@Lin2017]. Fast R-CNN은 RoI마다 feature를 pooling(풀링)으로 뽑아(RoI pooling) class와 box를 예측하는 region 기반 detector다 [@Lin2017]. Faster R-CNN은 RPN과 Fast R-CNN이 같은 backbone의 feature를 함께 쓰는 detector다 [@Lin2017]. FPN 논문은 RPN에서 3×3 convolution과 그 뒤의 1×1 convolution 둘로 된 작은 subnetwork를 network head라 부른다 [@Lin2017]. 이 detector들이 box를 어떻게 예측하고 학습하는지는 [6.5장](06-05-detection-classic.md#4-anchor)에서 본다.

> **표준과 관례** backbone·neck·head는 공식 표준이 아니라 detection 논문과 도구가 쓰는 관례다. YOLOv4 논문은 neck을 「부를 수 있다」고 쓰고 [@Bochkovskiy2020], MMDetection의 구분은 그 도구의 설계다 [@Chen2019]. 같은 부분을 다르게 부르는 문헌도 있다. SSD 논문은 classification layer 앞에서 자른 image classification(이미지 분류) 구조를 base network라 부른다 [@Liu2016]. neck이 없는 모델도 있다. YOLO v1은 backbone의 마지막 feature에서 $7 \times 7$ 격자 하나의 출력을 바로 낸다(§3.1) [@Redmon2016]. 어느 layer까지를 backbone으로 볼지도 정의마다 조금씩 다르다.

### 1.2 세 task의 조립

같은 backbone에 다른 head를 달면 다른 task가 된다. 이 장의 작은 backbone(§2.2)을 예로 세 task의 조립을 그리면 다음과 같다.

```mermaid
flowchart TD
  X["이미지 (B, 3, 64, 64)"] --> BB["backbone<br/>C0 ~ C4"]
  BB -->|"C4 (B, 128, 4, 4)"| CLS["GAP + linear layer"]
  CLS --> Y1["class 점수 (B, K)"]
  BB -->|"C2 · C3 · C4"| NECK["neck: FPN"]
  NECK -->|"P2 · P3 · P4"| DET["위치마다의 head<br/>(level마다 공유)"]
  DET --> Y2["위치마다 box와 class 점수"]
  BB -->|"C3 (B, 128, 8, 8)"| SEG["1×1 convolution<br/>+ 8배 upsampling(업샘플링)"]
  SEG --> Y3["픽셀마다 class 점수 (B, K + 1, 64, 64)"]
```

그림: backbone 하나에 head 셋을 단 모습이다. 위에서부터 image classification, object detection, semantic segmentation(의미론적 분할)이다. detection 줄은 FPN을 neck으로 쓰는 detector의 예라 neck을 거친다. [6.5장 §7](06-05-detection-classic.md#7-작은-detector-학습)의 detector처럼 neck 없이 $C_3$ 위에 head를 바로 다는 detector도 있다. $K$는 물체 class 수이고, segmentation의 $K + 1$은 배경을 더한 수다.

backbone 자리에는 CNN 말고 다른 구조도 들어간다. [6.3장 §4.4](06-03-vit-swin.md#44-patch-merging과-stage)에서 본 Swin Transformer는 stage마다 VGG·ResNet 같은 CNN과 같은 해상도의 feature map을 내므로 기존 방법의 backbone을 바로 바꿔 끼울 수 있다 [@Liu2021]. 저자들은 이 계층형 feature map 덕분에 FPN이나 U-Net 같은 dense prediction 기법을 쓸 수 있다고 쓴다 [@Liu2021]. 단일 해상도 feature map만 내는 ViT 계열은 그 자리에 바로 들어가지 못했다([6.3장 §4.6](06-03-vit-swin.md#46-결과는-조건과-함께)).

> **핵심** backbone은 이미지를 feature map으로, neck은 여러 stage의 feature map을 모아 다듬고, head는 task의 출력을 낸다. 이 셋은 detection 문헌과 도구의 관례이고, neck은 없을 수도 있다.

## 2. backbone이 내는 것

### 2.1 stage 출력과 stride

backbone은 stage마다 feature map을 하나씩 낸다고 볼 수 있다. FPN 논문은 backbone의 forward 계산이 크기가 2배 간격으로 줄어드는 feature map의 계층을 만든다고 보고, 이것을 bottom-up pathway라 부른다 [@Lin2017]. 같은 크기의 map을 내는 layer들을 한 stage로 묶고, stage마다 마지막 layer의 출력을 그 stage의 대표로 쓴다 [@Lin2017]. stage는 [5.2장 §2.2](../part05-architectures/05-02-vgg-resnet.md#22-stage-반으로-줄이고-두-배로-늘린다)에서 정의한 대로 같은 해상도에서 이어지는 layer 묶음이다.

ResNet에서는 conv2~conv5 stage의 마지막 residual block(잔차 블록) 출력을 $\{C_2, C_3, C_4, C_5\}$로 적고, 입력 이미지 기준 stride는 $\{4, 8, 16, 32\}$픽셀이다 [@Lin2017]. 여기서 stride는 [6.3장 §4.4](06-03-vit-swin.md#44-patch-merging과-stage)에서 말한 대로 feature map 한 칸이 입력에서 몇 픽셀 간격으로 놓이는지를 뜻하고, $C_\ell$의 stride는 $2^\ell$이다. conv1의 출력은 메모리를 많이 차지해 이 계층에 넣지 않는다 [@Lin2017]. ResNet의 conv1은 7×7 convolution(stride 2)이고 conv2_x는 3×3 max pooling(stride 2)으로 시작하며 [@He2016], conv3_1·conv4_1·conv5_1이 stride 2로 해상도를 줄인다 [@He2016]. 224 입력과 640 입력에서 stage 출력을 세면 다음과 같다.

| 이름 | stride | 224 입력 | 640 입력 | ResNet-50 channel |
|---|---|---|---|---|
| conv1 | 2 | 112×112 | 320×320 | 64 |
| $C_2$ | 4 | 56×56 | 160×160 | 256 |
| $C_3$ | 8 | 28×28 | 80×80 | 512 |
| $C_4$ | 16 | 14×14 | 40×40 | 1024 |
| $C_5$ | 32 | 7×7 | 20×20 | 2048 |

224 입력의 크기는 He 등의 표 1에 있는 값이고 [@He2016], 640 입력은 같은 구성에 출력 크기 식([5.1장 §4.3](../part05-architectures/05-01-cnn.md#43-출력-크기-식))을 넣어 센 값이다. channel은 ResNet-50의 bottleneck block이 내는 수다 [@He2016]. 한 변이 32로 나누어떨어지면 $C_5$의 한 변은 입력을 32로 나눈 값이다. classification에서는 $C_5$를 GAP해 fully connected layer에 넣지만, backbone으로 쓸 때는 GAP 앞의 stage 출력 $C_2 \sim C_5$를 꺼내 쓴다.

### 2.2 이 부의 작은 backbone

6부는 CPU에서 몇 분 안에 학습되는 작은 backbone 하나를 6.10장까지 쓴다. stem 하나와 [5.2장 §5.2](../part05-architectures/05-02-vgg-resnet.md#52-shape가-바뀔-때-projection-shortcut)의 basic block 넷이다. [6.2장 §3.2](06-02-build-cnn-classifier.md#32-resnet-8)의 ResNet-8과 같은 block이지만, 네 block 모두 첫 convolution이 stride 2라서 stage마다 해상도가 반이 된다.

| 이름 | 층 | 출력 channel | stride | 64 입력의 크기 |
|---|---|---|---|---|
| $C_0$ (stem) | 3×3 convolution, bias(편향) 없음 + batch normalization(BN, 배치 정규화) + ReLU | 16 | 1 | 64×64 |
| $C_1$ | basic block, 첫 convolution stride 2, projection(투영) shortcut, 1×1 stride 2 + BN | 32 | 2 | 32×32 |
| $C_2$ | basic block, stride 2 | 64 | 4 | 16×16 |
| $C_3$ | basic block, stride 2 | 128 | 8 | 8×8 |
| $C_4$ | basic block, stride 2 | 128 | 16 | 4×4 |

이름은 ResNet과 같은 약속이라 $C_\ell$의 stride가 $2^\ell$이다. 64×64 입력에서 $C_2 \sim C_4$는 ResNet의 $C_2 \sim C_4$와 stride가 같고, $C_5$는 두지 않았다. 64를 32로 나누면 2×2만 남기 때문이다. channel은 $C_3$까지 두 배씩 늘리고 $C_4$에서는 128에 멈췄다. 짜서 shape와 parameter 수를 센다.

```python
import torch
from torch import nn

class BasicBlock(nn.Module):                                  # 5.2장 §5.2의 block. 여기서는 늘 stride 2라 shortcut이 projection
    def __init__(self, c_in, c_out):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, c_out, 3, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, 2, bias=False), nn.BatchNorm2d(c_out))
    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))

stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
stages = nn.ModuleList([stem, BasicBlock(16, 32), BasicBlock(32, 64), BasicBlock(64, 128), BasicBlock(128, 128)])
x = torch.zeros(2, 3, 64, 64)                                 # (B, C, H, W)
for i, stage in enumerate(stages):
    x = stage(x)                                              # C0, C1, …, C4
    print(f"C{i}", tuple(x.shape), "stride", 64 // x.shape[-1], sum(p.numel() for p in stage.parameters()))
print(sum(p.numel() for p in stages.parameters()))
```

```text
C0 (2, 16, 64, 64) stride 1 464
C1 (2, 32, 32, 32) stride 2 14528
C2 (2, 64, 16, 16) stride 4 57728
C3 (2, 128, 8, 8) stride 8 230144
C4 (2, 128, 4, 4) stride 16 312064
614928
```

손으로 세어 맞춘다. stem은 weight(가중치) $3 \cdot 16 \cdot 9 = 432$개와 BN의 $\gamma$·$\beta$ 32개로 464개다. 입력 channel $c$, 출력 channel $c'$인 block 하나는 3×3 convolution 둘, 1×1 shortcut, BN 셋이다.

$$9cc' + 9c'^2 + cc' + 6c'$$

$C_1$은 $(c, c') = (16, 32)$를 넣어 $4608 + 9216 + 512 + 192 = 14{,}528$개, $C_4$는 $(128, 128)$을 넣어 $147{,}456 + 147{,}456 + 16{,}384 + 768 = 312{,}064$개다. 다섯 stage를 더하면 다음과 같다.

$$464 + 14{,}528 + 57{,}728 + 230{,}144 + 312{,}064 = 614{,}928$$

$C_4$ 하나가 전체의 50.7%다. 해상도가 가장 낮은 stage에 parameter가 가장 많다. convolution의 parameter 수에는 해상도가 들어가지 않고 channel 수의 곱만 들어가기 때문이다([5.1장 §4.4](../part05-architectures/05-01-cnn.md#44-곱셈-수)). 그래서 $C_3$만 쓰는 head는 $C_4$의 312,064개를 쓰지 않는다. 이 backbone의 정의는 [`backbone.py`](../code/part06/06-04-backbone-neck-head/README.md)에 있고, `forward`가 `{"c0": …, "c4": …}` dict를 돌려준다. 6.5~6.10장은 이 파일을 복사해 쓰고, 같은 seed로 만든 초기 weight가 같은지는 README의 확인 값으로 본다.

### 2.3 stage별 receptive field

[5.1장 §5](../part05-architectures/05-01-cnn.md#5-receptive-field)의 식 $r_\ell = r_{\ell-1} + (k_\ell - 1)\prod_{i<\ell} s_i$로 각 stage의 출력 한 칸이 보는 입력의 폭을 센다. basic block은 3×3 convolution을 둘 지나는 주 경로와 1×1 shortcut을 함께 더하므로, 더 넓게 보는 주 경로가 receptive field를 정한다.

```python
layers = [("C0", 3, 1)]                                       # (stage, kernel 크기 k, stride s), stem은 3×3 stride 1
for i in range(1, 5):
    layers += [(f"C{i}", 3, 2), (f"C{i}", 3, 1)]              # basic block의 주 경로: 3×3 stride 2, 3×3 stride 1
r, jump, rf = 1, 1, {}                                        # r_0 = 1, jump는 앞 layer stride의 곱
for name, k, s in layers:
    r += (k - 1) * jump                                       # 5.1장 §5의 식
    jump *= s
    rf[name] = (r, jump)                                      # stage의 마지막 layer 값이 남는다
print(rf)
```

```text
{'C0': (3, 1), 'C1': (9, 2), 'C2': (21, 4), 'C3': (45, 8), 'C4': (93, 16)}
```

괄호의 앞 숫자가 receptive field, 뒤 숫자가 stride다. $C_3$를 손으로 따라가면, $C_2$ 끝의 21에 stride 2 convolution이 $2 \times 4 = 8$을 더해 29, 다음 3×3이 $2 \times 8 = 16$을 더해 45다. [`backbone.py`](../code/part06/06-04-backbone-neck-head/README.md)는 5.1장 §5와 같은 방법으로 이 값을 다시 잰다. 모든 convolution weight를 양수로 두고 BN을 eval mode로 둔 뒤, 160×160 입력에서 stage 출력 가운데 한 칸만 `backward()`해 gradient(기울기)가 0이 아닌 입력 영역의 폭을 재면 다섯 stage 모두 가로·세로가 식과 같았다(3·9·21·45·93).

![작은 backbone의 stage별 receptive field](../figures/06-04-stages.svg)

그림: 64×64 이미지 가운데에 $C_1 \sim C_4$의 한 칸 receptive field를 겹쳤다($C_0$은 3픽셀이라 아래 표에만 둔다). $C_4$의 93픽셀(점선)은 이미지보다 크다. 아래 표는 stage마다 feature map의 shape, stride, receptive field다.

이 수를 이 부의 데이터(§2.4)에 대어 본다. 물체의 box 한 변은 최대 24픽셀이므로 $C_3$ 한 칸의 receptive field 45는 가장 큰 물체를 덮고도 남는다. 그러나 receptive field 안의 픽셀이 출력에 고르게 들어가지는 않는다. [5.1장 §5](../part05-architectures/05-01-cnn.md#5-receptive-field)에서 본 effective receptive field(ERF)는 이론적 receptive field의 일부만 차지한다. 거꾸로 작은 물체는 칸 간격보다 작을 수 있다. $\sqrt{wh}$가 10% 분위인 7.48픽셀인 물체는 stride 8인 $C_3$에서 한 칸이 채 안 된다. 위치마다 답하는 head는 칸 하나의 feature로 그 칸의 답을 정해진 수만큼만 낸다(§3.1). 칸 간격보다 작은 물체 여럿이 한 칸에 들면 그 칸의 feature 하나에 함께 섞이고, 그 칸이 물체들을 하나씩 따로 가리키기 어렵다. 크기가 다른 물체를 어느 stage의 feature map으로 볼지가 §4의 질문이다.

### 2.4 이 부의 데이터: 합성 도형

6.4장부터 6.10장까지는 코드가 seed로 만드는 합성 도형을 쓴다. 내려받는 파일이 없고, 이미지마다 box·mask·semantic map의 정답 label(라벨)이 함께 나온다. 이 장이 생성 규칙의 본 정의이고, 뒤 장은 이 절을 가리킨다.

| 항목 | 값 |
|---|---|
| 이미지 | 64×64 RGB float32, 0~1 |
| 배경 | 기본색 $b \sim U[0, 1]^3$에 선형 기울기를 더한다. 방향 $\theta \sim U(0, 2\pi)$, 세기 0.3. 픽셀 중심 $(x, y)$에서 $((x/64 - 0.5)\cos\theta + (y/64 - 0.5)\sin\theta) \times 0.3$이고, 더한 뒤 0~1로 자른다. 배경은 semantic class 0 하나다 |
| class $K = 3$ | 0 정사각형($\lvert dx\rvert, \lvert dy\rvert \le r$), 1 원($dx^2 + dy^2 \le r^2$), 2 이등변 삼각형(꼭짓점 $(c_x, c_y - r)$, 밑변 $y = c_y + r$, 밑변 반폭 $r$). $dx$·$dy$는 픽셀 중심 $(j + 0.5, i + 0.5)$에서 물체 중심까지의 차이다 |
| 물체 수 | $U\{1, \dots, 6\}$, 시도 60번까지 |
| 크기 | 반지름(정사각형은 반변) $r \sim U(3, 12)$, 중심 $U(r, 64 - r)$로 물체 전체가 이미지 안에 든다 |
| 겹침 | 그린 순서대로 뒤 물체가 앞 물체를 가린다. 새 물체는 자기 픽셀이 12개 이상이고, 앞의 모든 물체가 원래 넓이의 50% 이상이면서 12픽셀 이상 보일 때만 받는다 |
| 색 | 물체색 $c \sim U[0, 1]^3$. 배경 기본색과의 채널 평균 절대 차가 0.25 이상일 때까지 10번까지 뽑는다. 색으로는 class를 알 수 없다 |
| noise(잡음) | 픽셀·channel마다 $N(0, 0.06^2)$을 더하고 0~1로 자른다 |
| 난수 | 호출마다 `torch.Generator().manual_seed(seed)` 하나로 이미지 순서대로 뽑는다. 같은 (장 수, seed)면 같은 tensor(텐서)다 |
| 정답 | 이미지마다 `boxes (M, 4)` float32(보이는 mask의 경계 box, $(x_1, y_1, x_2, y_2)$, 픽셀 경계라 정수 값), `labels (M,)` int64, `masks (M, 64, 64)` bool(보이는 픽셀), semantic map `(64, 64)` int64(배경 0, 물체는 label + 1), panoptic map `(64, 64)` int64(배경 0, 물체는 $(\text{label} + 1) \times 1000 + j$, $j$는 이미지 안 물체 번호 1부터) |

데이터 seed는 train 4,000장이 61, validation 500장이 62, test 500장이 63이고, §3.4에서 backbone이 먼저 배우는 classification task용으로 물체를 하나로 고정한 4,000장이 64다. box는 가려지고 남은 픽셀만 둘러싸므로 mask와 box가 같은 정의 위에 선다. panoptic map의 번호 방식은 이 책의 약속이다.

![합성 도형의 이미지와 semantic map](../figures/06-04-shapes.svg)

그림: train에서 물체가 4개 이상인 처음 세 장이다. 왼쪽은 이미지에 보이는 mask의 경계 box를 class 색으로 겹쳤고, 오른쪽은 semantic map이다. 회색은 배경, 파랑은 정사각형, 빨강은 원, 초록은 삼각형이다.

[`shapes.py`](../code/part06/06-04-backbone-neck-head/README.md)로 train 4,000장을 만들면 1.29초가 걸렸다. 물체는 14,004개로 이미지당 평균 3.50개이고, 물체가 1~6개인 이미지가 각각 670·690·644·642·670·684장이다. class별로는 정사각형 4,487개, 원 4,658개, 삼각형 4,859개다. 보이는 box의 $\sqrt{wh}$는 10·50·90% 분위가 7.48·14.0·21.49픽셀이고, 픽셀의 85.5%가 배경이다. box 넓이와 mask 넓이의 최댓값은 둘 다 576픽셀($24 \times 24$)이다. COCO 평가 코드의 넓이 범위는 small이 $[0^2, 32^2]$, medium이 $[32^2, 96^2]$이므로 [@COCO2026], 이 데이터의 물체는 모두 small 범위에 든다.

> **주의** 합성 도형에는 실제 사진의 배경, 자세, 질감, 크기 distribution(분포)이 없다. 이 부의 측정은 「이 데이터와 설정에서」의 결과이고, 실제 사진에서의 결과는 출처의 수치로만 다룬다.

## 3. head를 바꿔 끼우기

### 3.1 head는 shape만 약속한다

backbone의 출력은 `(B, C, H, W)` feature map이다. head는 이 shape를 받아 task가 원하는 shape를 내기만 하면 된다. 같은 feature에 head 셋을 달아 본다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
B, K, A = 2, 3, 3                                             # batch, class 수, 위치마다 anchor 수
c3, c4 = torch.randn(B, 128, 8, 8), torch.randn(B, 128, 4, 4) # 작은 backbone의 C3·C4라고 치자
cls_head = nn.Linear(128, K)                                  # 이미지 하나에 답 하나
det_head = nn.Conv2d(128, A * (5 + K), 1)                     # 위치마다 anchor A개 × (box 4 + objectness 1 + class K)
seg_head = nn.Conv2d(128, K + 1, 1)                           # 위치마다 배경 + K class 점수
print("classification", tuple(cls_head(c4.mean((2, 3))).shape))
print("detection", tuple(det_head(c3).shape))
seg = F.interpolate(seg_head(c3), scale_factor=8, mode="bilinear", align_corners=False)
print("segmentation", tuple(seg_head(c3).shape), "→", tuple(seg.shape))
print([sum(p.numel() for p in h.parameters()) for h in (cls_head, det_head, seg_head)])
```

```text
classification (2, 3)
detection (2, 24, 8, 8)
segmentation (2, 4, 8, 8) → (2, 4, 64, 64)
[387, 3096, 516]
```

세 head는 parameter가 387·3,096·516개뿐이고, 받는 것은 모두 같은 backbone의 feature map이다.

- **classification.** GAP([5.2장 §2.3](../part05-architectures/05-02-vgg-resnet.md#23-11-convolution과-global-average-pooling))가 위치 축을 평균해 없애고 `(B, 128)`을 linear layer에 넣어 `(B, K)`를 낸다. 이미지 하나에 답 하나다.
- **detection.** 1×1 convolution은 위치마다 같은 linear layer를 건다. 위치마다 anchor box(앵커 박스) $A$개의 box 숫자 넷, 물체가 있는지의 점수 하나, class 점수 $K$개를 내므로 channel이 $A(5 + K) = 24$다. YOLOv2도 같은 꼴이다. VOC에서 위치마다 box 5개 × (box 숫자 4 + 물체가 있는지의 점수 1 + class 20개)를 예측하므로 마지막 1×1 convolution의 filter(커널)가 125개다 [@Redmon2017]. 논문은 앞의 다섯을 묶어 coordinates라 부른다 [@Redmon2017]. box를 숫자로 바꾸는 방법은 [6.5장](06-05-detection-classic.md#44-box를-숫자로-encode와-decode)에서 본다.
- **segmentation.** 위치마다 배경을 더한 $K + 1$개 class 점수를 내고, 8×8을 64×64로 키운다. [5.1장 §4.5](../part05-architectures/05-01-cnn.md#45-transposed-convolution과-upsampling-심화)의 interpolation(보간)이라 parameter가 없다. 픽셀마다 class를 매기는 더 나은 decoder(디코더)는 [6.7장](06-07-segmentation.md#24-u-net-대칭-경로와-이어-붙이기)에서 본다.

위치마다 다른 답을 낼 수 있는 것은 feature map이 위치를 지니기 때문이다. [5.1장 §6.2](../part05-architectures/05-01-cnn.md#62-이동에-대해-equivariance와-invariance)에서 convolution은 이동에 equivariance를 가져, 입력의 물체를 옮기면 feature map의 반응도 같은 만큼 옮겨졌다. 그 실험의 convolution은 stride 1이었다. $C_3$의 $(i, j)$ 칸이 보는 입력 영역은 receptive field와 stride가 정하고(§2.3), 그 영역은 칸마다 입력에서 8픽셀 간격으로 놓인다. 작은 backbone에서 입력을 8픽셀의 배수만큼 옮기면 $C_3$의 안쪽 칸 반응이 그만큼의 칸을 그대로 옮겨 갔고, 8의 배수가 아닌 만큼 옮기면 그렇지 않았다. 1×1 convolution head는 칸마다 그 칸이 보는 영역의 답을 낸다. classification head만 GAP로 이 위치 정보를 버린다.

실제 모델도 이렇게 head를 바꿔 단다. YOLO v1은 ImageNet에서 앞 20개 convolution layer를 pre-training한 뒤, 무작위로 초기화한 convolution layer 4개와 fully connected layer 2개를 더해 detection 모델로 바꾸고 입력을 224에서 448로 키운다 [@Redmon2016]. PASCAL VOC에서 출력은 $7 \times 7$ 격자의 칸마다 box 2개의 숫자 5개씩(위치 넷과 confidence 하나)과 class 확률 20개를 담은 $7 \times 7 \times (2 \cdot 5 + 20) = 7 \times 7 \times 30$ tensor다 [@Redmon2016]. YOLOv2도 classification network의 마지막 convolution layer를 떼고, 1024 filter의 3×3 convolution 셋과 detection에 필요한 출력 수의 1×1 convolution 하나를 붙여 detection network로 바꾼다 [@Redmon2017]. 두 예 모두 head를 바꾼 뒤 backbone까지 함께 더 학습하므로, 이 장이 다루는 고정 backbone과는 다르다. 그런 학습인 fine-tuning(파인튜닝)은 9.1장에서 본다.

### 3.2 feature는 얼마나 옮겨지나

shape가 맞는다고 head가 잘 배우는 것은 아니다. backbone의 feature가 새 task에 쓸모 있어야 한다. Yosinski 등은 이 물음을 layer마다 쟀다. 자연 이미지로 학습한 많은 network의 첫 layer는 Gabor filter나 color blob 같은 feature를 배우고, 이것은 dataset(데이터셋)이나 loss function(손실 함수)과 상관없이 나타나 일반적(general)이라 부른다 [@Yosinski2014]. 반면 feature는 network의 마지막 layer로 가면서 일반적인 것에서 특정 task에 특화된 것으로 바뀌어야 한다 [@Yosinski2014]. 옮겨 온 layer는 새 task에 맞춰 더 학습할 수도 있고, 새 task를 학습하는 동안 바뀌지 않게 고정(frozen)할 수도 있다 [@Yosinski2014]. 뒤의 것이 [1.4장 §2.3](../part01-big-picture/01-04-training-methods-map.md#23-바꾸는-범위-어느-weight를-바꾸나)에서 본 freezing(층 고정)이고, 한 task에서 학습한 것을 이렇게 다른 task의 학습에 옮겨 쓰는 일을 transfer learning(전이 학습)이라 한다. layer마다 어떤 표현이 쌓이는지는 [8.1장](../part08-pretraining/08-01-pretraining-representation.md#4-layer마다-쌓이는-것)에서 본다. 저자들은 target dataset이 작고 parameter가 많으면 더 학습하다가 overfitting(과적합)할 수 있어 feature를 고정하곤 한다고 쓴다 [@Yosinski2014].

실험은 ImageNet의 1000 class를 무작위로 500·500으로 나눈 두 task A·B에서 했다. A에서 학습한 앞 $n$개 layer를 고정해 B로 옮기면 1·2번 layer는 거의 완전히 옮겨졌고, 3번에서 조금, 4~7번에서 더 크게 성능이 떨어졌다 [@Yosinski2014]. 저자들은 이 하락을 두 효과로 나눈다. 3~5번 layer에서는 서로 맞물려 학습된(co-adapted) feature를 나누어 생긴 optimization(최적화) 문제가, 6·7번에서는 feature의 특화가 주로 하락을 만든다 [@Yosinski2014]. 두 task가 멀수록 고정한 feature의 하락이 $n$에 따라 더 빨리 커져, 마지막 layer에서 비슷한 task는 8%, 다른 task(인공물과 자연물로 나눈 경우)는 25% 떨어졌다 [@Yosinski2014]. 그래도 먼 task에서 옮긴 feature가 무작위 filter보다 나았다 [@Yosinski2014]. 앞 $n$개 layer를 학습하지 않은 무작위 filter로 두면 1·2번 layer에서 성능이 빠르게 떨어지고 3번부터는 거의 우연 수준이었다 [@Yosinski2014]. 다만 저자들은 Jarrett 등의 결과와 비교하는 데 단서를 단다. Jarrett 등은 무작위 convolution filter, rectification, pooling, local normalization(정규화)의 조합이 학습한 feature에 거의 맞먹을 수 있음을 학습 layer가 둘·셋인 작은 network와 Caltech-101에서 보였고 [@Yosinski2014], 구조가 달라 두 결과를 단순히 비교할 수는 없다는 것이다 [@Yosinski2014].

한 backbone에 head를 여럿 달아 함께 학습하면 [3.10장 §3.1](../part03-ml-basics/03-10-other-learning-paradigms.md#31-공유-layer와-task별-head)의 hard parameter sharing이다. 공유한 backbone은 모든 task의 gradient를 더한 방향으로, 각 head는 자기 task의 gradient로만 바뀐다([3.10장 §3.2](../part03-ml-basics/03-10-other-learning-paradigms.md#32-loss와-gradient-어느-weight가-무엇으로-바뀌나)). 이 장은 그 반대 끝, backbone을 아예 고정하고 head만 학습하는 경우를 잰다.

### 3.3 고정한다는 것

backbone을 고정하려면 두 가지를 한다. weight가 gradient를 받지 않게 하고, BN이 통계를 바꾸지 않게 한다. [4.6장 §4](../part04-deep-learning/04-06-regularization-normalization.md#4-batch-normalization)의 BN은 train mode에서 batch(배치) 통계로 normalize하면서 running 통계를 고치고, eval mode에서는 저장한 running 통계를 쓴다. `requires_grad_(False)`는 앞의 것만 막는다.

```python
import torch
from torch import nn

torch.manual_seed(0)
backbone = nn.Sequential(nn.Conv2d(3, 8, 3, 1, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU())
head = nn.Conv2d(8, 4, 1)
backbone.requires_grad_(False)                                # backbone weight는 gradient를 받지 않는다
opt = torch.optim.AdamW(head.parameters(), lr=0.001)          # optimizer에는 head만
for mode in ("train", "eval"):
    backbone.train(mode == "train")
    w0, m0 = backbone[0].weight.clone(), backbone[1].running_mean.clone()
    x, y = torch.rand(4, 3, 16, 16), torch.randint(0, 4, (4, 16, 16))
    loss = nn.functional.cross_entropy(head(backbone(x)), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(mode, "conv weight 그대로", torch.equal(backbone[0].weight, w0),
          "BN running_mean 그대로", torch.equal(backbone[1].running_mean, m0))
```

```text
train conv weight 그대로 True BN running_mean 그대로 False
eval conv weight 그대로 True BN running_mean 그대로 True
```

train mode에서는 convolution weight가 그대로인데도 BN의 `running_mean`이 바뀌었다. forward만 해도 batch 통계가 running 통계에 섞이기 때문이다. eval mode로 두어야 둘 다 그대로다. train mode의 BN은 running 통계만 바꾸는 것이 아니라 normalize에도 batch 통계를 쓰므로, 같은 이미지라도 함께 들어온 batch에 따라 출력이 달라진다.

> **표준과 관례** 고정하는 범위는 도구의 기본값으로 정해지기도 한다. torchvision의 `resnet_fpn_backbone`은 지정한 수만큼의 backbone layer만 학습하고 나머지를 고정하며(`trainable_layers` 기본 3), 기본 normalization layer가 `FrozenBatchNorm2d`다 [@Torchvision2026c]. 이 장의 측정은 backbone 전체를 고정하고 BN을 eval mode로 둔다.

### 3.4 측정: 고정한 backbone 위의 새 head

§3.1은 head가 shape만 맞으면 붙는다는 것을 보였다. 붙인 head가 실제로 배우는지는 backbone의 feature에 달렸다. [`frozen_head.py`](../code/part06/06-04-backbone-neck-head/README.md)는 작은 backbone에 §3.1의 segmentation head를 달고 네 조건을 비교한다.

| 항목 | 값 |
|---|---|
| 앞 task | 물체가 하나뿐인 이미지 4,000장(데이터 seed 64)의 3 class classification. $C_4$의 GAP 위 linear layer(128 → 3)를 head로 달고 backbone까지 학습한다. 코드 출력은 이것을 「사전 과제」라 부른다 |
| 새 task | train 4,000장(seed 61)의 semantic segmentation, 배경을 더한 4 class. head는 §3.1의 segmentation head($C_3$ 위 1×1 convolution 128 → 4와 8배 bilinear upsampling, parameter 516개) |
| (가) | 앞 task로 학습한 backbone을 고정하고 새 head만 학습한다 |
| (나) | 무작위 초기값 backbone을 그대로 고정하고 새 head만 학습한다. BN의 running 통계는 초기값(평균 0, variance(분산) 1)이다 |
| (나′) | 같은 무작위 초기값 backbone의 BN running 통계만 새 task의 train 이미지로 다시 센 뒤 고정하고, 새 head만 학습한다 |
| (다) | 무작위 초기값에서 backbone까지 새 task로 학습한다 |
| 학습 | AdamW, learning rate(학습률) 0.001, weight decay(가중치 감쇠) 기본값 0.01, batch 32, 앞 task 2,000 step, 새 task 600 step. 고정은 §3.3대로 `requires_grad_(False)`와 eval mode다 |
| BN 통계 다시 세기 | (나′)만 한다. weight는 그대로 두고 BN마다 running 통계를 지운 뒤, train 4,000장을 32장씩 train mode로 한 번 forward해(gradient 없이) batch 통계들의 평균을 running 통계로 삼는다. 그 뒤 eval mode로 고정한다 |
| seed | 모델 seed 5~9. seed $s$에서 backbone은 `torch.manual_seed(s)` 뒤에, 새 head는 `torch.manual_seed(100 + s)` 뒤에 만들어 네 조건의 초기값이 같다 |
| 평가 | test 500장(seed 63)의 mIoU(표 아래에서 정의한다) |

앞 task를 거의 배우지 못한 backbone으로는 옮겨 간 것을 재기 어렵다. 그래서 앞 task의 step 수는 시험 seed 0·1로 train accuracy가 0.9 이상에 닿는 값을 찾아 2,000 step으로 정했다. (나)만으로는 무작위 feature와 공정하게 비교하기 어렵다. eval mode의 BN은 running 통계로 normalize하는데, 초기값(평균 0, variance 1)으로는 사실상 normalize하지 않아 (나)의 $C_3$ 값이 학습한 backbone보다 아주 작다(§3.5의 표). `nn.Conv2d`의 기본 초기값은 weight를 $U(-\sqrt{k}, \sqrt{k})$에서 뽑고, $k$는 입력 channel 수에 kernel의 칸 수(3×3이면 9)를 곱한 값의 역수다 [@PyTorch2026]. 이 값에서는 [4.7장 §4.3](../part04-deep-learning/04-07-training-stability.md#43-pytorch의-기본값과-nninit)의 `nn.Linear`처럼 convolution과 ReLU를 지날 때마다 값이 줄어드는데, eval mode의 BN은 이것을 다시 키우지 않는다. seed 5~9의 무작위 backbone에 test 앞 100장을 넣으면 값의 제곱 평균의 제곱근이 입력의 0.5745에서 $C_0$의 0.1547~0.2786, $C_3$의 0.0146~0.0264로 stage마다 줄었다. 그래서 weight는 무작위 그대로 두고 값의 크기만 맞춘 (나′)를 함께 둔다.

mean intersection over union(mIoU)는 class마다 정답 픽셀과 예측 픽셀의 IoU, 곧 겹친 픽셀 수를 합친 영역의 픽셀 수로 나눈 값을 구해 class 수로 평균한 값이다 [@Long2015]. 이 장은 test 500장 전체 픽셀로 confusion matrix(혼동 행렬)를 하나로 쌓아 배경을 포함한 네 class로 평균하고, 자세한 정의와 집계 방식은 [6.8장](06-08-segmentation-evaluation.md#2-class별-iou와-miou)에서 본다. [6.7장 §2.7](06-07-segmentation.md#27-실험-upsampling-방식과-skip)과 6.8장의 측정은 주로 배경을 뺀 물체 세 class로 평균하므로 이 장의 수치와 나란히 놓지 않는다. 조건, 설정, 판정 기준은 확인 seed 5~9의 결과를 보기 전에 정했다. 기준은 「(가)가 다섯 seed 모두 (나′)보다 mIoU가 높은가」였다.

| 조건 | test mIoU(seed 5~9) | 평균 ± standard deviation(표준편차) | 물체 세 class의 IoU 범위 | 학습으로 바뀐 parameter |
|---|---|---|---|---|
| (가) 앞 task backbone 고정 | 0.4477 · 0.4983 · 0.4916 · 0.4643 · 0.3301 | 0.4464 ± 0.0682 | 0.1146~0.4588 | 516 |
| (나) 무작위 backbone 고정 | 0.2129 · 0.2129 · 0.2129 · 0.2129 · 0.2129 | 0.2129 ± 0.0000 | 0 | 516 |
| (나′) 무작위 backbone, BN 통계 다시 세기 | 0.2236 · 0.2228 · 0.2188 · 0.2192 · 0.2173 | 0.2203 ± 0.0027 | 0.0003~0.0241 | 516 |
| (다) 전체 학습 | 0.8088 · 0.8206 · 0.8150 · 0.8141 · 0.8146 | 0.8146 ± 0.0042 | 0.6786~0.8146 | 303,380 |

앞 task의 train accuracy(4,000장, eval mode)는 seed 5~9에서 1.0000 · 0.9893 · 0.9840 · 0.9973 · 0.6915였다. 다섯 seed 가운데 넷이 0.9를 넘었고, seed 9는 0.6915에 그쳤다.

(나)는 다섯 seed 모두 물체 세 class의 IoU가 0이었다. 모든 픽셀을 배경으로 예측했다는 뜻이다. 그러면 배경의 IoU는 test 픽셀 가운데 배경의 비율인 0.8516이 되고, mIoU는 그것을 4로 나눈 0.2129다.

(가)는 다섯 seed 모두 (나′)보다 mIoU가 0.1127~0.2755 높아 미리 정한 기준을 만족했다. 차이가 가장 작은 것은 앞 task를 덜 배운 seed 9였다. (나′)는 (나)보다 0.0044~0.0107 높았을 뿐 물체 class의 IoU가 0.0241 이하라, 값의 크기를 맞춘 무작위 feature 위에서도 head는 거의 배경만 예측했다. 같은 head 초기값, 같은 batch 순서에서 backbone만 다르므로, (가)의 head가 물체를 어느 정도 가려낸 것은 앞 task로 배운 feature 덕으로 볼 수 있다. 물체 하나의 모양을 맞히며 배운 feature가 픽셀마다 class를 매기는 새 task로 옮겨 간 것이다.

다만 (다)는 다섯 seed 모두 (가)보다 mIoU가 0.3222~0.4845 높았다. 옮겨 온 feature를 고정한 채 head만 학습해서는 새 task로 backbone까지 학습한 것에 크게 못 미쳤다. (다)에서 바뀐 parameter 303,380개는 backbone의 $C_0 \sim C_3$ 302,864개와 head 516개다. head가 $C_3$만 쓰므로 $C_4$는 gradient를 받지 않는다(§2.2).

### 3.5 결과를 본 뒤 더한 측정: 거꾸로 바꿔 끼우기

§3.4는 classification으로 배운 backbone에 segmentation head를 바꿔 끼웠다. 이 절은 방향을 거꾸로 해, segmentation으로 잘 배운 backbone에 classification head를 바꿔 끼운다. 이 측정은 §3.4처럼 결과를 보기 전에 정한 것이 아니라 결과를 본 뒤 더한 것이다. `frozen_head.py --swap`은 seed 5~9마다 다음을 한다.

- (다)를 §3.4와 똑같이 다시 학습한다. 다섯 seed의 test mIoU가 §3.4의 (다)와 소수점 끝자리까지 같았다.
- **(라)** (다)로 segmentation을 학습한 backbone을 고정하고, $C_4$의 GAP 위에 새 classification head(linear layer 128 → 3)를 단다. §3.4 앞 task의 데이터(seed 64)로 600 step 학습한다.
- **(마)** 무작위 초기값 backbone을 고정하고 같은 head를 같은 방법으로 학습한다.
- 평가는 이 측정에만 쓰려고 새로 만든 물체 하나짜리 test 500장(seed 65)의 accuracy다. 가장 많은 class는 삼각형으로 184장(36.8%)이다.

| 조건 | test accuracy(seed 5~9) | 평균 ± standard deviation |
|---|---|---|
| (라) segmentation으로 학습한 backbone 고정 | 0.848 · 0.896 · 0.876 · 0.824 · 0.834 | 0.8556 ± 0.0299 |
| (마) 무작위 backbone 고정 | 0.368 · 0.334 · 0.368 · 0.352 · 0.368 | 0.3580 ± 0.0151 |

(라)는 다섯 seed 모두 (마)보다 0.466~0.562 높았다. segmentation으로 배운 feature 위에서는 고정한 채 linear layer 하나만 학습해도 classification을 했다. (라)의 $C_4$는 weight가 무작위 초기값 그대로라는 점도 함께 본다. (다)의 head가 $C_3$만 써서 $C_4$는 gradient를 받지 않았기 때문이다. 다만 (다)의 train mode forward가 $C_4$의 BN running 통계는 고쳤다(§3.3). (마)는 세 seed에서 모든 이미지를 삼각형으로 답해 accuracy가 삼각형의 비율 0.368이었다.

(나)와 (마)의 고정한 무작위 backbone은 내는 값의 크기부터 학습한 backbone과 다르다. test 앞 100장에서 $C_3$ 출력의 standard deviation을 재면 다음과 같았다.

| backbone과 mode | $C_3$ 출력의 standard deviation(seed 5~9) |
|---|---|
| 무작위 초기값, eval mode(running 통계 평균 0·variance 1) | 0.0124~0.0224 |
| 같은 무작위 초기값, train mode(batch 통계) | 0.8271~0.8350 |
| 같은 무작위 초기값, BN 통계를 train 이미지로 다시 센 eval mode(§3.4의 (나′)) | 0.7974~0.8495 |
| (다)로 학습한 backbone, eval mode | 1.0848~1.1215 |

eval mode의 무작위 backbone은 $C_3$의 값이 학습한 backbone보다 약 50~90배 작았다. 같은 무작위 backbone을 batch 통계로 normalize하거나 BN 통계를 다시 세면 값의 크기는 학습한 backbone과 비슷해진다. 그러나 그 위에서 segmentation head를 학습한 §3.4의 (나′)도 mIoU가 (나)보다 0.0044~0.0107 높았을 뿐이다. 이 설정의 segmentation에서는 값의 크기만으로 (나)가 배우지 못한 것을 설명할 수 없었다. (마)의 classification head를 BN 통계를 다시 센 backbone 위에 다는 조건은 재지 않았다. 「무작위 feature는 쓸모가 없다」는 결론은 이 측정에서 나오지 않는다. Yosinski 등이 단 단서처럼 무작위 feature의 성능은 구조와 조건에 따라 다르다 [@Yosinski2014].

> **주의** §3.4·§3.5는 64×64 합성 도형, 이 작은 backbone, 앞 task 2,000 step과 새 head 600 step이라는 「이 설정에서」의 결과다. 앞 task를 덜 배운 seed 9에서 (가)가 가장 낮았듯이 (가)는 앞 task의 학습 정도에 따라 달라질 수 있다. head를 더 오래 학습하거나 키우면 (나′)도 달라질 수 있고, 이 장은 그 조건을 재지 않았다. §3.5는 결과를 본 뒤 더한 측정이다.

## 4. neck: 크기가 다른 물체와 FPN

### 4.1 깊은 feature와 얕은 feature

backbone의 stage 출력은 해상도가 서로 다르지만 그대로 쓰기에는 성질도 다르다. 해상도가 다른 map을 쌓은 것을 pyramid, 그 가운데 해상도 하나의 map을 level이라 부른다. $C_\ell$의 $\ell$이 level 번호(stride $2^\ell$)이고, 뒤에 나오는 FPN 출력 $P_\ell$과 §4.5 식의 $k$도 같은 번호를 쓴다. Lin 등은 feature 계층이 해상도가 다른 map을 내지만 depth(깊이) 차이 때문에 level 사이의 semantic gap이 크고, 해상도 높은 map은 low-level feature라 물체를 알아보는 표현력이 떨어진다고 쓴다 [@Lin2017]. semantic gap은 물체가 무엇인지 알아보는 데 쓰이는 정보, 곧 semantic(의미론적) 정보의 수준 차이를 말한다. 반대로 얕은 map은 semantic 정보는 약하지만 subsampling을 덜 거쳐 activation의 위치가 더 정확하다 [@Lin2017]. 그러면서도 해상도 높은 map은 작은 물체를 찾는 데 중요하다 [@Lin2017]. §2.3에서 본 대로, 이 부의 작은 물체는 $C_3$에서 한 칸이 채 안 되고, 중간 크기 물체도 $C_4$에서는 한 칸보다 작다.

깊은 map은 semantic 정보가 강하고 거칠며, 얕은 map은 위치가 정확하고 semantic 정보가 약하다. 크기가 다른 물체를 모두 찾으려면 두 성질을 다 가진 feature map이 여러 해상도에서 필요하다. neck이 그 일을 한다.

### 4.2 여러 해상도를 쓰는 네 방식

Lin 등의 그림 1은 여러 해상도의 feature를 얻는 방식을 넷으로 나눈다.

| 방식 | 하는 일 | 대가 |
|---|---|---|
| (a) 이미지 pyramid | 이미지를 여러 크기로 줄여 크기마다 feature를 따로 계산한다 [@Lin2017] | 물체 크기가 바뀌어도 level이 바뀌어 상쇄되므로 scale에 불변이다 [@Lin2017]. 그러나 추론 시간이 크게(예: 네 배) 늘고 메모리 때문에 end-to-end 학습이 어려워 보통 test 때만 쓴다 [@Lin2017] |
| (b) feature map 하나 | 마지막 단일 scale feature만 쓴다 [@Lin2017] | 빠르다. 여러 크기를 map 하나가 맡는다 |
| (c) feature 계층을 그대로 | backbone이 계산한 여러 stage의 map에서 따로 예측한다 [@Lin2017] | 얕은 map은 semantic 정보가 약하다. SSD는 이를 피하려고 network 위쪽(VGG의 conv4_3)부터 새 layer를 더해 pyramid를 만들어, 해상도 높은 map을 다시 쓰지 못한다 [@Lin2017] |
| (d) FPN | (c)의 계층에 위에서 내려오는 경로를 더해 모든 level을 semantic 정보가 강한 map으로 만든다 [@Lin2017] | (b)·(c)처럼 빠르면서 더 정확하다 [@Lin2017] |

SSD는 (c)의 예다. 잘린 base network 끝에 크기가 점점 줄어드는 convolution feature layer를 더해 여러 scale에서 예측하고, 예측하는 convolution은 feature layer마다 다르다 [@Liu2016]. SSD300은 conv4_3, conv7(fc7), conv8_2, conv9_2, conv10_2, conv11_2 여섯 곳에서 예측한다 [@Liu2016]. 예측 layer 수를 줄이면(전체 box 수는 약 8732개로 맞추고) PASCAL VOC2007 test mAP가 74.3에서 62.4로 단조롭게 떨어졌다 [@Liu2016]. 저자들은 SSD가 작은 물체에서 더 약한 까닭을, 작은 물체의 정보가 맨 위 layer에는 남지 않을 수 있기 때문이라고 본다 [@Liu2016]. SSD처럼 여러 layer에서 예측하는 방법도 feature나 점수를 서로 합치지는 않는다 [@Lin2017].

### 4.3 FPN의 세 경로

FPN은 임의 크기의 이미지 한 장을 받아, 입력 이미지에 비례하는 크기의 feature map을 여러 level에서 fully convolutional하게 내고, 이 과정은 backbone 구조와 무관하다 [@Lin2017]. fully convolutional은 fully connected layer 없이 convolution만으로 계산한다는 뜻이라, 입력 크기가 달라도 같은 weight를 그대로 쓴다. Lin 등은 FPN을 top-down 구조와 lateral connection으로 모든 scale에서 semantic 정보가 강한 feature map을 만드는 방법으로 요약한다 [@Lin2017]. 경로는 셋이다.

![FPN의 세 경로](../figures/06-04-fpn.svg)

그림: 왼쪽 열은 backbone의 bottom-up pathway, 가운데 열은 top-down pathway, 오른쪽 열이 출력이다. 정사각형은 feature map의 가로세로가 클수록 크게 그렸고, 크기의 비율은 맞추지 않았다. 초록 화살표가 lateral connection(1×1 convolution)이고, ⊕는 원소별 덧셈이다.

- **bottom-up pathway.** backbone의 forward 계산이다(§2.1). 이 장의 그림과 코드는 작은 backbone의 $C_2 \sim C_4$를 쓴다.
- **top-down pathway.** 거친 map의 해상도를 2배로 키우고, 방식은 단순하게 nearest neighbor upsampling이다 [@Lin2017]. 반복을 시작할 때는 가장 거친 $C_5$에 1×1 convolution을 붙여 출발 map을 만든다 [@Lin2017].
- **lateral connection.** 키운 map을, 1×1 convolution으로 channel을 줄인 같은 크기의 bottom-up map과 원소별 덧셈으로 합치고, 해상도가 가장 높은 map이 나올 때까지 반복한다 [@Lin2017].

합친 map마다 3×3 convolution을 붙여 upsampling의 aliasing(앨리어싱) 효과를 줄이고, 그 결과가 $\{C_2, C_3, C_4, C_5\}$와 공간 크기가 같은 $\{P_2, P_3, P_4, P_5\}$다 [@Lin2017]. 모든 level이 classifier(분류기)와 regressor를 공유하므로 모든 feature map의 channel 수 $d$를 고정하고, 논문은 $d = 256$으로 둔다 [@Lin2017]. 더한 layer에는 비선형 함수가 없고, 넣어도 영향이 작았다 [@Lin2017]. 연결 부분을 더 정교하게(예: 여러 layer의 residual block) 해도 결과는 조금만 나아졌다 [@Lin2017].

top-down의 2배 upsampling은 [5.1장 §4.5](../part05-architectures/05-01-cnn.md#45-transposed-convolution과-upsampling-심화)의 nearest interpolation이고, weight를 배우는 transposed convolution이 아니다. PyTorch의 `F.interpolate`는 `mode` 기본값이 `'nearest'`이고 [@PyTorch2026l], 이것과 `'nearest-exact'`가 같은 픽셀을 고르지 않을 수 있다는 것은 [6.1장 §2.1](06-01-image-data.md#21-크기를-바꾸는-방식)에서 보았다. [`fpn.py`](../code/part06/06-04-backbone-neck-head/README.md)로 4×4와 8×8 map을 2배로 키우면 `scale_factor=2`의 `'nearest'`, 목표 크기를 `size`로 준 `'nearest'`, `'nearest-exact'`, 행과 열을 두 번씩 반복한 `repeat_interleave`의 결과가 모두 같았다(최대 차이 0.0). 정수 2배에서는 네 방법이 칸마다 같은 원래 칸을 고른다. torchvision의 FPN은 위 level 결과를 `F.interpolate(size=lateral 크기, mode="nearest")`로 키워 lateral 결과와 더하고, 합에 3×3 layer block을 건다 [@Torchvision2026c]. 이 layer block과 1×1 inner block에는 activation이 없다 [@Torchvision2026c].

Lin 등은 각 경로의 몫을 ablation으로 쟀다. 아래는 모두 COCO minival(5k장), trainval35k로 학습, ResNet-50, 입력 짧은 변 800픽셀 조건이다. average recall(AR, 평균 재현율)은 proposal이 정답 물체를 얼마나 찾는지 재는 지표이고, AR1k는 이미지당 proposal 1,000개에서 잰 값이다.

| 비교 | 결과 |
|---|---|
| RPN에 FPN을 쓰면 | AR1k가 $C_4$ 단일 map baseline(기준선) 48.3에서 56.3으로 8.0점, 작은 물체의 AR1k가 32.0에서 44.9로 12.9점 올랐다 [@Lin2017] |
| top-down 없이 bottom-up map에 1×1·3×3만 붙이면 | RPN baseline과 비슷하고 FPN에 크게 뒤졌다. 저자들은 level 사이 semantic gap을 까닭으로 추측한다 [@Lin2017] |
| lateral connection 없이 top-down만 | semantic 정보가 강하고 해상도도 높지만, 저자들은 down·upsampling을 여러 번 거쳐 위치가 정확하지 않다고 본다. 잰 결과는 FPN의 AR1k가 10점 높았다 [@Lin2017] |
| 해상도가 가장 높은 $P_2$ 하나에 모든 anchor(750k개) | baseline보다 낫지만 FPN보다 못했다. anchor 수를 늘리는 것만으로는 충분하지 않다 [@Lin2017] |
| 고정한 proposal 위 Fast R-CNN | FPN이 $C_4$ baseline보다 average precision(AP, 평균 정밀도) 2.0점(31.9 → 33.9), 작은 물체 AP 2.1점 높았다 [@Lin2017] |

AP는 [6.6장](06-06-detection-evaluation.md#3-detection의-ap)에서 정의한다. 표의 수치는 이 조건의 값이고, 이 장의 64×64 합성 도형 측정과 나란히 놓지 않는다.

### 4.4 직접 구현: 작은 backbone 위의 FPN

작은 backbone의 $C_2 \sim C_4$(64·128·128 channel) 위에 FPN을 짠다. Lin 등은 $d = 256$을 쓰지만, 이 backbone은 가장 넓은 stage가 128 channel이라 이 장은 $d$를 64로 골랐다.

```python
import torch
from torch import nn

class FPN(nn.Module):
    def __init__(self, in_channels, d):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, d, 1) for c in in_channels])           # lateral 1×1
        self.output = nn.ModuleList([nn.Conv2d(d, d, 3, padding=1) for _ in in_channels])  # 합마다 3×3
    def forward(self, feats):                                 # 해상도가 높은 것부터 [C2, C3, C4]
        p = self.lateral[-1](feats[-1])                       # 가장 거친 level에서 시작
        outs = [self.output[-1](p)]
        for i in range(len(feats) - 2, -1, -1):               # top-down: 2배 nearest 후 더하기
            p = self.lateral[i](feats[i]) + nn.functional.interpolate(p, scale_factor=2, mode="nearest")
            outs.insert(0, self.output[i](p))
        return outs                                           # [P2, P3, P4]

torch.manual_seed(0)
feats = [torch.randn(2, c, s, s) for c, s in ((64, 16), (128, 8), (128, 4))]   # C2, C3, C4
fpn = FPN([64, 128, 128], d=64)
print([tuple(p.shape) for p in fpn(feats)], sum(p.numel() for p in fpn.parameters()))
```

```text
[(2, 64, 16, 16), (2, 64, 8, 8), (2, 64, 4, 4)] 131456
```

$P_2 \sim P_4$는 $C_2 \sim C_4$와 공간 크기가 같고 channel은 모두 64다. parameter는 lateral 1×1이 $64 \cdot 64 + 64 = 4{,}160$, $128 \cdot 64 + 64 = 8{,}256$, $8{,}256$이고, 3×3 셋이 $3 \times (9 \cdot 64 \cdot 64 + 64) = 110{,}784$다. 더하면 131,456개이고 그 84%가 3×3 convolution이다. 이 FPN에는 비선형 함수가 없다. lateral·덧셈·upsampling·3×3이 모두 linear라, FPN 전체가 입력 feature들의 linear 함수다.

$C_4$의 위치 하나가 $P_2$에 닿는 길을 따라가 보면 top-down이 하는 일이 드러난다. $C_4$에 lateral 1×1을 건 map(코드의 첫 `p`) 한 칸의 값은 nearest upsampling으로 level 3 합의 2×2 칸에, 그 합이 다시 level 2 합의 4×4 칸에 그대로 더해진다. 3×3 convolution은 각 합에서 옆으로 갈라져 $P_\ell$을 내므로, $P_4$ 자체는 아래 level로 내려가지 않는다. 위 코드의 FPN에서 $P_4$를 내는 3×3 weight만 따로 바꿔 보면 $P_3$·$P_2$는 그대로였고, $C_4$의 lateral 1×1을 바꾸면 $P_3$·$P_2$가 바뀌었다. 그래서 $P_2$의 한 칸은 자기 자리의 $C_2$(위치가 정확한 얕은 feature)와 그 칸을 덮는 $C_3$·$C_4$ 칸(semantic 정보가 강한 깊은 feature)을 함께 받는다.

torchvision의 `resnet_fpn_backbone`도 같은 구조다. 기본으로 ResNet의 layer1~layer4 출력을 FPN에 넣고 출력 channel은 256이다 [@Torchvision2026c]. 마지막 FPN map에 kernel 1, stride 2인 max pooling(사실상 한 칸 건너 고르기)을 걸어 level을 하나 더하는 `LastLevelMaxPool`을 둔다 [@Torchvision2026c]. 그래서 resnet50 예에서 64×64 입력은 256 channel의 16×16, 8×8, 4×4, 2×2 map과 1×1 pool map을 낸다 [@Torchvision2026c]. §2.1의 표와 같은 셈이다. 원 논문도 넓이 $512^2$ anchor를 덮으려고만 $P_5$를 stride 2로 subsampling한 $P_6$를 두고, Fast R-CNN detector는 $P_6$를 쓰지 않는다 [@Lin2017].

### 4.5 어느 level이 어느 물체를 맡나

level이 여럿이면 물체마다 어느 level에서 볼지를 정해야 한다. Lin 등은 두 곳에서 이것을 정한다.

**RPN.** level마다 한 scale의 anchor를 둔다. $P_2 \sim P_6$에 넓이 $32^2$부터 $512^2$까지의 anchor를 하나씩, aspect ratio(종횡비)는 1:2·1:1·2:1 셋을 두어 pyramid 전체에 anchor가 15종류다 [@Lin2017]. 이 head(3×3 convolution과 1×1 convolution 둘)는 모든 level이 parameter를 공유하고, 공유하지 않아도 accuracy가 비슷했다 [@Lin2017]. 저자들은 이것이 pyramid의 모든 level이 비슷한 수준의 semantic 정보를 담는다는 것을 보여 준다고 해석한다 [@Lin2017]. 반대로 level 사이 semantic gap이 큰 bottom-up map 위(§4.3 표의 둘째 행)에서는 head를 level마다 따로 두어도 성능이 비슷하게 떨어졌고, 저자들은 이 문제를 level별 head로 간단히 고칠 수 없다고 쓴다 [@Lin2017].

**RoI.** 입력 이미지 위 폭 $w$, 높이 $h$인 RoI를 level $P_k$에 배정하는 식은 다음과 같다 [@Lin2017].

$$k = \left\lfloor k_0 + \log_2\!\left(\sqrt{wh}\,/\,224\right) \right\rfloor$$

224는 ImageNet pre-training의 표준 크기이고, $k_0$는 넓이 $224^2$인 RoI가 갈 level이다 [@Lin2017]. $\lfloor \cdot \rfloor$는 내림이다. Lin 등은 $C_4$를 단일 map으로 쓰는 ResNet 기반 Faster R-CNN에 맞춰 $k_0 = 4$로 둔다 [@Lin2017]. RoI의 크기 $\sqrt{wh}$가 반이 되면(가로·세로가 모두 반이 되면) $\log_2$가 1 줄어 해상도가 한 단계 높은 level로 간다. 예를 들어 224의 절반 크기면 $k = 3$이다 [@Lin2017].

```python
import math

def level(w, h, k0=4, k_min=2, k_max=5):                      # Lin 등 식 (1), 224는 ImageNet pre-training 크기
    k = math.floor(k0 + math.log2(math.sqrt(w * h) / 224))
    return k, min(max(k, k_min), k_max)                       # 있는 level 범위로 자르기(구현 관례)

for w, h in ((224, 224), (112, 112), (448, 448), (300, 150), (32, 32), (1024, 800)):
    print((w, h), round(math.sqrt(w * h), 1), level(w, h))
```

```text
(224, 224) 224.0 (4, 4)
(112, 112) 112.0 (3, 3)
(448, 448) 448.0 (5, 5)
(300, 150) 212.1 (3, 3)
(32, 32) 32.0 (1, 2)
(1024, 800) 905.1 (6, 5)
```

300×150은 넓이로 본 한 변 $\sqrt{wh}$가 212.1로 224보다 조금 작아 $4 + \log_2(212.1/224) = 3.92$이고, 내림으로 $P_3$에 간다. 32×32는 $k = 1$, 1024×800은 $k = 6$이 나오지만 그런 level은 없다.

> **표준과 관례** Lin 등의 식 (1)에는 level 범위를 자르는 규칙이 없다 [@Lin2017]. torchvision의 `LevelMapper`는 이 식을 canonical scale 224, canonical level 4로 계산하되 내림 전에 $10^{-6}$을 더하고, 결과를 있는 level 범위 $[k_{\min}, k_{\max}]$로 자른다 [@Torchvision2026c]. 위 코드의 오른쪽 값이 그렇게 자른 값이다. 224와 $k_0 = 4$도 ImageNet pre-training과 ResNet의 $C_4$에 맞춘 값이다.

이 식을 64×64 합성 도형에 그대로 쓰면 어떻게 될까. 가장 큰 물체($\sqrt{wh} = 24$)도 $4 + \log_2(24/224) = 0.78$이라 $k = 0$이고, 자르면 모든 물체가 $P_2$로 간다. 식의 상수가 224 크기의 입력과 ResNet의 level에 묶여 있기 때문이다. 이 부의 데이터에서는 stride로 직접 센다. [`fpn.py`](../code/part06/06-04-backbone-neck-head/README.md)로 train 14,004개 물체의 $\sqrt{wh}$를 level의 stride로 나누면 10·50·90% 분위가 $P_2$(stride 4)에서 1.87·3.5·5.37칸, $P_3$(stride 8)에서 0.94·1.75·2.69칸, $P_4$(stride 16)에서 0.47·0.88·1.34칸이다. 물체 대부분이 $P_2$에서는 몇 칸에 걸치고 $P_4$에서는 한 칸보다 작다. anchor 크기를 데이터로 고르는 법은 [6.5장 §4.5](06-05-detection-classic.md#45-데이터로-anchor-크기-고르기)에서 본다.

### 4.6 FPN 다음의 neck

FPN의 정보는 위에서 아래로 한 방향으로만 흐른다. Tan 등은 이것을 기존 top-down FPN의 한계로 짚는다 [@Tan2020]. PANet은 bottom-up path augmentation으로 아래 layer와 맨 위 feature 사이의 정보 경로를 줄인다 [@Liu2018]. 낮은 level에 있는 정확한 위치 신호로 feature pyramid를 강화하려는 것이다 [@Liu2018]. Tan 등의 비교에서 PANet은 FPN·NAS-FPN보다 정확했지만 parameter와 계산이 더 들었다 [@Tan2020]. BiFPN은 입력이 하나뿐인 node를 없애고, 같은 level의 원래 입력에서 출력으로 가는 경로를 더하며, 양방향 경로 하나를 layer 하나로 보아 여러 번 반복한다 [@Tan2020]. 또 입력 feature마다 중요도를 배우는 weight를 두고 top-down과 bottom-up 융합을 반복한다 [@Tan2020]. YOLOv4는 backbone의 여러 level을 모으는 방법으로 YOLOv3가 쓴 FPN 대신 PANet을 쓰고, 논문은 이것을 parameter aggregation이라 부른다 [@Bochkovskiy2020]. YOLOv4 전체는 CSPDarknet53 backbone, SPP 추가 module, PANet 경로 집계 neck, YOLOv3(anchor 기반) head로 짜였다 [@Bochkovskiy2020].

> **핵심** 깊은 feature는 semantic 정보가 강하고 거칠며, 얕은 feature는 위치가 정확하고 semantic 정보가 약하다. FPN은 거친 map을 2배 nearest upsampling으로 키워 내려오며 1×1 convolution으로 맞춘 얕은 map을 더하고, 합마다 3×3 convolution을 걸어 모든 level에서 channel이 같은 $P_\ell$을 낸다. 작은 물체는 해상도가 높은 level, 큰 물체는 거친 level이 맡는다.

## 5. 조립해 보기

backbone, FPN, 위치마다의 head를 하나로 묶는다. head는 모든 level이 공유하는 3×3 convolution(64 → 64) + ReLU + 1×1 convolution(64 → $A(5 + K)$)이고, $A = 3$, $K = 3$이다. Lin 등의 RPN처럼 모든 level에 같은 head를 건다. 이 조립은 shape를 보이는 예이고 학습하지 않는다. [6.5장 §7](06-05-detection-classic.md#7-작은-detector-학습)에서 학습하는 detector는 FPN 없이 $C_3$ 하나에 head를 단다(까닭은 [6.5장 §4.6](06-05-detection-classic.md#46-stride와-anchor-위치)). 이 부의 어느 장도 FPN을 단 detector를 학습하지 않으므로, FPN의 효과는 §4.3 표의 출처 수치로만 본다. [`fpn.py`](../code/part06/06-04-backbone-neck-head/README.md)로 세면 다음과 같다.

| 부품 | parameter | 몫 | 출력 |
|---|---|---|---|
| backbone(작은 backbone) | 614,928 | 78.3% | $C_2$ `(B, 64, 16, 16)`, $C_3$ `(B, 128, 8, 8)`, $C_4$ `(B, 128, 4, 4)` |
| neck(FPN, $d = 64$) | 131,456 | 16.7% | $P_2 \sim P_4$ `(B, 64, 16·8·4, 16·8·4)` |
| head(공유) | 38,488 | 4.9% | level마다 `(B, 24, 16, 16)`, `(B, 24, 8, 8)`, `(B, 24, 4, 4)` |
| 전체 | 784,872 | | |

head는 $9 \cdot 64 \cdot 64 + 64 = 36{,}928$에 $64 \cdot 24 + 24 = 1{,}560$을 더한 38,488개다. 위치는 $256 + 64 + 16 = 336$개이고, 위치마다 anchor 3개라 이미지 한 장에 예측이 1,008개, 예측 하나에 숫자가 8개다. 이 조립에서는 FPN이 $C_4$를 쓰므로 backbone의 parameter가 모두 쓰인다.

규모를 키워도 parameter 대부분이 backbone에 있다는 점은 같다. 비교하려고 위 표와 달리 backbone을 분모로 세면, 작은 모델의 FPN 131,456개는 backbone 614,928개의 21.4%다. ResNet-50의 $C_2 \sim C_5$ 위에 $d = 256$인 FPN을 같은 방식으로 세면 lateral 984,064개와 3×3 2,360,320개로 3,344,384개다. ResNet-50의 parameter 25,557,032개([5.2장 §5.3](../part05-architectures/05-02-vgg-resnet.md#53-stage와-resnet-183450))에서 fully connected layer 2,049,000개를 뺀 23,508,032개의 14.2%다.

이 장은 부품의 shape와 크기까지 본다. detection head가 무엇을 예측하고 어떤 loss로 배우는지는 [6.5장](06-05-detection-classic.md#6-loss), segmentation의 decoder는 [6.7장](06-07-segmentation.md#2-픽셀마다-분류-fcn과-u-net), pre-trained backbone을 내 데이터에 맞춰 더 학습하는 일은 9.1장, 모델을 줄이는 방법은 13.1장, 문제에 맞는 backbone을 고르는 일은 14.4장에서 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| backbone과 encoder | 둘 다 입력을 숫자 배열(feature)로 바꾸는 앞부분이다. backbone은 detection 문헌과 도구가 쓰는 이름이고 여러 stage의 feature map을 꺼내 쓰는 것을 전제한다. encoder(인코더)는 [5.7장](../part05-architectures/05-07-encoder-decoder.md)에서 decoder와 쌍을 이루는 이름이다. segmentation 모델은 같은 부분을 encoder라고도 부른다([6.7장](06-07-segmentation.md#24-u-net-대칭-경로와-이어-붙이기)) |
| neck과 decoder | neck은 backbone과 head 사이에서 여러 stage의 feature map을 모아 다듬는다. decoder는 출력을 만드는 부분이고, segmentation에서는 해상도를 입력 크기로 되돌리는 쪽을 가리킨다. FPN도 top-down으로 해상도를 키우지만 출력은 여러 level의 feature map이고 task의 답은 head가 낸다 |
| head와 attention head | 이 장의 head는 모델 끝의 task 출력 부분이다. multi-head attention의 head는 attention을 나란히 계산하는 단위 하나다([5.5장 §6](../part05-architectures/05-05-attention.md#6-multi-head-attention)) |
| stride와 stage | stage는 같은 해상도로 이어지는 layer 묶음이다. layer의 stride는 창을 한 번에 옮기는 칸 수이고, feature map의 stride는 그 앞 layer stride의 곱으로 한 칸이 입력에서 몇 픽셀 간격인지다(§2.3 코드의 `jump`). 이 장의 backbone은 stage마다 feature map의 stride가 2배가 된다 |
| $C_\ell$과 $P_\ell$ | $C_\ell$은 backbone stage의 출력이고 channel이 stage마다 다르다. $P_\ell$은 FPN의 출력이고 크기가 $C_\ell$과 같으며 channel은 모두 $d$다 |
| FPN의 upsampling과 transposed convolution | FPN의 top-down은 parameter 없는 nearest interpolation이다. transposed convolution은 weight를 배우는 upsampling이다([5.1장 §4.5](../part05-architectures/05-01-cnn.md#45-transposed-convolution과-upsampling-심화)) |
| backbone 고정과 `requires_grad_(False)` | `requires_grad_(False)`는 weight만 막는다. train mode의 BN은 forward만으로 running 통계를 바꾸므로 eval mode로도 두어야 backbone이 그대로다(§3.3) |

## 정리

- 비전 모델은 backbone, neck, head로 나눠 부른다. backbone은 이미지를 feature map으로 바꾸고, neck은 여러 stage의 feature map을 모아 다듬고, head는 task의 출력을 낸다. YOLOv4 논문과 MMDetection이 쓰는 관례이고 공식 표준이 아니며, YOLO v1처럼 neck이 없는 모델도 있다.
- ResNet 같은 CNN backbone은 흔히 stage마다 해상도를 반으로 줄인다. ResNet의 $C_2 \sim C_5$는 stride 4·8·16·32이고, 224 입력에서 56·28·14·7, 640 입력에서 160·80·40·20이다. 이 부의 작은 backbone은 64×64 입력에서 $C_0 \sim C_4$(stride 1~16)를 내고 parameter가 614,928개이며, 그 50.7%가 해상도가 가장 낮은 $C_4$에 있다. stage별 receptive field는 식과 gradient 측정이 모두 3·9·21·45·93이었다.
- head는 feature map의 shape만 맞으면 바꿔 단다. GAP와 linear layer는 이미지마다 답 하나(`(B, K)`), 1×1 convolution은 위치마다 답(`(B, A(5 + K), H, W)` 또는 `(B, K + 1, H, W)`)을 낸다. 위치마다 답할 수 있는 것은 convolution의 feature map이 위치를 지니기 때문이다.
- backbone을 고정하려면 `requires_grad_(False)`와 함께 eval mode로 두어야 한다. train mode의 BN은 forward만으로 running 통계를 바꾸었다.
- 이 장의 합성 도형 측정에서, 2,000 step 학습한 classification backbone을 고정한 segmentation head의 test mIoU는 0.4464 ± 0.0682로, BN 통계를 다시 센 무작위 backbone 고정(0.2203 ± 0.0027)보다 다섯 seed 모두 높았고 backbone까지 학습한 경우(0.8146 ± 0.0042)보다는 낮았다. 앞 task의 train accuracy가 0.6915에 그친 seed에서 (가)가 0.3301로 가장 낮았다. BN 통계를 초기값 그대로 둔 무작위 backbone은 다섯 seed 모두 배경만 예측했다(0.2129). 결과를 본 뒤 더한 측정에서 segmentation으로 학습한 backbone을 고정하고 classification head만 단 accuracy는 0.8556 ± 0.0299, 무작위 backbone은 0.3580 ± 0.0151이었다. eval mode의 무작위 backbone은 $C_3$ 값의 standard deviation이 0.0124~0.0224로 작았다.
- FPN은 bottom-up pathway의 $C_\ell$을 1×1 lateral connection으로 $d$ channel에 맞추고, 위 level의 합(3×3 앞의 map)을 2배 nearest upsampling해 더하고, 합마다 3×3 convolution을 걸어 $P_\ell$을 낸다. 비선형 함수가 없고, 모든 level이 head를 공유한다. 정수 2배에서는 `'nearest'`와 `'nearest-exact'`가 같은 결과를 냈다. 작은 backbone 위 $d = 64$인 FPN은 131,456개이고, backbone·neck·head를 조립하면 parameter의 78.3%가 backbone이다.
- RoI는 다음 식으로 level $k$를 고른다.

    $$k = \lfloor k_0 + \log_2(\sqrt{wh}/224) \rfloor$$

    $w$·$h$는 RoI의 폭·높이, $k_0 = 4$는 넓이 $224^2$인 RoI가 가는 level, $\lfloor \cdot \rfloor$는 내림이다. 224와 4는 ImageNet과 ResNet의 $C_4$에 맞춘 값이고, 범위를 자르는 것은 구현의 관례다. 64×64 합성 도형에서는 이 식 대신 stride로 직접 세어야 한다.

## 확인 문제

1. ResNet-50에 640×640 이미지를 넣으면 $C_5$의 shape는 무엇인가? 같은 이미지에서 $C_3$의 한 칸은 입력에서 몇 픽셀 간격인가?
2. Lin 등의 식 (1)로 112×112 RoI와 111×111 RoI는 각각 어느 level에 가나($k_0 = 4$)? 둘이 거의 같은 크기인데 level이 다른 까닭은?
3. 작은 backbone의 $C_3$ `(B, 128, 8, 8)` 위에 위치마다 anchor 3개, class 3개인 detection head를 1×1 convolution으로 달면 출력 shape는? anchor 5개, class 20개로 바꾸면 출력 channel은 몇 개인가?
4. §3.4의 (나)에서 head는 모든 픽셀을 배경으로 예측했는데 mIoU가 0이 아니라 0.2129였다. 그 까닭은? 그리고 (나′)는 (나)와 무엇이 다르고, 그 결과는 (나)가 배우지 못한 까닭에 대해 무엇을 말하나?
5. neck이 없는 detector의 예를 하나 들고, FPN을 단 detector와 무엇이 다른지 설명하라.

<details>
<summary>답</summary>

1. $C_5$는 stride 32라 $640 / 32 = 20$이고, ResNet-50의 conv5 stage는 2048 channel을 낸다. shape는 `(B, 2048, 20, 20)`이다. $C_3$은 stride 8이라 한 칸이 입력에서 8픽셀 간격이고 크기는 80×80이다(§2.1의 표).
2. 112×112는 $\sqrt{wh} = 112$라 다음처럼 $P_3$에 간다.

    $$k = \lfloor 4 + \log_2(112/224) \rfloor = \lfloor 4 - 1 \rfloor = 3$$

    111×111은 $\log_2(111/224) = -1.013$이라 $\lfloor 2.987 \rfloor = 2$, 곧 $P_2$에 간다. 식이 내림을 쓰므로 $\sqrt{wh}$가 $224 \cdot 2^{j}$를 지나는 곳에서 level이 한 칸씩 바뀐다. 112는 그 경계 $224 \cdot 2^{-1}$에 정확히 놓여 있다.
3. channel이 $A(5 + K) = 3 \times 8 = 24$라 `(B, 24, 8, 8)`이다(§3.1). anchor 5개, class 20개면 $5 \times (5 + 20) = 125$로, YOLOv2가 VOC에서 쓰는 마지막 1×1 convolution의 filter 수와 같다 [@Redmon2017].
4. mIoU는 배경을 포함한 네 class의 IoU 평균이다. 모든 픽셀을 배경으로 예측하면 배경 IoU는 test 픽셀 가운데 배경의 비율 0.8516이고 물체 세 class는 0이라, 평균이 $0.8516 / 4 = 0.2129$다. mIoU가 0이 아니라고 head가 무엇을 배운 것은 아니다. (나)의 무작위 backbone에서는 기본 초기값의 convolution과 ReLU가 값을 줄이고, BN의 running 통계가 초기값(평균 0, variance 1)이라 eval mode에서 이것을 다시 키우지 않는다(§3.4). 그래서 $C_3$ 값의 standard deviation이 0.0124~0.0224로, 학습한 backbone(1.0848~1.1215)보다 약 50~90배 작았다(§3.5). (나′)는 weight를 그대로 두고 BN의 running 통계만 train 이미지로 다시 세어, standard deviation이 0.7974~0.8495로 커졌다. 그래도 mIoU는 (나)보다 0.0044~0.0107 높았을 뿐이고 물체 class의 IoU는 0.0241 이하였다. 이 설정에서는 값의 크기만으로 (나)가 배우지 못한 것을 설명할 수 없고, 무작위 feature 위의 1×1 convolution head는 600 step 동안 물체를 거의 가려내지 못했다.
5. 예를 들어 YOLO v1은 backbone 끝의 feature에서 $7 \times 7$ 격자 하나의 출력을 바로 낸다 [@Redmon2016]. 크기가 다른 물체를 해상도가 하나인 feature map 하나가 모두 맡는다. FPN을 단 detector는 해상도가 다른 $P_2 \sim P_5$를 내고, 작은 물체는 해상도가 높은 level, 큰 물체는 거친 level에서 찾는다. 각 level이 top-down pathway로 깊은 feature의 semantic 정보를 받으므로 해상도가 높은 level도 semantic 정보가 강하다. Lin 등의 조건에서 FPN은 $C_4$ 단일 map baseline보다 RPN의 작은 물체 AR1k를 12.9점 높였다 [@Lin2017]. YOLO v1을 neck이 없는 예로 든 것은 이 책의 구분이고, 어느 모델을 neck이 없다고 부를지는 neck의 정의에 달렸다. YOLOv4 논문처럼 neck을 여러 stage의 feature map을 모으는 layer로 보면, SSD는 여러 layer에서 따로 예측할 뿐 feature를 서로 합치지 않으므로 [@Lin2017] 이 정의로는 neck이 없는 쪽이다.

</details>

## 더 읽을거리

- [@Lin2017] FPN. 그림 1의 네 방식, §3의 bottom-up·top-down·lateral 경로, §4의 RPN·Fast R-CNN에 붙이는 법과 식 (1), 표 1~3의 ablation이 있다
- [@Bochkovskiy2020] YOLOv4. §2.1이 detector를 backbone·neck·head로 나누고 각 부품의 예를 목록으로 정리한다
- [@Chen2019] MMDetection. §3.1이 detector의 공통 구성 요소(Backbone, Neck, DenseHead, RoIExtractor, RoIHead)를 설명한다
- [@Yosinski2014] layer마다 feature가 얼마나 옮겨지는지, 고정과 더 학습하기의 차이, 무작위 filter와의 비교가 있다
- [@Liu2016] SSD. 여러 feature layer에서 따로 예측하는 구조와 예측 layer 수의 ablation(표 3)이 있다
- [@Torchvision2026c] torchvision의 `FeaturePyramidNetwork`·`resnet_fpn_backbone`·`LevelMapper` 소스. 이 장의 FPN과 level 배정을 실제 도구에서 볼 수 있다
