# 6.5 object detection I: box·IoU·anchor·NMS

> **수준** L3 · **선수** [6.4 backbone·neck·head](06-04-backbone-neck-head.md) · **이 장의 질문** 검출 모델은 무엇을 출력하나? 두 box가 얼마나 겹치는지는 IoU로 어떻게 재나? R-CNN 계열과 YOLO는 어떻게 다르고, anchor와 NMS는 무엇인가? 검출 모델의 loss(위치 loss·class loss, focal loss)는 어떻게 짜나?

## 한눈에

- object detection(객체 검출)을 하는 detection model(검출 모델)의 network는 사진마다 크기가 정해진 tensor(텐서)를 낸다. 위치마다 정해진 수의 bounding box(경계 상자)와 점수다. 후처리가 점수 threshold(임곗값), non-maximum suppression(NMS, 비최대 억제), 상위 몇 개 자르기로 이것을 사진마다 길이가 다른 `boxes (N, 4)`·`scores (N,)`·`labels (N,)` 목록으로 바꾼다. box는 두 꼭짓점(xyxy), 왼쪽 위와 크기(xywh), 중심과 크기(cxcywh)로 적고, 도구마다 기대하는 표기가 다르다.
- intersection over union(IoU)은 두 box의 교집합 넓이를 합집합 넓이로 나눈 값이다. (0, 0, 4, 4)와 (2, 2, 6, 6)은 $4/28 \approx 0.143$이다. 정답 배정, NMS, 평가 세 곳에서 쓰인다. 겹치지 않는 두 box는 얼마나 떨어져 있든 IoU가 0이고 gradient(기울기)도 0이라, IoU를 loss(손실)로 쓸 때는 generalized IoU(GIoU)가 그 빈자리를 채운다.
- two-stage detector(검출기)인 R-CNN 계열은 물체가 있을 만한 region proposal(영역 제안)을 먼저 만들고 후보마다 class(클래스)와 box를 다듬는다. Faster R-CNN은 그 proposal까지 network가 만든다. one-stage detector인 YOLO·SSD·RetinaNet은 이미지에 촘촘히 깔린 위치마다 바로 class와 box를 낸다. 위치마다 미리 둔 기준 box가 anchor box(앵커 박스)이고, head는 anchor에서 정답 box까지의 offset을 예측한다. 이 장은 anchor 크기를 정답 box에 돌린 k-means(k-평균)로 정한다.
- detection의 loss는 class loss에 positive(양성) anchor에만 거는 위치 loss를 더한다. one-stage detector는 negative(음성) anchor가 positive보다 훨씬 많아서, cross-entropy(교차 엔트로피)에 $(1 - p_t)^\gamma$를 곱한 focal loss로 이미 잘 맞힌 예의 loss를 줄인다. $\gamma = 2$에서 정답 쪽 확률 $p_t = 0.9$인 예의 loss는 cross-entropy의 1/100이다.
- 합성 도형에서 작은 one-stage anchor detector를 600 step 학습해 재면, 이 설정에서 NMS가 점수 0.5 이상 예측의 precision(정밀도)을 다섯 seed(시드) 평균 0.637에서 0.967로 올렸다. recall(재현율)은 다섯 seed 모두 0.001~0.008 내려갔다. NMS가 지운 예측은 대부분 이미 맞힌 물체를 또 가리킨 중복이었고, 몇 개는 이웃 물체를 맞힌 예측이었다.

## 1. 검출 모델의 출력

### 1.1 고정 크기 출력에서 길이가 다른 목록으로

[1.2장 §5](../part01-big-picture/01-02-naming-axes.md#5-task별-출력-classificationdetectionsegmentation)에서 object detection은 물체마다 bounding box의 숫자 넷, class, confidence score(신뢰도 점수)를 낸다고 했다. 사진마다 물체 수가 다르니 답의 길이도 사진마다 다르다. 그런데 network가 내는 tensor는 shape가 정해져 있다. 이 둘을 잇는 것이 detection model 끝의 후처리다.

후처리 전 network의 출력은 위치마다 정해진 수의 예측이다. SSD는 feature map 위치마다 default box $k$개 각각에 class 점수 $c$개와 offset 4개를 내므로, $m \times n$ feature map에서 $(c + 4)kmn$개를 출력한다 [@Liu2016]. YOLO v1은 격자 칸마다 box 몇 개에 숫자 5개씩(좌표 4개와 confidence 1개)과 class 확률을 내고, PASCAL VOC에서는 격자 7×7, 칸마다 box 2개, class 20개라 출력이 $7 \times 7 \times (2 \cdot 5 + 20) = 7 \times 7 \times 30$ tensor다 [@Redmon2016]. [6.4장 §3.1](06-04-backbone-neck-head.md#31-head는-shape만-약속한다)에서 작은 backbone(백본)의 $C_3$ 위에 단 detection head도 `(B, 24, 8, 8)`을 냈다. 물체가 하나인 사진이든 여섯인 사진이든 이 shape는 같다.

후처리는 세 단계다. 점수가 낮은 예측을 threshold로 버리고, 같은 물체에 겹친 예측을 NMS(§5)로 하나만 남기고, 점수 순으로 상위 몇 개만 남긴다. torchvision의 Faster R-CNN은 기본값으로 점수가 0.05를 넘는 예측만 남기고, IoU 0.5의 NMS를 걸고, 이미지당 100개까지 남긴다 [@Torchvision2026c]. RetinaNet 논문은 confidence 0.05로 거른 뒤 feature pyramid network(FPN) level마다 점수 상위 최대 1k개만 box로 decode(복호화)하고, 모든 level을 합쳐 threshold 0.5의 NMS로 최종 검출을 낸다 [@Lin2017b]. 남는 수는 threshold를 넘은 예측 수에 달렸으므로 사진마다 다르다.

6.4장의 head 출력을 예측 목록으로 펴서 threshold를 걸어 본다. head의 weight(가중치)는 무작위다.

```python
import torch

torch.manual_seed(0)
B, A, K = 2, 3, 3                                        # batch, 위치마다 anchor 수, class 수
raw = torch.randn(B, A * (1 + K + 4), 8, 8)              # head의 raw 출력 (B, 24, 8, 8)
out = raw.view(B, A, 1 + K + 4, 8, 8).permute(0, 3, 4, 1, 2).reshape(B, 8 * 8 * A, 1 + K + 4)
score = torch.sigmoid(out[..., :1]) * out[..., 1:1 + K].softmax(-1)   # (B, 192, K)
for b in range(B):
    a, c = (score[b] >= 0.3).nonzero(as_tuple=True)      # threshold를 넘은 (anchor, class) 쌍
    print(tuple(out[b].shape), tuple(score[b].shape), "→ 남은 예측", len(a), "개", tuple(c.shape))
```

```text
(192, 8) (192, 3) → 남은 예측 89 개 (89,)
(192, 8) (192, 3) → 남은 예측 83 개 (83,)
```

channel(채널) 24를 anchor 3개 × 숫자 8개로 나누고 위치 축을 앞으로 보내면, 사진마다 예측 192개(8×8 위치 × anchor 3개)에 숫자가 8개씩인 `(192, 8)`이 된다. 숫자 8개는 objectness 1개, class 점수 3개, box offset 4개다. channel 안의 순서는 구현이 정하는 약속이고, 이 장은 objectness, class, offset 순서로 둔다. objectness는 그 자리에 물체가 있는지의 점수이고, offset은 §4.4에서 box로 decode한다. `permute(0, 3, 4, 1, 2)`로 축을 (위치 $i$, 위치 $j$, anchor $a$) 순서로 두었으므로 예측의 번호는 $(8i + j) \cdot A + a$다. §4.2에서 anchor를 만들 때도 같은 순서를 쓴다.

점수는 sigmoid(시그모이드)를 씌운 objectness에 class별 softmax(소프트맥스) 확률을 곱한 값이고, anchor와 class의 쌍마다 하나라서 `(192, 3)`이다. threshold를 넘은 쌍만 남기면 두 사진의 예측이 89개와 83개로 길이가 달라진다. 이 코드에서는 한 anchor가 두 class에서 threshold를 넘으면 예측이 둘 생긴다. weight가 무작위라 사진마다 쌍 576개 가운데 89개와 83개가 0.3을 넘었다. 학습한 detector에서 남는 수는 §7에서 본다. 이렇게 남은 예측 목록을 정답 목록과 맞춰 평가하는 방법은 [6.6장](06-06-detection-evaluation.md#1-예측과-정답-맞추기)에서 본다.

이 장의 표기로 사진 한 장의 예측 $N$개는 `boxes (N, 4)`, `scores (N,)`, `labels (N,)` int64이고, 정답 $M$개는 `boxes (M, 4)`, `labels (M,)`이다.

### 1.2 box를 적는 세 방식

box 하나는 숫자 넷이지만, 무엇을 넷으로 적는지는 도구마다 다르다. 이 장은 [6.1장 §6](06-01-image-data.md#6-box와-mask를-함께-바꾸기)의 약속대로 픽셀 단위 $(x_1, y_1, x_2, y_2)$를 기본으로 쓴다. 원점은 왼쪽 위이고 $x$는 오른쪽, $y$는 아래로 커지며, $i$행 $j$열의 픽셀은 $[j, j+1) \times [i, i+1)$을 덮는다.

| 표기 | 숫자 넷 | 쓰는 곳 |
|---|---|---|
| xyxy | 왼쪽 위 $(x_1, y_1)$과 오른쪽 아래 $(x_2, y_2)$ | torchvision 도구들이 기대하는 형식이다 [@Torchvision2026c] |
| xywh | 왼쪽 위 꼭짓점과 너비 $w$·높이 $h$ [@Torchvision2026c] | COCO API는 결과 bbox를 $[x, y, w, h]$로 받아 $x_2 = x + w$, $y_2 = y + h$로 꼭짓점을 만든다 [@COCO2026] |
| cxcywh | 중심 $(c_x, c_y)$와 너비·높이 [@Torchvision2026c] | DETR은 정답 box를 이미지 크기로 나눠 0~1로 맞춘 중심 좌표와 높이·너비, 곧 $[0, 1]^4$의 vector(벡터)로 적는다 [@Carion2020] |

세 표기 사이의 변환은 덧셈과 나눗셈뿐이다.

```python
import torch

def xyxy_to_xywh(b):                                     # COCO: 왼쪽 위 꼭짓점과 너비·높이
    x1, y1, x2, y2 = b.unbind(-1)
    return torch.stack([x1, y1, x2 - x1, y2 - y1], -1)

def xyxy_to_cxcywh(b):                                   # 중심과 너비·높이
    x1, y1, x2, y2 = b.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], -1)

def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)

b = torch.tensor([[2.0, 8.0, 17.0, 23.0], [10.0, 4.0, 30.0, 12.0]])   # (N, 4) xyxy, 픽셀
print(xyxy_to_xywh(b).tolist(), xyxy_to_cxcywh(b).tolist())
print((xyxy_to_cxcywh(b) / 64).tolist())                 # 64×64 이미지의 너비·높이로 나눠 0~1로
r = torch.rand(1000, 2) * 60
r = torch.cat([r, r + torch.rand(1000, 2) * 30 + 1], 1)  # 무작위 box 1,000개
print((cxcywh_to_xyxy(xyxy_to_cxcywh(r)) - r).abs().max().item())
```

```text
[[2.0, 8.0, 15.0, 15.0], [10.0, 4.0, 20.0, 8.0]] [[9.5, 15.5, 15.0, 15.0], [20.0, 8.0, 20.0, 8.0]]
[[0.1484375, 0.2421875, 0.234375, 0.234375], [0.3125, 0.125, 0.3125, 0.125]]
7.62939453125e-06
```

첫 box는 (2, 8)에서 (17, 23)까지라 xywh로는 (2, 8, 15, 15), 중심은 (9.5, 15.5)다. 64로 나누면 DETR처럼 0~1의 상대값이 된다. 무작위 실수 box 1,000개를 cxcywh로 갔다가 돌아오면 float32의 반올림 때문에 $7.6 \times 10^{-6}$만큼 어긋난다. 정수 좌표는 어긋나지 않는다. [`boxes.py`](../code/part06/06-05-detection-classic/README.md)로 6.4장 합성 도형의 train 정답 box 14,004개를 xywh와 cxcywh로 갔다가 돌아오면 최대 차이가 둘 다 0.0이었다. 이 데이터의 box는 보이는 mask(마스크)의 경계 box라 좌표가 모두 정수이기 때문이다([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)). torchvision에서는 `box_convert(boxes, in_fmt, out_fmt)`가 이 변환을 한다 [@Torchvision2026c].

> **주의** 표기를 잘못 읽어도 오류가 나지 않는다. xywh (2, 8, 15, 15)를 xyxy로 읽으면 (2, 8)에서 (15, 15)까지의 box가 되어 넓이가 225가 아니라 91이고, 원래 box와의 IoU는 0.404다. 숫자 넷이 모두 그럴듯한 범위에 있으므로 shape 검사로는 잡히지 않는다. 데이터나 도구를 바꿀 때는 표기를 문서로 확인하고, box 몇 개를 이미지 위에 그려 본다.

## 2. IoU

### 2.1 정의와 손 계산

예측 box가 정답 box를 얼마나 잘 덮었는지, 두 예측이 같은 물체를 가리키는지를 숫자 하나로 재야 한다. 이 장에서만 세 곳에 쓴다. 학습 전에 anchor를 정답에 배정할 때(§4.3), inference(추론) 뒤 겹친 예측을 지울 때(§5), 예측이 맞았는지 판정할 때(§7, [6.6장](06-06-detection-evaluation.md#1-예측과-정답-맞추기))다. 그 숫자가 IoU다. IoU는 두 도형 $A$, $B$에 대해 다음으로 정의된다 [@Rezatofighi2019].

$$\mathrm{IoU}(A, B) = \frac{\lvert A \cap B\rvert}{\lvert A \cup B\rvert}$$

$\lvert \cdot \rvert$는 넓이, $A \cap B$는 교집합, $A \cup B$는 합집합이다. 축에 나란한 box 둘의 교집합은 다시 box다. 왼쪽 위는 두 box의 왼쪽 위 좌표 가운데 큰 쪽, 오른쪽 아래는 작은 쪽이고, 너비나 높이가 음수면 겹치지 않으므로 0으로 자른다. 합집합 넓이는 두 넓이의 합에서 교집합을 뺀다. torchvision도 xyxy box의 넓이를 $(x_2 - x_1)(y_2 - y_1)$로 셈하고, 교집합과 합집합을 이렇게 셈한다 [@Torchvision2026c].

$A = (0, 0, 4, 4)$, $B = (2, 2, 6, 6)$으로 손으로 따라가면 다음과 같다.

1. 교집합의 왼쪽 위는 $(\max(0, 2), \max(0, 2)) = (2, 2)$, 오른쪽 아래는 $(\min(4, 6), \min(4, 6)) = (4, 4)$다. 넓이는 $2 \times 2 = 4$다.
2. 넓이는 둘 다 16이므로 합집합은 $16 + 16 - 4 = 28$이다.
3. IoU는 $4/28 = 1/7 \approx 0.143$이다.

![IoU와 GIoU 손 계산](../figures/06-05-iou.svg)

그림: 한 변 4인 box 둘을 가로세로로 2씩 어긋나게 겹쳤다. 겹친 2×2(교집합 4)를 합집합 28로 나눈 IoU는 약 0.143이다. 점선 $C$는 둘을 둘러싸는 가장 작은 box로, §6.2의 GIoU에 쓴다.

한 변의 절반만큼 비스듬히 어긋났을 뿐인데 IoU는 0.143에 그친다. 가로와 세로의 어긋남이 곱으로 겹쳐 교집합을 줄이기 때문이다. 이 성질은 §4.6에서 anchor를 놓는 간격을 따질 때 다시 나온다.

### 2.2 IoU의 성질

**크기에 무관하다.** 두 도형의 IoU는 공간의 scale과 상관없다 [@Rezatofighi2019]. 모든 좌표를 10배로 늘려도 넓이가 모두 100배가 되어 비는 같다. 거꾸로 말하면, 같은 픽셀만큼 어긋나도 작은 box에서는 IoU가 훨씬 많이 떨어진다. 어긋남이 box 크기에 대한 비율로 IoU에 들어가기 때문이다.

**$1 - \mathrm{IoU}$는 거리다.** $1 - \mathrm{IoU}$는 음이 아니고, 같은 것끼리만 0이고, 대칭이며, 삼각 부등식을 만족해 거리 함수의 조건을 모두 갖춘다 [@Rezatofighi2019]. §4.5의 k-means가 이 거리를 쓴다.

**떨어지면 얼마나 먼지 모른다.** 두 도형이 겹치지 않으면 IoU는 0이고, 가까운지 아주 먼지를 반영하지 못한다 [@Rezatofighi2019]. 변 하나를 맞댄 (0, 0, 4, 4)와 (4, 0, 8, 4)도 교집합의 너비가 0이라 IoU가 0이다. 이 성질 때문에 IoU를 그대로 loss로 쓰기 어렵다(§6.2).

### 2.3 모든 쌍을 한 번에

예측이 $N$개, 정답이 $M$개면 IoU는 $N \times M$개의 쌍마다 필요하다. 반복문 대신 [2.1장 §5.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#53-broadcasting)의 broadcasting(브로드캐스팅)으로 한 번에 센다.

```python
import torch

def box_iou(a, b):                                       # a (N, 4), b (M, 4) xyxy → (N, M)
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])   # 교집합의 왼쪽 위 (N, M, 2)
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])   # 교집합의 오른쪽 아래 (N, M, 2)
    inter = (rb - lt).clamp(min=0).prod(-1)              # 겹치지 않으면 너비나 높이가 0
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

a = torch.tensor([[0.0, 0, 4, 4], [4, 0, 8, 4]])         # N = 2
b = torch.tensor([[2.0, 2, 6, 6], [20, 20, 24, 24], [0, 0, 4, 4]])   # M = 3
print(box_iou(a, b))
print(torch.equal(box_iou(a * 10, b * 10), box_iou(a, b)))   # 모든 좌표를 10배로
```

```text
tensor([[0.1429, 0.0000, 1.0000],
        [0.1429, 0.0000, 0.0000]])
True
```

`a[:, None, :2]`는 `(N, 1, 2)`, `b[None, :, :2]`는 `(1, M, 2)`라 둘의 `maximum`이 `(N, M, 2)`로 늘어난다. 결과 matrix(행렬)의 $(n, m)$ 칸은 $n$번째 예측과 $m$번째 정답의 IoU다. 첫 행은 §2.1의 손 계산 0.1429, 멀리 떨어진 box의 0, 자기 자신의 1이다. 둘째 행의 (4, 0, 8, 4)도 $B$와 2×2만큼 겹쳐 0.1429이고, (0, 0, 4, 4)와는 변만 맞대어 0이다. 좌표를 10배로 늘려도 matrix가 같다. torchvision의 `box_iou`도 $N$개와 $M$개의 모든 쌍에 대한 IoU를 $N \times M$ matrix로 돌려주고, 기본 형식은 xyxy다 [@Torchvision2026c]. torchvision의 `nms`·`batched_nms`·`generalized_box_iou`는 box가 $0 \le x_1 < x_2$, $0 \le y_1 < y_2$라고 가정한다 [@Torchvision2026c].

### 2.4 픽셀로 세어 확인

공식이 맞는지 픽셀을 직접 세어 본다. [`boxes.py`](../code/part06/06-05-detection-classic/README.md)는 train 사진마다 정답 box 두 개씩의 쌍을 모두 만들고, box를 64×64 mask로 칠해 겹친 픽셀 수와 합친 픽셀 수로 IoU를 다시 센다. 같은 사진 안의 쌍 23,434개(그 가운데 겹치는 쌍 4,451개)에서 공식 IoU와 픽셀로 센 IoU의 최대 차이는 0.0이었다. 픽셀이 $[j, j+1) \times [i, i+1)$을 덮는다는 약속에서는 정수 좌표 box가 덮는 픽셀 수가 정확히 $(x_2 - x_1)(y_2 - y_1)$이기 때문이다.

## 3. two-stage와 one-stage: R-CNN에서 RetinaNet까지

detector는 후보를 고르는 방식으로 두 계열로 나뉜다. R-CNN 계열 two-stage detector는 sparse한 후보 위치 집합에 classifier(분류기)를 적용하고, one-stage detector는 위치·scale·비율을 규칙적이고 촘촘하게 sampling(샘플링)한 위치에 적용한다 [@Lin2017b]. 두 계열이 어떻게 나왔는지 차례로 본다.

### 3.1 R-CNN: 후보마다 CNN을 따로

R-CNN은 test 때 사진마다 class와 무관한 region proposal 약 2000개를 만들고, 각 proposal에서 convolutional neural network(CNN, 합성곱 신경망)로 고정 길이 feature(특징) vector를 뽑아 class별 linear support vector machine(SVM, 서포트 벡터 머신)으로 분류한다 [@Girshick2014]. region proposal은 class를 가리지 않고 물체가 있을 만한 영역을 box로 제안한 후보다. R-CNN은 이것을 selective search로 만든다 [@Girshick2014]. selective search는 손으로 설계한 낮은 수준의 feature를 기준으로 superpixel(비슷한 픽셀을 묶은 작은 영역)을 greedy하게 합쳐 가며 후보 영역을 만든다 [@Ren2015]. CNN의 입력 크기가 정해져 있으므로 proposal의 크기나 가로세로 비와 상관없이 그 영역의 픽셀을 227×227로 warp한다. warp하기 전에 box를 넓혀, warp한 227×227 이미지에서 원래 box 주변에 문맥이 16픽셀 남게 한다 [@Girshick2014]. 끝으로 점수 매긴 영역에 class마다 NMS를 건다 [@Girshick2014]. R-CNN은 PASCAL VOC 2012에서 mean average precision(mAP) 53.3%로 앞선 최고 결과보다 상대적으로 30% 넘게 올렸다 [@Girshick2014]. mAP는 detection의 evaluation metric(평가 지표)이고 [6.6장](06-06-detection-evaluation.md#41-class-평균과-iou-threshold-평균)에서 정의한다. 약점은 계산이었다. proposal마다 CNN forward를 따로 돌려 계산을 공유하지 않으므로, VGG16으로 GPU(graphics processing unit, 그래픽 처리 장치)에서 검출에 사진당 47초가 걸렸다 [@Girshick2015].

### 3.2 Fast R-CNN: feature는 한 번, RoI마다 pooling

Fast R-CNN은 사진 전체를 fully convolutional network에 한 번만 통과시키고, region of interest(RoI, 관심 영역)마다 고정 크기 feature map으로 pooling(풀링)한 뒤 fully connected layer(완전 연결 층)로 feature vector를 만든다 [@Girshick2015]. RoI마다 출력은 둘이다. 하나는 배경을 포함한 $K + 1$개 범주에 대한 softmax 확률이고, 다른 하나는 $K$개 class 각각의 box regression(회귀) offset이다 [@Girshick2015]. 사진당 backbone 계산이 한 번으로 줄었고, class와 box를 한 network가 함께 낸다.

RoI pooling이 이것을 가능하게 한다. proposal마다 크기가 다르니 feature map에서 잘라 낸 영역도 크기가 다르지만, 뒤의 fully connected layer는 정해진 길이의 입력을 받아야 한다. RoI pooling layer(층)는 RoI 안의 feature를 $H \times W$(예: 7×7) 고정 크기 map으로 바꾸며, $H$와 $W$는 RoI와 무관한 hyperparameter(하이퍼파라미터)다 [@Girshick2015]. $h \times w$ 크기 RoI 창을 대략 $h/H \times w/W$ 크기의 작은 창 $H \times W$개로 나누고, 작은 창마다 max pooling을 하며, channel마다 따로 한다 [@Girshick2015]. 예를 들어 feature map 위 14×21 RoI를 7×7로 바꾸면 작은 창은 $14/7 \times 21/7 = 2 \times 3$이고, 작은 창 49개에서 최댓값을 하나씩 골라 7×7 map을 만든다. 15×21처럼 나누어떨어지지 않으면 작은 창의 크기가 모두 같을 수 없으므로 「대략」이라 한다. 학습할 weight가 없는 연산이다. Fast R-CNN보다 먼저 발표된 SPPnet은 proposal 안의 feature를 여러 고정 크기로 max pooling해 이어 붙이는데(spatial pyramid pooling), RoI pooling은 그 크기가 하나뿐인 특수한 경우다 [@Girshick2015]. 픽셀 단위 mask를 내는 모델의 RoI feature 추출은 [6.7장](06-07-segmentation.md#33-roi-pooling의-반올림과-roialign)에서 본다.

VGG16에서 Fast R-CNN은 R-CNN보다 test 때 146배 빠르다 [@Girshick2015]. test 때 큰 fully connected layer의 weight matrix를 truncated singular value decomposition(SVD, 특잇값 분해)으로 압축하면(matrix 하나를 작은 matrix 둘의 곱으로 근사해 parameter(파라미터) 수를 줄인다) 213배 빠르다 [@Girshick2015]. 이것과 별개로 학습 시간도 R-CNN의 84시간에서 9.5시간으로 9배 줄었다 [@Girshick2015]. 사진당 0.3초인데, 이 시간에는 object proposal 시간이 빠져 있다 [@Girshick2015]. proposal은 여전히 따로 만들어야 했다.

### 3.3 Faster R-CNN: proposal도 network로

Faster R-CNN의 region proposal network(RPN)는 사진 전체의 convolutional feature를 검출 network와 공유해 region proposal을 거의 비용 없이 만든다 [@Ren2015]. RPN은 위치마다 물체의 box와 objectness 점수를 함께 예측하는 fully convolutional network이고, 그 proposal을 Fast R-CNN이 검출에 쓴다 [@Ren2015]. 위치마다 여러 scale과 비율의 proposal $k$개를 내며 $k = 9$가 전형적인 값이다 [@Ren2015]. 이 $k$개의 기준 box가 §4의 anchor다. 논문은 이 구성을 class와 무관한 proposal과 class별 검출로 된 two-stage cascade라고 부르고, 처음부터 class별로 검출하는 OverFeat를 one-stage pipeline이라 부른다 [@Ren2015]. 같은 논문이 흉내 낸 one-stage 시스템은 ZF net(Zeiler와 Fergus의 모델로, 공유하는 convolutional layer(합성곱 층)가 5개인 backbone)을 쓸 때 PASCAL VOC 2007 test mAP 53.9%로, two-stage(58.7%)보다 4.8점 낮았다 [@Ren2015]. VGG16의 Faster R-CNN은 모든 단계를 포함해 GPU에서 5 fps이고, 사진당 proposal 300개로 PASCAL VOC 2007 mAP 73.2%, 2012 mAP 70.4%를 얻었다 [@Ren2015].

### 3.4 one-stage: YOLO·SSD·RetinaNet

[1.5장 §2.2](../part01-big-picture/01-05-landmark-models.md#22-yolo-v1-사진-전체를-한-번-보고-box를-낸다)의 YOLO v1은 proposal 없이 사진을 $S \times S$ 격자(PASCAL VOC에서 $S = 7$, §1.1)로 나누고, 물체 중심이 들어 있는 칸이 그 물체를 검출할 책임을 진다 [@Redmon2016]. box 좌표는 convolutional feature 위의 fully connected layer가 직접 예측한다 [@Redmon2017]. 기본 모델은 Titan X GPU에서 batch(배치) 없이 45 fps로 돌고 [@Redmon2016], PASCAL VOC 2007에서 mAP 63.4%를 얻었다 [@Redmon2016].

SSD는 proposal 생성과 그 뒤의 픽셀·feature resampling 단계를 없애고 모든 계산을 network 하나에 넣는다 [@Liu2016]. box 출력 공간을 feature map 위치마다 비율·scale이 다른 default box 집합으로 나누고, 해상도가 다른 여러 feature map의 예측을 합쳐 다양한 크기의 물체를 다룬다 [@Liu2016]. default box는 Faster R-CNN의 anchor와 비슷하지만 해상도가 다른 여러 feature map에 적용한다 [@Liu2016]. 300×300 입력의 SSD는 VOC 2007 test에서 mAP 74.3%, Nvidia Titan X에서 59 fps다 [@Liu2016].

RetinaNet 논문은 one-stage detector가 최고 accuracy(정확도)에 이르지 못하게 막는 주된 장애를 학습 중의 class imbalance(클래스 불균형)로 본다 [@Lin2017b]. one-stage detector는 공간 위치·scale·비율을 촘촘히 덮는 약 100k개 위치를 다뤄야 하는 경우가 많고 [@Lin2017b], 그 대부분이 배경이다. 저자들은 loss를 바꿔(§6.4) 이 문제를 다룬 RetinaNet을 냈다 [@Lin2017b]. 짧은 변 600으로 돌린 RetinaNet-101-600은 앞서 발표된 ResNet-101-FPN Faster R-CNN과 COCO test-dev accuracy가 같았다 [@Lin2017b]. 두 모델 모두 Nvidia M40 GPU에서 잰 시간은 사진당 122 ms와 172 ms로 RetinaNet이 더 빨랐다 [@Lin2017b].

### 3.5 나란히 놓기

```mermaid
flowchart TD
  subgraph TWO["two-stage: Faster R-CNN"]
    I1["이미지"] --> B1["backbone feature map"]
    B1 --> R1["RPN: anchor마다 objectness와 offset"]
    R1 --> N1["NMS로 proposal 추리기"]
    N1 --> P1["RoI pooling: proposal마다 고정 크기 feature"]
    B1 --> P1
    P1 --> H1["RoI마다 class 확률과 class별 box offset"]
    H1 --> F1["class별 NMS → 검출 목록"]
  end
  subgraph ONE["one-stage: SSD·RetinaNet"]
    I2["이미지"] --> B2["backbone(+ neck) feature map"]
    B2 --> H2["위치·anchor마다 class 점수와 offset"]
    H2 --> F2["점수 threshold, NMS → 검출 목록"]
  end
```

그림: 두 계열의 흐름. two-stage는 같은 feature map을 두 번 쓴다. RPN이 후보를 고르고, 고른 후보의 feature를 RoI pooling으로 다시 뽑아 class와 box를 다듬는다. one-stage는 위치마다의 출력이 곧 검출 후보이고, 후처리만 거친다.

| 모델 | 계열 | 후보 box를 만드는 곳 | 원 논문이 밝힌 값과 조건 |
|---|---|---|---|
| R-CNN | two-stage | selective search, 후보마다 CNN | VOC 2012 mAP 53.3% [@Girshick2014]. VGG16으로 사진당 47초(GPU, Fast R-CNN 논문의 측정) [@Girshick2015] |
| Fast R-CNN | two-stage | 외부 proposal, feature 공유와 RoI pooling | VGG16, VOC 2007 mAP 66.9%, 사진당 320 ms(forward, K40, proposal 시간 제외) [@Girshick2015] |
| Faster R-CNN | two-stage | RPN의 anchor | VGG16, VOC 2007 mAP 73.2%, 5 fps(모든 단계 포함, proposal 300개) [@Ren2015] |
| YOLO v1 | one-stage | 없음. 격자 칸이 box를 직접 낸다 | VOC 2007 mAP 63.4% [@Redmon2016]. 45 fps(Titan X, batch 없음) [@Redmon2016] |
| SSD300 | one-stage | 없음. 여러 feature map의 default box | VOC 2007 test mAP 74.3%, 59 fps(300×300, Titan X) [@Liu2016] |
| RetinaNet | one-stage | 없음. FPN level마다 anchor | ResNet-101-FPN, COCO test-dev average precision(AP, 평균 정밀도) 39.1, 5 fps(scale jitter와 1.5배 긴 학습) [@Lin2017b] |

> **주의** 이 표의 숫자를 행끼리 비교하지 않는다. dataset(데이터셋)이 VOC 2007·2012와 COCO로 다르고, 학습에 쓴 데이터, 입력 크기, GPU도 모두 다르다. 같은 조건에서 비교한 값은 같은 논문 안에만 있다. Faster R-CNN 논문의 two-stage 대 one-stage 비교(§3.3)가 그 예다. RetinaNet 논문의 RetinaNet 대 Faster R-CNN 비교(§3.4)는 COCO test-dev의 공개 수치를 쓰고 두 시간을 같은 GPU에서 쟀다고 밝혔지만, Faster R-CNN 쪽 입력 크기 같은 나머지 조건은 밝히지 않았다.

## 4. anchor

### 4.1 위치마다 기준 box를 둔다

[6.4장 §3.1](06-04-backbone-neck-head.md#31-head는-shape만-약속한다)의 detection head는 1×1 convolution이라 모든 위치에 같은 weight를 건다. 그 head가 위치마다 box를 내야 한다. 같은 칸 근처에 키 큰 사람과 납작한 자동차가 함께 있을 수 있고, 같은 weight가 어느 칸에서든 그럴듯한 box를 내야 한다. anchor는 이 일을 쉽게 만든다. 위치마다 크기와 비율이 다른 기준 box를 미리 놓고, head는 기준 box를 얼마나 옮기고 늘일지만 예측한다.

Faster R-CNN의 anchor는 sliding window(RPN이 feature map 위로 옮겨 가며 보는 3×3 창)마다 그 창을 중심으로 놓인 기준 box $k$개이고, scale 3개·비율 3개로 위치마다 $k = 9$개, $W \times H$ feature map에서 모두 $WHk$개다 [@Ren2015]. scale은 넓이 $128^2$, $256^2$, $512^2$픽셀이고 비율은 1:1, 1:2, 2:1이다 [@Ren2015]. 1000×600 사진에는 anchor가 약 20k($\approx 60 \times 40 \times 9 = 21{,}600$)개 있고, 학습 때 사진 경계를 넘는 anchor를 무시하면 약 6k개가 남는다 [@Ren2015]. anchor와 anchor 기준 proposal을 계산하는 함수가 모두 위치를 옮겨도 같은 방식으로 작동하므로, 물체가 옮겨 가면 proposal도 따라 옮겨 간다 [@Ren2015].

anchor가 왜 돕는지는 weight가 어떻게 나뉘는지에서 보인다. Faster R-CNN은 box regression에 쓰는 feature가 anchor 크기와 상관없이 같은 3×3 창이라, 크기가 다른 box를 내려고 anchor 하나(scale 하나·비율 하나)마다 weight를 공유하지 않는 regressor(box offset을 내는 출력 부분)를 따로 둔다 [@Ren2015]. 1×1 convolution head로 말하면 출력 channel을 anchor 수만큼 묶음으로 나눈 것이다. $a$번째 묶음의 weight는 늘 $a$번째 anchor 모양을 기준으로 한 정답만 보고 배우므로, 그 모양에서 출발하는 작은 조정을 배우면 된다. 같은 칸에 모양이 다른 물체 둘이 겹쳐 있어도 서로 다른 묶음이 하나씩 맡을 수 있다.

다른 모델도 같은 생각을 쓴다. SSD의 default box는 이 생각을 여러 해상도의 feature map으로 넓힌 것이다(§3.4). RetinaNet은 FPN level $P_3 \sim P_7$에 넓이 $32^2 \sim 512^2$의 anchor를 두고, level마다 비율 {1:2, 1:1, 2:1}과 크기 배수 {$2^0$, $2^{1/3}$, $2^{2/3}$}로 $A = 9$개를 둔다 [@Lin2017b]. YOLO v2는 YOLO v1의 fully connected layer를 없애고 anchor box로 box를 예측한다 [@Redmon2017]. 입력을 32배 줄여 416 입력에서 13×13 출력 feature map을 얻고, 칸마다 box 5개를 예측한다 [@Redmon2017].

### 4.2 직접 구현: 격자 위 anchor

[6.4장 §2.2](06-04-backbone-neck-head.md#22-이-부의-작은-backbone)의 작은 backbone에서 $C_3$은 8×8 격자이고 한 칸이 입력의 8픽셀이다. 칸마다 크기 {16, 32}와 비율 {0.5, 1, 2}로 anchor 6개를 놓는다.

```python
import torch

def grid_anchors(wh, grid=8, stride=8):                  # wh: 위치마다 둘 (w, h) A개
    wh = torch.tensor(wh)                                # (A, 2)
    c = (torch.arange(grid) + 0.5) * stride              # 칸의 가운데
    cy, cx = torch.meshgrid(c, c, indexing="ij")
    ctr = torch.stack([cx, cy], -1)[:, :, None, :]       # (grid, grid, 1, 2)
    return torch.cat([ctr - wh / 2, ctr + wh / 2], -1).reshape(-1, 4)   # (grid·grid·A, 4) xyxy

sizes, ratios = [16, 32], [0.5, 1.0, 2.0]                # 비율 r = 높이/너비
wh = [(s / r ** 0.5, s * r ** 0.5) for s in sizes for r in ratios]   # 넓이 s²를 지킨다
anchors = grid_anchors(wh)
print(tuple(anchors.shape))
print([[round(v, 2) for v in a] for a in anchors[:6].tolist()])   # 칸 (0, 0)의 여섯 개
print(anchors[6].tolist(), anchors[8 * 6].tolist())      # 칸 (0, 1)과 칸 (1, 0)의 첫 anchor
```

```text
(384, 4)
[[-7.31, -1.66, 15.31, 9.66], [-4.0, -4.0, 12.0, 12.0], [-1.66, -7.31, 9.66, 15.31], [-18.63, -7.31, 26.63, 15.31], [-12.0, -12.0, 20.0, 20.0], [-7.31, -18.63, 15.31, 26.63]]
[0.6862916946411133, -1.6568541526794434, 23.313709259033203, 9.656854629516602] [-7.313708305358887, 6.343145847320557, 15.313708305358887, 17.6568546295166]
```

$8 \times 8 \times 6 = 384$개다. 칸 (0, 0)의 가운데는 (4, 4)이고, 첫 anchor는 크기 16·비율 0.5라 너비 $16/\sqrt{0.5} = 22.63$, 높이 $16\sqrt{0.5} = 11.31$이다. 넓이는 $16^2 = 256$ 그대로다. 비율 1은 16×16, 비율 2는 세로로 긴 11.31×22.63이다. 다음 칸 (0, 1)의 첫 anchor는 $x$만 8 옮겨 갔고, 칸 (1, 0)의 첫 anchor는 $y$만 8 옮겨 갔다. 번호가 $(8i + j) \cdot 6 + a$ 순서라 §1.1에서 head 출력을 편 순서와 같다. 가장자리 anchor는 좌표가 음수로 사진 밖에 걸치는데, 이 장은 그런 anchor도 그대로 둔다.

> **표준과 관례** anchor의 비율과 중심은 출처마다 다르게 정한다. Faster R-CNN 논문은 비율을 1:1, 1:2, 2:1로만 적는다 [@Ren2015]. torchvision의 `AnchorGenerator`는 비율을 높이/너비로 보고 [@Torchvision2026c], 크기 $s$와 비율 $r$에서 $h = s\sqrt{r}$, $w = s/\sqrt{r}$로 넓이를 $s^2$로 지키며 좌표를 반올림한다 [@Torchvision2026c]. anchor 중심은 torchvision이 격자 위치 $(j \cdot \text{stride}, i \cdot \text{stride})$, 곧 칸의 왼쪽 위 모서리에 두고 [@Torchvision2026c], SSD는 칸의 가운데 $((i + 0.5)/\lvert f_k\rvert, (j + 0.5)/\lvert f_k\rvert)$에 둔다 [@Liu2016]. $\lvert f_k \rvert$는 $k$번째 feature map의 한 변 칸 수다. 이 장은 비율을 torchvision처럼 높이/너비로 보되 반올림하지 않고, 중심은 SSD처럼 칸의 가운데에 둔다.

### 4.3 정답에 배정하기

anchor를 학습에 쓰려면 anchor마다 무엇을 배울지 정해야 한다. 어느 정답을 맡는지, 아니면 배경인지다. 기준은 IoU다.

Faster R-CNN의 RPN은 두 종류의 anchor를 positive로 둔다. 어떤 정답 box와 IoU가 가장 높은 anchor와, 어떤 정답 box와든 IoU가 0.7보다 큰 anchor다. 정답 하나가 여러 anchor를 positive로 만들 수 있다 [@Ren2015]. positive가 아닌 anchor 가운데 모든 정답과의 IoU가 0.3보다 낮으면 negative이고, 둘 다 아닌 anchor는 학습 목표에 기여하지 않는다 [@Ren2015]. RetinaNet은 이 규칙을 여러 class용으로 고치고 threshold를 바꿔, IoU 0.5 이상이면 정답 물체에, $[0, 0.4)$면 배경에 배정한다 [@Lin2017b]. 그 사이인 $[0.4, 0.5)$의 anchor는 학습에서 무시하고, box regression 목표는 배정된 anchor에만 센다 [@Lin2017b]. SSD는 정답마다 IoU가 가장 높은 default box를 먼저 그 정답에 배정하고, 그다음 어떤 정답과든 IoU가 0.5보다 큰 default box도 배정한다 [@Liu2016].

두 규칙에는 이유가 있다. 무시 구간은 정답을 반쯤 덮은 anchor를 물체라고도 배경이라고도 가르치지 않으려는 것이다. 「정답마다 IoU가 가장 높은 anchor」 규칙이 없으면, 어느 anchor와도 IoU가 threshold에 못 미치는 정답은 positive를 하나도 받지 못해 학습에서 빠진다. threshold는 결과를 바꾸는 값이다. R-CNN은 SVM 학습의 negative 기준을 validation set(검증 세트)에서 {0, 0.1, …, 0.5}를 grid search해 0.3으로 골랐고, 0.5로 하면 mAP가 5점 떨어졌다 [@Girshick2014].

torchvision의 `Matcher`는 예측마다 최대 IoU가 높은 threshold 이상이면 그 정답에 배정하고, 두 threshold 사이면 −2(무시), 낮은 threshold 아래면 −1(negative)로 표시한다 [@Torchvision2026c]. `allow_low_quality_matches`를 켜면 정답마다 IoU가 가장 높은 예측들(동점 포함)을 threshold 아래여도 되살리고, 되살린 예측은 자기와 IoU가 가장 높은 정답에 배정한다 [@Torchvision2026c]. torchvision의 RetinaNet은 `Matcher(0.5, 0.4, allow_low_quality_matches=True)`를 쓴다 [@Torchvision2026c]. Faster R-CNN의 RPN 기본값은 positive IoU 0.7, negative IoU 0.3이다 [@Torchvision2026c]. 이 장은 0.5·0.4와 「정답마다 IoU가 가장 높은 anchor」 규칙을 쓴다. 다만 이 장의 코드는 그 anchor를 해당 정답에 바로 배정하므로, 그 anchor가 다른 정답과 더 많이 겹치면 torchvision과 배정이 달라진다. 작은 예로 따라간다.

```python
import torch

iou = torch.tensor([[0.62, 0.05], [0.45, 0.10], [0.30, 0.00],
                    [0.02, 0.38], [0.00, 0.21]])         # (anchor 5, 정답 2)
best, idx = iou.max(1)                                   # anchor마다 가장 많이 겹치는 정답
state = torch.full((5,), -1)                             # -1 무시
state[best < 0.4] = 0                                    # negative
state[best >= 0.5] = 1                                   # positive
print(state.tolist(), idx.tolist())
for g, a in enumerate(iou.argmax(0).tolist()):           # 정답마다 IoU가 가장 높은 anchor는 positive
    state[a], idx[a] = 1, g
print(state.tolist(), idx.tolist())
```

```text
[1, -1, 0, 0, 0] [0, 0, 0, 1, 1]
[1, -1, 0, 1, 0] [0, 0, 0, 1, 1]
```

상태 1은 positive, 0은 negative, −1은 무시다. 첫 줄에서 anchor 0은 정답 0과 0.62라 positive, anchor 1은 0.45라 무시, 나머지는 0.4 미만이라 negative다. 이대로면 정답 1은 positive anchor가 없다. 정답 1과 가장 많이 겹치는 anchor 3(0.38)을 positive로 바꾸면 둘째 줄이 된다. 아래 줄의 `idx`는 anchor마다 맡을 정답 번호이고, positive anchor에서만 쓴다.

### 4.4 box를 숫자로: encode와 decode

positive anchor가 정답 box를 맞추도록 배우려면 regression의 목표값이 필요하다. 좌표를 그대로 목표로 삼으면 값의 크기가 anchor의 위치와 크기에 따라 달라진다. 2픽셀 어긋남은 8픽셀 box에는 크고 200픽셀 box에는 작다. Faster R-CNN은 anchor를 기준으로 정답을 다음처럼 encode(부호화)한다 [@Ren2015].

$$t_x = \frac{x - x_a}{w_a}, \qquad t_y = \frac{y - y_a}{h_a}, \qquad t_w = \log\frac{w}{w_a}, \qquad t_h = \log\frac{h}{h_a}$$

$x$, $y$는 box의 중심, $w$, $h$는 너비와 높이이고, 아래첨자 $a$는 anchor의 값이다 [@Ren2015]. 정답 쪽 목표 $t^*$도 같은 식으로 만든다 [@Ren2015]. 중심의 이동은 anchor 크기로 나눠 크기에 비례한 이동으로, 너비와 높이는 log 공간의 이동으로 다룬다 [@Girshick2014]. log를 쓰면 「2배 크게」와 「절반으로」가 $\pm\log 2$로 대칭이 되고, decode한 너비 $w_a e^{t_w}$는 언제나 양수다. 예측 $t$를 box로 decode하는 식은 거꾸로 $x = t_x w_a + x_a$, $w = w_a e^{t_w}$다. RetinaNet도 R-CNN의 이 표준 box parameterization을 쓴다 [@Lin2017b]. 이렇게 anchor나 proposal에서 정답 box로 가는 offset을 regression으로 배우는 일을 box regression이라 부른다.

```python
import torch

def cxcywh(b):
    return torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

def encode(gt, anc):                                     # Faster R-CNN의 식
    g, a = cxcywh(gt), cxcywh(anc)
    return torch.stack([(g[:, 0] - a[:, 0]) / a[:, 2], (g[:, 1] - a[:, 1]) / a[:, 3],
                        torch.log(g[:, 2] / a[:, 2]), torch.log(g[:, 3] / a[:, 3])], 1)

def decode(t, anc):
    a = cxcywh(anc)
    cx, cy = t[:, 0] * a[:, 2] + a[:, 0], t[:, 1] * a[:, 3] + a[:, 1]
    w, h = a[:, 2] * torch.exp(t[:, 2]), a[:, 3] * torch.exp(t[:, 3])
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

anc = torch.tensor([[22.0, 22, 34, 34], [16, 16, 40, 40]])   # 중심 (28, 28), 한 변 12와 24
gt = torch.tensor([[20.0, 24, 38, 36], [20, 24, 38, 36]])    # 같은 정답을 두 anchor에 대해
t = encode(gt, anc)
print([[round(v, 4) for v in r] for r in t.tolist()], (decode(t, anc) - gt).abs().max().item())
```

```text
[[0.0833, 0.1667, 0.4055, 0.0], [0.0417, 0.0833, -0.2877, -0.6931]] 0.0
```

정답은 중심 (29, 30), 크기 18×12이고, 두 anchor는 중심이 (28, 28)로 같고 한 변이 12와 24다. 한 변 12인 anchor에 대해서는 $t_x = 1/12 = 0.0833$, $t_y = 2/12 = 0.1667$, $t_w = \log(18/12) = 0.4055$, $t_h = \log 1 = 0$이다. 한 변 24인 anchor에 대해서는 같은 어긋남이 크기의 절반 비율이 되어 0.0417·0.0833이고, 정답이 anchor보다 작으므로 $t_w$와 $t_h$가 음수다. decode하면 정답과 정확히 같다.

실제 구현에는 두 가지가 더 붙는다. Fast R-CNN은 regression 목표를 평균 0, variance(분산) 1이 되도록 normalize한다 [@Girshick2015]. torchvision의 `BoxCoder`는 위 식에 weight $(w_x, w_y, w_w, w_h)$를 곱해 encode하고 [@Torchvision2026c], RetinaNet에서는 그 weight가 (1, 1, 1, 1)이다 [@Torchvision2026c]. 또 box를 decode할 때 $t_w$·$t_h$가 $\log(1000/16)$을 넘지 않게 잘라 exp가 overflow(오버플로)하지 않게 한다 [@Torchvision2026c]. 이 장의 [`boxes.py`](../code/part06/06-05-detection-classic/README.md)는 weight (1, 1, 1, 1)과 같은 자르기를 쓰고, train 정답 box를 다른 box에 대해 encode했다가 decode하면 최대 차이가 $3.8 \times 10^{-6}$이었다.

### 4.5 데이터로 anchor 크기 고르기

§4.2의 크기 16·32는 데이터를 보지 않고 고른 값이다. 6.4장 합성 도형의 train 정답 box 14,004개는 너비와 높이의 10·50·90% 분위가 모두 7·14·22픽셀이다. 16×16 anchor도 절반 이상의 물체보다 크다.

YOLO v2는 anchor box의 크기(너비와 높이)를 prior라 부른다 [@Redmon2017]. anchor 크기를 손으로 고르는 대신, training set(학습 세트)의 box에 k-means clustering(군집화)을 돌려 prior를 자동으로 찾는다. 더 좋은 prior로 시작하면 학습이 쉬워지기 때문이다 [@Redmon2017]. k-means는 [3.3장 §3](../part03-ml-basics/03-03-learning-signals.md#3-unsupervised-learning-비교할-정답이-없다)에서 본 대로 점을 가장 가까운 중심에 배정하고 중심을 옮기는 일을 번갈아 한다. 다만 Euclidean distance(유클리드 거리)를 쓰면 큰 box가 작은 box보다 오차를 더 내므로, box 크기와 상관없이 IoU가 좋은 prior를 얻도록 거리를 다음처럼 쓴다 [@Redmon2017].

$$d(\text{box}, \text{centroid}) = 1 - \mathrm{IoU}(\text{box}, \text{centroid})$$

centroid는 cluster(군집)의 중심이 되는 box 크기다. YOLO v2는 box의 크기(dimensions)에 k-means를 돌리고, recall과 모델 복잡도의 절충으로 $k = 5$를 골랐다 [@Redmon2017]. VOC 2007에서 정답 box와 가장 가까운 prior의 평균 IoU는 cluster 5개가 61.0, 손으로 고른 anchor 9개가 60.9, cluster 9개가 67.2였다 [@Redmon2017].

너비와 높이만으로 IoU를 셀 때 두 box를 어떻게 겹쳐 놓는지, centroid를 어떻게 옮기는지는 YOLO v2가 밝히지 않았다. 이 장은 두 box의 중심점을 맞춰 겹치고, centroid는 배정된 box의 너비·높이 각각의 중앙값으로 옮기며, 초기값은 seed 0으로 고른 box 셋, 반복은 50번으로 정했다. [`anchors.py`](../code/part06/06-05-detection-classic/README.md)로 train 정답 box에 $k = 3$을 돌린 결과는 다음과 같다. 셋째 열은 정답마다 가장 가까운 anchor 모양과의 IoU를 평균한 값이다(중심을 맞췄을 때).

| anchor 집합 | 위치마다 | 가장 가까운 anchor와의 IoU 평균 | IoU 0.5 미만인 정답 |
|---|---|---|---|
| §4.2의 손으로 고른 크기 {16, 32} × 비율 {0.5, 1, 2} | 6 | 0.5688 | 33.25% |
| k-means $k = 3$: (8, 8), (12, 12), (19, 19) | 3 | 0.7956 | 1.04% |
| k-means $k = 6$ | 6 | 0.8604 | 0.24% |

k-means 3개가 손으로 고른 6개보다 IoU 평균이 0.23 높다. 손으로 고른 크기가 이 데이터의 물체보다 컸기 때문이다. 세 anchor가 모두 정사각형인 것은 이 데이터의 너비와 높이 distribution(분포)이 같아서다. 정사각형·원·이등변 삼각형 모두 한 변의 반을 같은 $r$로 그린다([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)). 실제 사진은 다르다. YOLO v2의 cluster 중심은 손으로 고른 anchor와 크게 달라, 짧고 넓은 box가 적고 길고 가는 box가 많았다 [@Redmon2017]. §7은 이 k-means anchor 셋을 쓴다.

### 4.6 stride와 anchor 위치

§4.5의 IoU는 anchor 중심이 물체 중심에 딱 맞는다고 친 값이다. 실제 anchor는 칸의 가운데에만, 곧 8픽셀 간격으로만 있다. 물체 중심은 가장 가까운 anchor 중심에서 가로세로로 각각 최대 4픽셀 어긋난다. 크기가 같은 box와 anchor가 이만큼 어긋날 때의 IoU를 세면 다음과 같다.

| box와 anchor의 한 변 | 가로로 4 어긋남 | 가로세로로 4씩 어긋남 |
|---|---|---|
| 8 | 0.3333 | 0.1429 |
| 12 | 0.5000 | 0.2857 |
| 19 | 0.6522 | 0.4527 |

한 변 8인 물체는 중심이 칸 가운데에서 가로로 4픽셀 벗어나면 같은 크기의 anchor와도 IoU가 0.33이라 0.5에 닿지 못한다. §2.2에서 본 대로 같은 4픽셀이 작은 box에서 IoU를 더 많이 깎기 때문이다. §7 설정(k-means anchor 셋 × 8×8 칸 = 192개)으로 train 정답을 배정하면, 정답마다 가장 잘 맞는 anchor의 IoU는 10·50·90% 분위가 0.348·0.568·0.737이었다. 정답 14,004개 가운데 4,793개(34.23%)가 0.5에 못 미쳐 「정답마다 IoU가 가장 높은 anchor」 규칙으로만 positive를 받았다. 사진 한 장에서는 anchor 192개 가운데 평균 4.51개가 positive, 184.42개가 negative, 3.07개가 무시였고, 정답 하나에 positive가 평균 1.29개였다.

![정답 box 하나와 가장 많이 겹치는 anchor 넷](../figures/06-05-anchors.svg)

그림: train 사진 한 장에서 삼각형 정답 box(초록 실선, 18×17) 주변을 잘라 네 번 그리고, 이 정답과 IoU가 높은 anchor를 하나씩 검은 점선으로 겹쳤다. 흰 선은 8픽셀 간격의 격자다. 칸 (3, 4)와 (4, 4)의 19×19 anchor가 0.559와 0.501로 positive, 칸 (3, 4)의 12×12 anchor가 0.415로 무시, 칸 (3, 3)의 19×19 anchor가 0.373으로 negative다.

이 정답 하나에 positive anchor가 둘이고, 바로 옆 anchor들도 threshold 근처에 있다. 이웃 anchor가 거의 같은 box를 배우게 되므로, inference 때 한 물체에 예측이 여럿 나온다. §5의 NMS가 필요한 까닭이다.

anchor 크기와 receptive field(수용 영역)는 꼭 맞출 필요가 없다. Faster R-CNN에서 마지막 convolutional layer의 전체 stride는 16픽셀이고 [@Ren2015], RPN의 3×3 창이 입력에서 보는 실효 receptive field는 ZF 171픽셀, VGG 228픽셀이다 [@Ren2015]. 그래도 512²짜리 anchor를 쓴다. 물체의 가운데만 보여도 범위를 대략 짐작할 수 있으므로, 밑에 깔린 receptive field보다 큰 anchor를 허용한다는 것이다 [@Ren2015]. SSD도 default box가 각 layer의 실제 receptive field와 꼭 맞을 필요가 없다고 쓴다 [@Liu2016]. 이 장의 $C_3$은 receptive field가 45픽셀로 가장 큰 물체(한 변 24)를 덮고도 남는다([6.4장 §2.3](06-04-backbone-neck-head.md#23-stage별-receptive-field)). 이 데이터에서 IoU를 깎는 것은 receptive field가 아니라 8픽셀이라는 anchor 간격이다. stride 4인 $P_2$처럼 더 촘촘한 level에 작은 anchor를 두면 간격이 줄지만, anchor 수는 4배가 된다([6.4장 §4.5](06-04-backbone-neck-head.md#45-어느-level이-어느-물체를-맡나)). 이 장은 $C_3$ 하나로 둔다.

### 4.7 anchor 없이

anchor 단계가 없는 detector도 있다. YOLO v1은 격자 칸에서 box 좌표를 직접 예측했다(§3.4). FCOS는 semantic segmentation(의미론적 분할)처럼 픽셀 단위 예측으로 검출하는 one-stage detector다 [@Tian2019]. anchor box도 proposal도 없어서 anchor 관련 overlap 계산과 hyperparameter를 모두 피하고, 후처리는 NMS뿐이다 [@Tian2019]. feature map 위치 $(x, y)$가 어떤 정답 box 안에 들면 positive로 두고, 그 위치에서 box 네 변까지의 거리를 regression 목표로 쓴다 [@Tian2019]. CenterNet(Objects as Points)은 물체를 box의 중심점 하나로 본다 [@Zhou2019]. keypoint 추정(이미지에서 특정한 점의 위치를 찾는 일)으로 중심점을 찾은 뒤, 크기 같은 나머지 속성을 regression으로 낸다 [@Zhou2019]. 중심점은 위치마다 그 자리가 물체 중심일 점수를 담은 map, 곧 heatmap의 peak로 찾는다 [@Zhou2019]. 중심점을 모양과 무관한 anchor 하나로 볼 수도 있지만, box overlap이 아니라 위치만으로 배정하고 전경·배경 threshold가 없다 [@Zhou2019]. 물체마다 positive가 하나라 NMS 없이 heatmap의 local peak만 뽑는다 [@Zhou2019].

## 5. NMS

### 5.1 왜 같은 물체에 예측이 여럿 나오나

YOLO v1에서도 물체가 여러 칸의 경계에 걸리면 여러 칸이 같은 물체를 잘 잡을 수 있어 중복 검출이 생기고, NMS로 이것을 고친다 [@Redmon2016]. anchor detector는 이 일이 더 잦다. §4.6에서 정답 하나에 positive anchor가 평균 1.29개였고, 이웃 anchor는 receptive field가 많이 겹쳐 비슷한 feature를 본다. 그래서 이웃 anchor가 같은 물체에 비슷한 box와 높은 점수를 함께 내기 쉽다. §7의 detector는 NMS 전 점수 0.5 이상 예측 가운데 이미 맞힌 물체를 또 가리킨 중복이 사진당 평균 1.43개였다.

### 5.2 greedy NMS

NMS는 모든 검출 box를 점수로 정렬하고, 점수가 가장 높은 box $M$을 고른 뒤 $M$과 미리 정한 threshold 이상 겹치는 다른 box를 지우며, 이것을 남은 box에 반복한다 [@Bodla2017]. torchvision의 `nms`는 점수가 더 높은 box와의 IoU가 `iou_threshold`보다 큰(>) box를 지우고 [@Torchvision2026c], 남긴 box의 index를 점수 내림차순으로 돌려준다 [@Torchvision2026c]. 점수가 같은 box가 여럿이면 어느 것이 남는지는 CPU와 GPU 사이에 같다는 보장이 없다 [@Torchvision2026c]. 아래 구현은 안정 정렬로 앞 index를 먼저 둔다.

```python
import torch

def box_iou(a, b):
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

def nms(boxes, scores, thr):                             # 남긴 index를 점수 내림차순으로
    order = scores.argsort(descending=True, stable=True)  # 점수가 같으면 앞 index가 먼저
    iou = box_iou(boxes[order], boxes[order])
    keep = torch.ones(len(order), dtype=torch.bool)
    for i in range(len(order)):
        if keep[i]:                                      # 아직 남은 box 가운데 점수가 가장 높은 것
            keep[i + 1:] &= iou[i, i + 1:] <= thr        # 그 box와 thr 넘게 겹치는 뒤 box를 지운다
    return order[keep]

boxes = torch.tensor([[10.0, 10, 30, 30], [12, 12, 32, 32], [25, 25, 45, 45]])
scores = torch.tensor([0.9, 0.8, 0.7])
print([[round(v, 4) for v in r] for r in box_iou(boxes, boxes).tolist()])
print(nms(boxes, scores, 0.5).tolist(), nms(boxes, scores, 0.7).tolist())
```

```text
[[1.0, 0.6807, 0.0323], [0.6807, 1.0, 0.0652], [0.0323, 0.0652, 1.0]]
[0, 2] [0, 1, 2]
```

손으로 따라간다. 세 box는 모두 한 변 20이라 넓이가 400이다.

1. 0번과 1번은 18×18 = 324만큼 겹치고 합집합이 $800 - 324 = 476$이라 IoU 0.6807이다. 0번과 2번은 5×5 = 25로 $25/775 = 0.0323$, 1번과 2번은 7×7 = 49로 $49/751 = 0.0652$다.
2. threshold 0.5: 점수가 가장 높은 0번을 남기고, 0번과 0.68 겹친 1번을 지운다. 2번은 0번과 0.03이라 남는다. 결과는 [0, 2]다.
3. threshold 0.7: 0.7을 넘게 겹친 쌍이 없어 셋 다 남는다.

threshold가 클수록 더 많이 겹쳐야 지우므로 더 많이 남는다. [`nms.py`](../code/part06/06-05-detection-classic/README.md)는 무작위 box와 점수로 200번 돌려, 이 구현이 정의를 그대로 옮긴 느린 구현과 200번 모두 같은 결과를 냈다.

### 5.3 class별 NMS

class가 여럿이면 보통 class마다 따로 NMS를 건다. 겹쳐 서 있는 사람과 자전거처럼 다른 class의 물체는 많이 겹쳐도 둘 다 남아야 하기 때문이다. R-CNN은 점수 매긴 영역에 class마다 따로 greedy NMS를 적용해, 점수가 더 높은 선택된 영역과의 IoU가 학습한 threshold보다 큰 영역을 버린다 [@Girshick2014]. Fast R-CNN도 RoI마다 class $k$의 확률을 confidence로 쓰고 class마다 따로 NMS를 한다 [@Girshick2015]. torchvision의 `batched_nms`는 index마다 category로 보고 서로 다른 category의 box 사이에는 NMS를 적용하지 않는다 [@Torchvision2026c]. 구현은 class 번호에 비례한 offset을 box 좌표에 더해 다른 class의 box가 겹치지 않게 만든 뒤 `nms`를 한 번 부르거나, box가 많으면 class마다 따로 부른다 [@Torchvision2026c]. 이 장의 `batched_nms`도 class 번호 × (가장 큰 좌표 + 1)을 더하는 방식이고, 200번 모두 class마다 따로 돌린 결과와 같았다.

class와 상관없이 거는 NMS도 있다. Faster R-CNN은 서로 많이 겹치는 RPN proposal에 cls 점수 기준 NMS(IoU threshold 0.7)를 걸어 사진당 약 2k개를 남긴다 [@Ren2015]. proposal은 아직 class가 없는 후보이기 때문이다.

### 5.4 NMS의 한계

NMS는 설계상 다른 물체가 미리 정한 overlap threshold 안에 있으면 그 물체를 놓친다 [@Bodla2017]. 점수가 더 높은 예측과 threshold보다 많이 겹친 예측은, 실제로는 옆에 있는 다른 물체를 맞힌 것이어도 지워진다. 낮은 threshold로 이웃 box를 모두 지우면 놓치는 물체가 늘고, 0.7 같은 높은 threshold는 false positive(거짓 양성)를 늘린다 [@Bodla2017]. 같은 class의 물체가 바싹 붙어 있는 장면일수록 이 맞바꿈이 커진다. Soft-NMS는 다른 box를 지우지 않고 $M$과의 overlap에 대한 연속 함수로 점수를 낮추며(선형 또는 Gaussian), 계산 복잡도는 NMS와 같고 추가 학습이 필요 없다 [@Bodla2017]. Bodla 등은 NMS만 Soft-NMS로 바꿔 MS-COCO에서 COCO 방식의 mAP([6.6장](06-06-detection-evaluation.md#41-class-평균과-iou-threshold-평균))를 R-FCN에서 1.3%, Faster R-CNN에서 1.1% 올렸다 [@Bodla2017]. §7에서 NMS가 이웃 물체의 예측을 지운 실제 예를 본다. 검출을 집합 예측으로 보는 다른 접근은 [6.10장 §1](06-10-detection-detr.md#1-검출을-set-prediction으로), 배포 때 NMS 같은 후처리의 비용은 13.2장에서 본다.

## 6. loss

### 6.1 class loss와 위치 loss

detection head는 위치마다 두 종류의 답을 낸다. 무엇인지(class)와 어디인지(box)다. loss도 두 항을 더한다. Fast R-CNN은 RoI마다 배경을 포함한 class 확률 $p$와 class별 offset $t^k$를 내고 [@Girshick2015], multi-task loss를 다음처럼 쓴다 [@Girshick2015].

$$L(p, u, t^u, v) = L_{\text{cls}}(p, u) + \lambda\,[u \ge 1]\,L_{\text{loc}}(t^u, v)$$

$u$는 그 RoI의 정답 class(배경은 0), $v$는 정답 offset, $t^u$는 정답 class $u$의 예측 offset이다. $\lambda$는 두 loss의 비중을 정하는 hyperparameter다. $L_{\text{cls}} = -\log p_u$는 정답 class 확률의 −log, 곧 cross-entropy다 [@Girshick2015]. $[u \ge 1]$은 $u \ge 1$이면 1, 아니면 0이라 배경 RoI에는 위치 loss가 걸리지 않는다. 배경에는 정답 box라는 개념이 없기 때문이다 [@Girshick2015]. 위치 loss $L_{\text{loc}}$은 네 성분의 Smooth L1 합이고, R-CNN·SPPnet의 L2 loss보다 outlier(이상치)에 덜 민감하다 [@Girshick2015]. regression 목표가 유계가 아닐 때 L2 loss로 학습하면 exploding gradient(기울기 폭주)를 막으려고 learning rate(학습률)를 세심히 맞춰야 할 수 있는데, Smooth L1이 이 민감도를 없앤다 [@Girshick2015]. Smooth L1과 Huber loss(후버 손실)의 관계는 [4.4장 §2.2](../part04-deep-learning/04-04-loss-functions.md#22-huber-loss)에서 보았다. Fast R-CNN은 regression 목표를 normalize하고 모든 실험에서 $\lambda = 1$을 쓴다 [@Girshick2015].

$[u \ge 1]$이 어느 weight를 바꾸는지 보면 구조가 드러난다. 위치 loss의 gradient는 positive의 offset 출력으로만 들어간다. negative anchor의 offset 출력은 그 예에서 gradient를 받지 않고, class나 objectness 출력만 「배경」을 배운다. 정답에서 먼 후보에 box를 맞추라고 시키지 않는 것은 R-CNN에서도 같았다. R-CNN은 정답과 IoU가 0.6보다 큰 proposal만 box regression의 학습 쌍으로 쓰는데, 정답에서 먼 proposal은 배울 수 없는 문제가 되기 때문이다 [@Girshick2014]. 두 항이 같은 backbone을 함께 쓰므로 backbone의 weight는 두 loss의 gradient 합을 받는다([3.10장 §3.2](../part03-ml-basics/03-10-other-learning-paradigms.md#32-loss와-gradient-어느-weight가-무엇으로-바뀌나)). 그래서 두 항의 크기 비율이 backbone을 어느 쪽 gradient가 더 크게 움직일지를 정한다([4.4장 §5](../part04-deep-learning/04-04-loss-functions.md#5-여러-loss를-더하기)).

RPN의 loss도 같은 꼴이다. classification(분류) 항은 물체/비물체 두 class의 binary cross-entropy(이진 교차 엔트로피, 논문은 log loss라 부른다)이고, regression 항은 Smooth L1이며 positive anchor에만 걸린다 [@Ren2015]. 공개 구현은 $\lambda = 10$으로 두고, classification 항을 mini-batch(미니배치) 크기 256으로, regression 항을 anchor 위치 수 약 2,400으로 나눠 두 항을 대략 같게 맞췄다 [@Ren2015]. regression 항에 곱해지는 값이 $10/2{,}400 \approx 1/240$이라 classification 항의 $1/256$과 비슷한 크기가 된다.

> **표준과 관례** PyTorch의 `SmoothL1Loss`는 차이가 `beta`보다 작으면 $0.5(x - y)^2/\beta$, 아니면 $\lvert x - y\rvert - 0.5\beta$이고 `beta`의 기본값은 1.0이다 [@PyTorch2026e]. `beta`가 0으로 가면 L1 loss로 수렴한다 [@PyTorch2026e]. Fast R-CNN 논문의 식은 경계가 1이라 `beta = 1`에 해당한다 [@Girshick2015]. torchvision의 RPN과 Fast R-CNN head는 `beta = 1/9`로 positive에만 걸어 합한 뒤 sample 수로 나눈다 [@Torchvision2026c]. 1/9는 논문의 값이 아니라 구현의 관례다.

### 6.2 IoU를 loss로: GIoU

box의 좋고 나쁨은 IoU로 재면서 학습은 offset의 Smooth L1로 한다면, IoU를 바로 loss로 쓰면 어떨까. §2.2의 마지막 성질이 걸린다. 겹치지 않는 경우 IoU는 gradient가 0이라 학습의 질과 수렴 속도에 해를 준다 [@Rezatofighi2019]. 예측이 정답과 떨어져 있으면 어느 쪽으로 옮겨야 할지 알려 주지 못한다.

GIoU는 $A$와 $B$를 둘러싸는 가장 작은 볼록 도형 $C$를 찾아 다음으로 정의한다 [@Rezatofighi2019].

$$\mathrm{GIoU} = \mathrm{IoU} - \frac{\lvert C \setminus (A \cup B)\rvert}{\lvert C\rvert}$$

$C \setminus (A \cup B)$는 $C$ 안에서 두 도형이 덮지 않은 빈 공간이다. 축에 나란한 box 둘에서는 $C$도 box라 꼭짓점 좌표의 min·max로 정확히 셈할 수 있다 [@Rezatofighi2019]. GIoU는 언제나 IoU 이하이고, IoU가 $[0, 1]$인 데 비해 $[-1, 1]$이다. 두 도형이 완전히 겹치면 1, 합집합에 비해 $C$가 한없이 커지면 −1로 다가간다 [@Rezatofighi2019]. $1 - \mathrm{GIoU}$도 거리 함수의 조건을 갖추고 GIoU도 scale에 무관하며 [@Rezatofighi2019], loss $L_{\text{GIoU}} = 1 - \mathrm{GIoU}$는 0 이상 2 이하로 유계다 [@Rezatofighi2019].

§2.1의 그림에서 $A = (0, 0, 4, 4)$, $B = (2, 2, 6, 6)$을 둘러싸는 $C$는 (0, 0, 6, 6)으로 넓이 36이다. 빈 공간은 $36 - 28 = 8$이므로 GIoU는 다음과 같다.

$$\mathrm{GIoU} = \frac{4}{28} - \frac{8}{36} \approx 0.1429 - 0.2222 = -0.0794$$

정답 (0, 0, 2, 2)에 대해 예측 $(x, 0, x + 2, 2)$를 오른쪽으로 밀어 가며 IoU와 GIoU, 그리고 예측 좌표 넷에 대한 gradient를 본다.

```python
import torch

def iou_giou(a, b):                                      # box 하나씩, xyxy
    inter = (torch.minimum(a[2:], b[2:]) - torch.maximum(a[:2], b[:2])).clamp(min=0).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter
    c = (torch.maximum(a[2:], b[2:]) - torch.minimum(a[:2], b[:2])).prod()   # 둘러싸는 box의 넓이
    return inter / union, inter / union - (c - union) / c

gt = torch.tensor([0.0, 0, 2, 2])
for x in (1.0, 4.0, 8.0):                                # 예측 box (x, 0, x + 2, 2)
    p = torch.tensor([x, 0, x + 2, 2], requires_grad=True)
    iou, giou = iou_giou(p, gt)
    (g_iou,) = torch.autograd.grad(iou, p, retain_graph=True)
    (g_giou,) = torch.autograd.grad(giou, p)
    r4 = lambda g: [round(v, 4) + 0.0 for v in g.tolist()]    # + 0.0은 -0.0을 0.0으로
    print(x, round(iou.item(), 4), round(giou.item(), 4), r4(g_iou), r4(g_giou))
```

```text
1.0 0.3333 0.3333 [-0.3333, 0.0, -0.1111, 0.0] [-0.3333, 0.0, -0.1111, 0.0]
4.0 0.0 -0.3333 [0.0, 0.0, 0.0, 0.0] [-0.1667, 0.0, 0.0556, 0.0]
8.0 0.0 -0.6 [0.0, 0.0, 0.0, 0.0] [-0.1, 0.0, 0.06, 0.0]
```

줄마다 $x$, IoU, GIoU, IoU의 gradient, GIoU의 gradient이고, gradient는 $(x_1, y_1, x_2, y_2)$ 순서다.

- $x = 1$에서는 두 box가 반쯤 겹친다. 교집합 2, 합집합 6이라 IoU는 1/3이고, $C$가 합집합과 같아 빈 공간이 없으므로 GIoU도 1/3이다. gradient도 같다. $x_1$과 $x_2$의 gradient가 모두 음수라 box를 정답 쪽(왼쪽)으로 옮기면 값이 오른다.
- $x = 4$와 $x = 8$에서는 겹치지 않아 IoU가 0이고 gradient도 모두 0이다. 예측을 어디로 옮겨도 IoU는 0 그대로라 학습 신호가 없다. GIoU는 −1/3과 −0.6으로 멀수록 낮고, $x_1$의 gradient가 −0.1667·−0.1로 남아 왼쪽 변을 정답 쪽으로 당긴다. $x_2$의 gradient는 양수라 box를 넓히는 쪽도 GIoU를 올린다. 넓히면 $C$의 빈 공간 비율이 줄기 때문이다.

torchvision의 `generalized_box_iou`는 둘러싸는 box의 넓이 $\lvert C \rvert$로 $\mathrm{IoU} - (\lvert C \rvert - \text{union})/\lvert C \rvert$를 셈해 $N \times M$ matrix로 돌려준다 [@Torchvision2026c]. [`boxes.py`](../code/part06/06-05-detection-classic/README.md)의 GIoU도 위 세 값(−0.079365, −0.333333, −0.6)을 냈다. GIoU를 box loss로 쓰는 detector는 [6.10장 §4.1](06-10-detection-detr.md#41-matching-비용과-loss)에서 본다.

### 6.3 전경과 배경의 불균형

§4.6의 배정에서 anchor 192개 가운데 positive는 사진당 평균 4.51개, 곧 2.35%였다. negative는 positive의 약 41배다. 실제 one-stage detector는 이보다 심하다. 사진마다 촘촘히 깔린 약 100k개 위치를 다룬다(§3.4). Lin 등은 이 class imbalance가 두 문제를 낳는다고 본다. 대부분의 위치가 쓸모 있는 학습 신호를 주지 않는 쉬운 negative라 학습이 비효율적이고, 쉬운 negative가 무더기로 학습을 압도해 퇴화한 모델을 만든다 [@Lin2017b].

two-stage detector는 sampling으로 이것을 다룬다. RPN은 모든 anchor로 loss를 셈하면 다수인 negative 쪽으로 치우치므로, 사진마다 anchor 256개를 positive와 negative 최대 1:1로 뽑아 loss를 셈하고, positive가 128개보다 적으면 negative로 채운다 [@Ren2015]. Fast R-CNN은 RoI의 25%를 정답과 IoU 0.5 이상인 proposal에서, 나머지를 최대 IoU가 $[0.1, 0.5)$인 proposal에서 뽑는다 [@Girshick2015]. SSD는 negative default box를 confidence loss가 높은 순으로 골라 negative와 positive의 비를 최대 3:1로 맞추는 hard negative mining을 쓴다 [@Liu2016]. Lin 등은 two-stage의 이 고정 비율이 sampling으로 구현한 암묵적인 class weight(클래스 가중치)와 같다고 본다 [@Lin2017b]. [4.4장 §6](../part04-deep-learning/04-04-loss-functions.md#6-class-비율이-치우친-데이터)의 class weight와 resampling이 detection에서는 이런 모습이다.

### 6.4 focal loss

binary cross-entropy를 다시 쓴다. 정답 $y \in \{0, 1\}$과 모델이 낸 positive 확률 $p$에 대해 $p_t$를 $y = 1$이면 $p$, 아니면 $1 - p$로 두면, cross-entropy는 $\mathrm{CE} = -\log p_t$다 [@Lin2017b]. $p_t$는 모델이 정답 쪽에 준 확률이다. cross-entropy는 이미 쉽게 맞히는 예($p_t \gg 0.5$)에도 무시할 수 없는 크기의 loss를 주므로, 쉬운 예가 많이 모이면 그 작은 loss들이 드문 class를 압도할 수 있다 [@Lin2017b].

첫 대책은 class마다 weight를 곱하는 것이다. α-balanced cross-entropy는 class 1에 $\alpha$, class 0에 $1 - \alpha$의 weight를 주어 $\mathrm{CE} = -\alpha_t \log p_t$로 쓴다($\alpha_t$는 $p_t$처럼 정의) [@Lin2017b]. [4.4장 §6.2](../part04-deep-learning/04-04-loss-functions.md#62-class-weight)의 class weight와 같다. 그러나 $\alpha$는 positive와 negative의 중요도를 맞출 뿐, 쉬운 예와 어려운 예를 구별하지 못한다 [@Lin2017b]. focal loss는 쉬운 예의 weight를 낮춰 어려운 negative에 학습을 모은다 [@Lin2017b]. cross-entropy에 modulating factor $(1 - p_t)^\gamma$($\gamma \ge 0$)를 곱한다 [@Lin2017b].

$$\mathrm{FL}(p_t) = -(1 - p_t)^\gamma \log p_t$$

$\gamma = 0$이면 cross-entropy와 같다. 잘못 맞혀 $p_t$가 작으면 factor가 1에 가까워 loss가 거의 그대로이고, $p_t \to 1$이면 factor가 0으로 가서 잘 맞힌 예의 loss가 줄어든다 [@Lin2017b]. Lin 등의 실험에서는 $\gamma = 2$가 가장 좋았다 [@Lin2017b]. 숫자로 본다.

```python
import torch

p_t = torch.tensor([0.1, 0.5, 0.9, 0.968])               # 정답 쪽에 준 확률
ce = -torch.log(p_t)
for gamma in (0.0, 1.0, 2.0):
    fl = (1 - p_t) ** gamma * ce                         # α 없는 focal loss
    print(gamma, [round(v, 6) for v in fl.tolist()], [round(v, 1) for v in (ce / fl).tolist()])
pos = torch.tensor([0.3])                                # positive anchor 하나, p_t = 0.3
neg = torch.full((1000,), 0.95)                          # 쉬운 negative 1,000개, p_t = 0.95
for gamma in (0.0, 2.0):
    fl = lambda q: ((1 - q) ** gamma * -q.log()).sum()
    print(gamma, round(fl(pos).item(), 4), round(fl(neg).item(), 4))
```

```text
0.0 [2.302585, 0.693147, 0.105361, 0.032523] [1.0, 1.0, 1.0, 1.0]
1.0 [2.072327, 0.346574, 0.010536, 0.001041] [1.1, 2.0, 10.0, 31.2]
2.0 [1.865094, 0.173287, 0.001054, 3.3e-05] [1.2, 4.0, 100.0, 976.6]
0.0 1.204 51.2933
2.0 0.5899 0.1282
```

앞 세 줄은 $\gamma$마다 focal loss와, cross-entropy가 그 몇 배인지다. $\gamma = 2$에서 $p_t = 0.9$인 예의 loss는 $(1 - 0.9)^2 = 0.01$배라 cross-entropy의 1/100이고, $p_t = 0.968$이면 약 1/1000(976.6분의 1)이다. 반면 $p_t = 0.5$에서는 4배, $p_t = 0.1$에서는 1.2배만 줄어든다. 이 가운데 1/100과 약 1/1000, 그리고 $p_t \le 0.5$에서 많아야 4배 줄어든다는 값은 Lin 등이 적은 값과 같다 [@Lin2017b].

뒤 두 줄은 positive anchor 하나($p_t = 0.3$)와 쉬운 negative 1,000개($p_t = 0.95$)의 loss 합이다. cross-entropy에서는 negative 쪽 합 51.29가 positive 1.204의 42.6배다. 하나하나는 0.051로 작지만 1,000개가 모여 학습을 끈다. $\gamma = 2$에서는 positive 0.590이 negative 합 0.128보다 크다.

실제로는 α-balanced 형 $\mathrm{FL}(p_t) = -\alpha_t(1 - p_t)^\gamma \log p_t$를 쓰며, α 없는 형보다 accuracy가 조금 낫다 [@Lin2017b]. $\alpha$와 $\gamma$는 서로 영향을 주므로 함께 골라야 하고, $\gamma$가 커지면 $\alpha$를 조금 낮춰야 했으며 $\gamma = 2$에서는 $\alpha = 0.25$가 가장 좋았다 [@Lin2017b]. positive에 0.25, negative에 0.75를 주는 셈이라, 드문 positive를 오히려 덜 무겁게 둔다. $\gamma$가 쉬운 negative를 이미 크게 줄였기 때문으로 읽을 수 있다. torchvision의 `sigmoid_focal_loss`는 기본값이 `alpha` 0.25, `gamma` 2이다 [@Torchvision2026c]. 구현은 $p = \sigma(\text{입력})$로 두고, cross-entropy는 logit(로짓)에 바로 거는 `binary_cross_entropy_with_logits`로 셈한다 [@Torchvision2026c]. 정답 $y$(코드의 `targets`)로 $p_t = p y + (1 - p)(1 - y)$, $\alpha_t = \alpha y + (1 - \alpha)(1 - y)$를 만들고, loss는 $\mathrm{CE} \cdot (1 - p_t)^\gamma$에 $\alpha_t$를 곱한 값이다 [@Torchvision2026c].

RetinaNet은 focal loss를 사진의 모든 anchor(약 100k개)에 걸어 합하고, 전체 anchor 수가 아니라 정답에 배정된 anchor 수로 나눈다. 대부분의 anchor는 쉬운 negative라 focal loss에서 무시할 만한 loss를 받기 때문이다 [@Lin2017b]. 또 학습 시작 때 모델이 전경에 매기는 확률을 $\pi$로 정하고, 마지막 classification convolution(합성곱)의 bias(편향)를 $b = -\log((1 - \pi)/\pi)$로 초기화한다($\pi = 0.01$). 이것은 loss가 아니라 초기화의 변경이다 [@Lin2017b]. 논문은 $\pi$도 prior라 부르지만 §4.5의 prior(anchor 크기)와 다른 뜻이다. Lin 등은 class imbalance가 심할 때 이 초기화가 cross-entropy와 focal loss 모두에서 학습의 안정성을 높였다고 쓴다 [@Lin2017b]. 많은 배경 anchor가 학습 첫 step에서 크고 불안정한 loss를 내지 않게 하려는 것이다 [@Lin2017b]. 마지막 layer의 출력이 0 근처면 모든 anchor가 $p \approx 0.5$를 내어 negative 하나의 cross-entropy가 $-\log 0.5 \approx 0.693$이지만, $p \approx 0.01$에서 시작하면 $-\log 0.99 \approx 0.010$이다. $\pi = 0.01$이면 $b = -4.595$다. §7은 이 초기화를 쓰지 않고 PyTorch 기본 초기값을 둔다.

focal loss가 바꾸는 것은 weight 자체가 아니라 예마다 gradient의 크기다. $(1 - p_t)^\gamma$는 모델의 현재 확률로 정해지므로, 같은 anchor도 학습 초기에 어려울 때는 크게, 쉬워지면 작게 loss에 들어간다. class weight $\alpha$는 학습 내내 같은 값이다.

### 6.5 한 detector의 loss 합치기

RetinaNet의 classification subnet은 256 channel 3×3 convolution 네 개(각각 ReLU) 뒤에 kernel(커널) $KA$개의 3×3 convolution과 sigmoid를 두어 위치마다 $KA$개의 이진 예측을 낸다($A = 9$) [@Lin2017b]. class마다 「이 anchor가 이 class인가」를 따로 묻는 것이다. box regression subnet은 위치마다 $4A$개를 내며 class와 무관한 regressor다 [@Lin2017b]. 학습 loss는 focal loss와 box regression용 표준 Smooth L1 loss의 합이다 [@Lin2017b]. 구현은 다를 수 있다. torchvision의 RetinaNet은 box regression loss의 기본형이 L1이고(원 논문은 Smooth L1), positive anchor 수로 나누되 [@Torchvision2026c], positive가 0개면 1로 나눈다 [@Torchvision2026c]. SSD는 loss를 짝지어진 default box 수 $N$으로 나누고, $N = 0$이면 loss를 0으로 둔다 [@Liu2016].

이 장의 §7 detector는 RetinaNet과 다른 구성을 쓴다. [6.4장 §3.1](06-04-backbone-neck-head.md#31-head는-shape만-약속한다)의 head처럼 anchor마다 objectness 1개와 class 점수 $K$개를 따로 낸다. objectness에는 무시 anchor를 뺀 모든 anchor에 sigmoid focal loss($\alpha = 0.25$, $\gamma = 2$)를 걸고, class 점수에는 positive anchor에서만 softmax cross-entropy를 건다. offset에는 positive에서만 Smooth L1($\beta = 1/9$, torchvision two-stage detector의 관례)을 건다. 세 항은 각각 합을 batch의 positive 수(0이면 1)로 나눠 더한다. objectness가 「물체가 있나」를, class 점수가 「있다면 무엇인가」를 나눠 맡으므로, inference 때의 점수는 §1.1처럼 $\sigma(\text{objectness}) \times \mathrm{softmax}(\text{class})$다.

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, N, K = 2, 192, 3                                      # batch, anchor 수, class 수
out = torch.randn(B, N, 1 + K + 4)                       # [objectness, class K개, offset 4개]
state = torch.zeros(B, N, dtype=torch.int64)             # 0 negative
state[0, [5, 6]], state[1, 40], state[0, 7] = 1, 1, -1   # positive 3개, 무시 1개
cls, off = torch.randint(0, K, (B, N)), torch.randn(B, N, 4) * 0.1
pos, used = state == 1, state >= 0                       # 무시는 어느 loss에도 들어가지 않는다
n_pos = max(1, int(pos.sum()))
z, t = out[..., 0][used], pos[used].float()
p_t = torch.sigmoid(z) * t + (1 - torch.sigmoid(z)) * (1 - t)
ce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
l_obj = ((0.25 * t + 0.75 * (1 - t)) * (1 - p_t) ** 2 * ce).sum() / n_pos
l_cls = F.cross_entropy(out[..., 1:1 + K][pos], cls[pos], reduction="sum") / n_pos
l_box = F.smooth_l1_loss(out[..., 1 + K:][pos], off[pos], beta=1 / 9, reduction="sum") / n_pos
print(int(used.sum()), n_pos, [round(v.item(), 4) for v in (l_obj, l_cls, l_box)])
```

```text
383 3 [29.5863, 0.8499, 4.1382]
```

두 사진의 anchor 384개 가운데 무시 1개를 뺀 383개가 objectness loss에 들어가고, positive 3개만 class와 box loss에 들어간다. 무작위 출력에서는 objectness 항이 가장 크다. negative 380개의 loss 합을 positive 3개로 나누기 때문이다. `pos`·`used` 두 mask가 어느 출력에 gradient가 가는지를 정한다. offset 출력과 class 출력은 positive 자리에서만, objectness 출력은 무시가 아닌 모든 자리에서 gradient를 받는다.

### 6.6 YOLO v1의 loss

YOLO v1은 같은 문제를 다르게 풀었다. 출력 전체에 sum-squared error를 줄이도록 학습하고, 물체 없는 칸의 confidence가 gradient를 압도하지 않게 box 좌표 loss는 $\lambda_{\text{coord}} = 5$로 키우고 물체 없는 box의 confidence loss는 $\lambda_{\text{noobj}} = 0.5$로 줄인다 [@Redmon2016]. 큰 box의 작은 어긋남이 작은 box의 어긋남보다 덜 중요하도록, 너비·높이 대신 그 제곱근을 예측한다 [@Redmon2016]. 칸마다 box를 여러 개 예측하지만, 학습 때는 정답과 IoU가 가장 높은 predictor 하나만 그 물체에 「책임」을 진다 [@Redmon2016]. loss는 물체가 있는 칸에서만 classification 오차를, 책임진 predictor에서만 box 좌표 오차를 벌한다 [@Redmon2016]. 위치 loss를 맡은 예측에만 건다는 점, 배경 쪽 항을 줄인다는 점이 §6.1·§6.3과 같다. 제곱근은 §4.4에서 log로 크기의 비율을 다룬 것과 같은 방향의 처리다.

## 7. 작은 detector 학습

§4~§6을 하나로 묶어 6.4장의 합성 도형에서 작은 one-stage anchor detector를 학습하고, NMS가 무엇을 지우는지 잰다. 가설을 세운 실험이 아니라 측정이고, 설정과 seed는 결과를 보기 전에 정했다. 이 detector의 AP는 [6.6장](06-06-detection-evaluation.md#44-측정-65장-detector의-ap)에서 잰다.

| 항목 | 값 |
|---|---|
| 데이터 | 합성 도형([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)) train 4,000장(데이터 seed 61), test 500장(seed 63, 정답 1,828개, 사진당 3.656개). 입력은 0~1 그대로, data augmentation(데이터 증강) 없음 |
| 모델 | 작은 backbone의 $C_3$ `(B, 128, 8, 8)` → 3×3 convolution(128 → 128) + ReLU → 1×1 convolution(128 → 24). 24 = anchor 3개 × (objectness 1 + class 3 + offset 4). 초기값은 PyTorch 기본값 |
| anchor | §4.5의 k-means anchor (8, 8)·(12, 12)·(19, 19)를 8×8 칸의 가운데마다, 모두 192개 |
| 배정 | IoU 0.5 이상 positive, 0.4 미만 negative, 사이는 무시. 정답마다 IoU가 가장 높은 anchor는 positive. offset은 §4.4의 encode |
| loss | §6.5의 objectness focal loss + positive의 class cross-entropy + positive의 Smooth L1 |
| 학습 | AdamW, learning rate 0.001, weight decay(가중치 감쇠) 기본값 0.01, batch 32, 600 step(4 epoch와 100 step), learning rate schedule(학습률 스케줄) 없음 |
| 후처리 | 점수 $\sigma(\text{objectness}) \times \mathrm{softmax}(\text{class})$가 0.05 이상인 (anchor, class) 쌍, box를 decode해 [0, 64]로 자르고, class별 NMS(IoU 0.5 초과를 지운다), 사진당 상위 100개 |
| 측정 | 점수 0.5 이상 예측의 precision·recall. 예측을 점수 순으로 같은 class의 아직 맞히지 않은 정답 가운데 IoU가 가장 큰 것과 비교해, 0.5 이상이면 맞힌 것, 곧 true positive(TP, 참 양성)로 친다. 중복 예측은 맞히지 못한 예측 가운데 같은 class 정답과 IoU 0.5 이상인 것, 곧 이미 맞힌 정답을 또 가리킨 예측이다 |
| seed | 모델 seed 5~9. seed마다 새 프로세스로 학습한다 |
| 환경 | Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0 |

precision과 recall은 [3.7장 §2.1](../part03-ml-basics/03-07-precision-recall-f1.md#21-두-비율의-정의)의 정의 그대로다. precision은 남긴 예측 가운데 TP의 비율이고, recall은 정답 1,828개 가운데 맞힌 정답의 비율이다. 점수 threshold와 IoU threshold를 0.5로 고정한 값이라, threshold를 바꿔 가며 보는 AP와는 다르다.

**학습.** [`detector.py`](../code/part06/06-05-detection-classic/README.md)로 seed 하나를 학습하는 데 600 step이 48.5~49.0초(step당 약 81 ms) 걸렸다. seed 5의 100 step 평균 loss는 1.7953, 0.9100, 0.4830, 0.3550, 0.2777, 0.2127로 내려갔다. 다섯 seed 모두 마지막 100 step 평균(0.2050~0.2277)이 그 앞 100 step보다 0.057~0.071 낮아, 600 step에서 loss가 아직 내려가고 있었다. 덜 학습된 상태이므로 아래 값은 이 설정에서의 값이다. seed 5를 새 프로세스로 다시 돌리면 시간 줄을 빼고 출력이 같았다.

**NMS 전과 후.** 다섯 seed의 평균 ± standard deviation(표준편차)과, 괄호 안에 범위를 적는다.

| 항목(점수 ≥ 0.5, IoU ≥ 0.5) | NMS 전 | NMS 후 |
|---|---|---|
| precision | 0.6366 ± 0.0201 (0.6151~0.6638) | 0.9668 ± 0.0082 (0.9550~0.9742) |
| recall | 0.7243 ± 0.0137 (0.7062~0.7391) | 0.7201 ± 0.0119 (0.7035~0.7314) |
| 사진당 예측 수 | 4.17 ± 0.20 (3.89~4.38) | 2.72 ± 0.07 (2.64~2.80) |
| 사진당 중복 예측 수 | 1.430 ± 0.130 (1.244~1.558) | 0.017 ± 0.005 (0.012~0.024) |
| 사진당 예측 수(점수 ≥ 0.05) | 30.76 ± 6.14 (26.19~41.49) | 19.75 ± 4.60 (16.16~27.71) |

다섯 seed 모두에서 NMS가 precision을 0.310~0.341 올렸다. NMS가 지운 false positive는 seed마다 620~780개였고, 그 가운데 616~770개가 중복 예측이었다. NMS 전 false positive 654~843개 가운데 중복은 622~779개(seed마다 92.4~95.6%)였다. 이 설정에서 NMS 전의 틀린 예측은 대부분 엉뚱한 곳이나 틀린 class가 아니라, 맞힌 물체를 한 번 더 가리킨 예측이었다.

recall은 다섯 seed 모두 0.0011~0.0077 내려갔다. NMS가 seed마다 TP 2~14개를 지웠다. 결과를 본 뒤 test 정답을 다시 세어 보니, 같은 사진·같은 class 정답 쌍 1,050개 가운데 IoU가 0.5를 넘는 쌍은 없었다(가장 큰 값 0.4959). 정답끼리는 threshold 0.5의 NMS에 걸릴 만큼 겹치지 않는데도, 이웃한 두 물체를 가리킨 예측끼리는 0.5 넘게 겹칠 수 있다. 아래 그림이 그 예다.

![NMS 전과 후의 예측](../figures/06-05-nms.svg)

그림: seed 5 detector의 test 사진 하나에서 점수 0.5 이상 예측을 NMS 전(왼쪽)과 후(오른쪽)로 그렸다. 흰 점선이 정답(삼각형 여섯 개), 색 실선이 예측이다. 예측이 8개에서 5개로 줄었다.

결과를 본 뒤 이 사진의 예측을 하나씩 판정했다. NMS 전 8개는 TP 5개와 중복 3개였고, NMS 후 5개는 TP 4개와 중복 1개였다. 지워진 셋은 이렇다.

- 점수 0.867인 예측은 정답과 IoU 0.91이었지만, 같은 정답을 IoU 0.81로 가리킨 0.946 예측과 0.80 겹쳐 지워졌다. NMS는 점수가 높은 쪽을 남기지 box가 더 잘 맞는 쪽을 남기지 않는다.
- 0.681 예측은 정답과 0.90이었지만 같은 정답을 가리킨 0.818 예측과 0.75 겹쳐 지워졌다.
- 0.635 예측은 다른 삼각형을 IoU 0.75로 맞혔지만, 0.782 예측과 0.51 겹쳐 지워졌다. 그 0.782 예측은 이웃 삼각형의 중복이었다. 그래서 NMS 뒤에는 이 삼각형을 맞힌 예측이 없다. §5.4에서 본 「다른 물체가 threshold 안에 있으면 놓친다」가 이렇게 일어났다.

![NMS 뒤 예측과 정답](../figures/06-05-predictions.svg)

그림: 같은 detector의 test 사진 넷에서 NMS 뒤 점수 0.5 이상 예측(색 실선)과 정답(흰 점선)이다. 네 장의 예측은 모두 정답을 맞혔다. 왼쪽 두 장은 정답 3·4개 가운데 3개씩 찾았고, 오른쪽 두 장은 정답 6개 가운데 3개와 2개만 찾았다.

NMS가 바꾸지 못하는 것도 있다. NMS 뒤 recall이 0.72라 정답의 약 28%는 점수 0.5 이상으로 맞힌 예측(같은 class, IoU 0.5 이상)이 없었다. NMS는 예측을 지울 뿐 만들지 않는다. 놓친 물체가 학습 부족 때문인지, 작은 물체의 anchor 배정(§4.6) 때문인지는 이 측정으로 가리지 않았다. 점수 0.05 이상 예측은 NMS 뒤에도 사진당 약 20개가 남는다. 이 낮은 점수의 예측은 threshold를 바꿔 가며 보는 AP 계산에 쓰인다([6.6장](06-06-detection-evaluation.md#3-detection의-ap)).

> **주의** 이 측정은 64×64 합성 도형, 600 step, 고정 threshold 0.5에서의 값이다. 덜 학습된 모델이라 학습을 더 하면 값이 달라질 수 있고, 실제 사진에서도 NMS가 같은 비율로 중복을 지운다는 근거는 아니다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 세 곳의 IoU threshold | 배정(§4.3)에서는 anchor를 positive·negative·무시로 나누고(이 장은 0.5·0.4), NMS(§5)에서는 그보다 많이 겹친 낮은 점수 예측을 지우고(0.5), 평가(§7, [6.6장](06-06-detection-evaluation.md#1-예측과-정답-맞추기))에서는 예측이 정답을 맞혔는지 판정한다(0.5). 같은 IoU를 쓰지만 하는 일이 다르고, 값이 같더라도 따로 정한다 |
| anchor·proposal·예측 | anchor는 학습 전에 정해 둔 기준 box다. proposal은 two-stage의 첫 단계가 낸, class 없는 후보 box다. 예측은 head의 offset을 anchor나 proposal 위에서 decode해 점수를 붙인 최종 출력이다 |
| objectness와 class 점수와 confidence score | objectness는 그 자리에 물체가 있는지, class 점수는 있다면 어느 class인지다. confidence score는 예측마다 붙는 최종 점수이고, 이 장의 detector에서는 둘을 곱한 값이다 |
| NMS threshold의 방향 | threshold보다 많이 겹친 예측을 지우므로, threshold를 올리면 더 많이 남고 내리면 더 많이 지운다 |
| Smooth L1·Huber·L1 | Smooth L1은 Huber loss를 $\beta$로 나눈 것이고 $\beta = 1$이면 같다. $\beta \to 0$이면 L1이 된다([4.4장 §2.2](../part04-deep-learning/04-04-loss-functions.md#22-huber-loss)). detection 구현은 $\beta$를 1/9처럼 작게 두거나 L1을 쓰기도 한다 |
| focal loss의 $\alpha$와 class weight | $\alpha$는 class마다 고정된 weight로 [4.4장 §6.2](../part04-deep-learning/04-04-loss-functions.md#62-class-weight)의 class weight와 같다. $\gamma$는 예마다 모델의 현재 확률로 loss를 줄이는 새 항이다 |
| one-stage와 two-stage | network 수가 아니라, 후보를 고른 뒤 후보마다 feature를 다시 뽑아 class와 box를 다듬는 둘째 단계가 있는지로 나뉜다. Faster R-CNN은 backbone 하나를 공유해도 two-stage다 |
| xyxy와 xywh | 둘 다 앞 두 숫자는 왼쪽 위다. 뒤 두 숫자가 오른쪽 아래 꼭짓점인지 너비·높이인지가 다르고, 잘못 읽어도 오류가 나지 않는다 |

## 정리

- detection model의 network는 위치마다 정해진 수의 예측을 내는 고정 크기 tensor를 낸다. 점수 threshold, NMS, 상위 $k$개 자르기가 이것을 사진마다 길이가 다른 `boxes (N, 4)`·`scores (N,)`·`labels (N,)`로 바꾼다. box 표기는 xyxy(torchvision), xywh(COCO), 0~1로 나눈 cxcywh(DETR)가 있고 변환은 덧셈과 나눗셈뿐이다.
- IoU는 교집합 넓이 / 합집합 넓이이고, (0, 0, 4, 4)와 (2, 2, 6, 6)은 $4/28 \approx 0.143$이다. 크기에 무관하므로 같은 픽셀 어긋남이 작은 box에서 IoU를 더 깎는다. 겹치지 않으면 0이고 gradient도 0이다. 모든 쌍의 IoU는 broadcasting으로 `(N, M)` matrix 하나에 센다.
- R-CNN은 selective search의 proposal마다 CNN을 돌렸고, Fast R-CNN은 feature를 한 번만 계산하고 RoI pooling으로 후보마다 고정 크기 feature를 뽑았고, Faster R-CNN은 RPN으로 proposal까지 network가 만들었다. YOLO·SSD·RetinaNet 같은 one-stage detector는 촘촘한 위치마다 바로 class와 box를 낸다. 원 논문의 속도·accuracy는 조건이 달라 행끼리 비교하지 않는다.
- anchor는 위치마다 둔 기준 box다. IoU로 정답에 배정하고(positive·negative·무시, 정답마다 가장 많이 겹친 anchor는 positive), 정답을 $t_x = (x - x_a)/w_a$, $t_w = \log(w/w_a)$ 꼴의 offset으로 encode한다. 정답 box에 $1 - \mathrm{IoU}$ 거리의 k-means를 돌린 anchor 셋(8·12·19)은 손으로 고른 여섯보다 IoU 평균이 0.80 대 0.57로 높았다. 그래도 anchor 간격 8픽셀 때문에 정답의 34%는 「가장 많이 겹친 anchor」 규칙으로만 positive를 받았다.
- NMS는 점수 순으로 box를 남기며 남긴 box와 threshold보다 많이 겹친 box를 지운다. 보통 class마다 따로 걸고, 다른 물체가 threshold 안에 있으면 그 물체를 놓친다.
- detection loss는 class loss에 positive에만 거는 위치 loss(Smooth L1 등)를 더한다. 위치 loss의 gradient는 positive의 offset 출력으로만 간다. GIoU는 둘러싸는 box의 빈 공간을 빼서 떨어진 box에도 gradient를 준다. focal loss $-\alpha_t(1 - p_t)^\gamma \log p_t$는 $\gamma = 2$에서 $p_t = 0.9$인 예의 loss를 같은 $\alpha_t$를 곱한 cross-entropy의 1/100로 줄여, 쉬운 negative 무더기가 학습을 압도하지 않게 한다.
- 합성 도형의 작은 detector(600 step, seed 5~9)에서 NMS는 점수 0.5 이상 예측의 precision을 0.637에서 0.967로 올렸고 recall은 0.724에서 0.720으로 조금 내렸다. 지운 false positive의 대부분은 중복 예측이었고, 지워진 TP 가운데에는 이웃 물체를 맞힌 예측도 있었다.

## 확인 문제

1. (0, 0, 8, 8)과 (2, 2, 6, 6)의 IoU는? 한 box가 다른 box를 완전히 품는데도 IoU가 1이 아닌 까닭은?
2. $G = 20$인 격자의 칸마다 anchor 9개를 두면 anchor는 모두 몇 개인가? 같은 격자에서 YOLO v1처럼 칸마다 box 2개와 class 20개를 내면 출력 tensor의 shape는?
3. 점수가 0.9·0.8·0.7인 box 셋이 있다. 0.9 box와 0.8 box의 IoU는 0.6, 0.9 box와 0.7 box의 IoU는 0.3이다. threshold 0.5의 NMS 뒤에 남는 box는?
4. $\gamma = 2$의 focal loss(α 없음)는 $p_t = 0.99$인 예에서 cross-entropy의 몇 배인가?
5. 위치 loss를 negative anchor에는 걸지 않는 까닭을 두 가지로 설명하라.

<details>
<summary>답</summary>

1. 교집합은 작은 box 전체라 $4 \times 4 = 16$이고, 합집합은 큰 box 전체라 64다. IoU는 $16/64 = 0.25$다. IoU는 두 box가 같은 영역인지를 재므로, 한쪽이 다른 쪽을 품어도 크기가 다르면 합집합의 나머지가 분모에 남는다. 큰 box의 3/4이 작은 box 밖에 있다.
2. $20 \times 20 \times 9 = 3{,}600$개다. YOLO v1 방식이면 칸마다 $2 \cdot 5 + 20 = 30$개라 $20 \times 20 \times 30$이다(§1.1).
3. 0.9 box를 먼저 남긴다. 0.8 box는 0.9 box와 0.6 > 0.5라 지운다. 0.7 box는 0.9 box와 0.3이라 남는다. 지워진 0.8 box와 0.7 box가 얼마나 겹치는지는 상관없다. 남은 box와의 IoU만 본다. 남는 box는 0.9와 0.7이다.
4. $\mathrm{FL}/\mathrm{CE} = (1 - 0.99)^2 = 0.0001$, 곧 1/10,000배다.
5. 첫째, negative anchor에는 맞출 정답 box가 없다. Fast R-CNN의 $[u \ge 1]$처럼 배경에는 box라는 목표가 정의되지 않는다(§6.1). 둘째, 정답에서 먼 후보에 box를 맞추라고 하면 배울 수 없는 문제가 된다. R-CNN이 IoU 0.6을 넘는 proposal만 box regression에 쓴 것과 같은 이유다. 그래서 위치 loss의 gradient는 positive의 offset 출력으로만 가고, negative는 class나 objectness 출력으로 「배경」만 배운다.

</details>

## 더 읽을거리

- [@Girshick2014] R-CNN. proposal마다 CNN feature를 뽑는 구성, class별 NMS, SVM의 negative threshold 고르기가 있다. box regression의 식은 저자의 arXiv 확장 버전 부록에 있다
- [@Girshick2015] Fast R-CNN. RoI pooling(§2.1), multi-task loss와 Smooth L1(§2.3), mini-batch sampling을 설명한다
- [@Ren2015] Faster R-CNN. RPN, anchor, 배정 규칙과 box encode, 구현 세부(NeurIPS 버전의 §3)와 one-stage 대 two-stage 비교(§4)가 있다
- [@Liu2016] SSD. 여러 feature map의 default box, matching strategy, hard negative mining이 있다
- [@Redmon2016] YOLO v1. 격자 출력과 sum-squared error loss의 설계(§2.2)가 있다
- [@Redmon2017] YOLO v2. anchor box 도입과 k-means로 prior를 고르는 Dimension Clusters가 있다
- [@Lin2017b] focal loss와 RetinaNet. class imbalance의 분석, focal loss의 식과 $\alpha$·$\gamma$ 실험, prior 초기화가 있다
- [@Rezatofighi2019] GIoU. IoU의 성질과 GIoU의 정의, 축에 나란한 box에서의 계산 알고리즘이 있다
- [@Bodla2017] Soft-NMS. NMS가 이웃 물체를 놓치는 이유와 점수를 낮추는 대안이 있다
- [@Tian2019] FCOS와 [@Zhou2019] CenterNet. anchor 없는 one-stage detector 두 가지다
- [@Torchvision2026c] torchvision의 `box_iou`·`nms`·`batched_nms`·`sigmoid_focal_loss`와 detection 모델 소스. 이 장의 구현을 실제 도구와 대조할 수 있다
