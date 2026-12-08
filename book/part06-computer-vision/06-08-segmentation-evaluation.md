# 6.8 segmentation 평가: mask IoU·mIoU·Dice·PQ

> **수준** L3 · **선수** [6.6 detection 평가: 예측-정답 matching과 AP·mAP](06-06-detection-evaluation.md), [6.7 image segmentation](06-07-segmentation.md) · **이 장의 질문** mask IoU·mIoU·Dice·PQ는 각각 무엇을 재나? 검출 평가와 무엇이 같고 무엇이 다른가?

## 한눈에

- segmentation(분할)의 예측과 정답은 픽셀의 집합인 mask(마스크)다. mask IoU는 intersection over union(IoU)을 bounding box(경계 상자) 넓이 대신 픽셀 수로 센 것이다. 겹친 픽셀 수를 합친 픽셀 수로 나눈다. box는 물체 모양을 거칠게 감싸므로 같은 예측에서도 box IoU와 mask IoU가 다르다. 합성 도형의 삼각형은 경계 box를 꽉 채운 mask를 내도 box IoU는 1인데 mask IoU는 평균 0.543이었다. mask AP는 6.6장의 average precision(AP, 평균 정밀도)에서 IoU만 mask IoU로 바꾼 것이다.
- semantic segmentation(의미론적 분할)은 픽셀마다 정답 class(클래스)와 예측 class의 쌍을 세어 confusion matrix(혼동 행렬)를 만든다. class마다 true positive(TP, 참 양성)·false positive(FP, 거짓 양성)·false negative(FN, 거짓 음성) 픽셀 수로 IoU $= \mathrm{TP}/(\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$를 구하고, 이를 평균한 것이 mean intersection over union(mIoU)이다. confusion matrix를 데이터 전체에서 쌓은 뒤 나누느냐, 이미지마다 IoU를 내 평균하느냐에 따라 숫자가 달라진다. 6.7장의 모델을 다시 학습해 재면 물체 3 class의 mIoU가 데이터 전체 누적으로 0.805, 이미지마다 평균으로 0.727이었다(모델 seed(시드) 5~9의 평균).
- Dice similarity coefficient(DSC)는 픽셀 단위의 F1 score(F1 점수)이고 $\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$라 같은 TP·FP·FN에서 나온 값 하나끼리는 IoU와 같은 순서를 낸다. 그러나 여러 이미지의 평균을 내면 두 지표가 모델의 순서를 다르게 매길 수 있다.
- panoptic quality(PQ)는 같은 class 안에서 IoU가 0.5를 넘는 예측과 정답만 쌍으로 묶는다. segment가 겹치지 않으므로 그런 쌍은 정답마다 많아야 하나라 matching(매칭)이 유일하다. PQ는 쌍의 평균 IoU인 segmentation quality(SQ)와 segment 단위 F1인 recognition quality(RQ)의 곱이다. 정답에서 같은 class 물체 둘을 합치거나 하나를 쪼갠 예측은 semantic map이 정답과 같아 mIoU가 1인데 PQ는 0.87·0.81로 내려갔다.
- 검출 평가와 비교하면 mask AP는 matching과 AP를 그대로 쓰고 IoU 계산만 바꾼다. mIoU는 matching이 없고 픽셀을 센다. PQ는 score 없이 IoU 0.5 초과의 유일한 matching으로 segment를 센다. 수치를 보고할 때는 집계 방식, 평균에 넣은 class, ignore 픽셀의 처리를 함께 밝힌다.

## 1. mask IoU

### 1.1 box 대신 픽셀 집합

[6.5장 §2.1](06-05-detection-classic.md#21-정의와-손-계산)에서 IoU를 두 도형의 교집합 넓이를 합집합 넓이로 나눈 값으로 정의했다. segmentation의 예측과 정답은 box가 아니라 mask, 곧 픽셀의 집합이다([6.7장 §1.1](06-07-segmentation.md#11-세-출력-tensor)). 넓이를 픽셀 수로 세면 같은 식이 그대로 mask에 걸린다. 정답 mask $G$와 예측 mask $P$의 mask IoU는 다음과 같다.

$$\mathrm{IoU}(G, P) = \frac{\lvert G \cap P\rvert}{\lvert G \cup P\rvert}$$

$\lvert G \cap P\rvert$는 두 mask에 모두 속한 픽셀 수, $\lvert G \cup P\rvert$는 어느 한쪽에라도 속한 픽셀 수다. COCO API의 `mask.py`도 표준 IoU를 교집합 넓이를 합집합 넓이로 나눈 값으로 적는다 [@COCO2026]. box IoU를 쓰던 자리에 mask IoU를 넣으면 0~1의 값, 크기 무관성, 두 도형에 대칭인 성질이 모두 그대로다.

### 1.2 손 계산

4×4 이미지에서 정답 mask가 7픽셀, 예측 mask가 6픽셀이다. 칸마다 정답과 예측을 비교하면 네 종류가 나온다. 둘 다 물체인 칸이 [3.7장 §1.2](../part03-ml-basics/03-07-precision-recall-f1.md#12-positive-class와-네-칸)의 TP, 예측만 물체인 칸이 FP, 정답만 물체인 칸이 FN, 둘 다 아닌 칸이 true negative(TN, 참 음성)다.

![mask IoU 손 계산](../figures/06-08-mask-iou.svg)

그림: 4×4 칸의 TP 5, FN 2, FP 1, TN 8. 점선은 두 mask의 경계 box다. mask IoU는 5/8, box IoU는 6/9다.

겹친 픽셀은 TP 5개, 합친 픽셀은 TP + FP + FN = 5 + 1 + 2 = 8개라 mask IoU는 $5/8 = 0.625$다. 두 mask의 경계 box는 정답이 3×3, 예측이 2×3이고, 예측 box가 정답 box 안에 들어가 교집합이 6, 합집합이 9라 box IoU는 $6/9 = 0.667$이다.

```python
import torch

G = torch.zeros(4, 4, dtype=torch.bool)                  # 정답 mask 7픽셀
G[0:2, 0:3] = True
G[2, 1] = True
P = torch.zeros(4, 4, dtype=torch.bool)                  # 예측 mask 6픽셀
P[0:3, 1:3] = True
inter, union = (G & P).sum().item(), (G | P).sum().item()
print(f"겹침 {inter}, 합집합 {union}, mask IoU {inter / union:.4f}")

def box(m):                                              # mask의 경계 box (x1, y1, x2, y2), 픽셀 경계
    r, c = m.any(1).nonzero()[:, 0], m.any(0).nonzero()[:, 0]
    return c.min().item(), r.min().item(), c.max().item() + 1, r.max().item() + 1

(a1, b1, a2, b2), (c1, d1, c2, d2) = box(G), box(P)
bi = max(0, min(a2, c2) - max(a1, c1)) * max(0, min(b2, d2) - max(b1, d1))
area = lambda x1, y1, x2, y2: (x2 - x1) * (y2 - y1)
print(box(G), box(P), f"box IoU {bi / (area(*box(G)) + area(*box(P)) - bi):.4f}")
```

```text
겹침 5, 합집합 8, mask IoU 0.6250
(0, 0, 3, 3) (1, 0, 3, 3) box IoU 0.6667
```

`G & P`와 `G | P`가 교집합과 합집합이다. bool tensor(텐서)의 `sum`이 픽셀 수를 센다. 경계 box는 합성 도형의 정답과 같은 방식으로, 물체 픽셀이 있는 행과 열의 범위로 만든다([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)). 예제 폴더의 [`metrics.py`](../code/part06/06-08-segmentation-evaluation/README.md)는 같은 계산을 여러 mask를 쌓은 batch(배치)에 한 번에 하고, 이 손 계산과 같은 값을 출력한다.

### 1.3 box IoU와 mask IoU는 다르다

box는 mask를 감싸는 가장 작은 직사각형이라, 물체가 아닌 픽셀을 품는다. COCO 논문은 bounding box가 관절이 있는 물체에서 특히 거친 근사라서, 꼭 맞는 box 안 픽셀의 대부분이 물체가 아닐 수도 있고, instance mask가 localization을 더 정확히 잰다고 쓴다 [@Lin2014]. 합성 도형 test 500장(데이터 seed 63)의 정답 물체 1,828개로 두 IoU를 비교한다. 난수가 없는 계산이다.

| class | 물체 수 | (1, 1) 옮긴 mask의 mask IoU | 같은 쌍의 box IoU | box를 꽉 채운 mask의 mask IoU |
|---|---|---|---|---|
| 정사각형 | 532 | 0.724 | 0.739 | 0.948 |
| 원 | 634 | 0.740 | 0.741 | 0.762 |
| 삼각형 | 662 | 0.638 | 0.730 | 0.543 |

값은 class 안의 평균이다. 셋째와 넷째 칸은 정답 mask를 오른쪽과 아래로 1픽셀씩 옮긴 mask를 예측으로 두고 잰 mask IoU와, 두 mask의 경계 box로 잰 box IoU다. 삼각형은 662개 가운데 659개에서 box IoU가 mask IoU보다 컸다. 삼각형의 box는 빈 모서리를 넓게 품어, 옮긴 만큼 잃는 픽셀이 box에서는 덜 드러난다. 원은 두 값이 비슷했고 634개 가운데 485개에서 오히려 mask IoU가 컸다. 정사각형은 532개 가운데 383개에서 두 값이 같았다. 가려지지 않은 정사각형은 mask가 곧 box이기 때문이다.

마지막 칸은 모양을 전혀 맞히지 않고 정답의 경계 box를 꽉 채운 mask를 냈을 때다. 이때 box IoU는 언제나 1이다. mask IoU는 삼각형에서 평균 0.543이었고, 662개 가운데 57개는 0.5 미만, 1개는 정확히 0.5였다. 정답 mask는 경계 box 안에 들어가므로 이때 mask IoU는 정답 넓이를 box 넓이로 나눈 값이다. 연속 도형으로 보면 이 부의 삼각형(꼭짓점이 위, 밑변이 box 폭)은 box의 1/2, 원은 $\pi/4 \approx 0.785$를 채우고, 정사각형은 box를 다 채운다. 표의 0.543·0.762·0.948은 이 연속 비율에 가깝고, 정사각형의 평균이 1보다 작은 것은 가려져 box를 다 채우지 못한 149개 때문이다. box 기준으로는 완벽한 예측이 mask 기준으로는 IoU 0.5 matching([6.6장 §1.2](06-06-detection-evaluation.md#12-coco-평가-코드의-규칙))을 통과하지 못할 수 있다. mask IoU는 box IoU가 보지 못하는 모양을 잰다.

### 1.4 mask AP

instance segmentation(인스턴스 분할)의 표준 지표는 AP이고, AP는 precision-recall curve(PR curve, 정밀도-재현율 곡선)를 그리려고 object segment마다 confidence score(신뢰도 점수)를 요구한다 [@Kirillov2019]. 그 AP의 계산은 6.6장의 것이다. COCO 평가 코드 `cocoeval.py`는 `iouType`을 `'segm'`·`'bbox'`·`'keypoints'` 가운데 하나로 둔다 [@COCO2026]. `iouType`이 `'segm'`이면 `computeIoU`가 정답과 예측의 mask를 꺼내 `maskUtils.iou(d, g, iscrowd)`로 IoU를 센다 [@COCO2026]. `'bbox'`일 때와 바뀌는 것은 이 IoU matrix(행렬)뿐이다. 그 뒤의 (이미지, class)별 matching([6.6장 §1.2](06-06-detection-evaluation.md#12-coco-평가-코드의-규칙)), 101점 interpolated precision(보간 정밀도)의 AP([6.6장 §3.1](06-06-detection-evaluation.md#31-38장의-ap와-같은-것과-다른-것)), class와 IoU threshold(임곗값) 10개의 평균([6.6장 §4.1](06-06-detection-evaluation.md#41-class-평균과-iou-threshold-평균))은 box와 같다. [6.7장 §3.2](06-07-segmentation.md#32-class마다-m-times-m-mask)에서 본 Mask R-CNN의 mask AP가 이렇게 잰 값이다.

그래서 mask AP의 성질도 6.6장의 box AP와 같다. 예측마다 score가 있어야 하고, 같은 물체에 낸 두 번째 mask는 FP이며, TN은 없다. 다른 것은 IoU가 모양까지 본다는 점이다. §1.3의 삼각형처럼 위치와 크기는 맞혔어도 모양이 틀리면 mask AP에서는 TP가 되지 못할 수 있다.

> **표준과 관례** COCO의 crowd 영역은 평가에서 무시되어 detector(검출기) 점수에 영향을 주지 않는다 [@Lin2014]. 그래서 crowd 정답과의 IoU는 계산이 다르다. `mask.py`는 정답이 crowd이면 예측이 crowd 영역의 어느 부분과도 맞을 수 있게, 합집합 대신 예측의 넓이로 나눈다 [@COCO2026]. [6.6장 §1.4](06-06-detection-evaluation.md#14-voc의-matching-규칙)의 ignore 규칙과 함께 쓰이는 계산이다. 합성 도형에는 crowd가 없다.

> **핵심** mask IoU는 겹친 픽셀 수를 합친 픽셀 수로 나눈다. box IoU와 달리 모양을 본다. mask AP는 6.6장의 AP에서 IoU 계산만 mask IoU로 바꾼 것이다.

## 2. class별 IoU와 mIoU

### 2.1 confusion matrix의 칸으로 세기

semantic segmentation의 출력은 물체 목록이 아니라 픽셀마다 class 번호를 적은 map이다([6.7장 §1.1](06-07-segmentation.md#11-세-출력-tensor)). 물체가 없으니 matching도 없다. 픽셀을 하나의 예제로 보고 [3.7장 §1.3](../part03-ml-basics/03-07-precision-recall-f1.md#13-표로-늘어놓기)의 confusion matrix를 만든다. 행이 정답 class, 열이 예측 class이고, 칸 $(i, j)$는 정답이 $i$인데 $j$로 예측한 픽셀 수다.

class $c$를 positive로 보면 대각선 칸이 TP, 그 열의 나머지 합이 FP, 그 행의 나머지 합이 FN이다. class $c$의 IoU는 다음과 같다.

$$\mathrm{IoU}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c + \mathrm{FN}_c}$$

분자는 정답과 예측이 모두 $c$인 픽셀, 분모는 정답이나 예측 어느 한쪽이라도 $c$인 픽셀이라 §1.1의 mask IoU를 class $c$의 픽셀 전체에 건 것과 같다. Kirillov 등도 semantic segmentation의 IoU를 class마다 맞게 예측한 픽셀 수를 예측이나 정답 어느 쪽에든 속한 픽셀 수로 나눈 비율로 설명한다 [@Kirillov2019]. Cityscapes 논문은 같은 식을 PASCAL VOC의 intersection-over-union, 다른 이름으로 Jaccard index라 부른다 [@Cordts2016]. TN은 이 식에 들어가지 않는다. 배경이 넓은 이미지에서 맞힌 배경 픽셀이 아무리 많아도 물체 class의 IoU는 오르지 않는다.

class별 IoU를 평균한 것이 mean intersection over union(mIoU)이고, FCN 논문은 mean IU라 부른다 [@Long2015]. 이 값은 [6.4장 §3.4](06-04-backbone-neck-head.md#34-측정-고정한-backbone-위의-새-head)와 [6.7장 §2.3](06-07-segmentation.md#23-fcn의-skip-32s16s8s)에서 이미 썼다. Kirillov 등은 semantic segmentation에서 흔히 쓰는 지표로 pixel accuracy(픽셀 정확도), mean accuracy(평균 정확도), IoU를 들고, 이 지표들은 픽셀 출력과 label(라벨)만으로 계산해 물체 수준의 label은 완전히 무시한다고 쓴다 [@Kirillov2019]. 같은 class 물체 둘이 맞닿아 있으면 semantic map에서 한 덩어리가 되고([6.7장 §1.3](06-07-segmentation.md#13-확인-서로-바꾸기)), mIoU는 그 둘을 구별했는지 묻지 않는다. §4의 PQ가 그 빈자리를 맡는다.

### 2.2 FCN의 네 지표

FCN 논문은 semantic segmentation 평가에서 흔히 쓰는 지표 네 가지를 보고한다. pixel accuracy와 region IU, 곧 class 영역의 IoU를 변형한 것들이다 [@Long2015]. 기호는 다음과 같다. $n_{ij}$는 class $i$인 픽셀 가운데 class $j$로 예측된 픽셀 수, $n_{cl}$은 class 수, $t_i = \sum_j n_{ij}$는 class $i$ 픽셀의 총수다 [@Long2015]. $n_{ij}$가 confusion matrix의 칸이고 $t_i$가 행의 합이다.

| 지표 | 식 [@Long2015] | 무엇을 평균하나 |
|---|---|---|
| pixel accuracy | $\sum_i n_{ii} / \sum_i t_i$ | 픽셀 |
| mean accuracy | $\frac{1}{n_{cl}} \sum_i n_{ii} / t_i$ | class별 recall(재현율) |
| mean IU | $\frac{1}{n_{cl}} \sum_i \frac{n_{ii}}{t_i + \sum_j n_{ji} - n_{ii}}$ | class별 IoU |
| frequency weighted IU | $\frac{1}{\sum_k t_k} \sum_i \frac{t_i\, n_{ii}}{t_i + \sum_j n_{ji} - n_{ii}}$ | class별 IoU, 정답 픽셀 수로 가중 |

mean IU의 분모 $t_i + \sum_j n_{ji} - n_{ii}$는 행의 합(정답이 $i$)과 열의 합(예측이 $i$)을 더하고 두 번 센 대각선 칸을 뺀 것이라, $\mathrm{TP} + \mathrm{FP} + \mathrm{FN}$과 같다. mean accuracy의 $n_{ii}/t_i$는 class $i$의 recall이다. pixel accuracy는 모든 픽셀의 accuracy이고, frequency weighted IU는 픽셀이 많은 class의 IoU에 더 큰 무게를 준다.

3 class의 4×4 map으로 손 계산한다. 정답은 배경(0) 10픽셀, class 1이 4픽셀, class 2가 2픽셀이다.

```python
import torch

gt = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1], [0, 2, 2, 0], [0, 0, 0, 0]])     # 정답 semantic map
pred = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 0], [0, 2, 0, 0], [0, 0, 0, 0]])   # 예측 semantic map
K = 3
cm = torch.bincount(gt.flatten() * K + pred.flatten(), minlength=K * K).reshape(K, K)
print(cm)                                                # 행 정답, 열 예측
tp = cm.diag()
fp, fn = cm.sum(0) - tp, cm.sum(1) - tp                  # 열 합 − 대각, 행 합 − 대각
iou = tp / (tp + fp + fn)
t = cm.sum(1)                                            # class마다 정답 픽셀 수
print("class IoU", [round(v, 4) for v in iou.tolist()])
print(f"pixel acc {tp.sum() / t.sum():.4f}, mean acc {(tp / t).mean():.4f}, "
      f"mIoU {iou.mean():.4f}, fwIoU {(t * iou).sum() / t.sum():.4f}")
```

```text
tensor([[9, 1, 0],
        [1, 3, 0],
        [1, 0, 1]])
class IoU [0.75, 0.6, 0.5]
pixel acc 0.8125, mean acc 0.7167, mIoU 0.6167, fwIoU 0.6812
```

`gt * K + pred`는 픽셀마다 (정답, 예측) 쌍을 $0 \sim K^2 - 1$의 번호 하나로 바꾸고, `bincount`가 번호마다 픽셀 수를 세어 $K \times K$로 접는다. 손으로 따라가면 class 1은 TP 3, FP 1(배경을 1로 본 칸), FN 1(1을 배경으로 본 칸)이라 IoU가 $3/5 = 0.6$이다. class 2는 TP 1, FN 1이라 $1/2 = 0.5$, 배경은 TP 9, FP 2, FN 1이라 $9/12 = 0.75$다. 맞힌 픽셀은 $9 + 3 + 1 = 13$개라 pixel accuracy는 $13/16 = 0.8125$이고, mIoU는 세 IoU의 평균 $0.6167$이다. 넷 가운데 pixel accuracy가 가장 높고 mIoU가 가장 낮다. 픽셀이 많은 배경을 잘 맞히고 작은 class 2를 반만 맞힌 예측이기 때문이다.

예제 폴더의 `metrics.py`는 같은 계산을 함수로 두고, class마다 정답과 예측 픽셀을 집합으로 만들어 세는 느린 구현과 FCN의 식을 $n_{ij}$로 그대로 옮긴 구현을 무작위 map 200개에서 비교한다. confusion matrix는 모든 칸이 같았고, 네 지표의 최대 차이는 $1.1 \times 10^{-16}$이었다.

### 2.3 두 집계: 데이터 전체와 이미지마다

test set(테스트 세트)에 이미지가 여러 장이면 평균을 내는 순서가 둘이다.

- **데이터 전체 누적.** 모든 이미지의 픽셀로 confusion matrix 하나를 쌓은 뒤 class마다 IoU를 한 번 계산한다.
- **이미지마다 평균.** 이미지마다 IoU를 계산하고, 그 값을 이미지에 대해 평균한다.

두 방식은 다른 숫자를 낸다. 이미지 A에는 100픽셀짜리 큰 물체가 있고, 예측은 그중 90픽셀을 맞히고 물체 밖 10픽셀을 더 칠했다. 이미지 B에는 10픽셀짜리 작은 물체가 있고, 예측은 2픽셀만 맞혔다.

```python
import torch

def counts(gt, pred):                                    # 물체 class(1)의 TP, FP, FN
    return torch.stack([(gt & pred).sum(), (~gt & pred).sum(), (gt & ~pred).sum()])

A_gt, A_pr = torch.zeros(16, 16, dtype=torch.bool), torch.zeros(16, 16, dtype=torch.bool)
A_gt[0:10, 0:10] = True                                  # 이미지 A: 큰 물체 100픽셀
A_pr[0:10, 0:9] = True                                   # 90픽셀을 맞히고
A_pr[10, 0:10] = True                                    # 물체 밖 10픽셀을 더 칠했다
B_gt, B_pr = torch.zeros(16, 16, dtype=torch.bool), torch.zeros(16, 16, dtype=torch.bool)
B_gt[0:2, 0:5] = True                                    # 이미지 B: 작은 물체 10픽셀
B_pr[0, 0:2] = True                                      # 2픽셀만 맞혔다
cA, cB = counts(A_gt, A_pr), counts(B_gt, B_pr)
iou = lambda c: (c[0] / c.sum()).item()                  # TP / (TP + FP + FN)
print("A", cA.tolist(), round(iou(cA), 4), "B", cB.tolist(), round(iou(cB), 4))
print(f"이미지마다 IoU를 내 평균 {(iou(cA) + iou(cB)) / 2:.4f}")
print(f"칸을 먼저 더해 한 번에 {iou(cA + cB):.4f}")
```

```text
A [90, 10, 10] 0.8182 B [2, 0, 8] 0.2
이미지마다 IoU를 내 평균 0.5091
칸을 먼저 더해 한 번에 0.7667
```

![두 집계](../figures/06-08-aggregation.svg)

그림: 물체 class의 IoU. 이미지마다 평균은 두 이미지에 같은 무게를 주고, 칸을 더해 한 번에 나누면 픽셀이 많은 이미지 A가 결과를 정한다.

A의 IoU는 $90/110 = 0.818$, B는 $2/10 = 0.2$다. 이미지마다 평균하면 $(0.818 + 0.2)/2 = 0.509$다. 칸을 먼저 더하면 TP 92, FP 10, FN 18이라 $92/120 = 0.767$이다. 누적 방식에서 B의 실패는 분모 120 가운데 8픽셀로만 드러난다. 같은 예측의 같은 class인데 두 숫자가 0.26 차이다.

Cityscapes는 누적 방식을 쓴다. 지표는 IoU $= \mathrm{TP}/(\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$이고, TP·FP·FN 픽셀 수는 test set 전체에 대해 센다 [@Cordts2016]. 평가 코드도 confusion matrix 하나를 만들고 모든 (예측, 정답) 이미지 쌍의 픽셀 수를 그 matrix에 더해 나간다 [@Cityscapes2026]. Cordts 등은 이 전역 IoU가 이미지에서 넓은 면적을 차지하는 물체 쪽으로 치우친다고 쓴다 [@Cordts2016]. 위의 A와 B가 그 치우침이다. 그래서 Cityscapes는 instance 수준의 iIoU를 함께 보고한다. iIoU는 TP와 FN을 셀 때 픽셀마다 그 class의 평균 instance 크기를 그 픽셀이 속한 정답 instance의 크기로 나눈 값을 곱하고, FP는 instance에 속하지 않으므로 가중하지 않는다 [@Cordts2016]. 작은 instance의 픽셀이 더 무겁게 세진다. Cordts 등의 대조 실험에서는 정답 map을 2배로 subsample했다가 원래 해상도로 되돌린 것을 예측으로 쓰면 IoU는 거의 그대로였지만, 작은 물체에 미치는 영향이 커서 iIoU는 뚜렷이 떨어졌다 [@Cordts2016].

이미지마다 평균하는 쪽의 근거도 있다. 영상 분석 지표의 권고를 모은 Metrics Reloaded는 segmentation에서 같은 이미지의 픽셀이 서로 강하게 상관하므로, 지표를 이미지마다 먼저 계산한 뒤 이미지들에 대해 집계하라고 권한다 [@MaierHein2024]. 이 권고는 생의학 영상 맥락의 것이고 특정 benchmark(벤치마크)의 관례가 아니다.

> **표준과 관례** mIoU의 집계 방식은 benchmark와 평가 코드가 정한다. Cityscapes는 test set 전체에서 픽셀을 센다 [@Cordts2016]. FCN 논문의 식은 $n_{ij}$를 데이터 전체에서 누적하는지 이미지마다 세는지 밝히지 않는다. Metrics Reloaded는 이미지마다 계산한 뒤 집계하라고 권한다 [@MaierHein2024]. 두 방식은 같은 예측에서 다른 숫자를 내므로, 논문의 mIoU를 비교할 때는 어느 평가 코드로 쟀는지부터 본다.

### 2.4 pixel accuracy의 함정

[3.6장 §6.3](../part03-ml-basics/03-06-evaluation-design.md#63-class-imbalance-언제나-정상이면-099)에서 class imbalance(클래스 불균형)가 있으면 가장 흔한 class만 답해도 accuracy가 높다는 것을 보았다. segmentation에서는 픽셀 단위로 그대로 나타난다. 합성 도형 test 500장의 픽셀은 배경이 85.16%, 정사각형·원·삼각형이 5.66%·5.47%·3.71%다. 모든 픽셀을 배경이라 답하는 예측을 네 지표로 재면 다음과 같다.

| 지표 | 모두 배경이라 답한 값 |
|---|---|
| pixel accuracy | 0.8516 |
| frequency weighted IU | 0.7253 |
| mean accuracy | 0.2500 |
| mIoU(배경 포함 4 class) | 0.2129 |
| mIoU(물체 3 class) | 0 |

`metrics.py`의 출력이다. 물체를 하나도 찾지 못한 예측이 pixel accuracy 0.85를 받는다. frequency weighted IU도 배경 IoU 0.8516에 배경 비율 0.8516을 곱한 값이라 0.73이다. mean accuracy는 배경의 recall 1과 물체 class의 recall 0을 평균해 0.25이고, mIoU는 배경 IoU 0.8516을 4로 나눈 0.2129다. [6.4장 §3.4](06-04-backbone-neck-head.md#34-측정-고정한-backbone-위의-새-head)에서 무작위 backbone(백본)을 고정한 head가 정확히 이 값을 냈다. class마다 같은 무게를 주는 mean accuracy와 mIoU가 [3.7장 §5.2](../part03-ml-basics/03-07-precision-recall-f1.md#52-세-가지-평균)의 macro average(매크로 평균)와 같은 역할을 한다. PASCAL VOC의 표준 지표도 배경을 포함한 모든 class에 대해 평균한 mean pixel IU였고 [@Long2015], VOC test server가 주는 지표는 mean IU 하나뿐이었다 [@Long2015].

배경을 평균에 넣을지도 숫자를 바꾼다. 배경 IoU는 모델이 거의 배우지 못해도 높게 나오기 쉽다. [6.7장 §2.7](06-07-segmentation.md#27-실험-upsampling-방식과-skip)은 배경 IoU가 모든 실행에서 0.95 이상이라 넣으면 조건 사이의 차이가 흐려진다고 보고 물체 3 class의 mIoU를 썼다. 어느 쪽이든 「mIoU」라고만 쓰면 다시 낼 수 없다.

### 2.5 평가하지 않는 픽셀: void와 ignore

정답을 정할 수 없는 픽셀도 있다. 물체 경계가 모호하거나, class 목록 밖의 물체이거나, 사람이 label을 붙이지 않은 영역이다. 이런 픽셀은 학습과 평가에서 뺀다. FCN의 학습은 정답에서 모호하거나 어렵다고 표시해 둔(masked out) 픽셀을 무시한다 [@Long2015]. Cityscapes의 평가에서는 void로 표시한 픽셀이 점수에 기여하지 않는다 [@Cordts2016]. 평가 코드의 class별 IoU는 tp / (tp + fp + fn)이고, fp를 셀 때 정답이 평가하지 않는 label인 픽셀은 뺀다 [@Cityscapes2026]. 분모가 0이면 NaN을 돌려주고 [@Cityscapes2026], class 평균은 NaN이 아닌 값만으로 낸다 [@Cityscapes2026]. 정답에도 예측에도 없는 class는 평균에서 빠진다는 뜻이다.

PyTorch에서는 이런 픽셀에 정해 둔 값을 적고 loss(손실)와 confusion matrix에서 같은 픽셀을 뺀다. `nn.CrossEntropyLoss`의 `ignore_index`는 무시할 target 값을 정하고, 그 target은 입력 gradient(기울기)에 기여하지 않으며, `reduction='mean'`이면 무시하지 않은 target만으로 평균한다 [@PyTorch2026e]. 기본값은 −100이고 class 범위 $[0, C)$ 밖이어도 된다 [@PyTorch2026e].

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
logits = torch.randn(1, 3, 4, 4)                         # (B, C, H, W): C = 3 class(이 예의 모든 class)
gt = torch.tensor([[[0, 0, 1, 1], [0, 255, 1, 1], [0, 255, 2, 2], [0, 0, 2, 2]]])   # 255: 평가하지 않는 픽셀
loss = F.cross_entropy(logits, gt, ignore_index=255)
keep = gt != 255
by_hand = F.cross_entropy(logits.permute(0, 2, 3, 1)[keep], gt[keep])   # 255 픽셀을 뺀 나머지의 평균
print(round(loss.item(), 6), round(by_hand.item(), 6), int(keep.sum()))
pred = logits.argmax(1)
cm = torch.bincount(gt[keep] * 3 + pred[keep], minlength=9).reshape(3, 3)   # 평가에서도 같은 픽셀을 뺀다
print(cm.tolist(), int(cm.sum()))
print(torch.nn.CrossEntropyLoss().ignore_index)           # 따로 주지 않을 때의 값
```

```text
1.366448 1.366448 14
[[1, 2, 3], [0, 3, 1], [4, 0, 0]] 14
-100
```

`ignore_index=255`로 구한 loss가 255 픽셀 둘을 빼고 남은 14픽셀로 구한 평균과 같다. confusion matrix도 같은 14픽셀만 세어 칸의 합이 14다. 255처럼 다른 값으로 표시한 데이터를 쓰면서 `ignore_index`를 넘기지 않으면 기본값 −100과 맞지 않는다. 그 픽셀은 class 범위 $[0, C)$ 밖의 target이 되어, 위 블록에서 `ignore_index` 없이 `F.cross_entropy(logits, gt)`를 부르면 CPU에서 `IndexError: Target 255 is out of bounds.`가 난다. 표시 값과 `ignore_index`를 함께 확인한다. 평가 코드에서도 같은 픽셀을 빼야 학습과 평가가 같은 픽셀을 본다.

> **핵심** semantic segmentation의 class IoU는 confusion matrix에서 $\mathrm{TP}/(\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$이고 TN을 쓰지 않는다. mIoU는 데이터 전체를 누적하느냐 이미지마다 평균하느냐, 배경을 넣느냐, ignore 픽셀을 어떻게 빼느냐에 따라 숫자가 바뀐다. pixel accuracy는 배경이 많은 데이터에서 아무것도 찾지 못한 예측에도 높게 나온다.

## 3. Dice

### 3.1 픽셀 단위의 F1

[3.7장 §4.5](../part03-ml-basics/03-07-precision-recall-f1.md#45-f1이-보지-않는-칸)에서 DSC가 픽셀 단위로 세면 F1과 같다고 했다. Metrics Reloaded는 DSC와 픽셀 수준에서 적용한 F1 score를 같은 지표의 다른 이름으로 적는다 [@MaierHein2024]. [3.7장 §4.1](../part03-ml-basics/03-07-precision-recall-f1.md#41-harmonic-mean으로-합친다)의 F1 식을 픽셀의 칸으로 쓰면 다음과 같다.

$$\mathrm{Dice} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}} = \frac{2\lvert G \cap P\rvert}{\lvert G\rvert + \lvert P\rvert}$$

둘째 식은 $\lvert G\rvert = \mathrm{TP} + \mathrm{FN}$, $\lvert P\rvert = \mathrm{TP} + \mathrm{FP}$에서 나온다. IoU와 분자는 같은 겹침이고, 분모만 다르다. IoU는 합집합으로 나누고, Dice는 두 mask의 넓이를 더한 값의 절반으로 나눈다. 한쪽을 알면 다른 쪽을 계산할 수 있다.

$$\mathrm{Dice} = \frac{2\,\mathrm{IoU}}{1 + \mathrm{IoU}}, \qquad \mathrm{IoU} = \frac{\mathrm{Dice}}{2 - \mathrm{Dice}}$$

Metrics Reloaded도 DSC와 IoU가 다른 정보 없이 이 식으로 서로 계산된다고 적는다 [@MaierHein2024]. §1.2의 손 계산에서 IoU 0.625는 Dice $1.25/1.625 = 0.769$이고, TP 5, FP 1, FN 2로 직접 세어도 $10/13 = 0.769$다. $2x/(1 + x)$는 0~1에서 커지기만 하는 함수라, 예측 하나와 정답 하나의 비교에서는 IoU가 큰 쪽이 Dice도 크다. 0과 1에서는 두 값이 같고 그 사이에서는 Dice가 IoU보다 크다. Metrics Reloaded는 두 지표가 수학적으로 가까워서 어느 쪽을 고를지는 대개 사용자나 분야가 무엇을 더 좋아하느냐로 정해진다고 쓴다 [@MaierHein2024].

### 3.2 평균을 내면 순서가 바뀔 수 있다

식이 일대일이어도 평균을 낸 뒤에는 다르다. $2x/(1 + x)$는 직선이 아니라서, IoU의 평균을 Dice로 바꾼 값과 Dice의 평균이 같지 않다. 모델 A는 이미지 두 장에서 IoU 1과 0을, 모델 B는 0.45와 0.45를 냈다고 하자.

```python
import torch

iou = torch.tensor([0.1, 0.5, 0.625, 0.9])
dice = lambda x: 2 * x / (1 + x)                         # Dice = 2 IoU / (1 + IoU)
print([round(v, 4) for v in dice(iou).tolist()])
A = torch.tensor([1.0, 0.0])                             # 모델 A가 이미지 두 장에서 낸 IoU
B = torch.tensor([0.45, 0.45])                           # 모델 B
print(f"평균 IoU  A {A.mean():.4f}  B {B.mean():.4f}")
print(f"평균 Dice A {dice(A).mean():.4f}  B {dice(B).mean():.4f}")
empty = torch.zeros(4, 4, dtype=torch.bool)              # 정답도 예측도 빈 mask
print(2 * (empty & empty).sum() / (empty.sum() + empty.sum()))
```

```text
[0.1818, 0.6667, 0.7692, 0.9474]
평균 IoU  A 0.5000  B 0.4500
평균 Dice A 0.5000  B 0.6207
tensor(nan)
```

평균 IoU로는 A가 0.5, B가 0.45로 A가 앞선다. 평균 Dice로는 A가 0.5, B가 0.621로 B가 앞선다. Dice는 중간 값을 IoU보다 크게 올려 주므로(0.45 → 0.621), 고르게 중간쯤 맞힌 모델이 한 장은 완벽하고 한 장은 완전히 놓친 모델보다 유리해진다. 두 지표 가운데 어느 것을 평균하느냐가 모델의 순서를 바꿀 수 있다. 논문끼리 「Dice」와 「IoU」를 바꿔 계산해 비교하는 것은 같은 TP·FP·FN에서 나온 class 하나의 값(이미지 하나든 데이터 전체 누적이든)에서만 맞고, 여러 이미지나 여러 class를 평균한 값에는 맞지 않는다.

### 3.3 빈 mask, 작은 구조, 경계

위 코드의 마지막 줄은 정답도 예측도 빈 mask의 Dice다. 분자와 분모가 모두 0이라 NaN이 나온다. IoU도 같다. 물체가 없는 이미지에서 물체가 없다고 맞힌 경우가 「완벽」인지 「정의되지 않음」인지는 식이 정하지 않는다. Metrics Reloaded는 이미지마다 object detection(객체 검출)이나 instance segmentation을 검증할 때 이미지에 대상 구조가 없거나 예측이 없으면 흔한 지표에서 0으로 나누기가 생겨 NaN이 된다고 지적한다 [@MaierHein2024]. 그 경우에는 NaN을 지표 계산에서 빼되, 빈 예측이 빈 정답과 맞으면 precision(정밀도)과 $F_\beta$를 1로 두라고 권한다 [@MaierHein2024]. 정답 object가 없는 이미지는 이미지 평균 recall(Metrics Reloaded의 이름으로 sensitivity)에서 빼라고도 한다 [@MaierHein2024]. semantic segmentation의 권고는 다르다. 지표 값을 집계할 때 NaN은 그 지표의 가장 나쁜 값으로 두라고 권하고, 이미지 6장의 DSC 가운데 NaN 둘을 무시하면 평균이 0.90, 0으로 두면 0.60이 되는 예를 든다 [@MaierHein2024]. §2.5의 Cityscapes 코드는 class 평균에서 NaN을 빼는 쪽이었다 [@Cityscapes2026]. 어느 규칙을 썼는지에 따라 평균이 크게 달라지므로 함께 적는다.

작은 구조에서는 overlap 지표가 거칠다. DSC와 IoU 같은 overlap 지표는 segmentation 품질 평가의 사실상 표준이고 Metrics Reloaded도 기본으로 권하지만, 대상 구조가 격자 크기에 비해 늘 작고 정답에 잡음이 있을 수 있으면 예외로 둔다 [@MaierHein2024]. 아주 작은 구조가 있는 데이터에 DSC를 쓰는 것을 지표 선택의 흔한 잘못의 예로 들기도 한다 [@MaierHein2024]. 까닭은 넓이와 경계의 비율이다. mask IoU는 크기 변동이 큰 task(과제)에서 작은 구조에 지나치게 큰 페널티를 주는데, 2차원에서 경계 픽셀 수는 크기에 선형으로, 전체 픽셀 수는 제곱으로 늘기 때문이다 [@MaierHein2024]. 경계에서 한 픽셀 어긋나는 것이 작은 물체에서는 넓이의 큰 비율이다. [6.6장 §2.2](06-06-detection-evaluation.md#22-같은-픽셀-오차-다른-iou)에서 box IoU로 본 현상과 같다. §4.4에서 합성 도형으로 잰다.

overlap 지표의 약점은 모양을 보지 못한다는 것과 작은 구조·크기 변동이 큰 구조에서의 한계이고, 그래서 Metrics Reloaded는 boundary 지표를 함께 쓰라고 권한다 [@MaierHein2024]. 이름만 소개한다.

- **Normalized Surface Distance(NSD).** 경계 픽셀에 대한 DSC를 재고, 무엇을 맞는 경계로 볼지는 tolerance hyperparameter(하이퍼파라미터)가 정한다 [@MaierHein2024]. 정답 labeling(라벨링)이 부정확할 수 있어 그 오차를 감안해야 할 때 Metrics Reloaded가 기본으로 권하는 boundary 지표다 [@MaierHein2024].
- **Boundary IoU.** tolerance 없이 일정 폭 안의 예측 윤곽과 정답 윤곽의 겹침을 잰다 [@MaierHein2024].
- **Hausdorff distance(HD).** 한 경계의 모든 점에서 다른 경계까지의 가장 짧은 거리들 가운데 최댓값이다. HD95는 최댓값 대신 95번째 percentile(백분위수)을 써서 공간 outlier(이상치)에 덜 민감하다 [@MaierHein2024].

[6.7장 §2.6](06-07-segmentation.md#26-loss-픽셀마다-cross-entropy)의 Dice loss는 이 지표를 확률에 대해 미분 가능하게 바꾼 학습 목표다. 같은 이름이지만 평가에서는 argmax로 고른 class의 0·1 mask로 센다.

> **핵심** Dice는 픽셀의 F1이고 $\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$다. 값 하나끼리는 순서가 같지만, 여러 이미지를 평균하면 두 지표가 모델의 순서를 다르게 매길 수 있다. 빈 mask는 0/0이고, 그 처리 규칙이 평균을 바꾼다.

## 4. panoptic quality

### 4.1 segment를 쌍으로 묶는다

mIoU는 픽셀을 세고, mask AP는 score가 있는 instance를 센다. panoptic segmentation(파놉틱 분할)의 출력은 둘 다 아니다. 모든 픽셀에 class를 매기고 things의 픽셀에는 물체 번호까지 매기며([6.7장 §1.2](06-07-segmentation.md#12-things와-stuff)), segment마다 confidence score를 요구하지 않는다 [@Kirillov2019]. Kirillov 등은 이 출력을 재는 지표로 PQ를 제안했다.

PQ는 segment 단위로 센다. stuff class는 이미지 안의 같은 class 픽셀이 모두 한 segment이고, things class는 (class, 물체 번호)가 같은 픽셀이 한 segment다 [@Kirillov2019]. 이미지마다, class마다 예측 segment와 정답 segment를 쌍으로 묶는다. 둘은 IoU가 0.5보다 「엄격히」 클 때만 쌍이 될 수 있다 [@Kirillov2019]. 같은 class 안에서만 쌍을 찾으므로, matching은 예측과 정답 segment를 세 집합으로 나눈다. 묶인 쌍이 TP, 쌍이 없는 예측 segment가 FP, 쌍이 없는 정답 segment가 FN이다 [@Kirillov2019].

### 4.2 matching이 유일한 까닭

6.6장의 matching은 score 순서로 정답을 차지해 나가는 절차였고, 순서가 바뀌면 결과가 바뀔 수 있었다. PQ의 matching에는 순서가 필요 없다. panoptic segmentation은 픽셀마다 semantic label 하나와 instance 번호 하나만 주므로 구성상 segment가 겹칠 수 없다 [@Kirillov2019]. 이 성질에서 다음이 나온다.

> 한 이미지의 예측과 정답 panoptic segmentation이 주어지면, 정답 segment마다 IoU가 0.5를 넘는 예측 segment는 많아야 하나이고, 그 반대도 같다 [@Kirillov2019].

증명은 한 단락이다 [@Kirillov2019]. 정답 segment $g$와 두 예측 segment $p_1$, $p_2$를 생각한다. $\lvert p_i \cup g\rvert \ge \lvert g\rvert$이므로 다음이 성립한다.

$$\mathrm{IoU}(p_i, g) = \frac{\lvert p_i \cap g\rvert}{\lvert p_i \cup g\rvert} \le \frac{\lvert p_i \cap g\rvert}{\lvert g\rvert}$$

$p_1$과 $p_2$는 겹치지 않으므로 $g$ 안에서도 서로 다른 픽셀을 덮는다. 곧 다음이 성립한다.

$$\lvert p_1 \cap g\rvert + \lvert p_2 \cap g\rvert \le \lvert g\rvert$$

두 부등식을 더하면 $\mathrm{IoU}(p_1, g) + \mathrm{IoU}(p_2, g) \le 1$이다. 그래서 $\mathrm{IoU}(p_1, g) > 0.5$이면 $\mathrm{IoU}(p_2, g)$는 0.5보다 작다. $p$와 $g$의 역할을 바꾸면 예측 하나에 IoU가 0.5를 넘는 정답도 하나뿐이다 [@Kirillov2019].

쌍 후보가 정답마다·예측마다 많아야 하나이므로 고를 것이 없다. greedy든 optimal이든 합리적인 matching 전략이면 모두 같은 matching을 낸다 [@Kirillov2019]. score 순서도, 동점 처리도 필요 없다. threshold를 0.5보다 낮추면 다른 matching 기법이 필요해지지만, Kirillov 등은 실험에서 IoU가 0.5 이하인 쌍이 실제로 드물어 낮은 threshold가 필요 없다고 쓴다 [@Kirillov2019].

「초과」가 중요하다. IoU가 정확히 0.5인 경우를 보자.

```python
import torch

gt = torch.zeros(2, 4, dtype=torch.int64)
gt[:, 1:3] = 1001                                        # 정답 물체 4픽셀
pr = torch.zeros(2, 4, dtype=torch.int64)
pr[0, 1:3], pr[1, 1:3] = 1001, 1002                      # 예측 둘이 2픽셀씩 나눠 덮는다
for p in (1001, 1002):
    inter = ((gt == 1001) & (pr == p)).sum().item()
    union = ((gt == 1001) | (pr == p)).sum().item()
    print(p, f"IoU {inter}/{union} = {inter / union}", "> 0.5:", inter / union > 0.5, "≥ 0.5:", inter / union >= 0.5)
```

```text
1001 IoU 2/4 = 0.5 > 0.5: False ≥ 0.5: True
1002 IoU 2/4 = 0.5 > 0.5: False ≥ 0.5: True
```

예측 두 segment가 정답 4픽셀을 2픽셀씩 정확히 나눠 덮으면 둘 다 IoU가 0.5다. 증명의 부등식은 합이 1 이하라는 것뿐이라 0.5와 0.5가 함께 나올 수 있다. 조건이 「0.5 이상」이면 정답 하나에 후보가 둘이 되어 유일성이 깨진다. 「0.5 초과」이면 둘 다 쌍이 아니다. 예제 폴더의 [`pq.py`](../code/part06/06-08-segmentation-evaluation/README.md)는 무작위 4×4 panoptic 정답과 예측 5,000쌍에서 IoU가 0.5를 넘는 쌍 1,292개를 찾았고, 정답마다·예측마다 그런 쌍의 수는 언제나 하나 이하였다.

![PQ의 matching 손 계산](../figures/06-08-pq-matching.svg)

그림: 8×8 정답(왼쪽)과 예측(오른쪽). 회색은 배경, 색은 정사각형 class의 물체다. p1·p2는 각각 g1·g2와 IoU가 0.5를 넘어 TP, p3는 FP, g3는 FN이다.

### 4.3 PQ = SQ × RQ

class 하나의 PQ는 다음과 같다 [@Kirillov2019].

$$\mathrm{PQ} = \frac{\sum_{(p, g) \in \mathrm{TP}} \mathrm{IoU}(p, g)}{\lvert\mathrm{TP}\rvert + \frac{1}{2}\lvert\mathrm{FP}\rvert + \frac{1}{2}\lvert\mathrm{FN}\rvert}$$

분자는 묶인 쌍의 IoU 합, $\lvert\mathrm{TP}\rvert$·$\lvert\mathrm{FP}\rvert$·$\lvert\mathrm{FN}\rvert$은 각 집합의 segment 수다. 분모의 $\frac{1}{2}\lvert\mathrm{FP}\rvert + \frac{1}{2}\lvert\mathrm{FN}\rvert$은 쌍 없는 segment에 페널티를 주려고 더한 것이다 [@Kirillov2019]. 분자와 분모에 $\lvert\mathrm{TP}\rvert$를 곱하고 나누면 두 항의 곱이 된다 [@Kirillov2019].

$$\mathrm{PQ} = \underbrace{\frac{\sum_{(p, g) \in \mathrm{TP}} \mathrm{IoU}(p, g)}{\lvert\mathrm{TP}\rvert}}_{\mathrm{SQ}} \times \underbrace{\frac{\lvert\mathrm{TP}\rvert}{\lvert\mathrm{TP}\rvert + \frac{1}{2}\lvert\mathrm{FP}\rvert + \frac{1}{2}\lvert\mathrm{FN}\rvert}}_{\mathrm{RQ}}$$

SQ는 쌍이 된 segment의 평균 IoU이고, RQ는 detection에서 흔히 쓰는 F1 score다 [@Kirillov2019]. RQ의 식은 [3.7장 §4.1](../part03-ml-basics/03-07-precision-recall-f1.md#41-harmonic-mean으로-합친다)의 $2\mathrm{TP}/(2\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$에서 분자와 분모를 2로 나눈 것이다. 픽셀이 아니라 segment를 센 F1이다. SQ는 쌍이 된 segment에 대해서만 재므로 SQ와 RQ는 서로 따로 움직이지 않는다 [@Kirillov2019]. IoU가 낮은 쌍이 0.5 아래로 떨어지면 SQ는 오르고 RQ는 내려간다.

class마다 이 값을 따로 계산한 뒤 class에 대해 평균하며, 그래서 PQ는 class imbalance에 둔감하다 [@Kirillov2019]. class 안에서는 넓이와 상관없이 모든 segment가 같은 비중을 받는다 [@Kirillov2019]. 큰 물체 하나와 작은 물체 하나는 RQ에서 똑같이 하나다. §2.3의 누적 mIoU가 큰 물체 쪽으로 치우치는 것과 다르다. stuff class들에 대해서만 평균한 것을 $\mathrm{PQ}^{\mathrm{St}}$, thing class들에 대해서만 평균한 것을 $\mathrm{PQ}^{\mathrm{Th}}$라 쓴다 [@Kirillov2019].

그림의 예를 손으로 센다. 정사각형 class는 p1–g1이 겹침 12, 합집합 20으로 IoU 0.6, p2–g2가 겹침 9, 합집합 12로 0.75라 TP 둘이다. p3는 배경 위에 있어 FP, g3는 덮은 예측이 없어 FN이다. SQ는 $(0.6 + 0.75)/2 = 0.675$, RQ는 $2/(2 + 0.5 + 0.5) = 0.667$이고, PQ는 둘의 곱 0.45다. 배경(stuff)은 이미지마다 segment가 하나다. 정답 배경 35픽셀과 예측 배경 30픽셀이 22픽셀 겹쳐 IoU가 $22/43 = 0.512$이고, 0.5를 넘어 TP다. 배경 class의 PQ는 0.512다.

```python
import torch

gt = torch.zeros(8, 8, dtype=torch.int64)                # 0 배경(stuff), 1000번대 정사각형(things)
gt[0:4, 0:4], gt[0:3, 5:8], gt[5:7, 5:7] = 1001, 1002, 1003    # 정답 g1·g2·g3
pr = torch.zeros(8, 8, dtype=torch.int64)
pr[0:4, 1:5], pr[0:4, 5:8], pr[5:8, 0:2] = 1001, 1002, 1003    # 예측 p1·p2·p3
for cls in (0, 1):                                       # class마다 따로 쌍을 찾는다
    G = [v for v in gt.unique().tolist() if v // 1000 == cls]
    P = [v for v in pr.unique().tolist() if v // 1000 == cls]
    tp = []
    for g in G:
        for p in P:
            inter = ((gt == g) & (pr == p)).sum().item()
            union = ((gt == g) | (pr == p)).sum().item()
            if inter / union > 0.5:                      # 0.5 「초과」만 쌍이 된다
                tp.append((g, p, round(inter / union, 4)))
    fp, fn = len(P) - len(tp), len(G) - len(tp)
    sq = sum(v for _, _, v in tp) / len(tp)
    rq = len(tp) / (len(tp) + 0.5 * fp + 0.5 * fn)
    print(f"class {cls}: TP {tp}, FP {fp}, FN {fn}, SQ {sq:.4f}, RQ {rq:.4f}, PQ {sq * rq:.4f}")
```

```text
class 0: TP [(0, 0, 0.5116)], FP 0, FN 0, SQ 0.5116, RQ 1.0000, PQ 0.5116
class 1: TP [(1001, 1001, 0.6), (1002, 1002, 0.75)], FP 1, FN 1, SQ 0.6750, RQ 0.6667, PQ 0.4500
```

`v // 1000`이 panoptic 번호에서 class를 꺼낸다([6.7장 §1.3](06-07-segmentation.md#13-확인-서로-바꾸기)의 약속). 두 class를 평균한 PQ는 $(0.512 + 0.45)/2 = 0.481$이다. 이 블록은 TP 쌍을 모두 세어도 되는데, §4.2의 유일성 덕분에 정답 하나가 두 번 세지는 일이 없다. `pq.py`는 같은 계산에 아래의 void 규칙을 더하고, class마다 test 전체의 TP·FP·FN 수와 IoU 합을 모아 PQ를 낸다. 위 손 계산과 같은 값을 출력한다.

> **표준과 관례** PQ는 정답의 void 픽셀(class 밖이거나 모호하거나 알 수 없는 픽셀)에 대한 예측을 평가하지 않는다. matching 때 예측 segment에서 정답이 void인 픽셀을 빼고 IoU를 계산하고 [@Kirillov2019], matching 뒤 쌍이 없는 예측 segment 가운데 void 픽셀 비율이 matching threshold를 넘는 것은 지워 FP로 세지 않는다 [@Kirillov2019]. 같은 class의 붙어 있는 instance를 나누기 어려우면 instance 번호 대신 group label을 쓰는데, group 영역은 matching에 쓰지 않고, 쌍 없는 예측 가운데 같은 class group 픽셀 비율이 threshold를 넘는 것은 FP로 세지 않는다 [@Kirillov2019]. Kirillov 등은 Cityscapes와 COCO를 이런 관례의 예로 든다 [@Kirillov2019]. COCO에서는 이것을 crowd라 부른다(§1.4).

### 4.4 측정: 정답에 오류를 넣으면

PQ가 어떤 오류에 어떻게 움직이는지 모델 없이 잰다. 합성 도형 test 500장(데이터 seed 63)의 정답 panoptic map을 예측으로 쓰면 PQ·SQ·RQ가 모두 1이다. 여기에 오류를 하나씩 넣는다. 설정은 측정 전에 정했다.

- **합치기.** 같은 class 물체가 둘 이상인 이미지에서 쌍 하나를 골라 둘째 물체의 픽셀에 첫째 물체의 번호를 준다.
- **쪼개기.** 이미지마다 물체 하나를 골라 mask 열 번호의 중앙값을 기준으로 왼쪽과 오른쪽 두 segment로 나눈다.
- **class 바꾸기.** 이미지마다 물체 하나를 골라 class를 다른 두 class 가운데 하나로 바꾼다.
- **경계 1픽셀 침식.** 모든 물체에서 다른 번호와 맞닿은 픽셀을 배경으로 바꾼다.

앞의 셋은 어느 물체를 고를지를 seed 5~9로 뽑아 다섯 번 쟀다. 침식은 난수가 없다. 마지막 칸은 예측 panoptic map을 1000으로 나눈 몫, 곧 semantic map으로 잰 mIoU(배경 포함 4 class, 데이터 전체 누적)다.

| 넣은 오류 | PQ | SQ | RQ | mIoU |
|---|---|---|---|---|
| 없음 | 1 | 1 | 1 | 1 |
| 합치기(359장) | 0.867 | 0.943 | 0.917 | 1 |
| 쪼개기(500장) | 0.807 | 0.925 | 0.869 | 1 |
| class 바꾸기(500장) | 0.794 | 1 | 0.794 | 0.659~0.681 |
| 경계 1픽셀 침식(500장) | 0.698 | 0.760 | 0.908 | 0.785 |

PQ·SQ·RQ는 4 class 평균의 다섯 seed 평균이고, seed 사이의 standard deviation(표준편차)은 모두 0.003 이하였다. PQ = SQ × RQ는 class 하나에서 성립하고, 표는 class마다 낸 세 값을 따로 평균했으므로 PQ가 SQ × RQ와 조금 다르다(경계 침식에서 $0.760 \times 0.908 = 0.690$). 오류마다 움직이는 항이 다르다.

- **합치기**는 semantic map을 바꾸지 않는다. 같은 class 물체 둘에 같은 번호를 줬을 뿐이라, mIoU는 다섯 seed 모두 1 그대로다. PQ는 0.867로 내려갔다. 합친 segment는 두 물체의 픽셀을 정확히 덮고 두 물체는 겹치지 않으므로, 물체 하나와의 교집합은 그 물체, 합집합은 합친 segment다. 곧 합친 segment와 물체 하나의 IoU는 그 물체의 넓이를 두 물체 넓이의 합으로 나눈 값이다. 그래서 대개 합친 segment는 둘 가운데 큰 물체와 IoU가 0.5를 넘어 TP가 되지만 IoU가 1보다 작아 SQ가 내려가고, 작은 물체는 쌍이 없어 FN이 되어 RQ가 내려간다. 두 물체의 보이는 픽셀 수가 정확히 같으면 두 IoU가 모두 0.5라 어느 쪽과도 쌍이 되지 못하고(§4.2), FN 둘과 FP 하나가 된다. 물체 3 class의 FN은 seed마다 361~364개로 합친 359개보다 많았고, 그 차이는 seed마다 넓이가 같은 쌍의 수이자 FP 수(2~5개)와 같았다.
- **쪼개기**도 semantic map은 그대로라 mIoU가 1이다. 반으로 나눈 조각은 원래 물체와 IoU가 0.5 근처라, 한쪽이 0.5를 넘으면 TP와 FP 하나, 둘 다 0.5 이하이면 FN 하나와 FP 둘이 된다. 물체 3 class의 FP는 seed마다 600~617개로, 쪼갠 500개보다 100~117개 많았다. 그만큼의 물체는 두 조각 모두 0.5를 넘지 못해 FN이 되었다.
- **class 바꾸기**는 SQ가 1 그대로다. class가 바뀐 segment는 다른 class라 쌍이 되지 못해 FP 하나와 FN 하나를 낳고, 쌍이 된 나머지는 IoU가 1이다. RQ만 내려간다. 이 오류는 semantic map도 바꿔 mIoU가 0.659~0.681로 내려갔다.
- **경계 침식**은 모든 물체의 IoU를 1보다 작게 만들어 SQ를 0.760으로 내린다. 작은 물체는 IoU가 0.5 이하로 떨어져 쌍이 되지 못하고 FN과 FP가 되므로 RQ도 0.908로 내려간다. 그렇게 된 물체는 1,828개 가운데 236개였고, 넓이가 15~151픽셀(중앙값 36)이었다. 50픽셀 미만인 물체 269개 가운데 206개가 그랬고, 200픽셀 이상인 물체 602개 가운데는 하나도 없었다. §3.3에서 본 대로 한 픽셀의 경계가 작은 물체에서는 넓이의 큰 비율이다.

합치기와 쪼개기는 픽셀의 class를 하나도 틀리지 않았지만 물체를 잘못 셌다. mIoU는 이 오류를 보지 못하고, PQ는 RQ와 SQ로 드러낸다. 반대로 class 바꾸기는 mIoU가 PQ보다 크게 내려갔다. 물체 수의 27%(500/1,828)에서 픽셀이 다른 class로 옮겨 가, 두 class의 IoU가 함께 깎이기 때문이다. 두 지표는 다른 실수를 크게 본다.

> **핵심** PQ는 같은 class 안에서 IoU가 0.5를 넘는 segment 쌍만 TP로 센다. segment가 겹치지 않으므로 이 matching은 유일하다. PQ = SQ × RQ에서 SQ는 쌍의 평균 IoU, RQ는 segment 단위의 F1이다. 물체를 합치거나 쪼개는 오류는 mIoU를 바꾸지 않지만 PQ를 내린다.

## 5. 검출 평가와 무엇이 같고 다른가

세 지표를 6.6장의 detection AP와 나란히 놓는다.

| | detection AP·mask AP | mIoU·Dice | PQ |
|---|---|---|---|
| 세는 단위 | 예측 box·mask | 픽셀 | segment |
| matching | score 순 greedy, IoU ≥ threshold | 없음 | IoU > 0.5, 유일 |
| score | 필요하다 | 쓰지 않는다 | 쓰지 않는다 |
| IoU threshold | COCO는 10개의 평균 | 없음 | 0.5 하나 |
| TN | 없다 | 픽셀 TN이 있지만 IoU·Dice는 쓰지 않는다 | 없다 |
| class 평균 | 한다 | 한다(배경을 넣을지 정한다) | 한다(things·stuff를 따로도) |
| 무엇을 보상하나 | score 순서의 품질 | 픽셀 겹침 | 쌍의 겹침(SQ)과 물체를 세는 것(RQ) |

같은 것부터 본다. 셋 모두 IoU를 쓰고, class마다 따로 센 뒤 평균한다. detection AP와 PQ에는 TN이 없다. 물체 단위로 셀 때 TN이 정의되지 않는다는 것은 [3.7장 §4.5](../part03-ml-basics/03-07-precision-recall-f1.md#45-f1이-보지-않는-칸)에서 보았다. Metrics Reloaded도 object detection에는 TN이 없어서 accuracy·specificity(특이도)·AUROC(ROC 곡선 아래 넓이) 같은 classification(분류) 지표를 쓸 수 없고 confusion matrix의 세 칸만으로 지표를 만들어야 한다고 쓴다 [@MaierHein2024]. 픽셀 단위에서는 TN이 있지만, IoU와 Dice는 TN을 쓰지 않고 pixel accuracy만 쓴다. 그래서 pixel accuracy는 배경에 끌린다. frequency weighted IU도 TN은 쓰지 않지만 class IoU를 정답 픽셀 수로 가중해 배경에 끌린다(§2.4).

다른 것은 matching과 score다. detection AP는 예측마다 score가 있고, score 순으로 정답을 차지하는 greedy matching의 결과로 TP·FP를 정한다([6.6장 §1.2](06-06-detection-evaluation.md#12-coco-평가-코드의-규칙)). AP는 그 score 순서가 얼마나 좋은지를 잰다. PQ는 score를 쓰지 않는다. 예측 segment끼리 겹치지 않는다는 조건에 기대어 IoU 0.5 초과의 쌍이 유일하므로, 순서를 정할 score가 필요 없다(§4.2). Metrics Reloaded도 예측이 겹칠 수 없고 class score가 없으면 IoU > 0.5에 기반한 배정 전략을 권한다 [@MaierHein2024]. mIoU에는 matching 자체가 없다. 물체를 구별하지 않고 픽셀을 세기 때문이다.

instance segmentation 모델의 출력은 mask가 겹치고 score가 있어 mask AP에 맞다. 같은 출력에 PQ를 재려면 먼저 겹침을 풀어야 하고, Kirillov 등은 confidence 순으로 앞 segment가 차지한 픽셀을 빼는 non-maximum suppression(NMS, 비최대 억제) 비슷한 절차를 썼다 [@Kirillov2019]. [6.7장 §5](06-07-segmentation.md#5-panoptic-둘을-합치기)에서 따라간 절차다. 그렇게 잰 instance segmentation 결과에서 AP와 PQ는 함께 움직였다 [@Kirillov2019]. 같은 방법 사이의 순서를 두 지표가 비슷하게 매겼다는 뜻이다. semantic segmentation 결과에서도 mean IoU가 좋은 방법이 PQ도 좋았고, Cityscapes에서는 방법 사이의 PQ 차이가 IoU 차이에 대응했다 [@Kirillov2019]. ADE20k에서는 PQ 차이가 IoU 차이보다 훨씬 컸다 [@Kirillov2019]. ADE20k 2017 Places Challenge test 1k 부분집합의 stuff class에서(값은 백분율), G-RMI는 IoU가 30.6으로 CASIA IVA JD의 32.3과 비슷했지만 $\mathrm{PQ}^{\mathrm{St}}$는 19.3 대 27.4로 크게 낮았다 [@Kirillov2019]. 이미지에 없는 class의 작은 조각을 많이 만들어서였고, 이것은 픽셀 오류를 세는 IoU에는 조금, instance 오류를 세는 PQ에는 크게 영향을 주었다 [@Kirillov2019]. §4.4의 측정과 같은 방향이다. 픽셀을 세는 지표와 segment를 세는 지표는 다른 실수에 민감하다.

PQ는 정답과 예측에 대해 대칭이라, 사람 annotation 둘을 비교할 때 어느 쪽을 정답으로 둘지 상관없다 [@Kirillov2019]. 이 성질은 label끼리의 일치도를 잴 때 쓰이고, label의 품질은 [6.9장](06-09-labels.md#3-label-품질-기준과-일치도)에서 다룬다.

> **주의** 같은 segmentation 결과에 mask AP·mIoU·PQ를 모두 낼 수 있지만, 세 숫자는 다른 질문에 답한다. mask AP 0.4와 PQ 0.4, mIoU 0.4는 비교할 수 있는 값이 아니다. 두 모델을 비교할 때는 같은 지표, 같은 평가 코드로 다시 잰다.

## 6. 6.7장의 모델을 재기

### 6.1 같은 모델, 여러 숫자

[6.7장 §2.7](06-07-segmentation.md#27-실험-upsampling-방식과-skip)의 (가) 조건, 곧 nearest upsampling(업샘플링)에 skip을 둔 encoder-decoder(인코더-디코더)를 같은 설정으로 이 장의 예제 폴더에서 다시 학습하고 test에서 여러 지표로 잰다. 데이터(train 4,000장 데이터 seed 61, test 500장 seed 63), 모델, 300 step 학습이 6.7장과 같고, 모델 seed 5~9를 seed마다 새 프로세스로 돌렸다. 6.7장의 `shapes.py`·`backbone.py`·`seg_net.py`를 바이트 그대로 복사해 쓰고, [`measure.py`](../code/part06/06-08-segmentation-evaluation/README.md)가 6.7장 `segment.py`의 학습 반복문을 (가) 하나에 대해 같은 순서로 돌린다. 다섯 seed 모두 데이터 전체 누적 mIoU(물체 3)가 6.7장 표의 (가) 값과 끝자리까지 같았다(seed 5에서 0.8552). 환경은 Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0이다. 설정은 측정 전에 정했고, 이 측정은 가설을 세운 실험이 아니다.

test 500장의 물체 3 class mIoU를 세 방식으로 잰 값이다. 「누적」은 데이터 전체의 confusion matrix 하나로, 「이미지 평균」은 이미지마다 낸 mIoU의 평균으로 잰다(§2.3). 이미지 평균에서는 그 이미지의 정답과 예측에 모두 없는 class를 0/0이라 뺐다. 「경계 ignore」는 정답 semantic map에서 위·아래·왼쪽·오른쪽 이웃 가운데 값이 다른 픽셀이 있는 픽셀, 곧 경계 양쪽 한 줄씩을 ignore로 두고 누적으로 잰 값이다(§2.5). test 픽셀의 7.2%인 148,109픽셀이 빠진다.

| 모델 seed | 누적 | 이미지 평균 | 경계 ignore |
|---|---|---|---|
| 5 | 0.8552 | 0.7997 | 0.9160 |
| 6 | 0.8535 | 0.8070 | 0.9097 |
| 7 | 0.7177 | 0.6025 | 0.7903 |
| 8 | 0.8513 | 0.7998 | 0.9166 |
| 9 | 0.7450 | 0.6256 | 0.8246 |
| 평균 ± standard deviation | 0.8045 ± 0.0675 | 0.7269 ± 0.1034 | 0.8714 ± 0.0597 |

standard deviation은 seed 수 − 1로 나눈 값이다. 같은 예측에서 잰 다른 지표의 다섯 seed 평균은 다음과 같다.

| 지표 | 평균 ± standard deviation |
|---|---|
| mIoU(배경 포함 4 class, 누적) | 0.8500 ± 0.0513 |
| mIoU(배경 포함 4 class, 이미지 평균) | 0.7986 ± 0.0773 |
| Dice(물체 3 class, 누적) | 0.8903 ± 0.0423 |
| Dice(물체 3 class, 이미지 평균) | 0.7847 ± 0.0930 |
| pixel accuracy | 0.9783 ± 0.0070 |
| mean accuracy | 0.9015 ± 0.0379 |
| frequency weighted IU | 0.9594 ± 0.0122 |

**집계 방식.** 다섯 seed 모두 누적 mIoU가 이미지 평균보다 높았다. 차이는 물체 3 class에서 0.047~0.119, 배경을 넣은 4 class에서 0.029~0.083이었고, mIoU가 낮은 seed 7·9에서 가장 컸다. §2.3의 손 계산과 같은 구조다. 누적에서는 픽셀이 많은 물체가 결과를 정하고, 이미지 평균에서는 작은 물체를 놓친 이미지도 한 장의 무게를 받는다. 집계 방식은 seed의 순서도 바꿨다. 누적으로는 seed 5·6·8이 0.8552·0.8535·0.8513 순서였지만, 이미지 평균으로는 seed 6·8·5가 0.8070·0.7998·0.7997 순서였다. 이 측정에서는 차이가 0.01이 안 되는 세 seed의 1등이 집계 방식만 바꿔도 바뀌었다.

**pixel accuracy.** pixel accuracy는 다섯 seed에서 0.9694~0.9842로 폭이 0.015였다. 같은 seed들의 누적 mIoU(물체 3)는 0.7177~0.8552로 폭이 0.14였다. 픽셀의 85%가 배경이라, 물체 class에서 생긴 차이가 pixel accuracy에서는 작게 보인다(§2.4).

**Dice.** class마다 Dice는 IoU에서 $2\,\mathrm{IoU}/(1 + \mathrm{IoU})$로 정해지므로, 누적 Dice(물체 3)는 다섯 seed 모두 누적 mIoU보다 0.067~0.118 높았고 seed의 순서는 같았다. class 셋을 평균한 뒤에는 이 식이 정확히 맞지 않는다. 누적 mIoU 0.8552에 식을 걸면 0.9220이고, class별 Dice의 평균은 0.9219였다. 이 모델에서는 class별 IoU가 비슷해 차이가 0.0005 이하였다.

**경계 ignore.** 경계 양쪽 한 줄을 빼면 mIoU(물체 3)가 다섯 seed 모두 0.056~0.080 올랐다. class별로는 다섯 seed 평균이 정사각형 0.814 → 0.865, 원 0.785 → 0.855, 삼각형 0.815 → 0.894였다. 빼는 픽셀은 7.2%인데 mIoU가 이만큼 오르므로, 이 모델이 틀린 픽셀의 상당 부분이 정답 경계 근처에 있다. 경계를 평가에서 빼는 규칙인지 아닌지가 숫자를 이만큼 바꾼다. 합성 도형의 물체는 보이는 box의 $\sqrt{wh}$ 중앙값이 14픽셀이라([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)), 경계 한 줄이 넓이에서 차지하는 몫이 크다. test 물체 픽셀의 25%가 경계 한 줄에 있었다.

### 6.2 보고할 때 밝힐 것

[6.6장 §6.1](06-06-detection-evaluation.md#61-함께-밝힐-것)에서 detection 수치와 함께 밝힐 것을 정리했다. segmentation에서는 다음이 더해진다. 「이 모델에서」 칸은 §6.1의 다섯 seed 평균이다.

| 밝힐 것 | 예 | 이 모델에서 |
|---|---|---|
| 집계 방식 | 데이터 전체 누적, 이미지마다 평균 | mIoU(물체 3) 0.805, 0.727 |
| 평균에 넣은 class | 배경 포함, 물체만 | 누적 mIoU 0.850, 0.805 |
| ignore 픽셀 | 없음, 경계 한 줄 | 누적 mIoU(물체 3) 0.805, 0.871 |
| 빈 class·NaN 처리 | 평균에서 뺀다, 가장 나쁜 값으로 둔다 | 이미지 평균에서 뺐다 |
| 지표 | mIoU, Dice, pixel accuracy | 0.805, 0.890, 0.978 |
| split·불확실성 | test 500장, seed 수, 구간 | seed 5개, ± 0.068 |

예를 들어 「합성 도형 test 500장, 데이터 전체 누적 confusion matrix, 물체 3 class 평균(배경 제외), ignore 없음, 모델 seed 5개의 평균 mIoU 0.805 ± 0.068(seed 사이 standard deviation)」처럼 쓴다. test 이미지를 다시 뽑을 때의 흔들림은 [6.6장 §6.2](06-06-detection-evaluation.md#62-불확실성-이미지-bootstrap과-seed)처럼 이미지 단위 bootstrap(부트스트랩)으로 잴 수 있다. 공개 leaderboard의 수치를 읽는 문제는 12.1장에서 다룬다.

> **핵심** 같은 예측에서도 mIoU는 집계 방식, 평균에 넣은 class, ignore 처리에 따라 다른 숫자가 된다. 숫자 옆에 그 셋을 적는다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| box IoU와 mask IoU | box IoU는 경계 box의 넓이, mask IoU는 픽셀 집합으로 센다. box는 물체가 아닌 픽셀을 품어 모양을 보지 못한다 |
| 「IoU」가 가리키는 세 계산 | 예측 하나와 정답 하나의 IoU(matching에 쓴다), class의 모든 픽셀로 센 class IoU(mIoU의 재료), 쌍이 된 segment의 평균 IoU(SQ)는 다른 값이다 |
| 누적 mIoU와 이미지 평균 mIoU | 누적은 confusion matrix를 데이터 전체에서 쌓아 한 번 나누어 큰 물체에 끌린다. 이미지 평균은 이미지마다 나눈 뒤 평균해 작은 물체의 실패가 크게 보인다 |
| Dice와 IoU | 값 하나끼리는 $\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$로 바뀐다. 평균을 낸 뒤에는 순서가 바뀔 수 있다 |
| Dice와 Dice loss | 평가의 Dice는 0·1 mask로 센다. Dice loss는 확률로 바꿔 미분할 수 있게 만든 학습 목표다 |
| pixel accuracy와 mIoU | pixel accuracy는 TN까지 세어 배경이 많으면 높게 나온다. mIoU는 class마다 TN 없이 세어 평균한다 |
| PQ와 mask AP | mask AP는 score 순서와 IoU threshold 10개의 평균이고 겹치는 mask를 받는다. PQ는 score 없이 IoU 0.5 초과의 유일한 쌍으로 세고 겹치지 않는 segment만 받는다 |
| SQ와 RQ | SQ는 쌍이 된 segment의 평균 IoU, RQ는 segment를 센 F1이다. SQ는 쌍에 대해서만 재므로 RQ와 따로 움직이지 않는다 |
| void·ignore와 배경 | 배경은 평가하는 class다. void나 ignore 픽셀은 loss에서도 confusion matrix에서도 뺀다 |

## 정리

- mask IoU는 IoU를 픽셀 수로 센 것이다. box IoU와 달리 모양을 본다. 합성 도형의 삼각형은 경계 box를 꽉 채운 mask를 내도 mask IoU가 평균 0.543이었다. mask AP는 `cocoeval.py`의 `iouType="segm"`처럼 6.6장의 AP에서 IoU만 mask IoU로 바꾼 것이다.
- semantic segmentation의 class IoU는 confusion matrix에서 $\mathrm{TP}/(\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$이고, mIoU는 그 평균이다. FCN 논문은 pixel accuracy, mean accuracy, mean IU, frequency weighted IU를 보고한다. 모두 배경이라 답한 예측도 합성 도형에서 pixel accuracy 0.85를 받는다.
- mIoU는 데이터 전체를 누적하느냐 이미지마다 평균하느냐에 따라 숫자가 다르다. Cityscapes는 test set 전체에서 세고, Metrics Reloaded는 이미지마다 계산한 뒤 집계하라고 권한다. 6.7장 모델에서는 다섯 seed 모두 누적이 높았고(평균 0.805 대 0.727), 차이가 작은 seed 셋의 순서가 집계 방식에 따라 바뀌었다.
- Dice는 픽셀의 F1이고 $\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$다. 여러 이미지를 평균하면 두 지표가 순서를 다르게 매길 수 있다. 빈 mask는 0/0이고, 작은 구조에서는 overlap 지표가 거칠어 boundary 지표를 함께 본다.
- PQ는 같은 class 안에서 IoU 0.5 초과인 segment 쌍만 TP로 센다. segment가 겹치지 않아 이 matching은 유일하다. PQ = SQ × RQ이고, 물체를 합치거나 쪼개는 오류는 mIoU를 바꾸지 않지만 PQ를 내린다.
- 검출 평가와 같은 점은 IoU와 class 평균이고, 다른 점은 matching과 score다. 수치를 보고할 때는 집계 방식, 평균에 넣은 class, ignore와 빈 class의 처리를 밝힌다.

## 확인 문제

1. 한 예측의 mask IoU가 0.5다. Dice는 얼마인가? 같은 예측의 Dice가 0.8이라면 IoU는 얼마인가?
2. 픽셀의 95%가 배경이고 물체 class가 하나인 데이터에서, 모든 픽셀을 배경이라 답하는 모델의 pixel accuracy와 mIoU(배경 포함 2 class)는 얼마인가?
3. panoptic 예측의 한 class에서 TP가 둘(IoU 0.8, 0.6), FP가 하나, FN이 하나다. SQ, RQ, PQ를 구하라.
4. PQ의 matching 조건이 IoU 「0.5 이상」이 아니라 「0.5 초과」인 까닭은?
5. 같은 instance segmentation 모델의 mask AP와 PQ가 다른 값을 내는 까닭을 둘 들어라.

<details>
<summary>답</summary>

1. $\mathrm{Dice} = 2 \times 0.5/(1 + 0.5) = 1/1.5 \approx 0.667$이다. 거꾸로 $\mathrm{IoU} = \mathrm{Dice}/(2 - \mathrm{Dice}) = 0.8/1.2 \approx 0.667$이다. 값 하나끼리는 이렇게 바뀌지만, 여러 이미지의 평균끼리는 이 식으로 바꿀 수 없다(§3.2).
2. pixel accuracy는 맞힌 배경 픽셀의 비율 0.95다. 배경 IoU는 TP가 배경 픽셀 전체, FP가 물체 픽셀 전체(물체를 배경으로 예측), FN이 0이라 $0.95/(0.95 + 0.05) = 0.95$다. 물체 class의 IoU는 TP가 0이라 0이다. mIoU는 $(0.95 + 0)/2 = 0.475$다. 아무것도 찾지 못했는데 pixel accuracy는 0.95다(§2.4).
3. SQ는 쌍의 평균 IoU $(0.8 + 0.6)/2 = 0.7$이다. RQ는 $2/(2 + 0.5 + 0.5) = 2/3 \approx 0.667$이다. PQ는 $0.7 \times 2/3 \approx 0.467$이고, §4.3의 첫 식으로 직접 세어도 $1.4/(2 + 0.5 + 0.5) = 1.4/3 \approx 0.467$이다.
4. 겹치지 않는 두 예측 segment가 한 정답과 이루는 IoU의 합은 1 이하다. 그래서 0.5를 「넘는」 쌍은 정답마다 하나뿐이지만, 정확히 0.5인 쌍은 둘이 나올 수 있다. 정답 4픽셀을 두 예측이 2픽셀씩 나눠 덮으면 둘 다 IoU 0.5다(§4.2). 조건이 「이상」이면 정답 하나에 후보가 둘이 되어 matching이 유일하지 않고, 고르는 규칙이 다시 필요해진다.
5. 첫째, mask AP는 예측의 score 순서를 재고 PQ는 score를 쓰지 않는다. score가 나쁘게 매겨진 모델은 mask AP가 낮아도 PQ는 그대로일 수 있다. 둘째, mask AP는 IoU threshold 0.5~0.95의 10개를 평균해 위치가 정확할수록 더 받고, PQ는 0.5 초과의 쌍만 정한 뒤 IoU 자체를 SQ로 평균한다. 이 밖에 mask AP는 겹치는 mask를 그대로 받지만 PQ를 재려면 겹침을 먼저 풀어야 하고, PQ는 stuff class도 함께 센다(§5).

</details>

## 더 읽을거리

- [@Kirillov2019] panoptic segmentation과 PQ. 정의와 유일성 정리·증명(§4.1), PQ = SQ × RQ와 void·group label(§4.2), 다른 지표와의 비교(§4.3, §7)가 있다
- [@Long2015] FCN. §5의 Metrics 단락에 pixel accuracy, mean accuracy, mean IU, frequency weighted IU의 식이 있다
- [@Cordts2016] Cityscapes. §3.1에 test set 전체로 센 IoU와 instance 크기로 가중한 iIoU가 있다
- [@MaierHein2024] Metrics Reloaded. 이미지마다 계산한 뒤 집계하라는 권고는 본문에, DSC와 IoU의 관계, NaN 처리, boundary 지표의 정의는 부록에 있다
- [@COCO2026] `cocoeval.py`의 `Params`와 `computeIoU`, `mask.py`의 IoU 설명은 mask AP가 box AP와 어디서 갈리는지 보여 준다
- [@Cityscapes2026] Cityscapes의 `evalPixelLevelSemanticLabeling.py`는 confusion matrix를 데이터 전체에 쌓고 NaN class를 빼고 평균하는 평가 코드다
