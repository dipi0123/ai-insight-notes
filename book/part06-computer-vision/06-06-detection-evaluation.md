# 6.6 detection 평가: 예측-정답 matching과 AP·mAP

> **수준** L3 · **선수** [3.8 threshold와 곡선: PR·ROC·AUC](../part03-ml-basics/03-08-thresholds-curves.md), [6.5 object detection I: box·IoU·anchor·NMS](06-05-detection-classic.md) · **이 장의 질문** 검출 결과가 "맞았다"는 기준은 무엇인가? IoU 0.5는 어디서 왔나? AP·mAP·AP50은 어떻게 계산되며, 문턱을 정해 낸 F1과 왜 직접 비교하면 안 되나?

## 한눈에

- object detection(객체 검출)의 예측은 class(클래스)가 같고 intersection over union(IoU)이 threshold(임곗값) 이상인 정답이 있어도, 그런 정답을 score가 더 높은 다른 예측이 모두 이미 차지했으면 틀린 것이다. COCO 평가 코드는 (이미지, class)마다 예측을 score가 높은 것부터 보며, 아직 matching되지 않은 정답 가운데 IoU가 가장 큰 정답과 맞춘다. 맞춘 예측이 true positive(TP, 참 양성), 맞추지 못한 예측이 false positive(FP, 거짓 양성), 끝까지 남은 정답이 false negative(FN, 거짓 음성)이고, true negative(TN, 참 음성)는 없다.
- IoU 0.5는 PASCAL VOC 지표가 쓴 값이다. COCO 평가 코드는 0.5부터 0.95까지 0.05 간격의 threshold 10개마다 matching을 따로 하고 그 결과를 평균한다. IoU는 크기에 무관한 비율이라 같은 픽셀 오차가 작은 물체에서 더 크게 깎인다. 한 변 10픽셀 정사각형을 오른쪽과 아래로 2픽셀씩 옮기면(이동 (2, 2)) IoU가 0.471로 0.5 아래다.
- detection의 average precision(AP, 평균 정밀도)은 class마다 모든 이미지의 예측을 score 순으로 누적해 precision(정밀도)과 recall(재현율)을 만든다. recall의 분모가 정답 수라 놓친 물체가 있으면 recall이 1에 닿지 않는다. COCO는 precision을 그 점과 그 뒤 점들의 precision 최댓값인 interpolated precision(보간 정밀도)으로 바꾼 뒤 recall 0, 0.01, …, 1의 101곳에서 읽어 평균한다. 같은 TP·FP 목록에서도 3.8장의 식은 0.548, VOC all-point는 0.562, VOC2007 11점은 0.602, COCO 101점은 0.566이었다.
- mean average precision(mAP)은 class별 AP의 평균이다. COCO는 이것을 IoU threshold 10개에 걸쳐 다시 평균한 값을 「AP」라 부른다. 6.5장의 detector(검출기)를 같은 설정으로 다시 학습해 test에서 재면 모델 seed(시드) 5~9의 평균이 AP50 0.893, AP75 0.542, AP@[.5:.95] 0.512였다.
- AP는 모든 score threshold에 걸친 순서의 품질이고, F1 score(F1 점수)는 threshold 하나에서 잰 값이다. 같은 예측의 AP50과 score 0.5의 F1은 다른 질문에 답한다. 수치를 보고할 때는 IoU threshold, interpolation(보간) 방식, 평균의 종류, maxDets, 크기 범위, split을 밝힌다. 이 detector의 오류를 종류별로 나누면 score 0.5 이상에서는 놓친 물체가 틀린 예측보다 훨씬 많았고, 틀린 예측 가운데서는 위치 오류가 가장 많았다.

## 1. 예측과 정답 맞추기

### 1.1 classification과 무엇이 다른가

classification(분류)에서는 예제 하나에 예측 하나와 정답 하나가 있다. 둘을 나란히 놓으면 [3.7장 §2.1](../part03-ml-basics/03-07-precision-recall-f1.md#21-두-비율의-정의)의 TP·FP·FN을 바로 센다. detection은 다르다. 이미지 한 장에서 detector가 내는 것은 bounding box(경계 상자)·class·confidence score(신뢰도 점수)의 목록이고, 그 길이는 정답 목록의 길이와 다르다([6.5장 §1.1](06-05-detection-classic.md#11-고정-크기-출력에서-길이가-다른-목록으로)). 예측 다섯 개와 정답 세 개가 있으면, 어느 예측이 어느 정답을 맞혔는지부터 정해야 TP를 셀 수 있다. 이 대응을 정하는 절차를 matching이라 한다.

matching이 지켜야 할 조건은 세 가지다. 예측과 정답의 class가 같아야 한다. 두 box의 IoU가 threshold 이상이어야 한다. 정답 하나는 예측 하나에만 맞춰진다. 셋째 조건이 detection 평가의 핵심이다. 한 물체에 box를 둘 낸 detector는 그 물체를 두 번 찾은 것이 아니라 한 번 찾고 한 번 틀린 것으로 친다. [6.5장 §5](06-05-detection-classic.md#5-nms)의 non-maximum suppression(NMS, 비최대 억제)이 지우려는 중복 예측이 평가에서는 FP로 벌을 받는다.

### 1.2 COCO 평가 코드의 규칙

COCO의 공식 평가 코드 `cocoeval.py`는 matching을 (이미지, class) 쌍마다 따로 한다 [@COCO2026]. 다른 이미지의 정답이나 다른 class의 정답은 그 matching에 들어오지 않는다. 한 쌍 안에서 예측은 score가 높은 것부터 안정 정렬한다 [@COCO2026]. score 순으로 상위 `maxDet`개(기본 100개)만 남기므로, 이 제한은 이미지 하나·class 하나 단위로 걸린다 [@COCO2026].

그다음 예측을 score 순으로 하나씩 보며 정답을 고른다. 이미 matching된 정답은 건너뛰고, IoU가 지금까지의 최고값 이상인 정답으로 후보를 바꾼다 [@COCO2026]. ignore 정답과 crowd 정답(§1.4)이 없으면, 결과적으로 예측은 아직 matching되지 않은 정답 가운데 IoU가 가장 큰 정답과 맞춰진다. 후보가 되는 하한은 $\min(t, 1 - 10^{-10})$이고 IoU가 이보다 작은 정답은 건너뛴다 [@COCO2026]. 곧 IoU가 threshold $t$와 같으면 맞춰질 수 있다. IoU가 같은 정답이 둘이면 뒤에 오는 정답이 고른 정답이 된다. 이 과정은 IoU threshold마다 새로 한다. 평가 결과에는 threshold마다 예측별로 맞춘 정답 id와 정답별로 맞춘 예측 id가 따로 저장되고, 맞춘 것이 없으면 0이 적힌다 [@COCO2026].

matching이 끝나면 세는 법은 간단하다. 정답과 맞춰진 예측이 TP이고, 맞춰지지 않은 예측이 FP다 [@COCO2026]. recall의 분모는 정답 수다 [@COCO2026]. 끝까지 맞춰지지 않은 정답, 곧 FN은 이 분모에만 들어간다. TN은 없다. 물체 단위로 평가할 때 TN이 정의되지 않는다는 것은 [3.7장 §4.5](../part03-ml-basics/03-07-precision-recall-f1.md#45-f1이-보지-않는-칸)에서 보았다.

ImageNet 대회(ILSVRC)의 detection 평가도 같은 greedy 절차를 쓴다. 예측을 score 내림차순으로 보며, 아직 matching되지 않은 정답 가운데 IoU가 threshold 이상인 것들 중 IoU가 가장 큰 정답과 맞춰 TP로 하고, 그런 정답이 없으면 FP로 한다 [@Russakovsky2015]. ILSVRC 논문은 이 기준이 PASCAL VOC에서 왔으며 물체를 놓치는 것, 한 물체를 중복 검출하는 것, 잘못된 검출을 벌하도록 짜였다고 쓴다 [@Russakovsky2015].

### 1.3 손 계산

정답 둘과 예측 넷을 맞춰 본다. 모두 같은 class이고, box는 `(x1, y1, x2, y2)`다.

| 이름 | box | score |
|---|---|---|
| 정답 A | (0, 0, 10, 10) | — |
| 정답 B | (12, 0, 22, 10) | — |
| 예측 1 | (1, 0, 11, 10) | 0.9 |
| 예측 2 | (0, 1, 10, 11) | 0.8 |
| 예측 3 | (15, 0, 25, 10) | 0.7 |
| 예측 4 | (30, 30, 40, 40) | 0.6 |

예측 1과 A는 9×10 = 90만큼 겹치고 합집합은 100 + 100 − 90 = 110이라 IoU가 $90/110 = 0.818$이다. 예측 2와 A도 같은 값이다. 예측 3과 B는 7×10 = 70이 겹쳐 IoU가 $70/130 = 0.538$이다. 예측 4는 어느 정답과도 겹치지 않는다.

threshold 0.5에서는 예측 1이 A를 차지해 TP다. 예측 2는 A와의 IoU가 0.818로 충분하지만 A가 이미 matching됐고 B와는 겹치지 않아 FP다. 예측 3은 B와 맞아 TP, 예측 4는 FP다. 남은 정답이 없어 FN은 0이다. threshold 0.75에서는 예측 3의 IoU 0.538이 모자라 FP가 되고 B가 FN으로 남는다.

![matching 손 계산](../figures/06-06-matching.svg)

그림: 정답(점선) A·B와 예측(실선) 넷. 아래 표는 예측마다 최대 IoU와 threshold 0.5·0.75의 판정이다. 예측 2는 IoU가 충분해도 A를 예측 1이 먼저 차지해 FP다.

같은 절차를 코드로 따라간다. `box_iou`는 [6.5장 §2.3](06-05-detection-classic.md#23-모든-쌍을-한-번에)의 모든 쌍 IoU와 같은 계산이다.

```python
import torch

def box_iou(a, b):                                       # a (N, 4), b (M, 4) xyxy → (N, M)
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

gt = torch.tensor([[0.0, 0, 10, 10], [12, 0, 22, 10]])                       # 정답 A, B
pred = torch.tensor([[1.0, 0, 11, 10], [0, 1, 10, 11], [15, 0, 25, 10], [30, 30, 40, 40]])
score = torch.tensor([0.9, 0.8, 0.7, 0.6])
iou = box_iou(pred, gt)
print([[round(v, 4) for v in r] for r in iou.tolist()])
for t in (0.5, 0.75):
    used, out = torch.zeros(len(gt), dtype=torch.bool), []
    for i in score.argsort(descending=True, stable=True).tolist():   # score가 높은 예측부터
        cand = iou[i].masked_fill(used, -1.0)                          # 이미 matching된 정답은 뺀다
        j = int(cand.argmax())
        used[j] |= bool(cand[j] >= t)
        out.append("TP" if cand[j] >= t else "FP")
    print(f"IoU threshold {t}: {out}, FN {int((~used).sum())}")
```

```text
[[0.8182, 0.0], [0.8182, 0.0], [0.0, 0.5385], [0.0, 0.0]]
IoU threshold 0.5: ['TP', 'FP', 'TP', 'FP'], FN 0
IoU threshold 0.75: ['TP', 'FP', 'FP', 'FP'], FN 1
```

`used`가 정답별로 matching 여부를 기억한다. 이미 matching된 정답의 IoU를 −1로 덮어 후보에서 빼는 줄이 「정답 하나에 예측 하나」 조건이다. 예제 폴더의 `match.py`는 같은 규칙을 IoU threshold 10개에 한 번에 걸고, `cocoeval.py`의 이중 반복문을 줄 그대로 옮긴 느린 구현과 무작위 200개 사례에서 TP·FP가 모두 같은지 확인한다. 이 블록의 `argmax`는 IoU가 같은 정답이 둘이면 앞 정답을 골라, 뒤 정답을 고르는 `cocoeval.py`와 다르다. 이 예에는 IoU가 threshold 이상인 동점이 없어 결과가 같고, `match.py`는 정답 순서를 뒤집어 `argmax`를 써서 뒤 정답을 고른다.

### 1.4 VOC의 matching 규칙

PASCAL VOC는 2005년부터 해마다 열린 detection benchmark(벤치마크)로, 표준 이미지와 label(라벨)을 담은 dataset(데이터셋)과 표준 평가 절차를 함께 내놓았다 [@Everingham2010]. VOC 2007의 평가를 Hoiem 등은 이렇게 요약한다. overlap 50% 조건을 갖춘 box 가운데 confidence가 가장 높은 하나만 맞은 것이고 나머지는 모두 틀린 것이며, 성능은 PR curve(정밀도-재현율 곡선)와 AP로 요약한다 [@Hoiem2012]. 여기서 overlap은 IoU다.

세부 규칙은 COCO와 조금 다르다. Detectron의 `voc_eval.py`는 스스로를 VOC devkit의 AP 평가 코드를 Python으로 옮긴 것이라 밝힌다 [@Girshick2018]. 이 구현은 class 하나에 대해 모든 이미지의 검출을 confidence 순으로 정렬한 뒤 하나씩 판정한다 [@Girshick2018]. 검출 하나를 그 이미지의 같은 class 정답 전체, 이미 검출된 정답까지 포함해 비교하고 overlap이 가장 큰 정답 하나를 고른다 [@Girshick2018]. 그 overlap이 threshold보다 크고 정답이 아직 검출되지 않았으면 TP, 이미 검출됐으면 FP(중복)이고, overlap이 threshold 이하면 FP다 [@Girshick2018].

두 규칙이 갈리는 곳은 「가장 많이 겹친 정답이 이미 차지된 경우」다. COCO는 그 정답을 빼고 다음으로 많이 겹친 정답을 찾고, VOC의 Detectron 구현은 거기서 FP로 끝낸다. 같은 class 정답 A·B가 3픽셀 차이로 나란히 있을 때 두 규칙을 비교한다.

```python
import torch

def box_iou(a, b):
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

gt = torch.tensor([[0.0, 0, 10, 10], [3, 0, 13, 10]])        # 같은 class 정답 A, B
pred = torch.tensor([[0.0, 0, 10, 10], [1, 0, 11, 10]])      # score 0.9, 0.8 순서
iou = box_iou(pred, gt)
print([[round(v, 4) for v in r] for r in iou.tolist()])
for rule in ("COCO", "VOC"):
    used, out = torch.zeros(len(gt), dtype=torch.bool), []
    for row in iou:
        cand = row.masked_fill(used, -1.0) if rule == "COCO" else row   # VOC는 정답 전체에서 고른다
        j = int(cand.argmax())
        ok = bool(cand[j] >= 0.5) if rule == "COCO" else bool(cand[j] > 0.5 and not used[j])
        used[j] |= ok
        out.append("TP" if ok else "FP")
    print(rule, out)
```

```text
[[1.0, 0.5385], [0.8182, 0.6667]]
COCO ['TP', 'TP']
VOC ['TP', 'FP']
```

두 번째 예측은 A와 0.818, B와 0.667만큼 겹친다. COCO 규칙은 A가 차지된 것을 보고 B와 맞춰 TP로 친다. VOC 규칙은 가장 많이 겹친 A가 이미 검출됐으므로 FP로 친다. 같은 class 물체가 촘촘히 붙어 있을수록 두 규칙이 갈릴 기회가 많다. §4.4에서 6.5장 detector의 예측으로 재면 다섯 seed 모두 두 규칙의 판정이 갈린 예측이 없었다.

> **표준과 관례** matching 규칙은 dataset의 평가 코드가 정한다. COCO 규칙은 `cocoeval.py`에 있고 IoU ≥ threshold다 [@COCO2026]. 아래 VOC 규칙의 출처는 공식 devkit이 아니라 Detectron 구현이다. 이 구현의 조건은 overlap이 threshold보다 「큰」 것이다 [@Girshick2018]. 이 구현에서 difficult로 표시된 정답과 맞은 검출은 TP도 FP도 아니고, recall의 분모는 difficult가 아닌 정답 수다 [@Girshick2018]. COCO는 한 이미지에서 같은 category를 10~15개 segment한 뒤 남은 물체들을 crowd 영역 하나로 표시하며, 평가에서 crowd 영역은 무시된다 [@Lin2014]. 평가 코드에서는 crowd 정답에 ignore 표시가 붙고 [@COCO2026], ignore 정답과 맞은 예측은 TP로도 FP로도 세지 않는다 [@COCO2026]. matching에서는 ignore 정답을 뒤로 정렬해, IoU가 threshold 이상이고 아직 matching되지 않은 일반 정답이 있으면 ignore 정답의 IoU가 더 커도 일반 정답과 맞춘다 [@COCO2026]. crowd 정답은 이미 matching됐어도 다른 예측과 다시 맞춰질 수 있다 [@COCO2026]. 이 장의 합성 도형에는 difficult도 crowd도 없다.

> **핵심** detection의 TP는 「같은 class, IoU ≥ threshold, 아직 matching되지 않은 정답」의 세 조건을 score 순으로 판정한 결과다. 한 물체를 두 번 맞힌 예측은 FP이고, TN은 없다.

## 2. IoU 0.5는 어디서 왔나

### 2.1 VOC가 쓴 값

PASCAL VOC 지표는 IoU threshold 0.5를 쓴다 [@Russakovsky2015]. Detectron의 VOC 평가도 overlap threshold의 기본값이 0.5다 [@Girshick2018]. COCO 논문은 자기 segmentation(분할) 분석에서 맞은 검출의 기준으로 box IoU 0.5 이상을 「표준 요구 조건」이라 부르며 쓴다 [@Lin2014]. 0.5는 수학에서 나온 값이 아니라 VOC 평가가 정한 관례다. VOC 저자들은 정답 box가 부정확한 것, 특히 팔다리를 벌린 사람처럼 볼록하지 않은 물체의 box가 어느 정도 주관적인 것을 감안해 이 값을 일부러 낮게 잡았다고 밝혔다 [@Everingham2010].

0.5가 어느 정도의 어긋남인지 감을 잡아 둔다. 같은 크기의 정사각형 두 개가 한 축으로만 어긋나면, 한 변의 길이를 $a$, 어긋난 거리를 $s$라 할 때 IoU는 $(a - s)/(a + s)$다. 이 값이 0.5가 되는 것은 $s = a/3$일 때다. 한 변 30픽셀 물체라면 옆으로 10픽셀까지 밀려도 맞은 것으로 친다.

### 2.2 같은 픽셀 오차, 다른 IoU

IoU는 넓이의 비율이라 두 box를 같은 배율로 키워도 값이 그대로다([6.5장 §2.2](06-05-detection-classic.md#22-iou의-성질)). 거꾸로 말하면 같은 픽셀 오차가 작은 물체에서 더 큰 비율이 된다. 한 변 10·20·40픽셀 정사각형을 오른쪽과 아래로 1·2·3픽셀씩 옮겨 IoU를 잰다.

```python
import torch

def box_iou(a, b):
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

for a in (10, 20, 40):                                   # 정사각형 한 변(픽셀)
    box = torch.tensor([[0.0, 0, a, a]])
    row = [box_iou(box, box + d)[0, 0].item() for d in (1, 2, 3)]   # 네 좌표에 d를 더하면 (d, d) 이동한 box
    thr = min(0.5, a * a / ((a + 10) * (a + 10)))        # ILSVRC의 작은 물체 threshold
    print(f"한 변 {a}: (1, 1)·(2, 2)·(3, 3) 이동의 IoU {[round(v, 4) for v in row]}, ILSVRC threshold {thr:.4f}")
```

```text
한 변 10: (1, 1)·(2, 2)·(3, 3) 이동의 IoU [0.6807, 0.4706, 0.3245], ILSVRC threshold 0.2500
한 변 20: (1, 1)·(2, 2)·(3, 3) 이동의 IoU [0.8223, 0.6807, 0.5656], ILSVRC threshold 0.4444
한 변 40: (1, 1)·(2, 2)·(3, 3) 이동의 IoU [0.9059, 0.8223, 0.7477], ILSVRC threshold 0.5000
```

(2, 2) 이동은 한 변 10픽셀 물체에서 IoU 0.471로 0.5에 못 미치지만, 40픽셀 물체에서는 0.822다. 한 변 20픽셀 물체를 (2, 2) 이동한 IoU와 10픽셀 물체를 (1, 1) 이동한 IoU가 0.6807로 같은 것도 크기 무관성 그대로다. 크기와 오차를 함께 두 배로 늘린 셈이기 때문이다.

ILSVRC 논문은 이 문제를 직접 다룬다. 작은 물체에서는 몇 픽셀의 어긋남도 0.5 기준에서는 틀린 것이 된다 [@Russakovsky2015]. 10×10 물체를 완전히 품는 20×20 검출은 각 방향으로 약 5픽셀, 곧 사람이 labeling(라벨링)할 때의 평균 오차 정도 어긋났을 뿐인데 IoU가 100/400 = 0.25다 [@Russakovsky2015]. PASCAL VOC는 아주 작은 물체를 difficult로 표시해 평가에서 빼는 방식을 썼다 [@Russakovsky2015]. ILSVRC는 대신 작은 물체의 threshold를 낮췄다 [@Russakovsky2015].

$$\mathrm{thr}(B) = \min\left(0.5,\ \frac{wh}{(w + 10)(h + 10)}\right)$$

$B$는 정답 box, $w$와 $h$는 그 너비와 높이(픽셀)다. 둘째 항은 정답 box와, 그것을 사방으로 5픽셀씩 넓힌 box의 IoU다. 이 식으로 사람이 그린 box가 물체 주변으로 평균 5픽셀까지 벗어나도 되게 했고, 바뀌는 것은 약 25×25픽셀보다 작은 물체뿐이며 detection validation set(검증 세트) 물체의 5.5%에 해당했다 [@Russakovsky2015]. 위 코드의 마지막 값이 이 threshold다. 한 변 10픽셀이면 0.25, 40픽셀이면 0.5 그대로다.

### 2.3 COCO: threshold 열 개의 평균

COCO 평가 코드의 기본 IoU threshold는 0.5부터 0.95까지 0.05 간격의 10개다 [@COCO2026]. §1.2에서 보았듯이 matching은 threshold마다 새로 하고, AP도 threshold마다 따로 구한 뒤 평균한다(§4). 0.5 하나만 보면 위치가 대강 맞은 예측과 정확히 맞은 예측이 같은 점수를 받는다. threshold를 0.95까지 올려 가며 평균하면 위치가 정확할수록 더 많은 threshold에서 TP가 되어 점수가 오른다.

COCO 논문(arXiv v3)은 이 평균을 본문에서 정의하지 않고, evaluation metric(평가 지표)의 자세한 설명은 평가 서버가 완성되면 더하겠다고 적었다 [@Lin2014]. 정의는 평가 코드에 있다. threshold 값은 `np.arange`가 아닌 `np.linspace`로 만드는데, 코드 주석은 arange가 값을 조금 키우는 문제가 있다고 적는다 [@COCO2026]. 이 장의 코드도 같은 float 값을 쓰려고 `np.linspace`로 만든다. `cocoeval.py`는 recall threshold 101개도 `np.linspace`로 만들고 [@COCO2026], §3.3에서는 그 마지막 자리가 AP를 바꾸는 예를 본다.

### 2.4 측정: 좌표를 흔들면 AP가 얼마나 떨어지나

위치 오차가 AP에 주는 효과를 detector 없이 잰다. [6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)의 합성 도형 test 500장(정답 1,828개)에서 정답 box를 그대로 예측으로 낸다. 네 좌표마다 따로 정수 $\{-d, \dots, d\}$ 가운데 하나를 고르게 뽑아 더하고(너비·높이는 1 이상으로 둔다), score는 0과 1 사이에서 고르게 뽑는다. class는 정답 그대로다. 표의 값은 이 jitter(좌표에 더한 무작위 오차)를 seed 5~9로 뽑아 잰 평균 ± standard deviation(표준편차)이다. 설정은 측정 전에 정했다.

| jitter $d$ | AP50 | AP75 | AP@[.5:.95] | IoU ≥ 0.75인 비율 |
|---|---|---|---|---|
| 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 1 | 0.9942 ± 0.0045 | 0.6371 ± 0.0159 | 0.5865 ± 0.0051 | 0.7892 |
| 2 | 0.8487 ± 0.0114 | 0.1690 ± 0.0045 | 0.3289 ± 0.0049 | 0.3957 |
| 3 | 0.5972 ± 0.0099 | 0.0317 ± 0.0036 | 0.1735 ± 0.0021 | 0.1584 |

마지막 칸은 흔든 예측이 자기 정답과 IoU 0.75 이상인 비율이다. ±1픽셀 jitter에서 AP50은 0.994로 거의 그대로지만 AP75는 0.637, AP@[.5:.95]는 0.587로 떨어진다. ±2픽셀이면 AP75가 0.169다. score가 무작위라 TP와 FP가 순서 전체에 고르게 섞인다. 그래서 IoU 0.75에서 recall은 마지막 칸의 비율에서 멈추고 precision도 recall 전 구간에서 그 비율 근처에 머물러, AP75는 대략 그 비율의 제곱이다(±1픽셀에서 $0.789^2 = 0.623$). 합성 도형의 정답은 넓이의 제곱근 $\sqrt{wh}$가 10·50·90% 분위에서 7.5·14.0·21.5픽셀이라, 몇 픽셀의 오차가 IoU를 크게 바꾼다.

크기별로 나누면 §2.2의 셈이 그대로 보인다. ±1픽셀 jitter에서 IoU 0.75 이상인 비율은 $\sqrt{wh}$가 10픽셀 미만인 정답(432개)에서 0.347, 10~16픽셀(641개)에서 0.839, 16픽셀 이상(755개)에서 1.000이었다. ±2픽셀에서는 0.062·0.253·0.708이었다. 같은 오차를 넣어도 작은 물체의 예측이 먼저 높은 threshold에서 떨어져 나간다.

IoU는 두 box에 대칭이다. 그래서 예측이 틀린 경우와 평가 label의 box가 틀린 경우는 matching에서 같은 효과를 낸다. 같은 jitter를 정답 쪽에 걸고 예측을 원래 box로 두어 재면, $d$ = 1·2에서 AP가 예측을 흔든 경우와 같았고 $d$ = 3에서 최대 0.00015 달랐다. 흔든 box와 이웃 물체의 IoU는 어느 쪽을 흔드느냐에 따라 달라질 수 있어 작은 차이가 생긴다. label의 오류가 평가에 주는 다른 효과는 [6.9장](06-09-labels.md#4-평가-label의-오류)에서 다룬다.

> **표준과 관례** box 넓이를 셀 때 +1을 하느냐도 구현마다 다르다. Detectron의 VOC 구현은 정수 픽셀 좌표에서 교집합과 넓이를 셀 때 너비·높이에 +1을 더한다($x_2 - x_1 + 1$) [@Girshick2018]. COCO API는 box 좌표를 0부터 세고 [0 0 1 1]이 첫 픽셀 하나를 덮는 연속 좌표를 쓰며 [@COCO2026], box IoU를 셀 때 +1을 하지 않는다 [@COCO2026]. 이 책은 6.5장부터 COCO와 같이 $(x_2 - x_1)(y_2 - y_1)$로 센다. 한 변 10픽셀 box에서 +1은 넓이를 100에서 121로 21% 바꾸므로, 작은 물체의 IoU가 구현마다 달라질 수 있다.

> **핵심** IoU 0.5는 VOC 평가가 정한 관례다. IoU는 크기에 무관한 비율이라 같은 픽셀 오차가 작은 물체의 IoU를 더 깎는다. COCO는 threshold 0.5~0.95 열 개를 평균해 위치가 얼마나 정확한지까지 점수에 넣는다.

## 3. detection의 AP

### 3.1 3.8장의 AP와 같은 것과 다른 것

matching이 끝나면 예측마다 TP인지 FP인지가 정해진다. 그다음은 [3.8장 §2.3](../part03-ml-basics/03-08-thresholds-curves.md#23-정렬-한-번과-누적합)과 같다. score 순으로 늘어놓고 누적 TP·FP로 threshold를 모두 훑은 precision과 recall을 만든다. COCO 평가 코드도 TP·FP를 누적합해 예측 순서대로 precision·recall 열을 만든다 [@COCO2026]. 달라지는 것은 넷이다.

1. **한 class의 모든 이미지를 모은다.** matching은 이미지마다 했지만 AP는 class마다 모든 이미지의 예측을 한데 모아 score 순으로 다시 정렬해 구한다 [@COCO2026]. 이미지 하나가 아니라 test set(테스트 세트) 전체의 순서를 잰다.
2. **recall의 분모가 정답 수다.** classification에서는 positive 예제가 모두 점수를 받으므로 threshold를 끝까지 내리면 recall이 1이 된다. detection에서는 어떤 예측과도 맞지 않은 정답이 분모에만 들어가므로 [@COCO2026], 놓친 물체가 하나라도 있으면 PR curve가 recall 1에 닿지 않는다.
3. **precision을 포락선으로 바꾼다.** COCO 코드는 precision 열을 뒤에서 앞으로 훑으며 각 점의 precision을 그 점 이후 precision의 최댓값으로 바꾼다 [@COCO2026]. 이 값을 interpolated precision이라 한다.
4. **정해진 recall에서 읽는다.** 기본 recall threshold는 0부터 1까지 0.01 간격의 101개다 [@COCO2026]. recall threshold마다 recall이 그 값 이상이 되는 첫 점을 찾아 그 점의 interpolated precision을 적고 [@COCO2026], 최대 recall보다 큰 recall threshold의 precision은 0으로 남긴다 [@COCO2026].

식으로 쓴다. 예측을 score 순으로 $k = 1, 2, \dots, N$이라 하고, 위에서 $k$번째까지의 TP 수를 $\mathrm{TP}_k$, 정답 수를 $G$라 한다.

$$P_k = \frac{\mathrm{TP}_k}{k}, \qquad R_k = \frac{\mathrm{TP}_k}{G}, \qquad \tilde{P}_k = \max_{j \ge k} P_j$$

$P_k$와 $R_k$는 위에서 $k$개를 남겼을 때의 precision과 recall, $\tilde{P}_k$는 interpolated precision이다. COCO의 AP는 recall threshold $r$ 101개에서 읽은 값의 평균이다.

$$\mathrm{AP}_{\mathrm{COCO}} = \frac{1}{101} \sum_{r \in \{0, 0.01, \dots, 1\}} \tilde{P}(r)$$

$\tilde{P}(r)$은 $R_k \ge r$인 가장 작은 $k$의 $\tilde{P}_k$이고, 그런 $k$가 없으면 0이다.

### 3.2 손 계산

정답 5개가 있는 class 하나에서 예측 8개가 score 순으로 TP, FP, TP, FP, FP, TP, TP, FP로 판정되었다고 하자. 위에서부터 한 줄씩 센다.

| $k$ | score | 판정 | $\mathrm{TP}_k$ | $P_k$ | $R_k$ | $\tilde{P}_k$ |
|---|---|---|---|---|---|---|
| 1 | 0.95 | TP | 1 | 1.000 | 0.2 | 1.000 |
| 2 | 0.90 | FP | 1 | 0.500 | 0.2 | 0.667 |
| 3 | 0.85 | TP | 2 | 0.667 | 0.4 | 0.667 |
| 4 | 0.80 | FP | 2 | 0.500 | 0.4 | 0.571 |
| 5 | 0.70 | FP | 2 | 0.400 | 0.4 | 0.571 |
| 6 | 0.60 | TP | 3 | 0.500 | 0.6 | 0.571 |
| 7 | 0.55 | TP | 4 | 0.571 | 0.8 | 0.571 |
| 8 | 0.40 | FP | 4 | 0.500 | 0.8 | 0.500 |

정답 5개 가운데 하나는 어떤 예측과도 맞지 않아 recall이 0.8에서 멈춘다. $\tilde{P}_k$는 그 줄과 아래 줄들의 $P$ 가운데 최댓값이라 위에서 아래로 늘지 않는다.

![누적 PR 점과 포락선](../figures/06-06-pr-envelope.svg)

그림: 손 계산 목록의 PR 점, 포락선(계단), VOC2007 11점 값. recall 0.8 오른쪽에는 점이 없어 포락선이 0이다.

COCO 101점은 recall threshold를 구간으로 묶어 센다. $r$ = 0~0.20의 21곳은 $k = 1$의 1.000, 0.21~0.40의 20곳은 $k = 3$의 0.667, 0.41~0.60의 20곳은 $k = 6$의 0.571, 0.61~0.80의 20곳은 $k = 7$의 0.571이고, 0.81~1.00의 20곳은 0이다.

$$\mathrm{AP}_{\mathrm{COCO}} = \frac{21 \times 1 + 20 \times \frac{2}{3} + 40 \times \frac{4}{7}}{101} = \frac{1201}{2121} \approx 0.566$$

interpolation 방식은 이것만 있는 것이 아니다. Detectron의 VOC 구현은 두 가지를 쓴다. VOC2007의 11점 AP는 recall threshold $t$ = 0, 0.1, …, 1마다 recall이 $t$ 이상인 점들의 precision 최댓값(없으면 0)을 구해 11개를 평균한다 [@Girshick2018]. 11점이 아닌 AP는 포락선을 만든 뒤 recall이 바뀌는 점에서 recall이 늘어난 폭과 그 점의 precision을 곱해 더한다 [@Girshick2018]. 이것을 이 장에서는 「VOC all-point」라 부른다. Detectron은 「PASCAL VOC 지표가 2010년에 바뀌었다」는 주석과 함께 2010년보다 이른 해의 VOC에는 11점 AP를, 그 뒤에는 all-point AP를 쓴다 [@Girshick2018]. [3.8장 §3.2](../part03-ml-basics/03-08-thresholds-curves.md#32-average-precision)의 식은 interpolation을 하지 않는다 [@ScikitLearn2026f].

| 계산 | 식 | 이 목록의 값 |
|---|---|---|
| 3.8장의 식 | $\sum_k (R_k - R_{k-1}) P_k$ | $0.2 \times (1 + \frac{2}{3} + \frac{1}{2} + \frac{4}{7}) = \frac{23}{42} \approx 0.548$ |
| VOC all-point | $\sum_k (R_k - R_{k-1}) \tilde{P}_k$ | $0.2 \times (1 + \frac{2}{3} + \frac{4}{7} + \frac{4}{7}) = \frac{59}{105} \approx 0.562$ |
| VOC2007 11점 | $\frac{1}{11} \sum_{t} \max_{R_k \ge t} P_k$ | $\frac{1}{11}(3 \times 1 + 2 \times \frac{2}{3} + 4 \times \frac{4}{7}) = \frac{139}{231} \approx 0.602$ |
| COCO 101점 | $\frac{1}{101} \sum_{r} \tilde{P}(r)$ | $\frac{1201}{2121} \approx 0.566$ |

3.8장의 식과 VOC all-point의 차이는 recall이 0.6으로 늘어난 $k = 6$ 자리 하나에서 나온다. 그 자리의 precision은 0.5인데 아래쪽 $k = 7$의 0.571이 더 높아 포락선이 0.571로 올린다. 11점이 가장 높은 것은 recall 0, 0.1, 0.2의 세 곳, 곧 11곳의 27%가 precision 1을 받기 때문이다. all-point 방식에서 precision 1을 받는 recall 구간은 0~0.2로 전체 폭의 20%다. 같은 TP·FP 목록이라도 interpolation 방식에 따라 0.548에서 0.602까지 달라진다. 11점이 가장 높다는 것은 이 목록에서의 순서이고, §4.4의 detector에서는 11점이 COCO 101점보다 낮았다. 네 값을 코드로 확인한다.

```python
import numpy as np
import torch

tp = torch.tensor([1, 0, 1, 0, 0, 1, 1, 0], dtype=torch.float64)   # score 순 TP(1)·FP(0)
n_gt = 5                                                          # 정답 수
recall = tp.cumsum(0) / n_gt
precision = tp.cumsum(0) / torch.arange(1, len(tp) + 1)
env = precision.flip(0).cummax(0).values.flip(0)                  # 그 점과 뒤 점들의 precision 최댓값
dr = torch.diff(recall, prepend=torch.zeros(1, dtype=torch.float64))   # 점마다 recall이 늘어난 폭
r101 = torch.from_numpy(np.linspace(0, 1, 101))                   # cocoeval의 recall threshold 101개
i = torch.searchsorted(recall, r101)                              # recall ≥ r인 첫 점
coco = torch.where(i < len(tp), env[i.clamp(max=len(tp) - 1)], 0.0).mean()
voc11 = sum(precision[recall >= t].max().item() if (recall >= t).any() else 0.0
            for t in np.arange(0, 1.1, 0.1)) / 11
print("포락선", [round(v, 4) for v in env.tolist()])
print(f"3.8장 식 {(dr * precision).sum().item():.4f}, VOC all-point {(dr * env).sum().item():.4f}, "
      f"VOC07 11점 {voc11:.4f}, COCO 101점 {coco.item():.4f}")
```

```text
포락선 [1.0, 0.6667, 0.6667, 0.5714, 0.5714, 0.5714, 0.5714, 0.5]
3.8장 식 0.5476, VOC all-point 0.5619, VOC07 11점 0.6017, COCO 101점 0.5662
```

`flip`·`cummax`·`flip`이 뒤에서 앞으로 최댓값을 잡는 포락선이다. `torch.searchsorted`는 기본이 왼쪽 위치라 `cocoeval.py`의 `np.searchsorted(rc, recThrs, side='left')`와 같은 첫 점을 찾는다. recall이 0.8에서 멈춰 0.81 이상의 recall threshold에서는 찾은 위치가 목록 밖이 되고, `torch.where`가 그 칸을 0으로 둔다.

### 3.3 직접 구현을 cocoeval과 맞추기

예제 폴더의 `ap.py`는 class와 IoU threshold마다 위의 계산을 해서 COCO식 AP 표를 만든다. 손 계산 넷(위의 목록, 확인 문제 1, 아래의 동점과 recall 위치)과 맞추고, 정의대로 하나씩 센 느린 구현과 무작위 200개 사례에서 비교해 최대 차이가 $3.3 \times 10^{-16}$이었다. 직접 짠 AP가 `cocoeval.py`와 어긋나기 쉬운 곳은 셋이었다.

**recall threshold의 마지막 자리.** `np.linspace(0, 1, 101)`의 36번째 값(0.35)은 float로 0.35000000000000003이고, 이렇게 $k/100$과 다른 값이 101개 가운데 10개다. 정답 20개에서 TP 7개, FP 1개, TP 1개가 차례로 나오면 7번째 TP에서 recall이 정확히 7/20 = 0.35가 된다. 그런데 recall threshold가 0.35보다 아주 조금 커서 이 점은 그 자리의 첫 점이 되지 못하고, 다음 TP의 점(recall 0.4, precision 8/9 = 0.889)이 읽힌다. `cocoeval.py`의 격자로 AP는 0.399340이고, $k/100$으로 만든 격자에서는 그 자리가 1.000이 되어 0.400440이다. 차이 0.0011은 그 한 칸의 $(1 - 8/9)/101$이다. 이 장의 코드가 `np.linspace` 값을 그대로 쓰는 까닭이다.

**동점의 순서.** `cocoeval.py`는 모든 이미지의 예측을 이미지 순서로 이어 붙인 뒤 score로 다시 정렬하고, 정렬 방식에 따라 결과가 조금 달라지므로 MATLAB 구현과 맞추려고 안정 정렬(mergesort)을 쓴다고 적는다 [@COCO2026]. 안정 정렬에서는 score가 같은 예측끼리 이어 붙인 순서가 남는다. 정답 1개, 두 이미지에 score 0.5인 예측이 하나씩 있고 한쪽만 TP라 하자. FP가 있는 이미지가 앞이면 AP가 0.5, TP가 있는 이미지가 앞이면 1.0이다. [3.8장 §2.2](../part03-ml-basics/03-08-thresholds-curves.md#22-동점은-한-번에-넘어간다)처럼 같은 score를 한 번에 넘기면 어느 순서든 0.5다. score를 반올림해 저장한 예측 파일처럼 동점이 많은 입력에서는 이미지 순서가 AP를 바꿀 수 있다.

**maxDets의 단위.** 100개 제한은 이미지당이 아니라 (이미지, class)당이다 [@COCO2026]. 예측을 이미지마다 상위 100개로 먼저 자르는 구현은 class가 많을 때 `cocoeval.py`와 다른 값을 낼 수 있다.

> **주의** interpolation 방식이 다른 AP는 같은 예측에서도 다른 숫자가 될 수 있다. 위의 목록에서 0.548과 0.602는 0.054 차이였다. 논문의 AP를 읽을 때는 어느 평가 코드로 쟀는지 먼저 본다. [3.8장 §3.2](../part03-ml-basics/03-08-thresholds-curves.md#32-average-precision)에서 본 「PR curve 아래 넓이의 계산이 문헌마다 다르다」는 문제가 detection에서는 dataset의 평가 코드 단위로 굳어 있다.

## 4. mAP·AP50·AP75·AP@[.5:.95]

### 4.1 class 평균과 IoU threshold 평균

AP는 class 하나·IoU threshold 하나의 값이다. class가 여럿이면 class별 AP를 평균한다. 이것이 mAP다. ILSVRC 논문은 팀 성능의 척도로 모든 category에 걸친 mean average precision을 쓴다 [@Russakovsky2015]. 정답이 하나도 없는 class의 precision은 −1로 남고 [@COCO2026], 평균에서는 −1이 아닌 값만 쓴다 [@COCO2026]. 곧 정답이 없는 class는 평균에서 빠진다. class마다 같은 무게를 주므로 [3.7장 §5.2](../part03-ml-basics/03-07-precision-recall-f1.md#52-세-가지-평균)의 macro 평균과 같은 방식이고, 정답이 적은 class의 AP도 많은 class와 같은 무게로 들어간다.

COCO는 여기서 한 번 더 평균한다. COCO의 요약 함수는 precision 배열을 recall threshold 101개, class, 그리고 따로 정하지 않으면 IoU threshold 10개에 걸쳐 평균한다 [@COCO2026]. 그리고 이 값을 「Average Precision (AP)」라는 이름으로 출력한다 [@COCO2026]. class 평균인데도 mAP라 부르지 않는다. 요약 12개 수치 가운데 AP는 IoU 0.50:0.95 평균, IoU 0.5, IoU 0.75, 그리고 물체 크기 small·medium·large의 여섯이다 [@COCO2026]. 이 책은 IoU 0.5와 0.75의 class 평균을 AP50·AP75, 10개 threshold의 평균을 AP@[.5:.95]로 쓴다.

같은 모델을 두 지표로 재면 숫자가 크게 다르다. Fast R-CNN(VGG16)은 COCO test-dev에서 PASCAL식 mAP 35.9%, IoU threshold에 걸쳐 평균하는 COCO식 AP 19.7%였다 [@Girshick2015]. He 등은 COCO에서 PASCAL VOC 지표(IoU 0.5의 mAP)와 표준 COCO 지표(IoU .5:.05:.95의 mAP)를 함께 재고 [@He2016], COCO validation에서 Faster R-CNN baseline(기준선)이 VGG-16으로 41.5와 21.2, ResNet-101로 48.4와 27.2였다고 보고한다 [@He2016]. FPN 논문도 COCO식 AP와 PASCAL식 AP를 함께 보고하고, small·medium·large 물체의 AP를 COCO 정의대로 적는다 [@Lin2017].

> **표준과 관례** 「AP」와 「mAP」라는 이름은 문헌마다 다르게 쓰인다. ILSVRC 논문은 category 평균을 mean average precision이라 부르고 [@Russakovsky2015], COCO 평가 코드는 class와 IoU threshold에 걸친 평균을 「AP」라 출력한다 [@COCO2026]. 같은 COCO 지표를 mAP@[.5, .95]로 쓰는 논문도 있다 [@He2016]. 이름보다 IoU threshold가 하나인지 열 개의 평균인지, interpolation이 무엇인지를 보고 읽는다. 이 책은 IoU threshold를 붙인 AP50·AP75·AP@[.5:.95]로 쓰고, 셋 모두 class 평균이다.

### 4.2 COCO 요약의 다른 설정

COCO 요약에는 IoU threshold 말고도 바꿀 수 있는 설정이 둘 더 있다.

- **maxDets.** 기본값은 [1, 10, 100]이다 [@COCO2026]. (이미지, class)마다 score 상위 몇 개까지 평가에 넣는지다. 요약의 AP는 모두 maxDets 100이고, recall 요약값은 maxDets 1·10·100과 크기별로 잰다 [@COCO2026]. 여기서 recall 결과는 각 설정에서의 최대 recall이다 [@COCO2026].
- **넓이 범위.** box 평가의 기본 넓이 범위는 all $[0^2, (10^5)^2]$, small $[0^2, 32^2]$, medium $[32^2, 96^2]$, large $[96^2, (10^5)^2]$이다 [@COCO2026]. 정답의 넓이가 범위 밖이면 그 범위의 평가에서 ignore가 되고, 비교가 미만·초과라 정확히 $32^2$인 정답은 small과 medium 양쪽에 들어간다 [@COCO2026]. 범위 밖에 있으면서 matching되지 않은 예측도 그 범위에서는 FP로 세지 않는다 [@COCO2026].

예를 들어 정답의 area 칸([6.9장 §2.1](06-09-labels.md#21-파일-하나에-세-목록))이 box 넓이와 같다면, 정답 box가 20×20이면 넓이 400으로 small, 50×50이면 2,500으로 medium, 100×100이면 10,000으로 large다. 32×32는 넓이가 정확히 1,024라 small과 medium 두 범위의 평가에 모두 들어간다. small의 AP를 잴 때는 medium·large 정답이 ignore가 되므로, 큰 물체를 맞힌 예측은 TP로도 FP로도 세지 않고 큰 물체를 놓쳐도 FN이 되지 않는다.

COCO 논문은 작은 물체가 대체로 인식하기 더 어렵고 맥락이 더 필요하다고 쓴다 [@Lin2014]. 크기별 AP를 따로 보고하면 그 차이가 평균 하나에 묻히지 않는다.

### 4.3 손 계산: threshold 열 개

§1.3의 예(정답 A·B, 예측 넷)를 threshold 열 개로 잰다. 예측 1·2의 IoU는 0.818, 예측 3은 0.538이다.

- $t = 0.5$: TP, FP, TP, FP. recall은 0.5, 0.5, 1, 1이고 포락선은 1, 0.667, 0.667, 0.5다. recall threshold 0~0.50의 51곳은 1, 0.51~1.00의 50곳은 0.667이라 AP는 $(51 + 50 \times \frac{2}{3})/101 = 0.835$다.
- $t$ = 0.55~0.80: 예측 3이 FP가 되어 TP는 예측 1 하나다. recall은 0.5에서 멈추고 AP는 $51/101 = 0.505$다.
- $t$ = 0.85~0.95: 예측 1의 IoU 0.818도 모자라 TP가 없다. AP는 0이다.

```python
import numpy as np
import torch

iou = torch.tensor([[90 / 110, 0], [90 / 110, 0], [0, 70 / 130], [0, 0]], dtype=torch.float64)  # §1 예, score 순
r101 = torch.from_numpy(np.linspace(0, 1, 101))
aps = []
for t in np.linspace(0.5, 0.95, 10):                     # cocoeval의 IoU threshold 10개
    used, tp = torch.zeros(2, dtype=torch.bool), []
    for row in iou:                                       # threshold마다 matching을 새로 한다
        cand = row.masked_fill(used, -1.0)
        j = int(cand.argmax())
        tp.append(bool(cand[j] >= t))
        used[j] |= tp[-1]
    c = torch.tensor(tp, dtype=torch.float64).cumsum(0)
    rc, pr = c / 2, c / torch.arange(1, 5)
    env = pr.flip(0).cummax(0).values.flip(0)
    i = torch.searchsorted(rc, r101)
    aps.append(torch.where(i < 4, env[i.clamp(max=3)], 0.0).mean().item())
print([round(a, 4) for a in aps])
print(f"AP50 {aps[0]:.4f}, AP75 {aps[5]:.4f}, AP@[.5:.95] {sum(aps) / 10:.4f}")
```

```text
[0.835, 0.505, 0.505, 0.505, 0.505, 0.505, 0.505, 0.0, 0.0, 0.0]
AP50 0.8350, AP75 0.5050, AP@[.5:.95] 0.3865
```

AP50은 0.835인데 AP@[.5:.95]는 0.386이다. 예측 1은 IoU 0.818로 7개 threshold에서만 TP이고, 예측 3은 IoU 0.538로 threshold 0.5에서만 TP다. 위치가 덜 정확한 예측일수록 AP@[.5:.95]에 덜 보탠다.

### 4.4 측정: 6.5장 detector의 AP

[6.5장 §7](06-05-detection-classic.md#7-작은-detector-학습)의 작은 one-stage anchor detector를 같은 설정으로 이 장의 예제 폴더에서 다시 학습하고 test에서 잰다. 데이터(train 4,000장 데이터 seed 61, validation 500장 seed 62, test 500장 seed 63), 모델, 600 step 학습, 후처리(score 0.05 이상, class별 NMS 0.5, 이미지당 100개)가 6.5장과 같고, 모델 seed 5~9를 seed마다 새 프로세스로 돌렸다. 6.5장의 파일 여섯 개를 바이트 그대로 복사해 쓰며, seed마다 6.5장 표의 score 0.5 precision·recall이 그대로 다시 나왔다(seed 5에서 0.9550·0.7314). 평가는 이 장의 COCO 규칙 구현이고, 설정은 측정 전에 정했다. 환경은 Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0이다. 이 측정은 가설을 세운 실험이 아니다.

| 모델 seed | AP50 | AP75 | AP@[.5:.95] |
|---|---|---|---|
| 5 | 0.8792 | 0.5612 | 0.5100 |
| 6 | 0.8986 | 0.5372 | 0.5129 |
| 7 | 0.9027 | 0.6076 | 0.5484 |
| 8 | 0.8880 | 0.4737 | 0.4799 |
| 9 | 0.8977 | 0.5320 | 0.5098 |
| 평균 ± standard deviation | 0.8933 ± 0.0095 | 0.5423 ± 0.0486 | 0.5122 ± 0.0243 |

AP50은 0.88~0.90이지만 AP75는 0.47~0.61로 seed마다 더 크게 흔들린다. IoU threshold를 0.95까지 올리면 AP가 거의 0이 된다.

![IoU threshold별 AP](../figures/06-06-iou-thresholds.svg)

그림: IoU threshold별 test AP(seed 5~9의 평균, 옅은 띠는 최소~최대). 열 값의 평균이 AP@[.5:.95] 0.512다.

| IoU threshold | 0.50 | 0.60 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---|---|---|---|---|---|---|---|
| AP(평균) | 0.893 | 0.829 | 0.672 | 0.542 | 0.358 | 0.159 | 0.028 | 0.002 |

AP는 IoU threshold 0.7을 넘으면서 빠르게 떨어진다. 이 detector의 box는 IoU 0.5 기준으로는 대부분 맞지만, IoU 0.85 이상으로 맞는 box는 드물다.

같은 예측에서 설정을 하나씩 바꾸어 잰 값이다. 모두 다섯 seed의 평균이다.

| 바꾼 설정 | 값 | 기본 설정(AP50 0.893, AP@[.5:.95] 0.512)과 비교 |
|---|---|---|
| class별 AP50 | 정사각형 0.883, 원 0.910, 삼각형 0.886 | 원이 다섯 seed 모두 가장 높다 |
| class 무관 평가 | AP50 0.906, AP@[.5:.95] 0.516 | AP50이 다섯 seed 모두 더 높다 |
| maxDets 1 | AP50 0.550, AP@[.5:.95] 0.339 | 다섯 seed 모두 크게 낮다 |
| maxDets 10 | AP50 0.8925, AP@[.5:.95] 0.5120 | 다섯 seed 모두 AP50은 0.002, AP@[.5:.95]는 0.0004 안쪽으로 낮다 |
| interpolation: VOC2007 11점 | AP50 0.8689 | 다섯 seed 모두 0.0227~0.0256 낮다 |
| interpolation: VOC all-point | AP50 0.8975 | 다섯 seed 모두 0.0035~0.0048 높다 |
| interpolation 없음: 3.8장의 식 | AP50 0.8973 | 다섯 seed 모두 0.0033~0.0046 높다 |
| VOC matching 규칙 + all-point | AP50 0.898 | 판정이 갈린 예측이 다섯 seed 모두 0개 |
| NMS 전 예측 | AP50 0.721, AP@[.5:.95] 0.450 | 다섯 seed 모두 크게 낮다 |

class 무관 평가는 class label을 무시하고 평가하는 설정이다 [@COCO2026]. class를 틀리고 위치는 맞은 예측이 TP가 될 수 있으므로 AP가 오를 수 있다. 이 detector에서 차이는 평균 0.013이었다.

maxDets 1은 (이미지, class)마다 score가 가장 높은 예측 하나만 남긴다. test 이미지 한 장에는 정답이 평균 3.66개이고 class는 셋뿐이라, 한 이미지에 같은 class 물체가 둘 이상이면 둘째부터는 FN이 된다. maxDets 10과 100은 거의 같았다. NMS 뒤 이미지당 예측이 score 0.05 이상에서 seed 5 기준 17.70개로, class 셋에 나누면 class당 평균 10개에 못 미친다. maxDets 10이 잘라 내는 것은 (이미지, class)마다 score 11번째 이후의 예측뿐이다.

넓이 범위별 AP는 이 데이터에서 의미가 없다. test 정답의 최대 넓이가 576픽셀로 $32^2 = 1024$보다 작아 정답 1,828개가 모두 small이다. 그래서 small의 AP는 전체 AP와 같고, medium·large는 정답이 없어 −1이었다. 크기별 차이는 §2.4에서 $\sqrt{wh}$로 나눈 jitter 측정으로 대신 보았다.

NMS 전 예측으로 재면 AP50이 0.721로 떨어진다. 한 물체에 남은 여러 box 가운데 하나만 TP이고 나머지는 score가 높은 FP가 되어 precision을 깎기 때문이다. 평가는 NMS까지 거친 detector의 최종 출력에 대해 한다.

> **핵심** mAP는 class별 AP의 평균이다. COCO의 「AP」는 그것을 IoU threshold 10개에 걸쳐 다시 평균한 AP@[.5:.95]다. 같은 예측에서 AP50 0.893과 AP@[.5:.95] 0.512는 다른 질문에 답하므로, 숫자 옆에 IoU threshold를 붙여 쓴다.

## 5. AP와 F1

### 5.1 순서의 품질과 threshold 하나의 값

AP는 score threshold를 정하지 않은 값이다. score를 위에서부터 모두 훑어 예측의 순서가 얼마나 좋은지를 잰다. F1은 score threshold 하나를 정해 남긴 예측의 TP·FP·FN으로 센 값이다. [3.8장 §5.3](../part03-ml-basics/03-08-thresholds-curves.md#53-순서의-품질과-threshold-하나의-값)에서 classification으로 본 구분이 detection에서도 그대로다. detection의 F1에는 IoU threshold도 하나 들어간다. 「score 0.5, IoU 0.5에서의 F1」처럼 둘을 함께 밝혀야 같은 숫자를 다시 낼 수 있다.

§3.2의 목록에 score threshold 세 개를 걸어 F1을 센다. F1은 $2\mathrm{TP}/(2\mathrm{TP} + \mathrm{FP} + \mathrm{FN})$이다.

```python
import torch

score = torch.tensor([0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.55, 0.4])  # §3 목록
tp = torch.tensor([1, 0, 1, 0, 0, 1, 1, 0])
n_gt = 5
for th in (0.3, 0.5, 0.7):
    keep = score >= th
    a, n = int(tp[keep].sum()), int(keep.sum())
    print(f"threshold {th}: TP {a} FP {n - a} FN {n_gt - a}, F1 {2 * a / (n + n_gt):.4f}")
a, n = tp.cumsum(0), torch.arange(1, len(tp) + 1)        # 위에서 k개를 남길 때
f1 = 2 * a / (n + n_gt)                                  # 2TP / (2TP + FP + FN)
k = int(f1.argmax())
print(f"가장 큰 F1 {f1[k]:.4f}, threshold {score[k]:.2f}")
```

```text
threshold 0.3: TP 4 FP 4 FN 1, F1 0.6154
threshold 0.5: TP 4 FP 3 FN 1, F1 0.6667
threshold 0.7: TP 2 FP 3 FN 3, F1 0.4000
가장 큰 F1 0.6667, threshold 0.55
```

`2 * a / (n + n_gt)`에서 `n`은 남긴 예측 수(TP + FP), `n_gt`는 정답 수(TP + FN)라 분모가 $2\mathrm{TP} + \mathrm{FP} + \mathrm{FN}$이다. 같은 목록의 COCO AP는 0.566이었는데, 위의 세 threshold에서 F1은 0.400에서 0.667까지 달라진다. AP는 이 목록 하나에 한 값이고, F1은 threshold마다 한 값이다. 두 숫자는 모두 0~1 값이지만 같은 것을 재지 않는다.

### 5.2 측정: 같은 detector의 AP50과 F1

§4.4의 detector에서 class를 모두 합친 TP·FP·FN으로 IoU 0.5의 F1을 센다. 다섯 seed의 평균이다.

| score threshold | precision | recall | F1 |
|---|---|---|---|
| 0.3 | 0.861 | 0.854 | 0.858 |
| 0.5 | 0.967 | 0.720 | 0.825 |
| 0.7 | 0.992 | 0.497 | 0.662 |

같은 예측의 AP50은 0.893이었다. score threshold를 0.5에서 0.7로 올리면 precision은 0.967에서 0.992로 오르지만 recall이 0.720에서 0.497로 떨어져 F1이 0.825에서 0.662가 된다. AP50은 threshold를 고르지 않으므로 이 변화와 무관하다. test에서 F1이 가장 큰 score threshold는 seed마다 0.315~0.374였고 그때의 F1은 평균 0.865였다.

배포할 threshold는 test가 아니라 validation에서 고른다([3.8장 §6.4](../part03-ml-basics/03-08-thresholds-curves.md#64-어느-데이터에서-고르나)). validation(seed 62) 500장에서 F1이 가장 큰 threshold를 고르면 seed마다 0.328~0.365였고, 그 threshold로 test에서 재면 precision 0.899, recall 0.828, F1 0.862였다. test에서 직접 고른 최선 F1보다 seed마다 0.0001~0.0045 낮았다. test에서 고른 F1은 test를 한 번 더 본 값이라 이만큼 낙관적이다. threshold를 고르는 다른 기준은 [3.8장 §6](../part03-ml-basics/03-08-thresholds-curves.md#6-threshold-고르기)에서 보았다.

평가에 쓰는 score threshold 0.05는 배포 threshold가 아니다. AP는 낮은 score의 예측까지 순서에 넣어야 recall이 높은 쪽의 precision을 잴 수 있으므로, 평가 때는 threshold를 낮게 두고 예측을 많이 남긴다. 평가용 출력과 배포용 출력의 threshold를 따로 적어 둔다.

> **핵심** AP50은 순서의 품질이고, F1은 score threshold 하나와 IoU threshold 하나에서의 값이다. AP50 0.893인 detector의 F1은 threshold에 따라 0.66에서 0.86까지 움직였다. 한 모델의 AP와 다른 모델의 F1을 비교하지 않는다.

## 6. 평가 수치를 읽고 쓰기

### 6.1 함께 밝힐 것

§3~§5에서 본 설정들은 모두 숫자를 바꾼다. detection 수치를 보고하거나 읽을 때 다음을 확인한다. 「이 detector에서」 칸은 §4.4·§5.2의 측정이다.

| 밝힐 것 | 예 | 이 detector에서 |
|---|---|---|
| IoU threshold | 0.5, 0.75, 0.5~0.95 평균 | AP50 0.893, AP75 0.542, AP@[.5:.95] 0.512 |
| interpolation | COCO 101점, VOC2007 11점, VOC all-point, interpolation 없음 | AP50 0.893, 0.869, 0.898, 0.897 |
| 평균의 종류 | class별 AP의 평균, class 무관 | AP50 0.893, 0.906 |
| matching 규칙 | COCO, VOC | 판정이 갈린 예측 0개 |
| maxDets | 1, 10, 100 | AP@[.5:.95] 0.339, 0.512, 0.512 |
| 크기 범위 | all, small, medium, large | 정답이 모두 small |
| split | validation, test | AP50 0.900, 0.893 |
| 평가하는 출력 | NMS 전후, 평가용 score threshold | NMS 전 AP50 0.721 |
| 불확실성 | seed 수, 구간 | §6.2 |

예를 들어 「합성 도형 test 500장, COCO 평가 규칙(IoU 0.5, 101점 interpolation, class 3개 평균, maxDets 100), NMS 후 score 0.05 이상의 예측, 모델 seed 5개의 평균 AP50 0.893 ± 0.010」처럼 쓴다. 공개 leaderboard의 수치를 비교할 때 생기는 문제는 12.1장에서 다룬다. pre-trained detector를 자기 데이터에 맞춰 평가하는 일은 9.7장에서 한다.

### 6.2 불확실성: 이미지 bootstrap과 seed

test 500장도 표본이다. AP처럼 공식으로 흔들림을 구하기 어려운 evaluation metric에는 [3.6장 §8.2](../part03-ml-basics/03-06-evaluation-design.md#82-공식이-없는-metric-bootstrap)의 bootstrap(부트스트랩)을 쓴다. detection에서는 예측이나 box가 아니라 이미지를 단위로 복원 추출한다. 한 이미지 안의 예측들은 matching으로 서로 묶여 있어, box를 따로 뽑으면 그 관계가 깨진다. test 이미지 500장을 복원 추출로 1,000번 다시 뽑아 AP를 다시 재고, 2.5%와 97.5% 분위를 95% 구간으로 잡았다. VOC의 회고 논문도 두 알고리즘의 성능 차이가 유의한지 정하는 bootstrapping 방법을 도입했다 [@Everingham2015].

| 모델 seed | AP50 95% 구간 | AP@[.5:.95] 95% 구간 |
|---|---|---|
| 5 | 0.8667 ~ 0.8954 | 0.4986 ~ 0.5242 |
| 6 | 0.8870 ~ 0.9113 | 0.5020 ~ 0.5258 |
| 7 | 0.8914 ~ 0.9154 | 0.5375 ~ 0.5628 |
| 8 | 0.8749 ~ 0.9031 | 0.4694 ~ 0.4934 |
| 9 | 0.8853 ~ 0.9111 | 0.4978 ~ 0.5229 |

구간의 폭은 AP50에서 0.024~0.029, AP@[.5:.95]에서 0.024~0.026이었다. 이 폭은 test 이미지를 다시 뽑을 때의 흔들림이다. 모델 seed를 바꿀 때의 흔들림은 다른 원천이다. AP@[.5:.95]는 seed 사이에 0.480에서 0.548까지 움직여, seed 8과 seed 7의 구간은 겹치지 않았다. 같은 설정의 detector를 한 번만 학습해 0.03 차이로 다른 설정과 비교하면, 그 차이가 설정 때문인지 seed 때문인지 가릴 수 없다. seed 여러 개의 평균과 범위, 그리고 test 표본의 구간을 함께 적는다.

### 6.3 오류를 종류별로 나누기

AP 하나로는 detector가 무엇을 틀리는지 알 수 없다. Hoiem 등은 FP를 종류별로 나누어 detector를 진단했다 [@Hoiem2012]. 위치 오류는 목표 class의 물체를 어긋난 box로 검출한 것으로 $0.1 \le \mathrm{IoU} < 0.5$이고, 다른 구간(예: 0.2 이상 0.5 미만)으로 해도 결론이 비슷했다 [@Hoiem2012]. 한 물체를 두 번 검출한 중복도 위치 오류로 센다 [@Hoiem2012]. 남은 FP 가운데 비슷한 category의 물체와 IoU 0.1 이상이면 비슷한 물체와의 혼동이다 [@Hoiem2012]. 그래도 남은 FP 가운데 다른 물체와 IoU 0.1 이상이면 다른 물체와의 혼동, 나머지는 배경과의 혼동이다 [@Hoiem2012]. 이들의 결론은 크기에 대한 민감도, 위치 오류, 비슷한 물체와의 혼동이 가장 영향이 큰 오류라는 것이었다 [@Hoiem2012]. VOC의 회고 논문은 이 방법으로 해마다 어떤 오류가 나는지 분석했다 [@Everingham2015]. COCO의 MATLAB API에도 이 논문에서 착안해 FP를 종류별로 나눈 그림을 만드는 분석 함수가 있다 [@COCO2026].

이 책은 Hoiem 등의 구분을 조금 바꾸어 쓴다. IoU 0.5의 COCO matching 뒤에 FP를 다음 순서로 나눈다.

| 종류 | 조건 | Hoiem 등의 구분과 다른 점 |
|---|---|---|
| 중복 | 같은 class 정답과 IoU ≥ 0.5. 그 정답은 score가 더 높은 예측이 이미 차지했다 | Hoiem은 위치 오류에 넣는다. NMS가 지울 몫이라 따로 뗀다 |
| 위치 | 같은 class 정답과 0.1 ≤ IoU < 0.5 | 같다 |
| class 혼동 | 다른 class 정답과 IoU ≥ 0.1 | Hoiem은 비슷한 category와 다른 category를 나눈다. 합성 도형의 세 class에는 그런 묶음이 없어 하나로 둔다 |
| 배경 | 나머지 | 같다 |

끝까지 matching되지 않은 정답은 FN으로 센다. 정답 둘(정사각형 G1, 원 G2)과 모두 정사각형으로 예측한 box 다섯으로 이 구분을 따라간다.

```python
import torch

def box_iou(a, b):
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

gt, gl = torch.tensor([[0.0, 0, 10, 10], [20, 0, 30, 10]]), torch.tensor([0, 1])   # 정사각형 G1, 원 G2
pred = torch.tensor([[0.0, 0, 10, 10], [1, 1, 11, 11], [5, 0, 15, 10], [20, 0, 30, 10], [40, 40, 50, 50]])
iou, used = box_iou(pred, gt), torch.zeros(2, dtype=torch.bool)   # 예측은 모두 정사각형, score 순
for row in iou:
    cand = row.masked_fill(used | (gl != 0), -1.0)        # 같은 class의 matching 안 된 정답만
    j = int(cand.argmax())
    if cand[j] >= 0.5:
        used[j] = True
        print("TP")
        continue
    s, o = row[gl == 0].max().item(), row[gl != 0].max().item()   # 같은 class·다른 class 정답과의 최대 IoU
    print("중복" if s >= 0.5 else "위치" if s >= 0.1 else "class 혼동" if o >= 0.1 else "배경", round(s, 4), round(o, 4))
print("FN", int((~used).sum()))
```

```text
TP
중복 0.6807 0.0
위치 0.3333 0.0
class 혼동 0.0 1.0
배경 0.0 0.0
FN 1
```

둘째 예측은 G1과 0.681만큼 겹치지만 G1을 첫째 예측이 차지해 중복이다. 넷째 예측은 원 G2와 box가 똑같지만 class가 정사각형이라 class 혼동이고, G2는 원으로 예측한 box가 없어 FN으로 남는다. 한 예측이 class 혼동이면서 그 정답이 FN이 되는 것은 이중으로 세는 것이 아니다. FP는 예측을, FN은 정답을 센다.

§4.4의 detector에 이 구분을 건다. 아래 표는 score 0.5 이상의 예측에서 센 종류별 수와, score 0.05 이상의 모든 예측에서 한 종류의 FP를 모두 지울 때 AP50이 오르는 양이다. 지우는 효과는 Hoiem 등이 한 종류의 FP를 모두 없앨 때 AP가 오르는 양으로 보인 것과 같은 방식이다 [@Hoiem2012].

| 종류 | score ≥ 0.5의 수(평균, 범위) | score ≥ 0.05의 수(평균) | 지울 때 AP50 증가(평균) |
|---|---|---|---|
| TP | 1,316.4 (1,286~1,337) | — | — |
| FP 중복 | 8.6 (6~12) | 361.4 | +0.0047 |
| FP 위치 | 32.4 (23~47) | 3,527.2 | +0.0213 |
| FP class 혼동 | 4.0 (1~6) | 1,484.8 | +0.0043 |
| FP 배경 | 0.4 (0~1) | 2,779.8 | +0.0029 |
| FN(놓친 정답) | 511.6 (491~542) | — | — |

![오류 종류별 수와 AP50 증가](../figures/06-06-errors.svg)

그림: 위: score 0.5 이상의 test 오류 수(seed 5~9 평균). 아래: 한 종류의 FP를 모두 지울 때 AP50이 오르는 양(score 0.05 이상의 예측, seed 평균).

score 0.5 이상에서 놓친 정답은 평균 511.6개로 FP 합계 평균 45.4개의 11배였고, 다섯 seed 모두 FN이 FP 합계의 7배 이상이었다. 이 threshold에서 detector의 약점은 틀린 box보다 찾지 못한 물체다. FP 가운데서는 위치 오류가 다섯 seed 모두 가장 많았고, 지울 때 AP50이 오르는 양도 다섯 seed 모두 위치 오류가 가장 컸다(+0.019~+0.024).

score 0.05 이상까지 내려가면 배경 FP가 평균 2,779.8개로 많지만, 모두 지워도 AP50은 0.0029만 오른다. 배경 FP는 대부분 score가 낮아 순서의 끝에 있고, AP는 이미 그 앞에서 대부분 정해지기 때문이다. Hoiem 등도 precision이 $\mathrm{TP}/(\mathrm{TP} + \mathrm{FP})$ 꼴이라 한 종류의 FP만 없애면 효과가 작을 수 있고, 배경 FP를 모두 없애도 AP가 조금만 올랐다고 쓴다 [@Hoiem2012]. 개수가 많은 오류와 AP를 많이 깎는 오류는 다르다. 오류를 셀 때는 어느 score threshold에서 셌는지를 함께 적는다.

이 분해로 고칠 곳의 후보를 고를 수 있다. 이 detector라면 box 위치를 더 정확히 내는 것과, score 0.5 아래에 머무는 물체의 score를 끌어올리는 것이 후보다. 평가 label의 오류가 AP를 얼마나 깎는지는 [6.9장 §4.3](06-09-labels.md#43-결과)에서 잰다.

> **표준과 관례** 오류의 종류와 IoU 구간은 분석마다 정한다. 위치 오류의 0.1 ≤ IoU < 0.5는 Hoiem 등이 쓴 구간이다 [@Hoiem2012]. 이 장의 네 종류는 그 구분에서 중복을 떼고 두 혼동을 합친 이 책의 구분이다. COCO MATLAB API의 분석 함수는 C75·C50·Loc·Sim·Oth·BG·FN의 일곱 곡선을 그리고 [@COCO2026], 평가를 너그럽게 할수록 다음 곡선이 앞 곡선보다 위에 온다 [@COCO2026]. 다른 문헌의 오류 분해 수치를 읽을 때는 나눈 기준부터 확인한다.

> **핵심** 수치는 설정과 함께 쓴다. IoU threshold, interpolation, 평균의 종류, maxDets, 크기 범위, split, 평가한 출력, seed 수와 구간을 밝힌다. 오류를 종류별로 나누면 AP 하나가 감추는 약점이 보인다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| AP와 mAP | AP는 class 하나의 값, mAP는 class별 AP의 평균이다. COCO 평가 코드는 class와 IoU threshold에 걸친 평균을 「AP」라 출력한다 |
| AP50과 AP@[.5:.95] | AP50은 IoU 0.5 하나의 class 평균 AP, AP@[.5:.95]는 IoU threshold 10개의 평균이다. 위치가 정확해야 뒤쪽이 오른다 |
| classification AP와 detection AP | detection AP는 matching 뒤의 TP·FP로 세고, recall의 분모가 정답 수라 1에 닿지 않을 수 있다. COCO는 포락선을 101곳에서 읽는다 |
| precision과 interpolated precision | precision은 그 점의 TP/(TP + FP), interpolated precision은 그 점과 뒤 점들의 precision 최댓값이다 |
| 평가용 score threshold와 배포 threshold | 평가용은 0.05처럼 낮게 두어 recall이 높은 쪽까지 순서를 잰다. 배포 threshold는 validation에서 따로 고른다 |
| class별 평가와 class 무관 평가 | class별은 같은 class 정답만 matching에 넣는다. class 무관은 label을 무시해 class를 틀린 예측도 TP가 될 수 있다 |
| 11점 AP와 101점 AP | VOC2007은 recall 0, 0.1, …, 1의 11곳, COCO는 0, 0.01, …, 1의 101곳에서 읽는다. 같은 예측에서도 값이 다를 수 있다 |
| VOC와 COCO의 matching | COCO는 아직 matching되지 않은 정답 가운데 IoU 최대를 고른다. VOC의 Detectron 구현은 정답 전체에서 IoU 최대를 고르고 그 정답이 이미 차지됐으면 FP로 센다 |
| FP의 중복과 FN | 중복은 이미 맞춘 정답을 또 가리킨 예측(FP)이고, FN은 어떤 예측과도 맞지 않은 정답이다 |

## 정리

- detection의 TP는 matching의 결과다. (이미지, class)마다 예측을 score 순으로 보며, 아직 matching되지 않은 같은 class 정답 가운데 IoU가 threshold 이상이고 가장 큰 정답과 맞춘다. 한 물체의 두 번째 예측은 FP이고, 남은 정답은 FN이며, TN은 없다.
- IoU 0.5는 PASCAL VOC 지표의 값이다. IoU는 크기에 무관한 비율이라 같은 픽셀 오차가 작은 물체의 IoU를 더 깎는다. ILSVRC는 작은 물체의 threshold를 낮췄고, COCO는 0.5~0.95의 threshold 10개를 평균한다.
- detection AP는 class마다 모든 이미지의 예측을 score 순으로 누적해 만든 PR 점에서 구한다. COCO는 precision을 포락선으로 바꿔 recall 101곳에서 읽는다. VOC2007 11점, VOC all-point, 3.8장의 식은 같은 목록에서도 다른 값을 낼 수 있다.
- mAP는 class별 AP의 평균이고, COCO의 「AP」는 그것을 IoU threshold 10개에 걸쳐 평균한 값이다. 6.5장 detector의 test 값은 AP50 0.893, AP75 0.542, AP@[.5:.95] 0.512(seed 5~9 평균)였다.
- AP는 순서의 품질, F1은 threshold 하나의 값이다. 배포 threshold는 validation에서 고른다. 수치는 IoU threshold, interpolation, 평균, maxDets, 크기 범위, split, seed와 구간을 밝혀 쓰고, 오류를 종류별로 나누어 고칠 곳을 고른다.

## 확인 문제

1. 정답 3개가 있는 class에서 예측 5개가 score 순으로 TP, TP, FP, FP, TP로 판정되었다. VOC2007 11점 AP와 COCO 101점 AP를 손으로 구하라.
2. 한 물체에 detector가 IoU 0.9와 0.8인 box 두 개를 냈다(score는 IoU 0.9인 box가 더 높다). IoU threshold 0.5의 COCO 평가에서 두 예측은 각각 무엇으로 세나? 이 이미지·class에 다른 정답이 없으면 recall과 precision은 얼마인가?
3. 한 class의 test 정답 20개 가운데 2개가 어떤 예측과도 matching되지 않았다. 이 class의 PR curve의 오른쪽 끝은 어디인가? COCO 101점 AP에서 그 오른쪽 recall threshold들은 어떤 값을 받나?
4. 모델 A는 「AP50 0.8」, 모델 B는 「F1 0.8」로 보고되었다. 어느 모델이 나은지 말할 수 있나? 비교하려면 무엇이 필요한가?
5. COCO 평가 코드가 출력하는 「Average Precision (AP) @[ IoU=0.50:0.95 | area= all | maxDets=100 ]」은 무엇에 걸친 평균인가?

<details>
<summary>답</summary>

1. 누적하면 recall은 1/3, 2/3, 2/3, 2/3, 1이고 precision은 1, 1, 0.667, 0.5, 0.6이다. 포락선은 1, 1, 0.667, 0.6, 0.6이다. 11점: $t$ = 0~0.6의 7곳은 recall이 $t$ 이상인 점의 precision 최댓값이 1이고, $t$ = 0.7~1.0의 4곳은 마지막 점의 0.6이라 $(7 + 4 \times 0.6)/11 = 9.4/11 \approx 0.855$다. 101점: $r$ = 0~0.33의 34곳은 $k = 1$의 1, 0.34~0.66의 33곳은 $k = 2$의 1, 0.67~1.00의 34곳은 $k = 5$의 0.6이라 $(34 + 33 + 34 \times 0.6)/101 = 87.4/101 \approx 0.865$다. 예제 폴더의 `ap.py`가 같은 값(0.854545, 0.865347)을 출력한다. 같은 목록의 3.8장 식과 VOC all-point는 0.867이다. recall이 늘어나는 TP 점의 precision 1, 1, 0.6이 이미 포락선과 같아 포락선이 바꾸는 값이 없기 때문이다.
2. score가 높은 IoU 0.9 box가 먼저 그 정답과 맞춰져 TP다. IoU 0.8 box는 IoU가 충분해도 정답이 이미 matching되어 FP다. recall은 1/1 = 1, precision은 1/2 = 0.5다. 이 FP는 이 장의 오류 구분에서 중복으로 센다.
3. recall이 18/20 = 0.9에서 멈춘다. 놓친 정답은 recall의 분모에만 들어가기 때문이다. 0.9보다 큰 recall threshold(0.91~1.00의 10곳)에서는 recall이 그 값 이상인 점이 없어 precision 0을 받는다. 그래서 나머지가 모두 완벽해도 이 class의 COCO 101점 AP는 91/101 ≈ 0.901을 넘지 못한다.
4. 말할 수 없다. AP50은 IoU 0.5에서 모든 score threshold에 걸친 순서의 품질이고, F1은 score threshold 하나와 IoU threshold 하나에서의 값이다. §5.2의 detector는 AP50 0.893인데 F1이 threshold에 따라 0.66~0.86이었다. 비교하려면 두 모델을 같은 test set에서 같은 지표로 다시 재야 한다. AP라면 IoU threshold·interpolation·평균 방식을 맞추고, F1이라면 같은 IoU threshold에서 validation으로 같은 규칙에 따라 고른 score threshold를 쓴다.
5. recall threshold 101곳, 정답이 있는 class, IoU threshold 0.5~0.95의 10개에 걸쳐 interpolated precision을 평균한 값이다. 모든 크기의 물체를, (이미지, class)마다 score 상위 100개의 예측으로 잰다. 이름은 AP지만 class 평균이므로 mAP이기도 하다. 이 책은 AP@[.5:.95]로 쓴다.

</details>

## 더 읽을거리

- [@COCO2026] `cocoeval.py`의 `evaluateImg`·`accumulate`·`summarize`는 이 장의 matching과 AP를 정하는 코드다. 직접 구현을 맞출 때 줄 단위로 비교할 수 있다.
- [@Russakovsky2015] §4.3은 detection 평가의 matching 절차와 작은 물체의 IoU threshold를 다룬다.
- [@Hoiem2012] detector의 FP를 종류별로 나누고, 한 종류를 없앨 때 AP가 얼마나 오르는지로 진단하는 방법을 보인다.
- [@Lin2014] COCO dataset의 구성과 crowd 영역의 label을 설명한다.
- [@Everingham2010] PASCAL VOC benchmark와 평가 절차를 소개한 논문이다.
- [@Girshick2018] Detectron의 `voc_eval.py`는 VOC 평가 절차의 Python 구현으로, 11점 AP와 all-point AP를 함께 담고 있다.
