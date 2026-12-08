# 6.9 label: 형식·품질·생산

> **수준** L3 · **선수** [3.6 평가 설계의 기본](../part03-ml-basics/03-06-evaluation-design.md), [6.6 detection 평가: 예측-정답 matching과 AP·mAP](06-06-detection-evaluation.md), [6.7 image segmentation](06-07-segmentation.md) · **이 장의 질문** box·polygon·mask 라벨은 어떻게 다르고 COCO 형식은 무엇인가? 라벨은 어떤 절차로 만들고 검수하나? 라벨 오류는 학습과 평가에 어떤 영향을 주나?

## 한눈에

- 같은 물체의 label(라벨)을 bounding box(경계 상자)는 숫자 4개, polygon(다각형)은 꼭짓점 좌표, mask(마스크)는 픽셀마다 참·거짓으로 적는다. polygon은 픽셀 중심이 안에 드는지로 mask가 되고, mask는 그 픽셀을 모두 품는 가장 작은 box가 되지만, box에서 모양을 되살릴 수는 없다. 만드는 비용도 다르다. 한 연구에서 extreme clicking은 box 하나에 7.0초였고, 그 연구가 기준으로 인용한 box 그리기 절차는 34.5초였다. SAM을 넣은 도구에서는 모델을 다시 학습해 갈수록 mask 하나의 시간이 34초에서 14초로 줄었다.
- COCO 형식은 JSON 파일 하나에 `images`·`annotations`·`categories` 세 목록을 두고, annotation마다 `bbox`(`[x, y, w, h]`)·`area`·`iscrowd`·`segmentation`을 적는다. segmentation(분할)은 polygon 목록이거나 run-length encoding(RLE, 런 길이 부호화)이다. cocoapi의 RLE는 mask를 column 순서로 펴서 0의 길이부터 번갈아 적는다. category id는 0부터 이어지는 번호가 아닐 수 있어 읽을 때 class(클래스) 번호로 바꾼다.
- label의 품질은 labeling guideline(라벨링 지침)과 사람 사이의 일치로 관리한다. class label은 Cohen's kappa(코헨 카파)로, box는 두 사람이 그린 box의 intersection over union(IoU)으로 일치를 잰다. PASCAL VOC는 정답 box가 부정확한 것을 감안해 IoU threshold(임곗값)를 일부러 0.5로 낮게 잡았다.
- 정답을 그대로 낸 예측도 평가 label이 틀리면 점수가 깎인다. 합성 도형 test에서 평가 label의 정답 30%에 오류를 심으면, IoU 0.5에서 잰 average precision(AP, 평균 정밀도)인 AP50이 빠뜨리기 0.733, class 바꾸기 0.512, 두 번 적기 0.767이었다. class를 바꾸면 그 물체가 한 class에서는 false positive(FP, 거짓 양성), 다른 class에서는 false negative(FN, 거짓 음성)가 되어 두 번 깎인다.
- 학습 label의 오류는 다르게 작용한다. 정답을 빠뜨리면 그 물체 위의 anchor가 배경으로 배정되고, box를 흔들면 위치 target이 흔들린다. 6.5장의 detector(검출기)를 학습 label만 바꿔 학습하면, 물체의 30%를 빠뜨린 label에서는 AP50이 평균 0.893에서 0.868로 조금 낮아졌지만 score가 전체로 낮아져 score 0.5 이상의 recall(재현율)은 0.720에서 0.236으로 떨어졌다. box를 ±3픽셀 흔든 label에서는 AP75가 0.542에서 0.348로 깎였다. label은 guideline → 시범 → labeling → 검수 → 버전 관리의 순서로 만들고, 모델이 먼저 그린 label을 사람이 고치게 하면 빨라지지만 그 모델의 실수가 정답에 남을 수 있다.

## 1. box·polygon·mask

### 1.1 세 형식이 담는 것

[1.2장 §5](../part01-big-picture/01-02-naming-axes.md#5-task별-출력-classificationdetectionsegmentation)에서 object detection(객체 검출)은 box를, segmentation은 mask를 낸다고 했다. 모델이 내는 것과 같은 꼴의 정답이 있어야 그 모델을 학습하고 평가할 수 있다. 그래서 label의 형식은 task(과제)를 따른다. 물체 하나의 label을 적는 방법은 세 가지다.

| 형식 | 적는 것 | 물체 하나의 크기 | 담지 못하는 것 |
|---|---|---|---|
| box | 사각형의 좌표 4개 | 숫자 4개 | 사각형 안에서 물체가 차지하는 모양 |
| polygon | 경계를 따라 찍은 꼭짓점 $P$개 | 숫자 $2P$개 | 꼭짓점 사이의 곡선 |
| mask | 픽셀마다 물체인지 | 픽셀 $H \times W$칸 | 픽셀보다 작은 경계 |

box를 적는 세 가지 표기(`xyxy`·`xywh`·`cxcywh`)는 [6.5장 §1.2](06-05-detection-classic.md#12-box를-적는-세-방식)에서 보았다. PASCAL VOC는 물체마다 class와, 이미지에 보이는 물체의 범위를 감싸는 축 정렬 box를 적었다 [@Everingham2010]. VOC 논문은 축 정렬 box가 타협이라고 쓴다. 가로로 선 버스처럼 box에 잘 맞는 class도 있지만, 팔을 벌린 사람이나 의자처럼 box 모양이 아닌 물체, 이륙하는 비행기처럼 축과 어긋난 물체에는 잘 맞지 않는다 [@Everingham2010]. 대신 비교적 빨리 적을 수 있다 [@Everingham2010].

polygon은 물체의 경계를 따라 꼭짓점을 찍고 이웃한 꼭짓점을 직선으로 이은 도형이다. cocoapi는 polygon을 `[[x1, y1, x2, y2, …], [x1, y1, …], …]`처럼 좌표를 한 줄로 늘어놓은 목록의 목록으로 저장한다 [@COCO2026]. 목록이 둘 이상이면 여러 부분으로 이루어진 물체 하나이고(예: 가려져서 조각나 보이는 물체), cocoapi는 이 조각들을 하나의 mask로 합친다 [@COCO2026]. mask는 [6.7장 §1.1](06-07-segmentation.md#11-세-출력-tensor)의 `(H, W)` bool이다.

세 형식 사이의 변환은 polygon → mask → box 방향으로는 정해진 규칙으로 할 수 있지만, 그때마다 정보가 줄어든다. polygon은 픽셀마다 안에 드는지를 판정해 mask가 된다. 이 일을 rasterize(래스터화)라 한다. mask는 True 픽셀을 모두 품는 가장 작은 box가 된다. 반대로 box에서는 사각형 말고 다른 모양을 되살릴 수 없다. mask에서 polygon을 얻으려면 경계 픽셀을 따라가며 꼭짓점을 골라야 하고, 꼭짓점 수만큼 모양을 근사한다. 그래서 dataset(데이터셋)을 만들 때는 쓸 task 가운데 가장 자세한 형식으로 적어 두는 편이 나중에 덜 막힌다. mask label이 있으면 detection용 box를 코드로 만들 수 있지만, box label만 있으면 픽셀마다 정답을 주는 segmentation 학습에 쓸 mask 정답이 없다.

![같은 원의 box·polygon·mask](../figures/06-09-formats.svg)

그림: 반지름 6.3픽셀인 원 하나(점선)를 세 형식으로 적었다. box는 숫자 4개, 정 12각형 polygon은 꼭짓점 12개의 숫자 24개, mask는 16×16 격자 256칸 가운데 120칸이다. 이 원에서는 12각형을 rasterize한 칸(옅은 색)이 mask와 같았다.

### 1.2 만드는 데 드는 시간

세 형식은 사람이 적는 데 드는 시간도 다르다. 이 시간은 작업 도구, 작업자의 숙련, 품질 기준, 한 이미지의 물체 수에 따라 크게 달라진다. 아래 값은 연구마다 조건이 다르므로 한 줄로 세워 비교하지 않고, 같은 연구 안의 비교로만 읽는다.

**box 그리기.** Papadopoulos 등은 ILSVRC의 box annotation에 쓴 Su 등의 Amazon Mechanical Turk(AMT) 절차를 기준으로 삼는다. AMT는 작업을 올려 두면 사용자들이 돈을 받고 처리하는 온라인 플랫폼이다 [@Russakovsky2015]. 그들이 인용한 Su 등의 중앙값은 box 하나 그리기 25.5초, 품질 검증 9.0초, 같은 class의 다른 물체가 남았는지 확인 7.8초다 [@Papadopoulos2017]. 이미지와 class마다 물체 하나만 다루는 자기 설정에서는 25.5 + 9.0 = 34.5초를 box 하나의 기준 시간으로 쓰고, 다시 그리는 경우까지 넣으면 중앙값이 55초, 평균이 117초라 34.5초는 보수적 추정이라고 쓴다 [@Papadopoulos2017]. 이 값들은 Papadopoulos 등이 Su 등의 측정을 인용한 값이다. Papadopoulos 등은 box 시간이 더 짧다고 보고한 연구들이 물체에 꼭 맞지 않는 낮은 품질의 box를 목표로 한다고 본다 [@Papadopoulos2017].

**extreme clicking.** 같은 논문은 작업자에게 보이는 물체 부분의 가장 위·아래·왼쪽·오른쪽 네 점을 클릭하게 하고, 그 네 점에서 box 좌표를 얻는다 [@Papadopoulos2017]. PASCAL VOC 2007 trainval 5,011장을 AMT로 적었을 때 box 하나에 7.0초로, 기준 34.5초보다 5배 쌌다 [@Papadopoulos2017]. 이렇게 얻은 box로 학습한 Fast R-CNN은 VOC 정답 box로 학습한 것과 성능이 같았다 [@Papadopoulos2017].

**그리기와 확인하기.** Russakovsky 등(CVPR 2015)은 ILSVRC detection label로 만든 예제를 AMT 작업자에게 보여 주고 사람 작업마다 시간을 쟀다. 새 box 그리기는 중앙값 10.21초, 「이 box 안에 class C가 있나」를 확인하는 일은 5.89초였다 [@Russakovsky2015b]. 같은 연구에서 box를 확인하는 일이 그리는 일보다 짧았다. 이 차이가 §6.2의 검수 설계와 §6.3의 model-assisted labeling(모델 보조 라벨링)을 받친다.

**polygon과 mask.** COCO의 instance segmentation(인스턴스 분할)은 물체 1,000개에 작업자 시간으로 22시간이 넘게 드는 작업이었다 [@Lin2014]. Papadopoulos 등은 이것을 물체 하나에 79초로 적는다 [@Papadopoulos2017]. 22시간 × 3,600초 ÷ 1,000 = 79.2초와 같은 값이다. SAM 논문의 첫 labeling 단계에서는 SAM 기반 도구로 mask를 만들며 SAM을 다시 학습했고, 그동안 mask 하나의 평균 시간이 34초에서 14초로 줄었다(과정은 [§6.3](#63-model-assisted-labeling)) [@Kirillov2023]. Kirillov 등은 14초가 COCO의 mask annotation보다 6.5배 빠르다고 쓰지만, 기준으로 삼은 COCO 시간은 적지 않았다 [@Kirillov2023]. 그 시간을 알 수 없으므로, 위의 79초로 셈한 79 ÷ 14 ≈ 5.6배와 6.5배를 같은 비교로 읽지 않는다.

정리하면 Papadopoulos 등이 모은 값으로는 box가 polygon·mask보다 훨씬 싸고, 같은 연구 안에서 재면 그리는 것보다 확인하는 것이 쌌으며, 모델 보조 도구에서는 모델이 좋아질수록 사람의 시간이 줄었다. 다만 숫자 자체는 그 연구의 도구와 데이터에서 잰 것이다.

### 1.3 직접 구현: 세 형식 사이를 바꾸기

polygon → mask, mask → box, polygon의 넓이를 직접 짠다. 판정 규칙은 [6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)의 합성 도형과 같이 픽셀 중심 $(j + 0.5, i + 0.5)$로 한다. 픽셀 중심에서 오른쪽으로 반직선을 그어 polygon의 변과 몇 번 만나는지 세고, 홀수면 안, 짝수면 밖이다. 이 판정을 even-odd rule이라 한다. polygon의 넓이는 꼭짓점 $(x_k, y_k)$, $k = 1, \dots, P$로 바로 구한다.

$$A = \frac{1}{2} \left| \sum_{k=1}^{P} (x_k y_{k+1} - x_{k+1} y_k) \right|$$

$(x_{P+1}, y_{P+1})$은 첫 꼭짓점 $(x_1, y_1)$이다. 이 식을 shoelace 공식이라 부른다.

```python
import torch

def rasterize(poly, h, w):                               # poly: 꼭짓점 [(x, y), …] → (h, w) bool
    px = torch.arange(w)[None, :] + 0.5                  # 픽셀 중심의 x (1, w)
    py = torch.arange(h)[:, None] + 0.5                  # 픽셀 중심의 y (h, 1)
    inside = torch.zeros(h, w, dtype=torch.bool)
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if y1 != y2:                                     # 수평 변은 건너뛴다
            x_at = x1 + (py - y1) * (x2 - x1) / (y2 - y1)    # 픽셀 중심 높이에서 변의 x
            inside ^= ((y1 > py) != (y2 > py)) & (px < x_at)  # 오른쪽 반직선과 만나면 안팎이 바뀐다
    return inside

poly = [(1.0, 1.0), (7.0, 2.0), (4.0, 6.0)]              # 삼각형 polygon
m = rasterize(poly, 8, 8)
area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))) / 2
rows, cols = m.any(1).nonzero()[:, 0], m.any(0).nonzero()[:, 0]
print(m.int())
print("shoelace 넓이", area, "· 픽셀 수", int(m.sum()))
print("mask의 box", [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1])
```

```text
tensor([[0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int32)
shoelace 넓이 13.5 · 픽셀 수 14
mask의 box [1, 1, 7, 5]
```

`(y1 > py) != (y2 > py)`는 변의 두 끝이 픽셀 중심 높이의 위아래로 갈라질 때만 참이다. 그래서 꼭짓점이 정확히 그 높이에 있을 때, 경계가 그 점을 지나 위아래로 이어지면 붙은 두 변 가운데 하나에서만 세고, 뾰족한 끝이면 0번이나 2번 세어 안팎 판정이 바뀌지 않는다. 결과에서 두 가지를 읽는다. 넓이 13.5인 삼각형이 픽셀 14개가 되었다. 픽셀 수는 경계를 픽셀 단위로 반올림한 값이라 작은 도형일수록 넓이와 더 어긋난다. 그리고 polygon 꼭짓점의 범위는 $y$ = 1~6인데 mask의 box는 $y$ = 1~5다. 꼭짓점 (4, 6) 근처의 뾰족한 끝은 $y = 5.5$ 높이에서 $x$ = 3.7~4.375에 걸쳐 있어, 그 줄의 어느 픽셀 중심(3.5와 4.5)도 덮지 못했다. 같은 물체라도 polygon 좌표에서 바로 구한 box와 rasterize한 mask에서 구한 box가 다를 수 있다. 이 부의 합성 도형은 box를 보이는 mask의 경계 box로 정했으므로([6.4장 §2.4](06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)), 이 장의 코드도 mask에서 box를 구한다.

곡선은 polygon으로 근사한다. 반지름 5.3픽셀인 원에 내접하는 정 $n$각형을 rasterize해 원의 mask와 비교한다.

```python
import math
import torch

def rasterize(poly, h, w):
    px, py = torch.arange(w)[None, :] + 0.5, torch.arange(h)[:, None] + 0.5
    inside = torch.zeros(h, w, dtype=torch.bool)
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if y1 != y2:
            inside ^= ((y1 > py) != (y2 > py)) & (px < x1 + (py - y1) * (x2 - x1) / (y2 - y1))
    return inside

r, cx, cy = 5.3, 8.0, 8.0                                # 원 하나
x, y = torch.arange(16)[None, :] + 0.5, torch.arange(16)[:, None] + 0.5
disk = (x - cx) ** 2 + (y - cy) ** 2 <= r * r            # 픽셀 중심이 원 안인 mask
for n in (6, 8, 16, 32):                                 # 원에 내접하는 정 n각형
    poly = [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    m = rasterize(poly, 16, 16)
    iou = (m & disk).sum() / (m | disk).sum()
    print(f"{n:2d}각형: 숫자 {2 * n:2d}개, 픽셀 {int(m.sum())} / 원 {int(disk.sum())}, mask IoU {iou:.4f}")
```

```text
 6각형: 숫자 12개, 픽셀 76 / 원 88, mask IoU 0.8636
 8각형: 숫자 16개, 픽셀 80 / 원 88, mask IoU 0.9091
16각형: 숫자 32개, 픽셀 88 / 원 88, mask IoU 1.0000
32각형: 숫자 64개, 픽셀 88 / 원 88, mask IoU 1.0000
```

꼭짓점이 6개면 원과의 mask IoU가 0.864이고, 16개부터는 이 해상도에서 픽셀이 원과 같아졌다. 꼭짓점을 더 찍을수록 정확하지만 사람이 클릭해야 할 점도 늘어난다. polygon과 곡선 사이의 틈이 픽셀보다 훨씬 좁아지면 그 틈에 드는 픽셀 중심이 드물어져, 꼭짓점을 더 찍어도 mask가 거의 바뀌지 않는다.

예제 폴더의 [`formats.py`](../code/part06/06-09-labels/README.md)는 같은 함수를 더 많은 도형에 건다. 생성 규칙과 같은 방식으로 뽑은(반지름 $r \sim U(3, 12)$) 정사각형과 삼각형 5,000개씩을 꼭짓점 polygon으로 rasterize하면, `shapes.py`가 픽셀 중심으로 판정한 mask와 다른 픽셀이 두 도형 모두 0개였다. 같은 방식으로 뽑은 원 1,000개를 정 $n$각형으로 근사하면 mask IoU 평균이 8각형 0.9003, 16각형 0.9746, 32각형 0.9933, 64각형 0.9982였다. 삼각형에서 픽셀 수와 shoelace 넓이의 상대 차이는 $r$이 3~6일 때 평균 6.7%(최대 35.4%), 9~12일 때 평균 2.8%(최대 10.2%)였다. train 4,000장의 보이는 mask 14,004개에서 mask → box를 다시 구하면 데이터의 box와 14,004개 모두 같았다.

> **표준과 관례** polygon을 mask로 바꾸는 규칙은 구현마다 다르다. cocoapi는 0부터 세는 좌표를 쓰고 box `[0 0 1 1]`이 첫 픽셀 하나를 덮는다 [@COCO2026]. 이것은 이 책의 픽셀 경계 좌표와 같다. 그러나 cocoapi의 polygon → mask(`rleFrPoly`)는 좌표를 5배로 늘려 경계를 따라 촘촘한 점을 찍은 뒤, 열마다 경계가 지나는 위치만 남겨 원래 해상도로 줄인다 [@COCO2026]. 이 장의 픽셀 중심 even-odd와 알고리즘이 다르므로, 같은 polygon에서 경계 픽셀이 다를 수 있다. 다른 도구의 mask와 이 책의 mask를 비교할 때는 변환 규칙부터 맞춘다.

> **핵심** box는 숫자 4개, polygon은 꼭짓점, mask는 픽셀이다. polygon → mask → box 방향으로는 코드로 바꿀 수 있지만 거꾸로는 모양을 잃는다. 같은 물체라도 변환 규칙에 따라 경계 픽셀과 box가 달라질 수 있다.

## 2. COCO 형식

### 2.1 파일 하나에 세 목록

COCO의 annotation은 JSON 파일이고, cocoapi의 `coco.py`는 이 파일을 `json.load`로 읽는다 [@COCO2026]. 아래 설명은 cocoapi의 코드가 읽는 필드를 기준으로 한다. `coco.py`는 파일의 `images`·`annotations`·`categories` 세 목록을 각 항목의 `id`로 색인하고, annotation을 `image_id`와 `category_id`로 이미지와 category에 잇는다 [@COCO2026].

| 필드 | 담는 것 | cocoapi가 쓰는 곳 |
|---|---|---|
| `images[].id`·`height`·`width` | 이미지 번호와 크기 | annotation을 이미지에 잇고, segmentation을 mask로 풀 때 크기를 정한다 [@COCO2026] |
| `categories[].id`·`name` | category 번호와 이름 | annotation의 `category_id`가 가리킨다(§2.2) |
| `annotations[].bbox` | `[x, y, w, h]` | box는 이 네 값으로 읽는다 [@COCO2026] |
| `annotations[].area` | 넓이 값(`bbox`와 따로 적는다) | 평가에서 small·medium·large를 가를 때 쓴다 [@COCO2026] |
| `annotations[].iscrowd` | crowd 영역인지 | 평가에서 ignore로 다룬다 [@COCO2026] |
| `annotations[].segmentation` | polygon 목록 또는 RLE | `annToRLE`가 어느 쪽이든 RLE로 바꾼다 [@COCO2026] |

box는 `xyxy`가 아니라 `xywh`다. 이 책의 코드처럼 `xyxy`로 계산하는 쪽은 읽을 때 $x_2 = x + w$, $y_2 = y + h$로 바꾼다.

```python
ann = {"id": 7, "image_id": 3, "category_id": 5, "bbox": [12.0, 5.0, 20.0, 8.0],
       "area": 131, "iscrowd": 0}                        # COCO annotation 하나(segmentation은 생략)
x, y, w, h = ann["bbox"]
print("xywh", ann["bbox"], "→ xyxy", [x, y, x + w, y + h], "· bbox 넓이", w * h, "· area", ann["area"])

categories = [{"id": 1, "name": "정사각형"}, {"id": 5, "name": "원"}, {"id": 9, "name": "삼각형"}]
to_index = {c["id"]: i for i, c in enumerate(sorted(categories, key=lambda c: c["id"]))}
to_id = {i: cid for cid, i in to_index.items()}
print("category id → class index", to_index)
print("이 annotation의 class index", to_index[ann["category_id"]], "· 모델 출력 2를 다시 id로", to_id[2])
```

```text
xywh [12.0, 5.0, 20.0, 8.0] → xyxy [12.0, 5.0, 32.0, 13.0] · bbox 넓이 160.0 · area 131
category id → class index {1: 0, 5: 1, 9: 2}
이 annotation의 class index 1 · 모델 출력 2를 다시 id로 9
```

이 예에서 `area`는 131이고 box 넓이는 160이다. 둘은 다른 값이다. 평가 코드는 small·medium·large([6.6장 §4.2](06-06-detection-evaluation.md#42-coco-요약의-다른-설정))를 고를 때 box 넓이를 다시 계산하지 않고 이 필드를 그대로 쓴다 [@COCO2026]. 6.6장이 정답 box의 가로·세로로 든 넓이 예는 `area`가 box 넓이와 같을 때의 셈이다. Detectron은 이 필드를 segmentation 넓이로 다룬다 [@Girshick2018]. 모델의 예측 파일을 읽을 때 cocoapi는 box 결과에는 `area` = $w \times h$를 넣고 [@COCO2026], segmentation 결과에는 mask의 넓이를 넣는다 [@COCO2026]. 이 장의 코드처럼 `area`에 mask 픽셀 수를 적으면, `area`를 box 넓이로 나눈 값은 [6.8장 §1.3](06-08-segmentation-evaluation.md#13-box-iou와-mask-iou는-다르다)에서 box를 꽉 채운 mask의 mask IoU로 본 값과 같은 양이다. 정답 mask가 box 안에 들어가기 때문이다. 그래서 합성 도형 test에서 삼각형의 `area`는 box 넓이의 절반쯤(그 표의 0.543)이다.

`iscrowd`는 물체를 하나씩 나누지 않은 영역이다. COCO는 한 이미지에 같은 category의 물체가 10개 이하면 하나씩 segment했고, 그보다 많으면 10~15개를 segment한 뒤 나머지를 하나의 crowd 영역으로 표시했다 [@Lin2014]. 빽빽한 사람 무리나 바나나를 실은 트럭이 그 예다 [@Lin2014]. crowd 영역은 물체마다 polygon을 그리는 대신 그 category에 속하는 픽셀을 모두 칠해 만든다 [@Lin2014]. 평가에서 crowd가 어떻게 무시되는지는 [6.6장 §1.4](06-06-detection-evaluation.md#14-voc의-matching-규칙)의 「표준과 관례」에서 보았다.

### 2.2 category id와 class index

모델은 class를 0부터 이어지는 번호로 낸다. classification(분류) head의 출력 칸 번호이기 때문이다. COCO 파일의 category id는 그럴 필요가 없다. cocoapi는 category의 `id` 값을 그대로 쓰고, 그것이 0부터 이어진다고 가정하지 않는다 [@COCO2026]. 실제로 COCO의 category id는 비어 있는 번호가 있다. torchvision의 COCO category 목록은 91칸이고 0번이 배경(`__background__`)이며, 1~90번 가운데 10칸이 「N/A」라 실제 class 80개가 1~90 사이에 띄엄띄엄 놓인다 [@Torchvision2026c]. Detectron은 파일을 읽을 때 category id를 순서대로 1부터 이어지는 class 번호로 바꾸는 `dict`와 그 반대 `dict`를 만들고, 0번은 배경으로 둔다 [@Girshick2018].

위 코드의 `to_index`와 `to_id`도 같은 역할의 두 `dict`다. 다만 위 코드는 배경 class가 없는 head를 가정해 0부터 세고, Detectron은 0을 배경에 두어 1부터 센다. 학습할 때는 category id를 class index로 바꾸고, 예측을 COCO 형식으로 내보낼 때는 class index를 다시 category id로 바꾼다. 읽을 때 바꾸기를 빠뜨리면 category id가 head의 출력 칸 수와 같거나 큰 경우에는 cross-entropy(교차 엔트로피)가 오류를 내지만(class index는 0부터라 출력이 3칸이면 2까지다), 그보다 작은 id는 오류 없이 엉뚱한 class로 학습된다. 내보낼 때 되돌리기를 빠뜨리면 예측이 다른 category id로 적힌다. 오류 메시지가 나지 않는 경우가 있으므로 처음 읽은 몇 개의 annotation을 이름과 함께 출력해 확인한다.

### 2.3 RLE: mask를 길이 목록으로

mask를 그대로 저장하면 물체 하나에 $H \times W$칸이 든다. 대부분의 칸은 0이고, 1인 칸은 몇 덩어리로 모여 있다. run-length encoding(RLE)은 값이 같은 칸이 이어진 구간(run)마다 길이만 적는다. cocoapi의 RLE는 mask를 한 줄로 편 뒤 값이 같은 구간으로 나누고 구간마다 길이만 저장한다 [@COCO2026]. 약속이 둘 있다.

- **column 순서.** cocoapi의 mask API는 mask를 column 순서(열 우선)의 배열로 받는다 [@COCO2026]. 첫 열을 위에서 아래로, 그다음 열을 위에서 아래로 편다. PyTorch와 NumPy의 기본인 행 순서와 다르다.
- **0의 run부터.** 홀수 번째 count(1부터 셀 때)는 언제나 0의 길이다. 그래서 mask가 1로 시작하면 첫 count가 0이다 [@COCO2026]. `maskApi.c`의 `rleEncode`는 직전 값을 0으로 두고 시작해, 값이 바뀔 때마다 그때까지의 길이를 적는다 [@COCO2026].

cocoapi 주석의 예는 $M = [0\ 0\ 1\ 1\ 1\ 0\ 1]$의 counts가 [2 3 1 1]이고 [@COCO2026], $M = [1\ 1\ 1\ 1\ 1\ 1\ 0]$의 counts가 [0 6 1]이다 [@COCO2026]. 같은 규칙을 짜서 확인한다.

```python
import torch

def rle_encode(m):                                       # (h, w) bool → counts
    flat = m.t().reshape(-1).int()                       # 전치 뒤 행 순서 = 원래 mask의 column 순서
    edges = [0] + ((flat[1:] != flat[:-1]).nonzero()[:, 0] + 1).tolist() + [len(flat)]
    counts = [b - a for a, b in zip(edges[:-1], edges[1:])]
    return counts if flat[0] == 0 else [0] + counts      # 첫 count는 언제나 0의 길이

def rle_decode(counts, h, w):
    vals = torch.arange(len(counts)) % 2                 # 0, 1, 0, 1, …
    return torch.repeat_interleave(vals, torch.tensor(counts)).bool().reshape(w, h).t()

print(rle_encode(torch.tensor([[0], [0], [1], [1], [1], [0], [1]], dtype=torch.bool)))   # 7 × 1 mask
print(rle_encode(torch.tensor([[1], [1], [1], [1], [1], [1], [0]], dtype=torch.bool)))
m = torch.tensor([[0, 1, 1],
                  [0, 0, 1]], dtype=torch.bool)
c = rle_encode(m)
print("2 × 3 mask:", c, "· 넓이", sum(c[1::2]), "· 되돌리기", torch.equal(rle_decode(c, 2, 3), m))
print("행 순서로 잘못 펴면:", rle_encode(m.t().contiguous()))
```

```text
[2, 3, 1, 1]
[0, 6, 1]
2 × 3 mask: [2, 1, 1, 2] · 넓이 3 · 되돌리기 True
행 순서로 잘못 펴면: [1, 2, 2, 1]
```

2×3 mask를 열마다 위에서 아래로 펴면 0, 0 | 1, 0 | 1, 1이라 counts가 [2, 1, 1, 2]다. 행 순서로 펴면 0, 1, 1, 0, 0, 1이 되어 [1, 2, 2, 1]이라는 다른 목록이 나온다. 이 목록을 cocoapi에 넘기면 오류 없이 엉뚱한 mask가 된다. 넓이는 1의 run, 곧 짝수 번째 count(0부터 세면 홀수 위치)를 더한 값이다. cocoapi의 `rleArea`도 이렇게 센다 [@COCO2026]. box도 mask를 풀지 않고 구한다. cocoapi의 `rleToBbox`는 누적 위치 $t$에서 $y = t \bmod h$, $x = (t - y)/h$로 좌표를 얻고 결과를 `xywh`로 낸다 [@COCO2026]. RLE의 `size`는 `[h, w]`로 높이가 먼저다 [@COCO2026].

RLE가 얼마나 줄이는지는 mask의 모양에 달렸다. cocoapi 주석은 RLE의 크기가 mask의 경계 수에 비례해 단순한 모양이면 물체 픽셀 수 $n$에 대해 $O(\sqrt{n})$이라고 쓴다 [@COCO2026]. 넓이·합집합·교집합 같은 연산도 mask를 풀지 않고 RLE에서 바로, RLE 크기에 비례하는 시간으로 계산할 수 있다 [@COCO2026]. cocoapi는 counts를 정수 목록으로 두지 않고 글자 하나에 6비트를 담는 문자열로 한 번 더 압축하며 [@COCO2026], 네 번째 count부터는 두 칸 앞 count와의 차이를 저장한다 [@COCO2026]. 이 압축 문자열은 「압축한 RLE」, 정수 목록은 「압축하지 않은 RLE」이고, `coco.py`는 counts가 목록이면 압축하지 않은 RLE로 읽는다 [@COCO2026].

### 2.4 직접 구현: 합성 도형을 COCO로 쓰고 읽기

예제 폴더의 [`coco_io.py`](../code/part06/06-09-labels/README.md)는 합성 도형 test 500장을 COCO 꼴의 dict로 바꿔 JSON 문자열로 쓰고, 다시 읽어 원래 tensor(텐서)와 비교한다. 물체마다 `bbox`는 mask의 경계 box를 `xywh`로, `area`는 mask의 픽셀 수로, `segmentation`은 압축하지 않은 RLE로 적는다. 이 데이터의 정답은 처음부터 픽셀 mask라, polygon으로 바꾸면 §1.1의 근사가 끼고 RLE는 mask를 그대로 되돌린다.

| 확인 | 결과 |
|---|---|
| 쓰고 읽은 box·class·mask가 원래와 같은가 | 이미지 500장, annotation 1,828개 모두 같다 |
| category id를 [1, 5, 9]처럼 띄엄띄엄 주어도 같은가 | 모두 같다 |
| RLE에서 센 넓이 = mask의 픽셀 수 | 1,828개 모두 같다 |
| RLE에서 구한 box = mask의 box | 1,828개 모두 같다 |
| 물체 하나의 counts 길이 | 평균 30.3개(최대 83개). 픽셀 수는 평균 166.2개, mask는 64×64 = 4,096칸 |

물체 하나에 4,096칸 대신 정수 30개쯤이면 된다. 이 test의 물체는 평균 14.3열에 걸치고 걸친 열마다 1의 run이 거의 하나씩(평균 1.02개)이라, counts 길이가 열 수의 두 배쯤이 된다. 압축하지 않은 RLE를 담은 이 JSON은 521,000바이트였다.

> **주의** 다른 도구의 COCO 파일을 읽을 때 자주 틀리는 곳은 셋이다. box가 `xywh`라는 것, RLE가 column 순서라는 것, category id가 이어진 번호가 아니라는 것이다. 셋 모두 틀려도 오류가 나지 않을 수 있다. 읽은 label을 몇 장 그려 원래 이미지와 겹쳐 보는 것이 가장 빠른 확인이다. Detectron은 점이 3개보다 적은 polygon 조각을 읽을 때 버린다 [@Girshick2018]. 꼭짓점 두 개로는 넓이가 있는 도형이 되지 않기 때문이다.

> **핵심** COCO 형식은 `images`·`annotations`·`categories`를 id로 잇는다. `bbox`는 `xywh`, `area`는 평가가 크기 구간을 가를 때 쓰는 넓이(box 넓이를 다시 계산하지 않는다), segmentation은 polygon 목록이나 RLE다. RLE는 column 순서로 편 mask의 run 길이를 0의 run부터 적는다.

## 3. label 품질: 기준과 일치도

### 3.1 labeling guideline

[1.3장 §2.3](../part01-big-picture/01-03-model-lifecycle.md#23-labeling-정답을-붙인다)에서 사람마다 기준을 다르게 보면 label이 흔들리므로 기준을 글로 정해 둔다고 했다. 그 문서를 labeling guideline이라 한다. annotation guideline이라고도 부른다. 이미지 label의 guideline은 「무엇이 물체인가」와 「어떻게 적는가」를 정한다.

PASCAL VOC 2007은 annotation 절차를 세 목표로 설계했다. 일관되게(class 정의, box를 놓는 법, 시점과 잘림의 정의), 정확하게(오류가 적게), 빠짐없이(모든 물체를 label)다 [@Everingham2010]. 일관성을 위해 모든 annotation을 한 곳에 모인 작업자들이 자세히 논의한 guideline에 따라 했고, 그 guideline은 무엇을 label할지, 자세와 box를 어떻게 적을지, 가림, 받아들일 화질, 옷·진흙·눈, 투명한 물체, 거울과 그림 속 물체를 다룬다 [@Everingham2010]. VOC 저자들은 훈련받지 않았거나 흩어져 있는 작업자에게 맡기는 방식으로는 일관성을 지키기 매우 어렵다고 본다 [@Everingham2010].

guideline이 답해야 할 질문을 정리하면 다음과 같다. 오른쪽 칸은 각 dataset이 택한 답의 예다.

| 질문 | dataset의 예 |
|---|---|
| box를 얼마나 꼭 맞게 그리나 | ILSVRC: 물체의 보이는 부분을 모두 품는 box 가운데 가장 작은 것 [@Russakovsky2015] |
| 모든 물체를 적어야 하나 | ILSVRC: 모든 물체에 box가 있어야 한다(coverage) [@Russakovsky2015] |
| 이미지 밖으로 잘린 물체는 | VOC: box가 물체 전체 범위와 맞지 않으면 truncated로 표시한다 [@Everingham2010] |
| 많이 가려진 물체는 | VOC2008부터 occluded로 표시한다 [@Everingham2010] |
| 알아보기 어려운 물체는 | VOC: 작거나 화질이 나쁘거나 맥락이 있어야 알아볼 수 있으면 difficult로 표시하고 평가에서 뺀다 [@Everingham2010] |
| 물체가 너무 많이 몰려 있으면 | COCO: 10~15개를 segment한 뒤 나머지는 crowd 영역 하나로 [@Lin2014] |

ILSVRC 논문은 coverage가 중요한 까닭을 학습 알고리즘에 무엇이 물체가 아닌지를 확실히 알려 주기 때문이라고 쓴다 [@Russakovsky2015]. label하지 않고 빠뜨린 물체는 「여기는 배경이다」라는 label이 된다. §5에서 이것을 잰다. VOC의 difficult는 크기만으로 정하지 않고 class에 대한 확신, 크기, 가림 정도, 흔들림 같은 촬영 요인, 맥락이 필요한지를 함께 본다 [@Everingham2010]. 일관성을 위해 difficult 표시는 주최자 한 명이 붙였다 [@Everingham2010].

guideline의 문장은 예시로 받쳐야 한다. Russakovsky 등(CVPR 2015)은 box가 좋은 검출인지를 예·아니오로 판단하도록 작업자를 훈련하기가 어렵고 이것이 사람 오류의 주원인이었다고 쓴다 [@Russakovsky2015b]. 「물체가 box의 절반 넘게 차지한다」 같은 안내는 코르크따개처럼 box에 꼭 맞아도 box의 작은 부분만 차지하는 물체 때문에 작업자를 헷갈리게 했다 [@Russakovsky2015b]. 경계에 걸린 사례를 그림으로 모아 guideline에 넣어 두면 이런 혼동이 줄어든다.

> **현업 사례** 제품 사진에서 흠집을 찾는 detector의 guideline이라면 「몇 픽셀보다 작은 흠집도 box를 그리나」, 「이어진 긁힘 하나와 가까이 붙은 긁힘 둘을 어떻게 나누나」, 「반사광과 흠집이 헷갈리면 어떻게 표시하나」를 정해야 한다. 정하지 않으면 작업자마다 다르게 그리고, 그 차이가 모델의 학습 신호와 평가 점수에 그대로 들어간다. 애매한 사례를 그림으로 모아 guideline에 붙이고, 새 애매한 사례가 나오면 guideline을 고쳐 버전을 올린다.

### 3.2 사람끼리 얼마나 일치하나

guideline이 있어도 사람마다 label이 다르다. 사람 평가자들이 같은 labeling을 할 때 얼마나 일치하는지를 inter-annotator agreement(평가자 간 일치도)라 했다([3.6장 §3.1](../part03-ml-basics/03-06-evaluation-design.md#31-ground-truth도-틀릴-수-있다)). 일치를 재는 방법은 label의 형식을 따른다.

**class label.** 두 사람이 같은 이미지에 준 class를 비교하고, 우연 일치를 뺀 Cohen's kappa로 잰다. 계산은 [3.6장 §3.2](../part03-ml-basics/03-06-evaluation-design.md#32-일치-비율과-우연)에 있다. 물체가 있는지부터 갈릴 수 있다. COCO 논문은 전문가끼리도 이미지 자체가 모호하거나 category 정의를 다르게 봐서 물체가 있는지에 자주 의견이 갈렸다고 쓴다 [@Lin2014]. 같은 분석에서 AMT 작업자 8명이 찾은 것을 합치면 전문가 누구보다 recall이 높았다 [@Lin2014].

**box.** 두 사람이 같은 물체에 그린 box의 IoU로 잰다. Papadopoulos 등은 VOC 2007의 원래 정답 box와, 정답 segmentation에 꼭 맞춰 새로 만든 box를 비교했다. 두 전문가 annotation 사이의 일치는 class마다 IoU를 평균한 뒤 class 평균을 낸 mIoU로 88%였고, 원래 정답 box의 93%가 대응하는 box와 IoU 0.7을 넘었다 [@Papadopoulos2017]. 여기의 mIoU는 box 쌍의 IoU를 class마다 평균한 값으로, [6.8장 §2](06-08-segmentation-evaluation.md#2-class별-iou와-miou)의 픽셀 mIoU와 다른 양이다. 감을 잡도록 그들은 VOC 정답 box의 네 좌표를 각각 4픽셀씩 흔든 box도 원래 box와 mIoU 88%라고 덧붙인다 [@Papadopoulos2017]. VOC 사진 크기의 물체에서 잰 값이다.

**mask.** Kirillov 등은 앞선 연구가 annotator 사이의 mask 일치를 IoU 85~91%로 추정했다고 인용한다 [@Kirillov2023].

사람끼리의 IoU가 1이 아니라는 것은 평가 threshold와 이어진다. VOC는 정답 box가 부정확한 것, 특히 팔다리를 벌린 사람처럼 볼록하지 않은 물체의 box가 어느 정도 주관적인 것을 감안해 IoU threshold 50%를 일부러 낮게 잡았다 [@Everingham2010]. IoU 0.5의 유래는 [6.6장 §2.1](06-06-detection-evaluation.md#21-voc가-쓴-값)에서 보았다. 같은 픽셀 오차가 작은 물체의 IoU를 더 깎는 것도 [6.6장 §2.2](06-06-detection-evaluation.md#22-같은-픽셀-오차-다른-iou)에서 보았다. 이 부의 합성 도형처럼 물체가 작으면, 사람 사이의 차이만으로도 IoU 0.75 같은 높은 threshold에서 맞은 예측이 틀린 것이 될 수 있다.

검수를 거친 label이 얼마나 정확했는지 잰 예도 있다. ILSVRC의 box 시스템을 10개 category의 무작위 200장씩으로 평가했더니 이미지의 97.9%가 box로 빠짐없이 덮였다 [@Russakovsky2015]. 빠진 2.1%는 너무 작거나 경계가 흐리거나 그림자가 강한 어려운 경우였다 [@Russakovsky2015]. box의 99.2%가 정확했고, 정답과 IoU 50% 미만인 box는 없었다 [@Russakovsky2015].

> **핵심** guideline은 무엇이 물체이고 어떻게 적는지를 예시와 함께 정한다. 일치는 class는 kappa, box는 두 사람의 box IoU, mask는 mask IoU로 잰다. 사람끼리의 box도 IoU 1이 아니며, VOC는 이를 감안해 threshold를 0.5로 정했다.

## 4. 평가 label의 오류

### 4.1 box 좌표의 오차는 6.6장에서

label이 틀린 경우는 여럿이다. 물체를 빠뜨리거나, class를 잘못 적거나, 같은 물체를 두 번 적거나, box를 어긋나게 그린다. label에 섞인 이런 오류를 label noise(라벨 잡음)라 한다. 평가 label의 box가 어긋난 경우는 [6.6장 §2.4](06-06-detection-evaluation.md#24-측정-좌표를-흔들면-ap가-얼마나-떨어지나)에서 이미 쟀다. IoU는 두 box에 대칭이라 정답 box를 흔든 것과 예측 box를 흔든 것이 matching(매칭)에서 같은 효과를 낸다. 그래서 여기서는 box 오차를 다시 재지 않고 나머지 셋을 잰다.

### 4.2 측정 설정과 가설

모델이 완벽하다면 점수가 얼마나 깎이는지를 보려고 학습한 detector 없이 잰다. 합성 도형 test 500장(데이터 seed(시드) 63)의 정답 1,828개를 box와 class 그대로 예측으로 낸다. score(점수)는 예측마다 $U(0, 1)$에서 뽑는다. 평가 label에만 다음 오류를 심는다.

| 오류 | 평가 label에 하는 일 |
|---|---|
| (가) 빠뜨리기 | 정답 $n$개를 지운다. 예측은 그대로다 |
| (나) class 바꾸기 | 정답 $n$개의 class를 다른 두 class 가운데 하나로 바꾼다. box는 그대로다 |
| (다) 두 번 적기 | 정답 $n$개를 같은 box·class로 한 번 더 적는다 |

$n$은 비율 $r$ = 0, 0.1, 0.2, 0.3에 정답 수를 곱해 반올림한 0·183·366·548개다. 오류를 심을 정답과 score는 seed 5~9로 뽑았다. 같은 seed에서는 score가 오류 종류와 비율에 상관없이 같고, 오류를 심는 정답은 같은 무작위 순서의 앞 $n$개라 10%의 정답이 20%에 그대로 들어 있다. 평가는 [6.6장 §3](06-06-detection-evaluation.md#3-detection의-ap)의 COCO 규칙 구현(예제 폴더의 `ap.py`, 6.6장에서 바이트 그대로 복사)이다. 설정과 아래 가설은 실행 전에 정했다.

**가설 H1.** 빠뜨리기 비율이 $r$이면 예측 $G$개 가운데 지운 정답의 예측 $n$개가 FP이고 나머지 $G - n$개가 true positive(TP, 참 양성)다. 남은 정답도 $G - n$개라 모든 TP가 맞으면 recall은 끝에서 1이 된다. score가 무작위라 TP와 FP가 score 순서 안에 고르게 섞이고, 위에서 $k$개를 남겼을 때 TP 수의 expectation(기댓값)은 $k(G - n)/G$다. 그러면 precision(정밀도)의 expectation이 recall의 모든 구간에서 $1 - n/G$이고, AP는 recall 0~1의 101곳에서 읽은 precision의 평균이므로

$$\mathrm{AP50} \approx 1 - \frac{n}{G}$$

이다. $G$는 정답 수, $n$은 지운 정답 수다. 정답과 예측의 box가 같아 IoU가 1이므로 AP75도 같은 값이다. $r$ = 0.1·0.2·0.3에서 예상값은 0.8999·0.7998·0.7002이고, seed 5~9 모두가 예상값에서 0.02 안이면 가설이 맞은 것으로 정했다. 같은 셈으로 (나)와 (다)의 예상도 미리 적었다. (나)는 precision과 최대 recall이 모두 $1 - r$ 근처라 AP50 ≈ $(1 - r)^2$이고, (다)는 precision이 1이고 최대 recall이 $G/(G + n)$이라 AP50이 recall threshold 101개 가운데 그 값 이하인 것의 비율이다.

### 4.3 결과

표의 값은 seed 5~9의 평균 ± standard deviation(표준편차)이고, standard deviation은 seed 수 − 1로 나눈 값이다. 마지막 두 열은 모든 예측을 남긴 precision과 recall(IoU 0.5, class 합)이다.

| 오류 | $r$ | AP50 | precision | recall |
|---|---|---|---|---|
| 없음 | 0 | 1.0000 | 1.0000 | 1.0000 |
| (가) 빠뜨리기 | 0.1 | 0.9164 ± 0.0020 | 0.8999 | 1.0000 |
| | 0.2 | 0.8265 ± 0.0063 | 0.7998 | 1.0000 |
| | 0.3 | 0.7326 ± 0.0085 | 0.7002 | 1.0000 |
| (나) class 바꾸기 | 0.1 | 0.8202 ± 0.0020 | 0.8999 | 0.8999 |
| | 0.2 | 0.6591 ± 0.0057 | 0.8000 | 0.8000 |
| | 0.3 | 0.5119 ± 0.0063 | 0.7005 | 0.7005 |
| (다) 두 번 적기 | 0.1 | 0.9050 ± 0.0028 | 1.0000 | 0.9090 |
| | 0.2 | 0.8304 ± 0.0018 | 1.0000 | 0.8332 |
| | 0.3 | 0.7670 ± 0.0018 | 1.0000 | 0.7694 |

AP75와 AP@[.5:.95]는 (가)와 (다)에서 AP50과 같았고, (나)에서는 같거나 0.005 안쪽으로 낮았다. (나)에서 낮았던 것은 class를 바꾼 정답 자리의 예측 몇 개(seed·비율마다 0~2개)가 겹쳐 있는 같은 class의 다른 정답과 IoU 0.5에서만 맞춰졌기 때문이다.

![평가 label 오류의 종류와 비율별 AP50](../figures/06-09-eval-noise.svg)

그림: 정답을 그대로 낸 예측의 AP50(seed 5~9 평균). 가로축은 평가 label에 오류를 심은 정답의 비율이다.

**H1은 미리 정한 기준으로 성립하지 않았다.** $r$ = 0.1에서는 다섯 seed 모두 예상값 0.8999에서 0.02 안(+0.0142~+0.0192)이었지만, 0.2와 0.3에서는 다섯 seed 모두 0.02를 벗어났다. AP50이 예상보다 $r$ = 0.2에서 +0.0200~+0.0342(가장 작은 +0.0200도 반올림 전에는 0.02보다 조금 크다), 0.3에서 +0.0239~+0.0429 컸다. 차이는 모두 양수였다. 반면 고정 threshold에서 잰 precision은 0.8999·0.7998·0.7002로 $1 - n/G$와 넷째 자리까지 같았다. 식이 본 precision의 expectation은 맞았고, AP가 precision을 읽는 방식에서 차이가 났다.

까닭을 보려고 결과를 본 뒤 두 가지를 더 돌렸다. 첫째, 같은 예측에서 포락선을 쓰지 않고 원래 precision을 같은 101곳에서 읽으면 예상값과의 차이가 평균 +0.0047·+0.0126·+0.0144로 줄었다. 포락선은 [6.6장 §3.1](06-06-detection-evaluation.md#31-38장의-ap와-같은-것과-다른-것)의 interpolated precision(보간 정밀도)으로, 각 점의 precision을 그 점과 그 뒤 점들의 precision 최댓값으로 올리므로, TP와 FP가 무작위로 섞여 precision이 오르내리면 그 위쪽 끝을 읽는다. 포락선 없이 읽은 값에 남은 차이는 expectation으로 보면 작다. class 하나, 정답 609개, 무작위 순서인 같은 구조를 seed 2,000개로 돌리면, 포락선 없이 읽은 값은 $1 - n/G$보다 평균 +0.0009·+0.0017·+0.0023, 포락선을 쓴 COCO AP는 +0.0137·+0.0194·+0.0229 컸다. 같은 시뮬레이션에서 포락선 없는 값은 seed 하나·class 하나의 standard deviation이 0.013~0.019라, seed 다섯·class 셋을 평균해도 0.003~0.005쯤 흔들린다. 그러니 포락선 없는 값에서 expectation을 넘는 부분은 seed 다섯에서 생긴 흔들림이고, 치우침은 거의 모두 포락선에서 온다. H1의 근거 문장은 AP를 포락선 없이 원래 precision의 평균으로 본 단순화였고, 그래서 이 위쪽 치우침을 예상에 넣지 못했다. 둘째, 같은 구조를 class 하나에서 정답 수만 바꿔 시뮬레이션하면(seed 0~19의 평균) 차이가 정답 609개에서 +0.0134·+0.0197·+0.0233, 6,090개에서 +0.0049·+0.0060·+0.0073, 60,900개에서 +0.0024·+0.0037·+0.0046이었다. 이 test의 class당 정답은 532~662개다. 표본이 작을수록 COCO AP가 $1 - n/G$보다 위로 치우친다. 정답 609개에서 expectation으로 본 치우침은 $r$ = 0.2에서 약 0.02, 0.3에서 약 0.023이고, 여기에 seed마다의 흔들림이 더해져 이 test에서는 0.02를 넘었다. 같은 일을 class 하나, 정답 600개로 보는 코드다.

```python
import numpy as np
import torch

def coco_ap(tp, n_gt):                                   # tp: score 순서의 TP(1)·FP(0)
    c = tp.cumsum(0)
    rc, pr = c / n_gt, c / torch.arange(1, len(tp) + 1)
    env = pr.flip(0).cummax(0).values.flip(0)            # 포락선(6.6장 §3.1)
    i = torch.searchsorted(rc, torch.from_numpy(np.linspace(0, 1, 101)))
    return torch.where(i < len(tp), env[i.clamp(max=len(tp) - 1)], 0.0).mean().item()

G = 600                                                   # class 하나의 정답 수, 예측도 정답 그대로 G개
g = torch.Generator().manual_seed(0)
for r in (0.1, 0.2, 0.3):
    n = round(r * G)
    miss = (torch.randperm(G, generator=g) >= n).double()  # 빠뜨리기: 예측 n개가 FP, 순서는 무작위
    dup = torch.ones(G, dtype=torch.float64)                # 두 번 적기: 예측은 모두 TP, 정답은 G + n개
    print(f"r {r}: 빠뜨리기 AP {coco_ap(miss, G - n):.4f} (1 − r = {1 - r:.1f}),"
          f" 두 번 적기 AP {coco_ap(dup, G + n):.4f} (최대 recall {G / (G + n):.4f})")
```

```text
r 0.1: 빠뜨리기 AP 0.9116 (1 − r = 0.9), 두 번 적기 AP 0.9010 (최대 recall 0.9091)
r 0.2: 빠뜨리기 AP 0.8260 (1 − r = 0.8), 두 번 적기 AP 0.8317 (최대 recall 0.8333)
r 0.3: 빠뜨리기 AP 0.7462 (1 − r = 0.7), 두 번 적기 AP 0.7624 (최대 recall 0.7692)
```

빠뜨리기의 AP가 $1 - r$보다 0.012~0.046 컸다. 두 번 적기는 precision이 끝까지 1이라 순서의 영향이 없고, AP가 「최대 recall 이하인 recall threshold의 수 ÷ 101」과 같다. $r$ = 0.1이면 최대 recall 0.9091 이하인 threshold가 0~0.90의 91곳이라 $91/101 = 0.9010$이다.

**(나)와 (다).** class 바꾸기의 예상 $(1 - r)^2$에서 0.02 안이었던 seed는 $r$ = 0.1에서 다섯, 0.2와 0.3에서 셋씩이었고, 벗어난 쪽은 모두 위였다. 빠뜨리기와 같은 치우침이다. 두 번 적기는 세 비율 모두 다섯 seed가 예상값에서 0.0066 안이었다. class마다 최대 recall이 조금씩 달라 class별 AP50이 예상보다 −1~+2칸(한 칸이 1/101) 달랐고, class 셋의 평균에서는 한 칸이 1/303 ≈ 0.0033이다.

세 오류가 점수를 깎는 길은 다르다.

- **빠뜨리기**는 precision을 깎는다. 지운 정답의 물체를 맞힌 예측이 맞춰질 정답을 잃어 FP가 된다. recall은 1 그대로다.
- **두 번 적기**는 recall을 깎는다. 예측 하나는 정답 하나와만 맞춰지므로([6.6장 §1.1](06-06-detection-evaluation.md#11-classification과-무엇이-다른가)) 두 번째 정답이 FN으로 남는다. precision은 1 그대로다. recall의 분모에만 들어가는 FN이 PR curve(정밀도-재현율 곡선)를 최대 recall에서 끊는다.
- **class 바꾸기**는 둘 다 깎는다. 그 물체의 예측은 원래 class에서 FP가 되고, 바뀐 정답은 새 class에서 FN이 된다. 같은 30%에서 AP50이 0.512로 셋 가운데 가장 낮았다.

이 FP들은 [6.6장 §6.3](06-06-detection-evaluation.md#63-오류를-종류별로-나누기)의 오류 분해에도 모델의 오류처럼 들어간다. 그 규칙대로 나누면, 지운 정답 자리의 예측은 그 자리에 겹치는 다른 정답이 없을 때 배경 FP가 되고, class를 바꾼 정답 자리의 예측은 다른 class 정답과 IoU가 1이라 class 혼동 FP가 된다. 분해에서 배경이나 class 혼동이 많이 나오면, 모델을 고치기 전에 그 FP 몇 개를 열어 label이 맞는지 본다.

완벽한 예측이라도 평가 label이 틀리면 점수가 깎이고, 깎이는 크기는 오류의 비율과 같지 않으며 종류에 따라 다르다. 평가 label이 틀린 곳에서 정답을 맞힌 모델이 깎인다는 구조는 [3.6장 §4.2](../part03-ml-basics/03-06-evaluation-design.md#42-세-가지-결과)에서 classification으로 본 것과 같다. 기준 label이 틀린 곳에서는 현실을 맞혀도 점수를 받지 못하고, 점수의 상한이 기준의 질에 묶인다.

### 4.4 공개 benchmark의 test label

이 측정은 오류를 직접 심은 합성 도형에서 잰 값이다. 실제 dataset의 평가 label에도 오류가 있다. 널리 쓰는 dataset 10개의 test set(테스트 세트)에서 틀린 label의 비율을 추정한 Northcutt 등의 결과는 [1.3장 §2.3](../part01-big-picture/01-03-model-lifecycle.md#23-labeling-정답을-붙인다)에서 보았다 [@Northcutt2021]. 이 dataset들의 label은 classification label이다. label을 고친 ImageNet에서는 원래 잘못 label된 test 예의 비율이 6%만 늘어도 ResNet-18이 ResNet-50보다 낫게 나왔다 [@Northcutt2021]. detection label에서 오류가 얼마나 있는지는 이 연구가 재지 않았다. 다만 위의 측정이 보이듯 detection에서는 빠뜨리기·class 바꾸기·중복이 서로 다른 방식으로 precision과 recall을 깎으므로, 두 모델의 차이가 작으면 그 차이가 label 오류보다 큰지부터 본다.

> **핵심** 평가 label의 오류는 완벽한 모델의 점수도 깎는다. 빠뜨린 정답은 FP를, 두 번 적은 정답은 FN을, 바꾼 class는 둘 다를 만든다. 같은 비율이면 class를 바꾼 오류가 가장 크게 깎았다.

## 5. 학습 label의 오류

### 5.1 학습 label이 틀리면 무엇을 배우나

학습 label의 오류는 평가 label의 오류와 다른 문제다. 평가 label이 틀리면 점수를 믿을 수 없고, 학습 label이 틀리면 모델이 틀린 것을 배운다. 학습 데이터의 잡음은 양으로 어느 정도 견딜 수 있다는 결과도 있다([3.3장 §6.4](../part03-ml-basics/03-03-learning-signals.md#64-맞바꿈의-값)). detector에서 학습 label의 오류가 어디로 들어가는지는 anchor 배정을 따라가면 보인다.

[6.5장 §4.3](06-05-detection-classic.md#43-정답에-배정하기)의 detector는 anchor마다 정답과의 IoU로 positive·negative·무시를 정한다. 정답 하나를 빠뜨리면 그 물체 위의 anchor는 IoU를 잴 정답이 없어 negative, 곧 배경이 된다. 실제로 물체가 있는 자리에서 objectness를 0으로 내리라고 배운다.

```python
import torch

def box_iou(a, b):
    inter = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)

def assign(anchors, gt, pos=0.5, neg=0.4):               # 6.5장 §4.3의 규칙
    state = torch.zeros(len(anchors), dtype=torch.int64)  # 정답이 없으면 모두 negative(0)
    if len(gt):
        best = box_iou(anchors, gt).max(1).values
        state = torch.where(best >= pos, 1, torch.where(best < neg, 0, -1))
        state[box_iou(anchors, gt).argmax(0)] = 1         # 정답마다 IoU가 가장 높은 anchor
    return state

anchors = torch.tensor([[0.0, 0, 12, 12], [4, 0, 16, 12], [20, 20, 32, 32], [24, 20, 36, 32]])
gt = torch.tensor([[1.0, 0, 13, 12], [22, 20, 34, 32]])   # 물체 둘
print("두 물체 모두 적은 label  :", assign(anchors, gt).tolist())
print("둘째 물체를 빠뜨린 label :", assign(anchors, gt[:1]).tolist())
```

```text
두 물체 모두 적은 label  : [1, 1, 1, 1]
둘째 물체를 빠뜨린 label : [1, 1, 0, 0]
```

둘째 물체와 IoU 0.714로 겹쳐 positive였던 anchor 2·3이, 정답을 빠뜨리자 negative가 되었다. 이 anchor들은 학습에서 「여기에는 물체가 없다」는 target을 받는다. §3.1에서 본 ILSVRC의 coverage 요건이 막으려던 일이다. box를 어긋나게 그린 경우는 다르다. anchor와의 IoU가 바뀌어 positive·negative 배정이 일부 달라지고, positive anchor의 offset target([6.5장 §4.4](06-05-detection-classic.md#44-box를-숫자로-encode와-decode))이 어긋난 box를 가리킨다.

### 5.2 측정: 학습 label만 바꾸기

[6.5장 §7](06-05-detection-classic.md#7-작은-detector-학습)의 작은 detector를 같은 설정으로, 학습 label만 바꿔 세 조건에서 학습한다. test label은 언제나 깨끗하다. 이 측정은 가설을 세운 실험이 아니다. 설정은 실행 전에 정했다.

| 항목 | 값 |
|---|---|
| 데이터 | 합성 도형 train 4,000장(데이터 seed 61, 정답 14,004개), test 500장(seed 63, 정답 1,828개) |
| detector | 6.5장 §7 그대로. 600 step, AdamW, learning rate(학습률) 0.001, batch(배치) 32, 후처리 score 0.05 이상·class별 non-maximum suppression(NMS, 비최대 억제) 0.5·이미지당 100개 |
| anchor | 세 조건 모두 깨끗한 train label의 k-means(k-평균) anchor (8, 8)·(12, 12)·(19, 19) |
| (가) 깨끗한 label | 그대로 |
| (나) 빠뜨리기 30% | train 정답 14,004개 가운데 4,201개를 지운다 |
| (다) box 흔들기 ±3 | train 정답 box의 네 좌표마다 정수 $\{-3, \dots, 3\}$ 가운데 하나를 고르게 뽑아 더한다(너비·높이는 1 이상). class는 그대로 |
| seed | 모델 seed 5~9, seed마다 새 프로세스. 오류를 고르는 난수도 같은 seed로 뽑는다 |
| 평가 | test에서 AP50·AP75·AP@[.5:.95](`ap.py`), score 0.5 이상의 precision·recall |
| 환경 | Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0 |

anchor를 고정한 까닭이 있다. 6.5장은 train 정답 box에 k-means를 돌려 anchor 크기를 정했다([6.5장 §4.5](06-05-detection-classic.md#45-데이터로-anchor-크기-고르기)). 오류가 있는 label로 같은 절차를 돌리면 anchor도 달라진다. 조건마다 그 label로 k-means를 돌렸다면, 깨끗한 label은 다섯 seed 모두 이 anchor였지만 빠뜨리기 30%는 seed마다 다른 다섯 가지(예: seed 5는 (9, 9)·(15, 15)·(21, 21)), box 흔들기 ±3은 세 가지(예: seed 8은 (6, 6)·(12, 11)·(19, 19))가 나왔다. 그러면 조건 사이의 차이에 학습 target과 anchor 크기의 차이가 섞인다. 그래서 학습 target만 다르게 하려고 anchor를 6.5장 값으로 고정했다.

**(가)는 6.6장과 같았다.** 깨끗한 label의 AP50·AP75·AP@[.5:.95]는 다섯 seed 모두 [6.6장 §4.4](06-06-detection-evaluation.md#44-측정-65장-detector의-ap)의 seed별 값과 넷째 자리까지 같았고, seed 5의 score 0.5 이상 precision 0.9550·recall 0.7314도 [6.5장 §7](06-05-detection-classic.md#7-작은-detector-학습)과 같았다. 같은 detector를 같은 설정으로 돌렸다는 확인이다. seed 5를 새 프로세스로 한 번 더 돌린 출력도 「시간」 줄을 빼고 같았다.

| 학습 label | AP50 | AP75 | AP@[.5:.95] |
|---|---|---|---|
| 깨끗한 label | 0.8933 ± 0.0095 | 0.5423 ± 0.0486 | 0.5122 ± 0.0243 |
| 빠뜨리기 30% | 0.8681 ± 0.0050 | 0.4749 ± 0.0102 | 0.4723 ± 0.0050 |
| box 흔들기 ±3 | 0.8166 ± 0.0114 | 0.3483 ± 0.0206 | 0.4013 ± 0.0121 |

표: 깨끗한 test에서 잰 AP. seed 5~9의 평균 ± standard deviation이다.

| 학습 label | precision | recall | 예측/이미지 |
|---|---|---|---|
| 깨끗한 label | 0.9668 | 0.7201 | 2.72 |
| 빠뜨리기 30% | 0.9935 | 0.2363 | 0.87 |
| box 흔들기 ±3 | 0.9783 | 0.4228 | 1.58 |

표: score 0.5 이상만 남긴 예측의 precision·recall(IoU 0.5, class 합)과 이미지당 예측 수. seed 5~9의 평균이다.

![학습 label 조건별 test AP50·AP75](../figures/06-09-train-noise.svg)

그림: 학습 label만 바꿔 학습한 detector의 깨끗한 test AP50(파랑)과 AP75(주황). 막대는 seed 5~9의 평균, 선은 최솟값과 최댓값이다.

**빠뜨리기 30%.** AP50은 다섯 seed 모두 깨끗한 label보다 낮았지만 차이는 0.008~0.037(평균 0.025)로 작았다. AP75와 AP@[.5:.95]도 다섯 seed 모두 낮았다. 크게 달라진 것은 score였다. score 0.5 이상인 예측이 이미지당 2.72개에서 0.87개로 줄었고, recall은 다섯 seed 모두 0.45 넘게 떨어졌다. 반면 score 0.05 이상인 예측은 다섯 seed 모두 늘었다(seed 5는 이미지당 17.70개에서 22.10개). AP50이 거의 그대로라는 것은 물체 위의 예측이 낮은 score로나마 남아 있었다는 뜻이다. 물체에 주는 score가 전체로 낮아진 것이다. AP는 score threshold 하나를 고르지 않고 score의 순서로 재므로([6.6장 §5.1](06-06-detection-evaluation.md#51-순서의-품질과-threshold-하나의-값)) 덜 깎였고, score 0.5에서 자른 recall은 크게 깎였다. 학습 배정에서는 이미지당 positive anchor가 4.51개에서 3.16개로 줄고 negative가 184.42개에서 186.69개로 늘었다(seed 5~9 평균). 지운 물체 위의 anchor가 배경 target을 받은 것이다(§5.1).

**box 흔들기 ±3.** 다섯 seed 모두 세 AP가 낮아졌고, 위치를 엄격하게 보는 AP75가 가장 많이 깎였다. AP75는 seed마다 0.124~0.230 낮아졌고 AP50은 평균 0.077 낮아졌다. positive anchor의 offset target이 흔들린 box를 가리키므로 예측 box의 위치가 덜 정확해진다(§5.1). 이 데이터의 물체는 반지름 3~12픽셀이라 ±3픽셀은 작지 않은 오차다. 같은 픽셀 오차가 작은 물체의 IoU를 더 깎는다는 것은 [6.6장 §2.2](06-06-detection-evaluation.md#22-같은-픽셀-오차-다른-iou)에서 보았다. score 0.5 이상의 recall도 다섯 seed 모두 0.26 넘게 떨어졌다.

이 측정에서는 box를 ±3픽셀 흔든 label이 물체의 30%를 빠뜨린 label보다 세 AP를 모두 더 깎았다(다섯 seed 모두). 다만 두 오류의 크기(30%, ±3픽셀)는 하나씩만 골랐으므로, 어느 오류가 더 해로운지는 이 측정만으로 말할 수 없다.

### 5.3 이 측정이 말하지 않는 것

이 측정은 64×64 합성 도형, 600 step, 오류 비율 하나씩에서의 값이다. 빠뜨리기에서 AP50이 조금만 낮아졌다고 해서 빠뜨림이 해롭지 않다는 뜻은 아니다. 이 측정에서처럼 score threshold를 고정해 쓰는 배포라면 recall이 크게 떨어질 수 있다. validation에서 threshold를 다시 고르면 일부를 되찾을 수 있겠지만, 이 측정은 그것을 재지 않았다. 6.5장에서 보았듯 이 detector는 600 step에서 loss(손실)가 아직 줄고 있던 덜 학습된 상태다. 학습을 더 하면 모델이 틀린 label을 더 외울 수도 있어 차이가 달라질 수 있다. 실제 사진에서는 빠뜨림이 무작위가 아닐 수 있다. ILSVRC의 평가에서 빠진 box는 너무 작거나 경계가 흐리거나 그림자가 강한 경우였다(§3.2) [@Russakovsky2015]. 빠뜨림이 이런 어려운 물체에 몰리면 모델이 바로 그 물체를 배경으로 배운다. 이 측정의 무작위 빠뜨리기와는 다른 조건이다.

> **핵심** 학습 label에서 물체를 빠뜨리면 그 자리의 anchor가 배경으로 배정되어 모델이 물체를 배경이라고 배운다. box를 흔들면 위치 target이 흔들린다. 평가 label의 오류는 점수를, 학습 label의 오류는 모델을 바꾼다.

## 6. label 생산

### 6.1 생산 과정

label은 작업자 한 명이 한 번에 붙이고 끝나는 것이 아니다. 앞 절의 내용을 순서로 놓으면 다음과 같다.

```mermaid
flowchart TD
    A["labeling guideline 작성<br/>무엇이 물체인가, 어떻게 적나, 애매한 사례"] --> B["시범 labeling<br/>작은 묶음으로 작업자 훈련과 시험"]
    B -->|기준이 모자라면| A
    B --> C["labeling<br/>box·polygon·mask, 모델의 초안을 고치기도 한다"]
    C --> D["검수<br/>이중 labeling·합의·판정, 빠진 물체 확인"]
    D -->|불합격| C
    D -->|새 애매한 사례| A
    D --> E["버전 관리<br/>guideline 버전과 label 버전을 함께 기록"]
```

그림: label 생산 과정. 검수에서 나온 애매한 사례는 guideline으로 돌아가 기준을 고친다.

**guideline과 시범.** §3.1의 guideline을 쓰고, 작은 묶음으로 시범 labeling을 해 본다. COCO는 처음 작업하는 작업자 대부분이 거친 윤곽만 그려서, category마다 정답과 충분히 맞아야 통과하는 훈련 작업을 두었고 세 명 가운데 한 명쯤이 통과했다 [@Lin2014]. Papadopoulos 등의 extreme clicking 실험에서는 작업자 선별 시험을 두자 box IoU 평균이 75.4%에서 85.7%로 올랐고, 품질 관리를 더하면 87.1%가 되었다 [@Papadopoulos2017]. 시범에서 작업자마다 다르게 그린 사례는 guideline의 빈 곳이다.

**labeling.** 실제 작업은 여러 단계로 나눌 수 있다. COCO는 category labeling(이미지에 어떤 category가 있나) → instance spotting(그 category의 물체마다 십자 표시) → instance segmentation의 세 단계로 했고, 모든 작업을 AMT 작업자가 했다 [@Lin2014]. category labeling은 이미지마다 작업자 8명에게 맡겨 한 명이라도 표시하면 있다고 보아 recall을 높였고, 잘못 표시한 것은 다음 단계에서 걸렀다 [@Lin2014]. 비싼 segmentation은 물체마다 작업자 한 명만 했다 [@Lin2014]. 싼 단계에서 많이 찾고, 비싼 단계에서 정확하게 그리는 구성이다.

### 6.2 검수: 이중 labeling·합의·판정

검수는 label이 guideline대로 되었는지 사람이 다시 보는 일이다. 방식은 셋으로 나눌 수 있다.

| 방식 | 하는 일 | 예 |
|---|---|---|
| 이중 labeling | 같은 이미지를 두 사람 이상이 따로 label하고 비교한다 | COCO category labeling의 작업자 8명 [@Lin2014] |
| 합의 | 여러 사람의 판정을 모아 다수결 등으로 정한다 | COCO segmentation 검증: 5표 중 4표 이상 「좋다」여야 통과 [@Lin2014] |
| 판정 | 따로 정한 사람이 label을 확인하고 고친다 | VOC: 주최자 한 명이 빠진 물체까지 모든 annotation을 확인 [@Everingham2010] |

COCO의 segmentation 검증은 이렇게 했다. segment된 물체마다 작업자 3~5명이 잘 맞는지 판정하게 해 모자란 것은 버리고 다시 segment할 목록에 넣었고, 계속 나쁜 결과를 낸 작업자의 작업은 모두 버렸다 [@Lin2014]. 각 segmentation은 먼저 3명에게 보이고, 한 명이라도 나쁘다고 하면 2명에게 더 보였다 [@Lin2014]. 검증 화면에는 segmentation 64개 가운데 나쁜 것으로 알려진 4개가 섞여 있어, 그중 3개를 찾아야 작업이 끝났다 [@Lin2014]. 검수자가 제대로 보는지 확인하는 방법이다.

ILSVRC는 box 작업을 세 하위 작업으로 나눴다. 한 작업자가 box 하나를 그리고, 두 번째 작업자가 잘 그렸는지 확인하고, 세 번째 작업자가 모든 물체에 box가 있는지 확인한다 [@Russakovsky2015]. 이 설계의 핵심 관찰은 box 그리기가 객관식 질문에 답하기보다 훨씬 어렵고 오래 걸려서, 여러 사람이 같은 box를 그려 합의하는 것보다 확인 작업을 더하는 편이 비용 면에서 낫다는 것이었다 [@Russakovsky2015]. §1.2에서 본 대로 같은 연구 안에서 box 확인이 그리기보다 짧았다 [@Russakovsky2015b]. 확인 작업의 품질은 정답을 아는 gold standard 이미지를 섞어 넣어 관리했다 [@Russakovsky2015]. COCO 검증 화면의 「나쁜 것으로 알려진 4개」와 같은 역할이다.

### 6.3 model-assisted labeling

모델이 먼저 label 초안을 내고 사람이 확인하고 고치는 방식을 model-assisted labeling이라 한다. [1.5장 §2.3](../part01-big-picture/01-05-landmark-models.md#23-sam-prompt로-찾을-대상을-정한다)에서 본 SAM의 data engine이 그 예다. data engine은 세 단계였다 [@Kirillov2023].

1. **assisted-manual.** 전문 annotator가 SAM 기반 브라우저 도구에서 전경·배경 점을 클릭해 mask를 만들고 brush와 eraser로 다듬었다 [@Kirillov2023]. 이 단계 동안 새로 모은 mask로 SAM을 6번 다시 학습했고, mask 하나의 평균 시간이 34초에서 14초로 줄었으며 이미지당 mask가 20개에서 44개로 늘었다 [@Kirillov2023].
2. **semi-automatic.** 모델이 확신 있는 mask를 미리 채운 이미지를 보여 주고, annotator는 남은 물체를 label했다 [@Kirillov2023]. 덜 두드러진 물체가 남아 mask 하나의 평균 시간이 다시 34초로 올랐다 [@Kirillov2023].
3. **fully automatic.** 32×32 격자 점을 prompt(프롬프트)로 주고 확신 있고 안정된 mask만 골라 NMS로 중복을 거른 뒤, 사람 입력 없이 1,100만 장에서 mask 11억 개를 만들었다 [@Kirillov2023]. 공개한 SA-1B에는 이 자동 mask만 들어 있다 [@Kirillov2023].

SAM이 mask를 내는 계산은 [6.7장 §4](06-07-segmentation.md#4-sam-prompt로-mask)에서 보았다. model-assisted labeling은 사람의 시간을 줄이지만, 모델의 실수가 정답에 남을 수 있다. 작업자가 그럴듯한 초안을 고치지 않고 넘기면 모델이 틀린 자리가 그대로 label이 된다. 그런 label로 다른 모델을 평가하면 점수는 현실과의 일치가 아니라 초안을 낸 모델과의 agreement에 가까워진다. [3.6장 §4](../part03-ml-basics/03-06-evaluation-design.md#4-기준-label을-모델이-만들었다면)에서 본 대로, 기준 모델과 같은 실수를 하는 후보는 그 실수로 벌을 받지 않는다. 그래서 자동 label은 따로 품질을 잰다. SAM 논문은 무작위 500장(약 5만 mask)을 전문 annotator가 고치게 하고, 자동 mask와 고친 mask의 IoU를 쟀다. 쌍의 94%가 IoU 90%를 넘었고 97%가 75%를 넘었다 [@Kirillov2023].

어느 이미지를 먼저 label할지도 모델로 고를 수 있다. 모델이 label을 가장 필요로 하는 예제를 골라 사람에게 묻는 active learning(능동 학습)은 [3.10장 §6](../part03-ml-basics/03-10-other-learning-paradigms.md#6-active-learning)에서 보았다. 사람을 거치지 않고 모델의 예측을 그대로 학습 label로 쓰는 pseudo-label은 9.6장에서 다룬다.

### 6.4 split과 버전

label을 만든 뒤에도 두 가지를 지킨다. 첫째, 같은 장면이나 같은 물체에서 찍은 이미지는 group으로 묶어 같은 split에 넣는다([3.4장 §4.3](../part03-ml-basics/03-04-data-splits.md#43-group-단위로-나누기)). 거의 같은 이미지가 train과 test에 나뉘면 test 점수가 부풀려진다([3.4장 §6.2](../part03-ml-basics/03-04-data-splits.md#62-거의-같은-이미지)). 둘째, label도 코드처럼 버전을 남긴다. guideline이 바뀌면 같은 이미지의 label도 바뀌므로, 어느 guideline 버전으로 만든 어느 label 버전으로 학습하고 평가했는지 기록해야 결과를 다시 낼 수 있다. Hugging Face Hub에 둔 dataset은 저장소의 commit을 revision으로 지정해 받을 버전을 고정할 수 있다([2.6장 §4.3](../part02-math-and-tools/02-06-dev-environment.md#43-revision-받을-버전을-고정한다), [§4.5](../part02-math-and-tools/02-06-dev-environment.md#45-dataset-repository)). dataset의 라이선스와 데이터 권리는 13.5장, label 품질을 고쳐 성능을 올리는 data-centric 방법은 12.4장, 공개 detector를 자기 데이터에 맞추려고 label을 준비하는 일은 9.7장에서 다룬다.

> **핵심** label은 guideline → 시범 → labeling → 검수 → 버전 관리의 순서로 만들고, 검수에서 나온 애매한 사례로 guideline을 고친다. 모델이 먼저 그린 label은 시간을 줄이지만 모델의 실수가 정답에 남을 수 있어, 따로 품질을 잰다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| label·annotation·ground truth | label은 입력마다 붙인 정답, annotation은 그 label을 붙이는 일이나 붙인 결과를 부르는 다른 이름이다. ground truth는 현실이고, dataset에서는 사람이 붙인 label이 그 자리에 놓이지만 언제나 참은 아니다 |
| `xywh`와 `xyxy` | COCO `bbox`는 왼쪽 위 꼭짓점과 너비·높이, 이 책의 코드는 두 꼭짓점이다. $x_2 = x + w$ |
| polygon·mask·RLE | polygon은 경계의 꼭짓점, mask는 픽셀마다 참·거짓, RLE는 mask를 column 순서로 편 run의 길이 목록이다. RLE는 mask를 다르게 저장한 것일 뿐 정보가 같다 |
| `area`와 bbox 넓이 | `area`는 `bbox`와 따로 적는 넓이 값이고, COCO 평가의 small·medium·large는 정답의 box 넓이가 아니라 정답의 `area`로 가른다. Detectron은 이것을 segmentation 넓이로 다루고, 이 장의 코드는 mask 픽셀 수를 적는다 |
| `iscrowd` | 물체를 하나씩 나누지 않은 무리 영역이다. 평가에서 ignore로 다룬다 |
| category id와 class index | category id는 파일의 번호이고 이어지지 않을 수 있다. class index는 모델 출력 칸의 번호로 0부터 이어진다 |
| 학습 label 잡음과 평가 label 오류 | 학습 label의 오류는 모델이 배우는 것을 바꾸고, 평가 label의 오류는 점수를 바꾼다. 완벽한 모델도 틀린 평가 label로는 깎인다 |
| 이중 labeling과 합의 | 이중 labeling은 여러 사람이 따로 label하는 것, 합의는 그 결과나 판정을 모아 하나로 정하는 규칙이다 |

## 정리

- box는 숫자 4개, polygon은 꼭짓점, mask는 픽셀로 물체를 적는다. polygon은 픽셀 중심 판정으로 mask가 되고 mask는 경계 box가 되지만, 거꾸로는 모양을 잃는다. 만드는 시간은 연구마다 조건이 달라, 같은 연구 안에서만 비교한다.
- COCO 형식은 `images`·`annotations`·`categories`를 id로 잇는다. `bbox`는 `xywh`, `area`는 평가가 크기 구간을 가를 때 쓰는 넓이, segmentation은 polygon 목록이나 RLE다. RLE는 column 순서로 편 mask의 run 길이를 0의 run부터 적는다. category id는 읽을 때 class index로 바꾸고 내보낼 때 되돌린다.
- label의 품질은 예시가 있는 guideline과 사람 사이의 일치로 관리한다. class는 kappa, box는 두 사람의 box IoU로 일치를 잰다. VOC는 정답 box의 부정확함을 감안해 IoU threshold를 0.5로 정했다.
- 정답을 그대로 낸 예측도 평가 label에 오류를 30% 심으면 AP50이 빠뜨리기 0.733, class 바꾸기 0.512, 두 번 적기 0.767이었다. 빠뜨리기에서 미리 세운 예상 $1 - n/G$는 precision에서는 맞았지만, COCO AP는 포락선 때문에 그보다 위로 치우쳐 $r$ = 0.2·0.3에서는 다섯 seed 모두 0.02를 넘었다.
- 학습 label에서 물체를 빠뜨리면 그 자리의 anchor가 negative로 배정된다. 6.5장 detector에서 물체의 30%를 빠뜨리면 AP50은 조금 낮아졌지만 score가 낮아져 score 0.5 이상의 recall이 크게 떨어졌고, box를 ±3픽셀 흔들면 AP75가 가장 많이 깎였다. 다섯 seed 모두 같은 방향이었지만 오류의 크기는 하나씩만 재었다.
- label은 guideline → 시범 → labeling → 검수 → 버전 관리로 만든다. 검수는 이중 labeling·합의·판정으로 하고, gold standard를 섞어 검수자를 확인한다. model-assisted labeling은 빠르지만 모델의 실수가 정답에 남을 수 있어 따로 품질을 잰다.

## 확인 문제

1. COCO annotation의 `bbox`가 `[10, 20, 30, 40]`이다. 이 box를 `xyxy`로 쓰고, box 넓이를 구하라. 이 annotation의 `area`가 900이면 어떤 뜻인가?
2. 높이 4이고 열이 하나인 mask가 위에서부터 [0, 1, 1, 0]이다. cocoapi 규칙의 RLE counts를 구하라. 맨 위 칸이 1인 [1, 1, 0, 0]이면 어떻게 되나?
3. 어떤 class의 평가 label에서 정답의 10%가 빠졌다. detector가 모든 물체를 정확한 box와 class로 찾았고 다른 예측은 내지 않았다. IoU 0.5에서 이 detector의 precision과 recall은 얼마인가? 빠진 대신 정답의 10%가 두 번 적혔다면 어떻게 되나?
4. 학습 label에서 물체의 30%를 빠뜨리면, anchor detector는 그 물체 위의 anchor에서 무엇을 배우나? 이것이 test에서 어떤 오류로 나타날 수 있나?
5. 모델이 먼저 그린 box를 작업자가 고치게 해서 test set의 label을 만들었다. 같은 모델과 다른 모델을 이 test set으로 비교하면 무엇이 문제인가? 어떻게 확인할 수 있나?

<details>
<summary>답</summary>

1. `xyxy`는 $(10, 20, 10 + 30, 20 + 40) = (10, 20, 40, 60)$이고 box 넓이는 $30 \times 40 = 1200$이다. `area`는 `bbox`와 따로 적는 넓이 값이다. 이 장의 코드처럼 mask 픽셀 수를 적었다면, 900은 물체가 box 넓이의 75%(900 ÷ 1200)를 차지한다는 뜻이다. COCO 평가는 크기 범위를 고를 때 1200이 아니라 900을 쓴다.
2. 열이 하나뿐이라 column 순서로 펴도 위에서 아래 순서 그대로다. [0, 1, 1, 0]은 0이 1개, 1이 2개, 0이 1개라 counts가 [1, 2, 1]이다. [1, 1, 0, 0]은 1로 시작하므로 0의 run 길이 0을 먼저 적어 [0, 2, 2]다. 넓이는 짝수 번째 count(0부터 세면 홀수 위치)의 합이라 둘 다 2다.
3. 정답이 $G$개였다면 남은 정답은 $0.9G$개이고 예측은 $G$개다. 남은 정답의 예측 $0.9G$개가 TP, 빠진 정답의 예측 $0.1G$개가 FP라 precision은 $0.9G / G = 0.9$, recall은 $0.9G / 0.9G = 1$이다. 두 번 적혔다면 정답이 $1.1G$개이고 예측 $G$개가 모두 TP라 precision은 1, recall은 $G / 1.1G \approx 0.909$다. 모델은 같은데 평가 label의 오류 종류에 따라 깎이는 쪽이 다르다.
4. 빠진 물체와 겹치는 anchor는 IoU를 잴 정답이 없어 negative로 배정된다. 모델은 그 자리에서 objectness를 낮추라고, 곧 물체를 배경이라고 배운다. test에서는 비슷한 물체에 낮은 score를 주어, 고정 score threshold에서 놓치는 물체(FN)로 나타날 수 있다. §5.2의 측정에서는 AP50이 평균 0.025만 낮아진 대신 score 0.5 이상의 recall이 0.720에서 0.236으로 떨어졌다.
5. label이 그 모델의 초안에서 출발했으므로, 작업자가 고치지 않고 넘긴 곳에서는 그 모델의 실수가 정답이 되어 있다. 그 모델은 자기 실수로 벌을 받지 않고, 다른 모델은 그 자리에서 현실을 맞혀도 틀린 것이 된다([3.6장 §4.2](../part03-ml-basics/03-06-evaluation-design.md#42-세-가지-결과)). 무작위로 뽑은 일부 이미지를 모델 초안 없이 사람이 처음부터 label하거나 전문가가 다시 고치게 해서, 초안 label과의 IoU·일치를 재고 그 부분으로 두 모델을 다시 비교한다.

</details>

## 더 읽을거리

- [@Lin2014] §4와 부록은 COCO의 세 단계 annotation, 작업자 훈련, segmentation 검증, crowd 표시를 설명한다.
- [@COCO2026] `mask.py` 머리 주석과 `maskApi.c`는 RLE의 약속(column 순서, 0의 run부터, 압축 문자열)을 정하는 코드다. `coco.py`는 annotation 파일을 읽는 방식을 보여 준다.
- [@Everingham2010] §3은 VOC의 annotation 절차와 guideline, truncated·occluded·difficult 표시를 다룬다.
- [@Russakovsky2015] §3.2는 ILSVRC의 box 그리기·품질 확인·coverage 확인 시스템과 그 평가를 다룬다.
- [@Papadopoulos2017] box 그리기의 비용을 정리하고, 네 점을 클릭해 box를 얻는 extreme clicking을 제안한다.
- [@Kirillov2023] §4·§5는 모델과 사람이 함께 mask를 만드는 data engine과 자동 mask의 품질 측정을 설명한다.
- [@Northcutt2021] 널리 쓰는 test set의 label 오류를 찾고, 그 오류가 모델 순위를 바꿀 수 있음을 보인다.
