# 6.2 직접 만들기: CNN image classifier

> **수준** L3 · **선수** [4.11 직접 만들기: training loop와 숫자 classifier](../part04-deep-learning/04-11-build-training-loop.md), [5.2 대표 CNN: VGG에서 ResNet까지](../part05-architectures/05-02-vgg-resnet.md), [6.1 이미지 데이터: preprocessing과 augmentation](06-01-image-data.md) · **이 장의 질문** 작은 CNN 분류기를 처음부터 학습하면 어떤 정확도가 나오고, 증강과 구조를 바꾸면 무엇이 달라지나?

## 한눈에

- 코드가 seed(시드)로 만드는 32×32 컬러 이미지 10 class(클래스)로 작은 convolutional neural network(CNN, 합성곱 신경망) classifier(분류기)를 training from scratch(처음부터 학습), 곧 미리 학습한 weight(가중치) 없이 무작위 초기값에서 학습한다. class는 모양과 무늬가 정하고, 색·밝기·위치·크기·방해 점·noise(잡음)는 무작위다. 내려받는 파일이 없다.
- 모델은 parameter(파라미터) 수를 맞춘 둘이다. VGG의 규칙을 따른 VGG형 w=16(72,954개)과 He 등의 CIFAR-10 구성을 가장 얕게 줄인 ResNet-8(78,042개)이다. 학습 설정은 AdamW, cosine schedule, batch(배치) 128, 15 epoch로 모든 조건에 같다.
- 모델 seed 5~9의 test accuracy(정확도)는 VGG형이 augmentation 없이 0.9376 ± 0.0139, 4픽셀 padding(패딩) 뒤 무작위 자르기로 0.9329 ± 0.0082였다. 위치가 이미 무작위인 이 데이터에서 자르기는 test accuracy를 올리지 않았고(seed별 차이 −0.0115~+0.0095), train accuracy와 test accuracy의 차이를 다섯 seed 모두에서 줄였다(평균 0.0615 → 0.0293).
- 좌우 뒤집기는 이 데이터에서 class 0~7의 정답은 지키고 class 8(「/」 사선)과 9(「\」 사선)의 정답은 서로 바꾼다. 모든 class에 뒤집기를 걸자 다섯 seed 모두에서 class 8·9의 recall(재현율) 평균이 0.9952에서 0.4839로 떨어졌고, class 0~7의 recall 평균은 0.9192에서 0.9275로 거의 그대로였다. augmentation은 class마다 정답을 지키는지 따져야 한다.
- 크기를 맞춘 ResNet-8과 VGG형(둘 다 자르기)의 test accuracy 차이는 seed마다 −0.0060~+0.0155로 방향이 일정하지 않았다(평균 +0.0019). 이 결과는 15 epoch, 5,000장, 얕은 두 모델이라는 조건 안의 것이다.

## 만들 것

[4.11장](../part04-deep-learning/04-11-build-training-loop.md)에서 multilayer perceptron(MLP, 다층 퍼셉트론)으로 MNIST 숫자 classifier의 training loop(학습 루프)를 짰다. [5.1장](../part05-architectures/05-01-cnn.md)은 convolution(합성곱)과 pooling(풀링)을, [5.2장](../part05-architectures/05-02-vgg-resnet.md)은 VGG의 stage와 ResNet의 basic block을, [6.1장](06-01-image-data.md)은 normalization(정규화)과 data augmentation(데이터 증강)을 보았다. 이 장은 그 부품을 컬러 이미지 classifier 하나로 조립하고, augmentation과 구조를 바꾸면 무엇이 달라지는지 잰다. task(과제)는 이미지 한 장에 class 하나를 매기는 image classification(이미지 분류)이다. 모델은 무작위 초기값에서 모든 weight를 학습한다. 입력 이미지에서 class를 내는 CNN을 supervised learning(지도 학습)으로 학습하므로, [1.5장 §5](../part01-big-picture/01-05-landmark-models.md#5-여덟-모델을-한-지도에)의 지도에서 ResNet과 같은 칸에 놓인다.

```mermaid
flowchart TD
    A["B′ 생성<br/>seed 6201 · 6202"] --> B["train 5,000 · val 1,000<br/>test 2,000은 따로 둔다"]
    B --> C["train 통계로<br/>normalize"]
    C --> D["augmentation<br/>train에만, batch마다"]
    D --> E["VGG형 또는 ResNet-8<br/>AdamW · cosine"]
    E --> F["epoch마다<br/>val accuracy"]
    F --> G{"15 epoch<br/>끝났나"}
    G -- "아니오" --> D
    G -- "예" --> H["가장 높았던 epoch의<br/>weight로 test 한 번"]
    H --> I["accuracy<br/>class별 recall"]
```

그림: 이 장의 파이프라인. §1이 위의 세 칸, §2가 augmentation, §3이 모델, §4가 training loop와 고르기, §5가 마지막 두 칸이다.

완성한 `train.py`는 조건 넷을 모델 seed 5~9로 학습하고 조건마다 요약 한 줄을 낸다. 그 가운데 세 줄은 다음과 같다.

```text
(가) parameter 72,954 · test acc 0.9376 ± 0.0139 · train acc 0.9991 ± 0.0010 · 차이 0.0615 ± 0.0139 · recall 0~7 0.9257 ± 0.0165 · 8·9 0.9928 ± 0.0034 · 고른 epoch [14, 14, 12, 15, 12]
(나) parameter 72,954 · test acc 0.9329 ± 0.0082 · train acc 0.9622 ± 0.0053 · 차이 0.0293 ± 0.0053 · recall 0~7 0.9192 ± 0.0094 · 8·9 0.9952 ± 0.0025 · 고른 epoch [15, 11, 14, 15, 13]
(다) parameter 72,954 · test acc 0.8378 ± 0.0066 · train acc 0.8674 ± 0.0042 · 차이 0.0296 ± 0.0045 · recall 0~7 0.9275 ± 0.0069 · 8·9 0.4839 ± 0.0288 · 고른 epoch [12, 13, 14, 14, 14]
```

값은 다섯 seed의 평균 ± standard deviation(표준편차)이다. test acc는 test accuracy, train acc는 같은 weight로 train 5,000장을 augmentation 없이 잰 accuracy, 차이는 둘의 차이다. recall은 class 0~7과 class 8·9 각각의 평균이고, 고른 epoch는 seed 5~9에서 validation accuracy로 고른 epoch다. (가)는 augmentation 없음, (나)는 자르기, (다)는 자르기에 좌우 뒤집기를 더한 것으로 모델은 모두 VGG형이다. ResNet-8의 (라)를 더한 네 조건은 「실행 결과」에 있다.

**왜 코드가 만드는 데이터인가.** He 등이 ResNet의 depth(깊이)에 따른 거동을 본 작은 컬러 이미지 dataset(데이터셋)이 CIFAR-10이다 [@He2016]. Hugging Face의 dataset card(데이터셋 카드)에 따르면 CIFAR-10은 32×32 컬러 이미지 6만 장, class 10개(class마다 6천 장)이고 training image 5만 장과 test image 1만 장으로 나뉜다 [@HuggingFace2026p]. 같은 card는 라이선스를 「unknown」으로 표시하고 [@HuggingFace2026p], Licensing Information 절은 내용 없이 비어 있다 [@HuggingFace2026p]. 이용 조건을 확인할 수 없으므로 이 장은 CIFAR-10을 받지 않고, 코드가 seed로 만드는 이미지를 쓴다. 이 장에서는 이 데이터를 B′라 부른다.

B′는 실제 사진보다 쉽다. 배경은 한 가지 색이고, 물체는 하나이며, 모양이 class를 정한다. 물체를 비스듬히 본 자세, 다른 물체에 가린 부분, 배경의 복잡한 무늬가 없다. 그래서 이 장의 accuracy는 실제 사진에서 얻을 값이 아니다. 실제 사진의 결과는 출처가 잰 조건과 함께만 읽는다. He 등은 CIFAR-10에서 20층 ResNet의 test set(테스트 세트) error를 8.75%(parameter 0.27M)로 보고했다 [@He2016]. 그 표의 모든 방법은 data augmentation을 쓴 결과다 [@He2016]. ImageNet 대회 ILSVRC의 classification(분류) task는 object category 1,000개, training image 약 120만 장이다 [@Russakovsky2015]. 여기서 AlexNet은 ILSVRC-2010 test data의 top-1 error 37.5%를 얻었다 [@Krizhevsky2012]. 이 수치들은 데이터·모델·학습이 모두 이 장과 달라서 이 장의 수치와 나란히 비교하지 않는다.

## 준비물

| 항목 | 내용 |
|---|---|
| 선수 장 | [4.11장](../part04-deep-learning/04-11-build-training-loop.md)(training loop, `evaluate`, best checkpoint(체크포인트)), [5.2장](../part05-architectures/05-02-vgg-resnet.md)(VGG의 stage, basic block, projection(투영) shortcut, global average pooling(전역 평균 풀링)), [6.1장](06-01-image-data.md)(channel(채널)별 normalization, padding 뒤 자르기, 해로운 augmentation). [4.5장](../part04-deep-learning/04-05-optimizers-learning-rate.md)의 AdamW·cosine, [4.7장](../part04-deep-learning/04-07-training-stability.md)의 진단 순서, [4.10장](../part04-deep-learning/04-10-checkpoints-selection.md)의 checkpoint, [3.7장](../part03-ml-basics/03-07-precision-recall-f1.md)의 confusion matrix(혼동 행렬)도 링크로 빌려 쓴다 |
| 환경 | Python 3.14.6, PyTorch 2.11.0. 버전은 `book/code/requirements.txt`에 고정돼 있고 설치는 [예제 코드 안내](../code/README.md)를 따른다. 새 패키지는 없고 torchvision도 쓰지 않는다 |
| 데이터 | `data.py`가 seed로 만든다. 내려받는 파일이 없다 |
| 하드웨어 | CPU. graphics processing unit(GPU, 그래픽 처리 장치)이 없어도 된다 |
| 실행 시간 | Apple M5 Pro CPU(PyTorch CPU thread 6개)에서 `train.py --seeds 5`(seed 하나의 네 조건) 약 4분, 인자 없는 `train.py`(seed 5~9) 약 19분, `checks.py` 약 40초 |
| 코드 | [book/code/part06/06-02-build-cnn-classifier/](../code/part06/06-02-build-cnn-classifier/README.md)의 `data.py`, `models.py`, `train.py`, `checks.py` |

본문의 python 코드 블록은 각각 혼자 돌아간다. 실행 결과를 적은 블록은 스크립트의 함수와 같은 코드를 블록 안에 다시 적었다. 학습 결과는 스크립트의 출력에서만 옮겼고, 모두 위 환경에서 돌린 것이다.

## 1. 데이터: 생성 규칙·나누기·channel 통계

### 1.1 무엇이 class를 정하나

B′의 이미지 한 장은 단색 배경 위에 물체 하나를 그리고, 방해 점과 noise를 더해 만든다. class를 정하는 것은 물체의 모양과 무늬뿐이다. 나머지는 모두 무작위라서 모델이 그것으로 class를 맞힐 수 없다.

| 항목 | 값 |
|---|---|
| 이미지·class | 32×32 RGB, 값 0~1의 float32. label(라벨)은 0~9에서 고르게 뽑는다 |
| class를 정하는 모양 | 0 원판, 1 정사각형, 2 꼭짓점이 위인 삼각형, 3 고리(안 반지름 $0.55r$), 4 더하기(팔의 두께 $0.6r$) |
| class를 정하는 무늬 | 5 가로 줄무늬 원판, 6 세로 줄무늬 정사각형, 7 체크무늬 정사각형, 8 「/」 사선 줄무늬 원판, 9 「\」 사선 줄무늬 원판. 무늬는 주기 4픽셀(2픽셀 띠)이다 |
| 무작위 | 크기 $r \sim U(6, 12)$(정사각형은 반변 $0.85r$), 중심은 물체가 이미지 안에 들도록 $U(r, 32 - r)$, 배경색·물체색·무늬색, 무늬의 가로 위상 0~3, 방해 점 1~4개(반지름 1~2.5, 무작위 색, 물체 위에도), 밝기 × $U(0.7, 1.3)$, noise $N(0, 0.15^2)$. 끝에 0~1로 자른다 |
| 색의 대비 | 물체색은 배경색과, 무늬색은 물체색과 channel 평균 절대 차가 0.25 이상이 되도록 20번까지 다시 뽑는다 |
| 난수 | 호출마다 seed를 준 생성기 하나로 이미지 순서대로 뽑는다. 같은 (장 수, seed)면 같은 tensor(텐서)다 |

모양의 판정은 픽셀 중심 $(j + 0.5, i + 0.5)$로 한다. $i$는 행, $j$는 열 번호다. 원판은 중심에서 거리가 $r$ 이하인 픽셀이고, 다른 모양도 중심에서 잰 $dx$, $dy$의 부등식 몇 개로 정한다. 그 식은 §2.2의 코드에 있다.

![train에서 class 0부터 9까지 각각 처음 나오는 두 장, 위 줄 class 0~4, 아래 줄 class 5~9](../figures/06-02-examples.svg)

그림: train 5,000장에서 class마다 처음 나오는 두 장을 32×32 픽셀 그대로 그렸다. 위 줄이 모양 class 0~4, 아래 줄이 무늬 class 5~9다.

class 0(원판)과 3(고리), 2(삼각형)는 작고 noise가 세면 서로 비슷해진다. 무늬 class 5~9는 물체가 작아도 줄무늬가 2픽셀 띠로 남는다. 어느 class가 어렵고 쉬운지는 §5와 「실행 결과」의 class별 recall이 보여 준다.

### 1.2 나누기와 channel 통계

seed 6201로 만든 6,000장의 앞 5,000장을 train, 뒤 1,000장을 validation set(검증 세트)으로 쓴다. test set 2,000장은 seed 6202로 따로 만든다. 데이터 seed는 모델 seed와 상관없이 고정이다. 그래서 seed 5~9 사이의 차이는 초기값·batch 순서·augmentation 난수에서만 온다. test는 조건·seed마다 고른 checkpoint로 마지막에 한 번만 잰다. `data.py`의 출력은 다음과 같다.

```text
train (5000, 3, 32, 32) torch.float32 (5000,) torch.int64 class별 개수 [498, 506, 502, 500, 514, 499, 509, 464, 506, 502]
val (1000, 3, 32, 32) torch.float32 (1000,) torch.int64 class별 개수 [99, 108, 93, 107, 90, 102, 85, 111, 109, 96]
test (2000, 3, 32, 32) torch.float32 (2000,) torch.int64 class별 개수 [203, 204, 211, 204, 206, 186, 199, 188, 209, 190]
train channel 평균 [0.499, 0.4983, 0.4964] standard deviation [0.3105, 0.3105, 0.3097]
train 픽셀 값 범위 0.0 ~ 1.0 0인 비율 0.0622 1인 비율 0.0839
같은 seed로 다시 만들면 같은가 True
```

train의 class별 개수는 464~514장이다. label을 고르게 뽑았으니 class마다 500장 근처에서 흔들린다. test는 186~211장이다. normalization 값은 [6.1장 §3.1](06-01-image-data.md#31-channel마다-train-통계로)대로 channel마다 train 5,000장으로만 구한다. 세 channel의 평균이 0.50 근처, standard deviation이 0.31 근처로 거의 같다. 배경색과 물체색을 세 channel에서 같은 범위로 고르게 뽑았기 때문이다. 실제 사진은 channel마다 값이 다르므로 6.1장의 코드처럼 channel마다 구한다. 픽셀의 6.2%가 0, 8.4%가 1인 것은 noise와 밝기를 더한 뒤 0~1로 잘랐기 때문이다.

## 2. 입력 파이프라인과 augmentation

augmentation은 [6.1장 §4](06-01-image-data.md#4-이미지-augmentation)대로 train에만, batch를 만들 때마다 새로 뽑아 건다. 0~1 이미지에 건 뒤 normalize한다. augmentation 난수는 모델 seed마다 따로 seed를 준 생성기 하나에서만 나온다.

### 2.1 4픽셀 padding 뒤 무작위 자르기

He 등은 CIFAR-10 학습에 [24]번 문헌(Lee 등)의 단순한 data augmentation을 따른다고 밝힌다 [@He2016]. 이미지 네 변에 4픽셀씩 padding한 뒤, padding한 이미지나 그 좌우 반전에서 32×32를 무작위로 잘라 낸다 [@He2016]. Lee 등은 이전 최고 결과와 비교하려고 이미지 네 변에 0을 4픽셀씩 덧대고 학습 중에 corner cropping(모서리 자르기)과 무작위 뒤집기를 했다고 쓴다 [@Lee2015]. 이 장은 그 가운데 자르기를 쓰고, 뒤집기는 §2.2에서 따로 따진다. 구현은 [6.1장 §4.2](06-01-image-data.md#42-직접-구현-자르기뒤집기회전)의 padding 뒤 자르기에 예제마다 offset을 따로 뽑는 것만 더한다.

```python
import torch
import torch.nn.functional as F

def random_crop(x, pad, g):                              # 예제마다 offset을 따로 뽑는 padding 뒤 자르기
    B, _, H, W = x.shape
    p = F.pad(x, (pad, pad, pad, pad))                   # 네 변에 0을 pad픽셀씩
    oy, ox = torch.randint(0, 2 * pad + 1, (2, B), generator=g)   # 0 ~ 2·pad, (2, B) int64
    return torch.stack([p[b, :, oy[b]:oy[b] + H, ox[b]:ox[b] + W] for b in range(B)]), oy, ox

g = torch.Generator().manual_seed(0)
x = torch.rand(3, 3, 32, 32, generator=g) * 0.9 + 0.1    # 0이 없는 이미지 3장
y, oy, ox = random_crop(x, 4, g)
print(tuple(y.shape), oy.tolist(), ox.tolist(), (y == 0).float().mean(dim=(1, 2, 3)).tolist())
b, dy, dx = 0, oy[0].item() - 4, ox[0].item() - 4        # 첫 이미지는 (−dy, −dx)만큼 옮겨졌다
print(torch.equal(y[b, :, max(0, -dy):32 - max(0, dy), max(0, -dx):32 - max(0, dx)],
                  x[b, :, max(0, dy):32 - max(0, -dy), max(0, dx):32 - max(0, -dx)]))
_, oy, ox = random_crop(torch.zeros(20000, 1, 1, 1), 4, g)   # offset만 많이 뽑아 센다
print(len(set(zip(oy.tolist(), ox.tolist()))))
```

```text
(3, 3, 32, 32) [4, 3, 3] [5, 5, 4] [0.03125, 0.0615234375, 0.03125]
True
81
```

`torch.randint`는 low 이상 high 미만의 정수를 고르게 뽑는다 [@PyTorch2026u]. 그래서 offset은 0~8의 9가지이고, 가로세로를 따로 뽑으니 이미지 하나가 받을 수 있는 자르기는 $9 \times 9 = 81$가지다. offset이 4면 원래 자리이고, 4에서 벗어난 만큼 내용이 옮겨지며 반대쪽에 0이 들어온다. 첫 이미지는 offset (4, 5)라 내용이 왼쪽으로 1픽셀 옮겨지고 오른쪽 끝 한 열이 0이 되어, 0의 비율이 $32/1024 = 0.03125$다. 둘째 줄은 옮긴 만큼 원본과 겹치는 부분이 같다는 확인이다. 20,000번 뽑자 81가지가 모두 나왔다.

이 장의 이미지는 원래 0이 드물다(§1.2에서 6.2%). padding의 0은 배경색과 상관없이 검은 띠로 들어온다. 이 띠가 학습에 주는 영향은 이 장에서 나눠 재지 않았다.

### 2.2 좌우 뒤집기는 class마다 따진다

자연 사진의 classification에서 좌우 뒤집기는 흔한 augmentation이다([6.1장 §4.3](06-01-image-data.md#43-이름난-모델의-augmentation)). 하지만 [6.1장 §5](06-01-image-data.md#5-어떤-augmentation이-언제-해로운가)에서 본 대로 변환이 정답을 지키는지는 task와 class가 정한다. 내 데이터에 변환을 걸기 전에 class마다 묻는다. 「이 class의 이미지를 이렇게 바꾸면 여전히 이 class인가?」 B′에서는 생성 규칙이 있으니 이 물음에 코드로 답할 수 있다. 한 class를 그린 뒤 좌우로 뒤집고, 중심을 거울에 비춘 자리에 다른 class를 그려 같은 그림이 되는 class를 찾는다.

```python
import torch

j, i = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="xy")   # 열 번호, 행 번호 (32, 32)
def draw(c, r, cx, cy, ph):                              # B′ class c의 물체 mask와 무늬 mask
    dx, dy = j + 0.5 - cx, i + 0.5 - cy                  # 픽셀 중심에서 잰 위치
    disk, sq = dx**2 + dy**2 <= r * r, (dx.abs() <= 0.85 * r) & (dy.abs() <= 0.85 * r)
    tri = (dy >= -r) & (dy <= r) & (dx.abs() <= (dy + r) / 2)
    ring = disk & (dx**2 + dy**2 >= (0.55 * r) ** 2)
    plus = ((dx.abs() <= 0.3 * r) & (dy.abs() <= r)) | ((dy.abs() <= 0.3 * r) & (dx.abs() <= r))
    x, no = j + ph, torch.zeros_like(i)                  # 무늬는 가로로 ph만큼 민다
    p = [no, no, no, no, no, i // 2, x // 2, x // 2 + i // 2, (x + i) // 2, (x - i + 64) // 2][c] % 2 == 1
    m = [disk, sq, tri, ring, plus, disk, sq, sq, disk, disk][c]
    return torch.stack([m, m & p])                       # (2, 32, 32) bool

for c in range(10):
    flipped = draw(c, 9.0, 12.25, 15.0, 1).flip(-1)      # 좌우로 뒤집은 그림
    same = {d for d in range(10) for ph in range(4)      # 중심을 거울에 비춘 자리에 그린 class
            if torch.equal(flipped, draw(d, 9.0, 32 - 12.25, 15.0, ph))}
    print(c, "->", sorted(same), int(flipped[0].sum()), int(flipped[1].sum()))
```

```text
0 -> [0] 256 0
1 -> [1] 240 0
2 -> [2] 171 0
3 -> [3] 178 0
4 -> [4] 168 0
5 -> [5] 256 134
6 -> [6] 240 128
7 -> [7] 240 120
8 -> [9] 256 129
9 -> [8] 256 129
```

각 줄은 class, 뒤집은 그림과 같은 class, 물체 픽셀 수, 무늬 픽셀 수다. class 0~7은 뒤집어도 자기 class와 같았다. 원판·정사각형·삼각형·고리·더하기는 좌우 대칭이고, 가로 줄무늬는 뒤집어도 그대로이며, 세로 줄무늬와 체크무늬는 뒤집으면 무늬의 위상만 바뀐다. class 8과 9는 서로 바뀌었다. 「/」 사선을 좌우로 뒤집으면 「\」 사선이 되기 때문이다. 위치·색·방해 점·noise는 좌우로 고르게 뽑으므로 뒤집은 class 8 이미지는 class 9 이미지와 같은 distribution(분포)을 따른다.

그러니 모든 class에 뒤집기를 걸고 label을 그대로 두면, 「/」 무늬가 보이는 학습 입력의 절반쯤은 label 8, 절반쯤은 label 9를 단다. train의 class 8이 506장, 9가 502장이고 뒤집는 확률이 0.5이므로, 「/」로 보이는 입력 가운데 label 8의 비율은 expectation(기댓값)으로 $506/(506 + 502) \approx 0.502$다. 같은 모양에 두 label이 반쯤씩 붙으니 모양으로는 둘을 가를 수 없고, 8과 9의 recall은 0.5 근처로 떨어질 것이다. 「실행 결과」의 가설 H1이 이것을 잰다.

> **핵심** 기하 augmentation을 쓰기 전에 class마다 「이 변환 뒤에도 이 class인가」를 묻는다. 지키는 class와 바꾸는 class가 섞여 있으면 바꾸는 class만 빼거나 label을 함께 바꾼다. 평균 accuracy만 보면 일부 class의 손해가 가려지므로 class별 recall을 함께 본다.

## 3. 모델 둘

두 모델은 parameter 수를 맞췄다. 크기가 크게 다르면 구조의 차이와 크기의 차이를 가를 수 없기 때문이다. 둘 다 끝은 [5.2장 §2.3](../part05-architectures/05-02-vgg-resnet.md#23-11-convolution과-global-average-pooling)의 global average pooling과 fully connected layer(완전 연결 층) 하나다.

### 3.1 VGG형 w=16

VGG의 규칙([5.2장 §2](../part05-architectures/05-02-vgg-resnet.md#2-vgg의-설계-규칙))을 32×32 입력에 맞게 줄였다. 3×3 convolution은 stride 1, padding 1로 해상도를 지키고 [@Simonyan2015], 2×2 창·stride 2의 max pooling이 해상도를 반으로 줄이며 [@Simonyan2015], pooling을 지날 때마다 channel이 512에 이를 때까지 두 배가 된다 [@Simonyan2015]. stage는 셋이고 stage마다 3×3 convolution이 둘이다. 첫 stage의 channel 수를 w라 하고 w = 16으로 둔다.

VGG와 다른 곳이 둘 있다. 첫째, convolution마다 batch normalization(BN, 배치 정규화)을 둔다. BN은 VGG 논문에 없다. BN을 convolution 바로 뒤, activation function(활성화 함수) 앞에 두는 것은 He 등의 자리다 [@He2016]. BN 앞의 convolution은 [5.2장 §5.1](../part05-architectures/05-02-vgg-resnet.md#51-basic-block과-bn의-자리)대로 bias(편향)를 끈다. 둘째, VGG 끝의 fully connected layer 셋 대신 global average pooling과 fully connected layer 하나를 쓴다. 그래서 이 장의 「VGG형」은 VGG의 3×3·stage 규칙에 BN과 global average pooling을 더한 이 책의 구성이다.

```python
import torch
from torch import nn

def conv_bn_relu(c_in, c_out, stride=1):                 # 3×3, padding 1, BN 앞이라 bias 없음
    return [nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]

def vgg_small(w=16, K=10):                               # stage 셋: 3×3 conv 두 개 + 2×2 max pooling
    layers, c = [], 3
    for c_out in (w, 2 * w, 4 * w):
        layers += conv_bn_relu(c, c_out) + conv_bn_relu(c_out, c_out) + [nn.MaxPool2d(2)]
        c = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, K))

torch.manual_seed(5)
m, h = vgg_small(), torch.zeros(2, 3, 32, 32)
for layer in m:
    h = layer(h)
    if isinstance(layer, (nn.MaxPool2d, nn.Linear)):
        print(type(layer).__name__, tuple(h.shape))
print(sum(p.numel() for p in m.parameters()))
```

```text
MaxPool2d (2, 16, 16, 16)
MaxPool2d (2, 32, 8, 8)
MaxPool2d (2, 64, 4, 4)
Linear (2, 10)
72954
```

`nn.MaxPool2d(2)`는 stride를 주지 않았으므로 stride가 kernel(커널) 크기 2와 같다 [@PyTorch2026l]. 그래서 stage마다 32 → 16 → 8 → 4로 반이 된다. `nn.AdaptiveAvgPool2d(1)`은 입력 크기와 상관없이 1×1을 내고 출력 channel 수는 입력과 같으므로 [@PyTorch2026n] `(64, 4, 4)`가 64개 숫자가 된다. 그 뒤 `Linear(64, 10)`이 class마다 logit(로짓) 하나를 낸다.

parameter 수를 손으로 센다. bias 없는 3×3 convolution은 weight의 shape가 $(C_{\text{out}}, C_{\text{in}}, 3, 3)$이라 $9 C_{\text{in}} C_{\text{out}}$개다 [@PyTorch2026]. BN은 channel마다 $\gamma$·$\beta$ 둘이라 $2C$개다 [@PyTorch2026g].

$$\underbrace{432 + 2304}_{\text{stage 1}} + \underbrace{4608 + 9216}_{\text{stage 2}} + \underbrace{18432 + 36864}_{\text{stage 3}} = 71{,}856$$

convolution 여섯 개의 weight다. 여기에 BN 여섯 개와 `Linear(64, 10)`을 더한다.

$$2 \times (16 + 16 + 32 + 32 + 64 + 64) = 448, \qquad 64 \times 10 + 10 = 650$$

모두 72,954개로, 블록의 `numel` 합과 같다. 절반이 마지막 stage의 둘째 convolution($64 \times 64 \times 9 = 36{,}864$개) 하나에 있다.

### 3.2 ResNet-8

He 등의 CIFAR-10 network는 픽셀별 평균을 뺀 32×32 이미지를 받고 첫 layer(층)가 3×3 convolution이다 [@He2016]. 그 뒤에 3×3 convolution $6n$층을 feature map 크기 32·16·8에서 $2n$층씩 쌓고, filter 수는 각각 16·32·64다 [@He2016]. feature map을 줄이는 일은 stride 2 convolution이 하고 [@He2016], 끝은 global average pooling, 10-way fully connected layer, softmax(소프트맥스)이며 weight가 있는 layer가 모두 $6n + 2$개다 [@He2016]. He 등이 비교한 것은 $n = 3, 5, 7, 9$, 곧 20·32·44·56층이다 [@He2016]. 이 장은 같은 식에 $n = 1$을 넣어 stage마다 basic block([5.2장 §5](../part05-architectures/05-02-vgg-resnet.md#5-resnet의-block과-stage)) 하나를 둔 8층을 ResNet-8이라 부른다. 8층은 He 등이 잰 구성이 아니다.

shortcut도 다르다. He 등은 CIFAR-10에서 모든 shortcut을 identity로 써서 residual(잔차) 모델의 depth·width(너비)·parameter 수가 plain 모델과 똑같다 [@He2016]. 차원이 늘 때는 identity mapping을 하고 늘어난 차원을 0으로 채우는 option A다 [@He2016]. 이 장은 shape가 바뀌는 두 block에 1×1 convolution projection shortcut(option B, [5.2장 §5.2](../part05-architectures/05-02-vgg-resnet.md#52-shape가-바뀔-때-projection-shortcut))을 쓴다. 5.2장의 `BasicBlock`을 그대로 쓰기 위해서다.

```python
import torch
from torch import nn

class BasicBlock(nn.Module):                             # 5.2장 §5.2와 같은 block
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                               nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out))
        same = stride == 1 and c_in == c_out
        self.shortcut = nn.Identity() if same else nn.Sequential(   # shape가 바뀌면 1×1 stride 2 projection
            nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))

torch.manual_seed(5)
m = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),   # stem
                  BasicBlock(16, 16), BasicBlock(16, 32, 2), BasicBlock(32, 64, 2),
                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
print([tuple(m[:k](torch.zeros(2, 3, 32, 32)).shape[1:]) for k in (4, 5, 6, 9)])
print(*[sum(p.numel() for p in mod.parameters()) for mod in (m, m[3].shortcut, m[4].shortcut, m[5].shortcut)])
```

```text
[(16, 32, 32), (32, 16, 16), (64, 8, 8), (10,)]
78042 0 576 2176
```

위 코드에서 `nn.Sequential` 맨 앞의 3×3 convolution·BN·ReLU는 입력 이미지를 처음 받는 부분이고, 이 장에서는 stem이라 부른다. 출력은 첫 block 뒤 `(16, 32, 32)`(첫 block은 shape를 바꾸지 않아 stem 뒤와 같다), 둘째 block 뒤 `(32, 16, 16)`, 셋째 block 뒤 `(64, 8, 8)`이다. VGG형은 max pooling으로 세 번 줄여 마지막 feature map이 4×4였고, ResNet-8은 stride 2 convolution으로 두 번 줄여 8×8에서 global average pooling을 한다. weight layer는 stem 1개, block 셋의 3×3 convolution 6개, `Linear` 1개로 8개다. projection shortcut의 1×1 convolution은 [5.2장 §5.4](../part05-architectures/05-02-vgg-resnet.md#54-bottleneck-block)의 ResNet-50 셈처럼 세지 않는다.

손으로 세면 stem이 $432 + 32 = 464$개, 첫 block이 $2 \times (2304 + 32) = 4{,}672$개다. 둘째 block은 3×3 둘이 $4608 + 9216$, BN 둘이 128, shortcut이 $16 \times 32 + 64 = 576$개로 14,528개다. 셋째 block은 3×3 둘이 $18432 + 36864$, BN 둘이 256, shortcut이 2,176개로 57,728개다. `Linear` 650개까지 더하면 다음과 같다.

$$464 + 4672 + 14528 + 57728 + 650 = 78{,}042$$

두 모델의 차이 5,088개 가운데 2,752개가 projection shortcut이다.

### 3.3 크기를 맞춘 비교의 범위

72,954개와 78,042개는 7% 차이다. 수로만 보면 w = 17(82,256개)이 조금 더 가깝지만, w = 16이면 stage의 channel이 16·32·64로 ResNet-8과 같다. 두 모델은 크기 말고도 다르다. VGG형은 3×3 convolution이 6개, ResNet-8은 7개이고(stem 포함), 해상도를 줄이는 방법과 마지막 feature map의 크기가 다르다. 그래서 두 모델의 차이를 「residual connection(잔차 연결)의 효과」로 읽지 않는다. 그 효과만 떼어 보려면 같은 모델에서 덧셈만 뺀 plain 모델과 비교해야 하고, 그 실험은 [5.2장 §3.2](../part05-architectures/05-02-vgg-resnet.md#32-작은-실험-mnist에서-plain-8-plain-20-residual-20)에 있다. 이 장의 비교는 「비슷한 크기의 두 흔한 설계를 같은 학습 설정으로 돌리면」까지다.

## 4. 학습 루프와 점검

### 4.1 루프와 학습 설정

루프는 [4.11장 §4](../part04-deep-learning/04-11-build-training-loop.md#4-학습-루프)의 `train_one_epoch`과 같다. 다른 곳은 셋이다. batch를 모델에 넣기 전에 augmentation과 normalization을 걸고, optimizer(옵티마이저)는 AdamW, learning rate(학습률)는 step마다 cosine으로 줄인다. AdamW가 weight decay(가중치 감쇠)를 gradient(기울기) 계산 밖에서 하는 까닭은 [4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)에서, cosine annealing은 [4.5장 §5.2](../part04-deep-learning/04-05-optimizers-learning-rate.md#52-step-decay와-cosine)에서 보았다.

| 항목 | 값 |
|---|---|
| optimizer | AdamW, learning rate 0.001, weight decay 0.05, 나머지는 기본값. 모든 parameter에 같은 weight decay |
| schedule | `CosineAnnealingLR(T_max=585, eta_min=0)`, batch마다 `step()` |
| batch | 128, `shuffle=True`, seed를 준 `generator`, `num_workers=0`, `drop_last=True` |
| 길이 | 15 epoch × 39 step = 585 step |
| loss(손실) | `CrossEntropyLoss`(기본 평균) |
| 고르기 | epoch마다 validation accuracy, 지금까지 최고보다 클 때만 best를 바꾼다 |

이 값은 조건마다 고르지 않고 모든 조건에 같게 고정했다. 조건마다 learning rate나 epoch 수를 따로 고르면 차이가 조건에서 왔는지 고르기에서 왔는지 가를 수 없다. 조건마다 다시 고르는 일은 hyperparameter(하이퍼파라미터) 고르기이고 12.3장에서 본다. PyTorch의 `AdamW` 기본값은 learning rate 0.001, weight decay 0.01이다 [@PyTorch2026f]. 이 장은 weight decay만 0.05로 키웠다. bias와 BN parameter를 weight decay에서 빼는 param group 나누기([4.6장 §6.3](../part04-deep-learning/04-06-regularization-normalization.md#63-param-group으로-나누기))는 하지 않았다.

`drop_last=True`와 schedule 길이를 한 블록에서 본다.

```python
import math
import torch
from torch.utils.data import DataLoader, TensorDataset

ds = TensorDataset(torch.zeros(5000, 1))
for drop in (False, True):                               # 5,000 = 39 × 128 + 8
    dl = DataLoader(ds, batch_size=128, shuffle=True, drop_last=drop, generator=torch.Generator().manual_seed(5))
    print(drop, len(dl), [len(b[0]) for b in dl][-1])
w = torch.nn.Parameter(torch.ones(1))                    # gradient가 늘 0인 weight 하나
opt = torch.optim.AdamW([w], lr=1e-3, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15 * len(dl), eta_min=0.0)
lrs = []
for step in range(15 * len(dl)):                         # 15 epoch × 39 step = 585
    lrs.append(sched.get_last_lr()[0])                   # 이 step에 쓰는 learning rate
    w.grad = torch.zeros(1)
    opt.step()
    sched.step()
print([f"{lrs[k]:.3g}" for k in (0, 39, 292, 584)])
print(f"{sum(lrs):.4f}", f"{w.item():.4f}", f"{math.exp(-0.05 * sum(lrs)):.4f}")
```

```text
False 40 8
True 39 128
['0.001', '0.000989', '0.000501', '7.21e-09']
0.2930 0.9855 0.9855
```

5,000장을 128장씩 나누면 39개가 차고 8장이 남는다. `drop_last=False`면 마지막 batch가 8장인 40 step, `True`면 128장짜리 39 step이다. 8장짜리 batch는 BN이 channel마다 평균을 내는 예제가 적어 batch 통계가 크게 흔들리므로([4.6장 §4.3](../part04-deep-learning/04-06-regularization-normalization.md#43-출력이-batch의-다른-예제에-기댄다)) 버렸다. 섞는 순서가 epoch마다 다르니 빠지는 8장도 epoch마다 다르다. `CosineAnnealingLR`의 `T_max`는 최대 iteration 수이고 `eta_min` 기본값은 0이다 [@PyTorch2026f]. 그래서 `T_max`를 epoch 수가 아니라 전체 step 수 $15 \times 39 = 585$로 주고 batch마다 `step()`을 부른다. learning rate는 첫 step에 0.001, 둘째 epoch의 첫 step에 0.000989, 가운데(step 292)에 0.000501이고, 마지막 step에는 거의 0이다.

마지막 줄은 weight decay의 세기다. gradient가 늘 0인 weight 하나는 학습 내내 decay만 받아 0.9855배가 되었다. PyTorch의 `AdamW`는 step마다 learning rate와 weight decay의 곱만큼 parameter를 줄이므로([4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)) 학습 전체의 배율은 다음과 같다.

$$\prod_t (1 - 0.05\,\eta_t) \approx \exp\Big(-0.05 \sum_t \eta_t\Big) = \exp(-0.05 \times 0.2930) \approx 0.9855$$

$\eta_t$는 step $t$의 learning rate이고, 합 0.2930은 블록이 더한 585개 값이다. weight decay 0.05라는 숫자만 보면 커 보이지만, learning rate가 0.001이라 15 epoch 동안 weight를 1.5%쯤만 줄인다.

### 4.2 학습 전에 세 가지를 점검한다

[4.7장 §7](../part04-deep-learning/04-07-training-stability.md#7-진단-순서)의 진단 순서에서 앞 단계 셋을 학습 전에 해 둔다. 기준은 실행 전에 정했다.

**C1 첫 loss.** class 10개에 모두 $1/10$을 주는 모델의 loss는 $\log 10 \approx 2.3026$이다. 학습 첫 step의 batch loss(update 전)가 2.3026 ± 0.3 안이면 통과로 정했다. seed 5의 네 조건은 2.4189, 2.4003, 2.3947, 2.3878로 모두 안에 들었다. 다섯 seed 20번의 범위는 2.3106~2.4189였다. 4.11장의 MLP(2.30~2.35)보다 조금 높다. 첫 loss가 $\log 10$보다 높은 까닭을 logit이 퍼진 정도로 읽는 법은 [4.11장 §3](../part04-deep-learning/04-11-build-training-loop.md#3-loss와-optimizer)에 있다.

**C2 parameter 수.** §3의 손 계산이 `numel` 합과 같은지 본다. `checks.py`와 `models.py` 모두 72,954개와 78,042개로 같았다. `torch.numel`은 tensor의 원소 수를 돌려준다 [@PyTorch2026i].

**C3 작은 batch 하나를 외우나.** seed 5의 train loader가 내는 첫 batch 128장(augmentation 없음)을 학습과 같은 AdamW 설정으로 200 step 학습한다. 그 batch의 accuracy가 1.0, loss가 0.05 아래로 가면 통과로 정했다.

```text
batch (128, 3, 32, 32) class별 개수 [18, 10, 4, 16, 10, 11, 20, 14, 12, 13]
vgg: step별 loss 1: 2.4189, 25: 0.4358, 50: 0.0656, 100: 0.0153, 200: 0.0052 · 그 batch accuracy train mode 1.0000, eval mode 1.0000
resnet8: step별 loss 1: 2.3836, 25: 0.7700, 50: 0.1424, 100: 0.0192, 200: 0.0055 · 그 batch accuracy train mode 1.0000, eval mode 1.0000
parameter 수 numel 72954 78042 손 계산 72954 78042
```

두 모델 모두 200 step 뒤 loss가 0.0052·0.0055로 기준 0.05 아래였고, 그 batch 128장을 train mode와 eval mode 모두에서 다 맞혔다. VGG형은 50 step에 이미 0.0656이었다. VGG형의 step 1 loss 2.4189는 seed 5 (가)의 첫 loss와 같다. 같은 seed, 같은 첫 batch, augmentation 없음이라 같은 계산이기 때문이다. 이 점검을 통과해도 generalization(일반화)이 된다는 뜻은 아니고, 루프가 parameter를 데이터에 맞춰 바꾼다는 것만 보인다([4.11장 §4](../part04-deep-learning/04-11-build-training-loop.md#4-학습-루프)).

### 4.3 best checkpoint를 메모리에 둔다

epoch마다 validation 1,000장의 accuracy를 재어 지금까지의 최고보다 클 때만 best를 바꾼다. 같으면 앞 epoch를 그대로 둔다. 15 epoch를 모두 돌고 나서 best를 쓰므로 early stopping(조기 종료)은 하지 않는다. 고르는 기준이 validation accuracy인 것은 [4.11장 §6.1](../part04-deep-learning/04-11-build-training-loop.md#61-validation-accuracy가-가장-높은-epoch를-저장한다)과 같다. 이 장은 이어 학습을 하지 않으므로 파일 대신 메모리에 `copy.deepcopy(model.state_dict())`로 둔다. `state_dict()`가 사본이 아니라 parameter에 대한 참조라서 복사해야 한다는 것은 [4.10장 §1.3](../part04-deep-learning/04-10-checkpoints-selection.md#13-저장하고-불러오는-법)에서 보았다.

seed 5의 (나) 로그는 다음과 같다. 별표는 그때까지 validation accuracy가 가장 높아 best를 바꾼 epoch다.

```text
[(나) vgg, 자르기 1, 뒤집기 0 · seed 5]
  epoch  1/15 · train loss 1.8336 · val loss 1.3782 · val acc 0.5540 *
  epoch  2/15 · train loss 1.1624 · val loss 1.1663 · val acc 0.6000 *
  epoch  3/15 · train loss 0.8815 · val loss 0.7736 · val acc 0.7390 *
  epoch  4/15 · train loss 0.6942 · val loss 0.8124 · val acc 0.6800
  epoch  5/15 · train loss 0.5763 · val loss 0.6644 · val acc 0.7690 *
  epoch  6/15 · train loss 0.4712 · val loss 0.4686 · val acc 0.8510 *
  epoch  7/15 · train loss 0.3723 · val loss 0.3998 · val acc 0.8540 *
  epoch  8/15 · train loss 0.3247 · val loss 0.3363 · val acc 0.8920 *
  epoch  9/15 · train loss 0.2789 · val loss 0.3067 · val acc 0.8960 *
  epoch 10/15 · train loss 0.2464 · val loss 0.2726 · val acc 0.9150 *
  epoch 11/15 · train loss 0.2272 · val loss 0.2187 · val acc 0.9350 *
  epoch 12/15 · train loss 0.2047 · val loss 0.2030 · val acc 0.9350
  epoch 13/15 · train loss 0.2015 · val loss 0.1944 · val acc 0.9430 *
  epoch 14/15 · train loss 0.1934 · val loss 0.2000 · val acc 0.9370
  epoch 15/15 · train loss 0.1906 · val loss 0.1901 · val acc 0.9450 *
  첫 loss 2.4003 · 고른 epoch 15 · val acc 0.9450 · train acc 0.9682 · test acc 0.9450 (loss 0.1951) · 차이 +0.0232
```

validation accuracy는 epoch 4(0.6800)처럼 중간에 떨어졌다가 다시 오르기도 했다. 마지막 세 epoch는 0.9430, 0.9370, 0.9450으로 0.008 안에 있었다. validation 1,000장에서 accuracy 0.94의 standard error(표준 오차)는 다음과 같다([3.6장 §8.1](../part03-ml-basics/03-06-evaluation-design.md#81-점수-하나의-흔들림)).

$$\sqrt{\frac{0.94 \times 0.06}{1000}} \approx 0.0075$$

끝 몇 epoch 사이의 순위는 이 흔들림과 같은 크기의 차이로 정해진다. 그래서 조건과 seed 20번에서 고른 epoch는 11~15로 흩어졌다. 마지막 줄의 「차이」는 train accuracy에서 test accuracy를 뺀 값이고, §5에서 정의한다.

## 5. 평가: accuracy·confusion matrix·class별 recall

학습이 끝나면 고른 weight를 불러 test 2,000장을 한 번 잰다. `evaluate`는 [4.11장 §5](../part04-deep-learning/04-11-build-training-loop.md#5-평가-루프)의 함수와 같다. eval mode와 `torch.no_grad()` 안에서 loss, accuracy, `torch.bincount`로 센 confusion matrix를 내고, eval mode의 BN은 학습 중 모은 running 통계로 normalize한다([4.6장 §4.2](../part04-deep-learning/04-06-regularization-normalization.md#42-학습-모드와-eval-모드)). 예측은 logit의 `argmax`이고, 최댓값이 여럿이면 첫 index를 돌려준다 [@PyTorch2026u]. 행이 정답, 열이 예측이며 대각선을 행의 합으로 나누면 class별 recall이다([3.7장 §2.1](../part03-ml-basics/03-07-precision-recall-f1.md#21-두-비율의-정의)).

이 장은 test에 더해 train accuracy도 고른 weight로 잰다. augmentation을 끄고 eval mode로 train 5,000장을 다시 넣어 잰 값이다. 학습 로그의 train loss는 augmentation을 켠 채 train mode로 모은 epoch 평균이라 test와 같은 조건이 아니다([4.9장 §1.2](../part04-deep-learning/04-09-learning-curves.md#12-점-하나는-무엇으로-잰-값인가)). train accuracy에서 test accuracy를 뺀 값이 train-test 차이다. 차이가 크면 모델이 train 예제에 맞춰진 만큼이 새 예제로 옮겨 가지 않은 것이다([3.5장 §2.1](../part03-ml-basics/03-05-overfitting-generalization.md#21-두-가지-실패), [4.9장 §2.2](../part04-deep-learning/04-09-learning-curves.md#22-벌어진다)).

seed 5의 (다)를 confusion matrix로 본다.

![조건 (다) seed 5의 test confusion matrix, 정답 8과 9가 서로 바뀐 칸이 크다](../figures/06-02-confusion.svg)

그림: 조건 (다)(VGG형, 자르기 + 좌우 뒤집기) seed 5의 고른 weight로 잰 test 2,000장의 confusion matrix다. 행이 정답, 열이 예측이다. 파란 칸이 맞힌 수, 빨간 칸이 틀린 수이고 진할수록 많다.

오른쪽 아래 2×2가 §2.2에서 예상한 모습이다. 정답 8인 209장 가운데 102장을 8로, 105장을 9로 예측했다. 정답 9인 190장 가운데 86장을 9로, 103장을 8로 예측했다. 두 class 사이를 거의 동전 던지듯 고른 것이다. 다섯 seed를 합하면 8을 9로 본 것이 520개, 9를 8로 본 것이 480개로, (다)에서 틀린 1,622개의 62%였다. 나머지 틀림은 대부분 모양 class 0~4 사이에 있다. 이 그림에서는 정답 0(원판)을 2(삼각형)로 본 15개, 3(고리)으로 본 10개가 컸다.

모양 class 0~4 사이의 혼동은 네 조건 모두에서 보였다. 뒤집기를 쓰지 않은 세 조건에서 다섯 seed를 합해 가장 많이 틀린 쌍은 (가)와 (나)가 정답 0을 3으로 본 것(59개, 81개), (라)가 정답 0을 2로 본 것(86개)이었다. 다섯 seed 평균의 class별 recall에서 class 0은 (다)의 8·9를 빼면 네 조건 모두에서 가장 낮았고(0.795~0.835), 무늬 class 5~9는 (다)의 8·9를 빼면 0.986 이상이었다. 이 장은 틀린 예를 물체 크기나 방해 점의 위치로 나눠 세지 않았다. 어떤 예를 틀렸는지 보려면 `train.py --json`이 남기는 test 예측으로 틀린 이미지를 골라 본다.

## 실행 결과

**실행 조건.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32. 데이터는 B′ train 5,000·validation 1,000(데이터 seed 6201), test 2,000(데이터 seed 6202)이고, 모델 seed는 5~9다(초기값, batch 순서, augmentation 난수). 학습 설정은 §4.1의 표와 같다. 설정·가설·측정은 실행 전에 정해 두었다. seed 5의 네 조건을 새 프로세스로 한 번 더 돌린 출력과, 인자 없는 `train.py`로 seed 5~9를 한 프로세스에서 다시 돌린 출력이 seed마다 따로 돌린 출력과 「시간」 줄을 빼고 글자까지 같았다.

가설 H1은 실행 전에 세웠다. (다)의 test class 8·9 recall 평균이 (나)보다 0.3 이상 낮다는 것이고, 같은 seed끼리 비교해 다섯 seed 모두에서 성립해야 한다. 이 가설은 생성 규칙을 정할 때 같은 설정을 다른 데이터 seed(9201·9202)와 모델 seed 0·1로 돌린 예비 실행에서 세웠다. 아래 결과는 그와 겹치지 않는 데이터 seed와 모델 seed로 다시 돌린 것이다. 자르기의 효과(M1), 뒤집기가 class 0~7에 준 영향(M2), 두 모델의 차이(M3), train-test 차이와 헷갈린 쌍(M4)은 가설 없이 잰 측정이다.

**표 1.** 조건별 결과(seed 5~9, 고른 weight로 잰 값).

| 조건 | test accuracy | train accuracy | train − test | recall 0~7 평균 | recall 8·9 평균 | 고른 epoch |
|---|---|---|---|---|---|---|
| (가) VGG형, 없음 | 0.9376 ± 0.0139 | 0.9991 ± 0.0010 | 0.0615 ± 0.0139 | 0.9257 ± 0.0165 | 0.9928 ± 0.0034 | 14, 14, 12, 15, 12 |
| (나) VGG형, 자르기 | 0.9329 ± 0.0082 | 0.9622 ± 0.0053 | 0.0293 ± 0.0053 | 0.9192 ± 0.0094 | 0.9952 ± 0.0025 | 15, 11, 14, 15, 13 |
| (다) VGG형, 자르기 + 뒤집기 | 0.8378 ± 0.0066 | 0.8674 ± 0.0042 | 0.0296 ± 0.0045 | 0.9275 ± 0.0069 | 0.4839 ± 0.0288 | 12, 13, 14, 14, 14 |
| (라) ResNet-8, 자르기 | 0.9348 ± 0.0062 | 0.9504 ± 0.0056 | 0.0156 ± 0.0027 | 0.9211 ± 0.0078 | 0.9967 ± 0.0013 | 15, 15, 12, 13, 14 |

값은 seed 5~9의 평균 ± standard deviation(seed 수 − 1로 나눔)이다. test accuracy의 범위는 (가) 0.9145~0.9495, (나) 0.9240~0.9450, (다) 0.8330~0.8475, (라) 0.9265~0.9425였다. train accuracy는 고른 weight를 eval mode로 두고 augmentation 없이 train 5,000장에서 잰 값이다. 고른 epoch는 seed 5, 6, 7, 8, 9 순서다.

표 1에서 읽을 것은 다섯이다.

- **H1이 성립했다.** 다섯 seed 모두에서 (다)의 class 8·9 recall 평균이 (나)보다 0.4639~0.5402 낮았다. (다)의 값 0.4839는 §2.2에서 예상한 0.5 근처다. test accuracy는 (나)보다 seed마다 0.0795~0.1120 낮았다(평균 0.0951). test에서 class 8·9는 $(209 + 190)/2000 \approx 0.20$이므로, 그 절반을 틀리면 accuracy가 약 0.10 떨어진다. 손해의 거의 전부가 두 class에서 왔다. validation accuracy도 0.8480 ± 0.0021로 함께 낮아서, validation으로 epoch를 고르는 것으로는 이 손해를 피할 수 없었다. 정답을 바꾸는 변환은 고르기가 아니라 변환을 정할 때 막아야 한다.
- **M1: 자르기는 test accuracy를 올리지 않았다.** (나)에서 (가)를 빼면 $-0.0047 \pm 0.0083$이었고, 네 seed에서 낮고 한 seed(8)에서 0.0095 높았다. 대신 train-test 차이는 다섯 seed 모두에서 줄었다(seed마다 0.0259~0.0547). (가)는 train 5,000장을 거의 다 맞혔고(0.9991), (나)는 0.9622였다. 자르기가 train에 맞추기 어렵게 만들었지만 그만큼 test가 오르지는 않은 것이다. B′는 물체가 이미지 안 어디에나 놓이도록 위치를 처음부터 고르게 뽑는다. 그래서 위치를 바꾼 사본이 5,000장에 없던 변화를 많이 보태지 못한 것으로 볼 수 있다. 숫자를 가운데에 놓은 MNIST에서는 같은 종류의 이동이 다섯 seed 모두에서 test accuracy를 올렸다([6.1장 §5.2](06-01-image-data.md#52-실험-mnist의-이동뒤집기회전)). 이 해석은 「바꿔 보기」 2·3으로 확인할 수 있다.
- **M2: 뒤집기는 class 0~7에 거의 영향이 없었다.** (다)의 class 0~7 recall 평균은 (나)보다 $+0.0083 \pm 0.0111$이었다. 네 seed에서 높고 한 seed(5)에서 낮아, 차이가 seed 사이 흔들림과 같은 크기다. 정답을 지키는 class에는 해가 없었고, 해는 정답이 바뀐 두 class에만 몰렸다. 평균 accuracy 하나로 보면 「뒤집기가 0.095 해롭다」지만, class별로 보면 「두 class를 망가뜨리고 나머지는 그대로」다.
- **M3: 두 모델의 차이는 일정하지 않았다.** (라)에서 (나)를 빼면 $+0.0019 \pm 0.0082$였고, seed별로 −0.0060~+0.0155로 두 seed에서 높고 세 seed에서 낮았다. 이 설정(5,000장, 15 epoch, 크기를 맞춘 얕은 두 모델)에서는 구조를 바꾼 차이가 seed 사이 흔들림보다 크지 않았다. ResNet-8은 (나)보다 train accuracy가 낮고(0.9504 대 0.9622) train-test 차이는 0.0156으로 네 조건 가운데 가장 작았다. 학습 시간은 VGG형의 약 1.6배였다.
- **M4: 틀리는 곳은 모양 class다.** §5에서 본 대로 뒤집기를 쓰지 않은 세 조건에서 가장 많이 틀린 쌍은 모두 class 0(원판)과 2·3 사이였다. 무늬 class 5~9는 (다)의 8·9를 빼면 다섯 seed 평균 recall이 0.986 이상이었다. 이 데이터에서는 무늬 class보다 모양 class가 더 어려웠다.

![seed 5의 네 조건에서 epoch별 train loss와 validation accuracy](../figures/06-02-curves.svg)

그림: seed 5의 learning curve(학습 곡선). 위는 augmentation을 켠 채 train mode로 잰 epoch 평균 train loss, 아래는 epoch 끝의 validation accuracy다. 동그라미는 고른 epoch다.

seed 5의 epoch 15 train loss는 (가) 0.0604, (나) 0.1906, (라) 0.2913, (다) 0.3801이었다. augmentation 없는 (가)의 train loss가 가장 낮게 내려갔다. 같은 이미지를 늘 같은 모습으로 보니 외우기가 가장 쉽다. (다)는 train loss가 가장 높게 남았고, validation accuracy가 epoch 11 뒤로 0.84 근처에서 멈췄다. 이 높이는 learning rate나 epoch 수가 아니라 데이터가 정한 것이다. 「/」로 보이는 학습 입력에 label 8과 9가 반쯤씩 붙어 있으니(§2.2), 더 학습해도 validation의 class 8·9를 가를 단서가 생기지 않는다. class 8·9가 validation의 $(109 + 96)/1000 \approx 0.21$이므로, 그 절반을 틀리면 나머지 class를 모두 맞혀도 accuracy가 0.90을 넘기 어렵다.

**시간.** 학습 하나(585 step과 epoch마다 validation 평가)는 seed별 실행, seed 5 재실행, 한 프로세스 전체 실행을 통틀어 VGG형이 46.2~51.6초, ResNet-8이 76.0~85.4초였다. 평가 없이 20 step만 돌린 시간 재기 실행에서 step 하나는 VGG형 81~84ms, ResNet-8 130ms였다. seed 하나의 네 조건은 3분 42초~3분 55초였고, seed마다 새 프로세스로 돌린 seed 5~9 전체는 18분 44초였다. 인자 없는 `train.py`로 seed 5~9를 한 프로세스에서 돌리면 19분 23초였다. 시간은 실행마다 조금씩 다르다.

## 바꿔 보기

항목마다 seed 5~9로 돌리고 validation set으로 비교한다. test는 바꾼 설정을 하나로 정한 뒤에만 잰다. 아래 항목은 이 장이 결과를 재지 않았다.

1. **뒤집기와 함께 label 바꾸기.** `random_hflip`이 뒤집은 예제 가운데 label이 8이면 9로, 9면 8로 바꾼다. 관찰할 것은 class 8·9의 recall이 (나) 수준으로 돌아오는지, class 0~7의 recall과 train-test 차이가 (나)와 어떻게 다른지다. 정답을 함께 바꾸면 그 변환은 다시 정답을 지키는 augmentation이 된다.
2. **train을 1,000장으로.** `load_splits`에서 train을 앞 1,000장만 쓰고 epoch 수는 step 수가 같도록 늘린다. 관찰할 것은 (가)와 (나)의 test accuracy 차이와 train-test 차이다. 예제가 적을수록 같은 위치·크기 조합을 덜 보므로, 자르기가 보태는 것이 커지는지 본다.
3. **물체 위치를 가운데로.** `make`에서 중심을 $16 \pm 2$로 좁혀 새 데이터를 만든다. 관찰할 것은 (가)가 test에서 가장자리 근처 물체를 얼마나 틀리는지와 (나)와의 차이다. 위치가 이미 무작위인 B′에서 자르기가 더한 것이 적었다면, 위치가 좁은 데이터에서는 어떤가. test도 같은 규칙으로 만들지, 원래 규칙으로 만들지에 따라 무엇을 재는 실험인지가 달라진다.
4. **augmentation을 test에도.** test 이미지에 자르기를 한 번 걸고 잰다. 관찰할 것은 accuracy가 얼마나 떨어지는지다. 여러 offset의 예측을 평균하는 test-time augmentation([6.1장 §4.3](06-01-image-data.md#43-이름난-모델의-augmentation))과 비교하고, inference(추론) 비용이 몇 배가 되는지도 센다.
5. **normalization 없이.** `mean`을 0, `std`를 1로 두어 0~1 그대로 넣는다. 관찰할 것은 첫 loss, 처음 몇 epoch의 validation accuracy, 최종 test accuracy다. 모든 convolution 뒤에 BN이 있는 모델에서 입력 normalization이 얼마나 중요한지 본다.
6. **더 깊게, 또는 덧셈을 빼고.** `resnet_small(n=3)`(ResNet-20, parameter 272,474개)과 `BasicBlock.forward`에서 shortcut을 더하지 않은 plain 모델을 같은 설정으로 학습한다. 관찰할 것은 epoch 평균 train loss가 어디까지 내려가는지와 test accuracy다. 15 epoch로 충분한지는 learning curve로 판단한다.
7. **BN 빼기.** `conv_bn_relu`에서 `BatchNorm2d`를 빼고 convolution의 bias를 켠다. 관찰할 것은 첫 loss, learning rate 0.001에서 학습이 되는지, 같은 epoch에서의 validation accuracy다.
8. **width 두 배.** `vgg_small(w=32)`로 바꾼다. parameter가 약 4배(손으로 먼저 세어 본다)가 될 때 train accuracy와 test accuracy가 어떻게 움직이는지, 학습 시간이 몇 배인지 본다.
9. **MPS.** macOS 기기에서 `torch.backends.mps.is_available()`이 참이면 모델과 batch를 `mps`로 옮겨 step당 시간을 CPU와 비교한다. batch 128, parameter 7만 개에서 어느 쪽이 빠른지, 결과가 CPU와 같은지 본다([2.5장 §5.4](../part02-math-and-tools/02-05-pytorch-basics.md#54-cpu와-mps의-결과는-같은가)).

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| validation set과 test set | validation 1,000장은 epoch를 고르는 데 썼다. test 2,000장은 따로 만들어 두었다가 조건·seed마다 고른 weight로 한 번만 쟀다. 「바꿔 보기」의 비교도 validation으로 한다 |
| augmentation과 test 입력 | augmentation은 train에만, batch마다 새로 건다. validation과 test는 원래 이미지 그대로 넣는다. test에도 거는 것은 test-time augmentation이라는 다른 방법이다 |
| 로그의 train loss와 train accuracy | 로그의 train loss는 augmentation을 켠 채 train mode로 모은 epoch 평균이다. train-test 차이에 쓴 train accuracy는 고른 weight를 eval mode로 두고 augmentation 없이 다시 잰 값이다. 같은 조건에서 잰 값끼리만 뺀다 |
| 논문 수치와 이 장 수치 | He 등의 CIFAR-10 결과는 실제 사진 5만 장, 20층 이상, 64k iteration의 stochastic gradient descent(SGD, 확률적 경사 하강법) 학습에서 잰 test set error다 [@He2016]. 이 장은 합성 이미지 5,000장, 8층, 585 step이다. 데이터·모델·학습이 모두 달라 나란히 비교하지 않는다 |
| 합성 데이터의 accuracy와 실제 사진의 accuracy | B′는 단색 배경, 물체 하나, 모양으로 정해지는 class라 실제 사진보다 쉽다. 이 장의 0.9대 accuracy는 같은 모델이 실제 사진에서 낼 값이 아니다. 이 장에서 옮겨 갈 것은 숫자가 아니라 절차(class별 정답 점검, 같은 설정의 조건 비교, class별 recall)다 |
| 구조 비교와 residual connection의 효과 | VGG형과 ResNet-8은 크기만 맞췄고 convolution 수, 줄이는 방법, 마지막 feature map 크기가 다르다. residual connection의 효과는 덧셈만 뺀 비교(5.2장 §3.2, 바꿔 보기 6)로 본다 |

## 정리

- B′는 모양과 무늬가 class를 정하고 색·밝기·위치·크기·방해 점·noise가 무작위인 32×32 컬러 이미지다. seed 6201의 앞 5,000·뒤 1,000을 train·validation, seed 6202의 2,000을 test로 쓰고, channel별 normalization 값은 train으로만 구했다.
- 자르기는 4픽셀 padding 뒤 예제마다 81가지 offset 가운데 하나로 32×32를 자른다. 좌우 뒤집기는 class 0~7의 정답을 지키고 class 8·9를 서로 바꾼다. 생성 규칙이 있으면 class마다 뒤집은 그림이 어느 class인지 코드로 확인할 수 있다.
- VGG형 w=16(3×3 convolution 둘씩 세 stage, BN, max pooling, global average pooling)은 72,954개, ResNet-8(stem과 basic block 셋, projection shortcut, global average pooling)은 78,042개다. 손 계산과 `numel`이 같았다.
- 학습은 AdamW(learning rate 0.001, weight decay 0.05), 585 step의 cosine schedule, batch 128, 15 epoch로 모든 조건에 같다. 학습 전에 첫 loss, parameter 수, 작은 batch 외우기를 점검했다.
- 자르기는 test accuracy를 올리지 않았지만($-0.0047 \pm 0.0083$) train-test 차이를 다섯 seed 모두에서 줄였다(0.0615 → 0.0293). 물체 위치가 이미 무작위인 이 데이터에서는 위치를 바꾸는 augmentation이 보탠 것이 적었다.
- 모든 class에 좌우 뒤집기를 걸자 다섯 seed 모두에서 class 8·9의 recall 평균이 0.9952에서 0.4839로 떨어졌고(H1), class 0~7은 거의 그대로였다. test accuracy의 손해 0.095는 거의 모두 두 class에서 왔다. augmentation은 class마다 정답을 지키는지 따지고, 결과는 class별 recall로 본다.
- 크기를 맞춘 ResNet-8과 VGG형의 차이는 seed마다 방향이 달랐다($+0.0019 \pm 0.0082$). 이 설정에서 구조의 차이는 seed 사이 흔들림보다 크지 않았다.

## 확인 문제

1. VGG형 w=16의 parameter 수를 손으로 세어라. w를 32로 늘리면 몇 개가 되나?
2. 32×32 이미지에 4픽셀씩 padding한 뒤 32×32를 무작위로 자르면 서로 다른 자르기는 몇 가지인가? 그 가운데 원래 이미지와 같은 것은 몇 가지인가?
3. 어떤 조건에서 train accuracy가 0.99, test accuracy가 0.80이 나왔다. 무엇을 의심하고 무엇을 바꿔 보겠나?
4. 학습 첫 step의 loss가 4.5였다. 이 장의 모델과 데이터에서 무엇을 의심하나?
5. 이 장의 데이터에서 좌우 뒤집기가 class 8·9의 정답을 바꾸고 0~7은 바꾸지 않는 까닭은 무엇인가? 모든 class에 뒤집기를 걸면 class 8·9의 recall은 어디쯤으로 떨어질 것으로 기대하나?

<details>
<summary>답</summary>

1. bias 없는 3×3 convolution 여섯 개, BN 여섯 개, `Linear(64, 10)`을 더하면 72,954개다(§3.1).

    $$9 \times (3 \cdot 16 + 16 \cdot 16 + 16 \cdot 32 + 32 \cdot 32 + 32 \cdot 64 + 64 \cdot 64) = 71{,}856$$

    $$71{,}856 + 2 \times 224 + 650 = 72{,}954$$

    w = 32면 convolution이 286,560개, BN이 896개, `Linear(128, 10)`이 1,290개로 288,746개, 약 3.96배다. convolution의 weight는 $C_{\text{in}} C_{\text{out}}$에 비례하므로 channel을 모두 두 배로 하면 거의 4배가 된다. 첫 convolution은 입력 channel이 3으로 그대로라 두 배만 되고, BN은 정확히 두 배, `Linear`는 bias 10개가 그대로라 두 배에 조금 못 미쳐(650 → 1,290) 정확히 4배는 아니다.
2. offset을 가로세로 0~8에서 따로 고르므로 $9 \times 9 = 81$가지다. 원래 이미지와 같은 것은 offset이 (4, 4)인 1가지뿐이다. 나머지 80가지는 내용이 옮겨지고 반대쪽 가장자리에 0의 띠가 들어온다.
3. 차이 0.19를 보면 모델이 train 예제에 맞춰진 만큼이 새 예제로 옮겨 가지 않은 overfitting(과적합)을 의심한다([3.5장 §2.1](../part03-ml-basics/03-05-overfitting-generalization.md#21-두-가지-실패)). 먼저 두 값이 같은 조건에서 잰 것인지 확인한다. train accuracy를 augmentation을 켠 채 train mode로 쟀다면 비교가 맞지 않다. 같은 조건이었다면 train과 test가 같은 distribution에서 왔는지(생성 seed, 규칙, 전처리), test에 train에 없는 위치·크기가 있는지 본다. 그다음 차이를 줄이는 방법을 하나씩 validation으로 비교한다. 정답을 지키는 augmentation을 더하고, 데이터를 늘리고, weight decay를 키우거나 모델을 줄인다. 이 장의 (가)는 train-test 차이가 0.0615로 가장 컸다. 자르기를 더한 (나)에서 0.0293으로 줄었지만 test accuracy는 오르지 않았다. 차이를 줄이는 일과 test accuracy를 올리는 일이 언제나 같지는 않다.
4. $\log 10 \approx 2.30$보다 2.2 크다. loss 4.5는 정답 확률의 기하평균이 $e^{-4.5} \approx 0.011$이라는 뜻이라, 처음부터 logit이 크게 퍼져 틀린 class 쪽으로 쏠린 예제가 많다. 이 장의 모델은 모든 convolution 뒤에 BN이 있어 입력의 크기가 달라도 첫 layer 뒤에서 다시 맞춰지고, 마지막 `Linear`의 weight는 기본 초기값이 $U(-1/8, 1/8)$(`in_features` 64)이라 logit이 작다 [@PyTorch2026]. 그래서 기본 구성에서 무엇을 바꿨는지부터 본다. 초기화를 바꿨는지, loss를 첫 update 전이 아니라 learning rate가 큰 몇 step 뒤에 쟀는지 확인한다. C1 기준(± 0.3)을 넘으면 학습을 시작하지 않고 원인부터 찾는다([4.7장 §7](../part04-deep-learning/04-07-training-stability.md#7-진단-순서)).
5. 원판·정사각형·삼각형·고리·더하기는 좌우 대칭이고, 가로 줄무늬는 좌우로 뒤집어도 그대로이며, 세로 줄무늬와 체크무늬는 같은 방향의 무늬로 위상만 바뀐다. 그래서 class 0~7은 뒤집어도 같은 class다. 「/」 사선은 좌우로 뒤집으면 「\」 사선이 되므로 class 8과 9는 서로 바뀐다(§2.2). label을 그대로 두고 모든 class를 확률 0.5로 뒤집으면 「/」로 보이는 학습 입력의 절반쯤이 label 8, 절반쯤이 label 9를 단다. 같은 모양에 두 label이 반쯤씩 붙으니 모양으로는 둘을 가를 수 없고, 두 class의 recall은 0.5 근처가 될 것으로 기대한다. 이 장의 (다)에서 두 class의 recall 평균은 다섯 seed 평균 0.4839였다.

</details>

## 더 읽을거리

- [@He2016] §4.2의 CIFAR-10 실험. $6n + 2$층 구성, identity shortcut, padding 뒤 자르기와 뒤집기, 학습 설정, depth별 결과(Table 6)를 이 장의 ResNet-8과 비교해 읽는다
- [@Simonyan2015] §2. 주로 3×3 convolution을 쌓고 pooling마다 channel을 512까지 두 배로 하는 VGG의 규칙과 그 까닭
- [@Lee2015] CIFAR-10 실험 절. He 등이 따른 4픽셀 padding·자르기·뒤집기 augmentation과, 같은 모델의 augmentation 유무에 따른 test set error
- [@Krizhevsky2012] §4.1. 실제 사진 dataset에서 label을 지키는 변환으로 데이터를 늘리는 까닭
