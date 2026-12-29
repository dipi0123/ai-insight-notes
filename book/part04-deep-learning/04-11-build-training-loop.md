# 4.11 직접 만들기: training loop와 숫자 classifier

> **수준** L3 · **선수** [2.5 PyTorch로 계산하기: tensor·autograd·GPU](../part02-math-and-tools/02-05-pytorch-basics.md), [4.4 loss function](04-04-loss-functions.md), [4.5 optimizer와 learning rate](04-05-optimizers-learning-rate.md), [4.10 checkpoint와 model selection](04-10-checkpoints-selection.md) · **이 장의 질문** 데이터 로딩·모델·손실·옵티마이저·평가·체크포인트로 이어지는 학습 루프를 PyTorch로 처음부터 짜면 어떤 모양인가? 손글씨 숫자 분류기는 어떻게 만드나?

## 한눈에

- 손글씨 숫자 이미지 MNIST를 Hugging Face Hub에서 고정한 버전으로 받아, Pillow로 푼 28×28 이미지를 `(B, 784)` float tensor(텐서)로 바꾸는 데이터 단계부터 test 한 번까지 PyTorch로 짠다. train 60,000장은 seed(시드) 0의 순열로 55,000장과 validation set(검증 세트) 5,000장으로 나누고, standardization(표준화) 통계는 train 55,000장으로만 구한다.
- 부품은 다섯이다. 예제 하나를 내는 `Dataset` 하위 클래스, epoch 하나를 도는 `train_one_epoch`, `model.eval()`과 `torch.no_grad()` 안에서 accuracy(정확도)와 class(클래스)별 recall(재현율)을 내는 `evaluate`, validation accuracy가 가장 높은 epoch를 저장하는 checkpoint(체크포인트), 그리고 고른 checkpoint로 test set(테스트 세트)을 한 번 재는 단계다.
- multilayer perceptron(MLP, 다층 퍼셉트론) 784-128-10을 Adam(learning rate(학습률) 0.001)과 batch(배치) 64로 10 epoch 학습하자 seed 0~4의 test accuracy가 0.9772 ± 0.0014였다. linear 784-10은 0.9244 ± 0.0008이었고, 다섯 seed 모두 MLP가 높았다.
- 5 epoch 뒤 model·optimizer(옵티마이저)·random number generator(RNG, 난수 생성기) 상태를 저장하고 새 프로세스에서 불러 이어 간 학습은, 끊지 않은 10 epoch 학습과 parameter(파라미터)·Adam 상태가 다섯 seed 모두 정확히 같았다.
- validation accuracy로 고른 epoch의 test accuracy는 마지막 epoch보다 평균 0.0005 낮았고, 그 차이는 seed 사이의 흔들림(standard deviation(표준편차) 0.0016)보다 작았다. 이 실행에서 model selection(모델 선택)은 test를 보지 않고 epoch를 정하는 절차였지 점수를 올리지는 않았다.

## 만들 것

[3.2장](../part03-ml-basics/03-02-build-linear-regression.md)에서는 gradient(기울기)를 손으로 유도해 데이터 전체로 gradient descent(경사 하강법)를 돌렸다. 4부의 앞 장들은 그 루프의 부품을 하나씩 열어 보았다. batch와 step은 [4.1장](04-01-batch-step-epoch.md), layer(층)를 쌓은 MLP는 [4.2장](04-02-neurons-mlp.md), logit(로짓)을 받는 loss(손실)는 [4.4장](04-04-loss-functions.md), Adam은 [4.5장](04-05-optimizers-learning-rate.md), train·eval 모드는 [4.6장](04-06-regularization-normalization.md), checkpoint와 model selection은 [4.10장](04-10-checkpoints-selection.md)에서 보았다. 이 장은 그 부품을 실제 데이터 위에서 training loop(학습 루프) 하나로 조립한다.

모델은 무작위 초기값에서 시작해 모든 weight(가중치)를 학습한다. 미리 학습한 weight 없이 이렇게 모든 weight를 학습하는 것을 training from scratch(처음부터 학습)라 부른다([1.4장 §2.3](../part01-big-picture/01-04-training-methods-map.md#23-바꾸는-범위-어느-weight를-바꾸나)). 이 장이 짜는 파이프라인은 다음과 같다.

```mermaid
flowchart TD
    A["Hub의 MNIST<br/>revision 고정"] --> B["Pillow로 풀기<br/>(N, 784), 0~1"]
    B --> C["train 55,000 · val 5,000<br/>test 10,000은 따로 둔다"]
    C --> D["train 통계로 standardize<br/>Dataset · DataLoader"]
    D --> E["train_one_epoch<br/>MLP · CrossEntropyLoss · Adam"]
    E --> F["evaluate: val accuracy"]
    F --> G{"지금까지 최고인가"}
    G -- "예" --> H["checkpoint 저장"]
    G -- "아니오" --> I{"epoch가 남았나"}
    H --> I
    I -- "예" --> E
    I -- "아니오" --> J["고른 checkpoint로<br/>test 한 번"]
```

그림: 이 장의 파이프라인. §1이 위의 네 칸, §2~§5가 가운데 루프, §6이 checkpoint, §7이 마지막 칸이다.

완성한 `train.py`는 MLP와 비교용 linear 모델을 seed 0~4로 학습하고, 고른 checkpoint의 test accuracy를 요약한다. 그 출력 가운데 세 줄은 다음과 같다.

```text
linear  고른 epoch 0.9244 ± 0.0008  마지막 0.9238 ± 0.0013
mlp     고른 epoch 0.9772 ± 0.0014  마지막 0.9777 ± 0.0010
H1 MLP > linear: 5/5 seed, 차이 0.0529 ± 0.0012 (0.0518 ~ 0.0548)
```

첫 두 줄은 다섯 seed의 test accuracy 평균 ± standard deviation이다. 「고른 epoch」는 validation accuracy로 고른 checkpoint의 값이고, 「마지막」은 비교하려고 epoch 10의 모델로도 잰 값이다. 셋째 줄은 실행 전에 세운 가설 H1(다섯 seed 모두 MLP가 linear보다 높다)의 판정이다. 함께 짜는 `resume.py`는 이어 학습을 확인하고, `sweep.py`는 설정을 하나씩 바꿔 본다. 그 결과는 §6과 「바꿔 보기」에 있다.

## 준비물

| 항목 | 내용 |
|---|---|
| 선수 장 | [2.5장](../part02-math-and-tools/02-05-pytorch-basics.md)(tensor, autograd, `.grad` 누적, `no_grad`), [4.4장](04-04-loss-functions.md)(`CrossEntropyLoss`에 logit), [4.5장](04-05-optimizers-learning-rate.md)(Adam), [4.10장](04-10-checkpoints-selection.md)(checkpoint에 담을 것, best checkpoint 선택). [4.1장](04-01-batch-step-epoch.md)·[4.2장](04-02-neurons-mlp.md)·[4.6장](04-06-regularization-normalization.md)·[2.6장](../part02-math-and-tools/02-06-dev-environment.md)의 내용도 링크로 빌려 쓴다 |
| 환경 | Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, Pillow 13.0.0. 버전은 `book/code/requirements.txt`에 고정돼 있고, 설치는 [예제 코드 안내](../code/README.md)를 따른다 |
| 데이터 | Hugging Face의 `ylecun/mnist`, revision `77f3279092a1c1579b2250db8eafed0ad422088c`([2.6장 §4.5](../part02-math-and-tools/02-06-dev-environment.md#45-dataset-repository)와 같은 버전). Parquet 파일 둘(train 15.6MB, test 2.6MB)을 처음 한 번 받는다 [@LeCun2024]. dataset card(데이터셋 카드)는 라이선스를 MIT로 표시한다 [@LeCun2024]. 원 배포처의 이용 조건은 확인하지 못했다 |
| 하드웨어 | CPU에서 학습한다. `sweep.py`의 device(장치) 비교만 macOS 기기의 graphics processing unit(GPU, 그래픽 처리 장치)을 쓰는 MPS가 있으면 함께 잰다 [@PyTorch2026] |
| 실행 시간 | Apple M5 Pro CPU(PyTorch CPU thread 6개), 캐시가 있을 때 `data.py` 약 5초, `train.py` 약 50초, `resume.py` 약 1분 40초, `sweep.py` 약 2분 30초 |
| 코드 | [book/code/part04/04-11-build-training-loop/](../code/part04/04-11-build-training-loop/README.md)의 `data.py`, `train.py`, `resume.py`, `sweep.py` |

본문의 python 코드 블록은 각각 혼자 돌아간다. 실행 결과를 적은 블록은 MNIST 대신 코드 안에서 만든 무작위 tensor를 쓰고, 스크립트의 함수와 같은 코드를 블록 안에 다시 적었다. MNIST로 돌린 결과는 스크립트의 출력에서만 옮겼고, 모두 위 환경에서 돌린 것이다.

## 1. 데이터 받기와 나누기

### 1.1 MNIST

dataset card에 따르면 MNIST는 두 NIST database에서 뽑은 손글씨 숫자 28×28 이미지 70,000장이고, 숫자 0~9가 class 하나씩이라 class는 10개다 [@LeCun2024]. train set 60,000장과 test set 10,000장으로 나뉜다 [@LeCun2024]. 이름의 NIST는 처음 데이터를 모은 기관 National Institute of Standards and Technology이고, M은 machine learning(머신러닝) 알고리즘에 쓰기 쉽게 전처리했다는 뜻의 modified다 [@Goodfellow2016].

그 전처리는 dataset card에 적혀 있다. NIST 원본 이미지를 가로세로 비율을 지키며 20×20 픽셀 상자에 맞게 줄였고, 이때의 anti-aliasing 때문에 픽셀이 흑백 두 값이 아니라 0~255의 회색 단계를 가진다 [@LeCun2024]. 그다음 픽셀의 질량 중심이 28×28 영역 가운데 오도록 옮겼다 [@LeCun2024]. 그래서 숫자는 대체로 가운데에 비슷한 크기로 놓여 있다. 예제 하나는 image와 label(라벨)로 이루어지고, label은 숫자를 나타내는 0~9의 정수다 [@LeCun2024].

![나눈 train 55,000에서 class 0부터 9까지 각각 처음 나오는 예제를 28×28 픽셀로 그린 격자](../figures/04-11-digits.svg)

그림: §1.3에서 나눈 train 55,000장에서 class마다 처음 나오는 예제다. 흰색이 픽셀 값 0, 검은색이 255이고 그 사이는 회색 단계다.

Goodfellow 등은 MNIST를 deep learning(딥러닝) 연구에서 가장 단순하고 널리 쓰이는 시험의 하나로 꼽고, 2016년 당시의 기법으로도 꽤 쉽게 풀리는데도 여전히 인기가 있다고 적는다 [@Goodfellow2016]. 쉬운 문제라는 점이 이 장에는 장점이다. 노트북 CPU에서 1분 안에 학습이 끝나고, 결과가 크게 틀리면 문제는 데이터가 아니라 코드에 있다고 의심할 수 있다.

### 1.2 받아서 tensor로 바꾸기

`load_dataset()`의 `revision`으로 불러올 dataset(데이터셋) 버전을 tag, branch, commit으로 정한다 [@HuggingFace2026f]. 이 장은 [2.6장 §5.2](../part02-math-and-tools/02-06-dev-environment.md#52-datasets-받아서-캐시하고-나눠-준다)와 같은 commit을 쓴다. 한 번 받은 dataset은 캐시에 있어서 인터넷 연결 없이도 다시 불러 쓸 수 있다 [@HuggingFace2026f]. 환경 변수 `HF_HUB_OFFLINE`을 1로 두면 완전 오프라인 모드가 되어, 내려받기 시도가 시간 초과로 끝나기를 기다리지 않고 곧바로 캐시를 본다 [@HuggingFace2026f]. 이 장의 실행은 모두 이 모드로 캐시만 읽었다.

이미지는 datasets가 푼다. image dataset에는 `Image` type의 열이 있고, 이 열에서 값을 꺼내면 `Image` feature가 이미지 파일을 `PIL.Image` 객체로 자동 decode한다 [@HuggingFace2026k]. 여기서 feature는 datasets가 열의 이름과 type을 정하는 구조를 부르는 말이라 [@HuggingFace2026k], machine learning에서 말하는 feature(특징)와는 다르다. 이렇게 자동으로 풀려면 datasets의 추가 의존성 `vision`을 함께 설치해야 하고(`pip install datasets[vision]`) [@HuggingFace2026k], datasets 5.2.0의 이 추가 의존성은 Pillow 9.4.0 이상이다 [@HuggingFace2026k]. 이 책의 환경에는 Pillow 13.0.0이 들어 있다. 2.6장은 `decode=False`로 이미지를 바이트로만 보았지만, 이 장은 풀어서 쓴다.

`with_format("torch")`로 format을 바꾸면 dataset에서 `torch.Tensor`를 받는다 [@HuggingFace2026k]. torch format은 `Image` feature도 지원하고, 문서의 예에서 이미지는 dtype(데이터 타입)이 `torch.uint8`인 tensor가 된다 [@HuggingFace2026k]. 이를 이용해 `data.py`의 `load_mnist`는 split 전체를 한 번에 tensor로 읽는다.

```python
import torch
from datasets import load_dataset

REV = "77f3279092a1c1579b2250db8eafed0ad422088c"   # 2.6장과 같은 revision

def load_mnist():
    ds = load_dataset("ylecun/mnist", revision=REV).with_format("torch")
    out = {}
    for split in ("train", "test"):
        rows = ds[split][:]                                  # Image 열을 Pillow로 풀어 uint8 tensor로
        x = rows["image"].float().div(255).flatten(1)        # (N, 1, 28, 28) -> (N, 784), 0~1
        out[split] = (x, rows["label"])                      # label: (N,) int64
    return out
```

이 블록은 함수만 정의하고 데이터를 읽지 않는다. `ds[split][:]`는 split의 모든 행을 dict 하나로 돌려준다. 이미지를 많이 decode하면 시간이 꽤 걸릴 수 있다고 dataset card가 적는다 [@LeCun2024]. `train.py`에서는 두 split을 풀고 나누기까지 1.5초 안팎이었다. `data.py`를 그대로 돌리면 다음을 출력한다(앞부분).

```text
첫 예제: PIL.PngImagePlugin.PngImageFile mode L size (28, 28) label 5
torch format: (3, 1, 28, 28) torch.uint8 값 범위 0 ~ 255
train (60000, 784) torch.float32 (60000,) torch.int64
test (10000, 784) torch.float32 (10000,) torch.int64
```

첫 줄은 format을 바꾸기 전의 예제 하나다. image가 Pillow의 PNG 이미지 객체로 풀렸다. Pillow에서 mode L은 8비트 픽셀의 grayscale이다 [@Pillow2026]. 둘째 줄은 torch format으로 앞의 세 장을 읽은 것이다. datasets는 흑백 이미지를 channel(채널) 축 하나를 앞에 붙인 `(N, 1, 28, 28)` shape의 uint8 tensor로 주었다. 이미지의 channel 축과 해상도를 다루는 법은 [6.1장](../part06-computer-vision/06-01-image-data.md)에서 본다. 이 장의 MLP는 이미지를 784개 숫자로 된 vector(벡터) 하나로 보므로 `flatten(1)`로 첫 축만 남기고 `(N, 784)`로 만든다. 255로 나눠 값을 0~1로 옮긴 것은 다음 절의 standardization을 위한 첫 단계다.

### 1.3 나누기

이 장은 hyperparameter(하이퍼파라미터)와 epoch를 validation set으로 고르고, test set은 선택이 모두 끝난 뒤 한 번만 잰다. Goodfellow 등에 따르면 test 예제는 hyperparameter를 포함해 모델에 관한 어떤 선택에도 쓰면 안 되므로, validation set은 언제나 training data에서 만든다 [@Goodfellow2016]. training data를 겹치지 않는 두 부분으로 나눠 하나로 parameter를 학습하고, 다른 하나로 generalization error(일반화 오차)를 어림해 hyperparameter를 고친다 [@Goodfellow2016]. 모든 hyperparameter optimization(최적화)이 끝난 뒤에 test set으로 generalization error를 추정한다 [@Goodfellow2016]. 이 원칙은 [3.4장](../part03-ml-basics/03-04-data-splits.md)에서 보았다.

그래서 train 60,000장을 다시 나눈다. `torch.randperm`에 seed 0을 준 생성기를 넘겨 60,000개 번호를 섞고, 앞 55,000개를 train, 뒤 5,000개를 validation으로 쓴다. 이 split은 seed 0으로 고정하고, 실험의 seed 0~4는 모델 초기값과 batch 순서에만 쓴다. seed마다 split이 바뀌면 seed 사이의 차이에 데이터를 나눈 차이까지 섞이기 때문이다.

```text
나눈 크기: {'train': 55000, 'val': 5000, 'test': 10000}
train 60,000 class별 개수 [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]
train 55,000 class별 개수 [5382, 6191, 5479, 5628, 5362, 4955, 5400, 5753, 5384, 5466]
val 5,000 class별 개수 [541, 551, 479, 503, 480, 466, 518, 512, 467, 483]
test 10,000 class별 개수 [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]
```

`data.py`가 센 class별 개수다. class마다 개수가 다르다. train 60,000에서 가장 많은 숫자 1이 6,742장, 가장 적은 숫자 5가 5,421장이다. 그래도 가장 적은 class가 전체의 9%쯤이라, [4.4장 §6](04-04-loss-functions.md#6-class-비율이-치우친-데이터)에서 본 것처럼 class 비율이 크게 치우친 데이터는 아니다. 무작위로 자른 validation 5,000장의 class 비율도 train과 비슷하다.

validation과 test는 성격이 하나 다르다. dataset card는 test set의 이미지를 모두 train set과 다른 사람들이 썼다고 적는다 [@LeCun2024]. train에서 잘라 낸 validation set에는 그런 보장이 없다.

### 1.4 train 통계로 standardize

픽셀 값 0~1을 그대로 넣어도 학습은 된다. 하지만 입력을 평균 0, standard deviation 1 근처로 맞추면 learning rate를 고르기 쉬워진다는 것을 [3.2장 「바꿔 보기」 3](../part03-ml-basics/03-02-build-linear-regression.md#바꿔-보기)에서 보았다. 입력 normalization(정규화)이 모델 밖의 전처리라는 점은 [4.6장 §1.2](04-06-regularization-normalization.md#12-입력-normalization은-모델-밖에서-한다)에서 보았다. 이 장은 가장 단순한 방법을 쓴다. 픽셀 전체를 하나로 보고 평균과 standard deviation을 scalar(스칼라) 하나씩 구해, 모든 픽셀에서 평균을 빼고 standard deviation으로 나눈다.

통계는 train 55,000장으로만 구한다. 평균이나 standard deviation처럼 데이터에서 배우는 모든 것은 training set(학습 세트)에서만 구하고, 그 변환을 validation set과 test set에 그대로 쓴다는 [3.4장 §6.5](../part03-ml-basics/03-04-data-splits.md#65-막는-규칙)의 규칙이다. `data.py`의 출력은 다음과 같다.

```text
train 평균 0.1307, standard deviation 0.3082
첫 batch: (64, 784) torch.float32 (64,) torch.int64 standardize한 train 첫 batch 평균 -0.0004
standardize한 train 55,000 전체: 평균 -0.0000, standard deviation 1.0000
```

픽셀 평균이 0.13으로 낮은 까닭은 대부분이 배경이기 때문이다. train 55,000장의 픽셀 가운데 80.9%가 0이었다. standardize하면 배경 픽셀 0은 $-0.4241$이 되고, 가장 진한 픽셀 1(원래 값 255)은 2.821이 된다.

$$\frac{0 - 0.1307}{0.3082} \approx -0.424, \qquad \frac{1 - 0.1307}{0.3082} \approx 2.82$$

validation 5,000장까지 넣어 60,000장으로 구했다면 평균은 0.130660, standard deviation은 0.308108로, train 55,000장의 0.130686·0.308153과 소수점 아래 다섯째 자리부터 달랐다. 이 데이터에서는 차이가 작다. 그래도 규칙을 지키는 까닭은 차이의 크기를 미리 알 수 없기 때문이다. 통계를 구하는 데 validation이나 test 데이터가 들어가면 그 데이터는 더는 모델이 처음 보는 데이터가 아니다. 두 값은 checkpoint에도 함께 저장한다(§6). 배포한 모델에 새 이미지를 넣을 때도 같은 값으로 바꿔야 하기 때문이다.

### 1.5 Dataset 하위 클래스와 DataLoader

[4.1장 §4](04-01-batch-step-epoch.md#4-shuffle-데이터를-섞어-batch를-만든다)은 이미 tensor로 있는 데이터를 `TensorDataset`으로 묶었다. 이 장은 `Dataset`의 하위 클래스를 직접 짠다. 예제를 낼 때마다 할 일(여기서는 standardize, 「바꿔 보기」에서는 data augmentation(데이터 증강))을 둘 자리가 생기고, [8.6장](../part08-pretraining/08-06-build-small-gpt.md#3-token-dataset)과 9.3장에서 token(토큰) 데이터를 다룰 때도 같은 모양을 쓴다.

PyTorch의 map-style dataset은 `__getitem__()`과 `__len__()` 프로토콜을 구현하고, 번호(key)에서 데이터 표본으로 가는 map을 나타낸다 [@PyTorch2026c]. `Dataset` 하위 클래스는 key로 표본 하나를 가져오는 `__getitem__()`을 반드시 다시 정의한다 [@PyTorch2026c]. `__len__()`은 선택이지만, 많은 Sampler와 `DataLoader`의 기본 옵션이 dataset 크기를 얻으려고 이를 기대한다 [@PyTorch2026c].

```python
import torch
from torch.utils.data import DataLoader, Dataset

class MNISTVectors(Dataset):
    def __init__(self, x, y, mean, std):                    # x: (N, 784) 0~1, y: (N,)
        self.x, self.y, self.mean, self.std = x, y, mean, std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):                                # 예제 하나: (784,) float32, label
        return (self.x[i] - self.mean) / self.std, self.y[i]

torch.manual_seed(0)
x = torch.randint(0, 256, (6, 784)).float() / 255           # 무작위 픽셀 6장, 0~1
ds = MNISTVectors(x, torch.tensor([3, 1, 4, 1, 5, 9]), x.mean().item(), x.std().item())
xi, yi = ds[2]
print(len(ds), tuple(xi.shape), xi.dtype, yi.item(), round(xi.mean().item(), 4))
loader = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0))
print([(tuple(xb.shape), yb.tolist()) for xb, yb in loader])
```

```text
6 (784,) torch.float32 4 0.0124
[((4, 784), [9, 1, 3, 1]), ((2, 784), [4, 5])]
```

무작위 픽셀 6장으로 만든 dataset이다. `ds[2]`는 standardize한 `(784,)` vector와 label 4를 냈다. `DataLoader`는 `__getitem__`이 낸 예제를 batch 크기만큼 모아 맨 앞에 batch 축을 붙여 쌓는다. 그래서 batch 하나가 `(B, 784)`가 된다. 6장을 4장씩 나누므로 마지막 batch는 2장이다. `data.py`의 `MNISTVectors`는 이 블록의 클래스와 같고, train·validation·test 셋에 같은 train 통계를 넘긴다.

`DataLoader`의 인자는 [4.1장 §4](04-01-batch-step-epoch.md#4-shuffle-데이터를-섞어-batch를-만든다)에서 본 그대로다. 이 장은 train loader에 batch 64, `shuffle=True`, seed를 준 `generator`, `num_workers=0`을 주고 `drop_last`는 기본값 False로 둔다. 55,000장을 64장씩 나누면 epoch당 step은 860이고, 마지막 batch는 24장이다.

$$\left\lceil \frac{55000}{64} \right\rceil = 860, \qquad 55000 - 859 \times 64 = 24$$

validation과 test loader는 섞지 않고 1,000장씩 읽는다. 평가는 순서와 상관없이 모든 예제를 한 번씩 보면 되기 때문이다.

> **표준과 관례** `Dataset` 하위 클래스가 무엇을 구현해야 하는지는 문서마다 말이 조금 다르다. PyTorch 튜토리얼은 사용자 정의 `Dataset` 클래스가 `__init__`, `__len__`, `__getitem__` 세 함수를 구현해야 한다고 쓴다 [@PyTorch2026k]. API 문서는 `__getitem__()`만 반드시 다시 정의하고, `__len__()`은 선택이지만 Sampler와 `DataLoader` 기본 옵션이 기대한다고 쓴다 [@PyTorch2026c]. 이 책은 API 문서를 기준으로 삼는다. 이 장처럼 `shuffle=True`인 `DataLoader`에 넘길 dataset이면 `__len__()`도 함께 짠다.

## 2. 모델

모델은 [4.2장 §6.1](04-02-neurons-mlp.md#61-nnmodule)의 `nn.Module` 모양을 따른다. hidden layer(은닉층) 하나에 rectified linear unit(ReLU)을 쓰는 MLP 784-128-10이다. 출력은 class마다 하나인 logit 10개이고, softmax(소프트맥스)는 loss가 안에서 계산한다(§3). 「바꿔 보기」에서 쓰려고 dropout(드롭아웃) 자리도 둔다. `p`가 0이면 dropout layer 대신 아무것도 하지 않는 `nn.Identity`를 둔다.

```python
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self, D=784, D_h=128, K=10, p=0.0):
        super().__init__()
        self.hidden = nn.Linear(D, D_h)                     # weight (D_h, D)
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()
        self.out = nn.Linear(D_h, K)                        # weight (K, D_h)

    def forward(self, X):                                   # (B, D) -> logit (B, K)
        return self.out(self.drop(torch.relu(self.hidden(X))))

torch.manual_seed(0)
for model in (MLP(), nn.Linear(784, 10)):
    n = sum(p.numel() for p in model.parameters())
    print(type(model).__name__, n, tuple(model(torch.zeros(64, 784)).shape))
print(MLP(p=0.2))
```

```text
MLP 101770 (64, 10)
Linear 7850 (64, 10)
MLP(
  (hidden): Linear(in_features=784, out_features=128, bias=True)
  (drop): Dropout(p=0.2, inplace=False)
  (out): Linear(in_features=128, out_features=10, bias=True)
)
```

MLP의 parameter는 101,770개로 [4.2장 §2](04-02-neurons-mlp.md#2-layer-neuron을-나란히)에서 손으로 센 값과 같다. 비교용 linear 모델은 `nn.Linear(784, 10)` 하나라서 parameter가 $784 \times 10 + 10 = 7850$개다. hidden layer가 없으니 각 class의 logit이 픽셀 값의 가중합이다. 이 모델에 softmax와 cross-entropy(교차 엔트로피)를 붙이면 [3.9장 §2.5](../part03-ml-basics/03-09-classical-ml.md#25-class가-여럿이면)의 multiclass logistic regression(다중 클래스 로지스틱 회귀)과 같다. MLP가 linear보다 얼마나 나은지 재려면 이런 baseline(기준선)이 있어야 한다. MLP 쪽의 parameter·gradient·Adam 상태가 차지하는 메모리는 [4.8장 §2.1](04-08-gpu-memory.md#21-784-128-10-mlp를-float32와-adam으로)에서 손으로 셌다.

초기값은 PyTorch 기본값 그대로다. `nn.Linear`는 weight와 bias(편향)를 $k = 1/\text{in\_features}$일 때 $U(-\sqrt{k}, \sqrt{k})$에서 뽑는다 [@PyTorch2026]. 그래서 `torch.manual_seed(seed)`를 부른 바로 뒤에 모델을 만들면, 같은 환경(같은 PyTorch 버전, 같은 플랫폼)에서는 같은 seed로 같은 초기값이 나온다 [@PyTorch2026]. `train.py`의 `build` 함수는 seed를 정하고 모델, optimizer, train loader의 순서로 만든다. §6의 이어 학습도 이 순서를 그대로 따른다.

## 3. loss와 optimizer

loss는 `nn.CrossEntropyLoss`이고 모델이 낸 logit을 그대로 넘긴다. `CrossEntropyLoss`의 입력은 class마다의 normalize하지 않은 logit이어야 한다 [@PyTorch2026e]. 까닭은 [4.4장 §3.2](04-04-loss-functions.md#32-nncrossentropyloss는-logit을-받는다)에서, softmax를 먼저 씌우면 생기는 일은 같은 장 [§3.3](04-04-loss-functions.md#33-softmax를-먼저-씌우면)에서 보았다. 정답은 class 번호를 담은 `(B,)` int64 tensor다. §1.2의 label이 이미 그 모양이다.

optimizer는 Adam이고 learning rate는 0.001이다. PyTorch의 `torch.optim.Adam`의 learning rate 기본값이 1e-3이다 [@PyTorch2026f]. Adam이 parameter마다 걸음을 정하는 방식은 [4.5장 §3.3](04-05-optimizers-learning-rate.md#33-adam-momentum과-rmsprop을-합친다)에서, 이 값을 출발점으로 쓰는 관례는 [4.5장 §6.1](04-05-optimizers-learning-rate.md#61-흔한-출발값)에서 보았다. linear 모델도 같은 loss, optimizer, learning rate, batch 크기로 학습한다.

학습을 시작하기 전에 loss 값부터 확인한다. 모든 class에 확률 $1/10$을 주는 모델의 loss는 $\log 10 \approx 2.3026$이고, 학습 전 첫 loss가 그 근처인지가 첫 점검이다([4.4장 §4.1](04-04-loss-functions.md#41-cross-entropy는-nat로-잰다), [4.7장 §7](04-07-training-stability.md#7-진단-순서)). `train.py`는 학습에 쓸 loader와 같은 seed로 섞은 첫 batch에서 loss를 잰다.

```text
학습 전 첫 batch loss (log 10 = 2.3026)
  linear: seed 0~4 = [2.5609, 2.3525, 2.4438, 2.3907, 2.5193]
  mlp: seed 0~4 = [2.3069, 2.3252, 2.2951, 2.3455, 2.3201]
```

MLP는 2.30~2.35로 $\log 10$에 붙어 있고, linear는 2.35~2.56으로 조금 위다. 차이는 logit이 퍼진 정도에서 온다. 같은 batch에서 잰 logit의 standard deviation은 linear가 0.51~0.58, MLP가 0.17~0.28이었다. 기본 초기값에서 이 크기를 어림할 수 있다. $U(-\sqrt{k}, \sqrt{k})$의 variance(분산)는 $k/3$이다. linear 모델의 logit은 standardize한 픽셀 784개의 가중합이고, standardize했으므로 입력의 제곱 평균은 1이다(§1.4에서 평균 0, standard deviation 1). 그래서 logit의 variance는 대략 다음과 같다.

$$784 \times \frac{1}{3 \cdot 784} \times 1 = \frac{1}{3}, \qquad \sqrt{1/3} \approx 0.577$$

MLP의 hidden layer도 같은 계산으로 pre-activation의 variance가 약 $1/3$이다. 0을 가운데로 대칭인 값이 ReLU를 지나면 음수 절반이 0이 되어 제곱 평균이 절반, 곧 약 $1/6$이 된다([4.7장 §4.2](04-07-training-stability.md#42-variance를-유지하는-조건-xavier와-he)). 출력 layer는 그 값 128개를 $k = 1/128$인 weight로 더한다.

$$128 \times \frac{1}{3 \cdot 128} \times \frac{1}{6} = \frac{1}{18}, \qquad \sqrt{1/18} \approx 0.236$$

두 어림 모두 잰 값과 크기가 맞는다. logit이 넓게 퍼질수록 예측이 고르게 찍기에서 멀어지고, 정답 확률이 $1/10$보다 작은 예제가 섞여 첫 loss가 $\log 10$보다 커지기 쉽다. MLP의 seed 2(2.2951)처럼 batch에 따라 조금 작게 나오기도 한다. 첫 batch에서 logit의 절댓값은 가장 커도 linear 2.51, MLP 0.90이었다. [4.4장 §4.1](04-04-loss-functions.md#41-cross-entropy는-nat로-잰다)에서 말한, 크게 확신한 채 틀린 예측이 섞일 만큼 큰 logit은 없었다.

## 4. 학습 루프

training loop 안에서 parameter를 고치는 일은 세 단계다. `optimizer.zero_grad()`로 앞 step의 gradient를 비우고(기본값에서는 None으로 둔다, [2.5장 §4.4](../part02-math-and-tools/02-05-pytorch-basics.md#44-grad는-더해진다)), `loss.backward()`로 gradient를 구하고, `optimizer.step()`으로 parameter를 고친다 [@PyTorch2026k]. gradient는 기본으로 더해지므로 이중으로 세지 않도록 반복마다 비운다 [@PyTorch2026k]. 누적되는 모습도 그 절에서 보았다. 세 줄은 [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)에서 처음 돌렸다. 이 장은 epoch 하나를 함수 하나로 묶는다.

이 함수가 맞게 짜였는지 MNIST에 넣기 전에 확인할 방법이 있다. [4.7장 §7](04-07-training-stability.md#7-진단-순서)의 진단 순서 가운데 아주 작은 데이터를 외우게 하는 3단계를 루프에 먼저 해 본다. 아래 블록은 label을 무작위로 붙인 예제 256개에 MLP를 10 epoch 학습한다. 입력과 label 사이에 아무 관계가 없으니, loss가 준다면 모델이 예제를 하나하나 외우며 parameter가 데이터에 맞춰 바뀌고 있다는 뜻이다.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
def train_one_epoch(model, loader, loss_fn, opt):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:                                   # xb (B, 784), yb (B,)
        loss = loss_fn(model(xb), yb)                       # batch 평균 loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        total, n = total + loss.item() * len(yb), n + len(yb)
    return total / n                                        # 예제 수로 가중한 epoch 평균

torch.manual_seed(0)
X, y = torch.randn(256, 784), torch.randint(0, 10, (256,))  # label이 무작위인 작은 dataset
loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
print([round(train_one_epoch(model, loader, nn.CrossEntropyLoss(), opt), 4) for _ in range(10)])
```

```text
[2.332, 1.8997, 1.5836, 1.3045, 1.0539, 0.8258, 0.6264, 0.4602, 0.3303, 0.2351]
```

loss가 $\log 10$ 근처의 2.332에서 10 epoch 만에 0.2351로 내려갔다. 루프가 모델을 데이터에 맞춰 간다. 이 점검을 통과해도 generalization(일반화)이 된다는 뜻은 아니다. 무작위 label을 외운 모델은 새 예제에서 찍기보다 나을 수 없다. 루프의 모든 줄이 맞다는 보증도 아니다. 이 점검은 맞추지 못할 때 결함을 의심하게 해 줄 뿐이고, 틀린 루프가 이 점검을 통과하는 예는 확인 문제 2에서 본다.

함수의 줄마다 할 일이 있다.

- `model.train()`은 epoch를 시작할 때 부른다. PyTorch 튜토리얼의 학습 함수도 `model.train()`을, 평가 함수는 `model.eval()`을 부르며 이것이 batch normalization(배치 정규화)과 dropout layer에 중요하다고 주석을 단다 [@PyTorch2026k]. 이 장의 기본 MLP에는 모드에 따라 달라지는 layer가 없지만, `train_one_epoch`과 `evaluate`가 저마다 모드를 정해 두면 dropout을 넣어도 고칠 곳이 없다([4.6장 §2.3](04-06-regularization-normalization.md#23-modeltrain과-modeleval)).
- `loss_fn(model(xb), yb)`는 batch 평균 loss다. `CrossEntropyLoss`의 기본 `reduction`이 평균이다([4.4장 §4.3](04-04-loss-functions.md#43-reduction-무엇으로-나누나)).
- 함수가 돌려주는 epoch 평균은 step loss에 batch 예제 수를 곱해 더한 뒤 예제 수로 나눈 값이다. 마지막 batch(24장)가 64장짜리 batch와 같은 비중으로 들어가지 않게 하려는 것이다([4.1장 §6.3](04-01-batch-step-epoch.md#63-로그의-loss는-무엇의-평균인가)).
- `loss.item()`은 Python 숫자로 꺼낸다. 합계에 loss tensor를 그대로 더하면 합계도 `requires_grad=True`인 tensor가 되어 computational graph(계산 그래프)에 이어진다. 그러면 step마다 만든 graph의 노드가 합계에 줄줄이 매달려 epoch가 끝날 때까지 풀리지 않는다. [§5](#5-평가-루프)의 `evaluate`처럼 `torch.no_grad()` 안에서 돌면 graph가 생기지 않지만, 그 밖에서 `backward()`를 부르지 않는 루프에 이렇게 더하면 step마다의 중간값까지 함께 남는다.

`train.py`는 이 함수를 epoch마다 부르고, epoch가 끝날 때마다 §5의 `evaluate`로 validation set을 재어 한 줄씩 찍는다. seed 0의 MLP는 다음과 같았다. 별표는 그때까지 validation accuracy가 가장 높아 checkpoint를 저장한 epoch다(§6).

```text
[mlp seed 0]
  epoch  1/10 · train loss 0.2621 · val loss 0.1504 · val acc 0.9536 *
  epoch  2/10 · train loss 0.1155 · val loss 0.1224 · val acc 0.9600 *
  epoch  3/10 · train loss 0.0803 · val loss 0.0953 · val acc 0.9698 *
  epoch  4/10 · train loss 0.0595 · val loss 0.0997 · val acc 0.9692
  epoch  5/10 · train loss 0.0475 · val loss 0.0905 · val acc 0.9708 *
  epoch  6/10 · train loss 0.0396 · val loss 0.0819 · val acc 0.9758 *
  epoch  7/10 · train loss 0.0313 · val loss 0.0889 · val acc 0.9732
  epoch  8/10 · train loss 0.0256 · val loss 0.0949 · val acc 0.9724
  epoch  9/10 · train loss 0.0226 · val loss 0.0947 · val acc 0.9736
  epoch 10/10 · train loss 0.0187 · val loss 0.1123 · val acc 0.9704
```

train loss는 epoch 평균이라 epoch 끝 weight로 다시 잰 값보다 높게 나오기 쉽다([4.9장 §1.2](04-09-learning-curves.md#12-점-하나는-무엇으로-잰-값인가)). 그래도 10 epoch 내내 줄었다. val loss는 epoch 6의 0.0819에서 가장 낮았고 그 뒤로는 오르내리며 올라 epoch 10에 0.1123이 됐다. val accuracy는 epoch 6의 0.9758이 가장 높았다. train loss가 계속 주는데 val loss가 오르는 모양은 [4.9장 §2](04-09-learning-curves.md#2-모양별로-읽기)에서 읽는 법을 보았다. 이 학습은 epoch당 step 860번, 10 epoch에 8,600번 parameter를 고쳤다.

## 5. 평가 루프

평가 함수는 `model.eval()`과 `torch.no_grad()`를 함께 쓴다. `eval()`은 dropout 같은 layer의 동작만 바꾸고 gradient 계산은 끄지 않는다는 차이는 [4.6장 §2.3](04-06-regularization-normalization.md#23-modeltrain과-modeleval)에서 보았다.

`evaluate`는 loss와 accuracy에 더해 confusion matrix(혼동 행렬)를 만든다. 행이 정답, 열이 예측인 `(K, K)` 정수 matrix(행렬)다. 정답 `y`와 예측 `p`를 `y * K + p` 하나의 번호로 바꾸면 칸마다 하나씩 0부터 $K^2 - 1$까지의 번호가 된다. `torch.bincount`로 번호마다 개수를 세어 `(K, K)`로 reshape하면 confusion matrix다. 정답이 class $c$인 예제 가운데 $c$로 맞힌 비율이 그 class의 recall이므로, 대각선을 행의 합으로 나누면 class별 recall이 나온다([3.7장 §2.1](../part03-ml-basics/03-07-precision-recall-f1.md#21-두-비율의-정의)).

손으로 확인할 수 있게 class 3개, 예제 6개의 logit을 직접 정하고 모델 자리에 입력을 그대로 내는 `nn.Identity()`를 넣는다.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def evaluate(model, loader, K=10):
    model.eval()
    loss_sum, cm = 0.0, torch.zeros(K, K, dtype=torch.int64)    # cm[정답, 예측]
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            loss_sum += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
            cm += torch.bincount(yb * K + logits.argmax(1), minlength=K * K).reshape(K, K)
    n = cm.sum().item()
    return loss_sum / n, cm.diag().sum().item() / n, cm

logits = torch.tensor([[2.0, 0, 0], [0, 2, 0], [0, 2, 0], [0, 0, 2], [2, 0, 0], [0, 0, 2]])
y = torch.tensor([0, 1, 1, 2, 2, 2])                        # 다섯째만 틀린 예측이다
loss, acc, cm = evaluate(nn.Identity(), DataLoader(TensorDataset(logits, y), batch_size=4), K=3)
print(round(loss, 4), round(acc, 4))
print(cm.tolist(), [round(r, 4) for r in (cm.diag() / cm.sum(1)).tolist()])
```

```text
0.5729 0.8333
[[1, 0, 0], [0, 2, 0], [1, 0, 2]] [1.0, 1.0, 0.6667]
```

예측은 logit이 가장 큰 class라서 차례로 0, 1, 1, 2, 0, 2다. 다섯째 예제만 정답 2를 0으로 틀렸으니 accuracy는 $5/6 = 0.8333$이다. confusion matrix의 셋째 행 `[1, 0, 2]`가 그 예제를 보여 준다. 정답이 2인 세 예제 가운데 둘을 맞혀 class 2의 recall이 $2/3$이다. loss도 손으로 맞춰 본다. logit이 $(2, 0, 0)$이고 정답이 0이면 정답 확률은 $e^2/(e^2 + 2) \approx 0.787$이고, 정답이 1이나 2면 $1/(e^2 + 2) \approx 0.107$이다.

$$\frac{5 \times \left(-\log \frac{e^2}{e^2 + 2}\right) + \left(-\log \frac{1}{e^2 + 2}\right)}{6} = \log(e^2 + 2) - \frac{5}{3} \approx 0.5729$$

batch 크기 4로 6개를 읽었으니 batch는 4개와 2개다. loss를 `reduction="sum"`으로 더하고 마지막에 예제 수로 나눴으므로 batch 크기가 달라도 예제마다 비중이 같다.

## 6. checkpoint와 model selection

### 6.1 validation accuracy가 가장 높은 epoch를 저장한다

best checkpoint는 모델을 쓸 곳의 목표 evaluation metric(평가 지표)을 validation set에서 재어 고른다([4.10장 §2.1](04-10-checkpoints-selection.md#21-목표-metric을-validation-set에서-잰다)). 숫자 classifier(분류기)는 숫자 하나를 답하면 되고 그 정답률이 목표이므로, 이 장은 validation accuracy로 고른다. 규칙은 실행 전에 정해 두었다. epoch마다 validation accuracy가 지금까지의 최고보다 클 때만 best를 바꾸고 checkpoint 파일을 새로 쓴다. 같으면 앞 epoch를 그대로 둔다. 10 epoch를 모두 돌고 나서 best를 쓰므로 early stopping(조기 종료)은 하지 않는다. early stopping의 patience는 「바꿔 보기」 7에서 다룬다.

이어 학습에 쓸 checkpoint에는 model의 `state_dict`만이 아니라 optimizer의 `state_dict`도 저장해야 한다 [@PyTorch2026j]. 튜토리얼은 그 밖에 저장할 만한 것으로 멈춘 epoch와 마지막 training loss 등을 들고 [@PyTorch2026j], 여러 구성 요소를 dict 하나로 묶어 `torch.save`로 직렬화하라고 쓴다 [@PyTorch2026j]. inference(추론)에 쓸 모델이면 학습한 값으로는 model 상태만 있으면 되지만([4.10장 §1.1](04-10-checkpoints-selection.md#11-이어-학습용과-배포용)), 이 장은 §6.2에서 이어 학습을 확인하므로 4.10장 §1.1의 표에서 이 장의 모델에 해당하는 항목을 모두 담는다. scheduler는 쓰지 않으므로 뺀다.

```python
import io
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def save_checkpoint(path, model, opt, loader, epoch, mean, std, cfg):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch,
                "rng": torch.get_rng_state(), "generator": loader.generator.get_state(),
                "mean": mean, "std": std, "config": cfg}, path)

torch.manual_seed(0)
model = nn.Linear(784, 10)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loader = DataLoader(TensorDataset(torch.zeros(8, 784)), shuffle=True, generator=torch.Generator().manual_seed(0))
buf = io.BytesIO()
save_checkpoint(buf, model, opt, loader, 6, 0.1307, 0.3082, {"hidden": 128, "lr": 1e-3})
buf.seek(0)
ckpt = torch.load(buf)                                      # weights_only를 따로 주지 않았다
print({k: type(v).__name__ for k, v in ckpt.items()})
print(ckpt["rng"].dtype, tuple(ckpt["rng"].shape), tuple(ckpt["generator"].shape))
```

```text
{'model': 'OrderedDict', 'optimizer': 'dict', 'epoch': 'int', 'rng': 'Tensor', 'generator': 'Tensor', 'mean': 'float', 'std': 'float', 'config': 'dict'}
torch.uint8 (5056,) (5056,)
```

`save_checkpoint`는 `train.py`의 함수와 같다. 블록은 파일 대신 메모리 버퍼에 써 보았다. 담는 것은 넷으로 나뉜다. 학습한 값과 난수 상태가 저마다 무엇을 담는지는 [4.10장 §1.1](04-10-checkpoints-selection.md#11-이어-학습용과-배포용)에서 보았다.

- **학습한 값.** model과 optimizer의 `state_dict`다.
- **진행 위치와 난수.** 마친 epoch, torch 전역 RNG 상태, `DataLoader`에 준 generator의 상태다. 출력의 둘째 줄이 두 상태다. 둘 다 uint8 원소 5,056개였다.
- **전처리 값.** §1.4의 평균과 standard deviation이다. 이 값이 없으면 checkpoint만으로는 새 이미지를 모델에 넣을 수 없다.
- **설정.** hidden 크기, learning rate 같은 hyperparameter다. §7에서 checkpoint만 보고 같은 모양의 모델을 다시 만드는 데 쓴다.

불러올 때는 `weights_only` 인자를 따로 주지 않았다. PyTorch 2.11의 `torch.load`는 `weights_only`의 기본값이 True이고 [@PyTorch2026j], 이 모드는 tensor, 기본 type, dict처럼 정해진 type만 불러온다([4.10장 §1.3](04-10-checkpoints-selection.md#13-저장하고-불러오는-법)). 이 checkpoint는 그 type만으로 되어 있어 기본 설정으로 읽혔다. `torch.load`는 내부에서 unpickler를 쓰므로 믿을 수 없는 출처의 데이터를 불러오지 말라고 문서가 경고한다 [@PyTorch2026j].

`train.py`는 checkpoint를 임시 폴더에 쓰고 끝나면 지운다. 남기려면 `--out 폴더`를 준다.

### 6.2 이어 간 학습이 끊지 않은 학습과 같은가

[4.10장 §1.2](04-10-checkpoints-selection.md#12-빠뜨리면-이어-학습이-어긋난다)는 synthetic data(합성 데이터)에서 checkpoint 항목을 하나씩 빠뜨리면 이어 간 학습이 얼마나 어긋나는지 쟀다. 이 절은 실제 파이프라인에서 모두 담았을 때 차이가 0인지 확인한다. 실행 전에 세운 가설 H2는 이렇다. MLP 기본 설정에서 5 epoch 뒤 model·optimizer·RNG 상태(torch 전역, `DataLoader`의 generator)를 저장하고 새 프로세스에서 불러 5 epoch를 더 돈 parameter가, 10 epoch를 끊지 않고 돈 parameter와 CPU에서 같다(최대 절대 차이 0).

`resume.py`는 seed마다 프로세스 셋을 따로 띄운다. 첫째는 끊지 않고 10 epoch를 학습해 parameter를 저장한다. 둘째는 5 epoch를 학습하고 §6.1의 checkpoint를 저장한 뒤 끝난다. 셋째는 새 프로세스에서 같은 seed로 모델, optimizer, train loader를 처음과 같은 순서로 만들고, checkpoint를 불러 epoch 6~10을 학습한다. 셋째 프로세스가 불러오는 부분은 다음과 같다.

```python
import torch

def resume(model, opt, loader, path):                       # 같은 seed와 순서로 만든 뒤에 부른다
    c = torch.load(path)
    model.load_state_dict(c["model"])
    opt.load_state_dict(c["optimizer"])
    torch.set_rng_state(c["rng"])
    loader.generator.set_state(c["generator"])
    return c["epoch"] + 1                                   # 다음에 돌 epoch
```

이 블록은 함수만 정의한다. 여러 구성 요소를 불러올 때는 model과 optimizer를 먼저 만든 뒤 `torch.load`로 dict를 읽는다 [@PyTorch2026j]. `loader.generator`는 `DataLoader`를 만들 때 넘긴 바로 그 generator라서, 그 상태를 복원하면 epoch 6의 shuffle 순서가 끊지 않은 학습의 epoch 6과 같아진다. 이어 간 epoch에서도 validation 평가를 그대로 한다. 따로 돌려 보니 섞지 않는 `DataLoader`도 한 번 돌고 나면 torch 전역 RNG 상태가 바뀌었다. 그래서 `train.py`와 같은 호출을 같은 순서로 해야 RNG를 쓰는 순서도 같아진다. 결과는 다음과 같다.

```text
torch 2.11.0, CPU thread 6, mlp, 끊는 곳: epoch 5 뒤
seed 0: parameter 최대 절대 차이 0.0, Adam 상태 최대 절대 차이 0.0, 가장 큰 |parameter| 0.7976
seed 1: parameter 최대 절대 차이 0.0, Adam 상태 최대 절대 차이 0.0, 가장 큰 |parameter| 0.8440
seed 2: parameter 최대 절대 차이 0.0, Adam 상태 최대 절대 차이 0.0, 가장 큰 |parameter| 0.8957
seed 3: parameter 최대 절대 차이 0.0, Adam 상태 최대 절대 차이 0.0, 가장 큰 |parameter| 0.7351
seed 4: parameter 최대 절대 차이 0.0, Adam 상태 최대 절대 차이 0.0, 가장 큰 |parameter| 0.7338
```

다섯 seed 모두 parameter도 Adam의 두 moment(적률)와 step 수도 끊지 않은 학습과 정확히 같았다. H2가 성립했다. 같은 기계, 같은 PyTorch, 같은 thread 수에서 확인한 결과다. PyTorch 릴리스, 개별 commit, 플랫폼이 다르면 완전히 같은 결과가 보장되지 않고, 같은 seed라도 CPU와 GPU 실행 사이에 결과가 다를 수 있다 [@PyTorch2026].

> **핵심** 이어 학습은 같은 seed로 모든 객체를 처음과 같은 순서로 다시 만든 뒤 model·optimizer·RNG·generator 상태를 복원하고, 끊기 전과 같은 호출을 같은 순서로 이어 간다. 그러면 이 장의 실행에서 끊은 학습이 끊지 않은 학습과 비트까지 같았다.

## 7. test 한 번

학습이 끝나면 고른 checkpoint 파일을 읽어 test set을 한 번 잰다. `train.py`의 `test_once`는 checkpoint의 설정으로 모델을 새로 만들고 `load_state_dict`로 weight를 넣은 뒤 §5의 `evaluate`를 test loader에 부른다. test set은 이때 처음 쓴다. 모든 선택이 끝났기 때문이다(§1.3).

`train.py`는 비교하려고 epoch 10의 모델로도 test를 잰다. 실행 전에 정한 측정 M1이다. 이 값은 선택에 쓰지 않는다. seed 0 MLP의 결과 줄은 다음과 같다.

```text
  고른 epoch 6, val acc 0.9758 | test acc 0.9774, loss 0.0855 | 마지막 epoch test acc 0.9760
```

validation accuracy로 고른 epoch 6의 test accuracy는 0.9774이고, epoch 10의 모델은 0.9760이었다. 다섯 seed를 모은 결과는 「실행 결과」에 있다. 고른 epoch가 마지막 epoch보다 test에서 낫다는 보장은 없다. 다섯 seed에서는 평균 0.0005 낮았다.

고른 checkpoint의 validation accuracy는 선택에 쓴 점수라서 부풀려져 있을 수 있다([4.10장 §5](04-10-checkpoints-selection.md#5-고르기가-점수를-부풀린다)). 이 실행에서 MLP의 고른 validation accuracy는 0.9761 ± 0.0015, test accuracy는 0.9772 ± 0.0014로 test가 오히려 조금 높았다. 두 값은 다른 데이터에서 잰 것이고, accuracy 0.976을 예제 5,000개로 재면 standard error(표준 오차)가 0.0022, 10,000개로 재면 0.0015다([3.6장 §8.1](../part03-ml-basics/03-06-evaluation-design.md#81-점수-하나의-흔들림)). 0.001 남짓한 차이는 그 안에 든다.

## 실행 결과

**실행 조건.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, Pillow 13.0.0, CPU thread 6개, float32. 데이터는 §1의 MNIST(train 55,000, validation 5,000, test 10,000, split seed 0 고정)이고, 모델 초기값과 batch 순서의 seed는 0~4다. 학습은 Adam(learning rate 0.001), batch 64, 10 epoch, `CrossEntropyLoss`이고 linear도 같다. `torch.get_num_threads()`는 CPU 연산을 병렬화하는 thread 수를 돌려준다 [@PyTorch2026k]. 실행마다 이 값을 출력해 적었다. `train.py`를 새 프로세스로 두 번 돌려 「시간」 줄을 뺀 출력이 글자까지 같았다. `resume.py`와 `sweep.py`도 같았다.

**표 1.** seed마다 고른 epoch와 test accuracy(`train.py`의 요약).

| seed | linear 고른 epoch | linear test acc | MLP 고른 epoch | MLP test acc | MLP 마지막 epoch test acc |
|---|---|---|---|---|---|
| 0 | 10 | 0.9253 | 6 | 0.9774 | 0.9760 |
| 1 | 9 | 0.9245 | 6 | 0.9768 | 0.9776 |
| 2 | 8 | 0.9247 | 8 | 0.9781 | 0.9781 |
| 3 | 6 | 0.9240 | 10 | 0.9788 | 0.9788 |
| 4 | 8 | 0.9233 | 8 | 0.9751 | 0.9780 |
| 평균 ± sd | | 0.9244 ± 0.0008 | | 0.9772 ± 0.0014 | 0.9777 ± 0.0010 |

standard deviation은 다섯 seed의 값으로 구했고, seed 수 − 1로 나눴다. test loss는 linear가 0.2751 ± 0.0022, MLP가 0.0811 ± 0.0065였다.

표 1에서 읽을 것은 셋이다.

- **H1이 성립했다.** 다섯 seed 모두 MLP의 test accuracy가 linear보다 높았다. 차이는 0.0518~0.0548로, 평균 0.0529 ± 0.0012였다. 틀린 예제 수로 보면 seed 0에서 linear가 747개, MLP가 226개다. hidden layer 하나가 틀린 예제를 3분의 1 아래로 줄였다.
- **고른 epoch는 seed마다 달랐다.** MLP는 6, 6, 8, 10, 8이었다. validation accuracy의 오르내림이 standard error(0.0022)와 같은 크기 정도라서, 몇 epoch 사이의 순위는 seed에 따라 바뀐다. 이 흔들림을 읽는 법은 [4.9장 §3](04-09-learning-curves.md#3-dev-지표의-오르내림)에서 보았다.
- **M1: model selection은 test 점수를 올리지 않았다.** MLP에서 고른 epoch가 마지막 epoch와 같은 seed는 하나였다. 고른 epoch의 test accuracy에서 마지막 epoch의 값을 빼면 $-0.0005 \pm 0.0016$이라 차이가 seed 사이의 흔들림보다 작았다. seed 0의 val accuracy는 고른 epoch 6의 0.9758에서 epoch 10의 0.9704로 0.0054 내려갔지만, test accuracy는 0.9774와 0.9760으로 0.0014 차이였다. model selection의 몫은 test를 보지 않고 쓸 모델을 정한다는 데 있다.

![seed 0 MLP와 linear의 epoch별 epoch 평균 train loss와 val accuracy, 고른 epoch를 동그라미로 표시](../figures/04-11-curves.svg)

그림: seed 0의 learning curve(학습 곡선). 위는 epoch 평균 train loss, 아래는 epoch 끝에 잰 validation accuracy이고, 동그라미는 고른 epoch(MLP 6, linear 10)다. linear의 train loss는 epoch 2의 0.2962 뒤로 epoch 10의 0.2596까지 조금씩만 줄었고, MLP는 epoch 10에 0.0187까지 내려갔다.

**표 2.** class별 test recall(seed 0의 고른 checkpoint와 seed 0~4 평균).

| class | linear seed 0 | MLP seed 0 | linear 평균 | MLP 평균 | test 개수 |
|---|---|---|---|---|---|
| 0 | 0.9724 | 0.9929 | 0.9714 | 0.9898 | 980 |
| 1 | 0.9736 | 0.9894 | 0.9760 | 0.9908 | 1135 |
| 2 | 0.8983 | 0.9816 | 0.8950 | 0.9758 | 1032 |
| 3 | 0.9040 | 0.9772 | 0.9059 | 0.9762 | 1010 |
| 4 | 0.9145 | 0.9603 | 0.9196 | 0.9729 | 982 |
| 5 | 0.8890 | 0.9776 | 0.8744 | 0.9738 | 892 |
| 6 | 0.9509 | 0.9770 | 0.9520 | 0.9764 | 958 |
| 7 | 0.9202 | 0.9708 | 0.9208 | 0.9695 | 1028 |
| 8 | 0.8953 | 0.9764 | 0.8994 | 0.9719 | 974 |
| 9 | 0.9267 | 0.9693 | 0.9193 | 0.9734 | 1009 |

![seed 0에서 고른 checkpoint의 class별 test recall을 linear와 MLP로 나란히 찍은 그림](../figures/04-11-recall.svg)

그림: 표 2의 seed 0 열. 가로축은 0.85부터 1.0까지다. 빈 동그라미가 linear, 찬 동그라미가 MLP다.

linear는 class 사이의 차이가 컸다. seed 0~4 평균으로 숫자 1이 0.9760, 숫자 5가 0.8744였다. MLP는 모든 class가 0.9695~0.9908 안에 들었고, 가장 크게 오른 class는 linear에서 가장 낮던 5, 2, 8이었다. seed 0에서 가장 많이 틀린 쌍은 두 모델 모두 정답 4를 9로 예측한 것이었다(linear 49개, MLP 13개). linear는 그다음이 2를 8로(45개), 7을 9로(38개) 틀린 것이고, MLP는 7을 9로(10개), 3을 8로(9개) 틀린 것이었다. accuracy 하나로는 이런 차이가 보이지 않는다([3.7장 §1.1](../part03-ml-basics/03-07-precision-recall-f1.md#11-accuracy가-감추는-것)).

**시간.** `train.py` 한 번(데이터 풀기와 나누기 약 1.5초, seed 다섯 × 두 모델 × 10 epoch)이 네 번의 실행에서 46~49초 걸렸다. 같은 네 번에서 MLP는 epoch 학습 시간의 중앙값이 0.47~0.52초로 초당 약 11만 장, linear는 0.33~0.35초로 초당 약 16만~17만 장을 처리했다. 시간은 실행마다 조금씩 다르다.

## 바꿔 보기

`sweep.py`는 기본 설정(Adam learning rate 0.001, batch 64, hidden 128, dropout 0, 10 epoch, MLP)에서 한 번에 하나만 바꿔 seed 0~2로 학습한다. 격자는 실행 전에 정했다. 설정을 고르는 실험이므로 test는 재지 않고 validation set만 본다.

**표 3.** 설정을 하나씩 바꾼 결과(seed 0~2, validation 5,000개).

| 설정 | parameter 수 | best val acc | best epoch(seed별) | epoch 10 val acc | epoch 10 train loss | throughput(처리량, samples/s) |
|---|---|---|---|---|---|---|
| 기본 | 101,770 | 0.9759 ± 0.0004 | 6, 6, 8 | 0.9737 ± 0.0029 | 0.0199 ± 0.0011 | 10만~11만 |
| lr $10^{-4}$ | 101,770 | 0.9616 ± 0.0014 | 9, 10, 10 | 0.9615 ± 0.0013 | 0.1060 ± 0.0040 | 11만 |
| lr $10^{-2}$ | 101,770 | 0.9542 ± 0.0014 | 4, 5, 10 | 0.9507 ± 0.0051 | 0.1531 ± 0.0039 | 11만 |
| batch 32 | 101,770 | 0.9745 ± 0.0011 | 7, 6, 10 | 0.9725 ± 0.0012 | 0.0221 ± 0.0014 | 7만 |
| batch 256 | 101,770 | 0.9749 ± 0.0014 | 10, 9, 10 | 0.9744 ± 0.0021 | 0.0323 ± 0.0004 | 19만~20만 |
| hidden 32 | 25,450 | 0.9637 ± 0.0031 | 8, 9, 9 | 0.9623 ± 0.0016 | 0.0711 ± 0.0045 | 14만~15만 |
| hidden 512 | 407,050 | 0.9775 ± 0.0004 | 8, 8, 6 | 0.9756 ± 0.0005 | 0.0151 ± 0.0018 | 8만 |
| dropout 0.2 | 101,770 | 0.9783 ± 0.0007 | 10, 8, 8 | 0.9765 ± 0.0014 | 0.0510 ± 0.0014 | 10만~11만 |

train loss는 epoch 10의 epoch 평균이다. throughput은 epoch 학습 시간의 중앙값으로 낸 seed 평균을 만 단위로 줄인 것이고, `sweep.py`를 세 번 돌린 범위다.

**1. learning rate.** `train.py`의 `DEFAULT`에서 `lr`을 바꾼다. 관찰할 것은 best validation accuracy와 best epoch, 그리고 train loss가 어디까지 내려가는지다. 표 3에서 $10^{-4}$는 train loss가 0.106에 머물고 best epoch가 9~10이었다. 걸음이 작아 10 epoch로는 덜 학습된 것이다. $10^{-2}$는 train loss가 0.153으로 오히려 더 높았고 best validation accuracy도 가장 낮았다. 걸음이 커서 바닥 근처에 머물지 못하는 경우로 읽을 수 있다([4.5장 §5.1](04-05-optimizers-learning-rate.md#51-줄이면-바닥에-머문다)). learning rate를 epoch에 따라 줄이는 schedule을 붙여 $10^{-2}$에서 출발하면 어떻게 되는지도 해 본다.

**2. batch 크기와 throughput.** `batch_size`를 32와 256으로 바꾼다. 관찰할 것은 throughput(samples/s), epoch당 step 수, best validation accuracy다. 이 CPU에서 batch 256은 초당 19만~20만 장으로 기본의 1.7~2.0배, batch 32는 약 7만 장이었다. batch 256은 epoch당 step이 215번(10 epoch에 2,150번)으로 기본(860번, 8,600번)의 4분의 1이고, train loss가 0.0323으로 더 높게 남았다. 그래도 best validation accuracy는 0.9749로 기본과의 차이가 seed 사이 흔들림과 비슷했다. batch 크기와 learning rate를 함께 바꾸는 문제는 [4.5장 §6.3](04-05-optimizers-learning-rate.md#63-batch-크기와-learning-rate)과 12.3장에서 본다.

**3. hidden 크기와 층 수.** `hidden`을 32와 512로 바꾼다. 관찰할 것은 parameter 수와 validation accuracy, train loss의 관계다. hidden 32는 parameter가 25,450개로 기본의 4분의 1이고 best validation accuracy가 0.9637로 낮았다. hidden 512는 407,050개로 기본의 4배이고 0.9775로 조금 높았지만 학습은 느렸다. `MLP` 클래스에 hidden layer를 하나 더 넣어 층 수도 바꿔 본다. 같은 parameter 수에서 넓은 한 층과 좁은 두 층을 비교하면 [4.2장 §5](04-02-neurons-mlp.md#5-층을-쌓으면-무엇이-좋아지나)의 내용을 직접 볼 수 있다.

**4. dropout.** `dropout`을 0.2로 둔다. 관찰할 것은 train loss와 validation accuracy가 기본과 어떻게 다른지다. 표 3에서 dropout 0.2는 epoch 10의 train loss가 0.0510으로 기본(0.0199)보다 높았고, best validation accuracy는 0.9783으로 표 3에서 가장 높았다. 이 train loss는 dropout이 켜진 학습 모드에서 잰 epoch 평균이다. `nn.Dropout`은 학습 중 입력 원소를 확률 $p$로 무작위로 0으로 만들고 출력에 $1/(1-p)$를 곱하므로, evaluation에서는 입력을 그대로 내보낸다 [@PyTorch2026g]. 그래서 train loss와 validation 값을 같은 조건으로 비교하려면 epoch 끝에 eval 모드로 train set을 다시 재야 한다([4.9장 §2.4](04-09-learning-curves.md#24-dev가-train보다-낮다)).

**5. data augmentation.** `MNISTVectors`의 `__getitem__`에서 train set의 예제만 위아래·좌우로 1~2픽셀 옮겨 본다. `x[i]`를 `(28, 28)`로 reshape해 `torch.roll`로 옮긴 뒤 다시 flatten하고 standardize하면 된다. `torch.roll`은 밀려난 획을 반대쪽 가장자리에 다시 넣으니, 빈 칸을 0으로 채우려면 [6.1장 §4.2](../part06-computer-vision/06-01-image-data.md#42-직접-구현-자르기뒤집기회전)의 padding(패딩) 뒤 자르기를 쓴다. `torch.roll`은 한쪽 끝에서 밀려난 픽셀을 반대쪽 끝으로 돌려 넣으므로, 가장자리에 획이 닿은 예제가 있으면 반대편에 조각이 생긴다. 옮기기 전에 그런 예제가 있는지 세어 본다. train에만 걸고 validation과 test에는 걸지 않는다([4.6장 §3.2](04-06-regularization-normalization.md#32-train-set에만-건다)). 관찰할 것은 train loss와 validation accuracy가 어떻게 바뀌는지, 그리고 몇 epoch를 더 돌아야 같은 train loss에 이르는지다. 이 장은 결과를 재지 않았다. 이미지 data augmentation 기법은 [6.1장 §4](../part06-computer-vision/06-01-image-data.md#4-이미지-augmentation)에서 본다.

**6. device.** `sweep.py`의 끝은 seed 0의 기본 설정을 CPU와 MPS에서 각각 학습한다. MPS device는 `torch.backends.mps.is_available()`로 쓸 수 있는지 먼저 확인하고 tensor와 module을 `mps` device로 옮겨 쓴다 [@PyTorch2026]. 이 기계에서 epoch 학습 시간의 중앙값은 세 번 돌린 범위로 CPU가 0.48~0.51초, MPS가 1.02~1.06초여서 MPS가 두 배쯤 느렸다. batch 64에 parameter 10만 개인 작은 계산에서는 batch마다 데이터를 device로 옮기고 연산을 부르는 비용이 계산 자체보다 클 수 있다. 이 장은 그 비용을 나눠 재지 않았다. 시간을 잴 때는 MPS 계산이 끝나기를 기다린 뒤 시계를 멈췄다([2.5장 §5.5](../part02-math-and-tools/02-05-pytorch-basics.md#55-시간-재기-warm-up과-동기화)). best validation accuracy는 CPU 0.9758, MPS 0.9754로 달랐다. device가 다르면 같은 seed라도 계산 순서가 달라 결과가 갈릴 수 있다([2.5장 §5.4](../part02-math-and-tools/02-05-pytorch-basics.md#54-cpu와-mps의-결과는-같은가)). batch 크기와 hidden 크기를 키우며 두 device의 시간이 어디서 뒤집히는지 찾아본다.

**7. patience.** 10 epoch를 모두 도는 대신 [4.10장 §3.2](04-10-checkpoints-selection.md#32-직접-구현)의 `EarlyStopping`을 붙이고 epoch 수를 30으로 늘린다. patience를 1, 3, 5로 바꿔 멈춘 epoch, 고른 epoch, 고른 validation accuracy를 seed 0~4로 본다. 표 1처럼 고른 epoch가 seed마다 흩어지는 데이터에서 patience가 작으면 언제 멈추고, 그때 고른 checkpoint가 10 epoch를 모두 돈 경우와 얼마나 다른지 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| `model.eval()`과 `torch.no_grad()` | 둘의 차이는 [4.6장 §2.3](04-06-regularization-normalization.md#23-modeltrain과-modeleval)에서 보았다. 이 장의 `evaluate`는 둘을 함께 쓰고, `evaluate`가 바꿔 둔 모드는 다음 epoch를 시작하는 `train_one_epoch`이 `model.train()`으로 되돌린다 |
| validation set과 test set | validation은 epoch와 hyperparameter를 고르는 데 쓰고, 이 장에서는 train 60,000에서 잘라 냈다. test는 선택이 끝난 뒤 한 번 재고, 다른 사람들이 쓴 이미지다. 「바꿔 보기」도 validation으로만 비교했다 |
| epoch 평균 train loss와 epoch 끝 평가 | 로그의 train loss는 weight가 바뀌는 동안 학습 모드로 모은 평균이다. val loss·val acc는 epoch 끝 weight로 eval 모드에서 잰 값이다. dropout이 있으면 두 조건이 더 달라진다 |
| PyTorch `Dataset`과 datasets의 `Dataset` | 앞의 것은 `__getitem__`·`__len__`을 짜는 `torch.utils.data`의 클래스이고, 뒤의 것은 Hugging Face datasets가 돌려주는 객체다([2.6장 §5.2](../part02-math-and-tools/02-06-dev-environment.md#52-datasets-받아서-캐시하고-나눠-준다)). datasets의 `Dataset`도 PyTorch `DataLoader`에 바로 넘길 수 있다 [@HuggingFace2026k]. 이 장은 standardize를 직접 보이려고 tensor로 꺼내 자기 클래스로 감쌌다 |
| 고른 checkpoint와 마지막 모델 | 고른 checkpoint는 validation accuracy가 가장 높았던 epoch의 상태다. 이 장에서는 test에서 마지막 모델보다 낫지 않았다(M1). model selection은 test를 보지 않고 결정하는 규칙이다 |
| MLP와 CNN | MLP는 784개 픽셀을 순서 없는 숫자 목록으로 본다. convolution(합성곱)은 작은 weight 묶음 하나를 이미지 위로 옮겨 가며, 그 자리의 이웃한 픽셀 값에 weight를 곱해 더하는 연산이다. convolution을 쓰지 않는 모델은 이미지의 픽셀을 모두 같은 순서로 뒤섞어도 학습할 수 있다 [@Goodfellow2016]. 이웃 픽셀의 관계를 구조에 넣은 convolutional neural network(CNN, 합성곱 신경망)는 [5.1장](../part05-architectures/05-01-cnn.md)에서, 이 장의 루프로 CNN을 짧게 학습해 보는 것은 [5.1장 §7](../part05-architectures/05-01-cnn.md#7-학습한-filter는-무엇을-찾나)에서, 작은 CNN classifier를 처음부터 조립하고 augmentation과 구조를 바꿔 재 보는 것은 [6.2장](../part06-computer-vision/06-02-build-cnn-classifier.md)에서 본다 |

## 정리

- 데이터 단계는 고정한 revision으로 받기, datasets 기본 decode(Pillow)로 풀어 `(N, 784)` float tensor로 바꾸기, seed 0 순열로 train 55,000·validation 5,000 나누기, train 통계(평균 0.1307, standard deviation 0.3082)로 standardize하기다. test 10,000은 마지막까지 따로 둔다.
- `Dataset` 하위 클래스는 `__getitem__`이 예제 하나를, `__len__`이 크기를 낸다. `DataLoader`가 이를 `(B, 784)` batch로 쌓고, seed를 준 `generator`가 섞는 순서를 정한다.
- `train_one_epoch`은 `model.train()`, forward와 loss, `zero_grad`·`backward`·`step`, 예제 수로 가중한 epoch 평균이다. MNIST에 넣기 전에 무작위 label 256개를 외우는지 보아 루프를 점검했다.
- `evaluate`는 `model.eval()`과 `torch.no_grad()` 안에서 loss 합, accuracy, confusion matrix를 내고, 대각선을 행 합으로 나눠 class별 recall을 얻는다.
- checkpoint에는 model·optimizer 상태, epoch, torch 전역 RNG와 `DataLoader` generator 상태, 전처리 통계, 설정을 담았다. 이것을 새 프로세스에서 복원해 이어 간 학습은 다섯 seed 모두 끊지 않은 학습과 비트까지 같았다.
- MLP 784-128-10의 test accuracy는 0.9772 ± 0.0014, linear 784-10은 0.9244 ± 0.0008로 다섯 seed 모두 MLP가 높았다(H1). validation accuracy로 고른 epoch는 마지막 epoch보다 test에서 낫지 않았다(M1).

## 확인 문제

1. standardization의 평균과 standard deviation을 train·validation·test를 모두 합친 70,000장으로 구하면 무엇이 문제인가?
2. `train_one_epoch`에서 `opt.zero_grad()`를 빼면 어떻게 되나?
3. 이어 학습에서 checkpoint의 `optimizer` 상태를 불러오지 않고 model 상태만 불러오면 어떻게 되나?
4. 매 epoch 끝에 test set도 재어, test accuracy가 가장 높은 epoch를 고르면 무엇이 문제인가?

<details>
<summary>답</summary>

1. validation과 test의 정보가 전처리에 들어간다. 데이터에서 배우는 것은 training set에서만 구한다는 규칙([3.4장 §6.5](../part03-ml-basics/03-04-data-splits.md#65-막는-규칙))을 어기는 data leakage(데이터 누수)이고, 그러면 validation과 test가 더는 모델이 처음 보는 데이터가 아니다. 이 장의 데이터에서 70,000장으로 구한 값은 평균 0.130925, standard deviation 0.308449로, train 55,000장의 0.130686·0.308153과 넷째 자리에서 달랐다. 차이는 작지만 데이터마다 크기를 미리 알 수 없으므로 규칙을 지킨다.
2. gradient는 기본으로 더해지므로 step마다 지금 batch의 gradient가 아니라 그때까지 모든 batch의 gradient 합으로 parameter를 고친다. 이 장의 MLP 기본 설정(seed 0)에서 빼고 3 epoch 학습해 보았더니 validation accuracy가 0.5576이었다(넣으면 0.9698). epoch 끝의 첫 layer weight gradient norm(노름)은 0.3~0.5에서 90 안팎으로 커졌다. 오류 없이 학습이 망가지는 버그다. 다만 §4의 무작위 label 256개 점검에서는 빼도 loss가 오히려 빨리 줄었다. 이렇게 외우기를 돕는 결함은 작은 dataset 점검을 통과하므로, 정상 루프와 비교해야 드러난다. [4.7장 §7.1](04-07-training-stability.md#71-오류-없이-틀리는-버그)의 XOR 학습에서도 같은 버그가 test accuracy 0.625로 드러났다.
3. Adam의 moment가 0에서 다시 쌓이고 step 수도 처음부터 센다. bias correction(편향 보정) 때문에 이어 간 첫 step에서 parameter마다 거의 learning rate만큼 움직인다([4.5장 §3.4](04-05-optimizers-learning-rate.md#34-bias-correction과-첫-step)). learning rate도 optimizer의 `param_groups`에 들어 있어서 [@PyTorch2026j] scheduler를 쓴다면 처음 값으로 돌아간다. [4.10장 §1.2](04-10-checkpoints-selection.md#12-빠뜨리면-이어-학습이-어긋난다)의 scheduler를 쓴 synthetic data 실험에서, 끊지 않은 학습과의 parameter 최대 차이는 optimizer 상태를 빼 learning rate까지 처음 값으로 돌아간 경우 0.041~0.057이었고, learning rate만 맞춘 경우에도 0.018~0.023이었다. 이어 간 학습은 끊지 않은 학습과 다른 실험이 된다.
4. test set이 선택에 쓰여 더는 처음 보는 데이터가 아니다. test 예제는 모델에 관한 어떤 선택에도 쓰면 안 된다 [@Goodfellow2016]. 열 epoch 가운데 test 점수가 가장 높은 것을 고르면 그 점수에는 test 데이터의 우연한 흔들림까지 고른 몫이 들어가 부풀려진다([4.10장 §5](04-10-checkpoints-selection.md#5-고르기가-점수를-부풀린다)). 선택은 validation set으로 하고 test는 마지막에 한 번 잰다.

</details>

## 더 읽을거리

- [@PyTorch2026k] 튜토리얼 「Datasets & DataLoaders」와 「Optimizing Model Parameters」. 사용자 정의 `Dataset`, `DataLoader`, training loop 안의 세 단계와 평가 loop를 짧은 예로 보인다
- [@PyTorch2026c] `torch.utils.data` 문서. map-style dataset과 `DataLoader`의 인자(`batch_size`, `shuffle`, `generator`, `num_workers`, `drop_last`)를 정리한다
- [@HuggingFace2026k] datasets 문서의 「Load image data」와 「Use with PyTorch」. image 열의 decode와 torch format을 설명한다
- [@PyTorch2026j] 튜토리얼 「Saving and Loading Models」. checkpoint에 무엇을 담고 어떤 순서로 불러오는지 정리한다
- [@LeCun2024] MNIST dataset card. 데이터의 출처, 전처리, split, 라이선스 표시를 적는다
