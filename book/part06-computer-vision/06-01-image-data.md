# 6.1 이미지 데이터: preprocessing과 augmentation

> **수준** L3 · **선수** [2.1 vector·matrix·tensor](../part02-math-and-tools/02-01-vectors-matrices-tensors.md), [4.6 regularization과 normalization](../part04-deep-learning/04-06-regularization-normalization.md) · **이 장의 질문** 해상도·채널·정규화·리사이즈는 모델 입력을 어떻게 바꾸나? 어떤 증강이 언제 해로운가?

## 한눈에

- 이미지 파일은 decode, tensor(텐서) 변환, resize, normalization(정규화)을 거쳐 batch(배치) 단위의 모델 입력 `(B, C, H, W)`가 된다. 이 preprocessing(전처리)은 train·test·배포 입력에 똑같이 걸고, data augmentation(데이터 증강)은 train에만 batch마다 새로 건다.
- 크기를 줄이는 방식이 입력을 바꾼다. 1픽셀 획을 28에서 7로 줄이면 `F.interpolate`의 기본 설정(antialias 없음)인 nearest와 bilinear는 획의 위치에 따라 획을 지우고, antialias를 켜면 어느 위치에서든 남긴다. 해상도 7로 학습한 MNIST convolutional neural network(CNN, 합성곱 신경망)에 test를 다른 방식으로 줄여 넣자 accuracy(정확도)가 0.880에서 0.454로 떨어졌다.
- normalization 값은 channel(채널)마다 training set(학습 세트)에서만 구한다. pre-trained model(사전학습 모델)을 쓸 때는 그 weight(가중치)가 정한 resize·자르기·평균·standard deviation(표준편차)을 그대로 쓴다.
- 정답을 지키는 augmentation은 돕고 정답을 바꾸는 augmentation은 해롭다. MNIST 2,000장에서 ±2픽셀 이동은 seed(시드) 5~9 모두에서 test accuracy를 올렸고(평균 0.955 → 0.968), 좌우 뒤집기와 180도 회전은 모두에서 내렸다. 180도 회전은 class(클래스) 6의 recall(재현율)을 가장 많이 내렸고, 6과 9를 서로 헷갈리게 했다.
- bounding box(경계 상자, 이 장에서는 box)와 mask(마스크)는 이미지와 같은 기하 변환을 받아야 한다. 좌우 뒤집기는 $x_1' = W - x_2$, $x_2' = W - x_1$이다. 자르기에서는 좌표만 잘라 낸 box가 남은 물체보다 훨씬 클 수 있어, mask가 있으면 box를 mask에서 다시 구한다.

## 1. 파일에서 tensor까지

모델이 받는 것은 숫자 tensor이고, 디스크에 있는 것은 PNG나 JPEG 같은 압축 파일이다. 그 사이의 단계를 preprocessing이라 한다. Google의 용어집은 preprocessing을 데이터를 모델 학습에 쓰기 전에 처리하는 일로 정의한다 [@Google2026]. Goodfellow 등은 이미지의 값 범위를 맞추는 것이 꼭 필요한 유일한 preprocessing이라고 쓴다 [@Goodfellow2016]. 많은 computer vision(컴퓨터 비전) 구조는 정해진 크기의 이미지를 요구하므로 이미지를 그 크기에 맞게 자르거나 크기를 바꿔야 하지만, 크기가 다른 입력을 받는 convolution(합성곱) 모델도 있다 [@Goodfellow2016].

preprocessing과 augmentation은 거는 곳이 다르다. Goodfellow 등은 dataset(데이터셋) augmentation을 training set에만 거는 preprocessing으로 볼 수 있다고 쓴다 [@Goodfellow2016]. augmentation이 아닌 preprocessing은 train과 test 양쪽에 똑같이 걸어 예제를 더 표준적인 꼴로 만든다 [@Goodfellow2016]. 이 장에서 따라갈 길은 다음과 같다.

```mermaid
flowchart TD
  F["이미지 파일 바이트<br/>PNG·JPEG"] --> D["decode<br/>Pillow 이미지와 mode"]
  D --> T["uint8 (H, W, C)<br/>→ float (C, H, W), 0~1"]
  T --> R["resize·자르기<br/>정해진 크기로"]
  R -->|train| A["augmentation<br/>batch마다 새로"]
  A --> N["normalize<br/>train 통계"]
  R -->|"test·배포"| N
  N --> M["모델 입력 (B, C, H, W)"]
```

그림: 이미지 한 장이 모델 입력이 되는 길. train과 평가가 갈리는 곳은 augmentation 하나다. resize·normalize는 양쪽이 같은 코드와 같은 값을 써야 한다(§3.3).

### 1.1 mode와 channel

[2.1장 §3.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#31-사진-높이너비channel)에서 컬러 이미지를 `(H, W, C)`나 `(C, H, W)` 순서의 숫자 배열로 보았다. torchvision은 tensor 이미지를 `(C, H, W)`로, 그 batch를 `(N, C, H, W)`로 받는다 [@Torchvision2026]. 이 책은 batch 크기를 `B`로 써서 `(B, C, H, W)`로 적는다. torchvision은 값의 범위를 dtype(데이터 타입)으로 정한다. float tensor 이미지는 [0, 1], uint8 이미지는 보통 [0, 255]로 본다 [@Torchvision2026].

파일을 열면 그 전에 한 단계가 더 있다. Python에서 이미지를 여는 라이브러리 Pillow는 image의 mode로 픽셀 하나가 어떤 종류의 값을 몇 비트로 담는지 정한다 [@Pillow2026]. mode L은 8비트 픽셀의 grayscale, RGB는 8비트 셋의 true color, RGBA는 8비트 넷으로 true color에 투명도 mask가 붙는다 [@Pillow2026]. Pillow는 channel을 band라 부르고, RGBA 이미지는 R·G·B·A 네 band를 가진다 [@Pillow2026]. mode가 channel 수를 정하는 셈이다.

```python
import numpy as np
import torch
from PIL import Image

rgba = Image.new("RGBA", (4, 3), (200, 100, 50, 128))   # 너비 4, 높이 3, 픽셀 하나의 값 (R, G, B, A)
for img in (rgba, rgba.convert("RGB"), rgba.convert("L")):
    a = np.asarray(img)                                  # (H, W, C) 또는 (H, W), uint8
    print(img.mode, img.getbands(), a.shape, a.dtype, a[0, 0])
gray3 = np.asarray(rgba.convert("L").convert("RGB"))     # 흑백을 다시 세 channel로
print(gray3[0, 0], (gray3[..., 0] == gray3[..., 1]).all() and (gray3[..., 1] == gray3[..., 2]).all())
x = torch.from_numpy(np.array(rgba.convert("RGB"))).permute(2, 0, 1).float() / 255   # (C, H, W), 0~1
print(tuple(x.shape), x[:, 0, 0])
g = torch.rand(2, 1, 3, 4)                               # 흑백 batch (B, 1, H, W)
e, r = g.expand(-1, 3, -1, -1), g.repeat(1, 3, 1, 1)     # channel 축만 3으로
print(tuple(e.shape), tuple(r.shape), e.data_ptr() == g.data_ptr(), r.data_ptr() == g.data_ptr())
```

```text
RGBA ('R', 'G', 'B', 'A') (3, 4, 4) uint8 [200 100  50 128]
RGB ('R', 'G', 'B') (3, 4, 3) uint8 [200 100  50]
L ('L',) (3, 4) uint8 124
[124 124 124] True
(3, 3, 4) tensor([0.7843, 0.3922, 0.1961])
(2, 3, 3, 4) (2, 3, 3, 4) True False
```

Pillow의 크기는 (너비, 높이)로 주지만 NumPy 배열은 `(H, W, C)`라서 `(3, 4, 4)`가 되었다. mode L은 channel 축이 없는 `(H, W)` 배열이다. RGBA를 RGB로 바꾸자 넷째 값 128이 빠졌고, 같은 픽셀을 L로 바꾸자 숫자 하나 124가 되었다. `permute(2, 0, 1)`과 255로 나누기가 `(H, W, C)` uint8을 `(C, H, W)`의 0~1 float로 옮긴다.

### 1.2 흑백을 3 channel 모델에

흑백 이미지를 RGB 세 channel을 받는 모델에 넣는 한 방법은 channel 하나를 세 번 복제하는 것이다. 위 출력의 넷째 줄은 L을 다시 RGB로 바꾼 결과로, 세 channel 값이 모두 124로 같았다. torchvision의 이미지 변환에는 옛 `torchvision.transforms`(v1)와 box·mask도 받는 `torchvision.transforms.v2`(v2)가 있고, 문서는 v2를 권한다 [@Torchvision2026]. torchvision의 `transforms.Grayscale`도 `num_output_channels`가 3이면 r == g == b인 3 channel 이미지를 돌려준다고 문서에 적는다 [@Torchvision2026b]. 이 설명은 v1 transform의 문서에 있고, v2에는 RGB가 아닌 이미지를 RGB로 바꾸는 `v2.RGB`와 grayscale로 바꾸는 `v2.Grayscale`이 있다 [@Torchvision2026].

tensor에서는 `expand`와 `repeat`가 같은 shape `(2, 3, 3, 4)`를 냈다. 마지막 줄의 `data_ptr`를 보면 `expand`의 결과는 원래 tensor와 같은 메모리를 가리키고, `repeat`는 새 메모리에 값을 복사했다. 세 channel이 같은 값을 갖는다는 점은 둘이 같다.

### 1.3 datasets는 이미지를 파일 바이트로 둔다

[4.11장 §1.2](../part04-deep-learning/04-11-build-training-loop.md#12-받아서-tensor로-바꾸기)에서 MNIST를 `load_dataset`으로 읽어 tensor로 바꿨다. 그 안을 한 단계 더 연다. datasets는 열의 이름과 type을 정하는 구조를 feature라 부르며 [@HuggingFace2026k], machine learning(머신러닝)의 feature(특징)와는 다르다. 이미지 열의 type인 Image feature는 Arrow에 `bytes`와 `path` 두 칸의 struct로 저장된다. 이미지 파일의 바이트나 경로를 두고, 픽셀 배열은 두지 않는다 [@HuggingFace2026o]. Pillow 이미지를 저장할 때는 파일 경로가 있으면 경로를 두고, 없으면 PNG 같은 압축 파일의 바이트로 바꿔 둔다 [@HuggingFace2026o]. 픽셀은 image 열에 접근할 때 Image feature가 decode한다 [@HuggingFace2026k]. `Image(decode=False)`로 두면 PIL 이미지 대신 `{"path": …, "bytes": …}` 꼴의 dict를 그대로 돌려준다 [@HuggingFace2026o].

[2.6장 §5.3](../part02-math-and-tools/02-06-dev-environment.md#53-무엇을-대신하고-무엇을-가리나)의 표는 datasets가 원본 파일 형식과 저장소에서 받는 파일의 범위를 가린다고 했다. 4.11장과 같은 revision의 캐시를 열어 실제 파일과 크기, 저장된 바이트를 본다. 이 블록은 4.11장처럼 `HF_HUB_OFFLINE=1`로 캐시만 읽었다.

```python
import os
from datasets import Image, load_dataset
from huggingface_hub import snapshot_download

REV = "77f3279092a1c1579b2250db8eafed0ad422088c"        # 4.11장과 같은 revision
root = snapshot_download("ylecun/mnist", repo_type="dataset", revision=REV, local_files_only=True)
for d, _, files in sorted(os.walk(root)):
    for f in sorted(files):
        p = os.path.join(d, f)
        print(os.path.relpath(p, root), os.path.getsize(p))
ds = load_dataset("ylecun/mnist", revision=REV)
raw = ds["test"].cast_column("image", Image(decode=False))[0]["image"]   # 풀지 않은 값
print(raw["path"], len(raw["bytes"]), raw["bytes"][:8])
img = ds["test"][0]["image"]                             # 풀면 Pillow 이미지
print(type(img).__name__, img.mode, img.size, tuple(ds["test"].with_format("torch")[0]["image"].shape))
```

```text
README.md 6971
mnist/test-00000-of-00001.parquet 2595890
mnist/train-00000-of-00001.parquet 15561616
None 254 b'\x89PNG\r\n\x1a\n'
PngImageFile L (28, 28) (1, 28, 28)
```

revision 하나의 snapshot에는 dataset card(데이터셋 카드)인 `README.md`(6,971바이트)와 split마다 Parquet 파일 하나가 있다. test가 2,595,890바이트, train이 15,561,616바이트다. 저장된 값은 경로가 없고(`None`) 254바이트의 이미지 파일이며, 바이트가 `\x89PNG`로 시작한다. 풀면 Pillow의 `PngImageFile`, mode L, 28×28이다. torch format으로 읽으면 channel 축 하나를 앞에 붙인 `(1, 28, 28)`이 된다.

그래서 MNIST 한 장을 쓸 때마다 PNG를 푸는 계산이 든다. datasets 문서는 dataset의 모든 이미지를 decode하지 않도록 행 번호로 먼저 고른 뒤 image 열을 부르라고(`dataset[0]["image"]`) 권한다 [@HuggingFace2026k].

## 2. 해상도와 resize

### 2.1 크기를 바꾸는 방식

입력 크기를 바꾸는 resize는 새 격자의 픽셀 값을 옛 격자의 값에서 정하는 interpolation(보간)이다. interpolation으로 크기를 키우는 upsampling(업샘플링)은 [5.1장 §4.5](../part05-architectures/05-01-cnn.md#45-transposed-convolution과-upsampling-심화)에서 보았다. 이 장은 주로 줄이는 쪽을 본다. PyTorch의 `F.interpolate`가 고를 수 있는 방식은 nearest, linear, bilinear, bicubic, trilinear, area, nearest-exact이고 [@PyTorch2026l], 기본값은 `'nearest'`다 [@PyTorch2026l]. 입력의 shape는 batch 축, channel 축, 그리고 공간 축(1차원 신호면 하나, 이미지면 높이와 너비 둘, 3차원 volume이면 셋)으로 해석되므로, 이미지는 `(B, C, H, W)`로 넣는다 [@PyTorch2026l].

| 방식 | 새 픽셀 값 | 근거 |
|---|---|---|
| nearest | 가장 가까운 입력 픽셀 하나를 고르고 나머지는 무시한다 | Pillow의 NEAREST [@Pillow2026] |
| bilinear | 이웃 픽셀 사이를 linear하게 섞는다. 줄일 때 Pillow는 출력 픽셀에 기여할 수 있는 모든 입력 픽셀을 쓰지만, antialias를 끈 `F.interpolate`는 축마다 이웃 둘, 곧 2×2 픽셀만 섞는다(§2.2) | [@Pillow2026] |
| bicubic | 이웃 픽셀을 cubic interpolation으로 섞는다. overshoot가 생겨 dtype에 따라 음수나 255보다 큰 값이 나올 수 있고, uint8 입력은 0~255로 잘린다 | [@Pillow2026], [@PyTorch2026l] |
| area | 출력 칸에 들어가는 입력 픽셀의 평균. PyTorch는 4차원 입력에서 `adaptive_avg_pool2d`로 계산한다 | [@PyTorch2026p] |

nearest에는 두 가지가 있다. PyTorch 문서는 `mode='nearest-exact'`가 scikit-image·PIL의 nearest neighbour와 맞고, `mode='nearest'`는 OpenCV `INTER_NEAREST`의 알려진 문제를 그대로 따른다고 적는다 [@PyTorch2026l]. 두 이름이 같은 픽셀을 고르지 않는다는 뜻이다. 다음 절의 실행에서 그 차이가 보인다. Pillow의 BOX 방식은 원본의 각 픽셀이 출력 픽셀 하나에 같은 비중으로 기여하는 방식이라 [@Pillow2026], PyTorch의 area와 같은 생각이다.

`align_corners`는 linear 계열 방식에서 쓰는 기하 약속이다. PyTorch 문서는 설정과 상관없이 픽셀을 점이 아니라 정사각형으로 본다 [@PyTorch2026l]. `True`면 입력과 출력의 모서리 픽셀 중심을 맞추고, `False`면 모서리 픽셀의 바깥 꼭짓점을 맞춘다 [@PyTorch2026l]. linear 계열 mode에서 `None`이면 `False`로 다룬다 [@PyTorch2026l]. 이 장의 코드는 모두 기본값(`False`)을 쓴다.

### 2.2 aliasing과 antialias

줄이면 정보가 사라진다. 문제는 사라지는 방식이다. Zhang은 이미지 같은 신호를 downsample할 때의 교과서적 해법이 low-pass filter(저역 통과 필터)로 antialiasing하는 것이고, 그러지 않으면 신호의 높은 주파수 성분이 낮은 주파수로 aliasing(앨리어싱)된다고 쓴다 [@Zhang2019]. 주파수는 [5.1장 §7.3](../part05-architectures/05-01-cnn.md#73-첫-layer-filter)에서 본 대로 일정 거리 안에 밝고 어두운 변화가 몇 번 반복되는지다. aliasing은 새 격자가 담을 수 없는 촘촘한 변화가 원래 없던 느린 변화로 나타나는 것이다. 격자가 담을 수 있는 촘촘함에는 한계가 있다. 밝고 어두운 변화 한 번(한 주기)을 나타내려면 밝은 칸과 어두운 칸이 적어도 하나씩 있어야 하므로, 격자 간격이 $d$면 주기가 $2d$보다 짧은 변화는 담지 못한다. low-pass filter는 느린 변화(낮은 주파수)는 남기고 촘촘한 변화(높은 주파수)는 줄이는 filter이고, 이웃 픽셀의 평균이 가장 간단한 예다. 5.1장의 kernel과 달리 weight를 학습하지 않고 정해 둔다. Bronstein 등도 격자를 거칠게 만드는 흔한 방법으로, 국소 평균 같은 low-pass antialiasing filter를 건 뒤 격자 점을 일정 간격으로 골라 남기는 것을 든다 [@Bronstein2021].

숫자로 본다. 28×28 이미지에 1픽셀 폭의 세로 획 하나를 열 12~15 중 한 곳에 두고 7×7로 줄인다. 획이 남긴 가장 큰 값을 방식마다 출력한다.

```python
import torch
import torch.nn.functional as F

ways = {"nearest": dict(mode="nearest"), "bilinear": dict(mode="bilinear"),
        "bilinear+antialias": dict(mode="bilinear", antialias=True), "area": dict(mode="area")}
for name, kw in ways.items():
    vals = []
    for c in range(12, 16):                              # 1픽셀 세로 획이 놓인 열
        x = torch.zeros(1, 1, 28, 28)
        x[..., c] = 1.0
        vals.append(round(F.interpolate(x, size=(7, 7), **kw).max().item(), 4))   # 28 -> 7
    print(f"{name:19s}", vals)
```

```text
nearest             [1.0, 0.0, 0.0, 0.0]
bilinear            [0.0, 0.5, 0.5, 0.0]
bilinear+antialias  [0.1562, 0.2188, 0.2188, 0.1562]
area                [0.25, 0.25, 0.25, 0.25]
```

nearest는 네 열 가운데 한 열만 골라 그 열에 있는 획만 1로 남기고 나머지는 지웠다. antialias 없는 bilinear는 출력 칸마다 이웃한 입력 두 열만 섞어서, 획이 그 두 열에 있으면 0.5로 남고 나머지 두 열에 있으면 사라졌다. 획을 1픽셀 옮기기만 해도 줄인 이미지가 완전히 달라진다. Zhang은 max pooling과 average pooling(풀링), stride가 있는 convolution 같은 흔한 downsampling이 이 한계를 무시해서, 입력을 조금만 옮겨도 널리 쓰는 CNN의 출력이 크게 바뀔 수 있다고 지적한다 [@Zhang2019]. 같은 일이 입력을 줄이는 단계에서도 일어난다. 반면 area는 4×4 칸의 평균이라 어느 열에서나 0.25이고, antialias를 켠 bilinear는 0.1562~0.2188로 위치에 따라 조금 다르지만 획을 지우지 않았다. 입력 열 하나만 1인 이미지로 출력 열 3이 입력 열마다 주는 weight를 재 보면 차이가 보인다. antialias 없는 bilinear는 열 13·14에 0.5씩만 주었고, antialias를 켠 bilinear는 열 10~17의 여덟 열에 가운데일수록 큰 weight(0.03125, 0.09375, 0.15625, 0.21875, 0.21875, 0.15625, 0.09375, 0.03125)를 주었다. 열 12~15에 놓인 획이 남긴 0.1562와 0.2188이 이 weight다. 이웃 두 열 대신 넓은 범위의 weighted average(가중 평균)를 내므로 low-pass filter 구실을 해서, 어느 열의 획도 지우지 않는다.

[`resize_check.py`](../code/part06/06-01-image-data/README.md)는 열 0~27 모두에서 같은 측정을 한다. 획이 사라진 위치가 nearest 21곳, bilinear 14곳이었고, antialias를 켠 bilinear와 area는 0곳이었다. 정확히 반으로 줄일 때는 사정이 다르다. 1픽셀 줄무늬 0, 1, 0, 1, …을 28에서 14로 줄이면 antialias 없는 bilinear도 이웃 두 열의 평균이라 모든 값이 0.5였다. 이때 nearest는 모두 0, nearest-exact는 모두 1이었다. 출력 칸 $o$마다 nearest는 입력 열 $2o$를, nearest-exact는 열 $2o + 1$을 고른 것이다.

![폭 96픽셀의 촘촘해지는 줄무늬를 nearest, bilinear, bilinear+antialias, area로 24픽셀까지 줄인 결과](../figures/06-01-antialias.svg)

그림: 위는 오른쪽 끝에서 줄 간격이 2픽셀이 되도록 점점 촘촘해지는 세로 줄무늬이고, 아래 넷은 이를 폭 24로 줄인 결과다. 점선 오른쪽(입력 열 24부터)은 줄무늬의 주기가 8픽셀보다 짧아, 입력 4픽셀을 한 칸으로 줄인 출력 격자가 담을 수 없는 곳이다.

이 줄무늬의 주기는 입력 열 $c$에서 약 $192/c$픽셀이라 열 24에서 8픽셀이 된다. 출력 한 칸은 입력 4픽셀이므로 출력이 담을 수 있는 가장 짧은 주기는 8픽셀이다. 점선 오른쪽(출력 열 6~23)에서 입력의 평균 밝기는 0.4995다. antialias를 켠 bilinear는 그 구간의 출력을 0.4506~0.5616으로 거의 고른 회색으로 남겼다. nearest는 0.0092~0.8746, antialias 없는 bilinear는 0.1360~0.9236의 굵은 줄무늬를 만들었다. 입력에 없던 느린 무늬가 생긴 것이 aliasing이다. area(0.3624~0.6874)는 줄무늬가 그보다 약하게 남았다. 이 측정에서 촘촘한 변화를 가장 잘 걸러 낸 것은 antialias를 켠 bilinear였다.

**기본값이 라이브러리마다 다르다.** `F.interpolate`의 `antialias`는 기본값이 `False`이고 `'bilinear'`·`'bicubic'`에서만 지원된다 [@PyTorch2026l]. 이를 `align_corners=False`와 함께 켜면 축소 결과가 Pillow의 결과와 맞는다 [@PyTorch2026l]. torchvision `v2.Resize`는 interpolation 기본값이 bilinear이고 antialias 기본값이 `True`다 [@Torchvision2026b]. `v2.Resize`에 PIL 이미지를 넣으면 bilinear·bicubic에서 antialias 인자와 상관없이 언제나 antialiasing된다 [@Torchvision2026b]. 그래서 학습은 torchvision으로, 배포는 `F.interpolate` 기본값으로 줄이면 두 입력이 달라진다. 그 결과는 §3.3에서 잰다.

> **주의** `F.interpolate(x, size=…)`의 기본 mode는 nearest이고, bilinear를 골라도 antialias는 꺼져 있다. 크게 줄일수록 가는 획과 촘촘한 무늬가 위치에 따라 사라지거나 없던 무늬가 생긴다. 줄일 때는 `mode="bilinear", antialias=True`를 쓴다. `mode="area"`는 칸 안의 평균이라 획을 지우지는 않지만, §2.2의 줄무늬에서는 antialias를 켠 bilinear보다 촘촘한 무늬를 덜 걸렀다.

### 2.3 비율이 다른 이미지: 늘이기·자르기·채우기

카메라 사진은 보통 정사각형이 아니다. 너비와 높이의 비를 aspect ratio(종횡비)라 한다. 너비 250, 높이 200인 사진을 200×200 입력으로 만드는 길은 셋이다.

| 방법 | 계산 | 무엇을 잃나 |
|---|---|---|
| 늘이기 | 가로 0.8배, 세로 1배로 200×200 | 비율이 바뀐다. 원이 너비가 높이의 0.8배인 타원이 된다 |
| 짧은 변 맞춤 + 가운데 자르기 | 짧은 변 200에 맞추면 250×200, 가운데 200×200 | 양쪽 25열씩, 너비의 20%가 잘린다. 가장자리의 물체가 사라질 수 있다 |
| 긴 변 맞춤 + 채우기 | 긴 변 250을 200에 맞추면 200×160, 위아래 20행씩 채운다 | 입력 픽셀의 20%가 정보 없는 채움 값이다 |

AlexNet을 학습한 Krizhevsky 등은 해상도가 제각각인 ImageNet 이미지를 짧은 변이 256이 되게 크기를 바꾼 뒤 가운데 256×256을 잘라 고정 크기로 만들었다 [@Krizhevsky2012]. VGG도 비율을 유지해 크기를 바꾼 train 이미지의 짧은 변을 $S$라 하고, 거기서 224×224를 잘라 입력으로 쓴다 [@Simonyan2015]. 둘 다 둘째 길이다. torchvision `v2.Resize`도 `size`를 정수 하나로 주면 짧은 변을 그 값에 맞추고 비율을 유지한다 [@Torchvision2026b]. `v2.CenterCrop`은 가운데를 자르고, 출력 크기보다 작은 변이 있으면 0으로 채운 뒤 자른다 [@Torchvision2026b]. 채우는 `v2.Pad`는 0 같은 상수로 채우는 `constant`(기본값, 채움 값 기본 0) 말고도 `edge`·`reflect`·`symmetric` 방식을 둔다 [@Torchvision2026b].

어느 길이 나은지는 데이터가 정한다. 물체가 사진 가운데에 있다고 기대할 수 있으면 자르기가 물체를 잃지 않고 비율을 지킨다. 가장자리까지 봐야 하는 문서나 object detection(객체 검출)은 자르기가 정답을 잘라 낼 수 있어, 채우기나 늘이기를 쓰고 box를 함께 바꾼다(§6). 어느 길이든 train과 배포에 같은 길을 써야 한다(§3.3).

### 2.4 해상도가 바꾸는 것: 정보와 계산

해상도를 줄이면 계산이 줄고 정보도 준다. [5.1장 §4.4](../part05-architectures/05-01-cnn.md#44-곱셈-수)에서 convolution layer(층)의 곱셈 수가 출력 원소 수 $C_{\text{out}} H_{\text{out}} W_{\text{out}}$에 비례한다고 보았다. 높이와 너비를 반으로 줄이면 convolution의 곱셈은 4분의 1이 된다. 학습 중 저장하는 activation도 [4.8장 §1](../part04-deep-learning/04-08-gpu-memory.md#1-무엇이-메모리를-차지하나)에서 본 대로 batch와 해상도에 따라 커진다. ViT처럼 이미지를 patch(패치)로 자르는 모델에서는 해상도가 token(토큰) 수를 바꾸며, 그 셈은 [6.3장 §3.5](06-03-vit-swin.md#35-token-수와-해상도)에서 본다.

정보가 얼마나 주는지는 task(과제)가 정한다. MNIST로 잰다. 실험 설정은 실행 전에 정해 두었다. [4.11장](../part04-deep-learning/04-11-build-training-loop.md)과 같은 revision과 split에서 train 55,000의 앞 2,000장으로 학습하고 test 10,000장으로 잰다. 모델은 [5.1장 §7.1](../part05-architectures/05-01-cnn.md#71-mnist에-작은-cnn)의 CNN이고, 해상도에 따라 마지막 `Linear`의 입력 크기만 바뀐다. 14와 7은 0~1 픽셀을 `mode="bilinear", antialias=True`로 train·test 모두 줄였다. Adam(learning rate(학습률) 0.001), batch 64로 15 epoch(480 step) 학습하고, 그 해상도의 학습 2,000장 픽셀로 구한 평균과 standard deviation으로 standardize했다. 모델 seed는 5~9다.

| 해상도 | parameter(파라미터) 수 | 이미지 한 장의 곱셈 수 | test accuracy(seed 5~9) |
|---|---|---|---|
| 28×28 | 20,490 | 1,031,744 | 0.9549 ± 0.0041 (0.9503~0.9597) |
| 14×14 | 7,690 | 256,896 | 0.9460 ± 0.0041 (0.9406~0.9505) |
| 7×7 | 5,130 | 48,848 | 0.8802 ± 0.0096 (0.8661~0.8923) |

평균 ± standard deviation은 다섯 seed의 값이고, 괄호는 최솟값~최댓값이다. 곱셈 수는 convolution 둘과 `Linear`를 더한 것이다. 14에서는 곱셈이 28의 0.249배로 줄었는데 accuracy는 0.009 내려갔다. 7에서는 곱셈이 0.047배였고 accuracy는 0.075 내려갔다. 다섯 seed 모두에서 28 > 14 > 7이었다. 28에서 7로 가면서 recall(다섯 seed 평균)은 class 5(0.977 → 0.828)와 4(0.960 → 0.840)가 가장 많이 떨어졌고, 1(0.991 → 0.977)·6(0.944 → 0.922)·0(0.989 → 0.966)은 덜 떨어졌다. 8은 28에서도 recall이 가장 낮았고(0.914), 7에서도 0.801로 가장 낮았다. parameter 수가 해상도에 따라 바뀐 것은 마지막 `Linear` 때문이다. convolution의 parameter 수에는 $H$와 $W$가 없다(5.1장 §4.4).

실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, CPU thread 6개, float32다. 학습 하나에 1.9~6.0초, §5의 실험까지 서른 번의 학습에 두 번의 실행에서 115초와 142초 걸렸다. 새 프로세스로 두 번 돌려 시간 줄을 뺀 출력이 같았다. 코드는 [`book/code/part06/06-01-image-data/aug_mnist.py`](../code/part06/06-01-image-data/README.md)다.

## 3. channel과 normalization

### 3.1 channel마다 train 통계로

입력 normalization이 모델 밖의 preprocessing이고 통계는 training set에서만 구한다는 것은 [4.6장 §1.2](../part04-deep-learning/04-06-regularization-normalization.md#12-입력-normalization은-모델-밖에서-한다)에서 보았다. 통계를 test까지 넣어 구하면 preprocessing 단계의 data leakage(데이터 누수)가 된다([3.4장 §6.3](../part03-ml-basics/03-04-data-splits.md#63-전처리-누수-전체-데이터로-고른-feature)). 흑백인 MNIST는 4.11장처럼 scalar(스칼라) 평균 하나와 standard deviation 하나면 된다. 컬러 이미지는 channel마다 따로 구한다.

torchvision `v2.Normalize`의 식이 그 모양이다. channel마다 $\text{output}[c] = (\text{input}[c] - \text{mean}[c]) / \text{std}[c]$로 normalize하고, PIL Image는 받지 않는다 [@Torchvision2026b]. 값을 float로 바꾼 뒤에 거는 단계라는 뜻이다. channel마다 값 범위가 다른 합성 컬러 이미지로 계산한다. 실제 사진의 통계가 아니라 계산을 따라가기 위한 예다.

```python
import torch

g = torch.Generator().manual_seed(0)
lo, hi = torch.tensor([0.0, 0.2, 0.0]), torch.tensor([1.0, 0.6, 0.2])   # channel마다 다른 값 범위
x = lo[:, None, None] + (hi - lo)[:, None, None] * torch.rand(16, 3, 8, 8, generator=g)   # 합성 train (B, C, H, W)
mean, std = x.mean(dim=(0, 2, 3)), x.std(dim=(0, 2, 3))   # channel마다 하나씩, shape (3,)
print(mean.numpy().round(4), std.numpy().round(4))
z = (x - mean[:, None, None]) / std[:, None, None]        # (3, 1, 1)이 (B, 3, H, W)로 broadcast
print(z.mean(dim=(0, 2, 3)).numpy().round(4) + 0.0, z.std(dim=(0, 2, 3)).numpy().round(4))
s = (x - x.mean()) / x.std()                              # 픽셀 전체로 scalar 하나씩 구하면
print(s.mean(dim=(0, 2, 3)).numpy().round(4), s.std(dim=(0, 2, 3)).numpy().round(4))
```

```text
[0.491  0.4029 0.0992] [0.2868 0.1144 0.0576]
[0. 0. 0.] [1. 1. 1.]
[ 0.6476  0.2907 -0.9383] [1.1608 0.463  0.2333]
```

평균은 batch·높이·너비 세 축을 모아 channel 축만 남긴다. 그래서 `dim=(0, 2, 3)`이고 shape가 `(3,)`이다. 빼고 나눌 때는 `(3, 1, 1)`로 바꿔 [2.1장 §5.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#53-broadcasting)의 broadcasting(브로드캐스팅)이 channel 축에 맞춰 붙게 한다. `(3,)`을 그대로 쓰면 broadcasting은 맨 뒤 축인 너비와 맞추려 하므로, 너비가 8인 이 예에서는 오류가 난다. 너비가 마침 3이면 오류 없이 너비 축에 붙어 틀린 값이 나온다. channel마다 normalize하면 세 channel 모두 평균 0, standard deviation 1이 된다. 픽셀 전체로 scalar 하나씩 구하면 전체로는 평균 0이지만 channel마다 평균이 0.6476·0.2907·−0.9383이고, 셋째 channel은 standard deviation이 0.2333으로 좁게 남는다.

평균을 빼는 단위는 문헌마다 다르다. AlexNet은 크기 맞추기 말고는 train set에서 구한 평균을 각 픽셀에서 빼는 것만 했다 [@Krizhevsky2012]. VGG는 train set에서 구한 RGB 평균값, 곧 channel마다의 평균을 각 픽셀에서 뺐다 [@Simonyan2015]. ResNet은 AlexNet 논문을 인용하며 ImageNet 입력에서 픽셀별 평균(per-pixel mean)을 뺀다 [@He2016]. VGG의 평균은 §3.1의 코드처럼 channel마다 하나인 `(3,)`이다. AlexNet과 ResNet의 문장은 평균을 픽셀 위치마다 따로 구했는지, 곧 평균 자체가 `(C, H, W)` 이미지 하나인지를 식으로 밝히지 않는다. 공통점은 train set에서 구한다는 것이다.

### 3.2 pre-trained model의 값

pre-trained model을 쓸 때는 내 데이터의 통계를 새로 구하지 않는다. 그 weight가 학습한 입력과 같은 꼴을 만들어야 하기 때문이다. torchvision 문서는 pre-trained model을 쓰기 전에 맞는 해상도·interpolation으로 resize하고 값을 rescale하는 등 preprocessing을 해야 하며, 정해진 표준 방법은 없고 모델을 어떻게 학습했는지에 따라 다르다고 쓴다 [@Torchvision2026b]. 맞는 preprocessing을 쓰지 않으면 accuracy가 떨어지거나 틀린 출력이 나올 수 있다 [@Torchvision2026b]. 그래서 torchvision은 pre-trained weight마다 필요한 inference(추론) preprocessing transform을 묶어 `weight.transforms`로 제공한다 [@Torchvision2026b].

> **표준과 관례** 「ImageNet 평균·standard deviation」으로 흔히 보는 `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`는 표준이 아니라 특정 weight의 약속이다. torchvision 문서에서 ResNet-50의 `IMAGENET1K_V1` weight는 bilinear로 짧은 변을 256에 맞춘 뒤 가운데 224를 자르고, 값을 [0.0, 1.0]으로 rescale한 다음 이 mean·std로 normalize한다 [@Torchvision2026b]. 같은 구조의 `IMAGENET1K_V2` weight는 짧은 변을 232에 맞춘 뒤 224를 자르고 같은 mean·std를 쓴다 [@Torchvision2026b]. 같은 ResNet-50이라도 weight 버전마다 preprocessing이 다른 것이다. 문서는 이 값을 어떻게 구했는지 적지 않는다. 이 책은 「그 weight를 쓸 때 입력을 이 값으로 normalize한다」까지만 말한다. pre-trained weight 없이 내 데이터로 학습하는 모델에는 내 training set의 통계를 쓴다.

### 3.3 학습과 serving의 preprocessing이 다르면

학습 때 잘 되던 모델이 배포 뒤에 나빠지는 일에는 이름이 있다. Zinkevich는 training-serving skew(학습-제공 편향)를 학습 때의 성능과 serving(서빙) 때의 성능 사이의 차이로 정의하고 [@Zinkevich2025], Google의 용어집도 같은 모델의 두 성능 차이로 정의한다 [@Google2026]. 번역어의 「편향」은 skew, 곧 두 성능이 어긋난다는 뜻이고, layer의 bias(편향)와는 다른 말이다. 원인으로는 학습 pipeline과 serving pipeline이 데이터를 다루는 방식의 불일치, 학습과 serving 사이 데이터의 변화, 모델과 알고리즘 사이의 feedback loop를 든다 [@Zinkevich2025]. 이 절은 첫째 원인인 preprocessing 불일치를 잰다. 둘째 원인은 [1.3장 §2.2](../part01-big-picture/01-03-model-lifecycle.md#22-데이터-수집-서비스에서-만날-입력을-닮게)의 distribution shift(분포 변화)다.

§2.4의 모델에 test를 학습과 다르게 넣는다. 0~1 입력과 0~255 입력은 실행 전에 정한 측정이다. 줄이는 방식을 바꾸는 측정은 앞의 둘이 거의 차이를 내지 않은 것을 보고 더했다.

| 학습 | test 입력 | test accuracy(seed 5~9) |
|---|---|---|
| 28, standardize | 학습과 같다 | 0.9549 ± 0.0041 |
| 28, standardize | standardize 없이 0~1 | 0.9512 ± 0.0064 (0.9416~0.9566) |
| 28, standardize | standardize 없이 0~255 | 0.9505 ± 0.0060 (0.9457~0.9597) |
| 14, bilinear + antialias로 줄임 | 학습과 같다 | 0.9460 ± 0.0041 |
| 14, bilinear + antialias로 줄임 | bilinear, antialias 없이 | 0.9440 ± 0.0064 (0.9340~0.9515) |
| 14, bilinear + antialias로 줄임 | nearest | 0.9243 ± 0.0077 (0.9148~0.9352) |
| 7, bilinear + antialias로 줄임 | 학습과 같다 | 0.8802 ± 0.0096 |
| 7, bilinear + antialias로 줄임 | bilinear, antialias 없이 | 0.7171 ± 0.0194 (0.6839~0.7343) |
| 7, bilinear + antialias로 줄임 | nearest | 0.4541 ± 0.0091 (0.4458~0.4663) |

값의 범위가 틀린 입력은 이 CNN에서 거의 해가 없었다. 0~1 입력은 다섯 seed 모두에서 낮았지만 평균 차이가 0.004였고, 0~255 입력은 네 seed에서 낮고 한 seed에서 같았다. 이 모델의 구조에서 까닭을 찾을 수 있다. 0~1 입력은 standardize한 입력에 0.3073을 곱하고 0.1300을 더한 것이다. convolution과 `Linear`는 linear이고 ReLU와 max pooling은 양수를 곱해도 같은 배율로 커지므로, bias가 없다면 입력에 양수를 곱해도 logit(로짓)이 같은 배율로 커질 뿐 가장 큰 class는 그대로다. bias와 더한 상수가 이 관계를 조금 깨뜨린다. 그래서 이 결과는 이 구조의 성질이고, 일반 규칙이 아니다.

줄이는 방식의 불일치는 크게 해로웠다. 해상도 7에서 학습과 같은 방식이면 0.880이던 accuracy가, test만 antialias 없는 bilinear로 줄이자 0.717, nearest로 줄이자 0.454가 되었다. 다섯 seed 모두에서 그랬다. §2.2에서 본 대로 4분의 1로 줄이면 nearest는 행과 열을 넷에 하나씩만 남기므로, 학습 때 본 적 없는 획 모양이 들어간 것으로 보인다. 2분의 1로 줄인 14에서는 nearest가 0.924로 0.022 내려갔고, antialias 없는 bilinear는 0.002 내려가 네 seed에서 낮고 한 seed에서 높았다. 반으로 줄일 때는 antialias 없는 bilinear도 이웃 둘의 평균이라(§2.2) 학습 입력과 가까웠던 셈이다.

막는 법은 단순하다. Zinkevich의 Rule #32는 가능하면 학습 pipeline과 serving pipeline에서 같은 코드를 재사용하라고 하고, 공통 변환 방법을 쓰면 training-serving skew의 원인 하나가 없어진다고 쓴다 [@Zinkevich2025]. 값 범위의 약속도 코드가 정한다. torchvision v2의 `ToImage`는 tensor·ndarray·PIL 이미지를 torchvision의 `Image` 형식으로 바꾸되 0~255를 0~1로 나누지 않는다 [@Torchvision2026]. v1의 `ToTensor`는 정해진 mode의 PIL 이미지나 uint8 ndarray `(H, W, C)`를 받으면 [0, 255]를 [0.0, 1.0]의 `(C, H, W)` FloatTensor로 바꾸고, 그 밖의 입력은 나누지 않는다 [@Torchvision2026]. 이름이 비슷한 두 변환이 다른 범위를 내므로, 학습과 배포의 코드가 다르면 범위가 어긋날 수 있다. 문서의 전형적 pipeline 예도 `ToDtype(float32, scale=True)`로 [0, 1] float를 만든 뒤 `Normalize`를 두고, `Normalize`가 float 입력을 기대한다고 적는다 [@Torchvision2026].

> **핵심** resize 방식, 자르기, 값 범위, normalization 값은 모델의 일부처럼 다룬다. 학습과 같은 코드로 같은 값을 써서 test·배포 입력을 만든다. 이 장의 MNIST CNN은 값 범위의 불일치에는 둔했지만, 해상도 7에서 줄이는 방식만 바꾸자 accuracy가 0.880에서 0.454로 떨어졌다.

## 4. 이미지 augmentation

### 4.1 종류: 모델에게 무엇이 같다고 가르치나

[4.6장 §3.1](../part04-deep-learning/04-06-regularization-normalization.md#31-label을-바꾸지-않는-변환)에서 data augmentation을 정답을 바꾸지 않는 변환으로 학습 입력을 늘리는 일로 정의했다. Krizhevsky 등도 이미지 데이터의 overfitting(과적합)을 줄이는 가장 쉽고 흔한 방법이 label(라벨)을 바꾸지 않는 변환으로 dataset을 인위적으로 키우는 것이라고 쓴다 [@Krizhevsky2012]. Goodfellow 등은 4.6장에서 본 이동·회전에 경우에 따라 뒤집기를 더하고, 특수한 computer vision 응용에서는 색을 무작위로 흔들거나 입력에 비선형 기하 왜곡을 거는 변환도 흔히 쓴다고 적는다 [@Goodfellow2016].

변환 하나를 쓰는 것은 「이 변환을 거쳐도 답이 같다」는 사실을 모델에 데이터로 보여 주는 일이다. 종류마다 그 사실을 적으면 다음과 같다. 마지막 칸은 이 책의 정리다.

| 종류 | 예 | 모델에게 같다고 가르치는 것 |
|---|---|---|
| 기하 | 이동·random crop, 좌우 뒤집기, 회전, 크기 바꾸기 | 물체의 위치, 방향, 크기 |
| 색 | 밝기·대비·채도·색조 바꾸기(`ColorJitter`), AlexNet의 RGB 세기 바꾸기 | 조명의 세기와 색 |
| noise(잡음)·blur | Gaussian noise 더하기, Gaussian blur | 센서 잡음, 초점 |
| 지우기 | cutout, random erasing | 물체 일부가 가려진 것 |
| 섞기 | mixup, CutMix | 정답도 함께 섞는다. 「같다」가 아니라 두 정답 사이의 비율을 가르친다 |

torchvision v2에는 무작위 Gaussian blur(`GaussianBlur`), Gaussian noise 더하기(`GaussianNoise`), 밝기·대비·채도·색조를 바꾸는 `ColorJitter`가 있다 [@Torchvision2026]. `v2.RandomErasing`은 입력에서 직사각형 영역을 무작위로 골라 그 픽셀을 지운다 [@Torchvision2026]. `v2.CutMix`·`v2.MixUp`은 이미지 둘을 쌍으로 묶어 섞으므로 이미지 하나가 아니라 batch에 거는 transform이고, batch의 이미지와 label을 함께 받는다 [@Torchvision2026].

색 변환의 예로 AlexNet은 ImageNet train set 전체의 RGB 픽셀 값(3차원)에 principal component analysis(PCA, 주성분 분석)를 해서 세 주성분을 구하고, 학습 이미지마다 그 주성분의 무작위 배수를 더해 RGB channel의 세기를 바꿨다 [@Krizhevsky2012]. 저자들은 이 변환이 물체의 정체는 조명의 세기와 색이 바뀌어도 같다는 자연 이미지의 성질을 근사한다고 설명하고 [@Krizhevsky2012], 이것으로 ImageNet top-1 error가 1% 넘게 줄었다고 보고했다 [@Krizhevsky2012].

### 4.2 직접 구현: 자르기·뒤집기·회전

random crop은 이미지의 무작위 위치에서 정해진 크기를 잘라 낸다 [@Torchvision2026b]. 여기서는 가장자리를 채운 뒤 원래 크기로 자른다. 그러면 자르는 위치가 무작위인 만큼 이미지를 무작위로 옮긴 것과 같다. `F.pad`의 padding(패딩) 크기는 마지막 축부터 적어 마지막 두 축은 (left, right, top, bottom)이고, mode 기본값은 `'constant'`, 채움 값 기본값은 0이다 [@PyTorch2026p]. 좌우 뒤집기는 너비 축을 뒤집는 `torch.flip`이고, 이 함수는 view(뷰)를 돌려주는 NumPy의 `np.flip`과 달리 입력 데이터를 복사한다 [@PyTorch2026s].

회전은 픽셀이 격자에 맞지 않게 움직이므로 interpolation이 필요하다. `F.affine_grid`는 affine transformation(아핀 변환)을 나타내는 matrix(행렬)의 batch `theta`(2차원이면 `(B, 2, 3)`)로 sampling(샘플링) grid를 만들고 출력 shape는 `(B, H, W, 2)`다 [@PyTorch2026p]. `theta` 하나의 앞 두 열은 좌표 $(x, y)$에 곱하는 2×2 matrix이고 마지막 열은 더하는 이동이라, 아래 코드처럼 마지막 열이 0이면 이동 없이 가운데를 축으로 돌린다. 여기서 sampling은 격자 점마다 값을 읽는 일로, [2.3장](../part02-math-and-tools/02-03-probability-statistics.md)에서 본 probability distribution(확률 분포)에서 값을 뽑는 sampling과 다른 뜻이다. grid는 입력 크기로 normalize한 sampling 위치라 값이 대개 [−1, 1]이고, $x = -1, y = -1$이 입력의 왼쪽 위, $x = 1, y = 1$이 오른쪽 아래다 [@PyTorch2026p]. `F.grid_sample`은 입력 `(B, C, H_in, W_in)`에서 그 위치의 값을 읽어 `(B, C, H_out, W_out)`을 내고, mode는 `'bilinear'`(기본값)·`'nearest'`·`'bicubic'`이다 [@PyTorch2026p]. grid가 [−1, 1] 밖이면 `padding_mode`대로 처리하고, 기본값 `'zeros'`는 0을 쓴다 [@PyTorch2026p]. `affine_grid`가 만든 grid는 같은 `align_corners` 설정으로 `grid_sample`에 넘겨야 하고 [@PyTorch2026p], `affine_grid`의 기본값은 1.2.0까지 `True`였다가 `interpolate()`의 기본값과 맞추려고 `False`로 바뀌었다 [@PyTorch2026s].

```python
import math
import torch
import torch.nn.functional as F

def rotate(x, deg):                                      # 이미지 가운데를 축으로 회전, 빈 곳은 0
    t = math.radians(deg)
    theta = torch.tensor([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0]])
    grid = F.affine_grid(theta.expand(len(x), 2, 3), list(x.shape), align_corners=False)   # (B, H, W, 2)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

g = torch.Generator().manual_seed(0)
x = torch.rand(4, 1, 28, 28, generator=g)                # (B, C, H, W)
print((rotate(x, 180) - x.flip(-2, -1)).abs().max().item())   # 180도 = 높이·너비 축 뒤집기
for k in (1, 3):
    print(k, (rotate(x, 90) - torch.rot90(x, k, (-2, -1))).abs().max().item())
r = rotate(x, 15)
print(tuple(r.shape), round((r == 0).float().mean().item(), 4))   # 모서리에 생긴 0의 비율
crop = F.pad(x, (2, 2, 2, 2))[..., 1:29, 3:31]           # 0을 2픽셀씩 덧댄 뒤 offset (1, 3)에서 28×28
print(torch.equal(crop[..., 1:, :-1], x[..., :-1, 1:]))  # 아래로 1, 왼쪽으로 1 옮긴 것과 같다
```

```text
2.2649765014648438e-06
1 2.2649765014648438e-06
3 0.9612065553665161
(4, 1, 28, 28) 0.0714
True
```

180도 회전은 높이와 너비 축을 함께 뒤집은 것과 최대 $2.3 \times 10^{-6}$만큼 달랐다. 회전하지 않는 항등 `theta`로 돌려도 원본과 같은 크기만큼 달랐으므로, 이 차이는 각도 계산이 아니라 `affine_grid`·`grid_sample`이 sampling 위치를 float32로 계산하며 생긴 반올림이다. 정사각형 이미지를 90도의 배수로 돌리면 픽셀 중심이 다시 픽셀 중심에 놓이기 때문에 interpolation이 섞이지 않는다. normalize한 픽셀 중심이 0을 중심으로 대칭이라서, 이 성질은 `align_corners` 설정과 상관없다. `align_corners=True`로 바꿔 돌려도 180도 회전과 두 축 뒤집기의 차이는 최대 $1.9 \times 10^{-6}$이었다. 이 `theta`로 돌린 90도는 `torch.rot90(x, 1, (-2, -1))`과 같고 `k=3`과는 달랐다. grid는 출력 위치마다 읽을 입력 위치를 정하므로 [@PyTorch2026s], `theta`는 출력 좌표를 입력 좌표로 보내는 변환이다. 3×3 이미지의 오른쪽 위 픽셀은 `rotate(x, 90)` 뒤에 왼쪽 위로 갔다. 이 `rotate`는 양의 각도에서 화면 기준 반시계 방향으로 돈다. 15도 회전에서는 네 모서리가 원래 이미지 밖에서 읽혀 픽셀의 7.14%가 0이 되었다. 마지막 줄은 offset (1, 3)에서 자른 결과가 이미지를 아래로 1, 왼쪽으로 1 옮긴 것과 같음을 확인한다. offset을 0~4에서 뽑으면 ±2픽셀 이동이다.

augmentation은 [4.6장 §3.2](../part04-deep-learning/04-06-regularization-normalization.md#32-train-set에만-건다)대로 train set에만, batch를 만들 때마다 새로 뽑아 건다. torchvision의 무작위 transform(`RandomCrop` 등)도 부를 때마다 매개변수를 새로 뽑고, 대응하는 functional(`crop` 등)은 무작위로 뽑지 않는다 [@Torchvision2026]. AlexNet은 변환한 이미지를 디스크에 저장하지 않고, graphics processing unit(GPU, 그래픽 처리 장치)이 앞 batch를 학습하는 동안 CPU에서 Python 코드로 만들었다 [@Krizhevsky2012]. 예제마다 따로 뽑는 좌우 뒤집기를 짠다.

```python
import torch

def random_hflip(x, p, g):                               # 예제마다 확률 p로 좌우 뒤집기
    m = torch.rand(len(x), generator=g) < p
    return torch.where(m[:, None, None, None], x.flip(-1), x), m

g = torch.Generator().manual_seed(0)
x = torch.arange(6.0).reshape(1, 1, 2, 3).repeat(4, 1, 1, 1)   # 같은 이미지 4장 (B, 1, 2, 3)
for epoch in range(2):                                   # 부를 때마다 새로 뽑는다
    y, m = random_hflip(x, 0.5, g)
    print(epoch, m.tolist(), y[:, 0, 0].tolist())
```

```text
0 [True, False, True, True] [[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [2.0, 1.0, 0.0]]
1 [True, False, True, False] [[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]
```

같은 이미지 넷이 epoch마다 다르게 뒤집혔다. 넷째 이미지는 첫 epoch에 뒤집혔고 둘째 epoch에는 그대로였다. 생성기 `g`에 seed를 주었으므로 다시 돌리면 같은 순서가 나온다. torchvision `v2.RandomHorizontalFlip`의 확률 기본값도 0.5다 [@Torchvision2026b]. §5의 실험은 이 함수와 같은 방식으로 예제마다 뒤집고, 이동은 위의 padding 뒤 자르기로, 180도 회전은 두 축 뒤집기로 한다.

### 4.3 이름난 모델의 augmentation

| 모델(데이터) | train augmentation | test |
|---|---|---|
| AlexNet(ImageNet) | 256×256에서 무작위 224×224 patch와 그 좌우 반전을 뽑는다 [@Krizhevsky2012]. RGB 세기 바꾸기 | 네 귀퉁이와 가운데의 224×224 다섯과 그 좌우 반전, 열 patch의 softmax(소프트맥스) 예측을 평균한다 [@Krizhevsky2012] |
| VGG(ImageNet) | 크기를 바꾼 이미지에서 stochastic gradient descent(SGD, 확률적 경사 하강법) 반복마다 이미지당 한 번 224×224를 무작위로 자르고 [@Simonyan2015], 무작위 좌우 뒤집기와 RGB 색 이동을 더한다 [@Simonyan2015] | 원본과 좌우로 뒤집은 이미지의 softmax 사후확률을 평균한다 [@Simonyan2015] |
| ResNet(ImageNet) | 짧은 변을 [256, 480]에서 무작위로 뽑아 크기를 바꾸고, 그 이미지나 좌우 반전에서 224×224를 무작위로 자른다 [@He2016]. Krizhevsky 등의 색 augmentation [@He2016] | 비교 실험에서 표준 10-crop testing [@He2016] |
| ResNet(CIFAR-10, 32×32) | 네 변에 4픽셀씩 padding한 뒤 32×32를 무작위로 자르고, 그 결과나 좌우 반전을 쓴다 [@He2016] | 원래 32×32 한 장 [@He2016] |

AlexNet 저자들은 이 augmentation이 없으면 network가 크게 overfit해서 훨씬 작은 network를 써야 했을 것이라고 쓴다 [@Krizhevsky2012]. VGG의 multi-scale 학습은 이미지마다 $S$를 [256, 512]에서 무작위로 뽑아 크기를 바꾸며, 저자들은 이를 scale jittering에 의한 augmentation으로 본다 [@Simonyan2015]. 그들의 ImageNet validation 실험에서 이 scale jittering은 짧은 변을 256이나 384로 고정한 학습보다, test를 한 크기로만 해도 뚜렷이 좋았다 [@Simonyan2015]. CIFAR-10의 ResNet 설정은 §4.2의 padding 뒤 random crop과 같은 방식이다.

test 열의 방법은 test 때도 변환을 쓰고 결과를 평균한다. Goodfellow 등은 test 때 같은 입력의 여러 변형(예: 조금씩 다른 위치에서 자른 이미지)을 모델에 보여 투표로 출력을 정할 수 있고, 이는 ensemble(앙상블)로 볼 수 있다고 쓴다 [@Goodfellow2016]. 이 장은 이것을 test-time augmentation이라 부른다. train augmentation과 달리 test 입력 하나에 대한 예측을 여러 번 계산하므로 inference 비용이 그만큼 는다.

### 4.4 지우기와 섞기

**cutout과 random erasing.** cutout은 학습 중 입력의 정사각형 영역을 무작위로 가리는 regularization(규제) 기법이다 [@DeVries2017]. 구현은 학습의 매 epoch마다 각 입력 이미지의 무작위 위치에 고정 크기의 0 mask를 거는 것이다 [@DeVries2017]. 저자들은 가리는 영역의 모양보다 크기가 더 중요한 hyperparameter(하이퍼파라미터)라서 모든 실험에 정사각형을 썼고 [@DeVries2017], patch 일부가 이미지 경계 밖으로 나가도록 허용한 것이 좋은 성능에 결정적이었다고 쓴다 [@DeVries2017]. random erasing은 이미지 안의 직사각형 영역을 무작위로 골라 그 픽셀을 무작위 값으로 지워, 여러 정도로 가려진 학습 이미지를 만든다 [@Zhong2017]. mini-batch(미니배치)의 이미지마다 확률 $p$로 적용하고 [@Zhong2017], 지울 넓이 비율과 aspect ratio, 위치를 무작위로 뽑는다 [@Zhong2017]. 저자들은 random erasing이 overfitting을 줄이고 모델을 가림에 강하게 만든다고 쓴다 [@Zhong2017]. torchvision `v2.RandomErasing`은 이 방법을 따르며 기본값은 $p = 0.5$, 넓이 비율 (0.02, 0.33), aspect ratio (0.3, 3.3), 지우는 값 0이다 [@Torchvision2026b]. 논문은 지울 넓이 비율의 상한 $s_h$를 classification(분류) 실험에서 0.4로 두어 [@Zhong2017], torchvision 기본값의 상한 0.33과 다르다.

**mixup.** 학습 데이터에서 무작위로 뽑은 두 예 $(\mathbf{x}_i, \mathbf{y}_i)$, $(\mathbf{x}_j, \mathbf{y}_j)$로 가상 예제를 만든다 [@Zhang2018].

$$\tilde{\mathbf{x}} = \lambda\mathbf{x}_i + (1 - \lambda)\mathbf{x}_j, \qquad \tilde{\mathbf{y}} = \lambda\mathbf{y}_i + (1 - \lambda)\mathbf{y}_j$$

$\mathbf{y}$는 one-hot encoding(원-핫 인코딩)한 정답이고, $\lambda \in [0, 1]$은 beta distribution(베타 분포) Beta($\alpha$, $\alpha$)에서 뽑는다 [@Zhang2018]. Beta($\alpha$, $\alpha$)는 0과 1 사이의 값을 내는 probability distribution으로, 양수 $\alpha$ 하나가 모양을 정한다 [@Zhang2018]. $\alpha = 1$이면 (0, 1)의 uniform distribution(균등 분포)과 같다 [@Yun2019]. $\alpha$가 작을수록 $\lambda$가 0이나 1 가까이에 몰린다. 10만 번 뽑아 0.05 미만이거나 0.95 초과인 비율은 $\alpha = 1$에서 0.099, $\alpha = 0.1$에서 0.755였다. 그래서 $\alpha$가 섞는 세기를 정하고, $\alpha \to 0$이면 섞지 않은 보통의 학습으로 돌아간다 [@Zhang2018]. 저자들은 mixup을 모델이 학습 예제들 사이에서 linear하게 행동하도록 유도하는 augmentation으로 본다 [@Zhang2018]. mini-batch 하나를 섞은 뒤 같은 mini-batch 안에서 쌍을 지어도 똑같이 잘 됐고 [@Zhang2018], 같은 label을 가진 입력끼리만 섞으면 이득이 나지 않았다 [@Zhang2018].

**CutMix.** 두 이미지를 픽셀 단위로 겹치는 대신 한 이미지의 직사각형 영역을 다른 이미지의 patch로 바꾼다 [@Yun2019].

$$\tilde{\mathbf{x}} = \mathbf{M} \odot \mathbf{x}_A + (\mathbf{1} - \mathbf{M}) \odot \mathbf{x}_B, \qquad \tilde{\mathbf{y}} = \lambda\mathbf{y}_A + (1 - \lambda)\mathbf{y}_B$$

$\mathbf{M}$은 어디를 지우고 다른 이미지로 채울지 나타내는 0·1 mask이고, $\odot$는 element-wise product(원소별 곱)다 [@Yun2019]. 직사각형은 원래 이미지와 같은 비율로, 너비·높이를 $W\sqrt{1 - \lambda}$, $H\sqrt{1 - \lambda}$로 두어 잘린 넓이 비율이 $1 - \lambda$가 되게 한다 [@Yun2019]. 32×32 이미지에서 $\lambda = 0.75$면 16×16을 붙이고 넓이 비율은 0.25다. CutMix도 $\lambda$를 Beta($\alpha$, $\alpha$)에서 뽑고, 저자들은 모든 실험에서 $\alpha = 1$, 곧 uniform distribution을 썼다 [@Yun2019]. Yun 등은 cutout 같은 영역 지우기가 검은 픽셀이나 random noise patch로 덮어 정보를 잃는다고 보고, CutMix는 지운 영역을 다른 학습 이미지로 채워 정보 없는 픽셀을 남기지 않는다고 설명한다 [@Yun2019]. 또 mixup으로 만든 예제가 국소적으로 모호하고 부자연스러워, 특히 물체의 위치를 찾는 localization(위치 찾기)에서 모델을 헷갈리게 한다고 쓴다 [@Yun2019].

torchvision `v2.CutMix`는 batch에 거는 transform이고, `(batch_size,)` shape의 label을 `(batch_size, num_classes)` shape으로 바꾼다 [@Torchvision2026b]. batch 안에서 이웃한 sample끼리 쌍을 지으므로 batch를 미리 섞어야 하는데, 문서는 이것이 보장된 약속이 아니라 구현 세부라고 적는다 [@Torchvision2026b]. 섞기는 label을 one-hot이 아닌 확률 vector(벡터)로 바꾸므로, loss(손실)는 [4.4장 §3.6](../part04-deep-learning/04-04-loss-functions.md#36-label-smoothing)의 label smoothing(라벨 스무딩)처럼 cross-entropy(교차 엔트로피)를 확률 target으로 계산해야 한다.

augmentation의 종류와 세기를 데이터로 찾는 방법과 synthetic data(합성 데이터)는 12.4장에서, 정답인 label 쪽의 형식과 품질은 [6.9장](06-09-labels.md)에서 본다.

## 5. 어떤 augmentation이 언제 해로운가

[4.6장 §3.1](../part04-deep-learning/04-06-regularization-normalization.md#31-label을-바꾸지-않는-변환)에서 정답 class를 바꾸는 변환은 쓰지 말아야 하고, 문자 인식의 좌우 뒤집기와 180도 회전이 그 예라는 것을 보았다. 이 절은 해로운 경우를 넷으로 나누고, 첫째와 넷째를 MNIST에서 잰다.

### 5.1 해로운 경우 넷

**정답을 바꾸는 변환.** Balestriero 등은 변환한 입력의 정답이 원래 입력의 정답과 같으면 그 변환을 label-preserving이라 부르고, 모델이 training loss를 최소로 만들 만큼 capacity(용량)가 크면 target을 그에 맞게 바꾸지 않는 한 label-preserving이 아닌 augmentation은 모델에 bias를 만든다고 보인다 [@Balestriero2022]. 여기서 bias는 layer의 bias가 아니라, 학습한 모델이 정답 함수와 달라진다는 뜻이다 [@Balestriero2022]. 숫자의 180도 회전이 그렇다. 6은 9처럼 보이지만 label은 6으로 남는다. mixup·CutMix는 입력만이 아니라 target도 함께 바꿔, 변환이 더한 불확실성을 label에 담는다 [@Balestriero2022].

**판단의 단서를 지우는 변환.** 너무 작게 자르거나 너무 크게 가리면 class를 알려 주는 부분이 사라진다. Balestriero 등이 ImageNet으로 pre-train한 공식 PyTorch 모델 여섯에 자르는 비율을 바꾼 입력을 넣어 보니, random crop은 평균으로는 이미지의 30% 미만을 남길 때 label-preserving 성질을 잃었다 [@Balestriero2022]. 어떤 class는 원본의 8%만 남겨도 맞혔고 어떤 class는 50% 부근부터 label 정보가 줄기 시작했다 [@Balestriero2022].

**평가 입력과 너무 먼 변환.** 정답을 지키더라도 너무 센 변환은 학습 데이터를 모델이 실제로 받을 입력과 먼 예제로 채운다. cutout 논문의 CIFAR-10·CIFAR-100 실험에서 가리는 크기를 키우면 accuracy가 최적점까지 오르다가 그 뒤 다시 떨어져 결국 cutout 없는 기준 모델보다 낮아졌다 [@DeVries2017]. 이 결과만으로는 가린 영역이 단서를 지워서인지 평가 입력과 멀어져서인지 가를 수 없다. 저자들이 validation으로 고른 크기는 CIFAR-10(32×32)에 16×16 [@DeVries2017], CIFAR-100에 8×8이었다 [@DeVries2017]. 같은 크기의 이미지인데도 데이터에 따라 알맞은 세기가 달랐다. 변환의 세기는 hyperparameter라서 validation set(검증 세트)으로 고른다(4.6장 §3.2).

**class마다 효과가 다르다.** Balestriero 등은 모든 class를 평균한 validation 성능으로 골라 둔 regularization hyperparameter가 일부 class에서 매우 나쁜 성능을 낼 수 있다고 보인다 [@Balestriero2022]. ImageNet으로 학습한 ResNet-50에서 학습 때 random crop을 넣는 것만으로 「barn spider」 class의 test accuracy가 68%에서 46%로 떨어졌다 [@Balestriero2022]. random crop이 남기는 이미지 비율의 하한을 100%에서 8%로 낮출수록 평균 test accuracy는 올랐지만 일부 class의 accuracy는 떨어졌다 [@Balestriero2022]. 같은 설정에서 「academic gown」 class는 62%에서 40%로 꾸준히 떨어졌다 [@Balestriero2022]. 같은 augmentation이 class에 따라 label-preserving이기도 하고 아니기도 해서, 같은 정책을 모든 class에 쓰면 augmented dataset이 label을 잘 보존하는 class 쪽으로 class imbalance(클래스 불균형)를 갖게 된다 [@Balestriero2022]. 이런 class마다 불공평한 영향은 data augmentation뿐 아니라 weight decay(가중치 감쇠)·dropout(드롭아웃)에서도 나타났다 [@Balestriero2022].

> **핵심** augmentation이 해로운지는 변환이 아니라 task와 class가 정한다. 정답을 바꾸는지, 단서를 지우는지, 평가 입력과 얼마나 먼지를 class마다 묻는다. 평균 accuracy만 보면 일부 class의 손해가 가려지므로 class별 recall을 함께 본다.

### 5.2 실험: MNIST의 이동·뒤집기·회전

§2.4와 같은 데이터·모델·학습(해상도 28)에 augmentation 넷을 비교한다. 없음, 이동(예제마다 위아래·좌우 칸 수를 {−2, …, 2}에서 따로 뽑고 빈 칸은 0), 좌우 뒤집기(예제마다 확률 0.5), 180도 회전(예제마다 확률 0.5)이다. 모두 0~1 원래 픽셀에 건 뒤 standardize하고, test에는 걸지 않는다. augmentation 난수는 모델 seed마다 따로 seed를 준 생성기에서 뽑는다.

가설은 실행 전에 적었다. 이동의 test accuracy가 없음보다 높고(H1), 좌우 뒤집기와 180도 회전은 없음보다 낮다(H2)는 것이다. 둘 다 같은 seed끼리 비교해 seed 5~9 모두에서 성립해야 한다. 이 가설은 같은 설정을 seed 0·1로 돌린 예비 실행에서 세웠고, 아래 결과는 그와 겹치지 않는 seed 5~9로 다시 돌린 것이다.

| augmentation | test accuracy | 없음과의 차(seed별 범위) | class 6 recall | class 9 recall |
|---|---|---|---|---|
| 없음 | 0.9549 ± 0.0041 (0.9503~0.9597) | | 0.944 | 0.943 |
| 이동 ±2 | 0.9679 ± 0.0060 (0.9575~0.9718) | +0.0066~+0.0180 | 0.974 | 0.949 |
| 좌우 뒤집기 | 0.9200 ± 0.0037 (0.9146~0.9238) | −0.0426~−0.0299 | 0.923 | 0.937 |
| 180도 회전 | 0.9219 ± 0.0066 (0.9152~0.9296) | −0.0390~−0.0226 | 0.862 | 0.895 |

recall은 다섯 seed의 평균이다. 실행 조건과 시간은 §2.4와 같다.

H1과 H2는 다섯 seed 모두에서 성립했다. 이동은 seed마다 0.0066~0.0180 올렸고, 좌우 뒤집기는 0.0299~0.0426, 180도 회전은 0.0226~0.0390 내렸다. 이동이 도운 까닭은 [5.1장 §7.2](../part05-architectures/05-01-cnn.md#72-옮긴-test-이미지)에서 찾을 수 있다. 이 CNN은 이동에 invariant(불변)하지 않아서 2픽셀 옮긴 test 이미지에서 accuracy가 떨어졌다. 이 실험의 test는 옮기지 않았다. MNIST 숫자는 픽셀의 질량 중심이 28×28의 가운데에 오도록 옮겨 놓았을 뿐이다 [@LeCun2024]. 그래서 획이 놓이는 자리는 숫자마다 다르다. 옮긴 사본은 2,000장에 없던 그런 위치의 변화를 학습에 보여 준 것으로 볼 수 있다.

![test의 첫 숫자 6을 원본, 2픽셀 이동, 좌우 뒤집기, 180도 회전으로 바꾼 네 이미지](../figures/06-01-digit-augment.svg)

그림: test set(테스트 세트)에서 처음 나오는 6과 그 세 변환이다. 180도 회전한 6은 9와 비슷하다. 좌우 뒤집은 6은 어느 숫자와도 닮지 않았다.

180도 회전은 class 6의 recall을 0.944에서 0.862로, 9를 0.943에서 0.895로 내렸고, 두 class 모두 다섯 seed 모두에서 없음보다 낮았다. 회전한 6이 label 6을 단 채 9처럼 보이는 예제로 들어가니, 모델은 6과 9를 가르는 단서를 배우기 어렵다. 첫째 경우(정답을 바꾸는 변환)다. 결과를 본 뒤 confusion matrix(혼동 행렬)로 세어 보니, 다섯 seed를 합해 실제 6을 9로 예측한 것이 없음에서 0개, 180도 회전에서 184개였다. 실제 9를 6으로 예측한 것은 1개와 226개였다. 180도 회전에서 가장 많이 틀린 쌍이 이 둘이었다. 회전은 6·9가 아닌 class도 내렸다. 7(0.944 → 0.894)과 3(0.956 → 0.909)은 9(0.943 → 0.895)와 비슷한 폭으로 떨어졌고, 8은 0.914에서 0.875였다. recall 하락이 두드러진 것은 6뿐이고, 9가 다른 class와 갈린 것은 6과 서로 헷갈린 수였다. test에 없는 거꾸로 선 숫자를 맞히는 데 학습이 나뉜 것으로 보인다. 0(0.989 → 0.979)과 1(0.991 → 0.986)처럼 180도 돌려도 모양이 거의 같은 숫자는 덜 떨어졌다.

좌우 뒤집기는 다른 class를 해쳤다. class 5의 recall이 0.977에서 0.772로, 3이 0.956에서 0.856으로 가장 많이 떨어졌다. 다섯 seed를 합해 실제 5를 3으로 예측한 것이 709개, 3을 5로 예측한 것이 421개로 틀린 쌍 가운데 가장 많았다(없음에서 가장 많은 쌍은 2를 3으로 본 117개). 뒤집은 숫자는 대부분 어느 숫자도 아닌 모양이다. 5와 3이 왜 서로 가장 많이 헷갈렸는지는 이 측정으로 가리지 않았다. 해치는 정도가 class마다 크게 다른 것은 넷째 경우의 모습이다. 평균만 보면 두 변환 모두 accuracy 0.03~0.04의 손해인데, class별로 보면 해치는 class가 다르다.

> **주의** 이 실험의 결론은 MNIST 숫자 2,000장, 5.1장의 작은 CNN, 15 epoch라는 조건 안의 것이다. 자연 사진의 classification에서는 좌우 뒤집기가 표준 augmentation이다(§4.3). 같은 변환이 어떤 task에는 정답을 지키고 어떤 task에는 바꾼다. 일부 class만 정답이 바뀌는 데이터에서 뒤집기가 class별로 어떻게 작용하는지는 [6.2장 §2.2](06-02-build-cnn-classifier.md#22-좌우-뒤집기는-class마다-따진다)에서 다시 잰다.

## 6. box와 mask를 함께 바꾸기

이 장은 box를 픽셀 단위 $(x_1, y_1, x_2, y_2)$로 쓴다. 원점은 왼쪽 위이고 $x$는 오른쪽, $y$는 아래로 커진다. $i$행 $j$열의 픽셀 $(i, j)$는 $[j, j+1) \times [i, i+1)$을 덮는다. 다른 box 표기는 [6.5장](06-05-detection-classic.md#12-box를-적는-세-방식)에서 본다.

### 6.1 기하 변환은 label도 바꾼다

classification의 label은 위치를 담지 않은 class 번호라서, 정답을 지키는 기하 변환이면 따로 바꿀 값이 없다(정답 자체가 바뀌는 변환은 §5.1). object detection의 bounding box와 segmentation(분할)의 mask는 이미지 안의 위치를 담으므로, 이미지를 옮기거나 뒤집으면 같은 변환을 받아야 한다. 색·noise·blur는 픽셀 값만 바꾸고 위치를 바꾸지 않으므로 box와 mask를 그대로 둔다. torchvision v2 transform은 이미지 말고도 축 정렬·회전 bounding box(`BoundingBoxes`), segmentation·object detection의 mask(`Mask`), keypoint를 받는다 [@Torchvision2026]. 문서의 object detection 예는 box를 `BoundingBoxes(format="XYXY", canvas_size=(H, W))`로 감싸고, 이미지에 쓴 같은 transform에 이미지와 box를 함께 넘긴다 [@Torchvision2026]. v2 functional도 `resize(image_tensor)`와 `resize(boxes)`를 모두 받는다 [@Torchvision2026].

변환마다 box를 바꾸는 식은 다음과 같다. 너비 $W$인 이미지의 좌우 뒤집기는 $x$를 $W - x$로 보내므로 왼쪽과 오른쪽이 바뀐다.

$$x_1' = W - x_2, \qquad x_2' = W - x_1, \qquad y_1' = y_1, \qquad y_2' = y_2$$

torchvision v2의 XYXY box 좌우 뒤집기도 새 $(x_1, x_2)$를 $(W - x_2, W - x_1)$로 둔다 [@Torchvision2026b]. resize는 $x$ 좌표에 새 너비/옛 너비를, $y$ 좌표에 새 높이/옛 높이를 곱한다 [@Torchvision2026b]. 자르기는 좌표에서 (left, top, left, top)을 빼고 새 canvas 크기 안으로 clamp한다 [@Torchvision2026b]. 자르고 남은 box가 퇴화하면(넓이 0 등) 버려야 한다. torchvision의 `v2.ClampBoundingBoxes`는 box 좌표를 이미지 크기 안으로 자르고 [@Torchvision2026], `v2.SanitizeBoundingBoxes`는 퇴화했거나 잘못된 box와 그에 딸린 label·mask를 지운다 [@Torchvision2026].

mask는 이미지처럼 픽셀 격자이므로 같은 기하 변환을 걸면 된다. 다만 interpolation은 nearest로 한다. mask의 값은 0·1이나 class 번호라서, bilinear로 섞으면 0.5 같은 값이나 이웃 class 번호의 평균이라는 없는 class가 생긴다. torchvision v2도 mask를 resize할 때 nearest 계열만 쓰고, 다른 mode를 주면 조용히 NEAREST로 바꾼다 [@Torchvision2026b].

### 6.2 확인: 변환한 box와 변환한 mask의 경계 box

box가 mask의 경계 box였다면, 변환한 뒤에도 그래야 한다. 삼각형 mask 하나를 그리고 경계 box를 구한 뒤, 둘을 각자의 식으로 변환해서 「변환한 mask의 경계 box」와 「변환한 box」를 비교한다. 경계 box의 $x_2$는 mask가 있는 마지막 열 번호에 1을 더한 값이다(픽셀 $j$가 $[j, j+1)$을 덮으므로).

```python
import torch
import torch.nn.functional as F

def box_of(m):                                           # mask (H, W) bool -> 경계 box (x1, y1, x2, y2)
    ys, xs = m.nonzero(as_tuple=True)
    return torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float()

H = W = 32
i, j = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")   # 픽셀 중심
mask = (i <= 22.5) & ((j - 9.5).abs() <= (i - 8.5) / 2)  # 꼭짓점이 위인 삼각형, (H, W) bool
box = box_of(mask)
flip = (mask.flip(-1), torch.stack([W - box[2], box[1], W - box[0], box[3]]))
crop = (mask[:14], torch.minimum(box, torch.tensor([W, 14, W, 14.0])))   # 위쪽 14줄만 남긴다
size = lambda m, s: F.interpolate(m[None, None].float(), scale_factor=s, mode="nearest")[0, 0] > 0.5
up, down = (size(mask, 2.0), box * 2), (size(mask, 0.5), box * 0.5)
print("원래", box.tolist())
for name, (m, b) in {"뒤집기": flip, "자르기": crop, "2배": up, "0.5배": down}.items():
    print(name, b.tolist(), box_of(m).tolist(), (box_of(m) - b).abs().max().item())
```

```text
원래 [2.0, 8.0, 17.0, 23.0]
뒤집기 [15.0, 8.0, 30.0, 23.0] [15.0, 8.0, 30.0, 23.0] 0.0
자르기 [2.0, 8.0, 17.0, 14.0] [7.0, 8.0, 12.0, 14.0] 5.0
2배 [4.0, 16.0, 34.0, 46.0] [4.0, 16.0, 34.0, 46.0] 0.0
0.5배 [1.0, 4.0, 8.5, 11.5] [1.0, 5.0, 9.0, 12.0] 1.0
```

각 줄은 변환한 box, 변환한 mask의 경계 box, 둘의 최대 차이다. 좌우 뒤집기와 2배 키우기는 차이가 0이다. 뒤집은 box $(32 - 17, 8, 32 - 2, 23) = (15, 8, 30, 23)$이 뒤집은 mask의 경계 box와 같다.

![삼각형 mask와 경계 box의 원본, 좌우 뒤집기, 위쪽 14줄만 남기는 자르기](../figures/06-01-box-mask.svg)

그림: 32×32 canvas의 삼각형 mask(파랑)와 box(주황)다. 자르기에서는 좌표만 잘라 낸 box(주황)와 남은 mask의 경계 box(초록 점선)가 다르다.

자르기는 다르다. 위쪽 14줄만 남기면 box는 $y_2$만 14로 잘려 $(2, 8, 17, 14)$가 된다. 그러나 남은 것은 삼각형의 좁은 꼭짓점이라 mask의 경계 box는 $(7, 8, 12, 14)$로 너비가 15가 아니라 5다. box는 자기 안에서 물체가 어떤 모양인지 모르기 때문이다. [`box_mask_transform.py`](../code/part06/06-01-image-data/README.md)가 타원과 삼각형 200개를 16×16으로 자르자, mask가 남은 156개 가운데 57개에서 box가 mask의 경계 box보다 컸고 차이는 가장 크게 12픽셀이었다. mask는 남지 않았는데 box는 넓이가 남은 경우도 1개 있었다. 위의 예에서 box 넓이는 원래의 0.40이 남았지만 물체 픽셀은 0.16만 남았다. box 넓이로 「작아진 box 버리기」를 정하면 물체가 거의 사라진 box를 남길 수 있다. mask가 있으면 자른 mask에서 box를 다시 구하는 것이 정확하다.

0.5배로 줄이면 box 좌표는 8.5 같은 반 픽셀이 되지만, nearest로 줄인 mask의 경계는 정수 픽셀에만 놓인다. 게다가 nearest는 번호가 2의 배수인 행과 열만 남기므로, 꼭짓점 줄의 유일한 픽셀(열 9)이 사라져 $y_1$이 4가 아니라 5가 되었다. 최대 차이가 1이었다. 200개 도형에서 0.5배의 최대 차이는 1.5, 뒤집기와 2배는 0이었다. 줄일 때는 box와 mask가 픽셀 단위로 어긋날 수 있다는 것을 알고 쓴다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 입력 normalization과 batch normalization(배치 정규화) | 입력 normalization은 모델 밖에서 train 통계로 고정된 값을 빼고 나눈다(§3). batch normalization은 [4.6장 §4](../part04-deep-learning/04-06-regularization-normalization.md#4-batch-normalization)에서 본 모델 안의 layer이고 학습되는 $\gamma$·$\beta$와 running 통계를 가진다 |
| preprocessing과 augmentation | preprocessing은 train·test·배포 입력에 똑같이 거는 고정된 변환이다. augmentation은 train에만, 매번 무작위로 건다 |
| resize와 crop | resize는 같은 내용을 다른 픽셀 수로 다시 sampling한다. crop은 다시 sampling하지 않고 일부 픽셀만 남긴다. 남은 픽셀의 값은 그대로다. 둘을 이어 쓰면 비율을 지키며 정해진 크기를 만든다(§2.3) |
| antialias와 bilinear | bilinear는 interpolation 방식이고, antialias는 줄이기 전에 촘촘한 변화를 걸러 내는 filter를 켜는 인자다. `F.interpolate`에서 bilinear의 antialias 기본값은 꺼져 있다 |
| 이미지의 interpolation과 mask의 interpolation | 이미지는 bilinear·area로 섞어도 되지만, 0·1이나 class 번호를 담은 mask는 nearest로만 바꾼다 |
| 내 데이터 통계와 pre-trained 통계 | 처음부터 학습하면 내 training set의 통계를 쓴다. pre-trained weight를 쓰면 그 weight가 정한 preprocessing과 값을 그대로 쓴다(§3.2) |
| train augmentation과 test-time augmentation | train augmentation은 학습 데이터를 늘린다. test-time augmentation은 test 입력 하나의 여러 변환에 대한 예측을 평균하며, inference 비용이 는다(§4.3) |

## 정리

- 이미지 파일은 decode(mode가 channel 수를 정한다) → `(C, H, W)` float → resize·자르기 → normalize를 거쳐 `(B, C, H, W)`가 된다. datasets는 이미지를 PNG 같은 파일 바이트로 두고 읽을 때 푼다. 흑백을 3 channel 모델에 넣을 때는 channel을 복제할 수 있다.
- 줄이는 방식은 입력을 바꾼다. 4분의 1로 줄일 때 antialias 없는 nearest·bilinear는 획의 위치에 따라 1픽셀 획을 지우고, 촘촘한 무늬를 없던 느린 무늬로 바꾼다(aliasing). `F.interpolate`는 기본값이 nearest이고 antialias가 꺼져 있으며, torchvision `v2.Resize`는 기본으로 antialias를 건다. 비율이 다른 이미지는 늘이기·짧은 변 맞춤 후 자르기·긴 변 맞춤 후 채우기 가운데 고른다.
- 해상도를 반으로 줄이면 convolution의 곱셈이 4분의 1이 된다. MNIST CNN은 28 → 14에서 accuracy가 0.955 → 0.946, 7에서 0.880이었다.
- normalization 값은 channel마다 training set에서만 구한다. pre-trained weight는 자기 preprocessing을 가지며, torchvision의 ResNet-50도 weight 버전마다 resize 크기가 다르다. 학습과 serving의 preprocessing이 다르면 training-serving skew가 생긴다. 해상도 7 모델에 test만 nearest로 줄여 넣자 accuracy가 0.880에서 0.454가 되었다. 같은 코드를 학습과 serving에 쓴다.
- augmentation은 변환을 거쳐도 답이 같다는 것을 데이터로 가르친다. 기하·색·noise·blur·지우기·섞기가 있고, mixup·CutMix는 label도 섞는다. 정답을 바꾸는 변환, 단서를 지우는 변환, 평가 입력과 너무 먼 변환이 해롭고, 효과는 class마다 다르다. MNIST에서 이동은 다섯 seed 모두에서 도왔고, 좌우 뒤집기와 180도 회전은 모두에서 해쳤으며, 180도 회전은 class 6의 recall을 가장 많이 내렸고 6과 9를 서로 헷갈리게 했다.
- 기하 변환은 box와 mask에도 건다. 좌우 뒤집기는 $(W - x_2, y_1, W - x_1, y_2)$, resize는 배율 곱하기, 자르기는 빼고 clamp다. mask는 nearest로 바꾼다. 자르기에서는 좌표로 자른 box가 남은 물체보다 클 수 있으니, mask가 있으면 box를 mask에서 다시 구한다.

## 확인 문제

1. 입력을 224×224에서 448×448로 키우면 `Conv2d(3, 64, 3, padding=1)` 하나의 곱셈 수와 parameter 수는 각각 어떻게 되나? 마지막에 `Flatten`과 `Linear`를 둔 모델 전체에서는 무엇이 더 달라지나?
2. 너비 100인 이미지에서 box $(10, 20, 30, 40)$을 좌우로 뒤집으면 box는 무엇이 되나?
3. 손글씨 숫자 classification에 좌우 뒤집기를 augmentation으로 쓰면 안 되는 까닭은 무엇인가? 이 장의 실험에서는 어떻게 나타났나?
4. normalization의 평균과 standard deviation을 train·validation·test를 모두 합쳐 구하면 무엇이 문제인가?
5. class 번호를 담은 segmentation map을 bilinear로 줄이면 무엇이 생기나? 한 행이 [1, 1, 1, 3, 3, 3]인 map을 너비 3으로 줄인다고 해 보자.

<details>
<summary>답</summary>

1. convolution의 곱셈은 출력 원소 수에 비례하므로 높이와 너비가 두 배면 4배다.

    $$64 \times 224^2 \times 27 = 86{,}704{,}128 \;\rightarrow\; 64 \times 448^2 \times 27 = 346{,}816{,}512$$

    parameter는 $64 \times 27 + 64 = 1{,}792$개로 그대로다. kernel 크기와 channel 수에 $H$·$W$가 없기 때문이다. 마지막에 `Flatten`과 `Linear`가 있으면 그 입력 길이도 4배가 되어 `Linear`의 parameter 수가 바뀐다. 224로 학습한 weight를 448 입력에 그대로 쓸 수 없다. §2.4의 MNIST CNN도 해상도마다 parameter 수가 20,490, 7,690, 5,130으로 달랐고, 그 차이는 모두 마지막 `Linear`에서 나왔다.
2. $x_1' = 100 - 30 = 70$, $x_2' = 100 - 10 = 90$이고 $y$는 그대로라 $(70, 20, 90, 40)$이다. 너비 20은 그대로다.
3. 좌우로 뒤집은 숫자는 대부분 어느 숫자도 아닌 모양이다. 그런 입력에 원래 label을 붙여 학습하면 정답을 바꾸는 augmentation이 된다([4.6장 §3.1](../part04-deep-learning/04-06-regularization-normalization.md#31-label을-바꾸지-않는-변환)). §5.2에서 좌우 뒤집기는 seed 5~9 모두에서 test accuracy를 0.0299~0.0426 내렸고, class 5의 recall이 0.977에서 0.772로 가장 많이 떨어졌다.
4. validation과 test의 정보가 preprocessing 값에 들어가 그 데이터가 더는 모델이 처음 보는 데이터가 아니게 된다([3.4장 §6.3](../part03-ml-basics/03-04-data-splits.md#63-전처리-누수-전체-데이터로-고른-feature)). 통계는 training set에서만 구하고 그 값을 모든 입력에 쓴다.
5. bilinear는 이웃 값을 섞으므로 class 1과 3의 경계에서 그 평균 2가 생긴다. `F.interpolate`로 실행하면 antialias 없는 bilinear는 [1, 2, 3], nearest는 [1, 1, 3]이었다. 2는 그 자리에 없는 class다. 0·1 mask도 [0, 1, 1, 1, 1, 0]을 같은 bilinear로 너비 3으로 줄이면 [0.5, 1, 0.5]처럼 0과 1 사이 값이 생긴다. mask는 nearest로 바꾼다(§6.1).

</details>

## 더 읽을거리

- [@Torchvision2026] torchvision의 「Transforming images, videos, boxes and more」. 이미지·box·mask를 함께 바꾸는 v2 transform과 dtype·값 범위의 약속, 성능 권고가 있다
- [@Balestriero2022] augmentation과 regularization이 class마다 다르게 작용한다는 것을 ImageNet 실험과 label-preserving의 이론으로 보인다
- [@Zhang2019] 흔한 downsampling이 격자가 담을 수 있는 촘촘함의 한계(§2.2)를 무시해 작은 이동에도 CNN 출력이 크게 바뀔 수 있다는 문제와, low-pass filtering이라는 교과서적 해법을 다룬다
- [@Yun2019] CutMix의 정의와 cutout·mixup과의 차이. 지운 영역을 다른 이미지로 채우는 까닭을 설명한다
