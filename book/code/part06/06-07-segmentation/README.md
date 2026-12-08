# 6.7 image segmentation: 예제 코드

[6.7장](../../../part06-computer-vision/06-07-segmentation.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 세 출력 형식의 변환, §2.7의 encoder-decoder 실험, RoIAlign, SAM식 dynamic mask의 shape 확인이 있다. PyTorch만 쓰고(torchvision 없이), 내려받는 데이터와 사전학습한 모델이 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py` | §1·§2.7·§3.5 | 6.4장의 합성 도형 생성기를 바이트 그대로 복사한 것(고치지 않는다) |
| `backbone.py` | §2.7 | 6.4장의 작은 backbone을 바이트 그대로 복사한 것(고치지 않는다) |
| `formats.py` | §1.3 | instance 목록 ↔ semantic map ↔ panoptic map 변환. 실행하면 train 4,000장에서 변환 결과가 `shapes.py`의 map과 같은 이미지 수, 되살린 instance 목록이 원래와 같은 이미지 수, mask가 겹치는 이미지 수를 출력한다 |
| `seg_net.py` | §2.4·§2.7 | $C_0 \sim C_3$를 encoder로 쓰는 encoder-decoder와 세 조건(가)(나)(다). 실행하면 조건마다 단계별 shape와 parameter 수를 출력한다 |
| `segment.py` | §2.7 | 세 조건을 300 step 학습하고 test에서 class별 IoU·Dice·pixel accuracy와 100 step마다의 평균 loss를 잰다. `--time-only N`은 평가 없이 N step의 시간만 잰다 |
| `roi_align.py` | §3.3~§3.5 | `F.grid_sample`로 짠 RoIAlign, torchvision 소스의 식을 반복문으로 옮긴 판, 반올림 판(RoI pooling), mask를 box 크기로 붙이기. 실행하면 손 계산, 반올림 어긋남의 최대, 두 구현의 최대 차이, test mask의 $m \times m$ 왕복 IoU를 출력한다 |
| `dynamic_mask.py` | §4.3 | SAM 부록의 shape로 image embedding을 4배 키우고 output token을 MLP로 바꿔 위치마다 dot product를 한다. weight는 무작위이고 학습하지 않는다. 실행하면 shape, parameter 수, 반복문과의 차이를 출력한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-07-segmentation/formats.py
book/code/.venv/bin/python book/code/part06/06-07-segmentation/seg_net.py
book/code/.venv/bin/python book/code/part06/06-07-segmentation/roi_align.py
book/code/.venv/bin/python book/code/part06/06-07-segmentation/dynamic_mask.py
book/code/.venv/bin/python book/code/part06/06-07-segmentation/segment.py --time-only 20
book/code/.venv/bin/python book/code/part06/06-07-segmentation/segment.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-07-segmentation/segment.py
```

## 6.4장에서 복사한 두 파일

`shapes.py`와 `backbone.py`는 [6.4장](../06-04-backbone-neck-head/README.md)의 본 정의를 고치지 않고 복사했다. 장끼리 import하지 않기 때문이다. 두 폴더의 파일이 같은지는 다음 명령으로 본다.

```bash
shasum -a 256 book/code/part06/06-04-backbone-neck-head/{shapes,backbone}.py book/code/part06/06-07-segmentation/{shapes,backbone}.py
book/code/.venv/bin/python book/code/part06/06-07-segmentation/shapes.py
book/code/.venv/bin/python book/code/part06/06-07-segmentation/backbone.py
```

첫 명령은 같은 파일 이름끼리 sha256이 같아야 한다(`shapes.py` `94b3623f…`, `backbone.py` `db917685…`). 나머지 두 명령의 출력은 6.4장 README의 확인 값과 같아야 한다. 데이터 seed 61·62·63·64의 sha256이 `7a533ab2d154064a` · `e4592f7449043d74` · `c6dc7af07606330a` · `21b41803f1d03c31`, seed 0·5로 만든 초기 weight의 sha256이 `5017b9596756aae1` · `98c0566fe27c599c`다. PyTorch 버전이나 플랫폼이 다르면 값이 다를 수 있으니, 그때는 두 폴더의 파일을 같은 환경에서 함께 돌려 같은지 본다.

## 뒤 장이 복사해 쓰는 encoder-decoder

6.8장은 `seg_net.py`를 고치지 않고 복사해 쓴다. `seg_net.py`는 같은 폴더의 `backbone.py`만 import하므로 두 파일을 함께 복사한다. 같은 환경이면 `seg_net.py`의 출력에 다음 줄이 나와야 한다.

| 조건 | decoder parameter | 전체 parameter |
|---|---|---|
| (가) nearest + 1×1, skip | 107,812 | 410,676 |
| (나) transposed conv, skip | 140,068 | 442,932 |
| (다) nearest + 1×1, skip 없음 | 59,428 | 362,292 |

encoder($C_0 \sim C_3$)는 세 조건 모두 302,864개다.

## 측정 설정

설정은 실행 전에 정해 두었다. 입력은 0~1 그대로 넣고(정규화 없음), augmentation은 없다.

- **데이터.** 합성 도형 train 4,000장(데이터 seed 61)으로 학습하고 test 500장(seed 63)으로 잰다. validation(seed 62)은 고르는 것이 없어 쓰지 않는다. 정답은 `shapes.py`의 semantic map `(64, 64)` int64(0 배경, 1 정사각형, 2 원, 3 삼각형)다.
- **encoder.** 작은 backbone의 $C_0 \sim C_3$(stride 1·2·4·8)다. 모델 seed `s`에서 `torch.manual_seed(s)` 바로 뒤에 `SmallBackbone()`을 만들고 $C_4$를 지운 뒤 decoder를 만든다. 그래서 같은 seed의 세 조건은 encoder 초기값이 같다.
- **decoder.** 2배 upsampling을 세 번 해서 8 → 16 → 32 → 64로 돌아오고, 단계마다 출력 channel이 64·32·16이다. 단계마다 upsampling → (skip이면 같은 해상도의 $C_2$·$C_1$·$C_0$을 channel 축으로 이어 붙이기) → 3×3 convolution(padding 1, bias 없음) + BN + ReLU이고, 마지막에 1×1 convolution(16 → 4, bias 있음)이 logit을 낸다.
  - (가) nearest 2배(`F.interpolate(scale_factor=2, mode="nearest")`) + 1×1 convolution(bias 없음)으로 channel을 맞추고, skip이 있다.
  - (나) `nn.ConvTranspose2d(kernel_size=2, stride=2, bias=False)`가 해상도와 channel을 함께 바꾸고, skip이 있다.
  - (다) (가)와 같은 upsampling이고 skip이 없다.
- **학습.** 픽셀마다 `F.cross_entropy`(평균), AdamW(learning rate 0.001, weight decay 기본값 0.01), batch 32, 300 step, schedule 없음. 4,000장 = 125 × 32라 300 step은 2 epoch와 50 step이다. `DataLoader`는 `shuffle=True`, `drop_last=True`, `generator=torch.Generator().manual_seed(s)`, `num_workers=0`이다. 모델 seed는 5~9다. 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다.
- **측정.** eval mode에서 test 500장의 모든 픽셀로 4 × 4 confusion matrix(행 정답, 열 예측 = argmax)를 만든다. class IoU는 TP / (TP + FP + FN), Dice는 2TP / (2TP + FP + FN)이다. mIoU는 물체 3 class의 평균과 배경을 넣은 4 class의 평균을 함께 낸다. 덜 학습되었는지 보려고 100 step마다의 평균 loss와 첫 10 step·마지막 10 step의 평균 loss도 낸다.

## 시간

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `formats.py`는 약 2초, `seg_net.py`와 `dynamic_mask.py`는 각각 1초 안쪽, `roi_align.py`는 약 12초다. `segment.py`는 데이터 생성 약 1.5초, 300 step 학습이 조건마다 약 50~64초(약 170~210 ms/step)로 seed 하나에 약 3분, 다섯 seed에 약 15분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only 20`으로 step당 시간을 재어 어림한다.
