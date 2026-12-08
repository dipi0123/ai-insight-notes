# 6.8 segmentation 평가: 예제 코드

[6.8장](../../../part06-computer-vision/06-08-segmentation-evaluation.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 지표의 직접 구현과 확인, panoptic quality의 측정, 6.7장 모델을 다시 학습해 여러 지표로 재는 코드가 있다. PyTorch만 쓰고(torchvision·pycocotools 없이), 내려받는 데이터와 사전학습한 모델이 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py` | §1·§4·§6 | 6.4장의 합성 도형 생성기. 6.7장 폴더에서 바이트 그대로 복사한 것(고치지 않는다) |
| `backbone.py` | §6 | 6.4장의 작은 backbone. 6.7장 폴더에서 바이트 그대로 복사한 것(고치지 않는다) |
| `seg_net.py` | §6 | 6.7장의 encoder-decoder. 6.7장 폴더에서 바이트 그대로 복사한 것(고치지 않는다) |
| `metrics.py` | §1~§3 | mask IoU, confusion matrix(ignore 처리 포함), class별 IoU·Dice, FCN의 네 지표, 이미지마다 집계, 경계 픽셀. 실행하면 손 계산, 정의대로 하나씩 센 느린 구현과의 비교, 두 집계의 손 계산, box IoU와 mask IoU의 비교, 모두 배경이라 답하는 예측의 지표를 출력한다 |
| `pq.py` | §4 | PQ·SQ·RQ(void 규칙 포함), matching이 유일한지의 확인, 정답에 오류를 넣은 예측. 실행하면 손 계산, 확인, 오류 네 가지의 PQ·SQ·RQ와 mIoU를 출력한다 |
| `measure.py` | §6 | 6.7장 §2.7의 (가) 조건을 같은 설정으로 학습하고 test에서 두 집계의 mIoU·Dice, FCN의 네 지표, 경계를 ignore로 둔 mIoU를 잰다. `--time-only N`은 평가 없이 N step의 시간만 잰다 |
| `make_svg.py` | §1·§2·§4 | 장의 그림 세 장(`06-08-*.svg`)을 쓴다. 값은 `metrics.py`·`pq.py`의 손 계산 함수에서 가져온다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-08-segmentation-evaluation/metrics.py
book/code/.venv/bin/python book/code/part06/06-08-segmentation-evaluation/pq.py
book/code/.venv/bin/python book/code/part06/06-08-segmentation-evaluation/measure.py --time-only 20
book/code/.venv/bin/python book/code/part06/06-08-segmentation-evaluation/measure.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-08-segmentation-evaluation/measure.py
book/code/.venv/bin/python book/code/part06/06-08-segmentation-evaluation/make_svg.py
```

## 6.7장에서 복사한 세 파일

`shapes.py`·`backbone.py`·`seg_net.py`는 [6.7장](../06-07-segmentation/README.md)의 파일을 고치지 않고 복사했다. 장끼리 import하지 않기 때문이다. 두 폴더의 파일이 같은지는 다음 명령으로 본다.

```bash
shasum -a 256 book/code/part06/06-07-segmentation/{shapes,backbone,seg_net}.py book/code/part06/06-08-segmentation-evaluation/{shapes,backbone,seg_net}.py
```

같은 파일 이름끼리 sha256이 같아야 한다(`shapes.py` `94b3623f…`, `backbone.py` `db917685…`, `seg_net.py` `c529cf3e…`). 데이터와 초기 weight의 확인 값은 6.7장 README에 있다.

## 6.7장 (가) 모델을 다시 학습한 확인

`measure.py`는 6.7장 `segment.py`의 학습 반복문을 (가) 조건 하나에 대해 같은 순서로 다시 쓴 것이다. 모델은 `seg_net.build("a", seed)`(`torch.manual_seed(seed)` 바로 뒤에 만든다), `DataLoader`는 `shuffle=True`, `drop_last=True`, `generator=torch.Generator().manual_seed(seed)`, `num_workers=0`, 학습은 픽셀마다 `F.cross_entropy`, AdamW(learning rate 0.001, weight decay 기본값 0.01), batch 32, 300 step이다. 데이터는 train 4,000장(seed 61)과 test 500장(seed 63)이다.

같은 환경이면 `measure.py`가 출력하는 「데이터 전체 누적: mIoU(물체 3)」이 6.7장 §2.7 표의 (가) 값과 같아야 한다.

| 모델 seed | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|
| mIoU(물체 3) | 0.8552 | 0.8535 | 0.7177 | 0.8513 | 0.7450 |

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 다섯 seed 모두 이 값이 그대로 나왔다. seed 5를 새 프로세스로 한 번 더 돌리면 「시간」으로 시작하는 줄을 빼고 출력이 같았다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다.

## 측정 설정

설정은 실행 전에 정해 두었다. 가설을 세운 실험이 아니라 측정이다.

- **두 집계.** 「데이터 전체 누적」은 test 500장의 모든 픽셀로 4 × 4 confusion matrix(행 정답, 열 예측)를 하나 만들고 class IoU를 낸다. 「이미지마다 집계」는 이미지마다 class IoU를 내고(그 이미지의 정답과 예측에 모두 없는 class는 0/0이라 뺀다), 그 이미지의 평균을 낸 뒤 500장에 대해 평균한다. 「물체 3」은 정사각형·원·삼각형, 「4」는 배경까지 넣은 평균이다. Dice도 같은 방식이다.
- **FCN의 네 지표.** pixel accuracy, mean accuracy, mean IU, frequency weighted IU를 데이터 전체 누적 confusion matrix에서 낸다.
- **경계 ignore.** 정답 semantic map에서 위·아래·왼쪽·오른쪽 이웃 가운데 값이 다른 픽셀이 있는 픽셀(경계 양쪽 한 줄씩, 이미지 밖은 같은 값으로 본다)을 ignore 값 255로 바꾸고, 그 픽셀을 confusion matrix에서 빼고 잰다.
- **PQ 측정(`pq.py`).** test 500장의 정답 panoptic map에 오류를 넣은 예측을 만든다. 합치기(같은 class 물체 쌍 하나를 한 segment로), 쪼개기(물체 하나를 mask 열 번호의 중앙값에서 좌우 둘로), class 바꾸기(물체 하나의 class를 다른 class로)는 이미지마다 한 번, 어느 물체인지를 seed 5~9로 고른다. 경계 1픽셀 침식은 모든 물체에서 다른 번호와 맞닿은 픽셀을 배경으로 바꾸며 난수가 없다. PQ는 이미지마다 같은 class 안에서 IoU > 0.5인 쌍을 TP로 하고, class마다 test 전체의 TP·FP·FN 수와 TP IoU 합을 모아 계산한 뒤 4 class(배경 stuff 1, 물체 things 3)로 평균한다.

## 시간

Apple M5 Pro CPU(torch thread 6개)에서 `metrics.py`는 약 1초, `pq.py`는 약 4초, `make_svg.py`는 1초 안쪽이다. `measure.py`는 데이터 생성 약 1.5초, 300 step 학습이 seed마다 약 60초(약 200 ms/step)로, seed 하나에 약 1분, 다섯 seed에 약 5분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only 20`으로 step당 시간을 재어 어림한다.
