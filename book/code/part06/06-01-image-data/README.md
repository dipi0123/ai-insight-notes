# 6.1 이미지 데이터: preprocessing과 augmentation — 예제 코드

[6.1장](../../../part06-computer-vision/06-01-image-data.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 여러 설정을 한꺼번에 재는 스크립트와 MNIST 실험이 있다. PyTorch·Pillow·datasets만 쓰고 torchvision은 쓰지 않는다. resize는 `F.interpolate`, 회전은 `F.affine_grid`·`F.grid_sample`, 뒤집기는 `torch.flip`이다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `resize_check.py` | §2 | 1픽셀 세로 획을 28 → 7로 줄일 때 방식(nearest, nearest-exact, bilinear, bilinear+antialias, area)마다 획이 남는지 열 0~27에서 재고, 1픽셀 줄무늬를 정확히 반으로 줄인 값과 촘촘해지는 줄무늬를 4분의 1로 줄인 값을 출력한다. 5.1장 CNN의 해상도별 곱셈 수와 parameter 수를 hook으로 센다. 무작위 수도 내려받기도 없다 |
| `aug_mnist.py` | §2.4, §3.3, §5.2 | MNIST 2,000장으로 5.1장의 CNN을 학습한다. augmentation 넷(없음, 이동 ±2, 좌우 뒤집기, 180도 회전)과 해상도 셋(28, 14, 7)을 모델 seed 5~9로 돌려 test accuracy, class별 recall, confusion을 내고, 전처리 불일치(standardize 없이 0~1·0~255, 학습과 다른 방식으로 줄인 test)의 accuracy를 잰다 |
| `box_mask_transform.py` | §6 | 이 파일 안에서 타원·삼각형 mask 200개를 그리고, 좌우 뒤집기·16×16 자르기·2배·0.5배를 mask와 box에 따로 걸어 「변환한 box」와 「변환한 mask의 경계 box」를 비교한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-01-image-data/resize_check.py
book/code/.venv/bin/python book/code/part06/06-01-image-data/box_mask_transform.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part06/06-01-image-data/aug_mnist.py
```

`aug_mnist.py`를 seed 하나로 먼저 돌려 보려면 `--seeds 5`를 붙인다(약 30초). `--timing`은 평가 없이 조건마다 32 step만 돌려 시간을 잰다. 세 스크립트 모두 `--json 파일`을 주면 장의 그림에 쓴 값을 쓴다.

`aug_mnist.py`의 데이터는 [4.11장](../../../part04-deep-learning/04-11-build-training-loop.md)과 같다. `ylecun/mnist`를 revision `77f3279092a1c1579b2250db8eafed0ad422088c`로 같은 `load_dataset` 호출로 읽고, train 60,000을 seed 0의 순열로 55,000·5,000으로 나눈 뒤 그 55,000의 앞 2,000장으로 학습한다. 평가는 test 10,000장이다. standardize 통계는 학습 2,000장(그 해상도)으로만 구한다. 장끼리 import하지 않으려고 4.11장 `data.py`의 읽기와 나누기 부분, 5.1장의 CNN 정의를 옮겨 왔다. 처음 실행할 때 Hugging Face Hub에서 MNIST Parquet 파일(약 18MB)을 받아 `~/.cache/huggingface`에 캐시하고, 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다.

augmentation은 0~1 원래 픽셀에 건 뒤 standardize한다. 이동은 네 변에 0을 2픽셀씩 덧댄 뒤 offset 0~4에서 28×28을 자르는 것이고, 180도 회전은 높이·너비 축을 함께 뒤집는 것이다(본문 §4.2에서 `grid_sample` 회전과 같음을 확인한다). 해상도 14·7은 `mode="bilinear", antialias=True`로 train·test를 줄인다.

설정은 실행 전에 정해 두었다. 모델 초기값은 `torch.manual_seed(seed)`, batch 순서는 seed를 준 `DataLoader`의 `generator`(`num_workers=0`), augmentation 난수는 `torch.Generator().manual_seed(1000 + seed)`에서만 나온다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, Pillow 13.0.0에서 `resize_check.py`와 `box_mask_transform.py`는 1초 안팎, `aug_mnist.py`는 캐시가 있을 때 약 2분(학습 서른 번) 걸린다. 느린 노트북에서는 몇 배 걸릴 수 있다.

MNIST는 Hugging Face의 dataset card가 라이선스를 MIT로 표시한다. 원 배포처의 이용 조건은 확인하지 못했다.
