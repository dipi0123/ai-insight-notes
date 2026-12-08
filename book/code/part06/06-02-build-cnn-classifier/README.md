# 6.2 직접 만들기: CNN image classifier — 예제 코드

[6.2장](../../../part06-computer-vision/06-02-build-cnn-classifier.md)의 코드다. PyTorch만 쓰고 torchvision은 쓰지 않는다. 데이터는 `data.py`가 seed로 만들므로 내려받는 파일이 없다. 자르기는 `F.pad`와 인덱싱, 뒤집기는 `torch.flip`이다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `data.py` | §1 | 컬러 이미지 10 class(B′)를 만드는 `make(n, seed)`와, seed 6201의 6,000장을 train 5,000·validation 1,000으로, seed 6202의 2,000장을 test로 두는 `load_splits()`가 있다. train의 channel별 평균·standard deviation을 구한다. 그대로 실행하면 shape, class별 개수, 통계, 생성 시간을 출력한다 |
| `models.py` | §3 | VGG형 w=16(`vgg_small`)과 ResNet-8(`resnet_small(n=1)`)을 정의한다. 그대로 실행하면 stage별 출력 shape와 parameter 수(`numel`과 손 계산)를 출력한다 |
| `train.py` | §2·§4·§5, 실행 결과 | 조건 넷(a: VGG형·augmentation 없음, b: VGG형·자르기, c: VGG형·자르기 + 좌우 뒤집기, d: ResNet-8·자르기)을 모델 seed 5~9로 15 epoch씩 학습한다. epoch마다 validation accuracy가 가장 높은 epoch의 weight를 골라, 학습이 끝나면 test를 한 번 잰다. 조건별 요약, 가설 H1, 측정 M1~M3을 출력한다 |
| `checks.py` | §4.2 | seed 5의 첫 batch 128장을 두 모델이 200 step 안에 외우는지 보고, parameter 수를 손 계산과 비교한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-02-build-cnn-classifier/data.py
book/code/.venv/bin/python book/code/part06/06-02-build-cnn-classifier/models.py
book/code/.venv/bin/python book/code/part06/06-02-build-cnn-classifier/checks.py
book/code/.venv/bin/python book/code/part06/06-02-build-cnn-classifier/train.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-02-build-cnn-classifier/train.py
```

`train.py --seeds 5`는 seed 하나의 네 조건만 돈다. 인자 없이 돌리면 seed 5~9를 모두 돈다. `--conds bc`처럼 조건을 고를 수 있고, `--timing`은 평가 없이 조건마다 20 step만 돌려 step당 시간을 잰다. `--json 파일`을 주면 장의 그림에 쓴 값(epoch별 기록, confusion matrix, test 예측)을 그 파일에 쓴다.

설정은 실행 전에 정해 두었다. 데이터는 seed 6201·6202로 고정이고, 모델 초기값은 `torch.manual_seed(seed)`, batch 순서는 seed를 준 `DataLoader`의 `generator`(`num_workers=0`), augmentation 난수는 `torch.Generator().manual_seed(1000 + seed)`에서만 나온다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

장끼리 import하지 않는다. B′ 생성 함수와 두 모델은 이 폴더에만 있다. 같은 seed로 같은 tensor가 나오는지는 `data.py` 출력의 「같은 seed로 다시 만들면 같은가」 줄이 보인다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 시간은 다음과 같았다. `data.py`는 8,000장을 1.2~1.4초에 만든다. `train.py`의 학습 하나는 VGG형이 46~52초, ResNet-8이 76~86초이고, `--seeds 5`는 약 4분, 전체는 약 19분이다. `checks.py`는 약 40초다. 느린 노트북에서는 몇 배 걸릴 수 있다.
