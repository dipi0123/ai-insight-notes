# 4.9 learning curve 읽기: 예제 코드

[4.9장](../../../part04-deep-learning/04-09-learning-curves.md)의 실험 코드다. PyTorch만 쓰고, 데이터는 모두 코드 안에서 seed로 만드는 합성 데이터다. 입력은 standard normal distribution에서 뽑은 20차원 vector이고, 무작위 weight로 고정해 둔 작은 network(20-16-5, ReLU)가 낸 점수 가운데 가장 큰 class를 정답으로 둔다(class 5개, label noise 없음).

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py` | §2, §4 | 설정 여섯 개(A 함께 내려감, B 벌어짐, C dropout, D learning rate 계단, E 큰 learning rate, F linear model)를 seed 0~4로 학습하며 epoch마다 epoch 평균 train loss(학습 모드), epoch 끝 train loss(eval 모드), dev loss, dev accuracy, 틀린 예측의 NLL과 confidence(맞힌 예측·모든 예측의 confidence도)를 기록하고 요약한다. 끝 weight로는 train과 dev의 loss 차이와 그 standard error, `dev_noise.py`와 같은 reference 50,000개의 loss를 잰다 |
| `dev_noise.py` | §3.2 | 설정 A와 같은 학습을 seed 0~4로 하며 epoch마다 dev 200개, dev 2,000개, reference 50,000개의 accuracy를 재고, epoch 11~30에서 epoch 사이 변화의 standard deviation, reference와의 RMS 차이, standard error를 비교한다 |

설정은 다음과 같다. 모두 batch 크기 50, cross-entropy loss이고 dev set 5,000개는 설정마다 같다. seed는 초기값·shuffle 순서·dropout mask를 정하고 데이터는 바꾸지 않는다.

| 설정 | train 예제 | 모델 | optimizer | epoch |
|---|---|---|---|---|
| A | 16,000 | MLP 20-64-64-5 | Adam, learning rate 0.001 | 30 |
| B | 1,000 | MLP 20-256-256-5 | Adam, learning rate 0.001 | 200 |
| C | 16,000 | MLP 20-256-256-5, hidden layer마다 dropout 0.5 | Adam, learning rate 0.001 | 30 |
| D | 16,000 | MLP 20-64-64-5 | SGD, learning rate 0.05, momentum 0.9, `MultiStepLR(milestones=[20, 40], gamma=0.1)` | 60 |
| E | 16,000 | MLP 20-64-64-5 | SGD, learning rate 0.25, momentum 0.9 | 30 |
| F | 16,000 | linear model 20-5 | Adam, learning rate 0.001 | 30 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-09-learning-curves/shapes.py
book/code/.venv/bin/python book/code/part04/04-09-learning-curves/dev_noise.py
```

두 스크립트 모두 `--json 파일`을 주면 seed 0의 epoch별 기록을 그 파일에 쓴다. 장의 그림 두 개는 이 값으로 그렸다.

설정은 실험 전에 정해 두었다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 데이터와 초기값은 seed를 준 생성기에서만 나오고 `DataLoader`는 `generator`를 받으며 `num_workers=0`이므로, 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `shapes.py`는 약 1분 40초, `dev_noise.py`는 약 16초 걸린다.
