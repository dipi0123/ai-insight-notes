# 4.10 checkpoint와 model selection: 예제 코드

[4.10장](../../../part04-deep-learning/04-10-checkpoints-selection.md)의 실험 코드다. PyTorch만 쓰고, 데이터는 [4.9장](../../../part04-deep-learning/04-09-learning-curves.md)과 같은 합성 데이터다. 입력은 standard normal distribution에서 뽑은 20차원 vector이고, 무작위 weight로 고정해 둔 작은 network(20-16-5, ReLU)가 낸 점수 가운데 가장 큰 class를 정답으로 둔다(class 5개, label noise 없음). dev 5,000개와 train 1,000개는 4.9장과 같고, `earlystop.py`는 그 뒤에 test 10,000개를 더 뽑는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `resume.py` | §1.2 | 20-64-64-5 MLP(hidden layer마다 dropout 0.2)를 Adam과 `StepLR(step_size=4, gamma=0.5)`로 10 epoch 학습한다. 끊지 않은 학습을 기준으로 두고, epoch 5 뒤에 checkpoint를 떠 두었다가 같은 seed로 모든 객체를 새로 만든 뒤 일부만 되살려 epoch 6~10을 학습한다. 되살린 것마다 기준과의 parameter 최대 절대 차이, dev loss·dev accuracy, 쓴 learning rate를 seed 0~4로 출력한다 |
| `earlystop.py` | §2, §3.3, §5 | 4.9장 설정 B(train 1,000개, MLP 20-256-256-5, Adam, learning rate 0.001, batch 50)를 seed 0~4로 200 epoch 학습하며 epoch마다 dev 5,000개, 그 앞 500개, test 10,000개의 loss와 accuracy를 잰다. 그 기록을 `EarlyStopping`에 epoch 순서대로 넣어, dev 크기 × 지켜볼 지표(dev loss, dev accuracy) × patience(1, 3, 5, 10, 20)마다 멈춘 epoch, 고른 epoch, 그 epoch의 test 점수를 출력한다 |
| `check_early_stopping.py` | §3.2 | 직접 짠 `EarlyStopping`이 멈추는 epoch를 `ReduceLROnPlateau`(patience p − 1, `threshold_mode='abs'`)가 처음 learning rate를 줄이는 epoch와 무작위 수열 2,000개에서 비교한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-10-checkpoints-selection/resume.py
book/code/.venv/bin/python book/code/part04/04-10-checkpoints-selection/earlystop.py
book/code/.venv/bin/python book/code/part04/04-10-checkpoints-selection/check_early_stopping.py
```

`earlystop.py`에 `--json 파일`을 주면 seed 0의 epoch별 기록을 그 파일에 쓴다. 장의 그림은 이 값으로 그렸다.

early stopping은 학습 경로를 바꾸지 않고 멈출 시점만 정한다. 그래서 `earlystop.py`는 200 epoch를 한 번 학습해 기록하고, 멈추는 규칙은 그 기록 위에서 다시 돌린다. patience마다 따로 학습해도 멈춘 epoch까지의 값은 같다.

설정은 실험 전에 정해 두었다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 데이터와 초기값은 seed를 준 생성기에서만 나오고 `DataLoader`는 `generator`를 받으며 `num_workers=0`이므로, 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `resume.py`는 약 3초, `earlystop.py`는 약 14초, `check_early_stopping.py`는 약 1초 걸린다.
