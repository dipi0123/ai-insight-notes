# 4.4 loss function: 예제 코드

[4.4장](../../../part04-deep-learning/04-04-loss-functions.md) §2.3과 §6.4의 실험 코드다. PyTorch만 쓰고, 데이터는 seed를 준 `torch.Generator`로 코드 안에서 만드는 합성 데이터다.

| 파일 | 하는 일 |
|---|---|
| `outlier_regression.py` | 학습 200개(`x ~ U(-1, 1)`, `y = 2x + 1 + 0.1·noise`) 가운데 무작위 10개(5%)의 정답에 10을 더하고, `nn.Linear(1, 1)`을 MSE·L1(MAE)·Huber(delta 1) loss로 학습한다. 비교로 outlier 없는 학습 데이터에 MSE도 돌린다. seed 0~4마다 slope `w`, 절편 `b`, outlier 없는 test 1,000개의 MSE를 출력하고 끝에 평균 ± standard deviation을 출력한다 |
| `class_imbalance.py` | positive가 2%인 10차원 binary classification(positive는 앞 3차원의 평균만 1.5)에서 10-32-1 MLP를 weight 없음·`pos_weight`(train의 negative 수 / positive 수)·oversampling(`WeightedRandomSampler`) 세 조건으로 학습한다. seed 0~4마다 test 50,000개의 threshold 0.5 precision·recall, average precision, 평균 예측 확률과, weight 없는 모델을 threshold 1/(1 + pos_weight)로 자른 precision·recall을 출력하고, 끝에 요약과 실행 전에 정한 두 판정(H1, H2)을 출력한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-04-loss-functions/outlier_regression.py
book/code/.venv/bin/python book/code/part04/04-04-loss-functions/class_imbalance.py
```

설정은 실험 전에 정해 두었다. 학습은 모두 `torch.optim.SGD`(momentum 0)다. `outlier_regression.py`는 학습 200개를 한 batch로 learning rate 0.1, 3000 step이고, 네 조건이 seed마다 같은 초기값(`torch.manual_seed(seed)`로 만든 `nn.Linear`)에서 시작한다. `class_imbalance.py`는 batch 128, learning rate 0.1, 20 epoch이고 세 조건이 seed마다 같은 데이터와 같은 초기값에서 시작한다. `DataLoader`의 섞기와 `WeightedRandomSampler`는 seed를 준 `torch.Generator`를 쓰고 `num_workers=0`이다. average precision은 [3.8장 §3.2](../../../part03-ml-basics/03-08-thresholds-curves.md#32-average-precision)의 식(점수 내림차순, 같은 점수는 한 번에)으로 계산한다. positive 예측이 하나도 없으면 precision을 「정해지지 않음」으로 출력한다. standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다).

데이터와 초기값은 seed를 준 PyTorch 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개)에서 `outlier_regression.py`는 3초, `class_imbalance.py`는 12초 안에 끝난다.
