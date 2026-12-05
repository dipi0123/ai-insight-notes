# 4.5 optimizer와 learning rate: 예제 코드

[4.5장](../../../part04-deep-learning/04-05-optimizers-learning-rate.md)의 실험 코드다. PyTorch와 NumPy만 쓰고, 데이터는 모두 코드 안에서 seed로 만드는 합성 데이터다.

| 파일 | 하는 일 | 쓰는 곳 |
|---|---|---|
| `quadratic.py` | condition number 100인 2차 함수 J(θ) = ½(θ1² + 100θ2²)에서 시작점 (−8, 1)부터 gradient descent, momentum(0.5, 0.9, 0.99), Nesterov momentum, Adam(learning rate 0.01, 0.1, 1.0)을 돌려 J가 처음 값의 10⁻⁶배 아래로 내려간 step을 출력한다. 발산하면 그 step을 출력한다. momentum을 직접 짠 것과 `torch.optim.SGD`의 궤적 차이도 출력한다 | §2.3, §3.5 |
| `noise_decay.py` | batch 크기 8의 SGD(learning rate 0.05, 1,250 step)를 learning rate 고정과 cosine으로 돌려, shuffle seed 0~4마다 끝 parameter와 최소점의 거리, 데이터 전체 MSE와 최소 MSE의 차이를 출력한다 | §5.1 |
| `compare_mlp.py` | 합성 XOR 2,000점(앞 1,000개 train, 뒤 1,000개 validation)의 2-32-32-1 MLP를 SGD, momentum 0.9, Adam, AdamW(weight decay 0.01)로 learning rate 8개(0.0003~1)에서 seed 0~4로 학습해, 끝 train loss 표와 optimizer마다 고른 learning rate의 validation loss·accuracy를 출력한다 | §6.2 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-05-optimizers-learning-rate/quadratic.py
book/code/.venv/bin/python book/code/part04/04-05-optimizers-learning-rate/noise_decay.py
book/code/.venv/bin/python book/code/part04/04-05-optimizers-learning-rate/compare_mlp.py
```

`quadratic.py`와 `compare_mlp.py`에 `--json 파일`을 주면 그림에 쓴 값(2차 함수의 처음 150 step 궤적, optimizer마다 고른 learning rate의 epoch별 train loss seed 평균)을 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. `compare_mlp.py`는 데이터를 seed 0으로 고정하고, seed마다 `torch.manual_seed(seed)`로 초기값을, `DataLoader`의 `generator`로 shuffle 순서를 정한다(`num_workers=0`). batch 32, 20 epoch(640 step)이고 scheduler는 쓰지 않는다. learning rate를 고르는 기준은 끝 train loss의 다섯 seed 평균이다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 실행 시간은 표준 에러로 출력한다.

난수는 seed를 준 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개)에서 `compare_mlp.py`는 20초 안팎, 나머지는 몇 초 안에 끝난다.
