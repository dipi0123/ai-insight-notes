# 4.7 학습 안정성과 문제 진단: 예제 코드

[4.7장](../../../part04-deep-learning/04-07-training-stability.md)의 실험 코드다. PyTorch만 쓰고(`dead_units.py`는 데이터를 만들 때 NumPy도 쓴다), 데이터는 모두 코드 안에서 seed로 만드는 합성 데이터다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `deep_mlp.py` | §3.2, §4.2 | hidden layer 20개(폭 64)인 MLP에 standard normal 입력 256개를 넣고, activation function(sigmoid·tanh·ReLU)과 초기화(`nn.Linear` 기본값·Xavier normal·He normal·standard deviation 2/√n_in) 조합마다 학습 전 forward·backward 한 번으로 layer별 activation standard deviation과 weight gradient norm을 seed 0~4에서 잰다 |
| `dead_units.py` | §3.3 | 4.2장 `xor_mlp.py`와 같은 설정(데이터 seed 0, 2-`D_h`-1 MLP, SGD lr 0.5, 2000 step)에서 초기값 seed 0~4와 `D_h` ∈ {8, 16}마다 꺼진 hidden unit 수, unit별 켜진 예제 비율, train loss, gradient norm을 step 0·10·100·500·1000·2000에서 잰다 |
| `clip_outlier.py` | §5.2 | 정답 하나를 1000으로 바꾼 regression 데이터로 10-32-1 MLP를 SGD(lr 0.01, batch 32)로 3 epoch 학습하며, clipping 없음·`clip_grad_norm_(τ)`·`clip_grad_norm_(10τ)`를 seed 0~4에서 비교한다. τ는 clipping 없는 실행에서 그 예제가 들지 않은 batch들의 gradient norm 평균이다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-07-training-stability/deep_mlp.py
book/code/.venv/bin/python book/code/part04/04-07-training-stability/dead_units.py
book/code/.venv/bin/python book/code/part04/04-07-training-stability/clip_outlier.py
```

`deep_mlp.py`에 `--json 파일`을 주면 장의 두 그림에 쓴 값(조건마다 layer별 seed 평균)을 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 데이터와 초기값은 seed를 준 생성기에서만 나오고 `DataLoader`는 `generator`를 받으며 `num_workers=0`이므로, 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, NumPy 2.5.5에서 세 스크립트 모두 몇 초 안에 끝난다.
