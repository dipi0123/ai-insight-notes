# 4.2 neuron과 multilayer perceptron: 예제 코드

[4.2장](../../../part04-deep-learning/04-02-neurons-mlp.md) §4·§5의 XOR 학습 코드다. PyTorch와 NumPy만 쓰고, 데이터는 [3.9장 §3](../../../part03-ml-basics/03-09-classical-ml.md#3-선이-못-가르는-데이터와-feature-engineering)과 같은 합성 데이터다.

| 파일 | 하는 일 |
|---|---|
| `xor_mlp.py` | 정사각형 [-1, 1]²에서 뽑은 1,200점(앞 200개 학습, 뒤 1,000개 test, x1·x2 < 0이면 class 1)으로 2-`D_h`-1 MLP를 학습한다. hidden 크기 `D_h` ∈ {2, 4, 8, 16, 32}(ReLU)와 hidden activation function ∈ {ReLU, tanh, sigmoid}(`D_h` = 16)마다 seed 0~4의 test accuracy, train accuracy, 끝 train loss를 출력한다. seed는 데이터와 초기값을 함께 정하므로, 마지막에는 데이터를 seed 0으로 고정하고 초기값의 seed만 0~4로 바꾼 결과(`D_h` = 8, 16)도 출력한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-02-neurons-mlp/xor_mlp.py
```

`--json 파일`을 주면 그림에 쓴 값(XOR 네 점의 hidden 값, seed 0 · `D_h` = 16 모델의 격자 81×81 예측, test 점 앞 300개)을 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. 출력 layer는 activation function 없이 logit 하나를 내고, loss는 logit에서 계산한 batch 평균 binary cross-entropy다. 초기값은 `nn.Linear`의 기본값이고 seed마다 `torch.manual_seed(seed)`로 정한다. 학습은 `torch.optim.SGD`(learning rate 0.5, momentum 0)로 학습 예제 200개 전부를 한 batch로 써서 2000 step이다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다).

데이터는 seed를 준 NumPy 생성기, 초기값은 seed를 준 PyTorch 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개)에서 15초 안에 끝난다.
