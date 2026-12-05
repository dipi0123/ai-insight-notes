# 4.6 regularization과 normalization: 예제 코드

[4.6장](../../../part04-deep-learning/04-06-regularization-normalization.md) §2.4·§3.3·§6.4의 실험 코드다. PyTorch와 NumPy만 쓰고, 데이터는 모두 코드 안에서 seed로 만드는 합성 데이터다.

| 파일 | 하는 일 | 쓰는 곳 |
|---|---|---|
| `regularize_mlp.py` | 3.9장의 XOR 2,100점에서 점마다 확률 0.1로 label을 뒤집고 앞 100개로 2-256-256-1 MLP를 학습한다. dropout `p`(0, 0.2, 0.5)와 weight matrix에만 거는 AdamW weight decay `λ`(0.01, 0.1, 1.0)의 여섯 조건을 seed 0~4로 돌려, 끝 train loss·test loss·test accuracy·weight 제곱합과 seed 평균 test loss가 가장 낮은 epoch를 출력한다 | §2.4, §6.4 |
| `augment_rotation.py` | 원점에서의 거리가 0.65보다 작으면 class 1인 2차원 데이터 50개로 2-64-64-1 MLP를 학습한다. augmentation 없음, 회전, 크기 바꾸기(0.7~1.3배)의 세 조건을 seed 0~4로 돌려 test 2,000개의 accuracy와 loss를 출력한다 | §3.3 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-06-regularization-normalization/regularize_mlp.py
book/code/.venv/bin/python book/code/part04/04-06-regularization-normalization/augment_rotation.py
```

`regularize_mlp.py`에 `--json 파일`을 주면 그림에 쓴 값(10 epoch마다 잰 train loss와 test loss의 seed 평균)을 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. 두 스크립트 모두 데이터는 `np.random.default_rng(0)`으로 고정하고, seed마다 `torch.manual_seed(seed)`로 초기값(과 dropout mask)을, `DataLoader`의 `generator`로 shuffle 순서를 정한다(`num_workers=0`). optimizer는 `torch.optim.AdamW`다. `regularize_mlp.py`는 learning rate 0.001, batch 20, 600 epoch(3,000 step)이고 bias에는 weight decay를 걸지 않는다. 10 epoch마다 `model.eval()`과 `torch.no_grad()`로 train 100개 전체와 test 2,000개를 잰다. `augment_rotation.py`는 learning rate 0.003, weight decay 0, batch 10, 300 epoch(1,500 step)이고, augmentation은 batch마다 예제마다 `torch.Generator().manual_seed(1000 + seed)`에서 새로 뽑으며 test 데이터에는 걸지 않는다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 실행 시간은 표준 에러로 출력한다.

난수는 seed를 준 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개)에서 `regularize_mlp.py`는 40초 안팎, `augment_rotation.py`는 5초 안팎에 끝난다.
