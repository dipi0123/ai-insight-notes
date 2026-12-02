# 3.5 overfitting과 generalization: 예제 코드

[3.5장](../../../part03-ml-basics/03-05-overfitting-generalization.md)의 bias·variance 측정과 반복에 따른 train·test MSE 코드다. NumPy만 쓰고, 데이터는 모두 seed로 만드는 합성 데이터다.

| 파일 | 하는 일 |
|---|---|
| `bias_variance.py` | $\sin(2\pi x)$ + noise(standard deviation 0.3)에서 예제 10개짜리 학습 세트 200개(seed 0~199)를 만들고, polynomial 차수 0·1·3·9마다 bias², variance, noise와 그 합을 test 입력 1000개에서 계산한다. 같은 학습 세트들로 직접 잰 test MSE 평균도 함께 출력하고, 끝으로 차수 9를 예제 100개로 늘려 같은 방식으로 잰다 |
| `learning_curve.py` | 학습 예제 15개를 Gaussian basis function 40개와 bias로 된 linear model로 gradient descent(learning rate는 발산 경계 $2/\lambda_{\max}$의 절반) 학습하면서, 반복 1~10000을 로그 간격으로 train MSE와 test MSE(1000개)를 seed 0~4에서 기록한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part03/03-05-overfitting-generalization/bias_variance.py
book/code/.venv/bin/python book/code/part03/03-05-overfitting-generalization/learning_curve.py
```

`learning_curve.py`에 `--json 파일`을 주면 seed마다 기록한 반복 번호와 train·test MSE(그림에 쓴 값)를 그 파일에 쓴다. 이 스크립트는 train MSE가 기록한 구간마다 줄었는지 확인하고, 아니면 멈춘다.

두 스크립트 모두 난수는 seed를 준 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. Apple M5 Pro CPU에서 각각 1초 안에 끝난다.
