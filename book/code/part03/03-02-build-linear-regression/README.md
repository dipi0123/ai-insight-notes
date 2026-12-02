# 3.2 직접 만들기: 예제 코드

[3.2장](../../../part03-ml-basics/03-02-build-linear-regression.md)의 linear regression과 gradient descent 코드다. NumPy만 쓴다.

| 파일 | 하는 일 |
|---|---|
| `linear_regression.py` | seed 0의 합성 데이터($y = 3x + 2$ + noise, 예제 100개)로 gradient descent(learning rate 0.1, 1000번)를 돌려 반복 0·10·100·1000의 loss와 $w$·$b$를 출력하고, closed-form 해·참값과 비교한다. feature 3개 데이터로 손 유도 gradient를 centered difference와 비교한다 |
| `lr_sweep.py` | 원래 feature, 1000배 한 feature, standardization한 feature에서 learning rate 격자를 seed 0~4로 돌려 수렴·느림·발산을 판정한다. seed마다 발산 경계 $2/\lambda_{\max}$를 계산한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part03/03-02-build-linear-regression/linear_regression.py
book/code/.venv/bin/python book/code/part03/03-02-build-linear-regression/lr_sweep.py
```

두 스크립트 모두 `--json 파일`을 주면 그림에 쓴 값(데이터와 학습한 직선, seed 0의 loss 기록)을 그 파일에 쓴다.

판정 기준은 다음과 같다. 수렴은 1000번 뒤 모든 parameter가 같은 feature로 구한 closed-form 해에서 $10^{-3}$ 이내인 것이다. 발산은 어느 반복에서든 loss가 `inf`·`nan`이거나 처음 loss의 $10^6$배를 넘은 것이고, 출력의 괄호 안 숫자가 그 반복 번호다. 둘 다 아니면 느림이고, 1000번 뒤 $w$와 $b$가 closed-form 해와 다른 정도를 함께 출력한다.

gradient descent에는 난수가 없으므로 같은 seed면 출력이 매번 같다. 두 스크립트는 Apple M5 Pro CPU에서 각각 1초 안에 끝난다.
