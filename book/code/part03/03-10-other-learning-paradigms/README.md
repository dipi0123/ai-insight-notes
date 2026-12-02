# 3.10 그 밖의 학습 방법: 예제 코드

[3.10장](../../../part03-ml-basics/03-10-other-learning-paradigms.md)의 self-training, forgetting, active learning 시연 코드다. NumPy만 쓰고, 데이터는 모두 seed로 만드는 합성 데이터다. 세 스크립트 모두 모델은 logistic regression이고([3.9장 §2](../../../part03-ml-basics/03-09-classical-ml.md#2-linear-regression에서-logistic-regression으로)), full-batch gradient descent를 learning rate 0.1로 2000번 한다.

| 파일 | 하는 일 |
|---|---|
| `self_training.py` | 2차원 두 무리에서 label 4개(class마다 2개)와 label 없는 예제 200개로 self-training을 한다. round마다 확신도가 threshold(기본 0.9) 이상인 예측 가운데 확신도가 높은 순으로 최대 20개에 pseudo-label을 붙여 더하고 다시 학습한다. 두 무리가 떨어진 설정과 겹치는 설정을 seed 0~4로 돌려 round별 test accuracy, 틀린 pseudo-label 수, 204개 모두 label로 학습한 accuracy를 출력한다 |
| `forgetting.py` | 입력 평면의 다른 영역에 있는 task A와 B를 joint(함께), A → B(차례로), A → B + replay(A 학습 데이터 20개를 섞어)로 학습해 A·B test accuracy를 seed 0~4로 비교한다. seed 0의 weight도 출력한다 |
| `active_learning.py` | pool 1000개에서 label 10개로 시작해 10개씩 100개까지 label을 더하며, 확률이 0.5에 가장 가까운 예제를 고르는 uncertainty sampling과 random sampling을 seed 0~4로 비교한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part03/03-10-other-learning-paradigms/self_training.py
book/code/.venv/bin/python book/code/part03/03-10-other-learning-paradigms/self_training.py --threshold 0.5
book/code/.venv/bin/python book/code/part03/03-10-other-learning-paradigms/forgetting.py
book/code/.venv/bin/python book/code/part03/03-10-other-learning-paradigms/active_learning.py
```

`active_learning.py`에 `--json 파일`을 주면 label 수별 평균 test accuracy(그림에 쓴 값)를 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`np.std`, ddof=0). 난수는 seed를 준 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. Apple M5 Pro CPU에서 세 스크립트는 각각 2초 안에 끝난다.
