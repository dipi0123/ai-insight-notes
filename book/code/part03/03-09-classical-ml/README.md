# 3.9 고전 machine learning 모델: 예제 코드

[3.9장](../../../part03-ml-basics/03-09-classical-ml.md)의 decision tree, ensemble, 모델 비교 코드다. NumPy만 쓰고, 데이터는 모두 seed로 만드는 합성 데이터다.

| 파일 | 하는 일 |
|---|---|
| `tree.py` | CART decision tree. classification은 Gini impurity, regression은 squared error로 나눈다. node마다 모든 feature와 threshold(정렬한 서로 다른 값의 중점)를 전수 탐색한다. 직접 실행하면 §4.2의 점 8개 손 계산, 한 class뿐인 데이터를 나누지 않는지, 깊이 제한이 없을 때 학습 accuracy가 1.0인지를 출력한다 |
| `ensembles.py` | bagging, random forest(node마다 feature를 무작위로 골라 그중에서만 나눈다), gradient boosting(squared loss 또는 binary log-loss). 직접 실행하면 §5.5의 boosting 손 계산 두 걸음과 bootstrap sample에서 빠지는 예제의 비율을 출력한다 |
| `compare.py` | 두 반달 데이터(학습 200개, test 1000개, noise standard deviation 0.3)를 seed 0~4로 만들어 logistic regression, decision tree(깊이 1·3·무제한), bagging, random forest, gradient boosting, k-nearest neighbors의 학습 accuracy와 test accuracy·F1을 비교한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part03/03-09-classical-ml/tree.py
book/code/.venv/bin/python book/code/part03/03-09-classical-ml/ensembles.py
book/code/.venv/bin/python book/code/part03/03-09-classical-ml/compare.py
```

`compare.py`에 `--json 파일`을 주면 seed 0에서 격자 100×100의 예측(그림에 쓴 값)과 학습 예제를 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. logistic regression은 learning rate 0.5로 2000번, bagging과 random forest는 tree 100개(깊이 무제한, random forest는 node마다 feature 1개), gradient boosting은 stump(깊이 1 tree) 100개에 shrinkage 0.1, k-nearest neighbors는 $k = 15$다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`np.std`, ddof=0).

난수는 seed를 준 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. Apple M5 Pro CPU에서 `compare.py`는 1초 안에 끝난다.
