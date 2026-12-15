# 3.6 평가 설계의 기본

> **수준** L2 · **선수** [3.4 데이터 나누기: train·dev·test](03-04-data-splits.md) · **이 장의 질문** 무엇을 기준(정답)으로 점수를 내나? 기준 라벨을 사람이 아니라 다른 모델이 만들었다면 점수의 뜻은 어떻게 달라지나? 회귀 문제는 무엇으로 평가하나(MSE·MAE)?

## 한눈에

- 평가는 다섯 부품으로 짠다. 데이터는 무엇으로 재는지, 기준 label(라벨)은 무엇과 비교하는지, evaluation metric(평가 지표)은 어떻게 세는지, baseline(기준선)은 무엇보다 나은지, 불확실성은 얼마나 흔들리는지를 정한다. 하나라도 빠지면 점수 하나로는 뜻을 읽을 수 없다.
- 점수는 기준 label과 비교한 값이다. 사람이 붙인 label도 사람마다 다르므로, 사람끼리 얼마나 일치하는지를 Cohen's kappa(코헨 카파)로 먼저 잰다. 기준 label을 다른 모델이 만들었다면 점수는 그 모델과의 agreement(일치도)다. 참 accuracy(정확도) 0.95인 후보가 accuracy 0.9인 모델이 만든 label로는 0.863을 받았다.
- regression(회귀)은 mean squared error(MSE, 평균 제곱 오차), 그 제곱근인 root mean squared error(RMSE, 평균 제곱근 오차), mean absolute error(MAE, 평균 절대 오차)로 잰다. MSE는 큰 오차를 제곱으로 키우고 MAE는 그대로 더한다. outlier(이상치) 하나로 MSE는 0.5에서 72.5로, MAE는 0.6에서 4.2로 커졌다.
- classification(분류)의 출발은 accuracy지만, 흠집이 1%뿐이면 언제나 「정상」이라고 답해도 0.99다. 그래서 가장 흔한 class(클래스)만 답하는 모델 같은 baseline과 함께 읽는다.
- test set(테스트 세트)의 예제 1000개로 잰 accuracy 0.9의 95% 구간은 대략 ±0.019다. 같은 test set에서 잰 두 모델의 차이는 두 구간이 겹치는지로 판정하지 않고, 예제마다의 차이로 잰다. 차이가 같아도 두 모델이 다르게 답한 예제가 40개면 차이가 0보다 크다고 말할 수 있었고, 220개면 말할 수 없었다.

## 1. 평가를 이루는 다섯 부품

모델이 test set에서 「0.93」을 받았다고 하자. 이 숫자만으로는 좋은지 나쁜지 알 수 없다. 무엇과 비교해 맞았다고 셌는지, 어떤 방식으로 셌는지, 아무 학습도 하지 않은 모델은 몇 점인지, 다른 test set이면 얼마나 달라질지를 알아야 뜻이 생긴다.

Goodfellow 등의 교과서는 실무 설계 절차의 첫 단계로 목표를 정하라고 한다. 어떤 error metric을 쓸지와 그 metric의 목표값이다 [@Goodfellow2016]. metric이 이후의 모든 행동을 이끌기 때문이다 [@Goodfellow2016]. 개선할 metric을 미리 정해 두지 않으면, 시스템을 바꿨을 때 그것이 진전인지 알기 어렵다 [@Goodfellow2016]. 목표값은 학계라면 이미 발표된 benchmark(벤치마크) 결과로, 현업이라면 응용이 안전하거나 수지가 맞으려면 필요한 error rate(오류율)로 짐작한다 [@Goodfellow2016]. [1.3장 §2.1](../part01-big-picture/01-03-model-lifecycle.md#21-문제-정의-무엇을-입력받아-무엇을-내놓나)에서 문제 정의 단계에 정한 성공 기준이 바로 이 metric과 목표값이다.

evaluation metric은 모델의 출력을 기준 label과 비교해 성능을 숫자 하나로 요약하는 방법이다. 줄여서 metric이라 부른다. [1.1장 §1.2](../part01-big-picture/01-01-ai-ml-dl.md#12-machine-learning-데이터에서-배우는-방법)의 Mitchell 정의에서 성능을 재는 performance measure(성능 척도) P가 이것이다. 이 장은 metric을 포함한 다섯 부품을 차례로 본다.

| 부품 | 묻는 것 | 이 장의 절 |
|---|---|---|
| 데이터 | 무엇으로 재나. 학습과 고르기에 쓰지 않은 test set인가 | [3.4장](03-04-data-splits.md#1-셋의-역할) |
| 기준 label | 무엇과 비교하나. 누가 그 정답을 붙였나 | §3, §4 |
| metric | 어떻게 세나. 학습이 줄인 loss(손실)와 같은가 | §2, §5, §6 |
| 비교 대상 | 무엇보다 나은가 | §7 |
| 불확실성 | 다른 test set이면 얼마나 달라지나 | §8 |

```mermaid
flowchart TD
    D["데이터: test set"] --> S["점수"]
    L["기준 label: 무엇과 비교하나"] --> S
    M["metric: 어떻게 세나"] --> S
    S --> C["비교 대상: baseline보다 나은가"]
    S --> U["불확실성: 얼마나 흔들리나"]
```

그림: 점수는 데이터·기준 label·metric으로 만들어지고, baseline과 불확실성을 함께 보아야 읽힌다.

> **핵심** 점수를 보기 전에 다섯 가지를 먼저 정한다. 어떤 데이터로, 누가 붙인 기준과, 어떤 metric으로 재고, 무엇과 비교하고, 얼마나 흔들리는지 잰다.

## 2. loss와 metric은 다르다

학습이 줄이는 loss와 평가에서 읽는 metric은 같은 값이 아닐 때가 많다. 응용 전체의 효과를 재는 performance metric은 보통 모델을 학습시키는 cost function(비용 함수)과 다르다 [@Goodfellow2016].

까닭은 정말로 재고 싶은 값을 학습이 직접 줄이기 어렵다는 데 있다. 정말로 신경 쓰는 값이 classification error처럼 효율적으로 줄일 수 없는 것이면, 그 대신 대리 역할을 하면서 다루기 쉬운 surrogate loss(대리 손실)를 줄인다 [@Goodfellow2016]. 맞히면 0, 틀리면 1을 주는 0-1 loss(0-1 손실)의 expectation(기댓값)을 정확히 최소화하는 일은 linear classifier(선형 분류기)에서도 보통 입력 차원에 지수적인 계산이 들어 현실적으로 풀 수 없다 [@Goodfellow2016]. 그래서 classification은 정답 class의 negative log-likelihood(NLL, 음의 로그 가능도)를 0-1 loss의 surrogate로 흔히 쓰고, 이것으로 모델은 입력이 주어졌을 때 class의 conditional probability(조건부 확률)를 추정할 수 있다 [@Goodfellow2016]. [2.4장 §5](../part02-math-and-tools/02-04-information-theory.md#5-분류-loss로-쓰는-까닭)의 정답 class 확률의 $-\log q$, 곧 cross-entropy(교차 엔트로피)가 그것이다.

둘이 다르게 움직이는 것을 숫자로 본다. class가 둘인 classification에서 모델이 정답 class에 준 확률 $q$가 0.6에서 0.9로 올랐다고 하자. loss $-\log q$는 약 0.511에서 약 0.105로 준다. 두 경우 모두 정답 class의 확률이 0.5보다 크므로 예측한 class는 정답이고, 이 예제의 accuracy는 둘 다 1이다. loss는 확신의 정도까지 반영해 연속으로 움직이고, accuracy는 맞힘과 틀림이 바뀔 때만 움직인다.

그래서 학습을 surrogate loss로 해도 metric이 계속 좋아질 수 있다. log-likelihood(로그 가능도) surrogate로 학습하면 training set(학습 세트)의 0-1 loss가 0이 된 뒤에도 test set의 0-1 loss가 오랫동안 계속 줄어드는 경우가 많다 [@Goodfellow2016]. 학습은 보통 surrogate loss를 최소화하되, validation set(검증 세트)에서 잰 진짜 loss, 예컨대 0-1 loss를 기준으로 학습을 멈춘다 [@Goodfellow2016]. 이렇게 멈추는 early stopping(조기 종료)은 [4.10장 §3](../part04-deep-learning/04-10-checkpoints-selection.md#3-early-stopping)에서 본다.

> **핵심** loss는 학습이 gradient(기울기)를 구해 줄이는 값이고, metric은 사람이 성능을 읽는 값이다. 학습은 loss로, 판단은 metric으로 한다.

## 3. 기준 label: 사람이 붙인 정답

### 3.1 ground truth도 틀릴 수 있다

ground truth는 실제로 일어난 일, 곧 현실이다 [@Google2026]. 모델의 품질은 ground truth에 대해 평가하지만, ground truth도 언제나 완전히 참은 아니다 [@Google2026]. 실제 test set에서 ground truth 자리에 놓이는 것은 사람이 붙인 label이다. [1.3장 §2.3](../part01-big-picture/01-03-model-lifecycle.md#23-labeling-정답을-붙인다)에서 보았듯이 사람마다 「어느 정도부터 흠집인가」를 다르게 보면 label이 흔들리고, 널리 쓰는 dataset(데이터셋)의 평가용 데이터에도 틀린 label이 있다.

그래서 사람이 붙인 label을 기준으로 쓰기 전에, 사람끼리 얼마나 일치하는지를 잰다. 사람 평가자가 같은 일을 할 때 얼마나 자주 일치하는지의 측정을 inter-annotator agreement(평가자 간 일치도)라 하고, inter-rater agreement라고도 부른다 [@Google2026]. 사람이 붙인 데이터는 평가자들이 연구 목적이 정하는 정도까지 일치할 때 믿을 수 있다 [@Artstein2008]. 평가자가 일치하지 않으면 그중 누군가 틀렸거나 labeling(라벨링) 기준이 데이터에 맞지 않는 것이다 [@Artstein2008].

### 3.2 일치 비율과 우연

가장 단순한 측정은 observed agreement(관찰 일치도)다. 두 평가자가 같은 class를 준 항목 수를 전체 항목 수로 나눈다 [@Artstein2008]. 문제는 우연이다. 한 class가 95%를 차지하면 두 평가자가 서로 보지 않고 각자 class 비율대로 답해도 $0.95 \times 0.95 + 0.05 \times 0.05 = 0.905$, 곧 90.5%가 우연히 일치한다 [@Artstein2008]. 이런 데이터에서 observed agreement 90%는 우연보다 나쁘다 [@Artstein2008]. 그래서 observed agreement에서 우연 일치를 빼고 보아야 연구 사이에 비교할 수 있다 [@Artstein2008].

우연 일치를 뺀 값은 다음 꼴이다 [@Artstein2008].

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

$p_o$는 observed agreement, $p_e$는 우연히 일치할 것으로 기대하는 비율이다. Artstein과 Poesio는 같은 값을 $A_o$, $A_e$로 적는다. 분자는 우연을 넘어선 일치이고, 분모는 우연을 넘어 일치할 수 있는 최대치다. Cohen's kappa는 평가자마다 class를 주는 비율이 다르다고 보고, 각 평가자가 class $k$를 실제로 준 비율을 곱해 모든 class에 대해 더한 값을 $p_e$로 쓴다 [@Artstein2008].

$$p_e = \sum_{k} p_A(k)\, p_B(k)$$

$p_A(k)$와 $p_B(k)$는 평가자 A와 B가 항목 가운데 class $k$를 준 비율이다. $\kappa$는 1이면 완전히 일치하고, 0이면 우연 수준의 일치다 [@Artstein2008]. 일치가 완전하지 않으면 $\kappa$는 observed agreement보다 엄격히 낮다 [@Artstein2008].

### 3.3 손 계산: 두 검사원

두 검사원이 제품 사진 100장에 「흠집」과 「정상」을 붙였다.

| | B 흠집 | B 정상 | 합 |
|---|---|---|---|
| A 흠집 | 10 | 6 | 16 |
| A 정상 | 4 | 80 | 84 |
| 합 | 14 | 86 | 100 |

둘이 같은 답을 준 사진은 $10 + 80 = 90$장이니 $p_o = 0.90$이다. A는 흠집을 0.16, B는 0.14의 비율로 주었다. 우연 일치는 다음과 같다.

$$
p_e = 0.16 \times 0.14 + 0.84 \times 0.86 = 0.0224 + 0.7224 = 0.7448
$$

그러므로 $\kappa$는 다음과 같다.

$$
\kappa = \frac{0.90 - 0.7448}{1 - 0.7448} = \frac{0.1552}{0.2552} \approx 0.608
$$

90%가 일치해도 정상 사진이 대부분이라 우연히 맞을 몫이 커서, 우연을 넘은 일치는 그보다 훨씬 낮다.

같은 계산을 코드로 확인한다. 첫 줄은 scikit-learn 문서의 예다. 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. 이 장의 다른 블록도 같은 환경에서 돌렸다.

```python
import numpy as np

def cohen_kappa(a, b):
    labels = np.union1d(a, b)
    p_o = np.mean(a == b)                               # observed agreement
    p_a = np.array([np.mean(a == k) for k in labels])   # A가 class k를 준 비율
    p_b = np.array([np.mean(b == k) for k in labels])   # B가 class k를 준 비율
    p_e = np.sum(p_a * p_b)                             # 우연히 일치할 비율
    return p_o, p_e, (p_o - p_e) / (1 - p_e)

# scikit-learn 문서의 예: class 셋, 항목 6개
print("문서 예: p_o %.4f, p_e %.4f, kappa %.4f" % cohen_kappa(
    np.array([2, 0, 2, 2, 0, 1]), np.array([0, 0, 2, 2, 0, 2])))
# 두 검사원의 사진 100장. 1 = 흠집, 0 = 정상. (A, B) 쌍
pairs = [(1, 1)] * 10 + [(1, 0)] * 6 + [(0, 1)] * 4 + [(0, 0)] * 80
a, b = np.array(pairs).T
print("검사원: p_o %.4f, p_e %.4f, kappa %.4f" % cohen_kappa(a, b))
```

```text
문서 예: p_o 0.6667, p_e 0.4167, kappa 0.4286
검사원: p_o 0.9000, p_e 0.7448, kappa 0.6082
```

scikit-learn 문서는 이 예의 `cohen_kappa_score`를 0.4285714285714286으로 보인다 [@ScikitLearn2026b]. 블록의 0.4286과 같다. 검사원의 kappa 0.6082도 손 계산과 같다.

> **표준과 관례** kappa가 얼마면 충분한지는 정해진 답이 없다. Artstein과 Poesio는 그 판단이 아직 「black art」에 가깝다고 적는다 [@Artstein2008]. 의료 분야에서는 Landis와 Koch(1977)의 구간이, computational linguistics(전산 언어학)에서는 0.8을 넘으면 좋은 reliability(신뢰도)로 보고 0.67~0.8이면 잠정적인 결론만 허용하는 Krippendorff의 관례가 흔하다 [@Artstein2008]. scikit-learn 문서는 0.8을 넘으면 대체로 좋은 일치로, 0 이하를 사실상 무작위 label로 본다고 적고, 두 평가자 사이만 계산한다 [@ScikitLearn2026b]. 기준값은 분야의 관례이지 수학이 정한 값이 아니다.

kappa는 사람 평가자들의 labeling을 서로 비교하려는 것이지, classifier를 ground truth와 비교하려는 것이 아니다 [@ScikitLearn2026b]. 모델의 점수는 §5 이하의 metric으로 잰다. label을 붙이는 기준을 쓰고 검수하는 생산 과정은 [6.9장](../part06-computer-vision/06-09-labels.md#6-label-생산)에서 본다.

## 4. 기준 label을 모델이 만들었다면

### 4.1 점수는 그 모델과의 agreement다

사람 대신 다른 모델이 기준 label을 붙일 때가 있다. 사람이 아니라 모델이 예측해서 붙인 label을 pseudo-label이라 한다([1.4장 §2.4](../part01-big-picture/01-04-training-methods-map.md#24-신호를-만드는-쪽-누가-가르치나)). 큰 모델이 붙인 label로 test set을 만들고 작은 후보 모델을 그 label로 채점하면, 그 점수는 무엇을 재는가?

현실과 비교한 accuracy가 아니라 기준 모델과 얼마나 같은 답을 내는지, 곧 그 모델과의 agreement다. 차이가 어디서 생기는지 시뮬레이션으로 본다. 참값을 알아야 차이를 잴 수 있으므로 synthetic data(합성 데이터)를 쓴다.

- 예제 10,000개, label은 「흠집」(1)과 「정상」(0) 둘이다.
- 기준 모델 R은 참 label을 확률 0.9로 맞힌다. test set의 기준 label은 R의 출력이다.
- 후보 A는 R의 출력을 그대로 따라 한다. 참 accuracy는 R과 같다.
- 후보 B는 R과 상관없이 따로, 확률 0.95로 맞힌다.
- 후보 P는 언제나 맞힌다.

이 설정은 기준 label이 참 label과 얼마나 자주 다른지만 쓰고, 그 label을 누가 붙였는지는 쓰지 않는다. 그래서 R 자리에 [§3.1](#31-ground-truth도-틀릴-수-있다)에서 본 것처럼 틀린 곳이 섞인 사람의 label을 놓아도 계산은 같고, §4.2의 세 결과도 그대로 들어맞는다.

먼저 손으로 expectation을 구한다. label이 둘이면 B가 R과 같은 답을 내는 경우는 둘 다 맞히거나 둘 다 틀리는 경우다. 확률은 다음과 같다.

$$
0.9 \times 0.95 + 0.1 \times 0.05 = 0.855 + 0.005 = 0.86
$$

P는 R이 맞힌 곳에서만 R과 같으니 0.9다.

```python
import numpy as np

rng = np.random.default_rng(0)
m = 10_000
y = rng.integers(0, 2, size=m)            # 참 label. 0 = 정상, 1 = 흠집
def model(acc):                           # 확률 acc로 참 label을 맞히고, 틀리면 뒤집는다
    return np.where(rng.random(m) < acc, y, 1 - y)
R = model(0.90)                           # 기준 label을 만드는 모델
A = R.copy()                              # R의 출력을 그대로 따라 하는 후보
B = model(0.95)                           # R과 따로 틀리는 후보
P = y.copy()                              # 언제나 맞히는 후보
for name, pred in [("A", A), ("B", B), ("P", P)]:
    print(f"{name}: R 기준 {np.mean(pred == R):.4f}, 참 label 기준 {np.mean(pred == y):.4f}")
r_ok, b_ok = R == y, B == y
for r in (True, False):
    for b in (True, False):
        n = np.sum((r_ok == r) & (b_ok == b))
        print(f"R {'맞음' if r else '틀림'}, B {'맞음' if b else '틀림'}: {n}")
```

```text
A: R 기준 1.0000, 참 label 기준 0.9002
B: R 기준 0.8631, 참 label 기준 0.9543
P: R 기준 0.9002, 참 label 기준 1.0000
R 맞음, B 맞음: 8588
R 맞음, B 틀림: 414
R 틀림, B 맞음: 955
R 틀림, B 틀림: 43
```

R 기준으로는 A가 1.0으로 1등이고 B가 0.8631로 꼴찌다. 참 label 기준으로는 B가 0.9543으로 A의 0.9002보다 낫다. 순위가 뒤집혔다. B의 0.8631은 손으로 구한 expectation 0.86에 가깝다.

![기준 모델 R의 label로 후보 B를 채점할 때 네 경우](../figures/03-06-reference-overlap.svg)

그림: 블록의 B를 R의 출력과 참 label로 각각 채점했다. 붉은 줄은 B가 맞혔는데 R 기준으로 틀림이 되는 경우, 노란 줄은 둘 다 틀렸는데 R 기준으로 맞음이 되는 경우다.

### 4.2 세 가지 결과

네 경우를 나눠 보면 점수가 어디서 어긋나는지 보인다.

1. **기준이 틀린 곳에서 맞힌 모델이 깎인다.** R이 틀리고 B가 맞힌 955개는 R 기준으로 모두 틀림이 된다. R과 따로 틀리는 후보라면, 기준보다 나은 모델일수록 이렇게 깎이는 예제가 많다.
2. **같이 틀린 곳은 보이지 않는다.** R과 B가 둘 다 틀린 43개는 label이 둘이라 둘이 같은 답을 냈고, R 기준으로 맞음이 된다. 기준 모델과 같은 실수를 하는 후보는 그 실수로 벌을 받지 않는다. A가 1.0을 받은 까닭이다.
3. **현실을 맞혀서 얻는 점수의 상한이 기준의 질에 묶인다.** 언제나 맞히는 P도 R 기준으로는 R의 accuracy인 0.9002를 받는다. R이 틀린 예제에서 P는 언제나 R과 다른 답을 내기 때문이다. 그보다 높은 점수는 A처럼 R의 실수를 따라 해야 나온다.

B는 R과 상관없이 틀리게 만든 극단이고, A는 R을 그대로 따라 하는 반대쪽 극단이다. R의 label로 학습한 후보는 R의 실수를 얼마간 따라 할 수 있어, 두 극단 사이 어딘가에 놓인다. 어느 쪽이든 R 기준 점수는 참 accuracy가 아니다.

> **핵심** 모델이 만든 기준 label로 잰 점수는 그 모델과의 agreement다. 높은 점수는 「기준 모델과 비슷하다」를 뜻하지, 「현실에서 맞힌다」를 뜻하지 않는다.

language model(언어 모델)의 답을 다른 language model이 채점하는 평가는 [7.4장 §6.3](../part07-language-models/07-04-language-model-evaluation.md#63-llm-as-a-judge)에서, 큰 모델의 label로 작은 모델을 학습하는 일과 그 label과의 일치도가 뜻하는 것은 9.6장에서 본다.

## 5. regression의 metric: MSE·RMSE·MAE

### 5.1 세 가지 정의

regression은 출력이 실수라 맞힘과 틀림으로 세지 않고, 오차 $y^{(i)} - \hat{y}^{(i)}$의 크기를 잰다. $y^{(i)}$는 $i$번째 예제의 정답, $\hat{y}^{(i)}$는 예측, $m$은 예제 수다. [3.1장 §2.3](03-01-model-loss-optimization.md#23-출력에-따라-다른-loss-regression과-classification)에서 loss로 쓴 MSE는 metric으로도 쓴다. MSE는 squared error loss의 expectation에 해당하는 metric이다 [@ScikitLearn2026b].

$$\mathrm{MSE} = \frac{1}{m}\sum_{i=1}^{m} \big(y^{(i)} - \hat{y}^{(i)}\big)^2$$

MSE의 제곱근인 RMSE는 target 변수와 같은 단위로 재는 흔한 metric이다 [@ScikitLearn2026b]. 정답이 kg이면 MSE의 단위는 kg²이고 RMSE는 kg이다. MAE는 absolute error loss의 expectation에 해당하는 metric이다 [@ScikitLearn2026b].

$$\mathrm{MAE} = \frac{1}{m}\sum_{i=1}^{m} \big|y^{(i)} - \hat{y}^{(i)}\big|$$

손으로 계산해 본다. 정답이 $[3, 1, 2, 7, 4]$이고 예측이 $[2.5, 1.5, 2, 8, 3]$이면 오차는 $[0.5, -0.5, 0, -1, 1]$이다. 제곱은 $[0.25, 0.25, 0, 1, 1]$이라 MSE는 $2.5 / 5 = 0.5$, RMSE는 $\sqrt{0.5} \approx 0.707$이다. 절댓값은 $[0.5, 0.5, 0, 1, 1]$이라 MAE는 $3 / 5 = 0.6$이다.

### 5.2 outlier 하나

정답 7을 27로 바꿔 outlier를 하나 넣는다. outlier는 다른 값들에서 크게 벗어난 값이다. 같은 예측으로 세 metric을 다시 재고, 모든 입력에 같은 값 $c$ 하나만 예측한다면 어떤 $c$가 각 metric을 가장 작게 하는지도 찾는다.

```python
import numpy as np

def metrics(y, p):
    e = y - p
    return np.mean(e ** 2), np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e))

y = np.array([3.0, 1.0, 2.0, 7.0, 4.0])   # 정답
p = np.array([2.5, 1.5, 2.0, 8.0, 3.0])   # 예측
print("outlier 없음: MSE %.3f, RMSE %.3f, MAE %.3f" % metrics(y, p))
y_out = y.copy()
y_out[3] = 27.0                           # 정답 하나가 outlier
print("outlier 있음: MSE %.3f, RMSE %.3f, MAE %.3f" % metrics(y_out, p))
# 모든 입력에 같은 값 c를 예측한다면 어떤 c가 가장 좋은가
c = np.linspace(-5, 30, 3501)             # 0.01 간격
mse = ((y_out[:, None] - c) ** 2).mean(axis=0)
mae = np.abs(y_out[:, None] - c).mean(axis=0)
print(f"MSE가 가장 작은 c {c[mse.argmin()]:.2f}, 평균 {y_out.mean():.2f}")
print(f"MAE가 가장 작은 c {c[mae.argmin()]:.2f}, 중앙값 {np.median(y_out):.2f}")
```

```text
outlier 없음: MSE 0.500, RMSE 0.707, MAE 0.600
outlier 있음: MSE 72.500, RMSE 8.515, MAE 4.200
MSE가 가장 작은 c 7.40, 평균 7.40
MAE가 가장 작은 c 3.00, 중앙값 3.00
```

오차 19 하나가 MSE에는 $19^2 = 361$로 들어가 MSE가 0.5에서 72.5로 145배가 됐다. MAE에는 19로 들어가 0.6에서 4.2로 7배가 됐다. RMSE 8.515는 MSE를 정답과 같은 단위로 되돌린 값이지만, 그 크기는 여전히 오차 하나가 거의 다 정한다.

### 5.3 두 metric은 서로 다른 값을 좋아한다

블록 끝의 두 줄이 두 metric의 차이를 보여 준다. MSE를 가장 작게 하는 상수는 평균 7.40이고, MAE를 가장 작게 하는 상수는 median(중앙값) 3.00이다. median은 값을 크기순으로 늘어놓았을 때 가운데 값이다. $[1, 2, 3, 4, 27]$의 가운데는 3이다. 평균은 outlier 27에 끌려가지만 median은 그대로다.

이것은 우연이 아니다. squared loss의 expectation을 최소로 하는 예측은 입력이 주어졌을 때 정답의 조건부 평균이고, absolute loss의 expectation을 최소로 하는 예측은 조건부 median이다 [@Bishop2006]. 위 블록은 입력이 없는 경우, 곧 상수 하나로 예측하는 경우다. 그래서 metric을 고르는 것은 모델이 맞히기를 바라는 값을 고르는 것이기도 하다. 큰 오차 하나가 특히 비싸면 MSE나 RMSE가, 드문 outlier에 점수가 휘둘리지 않기를 바라면 MAE가 맞는다. [3.1장 §6](03-01-model-loss-optimization.md#6-심화-두-loss는-어디서-왔나)에서 MSE를 정답이 normal distribution(정규 분포)을 따라 흩어진다는 가정으로 읽은 것과 같은 원리다. loss든 metric이든 고르는 순간 오차에 대한 가정을 함께 고른다.

## 6. classification의 출발: accuracy와 그 함정

### 6.1 accuracy와 error rate

accuracy는 [2.3장 §9.2](../part02-math-and-tools/02-03-probability-statistics.md#92-calibration-09라고-하면-90-맞나)에서 맞힌 예측의 비율로 처음 정의했다. 모델이 올바른 출력을 낸 예제의 비율이다 [@Goodfellow2016]. 식으로 쓰면 다음과 같다 [@ScikitLearn2026b].

$$\mathrm{accuracy} = \frac{1}{m}\sum_{i=1}^{m} \mathbb{1}\big(\hat{y}^{(i)} = y^{(i)}\big)$$

$\mathbb{1}(\cdot)$은 괄호 안이 참이면 1, 거짓이면 0인 함수다. error rate는 모델이 틀린 출력을 낸 예제의 비율로 accuracy와 같은 정보를 주며, 0-1 loss의 expectation이라고도 부른다 [@Goodfellow2016]. accuracy가 0.93이면 error rate는 0.07이다. 시스템의 accuracy나 error rate를 재는 것이 흔하지만, 많은 응용은 그보다 더 나아간 metric이 필요하다 [@Goodfellow2016].

### 6.2 top-k accuracy

class가 많으면 하나만 맞히라는 요구가 지나칠 때가 있다. top-k accuracy는 정답 label이 예측 점수가 가장 높은 $k$개 안에 들면 맞힌 것으로 보는 accuracy의 일반화이고, accuracy는 $k = 1$인 경우다 [@ScikitLearn2026b].

[3.3장 §2.2](03-03-learning-signals.md#22-대표-dataset-imagenet)의 ImageNet 대회가 대표적인 예다. ILSVRC classification은 category 1000개, 이미지 100만 장이 넘는 규모다 [@Russakovsky2015]. 모든 이미지의 모든 물체에 label을 다는 비용이 매우 커서, 이미지마다 물체 category 하나만 label이 있다 [@Russakovsky2015]. 이것이 평가를 모호하게 만든다 [@Russakovsky2015]. 사진에 고양이와 의자가 함께 있는데 label이 「의자」 하나뿐이면, 「고양이」라고 답한 모델을 틀렸다고 하기 어렵다. 그래서 알고리즘은 이미지마다 label 5개를 낼 수 있고, 그중 하나가 정답과 같으면 맞힌 것으로 본다 [@Russakovsky2015]. error는 알고리즘이 틀린 test 이미지의 비율이다 [@Russakovsky2015]. top-5 error, top-1 error, 틀린 class가 category 계층에서 정답과 얼마나 먼지를 따지는 hierarchical error가 모두 같은 순위를 내서, ILSVRC2012부터는 top-5 error만 썼다 [@Russakovsky2015].

### 6.3 class imbalance: 언제나 「정상」이면 0.99

classification dataset에서 class마다 label 수가 크게 다른 것을 class imbalance(클래스 불균형)라 한다. Google의 용어집은 한 class의 label이 1,000,000개, 다른 class가 10개인 예를 든다 [@Google2026]. 흠집 검사에서 흠집 사진이 1%뿐이라면, 사진을 보지도 않고 언제나 「정상」이라고 답하는 프로그램의 accuracy가 $1 - 0.01 = 0.99$다. 흠집은 하나도 찾지 못했다.

Goodfellow 등은 더 극단적인 예를 든다. 백만 명에 한 명꼴인 희귀병을 검출할 때 언제나 「병 없음」이라고 답하도록 하드코딩하면 99.9999% accuracy를 얻으므로, accuracy는 이런 시스템의 성능을 나타내기에 나쁜 방법이다 [@Goodfellow2016]. 실수의 비용이 다를 때도 있다. 스팸 필터라면 정상 메일을 막는 실수가 스팸을 통과시키는 실수보다 나쁘다 [@Goodfellow2016]. 그럴 때는 error rate 대신 실수마다 비용을 단 전체 비용을 잴 수 있다 [@Goodfellow2016].

찾았다고 한 것이 얼마나 맞는지와 드문 class를 얼마나 찾았는지를 따로 세는 precision(정밀도)과 recall(재현율)은 [3.7장](03-07-precision-recall-f1.md#2-precision과-recall)에서, 점수를 class로 바꾸는 threshold(임곗값)를 바꾸며 보는 방법은 [3.8장 §2](03-08-thresholds-curves.md#2-threshold를-모두-훑기)에서 본다. test set을 나눌 때 드문 class의 비율을 지키는 법은 [3.4장 §4.2](03-04-data-splits.md#42-stratified-split-class-비율을-맞춘다)에서 보았다.

> **주의** accuracy를 보면 먼저 class 비율을 본다. 가장 흔한 class의 비율이 0.99이면 accuracy 0.99는 아무것도 배우지 않은 점수다.

## 7. baseline과 비교

### 7.1 무엇보다 나은가

§6.3의 0.99는 class 비율과 비교해야 뜻을 알 수 있었다. 이렇게 비교의 기준점으로 쓰는 모델을 baseline이라 한다. baseline은 다른 모델, 보통 더 복잡한 모델이 얼마나 잘하는지 비교하는 기준점이고, 새 모델이 쓸모 있으려면 넘어야 하는 최소 성능을 정량화하게 돕는다 [@Google2026].

scikit-learn 문서는 supervised learning(지도 학습)의 간단한 sanity check로 모델을 간단한 규칙과 비교하라고 한다 [@ScikitLearn2026b]. 그런 규칙을 구현한 dummy 모델은 무작위로 예측할 때의 metric 값을 baseline으로 얻는 데 쓸모 있다 [@ScikitLearn2026b]. classification용 `DummyClassifier`의 전략에는 학습 set에서 가장 흔한 label을 언제나 답하는 `most_frequent`, 학습 set의 class 비율대로 무작위로 답하는 `stratified`, class를 균등하게 무작위로 답하는 `uniform` 등이 있고, 모두 입력을 무시한다 [@ScikitLearn2026b].

| baseline | 하는 일 | 무엇을 알려 주나 |
|---|---|---|
| majority | 학습 데이터에서 가장 흔한 class를 언제나 답한다 | class 비율만으로 얻는 점수. class imbalance가 있으면 높다 |
| 무작위 | class 비율대로, 또는 균등하게 무작위로 답한다 | 입력을 전혀 보지 않을 때의 점수 |
| 간단한 규칙 | [1.1장 §2.1](../part01-big-picture/01-01-ai-ml-dl.md#21-규칙-기반-프로그램)처럼 사람이 짠 몇 줄의 조건문 | machine learning(머신러닝)이 규칙보다 얼마나 나은가 |
| 이전 모델 | 지금 쓰는 모델이나 발표된 결과 | 바꿀 만한 개선인가 |

scikit-learn 문서의 예는 iris dataset을 불균형한 이진 문제로 바꾼 것이다. SVC는 scikit-learn이 support vector machine(서포트 벡터 머신), 곧 class 사이의 경계를 찾는 고전 classifier를 구현한 것이다. kernel(커널)은 그 경계가 직선인지 곡선인지 같은 모양을 정하는 설정이고, 이 책은 support vector machine을 더 다루지 않는다. linear kernel의 SVC는 accuracy 0.63이고 `most_frequent`는 0.579라 dummy보다 별로 낫지 않았으며, kernel을 rbf로 바꾼 SVC는 0.94였다 [@ScikitLearn2026b]. 0.63만 보았다면 이 모델이 거의 아무것도 배우지 않았다는 것을 놓쳤을 것이다. classifier의 accuracy가 무작위에 너무 가까우면 feature(특징)가 쓸모없거나, hyperparameter(하이퍼파라미터)가 맞지 않거나, class imbalance를 겪는 등 무언가 잘못됐을 가능성이 크다 [@ScikitLearn2026b].

### 7.2 regression과 loss의 baseline

regression의 baseline은 입력을 무시하고 상수 하나를 답하는 모델이다. `DummyRegressor`는 학습 target의 평균이나 median 등 상수 하나를 언제나 답한다 [@ScikitLearn2026b]. coefficient of determination(R², 결정 계수)은 평균만 답하는 baseline과 비교하는 metric이다 [@ScikitLearn2026b].

$$R^2 = 1 - \frac{\sum_{i=1}^{m} \big(y^{(i)} - \hat{y}^{(i)}\big)^2}{\sum_{i=1}^{m} \big(y^{(i)} - \bar{y}\big)^2}$$

$\bar{y}$는 정답의 평균이다. 분모는 언제나 $\bar{y}$를 답하는 baseline의 제곱 오차 합이다. 최고값은 1.0이고, 음수일 수 있으며, 언제나 평균을 답하는 상수 모델은 0.0을 받는다 [@ScikitLearn2026b]. §5.1의 정답 $[3, 1, 2, 7, 4]$는 평균이 3.4이고 평균만 답하면 MSE가 4.24다. 모델의 MSE 0.5와 비교하면 $R^2 = 1 - 0.5 / 4.24 \approx 0.882$다. R²는 dataset마다 다른 정답의 variance(분산)에 기대므로, 서로 다른 dataset 사이에서는 의미 있게 비교하지 못할 수 있다 [@ScikitLearn2026b].

학습 중 loss에도 baseline이 있다. class가 $K$개일 때 모든 class에 $1/K$를 주는 예측의 cross-entropy는 $\log K$다([2.4장 §3](../part02-math-and-tools/02-04-information-theory.md#3-cross-entropy)). class가 10개면 $\log 10 \approx 2.303$ nat이다. 평균 loss가 이보다 크면 고르게 찍는 것보다 못한 예측이다.

> **표준과 관례** 「baseline」은 쓰는 곳마다 뜻이 조금 다르다. 이 절의 baseline은 비교의 기준점이다. Goodfellow 등의 설계 절차에서 「default baseline」은 metric과 목표를 정한 다음 빨리 세우는 첫 end-to-end 시스템이고 [@Goodfellow2016], 몇 개의 linear weight(가중치)만 잘 골라도 풀릴 문제라면 logistic regression(로지스틱 회귀) 같은 간단한 모델로 시작할 수 있다고 한다 [@Goodfellow2016]. 처음 만드는 쓸 만한 모델이라는 뜻이고, majority나 무작위 예측을 가리키지 않는다. 실험 설계에서 쓰는 baseline과 구성 요소를 하나씩 빼 보는 ablation은 12.2장에서 본다. baseline은 넘어야 할 아래쪽 기준이고, §1의 목표값은 도달해야 할 위쪽 기준이다.

## 8. 점수는 얼마나 믿을 만한가

### 8.1 점수 하나의 흔들림

test set의 점수는 test 예제마다의 값을 평균한 sample mean(표본 평균)이다([2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)). generalization error(일반화 오차)는 흔히 test set 위 error의 sample mean으로 추정하고, test set의 예제 수가 이 추정이 얼마나 정확한지를 정한다 [@Goodfellow2016]. 같은 distribution(분포)에서 test set을 새로 뽑으면 점수도 달라진다는 뜻이다.

흔들림의 크기는 sample mean이 흔들리는 정도인 standard error(표준 오차)로 잰다. 예제 $m$개의 평균이면 standard error는 $\sigma / \sqrt{m}$이었다([2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)). accuracy의 standard error는 [3.4장 §2](03-04-data-splits.md#2-고르면-점수가-부풀려진다)에서 맞히면 1, 틀리면 0인 값의 Bernoulli distribution(베르누이 분포)의 variance로 구했다. 그 계산을 accuracy $p$, 예제 $m$개로 쓰면 다음 식이 된다 [@Goodfellow2016].

$$\mathrm{SE} = \sqrt{\frac{p(1-p)}{m}}$$

평균이 근사적으로 normal distribution을 따른다는 central limit theorem(중심 극한 정리)을 쓰면, 평균을 중심으로 한 95% confidence interval(신뢰 구간)은 다음과 같다 [@Goodfellow2016].

$$\big(\hat{\mu} - 1.96\,\mathrm{SE},\ \hat{\mu} + 1.96\,\mathrm{SE}\big)$$

$\hat{\mu}$는 test set에서 잰 평균, 곧 점수다. 손으로 계산해 본다. test 예제 $m = 1000$개에서 accuracy가 $p = 0.9$이면 $\mathrm{SE} = \sqrt{0.9 \times 0.1 / 1000} \approx 0.0095$다. $1.96 \times 0.0095 \approx 0.019$이니 구간은 약 0.881~0.919, 곧 ±1.9%p다. 이 test set 하나에서 잰 점수만으로는 0.900과 0.905를 가를 수 없다.

### 8.2 공식이 없는 metric: bootstrap

accuracy는 공식으로 standard error를 구할 수 있지만, 여러 단계를 거쳐 계산하는 metric은 그런 식이 없을 때가 많다. 이때 bootstrap(부트스트랩)을 쓴다. bootstrap은 frequentist(빈도주의) 방식으로 error bar(오차 막대)를 구하는 한 방법이다 [@Bishop2006]. 데이터 $m$개에서 복원 추출로 $m$개를 뽑아 새 dataset을 만든다 [@Bishop2006]. 어떤 점은 여러 번 뽑히고 어떤 점은 빠진다 [@Bishop2006]. 이것을 여러 번 반복해, 다시 뽑은 dataset 사이에서 추정값이 얼마나 달라지는지로 추정이 통계적으로 얼마나 정확한지 평가한다 [@Bishop2006]. Bishop은 데이터 수를 $N$, 반복 횟수를 $L$로 적는다 [@Bishop2006]. 이 책은 3부의 다른 곳과 같이 예제 수를 $m$으로 쓰고, $L$은 loss에 쓰므로 반복 횟수에는 기호를 두지 않는다.

test set에 쓸 때는 test 예제를 복원 추출로 다시 뽑아 metric을 다시 계산한다. Koehn은 machine translation(기계 번역)의 번역 품질 metric인 BLEU처럼 유의성을 해석적으로 구하기 어려운 metric에 bootstrap resampling을 쓴다 [@Koehn2004]. 무한한 문장에서 test set을 새로 뽑는 대신 같은 test 문장에서 복원 추출로 뽑아도 구간 추정이 그만큼 좋다고 가정한다 [@Koehn2004]. 점수를 1000번 다시 계산해 위 25개와 아래 25개를 버리면 95% confidence interval이다 [@Koehn2004].

공식 구간과 bootstrap 구간을 나란히 잰다.

```python
import numpy as np

rng = np.random.default_rng(0)
m = 1000                                  # test 예제 수
correct = rng.random(m) < 0.9             # 예제마다 맞히면 True. 참 accuracy는 0.9
p = correct.mean()
se = np.sqrt(p * (1 - p) / m)
print(f"accuracy {p:.3f}, standard error {se:.4f}")
print(f"공식 95% 구간 {p - 1.96 * se:.3f} ~ {p + 1.96 * se:.3f}")
idx = rng.integers(0, m, size=(2000, m))  # 복원 추출한 index. 2000번
boot = correct[idx].mean(axis=1)          # 다시 뽑은 test set마다 accuracy
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"bootstrap 95% 구간 {lo:.3f} ~ {hi:.3f}, standard deviation {boot.std():.4f}")
```

```text
accuracy 0.904, standard error 0.0093
공식 95% 구간 0.886 ~ 0.922
bootstrap 95% 구간 0.885 ~ 0.921, standard deviation 0.0093
```

`np.percentile`의 2.5와 97.5는 다시 계산한 2000개 점수의 아래 2.5%와 위 2.5%를 자르는 자리다. 두 구간이 거의 같고, bootstrap 점수의 standard deviation(표준편차) 0.0093도 공식의 standard error와 같다. accuracy에서는 공식으로 충분하지만, 같은 코드가 공식이 없는 metric에도 그대로 돈다. 복원 추출로 데이터를 다시 뽑는 생각은 [3.9장 §5.2](03-09-classical-ml.md#52-bagging)의 bagging(배깅)에서 다시 쓴다.

### 8.3 두 모델의 차이

두 모델을 비교할 때 각자의 구간을 그려 겹치는지 보는 방법이 있다. machine learning 실험에서는 알고리즘 A의 error에 대한 95% 구간의 상한이 알고리즘 B의 구간 하한보다 작으면 A가 B보다 낫다고 말하는 것이 흔하다 [@Goodfellow2016]. 구간이 겹치지 않으면 차이가 있다고 말하는 방식이다. 그런데 거꾸로 구간이 겹친다고 해서 차이가 없다는 뜻은 아니다. 특히 두 모델을 같은 test set에서 쟀다면 더 정확하게 잴 수 있다.

같은 test set에서 잰 두 점수는 따로 흔들리지 않는다. 쉬운 예제가 많이 뽑힌 test set에서는 두 모델이 함께 높고, 어려운 예제가 많으면 함께 낮다. 두 모델이 둘 다 맞히거나 둘 다 틀린 예제는 점수 차이에 아무것도 보태지 않는다. 차이를 만드는 것은 둘이 다르게 답한 예제뿐이다.

그래서 예제마다 차이를 적는다.

$$d_i = \mathbb{1}\big(\text{B가 } i\text{번째 예제를 맞힘}\big) - \mathbb{1}\big(\text{A가 } i\text{번째 예제를 맞힘}\big)$$

$d_i$는 B만 맞히면 1, A만 맞히면 −1, 둘이 같으면 0이다. 두 accuracy의 차이는 $d_i$의 sample mean $\bar{d} = \frac{1}{m}\sum_i d_i$와 같다. 그러면 차이의 standard error도 §8.1과 같은 공식, 곧 $d_i$의 standard deviation을 $\sqrt{m}$으로 나눈 값으로 구한다. 다르게 답한 예제가 $k$개이면 $d_i^2$의 평균이 $k/m$이므로 $d_i$의 variance는 $k/m - \bar{d}^2$이다. $\bar{d}$가 작으면 standard error는 대략 $\sqrt{k} / m$이다. 다르게 답한 예제의 수가 흔들림을 정한다.

이 생각을 bootstrap에 그대로 옮긴 것이 paired bootstrap이다. Koehn은 두 machine translation 시스템을 비교할 때 같은 test set을 두 시스템으로 번역해 metric으로 잰다 [@Koehn2004]. 복원 추출로 가상 test set을 반복해 만들고, 각 set에서 두 시스템의 metric을 계산해 어느 쪽이 나은지 적는다 [@Koehn2004]. 한 시스템이 95%의 경우에 이기면 95% statistical significance(통계적 유의성)로 더 낫다고 결론짓는다 [@Koehn2004]. 핵심은 두 모델에 같은 index를 쓰는 것이다. 그래야 다시 뽑은 test set마다 두 모델이 같은 예제로 비교된다.

두 경우를 시뮬레이션한다. test 예제 1000개에서 A의 accuracy는 0.85, B는 0.87로 같게 두고, 두 모델이 다르게 답한 예제 수만 바꾼다. 첫 경우는 B만 맞힌 예제 30개, A만 맞힌 예제 10개다. 둘째 경우는 120개와 100개다.

```python
import numpy as np

def make_pair(m, both, a_only, b_only, rng):    # 두 모델의 예제별 정답 여부
    a, b = np.zeros(m, bool), np.zeros(m, bool)
    a[:both + a_only] = True                    # 앞의 both개는 둘 다 맞힌다
    b[:both] = True
    b[both + a_only:both + a_only + b_only] = True
    perm = rng.permutation(m)
    return a[perm], b[perm]

rng = np.random.default_rng(0)
for a_only, b_only in [(10, 30), (100, 120)]:   # B가 20개 더 맞힌다
    a, b = make_pair(1000, 870 - b_only, a_only, b_only, rng)
    d = b.astype(float) - a                     # (B가 맞으면 1) − (A가 맞으면 1)
    se = d.std() / np.sqrt(len(d))
    idx = rng.integers(0, len(d), size=(2000, len(d)))  # 두 모델에 같은 index
    diff = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f"다르게 답함 {a_only + b_only}개: A {a.mean():.3f}, B {b.mean():.3f}, "
          f"차이의 SE {se:.4f}, 95% 구간 {lo:+.3f}~{hi:+.3f}, B 승 {np.mean(diff > 0):.3f}")
```

```text
다르게 답함 40개: A 0.850, B 0.870, 차이의 SE 0.0063, 95% 구간 +0.008~+0.033, B 승 0.999
다르게 답함 220개: A 0.850, B 0.870, 차이의 SE 0.0148, 95% 구간 -0.007~+0.051, B 승 0.916
```

두 경우 모두 점수는 0.850과 0.870으로 같다. 따로 그린 95% 구간도 두 경우 똑같다. §8.1의 공식으로 A는 약 0.828~0.872, B는 약 0.849~0.891이고, 0.849~0.872가 겹친다. 구간만 보면 두 경우를 구별할 수 없다.

차이로 재면 다르다. 다르게 답한 예제가 40개이면 차이의 standard error는 0.0063으로 $\sqrt{40}/1000 \approx 0.0063$과 같고, paired bootstrap 구간 +0.008~+0.033이 0을 포함하지 않는다. 다시 뽑은 test set 2000개 가운데 99.9%에서 B가 이겼다. 다르게 답한 예제가 220개이면 standard error가 0.0148로 커지고, 구간 −0.007~+0.051이 0을 포함한다. B가 이긴 비율도 91.6%로 95%에 못 미친다. 같은 0.02 차이라도 첫 경우는 B가 낫다고 말할 수 있고, 둘째 경우는 이 test set만으로는 말할 수 없다.

bootstrap에도 한계가 있다. paired bootstrap은 표본을 population(모집단)의 대리로 삼아 통계량의 sampling distribution(표본 분포)을 근사하므로 [@Dror2018], test set의 distribution이 population에서 크게 벗어나지 않는다고 가정한다. 그래서 작은 test set에서는 덜 효과적이다 [@Dror2018]. 95% statistical significance라면 20번에 한 번은 틀린 결론이 예상된다 [@Koehn2004]. Koehn의 실험에서도 BLEU 차가 0.5%인 두 시스템을 300문장 test set 100개로 비교하자, 결론 13개 가운데 하나가 틀렸다 [@Koehn2004].

> **핵심** 같은 test set에서 잰 두 모델은 예제마다의 차이 $d_i$로 비교한다. 차이의 흔들림은 두 모델이 다르게 답한 예제 수가 정하고, 구간이 겹치는지는 그 수를 알려 주지 않는다.

같은 test 예제에서 두 모델의 결과를 2×2 표로 놓고 쓰는 McNemar's test 같은 통계 검정 [@Dror2018], 그리고 seed(시드)를 바꿔 학습을 다시 했을 때의 흔들림은 실험 설계와 함께 12.2장에서 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| loss와 metric | loss는 학습이 gradient로 줄이는 값이고, metric은 사람이 성능을 읽는 값이다. classification은 0-1 loss 대신 cross-entropy를 surrogate loss로 줄이고 accuracy로 읽는다(§2) |
| accuracy와 agreement | accuracy는 현실의 정답과 맞힌 비율이다. 기준 label을 모델이 만들었다면 같은 식으로 계산한 값도 그 모델과의 agreement다(§4) |
| inter-annotator agreement와 모델의 accuracy | 앞의 것은 사람 평가자끼리의 일치로 기준 label을 믿을 수 있는지 잰다. 뒤의 것은 모델을 그 기준과 비교한다. kappa는 앞의 것을 위한 값이다(§3) |
| MSE와 RMSE | RMSE는 MSE의 제곱근이라 정답과 같은 단위다. 모델의 순위는 같지만 값의 크기를 읽는 법이 다르다(§5) |
| baseline과 목표값 | baseline은 넘어야 할 아래쪽 기준이고, 목표값은 쓸 수 있으려면 도달해야 할 위쪽 기준이다. benchmark에서 목표값을 잡는 법은 12.1장에서 본다(§1, §7) |
| 「두 구간이 겹친다」와 「차이가 없다」 | 같은 test set에서 잰 두 모델은 구간이 겹쳐도 차이가 0보다 크다고 말할 수 있을 때가 있다. 두 모델이 다르게 답한 예제 수에 달렸으므로 예제마다의 차이로 잰다(§8.3) |

## 정리

- 평가는 데이터·기준 label·metric·비교 대상·불확실성의 다섯 부품으로 짠다. metric과 목표값은 문제 정의에서 먼저 정한다.
- 학습은 다루기 쉬운 surrogate loss로 하고, 판단은 metric으로 한다. 정답 확률이 0.6에서 0.9로 오르면 loss는 0.511에서 0.105로 줄지만 accuracy는 그대로다.
- 사람이 붙인 label도 사람마다 다르다. Cohen's kappa $\kappa = (p_o - p_e)/(1 - p_e)$는 우연 일치를 뺀 일치다. 일치 90%라도 정상이 대부분이면 kappa는 0.608이었다.
- 모델이 만든 기준 label로 잰 점수는 그 모델과의 agreement다. 기준이 틀린 곳에서 맞힌 모델은 깎이고, 같이 틀린 곳은 보이지 않으며, 현실을 언제나 맞히는 모델도 기준 모델의 accuracy만큼만 받는다.
- regression은 MSE·RMSE·MAE로 잰다. MSE는 오차를 제곱해 outlier 하나에 크게 흔들린다. 상수 하나로 예측하면 MSE는 평균에서, MAE는 median에서 가장 작다.
- accuracy는 class 비율과 함께 읽는다. 흠집이 1%이면 언제나 「정상」이 0.99다. majority·무작위·간단한 규칙·이전 모델 같은 baseline이 점수를 읽는 기준점이 된다.
- 점수 하나는 standard error $\sqrt{p(1-p)/m}$만큼 흔들린다. 공식이 없는 metric은 bootstrap으로 잰다. 같은 test set의 두 모델은 예제마다의 차이 $d_i$와 paired bootstrap으로 비교한다.

## 확인 문제

1. 두 평가자가 리뷰 200개에 「긍정」과 「부정」을 붙였다. 둘 다 긍정 120, 둘 다 부정 40, A만 긍정 30, B만 긍정 10이다. observed agreement와 Cohen's kappa를 구하라.
2. 기준 label을 accuracy 0.9인 모델 R이 만든 test set에서, 기존 후보 A는 0.97, 새 후보 C는 0.88을 받았다. C가 A보다 나쁜 모델이라고 결론지을 수 있는가? 그렇지 않다면 무엇을 해야 하는가?
3. 배송 시간을 예측하는 모델을 평가한다. 대부분은 1~3일인데 가끔 사고로 30일이 걸린다. 사고 건에 점수가 휘둘리지 않게 하려면 MSE와 MAE 중 무엇을 주 metric으로 쓰겠는가? 상수 하나만 예측하는 baseline은 각 metric에서 무엇을 답하겠는가?
4. test 예제 500개에서 모델 A는 0.82, 모델 B는 0.84를 받았다. 두 모델이 다르게 답한 예제가 20개일 때와 200개일 때, $d_i$의 standard error와 차이의 95% 구간을 손으로 구하고 B가 낫다고 말할 수 있는지 판단하라.
5. 사용자 질문 가운데 3%만 「환불 요청」인 classification 문제에서 어떤 모델이 accuracy 0.97을 받았다. 이 점수를 보고 먼저 확인할 것은 무엇인가?

<details>
<summary>답</summary>

1. 같은 답은 $120 + 40 = 160$개라 $p_o = 0.8$이다. A는 긍정을 $150/200 = 0.75$, B는 $130/200 = 0.65$의 비율로 주었다. $p_e$와 $\kappa$는 다음과 같다.

    $$
    p_e = 0.75 \times 0.65 + 0.25 \times 0.35 = 0.4875 + 0.0875 = 0.575
    $$

    $$
    \kappa = \frac{0.8 - 0.575}{1 - 0.575} = \frac{0.225}{0.425} \approx 0.529
    $$

2. 결론지을 수 없다. R 기준의 점수는 R과의 agreement다. A의 0.97은 A가 R의 실수까지 따라 한다는 뜻일 수 있다. C가 R이 틀린 예제를 맞혔다면 그 예제는 R 기준으로 모두 틀림이 되므로, R보다 나은 모델도 R과 다르게 답하는 만큼 깎인다(§4). 두 후보의 점수가 R의 accuracy 0.9보다 높거나 낮은 것도 참 accuracy를 말해 주지 않는다. 사람이 검수한 label처럼 R과 상관없는 기준으로 일부라도 test set을 만들어 다시 잰다.
3. MAE다. MSE는 오차를 제곱하므로 30일짜리 사고 몇 건이 점수를 거의 다 정한다. 상수 baseline은 MSE에서는 학습 target의 평균을, MAE에서는 median을 답하는 것이 가장 좋다(§5.3). 사고 건이 평균은 끌어올리지만 median은 거의 움직이지 않는다.
4. 차이 $\bar{d} = 0.02$는 B가 A보다 10개 더 맞혔다는 뜻이다. 다르게 답한 예제가 20개이면 B만 맞힌 것이 15개, A만 맞힌 것이 5개다. $d_i^2$의 평균은 $20/500 = 0.04$이고 variance는 $0.04 - 0.02^2 = 0.0396$이다. standard error는 $\sqrt{0.0396/500} \approx 0.0089$이고, 95% 구간은 다음과 같아 0을 포함하지 않는다.

    $$
    0.02 \pm 1.96 \times 0.0089 \approx 0.0026 \sim 0.0374
    $$

    B가 낫다고 말할 수 있다. 200개이면 B만 맞힌 것이 105개, A만 맞힌 것이 95개다. variance는 $200/500 - 0.0004 = 0.3996$, standard error는 $\sqrt{0.3996/500} \approx 0.0283$이다. 구간 $0.02 \pm 0.0554$, 곧 약 −0.035~0.075가 0을 포함하므로 이 test set만으로는 말할 수 없다. 두 경우 모두 모델마다의 구간(A는 약 0.786~0.854, B는 약 0.808~0.872)은 겹친다.
5. class 비율이다. 언제나 「환불 요청 아님」이라고 답하는 majority baseline도 0.97을 받는다. 이 모델은 baseline보다 나은 것이 없을 수 있다. 환불 요청을 실제로 몇 개 찾았는지는 [3.7장 §2](03-07-precision-recall-f1.md#2-precision과-recall)의 recall 같은 metric으로 따로 잰다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 11.1절과 11.2절은 metric과 목표값을 먼저 정하고 default baseline을 세우는 설계 절차를, 8.1.2절은 surrogate loss를, 5.4.3절은 standard error와 95% 구간을 다룬다
- [@Artstein2008] observed agreement, 우연 일치를 빼는 법, Cohen's kappa와 그 밖의 일치 측정, kappa 값을 해석하는 관례를 computational linguistics의 예로 정리한다
- [@ScikitLearn2026b] User Guide의 「Metrics and scoring」. accuracy·top-k accuracy·Cohen's kappa·MSE·MAE·R²의 정의와 예, dummy 모델로 baseline을 세우는 법을 보인다
- [@Koehn2004] bootstrap으로 metric의 confidence interval을 잡고, paired bootstrap으로 두 시스템의 차이를 판정하는 방법을 machine translation 실험으로 보인다
- [@Dror2018] natural language processing(NLP, 자연어 처리)에서 쓰는 통계적 유의성 검정을 정리하고 McNemar's test와 paired bootstrap을 포함한 여러 방법의 가정을 설명한다
