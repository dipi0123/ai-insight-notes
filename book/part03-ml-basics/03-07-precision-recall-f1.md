# 3.7 confusion matrix·precision·recall·F1

> **수준** L2 · **선수** [3.6 평가 설계의 기본](03-06-evaluation-design.md) · **이 장의 질문** 정밀도와 재현율은 왜 서로 당기나? F1은 공식 용어인가? 클래스별 F1을 평균하는 방법(macro·micro)은?

## 한눈에

- classification(분류)의 결과를 정답과 예측으로 나눠 센 표가 confusion matrix(혼동 행렬)다. 찾으려는 쪽을 positive class(양성 클래스)로 정하면 true positive(TP, 참 양성)·false positive(FP, 거짓 양성)·false negative(FN, 거짓 음성)·true negative(TN, 참 음성) 네 칸이 생기고, accuracy(정확도)와 이 장의 evaluation metric(평가 지표)이 모두 이 네 수로 계산된다.
- precision(정밀도)은 positive라고 한 것 가운데 맞은 비율이고, recall(재현율)은 실제 positive 가운데 찾은 비율이다. 흠집 검사 1000장의 예에서 accuracy는 0.97인데 precision은 0.667, recall은 0.8이었다.
- 점수를 class(클래스)로 바꾸는 threshold(임곗값)를 올리면 recall은 늘 수 없고, precision은 대개 오르지만 언제나는 아니다. 예제 10개에서 threshold를 0.5에서 0.7로 올리자 precision이 0.6에서 0.333으로 내려갔다.
- F1 score(F1 점수)는 precision과 recall의 harmonic mean(조화 평균)이라 낮은 쪽에 끌린다. precision 1, recall 0.01이면 산술 평균은 0.505지만 F1은 0.0198이다. 교과서와 라이브러리, 평가 대회가 같은 식을 F-score·F-measure·F1 score라는 이름으로 쓴다.
- class가 여럿이면 class마다 F1을 구해 평균한다. macro는 class를 똑같이, weighted는 예제 수로 가중해 평균하고, micro는 칸을 모두 더해 한 번에 계산한다. 드문 class를 거의 찾지 못한 모델이 micro 0.890, macro 0.666을 받았다.

## 1. confusion matrix

### 1.1 accuracy가 감추는 것

[3.6장 §6.3](03-06-evaluation-design.md#63-class-imbalance-언제나-정상이면-099)에서 흠집이 1%뿐이면 언제나 「정상」이라고 답해도 accuracy가 0.99였다. accuracy는 맞힌 예제의 수 하나만 세므로, 어느 쪽을 어떻게 틀렸는지가 그 숫자 안에서 사라진다. 이 장은 틀린 방식을 나눠 센다.

예를 하나 정한다. 제품 사진 1000장 가운데 흠집 사진이 50장이다. 모델은 60장을 흠집이라고 했고, 그중 40장이 실제로 흠집이었다.

### 1.2 positive class와 네 칸

먼저 어느 class를 찾을지 정한다. 시험하려는 class를 positive class라 한다 [@Google2026]. 암 모델이면 종양, 이메일 classifier(분류기)면 스팸이 positive class다 [@Google2026]. 흠집 검사에서는 흠집이고, 나머지 class인 정상이 negative class(음성 클래스)다. 많은 검사에서 positive 결과는 종양이나 질병처럼 바라지 않는 결과라서 이름이 헷갈릴 수 있지만, positive class는 검사가 찾으려는 쪽이다 [@Google2026].

예제마다 정답과 예측을 비교하면 네 경우가 생긴다. 이름 뒤쪽의 positive·negative는 모델의 예측을, 앞쪽의 true·false는 그 예측이 정답과 맞는지를 가리킨다 [@ScikitLearn2026b].

| 이름 | 정답 | 예측 | 흠집 검사에서 | 수 |
|---|---|---|---|---|
| true positive(TP, 참 양성) | 흠집 | 흠집 | 흠집을 찾았다 | 40 |
| false positive(FP, 거짓 양성) | 정상 | 흠집 | 멀쩡한 제품을 흠집으로 잡았다 | 20 |
| false negative(FN, 거짓 음성) | 흠집 | 정상 | 흠집을 놓쳤다 | 10 |
| true negative(TN, 참 음성) | 정상 | 정상 | 정상을 통과시켰다 | 930 |

흠집이라고 한 60장 가운데 40장이 맞았으니 FP는 $60 - 40 = 20$이다. 실제 흠집 50장 가운데 40장을 찾았으니 FN은 $50 - 40 = 10$이다. TN은 나머지 $1000 - 40 - 20 - 10 = 930$이다.

### 1.3 표로 늘어놓기

이 네 수를 정답과 예측의 2×2 표로 늘어놓은 것이 confusion matrix다. confusion matrix는 classification model이 낸 맞은 예측과 틀린 예측의 수를 요약한 $K \times K$ 표이고, $K$는 class 수다 [@Google2026]. 이 책은 scikit-learn처럼 행을 정답, 열을 예측으로 둔다. $(i, j)$ 칸은 정답이 class $i$인데 class $j$로 예측한 예제의 수다 [@ScikitLearn2026b].

| | 예측 정상 | 예측 흠집 | 합 |
|---|---|---|---|
| 정답 정상 | TN 930 | FP 20 | 950 |
| 정답 흠집 | FN 10 | TP 40 | 50 |
| 합 | 940 | 60 | 1000 |

행 합은 실제 class별 예제 수이고, 열 합은 모델이 class별로 예측한 수다. 대각선의 두 칸이 맞힌 예제다. accuracy는 positive든 negative든 맞게 분류된 예제의 비율이다 [@Google2026d].

$$\mathrm{accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

여기서는 $(40 + 930)/1000 = 0.97$이다. 언제나 「정상」이라고 답하는 majority baseline(기준선, [3.6장 §7.1](03-06-evaluation-design.md#71-무엇보다-나은가))은 $950/1000 = 0.95$를 받는다. 0.97은 baseline보다 0.02 높을 뿐이고, 흠집을 놓친 10장과 정상을 잘못 잡은 20장은 이 숫자 안에서 구별되지 않는다.

같은 표를 코드로 센다. 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. 이 장의 다른 블록도 같은 환경에서 돌렸다.

```python
import numpy as np

# 흠집 검사 1000장. 0 = 정상, 1 = 흠집
y_true = np.array([0] * 950 + [1] * 50)
y_pred = np.array([0] * 930 + [1] * 20 + [0] * 10 + [1] * 40)  # 정상 20장과 흠집 40장을 흠집으로 예측
cm = np.zeros((2, 2), dtype=int)          # 행 = 정답, 열 = 예측
np.add.at(cm, (y_true, y_pred), 1)        # 예제마다 (정답, 예측) 칸에 1을 더한다
print(cm)
print("행 합", cm.sum(axis=1), "열 합", cm.sum(axis=0))
print("accuracy", np.trace(cm) / cm.sum())
```

```text
[[930  20]
 [ 10  40]]
행 합 [950  50] 열 합 [940  60]
accuracy 0.97
```

class를 0과 1로 적었으므로 positive class인 흠집이 둘째 행과 둘째 열에 온다. 손으로 센 표와 같다. 대각선의 합 `np.trace(cm)`를 전체로 나눈 값이 accuracy다.

class가 여럿이어도 같은 방식으로 $K \times K$ 표를 만든다. 대각선 밖의 칸은 어느 class를 어느 class로 잘못 보는지 알려 주므로, multi-class classification(다중 클래스 분류)의 confusion matrix는 실수의 패턴을 찾는 데 도움이 된다 [@Google2026]. confusion matrix에는 precision과 recall을 비롯한 여러 evaluation metric을 계산하기에 충분한 정보가 있다 [@Google2026]. 이 장의 metric은 모두 이 표의 칸을 더하고 나눈 값이다.

> **표준과 관례** 행과 열에 무엇을 두는지는 문헌마다 다르다. scikit-learn은 행을 정답 class로 두고, Wikipedia 같은 다른 문헌은 다른 관례를 쓸 수 있다고 적는다 [@ScikitLearn2026b]. Google의 Machine Learning Crash Course는 정답을 열에, 예측을 행에 둔다 [@Google2026d]. 같은 Google의 용어집 예는 정답을 행에 둔다 [@Google2026]. 표를 읽기 전에 어느 축이 정답인지부터 확인한다. 축이 바뀌면 precision과 recall을 읽는 방향도 행과 열이 서로 바뀐다.

## 2. precision과 recall

### 2.1 두 비율의 정의

accuracy가 한데 섞은 두 실수를 따로 재는 비율이 precision과 recall이다. precision은 모델이 보고한 검출 가운데 맞은 것의 비율이다 [@Goodfellow2016]. recall은 실제 사건 가운데 검출된 것의 비율이다 [@Goodfellow2016]. 식으로는 다음과 같다 [@ScikitLearn2026b].

$$\mathrm{precision} = \frac{TP}{TP + FP}, \qquad \mathrm{recall} = \frac{TP}{TP + FN}$$

TP·FP·FN은 §1.2의 세 칸이다. 두 비율의 분자는 같은 TP이고 분모가 다르다. precision의 분모 $TP + FP$는 모델이 흠집이라고 한 수, 곧 confusion matrix에서 예측 흠집 열의 합이다. recall의 분모 $TP + FN$은 실제 흠집의 수, 곧 정답 흠집 행의 합이다.

![흠집 검사의 confusion matrix와 precision·recall의 방향](../figures/03-07-confusion-2x2.svg)

그림: precision은 예측 흠집 열(점선) 안에서 TP의 비율이고, recall은 정답 흠집 행(실선) 안에서 TP의 비율이다.

흠집 검사에서 precision은 $40/60 \approx 0.667$, recall은 $40/50 = 0.8$이다. 모델이 흠집이라고 한 60장 가운데 3분의 1은 멀쩡한 제품이었고, 실제 흠집 50장 가운데 5분의 1은 놓쳤다. accuracy 0.97에서는 보이지 않던 두 실수가 각각 숫자로 드러난다.

직관적으로 precision은 negative인 예제를 positive로 표시하지 않는 능력이고, recall은 positive 예제를 모두 찾아내는 능력이다 [@ScikitLearn2026b]. precision·recall·accuracy는 일상어와 같은 단어이지만, machine learning(머신러닝)에서는 일상어 뜻과 다르거나 더 좁은 수학적 정의를 갖는다 [@Google2026d].

### 2.2 어느 실수가 비싼가

[1.3장 §2.1](../part01-big-picture/01-03-model-lifecycle.md#21-문제-정의-무엇을-입력받아-무엇을-내놓나)에서 성공 기준을 정할 때 두 실수 가운데 어느 쪽이 비싼지를 물었다. 흠집을 놓치면(FN) 불량품이 밖으로 나가고, 멀쩡한 제품을 흠집으로 잡으면(FP) 검사원이 다시 본다. FN이 FP보다 비싸면 recall을, positive 예측이 정확한 것이 매우 중요하면 precision을 본다 [@Google2026d].

class imbalance(클래스 불균형, [3.6장 §6.3](03-06-evaluation-design.md#63-class-imbalance-언제나-정상이면-099))가 심하면 accuracy와 recall이 크게 다를 수 있다. Google의 용어집은 class-imbalanced 데이터에서 recall이 accuracy보다 훨씬 쓸모 있다고 적는다 [@Google2026]. 같은 용어집의 예는 예측 500만 개가 TP 30, FN 20, FP 950, TN 4,999,000으로 나뉜 경우다 [@Google2026]. 실제 positive 50개 가운데 30개를 찾았으니 recall은 $30/50 = 0.6$인데, accuracy는 $(30 + 4{,}999{,}000)/5{,}000{,}000 \approx 0.9998$, 곧 99.98%다 [@Google2026]. 같은 예에서 precision은 $30/980 \approx 0.031$이다.

### 2.3 같은 비율의 다른 이름

같은 비율을 분야마다 다른 이름으로 부른다. 논문이나 의료 문헌에서 처음 보는 이름이 나오면 식으로 확인한다.

| 식 | 이 책의 이름 | 다른 이름 |
|---|---|---|
| $TP/(TP + FN)$ | recall | sensitivity(민감도), true positive rate(TPR, 참 양성률), hit rate, probability of detection |
| $TP/(TP + FP)$ | precision | positive predictive value(PPV, 양성 예측도) |
| $TN/(TN + FP)$ | specificity(특이도) | true negative rate(TNR, 참 음성률) |
| $FP/(FP + TN)$ | false positive rate(FPR, 거짓 양성률) | fall-out, probability of false alarm |

recall은 sensitivity나 true positive rate라고도 부른다 [@ScikitLearn2026b]. recall, sensitivity, TPR, hit rate는 같은 metric의 다른 이름이다 [@MaierHein2024]. Google의 자료는 recall의 다른 이름으로 probability of detection을 든다 [@Google2026d]. precision은 positive predictive value라고도 한다 [@Opitz2019]. 통계 분야는 precision보다 PPV라는 말을 즐겨 쓰는데, precision이 반복 측정이 얼마나 일정한지를 뜻하는 수학적 precision과 헷갈릴 수 있기 때문이다 [@MaierHein2024].

negative 쪽에도 같은 꼴의 비율이 있다. specificity는 true negative rate라고도 하며 $TN/(TN + FP)$로 구한다 [@ScikitLearn2026b]. 실제 negative 가운데 negative로 맞힌 비율이다. false positive rate는 fall-out이라고도 하며 $FP/(FP + TN)$이다 [@ScikitLearn2026b]. 실제 negative 가운데 positive로 잘못 분류한 비율이고, probability of false alarm이라고도 한다 [@Google2026d]. 흠집 검사에서 specificity는 $930/950 \approx 0.979$, FPR은 $20/950 \approx 0.021$이다. 두 값은 분모가 같은 정답 정상 행이라 더하면 1이다. FPR은 [3.8장 §4.1](03-08-thresholds-curves.md#41-roc-curve)의 receiver operating characteristic curve(ROC curve, ROC 곡선)에서 다시 쓴다.

> **핵심** precision은 예측 positive 열에서, recall은 정답 positive 행에서 TP가 차지하는 비율이다. 분자는 같고 분모가 다르다. precision은 FP를, recall은 FN을 벌한다.

## 3. 왜 서로 당기나

### 3.1 점수와 threshold

모델은 대개 class를 바로 내지 않고 점수를 낸다. classifier는 검출할 사건이 일어났을 때 더 높은 점수를 내고, 그 점수가 어떤 threshold를 넘을 때 검출을 보고한다 [@Goodfellow2016]. [2.3장 §8.4](../part02-math-and-tools/02-03-probability-statistics.md#84-class가-둘이면-sigmoid)에서 스팸 점수 1.5를 sigmoid(시그모이드)에 넣으면 0.818이 되었고, 「0.5보다 크면 스팸」이라는 기준을 썼다. 그 0.5가 threshold다.

threshold는 사람이 고르는 값이며 학습이 고르는 값이 아니다 [@Google2026]. 점수가 threshold보다 높은 예제는 positive class로, 낮은 예제는 negative class로 정한다 [@Google2026d]. 점수가 threshold와 똑같을 때의 처리는 구현마다 다르고, Keras는 같으면 negative class로 예측한다 [@Google2026d]. 이 장의 예제는 점수가 threshold와 같지 않게 골랐다.

그래서 precision과 recall은 threshold 하나에서 잰 값이다. accuracy·recall·FPR·precision·F1은 모두 하나의 고정된 threshold에서 계산되며, threshold가 바뀌면 함께 바뀐다 [@Google2026d]. threshold의 선택은 FP와 FN의 수에 크게 영향을 준다 [@Google2026].

### 3.2 threshold 세 값

사진 10장에 모델이 흠집 점수를 냈다. 실제 흠집 4장의 점수는 0.9, 0.6, 0.55, 0.4이고, 정상 6장의 점수는 0.8, 0.75, 0.35, 0.2, 0.1, 0.05다.

threshold 0.5에서 손으로 세어 본다. 0.5보다 큰 점수는 0.9, 0.8, 0.75, 0.6, 0.55의 5장이다. 그중 흠집은 0.9, 0.6, 0.55의 3장이라 TP 3, FP 2다. 0.5 아래로 떨어진 흠집 0.4가 FN 1이다. precision은 $3/5 = 0.6$, recall은 $3/4 = 0.75$다. threshold 0.3과 0.7도 같은 방식으로 센다.

```python
import numpy as np

score = np.array([0.9, 0.8, 0.75, 0.6, 0.55, 0.4, 0.35, 0.2, 0.1, 0.05])  # 흠집 점수
y = np.array([1, 0, 0, 1, 1, 1, 0, 0, 0, 0])                              # 정답. 1 = 흠집
for t in (0.3, 0.5, 0.7):
    pred = (score > t).astype(int)        # threshold보다 크면 흠집
    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    print(f"threshold {t}: 흠집 예측 {pred.sum()}개, TP {tp}, FP {fp}, FN {fn}, "
          f"precision {tp / (tp + fp):.3f}, recall {tp / (tp + fn):.3f}")
```

```text
threshold 0.3: 흠집 예측 7개, TP 4, FP 3, FN 0, precision 0.571, recall 1.000
threshold 0.5: 흠집 예측 5개, TP 3, FP 2, FN 1, precision 0.600, recall 0.750
threshold 0.7: 흠집 예측 3개, TP 1, FP 2, FN 3, precision 0.333, recall 0.250
```

### 3.3 recall은 늘 수 없고, precision은 대개 오른다

threshold를 올리면 흠집이라고 하는 예제가 7개, 5개, 3개로 준다. 높은 threshold에서 흠집이라고 한 예제는 낮은 threshold에서도 흠집이라고 한 예제다. 그래서 TP는 늘 수 없다. recall의 분모 $TP + FN$은 실제 흠집의 수 4로, threshold와 상관없이 그대로다. 분자만 그대로이거나 주니, threshold를 올리면 recall은 그대로이거나 준다.

precision은 분자와 분모가 모두 그대로이거나 준다. threshold를 올려 빠지는 예제 가운데 흠집의 비율이 지금의 precision보다 낮으면 precision이 오르고, 높으면 내려간다. 0.3에서 0.5로 올릴 때는 흠집 0.4와 정상 0.35가 하나씩 빠져 precision이 0.571에서 0.6으로 올랐다. 0.5에서 0.7로 올릴 때는 흠집 0.6과 0.55가 빠지고, 점수가 높은 정상 0.8과 0.75는 남았다. precision은 0.6에서 0.333으로 내려갔다. 빠진 예제의 흠집 비율이 앞의 경우는 0.5로 그때의 precision 0.571보다 낮았고, 뒤의 경우는 1로 0.6보다 높았다.

문헌도 「경향」이라고 쓴다. classification threshold를 올리면 FP는 줄고 FN은 느는 경향이 있고, 내리면 반대다 [@Google2026d]. 그래서 precision과 recall은 흔히 반대로 움직여, 하나를 올리면 다른 하나가 나빠진다 [@Google2026d]. threshold를 바꾸면 precision과 recall을 맞바꿀 수 있다 [@Goodfellow2016]. 둘이 서로 당기는 까닭은 threshold 하나가 FP와 FN을 함께 정하기 때문이다. 흠집이라고 하는 쪽을 넓히면 놓치는 흠집이 줄고 잘못 잡는 정상이 는다. 좁히면 반대다. 다만 precision이 오른다는 보장은 없다. 점수가 높은데 정상인 예제가 있으면 threshold를 올려도 그 예제는 끝까지 남는다.

### 3.4 양 끝

양 끝을 보면 두 값이 반대로 움직이는 것이 분명하다. threshold를 모든 점수보다 낮게 두어 모두 흠집이라고 하면 FN이 0이라 recall은 1이다. precision은 흠집의 비율인 $4/10 = 0.4$가 된다. Goodfellow 등도 모두 병이 있다고 답하는 모델은 recall이 완벽하지만 precision은 병이 있는 사람의 비율과 같다고 쓴다 [@Goodfellow2016]. 반대로 threshold를 모든 점수보다 높게 두면 아무것도 흠집이라고 하지 않으니 recall은 0이다.

> **표준과 관례** 모델이 positive를 하나도 예측하지 않으면 precision의 분모 $TP + FP$가 0이라 값이 정해지지 않는다. 문헌과 도구마다 이 경우를 다르게 다룬다. Goodfellow 등은 아무도 병이 없다고 답하는 모델의 precision을 완벽하다고, recall을 0이라고 적는다 [@Goodfellow2016]. Google의 자료는 이때 precision이 NaN이 되며, 그 NaN은 완벽한 성능을 뜻할 수도 쓸모없는 모델에서 나올 수도 있다고 적는다 [@Google2026d]. scikit-learn에서 0으로 나누는 경우는 precision에서는 positive 예측이 없을 때, recall에서는 positive label(라벨)이 없을 때다 [@ScikitLearn2026c]. 그 값은 `zero_division` 인자로 정하고, 설정 `"warn"`은 0처럼 계산하면서 경고를 낸다 [@ScikitLearn2026c]. 보고할 때는 이런 경우가 있었는지와 어떻게 채웠는지를 함께 적는다.

threshold를 촘촘히 바꿔 가며 precision과 recall을 곡선으로 그리고, 그 곡선으로 threshold를 고르는 법은 [3.8장 §3](03-08-thresholds-curves.md#3-pr-curve와-average-precision)과 [§6](03-08-thresholds-curves.md#6-threshold-고르기)에서 본다. 0.5는 직관적인 threshold 같지만, 한 종류의 실수가 더 비싸거나 class가 불균형하면 좋은 선택이 아니다 [@Google2026d].

> **핵심** threshold를 올리면 recall은 그대로이거나 줄고, precision은 대개 오르지만 내려갈 수도 있다. threshold 하나가 FP와 FN을 함께 정하기 때문이다.

## 4. F1

### 4.1 harmonic mean으로 합친다

숫자가 둘이면 모델의 순위를 매기기 어렵다. recall과 precision은 흔히 똑같이 중요하지만 서로 음의 상관이 있어 시스템의 순위를 매기기 어렵다 [@Chinchor1992]. Goodfellow 등도 classifier의 성능을 숫자 하나로 요약하고 싶을 때가 많다고 쓴다 [@Goodfellow2016].

F1 score는 precision과 recall의 harmonic mean이다 [@Google2026d]. harmonic mean은 역수의 평균의 역수다. $2/(1/P + 1/R)$을 정리하면 다음 식이 된다.

$$F_1 = \frac{2PR}{P + R} = \frac{2\,TP}{2\,TP + FP + FN}$$

$P$는 precision, $R$은 recall이고, TP·FP·FN은 confusion matrix의 세 칸이다. 오른쪽 식은 왼쪽에 $P = TP/(TP + FP)$와 $R = TP/(TP + FN)$을 넣어 정리한 것이다 [@Google2026d]. Goodfellow 등의 교과서도 precision $p$와 recall $r$을 $F = 2pr/(p + r)$로 바꾼다 [@Goodfellow2016]. 흠집 검사에서는 $2 \times 40/(80 + 20 + 10) = 80/110 \approx 0.727$이다. 왼쪽 식으로 계산해도 같다.

### 4.2 낮은 쪽에 끌린다

harmonic mean은 작은 값에 끌린다. 역수를 평균하는데, 작은 값의 역수가 커서 그 평균을 좌우하기 때문이다. precision과 recall이 비슷하면 F1은 그 평균에 가깝고, 크게 다르면 낮은 쪽에 가깝다 [@Google2026]. 용어집의 예에서 precision 0.9, recall 0.1이면 F1은 0.18이다 [@Google2026]. §4.4에서 볼 Chinchor의 평가 보고도 recall과 precision의 합이 같다면 두 값이 가운데에 가까울수록 F-measure가 높다고 적는다 [@Chinchor1992]. recall 0.5·precision 0.5이면 F1은 0.5이고, recall 0.2·precision 0.8이면 $2 \times 0.2 \times 0.8 / 1.0 = 0.32$다.

극단을 본다. 흠집이 100장인데 모델이 단 한 장만 흠집이라고 했고 그 한 장은 맞았다. TP 1, FP 0, FN 99이니 precision은 1, recall은 0.01이다. 산술 평균이면 0.505로 절반쯤 잘한 것처럼 보인다.

```python
def prf(tp, fp, fn, tn=0):                # tn은 accuracy에만 들어간다
    precision = tp / (tp + fp)            # 흠집이라고 한 것 가운데 맞은 비율
    recall = tp / (tp + fn)               # 실제 흠집 가운데 찾은 비율
    f1 = 2 * tp / (2 * tp + fp + fn)
    accuracy = (tp + tn) / (tp + fp + fn + tn)
    return precision, recall, f1, accuracy

p, r, f1, _ = prf(40, 20, 10, 930)
print(f"흠집 검사: P {p:.4f}, R {r:.4f}, F1 {f1:.4f}, 2PR/(P+R) {2 * p * r / (p + r):.4f}")
p, r, f1, _ = prf(1, 0, 99)               # 하나만 흠집이라 했고 그 하나는 맞았다
print(f"극단: P {p:.4f}, R {r:.4f}, 산술 평균 {(p + r) / 2:.4f}, F1 {f1:.4f}")
for tn in (930, 10930):                   # 10930: 정상 1만 장을 더 넣고 모두 맞혔다
    _, _, f1, acc = prf(40, 20, 10, tn)
    print(f"TN {tn}: F1 {f1:.4f}, accuracy {acc:.4f}")
```

```text
흠집 검사: P 0.6667, R 0.8000, F1 0.7273, 2PR/(P+R) 0.7273
극단: P 1.0000, R 0.0100, 산술 평균 0.5050, F1 0.0198
TN 930: F1 0.7273, accuracy 0.9700
TN 10930: F1 0.7273, accuracy 0.9973
```

F1의 두 식은 같은 값을 낸다. 극단의 모델은 F1이 $2/101 \approx 0.0198$이다. precision을 1로 끌어올리려고 거의 아무것도 흠집이라 하지 않는 모델을, 산술 평균은 0.505로 봐주지만 F1은 봐주지 않는다. 마지막 두 줄은 §4.5에서 읽는다.

### 4.3 F-beta: 한쪽을 더 무겁게

두 실수의 비용이 다르면 한쪽에 더 큰 비중을 줄 수 있다. F-measure는 precision과 recall의 weighted harmonic mean, 곧 두 값에 다른 비중을 준 harmonic mean으로 해석할 수 있고, 최고값은 1, 최저값은 0이다 [@ScikitLearn2026b]. 이 장에서 weighted와 가중은 평균에서 값마다 다른 비중을 준다는 뜻이고, 학습으로 정해지는 모델의 weight(가중치)와는 다르다. 일반식은 다음과 같다 [@ScikitLearn2026b].

$$F_\beta = \frac{(1 + \beta^2)\, P\, R}{\beta^2 P + R}$$

$\beta$는 precision에 비해 recall을 얼마나 중요하게 보는지다 [@Chinchor1992]. 둘이 똑같이 중요하면 $\beta = 1$, recall이 두 배 중요하면 $\beta = 2$, 절반만 중요하면 $\beta = 0.5$를 쓴다 [@Chinchor1992]. $\beta = 1$이면 $F_\beta$는 $F_1$과 같다 [@ScikitLearn2026b]. 흠집 검사의 $P = 2/3$, $R = 0.8$을 넣으면 다음과 같다.

$$
F_2 = \frac{5PR}{4P + R} = \frac{8/3}{8/3 + 0.8} = \frac{10}{13} \approx 0.769
$$

$$
F_{0.5} = \frac{1.25PR}{0.25P + R} = \frac{2/3}{1/6 + 0.8} = \frac{20}{29} \approx 0.690
$$

이 모델은 recall 0.8이 precision 0.667보다 높아서, recall을 무겁게 보는 $F_2$가 $F_1$ 0.727보다 높고 precision을 무겁게 보는 $F_{0.5}$는 낮다. 흠집을 놓치는 쪽이 비싸면 $F_2$가 그 비용을 더 잘 반영한다.

### 4.4 「F1」은 공식 용어인가

같은 식이 교과서, 라이브러리 문서, 평가 대회에 같은 정의로 나온다. Goodfellow 등의 교과서는 이 값을 F-score라 부른다 [@Goodfellow2016]. scikit-learn은 F1 score를 balanced F-score 또는 F-measure라고도 부르고, F1에서 precision과 recall의 기여가 같다고 적는다 [@ScikitLearn2026c]. Google의 용어집은 F1을 precision과 recall 둘 다에 기대는 binary classification(이진 분류) metric으로 정의한다 [@Google2026]. 「공식 용어」를 교과서와 표준 도구가 같은 정의로 쓰는 이름이라는 뜻으로 읽으면, F1은 공식 용어다. 다만 이름은 F-score, F-measure, balanced F-score, F1 score로 갈린다. 가리키는 식은 하나다.

평가 대회의 기록에도 이 식이 나온다. Chinchor의 보고는 1992년 6월에 열린 Fourth Message Understanding Conference(MUC-4)의 논문집에 실렸다 [@Chinchor1992]. 이 보고는 information retrieval(정보 검색)에서 recall과 precision을 하나의 값으로 합치는 방법이 개발되었다고 적고, MUC-4의 정보 추출 평가는 그 목적으로 van Rijsbergen의 F-measure를 썼다고 한다 [@Chinchor1992]. F-measure의 출처로는 van Rijsbergen의 1979년 책 「Information Retrieval」과 Frakes·Baeza-Yates가 엮은 1992년 책을 함께 든다 [@Chinchor1992]. MUC-4는 recall을 가능한 답 가운데 맞은 것의 비율로, precision을 실제로 내놓은 답 가운데 맞은 것의 비율로 정의했다 [@Chinchor1992]. 이 장의 두 정의와 같은 구조다.

### 4.5 F1이 보지 않는 칸

F1의 식에는 TN이 없다. 코드 블록의 마지막 두 줄은 흠집 검사 그대로인 TN 930과, 정상 사진 1만 장을 더 넣고 모두 정상으로 맞혔다고 본 TN 10,930을 비교한다. TN이 930에서 10,930으로 늘어 accuracy는 0.97에서 0.9973으로 올랐지만 F1은 0.7273 그대로다. F1은 positive class를 찾는 일만 잰다. 정상을 정상으로 통과시키는 일도 중요하면 specificity를 따로 본다.

TN을 셀 수 없는 문제도 있다. object detection(객체 검출)은 이미지 한 장이 아니라 물체 하나하나를 단위로 평가하는데, 이미지 단위와 달리 물체 단위에서는 TN이 정의되지 않는다 [@MaierHein2024]. 그래서 accuracy·specificity 같은 metric이 성립하지 않고, 칸을 세어 계산하는 metric은 confusion matrix 네 칸 가운데 세 칸에만 기댈 수 있다 [@MaierHein2024]. TP·FP·FN만 쓰는 F1은 이런 문제에도 계산된다. 검출의 평가는 [6.6장](../part06-computer-vision/06-06-detection-evaluation.md#1-예측과-정답-맞추기)에서 본다. segmentation(분할)에서 쓰는 Dice similarity coefficient는 pixel 단위로 세면 F1과 같다 [@MaierHein2024]. Dice는 [6.8장](../part06-computer-vision/06-08-segmentation-evaluation.md#31-픽셀-단위의-f1)에서 다시 본다.

> **핵심** F1은 precision과 recall의 harmonic mean이라 낮은 쪽에 끌린다. TN을 쓰지 않으므로 positive class를 찾는 일만 잰다.

## 5. class가 여럿이면: macro·micro·weighted

### 5.1 class마다 binary 문제로 나눈다

precision·recall·F1은 positive class 하나를 정해야 계산된다. scikit-learn도 F1처럼 본래 binary classification용인 metric은 기본으로 positive label만 평가한다 [@ScikitLearn2026b]. class가 여럿이면 데이터를 class마다 하나씩인 binary 문제들의 모음으로 다룬다 [@ScikitLearn2026b]. class $k$를 positive로, 나머지를 모두 negative로 보면 class마다 TP·FP·FN이 생긴다.

흠집을 두 종류로 나눈 검사를 예로 든다. 사진 100장 가운데 정상 80장, 긁힘 15장, 찍힘 5장이다. 행은 정답, 열은 예측이다.

| 정답·예측 | 정상 | 긁힘 | 찍힘 | 합 |
|---|---|---|---|---|
| 정상 | 76 | 3 | 1 | 80 |
| 긁힘 | 3 | 12 | 0 | 15 |
| 찍힘 | 3 | 1 | 1 | 5 |
| 합 | 82 | 16 | 2 | 100 |

class $k$의 TP는 대각선의 $(k, k)$ 칸이다. FP는 $k$ 열의 합에서 TP를 뺀 값, FN은 $k$ 행의 합에서 TP를 뺀 값이다. 찍힘이면 TP 1, FP $2 - 1 = 1$, FN $5 - 1 = 4$다. 행 합은 class마다 정답 예제의 수이고, 이것을 support라 한다. support는 정답에서 각 class가 나온 횟수다 [@ScikitLearn2026c].

| class | TP | FP | FN | precision | recall | F1 | support |
|---|---|---|---|---|---|---|---|
| 정상 | 76 | 6 | 4 | 0.927 | 0.95 | 0.938 | 80 |
| 긁힘 | 12 | 4 | 3 | 0.75 | 0.8 | 0.774 | 15 |
| 찍힘 | 1 | 1 | 4 | 0.5 | 0.2 | 0.286 | 5 |

찍힘의 F1은 $2/(2 + 1 + 4) = 2/7 \approx 0.286$이다. 다섯 장 가운데 한 장만 찾았다.

### 5.2 세 가지 평균

class별 F1 세 개를 숫자 하나로 줄이는 방법이 셋이다.

macro average(매크로 평균)는 binary metric들의 평균을 구해 class마다 같은 비중을 준다 [@ScikitLearn2026b]. weighted average(가중 평균)는 class마다의 metric을 support로 가중해 평균한다 [@ScikitLearn2026c]. micro average(마이크로 평균)는 class별 metric을 평균하지 않고, class별 metric의 분자와 분모를 각각 더해 몫 하나를 구한다 [@ScikitLearn2026b]. 식으로 쓰면 다음과 같다.

$$\text{macro } F_1 = \frac{1}{K}\sum_{k=1}^{K} F_{1,k}, \qquad \text{weighted } F_1 = \sum_{k=1}^{K} \frac{n_k}{m}\, F_{1,k}$$

$$\text{micro } F_1 = \frac{2\sum_k TP_k}{2\sum_k TP_k + \sum_k FP_k + \sum_k FN_k}$$

$K$는 class 수, $F_{1,k}$는 class $k$의 F1, $n_k$는 class $k$의 support, $m$은 전체 예제 수다. $TP_k$·$FP_k$·$FN_k$는 class $k$를 positive로 본 세 칸이다.

손으로 계산한다. macro와 weighted는 다음과 같다.

$$\text{macro } F_1 = \frac{0.938 + 0.774 + 0.286}{3} \approx 0.666$$

$$\text{weighted } F_1 = \frac{80 \times 0.938 + 15 \times 0.774 + 5 \times 0.286}{100} \approx 0.881$$

micro는 TP의 합 $76 + 12 + 1 = 89$, FP의 합 $6 + 4 + 1 = 11$, FN의 합 $4 + 3 + 4 = 11$로 다음과 같다.

$$\text{micro } F_1 = \frac{2 \times 89}{2 \times 89 + 11 + 11} = 0.89$$

코드로 확인하고, 찍힘 세 장을 더 찾은 모델과 비교한다.

```python
import numpy as np

def report(cm):                           # cm: 행 = 정답, 열 = 예측
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp              # 그 class로 예측했지만 정답은 다른 class
    fn = cm.sum(axis=1) - tp              # 정답은 그 class인데 다른 class로 예측
    support = cm.sum(axis=1)              # class마다 정답 예제 수
    f1 = 2 * tp / (2 * tp + fp + fn)
    micro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
    print("precision", np.round(tp / (tp + fp), 3), "recall", np.round(tp / (tp + fn), 3))
    print("F1", np.round(f1, 3), "support", support)
    print(f"macro {f1.mean():.3f}, weighted {np.average(f1, weights=support):.3f}, "
          f"micro {micro:.3f}, accuracy {tp.sum() / cm.sum():.3f}")

# class 순서: 정상, 긁힘, 찍힘
report(np.array([[76, 3, 1], [3, 12, 0], [3, 1, 1]]))
report(np.array([[76, 3, 1], [3, 12, 0], [0, 1, 4]]))  # 찍힘을 3개 더 찾은 모델
```

```text
precision [0.927 0.75  0.5  ] recall [0.95 0.8  0.2 ]
F1 [0.938 0.774 0.286] support [80 15  5]
macro 0.666, weighted 0.881, micro 0.890, accuracy 0.890
precision [0.962 0.75  0.8  ] recall [0.95 0.8  0.8 ]
F1 [0.956 0.774 0.8  ] support [80 15  5]
macro 0.843, weighted 0.921, micro 0.920, accuracy 0.920
```

첫 모델의 세 줄이 손 계산과 같다.

![class 셋의 confusion matrix와 class별 F1, 세 가지 평균](../figures/03-07-three-class-f1.svg)

그림: 블록의 첫 모델이다. 대각선(파란 칸)이 맞힌 예제이고, macro는 찍힘의 낮은 F1을 다른 class와 똑같이 셈에 넣어 가장 낮다.

### 5.3 왜 다른 숫자가 나오나

micro는 accuracy와 같다. 예제마다 class가 하나뿐인 multi-class 문제에서 틀린 예제 하나는 예측한 class에서 FP 하나, 정답 class에서 FN 하나가 된다. 그래서 FP의 합과 FN의 합이 모두 틀린 예제 수 11이고, TP의 합은 맞힌 예제 수 89다. micro precision과 micro recall이 모두 $89/(89 + 11)$이 되어 accuracy와 같아진다. scikit-learn 문서도 multiclass에서 모든 label을 포함하면 micro 평균의 precision·recall·F가 모두 accuracy와 같다고 적는다 [@ScikitLearn2026b].

weighted는 support가 80인 정상이 대부분을 정해 micro와 비슷하다. macro는 찍힘의 0.286을 정상의 0.938과 똑같이 셈에 넣어 0.666으로 떨어진다. 둘째 모델은 찍힘 세 장을 더 찾았다. 예제 100개 가운데 3개가 바뀌어 accuracy와 micro는 0.890에서 0.920으로 0.03 올랐지만, macro는 0.666에서 0.843으로 0.177 올랐다. macro만 드문 class의 변화를 크게 드러낸다.

어느 쪽이 맞는지는 문제가 정한다. macro는 드문 class가 중요한 문제에서 그 class의 성능을 드러내는 방법이 될 수 있다 [@ScikitLearn2026b]. 반대로 모든 class가 똑같이 중요하다는 가정은 흔히 맞지 않아서, macro는 드문 class의 대개 낮은 성능을 지나치게 강조할 수 있다 [@ScikitLearn2026b]. macro는 class imbalance를 고려하지 않고 [@ScikitLearn2026c], weighted는 class가 정답 데이터에 나온 정도로 가중해 class imbalance를 반영한다 [@ScikitLearn2026b]. 찍힘 하나하나가 큰 손해라면 macro나 찍힘의 recall을 본다.

class별 recall을 macro 평균한 값에는 따로 이름이 있다. balanced accuracy는 class별 recall의 macro 평균이다 [@ScikitLearn2026b]. 이 예에서는 $(0.95 + 0.8 + 0.2)/3 = 0.65$로, accuracy 0.89보다 훨씬 낮다.

라이브러리의 보고서도 이 숫자들을 모아 보여 준다. scikit-learn의 `classification_report`는 class별 precision·recall·f1-score·support와 accuracy, macro avg, weighted avg를 보여 주는 텍스트 보고를 만든다 [@ScikitLearn2026b]. 그 표의 각 숫자가 무엇을 평균한 것인지는 이 절의 계산으로 읽는다.

> **표준과 관례** 「macro F1」을 계산하는 식이 두 가지 있다 [@Opitz2019]. 하나는 class마다 F1을 구해 산술 평균한다 [@Opitz2019]. 다른 하나는 class별 precision과 recall을 각각 산술 평균한 뒤 그 둘의 harmonic mean을 구한다 [@Opitz2019]. 두 계산은 드문 경우에만 같다고 볼 수 있고 [@Opitz2019], 결과의 차이가 0.5까지 날 수 있으며 [@Opitz2019], classifier의 순위를 바꿀 수도 있다 [@Opitz2019]. 이 장의 예에서 앞의 것은 0.666이다. 뒤의 것은 macro precision 0.726과 macro recall 0.65의 harmonic mean인 0.686이다. scikit-learn의 macro F는 앞의 것이다 [@ScikitLearn2026b]. 뒤의 것은 한쪽 class로 크게 치우친 classifier에 지나치게 너그러워 오해를 부를 만큼 높은 점수를 낼 수 있고, 이런 일은 데이터가 불균형할 때 일어나기 쉽다 [@Opitz2019]. Opitz와 Burst는 오류 유형의 distribution(분포)에 훨씬 robust한 앞의 것을 권하고 [@Opitz2019], 적어도 어느 식을 쓰는지 밝혀야 한다고 적는다 [@Opitz2019]. 예측에 한 번도 나오지 않은 class가 있으면 그 class의 precision은 분모가 0이다. scikit-learn에서 `zero_division`을 `np.nan`으로 두면 그런 값은 평균에서 빠진다 [@ScikitLearn2026c]. 채우는 방법에 따라 macro 값이 달라지므로 이것도 함께 적는다.

예제 하나에 label이 여럿 붙을 수 있는 multi-label classification(다중 라벨 분류)에서는 micro 평균이 나을 수 있다 [@ScikitLearn2026b]. 그런 문제에만 쓰는 samples 평균은 예제마다 정답 class 집합과 예측 class 집합으로 metric을 구해 평균한다 [@ScikitLearn2026b].

> **핵심** macro는 class를, weighted는 정답 예제 수를, micro는 예제 하나하나를 똑같이 센다. 예제마다 class가 하나인 multi-class 문제에서 micro F1은 accuracy와 같다.

## 6. 무엇을 보고할까

어떤 metric이 가장 의미 있는지는 모델과 task(과제), 실수의 종류마다 다른 비용, 데이터가 균형인지에 달렸다 [@Google2026d]. 모델을 평가하고 threshold를 고를 때 우선할 metric은 그 문제의 비용·이익·위험이 정한다 [@Google2026d]. 이 장의 내용을 보고 항목으로 묶으면 다음과 같다.

| 항목 | 적는 것 | 까닭 |
|---|---|---|
| positive class와 threshold | 무엇을 찾았고, 점수를 어디서 잘랐나 | precision·recall·F1은 threshold 하나에서 잰 값이다(§3) |
| 주 metric | FN이 비싸면 recall이나 $F_2$, FP가 비싸면 precision, 둘 다면 F1 | 비싼 실수를 숫자로 드러낸다(§2.2, §4.3) |
| accuracy와 baseline | accuracy를 쓰면 class 비율과 majority baseline을 함께 | class imbalance에서는 아무것도 배우지 않은 모델도 accuracy가 높다([3.6장 §6.3](03-06-evaluation-design.md#63-class-imbalance-언제나-정상이면-099), §1.3) |
| class별 표 | class마다 precision·recall·F1·support, 그리고 어느 평균인지 | 평균 하나는 드문 class를 감춘다. macro F1이면 계산법까지(§5) |
| test 크기와 흔들림 | support, 그리고 standard error(표준 오차)나 bootstrap(부트스트랩) 구간 | 예제가 적은 class의 값은 크게 흔들린다 |

class imbalance가 있으면 accuracy만 보고하지 않는다. F1은 precision과 recall의 중요도를 균형 있게 다루며, class-imbalanced 데이터에서는 accuracy보다 낫다 [@Google2026d]. 예제가 적은 class의 값은 특히 조심해서 읽는다. §5의 찍힘 recall 0.2는 다섯 장 가운데 한 장을 찾은 값이라, 한 장만 더 찾아도 0.4가 된다. 점수 하나의 흔들림은 [3.6장 §8](03-06-evaluation-design.md#8-점수는-얼마나-믿을-만한가)의 standard error와 bootstrap으로 잰다. bootstrap은 F1처럼 여러 단계를 거쳐 계산하는 metric에도 그대로 쓸 수 있다. threshold를 어디에 둘지 정하는 법은 [3.8장 §6](03-08-thresholds-curves.md#6-threshold-고르기)에서 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| classification metric precision과 부동소수점 precision | 이 장의 precision은 positive라고 한 예측 가운데 맞은 비율이다. [2.5장 §3.2](../part02-math-and-tools/02-05-pytorch-basics.md#32-dtype과-메모리)의 float32·bfloat16 같은 dtype(데이터 타입)이 숫자를 얼마나 정밀하게 담는지와 이름만 같다 |
| precision과 accuracy | precision은 positive 예측 가운데 맞은 비율이고, accuracy는 전체 예측 가운데 맞은 비율이다. 흠집 검사에서 precision은 0.667, accuracy는 0.97이었다(§1, §2) |
| recall과 specificity | recall은 실제 positive 가운데, specificity는 실제 negative 가운데 맞힌 비율이다. 흠집 검사에서 recall은 0.8, specificity는 0.979였다(§2.3) |
| micro F1과 accuracy | 예제마다 class가 하나인 multi-class 문제에서 모든 class를 넣은 micro F1은 accuracy와 같다. binary 문제에서 positive class 하나로 계산한 F1은 accuracy와 다르다. 흠집 검사의 F1은 0.727, accuracy는 0.97이었다(§4, §5) |
| positive와 「좋은 결과」 | positive class는 찾으려는 쪽이다. 흠집·종양·스팸처럼 바라지 않는 쪽일 때가 많다(§1.2) |
| F1과 산술 평균 | F1은 harmonic mean이라 낮은 쪽에 끌린다. precision 1, recall 0.01이면 산술 평균 0.505, F1 0.0198이다(§4.2) |

## 정리

- confusion matrix는 정답과 예측으로 예제를 나눠 센 표다. positive class를 정하면 TP·FP·FN·TN이 생기고, 이 책은 행을 정답, 열을 예측으로 둔다. 행과 열에 무엇을 두는지는 문헌마다 다르므로 축부터 확인한다.
- precision은 $TP/(TP + FP)$, recall은 $TP/(TP + FN)$이다. 흠집 1000장에서 accuracy는 0.97이었지만 precision 0.667과 recall 0.8이 두 실수를 따로 드러냈다. recall은 sensitivity·TPR, precision은 PPV라고도 부른다.
- threshold를 올리면 TP가 늘 수 없어 recall은 그대로이거나 준다. precision은 대개 오르지만, 예제 10개에서 0.5에서 0.7로 올리자 0.6에서 0.333으로 내려갔다. precision과 recall이 반대로 움직이는 까닭은 threshold 하나가 FP와 FN을 함께 정하기 때문이다.
- F1은 precision과 recall의 harmonic mean $2PR/(P + R)$이고 낮은 쪽에 끌린다. $F_\beta$는 recall을 precision보다 $\beta$배 무겁게 본다. 교과서·라이브러리·평가 대회가 같은 식을 F-score·F-measure·F1 score로 부른다. TN을 쓰지 않는다.
- class가 여럿이면 class마다 binary 문제로 나눠 F1을 구한다. macro는 class별 F1의 평균, weighted는 support로 가중한 평균, micro는 칸을 모두 더한 계산이다. 드문 class 하나가 macro만 크게 움직였고, micro F1은 accuracy와 같았다.
- 보고할 때는 positive class와 threshold, 비용에 맞는 주 metric, class별 표와 평균의 종류, support와 흔들림을 함께 적는다.

## 확인 문제

1. 메일 2000통 가운데 스팸이 200통이다. 필터가 180통을 스팸이라고 했고, 그중 150통이 실제 스팸이었다. 스팸을 positive class로 두고 TP·FP·FN·TN을 채운 뒤 accuracy·precision·recall·F1을 구하라. 언제나 「스팸 아님」이라고 답하는 baseline의 accuracy와도 비교하라.
2. threshold를 올렸더니 precision이 내려가는 예를 예제 3개로 만들어라. 그 예에서 recall이 늘 수 없는 까닭도 설명하라.
3. class A·B·C의 support가 60·30·10이고, confusion matrix의 행(정답)이 A $[55, 4, 1]$, B $[5, 24, 1]$, C $[4, 2, 4]$다. 열은 A·B·C 순서의 예측이다. class별 F1과 macro F1, micro F1을 구하라.
4. 동료가 「새 모델의 F1이 0.9다」라고 보고했다. 이 숫자를 믿기 전에 더 물어야 할 것을 네 가지 이상 들어라.

<details>
<summary>답</summary>

1. TP는 150, FP는 $180 - 150 = 30$, FN은 $200 - 150 = 50$, TN은 $2000 - 150 - 30 - 50 = 1770$이다. accuracy는 $(150 + 1770)/2000 = 0.96$, precision은 $150/180 \approx 0.833$, recall은 $150/200 = 0.75$다. F1은 $300/(300 + 30 + 50) = 300/380 \approx 0.789$다. 언제나 「스팸 아님」이면 accuracy가 $1800/2000 = 0.9$이므로 0.96은 baseline보다 0.06 높다. 정상 메일을 스팸으로 막는 30통이 비싸면 precision을, 놓친 스팸 50통이 비싸면 recall을 주로 본다.
2. 점수가 0.9인 정상, 0.6인 흠집, 0.3인 정상이 있다고 하자. threshold 0.5에서는 0.9와 0.6을 흠집이라 해 TP 1, FP 1이라 precision이 0.5다. threshold 0.7에서는 0.9만 흠집이라 해 TP 0, FP 1이라 precision이 0이다. 점수가 높은 정상이 끝까지 남고 흠집이 먼저 빠졌기 때문이다. threshold를 올리면 흠집이라고 하는 예제는 낮은 threshold 때의 일부뿐이라 TP가 늘 수 없고, recall의 분모인 실제 흠집 수는 그대로라 recall은 늘 수 없다. 이 예에서 recall은 1에서 0으로 줄었다(§3.3).
3. 열 합은 A 64, B 30, C 6이다. A는 TP 55, FP 9, FN 5라 F1이 $110/124 \approx 0.887$이다. B는 TP 24, FP 6, FN 6이라 $48/60 = 0.8$이다. C는 TP 4, FP 2, FN 6이라 $8/16 = 0.5$다. macro F1은 $(0.887 + 0.8 + 0.5)/3 \approx 0.729$다. micro F1은 TP의 합 83, FP의 합과 FN의 합이 각각 17이라 다음과 같고, accuracy와 같다.

    $$\frac{2 \times 83}{2 \times 83 + 17 + 17} = 0.83$$

    weighted F1은 약 0.822다.

4. 다음을 묻는다. positive class가 무엇인가. threshold는 얼마이고 어떻게 골랐나. precision과 recall은 각각 얼마인가. F1이 0.9여도 둘이 0.9 근처인지, 한쪽이 훨씬 낮은지 모른다. class가 여럿이면 macro·micro·weighted 가운데 무엇이고, macro라면 어느 식인가. class 비율과 baseline은 얼마인가. test set(테스트 세트)은 몇 개이고 class마다 support는 얼마이며, 구간은 얼마나 넓은가. 비용이 비대칭이면 F1 대신 $F_\beta$나 recall을 봐야 하지 않는가.

</details>

## 더 읽을거리

- [@Goodfellow2016] 11.1절은 드문 사건 검출에서 accuracy가 왜 부족한지, precision·recall과 threshold의 맞바꿈, F-score를 짧게 정리한다
- [@ScikitLearn2026b] User Guide의 「Metrics and scoring」. confusion matrix의 행과 열, precision·recall·F-measure의 정의, macro·micro·weighted·samples 평균과 `classification_report`의 예를 보인다
- [@ScikitLearn2026c] `f1_score`와 `precision_recall_fscore_support`의 API 문서. `average`와 `zero_division` 인자가 0으로 나누는 경우를 어떻게 다루는지 적는다
- [@Google2026d] Machine Learning Crash Course의 classification 절. threshold와 confusion matrix, accuracy·recall·FPR·precision·F1, 문제의 비용에 맞춰 metric을 고르는 법을 다룬다
- [@Chinchor1992] MUC-4 정보 추출 평가의 metric 보고. recall·precision을 하나로 합치는 F-measure와 $\beta$의 뜻을 적는다
- [@Opitz2019] macro F1을 계산하는 두 식이 어떻게 다르고 언제 크게 갈리는지를 보인다
- [@MaierHein2024] 영상 분석 평가 metric의 권고. 같은 metric의 여러 이름, TN이 없는 object detection의 metric, Dice와 F1의 관계를 정리한다
