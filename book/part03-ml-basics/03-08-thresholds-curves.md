# 3.8 threshold와 곡선: PR·ROC·AUC

> **수준** L2 · **선수** [3.7 confusion matrix·precision·recall·F1](03-07-precision-recall-f1.md) · **이 장의 질문** 점수 문턱을 바꾸면 지표는 어떻게 변하나? PR 곡선과 ROC 곡선은 언제 쓰나?

## 한눈에

- classifier(분류기)의 점수를 class(클래스)로 바꾸는 decision threshold(임곗값)를 점수마다 하나씩 두고 위에서부터 내려 보면, true positive(TP, 참 양성)와 false positive(FP, 거짓 양성)는 줄지 않는다. 그래서 recall(재현율)과 false positive rate(FPR, 거짓 양성률)는 한 방향으로만 움직이고, precision(정밀도)은 오르내린다.
- threshold마다 (recall, precision)을 찍은 것이 precision-recall curve(PR curve, 정밀도-재현율 곡선)다. recall이 늘어난 폭마다 그 자리의 precision을 곱해 더한 값이 average precision(AP, 평균 정밀도)이고, 흠집 검사 예제 10개(흠집 4장, 정상 6장)에서 0.692였다.
- FPR을 가로축, recall을 세로축에 둔 것이 receiver operating characteristic curve(ROC curve, ROC 곡선)다. 그 아래 넓이인 area under the ROC curve(AUC, 곡선 아래 넓이)는 무작위로 고른 positive 하나가 negative 하나보다 높은 점수를 받을 확률이다. 예제 10개에서는 흠집·정상 24쌍 가운데 흠집 점수가 더 높은 쌍이 18쌍이라 AUC가 $18/24 = 0.75$였다.
- negative만 10배로 늘린 실험에서 AUC는 0.873에서 0.865로 거의 그대로였고, AP는 0.861에서 0.493으로 내려갔다. FPR은 negative 가운데의 비율이지만 precision에는 FP의 개수가 그대로 들어가기 때문이다.
- AP와 AUC는 threshold를 정하지 않고 점수의 순서를 잰 값이고, F1 score(F1 점수)는 threshold 하나에서 잰 값이다. 배포하려면 threshold 하나를 정해야 한다. 두 실수의 비용을 알고 점수가 calibration(보정)된 확률이면 $c_{FP}/(c_{FP} + c_{FN})$을 쓰고($c_{FP}$는 FP 하나의 비용, $c_{FN}$은 positive를 놓치는 false negative(FN, 거짓 음성) 하나의 비용), 그렇지 않으면 validation set(검증 세트)에서 비용이나 제약을 직접 재어 고른다.

## 1. 점수와 threshold

[3.7장 §3.1](03-07-precision-recall-f1.md#31-점수와-threshold)에서 classifier는 class를 바로 내지 않고 점수를 내며, 점수가 threshold보다 높으면 positive class(양성 클래스)로, 낮으면 negative class(음성 클래스)로 정한다고 했다. Google의 용어집은 decision threshold를 classification threshold의 다른 이름으로 둔다 [@Google2026]. 이 책은 줄여서 threshold라 쓴다.

scikit-learn 문서는 classification(분류)을 두 부분으로 나누는 것이 가장 좋다고 적는다 [@ScikitLearn2026e]. class 확률을 예측하도록 모델을 학습하는 통계 문제와, 그 확률로 구체적인 행동을 정하는 결정 문제다 [@ScikitLearn2026e]. threshold는 뒤쪽, 결정 문제에 속한다.

### 1.1 0.5는 관례다

scikit-learn의 binary classification(이진 분류) 모델은 고정 규칙으로 class를 예측한다. `predict_proba`가 낸 conditional probability(조건부 확률)가 0.5보다 크거나, decision score가 0보다 크면 positive다 [@ScikitLearn2026e]. decision score는 `decision_function`이 내는 점수다 [@ScikitLearn2026e]. [2.3장 §8.4](../part02-math-and-tools/02-03-probability-statistics.md#84-class가-둘이면-sigmoid)의 logit(로짓)처럼 확률이 아닌 실수 점수다. 점수가 logit이라면 sigmoid(시그모이드) $\sigma$가 $\sigma(0) = 0.5$이므로, 점수를 0에서 자르는 것이 sigmoid로 바꾼 확률을 0.5에서 자르는 것과 같다. 같은 문서는 이 규칙이 기본 동작으로는 그럴듯해 보여도 대부분의 쓰임에서 이상적이지 않다고 적는다 [@ScikitLearn2026e]. 한 종류의 실수가 더 비싸거나 class가 불균형하면 0.5가 좋은 선택이 아니라는 것은 [3.7장 §3.4](03-07-precision-recall-f1.md#34-양-끝)에서 보았다. 두 경우가 threshold를 고르는 식과 어떻게 이어지는지는 §6.1에서 본다.

0.5를 「positive일 가능성이 반」으로 읽을 수 있는 것은 점수가 calibration되어 있을 때다. [2.3장 §9.2](../part02-math-and-tools/02-03-probability-statistics.md#92-calibration-09라고-하면-90-맞나)에서 본 대로, calibration은 모델이 0.8이라고 한 예측 100개 가운데 80개쯤이 실제로 맞는 성질이다. 점수가 확률이 아닐 수도 있다. ROC curve를 계산하는 scikit-learn의 함수는 positive class의 확률 추정도, threshold를 거치지 않은 decision score도 점수로 받는다 [@ScikitLearn2026b]. decision score면 「0.5」라는 숫자 자체가 뜻을 잃는다. §6.1에서 0.5가 맞는 조건을 식으로 다시 본다.

### 1.2 이 장의 세는 규칙

점수가 threshold와 똑같을 때의 처리는 구현마다 다르다는 것을 [3.7장 §3.1](03-07-precision-recall-f1.md#31-점수와-threshold)에서 보았다. 이 장은 threshold를 예제의 점수 위에 하나씩 두고, 점수가 threshold 이상이면 positive로 센다. scikit-learn의 `roc_curve`도 i번째 threshold에서 점수가 그 값 이상인 예측으로 FPR과 true positive rate(TPR, 참 양성률)를 계산한다 [@ScikitLearn2026f]. 3.7장의 `score > t`와 부등호가 다르지만, threshold를 점수 위에 놓으면 「그 점수까지 positive로 넣는다」는 뜻이 되어 표를 읽기 쉽다.

> **핵심** threshold는 학습이 끝난 뒤 사람이 정하는 값이다. 모델의 점수는 그대로 두고, 어디서 자를지만 정한다.

## 2. threshold를 모두 훑기

### 2.1 정렬하고 위에서부터 센다

[3.7장 §3.2](03-07-precision-recall-f1.md#32-threshold-세-값)의 사진 10장을 그대로 쓴다. 흠집 4장의 점수는 0.9, 0.6, 0.55, 0.4이고, 정상 6장의 점수는 0.8, 0.75, 0.35, 0.2, 0.1, 0.05다. 흠집이 positive class다. 3.7장은 threshold 세 값만 보았다. 이번에는 점수를 높은 순서로 늘어놓고, threshold를 맨 위 점수부터 하나씩 내린다.

threshold를 점수 하나만큼 내리면 예제 하나가 positive 쪽으로 새로 들어온다. 그 예제가 흠집이면 TP가 1 늘고, 정상이면 FP가 1 는다. 빠지는 예제는 없다. 그래서 threshold를 내리는 동안 TP와 FP는 줄지 않는다. 표의 FN과 true negative(TN, 참 음성)는 아직 positive 쪽으로 들어오지 않은 흠집과 정상의 수다.

| threshold | 들어온 예제 | TP | FP | FN | TN | precision | recall | FPR |
|---|---|---|---|---|---|---|---|---|
| 0.9 | 흠집 | 1 | 0 | 3 | 6 | 1.000 | 0.25 | 0.000 |
| 0.8 | 정상 | 1 | 1 | 3 | 5 | 0.500 | 0.25 | 0.167 |
| 0.75 | 정상 | 1 | 2 | 3 | 4 | 0.333 | 0.25 | 0.333 |
| 0.6 | 흠집 | 2 | 2 | 2 | 4 | 0.500 | 0.50 | 0.333 |
| 0.55 | 흠집 | 3 | 2 | 1 | 4 | 0.600 | 0.75 | 0.333 |
| 0.4 | 흠집 | 4 | 2 | 0 | 4 | 0.667 | 1.00 | 0.333 |
| 0.35 | 정상 | 4 | 3 | 0 | 3 | 0.571 | 1.00 | 0.500 |
| 0.2 | 정상 | 4 | 4 | 0 | 2 | 0.500 | 1.00 | 0.667 |
| 0.1 | 정상 | 4 | 5 | 0 | 1 | 0.444 | 1.00 | 0.833 |
| 0.05 | 정상 | 4 | 6 | 0 | 0 | 0.400 | 1.00 | 1.000 |

3.7장의 threshold 0.3·0.5·0.7은 이 표의 0.35·0.55·0.75 줄과 같은 예측이다. 10개 점수 가운데 0.3·0.5·0.7과 같은 것이 없어서, 3.7장의 `score > t`로 세든 이 장처럼 `score >= t`로 세든 결과가 같다.

recall은 $TP/4$이고 FPR은 $FP/6$이다. 분모가 실제 흠집 수와 실제 정상 수로 threshold와 상관없이 그대로이고 분자는 줄지 않으니, 두 값은 threshold를 내리는 동안 줄지 않는다. 표에서 recall은 0.25에서 1로, FPR은 0에서 1로 한 방향으로만 움직인다.

precision은 다르다. $TP/(TP + FP)$의 분자와 분모가 함께 바뀌기 때문이다. 흠집이 들어오면 precision은 내려가지 않고, 정상이 들어오면 올라가지 않는다. 표에서는 1에서 0.5, 0.333으로 떨어졌다가 0.667까지 오른 뒤 다시 0.4로 내려간다. 맨 아래 줄은 모두 흠집이라고 한 경우라 precision이 흠집의 비율 $4/10 = 0.4$다. 맨 위 0.9보다 높은 threshold에서는 positive 예측이 없어 precision이 정해지지 않는다. 이 경우를 다루는 법은 [3.7장 §3.4](03-07-precision-recall-f1.md#34-양-끝)의 상자에 있다.

### 2.2 동점은 한 번에 넘어간다

두 예제의 점수가 같으면 둘을 가르는 threshold가 없다. threshold를 그 점수에 두면 둘이 함께 positive가 되고, 그보다 조금 높이면 둘 다 negative다. 그래서 threshold의 후보는 서로 다른 점수 값의 수만큼이다. scikit-learn의 `precision_recall_curve`도 threshold의 수가 서로 다른 점수 값의 수인 `len(np.unique(y_score))`라고 적는다 [@ScikitLearn2026f]. 동점인 예제가 positive와 negative에 걸쳐 있으면 TP와 FP가 한 걸음에 함께 는다. §4.3에서 이 걸음이 ROC curve에 어떤 모양을 남기는지 본다.

### 2.3 정렬 한 번과 누적합

threshold마다 모든 점수를 다시 비교하면, 예제가 $m$개일 때 threshold $m$개에 비교 $m$번씩이 든다. 정렬하면 한 번에 끝난다. 점수가 높은 순서로 늘어놓은 뒤 정답을 위에서부터 누적해 더하면, $k$번째 자리의 누적합이 위에서 $k$개를 positive라 할 때의 TP다. FP는 정상을 누적해 더한 값이다. [2.5장 §2.1](../part02-math-and-tools/02-05-pytorch-basics.md#21-반복문-대신-배열-연산)의 vectorization(벡터화)대로 반복문 없이 배열 연산으로 쓴다.

`np.argsort`는 배열을 정렬하는 인덱스를 돌려주고, `stable=True`이면 같은 값끼리의 원래 순서를 지킨다 [@NumPy2026]. `np.cumsum`은 원소의 누적합을 돌려준다 [@NumPy2026]. 출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. 이 장의 다른 블록도 같은 환경에서 돌렸다.

```python
import numpy as np

score = np.array([0.9, 0.8, 0.75, 0.6, 0.55, 0.4, 0.35, 0.2, 0.1, 0.05])  # 흠집 점수
y = np.array([1, 0, 0, 1, 1, 1, 0, 0, 0, 0])                              # 1 = 흠집
order = np.argsort(-score, stable=True)   # 점수가 높은 순서
s, t = score[order], y[order]
tp, fp = np.cumsum(t), np.cumsum(1 - t)     # 위에서 k개를 흠집이라 할 때의 TP·FP
last = np.r_[s[1:] != s[:-1], True]         # 같은 점수의 마지막 자리에서만 끊는다
n_pos, n_neg = t.sum(), len(t) - t.sum()    # 흠집 수, 정상 수
for th, a, b in zip(s[last], tp[last], fp[last]):
    print(f"threshold {th:.2f}: TP {a} FP {b} FN {n_pos - a} TN {n_neg - b}, "
          f"precision {a / (a + b):.3f}, recall {a / n_pos:.2f}, FPR {b / n_neg:.3f}")
```

```text
threshold 0.90: TP 1 FP 0 FN 3 TN 6, precision 1.000, recall 0.25, FPR 0.000
threshold 0.80: TP 1 FP 1 FN 3 TN 5, precision 0.500, recall 0.25, FPR 0.167
threshold 0.75: TP 1 FP 2 FN 3 TN 4, precision 0.333, recall 0.25, FPR 0.333
threshold 0.60: TP 2 FP 2 FN 2 TN 4, precision 0.500, recall 0.50, FPR 0.333
threshold 0.55: TP 3 FP 2 FN 1 TN 4, precision 0.600, recall 0.75, FPR 0.333
threshold 0.40: TP 4 FP 2 FN 0 TN 4, precision 0.667, recall 1.00, FPR 0.333
threshold 0.35: TP 4 FP 3 FN 0 TN 3, precision 0.571, recall 1.00, FPR 0.500
threshold 0.20: TP 4 FP 4 FN 0 TN 2, precision 0.500, recall 1.00, FPR 0.667
threshold 0.10: TP 4 FP 5 FN 0 TN 1, precision 0.444, recall 1.00, FPR 0.833
threshold 0.05: TP 4 FP 6 FN 0 TN 0, precision 0.400, recall 1.00, FPR 1.000
```

손으로 센 표와 같다. `np.r_[…]`는 값과 배열을 차례로 이어 붙여 배열 하나를 만든다. `last`는 다음 자리의 점수가 지금과 다를 때만 `True`다. 같은 점수가 여럿이면 그 묶음의 마지막 자리에서만 threshold를 끊어, 동점이 한 걸음에 함께 들어가게 한다. 이 예제에는 동점이 없어 열 자리가 모두 `True`다.

> **핵심** threshold를 내리면 예제가 positive 쪽으로 들어오기만 한다. 그래서 TP·FP와 recall·FPR은 줄지 않고, 분자와 분모가 함께 바뀌는 precision만 오르내린다.

## 3. PR curve와 average precision

### 3.1 PR curve

§2의 표에서 threshold마다 (recall, precision)을 점으로 찍고, 가로축에 recall, 세로축에 precision을 두면 PR curve가 된다 [@Google2026e]. precision과 recall을 쓸 때는 이렇게 그리는 것이 흔하다 [@Goodfellow2016]. threshold 하나를 정했을 때 모델이 놓이는 곡선 위의 점을 operating point(동작점)라 부른다. scikit-learn 문서도 PR curve의 점들을 operating point라 부른다 [@ScikitLearn2026f].

![예제 10개의 ROC curve와 PR curve](../figures/03-08-pr-roc-steps.svg)

그림: 왼쪽은 §4의 ROC curve, 오른쪽은 PR curve다. PR curve의 점은 §2 표의 열 줄이고, 주황 직사각형 넷의 넓이를 더한 값이 §3.2의 AP다. 회색 점선은 무작위 baseline(기준선)이다.

PR curve는 들쭉날쭉하다. §2.1에서 본 대로 precision이 정상이 들어오면 떨어지고 흠집이 들어오면 다시 오르기 때문이다. recall 0.25에서 점이 셋 쌓인 것은 정상 0.8과 0.75가 들어오는 동안 recall은 그대로이고 precision만 1, 0.5, 0.333으로 떨어졌기 때문이다.

무작위 classifier의 precision은 positive 비율 $\pi$이고, PR 평면의 baseline은 class 비율에 따라 높이가 달라지는 수평선이다 [@Flach2015]. 이 예제에서는 $\pi = 0.4$다. 점수를 보지 않고 무작위로 positive를 고르면 고른 것 가운데 흠집의 비율이 평균적으로 전체의 흠집 비율과 같기 때문이다. PR curve는 이 수평선보다 얼마나 위에 있는지로 읽는다.

### 3.2 average precision

PR curve를 숫자 하나로 줄이는 방법 가운데 이 책이 쓰는 것은 scikit-learn의 정의다. AP는 각 threshold에서 얻은 precision을 평균하되, 직전 threshold에서 recall이 늘어난 양만큼 비중을 주어 평균한 값이다 [@ScikitLearn2026f].

$$\mathrm{AP} = \sum_n (R_n - R_{n-1})\, P_n$$

$n$은 threshold를 높은 쪽부터 센 순번, $R_n$과 $P_n$은 $n$번째 threshold의 recall과 precision이고, $R_0 = 0$이다. recall이 늘지 않은 threshold는 $R_n - R_{n-1} = 0$이라 더해지지 않는다.

예제 10개에서 recall은 threshold 0.9, 0.6, 0.55, 0.4에서 0.25씩 는다. 그 자리의 precision은 1, 0.5, 0.6, 0.667이다. 정상 0.8과 0.75가 들어온 자리는 recall이 늘지 않아 빠진다.

$$\mathrm{AP} = 0.25 \times \left(1 + \tfrac{1}{2} + \tfrac{3}{5} + \tfrac{2}{3}\right) = \tfrac{83}{120} \approx 0.692$$

그림의 주황 직사각형 넷이 이 네 항이다. 폭은 recall이 늘어난 0.25, 높이는 그 자리의 precision이다. 동점이 없으면 recall은 흠집 하나가 들어올 때마다 $1/4$씩 늘므로, AP는 흠집 하나하나가 들어오는 순간의 precision을 평균한 값이다. 흠집이 점수 순서의 위쪽에 몰려 있을수록 그 순간의 precision이 높아 AP가 커진다.

AP는 0과 1 사이 값이고 클수록 좋다 [@ScikitLearn2026b]. 무작위로 예측하면 AP는 positive 예제의 비율이 된다 [@ScikitLearn2026b]. 같은 계산을 코드로 하고, 같은 점들을 직선으로 이어 사다리꼴로 잰 넓이와 비교한다.

```python
import numpy as np

score = np.array([0.9, 0.8, 0.75, 0.6, 0.55, 0.4, 0.35, 0.2, 0.1, 0.05])
y = np.array([1, 0, 0, 1, 1, 1, 0, 0, 0, 0])
order = np.argsort(-score, stable=True)
s, t = score[order], y[order]
last = np.r_[s[1:] != s[:-1], True]
tp, fp = np.cumsum(t)[last], np.cumsum(1 - t)[last]
recall, precision = tp / t.sum(), tp / (tp + fp)
ap = np.sum(np.diff(np.r_[0, recall]) * precision)         # Σ (R_n − R_(n−1)) P_n
trap = np.trapezoid(np.r_[1, precision], np.r_[0, recall])  # 점 사이를 직선으로 이은 넓이
print(f"AP {ap:.4f}, 사다리꼴 넓이 {trap:.4f}, positive 비율 {t.mean():.1f}")
```

```text
AP 0.6917, 사다리꼴 넓이 0.6500, positive 비율 0.4
```

AP는 손 계산 $83/120$과 같다. `np.diff(np.r_[0, recall])`이 $R_n - R_{n-1}$이다. 사다리꼴 넓이는 scikit-learn의 `precision_recall_curve`처럼 recall 0, precision 1인 점에서 시작해 [@ScikitLearn2026f] 이웃한 점을 직선으로 이었다. 같은 점들인데 넓이가 0.650으로 AP와 다르다. recall 0.25에서 0.5로 가는 구간을 보면, AP는 오른쪽 끝의 precision 0.5를 높이로 쓰고 사다리꼴은 0.333에서 0.5로 오르는 직선 아래를 잰다.

> **표준과 관례** 「PR curve 아래 넓이」는 문헌마다 계산이 다르다. scikit-learn의 AP는 보간하지 않는 위의 합이다 [@ScikitLearn2026f]. 같은 문서는 선형 보간을 쓰는 사다리꼴 넓이와 AP가 다르며, 사다리꼴 넓이는 지나치게 낙관적일 수 있다고 적는다 [@ScikitLearn2026f]. 위의 예에서는 사다리꼴 넓이가 AP보다 낮았지만, 어느 쪽이든 두 숫자를 서로 바꿔 쓸 수는 없다. PR curve를 보간해 AP를 계산하는 변형도 있으며, scikit-learn은 그 변형을 구현하지 않는다 [@ScikitLearn2026b]. Google의 용어집은 PR AUC를 여러 threshold의 점을 찍어 얻은 「보간한」 PR curve 아래 넓이로 정의한다 [@Google2026]. Goodfellow 등은 PR curve 아래의 전체 넓이를 보고할 수 있다고만 적는다 [@Goodfellow2016]. PR 평면에서 직선 보간이 맞지 않는 까닭도 있다. 두 operating point A와 B를 섞는다는 것은 예제마다 확률 $\lambda$로 A의 예측을, 나머지 경우에는 B의 예측을 쓰는 것이다 [@Flach2015]. 이렇게 섞은 confusion matrix(혼동 행렬)에서 recall은 $\lambda$의 비율대로 두 recall 사이를 움직인다. 그러나 precision은 두 점에서 positive로 예측한 예제의 비율이 같을 때만 두 precision에 같은 $\lambda$와 $1 - \lambda$를 곱해 더한 linear combination(선형 결합)이 되고, 한 모델의 서로 다른 threshold는 그럴 수 없다 [@Flach2015]. 섞은 점은 대개 PR 평면에서 두 점을 잇는 직선 위에 오지 않는다. 그래서 논문의 「PR AUC」나 「AP」를 읽을 때는 보간했는지, 사다리꼴인지, 위의 합인지를 먼저 확인한다. object detection(객체 검출)에서 쓰는 AP와 mean average precision(mAP)은 [6.6장](../part06-computer-vision/06-06-detection-evaluation.md#3-detection의-ap)에서 따로 본다.

## 4. ROC curve와 AUC

### 4.1 ROC curve

[3.7장 §2.3](03-07-precision-recall-f1.md#23-같은-비율의-다른-이름)에서 recall의 다른 이름이 TPR이고, FPR이 $FP/(FP + TN)$이라고 했다. 모든 threshold에서 TPR과 FPR을 계산해 TPR을 FPR에 대해 그린 것이 ROC curve다 [@Google2026e]. FPR이 가로축이다 [@Google2026]. receiver operating characteristic이라는 긴 이름은 2차 세계대전의 레이더 탐지에서 남은 것이다 [@Google2026e].

§2의 표를 위에서부터 따라가면 그림의 왼쪽 계단이 된다. threshold가 모든 점수보다 높으면 positive가 없으니 점 (0, 0)에서 시작한다. 흠집이 들어오면 TPR이 $1/4$만큼 올라가 위로 한 칸, 정상이 들어오면 FPR이 $1/6$만큼 늘어 오른쪽으로 한 칸 간다. 모두 positive라 하면 (1, 1)에서 끝난다. 이 예제의 계단은 위로 한 칸, 오른쪽으로 두 칸, 위로 세 칸, 오른쪽으로 네 칸이다.

어떤 threshold에서 TPR 1, FPR 0인 완벽한 모델은 점 (0, 1)을 지난다 [@Google2026e]. 비교의 baseline은 대각선이다. 확률 $p$로 positive를 고르는 무작위 classifier는 기대 TPR이 $p$, 기대 FPR도 $p$라 ROC 평면의 점 $(p, p)$에 놓이고, 그래서 대각선이 학습 없이 얻는 무작위 성능의 선이다 [@Flach2015]. ROC의 baseline은 class 비율에 따라 바뀌지 않는다 [@Flach2015]. PR 평면의 baseline 높이가 positive 비율에 따라 바뀌는 것과 다르다.

ROC 평면에서는 두 operating point 사이의 직선 위 점도 얻을 수 있다. 두 threshold A와 B 가운데 하나를 적절한 비율로 무작위로 고르면 TPR과 FPR이 두 점의 linear combination이 되기 때문이다 [@Flach2015]. §3.2의 상자에서 본 대로 PR 평면에서는 이것이 성립하지 않는다.

### 4.2 AUC는 맞힌 쌍의 비율이다

ROC curve 아래의 넓이를 AUC라 하고, 곡선의 정보를 숫자 하나로 요약한다 [@ScikitLearn2026b]. 무작위로 고른 positive 예제 하나와 negative 예제 하나를 주었을 때 모델이 positive를 더 높게 순위 매길 확률이 AUC다 [@Google2026e]. 이 뜻에서 AUC는 예제를 점수로 매긴 순서가 얼마나 좋은지를 재는 값이다 [@Flach2015].

예제 10개에서 손으로 센다. 흠집 하나와 정상 하나로 쌍을 만들면 $4 \times 6 = 24$쌍이다. 흠집 0.9는 정상 6장 모두보다 높다. 흠집 0.6, 0.55, 0.4는 각각 정상 0.35, 0.2, 0.1, 0.05의 4장보다 높고 0.8과 0.75보다 낮다. 흠집이 더 높은 쌍은 $6 + 4 + 4 + 4 = 18$이다.

$$\mathrm{AUC} = \frac{18}{24} = 0.75$$

계단 아래 넓이로 재어도 0.75다. 넓이와 쌍의 비율이 같은 까닭은 계단을 오른쪽으로 한 칸 갈 때마다 보인다. 정상 하나가 들어오는 그 칸의 폭은 $1/6$이고, 높이는 그때까지 들어온 흠집의 비율, 곧 그 정상보다 점수가 높은 흠집의 비율이다. 칸마다 「이 정상을 이긴 흠집의 비율」에 $1/6$을 곱해 더하니, 모든 쌍 가운데 흠집이 이긴 쌍의 비율이 된다. 이 예제에서 정상 0.8과 0.75의 칸은 높이 $1/4$, 나머지 네 칸은 높이 1이라 $\frac{1}{6}(2 \times \frac{1}{4} + 4 \times 1) = 0.75$다.

AUC가 1이면 모든 positive가 모든 negative보다 높다. 한 변이 1인 정사각형이 곡선 아래에 들어가는 완벽한 모델의 AUC가 1.0이다 [@Google2026e]. 무작위 결과를 내는 모델의 AUC는 0이 아니라 0.5다 [@Google2026].

### 4.3 동점은 1/2로 센다

동점이 있으면 쌍 하나가 이기지도 지지도 않는다. 정상 0.35를 0.4로 바꿔 흠집 0.4와 동점을 만들어 본다. threshold 0.4에서 두 예제가 함께 들어오므로 ROC curve는 위로 한 칸, 오른쪽으로 한 칸을 따로 가지 않고 점 $(1/3, 3/4)$에서 $(1/2, 1)$로 비스듬히 간다. 흠집이 먼저 들어온 경우와 정상이 먼저 들어온 경우의 넓이 차이는 폭 $1/6$, 높이 $1/4$의 직사각형이고, 비스듬한 선은 그 절반만 넓이에 넣는다. 쌍으로 보면 흠집 0.4와 정상 0.4의 쌍 하나를 $1/2$로 센 것과 같다.

$$\mathrm{AUC} = \frac{17 + \frac{1}{2}}{24} = \frac{35}{48} \approx 0.729$$

이긴 쌍은 흠집 0.9의 6쌍, 0.6과 0.55의 4쌍씩, 0.4의 3쌍(정상 0.2, 0.1, 0.05)으로 17이고 동점이 하나다. 코드로 두 계산을 비교한다. `np.trapezoid`는 합성 사다리꼴 규칙으로 적분하고, 가로축 값을 주면 정렬하지 않고 주어진 순서대로 적분한다 [@NumPy2026]. FPR은 threshold를 내리는 순서로 줄지 않으니 그대로 넘기면 된다. `np.trapezoid`는 NumPy 2.0.0에서 생겼다 [@NumPy2026].

```python
import numpy as np

def auc_pairs(pos, neg):                    # positive·negative 쌍을 모두 센다
    d = pos[:, None] - neg[None, :]         # 점수 차, shape (positive 수, negative 수)
    return (np.sum(d > 0) + 0.5 * np.sum(d == 0)) / d.size

pos = np.array([0.9, 0.6, 0.55, 0.4])
neg = np.array([0.8, 0.75, 0.4, 0.2, 0.1, 0.05])  # 정상 0.35를 0.4로 바꿔 동점을 만들었다
score, y = np.r_[pos, neg], np.r_[np.ones(4), np.zeros(6)]
order = np.argsort(-score, stable=True)
s, t = score[order], y[order]
last = np.r_[s[1:] != s[:-1], True]
tpr = np.r_[0, np.cumsum(t)[last] / 4]      # (0, 0)에서 시작한다
fpr = np.r_[0, np.cumsum(1 - t)[last] / 6]
print(f"쌍 세기 {auc_pairs(pos, neg):.4f}, 사다리꼴 넓이 {np.trapezoid(tpr, fpr):.4f}")
print(f"log 점수 {auc_pairs(np.log(pos), np.log(neg)):.4f}, "
      f"세제곱 점수 {auc_pairs(pos**3, neg**3):.4f}")
```

```text
쌍 세기 0.7292, 사다리꼴 넓이 0.7292
log 점수 0.7292, 세제곱 점수 0.7292
```

첫 줄의 두 값이 손 계산 $35/48$과 같다. 동점을 $1/2$로 센 쌍 세기와, 동점에서 비스듬히 지나는 ROC curve 아래의 사다리꼴 넓이가 같은 값이다. `pos[:, None] - neg[None, :]`는 [2.1장 §5.3](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#53-broadcasting)의 broadcasting(브로드캐스팅)으로 shape `(4, 6)`의 점수 차 표를 한 번에 만든다. 쌍 세기는 positive 수 곱하기 negative 수만큼의 표를 만드므로 예제가 많으면 메모리가 커진다. 그때는 §2.3처럼 정렬한 뒤 사다리꼴로 잰다.

### 4.4 AUC는 순서만 본다

둘째 줄은 점수에 log와 세제곱을 씌운 결과다. 두 함수는 0보다 큰 수의 크기 순서를 바꾸지 않는다. 쌍 세기는 두 점수 가운데 어느 쪽이 큰지만 보므로, 순서를 지키는 변환을 씌워도 AUC는 그대로다. AUC는 설정한 threshold 값을 무시하고 가능한 모든 threshold를 고려한다 [@Google2026]. scikit-learn 문서의 예에서도 같은 logistic regression(로지스틱 회귀) 모델의 확률 추정으로 잰 AUC와 decision score로 잰 AUC가 모두 0.99로 표시된다 [@ScikitLearn2026b]. decision score가 logit이고 확률이 그 sigmoid라면, sigmoid는 순서를 바꾸지 않으므로 두 AUC는 같아야 한다.

그래서 AUC는 calibration과 무관하다. 예제 10개의 점수를 모두 절반으로 줄이면 확률로서의 뜻은 달라지지만 AUC는 0.75 그대로다. AUC가 높아도 점수를 확률로 읽어도 된다는 뜻은 아니며, calibration은 [2.3장 §9.3](../part02-math-and-tools/02-03-probability-statistics.md#93-calibration을-재는-법)의 방법으로 따로 잰다.

AUC가 0.5보다 낮은 모델은 무작위보다 나쁘다 [@Google2026e]. 쌍 세기로 보면 positive보다 negative에 높은 점수를 주는 쌍이 더 많은 것이니, 순서가 뒤집혀 있다. 점수의 부호를 바꾸면 이긴 쌍과 진 쌍이 서로 바뀌어 AUC가 $1 - \mathrm{AUC}$가 된다. Google의 자료도 무작위보다 자주 틀린 class에 넣는 binary classifier는 예측을 뒤집으면 다시 학습하지 않고도 무작위보다 나아진다고 적는다 [@Google2026e]. AUC가 0.5보다 훨씬 낮으면 label(라벨)이나 점수의 방향이 뒤바뀌지 않았는지부터 확인한다.

> **핵심** AUC는 무작위 positive 하나가 무작위 negative 하나보다 높은 점수를 받을 확률이다. 동점 쌍은 $1/2$로 세며, 이것이 ROC curve 아래의 사다리꼴 넓이와 같다. 점수의 순서만 보므로 threshold와 calibration에 상관없다.

## 5. 언제 무엇을 보나

### 5.1 negative만 10배로 늘려 본다

두 곡선이 class 비율에 어떻게 반응하는지 실험으로 본다. 점수를 합성한다. positive 200개의 점수는 평균 1.5, negative의 점수는 평균 0인 normal distribution(정규 분포)에서 뽑고, standard deviation(표준편차)은 둘 다 1이다. negative는 2000개를 뽑아, 앞의 200개만 쓴 경우와 2000개를 모두 쓴 경우를 비교한다. 모델의 실력, 곧 점수의 distribution(분포)은 그대로 두고 negative의 수만 10배로 늘린 것이다. 비교를 위해 threshold 1.0 하나에서의 값도 함께 낸다.

```python
import numpy as np

def auc_ap(score, y):
    t = y[np.argsort(-score, stable=True)]     # 연속 점수라 동점이 없다
    tp, fp = np.cumsum(t), np.cumsum(1 - t)
    auc = np.trapezoid(np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]])
    ap = np.mean((tp / (tp + fp))[t == 1])       # positive 자리마다 recall이 1/(positive 수)씩 는다
    return auc, ap

rng = np.random.default_rng(0)
pos, neg = rng.normal(1.5, 1, 200), rng.normal(0, 1, 2000)  # positive 점수 평균이 1.5 높다
for n in (200, 2000):                                       # negative 1배와 10배
    score, y = np.r_[pos, neg[:n]], np.r_[np.ones(200), np.zeros(n)]
    auc, ap = auc_ap(score, y)
    tp, fp = np.sum(pos >= 1.0), np.sum(neg[:n] >= 1.0)    # threshold 1.0 하나에서
    print(f"negative {n}: AUC {auc:.3f}, AP {ap:.3f} | threshold 1.0: "
          f"recall {tp / 200:.3f}, FPR {fp / n:.3f}, FP {fp}, precision {tp / (tp + fp):.3f}")
```

```text
negative 200: AUC 0.873, AP 0.861 | threshold 1.0: recall 0.700, FPR 0.135, FP 27, precision 0.838
negative 2000: AUC 0.865, AP 0.493 | threshold 1.0: recall 0.700, FPR 0.154, FP 308, precision 0.312
```

`auc_ap`의 AP는 §3.2의 식을 동점이 없는 경우로 줄인 것이다. positive가 하나 들어올 때마다 recall이 $1/200$씩 느니, 그 자리들의 precision을 평균하면 된다.

![negative를 10배로 늘렸을 때의 ROC curve와 PR curve](../figures/03-08-negative-10x.svg)

그림: 왼쪽 ROC curve는 두 선이 거의 겹친다. 오른쪽 PR curve는 negative가 10배가 되자 아래로 내려갔고, 무작위 baseline(회색 점선)도 positive 비율 0.5에서 0.091로 내려갔다.

AUC는 0.873에서 0.865로 거의 그대로였고, AP는 0.861에서 0.493으로 내려갔다. seed(시드)를 0~4로 바꿔 같은 실험을 다섯 번 돌리고 다섯 값의 평균과 standard deviation(`np.std`, `ddof=0`)을 내면, negative를 10배로 늘릴 때 AUC의 변화는 평균 −0.005(standard deviation 0.013), AP의 변화는 평균 −0.391(standard deviation 0.044)이었다.

### 5.2 식으로 읽는다

threshold 1.0의 값을 보면 까닭이 보인다. recall은 두 경우 모두 0.700이다. positive가 그대로이니 TPR은 바뀌지 않는다. FPR은 0.135와 0.154로 비슷하다. FP가 27개에서 308개로 늘었지만 FPR의 분모인 negative의 수도 200개에서 2000개로 늘었기 때문이다. 같은 distribution에서 뽑은 negative를 늘리면 그 가운데 threshold를 넘는 비율은 표본에 따른 흔들림 안에서 그대로다. TPR과 FPR이 모두 그대로이니 ROC curve와 AUC도 그대로에 가깝다.

precision은 0.838에서 0.312로 떨어졌다. $TP/(TP + FP)$에서 TP는 140개 그대로인데 FP가 27개에서 308개로 늘었다. precision에는 negative의 비율이 아니라 FP의 개수가 들어가므로, negative가 많아지면 같은 모델, 같은 threshold에서도 precision이 내려간다. threshold마다 이 일이 일어나니 PR curve 전체와 AP가 내려간다. 무작위 baseline도 positive 비율 $200/400 = 0.5$에서 $200/2200 \approx 0.091$로 내려갔다. 무작위 점수를 seed 0~4로 다섯 번 뽑아 같은 계산을 해 보면, AP는 negative 200개에서 평균 0.520(standard deviation 0.016), 2000개에서 평균 0.100(standard deviation 0.007)으로 각 positive 비율 근처였다.

어느 곡선이 맞는지가 아니라, 두 곡선이 서로 다른 질문에 답한다. ROC curve는 「negative 가운데 몇 %를 잘못 잡나」를 묻고, PR curve는 「잡은 것 가운데 몇 %가 진짜인가」를 묻는다. positive와 negative의 수가 정해진 한 데이터에서는 두 곡선이 같은 confusion matrix들에서 나오므로 서로 일대일로 대응한다 [@Flach2015]. 다만 ROC curve의 점을 PR curve의 점으로 옮기려면 class 비율을 알아야 한다. $n_+$·$n_-$를 positive·negative 예제의 수라 하면 precision이 다음과 같기 때문이다.

$$\mathrm{precision} = \frac{TPR \cdot n_+}{TPR \cdot n_+ + FPR \cdot n_-}$$

그래서 §5.1처럼 negative의 수가 바뀌면 거의 같은 ROC curve가 다른 PR curve가 된다.

어느 질문이 중요한지는 문제가 정한다. negative가 지나치게 많은 정보 검색이나 추천 시스템 같은 분야에서는 TN을 아예 무시하고 FPR 대신 precision을 metric(평가 지표)으로 쓰는 것이 좋은 해법이라는 견해가 있다 [@Flach2015]. Google의 자료는 class가 대략 균형이면 ROC curve와 AUC가 모델 비교에 잘 맞고, 불균형이면 PR curve와 그 넓이가 더 나은 비교를 줄 수 있다고 권한다 [@Google2026e]. 흠집이 드문 검사에서 검사원이 다시 보는 사진 가운데 실제 흠집이 몇 장인지가 중요하면, 그 숫자는 precision이고 PR curve에 보인다.

class가 여럿이면 [3.7장 §5.1](03-07-precision-recall-f1.md#51-class마다-binary-문제로-나눈다)처럼 class마다 그 class를 positive, 나머지 전체를 negative로 나눠 계산한다. 이 방식을 one-vs-rest라 한다 [@ScikitLearn2026b]. one-vs-rest AUC는 class마다 나머지 전체에 대한 AUC를 구해 평균한다 [@ScikitLearn2026b]. AP도 class마다 one-vs-rest로 계산해 평균하거나 그대로 둔다 [@ScikitLearn2026b]. 다만 class imbalance(클래스 불균형)가 각 「나머지」 묶음의 구성을 바꾸므로, one-vs-rest AUC는 [3.7장 §5.2](03-07-precision-recall-f1.md#52-세-가지-평균)의 macro average(매크로 평균)로 평균해도 class imbalance에 민감하다 [@ScikitLearn2026f].

### 5.3 순서의 품질과 threshold 하나의 값

AP와 AUC는 threshold를 정하지 않은 값이다. 모든 threshold를 훑어 점수의 순서가 얼마나 좋은지를 잰다. 반대로 [3.7장 §4](03-07-precision-recall-f1.md#4-f1)의 F1이나 precision·recall은 threshold 하나에서 잰 값이다. accuracy(정확도)·precision·recall 같은 metric은 모두 threshold 하나에서 계산한 것이라, 모든 threshold에 걸친 모델 품질을 보려면 다른 도구가 필요하다 [@Google2026e]. 그래서 한 모델의 AP와 다른 모델의 F1을 나란히 놓고 비교하지 않는다. object detection의 AP와 F1을 비교할 때도 같은 문제가 생기며 [6.6장](../part06-computer-vision/06-06-detection-evaluation.md#5-ap와-f1)에서 다시 본다.

순서가 좋다고 배포할 준비가 된 것은 아니다. AUC가 1.0인 스팸 classifier라도 각 메일을 실제로 어느 class로 정할지는 고른 threshold에 달려 있다 [@Google2026e]. 곡선 전체보다 특정 구간이 중요할 때도 있다. 큰 FPR을 견딜 수 없는 응용에서는 scikit-learn `roc_auc_score`의 `max_fpr` 인자로 FPR이 그 한계 이하인 구간만 요약할 수 있다 [@ScikitLearn2026b].

> **핵심** negative만 늘리면 FPR은 비율이라 그대로이고 precision은 FP의 개수가 늘어 내려간다. 그래서 AUC는 거의 그대로, AP는 내려간다. AP와 AUC는 순서의 품질이고 F1은 threshold 하나의 값이므로 서로 비교하지 않는다.

## 6. threshold 고르기

threshold만 바꾼 classifier는 `predict_proba`의 출력이 같으므로 ROC curve와 PR curve도 같고, class 예측만 달라진다 [@ScikitLearn2026e]. 그래서 threshold는 모델을 다시 학습하지 않고 학습이 끝난 뒤에 고를 수 있다 [@ScikitLearn2026e]. 고르는 기준은 비용과 제약 두 가지다.

### 6.1 비용과 calibration된 확률이 있을 때

Bishop은 실수마다 loss(손실)를 정해 matrix(행렬)로 늘어놓은 loss matrix를 쓴다. 원소 $L_{kj}$는 참 class가 $C_k$인 입력을 $C_j$로 배정할 때의 손실이다 [@Bishop2006]. 행이 참 class, 열이 배정한 class다 [@Bishop2006]. 기대 손실을 최소로 하는 결정 규칙은 새 입력 $\mathbf{x}$마다 다음 값이 가장 작은 class $j$에 배정하는 것이다 [@Bishop2006].

$$\sum_k L_{kj}\, p(C_k \mid \mathbf{x})$$

$p(C_k \mid \mathbf{x})$는 입력 $\mathbf{x}$를 본 뒤 그 입력이 class $C_k$일 conditional probability이고, 이것을 posterior probability(사후 확률)라 한다. binary classification에 넣어 본다. 맞히면 손실이 0, negative를 positive로 잡으면(FP) $c_{FP}$, positive를 놓치면(FN) $c_{FN}$이다. $q = p(\text{positive} \mid \mathbf{x})$라 하면 두 선택의 기대 손실은 다음과 같다.

- positive라고 하면, 틀리는 경우는 실제로 negative일 때뿐이라 기대 손실이 $c_{FP}(1 - q)$다.
- negative라고 하면, 틀리는 경우는 실제로 positive일 때뿐이라 기대 손실이 $c_{FN}\,q$다.

positive라고 하는 쪽의 기대 손실이 더 작을 조건을 풀면 다음 threshold가 나온다.

$$c_{FP}(1 - q) < c_{FN}\,q \iff q > \frac{c_{FP}}{c_{FP} + c_{FN}}$$

두 비용이 같으면 threshold가 $1/2$이다. 0.5라는 관례는 두 실수의 비용이 같고 $q$가 참 확률일 때의 답이다. 흠집을 놓치는 비용이 잘못 잡는 비용의 9배라면 threshold는 $1/(1 + 9) = 0.1$이다. $q = 0.1$에서 두 기대 손실이 $1 \times 0.9$와 $9 \times 0.1$로 같고, 그보다 크면 positive 쪽이 작다. Bishop의 암 진단 예처럼 건강한 환자를 암으로 진단하는 손실이 1, 암 환자를 건강하다고 진단하는 손실이 1000이면 [@Bishop2006] threshold는 $1/1001 \approx 0.001$이다.

이 식은 $q$가 참 posterior probability라는 전제에 서 있다. 점수가 calibration되어 있지 않으면 식이 주는 threshold가 비용을 최소로 한다는 보장이 없다. scikit-learn의 예제도 모델이 calibration되어 있고 데이터가 대표성 있고 충분히 크면 이론상 threshold를 조정하지 않고 식으로 정할 수 있다고 적는다 [@ScikitLearn2026e]. posterior probability가 있으면 좋은 점이 하나 더 있다. 비용이 바뀌어도 결정 기준만 고치면 된다 [@Bishop2006]. 반대로 점수나 확률 없이 입력을 class로 바로 내는 함수만 있으면, 비용이 바뀔 때 학습 데이터로 돌아가 문제를 다시 풀어야 한다 [@Bishop2006]. 이 장의 classifier처럼 점수를 내는 모델은 그렇지 않다. 점수가 calibration되어 있지 않아도 모델은 그대로 두고, §6.2처럼 validation set에서 threshold만 다시 고르면 된다.

이 식에는 class 비율이 따로 없다. §1.1에서 class가 불균형하면 0.5가 좋은 선택이 아니라고 했는데, 비율은 $q$ 안에 이미 들어 있다. Bishop은 posterior probability가 각 class의 비율에 비례한다고 적는다 [@Bishop2006]. 그래서 같은 입력이라도 positive가 드문 데이터에서는 calibration된 $q$가 더 작게 나오고, threshold에 비율을 다시 넣지 않는다. 비용으로 threshold를 정할 때 불균형이 따로 문제가 되는 것은 $q$가 모델을 쓸 곳의 class 비율을 담지 못할 때다. 예를 들어 점수가 calibration되어 있지 않거나, 학습 데이터의 class 비율이 쓸 곳과 다를 때다. Bishop은 class마다 같은 수를 뽑아 맞춘 데이터로 posterior probability를 학습했다면, 그 확률을 학습 데이터의 class 비율로 나누고 모델을 쓸 곳의 class 비율을 곱한 뒤 합이 1이 되게 다시 맞추라고 적는다 [@Bishop2006].

### 6.2 비용을 validation set에서 직접 잴 때

점수를 확률로 믿기 어려우면 threshold마다 실제 비용을 세어 가장 작은 곳을 고른다. FP 하나의 비용을 1, FN 하나를 9로 두고 §2의 표에서 FP + 9 × FN을 계산한다.

| threshold | 0.9 | 0.6 | 0.55 | 0.4 | 0.35 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|---|---|---|---|
| FP | 0 | 2 | 2 | 2 | 3 | 4 | 5 | 6 |
| FN | 3 | 2 | 1 | 0 | 0 | 0 | 0 | 0 |
| 비용 | 27 | 20 | 11 | 2 | 3 | 4 | 5 | 6 |

threshold 0.8과 0.75의 비용은 28과 29다. 비용이 가장 작은 threshold는 0.4로, 비용이 2다. §6.1의 식이 주는 0.1에서는 세는 규칙에 따라 값이 갈린다. 식은 $q > 0.1$이라 점수가 0.1인 정상을 negative로 두어 FP 4, 비용 4다. 이 장의 규칙(점수가 threshold 이상)으로 세면 그 정상까지 positive라 비용 5다. $q = 0.1$에서는 두 기대 손실이 같으니 어느 쪽으로 넣어도 식의 뜻에는 어긋나지 않는다. 이 예제의 점수가 calibration된 확률이라는 근거는 없고 예제도 10개뿐이어서, 식의 답과 직접 센 답이 다르다.

라이브러리도 이 방식을 쓴다. scikit-learn의 `TunedThresholdClassifierCV`는 내부 cross-validation(교차 검증)으로 주어진 metric을 최대로 하는 threshold를 고른다 [@ScikitLearn2026e]. scikit-learn의 신용 평가 예제는 나쁜 신용을 좋은 신용으로 잘못 예측하는 비용을 반대 실수의 평균 5배로 둔다 [@ScikitLearn2026e]. 그 비용으로 정한 metric이 가장 높은 threshold는 0.5보다 훨씬 낮았고, 조정한 모델은 precision이 크게 낮아진 대신 recall이 훨씬 높았다 [@ScikitLearn2026e].

### 6.3 제약이 있을 때

비용을 숫자로 정하기 어려우면 제약을 정한다. 「흠집은 95% 이상 찾아야 한다」면 recall이 0.95 이상인 threshold 가운데 precision이 가장 높은 것을 고른다. §2의 표에서 recall이 0.95 이상인 threshold는 0.4 이하의 다섯 개이고, precision은 0.667, 0.571, 0.5, 0.444, 0.4다. threshold 0.4를 고르고, 그때 precision은 0.667이다. 반대로 「흠집이라고 한 것의 90% 이상이 진짜여야 한다」면 precision 0.9 이상인 threshold는 0.9 하나뿐이고 recall은 0.25다. 제약을 정하면 PR curve나 ROC curve 위에서 operating point 하나를 고르는 일이 된다.

Google의 자료는 ROC curve에서 점 (0, 1)에 가장 가까운 점들이 그 모델의 가장 좋은 threshold 범위이고, 실제로 고를 threshold는 그 쓰임에서 어느 metric이 중요한지에 달려 있다고 적는다 [@Google2026e]. FP가 매우 비싸면 TPR이 줄더라도 FPR이 낮은 threshold를, FN이 비싸면 TPR이 가장 큰 threshold를 고르는 것이 맞을 수 있다 [@Google2026e].

### 6.4 어느 데이터에서 고르나

threshold도 고르는 값이므로 [3.4장 §1](03-04-data-splits.md#1-셋의-역할)의 규칙을 따른다. classifier를 학습한 데이터로 threshold까지 조정하면 overfitting(과적합) 위험이 있으므로 그렇게 하지 않는다 [@ScikitLearn2026e]. 이미 학습된 classifier가 있으면 새 validation set에서 threshold만 찾는다 [@ScikitLearn2026e]. scikit-learn의 `TunedThresholdClassifierCV`는 기본으로 5-fold stratified cross-validation으로 threshold를 조정한다 [@ScikitLearn2026e]. 고른 threshold의 validation 점수는 [3.4장 §2](03-04-data-splits.md#2-고르면-점수가-부풀려진다)에서 본 대로 부풀려져 있으므로, 보고할 성능은 test set(테스트 세트)에서 그 threshold로 다시 잰다.

배포한 뒤에도 끝이 아니다. §5에서 보았듯 positive의 비율이 바뀌면 같은 threshold에서도 precision이 바뀐다. 운영 중에 class 비율이나 입력의 distribution이 달라지면 threshold를 다시 고르며, 이 일은 13.6장에서 본다.

> **핵심** 비용을 알고 점수가 calibration된 확률이면 threshold는 $c_{FP}/(c_{FP} + c_{FN})$이다. 그렇지 않으면 validation set에서 비용이나 제약을 threshold마다 직접 재어 고르고, test set에서 다시 잰다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| ROC AUC와 AP | AUC는 TPR과 FPR로 그린 곡선의 넓이이고 무작위 기준이 0.5다. AP는 precision과 recall로 계산하고 무작위 기준이 positive 비율이다. negative만 10배로 늘리자 AUC는 0.873에서 0.865, AP는 0.861에서 0.493이 되었다(§5) |
| classification의 AP와 object detection의 AP·mAP | 이 장의 AP는 예제마다 정답이 하나인 classification에서 threshold를 훑어 계산한다. 이름이 같은 object detection의 AP·mAP는 [6.6장](../part06-computer-vision/06-06-detection-evaluation.md#3-detection의-ap)에서 따로 본다 |
| FPR과 1 − precision | FPR은 실제 negative 가운데 positive로 잡은 비율 $FP/(FP + TN)$이고, 1 − precision은 positive라고 한 것 가운데 틀린 비율 $FP/(TP + FP)$다. 예제 10개의 threshold 0.55에서 FPR은 $2/6 \approx 0.333$, 1 − precision은 $2/5 = 0.4$다 |
| threshold와 모델의 parameter | weight(가중치)·bias(편향) 같은 parameter(파라미터)는 학습이 정하고, threshold는 학습이 끝난 뒤 사람이 정한다. threshold를 바꿔도 모델의 점수와 ROC·PR curve는 그대로이고 class 예측만 바뀐다(§6). 학습을 시작하기 전에 정하는 hyperparameter(하이퍼파라미터)와도 다르다([3.1장 §4](03-01-model-loss-optimization.md#4-parameter와-hyperparameter)). 다만 validation set으로 고르는 점은 같다(§6.4) |
| AP·AUC와 F1 | AP·AUC는 모든 threshold를 훑은 순서의 품질이고, F1은 threshold 하나에서 잰 값이다. 둘을 나란히 비교하지 않는다(§5.3) |
| AUC 0.5와 accuracy 0.5 | AUC 0.5는 class 비율과 상관없이 순서가 무작위 수준이라는 뜻이다. 모든 예제에 같은 점수를 주면 모든 쌍이 동점이라 AUC가 0.5다. accuracy는 class 비율에 따라 무작위 수준이 달라서, negative가 91%면 모두 negative라고만 해도 0.91이 된다 |

## 정리

- threshold를 점수 위에 하나씩 두고 내리면 예제가 positive 쪽으로 들어오기만 한다. TP·FP와 recall·FPR은 줄지 않고, precision만 오르내린다. 점수를 한 번 정렬하고 누적합을 구하면 모든 threshold의 confusion matrix가 한 번에 나온다. 동점은 한 걸음에 함께 들어간다.
- PR curve는 threshold마다의 (recall, precision)이다. 이 책의 AP는 scikit-learn의 정의 $\sum_n (R_n - R_{n-1}) P_n$으로, 예제 10개에서 $83/120 \approx 0.692$였다. 무작위 기준은 positive 비율이다. PR curve 아래의 넓이는 보간·사다리꼴·위의 합으로 문헌마다 다르게 계산하므로 어느 것인지 밝힌다.
- ROC curve는 FPR에 대한 TPR이고, 대각선이 무작위다. AUC는 무작위 positive가 무작위 negative보다 높은 점수를 받을 확률이며, 예제 10개에서 $18/24 = 0.75$였다. 동점을 $1/2$로 센 쌍의 비율이 사다리꼴 넓이와 같다. 순서만 보므로 순서를 지키는 변환과 calibration에 상관없다.
- negative만 10배로 늘리면 FPR은 비율이라 거의 그대로이고, precision은 FP의 개수가 늘어 내려간다. 실험에서 AUC는 0.873에서 0.865, AP는 0.861에서 0.493이 되었다. 두 곡선은 서로 다른 질문에 답하며, 잡은 것 가운데 진짜의 비율이 중요하면 PR curve를 본다.
- AP·AUC는 threshold를 정하지 않은 순서의 품질이고, F1은 threshold 하나의 값이다. 배포에는 threshold 하나가 필요하다. 비용을 알고 점수가 calibration된 확률이면 $c_{FP}/(c_{FP} + c_{FN})$을, 그렇지 않으면 validation set에서 비용이나 제약을 직접 재어 고른다.

## 확인 문제

1. 흠집 3장의 점수가 0.8, 0.5, 0.3이고 정상 3장의 점수가 0.6, 0.3, 0.1이다. threshold를 서로 다른 점수마다 두고 점수가 threshold 이상이면 흠집으로 세어, threshold마다 TP·FP·precision·recall·FPR을 구하라. 쌍을 세어 AUC를 구하고 AP도 구하라.
2. 같은 모델, 같은 distribution의 test set에 정상 예제만 세 배로 늘렸다. ROC curve와 PR curve 가운데 어느 쪽이 크게 바뀌고, 무작위 baseline은 각각 어떻게 되는가? 까닭을 FPR과 precision의 식으로 설명하라.
3. 흠집을 놓치는 비용이 정상을 잘못 잡는 비용의 4배다. 점수가 calibration된 확률이라면 threshold를 얼마로 두어야 하는가? 점수가 calibration되어 있지 않다면 어떻게 고르는가?
4. validation set에서 AUC가 0.95인 모델을 배포했는데, 배포 뒤 positive라고 한 것 가운데 실제 positive가 적다는 불만이 들어왔다. AUC가 높은데도 이런 일이 생길 수 있는 까닭을 둘 이상 들고, 무엇을 다시 볼지 적어라.

<details>
<summary>답</summary>

1. threshold는 0.8, 0.6, 0.5, 0.3, 0.1의 다섯 개다. 0.3에서는 흠집 0.3과 정상 0.3이 함께 들어온다.

    | threshold | TP | FP | precision | recall | FPR |
    |---|---|---|---|---|---|
    | 0.8 | 1 | 0 | 1 | 1/3 | 0 |
    | 0.6 | 1 | 1 | 1/2 | 1/3 | 1/3 |
    | 0.5 | 2 | 1 | 2/3 | 2/3 | 1/3 |
    | 0.3 | 3 | 2 | 3/5 | 1 | 2/3 |
    | 0.1 | 3 | 3 | 1/2 | 1 | 1 |

    쌍은 9개다. 흠집 0.8은 3쌍을 모두 이기고, 0.5는 정상 0.3과 0.1을 이겨 2쌍, 0.3은 정상 0.1을 이기고 정상 0.3과 동점이라 1.5쌍이다. AUC는 $6.5/9 = 13/18 \approx 0.722$다. 다음 ROC 점들로 사다리꼴 넓이를 재도 $13/18$이다.

    $$(0, 0),\ (0, 1/3),\ (1/3, 1/3),\ (1/3, 2/3),\ (2/3, 1),\ (1, 1)$$

    AP는 recall이 1/3씩 느는 threshold 0.8, 0.5, 0.3의 precision으로 계산한다.

    $$\mathrm{AP} = \tfrac{1}{3}\left(1 + \tfrac{2}{3} + \tfrac{3}{5}\right) = \tfrac{34}{45} \approx 0.756$$

2. PR curve가 크게 내려간다. TPR은 positive만으로 계산하므로 그대로다. FPR $FP/(FP + TN)$은 같은 distribution에서 negative를 늘리면 FP와 분모가 함께 늘어 거의 그대로다. 그래서 ROC curve와 AUC는 표본에 따른 흔들림 안에서 그대로다. precision $TP/(TP + FP)$는 TP가 그대로인데 FP의 개수가 약 세 배가 되어 내려가고, PR curve와 AP가 내려간다. ROC의 무작위 baseline은 대각선 그대로이고, PR의 무작위 baseline은 positive 비율이라 낮아진다(§5).
3. $c_{FP} = 1$, $c_{FN} = 4$로 두면 threshold는 $1/(1 + 4) = 0.2$다. 확률이 0.2보다 크면 흠집이라 한다. $q = 0.2$에서 두 기대 손실이 $1 \times 0.8$과 $4 \times 0.2$로 같다. 점수가 calibration되어 있지 않으면 이 식을 믿을 수 없으므로, validation set에서 threshold마다 FP + 4 × FN을 세어 가장 작은 곳을 고르고 test set에서 다시 잰다(§6.1, §6.2).
4. AUC는 순서의 품질이라 threshold를 보지 않고, TPR과 FPR이 각각 positive와 negative 안의 비율이라 class 비율에도 거의 흔들리지 않는다(§5.2). 첫째, 고른 threshold가 precision이 낮은 operating point일 수 있다. 둘째, 배포 데이터에서 positive가 validation set보다 드물면, 같은 threshold와 같은 FPR이어도 FP의 개수가 늘어 precision이 내려간다(§5). 셋째, 입력의 distribution이 바뀌어 점수의 순서나 calibration 자체가 달라졌을 수 있다. 배포 데이터의 class 비율에서 PR curve와 그 threshold의 precision을 다시 보고, 필요하면 비용이나 제약에 맞춰 threshold를 다시 고른다.

</details>

## 더 읽을거리

- [@Google2026e] Machine Learning Crash Course의 ROC·AUC 절. ROC curve를 그리는 법, AUC의 확률 해석, 비용에 따라 threshold를 고르는 법, 불균형할 때의 PR curve를 그림으로 설명한다
- [@ScikitLearn2026e] scikit-learn User Guide의 decision threshold 조정 절과 비용 민감 예제. 확률 예측과 결정을 나누는 관점, 학습 뒤 threshold 조정, 내부 cross-validation을 다룬다
- [@ScikitLearn2026f] `roc_curve`·`precision_recall_curve`·`average_precision_score`·`roc_auc_score`의 API 문서. threshold를 세는 규칙, AP의 정의와 보간하지 않는 까닭, multi-class AUC의 인자를 적는다
- [@Flach2015] §1·§2는 ROC 평면과 PR 평면의 성질을 비교한다. 무작위 baseline, 직선 보간이 되는가, 곡선 아래의 넓이가 무엇을 뜻하는지를 짧게 정리한다
- [@Bishop2006] §1.5는 loss matrix와 기대 손실을 최소로 하는 결정 규칙을 다룬다. 비용 기반 threshold의 출발점이다
