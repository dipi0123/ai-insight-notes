# 3.4 데이터 나누기: train·dev·test

> **수준** L2 · **선수** [3.1 학습이란: 모델·loss·optimization](03-01-model-loss-optimization.md) · **이 장의 질문** 데이터를 왜 셋으로 나누나? validation과 dev는 같은 말인가? 데이터 누수란 무엇인가?

## 한눈에

- 데이터는 겹치지 않는 셋으로 나눈다. training set(학습 세트)으로 parameter(파라미터)를 학습하고, validation set(검증 세트)으로 hyperparameter(하이퍼파라미터)와 모델을 고르고, test set(테스트 세트)으로 고르기를 마친 뒤 점수를 보고한다.
- 고르는 데 쓴 데이터의 점수는 부풀려진다. 참 accuracy(정확도)가 모두 0.5인 「모델」 20개를 test 예제 200개로 재서 최고점을 고르면, 그 점수는 seed(시드) 1000개 평균 0.561이었고 새 데이터에서는 0.501이었다. 그래서 고르는 집합과 보고하는 집합을 따로 둔다.
- dev set(development set)은 validation set과 같은 역할의 다른 이름이다. 이름보다 그 집합으로 무엇을 정했는지가 점수의 뜻을 정한다.
- 무작위로 섞어 나누는 것이 기본이고, 드문 class(클래스)가 있으면 stratified split(층화 분할), 같은 사람·제품의 예제가 여럿이면 group 단위, 미래를 예측하면 시간 순서로 나눈다. 데이터가 적으면 cross-validation(교차 검증)으로 test set을 뺀 모든 예제를 평가에 한 번씩 쓴다.
- data leakage(데이터 누수)는 예측할 때 쓸 수 없는 정보가 모델을 만드는 데 들어가는 것이다. 전체 데이터로 feature(특징)를 고르면 label(라벨)과 무관한 feature로도 accuracy 0.85가 나왔다. 먼저 나누고, 데이터에서 값을 구하는 단계는 모두 training set으로만 한다.

## 1. 셋의 역할

[1.3장 §2.4](../part01-big-picture/01-03-model-lifecycle.md#24-학습-데이터로-weight를-정한다)에서 test set과 validation set을 정의했고, [3.1장 §4.2](03-01-model-loss-optimization.md#42-왜-학습-데이터로-고르지-않나)에서 hyperparameter를 학습 데이터로 고르면 안 되는 까닭을 보았다. 이 장은 셋이 각각 무엇을 정하는지, 왜 셋이어야 하는지, 어떻게 나누는지를 본다.

training set은 모델을 학습하는 데 쓰는 dataset(데이터셋)의 부분집합이다 [@Google2026]. 전통적으로 dataset의 예제를 training set, validation set, test set 셋으로 나누고, 예제 하나는 이 가운데 한 곳에만 속해야 한다 [@Google2026].

![training set, validation set, test set과 각 집합이 정하는 것](../figures/03-04-three-splits.svg)

그림: 데이터 전체를 겹치지 않게 셋으로 나눈 예. 비율 64%·16%·20%는 §4의 80%·20% 관례를 두 번 쓴 한 예일 뿐이다. 아래 칸은 각 집합이 정하는 것과 보는 횟수다.

| 집합 | 정하는 것 | 몇 번 보나 | 그 점수가 말하는 것 |
|---|---|---|---|
| training set | parameter인 weight(가중치)와 bias(편향)의 값 | 학습하는 내내 | 학습이 직접 줄인 값이라 새 데이터의 성능보다 좋게 나온다 |
| validation set | hyperparameter, 모델 구조, 어느 checkpoint(체크포인트)를 쓸지 | 고르는 동안 여러 번 | 고르는 데 쓰였으므로 여전히 좋게 나온다. 다만 training set의 점수보다는 덜하다 |
| test set | 아무것도 정하지 않는다 | 고르기를 마친 뒤 마지막에 | 새 데이터에서 낼 성능의 가장 덜 치우친 어림 |

validation set은 학습된 모델을 처음 평가하는 부분집합이고, 보통 test set으로 평가하기 전에 validation set으로 여러 번 평가한다 [@Google2026]. validation set은 hyperparameter를 「학습」하는 데 쓰이므로 validation set의 error는 새 데이터의 error를 낮게 어림한다 [@Goodfellow2016]. 다만 낮게 어림하는 정도는 보통 training error(학습 오차)보다 작다 [@Goodfellow2016]. hyperparameter 고르기가 다 끝난 뒤에 test set으로 새 데이터의 error를 어림한다 [@Goodfellow2016]. test set은 학습과 간접적으로만 이어지므로 test loss(손실)는 training loss나 validation loss보다 덜 치우친 지표다 [@Google2026].

본 적 없는 데이터가 왜 필요한지는 [3.1장 §2.4](03-01-model-loss-optimization.md#24-진짜-목표와-계산할-수-있는-목표)의 risk(위험)로 설명된다. 학습이 줄이는 것은 training set의 평균 loss이고, 바라는 것은 앞으로 만날 입력에서의 loss다. 새 입력에서의 error의 expectation(기댓값)을 generalization error(일반화 오차)라 하고, 이 expectation은 시스템이 실제로 만날 것으로 예상하는 입력의 distribution(분포)에 대해 취한다 [@Goodfellow2016]. generalization error는 보통 training set과 따로 모은 test set의 성능으로 어림한다 [@Goodfellow2016]. generalization(일반화)과 overfitting(과적합)의 원리는 [3.5장](03-05-overfitting-generalization.md)에서 본다.

test set의 점수가 실제 입력의 성능을 어림하려면 가정이 하나 필요하다. 각 dataset의 예제가 서로 independent(독립)하고, training set과 test set이 같은 distribution에서 뽑혔다는 [independent and identically distributed(i.i.d., 독립 동일 분포) 가정](../part02-math-and-tools/02-03-probability-statistics.md#5-conditional-probability와-independence)이다 [@Goodfellow2016]. 여기에 더해 그 distribution이 배포 뒤 만날 입력의 distribution이어야 test 점수가 실제 성능을 말한다. generalization error의 expectation을 실제로 만날 입력에 대해 취하기 때문이다. 배포 입력의 distribution이 달라지는 [distribution shift(분포 변화)](../part01-big-picture/01-03-model-lifecycle.md#22-데이터-수집-서비스에서-만날-입력을-닮게)가 생기면 셋을 아무리 잘 나눠도 test set 점수가 실제 성능을 말해 주지 못한다.

validation set은 언제나 training data로 만든다 [@Goodfellow2016]. training data를 서로 겹치지 않는 두 부분집합으로 나눠, 하나로 parameter를 학습하고 다른 하나로 학습 중이나 학습 뒤에 error를 어림해 hyperparameter를 고친다 [@Goodfellow2016]. 이때 parameter를 학습하는 부분집합도 여전히 training set이라 부르기 때문에, 학습 과정 전체에 쓰는 더 큰 데이터와 헷갈릴 수 있다 [@Goodfellow2016]. 이 장에서 training set은 parameter를 학습하는 부분만 가리킨다.

> **핵심** 셋은 정하는 것으로 나뉜다. training set은 parameter를, validation set은 hyperparameter와 모델을 정하고, test set은 아무것도 정하지 않는다. 아무것도 정하지 않았기 때문에 test set의 점수를 새 데이터의 성능으로 읽을 수 있다.

## 2. 고르면 점수가 부풀려진다

validation set 없이 training set과 test set 둘로만 나누고, test 점수를 보며 모델을 고르면 어떻게 될까? test 결과를 보고 hyperparameter와 feature 구성을 여러 번 고치면 모델이 test set의 특이점에 암묵적으로 맞춰진다 [@Google2026c]. 같은 test set을 자주 쓸수록 더 그렇다 [@Google2026c]. scikit-learn은 Python의 machine learning(머신러닝) 라이브러리다. 이 책의 코드는 scikit-learn을 쓰지 않고, 그 문서만 근거로 든다. scikit-learn 문서도 test set 점수가 가장 좋아질 때까지 hyperparameter를 조정하면 test set에 대한 지식이 모델로 새어, 지표가 generalization 성능을 보고하지 못한다고 적는다 [@ScikitLearn2026].

이 효과를 숫자로 본다. 입력은 feature 5개이고 label은 입력과 상관없는 동전 던지기다. 「모델」 20개는 무작위 weight를 가진 linear classifier(분류기)로, 점수 $\mathbf{w}^\top\mathbf{x}$가 0보다 크면 1로 예측하고 학습하지 않는다. 참 accuracy는 같은 distribution에서 새 데이터를 끝없이 뽑아 쟀을 때의 accuracy, 곧 §1의 expectation이다. label이 입력과 무관하니 어느 모델이든 참 accuracy는 0.5다. 20개를 test 예제 200개로 재서 가장 높은 모델을 고르고, 같은 방식으로 만든 새 데이터 200개에서 그 모델을 다시 잰다.

```python
import numpy as np

m, D, n_models = 200, 5, 20                # 평가 예제 200개, feature 5개, 「모델」 20개

def run(seed):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n_models, D))     # 모델 20개의 weight. 학습하지 않는다
    def acc(X, y):                         # 모델마다 accuracy, shape (n_models,)
        return ((X @ W.T > 0) == y[:, None]).mean(axis=0)
    # label이 입력과 상관없는 동전 던지기라 어느 모델이든 참 accuracy는 0.5다
    a_test = acc(rng.normal(size=(m, D)), rng.integers(0, 2, size=m))
    a_new = acc(rng.normal(size=(m, D)), rng.integers(0, 2, size=m))
    best = a_test.argmax()                 # test 점수가 가장 높은 모델을 고른다
    return a_test.min(), a_test[best], a_new[best]

lo, hi, new = run(0)
print(f"seed 0: test {lo:.3f}~{hi:.3f}, 고른 모델의 새 데이터 {new:.3f}")
r = np.array([run(s) for s in range(1000)])
print(f"seed 1000개 평균: 고른 모델의 test {r[:, 1].mean():.3f}, 새 데이터 {r[:, 2].mean():.3f}")
```

```text
seed 0: test 0.430~0.545, 고른 모델의 새 데이터 0.520
seed 1000개 평균: 고른 모델의 test 0.561, 새 데이터 0.501
```

출력은 Python 3.14.6, NumPy 2.5.5, Apple M5 Pro CPU에서 돌린 결과다. seed 0에서 참 accuracy가 모두 0.5인 모델 20개의 test accuracy가 0.430에서 0.545까지 퍼졌다. 가장 높은 0.545짜리를 고르니 새 데이터에서는 0.520이었다. seed 1000개로 평균하면 고른 모델의 test 점수는 0.561, 새 데이터 점수는 0.501이다. 고른 모델이 더 나은 모델이어서가 아니라, 그 200개에서 운이 좋았던 모델이었을 뿐이다. 운은 새 데이터로 옮겨 가지 않는다.

퍼짐의 크기는 [2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)의 standard error(표준 오차)로 어림한다. 맞히면 1, 틀리면 0인 값의 평균이 accuracy이므로, 참 accuracy가 0.5이면 값 하나의 standard deviation(표준편차)은 Bernoulli distribution(베르누이 분포)의 variance(분산) $0.5 \cdot 0.5$([2.3장 §4.2](../part02-math-and-tools/02-03-probability-statistics.md#42-variance와-standard-deviation-얼마나-퍼지나))의 제곱근 0.5다. 예제 200개로 잰 accuracy의 standard error는 $0.5 / \sqrt{200} \approx 0.035$다. 20개 가운데 최고점을 고르면 이 흔들림의 위쪽 끝을 고르게 된다.

이것이 셋으로 나누는 까닭이다. 둘로 나누기보다 training, validation, test 셋으로 나누는 편이 낫다 [@Google2026c]. validation set으로 학습 결과를 평가하며 고르고, 고른 모델이 좋아 보이면 test set으로 다시 확인한다 [@Google2026c]. 고르기의 부풀림은 validation set이 떠안고, test set은 부풀림 없는 점수를 낸다.

test set도 오래 쓰면 닳는다. 같은 test set을 여러 해 동안 여러 알고리즘의 평가에 반복해 쓰면 그 test set에서도 낙관적인 평가가 나온다 [@Goodfellow2016]. 연구자 한 명이 아니라 분야 전체가 같은 test set으로 고르기를 한 셈이기 때문이다. Google의 Machine Learning Crash Course 자료도 같은 test set과 validation set을 반복해 쓰면 닳는다고 적는다 [@Google2026c]. 같은 데이터로 결정을 많이 할수록 그 결과가 새 데이터에서도 맞으리라는 신뢰가 줄어든다 [@Google2026c]. 그래서 데이터를 더 모아 test set과 validation set을 새로 채우는 것이 좋다 [@Google2026c]. benchmark(벤치마크)는 여러 모델을 같은 데이터와 지표로 비교하도록 공개한 평가 세트다. 공개 benchmark의 test 데이터가 학습 데이터에 섞여 드는 문제는 12.1장에서 본다.

> **주의** hyperparameter 조합 30개를 학습하고 test set 점수가 가장 높은 조합의 점수를 보고하면, 위 블록과 같은 일이 일어난다. 그 점수는 고르기에 쓴 점수라 부풀려져 있다. 30개는 validation set으로 고르고, test set은 고른 하나만 잰다.

## 3. 이름: validation set과 dev set

같은 역할을 문헌마다 다른 이름으로 부른다. Goodfellow 등의 교과서는 학습 알고리즘이 보지 않는 예제로 hyperparameter를 고르는 집합을 validation set이라 부른다 [@Goodfellow2016]. 예를 들어 BERT 논문은 같은 역할을 Dev set이라 부른다. GLUE는 여러 가지 문장 이해 task(과제)를 모은 benchmark다 [@Devlin2019]. BERT 논문은 GLUE의 각 task에서 fine-tuning(파인튜닝) learning rate(학습률)를 5e-5, 4e-5, 3e-5, 2e-5 가운데 Dev set으로 골랐다 [@Devlin2019]. 작은 dataset에서 fine-tuning이 불안정한 BERT-LARGE는 random restart를 여러 번 돌리고 Dev set에서 가장 좋은 모델을 골랐다 [@Devlin2019]. random restart는 같은 pre-trained checkpoint에서 시작하되 fine-tuning 데이터의 섞는 순서와 새 출력층의 초기값을 바꿔 다시 돌리는 것이다 [@Devlin2019]. 같은 논문의 부록은 이 집합을 development set이라고도 부른다 [@Devlin2019]. dev set은 development set의 준말이고, 하는 일은 validation set과 같다.

holdout data는 학습에 일부러 쓰지 않은(held out) 예제를 통틀어 부르는 말이고, validation dataset과 test dataset이 그 예다 [@Google2026]. holdout은 validation set이나 test set 하나만 뜻하는 말이 아니라, 학습에 쓰지 않은 집합을 두루 아우르는 말이다. holdout set의 loss는 training set의 loss보다 보지 않은 데이터의 loss를 더 잘 어림한다 [@Google2026].

| 이름 | 쓰는 곳의 예 | 하는 일 |
|---|---|---|
| validation set | Goodfellow 등의 교과서, Google 용어집 | hyperparameter와 모델을 고른다 |
| dev set, development set | BERT 논문(Dev, development set) | validation set과 같다 |
| holdout data, holdout set | Google 용어집 | 학습에 쓰지 않은 데이터 전체. validation set과 test set을 함께 가리킨다 |
| test set | 공통 | 고르기를 마친 뒤 마지막 보고 |

라이브러리의 split 이름도 비슷하다. Hugging Face Hub의 rotten_tomatoes dataset은 split 이름이 `train`, `validation`, `test`다 [@HuggingFace2026f]. datasets 문서의 SQuAD 예는 `dev-v1.1.json` 파일을 `validation` split으로 불러온다 [@HuggingFace2026f]. datasets가 split을 나눠 돌려주는 방식은 [2.6장 §5.2](../part02-math-and-tools/02-06-dev-environment.md#52-datasets-받아서-캐시하고-나눠-준다)에서 보았다.

공개 benchmark는 test set이 고르기에 쓰이지 않게 아예 정답을 감추기도 한다. GLUE의 배포본에는 Test label이 없고, BERT 논문의 저자들은 BERT-BASE와 BERT-LARGE마다 GLUE evaluation server에 한 번만 제출했다 [@Devlin2019]. 그래서 이 논문의 GLUE 결과표는 evaluation server가 채점한 Test 결과다 [@Devlin2019]. ImageNet 대회 ILSVRC가 test 정답을 감추고 제출 횟수를 제한한 방식은 [3.3장 §2.2](03-03-learning-signals.md#22-대표-dataset-imagenet)에서 보았다.

> **표준과 관례** validation set, dev set, development set은 같은 역할의 다른 이름이고, 어느 하나가 공식 표준인 것은 아니다. holdout은 validation set과 test set처럼 학습에 쓰지 않은 집합을 두루 가리킨다. 이름보다 중요한 것은 그 집합으로 무엇을 정했는지다. test라고 부른 집합이라도 그 결과를 보고 hyperparameter나 feature를 고쳤다면 모델이 그 집합에 맞춰진다 [@Google2026c]. 논문이나 model card(모델 카드)의 점수를 읽을 때는 이름 대신 「이 집합으로 무엇을 골랐나」를 확인한다. BERT 논문의 CoNLL-2003 결과처럼 hyperparameter를 Dev set으로 골랐다고 밝히고 Dev와 Test 점수를 따로 적은 경우가 읽기 좋은 예다 [@Devlin2019].

## 4. 나누는 법

### 4.1 섞어서 비율대로

가장 기본은 예제를 무작위로 섞은 뒤 비율대로 자르는 것이다. 데이터를 모은 순서에 규칙이 있을 수 있어서(먼저 모은 사진이 한 공장 것만이라든가), 섞지 않고 자르면 두 부분의 distribution이 달라진다. 섞을 때는 [2.5장 §2.4](../part02-math-and-tools/02-05-pytorch-basics.md#24-난수는-seed를-준-생성기로)처럼 seed를 준 생성기를 쓴다. scikit-learn의 ShuffleSplit도 표본을 먼저 섞은 뒤 나누며, `random_state`로 seed를 정하면 같은 split을 다시 만들 수 있다 [@ScikitLearn2026]. 같은 split을 다시 만들 수 있어야 다른 모델과 같은 test set으로 비교할 수 있다.

비율은 관례이고 규칙이 아니다. Goodfellow 등은 흔히 training data의 약 80%를 학습에, 20%를 validation에 쓴다고 예를 든다 [@Goodfellow2016]. Google의 Machine Learning Crash Course 자료는 시험에 쓰는 예제 하나가 학습에 못 쓰는 예제 하나라는 점을 짚고, training set이 보통 더 크지만 각 집합의 비율에 정해진 요건은 없다고 적는다 [@Google2026c]. 정할 것은 비율이 아니라 크기다. test set은 통계적으로 유의한 시험을 할 만큼 커야 하고, 「원 dataset의 15% 이상」 같은 비율 기준이 충분한지는 경우에 따라 다르다 [@Google2026c]. test set이 작으면 평균 test error에 통계적 불확실성이 남아 알고리즘 A가 B보다 낫다고 말하기 어렵다 [@Goodfellow2016]. dataset이 수십만 개 이상이면 이 문제는 심각하지 않다 [@Goodfellow2016]. §2의 계산대로 예제 200개의 accuracy는 standard error가 약 0.035이니, 두 모델의 차이가 0.01이면 test 200개로는 가를 수 없다. 같은 test set에서 잰 두 모델은 각자의 standard error를 따로 보기보다, 예제마다 두 모델의 답을 짝지어 차이를 재야 더 정확하다. 그 방법은 [3.6장 §8.3](03-06-evaluation-design.md#83-두-모델의-차이)에서 본다.

### 4.2 stratified split: class 비율을 맞춘다

scikit-learn 문서는 split을 fold라는 단위로 말한다. fold는 dataset을 겹치지 않게 나눈 부분 하나이고, §5의 cross-validation은 fold를 하나씩 돌아가며 평가에 쓴다. 드문 class가 있으면 무작위 split이 그 class가 하나도 없는 train이나 validation fold를 만들 수 있고, 그러면 area under the ROC curve(AUC, 곡선 아래 넓이, [3.8장 §4.2](03-08-thresholds-curves.md#42-auc는-맞힌-쌍의-비율이다)) 같은 지표가 정의되지 않는 등의 문제가 생긴다 [@ScikitLearn2026]. AUC는 positive class(양성 클래스), 곧 찾으려는 쪽 class의 예제 하나와 다른 class의 예제 하나를 무작위로 골랐을 때 모델이 앞의 것에 더 높은 점수를 줄 확률이다 [@Google2026]. fold에 두 class 가운데 하나라도 없으면 이런 쌍을 만들 수 없으니 AUC를 계산할 수 없다. 흠집 사진 10장, 정상 사진 90장으로 해 본다. 무작위로 20장을 test로 떼는 것과, class마다 따로 섞어 20%씩 떼는 것을 seed 1000개로 비교한다.

```python
import numpy as np

y = np.array([1] * 10 + [0] * 90)           # 흠집 10개, 정상 90개
n_test = 20                                 # 20%를 test로

def random_split(rng):                      # 전체를 섞어 앞 20개를 test로
    idx = rng.permutation(len(y))
    return idx[:n_test], idx[n_test:]

def stratified_split(rng):                  # class마다 따로 섞어 20%씩 test로
    test = []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        test.extend(idx[: len(idx) * n_test // len(y)])
    return np.array(test), np.setdiff1d(np.arange(len(y)), test)

for name, split in (("random", random_split), ("stratified", stratified_split)):
    n_pos = np.array([y[split(np.random.default_rng(s))[0]].sum() for s in range(1000)])
    print(f"{name:10s} test의 흠집: seed 0 {n_pos[0]}개, {n_pos.min()}~{n_pos.max()}개, 0개인 split {np.mean(n_pos == 0):.1%}")
```

```text
random     test의 흠집: seed 0 3개, 0~6개, 0개인 split 8.9%
stratified test의 흠집: seed 0 2개, 2~2개, 0개인 split 0.0%
```

무작위 split에서 test의 흠집 수는 0개에서 6개까지 흔들렸고, 1000번 가운데 8.9%는 흠집이 하나도 없었다. 100장에서 20장을 뽑을 때 흠집 10장이 하나도 안 뽑힐 확률은 정상 90장에서만 20장을 뽑는 경우의 수를 전체 경우의 수로 나눈 값이다.

$$\frac{\binom{90}{20}}{\binom{100}{20}} \approx 0.095$$

$\binom{n}{r}$은 $n$개에서 $r$개를 고르는 경우의 수다. 실행 결과 8.9%와 가깝다. 흠집이 없는 test set으로는 흠집을 찾는 모델을 평가할 수 없다. class마다 따로 나누면 test에 언제나 흠집이 2개(10개의 20%) 들어간다. 이렇게 나누는 것이 stratified split이다. scikit-learn의 StratifiedKFold도 각 fold가 전체 데이터와 거의 같은 class 비율을 갖도록 나눈다 [@ScikitLearn2026].

stratification에는 대가도 있다. fold를 고르게 만들기 때문에 fold 사이 지표의 퍼짐이 인위적으로 줄 수 있어, 드문 class가 있을 때 그 퍼짐이 classifier 성능의 불확실성을 제대로 반영하지 못한다 [@ScikitLearn2026]. 흠집 2개짜리 test set은 「흠집이 없는 test set」 문제는 피하지만, 흠집 2개로 잰 점수가 여전히 크게 흔들린다는 사실은 바꾸지 못한다.

### 4.3 group 단위로 나누기

환자마다 여러 표본을 모은 의료 데이터처럼 서로 의존하는 group이 있으면 i.i.d.라는 가정이 깨진다 [@ScikitLearn2026]. 본 적 없는 group에서의 generalization 성능을 재려면, validation fold의 표본이 모두 training fold에 없는 group에서 와야 한다 [@ScikitLearn2026]. scikit-learn의 GroupKFold는 같은 group이 test와 training 양쪽에 나오지 않게 나눈다 [@ScikitLearn2026]. 그러면 사람마다의 특징을 외울 만큼 유연한 모델이 새 사람에게는 generalize하지 못하는 경우를 찾아낼 수 있다 [@ScikitLearn2026]. 같은 제품을 여러 각도에서 찍은 사진이라면 제품이 group이다. 사진 단위로 섞으면 같은 제품의 다른 각도가 train과 test에 나뉘어, 모델이 제품을 알아보기만 해도 test 점수가 오른다.

### 4.4 시간 순서로 나누기

time series(시계열)에서는 시간상 가까운 관측끼리 상관이 있다 [@ScikitLearn2026]. 그래서 i.i.d.를 가정하고 섞어 나누면 가까운 시점의 관측이 train과 test에 갈려 들어가 test가 train을 지나치게 닮게 되고, generalization error를 잘못 어림하게 된다 [@ScikitLearn2026]. 이런 데이터는 학습에 쓴 것보다 뒤에 온 「미래」 관측으로 평가해야 한다 [@ScikitLearn2026]. scikit-learn의 TimeSeriesSplit은 앞의 fold로 학습하고 바로 다음 fold로 평가하며, 뒤 회차의 training set이 앞 회차의 training set을 포함한다 [@ScikitLearn2026]. 배포한 모델이 앞으로 들어올 입력을 예측한다면, test set도 학습 데이터보다 뒤의 데이터라야 실제 쓰임과 같은 조건이다.

scikit-learn 문서는 i.i.d.라는 가정이 실제로는 드물게 성립한다고 적는다 [@ScikitLearn2026]. 시간에 따라 생긴 데이터에는 time series용 split이, group 구조(대상·실험·측정 장치)가 있는 데이터에는 group별 split이 더 안전하다 [@ScikitLearn2026]. 무작위 split은 「예제가 서로 independent하다」는 가정이 맞을 때의 기본값이다.

### 4.5 중복 제거

같은 예제가 두 번 들어 있으면 나눈 뒤 한쪽은 train에, 다른 쪽은 test에 갈 수 있다. Google의 Machine Learning Crash Course 자료는 나눈 뒤 training set 예제의 중복인 validation·test 예제를 지우라고 한다 [@Google2026c]. 공정한 시험은 중복이 아니라 새 예제로만 할 수 있기 때문이다 [@Google2026c]. 같은 자료의 스팸 예는 80%·20%로 나눠 training과 test 모두 precision(정밀도, 모델이 스팸이라고 예측한 것 가운데 맞은 비율, [3.7장](03-07-precision-recall-f1.md#2-precision과-recall)) 99%가 나왔는데, test 예제의 다수가 training 예제의 중복이었던 경우다 [@Google2026c]. 나누기 전에 같은 스팸의 중복 항목을 지우지 않은 탓이었다 [@Google2026c]. 나누기 전에 지우든 나눈 뒤 평가 집합에서 지우든, 확인할 것은 같다. training set과 평가 집합 사이에 같은 예제가 없어야 한다. 정확히 같지는 않지만 거의 같은 예제는 §6에서 본다.

### 4.6 언제 무엇을 쓰나

| 데이터의 성질(흠집 검사의 예) | 나누는 법 | 까닭 |
|---|---|---|
| 사진이 서로 independent하고 흠집이 흔하다 | 섞어서 비율대로(§4.1) | i.i.d.라는 가정이 맞으면 무작위 split이 배포 입력과 같은 distribution의 집합을 만든다 |
| 흠집 사진이 전체의 몇 %뿐이다 | stratified split(§4.2) | 무작위 split은 흠집이 없는 test set을 만들 수 있다 |
| 같은 제품을 여러 각도로 찍었다 | 제품 단위의 group split(§4.3) | 같은 제품이 양쪽에 있으면 제품을 외워도 점수가 오른다 |
| 공정이 시간에 따라 바뀌고, 배포 모델은 앞으로 찍을 사진을 본다 | 시간 순서 split(§4.4) | 미래 사진으로 평가해야 배포 조건과 같다 |
| 같은 사진이 여러 번 저장됐다 | 중복 제거(§4.5) | 같은 사진이 양쪽에 있으면 외운 답이 점수가 된다 |

여러 성질이 겹치면 함께 쓴다. 예를 들어 제품을 group으로 통째로 배정하되, 어느 제품을 어느 쪽에 둘지를 골라 train과 test의 흠집 비율을 비슷하게 맞출 수 있다. scikit-learn의 StratifiedGroupKFold가 이렇게 나누려 한다 [@ScikitLearn2026].

## 5. 데이터가 적을 때: cross-validation

데이터가 적으면 셋으로 나누는 것 자체가 부담이다. 셋으로 나누면 학습에 쓸 예제 수가 크게 줄고, 결과가 train과 validation을 무작위로 어떻게 나눴느냐에 따라 달라질 수 있다 [@ScikitLearn2026]. 작은 test set의 평균 loss는 variance가 너무 커서, 단순한 train/test나 train/valid split으로는 generalization error를 정확히 어림하지 못할 수 있다 [@Goodfellow2016]. 이때 계산 비용을 더 치르는 대신 모든 예제를 평가에 쓰는 절차가 있다 [@Goodfellow2016].

cross-validation은 test set을 뺀 학습용 데이터(Google 용어집은 이것을 training set이라 부른다)에서 떼어 둔, 서로 겹치지 않는 하나 이상의 부분집합으로 모델을 시험해 새 데이터에 얼마나 일반화할지 어림하는 방법이다 [@Google2026]. 가장 흔한 꼴이 k-fold cross-validation이다. dataset을 겹치지 않는 $k$개 부분집합(fold)으로 나누고, $i$번째 회차에서는 $i$번째 fold로 평가하고 나머지 $k-1$개 fold로 학습한다 [@Goodfellow2016]. $k$번의 평가 error를 평균해 error를 어림한다 [@Goodfellow2016].

![5-fold cross-validation](../figures/03-04-k-fold.svg)

그림: 5-fold cross-validation. test set을 먼저 떼어 두고, 남은 데이터를 fold 다섯 개로 나눈다. 회차마다 주황색 fold 하나로 평가하고 파란색 fold 넷으로 학습한다. test set을 뺀 모든 예제가 정확히 한 번 평가에 쓰인다.

비용은 학습 $k$번이다. 예제 500개로 5-fold를 하면 400개로 학습하고 100개로 평가하기를 다섯 번 한다. 계산 비용이 클 수 있지만, 고정된 validation set 하나를 둘 때처럼 데이터를 많이 버리지 않는다 [@ScikitLearn2026]. 끝나면 점수의 평균만이 아니라 standard deviation도 계산한다 [@Google2026]. 다섯 점수가 크게 퍼지면 평균 하나를 믿기 어렵다는 신호다. 다만 이 평균 error 추정값의 variance를 치우침 없이(unbiased) 어림하는 방법은 없어서 근삿값을 쓴다 [@Goodfellow2016].

cross-validation이 test set을 대신하지는 않는다. cross-validation을 쓸 때도 마지막 평가용 test set은 따로 남겨야 하고, 따로 둘 필요가 없어지는 것은 validation set이다 [@ScikitLearn2026]. k-fold의 평가 fold는 hyperparameter를 고르는 데 쓰이니 validation set의 역할을 한다. Goodfellow 등은 이 평가 fold를 「test set」이라 부르는데, 그 쓰임이 hyperparameter 고르기라면 §3의 표준과 관례대로 고르기에 쓴 집합으로 읽는다. 데이터를 섞어 fold를 만드는 것도 §4의 조건을 따른다. 드문 class가 있으면 stratified, group이 있으면 group 단위, 시간 데이터면 시간 순서로 fold를 만든다.

## 6. data leakage

### 6.1 정의

data leakage는 예측할 때는 쓸 수 없는 정보가 모델을 만드는 데 쓰이는 것이다 [@ScikitLearn2026]. 그러면 cross-validation 같은 평가에서 지나치게 낙관적인 성능이 나오고, 실제 새 데이터(예: production)에서는 성능이 낮아진다 [@ScikitLearn2026]. Kapoor와 Narayanan은 data leakage를 데이터 수집, sampling(샘플링), 전처리 방식의 부산물로 생긴 입력과 target(모델이 예측할 값, 분류에서는 label) 사이의 가짜(spurious) 관계로 정의한다 [@Kapoor2022]. 관심 있는 distribution에는 그 관계가 없으므로 보통 성능이 부풀려진다 [@Kapoor2022].

§2의 부풀림과 누수는 원인이 다르다. §2는 같은 데이터로 여러 번 고른 탓이고, 누수는 평가 데이터의 정보가 학습 쪽으로 새 들어간 탓이다. 누수는 모델을 한 번만 골라도 생긴다. 흔하기도 하다. Kapoor와 Narayanan이 문헌을 조사하니 17개 분야의 논문 20편이 그 분야에서 machine learning을 쓴 연구의 오류를 보고했고, 이 20편이 다룬 논문은 모두 329편이었다 [@Kapoor2022]. 20편 모두에서 data leakage가 문제로 꼽혔다 [@Kapoor2022]. 저자들은 이 수를 전체 규모가 아니라 하한으로 제시한다 [@Kapoor2022]. 이들은 교과서적인 오류부터 열린 연구 문제까지 누수를 8종으로 나눈다 [@Kapoor2022]. 아래는 이 장의 split과 직접 이어지는 종류다.

| 종류 | 무엇이 새나 | 예 | 막는 법 |
|---|---|---|---|
| 중복·거의 같은 예제 | 외운 답 | CIFAR test 이미지의 일부가 training set과 거의 같다(§6.2) | 중복 제거(§4.5) |
| 같은 대상이 양쪽에 | 대상 하나하나의 특징 | 같은 환자의 다른 관측이 training과 test에 나뉜 연구 [@Kapoor2022] | group split(§4.3) |
| 시간 순서 | 미래의 정보 | test보다 늦은 날짜의 데이터로 학습 | 시간 순서 split(§4.4) |
| 전처리 | 평가 데이터의 통계 | 전체 데이터로 normalization(정규화) 통계를 구하거나 feature를 고른다(§6.3) | 먼저 나누고 통계는 training set에서만 구한다 |
| target leakage | 정답 그 자체 | 정답이 정해진 뒤에야 생기는 값을 feature로 쓴다(§6.4) | feature가 예측 시점에 있는 값인지 확인 |

같은 대상이 양쪽에 있는 것은 train과 test의 표본이 independent하지 않은 누수의 극단적인 경우다 [@Kapoor2022]. 미래 결과를 예측하는 모델이라면 test set에 training set보다 이른 날짜의 데이터가 있으면 안 되고, 이를 어기면 시간 누수다 [@Kapoor2022]. 시간 데이터에 섞어 나누는 k-fold cross-validation을 쓰면 training data에 test보다 늦은 날짜의 데이터가 들어갈 수 있다 [@Kapoor2022].

### 6.2 거의 같은 이미지

정확히 같은 파일만 중복은 아니다. Barz와 Denzler는 CIFAR test set에서 training set의 이미지와 거의 같은 near-duplicate를 찾았다 [@Barz2020]. near-duplicate는 같은 카메라 촬영에서 나왔지만 색 이동, 평행 이동, 크기 변경 같은 후처리가 다른 이미지다 [@Barz2020]. CIFAR-100에서는 training set과 겹치는 중복 891개와 test set 안의 중복 104개로 test 이미지의 10%에 중복이 있었고, CIFAR-10에서는 training과의 중복 286개와 test 안의 중복 39개로 test set의 3.25%였다 [@Barz2020]. 대부분이 near-duplicate였고 CIFAR-10에는 정확히 같은 이미지가 하나도 없었다 [@Barz2020]. 그러니 CIFAR-10에서는 파일 hash로 똑같은 파일만 찾는 방식으로 중복을 하나도 찾을 수 없다.

이 중복은 점수에 그대로 나타났다. 저자들의 ResNet-110 실험에서 training에 중복이 있는 test 이미지의 error rate(오류율)는 CIFAR-10에서 0%, CIFAR-100에서 2.9%였고, 전체 test set에서는 5.3%와 26.1%였다 [@Barz2020]. 중복을 새 이미지로 바꾼 test set(ciFAIR)에서 저자들이 평가한 여러 convolutional neural network(CNN, 합성곱 신경망)의 classification(분류) error rate는 평균 CIFAR-10에서 0.41 percentage point, CIFAR-100에서 2.73 percentage point 올랐고, 원래 error rate에 대한 상대 증가는 두 dataset과 모델에 걸쳐 7.69%~13.67%였다 [@Barz2020]. 모델 사이의 순위는 거의 바뀌지 않았다 [@Barz2020].

### 6.3 전처리 누수: 전체 데이터로 고른 feature

train과 test가 같은 전처리를 받더라도 그 변환은 training data로만 배운다 [@ScikitLearn2026]. 평균으로 나누는 normalization이라면 그 평균은 전체가 아닌 train 부분의 평균이어야 한다 [@ScikitLearn2026]. [3.2장 「바꿔 보기」](03-02-build-linear-regression.md#바꿔-보기)에서 standardization(표준화)의 평균과 standard deviation을 저장해 두고 새 입력에도 쓴다고 했는데, 그 값을 구하는 데이터가 training set이다. 이 위험은 feature 고르기만이 아니라 scikit-learn의 StandardScaler, SimpleImputer, principal component analysis(PCA, 주성분 분석)를 포함한 거의 모든 변환에 해당한다 [@ScikitLearn2026]. scikit-learn에서 데이터로 이런 값(평균, 고를 feature, weight)을 구해 저장하는 메서드가 `fit`, 저장한 값으로 데이터를 바꾸는 메서드가 `transform`이고, `fit_transform`은 둘을 한 번에 한다. 나누기 전에 전체 dataset에 빈 값을 채우는 imputation이나 드문 class의 예제를 늘리는 oversampling 같은 전처리를 하는 것도 누수다 [@Kapoor2022]. 나누기 전에 oversampling하면 training set에서 만든 데이터가 test set에도 들어간다 [@Kapoor2022].

feature 고르기로 누수를 직접 본다. 예제 200개에 label과 전혀 상관없는 무작위 feature 5000개를 만든다. 「class별 평균의 차이가 가장 큰 feature」 20개를 고르고, 그 20개로 nearest centroid classifier를 쓴다. nearest centroid는 각 class를 그 class 예제들의 평균(centroid)으로 나타내고 [@ScikitLearn2026], 새 입력에는 가장 가까운 평균의 class를 예측으로 낸다. 고를 hyperparameter가 없는 단순한 classifier라 기준으로 쓰기 좋다 [@ScikitLearn2026]. class별 평균이 이 classifier가 데이터에서 배우는 parameter다. feature를 전체 200개로 고른 경우와 앞 100개(train)로만 고른 경우를 뒤 100개(test)로 잰다. 예제가 처음부터 무작위로 만들어졌으므로 앞뒤로 자르는 것이 섞어 나누는 것과 같다.

```python
import numpy as np

rng = np.random.default_rng(0)
m, D, n_keep = 200, 5000, 20                # 예제 200개, 무작위 feature 5000개, 고를 feature 20개
X = rng.normal(size=(m, D))
y = rng.integers(0, 2, size=m)              # label은 X와 상관없다: 참 accuracy는 0.5
tr, te = np.arange(100), np.arange(100, m)  # 앞 100개 train, 뒤 100개 test

def select(idx):                            # class별 평균 차이가 가장 큰 feature 20개
    gap = X[idx][y[idx] == 1].mean(0) - X[idx][y[idx] == 0].mean(0)
    return np.argsort(-np.abs(gap))[:n_keep]

def nearest_centroid(f):                    # train의 class 평균 중 가까운 쪽을 고른다
    c0, c1 = (X[tr][y[tr] == c][:, f].mean(0) for c in (0, 1))
    Xt = X[te][:, f]
    pred = ((Xt - c1) ** 2).sum(1) < ((Xt - c0) ** 2).sum(1)
    return (pred == y[te]).mean()

print("전체 데이터로 고른 feature:", nearest_centroid(select(np.arange(m))))
print("train으로만 고른 feature:  ", nearest_centroid(select(tr)))
```

```text
전체 데이터로 고른 feature: 0.85
train으로만 고른 feature:   0.49
```

label이 입력과 무관한데도 전체 데이터로 feature를 고르면 test accuracy가 0.85다. train으로만 고르면 0.49로, 참 accuracy 0.5 근처다. 같은 설정을 seed 0~4로 돌리면 전체 데이터로 고른 경우가 평균 0.804(standard deviation 0.052), train으로만 고른 경우가 평균 0.486(standard deviation 0.036)이었다.

까닭은 고르는 단계에 있다. feature 5000개 가운데 몇몇은 우연히 class 1과 class 0의 평균이 다르다. 전체 데이터로 고르면 「test 100개에서도 우연히 class 평균이 다른 feature」가 뽑힌다. 전체 dataset으로 feature를 고르면 test set에서 잘 듣는 feature가 무엇인지라는 정보를 써서 고르게 된다 [@Kapoor2022]. classifier의 학습은 train으로만 했어도 test label의 정보가 feature 목록을 통해 이미 들어와 있다. train으로만 고르면 그 우연은 train 100개의 우연이라 test로 옮겨 가지 않는다. feature selection은 다른 전처리처럼 training data만 써야 하고, test data를 넣으면 모델이 낙관적으로 치우친다 [@ScikitLearn2026]. scikit-learn 문서도 같은 현상을 다른 설정(예제 200개, 무작위 feature 10,000개 가운데 25개를 고르고 다른 classifier를 씀)으로 보이는데, 전체 데이터로 고르면 accuracy가 0.76으로 우연보다 훨씬 높고 [@ScikitLearn2026], 먼저 나누고 train으로만 고르면 0.5로 우연 수준이다 [@ScikitLearn2026].

### 6.4 target leakage

feature가 정답의 대리(proxy) 노릇을 하는 누수도 있다. Google 용어집은 이것을 label leakage라 부르고, feature가 label의 대리인 모델 설계 결함으로 정의한다 [@Google2026]. 용어집의 예는 구매한 뒤에만 배정되는 상담원과 통화했는지를 구매 예측의 feature로 쓰는 것이다 [@Google2026]. 학습과 평가에서는 그 feature가 정답을 거의 알려 주지만, 실제로 예측해야 하는 시점에는 그 값이 아직 없다. Kapoor와 Narayanan도 정당하게 쓸 수 없는 feature를 쓰는 누수의 한 종류로 두고, 고혈압 예측에 항고혈압제 복용을 feature로 쓴 연구를 예로 든다 [@Kapoor2022]. 이 책은 이것을 target leakage라 부른다. 흠집 검사라면 「재검사 대상으로 정해졌는지」 같은 값이 그렇다. 검사원이 흠집을 본 뒤에야 정해지는 값이기 때문이다.

### 6.5 막는 규칙

data leakage를 막는 첫 규칙은 무엇보다 먼저, 특히 어떤 전처리보다도 먼저 train과 test로 나누는 것이다 [@ScikitLearn2026]. 그다음 `fit`과 `fit_transform`에는 test data를 넣지 않고, `transform`은 train과 test 모두에 쓴다 [@ScikitLearn2026]. scikit-learn 문서가 정리한 일반 규칙은 test data에 `fit`을 부르지 않는 것이다 [@ScikitLearn2026]. 같은 원리로 training set에서 feature를 변환했다면 validation set, test set, 실제 데이터에도 같은 변환을 해야 한다 [@Google2026c].

1. split을 가장 먼저 한다. 중복 제거, group, 시간 순서를 split에 반영한다(§4).
2. 평균, standard deviation, 고를 feature, 채울 값처럼 데이터에서 배우는 모든 것은 training set에서만 구한다.
3. 그렇게 구한 변환을 validation set, test set, 배포 입력에 그대로 쓴다.
4. feature마다 「예측하는 시점에 이 값이 있나」를 확인한다.
5. cross-validation에서는 이 규칙을 fold마다 지킨다. 전처리를 fold 밖에서 한 번에 하면 평가 fold의 정보가 샌다.

누수가 있으면 결론 자체가 뒤집힐 수 있다. Kapoor와 Narayanan의 재현 연구에서, 내전(civil war) 예측에서 복잡한 machine learning 모델이 logistic regression(로지스틱 회귀)보다 낫다고 주장한 논문들은 모두 data leakage 때문에 재현되지 않았다 [@Kapoor2022]. 실험을 재현할 수 있게 split과 전처리를 기록하는 법은 12.2장에서 본다.

> **핵심** 먼저 나누고, 데이터에서 배우는 모든 것(weight뿐 아니라 normalization 통계, 고를 feature, 채울 값)은 training set으로만 정한다. 평가 데이터는 모델에 관한 어떤 선택에도 쓰지 않는다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| validation set과 test set | validation set은 hyperparameter와 모델을 고르는 데 여러 번 쓴다. test set은 고르기를 마친 뒤 한 번 쓰고 아무것도 정하지 않는다. test 점수를 보고 고쳤다면 그 집합은 validation set 노릇을 한 것이다 |
| validation set과 dev set | 같은 역할의 다른 이름이다. dev set은 development set의 준말이고, BERT 논문 같은 문헌이 쓴다 |
| holdout과 test set | holdout data는 학습에 쓰지 않은 데이터 전체로, validation set과 test set을 함께 가리킨다 |
| cross-validation과 test | cross-validation은 데이터가 적을 때 validation set 대신 쓰는 절차다. 마지막 보고용 test set은 그래도 따로 남긴다 |
| data leakage와 overfitting | data leakage는 평가 데이터나 예측 시점에 없는 정보가 모델을 만드는 데 새 들어간 것이라, 평가 점수가 부풀려진다. overfitting([3.5장 §2](03-05-overfitting-generalization.md#2-underfitting과-overfitting))은 모델이 training set에 지나치게 맞춰져 새 데이터 성능이 떨어지는 것이다. 누수가 있으면 overfitting한 모델도 평가 점수가 좋게 나올 수 있다 |
| 고르기의 부풀림과 data leakage | 부풀림은 같은 데이터로 여러 후보 가운데 고른 탓이고(§2), 누수는 모델을 하나만 만들어도 평가 데이터의 정보가 학습 쪽에 들어간 탓이다(§6) |

## 정리

- training set은 parameter를, validation set은 hyperparameter와 모델을 정하고, test set은 고르기를 마친 뒤 아무것도 정하지 않은 채 점수를 보고한다. 셋은 겹치지 않고, 배포 입력과 같은 distribution에서 와야 한다.
- 고르는 데 쓴 데이터의 점수는 부풀려진다. 참 accuracy 0.5인 모델 20개 가운데 test 200개로 고른 모델은 test에서 평균 0.561, 새 데이터에서 0.501이었다. 예제 200개 accuracy의 standard error는 약 0.035다.
- dev set, development set은 validation set의 다른 이름이고, holdout은 validation set과 test set처럼 학습에 쓰지 않은 집합을 두루 가리킨다. 이름보다 그 집합으로 무엇을 골랐는지를 본다. GLUE·ILSVRC 같은 공개 benchmark는 test label을 감춰 test set이 고르기에 쓰이지 않게 하기도 한다.
- 기본은 seed로 섞어 나누기다. 비율은 관례이고 test set은 통계적으로 가를 수 있을 만큼 커야 한다. 드문 class는 stratified, 같은 대상이 여럿이면 group 단위, 미래 예측은 시간 순서로 나누고, 평가 집합과 training set 사이의 중복을 없앤다.
- 데이터가 적으면 k-fold cross-validation으로 학습을 $k$번 하고 점수의 평균과 standard deviation을 적는다. 그래도 마지막 test set은 따로 남긴다.
- data leakage는 예측 시점에 없는 정보가 모델에 들어가는 것이다. 중복, 같은 대상, 시간 순서, 전처리, target leakage가 흔한 경로다. 전체 데이터로 고른 무작위 feature가 accuracy 0.85를 냈고, train으로만 고르면 0.49였다. 먼저 나누고 데이터에서 값을 구하는 단계(`fit`)는 모두 training set으로만 한다.

## 확인 문제

1. 환자 300명에게서 X-ray를 한 사람당 여러 장 찍어 모았다. 사진 단위로 무작위로 섞어 80%·20%로 나누면 무엇이 문제이고, 어떻게 나눠야 하나?
2. 데이터 전체의 평균과 standard deviation으로 standardization한 뒤 train과 test로 나눴다. 무엇이 잘못됐고, 어떻게 고쳐야 하나?
3. hyperparameter 조합 30개를 학습하고 test set 점수가 가장 높은 조합의 점수를 보고서에 적었다. 이 점수는 새 데이터의 성능보다 높게 나올까, 낮게 나올까? 어떻게 했어야 하나?
4. 예제 500개로 5-fold cross-validation을 한다. 학습을 몇 번 하고, 한 번에 몇 개로 학습하고 몇 개로 평가하나?
5. 어떤 논문이 「Dev set으로 learning rate를 골랐고 Test set 점수를 보고한다」고 적었다. 이 논문의 dev set은 이 장의 세 집합 가운데 무엇인가?

<details>
<summary>답</summary>

1. 같은 환자의 사진이 train과 test에 나뉘어 들어간다. 모델이 환자마다의 특징을 외워도 test 점수가 오르니, 새 환자에서 낼 성능보다 점수가 높게 나온다(같은 대상의 누수). 환자를 group으로 보고 group 단위로 나눠, 한 환자의 사진이 모두 같은 쪽에 가게 한다(§4.3).
2. test 데이터가 평균과 standard deviation에 들어가 test의 정보가 전처리를 통해 학습 쪽에 샜다(전처리 누수). 먼저 나누고, 평균과 standard deviation은 training set에서만 구한 뒤 그 값으로 train과 test를 모두 변환한다(§6.3, §6.5).
3. 높게 나온다. 30개 가운데 test에서 운이 좋았던 조합을 골랐으니 §2의 블록과 같은 부풀림이 생긴다. 30개는 validation set(또는 cross-validation)으로 고르고, test set으로는 고른 하나만 잰다.
4. 학습을 5번 한다. 회차마다 400개로 학습하고 100개로 평가하며, 500개가 모두 정확히 한 번씩 평가에 쓰인다.
5. validation set이다. dev set은 development set의 준말이고 learning rate 같은 hyperparameter를 고르는 데 썼으니 validation set의 역할이다. 그 논문의 Test set은 고르기에 쓰지 않은 마지막 보고용 집합, 곧 이 장의 test set이다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 5.2절, 5.3절, 5.3.1절. generalization error와 i.i.d.라는 가정, validation set을 training data에서 만드는 까닭, 작은 test set의 불확실성과 k-fold cross-validation(Algorithm 5.1)을 정리한다
- [@ScikitLearn2026] User Guide의 「Cross-validation: evaluating estimator performance」와 「Common pitfalls and recommended practices」. stratified·group·time series split의 동작과 전처리·feature selection 누수의 틀린 코드와 바른 코드를 나란히 보인다
- [@Google2026c] 「Datasets: Dividing the original dataset」. 셋으로 나누는 까닭, test set이 닳는 문제, 중복 제거와 크기 기준을 연습 문제와 함께 다룬다
- [@Kapoor2022] data leakage를 8종으로 나누고 여러 분야의 논문에서 누수가 결론을 바꾼 사례를 모은다
- [@Barz2020] CIFAR의 test set에서 training set과 거의 같은 이미지를 찾고, 중복을 바꾼 test set에서 점수가 얼마나 달라지는지 잰다
