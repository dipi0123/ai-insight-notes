# 1.1 AI·machine learning·deep learning

> **수준** L1 · **선수** — · **이 장의 질문** 셋은 어떤 포함 관계인가? 규칙을 짜 넣은 프로그램과 데이터로 배우는 모델은 무엇이 다른가?

## 한눈에

- 이 책에서 artificial intelligence(AI, 인공지능)는 사람의 지능이 필요하다고 여기는 일을 컴퓨터가 하게 만드는 분야 전체를 가리킨다. machine learning(머신러닝)은 그 안에서 동작 규칙을 사람이 짜 넣지 않고 데이터에서 배우게 하는 방법이다. deep learning(딥러닝)은 machine learning 안에서 여러 layer(층)를 쌓은 neural network(신경망)로 배우는 방법이다.
- 그래서 셋은 AI ⊃ machine learning ⊃ deep learning의 포함 관계다. 모든 AI가 machine learning은 아니고, 모든 machine learning이 deep learning도 아니다.
- 규칙 기반 프로그램은 사람이 동작을 코드로 적는다. machine learning 모델은 사람이 모델의 틀과 학습 방법과 데이터를 주고, 동작을 정하는 숫자인 weight(가중치)는 학습이 채운다.
- deep learning은 입력에서 무엇을 볼지, 곧 feature(특징)까지 데이터에서 배운다. 그래서 사람이 feature를 설계하기 어려운 사진·음성·글에서 강하다.

## 1. 세 이름의 포함 관계

### 1.1 AI: 분야 전체의 이름

「artificial intelligence」라는 이름은 John McCarthy, Marvin Minsky, Nathaniel Rochester, Claude Shannon이 1955년에 쓴 연구 제안서의 제목에 나온다. 1956년 여름 Dartmouth College에서 artificial intelligence를 함께 연구하자고 제안한 문서다. 제안서는 학습을 비롯한 지능의 모든 측면을 원리적으로는 기계가 흉내 낼 수 있을 만큼 정확히 기술할 수 있다는 추측을 연구의 바탕으로 삼았다. 그리고 기계가 언어를 쓰고, 추상과 개념을 만들고, 당시에는 사람만 풀던 종류의 문제를 풀고, 스스로 나아지게 하는 방법을 찾겠다고 했다 [@McCarthy1955].

이처럼 AI는 특정 기술이 아니라 목표에 붙은 이름이다. 그 목표에 다가가는 방법은 여러 가지다. 사람이 아는 지식을 규칙으로 적어 넣는 방법도 AI이고, 데이터에서 배우게 하는 방법도 AI다.

> **표준과 관례** 이 책은 AI를 「사람의 지능이 필요하다고 여기는 일을 컴퓨터가 하게 만드는 분야 전체」라는 넓은 뜻으로 쓴다. 특정 문헌의 정의를 옮긴 것이 아니라 이 책이 고른 작업 정의다.

### 1.2 machine learning: 데이터에서 배우는 방법

1959년 Arthur Samuel은 「Some Studies in Machine Learning Using the Game of Checkers」라는 논문에서 체커(체스판에서 두는 보드게임) 프로그램을 학습시킨 결과를 보고했다. Samuel은 프로그램에 게임 규칙, 이기는 쪽으로 밀고 나아가게 하는 방향 감각, 그리고 게임과 관계있을 것으로 보이는 항목의 목록만 주었다. 각 항목이 유리하게 작용하는지와 얼마나 중요한지는 정해 주지 않았다. 그런데도 프로그램은 8~10시간 동안 게임을 두며 배운 끝에 그것을 짠 사람보다 체커를 잘 두게 되었다 [@Samuel1959]. Samuel은 문제를 푸는 방법을 사람이 아주 세세하고 정확하게 지정하는 일은 시간과 비용이 많이 든다고 보았다. 그리고 컴퓨터가 스스로 겪은 일에서 배우도록 프로그래밍하면 결국 그런 세세한 프로그래밍의 상당 부분이 필요 없어질 것이라고 썼다 [@Samuel1959].

Tom Mitchell의 machine learning 교과서는 학습을 다음과 같이 정의한다 [@Mitchell1997].

> **핵심** 어떤 task(과제) T에서 performance measure(성능 척도) P로 잰 성능이 experience(경험) E를 쌓을수록 나아지면, 그 프로그램은 E로부터 배운다고 한다.

Mitchell이 든 예는 체커다.

| 요소 | 체커 프로그램 |
|---|---|
| task T | 체커 두기 |
| performance measure P | 상대와 둔 게임에서 이긴 비율 |
| experience E | 자기 자신과 연습 게임 두기 |

이 정의에는 「사람처럼 생각한다」 같은 말이 없다. 정해 둔 task에서, 정해 둔 performance measure로 재었을 때, experience가 쌓일수록 점수가 오르면 배운 것이다. machine learning을 공학으로 다룰 수 있는 이유가 여기에 있다. 무엇을 풀지, 무엇으로 잴지, 무엇으로 배울지를 정하면 학습이 되었는지 숫자로 확인할 수 있다.

### 1.3 deep learning: 여러 layer로 쌓아 배우는 방법

deep learning은 machine learning의 한 분야다. 복잡한 개념을 더 단순한 개념들을 조합해 쌓아 가는 방식으로 배운다. 이렇게 쌓인 개념을 그래프로 그리면 layer가 여러 겹인 깊은(deep) 그래프가 된다. 이름이 deep learning인 까닭이다 [@Goodfellow2016]. 모델에서 layer는 입력이나 앞 layer의 결과를 받아 단순한 계산 하나를 하고, 그 결과를 다음 layer로 넘기는 계산 단위다. 이렇게 layer를 쌓는 모델이 neural network다. neural network는 뇌의 신경세포에서 이름을 따왔지만, 뇌를 그대로 흉내 낸 모형이 아니라 수학 함수를 이어 붙인 계산이다 [@Goodfellow2016].

> **표준과 관례** AI ⊃ machine learning ⊃ deep learning이라는 포함 관계는 Goodfellow 등의 교과서가 쓰는 정리다 [@Goodfellow2016]. 이 교과서는 machine learning과 deep learning 사이에 representation learning(표현 학습)이라는 영역을 하나 더 두어 AI ⊃ machine learning ⊃ representation learning ⊃ deep learning으로 그린다. representation learning은 §3에서 다룬다.

```mermaid
flowchart TB
  subgraph AI["AI"]
    subgraph ML["machine learning"]
      DL["deep learning"]
    end
  end
```

그림: AI·machine learning·deep learning의 포함 관계. 바깥 상자일수록 넓은 이름이다. 각 영역의 예는 아래 표에 있다.

| 예 | AI | machine learning | deep learning |
|---|---|---|---|
| 체스 규칙과 수 읽기로 두는 체스 프로그램 | 예 | 아니오 | 아니오 |
| knowledge base(지식 베이스) 시스템([§2.1](#21-규칙-기반-프로그램)) | 예 | 아니오 | 아니오 |
| 사람이 고른 단어 feature로, 스팸 표시가 된 메일에서 배우는 스팸 필터 | 예 | 예 | 아니오 |
| 사진의 픽셀을 그대로 받아 여러 layer를 거쳐 물체를 알아보는 모델 | 예 | 예 | 예 |
| ChatGPT 같은 대화형 language model(언어 모델) | 예 | 예 | 예 |

표에 나온 feature는 입력에서 뽑아 모델에 넣는 정보 조각으로, [§3.1](#31-고전-machine-learning은-feature를-사람이-고른다)에서 다룬다.

language model은 글에서 뒤에 올 말이 무엇일지 확률로 예측하는 모델이다. ChatGPT는 GPT 계열의 language model을 대화에 맞게 고친 것이다. 이런 language model은 주로 layer를 아주 깊게 쌓은 neural network로 만든다 [@Zhao2023].

## 2. 규칙을 짜 넣은 프로그램과 데이터로 배우는 모델

### 2.1 규칙 기반 프로그램

스팸 메일을 거르는 프로그램을 짠다고 하자. 가장 먼저 떠오르는 방법은 규칙을 적는 것이다. 「제목에 '무료'가 있고 보낸 사람이 주소록에 없으면 스팸」처럼 조건문을 쌓는다. 동작은 전부 사람이 쓴 코드에 있다. 결과가 틀리면 어느 규칙이 틀렸는지 찾아 고치면 된다.

규칙을 말로 다 적을 수 있는 문제라면 대개 이 방법이 낫다. 세금 계산이나 체스에서 말이 움직일 수 있는 칸 검사가 그렇다. 체스는 64칸과 32개의 말, 정해진 이동 규칙으로 완전히 기술된다. 사람에게는 어려운 추상적·형식적 task가 컴퓨터에게는 오히려 쉬운 편이다 [@Goodfellow2016].

어려운 것은 사람에게 쉬운 task다. 얼굴을 알아보거나 말소리를 알아듣는 일은 사람이 직관으로 해내지만, 어떻게 하는지 형식적인 규칙으로 적기는 어렵다 [@Goodfellow2016]. 세상에 관한 지식을 형식 언어로 적어 넣고 논리 규칙으로 추론하게 하는 knowledge base 방식의 AI 프로젝트들이 있었지만, 큰 성공을 거두지 못했다. 사람이 세상을 정확히 기술할 만큼 복잡한 규칙을 만들어 내기 어려웠기 때문이다 [@Goodfellow2016].

스팸 필터도 비슷한 벽에 부딪힌다. 규칙이 쌓여 복잡해질수록 유지보수하기 어려워진다. 게다가 스팸 거르기는 보내는 쪽과 벌이는 싸움이라, 무엇을 보고 거를지가 계속 바뀐다 [@Zinkevich2025].

### 2.2 데이터로 배우는 모델

machine learning에서는 규칙을 직접 쓰지 않는다. 대신 다음을 정한다.

1. **모델의 틀.** 입력을 받아 출력을 내는 계산의 모양이다. 계산 안에는 학습으로 값을 정할 숫자(weight)가 들어 있다.
2. **학습 방법.** 흔히 쓰는 것은 모델이 낸 답을 정답과 비교해 weight를 조금씩 고치는 절차다.
3. **데이터.** 「이 메일은 스팸, 이 메일은 정상」처럼 정답인 label(라벨)이 붙은 예시를 많이 모은다.

이 목록은 스팸 필터처럼 정답이 붙은 예시로 배우는 경우다. Mitchell의 체커 예에서는 정답을 알려 주는 사람 없이 프로그램이 스스로 게임을 두고, 게임을 결국 이겼는지 졌는지만 보고 배운다 [@Mitchell1997]. 학습 방법의 여러 종류는 [1.4](01-04-training-methods-map.md)에서 다룬다.

학습을 돌리면 weight가 정해지고, 그 weight를 담은 모델이 새 메일을 받아 스팸인지 판단한다. 소프트웨어로 말하면 모델은 함수이고, 그 함수의 몸통 중 동작을 좌우하는 숫자를 사람이 아니라 학습이 채운다. 모델을 돌리는 코드와 학습 코드는 여전히 사람이 쓴다.

스팸 필터로 숫자를 넣어 보자. 메일마다 두 값을 잰다. $x_1$은 「'무료'라는 단어가 있으면 1, 없으면 0」이고, $x_2$는 「링크 수」다. 모델의 틀은 다음 식이고, 점수 $\text{score}$가 0보다 크면 스팸, 아니면 정상으로 판단한다.

$$\text{score} = w_0 + w_1 x_1 + w_2 x_2$$

여기서 $x_1$·$x_2$는 위에서 잰 두 값이다. $w_0$은 두 값이 모두 0일 때의 기본 점수이고, $w_1$·$w_2$는 각각 $x_1$·$x_2$에 곱해 점수를 얼마나 움직일지 정하는 수다. 사람이 정한 것은 이 식의 모양과, $x_1$·$x_2$로 무엇을 잴지다. $w_0$·$w_1$·$w_2$가 weight이고, 그 값은 학습이 정한다.

학습 결과 $w_0 = -2$, $w_1 = 2$, $w_2 = 0.5$가 되었다고 하자. '무료'가 있고 링크가 3개인 메일은 $\text{score} = -2 + 2 \cdot 1 + 0.5 \cdot 3 = 1.5$로 0보다 크므로 스팸이다. '무료'가 없고 링크가 1개인 메일은 $\text{score} = -2 + 2 \cdot 0 + 0.5 \cdot 1 = -1.5$이므로 정상이다. 이 weight로 정해지는 동작을 말로 풀면 「'무료'가 있으면 링크가 하나만 있어도 스팸, '무료'가 없으면 링크가 5개 이상일 때 스팸」이다. 이 경계는 기본 점수 $w_0 = -2$에서 나온다. '무료'가 없으면 링크 하나가 0.5씩 보태는 점수로 −2를 넘어야 하는데, 링크가 4개면 점수가 정확히 0이라 아직 정상이고 5개가 되어야 0.5로 0을 넘는다. 규칙 기반이라면 이런 조건문을 사람이 생각해 적는다. machine learning에서는 아무 단서가 없을 때의 기본 점수($w_0$), '무료'가 얼마나 스팸 쪽으로 기울게 하는지($w_1$), 링크 하나가 얼마나 보태는지($w_2$)를 학습이 예시에서 찾는다.

```mermaid
flowchart TB
  subgraph R["규칙 기반"]
    R1["입력"] --> R2["사람이 쓴 규칙"] --> R3["출력"]
  end
  subgraph L["machine learning"]
    L1["label이 붙은 예시"] --> L2["학습"] --> L3["weight가 정해진 모델"]
    L4["새 입력"] --> L3 --> L5["출력"]
  end
```

그림: 규칙 기반 프로그램은 사람이 쓴 규칙이 입력을 출력으로 바꾼다. label이 붙은 예시로 배우는 machine learning은 먼저 학습해 모델을 만들고, 그 모델이 새 입력을 출력으로 바꾼다.

| | 규칙 기반 프로그램 | machine learning 모델 |
|---|---|---|
| 동작을 정하는 것 | 사람이 쓴 규칙 | 학습으로 정해진 weight |
| 사람이 하는 일 | 규칙을 생각해 코드로 적는다 | 모델의 틀, 학습 방법, 데이터를 정한다 |
| 동작을 바꾸려면 | 규칙을 고친다 | 데이터를 바꾸거나 더해 다시 학습한다 |
| 잘 맞는 문제 | 규칙을 말로 다 적을 수 있는 문제 | 예시는 많이 모을 수 있지만 규칙을 적기 어려운 문제 |
| 틀렸을 때 | 어느 규칙이 틀렸는지 찾아 고친다 | 원인이 코드에 바로 보이지 않는다. 데이터와 학습 과정을 살펴야 한다 |

> **주의** machine learning 모델은 학습한 데이터와 비슷한 입력에서는 잘 맞지만, 많이 다른 입력에서는 틀리기 쉽다. 규칙 기반 프로그램처럼 「이 조건이면 반드시 이렇게 된다」를 보장하지 않는다. 그래서 모델은 성능을 숫자로 재어 확인한 뒤에 쓴다.

## 3. deep learning은 무엇이 더 다른가: feature까지 배운다

### 3.1 고전 machine learning은 feature를 사람이 고른다

고전 machine learning에서는 사람이 입력에서 쓸모 있는 정보 조각을 골라 모델에 넣는다. 이 정보 조각을 feature라고 한다. 스팸 필터라면 「'무료'라는 단어가 있나」「링크가 몇 개인가」 같은 것이다. §2.2 스팸 점수 식의 $x_1$·$x_2$가 바로 이런 feature다.

§1.2의 Samuel도 같은 방식으로 일했다. 그의 프로그램은 말의 배치가 가진 여러 성질을 숫자로 잰 값에 각각의 상대적 중요도를 정하는 coefficient(계수)를 곱해 더한 식으로 배치를 평가했고, 게임을 두며 그 coefficient를 고쳤다 [@Samuel1959]. 사람이 준 성질의 목록이 feature이고, 학습이 정한 coefficient가 weight다.

이런 모델의 성능은 어떤 feature를 주느냐에 크게 달린다. Goodfellow 등은 의사가 정리해 준 환자 정보(feature)로 제왕절개 권고 여부를 판단하는 logistic regression(로지스틱 회귀) 모델을 예로 든다. logistic regression([3.9장 §2](../part03-ml-basics/03-09-classical-ml.md#2-linear-regression에서-logistic-regression으로))은 feature마다 weight를 곱해 더한 값을 정해진 함수 하나에 넣어 결과를 내는 단순한 machine learning 모델이다. §2.2의 스팸 점수가 이 「곱해 더한 값」에 해당한다. 이 모델은 feature와 결과의 관계는 배우지만 feature를 어떻게 정할지는 바꾸지 못한다. 정리된 정보 대신 MRI 영상의 픽셀을 그대로 주면 쓸 만한 예측을 하지 못한다. 픽셀 하나하나는 결과와 거의 관계가 없기 때문이다 [@Goodfellow2016].

문제는 많은 task에서 어떤 feature를 뽑아야 할지 사람도 알기 어렵다는 것이다. 사진에서 자동차를 찾고 싶어 「바퀴가 있다」를 feature로 쓰려 해도, 바퀴가 어떻게 생겼는지를 픽셀 값으로 정확히 기술하기 어렵다. 그림자가 지거나 빛이 반사되거나 일부가 가려지면 같은 바퀴도 전혀 다른 픽셀이 된다 [@Goodfellow2016].

### 3.2 deep learning은 feature를 layer마다 쌓아 배운다

representation learning은 feature를 사람이 고르지 않고 데이터에서 배우게 하는 방법이다. 여기서 representation(표현)은 모델이 입력을 나타내는 방식, 곧 배운 feature들을 말한다. representation learning의 대표 예는 autoencoder(오토인코더)다 [@Goodfellow2016]. autoencoder는 입력을 다른 representation으로 바꾸는 encoder(인코더)와, 그 representation을 원래 형식으로 되돌리는 decoder(디코더)를 이은 것이다. 입력이 encoder와 decoder를 거친 뒤에도 정보가 되도록 많이 남게 학습한다 [@Goodfellow2016]. 이와 함께 새 representation이 여러 좋은 성질을 갖도록 학습하며, 어떤 성질을 바라느냐에 따라 autoencoder의 종류가 갈린다 [@Goodfellow2016]. 정보를 남기는 조건만 있으면 입력을 그대로 베껴 내놓아도 목표를 채우므로, 새로 배우는 것이 없다. 두 조건을 함께 채우도록 배운 encoder의 representation이 사람이 고르지 않은 feature 구실을 한다. Goodfellow 등은 layer를 깊게 쌓지 않은 얕은(shallow) autoencoder를 deep learning이 아닌 representation learning의 예로 든다 [@Goodfellow2016].

deep learning은 representation learning을 여러 layer로 쌓는다. 앞쪽 layer가 단순한 feature를 만들면 다음 layer는 그것을 조합해 더 추상적인 feature를 만든다.

사진을 알아보는 deep learning 모델을 예로 들면 다음과 같다 [@Goodfellow2016].

```mermaid
flowchart LR
  P["픽셀"] --> E["밝기가 바뀌는 경계"] --> C["모서리와 윤곽"] --> O["물체의 부분"] --> I["물체가 무엇인가<br/>자동차·사람·동물"]
```

그림: 사진을 알아보는 deep learning 모델. 입력인 픽셀과 출력인 「물체가 무엇인가」 사이의 layer들은 뒤쪽으로 갈수록 더 추상적인 feature를 뽑는다. 이 feature들의 값은 데이터에 주어지지 않으므로, 어떤 feature가 쓸모 있는지는 모델이 학습하며 정한다.

정리하면 방식마다 사람이 설계하는 부분과 데이터에서 배우는 부분이 다르다 [@Goodfellow2016].

| 방식 | 사람이 설계하는 것 | 데이터에서 배우는 것 |
|---|---|---|
| 규칙 기반 프로그램 | 입력에서 출력까지의 프로그램 전체 | 없음 |
| 고전 machine learning | feature | feature에서 출력을 내는 계산 |
| representation learning | 모델 구조와 학습 과정(feature는 설계하지 않는다) | feature와, feature에서 출력을 내는 계산 |
| deep learning | 모델 구조와 학습 과정(feature는 설계하지 않는다) | 단순한 feature, 그 위에 여러 layer로 쌓은 더 추상적인 feature, 출력을 내는 계산 |

물론 deep learning에서도 사람이 정하는 것은 많다. layer를 몇 개 어떻게 쌓을지, 어떤 데이터로 어떻게 학습할지는 사람이 정한다. 사람이 설계하는 일의 중심이 feature에서 모델 구조와 학습 과정으로 옮겨 간 것이다. 이 책의 2~14부가 그 설계를 배우는 과정이다.

> **표준과 관례** layer가 몇 개 이상이어야 deep인지 합의된 기준은 없다. deep learning은 고전 machine learning보다 학습한 함수나 개념을 더 여러 번 이어 붙인 모델을 다루는 분야라고 보면 된다 [@Goodfellow2016].

## 4. deep learning은 어떻게 핵심 기술이 되었나

neural network 실험은 1950년대부터 있었다. 그런데도 deep learning이 핵심 기술로 널리 인정받은 것은 그보다 훨씬 뒤다. Goodfellow 등은 그 이유로 학습 알고리즘보다 자원의 변화를 꼽는다. 복잡한 task에서 사람 수준에 이른 학습 알고리즘들(2016년 기준)은 1980년대에 작은 문제에서 고전하던 알고리즘과 거의 같다. 다만 그 알고리즘으로 학습하는 모델 쪽에는 아주 깊은 구조를 학습하기 쉽게 하는 변화가 있었다. 예를 들어 [1.5장 §2.1](01-05-landmark-models.md#21-resnet-아주-깊은-cnn을-학습할-수-있게)의 ResNet은 layer 몇 개를 건너뛰는 지름길인 residual connection(잔차 연결)을 내어 아주 깊은 neural network도 학습하기 쉽게 했다 [@He2016]. 가장 큰 변화는 그 알고리즘에 필요한 자원을 줄 수 있게 된 것이다 [@Goodfellow2016].

- **데이터.** 연구에서 기준으로 쓰는 dataset(데이터셋)의 크기가 1980~1990년대의 예시 수만 개 규모에서 2000년대 말~2010년대 전반의 수십만~수천만 개 규모로 커졌다.
- **계산.** 더 빠른 CPU, 범용으로 쓸 수 있는 graphics processing unit(GPU, 그래픽 처리 장치, [1.6](01-06-industry-stack.md)), 분산 계산 소프트웨어 덕분에 훨씬 큰 모델을 돌릴 수 있게 되었다. GPU는 원래 그래픽용으로 만든 칩으로 많은 계산을 나란히 하도록 설계되었는데, neural network의 계산에도 같은 성질이 필요하다 [@Goodfellow2016].

Goodfellow 등에 따르면 더 큰 neural network는 더 복잡한 task에서 더 높은 정확도를 낼 수 있다 [@Goodfellow2016]. 데이터와 계산, 이 두 자원이 갖춰지면서 deep learning은 사진 속 물체 알아보기와 말소리 알아듣기에서 그전 방법들을 크게 앞섰다 [@Goodfellow2016]. 이 책이 다루는 모델 대부분도 deep learning 모델이다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| AI와 machine learning | AI가 더 넓다. 규칙과 수 읽기로 동작하는 프로그램도 AI다. machine learning은 그중 데이터에서 배우는 방법이다 |
| machine learning과 deep learning | deep learning은 machine learning의 한 분야다. deep learning이 아닌 machine learning 방법([3.9장 §1](../part03-ml-basics/03-09-classical-ml.md#1-왜-고전-모델을-보나))도 여전히 쓰인다 |
| 모델과 프로그램 | 모델도 프로그램 안에서 돌아가는 함수다. 다른 점은 동작을 좌우하는 숫자(weight)를 사람이 아니라 학습이 정한다는 것이다 |
| neural network와 뇌 | 이름은 뇌의 신경세포에서 따왔지만, 뇌를 그대로 흉내 내려는 모형이 아니다. 선형대수·확률·최적화 같은 수학에 기대어 만든 계산이다 |

## 정리

- 이 책에서 AI는 사람의 지능이 필요하다고 여기는 일을 컴퓨터가 하게 만드는 분야 전체를 가리킨다. machine learning은 그중 데이터에서 배우는 방법, deep learning은 그중 여러 layer의 neural network로 배우는 방법이다. 포함 관계는 AI ⊃ machine learning ⊃ deep learning이다.
- 규칙 기반 프로그램은 사람이 동작을 코드로 적고, machine learning 모델은 사람이 정한 틀 안의 weight를 학습이 채운다.
- 프로그램이 배운다는 것은 정해 둔 task T에서 performance measure P로 잰 성능이 experience E를 쌓을수록 나아진다는 뜻이다.
- 고전 machine learning은 feature를 사람이 고르고, deep learning은 feature까지 layer마다 쌓아 데이터에서 배운다.
- deep learning이 널리 쓰이고 쓸모가 커진 것은 주로 더 강력한 컴퓨터, 더 큰 dataset, 더 깊은 neural network를 학습시키는 기법 덕분이다.

## 확인 문제

1. 다음 각각이 AI·machine learning·deep learning 중 가장 안쪽으로 어디에 드는지 말하라.
   (a) 체스 규칙과 수 읽기로 두는 체스 프로그램
   (b) 사람이 고른 단어 feature로, 스팸 표시가 된 메일에서 배우는 스팸 필터
   (c) 사진의 픽셀을 그대로 받아 여러 layer를 거쳐 물체를 알아보는 모델
2. Mitchell의 정의에서 task T, performance measure P, experience E를 스팸 필터에 대입하라.
3. 규칙 기반 스팸 필터는 쓸수록 관리가 어려워진다. 이유를 하나 들고, machine learning 필터는 같은 상황에 어떻게 대응하는지 말하라.
4. 고전 machine learning과 deep learning에서 사람이 설계하는 것과 데이터에서 배우는 것은 각각 무엇인가?

<details>
<summary>답</summary>

1. (a) AI. 사람이 준 규칙과 수 읽기로 동작하고 데이터에서 배우지 않는다. (b) machine learning. 데이터에서 배우지만 feature는 사람이 골랐다. (c) deep learning. 픽셀에서 시작해 feature까지 여러 layer로 배운다.
2. task T: 메일을 스팸과 정상으로 나누기. performance measure P: 맞게 나눈 메일의 비율. experience E: 사람이 스팸인지 아닌지 표시해 둔 메일 묶음.
3. 규칙이 쌓여 복잡해질수록 유지보수하기 어렵고, 스팸을 보내는 쪽이 바뀌면 무엇을 보고 거를지도 바뀌어 사람이 규칙을 다시 써야 한다. machine learning 필터는 새 스팸에 label을 붙여 데이터에 더하고 다시 학습해 weight를 고친다. 다만 새로 살펴야 할 단서가 생기면, 고전 machine learning에서는 그 feature를 사람이 더해야 한다.
4. 고전 machine learning: 사람이 feature를 설계하고, feature에서 출력을 내는 계산을 데이터에서 배운다. deep learning: 단순한 feature부터 추상적인 feature, 출력을 내는 계산까지 데이터에서 배운다. 사람은 모델 구조와 학습 방법, 데이터를 정한다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 1장. 규칙 기반 프로그램, 고전 machine learning, representation learning, deep learning의 관계를 그림으로 정리한다
- [@Mitchell1997] 1장. task·performance measure·experience로 학습을 정의하고 여러 학습 문제에 대입한다
- [@Samuel1959] 체커 프로그램이 그것을 짠 사람보다 잘 두도록 학습시킨 1959년 연구. machine learning 절차 두 가지를 살펴본다
- [@McCarthy1955] 1956년 Dartmouth 여름 연구 프로젝트의 제안서. 함께 연구할 문제 일곱 가지와 네 제안자 각자의 연구 계획을 적었다
