# 4.1 batch·step·epoch: training loop의 단위

> **수준** L2 · **선수** [3.2 직접 만들기: NumPy로 linear regression과 gradient descent](../part03-ml-basics/03-02-build-linear-regression.md) · **이 장의 질문** batch·step·iteration·epoch는 어떻게 다른가? 학습 진행률과 로그는 어떻게 읽나?

## 한눈에

- [3.2장](../part03-ml-basics/03-02-build-linear-regression.md)의 gradient descent(경사 하강법)는 한 걸음마다 학습 데이터 전체를 썼다. 데이터가 크면 그 한 걸음이 비싸다. 그래서 학습은 데이터를 batch(배치)로 나누고, batch 하나로 구한 gradient(기울기)로 한 걸음씩 간다.
- step은 parameter(파라미터)를 한 번 고치는 것이고, iteration(반복)도 흔히 같은 뜻으로 쓴다. epoch은 학습 데이터 전체를 한 번 도는 것이다. 예제 $m$개를 batch 크기 $B$로 나누고 batch마다 update가 한 번이면 한 epoch은 $\lceil m/B \rceil$ step이고, 마지막의 작은 batch를 버리면 $\lfloor m/B \rfloor$ step이다.
- batch는 데이터를 섞어서 만든다. label(라벨) 순서로 정렬된 데이터를 섞지 않으면 class가 바뀌는 경계의 batch 말고는 batch마다 한 class(클래스)만 들어간다. PyTorch의 `DataLoader`는 `shuffle=True`면 epoch마다 다시 섞고, `generator`의 seed(시드)를 고정하면 섞는 순서가 재현된다.
- 로그의 숫자는 무엇으로 쟀는지 알고 읽는다. step loss(손실)는 batch 하나로 잰 값이라 흔들린다. epoch 평균 loss는 weight(가중치)가 바뀌는 동안 모은 값이라 loss가 줄어드는 동안에는 epoch 끝에 다시 잰 loss보다 대개 크게 나온다. throughput(처리량)과 남은 시간은 step 수·batch 크기·걸린 시간으로 계산한다.

## 1. 데이터 전체로 한 걸음은 비싸다

[3.2장 §5](../part03-ml-basics/03-02-build-linear-regression.md#5-학습-루프)의 training loop(학습 루프)는 반복마다 예제 100개를 모두 써서 gradient 하나를 만들고 한 걸음을 갔다. loss $J$가 예제마다의 loss를 평균한 값이라서, 그 gradient도 예제마다의 gradient를 평균한 값이다. 예제가 100개면 문제가 없다. 그러나 Goodfellow 등은 이 평균을 정확히 계산하려면 dataset(데이터셋)의 모든 예제에서 모델을 계산해야 해서 매우 비싸다고 적는다 [@Goodfellow2016]. Google의 Machine Learning Crash Course도 예제가 수십만에서 수백만 개인 dataset에서는 update마다 데이터 전체로 loss를 구하는 것이 실용적이지 않다고 설명한다 [@Google2026f].

메모리도 한계다. 한 번에 계산하는 예제를 모두 병렬로 처리하면 메모리가 그 예제 수에 비례해 늘고, 많은 하드웨어에서 이것이 한 번에 넣을 수 있는 예제 수를 제한한다 [@Goodfellow2016]. [2.6장 §1.1](../part02-math-and-tools/02-06-dev-environment.md#11-메모리-학습에-필요한-것이-다-들어가나)에서 본 대로, 학습 중 메모리에 올라가는 것 가운데 batch 크기에 따라 커지는 것이 activation이다.

그래서 실제로는 dataset에서 예제를 적게 무작위로 뽑아, 그 예제들로만 평균을 내어 gradient를 어림한다 [@Goodfellow2016]. 일부로 어림한 gradient는 데이터 전체의 gradient와 다르다. 그래도 Goodfellow 등은 대부분의 optimization(최적화) 알고리즘이 정확한 gradient를 천천히 구할 때보다 어림한 gradient를 빨리 구할 때 훨씬 빨리 수렴한다고 적는다 [@Goodfellow2016]. 다만 이 비교는 update 횟수가 아니라 총 계산량 기준이다 [@Goodfellow2016]. 어림이 얼마나 정확하고 batch 크기에 따라 어떻게 달라지는지는 [4.5장 §1.2](04-05-optimizers-learning-rate.md#12-batch-gradient는-전체-gradient의-어림이다)에서 본다. 이 장은 데이터를 나눠 쓸 때 생기는 단위와, 그 단위로 로그를 읽는 법을 다룬다.

## 2. batch와 mini-batch

### 2.1 batch: 한 번에 함께 계산하는 예제 묶음

Google의 용어집은 batch를 training iteration 한 번에 쓰는 예제의 집합으로 정의한다 [@Google2026]. batch size(배치 크기)는 batch 안의 예제 수다. batch size가 100이면 모델은 iteration마다 예제 100개를 처리한다 [@Google2026]. [2.1장 §3.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#31-사진-높이너비channel)에서 tensor(텐서)의 맨 앞 axis(축)에 둔 묶음(batch)을 학습에 쓰는 경우다.

이 장부터 배열의 맨 앞 축은 예제 수 `m`이 아니라 batch 크기 `B`다([3.1장 §2.2](../part03-ml-basics/03-01-model-loss-optimization.md#22-예제-하나의-loss와-평균-j)). 입력 batch는 shape `(B, D)`, 정답과 예측은 `(B,)`다. $m$은 계속 학습 데이터 전체의 예제 수를 가리킨다. [3.9장 §2.2](../part03-ml-basics/03-09-classical-ml.md#22-binary-cross-entropy를-gradient-descent로-줄인다)의 logistic regression(로지스틱 회귀) gradient를 batch 하나로 쓰면 다음과 같다.

$$\nabla_{\mathbf{w}} J = \frac{1}{B}\mathbf{X}^\top(\mathbf{q} - \mathbf{y}), \qquad \frac{\partial J}{\partial b} = \frac{1}{B}\sum_{i=1}^{B}\big(q^{(i)} - y^{(i)}\big)$$

$\mathbf{X}$는 batch의 입력을 행으로 쌓은 `(B, D)` matrix(행렬)다. $\mathbf{q}$와 $\mathbf{y}$는 batch 예제들의 class 1 확률 예측과 정답을 모은 `(B,)` vector(벡터)이고, $J$는 batch 안에서 평균한 binary cross-entropy(이진 교차 엔트로피)다. 식의 모양은 3.9장과 같다. 평균을 내는 예제가 $m$개에서 $B$개로 바뀌었을 뿐이다. §6의 실험이 이 식을 그대로 update에 쓴다.

### 2.2 batch라는 말의 두 뜻

문헌에서 batch는 두 뜻으로 쓰인다. Goodfellow 등은 training set(학습 세트) 전체를 쓰는 optimization 알고리즘을 batch 또는 deterministic gradient method라 부른다 [@Goodfellow2016]. 모든 training 예제를 한꺼번에 큰 batch로 처리하기 때문이다 [@Goodfellow2016]. 같은 책은 「batch」라는 말이 mini-batch(미니배치)를 쓰는 stochastic gradient descent(SGD, 확률적 경사 하강법)의 예제 묶음을 가리킬 때도 흔히 쓰여 헷갈릴 수 있다고 적는다 [@Goodfellow2016]. 보통 「batch gradient descent」는 training set 전체를 쓴다는 뜻이지만, 예제 묶음을 가리키는 「batch」에는 그런 뜻이 없다 [@Goodfellow2016]. 그 묶음의 크기를 「batch size」라 부르는 것이 흔하다 [@Goodfellow2016].

예제를 한 번에 하나만 쓰는 알고리즘은 stochastic 또는 online method라 부른다 [@Goodfellow2016]. online은 보통 고정된 training set을 여러 번 도는 경우가 아니라 계속 생기는 예제의 흐름에서 뽑는 경우에 쓴다 [@Goodfellow2016]. deep learning(딥러닝) 알고리즘은 대부분 하나보다 많고 전체보다 적은 예제를 쓴다. 이것을 전통적으로 mini-batch 또는 mini-batch stochastic method라 불렀다(Goodfellow 등의 표기로는 minibatch) [@Goodfellow2016]. 2016년에 나온 이 책은 이제는 그냥 stochastic method라 부르는 것이 흔하다고 적는다 [@Goodfellow2016].

Google의 용어집은 batch 크기로 나눈 세 전략을 든다 [@Google2026].

| 전략 | batch 크기 | Google 용어집의 설명 |
|---|---|---|
| SGD | 1 | training set에서 균일하게 무작위로 고른 예제 하나로 학습한다 [@Google2026] |
| full batch | training set 전체 | 보통 비효율적이다 [@Google2026] |
| mini-batch(미니배치) | 보통 10~1,000 | 보통 가장 효율적이다 [@Google2026] |

> **표준과 관례** 이 책에서 batch는 loss와 gradient를 한 번에 함께 계산하는 예제 묶음이고, mini-batch와 같은 뜻이다. 보통 batch 하나에 update가 한 번이다. 여러 batch의 gradient를 모아 한 번 update하면(§3.1), update 한 번에 쓴 예제 수는 effective batch size(유효 배치 크기)라 부른다 [@HuggingFace2026h]. training set 전체를 한 번에 쓰는 경우는 full batch라 부른다. Google의 용어집 안에서도 batch의 뜻이 갈린다. batch 항목은 iteration 한 번에 쓰는 예제 집합이다 [@Google2026]. mini-batch 항목은 iteration 한 번에 처리하는, batch에서 무작위로 고른 작은 부분집합이다 [@Google2026]. 뒤 항목의 batch는 training set 전체를 가리킨다. SGD라는 이름도 갈린다. Google 용어집은 앞에 아무것도 붙지 않은 SGD를 batch 크기 1로 정의하고, mini-batch를 쓰는 방법은 mini-batch stochastic gradient descent로 따로 부른다 [@Google2026]. Goodfellow 등은 mini-batch를 쓰는 방법까지 그냥 stochastic method라 부른다 [@Goodfellow2016]. 코드에서 batch 크기는 헷갈릴 일이 적다. §3.2에서 쓰는 PyTorch `DataLoader`의 `batch_size`는 batch마다 읽을 sample 수다 [@PyTorch2026c]. SGD는 [4.5장 §1](04-05-optimizers-learning-rate.md#1-sgd-일부로-구한-gradient)에서 자세히 본다.

### 2.3 batch 크기는 hyperparameter다

Google의 Machine Learning Crash Course는 learning rate(학습률)·batch size·epoch 수를 흔한 세 hyperparameter(하이퍼파라미터)로 든다 [@Google2026f]. batch size는 모델이 weight와 bias(편향)를 고치기 전에 처리하는 예제 수다 [@Google2026f]. [3.1장 §4.1](../part03-ml-basics/03-01-model-loss-optimization.md#41-정의)의 정의대로 학습이 고치지 않고 학습 전에 정하는 값이다.

batch 크기를 고를 때는 하드웨어부터 본다. 아주 작은 batch는 multicore 하드웨어를 보통 다 쓰지 못한다. 그래서 그보다 줄여도 batch 하나의 처리 시간이 줄지 않는 최소 크기가 있다 [@Goodfellow2016]. 위로는 §1의 메모리가 한계다. Goodfellow 등은 graphics processing unit(GPU, 그래픽 처리 장치)에서 batch 크기를 2의 거듭제곱으로 두면 실행이 더 빠른 경우가 흔하고, 흔한 값은 32~256이며 큰 모델에서는 16을 시도하기도 한다고 적는다 [@Goodfellow2016]. 이 값들은 관례다. batch 크기가 gradient의 어림과 learning rate 고르기를 어떻게 바꾸는지는 [4.5장 §1.2](04-05-optimizers-learning-rate.md#12-batch-gradient는-전체-gradient의-어림이다)와 [§6.3](04-05-optimizers-learning-rate.md#63-batch-크기와-learning-rate)에서 본다.

## 3. step·iteration·epoch

### 3.1 step: update 한 번

Google의 용어집은 iteration을 학습 중 모델 parameter(weight와 bias)를 한 번 고치는 것으로 정의한다 [@Google2026]. neural network(신경망) 학습에서 iteration 한 번은 batch 하나로 loss를 구하는 forward pass(순전파)와, loss와 learning rate로 parameter를 고치는 backward pass로 이루어진다 [@Google2026]. 같은 용어집의 step 항목은 batch 하나의 forward pass와 backward pass다 [@Google2026].

학습 도구의 step도 update를 센다. Hugging Face의 `Trainer`는 로그를 남기는 간격 `logging_steps`를 두 로그 사이의 update step 수로 정의한다 [@HuggingFace2026h]. 보통은 batch 하나마다 update 한 번이라 batch 수와 step 수가 같다. 여러 batch의 gradient를 모은 뒤 한 번 update하는 설정도 있다. `Trainer`의 `gradient_accumulation_steps`가 그 설정이고, 이때 effective batch size는 device(장치)당 batch 크기 × device 수 × `gradient_accumulation_steps`다 [@HuggingFace2026h]. 이 경우 로그의 step은 batch 수가 아니라 update 수다. 이 기법을 gradient accumulation(기울기 누적)이라 하고 [4.8장 §6](04-08-gpu-memory.md#6-gradient-accumulation)에서 본다.

> **표준과 관례** 이 책은 step을 parameter update 한 번으로 쓰고, iteration도 같은 뜻으로 읽는다. 위 Google 용어집의 backward pass는 update까지 넣은 말이고, PyTorch의 `backward()`는 gradient만 구한다. parameter는 그 뒤에 부르는 `optimizer.step()`이 고친다(§5) [@PyTorch2026c]. 이 책에서 backward pass는 gradient를 구하는 계산 단계의 이름이고, 그 단계에서 gradient를 계산하는 방법이 backpropagation(역전파)이다([4.3장 §1](04-03-backpropagation.md#1-거꾸로-한-번의-비용)). 위의 세 정의(Google의 iteration과 step, Hugging Face의 update step)가 같은 수를 세는 것은 batch 하나에 update가 한 번일 때다. gradient를 여러 batch에서 모으면 batch 수와 update 수가 갈리므로, 로그의 step이 무엇을 세는지 도구 문서에서 확인한다.

### 3.2 epoch: 데이터 전체를 한 번

Google의 용어집은 epoch을 모든 예제가 한 번씩 처리되도록 training set 전체를 한 번 도는 것으로 정의한다 [@Google2026]. 예제 수가 $m$이면 epoch 하나는 $m$/batch size번의 iteration이다 [@Google2026]. 예제 1,000개를 batch 크기 50으로 나누면 epoch 하나는 20 iteration이다 [@Google2026]. [3.2장 §5](../part03-ml-basics/03-02-build-linear-regression.md#5-학습-루프)의 「한 epoch은 (데이터 수 / batch 크기)번의 반복」도 이 정의다. 3.2장은 batch가 데이터 전체라 $B = m$이었고, 그래서 step 한 번이 곧 epoch 하나였다.

이 식은 나누어떨어질 때의 값이다. $m = 1000$, $B = 64$로 손으로 세어 본다. $1000/64 = 15.625$다. 64개짜리 batch 15개가 예제 960개를 쓰고 40개가 남는다. PyTorch의 `DataLoader`는 기본값 `drop_last=False`에서 남은 40개를 더 작은 마지막 batch로 낸다. `drop_last=True`면 dataset 크기가 batch 크기로 나누어떨어지지 않을 때 마지막의 불완전한 batch를 버린다 [@PyTorch2026c]. 그래서 epoch당 step 수는 마지막 batch를 버리지 않으면 올림 $\lceil m/B \rceil = 16$, 버리면 내림 $\lfloor m/B \rfloor = 15$다. 버리면 예제 40개가 그 epoch에서 쓰이지 않는다.

`DataLoader`로 확인한다. `TensorDataset`은 tensor들을 감싼 dataset이고, 예제 하나는 tensor들의 첫 축을 indexing해서 얻는다 [@PyTorch2026c]. sampler는 dataset에서 꺼낼 예제 index의 순서를 정하는 객체다 [@PyTorch2026c]. `DataLoader`는 dataset과 sampler를 묶어 dataset 위를 도는 iterable을 준다 [@PyTorch2026c]. 기본 동작은 꺼낸 예제들을 한 축이 batch 축인 tensor로 모으고, 그 축은 보통 첫 축이다 [@PyTorch2026c].

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(1000, 2)                       # m = 1000, D = 2
y = torch.randint(0, 2, (1000,)).float()
ds = TensorDataset(X, y)
for drop_last in (False, True):
    loader = DataLoader(ds, batch_size=64, drop_last=drop_last)
    shapes = [xb.shape for xb, yb in loader]
    seen = sum(s[0] for s in shapes)
    print(drop_last, len(loader), tuple(shapes[0]), tuple(shapes[-1]), seen)
```

```text
False 16 (64, 2) (40, 2) 1000
True 15 (64, 2) (64, 2) 960
```

`len(loader)`는 epoch당 batch 수이고, batch마다 update가 한 번이면 epoch당 step 수다. 기본값에서는 16이고 마지막 batch의 shape가 `(40, 2)`다. `drop_last=True`면 15이고 그 epoch에서 본 예제는 960개다. `len(loader)`는 sampler의 길이로 계산한다. iterable-style dataset(PyTorch의 `IterableDataset`)은 index로 예제를 꺼내지 않고, 예제를 차례로 내는 iterable로 다루는 dataset이다 [@PyTorch2026c]. 이런 dataset이 `__len__`을 정의했으면 `len(loader)`는 `len(dataset) / batch_size`를 `drop_last`에 따라 올림하거나 내림한 어림값이다 [@PyTorch2026c].

마지막 작은 batch에는 예제의 비중 문제가 하나 있다. loss를 batch 안에서 평균하므로, 64개짜리 batch의 예제는 하나하나가 $1/64$의 비중으로 gradient에 들어가고 마지막 batch의 예제는 $1/40$의 비중으로 들어간다. 그리고 두 batch 모두 같은 learning rate로 한 걸음씩 간다. 그래서 마지막 batch의 예제 하나는 다른 예제보다 1.6배 크게 반영된다. 크기가 다른 묶음을 평균해 합치는 이 문제는 [4.8장 §6.2](04-08-gpu-memory.md#62-평균에-든-원소-수가-다르면)에서 다시 만난다.

batch 크기를 바꾸면 같은 epoch 수에서 update 횟수가 달라진다. Machine Learning Crash Course의 표에 따르면 예제 1,000개를 20 epoch 학습할 때 update 횟수는 full batch가 20번, SGD가 20,000번, batch 크기 100의 mini-batch가 200번이다 [@Google2026f]. batch가 작을수록 training set을 한 번 다 보는 데 step이 더 많이 든다 [@Goodfellow2016]. 그래서 epoch 수만으로는 학습량을 다 말할 수 없고, batch 크기를 함께 적는다.

> **핵심** step은 update 한 번, epoch은 데이터 전체 한 번이다. batch마다 update가 한 번이면 한 epoch의 step 수는 $\lceil m/B \rceil$이고, 마지막 작은 batch를 버리면 $\lfloor m/B \rfloor$이다. 코드에서는 `len(loader)`가 이 값이다.

## 4. shuffle: 데이터를 섞어 batch를 만든다

batch는 데이터에서 무작위로 뽑아야 한다. Goodfellow 등은 gradient의 expectation(기댓값)을 치우치지 않게 어림하려면 서로 independent(독립)한 sample이 필요하다고 설명한다 [@Goodfellow2016]. 연이은 두 batch도 서로 independent해야 한다 [@Goodfellow2016]. 연이은 예제가 강하게 상관된 순서로 저장된 데이터가 문제다. 같은 책은 환자마다 혈액 검사 기록이 모여 있는 데이터를 예로 든다. 차례대로 batch를 뽑으면 batch마다 한 환자에게 치우친다 [@Goodfellow2016]. 그래서 순서에 뜻이 있는 dataset은 batch를 고르기 전에 섞어야 한다 [@Goodfellow2016]. 예제를 한 번도 섞지 않으면 알고리즘의 효과가 크게 줄 수 있다 [@Goodfellow2016].

label 순서로 정렬된 데이터로 확인한다. 앞 500개는 class 0, 뒤 500개는 class 1이다. PyTorch의 `DataLoader`는 `shuffle` 인자에 따라 차례대로 내는 sampler나 섞어서 내는 sampler를 알아서 만든다 [@PyTorch2026c]. `shuffle=True`면 epoch마다 데이터를 다시 섞는다(기본값은 `False`) [@PyTorch2026c]. `generator`를 주면 섞는 순서를 정하는 무작위 index를 그 random number generator(RNG, 난수 생성기)로 만든다 [@PyTorch2026c].

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

X = torch.arange(1000).float().unsqueeze(1)    # (1000, 1), 예제 번호
y = (torch.arange(1000) >= 500).float()        # 앞 500개 0, 뒤 500개 1
ds = TensorDataset(X, y)
plain = DataLoader(ds, batch_size=100)
print([yb.mean().item() for _, yb in plain])
g = torch.Generator().manual_seed(0)
mixed = DataLoader(ds, batch_size=100, shuffle=True, generator=g)
print([round(yb.mean().item(), 2) for _, yb in mixed])
a = DataLoader(ds, batch_size=5, shuffle=True, generator=torch.Generator().manual_seed(0))
b = DataLoader(ds, batch_size=5, shuffle=True, generator=torch.Generator().manual_seed(0))
first = lambda ld: next(iter(ld))[0].squeeze(1).int().tolist()
print(first(a), first(b))                      # 같은 seed: 같은 순서
print(first(a))                                # 같은 loader의 다음 epoch: 다시 섞는다
```

```text
[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
[0.49, 0.48, 0.5, 0.46, 0.52, 0.56, 0.57, 0.44, 0.48, 0.5]
[933, 484, 39, 190, 47] [933, 484, 39, 190, 47]
[156, 892, 774, 505, 336]
```

첫 줄은 섞지 않은 batch마다 label의 평균이다. 앞 다섯 batch는 모두 class 0이고 뒤 다섯 batch는 모두 class 1이다. 이 순서로 학습하면 앞의 다섯 step은 모델을 「언제나 0」 쪽으로, 뒤의 다섯 step은 「언제나 1」 쪽으로 민다. 섞은 둘째 줄은 batch마다 class 1이 0.44~0.57로, 데이터 전체의 0.5 근처다.

셋째 줄은 seed 0을 준 RNG로 만든 두 loader의 첫 batch다. 순서가 같으므로 섞기가 재현된다. PyTorch의 재현성 문서도 `DataLoader`의 재현성을 지키려면 `worker_init_fn`과 `generator`를 쓰라고 적는다 [@PyTorch2026]. `worker_init_fn`은 여러 process로 데이터를 읽을 때(§6.2의 `num_workers`) process마다 부르는 함수다 [@PyTorch2026c]. `num_workers=0`인 이 장의 코드는 `generator`만 쓴다. 넷째 줄은 같은 loader를 한 번 더 돌린 다음 epoch의 첫 batch로, 순서가 다르다. epoch마다 다시 섞는다는 뜻이다.

섞는 방식은 하나가 아니다. PyTorch의 `RandomSampler`는 기본값에서 섞은 dataset에서 비복원으로 뽑는다. 그래서 epoch 하나에서 예제가 한 번씩 나온다. `replacement=True`로 복원 추출을 하면 뽑을 수(`num_samples`)를 정할 수 있다 [@PyTorch2026c]. 이때는 같은 예제가 한 epoch에 여러 번 나올 수 있어, 「모든 예제를 한 번씩」이라는 epoch의 정의와 어긋난다. Goodfellow 등은 mini-batch SGD 구현 대부분이 dataset을 한 번 섞은 뒤 그 순서로 여러 번 지나간다고 적는다 [@Goodfellow2016]. 수십억 예제쯤 되는 아주 큰 dataset은 매번 균일하게 뽑기 어려워, 한 번 섞어 저장해 두는 것으로 보통 충분하다고도 적는다 [@Goodfellow2016]. 이 장의 학습 코드는 `shuffle=True`로 epoch마다 다시 섞는다.

## 5. training loop의 모양

training loop는 nested loop다. 바깥 loop가 epoch을 돌고, 안쪽 loop가 batch를 돈다.

```mermaid
flowchart TD
    A["epoch 시작: 데이터를 섞는다"] --> B["batch 하나를 꺼낸다 (B, D)"]
    B --> C["forward: 예측과 batch 평균 loss"]
    C --> D["gradient를 구한다"]
    D --> E["update: parameter를 한 번 고친다<br/>= step 하나"]
    E --> F["로그: step loss, throughput"]
    F --> G{"이 epoch의 batch가<br/>남았나"}
    G -- "예" --> B
    G -- "아니오" --> H["epoch 끝: 평가"]
    H --> I{"epoch이 남았나"}
    I -- "예" --> A
    I -- "아니오" --> J["학습 끝"]
```

그림: training loop의 바깥 loop와 안쪽 loop. 안쪽 loop가 한 번 돌 때마다 step이 하나 늘고, 바깥 loop가 한 번 돌 때마다 epoch이 하나 는다.

안쪽 loop 한 번은 [3.2장 §5](../part03-ml-basics/03-02-build-linear-regression.md#5-학습-루프)의 반복 한 번과 같다. 다른 것은 데이터 전체 대신 batch 하나를 쓴다는 점이다. update는 [3.1장 §3.1](../part03-ml-basics/03-01-model-loss-optimization.md#31-update-rule)의 update rule(갱신 규칙) $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\nabla J$ 그대로이고, $\nabla J$만 batch의 gradient다. epoch 끝의 평가는 [3.4장](../part03-ml-basics/03-04-data-splits.md)의 validation set(검증 세트)으로 한다.

PyTorch에서는 update rule을 optimizer(옵티마이저) 객체가 맡는다. PyTorch 문서의 루프는 `zero_grad`로 gradient를 비우고, 모델 출력과 loss를 구하고, `backward`로 gradient를 구한 뒤 `step`으로 parameter를 고친다 [@PyTorch2026c]. `zero_grad`·`backward`·`step` 세 줄은 [4.2장 §4.3](04-02-neurons-mlp.md#43-학습-39장의-xor을-feature-없이)에서 처음 돌린다. 이 장의 §6 실험은 gradient와 update를 손으로 쓴다. 데이터 준비부터 평가와 저장까지 갖춘 루프는 [4.11장](04-11-build-training-loop.md)에서 짠다.

**scheduler를 부르는 단위.** 학습 중에 learning rate를 step이나 epoch에 따라 바꾸는 계획을 schedule이라 하고, 그 계획대로 learning rate를 바꾸는 객체를 scheduler라 한다. scheduler도 부르는 단위가 정해져 있다. PyTorch의 `LRScheduler`는 epoch 수에 따라 learning rate를 조절하는 방법들을 주고, 문서 예는 batch 반복이 끝난 뒤 epoch마다 `scheduler.step()`을 부른다 [@PyTorch2026c]. scheduling은 optimizer의 update 뒤에 적용한다 [@PyTorch2026c]. 반면 `OneCycleLR`은 batch마다 learning rate를 바꾸므로 batch 하나를 학습에 쓴 뒤마다 부른다 [@PyTorch2026c]. 전체 step 수는 `total_steps`로 주거나 `total_steps = epochs * steps_per_epoch`로 정하며, 문서 예는 `steps_per_epoch=len(data_loader)`를 쓴다 [@PyTorch2026c]. 이 예처럼 batch마다 update가 한 번이면 §3의 `len(loader)`가 schedule의 길이를 정한다. schedule의 종류와 쓰는 까닭은 [4.5장 §5](04-05-optimizers-learning-rate.md#5-learning-rate-schedule과-warmup)에서 본다.

**학습 길이를 epoch으로 세나 step으로 세나.** Hugging Face의 `Trainer`는 둘 다 받는다. `num_train_epochs`는 기본값이 3.0이고, 정수가 아니면 마지막 epoch을 소수 부분만큼 돌고 멈춘다 [@HuggingFace2026h]. `max_steps`를 양수로 주면 그것이 `num_train_epochs`보다 우선하는 전체 step 수가 된다. 유한한 dataset은 다 쓰면 처음부터 다시 돈다. 길이(`__len__`)가 없는 dataset, 예를 들어 streaming으로 읽는 dataset은 전체 step 수를 알 수 없어서 `max_steps`를 반드시 정해야 한다 [@HuggingFace2026h]. 데이터 크기를 미리 모르면 epoch이라는 단위가 서지 않으므로 step으로 센다.

## 6. 로그 읽기

### 6.1 진행률

로그는 흔히 「epoch 3/10 · step 120/469」처럼 진행률을 찍는다. 예제 $m = 60000$개를 $B = 128$로 나누면 $60000/128 = 468.75$이므로 epoch당 step은 올림해서 469이고, 마지막 batch는 96개다. 10 epoch이면 모두 4,690 step이다. 「epoch 3/10 · step 120/469」는 epoch 둘을 마치고 셋째 epoch의 120번째 step이다. 학습 전체로 세면 다음과 같다.

$$(3 - 1) \times 469 + 120 = 1058$$

4,690 step 가운데 1,058번째이니 22.6%를 왔다. 분모를 보면 번호의 범위를 안다. 분모가 469면 epoch 안의 step 번호이고, 4,690이면 학습 전체의 step 번호다.

로그에 흔히 찍는 항목은 다음과 같다.

| 항목 | 무엇으로 쟀나 |
|---|---|
| epoch · step | 몇째 epoch의 몇째 step인가. 분모는 epoch 수와 `len(loader)` |
| step loss | 방금 쓴 batch 하나의 평균 loss |
| moving average(이동 평균) | 직전 몇 step의 step loss를 평균한 값 |
| epoch 평균 loss | 한 epoch 동안 모은 step loss의 평균. weight가 바뀌는 중에 모았다. 마지막 batch가 작으면 단순 평균과 예제 수로 가중한 평균이 다르다(§6.3) |
| learning rate | 그 step의 learning rate. schedule을 쓰면 step이나 epoch마다 바뀐다 |
| throughput | 초당 처리한 예제 수(samples/s)나 token(토큰) 수(tokens/s) |
| 남은 시간 | 남은 step 수 ÷ 초당 step 수 |

Hugging Face의 `Trainer`는 `logging_strategy`로 로그 시점을 고른다. `"steps"`(기본값)면 `logging_steps`마다, `"epoch"`이면 epoch 끝마다 로그를 남긴다 [@HuggingFace2026h].

### 6.2 throughput과 남은 시간

throughput은 단위 시간에 처리한 양이다. 위 학습에서 마지막 50 step에 4.0초가 걸렸다면 초당 step은 $50/4.0 = 12.5$이고, 예제로는 $50 \times 128 / 4.0 = 1600$ samples/s다. 예제 하나가 token 512개인 language model(언어 모델) 학습이라면 $1600 \times 512 = 819200$ tokens/s다. Hugging Face의 `Trainer`에는 지금까지 본 입력 token 수를 기록하는 옵션(`include_num_input_tokens_seen`)도 있다 [@HuggingFace2026h].

남은 시간은 남은 step 수를 초당 step으로 나눠 어림한다. 남은 step은 $4690 - 1058 = 3632$개이고, $3632/12.5 = 290.6$초, 약 4.8분이다. 이 어림은 앞으로도 지금 속도로 돈다고 가정한 값이다. GPU에서 시간을 잴 때는 계산이 끝나기를 기다린 뒤 시계를 멈춰야 한다([2.5장 §5.5](../part02-math-and-tools/02-05-pytorch-basics.md#55-시간-재기-warm-up과-동기화)).

throughput이 기대보다 낮으면 데이터 읽기를 의심해 볼 수 있다. `DataLoader`는 `num_workers=0`(기본값)이면 main process에서 데이터를 읽는다 [@PyTorch2026c]. 이 single-process 모드에서는 데이터 읽기가 계산을 막을 수 있다. 막지 않도록 `num_workers`를 양의 정수로 두면 여러 process로 나눠 읽는다 [@PyTorch2026c]. 반대로 dataset 전체가 작아 메모리에 다 올라가면 single-process 모드가 나을 수 있고, 오류 추적을 읽기 쉬워 디버깅에도 좋다 [@PyTorch2026c]. 4부 본문의 코드 블록은 `num_workers=0`으로 돈다.

### 6.3 로그의 loss는 무엇의 평균인가

batch로 나눠 학습하는 실험으로 로그의 loss를 읽는다. 데이터는 2차원 입력 $\mathbf{x}$를 standard normal distribution(표준 정규 분포)에서 2,000개 뽑고, 정답 $y$를 class 1일 확률 $\sigma(3x_1 - 2x_2 + 0.5)$로 뽑은 binary classification(이진 분류)용 synthetic data(합성 데이터)다. $\sigma$는 sigmoid(시그모이드)이고, $x_1$·$x_2$는 $\mathbf{x}$의 두 성분이다. 모델은 3.9장 §2의 logistic regression이고, PyTorch tensor로 두되 gradient는 §2.1의 식을 손으로 쓴다. layer(층)와 parameter를 묶는 PyTorch의 모델 base class인 `nn.Module`([4.2장 §6.1](04-02-neurons-mlp.md#61-nnmodule))과 optimizer는 쓰지 않는다. 시작 값은 $\mathbf{w} = \mathbf{0}$, $b = 0$이고 learning rate는 0.5다.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
X = torch.randn(2000, 2)                                  # m = 2000, D = 2
y = torch.bernoulli(torch.sigmoid(X @ torch.tensor([3.0, -2.0]) + 0.5))
loader = DataLoader(TensorDataset(X, y), batch_size=128, shuffle=True,
                    generator=torch.Generator().manual_seed(0))
bce = lambda q, t: -(t * q.log() + (1 - t) * (1 - q).log()).mean()
w, b, eta = torch.zeros(2), torch.zeros(()), 0.5
print(0, round(bce(torch.sigmoid(X @ w + b), y).item(), 4))
for epoch in range(1, 4):
    total = 0.0
    for xb, yb in loader:                                 # step 한 번 = batch 하나
        q = torch.sigmoid(xb @ w + b)                     # (B,)
        total += bce(q, yb).item() * len(yb)              # step loss × batch 예제 수
        w = w - eta * xb.T @ (q - yb) / len(yb)           # 3.9 §2.2의 gradient
        b = b - eta * (q - yb).mean()
    end = bce(torch.sigmoid(X @ w + b), y).item()         # epoch 끝에 다시 잰 loss
    print(epoch, len(loader), round(total / len(X), 4), round(end, 4))
```

```text
0 0.6931
1 16 0.498 0.4009
2 16 0.3778 0.3586
3 16 0.3507 0.3431
```

첫 줄은 학습 전의 loss다. $\mathbf{w} = \mathbf{0}$, $b = 0$이면 모든 예측 확률이 0.5라서 binary cross-entropy가 $\log 2 = 0.6931$이다. 그다음 줄은 epoch 번호, epoch당 step 수, epoch 평균 loss, epoch 끝에 다시 잰 loss다. 여기서 epoch 끝 loss는 설명을 위해 학습 데이터로 다시 잰 train loss다. §5의 epoch 끝 평가는 validation set으로 하며, train loss와 validation loss를 함께 읽는 법은 [4.9장](04-09-learning-curves.md)에서 본다. step 수 16은 $2000/128 = 15.625$의 올림이고, 마지막 batch는 80개다. step loss 16개를 그냥 평균하면 80개짜리 마지막 batch가 128개짜리 batch와 같은 비중으로 들어간다. 그래서 epoch 평균은 step loss에 batch 예제 수를 곱해 더한 뒤 $m$으로 나눠, 예제마다 비중이 같게 했다.

세 epoch 모두 epoch 평균 loss가 epoch 끝 loss보다 컸다. epoch 1에서는 0.498과 0.4009로 차이가 0.097이다. epoch 평균은 그 epoch의 step마다 그때의 weight로 잰 loss를 모은 값이다. epoch 초반의 step은 아직 덜 학습된 weight로 쟀으니 loss가 크다. epoch 끝 loss는 그 epoch의 마지막 weight 하나로 데이터 전체를 다시 잰 값이다. 그래서 epoch 안에서 loss가 많이 줄수록 두 값이 크게 다르다. 차이는 epoch 2에서 0.019, epoch 3에서 0.008로 줄었고, epoch 끝 loss가 줄어든 폭도 epoch마다 작아졌다. 그래서 「epoch 3 train loss 0.35」라는 로그를 볼 때는 epoch 평균인지 epoch 끝에 다시 잰 값인지 먼저 확인한다.

같은 설정으로 batch 크기 8과 128을 각각 5 epoch 돌려 step마다 loss를 기록했다. moving average는 직전 10 step의 step loss를 단순 평균한 값이다(10은 이 실험에서 정했다).

![batch 크기 8과 128에서 step loss, 직전 10 step moving average, epoch 끝 train loss를 epoch 축에 그린 두 panel](../figures/04-01-step-loss.svg)

그림: 위는 $B = 8$, 아래는 $B = 128$이다. 가로축은 epoch, 세로축은 binary cross-entropy다. 회색 선은 step loss, 파란 선은 직전 10 step의 moving average, 빨간 점은 epoch 끝에 학습 데이터 전체로 다시 잰 loss다.

| | $B = 8$ | $B = 128$ |
|---|---|---|
| epoch당 step(5 epoch 합계) | 250(1,250) | 16(80) |
| epoch 1의 평균 loss / 끝 loss | 0.3480 / 0.3289 | 0.4980 / 0.4009 |
| epoch 5의 평균 loss / 끝 loss | 0.3295 / 0.3241 | 0.3335 / 0.3310 |
| epoch 5의 step loss 범위 | 0.0149~1.0252 | 0.2857~0.3857 |
| epoch 5의 step loss standard deviation(표준편차, step 수로 나눔) | 0.1966 | 0.0276 |
| 위 standard deviation의 shuffle seed 0~4 평균 ± standard deviation(seed 수 − 1로 나눔) | 0.197 ± 0.005 | 0.035 ± 0.007 |
| throughput(새 프로세스로 여섯 번 잰 범위의 어림) | 약 24만~26만 samples/s | 약 81만~89만 samples/s |

실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32, `num_workers=0`이다. 표의 값은 shuffle seed 0 한 번의 것이고, 흔들림의 크기만 seed 0~4로 다시 돌려 평균과 standard deviation을 함께 적었다. loss 값은 새 프로세스로 두 번 돌려 끝자리까지 같았다. throughput은 epoch마다 잰 값의 중앙값이고, 실행마다 조금씩 다르다.

표와 그림에서 읽을 것은 넷이다.

- **step loss는 흔들린다.** $B = 8$의 step loss는 epoch 5에서 0.015와 1.03 사이를 오갔다. 예제 8개로 잰 평균은 그 batch에 어떤 예제가 들었느냐에 크게 달려 있다. $B = 128$은 0.29~0.39로 훨씬 좁다. 그러니 step loss 하나가 올랐다고 학습이 나빠졌다고 읽지 않는다. Machine Learning Crash Course는 iteration 동안 loss가 줄지 않고 오르게 하는 학습 중의 변동을 noise(잡음)라 부른다 [@Google2026f]. 데이터에 섞인 무작위 값을 가리키는 noise와는 다른 뜻이다. 같은 강좌는 대체로 작은 batch는 SGD에 가깝고, 큰 batch는 full batch gradient descent에 가깝다고 설명한다 [@Google2026f]. 흔들림이 batch 크기와 어떤 관계인지는 [4.5장 §1](04-05-optimizers-learning-rate.md#1-sgd-일부로-구한-gradient)에서 본다.
- **moving average의 window(구간)는 예제 수로 생각한다.** 직전 10 step은 $B = 128$에서 예제 1,280개이지만 $B = 8$에서는 80개뿐이다. 그래서 $B = 8$의 moving average는 epoch 2~5에서도 0.17~0.49 사이를 오가고, 마지막 값 0.2714는 epoch 끝 loss 0.3241과 0.05 넘게 다르다. 같은 수의 예제로 평균하려면 batch가 작을수록 window의 step 수를 늘려야 한다.
- **epoch 평균과 epoch 끝 loss는 다르다.** 두 batch 크기 모두 epoch 1에서 차이가 가장 컸다. $B = 8$은 epoch 2부터 epoch 끝 loss가 0.3241~0.3273에서 오르내렸고, epoch 3의 0.3273은 epoch 2의 0.3247보다 높다. learning rate가 그대로이면 weight는 batch마다 다른 gradient를 따라 바닥 근처에서도 계속 움직이므로, epoch 끝 loss도 오르내릴 수 있다. Goodfellow 등은 실제로는 learning rate를 시간이 지나며 점점 줄여야 한다고 적는다 [@Goodfellow2016]. 그 schedule은 [4.5장 §5](04-05-optimizers-learning-rate.md#5-learning-rate-schedule과-warmup)에서 본다. epoch 수가 같아도 $B = 8$은 update를 16배쯤 더 했다는 것도 함께 읽는다(§3.2).
- **처리 속도는 samples/s로 비교한다.** 이 CPU에서 $B = 128$은 예제를 초당 약 81만~89만 개, $B = 8$은 약 24만~26만 개 처리했고, 같은 실행끼리 비교하면 처리 속도가 3.3~3.5배였다. 반대로 초당 step 수는 $B = 8$이 많다. step 한 번에 드는 일 가운데 Python 반복이나 tensor 연산을 부를 때마다 드는 비용처럼 batch 크기와 상관없는 overhead가 있으면, batch가 작을수록 예제 하나에 돌아가는 그 비용이 커진다. 이 장은 그 비용을 따로 재지 않았다. batch 크기가 다른 두 학습의 처리 속도는 steps/s가 아니라 samples/s나 tokens/s로 비교한다. 그러나 처리 속도가 높다고 같은 loss에 먼저 닿는 것은 아니다. $B = 8$은 예제 2,000개를 처리한 epoch 1 끝에 loss가 0.3289였고, $B = 128$은 예제 10,000개를 처리한 epoch 5 끝에도 0.3310이었다. batch 크기를 고르는 법은 12.3장에서 본다.

loss 곡선의 모양으로 학습 상태를 진단하는 법은 [4.7장 §1](04-07-training-stability.md#1-증상으로-나누기)과 [4.9장 §2](04-09-learning-curves.md#2-모양별로-읽기)에서 본다. 이 장에서 할 일은 곡선의 점 하나가 무엇으로 잰 값인지 아는 것까지다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| batch와 mini-batch | 이 책에서는 같은 말로, loss와 gradient를 한 번에 함께 계산하는 예제 묶음이다. 보통 batch 하나에 update가 한 번이다. 「batch gradient descent」와 Google 용어집 mini-batch 항목의 batch는 training set 전체를 뜻한다 |
| step과 iteration | 둘 다 update 한 번으로 읽는다. gradient를 여러 batch에서 모으면 batch 수와 step 수가 다르다([4.8장 §6](04-08-gpu-memory.md#6-gradient-accumulation)) |
| step과 epoch | step은 update 한 번, epoch은 데이터 전체 한 번이다. batch마다 update가 한 번이면 한 epoch은 $\lceil m/B \rceil$ step이고, 마지막 batch를 버리면 $\lfloor m/B \rfloor$ step이다 |
| epoch 평균 loss와 epoch 끝 loss | epoch 평균은 weight가 바뀌는 동안 batch마다 잰 값의 평균이다. epoch 끝 loss는 마지막 weight 하나로 데이터 전체를 다시 잰 값이다. loss가 줄고 있는 epoch에서는 평균이 더 크게 나오기 쉽다 |
| batch 크기와 dataset 크기 | batch 크기 $B$는 한 번에 함께 계산하는 batch 하나의 예제 수이고(batch마다 update가 한 번이면 step 한 번의 예제 수다), dataset 크기 $m$은 학습 데이터 전체의 예제 수다. 3.2장은 $B = m$이었다 |
| `len(loader)`와 `len(dataset)` | `len(loader)`는 epoch당 batch 수, `len(dataset)`은 예제 수다. batch마다 update가 한 번이면 `len(loader)`가 epoch당 step 수이고, gradient를 여러 batch에서 모으면 step 수는 그보다 적다([4.8장 §6](04-08-gpu-memory.md#6-gradient-accumulation)) |
| samples/s와 steps/s | batch 크기가 다르면 steps/s로는 처리 속도를 비교할 수 없다. 작은 batch는 steps/s가 높아도 samples/s가 낮을 수 있다. samples/s가 높다고 같은 loss에 먼저 닿는 것도 아니다(§6.3) |

## 정리

- 데이터 전체로 gradient를 구하면 한 걸음이 비싸고 메모리에 다 올라가지 않을 수 있다. 그래서 무작위로 뽑은 batch 하나로 gradient를 어림해 한 걸음씩 간다. 배열의 맨 앞 축은 batch 크기 `B`다.
- batch라는 말은 한 번에 함께 계산하는 예제 묶음(mini-batch)과 training set 전체(full batch, batch gradient descent)를 가리키는 두 뜻으로 쓰인다. 이 책은 앞의 뜻으로 쓴다. batch 크기는 hyperparameter이고 하드웨어와 메모리가 범위를 정한다.
- step(iteration)은 update 한 번, epoch은 데이터 전체 한 번이다. batch마다 update가 한 번이면 한 epoch은 $\lceil m/B \rceil$ step, `drop_last=True`면 $\lfloor m/B \rfloor$ step이고, `len(loader)`가 그 값이다. $m = 1000$, $B = 64$면 16 step(마지막 batch 40개) 또는 15 step이다.
- batch는 섞어서 만든다. 정렬된 데이터를 섞지 않으면 batch마다 한 class만 들어갔다. `shuffle=True`는 epoch마다 다시 섞고, `generator`의 seed가 그 순서를 재현한다.
- training loop는 epoch을 도는 loop 안에 batch를 도는 loop가 있는 nested loop다. scheduler는 epoch마다 부르는 것과 step마다 부르는 것이 있고, batch마다 update가 한 번이면 step 단위 schedule의 길이는 epoch 수 × `len(loader)`다.
- 로그의 step loss는 batch 하나로 잰 값이라 batch가 작을수록 흔들린다. epoch 평균 loss는 weight가 바뀌는 동안 모은 값이라 epoch 끝 loss와 다르다. 진행률·throughput·남은 시간은 step 수·batch 크기·시간으로 계산하고, batch 크기가 다르면 처리 속도는 samples/s로 비교한다. 처리 속도가 높다고 같은 loss에 먼저 닿는 것은 아니다.

## 확인 문제

1. 예제 50,000개를 batch 크기 256으로 학습한다. epoch당 step 수와 마지막 batch의 크기는? `drop_last=True`면 어떻게 되나? 3 epoch의 전체 step 수는 각각 얼마인가?
2. 1번 학습(`drop_last=False`, 3 epoch)의 로그가 「epoch 2/3 · step 49/196」이다. 학습 전체의 몇째 step이고, 몇 %를 왔나?
3. 예제 50,000개를 batch 크기 32로 학습하다가 128로 바꾸면 epoch당 step 수는 어떻게 바뀌나? 로그의 step loss는 어떻게 달라질 것으로 보나?
4. 2번 시점에서 직전 10 step에 2.0초가 걸렸다. samples/s와 남은 시간을 어림하라. 예제 하나가 token 1,024개라면 tokens/s는 얼마인가?

<details>
<summary>답</summary>

1. $50000/256 = 195.3125$이므로 epoch당 step은 올림해서 196이고, 256개짜리 batch 195개가 49,920개를 쓴 뒤 마지막 batch는 80개다. `drop_last=True`면 내림해서 195 step이고 80개는 그 epoch에서 쓰이지 않는다. 3 epoch이면 $3 \times 196 = 588$ step, `drop_last=True`면 $3 \times 195 = 585$ step이다.
2. epoch 하나를 마치고 둘째 epoch의 49번째이므로 $196 + 49 = 245$번째 step이다. 전체 588 step의 $245/588 \approx 41.7\%$다.
3. epoch당 step이 $\lceil 50000/32 \rceil = 1563$에서 $\lceil 50000/128 \rceil = 391$로 약 4분의 1이 된다. step loss는 더 많은 예제로 평균하므로 덜 흔들릴 것으로 본다. §6.3의 실험에서는 batch 크기 8에서 128로 바꾸자 마지막 epoch의 step loss standard deviation이 shuffle seed 0~4의 평균으로 0.197에서 0.035로 줄었다. 흔들림의 크기와 batch 크기의 관계는 [4.5장 §1.2](04-05-optimizers-learning-rate.md#12-batch-gradient는-전체-gradient의-어림이다)에서 본다. 예제 하나의 loss가 퍼진 정도(standard deviation)를 $\sigma$라 하면, 서로 independent한 예제 $B$개로 낸 평균의 standard error(표준 오차)는 $\sigma/\sqrt{B}$다([2.3장 §4.5](../part02-math-and-tools/02-03-probability-statistics.md#45-sample-mean-표본으로-expectation-어림하기)). 그래서 §6.3처럼 batch가 16배면 흔들림이 $\sqrt{16} = 4$분의 1로 준다고 기대할 수 있다. 다만 이것은 같은 parameter에서 batch만 다시 뽑을 때의 이야기다. §6.3의 두 실행은 step loss standard deviation의 비가 $0.197/0.035 \approx 5.6$으로 4보다 크다. batch 크기에 따라 parameter가 달라서, 예제마다 loss가 퍼진 정도 $\sigma$부터 다르기 때문이다.
4. 초당 step은 $10/2.0 = 5$이고, samples/s는 $10 \times 256 / 2.0 = 1280$이다. 남은 step은 $588 - 245 = 343$개이므로 $343/5 = 68.6$초, 약 1분 9초다. tokens/s는 $1280 \times 1024 = 1310720$이다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 8.1.3절. batch와 mini-batch 알고리즘의 이름, batch 크기를 정하는 요인, batch를 무작위로 뽑고 데이터를 섞어야 하는 까닭을 정리한다
- [@Google2026f] batch 크기와 epoch을 hyperparameter로 설명하고, 같은 epoch 수에서 full batch·SGD·mini-batch의 update 횟수를 표로 비교한다
- [@PyTorch2026c] `torch.utils.data` 문서. `DataLoader`의 `batch_size`·`shuffle`·`drop_last`·`generator`·`num_workers`와 sampler의 동작을 설명한다
- [@HuggingFace2026h] `TrainingArguments` 문서. 학습 길이(`num_train_epochs`·`max_steps`), 로그 간격(`logging_steps`), gradient accumulation의 step 세는 법이 있다
