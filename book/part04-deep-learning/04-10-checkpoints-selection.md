# 4.10 checkpoint와 model selection

> **수준** L3 · **선수** [3.7 confusion matrix·precision·recall·F1](../part03-ml-basics/03-07-precision-recall-f1.md), [4.9 learning curve 읽기](04-09-learning-curves.md) · **이 장의 질문** best checkpoint는 어떤 지표로 고르나? early stopping은 언제 쓰나? 여러 지표를 평균해 선택 지표로 쓸 때 주의할 점은?

## 한눈에

- 이어 학습할 checkpoint(체크포인트)에는 model의 `state_dict`와 함께 optimizer(옵티마이저)와 scheduler의 상태, 마친 epoch, random number generator(RNG, 난수 생성기) 상태를 담는다. 하나라도 빠뜨리면 이어 간 학습이 끊지 않은 학습과 달라진다. [4.9장](04-09-learning-curves.md#2-모양별로-읽기)의 합성 task(과제)에서 optimizer 상태를 빼자 learning rate(학습률)까지 처음 값으로 돌아가, 기준과 가장 크게 다른 parameter(파라미터)의 차이가 seed(시드)에 따라 0.041~0.057이었다(가장 큰 parameter는 0.31~0.35). `DataLoader`의 `generator` 상태만 빼도 0.023~0.031 달라졌다. 모두 복원하면 차이는 0이었다.
- best checkpoint는 모델을 쓸 곳의 목표 evaluation metric(평가 지표)을 validation set(검증 세트)에서 재어 고른다. [4.9장](04-09-learning-curves.md#2-모양별로-읽기) 설정 B에서 dev loss(손실)가 가장 낮은 epoch(9~12)를 고르면 test loss가 0.521로 낮았고, dev accuracy(정확도)가 가장 높은 epoch(16~101)를 고르면 test accuracy가 0.8071로 dev loss로 고른 epoch의 0.8015보다 높았다. 마지막 epoch(0.8086)와의 차이는 seed 사이의 흔들림보다 작았다.
- early stopping(조기 종료)은 validation 지표가 patience번 연달아 나아지지 않으면 학습을 멈추고, 가장 좋았던 checkpoint를 돌려준다. 학습 step 수를 validation set으로 고르는 일이자 regularization(규제)이다. 지표가 흔들리는데 patience가 작으면 너무 일찍 멈춘다. dev 500개의 accuracy를 patience 1로 지켜보자 epoch 6~9에 멈췄다.
- 여러 지표를 평균해 하나로 만들면 지표 사이의 교환 비율을 정하는 셈이고, 후보 사이에서 더 크게 움직이는 지표가 선택을 정한다. macro average(매크로 평균)는 F1이 0인 class(클래스)를 감출 수 있다. 비중을 밝힌 평균이나 주 지표 하나에 제약을 거는 방식이 낫다.
- validation set에서 가장 좋은 점수는 고르기에 쓴 점수라 부풀려져 있다. test set(테스트 세트)은 고르기가 모두 끝난 뒤 한 번 잰다.

## 1. checkpoint에 담는 것

[3.1장 §5](../part03-ml-basics/03-01-model-loss-optimization.md#5-학습이-끝나면-무엇이-남나)에서 checkpoint를 학습 중이나 학습 뒤의 parameter 상태를 담은 데이터로 보았다. Google의 용어집은 학습을 멈추고 checkpoint를 남긴 뒤, 나중에 다른 하드웨어에서도 그것을 다시 불러 학습을 이어 가는 예를 든다 [@Google2026]. 이 절은 이어 간 학습이 끊지 않은 학습과 같아지려면 무엇을 담아야 하는지 보고, 무엇을 빠뜨리면 얼마나 달라지는지 잰다.

### 1.1 이어 학습용과 배포용

담을 것은 쓰임에 따라 다르다. inference(추론)에 쓸 모델로 저장할 때는 학습된 parameter만 저장하면 되고, PyTorch 튜토리얼은 model의 `state_dict`를 `torch.save`로 저장하는 방법을 권한다 [@PyTorch2026j]. 학습을 이어 가려면 그것으로 모자란다. 튜토리얼은 이어 학습에 쓸 checkpoint에는 optimizer의 `state_dict`도 저장해야 한다고 쓰고, 그 까닭으로 optimizer의 `state_dict`에 학습하면서 갱신되는 buffer와 parameter가 들어 있다는 점을 든다 [@PyTorch2026j]. 이어 학습에 필요한 것을 모으면 다음과 같다.

| 항목 | 들어 있는 것 | 꺼내는 법 | 빠뜨리면 |
|---|---|---|---|
| model 상태 | parameter와 persistent buffer | `model.state_dict()` | buffer가 빠지면 eval 모드의 출력이 달라진다 |
| optimizer 상태 | parameter마다의 상태와 param group의 설정(learning rate 포함) | `opt.state_dict()` | Adam의 moment(적률)가 0에서 다시 쌓이고 learning rate가 처음 값으로 돌아간다 |
| scheduler 상태 | `step()`을 부른 횟수 같은 scheduler의 변수 | `sched.state_dict()` | schedule을 처음부터 다시 센다 |
| 진행 위치 | 마친 epoch와 step | 직접 적는다 | 몇 epoch를 더 돌지 모른다 |
| RNG 상태 | torch 전역 generator, `DataLoader`에 준 `generator` | `torch.get_rng_state()`, `g.get_state()` | dropout(드롭아웃) mask(마스크)와 shuffle 순서가 끊지 않은 학습과 달라진다 |
| 설정 | 구조와 hyperparameter(하이퍼파라미터) | 직접 적는다 | 같은 모델을 다시 만들 수 없다 |

표의 「빠뜨리면」 칸 가운데 model 상태 행은 아래 블록에서, optimizer·scheduler·RNG 상태 행은 §1.2에서 실행으로 확인한다. 항목마다 문서가 무엇을 담는다고 하는지 본다.

model의 `state_dict`는 parameter와 persistent buffer를 모두 담는다 [@PyTorch2026d]. buffer는 기본으로 persistent여서 parameter와 함께 저장되고, `persistent=False`로 등록한 buffer만 `state_dict`에서 빠진다 [@PyTorch2026d]. [4.6장 §4.5](04-06-regularization-normalization.md#45-parameter와-buffer)에서 본 batch normalization(배치 정규화), 곧 BatchNorm의 running 평균과 running variance(분산)가 그런 buffer다.

optimizer의 `state_dict`는 `state`와 `param_groups` 두 항목을 담는다 [@PyTorch2026j]. `state`는 parameter마다 저장되고, parameter 값 자체는 저장되지 않는다 [@PyTorch2026j]. PyTorch의 Adam은 parameter마다 `step`과 두 moment `exp_avg`·`exp_avg_sq`를 상태로 둔다 [@PyTorch2026f]. 두 moment는 [4.5장 §3.3](04-05-optimizers-learning-rate.md#33-adam-momentum과-rmsprop을-합친다)의 $\mathbf{s}$와 $\mathbf{r}$이다. `param_groups`의 group마다 learning rate와 weight decay(가중치 감쇠) 같은 설정과 그 group의 parameter ID 목록이 들어 있다 [@PyTorch2026j]. learning rate가 scheduler가 아니라 optimizer의 `state_dict`에 들어 있다는 점을 기억해 둔다. scheduler의 `state_dict`는 optimizer를 뺀 scheduler의 모든 instance 변수를 담는다 [@PyTorch2026f].

RNG 상태는 둘로 나뉜다. `torch.get_rng_state()`는 RNG의 상태를 `ByteTensor`로 돌려주는데, 그 상태는 CPU의 기본 generator 하나의 것이다 [@PyTorch2026j]. `DataLoader`의 `generator` 인자에 준 RNG는 `RandomSampler`가 무작위 index를 만들 때 쓰인다 [@PyTorch2026c]. 이 generator는 전역 generator와 다른 객체이므로 상태를 따로 꺼내야 한다. `torch.Generator`의 `get_state()`는 generator를 그 시점으로 되돌리는 데 필요한 비트를 모두 담은 `ByteTensor`를 돌려주고, `set_state()`로 그 상태를 복원한다 [@PyTorch2026j]. 이 장의 코드는 CPU만 쓴다. `torch.set_rng_state()`는 CPU에서만 동작한다 [@PyTorch2026j]. graphics processing unit(GPU, 그래픽 처리 장치)의 RNG 상태는 이 장에서 다루지 않는다.

튜토리얼은 그 밖에 저장할 만한 것으로 멈춘 epoch와 마지막으로 기록한 training loss를 든다 [@PyTorch2026j]. 구조와 학습 설정은 [3.1장 §5](../part03-ml-basics/03-01-model-loss-optimization.md#5-학습이-끝나면-무엇이-남나)에서 본 대로 모델 파일 밖에 따로 적어 두어야 할 수 있다.

Hugging Face의 `Trainer`도 같은 구분을 쓴다. `Trainer.train`의 `resume_from_checkpoint`를 주면 거기서 불러온 model·optimizer·scheduler 상태로 학습을 재개한다 [@HuggingFace2026h]. `save_only_model=True`로 두면 optimizer·scheduler·RNG 상태 없이 model weight(가중치)만 저장해 checkpoint가 크게 작아지지만, 그 checkpoint에서는 학습을 재개할 수 없다 [@HuggingFace2026h].

buffer를 빠뜨리면 어떻게 되는지 본다. BatchNorm이 든 작은 multilayer perceptron(MLP, 다층 퍼셉트론)을 Adam으로 20 step 학습한 뒤, parameter만 골라 새 모델에 넣는다.

```python
import torch
from torch import nn

def make():
    return nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 3))

torch.manual_seed(0)
model, X, y = make(), torch.randn(64, 4) + 1, torch.randint(0, 3, (64,))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(20):                                     # 학습 모드로 20 step
    opt.zero_grad()
    nn.functional.cross_entropy(model(X), y).backward()
    opt.step()
sd, names = model.state_dict(), dict(model.named_parameters())
print([k for k in sd if k not in names])                # parameter가 아닌 항목
print(list(opt.state_dict()), list(opt.state_dict()["state"][0]))
fresh = make()
fresh.load_state_dict({k: v for k, v in sd.items() if k in names}, strict=False)   # buffer를 빠뜨렸다
model.eval(), fresh.eval()
print((model(X) - fresh(X)).abs().max().item())
```

```text
['1.running_mean', '1.running_var', '1.num_batches_tracked']
['state', 'param_groups'] ['step', 'exp_avg', 'exp_avg_sq']
0.7334034442901611
```

첫 줄은 model의 `state_dict`에서 parameter가 아닌 항목으로, BatchNorm의 buffer 셋이다. 둘째 줄은 optimizer `state_dict`의 두 항목과, 첫 parameter에 대해 Adam이 둔 상태 세 가지다. parameter만 넣은 새 모델은 같은 입력에 대해 eval 모드의 출력이 최대 0.733 달랐다. eval 모드의 BatchNorm은 학습 중 모은 running 통계로 normalize하는데([4.6장 §4.2](04-06-regularization-normalization.md#42-학습-모드와-eval-모드)), 새 모델의 buffer는 처음 값 그대로이기 때문이다. `load_state_dict`의 `strict`는 기본값이 True이고, 이때 넣는 dict의 키가 module의 `state_dict()` 키와 정확히 같아야 한다 [@PyTorch2026d]. `load_state_dict`는 빠진 키와 남는 키를 반환값의 `missing_keys`와 `unexpected_keys`로 알려 준다 [@PyTorch2026d]. 블록은 `strict=False`로 키 검사를 끄고 돌려받은 `missing_keys`도 보지 않아서 빠뜨린 것을 알아채지 못했다.

### 1.2 빠뜨리면 이어 학습이 어긋난다

무엇을 빠뜨리면 얼마나 달라지는지 잰다. 데이터는 [4.9장 §2](04-09-learning-curves.md#2-모양별로-읽기)와 같은 합성 task(입력 20차원, class 5개)의 train 1,000개와 dev 5,000개다. 모델은 hidden layer(은닉층)마다 rectified linear unit(ReLU) 뒤에 dropout 0.2를 둔 MLP 20-64-64-5이고, Adam(learning rate 0.001)으로 batch(배치) 크기 50, 10 epoch 학습한다. `StepLR(step_size=4, gamma=0.5)`가 epoch 4와 8을 마칠 때마다 learning rate를 절반으로 줄인다. 이 실험에서 dropout은 torch 전역 generator를, shuffle은 `DataLoader`에 준 `generator`를 쓴다.

끊지 않고 10 epoch 학습한 모델을 기준으로 둔다. 비교할 쪽은 epoch 5를 마친 뒤 §1.1의 항목을 모두 checkpoint로 저장해 둔다. 그다음 새 프로세스가 하듯 같은 seed로 모델·optimizer·scheduler·generator를 처음과 같은 순서로 다시 만들고, checkpoint에서 일부만 복원해 epoch 6~10을 학습한다. seed 0~4로 돌린 결과다.

| 복원한 것 | 기준과의 parameter 최대 차이 | dev accuracy 차이 | epoch 6~10의 learning rate(seed 0) |
|---|---|---|---|
| 모두 | 0.0(다섯 seed 모두) | 0 | 0.0005, 0.0005, 0.0005, 0.00025, 0.00025 |
| optimizer 상태만 뺌 | 0.041~0.057 | $+0.042 \pm 0.001$ | 0.001, 0.001, 0.001, 0.0005, 0.0005 |
| optimizer 상태를 빼고 learning rate만 맞춤 | 0.018~0.023 | $-0.013 \pm 0.004$ | 기준과 같다 |
| scheduler 상태만 뺌 | 0.011~0.023 | $-0.001 \pm 0.002$ | 0.0005, 0.0005, 0.0005, 0.0005, 0.00025 |
| torch 전역 RNG 상태만 뺌 | 0.017~0.031 | $-0.014 \pm 0.003$ | 기준과 같다 |
| `generator` 상태만 뺌 | 0.023~0.031 | $-0.014 \pm 0.002$ | 기준과 같다 |
| model 상태만 복원함 | 0.047~0.082 | $+0.052 \pm 0.004$ | 0.001, 0.001, 0.001, 0.001, 0.0005 |

parameter 최대 차이는 모든 parameter 원소 가운데 기준과 가장 크게 다른 값의 차이이고, 칸의 범위는 다섯 seed에서 나온 값의 최소~최대다. dev accuracy 차이는 기준과의 차이를 다섯 seed로 평균한 값 ± standard deviation(표준편차)이다. 기준 모델에서 절댓값이 가장 큰 parameter는 seed마다 0.31~0.35였다. 실행 조건은 Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, CPU thread 6개, float32이고, 새 프로세스로 두 번 돌려 출력이 같았다. 코드는 [`book/code/part04/04-10-checkpoints-selection/`](../code/part04/04-10-checkpoints-selection/README.md)의 `resume.py`다.

모두 복원하면 다섯 seed 모두 끊었다 이은 학습의 parameter가 끊지 않은 학습과 정확히 같았다. 새 프로세스를 흉내 낸 이어 학습 방법이 맞다는 확인이다. 실제 데이터를 읽는 파이프라인에서 같은 확인은 [4.11장 §6.2](04-11-build-training-loop.md#62-이어-간-학습이-끊지-않은-학습과-같은가)가 한다. 나머지 줄은 일부를 빠뜨린 경우다.

- **optimizer 상태.** learning rate가 0.0005가 아니라 처음 값 0.001로 돌아갔다. learning rate가 optimizer의 `param_groups`에 들어 있어서다. 이 실행의 모델은 10 epoch 뒤에도 dev accuracy가 0.64~0.66으로 덜 학습된 상태라, 큰 learning rate로 더 나아간 쪽이 dev accuracy가 0.042 높았다. 빠뜨린 쪽이 좋아졌지만, 계획한 schedule대로 학습한 것은 아니다. learning rate만 맞춰 주어도 parameter는 최대 0.018~0.023 달랐다. Adam의 두 moment가 0에서 다시 시작하면 bias correction(편향 보정) 때문에 첫 step에서 parameter마다 거의 learning rate만큼 움직인다([4.5장 §3.4](04-05-optimizers-learning-rate.md#34-bias-correction과-첫-step)). gradient(기울기)의 크기와 상관없이 그렇다.
- **scheduler 상태.** 새 scheduler가 `step()` 횟수를 0부터 다시 세서 learning rate를 줄이는 시점이 epoch 9에서 10으로 한 epoch 밀렸다. 이 실행에서는 dev accuracy가 거의 같았지만 parameter는 최대 0.011~0.023 달랐다.
- **RNG 상태.** torch 전역 RNG 상태를 빼면 epoch 6의 dropout mask가 epoch 1과 같은 난수에서 다시 뽑힌다. `generator` 상태를 빼면 epoch 6의 shuffle 순서가 epoch 1과 같아진다. 아래 블록이 그 순서를 보인다.

```python
import torch
from torch.utils.data import DataLoader

def epochs(gen, n):                                     # gen을 쓰는 loader로 n epoch의 순서
    loader = DataLoader(torch.arange(6), batch_size=3, shuffle=True, generator=gen)
    return [[b.tolist() for b in loader] for _ in range(n)]

print("끊지 않음   ", epochs(torch.Generator().manual_seed(0), 3))
g = torch.Generator().manual_seed(0)
first = epochs(g, 1)
state = g.get_state()                                   # epoch 1 뒤에 저장했다
g2 = torch.Generator().manual_seed(0)                   # 이어 가는 프로세스는 같은 seed로 다시 만든다
print("상태 없이   ", first + epochs(g2, 2))
g3 = torch.Generator().manual_seed(0)
g3.set_state(state)
print("set_state   ", first + epochs(g3, 2))
```

```text
끊지 않음    [[[5, 1, 0], [3, 2, 4]], [[4, 2, 1], [3, 0, 5]], [[1, 5, 3], [2, 0, 4]]]
상태 없이    [[[5, 1, 0], [3, 2, 4]], [[5, 1, 0], [3, 2, 4]], [[4, 2, 1], [3, 0, 5]]]
set_state    [[[5, 1, 0], [3, 2, 4]], [[4, 2, 1], [3, 0, 5]], [[1, 5, 3], [2, 0, 4]]]
```

예제 6개를 batch 3개씩 섞어 세 epoch 동안 나눈 순서다. 상태 없이 이어 가면 둘째 epoch가 첫 epoch의 순서 `[5, 1, 0], [3, 2, 4]`를 그대로 반복했다. `set_state`로 복원하면 끊지 않은 순서와 같다.

빠뜨린 경우의 dev accuracy는 좋아지기도 나빠지기도 했다. 차이의 방향보다 중요한 것은 이어 간 학습이 더는 계획한 실험이 아니라는 점이다. 설정 하나를 바꾼 실험을 끊었다 이어 돌렸다면, 기준 실행과의 차이가 바꾼 설정에서 왔는지 빠뜨린 checkpoint 항목에서 왔는지 가를 수 없다.

이 실험은 epoch 경계에서 끊었다. epoch 중간에 끊기면 그 epoch에서 이미 본 batch도 알아야 한다. `Trainer`의 `ignore_data_skip=True`는 재개할 때 이미 본 데이터를 건너뛰지 않고 dataset(데이터셋) 처음부터 시작해 빠르지만, 중단된 학습과 결과가 맞지 않는다 [@HuggingFace2026h]. 기본값 `False`는 본 데이터를 건너뛰어 정확히 이어 간다 [@HuggingFace2026h]. 모두 담아도 다른 환경에서는 같아지지 않을 수 있다. PyTorch 문서는 완전히 재현 가능한 결과가 PyTorch 릴리스, commit, 플랫폼 사이에서 보장되지 않고, 같은 seed라도 CPU와 GPU 실행 사이에서 다를 수 있다고 쓴다 [@PyTorch2026].

> **핵심** 이어 학습할 checkpoint에는 model 상태, optimizer 상태(learning rate 포함), scheduler 상태, 진행 위치, RNG 상태(`DataLoader`의 `generator` 포함)를 모두 담는다. 하나만 빠뜨려도 이어 간 학습은 끊지 않은 학습과 다른 실행이 된다.

### 1.3 저장하고 불러오는 법

튜토리얼의 방법은 여러 구성 요소를 dict 하나로 묶어 `torch.save`로 직렬화하고, 불러올 때는 model과 optimizer를 먼저 만든 뒤 `torch.load`로 dict를 읽는 것이다 [@PyTorch2026j]. `load_state_dict`는 파일 경로가 아니라 dict를 받으므로 먼저 `torch.load`로 역직렬화해야 한다 [@PyTorch2026j]. 몇 가지 순서와 함정이 있다.

- optimizer는 저장된 parameter ID와 실제 parameter를 순서대로 짝지어, 추가 검증 없이 상태를 맞춘다 [@PyTorch2026j]. 그래서 이어 학습할 때는 model과 optimizer를 저장할 때와 같은 구조와 순서로 만든다.
- `Optimizer.load_state_dict`는 learning rate scheduler를 만든 뒤에 불러야 한다. 먼저 부르면 불러온 learning rate가 덮어쓰인다 [@PyTorch2026j]. §1.2의 코드도 이 순서를 따랐다.
- `state_dict()`가 돌려주는 객체는 shallow copy이고, module의 parameter와 buffer에 대한 참조를 담는다 [@PyTorch2026d]. 튜토리얼은 best model을 남기려고 `best_model_state = model.state_dict()`라고 쓰면 사본이 아니라 참조를 받으므로, 직렬화하거나 `deepcopy`하지 않으면 이후 학습으로 계속 바뀌어 마지막 상태가 된다고 경고한다 [@PyTorch2026j]. §3의 early stopping에서 best checkpoint를 메모리에 둘 때 특히 조심한다.
- GPU에서 저장한 파일을 CPU에서 부를 때는 `torch.load`의 `map_location`에 CPU를 준다 [@PyTorch2026j]. GPU tensor(텐서)가 든 파일은 기본으로 GPU에 올라가므로, `map_location='cpu'`로 부른 뒤 `load_state_dict`하면 GPU memory(GPU 메모리)가 한꺼번에 느는 것을 피할 수 있다 [@PyTorch2026j].
- 불러온 뒤에는 모드를 정한다. inference 전에는 `model.eval()`로 dropout과 batch normalization layer(층)를 evaluation 모드로 두고, 이어 학습하려면 `model.train()`으로 training 모드로 둔다 [@PyTorch2026j].

module을 통째로 저장하지 않는 데도 까닭이 있다. model 전체를 pickle로 저장하면 직렬화된 데이터가 저장할 때의 특정 class와 정확한 디렉터리 구조에 묶여, 다른 프로젝트에서 쓰거나 코드를 고친 뒤에 깨질 수 있다 [@PyTorch2026j]. Serialization 문서도 호환성 때문에 module 대신 `state_dict`만 저장하기를 권한다 [@PyTorch2026j].

불러오는 쪽에는 보안 문제가 있다. `torch.load`는 내부에서 unpickler를 쓰므로 믿을 수 없는 출처의 데이터를 불러오지 말라고 문서가 경고한다 [@PyTorch2026j]. PyTorch 2.6부터 `torch.load`는 `pickle_module` 인자를 주지 않으면 `weights_only=True`를 쓴다 [@PyTorch2026j]. `weights_only`는 unpickler가 tensor, 기본 type, dict와 `torch.serialization.add_safe_globals()`로 더한 type만 불러오도록 제한할지를 정한다 [@PyTorch2026j].

```python
import io
import torch
from torch import nn

model = nn.Linear(3, 2)
opt = torch.optim.Adam(model.parameters())
for obj in ({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": 5}, model):
    buf = io.BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    try:
        print(type(torch.load(buf)).__name__)           # weights_only를 따로 주지 않았다
    except Exception as e:
        print(type(e).__name__)
```

```text
dict
UnpicklingError
```

§1.1의 항목을 담은 dict는 기본 설정 그대로 읽혔다. module 객체를 통째로 저장한 파일은 기본 설정에서 `UnpicklingError`를 냈다. `nn.Module` 객체를 담은 옛 checkpoint를 불러와야 하면 문서는 `weights_only=False`를 권하되, 믿을 수 있는 출처의 파일에만 그렇게 하라고 쓴다 [@PyTorch2026j]. `weights_only=True`도 완전한 방어는 아니다. 원격 코드 실행 공격의 여지를 줄이지만 denial of service 공격은 막지 못하고, memory corruption을 완전히 막는다고 보장하지도 않는다 [@PyTorch2026j]. 남에게 배포할 weight는 [2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)의 safetensors로 저장한다. safetensors는 pickle과 달리 tensor를 안전하게 저장하는 단순한 형식이다 [@HuggingFace2026g].

## 2. best checkpoint의 지표

### 2.1 목표 metric을 validation set에서 잰다

epoch마다 checkpoint를 남기면 그중 하나를 골라야 한다. 이 장은 후보 모델 가운데 하나를 validation set의 점수로 고르는 일을 model selection(모델 선택)이라 부른다. 후보는 같은 학습의 epoch별 checkpoint일 수도 있고, hyperparameter가 다른 여러 학습일 수도 있다. 무엇으로 고를지가 먼저다. Goodfellow 등은 어떤 error metric을 쓸지 목표를 정하는 것이 필요한 첫 단계라고 쓰고, 그 까닭으로 그 metric이 이후의 모든 행동을 이끈다는 점을 든다 [@Goodfellow2016]. 응용의 효과를 재는 performance metric은 보통 모델을 학습하는 cost function과 다르다 [@Goodfellow2016]. [3.6장 §2](../part03-ml-basics/03-06-evaluation-design.md#2-loss와-metric은-다르다)에서 본 대로 학습은 loss로, 판단은 metric으로 한다.

[4.9장 §2.3](04-09-learning-curves.md#23-dev-loss는-오르는데-dev-accuracy는-오른다)에서 설정 B는 dev loss가 epoch 9~12에 가장 낮았다가 두 배 넘게 오르는 동안 dev accuracy는 떨어지지 않았다. 같은 학습을 다시 돌리며 따로 뽑은 test 10,000개도 epoch마다 재고, 세 가지 고르는 법을 비교한다. 모든 epoch의 checkpoint를 남겨 두었다고 보고, dev 5,000개로 고른다.

| 고르는 법 | 고른 epoch(seed 0~4) | test accuracy | test loss |
|---|---|---|---|
| dev loss가 가장 낮은 epoch | 9, 12, 9, 10, 11 | $0.8015 \pm 0.0028$ | $0.5208 \pm 0.0042$ |
| dev accuracy가 가장 높은 epoch | 21, 101, 91, 16, 17 | $0.8071 \pm 0.0030$ | $0.7065 \pm 0.1930$ |
| 마지막 epoch | 200 | $0.8086 \pm 0.0027$ | $1.0928 \pm 0.0265$ |

test accuracy는 dev loss로 고른 epoch가 가장 낮았다. dev accuracy로 고른 epoch와 마지막 epoch의 차이는 0.0015로 seed 사이의 standard deviation보다 작았다. test loss는 dev loss로 고른 epoch가 가장 낮고 마지막 epoch가 가장 높았다. dev loss로 고른 checkpoint의 test loss는 마지막 epoch의 절반보다 작았다. dev accuracy로 고른 epoch는 16에서 101까지 흩어졌고, 그 탓에 test loss도 seed마다 크게 달랐다. 실행 조건은 §1.2와 같고, 코드는 같은 폴더의 `earlystop.py`다. 마지막 epoch의 test accuracy가 dev loss로 고른 epoch보다 높았던 것은 이 task와 설정에서 나온 결과다.

그러니 「best」는 무엇으로 재느냐에 따라 다르다. 모델이 class 하나만 답하면 되고 그 정답률이 목표라면 dev accuracy나 그 task의 metric으로 고른다. 모델이 낸 확률을 그대로 쓸 계획이면 dev loss로 고르거나 calibration(보정)을 함께 본다. [4.9장 §2.3](04-09-learning-curves.md#23-dev-loss는-오르는데-dev-accuracy는-오른다)에서 본 대로 accuracy가 유지되는 동안에도 틀린 예측의 confidence score(신뢰도 점수)는 0.67에서 0.88로 커졌다.

### 2.2 threshold가 있는 metric

precision(정밀도)·recall(재현율)·F1처럼 threshold(임곗값) 하나에서 재는 metric으로 고를 때는 threshold도 함께 생각한다. threshold를 바꾸면 precision과 recall을 맞바꿀 수 있다 [@Goodfellow2016]. checkpoint마다 점수의 distribution(분포)이 다르므로, 0.5에 고정한 threshold에서 F1을 비교하면 그 threshold가 어느 checkpoint에 더 잘 맞았는지까지 섞여 들어간다. 두 가지 방법이 있다. checkpoint마다 [3.8장 §6.4](../part03-ml-basics/03-08-thresholds-curves.md#64-어느-데이터에서-고르나)처럼 validation set에서 threshold를 골라 그 threshold의 점수로 비교하거나, threshold를 모두 훑는 지표로 비교한다. Goodfellow 등은 곡선을 숫자 하나로 요약하는 방법으로 precision-recall curve(PR curve, 정밀도-재현율 곡선) 아래 면적을 보고하는 것을 든다 [@Goodfellow2016]. [3.8장 §3.2](../part03-ml-basics/03-08-thresholds-curves.md#32-average-precision)의 average precision(평균 정밀도)이 그런 지표다.

### 2.3 도구의 기본값

도구의 기본값도 확인한다. Hugging Face `Trainer`의 `load_best_model_at_end=True`는 학습 끝에 best checkpoint를 불러오고, 이때 `eval_strategy`를 정해야 하며 best checkpoint는 언제나 저장된다 [@HuggingFace2026h]. 비교할 metric의 이름을 받는 `metric_for_best_model`의 기본값은 `"loss"`이고, 다른 이름을 주면 그 이름이 `loss`로 끝나지 않는 한 `greater_is_better`의 기본값이 True가 된다 [@HuggingFace2026h]. 따로 정하지 않으면 accuracy가 아니라 loss로 best를 고른다는 뜻이다.

> **핵심** best checkpoint는 모델을 쓸 곳의 목표 metric을 validation set에서 재어 고른다. loss와 metric은 서로 다른 epoch를 고를 수 있으므로, 무엇으로 고를지는 학습을 시작하기 전에 정한다.

## 3. early stopping

### 3.1 절차

[3.5장 §3.3](../part03-ml-basics/03-05-overfitting-generalization.md#33-learning-curve와-멈추는-시점)에서 멈출 시점은 validation set으로 고른다고 했다. 그 절차가 early stopping이다. Goodfellow 등의 설명은 이렇다. validation set error가 나아질 때마다 model parameter의 사본을 저장하고, 학습이 끝나면 마지막 parameter가 아니라 그 사본을 돌려준다 [@Goodfellow2016]. 미리 정한 반복 수 동안 기록된 최고 validation error보다 나아진 parameter가 없으면 알고리즘을 끝낸다 [@Goodfellow2016].

같은 책의 알고리즘 7.1은 이 절차를 early stopping meta-algorithm으로 적고, 여러 학습 알고리즘과 validation set error를 재는 여러 방법에 두루 쓸 수 있다고 한다 [@Goodfellow2016]. 알고리즘에서 $n$은 평가 사이의 step 수이고, $p$는 patience, 곧 포기하기 전에 validation set error가 나빠지는 것을 지켜볼 횟수다 [@Goodfellow2016]. 알고리즘은 $n$ step 학습하고 validation error $v'$를 잰다. $v'$가 지금까지의 최고 $v$보다 작으면 횟수 $j$를 0으로 되돌리고 parameter 사본 $\boldsymbol{\theta}^*$와 그때의 step 수 $i^*$, 최고값 $v$를 고친다. 그렇지 않으면 $j$를 1 늘린다. $j < p$인 동안 이것을 반복하고, 끝나면 $\boldsymbol{\theta}^*$와 $i^*$를 돌려준다 [@Goodfellow2016]. best parameter의 사본을 들고 있는 비용은 대개 무시할 만하다. 더 느리고 큰 메모리(host memory나 disk)에 두어도 되고, 가끔 쓰기만 하고 학습 중에는 읽지 않기 때문이다 [@Goodfellow2016].

구현에서는 두 설정을 더 둔다. 하나는 무엇을 개선으로 칠지다. PyTorch Lightning의 `EarlyStopping`에서 `min_delta`는 개선으로 인정할 최소 변화이고, 절대 변화가 `min_delta` 이하이면 개선이 아닌 것으로 센다 [@Lightning2026]. 다른 하나는 방향이다. 같은 클래스의 `mode`는 `'min'`이나 `'max'`이고, `'min'`이면 지켜보는 값이 더 줄지 않을 때, `'max'`면 더 늘지 않을 때 멈춘다 [@Lightning2026]. loss는 `min`, accuracy는 `max`다.

이 장의 규칙은 다음과 같다. 지켜보는 값이 지금까지의 최고보다 `min_delta`를 넘게 나아지면 개선이다. 개선이면 그 epoch를 best로 기록하고 센 횟수를 0으로 되돌린다. 개선이 아니면 횟수를 1 늘리고, 횟수가 patience에 이르면 그 epoch에서 멈춘다. 손으로 따라가 본다. dev loss가 epoch 1부터 차례로 0.90, 0.70, 0.72, 0.69, 0.695, 0.71, 0.73, 0.68이고 patience가 3이다.

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| dev loss | 0.90 | 0.70 | 0.72 | 0.69 | 0.695 | 0.71 | 0.73 |
| 개선인가(`min_delta` 0) | 예 | 예 | 아니오 | 예 | 아니오 | 아니오 | 아니오 |
| 센 횟수 | 0 | 0 | 1 | 0 | 1 | 2 | 3 |

epoch 7에서 횟수가 3이 되어 멈추고, epoch 4의 checkpoint를 돌려준다. epoch 8의 0.68은 보지 못한다. `min_delta`가 0.02이면 epoch 4의 0.69는 최고 0.70보다 0.01만 나아져 개선이 아니다. epoch 3, 4, 5에서 횟수가 1, 2, 3이 되어 epoch 5에서 멈추고 epoch 2를 돌려준다. `min_delta`를 키우면 작은 개선을 무시해 더 일찍 멈춘다.

> **표준과 관례** patience를 세는 법은 구현마다 조금씩 다르다. Goodfellow 등의 알고리즘 7.1은 나빠짐을 지켜본 횟수 $j$가 $p$보다 작은 동안 반복한다 [@Goodfellow2016]. Lightning의 `EarlyStopping`은 개선이 없을 때마다 횟수를 1 늘려 patience 이상이 되면 멈추고, 개선되면 0으로 되돌린다 [@Lightning2026]. 이 장의 규칙과 같다. 기본값은 `min_delta=0.0`, `patience=3`, `mode="min"`이다 [@Lightning2026]. Lightning의 patience는 training epoch 수가 아니라 개선이 없는 validation 검사 횟수를 센다. `check_val_every_n_epoch=10`, `patience=3`이면 멈추기 전에 적어도 40 epoch를 학습한다 [@Lightning2026]. Hugging Face의 `EarlyStoppingCallback`도 평가 호출 횟수로 센다. 지정한 metric이 `early_stopping_patience`번의 평가 호출 동안 나빠지면 멈추고 [@HuggingFace2026j], 기본값은 `early_stopping_patience=1`, `early_stopping_threshold=0.0`이다 [@HuggingFace2026j]. 이 callback은 `load_best_model_at_end` 기능에 기대어 best metric을 정하고, `save_steps`가 `eval_steps`와 다르면 다음 저장 step까지 early stopping이 일어나지 않는다 [@HuggingFace2026j]. 정의도 문서마다 다르다. Google의 용어집은 early stopping을 validation dataset의 loss가 늘기 시작할 때 학습을 멈추는 regularization 방법으로 정의해 loss를 기준으로 쓴다 [@Google2026]. 이 책은 loss든 metric이든 validation set에서 재는 값을 지켜보는 절차를 early stopping이라 부른다.

### 3.2 직접 구현

이 장의 규칙을 클래스로 짠다.

```python
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0, mode="min"):
        self.patience, self.min_delta, self.sign = patience, min_delta, (1 if mode == "min" else -1)
        self.best, self.wait = float("inf"), 0          # max mode는 부호를 바꿔 min으로 다룬다
    def step(self, value):                              # True면 멈춘다
        v = self.sign * value
        self.improved = v < self.best - self.min_delta  # min_delta보다 크게 나아져야 개선
        self.best, self.wait = (v, 0) if self.improved else (self.best, self.wait + 1)
        return self.wait >= self.patience
def run(values, **kw):                                  # 멈춘 epoch와 best epoch(1부터 센다)
    es, best_epoch = EarlyStopping(**kw), None
    for epoch, v in enumerate(values, 1):
        stop = es.step(v)
        best_epoch = epoch if es.improved else best_epoch   # 실제 학습이면 여기서 best checkpoint를 저장한다
        if stop:
            return epoch, best_epoch
    return epoch, best_epoch

dev_loss = [0.90, 0.70, 0.72, 0.69, 0.695, 0.71, 0.73, 0.68]
print(run(dev_loss, patience=3), run(dev_loss, patience=3, min_delta=0.02))
```

```text
(7, 4) (5, 2)
```

§3.1의 손 계산과 같다. `max` mode는 값에 $-1$을 곱해 `min`으로 다룬다. 실제 학습에서는 `es.improved`가 참인 epoch마다 checkpoint를 저장하고, 멈춘 뒤 그 checkpoint를 불러온다. 메모리에 둘 때는 §1.3대로 `copy.deepcopy(model.state_dict())`로 복사본을 만든다.

PyTorch의 `ReduceLROnPlateau`는 같은 판단으로 learning rate를 줄이는 scheduler다([4.9장 §2.5](04-09-learning-curves.md#25-learning-rate를-줄인-뒤-계단)). `mode`, 개선 없이 허용하는 epoch 수 `patience`, 새 최적을 재는 기준 `threshold`로 metric이 개선을 멈췄는지 판단한다 [@PyTorch2026i]. 다만 동작하는 조건이 「나쁜 epoch 수가 patience보다 클 때」다 [@PyTorch2026i]. 이 장의 규칙은 「patience 이상일 때」 멈추므로, `ReduceLROnPlateau`의 patience를 $p - 1$로 두면 이 장의 patience $p$와 같은 epoch에서 처음 동작해야 한다. `threshold_mode='abs'`이면 `min` mode의 기준이 best에서 `threshold`를 뺀 값이므로 [@PyTorch2026i] `threshold`가 `min_delta` 역할을 한다. patience 1~5, `min_delta` 0과 0.05, `min`과 `max`의 조합 20개마다 길이 30인 무작위 수열을 100개씩 새로 뽑아 모두 2,000개를 넣고, 클래스가 멈춘 epoch와 `ReduceLROnPlateau`가 처음 learning rate를 줄인 epoch를 비교했다. 다른 경우는 0개였다. patience를 $p$ 그대로 주면 2,000개 모두 달랐다. 코드는 같은 폴더의 `check_early_stopping.py`다.

### 3.3 patience와 지켜볼 지표

§2.1과 같은 학습(4.9장 설정 B, 200 epoch, seed 0~4)의 epoch별 기록에 이 클래스를 적용한다. early stopping은 학습 경로를 바꾸지 않고 멈출 시점만 정하므로, 200 epoch를 한 번 학습해 기록한 값을 epoch 순서대로 넣어도 patience마다 따로 학습한 것과 결과가 같다. `min_delta`는 0이다. 고른 checkpoint는 best epoch의 것이고, 멈춘 epoch의 모델은 그 시점의 마지막 모델이다.

| 지켜볼 지표(dev 5,000개) | patience | 멈춘 epoch | 고른 epoch | 고른 checkpoint의 test accuracy | test loss | 멈춘 epoch 모델의 test accuracy |
|---|---|---|---|---|---|---|
| dev loss | 1 | 7~10 | 6~9 | $0.7872 \pm 0.0069$ | $0.5456 \pm 0.0151$ | $0.7878 \pm 0.0037$ |
| dev loss | 3 | 12~15 | 9~12 | $0.8015 \pm 0.0028$ | $0.5208 \pm 0.0042$ | $0.8017 \pm 0.0057$ |
| dev loss | 10 | 19~22 | 9~12 | $0.8015 \pm 0.0028$ | $0.5208 \pm 0.0042$ | $0.8060 \pm 0.0025$ |
| dev loss | 20 | 29~32 | 9~12 | $0.8015 \pm 0.0028$ | $0.5208 \pm 0.0042$ | $0.8080 \pm 0.0018$ |
| dev accuracy | 1 | 7~12 | 6~11 | $0.7898 \pm 0.0102$ | $0.5412 \pm 0.0201$ | $0.7905 \pm 0.0080$ |
| dev accuracy | 3 | 13~20 | 10~17 | $0.8051 \pm 0.0032$ | $0.5401 \pm 0.0176$ | $0.8064 \pm 0.0037$ |
| dev accuracy | 10 | 23~31 | 13~21 | $0.8055 \pm 0.0025$ | $0.5537 \pm 0.0263$ | $0.8075 \pm 0.0015$ |
| dev accuracy | 20 | 35~44 | 15~24 | $0.8061 \pm 0.0033$ | $0.5726 \pm 0.0258$ | $0.8080 \pm 0.0027$ |

epoch 칸은 다섯 seed의 최소~최대이고, 점수 칸은 평균 ± standard deviation이다. 표에서 읽을 것은 넷이다.

- **patience 1은 너무 일찍 멈췄다.** dev loss는 epoch 9~12에 가장 낮지만, 그 전에 한 번만 올라도 멈춘다. 다섯 seed 가운데 넷이 그 최저점보다 앞선 epoch 6~8을 골랐고(seed 0은 최저점인 epoch 9를 골랐다), test accuracy는 0.787로 patience 3보다 0.014 낮았다.
- **dev loss를 지켜보면 patience 3부터 같은 checkpoint를 골랐다.** 다섯 seed 모두 200 epoch 전체에서 dev loss가 가장 낮은 epoch와 같았다. patience를 더 키우면 고르는 것은 같고 학습하는 epoch만 12~15에서 29~32로 늘었다.
- **dev accuracy를 지켜보면 patience를 키울수록 더 뒤의 epoch를 골랐다.** 아래 그림의 seed 0에서 dev accuracy는 epoch 13부터 0.80~0.81 사이를 오르내린다. 이런 오르내림에는 평가의 흔들림도 섞여 있다([4.9장 §3](04-09-learning-curves.md#3-dev-지표의-오르내림)). 그 사이에서 조금 더 높은 값이 나올 때마다 best가 뒤로 옮겨 갔다. patience 3~20에서 test accuracy는 0.805~0.806으로 거의 같았고, test loss는 0.540에서 0.573으로 커졌다.
- **고른 checkpoint가 마지막 모델보다 늘 나은 것은 아니었다.** 이 task에서는 epoch 200까지 test accuracy가 떨어지지 않았다(§2.1). 그래서 멈춘 epoch 모델의 test accuracy가 고른 checkpoint보다 조금씩 높았다. best checkpoint로 돌아가는 것은 지켜본 dev 지표에서 가장 좋은 모델을 고르는 일이지, 다른 지표에서도 가장 좋은 모델을 보장하지 않는다.

![early stopping이 멈추는 epoch와 고르는 epoch](../figures/04-10-early-stopping.svg)

그림: seed 0의 dev 5,000개로 잰 dev loss(위)와 dev accuracy(아래)의 epoch 1~40 구간이다(학습은 200 epoch). 파란 점은 고른 epoch, 「p3」과 「p10」 점선은 patience 3과 10에서 멈춘 epoch, 옅은 주황 띠는 patience 10에서 고른 epoch부터 멈출 때까지 기다린 구간이다. dev loss는 두 patience 모두 epoch 9를 골랐다. dev accuracy는 patience 3이 epoch 16을, patience 10이 epoch 21을 골랐다.

dev set이 작으면 지표가 더 흔들린다. 같은 학습에서 dev 5,000개 가운데 앞 500개만 써서 dev accuracy를 patience 1로 지켜보면 다섯 seed가 epoch 6~9에 멈췄다. 고른 checkpoint의 test accuracy는 $0.7731 \pm 0.0069$로, dev 5,000개를 쓸 때의 0.790보다도 낮았다. patience 3이면 epoch 12~16에 멈춰 test accuracy가 $0.7991 \pm 0.0061$이었다. [4.9장 §3.2](04-09-learning-curves.md#32-학습의-흔들림과-평가의-흔들림)에서 dev 200개로 잰 accuracy는 epoch 사이에 standard error(표준 오차)와 비슷한 크기로 움직였다. 흔들림으로 한 번 높게 나온 값이 best가 되면, 그 뒤로 그보다 낮은 값이 patience번 연달아 나오기 쉬워 일찍 멈춘다.

### 3.4 언제 쓰나

early stopping이 쓸모 있는 것은 지켜보는 지표가 학습을 오래 하면 나빠질 때다. [4.9장 §2.2](04-09-learning-curves.md#22-벌어진다)에서 본 대로, overfitting(과적합)할 만큼 capacity(용량)가 큰 모델은 training error(학습 오차)가 꾸준히 줄어도 validation set error가 다시 오르는 일이 흔하다. §3.3에서 dev loss가 그랬고, early stopping으로 고른 checkpoint의 test loss는 마지막 epoch의 절반보다 작았다. 지표가 나빠지지 않는다면 이득이 작다. 같은 학습에서 dev accuracy는 오래 학습해도 떨어지지 않았고, early stopping으로 고른 checkpoint의 test accuracy는 마지막 epoch보다 조금 낮았다.

Goodfellow 등은 early stopping을 아마 deep learning(딥러닝)에서 가장 흔히 쓰는 regularization이라고 쓰고, 그 까닭으로 효과와 단순함을 든다 [@Goodfellow2016]. 학습 절차, objective function(목적 함수), 허용하는 parameter 값을 거의 바꾸지 않으므로 학습 dynamics를 해치지 않고 쓰기 쉽다 [@Goodfellow2016]. 혼자 쓸 수도 있고 다른 regularization 전략과 함께 쓸 수도 있다 [@Goodfellow2016]. 학습 반복 수를 줄여 계산 비용을 낮추고, cost function에 penalty 항과 그 gradient 계산을 더하지 않고도 regularization을 준다 [@Goodfellow2016]. §3.3에서도 dev loss를 patience 3으로 지켜본 학습은 200 epoch 가운데 15 epoch 안에 끝났다.

대가도 있다. 학습 중 validation set을 주기적으로 평가해야 하고, 이것이 이 방법의 유일한 큰 비용이다 [@Goodfellow2016]. [4.9장 §3.2](04-09-learning-curves.md#32-학습의-흔들림과-평가의-흔들림)에서 본 대로, training set(학습 세트)보다 작은 validation set을 쓰거나 덜 자주 평가하면 이 비용은 줄지만 가장 좋은 학습 시간을 더 거칠게 어림하게 된다. validation set을 너무 줄이면 §3.3의 dev 500개처럼 흔들림 때문에 일찍 멈출 수 있다. 그 실험에서는 patience를 1에서 3으로 키우자 고른 checkpoint의 test accuracy가 0.773에서 0.799로 올랐다. 지켜보는 값이 NaN이 되는 경우도 있다. Lightning의 `EarlyStopping`은 기본 설정(`check_finite=True`)에서 지켜보는 값이 NaN이나 무한대가 되면 멈춘다 [@Lightning2026]. 직접 짠 클래스에서는 NaN과의 비교가 늘 거짓이므로 개선이 아닌 것으로 세어진다. NaN이 나는 학습의 원인은 [4.7장 §2](04-07-training-stability.md#2-learning-rate와-발산)에서 찾는다.

### 3.5 validation으로 쓴 데이터를 다시 쓰기

early stopping에는 validation set이 필요하므로, 일부 training data를 모델에 주지 못한다 [@Goodfellow2016]. 이 데이터까지 쓰고 싶으면 early stopping이 끝난 뒤 모든 training data로 추가 학습을 할 수 있고, Goodfellow 등은 두 전략을 든다 [@Goodfellow2016].

- **처음부터 다시(알고리즘 7.2).** 모델을 다시 초기화하고, 모든 데이터로 첫 학습에서 최적으로 정한 step 수만큼 학습한다 [@Goodfellow2016]. 미묘한 점이 있다. training set이 커지면 epoch 한 번에 필요한 parameter update 수가 많아진다 [@Goodfellow2016]. 그래서 첫 학습과 같은 update 수로 다시 학습할지, 같은 epoch 수로 다시 학습할지 판단할 좋은 방법이 없다 [@Goodfellow2016].
- **이어서(알고리즘 7.3).** 첫 학습의 parameter를 그대로 두고 모든 데이터로 학습을 이어 가되, validation set의 평균 loss가 early stopping이 멈춘 시점의 training set objective 값 아래로 떨어질 때까지 한다 [@Goodfellow2016]. 처음부터 다시 학습하는 비용은 피하지만 덜 안정적이다. validation objective가 목표값에 끝내 닿지 않을 수 있어 끝난다는 보장도 없다 [@Goodfellow2016].

어느 쪽이든 다시 학습한 모델은 고르는 데 쓸 validation set이 따로 없다. 그래서 고르기는 첫 학습에서 끝내고, 성능은 test set으로 잰다(§5).

### 3.6 (심화) early stopping은 왜 regularization인가

Goodfellow 등은 early stopping을 학습 step 수를 또 하나의 hyperparameter로 보는 매우 효율적인 hyperparameter 선택 알고리즘으로 볼 수 있다고 쓴다 [@Goodfellow2016]. 이 hyperparameter는 학습 한 번이 여러 값을 시험한다는 점에서 특이하다 [@Goodfellow2016]. 같은 책은 Bishop(1995a)과 Sjöberg·Ljung(1995)을 들어, early stopping이 optimization(최적화)을 초기 parameter 값 근처의 비교적 작은 parameter 공간으로 제한하는 효과가 있다고 소개한다 [@Goodfellow2016]. optimization step 수 $\tau$와 learning rate $\eta$의 곱 $\tau\eta$를 유효 capacity의 척도로 볼 수 있다 [@Goodfellow2016]. gradient의 크기에 상한이 있다(bounded)고 가정하면, step 수와 learning rate를 함께 제한하는 것이 초기 parameter 값에서 도달할 수 있는 parameter 공간의 크기를 제한한다 [@Goodfellow2016]. 단순 gradient descent(경사 하강법)에서 step 하나에 parameter가 움직이는 거리는 learning rate와 gradient 크기의 곱을 넘지 않으므로, $\tau$ step 뒤에도 초기값에서 $\tau\eta$에 gradient 크기의 상한을 곱한 거리 안에 머물기 때문이다. 이런 뜻에서 $\tau\eta$는 weight decay coefficient의 역수처럼 행동한다 [@Goodfellow2016]. 단순한 linear model(선형 모델)에 quadratic error function과 단순 gradient descent를 쓰는 경우에는 early stopping이 L2 regularization과 동등함을 보일 수 있다 [@Goodfellow2016]. objective function을 quadratic으로 근사하고 Hessian(헤세 행렬)의 eigenvalue(고윳값)가 모두 작다고 가정하면, 학습 반복 수 $\tau$는 L2 regularization coefficient에 반비례하는 역할을 한다 [@Goodfellow2016]. 오래 학습할수록 weight decay를 약하게 건 것과 비슷하다는 뜻이다. [3.5장 §5.2](../part03-ml-basics/03-05-overfitting-generalization.md#52-regularization과-weight-decay)의 weight decay와 다른 점도 있다. early stopping은 validation set error를 지켜 좋은 지점에서 멈추므로, 여러 값을 시험해야 하는 weight decay와 달리 regularization의 양을 자동으로 정한다 [@Goodfellow2016].

## 4. 여러 지표를 평균할 때

### 4.1 평균은 교환 비율을 정한다

지표가 여럿이면 평균해 숫자 하나로 고르고 싶어진다. accuracy 0.9와 드문 class의 F1 0.3을 평균하면 0.6이다. accuracy 0.6, F1 0.6인 checkpoint의 평균도 0.6이다. 평균이 같아도 두 checkpoint는 전혀 다른 모델이다. 앞의 것은 드문 class를 거의 찾지 못하고, 뒤의 것은 전체 정답률이 낮다.

두 지표를 같은 비중으로 평균하면 한 지표가 0.01 오르는 것과 다른 지표가 0.01 내리는 것을 맞바꾸어도 된다고 정한 셈이다. 이 교환 비율이 문제에 맞는지 따져 보지 않으면, 후보 사이에서 더 크게 움직이는 지표가 선택을 정한다. 세 checkpoint로 본다.

| checkpoint | accuracy | 드문 class의 F1 | 두 값의 평균 |
|---|---|---|---|
| A | 0.905 | 0.30 | 0.6025 |
| B | 0.903 | 0.38 | 0.6415 |
| C | 0.901 | 0.45 | 0.6755 |

세 후보 사이에서 accuracy는 0.004만 움직이고 F1은 0.15 움직인다. 평균의 순서는 F1의 순서와 같다. 비중을 반씩 주었지만 실제로는 F1 하나로 고른 셈이다. 반대로 accuracy가 크게 움직이는 후보들이었다면 accuracy가 선택을 정했을 것이다. 방향도 맞춰야 한다. loss는 낮을수록, accuracy는 높을수록 좋으므로 그대로 더하면 뜻이 없다.

### 4.2 평균이 감추는 class

macro average도 평균이다. class마다 구한 F1을 같은 비중으로 평균하므로, class imbalance(클래스 불균형)를 고려하지 않는다 [@ScikitLearn2026c]. [3.7장 §5.3](../part03-ml-basics/03-07-precision-recall-f1.md#53-왜-다른-숫자가-나오나)에서 본 대로 macro는 micro average(마이크로 평균)보다 드문 class의 성능을 크게 드러낸다. 그래도 평균인 이상 class 하나의 실패를 다른 class가 덮을 수 있다. class 5개짜리 두 checkpoint를 본다.

| checkpoint | class별 F1 | macro F1 | 가장 낮은 class F1 |
|---|---|---|---|
| P | 0.95, 0.93, 0.92, 0.90, 0.00 | 0.740 | 0.00 |
| Q | 0.75, 0.72, 0.70, 0.70, 0.68 | 0.710 | 0.68 |

macro F1로 고르면 P다. P는 다섯째 class를 한 번도 맞히지 못한다. F1이 0인 class 하나가 macro를 낮추는 폭은 많아야 $1/K$다($K$는 class 수). class가 5개면 0.2이지만 100개면 0.01이다. class 100개 가운데 하나가 0이고 나머지가 0.95이면 macro F1은 0.9405다. 그래서 macro 평균 하나만 보지 않고 [3.7장 §6](../part03-ml-basics/03-07-precision-recall-f1.md#6-무엇을-보고할까)대로 class별 표를 함께 본다.

### 4.3 대신 쓸 것

평균 대신 고르는 규칙을 다음 셋 가운데서 고른다.

| 방법 | 정하는 것 | 예 |
|---|---|---|
| 지표 하나 | 무엇이 가장 중요한가 | 정답률이 목표면 dev accuracy |
| 비중을 밝힌 합 | 지표 사이의 교환 비율 | 실수마다 비용을 매긴 총비용 |
| 주 지표 + 제약 | 지켜야 할 하한과 그 위에서 키울 것 | 모든 class의 F1이 0.5 이상인 것 가운데 macro F1이 가장 높은 것 |

비중을 밝힌 합의 대표가 비용이다. Goodfellow 등은 한 종류의 실수가 다른 종류보다 훨씬 비싸면 error rate(오류율) 대신 실수마다 비용을 다르게 매긴 총비용을 잴 수 있다고 쓰고, e-mail spam classification(분류)을 예로 든다 [@Goodfellow2016]. 비용이 정해져 있으면 비중이 문제에서 나오므로 교환 비율을 따로 고민할 필요가 없다.

주 지표 + 제약은 [3.8장 §6.3](../part03-ml-basics/03-08-thresholds-curves.md#63-제약이-있을-때)에서 threshold를 고를 때 쓴 방식이다. Goodfellow 등은 시스템이 답을 내놓을 수 있는 예제의 비율을 coverage라 부르고, coverage를 내주고 accuracy를 얻을 수 있다고 쓴다 [@Goodfellow2016]. 그들의 Street View 주소 번호 전사 task는 coverage 95%를 유지하면서 사람 수준의 전사 accuracy에 이르는 것을 목표로 했고, 사람 수준은 accuracy 98%였다 [@Goodfellow2016]. 하한(coverage 95%)을 먼저 지키고 그 위에서 주 지표(accuracy)를 키운 것이다. §4.2의 예에 「모든 class의 F1이 0.5 이상」이라는 제약을 걸면 P는 탈락하고 Q가 선택된다.

어느 규칙이든 학습을 시작하기 전에 정하고 적어 둔다. 결과를 보고 규칙을 정하면 그것도 validation set으로 한 선택이 된다(§5).

> **핵심** 여러 지표의 평균은 교환 비율을 몰래 정하고, 후보 사이에서 더 크게 움직이는 지표가 선택을 정한다. 평균을 쓰려면 비중을 밝히고, 아니면 주 지표 하나에 제약을 건다.

## 5. 고르기가 점수를 부풀린다

[3.4장 §2](../part03-ml-basics/03-04-data-splits.md#2-고르면-점수가-부풀려진다)에서 여러 후보 가운데 점수가 가장 높은 것을 고르면 그 점수가 부풀려지는 것을 보았다. checkpoint 선택과 early stopping도 같은 일이다. 학습 step 수라는 hyperparameter를 validation set으로 고르기 때문이다. Goodfellow 등은 validation set이 hyperparameter를 「학습」하는 데 쓰이므로 validation set error가 generalization error(일반화 오차)를 과소평가하지만, 그 폭은 보통 training error가 과소평가하는 폭보다 작다고 쓴다 [@Goodfellow2016].

§2.1과 §3.3의 학습에서 고른 checkpoint의 dev accuracy와 test accuracy를 비교했다. dev accuracy로 고른 경우만 본다.

| 고른 방법 | dev accuracy − test accuracy |
|---|---|
| dev 5,000개에서 accuracy가 가장 높은 epoch | $+0.0017 \pm 0.0032$ |
| dev 500개에서 accuracy가 가장 높은 epoch | $+0.0137 \pm 0.0172$ |
| dev 500개, early stopping patience 1 | $+0.0013 \pm 0.0104$ |
| dev 500개, early stopping patience 20 | $+0.0132 \pm 0.0176$ |

dev 500개로 고르면 고른 checkpoint의 dev accuracy가 test accuracy보다 평균 0.014 높았다. 같은 dev 500개에서 accuracy 0.8의 standard error는 0.018이다. patience를 키워 더 많은 epoch를 후보로 볼수록 차이가 컸다. dev 5,000개로 고르면 차이가 0.002로 작았다. seed가 다섯뿐이라 standard deviation이 평균보다 크므로, 이 수는 크기를 어림하는 정도로 읽는다. 후보가 많고 validation set이 작을수록 고른 점수는 더 부풀려진다.

그래서 test set은 고르기가 모두 끝난 뒤에 쓴다. Goodfellow 등은 모든 hyperparameter optimization이 끝난 뒤에 test set으로 generalization error를 추정할 수 있다고 쓴다 [@Goodfellow2016]. scikit-learn 문서도 학습은 training set으로, 평가는 validation set으로 한 뒤 실험이 성공한 듯하면 test set에서 최종 평가를 하라고 적는다 [@ScikitLearn2026]. hyperparameter를 test set 성능에 맞춰 조정하면 test set의 정보가 모델로 새어, evaluation metric이 더는 generalization(일반화) 성능을 보고하지 못한다 [@ScikitLearn2026]. Google의 Machine Learning Crash Course(MLCC)는 validation set으로 반복 평가해 좋아 보이면 test set으로 다시 확인하는 흐름을 권한다 [@Google2026c]. 그 흐름에서도 같은 데이터로 결정을 많이 할수록 새 데이터에서 잘 예측하리라는 확신이 줄어든다 [@Google2026c]. MLCC는 이를 두고 validation set과 test set도 반복해 쓰면 닳는다고 쓴다 [@Google2026c]. 여러 seed로 결과의 흔들림을 재고 두 설정의 차이를 검정하는 법은 12.2장, hyperparameter를 체계적으로 찾는 법은 12.3장에서 본다.

## 6. 저장 정책

### 6.1 무엇을 남기나

학습 중 남기는 checkpoint는 쓰임이 셋이다.

| 남길 것 | 쓰임 | 담는 것 |
|---|---|---|
| 마지막 checkpoint | 끊기면 이어 학습한다 | §1.1의 모두 |
| best checkpoint | 고른 모델. 학습이 끝나면 이것을 쓴다 | 배포만 할 것이면 model 상태, 이어 학습할 수도 있으면 모두 |
| 가장 나중에 저장한 $k$개 | 마지막 checkpoint로 이어 갈 수 없을 때(저장 도중 끊겨 파일이 깨졌거나, 마지막 구간에서 loss가 발산해 그 앞에서 설정을 바꿔 다시 가려 할 때) 몇 단계 앞에서 다시 시작한다 | §1.1의 모두 |

Hugging Face `Trainer`의 설정이 이 구성을 보여 준다. `save_total_limit`은 남길 checkpoint의 최대 수로 오래된 것부터 지운다 [@HuggingFace2026h]. `load_best_model_at_end=True`이면 best checkpoint는 늘 남고 나머지 자리는 나중에 저장한 것이 차지해, 예를 들어 5로 두면 가장 나중에 저장한 4개와 best를 남긴다 [@HuggingFace2026h]. `save_strategy="best"`는 새 best metric이 나올 때마다 저장한다 [@HuggingFace2026h]. `load_best_model_at_end=True`일 때는 `save_strategy`가 `eval_strategy`와 같아야 하고(`"best"`인 경우는 빼고), `"steps"`이면 `save_steps`가 `eval_steps`의 배수여야 한다 [@HuggingFace2026h]. 평가한 step에 checkpoint가 있어야 그 평가로 고를 수 있다는 뜻이다.

저장 간격은 학습이 끊길 가능성이 정한다. [2.6장 §2.2](../part02-math-and-tools/02-06-dev-environment.md#22-spot-vm-싸지만-회수될-수-있다)의 spot VM처럼 언제든 회수될 수 있으면 마지막 checkpoint를 일정한 간격으로 VM 밖에 남긴다. `Trainer`의 `enable_jit_checkpoint`는 preemptible 작업이 SIGTERM 신호를 받으면 바로 checkpoint를 남기고 끝내게 한다 [@HuggingFace2026h]. 2.6장에서 본 대로 알림 뒤의 시간이 짧을 수 있으니, 이것은 정기 저장을 대신하지 않고 보탠다.

### 6.2 크기 어림

checkpoint 하나의 크기는 parameter당 바이트로 어림한다. float32 weight는 parameter당 4바이트이고, Adam의 두 moment는 parameter와 같은 shape이므로 8바이트를 더한다([4.8장 §2.1](04-08-gpu-memory.md#21-784-128-10-mlp를-float32와-adam으로)). gradient는 다음 step에서 새로 계산하므로 checkpoint에 담지 않는다. 그래서 float32와 Adam으로 학습하는 모델의 이어 학습용 checkpoint는 weight만 저장한 파일의 약 3배다. 784-128-10 MLP로 잰다.

```python
import io
import torch
from torch import nn

def nbytes(obj):                                        # torch.save로 쓴 바이트 수
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell()

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
nn.functional.cross_entropy(model(torch.randn(64, 784)), torch.randint(0, 10, (64,))).backward()
opt.step()                                              # Adam 상태는 첫 step에서 생긴다
w = nbytes(model.state_dict())
full = nbytes({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": 1})
print(w, full, round(full / w, 3))
```

```text
409309 1226483 2.996
```

weight만 저장한 파일은 409,309바이트다. weight 숫자 407,080바이트(parameter 101,770개 × 4바이트)에 파일 구조로 2,229바이트가 붙었다. optimizer 상태까지 담으면 1,226,483바이트로 2.996배다. weight와 두 moment를 합친 1,221,240바이트에 5,243바이트가 붙었다. `torch.save`는 기본으로 압축하지 않은 ZIP64 archive를 쓰고, 그 안에 storage마다 파일을 따로 둔다 [@PyTorch2026j]. 그래서 숫자 바이트가 거의 그대로 파일 크기가 된다. 튜토리얼은 optimizer 종류를 정하지 않고, 이런 checkpoint가 흔히 model만 저장한 것보다 2~3배 크다고 쓴다 [@PyTorch2026j].

[4.8장 §2.2](04-08-gpu-memory.md#22-smollm2-135m)의 SmolLM2-135M(parameter 134,515,008개)이라면 float32 weight가 538,060,032바이트이고, Adam 상태까지 담은 checkpoint는 1,614,180,096바이트(1.61 GB)다. 이런 checkpoint를 5개 남기면 8.07 GB다. 가장 나중에 저장한 $k$개를 몇 개로 할지는 이 크기와 저장 공간으로 정한다. best checkpoint를 배포에만 쓸 것이면 model 상태만 남겨 3분의 1로 줄인다. `Trainer`의 `save_only_model`이 그런 설정이다(§1.1).

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| checkpoint와 activation checkpointing | checkpoint는 학습 상태를 파일로 남긴 것이다. activation checkpointing은 계산을 메모리와 맞바꾸는 기법으로, forward의 중간 tensor를 backward까지 들고 있지 않고 backward 때 다시 계산한다 [@PyTorch2026i]. 한 step 안의 메모리 문제다([4.8장 §7](04-08-gpu-memory.md#7-activation-checkpointing)) |
| best checkpoint와 마지막 checkpoint | best는 지켜본 validation 지표가 가장 좋았던 것이고, 마지막은 가장 나중에 저장한 것이다. 이어 학습은 마지막에서 하고, 학습이 끝나면 best를 쓴다. 다른 지표로는 마지막이 더 좋을 수 있다(§3.3) |
| early stopping과 learning rate schedule(학습률 스케줄)의 끝 | `CosineAnnealingLR`의 `T_max`처럼 schedule은 미리 정한 길이에 맞춰 learning rate를 바꾼다 [@PyTorch2026f]. early stopping은 validation 지표를 보고 그보다 일찍 멈출 수 있다. `ReduceLROnPlateau`는 정체를 보고 멈추는 대신 learning rate를 줄인다(§3.2) |
| patience의 단위 | 평가를 epoch마다 하면 epoch 수와 같다. 평가를 덜 자주 하면 patience는 평가 횟수이므로 학습 epoch는 그보다 훨씬 많다(§3.1 「표준과 관례」) |
| validation 점수와 test 점수 | 고른 checkpoint의 validation 점수는 고르기에 쓴 점수라 부풀려져 있다. 보고할 성능은 고르기가 끝난 뒤 test set에서 한 번 잰 값이다(§5) |

## 정리

- 이어 학습할 checkpoint에는 model 상태(parameter와 buffer), optimizer 상태(parameter마다의 상태와 learning rate), scheduler 상태, 진행 위치, RNG 상태(`DataLoader`의 `generator` 포함), 설정을 담는다. 배포용은 model 상태만이고, 남에게 줄 weight는 safetensors로 저장한다.
- 합성 task에서 epoch 5 뒤에 끊었다 이었을 때, 모두 복원하면 parameter가 끊지 않은 학습과 정확히 같았다. optimizer 상태를 빼면 learning rate까지 처음 값으로 돌아가, 기준과 가장 크게 다른 parameter의 차이가 seed에 따라 0.041~0.057이었고, scheduler·전역 RNG·`generator` 상태 가운데 하나만 빼도 0.011~0.031 달라졌다.
- `torch.load`는 PyTorch 2.6부터 기본으로 `weights_only=True`를 쓴다. `state_dict`를 담은 dict는 그대로 읽히고, module 객체를 통째로 저장한 파일은 거부된다. `state_dict()`는 참조이므로 best checkpoint를 메모리에 둘 때는 복사본을 만든다.
- best checkpoint는 목표 metric을 validation set에서 재어 고른다. 4.9장 설정 B에서 dev loss로 고르면 test loss가 0.521로 가장 낮았고, dev accuracy로 고르면 test accuracy가 0.807로 dev loss로 고른 epoch보다 높았다. 마지막 epoch(0.809)와의 차이는 seed 사이의 흔들림보다 작았고, 마지막 epoch의 test loss는 1.093으로 가장 높았다.
- early stopping은 개선이 patience번 연달아 없으면 멈추고 best checkpoint를 돌려준다. 학습 step 수를 고르는 hyperparameter 선택이자 regularization이다. patience 1은 흔들림 하나에 멈췄고, dev loss를 지켜보면 patience 3부터 200 epoch 전체의 최저점을 골랐다. `ReduceLROnPlateau`는 「patience보다 클 때」 동작해 patience가 하나 어긋난다.
- 여러 지표의 평균은 교환 비율을 정하고, 후보 사이에서 더 크게 움직이는 지표가 선택을 정한다. macro F1은 F1이 0인 class를 감출 수 있다. 지표 하나, 비중을 밝힌 합, 주 지표 + 제약 가운데 하나를 학습 전에 정한다.
- validation set으로 고른 점수는 부풀려진다. dev 500개로 accuracy가 가장 높은 epoch를 고르면 dev accuracy가 test accuracy보다 평균 0.014 높았다. test set은 고르기가 끝난 뒤 한 번 잰다.

## 확인 문제

1. Adam으로 학습하던 모델을 checkpoint에서 이어 학습하는데, model 상태, scheduler 상태, 진행 위치, RNG 상태는 모두 불러오고 optimizer만 새로 만들었다. 이어 간 학습은 끊지 않은 학습과 무엇이 다른가?
2. 이 장의 규칙(`mode="max"`, `min_delta` 0, patience 3)으로 dev accuracy를 지켜본다. epoch 1부터 dev accuracy가 0.80, 0.82, 0.81, 0.83, 0.83, 0.82, 0.84, 0.83, 0.82, 0.81이었다. 몇 epoch에서 멈추고 어느 epoch의 checkpoint를 돌려주나?
3. 두 checkpoint의 dev 점수가 accuracy 0.9·F1 0.3과 accuracy 0.6·F1 0.6이다. 두 값의 평균으로 고르면 무엇이 문제인가?
4. parameter가 25,000,000개인 모델을 float32와 Adam으로 학습한다. 이어 학습용 checkpoint 하나는 대략 몇 MB인가(MB는 $10^6$바이트)? 이런 checkpoint 3개와, model 상태만 담은 best checkpoint 하나를 남기면 모두 얼마인가?

<details>
<summary>답</summary>

1. 두 가지가 다르다. 첫째, Adam의 `exp_avg`·`exp_avg_sq`가 0에서 다시 시작한다. bias correction 때문에 이어 간 첫 step에서 parameter마다 gradient 크기와 상관없이 거의 learning rate만큼 움직인다([4.5장 §3.4](04-05-optimizers-learning-rate.md#34-bias-correction과-첫-step)). 둘째, learning rate가 optimizer의 `param_groups`에 들어 있으므로 새 optimizer는 처음 learning rate로 시작한다. scheduler 상태를 불러왔어도 줄여 둔 learning rate는 돌아오지 않는다. §1.2에서는 0.0005 대신 0.001로 학습했고, parameter가 최대 0.041~0.057 달라졌다. learning rate만 맞춰 주어도 moment 때문에 0.018~0.023 달랐다.
2. epoch 1, 2, 4, 7이 개선이다. epoch 5의 0.83은 최고 0.83과 같아 개선이 아니다. epoch 7의 0.84 뒤로 epoch 8, 9, 10에서 횟수가 1, 2, 3이 되어 epoch 10에서 멈추고 epoch 7의 checkpoint를 돌려준다. 그 전에는 epoch 5와 6에서 횟수가 2까지만 갔다가 epoch 7에서 0으로 돌아갔다.
3. 둘 다 평균이 0.6이라 구별되지 않는다. 앞의 것은 F1이 낮아 해당 class를 거의 찾지 못하고, 뒤의 것은 accuracy가 낮다. 같은 비중의 평균은 accuracy 0.01과 F1 0.01을 맞바꿀 수 있다고 정한 것이고, 후보 사이에서 더 크게 움직이는 지표가 선택을 정한다. 무엇이 중요한지에 따라 지표 하나로 고르거나, 비중을 밝히거나, 「F1 0.5 이상」 같은 제약을 걸고 그 안에서 accuracy로 고른다.
4. weight는 $25{,}000{,}000 \times 4 = 10^8$바이트, 곧 100 MB다. Adam의 두 moment가 그 두 배인 200 MB이므로 이어 학습용 checkpoint는 약 300 MB다. 3개면 900 MB, model 상태만 담은 best checkpoint 100 MB를 더하면 약 1,000 MB(1 GB)다. 실제 파일에는 구조 정보가 조금 더 붙는다.

</details>

## 더 읽을거리

- [@Goodfellow2016] 7장 §7.8. early stopping의 알고리즘 7.1~7.3, 학습 step 수를 hyperparameter로 보는 관점, quadratic 근사에서 L2 regularization과 같아지는 유도. 11장 §11.1은 performance metric을 먼저 정하는 까닭과 coverage 같은 제약의 예를 든다
- [@PyTorch2026j] 튜토리얼 「Saving and Loading Models」와 Serialization semantics 노트. `state_dict`, general checkpoint, `weights_only`의 동작과 한계
- [@HuggingFace2026h] `TrainingArguments`의 저장·best model·재개 인자. 이 장의 저장 정책을 설정으로 옮긴 예다
- [@HuggingFace2026j] `EarlyStoppingCallback`. patience를 평가 호출 횟수로 세는 구현
