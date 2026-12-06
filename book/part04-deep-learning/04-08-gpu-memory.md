# 4.8 GPU 메모리와 학습 자원

> **수준** L3 · **선수** [2.5 PyTorch로 계산하기: tensor·autograd·GPU](../part02-math-and-tools/02-05-pytorch-basics.md), [4.1 batch·step·epoch: training loop의 단위](04-01-batch-step-epoch.md), [4.3 backpropagation](04-03-backpropagation.md), [4.4 loss function](04-04-loss-functions.md), [4.5 optimizer와 learning rate](04-05-optimizers-learning-rate.md), [4.6 regularization과 normalization](04-06-regularization-normalization.md) · **이 장의 질문** 메모리 부족(OOM)은 왜 생기나? 혼합 정밀도·gradient accumulation·activation checkpointing은 무엇을 아끼나?

## 한눈에

- 학습 한 step의 메모리는 weight(가중치)·gradient(기울기)·optimizer(옵티마이저) 상태·activation 네 항목과 연산 중의 임시 값이다. 앞의 셋은 parameter(파라미터) 수로 정해지고, activation은 batch(배치) 크기에 비례한다. float32 weight를 Adam으로 학습하면 parameter 하나에 4 + 4 + 8 = 16바이트가 든다.
- 784-128-10 multilayer perceptron(MLP, 다층 퍼셉트론)을 CPU에서 재면 weight·gradient가 407,080바이트씩, Adam의 두 moment가 814,160바이트로 손 계산과 같다. backward를 위해 저장한 tensor(텐서)는 batch 64에서 236,548바이트였고, batch 16·64·256에서 예제 하나당 3,696바이트 남짓으로 batch에 비례했다. CPU에서 센 이 합은 step 중 최고점의 하한이다.
- out of memory(OOM, 메모리 부족)는 step 중 어느 순간의 사용량이 메모리 크기를 넘을 때 난다. 모델이 들어가도 batch나 sequence 길이 때문에 activation이 넘칠 수 있다. 줄이는 방법마다 줄이는 항목과 치르는 대가가 다르다.
- mixed precision(혼합 정밀도)은 계산과 activation을 16비트로 하고 update는 32비트 weight에 한다. activation은 거의 절반이 되지만 32비트 weight에 16비트 사본이 더해져 weight 메모리는 오히려 는다. float16은 작은 gradient가 0이 될 수 있어 보통 loss(손실)에 큰 수를 곱하는 loss scaling(손실 스케일링)을 함께 쓴다.
- gradient accumulation(기울기 누적)은 작은 micro-batch(마이크로배치)의 gradient를 모아 step 한 번을 하고, activation checkpointing은 activation을 일부만 저장하고 backward에서 다시 계산한다. 앞의 것은 micro-batch마다 평균에 든 원소 수가 같고 batch 통계를 쓰는 layer(층)가 없을 때만 큰 batch와 같은 gradient를 내고, 뒤의 것은 시간을 대가로 낸다.

## 1. 무엇이 메모리를 차지하나

[2.6장 §1.1](../part02-math-and-tools/02-06-dev-environment.md#11-메모리-학습에-필요한-것이-다-들어가나)에서 학습 중 graphics processing unit(GPU, 그래픽 처리 장치)의 GPU memory(GPU 메모리)에 올라가는 것을 네 가지로 나누었다. 이 장은 그 네 항목을 손으로 세고, CPU에서 바이트로 재고, 메모리가 모자랄 때 어느 항목을 줄일 수 있는지 본다.

| 항목 | 무엇인가 | 크기를 정하는 것 |
|---|---|---|
| weight | 학습하는 parameter 값 | parameter 수 × dtype(데이터 타입)의 바이트 |
| gradient | `backward()`가 parameter마다 채우는 `.grad` | 학습하는 parameter 수 × dtype의 바이트 |
| optimizer 상태 | Adam의 두 moment처럼 optimizer가 parameter마다 들고 다니는 값([4.5장 §3.3](04-05-optimizers-learning-rate.md#33-adam-momentum과-rmsprop을-합친다)) | 학습하는 parameter 수와 optimizer 종류 |
| activation | forward pass(순전파)에서 layer(층)가 내놓은 값 가운데 backward 계산에 쓰려고 저장한 값([4.3장 §4.3](04-03-backpropagation.md#43-forward가-저장하고-backward가-쓴다)) | batch 크기, sequence 길이, 모델의 depth(깊이)와 폭 |

이 항목들은 한 step 안에서 생기고 풀리는 때가 다르다.

```mermaid
flowchart TD
  A["모델을 올린다<br/>weight"] --> B["forward<br/>layer마다 activation을 저장한다"]
  B --> C["loss"]
  C --> D["backward<br/>gradient가 생긴다<br/>끝나면 graph와 activation이 풀린다"]
  D --> E["optimizer.step()<br/>첫 step에 Adam 상태가 생긴다"]
  E --> F["zero_grad()<br/>gradient를 None으로 둔다"]
  F --> B
```

그림: step 한 번에서 메모리 항목이 생기고 풀리는 순서. weight와 optimizer 상태는 step 사이에도 남는다. activation은 forward에서 쌓이고 backward가 끝나면 풀린다. gradient는 backward에서 생기고 `zero_grad()`가 비운다.

activation은 forward가 끝날 때 가장 많이 쌓여 있다. 따로 지정하지 않으면 backward가 끝날 때 gradient 계산에 쓴 graph가 해제되고, `zero_grad()`도 gradient를 0이 아니라 None으로 둔다([2.5장 §4.4](../part02-math-and-tools/02-05-pytorch-basics.md#44-grad는-더해진다)). Adam 상태는 처음 `step()`을 부를 때, `.grad`가 None이 아닌 parameter에 대해서만 만들어진다 [@PyTorch2026f]. 그래서 첫 step의 `step()`에서 메모리가 한 번 더 는다.

gradient와 optimizer 상태는 학습하는 parameter만 가진다. 모델의 일부를 고정하려면 update하지 않을 parameter에 `.requires_grad_(False)`를 건다 [@PyTorch2026]. backward는 `requires_grad=True`인 leaf tensor에만 gradient를 쌓으므로 [@PyTorch2026], 고정한 parameter의 `.grad`는 채워지지 않는다. `.grad`가 없으니 Adam 상태도 생기지 않는다. §3.1에서 이것을 바이트로 확인한다. 고정했다고 그 layer의 계산이 늘 graph에서 빠지는 것은 아니다. forward의 연산은 입력 가운데 하나라도 grad를 요구하면 backward graph에 기록된다 [@PyTorch2026]. 그래서 앞 layer가 학습하는 중간 layer를 고정하면 그 layer의 계산은 graph에 남아 앞 layer로 gradient를 넘긴다. §3.1처럼 첫 layer를 고정하면 입력 `X`도 grad를 요구하지 않으므로 그 계산은 graph에 기록되지 않는다. 원래 weight를 고정하고 작은 weight만 학습하는 9.4장의 low-rank adaptation(LoRA)이 메모리를 아끼는 까닭의 하나는 고정한 parameter가 gradient와 optimizer 상태를 갖지 않는다는 것이다.

> **핵심** weight·gradient·optimizer 상태는 학습하는 parameter 수로 정해지고 step 내내 남는다. activation은 batch 크기에 비례하고 forward가 끝날 때 가장 많다.

## 2. 손으로 세기

### 2.1 784-128-10 MLP를 float32와 Adam으로

[4.2장 §2](04-02-neurons-mlp.md#2-layer-neuron을-나란히)의 784-128-10 MLP는 parameter가 101,770개다. float32는 원소 하나가 4바이트다([2.5장 §3.2](../part02-math-and-tools/02-05-pytorch-basics.md#32-dtype과-메모리)). gradient는 parameter와 shape가 같고, PyTorch의 Adam은 두 moment `exp_avg`와 `exp_avg_sq`([4.5장 §3.3](04-05-optimizers-learning-rate.md#33-adam-momentum과-rmsprop을-합친다)의 $\mathbf{s}$·$\mathbf{r}$)를 그 parameter와 같은 shape로 만든다 [@PyTorch2026f]. 모두 float32로 두면 parameter 하나에 4 + 4 + 8 = 16바이트다.

| 항목 | parameter당 바이트 | 101,770개 |
|---|---|---|
| weight | 4 | 407,080 |
| gradient | 4 | 407,080 |
| Adam의 두 moment | 8 | 814,160 |
| 합 | 16 | 1,628,320 |

activation은 parameter 수로 셀 수 없다. 무엇이 저장되는지는 backward 식에서 나온다. batch 크기 $B = 64$로 따라가 본다.

- 첫 layer의 weight gradient는 입력 `X`가 있어야 계산된다([4.3장 §3](04-03-backpropagation.md#3-layer-하나의-backward)). `(64, 784)`라 200,704바이트다.
- rectified linear unit(ReLU)의 derivative(도함수)는 출력 `H`만 보아도 안다. `H`가 양수인 자리에서 1이고 나머지에서 0이다. 둘째 layer의 weight gradient도 `H`를 쓰므로, `H` 하나로 두 곳을 채운다. `(64, 128)`이라 32,768바이트다. [4.3장 §4.3](04-03-backpropagation.md#43-forward가-저장하고-backward가-쓴다)의 그림은 pre-activation `Z`를 저장했지만, 실행해 보면 PyTorch의 ReLU는 `Z` 대신 출력 `H`를 저장하고 `Z`는 저장하지 않는다.
- cross-entropy(교차 엔트로피)의 backward는 softmax(소프트맥스) 확률로 logit(로짓)의 gradient를 낸다([4.3장 §5.1](04-03-backpropagation.md#51-softmax와-cross-entropy의-backward)). 이를 위해 PyTorch가 저장하는 값은 log softmax의 출력, 곧 softmax 확률의 log다. `(64, 10)` 값 하나가 2,560바이트다.
- 정답 class(클래스) 번호 64개가 int64로 512바이트다.

합은 236,544바이트, 예제 하나당 3,696바이트다. §3.2에서 이 손 계산이 맞는지 잰다. 이 크기의 모델에서는 activation이 weight보다 작다. batch를 키우면 activation만 비례해 커진다.

### 2.2 SmolLM2-135M

[2.6장 §4.4](../part02-math-and-tools/02-06-dev-environment.md#44-safetensors-코드를-실행하지-않는-weight-파일)에서 센 SmolLM2-135M의 parameter는 134,515,008개다. 같은 셈을 해 본다. GB는 $10^9$바이트다.

| 셈 | parameter당 바이트 | 합 |
|---|---|---|
| float32 weight, Adam | 4 + 4 + 8 = 16 | 2,152,240,128바이트(2.15 GB) |
| mixed precision, Adam(Transformers 문서의 셈) | 6 + 4 + 8 = 18 | 2,421,270,144바이트(2.42 GB) |
| bfloat16 weight만(학습하지 않을 때) | 2 | 269,030,016바이트(0.27 GB) |

어느 줄에도 activation은 들지 않았다. 학습에는 weight만 올릴 때의 8~9배가 든 셈이고, 여기에 batch 크기와 sequence 길이에 따라 activation이 더해진다.

둘째 줄이 첫째 줄보다 크다는 데 주의한다. 이 장은 출처를 옮길 때 출처의 표기를 따른다. fp16·FP16은 float16, fp32·FP32는 float32, bf16은 bfloat16이다. [2.6장 §1.1](../part02-math-and-tools/02-06-dev-environment.md#11-메모리-학습에-필요한-것이-다-들어가나)에서 본 Transformers 문서의 셈에서 mixed precision은 forward·backward에 쓸 fp16 사본(2바이트)과 update에 쓸 fp32 사본(4바이트)을 함께 두어 weight에만 parameter당 6바이트를 쓴다 [@HuggingFace2026e]. 그래서 weight·gradient·optimizer 상태만 보면 mixed precision이 메모리를 줄이지 않는다. mixed precision이 줄이는 것은 activation이다(§5).

> **표준과 관례** parameter당 바이트는 문서마다 다르게 센다. Transformers 문서는 gradient를 fp32(4바이트)로, Adam의 두 moment를 fp32(8바이트)로 세어 위 표의 18바이트를 낸다 [@HuggingFace2026e]. ZeRO 논문은 parameter 수를 $\Psi$라 할 때 fp16 parameter $2\Psi$, fp16 gradient $2\Psi$바이트에 optimizer 상태로 fp32 parameter 사본과 Adam의 두 moment(논문은 momentum(모멘텀)과 variance(분산)라 부른다)를 $4\Psi$씩 세어, 합을 $16\Psi$바이트로 적는다 [@Rajbhandari2019]. 2바이트 차이는 gradient를 어느 dtype으로 두느냐에서 온다. 어느 쪽이 맞다고 할 문제가 아니라 셈의 전제가 다르다. 계산을 볼 때는 parameter당 바이트와 함께 각 항목의 dtype을 확인한다. 같은 논문은 parameter 15억 개인 GPT-2가 이 셈으로 적어도 24GB를 쓰고, fp16 parameter만 담으면 3GB라고 적는다 [@Rajbhandari2019].

## 3. 코드로 재기

### 3.1 weight·gradient·Adam 상태

tensor 하나의 바이트는 원소 수 `numel()`과 원소 하나의 바이트 `element_size()`의 곱이다 [@PyTorch2026i]. 784-128-10 MLP로 한 step을 돌려 세 항목을 잰다. 둘째 반복에서는 첫 layer를 고정한다.

```python
import torch
import torch.nn.functional as F
from torch import nn

def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)

for freeze in [False, True]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    model[0].requires_grad_(not freeze)                 # True면 첫 layer를 고정한다
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    X, y = torch.randn(64, 784), torch.randint(0, 10, (64,))
    F.cross_entropy(model(X), y).backward()
    opt.step()                                          # Adam 상태는 첫 step에서 생긴다
    ps = list(model.parameters())
    grads = [p.grad for p in ps if p.grad is not None]
    moments = [s[k] for s in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]
    steps = [s["step"] for s in opt.state.values()]
    print(sum(p.numel() for p in ps), nbytes(ps), nbytes(grads), nbytes(moments), nbytes(steps))
```

```text
101770 407080 407080 814160 16
101770 407080 5160 10320 8
```

첫 줄의 weight·gradient·moment는 §2.1의 손 계산과 같다. 마지막 16은 Adam이 parameter tensor마다 따로 두는 `step` 값이다. PyTorch 2.11의 Adam은 `capturable`과 `fused`를 켜지 않으면 `step`을 CPU에 두는 0차원 tensor로 만들고 [@PyTorch2026f], 그 dtype은 기본 dtype이 float32이면 float32다 [@PyTorch2026i]. parameter tensor 넷에 4바이트씩이다. parameter 수가 커져도 이 몫은 tensor 수에만 비례한다.

둘째 줄은 첫 layer를 고정했을 때다. weight는 그대로 407,080바이트이지만, gradient는 둘째 layer의 1,290개분인 5,160바이트만 있고 moment도 그 두 배인 10,320바이트다. 고정한 parameter도 메모리에는 올라가 있어야 하지만, gradient와 optimizer 상태는 갖지 않는다.

### 3.2 저장한 activation

activation은 parameter처럼 목록으로 꺼낼 수 없다. PyTorch는 forward 중 backward에 쓸 값을 저장할 때 끼어드는 hook을 제공한다. `torch.autograd.graph.saved_tensors_hooks`로 pack hook과 unpack hook 한 쌍을 등록하면, 그 컨텍스트 안에서 만들어지는 모든 saved tensor에 적용된다 [@PyTorch2026]. pack hook은 saved tensor마다 한 번만 불린다 [@PyTorch2026]. 이것으로 저장되는 tensor를 모은다.

두 가지를 함께 처리한다. 저장된 tensor는 원래 tensor와 다른 객체여도 같은 storage를 쓸 수 있으므로 [@PyTorch2026], storage 하나는 한 번만 센다. 또 fully connected layer(완전 연결 층)는 backward에서 쓰려고 weight도 저장하는데, weight는 §3.1에서 이미 셌으므로 parameter의 storage는 뺀다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}

def saved_bytes(X, y):
    saved = []                                          # forward가 backward용으로 저장하는 tensor
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        loss = F.cross_entropy(model(X), y)
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in saved}
    return sum(n for ptr, n in storages.items() if ptr not in param_ptrs)

for B in [16, 64, 256]:
    n = saved_bytes(torch.randn(B, 784), torch.randint(0, 10, (B,)))
    print(B, n, n / B)
```

```text
16 59140 3696.25
64 236548 3696.0625
256 946180 3696.015625
```

$B = 64$의 236,548바이트는 §2.1의 손 계산 236,544바이트보다 4바이트 많다. batch 크기와 상관없는 4바이트짜리 값 하나가 함께 저장되기 때문이고, 그래서 $B$로 나눈 값이 3,696에서 조금씩 벗어난다. 이것을 빼면 저장량은 batch 크기에 정확히 비례한다. Goodfellow 등도 batch의 예제를 모두 병렬로 처리하면 메모리 양이 batch 크기에 비례하고, 많은 하드웨어에서 이것이 batch 크기를 제한한다고 쓴다 [@Goodfellow2016].

같은 측정을 더 깊은 모델로 하는 스크립트가 [`book/code/part04/04-08-gpu-memory/`](../code/part04/04-08-gpu-memory/README.md)에 있다. hidden block 8개(각 `Linear(512, 512)`와 ReLU)에 output layer(출력층)를 붙인 MLP는 parameter가 2,106,378개이고, float32 weight는 8,425,512바이트다. 저장한 activation은 batch 16·64·256·1024에서 295,684·1,182,724·4,730,884·18,923,524바이트로, 예제 하나당 18,480바이트였다. 이 모델에서도 저장한 activation은 batch 크기에 비례했다.

> **주의** CPU에서 센 바이트의 합은 step 중 최고점의 하한이다. 연산 중에 잠깐 생겼다 사라지는 임시 값, 메모리 allocator가 잡아 두는 몫, §7의 재계산 중에 다시 생기는 값이 빠져 있다. 측정 방법은 문서가 정한 절차가 아니라 이 장이 hook으로 짠 것이다.

## 4. OOM은 왜 생기나

### 4.1 최고점이 메모리 크기를 넘을 때

메모리는 step 내내 같은 양이 아니다. 어느 순간의 사용량은 그때 살아 있는 weight, gradient, optimizer 상태, 저장한 activation, 연산 중의 임시 값을 더한 것이다. 이 합이 가장 큰 순간에 메모리 크기를 넘으면 할당이 실패한다. CUDA device(장치)의 메모리가 모자라면 PyTorch는 `torch.cuda.OutOfMemoryError` 예외를 낸다 [@PyTorch2026i].

[2.6장 §1.1](../part02-math-and-tools/02-06-dev-environment.md#11-메모리-학습에-필요한-것이-다-들어가나)에서 본 대로 activation은 batch 크기와 sequence 길이에 따라 커지므로, 모델 자체는 들어가도 OOM이 날 수 있다 [@HuggingFace2026e]. softmax나 matrix multiplication(행렬 곱) 같은 연산이 만드는 임시 tensor는 연산이 끝나면 풀리지만, 한 연산의 최고점이 아주 크면 순간적인 spike로 메모리가 바닥날 수 있다 [@HuggingFace2026e].

큰 모델에서는 activation이 weight·gradient·optimizer 상태를 넘기도 한다. ZeRO 논문은 parameter 15억 개인 GPT-2를 sequence 길이 1K, batch 32로 학습하면 activation에 약 60GB가 든다고 어림한다 [@Rajbhandari2019]. §2.2의 상자에서 본 대로 같은 모델의 weight·gradient·optimizer 상태는 그 논문의 셈으로 24GB다. 같은 논문은 weight·gradient·optimizer 상태를 model states라 하고, activation·연산 중에 잠깐 쓰는 임시 메모리 영역·memory fragmentation(메모리 단편화)으로 조각난 메모리를 묶어 residual states라 부른다 [@Rajbhandari2019]. 임시 메모리 영역의 예로, gradient norm(노름)을 계산하려고 모든 gradient를 fp32 메모리 영역 하나에 이어 붙이면, 15억 개 모델에서 그 영역만 6GB다 [@Rajbhandari2019].

fragmentation도 OOM을 낸다. 메모리 요청은 연속된 빈 공간이 모자라면 전체 여유가 더 커도 실패한다 [@Rajbhandari2019]. 아주 큰 모델을 학습한 극단적인 경우에는 메모리가 30% 넘게 남아 있는데도 OOM이 났다 [@Rajbhandari2019].

### 4.2 CUDA에서 재는 함수

이 장의 코드는 CUDA 없이 돈다. NVIDIA GPU에서 메모리를 볼 때 쓰는 함수는 표로만 정리한다.

| 함수 | 무엇을 내나 |
|---|---|
| `torch.cuda.memory.memory_allocated` | 지금 tensor가 차지한 GPU memory(바이트). nvidia-smi가 보이는 양보다 보통 작다 [@PyTorch2026i] |
| `torch.cuda.memory.memory_reserved` | caching allocator가 관리하는 지금의 GPU memory(바이트) [@PyTorch2026i] |
| `torch.cuda.memory.max_memory_allocated` | tensor가 차지한 메모리의 최고점. `reset_peak_memory_stats()`로 시작점을 다시 잡으면 iteration마다 잴 수 있다 [@PyTorch2026i] |
| `torch.cuda.memory.memory_summary` | allocator 통계를 사람이 읽을 수 있게 출력한다 [@PyTorch2026i] |

allocated와 reserved가 다른 까닭은 caching allocator에 있다. PyTorch는 할당을 빠르게 하려고 caching memory allocator를 쓰고, 그래서 device 동기화 없이 메모리를 빨리 해제할 수 있다 [@PyTorch2026]. 다만 allocator가 잡아 두었지만 쓰지 않는 메모리도 nvidia-smi에는 쓰는 것으로 보인다 [@PyTorch2026]. `memory_allocated()`·`max_memory_allocated()`는 tensor가 차지한 메모리를, `memory_reserved()`·`max_memory_reserved()`는 caching allocator가 관리하는 전체를 본다 [@PyTorch2026]. `empty_cache()`는 캐시된 미사용 메모리를 다른 GPU 프로그램이 쓰게 풀어 줄 뿐, tensor가 차지한 메모리는 풀지 않으므로 PyTorch가 쓸 수 있는 GPU memory를 늘리지 않는다 [@PyTorch2026]. fragmentation 때문에 OOM이 나면서 allocator 통계에 쓰이지 않는 쪼개진 block(inactive split block)이 많이 보이는 작업에는, allocator가 큰 block을 쪼개지 못하게 하는 `max_split_size_mb` 설정을 마지막 수단으로 쓴다 [@PyTorch2026].

> **주의** CUDA가 없는 기계에서도 이 함수들은 오류를 내지 않을 수 있다. 이 장의 Mac(PyTorch 2.11.0)에서 `torch.cuda.is_available()`은 False였고, `memory_allocated()`·`memory_reserved()`·`max_memory_allocated()`는 모두 0을 냈다. 0이 메모리를 쓰지 않았다는 뜻은 아니다.

### 4.3 MPS에서

Mac의 GPU인 MPS([2.5장 §5.3](../part02-math-and-tools/02-05-pytorch-basics.md#53-mps와-float64))에는 `torch.mps.current_allocated_memory()`가 있다. 지금 tensor가 차지한 GPU memory를 바이트로 내고, MPSAllocator memory pool에 캐시된 할당은 넣지 않는다 [@PyTorch2026i]. `torch.mps.driver_allocated_memory()`는 Metal driver가 그 프로세스에 할당한 GPU memory 전체로, 캐시된 할당과 MPS 프레임워크의 할당까지 포함한다 [@PyTorch2026i]. `torch.mps.recommended_max_memory()`는 Metal이 권하는 GPU memory 최대 working set 크기를 낸다 [@PyTorch2026i].

예제 폴더의 `mps_memory.py`는 MPS가 있을 때만 §3.2의 깊은 MLP(batch 256)를 MPS로 옮겨 Adam으로 2 step 돌며 단계마다 `current_allocated_memory()`를 읽는다. Apple M5 Pro, PyTorch 2.11.0에서 모델과 데이터를 옮긴 뒤 8,952,064바이트였다. weight 8,425,512바이트에 입력과 정답을 더한 8,951,848바이트와 거의 같다. 첫 step의 Adam `step()` 뒤에는 39,470,080바이트로 올랐고, `zero_grad()` 뒤에는 27,370,496바이트였다. 둘째 step은 forward 뒤 32,623,872바이트, backward 뒤 39,472,128바이트였고, `zero_grad()` 뒤 다시 27,370,496바이트로 돌아왔다. step 사이의 값이 처음 읽은 값보다 크게 는 것은 Adam 상태가 첫 `step()`에서 생긴다는 §1의 순서와 맞는다. 다만 weight 8,425,512, Adam의 두 moment 16,851,024, 입력과 정답 526,336바이트를 더하면 25,802,872바이트로, 읽은 값이 1,567,624바이트 더 크다. 이 차이가 무엇인지는 이 장에서 가리지 않았다. 이 값은 그 순간의 읽기일 뿐 step 중 최고점이 아니고, 기계와 macOS·PyTorch 버전에 따라 다르다. MPS가 없으면 스크립트는 그렇다고 출력하고 끝난다.

### 4.4 무엇을 줄일 수 있나

메모리가 모자랄 때의 선택지를 항목별로 모은다. 순서가 정해진 절차가 아니라, 어느 항목이 넘쳤는지 보고 고르는 목록이다.

| 방법 | 줄이는 것 | 대가 | 자세히 |
|---|---|---|---|
| batch 크기 줄이기 | activation(batch에 비례) | step 하나의 gradient가 더 흔들리고([4.5장 §1.2](04-05-optimizers-learning-rate.md#12-batch-gradient는-전체-gradient의-어림이다)), learning rate(학습률)를 다시 정해야 할 수 있다([4.5장 §6.3](04-05-optimizers-learning-rate.md#63-batch-크기와-learning-rate)) | §3.2 |
| gradient accumulation | activation(micro-batch 크기만큼만 저장) | 시간. throughput(처리량)은 늘지 않는다. batch 통계를 쓰는 layer는 결과가 달라진다 | §6 |
| mixed precision | activation(거의 절반) | weight 사본이 늘고, float16이면 보통 loss scaling을 함께 쓴다 | §5 |
| activation checkpointing | activation(구간 입력만 저장) | backward에서 forward를 다시 계산하는 시간 | §7 |
| 학습할 parameter 줄이기 | 고정한 parameter의 gradient와 optimizer 상태 | 바꿀 수 있는 weight가 준다 | §3.1, 9.4장 |
| optimizer 상태 줄이기, offload, 여러 GPU에 나누기 | optimizer 상태, GPU에 둘 activation, 한 GPU의 몫 | offload는 복사 시간. 나머지의 대가는 뒤 장에서 본다 | §8 |

Transformers 문서는 gradient accumulation을 큰 batch가 메모리에 들어가지 않을 때만 쓰라고 하고, 실제 큰 batch로 학습하는 것보다 throughput을 늘리지 않는다고 쓴다 [@HuggingFace2026i]. 같은 문서는 activation checkpointing을 gradient accumulation과 함께 쓰면 메모리를 더 줄인다고 쓴다 [@HuggingFace2026i].

> **핵심** OOM은 step 중 최고점이 메모리 크기를 넘을 때 난다. 먼저 어느 항목이 큰지 세어 보고, 그 항목을 줄이는 방법을 그 대가와 함께 고른다.

## 5. mixed precision

### 5.1 16비트로 계산하고 32비트로 고친다

이 장이 쓰는 16비트 부동소수점 dtype은 float16과 bfloat16이다. float16은 IEEE 754의 16비트 형식으로 부호·지수·가수 비트가 1-5-10이고, bfloat16은 1-8-7이다 [@PyTorch2026]. [2.5장 §3.2](../part02-math-and-tools/02-05-pytorch-basics.md#32-dtype과-메모리)에서 float16의 가장 큰 수는 65504이고 bfloat16은 float32와 거의 같다는 것을 보았다. 둘 다 16비트이지만 bfloat16은 지수 범위가 float32와 같아 거의 overflow(오버플로)하지 않는다 [@HuggingFace2026e].

mixed precision은 계산이 많은 forward·backward를 fp16이나 bf16으로 하고, optimizer update에 쓸 weight의 fp32 사본을 따로 둔다 [@HuggingFace2026e]. Micikevicius 등은 weight·activation·gradient를 FP16으로 저장하고, weight의 FP32 master copy(이하 master weight)를 두어 optimizer step에서 weight gradient로 update한다 [@Micikevicius2018]. iteration마다 master weight의 FP16 사본으로 forward와 backward를 한다 [@Micikevicius2018].

fp32 사본이 필요한 까닭은 update가 작기 때문이다. FP16에서는 크기가 $2^{-24}$보다 훨씬 작은 값이 0이 된다 [@Micikevicius2018]. 그래서 gradient에 learning rate를 곱한 작은 update가 FP16에서 0이 될 수 있다 [@Micikevicius2018]. update가 FP16으로 표현되더라도, weight가 update보다 2048배 이상 크면 덧셈에서 자릿수를 맞추느라 update가 사라질 수 있다 [@Micikevicius2018]. 2048은 $2^{11}$로, 가수 10비트에 앞자리 1을 더한 자릿수다. update를 FP32로 계산하면 이 문제를 피한다 [@Micikevicius2018]. 저자들의 Mandarin 음성 모델에서는 FP16 forward·backward 뒤 master weight를 update하면 FP32 학습과 결과가 맞았지만, FP16 weight를 update하면 상대 accuracy(정확도)가 80% 떨어졌다 [@Micikevicius2018].

메모리로는 득실이 섞인다. weight 사본을 하나 더 두면 FP32 학습보다 weight 메모리가 50% 는다 [@Micikevicius2018]. 4바이트이던 weight가 2 + 4 = 6바이트가 되는 셈이다. 그러나 저자들은 학습 메모리를 큰 batch와 backward용으로 저장하는 layer별 activation이 지배하고, activation도 FP16으로 저장하므로 전체 메모리가 대략 절반이 된다고 쓴다 [@Micikevicius2018]. 일부 network는 FP16 dot product(내적)의 부분곱을 FP32로 누적해야 기준 accuracy에 맞았고, batch normalization(배치 정규화) 통계나 softmax처럼 vector(벡터) 원소를 모두 더하는 큰 reduction은 FP32로 해야 한다 [@Micikevicius2018].

### 5.2 torch.autocast

PyTorch의 `torch.amp`는 어떤 연산은 float32로, 어떤 연산은 float16이나 bfloat16으로 한다 [@PyTorch2026b]. linear layer와 convolution(합성곱, [5.1장 §2](../part05-architectures/05-01-cnn.md#2-convolution-작은-창의-dot-product))은 float16·bfloat16에서 훨씬 빠르고, reduction 같은 연산은 float32의 범위가 필요한 경우가 많아서 연산마다 맞는 dtype을 고른다 [@PyTorch2026b]. `torch.autocast` 영역 안의 연산은 autocast가 연산마다 고른 dtype으로 돌고, autocast를 쓸 때는 모델이나 입력에 `half()`·`bfloat16()`을 부르지 않는다 [@PyTorch2026b]. autocast는 loss 계산을 포함한 forward만 감싸고, backward는 autocast 밖에서 부른다 [@PyTorch2026b]. backward 연산은 대응하는 forward 연산에 autocast가 쓴 type으로 돈다 [@PyTorch2026b].

`device_type`은 꼭 넘겨야 하는 인자이고, `dtype`을 주지 않으면 CUDA는 float16, CPU는 bfloat16을 쓴다 [@PyTorch2026b]. CPU에서 bfloat16으로 autocast될 수 있는 연산에는 `linear`·`matmul`·`mm` 등이 있고 [@PyTorch2026b], float32로 autocast되는 연산에는 `cross_entropy_loss`·`mse_loss` 같은 loss가 있다 [@PyTorch2026b]. 아래 코드는 `device_type`을 변수로 두어, NVIDIA GPU에서는 그 값과 모델·데이터의 device만 바꾸면 된다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
X, y = torch.randn(64, 784), torch.randint(0, 10, (64,))
param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
device_type = "cpu"                                     # NVIDIA GPU면 "cuda"
for enabled in [False, True]:
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=enabled):
            Z = model(X)                                # linear는 bfloat16으로
            loss = F.cross_entropy(Z, y)                # cross-entropy는 float32로
    loss.backward()                                     # backward는 autocast 밖에서 부른다
    w = model[2].weight
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in saved}
    print(Z.dtype, loss.dtype, w.dtype, w.grad.dtype)
    print(sum(n for ptr, n in storages.items() if ptr not in param_ptrs))
```

```text
torch.float32 torch.float32 torch.float32 torch.float32
236548
torch.bfloat16 torch.float32 torch.float32 torch.float32
122372
```

autocast를 켜면 linear layer가 낸 logit `Z`는 bfloat16이고 loss는 float32다. weight와 그 gradient는 여전히 float32다. `torch.autocast`는 parameter를 float32로 둔 채 연산마다 16비트로 바꿔 계산하므로, update는 float32 weight에 한다. §5.1의 fp32 master copy를 따로 만들 필요가 없는 셈이다.

저장한 바이트는 236,548에서 122,372로 줄었다. 입력과 ReLU 출력이 2바이트로 저장되었기 때문이다. 다만 122,372바이트에는 parameter가 아닌 새 tensor가 하나 들어 있다. 둘째 layer weight `(10, 128)`의 bfloat16 사본(2,560바이트)이다. float32에서는 parameter 자체를 저장해서 뺐지만, autocast에서는 바꾼 사본을 저장한다. 첫 layer는 입력의 gradient가 필요 없어 weight를 저장하지 않았다.

이 사본이 클 때도 있다. 예제 폴더의 스크립트로 §3.2의 깊은 MLP(batch 256)를 재면 다음과 같다.

| 조건 | 저장 activation | 저장 weight 사본 | 합 |
|---|---|---|---|
| float32 | 4,730,884 | 0 | 4,730,884 |
| bfloat16 autocast | 2,371,588 | 3,680,256 | 6,051,844 |

activation은 거의 절반이 되었지만, 저장한 weight 사본 3,680,256바이트를 더하면 오히려 28% 늘었다. 사본은 batch 크기와 상관없고 activation은 batch에 비례하므로, 이 모델에서는 예제 하나당 9,216바이트씩 줄어 batch가 약 400을 넘어야 줄어든 몫이 사본보다 커진다. Micikevicius 등의 「전체 메모리가 대략 절반」도 activation이 지배하는 큰 batch의 이야기다. 같은 깊은 MLP에서 autocast로 구한 parameter gradient는 float32 학습의 gradient와 원소마다 비교해 최대 $4.2 \times 10^{-4}$만큼 달랐다. float32 gradient 원소의 가장 큰 크기가 0.0633이므로 그 0.66%쯤이다.

### 5.3 loss scaling과 GradScaler

float16에는 다른 문제가 하나 더 있다. FP16의 normal number(정규화 수)는 앞자리 1과 가수 10비트를 다 쓰는 값이고, 지수 범위가 $[-14, 15]$다 [@Micikevicius2018]. Micikevicius 등에 따르면 실제 gradient 값은 크기가 작은 쪽(음의 지수)에 몰려 있다 [@Micikevicius2018]. 가장 작은 normal 수보다 작은 subnormal number(비정규화 수)도 있다 [@PyTorch2026]. 실행해 보면 float16의 가장 작은 normal 수는 $2^{-14}$이고, subnormal 수는 크기가 작을수록 유효 자릿수가 줄어 가장 작은 양수가 $2^{-24}$이며, 그 절반 이하는 0이 된다. 저자들의 Mandarin 음성 모델에서는 weight gradient 값의 약 5%가 지수 −24 미만이었다 [@Micikevicius2018]. forward 입력이 float16이면 그 연산의 backward도 float16 gradient를 내고, 크기가 작은 gradient는 float16으로 표현되지 않아 0이 된다(underflow, 언더플로) [@PyTorch2026b]. 그러면 해당 parameter의 update가 사라진다 [@PyTorch2026b].

loss scaling은 gradient를 float16이 담을 수 있는 범위로 옮긴다. backward 전에 loss를 scale하면 chain rule(연쇄 법칙) 때문에 모든 gradient가 같은 배수로 커지고, backward에 연산이 더 들지 않는다 [@Micikevicius2018]. weight gradient는 update 전에 unscale해야 FP32 학습과 같은 크기의 update가 된다 [@Micikevicius2018]. backward 직후, gradient clipping(기울기 클리핑) 같은 다른 gradient 계산보다 먼저 unscale하면 clipping threshold(임곗값)나 weight decay(가중치 감쇠) 같은 hyperparameter(하이퍼파라미터)를 바꿀 필요가 없다 [@Micikevicius2018].

배수를 너무 크게 잡으면 이번에는 overflow가 난다. gradient 통계가 있으면 배수와 가장 큰 gradient 절댓값의 곱이 FP16의 최댓값 65504 아래가 되도록 고를 수 있다 [@Micikevicius2018]. overflow는 weight gradient에 inf와 NaN을 만들어, update 뒤에는 weight를 되돌릴 수 없게 망친다 [@Micikevicius2018]. overflow는 unscale할 때 weight gradient를 보면 찾을 수 있고, 찾으면 그 update를 건너뛰는 방법이 있다 [@Micikevicius2018]. 저자들은 상수 배수 8부터 32K까지로 여러 network를 학습했고, 많은 network는 배수가 필요 없었다 [@Micikevicius2018].

PyTorch의 `GradScaler`는 이 배수를 iteration마다 동적으로 어림한다. underflow를 줄이려면 배수가 클수록 좋지만 너무 크면 float16 값이 inf나 NaN이 되므로, inf·NaN 없이 쓸 수 있는 가장 큰 배수를 찾아 간다 [@PyTorch2026i]. `scaler.step(optimizer)`는 먼저 optimizer가 맡은 parameter의 gradient를 unscale하고, inf나 NaN이 없으면 `optimizer.step()`을 부르고 있으면 건너뛴다 [@PyTorch2026i]. `scaler.update()`는 다음 iteration의 scale을 정한다 [@PyTorch2026i]. inf·NaN이 있었으면 scale에 `backoff_factor`를 곱하고, inf·NaN 없는 iteration이 `growth_interval`번 이어지면 `growth_factor`를 곱한다 [@PyTorch2026i]. 기본값은 `init_scale` $2^{16}$, `growth_factor` 2.0, `backoff_factor` 0.5, `growth_interval` 2000이다 [@PyTorch2026i]. 아래 코드는 건너뛰는 모습을 보려고 `init_scale`을 $2^{24}$로 크게 잡았다.

```python
import torch
import torch.nn.functional as F
from torch import nn

print(torch.tensor(1e-8).to(torch.float16).item(), torch.tensor(1e-8 * 2**16).to(torch.float16).item())
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 5))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
device_type = "cpu"                                     # NVIDIA GPU면 "cuda"
scaler = torch.amp.GradScaler(device_type, init_scale=2.0**24)
X, y = torch.randn(64, 20), torch.randint(0, 5, (64,))
for step in range(6):
    w0 = model[0].weight.detach().clone()
    with torch.autocast(device_type, dtype=torch.float16):
        loss = F.cross_entropy(model(X), y)
    opt.zero_grad()
    scaler.scale(loss).backward()                       # scale을 곱한 loss로 backward
    scaler.step(opt)                                    # unscale하고, inf·nan이 있으면 건너뛴다
    scaler.update()                                     # 다음 step의 scale을 정한다
    print(step, "건너뜀" if torch.equal(w0, model[0].weight) else "update", scaler.get_scale())
```

```text
0.0 0.0006551742553710938
0 건너뜀 8388608.0
1 건너뜀 4194304.0
2 건너뜀 2097152.0
3 건너뜀 1048576.0
4 update 1048576.0
5 update 1048576.0
```

첫 줄에서 $10^{-8}$은 float16에서 0이 되지만, $2^{16}$배 한 값은 0.000655로 담긴다. 이것이 loss scaling이 살리는 값이다. 다음 여섯 줄은 `GradScaler`의 동작이다. scale $2^{24}$에서는 backward 중에 inf가 생겨 step 0~3을 건너뛰었고, 건너뛸 때마다 scale이 절반이 되었다. scale이 $2^{20}$(1,048,576)이 되자 weight가 update되었다. PyTorch 2.11의 `GradScaler`는 device로 `'cuda'`와 `'cpu'`를 받고 [@PyTorch2026i], 이 블록은 CPU에서 float16 autocast와 함께 돌았다. 문서에 따르면 scale이 자리 잡는 처음 몇 iteration에는 inf·NaN이 자주 생겨 step을 건너뛰고, 그 뒤에는 드물게(수백~수천 iteration에 한 번) 건너뛴다 [@PyTorch2026i].

`scaler.scale(loss).backward()`가 만든 gradient는 모두 scale된 값이므로, gradient clipping처럼 `.grad`를 고치거나 볼 때는 먼저 `scaler.unscale_(optimizer)`를 부른다 [@PyTorch2026i]. [4.7장 §5](04-07-training-stability.md#5-gradient-clipping)의 `clip_grad_norm_`을 mixed precision과 함께 쓸 때 이 순서를 지킨다.

### 5.4 어느 dtype을 고르나

> **표준과 관례** float16의 automatic mixed precision 학습은 보통 `torch.autocast`와 `torch.amp.GradScaler`를 함께 쓰고, CPU에서 bfloat16으로 하는 automatic mixed precision은 `torch.autocast`만 쓴다 [@PyTorch2026b]. Transformers 문서는 Ampere 이후 GPU(A100, H100)에서는 bf16을, V100·T4 같은 이전 하드웨어에서는 fp16을 쓰라고 권한다 [@HuggingFace2026e]. 이것은 NVIDIA GPU 세대에 따른 문서의 권고다. PyTorch 문서는 AMP·fp16이 모든 모델에 되지는 않는다고 적는다. bf16으로 pre-training(사전학습)한 모델 대부분은 fp16의 범위(최대 65504)에서 동작하지 못하고, gradient가 underflow가 아니라 overflow한다 [@PyTorch2026b]. 모델이 bf16이나 fp16에서 수치적으로 안정적이면 mixed precision 없이 그 dtype으로 불러 바로 학습할 수 있고, 그러면 fp32 사본의 메모리가 들지 않는다 [@HuggingFace2026e]. float32 matrix multiplication을 빠르게 하는 TF32는 [2.6장 §1.2](../part02-math-and-tools/02-06-dev-environment.md#12-처리량-내가-쓸-dtype에서-얼마나-빠른가)에서 보았다.

속도 이득은 문서와 논문의 서술로만 적는다. 이 장의 CPU 측정은 GPU의 속도를 말해 주지 않기 때문이다. Micikevicius 등은 2018년 논문에서 그 무렵 GPU의 FP16 연산 throughput이 FP32보다 2~8배 높다고 썼다 [@Micikevicius2018]. 같은 논문에서 DeepBench로 잰 연산은 Volta GPU에서 메모리나 연산 대역폭에 묶일 때 FP32보다 2~6배 빨랐다 [@Micikevicius2018]. 이것은 연산 하나 단위의 측정이고, network 전체의 학습 속도는 라이브러리와 프레임워크의 구현에 달려 있다고 저자들은 덧붙인다 [@Micikevicius2018].

> **핵심** mixed precision은 activation과 계산을 16비트로 해서 activation 메모리와 계산 시간을 줄인다. weight는 32비트 weight에 16비트 사본이 더해져 오히려 늘 수 있고, optimizer 상태는 그대로다. float16은 보통 loss scaling을 함께 쓰고, bfloat16은 지수 범위가 float32와 같아 보통 필요 없다.

## 6. gradient accumulation

### 6.1 micro-batch를 모아 step 한 번

큰 batch는 큰 activation을 만들어 GPU memory를 바닥낸다 [@HuggingFace2026i]. gradient accumulation은 gradient 계산을 여러 mini-batch(미니배치)에 나눠 더 큰 effective batch size(유효 배치 크기)로 학습하게 한다 [@HuggingFace2026i]. gradient를 $k$개 mini-batch에 걸쳐 쌓은 뒤 optimizer가 weight를 update한다. 예를 들어 device당 batch 8로 4번 쌓으면 effective batch size는 32다 [@HuggingFace2026i]. 이 책은 effective batch를 이루는 이 작은 batch를 micro-batch라 부른다. Transformers 문서는 이것도 mini-batch라 쓴다. 한 번에 forward·backward하는 묶음이라는 점은 [4.1장](04-01-batch-step-epoch.md)의 mini-batch와 같고, update 한 번에 여럿이 모인다는 점만 다르다. 메모리에는 micro-batch 하나의 activation만 있으면 된다.

PyTorch에서는 `backward()`가 `.grad`에 gradient를 더한다는 성질([2.5장 §4.4](../part02-math-and-tools/02-05-pytorch-basics.md#44-grad는-더해진다))을 그대로 쓴다. micro-batch마다 `backward()`를 부르고 `step()`과 `zero_grad()`는 $k$번에 한 번만 부른다. 이때 각 micro-batch의 loss를 $k$로 나눈다. micro-batch의 크기가 모두 같으면, 크기 $B$인 batch의 평균 loss는 micro-batch $k$개의 평균 loss를 다시 평균한 것과 같기 때문이다. 예제 $i$의 loss를 $\ell_i$, micro-batch $j$의 예제 집합을 $S_j$, 그 크기를 $b_j$라 하면, 모든 $b_j$가 $B/k$일 때 다음이 성립한다.

$$\frac{1}{B}\sum_{i=1}^{B}\ell_i = \frac{1}{k}\sum_{j=1}^{k}\frac{1}{b_j}\sum_{i \in S_j}\ell_i$$

왼쪽은 batch 전체의 평균, 오른쪽은 micro-batch마다의 평균을 $k$로 나눠 더한 것이다. 두 식이 같으려면 모든 micro-batch의 $b_j$가 $B/k$로 같아야 한다. float64로 확인한다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 5)).double()
X, y = torch.randn(64, 20, dtype=torch.float64), torch.randint(0, 5, (64,))

def grad_of(losses):                                    # loss마다 backward, .grad에 더해진 값
    model.zero_grad()
    for loss in losses:
        loss.backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

big = grad_of([F.cross_entropy(model(X), y)])           # batch 64 한 번
chunks = list(zip(X.split(16), y.split(16)))            # micro-batch 16 × 4
acc = grad_of(F.cross_entropy(model(a), b) / 4 for a, b in chunks)
raw = grad_of(F.cross_entropy(model(a), b) for a, b in chunks)
print((acc - big).abs().max().item())
print((raw / big).min().item(), (raw / big).max().item())
```

```text
2.42861286636753e-17
3.9999999999999316 4.000000000000272
```

micro-batch를 넘길 때는 list가 아니라 generator를 넘겨서, micro-batch 하나의 forward와 backward가 끝난 뒤 다음 micro-batch의 forward가 시작된다. 그래서 메모리에는 micro-batch 하나의 graph와 activation만 남는다. loss를 list로 먼저 다 만들면 micro-batch 넷의 graph와 activation이 한꺼번에 남아 accumulation을 쓰는 뜻이 없어진다. 16개짜리 micro-batch 4개에서 loss를 4로 나눈 gradient는 batch 64 한 번의 gradient와 최대 $2.4 \times 10^{-17}$만큼 달랐다. float64의 반올림 수준이다. 4로 나누지 않으면 gradient가 모든 원소에서 4배가 된다. momentum 없는 stochastic gradient descent(SGD, 확률적 경사 하강법)라면 learning rate를 4배로 한 것과 같은 걸음이다.

대가는 시간이다. micro-batch $k$개를 차례로 계산하므로 step 한 번에 forward·backward를 $k$번 한다. 그리고 step은 update를 센다. accumulation을 쓰면 batch 수와 step 수가 갈리고, 로그의 step이 무엇을 세는지 확인해야 한다([4.1장 §3.1](04-01-batch-step-epoch.md#31-step-update-한-번)). mixed precision과 함께 쓸 때는 scale도 effective batch 단위로 맞춘다. inf·NaN 검사와 step 건너뛰기, scale 갱신은 effective batch마다 하고, 누적하는 동안 gradient는 scale된 채로 두며 scale은 바꾸지 않는다 [@PyTorch2026i]. PyTorch의 예시는 loss를 쌓을 횟수로 나눈 뒤 scale해서 backward하고, 쌓을 횟수마다 `scaler.step`·`scaler.update`·`optimizer.zero_grad`를 부른다 [@PyTorch2026i].

### 6.2 평균에 든 원소 수가 다르면

micro-batch마다 평균에 든 원소 수가 다를 때가 있다. [4.4장 §4.3](04-04-loss-functions.md#43-reduction-무엇으로-나누나)에서 `ignore_index`로 정한 정답은 무시되고, 평균은 무시하지 않은 정답에 대해서만 낸다고 보았다 [@PyTorch2026e]. 9.3장에서 답 부분의 token(토큰)만 loss에 넣으면 micro-batch마다 그 수가 다르다. 위 블록의 데이터에서 일부 정답을 −100으로 바꿔, micro-batch 넷의 유효 원소가 16·12·4·8개가 되게 한다. 세 방법을 비교한다. (a) batch 64를 한 번에, (b) micro-batch마다 평균을 내고 4로 나눠, (c) micro-batch마다 `reduction="sum"`으로 더하고 전체 유효 원소 수 40으로 나눠 쌓는다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, 5)).double()
X, y = torch.randn(64, 20, dtype=torch.float64), torch.randint(0, 5, (64,))
y[16:20], y[32:44], y[48:56] = -100, -100, -100         # -100: 기본 ignore_index
def grad_of(losses):
    model.zero_grad()
    for loss in losses:
        loss.backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])

chunks = list(zip(X.split(16), y.split(16)))            # 유효 원소 16·12·4·8개
n = (y != -100).sum()                                   # 전체 유효 원소 수
big = grad_of([F.cross_entropy(model(X), y)])
mean_k = grad_of(F.cross_entropy(model(a), b) / 4 for a, b in chunks)
sum_n = grad_of(F.cross_entropy(model(a), b, reduction="sum") / n for a, b in chunks)
print(n.item(), (mean_k - big).abs().max().item(), (sum_n - big).abs().max().item())
```

```text
40 0.059348399615591275 2.7755575615628914e-17
```

(b)는 (a)와 최대 0.059만큼 달랐다. 반올림이 아니라 다른 gradient다. 유효 원소가 4개뿐인 셋째 micro-batch의 원소는 하나하나가 $1/4 \cdot 1/4$의 비중으로 들어가고, 16개인 첫째 micro-batch의 원소는 $1/4 \cdot 1/16$의 비중으로 들어가기 때문이다. (a)에서는 모든 원소가 $1/40$이다. (c)는 (a)와 $2.8 \times 10^{-17}$만큼 달라 반올림 수준에서 같다. 합을 내고 전체 유효 원소 수로 나누면 원소마다 비중이 $1/40$으로 같아진다.

(c)를 하려면 backward를 부르기 전에 effective batch 전체의 유효 원소 수를 알아야 한다. Transformers의 `Trainer`도 사용자 loss 함수가 `num_items_in_batch`를 받으면 모든 mini-batch에 걸친 예측 대상 수로 loss를 나누고, 그렇지 않으면 쌓는 횟수로 나눈다 [@HuggingFace2026i]. 문서의 예시 코드는 `reduction="sum"`으로 더한 loss를 `num_items_in_batch`로 나눈다 [@HuggingFace2026i].

같은 원리가 [4.1장 §3.2](04-01-batch-step-epoch.md#32-epoch-데이터-전체를-한-번)의 마지막 작은 batch에도 있다. 거기서는 64개짜리 batch와 40개짜리 마지막 batch가 각각 평균을 내고 같은 learning rate로 한 걸음씩 가서, 마지막 batch의 예제 하나가 1.6배 크게 반영되었다. accumulation에서 마지막 micro-batch가 작아지는 경우도 같다. `drop_last=True`로 크기를 맞추거나, 합을 전체 수로 나눈다.

### 6.3 batch 통계를 쓰는 layer

accumulation이 큰 batch와 같은 gradient를 내는 것은 예제마다의 loss가 다른 예제와 상관없을 때다. [4.6장 §4.3](04-06-regularization-normalization.md#43-출력이-batch의-다른-예제에-기댄다)의 batch normalization은 그렇지 않다. `BatchNorm1d`의 평균과 standard deviation(표준편차)은 mini-batch에 걸쳐 차원마다 계산된다 [@PyTorch2026g]. accumulation에서 그 mini-batch는 micro-batch이므로, 같은 effective batch여도 큰 batch 하나로 계산할 때와 normalize에 쓰는 통계가 다르다.

> **핵심** gradient accumulation은 activation을 micro-batch 크기로 줄이고 시간을 대가로 낸다. micro-batch마다 평균에 든 원소 수가 같고 batch 통계를 쓰는 layer가 없어야 큰 batch와 같은 gradient가 나온다. 원소 수가 다르면 `reduction="sum"`으로 더하고 전체 원소 수로 나눈다.

## 7. activation checkpointing

### 7.1 저장하지 않고 다시 계산한다

[4.3장 §1](04-03-backpropagation.md#1-거꾸로-한-번의-비용)에서 gradient를 계산하는 절차는 중간값을 저장할지 다시 계산할지 골라야 하고, backpropagation(역전파)은 저장하는 쪽을 골라 재계산을 피한다고 보았다. activation checkpointing은 메모리가 모자랄 때 다시 계산하는 쪽으로 일부를 옮긴다. PyTorch 문서는 이것을 계산을 메모리와 바꾸는 기법이라 부른다 [@PyTorch2026i]. 보통은 forward에서 계산한 tensor가 backward에서 쓰일 때까지 살아 있지만, `checkpoint`에 넘긴 함수 안에서 만든 tensor는 살려 두지 않고 입력만 살려 둔 뒤, backward에서 그 함수를 다시 불러 필요한 값을 다시 계산한다 [@PyTorch2026i]. Transformers 문서도 일부 activation만 저장하고 나머지를 버린 뒤 backward가 필요할 때 다시 계산한다고 설명한다 [@HuggingFace2026i]. 학습은 보통 느려지지만 activation 메모리는 준다 [@HuggingFace2026i].

Chen 등은 network를 여러 구간(segment)으로 나눠 구간의 출력만 기억하고 구간 안의 중간 결과는 버린 뒤, backpropagation 때 구간 단위로 다시 계산한다 [@Chen2016b]. 메모리는 구간 출력들과 구간 하나를 backpropagation하는 데 드는 최대 비용만 든다 [@Chen2016b]. $n$층 network를 $k$개 구간으로 고르게 나누면 메모리 비용은 다음과 같다 [@Chen2016b]. 기호는 Chen 등을 따르며, 이 $k$는 §6의 micro-batch 수가 아니라 구간 수다.

$$O\!\left(\frac{n}{k}\right) + O(k)$$

$O(n/k)$는 구간 하나를 다시 계산하며 backpropagation할 때 드는 몫이고, $O(k)$는 구간 $k$개의 출력을 기억하는 몫이다. 구간을 많이 나누면 기억할 출력이 늘고, 적게 나누면 구간 하나가 커진다. $k = \sqrt{n}$으로 두면 $O(2\sqrt{n})$이 된다 [@Chen2016b]. 두 몫이 $\sqrt{n}$씩이라는 뜻으로 논문의 표기를 옮긴 것이고, 상수를 빼면 $O(\sqrt{n})$이다. 더 드는 계산은 mini-batch마다 forward 한 번이다 [@Chen2016b]. 저자들은 ImageNet 문제에서 1,000층 deep residual network([5.2장](../part05-architectures/05-02-vgg-resnet.md#5-resnet의-block과-stage))의 메모리를 48G에서 7G로(논문의 표기) 줄였다 [@Chen2016b]. ImageNet은 [1.5장](../part01-big-picture/01-05-landmark-models.md)에서 본 이미지 classification(분류) dataset(데이터셋)이다. 극단적으로는 메모리를 $O(\log n)$까지 줄일 수 있고, 그때는 forward 계산이 $O(n \log n)$만큼 더 든다 [@Chen2016b].

### 7.2 코드로: 구간의 크기

`Linear(256, 256)`과 ReLU로 된 block 8개를 쌓고, 구간 하나에 넣는 block 수 `s`를 바꿔 저장 바이트를 잰다. `s = 0`은 `checkpoint`를 쓰지 않는 경우다. 다시 계산해도 gradient가 같은지 첫 block의 weight gradient로 확인한다.

```python
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

torch.manual_seed(0)
blocks = [nn.Sequential(nn.Linear(256, 256), nn.ReLU()) for _ in range(8)]
X = torch.randn(64, 256)
param_ptrs = {p.untyped_storage().data_ptr() for b in blocks for p in b.parameters()}
for s in [0, 1, 2, 4]:                                  # 구간 하나의 block 수, 0은 checkpoint 없음
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        h = X
        for i in range(0, 8, s or 1):
            seg = nn.Sequential(*blocks[i:i + (s or 1)])
            h = checkpoint(seg, h, use_reentrant=False) if s else seg(h)   # 구간 입력만 저장
        loss = h.square().mean()
    (g,) = torch.autograd.grad(loss, blocks[0][0].weight)   # 구간마다 forward를 다시 계산한다
    g0 = g if s == 0 else g0
    storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in saved}
    print(s, sum(n for p, n in storages.items() if p not in param_ptrs), (g - g0).abs().max().item())
```

```text
0 589824 0.0
1 589824 0.0
2 327680 0.0
4 196608 0.0
```

`(64, 256)` float32 tensor 하나가 65,536바이트다. `checkpoint`가 없으면 입력과 block 8개의 ReLU 출력, 모두 9개(589,824바이트)를 저장한다. `s = 1`은 block마다 `checkpoint`를 걸었는데도 줄지 않았다. 각 block의 입력이 곧 앞 block의 ReLU 출력이라, 저장하지 않게 된 값과 새로 저장한 구간 입력이 같은 tensor이기 때문이다. `s = 2`면 구간 입력 4개와 마지막 출력으로 5개(327,680바이트), `s = 4`면 3개(196,608바이트)다. 어느 경우든 gradient는 `checkpoint` 없이 계산할 때와 정확히 같았다. block의 ReLU를 Gaussian error linear unit(GELU, [4.2장 §3.3](04-02-neurons-mlp.md#33-gelu와-output-layer))로 바꾸면, GELU는 ReLU와 달리 출력만으로 derivative를 알 수 없어 자기 입력인 `Linear`의 출력도 저장하므로, `checkpoint`가 없을 때 17개(1,114,112바이트)이던 저장이 `s = 1`에서 9개(589,824바이트)로 준다. checkpointing은 구간의 입력도 출력도 아닌 중간값을 저장하지 않는 만큼 메모리를 아낀다.

`checkpoint`를 쓸 때 알아 둘 점이 몇 가지 있다.

- `checkpoint`의 구현은 `use_reentrant` 인자로 둘 중 하나를 고르고, 문서는 `use_reentrant=False`를 권하며 이 인자를 명시적으로 넘기라고 한다 [@PyTorch2026i]. 이 장의 PyTorch 2.11.0에서 이 인자를 빼고 부르면 예외는 나지 않고, 인자를 명시하라는 경고만 났다. 이 장의 코드는 `False`를 명시한다.
- non-reentrant 방식은 필요한 중간 activation을 모두 다시 계산하면 재계산을 멈추고, reentrant 방식은 backward에서 함수 전체를 늘 다시 계산한다 [@PyTorch2026i].
- backward에서 구간을 다시 돌리므로 dropout(드롭아웃) 같은 무작위 연산이 다른 값을 낼 수 있다. `checkpoint`는 기본적으로 random number generator(RNG, 난수 생성기) 상태를 저장했다가 되돌려 `checkpoint`를 쓰지 않을 때와 같은 출력을 내게 하고, 이 저장·복원은 성능 비용이 있어 `preserve_rng_state=False`로 끌 수 있다 [@PyTorch2026i].
- backward에서의 함수 호출이 forward 때와 다르게 동작하면(예: 전역 변수 때문에) 오류가 나거나 조용히 틀린 gradient가 나올 수 있다 [@PyTorch2026i].
- `checkpoint_sequential`은 sequential 모델을 구간으로 나눠 `checkpoint`를 건다. 마지막 구간을 뺀 모든 구간은 중간 activation을 저장하지 않고, 구간의 입력만 backward의 재실행을 위해 저장한다 [@PyTorch2026i].

### 7.3 메모리와 시간

§3.2의 깊은 MLP(hidden block 8개, 폭 512, batch 256)에서 구간 크기를 바꾸면 저장 activation은 다음과 같고, forward·loss·backward 한 번의 시간은 CPU에서 30번 잰 중앙값이다.

| 구간 하나의 block 수 | 저장 activation(바이트) | 시간(ms) | checkpointing 없음 대비 |
|---|---|---|---|
| checkpointing 없음 | 4,730,884 | 3.26~3.28 | 1 |
| 1 | 4,730,884 | — | — |
| 2 | 2,633,732 | 4.87~4.89 | 1.48~1.50 |
| 4 | 1,585,156 | 4.69~4.77 | 1.43~1.45 |
| 8 | 1,060,868 | 4.65~4.68 | 1.42~1.43 |

시간의 범위는 스크립트를 새 프로세스로 세 번 돌린 값이다(Apple M5 Pro CPU, thread 6개). 구간 1은 저장량이 줄지 않아 시간을 재지 않았다. 구간 크기와 상관없이 1.4~1.5배쯤 걸린 것은, 어느 경우든 hidden block의 forward를 한 번씩 더 하기 때문이다. 저장 바이트는 구간이 클수록 줄지만, backward 중에는 구간 하나의 중간값이 다시 생긴다. block 8개를 한 구간으로 묶으면 forward 끝의 저장량은 가장 작아도, backward 때는 8개 block의 중간값을 다시 만든다. 위 표의 저장 바이트에는 이 재계산 중의 값이 빠져 있다.

시간의 배율은 측정 조건에 따라 다르다. Chen 등은 gradient 계산에서 forward를 두 번 하므로 그들의 방식이 보통 방식보다 실행 시간이 약 30% 더 든다고 보고했다 [@Chen2016b]. 이것은 Titan X GPU 한 대에서 그들의 구현으로 잰 값이다. ZeRO 논문은 activation checkpointing이 activation 메모리를 대략 전체의 제곱근 수준으로 줄이고 33%의 재계산 overhead를 치른다고 Chen 등을 인용해 적는다 [@Rajbhandari2019]. 위의 CPU 측정과 두 논문의 수치는 조건이 달라 나란히 비교하지 않는다.

![학습 한 step의 메모리 항목을 조건마다 쌓은 가로 막대](../figures/04-08-memory-items.svg)

그림: 깊은 MLP(batch 256)에서 CPU로 센 항목별 바이트. weight·gradient·Adam 상태는 다섯 조건에서 같고 저장한 것만 달라진다. bfloat16 autocast는 activation을 줄였지만 weight 사본(회색)이 더해졌다. activation checkpointing과 함께 쓰면 구간 안의 사본도 저장하지 않는다.

그림에서 이 크기의 모델과 batch에서는 weight·gradient·Adam 상태가 대부분이다. activation을 줄이는 기법들은 그 나머지만 줄인다. bfloat16 autocast와 activation checkpointing(구간 2 block)을 함께 쓰면 저장 activation이 1,585,156바이트, 저장 weight 사본이 output layer의 10,240바이트뿐이다. hidden block의 weight 사본은 구간 안에서 만들어졌다가 버려지고, backward에서 다시 만들어진다. weight·gradient·optimizer 상태가 넘친다면 §8의 방법을 본다.

> **핵심** activation checkpointing은 구간 입력만 저장하고 backward에서 구간의 forward를 다시 계산한다. 구간의 입력도 출력도 아닌 중간값을 저장하지 않는 만큼 메모리가 줄고, 대가는 forward 한 번 남짓의 시간이다.

## 8. 그 밖의 방법과 다음 장

앞 절들에서 다루지 않은 방법을 모은다. activation을 옮기는 offload는 이 절에서 설명하고, 나머지는 뒤 장에서 자세히 본다.

- **학습할 parameter를 줄인다.** §3.1에서 고정한 parameter는 gradient와 optimizer 상태를 갖지 않았다. §1에서 말한 LoRA는 9.4장에서 본다.
- **optimizer 상태를 줄인다.** quantization(양자화)은 값을 더 적은 비트로 담는 일이다(13.1장). Transformers 문서는 bitsandbytes의 quantized Adam 같은 optimizer를 쓰면 optimizer 상태를 parameter당 2바이트로 줄일 수 있다고 쓴다 [@HuggingFace2026e]. 이 방법이 accuracy에 주는 영향은 같은 문서가 말하지 않는다.
- **activation을 CPU 메모리로 옮긴다(offload).** activation checkpointing으로 남긴 activation을 GPU 대신 pinned host memory에 둘 수 있다 [@HuggingFace2026i]. pinned memory는 page-locked CPU 메모리로, CPU에서 GPU로 복사할 때 여기서 시작하면 훨씬 빠르다 [@PyTorch2026]. 대가는 forward의 device→host 복사와 backward의 host→device 복사로 step이 느려지는 것이고, 빠르게 하려는 것이 아니라 들어가지 않을 때 쓴다 [@HuggingFace2026i].
- **여러 GPU에 나눈다.** ZeRO 논문은 parameter에 딸린 세 종류의 tensor(optimizer 상태·gradient·parameter) 가운데 보통 optimizer 상태가 가장 많은 메모리를 차지하고, mixed precision에서 특히 그렇다고 쓴다 [@Rajbhandari2019]. 이 상태를 여러 GPU에 나눠 두는 방법은 12.7장에서 본다.
- weight를 더 적은 비트로 담아 inference(추론)의 메모리를 줄이는 quantization은 13.1장에서, 가진 GPU로 학습할 수 있는 모델 크기를 어림하는 법은 14.1장에서 본다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| activation과 activation function(활성화 함수) | activation function은 layer가 쓰는 함수이고, activation은 layer가 내놓은 값이다([4.2장 §2](04-02-neurons-mlp.md#2-layer-neuron을-나란히)). 이 장이 메모리로 센 것은 backward를 위해 저장한 값이다 |
| mixed precision과 quantization | mixed precision은 학습 중 계산과 activation을 16비트로 하되 update는 32비트 weight에 한다. quantization은 weight를 더 적은 비트로 담는 일이다(13.1장). Goodfellow 등은 2016년에 8~16비트로 구현한 연구들을 정리하며, 학습에는 inference보다 더 많은 비트가 필요하다는 것은 분명하다고 썼다 [@Goodfellow2016] |
| gradient accumulation과 큰 batch | 메모리에 든 activation은 micro-batch만큼이다. 같은 gradient가 나오는 것은 micro-batch마다 평균에 든 원소 수가 같고 batch 통계를 쓰는 layer가 없을 때다. 시간은 micro-batch를 차례로 계산하는 만큼 든다 |
| checkpoint와 activation checkpointing | checkpoint(체크포인트)는 학습 중간이나 끝에 parameter 값을 저장한 파일이다([4.10장 §1](04-10-checkpoints-selection.md#1-checkpoint에-담는-것)). activation checkpointing은 한 step 안에서 activation 저장을 줄이는 기법이다. 이름만 비슷하다 |
| `memory_allocated`와 `memory_reserved` | 앞의 것은 tensor가 차지한 양, 뒤의 것은 caching allocator가 잡아 둔 전체다. nvidia-smi에는 allocator가 잡아 두고 쓰지 않는 양도 쓰는 것으로 보인다 |
| `torch.mps` 메모리 함수와 `torch.cuda` 메모리 함수 | MPS 함수는 MPSAllocator의 memory pool과 Metal driver를 기준으로 잰다. CUDA 함수와 이름도 기준도 달라 숫자를 그대로 비교하지 않는다 |

> **표준과 관례** activation checkpointing은 문서마다 이름이 다르다. PyTorch 문서는 activation checkpointing이라 부르고 [@PyTorch2026i], Transformers 문서는 gradient checkpointing이라 부른다 [@HuggingFace2026i]. ZeRO 논문은 activation checkpointing과 activation recomputation을 함께 쓴다 [@Rajbhandari2019]. 모두 activation 일부를 저장하지 않고 backward에서 다시 계산하는 같은 기법이다. 이 책은 activation checkpointing으로 쓴다.

## 정리

- 학습 한 step의 메모리는 weight·gradient·optimizer 상태·activation과 임시 값이다. float32 weight를 Adam으로 학습하면 parameter당 4 + 4 + 8 = 16바이트이고, 고정한 parameter는 gradient와 optimizer 상태를 갖지 않는다. activation은 batch 크기·sequence 길이·depth·폭에 따라 커진다.
- 바이트는 `numel() * element_size()`로 세고, 저장한 activation은 `saved_tensors_hooks`로 모아 storage 중복과 parameter를 빼고 센다. 784-128-10 MLP에서 손 계산과 측정이 맞았고, 저장량은 batch에 비례했다. CPU에서 센 합은 최고점의 하한이다.
- OOM은 step 중 최고점이 메모리 크기를 넘을 때 난다. 모델이 들어가도 activation, 임시 값, fragmentation 때문에 날 수 있다. CUDA에서는 `memory_allocated`·`memory_reserved`·`max_memory_allocated`로 보고, 줄일 방법은 넘친 항목에 따라 고른다.
- mixed precision은 activation과 계산을 16비트로 한다. Transformers 문서의 셈으로 weight는 parameter당 6바이트로 늘고 optimizer 상태는 그대로다. `torch.autocast`는 연산마다 dtype을 고르고, 저장한 weight 사본 때문에 batch가 작으면 저장량이 오히려 늘 수 있다. float16은 `GradScaler`로 loss를 scale하고, inf·NaN이 나면 step을 건너뛰고 scale을 줄인다.
- gradient accumulation은 loss를 쌓는 횟수로 나눠 `backward()`를 여러 번 부르고 `step()`을 한 번 부른다. micro-batch마다 평균에 든 원소 수가 같고 batch 통계를 쓰는 layer가 없을 때만 큰 batch와 같은 gradient가 나온다. 원소 수가 다르면 `reduction="sum"`으로 더해 전체 원소 수로 나눈다.
- activation checkpointing은 구간 입력만 저장하고 backward에서 forward를 다시 계산한다. 메모리는 구간의 입력도 출력도 아닌 중간값을 저장하지 않는 만큼 준다. 이 장의 CPU 측정에서 시간은 1.4~1.5배였다.

## 확인 문제

1. parameter 10억 개인 모델을 float32 weight와 Adam으로 학습한다. weight·gradient·optimizer 상태에만 몇 GB가 드나? 이 값만 GPU memory보다 작으면 학습이 돌아간다고 할 수 있나?
2. 다른 것은 그대로 두고 batch 크기를 절반으로 줄이면 §1의 네 항목은 각각 어떻게 바뀌나?
3. mixed precision으로 바꿨더니 weight가 차지하는 메모리가 오히려 늘었다. 왜 그런가? 그래도 전체 메모리가 줄 수 있는 까닭은?
4. micro-batch 4개로 gradient accumulation을 하면서 각 loss를 4로 나누지 않았다. momentum 없는 SGD에서 update는 어떻게 달라지나? micro-batch마다 유효 token 수가 다르면 4로 나누는 것만으로 충분한가?

<details>
<summary>답</summary>

1. parameter당 4 + 4 + 8 = 16바이트라 $10^9 \times 16$바이트, 16 GB다. 여기에 activation과 임시 값이 더해지므로 이 값보다 GPU memory가 커야 할 뿐 충분하지는 않다. activation은 batch 크기와 sequence 길이에 따라 커지고, 큰 모델에서는 weight·gradient·optimizer 상태보다 클 수도 있다(§4.1).
2. weight·gradient·optimizer 상태는 parameter 수로 정해지므로 그대로다. 저장한 activation은 batch에 비례하므로 거의 절반이 된다. §3.2의 깊은 MLP라면 batch 256의 4,730,884바이트가 batch 128에서는 2,365,444바이트가 된다. batch와 상관없는 4바이트 몫이 있어 정확히 절반은 아니다.
3. mixed precision은 update를 32비트 weight에 하므로, 16비트 사본을 하나 더 둔다. Transformers 문서의 셈으로 weight가 parameter당 4바이트에서 2 + 4 = 6바이트가 되어 50% 는다. 그래도 activation을 16비트로 저장하므로, activation이 메모리를 지배하는 큰 batch에서는 전체가 준다. batch가 작으면 §5.2처럼 오히려 늘 수 있다.
4. 쌓인 gradient가 batch 평균 gradient의 4배가 되므로(§6.1의 실행에서 모든 원소가 4배), learning rate를 4배로 한 것과 같은 걸음이 된다. 유효 token 수가 다르면 4로 나눠도 micro-batch마다 원소의 비중이 달라 큰 batch와 다른 gradient가 나온다(§6.2에서 최대 0.059 차이). 각 micro-batch의 loss를 합으로 구하고 effective batch 전체의 유효 token 수로 나눈다.

</details>

## 더 읽을거리

- [@HuggingFace2026e] Transformers 문서 「GPU memory usage」와 「Mixed precision training」. 학습 메모리의 항목, parameter당 바이트, bf16과 fp16의 선택을 정리한다
- [@HuggingFace2026i] Transformers 문서 「Gradient accumulation」과 「Gradient checkpointing」. 유효 token 수로 나누는 accumulation과 activation offload를 다룬다
- [@Micikevicius2018] FP32 master weight, loss scaling, FP32 누적으로 FP16 학습을 FP32와 같은 accuracy로 하는 방법과 여러 task(과제)의 실험
- [@Chen2016b] 구간마다 다시 계산해 $n$층 network를 $O(\sqrt{n})$ 메모리로 학습하는 알고리즘과 그 분석
- [@Rajbhandari2019] §3에서 학습 메모리를 model states와 residual states로 나눠 센다. 12.7장의 ZeRO가 여기서 출발한다
- [@PyTorch2026i] `torch.utils.checkpoint`와 「Automatic Mixed Precision examples」. `checkpoint`의 인자, GradScaler와 clipping·accumulation의 순서가 있다
