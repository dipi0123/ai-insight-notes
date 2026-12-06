# 5.2 대표 CNN: VGG에서 ResNet까지: 예제 코드

[5.2장](../../../part05-architectures/05-02-vgg-resnet.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 여러 모델의 셈을 한꺼번에 하는 스크립트와 MNIST 실험, gradient 측정이 있다. PyTorch만 쓰고, MNIST는 Hugging Face datasets로 읽는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `count_params.py` | §2, §5, §6 | VGG-16(구성 D)과 ResNet-18·34·50을 meta device(weight 값 없이 shape만)에 만들어 parameter 수와 224×224 한 장의 곱셈 수를 센다. 곱셈은 forward hook으로 Conv2d·Linear의 출력 원소 수 × 출력 원소 하나의 곱셈 수를 더하고, BN·ReLU·덧셈·pooling은 세지 않는다. ResNet-50은 stride 2를 bottleneck block의 3×3에 둔 셈과 첫 1×1에 둔 셈을 둘 다 낸다. basic block과 bottleneck block, depthwise separable convolution, inverted residual block의 셈을 식의 값과 나란히 낸다. 내려받기는 없다 |
| `degradation.py` | §3.2 | MNIST 10,000장을 14×14로 줄여 plain-8, plain-20, residual-20을 seed 0~4로 2 epoch 학습하고 마지막 epoch의 평균 training loss를 비교한다. `--json 파일`을 주면 장의 그림에 쓴 값(step마다 batch loss)을 쓴다 |
| `grad_norm.py` | §4.4 | 학습 전 plain-20과 residual-20(같은 weight)에서 block마다 입력에 대한 loss gradient의 norm을 잰다. BatchNorm이 있는 모델과 뺀 모델, seed 0~4. block 1과 block 9의 비, 이웃한 block 사이의 비(block l 입력의 norm / block l+1 입력의 norm)의 범위를 낸다. 무작위 tensor만 쓰고 내려받기는 없다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-02-vgg-resnet/count_params.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part05/05-02-vgg-resnet/degradation.py
book/code/.venv/bin/python book/code/part05/05-02-vgg-resnet/grad_norm.py
```

`degradation.py`의 데이터는 [4.11장](../../../part04-deep-learning/04-11-build-training-loop.md)과 같은 MNIST다. `ylecun/mnist`를 revision `77f3279092a1c1579b2250db8eafed0ad422088c`로 읽고, train 60,000을 seed 0의 순열로 섞어 앞 10,000장을 쓴다(4.11장의 train 55,000 안에 든다). 픽셀을 0~1로 바꾸고 `avg_pool2d(2)`로 14×14로 줄인 뒤, 그 10,000장의 픽셀 평균과 standard deviation으로 standardize한다. test set은 쓰지 않는다. 장끼리 import하지 않으려고 4.11장 `data.py`의 읽기와 나누기 부분을 옮겨 왔다. 처음 실행할 때 Hugging Face Hub에서 MNIST Parquet 파일(약 18MB)을 받아 `~/.cache/huggingface`에 캐시하고, 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다.

모델은 첫 3×3 convolution(1 → 8 channel)과 BatchNorm2d·ReLU, block N개, global average pooling, `Linear(8, 10)`이다. block은 3×3 conv - BN - ReLU - 3×3 conv - BN 뒤 ReLU이고, residual은 두 번째 BN 출력에 block 입력을 더한 뒤 ReLU를 건다. plain-8은 block 3개, plain-20과 residual-20은 block 9개다. SGD(momentum 0.9, learning rate 0.05), batch 64, 2 epoch이고 PyTorch 기본 초기값을 쓴다.

설정과 가설은 실행 전에 정해 두었다(H1: 마지막 epoch 평균 training loss가 plain-20 > plain-8, H2: residual-20 < plain-20, 둘 다 seed 0~4 모두). 데이터와 초기값은 seed를 준 생성기에서만 나오고, `DataLoader`는 `generator`를 받으며 `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 loss의 끝자리와 `grad_norm.py`의 norm 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0에서 `count_params.py`와 `grad_norm.py`는 각각 2초 안쪽, `degradation.py`는 캐시가 있을 때 약 3분 걸린다(seed 하나에 plain-8 약 6초, 20층 약 16초).

MNIST는 Hugging Face의 dataset card가 라이선스를 MIT로 표시한다. 원 배포처의 이용 조건은 확인하지 못했다.
