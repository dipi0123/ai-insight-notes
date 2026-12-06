# 5.1 convolutional neural network(CNN): 예제 코드

[5.1장](../../../part05-architectures/05-01-cnn.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 여러 설정을 한꺼번에 대조하는 스크립트와 MNIST 실험이 있다. PyTorch만 쓰고, MNIST는 Hugging Face datasets로 읽는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `conv_check.py` | §2~§6 | convolution을 반복문과 unfold로 직접 짜서 `F.conv2d`와 비교한다(네 설정). transposed convolution을 「원소 사이에 0 끼우기 → 가장자리 채우기 → kernel 뒤집기 → stride 1 convolution」으로 짜서 `F.conv_transpose2d`와 비교한다(다섯 설정). 같은 weight의 `conv2d`를 autograd로 미분한 입력 gradient가 `conv_transpose2d`와 같은지, unfold로 짠 max·average pooling이 PyTorch와 같은지 본다. 마지막으로 weight를 1로 둔 layer stack 넷에서 출력 한 칸의 backward로 receptive field를 재고 식의 값과 나란히 출력한다. 무작위 tensor만 쓰고 내려받기는 없다 |
| `mnist_cnn.py` | §2.2, §7 | test 첫 이미지에 손으로 만든 edge kernel 두 개를 건다. 작은 CNN(Conv 16·32, 3×3, max pooling, Linear)과 4.11장의 MLP 784-128-10을 seed 0~4로 3 epoch 학습하고, test 이미지를 1·2픽셀 네 방향으로 옮겨 accuracy를 잰다. `--json 파일`을 주면 장의 그림에 쓴 값(edge map, seed 0 CNN의 첫 layer filter와 feature map, 요약)을 쓴다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-01-cnn/conv_check.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part05/05-01-cnn/mnist_cnn.py
```

`mnist_cnn.py`의 데이터는 [4.11장](../../../part04-deep-learning/04-11-build-training-loop.md)과 같다. `ylecun/mnist`를 revision `77f3279092a1c1579b2250db8eafed0ad422088c`로 읽고, train 60,000을 seed 0의 순열로 55,000·5,000으로 나누고, train 55,000의 픽셀 평균·standard deviation으로 standardize한다. 다만 이미지를 `(N, 1, 28, 28)`로 둔다. 장끼리 import하지 않으려고 4.11장 `data.py`의 읽기와 나누기 부분을 옮겨 왔다. 처음 실행할 때 Hugging Face Hub에서 MNIST Parquet 파일(약 18MB)을 받아 `~/.cache/huggingface`에 캐시하고, 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다.

test 이미지를 옮길 때는 원래 픽셀 값(0~1)에서 옮기고 빈 칸을 0으로 채운 뒤 standardize한다. standardize한 뒤에 0을 채우면 배경(−0.4241)보다 밝은 띠가 가장자리에 생기기 때문이다.

설정은 실행 전에 정해 두었다. 데이터와 초기값은 seed를 준 생성기에서만 나오고, `DataLoader`는 `generator`를 받으며 `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있고, `conv_check.py`의 최대 차이(float32 반올림 크기)도 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, Pillow 13.0.0에서 `conv_check.py`는 1초 안팎, `mnist_cnn.py`는 캐시가 있을 때 약 2분 30초 걸린다. CNN의 epoch 하나가 MLP보다 17배쯤 오래 걸린다.

MNIST는 Hugging Face의 dataset card가 라이선스를 MIT로 표시한다. 원 배포처의 이용 조건은 확인하지 못했다.
