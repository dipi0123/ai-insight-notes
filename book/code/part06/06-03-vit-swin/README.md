# 6.3 Vision Transformer와 Swin Transformer: 예제 코드

[6.3장](../../../part06-computer-vision/06-03-vit-swin.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 여러 설정을 한꺼번에 대조하는 스크립트와 MNIST 측정이 있다. PyTorch만 쓰고, MNIST는 Hugging Face datasets로 읽는다. 사전학습한 모델은 쓰지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `vit.py` | §1, §3.6 | 작은 ViT(28×28, patch 4, D 64, block 4, head 4)와 ViT-B/16(224×224, patch 16, D 768, block 12, head 12, class 1000)을 만들어 parameter 수를 부품별 식과 대조한다. 작은 ViT의 forward를 `nn.TransformerEncoder` 대신 5.6장의 pre-norm 식으로 직접 계산해 최대 차이를 본다. position embedding 격자를 14→28, 14→24, 7→14로 보간할 때 vector의 평균 L2 norm이 nearest·bilinear·bicubic에서 어떻게 바뀌는지, 이웃끼리 상관이 없는 무작위 표(seed 0~4)와 이웃끼리 비슷한 표 셋에서 잰다 |
| `swin_window.py` | §4 | window 나누기와 되돌리기, window attention(W-MSA)과 같은 window끼리만 보게 mask를 건 전체 attention, 공식 구현 방식의 shifted window attention(cyclic shift와 영역 번호 mask)과 원래 좌표의 민 window attention을 네 격자 크기와 head 수 1·3에서 대조한다. relative position bias의 index 범위, patch merging의 shape와 parameter 수, Swin 논문 식 1·2의 곱셈 수를 해상도별로 출력한다 |
| `data_size.py` | §3.4 | MNIST train 크기 2,000·10,000·55,000장에서 작은 ViT(205,066개)와 5.1장 CNN(20,490개)을 모델 seed 5~9로 학습하고 test accuracy를 잰다. `--json 파일`을 주면 결과를 그 파일에 쓰고, `--time-only`를 주면 평가 없이 step당 시간만 잰다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-03-vit-swin/vit.py
book/code/.venv/bin/python book/code/part06/06-03-vit-swin/swin_window.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part06/06-03-vit-swin/data_size.py
```

`data_size.py`의 데이터는 [4.11장](../../../part04-deep-learning/04-11-build-training-loop.md)과 같다. `ylecun/mnist`를 revision `77f3279092a1c1579b2250db8eafed0ad422088c`로 읽고, train 60,000을 seed 0의 순열로 55,000·5,000으로 나눈다. train 크기 n은 그 55,000의 앞 n장이다. standardize는 n과 상관없이 train 55,000의 픽셀 평균·standard deviation 하나로 한다. 이미지는 `(N, 1, 28, 28)`로 둔다. 장끼리 import하지 않으려고 4.11장 `data.py`의 읽기와 나누기, [5.1장](../../../part05-architectures/05-01-cnn.md) `mnist_cnn.py`의 CNN 정의를 옮겨 왔다. 처음 실행할 때 Hugging Face Hub에서 MNIST Parquet 파일(약 18MB)을 받아 `~/.cache/huggingface`에 캐시하고, 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다.

학습 설정은 실행 전에 정해 두었다. 두 모델 모두 AdamW(learning rate 0.001, weight decay 기본값 0.01, 모든 parameter에), batch 64, epoch는 n = 2,000에서 30, 10,000에서 6, 55,000에서 3이다. learning rate schedule, data augmentation, dropout은 없고, checkpoint를 고르지 않고 마지막 epoch의 모델로 잰다. 모델 seed는 초기값과 batch 순서를 정하고(`torch.manual_seed`와 `DataLoader`의 `generator`), 데이터는 seed와 상관없이 같다. `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있고, `vit.py`·`swin_window.py`의 최대 차이(float32 반올림 크기)도 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, Pillow 13.0.0에서 `vit.py`와 `swin_window.py`는 각각 1초 안팎, `data_size.py`는 캐시가 있을 때 약 12~13분 걸린다. seed 하나에 CNN이 약 40초, ViT가 약 90~100초다. seed 하나만 돌려 보려면 파일 위쪽의 `SEEDS`를 `range(5, 6)`으로 바꾼다. 그러면 약 2분 30초가 걸린다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니, 먼저 `--time-only`로 step당 시간을 재어 어림한다(seed 하나에 CNN과 ViT가 각각 4,482 step).

MNIST는 Hugging Face의 dataset card가 라이선스를 MIT로 표시한다. 원 배포처의 이용 조건은 확인하지 못했다.
