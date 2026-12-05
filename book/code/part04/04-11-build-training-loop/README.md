# 4.11 직접 만들기: 예제 코드

[4.11장](../../../part04-deep-learning/04-11-build-training-loop.md)의 MNIST 숫자 classifier 코드다. PyTorch와 Hugging Face datasets를 쓰고, 이미지는 datasets의 기본 decode가 Pillow로 푼다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `data.py` | §1 | `ylecun/mnist`를 고정한 revision으로 읽어 `(N, 784)` float로 바꾸고, train 60,000을 seed 0의 순열로 55,000·5,000으로 나눈다. train 55,000의 평균·standard deviation으로 standardize하는 `Dataset` 하위 클래스 `MNISTVectors`와 `DataLoader`를 만든다. 그대로 실행하면 shape, 나눈 크기, 통계, class별 개수를 출력한다 |
| `train.py` | §2~§7, 실행 결과 | MLP 784-128-10과 linear 784-10을 seed 0~4로 10 epoch 학습한다(Adam, learning rate 0.001, batch 64). epoch마다 validation accuracy를 재어 가장 높은 epoch의 checkpoint를 저장하고, 학습이 끝나면 그 checkpoint로 test를 한 번 잰다. 요약 표와 class별 recall을 출력한다 |
| `resume.py` | §6 | seed 0~4마다 프로세스 셋을 띄워, 5 epoch 뒤의 checkpoint에서 이어 간 학습이 끊지 않은 10 epoch 학습과 같은지 parameter와 Adam 상태로 비교한다 |
| `sweep.py` | 바꿔 보기 | learning rate, batch 크기, hidden 크기, dropout을 하나씩 바꿔 seed 0~2의 validation accuracy와 처리량을 출력한다. test는 재지 않는다. 끝에 CPU와 MPS(있을 때만)의 epoch당 시간을 비교한다 |

저장소 맨 위에서 실행한다. 처음 실행할 때 Hugging Face Hub에서 MNIST Parquet 파일(약 18MB)을 받아 `~/.cache/huggingface`에 캐시한다. 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다.

```bash
book/code/.venv/bin/python book/code/part04/04-11-build-training-loop/data.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part04/04-11-build-training-loop/train.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part04/04-11-build-training-loop/resume.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part04/04-11-build-training-loop/sweep.py
```

`train.py`는 checkpoint를 임시 폴더에 쓰고 끝나면 지운다. 남기려면 `--out 폴더`를 준다. `--json 파일`을 주면 장의 그림에 쓴 값(seed 0의 epoch별 기록, class별 recall, 숫자 표본)을 그 파일에 쓴다. `resume.py`도 checkpoint를 임시 폴더에 쓴다. 이 폴더에는 실행 결과 파일을 남기지 않는다.

설정은 실행 전에 정해 두었다. 데이터와 초기값은 seed를 준 생성기에서만 나오고, `DataLoader`는 `generator`를 받으며 `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄(시간과 처리량)을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0, Pillow 13.0.0에서 캐시가 있을 때 `data.py`는 약 5초, `train.py`는 약 50초, `resume.py`는 약 1분 40초, `sweep.py`는 약 2분 30초 걸린다.

MNIST는 Hugging Face의 dataset card가 라이선스를 MIT로 표시한다. 원 배포처의 이용 조건은 확인하지 못했다.
