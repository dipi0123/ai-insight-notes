# 5.3 recurrent neural network(RNN)과 sequence: 예제 코드

[5.3장](../../../part05-architectures/05-03-rnn.md)의 실험 코드다. PyTorch만 쓰고, 데이터는 모두 코드 안에서 seed로 만드는 무작위 token 열이다. 내려받는 파일은 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `cells.py` | §2.5, §5.3, §5.5 | RNN·LSTM·GRU 한 layer를 tensor 연산으로 짜서 `nn.RNN`·`nn.LSTM`·`nn.GRU`(입력 16, hidden 32, `batch_first=True`)와 같은 weight·같은 입력 `(4, 7, 16)`에서 `output`·`h_n`·`c_n`의 최대 절대 차이를 내고, 세 layer의 parameter 이름·shape·개수를 출력한다 |
| `grad_time.py` | §4.2, §5.4 | 학습 전 모델(RNN, 기본 초기화의 LSTM, forget gate bias 합을 1로 둔 LSTM)에 길이 50인 무작위 token 열 64개를 넣고, 마지막 출력의 loss를 time step t의 입력 embedding으로 미분한 norm을 seed 0~4에서 잰다. RNN은 `weight_hh_l0`의 가장 큰 singular value도 낸다 |
| `memory_task.py` | §5.6 | 첫 token 기억 task. RNN과 LSTM(forget gate bias 합 1)을 길이 T ∈ {5, 15, 20}, seed 0~4로 학습해(Adam lr 0.003, batch 64, 5,000 step, gradient norm clipping 1.0) seed 99의 test 2,000개에서 accuracy·loss와, 학습 batch loss가 0.1 아래로 처음 내려간 step을 낸다 |

모델은 `grad_time.py`와 `memory_task.py`가 같다. `nn.Embedding(8, 16)` → `nn.RNN` 또는 `nn.LSTM`(hidden 32) → 마지막 time step의 출력에 `nn.Linear(32, 8)`이고, 정답은 첫 token이다. 두 파일이 서로 import하지 않도록 모델 정의를 각 파일에 두었다.

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-03-rnn/cells.py
book/code/.venv/bin/python book/code/part05/05-03-rnn/grad_time.py
book/code/.venv/bin/python book/code/part05/05-03-rnn/memory_task.py
```

`grad_time.py`와 `memory_task.py`에 `--json 파일`을 주면 장의 그림에 쓴 값(모델마다 time step별 log10 norm의 seed 평균, 조건·seed마다 test accuracy)을 그 파일에 쓴다.

설정은 실험 전에 정해 두었다. 출력의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 초기값은 `torch.manual_seed`로, 데이터는 seed를 준 `torch.Generator`로만 만들고 `DataLoader`를 쓰지 않으므로, 같은 환경이면 출력이 매번 같다. 걸린 시간은 실행마다 다르다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `cells.py`와 `grad_time.py`는 몇 초, `memory_task.py`는 30회 학습에 2~3분이 걸린다.
