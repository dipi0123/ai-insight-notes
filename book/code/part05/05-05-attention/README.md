# 5.5 attention: 예제 코드

[5.5장](../../../part05-architectures/05-05-attention.md)의 실험 코드다. PyTorch만 쓰고, 데이터는 모두 코드 안에서 seed로 만드는 무작위 tensor다. 내려받는 파일은 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `scaling.py` | §3.2 | 성분이 평균 0, standard deviation 1인 normal distribution을 따르는 query 하나와 key 16개의 쌍 512개를 뽑아, $d_k$ ∈ {16, 64, 256, 1024}마다 score를 $\sqrt{d_k}$로 나누지 않을 때와 나눌 때 가장 큰 attention weight의 평균과 score에 대한 gradient norm의 평균을 seed 0~4에서 잰다. gradient는 loss = sum(a * g)로 구하고, g는 seed마다 정한 같은 분포의 난수다 |
| `length_time.py` | §7.3 | $D = 512$, head 8개, batch 1에서 길이 $T$ ∈ {256, 512, 1024, 2048, 4096}마다 projection 넷(`nn.Linear(512, 512)`), 직접 구현한 attention 핵심(score, softmax, 가중합), `F.scaled_dot_product_attention`의 CPU 시간을 재고, 직접 구현이 만든 score tensor의 바이트를 $4BhT^2$와 대조한다. 마지막에 $T$가 두 배일 때 시간 비의 $\log_2$, 곧 두 축이 log 눈금인 그래프의 slope를 낸다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-05-attention/scaling.py
book/code/.venv/bin/python book/code/part05/05-05-attention/length_time.py
```

두 파일 모두 `--json 파일`을 주면 결과(조건·seed마다의 값, 길이마다의 시간과 바이트)를 그 파일에 쓴다. 장의 그림 `05-05-length.svg`는 `length_time.py`의 JSON으로 그렸다.

설정은 실험 전에 정해 두었다. `scaling.py`의 standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다). 무작위 값은 `torch.manual_seed`와 seed를 준 `torch.Generator`로만 만들므로, `scaling.py`는 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다.

`length_time.py`의 시간은 실행마다, 기계마다 다르다. 길이마다 세 번 먼저 돌린 뒤(warm-up) 여러 번 재어 중앙값을 내지만, 다른 프로그램이 CPU를 쓰는 동안에는 값이 튄다. 장에서 같은 스크립트를 세 번 돌렸을 때 한 번은 projection 넷의 $T = 4096$ 시간이 다른 두 번보다 1.5배쯤 길었다. 비교할 것은 시간 값이 아니라 $T$가 두 배일 때의 배율이다. score 바이트는 언제나 $4BhT^2$와 같다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `scaling.py`는 1초 안팎, `length_time.py`는 몇 초가 걸린다. $T = 4096$의 score 하나가 512 MiB이므로 메모리가 1 GiB 넘게 남아 있는 기계에서 돌린다.
