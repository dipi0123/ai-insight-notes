# 5.9 그 밖의 구조: 예제 코드

[5.9장](../../../part05-architectures/05-09-other-architectures.md)의 실험 코드다. PyTorch만 쓰고 그래프 라이브러리는 쓰지 않는다. 데이터는 모두 코드 안에서 seed로 만드는 합성 graph와 무작위 tensor다. 내려받는 파일은 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `gcn_vs_mlp.py` | §3.2 | seed 0~4마다 stochastic block model graph(node 200개, class 2개를 100개씩, 같은 class 쌍 0.05·다른 class 쌍 0.005로 잇는다)와 16차원 feature(class 평균 + standard normal noise)를 만들고, class마다 20개씩 학습 node 40개로 2층 GCN과 2층 MLP(hidden 16, ReLU, bias 없음, 같은 초기 weight)를 Adam(learning rate 0.01)으로 200 step full batch 학습해 test node 160개의 accuracy를 낸다. seed마다 edge 수, 고립 node 수, 연결 성분 수, 가장 큰 성분의 크기도 낸다 |
| `oversmoothing.py` | §3.3 | 같은 graph에서 layer를 1~32개 쌓을 때 가장 큰 연결 성분 안 node 쌍의 평균 cosine similarity를 잰다. (가) 학습 전 GCN, (나) 같은 weight에서 $\hat{\mathbf{A}}$만 뺀 MLP, (다) weight와 ReLU 없이 $\hat{\mathbf{A}}$만 거듭 곱한 $\hat{\mathbf{A}}^\ell\mathbf{X}$ 세 가지를 같은 class 쌍·다른 class 쌍으로도 나눠 잰다 |
| `ssm_check.py` | §6·§7 | 대각 LTI SSM($N = 4$, ZOH)에서 recurrence, kernel을 만든 직접 convolution(`F.conv1d`), FFT convolution(`n = 2T`)이 같은지 seed 0~4, $T = 32$·1024에서 재고, zero-padding 없이(`n = T`) FFT하면 얼마나 다른지 잰다. selective SSM($T = 6$)의 반복문 scan을 계수 matrix $\mathbf{M}$으로 쓴 것과 대조하고, 간격 1인 계수가 위치마다 다른지 LTI와 비교한다 |
| `length_time.py` | §8.2 | channel 64, state 16인 LTI SSM의 recurrence(Python 반복문)와 FFT convolution, 크기 64인 causal attention 핵심의 CPU 시간을 길이 $T$ ∈ {256, 512, 1024, 2048, 4096}마다 같은 실행에서 잰다. 생성 한 step(recurrence 한 step, query 하나의 attention)의 시간도 잰다. 마지막에 $T$가 두 배일 때 시간 비의 $\log_2$(slope)를 낸다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-09-other-architectures/gcn_vs_mlp.py
book/code/.venv/bin/python book/code/part05/05-09-other-architectures/oversmoothing.py
book/code/.venv/bin/python book/code/part05/05-09-other-architectures/ssm_check.py
book/code/.venv/bin/python book/code/part05/05-09-other-architectures/length_time.py
```

`gcn_vs_mlp.py`·`oversmoothing.py`·`length_time.py`는 `--json 파일`을 주면 결과(seed마다의 값, layer마다의 곡선, 길이마다의 시간)를 그 파일에 쓴다. 장의 그림 `05-09-oversmoothing.svg`는 `oversmoothing.py`의 JSON으로, `05-09-length.svg`는 `length_time.py`의 JSON으로 그렸다. 두 graph 스크립트의 graph 생성 함수는 같아서, 같은 seed면 같은 graph를 만든다. 스크립트끼리 import하지 않으므로 함수가 두 파일에 따로 있다.

설정과 가설은 실험 전에 정해 두었다. 무작위 값은 seed를 준 `torch.Generator`와 `torch.manual_seed`로만 만들므로, `gcn_vs_mlp.py`·`oversmoothing.py`·`ssm_check.py`는 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. `oversmoothing.py`의 cosine은 float32로 계산한 표현을 float64로 바꿔 행마다 자기 norm으로 나눈 뒤 잰다. 깊은 layer에서 표현의 크기가 $10^{-11}$ 아래로 작아져도 방향은 그대로 잴 수 있게 하려는 것이다.

`length_time.py`의 시간은 실행마다, 기계마다 다르다. 길이마다 세 번 먼저 돌린 뒤(warm-up) 여러 번 재어 중앙값을 내지만, 다른 프로그램이 CPU를 쓰는 동안에는 값이 튄다. 비교할 것은 시간 값이 아니라 $T$가 두 배일 때의 배율이다. recurrence는 Python 반복문이라 step마다 드는 고정 비용이 시간의 대부분이다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 네 스크립트는 합쳐서 5초 안팎이 걸린다. $T = 4096$의 attention score 하나가 64 MiB이므로 메모리가 넉넉하지 않은 기계에서도 돈다.
