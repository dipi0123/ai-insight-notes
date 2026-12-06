# 5.6 Transformer block: 예제 코드

[5.6장](../../../part05-architectures/05-06-transformer.md)의 실험 코드다. PyTorch만 쓰고, 데이터는 모두 코드 안에서 seed로 만드는 무작위 tensor다. 내려받는 파일은 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `grad_norm.py` | §4.4 | `nn.TransformerEncoderLayer` 12개(`D` 64, head 4개, $d_{\text{ff}}$ 256, dropout 0)를 post-norm(`norm_first=False`)과 pre-norm(`norm_first=True`, 마지막 `nn.LayerNorm` 하나 더)으로 같은 seed에서 만들고, 무작위 입력 `(32, 16, 64)`와 class 10개의 무작위 label로 cross-entropy를 한 번 backward한다. layer마다 FFN `linear1.weight`·`linear2.weight`의 gradient Frobenius norm과 block 출력의 위치별 L2 norm 평균을 seed 0~4에서 잰다. 학습은 하지 않는다 |
| `positions.py` | §5.1·§5.2 | 위치 정보가 없는 block, sinusoidal positional encoding을 더한 block, causal mask를 건 block에서 입력의 순서를 바꾼 결과와 출력의 순서를 바꾼 결과의 최대 차이를 seed 0~4에서 잰다. `D` 512, 위치 2,048개의 sinusoidal 표에서 offset $k$ ∈ {1, 10, 100}을 차원 쌍마다의 2×2 회전으로 만든 값과 표의 최대 차이, 파장의 최소·최대도 낸다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-06-transformer/grad_norm.py
book/code/.venv/bin/python book/code/part05/05-06-transformer/positions.py
```

두 파일 모두 `--json 파일`을 주면 결과(seed마다의 값)를 그 파일에 쓴다. 장의 그림 `05-06-grad-norm.svg`는 `grad_norm.py`의 JSON으로 그렸다.

설정과 가설은 실험 전에 정해 두었다. `grad_norm.py`는 마지막 줄에 그 가설 넷(H1~H4)이 다섯 seed 모두에서 맞았는지 True·False로 출력한다. 장에서 돌렸을 때 H1(post-norm에서 layer 12의 `linear2` gradient norm이 layer 1보다 크다)은 False, 나머지 셋은 True였다. standard deviation은 다섯 seed의 값으로 계산한 것이다(`statistics.stdev`, seed 수 − 1로 나눈다).

`nn.TransformerEncoder`는 넘겨준 layer를 복사해 쌓으므로 모든 layer가 같은 초기값에서 시작한다. `grad_norm.py`는 layer마다 다른 초기값을 주려고 `nn.ModuleList`에 layer를 하나씩 따로 만들어 넣는다. 무작위 값은 `torch.manual_seed`와 seed를 준 `torch.Generator`로만 만들므로 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 두 파일 모두 몇 초 안에 끝난다.
