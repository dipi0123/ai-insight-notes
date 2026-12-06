# 5.8 직접 만들기: 예제 코드

[5.8장](../../../part05-architectures/05-08-build-transformer.md)의 decoder-only Transformer 코드다. PyTorch만 쓰고, 데이터는 코드가 seed로 만드는 숫자 열이다. 내려받는 파일은 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `model.py` | §2~§5 | `nn.Linear`·`nn.Embedding`·`nn.LayerNorm`과 tensor 연산만으로 짠 모델. `CausalSelfAttention`(Q·K·V를 `nn.Linear(D, 3D)` 하나로, causal mask), `FFN`(GELU), pre-norm `Block`, `TinyTransformer`(token embedding + 위치 표, block $L$개, 마지막 LayerNorm, 출력 linear), KV cache 없는 `greedy`. 학습 코드와 떨어져 있어 다른 장이 복사해 쓸 수 있다 |
| `checks.py` | §3~§5 | 학습 전 확인. C1 attention과 `F.scaled_dot_product_attention(is_causal=True)`의 최대 차이, C2 뒤 위치를 바꿨을 때 앞 위치 logit의 최대 차이, C3 block과 weight를 복사한 `nn.TransformerEncoderLayer(norm_first=True, activation="gelu", dropout=0.0, batch_first=True)`의 최대 차이(`src_mask`로 causal mask, `torch.no_grad()`와 gradient를 켠 경우), parameter 손 계산과 `numel`, 학습 전 첫 loss |
| `train.py` | §1, §6, 실행 결과, 바꿔 보기 | 숫자 열 뒤집기(숫자 8개 + 구분 token + 거꾸로 쓴 8개)를 세 조건 (가) 위치 정보 있음, (나) 위치 정보 없음, (다) attention 없음으로 seed 0~4마다 학습한다(AdamW learning rate 0.003, batch 64, 1,500 step). test 2,000개(seed 99)에서 test loss, token accuracy, greedy sequence accuracy, 첫 layer의 거울 위치 비율을 출력하고, 실행 전에 정한 가설 H1·H2의 판정을 출력한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part05/05-08-build-transformer/checks.py
book/code/.venv/bin/python book/code/part05/05-08-build-transformer/train.py
```

`train.py`는 다음 인자를 받는다. 장의 「바꿔 보기」에서 쓴다.

| 인자 | 뜻 |
|---|---|
| `--conditions 가나다`, `--seeds 0 1 2 3 4`, `--steps 1500` | 돌릴 조건, seed, step 수 |
| `--pos learned` · `sinusoidal` · `none` | 조건 (가)·(다)의 위치 정보 |
| `--no-causal` | attention의 causal mask를 뺀다 |
| `--post-norm` | LayerNorm을 덧셈 뒤로 옮기고 마지막 LayerNorm을 뺀다 |
| `--D`, `--h`, `--L` | 모델 차원, head 수, block 수. FFN 안쪽 크기는 `4D` |
| `--N`, `--max-len` | 숫자 개수와 위치 표의 행 수(주지 않으면 입력 길이 `2N`) |
| `--task copy` | 거꾸로 쓰지 않고 그대로 베낀다 |
| `--no-repeat` | 숫자 `N`개를 서로 다르게 뽑는다 |
| `--device mps` | macOS의 MPS에서 학습한다 |
| `--json 파일` | 그림에 쓴 값(step마다의 train loss, (가) 첫 seed 첫 layer의 평균 attention weight `attn_map_seed0`)을 그 파일에 쓴다 |

설정과 가설은 실행 전에 정해 두었다. 무작위 값은 `torch.manual_seed`(모델 초기값)와 seed를 준 `torch.Generator`(학습 batch, test)로만 만들므로 같은 환경이면 「시간」이 들어간 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `checks.py`는 약 0.5초, `train.py`는 약 2분 걸린다. 학습 한 번은 (가)·(나)가 약 10초, (다)가 약 3초다.
