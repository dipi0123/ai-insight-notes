# 7.3 decoding: 예제 코드

[7.3장](../../../part07-language-models/07-03-decoding.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 손 계산 트리, sampler 대조, beam search 대조, 방법 여섯의 비교 실험, 그림 스크립트가 있다. PyTorch와 transformers만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `toy_tree.py` | §2·§3 | 손으로 지은 2단계 트리 둘에서 greedy(beam 폭 1), beam 폭 2, 모든 열을 센 최댓값을 비교한다. 트리 1은 greedy가 놓치고 beam 폭 2가 찾는 예, 트리 2는 beam 폭 2도 놓치는 예다. 모델 없이 표준 라이브러리만 쓴다 |
| `samplers.py` | §4·§5 | 직접 짠 temperature·top-k·top-p 필터를 transformers의 `TemperatureLogitsWarper`·`TopKLogitsWarper`·`TopPLogitsWarper`와 대조한다. (a) 6-token 분포, (b) SmolLM2의 실제 다음 token 분포(prompt 다섯), (c) seed 5에서 직접 짠 sampling 루프와 `generate(do_sample=True)`의 token 열 |
| `beam.py` | §3 | 직접 짠 beam search(폭 4)를 `generate(num_beams=4)`의 표준 설정(`early_stopping="never"`, `length_penalty=0.0`)·기본 설정과 대조하고, prompt 다섯에서 greedy와 beam 4의 응답 log 확률(새 token 20개)을 비교한다 |
| `compare_methods.py` | §6 | prompt 다섯 × 방법 여섯(greedy, beam 4, τ 0.7, τ 1.0, top-k 50, top-p 0.9) × seed 5~9로 새 token 64개를 만들고 rep-4·distinct-2·응답 token당 평균 log 확률을 잰다(H1·H2). `--json 파일`을 주면 그림용 값을 쓴다 |
| `make_svg.py` | §3·§5·§6 | `07-03-tree.svg`와 `07-03-truncation.svg`를 그리고, 위 JSON으로 `07-03-scatter.svg`를 쓴다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part07/07-03-decoding/toy_tree.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-03-decoding/samplers.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-03-decoding/beam.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-03-decoding/compare_methods.py --json /tmp/compare.json
book/code/.venv/bin/python book/code/part07/07-03-decoding/make_svg.py /tmp/compare.json /tmp
```

**SmolLM2.** `toy_tree.py`와 `make_svg.py`를 뺀 스크립트는 [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`을 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로, float32로 읽고 attention 구현은 `sdpa`로 둔다. 캐시가 없으면 `HF_HUB_OFFLINE=1`을 빼고 한 번 돌려 파일을 받는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다.

**데이터.** 새로 받는 데이터가 없다. 트리와 6-token 분포는 손 계산용으로 직접 지은 값이고, prompt 다섯은 코드 안에 직접 쓴 영어 문장이다. 결과는 135M 영어 base 모델과 이 prompt 다섯의 것이다.

**설정과 seed.** `compare_methods.py`의 조건과 가설은 실행 전에 정했다. sampling은 생성마다 `torch.manual_seed(seed)`를 부르고, 확인 seed는 5~9다(`--seeds`로 바꿀 수 있다). `generate`는 `do_sample=True`에서 `top_k`를 주지 않으면 50을 쓰므로, 자르지 않는 조건에는 `top_k=0`을 준다. 모든 조건이 `min_new_tokens = max_new_tokens = 64`라 EOS는 64 token 전에 막힌다. 응답의 log 확률은 원래 모델 분포(τ = 1, 자르지 않음)로 매긴다.

**재현.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개에서 모든 스크립트를 새 프로세스로 두 번 돌려 출력이 같았다. `compare_methods.py`가 쓴 JSON도 두 번이 같았다. 다른 기계나 다른 버전에서는 같은 seed라도 sampling 결과가 다를 수 있다. 캐시가 있을 때 `compare_methods.py`는 약 1분 20초, `beam.py`는 약 10초, `samplers.py`는 약 10초, 나머지는 1초 안쪽 걸린다. 결과 파일·weight·cache는 저장하지 않는다.
