# 7.5 현대 LLM의 구조 변형: 예제 코드

[7.5장](../../../part07-language-models/07-05-modern-llm-architecture.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 SmolLM2 layer의 손 재현, RoPE·GQA·MoE의 확인, 긴 문맥 실험 스크립트가 있다. PyTorch와 transformers만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `layer_by_hand.py` | §1.2 | SmolLM2의 weight만 꺼내 RMSNorm·RoPE·key·value head를 나눠 쓰는 attention·SwiGLU를 직접 짠 함수로 계산한다. layer 0의 출력을 `hidden_states[1]`과, layer 30개와 마지막 norm·LM head를 지난 logits를 모델 출력과 비교한다. 같은 모델의 `eager`와 `sdpa` 구현 차이도 적는다 |
| `rope.py` | §4 | seed 5~9로 위치 쌍 (3, 0)·(10, 7)·(100, 97)·(5000, 4997)의 점수를 비교하고, 앞뒤 절반 쌍과 이웃 쌍 두 꼴이 차원 순서만 다른 같은 회전인지 본다. 직접 만든 cos·sin을 `LlamaRotaryEmbedding`과 비교하고, 밑 10000·100000의 파장과 설치된 transformers에서 `rope_interleaved`가 나오는 횟수를 적는다 |
| `gqa.py` | §5 | seed 5~9, query head 9개, key·value head 9·3·1개로 (a) `repeat_interleave` 뒤 SDPA, (b) `enable_gqa=True`, (c) query를 묶음으로 나눈 직접 곱을 비교한다. SmolLM2의 float32 KV cache 크기를 token 하나와 8,192 token으로 센다 |
| `moe.py` | §6 | expert 8개, token마다 2개, SwiGLU expert의 작은 MoE layer를 token별 반복문·expert별 묶음·dense 가중합으로 계산해 비교한다(seed 5~9). expert별 token 수, Switch Transformer 꼴의 $E \cdot \sum_i f_i P_i$, parameter·곱셈 수, Mixtral 표 1 값의 전체·active parameter를 센다 |
| `long_context.py` | §7.3 | SmolLM2에 16,384 token을 (가) 그대로, (나) dynamic RoPE scaling, (다) linear RoPE scaling, (라) 8,192씩 두 번으로 넣어 위치별 token당 NLL을 잰다. 가설 H1·H2와 측정 M1·M2를 판정해 적는다. `--segments`로 구간을, `--json 파일`로 그림용 값을 쓴다 |
| `corpus.py` | §7.3 | 글 데이터. 7.1장 폴더의 `corpus.py`와 같은 파일이다 |
| `make_svg.py` | §1·§4·§7 | `07-05-blocks.svg`·`07-05-rope.svg`를 그리고, `long_context.py`가 쓴 JSON으로 `07-05-nll.svg`를 쓴다 |

저장소 맨 위에서 실행한다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/layer_by_hand.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/rope.py
book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/gqa.py
book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/moe.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/long_context.py --json /tmp/long.json
book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/make_svg.py /tmp/long.json /tmp
```

**준비물.** `long_context.py`가 가장 무겁다. 구간 다섯 개를 모두 돌리기 전에 구간 하나로 먼저 확인한다. 이 명령은 약 1분 걸린다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-05-modern-llm-architecture/long_context.py --segments 5
```

다섯 구간 전체는 구간 시간의 합으로 4분 21초와 4분 44초(두 실행), 프로세스의 최대 메모리(`ru_maxrss`)는 3.95GB와 3.79GB였다. 16,384 위치 전체의 logits(약 3.2GB)를 한 번에 만들지 않도록 LM head는 1,024 위치씩 계산한다.

**transformers의 GQA 경로.** 본문 §5.2는 transformers 5.24.1의 `sdpa` 구현이 조건이 맞으면 `enable_gqa=True`로, 아니면 `repeat_kv`로 key·value를 늘려 계산한다고만 적었다. `src/transformers/integrations/sdpa_attention.py`의 조건은 다음과 같다. `num_key_value_groups`가 1보다 클 때, `use_gqa_in_sdpa`가 참이면 `enable_gqa=True`를 넘긴다. 이 함수는 환경 변수 `TRANSFORMERS_SDPA_FORCE_GQA`가 1이면 늘 참이고, tensor가 놓인 device를 보지 않는다. `is_torch_xpu_available()`이 참이면 PyTorch 2.8 이상, `is_torch_mps_available()`이 참이면 2.13 이상인지로 정하고, 그 밖에서만 mask가 없고 key·value의 head 차원이 같으며 256 이하인지를 본다. 거짓이면 query가 token 하나일 때(그리고 `torch.compile`로 추적하는 중이 아닐 때) `pack_gqa`로 query를 key·value head 묶음으로 나누고, 그 밖에는 `repeat_kv`로 key·value를 늘린다. 버전마다 바뀔 수 있는 세부다.

**SmolLM2.** `gqa.py`·`moe.py`·`make_svg.py`를 뺀 스크립트는 [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`을 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로, float32로 읽는다. attention 구현은 `sdpa`다. 캐시가 없으면 `HF_HUB_OFFLINE=1`을 빼고 한 번 돌려 파일을 받는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다.

**글 데이터.** `corpus.py`는 [7.1장 폴더](../07-01-tokenization/README.md)의 것과 같은 파일이고, 저장소의 git 이력에서 커밋 `90c4cfc`의 5부 아홉 장 원고를 읽는다. 그래서 `git clone`한 저장소 안에서만 돈다. GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. shallow clone이라 커밋이 없으면 `git fetch --unshallow`로 이력을 받는다. 두 파일이 같은지는 다음으로 확인한다.

```bash
shasum -a 256 book/code/part07/07-01-tokenization/corpus.py book/code/part07/07-05-modern-llm-architecture/corpus.py
```

SmolLM2 tokenizer로 바꾸면 379,698 token이고, 16,384 token씩 자른 구간 0~22 가운데 5~9를 쓴다. 구간 0은 가설의 기준을 정한 시험 실행에 썼다. 책 자신의 기술 문서이므로 평가 대상이 아니라 긴 입력의 재료다. 결과는 135M base 모델, 이 글, 이 transformers 구현의 RoPE scaling, fine-tuning 없음의 것이다.

**재현.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개에서 모든 스크립트를 새 프로세스로 두 번 돌려, 시간 줄과 `long_context.py`의 최대 메모리 줄을 빼면 출력이 같았다. `long_context.py`가 쓴 JSON과 `make_svg.py`가 그린 SVG도 두 번이 같았다. 캐시가 있을 때 `layer_by_hand.py`는 약 3초, `rope.py`는 약 2초, `gqa.py`와 `moe.py`는 1초 안쪽 걸린다. `long_context.py`는 구간 하나에 네 조건이 46~58초였다. 시간은 기계와 그때의 부하에 따라 달라진다. 결과 파일·weight·cache는 저장하지 않는다.
