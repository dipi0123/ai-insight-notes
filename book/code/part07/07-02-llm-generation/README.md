# 7.2 LLM이 글을 만드는 과정: 예제 코드

[7.2장](../../../part07-language-models/07-02-llm-generation.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 생성 루프·KV cache·copy task를 재는 스크립트가 있다. PyTorch와 transformers만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `generate_loop.py` | §2 | prompt 셋마다 cache 없이 step마다 열 전체를 넣는 greedy 루프(EOS면 멈춤)와 `generate(do_sample=False, max_new_tokens=64)`의 token 열을 `torch.equal`로 비교한다. 길이가 다른 prompt 둘을 EOS로 padding해 한 batch로 16 token을 만들고, 왼쪽·오른쪽 padding 각각을 prompt 하나씩 만든 결과와 비교한다 |
| `kv_cache_scratch.py` | §4.2 | 5.8장과 같은 꼴의 작은 decoder-only 모델(block 2개, $D = 32$, head 4개, $V = 50$)을 무작위 weight(seed 5)로 짜고 dict cache를 붙인다. cache 유무의 logits 차이, greedy 20 token 열, 위치 번호를 0으로 다시 매긴 경우를 비교한다 |
| `kv_cache_smollm2.py` | §3.4·§4.3·§4.4 | SmolLM2에서 (가) cache 없음, (나) 직접 짠 `DynamicCache` 루프, (다) `generate`를 prompt 길이 64·512·2,048, 새 token 32개로 비교한다. 세 열이 같은지(H1), step마다 (가)·(나) logits 최대 차이와 1·2위 logit 차이, 시간(세 번의 중앙값)과 (가)/(나) 배율(H2), prefill 시간과 decode step 평균을 적는다. cache의 `nbytes`를 식과 비교하고 8,192 token을 prefill해 확인한다. `--json 파일`을 주면 그림용 값을 쓴다 |
| `exposure_copy.py` | §5.3 | 단어 32개 목록에서 seed마다 뽑은 40단어를 옮겨 쓰게 하고, 첫 오류 뒤 위치에서 정답 접두사(ㄱ)와 자기 접두사(ㄴ)의 다음 token 정확도를 비교한다(H3). 첫 오류의 종류와 한 칸 어긋나게 맞춘 일치율도 센다. `--json 파일`을 주면 그림용 값을 쓴다 |
| `make_svg.py` | §3·§5 | `07-02-cache-steps.svg`를 그리고, 위 두 JSON으로 `07-02-time.svg`와 `07-02-copy.svg`를 쓴다 |

저장소 맨 위에서 실행한다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-02-llm-generation/generate_loop.py
book/code/.venv/bin/python book/code/part07/07-02-llm-generation/kv_cache_scratch.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-02-llm-generation/kv_cache_smollm2.py --json /tmp/kv.json
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-02-llm-generation/exposure_copy.py --json /tmp/copy.json
book/code/.venv/bin/python book/code/part07/07-02-llm-generation/make_svg.py /tmp/kv.json /tmp/copy.json /tmp
```

**SmolLM2.** `kv_cache_scratch.py`와 `make_svg.py`를 뺀 스크립트는 [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`을 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로, float32로 읽는다. attention 구현은 transformers의 기본값인 `sdpa`였다. 캐시가 없으면 `HF_HUB_OFFLINE=1`을 빼고 한 번 돌려 파일을 받는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다.

**데이터.** 새로 받는 데이터가 없다. `kv_cache_smollm2.py`의 prompt는 seed 5로 뽑은 무작위 token 열(id 17~49151, added token 17개를 뺀다)이라 글로서의 뜻이 없다. 시간과 token 열의 같음만 본다. `exposure_copy.py`의 단어 목록과 prompt 형식은 코드 안에 있고, 데이터 seed는 5~9다. 결과는 135M base 모델, 이 task, greedy decoding의 것이다.

**재현.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개에서 모든 스크립트를 새 프로세스로 두 번 돌려, 시간 줄을 빼면 출력이 같았다. `exposure_copy.py`가 쓴 JSON도 두 번이 같았다. 시간은 기계와 그때의 부하에 따라 달라지므로 값보다 배율로 읽는다. 둘째 실행의 (가)/(나) 배율은 prompt 길이 64·512·2,048에서 세 번 각각 4.0·3.9·4.0, 9.2·9.3·9.2, 18.5·19.0·19.1이었고, H1과 H2는 첫 실행처럼 성립했다. 캐시가 있을 때 `kv_cache_smollm2.py`는 약 1분 30초, `exposure_copy.py`는 약 50초, `generate_loop.py`는 약 10초, `kv_cache_scratch.py`는 1초 안쪽 걸린다. 결과 파일·weight·cache는 저장하지 않는다.
