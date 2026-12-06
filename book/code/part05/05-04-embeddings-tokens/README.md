# 5.4 embedding과 token: 예제 코드

[5.4장](../../../part05-architectures/05-04-embeddings-tokens.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 실물 embedding의 이웃·투영과 작은 학습 실험이 있다. PyTorch와 Hugging Face 라이브러리(transformers, safetensors, huggingface_hub)만 쓴다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `nbr_projection.py` | §4 | SmolLM2-135M의 input embedding에서 " Monday"·" seven"·" Paris"·" king"의 cosine similarity 이웃 10개를 출력한다. 요일·수·도시·왕족 단어 16개의 행을 길이 1로 맞추고 평균을 뺀 뒤 `torch.linalg.svd`의 앞 두 성분으로 투영한다. `--json 파일`을 주면 투영 좌표를 쓴다 |
| `group_embedding.py` | §5 | token 24개를 group 4개로 나누고 다음 token의 group이 앞 token의 group으로 정해지는 합성 열을 만든다. embedding(24, 8)과 linear(8, 24)를 300 step 학습하기 전후의 group 안·밖 평균 cosine similarity, 첫 step의 embedding gradient끼리의 cosine, 데이터가 허락하는 가장 작은 loss를 seed 0~4로 잰다. `--json 파일`을 주면 seed 0의 cosine matrix를 쓴다 |

저장소 맨 위에서 실행한다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part05/05-04-embeddings-tokens/nbr_projection.py
book/code/.venv/bin/python book/code/part05/05-04-embeddings-tokens/group_embedding.py
```

`nbr_projection.py`는 [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`을 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로 읽는다. weight 파일 전체를 모델로 불러오지 않고 `safe_open`으로 embedding tensor 하나만 꺼내 float32로 바꾼다. 캐시가 없으면 처음 실행할 때 `model.safetensors`(약 270MB)와 tokenizer 파일을 받아 `~/.cache/huggingface`에 두고, 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다. `group_embedding.py`는 코드가 seed로 만드는 데이터만 쓰고 내려받기가 없다.

설정은 실행 전에 정해 두었다. 데이터와 초기값은 seed를 준 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1에서 캐시가 있을 때 `nbr_projection.py`는 약 2초, `group_embedding.py`는 약 3초 걸린다.
