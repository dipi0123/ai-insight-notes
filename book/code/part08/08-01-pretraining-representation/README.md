# 8.1 pre-training과 representation learning: 예제 코드

[8.1장](../../../part08-pretraining/08-01-pretraining-representation.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 SmolLM2-135M의 사전학습 weight와 같은 구조의 무작위 초기화를 layer별 linear probe로 비교하는 두 실험이 있다. inference만 하므로 CPU에서 돈다. PyTorch·transformers·numpy만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `probe.py` | §3·§4·§5 | 두 실험이 함께 쓰는 부품. 사전학습 weight(`from_pretrained`)와 무작위 초기화(`torch.manual_seed` 뒤 `from_config`)를 만들고, `hidden_states`의 layer 0, 3, …, 30을 모으고, 학습 쪽 통계로 standardize한 뒤 linear layer 하나를 Adam(lr 1e-2, weight decay 1e-3, full batch 300 step)으로 학습한다 |
| `probe_tokens.py` | §4.2 | 실험 E1. 부마다 128-token 조각 200개, 조각마다 위치 8개의 vector에서 현재·이전·다음 token(가장 잦은 30개)을 linear probe로 맞힌다. seed 5~9, majority 기준선과 함께 적고 가설 H1~H3을 판정한다. `--json 파일`로 그림용 값을 쓴다 |
| `probe_shuffle.py` | §5.2 | 실험 E2. 64-token 조각 800개와 token 순서를 섞은 판을 위치 평균한 vector로 가른다. 학습 쌍 4·16·64·400개, seed 5~9. 가설 H4·H5를 판정하고, layer 0의 위치 평균이 원래 판과 섞은 판에서 같은지(C) 코드로 단언한다 |
| `corpus.py` | §4.2·§5.2 | 글 데이터. 커밋 `3e429bd`의 1~7부 57장 원고를 git 이력에서 읽고 sha256을 대조한다 |
| `make_svg.py` | §4.2 | `probe_tokens.py --json`의 값으로 `08-01-probe-layers.svg`를 쓴다(matplotlib 없이) |

저장소 맨 위에서 실행한다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part08/08-01-pretraining-representation/probe_tokens.py --json /tmp/e1.json
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part08/08-01-pretraining-representation/probe_shuffle.py
book/code/.venv/bin/python book/code/part08/08-01-pretraining-representation/make_svg.py /tmp/e1.json /tmp
```

**준비물.** CPU 하나로 돈다. 다섯 seed를 모두 돌리기 전에 E2를 seed 하나로 먼저 확인한다. 이 명령은 약 1분 걸린다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part08/08-01-pretraining-representation/probe_shuffle.py --seeds 5
```

다섯 seed 전체는 `probe_tokens.py`가 7~13분, `probe_shuffle.py`가 4~6분 걸렸다(두 실행에서 각각 758.9초·422.3초, 344.4초·239.0초). 프로세스의 최대 메모리(`ru_maxrss`)는 `probe_tokens.py`가 3.14GB·2.94GB, `probe_shuffle.py`가 1.76GB·1.62GB였다(1GB = $2^{30}$ byte). `probe_tokens.py`는 seed마다 1,400 × 128 token을 두 모델에 넣고 layer 11곳의 고른 위치 vector만 남긴다.

**SmolLM2.** `probe.py`와 그것을 쓰는 `probe_tokens.py`·`probe_shuffle.py`는 [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`을 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로, float32로 읽는다. attention 구현은 `sdpa`다. 캐시가 없으면 `HF_HUB_OFFLINE=1`을 빼고 한 번 돌려 파일을 받는다. 무작위 초기화는 같은 config로 `from_config`를 불러 만들므로 weight 파일을 읽지 않는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다. model card는 이 모델이 주로 영어를 이해하고 생성한다고 적는다.

**글 데이터.** `corpus.py`는 저장소의 git 이력에서 커밋 `3e429bd`의 `book/part01`~`part07` 장 파일 57개를 경로 이름 순으로 읽는다. 이어 붙인 글은 2,297,403자, 3,447,256 byte이고 sha256 `82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e`와 다르면 멈춘다. 그래서 `git clone`한 저장소 안에서만 돈다. GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. shallow clone이라 커밋이 없으면 `git fetch --unshallow`로 이력을 받는다. 다음 명령으로 장 수와 글자 수, sha256을 볼 수 있다.

```bash
book/code/.venv/bin/python book/code/part08/08-01-pretraining-representation/corpus.py
```

한국어 본문에 영어 용어·코드·수식이 섞인 이 책 자신의 기술 문서다. 평가 대상이 아니라 probe에 넣을 입력의 재료로만 쓴다. E1은 부마다 SmolLM2 tokenizer로 바꿔 128-token 조각으로 자르고(1부 859개 ~ 6부 3,824개), E2는 57장을 한 줄로 이어 64-token 조각 35,263개로 자른다. 가설의 문턱은 seed 0·1의 시험 실행에서 정했고, 확인 실행은 seed 5~9만 쓴다.

**재현.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, CPU thread 6개에서 두 스크립트를 새 프로세스로 두 번 돌려, 시간 줄과 최대 메모리 줄을 빼면 출력이 같았다. `probe_tokens.py`가 쓴 JSON과 `make_svg.py`가 그린 SVG도 두 번이 같았다. 다른 CPU나 라이브러리 버전에서는 정확도의 마지막 자리가 다를 수 있다. 시간은 기계와 그때의 부하에 따라 달라진다. 결과 파일·weight·cache는 저장하지 않는다.
