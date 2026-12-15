# 7.4 language model의 평가: 예제 코드

[7.4장](../../../part07-language-models/07-04-language-model-evaluation.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 Markov 원천 확인, 책 원고의 perplexity 측정, BLEU·ROUGE 직접 구현, 객관식 채점 비교, 그림 스크립트가 있다. PyTorch·NumPy·transformers만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `corpus.py` | §3 | 커밋 `90c4cfc`의 5부 아홉 장 원고(`book/part05-architectures/*.md`)를 `git show`로 읽어 경로 이름 순으로 이어 붙인다. 이어 붙인 글의 sha256이 기록 값과 다르면 멈춘다. 7.1장 폴더의 `corpus.py`와 같은 파일이다 |
| `markov.py` | §2 | 기호 8개의 1차 Markov chain을 seed마다 새로 만들고(전이 행렬 행마다 Dirichlet 농도 1.0), 참 모델·bigram(add-1)·unigram(add-1)·uniform의 perplexity를 exp(entropy rate)와 비교한다(H1·H2). 표준오차는 평가 NLL을 40묶음으로 나눈 batch means다 |
| `perplexity.py` | §3 | SmolLM2-135M으로 원고 전체를 window 256, window 1,024, window 1,024 stride 256에서 잰다. 설정마다 token별 NLL을 한 번 기록하고 한국어·영어·나머지 token으로 나눠 token당 perplexity와 bits per byte를 낸다(H3). `--chapter`는 05-04장 한 장만 잰다 |
| `bleu_rouge.py` | §4 | corpus BLEU(clip, brevity penalty), 문장 BLEU의 smoothing 1, ROUGE-N, ROUGE-L을 원 논문의 식대로 구현하고 손 계산 예와 단어 나누는 규칙·참조 수의 효과를 출력한다 |
| `multiple_choice.py` | §5 | 직접 쓴 영어 객관식 30문항을 세 규칙(log 확률 합, token 수로 나눔, 글자 수로 나눔)과 exact match로 채점하고, 규칙 쌍의 정답률 차이를 paired bootstrap(seed 5, 1,000번)으로 잰다(H4) |
| `make_svg.py` | §2·§3·§5 | 위 세 스크립트의 JSON으로 `07-04-markov.svg`, `07-04-windows.svg`, `07-04-scoring.svg`를 쓴다 |

## 준비물

- 저장소를 `git clone`한 작업 폴더. `corpus.py`가 git 이력에서 원고를 읽으므로 GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. `git clone --depth 1` 같은 shallow clone이면 커밋 `90c4cfc`가 없을 수 있으니 `git fetch --unshallow`로 이력을 받은 뒤 실행한다.
- [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. float32로 읽고 attention 구현은 `sdpa`로 둔다. 캐시가 없으면 `HF_HUB_OFFLINE=1`을 빼고 한 번 돌려 파일을 받는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다.
- 메모리: `perplexity.py`의 최대 메모리(`ru_maxrss`)가 두 번의 실행에서 4.1·4.3 GiB, `multiple_choice.py`가 1.1 GiB였다. 한 번에 4,096 token(window 256이면 창 16개, 1,024이면 4개)의 logits `(B, T, V)`를 float32로 만들기 때문이다. 메모리가 모자라면 `perplexity.py`의 `TOKENS_PER_BATCH`를 줄인다. 묶음 크기가 바뀌면 float 계산 순서가 달라 마지막 자리가 다를 수 있다.
- 시간: Apple M5 Pro CPU(torch thread 6)에서 `perplexity.py`가 약 14~17분, `perplexity.py --chapter`가 약 77초, `multiple_choice.py`가 약 6초, 나머지는 각각 몇 초 안쪽이었다. 장 전체가 20분 안쪽이다. 계산이 거의 모두 forward pass라 느린 기계에서는 그 배율만큼 늘어난다.

저장소 맨 위에서 실행한다. 첫 명령은 환경 확인용으로 한 장만 잰다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/perplexity.py --chapter
book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/corpus.py
shasum -a 256 book/code/part07/07-01-tokenization/corpus.py book/code/part07/07-04-language-model-evaluation/corpus.py
book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/markov.py --json /tmp/markov.json
book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/markov.py --seeds $(seq 100 119)
book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/bleu_rouge.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/multiple_choice.py --json /tmp/mc.json
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/perplexity.py --json /tmp/ppl.json
book/code/.venv/bin/python book/code/part07/07-04-language-model-evaluation/make_svg.py /tmp/markov.json /tmp/ppl.json /tmp/mc.json /tmp
```

셋째 줄은 두 폴더의 `corpus.py`가 같은 파일인지 sha256으로 확인한다. 다섯째 줄은 허용 폭(표준오차의 4배)의 크기를 본 모의 실행이다(seed 100~119, 확인 seed 5~9와 겹치지 않는다).

**글 데이터.** `corpus.py`가 읽는 글은 413,135자, 597,302 byte이고 sha256은 `fdc336cd10bdc52806bab2a499577e3229dc9914272e9c3936b20bf9f0a55750`이다. SmolLM2 tokenizer를 `AutoTokenizer`로 불러 나누면 379,698 token이다(tokenizer는 BOS를 붙이지 않는다. `tokenizer.json`을 tokenizers로 그대로 읽어 나누면 379,641이다, 7.1장 §6.1). 이 글은 한국어 본문에 영어 기술 용어·코드·수식·Markdown 기호가 섞인 기술 문서이고 이 책 자신이라, 일반 한국어 글도 일반 영어 글도 대표하지 않는다. 7.1장은 이 글을 tokenizer 학습의 재료로, 이 장은 단위·window의 효과를 나눠 보이는 재료로 쓴다. 이 글에서 잰 perplexity를 모델의 성능 주장으로 쓰지 않는다. 언어의 효과에 영역(기술 문서)의 효과가 섞여 있다. Markov 원천은 seed로 만든 합성 열이고, 객관식 30문항과 BLEU·ROUGE 예문은 이 장을 위해 직접 쓴 영어 문장이다. 30문항은 benchmark가 아니며, 채점 규칙의 효과를 보이려고 정답 선택지의 길이를 일부러 섞었다.

**설정과 seed.** 가설(H1~H4)과 설정은 실행 전에 정했다. Markov 원천의 확인 seed는 5~9(seed마다 전이 행렬과 열이 새로), bootstrap seed는 5다. `perplexity.py`의 창 규칙은 Transformers 문서 「Perplexity of fixed-length models」의 반복문과 같다. stride가 window와 같으면 창마다 첫 token이 점수에서 빠지므로, 점수를 매긴 token 수가 설정마다 조금 다르다(출력에 적힌다). 갈래는 한글 음절·자모의 byte를 하나라도 담은 token이 한국어, 한글 없이 영문자를 담은 token이 영어, 나머지가 나머지다. `multiple_choice.py`의 acc_norm은 lm-evaluation-harness v0.4.13 소스대로 선택지의 글자 수(구분 공백 제외)로 나눈다. 문항이 모두 ASCII라 byte 수로 나눠도 같다.

**재현.** Apple M5 Pro CPU, Python 3.14.6, PyTorch 2.11.0, NumPy 2.5.5, transformers 5.24.1, CPU thread 6개에서 모든 스크립트를 새 프로세스로 두 번 돌려, 시간과 메모리 줄을 빼면 출력이 같았다. JSON도 두 번이 같았다. 다른 기계·버전에서는 float 계산 순서가 달라 마지막 자리가 다를 수 있다. 결과 파일·weight·cache는 저장하지 않는다.
