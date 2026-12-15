# 7.1 tokenization: 예제 코드

[7.1장](../../../part07-language-models/07-01-tokenization.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 이 책의 원고로 tokenizer를 학습해 재는 스크립트가 있다. Hugging Face의 tokenizers·transformers·huggingface_hub만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `corpus.py` | 모두 | 커밋 `90c4cfc`의 5부 아홉 장 원고(`book/part05-architectures/*.md`)를 `git show`로 읽어 경로 이름 순으로 이어 붙인다. 이어 붙인 글의 sha256이 기록 값과 다르면 멈춘다 |
| `bpe.py` | §3 | 5.4장 원고 한 장을 SmolLM2와 같은 pre-tokenizer로 나누고, 단어 빈도에서 BPE merge 200개를 직접 배운다. 같은 글로 학습한 `BpeTrainer`의 merge 목록과 순서까지 비교하고, 그 장의 모든 단어를 두 encode로 나눠 다른 단어 수를 센다 |
| `train_book.py` | §1·§3·§4·§6 | 5부 원고로 byte-level BPE를 vocabulary 300·1,000·4,000·16,000으로 학습해 token 수, byte/token, embedding parameter를 잰다. SmolLM2의 `tokenizer.json`을 tokenizers로 그대로 읽어(`Tokenizer.from_file`) 같은 원고와 예문 두 개를 나눈 token 수도 센다. `initial_alphabet` 없이·있게 두 번 학습해 기본 byte 기호 수와 `"a\x04b"`의 round trip을 비교한다. `--json 파일`을 주면 그림용 값을 쓴다 |
| `compare_algorithms.py` | §5 | 같은 원고·같은 pre-tokenizer(`Whitespace`)로 BPE·WordPiece·Unigram을 vocabulary 4,000으로 학습해 실제 크기, corpus token 수, 단어 다섯 개가 나뉘는 모양을 비교한다. WordPiece의 `##` token 가운데 같은 조각이 첫머리용으로도 있는 수를 센다 |
| `languages.py` | §6 | 같은 뜻의 예문(영어·독일어·한국어·일본어·중국어, 코드, 숫자)을 SmolLM2 tokenizer와 원고로 학습한 BPE(4,000)로 나눠 token 수를 센다. `--json 파일`을 주면 그림용 값을 쓴다 |
| `make_svg.py` | §3·§6 | `train_book.py`와 `languages.py`의 JSON으로 `07-01-vocab-size.svg`와 `07-01-languages.svg`를 쓴다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part07/07-01-tokenization/corpus.py
book/code/.venv/bin/python book/code/part07/07-01-tokenization/bpe.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-01-tokenization/train_book.py --json /tmp/vocab.json
book/code/.venv/bin/python book/code/part07/07-01-tokenization/compare_algorithms.py
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part07/07-01-tokenization/languages.py --json /tmp/lang.json
book/code/.venv/bin/python book/code/part07/07-01-tokenization/make_svg.py /tmp/vocab.json /tmp/lang.json /tmp
```

**글 데이터.** `corpus.py`는 저장소의 git 이력에서 원고를 읽는다. 그래서 `git clone`한 저장소 안에서만 돈다. GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. `git clone --depth 1` 같은 shallow clone이면 커밋 `90c4cfc`가 없을 수 있으니 `git fetch --unshallow`로 이력을 받은 뒤 실행한다. 읽은 글은 413,135자, 597,302 byte이고 sha256은 `fdc336cd10bdc52806bab2a499577e3229dc9914272e9c3936b20bf9f0a55750`이다. 이 글은 한국어 본문에 영어 기술 용어·코드·수식·Markdown 기호가 섞인 기술 문서라 일반 한국어 글도, 일반 영어 글도 대표하지 않는다. tokenizer를 학습하는 재료로만 쓰고, 학습한 tokenizer를 같은 글에서 잰 값은 처음 보는 글에서의 값이 아니다. 예문은 이 장을 위해 직접 쓴 문장이다.

**SmolLM2.** `train_book.py`와 `languages.py`는 [2.6장](../../../part02-math-and-tools/02-06-dev-environment.md)과 같은 `HuggingFaceTB/SmolLM2-135M`의 tokenizer를 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로 읽는다. `train_book.py`는 `tokenizer.json`을 tokenizers로 그대로 읽고, `languages.py`는 장의 코드 블록처럼 transformers의 `AutoTokenizer`로 읽는다. transformers 5.24.1의 `AutoTokenizer`는 pre-tokenizer에 `Digits`가 없어, 원고 전체를 나누면 `tokenizer.json` 그대로일 때(379,641)와 token 수가 조금 다르다(379,698). 예문의 token 수는 두 경로가 같다. weight는 읽지 않는다. 캐시가 없으면 `HF_HUB_OFFLINE=1`을 빼고 한 번 돌려 tokenizer 파일을 받는다. 모델의 라이선스는 model card가 Apache 2.0으로 표시한다.

**재현.** 측정에 무작위가 없어 seed가 없다. 학습한 tokenizer는 메모리에만 두고 파일로 저장하지 않는다. Apple M5 Pro CPU, Python 3.14.6, tokenizers 0.23.3, transformers 5.24.1에서 새 프로세스로 두 번 돌려, 시간 줄을 빼면 출력이 같았다. 예외가 하나 있다. `compare_algorithms.py`의 WordPiece는 실행할 때마다 조금 달랐다. 새 프로세스로 수십 번 돌리자 `##`로 시작하는 token이 1,286~1,290개, 그 가운데 같은 조각이 첫머리용으로도 있는 것이 723~725개, corpus token 수가 155,348~155,350개였다. BPE와 Unigram의 줄, 다섯 단어가 나뉘는 모양은 매번 같았다. 캐시가 있을 때 `train_book.py`는 약 3초, 나머지는 각각 2초 안쪽 걸린다.
