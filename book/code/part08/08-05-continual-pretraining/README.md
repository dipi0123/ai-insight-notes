# 8.5 continual pre-training과 domain adaptation: 예제 코드

[8.5장](../../../part08-pretraining/08-05-continual-pretraining.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 §3의 실험이 있다. SmolLM2-135M을 이 책 1~6부 원고로 100 step 더 학습하며, 새 분야(7부를 이어 붙인 글의 맨 앞 16,385 token, 곧 7.1장 앞부분)와 원래 분야 proxy 둘의 token당 NLL을 learning rate와 replay에 따라 잰다. PyTorch·transformers·huggingface_hub만 쓴다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `corpus.py` | §3 | 글 두 가지를 읽고 기록과 대조한다. 원고는 git 이력에서, TinyStories 파일은 Hugging Face 캐시에서 읽는다 |
| `data.py` | §3.2 | SmolLM2 tokenizer로 token id를 만들고, 평가 창(513 token × 32개)과 학습 batch(`Batches`)를 만든다. replay 조건은 새 분야 8행 가운데 앞 6행에 replay 2행을 붙인다 |
| `samples.py` | §3.1 | 원래 분야 proxy (a). 학습 전 모델이 CPU에서 temperature 1로 낸 256 token × 16개를 seed 5로 만들고 sha256을 대조한다 |
| `cpt.py` | §3.3·§3.4 | 세 조건 (A) lr 1e-4, (B) lr 1e-3, (C) lr 1e-3 + replay 2/8을 seed 5~7로 100 step씩 학습한다. step 0·50·100의 세 평가 NLL을 찍고 가설 H1·H2를 판정한다. `--json 파일`로 그림용 값을 쓴다 |
| `make_svg.py` | §3.3 | `cpt.py --json`의 값으로 `08-05-tradeoff.svg`와 `08-05-curves.svg`를 쓴다(matplotlib 없이) |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part08/08-05-continual-pretraining/corpus.py
book/code/.venv/bin/python book/code/part08/08-05-continual-pretraining/samples.py
book/code/.venv/bin/python book/code/part08/08-05-continual-pretraining/cpt.py --json /tmp/cpt.json
book/code/.venv/bin/python book/code/part08/08-05-continual-pretraining/make_svg.py /tmp/cpt.json /tmp
```

**준비물.** Apple silicon Mac의 GPU(MPS)에서 float32로 학습한다. MPS가 없으면 `--device cpu`로 돌지만 CPU 학습은 재 보지 않았다. 자기 sample은 언제나 CPU에서 만든다. 확인 실행에서 process 메모리는 최대 2.28GB, MPS driver 할당(캐시 포함)은 최대 25.34GB였다. 다른 GPU·CPU 작업이 함께 돈 Apple M5 Pro에서 `cpt.py` 한 번(자기 sample, 학습 전 평가, 9 run)에 41분 43초와 37분 43초가 걸렸고, run 하나(100 step과 평가 2번)는 163~701초였다. 가장 빨랐던 run의 163초로 어림하면 9 run에 약 24.5분이다. 다른 작업이 없을 때의 시간은 따로 재지 않았다. 먼저 짧게 돌려 보려면 step 50·100 평가와 요약 없이 조건 하나, seed 하나로 10 step만 돈다. 자기 sample과 학습 전 NLL은 이때도 만든다.

```bash
book/code/.venv/bin/python book/code/part08/08-05-continual-pretraining/cpt.py --conds A --seeds 5 --steps 10 --no-eval
```

**모델.** Hugging Face Hub의 `HuggingFaceTB/SmolLM2-135M`을 revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`로 고정해 읽는다(revision 고정은 [2.6장 §4.3](../../../part02-math-and-tools/02-06-dev-environment.md#43-revision-받을-버전을-고정한다)). 코드는 `HF_HUB_OFFLINE=1`을 기본으로 두어 캐시에 있는 파일만 연다. 앞 장의 코드를 돌렸다면 이미 캐시에 있다. 없으면 처음 한 번만 `HF_HUB_OFFLINE=0`을 앞에 붙여 실행한다. 학습은 float32로 한다. 135M 모델의 weight·gradient·Adam 상태를 손으로 센 값은 [4.8장 §2.2](../../../part04-deep-learning/04-08-gpu-memory.md#22-smollm2-135m)에 있다.

**원고.** `corpus.py`는 저장소의 git 이력에서 커밋 `3e429bd`의 `book/part01`~`part07` 장 파일 57개를 경로 이름 순으로 읽는다. 이어 붙인 글의 sha256이 `82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e`와 다르면 멈춘다. 그래서 `git clone`한 저장소 안에서만 돈다. GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. shallow clone이라 커밋이 없으면 `git fetch --unshallow`로 이력을 받는다. 새 분야는 1~6부 52장(학습, 1,991,189 token)과 7부 5장(평가. 이어 붙인 글의 맨 앞 16,385 token만 쓴다)이다. 한국어 본문에 영어 용어·코드·수식이 섞인 이 책 자신의 글이라, 분야와 언어가 함께 바뀐 적응을 잰다.

**TinyStories.** Hugging Face Hub의 dataset `roneneldan/TinyStories`에서 revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`의 `TinyStoriesV2-GPT4-valid.txt` 하나만 쓴다. 크기 22,502,601 byte, sha256 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`와 다르면 멈춘다. 캐시에 없으면 처음 한 번만 다음처럼 내려받는다.

```bash
HF_HUB_OFFLINE=0 book/code/.venv/bin/python book/code/part08/08-05-continual-pretraining/corpus.py
```

그 revision의 데이터 카드에 적힌 license는 `cdla-sharing-1.0`이다. 파일은 이 저장소에 넣지 않고 다시 배포하지 않는다. TinyStories는 GPT-3.5와 GPT-4가 만든 짧은 영어 이야기이고, synthetic data(합성 데이터)를 학습에 쓰는 일은 12.4장에서 다룬다. `corpus.py`는 파일을 `<|endoftext|>`로 나눠 빈 조각을 빼고(27,630편), 파일 순서대로 끝 5%(1,381편)를 val, 나머지(26,249편)를 train으로 둔다. 8.4장과 같은 나누기다. val은 원래 분야 proxy (b), train은 (C)의 replay 원천이다.

**자기 sample.** `samples.py`는 `generate`를 쓰지 않고 softmax 확률 전체에서 직접 뽑는다. transformers의 `generate`는 따로 정하지 않으면 greedy이고 `top_k` 50을 쓰기 때문이다. Apple M5 Pro의 CPU에서 만든 token id 열의 sha256은 `cbb8dcdc2b570645e1ac14ffd8519315b7adcad8e4d8d6875baa400e82ccf9f0`이다. 다른 기계나 라이브러리 버전에서는 sampling의 난수나 확률의 마지막 자리가 달라 다른 sample이 나올 수 있다. 그때 `cpt.py`는 다르다고 알리고 그 기계에서 만든 sample로 계속한다. 그러면 (a)의 값은 본문과 달라진다.

**가설.** 설정과 가설은 실행 전에 정해 두었고, 가설과 문턱은 seed 0의 시험 실행에서 정했다. 확인 실행은 seed 5~7만 쓴다. 각 가설은 세 seed에서 모두 성립해야 성립이다.

- H1. (A)의 새 분야 NLL이 학습 전보다 0.2 nat 이상 낮다.
- H2. (B)의 새 분야 NLL이 (A)보다 높다.

**재현.** Apple M5 Pro, Python 3.14.6, PyTorch 2.11.0, transformers 5.24.1, tokenizers 0.23.3, huggingface_hub 2.4.0, MPS float32, CPU thread 6개에서 `cpt.py`를 새 프로세스로 두 번 돌렸다. 데이터, 자기 sample의 sha256, 학습 전 NLL, 시작 위치 열의 sha256은 두 번 같았다. (A)는 NLL 한 칸의 마지막 자리만 달랐고, learning rate $10^{-3}$인 (B)·(C)는 seed와 시작 위치 열이 같은데도 NLL이 최대 0.0532 달랐다. MPS에서 왜 달라지는지는 확인하지 않았다. H1·H2의 판정은 두 실행에서 같았다. 본문의 값은 첫 실행의 것이다. 다른 기계·라이브러리 버전에서는 더 다를 수 있고, CPU에서 돌리면 MPS와 다를 수 있다. 시간은 기계와 그때의 부하에 따라 달라진다. `--json`을 주지 않으면 결과 파일을 쓰지 않고, weight·checkpoint는 저장하지 않는다.
