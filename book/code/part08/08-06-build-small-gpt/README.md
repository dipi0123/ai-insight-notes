# 8.6 직접 만들기: 작은 GPT pre-training — 예제 코드

[8.6장](../../../part08-pretraining/08-06-build-small-gpt.md)의 코드다. 짧은 영어 이야기 데이터로 byte-level BPE tokenizer를 학습하고, [5.8장](../../part05/05-08-build-transformer/README.md)의 decoder-only Transformer를 세 크기로 처음부터 학습한 뒤, checkpoint마다 생성 글을 비교한다. PyTorch·tokenizers·huggingface_hub만 쓴다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `data.py` | §1 | TinyStories의 `TinyStoriesV2-GPT4-valid.txt`를 revision을 고정해 받고 크기·sha256을 대조한 뒤, `<|endoftext|>`로 이야기를 나눠 순서 그대로 끝 5%를 val, 나머지를 train으로 둔다 |
| `tokenizer.py` | §1 | train 이야기로 byte-level BPE(vocabulary 4,096)를 학습하고, 이야기마다 끝에 `<|endoftext|>`를 붙여 token 열을 만든다 |
| `model.py` | §2 | 5.8장의 `TinyTransformer`를 그대로 복사한 것 |
| `dataset.py` | §3 | token 열에서 $T$칸 간격으로 길이 $T+1$인 창을 자르는 `TokenWindows`(packing). 입력끼리는 겹치지 않고, 이웃한 창은 경계 token 하나를 나눠 갖는다 |
| `train.py` | §4·§5 | 학습 루프와 checkpoint 저장·이어 학습. 크기 하나를 학습하는 명령이기도 하다 |
| `generate.py` | §6 | checkpoint와 tokenizer를 불러 greedy나 sampling(temperature·top-k)으로 생성한다 |
| `compare.py` | §7·실행 결과 | 실험 전체. 세 크기 × seed, checkpoint별 생성, 예약 token 확인, 이어 학습 확인, 가설 H1·H2 판정. `--json 파일`로 그림용 값을 쓴다 |
| `make_svg.py` | §7 | `compare.py --json`의 값으로 `08-06-val-nll.svg`를 쓴다(matplotlib 없이) |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/compare.py --json build/book-code/08-06-build-small-gpt/run.json
book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/make_svg.py build/book-code/08-06-build-small-gpt/run.json build/book-code/08-06-build-small-gpt
```

`compare.py`는 데이터와 tokenizer를 준비하고, S·M·L을 seed 5로, S·M을 seed 6·7로 3,000 step씩 학습한다. seed 5 run은 step 250·1,000·3,000에 checkpoint를 저장하고, 그 checkpoint로 생성 글을 찍는다. 끝에 가설 H1·H2를 판정하고 CPU에서 이어 학습 확인을 한다. `make_svg.py`는 `08-06-val-nll.svg`를 둘째 인자 폴더에 쓴다.

## 준비물

Mac의 GPU(MPS)가 있으면 학습은 MPS에서, 없으면 CPU에서 돈다(`--device cpu`로 고를 수 있다). 처음에는 tokenizer를 학습하고 S 크기를 200 step만 돌려 본다. 이 명령은 MPS에서 24초 걸렸다(다른 MPS 학습과 장치를 나눠 쓰던 상태).

```bash
book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/train.py --size S --steps 200
```

전체(`compare.py`)는 2,043초(약 34분) 걸렸다. 이것도 다른 MPS 학습과 장치를 나눠 쓰던 상태의 값이다. 그중 학습 시간(평가·저장 제외)은 S 한 run 113~119초, M 한 run 201~324초, L 658초였다. 메모리는 `/usr/bin/time -l`로 잰 peak memory footprint 7.07 GiB, 최대 RSS 3.99 GiB, MPS driver가 잡은 메모리 3.38 GiB였다(코드가 찍는 `GB`는 $2^{30}$ byte다). 첫 명령의 최대 RSS는 1.04 GiB였다.

**데이터.** `data.py`는 Hugging Face Hub의 `roneneldan/TinyStories`(dataset)에서 revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`의 `TinyStoriesV2-GPT4-valid.txt`(22,502,601 byte)를 `hf_hub_download(repo_type="dataset", revision=…)`로 받는다. 이미 받아 두었으면 캐시를 쓴다. 받은 파일의 sha256이 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`와 다르면 멈춘다. 데이터 카드의 라이선스 표기는 `cdla-sharing-1.0`(Community Data License Agreement – Sharing, Version 1.0)이다. 이 폴더는 데이터를 담지 않고 받는 코드만 둔다. 이 장은 원 dataset의 validation 파일을 train·val로 다시 나눠 쓰므로, 여기서 나온 수치를 TinyStories 논문의 수치와 비교하지 않는다.

**model.py 대조.** 5.8장의 파일과 같은지 다음 명령으로 본다. 두 값이 `2be64dfb85d8729c02573ff50003ac71279e1304c05ba1fcd9de18f158a1c312`로 같아야 한다.

```bash
shasum -a 256 book/code/part05/05-08-build-transformer/model.py book/code/part08/08-06-build-small-gpt/model.py
```

## 남는 파일과 그 꼴

학습한 결과는 저장소 맨 위의 `build/book-code/08-06-build-small-gpt/`에 쓴다(`--out`으로 바꿀 수 있다). 루트 `.gitignore`가 `build/`를 빼므로 커밋에 섞이지 않는다. checkpoint는 저장소에 두지 않는다. 9.8장·10.6장·14.3장은 이 파일을 불러 쓰므로, 그 장을 돌리기 전에 이 장을 먼저 돌린다. 다음 꼴은 바꾸지 않는다.

```text
build/book-code/08-06-build-small-gpt/
  tokenizer.json        tokenizers의 Tokenizer.save 파일(vocabulary 4,096)
  config.json           세 크기와 모든 run이 같이 쓰는 설정
  S/  M/  L/            seed 5 run의 step250.pt, step1000.pt, step3000.pt
```

| 항목 | 값 |
|---|---|
| special token | `<|endoftext|>`=0, `<|user|>`=1, `<|assistant|>`=2, `<|pad|>`=3. 이야기 끝에는 `<|endoftext|>`를 붙인다. 나머지 셋은 pre-training 글에 나오지 않는 예약 token이다 |
| checkpoint 키 | `model`(`TinyTransformer`의 `state_dict`), `optimizer`(`AdamW`의 `state_dict`), `scheduler`(`LambdaLR`의 `state_dict`), `step`, `rng`(`torch.get_rng_state()`), `data`(`order`: 이번 epoch의 창 순서, `generator`: 창 순서 generator의 상태), `config` |
| `config` 키 | `size`, `V`, `D`, `L`, `h`, `d_ff`, `T`, `pos`, `specials`, `lr`, `weight_decay`, `betas`, `B`, `steps`, `warmup`, `clip`, `seed` |
| `config.json` 키 | `sizes`, `lr`, `d_ff`(`"4D"`), `V`, `T`, `pos`, `specials`, `weight_decay`, `betas`, `B`, `steps`, `warmup`, `clip`. `steps`·`warmup`은 마지막에 돌린 `train.py`·`compare.py`의 값이고, 크기·seed별 설정의 정본은 checkpoint의 `config`다 |
| 크기 | S: $D=64$, $L=2$, $h=4$ / M: $D=128$, $L=4$, $h=4$ / L: $D=256$, $L=6$, $h=8$. 모두 $V=4096$, $T=256$, $d_{ff}=4D$, learned position, weight tying 없음 |

다른 장은 `generate.py`의 세 함수를 자기 폴더로 복사해 쓰고, 복사본이 이 파일과 같은지 sha256으로 대조한다. `load_checkpoint`는 `train.py`의 `build`(와 `model.py`)를, `generate`는 `tokenizer.py`의 `EOT_ID`를 쓰므로 함께 복사한다. 파일째 복사하면 `train.py`가 가져오는 `dataset.py`와 `tokenizer.py`가 가져오는 `data.py`도 함께 둔다. 아래 예는 복사하지 않고 이 폴더(`book/code/part08/08-06-build-small-gpt`)를 `sys.path`에 넣어 가져오는 꼴이고, 저장소 맨 위에서 돌린다.

```python
import sys
sys.path.insert(0, "book/code/part08/08-06-build-small-gpt")
from generate import generate, load_checkpoint, load_tokenizer
model, config = load_checkpoint("build/book-code/08-06-build-small-gpt/L/step3000.pt")   # 평가 모드 model
tok = load_tokenizer("build/book-code/08-06-build-small-gpt/tokenizer.json")
text, n_tokens, ended = generate(model, tok, "Once upon a time", max_new=200, temperature=0.8, top_k=40, seed=5)
```

`train.py`의 `build(config)`는 config로 같은 모델을 다시 만든다. `torch.load`는 PyTorch 2.11의 기본값 `weights_only=True`로 이 파일을 읽는다. L checkpoint 하나만 다시 만들려면 다음 명령을 쓴다. `compare.py` 안에서 같은 L 학습은 MPS에서 학습 시간만 658초였다(다른 MPS 학습과 장치를 나눠 쓰던 상태). 이 명령 하나는 다른 작업과 기계를 나눠 쓰던 상태에서 tokenizer 학습을 포함해 989초 걸렸다. tokenizer는 이 명령이 다시 학습하고, 다시 학습해도 같은 `tokenizer.json`이 나온다(「재현」).

```bash
book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/train.py --size L --steps 3000 --save-at 250,1000,3000
```

## 재현

같은 `compare.py` 명령을 깨끗한 새 프로세스로 두 번 돌려(MPS 학습, CPU 이어 학습 확인), 시간·처리량·메모리 줄을 뺀 출력을 비교했다. 찍힌 NLL(4자리), 예약 token 확인 값, 생성 글 39개가 글자 하나 다르지 않았다. `--json`으로 저장한 전체 자릿수 값은 NLL이 최대 2.5e-07 달랐다. MPS 학습은 같은 기계에서도 비트 단위로 같게 반복되지 않으므로, 비교는 찍힌 자릿수로 한다. 다른 기계·다른 PyTorch 버전이나 CPU에서는 마지막 자리가 다를 수 있다. 이어 학습 확인(CPU)은 두 번 모두 parameter와 AdamW 상태의 최대 절대 차이가 0.0이었다.

두 번째 실행은 2,490초 걸렸다(L 학습만 1,058초). 첫 실행과 마찬가지로 다른 작업과 기계를 나눠 쓰던 상태라 시간은 비교하지 않는다. tokenizer는 두 실행에서 같은 `tokenizer.json`(265,671 byte, sha256이 같다)을 냈다.
