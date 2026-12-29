# 8.6 직접 만들기: 작은 GPT pre-training

> **수준** L4 · **선수** [5.8 직접 만들기: Transformer를 처음부터](../part05-architectures/05-08-build-transformer.md), [7.1 tokenization](../part07-language-models/07-01-tokenization.md), [7.3 decoding: 다음 token을 고르는 방법](../part07-language-models/07-03-decoding.md), [7.4 language model의 평가](../part07-language-models/07-04-language-model-evaluation.md), [8.2 언어 pre-training objective: next-token prediction과 masked prediction](08-02-language-pretraining.md) · **이 장의 질문** 토크나이저부터 학습 루프·생성까지 작은 언어 모델을 직접 사전학습하면 어떤 모양인가? 모델 크기와 학습량에 따라 생성 결과는 어떻게 달라지나?

## 한눈에

- 짧은 영어 이야기 26,249편(20,975,945 byte)으로, byte pair encoding(BPE, 바이트 쌍 인코딩)을 byte 단위로 하는 byte-level BPE tokenizer(토크나이저)를 학습하고, [5.8장](../part05-architectures/05-08-build-transformer.md)의 decoder-only Transformer를 parameter(파라미터) 644,864개·1,878,784개·6,905,856개의 세 크기(S·M·L)로 training from scratch(처음부터 학습)를 한다. 세 크기 모두 3,000 step, 24,576,000 token(토큰)을 학습해 train 글을 4.64번 돈다.
- vocabulary(어휘) 4,096개 안에 이야기 끝을 표시하는 `<|endoftext|>`와, 9.8장이 대화 형식에 쓸 예약 token 셋을 처음부터 둔다. 예약 token은 학습 글에 한 번도 나오지 않는다. 그래서 그 입력 embedding(임베딩) 행은 gradient(기울기)를 받지 않고 weight decay(가중치 감쇠)로만 줄었고(S·M은 처음의 0.7407배), language modeling head(LM head)의 행은 logit(로짓)을 낮추는 gradient만 받았다.
- step 3,000의 validation negative log-likelihood(NLL, 음의 로그 가능도)는 seed(시드) 5에서 S 3.1628, M 2.5030, L 2.2399 nat(perplexity 23.64·12.22·9.39)로 클수록 낮았다. learning rate(학습률)는 S·M이 $2 \times 10^{-3}$, L만 $1 \times 10^{-3}$이라 이 비교에는 그 차이가 섞여 있다. S·M은 seed 6·7에서도 M이 낮았다. 크기가 클수록 train과 validation의 NLL 차이도 커서, L은 validation이 train보다 0.2348 높았다.
- 같은 prompt(프롬프트) 「Once upon a time」을 같은 sampling(샘플링) seed로 checkpoint(체크포인트)마다 이어 쓰게 하면, step 250의 글은 `there was a …` 같은 첫머리를 빼면 이야기 글에 흔한 조각을 늘어놓는다. step 1,000에서는 세 크기 모두 첫 문장이 문법에 맞았다. step 3,000에도 S의 글에는 깨진 문장과 문장마다 바뀌는 인물이 남았다. step 3,000 checkpoint로 256 token까지 이어 쓰게 하면 세 크기 모두 세 prompt에서 `<|endoftext|>`를 내고 멈췄다.
- checkpoint에는 model·optimizer(옵티마이저)·scheduler 상태, step, random number generator(RNG, 난수 생성기) 상태와 함께 epoch 도중의 창 순서를 담는다. CPU에서 300 step을 끊지 않고 돈 학습과 150 step에서 끊고 새 프로세스로 이어 간 학습은 parameter와 AdamW 상태가 정확히 같았다. 이 checkpoint와 tokenizer는 9.8장·10.6장·14.3장이 이어 쓴다.

## 만들 것

[8.2장 §4](08-02-language-pretraining.md#4-같은-모델-두-objective)는 이 책의 원고로 작은 Transformer를 학습해 두 objective(목적 함수)를 비교했다. 이 장은 그중 next-token prediction(다음 토큰 예측)으로, 짧은 영어 이야기 dataset(데이터셋)에서 이야기를 이어 쓰는 작은 language model(언어 모델)을 처음부터 끝까지 만든다. tokenizer 학습, token 창 자르기, training loop(학습 루프), checkpoint, 생성을 모두 직접 짠다.

```mermaid
flowchart TD
  A["이야기 글<br/>train 26,249편"] --> B["tokenizer.py<br/>byte-level BPE, vocabulary 4,096"]
  B --> C["token 열 5,296,702개<br/>이야기마다 끝에 end-of-sequence token"]
  C --> D["dataset.py<br/>길이 T+1 창 → 입력·정답 (B, T)"]
  D --> E["model.py<br/>TinyTransformer S·M·L"]
  E --> F["train.py<br/>AdamW로 3,000 step"]
  F --> G["checkpoint<br/>step 250·1,000·3,000"]
  G --> H["generate.py<br/>greedy, sampling"]
```

그림: 이 장의 파이프라인. 상자 안의 파일 이름은 [예제 코드](../code/part08/08-06-build-small-gpt/README.md) 폴더의 코드다.

모든 코드를 돌리면 다음 파일이 남는다. 9.8장·10.6장·14.3장이 이 파일을 그대로 불러 쓰므로 꼴을 README에 고정해 두었다.

| 남는 파일 | 담는 것 | 크기 |
|---|---|---|
| `tokenizer.json` | vocabulary 4,096개, merge 3,836개, special token(특수 토큰) 넷 | 265,671 byte |
| `config.json` | 세 크기의 $D$·$L$·$h$와 모든 run이 같이 쓰는 설정 | 462 byte(`compare.py`를 돌린 뒤. `train.py`를 따로 돌리면 그 `--steps`로 다시 쓴다) |
| `S/`·`M/`·`L/`의 `step250.pt`·`step1000.pt`·`step3000.pt` | model·optimizer·scheduler 상태, step, RNG 상태, 창 순서, config | 하나에 S 약 7.95 MB, M 약 22.8 MB, L 약 83.1 MB |

완성한 `compare.py`는 세 크기를 학습하며 250 step마다 validation NLL을 찍고, checkpoint마다 같은 prompt로 이야기를 이어 쓴다. 그 출력 가운데 step 3,000의 세 줄과 L이 「Tom and his mom went to the park.」를 `<|endoftext|>`가 나올 때까지 이어 쓴 글은 다음과 같다(MPS).

```text
  S seed 5 step  3000: train loss(최근 250 step 평균) 3.0967, val NLL 3.1628, perplexity 23.6
  M seed 5 step  3000: train loss(최근 250 step 평균) 2.3748, val NLL 2.5030, perplexity 12.2
  L seed 5 step  3000: train loss(최근 250 step 평균) 2.0042, val NLL 2.2399, perplexity 9.4
  생성 L step 3000 sampling 끝까지 'Tom and his mom went to the park.' → ' They saw a big sign that he could get it. They wanted to play with it, but they were scared. They decided to leave the sign and ran away. They felt sad and scared.\nThen, a kind bird flew for them. It wanted to take them home. The sign said, "Give me food, but I can\'t play with you. Can we play with you?" The bird was happy to have a new friend. They played together and had a fun day.' (98 token, 끝 token)
```

크기와 학습량에 따라 이 글과 숫자가 어떻게 달라지는지는 §7과 「실행 결과」에서 본다.

이 모델을 [1.5장 §5](../part01-big-picture/01-05-landmark-models.md#5-여덟-모델을-한-지도에) 표의 칸에 놓으면 GPT 행이다. 구조는 Transformer decoder(디코더), 방식은 autoregressive(자기회귀), 학습은 self-supervised(자기지도)의 next-token prediction이다. 규모는 parameter 약 64만~691만 개, 학습 token 약 2,458만 개다. [1.4장 §2.3](../part01-big-picture/01-04-training-methods-map.md#23-바꾸는-범위-어느-weight를-바꾸나)의 구분으로는 training from scratch다. 미리 학습한 weight(가중치) 없이 seed로 정한 무작위 값에서 시작해 모든 weight를 학습한다.

## 준비물

| 항목 | 내용 |
|---|---|
| 선수 장 | [5.8장](../part05-architectures/05-08-build-transformer.md)(`model.py`, 학습 전 점검), [7.1장](../part07-language-models/07-01-tokenization.md)(`BpeTrainer`, special token), [7.3장](../part07-language-models/07-03-decoding.md)(sampling 규칙), [7.4장](../part07-language-models/07-04-language-model-evaluation.md)(perplexity), [8.2장](08-02-language-pretraining.md)(next-token prediction). [4.5장](../part04-deep-learning/04-05-optimizers-learning-rate.md)·[4.10장](../part04-deep-learning/04-10-checkpoints-selection.md)·[4.11장](../part04-deep-learning/04-11-build-training-loop.md)의 optimizer·checkpoint·training loop는 그 절에서 링크로 빌려 쓴다 |
| 환경 | `book/code/.venv`(Python 3.14, PyTorch 2.11.0, tokenizers 0.23.3, huggingface_hub 2.4.0). 새로 설치할 것은 없다 |
| 장치 | 학습은 Apple M5 Pro의 MPS, float32. 이어 학습 확인과 본문 코드 블록은 CPU. MPS가 없으면 `--device cpu`로 돈다. 이 기계에서 크기마다 30 step씩 잰 CPU의 throughput(처리량)은 MPS 실행의 1/8~1/12이었다 |
| 데이터 | Hugging Face Hub `roneneldan/TinyStories`의 `TinyStoriesV2-GPT4-valid.txt` 한 파일(22,502,601 byte). revision과 sha256을 고정한다 |
| 시간 | 첫 명령 24초, 전체(`compare.py`) 2,043초(약 34분). 둘 다 다른 MPS 학습이 MPS를 나눠 쓰던 상태에서 잰 값이다. 전체 가운데 L 한 run의 학습이 658초다 |
| 메모리 | 전체 실행에서 `/usr/bin/time -l`의 peak memory footprint 7.07 GiB, 최대 RSS 3.99 GiB, MPS driver가 잡은 메모리 3.38 GiB |
| 남는 파일 | 저장소 맨 위의 `build/book-code/08-06-build-small-gpt/`(`--out`으로 바꿀 수 있다). 루트 `.gitignore`가 `build/`를 빼므로 커밋에 섞이지 않는다 |
| 코드 | [book/code/part08/08-06-build-small-gpt/](../code/part08/08-06-build-small-gpt/README.md)의 `data.py`(데이터 받기와 이야기 나누기), `tokenizer.py`(tokenizer 학습과 token 열), `model.py`(5.8장 파일의 복사본), `dataset.py`(token 창), `train.py`(training loop와 checkpoint), `generate.py`(생성), `compare.py`(이 장의 실험 전체), `make_svg.py`(그림) |

TinyStories는 전형적인 3~4세 아이가 이해하는 단어만 쓰도록 GPT-3.5와 GPT-4로 생성한 짧은 영어 이야기의 synthetic data(합성 데이터)다 [@Eldan2023]. 데이터 카드는 그 가운데 `TinyStoriesV2-GPT4-train.txt`를 GPT-4 생성만으로 만든 새 버전이라고 설명한다 [@HuggingFace2026zi]. 이 장이 쓰는 같은 버전의 valid 파일은 카드가 따로 설명하지 않는다. 같은 revision의 V2 train 파일은 2,227,753,162 byte로 valid 파일의 약 99배다 [@HuggingFace2026zi]. 이 장은 작은 valid 파일 하나만 받아 train과 validation으로 나눠 쓴다. 모델이 만든 글로 학습할 때 무엇을 조심해야 하는지는 12.4장에서 본다.

`data.py`는 `hf_hub_download`로 파일을 받는다. 이 함수는 `repo_type`을 주지 않으면 model 저장소로 보므로 `repo_type="dataset"`을 준다 [@HuggingFace2026d]. revision은 7자로 줄이지 않은 전체 길이의 commit hash로 준다 [@HuggingFace2026d]. 받을 버전을 고정하는 까닭은 [2.6장 §4.3](../part02-math-and-tools/02-06-dev-environment.md#43-revision-받을-버전을-고정한다)에 있다. 받은 파일의 크기와 sha256이 저장소의 Git LFS pointer가 적은 값과 다르면 멈춘다 [@HuggingFace2026zi].

```python
REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
FILE = "TinyStoriesV2-GPT4-valid.txt"
SIZE = 22_502_601
SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
```

데이터 카드의 라이선스 표기는 `cdla-sharing-1.0`이고 [@HuggingFace2026zi], Hub에서 이 식별자는 Community Data License Agreement – Sharing, Version 1.0을 가리킨다 [@HuggingFace2026c]. 이 계약서(Agreement)에서 공개(Publish)는 데이터(Data)의 전부나 일부를 쓸 수 있게 어떤 방식으로든 제공하는 것이다(§1.9) [@LinuxFoundation2026]. 받은 데이터를 공개하면 그 데이터는 이 계약서 아래에서 §3에 따라 공개해야 한다(§3.1) [@LinuxFoundation2026]. 데이터를 분석해 얻은 결과(Results)를 쓰거나 공개하는 데에는 의무나 제한을 두지 않는다(§3.5) [@LinuxFoundation2026]. 다만 결과는 그 바탕이 된 데이터를 de minimis(아주 적은 양)보다 많이 담지 않는 것으로 정의된다(§1.11) [@LinuxFoundation2026]. 이 책은 데이터를 다시 배포하지 않고 받는 코드만 둔다. 학습한 checkpoint는 크기가 커서 저장소 밖에 쓰고, 학습한 weight가 이 계약서의 결과에 드는지는 이 장이 판단하지 않는다. 원 dataset의 validation 파일을 이 장의 train과 validation으로 다시 나눠 쓰므로, 이 장의 수치는 TinyStories 논문의 수치와 비교하지 않는다.

먼저 tokenizer를 학습하고 S를 200 step만 돌려 본다. 저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/train.py --size S --steps 200
```

```text
데이터: train 5,296,702 token, val 278,278 token, tokenizer 5.4초, 장치 mps
  S seed 5 step     0: val NLL 8.5016, perplexity 4922.8
  S seed 5 step   200: train loss(최근 200 step 평균) 5.4020, val NLL 4.7957, perplexity 121.0
S seed 5: parameter 644,864, 끝난 step 200, 처리량 160,823 tok/s
greedy 생성 'Once upon a time' → ', "I day, "I.\nThe bird was a big bird, "I. He was a big, "I want.\nThe bird was a big, "I want.\n'
```

학습 전 validation NLL 8.5016은 고르게 찍은 값 $\log 4096 \approx 8.318$ 근처이고, 200 step 뒤에는 4.7957까지 내려왔다. 이때 greedy decoding(탐욕 디코딩, §6)으로 만든 글은 `The bird was a big`과 `"I want.`을 반복한다. 이 명령은 저장소 맨 위의 `build/book-code/08-06-build-small-gpt/`에 `tokenizer.json`, `config.json`, `S/step200.pt`를 남긴다. 장 전체의 실험은 `compare.py` 하나로 돌린다.

## 1. 데이터와 tokenizer

### 1.1 이야기 경계로 나누기

파일 안의 이야기 사이에는 `<|endoftext|>`라는 문자열이 들어 있다. 이 문자열은 27,630번 나온다. 그것으로 나눈 조각 27,631개 가운데 공백만 있는 조각 하나를 빼고, 조각마다 앞뒤 공백을 제거하면 이야기가 27,630편이다. 파일의 첫 조각은 이야기 중간에서 시작하지만 그대로 둔다. 이야기 순서 그대로 끝 5%인 1,381편(1,101,173 byte)을 validation set(검증 세트)으로, 나머지 26,249편(20,975,945 byte)을 train으로 쓴다. 이야기 하나는 평균 799 byte, 가장 짧은 것이 241 byte, 가장 긴 것이 4,164 byte다. [8.4장 §4.2](08-04-pretraining-data.md#42-실험-e1-반복-몫을-고정하고-반복-횟수만-바꾼다)의 실험 E1과 [8.5장](08-05-continual-pretraining.md)의 실험도 같은 파일을 같은 규칙으로 나눠 쓴다.

### 1.2 byte-level BPE 4,096

tokenizer는 7.1장에서 쓴 tokenizers의 `BpeTrainer`로 학습한다([7.1장 §3.2](../part07-language-models/07-01-tokenization.md#32-직접-구현으로-bpetrainer와-맞추기)). pre-tokenizer는 [7.1장 §2.2](../part07-language-models/07-01-tokenization.md#22-smollm2의-tokenizerjson-열어-보기)의 SmolLM2 tokenizer처럼 숫자를 한 자리씩 떼고(`Digits(individual_digits=True)`) ByteLevel로 byte를 보이는 문자로 바꾼다. `initial_alphabet`에는 `ByteLevel.alphabet()`의 256자를 준다([7.1장 §4.1](../part07-language-models/07-01-tokenization.md#41-기본-기호를-byte로)).

`vocab_size`는 special token과 기본 기호를 모두 포함한 최종 vocabulary 크기다 [@HuggingFace2026r]. trainer는 vocabulary가 그 크기에 이르면 merge를 멈춘다 [@HuggingFace2026s]. 그래서 이 tokenizer가 배우는 merge는 $4096 - 4 - 256 = 3836$개이고, 학습한 `tokenizer.json`에도 merge가 3,836개 있었다.

special token은 넷이다. 목록의 순서가 id를 정해 첫 token이 0이다 [@HuggingFace2026r]. BPE trainer는 special token을 vocabulary에 가장 먼저 넣는다 [@HuggingFace2026s]. special token은 학습에는 쓰이지 않고 vocabulary에 넣으려고 trainer에 준다 [@HuggingFace2026r].

| id | token | 쓰임 |
|---|---|---|
| 0 | `<|endoftext|>` | end-of-sequence token(EOS). 이야기마다 끝에 붙이고, 생성은 이 token에서 멈춘다 |
| 1 | `<|user|>` | 9.8장의 지시 형식에서 사용자 차례를 시작한다 |
| 2 | `<|assistant|>` | 9.8장의 지시 형식에서 응답 차례를 시작한다 |
| 3 | `<|pad|>` | 9.8장에서 길이가 다른 예제를 한 batch(배치)에 묶을 때 빈자리를 채운다 |

id 1~3을 지금 비워 두는 까닭은 [7.1장 §7.3](../part07-language-models/07-01-tokenization.md#73-작은-language-model을-만들-때-정할-것)의 표에 있다. 미리 두면 9.8장은 embedding과 출력 layer(층)의 shape를 바꾸지 않고 이 장의 checkpoint를 그대로 불러 쓸 수 있다. 다만 세 token의 입력 embedding 행은 이 장에서 gradient를 받지 않는다(§1.3). 9.8장에서 embedding까지 학습하면 `<|user|>`·`<|assistant|>`의 행은 지시 데이터로 처음 학습하고, embedding을 고정하면 이 장이 남긴 값 그대로 쓰인다. `<|pad|>`의 행은 pad 자리를 loss(손실)에서 빼고 실제 token이 attention으로 pad를 보지 않게 하면([5.5장 §5.2](../part05-architectures/05-05-attention.md#52-padding-mask)) embedding까지 학습해도 gradient를 받지 않는다. 작은 글로 순서와 id를 확인한다.

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"]
stories = ["Tom saw a big dog. The dog was happy.", "Lily had a red ball. She was happy too."]
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=280, special_tokens=SPECIALS, show_progress=False,
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(stories, trainer=trainer)          # 이야기 하나가 항목 하나
print(tok.get_vocab_size(), [tok.token_to_id(s) for s in SPECIALS])
enc = tok.encode("The dog was happy.<|endoftext|>Lily")
print(enc.tokens)
print(enc.ids)
```

```text
280 [0, 1, 2, 3]
['The', 'Ġdog', 'Ġwas', 'Ġhappy', '.', '<|endoftext|>', 'Li', 'l', 'y']
[277, 272, 270, 273, 17, 0, 274, 79, 92]
```

vocabulary 280개는 special token 4개, byte 256개, merge 20개다. special token은 0~3을 받았다. 글 안의 `<|endoftext|>`는 쪼개지지 않고 id 0 하나가 됐다([7.1장 §7.1](../part07-language-models/07-01-tokenization.md#71-special-token)). `Ġ`는 ByteLevel이 공백 byte에 대응시킨 문자다. 두 문장에 한 번 나온 `Lily`는 merge가 모자라 세 조각으로 나뉘었다.

`tokenizer.py`도 같은 꼴이다. 다른 점은 숫자를 한 자리씩 떼는 pre-tokenizer를 앞에 둔 것과 vocabulary 4,096이다. 이야기 하나를 학습 항목 하나로 넣으므로 merge가 이야기 경계를 넘지 않는다. 학습이 끝나면 이야기마다 token 끝에 id 0을 붙여 하나의 긴 token 열로 잇는다. 이 장의 데이터에서는 다음과 같았다(CPU).

```text
vocabulary 4,096, special token <|endoftext|>=0, <|user|>=1, <|assistant|>=2, <|pad|>=3
train 26,249편 → 5,296,702 token (3.980 byte/token), val 1,381편 → 278,278 token
train에 나오는 예약 token 수: <|user|> 0, <|assistant|> 0, <|pad|> 0
```

train token 5,296,702개에는 이야기마다 붙인 `<|endoftext|>` 26,249개가 들어 있다. byte/token은 그것을 빼고 센 값이다. tokenizer 학습은 이 기계에서 데이터를 읽는 시간까지 15초 안에 끝났다. [8.4장 §4.2](08-04-pretraining-data.md#42-실험-e1-반복-몫을-고정하고-반복-횟수만-바꾼다)의 E1 tokenizer는 같은 train 이야기로 학습했지만 숫자를 한 자리씩 떼지 않고 special token이 `<|endoftext|>` 하나다(`08-04-pretraining-data/corpus.py`의 `train_bpe`). tokenizer가 다르므로 E1과 이 장의 token당 NLL은 그대로 비교하지 않는다(「헷갈리기 쉬운 점」).

### 1.3 예약 token의 두 행

id 1~3의 예약 token은 학습 글에 한 번도 나오지 않는다(위 출력의 0). 이런 token의 행 둘은 학습에서 다르게 움직인다. 입력 embedding은 batch에 나온 id의 행만 gradient를 받으므로([5.4장 §2.2](../part05-architectures/05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)) 예약 token의 행은 gradient가 늘 0이다. LM head는 softmax(소프트맥스)가 모든 token의 logit을 함께 쓰므로 정답이 아닌 행도 gradient를 받는다([5.4장 §6.1](../part05-architectures/05-04-embeddings-tokens.md#61-출력-layer의-행도-token마다-vector다)). vocabulary 8개의 작은 모델로 확인한다.

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(5)
V, D, RESERVED = 8, 4, [5, 6, 7]                       # id 5~7은 글에 나오지 않는 예약 token
emb, head = nn.Embedding(V, D), nn.Linear(D, V)
x = torch.tensor([[0, 1, 2, 3], [4, 0, 2, 1]])        # 입력 (B, T) = (2, 4)
y = torch.tensor([[1, 2, 3, 0], [0, 2, 1, 4]])        # 정답에도 0~4만 나온다
F.cross_entropy(head(emb(x)).flatten(0, 1), y.flatten()).backward()
print("입력 행 gradient:", emb.weight.grad[RESERVED].abs().sum(1).tolist())
print("head 행 gradient:", [round(v, 4) for v in head.weight.grad[RESERVED].abs().sum(1).tolist()])
print("head bias gradient:", [round(v, 4) for v in head.bias.grad[RESERVED].tolist()])
opt = torch.optim.AdamW(emb.parameters(), lr=0.01, weight_decay=0.1)
before = emb.weight[RESERVED].detach().clone()
opt.step()
r = emb.weight[RESERVED] / before                     # 원소마다 step 뒤 값 / 앞 값
print("step 뒤 / 앞:", round(r.min().item(), 6), round(r.max().item(), 6))
```

```text
입력 행 gradient: [0.0, 0.0, 0.0]
head 행 gradient: [0.1344, 0.6467, 0.2681]
head bias gradient: [0.0397, 0.1738, 0.0761]
step 뒤 / 앞: 0.999 0.999
```

입력 행의 gradient는 0이고, head의 행과 bias(편향)는 gradient를 받았다. bias의 gradient는 셋 다 양수다. [4.3장 §5.1](../part04-deep-learning/04-03-backpropagation.md#51-softmax와-cross-entropy의-backward)에서 본 대로 softmax와 cross-entropy(교차 엔트로피)를 이은 loss를 logit $z_k$로 미분하면 $q_k - y_k$다. $q_k$는 softmax가 token $k$에 준 확률이고, $y_k$는 token $k$가 정답이면 1, 아니면 0이다. 예약 token은 정답이 아니어서 $y_k = 0$이므로 위치마다 gradient가 $q_k > 0$이고, bias의 gradient는 그 평균이다. gradient descent(경사 하강법)는 그 반대쪽으로 가므로, loss의 gradient만 보면 예약 token의 bias는 step마다 내려간다.

입력 행은 gradient가 0이어도 그대로 있지 않다. `nn.Embedding`의 weight gradient는 기본으로 dense tensor(텐서)라서 [@PyTorch2026], 예약 행의 gradient는 없는 것이 아니라 0이다. PyTorch의 AdamW는 매 step moment(적률)를 갱신하기 전에 weight를 다음과 같이 줄인다 [@PyTorch2026f].

$$\theta \leftarrow \theta - \gamma\lambda\theta$$

$\gamma$는 learning rate, $\lambda$는 weight decay다. gradient가 늘 0이면 두 moment도 처음 값 0에 머물러 moment로 정해지는 갱신량이 0이므로, 그 행은 step마다 $1 - \gamma\lambda$배가 될 뿐이다. 위 블록의 0.999가 $1 - 0.01 \times 0.1$이다. 실제 학습에서 이 두 행이 어떻게 되었는지는 「실행 결과」에서 본다.

## 2. 모델 세 크기

모델은 5.8장의 `model.py`를 그대로 복사해 쓴다([5.8장 §5.1](../part05-architectures/05-08-build-transformer.md#51-조립)). 파일이 5.8장의 것과 같은지는 README의 sha256 명령으로 본다. 위치 표는 GPT-1처럼 학습하고 [@Radford2018], layer normalization(LayerNorm, 층 정규화)은 GPT-2처럼 sublayer의 입력에 두고 마지막에 하나 더 둔다 [@Radford2019]. [5.6장 §4](../part05-architectures/05-06-transformer.md#4-pre-norm과-post-norm)의 pre-norm이다. 세 크기는 다음과 같다. 표의 $D$는 모델 차원, $L$은 block 수, $h$는 attention head 수다. 셋 모두 vocabulary 크기 $V = 4096$, 위치 표의 행 수 $T = 256$이고, block 안 feed-forward network의 가운데 차원 $d_{\text{ff}}$는 $4D$다. 크기 이름 L과 block 수 $L$은 서로 다른 것이다.

| 크기 | $D$ | $L$ | $h$ | parameter | token embedding + LM head의 몫 | learning rate |
|---|---|---|---|---|---|---|
| S | 64 | 2 | 4 | 644,864 | 0.819 | $2 \times 10^{-3}$ |
| M | 128 | 4 | 4 | 1,878,784 | 0.560 | $2 \times 10^{-3}$ |
| L | 256 | 6 | 8 | 6,905,856 | 0.304 | $1 \times 10^{-3}$ |

parameter 수는 [5.6장 §6.1](../part05-architectures/05-06-transformer.md#61-block-하나의-parameter)의 block 하나 $12D^2 + 13D$와 [5.8장 §5.2](../part05-architectures/05-08-build-transformer.md#52-parameter-손-계산)의 나머지 항으로 손으로 셀 수 있다.

$$N = \underbrace{VD}_{\text{token embedding}} + \underbrace{TD}_{\text{위치}} + L(12D^2 + 13D) + \underbrace{2D}_{\text{마지막 LayerNorm}} + \underbrace{DV + V}_{\text{LM head}}$$

$N$은 parameter 수이고, $V$·$T$·$D$·$L$은 표 앞에서 정한 그대로다.

```python
V, T = 4096, 256
for name, D, L in [("S", 64, 2), ("M", 128, 4), ("L", 256, 6)]:
    tok, pos, head = V * D, T * D, D * V + V            # token embedding, 위치 embedding, LM head(bias 포함)
    blocks = L * (12 * D * D + 13 * D)                  # block 하나에 12D² + 13D (d_ff = 4D)
    total = tok + pos + blocks + 2 * D + head           # 2D는 마지막 LayerNorm
    print(f"{name}: {total:,}, token embedding + LM head {(tok + head) / total:.3f}, block {blocks / total:.3f}")
```

```text
S: 644,864, token embedding + LM head 0.819, block 0.155
M: 1,878,784, token embedding + LM head 0.560, block 0.422
L: 6,905,856, token embedding + LM head 0.304, block 0.686
```

`compare.py`가 모델을 만들어 센 수도 세 크기 모두 이 값과 같았다. S에서는 parameter의 82%가 token embedding과 LM head에 있다. 두 matrix(행렬)는 $V \cdot D$로 $D$에 비례해 늘고, block 전체는 $L(12D^2 + 13D)$로 block 수 $L$과 대략 $D^2$에 비례해 는다. 그래서 $D$가 작고 block이 적을수록 vocabulary 쪽 몫이 크다. L에서는 그 몫이 30%로 준다.

입력 embedding과 LM head를 같은 matrix로 묶는 weight tying([5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying))은 쓰지 않는다. GPT-1은 입력 token embedding matrix를 출력 distribution(분포)을 계산하는 데에도 썼다 [@Radford2018]. 이 장은 5.8장의 모델을 그대로 쓰고, §1.3의 두 행이 따로 움직이는 것을 보려고 묶지 않는다. 묶었다면 S의 parameter는 $VD = 262{,}144$개 줄어 원래의 59%가 된다.

학습 전 첫 점검은 첫 loss가 $\log V$ 근처인지다([5.8장 §5.4](../part05-architectures/05-08-build-transformer.md#54-첫-loss-점검)). $\log 4096 \approx 8.318$이다. 실행 전에 「모든 크기·seed에서 학습 전 validation NLL과 첫 step의 train loss가 $8.318 \pm 0.3$ 안」을 가설 H2로 세웠다. 일곱 run의 학습 전 validation NLL은 8.4626~8.5022, 첫 step train loss는 8.4631~8.5049로 모두 그 안이었다. 모두 $\log 4096$보다 0.14~0.19 높다. 학습 전 logit은 0이 아니라 흩어져 있어서다. 위치마다 logit이 normal distribution(정규 분포)에 가깝게 standard deviation(표준편차) $\sigma$로 흩어지고 정답과 상관없으면 평균 NLL은 대략 $\log V + \sigma^2/2$다. token 하나의 NLL은 logit $V$개의 logsumexp에서 정답 logit을 뺀 값이다([4.4장 §3.2](../part04-deep-learning/04-04-loss-functions.md#32-nncrossentropyloss는-logit을-받는다)). logit이 정답과 상관없으면 정답 logit은 평균 0이고, logsumexp는 다음 값에 가깝다.

$$\log \sum_{k=1}^{V} e^{z_k} \approx \log\left(V \cdot \mathbb{E}\left[e^{z}\right]\right) = \log V + \frac{\sigma^2}{2}$$

$z_k$는 token $k$의 logit, $z$는 평균 0·standard deviation $\sigma$인 normal distribution을 따르는 logit 하나, $\mathbb{E}$는 그 distribution의 expectation(기댓값)이다. 뒤의 등호는 그런 $z$에서 $\mathbb{E}[e^{z}]$가 $e^{\sigma^2/2}$이기 때문이다. 학습 전 세 크기의 $\sigma$는 0.58 안팎이었고, 그러면 $8.318 + 0.58^2/2 \approx 8.49$다. 이 $\sigma$는 [5.8장 §5.4](../part05-architectures/05-08-build-transformer.md#54-첫-loss-점검)의 어림과 같다. 학습 전 마지막 LayerNorm(weight 1, bias 0)은 LM head의 입력을 원소의 제곱 평균 1로 맞추므로, LM head의 기본 초기화만으로 $\sigma^2$이 $1/3 + 1/(3D)$ 근처가 되어 $D$와 거의 상관없다.

그래서 학습 전 logit의 흩어짐은 embedding이 아니라 LM head와 마지막 LayerNorm이 정한다. CPU에서 seed 5로 초기화한 S를 validation의 앞 16창(§3)에 넣어 재면, token embedding의 weight를 10배로 키워도 $\sigma$는 0.582 그대로였다. LM head의 weight나 마지막 LayerNorm의 weight를 3.5배로 키우면 $\sigma$는 2.02가 되고, 학습 전 NLL은 10.364로 $\log V$보다 2.05 높았다.

## 3. token Dataset

[4.11장 §1.5](../part04-deep-learning/04-11-build-training-loop.md#15-dataset-하위-클래스와-dataloader)의 `Dataset` 하위 클래스 모양을 그대로 쓴다. 이야기를 이어 붙인 긴 token 열에서 $T$칸 간격으로 길이 $T + 1$인 창을 자르고, 창 하나에서 입력(앞 $T$개)과 정답(한 칸 민 $T$개)을 꺼낸다([7.2장 §1.3](../part07-language-models/07-02-llm-generation.md#13-logits의-위치와-다음-token)). 창끼리 입력은 겹치지 않는다. 이야기 넷을 이은 작은 열로 본다.

```python
import torch
from torch.utils.data import DataLoader, Dataset

class TokenWindows(Dataset):
    def __init__(self, ids, T):
        self.ids, self.T = ids, T
    def __len__(self):
        return (len(self.ids) - 1) // self.T
    def __getitem__(self, i):                          # 창 하나 = (입력, 한 칸 민 정답)
        w = self.ids[i * self.T: i * self.T + self.T + 1]
        return w[:-1], w[1:]

EOT = 0                                                        # <|endoftext|>의 id
stories = [[11, 12, 13], [21, 22, 23, 24, 25], [31, 32], [41, 42, 43, 44]]
ids = torch.tensor([t for s in stories for t in s + [EOT]])     # 이야기마다 끝에 <|endoftext|>
ds = TokenWindows(ids, T=4)
print(len(ids), len(ds), [(x.tolist(), y.tolist()) for x, y in (ds[i] for i in range(len(ds)))])
x, y = next(iter(DataLoader(ds, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(5))))
print(tuple(x.shape), x.tolist(), y.tolist())
```

```text
18 4 [([11, 12, 13, 0], [12, 13, 0, 21]), ([21, 22, 23, 24], [22, 23, 24, 25]), ([25, 0, 31, 32], [0, 31, 32, 0]), ([0, 41, 42, 43], [41, 42, 43, 44])]
(2, 4) [[0, 41, 42, 43], [21, 22, 23, 24]] [[41, 42, 43, 44], [22, 23, 24, 25]]
```

token 18개에서 길이 5 창이 4개 나왔다. 창 $i$는 $iT$에서 시작해 $T + 1$개를 읽으므로 이웃한 창은 token 하나를 나눠 갖는다. 앞 창의 마지막 정답이 다음 창의 첫 입력이다. 세 번째 창 `[25, 0, 31, 32]`는 둘째 이야기의 끝, `<|endoftext|>`, 셋째 이야기의 시작을 함께 담는다. 이렇게 짧은 문서 여럿을 고정 길이 창 하나에 이어 담는 것을 sequence packing이라 한다. `DataLoader`는 창 둘을 쌓아 `(B, T)` 입력과 정답을 만든다.

GPT-3도 문서가 2,048 token보다 짧으면 여러 문서를 한 sequence(시퀀스)에 이어 담아 늘 2,048 token 창으로 학습했다 [@Brown2020]. 여러 문서를 담은 sequence에 따로 mask(마스크)를 걸지 않고, 문서 사이를 EOS로 구분해 그 token으로 나뉜 문맥이 서로 상관없다는 것을 모델이 알아내는 데 필요한 정보를 주었다 [@Brown2020]. 이 장도 같다. 창 안에서 셋째 이야기의 첫 token을 맞히는 위치는 둘째 이야기의 끝과 `<|endoftext|>`를 본다. 이야기 경계를 막는 mask는 없다. causal mask는 창 안의 앞 위치를 모두 보게 하므로([5.5장 §5.1](../part05-architectures/05-05-attention.md#51-causal-mask)) 새 이야기의 위치도 attention으로 앞 이야기를 본다. 앞 이야기를 무시할지는 모델이 학습으로 익혀야 하고, 얼마나 익혔는지는 이 장에서 재지 않았다.

다른 방법도 있다. 이야기마다 창을 따로 만들고 남는 자리를 padding(패딩)으로 채우면 이야기가 섞이지 않지만, padding 자리에는 맞힐 정답이 없어 그만큼의 계산이 학습에 쓰이지 않는다. 이 장의 이야기는 평균 799 byte, 곧 약 200 token이라 256 token 창마다 빈자리가 많이 남는다. causal mask에 더해 같은 창 안의 다른 문서 사이 attention을 막는 mask를 걸 수도 있다. Llama 3는 이런 mask를 썼고, 표준 pre-training(사전학습)에서는 영향이 작았지만 매우 긴 sequence의 continual pre-training(추가 사전학습, [8.5장](08-05-continual-pretraining.md))에서는 중요했다고 보고했다 [@Grattafiori2024].

실제 데이터에서는 train 열 5,296,702 token에서 길이 257 창이 20,690개 나온다. batch 32로 나누면 epoch당 646 step이고 남는 창 18개는 버린다. validation 열에서는 창이 1,087개 나온다. 3,000 step은 $3000 / 646 = 4.64$ epoch이다.

`train.py`는 `DataLoader`를 쓰지 않는다. epoch의 첫 step마다 `torch.randperm(len(ds), generator=g)`로 창 순서를 뽑고, `dataset.py`의 `collate`로 그 순서의 창 32개를 쌓아 `(B, T)` 입력과 정답을 만든다. 이 순서를 checkpoint에 담아 두면 epoch 도중에 끊어도 같은 창부터 이어 갈 수 있다(§5).

## 4. training loop

한 step은 [4.11장 §4](../part04-deep-learning/04-11-build-training-loop.md#4-학습-루프)·[5.8장 §6.1](../part05-architectures/05-08-build-transformer.md#61-학습-루프)과 같다. 창 32개를 꺼내 forward하고, 모든 위치의 cross-entropy를 평균하고, gradient를 지우고, backward하고, gradient norm(노름)을 자르고, optimizer와 scheduler를 한 걸음씩 옮긴다. 설정은 GPT 계열의 학습 설정을 따랐다.

| 항목 | 이 장 | 참고 |
|---|---|---|
| optimizer | AdamW, betas $(0.9, 0.95)$, weight decay 0.1. decay를 거는 범위는 이 장이 정한 대로 모든 parameter | GPT-3는 Adam $\beta_1 = 0.9$, $\beta_2 = 0.95$로 학습했고 [@Brown2020], 크기 여덟 모델 모두에 weight decay 0.1을 썼다 [@Brown2020] |
| learning rate | 처음 150 step(5%)에 선형으로 올리고 cosine으로 0까지 | GPT-1은 처음 2,000 update에 0에서 선형으로 올린 뒤 cosine으로 0까지 내렸다 [@Radford2018] |
| gradient clipping(기울기 클리핑) | 전체 norm 1.0 | GPT-3도 gradient의 전체 norm을 1.0으로 잘랐다 [@Brown2020] |
| batch | 창 32개 × 256 token = 8,192 token | |
| dtype(데이터 타입) | float32 | |

이 장은 param group을 나누지 않으므로 decay가 embedding을 포함한 weight matrix뿐 아니라 bias·LayerNorm에도 걸린다. 흔히는 weight에만 걸고 bias는 빼며, normalization(정규화) parameter는 문서마다 다르게 다룬다([4.6장 §6.2](../part04-deep-learning/04-06-regularization-normalization.md#62-bias와-normalization-parameter)). LM head의 bias가 decay를 받는 것은 이 선택 때문이다. 예약 token의 입력 행은 embedding의 weight라, [4.6장 §6.3](../part04-deep-learning/04-06-regularization-normalization.md#63-param-group으로-나누기)처럼 param group을 나눠도 decay group에 들어 이 장과 같은 배율로 준다.

[4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)에서 본 대로 AdamW는 weight decay를 loss의 gradient로 정하는 갱신과 떼어 둔다 [@Loshchilov2019]. §1.3의 예약 token 입력 행에서 loss의 gradient가 0인 것은 입력 embedding이 batch에 나온 id의 행에만 gradient를 주기 때문이다. 그 행이 step마다 정확히 $1 - \gamma\lambda$배로 주는 것은 AdamW의 decay가 moment 밖에 있기 때문이다. L2 penalty를 쓰는 Adam이었다면 gradient가 0인 weight는 step마다 learning rate만큼 준다([4.5장 §4.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#43-adamw)의 「핵심」). learning rate schedule(학습률 스케줄)은 [4.5장 §5.2](../part04-deep-learning/04-05-optimizers-learning-rate.md#52-step-decay와-cosine)의 cosine annealing과 [4.5장 §5.3](../part04-deep-learning/04-05-optimizers-learning-rate.md#53-warmup)의 warmup(워밍업)을 함수 하나로 쓰고 `LambdaLR`에 넘긴다. `LambdaLR`은 param group의 learning rate를 처음 learning rate × 그 함수의 값으로 둔다 [@PyTorch2026f].

```python
import math

def lr_lambda(steps):                                  # warmup 5%, 그 뒤 cosine으로 0까지
    warm = max(1, steps // 20)
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm)))

f = lr_lambda(3000)
print([(s, f"{2e-3 * f(s):.2e}") for s in (0, 74, 149, 150, 1575, 2999)])
for lr in (2e-3, 1e-3):
    print(f"lr {lr:g}: decay만 받은 행의 배율 {math.prod(1 - lr * f(s) * 0.1 for s in range(3000)):.4f}")
```

```text
[(0, '1.33e-05'), (74, '1.00e-03'), (149, '2.00e-03'), (150, '2.00e-03'), (1575, '1.00e-03'), (2999, '6.08e-10')]
lr 0.002: decay만 받은 행의 배율 0.7407
lr 0.001: decay만 받은 행의 배율 0.8606
```

learning rate는 step 149에서 최댓값 $2 \times 10^{-3}$에 이르고, 남은 2,850 step의 가운데인 step 1,575에서 절반이 되며, 마지막 step에서 거의 0이다. 첫 step이 0이 아닌 것은 함수가 $(s + 1)/150$이기 때문이다. 출력의 마지막 두 줄은 gradient를 한 번도 받지 않은 행이 3,000 step 동안 AdamW의 decay만 받으면 처음의 몇 배가 되는지다. S·M의 learning rate로는 0.7407배, L로는 0.8606배다.

`clip_grad_norm_`은 모든 parameter의 gradient를 한 vector(벡터)로 이은 것처럼 전체 norm을 계산해 그 norm이 1.0을 넘으면 1.0에 맞춘다 [@PyTorch2026h]. norm을 자르는 방식은 [4.7장 §5.1](../part04-deep-learning/04-07-training-stability.md#51-norm을-자르기와-원소를-자르기)에 있다. 250 step마다 validation 창 1,087개 전체의 평균 NLL과 perplexity $e^{\text{NLL}}$을 잰다([7.4장 §2.1](../part07-language-models/07-04-language-model-evaluation.md#21-정의-cross-entropy의-exp)). 그 사이의 step마다 train loss를 기록하고, 250 step마다 그 평균을 찍는다.

mixed precision(혼합 정밀도)과 gradient accumulation(기울기 누적)은 쓰지 않는다([4.8장 §5](../part04-deep-learning/04-08-gpu-memory.md#5-mixed-precision), [4.8장 §6](../part04-deep-learning/04-08-gpu-memory.md#6-gradient-accumulation)). 가장 큰 L도 창 32개를 float32로 한 번에 계산할 수 있었고, 전체 실행의 peak memory footprint가 7.07 GiB였다.

## 5. checkpoint와 이어 학습

checkpoint에는 [4.10장 §1.1](../part04-deep-learning/04-10-checkpoints-selection.md#11-이어-학습용과-배포용)의 이어 학습용 항목을 모두 담는다. 여러 항목은 dictionary로 묶어 `torch.save`로 저장한다 [@PyTorch2026j].

| 키 | 담는 것 | 이어 갈 때 |
|---|---|---|
| `model` | parameter | `model.load_state_dict` |
| `optimizer` | AdamW의 두 moment와 step 수, learning rate 같은 설정 | `opt.load_state_dict` |
| `scheduler` | `LambdaLR`이 센 step 수 | `sch.load_state_dict` |
| `step` | 마친 step 수 | 루프의 시작 step |
| `rng` | torch 전역 RNG 상태 | `torch.set_rng_state` |
| `data` | 이번 epoch의 창 순서, 창 순서 generator의 상태 | 그 순서의 다음 batch부터, `g.set_state` |
| `config` | 크기와 학습 설정 | `build(config)`로 같은 모델을 다시 만든다 |

`LambdaLR`의 `state_dict`는 learning rate 함수가 callable object일 때만 그것을 저장하고, 함수나 lambda는 저장하지 않는다 [@PyTorch2026f]. 그래서 이어 갈 때는 같은 `lr_lambda`로 scheduler를 다시 만든 뒤 상태만 넣는다. 순서는 [4.10장 §1.3](../part04-deep-learning/04-10-checkpoints-selection.md#13-저장하고-불러오는-법)과 같다. model·optimizer·scheduler를 먼저 만들고 `torch.load`로 읽은 상태를 넣는다. PyTorch 2.11의 `torch.load`는 `weights_only=True`가 기본이고 [@PyTorch2026j], 이때는 tensor·기본형·dictionary 같은 정해진 형만 불러온다 [@PyTorch2026j]. 이 장의 checkpoint는 그런 형으로만 이루어져 기본값으로 읽힌다.

4.10장의 표에서 generator의 상태는 RNG 상태 행에 있지만, 이번 epoch의 순서 자체는 없다. 4.11장은 epoch이 끝난 뒤에 끊었고, 이 장은 epoch 646 step의 도중에서도 끊는다. 창 순서는 epoch의 첫 step에서 generator로 한꺼번에 뽑으므로, 도중에 저장한 generator 상태는 이미 이번 순서를 뽑은 뒤의 상태다.

```python
import torch

g = torch.Generator().manual_seed(5)
order = torch.randperm(6, generator=g)                 # epoch 0의 창 순서
state = g.get_state()                                  # epoch 0 도중에 저장한 generator 상태
print("epoch 0:", order.tolist())
g2 = torch.Generator()
g2.set_state(state)
print("상태만 복원해 다시 뽑은 순서:", torch.randperm(6, generator=g2).tolist())
print("epoch 1:", torch.randperm(6, generator=g).tolist())
```

```text
epoch 0: [5, 0, 1, 3, 4, 2]
상태만 복원해 다시 뽑은 순서: [4, 3, 1, 2, 0, 5]
epoch 1: [4, 3, 1, 2, 0, 5]
```

generator 상태만 복원해 순서를 다시 뽑으면 epoch 0이 아니라 epoch 1의 순서가 나온다. 그래서 checkpoint에 이번 epoch의 순서를 함께 담고, 이어 갈 때는 그 순서에서 step을 646으로 나눈 나머지 번째 batch부터 쓴다. 다음 epoch부터는 복원한 generator로 새 순서를 뽑는다. 이 모델에는 dropout(드롭아웃)이 없어 training loop가 torch 전역 RNG를 쓰는 곳이 없지만, 4.10장의 표대로 전역 RNG 상태도 담는다. `torch.get_rng_state`는 CPU RNG의 상태를 `ByteTensor`로 돌려준다 [@PyTorch2026j].

이어 간 학습이 끊지 않은 학습과 같은지 [4.11장 §6.2](../part04-deep-learning/04-11-build-training-loop.md#62-이어-간-학습이-끊지-않은-학습과-같은가)처럼 확인한다. CPU에서 S를 seed 5로 300 step 학습하되, (가) 새 프로세스에서 끊지 않고 300 step, (나) 새 프로세스에서 150 step을 학습하고 저장한 뒤 끝내고, (다) 또 새 프로세스에서 그 checkpoint를 불러 151~300 step을 학습한다. 150 step은 epoch 0의 도중이다. (가)와 (다)를 비교하면 다음과 같았다.

```text
이어 학습(CPU, S seed 5, 300 step, 150에서 끊음): parameter 최대 절대 차이 0.0, AdamW 상태 최대 절대 차이 0.0
```

parameter도 AdamW의 두 moment와 step 수도 정확히 같았다. 같은 기계·같은 PyTorch·CPU에서 확인한 결과다. PyTorch는 릴리스·commit·플랫폼이 다르거나 CPU와 graphics processing unit(GPU, 그래픽 처리 장치) 사이에서는 같은 seed로도 완전한 재현을 보장하지 않는다 [@PyTorch2026].

checkpoint는 model만 저장한 것보다 크다. 이어 학습용 checkpoint는 optimizer의 `state_dict`도 담아야 해서 model만 저장한 것보다 2~3배 커지곤 한다고 PyTorch 튜토리얼은 쓴다 [@PyTorch2026j]. 이 장의 L `step3000.pt`는 83,137,546 byte로, parameter 6,905,856개를 float32로 담은 27,623,424 byte의 3.010배였다. AdamW가 parameter마다 parameter와 같은 크기의 moment 둘을 두기 때문이다. 나머지 267,274 byte 가운데 165,520 byte는 train 창 20,690개의 순서를 int64로 담은 몫이다.

## 6. 생성

[7.2장 §2.1](../part07-language-models/07-02-llm-generation.md#21-고르고-붙이고-다시-넣는다)의 루프를 그대로 쓴다. prompt를 token 열로 바꿔 넣고, 마지막 위치의 logit으로 다음 token을 골라 붙인 뒤 열 전체를 다시 넣는다. `<|endoftext|>`가 나오면 멈추고, prompt와 생성을 합친 길이가 위치 표의 행 수 $T = 256$을 넘지 않게 한다. key-value cache(KV cache)는 쓰지 않는다.

decoding(디코딩) 규칙은 둘이다. greedy decoding은 logit이 가장 큰 token을 고른다. sampling은 logit을 temperature(온도) $\tau = 0.8$로 나누고([7.3장 §4.2](../part07-language-models/07-03-decoding.md#42-temperature)), 확률이 큰 40개만 남겨 다시 나눈 확률에서 뽑는다([7.3장 §5.1](../part07-language-models/07-03-decoding.md#51-top-k-sampling)). $k = 40$은 GPT-2 논문이 부록의 sample을 만들 때 쓴 값이고 [@Radford2019], $\tau = 0.8$은 이 책이 고른 값이다. vocabulary 8개로 규칙을 확인한다.

```python
import torch

logits = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5])   # vocabulary 8개
g = torch.Generator().manual_seed(5)

def sample(logits, tau=0.8, k=4):
    vals, idx = (logits / tau).topk(k)                 # 큰 k개만 남긴다
    return int(idx[torch.multinomial(torch.softmax(vals, -1), 1, generator=g)])

picks = torch.tensor([sample(logits) for _ in range(1000)])
print(torch.bincount(picks, minlength=8).tolist())
print([round(v, 3) for v in torch.softmax(logits[:4] / 0.8, -1).tolist()])     # 큰 4개의 확률
```

```text
[528, 271, 127, 74, 0, 0, 0, 0]
[0.506, 0.271, 0.145, 0.078]
```

큰 4개 밖의 id 4~7은 1,000번 가운데 한 번도 뽑히지 않았다. 4개의 빈도 0.528·0.271·0.127·0.074는 다시 나눈 확률 0.506·0.271·0.145·0.078과 비슷하다. `generate.py`는 같은 규칙을 $k = 40$으로 쓰고, 뽑기는 CPU의 `torch.Generator`를 seed 5로 두고 한다. 그래서 같은 device(장치)에서 같은 checkpoint와 같은 prompt를 주면 같은 글이 나온다.

## 7. 크기와 학습량 비교

세 크기를 같은 데이터·같은 3,000 step으로 학습하고 validation NLL을 250 step마다 쟀다.

![세 크기의 validation NLL 곡선](../figures/08-06-val-nll.svg)

그림: 세 크기의 validation NLL. 굵은 선이 seed 5, 가는 선이 S·M의 seed 6·7이다. 학습 전 값(약 8.5)은 그리지 않았다.

| step | S | M | L |
|---|---|---|---|
| 250 | 4.3563 | 3.9161 | 3.7579 |
| 1,000 | 3.5323 | 2.8992 | 2.6625 |
| 3,000 | 3.1628 | 2.5030 | 2.2399 |

표: seed 5의 validation NLL(nat).

세 크기 모두 처음 250 step에 8.5 근처에서 4 안팎까지 가장 많이 내려가고, 그 뒤로는 내려가는 폭이 줄어든다. 마지막 500 step에 줄어든 양은 S 0.0094, M 0.0143, L 0.0121이다. cosine annealing이 끝으로 갈수록 learning rate를 0에 가깝게 내리므로 곡선이 평평해진다. step 250부터 3,000까지 250 step마다 잰 모든 점에서 L < M < S였고, S·M은 seed 6·7에서도 모든 점에서 M < S였다. step 3,000에서 S와 M의 차이는 0.660, M과 L의 차이는 0.263이다. seed를 바꾼 세 run의 최댓값과 최솟값의 차이는 S 0.022, M 0.040으로 S와 M의 차이보다 훨씬 작다. L은 seed 5 하나만 돌렸다.

seed 5 run의 step 250·1,000·3,000 checkpoint로 「Once upon a time」을 이어 쓰게 했다. sampling은 $\tau = 0.8$, top-k 40, seed 5이고 80 token까지만 만든다. ↵는 줄바꿈이다.

- **S**
    - step 250: Once upon a time, Tim.↵He is very proud day, she took the big dog named Tim. She saw a big forest her toy car with her little girl named Tim wanted to see the best friends. It was a little boy named Tim decided to the tree, Tim, there was a shiny to the park. You. Tom. He thought for everyone was a little boy named Lily tried to play.↵
    - step 1,000: Once upon a time, there was a special little boy named Max. Spot liked to find a big box in the ball.↵His home. The rabbit wanted to play with his friends, Spot was time, but his friends. He was a great great time for his friend, but it. He walked through the ball. Bob was inside. Tim learned that Max was not wait for a new toy with the tree.
    - step 3,000: Once upon a time, there was a little girl named Sally. One day, she went to the park with her mom, and he jumped to the toy. One day, Lily saw the girl named Lisa. She went to the store and asked, "I will be careful not for help you?"↵Kitty looked at the water and said, "Yes, Sally. I'm glad you want to clean. Let's
- **M**
    - step 250: Once upon a time, there was a girl named Spot and a little girl named Tim and the bird. The boy.↵One day, he picked up and had a big tree. He tried to get the tree had a big tree and he was sitting with a little boy and Tim.↵One day, Tim was very high. He was not know how her. He said, "Yes, we can play with
    - step 1,000: Once upon a time, there was a happy little girl named Mia. They lived in a big house with a kind girl named Lily. Ben had a fun day of fun day. Lily was not happy at her friend.↵Lily's mom saw the red ball. She said, "Hi, Lily, please! Can you sing?" Lily said, "Yes, but be careful. Can we learn to play together."
    - step 3,000: Once upon a time, there was a wise old little cat named Tom. Tom loved to help people. He would sit in the garden and have fun together.↵One day, Tom and his friends started to play together. They were very sad and playing, but Tom did not want to move. He didn't want to leave his friends. But they played by the water, and Tom would not listen. They all
- **L**
    - step 250: Once upon a time, there was a magic cat. One day, Tim felt a small bird named Tim was a little boy named Mr. One day, Tim's mom said, "Yes, Tim saw a big fish. I am sorry, "Hey, "Yes, you, I am a hole?"↵The little rabbit said, "Let's house, "I need a little bird called to play. I
    - step 1,000: Once upon a time, there was a family named Sam. Sam loved to play with his toys all day long. One day, she woke up a big box, and blew the box away.↵They both started to fight, and Sam, and Fred started to fight over the box. They were very careful and have fun." Sam nodded and agreed.↵Finally, they found the box and felt proud. He said
    - step 3,000: Once upon a time, there was a beautiful cat. The cat loved to play with his ball. One day, the cat saw a hungry, so she decided to eat a snack.↵The cat took a big cake and ate the cake. It would be a fun party for the cake. The cat's friends were very happy. They played all day long.↵But then, something unexpected happened. The cake started

step 250에서는 세 크기 모두 `named Tim`, `One day`, `said` 같은 이야기 글의 흔한 조각을 늘어놓는다. M과 L은 첫 문장을 `there was a …`로 시작하지만, 그다음부터 주어와 서술어가 맞지 않고 인물이 문장마다 바뀐다. step 1,000에서는 세 크기 모두 첫 문장 `there was a … named …`가 문법에 맞고, 그 뒤 문장에서 인물과 대명사가 어긋난다. step 3,000의 S는 인물 이름이 Sally·Lily·Lisa·Kitty로 바뀌고 `"I will be careful not for help you?"`처럼 깨진 문장이 남는다. 같은 step의 M은 Tom이라는 인물을 80 token 내내 잇는다. L은 고양이와 케이크로 사건을 이어 가지만 `the cat saw a hungry`처럼 단어가 빠진 곳이 있다.

prompt 하나, sampling seed 하나로 만든 글이므로 이 목록만으로 크기의 우열을 정하지 않는다. 크기의 차이는 위의 validation NLL로 본다. 이 글들에서 보이는 것은 학습량에 따라 무엇이 먼저 생기는지다. 이야기 글의 단어와 첫머리 꼴이 먼저 나오고, 문장 안의 문법, 문장 사이에 인물을 잇는 일이 그 뒤를 따른다. TinyStories 논문도 GPT-4 채점에서 문법(grammar) 점수가 다른 점수보다 이른 단계에서 정체하고, 문법은 비교적 작은 모델도 익히지만 일관성(consistency)과 창의성(creativity)은 더 큰 크기에서 나타난다고 보고했다 [@Eldan2023]. 그 결과는 원 TinyStories train 데이터와 GPT-4 채점의 조건이라 이 장의 수치와 나란히 놓지 않는다.

step 3,000 checkpoint로 prompt와 합쳐 256 token까지 이어 쓰게 하면, 세 크기 모두 세 prompt에서 `<|endoftext|>`를 내고 멈췄다. prompt는 「Once upon a time」, 「Tom and his mom went to the park.」, 「The little cat was sad because」 셋이고, 멈출 때까지 만든 token은 이 순서로 S 102·103·31개, M 200·119·83개, L 151·98·93개였다. greedy로 「Once upon a time」을 이어 쓰게 하면 세 크기 모두 같은 구절을 반복하다 멈췄다. S는 `You are not nice.`를, M은 `a big tree with a big, red ball`이 든 문장을, L은 `be careful`을 반복했다([7.3장 §2.3](../part07-language-models/07-03-decoding.md#23-반복)). 전체 글은 `compare.py`의 출력에 있다.

크기 비교에는 learning rate 차이가 섞여 있다. S·M은 $2 \times 10^{-3}$, L은 $1 \times 10^{-3}$이다. 같은 learning rate로 세 크기를 비교하는 일은 「바꿔 보기」 6에 둔다. 학습 token은 세 크기 모두 24,576,000개라, parameter 하나당 S 38.1개, M 13.1개, L 3.6개다. 정해진 계산 예산을 모델 크기와 학습 token에 어떻게 나누는지는 12.5장에서, 학습 계산량을 어림하는 법은 14.1장에서 본다.

## 실행 결과

`compare.py`가 낸 수치를 모은다. 학습은 MPS, 이어 학습 확인은 CPU에서 했다.

| 항목 | S | M | L |
|---|---|---|---|
| parameter | 644,864 | 1,878,784 | 6,905,856 |
| 학습 token / parameter | 38.1 | 13.1 | 3.6 |
| 학습 전 validation NLL | 8.5016 | 8.5022 | 8.4708 |
| 첫 step train loss | 8.4990 | 8.5049 | 8.4835 |
| step 3,000 validation NLL | 3.1628 | 2.5030 | 2.2399 |
| step 3,000 perplexity | 23.64 | 12.22 | 9.39 |
| step 3,000 train NLL | 3.1004 | 2.3795 | 2.0051 |
| validation − train | 0.0623 | 0.1235 | 0.2348 |
| seed 6·7의 step 3,000 validation NLL | 3.1411, 3.1518 | 2.5063, 2.4667 | — |

표: 마지막 행 말고는 seed 5 run의 값이다. NLL은 nat이고, validation − train은 반올림 전 값으로 뺐다.

실행 전에 세운 가설은 둘이다. H1은 「step 3,000의 validation NLL이 seed 5에서 L < M < S이고, S·M은 seed 6·7에서도 M < S」다. 이 크기 순서는 이 책의 원고로 같은 세 크기를 1,500 step 학습한 시험 실행에서 본 순서를 그대로 가설로 삼은 것이다. H2는 「모든 크기·seed에서 학습 전 validation NLL과 첫 step train loss가 $8.318 \pm 0.3$ 안」이다. 둘 다 성립했다.

train NLL은 step 3,000의 모델로 validation 창 수와 같은 1,087개의 train 창을 같은 간격으로 골라 잰 값이다. 「만들 것」 출력의 train loss는 마지막 250 step의 batch마다 그때의 모델로 잰 loss의 평균이라 이 값과 다르다. 그래서 train과 validation의 차이는 마지막 모델 하나로 두 쪽을 같은 방식으로 잰 이 값으로 본다. 세 크기 모두 train NLL이 validation NLL보다 낮고, 그 차이는 크기를 따라 0.0623, 0.1235, 0.2348로 커졌다. 학습은 train 글을 4.64번 돌았다. train과 validation의 차이가 커지는 것은 [3.5장 §2.1](../part03-ml-basics/03-05-overfitting-generalization.md#21-두-가지-실패)의 overfitting(과적합) 쪽으로 가는 신호다. 그래도 이 장의 세 크기에서는 validation NLL도 크기를 따라 낮아졌으므로, 큰 모델이 처음 보는 글에서도 더 나았다.

예약 token 셋(id 1~3)의 두 행은 §1.3의 작은 모델에서 본 대로 움직였다.

| 항목 | S | M | L |
|---|---|---|---|
| decay만 받았을 때의 배율 $\prod_t (1 - \gamma_t\lambda)$ | 0.7407 | 0.7407 | 0.8606 |
| 입력 행과 「처음 값 × 배율」의 최대 절대 차이 | 6.10e-06 | 6.10e-06 | 1.39e-05 |
| 예약 token 셋의 head bias | −1.705, −1.658, −1.604 | −1.836, −1.889, −1.885 | −1.024, −1.046, −1.114 |
| special token 넷을 뺀 4,092개 token의 head bias 평균(최소) | −0.314(−1.755) | −0.306(−1.914) | −0.177(−1.118) |
| validation 열 앞쪽 64창에서 예약 token 셋의 확률 합, 위치 평균 | 1.08e-07 | 2.93e-07 | 3.68e-07 |

표: $\gamma_t$는 step $t$의 learning rate, $\lambda$는 weight decay 0.1이다.

입력 행은 3,000 step 뒤에도 처음 값에 배율을 곱한 값과 float32의 반올림 수준에서 같았다. gradient를 한 번도 받지 않고 weight decay로만 줄었다는 뜻이다. head bias는 예약 token 셋의 평균이 보통 token의 평균보다 0.9~1.6 낮고, 보통 token 가운데 가장 낮은 값과 비슷한 수준이다. 모델이 이 셋에 주는 확률은 위치 평균으로 합해도 $10^{-7}$ 수준이다. 확률은 bias만이 아니라 logit 전체로 정해진다. logit은 LM head의 행과 마지막 hidden state(은닉 상태)의 dot product(내적)에 bias를 더한 값이고([5.4장 §6.1](../part05-architectures/05-04-embeddings-tokens.md#61-출력-layer의-행도-token마다-vector다)), 그 행도 §1.3에서 본 대로 gradient를 받는다. 두 몫이 각각 얼마인지는 이 장에서 따로 재지 않았다.

throughput은 다른 MPS 학습과 MPS를 나눠 쓴 탓에 같은 크기에서도 run마다 달랐다(M 75,958~122,568 tok/s). seed 5 세 run의 throughput 비는 S : M : L = 1 : 0.56 : 0.17이고, parameter 비는 1 : 2.9 : 10.7이다.

`compare.py`를 깨끗한 새 프로세스로 두 번 돌려, 시간·throughput·메모리 줄을 뺀 출력을 비교했다. 4자리로 찍은 NLL과 세 크기의 생성 글 39개가 글자 하나 다르지 않았다. 전체 자릿수로 저장한 값은 같지 않았다. 두 실행의 NLL은 최대 $2.5 \times 10^{-7}$ 달랐다. MPS 학습은 같은 기계에서도 비트 단위로 같게 반복되지 않고, 이 장의 출력 자릿수에서만 같았다는 뜻이다. 다른 기계나 다른 PyTorch 버전에서는 찍는 자리에서도 다를 수 있다(§5).

## 바꿔 보기

`tokenizer.py`·`train.py`·`generate.py`에서 한 곳씩 바꿔 본다. 아래는 바꿀 곳과 무엇을 관찰할지만 적는다.

**1. 책 원고로 학습하기.** [8.2장 §4](08-02-language-pretraining.md#4-같은-모델-두-objective)의 `corpus.py`가 만드는 이 책의 원고로 같은 학습을 한다. 바꿀 곳은 `tokenizer.py`의 `prepare`가 `split(stories())`로 train과 validation의 이야기 목록을 받는 줄이다. 그 자리에 `corpus.py`의 `chapters()`로 읽은 원고를 8.2장처럼 95% 지점 앞의 문단 경계에서 train과 validation으로 나눠 넣는다. tokenizer는 원고의 train 부분으로 다시 학습한다. 8.2장의 tokenizer(special token이 없는 BPE 4,096)로 세면 train이 1,010,122 token이므로, 같은 3,000 step이면 train 글을 약 24번 돈다. 관찰할 것은 train NLL과 validation NLL의 차이가 이 장의 4.64 epoch보다 얼마나 벌어지는지와, 그때 생성 글이 어떻게 보이는지다.

**2. vocabulary 8,192.** `tokenizer.py`의 `VOCAB`을 8,192로 바꾼다. 관찰할 것은 byte/token, S에서 token embedding과 LM head의 몫, 같은 step에서의 validation NLL이다. tokenizer가 다른 두 모델의 token당 NLL은 그대로 비교하지 않는다([7.4장 §3.1](../part07-language-models/07-04-language-model-evaluation.md#31-tokenizer와-단위)). byte당 NLL로 바꿔 비교한다.

**3. KV cache.** [7.2장 §4.2](../part07-language-models/07-02-llm-generation.md#42-직접-짠-decoder에-붙이기)의 KV cache를 `generate.py`에 붙인다. 관찰할 것은 L로 200 token을 만드는 시간과, greedy로 만든 글이 cache 없이 만든 글과 같은지다.

**4. sinusoidal 위치.** `train.py`의 `config_of`에서 `"pos"`를 `"sinusoidal"`로 바꾼다. parameter가 $TD$개 줄어든다. 관찰할 것은 세 크기의 validation NLL 곡선이다.

**5. temperature와 top-k.** `generate.py`에 `--temperature 1.0 --top-k 0`(자르지 않는 sampling), `--temperature 0.5`, `--greedy`를 준다. 관찰할 것은 같은 prompt에서 이야기가 `<|endoftext|>`로 끝나기까지의 길이와 같은 구절이 반복되는지다([7.3장 §2.3](../part07-language-models/07-03-decoding.md#23-반복)).

**6. 같은 learning rate.** `train.py`의 `LR`을 세 크기 모두 $1 \times 10^{-3}$, 또는 모두 $2 \times 10^{-3}$으로 둔다. 관찰할 것은 크기 순서가 그대로인지와, L이 $2 \times 10^{-3}$에서도 안정하게 내려가는지다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| training from scratch와 continual pre-training(추가 사전학습) | 이 장은 무작위 weight에서 시작한다. continual pre-training은 이미 pre-training한 모델을 같은 방식으로 더 학습한다([8.5장](08-05-continual-pretraining.md)) |
| validation NLL과 생성 글의 품질 | validation NLL은 정답 token에 준 확률만 잰다. 이야기가 앞뒤로 이어지는지는 따로 읽어야 하고, 같은 NLL에서도 decoding 규칙에 따라 글이 달라진다 |
| epoch과 step | step은 parameter를 한 번 고치는 것이고 epoch은 train 창 전체를 한 번 도는 것이다. 이 장의 3,000 step은 4.64 epoch이다 |
| perplexity 비교 | 같은 tokenizer·같은 validation 글일 때만 비교한다. tokenizer가 다르면 token 하나가 담는 글의 양이 달라진다([7.4장 §3.1](../part07-language-models/07-04-language-model-evaluation.md#31-tokenizer와-단위)) |
| sequence packing과 padding | packing은 여러 이야기를 창 하나에 이어 담아 빈자리가 없다. padding은 이야기마다 창을 따로 두고 빈자리를 채운다 |
| 예약 token의 입력 행과 출력 행 | 입력 embedding 행은 gradient가 0이고 weight decay로만 준다. LM head 행은 softmax 때문에 logit을 낮추는 gradient를 받는다 |

> **주의** 이 장의 validation은 학습 글과 같은 파일에서 뗀 이야기다. validation NLL이 낮다는 것은 이 이야기들과 같은 종류의 글을 잘 맞힌다는 뜻이고, 다른 종류의 글에서도 그렇다는 뜻은 아니다.

## 정리

- byte-level BPE는 byte 256개에서 시작해 merge를 vocabulary 크기까지 배운다. special token은 tokenizer 학습 전에 vocabulary에 넣어 두고, `BpeTrainer`는 그것을 맨 앞(id 0부터)에 둔다. 이 장은 `<|endoftext|>`와 함께 9.8장이 쓸 token 셋을 미리 비워 두었다.
- 학습 글에 나오지 않는 token의 입력 embedding 행은 gradient가 0이라 AdamW의 decay로만 줄고, LM head 행은 softmax 때문에 logit을 낮추는 gradient를 받는다.
- 이야기를 `<|endoftext|>`로 이어 붙인 열에서 길이 $T + 1$ 창을 자르면 빈자리 없이 학습할 수 있다(sequence packing). 창은 이야기 경계를 넘는다.
- 이어 학습용 checkpoint에는 model·optimizer·scheduler·step·RNG에 더해 epoch 도중의 창 순서를 담는다. 그러면 같은 기계의 CPU에서 끊고 이은 학습이 끊지 않은 학습과 같았다.
- 같은 데이터·같은 step에서 parameter가 많은 모델일수록 validation NLL이 낮았고(L의 learning rate는 S·M의 절반이다), train과 validation의 차이도 컸다. step 3,000에서는 세 크기 모두 세 prompt에서 `<|endoftext|>`를 내고 멈췄다.
- 생성 글에서는 이야기 글의 흔한 조각(step 250)이 먼저 나오고, 첫 문장의 문법(step 1,000)이 그 뒤를 따랐다. step 3,000에도 S의 글에는 깨진 문장과 문장마다 바뀌는 인물이 남았다.

## 확인 문제

1. S 크기의 parameter 644,864개 가운데 token embedding과 LM head는 몇 개이고 몇 %인가? weight tying을 하면 S 전체의 parameter는 몇 개가 되나?
2. 학습 전 첫 loss가 $\log 4096 \approx 8.318$보다 2 넘게 높게 나왔다. 무엇을 의심하나?
3. 150 step에서 끊고 이어 간 학습이 끊지 않은 학습과 같지 않았다. checkpoint에서 빠뜨렸을 만한 상태를 셋 들고, 각각 무엇이 어긋나는지 말하라.
4. L은 step 3,000에서 validation NLL이 train NLL보다 0.2348 높았고, S는 0.0623 높았다. 4.64 epoch이라는 학습량과 함께 이 차이를 어떻게 읽나?
5. `<|user|>`(id 1)는 pre-training 글에 나오지 않는다. 입력 embedding의 행 1과 LM head의 행 1은 각각 gradient를 받나? 3,000 step 뒤 두 행은 어떻게 되어 있나?

<details>
<summary>답</summary>

1. token embedding과 LM head는 각각 다음과 같다.

    $$4096 \times 64 = 262{,}144, \qquad 64 \times 4096 + 4096 = 266{,}240$$

    합 528,384개로 81.9%다. weight tying을 하면 입력 embedding이 LM head의 weight와 같은 matrix가 되어 262,144개가 빠지고 다음 개수가 된다.

    $$644{,}864 - 262{,}144 = 382{,}720$$

    bias 4,096개는 남는다.

2. 학습 전 logit이 크게 흩어져 출력이 몇몇 token에 치우쳐 있다는 뜻이다. §2의 어림 $\log V + \sigma^2/2$로는 logit의 standard deviation $\sigma$가 2쯤일 때 2만큼 높아지고, S의 LM head weight를 3.5배로 키운 계산에서도 그랬다. 마지막 LayerNorm이 LM head에 들어가는 vector의 크기를 맞추므로 embedding의 초기화는 이 흩어짐을 바꾸지 않는다(§2). 그래서 LM head의 weight와 bias 초기화, 마지막 LayerNorm의 weight, 그리고 그것들을 바꾼 코드를 먼저 본다. weight tying을 했다면 LM head가 embedding과 같은 matrix이므로 embedding의 초기화도 본다.
3. optimizer 상태를 빠뜨리면 AdamW의 두 moment와 step 수가 0에서 다시 시작하고, 이어 간 첫 step은 learning rate도 scheduler가 처음 정한 warmup 첫 값으로 돈다(그다음 step부터 바로잡힌다). scheduler 상태를 빠뜨리면 warmup과 cosine을 처음부터 다시 센다. 창 순서를 빠뜨리고 generator 상태만 담으면 §5의 블록처럼 epoch 도중에 다음 epoch의 순서가 나와, 남은 batch가 끊지 않은 학습과 달라진다. step을 빠뜨리면 몇 step을 더 돌지와 그 순서의 몇 번째 batch부터인지를 모른다.
4. 같은 이야기를 4.64번 보았으므로 train 창은 이미 본 글이고 validation 창은 처음 보는 글이다. 차이가 크기에 따라 커진 것은 큰 모델이 train 글에만 있는 것까지 더 맞춘다는 뜻이다. L의 차이 0.2348은 S의 0.0623보다 크지만, validation NLL은 L이 S보다 $3.1628 - 2.2399 = 0.9229$ 낮다. 이 학습량에서는 train에만 맞춘 몫이 늘어난 것보다 처음 보는 글에서 NLL이 낮아진 폭이 컸다. 더 많은 epoch을 돌면 차이가 더 벌어지는지는 「바꿔 보기」 1로 본다.
5. 입력 행 1은 batch에 id 1이 없으므로 gradient가 늘 0이다. AdamW는 gradient와 상관없이 매 step $1 - \gamma_t\lambda$배로 줄이므로 3,000 step 뒤에는 처음 값의 0.7407배(S·M)나 0.8606배(L)다. LM head 행 1은 softmax 때문에 매 step gradient를 받는다. 정답이 아니므로 그 gradient는 weight 행과 bias를 모두 logit을 낮추는 쪽으로 움직이고, 학습 뒤 bias는 다른 token 대부분보다 낮다. 입력 행은 embedding까지 학습하는 fine-tuning(파인튜닝)에서 id 1이 입력에 나올 때 처음 gradient를 받는다(9.8장).

</details>

## 더 읽을거리

- [@Eldan2023] TinyStories를 만든 방법(아이 어휘의 기본 단어, 이야기마다 무작위로 고른 단어와 특징)과, 작은 모델의 생성을 GPT-4 채점으로 비교한 결과.
- [@Brown2020] 부록 B. GPT-3의 학습 설정(Adam의 $\beta$, gradient clipping, cosine과 warmup, weight decay)과 문서를 이어 담는 packing.
- [@Radford2019] byte-level BPE에 기본 vocabulary 256개면 되는 까닭과, GPT-2가 GPT-1에서 바꾼 구조(layer normalization 위치, vocabulary와 문맥 길이).
