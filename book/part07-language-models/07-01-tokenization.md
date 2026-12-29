# 7.1 tokenization

> **수준** L3 · **선수** [5.4 embedding과 token](../part05-architectures/05-04-embeddings-tokens.md) · **이 장의 질문** 글은 어떻게 토큰으로 쪼개지나? BPE·WordPiece는 무엇인가? 언어마다 토큰 수가 왜 다른가?

## 한눈에

- tokenization(토큰화)은 글을 token(토큰)의 열로 나누고 token id(토큰 ID)로 바꾸는 일이다. 단어 단위로 나누면 vocabulary(어휘)가 끝없이 커지고 처음 보는 단어가 생긴다. 글자 단위로 나누면 sequence(시퀀스)가 길어진다. subword(서브워드) tokenization은 자주 나오는 조각을 token 하나로, 드문 단어를 조각 여럿으로 나눠 그 사이를 고른다.
- byte pair encoding(BPE, 바이트 쌍 인코딩)은 기본 기호에서 시작해 가장 자주 붙어 나오는 쌍을 합치기를 반복하고, 합친 순서인 merge 목록을 배운다. 새 글은 그 merge를 배운 순서대로 적용해 나눈다. 직접 짠 BPE는 `tokenizers` 라이브러리의 `BpeTrainer`와 merge 200개가 순서까지 같았다. vocabulary가 크면 sequence는 짧아지지만 embedding(임베딩) parameter(파라미터)가 vocabulary 크기에 비례해 는다.
- byte-level BPE는 기본 기호를 byte로 둔다. byte 256개가 모두 기본 기호에 있으면 어떤 글도 byte까지는 나눌 수 있어 unknown token이 필요 없다. GPT-2가 이렇게 설계했다. SmolLM2-135M의 tokenizer(토크나이저)에는 byte 21개의 기호가 없어서 `"a\x04b"`가 `'ab'`로 돌아왔다. 학습 글에 없는 byte는 `initial_alphabet`로 넣어 주지 않으면 기본 기호에 들어가지 않는다.
- WordPiece는 단어 안 조각에 `##`를 붙이고 앞에서부터 가장 긴 조각을 고른다. Unigram은 큰 vocabulary에서 조각을 지워 가며 배우고 확률이 가장 큰 segmentation(분할)을 고른다. 이 장의 segmentation은 글을 조각으로 나눈 한 가지 방식이며, [6.7장](../part06-computer-vision/06-07-segmentation.md)의 이미지 segmentation과 다른 뜻이다. 같은 원고로 셋을 vocabulary 4,000에 맞춰 학습하자 같은 단어도 다르게 나뉘었다.
- 같은 뜻의 문장도 tokenizer에 따라 token 수가 다르다. 이 장의 예문에서 SmolLM2는 한국어 문장을 57 token, 영어 문장을 14 token으로 나눴다. SmolLM2에서 한국어 token이 많은 것은 merge가 tokenizer를 학습한 글에서 나오고, UTF-8에서 한글 한 글자가 3 byte이기 때문이다. 한국어 위주인 이 책 원고로 학습한 BPE에서는 순서가 뒤집혀 23과 32였다.

## 1. 단어도 글자도 아닌 까닭

[5.4장 §1](../part05-architectures/05-04-embeddings-tokens.md#1-token에서-vector로)에서 tokenizer가 글을 token으로 나누고 token id로 바꾸면, embedding layer(임베딩 층)가 id로 `(V, D)` matrix(행렬)의 행을 꺼냈다. vocabulary 크기 `V`와 token id는 [2.1장 §3.2](../part02-math-and-tools/02-01-vectors-matrices-tensors.md#32-문장-token-id에서-vector-열로)에서 정의했다. 5.4장은 id에서 vector(벡터)로 가는 길을 보았고, 이 장은 그 앞, 글에서 id로 가는 길을 본다. 글을 token 열로 나누는 일을 tokenization이라 한다.

나누는 단위를 고르는 데는 두 극단이 있다. 단어 단위로 나누면 서로 다른 단어와 그 변형이 모두 token을 하나씩 받아 vocabulary와 embedding matrix가 매우 커진다 [@HuggingFace2026t]. vocabulary에 없는 단어는 unknown token(`<unk>` 같은 이름의 token 하나)이 되어 새 단어를 다루지 못한다 [@HuggingFace2026t]. vocabulary에 없는 단어를 out-of-vocabulary(OOV)라 부른다. Sennrich 등은 neural machine translation(신경망 기계 번역) 모델이 보통 고정된 vocabulary로 동작하지만 번역은 vocabulary가 열린 문제라고 지적했다 [@Sennrich2016]. 그 시기 neural machine translation 모델의 vocabulary는 보통 30,000~50,000 단어로 제한됐다 [@Sennrich2016]. 글자 단위로 나누면 vocabulary가 작고 unknown token 문제가 없지만 sequence가 훨씬 길어진다 [@HuggingFace2026t]. sequence가 길면 attention의 계산이 길이의 제곱으로 늘고([5.5장 §7](../part05-architectures/05-05-attention.md#7-길이에-따른-계산량과-메모리)), 글을 만들 때 token 하나에 forward pass(순전파) 한 번이 드니 생성 step도 는다.

모델이나 tokenizer를 학습하는 데 쓰는 글 모음을 corpus(말뭉치)라 한다. 이 장은 이 책 5부의 원고 아홉 장을 corpus로 쓴다. git 커밋 `90c4cfc`에 고정된 원고를 경로 이름 순으로 이어 붙인 글이고, 아래 코드가 그 sha256 앞 12자리를 출력한다. 한국어 본문에 영어 기술 용어·코드·수식·Markdown 기호가 섞인 기술 문서라 일반 한국어 글도, 일반 영어 글도 대표하지 않는다. tokenizer를 학습하고 나뉘는 모양을 보는 데만 쓴다. 코드는 git으로 원고를 읽으므로 `git clone`한 저장소 안에서 실행한다. 세 단위로 나눴을 때의 vocabulary 크기와 sequence 길이를 센다.

```python
import hashlib
import subprocess

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout
names = sorted(git("ls-tree", "--full-tree", "--name-only", "90c4cfc",
                   "book/part05-architectures/").decode().split())    # 5부 아홉 장
texts = [git("show", f"90c4cfc:{n}").decode("utf-8") for n in names]
text = "".join(texts)
data = text.encode("utf-8")
print(len(names), hashlib.sha256(data).hexdigest()[:12])
words = text.split()                                     # 띄어쓰기로 나눈 단어
print("word", len(set(words)), len(words))
print("char", len(set(text)), len(text))
print("byte", len(set(data)), len(data))
seen = set("".join(texts[:8]).split())                   # 앞 여덟 장에서 본 단어
test = texts[8].split()                                  # 마지막 장(5.9)의 단어
print("처음 보는 단어", sum(w not in seen for w in test), len(test))
```

```text
9 fdc336cd10bd
word 18585 64677
char 823 413135
byte 174 597302
처음 보는 단어 3523 9501
```

줄마다 서로 다른 단위의 수(vocabulary가 담아야 할 크기)와 전체 길이(sequence 길이)다. 띄어쓰기로 나눈 단어는 64,677개이고 종류가 18,585개다. 한국어는 조사가 단어에 붙어서 「임베딩은」과 「임베딩을」이 다른 단어가 된다. 앞 여덟 장의 단어로 vocabulary를 만들면, 마지막 장 단어 9,501개 가운데 3,523개(37%)가 처음 보는 단어다. 단어 단위 vocabulary로는 이 단어들이 모두 unknown token이 된다. 글자는 823종류면 되지만 sequence가 413,135개로 단어 단위의 6배를 넘는다. byte는 이 글에 174종류가 나오고 sequence가 597,302개다. UTF-8에서 한글은 한 글자가 3 byte라 byte 열이 글자 열보다 길다.

subword tokenization은 그 사이를 고른다. 자주 나오는 단어는 token 하나로 두고, 드물거나 처음 보는 단어는 subword로 나눈다 [@HuggingFace2026t]. Radford 등은 BPE를 글자 단위와 단어 단위 language modeling 사이의 실용적인 중간으로 설명한다 [@Radford2019]. 자주 나오는 기호 열은 단어 수준 입력이 되고, 드문 기호 열은 글자 수준 입력이 된다 [@Radford2019]. Sennrich 등이 처음 낸 동기도 드물거나 처음 보는 단어를 subword unit의 열로 encode해 열린 vocabulary로 번역하는 것이었다 [@Sennrich2016]. 같은 원고로 학습한 byte-level BPE(§3·§4)는 vocabulary 4,000으로 이 글을 179,801 token으로 나눴다.

| 단위 | 이 글에서 필요한 vocabulary | 이 글의 sequence 길이 | 처음 보는 단위 |
|---|---|---|---|
| 단어(띄어쓰기) | 18,585 | 64,677 | 자주 생긴다(위 37%) |
| 글자 | 823 | 413,135 | 처음 보는 글자만 |
| byte | 256(이 글에는 174종류) | 597,302 | 없다 |
| byte-level BPE(§3) | 4,000 | 179,801 | 없다(§4의 조건에서) |

> **핵심** 단어 단위는 vocabulary가 끝없이 커지고 처음 보는 단어가 생긴다. 글자·byte 단위는 vocabulary가 작지만 sequence가 길다. subword tokenization은 자주 나오는 조각만 token 하나로 두어 그 사이를 고른다.

## 2. tokenizer의 파이프라인

### 2.1 네 단계

tokenizers 라이브러리에서 글은 normalization(정규화) → pre-tokenization → model → post-processing 순서로 지나간다 [@HuggingFace2026r]. [2.6장 §5.3](../part02-math-and-tools/02-06-dev-environment.md#53-무엇을-대신하고-무엇을-가리나)에서 transformers의 `from_pretrained`가 가린다고 한 tokenizer 규칙이 이 네 단계에 들어 있다.

| 단계 | 하는 일 |
|---|---|
| normalization | 원문을 일정한 형태로 맞춘다. 공백 제거, 악센트 제거, 소문자화, Unicode normalization 등이 있다 [@HuggingFace2026r] |
| pre-tokenization | 글을 「단어」로 먼저 나눈다. 최종 token은 이 조각의 일부가 되므로 token은 조각의 경계를 넘지 못한다 [@HuggingFace2026r]. 그래서 token 하나는 조각보다 길 수 없다. 조각마다 token이 하나 이상 나오면 token 수도 조각 수보다 적어지지 않는다. 조각이 token 없이 사라지는 경우는 §4.2에서 본다 |
| model | corpus로 학습하는 부분이다. 학습한 규칙으로 「단어」를 token으로 나누고 vocabulary의 id로 바꾼다. BPE·Unigram·WordLevel·WordPiece가 있다 [@HuggingFace2026r] |
| post-processing | special token(특수 토큰)을 붙이는 등 마지막 변환을 한다 [@HuggingFace2026r] |

decode는 거꾸로 간다. 기본 decode는 id를 vocabulary로 token으로 되돌리고, special token을 뺀 뒤 token 사이에 띄어쓰기를 넣어 이어 붙인다 [@HuggingFace2026r]. `##` 같은 subword 표시를 쓰는 model은 그 표시를 처리하도록 decoder(디코더)를 맞춰야 한다 [@HuggingFace2026r]. 여기서 decoder는 tokenizer에서 id를 글로 되돌리는 단계로, [5.7장](../part05-architectures/05-07-encoder-decoder.md)의 Transformer decoder와 이름만 같다. SmolLM2는 `ByteLevel` decoder가 token의 글자를 byte로 되돌려 이어 붙이므로 띄어쓰기를 넣지 않는다(§4.2). 학습하는 것은 model 단계뿐이지만 앞 단계도 결과를 바꾼다. 문서는 normalizer를 바꾸면 tokenizer를 처음부터 다시 학습하는 것이 좋다고 하고, pre-tokenizer도 같다고 쓴다 [@HuggingFace2026r]. post-processor는 바꿔도 다시 학습할 필요가 없다 [@HuggingFace2026r].

> **주의** tokenizer의 normalization은 글자를 다듬는 일이다. [4.6장 §1.2](../part04-deep-learning/04-06-regularization-normalization.md#12-입력-normalization은-모델-밖에서-한다)의 입력 normalization이나 layer normalization(층 정규화)처럼 숫자 feature(특징)의 범위를 맞추는 일과 이름만 같다.

### 2.2 SmolLM2의 tokenizer.json 열어 보기

[5.4장](../part05-architectures/05-04-embeddings-tokens.md)에서 쓴 SmolLM2-135M의 tokenizer를 같은 revision으로 연다. 저장소의 `tokenizer.json` 하나에 네 단계의 설정과 학습 결과가 모두 들어 있다. 이 장의 SmolLM2 블록은 캐시만 읽도록 `HF_HUB_OFFLINE=1`을 붙여 돌렸다.

```python
import json
from huggingface_hub import hf_hub_download
from tokenizers import pre_tokenizers

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
spec = json.load(open(hf_hub_download(REPO, "tokenizer.json", revision=REV), encoding="utf-8"))
model = spec["model"]
print(spec["normalizer"], spec["post_processor"])
print(spec["pre_tokenizer"]["pretokenizers"])
print(model["type"], model["byte_fallback"], model["unk_token"], len(model["vocab"]))
added = {t["content"] for t in spec["added_tokens"]}
merged = {m.replace(" ", "") for m in model["merges"]}          # merge 결과 token
base = set(model["vocab"]) - added - merged                     # 나머지가 기본 기호
print(len(added), len(model["merges"]), len(merged), len(base))
print(base <= set(pre_tokenizers.ByteLevel.alphabet()), max(len(s) for s in base))
```

```text
None None
[{'type': 'Digits', 'individual_digits': True}, {'type': 'ByteLevel', 'add_prefix_space': False, 'trim_offsets': True, 'use_regex': True}]
BPE False None 49152
17 48900 48900 235
True 1
```

읽을 것은 다섯이다.

- **normalization과 post-processing이 없다.** 글자를 바꾸지 않고, encode 결과에 special token을 붙이는 규칙도 이 파일에는 없다.
- **pre-tokenization은 둘이다.** `Digits(individual_digits=True)`는 숫자를 한 자리씩 떼고(`"Call 123 please"` → `"Call "`, `"1"`, `"2"`, `"3"`, `" please"`) [@HuggingFace2026r], 그다음 `ByteLevel`이 글을 byte로 바꿔 단어로 나눈다(§4).
- **model은 BPE다.** `byte_fallback`은 false이고 `unk_token`은 없다. 둘의 뜻은 §4에서 본다.
- **vocabulary 49,152개는 셋으로 나뉜다.** special token 같은 added token 17개, merge 48,900개가 만든 token 48,900개, 나머지 기본 기호 235개다. 17 + 48,900 + 235 = 49,152다. 이 수는 `config.json`의 `vocab_size` 49152와 같다 [@HuggingFace2025].
- **기본 기호는 모두 글자 하나이고 ByteLevel의 byte 기호 256개 안에 든다.** 235는 256보다 21 작다. 빠진 21개가 무엇을 하는지는 §4에서 본다.

vocabulary 크기를 정하는 식은 BPE를 단어 segmentation에 쓴 논문에도 있다. Sennrich 등은 최종 vocabulary 크기가 처음 vocabulary 크기 + merge 횟수라고 쓴다 [@Sennrich2016]. tokenizers는 기본 기호의 집합을 alphabet이라 부른다 [@HuggingFace2026r]. tokenizers의 `BpeTrainer`에서 `vocab_size`는 모든 token과 alphabet을 포함한 최종 크기다 [@HuggingFace2026r]. GPT-2의 예는 §4.1에서 본다.

```mermaid
flowchart TD
  A["글"] --> B["normalization<br/>SmolLM2: 없음"]
  B --> C["pre-tokenization<br/>Digits(한 자리씩) → ByteLevel"]
  C --> D["model: BPE<br/>merge 48,900개를 배운 순서대로"]
  D --> E["post-processing<br/>SmolLM2: 없음"]
  E --> F["token id 열"]
  F -. "decode: id → token → byte → 글" .-> A
```

그림: tokenizer의 네 단계와 SmolLM2의 설정. 학습으로 정해지는 것은 model 단계의 merge 목록과 vocabulary다.

> **핵심** tokenizer는 normalization → pre-tokenization → model → post-processing의 파이프라인이다. BPE tokenizer의 vocabulary 크기는 기본 기호 + merge가 만든 token + added token이다. SmolLM2는 49,152 = 235 + 48,900 + 17이다.

## 3. BPE

### 3.1 가장 자주 붙어 나오는 쌍을 합친다

BPE는 원래 압축 기법이다. Sennrich 등에 따르면 Gage(1994)의 BPE는 sequence에서 가장 자주 나오는 byte 쌍을 쓰이지 않은 byte 하나로 바꾸기를 반복하는 단순한 데이터 압축 기법이다 [@Sennrich2016]. Sennrich 등은 이것을 단어 segmentation에 맞게 고쳐, byte 쌍 대신 글자나 글자 열의 쌍을 합쳤다 [@Sennrich2016]. 학습 절차는 다음과 같다.

1. 처음 기호 vocabulary는 글자 vocabulary다. 각 단어를 글자 열로 나타낸다 [@Sennrich2016].
2. 모든 기호 쌍의 빈도를 세고, 가장 자주 나오는 쌍 (A, B)의 모든 출현을 새 기호 AB로 바꾼다. 이것을 반복한다 [@Sennrich2016].
3. 단어 경계를 넘는 쌍은 세지 않는다. 그래서 글 전체 대신 단어마다 빈도를 단 단어 사전만으로 학습할 수 있다 [@Sennrich2016].

merge 하나가 새 기호 하나를 만들므로, 반복 횟수가 vocabulary 크기를 정한다. 원 논문은 merge 횟수를 이 알고리즘의 유일한 hyperparameter(하이퍼파라미터)라고 쓴다 [@Sennrich2016]. 원 논문은 단어 끝에 단어 끝을 표시하는 기호(end-of-word symbol)를 붙여 원래 띄어쓰기를 되살린다 [@Sennrich2016]. 이 장의 byte-level BPE는 그 기호 대신 띄어쓰기 자체를 다음 단어 앞의 기호로 둔다(§4).

손으로 해 본다. 단어 다섯과 나온 횟수를 정한다: cat 6번, cats 3번, hat 5번, hats 2번, chat 4번. 처음 기호는 a·c·h·s·t 다섯이다. 쌍 (a, t)는 다섯 단어에 모두 한 번씩 있으므로 빈도가 6 + 3 + 5 + 2 + 4 = 20이다.

```python
from collections import Counter

counts = {"cat": 6, "cats": 3, "hat": 5, "hats": 2, "chat": 4}   # 단어: 나온 횟수
words = {w: list(w) for w in counts}                               # 처음에는 글자 단위
merges = []
for step in range(3):
    pairs = Counter()
    for w, syms in words.items():
        for p in zip(syms, syms[1:]):
            pairs[p] += counts[w]                                  # 쌍 빈도 = 단어 빈도의 합
    (a, b), n = pairs.most_common(1)[0]                            # 이 예에는 동률이 없다
    print(step + 1, dict(pairs.most_common(4)), "→", a + b)
    merges.append((a, b))
    for syms in words.values():
        i = 0
        while i < len(syms) - 1:
            if (syms[i], syms[i + 1]) == (a, b):
                syms[i:i + 2] = [a + b]
            i += 1
print(merges, words["chat"])
```

```text
1 {('a', 't'): 20, ('h', 'a'): 11, ('c', 'a'): 9, ('t', 's'): 5} → at
2 {('h', 'at'): 11, ('c', 'at'): 9, ('at', 's'): 5, ('c', 'h'): 4} → hat
3 {('c', 'at'): 9, ('c', 'hat'): 4, ('at', 's'): 3, ('hat', 's'): 2} → cat
[('a', 't'), ('h', 'at'), ('c', 'at')] ['c', 'hat']
```

첫 merge는 빈도 20인 (a, t)다. 합친 뒤에는 쌍이 바뀐다. hat·hats·chat 안의 (h, at)가 5 + 2 + 4 = 11로 가장 많아 둘째 merge가 되고, 셋째는 cat·cats 안의 (c, at) 9다. chat은 (h, at)를 먼저 합쳤으므로 c와 hat으로 남고, (c, hat)은 4번뿐이라 세 번째 merge에서 지고 만다.

![BPE가 단어 다섯에서 merge 셋을 배우는 과정](../figures/07-01-bpe-merges.svg)

그림: 단어마다 나뉜 모양이 merge를 하나씩 배울 때마다 바뀐다. 주황은 그 단계에서 새로 만든 token, 파랑은 앞 단계에서 만든 token이다. 마지막 vocabulary는 기본 기호 5개와 merge가 만든 token 3개, 모두 8개다.

**학습의 결과는 merge 목록이다.** vocabulary만이 아니라 merge의 순서가 결과다. 새 단어는 글자로 나눈 뒤 배운 merge를 적용해 더 큰, 아는 기호로 합친다 [@Sennrich2016]. tokenizers의 BPE encode는 단어 안의 쌍 가운데 merge 순위(배운 순서)가 가장 앞선 것부터, 순위가 같으면 왼쪽 위치부터 합친다 [@HuggingFace2026s]. 같은 단어 빈도를 tokenizers로 학습해 본다. pre-tokenizer `Whitespace`는 정규식 `\w+|[^\w\s]+`로 단어 글자의 열과, 띄어쓰기가 아닌 그 밖의 기호 열을 떼어 낸다 [@HuggingFace2026r].

```python
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

counts = {"cat": 6, "cats": 3, "hat": 5, "hats": 2, "chat": 4}
text = " ".join(w for w, n in counts.items() for _ in range(n))  # "cat cat … chat"
tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()                   # 띄어쓰기에서 나눈다
trainer = trainers.BpeTrainer(vocab_size=9, special_tokens=["[UNK]"], show_progress=False)
tok.train_from_iterator([text], trainer=trainer)                  # [UNK] 1 + 글자 5 + merge 3
print(tok.get_vocab_size(), sorted(tok.get_vocab(), key=tok.token_to_id))
for w in ["chats", "bat"]:
    print(w, tok.encode(w).tokens)
```

```text
9 ['[UNK]', 'a', 'c', 'h', 's', 't', 'at', 'hat', 'cat']
chats ['c', 'hat', 's']
bat ['[UNK]', 'at']
```

vocabulary는 special token `[UNK]`, 기본 기호 다섯, merge 결과 at·hat·cat 순서다. merge 순서가 손 계산과 같다. 학습 글에 없던 chats는 c·h·a·t·s에서 (a, t), (h, at)를 차례로 적용해 `['c', 'hat', 's']`가 됐다. (c, at)는 c 다음에 at이 아니라 hat이 와서 적용되지 않았다. bat의 b는 기본 기호에 없으므로 `[UNK]`가 됐다. 원 논문에서 test 때 unknown이 될 수 있는 기호는 처음 보는 글자, 그리고 학습 글에서 모두 더 큰 기호로 합쳐져 혼자 나온 적이 없는 기호뿐이다 [@Sennrich2016]. 둘째 경우는 번역 모델의 vocabulary를 merge를 적용한 학습 글에 실제로 나온 기호로 정할 때 생긴다. 위 출력에서 a는 학습 글에서 늘 at으로 합쳐졌는데도 vocabulary에 남아 있다. `BpeTrainer`는 기본 기호와 merge가 만든 기호를 모두 vocabulary에 넣으므로 [@HuggingFace2026s], 이 tokenizer에서 처음 보는 단어가 unknown을 받는 것은 처음 보는 글자 때문뿐이다.

### 3.2 직접 구현으로 BpeTrainer와 맞추기

실제 글에서는 빈도가 같은 쌍이 자주 생긴다. 어느 쌍을 먼저 고르는지는 원 논문이 정하지 않는다. 논문의 최소 Python 구현(Algorithm 1)은 `max`로 가장 큰 쌍을 고를 뿐이다 [@Sennrich2016]. tokenizers v0.23.3의 소스는 빈도가 가장 큰 쌍을 먼저 고르고, 빈도가 같으면 두 기호의 id 쌍이 작은 쪽을 먼저 고른다 [@HuggingFace2026s]. id는 special token, 처음 alphabet, merge 결과 순서로 매기고 [@HuggingFace2026s], alphabet은 결정성을 위해 code point 순으로 정렬한다 [@HuggingFace2026s].

여기서부터는 SmolLM2처럼 기본 기호를 글자가 아니라 byte로 두는 byte-level BPE다(§4.1). 한글 한 글자는 처음에 byte 기호 셋이다. [코드 폴더](../code/part07/07-01-tokenization/README.md)의 `bpe.py`는 이 규칙대로 BPE를 직접 짠다. 단어 빈도를 세고, 매 단계 쌍 빈도를 처음부터 다시 세어 가장 큰 쌍을 고르고, 단어마다 그 쌍을 왼쪽부터 합친다. 이 책 5.4장 원고 한 장(39,202자)을 SmolLM2와 같은 pre-tokenizer로 나눠 merge 200개를 배우고, 같은 글로 학습한 `BpeTrainer`와 비교했다.

| 잰 것 | 결과 |
|---|---|
| 단어 수(종류), alphabet(서로 다른 byte) | 13,699개(2,552종류), 166 |
| merge 200개 중 순서까지 같은 자리 | 200 |
| 그 장의 단어 2,552종류 가운데 두 encode가 다른 단어 | 0 |
| 뒤 merge의 빈도가 바로 앞 merge보다 큰 곳 | 0 |

동률 규칙을 맞추자 merge 목록이 순서까지 같았다. 고른 쌍의 빈도는 단계마다 줄거나 같았다. 원래 있던 쌍은 이번에 고른 쌍의 빈도 이하였고, 합치기로 출현이 줄 수는 있어도 늘지는 않는다. 새로 생기는 쌍은 방금 합친 기호를 포함하므로 그 빈도가 방금 합친 쌍의 빈도를 넘을 수 없다. 처음 merge 여섯 개는 모두 한글의 byte나 띄어쓰기를 합친 것이었다. 첫 merge는 byte 0xEC와 0x9D(빈도 1,293)였다. 0xEC 0x9D는 「은」·「을」·「의」·「이」의 UTF-8에서 앞 두 byte다. 여섯째 merge에서는 「다」(0xEB 0x8B 0xA4) 한 글자가 token이 됐다. 원고가 한국어 위주라 한글 byte 쌍이 가장 자주 나왔기 때문이다. merge 200개 뒤에 `" 학습한다"`는 `' 학습'`, `'한'`, `'다'` 셋으로 나뉘었다.

### 3.3 SmolLM2가 " tokenization"을 나누는 순서

[5.4장 §1](../part05-architectures/05-04-embeddings-tokens.md#1-token에서-vector로)에서 SmolLM2의 tokenizer는 `' tokenization'`을 `' token'`과 `'ization'` 둘로 나눴다. 이 결과를 merge 목록으로 따라간다. `tokenizer.json`의 merge를 순서대로 번호(순위)를 매기고, 단어 안에서 순위가 가장 앞선 쌍부터 하나씩 합친다.

```python
import json
from huggingface_hub import hf_hub_download

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
spec = json.load(open(hf_hub_download(REPO, "tokenizer.json", revision=REV), encoding="utf-8"))
rank = {tuple(m.split(" ")): r for r, m in enumerate(spec["model"]["merges"])}
syms = list("Ġtokenization")                       # " tokenization"의 띄어쓰기가 Ġ로 보인다
while True:
    pairs = [(rank[p], p) for p in zip(syms, syms[1:]) if p in rank]
    if not pairs:
        break
    r, (a, b) = min(pairs)                         # 순위가 가장 앞선 merge부터
    i = list(zip(syms, syms[1:])).index((a, b))
    syms[i:i + 2] = [a + b]
    print(f"{r:>6}", syms)
print(("Ġtoken", "ization") in rank)
```

```text
     0 ['Ġt', 'o', 'k', 'e', 'n', 'i', 'z', 'a', 't', 'i', 'o', 'n']
     6 ['Ġt', 'o', 'k', 'e', 'n', 'i', 'z', 'a', 't', 'i', 'on']
     9 ['Ġt', 'o', 'k', 'e', 'n', 'i', 'z', 'at', 'i', 'on']
    12 ['Ġt', 'o', 'k', 'en', 'i', 'z', 'at', 'i', 'on']
    33 ['Ġt', 'o', 'k', 'en', 'i', 'z', 'at', 'ion']
    36 ['Ġto', 'k', 'en', 'i', 'z', 'at', 'ion']
    57 ['Ġto', 'k', 'en', 'i', 'z', 'ation']
   211 ['Ġto', 'k', 'en', 'iz', 'ation']
   985 ['Ġto', 'k', 'en', 'ization']
  2769 ['Ġto', 'ken', 'ization']
  9372 ['Ġtoken', 'ization']
False
```

`Ġ`는 띄어쓰기 byte를 나타내는 글자다(§4). 첫 merge(순위 0)는 띄어쓰기와 t를 합친 `Ġt`다. SmolLM2의 tokenizer를 학습한 글에서 이 쌍이 가장 자주 나왔다는 뜻이다. on·at·en·ion처럼 흔한 조각이 먼저 생기고, `ization`(순위 985)과 `Ġtoken`(순위 9372)은 늦게 생긴다. 마지막 줄은 `Ġtoken`과 `ization`을 합치는 merge가 없다는 것을 보인다. 그래서 더 합칠 쌍이 없어 둘로 끝났다. 두 조각이 붙은 쌍이 학습 중 merge 48,900개 안에 들 만큼 자주 나오지 않으면 단어는 이렇게 여러 token으로 남는다.

### 3.4 vocabulary 크기를 바꾸면

merge 횟수, 곧 vocabulary 크기는 직접 정하는 값이다. 코드 폴더의 `train_book.py`는 5부 원고 전체로 byte-level BPE를 vocabulary 300·1,000·4,000·16,000으로 학습해, 같은 원고를 몇 token으로 나누는지 쟀다. pre-tokenizer는 SmolLM2와 같고 기본 기호는 byte 256개 전부다(§4). embedding parameter는 SmolLM2의 $D = 576$으로 셌다.

| 목표 vocabulary | 실제 크기 | merge 수 | token 수 | byte/token | embedding parameter $V \cdot D$ |
|---|---|---|---|---|---|
| 300 | 300 | 44 | 463,525 | 1.29 | 172,800 |
| 1,000 | 1,000 | 744 | 258,249 | 2.31 | 576,000 |
| 4,000 | 4,000 | 3,744 | 179,801 | 3.32 | 2,304,000 |
| 16,000 | 15,239 | 14,983 | 154,723 | 3.86 | 8,777,664 |
| SmolLM2 tokenizer | 49,152 | 48,900 | 379,641 | 1.57 | 28,311,552 |

byte/token은 원고의 UTF-8 byte 597,302를 token 수로 나눈 값이다. 학습한 글을 그대로 나눈 값이라 처음 보는 글에서는 이보다 작을 수 있다.

![vocabulary 크기에 따른 byte/token과 embedding parameter](../figures/07-01-vocab-size.svg)

그림: 위는 byte/token, 아래는 embedding parameter(백만 개)다. 가로축은 vocabulary 크기의 log 눈금이다. 파란 원은 이 책 원고로 학습한 BPE, 주황 사각형은 SmolLM2 tokenizer로 같은 원고를 나눈 값이다.

읽을 것은 셋이다.

- **vocabulary가 크면 sequence가 짧다.** 300에서 1,000으로 가면 token 수가 0.56배가 되지만, 4,000에서 15,239로 가면 0.86배다. 커질수록 새 merge가 줄이는 몫이 작다. 새로 합치는 쌍일수록 드물기 때문이다.
- **embedding parameter는 vocabulary 크기에 비례한다.** [5.4장 §2.1](../part05-architectures/05-04-embeddings-tokens.md#21-학습하는-lookup-table)의 $V \cdot D$다. vocabulary를 4배로 하면 embedding도 4배다. 한 batch(배치)에서 gradient(기울기)를 받는 행은 나온 id의 행뿐이므로([5.4장 §2.2](../part05-architectures/05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)), vocabulary가 크면 드문 token의 행은 학습 중 gradient를 드물게 받는다.
- **목표 16,000은 15,239에서 멈췄다.** 이 원고를 pre-tokenize한 단어는 154,723개(11,135종류)인데, 15,239에서 단어마다 token 하나가 되어 합칠 쌍이 남지 않았다. `BpeTrainer`는 vocabulary가 목표에 닿거나, 남은 쌍이 없거나, 가장 큰 빈도가 `min_frequency`보다 작으면 멈추므로 목표에 못 미칠 수 있다 [@HuggingFace2026s]. token은 pre-tokenize한 단어의 경계를 넘지 못하므로(§2.1), 단어마다 token 하나가 되면 merge가 더 만들 token이 없다.

Sennrich 등도 vocabulary를 줄이면 시간·공간 효율이 좋아지지만 글의 길이(기호 수)가 늘면 효율이 떨어져 둘 사이에 교환이 있다고 쓴다 [@Sennrich2016]. 실제로 쓰는 크기는 맥락마다 다르다. Radford 등은 BPE에 흔히 쓰는 vocabulary를 32,000~64,000 token으로 적었고 [@Radford2019], Kudo는 neural machine translation에서 BPE의 작은 고정 vocabulary를 보통 16k~32k로 적었다 [@Kudo2018]. 표의 SmolLM2 줄은 다른 글로 학습한 tokenizer다. vocabulary가 49,152로 가장 크지만 이 원고에서는 byte/token이 1.57로, 원고로 학습한 vocabulary 1,000보다 낮았다. 까닭은 §6에서 본다.

> **핵심** BPE의 학습 결과는 merge 목록이고, encode는 그 merge를 배운 순서대로 적용한다. vocabulary 크기는 기본 기호 수 + merge 수 + special token 수이고, 크게 잡으면 sequence가 짧아지는 대신 embedding parameter가 비례해 는다.

## 4. byte-level BPE와 처음 보는 글자

### 4.1 기본 기호를 byte로

글자 단위 BPE는 처음 보는 글자를 unknown으로 보낸다(§3.1). 모든 글자를 기본 기호에 넣으려면 기본 기호가 너무 많다. Radford 등에 따르면 기준 BPE 구현은 이름과 달리 흔히 byte가 아니라 Unicode code point 위에서 돌고, 모든 Unicode 문자열을 다루려면 기본 vocabulary가 130,000개를 넘는다 [@Radford2019]. byte 단위로 BPE를 돌리면 기본 vocabulary는 256개면 된다 [@Radford2019]. UTF-8에서 어떤 글이든 byte의 열이므로, byte 256개가 모두 기본 기호에 있으면 어떤 글도 최소한 byte 하나씩의 token으로는 나뉜다. 그러면 unknown token이 필요 없다.

이것이 GPT-2의 설계다. GPT-2의 vocabulary 50,257은 byte token 256개, merge 50,000개, end-of-text special token 1개다 [@HuggingFace2026t]. Radford 등은 이 입력 표현이 어떤 Unicode 문자열에도 확률을 줄 수 있어, preprocessing(전처리)·tokenization·vocabulary 크기와 상관없이 어떤 dataset(데이터셋)에서도 language model(언어 모델)을 평가할 수 있다고 쓴다 [@Radford2019]. byte에 BPE를 그대로 쓰면 `dog.`·`dog!`·`dog?` 같은 변형이 vocabulary를 따로 차지하므로 [@Radford2019], GPT-2는 띄어쓰기를 빼고는 글자 범주(category)를 넘는 merge를 막는다 [@Radford2019]. tokenizers의 `ByteLevel` pre-tokenizer가 쓰는 정규식이 GPT-2의 것으로, 글을 글자 열·숫자 열·그 밖의 기호 열·띄어쓰기 열로 나누고 앞 띄어쓰기를 다음 조각에 붙인다 [@HuggingFace2026s].

byte 값 가운데 띄어쓰기나 제어 문자는 그대로 보이지 않는다. 그래서 `ByteLevel`은 byte 값마다 보이는 글자 하나를 정해 바꾼다 [@HuggingFace2026r]. 표는 GPT-2의 `encoder.py`를 따른다. `!`~`~`, 0xA1~0xAC, 0xAE~0xFF는 같은 code point의 글자로 두고, 나머지 byte는 256부터 차례로 매긴 글자로 바꾼다 [@HuggingFace2026s]. 같은 규칙으로 표를 만들고, SmolLM2로 「오늘」을 나눠 본다.

```python
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
keep = [*range(33, 127), *range(0xA1, 0xAD), *range(0xAE, 0x100)]   # 그대로 보이는 byte
extra = [b for b in range(256) if b not in keep]                    # 나머지는 256부터 차례로
table = {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(extra)}}
print([(hex(b), table[b]) for b in [0x20, 0x0A, 0x41, 0xEC]])
text = "오늘"
print(list(text.encode("utf-8")))
ids = tok.encode(text)
print(ids, tok.convert_ids_to_tokens(ids), tok.decode(ids) == text)
```

```text
[('0x20', 'Ġ'), ('0xa', 'Ċ'), ('0x41', 'A'), ('0xec', 'ì')]
[236, 152, 164, 235, 138, 152]
[183, 242, 114, 182, 228, 242] ['ì', 'ĺ', '¤', 'ë', 'Ĭ', 'ĺ'] True
```

띄어쓰기 0x20은 `Ġ`(U+0120), 줄바꿈 0x0A는 `Ċ`가 된다. tokenizer 출력에서 `'ĠHello'`처럼 보이는 `Ġ`가 앞의 띄어쓰기다 [@HuggingFace2026r]. 이 표의 글자 256개는 tokenizers의 `ByteLevel.alphabet()`과 같은 집합이었다. UTF-8에서 ASCII 글자는 1 byte, 중국어·일본어·한국어 글자는 3 byte다 [@Petrov2023]. 「오늘」은 6 byte이고, SmolLM2는 이것을 byte 하나에 token 하나씩, 6 token으로 나눴다. 이 두 글자의 byte를 합치는 merge가 SmolLM2에 없다는 뜻이다. 그래도 decode하면 원래 글로 돌아왔다(round trip).

### 4.2 조건이 깨지면: SmolLM2의 빠진 byte

§2.2에서 SmolLM2의 기본 기호는 235개였다. 256개 가운데 어느 byte가 빠졌는지, 빠진 byte가 든 글은 어떻게 되는지 본다.

```python
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
keep = [*range(33, 127), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
extra = [b for b in range(256) if b not in keep]
table = {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(extra)}}
vocab = tok.get_vocab()
missing = [b for b in range(256) if table[b] not in vocab]      # 기본 기호에 없는 byte
print(len(missing), " ".join(f"{b:02X}" for b in missing))
for text in ["a\x04b", "x\U00040000y"]:
    ids = tok.encode(text)
    print(list(text.encode("utf-8")), ids, repr(tok.decode(ids)))
```

```text
21 04 06 13 14 16 1D C0 C1 F1 F2 F5 F6 F7 F8 F9 FA FB FC FD FE FF
[97, 4, 98] [81, 82] 'ab'
[120, 241, 128, 128, 128, 121] [104, 218, 218, 218, 105] 'x���y'
```

빠진 byte는 21개다. byte 0x04가 든 `"a\x04b"`는 id 두 개가 되고, decode하면 `'ab'`다. 0x04가 오류 없이 사라졌다. U+40000 한 글자가 든 `"x\U00040000y"`는 첫 byte 0xF1이 사라지고 남은 0x80 셋이 token 셋이 됐다. decode는 올바른 UTF-8이 아닌 이 byte들을 대체 글자 `�`(U+FFFD) 셋으로 바꿨다.

두 동작은 tokenizers의 소스로 설명된다. BPE model은 vocabulary에 없는 조각을 만나면, `byte_fallback`이 true이고 해당 byte token이 있을 때만 byte token으로 바꾼다 [@HuggingFace2026s]. 그것도 안 되면 `unk_token`이 있을 때만 unknown token을 넣는다. `unk_token`이 없으면 그 조각에 아무 token도 넣지 않는다 [@HuggingFace2026s]. SmolLM2는 둘 다 꺼져 있으므로(§2.2) 빠진 byte가 소리 없이 빠진다. `ByteLevel` decoder는 token의 글자를 byte로 되돌려 이어 붙인 뒤, 올바른 UTF-8이 아닌 부분을 대체 글자로 바꾼다 [@HuggingFace2026s].

빠진 21개가 보통 글에서 얼마나 문제인지 따로 셌다. Python 3.14의 `unicodedata`(Unicode 16.0.0)로 모든 code point를 UTF-8로 encode해 보면, C0·C1·F5~FF의 13개는 어떤 code point의 UTF-8에도 나오지 않는 byte다. F1·F2는 첫 byte로만 나오며 U+40000~U+BFFFF를 encode할 때 쓰이는데, 이 범위에는 그 Unicode 버전이 정한 글자가 하나도 없다. 남은 여섯(0x04·0x06·0x13·0x14·0x16·0x1D)은 category가 Cc인 제어 문자다. 사람이 쓴 보통 글에는 드물지만, 로그나 기계가 만든 글에 이런 byte가 섞이면 SmolLM2는 그 byte를 모델에 넘기지 않는다.

### 4.3 원인 실험: initial_alphabet

빠진 기호는 어디서 생기나. tokenizers의 `BpeTrainer`는 처음 alphabet을 학습 글의 단어에 나온 글자에서 계산하고, `initial_alphabet`에 준 글자를 더한다 [@HuggingFace2026s]. 학습 글에 없고 `initial_alphabet`에도 없는 글자는 alphabet에 들어가지 않는다 [@HuggingFace2026s]. 문서도 `initial_alphabet`을 학습 dataset에 없어도 처음 alphabet에 넣을 글자 목록으로 설명한다 [@HuggingFace2026r]. 짧은 예문 두 개로 `initial_alphabet` 없이·있게 두 번 학습해 본다.

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

text = ["The weather is nice today, so I will walk to the library.",
        "오늘은 날씨가 좋아서 도서관까지 걸어갈 것이다."]
for initial in [[], pre_tokenizers.ByteLevel.alphabet()]:     # 없이, byte 256개 모두
    tok = Tokenizer(models.BPE())                              # unk_token 없음
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=300, initial_alphabet=initial, show_progress=False)
    tok.train_from_iterator(text, trainer=trainer)
    base = [t for t in tok.get_vocab() if len(t) == 1]          # 글자 하나짜리 = 기본 기호
    enc = tok.encode("a\x04b")
    print(len(initial), len(base), tok.get_vocab_size(), enc.tokens, repr(tok.decode(enc.ids)))
```

```text
0 50 138 ['a', 'b'] 'ab'
256 256 300 ['a', 'Ą', 'b'] 'a\x04b'
```

`initial_alphabet` 없이 학습하면 기본 기호는 예문에 나온 byte 50개뿐이고, `"a\x04b"`는 SmolLM2와 똑같이 `'ab'`로 돌아왔다. 이 짧은 글에서는 합칠 쌍이 떨어져 vocabulary가 300에 닿지 못하고 138에서 멈췄다. byte 256개를 모두 주면 기본 기호가 256개가 되고, 0x04가 기호 `Ą` 하나로 남아 원래 글로 돌아왔다. 코드 폴더의 `train_book.py`로 5부 원고 전체에 vocabulary 1,000으로 같은 실험을 하면, 원고에 나오는 서로 다른 byte가 174개라 `initial_alphabet` 없이는 기본 byte 기호가 174개였고 round trip이 실패했다. 있게 학습하면 256개였고 round trip이 됐다.

SmolLM2 tokenizer의 학습 설정은 이 장에서 단정하지 않는다. 확인할 수 있는 것은 두 가지다. SmolLM2의 vocabulary에 byte 21개의 기호가 없고, tokenizers의 `BpeTrainer`에서는 `initial_alphabet` 없이 학습하면 같은 현상이 생긴다. byte-level BPE로 tokenizer를 직접 학습할 때는 `initial_alphabet=pre_tokenizers.ByteLevel.alphabet()`을 주어야 「unknown token이 없다」가 성립한다.

> **표준과 관례** tokenizers 문서는 `ByteLevel`이 처음 alphabet으로 256개 글자만 요구하므로 unknown token이 전혀 필요 없다고 쓴다 [@HuggingFace2026r]. 이 말은 byte 256개가 모두 vocabulary에 있을 때 성립한다. 학습 글에 나온 byte만 기본 기호에 넣으면 빠진 byte가 생기고, `unk_token`도 없으면 그 byte는 encode에서 소리 없이 빠진다. 「byte-level BPE에는 unknown이 없다」는 GPT-2처럼 256개를 모두 넣은 설계에 대한 말이다.

### 4.4 byte fallback

같은 문제를 다르게 푸는 방법도 있다. 기본 기호는 글자로 두고, vocabulary에 없는 글자만 byte token으로 나누는 것이다. tokenizers의 BPE model에는 SentencePiece(§5.3에서 보는 tokenization 도구)의 byte-fallback 방식을 쓸지 정하는 `byte_fallback` 인자가 있다 [@HuggingFace2026r]. 이것이 true이면 vocabulary에 없는 조각의 byte마다 `<0x61>` 꼴의 token이 있을 때 그 byte token으로 바꾼다 [@HuggingFace2026s]. tokenizers의 unit test에서 vocabulary가 `<unk>`와 `<0x61>`뿐이면 `a`는 `<0x61>`로, `<0x63>`이 없는 `c`는 `<unk>`로 encode된다 [@HuggingFace2026s]. byte-level BPE는 모든 글을 처음부터 byte로 바꾸고, byte fallback은 아는 글자는 글자로 두고 모르는 글자만 byte로 나눈다.

> **핵심** byte 256개가 모두 기본 기호에 있으면 어떤 글도 byte까지는 나눌 수 있어 unknown token이 없다. 이것은 GPT-2의 설계이지 byte-level BPE라는 이름이 보장하는 성질이 아니다. SmolLM2에는 byte 21개가 빠져 있어 그 byte가 든 글이 바뀌어 돌아왔다.

## 5. WordPiece와 Unigram

### 5.1 WordPiece

Wu 등에 따르면 GNMT가 쓴 wordpiece model은 원래 Google 음성 인식의 일본어·한국어 segmentation 문제를 풀려고 만든 구현이다(Schuster·Nakajima, 2012) [@Wu2016]. GNMT는 단어를 흔한 sub-word unit(「wordpiece」)의 한정된 집합으로 나눠 입력과 출력에 쓴다 [@Wu2016]. wordpiece model은 학습 데이터의 language model likelihood(가능도)를 최대화하도록 데이터로 만들고, greedy 알고리즘으로 푼다 [@Wu2016]. GNMT는 단어 시작에 특수 글자 `_`를 붙여 표시했다 [@Wu2016]. BERT는 WordPiece embedding과 30,000 token vocabulary를 쓴다 [@Devlin2019]. BERT 논문의 입력 예에서 playing은 `play`와 `##ing`으로 나뉜다 [@Devlin2019]. BERT 계열에서는 단어 시작이 아닌 조각에 `##`를 붙인다.

**학습.** 쌍을 합쳐 가며 vocabulary를 만든다는 점은 BPE와 같다. Transformers의 개념 문서는 WordPiece가 학습 데이터의 likelihood를 최대화하는 쌍을 합친다고 쓰고, 그 점수를 다음 식으로 적는다 [@HuggingFace2026t].

$$\mathrm{score}(u, g) = \frac{\mathrm{freq}(ug)}{\mathrm{freq}(u) \times \mathrm{freq}(g)}$$

$u$와 $g$는 합칠 두 기호, $\mathrm{freq}(ug)$는 두 기호가 붙어 나온 횟수, $\mathrm{freq}(u)$와 $\mathrm{freq}(g)$는 각 기호가 나온 횟수다. BPE는 분자만 보지만, 이 점수는 각자 흔하지만 가끔만 붙는 쌍보다 따로는 드물어도 나올 때마다 함께 나오는 쌍을 먼저 고른다. Kudo도 wordpiece가 빈도 대신 likelihood를 쓴다고 적는다 [@Kudo2018].

§3.1의 단어 빈도로 셈해 본다. 기호가 나온 횟수는 a와 t가 20, c가 13, h가 11, s가 5다. BPE가 첫 merge로 고른 (a, t)는 빈도 20이지만 점수는 $20/(20 \times 20) = 0.05$다. 빈도 5인 (t, s)도 $5/(20 \times 5) = 0.05$로 같다. 빈도 9인 (c, a)는 $9/(13 \times 20) \approx 0.035$다. BPE의 빈도로는 (c, a)가 (t, s)보다 앞서지만 점수로는 (t, s)가 앞선다. s는 5번 모두 t 뒤에 나와, 따로는 드물어도 나올 때마다 t와 붙어 있기 때문이다. (a, t)는 a가 20번 모두 t 앞에 나와 0.05이고, (h, a)도 h가 11번 모두 a 앞에 나와 $11/(11 \times 20) = 0.05$다. 이 예에서 점수 1위는 0.05로 같은 (a, t)·(t, s)·(h, a) 세 쌍이다. 한쪽 기호가 나올 때마다 상대와 붙어 나오면 붙어 나온 횟수가 그 기호의 횟수와 같아져 점수는 1/(상대 기호의 횟수)가 되므로, 같은 조건이면 상대가 드물수록 점수가 높다. 세 쌍의 점수가 같은 것은 세 쌍 모두 횟수 20인 a나 t를 상대로 끼고 있어서다.

> **표준과 관례** WordPiece의 학습 점수는 출처마다 다르게 적힌다. GNMT 논문은 language model likelihood 최대화로 [@Wu2016], Transformers 개념 문서는 위 점수식으로 [@HuggingFace2026t] 적는다. 반면 tokenizers v0.23.3의 `WordPieceTrainer`는 `BpeTrainer`로 쌍 빈도 학습을 한 뒤 그 vocabulary를 WordPiece model로 옮긴다 [@HuggingFace2026s]. 이 장의 WordPiece 측정(§5.4)은 이 구현을 썼으므로 「BPE 빈도로 학습한 vocabulary + `##` + 아래의 encode」다.

**encode.** tokenizers의 WordPiece는 단어 앞에서부터, 남은 부분 전체에서 시작해 끝을 한 글자씩 줄이며 vocabulary에 있는 가장 긴 조각을 고른다 [@HuggingFace2026s]. 첫 조각이 아니면 `##`를 붙여 찾는다 [@HuggingFace2026s]. 어느 위치에서든 맞는 조각을 못 찾으면 단어 전체를 unknown token 하나로 바꾼다 [@HuggingFace2026s]. merge를 순서대로 적용하는 BPE와 달리 학습한 vocabulary만 있으면 된다.

**BERT의 post-processing.** BERT는 모든 sequence의 첫 token을 classification token `[CLS]`로 두고, 그 마지막 hidden state(은닉 상태)를 classification(분류) task(과제)에 쓰는 sequence 전체의 표현으로 쓴다 [@Devlin2019]. 문장 쌍은 한 sequence로 묶어 `[SEP]`로 가르고, token마다 문장 A·B 가운데 어디에 속하는지 나타내는 학습된 embedding을 더한다 [@Devlin2019]. tokenizers 문서는 이 형식을 `TemplateProcessing`으로 만든다 [@HuggingFace2026r]. template의 `$A`·`$B`는 입력 sequence이고, `:1`은 그 부분의 type_id를 정한다 [@HuggingFace2026r]. type_id는 앞에서 말한 문장 A·B의 embedding 가운데 어느 것을 더할지 가리키는 번호다. 문서의 BERT tokenizer 재현 예는 special token으로 `[UNK]`·`[CLS]`·`[SEP]`·`[PAD]`·`[MASK]`를 둔다 [@HuggingFace2026r]. `[MASK]`는 masked language modeling(마스크 언어 모델링)에서 가린 자리에 넣는 token이다 [@Devlin2019]. `[PAD]`는 길이가 다른 sequence를 한 batch로 묶을 때 짧은 sequence 뒤를 채우는 token이다([5.5장 §5.2](../part05-architectures/05-05-attention.md#52-padding-mask)). §3.1의 단어 빈도로 작은 WordPiece를 학습하고 BERT 형식의 post-processor를 붙인다.

```python
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers

counts = {"cat": 6, "cats": 3, "hat": 5, "hats": 2, "chat": 4}
text = " ".join(w for w, n in counts.items() for _ in range(n))
special = ["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
trainer = trainers.WordPieceTrainer(vocab_size=20, special_tokens=special, show_progress=False)
tok.train_from_iterator([text], trainer=trainer)
tok.post_processor = processors.TemplateProcessing(               # BERT의 입력 형식
    single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
    special_tokens=[(t, tok.token_to_id(t)) for t in ["[CLS]", "[SEP]"]])
print(sorted(tok.get_vocab()))                                    # 문자열 순
enc = tok.encode("chats", "bat")                                   # 문장 쌍
print(enc.tokens)
print(enc.type_ids)
```

```text
['##a', '##at', '##h', '##s', '##t', '[CLS]', '[MASK]', '[PAD]', '[SEP]', '[UNK]', 'a', 'c', 'cat', 'cats', 'ch', 'chat', 'h', 'hat', 's', 't']
['[CLS]', 'chat', '##s', '[SEP]', '[UNK]', '[SEP]']
[0, 0, 0, 0, 1, 1]
```

vocabulary는 문자열 순으로 출력했다. tokenizers의 `WordPieceTrainer`는 같은 설정에서도 token에 매기는 id의 순서가 실행마다 달라질 수 있어서다(§5.4). 세 가지가 보인다. 첫째, 같은 글자가 단어 첫머리용 `a`와 단어 안쪽용 `##a`로 vocabulary를 두 번 차지한다. 둘째, chats는 앞에서부터 가장 긴 조각 `chat`을 고른 뒤 `##s`가 됐다. 같은 단어가 BPE에서는 `['c', 'hat', 's']`였다. 셋째, bat은 `[UNK]` 하나가 됐다. b로 시작하는 조각이 없으면 단어 전체가 unknown이 된다. 글자 단위 BPE는 `['[UNK]', 'at']`로 모르는 글자만 unknown으로 두었다. post-processor가 첫 문장 앞에 `[CLS]`, 두 문장 끝에 `[SEP]`를 붙였고, 둘째 문장과 그 `[SEP]`는 type_id가 1이다. [1.5장 §6](../part01-big-picture/01-05-landmark-models.md#6-이름이-모델-하나인가-계열인가)에서 latent diffusion(잠재 확산) 원 논문이 글을 「BERT와 같은 방식으로」 token으로 쪼갰다고 한 것은 BERT의 tokenizer를 썼다는 말이고 [@Rombach2022], 그 tokenizer가 이 절의 WordPiece다.

### 5.2 Unigram

BPE와 WordPiece는 작은 vocabulary에서 합쳐 키운다. Kudo의 unigram language model을 쓰는 Unigram tokenization(줄여 Unigram)은 반대로 큰 vocabulary에서 조각을 지워 줄인다.

**모델.** unigram language model은 각 subword가 서로 상관없이 나온다고 가정하고, subword 열의 확률을 각 subword 확률의 곱으로 둔다 [@Kudo2018].

$$P(\mathbf{x}) = \prod_{i=1}^{M} p(x_i)$$

$\mathbf{x} = (x_1, \dots, x_M)$은 한 문장을 나눈 subword 열이고, $p(x_i)$는 vocabulary의 subword $x_i$가 나올 확률이다. vocabulary 전체에서 $p$를 더하면 1이다 [@Kudo2018]. 같은 vocabulary로도 한 문장을 여러 방식으로 나눌 수 있는데 [@Kudo2018], 그 가운데 확률이 가장 큰 segmentation은 Viterbi algorithm으로 구한다 [@Kudo2018].

손으로 해 본다. vocabulary가 h·a·t·s·at·hat·ats 일곱이고, 확률을 h·a·t는 0.05씩, s는 0.10, at는 0.20, hat는 0.25, ats는 0.30으로 지어낸다(합 1). hats를 이 vocabulary로 나누는 방식은 넷이다.

| segmentation | 확률의 곱 |
|---|---|
| hat · s | $0.25 \times 0.10 = 0.025$ |
| h · ats | $0.05 \times 0.30 = 0.015$ |
| h · at · s | $0.05 \times 0.20 \times 0.10 = 0.001$ |
| h · a · t · s | $0.05 \times 0.05 \times 0.05 \times 0.10 = 0.0000125$ |

확률이 가장 큰 것은 hat · s다. 확률은 모두 1보다 작아 곱할 때마다 곱이 줄어든다. 그래서 조각이 적은 segmentation일수록 곱이 커지기 쉽다. 다만 hat · s와 h · ats처럼 조각 수가 같으면 subword의 확률이 가른다. 단어가 길면 나누는 방식이 빠르게 늘어 모두 늘어놓기 어렵다. Viterbi algorithm은 가능한 경로가 길이에 따라 기하급수로 느는 문제에서, 각 단계의 지점마다 그 지점까지 확률이 가장 큰 경로 하나만 남기며 앞으로 나아가 확률이 가장 큰 경로를 찾는다 [@Bishop2006]. 계산량은 길이에 비례해 는다 [@Bishop2006]. segmentation에서는 글자 위치가 지점이다. hats의 위치 3(hat까지)에 이르는 경로 hat(0.25), h · at(0.01), h · a · t 가운데 hat 하나만 남기고, 위치 4에서는 hat 뒤에 s를 붙인 0.025와 h 뒤에 ats를 붙인 0.015를 비교해 hat · s를 고른다.

subword마다의 확률은 vocabulary가 주어지면 EM algorithm으로 추정한다 [@Kudo2018]. EM(expectation-maximization) algorithm은 지금의 parameter 값으로 보이지 않는 변수의 확률을 계산하는 E step과, 그 확률로 parameter를 다시 추정하는 M step을 번갈아 하며 log-likelihood(로그 가능도)를 키워 간다 [@Bishop2006]. tokenizers의 `UnigramTrainer`에서는 E step이 지금 확률로 subword마다의 기대 빈도를 세고, M step이 그 빈도로 확률을 다시 정한다 [@HuggingFace2026s]. 여기서 parameter는 subword마다의 확률 $p$이고, 보이지 않는 변수는 각 문장이 어느 segmentation으로 나뉘었는가다. 그래서 subword가 나온 횟수를 그대로 세지 못하고, 가능한 segmentation마다 그 확률로 가중해 센 기대값을 쓴다.

**학습.** 충분히 큰 seed vocabulary에서 시작한다 [@Kudo2018]. seed는 모든 글자와 corpus에서 가장 자주 나오는 부분 문자열의 합집합이 자연스럽다 [@Kudo2018]. 그다음 원하는 크기가 될 때까지 (a) vocabulary를 고정하고 EM으로 확률을 다시 추정하고, (b) 각 subword를 지울 때 likelihood가 줄어드는 정도를 계산하고, (c) 그 값 순으로 상위 일부(예: 80%)만 남기기를 반복한다 [@Kudo2018]. out-of-vocabulary를 피하려고 글자 하나짜리 subword는 언제나 남긴다 [@Kudo2018]. tokenizers의 `UnigramTrainer`도 EM과 pruning(가지치기, 위 (b)·(c)처럼 조각을 지우는 일)을 번갈아 반복한다 [@HuggingFace2026s]. 조각 수가 `vocab_size`의 1.1배 이하가 되면 반복을 멈추고, 마지막에 `vocab_size`에 맞춰 줄인다 [@HuggingFace2026s].

**subword regularization.** BPE는 greedy하고 결정적인 기호 치환이라 여러 segmentation을 확률과 함께 낼 수 없다 [@Kudo2018]. Unigram은 segmentation마다 확률이 있으므로 학습 중에 여러 segmentation을 뽑아 쓸 수 있다. Kudo는 확률적으로 뽑은 여러 subword segmentation으로 모델을 학습하는 regularization(규제) 방법을 subword regularization이라 부르고 [@Kudo2018], 여러 corpus에서 일관된 개선을, 특히 학습 데이터가 적은 설정(low resource)과 test 글이 학습 글과 다른 분야인 설정(out-of-domain)에서 큰 개선을 보고했다 [@Kudo2018]. inference(추론) 때는 가장 확률이 큰 segmentation을 쓴다 [@HuggingFace2026t].

### 5.3 SentencePiece

SentencePiece는 알고리즘이 아니라 도구 이름이다. Kudo·Richardson의 SentencePiece는 BPE와 unigram language model을 구현한 tokenizer·detokenizer다 [@Kudo2018b]. 미리 나눈 단어가 아니라 원문 문장에서 바로 학습하도록 확장했다 [@Kudo2018b]. 특정 언어에 매이지 않게 만들었다 [@Kudo2018b]. 입력을 Unicode 글자 열로 보고 띄어쓰기도 보통 기호로 다룬다 [@Kudo2018b]. 먼저 띄어쓰기를 meta symbol `▁`(U+2581)로 바꾼 뒤 나누므로, decode는 token을 이어 붙이고 `▁`를 띄어쓰기로 바꾸면 된다 [@Kudo2018b]. 띄어쓰기로 단어를 나누지 않는 중국어·일본어 같은 언어를 위한 설계다 [@HuggingFace2026t]. SentencePiece는 merge 횟수 대신 최종 vocabulary 크기를 정한다. merge 횟수는 BPE에만 있는 hyperparameter라 unigram language model에 쓸 수 없기 때문이다 [@Kudo2018b].

### 5.4 같은 원고로 셋을 비교하기

| 알고리즘 | 학습 방향 | 고르는 기준 | encode | 단어 경계 표시(예) | 확인한 사용처 |
|---|---|---|---|---|---|
| BPE | 작은 vocabulary에서 합친다 | 쌍 빈도 | merge를 배운 순서대로 | byte-level은 앞 띄어쓰기 `Ġ` | GPT-2(byte-level), SmolLM2 |
| WordPiece | 작은 vocabulary에서 합친다 | likelihood(점수식은 출처마다 다르다) | 앞에서부터 가장 긴 조각 | 단어 안쪽 `##` | GNMT(`_`로 표시), BERT |
| Unigram | 큰 vocabulary에서 지운다 | 지울 때 likelihood 손실 | 확률이 가장 큰 segmentation(Viterbi) | SentencePiece는 `▁` | SentencePiece가 구현 |

비교할 때는 vocabulary 크기를 맞춰야 한다. 크기가 다르면 token 수의 차이가 알고리즘 때문인지 크기 때문인지 가를 수 없다. 코드 폴더의 `compare_algorithms.py`는 5부 원고 전체를 같은 pre-tokenizer `Whitespace`(띄어쓰기와 문장 부호에서 나눈다)로 나누고, special token `[UNK]` 하나와 함께 셋을 vocabulary 4,000으로 학습했다. 실제 크기가 셋 모두 4,000이어서 token 수를 나란히 놓는다.

| 잰 것 | BPE | WordPiece | Unigram |
|---|---|---|---|
| 실제 vocabulary | 4,000 | 4,000 | 4,000 |
| 원고 전체 token 수 | 147,476 | 155,348~155,350 | 169,097 |
| tokenization | `token` `ization` | `token` `##ization` | `token` `ization` |
| embeddings | `embeddings` | `embeddings` | `embedding` `s` |
| 임베딩은 | `임베딩` `은` | `임베딩` `##은` | `임` `베` `딩` `은` |
| 학습률 | `학습률` | `학습` `##률` | `학습` `률` |

WordPiece의 vocabulary 4,000개 가운데 1,286~1,290개가 `##`로 시작하는 단어 안쪽용 token이었다. 이 가운데 720개 남짓은 같은 조각이 첫머리용으로도 있는 token이다(글자 하나짜리 `##` 조각 590개는 모두 그렇다). 같은 조각이 vocabulary를 두 번 차지하는 몫이다. 나머지 560개 남짓은 단어 안쪽용으로만 있는 조각이다. WordPiece 줄과 이 수들의 범위는 같은 설정을 새 프로세스로 수십 번 돌린 결과다. tokenizers 0.23.3의 `WordPieceTrainer`는 이 원고에서 실행마다 결과가 조금 달랐고, BPE와 Unigram은 매번 같았다. 이 원고에서 token 수는 BPE가 가장 적고 Unigram이 가장 많았다. 다만 학습한 원고를 그대로 나눈 수이고 원고 하나의 결과다. 중심은 같은 단어가 어떻게 다르게 나뉘는가다. BPE는 배운 merge가 허락하는 만큼 합쳤고, WordPiece는 단어 안쪽 조각에 `##`를 달았으며, Unigram은 「임베딩은」을 글자 넷으로 나누는 segmentation을 확률이 가장 크다고 골랐다.

> **핵심** BPE는 쌍 빈도로 합치며 merge 순서를 배우고, WordPiece는 likelihood로 합치며 가장 긴 조각부터 고르고, Unigram은 큰 vocabulary에서 지우며 확률이 가장 큰 segmentation을 고른다. SentencePiece는 띄어쓰기를 `▁`로 글의 일부로 다루며 BPE와 Unigram을 구현한 도구다.

## 6. 언어마다 token 수가 다른 까닭

### 6.1 같은 뜻, 다른 token 수

같은 뜻의 문장을 영어·독일어·한국어·일본어·중국어로 직접 쓰고, 코드 한 줄과 숫자 열을 더해 SmolLM2로 나눈다.

```python
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
texts = {
    "en": "The weather is nice today, so I will walk to the library.",
    "de": "Das Wetter ist heute schön, also gehe ich zu Fuß zur Bibliothek.",
    "ko": "오늘은 날씨가 좋아서 도서관까지 걸어갈 것이다.",
    "ja": "今日は天気が良いので、図書館まで歩いて行きます。",
    "zh": "今天天气很好，所以我要走路去图书馆。",
    "code": "for i in range(10):\n    print(i * i)",
    "num": "3.14159 2026 1234567890",
}
for name, text in texts.items():
    ids = tok.encode(text)
    print(f"{name:<5}{len(text):>4}자{len(text.encode('utf-8')):>4} byte{len(ids):>4} token")
print(tok.convert_ids_to_tokens(tok.encode("1234567890")))
```

```text
en     57자  57 byte  14 token
de     64자  66 byte  23 token
ko     26자  66 byte  57 token
ja     24자  72 byte  44 token
zh     18자  54 byte  34 token
code   36자  36 byte  15 token
num    23자  23 byte  23 token
['1', '2', '3', '4', '5', '6', '7', '8', '9', '0']
```

이 문장들에서 한국어는 영어의 4배 넘는 token이 들었다. 한국어 문장은 66 byte에 57 token으로, byte 하나에 token 하나에 가깝다. 까닭은 셋으로 나눠 볼 수 있다.

**(1) merge는 tokenizer를 학습한 글에서 나온다.** BPE는 학습 글에 자주 나온 쌍을 합친다. 학습 글에 드문 언어의 글자는 byte를 합치는 merge가 적어 byte 가까이 잘게 나뉜다. 이것을 같은 예문을 두 tokenizer로 나눠 확인했다. 코드 폴더의 `languages.py`는 SmolLM2 tokenizer와, 이 책 5부 원고로 학습한 byte-level BPE(vocabulary 4,000, §3.4와 같은 설정)로 예문을 나눈다.

| 예문 | 글자 | byte | SmolLM2 | 책 원고 BPE 4,000 |
|---|---|---|---|---|
| en | 57 | 57 | 14 | 32 |
| de | 64 | 66 | 23 | 43 |
| ko | 26 | 66 | 57 | 23 |
| ja | 24 | 72 | 44 | 70 |
| zh | 18 | 54 | 34 | 53 |
| code | 36 | 36 | 15 | 15 |
| num | 23 | 23 | 23 | 23 |

![같은 뜻 예문의 token 수](../figures/07-01-languages.svg)

그림: 예문마다 위 막대(주황)가 SmolLM2, 아래 막대(파랑)가 이 책 원고로 학습한 BPE 4,000의 token 수다. 한국어와 영어의 순서가 두 tokenizer에서 뒤집힌다.

한국어 위주의 원고로 학습한 BPE는 vocabulary가 SmolLM2의 12분의 1인데도 한국어 문장을 23 token으로 나눴고, 영어 문장은 32 token으로 나눴다. 「도서관」은 SmolLM2에서 byte 하나씩 9 token이고 원고 BPE에서 「도」·「서」·「관」 3 token이었다. `" library"`는 SmolLM2에서 token 하나, 원고 BPE에서 6 token이었다. 원고에 거의 없는 일본어·중국어 예문은 원고 BPE에서 SmolLM2보다 더 잘게 나뉘었다. 같은 알고리즘이라도 어떤 글로 학습했느냐가 나뉘는 모양을 정한다. SmolLM2 논문은 SmolLM2(1.7B) 학습에 Allal 등(2024)의 tokenizer를 썼고, 이 tokenizer의 vocabulary는 49,152 token이며 FineWeb-edu 70%, Cosmopedia-v2 15%, OpenWebMath 8%, StarCoderData 5%, StackOverflow 2%의 섞음으로 학습했다고 적는다 [@Allal2025]. 이것은 1.7B 학습 설정 절의 서술이다. 논문은 135M이 1.7B와 같은 구조를 쓰되 attention에는 [7.5장 §5](07-05-modern-llm-architecture.md#5-keyvalue를-나눠-쓰기-mqa와-gqa)에서 보는 변형인 grouped-query attention(GQA)을 쓴다고 적는다 [@Allal2025]. 135M의 `vocab_size`도 49152로 같다 [@HuggingFace2025].

**(2) UTF-8의 byte 수가 문자 체계마다 다르다.** 한국어 예문 26자 가운데 한글 음절이 20자이고 나머지 6자가 띄어쓰기와 마침표라, $20 \times 3 + 6 = 66$ byte다. 영어 57자는 57 byte다. byte에서 시작하는 tokenizer에서 merge가 적은 언어는 byte 수에 가까운 token을 쓰므로, 한 글자에 byte가 많은 문자 체계일수록 불리하다. Petrov 등도 다국어 tokenization 차이의 원천을 둘로 든다: 같은 내용을 쓰는 데 필요한 글자 수의 자연스러운 차이와, UTF-8이 문자 체계마다 다른 byte 수로 code point를 encode하는 것이다 [@Petrov2023].

**(3) pre-tokenizer 규칙.** SmolLM2의 `tokenizer.json`은 숫자를 한 자리씩 뗀다(§2.2). 규칙이 merge보다 앞에서 숫자를 한 자리씩 갈라 놓으므로, merge가 숫자 둘 이상을 한 token으로 합칠 수 없다(§2.1). 숫자 예문은 23자가 23 token, `1234567890`은 10 token이 됐다. 같은 `Digits` 규칙을 쓴 원고 BPE도 23이다. 위 블록이 쓴 transformers 5.24.1의 `AutoTokenizer`는 이 tokenizer를 `GPT2Tokenizer`로 불러오고, 그 객체의 pre-tokenizer는 `ByteLevel` 하나뿐이라 `Digits`가 없다. 그래도 예문의 결과가 같은 것은 SmolLM2의 vocabulary에서 숫자 0~9가 든 token이 한 자리 숫자 열 개뿐이어서다. 다만 `Digits`가 없으면 0~9와 ① 같은 숫자 글자 바로 앞의 띄어쓰기나 줄바꿈이 다른 조각으로 나뉘어, 원고 전체의 token 수는 379,641(`tokenizer.json` 그대로)과 379,698(`AutoTokenizer`)로 조금 다르다. §3.4 표의 SmolLM2 줄은 `tokenizer.json`을 tokenizers로 그대로 읽은 값이다. 코드 예문은 두 tokenizer 모두 15 token이었다.

### 6.2 무엇이 달라지나

token 수는 비용이다. Petrov 등은 언어마다 token 수가 다르면 token이나 글자당 과금하는 서비스의 비용, 처리 시간, 고정된 context에 들어가는 글의 양에서 언어 사이에 불공정이 생긴다고 논증한다 [@Petrov2023]. 같은 context window(최대 token 수)에 넣을 수 있는 한국어 글은 이 예문들로 보면 SmolLM2에서 영어의 4분의 1 안팎이다. 생성도 token 하나에 forward pass 한 번이므로 같은 뜻의 답에 step이 그만큼 더 든다. tokenizer가 다른 두 모델의 perplexity를 그대로 비교할 수 없는 것도 token의 단위가 달라서다([7.4장 §3.1](07-04-language-model-evaluation.md#31-tokenizer와-단위)).

이 장의 예문은 직접 쓴 문장 몇 개다. 「한국어는 영어보다 몇 배」라고 말하려면 같은 내용을 여러 언어로 옮긴 큰 자료에서 재야 한다. Petrov 등은 문장 $s_A$와 그 번역 $s_B$의 tokenizer 길이 비 $|t(s_A)|/|t(s_B)|$를 A의 B 대비 premium이라 정의한다 [@Petrov2023]. $t(s)$는 문장 $s$를 tokenizer $t$로 나눈 token 열이고, $|t(s)|$는 그 길이, 곧 token 수다 [@Petrov2023]. 측정에는 Wikipedia에서 뽑은 같은 2,000문장을 사람이 200개 언어로 옮긴 FLORES-200을 썼다 [@Petrov2023]. 그 결과 같은 글을 여러 언어로 옮기면 tokenization 길이가 경우에 따라 최대 15배까지 달랐고, 다국어용으로 학습한 tokenizer에서도 차이가 남았다 [@Petrov2023]. 글자 단위·byte 단위 모델도 어떤 언어 쌍에서는 encode 길이가 4배 넘게 차이 났다 [@Petrov2023]. ChatGPT·GPT-4의 tokenizer(cl100k_base)는 같은 글에 영어보다 이탈리아어 약 1.6배, 불가리아어 2.6배, 아랍어 3배의 token을 썼다 [@Petrov2023]. 저자들은 같은 내용에 언어마다 비슷한 길이를 내는 multilingual tokenization parity를 주장한다 [@Petrov2023].

> **핵심** 같은 뜻의 문장도 tokenizer에 따라 token 수가 다르다. merge가 tokenizer를 학습한 글에서 나오고, UTF-8에서 문자 체계마다 한 글자의 byte 수가 다르며, pre-tokenizer 규칙이 merge가 넘을 수 없는 경계를 정하기 때문이다(숫자는 한 자리씩). token 수는 context에 들어가는 글의 양, 생성 step, 비용을 바꾼다.

## 7. tokenizer는 모델의 일부다

### 7.1 special token

special token은 글의 조각이 아니라 sequence의 경계나 역할을 표시하려고 vocabulary에 따로 둔 token이다. BERT의 `[CLS]`·`[SEP]`(§5.1)가 그 예다. SmolLM2의 special token을 본다.

```python
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
print(tok.bos_token, tok.eos_token, tok.unk_token, tok.pad_token)
print(len(tok.all_special_tokens), tok.convert_ids_to_tokens([0, 1, 2]))
print(tok("Hello")["input_ids"], tok("Hello", add_special_tokens=False)["input_ids"])
print(tok.encode("<|im_start|>Hello<|im_end|>"))               # special token은 쪼개지지 않는다
for w in ["Hello", " Hello", "hello", "HELLO"]:
    print(repr(w), tok.encode(w), tok.convert_ids_to_tokens(tok.encode(w)))
```

```text
<|endoftext|> <|endoftext|> <|endoftext|> None
17 ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
[19556] [19556]
[1, 19556, 2]
'Hello' [19556] ['Hello']
' Hello' [38699] ['ĠHello']
'hello' [28120] ['hello']
'HELLO' [56, 4210, 6426] ['H', 'EL', 'LO']
```

- **bos·eos·unk가 모두 `<|endoftext|>`(id 0)다.** `config.json`도 bos_token_id와 eos_token_id를 0으로 둔다 [@HuggingFace2025]. 그런데 `tok.unk_token`은 이름만 있다. `tokenizer.json`의 BPE model에는 `unk_token`이 없으므로(§2.2) model은 unknown token을 내지 않고, 빠진 byte는 §4.2처럼 그냥 사라진다.
- **pad token이 없다.** 길이가 다른 문장을 한 batch로 묶어 생성할 때 빈 자리를 무엇으로 채우는지, 곧 padding(패딩)은 [7.2장 §2.3](07-02-llm-generation.md#23-길이가-다른-prompt를-한-번에-왼쪽-padding)에서 본다.
- **special token은 17개이고 쪼개지지 않는다.** `<|im_start|>`와 `<|im_end|>`는 글 안에 써도 id 1과 2 하나씩이 됐다. transformers 문서도 `add_special_tokens`로 더한 special token은 tokenize 때 쪼개지지 않는다고 쓴다 [@HuggingFace2026t].
- **`add_special_tokens`를 꺼도 결과가 같다.** `encode`의 `add_special_tokens` 인자(기본 True)는 encode할 때 special token을 붙일지 정한다 [@HuggingFace2026t]. SmolLM2는 `tokenizer.json`에 post-processor가 없고, transformers가 만든 post-processor도 special token을 붙이지 않아 기본값에서도 bos를 붙이지 않았다. 모델마다 다르므로 직접 출력해 확인해야 한다.
- **앞 띄어쓰기와 대소문자가 다르면 다른 token이다.** `Hello`·` Hello`·`hello`는 서로 다른 id이고, `HELLO`는 token 셋으로 나뉜다. id가 다르면 embedding 행도 다르다. [5.4장 §4.3](../part05-architectures/05-04-embeddings-tokens.md#43-smollm2의-이웃)에서 `' king'`과 `' King'`이 따로 배운 이웃이었던 것과 같다.

### 7.2 규칙을 바꾸는 것과 token을 덧붙이는 것

tokenizer와 모델은 id로 이어져 있다. embedding matrix의 행 $i$는 id $i$인 token의 vector다(5.4장). 그래서 tokenizer를 다루는 두 일은 결과가 크게 다르다.

- **규칙을 바꾼다.** merge 목록이나 vocabulary를 다시 학습하면 같은 글이 다른 id 열이 되고, 같은 id가 다른 조각을 가리키게 된다. 학습한 embedding 행과 출력 layer(층)의 행이 더는 그 token의 vector가 아니므로 모델을 다시 학습해야 한다. normalization이나 pre-tokenization만 바꾸면 id의 뜻은 그대로지만, 같은 글이 학습 때와 다른 token 열로 나뉠 수 있다. 그런 곳에서 모델은 학습 때 보지 못한 꼴의 입력을 받는다. 그 영향은 경우마다 다르다. SmolLM2는 `Digits`가 빠진 `AutoTokenizer`로도 이 장의 예문이 같은 token으로 나뉘었다(§6.1 (3)).
- **token을 덧붙인다.** 기존 id는 그대로 두고 vocabulary 끝에 새 token을 더한다. transformers의 `add_tokens`는 vocabulary에 없는 새 token을 끝에 더하고 [@HuggingFace2026t], `add_special_tokens`도 vocabulary에 없는 special token을 현재 마지막 index 뒤에 더한다 [@HuggingFace2026t]. 그러면 모델의 token embedding matrix도 tokenizer에 맞게 늘려야 하고, 그때 `resize_token_embeddings()`를 쓴다 [@HuggingFace2026t].

SmolLM2에 pad token을 하나 덧붙여 본다. 이 블록은 모델 전체를 float32로 불러온다.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
old = model.get_input_embeddings().weight.detach().clone()      # (V, D)
print(tok.add_special_tokens({"pad_token": "<pad>"}), len(tok), tok.pad_token_id)
model.resize_token_embeddings(len(tok))                         # 행을 하나 늘린다
new = model.get_input_embeddings().weight
print(tuple(old.shape), tuple(new.shape), tuple(model.lm_head.weight.shape))
print(torch.equal(new[:-1], old), new.data_ptr() == model.lm_head.weight.data_ptr())
print(tok.encode("<pad>Hello"))
```

```text
1 49153 49152
(49152, 576) (49153, 576) (49153, 576)
True True
[49152, 19556]
```

새 token `<pad>`는 id 49152, vocabulary의 끝에 붙었다. embedding이 `(49153, 576)`으로 한 행 늘었고, 앞 49,152행은 원래 값과 똑같다. SmolLM2는 weight tying([5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying))을 하므로 출력 layer도 같은 tensor(텐서)로 함께 늘었다. 문서에 따르면 `resize_token_embeddings`는 크기를 늘리면 새로 초기화한 vector를 끝에 더하고, `mean_resizing`(기본 True)이면 새 행을 기존 embedding의 평균과 covariance(공분산)를 가진 multivariate normal distribution(다변량 정규 분포)에서 뽑는다 [@HuggingFace2026n]. 소스의 docstring은 모델 클래스에 `tie_weights()`가 있으면 크기를 바꾼 뒤 weight tying도 맞춘다고 적는다 [@HuggingFace2026m]. 새 행은 아직 아무것도 배우지 않았다. pad처럼 계산에서 가려지는 token과 달리([5.5장 §5.2](../part05-architectures/05-05-attention.md#52-padding-mask)의 padding mask), chat 형식의 token처럼 모델이 읽고 써야 하는 token은 그 행을 학습해야 뜻을 가진다. chat 형식의 special token처럼 새 token을 덧붙여 학습하는 일은 9.3장에서 본다.

### 7.3 작은 language model을 만들 때 정할 것

| 정할 것 | 이 장에서 본 것 |
|---|---|
| 알고리즘 | BPE는 merge 순서를, WordPiece는 `##` 조각과 가장 긴 조각 encode를, Unigram은 확률이 가장 큰 segmentation을 쓴다(§3·§5) |
| vocabulary 크기 | 크면 sequence가 짧고 embedding parameter $V \cdot D$가 크다(§3.4) |
| 기본 기호 | byte-level이면 `initial_alphabet`에 byte 256개를 모두 준다. 아니면 처음 보는 byte가 사라질 수 있다(§4) |
| 학습 글 | merge는 학습 글에서 나온다. 모델이 다룰 언어와 글의 종류로 tokenizer를 학습한다(§6) |
| pre-tokenization 규칙 | 숫자를 한 자리씩 뗄지, 띄어쓰기를 어떻게 붙일지가 token이 넘을 수 없는 경계를 정한다(§2·§6) |
| special token | 문서 끝, 대화 역할, padding 등 필요한 token을 처음부터 vocabulary에 둔다. 나중에 덧붙이면 그 행을 따로 학습해야 한다(§7) |

tokenizer를 직접 학습해 작은 모델에 붙이는 일은 [8.6장](../part08-pretraining/08-06-build-small-gpt.md#12-byte-level-bpe-4096)에서, 경량 language model의 설계 결정으로서의 tokenizer는 14.3장에서 본다.

> **핵심** tokenizer는 모델의 일부다. 모델은 id로 embedding 행을 찾으므로 merge·vocabulary 규칙을 바꾸면 모델을 다시 학습해야 한다. 기존 id를 두고 vocabulary 끝에 token을 덧붙이는 것은 embedding과 출력 layer의 행을 늘리고 그 행을 학습하는 일이다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| token과 단어 | token은 tokenizer가 나눈 조각이다. 단어 하나가 token 여럿(`' token'` + `'ization'`)일 수도, 띄어쓰기를 포함한 token 하나(`' Hello'`)일 수도 있다 |
| tokenizer와 embedding layer | tokenizer는 글을 id 열로 바꾸는 학습된 규칙이고 network 밖에서 돈다. 그래도 id의 뜻을 정하므로 이 장은 tokenizer를 모델의 일부로 본다(§7). embedding layer는 id로 `(V, D)` matrix의 행을 꺼내는 모델 안의 layer다(5.4장) |
| BPE의 학습과 encode | 학습은 corpus에서 merge 목록을 만든다. encode는 새 글에 그 merge를 배운 순서대로 적용한다 |
| byte-level BPE와 byte fallback | byte-level BPE는 모든 글을 처음부터 byte로 바꿔 나눈다. byte fallback은 글자로 나누다가 vocabulary에 없는 글자만 byte token으로 나눈다 |
| text normalization과 feature normalization | 앞은 tokenizer가 글자를 다듬는 일(소문자화, Unicode normalization)이고, 뒤는 숫자 feature의 범위를 맞추는 일이다 |
| `Ġ`·`▁`·`##` | `Ġ`는 byte-level에서 띄어쓰기 byte를 보이게 바꾼 글자, `▁`는 SentencePiece가 띄어쓰기를 바꾼 meta symbol, `##`는 WordPiece가 단어 안쪽 조각에 붙이는 접두사다 |
| BPE의 vocabulary 크기 | 기본 기호 + merge가 만든 token + added token이다. SmolLM2는 235 + 48,900 + 17 = 49,152다 |
| config의 `unk_token`과 model의 unknown token | SmolLM2는 tokenizer 설정에 `unk_token` 이름이 있지만, BPE model에 `unk_token`이 없어 unknown token을 내지 않는다. 기본 기호에 없는 byte는 사라진다 |
| token 수와 글자 수 | 같은 글도 tokenizer마다 token 수가 다르다. 한국어 26자가 SmolLM2에서 57 token, 책 원고 BPE에서 23 token이었다 |

## 정리

- tokenization은 글을 token 열로 나누고 id로 바꾸는 일이다. 단어 단위는 vocabulary가 커지고 처음 보는 단어(OOV)가 생기며, 이 책 원고에서 마지막 장 단어의 37%가 앞 장들에 없었다. 글자·byte 단위는 sequence가 길다. subword tokenization은 자주 나오는 조각만 token 하나로 둔다.
- tokenizer는 normalization → pre-tokenization → model → post-processing의 파이프라인이고, 학습하는 것은 model 단계의 규칙이다. SmolLM2는 normalization·post-processing 없이 숫자 한 자리씩 + ByteLevel로 나누고, vocabulary 49,152 = 기본 기호 235 + merge 결과 48,900 + added token 17이다.
- BPE는 가장 자주 붙어 나오는 쌍을 합치기를 반복해 merge 목록을 배우고, encode는 그 merge를 배운 순서대로 적용한다. 동률 규칙을 소스대로 맞춘 직접 구현은 `BpeTrainer`와 merge 200개가 순서까지 같았다. vocabulary를 키우면 sequence가 짧아지지만 embedding parameter가 비례해 는다.
- byte 256개가 모두 기본 기호에 있으면 unknown token이 없다. 이것은 GPT-2의 설계다. SmolLM2에는 byte 21개가 없어 `"a\x04b"`가 `'ab'`로 돌아왔다. `BpeTrainer`는 학습 글에 없는 byte를 `initial_alphabet`로 주지 않으면 기본 기호에 넣지 않는다.
- WordPiece는 `##` 조각과 앞에서부터 가장 긴 조각 encode, Unigram은 큰 vocabulary에서 지우는 학습과 Viterbi encode를 쓴다. SentencePiece는 띄어쓰기를 `▁`로 다루는 도구다. 같은 원고·같은 크기에서 같은 단어가 셋에서 다르게 나뉘었다.
- 같은 뜻의 문장도 tokenizer에 따라 token 수가 다르다. merge가 학습 글에서 나오고, UTF-8에서 한글은 한 글자가 3 byte이며, pre-tokenizer 규칙이 merge가 넘을 수 없는 경계를 정하기 때문이다. tokenizer를 바꾸면 모델을 다시 학습해야 하고, token을 덧붙이면 embedding 행을 늘려 학습해야 한다.

## 확인 문제

1. 단어 빈도가 dog 5번, dogs 2번, fog 3번, frog 1번이다. 글자에서 시작하는 BPE가 배우는 merge 둘은 무엇이고, 각각의 빈도는 얼마인가?
2. 1번의 merge로 처음 보는 단어 fogs와 bog를 encode하면? 기본 기호는 d·f·g·o·r·s이고, 모르는 글자는 `[UNK]`로 둔다.
3. byte-level BPE에 unknown token이 없으려면 무엇이 필요한가? SmolLM2에서 `"a\x04b"`가 decode하면 `'ab'`가 되는 까닭은?
4. 같은 뜻의 문장이 SmolLM2에서 한국어일 때 영어보다 token이 훨씬 많았다. 이 장에서 본 까닭 둘을 들어라.
5. $D = 576$인 모델에서 vocabulary를 1,000에서 4,000으로 4배 키우면 embedding parameter는 어떻게 되나? sequence 길이도 4분의 1이 되나?

<details>
<summary>답</summary>

1. 처음 쌍 빈도는 (o, g)가 dog·dogs·fog·frog에서 5 + 2 + 3 + 1 = 11로 가장 크다. 첫 merge는 o + g → og다. 그다음 (d, og)가 5 + 2 = 7로 가장 크다(f + og는 3). 둘째 merge는 d + og → dog다.
2. fogs는 f·o·g·s에서 (o, g)를 합쳐 `['f', 'og', 's']`다. (d, og)는 d가 없어 적용되지 않는다. bog는 b가 기본 기호에 없으므로 `['[UNK]', 'og']`다.
3. byte 256개가 모두 기본 기호(vocabulary)에 있어야 한다. 그러면 어떤 글도 byte 하나씩까지는 나눌 수 있다. SmolLM2의 vocabulary에는 byte 0x04의 기호가 없고, BPE model에 `byte_fallback`도 `unk_token`도 없다. 그래서 0x04는 encode에서 아무 token도 받지 못하고 사라져 id가 a와 b 둘만 남는다.
4. (1) merge는 tokenizer를 학습한 글에서 나온다. 학습 글에 한국어 쌍이 적으면 한글 byte를 합치는 merge가 적어 byte 가까이 잘게 나뉜다. 이 책 원고로 학습한 BPE에서는 순서가 뒤집혀 한국어 23, 영어 32 token이었다. (2) UTF-8에서 한글은 한 글자가 3 byte, 영어 글자는 1 byte다. byte에서 시작하는 tokenizer에서 merge가 적은 글자는 byte 수만큼 token을 쓴다. 숫자가 많은 글이라면 숫자를 한 자리씩 떼는 pre-tokenizer 규칙도 token 수를 늘린다.
5. embedding parameter는 $V \cdot D$이므로 576,000에서 2,304,000으로 4배가 된다. sequence 길이는 4분의 1이 되지 않는다. 이 장의 원고에서 1,000일 때 258,249 token, 4,000일 때 179,801 token으로 약 0.70배였다. vocabulary가 커질수록 새 merge가 줄이는 몫이 작아진다.

</details>

## 더 읽을거리

- [@Sennrich2016] §3.2. 압축 기법이던 BPE를 단어 segmentation에 맞게 고치고, Python 몇 줄의 학습 코드(Algorithm 1)와 손으로 따라 할 수 있는 예를 싣는다
- [@Radford2019] §2.2. 기본 vocabulary를 byte 256개로 두는 byte-level BPE와, 글자 범주를 넘는 merge를 막는 까닭을 설명한다
- [@Kudo2018] §3. unigram language model로 나누고, 여러 segmentation을 뽑아 학습하는 subword regularization을 제안한다
- [@Kudo2018b] §3. 띄어쓰기를 `▁`로 다뤄 normalization을 거친 글을 그대로 되살리는(lossless tokenization) SentencePiece의 설계를 설명한다
- [@Petrov2023] 같은 글을 여러 언어로 옮겨 tokenizer마다 token 수의 차이를 재고, 그 차이가 비용·처리 시간·context에 주는 영향을 논증한다
- [@HuggingFace2026r] tokenizers의 파이프라인, 학습 인자(`initial_alphabet` 등), post-processor를 예제와 함께 설명한다
