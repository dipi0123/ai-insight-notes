# 8.4 pre-training 데이터: 예제 코드

[8.4장](../../../part08-pretraining/08-04-pretraining-data.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 규칙 거르기·MinHash·사본 찾기 시연과 반복(E1)·혼합(E2) 실험, tokenizer 혼합 측정이 있다. PyTorch·NumPy·tokenizers·huggingface_hub만 쓴다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `filters.py` | §2.1 | Gopher 품질 규칙 7개를 이 책 1~7부 원고에 장 단위(57개)와 문단 단위(40자 이상, 6,670개)로 걸고 규칙마다 걸린 수와 예를 센다. stop word 규칙을 통과한 장에서 찾은 stop word와, 코드를 지우고 다시 센 수도 낸다 |
| `minhash.py` | §3.3·§3.4 | word·기호 5-gram shingle, 정확한 Jaccard similarity, hash 128개 MinHash, LSH band. 1~6부 문단 200개의 단어 2·5·10·20%를 바꾼 사본으로 추정 오차와 band 설정마다 후보가 된 비율을 식의 값과 비교하고, 바뀐 단어에 든 단어·기호 단위의 몫과 그 단위 하나당 사라진 shingle 수를 센다 |
| `dedup_code.py` | §3.5 | 같은 커밋의 `book/code` 아래 `.py` 154개에서 exact 사본을 지우고, MinHash·LSH로 near-duplicate 묶음을 찾고, 묶음 단위로 train·val을 나눈다. 7부와 1~6부 사이의 같은 문단도 센다. E2의 분야 B가 이 나누기다 |
| `rep_train.py` | §4.2 | 실험 E1. 반복 몫 12.5%를 고정하고 반복 횟수 $k$ = 1·4·16·64를 seed 5~7로 1,024 step씩 학습한다. 공통 64창 NLL·val NLL·copy rate를 찍고 가설 H1~H3을 판정한다. `--json 파일`로 그림용 값을 쓴다 |
| `mix_train.py` | §5.3 | 실험 E2. batch 32행 가운데 분야 B 행 $n_B$ = 0·2·8·16을 seed 5~7로 1,500 step씩 학습한다. A val·B val·B train NLL과 epoch 수를 찍고 가설 H1~H3을 판정한다. `--json 파일`로 그림용 값을 쓴다 |
| `tok_mix.py` | §6 | A train에 B train을 0·1·2·6번 더한 글로 BPE 4,096을 따로 학습해 두 분야의 byte/token과 token 수를 잰다 |
| `corpus.py` | 모두 | 데이터 셋과 tokenizer. 원고와 코드는 git 이력에서, TinyStories 파일은 Hugging Face 캐시에서 읽고 크기와 sha256을 대조한다 |
| `model.py` | §4.2·§5.3 | [5.8장](../../part05/05-08-build-transformer/README.md)의 `TinyTransformer`를 그대로 복사한 것 |
| `make_svg.py` | §4.2·§5.3 | 두 실험의 `--json` 값으로 `08-04-repetition.svg`와 `08-04-mixture.svg`를 쓴다(matplotlib 없이) |

저장소 맨 위에서 실행한다. 출력의 (가)는 원고, (가′)는 코드 파일, (마1)은 TinyStories 파일이다.

```bash
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/filters.py
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/minhash.py
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/dedup_code.py
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/tok_mix.py
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/rep_train.py --json /tmp/e1.json
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/mix_train.py --json /tmp/e2.json
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/make_svg.py /tmp/e1.json /tmp/e2.json /tmp
```

**준비물.** 앞의 네 파일은 CPU에서 돌고, 두 실험은 Mac의 GPU(MPS)가 있으면 MPS에서, 없으면 CPU에서 돈다(`--device cpu`로 고를 수 있다). 먼저 `dedup_code.py`를 돌려 git 이력을 읽을 수 있는지 본다. CPU에서 약 6초 걸린다. 실험은 조건 하나만 먼저 돌려 본다. 아래 명령은 MPS에서 약 30~50초 걸린다.

```bash
book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/rep_train.py --ks 1 --seeds 5
```

Apple M5 Pro에서 전체를 두 번 돌린 시간은 1,250초와 1,550초(약 21분과 26분)였다. 같은 기계에서 다른 MPS 학습이 함께 돌던 시간이라 혼자 돌리면 더 짧을 수 있다. E1은 run 하나의 1,024 step이 31~54초, E2는 run 하나의 1,500 step이 중간 평가를 포함해 50~100초였다. 앞의 네 파일은 합쳐 22~38초였다. 프로세스의 최대 메모리(`ru_maxrss`, 1GB = $2^{30}$ byte)는 E1 1.51GB(MPS driver 할당 최대 1.52GB), E2 1.08GB(MPS driver 1.54GB)였다. 모델은 parameter 1,862,400개, batch는 32 × 128 token이다.

**model.py 대조.** 5.8장의 파일과 같은지 다음 명령으로 본다. 두 값이 `2be64dfb85d8729c02573ff50003ac71279e1304c05ba1fcd9de18f158a1c312`로 같아야 한다.

```bash
shasum -a 256 book/code/part05/05-08-build-transformer/model.py book/code/part08/08-04-pretraining-data/model.py
```

**원고와 코드.** `corpus.py`는 저장소의 git 이력에서 커밋 `3e429bd`의 파일을 경로 이름 순으로 읽는다. 원고는 `book/part01`~`part07`의 장 파일 57개이고, 이어 붙인 글이 2,297,403자, 3,447,256 byte, sha256 `82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e`와 다르면 멈춘다. 코드는 `book/code` 아래 `.py` 파일 154개(862,312 byte)이고, 이어 붙인 글의 sha256이 `4e0ee4e2a8d7276a369346ff8aa45b6162e7c5c49c1c33fcd85a33b4c6f96274`와 다르면 멈춘다. 그래서 `git clone`한 저장소 안에서만 돈다. GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. shallow clone이라 커밋이 없으면 `git fetch --unshallow`로 이력을 받는다. 분야 A는 1~6부 52장(train)과 7부 5장(val)이다. 한국어 본문에 영어 용어·코드·수식이 섞인 이 책 자신의 글이라 일반 글을 대표하지 않고, 분야 B(이 책의 코드)는 원고 속 코드 블록과 겹친다.

**TinyStories.** E1은 Hugging Face Hub의 dataset `roneneldan/TinyStories`에서 revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`의 `TinyStoriesV2-GPT4-valid.txt` 하나만 쓴다. 크기 22,502,601 byte, sha256 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`와 다르면 멈춘다. `corpus.py`는 `HF_HUB_OFFLINE=1`을 기본으로 두어 캐시에 있는 파일만 연다. 캐시에 없으면 처음 한 번만 다음처럼 내려받는다.

```bash
HF_HUB_OFFLINE=0 book/code/.venv/bin/python book/code/part08/08-04-pretraining-data/corpus.py
```

그 revision의 데이터 카드에 적힌 license는 `cdla-sharing-1.0`이다. 파일은 이 저장소에 넣지 않고 다시 배포하지 않는다. TinyStories는 GPT-3.5와 GPT-4가 만든 짧은 영어 이야기이고, 이 파일은 GPT-4 생성만으로 만든 버전이다. synthetic data(합성 데이터)를 학습에 쓰는 일은 12.4장에서 다룬다. `corpus.py`는 파일을 `<|endoftext|>`로 나눠 빈 조각을 빼고(27,630편), 파일 순서대로 끝 5%(1,381편)를 val, 나머지(26,249편)를 train으로 둔다.

**가설.** 두 실험의 설정과 가설은 실행 전에 정해 두었고, 문턱은 seed 0·1의 시험 실행에서 정했다. 확인 실행은 seed 5~7만 쓴다. 각 가설은 세 seed에서 모두 성립해야 성립이다.

- E1 H1. 공통 64창 NLL이 $k$ = 1 > 4 > 16 > 64 순이고, $k = 64$가 $k = 1$보다 1.5 nat 이상 낮다.
- E1 H2. val NLL이 $k = 64$에서 $k = 1$보다 0.04 이상 높고, $k = 4$와 $k = 1$의 차이는 0.02 미만이다.
- E1 H3. $k = 64$의 공통 64창 copy rate가 0.08 이상이고, 모든 조건의 val copy rate는 0.06 이하다.
- E2 H1. B val NLL이 $n_B$ = 0 > 2 > 8 > 16 순이고, 8 → 16의 감소가 2 → 8의 감소의 절반 미만이다.
- E2 H2. B val − B train이 $n_B = 2$에서 0.2 이하, $n_B = 16$에서 0.45 이상이다.
- E2 H3. A val NLL이 $n_B = 8$에서 $n_B = 0$보다 낮다.

**재현.** Apple M5 Pro, Python 3.14.6, PyTorch 2.11.0, tokenizers 0.23.3, MPS float32, CPU thread 6개에서 모든 파일을 새 프로세스로 두 번 돌렸다. 두 번의 출력은 시간과 메모리 줄을 빼면 모두 같았다. 다른 기계·라이브러리 버전에서는 NLL과 비율의 마지막 자리가 다를 수 있고, CPU에서 돌리면 MPS와 마지막 자리가 다를 수 있다. 시간은 기계와 그때의 부하에 따라 달라진다. 결과 파일·weight·checkpoint는 저장하지 않는다.
