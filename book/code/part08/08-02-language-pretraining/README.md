# 8.2 언어 pre-training objective: 예제 코드

[8.2장](../../../part08-pretraining/08-02-language-pretraining.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 같은 작은 Transformer를 같은 데이터·같은 step으로 세 objective로 학습해 비교하는 실험이 있다. PyTorch와 tokenizers만 쓰고, 새 데이터를 내려받지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `train_obj.py` | §4 | 실험. (가) next-token prediction(CLM), (나) MLM 15%·80/10/10, (다) leak(양방향 attention + next-token loss)을 seed 5~9로 1,500 step씩 학습하고, 정답 수를 맞춘 MLM 10,000 step(seed 5)을 더한다. 각 조건의 validation NLL, 같은 위치 top-1, (가) seed 5의 greedy 생성 3줄을 찍고 가설 H1~H3을 판정한다. step당 정답 수(C)는 코드에서 단언한다. `--json 파일`로 그림용 값을 쓴다 |
| `objectives.py` | §3·§4 | 세 조건의 (입력, 정답)을 만드는 규칙(`mask_tokens`, `make_pair`), 정답이 −100이 아닌 위치의 평균 loss, validation NLL, 같은 위치 top-1 |
| `model.py` | §4 | [5.8장](../../part05/05-08-build-transformer/README.md)의 `TinyTransformer`를 그대로 복사한 것. `causal` 인자 하나로 causal mask를 걸거나 뺀다 |
| `corpus.py` | §4 | 글 데이터와 tokenizer. 커밋 `3e429bd`의 1~7부 57장 원고를 git 이력에서 읽고 sha256을 대조한 뒤, 95% 지점 앞 문단 경계에서 train·validation으로 나누고 train 부분으로만 byte-level BPE(vocabulary 4,096)를 학습한다 |
| `make_svg.py` | §4 | `train_obj.py --json`의 값으로 `08-02-top1.svg`를 쓴다(matplotlib 없이) |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part08/08-02-language-pretraining/train_obj.py --json /tmp/obj.json
book/code/.venv/bin/python book/code/part08/08-02-language-pretraining/make_svg.py /tmp/obj.json /tmp
```

**준비물.** Mac의 GPU(MPS)가 있으면 MPS에서, 없으면 CPU에서 돈다(`--device cpu`로 고를 수 있다). 전체를 돌리기 전에 (가) 하나를 200 step만 돌려 본다. 이 명령은 MPS에서 약 12초 걸린다.

```bash
book/code/.venv/bin/python book/code/part08/08-02-language-pretraining/train_obj.py --conds clm --seeds 5 --steps 200 --long-steps 0
```

전체는 Apple M5 Pro의 MPS에서 약 20~22분 걸렸다(두 실행에서 1,289.3초와 1,201.8초). 조건 하나의 1,500 step이 41~67초이고, 10,000 step MLM이 327~413초다. 프로세스의 최대 메모리(`ru_maxrss`)는 1.44GB와 1.46GB였고(1GB = $2^{30}$ byte), MPS driver가 잡은 메모리는 두 번 모두 1.32GB였다. 모델은 parameter 1,862,657개, batch는 32 × 128 token이다.

**model.py 대조.** 5.8장의 파일과 같은지 다음 명령으로 본다. 두 값이 `2be64dfb85d8729c02573ff50003ac71279e1304c05ba1fcd9de18f158a1c312`로 같아야 한다.

```bash
shasum -a 256 book/code/part05/05-08-build-transformer/model.py book/code/part08/08-02-language-pretraining/model.py
```

**글 데이터.** `corpus.py`는 저장소의 git 이력에서 커밋 `3e429bd`의 `book/part01`~`part07` 장 파일 57개를 경로 이름 순으로 읽는다. 이어 붙인 글은 2,297,403자, 3,447,256 byte이고 sha256 `82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e`와 다르면 멈춘다. 그래서 `git clone`한 저장소 안에서만 돈다. GitHub의 ZIP 내려받기는 `.git`이 없어 돌지 않는다. shallow clone이라 커밋이 없으면 `git fetch --unshallow`로 이력을 받는다. 다음 명령으로 나눈 결과와 token 수를 볼 수 있다.

```bash
book/code/.venv/bin/python book/code/part08/08-02-language-pretraining/corpus.py
```

train은 2,182,101자로 1,010,122 token(token당 3.239 byte), validation은 115,302자로 57,965 token이고, validation은 7.3장 파일 안에서 시작한다. tokenizer는 tokenizers의 `BpeTrainer`로 학습한 byte-level BPE이고, 숫자를 한 자리씩 나누며 special token을 두지 않는다. [MASK]는 tokenizer 밖에서 id 4,096으로 더해, 모델의 입력 embedding과 출력 class가 세 조건 모두 4,097개다. 한국어 본문에 영어 용어·코드·수식이 섞인 이 책 자신의 기술 문서라 일반 글을 대표하지 않는다. 두 objective를 같은 데이터로 비교하는 재료로만 쓴다.

**재현.** Apple M5 Pro, Python 3.14.6, PyTorch 2.11.0, tokenizers 0.23.3, MPS float32, CPU thread 6개에서 `train_obj.py`를 새 프로세스로 두 번 돌렸다. 시간 줄과 최대 메모리 줄을 빼면 (나) seed 8의 학습 중 validation NLL 두 값(step 500·750)만 넷째 자리에서 0.0001 달랐고, 최종 validation NLL·top-1·생성·판정과 `make_svg.py`가 그린 SVG는 같았다. 그 조건만 `--conds mlm --seeds 8 --long-steps 0 --device cpu`로 두 번 돌리면 두 출력이 같다. 값은 MPS와 조금 달라 validation NLL이 5.8434, 위치별 top-1 차이가 0.005 이하다. MPS는 실행마다 마지막 자리가 흔들릴 수 있고, 다른 기계·라이브러리 버전에서는 NLL과 정확도의 마지막 자리가 다를 수 있다. 가설의 문턱은 seed 0·1의 시험 실행에서 정했고, 확인 실행은 seed 5~9만 쓴다. 시간은 기계와 그때의 부하에 따라 달라진다. 결과 파일·weight·checkpoint는 저장하지 않는다.
