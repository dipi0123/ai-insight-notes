# 8.4 pre-training 데이터: 수집·정제·혼합

> **수준** L4 · **선수** [8.2 언어 pre-training objective: next-token prediction과 masked prediction](08-02-language-pretraining.md) · **이 장의 질문** 사전학습 데이터는 어떻게 모으고 거르나? 중복 제거와 데이터 혼합 비율은 성능에 어떤 영향을 주나?

## 한눈에

- pre-training(사전학습) 데이터는 웹·코드·책·논문 같은 넓은 원천에서 모으고, 본문 뽑기·language identification(언어 식별)·품질 거르기·deduplication(중복 제거)·개인정보와 유해 글 거르기를 거친 뒤, 분야별 비율을 정하는 data mixture(데이터 혼합)로 섞는다. 공개 보고서마다 단계의 순서와 문턱이 다르고, Dolma는 약 200 TB의 원문을 11 TB로 줄였다 [@Soldaini2024].
- 거르기는 문서의 겉모양을 세는 규칙이나 classifier(분류기)·language model(언어 모델)의 점수로 한다. 영어 웹 문서에 맞춘 Gopher 규칙 7개를 이 책 1~7부 57장에 걸자 32장이 stop word(불용어)가 둘 미만이라는 규칙 하나로 걸렸다. 규칙은 그것을 만든 언어와 형식을 좋은 글의 기준으로 삼는다.
- 글자까지 같은 exact 중복은 hash로, 거의 같은 near-duplicate는 이어진 단어 몇 개를 한 묶음으로 본 shingle 집합의 Jaccard similarity(자카드 유사도)로 찾는다. MinHash는 두 집합의 hash 최솟값이 같을 확률이 Jaccard similarity라는 성질로 집합을 hash 함수 수만큼의 숫자로 된 서명으로 줄이고, locality-sensitive hashing(LSH, 지역 민감 해싱)의 band는 Jaccard similarity가 높을수록 비교 후보가 될 확률이 문턱 근처에서 가파르게 커지게 해, 정확히 비교할 쌍을 줄인다. 이 책의 코드 154개 파일에는 내용이 같은 사본 31개가 있었다.
- 출처에서는 중복을 지운 모델이 외운 글을 약 10분의 1 빈도로 냈고, pre-training한 모델을 옮겨 푸는 downstream task의 점수에서는 이득이 데이터와 설정에 따라 달랐다 [@Lee2022; @Penedo2024; @Muennighoff2023]. 반복 몫(학습 데이터 가운데 반복한 글이 차지하는 비율) 12.5%를 고정하고 반복 횟수만 1에서 64로 늘린 작은 Transformer 실험(parameter(파라미터) 186만 개, 1,024 step, seed(시드) 3개)에서 반복한 글의 negative log-likelihood(NLL, 음의 로그 가능도)는 1.88~1.91 nat 내려갔고 학습에서 떼어 둔 held-out 글의 NLL은 0.0745~0.0796 올랐다. 두 분야를 섞는 실험에서는 작은 분야의 비율을 올리자 그 분야의 held-out NLL이 내려갔지만 이득은 점점 줄었고, 그 분야의 train과 val의 NLL 차이가 0.68 nat까지 벌어졌다.
- 혼합 비율은 분야별 평균 loss(손실)의 무게이고, $k$번 반복은 그 글의 무게를 $k$배로 만든다. 데이터 조작은 구조·objective(목적 함수)와 학습하는 weight(가중치)의 범위(모든 weight)를 그대로 두고 gradient(기울기)를 만드는 표본의 distribution(분포)을 바꾼다. weight tying을 하지 않은 모델에서 입력 embedding(임베딩)의 행은 그 token(토큰)이 입력에 나올 때만 gradient를 받고, tokenizer(토크나이저)를 다시 학습하면 같은 글의 token 수부터 달라진다.

## 1. 파이프라인 한눈에

### 1.1 넓게 모으고 대부분을 거른다

[1.3장 §2.2](../part01-big-picture/01-03-model-lifecycle.md#22-데이터-수집-서비스에서-만날-입력을-닮게)의 데이터 수집은 서비스에서 만날 입력을 닮은 데이터를 모으고, 그 가운데 부정확하거나 지저분한 기록을 걸러 내는 data cleaning(데이터 정제)을 했다. language model의 pre-training corpus(말뭉치)는 서비스 하나의 입력이 아니라 넓은 글을 겨냥한다([8.1장 §2](08-01-pretraining-representation.md#2-왜-큰-데이터로-넓게-배우나)). 그래서 웹처럼 큰 원천을 통째로 받아 대부분을 걸러 내고, 남은 글을 분야별로 섞는다.

공개된 corpus 둘로 규모를 본다. Dolma는 Common Crawl의 웹 글, Semantic Scholar의 논문, GitHub의 코드, Project Gutenberg의 공개 저작물 책, Reddit 글, Wikipedia·Wikibooks를 섞은 3조 token corpus다 [@Soldaini2024]. 정제 전 약 200 TB의 원문을 11 TB로 줄였다 [@Soldaini2024]. The Pile은 대형 language model을 학습하려고 만든 825.18 GiB의 영어 글 dataset(데이터셋)이고, 하위 dataset 22개로 이루어진다 [@Gao2020].

원문에서 token까지 가는 단계는 아래 그림과 같다. 웹 글은 HTML에서 본문을 뽑고, 어느 언어의 글인지 가리는 language identification을 거친다. 규칙이나 classifier로 품질이 낮은 글을 거르고, 같거나 거의 같은 글을 지우는 deduplication을 한다. 개인정보와 유해한 글을 거른 뒤 분야별 비율로 섞고 tokenize한다.

```mermaid
flowchart TD
    A["수집: 웹 글(Common Crawl), 코드, 책, 논문"] --> B["HTML에서 본문 뽑기"]
    B --> C["language identification"]
    C --> D["품질 거르기: 규칙, classifier"]
    D --> E["deduplication: exact, near-duplicate"]
    E --> F["개인정보·유해 글 거르기"]
    F --> G["혼합: 분야별 비율"]
    G --> H["tokenize"]
```

그림: 공개된 데이터 보고서에 나오는 단계를 한 줄로 놓았다. 실제 순서와 문턱은 보고서마다 다르다(§1.2의 표).

### 1.2 공개 보고서의 단계

같은 이름의 단계도 보고서마다 도구와 문턱이 다르다. 아래 표는 각 보고서가 밝힌 것만 적었고, 빈칸(—)은 이 장이 그 보고서에서 확인하지 않은 칸이다. 표의 MassiveText는 Rae 등이 Gopher 계열 모델을 학습하려고 웹 페이지·책·뉴스·코드에서 모은 영어 글 dataset이고, Gopher는 그 계열에서 가장 큰 280B parameter language model이다 [@Rae2021].

| 보고서 | 본문 뽑기 | language identification | 품질 거르기 | deduplication |
|---|---|---|---|---|
| CCNet [@Wenzek2020] | Common Crawl이 미리 뽑아 둔 글(WET) | fastText, 176개 언어, 가장 높은 score가 0.5 넘으면 그 언어 | Wikipedia로 학습한 5-gram language model의 perplexity로 세 등분 | 한 snapshot(수집 회차) 안의 문단 hash. language identification보다 먼저 |
| The Pile의 Pile-CC [@Gao2020] | Web Archive(WARC) 파일에 jusText | pycld2로 영어만 | OpenWebText2를 기준으로 학습한 classifier | Pile-CC와 OpenWebText2 안에서만 MinHash |
| C4 [@Dodge2021] | — | langdetect가 영어일 확률 0.99 이상 | 줄·문서 규칙과 「나쁜 단어」 목록 | — |
| MassiveText(Gopher) [@Rae2021] | HTML의 tree 구조로 | 영어가 아닌 문서를 먼저 거른다(방법은 밝히지 않는다) | 규칙(§2.1) | exact 중복 전부, MinHash 13-gram Jaccard similarity 0.8 초과 |
| FineWeb [@Penedo2024] | WARC 파일에 trafilatura | fastText, 영어 score 0.65 이상 | URL blocklist, MassiveText 규칙, C4 규칙 일부, 자체 규칙 | snapshot마다 MinHash |
| Dolma [@Soldaini2024] | CCNet의 출력을 받는다 | CCNet의 fastText, 영어 score 0.5 이상 | Gopher 규칙 전부와 C4 규칙 하나 | URL·문서·문단의 exact 중복, Bloom filter |

**본문 뽑기.** FineWeb 저자들은 WET 파일에 boilerplate(상투 문구)와 메뉴 글이 너무 많이 남는 것을 확인했고, WARC 파일에 trafilatura를 걸어 뽑은 글이 더 좋은 모델을 낸다고 보고한다 [@Penedo2024]. boilerplate는 본문이 아닌 글로, CCNet이 드는 예는 navigation menu·cookie 경고·연락처다 [@Wenzek2020].

**language identification.** CCNet은 Wikipedia·Tatoeba·SETimes로 학습하고 문자 n-gram을 feature(특징)로 쓰는 fastText 모델로 176개 언어를 가린다 [@Wenzek2020]. 가장 가능성이 높은 언어의 score가 0.5보다 높으면 그 언어로 정하고, 아니면 그 페이지를 버린다 [@Wenzek2020]. 이 모델은 CPU core 하나에서 초당 약 1,000 문서를 처리한다 [@Wenzek2020]. Dolma의 웹 파이프라인에서는 영어 score 0.5 이상만 남기는 이 단계가 byte 기준 데이터의 61.7%를 지웠다 [@Soldaini2024]. 순서도 결과를 바꾼다. 다른 언어의 페이지에도 영어 boilerplate가 많아서, CCNet은 language identification 전에 중복을 지운다 [@Wenzek2020]. 중복을 먼저 지우면 이 잡음이 빠져 language identification이 나아진다 [@Wenzek2020]. 중복을 지우기 전에는 low-resource language(저자원 언어) 문서 가운데 많은 수가 잘못 가려지거나(대개 영어로) 언어를 정하지 못해 버려졌다 [@Wenzek2020]. 그래서 이 순서가 low-resource language의 문서를 더 많이 살린다고 보고한다 [@Wenzek2020].

**개인정보와 유해한 글.** FineWeb은 공개한 버전에서 email과 공개 IP 주소를 익명화했다 [@Penedo2024]. Dolma는 정규식으로 email·IP 주소·전화번호를 찾아, 문서 하나에 다섯 개 이하면 special token(특수 토큰)으로 바꾸고(문서의 0.02%) 그보다 많으면 문서를 지운다(0.001%) [@Soldaini2024]. Dolma의 ablation(제거 실험)에서 지우기와 바꾸기는 모델 성능에 차이를 내지 않았다 [@Soldaini2024]. 저자들은 영향을 받은 데이터가 아주 적으니 예상된 결과라고 본다 [@Soldaini2024]. Dolma는 Jigsaw Toxic Comments로 「hate」와 「NSFW」를 가리는 fastText classifier 둘을 학습해 문장마다 걸고, 문턱을 넘는 문장을 지운다 [@Soldaini2024]. Gopher가 노골적인 내용을 거르는 방식과 그 까닭은 §2.3에서 본다.

**얼마나 남나.** Dolma의 웹 데이터에서 CCNet 단계는 Common Crawl 내용의 84.2%(175.1 TB → 27.7 TB)를 걸렀다 [@Soldaini2024]. FineWeb은 snapshot마다 따로 중복을 지워 20조 token을 얻었고 [@Penedo2024], 최종 FineWeb은 Common Crawl snapshot 96개에서 만든 15조 token dataset이다 [@Penedo2024]. 두 수는 FineWeb 파이프라인의 다른 단계에서 잰 것이다.

[8.1장](08-01-pretraining-representation.md)에서 representation(표현)을 잰 SmolLM2-135M은 2조 token으로 학습했고, 일관되게 고품질인 데이터로 한 단계만 학습했다 [@Allal2025]. 그 데이터를 어떻게 걸렀는지는 §2.2에서, 더 큰 SmolLM2-1.7B의 단계별 혼합은 §5.2에서 본다.

> **핵심** pre-training 데이터는 넓은 원천에서 모아 본문 뽑기·language identification·품질 거르기·deduplication·개인정보와 유해 글 거르기·혼합을 거친다. 단계의 순서와 문턱은 보고서마다 다르고, 원문의 큰 몫이 이 과정에서 빠진다.

## 2. 거르기

### 2.1 규칙으로 거르기

가장 싼 거르기는 문서의 겉모양을 세는 heuristic 규칙이다. Gopher의 품질 규칙은 다음 문서를 지운다. 단어 수가 50~100,000이 아니거나, 평균 단어 길이가 3~10자 밖이거나, hash 기호(#)나 말줄임표의 symbol-to-word ratio가 0.1보다 크거나, 줄의 90% 넘게 bullet로 시작하거나, 줄의 30% 넘게 말줄임표로 끝나는 문서다 [@Rae2021]. 또 단어의 80%가 알파벳 문자를 하나 이상 가져야 하고, stop word 규칙으로 the, be, to, of, and, that, have, with 가운데 둘 이상이 없는 문서를 지운다 [@Rae2021]. MassiveText는 이 규칙을 웹 부분인 MassiveWeb에만 건다 [@Rae2021].

같은 글이 반복되는 문서도 규칙으로 거른다. Gopher의 repetition removal은 줄과 문단마다 중복 비율과 중복에 든 문자 비율을 잰다 [@Rae2021]. $n = 2$~4에서는 가장 자주 나오는 n-gram에 든 문자 비율을, $n = 5$~10에서는 모든 중복 n-gram에 든 문자 비율을 잰다 [@Rae2021]. 문턱은 중복 줄 비율 0.30, 중복 문단 비율 0.30, 중복 줄 문자 비율 0.20, 중복 문단 문자 비율 0.20이고, top 2·3·4-gram 문자 비율은 0.20·0.18·0.16, 중복 5~10-gram 문자 비율은 0.15에서 0.10까지 0.01씩 내려간다 [@Rae2021].

C4는 Common Crawl 2019년 4월 snapshot에 다른 규칙을 걸었다. 문장 끝 구두점으로 끝나지 않거나 세 단어 미만인 줄을 지우고, 다섯 문장 미만이거나 Lorem ipsum이 있거나 「나쁜 단어」 목록의 단어가 있는 문서를 버린다 [@Dodge2021]. 규칙 하나의 득실도 크다. HellaSwag으로 잰 FineWeb의 ablation에서 C4의 문장 끝 구두점 규칙은 혼자서 가장 큰 향상을 주었지만 token의 약 30%를 지웠다 [@Penedo2024]. 그래서 FineWeb은 이 규칙만 빼고, 함께 시험한 나머지 C4 규칙(javascript나 이용 약관이 든 줄, 너무 짧은 문서, Lorem ipsum, 중괄호 등)을 걸었다 [@Penedo2024].

규칙 넷을 짧은 글 넷에 건다. 단어 수 규칙(50~100,000)은 예가 짧아 뺐다.

```python
STOP = {"the", "be", "to", "of", "and", "that", "have", "with"}

def gopher_flags(text):
    w = text.split()
    n = len(w)
    rules = {"평균 단어 길이": not 3 <= sum(map(len, w)) / n <= 10,
             "#·말줄임표 비율": (text.count("#") + text.count("...") + text.count("…")) / n > 0.1,
             "알파벳 단어 < 80%": sum(any(c.isalpha() for c in x) for x in w) / n < 0.8,
             "stop word < 2": len(STOP & {x.lower().strip(".,") for x in w}) < 2}
    return [k for k, v in rules.items() if v] or ["통과"]

docs = {"영어 문장": "The model reads the text and predicts the next token with a softmax over the vocabulary.",
        "한국어 문장": "모델은 글을 읽고 vocabulary 위의 softmax로 다음 token을 예측한다.",
        "메뉴": "# Home # News # Sports # Weather # Contact # Login",
        "숫자 표": "2024 12 31 | 0.95 0.87 | 1,024 2,048 | 3.14 2.72"}
for name, t in docs.items():
    print(f"{name}: {', '.join(gopher_flags(t))}")
```

```text
영어 문장: 통과
한국어 문장: stop word < 2
메뉴: #·말줄임표 비율, 알파벳 단어 < 80%, stop word < 2
숫자 표: 알파벳 단어 < 80%, stop word < 2
```

이 장의 코드 블록은 모두 CPU에서 새 프로세스로 두 번 돌려 출력이 같았다. 단어는 공백으로 나눈 조각이고, 알파벳 문자는 Python의 `str.isalpha`로 보아 한글도 알파벳 문자로 센다. 메뉴는 `#`이 단어의 절반이라 기호 비율과 알파벳 단어 비율에 걸렸고, 숫자 표는 알파벳 문자가 있는 단어가 없었다. 한국어 문장은 뜻이 멀쩡한데 영어 stop word가 없어서 걸렸다.

같은 일곱 규칙을 이 책 1~7부 원고에 걸었다([`filters.py`](../code/part08/08-04-pretraining-data/README.md)). 기호 규칙만은 원 규칙처럼 #과 말줄임표를 따로 재지 않고, 본문 블록처럼 둘의 수를 더한 비율에 0.1을 걸었다. 원 규칙대로 문서(장 57개)에 걸고, 무엇이 걸리는지 보려고 빈 줄로 나눈 40자 이상 문단 6,670개에도 걸었다. 원고를 나쁜 글로 판정하려는 것이 아니라, 영어 웹 문서에 맞춘 규칙이 다른 언어와 형식의 글에서 무엇을 거르는지 보는 재료다.

| 규칙 | 장 57개 중 걸림 | 문단 6,670개 중 걸림 |
|---|---|---|
| 단어 수 50~100,000 밖 | 0 | 3,689 |
| 평균 단어 길이 3~10 밖 | 0 | 507 |
| #·말줄임표 ÷ 단어 > 0.1 | 0 | 118 |
| bullet로 시작하는 줄 > 90% | 0 | 534 |
| 말줄임표로 끝나는 줄 > 30% | 0 | 1 |
| 알파벳 문자가 있는 단어 < 80% | 0 | 1,682 |
| stop word 둘 미만 | 32 | 6,621 |
| 하나라도 걸림 | 32 | 6,651 |

장 단위에서 걸린 32장은 모두 stop word 규칙 하나에만 걸렸다. 통과한 25장에서 찾은 stop word는 of와 with가 각 18장으로 가장 많았다. 코드 블록과 inline code를 지우고 다시 세면 통과는 15장으로 준다. 나머지 10장은 Python 코드의 `with`·`and` 같은 영어 덕에 통과한 셈이다. 문단 단위에서는 거의 모든 문단이 stop word 규칙에 걸렸고, 문단은 짧아서 절반 넘게 단어 수 규칙에도 걸렸다. 출력의 예를 보면, 표 문단은 칸을 가르는 `|`가 알파벳 문자가 없는 단어로 세어져 알파벳 단어 규칙에 걸렸고, 목록 문단은 bullet 규칙에, 절 제목(`###`)은 #·말줄임표 규칙에 걸렸다.

### 2.2 모델로 거르기

규칙 대신 모델의 점수로 거를 수도 있다. CCNet은 목표 분야(Wikipedia)로 학습한 5-gram Kneser-Ney language model의 perplexity를 품질 점수로 써서, 언어마다 문서를 perplexity 순으로 head·middle·tail 세 등분으로 나눈다 [@Wenzek2020]. 5-gram language model은 앞 token 4개로 다음 token의 확률을 정하는 n-gram 모델이다 [@Goodfellow2016]. Kneser-Ney는 그런 모델에서 학습 글에 드물게 나온 문맥이면 더 짧은 n-gram의 빈도를 찾아 쓰는 back-off 방법의 하나다 [@Goodfellow2016; @Bengio2003]. perplexity는 [7.4장 §2.1](../part07-language-models/07-04-language-model-evaluation.md#21-정의-cross-entropy의-exp)에서 본 평균 NLL의 exp이고, Wikipedia와 닮은 글일수록 낮다. Pile-CC의 거르기는 고품질로 본 OpenWebText2(Reddit 글의 추천 수로 그 글이 가리키는 link의 품질을 가늠해 모은 웹 글)와 Common Crawl의 글을 가리도록 학습한 fastText classifier를 쓴다 [@Gao2020].

FineWeb-Edu는 더 큰 모델에게 점수를 매기게 했다. Llama-3-70B-Instruct로 FineWeb의 웹 페이지 460,000개에 교육적 품질 점수 0~5를 매기고, 그 가운데 410,000개로 embedding 모델 Snowflake-arctic-embed-m의 출력 위에 점수를 예측하는 linear regression(선형 회귀)을 학습한다 [@Penedo2024]. 예측한 점수를 0~5의 정수로 반올림하고 고정 문턱을 걸어 교육적인 문서인지 가르므로, 이 linear regression이 classifier로 쓰인다 [@Penedo2024]. 점수 3 이상을 남기는 문턱을 골랐고, 이 문턱에서 classifier의 validation F1은 82%다 [@Penedo2024]. 15조 token 전체에 이 classifier를 거는 데 H100 graphics processing unit(GPU, 그래픽 처리 장치) 6,000시간이 들었다 [@Penedo2024]. 그렇게 거른 FineWeb-Edu는 1.3조 token이고 [@Penedo2024], 이것으로 pre-training한 모델은 MMLU·ARC 같은 지식·reasoning benchmark(벤치마크)에서 크게 더 좋은 성능을 보인다 [@Penedo2024]. SmolLM2-135M·360M의 실험에서는 fastText classifier로 거른 웹 글 dataset DCLM을 FineWeb-Edu classifier로 다시 걸러 점수 0인 표본을 지우고 점수 1·2인 표본을 줄인 혼합이 가장 좋았다 [@Allal2025].

모델로 거르는 것을 일부러 피한 보고서도 있다. Gopher는 「gold」 글로 학습한 classifier로 품질을 거르지 않았는데, 그런 거르기가 특정 인구 집단 쪽으로 치우치거나 특정 방언을 지울 수 있기 때문이라고 밝힌다 [@Rae2021]. Dolma는 model 기반 품질 거르기에 반대하는 이 논거를 따라 Gopher 규칙 전부와, C4 규칙 가운데 구두점으로 끝나지 않는 문단을 지우는 것 하나(C4 NoPunc)를 묶어 품질을 거른다 [@Soldaini2024]. Dolma 웹 데이터에서 Gopher 규칙은 UTF-8 문자의 15.23%를, C4 NoPunc은 22.73%를 지울 것으로 표시했다 [@Soldaini2024].

### 2.3 거르기가 빼는 것

거르기는 「나쁜 글」만 빼지 않는다. §2.1에서 영어 stop word 규칙은 한국어 문단을 거의 모두 걸렀다. 출처도 같은 종류의 치우침을 보고한다. jusText는 상수가 영어에 맞춰져 있어 다른 언어에서 품질이 떨어지고, 단어를 띄어 쓰지 않는 중국어·일본어는 다루지 못한다 [@Gao2020]. C4의 blocklist 거르기는 소수 집단의 개인이 쓰거나 그들에 관한 글을 불균형하게 지운다 [@Dodge2021]. 문서마다 가장 가능성이 높은 방언으로 나눠 보면, C4의 blocklist 거르기는 African American English와 Hispanic-aligned English 문서를 42%·32% 지워, White-aligned English와 그 밖의 영어(6.2%·7.2%)보다 훨씬 높은 비율로 지웠다 [@Dodge2021]. Gopher는 이 보고를 근거로 수작업 단어 목록 대신 Google SafeSearch로 노골적인 내용을 거른다 [@Rae2021].

평가 문항을 학습 데이터에서 빼는 것도 정제 단계에서 한다. 평가 글이 학습 데이터에 이미 들어 있는 contamination(오염)은 [7.4장 §3.4](../part07-language-models/07-04-language-model-evaluation.md#34-평가-글과-contamination)에서 보았다. MassiveText의 test set(테스트 세트) 거르기는 학습 문서와 test 문서(Wikitext103, C4, Curation Corpus, LAMBADA)의 13-gram Jaccard similarity가 0.8을 넘으면 학습 문서를 지운다 [@Rae2021]. Dolma는 중복 찾기에 쓰는 Bloom filter에 test 예제를 먼저 넣어 두면, pre-training 데이터를 섞을 때 거기 걸리는 것을 표시해 test set contamination 거르기에도 쓸 수 있다고 밝힌다 [@Soldaini2024]. Dolma는 perplexity 평가 세트 Paloma의 문서에 나오는 문단 가운데, Unicode 규칙으로 자른 단위가 13개보다 많은 문단을 contamination으로 표시한다 [@Soldaini2024]. OLMo-1B를 학습할 때는 그런 문단이 하나라도 든 문서를 지웠다 [@Soldaini2024]. 공개한 Dolma 1.6 자체에서는 contamination을 거르지 않았다 [@Soldaini2024]. C4에는 다른 natural language processing(NLP, 자연어 처리) benchmark dataset의 평가 예제가 들어 있다 [@Dodge2021]. 겹침을 재고 그 영향을 판단하는 법은 12.1장에서 본다.

> **주의** 거르기 규칙은 그 규칙을 만든 언어와 형식을 「좋은 글」의 기준으로 삼는다. 한국어 글에 영어 웹 규칙을 그대로 걸면 멀쩡한 글이 대부분 빠진다. 규칙을 쓰기 전에 그 규칙이 내 데이터에서 무엇을 거르는지 세어 본다.

## 3. 중복 찾기: exact와 near-duplicate

### 3.1 exact 중복: hash로 찾는다

글자까지 같은 사본은 hash로 찾는다. 글마다 hash 값을 구해 같은 값이 둘 이상이면 하나만 남긴다. CCNet은 문단을 소문자로 바꾸고 숫자를 0으로 바꾸고 Unicode 구두점과 악센트를 지워 normalization(정규화)한 뒤, SHA-1의 앞 64 bit를 hash 값으로 써서 exact 중복 문단을 찾는다 [@Wenzek2020]. normalization을 먼저 하므로 대소문자나 숫자만 다른 문단도 같은 hash 값을 얻는다. 한 snapshot의 웹 페이지들 사이에서 중복된 문단을 지우는 것이 CCNet 파이프라인의 첫 단계이고, 중복 문단이 글의 70%를 차지한다 [@Wenzek2020]. 이 단계는 웹 사본뿐 아니라 boilerplate도 많이 지운다 [@Wenzek2020]. Dolma의 deduplication은 세 단계다. exact URL deduplication이 문서의 53.2%를, 그 뒤 exact 문서 deduplication이 문서의 14.9%를, exact 문단 deduplication이 문단의 18.7%를 지운다 [@Soldaini2024]. 세 단계 모두 Bloom filter로 한다 [@Soldaini2024].

문서보다 작은 단위로 찾을 수도 있다. Lee 등의 ExactSubstr는 suffix array로 byte pair encoding(BPE, 바이트 쌍 인코딩) token 50개 이상 같은 부분 문자열을 찾는다 [@Lee2022]. 예제를 통째로 지우지 않으면서 C4 token의 7.18%를 지웠다 [@Lee2022].

### 3.2 near-duplicate: shingle과 Jaccard similarity

[3.4장 §6.2](../part03-ml-basics/03-04-data-splits.md#62-거의-같은-이미지)에서 파일 hash로는 찾지 못하는 거의 같은 이미지를 보았다. 글도 같다. 같은 기사가 머리말만 다르게 여러 사이트에 실리면 hash가 모두 다르다. 그런 near-duplicate를 찾으려면 두 글이 얼마나 겹치는지를 숫자로 재야 한다.

글을 겹치는 조각의 집합으로 바꾼다. 이어진 단어 $n$개를 한 조각으로 보고, 시작 위치를 하나씩 옮기며 모든 조각을 모은다. 이 조각을 shingle이라 한다. 두 글의 shingle 집합 $A$, $B$가 얼마나 겹치는지는 Jaccard similarity로 잰다.

$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

$|A \cap B|$는 두 집합에 함께 있는 shingle 수, $|A \cup B|$는 어느 한쪽에라도 있는 shingle 수다. 같은 글이면 1, 겹치는 shingle이 없으면 0이다. Lee 등은 이 값을 Jaccard index라 부르고, 두 문서를 각각의 n-gram 집합으로 나타내 이 값을 hash 함수로 근사한다 [@Lee2022]. 아래 코드는 단어와 기호를 단위로 삼은 5-gram shingle로 잰다.

```python
import re

def shingles(text, n=5):                    # 단어·기호 n개를 이은 조각의 집합
    w = re.findall(r"\w+|[^\w\s]", text)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}

a = "the cat sat on the mat and looked at the dog that sat by the door"
b = a.replace("dog", "bird")                # 단어 16개 가운데 하나를 바꾼다
c = b.replace("mat", "rug")                 # 하나를 더 바꾼다
A, B, C = shingles(a), shingles(b), shingles(c)
for name, X in (("b", B), ("c", C)):
    print(f"a와 {name}: |A| {len(A)}, |{name.upper()}| {len(X)}, 교집합 {len(A & X)}, "
          f"합집합 {len(A | X)}, Jaccard {len(A & X) / len(A | X):.3f}")
```

```text
a와 b: |A| 12, |B| 12, 교집합 7, 합집합 17, Jaccard 0.412
a와 c: |A| 12, |C| 12, 교집합 2, 합집합 22, Jaccard 0.091
```

단어 16개에서 5-gram은 $16 - 5 + 1 = 12$개다. 단어 하나를 바꾸면 그 단어를 품은 shingle 다섯 개가 바뀌어, 교집합은 7개, 합집합은 $12 + 5 = 17$개가 된다. 둘째 단어까지 바꾸면 교집합은 2개만 남는다. 짧은 글에서는 단어 몇 개만 달라도 Jaccard similarity가 크게 떨어지고, $n$이 클수록 더 떨어진다. 보고서마다 $n$과 문턱이 다르다. MassiveText는 13-gram Jaccard similarity가 0.8을 넘는 두 문서 가운데 하나를 무작위로 지우고, n-gram을 만들 때 공백을 normalization하고 구두점을 무시한다 [@Rae2021]. FineWeb [@Penedo2024]과 Lee 등의 NearDup [@Lee2022]은 5-gram을 쓴다.

### 3.3 MinHash: 최솟값이 같을 확률

문서마다 shingle 집합을 들고 다니며 모든 쌍의 교집합을 세는 것은 비싸다. MinHash는 집합 하나를 숫자 $k$개로 줄인다. hash 함수 $h$ 하나가 shingle마다 정수를 준다고 하자. 집합 $A$의 값은 그 가운데 가장 작은 hash 값 $\min_{x \in A} h(x)$다.

왜 이 값이 Jaccard similarity를 재나. $h$가 shingle의 순서를 무작위로 섞는다고 보면, $A \cup B$에서 $h$ 값이 가장 작은 원소는 $A \cup B$의 어느 원소든 같은 확률로 될 수 있다. 그 원소가 $A \cap B$에 있으면 두 집합의 최솟값이 같고, 한쪽에만 있으면 다르다. 그래서 두 최솟값이 같을 확률은 다음과 같다.

$$P\left(\min_{x \in A} h(x) = \min_{x \in B} h(x)\right) = \frac{|A \cap B|}{|A \cup B|} = J(A, B)$$

FineWeb 부록도 n-gram similarity가 $s$인 두 문서가 hash 함수 하나에서 같은 값을 가질 확률을 $s$로 둔다 [@Penedo2024]. Lee 등의 NearDup은 문서를 공백으로 나눈 5-gram을 hash하고, hash 함수 $k$개마다 최솟값을 남긴다 [@Lee2022]. 이 $k$개 값을 MinHash 서명이라 한다. 두 서명에서 값이 같은 자리의 비율이 Jaccard similarity의 추정이다. 자리 하나가 같으면 1, 다르면 0인 값은 1이 나올 확률이 $J$인 Bernoulli distribution(베르누이 분포)을 따르고, variance(분산)가 $J(1-J)$다([2.3장 §4.2](../part02-math-and-tools/02-03-probability-statistics.md#42-variance와-standard-deviation-얼마나-퍼지나)). 자리끼리 independence(독립)를 가정하면, 같은 자리의 수는 binomial distribution(이항 분포)을 따르고 variance가 $kJ(1-J)$다([2.3장 §4.3](../part02-math-and-tools/02-03-probability-statistics.md#43-variance의-두-규칙)의 규칙 2). 같은 자리의 비율은 그 수를 $k$로 나눈 값이라 variance가 $J(1-J)/k$이고(규칙 1), 추정의 standard deviation(표준편차)은 $\sqrt{J(1-J)/k}$다.

아래 코드는 다음 hash 함수를 $k$개 만든다.

$$h_i(x) = (a_i x + c_i) \bmod M$$

$M = 2^{31} - 1$은 소수이고, $x$는 shingle 문자열의 hash를 $M$으로 나눈 나머지다. $a_i$와 $c_i$는 함수마다 무작위로 뽑은 정수다. $a_i$와 $x$가 모두 $2^{31}$보다 작아 곱이 $2^{62}$보다 작으므로, $c_i$를 더해도 64 bit 정수에 들어간다. 단어 400개짜리 합성 문서와 단어의 약 5%를 바꾼 사본으로 잰다.

```python
import hashlib

import numpy as np

M = (1 << 31) - 1                                          # hash 값은 0 ~ M − 1

def signature(sh, a, c):                                   # hash 함수 (a·x + c) mod M마다 집합의 최솟값
    x = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little") % M for s in sh])
    return ((a[:, None] * x[None, :] + c[:, None]) % M).min(axis=1)

rng = np.random.default_rng(5)
words = [f"w{i}" for i in rng.integers(0, 1000, 400)]                        # 단어 400개짜리 합성 문서
near = [f"x{i}" if rng.random() < 0.05 else w for i, w in enumerate(words)]  # 약 5%를 다른 단어로
A, B = ({" ".join(ws[i:i + 5]) for i in range(len(ws) - 4)} for ws in (words, near))   # word 5-gram
a, c = rng.integers(1, M, 1024), rng.integers(0, M, 1024)
sa, sb, J = signature(A, a, c), signature(B, a, c), len(A & B) / len(A | B)
print(f"바꾼 단어 {sum(x != w for x, w in zip(near, words))}개 / {len(words)}개")
for k in (16, 128, 1024):
    print(f"k {k:>4}: 추정 {np.mean(sa[:k] == sb[:k]):.3f}, 정확한 J {J:.3f}, 이론 standard deviation {np.sqrt(J * (1 - J) / k):.3f}")
```

```text
바꾼 단어 23개 / 400개
k   16: 추정 0.562, 정확한 J 0.575, 이론 standard deviation 0.124
k  128: 추정 0.586, 정확한 J 0.575, 이론 standard deviation 0.044
k 1024: 추정 0.584, 정확한 J 0.575, 이론 standard deviation 0.015
```

실제로 바뀐 단어는 400개 가운데 23개(5.8%)였고, 정확한 Jaccard similarity는 0.575다. 바꾼 단어 하나가 shingle 다섯 개를 바꾸기 때문이다(§3.2). 추정과 정확한 값의 차이는 세 $k$ 모두 이론 standard deviation 안이다. 이 셈은 hash 함수 $h_i$가 shingle의 순서를 무작위로 섞는 것처럼 행동한다고 본 어림이다. 실제 글로도 잰다. [`minhash.py`](../code/part08/08-04-pretraining-data/README.md)는 1~6부 원고에서 단어 60개 이상인 문단 2,088개 가운데 200개를 seed 5로 고르고, 단어를 무작위로 바꾼 사본을 만들어 MinHash 128개로 잰다.

| 바꾼 단어 비율 | 정확한 Jaccard 평균(최소~최대) | 추정 오차 평균 | 추정 오차 최대 | 이론 standard deviation 평균 |
|---|---|---|---|---|
| 2% | 0.882 (0.722~0.971) | 0.023 | 0.093 | 0.028 |
| 5% | 0.722 (0.481~0.926) | 0.034 | 0.122 | 0.039 |
| 10% | 0.548 (0.302~0.758) | 0.031 | 0.116 | 0.043 |
| 20% | 0.329 (0.137~0.554) | 0.032 | 0.161 | 0.041 |

추정 오차는 추정과 정확한 Jaccard similarity의 차이의 절댓값이다. 오차 평균은 이론 standard deviation보다 작았고, 최대는 이론 standard deviation 평균의 약 2.7~3.9배였다. 바꾼 것은 공백으로 나눈 단어의 5%이지만, shingle은 단어와 기호를 따로 센 단위로 만든다(§3.2). 한 단어가 단위 여러 개로 나뉘면 그 단위들은 서로 이웃해 같은 shingle에 함께 들므로, 바뀐 단어에 든 단위 하나당 사라지는 shingle이 다섯 개보다 적어진다. `minhash.py`로 200문단을 모아 세면, 5% 사본에서 바뀐 단어에 든 단위는 전체 단위의 5.3%로 바꾼 단어의 비율과 비슷했고, 그 단위 하나당 원문에서 사라진 shingle은 2.62개였다. 합성 문서는 단어 하나가 그대로 단위 하나이고, 단어의 5%가 아니라 5.8%를 바꿨다. 두 까닭으로 Jaccard similarity가 평균 0.722로 합성 문서(0.575)보다 높았다. 문단 길이와 바뀐 자리가 문단마다 달라 같은 비율에서도 Jaccard similarity가 넓게 퍼졌다.

### 3.4 LSH: 비교할 쌍을 줄인다

서명이 짧아도 문서 $N$개의 모든 쌍을 비교하면 $N(N-1)/2$번이다. 이 책 코드 123개 파일(§3.5)만 해도 7,503쌍이고, 문서가 수십억 개인 웹에서는 할 수 없다. LSH의 band 방법은 서명을 band $b$개로 나누고 band마다 row $r$개를 둔다($b \cdot r = k$). 어느 band에서든 $r$개 값이 모두 같은 쌍만 후보로 남기고, 후보만 정확히 비교한다. band 하나의 $r$개 값으로 bucket을 만들면, 같은 bucket에 든 문서끼리만 보면 된다.

Jaccard similarity가 $s$인 쌍에서 band 하나의 $r$개가 모두 같을 확률은 $s^r$이고, $b$개 band가 모두 같지 않을 확률은 $(1-s^r)^b$다. 그래서 후보가 될 확률은 다음과 같다 [@Penedo2024].

$$P(\text{후보}) = 1 - (1 - s^r)^b$$

FineWeb 부록은 band 하나에 hash 8개, band 14개로 이 셈을 한다 [@Penedo2024]. Lee 등은 같은 확률을 $1-(1-s^b)^r$로 쓰는데, 그들의 $b$는 band 하나의 hash 수이고 $r$은 band 수다(Lee 등과 FineWeb은 band를 bucket이라 부른다) [@Lee2022; @Penedo2024]. 이 장의 $b$·$r$과 자리가 바뀐다. 네 설정에서 셈한다.

```python
def p_candidate(s, b, r):                   # band b개 × row r개, Jaccard s인 쌍이 후보가 될 확률
    return 1 - (1 - s ** r) ** b


S = (0.3, 0.5, 0.7, 0.75, 0.8, 0.85, 0.9)
print("b × r   s^r = 1/b인 s |", " ".join(f"{s:>5}" for s in S))
for b, r in ((32, 4), (16, 8), (8, 16), (14, 8)):
    row = " ".join(f"{p_candidate(s, b, r):.3f}" for s in S)
    print(f"{b:>2} × {r:<2}  {(1 / b) ** (1 / r):.3f}       | {row}")
print(f"s^r = 1/b에서의 확률(b = 16): {p_candidate((1 / 16) ** (1 / 8), 16, 8):.3f}")
```

```text
b × r   s^r = 1/b인 s |   0.3   0.5   0.7  0.75   0.8  0.85   0.9
32 × 4   0.420       | 0.229 0.873 1.000 1.000 1.000 1.000 1.000
16 × 8   0.707       | 0.001 0.061 0.613 0.815 0.947 0.994 1.000
 8 × 16  0.878       | 0.000 0.000 0.026 0.077 0.204 0.461 0.806
14 × 8   0.719       | 0.001 0.053 0.565 0.772 0.924 0.988 1.000
s^r = 1/b에서의 확률(b = 16): 0.644
```

확률은 $s$에 따라 S자로 오른다. $s^r = 1/b$인 $s$에서 band 하나가 모두 같을 확률이 $1/b$이라, 후보가 될 확률은 $1 - (1 - 1/b)^b$로 0.6 안팎이 된다. 그보다 $s$가 크면 빠르게 1로, 작으면 빠르게 0으로 간다. 같은 hash 128개라도 row를 늘리면(8 × 16) 문턱이 오르고, band를 늘리면(32 × 4) 내려간다. 14 × 8 줄은 FineWeb의 설정이다. FineWeb은 문서의 word 5-gram에 hash 함수 112개로 MinHash를 계산하고, 8개씩 14 band로 나눠 75% 이상 비슷한 문서를 겨냥한다 [@Penedo2024]. 그 설정에서 similarity 0.7·0.75·0.8·0.85인 두 문서가 중복으로 잡힐 확률은 56%·77%·92%·98.8%다 [@Penedo2024]. 위 셈의 0.565·0.772·0.924·0.988과 같다.

설정에 따라 문턱 근처를 얼마나 가파르게 가르는지와 비용이 바뀐다. 공개된 웹 규모 글 dataset RefinedWeb은 hash 9,000개를 20개씩 450 band로 나눠 문턱 근처를 더 가파르게 가르지만, hash를 모두 계산·저장·비교해야 해 계산과 저장이 훨씬 더 든다 [@Penedo2024]. Lee 등의 NearDup도 크기 9,000의 서명을 쓰고 [@Lee2022], 후보 쌍의 실제 Jaccard similarity가 0.8을 넘으면 edit similarity를 계산해 0.8보다 높은 쌍을 중복으로 본다 [@Lee2022]. The Pile은 Datasketch 라이브러리의 MinHashLSH로 MinHash마다 hash 함수 10개, 근사 Jaccard similarity 0.5를 썼고, 중복 비율은 OpenWebText2 28%, Common Crawl 26%였다 [@Gao2020]. 메모리 제약으로 Pile 전체 deduplication은 하지 않았다 [@Gao2020]. 찾은 쌍은 이어서 묶음으로 만든다. FineWeb은 A·C와 B·C가 중복이면 A·B도 같은 묶음으로 잇고, 묶음마다 무작위로 문서 하나만 남긴다 [@Penedo2024].

같은 셈을 실제 쌍으로 확인한다. §3.3의 문단 200개와 그 사본에서, 사본 쌍이 후보가 된 비율과 위 식의 평균을 band 설정마다 비교했다.

| 바꾼 단어 비율 | 32 × 4 실측(식) | 16 × 8 실측(식) | 8 × 16 실측(식) |
|---|---|---|---|
| 2% | 1.000 (1.000) | 0.970 (0.991) | 0.670 (0.672) |
| 5% | 1.000 (0.997) | 0.670 (0.682) | 0.110 (0.087) |
| 10% | 0.875 (0.902) | 0.170 (0.177) | 0.000 (0.004) |
| 20% | 0.350 (0.348) | 0.005 (0.011) | 0.000 (0.000) |

식의 값은 쌍마다의 정확한 Jaccard similarity를 넣어 낸 확률의 평균이다. 실측은 식과 가까웠다. 서로 다른 문단 19,900쌍의 정확한 Jaccard similarity는 최대 0.323이었고, 세 설정 모두에서 후보가 된 쌍이 하나도 없었다. 단어 5%를 바꾼 사본을 지우려면 16 × 8로는 3분의 1을 놓친다. 무엇을 중복으로 볼지가 band 설정을 정한다.

### 3.5 이 책 코드의 사본

실제 데이터에도 사본이 있는지 이 책의 코드로 본다. [`dedup_code.py`](../code/part08/08-04-pretraining-data/README.md)는 커밋 `3e429bd`의 `book/code` 아래 `.py` 파일 154개(862,312 byte)를 읽어 다음 순서로 처리한다.

1. 내용의 sha256이 같은 파일을 하나로 줄인다. 경로 이름 순으로 첫 파일을 남긴다.
2. 남은 파일에 MinHash 128개와 band 16 × row 8을 걸고, 후보 쌍의 정확한 Jaccard similarity가 0.7 이상이면 같은 묶음으로 잇는다.
3. 묶음을 seed 5로 섞어 byte 75%가 찰 때까지 train, 나머지를 val로 둔다. 묶음은 쪼개지 않는다.
4. train과 val 사이에 Jaccard similarity 0.5 이상인 쌍이 없음을 코드가 단언한다.

**결과.** 내용이 같은 묶음 10개에서 사본 31개가 나왔다. 가장 큰 묶음은 6.4~6.10장의 일곱 폴더에 똑같이 든 `backbone.py`와 `shapes.py`였고, 7.1·7.4·7.5장의 `corpus.py` 셋도 같았다. 한 장의 코드를 다음 장 폴더에 복사해 쓰는 이 책의 방식 때문이다. 지우고 남은 123개(670,762 byte)에서 LSH 후보 쌍은 0개였다. 모든 7,503쌍의 정확한 Jaccard similarity를 재도 가장 높은 쌍이 0.371(5.3장의 `grad_time.py`와 `memory_task.py`)이라, near-duplicate 묶음은 없었다. 나눈 결과는 train 97개(508,899 byte), val 26개(161,863 byte)이고, train과 val 사이에 Jaccard similarity 0.5 이상인 쌍은 없었다. 전체가 CPU에서 10초 안쪽에 끝났다. 이 나누기가 §5.3 실험의 분야 B다.

사본을 지우지 않고 파일 단위로 무작위로 나눴다면 같은 `backbone.py`가 train과 val에 함께 들 수 있었다. 그러면 val은 generalization(일반화)이 아니라 외운 정도를 잰다. [3.4장 §4.5](../part03-ml-basics/03-04-data-splits.md#45-중복-제거)의 split 사이 중복과 같은 원리이고, 묶음 단위로 나누는 것은 [3.4장 §4.3](../part03-ml-basics/03-04-data-splits.md#43-group-단위로-나누기)의 group 단위 나누기다. 웹 규모에서도 같은 일이 있다. NearDup 기준으로 C4 validation set(검증 세트)의 4.6%와 RealNews validation set의 14.4%가 training set(학습 세트) 안에 near-duplicate를 가졌다 [@Lee2022]. Lee 등은 split 사이에 중복된 글은 test·validation 쪽 사본을 남기고 train 쪽을 지웠다 [@Lee2022].

원고에서도 같은 검사를 했다. 7부의 40자 이상 문단 735개 가운데 1~6부에 글자까지 같은 문단이 있는 것은 9개(byte 0.18%)였고, 모두 `import torch`로 시작하는 코드 블록이었다. §5.3에서 7부를 분야 A의 val로 쓸 때 이 겹침은 작다.

> **핵심** exact 중복은 hash로, near-duplicate는 shingle 집합의 Jaccard similarity로 찾는다. MinHash는 hash 최솟값이 같을 확률이 Jaccard similarity라는 성질로 집합을 hash 함수 수만큼의 숫자로 된 서명으로 줄이고, LSH band는 Jaccard similarity가 높은 쌍일수록 $1 - (1 - s^r)^b$의 높은 확률로 후보로 남겨 비교할 쌍을 줄인다. 사본을 지운 뒤 묶음 단위로 나눠야 val이 외운 정도가 아니라 generalization을 잰다.

## 4. 중복이 학습에 주는 것

### 4.1 memorization과 반복

§3.5는 사본이 평가를 흐리는 쪽을 보았다. 학습 데이터 안의 중복은 학습 자체도 바꾼다. next-token loss는 데이터의 모든 token을 같은 무게로 평균한다([2.4장 §5.2](../part02-math-and-tools/02-04-information-theory.md#52-데이터-전체로-보면-maximum-likelihood와-같다)). 이 절부터 $k$는 반복 횟수다. §3.3의 hash 함수 수와 다르다. 같은 글이 $k$번 들어 있으면 그 글의 token은 평균에 $k$번 들어간다. 모델이 학습 데이터의 글을 그대로 내는 것을 memorization(외우기)이라 한다. Carlini 등은 이를 재려고 이렇게 정의한다. 학습 데이터에 이어져 들어 있는 앞 글을 prompt(프롬프트)로 주었을 때 모델이 greedy decoding(탐욕 디코딩)으로 뒤 글을 그대로 내면, 뒤 글은 그 prompt 길이의 문맥으로 extractable(추출 가능)하다 [@Carlini2023]. 그들은 길이 $\ell$인 sequence(시퀀스)의 앞 $\ell - 50$ token을 prompt로 주고 다음 50 token을 정확히 내면 extractable로 센다 [@Carlini2023].

**memorization은 무엇과 함께 느나.** Carlini 등의 측정에서 memorization은 모델 크기(parameter 수), 예제가 중복된 횟수, prompt로 준 문맥 token 수가 늘수록 크게 늘었다 [@Carlini2023]. 세 양을 몇 배로 늘릴 때마다 memorization이 거의 같은 폭으로 늘었고, 저자들은 이 관계를 log-linear라 부른다 [@Carlini2023]. 이 측정의 평가 표본은 sequence 길이와 중복 횟수의 구간마다 1,000개씩 뽑았다 [@Carlini2023]. 많이 중복된 글은 학습 데이터에서 드물지만, 이렇게 뽑으면 다른 구간과 같은 수만큼 표본에 든다 [@Carlini2023]. 이 표본에서 GPT-Neo의 모델 크기가 10배가 되면 memorization이 19 percentage point 늘었다 [@Carlini2023]. 표본이 중복된 글 쪽으로 치우쳐 있어, 저자들은 이 값의 절대 수준보다 모델 크기에 따른 변화를 보라고 한다 [@Carlini2023]. 6B parameter GPT-J는 학습 dataset The Pile의 적어도 1%를 외운다 [@Carlini2023]. 몇 번만 반복된 문자열을 그대로 내는 일은 드물지만 0은 아니고, 몇 번의 중복만으로도 memorization이 일어난다 [@Carlini2023]. 그래서 deduplication이 유출을 완전히 막지는 못한다 [@Carlini2023].

**중복을 지우면.** 중복이 많은 dataset으로 학습한 language model은 prompt 없이 낸 출력의 1% 넘게 학습 데이터를 그대로 복사한다 [@Lee2022]. C4에는 60,000번 넘게 반복된 61단어 영어 문장 하나가 있다 [@Lee2022]. Lee 등은 1.5B parameter decoder-only 모델을 C4 원본·NearDup·ExactSubstr 버전으로 각각 약 두 epoch 학습했다 [@Lee2022]. prompt 없이 sequence 100k개를 생성하면, 1 epoch에서 원본 C4 모델이 낸 token의 1.926%가 학습 데이터에서 그대로 복사한 50-token sequence의 일부였고, NearDup·ExactSubstr 버전은 0.189%·0.138%였다 [@Lee2022]. 중복을 지운 데이터로 학습한 모델은 외운 글을 10분의 1 빈도로 내고, 같거나 더 좋은 accuracy(정확도)에 더 적은 학습 step이 든다 [@Lee2022]. perplexity는 원래 dataset 모델보다 나쁘지 않고 경우에 따라 최대 10% 낮았다 [@Lee2022].

이득이 늘 같은 방향은 아니다. FineWeb이 Common Crawl snapshot 96개 전체에 MinHash deduplication을 걸자, 오래된 snapshot은 기본 거르기 뒤 데이터의 최대 90%가 지워졌고 전체는 4조 token이 되었다 [@Penedo2024]. 이 데이터에서 뽑은 350B token으로 학습한 ablation 모델은 deduplication을 하지 않은 데이터로 학습한 모델보다 거의 나아지지 않았다 [@Penedo2024]. 2013-48 snapshot에서는 전역 deduplication 뒤 남은 10%가 지워진 90%보다 품질이 나빴고, 남은 데이터에 광고·키워드 나열·형식이 엉망인 글이 더 많았다 [@Penedo2024]. 그래서 FineWeb은 snapshot마다 따로 중복을 지웠고(§1.2), 그렇게 만든 데이터에서 고루 뽑아 학습한 모델은 비교 대상인 RefinedWeb의 성능에 이르렀다 [@Penedo2024]. pre-training한 모델을 옮겨 푸는 task(과제)를 downstream task라 하고([8.1장 §1.1](08-01-pretraining-representation.md#11-먼저-배우고-옮겨-쓴다)), 이 장의 downstream 평가·점수·성능은 그 task로 잰 것이다. Muennighoff 등의 데이터가 제한된 설정에서도 downstream 평가에서 perplexity 거르기는 효과가 있었지만 deduplication은 도움이 되지 않았다 [@Muennighoff2023]. 저자들은 deduplication이 memorization 감소처럼 그 benchmark가 잡지 못하는 가치를 가질 수 있다고 밝힌다 [@Muennighoff2023]. deduplication의 효과는 무엇으로 재느냐(memorization, perplexity, downstream 점수)와 어느 데이터에 거느냐에 따라 다르게 보고된다.

**반복 횟수.** 데이터가 모자라 전체를 여러 번 도는 경우는 다르게 볼 수 있다. 데이터가 제한되고 계산 예산이 고정되면, 반복 데이터로 최대 4 epoch 학습한 것은 고유 데이터로 학습한 것과 loss 차이가 거의 없다 [@Muennighoff2023]. 8.7B parameter 모델을 4 epoch(고유 token 44B) 학습하면 1 epoch(고유 token 178B) 모델보다 validation loss가 0.5%만 높았다 [@Muennighoff2023]. 반복이 더 늘면 계산을 더하는 가치가 결국 0으로 떨어지고 [@Muennighoff2023], 의미 있는 이득은 약 16 epoch까지다 [@Muennighoff2023]. 데이터·계산·모델 크기 사이의 법칙은 12.5장에서 본다.

반복의 효과를 재려면 무엇을 고정할지가 중요하다. Hernandez 등은 학습 token의 90%를 반복 없이, 10%를 원래 dataset의 작은 일부를 반복해 채운다 [@Hernandez2022]. 반복 몫 10%를 고정한 채 반복하는 부분의 크기만 바꾼다. 0.01%를 1,000번 반복하거나 1%를 10번 반복하는 식이다 [@Hernandez2022]. 모델은 모두 100B token으로 학습했고, 반복 dataset 크기·모델 크기·반복 token 비율을 2~3 자릿수 범위에서 바꿨다 [@Hernandez2022]. 800M parameter 모델은 학습 token의 90%가 반복 없이 남아 있는데도, 데이터의 0.1%를 100번 반복하면 성능이 절반 크기(400M) 모델 수준으로 떨어졌다 [@Hernandez2022]. 반복 데이터는 강한 double descent(이중 하강)를 일으켜 학습 중간에 test loss가 오르게 할 수 있고 [@Hernandez2022], copying(앞 문맥에 나온 글을 그대로 이어 쓰는 능력)과, generalization과 관련해 학습으로 생긴 내부 회로를 불균형하게 해친다 [@Hernandez2022]. 이 회로는 모델 구조가 아니라 학습된 weight가 하는 계산이고, 그런 회로를 찾아 읽는 법은 15.3장에서 본다. 앞 문단의 Muennighoff 등은 데이터 전체를 고르게 여러 번 돌았고(loss 차이가 거의 없던 것은 4 epoch까지), Hernandez 등은 학습 token의 대부분을 반복 없이 두고 데이터의 작은 일부(예: 0.1%)를 100번 반복했다. 반복 횟수와 반복한 글의 몫이 함께 달라, 두 결과를 「반복은 해롭다」나 「반복은 괜찮다」 하나로 묶을 수 없다.

### 4.2 실험 E1: 반복 몫을 고정하고 반복 횟수만 바꾼다

Hernandez 등의 설계를 작은 규모로 따른다. batch(배치)의 일부를 반복 몫으로 떼어 두고, 그 몫을 채우는 서로 다른 글의 수만 바꾼다. 나머지는 모든 조건에서 같은 글이 같은 순서로 들어간다.

```mermaid
flowchart TD
    S["TinyStories train 5,296,254 token을 길이 129 창으로"] --> R["앞쪽 28,672창: 나머지 흐름"]
    S --> P["맨 뒤 4,096창: 반복 원천"]
    S -.-> U["가운데 1,101,948 token: 쓰지 않는다"]
    R --> B1["step마다 28행: 모든 k에서 같은 창, 같은 순서"]
    P --> K["반복 풀: 앞 4,096/k창을 k번"]
    K --> B2["step마다 4행(12.5%)"]
    B1 --> M["batch 32행, 1,024 step"]
    B2 --> M
```

그림: E1의 batch 구성. $k$가 바뀌어도 나머지 28행과 반복 몫 4행은 그대로다. 바뀌는 것은 반복 몫을 채우는 서로 다른 창의 수(4,096개에서 64개까지)다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 데이터: TinyStories의 `TinyStoriesV2-GPT4-valid.txt`(revision `f54c09f`)다. Git LFS 기준 크기 22,502,601 byte, sha256 `6874bae9…585d`인 파일이다 [@HuggingFace2026zi]. TinyStories는 3~4세 아이가 보통 이해하는 단어만 쓴 짧은 이야기를 GPT-3.5와 GPT-4로 생성한 synthetic data(합성 데이터)이고, parameter 1천만 개 미만 모델도 이것으로 학습하면 유창한 이야기를 낸다 [@Eldan2023]. 데이터 카드는 `TinyStoriesV2-GPT4-train.txt`를 GPT-4가 생성한 이야기만으로 만든 dataset이라고 설명하고(원래 dataset에는 GPT-3.5 생성도 있다) [@HuggingFace2026zi], 이 장은 같은 `TinyStoriesV2-GPT4` 이름의 valid 파일을 쓴다. 파일을 `<|endoftext|>`로 나눠 이야기 27,630편을 얻었다. 파일 순서대로 끝 5%인 1,381편을 val, 나머지 26,249편을 train으로 썼다. train 이야기로만 학습한 byte-level BPE(vocabulary(어휘) 4,096, special token `<|endoftext|>`)로 이야기마다 끝에 `<|endoftext|>`를 붙여, train 5,296,254 token(3.961 byte/token)과 val 278,252 token을 얻었다. 이 tokenizer의 pre-tokenizer는 숫자를 한 자리씩 떼지 않는 `ByteLevel` 하나이고, special token도 `<|endoftext|>` 하나뿐이다. 다만 이 vocabulary에는 두 자리 이상의 숫자 token이 없어, 숫자는 한 자리씩 token이 된다. 3.961 byte/token은 이야기 끝의 `<|endoftext|>`까지 token으로 센 값이고, 그것을 빼고 세면 3.980이다. 작은 모델이 1,024 step 안에 배울 수 있는 글이라 골랐다.
- 나누기: train token을 길이 129·보폭 128인 창으로 잘라, 앞쪽 28,672창을 나머지 흐름으로, 맨 뒤 4,096창을 반복 원천으로 뗐다. 1,024 step에 쓰는 나머지 흐름이 28,672창뿐이라(아래 조건), 가운데 1,101,948 token은 쓰지 않는다. 나머지 흐름과 반복 원천이 겹치지 않음을 코드가 단언한다.
- 조건: batch 32행 = 나머지 흐름 28행 + 반복 4행이다(반복 몫 12.5%). 반복 풀은 반복 원천의 앞 $4{,}096/k$창이고, 한 번 다 돌 때마다 새로 섞어 $k$번 돈다. $k \in \{1, 4, 16, 64\}$다. 1,024 step의 반복 행은 모두 4,096개라, 풀의 창은 저마다 정확히 $k$번 나온다(코드가 단언). 나머지 흐름은 seed + 1,000으로 섞은 순서를 모든 $k$에 같게 쓴다. step마다 이 순서에서 28창씩 이어 가져오고 28행 × 1,024 step이 28,672창이라, 나머지 흐름의 창은 학습 동안 저마다 정확히 한 번 나온다. $k = 1$은 반복이 없는 대조다.
- 모델: [5.8장 §5.1](../part05-architectures/05-08-build-transformer.md#51-조립)의 `TinyTransformer`를 그대로 쓴다. $D = 128$, $L = 4$, $h = 4$, $d_{\text{ff}} = 512$, $T = 128$, learned positional embedding이고 parameter는 1,862,400개다.
- 학습: [8.2장 §4.1](08-02-language-pretraining.md#41-설정과-가설)과 같다. AdamW(learning rate(학습률) 2e-3, weight decay(가중치 감쇠) 0.1, betas (0.9, 0.95)), warmup(워밍업) 5% 뒤 cosine으로 0까지, gradient clipping(기울기 클리핑) 기준 norm(노름) 1.0, $B = 32$이고 1,024 step이다. MPS float32로 돌린다.
- 측정: 공통 64창 NLL은 풀의 앞 64창에서 잰다. 이 64창은 모든 $k$의 풀에 들어 있어서, 조건마다 같은 글을 $k$번 본 뒤의 값이 된다. val NLL은 val을 128 token 간격으로 잘라 다음 token 하나를 더 붙인 129-token 창 2,173개 모두에서 잰다(창끼리 입력과 정답은 겹치지 않는다). copy rate는 창마다 앞 32 token을 주고 greedy decoding으로 32 token을 이었을 때, 원문의 다음 32 token과 같은 자리의 비율이다. 공통 64창과 val의 앞 64창에서 잰다. copy rate는 Carlini 등의 extractable과 다른 이 장의 간이 측정이다.
- seed: 5, 6, 7. 초기화와 반복 풀의 순서를 정한다. 셋만 둔 것은 실행 시간 때문이다. 다른 MPS 학습이 함께 돈 Apple M5 Pro에서 이 장의 코드 전체를 두 번 돌린 시간이 1,250초와 1,550초였다([코드 README](../code/part08/08-04-pretraining-data/README.md)).

**가설(실행 전에 정함).** 문턱은 본 실행 전 seed 0·1의 시험 실행에서 정했다. 각 가설은 세 seed에서 모두 성립해야 성립으로 본다.

- H1. 공통 64창 NLL이 $k$ = 1 > 4 > 16 > 64 순이고, $k = 64$가 $k = 1$보다 1.5 nat 이상 낮다.
- H2. val NLL이 $k = 64$에서 $k = 1$보다 0.04 이상 높고, $k = 4$와 $k = 1$의 차이는 0.02 미만이다.
- H3. $k = 64$의 공통 64창 copy rate가 0.08 이상이고, 모든 조건의 val copy rate는 0.06 이하다.

**결과.** [`rep_train.py`](../code/part08/08-04-pretraining-data/README.md)의 출력이다. 세 seed의 평균이고 괄호는 최솟값~최댓값이다.

| $k$ | 풀의 창 | 공통 64창 NLL | val NLL | 공통 64창 copy rate | val copy rate |
|---|---|---|---|---|---|
| 1 | 4,096 | 3.0724 (3.0666~3.0815) | 3.1638 (3.1589~3.1666) | 0.035 (0.031~0.042) | 0.044 (0.037~0.050) |
| 4 | 1,024 | 2.9517 (2.9452~2.9591) | 3.1693 (3.1646~3.1724) | 0.039 (0.038~0.040) | 0.041 (0.038~0.044) |
| 16 | 256 | 2.5084 (2.5054~2.5133) | 3.1889 (3.1880~3.1899) | 0.044 (0.042~0.046) | 0.044 (0.040~0.048) |
| 64 | 64 | 1.1714 (1.1589~1.1822) | 3.2407 (3.2356~3.2453) | 0.126 (0.122~0.130) | 0.038 (0.034~0.044) |

![반복 횟수에 따른 공통 64창 NLL과 val NLL](../figures/08-04-repetition.svg)

그림: ①은 모든 조건이 함께 본 공통 64창의 NLL, ②는 held-out val NLL이다. 점은 세 seed의 평균, 검은 세로 선은 최솟값~최댓값이다. ①과 ②의 세로축 범위가 다르다. 가로축은 $k$ = 1·4·16·64를 같은 간격(4배마다 한 칸, log 눈금)으로 놓았다.

**판정.** 공통 64창 NLL은 세 seed 모두 $k$ = 1 > 4 > 16 > 64 순이었고, $k = 1$과 $k = 64$의 차이는 1.8844·1.9100·1.9086 nat라 H1이 성립했다. val NLL의 $k = 64$ − $k = 1$은 +0.0796·+0.0767·+0.0745, $k = 4$ − $k = 1$은 +0.0067·+0.0057·+0.0041이라 H2가 성립했다. $k = 64$의 공통 64창 copy rate는 0.122~0.130, 모든 조건의 val copy rate는 0.034~0.050이라 H3도 성립했다. 실행 조건은 Apple M5 Pro, Python 3.14.6, PyTorch 2.11.0, tokenizers 0.23.3, MPS float32, CPU thread 6개다. `rep_train.py`를 새 프로세스에서 두 번 돌린 출력은 시간과 메모리 줄을 빼면 같았다.

**읽는 법.**

- **반복한 글(H1).** $k = 64$에서 공통 64창의 NLL은 1.1714로, 정답 token에 준 확률의 기하평균이 $e^{-1.1714} \approx 0.31$이다. $k = 1$의 $e^{-3.0724} \approx 0.046$보다 약 6.7배다. 같은 64창을 64번 본 모델은 그 글을 훨씬 잘 맞힌다.
- **held-out(H2).** 같은 모델의 val NLL은 $k = 64$에서 0.0745~0.0796 올랐다. $k = 4$에서는 0.0041~0.0067로 작았고, $k = 16$에서는 0.0221~0.0291이었다(가설 없이 잰 값). 조건 사이에 다른 것은 반복 몫을 채운 서로 다른 창의 수뿐이다. 1,024 step 동안 본 서로 다른 창은 다음과 같고, $k = 64$가 12.3% 적다.

    $$k = 1: 28{,}672 + 4{,}096 = 32{,}768, \qquad k = 64: 28{,}672 + 64 = 28{,}736$$

    val NLL이 오른 것이 서로 다른 글이 줄어서인지, 같은 글을 외우는 데 capacity(용량)를 써서인지는 이 실험이 가르지 않는다.
- **copy rate(H3).** $k = 64$의 공통 64창은 이어 쓴 32 token 가운데 평균 12.6%가 원문과 같았고, $k = 1$은 3.5%였다. 정답 token에 준 확률의 기하평균은 약 6.7배가 되었지만 copy rate는 약 3.6배(0.035 → 0.126)였다. greedy로 이을 때 한 자리에서 틀리면 그 뒤는 모델이 낸 글을 문맥으로 이어 가므로, 원문과 자리가 어긋나기 쉽다. val copy rate는 모든 조건에서 0.034~0.050에 머물렀다. 이 값은 한 번만 본 $k = 1$의 공통 64창(0.035)과 비슷해, TinyStories처럼 단순한 글에서 다음 token을 맞히는 baseline(기준선)으로 읽는다. 이 실험은 TinyStories의 train과 val 사이 사본은 검사하지 않았다.
- **출처와의 거리.** 이 실험은 parameter 186만 개, 반복 몫 12.5%, 1,024 step(약 419만 token)에서 잰 것이다. Hernandez 등은 100B token, 반복 몫 10%, 최대 800M parameter다 [@Hernandez2022]. 반복한 글은 외우고 held-out은 나빠진다는 방향이 같을 뿐, 그 결과를 이 실험이 확인한 것은 아니다. 값은 이 설정에서만 읽는다.

> **핵심** 반복 몫을 12.5%로 고정하고 반복 횟수만 1에서 64로 늘리자, 반복한 글의 NLL은 1.88~1.91 nat 내려갔고 held-out NLL은 0.0745~0.0796 올랐다. 4번 반복은 held-out NLL을 0.007 넘게 바꾸지 않았다. 중복과 반복의 효과는 반복 몫과 반복 횟수를 따로 정해야 잴 수 있다.

## 5. 혼합 비율

### 5.1 비율은 분야별 loss의 무게다

분야가 여럿이면 batch를 어떤 비율로 채울지, 곧 data mixture를 정해야 한다. 분야 $i$의 비율을 $p_i$($\sum_i p_i = 1$)라 하고, batch의 행을 그 비율대로 분야마다 뽑는다고 하자. 행마다 token 수가 같으면 batch의 평균 loss는 분야별 평균 loss를 $p_i$로 가중한 합이다. 그 expectation(기댓값)은 다음과 같다.

$$\mathcal{L}(\theta) = \sum_i p_i \mathcal{L}_i(\theta)$$

$\mathcal{L}_i(\theta)$는 분야 $i$에서 뽑은 창의 token당 평균 loss의 expectation이다. [4.4장 §5](../part04-deep-learning/04-04-loss-functions.md#5-여러-loss를-더하기)의 여러 loss 가중합에서 $\lambda_i$를 $p_i$로 둔 꼴이고, gradient도 $\sum_i p_i \nabla \mathcal{L}_i$다. 다만 [3.10장 §3.2](../part03-ml-basics/03-10-other-learning-paradigms.md#32-loss와-gradient-어느-weight가-무엇으로-바뀌나)의 multi-task learning(다중 과제 학습)과 달리 분야마다 따로 둔 head가 없다. 모든 분야가 같은 parameter $\theta$를 나눠 쓴다. 분야별 비율을 작은 모델로 정하는 DoReMi(§5.2)도 같은 꼴로 쓴다. 분야별 무게인 domain weight $\alpha$는 분야들 위의 probability distribution(확률 분포)이고, 학습 데이터 distribution은 다음과 같다 [@Xie2023].

$$P_\alpha = \sum_i \alpha_i \cdot \mathrm{unif}(D_i)$$

$\mathrm{unif}(D_i)$는 분야 $i$의 예제를 고르게 뽑는 distribution이고, $\alpha_i$가 위 식의 $p_i$에 해당한다.

작은 분야의 비율을 키우면 그 분야를 더 자주 반복한다. 분야 $i$의 학습 token이 $N_i$개이고, step마다 $B$행 가운데 $n_i$행을 길이 $T + 1$인 창(창마다 정답 token $T$개)으로 뽑아 $S$ step 학습하면 그 분야의 epoch 수는 다음과 같다.

$$E_i = \frac{S \cdot n_i \cdot T}{N_i}$$

The Pile은 더 품질이 높다고 본 구성 요소의 무게를 키워, Wikipedia 같은 일부 dataset을 최대 3번 본다 [@Gao2020]. The Pile의 표에서 Weight는 최종 dataset에서 그 dataset이 차지하는 byte 백분율이고, Epochs는 Pile 전체 한 epoch 동안 그 구성 dataset을 몇 번 지나는지다 [@Gao2020]. Pile-CC는 raw 227.12 GiB·Weight 18.11%·Epochs 1.0이고, Wikipedia(en)는 raw 6.38 GiB·Weight 1.53%·Epochs 3.0이다 [@Gao2020]. 표의 Effective Size는 최종 Pile에서 그 dataset이 차지하는 대략의 byte 수다 [@Gao2020]. Epochs가 1보다 큰 dataset은 그만큼 크게 잡혀 Wikipedia(en)는 effective 19.13 GiB이고, 전체 raw 825.18 GiB가 effective 1,254.20 GiB가 된다 [@Gao2020]. 작은 분야의 비율을 올리는 것은 그 분야의 반복을 늘리는 것이고, §4의 반복 효과가 함께 따라온다.

### 5.2 비율을 정하는 법

**손으로 정한 비율.** Gopher의 학습 데이터 MassiveText는 문서 23.5억 개, 약 10.5 TB의 글이다 [@Rae2021]. Gopher는 그 가운데 300B token(dataset token의 12.8%)으로 학습했고, 하위 dataset별 sampling(샘플링) 비율로 표본을 뽑았다 [@Rae2021]. 비율은 MassiveWeb 48%, Books 27%, C4 10%, News 10%, GitHub 3%, Wikipedia 2%다 [@Rae2021]. 저자들은 이 비율을 downstream 성능이 가장 높도록 조정했다 [@Rae2021]. The Pile의 domain weight도 heuristic으로 고른 값이다 [@Xie2023].

**작은 모델로 정한 비율.** DoReMi는 먼저 처음 정한 reference domain weight(The Pile 실험에서는 The Pile의 기본 domain weight)로 작은 reference model(기준 모델)을 학습한다 [@Xie2023]. 이어서 작은 proxy model(대리 모델)을 group distributionally robust optimization(Group DRO)으로 학습한다 [@Xie2023]. 예제의 token마다 proxy model의 loss에서 reference model의 loss를 뺀 값(0보다 작으면 0)이 excess loss(초과 loss)이고, 학습하는 동안 excess loss가 큰 분야의 domain weight를 올려 그 분야 예제의 gradient를 키운다 [@Xie2023]. 학습하는 동안의 domain weight를 평균한 것이 최종 domain weight다 [@Xie2023]. 얻은 domain weight로 데이터를 다시 뽑아 더 큰 본 모델을 보통 절차로 학습한다 [@Xie2023]. 280M proxy model로 8B 모델(30배)의 domain weight를 정했고, The Pile에서 domain weight를 낮춘 분야를 포함한 모든 분야의 perplexity를 개선했다 [@Xie2023]. DoReMi의 downstream 평가는 GPT-3 논문의 생성형 task 5개에 예시를 하나씩 넣고 exact match accuracy로 잰다 [@Xie2023]. The Pile의 기본 domain weight로 학습한 같은 8B 크기의 baseline 모델보다 그 평균 accuracy를 6.5 percentage point 올렸고, 그 baseline의 accuracy에 2.6배 적은 학습 step으로 도달했다 [@Xie2023].

**단계마다 바꾸는 비율.** SmolLM2-1.7B는 약 11조 token으로 학습했고, 웹 글에 수학·코드·지시 따르기 데이터를 섞는 여러 단계 학습을 썼다 [@Allal2025]. 기존 데이터가 작거나 품질이 낮은 단계에 쓰려고 FineMath·Stack-Edu·SmolTalk를 새로 만들었다 [@Allal2025]. 11조 token은 모은 dataset의 약 두 epoch이고, 고정 혼합 대신 단계마다 혼합을 바꿨다 [@Allal2025]. 대부분 dataset의 반복은 Muennighoff 등을 따라 권장된 4~5 epoch 문턱 근처로 두려 했다 [@Allal2025]. 혼합 원칙에는 benchmark를 보며 혼합을 바꾸는 개입, learning rate를 줄여 가는 annealing 단계에서 고품질 수학·코드의 비율 올리기, 중간 크기 dataset을 학습 중간에 넣기가 있다 [@Allal2025].

| 단계 | token 구간 | 혼합 |
|---|---|---|
| 1 | 0~6T | 웹 글은 FineWeb-Edu 60%·DCLM 40%, 코드 StarCoderData는 전체의 10%로 제한, 수학 없음 |
| 2 | 6T~8T | 영어 웹 75%, 코드 20%, 수학 5% |
| 3 | 8T~10T | 수학 약 10%, FineWeb-Edu:DCLM 40:60, 코드는 Stack-Edu로 |
| 4 | 10T~11T, learning rate를 0까지 줄이는 decay | 수학 14%, Stack-Edu 24%, 영어 웹 58%, Cosmopedia v2 4% |

표: SmolLM2-1.7B의 단계별 혼합 [@Allal2025]. 1단계의 웹 비율 60:40은 350B token ablation에서 두 쪽을 함께 잘한 혼합과 같다. 그 ablation에서 FineWeb-Edu는 MMLU·ARC·OpenBookQA에서, DCLM은 HellaSwag·CommonsenseQA에서 더 높았다 [@Allal2025].

분야를 섞는 것이 다른 분야를 해치지 않는 경우도 있다. 데이터가 제한된 Muennighoff 등의 실험(4.2B parameter, 84B token)에서는 모자란 자연어 데이터를 Python 코드로 채웠는데, 학습 데이터의 최대 50%까지 코드로 채워도 자연어 task 성능이 나빠지지 않았다 [@Muennighoff2023].

### 5.3 실험 E2: 두 분야의 비율

batch에서 한 분야의 행 수를 바꾸며 두 분야의 held-out NLL이 어떻게 움직이는지 잰다.

**설정.** 아래 값은 실행 전에 정해 두었다.

- 분야 A: 이 책 1~6부 원고 52장(train)과 7부 원고 5장(val)이다(커밋 `3e429bd`).
- 분야 B: §3.5에서 사본을 지우고 묶음 단위로 나눈 이 책의 코드다. train 97개 파일, val 26개 파일이다. 원고에도 코드 블록이 있으므로 B는 A와 완전히 다른 분야가 아니다. §3.5에서 7부와 1~6부가 겹친 문단도 코드 블록이었다.
- tokenizer: A train + B train으로 byte-level BPE(vocabulary 4,096, 숫자는 한 자리씩, special token `<|endoftext|>`)를 한 번 학습해 모든 조건에 같게 쓴다(§6에서 이 tokenizer를 다른 혼합으로 학습한 tokenizer와 비교한다). 문서마다 끝에 `<|endoftext|>`를 붙여 A train 944,007 token(3.225 byte/token), A val 132,640 token, B train 196,197 token(2.594 byte/token), B val 62,216 token을 얻었다.
- 조건: batch 32행 가운데 B 행 수 $n_B \in \{0, 2, 8, 16\}$, 곧 $p$ = 0, 0.0625, 0.25, 0.5다. 나머지 행은 A다. 행마다 그 분야의 train에서 길이 129인 창의 시작 위치를 무작위로 뽑는다. 두 분야의 난수는 따로 둔다. 1,500 step이다.
- 모델·학습: E1과 같다. warmup은 75 step이다.
- 측정: A val·B val·B train NLL을 각각 128 token 간격으로 잘라 다음 token 하나를 더 붙인 129-token 창 전부로 잰다(창끼리 입력과 정답은 겹치지 않는다). B val − B train으로 B를 외운 정도를 본다. step 500·1,000의 두 val NLL과 조건마다 A·B의 epoch 수(§5.1의 $E_i$)도 낸다.
- seed: 5, 6, 7. 초기화와 창 시작 위치를 정한다. 셋인 까닭은 E1과 같다.

**가설(실행 전에 정함).** 문턱은 본 실행 전 seed 0·1의 시험 실행에서 정했다. 각 가설은 세 seed에서 모두 성립해야 성립으로 본다.

- H1. B val NLL이 $n_B$ = 0 > 2 > 8 > 16 순이고, $n_B$ 8 → 16의 감소가 2 → 8의 감소의 절반 미만이다.
- H2. B val − B train이 $n_B = 2$에서 0.2 이하, $n_B = 16$에서 0.45 이상이다.
- H3. A val NLL이 $n_B = 8$에서 $n_B = 0$보다 낮다. 그 원인은 가르지 않는다.

**결과.** [`mix_train.py`](../code/part08/08-04-pretraining-data/README.md)의 출력이다. NLL은 세 seed의 평균이고 괄호는 최솟값~최댓값이다.

| $n_B$ ($p$) | A epoch | B epoch | A val NLL | B val NLL | B train NLL | B val − B train |
|---|---|---|---|---|---|---|
| 0 (0) | 6.51 | 0 | 4.1848 (4.1671~4.1964) | 4.7538 (4.7393~4.7802) | 4.8355 (4.8184~4.8547) | −0.0817 (−0.0914~−0.0745) |
| 2 (0.0625) | 6.10 | 1.96 | 4.0506 (4.0449~4.0610) | 3.6611 (3.6538~3.6742) | 3.5499 (3.5465~3.5552) | 0.1112 (0.1057~0.1190) |
| 8 (0.25) | 4.88 | 7.83 | 3.9597 (3.9519~3.9744) | 3.2026 (3.1990~3.2055) | 2.8253 (2.8195~2.8347) | 0.3773 (0.3709~0.3816) |
| 16 (0.5) | 3.25 | 15.66 | 3.9835 (3.9785~3.9915) | 3.0336 (3.0234~3.0414) | 2.3577 (2.3424~2.3661) | 0.6758 (0.6712~0.6810) |

![B 행 수에 따른 두 분야의 val NLL과 B의 val − train](../figures/08-04-mixture.svg)

그림: ①은 A val(파랑)과 B val(주황)의 NLL, ②는 B val − B train이다. 점은 세 seed의 평균, 검은 세로 선은 최솟값~최댓값이다. 가로축은 $n_B$ = 0·2·8·16을 같은 간격으로 놓아 값에 비례하지 않는다.

**판정.** B val NLL은 세 seed 모두 $n_B$ = 0 > 2 > 8 > 16 순이었다. 8 → 16의 감소는 0.1576·0.1697·0.1798로, 2 → 8의 감소 0.4563·0.4482·0.4709의 절반보다 작아 H1이 성립했다. B val − B train은 $n_B = 2$에서 0.1057~0.1190, $n_B = 16$에서 0.6712~0.6810이라 H2가 성립했다. A val NLL의 $n_B = 8$ − $n_B = 0$은 −0.2142·−0.2164·−0.2445라 H3도 성립했다. `mix_train.py`를 새 프로세스에서 두 번 돌린 출력도 시간과 메모리 줄을 빼면 같았다.

**읽는 법.**

- **줄어드는 이득(H1).** B val NLL은 B 행을 0에서 2로 늘릴 때 약 1.09 nat, 2에서 8로 약 0.46 nat, 8에서 16으로 약 0.17 nat 내려갔다. B 행 하나를 더할 때의 이득으로 보면 약 0.55, 0.076, 0.021 nat로 줄었다. $n_B = 0$의 B val 4.7538은 원고만으로 학습한 모델이 코드를 맞힌 값이다.
- **memorization(H2).** B를 많이 넣을수록 B train NLL이 B val NLL보다 빨리 내려갔다. B를 학습하지 않은 $n_B = 0$에서도 B val − B train은 −0.08이었다. 이 값은 학습 글을 외운 것과 상관없는 두 묶음의 차이이고, 외운 정도는 이 값에서 얼마나 커지는지로 본다. $n_B = 16$에서 B는 15.66 epoch을 돌았고 B val − B train은 0.68 nat이었다. $n_B = 2$(1.96 epoch)에서는 0.11 nat이었다. 비율을 올린 작은 분야는 반복이 늘어 학습 글을 외운다. §4의 반복이 혼합 비율로 들어온 것이다. 그래도 $n_B = 16$의 B val은 step 500·1,000·1,500에서 3.4791~3.5118, 3.1137~3.1210, 3.0234~3.0414로 계속 내려갔다. 이 길이에서는 memorization이 held-out 이득을 지우지 않았다.
- **A 쪽(H3).** A의 행을 줄였는데도 A val NLL은 $n_B = 8$에서 가장 낮았다. $n_B = 0$에서 A는 6.51 epoch, $n_B = 8$에서는 4.88 epoch을 돌았다. $n_B = 8$의 A val은 step 500에서 이미 4.3716~4.3988로 $n_B = 0$의 4.5315~4.5733보다 낮았고, $n_B = 0$의 A val은 step 500·1,000·1,500 내내 내려갔다. A를 6.51 epoch 반복한 것이 A val을 끝내 올리지는 않았다는 뜻이다. 7부 원고 안의 코드 블록을 B가 도왔을 수도, A를 덜 반복한 것이 도왔을 수도 있다. 이 실험은 둘을 가르지 않는다. $n_B = 16$에서는 A val이 다시 조금 올랐다(3.9835).
- **범위.** 두 분야 모두 이 책 자신의 글이고 B는 A의 코드 블록과 겹친다. 분야가 더 멀거나 모델이 크면 값은 달라질 수 있다. 결과는 이 설정에서만 읽는다.

> **핵심** batch에서 B 행을 0·2·8·16으로 늘리자 B val NLL은 4.75 → 3.66 → 3.20 → 3.03으로 내려갔지만, 늘린 만큼의 이득은 줄었고 B val − B train은 −0.08에서 0.68로 커졌다. 혼합 비율은 그 분야의 loss 무게이고, 그 분야의 반복 횟수도 정한다.

## 6. tokenizer와 데이터

tokenizer도 데이터에서 나온다. BPE는 학습 글에서 자주 붙어 나오는 조각을 vocabulary에 넣으므로, 학습 글에 많은 분야일수록 같은 byte를 더 적은 token으로 쓴다([7.1장 §3.4](../part07-language-models/07-01-tokenization.md#34-vocabulary-크기를-바꾸면), [7.1장 §6](../part07-language-models/07-01-tokenization.md#6-언어마다-token-수가-다른-까닭)). SmolLM2의 tokenizer는 vocabulary 49,152 token이다 [@Allal2025]. SmolLM2 논문은 1.7B 학습 설정을 밝힌 절에서 이 tokenizer를 FineWeb-Edu 70%를 비롯한 다섯 원천의 혼합으로 학습했다고 쓴다 [@Allal2025]. 다섯 비율은 [7.1장 §6.1](../part07-language-models/07-01-tokenization.md#61-같은-뜻-다른-token-수)에 있다. tokenizer를 학습하는 글에도 혼합 비율이 있다.

E2의 두 분야로 잰다. [`tok_mix.py`](../code/part08/08-04-pretraining-data/README.md)는 A train 전부(3,044,748 byte)에 B train(508,899 byte)을 $c$번 더한 글로 BPE 4,096을 따로 학습한다. $c = 1$은 E2의 tokenizer와 같은 글이다. $q$는 tokenizer 학습 글에서 B가 차지하는 byte 비율이다. token 수에는 문서 끝의 `<|endoftext|>`를 넣지 않았다.

| $c$ | $q$ | A val byte/token | B val byte/token | A train token | B train token | B token 비율 |
|---|---|---|---|---|---|---|
| 0 | 0.000 | 3.001 | 2.379 | 936,623 | 216,055 | 0.187 |
| 1 | 0.143 | 3.035 | 2.603 | 943,955 | 196,100 | 0.172 |
| 2 | 0.251 | 3.047 | 2.665 | 951,663 | 190,523 | 0.167 |
| 6 | 0.501 | 3.039 | 2.722 | 975,159 | 184,511 | 0.159 |

B token 비율은 A train과 B train을 합친 token 가운데 B의 몫이다. B를 tokenizer 학습에서 뺀 $c = 0$에서 B val은 token마다 2.379 byte였고, $q = 0.501$에서는 2.722 byte였다. byte 수가 같으므로 $q = 0.501$ tokenizer의 token 수는 $c = 0$의 $2.379 / 2.722 \approx 0.874$배, 곧 같은 B 코드가 약 13% 적은 token이 된다. A val도 3.001에서 3.035~3.047로 조금 늘었는데, A val인 7부 원고에 코드 블록이 들어 있기 때문으로 보인다. A train은 B를 많이 넣을수록 token이 늘었다(936,623 → 975,159). vocabulary 4,096칸을 B의 조각이 나눠 가진 만큼 A의 조각이 빠진 것이다.

같은 글의 token 수가 바뀌면 그 분야가 학습에서 받는 몫도 바뀐다. 같은 A train·B train을 그대로 이어 붙여 학습해도, B가 차지하는 token은 tokenizer에 따라 18.7%에서 15.9%까지 달랐다. token마다 loss를 평균하므로 그만큼 B의 loss 무게가 바뀌고, 같은 step에서 B에 쓰는 계산도 바뀐다. 혼합 비율을 문서나 byte로 정했는지 token으로 정했는지에 따라 같은 숫자가 다른 혼합이 된다. E2는 tokenizer를 하나로 고정하고 비율을 행(token) 수로 정해 이 효과를 뺐다.

> **핵심** tokenizer를 학습하는 글의 혼합이 분야마다의 token 수를 바꾼다. 같은 글이라도 tokenizer가 바뀌면 그 분야의 token 비율, 곧 loss의 무게와 계산의 몫이 바뀐다.

## 7. 설계 비교와 범위

### 7.1 단계마다 드는 것과 잃는 것

| 단계 | 하는 일 | 비용(출처의 예) | 잃을 수 있는 것 |
|---|---|---|---|
| 본문 뽑기 | HTML에서 본문만 남긴다 | — | 도구가 맞춘 언어 밖의 글(jusText는 띄어 쓰지 않는 중국어·일본어를 다루지 못한다 [@Gao2020]) |
| language identification | 문서의 언어를 가린다 | CPU core 하나에 초당 약 1,000 문서 [@Wenzek2020] | score 문턱 아래의 문서(Dolma 웹 파이프라인에서 byte의 61.7% [@Soldaini2024]) |
| 규칙 거르기 | 문서의 겉모양을 센다 | C4 방법 재현에 TB당 122 CPU 시간 [@Soldaini2024] | 규칙이 가정한 언어·형식 밖의 글(§2.1 시연). C4 문장 끝 구두점 규칙은 token의 약 30% [@Penedo2024] |
| 모델 거르기 | classifier·language model의 점수로 남긴다 | FineWeb 15조 token에 H100 6,000시간 [@Penedo2024] | 기준 글과 다른 방언·집단의 글 [@Rae2021] |
| 단어 목록 거르기 | 목록의 단어가 든 문서를 버린다 | — | 소수 집단이 쓰거나 그들에 관한 글 [@Dodge2021] |
| exact deduplication | hash가 같은 것을 하나만 남긴다 | 글마다 hash 하나와 그 집합 | 글자까지 같은 사본만 지우므로 내용은 남는다. 여러 번 나오던 글의 무게가 1로 준다 |
| near-duplicate 제거 | MinHash·LSH 후보를 문턱으로 묶는다 | hash 수에 비례하는 계산·저장(RefinedWeb의 9,000개는 훨씬 더 든다 [@Penedo2024]) | 문턱 근처의 다른 글. 전역으로 걸자 지워진 90%보다 남은 10%의 품질이 나빴던 snapshot이 있었다 [@Penedo2024] |
| 혼합 | 분야별 비율로 뽑는다 | 비율을 고르는 ablation, proxy model | 비율을 낮춘 분야의 성능. 비율을 높인 작은 분야는 반복이 는다 |

exact deduplication 행의 비용과 잃는 것은 출처의 수치가 아니라 방법에서 바로 나오는 것이다.

### 7.2 논문이 보고한 결과와 그 조건

| 결과 | 조건 | 출처 |
|---|---|---|
| 중복을 지운 모델이 외운 글을 10분의 1 빈도로 내고, 같거나 더 좋은 accuracy에 step이 덜 든다 | 1.5B decoder-only, C4 원본·NearDup·ExactSubstr, 약 두 epoch | [@Lee2022] |
| 0.1%를 100번 반복하면 800M 모델이 400M 수준으로 | 100B token, 반복 몫 10% | [@Hernandez2022] |
| 모델 크기 10배에 memorization 19 percentage point 증가 | GPT-Neo, 많이 중복된 글이 많이 든 평가 표본, prompt를 주어 다음 50 token을 정확히 내는지 | [@Carlini2023] |
| 4 epoch이 1 epoch보다 validation loss 0.5%만 높다 | 8.7B, 데이터가 제한되고 계산이 고정 | [@Muennighoff2023] |
| deduplication이 downstream에 도움이 되지 않았다 | 데이터가 제한된 설정의 downstream 평가 | [@Muennighoff2023] |
| 전역 deduplication이 거의 나아지지 않았다 | FineWeb, 350B token ablation | [@Penedo2024] |
| snapshot마다 한 deduplication으로 RefinedWeb의 성능에 이르렀다 | FineWeb, snapshot마다 MinHash, 모든 snapshot에서 고루 뽑은 표본 | [@Penedo2024] |
| downstream 평균 accuracy +6.5 percentage point, step 2.6배 적게 | DoReMi, 280M proxy로 정한 The Pile domain weight로 학습한 8B 모델을 기본 domain weight의 8B baseline과 비교, 생성형 task 5개에 예시를 하나씩 넣은 exact match | [@Xie2023] |
| 지식·reasoning benchmark에서 크게 더 좋다 | FineWeb-Edu(점수 3 이상, 1.3조 token)로 pre-training | [@Penedo2024] |

deduplication의 효과는 출처마다 다르게 보고되었다. memorization을 잰 보고는 줄었다고 하고, downstream 점수를 잰 보고는 위 표처럼 deduplication을 거는 범위(snapshot마다인지 전역인지)와 데이터가 제한되었는지에 따라 갈렸다. 재는 것과 데이터의 규모가 다른 결과라 하나로 합치지 않는다.

### 7.3 PyTorch로 보인 범위와 출처로만 다룬 범위

| 범위 | 이 장에서 |
|---|---|
| Gopher 규칙 7개, Jaccard similarity, MinHash 추정, LSH band의 후보 확률 | 직접 구현해 재 보았다(§2.1·§3) |
| exact·near-duplicate 사본 찾기와 묶음 단위 나누기 | 이 책의 코드 154개 파일에 걸었다(§3.5) |
| 반복 몫을 고정한 반복 실험 | parameter 186만 개 모델, TinyStories(§4.2) |
| 두 분야 혼합 비율 실험 | 같은 모델, 이 책 원고와 코드(§5.3) |
| tokenizer 학습 글의 혼합 | BPE 4,096(§6) |
| 본문 뽑기, language identification, model 기반 거르기, 개인정보·유해 글 거르기, test set 거르기 | 출처로만(§1·§2) |
| 웹 규모의 deduplication·반복·혼합의 효과 | 출처로만(§4.1·§5.2·§7.2) |
| DoReMi처럼 비율을 학습으로 정하는 방법 | 출처로만(§5.2) |

## 구조와의 연결

학습 방법을 다루는 장은 이 절에서 세 물음에 답한다. 어떤 구조의 성질 때문에 그 방법이 가능한가, 그 방법이 왜 필요한가, 학습이 어느 weight를 바꾸고 무엇을 그대로 두나. 이 장의 방법은 데이터를 고르고 섞는 일이라, 셋째 물음을 데이터 조작이 loss 식의 무엇을 바꾸나로 묻는다.

**어떤 성질 때문에 가능한가.** 데이터가 어느 weight를 얼마나 바꿀지는 세 가지 구조의 성질이 정한다. 첫째, weight tying을 하지 않은 모델에서 입력 embedding의 행은 그 token이 입력에 나올 때만 gradient를 받는다([5.4장 §2.2](../part05-architectures/05-04-embeddings-tokens.md#22-쓰인-행만-gradient를-받는다)). 이 장의 실험에 쓴 `TinyTransformer`는 입력 embedding과 출력 layer(층)를 묶지 않았다([5.8장 §5.1](../part05-architectures/05-08-build-transformer.md#51-조립)). 출력 layer는 softmax(소프트맥스) 때문에 step마다 모든 행이 gradient를 받는다. logit(로짓)의 gradient는 softmax 확률에서 정답 token만 1인 vector(벡터)를 뺀 값이라([4.3장 §5.1](../part04-deep-learning/04-03-backpropagation.md#51-softmax와-cross-entropy의-backward)), logit을 올리는 쪽의 gradient는 그 token이 정답일 때만 받는다([5.4장 §6.1](../part05-architectures/05-04-embeddings-tokens.md#61-출력-layer의-행도-token마다-vector다)). SmolLM2-135M은 weight tying을 한 모델이다 [@HuggingFace2025]. 그런 모델에서는 입력 embedding의 행이 출력 layer의 행이기도 해서, 입력에 나오지 않은 token의 행도 출력 쪽 gradient를 받는다([5.4장 §6.2](../part05-architectures/05-04-embeddings-tokens.md#62-weight-tying)). 그래서 어느 분야를 넣고 빼느냐가 어느 token의 행을 학습할지 정하고, 그 관계는 weight tying을 했는지에 달려 있다.

둘째, 모든 분야의 token이 같은 block weight를 지난다([5.6장 §2.2](../part05-architectures/05-06-transformer.md#22-위치마다-같은-weight)). 분야마다 따로 둔 parameter가 없으므로 한 분야의 gradient가 다른 분야의 예측도 바꾼다. E2에서 학습 전 모델이 첫 batch에 낸 loss는 모든 조건과 seed에서 8.4735~8.5051로, 4,096 token에 고른 확률을 줄 때의 loss $\log 4{,}096 \approx 8.32$ 근처였다. B를 한 번도 학습하지 않은 $n_B = 0$에서도 B val NLL은 4.7538로 그보다 훨씬 낮았다. A만으로 낸 gradient가 B의 예측도 바꾼 것이다. batch의 행 수는 정해져 있어, B의 행을 늘린 만큼 A의 행이 줄었다(A epoch 6.51 → 3.25). 이것은 parameter가 아니라 계산을 나눠 쓴 것이다. B를 섞자 A val NLL도 바뀌었는데(H3), 같은 weight를 나눠 쓴 데서 왔을 수도 있지만 이 실험은 A를 덜 반복한 효과와 가르지 않았다(§5.3). 글마다 따로 둔 parameter도 없으니, 반복한 글을 외우는 일도 나머지 글을 배우는 일과 같은 parameter를 쓴다. Hernandez 등에 따르면, 많은 데이터를 몇 번만 반복하면(예: 5%를 2번) 모델이 그것을 외울 capacity가 없을 수 있고, 아주 작은 데이터를 아주 많이 반복하면(예: 0.01%를 1,000번) 모델은 그것을 외우지만 데이터가 작아 capacity가 많이 들지 않는다 [@Hernandez2022]. 저자들은 반복 빈도가 그 사이인 구간에서는 반복한 데이터를 외울 수 있으면서 그 일에 모델 capacity의 큰 몫이 들고, 성능이 가장 나빠지는 곳이 거기일 수 있다고 추측한다 [@Hernandez2022]. Carlini 등은 모델이 클수록 더 많이 외운다고 보고한다(GPT-Neo, §4.1) [@Carlini2023]. E1과 E2는 모델 크기를 바꾸지 않아 이 관계를 재지 않았다.

셋째, vocabulary 자체가 데이터로 정해진다([7.1장 §3.4](../part07-language-models/07-01-tokenization.md#34-vocabulary-크기를-바꾸면), [7.1장 §6](../part07-language-models/07-01-tokenization.md#6-언어마다-token-수가-다른-까닭)). §6에서 B를 byte의 절반까지 넣어 학습한 tokenizer는 B를 빼고 학습한 tokenizer보다 같은 B val을 약 13% 적은 token으로 썼다.

| 부품 | gradient를 받는 때 | 한 분야를 걸러 내면 |
|---|---|---|
| 입력 embedding의 행 | 그 token이 입력에 나올 때만 | 그 분야에만 나오는 token의 행은 gradient가 0이고, weight decay만 그 행을 줄인다 |
| block·위치 embedding 등 나머지 weight | 모든 분야의 모든 위치에서 | 남은 분야의 글만으로 바뀐다 |
| language modeling head(LM head)의 행과 bias(편향) | step마다 모든 행. logit을 올리는 쪽은 그 token이 정답일 때만 | 그 분야에만 나오는 token의 행은 그 logit을 내리는 쪽의 gradient만 받는다 |
| vocabulary | gradient를 받지 않는다. tokenizer를 학습한 글이 정한다 | tokenizer도 거른 글로 학습하면 그 분야의 조각이 빠진다 |

표: weight tying을 하지 않은 `TinyTransformer`에서 부품마다 데이터가 닿는 곳. LM head는 위 글의 출력 layer다.

**왜 필요한가: 앞 단계만으로 무엇이 모자라나.** [8.2장](08-02-language-pretraining.md)의 objective는 어느 위치에서 무엇을 맞힐지의 꼴만 정한다. 무엇을 배울지는 데이터의 token distribution이 정한다. loss는 데이터의 token마다 같은 무게로 평균하므로([4.4장 §4.3](../part04-deep-learning/04-04-loss-functions.md#43-reduction-무엇으로-나누나)), $k$번 반복은 그 글의 무게를 $k$배로, 혼합 비율 $p_i$는 분야 $i$의 무게를 $p_i$로 만든다. 데이터를 손대지 않고 웹을 그대로 넣으면, 웹에 많은 boilerplate와 사본이 그 무게를 차지한다(CCNet에서 중복 문단이 글의 70%, §3.1). E1에서 반복 몫을 고정하고 반복 횟수만 늘리자 반복한 글은 외우고 held-out NLL은 올랐다. objective가 같아도 데이터가 무게를 어떻게 나누느냐가 결과를 바꾼다.

**바꾸는 weight와 그대로 두는 weight: loss 식의 무엇이 바뀌나.** 이 장의 조작은 구조와 objective를 그대로 두고, 학습하는 weight도 모두 그대로 학습한다. 다만 그 가운데 어느 행이 실제로 gradient를 받는지는 데이터가 정한다(위의 부품 표). 바뀌는 것은 gradient를 만드는 표본의 distribution이다. 아래 표는 데이터 조작마다 loss 식에서 무엇이 바뀌는지 정리한다. tokenizer를 다시 학습하면 vocabulary가 바뀌어, 입력 embedding과 출력 layer의 행이 가리키는 token부터 달라진다.

| 데이터 조작 | loss 식에서 바뀌는 무게 |
|---|---|
| 거르기 | 걸린 문서의 token 무게가 0이 된다 |
| $k$번 반복 | 그 문서의 token 무게가 $k$배가 된다 |
| 혼합 비율 $p_i$ | 분야 $i$의 평균 loss가 $p_i$로 가중된다 |
| deduplication | 사본이 $m$개이던 글의 무게가 $m$에서 1로 줄어든다 |
| tokenizer 다시 학습 | 같은 글의 token 수가 바뀌어, 글 하나가 loss에 들어가는 항의 수가 바뀐다 |

작은 모델로 첫째 성질과 혼합 비율의 식을 확인한다. 분야 A의 창은 token 0~9만, 분야 B의 창은 token 10~19만 쓴다. batch 8행 가운데 2행이 B다($p = 2/8$).

```python
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(5)
V, D, T = 20, 8, 6
model = nn.Sequential(nn.Embedding(V, D), nn.Linear(D, V))   # parameter: embedding, head weight, head bias
a = torch.randint(0, 10, (6, T + 1))                          # 분야 A의 창 6개: token 0~9만 쓴다
b = torch.randint(10, 20, (2, T + 1))                         # 분야 B의 창 2개: token 10~19만 쓴다

def grad(x):                                                  # 모든 위치 평균 loss의 gradient
    model.zero_grad()
    F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).backward()
    return [p.grad.clone() for p in model.parameters()]

mix, ga, gb, p = grad(torch.cat([a, b])), grad(a), grad(b), 2 / 8   # p: batch 8행 가운데 B 행의 비율
diff = max((m - ((1 - p) * x + p * y)).abs().max().item() for m, x, y in zip(mix, ga, gb))
print(f"혼합 gradient와 (1 − p)·A + p·B의 최대 차이 {diff:.1e}")
print("A만 있을 때 B token 행: 입력 embedding gradient 합", ga[0][10:].abs().sum().item(),
      "· head bias gradient 모두 양수", bool((ga[2][10:] > 0).all()))
```

```text
혼합 gradient와 (1 − p)·A + p·B의 최대 차이 3.0e-08
A만 있을 때 B token 행: 입력 embedding gradient 합 0.0 · head bias gradient 모두 양수 True
```

섞은 batch의 gradient는 A만의 gradient와 B만의 gradient를 $1 - p$와 $p$로 가중한 합과 float32 반올림 안에서 같다. A만으로 학습하면 B token 10~19의 입력 embedding 행은 gradient가 0이라 gradient로는 바뀌지 않는다. AdamW의 weight decay처럼 gradient와 따로 거는 update만 그 행을 줄인다. 출력 layer의 bias는 그 행들도 gradient를 받지만 모두 양수다. gradient의 반대 방향으로 가므로 B token의 bias는 gradient로는 내려가기만 한다. logit은 출력 weight의 행과 그 위치의 입력 vector에도 달려 있어, 입력에 따라서는 B token의 logit이 오를 수도 있다. 어느 분야를 거르면, weight tying을 하지 않은 모델에서 그 분야에만 나오는 token의 입력 행은 학습되지 않고, 출력 행이 받는 gradient는 그 batch의 입력에서 그 token의 logit을 내리는 쪽만 가리킨다. weight tying을 한 모델에서는 같은 행이 출력 쪽 gradient를 받으므로 그 token의 입력 행도 바뀐다.

## 헷갈리기 쉬운 점

| 헷갈리는 개념 | 차이 |
|---|---|
| 학습 데이터 안의 중복과 split 사이의 중복 | 학습 데이터 안의 사본은 그 글의 loss 무게를 키워 memorization을 늘린다(§4). train과 val·test 사이의 사본은 평가가 generalization 대신 외운 정도를 재게 만든다([3.4장 §4.5](../part03-ml-basics/03-04-data-splits.md#45-중복-제거), §3.5). 앞의 것은 학습을, 뒤의 것은 평가를 바꾼다 |
| 품질 거르기와 contamination 거르기 | 품질 거르기는 학습에 쓸 만한 글인지 겉모양이나 점수로 가린다. contamination 거르기는 평가 데이터와 겹치는 학습 글을 뺀다(§2.3). 품질이 좋은 글도 평가 문항과 겹치면 빼야 한다 |
| epoch과 반복 횟수 | epoch은 데이터 전체를 한 번 도는 것이다. 반복 횟수는 글 하나가 학습에 들어간 수다. 비율을 키운 작은 분야나 사본이 많은 글은 데이터 전체가 1 epoch을 돌기 전에도 여러 번 반복된다 |
| 반복 몫과 반복 횟수 | 반복 몫은 학습 token 가운데 반복한 글이 차지하는 비율이고, 반복 횟수는 그 글을 몇 번 보았나다. E1은 몫을 12.5%로 고정하고 횟수만 바꿨다. 둘을 함께 바꾸면 어느 쪽의 효과인지 가를 수 없다 |
| 문서 비율과 token 비율 | 같은 혼합도 문서 수·byte·token 가운데 무엇으로 세느냐에 따라 비율이 다르다. loss의 무게는 token 비율이 정하고, token 수는 tokenizer에 따라 바뀐다(§6) |
| near-duplicate와 뜻이 같은 글 | near-duplicate는 shingle이 많이 겹치는 글이다. 같은 내용을 다른 단어로 쓴 글은 Jaccard similarity가 낮아 MinHash로 찾지 못한다. 단어 두 개만 바꾼 짧은 글도 Jaccard similarity가 0.091까지 떨어졌다(§3.2) |

## 정리

- pre-training 데이터는 웹·코드·책·논문 같은 넓은 원천에서 모아 본문 뽑기·language identification·품질 거르기·deduplication·개인정보와 유해 글 거르기를 거친 뒤 분야별 비율로 섞는다. 공개 보고서마다 순서와 문턱이 다르고, 원문의 큰 몫이 빠진다(Dolma는 약 200 TB를 11 TB로).
- 규칙 거르기는 문서의 겉모양(단어 수, 평균 단어 길이, 기호 비율, stop word 등)을 세고, 모델 거르기는 classifier나 language model의 점수로 남긴다. 둘 다 기준이 된 언어·글을 좋은 글로 삼는다. 영어 웹에 맞춘 Gopher 규칙은 이 책의 한국어 장 57개 가운데 32개를 stop word 규칙 하나로 걸렀다.
- exact 중복은 hash로, near-duplicate는 shingle 집합의 Jaccard similarity로 찾는다. MinHash는 hash 최솟값이 같을 확률이 Jaccard similarity라는 성질로 집합을 hash 함수 수만큼의 숫자로 된 서명으로 줄이고, LSH band는 $1 - (1 - s^r)^b$의 확률로 후보 쌍만 남긴다. 이 책의 코드 154개 파일에는 사본 31개가 있었고, 지운 뒤 묶음 단위로 나눠야 val이 generalization을 잰다.
- 같은 글을 $k$번 넣으면 그 글의 loss 무게가 $k$배가 된다. 반복 몫 12.5%를 고정하고 반복 횟수만 1에서 64로 늘리자, 반복한 글의 NLL은 1.88~1.91 nat 내려갔고 held-out NLL은 0.0745~0.0796 올랐다(parameter 186만 개, 1,024 step, seed 3개). 출처에서는 중복을 지우면 외운 출력이 줄었지만, downstream 점수의 이득은 설정마다 다르게 보고되었다.
- 혼합 비율 $p_i$는 분야 $i$의 평균 loss의 무게이고, 작은 분야의 비율을 키우면 그 분야의 반복이 는다. 두 분야 실험에서 B 행을 0에서 16으로 늘리자 B val NLL은 4.75에서 3.03까지 내려갔지만 늘린 만큼의 이득은 줄었고, B를 15.66 epoch 돈 $n_B = 16$에서는 B val − B train이 0.68 nat이었다. B를 섞자 A val NLL도 내려갔다. 그 원인은 가르지 않았고, 두 분야 모두 이 책 자신의 글이라 그 설정에서만 읽는다.
- tokenizer를 학습하는 글의 혼합도 분야마다 token 수를 바꾼다. B를 byte의 절반까지 넣어 학습한 tokenizer는 B를 빼고 학습한 tokenizer보다 같은 B 코드를 약 13% 적은 token으로 썼고, 같은 글의 B token 비율이 18.7%에서 15.9%까지 달랐다.
- 데이터 조작은 구조·objective와 학습하는 weight의 범위(모든 weight)를 그대로 두고 gradient를 만드는 표본의 distribution을 바꾼다. weight tying을 하지 않은 모델에서 입력 embedding의 행은 그 token이 입력에 나올 때만 gradient를 받고, 모든 분야가 같은 block weight를 나눠 쓰며, vocabulary도 데이터로 정해진다.

## 확인 문제

1. Jaccard similarity가 0.8인 두 문서의 MinHash 서명이 각각 128개 값이다. 같은 자리 값이 몇 개 같을 것으로 기대되나? 그 수의 standard deviation은?
2. band $b$개 × row $r$개로 LSH를 걸 때 Jaccard similarity가 $s$인 쌍이 후보가 될 확률을 유도하라. hash 128개를 16 × 8로 나눌 때와 8 × 16으로 나눌 때 어느 쪽이 Jaccard similarity 0.7인 쌍을 더 잘 잡나?
3. E2의 $n_B = 8$ 조건은 batch 32행 가운데 8행이 B이고, 창마다 정답 token $T = 128$개(창 길이 129)로 1,500 step 학습한다. 학습 동안 B에서 본 token은 몇 개인가? B train이 196,197 token이면 B를 몇 epoch 본 셈인가?
4. 반복의 효과를 재려면 왜 반복 몫을 고정하나? 몫을 고정하지 않고 반복 행을 늘리면 무엇이 함께 바뀌나?
5. 거르기 규칙이 어느 분야의 글을 대부분 지웠다. 학습한 모델에서 무엇이 바뀌나? tokenizer도 거른 글로 학습했다면?

<details>
<summary>답</summary>

1. 자리마다 두 값이 같을 확률이 Jaccard similarity와 같으므로 expectation은 $0.8 \times 128 = 102.4$개다. 자리끼리 independence를 가정하면 같은 자리의 수는 binomial distribution을 따르고, standard deviation은 다음과 같다.

    $$\sqrt{128 \times 0.8 \times 0.2} = \sqrt{20.48} \approx 4.5$$

    같은 자리 비율로 바꾸면 standard deviation은 $4.5 / 128 \approx 0.035$다. §3.3의 식에 $J = 0.8$과 hash 128개를 넣은 값과 같다.

2. band 하나의 row $r$개가 모두 같을 확률은 $s^r$이다. 그 band가 같지 않을 확률은 $1 - s^r$, band $b$개가 모두 같지 않을 확률은 $(1 - s^r)^b$다. 적어도 한 band에서 같으면 후보이므로 확률은 $1 - (1 - s^r)^b$다. $s = 0.7$에서 16 × 8은 0.613, 8 × 16은 0.026이다(§3.4의 셈). 16 × 8이 더 잘 잡는다. row를 늘리면 band 하나가 모두 같기 어려워져 문턱이 오른다.
3. B token은 다음과 같다.

    $$1{,}500 \times 8 \times 128 = 1{,}536{,}000$$

    epoch 수는 §5.1의 $E_i$ 식으로 다음과 같다.

    $$E_B = \frac{S \cdot n_B \cdot T}{N_B} = \frac{1{,}536{,}000}{196{,}197} \approx 7.83$$

4. 반복 몫을 고정하면 반복하지 않는 나머지 글이 모든 조건에서 같고, 학습 token 수도 같다. 다른 것은 반복 몫을 채우는 서로 다른 글의 수뿐이라, 차이를 반복 횟수의 효과로 읽을 수 있다. 몫을 고정하지 않고 반복 행을 늘리면, 같은 step에서 반복하지 않는 글이 줄거나 학습 token 수가 늘어 반복 횟수와 함께 바뀐다. 어느 쪽 때문에 결과가 달라졌는지 가를 수 없다.
5. 그 분야의 혼합 비율이 0에 가까워져 그 분야의 loss 무게가 거의 0이 된다. weight tying을 하지 않은 모델이면, 그 분야에만 나오는 token의 입력 embedding 행은 gradient를 받지 않아 학습되지 않고(weight decay가 있으면 그만큼 줄기만 한다), 출력 행은 정답이 되지 않아 그 batch의 입력에서 그 token의 logit을 내리는 쪽의 gradient만 받는다(구조와의 연결). weight tying을 한 모델이면 그 행이 출력 쪽 gradient로 바뀐다. 그 분야의 held-out NLL은 E2의 $n_B = 0$처럼 높다. tokenizer도 거른 글로 학습했다면 그 분야의 조각이 vocabulary에서 빠져 같은 글이 더 많은 token이 된다. §6에서 B를 빼고 학습한 tokenizer는 B val을 token마다 2.379 byte로 썼고, B를 넣은 E2의 tokenizer는 2.603 byte로 썼다.

</details>

## 더 읽을거리

- [@Zhao2023] §4.1. 대형 language model의 데이터 수집과 preprocessing(전처리), 곧 품질 거르기·deduplication·개인정보 제거·tokenization(토큰화)과 data mixture를 개관한다.
- [@Penedo2024] §3·§4와 부록 E. Common Crawl에서 15조 token을 만드는 각 단계의 ablation과 MinHash 설정의 확률 셈.
- [@Soldaini2024] §5. 공개 corpus Dolma의 웹 파이프라인과 단계마다 지운 몫.
- [@Lee2022] §4~§6. exact substring과 near-duplicate deduplication, 그리고 외운 출력과 perplexity에 준 효과.
- [@Hernandez2022] 반복 몫을 고정하고 반복 횟수를 바꾼 설계와, 반복이 모델 크기·learning curve(학습 곡선)에 주는 효과.
- [@Carlini2023] memorization을 재는 정의와, 모델 크기·중복 횟수·문맥 길이와의 관계.
- [@Muennighoff2023] 데이터가 모자랄 때 몇 epoch까지 반복해도 되는지, 코드를 섞거나 거르기를 바꾼 결과.
- [@Xie2023] 작은 proxy model로 domain weight를 정하는 DoReMi.
