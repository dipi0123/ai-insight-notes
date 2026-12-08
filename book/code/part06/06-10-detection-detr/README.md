# 6.10 object detection II: 예제 코드

[6.10장](../../../part06-computer-vision/06-10-detection-detr.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 모든 할당을 세는 matcher, 작은 DETR, Hungarian loss로 학습하고 6.5장의 anchor detector와 비교하는 실험, §7의 mask matching 확인이 있다. PyTorch만 쓰고(torchvision·scipy 없이), 내려받는 데이터와 사전학습한 모델이 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py`·`backbone.py`·`boxes.py`·`anchors.py`·`nms.py`·`detector.py` | §5 | 6.5장 폴더의 여섯 파일을 바이트 그대로 복사한 것(고치지 않는다). (나) anchor detector가 `detector.py`이고, 나머지 다섯을 import한다 |
| `match.py`·`ap.py` | §5 | 6.6장 폴더의 두 파일을 바이트 그대로 복사한 것(고치지 않는다). COCO 규칙의 matching과 101점 AP |
| `matcher.py` | §2 | 비용 행렬 `(M, N_q)`에서 모든 할당을 세어 비용 합이 가장 작은 일대일 할당을 찾는다. 실행하면 본문 §2.1의 손 계산 예, 정답 수별 가짓수, itertools 전수 탐색과의 대조(무작위 200개), 묶음 하나의 시간을 출력한다 |
| `detr.py` | §3 | 작은 DETR(작은 backbone의 $C_3$, encoder 2층, decoder 3층, object query 10개)과 후처리. 실행하면 출력 shape, 부품별 parameter 수와 손 계산의 대조를 출력한다 |
| `train.py` | §4·§5 | Hungarian loss(decoder layer마다, auxiliary loss)로 작은 DETR을 학습하고, 6.5장 detector와 test AP·중복 예측·NMS 이득을 잰다. `--check`는 query 순서를 섞어도 loss가 같은지(C2), `--time-only N`은 N step의 시간만, `--ablation fixed`는 matching 대신 고정 순서 배정으로 학습한다 |
| `mask_query.py` | §7 | query embedding과 pixel embedding의 dot product로 mask logit을 만들고, mask 비용(BCE + Dice)으로 같은 matcher가 정답 mask와 query를 짝짓는지 본다. 학습하지 않는다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/matcher.py
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/detr.py
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/mask_query.py
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/train.py --check
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/train.py --time-only 30
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/train.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/train.py
book/code/.venv/bin/python book/code/part06/06-10-detection-detr/train.py --ablation fixed --seeds 5
```

## 앞 장에서 복사한 여덟 파일

장끼리 import하지 않으므로 [6.5장 폴더](../06-05-detection-classic/README.md)의 여섯 파일과 [6.6장 폴더](../06-06-detection-evaluation/README.md)의 두 파일을 고치지 않고 복사했다. 두 폴더의 파일이 같은지는 다음 명령으로 본다.

```bash
shasum -a 256 book/code/part06/06-05-detection-classic/{shapes,backbone,boxes,anchors,nms,detector}.py book/code/part06/06-10-detection-detr/{shapes,backbone,boxes,anchors,nms,detector}.py
shasum -a 256 book/code/part06/06-06-detection-evaluation/{match,ap}.py book/code/part06/06-10-detection-detr/{match,ap}.py
```

같은 파일 이름끼리 sha256이 같아야 한다(`shapes.py` `94b3623f…`, `backbone.py` `db917685…`, `boxes.py` `7fef54a7…`, `anchors.py` `1825a514…`, `nms.py` `09a550b4…`, `detector.py` `acc3039e…`, `match.py` `0df580b2…`, `ap.py` `a0cafe9f…`).

같은 환경이면 `train.py --seeds 5`의 (나) 줄이 6.5장 README의 확인 값과 같아야 한다.

| 확인할 줄 | 값 |
|---|---|
| (나) NMS 있음 | AP50 0.8792 · AP75 0.5612 · AP@[.5:.95] 0.5100 |
| (나) 6.5장 §7과 같은 측정 | NMS 후 precision 0.9550 · recall 0.7314 · 예측/이미지 score≥0.05 17.70 |

PyTorch 버전이나 플랫폼이 다르면 값이 다를 수 있으니, 그때는 6.5장 폴더의 `detector.py --seeds 5`를 같은 환경에서 함께 돌려 같은지 본다.

## 측정 설정

설정은 실행 전에 정해 두었다. 입력은 0~1 그대로 넣고(정규화 없음), augmentation은 없다.

- **데이터.** 합성 도형 train 4,000장(데이터 seed 61)으로 학습하고 test 500장(seed 63)으로 잰다. validation(seed 62)은 고르는 것이 없어 쓰지 않는다.
- **matcher.** `(N_q, M)`마다 `itertools.permutations(range(N_q), M)`의 표를 한 번 만들어 두고, 모든 할당의 비용 합 가운데 가장 작은 것(같으면 표의 앞 행)을 고른다. $N_q = 10$, $M \le 6$이라 많아야 151,200가지다.
- **(가) 작은 DETR.** 작은 backbone의 $C_3$ `(B, 128, 8, 8)` → 1×1 convolution → token `(B, 64, 128)` + 학습하는 위치 embedding `nn.Embedding(64, 128)`(encoder 입력에 한 번). encoder는 `nn.TransformerEncoderLayer(128, 4, 256, dropout=0, batch_first=True)` 2층, decoder는 같은 설정의 `nn.TransformerDecoderLayer` 3층이고 layer마다 따로 만든다. decoder 입력은 0에서 시작하고, layer마다 입력에 object query `nn.Embedding(10, 128)`을 더한다. decoder layer 출력마다 같은 LayerNorm과 head(class `Linear(128, 4)`, box 3층 MLP + sigmoid, cxcywh를 64로 나눈 값)를 쓴다. 초기값은 PyTorch 기본값이다.
- **loss.** matching 비용은 $-\hat{p}(\text{정답 class}) + 5 \cdot \text{L1}(\text{cxcywh}) + 2 \cdot (-\text{GIoU})$이고, decoder layer마다 matcher를 다시 돌린다. loss는 layer마다 class cross-entropy(∅ weight 0.1, 기본 reduction의 weighted mean) + 5·L1 + 2·(1 − GIoU)(짝지은 쌍의 합을 batch 정답 수로 나눈다)이고, 세 layer의 합을 쓴다.
- **학습 (가).** AdamW(learning rate 3e-4, weight decay 1e-4), batch 32, 1,500 step(12 epoch), schedule 없음, gradient clipping 최대 norm 0.1.
- **(나) anchor detector.** 6.5장 §7 그대로(600 step).
- **seed.** 모델 seed `s`(5~9)에서 `torch.manual_seed(s)` 바로 뒤에 모델을 만들고, `DataLoader`는 `generator=torch.Generator().manual_seed(s)`, `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다.
- **후처리.** (가)는 layer마다 ∅를 뺀 class 확률의 최댓값을 score, 그 class를 label로 하고 score 0.05 이상만 남긴다. 「NMS 있음」은 class별 NMS(IoU 0.5 초과를 지운다)를 하고 이미지당 상위 100개를 남긴다. (나)는 6.5장 §7의 후처리 그대로다.
- **측정.** AP는 `ap.py`의 COCO 규칙 101점 AP(AP50·AP75·AP@[.5:.95])다. 중복은 이미지마다 score 0.5 이상 예측을 score 내림차순(안정 정렬)으로 놓고, 앞에 있는 같은 class 예측과 IoU가 0.5보다 큰 예측의 수다. 6.5장의 중복(이미 짝지어진 정답을 또 가리킨 예측)과 정의가 다르다.
- **고정 순서 배정(M3).** 이미지마다 정답을 box 중심 x의 오름차순(같으면 원래 순서)으로 놓고 query 0, 1, …에 차례로 배정한다. 나머지 설정은 같고, 시간 때문에 seed 5 하나만 돌린다.

## 시간

Apple M5 Pro CPU(torch thread 6개), Python 3.14, PyTorch 2.11.0에서 `matcher.py`·`detr.py`·`mask_query.py`·`train.py --check`는 각각 몇 초다. `train.py`는 데이터 생성과 target 계산 약 2초, (가) 1,500 step 학습 약 199~218초(133~145 ms/step), (나) 600 step 학습 약 53~59초, 예측과 평가 5초 안쪽으로 seed 하나에 4~5분, 다섯 seed에 약 20분이다. 다른 작업과 함께 돌리면 더 걸린다(같은 기계에서 함께 돌린 한 실행은 (가)가 251초였다). `--ablation fixed --seeds 5`는 약 3분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only 30`으로 step당 시간을 재어 어림한다.
