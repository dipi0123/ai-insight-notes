# 6.5 object detection I: 예제 코드

[6.5장](../../../part06-computer-vision/06-05-detection-classic.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 box 계산, anchor, NMS와 §7의 작은 detector가 있다. PyTorch만 쓰고(torchvision 없이), 내려받는 데이터와 사전학습한 모델이 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py` | §7 | 6.4장의 합성 도형 생성기를 바이트 그대로 복사한 것(고치지 않는다) |
| `backbone.py` | §7 | 6.4장의 작은 backbone을 바이트 그대로 복사한 것(고치지 않는다) |
| `boxes.py` | §1·§2·§4·§6 | box 표기 변환(xyxy·xywh·cxcywh), pairwise IoU, GIoU, Faster R-CNN 식의 부호화와 풀기. 실행하면 train 정답 box로 왕복 변환 차이, 공식 IoU와 픽셀로 센 IoU의 차이, IoU·GIoU 손 계산, 부호화 왕복 차이를 출력한다 |
| `anchors.py` | §4 | 격자 위 anchor 만들기, IoU로 정답에 배정하기(positive·negative·무시), 거리 1 − IoU의 k-means로 anchor 크기 고르기. 실행하면 본문 §4.2의 384개, train 정답 box의 k-means anchor, 손으로 고른 anchor와의 비교, §7 배정의 positive·negative·무시 수를 출력한다 |
| `nms.py` | §5 | greedy NMS와 class별 NMS. 실행하면 손 계산 예와, 무작위 box 200번에서 정의대로 짠 느린 구현·class마다 따로 돌린 결과와 같은지를 출력한다 |
| `detector.py` | §7 | $C_3$ 위의 one-stage anchor detector를 학습하고 test에서 NMS 전후의 precision·recall, 이미지당 예측 수, 중복 예측 수를 잰다. `--time-only N`은 평가 없이 N step의 시간만 잰다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/boxes.py
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/anchors.py
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/nms.py
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/detector.py --time-only 30
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/detector.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/detector.py
```

## 6.4장에서 복사한 두 파일

`shapes.py`와 `backbone.py`는 [6.4장](../06-04-backbone-neck-head/README.md)의 본 정의를 고치지 않고 복사했다. 장끼리 import하지 않기 때문이다. 두 폴더의 파일이 같은지는 다음 명령으로 본다.

```bash
shasum -a 256 book/code/part06/06-04-backbone-neck-head/{shapes,backbone}.py book/code/part06/06-05-detection-classic/{shapes,backbone}.py
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/shapes.py
book/code/.venv/bin/python book/code/part06/06-05-detection-classic/backbone.py
```

첫 명령은 같은 파일 이름끼리 sha256이 같아야 한다(`shapes.py` `94b3623f…`, `backbone.py` `db917685…`). 나머지 두 명령의 출력은 6.4장 README의 확인 값과 같아야 한다. 데이터 seed 61·62·63·64의 sha256이 `7a533ab2d154064a` · `e4592f7449043d74` · `c6dc7af07606330a` · `21b41803f1d03c31`, seed 0·5로 만든 초기 weight의 sha256이 `5017b9596756aae1` · `98c0566fe27c599c`다. PyTorch 버전이나 플랫폼이 다르면 값이 다를 수 있으니, 그때는 두 폴더의 파일을 같은 환경에서 함께 돌려 같은지 본다.

## 뒤 장이 복사해 쓰는 detector

6.6·6.9·6.10장은 §7의 detector 설정을 그대로 쓴다. `detector.py`는 같은 폴더의 `anchors.py`·`backbone.py`·`boxes.py`·`nms.py`·`shapes.py`를 import하므로, 이 여섯 파일을 함께 고치지 않고 복사한다. 같은 환경이면 `detector.py --seeds 5`의 출력에 다음 줄이 나와야 한다.

| 확인할 줄 | 값 |
|---|---|
| k-means anchor (w, h) | `[(8.0, 8.0), (12.0, 12.0), (19.0, 19.0)]` |
| train 배정 | 이미지당 positive 4.51 · negative 184.42 · 무시 3.07 |
| NMS 후(seed 5) | precision 0.9550 · recall 0.7314 · 예측/이미지 score≥0.05 17.70 |

## 측정 설정

설정은 실행 전에 정해 두었다. 입력은 0~1 그대로 넣고(정규화 없음), augmentation은 없다.

- **데이터.** 합성 도형 train 4,000장(데이터 seed 61)으로 학습하고 test 500장(seed 63)으로 잰다. validation(seed 62)은 고르는 것이 없어 쓰지 않는다.
- **anchor.** train 정답 box 14,004개의 (너비, 높이)에 k-means($k = 3$)를 돌린다. 거리는 1 − IoU이고, IoU는 두 box의 중심을 맞춰 겹쳐 놓고 너비·높이만으로 센다. 초기값은 `torch.Generator().manual_seed(0)`의 `randperm`으로 고른 box 셋, 갱신은 배정된 box의 너비·높이 각각의 중앙값(`torch.median`, 개수가 짝수면 가운데 둘 중 작은 값), 반복은 50번으로 고정하고, 빈 cluster는 이전 값을 둔다. 세 모양을 8×8 격자의 칸마다 칸의 가운데에 놓아 anchor가 192개다.
- **배정.** anchor마다 모든 정답과의 IoU 최대값이 0.5 이상이면 positive, 0.4 미만이면 negative, 그 사이는 무시한다. 정답마다 IoU가 가장 높은 anchor(동점이면 앞 index)는 threshold와 상관없이 그 정답의 positive로 둔다. offset은 Faster R-CNN의 식이고 weight는 (1, 1, 1, 1)이다.
- **모델.** 작은 backbone의 $C_3$ `(B, 128, 8, 8)` → 3×3 convolution(128 → 128) + ReLU → 1×1 convolution(128 → 24). 24는 anchor 3개 × (objectness 1 + class 3 + offset 4)다. 초기값은 PyTorch 기본값이다.
- **loss.** objectness에 sigmoid focal loss($\alpha = 0.25$, $\gamma = 2$, 무시 anchor 제외), positive anchor에 class cross-entropy와 Smooth L1($\beta = 1/9$)을 걸고, 세 합을 각각 batch의 positive 수(0이면 1)로 나눠 더한다.
- **학습.** AdamW(learning rate 0.001, weight decay 기본값 0.01), batch 32, 600 step, schedule 없음. 4,000장 = 125 × 32라 600 step은 4 epoch와 100 step이다. 모델 seed `s`(5~9)에서 `torch.manual_seed(s)` 바로 뒤에 모델을 만들고, `DataLoader`는 `generator=torch.Generator().manual_seed(s)`, `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다.
- **후처리.** anchor마다 class별 점수 σ(objectness) × softmax(class 점수)가 0.05 이상인 (anchor, class) 쌍을 후보로 두고, box를 풀어 [0, 64]로 자른 뒤 class별 NMS(IoU 0.5 초과를 지운다)를 하고 이미지당 상위 100개를 남긴다.
- **측정.** 점수 0.5 이상인 예측을 이미지·class마다 점수 순으로, 같은 class의 아직 짝이 없는 정답 가운데 IoU가 가장 큰 것과 IoU 0.5 이상이면 맞힌 것(TP)으로 짝짓는다. 중복 예측은 맞히지 못한 예측 가운데 같은 class 정답과의 IoU가 0.5 이상인 것, 곧 이미 짝이 지어진 정답을 또 가리킨 예측이다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값이다.

## 시간

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `boxes.py`·`anchors.py`·`nms.py`는 각각 1~3초다. `detector.py`는 데이터 생성과 target 계산 약 2초, 600 step 학습 약 49~51초(약 81~85 ms/step), 예측과 측정 1초 안쪽으로 seed 하나에 약 1분, 다섯 seed에 약 5분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only 30`으로 step당 시간을 재어 어림한다.
