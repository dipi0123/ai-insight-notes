# 6.6 detection 평가: 예제 코드

[6.6장](../../../part06-computer-vision/06-06-detection-evaluation.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 예측과 정답의 matching, AP 계산, 좌표 jitter, 오류 분해와, 6.5장 detector를 다시 학습해 재는 측정이 있다. PyTorch만 쓰고(torchvision·pycocotools 없이), 내려받는 데이터와 사전학습한 모델이 없다. COCO 평가 코드(cocoapi의 `cocoeval.py`)는 규칙의 출처로만 쓰고, 같은 규칙을 직접 짜서 손 계산과 맞춘다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py`·`backbone.py`·`boxes.py`·`anchors.py`·`nms.py`·`detector.py` | §4~§6 | 6.5장 폴더의 여섯 파일을 바이트 그대로 복사한 것(고치지 않는다). `detector.py`가 나머지 다섯을 import한다 |
| `match.py` | §1 | COCO 규칙(`cocoeval.py` evaluateImg)과 VOC 평가 코드를 옮긴 규칙의 matching. 실행하면 본문 §1의 손 계산 둘과, `cocoeval.py`의 이중 반복문을 줄 그대로 옮긴 느린 구현과 무작위 200개 사례에서 같은지를 출력한다 |
| `ap.py` | §3·§4 | 누적 precision·recall, 포락선, COCO 101점·VOC07 11점·VOC all-point·3.8장 식의 AP, class·IoU threshold별 AP 표. 실행하면 손 계산 넷(§3의 목록, 확인 문제 1, 동점, recall 위치)과, 정의대로 센 느린 구현과의 차이를 출력한다 |
| `jitter.py` | §2 | test 정답의 좌표를 정수 픽셀만큼 흔든 예측으로 AP50·AP75·AP@[.5:.95]를 잰다. 같은 jitter를 정답 쪽에 건 경우도 잰다 |
| `errors.py` | §6 | IoU 0.5의 matching 뒤 FP를 중복·위치·class 혼동·배경으로 나누고, 한 종류를 지울 때 AP50이 오르는 양을 잰다. 실행하면 본문 §6의 손 계산 예를 출력한다 |
| `evaluate.py` | §4~§6 | `detector.py`로 6.5장 §7의 detector를 다시 학습하고, 6.5장과 같은 측정 줄과 이 장의 AP·F1·bootstrap·오류 분해를 출력한다. `--time-only N`은 N step만 학습하고 시간만 잰다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/match.py
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/ap.py
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/errors.py
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/jitter.py
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/evaluate.py --time-only 30
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/evaluate.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-06-detection-evaluation/evaluate.py
```

## 6.5장에서 복사한 여섯 파일

장끼리 import하지 않으므로 [6.5장 폴더](../06-05-detection-classic/README.md)의 여섯 파일을 고치지 않고 복사했다. 두 폴더의 파일이 같은지는 다음 명령으로 본다.

```bash
cd book/code/part06
for f in shapes backbone boxes anchors nms detector; do shasum -a 256 06-05-detection-classic/$f.py 06-06-detection-evaluation/$f.py; done
```

같은 파일 이름끼리 sha256이 같아야 한다(`shapes.py` `94b3623f…`, `backbone.py` `db917685…`, `boxes.py` `7fef54a7…`, `anchors.py` `1825a514…`, `nms.py` `09a550b4…`, `detector.py` `acc3039e…`). 같은 환경이면 `evaluate.py --seeds 5`의 출력에 6.5장 README의 확인 값과 같은 다음 줄이 나와야 한다.

| 확인할 줄 | 값 |
|---|---|
| k-means anchor (w, h) | `[(8.0, 8.0), (12.0, 12.0), (19.0, 19.0)]` |
| train 배정 | 이미지당 positive 4.51 · negative 184.42 · 무시 3.07 |
| NMS 후(seed 5) | precision 0.9550 · recall 0.7314 · 예측/이미지 score≥0.05 17.70 |

## 측정 설정

설정은 실행 전에 정해 두었다. 데이터와 detector는 6.5장 §7과 같다.

- **데이터.** 합성 도형 train 4,000장(데이터 seed 61)으로 학습하고, validation 500장(seed 62)은 §5의 배포 threshold를 고르는 데만 쓰고, test 500장(seed 63)으로 잰다.
- **detector.** `detector.py`의 `train`·`predict`를 그대로 부른다. 600 step, 모델 seed 5~9를 seed마다 새 프로세스로 돌린다. 후처리는 score 0.05 이상, class별 NMS 0.5, 이미지당 100개다.
- **matching.** (이미지, class)마다 예측을 score 내림차순으로 안정 정렬하고 상위 100개(`maxDet`)를 남긴다. IoU threshold마다 따로, 예측을 차례로 보며 아직 matching되지 않은 정답 가운데 IoU가 threshold 이상이면서 가장 큰 정답과 맞춘다(같은 IoU면 뒤 정답). IoU는 float64, 넓이에 +1을 하지 않는다. 합성 도형에는 crowd·ignore 정답이 없다.
- **threshold 값.** IoU threshold는 `np.linspace(.5, 0.95, 10)`, recall threshold는 `np.linspace(0, 1, 101)`로 `cocoeval.py`와 같은 float 값을 쓴다.
- **AP.** class마다 모든 이미지의 예측을 이미지 순서로 이어 붙여 score 내림차순으로 안정 정렬하고, 누적 TP·FP로 recall(분모는 정답 수)과 precision을 만든다. 포락선을 recall threshold 101곳에서 읽어 평균한 것이 그 class·그 IoU threshold의 AP이고, 정답이 없는 class는 평균에서 뺀다. AP50·AP75는 IoU 0.5·0.75의 class 평균, AP@[.5:.95]는 10개 threshold와 class의 평균이다.
- **F1.** IoU 0.5에서 class를 모두 합친 TP·FP·FN으로 센다. validation에서 F1이 가장 큰 score threshold를 고르고(같은 F1이면 큰 threshold) test에서 잰다.
- **bootstrap.** test 이미지 500장을 복원 추출로 1,000번 다시 뽑고(`torch.Generator().manual_seed(0)`), AP의 2.5·97.5% 분위를 낸다.
- **오류 분해.** IoU 0.5의 matching 뒤 FP를 차례로 중복(같은 class 정답과 IoU 0.5 이상), 위치(같은 class 정답과 IoU 0.1 이상 0.5 미만), class 혼동(다른 class 정답과 IoU 0.1 이상), 배경으로 나눈다. 중복을 위치 오류에서 떼는 것은 이 책의 분류다.
- **jitter.** test 정답의 네 좌표마다 독립으로 정수 U{−d, …, d}를 더한 예측(d = 0~3, 너비·높이는 1 이상), score는 U(0, 1), 난수 seed 5~9.
- 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값이다.

## 시간

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `match.py`·`ap.py`·`errors.py`는 각각 1초 안쪽이고 `jitter.py`는 약 8초다. `evaluate.py`는 seed 하나에 학습 600 step이 58~62초(step당 97~104 ms), 데이터 생성·예측·평가가 약 12초다. 다섯 seed는 약 6분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only 30`으로 step당 시간을 재어 어림한다.
