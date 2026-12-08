# 6.9 label: 예제 코드

[6.9장](../../../part06-computer-vision/06-09-labels.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 box·polygon·mask 사이의 변환, COCO 꼴 JSON 쓰고 읽기, 평가 label에 오류를 심는 측정, 학습 label에 오류를 심고 6.5장 detector를 다시 학습하는 측정이 있다. PyTorch만 쓰고(torchvision·pycocotools 없이), 내려받는 데이터와 사전학습한 모델이 없다. cocoapi의 `mask.py`·`maskApi.c`·`coco.py`는 형식의 출처로만 쓰고, 같은 약속을 직접 짜서 손 계산과 맞춘다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py`·`backbone.py`·`boxes.py`·`anchors.py`·`nms.py`·`detector.py` | §4·§5 | 6.5장 폴더의 여섯 파일을 바이트 그대로 복사한 것(고치지 않는다) |
| `match.py`·`ap.py` | §4·§5 | 6.6장 폴더의 두 파일을 바이트 그대로 복사한 것(고치지 않는다). COCO 규칙의 matching과 101점 AP |
| `formats.py` | §1 | polygon → mask(픽셀 중심의 even-odd 규칙), mask → box, shoelace 넓이. 실행하면 손 계산, 생성 규칙의 정사각형·삼각형과의 대조, 원의 polygon 근사, train mask → box 대조를 출력한다 |
| `coco_io.py` | §2 | 합성 도형 test 500장을 COCO 꼴 JSON(segmentation은 압축하지 않은 RLE)으로 쓰고 다시 읽는다. 실행하면 RLE 손 계산, 왕복 비교, 연속하지 않은 category id, area와 bbox 넓이를 출력한다 |
| `eval_noise.py` | §4 | test 정답을 그대로 예측으로 내고 평가 label에만 오류(빠뜨리기·class 바꾸기·두 번 적기)를 심어 AP를 잰다. 가설 H1의 판정도 출력한다 |
| `train_noise.py` | §5 | 6.5장 §7의 detector를 학습 label만 바꿔(깨끗한 label·빠뜨리기 30%·box 흔들기 ±3) 학습하고 깨끗한 test label로 잰다. `--time-only N`은 N step만 학습하고 시간만 잰다 |
| `make_svg.py` | §1·§4·§5 | 장의 그림 셋(`06-09-formats.svg`·`06-09-eval-noise.svg`·`06-09-train-noise.svg`)을 만든다 |

저장소 맨 위에서 실행한다.

```bash
D=book/code/part06/06-09-labels
book/code/.venv/bin/python $D/formats.py
book/code/.venv/bin/python $D/coco_io.py
book/code/.venv/bin/python $D/eval_noise.py --json /tmp/eval.json
book/code/.venv/bin/python $D/train_noise.py --time-only 30
book/code/.venv/bin/python $D/train_noise.py --seeds 5 --json /tmp/train_seed5.json
book/code/.venv/bin/python $D/train_noise.py
book/code/.venv/bin/python $D/make_svg.py --eval /tmp/eval.json --train /tmp/train_seed5.json --out /tmp/figs
```

`make_svg.py --train`에는 seed마다의 JSON을 여러 개 줄 수 있다. 장의 그림은 seed 5~9를 각각 새 프로세스로 돌린 다섯 JSON으로 만들었다.

## 6.5장·6.6장에서 복사한 여덟 파일

장끼리 import하지 않으므로 [6.5장 폴더](../06-05-detection-classic/README.md)의 여섯 파일과 [6.6장 폴더](../06-06-detection-evaluation/README.md)의 두 파일을 고치지 않고 복사했다. 파일이 같은지는 다음 명령으로 본다.

```bash
cd book/code/part06
for f in shapes backbone boxes anchors nms detector; do shasum -a 256 06-05-detection-classic/$f.py 06-09-labels/$f.py; done
for f in match ap; do shasum -a 256 06-06-detection-evaluation/$f.py 06-09-labels/$f.py; done
```

같은 파일 이름끼리 sha256이 같아야 한다(`shapes.py` `94b3623f…`, `backbone.py` `db917685…`, `boxes.py` `7fef54a7…`, `anchors.py` `1825a514…`, `nms.py` `09a550b4…`, `detector.py` `acc3039e…`, `match.py` `0df580b4…`, `ap.py` `a0cafe9f…`). 같은 환경이면 `train_noise.py --seeds 5`의 「깨끗한 label」 조건에 6.5장·6.6장 README의 확인 값과 같은 다음 줄이 나와야 한다.

| 확인할 줄 | 값 |
|---|---|
| anchor (w, h) | `[(8.0, 8.0), (12.0, 12.0), (19.0, 19.0)]` |
| train 배정 | 이미지당 positive 4.51 · negative 184.42 · 무시 3.07 |
| NMS 후(seed 5) | AP50 0.8792 · AP75 0.5612 · AP@[.5:.95] 0.5100 |
| score ≥ 0.5(seed 5) | precision 0.9550 · recall 0.7314 · score≥0.05 17.70 |

## 측정 설정

설정은 실행 전에 정해 두었다. 데이터와 detector는 6.5장 §7과 같다.

- **데이터.** 합성 도형 train 4,000장(데이터 seed 61, 정답 14,004개)과 test 500장(seed 63, 정답 1,828개)을 쓴다.
- **§1 대조.** 정사각형·삼각형은 생성 규칙의 꼭짓점을 polygon으로 보고 5,000개씩 무작위로 뽑아(`torch.Generator().manual_seed(0)`) `shapes.py`의 mask와 픽셀 단위로 비교한다. 원은 꼭짓점 8·16·32·64개의 정다각형으로 근사해 mask IoU를 잰다.
- **§2 RLE.** cocoapi의 약속대로 mask를 column 순서로 펴고 0의 run부터 적는다. JSON에는 압축하지 않은 `counts` 목록을 쓴다. category id는 (1, 2, 3)과 연속하지 않는 (1, 5, 9) 두 경우로 왕복한다.
- **§4 평가 label 오류.** test 정답의 box·class를 그대로 예측으로 내고 score는 U(0, 1)로 뽑는다. 오류 비율 r = 0, 0.1, 0.2, 0.3에서 정답 n = round(r × 1,828)개에 오류를 심는다. 난수 seed 5~9, 조건마다 같은 seed로 score → 순열 → 바꿀 class 순서로 뽑는다. AP는 `ap.py`의 COCO 101점 AP다. 가설 H1(빠뜨리기의 AP50과 1 − n/1,828의 차이가 seed마다 0.02 이하)은 실행 전에 적어 두었다.
- **§5 학습 label 오류.** `detector.py`의 `train`·`predict`를 그대로 부른다. 600 step, 모델 seed 5~9를 seed마다 새 프로세스로 돌리고, 오류를 고르는 난수도 `torch.Generator().manual_seed(모델 seed)`로 뽑는다. 빠뜨리기는 train 정답 14,004개 가운데 4,201개를 지우고, box 흔들기는 네 좌표마다 정수 U{−3, …, 3}을 더한다(너비·높이는 1 이상, class는 그대로). anchor는 세 조건 모두 깨끗한 train label의 k-means anchor로 고정한다. 오류 label로 k-means를 돌렸다면 나왔을 anchor는 출력만 한다. 후처리는 score 0.05 이상, class별 NMS 0.5, 이미지당 100개다.
- 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값이다.

## 시간

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0에서 `formats.py`는 약 5초, `coco_io.py`는 1초 안쪽, `eval_noise.py`는 약 13초, `make_svg.py`는 1초 안쪽이다. `train_noise.py`는 조건 하나의 학습 600 step이 대개 55~67초(step당 92~112 ms)였고, 다른 작업과 겹친 한 번은 87초(145 ms)였다. 데이터 생성·예측·평가가 조건마다 몇 초 더 든다. seed 하나(세 조건)는 약 3분, 다섯 seed는 약 16분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only 30`으로 step당 시간을 재어 어림한다.
