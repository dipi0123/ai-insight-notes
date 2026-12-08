# 6.4 backbone·neck·head: 예제 코드

[6.4장](../../../part06-computer-vision/06-04-backbone-neck-head.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 6부가 함께 쓰는 합성 도형 데이터와 작은 backbone의 본 정의, head 교체 측정, FPN과 조립이 있다. PyTorch와 Pillow만 쓰고, 내려받는 데이터와 사전학습한 모델이 없다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `shapes.py` | §2.4 | 합성 도형 생성 함수 `make_shapes(n, seed, num_objects=None)`. 64×64 컬러 이미지와 이미지마다 box·label·mask·semantic map·panoptic map을 낸다. 실행하면 데이터 seed 61·62·63·64의 sha256과 통계, 생성 시간을 출력한다 |
| `backbone.py` | §2.2·§2.3 | 작은 backbone `SmallBackbone`(C0~C4, 614,928개). 실행하면 stage별 shape, parameter 수(손 계산과 `numel`), receptive field(식과 gradient로 잰 값), seed 0·5로 만든 초기 weight의 sha256을 출력한다 |
| `frozen_head.py` | §3.4·§3.5 | 사전 과제(물체 하나짜리 3 class 분류)로 backbone을 학습하고, 고정한 backbone 위에 segmentation head만 학습하는 조건 (가)·(나)·(나′)를 처음부터 끝까지 학습하는 (다)와 비교한다. (나′)는 무작위 backbone의 BN running 통계만 새 과제 train 이미지로 다시 센 뒤 고정한다. `--swap`을 주면 (다)의 backbone을 고정하고 분류 head를 새로 다는 (라)와 무작위 backbone 위의 (마)를 잰다. `--time-only`는 평가 없이 step당 시간만 잰다 |
| `fpn.py` | §4·§5 | C2~C4 위의 FPN(d = 64), 2배 nearest upsampling 네 방법의 대조, backbone + FPN + 공유 head의 부품별 parameter와 출력 shape, 합성 도형의 물체 크기와 level별 stride의 비 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part06/06-04-backbone-neck-head/shapes.py
book/code/.venv/bin/python book/code/part06/06-04-backbone-neck-head/backbone.py
book/code/.venv/bin/python book/code/part06/06-04-backbone-neck-head/fpn.py
book/code/.venv/bin/python book/code/part06/06-04-backbone-neck-head/frozen_head.py --seeds 5
book/code/.venv/bin/python book/code/part06/06-04-backbone-neck-head/frozen_head.py
book/code/.venv/bin/python book/code/part06/06-04-backbone-neck-head/frozen_head.py --swap
```

## 뒤 장이 복사해 쓰는 두 파일

6.5~6.10장은 `shapes.py`와 `backbone.py`를 고치지 않고 자기 폴더에 복사해 쓴다. 장끼리 import하지 않기 때문이다. 복사한 파일이 이 폴더와 같은지는 실행 출력으로 확인한다. 같은 환경이면 다음 값이 나와야 한다.

| 명령 | 확인할 줄 | 값 |
|---|---|---|
| `shapes.py` | train seed 61 · validation seed 62 · test seed 63 · 사전 과제 seed 64의 sha256 | `7a533ab2d154064a` · `e4592f7449043d74` · `c6dc7af07606330a` · `21b41803f1d03c31` |
| `backbone.py` | seed 0 · seed 5로 만든 초기 weight의 sha256 | `5017b9596756aae1` · `98c0566fe27c599c` |

sha256은 images·semantic·panoptic tensor와 이미지마다의 box·label·mask를 이어 붙인 바이트(`shapes.py`), 또는 `torch.manual_seed(seed)` 바로 뒤에 만든 backbone의 `state_dict`(`backbone.py`)로 계산한 값의 앞 16자리다. PyTorch 버전이나 플랫폼이 다르면 난수 생성의 구현이 달라 값이 다를 수 있다. 그때는 두 폴더의 파일을 같은 환경에서 함께 돌려 값이 같은지 본다.

생성 규칙은 [6.4장 §2.4](../../../part06-computer-vision/06-04-backbone-neck-head.md#24-이-부의-데이터-합성-도형)의 표가 정본이다. 이미지마다 난수를 뽑는 순서는 배경색 → 기울기 방향 → 물체 수 → (시도마다 class → r → 중심 x → 중심 y → 물체색) → noise이고, 시도는 60번까지다. 물체색은 배경 기본색과 채널 평균 절대 차가 0.25 이상일 때까지 최대 10번 뽑고, 모두 못 미치면 마지막 값을 쓴다. 데이터 seed는 train 61, validation 62, test 63, 6.4장의 사전 과제(물체 하나) 64이고, `frozen_head.py --swap`의 물체 하나짜리 test만 65를 쓴다.

## 측정 설정

설정은 실행 전에 정해 두었다. 입력은 0~1 그대로 넣고(정규화 없음), augmentation은 없다. 모든 학습이 AdamW(learning rate 0.001, weight decay 기본값 0.01), batch 32이고 learning rate schedule이 없다. 사전 과제는 2,000 step(16 epoch), 그 밖의 학습은 600 step이다. 4,000장 = 125 × 32라 600 step은 4 epoch와 100 step이다. 사전 과제의 step 수는 시험 seed 0·1로 사전 과제 train accuracy가 0.9 이상에 닿는 값을 골랐다. 고정은 `backbone.requires_grad_(False)`와 `backbone.eval()`이다. optimizer에는 head만 넣고, BN은 저장된 통계를 쓴다. 고정한 backbone의 C3는 바뀌지 않으므로 train 4,000장에 대해 한 번 계산해 두고, 같은 batch 순서로 head만 학습한다. (나′)의 BN 통계 다시 세기는 BN마다 `reset_running_stats()`와 `momentum=None`(모든 batch 통계의 단순 평균)을 둔 뒤 train 4,000장을 32장씩 train mode·`no_grad`로 한 번 forward하고 eval mode로 돌린다.

모델 seed `s`(5~9)에서 사전 과제 학습과 (나)·(나′)·(다)·(마)의 backbone은 `torch.manual_seed(s)` 바로 뒤에 만들어 초기값이 같다. 새 segmentation head는 `torch.manual_seed(100 + s)` 뒤에 만들고 batch 순서도 `100 + s`로 정해 네 조건이 같고, `--swap`의 분류 head는 `200 + s`를 쓴다. `DataLoader`는 `generator`로 순서를 정하고 `num_workers=0`이다. 그래서 같은 환경이면 「시간」으로 시작하는 줄을 빼고 출력이 매번 같다. PyTorch 버전, 플랫폼, CPU thread 수가 다르면 끝자리가 달라질 수 있다. 평균 ± standard deviation의 standard deviation은 seed 수 − 1로 나눈 값(`statistics.stdev`)이다.

mIoU는 test 500장의 모든 픽셀로 4 × 4 confusion matrix를 쌓아(누적) class(배경, 정사각형, 원, 삼각형)마다 IoU를 구한 뒤 평균한 값이다. 배경도 평균에 들어간다. 6.7·6.8장의 측정은 주로 배경을 뺀 물체 3 class로 평균하므로 이 값과 나란히 놓지 않는다.

## 시간

Apple M5 Pro CPU(torch thread 6개), Python 3.14.6, PyTorch 2.11.0, Pillow 13.0.0에서 `shapes.py`·`backbone.py`·`fpn.py`는 각각 수 초, `frozen_head.py`는 seed 하나에 약 3분 40초(사전 과제 약 150초, 고정 head 셋 약 5초씩, BN 통계 다시 세기 약 5초, 전체 학습 약 44초, 데이터 생성과 평가 포함), 다섯 seed에 약 18분 반이다(다른 작업과 CPU를 나눠 쓰며 잰 값). `--swap`은 seed 하나에 약 1분 30초, 다섯 seed에 약 7분이다. 느린 노트북에서는 몇 배 더 걸릴 수 있으니 먼저 `--time-only`로 step당 시간을 재어 어림한다.
