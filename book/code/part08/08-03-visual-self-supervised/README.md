# 8.3 시각 self-supervised pre-training: 예제 코드

[8.3장](../../../part08-pretraining/08-03-visual-self-supervised.md)의 코드다. 본문의 짧은 코드 블록은 장 안에 있고, 이 폴더에는 §6의 MNIST 실험이 있다. SimCLR, positive만 쓰는 loss, DINO와 centering을 뺀 DINO, MAE를 직접 짜서 학습하고, 무작위 encoder와 처음부터의 supervised 학습과 함께 linear probe·k-NN으로 잰다. PyTorch만 쓰고 MNIST는 Hugging Face datasets로 읽는다. 사전학습한 모델은 쓰지 않는다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `data.py` | §6.1 | MNIST를 `(N, 1, 28, 28)`, 0~1로 읽고, probe에 쓸 label을 class마다 n장씩 seed로 고른다 |
| `augment.py` | §1.2 | 두 view를 만드는 무작위 affine(회전 ±20°, 크기 0.8~1.2배, 이동 이미지 폭의 ±10%)과 50% 확률의 noise. 난수는 CPU 생성기에서 뽑는다 |
| `encoders.py` | §3.1·§4.5 | CNN encoder(Conv 32-64-128, BN, ReLU, global average pooling → 128), projector·head용 MLP, `vit.py`의 `patch`·`pos`·`encoder`만 쓰는 `PatchEncoder` |
| `vit.py` | §4.5 | [6.3장 코드](../../part06/06-03-vit-swin/README.md)의 `vit.py`를 바꾸지 않고 복사한 것 |
| `two_views.py` | §2·§3·§5 | 조건 (나) SimCLR(InfoNCE, $\tau = 0.2$), (다) positive만, (라) DINO($\tau_s = 0.1$, $\tau_t = 0.04$, $\lambda = 0.996$, $m = 0.9$), (마) centering 없는 DINO의 학습 |
| `mae.py` | §4 | 조건 (바) MAE. 49 patch에서 `int(49 * 0.25)` = 12개만 encoder에 넣고, decoder가 mask token과 position embedding으로 49자리를 채워 가린 patch의 pixel MSE를 줄인다 |
| `supervised.py` | §6.1 | 조건 (아). label 10·100개/class만으로 같은 CNN과 linear layer를 처음부터 학습하고 test accuracy를 잰다 |
| `probe.py` | §6.1 | k-NN($k = 20$, cosine, 다수결), 8.1장과 같은 linear probe, 출력의 collapse 지표(ℓ2 정규화 뒤 차원별 standard deviation의 평균) |
| `run.py` | §6 | 여덟 조건을 seed 5~9로 돌리고 가설 H1~H3을 판정한다. `--json 파일`로 결과를 쓰고, `--time-only`로 평가 없이 step당 시간만 잰다 |
| `make_svg.py` | §6.2 | `run.py --json`의 값으로 `08-03-label-probe.svg`를 쓴다(matplotlib 없이) |

저장소 맨 위에서 실행한다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part08/08-03-visual-self-supervised/run.py --json /tmp/ssl.json
book/code/.venv/bin/python book/code/part08/08-03-visual-self-supervised/make_svg.py /tmp/ssl.json /tmp
```

**준비물.** Apple Silicon의 MPS에서 돈다. MPS가 없으면 `--device cpu`로 돌지만 훨씬 오래 걸린다. 전체를 돌리기 전에 SimCLR 200 step과 probe를 seed 하나로 먼저 확인한다. 이 명령은 약 20초 걸렸다.

```bash
HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part08/08-03-visual-self-supervised/run.py --seeds 5 --only simclr --steps 200
```

다섯 seed 전체는 두 번의 실행에서 각각 1,449초와 1,202초(약 24분과 20분) 걸렸다. 그동안 다른 무거운 작업이 함께 돌았다. seed 하나에 조건별로 SimCLR·positive만·DINO·centering 없는 DINO가 각각 약 40초, MAE가 약 95초, 처음부터 supervised가 약 20초, 무작위 encoder 둘이 각각 약 5초였다. 프로세스의 최대 메모리(`ru_maxrss`)는 1.66GB, MPS driver가 잡은 메모리는 1.35GB였다(1GB = $2^{30}$ byte). 느린 기계에서는 먼저 `--time-only`로 step당 시간을 재어 어림한다.

**vit.py.** 6.3장의 파일과 같은지 sha256으로 대조한다. 두 줄이 같은 값 `4a7724edc455998636dd1f06e38479d4673e88bd2845f4bb207d440af02de6a0`이어야 한다.

```bash
shasum -a 256 book/code/part06/06-03-vit-swin/vit.py book/code/part08/08-03-visual-self-supervised/vit.py
```

`encoders.py`는 `ViT(size=28, patch=4, D=64, depth=4, n_h=4)`를 만든 뒤 `patch`·`pos`·`encoder`만 남긴다. `pos`는 class token 자리(0행)를 빼고 patch 자리 1~49행만 더하고, feature는 encoder의 마지막 LayerNorm 뒤 patch token 49개의 평균이다.

**데이터.** `data.py`는 `ylecun/mnist`를 revision `77f3279092a1c1579b2250db8eafed0ad422088c`로 읽는다([4.11장](../../../part04-deep-learning/04-11-build-training-loop.md)·[6.3장](../../../part06-computer-vision/06-03-vit-swin.md)과 같다). 처음 실행할 때 Hugging Face Hub에서 Parquet 파일(약 18MB)을 받아 `~/.cache/huggingface`에 캐시하고, 그 뒤로는 `HF_HUB_OFFLINE=1`을 붙이면 캐시만 읽는다. self-supervised 학습은 train 60,000장을 label 없이 쓰고, label은 probe와 처음부터의 supervised 학습에서만 쓴다. 평가는 test 10,000장 전부다. MNIST는 Hugging Face의 dataset card가 라이선스를 MIT로 표시한다. 원 배포처의 이용 조건은 확인하지 못했다.

**설정.** 값은 실행 전에 정해 두었다. AdamW(learning rate $10^{-3}$, weight decay $10^{-4}$, MAE는 0.05), batch 256, 1,000 step(MAE 2,000, supervised 500)이다. batch는 step마다 train에서 복원 추출한다. 학습과 feature 계산은 MPS float32이고, k-NN과 linear probe는 CPU에서 한다. seed가 초기값, batch, augmentation, mask, probe label 고르기, probe 초기값을 정한다. 가설의 문턱은 본 실행 전 seed 0의 시험 실행에서 정했고, 확인 실행은 seed 5~9만 쓴다.

**재현.** Apple M5 Pro, Python 3.14.6, PyTorch 2.11.0, datasets 5.2.0에서 `run.py`를 새 프로세스로 두 번 돌려, 「시간」과 「최대 메모리」로 시작하는 줄을 빼면 출력이 같았고 `--json` 파일도 같았다. CPU나 다른 기계, 다른 라이브러리 버전에서는 정확도와 standard deviation의 마지막 자리가 다를 수 있다. 결과 파일·weight·checkpoint는 저장하지 않는다.
