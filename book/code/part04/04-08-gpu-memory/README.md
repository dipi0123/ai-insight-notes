# 4.8 GPU 메모리와 학습 자원: 예제 코드

[4.8장](../../../part04-deep-learning/04-08-gpu-memory.md)의 측정 코드다. PyTorch만 쓰고, 데이터는 코드 안에서 seed로 만드는 합성 데이터다. CUDA 없이 돈다.

| 파일 | 장의 절 | 하는 일 |
|---|---|---|
| `measure_memory.py` | §3.2, §5.2, §7.3, 그림 | hidden block 8개(각 `Linear(512, 512)` + ReLU)와 output `Linear(512, 10)`인 MLP를 batch 256으로 한 step 돌려, float32·bfloat16 autocast(CPU)·activation checkpointing(구간 2·4 block)·autocast + checkpointing에서 weight·gradient·Adam 상태·저장한 tensor의 바이트를 센다. float32에서 batch 16·64·256·1024와 구간 크기 1·2·4·8의 저장 바이트도 잰다 |
| `mps_memory.py` | §4.3 | MPS가 있으면 같은 모델을 MPS로 옮겨 Adam으로 2 step 돌며, 단계마다 `torch.mps.current_allocated_memory()`를 읽는다. MPS가 없으면 그렇다고 출력하고 끝낸다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-08-gpu-memory/measure_memory.py
book/code/.venv/bin/python book/code/part04/04-08-gpu-memory/measure_memory.py --time --json mem.json
book/code/.venv/bin/python book/code/part04/04-08-gpu-memory/mps_memory.py
```

`--time`을 주면 checkpointing의 재계산 시간도 잰다(forward·loss·backward 한 번, warm-up 5번 뒤 30번의 중앙값). `--json 파일`을 주면 장의 그림에 쓴 값(조건마다 항목별 바이트)을 그 파일에 쓴다.

바이트를 세는 법은 다음과 같다. weight·gradient·optimizer 상태는 tensor마다 `numel() * element_size()`를 더한다. 저장한 tensor는 `torch.autograd.graph.saved_tensors_hooks`로 forward(와 loss) 동안 모아, 같은 storage는 한 번만 세고 parameter의 storage는 뺀다. autocast가 만든 weight의 bfloat16 사본(grad_fn을 따라가면 parameter에 닿는 저장 tensor)은 activation과 따로 센다. 이 방법은 문서가 정한 절차가 아니라 장에서 짠 측정이고, CPU에서 센 합은 step 중 최고점의 하한이다. 연산 중의 임시 값, allocator가 잡아 두는 몫, backward 중 재계산하는 값이 빠진다.

설정은 측정 전에 정해 두었다. 시간 줄을 빼면 같은 환경에서 출력이 매번 같다. 시간은 기계와 그때의 부하에 따라 달라지고, CPU thread 수가 다르면 시간 말고도 끝자리가 달라질 수 있다. MPS의 값은 기계와 macOS·PyTorch 버전에 따라 다르다. Apple M5 Pro CPU(torch thread 6개), Python 3.14, PyTorch 2.11.0에서 두 스크립트 모두 몇 초 안에 끝난다.
