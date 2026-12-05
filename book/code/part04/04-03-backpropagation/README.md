# 4.3 backpropagation: 예제 코드

[4.3장](../../../part04-deep-learning/04-03-backpropagation.md) §5의 직접 구현을 작은 classification 문제에 써 보는 코드다. PyTorch만 쓰고, 데이터는 코드 안에서 seed로 만드는 합성 데이터다.

| 파일 | 하는 일 |
|---|---|
| `manual_backward.py` | 2차원 점 600개(`torch.randn`)를 원점에서의 거리로 세 class(0.8 미만, 1.4 미만, 그 밖)로 나누고, 앞 400개로 학습하고 뒤 200개로 잰다. 2-16-3 MLP(ReLU, 출력 logit 3개, batch 평균 cross-entropy)의 backward를 tensor 연산으로 짠 `manual_grads`가 (a) float64에서 autograd, 그리고 모든 parameter 원소의 centered difference와 얼마나 다른지, (b) float32에서 autograd와 얼마나 다른지 출력한다. (c) 그 gradient로 parameter를 직접 고친 학습과 autograd + `torch.optim.SGD`(momentum 0) 학습의 끝 train loss, test accuracy, 두 쪽 parameter의 최대 차이를 출력한다 |

저장소 맨 위에서 실행한다.

```bash
book/code/.venv/bin/python book/code/part04/04-03-backpropagation/manual_backward.py
```

설정은 실험 전에 정해 두었다. 데이터는 `torch.manual_seed(0)`, 초기값은 `torch.manual_seed(1)` 뒤 `nn.Linear(2, 16)`·`nn.Linear(16, 3)`의 기본값이다. centered difference는 `eps = 1e-6`으로 parameter 99개를 하나씩 앞뒤로 옮겨, loss를 198번 계산한다. 학습은 float32에서 학습 예제 400개 전부를 한 batch로 써서 learning rate 0.5로 1000 step이다.

데이터와 초기값은 seed를 준 PyTorch 생성기에서만 나오므로 같은 환경이면 출력이 매번 같다. CPU thread 수가 다르면 float32 결과의 끝자리가 달라질 수 있다. Apple M5 Pro CPU(torch thread 6개)에서 몇 초 안에 끝난다.
