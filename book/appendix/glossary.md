# 용어집

본문에서 쓰는 용어 표기의 정본이다. 이 책은 기술 용어를 영어 원어로 쓰고, 장마다 처음 나올 때 한국어 번역어를 괄호에 단다. 한 줄 정의만 두고 자세한 설명은 「본 장」으로 간다. 링크가 없는 장 번호는 아직 실리지 않은 장이다.

- **표기**는 본문에서 쓰는 형태 그대로다. 하이픈과 띄어쓰기도 같다. 대소문자를 가리지 않고 알파벳순으로 둔다.
- **풀이·다른 이름**은 약어의 풀이, 또는 같은 뜻으로 쓰는 다른 영어 이름이다.
- **한국어**는 본문에서 처음 나올 때 괄호에 다는 번역어다. 자리 잡은 번역어가 없으면 —로 둔다.
- **분류**는 그 용어가 어느 종류의 이름인지 나타낸다: 분야 · 구조 · 과제 · 방식 · 학습신호 · 규모·활용 · 학습과정 · 평가 · 데이터 · 수학 · 시스템. 분야·구조·과제·방식·규모·활용은 [1.2장](../part01-big-picture/01-02-naming-axes.md)에서 모델 이름을 읽는 축과 같다. 1.2장의 학습 축은 [1.4장](../part01-big-picture/01-04-training-methods-map.md)의 다섯 축으로 더 나뉘는데, 신호 축의 이름은 학습신호로, 나머지 네 축(단계·바꾸는 범위·가르치는 쪽·데이터가 들어오는 방식)의 이름은 학습과정으로 분류한다.
- **본 장**은 그 용어를 정의하고 설명하는 장이다. 지나가며 쓰는 장은 올리지 않는다.

## A–Z

| 표기 | 풀이·다른 이름 | 한국어 | 분류 | 한 줄 정의 | 본 장 |
|---|---|---|---|---|---|
| 0-1 loss | — | 0-1 손실 | 수학 | 맞히면 0, 틀리면 1을 주는 loss. expectation이 error rate이고, 직접 최소화하기 어려워 classification은 대신 다루기 쉬운 loss를 줄인다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| 1×1 convolution | — | — | 구조 | kernel이 1×1인 convolution. 위치마다 입력 channel을 섞는 같은 linear layer를 거는 것과 같아, receptive field를 넓히지 않고 channel 수를 바꾼다. parameter는 C_out·C_in + C_out개다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| accelerator | — | 가속기 | 시스템 | neural network의 계산처럼 특정 종류의 계산을 범용 CPU보다 빠르게 하도록 쓰는 하드웨어. 예: GPU, TPU | [1.6](../part01-big-picture/01-06-industry-stack.md) |
| accuracy | — | 정확도 | 평가 | 전체 예측 가운데 맞힌 예측의 비율 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md), [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| action | — | 행동 | 학습신호 | reinforcement learning에서 모델이 내놓는 행동. language model에서는 생성한 답이 action이다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.1 |
| activation | — | — | 구조 | forward pass 중에 layer가 내놓는 중간 결과값. 학습에서는 backward 계산에 쓰려고 저장해 둔다. activation function과 다른 말이다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md), [4.2](../part04-deep-learning/04-02-neurons-mlp.md), [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| activation checkpointing | gradient checkpointing, activation recomputation | — | 시스템 | forward에서 activation을 일부(구간의 입력)만 저장하고, backward에서 필요한 구간의 forward를 다시 계산하는 방법. activation 메모리를 줄이는 대신 계산 시간이 는다 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| activation function | — | 활성화 함수 | 구조 | layer에서 weight를 곱하고 bias를 더한 결과에 이어서 거치는, 정해진 비선형 함수 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| active learning | — | 능동 학습 | 학습과정 | 모델이 label이 가장 도움이 될 데이터를 골라 label을 요청하며 배우는 방식 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| AdaGrad | — | — | 학습과정 | parameter마다 지난 gradient 제곱을 모두 더한 값의 제곱근으로 learning rate를 나누는 optimizer. 누적이 계속 커져 learning rate가 일찍, 많이 줄 수 있다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| Adam | adaptive moment estimation | — | 학습과정 | gradient의 exponential moving average(1차 moment)를 gradient 제곱의 exponential moving average(2차 moment)의 제곱근으로 나눠 parameter마다 걸음을 정하는 optimizer. 0에서 시작한 두 평균은 bias correction으로 보정한다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| AdamW | — | — | 학습과정 | Adam에서 weight decay를 gradient에 더하지 않고 moment 계산 밖에서 parameter를 일정 비율로 줄이게 바꾼 optimizer. 모든 weight가 loss gradient의 크기와 상관없이 같은 비율로 줄어든다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| adaptation | — | 적응 | 학습과정 | foundation model을 바탕으로 특정 task를 하는 모델을 만드는 일. 예: fine-tuning | [1.6](../part01-big-picture/01-06-industry-stack.md), 9.1 |
| adjacency matrix | — | 인접 행렬 | 수학 | node n개인 graph에서 node i와 j 사이에 edge가 있으면 i행 j열이 1(edge에 weight가 있으면 그 값), 없으면 0인 (n, n) matrix. undirected graph면 대칭이고 행 합이 node의 degree다. node 순서를 permutation matrix P로 바꾸면 PAPᵀ가 된다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| affine transformation | — | 아핀 변환 | 수학 | matrix를 곱한 뒤 상수 vector를 더하는 변환 Wx + b. bias가 있는 fully connected layer의 계산이 이것이고, PyTorch의 nn.Linear처럼 흔히 linear라고도 부른다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| anchor box | — | 앵커 박스 | 구조 | object detection에서 box를 예측할 때 바탕으로 삼는, 미리 정해 둔 기준 box. YOLO v2가 쓴다 | [1.5](../part01-big-picture/01-05-landmark-models.md) |
| architecture | — | 구조 | 구조 | 모델 안에서 layer를 어떤 모양으로 짜고 이었는지. 예: CNN, Transformer | [1.2](../part01-big-picture/01-02-naming-axes.md) |
| artificial intelligence | AI | 인공지능 | 분야 | 사람의 지능이 필요하다고 여기는 일을 컴퓨터가 하게 만드는 분야 전체 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| attention | — | — | 구조 | 입력의 각 위치가 다른 위치를 얼마나 참고할지 계산해 정보를 모으는 계산. Transformer의 핵심이다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [5.5](../part05-architectures/05-05-attention.md) |
| attention weight | — | — | 구조 | attention에서 query와 key의 score에 key 쪽 축으로 softmax를 씌운 값. 행마다 합이 1이고 value의 weighted average에 쓰는 비중이다. 입력마다 새로 계산되므로 학습하는 모델의 weight와 다르다 | [5.5](../part05-architectures/05-05-attention.md) |
| AUC | area under the ROC curve, ROC AUC, AUROC | 곡선 아래 넓이 | 평가 | ROC curve 아래의 넓이. 무작위로 고른 positive 예제 하나가 negative 예제 하나보다 높은 점수를 받을 확률과 같고, 동점 쌍은 1/2로 센다. 무작위 순서면 0.5, 완벽하면 1이다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| autoencoder | — | 오토인코더 | 구조 | 입력을 작은 숫자 배열로 압축하는 encoder와, 그것에서 입력을 되살리는 decoder를 함께 학습한 모델 | [1.5](../part01-big-picture/01-05-landmark-models.md), 11.4 |
| autograd | — | — | 시스템 | PyTorch의 automatic differentiation. 계산을 실행하는 동안 graph를 기록하고, backward()를 부르면 그 graph를 거꾸로 따라 leaf tensor의 gradient를 계산한다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md), [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| automatic differentiation | — | 자동 미분 | 수학 | 계산의 중간 단계마다 chain rule을 적용해 gradient를 기호식이나 수치 근사 없이 계산하는 방법. 출력 쪽에서 입력 쪽으로 거꾸로 전하는 reverse mode는 scalar loss의 gradient를 forward 한 번과 backward 한 번으로 얻고, 입력 방향마다 한 번씩 계산하는 forward mode보다 학습에 싸다. backpropagation은 neural network에 쓴 reverse mode다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md), [2.5](../part02-math-and-tools/02-05-pytorch-basics.md), [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| automatic speech recognition | — | 자동 음성 인식 | 과제 | 말소리를 받아 글로 옮기는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.7 |
| autoregressive model | — | 자기회귀 모델 | 방식 | 앞에서 만든 출력을 보고 다음 조각을 하나씩 이어 붙여 출력을 만드는 모델 | [1.2](../part01-big-picture/01-02-naming-axes.md), 7.2 |
| average precision | AP | 평균 정밀도 | 평가 | classification에서 threshold를 훑으며 recall이 늘어난 폭마다 그 자리의 precision을 곱해 더한 값 Σ(R_n − R_(n−1))P_n. 무작위 점수면 positive 비율 근처다. object detection의 AP는 6.6에서 따로 다룬다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| axis | — | 축 | 수학 | 숫자 배열에서 숫자를 늘어놓는 방향 하나. 배열의 axis 수를 NumPy는 ndim이라 부른다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| backpropagation | — | 역전파 | 수학 | 출력에서 거꾸로 거슬러 가며 weight마다 loss를 줄이려면 어느 쪽으로 고쳐야 하는지 계산하는 방법 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| backward pass | — | — | 수학 | 학습 step에서 forward pass 다음에, loss에서 출발해 출력에서 입력 쪽으로 거슬러 가며 gradient를 계산하는 단계. backpropagation이 이 단계의 계산을 한다 | [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| bagging | bootstrap aggregating | 배깅 | 학습과정 | 학습 데이터에서 bootstrap sample을 여러 개 만들어 sample마다 모델을 따로 학습하고, 예측을 평균이나 다수결로 합치는 ensemble 방법 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| base model | — | 베이스 모델 | 규모·활용 | pre-training만 하고 지시를 따르도록 더 학습하지 않은 language model을 흔히 부르는 이름 | [1.2](../part01-big-picture/01-02-naming-axes.md), 9.3 |
| baseline | — | 기준선 | 평가 | 다른 모델이 얼마나 잘하는지 비교하는 기준점으로 쓰는 모델. 예: 가장 흔한 class만 답하는 모델, 간단한 규칙, 이전 모델 | [3.6](../part03-ml-basics/03-06-evaluation-design.md), 12.2 |
| basis function | — | 기저 함수 | 수학 | 입력에 씌우는 고정된 함수. 그 값들에 weight를 곱해 더한 모델은 basis function이 nonlinear여도 weight에 대해 linear다. 예: polynomial의 xʲ, Gaussian basis function | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| batch | — | 배치 | 학습과정 | 한 번에 함께 계산하려고 묶은 입력들. tensor에서는 맨 앞 axis로 둔다. 학습에서는 loss와 gradient를 함께 계산하는 예제 묶음(mini-batch)을 가리키고, training set 전체를 쓰는 경우는 full batch라 부른다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| batch normalization | BatchNorm, BN | 배치 정규화 | 구조 | layer 사이의 값을 batch 축으로 feature(이미지는 channel)마다 평균과 variance로 normalize하고, 학습되는 γ·β로 다시 크기를 정하는 layer. 학습 때는 batch 통계를, 평가 때는 학습 중 모은 running 통계를 쓴다 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| batch size | — | 배치 크기 | 학습과정 | batch 하나에 든 예제 수. 학습 전에 정하는 hyperparameter이고, 이 책의 shape에서는 맨 앞 축의 B다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| benchmark | — | 벤치마크 | 평가 | 여러 모델을 같은 데이터와 지표로 비교하도록 공개한 평가 세트. 오래 반복해 쓰면 그 test set에서도 평가가 낙관적이 된다 | [3.4](../part03-ml-basics/03-04-data-splits.md), 12.1 |
| Bernoulli distribution | — | 베르누이 분포 | 수학 | 0 또는 1을 갖는 random variable의 distribution. 1이 나올 확률 하나로 정해진다. 두 class 분류의 출력이 이것이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| bfloat16 | Brain floating point | — | 시스템 | 부호·지수·가수 비트가 1-8-7인 16비트 부동소수점 dtype. 같은 16비트인 float16(1-5-10)과 비트 나눔이 다르다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md), [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| bias | — | 편향 | 구조 | layer에서 입력에 weight를 곱한 결과에 더하는, 학습으로 정해지는 숫자. 통계에서 말하는 bias([3.5](../part03-ml-basics/03-05-overfitting-generalization.md#41-estimator의-bias와-variance))는 다른 개념 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| bias correction | — | 편향 보정 | 학습과정 | 0에서 시작한 exponential moving average가 처음 몇 step 동안 0 쪽으로 치우친 것을 1 − ρ^t로 나눠 바로잡는 일. Adam이 두 moment에 쓴다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| bias-variance tradeoff | — | 편향-분산 트레이드오프 | 평가 | 유연한 모델일수록 bias는 낮고 variance는 높으며, 경직된 모델은 그 반대인 관계. squared loss의 expectation은 bias² + variance + noise로 나뉜다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| bidirectional RNN | — | 양방향 RNN | 구조 | sequence를 처음부터 읽는 RNN과 끝에서부터 거꾸로 읽는 RNN을 합쳐, time step마다 두 방향의 hidden state를 함께 쓰는 RNN. 출력 전에 입력을 끝까지 읽어야 한다 | [5.3](../part05-architectures/05-03-rnn.md) |
| binary classification | — | 이진 분류 | 과제 | class가 둘인 classification. 평가할 때는 찾으려는 쪽을 positive class로 정한다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| binary cross-entropy | — | 이진 교차 엔트로피 | 수학 | class가 둘일 때의 cross-entropy −[y log q + (1 − y) log(1 − q)]. y는 0 또는 1인 정답, q는 label이 1일 확률이다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| bit | — | — | 수학 | 밑이 2인 log로 잰 정보량의 단위. 확률 1/2인 사건의 정보량이 1 bit이고, 1 bit는 log 2 ≈ 0.693 nat이다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| boosting | — | 부스팅 | 학습과정 | 약한 모델을 차례로 학습해 더하는 ensemble 방법. 각 모델은 앞 모델들이 틀린 예제나 남긴 오차에 맞춰 학습한다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| bootstrap | — | 부트스트랩 | 수학 | 데이터에서 같은 수만큼 복원 추출해 dataset을 여러 번 다시 만들고, 그 사이에서 추정값이 흔들리는 정도로 불확실성을 재는 방법. 두 모델에 같은 추출 index를 써서 차이를 재는 것을 paired bootstrap이라 한다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| bounding box | box | 경계 상자 | 과제 | 사진 속 물체를 둘러싼 사각형. object detection이 물체의 위치로 출력한다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.5 |
| BPTT | backpropagation through time | 시간에 따른 역전파 | 학습과정 | RNN을 time step 수만큼 펼친 graph에 backpropagation을 적용해 gradient를 구하는 방법. 시간과 메모리가 길이에 비례하고, truncated BPTT는 긴 sequence를 잘라 그 안에서만 거꾸로 간다 | [5.3](../part05-architectures/05-03-rnn.md) |
| broadcasting | — | 브로드캐스팅 | 수학 | shape가 다른 두 배열을 원소별로 계산할 때, 맨 뒤 axis부터 비교해 크기 1이거나 없는 axis를 상대 크기에 맞춰 늘린 것처럼 계산하는 규칙 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| buffer | — | — | 구조 | PyTorch module에 등록하는, parameter가 아닌 상태 tensor. optimizer가 고치지 않지만 state_dict에 함께 저장된다. 예: BatchNorm의 running 평균과 running variance | [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| calibration | — | 보정 | 평가 | 모델이 낸 확률이 실제 정답률과 맞는 정도. 또는 맞도록 고치는 일 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| capacity | — | 용량 | 구조 | 모델이 맞출 수 있는 함수의 다양함. 낮으면 underfitting, 필요보다 높으면 overfitting하기 쉽다. parameter 수와 같은 말은 아니다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| catastrophic forgetting | — | 파국적 망각 | 학습과정 | 여러 task를 차례로 학습할 때 앞 task에 중요한 weight가 새 task의 objective에 맞게 바뀌어, 앞서 배운 것을 갑자기 잃는 현상 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md), 9.5 |
| categorical distribution | multinoulli distribution | 범주형 분포 | 수학 | 유한한 K개 값 중 하나를 갖는 random variable의 distribution. 값마다의 확률을 담은 vector로 정해진다. 분류 출력과 다음 token의 distribution이 이것이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| causal mask | — | — | 구조 | attention에서 각 위치가 자기 위치와 앞 위치만 보도록 score의 대각선 위 칸을 softmax 전에 −∞로 막는 mask. 그 칸의 attention weight가 0이 되어, 뒤 위치의 입력을 바꿔도 앞 위치의 출력이 달라지지 않는다 | [5.5](../part05-architectures/05-05-attention.md) |
| cell state | — | 셀 상태 | 구조 | LSTM이 hidden state와 따로 들고 가는 vector. 앞 cell state에 forget gate를 원소마다 곱하고, input gate를 곱한 새 후보를 더해 갱신한다 | [5.3](../part05-architectures/05-03-rnn.md) |
| chain rule | — | 연쇄 법칙 | 수학 | 이어 붙인 함수의 derivative는 단계마다의 derivative를 곱한 것이라는 규칙. 한 값이 여러 경로로 쓰이면 경로마다의 곱을 더한다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| chain rule of probability | product rule of probability | 확률의 연쇄 법칙 | 수학 | joint probability를 한 변수씩의 conditional probability의 곱으로 쪼개는 규칙. 문장의 확률을 다음 token 확률의 곱으로 쓰는 근거다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| channel | — | 채널 | 데이터 | 이미지 tensor에서 픽셀마다 따로 담는 값 한 종류, 또는 그 값들을 모은 (H, W) 배열 하나. 컬러 이미지는 red·green·blue 세 channel을 가진다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| checkpoint | — | 체크포인트 | 시스템 | 학습 중간이나 끝에 모델의 parameter 값을 저장한 것. 이어 학습용은 optimizer·scheduler·RNG 상태와 진행 위치도 함께 담는다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [4.10](../part04-deep-learning/04-10-checkpoints-selection.md) |
| class | — | 클래스 | 과제 | 모델이 구별하는 부류 하나. 예: cat, dog | [1.2](../part01-big-picture/01-02-naming-axes.md) |
| class imbalance | — | 클래스 불균형 | 데이터 | classification dataset에서 class마다 예제 수가 크게 다른 것. 가장 흔한 class만 답해도 accuracy가 높게 나온다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md), [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| class weight | — | 클래스 가중치 | 학습과정 | class마다 loss에 곱하는 weight. 드문 class의 비중을 키워 threshold 0.5의 recall을 올리는 대신, 모델이 내는 확률은 class 확률에서 벗어난다. PyTorch의 CrossEntropyLoss weight와 BCEWithLogitsLoss pos_weight가 이것이다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| classification | — | 분류 | 과제 | 입력이 정해진 class 가운데 어디에 속하는지 정하는 task | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| classifier | — | 분류기 | 과제 | classification task를 푸는 모델 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.2 |
| closed-form solution | — | 닫힌 형태의 해 | 수학 | 반복 계산 없이 식을 풀어 바로 얻는 답 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| cluster | — | 군집 | 데이터 | 서로 비슷한 데이터끼리 모인 묶음 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| clustering | — | 군집화 | 과제 | label 없이 데이터를 서로 비슷한 예제끼리 모은 cluster로 나누는 일. 각 cluster가 무엇을 뜻하는지는 묶은 뒤 사람이 붙인다 | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| CNN | convolutional neural network | 합성곱 신경망 | 구조 | 작은 창을 입력 위로 옮겨 가며 같은 계산을 반복하는 layer를 쌓은 neural network. 이미지에 오래 써 온 구조다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [5.1](../part05-architectures/05-01-cnn.md) |
| Cohen's kappa | — | 코헨 카파 | 평가 | 두 평가자의 일치에서 우연 일치를 뺀 값 (p_o − p_e)/(1 − p_e). p_o는 일치한 비율, p_e는 평가자마다의 class 비율로 기대하는 우연 일치다. 1이면 완전 일치, 0이면 우연 수준이다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| column vector | — | 열벡터 | 수학 | 원소를 열 하나로 세워 적은 vector. 열이 하나인 matrix로 볼 수 있고, 이 책의 수식은 따로 밝히지 않으면 vector를 column vector로 쓴다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| computational graph | — | 계산 그래프 | 수학 | 계산을 operation 단위로 쪼개, 변수를 node로 두고 operation의 입력에서 출력으로 화살표를 그은 그림 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| computer vision | CV | 컴퓨터 비전 | 분야 | 이미지와 영상을 다루는 AI 분야 | [1.2](../part01-big-picture/01-02-naming-axes.md) |
| concept drift | — | — | 데이터 | 입력과 정답의 관계가 시간이 지나며 바뀌는 것. 모델의 예측이 점점 틀리게 된다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 13.6 |
| condition number | — | 조건수 | 수학 | matrix의 가장 큰 eigenvalue와 가장 작은 eigenvalue의 크기 비. 크면 inverse matrix 계산이 입력의 오차에 민감하고, Hessian의 condition number가 크면 gradient descent가 느리다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| conditional probability | — | 조건부 확률 | 수학 | 어떤 사건이 일어났다는 조건에서 다른 사건이 일어날 확률. joint probability를 조건의 확률로 나눠 구한다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| confidence interval | — | 신뢰 구간 | 수학 | 추정값이 표본에 따라 흔들리는 범위를 나타낸 구간. 평균의 95% 구간은 정규 근사로 추정값 ± 1.96 × standard error다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| confidence score | — | 신뢰도 점수 | 과제 | 모델이 자기 예측을 얼마나 확신하는지 나타낸 점수. object detection에서는 box마다 붙는다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.5 |
| confirmation bias | — | 확증 편향 | 학습과정 | pseudo-labeling에서 모델이 자기의 틀린 예측(pseudo-label)에 overfitting해, 그 틀림이 학습을 거듭할수록 강화되는 현상 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| confusion matrix | — | 혼동 행렬 | 평가 | classification 결과를 정답 class와 예측 class의 쌍으로 나눠 예제 수를 센 K×K 표. 이 책은 행을 정답, 열을 예측으로 두지만 배치는 문헌마다 다르다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| connected component | — | 연결 성분 | 데이터 | graph에서 edge를 따라 서로 오갈 수 있는 node를 모두 모은 묶음. 다른 component의 node와는 edge가 없다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| continual learning | lifelong learning | 연속 학습 | 학습과정 | task나 데이터가 바뀌어 가는 동안 이어서 배우는 방식. 앞서 배운 것을 잊는 문제가 따라온다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md), 9.5 |
| continual pre-training | — | 추가 사전학습 | 학습과정 | pre-trained model을 특정 분야 데이터로 pre-training과 같은 방식으로 더 학습하는 것 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 8.5 |
| continuous random variable | — | 연속 확률 변수 | 수학 | 실수값을 갖는 random variable | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| contrastive learning | — | 대조 학습 | 학습신호 | 맞는 짝과 틀린 짝을 가려내도록 배우는 학습. 예: 어느 설명 글이 어느 사진의 것인지 맞히기 | [1.2](../part01-big-picture/01-02-naming-axes.md), 8.3, 11.1 |
| convergence | — | 수렴 | 학습과정 | 반복을 더해도 parameter(또는 loss)가 더 바뀌지 않는 상태. loss만 보면 parameter가 아직 움직이는 중에도 수렴한 것처럼 보일 수 있다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| convex function | — | 볼록 함수 | 수학 | 그래프 위 두 점을 잇는 선분이 그 두 점 사이에서 언제나 그래프보다 아래로 내려가지 않는 함수. local minimum이 모두 global minimum이다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| convolution | — | 합성곱 | 수학 | 작은 kernel을 입력 위로 옮겨 가며 위치마다 창 안의 값과 kernel의 dot product를 계산하는 연산. 수학의 convolution은 kernel을 뒤집지만, deep learning 라이브러리는 뒤집지 않는 cross-correlation을 계산하면서 이 이름으로 부른다 | [5.1](../part05-architectures/05-01-cnn.md) |
| convolutional layer | — | 합성곱 층 | 구조 | 입력 channel을 모두 보는 (C_in, k, k) filter C_out개를 입력의 모든 위치에 걸어 feature map C_out장을 내는 layer. weight는 (C_out, C_in, k, k), bias는 (C_out,)다 | [5.1](../part05-architectures/05-01-cnn.md) |
| cosine annealing | — | — | 학습과정 | learning rate를 cosine 곡선의 반 주기를 따라 최댓값에서 최솟값까지 줄이는 learning rate schedule. 처음과 끝에서는 천천히, 가운데에서는 빨리 준다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| cosine similarity | — | 코사인 유사도 | 수학 | 두 vector의 dot product를 두 norm의 곱으로 나눈 값. 길이와 상관없이 방향이 같은 정도를 −1에서 1 사이로 잰다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| covariance | — | 공분산 | 수학 | 두 random variable이 각자의 expectation에서 함께 벗어나는 정도 E[(X − E[X])(Y − E[Y])]. 자기 자신과의 covariance는 variance다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| coverage | — | — | 평가 | 시스템이 답을 내놓을 수 있는 예제의 비율. 확신이 없는 예제에 답하지 않으면 coverage를 내주고 accuracy를 얻을 수 있다 | [4.10](../part04-deep-learning/04-10-checkpoints-selection.md) |
| critical point | — | 임계점 | 수학 | gradient가 0인 점. local minimum·local maximum·saddle point가 모두 여기에 든다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| cross-attention | — | — | 구조 | query는 한 sequence에서, key와 value는 다른 sequence에서 만드는 attention. attention weight가 (T_q, T_k)라 두 길이가 다르면 정사각형이 아니고 출력 길이는 query 쪽을 따른다. 예: encoder-decoder에서 decoder가 encoder 출력을 본다 | [5.5](../part05-architectures/05-05-attention.md) |
| cross-correlation | — | 교차 상관 | 수학 | kernel을 뒤집지 않고 창 안의 값과 원소끼리 곱해 더하는 연산. PyTorch의 Conv2d를 비롯한 deep learning 라이브러리가 convolution이라는 이름으로 계산하는 것이다 | [5.1](../part05-architectures/05-01-cnn.md) |
| cross-entropy | — | 교차 엔트로피 | 수학 | 실제 distribution p에서 나온 결과를 모델 distribution q의 확률로 잰 정보량의 expectation −Σ p log q. 정답이 one-hot이면 정답 class 확률의 −log, 곧 negative log-likelihood이고 분류 loss로 쓴다 | [2.4](../part02-math-and-tools/02-04-information-theory.md), [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| cross-validation | — | 교차 검증 | 평가 | 데이터를 겹치지 않는 k개 fold로 나눠, fold 하나로 평가하고 나머지로 학습하기를 fold마다 해서 점수의 평균과 standard deviation을 내는 방법(k-fold cross-validation). 데이터가 적을 때 validation set 대신 쓰며, 마지막 test set은 따로 남긴다 | [3.4](../part03-ml-basics/03-04-data-splits.md) |
| CUDA | — | — | 시스템 | NVIDIA GPU에서 돌 코드를 쓰게 하는 NVIDIA의 기술. PyTorch는 NVIDIA GPU를 device cuda로 부른다 | [1.6](../part01-big-picture/01-06-industry-stack.md), [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| curriculum learning | — | 커리큘럼 학습 | 학습과정 | 쉬운 데이터부터 어려운 데이터 순으로 배우게 짜는 방식 | [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| data augmentation | — | 데이터 증강 | 데이터 | 정답을 바꾸지 않는 변환으로 입력을 조금 바꾼 사본을 학습 데이터에 더하는 기법 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md), 6.1 |
| data cleaning | — | 데이터 정제 | 데이터 | 모은 데이터에서 부정확하거나 지저분한 기록을 걸러 내는 일 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 8.4 |
| data leakage | — | 데이터 누수 | 데이터 | 예측할 때는 쓸 수 없는 정보(평가 데이터의 통계, 미래의 정보, 정답의 대리 등)가 모델을 만드는 데 들어가 평가 점수가 부풀려지는 것. feature가 정답의 대리인 경우를 target leakage(label leakage)라 한다 | [3.4](../part03-ml-basics/03-04-data-splits.md) |
| data-generating distribution | — | 데이터 생성 분포 | 데이터 | 학습·평가 예제를 모두 만들어 낸다고 가정하는 공통의 probability distribution | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| dataset | — | 데이터셋 | 데이터 | 학습이나 평가에 쓰려고 모아 둔 데이터 묶음 | [1.3](../part01-big-picture/01-03-model-lifecycle.md) |
| dataset card | — | 데이터셋 카드 | 데이터 | Hugging Face Hub의 dataset repository에 있는 README.md. 라이선스·언어·크기 같은 메타데이터와 dataset 설명을 담는다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| dataset repository | — | 데이터셋 저장소 | 시스템 | Hugging Face Hub에서 dataset 하나의 데이터 파일과 dataset card를 담은 Git 저장소 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| datasets | — | — | 시스템 | Hugging Face의 Python 라이브러리. Hub의 dataset을 내려받아 Apache Arrow 형식으로 캐시하고 split별로 돌려준다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| decision boundary | — | 결정 경계 | 수학 | 입력 공간에서 모델의 예측 class가 바뀌는 경계. logistic regression에서는 hyperplane wᵀx + b = 0이다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| decision stump | — | — | 구조 | 깊이가 1인 decision tree. 질문 하나와 leaf 둘로 이루어지며 boosting의 weak learner로 흔히 쓴다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| decision threshold | classification threshold, threshold | 임곗값 | 평가 | 모델의 점수나 확률을 class로 바꾸는 문턱 값. 학습이 아니라 사람이 정하며, 정하는 값에 따라 FP와 FN의 수가 바뀐다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| decision tree | — | 결정 트리 | 구조 | 「feature가 threshold 이하인가?」라는 질문을 이어 붙여 입력 공간을 축에 평행한 영역으로 나누고, 영역(leaf)마다 값 하나를 내는 모델 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| decoder | — | 디코더 | 구조 | 모델 안에서 숫자 배열로부터 출력을 만드는 부분. Transformer의 decoder는 출력을 하나씩, 앞서 만든 출력을 다시 받으며 이어 만든다 | [1.5](../part01-big-picture/01-05-landmark-models.md), [5.7](../part05-architectures/05-07-encoder-decoder.md) |
| decoder-only | — | — | 구조 | encoder와 cross-attention 없이 causal mask를 건 self-attention과 FFN의 Transformer block만 쌓은 구조. 위치마다 그 위치까지의 token만 보고 다음 token의 logit을 낸다. 예: GPT, SmolLM2 | [5.7](../part05-architectures/05-07-encoder-decoder.md) |
| deep learning | — | 딥러닝 | 분야 | 여러 layer를 쌓은 neural network로 feature까지 데이터에서 배우는 machine learning의 한 갈래 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| deep learning framework | — | 딥러닝 프레임워크 | 시스템 | 숫자 배열 계산, 미분의 자동 계산, 여러 종류의 칩에서의 실행을 맡아 모델 코드가 칩에 덜 묶이게 하는 라이브러리. 예: PyTorch, JAX, TensorFlow | [1.6](../part01-big-picture/01-06-industry-stack.md), [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| degradation problem | — | — | 학습과정 | layer를 더 쌓은 plain network의 training error가 얕은 network보다 높아지는 현상. 더한 layer가 identity이면 얕은 network와 같은 함수가 되므로 표현력이 아니라 optimization의 어려움이고, overfitting과 다르다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| degree | — | 차수 | 데이터 | graph에서 한 node에 이어진 edge의 수, 곧 이웃 수. undirected graph에서는 adjacency matrix의 행 합이다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| demonstration | — | 시범 답 | 데이터 | 사람이 직접 써서 보여 주는 바람직한 답. SFT의 학습 데이터가 된다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.3 |
| density estimation | — | 밀도 추정 | 과제 | 데이터의 distribution 자체를 배우는 일. 배운 함수 p_model(x)를 x가 연속이면 probability density function, 이산이면 probability mass function으로 읽는다 | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| depth | — | 깊이 | 구조 | neural network를 함수의 사슬로 볼 때 그 사슬의 길이. 무엇을 한 단계로 세느냐에 따라 값이 달라지며, 이 책은 hidden layer 수로 말한다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| depthwise separable convolution | — | — | 구조 | 보통 convolution을 입력 channel마다 filter 하나를 따로 거는 depthwise convolution과 channel을 섞는 1×1 pointwise convolution으로 나눈 것. parameter와 곱셈이 1/C_out + 1/k²배로 준다. PyTorch에서 depthwise convolution은 groups를 입력 channel 수로 둔 Conv2d다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| derivative | — | 도함수 | 수학 | 입력이 하나인 함수에서 입력을 조금 바꿀 때 출력이 변하는 배율. 그래프에서는 그 점의 접선의 기울기다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| detection model | — | 검출 모델 | 과제 | 사진 속 물체마다 위치와 종류를 출력하는 모델 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 6.5 |
| detector | — | 검출기 | 과제 | object detection task를 푸는 모델 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.5 |
| device | — | 장치 | 시스템 | PyTorch에서 tensor가 놓여 계산되는 장치. 예: cpu, cuda, mps. 함께 계산하는 tensor는 같은 device에 있어야 한다(CPU의 scalar tensor만 예외) | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| diffusion model | — | 확산 모델 | 방식 | 데이터에 noise를 더해 가는 과정을 거꾸로 되돌리도록 배워, noise에서 시작해 데이터를 만드는 generative model | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.5 |
| dimensionality reduction | — | 차원 축소 | 과제 | 입력에 관한 정보를 될 수 있는 한 많이 담은 채 더 적은 수의 숫자로 압축하는 일. 대표 알고리즘이 PCA다 | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| directional derivative | — | 방향 도함수 | 수학 | 길이가 1인 vector 방향으로 움직일 때 함수의 기울기. 그 vector와 gradient의 dot product와 같다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| discrete random variable | — | 이산 확률 변수 | 수학 | 가질 수 있는 값의 수가 유한하거나 셀 수 있는 random variable. 값은 정수가 아니라 이름 붙은 상태여도 된다. 예: 주사위 눈, class | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| discretization | — | 이산화 | 수학 | 연속 시간의 식을 step 크기 Δ마다의 이산 식으로 바꾸는 것. SSM은 연속 parameter A·B를 ZOH 같은 규칙으로 Ā·B̄로 바꾼다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| distillation | knowledge distillation | 증류 | 학습과정 | 큰 teacher 모델의 출력을 작은 student 모델이 따라 하게 해서 배우는 방법 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.6 |
| distribution | — | 분포 | 수학 | 값들이 어떻게 퍼져 있는지, 또는 각 값이 나올 가능성이 얼마인지 나타낸 것 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| distribution shift | — | 분포 변화 | 데이터 | 학습 데이터와 실제 입력의 distribution이 다른 것. 모델 성능이 떨어지는 흔한 원인이다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 13.6 |
| dot product | — | 내적 | 수학 | 차원이 같은 두 vector에서 같은 자리의 원소끼리 곱해 모두 더한 값 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| double descent | — | 이중 하강 | 학습과정 | 모델 크기(또는 학습 epoch 수)를 늘릴 때 test error가 줄다가, 학습 데이터를 정확히 맞추는 지점 근처에서 커진 뒤 다시 줄어드는 현상 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| downsampling | — | — | 데이터 | 두 뜻으로 쓴다. 데이터에서는 class-imbalanced dataset의 majority class 예제를 줄여 쓰는 일로 undersampling과 같은 뜻이다. CNN에서는 stride나 pooling으로 feature map의 가로세로 해상도를 줄이는 일이다 | [4.4](../part04-deep-learning/04-04-loss-functions.md), [5.1](../part05-architectures/05-01-cnn.md) |
| DPO | direct preference optimization | — | 학습과정 | reward model과 reinforcement learning 과정 없이 preference pair에서 바로 모델을 최적화하는 post-training 방법 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.5 |
| dropout | — | 드롭아웃 | 학습과정 | 학습 때 원소(unit)를 확률 p로 무작위로 0으로 만드는 regularization. PyTorch는 남은 값에 1/(1 − p)를 곱해 expectation을 맞추고 평가 때는 입력을 그대로 내보낸다. 문헌에 따라 p를 남길 확률로 쓴다 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| dtype | data type | 데이터 타입 | 시스템 | 배열이나 tensor의 원소를 담는 숫자 형식. 예: float32, float64, int64 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| early stopping | — | 조기 종료 | 학습과정 | validation set에서 잰 loss나 metric을 보며 overfitting이 시작될 무렵 학습을 멈추는 방법. 멈춘 뒤 가장 좋았던 checkpoint를 돌려준다 | [4.10](../part04-deep-learning/04-10-checkpoints-selection.md) |
| edge | — | 에지 | 데이터 | 두 뜻으로 쓴다. ① 이미지: 이웃 픽셀 사이에 밝기가 크게 바뀌는 곳. 물체나 획의 경계에 생기고, 이웃 픽셀의 차를 내는 작은 kernel로 찾을 수 있다(5.1). ② graph: 두 node를 잇는 연결. 방향이 없으면 undirected, 있으면 directed graph이고, edge에 feature나 weight가 붙기도 한다(5.9) | [5.1](../part05-architectures/05-01-cnn.md), [5.9](../part05-architectures/05-09-other-architectures.md) |
| effective batch size | — | 유효 배치 크기 | 학습과정 | update 한 번에 쓴 예제 수. gradient accumulation이면 micro-batch 크기 × 쌓는 횟수다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md), [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| effective receptive field | ERF | — | 구조 | receptive field 가운데 출력에 무시할 수 없는 영향을 주는 입력 픽셀의 영역. 가운데 픽셀의 영향이 가장 크고, 이론적 receptive field의 일부만 차지한다 | [5.1](../part05-architectures/05-01-cnn.md) |
| eigenvalue | — | 고윳값 | 수학 | 정방 matrix A와 0이 아닌 vector v가 Av = λv를 만족할 때의 scalar λ. A를 곱해도 같은 직선 위에 머무는 vector의 길이가 바뀌는 배율이다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| eigenvector | — | 고유벡터 | 수학 | 정방 matrix A에 대해 Av = λv를 만족하는 0이 아닌 vector v. A를 곱해도 같은 직선 위에 머물고 길이만 λ배가 된다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| elastic weight consolidation | EWC | — | 학습과정 | 옛 task에 중요한 parameter일수록 옛 값에서 멀어지지 않게 하는 quadratic penalty를 새 task의 loss에 더하는 continual learning 방법. 중요도는 Fisher information matrix의 대각 성분으로 잰다 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| element-wise product | Hadamard product | 원소별 곱 | 수학 | shape가 같은 두 배열에서 같은 자리의 원소끼리 곱한 것. matrix multiplication과 다른 계산이다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| embedding | — | 임베딩 | 구조 | 넓게는 모델 안 어느 layer에서든 꺼낸, 입력을 나타내는 숫자 배열. 흔히 embedding layer가 범주마다 학습한 숫자 배열을 가리키고, 비슷한 것은 비슷한 embedding을 갖는다. 예: CLIP은 쌍이 맞는 이미지와 글의 embedding이 가까워지도록 배운다 | [1.5](../part01-big-picture/01-05-landmark-models.md), [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| embedding layer | — | 임베딩 층 | 구조 | 범주(token id 등)마다 학습하는 vector를 행으로 담은 (V, D) weight를 두고, 입력 id의 행을 꺼내 주는 layer. one-hot vector에 그 weight를 곱한 것과 같고, backward에서는 batch에 나온 id의 행만 gradient를 받는다. PyTorch의 nn.Embedding이 이것이다 | [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| empirical distribution | — | 경험 분포 | 데이터 | 학습 데이터가 정하는 distribution. 학습 데이터에서 예제 하나를 무작위로 고를 때의 distribution이다. maximum likelihood는 이것과 모델 distribution 사이의 KL divergence를 줄인다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| empirical risk minimization | ERM | 경험적 위험 최소화 | 학습과정 | 새 데이터에서의 loss의 expectation(risk) 대신 학습 데이터의 평균 loss를 최소로 하는 parameter를 고르는 것 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| encoder | — | 인코더 | 구조 | 모델 안에서 입력을 읽어 숫자 배열로 바꾸는 부분 | [1.5](../part01-big-picture/01-05-landmark-models.md), [5.7](../part05-architectures/05-07-encoder-decoder.md) |
| encoder-decoder | — | 인코더-디코더 | 구조 | encoder와 decoder를 모두 둔 구조. Transformer에서는 decoder block이 cross-attention으로 encoder 출력을 본다. 처음 나온 Transformer, T5, Whisper가 이 구조다 | [1.5](../part01-big-picture/01-05-landmark-models.md), [5.7](../part05-architectures/05-07-encoder-decoder.md) |
| encoder-only | — | — | 구조 | decoder 없이 mask 없는 self-attention과 FFN의 Transformer block만 쌓은 구조. 위치마다 앞뒤 문맥을 모두 본 vector를 내어 문장 classification이나 token마다 label을 붙이는 task에 쓴다. 예: BERT | [5.7](../part05-architectures/05-07-encoder-decoder.md) |
| ensemble | — | 앙상블 | 구조 | 여러 모델의 예측을 투표나 평균으로 합쳐 모델 하나보다 generalization을 높이는 방법, 또는 그렇게 합친 모델 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| entropy | Shannon entropy | 엔트로피 | 수학 | distribution에서 뽑은 사건의 정보량의 expectation −Σ p log p. 고르게 퍼질수록 크고(값이 K개이면 최대 log K), 한 값에 몰리면 0이다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| environment | — | 환경 | 학습신호 | reinforcement learning에서 모델의 action을 받아 그 결과와 reward를 돌려주는 바깥 세계. 예: 게임 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.1 |
| epoch | — | — | 학습과정 | 학습 데이터 전체를 한 번 도는 것. 한 epoch은 (데이터 수 / batch 크기)번의 반복(step)이고, 나누어떨어지지 않으면 마지막 batch를 버리지 않을 때 올림, 버리면 내림이다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| equivariance | — | — | 수학 | 입력에 변환을 가하면 출력도 같은 방식으로 바뀌는 성질. f(g(x)) = g(f(x))이면 f가 g에 equivariant하다. convolution은 이동에, Transformer block과 GNN layer는 순서 바꾸기에 equivariant하다 | [5.1](../part05-architectures/05-01-cnn.md) |
| error rate | — | 오류율 | 평가 | 전체 예측 가운데 틀린 예측의 비율. 1 − accuracy이고 0-1 loss의 expectation이다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| estimator | point estimator | 추정량 | 수학 | 데이터로 계산해 모르는 값(parameter나 함수)을 어림한 값. 데이터가 random이므로 estimator도 random variable이고, 그 bias와 variance를 말할 수 있다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| Euclidean distance | — | 유클리드 거리 | 수학 | 두 점의 같은 자리 원소끼리 뺀 차이를 제곱해 더하고 제곱근을 씌운 거리. 원점에서 점까지의 Euclidean distance가 L2 norm이다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| evaluation metric | metric | 평가 지표 | 평가 | 모델의 출력을 기준 label과 비교해 성능을 숫자 하나로 요약하는 방법. 예: accuracy, MSE. 학습이 줄이는 loss와 다를 수 있다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| expectation | — | 기댓값 | 수학 | random variable의 값(또는 그 함수의 값)을 확률로 가중해 평균 낸 값 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| expected calibration error | ECE | 기대 보정 오차 | 평가 | confidence 구간마다 accuracy와 평균 confidence의 차이를 구간의 예제 비율로 가중 평균한 값 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| experience | — | 경험 | 데이터 | Mitchell의 학습 정의에서 프로그램이 배우는 재료. 데이터나 연습 시행이 해당한다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| exploding gradient | — | 기울기 폭주 | 학습과정 | backpropagation에서 layer마다 곱해지는 배율이 1보다 커서 입력 쪽 gradient가 지수적으로 커지는 현상. update가 parameter를 멀리 보내 학습을 불안정하게 만든다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| exploitation | — | 활용 | 학습신호 | reinforcement learning에서 reward를 얻으려고 이미 효과를 본 action을 고르는 것. exploration과 맞바꿔야 한다 | [3.3](../part03-ml-basics/03-03-learning-signals.md), 10.1 |
| exploration | — | 탐색 | 학습신호 | reinforcement learning에서 더 나은 action을 찾으려고 아직 해 보지 않은 action을 시도하는 것. 이미 효과를 본 action을 고르는 exploitation과 맞바꿔야 한다 | [3.3](../part03-ml-basics/03-03-learning-signals.md), 10.1 |
| exponential moving average | — | 지수 이동 평균 | 수학 | 새 값 x가 올 때마다 m ← ρm + (1 − ρ)x로 고치는 평균. 지난 값을 모두 쓰되 한 단계 오래될 때마다 비중이 ρ배로 준다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| F1 score | F-score, F-measure | F1 점수 | 평가 | precision과 recall의 harmonic mean 2PR/(P + R) = 2TP/(2TP + FP + FN). 낮은 쪽에 끌리고 TN을 쓰지 않는다. recall에 β배 무게를 주는 일반형을 F-beta score라 한다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| false negative | FN | 거짓 음성 | 평가 | 정답이 positive인 예제를 negative로 잘못 예측한 경우, 또는 그런 예제의 수 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| false positive | FP | 거짓 양성 | 평가 | 정답이 negative인 예제를 positive로 잘못 예측한 경우, 또는 그런 예제의 수 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| false positive rate | FPR, fall-out | 거짓 양성률 | 평가 | 실제 negative 가운데 positive로 잘못 예측한 비율 FP/(FP + TN). 1 − specificity와 같고, ROC curve의 가로축이다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md), [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| feature | — | 특징 | 데이터 | 모델이 판단에 쓰는, 입력에서 뽑은 정보 조각. 고전 machine learning에서는 사람이 고르고 deep learning에서는 학습이 만든다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| feature engineering | — | 특징 공학 | 학습과정 | 모델에 넣을 feature를 사람이 뽑고 고르는 일. deep learning에서는 학습이 대신한다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| feature map | — | — | 구조 | convolution layer에서 channel 하나가 내는 H × W 값의 묶음 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md), [5.1](../part05-architectures/05-01-cnn.md) |
| FedAvg | federated averaging, FederatedAveraging | — | 학습과정 | federated learning에서 client마다 자기 데이터로 local update를 여러 번 한 뒤, server가 client들의 weight를 예제 수 비율 n_k/n으로 weighted average하기를 round마다 반복하는 방법 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| federated learning | — | 연합 학습 | 학습과정 | 데이터를 한곳에 모으지 않고 여러 기기에서 학습한 결과만 모으는 방식 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| feed-forward network | FFN, position-wise feed-forward network | — | 구조 | Transformer block 안에서 위치마다 따로, 같은 weight로 거는 2층 fully connected network. D → d_ff → D이고 사이에 activation function(ReLU, GELU 등)을 둔다. kernel 크기 1인 convolution 둘과 같은 계산이고, parameter 수는 길이와 상관없다 | [5.6](../part05-architectures/05-06-transformer.md) |
| few-shot | — | — | 규모·활용 | task 설명과 함께 예시 몇 개를 입력 글에 넣어, 추가 학습 없이 task를 풀게 하는 것 | [1.5](../part01-big-picture/01-05-landmark-models.md) |
| fine-tuning | — | 파인튜닝 | 학습과정 | pre-trained model을 특정 task나 형식에 맞춰 더 학습하는 것. 이 책은 label 데이터로 하는 supervised 추가 학습이라는 좁은 뜻으로 쓴다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.1 |
| finite difference | — | 유한 차분 | 수학 | 입력을 작은 값만큼 바꿔 본 출력의 차이로 derivative를 어림하는 방법. gradient 계산을 검산하는 데 쓴다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| float16 | half precision | — | 시스템 | 원소 하나를 16비트 IEEE 754 부동소수점으로 담는 dtype. 부호·지수·가수 비트가 1-5-10이라 가장 큰 수가 65504로 범위가 좁고, 크기가 아주 작은 값은 0이 된다 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| float32 | — | — | 시스템 | 원소 하나를 32비트 IEEE 754 부동소수점으로 담는 dtype. PyTorch의 기본 부동소수점 dtype이다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| forward pass | — | 순전파 | 수학 | 입력에서 출력 쪽으로 모델의 계산을 한 번 따라가는 것. inference는 forward pass만 한다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| foundation model | — | 파운데이션 모델 | 규모·활용 | 넓은 데이터로 대규모 학습해 여러 task에 맞춰 고쳐 쓸 수 있는 모델 | [1.2](../part01-big-picture/01-02-naming-axes.md), [1.6](../part01-big-picture/01-06-industry-stack.md) |
| freezing | — | 층 고정 | 학습과정 | 일부 layer의 weight를 고정해 학습하지 않는 것. 보통 앞쪽 layer를 고정하고 뒤쪽만 학습한다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.1 |
| full fine-tuning | — | 전체 파인튜닝 | 학습과정 | pre-trained model의 모든 weight를 고치는 fine-tuning | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.1 |
| fully connected layer | dense layer, linear layer | 완전 연결 층 | 구조 | 모든 입력이 모든 출력 neuron에 이어진 layer. weight matrix W를 곱하고 bias b를 더하는 Wx + b를 계산하며, PyTorch에서는 nn.Linear다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| GAN | generative adversarial network | 생성적 적대 신경망 | 방식 | 데이터를 만드는 neural network와, 데이터가 학습 데이터에서 왔는지 만든 것인지 가려내는 neural network를 경쟁시키며 함께 배우고, 다 배운 뒤에는 만드는 쪽에 무작위 noise를 넣어 데이터를 만드는 generative model | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.4 |
| gate | — | 게이트 | 구조 | sigmoid로 0과 1 사이 값을 내어 다른 vector에 원소마다 곱하는 vector. LSTM·GRU에서 정보를 얼마나 남기고 더하고 내보낼지 입력에 따라 정한다 | [5.3](../part05-architectures/05-03-rnn.md) |
| GELU | Gaussian error linear unit | — | 수학 | z·Φ(z)로 정의하는 activation function. Φ는 standard normal distribution의 cumulative distribution function이고, ReLU와 비슷하지만 0 근처에서 매끄럽다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| generalization | — | 일반화 | 학습과정 | 학습에 쓰지 않은, 이전에 보지 못한 입력에서도 잘 동작하는 모델의 능력 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| generalization error | test error | 일반화 오차 | 평가 | 새 입력에서의 error의 expectation. 보통 training set과 따로 모은 test set의 error로 어림한다. 일부 문헌은 training error와 test error의 차이를 이렇게 부른다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| generative model | — | 생성 모델 | 방식 | 글이나 이미지 같은 데이터를 새로 만들어 내는 모델 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.4 |
| Gini impurity | Gini index | 지니 불순도 | 수학 | node의 class 비율 p_k로 계산하는 impurity Σ p_k(1 − p_k) = 1 − Σ p_k². class가 둘이면 반반일 때 0.5로 가장 크다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| global average pooling | — | 전역 평균 풀링 | 구조 | feature map마다 모든 위치의 평균을 내어 (B, C, H, W)를 (B, C)로 줄이는, parameter 없는 layer. CNN 끝에서 feature map을 펴서 받는 fully connected layer 대신 쓴다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| global minimum | — | 전역 최솟값 | 수학 | 전체에서 함수 값이 가장 낮은 점 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| GPU | graphics processing unit | 그래픽 처리 장치 | 시스템 | 원래 그래픽용으로 개발된, 많은 계산을 나란히 하는 칩. deep learning의 학습과 inference에 널리 쓴다 | [1.6](../part01-big-picture/01-06-industry-stack.md), [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| GPU memory | — | GPU 메모리 | 시스템 | GPU에 달린 메모리. 학습할 때는 weight, gradient, optimizer 상태, activation이 모두 여기에 들어가야 한다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md), [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| gradient | — | 기울기 | 수학 | 입력이 여럿이고 출력이 scalar인 함수에서 partial derivative를 모두 모은 vector. 함수가 가장 빨리 커지는 방향을 가리키고, parameter와 shape가 같다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| gradient accumulation | — | 기울기 누적 | 학습과정 | 여러 micro-batch의 gradient를 차례로 구해 더한 뒤 parameter를 한 번 update하는 방법. 메모리에는 micro-batch 하나의 activation만 두고 더 큰 batch로 학습하는 효과를 내며, micro-batch마다 평균에 든 원소 수가 같고 batch 통계를 쓰는 layer가 없을 때 큰 batch와 같은 gradient가 된다 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| gradient boosting | gradient tree boosting, gradient boosting machine(GBM), gradient boosted regression tree(GBRT) | 그레이디언트 부스팅 | 학습과정 | 각 단계에서 loss의 예측에 대한 음의 gradient(squared loss에서는 residual)에 작은 regression tree를 맞춰 더하는 boosting | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| gradient checking | gradient check | 기울기 검사 | 학습과정 | 직접 구현한 gradient를 finite difference로 어림한 값과 비교해 구현이 맞는지 확인하는 일. 반올림 오차에 묻히지 않게 float64로 하고, PyTorch에서는 torch.autograd.gradcheck가 한다 | [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| gradient clipping | — | 기울기 클리핑 | 학습과정 | parameter update 바로 전에 너무 큰 gradient를 줄이는 일. 전체 norm이 threshold를 넘으면 방향은 두고 norm만 threshold로 줄이는 방식과 원소마다 범위를 자르는 방식이 있다. exploding gradient에는 돕지만 vanishing gradient에는 돕지 않는다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| gradient descent | steepest descent | 경사 하강법 | 학습과정 | gradient의 반대 방향으로 parameter를 조금씩 옮겨 loss를 줄이는 방법 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md), [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| graph | — | 그래프 | 데이터 | node(vertex)의 집합과 node 쌍을 잇는 edge의 집합으로 이뤄진 데이터. node에는 정해진 순서가 없다. node feature는 행마다 node 하나인 (n, F) matrix로, 연결은 adjacency matrix나 edge list로 나타낸다. 예: 분자, 소셜 네트워크 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| graph convolutional network | GCN | — | 구조 | Kipf·Welling의 GNN. self-loop를 더한 adjacency를 degree로 normalize한 Â = D̃^(-1/2)(A + I)D̃^(-1/2)를 layer마다 곱해 H' = φ(Â H Wᵀ)를 계산한다. 모든 node에 같은 W를 쓰고, layer k개면 k hop 안의 node 정보가 섞인다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| graph neural network | GNN | 그래프 신경망 | 구조 | graph를 입력으로 받아, node마다 이웃의 feature를 합·평균처럼 순서와 상관없는 연산으로 모은 뒤 node 표현을 갱신하는 layer를 쌓은 neural network. node 순서를 바꾸면 출력도 같은 순서로 바뀐다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| ground truth | — | — | 데이터 | 실제로 일어난 일, 곧 모델을 평가할 때 기준으로 삼는 현실. dataset에서는 보통 사람이 붙인 label이 그 자리에 놓이고, 언제나 완전히 참은 아니다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| group normalization | GroupNorm, GN | 그룹 정규화 | 구조 | channel을 group으로 나눠 예제마다 group 안의 평균과 variance로 normalize하는 layer. batch 크기와 상관없고, group이 하나면 layer normalization과 같다 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| GRU | gated recurrent unit | 게이트 순환 유닛 | 구조 | reset gate와 update gate 둘로 hidden state 하나를 갱신하는 RNN. update gate가 앞 hidden state를 얼마나 그대로 넘길지 정하고, cell state는 따로 두지 않는다 | [5.3](../part05-architectures/05-03-rnn.md) |
| hard parameter sharing | — | — | 구조 | multi-task learning에서 hidden layer를 모든 task가 공유하고 task마다 output layer(head)를 따로 두는 방식. task마다 모델을 두고 parameter끼리 가깝게 regularize하는 soft parameter sharing과 구분한다 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| harmonic mean | — | 조화 평균 | 수학 | 역수의 평균의 역수. 두 값 a, b이면 2ab/(a + b)이고, 작은 값에 끌린다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| He initialization | Kaiming initialization | — | 학습과정 | ReLU가 pre-activation의 절반을 0으로 만드는 것을 반영해 weight의 variance를 2/n_in(n_in은 layer의 입력 수)으로 두는 weight initialization. ReLU를 쌓아도 activation의 크기가 layer마다 줄거나 커지지 않게 한다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| head | — | — | 구조 | 모델 끝에서 최종 출력을 만드는 부분. task에 맞춰 바꿔 단다. multi-head attention 안의 attention head와는 다른 개념이다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 6.4 |
| Hessian | Hessian matrix | 헤세 행렬 | 수학 | 함수의 2차 partial derivative를 모은 matrix. 방향마다 함수가 얼마나 휘는지 담고, 그 eigenvalue가 gradient descent에 알맞은 learning rate의 규모를 정한다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| hidden layer | — | 은닉층 | 구조 | neural network에서 입력과 output layer 사이에 있는 layer. 학습 데이터가 이 layer의 출력을 직접 정해 주지 않고, 학습이 쓸모 있는 feature를 만들게 한다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| hidden state | — | 은닉 상태 | 구조 | 두 뜻으로 쓴다. ① RNN이 time step마다 지금 입력과 앞의 hidden state로 계산해 다음 time step으로 넘기는 vector. 지금까지 읽은 입력의 고정 크기 요약이다(5.3). ② Transformer 등에서 layer가 token마다 내는 중간 vector. 모으면 shape가 (B, T, D)다(5.4) | [5.3](../part05-architectures/05-03-rnn.md), [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| holdout data | holdout set | — | 평가 | 학습에 일부러 쓰지 않고 떼어 둔 예제. validation set과 test set이 그 예다 | [3.4](../part03-ml-basics/03-04-data-splits.md) |
| Huber loss | — | 후버 손실 | 수학 | 오차의 절댓값이 δ보다 작으면 오차 제곱의 절반, 아니면 δ × (오차의 절댓값 − δ/2)인 regression loss. 예측에 대한 derivative를 −δ와 δ 사이로 잘라 MSE보다 outlier에 덜 끌린다. PyTorch의 Smooth L1 loss는 이것을 δ로 나눈 것이다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| Hugging Face Hub | — | — | 시스템 | 모델과 dataset을 Git 저장소로 올려 두고 내려받게 하는 곳. 저장소마다 revision을 고정해 받을 수 있다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| hyperparameter | — | 하이퍼파라미터 | 학습과정 | 학습 알고리즘의 동작을 정하지만 학습 알고리즘 자신은 고치지 않는 설정. 학습을 시작하기 전에 정한다. 예: learning rate, layer 수 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| hypothesis space | hypothesis class | 가설 공간 | 학습과정 | 학습 알고리즘이 답으로 고를 수 있는 함수의 집합. 모델의 틀이 정하고, 학습은 그 안에서 parameter 값을 고른다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| i.i.d. | independent and identically distributed | 독립 동일 분포 | 데이터 | 데이터의 예제들이 서로 independent하고 모두 같은 distribution에서 뽑혔다는 가정 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| identity matrix | — | 단위 행렬 | 수학 | 왼쪽 위에서 오른쪽 아래로 가는 대각선의 원소가 모두 1이고 나머지가 0인 정사각 matrix. 곱한 vector를 바꾸지 않는다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| image classification | — | 이미지 분류 | 과제 | 사진 전체에 class 하나를 매기는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.2 |
| image-text-to-text | — | — | 과제 | 이미지와 글을 받아 글을 내는 task. language model에 이미지를 받는 부분을 이어 붙인 VLM이 이 task를 한다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.2 |
| impurity | — | 불순도 | 수학 | decision tree의 node에 든 예제가 여러 class로 얼마나 섞였는지를 재는 값. 한 class뿐이면 0이다. Gini impurity와 entropy를 흔히 쓴다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| in-context learning | — | — | 학습과정 | weight를 바꾸지 않고 prompt에 넣은 설명과 예시만으로 원하는 동작을 끌어내는 것 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.2 |
| independence | independent | 독립 | 수학 | 두 random variable의 joint probability가 모든 값에서 각자의 확률의 곱이 되는 성질. 한쪽 값을 알아도 다른 쪽의 확률이 바뀌지 않는다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| inference | — | 추론 | 시스템 | 학습된 모델의 weight를 고정한 채 새 입력의 출력을 계산하는 일 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 7.2, 13.2 |
| inference server | — | 추론 서버 | 시스템 | weight를 칩의 메모리에 올려 두고 들어오는 요청마다 inference를 돌려 결과를 돌려주는 서버 소프트웨어 | [1.6](../part01-big-picture/01-06-industry-stack.md), 13.2 |
| information gain | — | 정보 이득 | 수학 | 질문으로 예제를 나눴을 때 entropy가 줄어드는 양의 expectation. 부모의 entropy에서 자식 entropy를 예제 비율로 가중한 합을 뺀다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| information theory | — | 정보 이론 | 분야 | 정보의 양을 확률로 재는 수학 분야. entropy·cross-entropy·KL divergence가 여기서 나온다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| instance segmentation | — | 인스턴스 분할 | 과제 | 물체마다 그 물체에 속한 픽셀 묶음(mask)과 class를 출력하는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.7 |
| instruction tuning | — | — | 학습과정 | 지시를 따르도록 「지시 → 좋은 답」 데이터로 더 학습하는 것 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.3 |
| inter-annotator agreement | inter-rater agreement | 평가자 간 일치도 | 평가 | 사람 평가자들이 같은 labeling을 할 때 서로 얼마나 일치하는지의 측정. 예: Cohen's kappa | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| internal covariate shift | — | — | 학습과정 | 학습 중 앞 layer의 parameter가 바뀌어 layer 입력의 distribution이 바뀌는 현상. batch normalization 원 논문이 동기로 든 개념이고, BatchNorm의 효과를 이것으로 설명하는 데는 반론이 있다 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| interpolation | — | 보간 | 수학 | 알려진 값들 사이의 값을 추정해 채우는 일. upsampling에서는 가장 가까운 값을 복사하는 nearest나 이웃 값 사이를 선형으로 잇는 bilinear로 늘어난 칸을 parameter 없이 채운다 | [5.1](../part05-architectures/05-01-cnn.md) |
| invariance | — | 불변 | 수학 | 입력에 변환을 가해도 출력이 바뀌지 않는 성질. pooling은 representation이 작은 이동에 근사적으로 invariant해지도록 돕는다 | [5.1](../part05-architectures/05-01-cnn.md) |
| inverse matrix | — | 역행렬 | 수학 | 정방 matrix A에 앞뒤 어느 쪽으로 곱해도 identity matrix가 되는 matrix A⁻¹. 모든 matrix에 있지는 않다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| inverted residual | — | — | 구조 | channel이 적은 입력을 1×1 convolution으로 넓히고 depthwise convolution으로 거른 뒤 activation function 없는 1×1 convolution으로 다시 좁히며, 좁은 쪽끼리 shortcut으로 잇는 block. MobileNetV2가 쓴다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| Jacobian | Jacobian matrix | 야코비 행렬 | 수학 | vector를 받아 vector를 내는 함수에서 출력 원소마다, 입력 원소마다의 partial derivative를 모은 matrix. 행이 출력, 열이 입력이다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| joint probability | — | 결합 확률 | 수학 | 두 개 이상의 random variable이 동시에 각자의 값을 가질 확률 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| joint training | — | — | 학습과정 | 여러 task의 데이터를 모두 모아 한꺼번에 학습하는 것. continual learning에서는 설정을 어기지만 목표로 삼을 기준 성능이 된다 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| k-means | — | k-평균 | 구조 | 점마다 가장 가까운 중심까지 거리 제곱의 합을 줄이는 clustering 알고리즘. 점을 가장 가까운 중심에 배정하는 단계와 중심을 배정된 점의 평균으로 옮기는 단계를 번갈아 하며, local minimum에 멈출 수 있다 | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| k-nearest neighbors | k-NN | k-최근접 이웃 | 구조 | 학습 데이터를 저장해 두고, 새 입력과 가장 가까운 학습 예제 k개의 다수결(classification)이나 평균(regression)으로 예측하는 non-parametric 모델 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| kernel | filter | 커널 | 구조 | convolution에서 입력 위로 옮겨 가며 거는 작은 weight 묶음. 출력 channel 하나를 만드는 filter는 (C_in, k, k)이고 입력 channel을 모두 본다 | [5.1](../part05-architectures/05-01-cnn.md) |
| key | — | 키 | 구조 | attention에서 각 위치가 무엇으로 찾아지는지 나타내는 vector. 입력에 weight matrix를 곱해 만들고, query와의 dot product가 그 위치의 score가 된다. 같은 위치의 value와 쌍을 이룬다 | [5.5](../part05-architectures/05-05-attention.md) |
| KL divergence | Kullback-Leibler divergence, relative entropy | KL 발산 | 수학 | 두 distribution p, q의 차이를 재는 양 Σ p log(p/q) = H(p, q) − H(p). 0 이상이고 두 distribution이 같을 때만 0이며, 순서를 바꾸면 값이 달라질 수 있어(대칭이 아니어서) 거리가 아니다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| knowledge base | — | 지식 베이스 | 분야 | 세상에 관한 지식을 형식 언어의 문장으로 적어 두고 논리 규칙으로 추론하게 하는 AI 방식 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| L2 penalty | L2 regularization, L2 parameter norm penalty | — | 학습과정 | loss에 parameter 제곱합의 상수배를 더하는 regularization 항. PyTorch SGD·Adam의 `weight_decay` 인자가 이것이다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md), [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| label | — | 라벨 | 데이터 | 입력마다 붙인 정답. 예: 사진에 붙인 「고양이」 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.3](../part01-big-picture/01-03-model-lifecycle.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), 6.9 |
| label smoothing | — | 라벨 스무딩 | 학습과정 | one-hot 정답을 uniform distribution과 섞은 (1 − ε) × 정답 + ε/K를 target으로 cross-entropy를 계산하는 방법. 모델이 정답 확률 1을 끝없이 좇지 않게 한다. 틀린 class에 ε/(K − 1)을 주는 식을 쓰는 문헌도 있다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| labeling | annotation | 라벨링 | 데이터 | 데이터마다 label을 붙이는 일 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 6.9 |
| labeling function | — | — | 데이터 | 예제 하나를 받아 사람이 짠 규칙이나 heuristic으로 label을 내거나 판단을 보류하는 함수. weak supervision에서 손으로 붙인 label 대신 쓴다. 예: Snorkel | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| language model | LM | 언어 모델 | 과제 | 글 속에서 token이 나올 확률을 계산하는 모델. 글을 만드는 language model은 흔히 앞의 token을 보고 다음 token의 확률을 계산해 글을 이어 쓴다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.2](../part01-big-picture/01-02-naming-axes.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), 7.2 |
| latent diffusion | — | 잠재 확산 | 방식 | 이미지의 픽셀이 아니라 autoencoder로 압축한 공간(latent 공간)에서 diffusion을 하는 방식. Stable Diffusion이 쓴다 | [1.5](../part01-big-picture/01-05-landmark-models.md), 11.5 |
| layer | — | 층 | 구조 | 같은 입력을 받아 나란히 계산하는 neuron의 묶음으로, neural network를 이루는 단계 하나. 결과를 다음 layer로 넘긴다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.2](../part01-big-picture/01-02-naming-axes.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| layer normalization | LayerNorm, LN | 층 정규화 | 구조 | 예제 하나 안에서 feature 축(PyTorch에서는 마지막 축들)의 평균과 variance로 normalize하고, 학습되는 γ·β로 다시 크기를 정하는 layer. batch와 상관없고 학습과 평가의 계산이 같다 | [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| leaky ReLU | — | — | 수학 | z < 0에서 0 대신 작은 slope a(예: 0.01)를 곱한 az를 내는 ReLU 변형. 모든 곳에서 gradient가 0이 아니다. a를 학습하는 parameter로 두면 PReLU다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| learned positional embedding | — | — | 구조 | 위치마다 하나씩 학습하는 vector의 표. 입력 embedding에 더해 위치 정보를 준다. 행 수가 받을 수 있는 최대 길이다. 원 논문에서 sinusoidal positional encoding과 거의 같은 결과를 냈다 | [5.6](../part05-architectures/05-06-transformer.md) |
| learning curve | loss curve, generalization curve | 학습 곡선 | 평가 | 학습이 진행되는 동안(반복이나 epoch에 따라) loss나 평가 지표를 그린 곡선 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md), [4.9](../part04-deep-learning/04-09-learning-curves.md) |
| learning rate | — | 학습률 | 학습과정 | gradient descent에서 parameter를 한 번에 얼마나 움직일지 정하는 양수 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md), [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| learning rate schedule | — | 학습률 스케줄 | 학습과정 | 학습 중 step이나 epoch에 따라 learning rate를 바꾸는 계획. 예: step decay, cosine annealing, warmup. 계획대로 learning rate를 바꾸는 객체를 scheduler라 한다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| learning to rank | — | 순위 학습 | 과제 | 여러 항목의 순서를 맞히도록 배우는 학습. 검색 결과 정렬에 쓴다 | [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| least squares | — | 최소 제곱법 | 수학 | 예측과 정답의 차이(residual)를 제곱해 더한 값을 가장 작게 하는 parameter를 찾는 문제, 또는 그 방법 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| likelihood | — | 가능도 | 수학 | 관측한 데이터를 고정하고, 모델이 그 데이터에 준 확률을 parameter의 함수로 본 것 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| linear combination | — | 선형 결합 | 수학 | vector 여러 개에 각각 scalar를 곱해 더한 것 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| linear model | — | 선형 모델 | 구조 | 출력이 parameter(weight)에 대해 linear인 모델. 입력에 nonlinear basis function을 씌워도 weight에 대해 linear면 linear model이다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| linear region | — | — | 구조 | ReLU network가 입력 공간을 나눈 조각 하나. 조각 안에서는 network 전체가 linear function이다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| linear regression | — | 선형 회귀 | 구조 | 입력 feature에 weight를 곱해 더하고 bias를 더한 값 wᵀx + b로 실수를 예측하는 모델 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| linear time invariance | LTI | 선형 시불변 | 수학 | 시스템이 linear이고 parameter가 시간에 따라 바뀌지 않는 성질. LTI인 SSM은 recurrence로도 kernel 하나의 convolution으로도 계산할 수 있다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| linearly independent | — | 선형 독립 | 수학 | vector 집합에서 어느 vector도 나머지 vector의 linear combination이 아닌 성질 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| LLM | large language model | 대규모 언어 모델 | 규모·활용 | parameter가 아주 많은 language model. 몇 개부터 large인지 정한 공식 기준은 없다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 7.2 |
| local minimum | — | 지역 최솟값 | 수학 | 가까운 주변의 모든 점보다 함수 값이 낮은 점. convex function이 아니면 global minimum이 아닐 수 있다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md), [4.7](../part04-deep-learning/04-07-training-stability.md) |
| log-likelihood | — | 로그 가능도 | 수학 | likelihood의 log. 서로 독립인 예제들의 확률의 곱이 log 확률의 합이 된다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| log-softmax | — | — | 수학 | softmax에 log를 씌운 함수 z_i − log Σ_j exp(z_j). 확률을 거치지 않고 logit에서 바로 계산해 underflow를 피하며, 정답 자리 값의 부호를 바꾸면 cross-entropy다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| logistic regression | — | 로지스틱 회귀 | 구조 | feature에 weight를 곱해 더한 값으로 두 부류 중 한쪽일 확률을 계산하는 고전 machine learning 모델 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| logit | — | 로짓 | 수학 | softmax에 넣기 전 모델이 class마다 낸 점수, 또는 이진 분류에서 sigmoid에 넣기 전의 점수 하나. 정규화하지 않은 실수다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| long-term dependency | — | 장기 의존성 | 데이터 | sequence에서 먼 time step의 입력이 지금 출력을 정하는 관계. BPTT에서 이 관계의 gradient는 Jacobian을 여러 번 곱해 전해지므로 대개 사라지고, RNN이 배우기 어렵다 | [5.3](../part05-architectures/05-03-rnn.md) |
| LoRA | low-rank adaptation | — | 학습과정 | 원래 weight는 고정하고, 작은 matrix 두 개의 곱으로 나타낸 변화량만 학습하는 PEFT 방법 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.4 |
| loss | loss function, cost function, error function | 손실 | 수학 | 모델의 출력이 정답과 얼마나 다른지 나타낸 값. 학습은 이 값을 줄이는 방향으로 weight를 고친다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.1](../part03-ml-basics/03-01-model-loss-optimization.md), [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| loss scaling | — | 손실 스케일링 | 시스템 | float16으로 학습할 때 backward 전에 loss에 큰 수를 곱해 작은 gradient가 0이 되지 않게 하고, update 전에 gradient를 그 수로 다시 나누는 방법. PyTorch의 GradScaler는 gradient에 inf나 NaN이 생기면 그 step을 건너뛰고 곱하는 수를 줄인다 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| LSTM | long short-term memory | 장단기 메모리 | 구조 | forget·input·output gate와 cell state를 둔 RNN. cell state를 앞 값에 forget gate를 곱하고 새 값을 더해 갱신하므로, 그 경로에서는 recurrent weight를 곱하지 않는다 | [5.3](../part05-architectures/05-03-rnn.md) |
| machine learning | ML | 머신러닝 | 분야 | 동작 규칙을 사람이 짜 넣지 않고 데이터에서 배우게 하는 AI의 방법 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| macro average | — | 매크로 평균 | 평가 | class마다 구한 metric을 같은 비중으로 산술 평균한 값. 드문 class의 성능이 크게 드러난다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| mask | — | 마스크 | 과제 | 두 뜻으로 쓴다. ① segmentation이 출력하는 것으로, 사진에서 한 물체나 한 class에 속한 픽셀을 표시한 것(1.2, 6.7). ② attention에서 score의 어느 칸을 softmax 전에 막을지 정하는 것. causal mask, padding mask 등이 있다(5.5) | [1.2](../part01-big-picture/01-02-naming-axes.md), [5.5](../part05-architectures/05-05-attention.md), 6.7 |
| masked language modeling | — | 마스크 언어 모델링 | 학습신호 | 입력 token의 일부를 가리고 문맥만으로 가린 token을 맞히게 하는 pre-training 목표. BERT가 쓴다 | [1.5](../part01-big-picture/01-05-landmark-models.md), 8.2 |
| master weight | master copy | — | 시스템 | mixed precision에서 optimizer update에 쓰려고 따로 두는 weight의 fp32 사본 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| matrix | — | 행렬 | 수학 | 숫자를 행과 열로 늘어놓은, axis가 2개인 배열 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| matrix multiplication | — | 행렬 곱 | 수학 | (m, n) matrix와 (n, p) matrix에서 행과 열의 dot product를 모아 (m, p) matrix를 만드는 계산. layer 계산의 중심이다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| maximum likelihood estimation | MLE | 최대 가능도 추정 | 학습과정 | 관측한 데이터의 likelihood를 가장 크게 하는 parameter를 고르는 방법. 대부분의 supervised learning의 바탕이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| mean absolute error | MAE | 평균 절대 오차 | 평가 | 예측과 정답의 차이의 절댓값을 예제에 대해 평균한 값. 오차를 제곱하지 않아 MSE보다 outlier에 덜 흔들린다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| mean average precision | mAP | — | 평가 | object detection에서 쓰는 평가 지표. classification의 average precision과 이름이 겹치지만 따로 정의하며, 계산은 6.6에서 다룬다 | 6.6 |
| mean squared error | MSE | 평균 제곱 오차 | 평가 | 예측과 정답의 차이를 제곱해 예제에 대해 평균한 값. regression의 loss로 흔히 쓴다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md), [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| memory bandwidth | — | 메모리 대역폭 | 시스템 | 메모리에서 값을 읽고 쓰는 속도. neural network의 계산은 이 속도에 막히는 경우가 많다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| memory fragmentation | — | 메모리 단편화 | 시스템 | 빈 메모리가 조각나, 전체 여유가 충분해도 연속된 빈 공간이 모자라 큰 할당이 실패하는 상태 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| message passing | — | — | 구조 | GNN layer의 계산 틀. node마다 이웃에게서 message를 계산해 순서와 상관없는 연산으로 모으고, 모은 message와 자기 상태로 node 상태를 갱신한다. 이 step을 여러 번 반복하면 더 먼 node의 정보까지 들어온다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| micro average | — | 마이크로 평균 | 평가 | class마다의 TP·FP·FN을 모두 더해 metric을 한 번에 계산한 값. 예제마다 class가 하나인 multi-class classification에서 모든 class를 넣은 micro F1은 accuracy와 같다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| micro-batch | — | 마이크로배치 | 학습과정 | gradient accumulation에서 update 한 번에 쓸 batch를 나눠 차례로 계산하는 작은 batch. 여러 micro-batch의 gradient를 모은 것이 그 update의 gradient가 된다 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| mini-batch | — | 미니배치 | 학습과정 | 학습 데이터에서 뽑아 loss와 gradient를 한 번에 함께 계산하는 예제 묶음. 보통 batch 하나에 parameter update가 한 번이다. 이 책은 batch와 같은 뜻으로 쓰고, training set 전체를 한 번에 쓰는 경우는 full batch라 부른다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| mixed precision | — | 혼합 정밀도 | 시스템 | 계산은 주로 16비트 형식으로 하고, weight를 고칠 때 쓰는 사본 같은 일부는 32비트로 두고 학습하는 방식 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| ML lifecycle | machine learning lifecycle | ML 수명 주기 | 학습과정 | 문제 정의·데이터 수집·labeling·학습·평가·배포·모니터링으로 이어지고, 문제가 보이면 앞 단계로 돌아가는 모델 개발의 전체 흐름 | [1.3](../part01-big-picture/01-03-model-lifecycle.md) |
| MLLM | multimodal large language model | 멀티모달 대규모 언어 모델 | 분야 | LLM이 글 밖의 modality, 특히 이미지를 받도록 넓힌 모델. 이미지와 글을 받아 글을 내는 모델을 이렇게 부르는 문헌이 있다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.2 |
| modality | — | 모달리티 | 분야 | 글·이미지·음성·영상 같은 데이터의 종류 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.7 |
| model card | — | 모델 카드 | 규모·활용 | 학습한 모델을 공개할 때 함께 내놓는 짧은 설명 문서. 평가 결과와 생각한 쓰임 같은 정보를 담는다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| model repository | — | 모델 저장소 | 시스템 | Hugging Face Hub에서 모델 하나의 weight 파일, 설정 파일, tokenizer 파일, model card를 담은 Git 저장소 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| model selection | — | 모델 선택 | 학습과정 | 후보 모델(같은 학습의 epoch별 checkpoint나 hyperparameter가 다른 여러 학습) 가운데 하나를 validation set에서 잰 점수로 고르는 일. 고르기에 쓴 점수는 부풀려지므로 성능은 고르기가 끝난 뒤 test set에서 잰다 | [4.10](../part04-deep-learning/04-10-checkpoints-selection.md) |
| moment | — | 적률 | 수학 | 확률 변수 거듭제곱의 expectation. Adam은 gradient의 1차 moment(평균)와 2차 moment(제곱의 평균)를 어림해 parameter마다 걸음을 정한다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| momentum | — | 모멘텀 | 학습과정 | 지난 gradient를 오래된 것일수록 지수적으로 작은 비중으로 쌓은 velocity를 두고 그 방향으로 parameter를 옮기는 update rule. 부호가 꾸준한 방향의 걸음은 최대 1/(1 − α)배로 커지고 오가는 방향에서는 velocity가 쌓이지 않는다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| moving average | — | 이동 평균 | 수학 | 차례로 나오는 값에서 직전 k개처럼 window를 옮겨 가며 구한 평균. 학습 로그에서 step loss의 흔들림을 줄여 추세를 보는 데 쓴다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| MPS | — | — | 시스템 | Metal을 써서 macOS 기기의 GPU에서 계산하게 하는 PyTorch의 device(mps). float64를 지원하지 않는다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| multi-class classification | — | 다중 클래스 분류 | 과제 | class가 셋 이상이고 예제마다 그중 하나를 정하는 classification | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| multi-head attention | — | — | 구조 | D 차원을 head h개로 나눠 head마다 따로 attention을 하고, 결과를 이어 붙여 출력 projection을 곱하는 attention. 나란히 계산하는 attention 하나하나를 attention head라 한다. parameter는 head 수와 상관없이 4D² + 4D개다 | [5.5](../part05-architectures/05-05-attention.md) |
| multi-label classification | — | 다중 라벨 분류 | 과제 | 예제 하나에 class를 여러 개 붙일 수 있는 classification | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| multi-task learning | — | 다중 과제 학습 | 학습과정 | 여러 task를 한 모델로 함께 배우는 방식 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| multilayer perceptron | MLP, feedforward neural network, feedforward network | 다층 퍼셉트론 | 구조 | fully connected layer를 activation function을 사이에 두고 여러 겹 쌓아, 앞 layer의 출력을 다음 layer의 입력으로 한 방향으로만 넘기는 기본 neural network 구조 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| multimodal | — | 멀티모달 | 분야 | 둘 이상의 modality를 함께 다루는 것 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.2 |
| nat | — | — | 수학 | 자연로그로 잰 정보량의 단위. 확률 1/e인 사건의 정보량이 1 nat이다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| natural language processing | NLP | 자연어 처리 | 분야 | 사람의 언어로 쓴 글을 다루는 AI 분야 | [1.2](../part01-big-picture/01-02-naming-axes.md) |
| negative log-likelihood | NLL | 음의 로그 가능도 | 학습과정 | log-likelihood에 음수를 붙인 값. 이것을 줄이는 것이 maximum likelihood와 같아 loss로 쓴다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md), [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| negative transfer | — | 부정적 전이 | 학습과정 | 관련이 적은 task와 정보를 공유한 탓에 오히려 성능이 나빠지는 현상 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| Nesterov momentum | Nesterov's accelerated gradient(NAG) | — | 학습과정 | momentum에서 gradient를 지금 velocity만큼 먼저 간 점에서 계산하는 변형 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| neural network | — | 신경망 | 구조 | 단순한 계산 layer를 여러 겹 이어 붙인 모델. 뇌의 신경세포에서 이름을 따왔지만 뇌를 흉내 낸 모형은 아니다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.2](../part01-big-picture/01-02-naming-axes.md), [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| neuron | unit | 뉴런 | 구조 | 입력에 weight를 곱해 더하고 bias를 더한 값에 activation function을 씌워 값 하나를 내는 neural network의 계산 단위. 같은 입력을 받는 neuron을 나란히 둔 것이 layer다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| next-token prediction | — | 다음 토큰 예측 | 학습신호 | 앞의 token들을 보고 다음 token을 맞히는 학습 목표. language model pre-training의 기본 방식이다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 8.2 |
| noise | — | 잡음 | 데이터 | 데이터에 섞인 무작위 값. diffusion model은 noise를 더하고 제거하며 배운다. 학습에서는 batch마다 다른 예제로 잰 gradient·loss의 무작위 흔들림도 noise라 부른다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [4.1](../part04-deep-learning/04-01-batch-step-epoch.md), 11.5 |
| non-IID | — | — | 데이터 | 데이터를 나눠 가진 client마다 distribution이 달라, i.i.d. 가정이 client 단위로 성립하지 않는 상태. federated learning에서 흔하다 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| non-parametric | nonparametric | 비모수 | 구조 | parameter 수가 데이터를 보기 전에 정해져 있지 않고, 모델의 크기가 학습 데이터에 따라 커질 수 있는 모델의 성질 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| norm | — | 노름 | 수학 | vector의 크기를 0 이상의 값으로 재는 함수. L2 norm은 원점에서 그 점까지의 거리다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| normal distribution | Gaussian distribution | 정규 분포 | 수학 | 평균 μ와 standard deviation σ로 정해지는 종 모양의 continuous distribution. μ = 0, σ = 1이면 standard normal distribution이라 한다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| normal equations | — | 정규 방정식 | 수학 | least squares 문제에서 gradient가 0이라는 조건을 정리한 연립방정식 XᵀXθ = Xᵀy. 풀면 linear regression의 closed-form solution이 나온다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| normalization | — | 정규화 | 데이터 | feature 값의 범위를 −1~+1, 0~1, Z-score 같은 표준 범위로 바꾸는 일. 수치 feature의 범위가 비슷하면 모델이 보통 더 빨리 학습한다. 모델 안 layer가 하는 normalization은 batch normalization·layer normalization 행을 본다 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| NumPy | — | — | 시스템 | Python에서 여러 axis의 숫자 배열을 계산하는 라이브러리. 반복을 미리 컴파일된 코드 안에서 처리한다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| object detection | — | 객체 검출 | 과제 | 사진 속 물체마다 위치(bounding box)·class·confidence score를 출력하는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.5 |
| objective function | criterion | 목적 함수 | 수학 | optimization에서 최소 또는 최대로 만들려는 함수. 최소로 만들 때는 loss·cost function이라고도 부른다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| odds | — | 오즈 | 수학 | 확률 p에 대해 p/(1 − p). positive의 loss에 weight w를 곱하면 최적 예측의 odds가 w배가 된다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| offline inference | static inference | 오프라인 추론 | 시스템 | 미리 한꺼번에 예측을 계산해 저장해 두고, 요청이 오면 저장한 결과를 꺼내 주는 방식 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 13.2 |
| offline learning | — | 오프라인 학습 | 학습과정 | 미리 모아 둔 데이터로만 학습하는 방식 | [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| one-hot encoding | — | 원-핫 인코딩 | 데이터 | 범주 하나를 길이가 범주 수인 vector로 나타내되, 그 범주의 자리만 1이고 나머지는 0으로 두는 방법 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| one-vs-rest | OvR | — | 평가 | class가 여럿일 때 class마다 그 class를 positive, 나머지 전체를 negative로 둔 binary 문제로 나눠 계산하는 방식. 여러 class의 AUC는 class마다 나머지 전체에 대한 AUC를 구해 평균한다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| online inference | dynamic inference | 온라인 추론 | 시스템 | 요청이 올 때마다 그 자리에서 모델을 돌려 결과를 돌려주는 방식 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 13.2 |
| online learning | — | 온라인 학습 | 학습과정 | offline learning과 짝을 이루는 방식으로, 학습 데이터가 다 모이기 전에 모델을 쓰기 시작하고 쓰는 동안 새로 들어오는 데이터로 모델을 자주 또는 계속 고친다. language model post-training에서는 학습 중인 모델이 방금 만든 답에 피드백을 받으며 배우는 방식을 가리키기도 한다 | [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| open source AI | — | 오픈소스 AI | 규모·활용 | OSI의 Open Source AI Definition 1.0이 정한 AI 시스템. 사용·연구·수정·공유의 자유를 주고, 학습 데이터 정보·코드·parameter를 함께 내놓아야 한다 | [1.6](../part01-big-picture/01-06-industry-stack.md), 13.5 |
| open-weight model | open weights | 오픈 가중치 모델 | 규모·활용 | weight 파일을 받아 자기 장치에서 돌릴 수 있게 공개된 모델. 코드·학습 데이터의 공개 여부와 라이선스는 따로 본다 | [1.6](../part01-big-picture/01-06-industry-stack.md), 13.5 |
| operating point | — | 동작점 | 평가 | threshold 하나를 정했을 때 ROC curve나 PR curve 위에서 모델이 놓이는 점 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| optimization | — | 최적화 | 학습과정 | 함수의 값을 가장 작게 또는 크게 만드는 입력을 찾는 일. 학습은 loss를 최소로 하는 parameter를 찾는 optimization이다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| optimizer | — | 옵티마이저 | 학습과정 | gradient로 parameter를 고치는 규칙, 또는 그 규칙을 구현한 객체. 예: SGD, Adam | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| orthogonal | — | 직교 | 수학 | 두 vector의 dot product가 0인 관계 | [3.2](../part03-ml-basics/03-02-build-linear-regression.md) |
| out of memory | OOM | 메모리 부족 | 시스템 | 학습이나 inference 중 필요한 메모리를 장치에서 할당하지 못해 실행이 실패하는 것. step 중 weight·gradient·optimizer 상태·activation·임시 값을 더한 사용량이 가장 큰 순간에 장치의 메모리를 넘으면 난다 | [4.8](../part04-deep-learning/04-08-gpu-memory.md) |
| outer product | — | 외적 | 수학 | 두 vector g, h에서 원소를 하나씩 골라 곱한 값을 모두 늘어놓은 matrix ghᵀ. rank가 1 이하다. layer 하나의 weight gradient는 예제마다의 오차 신호와 layer 입력의 outer product를 더한 것이다 | [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| outlier | — | 이상치 | 데이터 | 다른 값들에서 크게 벗어난 값 | [3.6](../part03-ml-basics/03-06-evaluation-design.md), [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| output layer | — | 출력층 | 구조 | neural network의 마지막 layer. 학습 데이터는 이 layer가 낼 값만 직접 정해 주고, 그 앞 layer들이 낼 값은 정하지 않는다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| over-smoothing | — | — | 학습과정 | GNN의 layer를 많이 쌓을수록 같은 connected component 안 node 표현이 서로 비슷해져, 다른 class의 node를 구별하기 어려워지는 현상. GCN의 계산을 이웃 feature의 weighted average(Laplacian smoothing)를 거듭하는 것으로 보고 분석한다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| overfitting | — | 과적합 | 학습과정 | training error는 작지만 training error와 test error의 차이가 너무 큰 상태. 모델이 training set에만 있는 특징(noise 등)까지 맞춘 것이다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| overflow | — | 오버플로 | 수학 | 크기가 아주 큰 수가 부동소수점 계산에서 ∞나 −∞로 근사되는 것 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| oversampling | — | 오버샘플링 | 데이터 | class-imbalanced dataset에서 minority class의 예제를 여러 번 다시 써서 더 균형 잡힌 training set을 만드는 일. 같은 예제를 거듭 보므로 overfitting을 조심한다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| padding | — | 패딩 | 구조 | convolution이나 pooling 전에 입력 가장자리에 값(보통 0)을 덧대는 것. 출력 크기를 kernel 크기와 따로 정할 수 있게 한다. sequence에서는 batch 안의 길이를 맞추려고 짧은 sequence 뒤에 뜻 없는 token을 덧대는 것을 가리킨다 | [5.1](../part05-architectures/05-01-cnn.md), [5.5](../part05-architectures/05-05-attention.md) |
| padding mask | — | — | 구조 | batch 안 짧은 sequence의 padding 위치를 attention이 key로 보지 않도록, score의 그 열을 softmax 전에 막는 mask | [5.5](../part05-architectures/05-05-attention.md) |
| panoptic segmentation | — | 파놉틱 분할 | 과제 | 모든 픽셀에 class를 매기고, 셀 수 있는 물체의 픽셀에는 물체 번호까지 매기는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.7 |
| param group | parameter group | — | 학습과정 | optimizer 안에서 learning rate·weight decay 같은 설정을 함께 쓰는 parameter의 묶음. PyTorch에서는 optimizer에 넘기는 dict 하나가 group 하나다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| parameter | — | 파라미터 | 구조 | 모델 안에서 학습으로 정해지는 숫자를 통틀어 부르는 말. weight가 여기에 속한다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| parameter sharing | tied weights | 파라미터 공유 | 구조 | 같은 parameter를 모델 안 여러 곳에 쓰는 것. convolution은 kernel 하나를 입력의 모든 위치에 써서 parameter 수를 입력 크기와 떼어 놓는다. 계산량은 줄이지 않는다 | [5.1](../part05-architectures/05-01-cnn.md) |
| partial derivative | — | 편미분 | 수학 | 입력이 여럿인 함수에서 변수 하나만 바꾸고 나머지는 고정할 때의 derivative | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md) |
| patch | — | 패치 | 데이터 | 이미지를 잘게 자른 작은 조각. ViT는 patch를 token처럼 늘어놓아 입력한다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.3 |
| patch embedding | — | — | 구조 | 이미지를 p × p patch로 잘라 편 vector(길이 C·p²)에 모든 patch가 함께 쓰는 linear projection을 걸어 얻은 D차원 vector. kernel과 stride가 p인 convolution과 같은 계산이다. ViT의 입력이 이것이다 | [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| patience | — | — | 학습과정 | early stopping에서 지켜보는 validation 지표가 나아지지 않아도 기다리는 평가 횟수. 개선 없이 이 횟수를 채우면 학습을 멈춘다. 세는 단위(epoch, 평가 호출)와 경계(이상, 초과)는 구현마다 다르다 | [4.10](../part04-deep-learning/04-10-checkpoints-selection.md) |
| PEFT | parameter-efficient fine-tuning | 효율적 파인튜닝 | 학습과정 | full fine-tuning보다 훨씬 적은 parameter만 학습하는 fine-tuning 방법을 통틀어 부르는 말. 예: 원래 weight를 고정하고 작은 weight를 덧붙이는 LoRA | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.4 |
| perceptron | — | 퍼셉트론 | 구조 | 입력의 weighted sum이 양수인지 음수인지로 두 범주를 가리는 역사적 linear model. 예제로부터 weight를 학습할 수 있는 첫 모델이었고, multilayer perceptron이라는 이름에 남아 있다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| performance measure | — | 성능 척도 | 평가 | Mitchell의 학습 정의에서 성능을 재는 기준. 예: 맞힌 비율, 이긴 비율 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md) |
| permutation equivariance | — | — | 수학 | 입력의 위치(행) 순서를 바꾸면 출력도 같은 순서로 바뀔 뿐인 성질. equivariance에서 변환이 순서 바꾸기인 경우다. mask와 위치 정보가 없는 Transformer block이 이 성질을 가져 위치 정보를 따로 넣는다. GNN layer도 이 성질을 가지며, graph에서는 adjacency의 행과 열도 함께 바꿔 F(PX, PAPᵀ) = PF(X, A)로 쓴다. 순서를 바꿔도 출력이 그대로인 것은 permutation invariance다(5.9) | [5.6](../part05-architectures/05-06-transformer.md), [5.9](../part05-architectures/05-09-other-architectures.md) |
| permutation matrix | — | 순열 행렬 | 수학 | identity matrix의 행 순서를 바꾼 matrix. 왼쪽에 곱하면 행 순서를 바꾼다. graph의 node 순서를 바꾸면 node feature X는 PX, adjacency는 PAPᵀ가 된다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| plain network | — | — | 구조 | residual connection 없이 layer를 차례로 쌓은 network. ResNet 논문이 같은 depth의 residual network와 비교하려고 부른 이름이다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| plateau | — | — | 수학 | gradient가 0에 가까운 넓고 평평한 loss 영역. 그 안에서는 gradient descent가 거의 움직이지 않아 학습이 멈춘 것처럼 보인다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| policy | — | 정책 | 학습신호 | reinforcement learning에서 상황마다 어떤 action을 고를지 정하는 행동 방식. language model에서는 모델 자체가 policy다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.1 |
| pooling | — | 풀링 | 구조 | 창 안 값을 최댓값(max pooling)이나 평균(average pooling) 같은 요약 통계 하나로 바꾸는 layer. parameter가 없고 channel마다 따로 계산하며, 보통 가로세로 크기를 줄인다 | [5.1](../part05-architectures/05-01-cnn.md) |
| positional encoding | — | 위치 인코딩 | 구조 | 넓게는 Transformer의 입력 embedding에 더해 위치 정보를 주는 같은 차원의 vector 전체. 이 책은 원 논문처럼 진동수가 다른 sine·cosine으로 정한 고정값(sinusoidal positional encoding)을 가리키고, 위치마다 학습하는 표는 learned positional embedding이라 부른다 | [5.6](../part05-architectures/05-06-transformer.md) |
| positive class | — | 양성 클래스 | 평가 | 평가에서 찾으려는 쪽의 class. 예: 흠집, 스팸, 종양. 나머지를 negative class라 한다. 바라지 않는 결과일 때가 많다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| post-norm | Post-LN | — | 구조 | Transformer block에서 sublayer 출력을 입력에 더한 뒤 layer normalization을 하는 구성, LN(x + F(x)). 원 논문의 block이 이 꼴이고 block 출력이 언제나 normalization을 지난다. pre-norm과 대비된다 | [5.6](../part05-architectures/05-06-transformer.md) |
| post-training | — | 사후학습 | 학습과정 | pre-training 뒤 모델을 다듬는 학습을 통틀어 부르는 업계 관례 용어. SFT·preference optimization·reinforcement learning을 포함한다 | [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| posterior probability | — | 사후 확률 | 수학 | 입력 x를 본 뒤 그 입력이 class C_k일 conditional probability. 잘못 분류할 확률을 최소로 하려면 이 값이 가장 큰 class를 고르고, 비용이 다르면 loss로 가중한 기대 손실이 가장 작은 class를 고른다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| PPO | proximal policy optimization | — | 학습과정 | policy를 한 번에 너무 크게 바꾸지 않도록 제한하며 학습하는 reinforcement learning 알고리즘. RLHF에서 널리 쓴다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.3 |
| PR curve | precision-recall curve | 정밀도-재현율 곡선 | 평가 | threshold를 바꿔 가며 가로축에 recall, 세로축에 precision을 찍은 곡선. 무작위 baseline은 높이가 positive 비율인 수평선이다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| pre-activation | — | — | 구조 | layer에서 activation function에 넣기 전의 값 z = Wh + b. 여기에 activation function을 씌운 값이 activation이다. ResNet에서는 BN과 ReLU를 weight layer 앞에 두는 block 구성(pre-activation Residual Unit)을 가리키기도 한다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md), [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| pre-norm | Pre-LN | — | 구조 | Transformer block에서 sublayer로 들어가는 입력에만 layer normalization을 하고 그 출력을 입력에 더하는 구성, x + F(LN(x)). 덧셈 경로에 normalization이 없어 쌓은 block 뒤에 마지막 layer normalization을 하나 더 둔다. post-norm과 대비된다 | [5.6](../part05-architectures/05-06-transformer.md) |
| pre-trained model | — | 사전학습 모델 | 규모·활용 | pre-training을 마친 모델. fine-tuning의 출발점이 된다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), 8.1 |
| pre-training | — | 사전학습 | 학습과정 | 큰 데이터로 넓고 일반적인 representation을 먼저 배우는 단계 | [1.2](../part01-big-picture/01-02-naming-axes.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), 8.1 |
| precision | positive predictive value(PPV) | 정밀도 | 평가 | classification metric. positive로 예측한 것 가운데 실제 positive의 비율 TP/(TP + FP). 부동소수점 dtype의 정밀도와 다른 개념이다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| prediction bias | — | 예측 편향 | 평가 | 예측의 평균이 label 평균에서 얼마나 떨어져 있는지. downsampling으로 class 비율을 바꿔 학습하면 생기므로 upweighting으로 되돌린다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| preference | — | 선호 | 데이터 | 두 결과 중 어느 쪽이 나은지 고른 판단 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.4 |
| preference learning | — | 선호 학습 | 학습신호 | 두 결과 중 어느 쪽이 나은지 비교한 데이터로 배우는 학습 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.4 |
| preference optimization | — | 선호 최적화 | 학습과정 | preference pair로 모델을 바로 최적화하는 post-training 방법을 통틀어 부르는 말. DPO가 대표적이다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.5 |
| preference pair | — | 선호 쌍 | 데이터 | 같은 입력에 대한 두 답과, 그중 어느 쪽이 나은지의 판단을 묶은 데이터 한 건 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.4 |
| preference-based reinforcement learning | PbRL | 선호 기반 강화 학습 | 학습신호 | 숫자 reward 대신 두 결과의 비교(preference)를 신호로 받아 reinforcement learning 문제를 푸는 방법들. RLHF가 여기에 든다 | [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| prefix LM | — | — | 구조 | 입력 부분(prefix)에는 fully-visible mask를, 그 뒤 target 부분에는 causal mask를 쓰는 decoder-only 구조. fully-visible mask는 모든 위치가 입력 전체를 보게 하는 mask이고, 두 mask를 합친 것을 prefix mask라 한다 | [5.7](../part05-architectures/05-07-encoder-decoder.md) |
| pretext task | — | — | 학습신호 | self-supervised learning에서 label 없는 데이터로 정답을 자동으로 만들 수 있게 고른 학습 task. 그 자체보다 그 학습으로 얻는 representation이 목적이다. 예: 다음 token 맞히기, 가린 token 맞히기 | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| principal component analysis | PCA | 주성분 분석 | 구조 | 원래 입력보다 낮은 차원의 표현을 배우는 unsupervised learning 알고리즘. dimensionality reduction의 대표 알고리즘이다 | [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| probability density function | PDF | 확률 밀도 함수 | 수학 | continuous random variable의 distribution을 나타내는 함수. 값은 0 이상이고 전체 적분이 1이며, 1보다 클 수 있다. 구간에 들 확률은 그 구간의 넓이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| probability distribution | — | 확률 분포 | 수학 | 가능한 값마다 확률(continuous random variable이면 밀도)을 매긴 것. 확률을 모두 더하거나 밀도를 적분하면 1이다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| probability mass function | PMF | 확률 질량 함수 | 수학 | discrete random variable의 값마다 확률을 주는 함수. 값은 0과 1 사이이고 모두 더하면 1이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| projection | — | 투영 | 구조 | vector에 matrix를 곱해(보통 linear layer로) 다른 차원의 vector로 바꾸는 것. ResNet의 projection shortcut, attention에서 query·key·value를 만드는 linear layer가 그 예다 | [5.2](../part05-architectures/05-02-vgg-resnet.md), [5.5](../part05-architectures/05-05-attention.md) |
| prompt | — | 프롬프트 | 규모·활용 | 모델에 넣는 지시나 질문. 보통 글이고, SAM처럼 점·box 같은 위치 정보를 prompt라 부르는 모델도 있다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.2 |
| pseudo-label | — | — | 데이터 | 사람이 아니라 모델이 예측해서 붙인 label | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.6 |
| PyTorch | — | — | 시스템 | 이 책이 쓰는 deep learning framework. tensor 계산을 바로 실행하고 automatic differentiation과 GPU 가속을 제공한다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| query | — | 쿼리 | 구조 | attention에서 무엇을 찾는지 나타내는 vector. 입력에 weight matrix를 곱해 만들고, 모든 key와의 dot product로 각 value의 비중을 정한다 | [5.5](../part05-architectures/05-05-attention.md) |
| random forest | — | 랜덤 포레스트 | 구조 | bootstrap sample마다 decision tree를 키우되 node마다 feature의 무작위 부분 집합에서만 나누게 해 tree들을 서로 다르게 만든 뒤, 예측을 합치는 ensemble | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| random number generator | RNG | 난수 생성기 | 시스템 | 무작위처럼 보이는 수를 차례로 내는 장치. 같은 seed나 같은 상태에서 시작하면 같은 수열을 낸다 | [4.10](../part04-deep-learning/04-10-checkpoints-selection.md) |
| random variable | — | 확률 변수 | 수학 | 여러 값을 무작위로 가질 수 있는 변수. 값마다 얼마나 그럴듯한지는 probability distribution이 정한다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| rank | — | 계수 | 수학 | matrix에서 서로 linearly independent한 열을 최대 몇 개 고를 수 있는지로 이해할 수 있는 수. 배열의 axis 수를 tensor의 rank라 부르는 문서도 있어 구별해야 한다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| reasoning model | — | 추론 모델 | 규모·활용 | 답을 내기 전에 풀이 과정을 길게 생성하도록 학습해 수학·코드 같은 문제를 잘 풀게 한 language model | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.7 |
| recall | sensitivity, true positive rate(TPR) | 재현율 | 평가 | classification metric. 실제 positive 가운데 positive로 찾은 비율 TP/(TP + FN) | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| receptive field | — | 수용 영역 | 구조 | 출력 한 칸의 값이 달려 있는 입력의 영역. layer를 쌓을수록 넓어지고, 앞쪽 layer의 stride가 크면 더 빨리 넓어진다 | [5.1](../part05-architectures/05-01-cnn.md) |
| recurrence | — | — | 수학 | 앞 time step의 값으로 다음 값을 정하는 식. RNN의 h_t = f(h_(t-1), x_t), SSM의 h_t = Āh_(t-1) + B̄x_t가 그 예다 | [5.3](../part05-architectures/05-03-rnn.md), [5.9](../part05-architectures/05-09-other-architectures.md) |
| regression | — | 회귀 | 과제 | 입력이 주어질 때 실수 값 하나를 예측하는 task | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| regularization | — | 규제 | 학습과정 | training error가 아니라 generalization error를 줄이려는 의도로 학습 알고리즘에 가하는 수정. 예: weight decay, early stopping | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md), [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| reinforcement learning | RL | 강화 학습 | 학습신호 | 정답 대신 고른 action의 결과에 대한 reward를 받아, reward가 커지도록 policy를 고치는 학습. 이름이 이 신호와 함께, action이 스스로 학습 데이터를 만드는 배우는 방식까지 가리킨다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.3](../part03-ml-basics/03-03-learning-signals.md), 10.1 |
| reliability diagram | — | — | 평가 | 예측을 confidence 구간으로 나눠 구간마다 실제 accuracy를 그린 그림. 완전히 calibration된 모델이면 대각선이 된다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| ReLU | rectified linear unit | — | 수학 | max{0, z}를 원소마다 적용하는 activation function. 양수에서 derivative가 1이고, hidden layer의 기본 선택으로 권장된다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| replay | — | — | 학습과정 | continual learning에서 새 task를 배울 때 저장해 둔(또는 생성 모델로 만든) 옛 task의 sample을 섞어 다시 학습해 forgetting을 줄이는 방법 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| representation | — | 표현 | 구조 | 모델 안에서 입력을 나타내는 숫자 배열. 학습이 잘 되면 비슷한 입력은 비슷한 representation을 갖는다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), 8.1 |
| representation learning | — | 표현 학습 | 분야 | feature를 사람이 고르지 않고 데이터에서 배우게 하는 machine learning | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), 8.1 |
| residual | — | 잔차 | 수학 | 두 뜻으로 쓴다. ① 예측과 정답의 차이. 이 책은 예측 − 정답으로 쓴다(정답 − 예측으로 쓰는 문헌도 있다). least squares는 그 제곱합을 가장 작게 한다(3.2). ② residual block이 학습하는 𝓕(x) = 𝓗(x) − x. 원하는 mapping 𝓗(x)와 입력 x의 차이다(5.2) | [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| residual block | — | 잔차 블록 | 구조 | layer 몇 개의 출력 F(x)에 입력 x를 더해 F(x) + x를 내는 block. ResNet은 3×3 convolution 둘의 basic block과 1×1·3×3·1×1 convolution의 bottleneck block을 쓰고, shape가 바뀌면 shortcut을 1×1 convolution(projection)이나 0 채우기로 맞춘다 | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| residual connection | shortcut connection(원 논문의 이름), skip connection | 잔차 연결 | 구조 | layer 몇 개를 건너뛰어, 그 layer들의 입력을 출력에 그대로 더하는 연결. ResNet이 내놓았다 | [1.5](../part01-big-picture/01-05-landmark-models.md), [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| retraining | — | 재학습 | 학습과정 | 새로 모은 데이터를 더해 모델을 다시 학습하는 것. 배포 뒤 성능이 떨어지면 한다 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 13.6 |
| revision | — | — | 시스템 | Hugging Face Hub 저장소의 한 버전을 가리키는 branch·tag·commit hash. 전체 길이의 commit hash로 고정하면 저장소가 바뀌어도 같은 파일을 받는다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| reward | — | 보상 | 학습신호 | reinforcement learning에서 action의 결과에 매기는 점수 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.1 |
| reward model | — | 보상 모델 | 학습과정 | 답이 얼마나 좋은지 점수를 매기도록 학습한 모델. RLHF에서 preference 데이터로 학습해 reward를 만든다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.4 |
| risk | — | 위험 | 수학 | data-generating distribution에 대한 loss의 expectation. 학습이 정말 줄이고 싶은 값이고, 학습 데이터의 평균 loss는 그 어림이다 | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| RLHF | reinforcement learning from human feedback | — | 학습과정 | 사람의 preference 비교로 reward model을 학습하고, 그 점수를 reward로 reinforcement learning하는 방법 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.4 |
| RMSProp | — | — | 학습과정 | AdaGrad의 gradient 제곱 누적을 exponential moving average로 바꿔, 오래된 gradient의 비중을 줄이며 parameter마다 learning rate를 나누는 optimizer | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| RNN | recurrent neural network | 순환 신경망 | 구조 | 순서가 있는 데이터를 한 칸씩 읽으며 앞에서 읽은 내용을 다음 칸으로 넘기는 neural network | [1.2](../part01-big-picture/01-02-naming-axes.md), [5.3](../part05-architectures/05-03-rnn.md) |
| ROC curve | receiver operating characteristic curve | ROC 곡선 | 평가 | threshold를 바꿔 가며 가로축에 false positive rate, 세로축에 true positive rate(recall)를 찍은 곡선. 무작위 classifier는 대각선 위에 놓인다 | [3.8](../part03-ml-basics/03-08-thresholds-curves.md) |
| root mean squared error | RMSE | 평균 제곱근 오차 | 평가 | MSE의 제곱근. regression의 오차 크기를 정답과 같은 단위로 나타낸다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| R² | coefficient of determination | 결정 계수 | 평가 | 1에서 (모델의 제곱 오차 합 ÷ 정답의 평균만 답하는 baseline의 제곱 오차 합)을 뺀 regression metric. 최고 1.0, 평균만 답하면 0.0이고 음수일 수 있다 | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| saddle point | — | 안장점 | 수학 | gradient가 0이지만 Hessian이 양과 음의 eigenvalue를 함께 가져, 한 단면에서는 local minimum, 다른 단면에서는 local maximum처럼 보이는 점 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| safetensors | — | — | 시스템 | tensor 이름·dtype·shape를 담은 JSON header와 숫자 바이트만으로 된 weight 파일 형식. pickle과 달리 불러올 때 코드를 실행하지 않는다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| sample mean | — | 표본 평균 | 수학 | distribution에서 뽑은 표본 값들의 평균. expectation을 어림하는 데 쓰고, 표본이 많을수록 expectation에 가까워진다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| sampling | — | 샘플링 | 수학 | probability distribution에서 값을 뽑는 일 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| saturation | — | 포화 | 수학 | 입력의 크기가 커지면 함수 값이 한 값에 붙고 derivative가 0에 가까워지는 것. sigmoid·tanh는 양쪽으로 포화한다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| scalar | — | 스칼라 | 수학 | 숫자 하나. axis가 0개인 배열이다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| scaled dot-product attention | — | — | 구조 | query와 key의 dot product를 √d_k로 나눈 score에 softmax를 씌워 value의 weighted average를 내는 attention. 식은 softmax(QKᵀ/√d_k)V이고, d_k는 query와 key의 차원이다 | [5.5](../part05-architectures/05-05-attention.md) |
| scan | — | — | 수학 | time step마다 앞 state로 다음 state를 차례로 계산하는 것. selective SSM은 parameter가 time step마다 달라 고정 kernel의 convolution 대신 scan으로 계산한다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| seed | — | 시드 | 시스템 | 난수 생성기의 출발값. 같은 seed를 주면 같은 난수 열이 다시 나온다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| segmentation | — | 분할 | 과제 | 사진의 픽셀마다 class를 매겨 물체의 모양까지 찾는 task를 통틀어 부르는 말 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.7 |
| selective state space model | selective SSM | — | 구조 | step 크기 Δ와 B·C를 입력에 따라 바꾸는 SSM. 지금 입력에 따라 state에 무엇을 들이고 남길지 고를 수 있지만, parameter가 time step마다 달라 고정 kernel의 convolution으로 계산할 수 없고 scan으로 계산한다. Mamba가 이것을 쓴 모델이다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| self-attention | — | — | 구조 | query·key·value를 모두 같은 sequence에서 만드는 attention. 출력 길이가 입력과 같고, 위치마다 같은 sequence의 모든 위치(causal mask가 있으면 앞 위치)의 정보를 섞는다 | [5.5](../part05-architectures/05-05-attention.md) |
| self-information | — | 자기 정보량 | 수학 | 사건 하나가 일어났을 때 얻는 정보량 −log P(x). 확률이 작을수록 크고, 확률 1인 사건은 0이다. independent한 사건의 정보량은 더해진다 | [2.4](../part02-math-and-tools/02-04-information-theory.md) |
| self-loop | — | — | 구조 | 두 뜻으로 쓴다. ① graph에서 node를 자기 자신과 잇는 edge. GCN은 adjacency에 identity matrix를 더해 넣는다(5.9). ② RNN 그림에서 어떤 값이 다음 time step의 자기 자신으로 이어지는 연결(5.3) | [5.3](../part05-architectures/05-03-rnn.md), [5.9](../part05-architectures/05-09-other-architectures.md) |
| self-supervised learning | — | 자기지도 학습 | 학습신호 | label 없는 데이터에서 정답 노릇을 할 것을 만들어 supervised learning처럼 배우는 학습. 예: 다음 단어 맞히기, 가린 부분 맞히기 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| self-training | self-learning | 자기 학습 | 학습과정 | label 데이터로 학습한 모델이 label 없는 데이터에 내린 예측 가운데 확신하는 것을 pseudo-label로 더해 다시 학습하기를 반복하는 semi-supervised learning 방법 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| semantic segmentation | — | 의미론적 분할 | 과제 | 픽셀마다 class를 매기는 task. 같은 class의 물체끼리는 구별하지 않는다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.7 |
| semi-supervised learning | — | 준지도 학습 | 학습신호 | label이 있는 일부 데이터와 label이 없는 데이터를 함께 쓰는 학습 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| seq2seq | sequence-to-sequence | — | 구조 | 입력 sequence를 길이가 다른 출력 sequence로 옮기는 encoder-decoder 구조. RNN으로 만든 처음 형태는 encoder가 입력을 고정 길이 vector 하나로 요약하고 decoder가 그것으로 출력을 만들었다 | [5.3](../part05-architectures/05-03-rnn.md) |
| sequence | — | 시퀀스 | 데이터 | 원소의 순서가 뜻을 정하는 데이터. 길이가 예제마다 다를 수 있다. 예: token 열, 음성 구간의 열, time series | [5.3](../part05-architectures/05-03-rnn.md) |
| serving | — | 서빙 | 시스템 | 학습한 모델이 online inference나 offline inference로 예측을 내놓을 수 있게 만드는 일 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), 13.2 |
| SFT | supervised fine-tuning | 지도 파인튜닝 | 학습과정 | 입력과 바라는 출력을 짝지은 데이터로 더 학습하는 supervised learning 방식의 fine-tuning. 지시와 답의 짝으로 하면 instruction tuning이라 한다 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.3 |
| shape | — | — | 수학 | 배열의 axis마다 크기를 늘어놓은 것. 예: 컬러 이미지 묶음 (B, C, H, W) | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| sigmoid | logistic sigmoid | 시그모이드 | 수학 | 실수 x를 1/(1 + e^(−x))로 0과 1 사이 값으로 바꾸는 함수. 이진 분류에서 logit을 확률로 바꾼다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md), [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| singular value | — | 특잇값 | 수학 | matrix A에 대해 AᵀA의 eigenvalue의 제곱근. 가장 큰 singular value는 A를 곱했을 때 vector의 norm이 늘어날 수 있는 최대 배율이다 | [5.3](../part05-architectures/05-03-rnn.md) |
| singular value decomposition | SVD | 특잇값 분해 | 수학 | matrix A를 A = UΣVᵀ로 나누는 분해. U·V는 orthogonal matrix이고 Σ는 singular value를 대각선에 둔 matrix다. 평균을 뺀 데이터 matrix의 SVD로 PCA의 성분을 구한다 | [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| softmax | — | 소프트맥스 | 수학 | 실수 점수 vector의 원소마다 exp를 하고 그 합으로 나눠, 0 이상이고 합이 1인 categorical distribution으로 바꾸는 함수 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| sparse interaction | sparse connectivity, sparse weights | — | 구조 | 출력 하나가 입력 전체가 아니라 작은 영역에만 이어진 연결. convolution은 kernel을 입력보다 작게 만들어 이렇게 된다 | [5.1](../part05-architectures/05-01-cnn.md) |
| specificity | true negative rate(TNR) | 특이도 | 평가 | 실제 negative 가운데 negative로 맞힌 비율 TN/(TN + FP). 1 − specificity가 false positive rate다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| speech | — | 음성 | 분야 | 말소리를 다루는 AI 분야 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.7 |
| speech recognition model | — | 음성 인식 모델 | 과제 | 말소리를 받아 글로 옮기는 모델 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.7 |
| spot VM | Spot Virtual Machine | — | 시스템 | 클라우드의 남는 용량을 할인된 값에 빌려 쓰는 VM. 사업자가 용량이 필요하면 짧은 알림 뒤 회수된다. Azure의 이름이다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| stability-plasticity dilemma | — | — | 학습과정 | 같은 weight로 새 지식을 받아들이는 능력(plasticity)과 옛 지식을 지키는 능력(stability)을 함께 가져야 해서, 한쪽을 키우면 다른 쪽이 줄기 쉬운 문제 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| stage | — | — | 구조 | CNN에서 같은 해상도로 이어지는 layer나 block의 묶음. VGG와 ResNet은 stage가 바뀔 때 해상도를 반으로 줄이고 channel을 두 배로 늘린다(VGG는 512 channel에서 멈춘다) | [5.2](../part05-architectures/05-02-vgg-resnet.md) |
| standard deviation | — | 표준편차 | 수학 | variance의 제곱근. 값과 같은 단위로 퍼진 정도를 나타낸다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| standard error | — | 표준 오차 | 수학 | sample mean 같은 추정값이 표본에 따라 흔들리는 정도. 서로 독립인 표본 m개의 평균이면 σ/√m이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| standardization | Z-score normalization | 표준화 | 데이터 | 데이터에서 평균을 빼고 standard deviation으로 나눠 평균 0, standard deviation 1로 맞추는 일. normalization의 한 방법이다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md), [3.2](../part03-ml-basics/03-02-build-linear-regression.md), [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| state space model | SSM | 상태 공간 모델 | 구조 | 입력 x(t)를 크기 N인 state h(t)를 거쳐 출력 y(t)로 보내는 모델. 연속 식 h'(t) = Ah(t) + Bx(t), y(t) = Ch(t)를 step 크기 Δ로 discretization해 h_t = Āh_(t-1) + B̄x_t로 계산한다. parameter가 time step마다 같으면(LTI) recurrence로도 kernel 하나의 convolution으로도 계산할 수 있다. 넓게는 latent state가 있는 recurrent 과정 전반을 가리키고, 이 책은 S4 계열의 structured SSM을 가리킨다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| step | training step, iteration | — | 학습과정 | 학습에서 parameter를 한 번 고치는(update) 것. 보통 batch 하나에 한 번이고, 여러 batch의 gradient를 모아 update하면 그 여러 batch에 한 번이다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| stochastic block model | SBM | — | 데이터 | node를 community로 나누고, 두 node를 다른 쌍과 상관없이 두 community로 정한 확률로 잇는 random graph model. cluster를 심어 둔 graph를 만들 수 있어 clustering과 community detection 연구의 표준 모델로 쓰인다 | [5.9](../part05-architectures/05-09-other-architectures.md) |
| stochastic gradient descent | SGD | 확률적 경사 하강법 | 학습과정 | 데이터 일부로 구한 gradient로 parameter를 고치는 gradient descent | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| stratified split | — | 층화 분할 | 데이터 | class마다 따로 나눠, 나눈 각 부분의 class 비율이 전체와 거의 같게 하는 split 방법. 드문 class가 한쪽에 하나도 없는 일을 막는다 | [3.4](../part03-ml-basics/03-04-data-splits.md) |
| stride | — | — | 구조 | convolution이나 pooling의 창을 한 번에 옮기는 칸 수. 2이면 출력의 가로세로가 대략 절반이 된다 | [5.1](../part05-architectures/05-01-cnn.md) |
| student | student model | 학생 | 학습과정 | distillation에서 teacher의 출력을 따라 하도록 학습하는 더 작은 모델 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.6 |
| sub-gradient | — | — | 수학 | 미분할 수 없는 점에서 derivative 대신 쓰는 값. 한 점에서 꺾인 1차원 convex function이면 그 점의 왼쪽과 오른쪽 derivative 사이의 값이다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| sublayer | sub-layer | — | 구조 | Transformer block 안에서 residual connection으로 감싸는 두 부분, 곧 multi-head self-attention과 feed-forward network. 원 논문은 sub-layer라 쓴다 | [5.6](../part05-architectures/05-06-transformer.md) |
| supervised learning | — | 지도 학습 | 학습신호 | 입력마다 붙은 정답(label)과 비교하며 배우는 학습 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| support | — | — | 평가 | 정답에서 각 class가 나온 횟수. class별 metric을 보고할 때 함께 적는다 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| surrogate loss | — | 대리 손실 | 학습과정 | 정말로 줄이고 싶은 값(예: 0-1 loss)을 직접 줄이기 어려울 때 대신 줄이는, 다루기 쉬운 loss. 예: classification의 cross-entropy | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| synthetic data | — | 합성 데이터 | 데이터 | 실제로 모은 것이 아니라 모델이나 프로그램으로 만들어 낸 학습 데이터 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 12.4 |
| tabular data | — | 정형 데이터 | 데이터 | 행이 예제이고 열마다 나이·금액처럼 뜻이 다른 값이 든 표 형태의 데이터 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| tanh | hyperbolic tangent | — | 수학 | (e^z − e^(−z))/(e^z + e^(−z))로 실수를 −1과 1 사이로 보내는 함수. 2σ(2z) − 1과 같고 derivative는 1 − tanh²(z)다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| task | — | 과제 | 과제 | 모델이 풀도록 정한 문제의 종류와 그 출력 형식 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.2](../part01-big-picture/01-02-naming-axes.md), [1.4](../part01-big-picture/01-04-training-methods-map.md) |
| teacher | teacher model | 교사 | 학습과정 | distillation에서 작은 모델이 따라 할 출력을 내는, 이미 학습한 큰 모델 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 9.6 |
| teacher forcing | — | — | 학습과정 | 출력이 다음 time step의 입력으로 들어가는 모델을 학습할 때, 모델 자신의 출력 대신 정답 출력을 다음 입력으로 넣는 방법. 학습 때와 생성 때 받는 입력이 달라질 수 있다 | [5.3](../part05-architectures/05-03-rnn.md), 7.2 |
| temperature | — | 온도 | 수학 | softmax 전에 logit을 나누는 양수. 크면 distribution이 평평해지고 작으면 가장 큰 값 쪽으로 몰린다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md), 7.3 |
| temperature scaling | — | — | 평가 | logit을 scalar T 하나로 나눠 softmax의 confidence만 고치는 사후 calibration 방법. T는 validation set으로 고르고, 예측 class는 바뀌지 않는다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| tensor | — | 텐서 | 수학 | axis 수가 정해지지 않은 숫자 배열. deep learning에서 입력·weight·출력을 모두 tensor로 담는다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| test set | — | 테스트 세트 | 평가 | 학습에 쓰지 않고 마지막 평가를 위해 남겨 둔 데이터 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [3.4](../part03-ml-basics/03-04-data-splits.md) |
| text classification | — | 텍스트 분류 | 과제 | 글 전체에 class 하나를 매기는 task. 예: 스팸 판별 | [1.2](../part01-big-picture/01-02-naming-axes.md) |
| text generation | — | 텍스트 생성 | 과제 | 글을 받아 이어지는 글을 만드는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 7.2 |
| text-to-image | — | — | 과제 | 글을 받아 이미지를 만드는 task | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.5 |
| throughput | — | 처리량 | 시스템 | 단위 시간에 처리한 양. 학습 로그에서는 초당 예제 수(samples/s)나 token 수(tokens/s)로 잰다. batch 크기가 다른 학습의 처리 속도는 초당 step 수가 아니라 이것으로 비교한다. 같은 loss에 먼저 닿는 속도와는 다르다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md) |
| time series | — | 시계열 | 데이터 | 시각 순서대로 잰 값의 sequence. 예: 센서 값, 주가 | [5.3](../part05-architectures/05-03-rnn.md) |
| time step | — | — | 데이터 | sequence 안의 위치. RNN은 time step마다 입력 하나를 읽고 hidden state를 갱신한다. 실제 시간의 흐름일 필요는 없다 | [5.3](../part05-architectures/05-03-rnn.md) |
| token | — | 토큰 | 데이터 | 모델이 글을 처리하는 단위. 단어 하나나 단어 조각 하나에 해당하는 경우가 많고, 문자나 byte를 token으로 쓰기도 한다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), [5.4](../part05-architectures/05-04-embeddings-tokens.md), 7.1 |
| token id | — | 토큰 ID | 데이터 | vocabulary 안에서 token마다 매긴 번호 | 7.1 |
| tokenizer | — | 토크나이저 | 데이터 | 글을 token으로 나누고 token id로 바꾸는 프로그램 | 7.1 |
| top-k accuracy | — | — | 평가 | 정답 class가 예측 점수가 가장 높은 k개 안에 들면 맞힌 것으로 세는 accuracy. k = 1이면 accuracy와 같다. 예: ILSVRC의 top-5 error | [3.6](../part03-ml-basics/03-06-evaluation-design.md) |
| TPU | tensor processing unit | 텐서 처리 장치 | 시스템 | Google이 neural network 계산을 위해 만든 맞춤 칩. 2017년 논문이 다룬 첫 판은 inference용으로 설계됐다 | [1.6](../part01-big-picture/01-06-industry-stack.md) |
| training error | — | 학습 오차 | 평가 | training set에서 계산한 error. 학습이 직접 줄이는 값이라 새 데이터의 error보다 낮게 나오기 쉽다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| training from scratch | — | 처음부터 학습 | 학습과정 | 사전에 학습한 weight 없이 무작위 값에서 시작해 모든 weight를 학습하는 것 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [4.11](../part04-deep-learning/04-11-build-training-loop.md), 8.6 |
| training loop | — | 학습 루프 | 학습과정 | 학습을 진행하는 nested loop. 바깥 loop가 epoch을, 안쪽 loop가 batch를 돌며 batch마다 forward pass·loss·gradient·update를 한다 | [4.1](../part04-deep-learning/04-01-batch-step-epoch.md), [4.11](../part04-deep-learning/04-11-build-training-loop.md) |
| training set | — | 학습 세트 | 평가 | 모델의 parameter를 학습하는 데 쓰는 dataset의 부분집합. validation set·test set과 겹치지 않게 나눈다 | [3.4](../part03-ml-basics/03-04-data-splits.md) |
| transfer learning | — | 전이 학습 | 학습과정 | 한 task나 데이터에서 학습한 것을 다른 task의 학습에 옮겨 쓰는 일 | 9.1 |
| Transformer | — | — | 구조 | attention으로 입력의 각 위치가 다른 위치를 참고하게 하는 neural network 구조. 글을 만드는 데 쓰는 버전은 앞쪽 위치만 참고한다 | [1.2](../part01-big-picture/01-02-naming-axes.md), [5.6](../part05-architectures/05-06-transformer.md) |
| Transformer block | — | — | 구조 | multi-head self-attention과 feed-forward network 두 sublayer를 각각 residual connection과 layer normalization으로 감싼 Transformer의 한 층. 입력과 출력이 같은 (B, T, D)라 여러 개를 그대로 쌓는다. 원 논문은 layer라 부른다 | [5.6](../part05-architectures/05-06-transformer.md) |
| transformers | — | — | 시스템 | Hugging Face의 Python 라이브러리. 설정 파일로 모델 구조를 만들고 Hub의 weight를 채워 불러온다. 구조 이름 Transformer와 다르다 | [2.6](../part02-math-and-tools/02-06-dev-environment.md) |
| translation equivariance | — | — | 수학 | 입력을 옮기면 출력도 같은 만큼 옮겨지는 성질. convolution은 parameter sharing 때문에 이 성질을 가진다(경계는 예외일 수 있다) | [5.1](../part05-architectures/05-01-cnn.md) |
| transpose | — | 전치 | 수학 | matrix의 행과 열을 바꾼 것. (m, n) matrix의 transpose는 (n, m)이다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| transposed convolution | fractionally strided convolution | — | 구조 | convolution의 forward와 backward를 맞바꾼 연산. 입력 원소 사이에 0을 끼운 뒤 보통 convolution을 건 것과 같고, 해상도를 키우는 학습 가능한 upsampling으로 쓴다. deconvolution이라고도 부르지만 역연산은 아니다 | [5.1](../part05-architectures/05-01-cnn.md) |
| true negative | TN | 참 음성 | 평가 | 정답이 negative인 예제를 negative로 맞게 예측한 경우, 또는 그런 예제의 수 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| true positive | TP | 참 양성 | 평가 | 정답이 positive인 예제를 positive로 맞게 예측한 경우, 또는 그런 예제의 수 | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md) |
| uncertainty sampling | — | 불확실성 샘플링 | 학습과정 | active learning에서 현재 모델이 가장 불확실하게 예측하는 예제부터 label을 붙이는 방법. binary classification에서는 확률이 0.5에 가까운 예제이고, class가 여럿이면 margin이나 entropy로 잰다 | [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| underfitting | — | 과소적합 | 학습과정 | 모델이 training set에서도 충분히 낮은 error를 얻지 못하는 상태 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md) |
| underflow | — | 언더플로 | 수학 | 0에 아주 가까운 수가 부동소수점 계산에서 0으로 반올림되는 것. 작은 확률을 많이 곱할 때 생긴다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| undersampling | — | 언더샘플링 | 데이터 | class-imbalanced dataset에서 majority class의 예제를 빼서 더 균형 잡힌 training set을 만드는 일. 예제가 모자랄 수 있고, 줄인 배율만큼 그 class의 loss에 weight를 주면(upweighting) 확률의 calibration을 되돌린다 | [4.4](../part04-deep-learning/04-04-loss-functions.md) |
| uniform distribution | — | 균등 분포 | 수학 | 모든 값에 같은 확률을, 또는 구간 안의 모든 곳에 같은 밀도를 주는 distribution | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| universal approximation theorem | — | 보편 근사 정리 | 수학 | hidden layer를 적어도 하나 가진 feedforward network가 hidden unit이 충분히 많으면 닫히고 유계인 영역 위의 연속 함수를 원하는 정확도로 근사할 수 있다는 정리. 필요한 크기와 학습으로 그 weight를 찾을 수 있는지는 말하지 않는다 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| unsupervised learning | — | 비지도 학습 | 학습신호 | 정답 없이 데이터 안의 cluster나 distribution을 찾는 학습 | [1.4](../part01-big-picture/01-04-training-methods-map.md), [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| update rule | — | 갱신 규칙 | 학습과정 | 지금 parameter와 gradient로 다음 parameter를 정하는 식. gradient descent는 θ ← θ − η∇J | [3.1](../part03-ml-basics/03-01-model-loss-optimization.md) |
| upsampling | — | 업샘플링 | 구조 | feature map의 해상도를 키우는 일. nearest·bilinear interpolation처럼 parameter가 없는 방법과 transposed convolution처럼 weight를 배우는 방법이 있다 | [5.1](../part05-architectures/05-01-cnn.md) |
| VAE | variational autoencoder | 변분 오토인코더 | 방식 | 데이터를 representation으로 바꾸는 부분과 representation에서 데이터를 다시 만드는 부분을 함께 배우되, 얻은 representation이 무작위로 뽑는 값과 크게 다르지 않도록 맞춰, 다 배운 뒤에는 무작위로 뽑은 representation으로 새 데이터를 만드는 generative model | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.4 |
| validation set | dev set, development set | 검증 세트 | 평가 | 학습하는 동안 모델을 여러 번 재 보고 고르는 데 쓰려고 학습 데이터·test set과 겹치지 않게 떼어 둔 데이터 | [1.3](../part01-big-picture/01-03-model-lifecycle.md), [3.4](../part03-ml-basics/03-04-data-splits.md) |
| value | — | 값 | 구조 | attention에서 각 위치가 내주는 vector. 입력에 weight matrix를 곱해 만들고, 출력은 attention weight를 비중으로 한 value의 weighted average다 | [5.5](../part05-architectures/05-05-attention.md) |
| vanishing gradient | — | 기울기 소실 | 학습과정 | backpropagation에서 입력 쪽 layer로 갈수록 gradient가 지수적으로 작아지는 현상. layer마다 곱해지는 weight와 activation function derivative의 배율이 1보다 작을 때 생기고, 그 layer의 parameter를 어느 쪽으로 고칠지 알기 어렵게 한다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| variance | — | 분산 | 수학 | 값이 expectation에서 벗어난 거리의 제곱을 평균 낸 값. 값이 퍼진 정도를 잰다 | [2.3](../part02-math-and-tools/02-03-probability-statistics.md) |
| vector | — | 벡터 | 수학 | 숫자를 순서대로 늘어놓은, axis가 1개인 배열. 원소 수를 그 vector의 차원이라 한다 | [2.1](../part02-math-and-tools/02-01-vectors-matrices-tensors.md) |
| vector-Jacobian product | — | — | 수학 | 함수의 Jacobian J와 vector v의 곱 Jᵀv. reverse mode automatic differentiation이 연산마다 계산하는 것으로, Jacobian 전체를 만들지 않고 구한다. fully connected layer에서는 위에서 온 gradient G에 weight W를 곱한 GW다 | [2.2](../part02-math-and-tools/02-02-derivatives-gradients.md), [4.3](../part04-deep-learning/04-03-backpropagation.md) |
| vectorization | — | 벡터화 | 시스템 | 명시적인 반복 대신 배열 전체에 연산을 걸어, 반복이 미리 컴파일된 코드 안에서 일어나게 하는 것 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| velocity | — | 속도 | 학습과정 | momentum이 지난 gradient를 오래된 것일수록 작은 비중으로 쌓아 둔 값. parameter는 이 방향으로 움직인다 | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| verifiable reward | — | 검증 가능한 보상 | 학습신호 | 프로그램으로 맞고 틀림을 확인할 수 있는 reward. 예: 수학 답 일치, 코드 테스트 통과 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.7 |
| verifier | — | 검증기 | 시스템 | 답이 맞는지 자동으로 확인하는 프로그램이나 모델 | [1.4](../part01-big-picture/01-04-training-methods-map.md), 10.7 |
| view | — | 뷰 | 시스템 | 원본 배열과 메모리를 함께 쓰는 배열. view를 고치면 원본도 바뀐다 | [2.5](../part02-math-and-tools/02-05-pytorch-basics.md) |
| ViT | Vision Transformer | — | 구조 | 이미지를 patch로 잘라 token처럼 늘어놓고 Transformer에 넣는 구조 | [1.2](../part01-big-picture/01-02-naming-axes.md), 6.3 |
| VLM | vision-language model | 비전-언어 모델 | 분야 | 이미지와 글을 함께 다루는 모델. 범위가 문헌마다 다르다 | [1.2](../part01-big-picture/01-02-naming-axes.md), 11.2 |
| vocabulary | — | 어휘 | 데이터 | 모델이 아는 token 전체의 목록. 그 크기가 one-hot vector의 길이다 | 7.1 |
| warmup | — | 워밍업 | 학습과정 | 학습 처음 몇 step 동안 learning rate를 낮게 시작해 목표값까지 올리는 learning rate schedule | [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md) |
| weak learner | — | 약한 학습기 | 구조 | 무작위로 고르는 것보다 조금 나은 정도의 단순한 모델. 얕은 decision tree가 대표적이고, boosting이 여럿을 합친다 | [3.9](../part03-ml-basics/03-09-classical-ml.md) |
| weak supervision | — | 약한 지도 | 학습신호 | 사람이 검증한 깨끗한 정답 대신, 덜 깨끗하지만 훨씬 많은 정답으로 배우는 학습. 예: Whisper가 쓴 인터넷 자막 | [1.5](../part01-big-picture/01-05-landmark-models.md), [3.3](../part03-ml-basics/03-03-learning-signals.md) |
| weight | — | 가중치 | 구조 | 학습으로 정해지는 모델 내부의 숫자. 학습은 weight를 고치는 일이다 | [1.1](../part01-big-picture/01-01-ai-ml-dl.md), [1.2](../part01-big-picture/01-02-naming-axes.md), [1.3](../part01-big-picture/01-03-model-lifecycle.md), [1.4](../part01-big-picture/01-04-training-methods-map.md), [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| weight decay | — | 가중치 감쇠 | 학습과정 | step마다 weight를 일정 비율로 줄여 커지지 않게 하는 regularization. momentum 없는 SGD에서는 loss에 L2 penalty를 더하는 것과 같아 그 penalty도 흔히 weight decay라 부르지만, Adam 같은 adaptive optimizer에서는 둘이 다르다(AdamW). linear regression에 L2 penalty를 쓰면 통계에서 ridge regression이라 부른다 | [3.5](../part03-ml-basics/03-05-overfitting-generalization.md), [4.5](../part04-deep-learning/04-05-optimizers-learning-rate.md), [4.6](../part04-deep-learning/04-06-regularization-normalization.md) |
| weight initialization | — | 가중치 초기화 | 학습과정 | 학습을 시작하기 전에 weight의 값을 정하는 일. unit 사이의 대칭을 깨도록 무작위로 뽑고, layer를 지나도 activation과 gradient의 variance가 유지되도록 distribution의 scale을 고른다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| weight tying | — | — | 구조 | language model의 입력 embedding matrix와 출력 layer의 weight matrix를 같은 (V, D) tensor 하나로 쓰는 것. logit을 hidden state와 embedding의 dot product로 계산하고, parameter가 V·D개 준다 | [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| weighted average | — | 가중 평균 | 수학 | 값마다 다른 비중을 곱해 더한 평균. 비중의 합이 1이 되게 한다. 예: class마다 구한 metric을 support(정답 예제 수)로(3.7), client의 weight를 예제 수 비율로(3.10) | [3.7](../part03-ml-basics/03-07-precision-recall-f1.md), [3.10](../part03-ml-basics/03-10-other-learning-paradigms.md) |
| width | — | 너비 | 구조 | hidden layer의 차원, 곧 hidden layer 하나에 있는 neuron 수 | [4.2](../part04-deep-learning/04-02-neurons-mlp.md) |
| word embedding | — | 단어 임베딩 | 구조 | 단어마다 학습한, vocabulary 크기보다 낮은 차원의 vector. 비슷한 문맥에 자주 나오는 단어끼리 가깝게 놓이고, 그래서 뜻이 비슷한 단어가 이웃이 되는 경우가 많다. 단어마다 하나라 문맥에 따라 바뀌지 않는다 | [5.4](../part05-architectures/05-04-embeddings-tokens.md) |
| Xavier initialization | Glorot initialization | — | 학습과정 | weight의 variance를 2/(n_in + n_out)로 두는 weight initialization. n_in·n_out은 layer의 입력 수와 출력 수다. activation function이 0 근처에서 linear라고 보고, forward의 activation variance와 backward의 gradient variance를 함께 유지하려는 절충이다 | [4.7](../part04-deep-learning/04-07-training-stability.md) |
| zero-shot | — | — | 규모·활용 | 그 task의 예시나 그 task를 위한 추가 학습 없이 task를 푸는 것 | [1.5](../part01-big-picture/01-05-landmark-models.md), 11.1 |
