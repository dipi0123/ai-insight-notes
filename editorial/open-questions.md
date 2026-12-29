# 미확인 목록

책에 넣기 전에 확인이 필요한 주장·문헌·논쟁점을 한 줄씩 둔다. 확인되면 책에 반영하고 그 줄을 지운다. 틀린 것으로 확인되면 그 줄만 지운다([작업 절차 §6](workflow.md#6-미확인-항목)).

- ID는 `OQ-` + 세 자리 번호이고, 지운 번호는 다시 쓰지 않는다.
- 「확인 방법」에는 무엇을 보면 가려지는지 적는다(원 논문의 어느 절, 공식 문서 등).

| ID | 확인할 것 | 관련 장 | 확인 방법 |
|---|---|---|---|
| OQ-001 | 1955년 Dartmouth 제안서(@McCarthy1955)가 「artificial intelligence」라는 이름을 처음 쓴 문서로 꼽히는지. 제안서 원문에는 그런 서술이 없어 1.1에서 뺐다 | 1.1 | AI의 역사를 다룬 교과서나 회고 문헌에서 이름의 기원 서술을 찾아 원문과 대조한다 |
| OQ-002 | AI에 하나로 합의된 엄밀한 정의가 없다는 서술의 근거. 1.1은 근거를 찾지 못해 이 문장을 빼고 AI 정의를 책의 작업 정의로만 밝혔다 | 1.1 | 여러 AI 정의를 비교하는 AI 개론 교과서의 해당 장을 받아 확인한다 |
| OQ-003 | Sculley2015 그림 1에서 모델 코드(ML Code)를 둘러싼 바깥 상자의 이름(설정·데이터 수집·데이터 검증·feature 추출·계산 자원 관리·분석 도구·작업 관리 도구·serving 인프라·모니터링이 맞는지) | 1.3 | NeurIPS 2015 proceedings PDF 4쪽 그림 1의 상자 글자를 사람이 읽어 대조한다(그림이 이미지라 본문 텍스트에 글자가 없다) |
| OQ-004 | 모델 이름을 붙이는 공식 분류 체계가 없다는 것을 직접 밝힌 문헌 | 1.2 | ISO/IEC JTC 1/SC 42 등 표준 기구의 AI 표준 목록과 범위 조항, 모델 명명 관행을 다룬 조사 논문을 확인한다 |
| OQ-005 | ISO/IEC 22989의 범위(Scope) 조항과, 이 표준이 모델 이름 짓기 규칙을 다루는지 | 1.2 | ISO 원문이나 공식 소개 페이지를 사람이 열어 본다(www.iso.org는 내려받기 도구에 HTTP 403을 돌려줌) |
| OQ-006 | 구조 이름(CNN·RNN·Transformer)과 task 이름(classification·detection·segmentation)이 교과서와 논문에서 거의 같은 뜻으로 쓰인다는 것 | 1.2 | 교과서 두세 권(예: Goodfellow 외 9장)과 대표 논문의 정의를 맞대어 본다 |
| OQ-007 | 모델 이름 꼬리(Instruct·Base)와 크기 표기(8B)가 공개 모델 저장소의 관례이고 정해진 규칙은 없다는 것 | 1.2 | 여러 계열(Llama·Qwen·Gemma 등)의 모델 카드에서 꼬리와 크기 표기를 비교하고, 명명 규칙을 밝힌 문서가 있는지 본다 |
| OQ-008 | Stable Diffusion v1 계열 autoencoder가 Rombach2022의 KL-reg.(VAE와 비슷한 정규화) 변형인지 VQ-reg. 변형인지. 확인되면 1.5장 §4.2에서 1.2장 §2.4의 VAE로 이을 수 있다 | 1.5 | CompVis/stable-diffusion 저장소의 v1 추론 설정 파일(first_stage_config)과 Rombach2022 §3.1을 대조한다 |
| OQ-009 | @Abadi2016(OSDI 2016 게재로 알려짐)과 @Kapoor2024의 학회 게재 여부. 받은 문서에서 확인하지 못해 참고문헌을 arXiv로 적었다 | 1.6 | 학회 프로시딩 페이지(OSDI 2016은 usenix.org, 허용 목록 밖)에서 확인하고 참고문헌 항목의 학회 표기를 고친다 |
| OQ-010 | 수학·물리에서 쓰는 tensor의 정의(다중선형 사상, 좌표 변환 규칙)와 deep learning에서 쓰는 tensor(axis 수가 정해지지 않은 숫자 배열)의 차이를 밝힌 출처 | 2.1 | 허용 목록 안의 선형대수 교과서·강의 노트에서 tensor 정의 절을 찾아 deep learning 용법과의 관계를 확인한다 |
| OQ-011 | log x의 derivative 1/x를 받칠 교과서 위치. 받은 출처(Goodfellow 4·6·11장, Deisenroth 5장)에서 규칙으로 진술한 곳을 찾지 못해 2.2 미분 규칙 표에서 뺐다 | 2.2 | Deisenroth2020 5장 전체 또는 다른 교과서에서 log의 derivative를 진술한 쪽을 찾는다 |
| OQ-013 | forward difference(전진 차분)라는 이름을 받칠 교과서 위치. 받은 출처(Goodfellow 11장, Deisenroth 5장)에는 이 이름이 없어 2.2 §5.1은 「이 장에서는 …라 부른다」로 썼다 | 2.2 | 수치 해석 교과서나 공식 문서에서 forward difference를 정의한 쪽을 찾는다 |
| OQ-014 | PyTorch torch.accelerator API(is_available·current_accelerator·synchronize)의 release status. 2.11·2.15 문서 페이지에 Stable·Unstable 표시가 없다. 2.5는 안정성을 주장하지 않고 공식 Tensors 튜토리얼이 쓰는 방식으로만 썼다 | 2.5 | PyTorch 릴리스 노트(github.com/pytorch/pytorch/releases)에서 torch.accelerator가 도입·승격된 판과 상태를 확인한다 |
| OQ-015 | MPS backend에서 연산이 비동기로 실행되는지(시간 재기에 torch.mps.synchronize가 필요한 까닭)를 직접 밝힌 PyTorch 문서. 2.5는 CUDA 문서의 비동기 설명과 장치별 동기화 함수까지만 썼다 | 2.5 | PyTorch MPS backend 노트·torch.mps 문서·소스 주석에서 비동기 실행 서술을 찾는다 |
| OQ-016 | GPU driver 버전과 CUDA runtime(toolkit) 버전의 호환 규칙, PyTorch의 CUDA wheel이 CUDA runtime을 함께 담아 driver만 있으면 되는지 | 2.6 | NVIDIA CUDA Compatibility 문서(docs.nvidia.com/deploy/cuda-compatibility/). 허용 목록에 docs.nvidia.com을 더할지 사용자 결정이 먼저다 |
| OQ-017 | cross-validation으로 hyperparameter를 고른 뒤 test set으로 재는 모델이 무엇인지(고른 설정으로 test를 뺀 데이터 전체에서 다시 학습한 모델인지) | 3.4 | scikit-learn User Guide의 grid search(GridSearchCV refit) 설명이나 교과서에서 해당 절차 문장을 찾는다 |
| OQ-018 | Belkin 등 「Reconciling modern machine learning practice and the bias-variance trade-off」의 저널판(PNAS, DOI 10.1073/pnas.1903070116)의 권·연도. 확인되면 참고문헌 키를 Belkin2018(arXiv)에서 저널판 연도로 바꾼다 | 3.5 | doi.org가 403이고 pnas.org가 허용 목록 밖이다. 허용 목록을 넓히거나 PNAS 판을 다른 경로로 받아 서지를 확인한다 |
| OQ-019 | Nakkiran 등 「Deep Double Descent」의 ICLR 2020 게재 여부. 확인되면 참고문헌 키를 Nakkiran2019(arXiv)에서 학회판 연도로 바꾼다 | 3.5 | openreview.net은 봇 확인 페이지만 돌려줬다. ICLR 2020 proceedings 목록 등 받을 수 있는 다른 공식 경로를 찾는다 |
| OQ-020 | bias-variance 분해를 squared loss가 아닌 loss(0-1 loss, cross-entropy)에서 어떻게 정의하고 어디까지 성립하는가. 3.5 「표준과 관례」는 「두 식 모두 squared loss에서 유도했다」까지만 쓴다 | 3.5 | 0-1 loss의 bias-variance 분해를 다룬 원 논문이나 교과서 절을 받아 정의와 조건을 확인한다 |
| OQ-021 | 모델이 만든 기준 label(pseudo-label, LLM 채점 등)로 잰 점수에서 기준 모델과 같은 실수를 하는 후보가 유리해진다는 것을 직접 잰 1차 문헌(LLM 평가자의 self-preference는 @Panickssery2024로 확인했다) | 3.6, 7.4 | 9.6장 조사 때 distillation 평가나 pseudo-label 평가를 다룬 논문(ACL Anthology·arXiv)에서 해당 결과를 찾는다. 3.6 §4는 지금 시뮬레이션으로만 받친다 |
| OQ-022 | Kairouz 등 「Advances and Open Problems in Federated Learning」의 학술지판(Foundations and Trends in Machine Learning)의 권·연도. 확인되면 참고문헌 키 Kairouz2019(arXiv)를 학술지판으로 바꾸고, 3.10 §5.1의 「2021년 버전」 표기도 맞춘다 | 3.10 | doi.org/10.1561/2200000083이 HTTP 403이었다. nowpublishers.com 등 받을 수 있는 공식 경로에서 서지를 확인한다 |
| OQ-023 | Ren 등 「A Survey of Deep Active Learning」의 ACM Computing Surveys 게재판의 권·연도. 확인되면 참고문헌 키 Ren2020(arXiv)를 학술지판으로 바꾼다 | 3.10 | dl.acm.org/doi/10.1145/3472291이 HTTP 403이었다. 받을 수 있는 다른 공식 경로에서 서지를 확인한다 |
| OQ-024 | Arazo 등 「Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised Learning」의 IJCNN 2020 게재 여부. 확인되면 참고문헌 키 Arazo2019(arXiv)를 학회판으로 바꾼다 | 3.10 | ieeexplore.ieee.org/document/9207304는 본문이 비어 있게 받혔다. 학회 프로시딩 목록 등 다른 공식 경로를 찾는다 |
| OQ-025 | Kirkpatrick 등 「Overcoming catastrophic forgetting in neural networks」의 PNAS 게재 권·연도를 PNAS 쪽에서 직접 확인. 지금은 arXiv 초록 쪽의 Related DOI와 DeLange2021 참고문헌의 「PNAS, 2017」로만 확인했다 | 3.10 | doi.org/10.1073/pnas.1611835114가 HTTP 403이었다. pnas.org를 허용 목록에 넣거나 다른 경로로 받는다 |
| OQ-026 | active learning의 least confidence(1 − 최대 예측 확률) 척도의 이름과 정의를 받칠 출처. 3.10 §6.2는 받은 출처가 정의한 margin과 entropy만 쓰고 이 이름은 쓰지 않았다 | 3.10 | Settles의 active learning survey 등 uncertainty 척도를 정의한 교과서·survey의 해당 절을 받는다 |
| OQ-027 | active learning으로 고른 데이터를 test(평가)용으로 쓰면 성능 추정이 치우친다는 것을 직접 밝힌 출처. 3.10 §6.5는 3.4의 무작위 split 원리로만 설명했다 | 3.10 | active learning 평가 방법을 다룬 survey나 논문에서 해당 문장을 찾는다 |
| OQ-028 | class weight·resampling이 average precision(순서의 품질)까지 높이는 조건(불균형이 아주 심해 batch에 minority가 거의 들어가지 않을 때 등)을 받치는 1차 출처나 실험. 4.4 §6.4의 positive 2% 실험에서는 AP가 크게 바뀌지 않았고 본문은 더 심한 경우를 「가리지 않았다」로 두었다 | 4.4 | 허용 목록 안의 교과서·논문 조사, 또는 positive 0.1~0.5%·batch 128 설정을 미리 정한 실험 |
| OQ-029 | warmup이 학습을 돕는 일반적인 원인과 그 범위(큰 batch의 momentum SGD, Transformer의 Adam 밖의 조건). 4.5 §5.3은 Goyal 등과 Vaswani 등의 조건 안에서만 적고 원인을 하나로 단정하지 않았다 | 4.5 | 허용 목록 안에서 warmup의 효과를 분석한 1차 문헌(Adam 초기 step의 variance나 학습 초기 곡률을 다룬 논문)을 받아 조건과 결론을 확인한다 |
| OQ-030 | adaptive gradient method(Adam 등)가 momentum SGD보다 generalization이 나쁘다는 Wilson 등(2017)의 주장과 그 조건. 4.5 §6.2는 Loshchilov·Hutter(2019)가 전한 그대로만 적었다 | 4.5 | Wilson 등 「The Marginal Value of Adaptive Gradient Methods in Machine Learning」(arXiv 1705.08292, NeurIPS 2017)을 받아 실험 조건과 결론을 확인한다 |
| OQ-031 | normalization layer의 γ·β(BatchNorm·LayerNorm의 weight와 bias)에 weight decay를 걸지 않는 까닭. 4.6 §6.2는 Goyal 등(ResNet-50 설정)과 Transformers Trainer가 빼는 사실만 적고 까닭은 단정하지 않았다 | 4.6 | Goyal 등이 따른 He 등의 설정 출처나, normalization parameter의 regularization을 다룬 1차 문헌을 허용 목록 안에서 받아 까닭과 조건을 확인한다 |
| OQ-032 | 평가 때 augmentation을 쓰는 기법(test-time augmentation)의 정의와 조건. 4.6 §3.2는 augmentation을 training set에만 거는 규칙만 적고 이 기법은 다루지 않았다 | 4.6, 6.1 | 공식 문서나 1차 논문에서 test-time augmentation의 정의와 평가 규칙(3.4 누수 규칙과의 관계)을 확인한다 |
| OQ-033 | 「dead ReLU」(dying ReLU)라는 이름과 그 정의(학습 데이터 전체에서 출력이 0인 ReLU unit)를 둔 1차 출처. 4.7 §3.3은 Goodfellow 등 §11.5의 「always off」를 따라 「꺼진 unit」이라는 서술로만 쓰고 용어집 행을 두지 않았다 | 4.7 | 허용 목록 안에서 이 이름을 정의하거나 처음 쓴 문헌(ReLU 변형을 다룬 논문 등)을 받아 정의와 조건을 확인한다 |
| OQ-034 | 학습 중 loss가 갑자기 튀는 현상(loss spike)의 일반 원인과 대처를 다룬 1차 출처. 4.7 §2·§5는 Goodfellow 등의 cliff 서술과 실행 관찰(정답 하나가 틀린 batch)로만 썼다 | 4.7 | 허용 목록 안에서 대규모 학습의 loss spike를 분석한 논문이나 공식 문서를 받아 원인과 조건을 확인한다 |
| OQ-035 | MNIST 원 배포처의 이용 조건(라이선스). 4.11은 Hugging Face dataset card의 MIT 표시만 확인했고 원 배포처 조건은 확인하지 못했다고 적었다 | 4.11 | 원 배포 페이지(yann.lecun.com)는 허용 목록 밖이다(U8). 목록을 넓히거나 원 배포처의 조건을 적은 다른 1차 출처를 받아 확인한다 |
| OQ-036 | receptive field 점화식 r_ℓ = r_{ℓ−1} + (k_ℓ − 1)·∏_{i<ℓ} s_i를 적은 1차 출처. 5.1은 유도·손 계산·backward 측정으로만 받친다 | 5.1 | convolution arithmetic·receptive field 계산을 다룬 논문이나 교재에서 식과 위치를 찾는다(허용 목록 밖 호스트면 사용자 결정) |
| OQ-037 | translation equivariance의 자리 잡은 한국어 번역어(5.1은 한국어를 달지 않았다) | 5.1 | 한국어 교재·공식 번역 문서에서 equivariance의 번역어가 하나로 쓰이는지 본다 |
| OQ-038 | Krizhevsky 등(2012)의 network를 AlexNet이라 부르는 이름의 출처. 5.2는 이름 없이 「Krizhevsky 등의 network」로 썼다 | 5.2 | Howard 등(2017) §1의 「since AlexNet [19] popularized」 같은 문장을 근거 대장 사실로 더하면 §1 제목과 본문에 AlexNet을 쓸 수 있다 |
| OQ-039 | Lin 등 「Network In Network」의 학회 판(ICLR 2014) 여부. 지금 참고문헌은 arXiv 2013(키 Lin2013) | 5.2 | ICLR 2014 proceedings나 OpenReview에서 채택 기록을 확인하고, 확인되면 키를 Lin2014·학회 ICLR로 바꾼다 |
| OQ-040 | Mamba(Gu·Dao) 논문의 학회판(COLM 2024) 서지. 확인되면 참고문헌 키 Gu2023(arXiv, 2023)을 학회 연도 키로 바꿀지 정한다 | 5.9 | openreview.net의 COLM 2024 판 PDF나 학회 proceedings 쪽을 받아 판 머리·연도를 확인(조사 패스에서 HTTP 403) |
| OQ-041 | inductive bias의 한국어 번역어로 「귀납 편향」이 자리 잡았는지(용어집 한국어 칸을 —로 두었다) | 6.3 | 허용 목록 안의 한국어 교과서·공식 용어집에서 번역어 확인 |
| OQ-042 | YOLO v1 논문이 NMS로 얻었다고 쓴 mAP 향상 수치(6.5 §5.1에 넣을지) | 6.5 | Redmon 외 2016(YOLO v1) 본문에서 NMS 효과를 적은 문장과 수치를 찾아 조건과 함께 확인한다 |
| OQ-044 | VOC 공식 devkit(MATLAB)의 detection matching 규칙이 Detectron 구현과 같은지: 정답 전체에서 IoU 최대를 고르고 이미 짝이 있으면 FP, 조건이 overlap > 0.5(초과), 넓이 +1, VOC2007 11점과 2010년부터의 모든 점 AP. 6.6 §1.4·§2.4·§3.2는 구현을 출처로 밝혀 썼다 | 6.6 | VOC devkit의 평가 코드(VOCevaldet.m 등)와 Everingham 외 2010·2015 본문을 받아 대조한다(PASCAL VOC 공식 사이트는 허용 목록 밖) |
| OQ-045 | COCO가 IoU 0.5~0.95의 threshold 10개를 평균하는 까닭과, class 평균을 「AP」라 부르고 mAP와 구별하지 않는다는 공식 서술. 6.6 §2.3·§4.1은 평가 코드(cocoeval.py)와 논문의 보고 방식만으로 썼다 | 6.6 | cocodataset.org의 Detection Evaluation 페이지(허용 목록 밖)에서 지표 설명을 확인한다 |
| OQ-046 | COCO 정답의 area 필드가 box 넓이가 아니라 segmentation 넓이인지(AP_S·AP_M·AP_L의 크기 기준). 6.6 §4.2는 「정답의 넓이」로만 썼다 | 6.6 | cocodataset.org의 annotation 형식 페이지(허용 목록 밖) 또는 cocoapi 문서에서 area 필드 정의를 확인한다 |
| OQ-047 | Chen2018(DeepLab) TPAMI 판의 출판 연도·권호(2018, 40(4)) | 6.7 | TPAMI 판(DOI 10.1109/TPAMI.2017.2699184)의 서지 쪽을 받아 연도와 권호를 확인한다. 확인되지 않으면 키를 arXiv 2016 판으로 바꿀지 정한다 |
| OQ-048 | PASCAL VOC·ADE20K의 공식 평가에서 mIoU를 데이터 전체 누적으로 내는지 이미지마다 평균하는지 | 6.8 | Everingham2015 전문(VOC segmentation 평가 절)과 각 benchmark 평가 코드를 받아 집계 문장을 찾는다 |
| OQ-049 | Su·Deng·Fei-Fei 2012(AAAI HCOMP workshop)의 box 그리기 원 측정. 6.9 §1.2는 box 그리기 25.5초·품질 검증 9.0초·coverage 확인 7.8초를 Papadopoulos 등이 인용한 값으로만 썼다 | 6.9 | 원문(cs.stanford.edu, 허용 목록 밖)을 받아 표의 중앙값과 측정 조건을 확인한다 |
| OQ-050 | Papadopoulos 등(2017)이 Russakovsky 등(CVPR 2015)의 box 그리기 시간을 12.3초로 인용한 근거. 받은 CVPR 본문 표 2의 draw-box 중앙값은 10.21초이고 6.9 §1.2는 10.21초만 썼다 | 6.9 | Russakovsky 등 CVPR 2015의 보충 자료를 받아 12.3초가 있는지 본다 |
| OQ-051 | cocoapi의 rleFrPoly(좌표 5배 확대 후 경계 점)가 픽셀 중심 even-odd rasterize와 같은 mask를 내는지. 6.9 §1.3 「표준과 관례」는 「경계 픽셀이 다를 수 있다」까지만 썼다 | 6.9 | maskApi.c rleFrPoly를 Python으로 옮겨 합성 도형 polygon에서 픽셀 단위로 비교하거나, pycocotools가 설치된 환경에서 비교한다 |
| OQ-052 | PASCAL VOC annotation guideline 원문(Winn·Everingham 2007)의 조항(꼭 맞는 box, 최소 크기, truncated·occluded·difficult 기준). 6.9 §3.1은 Everingham 외 2010의 요약까지만 썼다 | 6.9 | host.robots.ox.ac.uk의 guideline 문서(허용 목록 밖)를 받아 확인한다 |
| OQ-053 | Hungarian algorithm의 단계와 계산 복잡도. 6.10 §2.3은 「DETR이 Hungarian algorithm으로 푼다」(Carion 등)까지만 쓰고 복잡도를 적지 않았다 | 6.10 | Kuhn 1955 원문(Naval Research Logistics Quarterly) 또는 표준 알고리즘 교과서의 할당 문제 절을 받아 단계와 복잡도 서술을 찾는다 |
| OQ-054 | DETR 공식 구현이 부르는 scipy.optimize.linear_sum_assignment가 교과서식 Hungarian 단계가 아니라 수정한 Jonker-Volgenant(최단 증가 경로) 알고리즘이라는 사실을 6.10 §2.3에 쓸지 | 6.10 | SciPy 문서(linear_sum_assignment)의 참고문헌 키를 정하고, Crouse 2016(IEEE TAES) 원문을 받아 대조한다 |
| OQ-055 | DINO(Zhang 등)의 학회판(ICLR 2023) 여부. 6.10은 arXiv 2022판으로 @Zhang2022를 인용했다 | 6.10 | OpenReview 또는 ICLR 2023 proceedings 페이지에서 학회판을 확인하고, 맞으면 키·연도를 고친다 |
| OQ-056 | SmolLM2(Allal 등 2024 SmolLM)의 tokenizer를 어떤 설정으로 학습했는지, 특히 BpeTrainer의 initial_alphabet에 byte 256개를 주었는지. 7.1은 vocabulary에 byte 21개(04 06 13 14 16 1D C0 C1 F1 F2 F5~FF)의 기호가 없다는 것과 initial_alphabet 없이 학습하면 같은 현상이 생긴다는 것만 보이고 원인은 단정하지 않았다 | 7.1 | SmolLM 학습 저장소(huggingface/smollm)의 tokenizer 학습 스크립트나 SmolLM 블로그·보고서에서 학습 설정을 확인한다 |
| OQ-057 | tokenizers 0.23.3의 WordPieceTrainer가 같은 입력·같은 설정에서 실행마다 다른 vocabulary(`##` token 1,286~1,290개, corpus token 수 155,348~155,350, id 순서)를 내는 까닭. BpeTrainer·UnigramTrainer는 매번 같았고, RAYON_NUM_THREADS=1에서도 변동이 남았다. 7.1은 결과의 범위만 적고 원인을 쓰지 않았다 | 7.1 | tokenizers 소스 models/wordpiece/trainer.rs와 BpeTrainer에서 continuing_subword_prefix를 쓸 때의 처리(HashMap 순회 순서 등)를 읽는다 |
| OQ-058 | WordPiece 원 논문(Schuster·Nakajima, 「Japanese and Korean Voice Search」, ICASSP 2012)의 학습 점수 정의. 7.1은 Wu 등 2016(likelihood 최대화)과 Transformers 문서(score 식)를 「표준과 관례」 상자로 나란히 두었다 | 7.1 | ICASSP 2012 논문 본문(IEEE Xplore 6289079 또는 Google Research 공개 PDF)을 받아 §의 학습 절차를 읽는다 |
| OQ-059 | exposure bias의 한국어 번역어(「노출 편향」 등)를 쓰는 1차 출처가 있는가 | 7.2 | 한국어 교과서·학회 용어집에서 exposure bias의 번역어를 찾는다. 찾기 전까지 용어집 한국어 칸은 —로 둔다 |
| OQ-060 | Pope 등 「Efficiently Scaling Transformer Inference」를 학회판(MLSys 2023)으로 인용할 것인가 | 7.2 | proceedings.mlsys.org의 논문 쪽을 받아 학회판 표시를 확인하고, 확인되면 키를 Pope2023으로 바꾼다 |
| OQ-061 | Welleck 등 「Neural Text Generation with Unlikelihood Training」이 ICLR 2020 학회판으로 실렸는가 | 7.3 | openreview.net의 학회판 쪽이나 ICLR 2020 proceedings 목록을 받아 확인하고, 확인되면 키를 Welleck2020으로 바꾸고 본문 인용을 함께 고친다 |
| OQ-062 | stationary Markov chain의 entropy rate 식 H = −Σ_i μ_i Σ_j P_ij log P_ij와, 참 모델의 평균 NLL이 열이 길어질수록 H로 다가간다는 서술을 받칠 출처 | 7.4 | 정보 이론 교과서(Cover·Thomas 「Elements of Information Theory」 4장 등)의 entropy rate 절을 받아 식과 조건(정상 분포, 수렴)을 대조한다. 본문은 지금 2.3·2.4에서 유도한 설명으로만 쓴다 |
| OQ-063 | perplexity의 한국어 번역어로 자리 잡은 것이 있는지(「혼잡도」·「당혹도」 등이 쓰이는지) | 7.4 | 국내 교과서·학회 용어집에서 쓰임을 확인한다. 확인 전에는 용어집 한국어 칸을 —로 둔다 |
| OQ-064 | SmolLM2-135M의 pre-training 문맥 길이와 rope_theta 100000을 정한 근거(논문 §4.6은 1.7B를 2k→8k로 늘린 일만 적는다) | 7.5 | SmolLM2 학습 설정 공개 자료(학습 config·repository)에서 135M의 sequence length와 RoPE 밑을 확인한다 |
| OQ-065 | Mixtral 8x7B의 47B·13B parameter를 셀 때 embedding·LM head·attention을 어떻게 넣었는지 | 7.5 | Mixtral 공식 checkpoint의 parameter 수 또는 저자 측 설명에서 셈 방식을 확인한다 |
| OQ-066 | transformers dynamic RoPE 식(factor·seq_len/max_pos − (factor − 1))의 원출처와 YaRN 논문 Dynamic NTK 식(s = max(1, l'/L))과의 관계 | 7.5 | 허용 목록 안의 1차 출처(논문·공식 문서)에서 이 식을 설명하는 곳을 찾는다. docstring이 가리키는 Reddit 게시물은 허용 목록 밖이다 |
| OQ-067 | JFT-300M의 label이 사람이 붙인 supervised label인지 weak supervision인지(Dosovitskiy2021은 JFT pre-training을 large-scale supervised pretraining이라 부르고, Mahajan2018 §4는 JFT-300M을 weakly supervised 이미지라 쓴다) | 8.1 | JFT-300M을 소개한 Sun 등(2017) 「Revisiting Unreasonable Effectiveness of Data in Deep Learning Era」 원문에서 label을 만든 방식을 확인한다 |
| OQ-068 | TinyStories의 TinyStoriesV2-GPT4-valid.txt가 GPT-4 생성만으로 되었는지, V2 train 파일과 같은 생성에서 뗀 것인지 | 8.6 | 데이터 카드 다음 revision이나 저자 저장소의 생성 스크립트·설명 확인 |
| OQ-069 | CDLA-Sharing-1.0에서 Data로 학습한 모델 weight가 Results(§1.11)에 드는지 | 8.6, 9.8, 14.3 | Linux Foundation CDLA FAQ나 해설 문서 확인 |
| OQ-070 | Robins 1995 「Catastrophic forgetting, rehearsal and pseudorehearsal」(Connection Science 7(2))의 pseudo-rehearsal 원 정의 | 8.5 | 원 논문. 원 게재처(tandfonline)가 내려받기 허용 목록 밖이고 doi.org가 403을 돌려줘 받지 못했다. 지금은 DeLange2021 §3.1의 서술로만 쓴다 |
| OQ-071 | SmolLM2-135M pre-training의 decay 끝 learning rate와 학습 sequence 길이 | 8.5 | Allal2025 §6과 model card에는 「20% decay의 WSD, lr 3.0e-3」만 있다. 저자가 공개한 학습 설정 파일을 허용 목록 안에서 찾는다 |
