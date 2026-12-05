"""4.8장: MPS(Apple GPU)가 있으면 학습 step의 단계마다 tensor가 차지한 MPS 메모리를 읽는다.

measure_memory.py와 같은 MLP와 데이터(B = 256)를 mps로 옮겨 Adam으로 2 step 돈다.
값은 기계·macOS·PyTorch 버전에 따라 다르다. MPS가 없으면 그렇다고 출력하고 끝낸다.
"""
import torch
import torch.nn.functional as F
from torch import nn

WIDTH, DEPTH, K = 512, 8, 10


def make(B):
    """measure_memory.py와 같은 모델(seed 0)과 데이터(seed 1)."""
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU()) for _ in range(DEPTH)], nn.Linear(WIDTH, K))
    torch.manual_seed(1)
    return model, torch.randn(B, WIDTH), torch.randint(0, K, (B,))


def allocated():
    torch.mps.synchronize()                    # 넣은 계산이 끝난 뒤에 읽는다
    return torch.mps.current_allocated_memory()


def main():
    print(f"torch {torch.__version__}")
    if not torch.backends.mps.is_available():
        print("MPS를 쓸 수 없다: 이 스크립트는 MPS가 있을 때만 잰다")
        return
    model, X, y = make(256)
    model, X, y = model.to("mps"), X.to("mps"), y.to("mps")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    print("단계 | current_allocated_memory 바이트")
    print(f"모델·데이터를 옮긴 뒤 | {allocated():,}")
    for step in range(2):
        loss = F.cross_entropy(model(X), y)
        print(f"step {step} forward+loss 뒤 | {allocated():,}")
        loss.backward()
        print(f"step {step} backward 뒤 | {allocated():,}")
        opt.step()
        print(f"step {step} Adam step 뒤 | {allocated():,}")
        opt.zero_grad(set_to_none=True)
        print(f"step {step} zero_grad 뒤 | {allocated():,}")
    print(f"driver_allocated_memory {torch.mps.driver_allocated_memory():,}")
    print(f"recommended_max_memory {torch.mps.recommended_max_memory():,}")


if __name__ == "__main__":
    main()
