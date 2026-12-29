"""8.5장의 원래 분야 proxy (a): 학습 전 모델이 스스로 낸 글.

CPU float32에서 <|endoftext|>(0) 하나로 시작해 softmax 확률 전체(temperature 1, top-k·top-p 없음)에서
256 token씩 16개를 뽑는다. transformers의 generate는 기본값이 greedy이고 top_k 50이라 쓰지 않고 직접 뽑는다.
<|endoftext|>가 나와도 멈추지 않는다. seed 5로 한 번 만들고 token id의 sha256을 기록과 대조한다.
"""
import hashlib
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoModelForCausalLM                          # noqa: E402

from data import EOS, REPO, REV                                         # noqa: E402

N, LEN, SEED = 16, 256, 5
SHA256 = "cbb8dcdc2b570645e1ac14ffd8519315b7adcad8e4d8d6875baa400e82ccf9f0"   # Apple M5 Pro CPU, torch 2.11.0


@torch.no_grad()
def make(n=N, length=LEN, seed=SEED):
    """(n, length + 1) token id. 첫 열은 <|endoftext|>(0)."""
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    g = torch.Generator().manual_seed(seed)
    x = torch.full((n, 1), EOS, dtype=torch.long)
    out = model(x, use_cache=True)
    seq = [x]
    for i in range(length):
        probs = torch.softmax(out.logits[:, -1].float(), dim=-1)         # temperature 1, 자르지 않는다
        nxt = torch.multinomial(probs, 1, generator=g)                   # (n, 1)
        seq.append(nxt)
        if i + 1 < length:
            out = model(nxt, cache=out.cache, use_cache=True)
    return torch.cat(seq, dim=1)


def digest(ids):
    return hashlib.sha256(ids.to(torch.int64).numpy().astype("<i8").tobytes()).hexdigest()


if __name__ == "__main__":
    from data import tokenizer
    torch.set_num_threads(6)
    t0 = time.perf_counter()
    s = make()
    print(f"자기 sample {tuple(s.shape)}, sha256 {digest(s)}, {time.perf_counter() - t0:.1f}초(CPU)")
    tok = tokenizer()
    for i in range(2):
        print(repr(tok.decode(s[i, 1:41])))
