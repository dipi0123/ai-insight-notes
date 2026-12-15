"""7.5장 §4: rotary position embedding(RoPE)의 성질을 seed 5~9에서 확인한다.

1. 점수 q_m·k_n이 m − n에만 달린다: m − n = 3인 위치 쌍 넷의 점수 차이.
2. rotate_half 꼴(transformers Llama)과 짝수·홀수 꼴(RoFormer 식 34)은 차원 순서만 바꾼 같은 회전이다.
3. 직접 만든 cos·sin과 transformers LlamaRotaryEmbedding의 차이(SmolLM2 config, weight는 읽지 않는다).
4. 밑 b = 10000·100000에서 차원 쌍마다의 파장 2π/θ_i.
5. 설치된 transformers Llama 구현 파일에 config 키 rope_interleaved가 나오는 수.
"""
import math
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
D_H, BASE = 64, 100000.0
PAIRS = [(3, 0), (10, 7), (100, 97), (5000, 4997)]


def inv_freq(base, d=D_H):
    return 1.0 / base ** (torch.arange(0, d, 2, dtype=torch.float32) / d)   # θ_i, (d/2,)


def rope_half(x, m, base=BASE):               # 앞 절반과 뒤 절반의 같은 자리가 쌍
    ang = m * inv_freq(base)
    c, s = torch.cat([ang.cos(), ang.cos()]), torch.cat([ang.sin(), ang.sin()])
    half = x.shape[-1] // 2
    return x * c + torch.cat([-x[half:], x[:half]]) * s


def rope_pairs(x, m, base=BASE):              # 이웃한 두 성분 (x0, x1), (x2, x3), …가 쌍
    ang = m * inv_freq(base)
    x0, x1 = x[0::2], x[1::2]
    out = torch.empty_like(x)
    out[0::2], out[1::2] = x0 * ang.cos() - x1 * ang.sin(), x0 * ang.sin() + x1 * ang.cos()
    return out


def main():
    perm = torch.cat([torch.arange(0, D_H, 2), torch.arange(1, D_H, 2)])   # 짝수 자리 → 앞 절반, 홀수 → 뒤 절반
    for seed in range(5, 10):
        torch.manual_seed(seed)
        q, k = torch.randn(D_H), torch.randn(D_H)
        scores = [(rope_half(q, m) @ rope_half(k, n)).item() for m, n in PAIRS]
        far = (rope_half(q, 50) @ rope_half(k, 0)).item()
        same = (rope_pairs(q, 7)[perm] - rope_half(q[perm], 7)).abs().max().item()
        s_pair = (rope_pairs(q, 9) @ rope_pairs(k, 2)).item()
        s_half = (rope_half(q[perm], 9) @ rope_half(k[perm], 2)).item()
        print(f"seed {seed}: m−n=3 점수 " + " ".join(f"{s:.5f}" for s in scores)
              + f" 최대 차이 {max(scores) - min(scores):.2e}, m−n=50 점수 {far:.5f}, "
              f"두 꼴 차이 {same:.2e}, 점수 차이 {abs(s_pair - s_half):.2e}")

    cfg = AutoConfig.from_pretrained(REPO, revision=REV)
    emb = LlamaRotaryEmbedding(cfg)
    pos = torch.arange(8192)[None]
    cos, sin = emb(torch.zeros(1, 1, dtype=torch.float32), pos)          # (1, 8192, 64)
    ang = pos[0, :, None].float() * inv_freq(cfg.rope_parameters["rope_theta"])
    ang = torch.cat([ang, ang], dim=-1)
    print("LlamaRotaryEmbedding cos·sin 최대 차이(위치 0~8191)",
          max((cos[0] - ang.cos()).abs().max().item(), (sin[0] - ang.sin()).abs().max().item()))

    for base in (10000.0, BASE):
        lam = 2 * math.pi / inv_freq(base)
        print(f"b = {base:.0f}: 파장 i=0 {lam[0]:.2f}, i=1 {lam[1]:.2f}, i=31 {lam[-1]:.0f}")

    src = Path(transformers.__file__).parent
    files = ["models/llama/configuration_llama.py", "models/llama/modeling_llama.py", "modeling_rope_utils.py"]
    print("rope_interleaved 출현 수:", {f: (src / f).read_text().count("rope_interleaved") for f in files},
          "config 값:", getattr(cfg, "rope_interleaved", None))


if __name__ == "__main__":
    main()
