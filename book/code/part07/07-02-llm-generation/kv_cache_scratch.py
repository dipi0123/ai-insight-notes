"""7.2장 §4: 작은 무작위 decoder-only Transformer에 KV cache를 직접 붙인다.

5.8장 모델과 같은 꼴(pre-norm block, causal multi-head self-attention, learned positional embedding)을
이 파일 안에 다시 짠다(장끼리 import하지 않는다). 학습하지 않은 무작위 weight(seed 5)로
cache 없이 열 전체를 넣은 logits와 cache로 token을 하나씩 넣은 logits를 비교한다.

shape 표기: B = batch, T = 길이, D = 모델 차원, h = head 수, d_h = D / h, V = vocabulary 크기.
"""
import math

import torch
from torch import nn

V, D, H, L, D_FF, MAX_LEN = 50, 32, 4, 2, 128, 64


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.d_h = D // H
        self.qkv = nn.Linear(D, 3 * D)                  # W_Q·W_K·W_V (3D, D)
        self.out = nn.Linear(D, D)                      # W_O

    def forward(self, x, cache=None):                   # x: (B, n, D), n = 이번에 넣는 token 수
        B, n, _ = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, n, H, self.d_h).transpose(1, 2) for t in (q, k, v))   # (B, h, n, d_h)
        if cache is not None:                           # 앞 위치의 key·value 뒤에 이어 붙인다
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v               # (B, h, t, d_h), t = 지금까지 길이
        t = k.size(2)
        S = q @ k.transpose(-2, -1) / math.sqrt(self.d_h)   # (B, h, n, t)
        # 새 query i(전체 위치 t - n + i)는 key 위치 j ≤ t - n + i만 본다
        mask = torch.ones(n, t, dtype=torch.bool).triu(diagonal=t - n + 1)
        A = torch.softmax(S.masked_fill(mask, float("-inf")), dim=-1)
        return self.out((A @ v).transpose(1, 2).reshape(B, n, D))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(D), Attention()
        self.ln2 = nn.LayerNorm(D)
        self.ffn = nn.Sequential(nn.Linear(D, D_FF), nn.GELU(), nn.Linear(D_FF, D))

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        return x + self.ffn(self.ln2(x))


class TinyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, D), nn.Embedding(MAX_LEN, D)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.ln_f = nn.LayerNorm(D)

    def forward(self, ids, caches=None, start=0):       # ids: (B, n), start = 첫 token의 위치 번호
        n = ids.size(1)
        x = self.tok(ids) + self.pos(torch.arange(start, start + n))
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        return self.ln_f(x) @ self.tok.weight.T         # weight tying: (B, n, V)


@torch.no_grad()
def main():
    torch.manual_seed(5)
    model = TinyDecoder().eval()
    ids = torch.randint(0, V, (1, 12))                  # prompt 8 + 뒤에 넣을 token 4
    full = model(ids)                                   # cache 없이 열 전체: (1, 12, V)

    caches = [{} for _ in range(L)]
    parts = [model(ids[:, :8], caches)]                 # prefill: 위치 0~7
    for t in range(8, 12):                              # 하나씩: 위치 번호는 cache 길이에서 잇는다
        parts.append(model(ids[:, t:t + 1], caches, start=caches[0]["k"].size(2)))
    inc = torch.cat(parts, dim=1)
    print("logits", tuple(full.shape), "cache 유무 최대 차이", f"{(full - inc).abs().max().item():.3e}")
    print("cache key shape(layer 0)", tuple(caches[0]["k"].shape))

    caches = [{} for _ in range(L)]                     # 위치 번호를 0부터 다시 매기면
    model(ids[:, :8], caches)
    wrong = model(ids[:, 8:9], caches, start=0)
    print("위치 0으로 다시 매긴 token의 logits 차이", f"{(full[:, 8] - wrong[:, 0]).abs().max().item():.3f}")

    prompt = ids[:, :8]
    seq = prompt                                        # greedy 20 token: cache 없음
    for _ in range(20):
        seq = torch.cat([seq, model(seq)[:, -1:].argmax(-1)], dim=1)
    caches = [{} for _ in range(L)]                     # greedy 20 token: cache
    out = [model(prompt, caches)[:, -1:].argmax(-1)]
    for _ in range(19):
        out.append(model(out[-1], caches, start=caches[0]["k"].size(2))[:, -1:].argmax(-1))
    gen = torch.cat([prompt, *out], dim=1)
    print("greedy 20 token 열이 같은가", torch.equal(seq, gen), seq[0, 8:].tolist())
    print("cache 길이", caches[0]["k"].size(2), "= prompt 8 + 새 token 20 - 1")


if __name__ == "__main__":
    main()
