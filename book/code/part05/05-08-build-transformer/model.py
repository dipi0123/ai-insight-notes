"""5.8장: nn.Linear·nn.Embedding·nn.LayerNorm과 tensor 연산만으로 짠 decoder-only Transformer.

학습 코드와 떼어 둔 모델 정의다. 8.6장이 이 파일을 복사해 쓴다.
shape 표기: B = batch, T = 길이, D = 모델 차원, h = head 수, d_h = D / h, V = vocabulary 크기.
"""
import math

import torch
from torch import nn


def causal_mask(T, device=None):
    """(T, T) bool. True = 막는 칸(key 위치 j > query 위치 i)."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)


def sinusoidal_table(T, D):
    """원 Transformer의 sine·cosine 위치 표 (T, D). 학습하지 않는다."""
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    freq = 10000 ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)
    pe = torch.zeros(T, D)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class CausalSelfAttention(nn.Module):
    def __init__(self, D, h, causal=True):
        super().__init__()
        assert D % h == 0
        self.h, self.d_h, self.causal = h, D // h, causal
        self.qkv = nn.Linear(D, 3 * D)                  # W_Q·W_K·W_V를 쌓은 (3D, D)
        self.out = nn.Linear(D, D)                      # W_O (D, D)

    def forward(self, x, return_weights=False):         # x: (B, T, D)
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)          # 각 (B, T, D)
        q, k, v = (t.view(B, T, self.h, self.d_h).transpose(1, 2) for t in (q, k, v))   # 각 (B, h, T, d_h)
        S = q @ k.transpose(-2, -1) / math.sqrt(self.d_h)   # score (B, h, T, T)
        if self.causal:
            S = S.masked_fill(causal_mask(T, x.device), float("-inf"))
        A = torch.softmax(S, dim=-1)                    # attention weight (B, h, T, T)
        y = (A @ v).transpose(1, 2).reshape(B, T, D)    # head를 이어 붙인다 (B, T, D)
        y = self.out(y)
        return (y, A) if return_weights else y


class FFN(nn.Module):
    def __init__(self, D, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(D, d_ff)                   # W_1 (d_ff, D)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, D)                   # W_2 (D, d_ff)

    def forward(self, x):                               # (B, T, D) -> (B, T, D)
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """pre-norm block: x + Attn(LN(x)), 그다음 x + FFN(LN(x)). attention=False면 attention sublayer를 뺀다."""

    def __init__(self, D, h, d_ff, attention=True, causal=True, norm_first=True):
        super().__init__()
        self.norm_first = norm_first
        if attention:
            self.ln1 = nn.LayerNorm(D)
            self.attn = CausalSelfAttention(D, h, causal)
        else:
            self.ln1 = self.attn = None
        self.ln2 = nn.LayerNorm(D)
        self.ffn = FFN(D, d_ff)

    def forward(self, x, weights=None):                 # (B, T, D) -> (B, T, D)
        if self.attn is not None:
            if self.norm_first:
                a, A = self.attn(self.ln1(x), return_weights=True)
                x = x + a
            else:                                       # post-norm(바꿔 보기)
                a, A = self.attn(x, return_weights=True)
                x = self.ln1(x + a)
            if weights is not None:
                weights.append(A)
        if self.norm_first:
            return x + self.ffn(self.ln2(x))
        return self.ln2(x + self.ffn(x))


class TinyTransformer(nn.Module):
    """token id (B, T) -> logits (B, T, V).

    pos: "learned"(위치마다 학습하는 표, max_len행), "sinusoidal"(고정 표), None(위치 정보 없음).
    """

    def __init__(self, V=11, D=64, h=4, L=2, d_ff=256, max_len=16, pos="learned",
                 attention=True, causal=True, norm_first=True):
        super().__init__()
        self.tok = nn.Embedding(V, D)                   # (V, D)
        self.pos_kind = pos
        if pos == "learned":
            self.pos = nn.Embedding(max_len, D)         # (max_len, D)
        elif pos == "sinusoidal":
            self.register_buffer("pe", sinusoidal_table(max_len, D), persistent=False)
        self.blocks = nn.ModuleList(Block(D, h, d_ff, attention, causal, norm_first) for _ in range(L))
        self.ln_f = nn.LayerNorm(D) if norm_first else nn.Identity()   # pre-norm은 마지막 LayerNorm을 하나 더 둔다
        self.head = nn.Linear(D, V)                     # (V, D) + bias (V,)

    def forward(self, ids, weights=None):               # ids: (B, T)
        T = ids.size(1)
        x = self.tok(ids)                               # (B, T, D)
        if self.pos_kind == "learned":
            x = x + self.pos(torch.arange(T, device=ids.device))   # (T, D)가 batch 축으로 broadcast된다
        elif self.pos_kind == "sinusoidal":
            x = x + self.pe[:T]
        for block in self.blocks:
            x = block(x, weights)
        return self.head(self.ln_f(x))                  # (B, T, V)


@torch.no_grad()
def greedy(model, prefix, n_new):
    """prefix (B, T0) 뒤에 마지막 위치 logit의 argmax를 n_new번 이어 붙인다. KV cache 없이 매번 열 전체를 넣는다."""
    seq = prefix
    for _ in range(n_new):
        nxt = model(seq)[:, -1].argmax(dim=-1, keepdim=True)   # (B, 1)
        seq = torch.cat([seq, nxt], dim=1)
    return seq[:, prefix.size(1):]
