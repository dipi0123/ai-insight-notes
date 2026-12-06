"""5.8장: 직접 짠 모델이 맞는지 학습 전에 확인한다.

C1 attention 하나를 F.scaled_dot_product_attention(is_causal=True)와 비교
C2 뒤 위치를 바꿔도 앞 위치의 logits가 그대로인지
C3 block 하나를 weight를 복사한 nn.TransformerEncoderLayer(norm_first=True)와 비교
그리고 parameter 수 손 계산과 학습 전 첫 loss.
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import Block, CausalSelfAttention, TinyTransformer, causal_mask   # noqa: E402
from train import make_batch                            # noqa: E402

D, h, d_ff, T, B = 64, 4, 256, 16, 3
print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}")

# C1: 같은 qkv·출력 projection으로 직접 짠 causal attention과 SDPA
torch.manual_seed(0)
attn = CausalSelfAttention(D, h)
x = torch.randn(B, T, D)
with torch.no_grad():
    mine = attn(x)
    q, k, v = (t.view(B, T, h, D // h).transpose(1, 2) for t in attn.qkv(x).split(D, dim=-1))
    ref = attn.out(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
print(f"C1 직접 구현 vs SDPA(is_causal=True) 최대 차이: {(mine - ref).abs().max().item():.3e}")

# C2: 위치 10~15만 바꾼 입력에서 위치 0~9의 logits
torch.manual_seed(0)
model = TinyTransformer()
model.eval()
ids = torch.randint(0, 11, (B, T), generator=torch.Generator().manual_seed(1))
ids2 = ids.clone()
ids2[:, 10:] = torch.randint(0, 11, (B, 6), generator=torch.Generator().manual_seed(2))
with torch.no_grad():
    d = (model(ids) - model(ids2)).abs().amax(dim=(0, 2))    # 위치별 최대 차이 (T,)
print(f"C2 위치 0~9의 logits 최대 차이: {d[:10].max().item()} · 위치 10~15: {d[10:].min().item():.3f} ~ {d[10:].max().item():.3f}")

# C3: 직접 짠 block과 nn.TransformerEncoderLayer
torch.manual_seed(0)
blk = Block(D, h, d_ff).eval()
ref = nn.TransformerEncoderLayer(D, h, d_ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True).eval()
pairs = {"self_attn.in_proj_weight": blk.attn.qkv.weight, "self_attn.in_proj_bias": blk.attn.qkv.bias,
         "self_attn.out_proj.weight": blk.attn.out.weight, "self_attn.out_proj.bias": blk.attn.out.bias,
         "linear1.weight": blk.ffn.fc1.weight, "linear1.bias": blk.ffn.fc1.bias,
         "linear2.weight": blk.ffn.fc2.weight, "linear2.bias": blk.ffn.fc2.bias,
         "norm1.weight": blk.ln1.weight, "norm1.bias": blk.ln1.bias, "norm2.weight": blk.ln2.weight, "norm2.bias": blk.ln2.bias}
with torch.no_grad():
    for name, p in ref.named_parameters():
        p.copy_(pairs[name])                            # 같은 shape, 같은 순서(q, k, v)
mask = causal_mask(T)                                   # True = 막음(nn.MultiheadAttention의 뜻)
x = torch.randn(B, T, D)
with torch.no_grad():
    mine = blk(x)
    fast = ref(x, src_mask=mask)
    hint_only = ref(x, is_causal=True)                  # src_mask 없이 힌트만
    no_mask = ref(x)
slow = ref(x, src_mask=mask)                            # grad를 켠 경로
print(f"C3 block vs nn.TransformerEncoderLayer(src_mask=causal) 최대 차이: no_grad {(mine - fast).abs().max().item():.3e}"
      f" · grad 켬 {(mine - slow).abs().max().item():.3e}")
print(f"   no_grad에서 is_causal=True만 줬을 때: 직접 구현과 {(mine - hint_only).abs().max().item():.3f}"
      f" · mask 없는 결과와 {(hint_only - no_mask).abs().max().item():.3e}")

# parameter 수
emb, pos = 11 * D, 16 * D
attn_n, ffn_n, ln_n = 4 * D * D + 4 * D, 2 * D * d_ff + d_ff + D, 2 * D
block_n = attn_n + ffn_n + 2 * ln_n
hand = emb + pos + 2 * block_n + ln_n + (D * 11 + 11)
print(f"parameter 손 계산: embedding {emb} + 위치 {pos} + block {block_n} × 2 + 마지막 LayerNorm {ln_n} + 출력 {D * 11 + 11} = {hand}")
print(f"parameter numel 합: {sum(p.numel() for p in model.parameters())}"
      f" · block 하나 {sum(p.numel() for p in model.blocks[0].parameters())}"
      f" · nn.TransformerEncoderLayer {sum(p.numel() for p in ref.parameters())}")

# 학습 전 첫 loss: train.py와 같은 초기값(seed 0)과 첫 batch(생성기 seed 0)
x, y = make_batch(64, 8, torch.Generator().manual_seed(0))
with torch.no_grad():
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits.flatten(0, 1), y.flatten()).item()
p_sep = torch.softmax(logits[:, 8:], dim=-1)[..., 10].mean().item()
print(f"학습 전 첫 loss {loss:.4f} (log 11 = {math.log(11):.4f}, log 10 = {math.log(10):.4f}) · 출력 절반에서 구분 token 확률 평균 {p_sep:.4f}")
