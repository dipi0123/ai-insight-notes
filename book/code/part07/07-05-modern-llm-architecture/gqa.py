"""7.5장 §5: grouped-query attention(GQA)을 세 가지로 계산해 같은지 seed 5~9에서 확인한다.

query head h = 9, key·value head h_kv = 9·3·1(9면 multi-head, 1이면 multi-query), T = 16, d_h = 64.
(a) repeat_interleave로 key·value를 h개로 늘린 뒤 causal scaled_dot_product_attention
(b) scaled_dot_product_attention(enable_gqa=True)
(c) query를 (h_kv, h / h_kv) 묶음으로 나눠 늘리지 않은 key·value와 바로 곱한다
끝에 SmolLM2(L = 30, d_h = 64)의 float32 KV cache byte/token을 h_kv마다 센다.
"""
import torch
import torch.nn.functional as F

H, T, D_H = 9, 16, 64


def grouped(q, k, v):                         # (c) 늘리지 않고 묶음으로
    B, h, T, d = q.shape
    h_kv = k.shape[1]
    qg = q.view(B, h_kv, h // h_kv, T, d)                                # 묶음 안의 query head들
    s = qg @ k[:, :, None].transpose(-1, -2) / d ** 0.5                  # (B, h_kv, g, T, T)
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    return (torch.softmax(s, dim=-1) @ v[:, :, None]).reshape(B, h, T, d)


def main():
    for seed in range(5, 10):
        row = []
        for h_kv in (9, 3, 1):
            torch.manual_seed(seed)
            q = torch.randn(1, H, T, D_H)
            k, v = torch.randn(1, h_kv, T, D_H), torch.randn(1, h_kv, T, D_H)
            r = H // h_kv
            a = F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=True)
            b = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            c = grouped(q, k, v)
            row.append(f"h_kv={h_kv}: (a)-(b) {(a - b).abs().max().item():.1e}, (a)-(c) {(a - c).abs().max().item():.1e}")
        print(f"seed {seed}: " + "; ".join(row))
    for h_kv in (9, 3, 1):
        per_token = 2 * 30 * h_kv * D_H * 4
        print(f"SmolLM2 float32 KV cache, h_kv={h_kv}: token당 {per_token} byte, 8,192 token {per_token * 8192} byte")


if __name__ == "__main__":
    main()
