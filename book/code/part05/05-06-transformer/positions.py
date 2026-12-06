"""5.6장 §5: 위치 정보가 없을 때의 순서 바꾸기와 sinusoidal positional encoding의 회전 성질을 확인한다."""
import argparse
import json
import math

import torch
from torch import nn

D, H, D_FF, B, T = 16, 4, 64, 2, 10


def sinusoidal(T, D):
    pos = torch.arange(T, dtype=torch.float32)[:, None]                     # (T, 1)
    freq = 10000 ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)       # (D/2,) 차원 쌍마다 ω_i
    pe = torch.zeros(T, D)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe, freq


def shift_by_rotation(pe, freq, k):
    """차원 쌍 (2i, 2i+1)마다 2×2 회전을 곱해 PE[pos]에서 PE[pos + k]를 만든다."""
    c, s = torch.cos(k * freq), torch.sin(k * freq)
    out = torch.empty_like(pe)
    out[:, 0::2] = c * pe[:, 0::2] + s * pe[:, 1::2]                        # sin(a + b)
    out[:, 1::2] = -s * pe[:, 0::2] + c * pe[:, 1::2]                       # cos(a + b)
    return out


def perm_gap(seed):
    torch.manual_seed(seed)
    block = nn.TransformerEncoderLayer(D, H, D_FF, dropout=0.0, batch_first=True)
    x = torch.randn(B, T, D)
    perm = torch.randperm(T)
    pe, _ = sinusoidal(T, D)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)     # True = 막는 칸(nn.MultiheadAttention의 뜻)
    gap = lambda f, z: (f(z)[:, perm] - f(z[:, perm])).abs().max().item()
    return {"none": gap(block, x),
            "pe": gap(lambda z: block(z + pe), x),                           # 위치 표는 순서를 바꾸지 않고 더한다
            "causal": gap(lambda z: block(z, src_mask=causal), x)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="결과를 쓸 JSON 파일")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}")
    rows = []
    for seed in range(5):
        r = perm_gap(seed)
        rows.append(r)
        print(f"seed {seed}  위치 정보 없음 {r['none']:.3g}  sinusoidal을 더함 {r['pe']:.3g}  causal mask {r['causal']:.3g}")
    pe, freq = sinusoidal(2048, 512)
    rot = {}
    for k in (1, 10, 100):
        rot[k] = (shift_by_rotation(pe[:-k], freq, k) - pe[k:]).abs().max().item()
        print(f"D 512, T 2048, k {k}: 회전으로 만든 PE[pos + k]와 표의 최대 차이 {rot[k]:.3g}")
    waves = (2 * math.pi / freq).tolist()
    print(f"파장 최소 {waves[0]:.4f} (2π = {2 * math.pi:.4f}), 최대 {waves[-1]:.1f} "
          f"(10000^((D-2)/D)·2π = {10000 ** (510 / 512) * 2 * math.pi:.1f}, 10000·2π = {10000 * 2 * math.pi:.1f})")
    h = (all(r["none"] <= 1e-5 for r in rows), all(r["pe"] >= 1e-2 for r in rows), all(r["causal"] >= 1e-2 for r in rows))
    print(f"가설 (a) {h[0]}  (b) {h[1]}  (c) {h[2]}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"perm": rows, "rotation": rot, "wavelength": [waves[0], waves[-1]]}, f, indent=1)


if __name__ == "__main__":
    main()
