"""5.5장 §7: 길이 T에 따른 attention의 시간과 score 메모리를 CPU에서 잰다.

D = 512, head 8개(d_h = 64), batch 1, float32. T마다
  (a) projection 넷(Q·K·V·O, nn.Linear(512, 512))
  (b) 직접 구현한 attention 핵심(Q K^T / sqrt(d_h), softmax, @ V)
  (c) 같은 q·k·v에 F.scaled_dot_product_attention
의 시간을 warm-up 뒤 여러 번 재어 중앙값을 내고, (b)가 만든 score tensor의 바이트를 4·B·h·T^2와 대조한다.
시간은 기계와 그때의 부하에 따라 다르므로 T가 두 배일 때의 배율로 읽는다.
"""
import argparse
import json
import math
import statistics
import time

import torch
import torch.nn.functional as F
from torch import nn

B, D, H = 1, 512, 8
D_H = D // H
TS = (256, 512, 1024, 2048, 4096)
WARMUP = 3
REPS = {256: 20, 512: 20, 1024: 20, 2048: 10, 4096: 5}


def median_ms(fn, reps):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", help="결과를 쓸 JSON 파일")
    args = p.parse_args()
    torch.manual_seed(0)
    proj = nn.ModuleList(nn.Linear(D, D) for _ in range(4))   # W_Q, W_K, W_V, W_O
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, D = {D}, h = {H}, B = {B}, float32 CPU")
    print("T | projection 넷 ms | attention 핵심 ms | SDPA ms | score 바이트 | 4·B·h·T^2")
    rows = []
    with torch.no_grad():
        for T in TS:
            x = torch.randn(B, T, D)
            split = lambda t: t.view(B, T, H, D_H).transpose(1, 2)   # (B, h, T, d_h)
            q, k, v = (split(m(x)) for m in proj[:3])

            def projections():
                o = [m(x) for m in proj[:3]]
                return proj[3](o[0])

            def core():
                s = q @ k.transpose(-2, -1) / math.sqrt(D_H)          # (B, h, T, T)
                return torch.softmax(s, dim=-1) @ v

            s = q @ k.transpose(-2, -1)
            nbytes = s.element_size() * s.nelement()
            del s
            t_proj = median_ms(projections, REPS[T])
            t_core = median_ms(core, REPS[T])
            t_sdpa = median_ms(lambda: F.scaled_dot_product_attention(q, k, v), REPS[T])
            rows.append({"T": T, "proj_ms": t_proj, "core_ms": t_core, "sdpa_ms": t_sdpa, "score_bytes": nbytes})
            print(f"{T} | {t_proj:.3f} | {t_core:.3f} | {t_sdpa:.3f} | {nbytes} | {4 * B * H * T * T}")
    print("T가 두 배일 때 시간 비의 log2(slope)")
    for a, b in zip(rows, rows[1:]):
        sl = {key: math.log2(b[key] / a[key]) for key in ("proj_ms", "core_ms", "sdpa_ms")}
        print(f"{a['T']} -> {b['T']}: projection {sl['proj_ms']:.2f}, 핵심 {sl['core_ms']:.2f}, SDPA {sl['sdpa_ms']:.2f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
