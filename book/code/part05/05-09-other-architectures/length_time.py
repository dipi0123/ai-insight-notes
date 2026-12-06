"""5.9장 §8.2: 길이 T마다 LTI SSM의 recurrence·FFT convolution과 causal attention 핵심의 CPU 시간을 같은 실행에서 잰다.
생성 한 step(recurrence 한 step, query 하나의 attention)의 시간도 잰다."""
import argparse
import json
import math
import statistics
import time

import torch

D, N, DELTA = 64, 16, 0.01
LENGTHS = (256, 512, 1024, 2048, 4096)


def timed(fn, reps):
    for _ in range(3):                                              # warm-up
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, D {D}, N {N}")
    torch.manual_seed(0)
    A = -torch.exp(torch.randn(D, N))                               # 대각 A, channel마다 N개
    B, C = torch.randn(D, N), torch.randn(D, N)
    A_bar = torch.exp(DELTA * A)                                    # ZOH
    B_bar = (A_bar - 1) / A * B
    rows = []
    with torch.no_grad():
        for T in LENGTHS:
            x = torch.randn(T, D)
            q, k, v = torch.randn(T, 64), torch.randn(T, 64), torch.randn(T, 64)
            blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

            def rec():
                h, ys = torch.zeros(D, N), []
                for t in range(T):
                    h = A_bar * h + B_bar * x[t, :, None]
                    ys.append((C * h).sum(dim=-1))
                return torch.stack(ys)                              # (T, D)

            def fft():
                pw = torch.arange(T, dtype=torch.float32)[:, None, None]
                K = (C * A_bar ** pw * B_bar).sum(dim=-1)           # K̄ (T, D)
                n = 2 * T
                return torch.fft.irfft(torch.fft.rfft(x, n=n, dim=0) * torch.fft.rfft(K, n=n, dim=0), n=n, dim=0)[:T]

            def attn():
                s = (q @ k.T / 8.0).masked_fill(blocked, float("-inf"))
                return torch.softmax(s, dim=-1) @ v

            h_state = torch.randn(D, N)

            def rec_step():
                h = A_bar * h_state + B_bar * x[-1, :, None]
                return (C * h).sum(dim=-1)

            def attn_step():
                s = q[-1:] @ k.T / 8.0                              # query 하나와 앞 T개 key
                return torch.softmax(s, dim=-1) @ v

            reps = 20 if T <= 1024 else (10 if T == 2048 else 5)
            r = {"T": T, "diff_rec_fft": (rec() - fft()).abs().max().item(),
                 "rec_ms": timed(rec, reps), "fft_ms": timed(fft, reps), "attn_ms": timed(attn, reps),
                 "rec_step_ms": timed(rec_step, 200), "attn_step_ms": timed(attn_step, 200)}
            rows.append(r)
            print(f"T {T}: recurrence {r['rec_ms']:.3f} ms, FFT conv {r['fft_ms']:.3f} ms, attention {r['attn_ms']:.3f} ms | "
                  f"한 step: recurrence {r['rec_step_ms'] * 1000:.1f} µs, attention {r['attn_step_ms'] * 1000:.1f} µs | "
                  f"|recurrence - FFT| {r['diff_rec_fft']:.2e}")
    for key, name in (("rec_ms", "recurrence"), ("fft_ms", "FFT conv"), ("attn_ms", "attention")):
        sl = [math.log2(rows[i + 1][key] / rows[i][key]) for i in range(len(rows) - 1)]
        print(f"slope {name}: " + ", ".join(f"{s:.2f}" for s in sl))
    last = {key: math.log2(rows[-1][key] / rows[-2][key]) for key in ("rec_ms", "fft_ms", "attn_ms")}
    print(f"H7(2048→4096에서 attention slope > recurrence, > FFT): {last['attn_ms'] > last['rec_ms'] and last['attn_ms'] > last['fft_ms']}")
    r_rec = rows[-1]["rec_step_ms"] / rows[0]["rec_step_ms"]
    r_att = rows[-1]["attn_step_ms"] / rows[0]["attn_step_ms"]
    print(f"한 step 시간 비 T=4096/T=256: recurrence {r_rec:.2f}, attention {r_att:.2f} | H8: {r_rec < 1.5 and r_att > 1.5}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
