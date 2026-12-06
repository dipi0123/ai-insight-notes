"""5.5장 §3: score를 sqrt(d_k)로 나눌 때와 나누지 않을 때 softmax가 어떻게 달라지는지 seed 0~4로 잰다.

query 하나와 key T = 16개의 쌍 512개를 표준 정규 분포에서 뽑는다. 쌍마다 score 16개에 softmax를 씌우고,
가장 큰 attention weight의 평균과, loss = sum(a * g)를 score로 미분한 gradient의 norm(행마다 L2) 평균을 낸다.
g는 뒤 layer에서 돌아온 gradient 대신 쓰는 표준 정규 난수다.
"""
import argparse
import json
import math
import statistics

import torch

T, PAIRS = 16, 512
D_KS = (16, 64, 256, 1024)
SEEDS = range(5)


def measure(d_k, seed):
    torch.manual_seed(seed)
    q, k = torch.randn(PAIRS, 1, d_k), torch.randn(PAIRS, T, d_k)
    raw = (q @ k.transpose(-2, -1)).squeeze(1)              # (PAIRS, T)
    g = torch.randn(PAIRS, T, generator=torch.Generator().manual_seed(1000 + seed))
    out = {}
    for name, scale in (("나누지 않음", 1.0), ("sqrt(d_k)로 나눔", 1 / math.sqrt(d_k))):
        s = (raw * scale).requires_grad_()
        a = torch.softmax(s, dim=-1)
        (a * g).sum().backward()
        out[name] = (a.max(dim=-1).values.mean().item(), s.grad.norm(dim=-1).mean().item())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", help="결과를 쓸 JSON 파일")
    args = p.parse_args()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, T = {T}, 쌍 {PAIRS}개, seed 0~4")
    res = {}
    for d_k in D_KS:
        runs = [measure(d_k, s) for s in SEEDS]
        for name in runs[0]:
            mx = [r[name][0] for r in runs]
            gn = [r[name][1] for r in runs]
            res[f"{d_k}/{name}"] = {"max_weight": mx, "grad_norm": gn}
            print(f"d_k {d_k:5d} {name:16s} 가장 큰 weight {statistics.fmean(mx):.4f} ± {statistics.stdev(mx):.4f}"
                  f"  score gradient norm {statistics.fmean(gn):.4g} ± {statistics.stdev(gn):.2g}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
