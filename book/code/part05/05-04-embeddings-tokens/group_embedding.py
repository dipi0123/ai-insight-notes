"""5.4장 §5: 학습 목표가 embedding 공간의 거리를 만든다.

token 24개를 group 4개(id // 6)로 나누고, 다음 token의 group이 앞 token의 group + 1(mod 4)로
정해지는 합성 열을 만든다. embedding(24, 8) → linear(8, 24)를 cross-entropy로 학습하기 전후의
group 안·밖 평균 cosine similarity를 seed 0~4로 잰다.

    book/code/.venv/bin/python book/code/part05/05-04-embeddings-tokens/group_embedding.py [--json 파일]
"""
import argparse
import json
import math
import statistics

import torch
from torch import nn

V, G, D, N, STEPS, LR = 24, 4, 8, 20000, 300, 0.05
GROUP = torch.arange(V) // (V // G)
SAME = GROUP[:, None] == GROUP[None]
OFF = ~torch.eye(V, dtype=torch.bool)


def make_seq(seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(N + 1)
    return t % G * (V // G) + torch.randint(0, V // G, (N + 1,), generator=g)


def cos_matrix(X):
    Xn = nn.functional.normalize(X, dim=1)
    return Xn @ Xn.T


def in_out(C):
    return C[SAME & OFF].mean().item(), C[~SAME].mean().item()


def empirical_entropy(cur, nxt):
    """이 데이터에서 앞 token 하나로 다음 token을 맞히는 모델이 닿을 수 있는 가장 작은 평균 loss."""
    counts = torch.zeros(V, V)
    counts.index_put_((cur, nxt), torch.ones(len(cur)), accumulate=True)
    p = counts / counts.sum(dim=1, keepdim=True)
    mask = counts > 0
    return -(counts[mask] * p[mask].log()).sum().item() / len(cur)


def run(seed):
    seq = make_seq(seed)
    cur, nxt = seq[:-1], seq[1:]
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Embedding(V, D), nn.Linear(D, V))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rec = {"seed": seed, "min_loss": empirical_entropy(cur, nxt)}
    for step in range(STEPS + 1):
        loss = nn.functional.cross_entropy(model(cur), nxt)
        E = model[0].weight.detach().clone()
        if step == 0:
            rec["loss_before"] = loss.item()
            rec["cos_before"] = in_out(cos_matrix(E))
            C0 = cos_matrix(E)
        if step == STEPS:
            rec["loss_after"] = loss.item()
            rec["cos_after"] = in_out(cos_matrix(E))
            C1 = cos_matrix(E)
            break
        opt.zero_grad()
        loss.backward()
        if step == 0:
            rec["grad_cos"] = in_out(cos_matrix(model[0].weight.grad))
        opt.step()
    return rec, C0, C1


def summary(vals):
    return f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals):.3f} ({min(vals):.3f}~{max(vals):.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="seed 0의 전·후 cosine matrix와 요약을 쓸 파일")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}")
    print(f"log V = log {V} = {math.log(V):.4f}, log 6 = {math.log(V // G):.4f}")
    recs, mats = [], None
    for seed in range(5):
        rec, C0, C1 = run(seed)
        recs.append(rec)
        if seed == 0:
            mats = (C0, C1)
        print(f"seed {seed}: loss {rec['loss_before']:.4f} -> {rec['loss_after']:.4f} (데이터 최소 {rec['min_loss']:.4f}), "
              f"cosine 안/밖 전 {rec['cos_before'][0]:.3f}/{rec['cos_before'][1]:.3f}, "
              f"후 {rec['cos_after'][0]:.3f}/{rec['cos_after'][1]:.3f}, "
              f"step 0 gradient cosine 안/밖 {rec['grad_cos'][0]:.3f}/{rec['grad_cos'][1]:.3f}")
    for key, name in [("cos_before", "전"), ("cos_after", "후"), ("grad_cos", "step 0 gradient")]:
        print(f"{name} group 안 {summary([r[key][0] for r in recs])}")
        print(f"{name} group 밖 {summary([r[key][1] for r in recs])}")
    print(f"끝 loss {summary([r['loss_after'] for r in recs])}")
    print(f"데이터 최소 loss {summary([r['min_loss'] for r in recs])}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"before": mats[0].tolist(), "after": mats[1].tolist(), "runs": recs}, f)


if __name__ == "__main__":
    main()
