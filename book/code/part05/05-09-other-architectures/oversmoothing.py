"""5.9장 §3.3: layer를 1~32개 쌓을 때 가장 큰 연결 성분 안 node 표현 사이의 평균 cosine similarity를 잰다.
(가) 학습 전 GCN, (나) 같은 weight로 Â만 뺀 MLP, (다) weight와 ReLU 없이 Â만 거듭 곱한 Â^ℓ X."""
import argparse
import json
from collections import deque

import torch
from torch import nn

N_NODE, N_FEAT, P_IN, P_OUT, MEAN_SD, DEPTH = 200, 16, 0.05, 0.005, 0.3, 32
SHOW = (1, 2, 4, 8, 16, 32)


def make_graph(seed):
    """gcn_vs_mlp.py와 같은 SBM 그래프와 feature(같은 seed면 같은 그래프)."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(N_NODE) // (N_NODE // 2)
    p = torch.where(y[:, None] == y[None, :], P_IN, P_OUT)
    upper = torch.triu(torch.rand(N_NODE, N_NODE, generator=g) < p, diagonal=1)
    A = (upper | upper.T).float()
    mu = MEAN_SD * torch.randn(2, N_FEAT, generator=g)
    X = mu[y] + torch.randn(N_NODE, N_FEAT, generator=g)
    return A, X, y


def largest_component(A):
    nbr = [torch.nonzero(row).flatten().tolist() for row in A]
    seen, best = [False] * len(nbr), []
    for s in range(len(nbr)):
        if seen[s]:
            continue
        seen[s], comp, queue = True, [], deque([s])
        while queue:
            u = queue.popleft()
            comp.append(u)
            for v in nbr[u]:
                if not seen[v]:
                    seen[v] = True
                    queue.append(v)
        best = comp if len(comp) > len(best) else best
    return torch.tensor(sorted(best))


def normalize(A):
    A_tilde = A + torch.eye(len(A))
    d = A_tilde.sum(dim=1)
    return A_tilde / torch.sqrt(d[:, None] * d[None, :])


def mean_cos(Z, y):
    """행마다 자기 norm으로 나눈 뒤 서로 다른 쌍의 cosine 평균(전체, 같은 class, 다른 class)과 norm이 0인 행 수."""
    Z = Z.double()
    norm = Z.norm(dim=1)
    keep = norm > 0
    U, yk = Z[keep] / norm[keep, None], y[keep]
    S = U @ U.T
    off = ~torch.eye(len(U), dtype=torch.bool)
    same = (yk[:, None] == yk[None, :])
    return S[off].mean().item(), S[off & same].mean().item(), S[~same].mean().item(), int((~keep).sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}")
    out = []
    for seed in range(5):
        A, X, y = make_graph(seed)
        A_hat, lcc = normalize(A), largest_component(A)
        torch.manual_seed(2000 + seed)
        layers = [nn.Linear(N_FEAT, N_FEAT, bias=False) for _ in range(DEPTH)]
        curves = {"gcn": [], "mlp": [], "ahat": []}
        zeros = {"gcn": 0, "mlp": 0, "ahat": 0}
        with torch.no_grad():
            H_g, H_m, P = X, X, X
            for layer in layers:
                Z_g = A_hat @ layer(H_g)                            # (가) Â H Wᵀ
                Z_m = layer(H_m)                                    # (나) H Wᵀ
                P = A_hat @ P                                       # (다) Â^ℓ X
                for key, Z in (("gcn", Z_g), ("mlp", Z_m), ("ahat", P)):
                    c, c_same, c_diff, nz = mean_cos(Z[lcc], y[lcc])
                    curves[key].append({"all": c, "same": c_same, "diff": c_diff, "zero_rows": nz,
                                        "max_abs": Z[lcc].abs().max().item()})
                    zeros[key] = max(zeros[key], nz)
                H_g, H_m = torch.relu(Z_g), torch.relu(Z_m)
        out.append({"seed": seed, "lcc": len(lcc), "curves": curves})
        print(f"seed {seed}: 가장 큰 연결 성분 node {len(lcc)}개, norm이 0인 행의 최대 수 "
              + ", ".join(f"{k} {v}" for k, v in zeros.items()))
        for key, name in (("gcn", "(가) 학습 전 GCN"), ("mlp", "(나) 대조 MLP"), ("ahat", "(다) Â^ℓ X")):
            cv = curves[key]
            print(f"  {name}: " + ", ".join(f"ℓ={l} {cv[l - 1]['all']:.4f}" for l in SHOW)
                  + f" | ℓ=32 같은 class {cv[31]['same']:.4f}, 다른 class {cv[31]['diff']:.4f}, 최대 |값| {cv[31]['max_abs']:.2e}")
    for key, name in (("gcn", "(가)"), ("mlp", "(나)"), ("ahat", "(다)")):
        for l in SHOW:
            v = [o["curves"][key][l - 1]["all"] for o in out]
            print(f"{name} ℓ={l}: 평균 {sum(v) / 5:.4f}, 범위 {min(v):.4f}~{max(v):.4f}")
    h2 = sum(o["curves"]["gcn"][31]["all"] >= 0.99 and o["curves"]["gcn"][31]["all"] > o["curves"]["gcn"][0]["all"] for o in out)
    h3 = sum(o["curves"]["ahat"][31]["all"] >= 0.99 for o in out)
    h4 = sum(o["curves"]["mlp"][31]["all"] < o["curves"]["gcn"][31]["all"] for o in out)
    print(f"H2((가) ℓ=32 ≥ 0.99이고 ℓ=1보다 크다): {h2}/5, H3((다) ℓ=32 ≥ 0.99): {h3}/5, H4((나) ℓ=32 < (가) ℓ=32): {h4}/5")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
