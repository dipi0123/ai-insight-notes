"""5.9장 §3.2: stochastic block model 그래프에서 2층 GCN과 2층 MLP의 test accuracy를 seed 0~4에서 비교한다."""
import argparse
import json
import statistics
from collections import deque

import torch
import torch.nn.functional as F
from torch import nn

N_NODE, N_FEAT, P_IN, P_OUT, MEAN_SD = 200, 16, 0.05, 0.005, 0.3


def make_graph(seed):
    """node 200개(class마다 100개), 같은 class 0.05·다른 class 0.005로 잇는 SBM과 feature, 학습·test 나누기."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(N_NODE) // (N_NODE // 2)                      # node 0~99는 class 0, 100~199는 class 1
    p = torch.where(y[:, None] == y[None, :], P_IN, P_OUT)          # (n, n) 연결 확률
    upper = torch.triu(torch.rand(N_NODE, N_NODE, generator=g) < p, diagonal=1)
    A = (upper | upper.T).float()                                   # undirected, self-loop 없음
    mu = MEAN_SD * torch.randn(2, N_FEAT, generator=g)              # class 평균
    X = mu[y] + torch.randn(N_NODE, N_FEAT, generator=g)            # + standard normal noise
    half = N_NODE // 2
    train = torch.cat([c * half + torch.randperm(half, generator=g)[:20] for c in range(2)])
    test = torch.ones(N_NODE, dtype=torch.bool)
    test[train] = False
    return A, X, y, train, test


def components(A):
    """연결 성분을 BFS로 찾아 node 목록의 목록으로 돌려준다."""
    nbr = [torch.nonzero(row).flatten().tolist() for row in A]
    seen, comps = [False] * len(nbr), []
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
        comps.append(comp)
    return comps


def normalize(A):
    """Â = D̃^{-1/2}(A + I)D̃^{-1/2}."""
    A_tilde = A + torch.eye(len(A))
    d = A_tilde.sum(dim=1)
    return A_tilde / torch.sqrt(d[:, None] * d[None, :])


class TwoLayer(nn.Module):
    """A_hat을 주면 GCN, None이면 같은 모양의 MLP."""

    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.Linear(N_FEAT, 16, bias=False), nn.Linear(16, 2, bias=False)

    def forward(self, X, A_hat=None):
        mix = (lambda H: A_hat @ H) if A_hat is not None else (lambda H: H)
        return mix(self.l2(F.relu(mix(self.l1(X)))))               # Â ReLU(Â X W0ᵀ) W1ᵀ


def train_eval(X, y, train, test, A_hat, seed):
    torch.manual_seed(1000 + seed)                                  # GCN과 MLP가 같은 초기 weight
    model = TwoLayer()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(200):
        loss = F.cross_entropy(model(X, A_hat)[train], y[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = model(X, A_hat).argmax(dim=1)
    return (pred[train] == y[train]).float().mean().item(), (pred[test] == y[test]).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}")
    rows = []
    for seed in range(5):
        A, X, y, train, test = make_graph(seed)
        comps = components(A)
        deg = A.sum(dim=1)
        same = (y[:, None] == y[None, :])
        r = {"seed": seed, "edges": int(A.sum().item() / 2), "edges_same": int((A * same).sum().item() / 2),
             "isolated": int((deg == 0).sum().item()), "components": len(comps), "lcc": max(len(c) for c in comps)}
        r["gcn_train"], r["gcn_test"] = train_eval(X, y, train, test, normalize(A), seed)
        r["mlp_train"], r["mlp_test"] = train_eval(X, y, train, test, None, seed)
        rows.append(r)
        print(f"seed {seed}: edge {r['edges']}(같은 class {r['edges_same']}), 고립 node {r['isolated']}, "
              f"연결 성분 {r['components']}, 가장 큰 성분 {r['lcc']} | "
              f"GCN train {r['gcn_train']:.3f} test {r['gcn_test']:.4f} | MLP train {r['mlp_train']:.3f} test {r['mlp_test']:.4f}")
    for key in ("gcn_test", "mlp_test"):
        v = [r[key] for r in rows]
        print(f"{key}: 평균 {statistics.mean(v):.4f}, standard deviation {statistics.stdev(v):.4f}, 범위 {min(v):.4f}~{max(v):.4f}")
    wins = sum(r["gcn_test"] > r["mlp_test"] for r in rows)
    print(f"H1(GCN test accuracy > MLP): {wins}/5 seed에서 성립")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
