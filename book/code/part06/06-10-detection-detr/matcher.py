"""6.10장 §2: 일대일 matching(할당 문제)을 모든 할당을 세어 푼다.

비용 행렬 C (M, N_q)에서 정답 M개마다 서로 다른 query 하나를 골라 비용 합이 가장 작은 할당을 찾는다.
가짓수는 N_q! / (N_q − M)!이고, N_q = 10, M ≤ 6이면 많아야 151,200가지다. (N_q, M)마다 모든 할당의 표를
한 번 만들어 두고, gather 한 번으로 모든 할당의 비용 합을 센 뒤 argmin을 고른다. Hungarian 알고리즘은 쓰지 않는다.

  python matcher.py    # 손 계산 예, 가짓수, itertools 전수 탐색과의 대조(무작위 200개), 시간
"""
import itertools
import math
import time

import torch

_TABLES = {}


def table(n_q, m):
    """(n_q, m)의 모든 할당 (가짓수, m) int64. 행 k의 j번째 값이 정답 j에 준 query 번호다. 사전식 순서."""
    key = (n_q, m)
    if key not in _TABLES:
        perms = list(itertools.permutations(range(n_q), m))
        _TABLES[key] = torch.tensor(perms, dtype=torch.int64).reshape(len(perms), m)
    return _TABLES[key]


def match(cost):
    """cost (M, N_q) → 정답 j에 배정한 query 번호 (M,) int64. 같은 최소값이면 표의 앞 행(사전식으로 앞선 할당)."""
    m, n_q = cost.shape
    if m == 0:
        return torch.zeros(0, dtype=torch.int64)
    if m > n_q:
        raise ValueError(f"정답 {m}개가 query {n_q}개보다 많다")
    perms = table(n_q, m)                                       # (P, M)
    total = cost[torch.arange(m), perms].sum(-1)                # (P,): 할당마다 비용 합
    return perms[int(total.argmin())]


def match_batch(costs):
    """같은 M의 비용 행렬 묶음 (b, M, N_q) → (b, M). 표 하나로 묶음 전체를 한 번에 센다."""
    b, m, n_q = costs.shape
    if m == 0:
        return torch.zeros(b, 0, dtype=torch.int64)
    perms = table(n_q, m)
    total = costs[:, torch.arange(m), perms].sum(-1)            # (b, P)
    return perms[total.argmin(-1)]


def brute_force(cost):
    """정의 그대로: itertools로 모든 할당을 돌며 float64 Python 합이 가장 작은 것(처음 만난 것). 대조용."""
    m, n_q = cost.shape
    c = cost.double().tolist()
    best, best_p = math.inf, ()
    for p in itertools.permutations(range(n_q), m):
        s = sum(c[j][p[j]] for j in range(m))
        if s < best:
            best, best_p = s, p
    return torch.tensor(best_p, dtype=torch.int64), best


def main():
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    cost = torch.tensor([[0.2, 0.9, 0.5, 0.8],                # 정답 2개 × query 4개
                         [0.1, 0.7, 0.9, 0.6]])
    q = match(cost)
    print("손 계산 예: 배정", q.tolist(), "비용 합", round(cost[torch.arange(2), q].sum().item(), 4))
    for m in range(7):
        print(f"N_q = 10, M = {m}: 할당 {math.perm(10, m):,}가지 · 표 {tuple(table(10, m).shape)}")
    print("N_q = 100, M = 3:", f"{math.perm(100, 3):,}가지")
    g = torch.Generator().manual_seed(5)
    same_cost = same_assign = 0
    worst = 0.0
    sizes = []
    for k in range(200):
        if k < 180:
            m = int(torch.randint(0, 6, (1,), generator=g))
            n_q = int(torch.randint(max(m, 1), 9, (1,), generator=g))
        else:
            m, n_q = 6, 10
        c = torch.rand(m, n_q, generator=g)
        q = match(c)
        q_bf, best = brute_force(c)
        mine = c.double()[torch.arange(m), q].sum().item() if m else 0.0
        best = best if m else 0.0
        worst = max(worst, abs(mine - best))
        same_cost += abs(mine - best) <= 1e-5
        same_assign += bool(torch.equal(q, q_bf))
        sizes.append((m, n_q))
    print(f"C1: 무작위 비용 행렬 200개(M 0~5·N_q max(M, 1)~8 180개, M 6·N_q 10 20개) — 최소 비용 같음 {same_cost}/200, 할당 같음 {same_assign}/200, "
          f"비용 차이 최대 {worst:.2e}")
    costs = torch.rand(32, 6, 10, generator=g)
    t = time.perf_counter()
    for _ in range(10):
        match_batch(costs)
    dt = (time.perf_counter() - t) / 10
    print(f"시간: (32, 6, 10) 묶음 한 번 {1000 * dt:.1f} ms")


if __name__ == "__main__":
    main()
