"""4.4장 §6: positive가 2%인 binary classification에서 가중치 없음·pos_weight·oversampling을 비교한다.

데이터: y ~ Bernoulli(0.02), x ~ N(μ_y, I), x는 10차원, positive의 평균은 앞 3차원만 1.5. train 20,000, test 50,000.
모델: 10-32-1 MLP(ReLU), logit 하나. 학습: SGD(learning rate 0.1, momentum 0), batch 128, 20 epoch.
지표: threshold 0.5(logit > 0)의 precision·recall, average precision(AP), 평균 예측 확률.
"""
import statistics

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

M, M_TEST, D, RATE, SHIFT = 20_000, 50_000, 10, 0.02, 1.5
B, EPOCHS, LR = 128, 20, 0.1


def make_data(seed):
    g = torch.Generator().manual_seed(seed)
    mu = torch.zeros(D)
    mu[:3] = SHIFT
    out = []
    for m in (M, M_TEST):
        y = torch.bernoulli(torch.full((m,), RATE), generator=g)
        x = torch.randn(m, D, generator=g) + y[:, None] * mu
        out += [x, y]
    return out


def mlp():
    return nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 1))


def train(x, y, init, seed, pos_weight=None, oversample=False):
    model = mlp()
    model.load_state_dict(init)
    data = TensorDataset(x, y)
    if oversample:
        counts = torch.bincount(y.long(), minlength=2).float()
        weights = (1.0 / counts)[y.long()]                          # 예제마다 1 / (그 class의 수)
        sampler = WeightedRandomSampler(weights, num_samples=len(y), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
        loader = DataLoader(data, batch_size=B, sampler=sampler, num_workers=0)
    else:
        loader = DataLoader(data, batch_size=B, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(seed))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for xb, yb in loader:
            loss = loss_fn(model(xb).squeeze(1), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def average_precision(score, y):
    """3.8 §3.2의 Σ(R_n − R_{n−1})P_n. 점수 내림차순, 같은 점수는 한 번에 넘어간다."""
    order = torch.argsort(score, descending=True)
    s, t = score[order], y[order]
    tp = torch.cumsum(t, 0)
    last = torch.ones(len(s), dtype=torch.bool)
    last[:-1] = s[1:] != s[:-1]                                     # 같은 점수 묶음의 마지막 자리
    tp, k = tp[last], torch.arange(1, len(s) + 1, dtype=torch.float64)[last]
    recall, precision = tp / t.sum(), tp / k
    prev = torch.cat([torch.zeros(1, dtype=torch.float64), recall[:-1]])
    return ((recall - prev) * precision).sum().item()


def at_threshold(prob, y, thr):
    pred = prob > thr
    n_pred = int(pred.sum())
    tp = float((pred & (y == 1)).sum())
    precision = tp / n_pred if n_pred > 0 else None                 # positive 예측이 없으면 정해지지 않음
    return precision, tp / float(y.sum()), n_pred


def fmt(v):
    return "정해지지 않음" if v is None else f"{v:.3f}"


def main():
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    names = ["가중치 없음", "pos_weight", "oversampling"]
    rows = {n: [] for n in names}
    extra = []
    for seed in range(5):
        x, y, x_te, y_te = make_data(seed)
        n_pos, n_neg = int(y.sum()), int((1 - y).sum())
        w = n_neg / n_pos
        torch.manual_seed(seed)
        init = {k: v.clone() for k, v in mlp().state_dict().items()}
        models = [train(x, y, init, seed),
                  train(x, y, init, seed, pos_weight=torch.tensor(w)),
                  train(x, y, init, seed, oversample=True)]
        print(f"seed {seed}: train positive {n_pos}, negative {n_neg}, pos_weight {w:.2f}, "
              f"test positive {int(y_te.sum())}, 실제 positive 비율 {y_te.mean().item():.4f}")
        y64 = y_te.double()
        for name, model in zip(names, models):
            with torch.no_grad():
                prob = torch.sigmoid(model(x_te).squeeze(1)).double()
            p, r, n_pred = at_threshold(prob, y64, 0.5)
            ap = average_precision(prob, y64)
            rows[name].append((p, r, ap, n_pred, prob.mean().item()))
            print(f"  {name:12s} precision {fmt(p)} recall {r:.3f} AP {ap:.3f} "
                  f"positive 예측 {n_pred} 평균 예측 확률 {prob.mean().item():.4f}")
            if name == "가중치 없음":
                thr = 1 / (1 + w)
                p2, r2, n2 = at_threshold(prob, y64, thr)
                extra.append((seed, thr, p2, r2, n2))
                print(f"  {'':12s} threshold {thr:.4f}로 자르면 precision {fmt(p2)} recall {r2:.3f} positive 예측 {n2}")
    print("요약(seed 0~4)")
    ap0 = [row[2] for row in rows["가중치 없음"]]
    sd0 = statistics.stdev(ap0)
    for name in names:
        p = [row[0] for row in rows[name]]
        r = [row[1] for row in rows[name]]
        ap = [row[2] for row in rows[name]]
        undefined = sum(v is None for v in p)
        pd = [v for v in p if v is not None]
        ps = f"{statistics.mean(pd):.3f}(정해진 {len(pd)}개 seed)" if pd else "모두 정해지지 않음"
        print(f"{name:12s} precision 평균 {ps}, 정해지지 않음 {undefined}개 seed, recall {statistics.mean(r):.3f} "
              f"± {statistics.stdev(r):.3f}, AP {statistics.mean(ap):.3f} ± {statistics.stdev(ap):.3f}")
    for name in names[1:]:
        r_up = all(a[1] > b[1] for a, b in zip(rows[name], rows["가중치 없음"]))
        p_cmp = ["판정 불가" if b[0] is None else ("낮다" if a[0] is not None and a[0] < b[0] else "낮지 않다")
                 for a, b in zip(rows[name], rows["가중치 없음"])]
        diffs = [a[2] - b[2] for a, b in zip(rows[name], rows["가중치 없음"])]
        mad = statistics.mean(abs(d) for d in diffs)
        print(f"H1 {name}: recall이 다섯 seed 모두 높다 {r_up}, seed마다 precision {p_cmp}")
        print(f"H2 {name}: AP 차이 {[round(d, 3) for d in diffs]}, 평균 절댓값 {mad:.4f}, "
              f"가중치 없음 AP의 standard deviation {sd0:.4f}, "
              f"{'크게 바뀌지 않는다' if mad < sd0 else '차이와 방향을 그대로 쓴다'}")


if __name__ == "__main__":
    main()
