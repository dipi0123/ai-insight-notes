"""4.9장 §3: 같은 모델을 dev 200개와 2000개로 잴 때 epoch마다의 accuracy가 얼마나 흔들리나.

shapes.py의 설정 A(m 16000, 20-64-64-5, Adam 0.001, 30 epoch)를 seed 0~4로 학습하며, epoch마다
dev 200개·dev 2000개·참 accuracy를 어림하는 reference 50,000개의 accuracy를 잰다.
--json 파일을 주면 seed 0의 epoch별 기록을 그 파일에 쓴다(장의 그림용).
"""
import argparse
import json
import statistics as st

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

F = nn.functional
D, K = 20, 5
g = torch.Generator().manual_seed(1234)                 # shapes.py와 같은 teacher와 train set
W1 = torch.randn(16, D, generator=g) / D ** 0.5
W2 = torch.randn(K, 16, generator=g) * 0.75
_ = torch.randn(5000, D, generator=g)                   # shapes.py의 dev 5000개(여기서는 쓰지 않는다)
X = torch.randn(16000, D, generator=g)
teach = lambda A: (torch.relu(A @ W1.T) @ W2.T).argmax(1)
y = teach(X)
Xr = torch.randn(50000, D, generator=torch.Generator().manual_seed(777))
yr = teach(Xr)


def run(seed):
    gs = torch.Generator().manual_seed(500 + seed)
    X2 = torch.randn(2000, D, generator=gs)
    X200 = torch.randn(200, D, generator=gs)
    sets = {"dev200": (X200, teach(X200)), "dev2000": (X2, teach(X2)), "ref": (Xr, yr)}
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, K))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(X, y), batch_size=50, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    rec = {k: [] for k in sets}
    for epoch in range(1, 31):
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            for k, (A, t) in sets.items():
                rec[k].append((model(A).argmax(1) == t).float().mean().item())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    rows = {k: [] for k in ("sd_d200", "sd_d2000", "sd_dref", "rms200", "rms2000", "se200", "se2000", "end_ref", "maxd200")}
    first = None
    for s in range(5):
        rec = run(s)
        first = first or rec
        late = {k: v[10:] for k, v in rec.items()}          # epoch 11~30
        diff = {k: [b - a for a, b in zip(v, v[1:])] for k, v in late.items()}
        p = st.mean(late["ref"])
        rms = lambda k: (st.mean([(a - b) ** 2 for a, b in zip(late[k], late["ref"])])) ** 0.5
        r = dict(sd_d200=st.stdev(diff["dev200"]), sd_d2000=st.stdev(diff["dev2000"]), sd_dref=st.stdev(diff["ref"]),
                 rms200=rms("dev200"), rms2000=rms("dev2000"), se200=(p * (1 - p) / 200) ** 0.5,
                 se2000=(p * (1 - p) / 2000) ** 0.5, end_ref=rec["ref"][-1], maxd200=max(abs(d) for d in diff["dev200"]))
        for k, v in r.items():
            rows[k].append(v)
        print(f"seed {s}: ref 평균(epoch 11~30) {p:.4f}, epoch 30 ref {rec['ref'][-1]:.4f} dev2000 {rec['dev2000'][-1]:.4f} dev200 {rec['dev200'][-1]:.4f}")
        print(f"  epoch 사이 변화의 sd: dev200 {r['sd_d200']:.4f}, dev2000 {r['sd_d2000']:.4f}, ref {r['sd_dref']:.4f}"
              f" | dev200 변화 최대 {r['maxd200']:.4f}")
        print(f"  ref와의 RMS 차이: dev200 {r['rms200']:.4f}, dev2000 {r['rms2000']:.4f} | SE: 200개 {r['se200']:.4f}, 2000개 {r['se2000']:.4f}")
    print("\nseed 0~4 평균 ± sd")
    for k, name in [("sd_d200", "epoch 사이 변화 sd, dev200"), ("sd_d2000", "epoch 사이 변화 sd, dev2000"),
                    ("sd_dref", "epoch 사이 변화 sd, ref"), ("rms200", "ref와의 RMS 차이, dev200"),
                    ("rms2000", "ref와의 RMS 차이, dev2000"), ("se200", "SE 200개"), ("se2000", "SE 2000개"),
                    ("end_ref", "epoch 30 ref accuracy")]:
        print(f"  {name}: {st.mean(rows[k]):.4f} ± {st.stdev(rows[k]):.4f}")
    if args.json:
        p0 = [(a * (1 - a) / 200) ** 0.5 for a in first["ref"]]
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({**first, "se200": p0}, f)


if __name__ == "__main__":
    main()
