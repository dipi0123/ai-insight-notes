"""5.6장 §4.4: 학습 전 post-norm과 pre-norm의 layer별 gradient norm과 hidden state norm을 seed 0~4에서 잰다."""
import argparse
import json
import statistics

import torch
from torch import nn

L, D, H, D_FF, B, T, V = 12, 64, 4, 256, 32, 16, 10
SEEDS = range(5)


def measure(seed, norm_first):
    torch.manual_seed(seed)                                # post와 pre가 같은 weight를 갖는다
    blocks = nn.ModuleList(nn.TransformerEncoderLayer(D, H, D_FF, dropout=0.0, batch_first=True,
                                                      norm_first=norm_first) for _ in range(L))
    final_norm = nn.LayerNorm(D) if norm_first else nn.Identity()   # pre-norm만 마지막 LayerNorm
    head = nn.Linear(D, V)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, D, generator=g)
    y = torch.randint(0, V, (B, T), generator=g)
    hidden = [x.norm(dim=-1).mean().item()]                # 위치마다 L2 norm의 평균, x_0부터
    for blk in blocks:
        x = blk(x)
        hidden.append(x.norm(dim=-1).mean().item())
    loss = nn.functional.cross_entropy(head(final_norm(x)).reshape(-1, V), y.reshape(-1))
    loss.backward()
    return {"w1": [blk.linear1.weight.grad.norm().item() for blk in blocks],
            "w2": [blk.linear2.weight.grad.norm().item() for blk in blocks],
            "hidden": hidden, "loss": loss.item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="결과를 쓸 JSON 파일")
    args = ap.parse_args()
    print(f"L {L}, D {D}, h {H}, d_ff {D_FF}, B {B}, T {T}, V {V}, torch {torch.__version__}, thread {torch.get_num_threads()}")
    out = {"config": {"L": L, "D": D, "h": H, "d_ff": D_FF, "B": B, "T": T, "V": V}, "runs": {}}
    for name, nf in (("post", False), ("pre", True)):
        runs = [measure(s, nf) for s in SEEDS]
        out["runs"][name] = runs
        print(f"\n== {name}-norm")
        for s, r in zip(SEEDS, runs):
            w2 = r["w2"]
            print(f"seed {s} loss {r['loss']:.4f}  W2 " + " ".join(f"{v:.3g}" for v in w2)
                  + f"  | 12/1 {w2[-1] / w2[0]:.3g}  max/min {max(w2) / min(w2):.3g}")
        for key in ("w1", "w2"):
            mean = [statistics.mean(r[key][l] for r in runs) for l in range(L)]
            sd = [statistics.stdev(r[key][l] for r in runs) for l in range(L)]
            print(f"{key} 평균 ± sd: " + "  ".join(f"{m:.3g}±{v:.2g}" for m, v in zip(mean, sd)))
        hid = [statistics.mean(r["hidden"][l] for r in runs) for l in range(L + 1)]
        print("hidden norm 평균(x_0..x_12): " + " ".join(f"{v:.2f}" for v in hid))
    post, pre = out["runs"]["post"], out["runs"]["pre"]
    h1 = all(r["w2"][-1] > r["w2"][0] for r in post)
    h2 = all(max(r["w2"]) / min(r["w2"]) <= 2 for r in pre)
    h3 = all(a["w2"][-1] > b["w2"][-1] for a, b in zip(post, pre))
    h4 = (all(r["hidden"][-1] > r["hidden"][1] for r in pre)
          and all(abs(v / D ** 0.5 - 1) <= 0.01 for r in post for v in r["hidden"][1:]))
    print(f"\nH1 {h1}  H2 {h2}  H3 {h3}  H4 {h4}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
