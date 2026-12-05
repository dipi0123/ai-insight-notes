"""4.8장: 학습 한 step이 쓰는 메모리 항목을 CPU에서 바이트로 센다.

모델은 hidden block 8개(각 Linear(512, 512) + ReLU)와 output Linear(512, 10)인 MLP다.
항목: weight, gradient, Adam 상태(moment와 step), forward가 backward를 위해 저장한 tensor.
저장한 tensor는 saved_tensors_hooks로 모아 storage 기준으로 중복을 없애고 parameter를 뺀다.
autocast가 만든 weight의 낮은 정밀도 사본은 activation과 따로 센다.
CPU에서 센 합은 step 중 최고점의 하한이다(임시 값, allocator 몫, backward 중 재계산 값이 빠진다).
"""
import argparse
import json
import statistics
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

WIDTH, DEPTH, K = 512, 8, 10


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.ModuleList(nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU()) for _ in range(DEPTH))
        self.out = nn.Linear(WIDTH, K)

    def forward(self, X, seg=0):
        """seg: checkpoint 구간 하나의 hidden block 수. 0이면 checkpoint를 쓰지 않는다."""
        h = X
        size = seg or 1
        for i in range(0, DEPTH, size):
            part = nn.Sequential(*self.hidden[i:i + size])
            h = checkpoint(part, h, use_reentrant=False) if seg else part(h)
        return self.out(h)


def make(B):
    torch.manual_seed(0)
    model = MLP()
    torch.manual_seed(1)
    X, y = torch.randn(B, WIDTH), torch.randint(0, K, (B,))
    return model, X, y


def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)


def from_param(t, params):
    """grad_fn을 한 갈래로 따라가 parameter의 AccumulateGrad에 닿으면 그 parameter의 사본이다."""
    fn = t.grad_fn
    while fn is not None:
        if type(fn).__name__ == "AccumulateGrad":
            return any(fn.variable is p for p in params)
        nxt = [f for f, _ in fn.next_functions if f is not None]
        if len(nxt) != 1:
            return False
        fn = nxt[0]
    return False


def measure(B=256, autocast=False, seg=0):
    model, X, y = make(B)
    params = list(model.parameters())
    pptr = {p.untyped_storage().data_ptr() for p in params}
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            loss = F.cross_entropy(model(X, seg), y)
    act, copy = {}, {}
    for t in saved:
        st = t.untyped_storage()
        if st.data_ptr() in pptr:
            continue
        (copy if from_param(t, params) else act)[st.data_ptr()] = st.nbytes()
    loss.backward()
    grads = [p.grad.clone() for p in params]
    opt = torch.optim.Adam(params, lr=1e-3)
    opt.step()
    moments = [s[k] for s in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]
    steps = [s["step"] for s in opt.state.values()]
    return {"params": sum(p.numel() for p in params), "weight": nbytes(params), "grad": nbytes(grads),
            "moment": nbytes(moments), "step": nbytes(steps), "act": sum(act.values()), "copy": sum(copy.values()),
            "grads": grads, "loss_dtype": str(loss.dtype)}


def time_fb(seg, B=256, warmup=5, reps=30):
    model, X, y = make(B)
    times = []
    for i in range(warmup + reps):
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        F.cross_entropy(model(X, seg), y).backward()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true", help="checkpointing의 forward+backward 시간도 잰다")
    ap.add_argument("--json", help="그림용 값을 쓸 파일")
    args = ap.parse_args()
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}")

    conds = [("fp32", False, 0), ("bf16 autocast", True, 0), ("checkpoint s=2", False, 2),
             ("checkpoint s=4", False, 4), ("bf16 autocast + checkpoint s=2", True, 2)]
    res = {name: measure(256, ac, seg) for name, ac, seg in conds}
    base = res["fp32"]["grads"]
    print(f"\n[B = 256] parameter {res['fp32']['params']:,}개. 바이트")
    print("조건 | weight | gradient | Adam moment | Adam step | 저장 activation | 저장 weight 사본 | gradient 최대 차이(fp32 대비)")
    for name, r in res.items():
        diff = max((a - b).abs().max().item() for a, b in zip(r["grads"], base))
        print(f"{name} | {r['weight']:,} | {r['grad']:,} | {r['moment']:,} | {r['step']:,} | {r['act']:,} | {r['copy']:,} | {diff:.3g}")
    print(f"loss dtype: fp32 {res['fp32']['loss_dtype']}, bf16 autocast {res['bf16 autocast']['loss_dtype']}")

    print("\n[fp32, batch 크기] B | 저장 activation 바이트 | 바이트 / B")
    for B in (16, 64, 256, 1024):
        a = measure(B)["act"]
        print(f"{B} | {a:,} | {a / B:,.1f}")

    print("\n[fp32, B = 256, checkpoint 구간 크기] s | 저장 activation 바이트")
    for s in (0, 1, 2, 4, 8):
        print(f"{s} | {measure(256, False, s)['act']:,}")

    if args.time:
        print("\n[fp32, B = 256, forward+loss+backward 한 번] s | 중앙값 ms | s=0 대비")
        t0 = time_fb(0)
        print(f"0 | {t0:.2f} | 1.00")
        for s in (2, 4, 8):
            t = time_fb(s)
            print(f"{s} | {t:.2f} | {t / t0:.2f}")

    if args.json:
        keep = ("weight", "grad", "moment", "step", "act", "copy")
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({name: {k: r[k] for k in keep} for name, r in res.items()}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
