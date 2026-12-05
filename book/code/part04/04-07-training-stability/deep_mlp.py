"""4.7장 §3·§4: hidden layer 20개짜리 MLP에서 layer별 activation standard deviation과 weight gradient norm을 잰다.

activation function(sigmoid·tanh·ReLU)과 초기화(nn.Linear 기본값·Xavier·He·큰 값)를 바꿔 seed 0~4에서 학습 전 한 번의
forward와 backward를 잰다. --json 파일을 주면 그림에 쓰는 값(seed 평균)을 쓴다.
"""
import argparse
import json
import math
import statistics

import torch
import torch.nn.functional as F
from torch import nn

ACTS = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu}
INITS = ("default", "xavier", "he", "large")
DEPTH, WIDTH, BATCH = 20, 64, 256


def build(init):
    """hidden layer 20개(Linear(64, 64)) + output Linear(64, 1). init에 따라 weight와 bias를 다시 채운다."""
    layers = [nn.Linear(WIDTH, WIDTH) for _ in range(DEPTH)] + [nn.Linear(WIDTH, 1)]
    with torch.no_grad():
        for lin in layers:
            if init == "default":
                continue                                            # weight·bias 모두 U(±1/√fan_in)
            if init == "xavier":
                nn.init.xavier_normal_(lin.weight)                  # std √(2/(fan_in + fan_out))
            elif init == "he":
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")   # std √(2/fan_in)
            elif init == "large":
                lin.weight.normal_(0.0, 2.0 / math.sqrt(lin.in_features))
            lin.bias.zero_()
    return layers


def measure(seed, act, init):
    torch.manual_seed(seed)
    X, y = torch.randn(BATCH, WIDTH), torch.randn(BATCH, 1)
    layers = build(init)
    h, stds = X, []
    for lin in layers[:-1]:
        h = ACTS[act](lin(h))
        stds.append(h.std().item())
    loss = F.mse_loss(layers[-1](h), y)
    loss.backward()
    norms = [lin.weight.grad.norm().item() for lin in layers]
    return stds, norms


def fmt(vals):
    m = statistics.mean(vals)
    return f"{m:.3g}±{statistics.stdev(vals):.2g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="그림에 쓰는 seed 평균 값을 이 파일에 쓴다")
    args = ap.parse_args()
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    out = {}
    for act in ACTS:
        for init in INITS:
            runs = [measure(s, act, init) for s in range(5)]
            stds = [[r[0][l] for r in runs] for l in range(DEPTH)]       # [layer][seed]
            norms = [[r[1][l] for r in runs] for l in range(DEPTH + 1)]
            ratio = [r[1][0] / r[1][DEPTH - 1] for r in runs]
            out[f"{act}/{init}"] = {"std": [statistics.mean(v) for v in stds],
                                    "gnorm": [statistics.mean(v) for v in norms]}
            pick = (1, 5, 10, 15, 20)
            print(f"{act:7s} {init:7s} act std " + " ".join(f"l{l}={fmt(stds[l - 1])}" for l in pick))
            print(f"{'':15s} grad norm " + " ".join(f"l{l}={fmt(norms[l - 1])}" for l in pick)
                  + f" out={fmt(norms[DEPTH])} | l1/l20={fmt(ratio)}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
