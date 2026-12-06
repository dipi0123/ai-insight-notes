"""5.3장 §5: 첫 token 기억 과제. RNN과 LSTM(forget gate bias 1)을 길이 T ∈ {5, 15, 20}, seed 0~4로 비교한다.

학습 batch는 step마다 새로 뽑고(seed를 준 생성기), test는 seed 99로 뽑은 2,000개다.
Adam lr 0.003, batch 64, 5,000 step, gradient norm clipping 1.0.
--json 파일을 주면 그림에 쓰는 값(조건·seed마다 test accuracy)을 그 파일에 쓴다.
"""
import json
import statistics
import sys
import time

import torch
from torch import nn

V, D, D_H = 8, 16, 32                                   # vocabulary, embedding 크기, hidden 크기


class FirstTokenModel(nn.Module):
    """길이 T인 token 열을 읽고 마지막 출력으로 첫 token을 맞히는 many-to-one 모델."""

    def __init__(self, kind, forget_bias=None):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        cell = {"rnn": nn.RNN, "lstm": nn.LSTM}[kind]
        self.rnn = cell(D, D_H, batch_first=True)
        self.out = nn.Linear(D_H, V)
        if forget_bias is not None:                     # gate 순서 (i, f, g, o)의 f 구간
            with torch.no_grad():
                self.rnn.bias_ih_l0[D_H:2 * D_H] = forget_bias
                self.rnn.bias_hh_l0[D_H:2 * D_H] = 0.0

    def forward_from_embedding(self, e):                # e: (B, T, D) -> logit (B, V)
        output, _ = self.rnn(e)                         # output: (B, T, D_H)
        return self.out(output[:, -1])

    def forward(self, x):                               # x: token id (B, T)
        return self.forward_from_embedding(self.emb(x))


def make_model(name, seed):
    """name: 'rnn', 'lstm'(기본 초기화), 'lstm-f1'(forget gate bias 합 1)."""
    torch.manual_seed(seed)
    if name == "rnn":
        return FirstTokenModel("rnn")
    if name == "lstm":
        return FirstTokenModel("lstm")
    if name == "lstm-f1":
        return FirstTokenModel("lstm", forget_bias=1.0)
    raise ValueError(name)


STEPS, B, LR, CLIP = 5000, 64, 0.003, 1.0
LENGTHS, SEEDS = (5, 15, 20), range(5)
MODELS = (("rnn", "RNN"), ("lstm-f1", "LSTM"))


def run(name, T, seed):
    model = make_model(name, seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    first_below = None
    for step in range(1, STEPS + 1):
        x = torch.randint(0, V, (B, T), generator=g)
        loss = nn.functional.cross_entropy(model(x), x[:, 0])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        if first_below is None and loss.item() < 0.1:
            first_below = step
    x_test = torch.randint(0, V, (2000, T), generator=torch.Generator().manual_seed(99))
    model.eval()
    with torch.no_grad():
        logits = model(x_test)
        acc = (logits.argmax(1) == x_test[:, 0]).float().mean().item()
        test_loss = nn.functional.cross_entropy(logits, x_test[:, 0]).item()
    return acc, test_loss, first_below


def main():
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    out = {}
    start = time.perf_counter()
    for T in LENGTHS:
        for name, label in MODELS:
            accs = []
            for seed in SEEDS:
                t0 = time.perf_counter()
                acc, test_loss, first = run(name, T, seed)
                accs.append(acc)
                print(f"T={T:2d} {label:4s} seed {seed}: test acc {acc:.4f}  test loss {test_loss:.4f}  "
                      f"loss<0.1 첫 step {first}  ({time.perf_counter() - t0:.1f}s)")
            out[f"{name}/{T}"] = accs
            print(f"T={T:2d} {label:4s} 평균 {statistics.fmean(accs):.4f} ± {statistics.stdev(accs):.4f}")
    h1 = all(a > b for a, b in zip(out["lstm-f1/20"], out["rnn/20"]))
    print(f"H1(T=20에서 LSTM > RNN, seed 0~4 모두): {h1}")
    print(f"전체 {time.perf_counter() - start:.0f}s")
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
