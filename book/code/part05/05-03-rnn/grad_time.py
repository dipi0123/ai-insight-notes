"""5.3장 §4: 학습 전 모델에서 마지막 출력의 loss를 시간 t의 입력 embedding으로 미분한 norm을 잰다.

모델 셋(RNN, LSTM 기본 초기화, LSTM forget gate bias 1) x seed 0~4. 길이 T = 50, batch 64.
--json 파일을 주면 그림에 쓰는 값(모델마다 t별 log10 norm의 seed 평균)을 그 파일에 쓴다.
"""
import json
import statistics
import sys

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


T, B, SEEDS = 50, 64, range(5)
SHOW = (0, 10, 25, 40, 49)
MODELS = (("rnn", "RNN"), ("lstm", "LSTM(기본)"), ("lstm-f1", "LSTM(forget 1)"))


def grad_by_time(name, seed):
    model = make_model(name, seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (B, T), generator=g)
    e = model.emb(x).detach().requires_grad_()         # 입력 embedding을 leaf로 둔다
    loss = nn.functional.cross_entropy(model.forward_from_embedding(e), x[:, 0])
    loss.backward()
    norms = e.grad.norm(dim=(0, 2))                     # 시간 t마다 (B, D) 전체의 L2 norm
    lam = None
    if name == "rnn":
        lam = torch.linalg.matrix_norm(model.rnn.weight_hh_l0, ord=2).item()
    return norms.tolist(), lam


def main():
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, T = {T}, B = {B}")
    out = {}
    for name, label in MODELS:
        per_seed = []
        for seed in SEEDS:
            norms, lam = grad_by_time(name, seed)
            per_seed.append(norms)
            vals = "  ".join(f"t={t}: {norms[t]:.2e}" for t in SHOW)
            extra = f"  λ1(W_hh) {lam:.3f}" if lam is not None else ""
            print(f"{label:15s} seed {seed}  {vals}{extra}")
        logs = [[torch.tensor(v).log10().item() for v in norms] for norms in per_seed]
        mean_log = [statistics.fmean(col) for col in zip(*logs)]
        out[name] = mean_log
        summary = "  ".join(f"t={t}: 1e{mean_log[t]:.1f}" for t in SHOW)
        print(f"{label:15s} 기하 평균  {summary}")
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
