"""5.3장 §2·§5: RNN·LSTM·GRU 한 layer를 tensor 연산으로 짜서 PyTorch 구현과 같은 weight에서 비교한다.

식은 PyTorch 2.11의 nn.RNN·nn.LSTM·nn.GRU 문서를 따른다. bias는 b_ih와 b_hh 두 벌이고,
weight는 gate 순서대로 행으로 이어 붙어 있다: LSTM (i, f, g, o), GRU (r, z, n).
"""
import torch
from torch import nn


def my_rnn(x, m):                                       # x: (B, T, D) -> output (B, T, H), h_n (B, H)
    h = x.new_zeros(x.shape[0], m.hidden_size)
    outs = []
    for t in range(x.shape[1]):
        h = torch.tanh(x[:, t] @ m.weight_ih_l0.T + m.bias_ih_l0 + h @ m.weight_hh_l0.T + m.bias_hh_l0)
        outs.append(h)
    return torch.stack(outs, 1), h


def my_lstm(x, m):
    H = m.hidden_size
    h = c = x.new_zeros(x.shape[0], H)
    outs = []
    for t in range(x.shape[1]):
        a = x[:, t] @ m.weight_ih_l0.T + m.bias_ih_l0 + h @ m.weight_hh_l0.T + m.bias_hh_l0   # (B, 4H)
        i, f, g, o = a[:, :H].sigmoid(), a[:, H:2 * H].sigmoid(), a[:, 2 * H:3 * H].tanh(), a[:, 3 * H:].sigmoid()
        c = f * c + i * g
        h = o * c.tanh()
        outs.append(h)
    return torch.stack(outs, 1), h, c


def my_gru(x, m):
    H = m.hidden_size
    h = x.new_zeros(x.shape[0], H)
    outs = []
    for t in range(x.shape[1]):
        gi = x[:, t] @ m.weight_ih_l0.T + m.bias_ih_l0              # (B, 3H): r, z, n 구간
        gh = h @ m.weight_hh_l0.T + m.bias_hh_l0
        r = (gi[:, :H] + gh[:, :H]).sigmoid()
        z = (gi[:, H:2 * H] + gh[:, H:2 * H]).sigmoid()
        n = (gi[:, 2 * H:] + r * gh[:, 2 * H:]).tanh()              # r_t를 W_hn h + b_hn에 곱한다
        h = (1 - z) * n + z * h
        outs.append(h)
    return torch.stack(outs, 1), h


def main():
    torch.manual_seed(0)
    x = torch.randn(4, 7, 16)                           # (B, T, D)
    rnn, lstm, gru = (cls(16, 32, batch_first=True) for cls in (nn.RNN, nn.LSTM, nn.GRU))
    with torch.no_grad():
        out, h_n = rnn(x)
        my_out, my_h = my_rnn(x, rnn)
        print(f"RNN   output {tuple(out.shape)} 차이 {(out - my_out).abs().max().item():.2e}  "
              f"h_n {tuple(h_n.shape)} 차이 {(h_n[0] - my_h).abs().max().item():.2e}")
        out, (h_n, c_n) = lstm(x)
        my_out, my_h, my_c = my_lstm(x, lstm)
        print(f"LSTM  output 차이 {(out - my_out).abs().max().item():.2e}  h_n 차이 {(h_n[0] - my_h).abs().max().item():.2e}  "
              f"c_n 차이 {(c_n[0] - my_c).abs().max().item():.2e}")
        out, h_n = gru(x)
        my_out, my_h = my_gru(x, gru)
        print(f"GRU   output 차이 {(out - my_out).abs().max().item():.2e}  h_n 차이 {(h_n[0] - my_h).abs().max().item():.2e}")
    for m in (rnn, lstm, gru):
        shapes = ", ".join(f"{n} {tuple(p.shape)}" for n, p in m.named_parameters())
        print(f"{type(m).__name__}: {sum(p.numel() for p in m.parameters())}개 — {shapes}")


if __name__ == "__main__":
    main()
