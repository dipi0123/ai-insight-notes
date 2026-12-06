"""5.1장 §2~§6: convolution·transposed convolution·pooling을 tensor 연산으로 짜서 PyTorch와 비교하고,
receptive field를 출력 한 칸의 backward로 잰다. 데이터는 seed를 준 무작위 tensor이고 내려받기는 없다.
"""
import torch
import torch.nn.functional as F
from torch import nn


def conv2d_loop(x, w, b, s, p):                        # x (B, C_in, H, W), w (C_out, C_in, k, k)
    x = F.pad(x, (p, p, p, p))
    k = w.shape[-1]
    H_out, W_out = (x.shape[2] - k) // s + 1, (x.shape[3] - k) // s + 1
    y = torch.empty(x.shape[0], w.shape[0], H_out, W_out)
    for i in range(H_out):
        for j in range(W_out):
            patch = x[:, :, i * s:i * s + k, j * s:j * s + k]          # (B, C_in, k, k)
            y[:, :, i, j] = torch.einsum("bchw,ochw->bo", patch, w) + b
    return y


def conv2d_unfold(x, w, b, s, p):
    B, _, H, W = x.shape
    C_out, _, k, _ = w.shape
    cols = F.unfold(x, k, padding=p, stride=s)                      # (B, C_in·k·k, L)
    y = w.reshape(C_out, -1) @ cols + b[:, None]                    # (B, C_out, L)
    return y.reshape(B, C_out, (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1)


def conv_transpose2d_mine(x, w, s, p, op):              # w (C_in, C_out, k, k): ConvTranspose2d 순서
    B, C, H, W = x.shape
    k = w.shape[-1]
    z = torch.zeros(B, C, (H - 1) * s + 1, (W - 1) * s + 1)
    z[:, :, ::s, ::s] = x                                           # 원소 사이에 s − 1개의 0
    q = k - p - 1
    z = F.pad(z, (q, q + op, q, q + op))                            # 위·왼쪽 q, 아래·오른쪽 q + output_padding
    w2 = w.transpose(0, 1).flip(2, 3)                               # (C_out, C_in, k, k), 공간 축 뒤집기
    return F.conv2d(z, w2)


def pool_unfold(x, k, s, kind):
    B, C, H, W = x.shape
    cols = F.unfold(x, k, stride=s).reshape(B, C, k * k, -1)        # 창마다 k·k개
    y = cols.max(2).values if kind == "max" else cols.mean(2)
    return y.reshape(B, C, (H - k) // s + 1, (W - k) // s + 1)


def measured_rf(spec, size=40):
    layers = []
    for kind, k in spec:
        if kind == "conv":
            conv = nn.Conv2d(1, 1, k, bias=False)
            nn.init.ones_(conv.weight)
            layers.append(conv)
        else:
            layers.append(nn.AvgPool2d(k))                          # stride = k
    x = torch.ones(1, 1, size, size, requires_grad=True)
    y = nn.Sequential(*layers)(x)
    c = y.shape[-1] // 2
    y[0, 0, c, c].backward()                                        # 출력 가운데 한 칸만
    nz = x.grad[0, 0].abs().sum(1).nonzero()
    return (nz.max() - nz.min() + 1).item()


def formula_rf(spec):
    r, jump = 1, 1
    for kind, k in spec:
        r += (k - 1) * jump
        jump *= 1 if kind == "conv" else k
    return r


if __name__ == "__main__":
    torch.manual_seed(0)
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    print("[conv2d] (C_in, C_out, k, s, p): 반복문·unfold와 F.conv2d의 최대 절대 차이")
    for C_in, C_out, k, s, p in [(1, 1, 3, 1, 0), (3, 4, 3, 1, 1), (3, 8, 5, 2, 2), (4, 2, 2, 2, 0)]:
        x, w, b = torch.randn(2, C_in, 9, 9), torch.randn(C_out, C_in, k, k), torch.randn(C_out)
        ref = F.conv2d(x, w, b, stride=s, padding=p)
        d1 = (conv2d_loop(x, w, b, s, p) - ref).abs().max().item()
        d2 = (conv2d_unfold(x, w, b, s, p) - ref).abs().max().item()
        print(f"  {(C_in, C_out, k, s, p)} 출력 {tuple(ref.shape)} 반복문 {d1:.2e} unfold {d2:.2e}")
    print("[transposed] (C_in, C_out, k, s, p, output_padding): 0 끼우기 직접 구현과 F.conv_transpose2d")
    for C_in, C_out, k, s, p, op in [(1, 1, 3, 1, 0, 0), (2, 3, 3, 2, 1, 1), (2, 3, 2, 2, 0, 0),
                                     (3, 2, 4, 2, 1, 0), (1, 2, 5, 3, 2, 2)]:
        x, w = torch.randn(2, C_in, 5, 5), torch.randn(C_in, C_out, k, k)
        ref = F.conv_transpose2d(x, w, stride=s, padding=p, output_padding=op)
        d = (conv_transpose2d_mine(x, w, s, p, op) - ref).abs().max().item()
        print(f"  {(C_in, C_out, k, s, p, op)} 입력 5 -> 출력 {tuple(ref.shape)} 최대 차이 {d:.2e}")
    print("[transposed = conv2d의 입력 gradient] conv2d(입력 (1, 3, 9, 9), weight (2, 3, 3, 3), s 2, p 1)")
    w = torch.randn(2, 3, 3, 3)
    x = torch.randn(1, 3, 9, 9, requires_grad=True)
    y = F.conv2d(x, w, stride=2, padding=1)                         # (1, 2, 5, 5)
    g = torch.randn_like(y)
    (vjp,) = torch.autograd.grad(y, x, g)
    tr = F.conv_transpose2d(g, w, stride=2, padding=1)              # 같은 weight를 (C_in, C_out) 순서로 읽는다
    print(f"  conv 출력 {tuple(y.shape)}, vjp {tuple(vjp.shape)}, conv_transpose2d {tuple(tr.shape)}, 최대 차이 {(vjp - tr).abs().max().item():.2e}")
    print("[pooling] (k, s): unfold 직접 구현과 F.max_pool2d·F.avg_pool2d")
    x = torch.randn(2, 3, 9, 9)
    for k, s in [(2, 2), (3, 1), (3, 2)]:
        dm = (pool_unfold(x, k, s, "max") - F.max_pool2d(x, k, s)).abs().max().item()
        da = (pool_unfold(x, k, s, "avg") - F.avg_pool2d(x, k, s)).abs().max().item()
        print(f"  {(k, s)} 출력 {tuple(F.max_pool2d(x, k, s).shape)} max {dm:.2e} average {da:.2e}")
    print("[receptive field] 잰 크기와 식 r = r + (k − 1)·(앞 stride의 곱)")
    for spec in [[("conv", 3), ("conv", 3)], [("conv", 3), ("pool", 2), ("conv", 3)],
                 [("conv", 3), ("pool", 2), ("conv", 3), ("pool", 2)], [("conv", 3)] * 3]:
        name = ", ".join(f"{a}{b}" for a, b in spec)
        print(f"  [{name}] 잰 값 {measured_rf(spec)} 식 {formula_rf(spec)}")
