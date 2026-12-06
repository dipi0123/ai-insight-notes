"""5.9장 §6·§7: 이산화한 LTI SSM의 세 계산(recurrence, 직접 convolution, FFT convolution)이 같은지,
selective SSM은 고정 kernel 하나로 쓸 수 없는지 seed 0~4에서 확인한다."""
import torch
import torch.nn.functional as F

N, DELTA = 4, 0.1
A = -torch.arange(1, N + 1.0)                                       # 대각 A의 대각선 (N,)


def lti_params(seed):
    g = torch.Generator().manual_seed(seed)
    B, C = torch.randn(N, generator=g), torch.randn(N, generator=g)
    A_bar = torch.exp(DELTA * A)                                     # ZOH: exp(ΔA)
    B_bar = (A_bar - 1) / A * B                                      # (ΔA)^{-1}(exp(ΔA) - I)ΔB, 대각이라 원소마다
    return A_bar, B_bar, C, g


def recurrence(A_bar, B_bar, C, x):
    h, ys = torch.zeros(N), []
    for x_t in x:
        h = A_bar * h + B_bar * x_t
        ys.append((C * h).sum())
    return torch.stack(ys)


def kernel(A_bar, B_bar, C, T):
    k = torch.arange(T, dtype=torch.float32)[:, None]
    return (C * A_bar ** k * B_bar).sum(dim=1)                      # K̄_k = C Ā^k B̄, (T,)


def direct_conv(K, x):
    T = len(x)
    return F.conv1d(F.pad(x, (T - 1, 0))[None, None], K.flip(0)[None, None])[0, 0]   # cross-correlation이라 뒤집는다


def fft_conv(K, x, n):
    return torch.fft.irfft(torch.fft.rfft(x, n=n) * torch.fft.rfft(K, n=n), n=n)[:len(x)]


def selective(seed, T=6):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, generator=g)
    w_B, w_C, w_d = torch.randn(N, generator=g), torch.randn(N, generator=g), torch.randn((), generator=g)
    out = {}
    for name, sel in (("selective", True), ("lti", False)):
        u = x if sel else torch.ones(T)                              # LTI는 Δ·B·C가 입력과 상관없다
        delta = F.softplus(w_d * u)
        B, C = w_B * u[:, None], w_C * u[:, None]                    # (T, N)
        A_bar = torch.exp(delta[:, None] * A)
        B_bar = (A_bar - 1) / A * B
        h, ys = torch.zeros(N), []
        for t in range(T):                                           # scan
            h = A_bar[t] * h + B_bar[t] * x[t]
            ys.append((C[t] * h).sum())
        M = torch.zeros(T, T)
        for t in range(T):
            for s in range(t + 1):
                M[t, s] = (C[t] * A_bar[s + 1:t + 1].prod(dim=0) * B_bar[s]).sum()
        d1 = M.diagonal(-1)
        out[name] = ((M @ x - torch.stack(ys)).abs().max().item(), (d1.max() - d1.min()).item())
    return out


def main():
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}")
    worst, circ_min = 0.0, float("inf")
    for seed in range(5):
        for T in (32, 1024):
            A_bar, B_bar, C, g = lti_params(seed)
            x = torch.randn(T, generator=g)
            y_rec = recurrence(A_bar, B_bar, C, x)
            K = kernel(A_bar, B_bar, C, T)
            d_conv = (direct_conv(K, x) - y_rec).abs().max().item()
            d_fft = (fft_conv(K, x, 2 * T) - y_rec).abs().max().item()
            d_circ = (fft_conv(K, x, T) - y_rec).abs().max().item()
            worst, circ_min = max(worst, d_conv, d_fft), min(circ_min, d_circ)
            print(f"seed {seed} T {T}: |recurrence - 직접 conv| {d_conv:.2e}, |recurrence - FFT(n=2T)| {d_fft:.2e}, "
                  f"|recurrence - FFT(n=T, padding 없음)| {d_circ:.2e}")
    print(f"H5: 세 계산의 최대 차이 {worst:.2e}(1e-4 이하: {worst <= 1e-4}), n = T의 최소 차이 {circ_min:.2e}(1e-2 초과: {circ_min > 1e-2})")
    h6 = 0
    for seed in range(5):
        r = selective(seed)
        ok = r["selective"][1] > 1e-3 and r["lti"][1] <= 1e-6
        h6 += ok
        print(f"seed {seed}: selective |M x - scan| {r['selective'][0]:.2e}, 간격 1 대각선 최대-최소 {r['selective'][1]:.4f} | "
              f"LTI |M x - scan| {r['lti'][0]:.2e}, 간격 1 대각선 최대-최소 {r['lti'][1]:.2e}")
    print(f"H6: {h6}/5 seed에서 성립")


if __name__ == "__main__":
    main()
