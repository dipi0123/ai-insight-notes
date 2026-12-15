"""7.5장 §6: 작은 mixture of experts(MoE) layer를 두 가지로 계산하고 parameter를 센다.

expert E = 8개(각각 SwiGLU, D = 16, d_ff = 32), token마다 상위 k = 2개. router weight와 expert weight,
token 64개는 seed 5~9로 뽑은 무작위 값이다(학습하지 않는다).
gate는 Mixtral 식 G(x) = Softmax(TopK(x · W_g))이다(상위 k개 logit에만 softmax).
(1) token마다 반복문 / expert마다 맡은 token을 모아 한 번에 계산 — 두 출력의 최대 차이
(2) expert별 token 수(배정 T·k = 128개)
(3) Switch Transformer의 load balancing 식 E · Σ f_i · P_i(계수 α는 곱하지 않는다).
    f_i는 1위 expert가 i인 token의 비율, P_i는 모든 expert에 대한 softmax 확률의 평균. 고르게 나뉘면 1
(4) parameter와 token당 곱셈 수, 그리고 Mixtral 8x7B 논문 표 1의 값으로 한 이 책의 셈
"""
import torch
import torch.nn.functional as F

E, K, D, D_FF, T = 8, 2, 16, 32, 64


def expert(x, wg, wu, wd):                    # SwiGLU expert: down(SiLU(gate x) ⊙ up x)
    return (F.silu(x @ wg.T) * (x @ wu.T)) @ wd.T


def make(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    return r(E, D), r(E, D_FF, D), r(E, D_FF, D), r(E, D, D_FF), torch.randn(T, D, generator=g)


def moe_loop(x, Wr, Wg, Wu, Wd):              # token마다
    out = torch.zeros_like(x)
    for t in range(x.size(0)):
        top = (x[t] @ Wr.T).topk(K)                                       # 상위 k개 logit과 expert 번호
        w = torch.softmax(top.values, dim=-1)
        for j, e in zip(w, top.indices):
            out[t] += j * expert(x[t], Wg[e], Wu[e], Wd[e])
    return out


def moe_batched(x, Wr, Wg, Wu, Wd):           # expert마다 맡은 token을 모아 한 번에
    top = (x @ Wr.T).topk(K, dim=-1)                                      # (T, k)
    w = torch.softmax(top.values, dim=-1)
    out = torch.zeros_like(x)
    for e in range(E):
        tok, slot = (top.indices == e).nonzero(as_tuple=True)
        if tok.numel():
            out.index_add_(0, tok, w[tok, slot, None] * expert(x[tok], Wg[e], Wu[e], Wd[e]))
    return out, top.indices


def main():
    for seed in range(5, 10):
        Wr, Wg, Wu, Wd, x = make(seed)
        loop = moe_loop(x, Wr, Wg, Wu, Wd)
        batched, idx = moe_batched(x, Wr, Wg, Wu, Wd)
        counts = torch.bincount(idx.flatten(), minlength=E)
        P = torch.softmax(x @ Wr.T, dim=-1).mean(0)                       # router 확률의 평균
        f = torch.bincount(idx[:, 0], minlength=E).float() / T            # 1위 expert 비율
        print(f"seed {seed}: 최대 차이 {(loop - batched).abs().max().item():.1e}, expert별 token "
              f"{counts.tolist()} (합 {counts.sum().item()}), E·Σf·P {(E * (f * P).sum()).item():.3f}")

    swiglu = 3 * D * D_FF
    print(f"\nSwiGLU expert 하나 {swiglu}, router {E * D}")
    print(f"MoE layer 전체 {E * swiglu + E * D}, token 하나가 쓰는 parameter {K * swiglu + E * D}, "
          f"같은 크기 dense SwiGLU {swiglu}")
    print(f"token당 곱셈: MoE {E * D + K * swiglu} (router {E * D} + expert {K}개 {K * swiglu}), dense {swiglu}")

    dim, L, hd, ff, h, h_kv, V = 4096, 32, 128, 14336, 32, 8, 32000      # Mixtral 논문 표 1
    exp_one = 3 * dim * ff
    attn = dim * h * hd * 2 + dim * h_kv * hd * 2
    other = L * (attn + dim * 8 + 2 * dim) + dim                         # attention, router, normalization 둘, 마지막 norm
    print(f"\nMixtral: expert 하나 {exp_one}, layer당 expert 8개 {8 * exp_one}, attention {attn}")
    print(f"expert 전체 {L * 8 * exp_one}, token당 expert 2개 {L * 2 * exp_one}, 나머지 {other}, embedding 한 벌 {V * dim}")
    for n_emb in (1, 2):
        print(f"embedding {n_emb}벌로 세면: 전체 {L * 8 * exp_one + other + n_emb * V * dim}, "
              f"active {L * 2 * exp_one + other + n_emb * V * dim}")


if __name__ == "__main__":
    main()
