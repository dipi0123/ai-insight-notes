"""6.3장 §4: Swin의 window attention·shifted window·relative position bias·patch merging을 직접 짜서 확인한다.

- W-MSA: window로 나눠 window마다 attention한 결과 = 같은 window끼리만 보게 mask를 건 전체 attention
- SW-MSA: 공식 구현 방식(왼쪽 위로 cyclic shift → 영역 번호 mask → 되돌리기) = 원래 좌표에서 shifted window끼리만 보는 전체 attention
- relative position bias의 index 범위, patch merging의 shape, Swin 논문 식 1·2의 곱셈 수 표
무작위 tensor만 쓰고 내려받기는 없다.
"""
import torch
import torch.nn.functional as F
from torch import nn


def partition(x, M):                                    # (B, H, W, C) → (B·window 수, M·M, C)
    B, H, W, C = x.shape
    return x.view(B, H // M, M, W // M, M, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, M * M, C)


def reverse(win, M, B, H, W):                           # partition의 역
    x = win.view(B, H // M, W // M, M, M, -1).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, -1)


def heads(t, n_h):                                      # (…, T, C) → (…, n_h, T, C/n_h)
    return t.unflatten(-1, (n_h, -1)).transpose(-3, -2)


def merge_heads(t):                                     # (…, n_h, T, d) → (…, T, n_h·d)
    return t.transpose(-3, -2).flatten(-2)


def attend(q, k, v, n_h, mask=None):                    # q·k·v: (…, T, C), mask: True끼리만 본다
    if mask is not None:
        mask = mask.unsqueeze(-3)                       # head 축에 broadcast
    return merge_heads(F.scaled_dot_product_attention(heads(q, n_h), heads(k, n_h), heads(v, n_h), attn_mask=mask))


def region_ids(H, W, M, s):                             # 공식 구현의 SW-MSA 영역 번호(cyclic shift한 좌표 위)
    img = torch.zeros(1, H, W, 1)
    cnt = 0
    for hs in (slice(0, -M), slice(-M, -s), slice(-s, None)):
        for ws in (slice(0, -M), slice(-M, -s), slice(-s, None)):
            img[:, hs, ws] = cnt
            cnt += 1
    return partition(img, M)[..., 0]                    # (window 수, M·M)


def w_msa(q, k, v, M, n_h):
    B, H, W, C = q.shape
    return reverse(attend(*(partition(t, M) for t in (q, k, v)), n_h), M, B, H, W)


def sw_msa(q, k, v, M, s, n_h):                         # 공식 구현 방식
    B, H, W, C = q.shape
    ids = region_ids(H, W, M, s)
    mask = (ids[:, :, None] == ids[:, None, :]).repeat(B, 1, 1)   # window 순서는 batch마다 같다
    rolled = [partition(torch.roll(t, shifts=(-s, -s), dims=(1, 2)), M) for t in (q, k, v)]
    out = reverse(attend(*rolled, n_h, mask), M, B, H, W)
    return torch.roll(out, shifts=(s, s), dims=(1, 2))


def full_with_groups(q, k, v, group, n_h):              # group: (H·W,) 같은 번호끼리만 보는 전체 attention
    B, H, W, C = q.shape
    out = attend(*(t.reshape(B, H * W, C) for t in (q, k, v)), n_h, group[:, None] == group[None, :])
    return out.reshape(B, H, W, C)


def groups(H, W, M, s):                                 # 원래 좌표의 window 번호(s = 0)와 shifted window 번호
    gr, gc = (torch.arange(H) + (M - s) % M) // M, (torch.arange(W) + (M - s) % M) // M
    n_c = int(gc.max()) + 1
    return (gr[:, None] * n_c + gc[None, :]).flatten()


def relative_index(M):                                  # 공식 구현의 relative_position_index
    coords = torch.stack(torch.meshgrid(torch.arange(M), torch.arange(M), indexing="ij")).flatten(1)   # (2, M²)
    rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (M - 1)                         # (M², M², 2)
    return rel[..., 0] * (2 * M - 1) + rel[..., 1]                                                     # (M², M²)


class PatchMerging(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.norm, self.reduction = nn.LayerNorm(4 * C), nn.Linear(4 * C, 2 * C, bias=False)

    def forward(self, x):                               # (B, H, W, C) → (B, H/2, W/2, 2C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


def main():
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    print("W-MSA·SW-MSA 대조: (H, W, M, s, head 수) → window 수, shifted window 나누기의 window 수, 최대 차이(W-MSA, SW-MSA)")
    for H, W, M, s in [(8, 8, 4, 2), (14, 14, 7, 3), (56, 56, 7, 3), (8, 12, 4, 2)]:
        for n_h in (1, 3):
            torch.manual_seed(0)
            q, k, v = torch.randn(3, 2, H, W, 12 * n_h)
            d1 = (w_msa(q, k, v, M, n_h) - full_with_groups(q, k, v, groups(H, W, M, 0), n_h)).abs().max().item()
            d2 = (sw_msa(q, k, v, M, s, n_h) - full_with_groups(q, k, v, groups(H, W, M, s), n_h)).abs().max().item()
            n_win, n_shift = (H // M) * (W // M), int(groups(H, W, M, s).max()) + 1
            print(f"  ({H}, {W}, {M}, {s}, {n_h}): window {n_win}, shifted window 나누기 {n_shift}, 최대 차이 {d1:.3g}, {d2:.3g}")
    for M in (4, 7):
        idx = relative_index(M)
        rel_r = torch.arange(M).repeat_interleave(M)    # 위치마다 행 번호
        rel_c = torch.arange(M).repeat(M)
        offset = (rel_r[:, None] - rel_r[None, :]) * 100 + (rel_c[:, None] - rel_c[None, :])
        same = all(idx[offset == o].unique().numel() == 1 for o in offset.unique())
        print(f"relative position index M={M}: shape {tuple(idx.shape)}, 범위 {idx.min().item()}~{idx.max().item()}, "
              f"표 크기 (2M−1)² = {(2 * M - 1) ** 2}, 쓰인 칸 {idx.unique().numel()}, 같은 offset이면 같은 칸 {same}")
    torch.manual_seed(0)
    x = torch.randn(1, 56, 56, 96)
    for C in (96, 192, 384):
        m = PatchMerging(C)
        x = m(x)
        print(f"patch merging C={C}: 출력 {tuple(x.shape)}, parameter {sum(p.numel() for p in m.parameters()):,}")
    print("Swin 식 1·2(projection 4hwC², 전역 2(hw)²C, window 2M²hwC), C = 96, M = 7, patch 4:")
    for side in (224, 448, 672, 896, 1120):
        h = side // 4
        hw, C, M = h * h, 96, 7
        proj, msa, wmsa = 4 * hw * C * C, 2 * hw * hw * C, 2 * M * M * hw * C
        print(f"  {side}: hw {hw:,}, projection {proj:,}, 전역 {msa:,}, window {wmsa:,}, "
              f"Ω(MSA)/Ω(W-MSA) {(proj + msa) / (proj + wmsa):.1f}")


if __name__ == "__main__":
    main()
