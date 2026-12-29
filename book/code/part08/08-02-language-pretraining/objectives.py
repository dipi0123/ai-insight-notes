"""8.2장의 세 objective와 평가: 입력을 어떻게 가리나, 어느 위치의 무엇을 맞히나, attention이 어디를 보나.

(가) clm  : 가리지 않는다 · 모든 위치에서 다음 token · causal mask
(나) mlm  : 15%를 골라 80% [MASK]·10% 무작위·10% 그대로 · 고른 위치에서 원래 token · mask 없음
(다) leak : 가리지 않는다 · 모든 위치에서 다음 token · mask 없음(정답이 입력에 보인다)
shape 표기: B = batch, T = 길이, V = 출력 class 수(BPE 4,096 + [MASK] 1 = 4,097).
"""
import torch
import torch.nn.functional as F

IGNORE = -100                                   # F.cross_entropy의 기본 ignore_index
CAUSAL = {"clm": True, "mlm": False, "leak": False}


def mask_tokens(x, n_vocab, mask_id, g, p=0.15, p_mask=0.8, p_rand=0.1):
    """x (B, T)에서 위치를 확률 p로 고른다. 고른 위치는 p_mask만큼 [MASK], p_rand만큼 무작위 token, 나머지는 그대로.

    돌려주는 것: 입력 (B, T), 정답 (B, T). 고르지 않은 위치의 정답은 IGNORE라 loss에서 빠진다.
    무작위 token은 0 ~ n_vocab - 1에서 뽑으므로 [MASK] id(= n_vocab)는 나오지 않는다.
    """
    sel = torch.rand(x.shape, generator=g) < p                     # 예측할 위치
    r = torch.rand(x.shape, generator=g)                           # 고른 위치를 셋으로 나누는 값
    rnd = torch.randint(0, n_vocab, x.shape, generator=g)
    inp = torch.where(sel & (r < p_mask), mask_id, x)
    inp = torch.where(sel & (r >= p_mask) & (r < p_mask + p_rand), rnd, inp)
    labels = torch.where(sel, x, IGNORE)
    return inp, labels


def make_pair(cond, w, n_vocab, mask_id, g_mask):
    """창 w (B, T + 1)에서 (입력 (B, T), 정답 (B, T))를 만든다."""
    if cond in ("clm", "leak"):
        return w[:, :-1], w[:, 1:]                                 # 위치 t의 정답은 다음 token x_{t+1}
    if cond == "mlm":
        return mask_tokens(w[:, :-1], n_vocab, mask_id, g_mask)    # 위치 t의 정답은 가린 token x_t 자신
    raise ValueError(cond)


def loss_of(logits, y):
    """logits (B, T, V), 정답 (B, T) → 정답이 IGNORE가 아닌 위치의 평균 NLL. class 축은 둘째여야 하므로 편다."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=IGNORE)


@torch.no_grad()
def val_nll(model, cond, val, T, n_vocab, mask_id, device, mask_seed=12345, bs=64):
    """val을 T 간격으로 잘라 다음 token 하나를 더 붙인 T + 1 창으로, 그 조건의 규칙으로 잰 token당 평균 NLL(nat)과 정답 수."""
    model.eval()
    starts = range(0, len(val) - T - 1, T)
    w = torch.stack([val[s:s + T + 1] for s in starts])            # (n, T + 1)
    g = torch.Generator().manual_seed(mask_seed)                   # MLM 평가 mask는 언제나 같다
    x, y = make_pair(cond, w, n_vocab, mask_id, g)
    total, count = 0.0, 0
    for i in range(0, len(x), bs):
        logits = model(x[i:i + bs].to(device))
        yy = y[i:i + bs].to(device)
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), yy.reshape(-1),
                                 ignore_index=IGNORE, reduction="sum").item()
        count += (yy != IGNORE).sum().item()
    model.train()
    return total / count, count


@torch.no_grad()
def same_position_top1(model, cond, val, T, positions, mask_id, device, bs=64):
    """val의 겹치지 않는 T-token 창마다 위치 t의 token을 맞힌 비율. 두 objective에 같은 token을 묻는다.

    clm: x_{<t}(t개)만 넣고 마지막 위치의 argmax. mlm: 창 전체를 넣되 위치 t 하나만 [MASK]로 바꾸고 위치 t의 argmax.
    """
    model.eval()
    W = torch.stack([val[s:s + T] for s in range(0, len(val) - T, T)])   # (n, T)
    out = {}
    for t in positions:
        hit = 0
        for i in range(0, len(W), bs):
            w = W[i:i + bs]
            if cond == "clm":
                pred = model(w[:, :t].to(device))[:, -1].argmax(-1)
            elif cond == "mlm":
                x = w.clone()
                x[:, t] = mask_id
                pred = model(x.to(device))[:, t].argmax(-1)
            else:
                raise ValueError(cond)
            hit += (pred.cpu() == w[:, t]).sum().item()
        out[t] = hit / len(W)
    model.train()
    return out, len(W)
