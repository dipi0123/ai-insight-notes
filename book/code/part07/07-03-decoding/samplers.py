"""7.3장 §4·§5: 직접 짠 temperature·top-k·top-p 필터와 sampling 루프를 transformers와 대조한다.

(a) 손 계산용 6-token 분포(logit 3.0, 2.5, …, 0.5)에 τ = 0.5·1·1.5와 top-k 3, top-p 0.9를 건다.
    처리 순서는 transformers의 sampling과 같게 τ → top-k → top-p다.
(b) SmolLM2의 실제 다음 token 분포(prompt 다섯)에서 직접 짠 필터와 transformers warper의 결과를 비교한다.
(c) 같은 seed에서 직접 짠 sampling 루프와 model.generate(do_sample=True)가 같은 token 열을 내는지 본다.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.generation.logits_process import (TemperatureLogitsWarper, TopKLogitsWarper,
                                                    TopPLogitsWarper)

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
EOS = 0
PROMPTS = ["The capital of France is", "Once upon a time, there was a little",
           "The best way to learn a new language is", "In the morning, I usually",
           "Scientists have discovered that"]
WORDS = [" cat", " dog", " horse", " bird", " fish", " frog"]
LOGITS6 = torch.tensor([[3.0, 2.5, 2.0, 1.5, 1.0, 0.5]])


def temperature(logits, tau):
    return logits / tau


def top_k(logits, k):
    """확률이 큰 k개만 남기고 나머지 logit을 -inf로 둔다(정확히 k개)."""
    order = logits.argsort(dim=-1, descending=True)
    drop = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, order[..., k:], True)
    return logits.masked_fill(drop, float("-inf"))


def top_p(logits, p):
    """확률이 큰 순으로 더해 합이 p 이상이 되는 가장 작은 집합만 남긴다(Holtzman 등의 식 (2))."""
    probs, order = logits.softmax(dim=-1).sort(dim=-1, descending=True)
    before = probs.cumsum(dim=-1) - probs                  # 이 token 앞까지의 누적 확률
    drop_sorted = before >= p                              # 앞까지 이미 p에 닿았으면 뺀다
    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
    return logits.masked_fill(drop, float("-inf"))


def mine(logits, tau=1.0, k=0, p=1.0):
    if tau != 1.0:
        logits = temperature(logits, tau)
    if k:
        logits = top_k(logits, k)
    if p < 1.0:
        logits = top_p(logits, p)
    return logits


def theirs(logits, tau=1.0, k=0, p=1.0):
    ids = torch.zeros((logits.size(0), 1), dtype=torch.long)
    if tau != 1.0:
        logits = TemperatureLogitsWarper(tau)(ids, logits)
    if k:
        logits = TopKLogitsWarper(top_k=k)(ids, logits)
    if p < 1.0:
        logits = TopPLogitsWarper(top_p=p)(ids, logits)
    return logits


def compare(a, b):
    """남은 token 집합이 같은지와, 남은 자리 logit의 최대 절대 차이."""
    same_set = torch.equal(torch.isfinite(a), torch.isfinite(b))
    keep = torch.isfinite(a) & torch.isfinite(b)
    return same_set, (a[keep] - b[keep]).abs().max().item(), int(torch.isfinite(a).sum())


def part_a():
    print("(a) 6-token 분포:", " ".join(f"{w.strip()}={v:.1f}" for w, v in zip(WORDS, LOGITS6[0].tolist())))
    for tau in (0.5, 1.0, 1.5):
        probs = temperature(LOGITS6, tau).softmax(-1)[0]
        print(f"  τ={tau}: 확률 " + " ".join(f"{x:.3f}" for x in probs.tolist())
              + "  누적 " + " ".join(f"{x:.3f}" for x in probs.cumsum(0).tolist()))
        for name, kw in (("top-k 3", {"k": 3}), ("top-p 0.9", {"p": 0.9})):
            a, b = mine(LOGITS6, tau, **kw), theirs(LOGITS6, tau, **kw)
            same, diff, n = compare(a, b)
            kept = a.softmax(-1)[0]
            print(f"    {name}: 남은 {n}개 "
                  + " ".join(f"{w.strip()}={x:.3f}" for w, x in zip(WORDS, kept.tolist()) if x > 0)
                  + f"  transformers와 집합 같음 {same}, 최대 차이 {diff:.1e}")
    for p, dist in ((0.8, [0.5, 0.2, 0.15, 0.1, 0.05]),):
        lg = torch.tensor([dist]).log()
        a, b = mine(lg, p=p), theirs(lg, p=p)
        print(f"  확인 문제 분포 {dist}, p={p}: 남은 {compare(a, b)[2]}개, 다시 나눈 확률 "
              + " ".join(f"{x:.3f}" for x in a.softmax(-1)[0].tolist() if x > 0)
              + f", transformers와 집합 같음 {compare(a, b)[0]}")


@torch.no_grad()
def part_b(tok, model):
    print("(b) SmolLM2 다음 token 분포에서 직접 짠 필터 대 transformers warper")
    settings = (("τ 0.7", {"tau": 0.7}), ("top-k 50", {"k": 50}), ("top-p 0.9", {"p": 0.9}),
                ("τ 0.7 + top-p 0.9", {"tau": 0.7, "p": 0.9}))
    for text in PROMPTS:
        ids = tok(text, return_tensors="pt")["input_ids"]
        logits = model(ids).logits[:, -1].float()
        row, notes = [], []
        for name, kw in settings:
            a, b = mine(logits, **kw), theirs(logits, **kw)
            same, diff, n = compare(a, b)
            row.append(f"{name}: {n}개 {'같음' if same else '다름'} {diff:.1e}")
            if not same:                                   # 갈린 token과, float64로 다시 센 개수
                odd = (torch.isfinite(a) ^ torch.isfinite(b)).nonzero()[:, 1]
                n64 = [int(torch.isfinite(f(logits.double(), **kw)).sum()) for f in (mine, theirs)]
                notes.append(f"    {name}: 직접 {n}개, transformers {int(torch.isfinite(b).sum())}개, "
                             f"갈린 token {[tok.decode(i) for i in odd]} 확률 "
                             f"{[round(logits.softmax(-1)[0, i].item(), 6) for i in odd]}, float64로 세면 {n64}")
        print(f"  {text!r}: " + " | ".join(row))
        for line in notes:
            print(line)


@torch.no_grad()
def my_sample(model, ids, n_new, tau, k, p):
    cache = DynamicCache(config=model.config)
    logits = model(ids, cache=cache, use_cache=True).logits[:, -1].float()
    out = []
    for _ in range(n_new):
        probs = mine(logits, tau, k, p).softmax(dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)      # 매 step 한 번 뽑는다
        out.append(nxt.item())
        if nxt.item() == EOS:
            break
        logits = model(nxt, cache=cache, use_cache=True).logits[:, -1].float()
    return out


def part_c(tok, model, seed=5, n_new=32):
    print(f"(c) seed {seed}, 새 token 최대 {n_new}개: 직접 짠 sampling 루프 대 generate(do_sample=True)")
    for name, tau, k, p in (("top-p 0.9", 1.0, 0, 0.9), ("τ 0.7", 0.7, 0, 1.0)):
        same = 0
        for text in PROMPTS:
            ids = tok(text, return_tensors="pt")["input_ids"]
            torch.manual_seed(seed)
            a = my_sample(model, ids, n_new, tau, k, p)
            torch.manual_seed(seed)
            b = model.generate(ids, do_sample=True, temperature=tau, top_k=k, top_p=p,
                               max_new_tokens=n_new)[0, ids.size(1):].tolist()
            same += a == b
            if a != b:
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                print(f"    {text!r}: 다름(처음 다른 위치 {first})")
        print(f"  {name}: prompt 5개 중 같은 열 {same}개")


def main():
    torch.set_grad_enabled(False)
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}")
    part_a()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    part_b(tok, model)
    part_c(tok, model)


if __name__ == "__main__":
    main()
