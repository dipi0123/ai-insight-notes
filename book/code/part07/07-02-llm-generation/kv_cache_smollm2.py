"""7.2장 §3·§4: SmolLM2-135M에서 cache 없음·직접 짠 cache 루프·generate를 비교한다.

- H1: 세 조건의 greedy token 열이 prompt 길이 T0 = 64·512·2048에서 모두 같은가.
      step마다 (가)·(나) 마지막 logits의 최대 절대 차이와 1·2위 logit 차이를 함께 적는다.
- H2: 세 조건의 시간(세 번, 중앙값)과 (가)/(나) 배율, (나)의 prefill 시간과 decode step 평균.
- 메모리: cache의 nbytes 합을 2·L·h_kv·d_h·4 byte/token(float32) 식과 비교하고, 8,192 token을 prefill해 확인한다.

prompt는 seed 5로 뽑은 무작위 token 열(id 17~49151)의 앞 T0개다. --json 파일을 주면 그림용 값을 쓴다.
"""
import argparse
import json
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, DynamicCache

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
EOS, N = 0, 32


def pick(logits, n_done):
    """마지막 위치 logits (1, V)에서 다음 token. 새 token이 N개가 될 때까지 EOS를 막는다(min_new_tokens와 같은 규칙)."""
    logits = logits.clone()
    if n_done < N:
        logits[:, EOS] = float("-inf")
    top2 = logits.topk(2, dim=-1).values[0]
    return logits.argmax(-1, keepdim=True), (top2[0] - top2[1]).item()


@torch.no_grad()
def no_cache(model, prompt, n_new=N):               # (가) step마다 열 전체를 넣는다
    seq, last, margins = prompt, [], []
    for i in range(n_new):
        logits = model(seq, use_cache=False, logits_to_keep=1).logits[:, -1]
        nxt, m = pick(logits, i)
        last.append(logits)
        margins.append(m)
        seq = torch.cat([seq, nxt], dim=1)
    return seq, last, margins


@torch.no_grad()
def with_cache(model, prompt, n_new=N):             # (나) prefill 한 번, 그다음 새 token 하나씩
    cache = DynamicCache(config=model.config)
    t0 = time.perf_counter()
    logits = model(prompt, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    t_prefill = time.perf_counter() - t0
    seq, last, margins = prompt, [], []
    for i in range(n_new):
        nxt, m = pick(logits, i)
        last.append(logits)
        margins.append(m)
        seq = torch.cat([seq, nxt], dim=1)
        if i < n_new - 1:
            logits = model(nxt, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    return seq, last, margins, cache, t_prefill


@torch.no_grad()
def by_generate(model, prompt, n_new=N):            # (다)
    return model.generate(prompt, do_sample=False, max_new_tokens=n_new, min_new_tokens=n_new)


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def cache_bytes(cache):
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    c = model.config
    L, h_kv = c.num_hidden_layers, c.num_key_value_heads
    d_h = c.hidden_size // c.num_attention_heads
    per_token = 2 * L * h_kv * d_h * 4                  # K·V, layer, head, 차원, float32 4 byte
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, dtype {model.dtype}, "
          f"attention {model.config._attn_implementation}")
    print(f"L={L} h={c.num_attention_heads} h_kv={h_kv} d_h={d_h} → {per_token} byte/token")

    g = torch.Generator().manual_seed(5)
    tokens = torch.randint(17, c.vocab_size, (1, 8192), generator=g)   # 무작위 token 열, 앞 T0개를 쓴다

    for fn in (no_cache, with_cache, by_generate):      # warm-up
        fn(model, tokens[:, :64], 2)

    result = {}
    for T0 in (64, 512, 2048):
        prompt = tokens[:, :T0]
        times = {"no_cache": [], "cache": [], "generate": []}
        prefill, step = [], []
        for rep in range(3):
            (seq_a, last_a, marg_a), t_a = timed(no_cache, model, prompt)
            (seq_b, last_b, marg_b, cache, t_pre), t_b = timed(with_cache, model, prompt)
            seq_c, t_c = timed(by_generate, model, prompt)
            times["no_cache"].append(t_a)
            times["cache"].append(t_b)
            times["generate"].append(t_c)
            prefill.append(t_pre)
            step.append((t_b - t_pre) / (N - 1))
            same = torch.equal(seq_a, seq_b) and torch.equal(seq_a, seq_c)
            diff = max((a - b).abs().max().item() for a, b in zip(last_a, last_b))
            print(f"T0={T0} rep={rep + 1} 세 열이 같다={same} "
                  f"logits 최대 차이={diff:.2e} 1·2위 차이 최소 (가)={min(marg_a):.3f} (나)={min(marg_b):.3f}")
        med = {k: statistics.median(v) for k, v in times.items()}
        ratios = [a / b for a, b in zip(times["no_cache"], times["cache"])]
        print(f"T0={T0} 시간(초, 중앙값) (가) {med['no_cache']:.3f} (나) {med['cache']:.3f} (다) {med['generate']:.3f} "
              f"| (가)/(나) {', '.join(f'{r:.1f}' for r in ratios)} "
              f"| prefill {statistics.median(prefill) * 1000:.1f} ms, decode step {statistics.median(step) * 1000:.1f} ms")
        length = cache.get_seq_length()
        print(f"T0={T0} cache 길이 {length}, nbytes {cache_bytes(cache)}, 식 {per_token * length}, "
              f"key shape {tuple(cache.layers[0].keys.shape)}, 새 token {seq_a[0, T0:T0 + 8].tolist()}…")
        result[T0] = {"times": times, "ratios": ratios, "prefill": prefill, "step": step}

    with torch.no_grad():                               # 8,192 token을 prefill한 cache의 크기
        cache = DynamicCache(config=model.config)
        model(tokens, cache=cache, use_cache=True, logits_to_keep=1)
    print(f"8192 token cache: 길이 {cache.get_seq_length()}, nbytes {cache_bytes(cache)}, 식 {per_token * 8192}")
    print(f"bfloat16이면 {per_token // 2 * 8192}, h_kv = h였다면 float32 {per_token * c.num_attention_heads // h_kv * 8192}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
