"""7.5장 §7: SmolLM2-135M을 config 길이(8,192)의 두 배로 읽혀 위치별 token당 NLL(nat)을 잰다.

조건(구간마다 16,384 token):
  (가) 그대로 16,384 한 번
  (나) RoPE dynamic scaling(factor 2), 16,384 한 번
  (다) RoPE linear scaling(factor 2, fine-tuning 없음), 16,384 한 번
  (라) 기준: 8,192씩 두 번. 앞 조각의 문맥을 넘기지 않는다(둘째 조각 첫 위치는 점수 없음)
가설(실행 전에 정함, 출처는 구간 0의 시험 실행):
  H1. 위치 12,288~16,383의 평균 NLL이 (가)가 (라)보다 1 nat 이상 크다(다섯 구간 모두)
  H2. 같은 위치에서 (나) − (라) ≤ 0.3 nat(다섯 구간 모두)
측정: M1 위치 1~8,191의 (나) − (가), M2 (다)의 블록별 NLL, M3 1,024 블록별 곡선.

글은 corpus.py의 고정 원고를 SmolLM2 tokenizer로 바꿔 16,384 token씩 자른 구간이다.
logits는 1,024 위치씩 LM head에 넣어 만든다(16,384 × 49,152 logits를 한 번에 만들지 않는다).
사용: long_context.py [--segments 5 6 7 8 9] [--json 파일]
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SEG, HALF, BLOCK, CHUNK = 16384, 8192, 1024, 1024
ROPE = {"가": None,
        "나": {"rope_type": "dynamic", "factor": 2.0, "rope_theta": 100000.0},
        "다": {"rope_type": "linear", "factor": 2.0, "rope_theta": 100000.0}}


def load(rope):
    extra = {} if rope is None else {"rope_parameters": rope}
    return AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                attn_implementation="sdpa", **extra).eval()


@torch.no_grad()
def nll(model, ids):
    """ids (T,)의 대상 위치 1..T-1마다 −log p(x_j | x_<j). 길이 T-1의 tensor."""
    h = model.model(input_ids=ids[None]).last_hidden_state[0]          # (T, D)
    out = []
    for i in range(0, ids.numel() - 1, CHUNK):                          # 위치 조각마다 LM head
        logp = torch.log_softmax(model.lm_head(h[i:i + CHUNK]), dim=-1)  # (≤CHUNK, V)
        tgt = ids[i + 1:i + 1 + CHUNK]
        out.append(-logp[:tgt.numel()].gather(1, tgt[:, None])[:, 0])
    return torch.cat(out)


def per_position(model, ids, split):
    """대상 위치 0..SEG-1의 NLL. 점수가 없는 위치는 nan."""
    v = torch.full((SEG,), float("nan"))
    if split:                                                           # (라) 8,192씩 두 번
        v[1:HALF] = nll(model, ids[:HALF])
        v[HALF + 1:] = nll(model, ids[HALF:])
    else:
        v[1:] = nll(model, ids)
    return v


def mean(v, a, b):
    x = v[a:b]
    return x[~x.isnan()].mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--json")
    args = ap.parse_args()
    logging.disable_progress_bar()
    logging.set_verbosity_error()
    print("torch", torch.__version__, "threads", torch.get_num_threads())

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    ids_all = tok(corpus.book_text(), return_tensors="pt")["input_ids"][0]
    n_seg = ids_all.numel() // SEG
    print(f"corpus token {ids_all.numel()}, 16,384 token 구간 {n_seg}개(0~{n_seg - 1})")
    if max(args.segments) >= n_seg:
        sys.exit("구간이 corpus 밖이다")

    models = {c: load(r) for c, r in ROPE.items()}
    base = models["가"].model.rotary_emb.inv_freq
    lin = models["다"].model.rotary_emb.inv_freq
    print("(다) linear inv_freq / 기본 inv_freq: 최소 %.4f 최대 %.4f" % ((lin / base).min(), (lin / base).max()))

    result = {"segments": {}}
    for s in args.segments:
        ids = ids_all[s * SEG:(s + 1) * SEG]
        t0 = time.perf_counter()
        v = {"가": per_position(models["가"], ids, False),
             "나": per_position(models["나"], ids, False),
             "다": per_position(models["다"], ids, False),
             "라": per_position(models["가"], ids, True)}
        dyn = models["나"].model.rotary_emb.inv_freq
        b_dyn = (1.0 / dyn[1]) ** (64 / 2)                              # inv_freq[1] = b^(-2/64)
        blocks = {c: [mean(x, i, i + BLOCK) for i in range(0, SEG, BLOCK)] for c, x in v.items()}
        tail = {c: mean(x, 12288, SEG) for c, x in v.items()}
        m1 = mean(v["나"], 1, HALF) - mean(v["가"], 1, HALF)
        print(f"\n구간 {s} (token {s * SEG}~{(s + 1) * SEG - 1}), 시간 {time.perf_counter() - t0:.1f}초")
        print(f"  (나) 이 forward의 dynamic 밑 b' = {b_dyn:.0f}")
        for c in v:
            print(f"  ({c}) 블록 NLL " + " ".join(f"{x:.2f}" for x in blocks[c]))
        print("  위치 12,288~16,383 평균 NLL: " + ", ".join(f"({c}) {tail[c]:.3f}" for c in v))
        print(f"  H1 (가) − (라) = {tail['가'] - tail['라']:.3f}  ({'성립' if tail['가'] - tail['라'] >= 1 else '불성립'})")
        print(f"  H2 (나) − (라) = {tail['나'] - tail['라']:.3f}  ({'성립' if tail['나'] - tail['라'] <= 0.3 else '불성립'})")
        print(f"  M1 위치 1~8,191 (나) − (가) = {m1:.4f}, (가) {mean(v['가'], 1, HALF):.3f}")
        print(f"  M2 (다) 블록 최소 {min(blocks['다']):.2f} 최대 {max(blocks['다']):.2f}, "
              f"위치 1~8,191 (다) − (가) = {mean(v['다'], 1, HALF) - mean(v['가'], 1, HALF):.3f}")
        result["segments"][s] = {"blocks": blocks, "tail": tail, "m1": m1}

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak if sys.platform == "darwin" else peak * 1024               # macOS는 byte, Linux는 KB
    print(f"\n최대 메모리(ru_maxrss) {peak / 1e9:.2f} GB")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
