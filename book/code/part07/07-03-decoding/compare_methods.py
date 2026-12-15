"""7.3장 §6: decoding 방법 여섯을 SmolLM2-135M에서 비교한다.

prompt 다섯(코드 안)마다 새 token 64개를 만든다(min_new_tokens = max_new_tokens = 64).
조건: greedy, beam 4, τ 0.7, τ 1.0(자르지 않음), top-k 50, top-p 0.9. sampling 넷은 seed마다 한 번.
지표(응답 token만):
  rep-4      응답 하나에서 1 − (서로 다른 4-gram 수) / (4-gram 수). Welleck 등의 seq-rep-n, n = 4. prompt 다섯의 평균.
  distinct-2 응답 다섯의 bigram(응답 안에서만 잇는다)을 한 집합으로 모은 크기 ÷ 생성 token 총수. Li 등의 distinct-2.
  평균 log p 원래 모델 분포 p_θ(τ = 1, 자르지 않음)로 매긴 응답 token당 log 확률의 평균.
가설(실행 전에 정함):
  H1 greedy와 beam 4의 rep-4 평균이 sampling 네 조건 모두보다 크다(모든 seed).
  H2 τ 1.0의 평균 log p가 여섯 조건 가운데 가장 낮다(모든 seed).

python compare_methods.py [--seeds 5 6 7 8 9] [--json 파일]
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
PROMPTS = ["The capital of France is", "Once upon a time, there was a little",
           "The best way to learn a new language is", "In the morning, I usually",
           "Scientists have discovered that"]
N_NEW = 64
DETERMINISTIC = {"greedy": dict(do_sample=False), "beam 4": dict(do_sample=False, num_beams=4)}
SAMPLING = {"τ 0.7": dict(do_sample=True, temperature=0.7, top_k=0, top_p=1.0),
            "τ 1.0": dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0),   # top_k 기본값 50을 끈다
            "top-k 50": dict(do_sample=True, temperature=1.0, top_k=50, top_p=1.0),
            "top-p 0.9": dict(do_sample=True, temperature=1.0, top_k=0, top_p=0.9)}


def rep_n(seq, n=4):
    grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
    return 1 - len(set(grams)) / len(grams)


def distinct_n(seqs, n=2):
    grams = {tuple(s[i:i + n]) for s in seqs for i in range(len(s) - n + 1)}
    return len(grams) / sum(len(s) for s in seqs)


@torch.no_grad()
def score(model, ids, new):
    """log p_θ(y_t | x, y_<t)를 응답 token마다 돌려준다."""
    seq = torch.cat([ids[0], torch.tensor(new)])[None]
    logp = torch.log_softmax(model(seq).logits[0, ids.size(1) - 1:-1].float(), dim=-1)
    return logp.gather(-1, torch.tensor(new)[:, None])[:, 0].tolist()


@torch.no_grad()
def run(model, tok, kw, seed):
    out = []
    for text in PROMPTS:
        ids = tok(text, return_tensors="pt")["input_ids"]
        if seed is not None:
            torch.manual_seed(seed)
        gen = model.generate(ids, min_new_tokens=N_NEW, max_new_tokens=N_NEW, **kw)[0, ids.size(1):].tolist()
        out.append({"tokens": gen, "logp": score(model, ids, gen)})
    return {"rep4": [rep_n(r["tokens"]) for r in out],
            "distinct2": distinct_n([r["tokens"] for r in out]),
            "mean_logp": [sum(r["logp"]) / N_NEW for r in out],
            "text0": tok.decode(out[0]["tokens"])}


def summary(r):
    rep = sum(r["rep4"]) / len(r["rep4"])
    lp = sum(r["mean_logp"]) / len(r["mean_logp"])       # 응답 길이가 같아 token 전체 평균과 같다
    return rep, r["distinct2"], lp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, seeds {args.seeds}, 새 token {N_NEW}개")
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    res = {name: {"-": run(model, tok, kw, None)} for name, kw in DETERMINISTIC.items()}
    for name, kw in SAMPLING.items():
        res[name] = {str(s): run(model, tok, kw, s) for s in args.seeds}

    print("\n조건별(seed마다): rep-4 평균 | distinct-2 | 평균 log p")
    for name, by_seed in res.items():
        cells = [f"{s}: " + " | ".join(f"{v:.3f}" for v in summary(r)) for s, r in by_seed.items()]
        print(f"  {name:9s} " + "   ".join(cells))

    print("\nprompt별(M2): rep-4 / 평균 log p. sampling은 seed 평균")
    for i, text in enumerate(PROMPTS):
        cells = []
        for name, by_seed in res.items():
            rs = list(by_seed.values())
            rep = sum(r["rep4"][i] for r in rs) / len(rs)
            lp = sum(r["mean_logp"][i] for r in rs) / len(rs)
            cells.append(f"{name} {rep:.3f}/{lp:.2f}")
        print(f"  P{i + 1} " + "  ".join(cells))

    det = {n: summary(res[n]["-"]) for n in DETERMINISTIC}
    h1 = h2 = 0
    for s in map(str, args.seeds):
        samp = {n: summary(res[n][s]) for n in SAMPLING}
        h1 += min(d[0] for d in det.values()) > max(v[0] for v in samp.values())
        allv = {**{n: d[2] for n, d in det.items()}, **{n: v[2] for n, v in samp.items()}}
        h2 += min(allv, key=allv.get) == "τ 1.0"
    print(f"\nH1 성립 seed {h1}/{len(args.seeds)}, H2 성립 seed {h2}/{len(args.seeds)}")

    print("\nP1 응답(sampling은 첫 seed):")
    for name, by_seed in res.items():
        print(f"  {name:9s} {next(iter(by_seed.values()))['text0']!r}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({n: {s: {k: r[k] for k in ("rep4", "distinct2", "mean_logp")} for s, r in by_seed.items()}
                       for n, by_seed in res.items()}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
