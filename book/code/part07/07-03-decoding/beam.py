"""7.3장 §3: 직접 짠 beam search를 transformers의 num_beams와 대조하고, greedy와 beam 4의 응답 log 확률을 비교한다.

직접 구현: 매 step 열린 beam마다 마지막 위치 logits에 log_softmax를 걸고 누적 점수를 더해,
beam 수 × V개 후보에서 점수가 큰 beam 수만큼 남긴다. 새 token이 정한 수가 될 때까지 EOS를 막는다
(min_new_tokens = max_new_tokens). 그래서 모든 열의 길이가 같고, length_penalty는 순서를 바꾸지 않는다.
대조: generate(num_beams=4, early_stopping="never", length_penalty=0.0)(표준 beam search 설정)와
기본 설정(early_stopping=False, length_penalty=1.0)의 열과 sequences_scores.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
EOS = 0
PROMPTS = ["The capital of France is", "Once upon a time, there was a little",
           "The best way to learn a new language is", "In the morning, I usually",
           "Scientists have discovered that"]
N_NEW, B = 20, 4


@torch.no_grad()
def my_beam(model, ids, B, n_new, track=None):
    """track에 열을 주면, 그 열의 앞부분이 beam에서 처음 빠진 step(1부터)도 돌려준다."""
    seqs, scores, dropped = ids, torch.zeros(1), None       # 처음에는 prompt 하나뿐이다
    for step in range(1, n_new + 1):
        logp = torch.log_softmax(model(seqs).logits[:, -1].float(), dim=-1)   # (열린 beam 수, V)
        logp[:, EOS] = float("-inf")                        # 새 token이 n_new개가 될 때까지 EOS를 막는다
        cand = (scores[:, None] + logp).reshape(-1)         # 후보 (열린 beam 수 × V)
        top = cand.topk(B)
        beam, nxt = top.indices // logp.size(1), top.indices % logp.size(1)
        seqs = torch.cat([seqs[beam], nxt[:, None]], dim=1)
        scores = top.values
        if track is not None and dropped is None:
            if not (seqs == track[:seqs.size(1)]).all(dim=1).any():
                dropped = step
    return seqs[0], scores[0].item(), dropped               # 점수가 가장 큰 열


@torch.no_grad()
def response_logprob(model, ids, seq):
    """prompt를 조건으로 응답 token의 log p_θ만 더한다(EOS를 막지 않은 원래 분포)."""
    T0 = ids.size(1)
    logp = torch.log_softmax(model(seq[None]).logits[0, T0 - 1:-1].float(), dim=-1)
    return logp.gather(-1, seq[T0:, None]).sum().item()


def rep(seq, n):
    grams = [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]
    return 1 - len(set(grams)) / len(grams)


@torch.no_grad()
def main():
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, 새 token {N_NEW}개, beam {B}")
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    common = dict(do_sample=False, min_new_tokens=N_NEW, max_new_tokens=N_NEW)
    for text in PROMPTS:
        ids = tok(text, return_tensors="pt")["input_ids"]
        T0 = ids.size(1)
        greedy = model.generate(ids, **common)[0]
        mine, mine_score, dropped = my_beam(model, ids, B, N_NEW, track=greedy)
        canon = model.generate(ids, num_beams=B, early_stopping="never", length_penalty=0.0,
                               return_dict_in_generate=True, output_scores=True, **common)
        default = model.generate(ids, num_beams=B, return_dict_in_generate=True, output_scores=True, **common)
        print(f"{text!r} (prompt {T0} token), greedy 열이 beam에서 빠진 step: {dropped}")
        print(f"  직접 beam 대 표준 설정: 열 같음 {torch.equal(mine, canon.sequences[0])}, "
              f"점수 {mine_score:.4f} 대 {canon.sequences_scores[0].item():.4f}")
        print(f"  직접 beam 대 기본 설정: 열 같음 {torch.equal(mine, default.sequences[0])}, "
              f"sequences_scores {default.sequences_scores[0].item():.4f} = 합/{N_NEW} {mine_score / N_NEW:.4f}")
        for name, seq in (("greedy", greedy), (f"beam {B}", mine)):
            lp = response_logprob(model, ids, seq)
            print(f"  {name:7s} log p(y|x) {lp:8.3f}  token당 {lp / N_NEW:6.3f}  rep-4 {rep(seq[T0:].tolist(), 4):.3f}"
                  f"  {tok.decode(seq[T0:])!r}")


if __name__ == "__main__":
    main()
