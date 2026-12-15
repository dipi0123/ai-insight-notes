"""7.4장 §4: BLEU와 ROUGE를 원 논문의 식대로 직접 구현하고 손 계산과 맞춘다.

BLEU(Papineni 등, 2002)
  p_n   corpus 전체에서 후보 문장마다 n-gram 횟수를 참조 하나에 나온 최대 횟수로 자른(clip) 합
        ÷ 후보 n-gram 총수
  BP    c > r이면 1, 아니면 exp(1 − r/c). c는 후보 corpus 총길이, r은 후보 문장마다 길이가 가장 가까운
        참조의 길이를 더한 값(이 코드는 두 참조가 똑같이 가까우면 짧은 쪽을 고른다)
  BLEU  BP · exp(Σ_n w_n log p_n), n = 1..n_max, n_max = 4, w_n = 1/n_max
문장 BLEU의 smoothing 1(Chen·Cherry, 2014): 맞은 n-gram 수가 0이면 그 자리에 ε을 넣는다. ε은 이 코드가 0.1로 정했다.
ROUGE(Lin, 2004)
  ROUGE-N  Σ_참조 Σ_gram min(후보 횟수, 참조 횟수) ÷ 참조 n-gram 총수(recall)
  ROUGE-L  LCS(최장 공통 부분열) 길이 l, 참조 길이 m, 후보 길이 n에서 R = l/m, P = l/n,
           F = (1 + β²) R P / (R + β² P). 여기서는 β = 1
글을 단어로 나누는 규칙(tokenization)은 두 가지를 둔다.
  space  공백으로만 나눈다(대소문자·문장부호를 그대로 둔다)
  word   소문자로 바꾸고 문장부호를 단어에서 떼어 낸다

python bleu_rouge.py
"""
import math
import re
from collections import Counter


def tokenize(text, rule="word"):
    if rule == "space":
        return text.split()
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]", text.lower())


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def corpus_bleu(cands, refs, n_max=4, rule="word", eps=None):
    """cands: 후보 문장 목록, refs: 문장마다 참조 문장 목록. (BLEU, [(맞은 수, 전체 수)], BP, c, r)."""
    num, den = [0] * n_max, [0] * n_max
    c = r = 0
    for cand, rs in zip(cands, refs):
        ct, rts = tokenize(cand, rule), [tokenize(x, rule) for x in rs]
        c += len(ct)
        r += min((len(x) for x in rts), key=lambda L: (abs(L - len(ct)), L))
        for n in range(1, n_max + 1):
            cg = ngrams(ct, n)
            best = Counter()
            for x in rts:
                best |= ngrams(x, n)                     # 참조마다의 횟수 가운데 최대
            num[n - 1] += sum(min(k, best[g]) for g, k in cg.items())
            den[n - 1] += sum(cg.values())
    bp = 1.0 if c > r else math.exp(1 - r / c)
    if eps is not None:                                  # smoothing 1
        num = [x if x > 0 else eps for x in num]
    if min(num) == 0:
        return 0.0, list(zip(num, den)), bp, c, r
    logs = sum(math.log(a / b) for a, b in zip(num, den)) / n_max
    return bp * math.exp(logs), list(zip(num, den)), bp, c, r


def rouge_n(cand, refs, n, rule="word"):
    cg = ngrams(tokenize(cand, rule), n)
    hit = tot = 0
    for x in refs:
        rg = ngrams(tokenize(x, rule), n)
        hit += sum(min(k, cg[g]) for g, k in rg.items())
        tot += sum(rg.values())
    return hit / tot


def lcs(a, b):
    row = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def rouge_l(cand, ref, beta=1.0, rule="word"):
    ct, rt = tokenize(cand, rule), tokenize(ref, rule)
    l = lcs(rt, ct)
    R, P = l / len(rt), l / len(ct)
    F = 0.0 if l == 0 else (1 + beta ** 2) * R * P / (R + beta ** 2 * P)
    return l, R, P, F


def show(name, result):
    bleu, pn, bp, c, r = result
    ps = ", ".join(f"{a:g}/{b}" for a, b in pn)
    print(f"  {name}: p_n [{ps}], c {c}, r {r}, BP {bp:.4f}, BLEU {bleu:.4f}")


def main():
    print("[1] clipping(Papineni 등 §2.1의 예 2)")
    refs = ["The cat is on the mat.", "There is a cat on the mat."]
    cand = "the the the the the the the"
    ct = tokenize(cand)
    plain = sum(1 for t in ct if any(t in tokenize(x) for x in refs)) / len(ct)
    print(f"  보통 unigram precision {plain:.4f}, modified unigram precision "
          f"{corpus_bleu([cand], [refs], n_max=1)[1][0]}")

    print("[2] 두 문장 corpus BLEU(n_max = 4)")
    cands = ["the cat sat on the mat", "there is a dog"]
    refs2 = [["the cat is on the mat"], ["there is a dog in the garden"]]
    show("corpus", corpus_bleu(cands, refs2))
    show("문장 1", corpus_bleu(cands[:1], refs2[:1]))
    show("문장 1, smoothing 1(ε = 0.1)", corpus_bleu(cands[:1], refs2[:1], eps=0.1))
    show("문장 2", corpus_bleu(cands[1:], refs2[1:]))
    show("corpus, n_max = 2", corpus_bleu(cands, refs2, n_max=2))

    print("[3] ROUGE-2와 ROUGE-L(Lin §3.1의 예)")
    ref = "police killed the gunman"
    for c in ["police kill the gunman", "the gunman kill police"]:
        l, R, P, F = rouge_l(c, ref)
        print(f"  {c!r}: ROUGE-1 {rouge_n(c, [ref], 1):.4f}, ROUGE-2 {rouge_n(c, [ref], 2):.4f}, "
              f"LCS {l}, ROUGE-L R {R:.4f} P {P:.4f} F {F:.4f}")

    print("[4] 단어로 나누는 규칙이 다르면")
    cands4 = ["The cat sat on the mat.", "It is raining, so take an umbrella with you."]
    refs4 = [["The cat was sitting on the mat."], ["It is raining so take an umbrella with you."]]
    for rule in ("space", "word"):
        print(f"  {rule}: {tokenize(cands4[1], rule)}")
        show(rule, corpus_bleu(cands4, refs4, rule=rule))

    print("[5] 뜻과 겹침")
    ref5 = "the movie was excellent"
    for c in ["the film was great", "the movie was not excellent"]:
        l, R, P, F = rouge_l(c, ref5)
        b2 = corpus_bleu([c], [[ref5]], n_max=2)[0]
        print(f"  {c!r}: ROUGE-1 {rouge_n(c, [ref5], 1):.4f}, ROUGE-L F {F:.4f}, BLEU(n_max = 2) {b2:.4f}")

    print("[6] 참조를 하나 더하면")
    c6 = "the film was great"
    for rs in (["the movie was excellent"], ["the movie was excellent", "the film was really great"]):
        b2 = corpus_bleu([c6], [rs], n_max=2)[0]
        print(f"  참조 {len(rs)}개: BLEU(n_max = 2) {b2:.4f}, ROUGE-1 {rouge_n(c6, rs, 1):.4f}")


if __name__ == "__main__":
    main()
