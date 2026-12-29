"""8.4장 §6: tokenizer를 학습하는 글의 혼합이 분야별 token 수를 바꾸는지 잰다.

A train(1~6부 원고) 전부에 B train(사본을 지운 책 코드)을 c번 더한 글로 BPE 4,096을 따로 학습하고,
A val·B val의 byte/token과 A train·B train의 token 수를 잰다. c = 1은 E2(mix_train.py)의 tokenizer와 같은 글이다.
B의 byte 비율 q = c·(B byte) / (A byte + c·(B byte)).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import domain_a, n_bytes, train_bpe          # noqa: E402
from dedup_code import split_code                          # noqa: E402


def n_tokens(tok, docs):
    return sum(len(e.ids) for e in tok.encode_batch(docs))


def main():
    a_tr, a_va = domain_a()
    b_tr, b_va, _ = split_code()
    ab, bb = n_bytes(a_tr), n_bytes(b_tr)
    print(f"A train {ab:,} byte, B train {bb:,} byte")
    print("c | q | A val byte/token | B val byte/token | A train token | B train token | A train + B train 가운데 B token 비율")
    for c in (0, 1, 2, 6):
        t0 = time.perf_counter()
        tok = train_bpe(a_tr + b_tr * c, digits=True)
        na, nb = n_tokens(tok, a_tr), n_tokens(tok, b_tr)
        print(f"{c} | {c * bb / (ab + c * bb):.3f} | {n_bytes(a_va) / n_tokens(tok, a_va):.3f} | "
              f"{n_bytes(b_va) / n_tokens(tok, b_va):.3f} | {na:,} | {nb:,} | {nb / (na + nb):.3f}")
        print(f"  시간 c {c}: {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
