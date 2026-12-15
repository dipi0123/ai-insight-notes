"""이 책 5부 원고로 byte-level BPE를 여러 vocabulary 크기로 학습하고 나뉘는 모양을 잰다.

1) vocabulary 300·1,000·4,000·16,000: corpus 전체의 token 수, byte/token, embedding parameter(V × 576)
2) 같은 corpus를 SmolLM2 tokenizer(tokenizer.json을 tokenizers로 그대로 읽은 것)로 나눈 token 수
3) 예문(한국어·영어)의 token 수
4) initial_alphabet 없이·있게 vocabulary 1,000으로 두 번 학습: 기본 byte 기호 수와 "a\\x04b"의 round trip

학습한 tokenizer는 메모리에만 두고 파일로 저장하지 않는다. --json 파일을 주면 그림용 값을 쓴다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from corpus import book_chapters  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
D = 576                                    # SmolLM2-135M의 embedding 차원(5.4장)
SIZES = [300, 1000, 4000, 16000]
EXAMPLES = {"ko": "오늘은 날씨가 좋아서 도서관까지 걸어갈 것이다.",
            "en": "The weather is nice today, so I will walk to the library."}


def train(texts, vocab_size, initial_alphabet):
    """SmolLM2와 같은 pre-tokenizer(숫자 한 자리씩 + ByteLevel)로 byte-level BPE를 학습한다."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=initial_alphabet,
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def count_tokens(tok, texts):
    return sum(len(e.ids) for e in tok.encode_batch(texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    t0 = time.perf_counter()
    texts = book_chapters()
    n_chars = sum(len(t) for t in texts)
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    print(f"corpus: 5부 {len(texts)}장, {n_chars:,}자, {n_bytes:,} byte, 서로 다른 byte "
          f"{len(set(b''.join(t.encode('utf-8') for t in texts)))}개")

    pre = train(texts[:1], 300, []).pre_tokenizer
    words = [w for t in texts for w, _ in pre.pre_tokenize_str(t)]
    print(f"pre-tokenize한 단어 {len(words):,}개(종류 {len(set(words)):,})")

    rows = []
    print("vocab_size  실제 크기  merge 수  token 수   byte/token  V×576       ko  en")
    for size in SIZES:
        tok = train(texts, size, pre_tokenizers.ByteLevel.alphabet())
        v = tok.get_vocab_size()
        n_merges = len(json.loads(tok.to_str())["model"]["merges"])
        n_tok = count_tokens(tok, texts)
        ex = {k: len(tok.encode(s).ids) for k, s in EXAMPLES.items()}
        rows.append({"vocab": v, "tokens": n_tok, "bytes_per_token": n_bytes / n_tok, "emb": v * D, **ex})
        print(f"{size:>10,}  {v:>9,}  {n_merges:>7,}  {n_tok:>8,}  {n_bytes / n_tok:>10.2f}  {v * D:>10,}  {ex['ko']:>3}  {ex['en']:>3}")

    from huggingface_hub import hf_hub_download
    # tokenizer.json을 tokenizers로 그대로 읽는다: §2.2의 네 단계(Digits + ByteLevel 등) 그대로다.
    smol = Tokenizer.from_file(hf_hub_download(REPO, "tokenizer.json", revision=REV))
    v_smol = smol.get_vocab_size()
    n_smol = count_tokens(smol, texts)
    ex = {k: len(smol.encode(s).ids) for k, s in EXAMPLES.items()}
    smol_row = {"vocab": v_smol, "tokens": n_smol, "bytes_per_token": n_bytes / n_smol,
                "emb": v_smol * D, **ex}
    print(f"SmolLM2     {v_smol:>9,}  {'-':>7}  {n_smol:>8,}  {n_bytes / n_smol:>10.2f}  "
          f"{v_smol * D:>10,}  {ex['ko']:>3}  {ex['en']:>3}")

    print("initial_alphabet(vocab_size 1,000):")
    for name, initial in [("없이", []), ("있게", pre_tokenizers.ByteLevel.alphabet())]:
        tok = train(texts, 1000, initial)
        base = [t for t in tok.get_vocab() if len(t) == 1]       # 글자 하나짜리 = 기본 byte 기호
        enc = tok.encode("a\x04b")
        print(f"  {name}: 기본 byte 기호 {len(base)}개, 'a\\x04b' → {enc.tokens} → "
              f"{tok.decode(enc.ids)!r}, round trip {tok.decode(enc.ids) == 'a\x04b'}")

    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows, "smollm2": smol_row, "D": D,
                                               "corpus_bytes": n_bytes}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print(f"시간 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
