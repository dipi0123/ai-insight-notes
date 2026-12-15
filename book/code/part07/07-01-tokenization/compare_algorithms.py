"""같은 corpus·같은 pre-tokenizer로 BPE·WordPiece·Unigram을 vocabulary 4,000으로 학습해 비교한다.

pre-tokenizer는 Whitespace(띄어쓰기와 문장 부호에서 나눈다), special token은 [UNK] 하나다.
실제 vocabulary 크기가 셋 모두 4,000일 때만 corpus 전체의 token 수를 나란히 놓는다.
tokenizers의 WordPieceTrainer는 BPE의 쌍 빈도로 학습한 vocabulary를 WordPiece model로 옮긴다
(점수식 학습이 아니다). 학습한 tokenizer는 메모리에만 둔다.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402

from corpus import book_chapters  # noqa: E402

SIZE = 4000
WORDS = ["tokenization", "embeddings", "Transformer", "임베딩은", "학습률"]


def build(kind):
    if kind == "BPE":
        model = models.BPE(unk_token="[UNK]")
        trainer = trainers.BpeTrainer(vocab_size=SIZE, special_tokens=["[UNK]"], show_progress=False)
    elif kind == "WordPiece":
        model = models.WordPiece(unk_token="[UNK]")
        trainer = trainers.WordPieceTrainer(vocab_size=SIZE, special_tokens=["[UNK]"], show_progress=False)
    else:
        model = models.Unigram()
        trainer = trainers.UnigramTrainer(vocab_size=SIZE, special_tokens=["[UNK]"], unk_token="[UNK]",
                                          show_progress=False)
    tok = Tokenizer(model)
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok, trainer


def main():
    t0 = time.perf_counter()
    texts = book_chapters()
    toks = {}
    for kind in ["BPE", "WordPiece", "Unigram"]:
        tok, trainer = build(kind)
        tok.train_from_iterator(texts, trainer=trainer)
        toks[kind] = tok
    sizes = {k: t.get_vocab_size() for k, t in toks.items()}
    print("목표 vocabulary", SIZE, "실제", sizes)
    wp = toks["WordPiece"].get_vocab()
    inner = [t[2:] for t in wp if t.startswith("##")]                  # 단어 안쪽용 조각
    print("WordPiece: ##로 시작하는 token", len(inner),
          "/ 단어 첫머리 token", sum(not t.startswith("##") for t in wp))
    print("WordPiece: 같은 조각이 첫머리용으로도 있는 ## token", sum(t in wp for t in inner),
          "/ 그 가운데 글자 하나짜리", sum(len(t) == 1 and t in wp for t in inner),
          "/ 글자 하나짜리 ## token", sum(len(t) == 1 for t in inner))
    if all(v == SIZE for v in sizes.values()):
        for k, t in toks.items():
            n = sum(len(e.ids) for e in t.encode_batch(texts))
            unk = sum(e.tokens.count("[UNK]") for e in t.encode_batch(texts))
            print(f"{k:<9} corpus token 수 {n:,}, [UNK] {unk}")
    else:
        print("실제 크기가 다르므로 token 수를 비교하지 않는다")
    for w in WORDS:
        print(w, {k: t.encode(w).tokens for k, t in toks.items()})
    print(f"시간 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
