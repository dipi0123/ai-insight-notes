"""같은 뜻의 예문(직접 쓴 문장)을 두 tokenizer로 나눠 token 수를 센다.

1) SmolLM2-135M tokenizer
2) 이 책 5부 원고로 학습한 byte-level BPE(vocabulary 4,000, train_book.py와 같은 설정)
예문 몇 개의 결과이므로 언어 전체에 대한 주장이 아니다. --json 파일을 주면 그림용 값을 쓴다.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizers import pre_tokenizers  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from corpus import book_chapters  # noqa: E402
from train_book import REPO, REV, train  # noqa: E402

TEXTS = {
    "en": "The weather is nice today, so I will walk to the library.",
    "de": "Das Wetter ist heute schön, also gehe ich zu Fuß zur Bibliothek.",
    "ko": "오늘은 날씨가 좋아서 도서관까지 걸어갈 것이다.",
    "ja": "今日は天気が良いので、図書館まで歩いて行きます。",
    "zh": "今天天气很好，所以我要走路去图书馆。",
    "code": "for i in range(10):\n    print(i * i)",
    "num": "3.14159 2026 1234567890",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    smol = AutoTokenizer.from_pretrained(REPO, revision=REV)
    book = train(book_chapters(), 4000, pre_tokenizers.ByteLevel.alphabet())
    rows = []
    print("예문   글자  byte  SmolLM2  책 BPE 4,000")
    for name, text in TEXTS.items():
        n_smol = len(smol(text)["input_ids"])
        n_book = len(book.encode(text).ids)
        rows.append({"name": name, "chars": len(text), "bytes": len(text.encode("utf-8")),
                     "smollm2": n_smol, "book": n_book})
        print(f"{name:<5}{len(text):>5}{len(text.encode('utf-8')):>6}{n_smol:>9}{n_book:>13}")
    for word in ["도서관", " library"]:
        print(repr(word), "SmolLM2:", [smol.decode([i]) for i in smol(word)["input_ids"]],
              "책 BPE:", [book.decode([i]) for i in book.encode(word).ids])
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
