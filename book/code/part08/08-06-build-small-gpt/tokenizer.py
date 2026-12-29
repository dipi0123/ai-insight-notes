"""8.6장의 tokenizer: train 이야기로 학습한 byte-level BPE(vocabulary 4,096, special token 넷 포함).

special token은 이 순서로 id 0~3을 받는다. <|endoftext|>는 이야기 끝에 붙이고,
<|user|>·<|assistant|>·<|pad|>는 9.8장이 지시 형식에 쓰도록 미리 비워 둔 자리다(pre-training 글에는 나오지 않는다).
이 이름과 id는 9.8장·10.6장·14.3장이 그대로 쓰므로 바꾸지 않는다.
"""
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import split, stories                                         # noqa: E402

VOCAB = 4096
SPECIALS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|pad|>"]
EOT_ID, USER_ID, ASSISTANT_ID, PAD_ID = 0, 1, 2, 3
RESERVED = (USER_ID, ASSISTANT_ID, PAD_ID)


def train_tokenizer(texts, vocab_size=VOCAB):
    """7.1장·8.2장과 같은 pre-tokenizer(숫자 한 자리씩 + ByteLevel). 이야기 하나를 항목 하나로 넣는다."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    assert tok.get_vocab_size() == vocab_size, tok.get_vocab_size()
    assert [tok.token_to_id(s) for s in SPECIALS] == [EOT_ID, USER_ID, ASSISTANT_ID, PAD_ID]
    return tok


def encode(tok, texts):
    """이야기마다 [token…, <|endoftext|>]를 이어 붙인 1차원 long tensor."""
    ids = []
    for e in tok.encode_batch(texts):
        ids += e.ids + [EOT_ID]
    return torch.tensor(ids, dtype=torch.long)


def prepare(tokenizer_path=None):
    """(tokenizer, train token 열, val token 열, 정보). tokenizer_path가 있으면 학습하지 않고 그 파일을 읽는다."""
    t0 = time.perf_counter()
    train, val = split(stories())
    tok = Tokenizer.from_file(str(tokenizer_path)) if tokenizer_path else train_tokenizer(train)
    t_tok = time.perf_counter() - t0
    tr, va = encode(tok, train), encode(tok, val)
    info = {"train_stories": len(train), "val_stories": len(val),
            "train_bytes": sum(len(s.encode("utf-8")) for s in train),
            "train_tokens": len(tr), "val_tokens": len(va), "sec_tokenizer": t_tok,
            "sec_total": time.perf_counter() - t0}
    info["bytes_per_token"] = info["train_bytes"] / (len(tr) - len(train))   # <|endoftext|>는 세지 않는다
    return tok, tr, va, info


if __name__ == "__main__":
    tok, tr, va, info = prepare()
    print(f"vocabulary {tok.get_vocab_size():,}, special token "
          + ", ".join(f"{s}={tok.token_to_id(s)}" for s in SPECIALS))
    print(f"train {info['train_stories']:,}편 → {info['train_tokens']:,} token "
          f"({info['bytes_per_token']:.3f} byte/token), val {info['val_stories']:,}편 → {info['val_tokens']:,} token")
    used = torch.bincount(tr, minlength=VOCAB)
    print(f"train에 나오는 예약 token 수: " + ", ".join(f"{SPECIALS[i]} {int(used[i])}" for i in RESERVED))
    print(f"시간: 데이터 읽기와 tokenizer 학습 {info['sec_tokenizer']:.1f}초, 전체 {info['sec_total']:.1f}초")
