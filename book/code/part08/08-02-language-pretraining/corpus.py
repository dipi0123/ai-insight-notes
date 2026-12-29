"""8.2장의 글 데이터: 이 책 1~7부 57장의 원고(커밋 3e429bd)와 그 train 부분으로 학습한 BPE.

새 데이터를 내려받지 않고, 저장소의 git 이력에 고정된 원고를 쓴다. 읽은 글의 sha256이
아래 값과 다르면 멈춘다. 이어 붙인 글의 95% 지점 앞 문단 경계에서 train과 val로 나누고,
tokenizer는 train 부분으로만 학습한다. 기술 문서(한국어 본문에 영어 용어·코드·수식이 섞인 글)라서
일반 글을 대표하지 않는다. 두 objective를 같은 데이터로 비교하는 재료로만 쓴다.
"""
import hashlib
import subprocess
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

COMMIT = "3e429bd"
PARTS = ("01", "02", "03", "04", "05", "06", "07")
N_CHAPTERS = 57
SHA256 = "82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e"
VOCAB = 4096                                  # BPE vocabulary. [MASK] id는 그다음 번호 4096
HELP = ("git 이력에서 원고를 읽지 못했다. 이 코드는 git clone한 저장소 안에서만 돈다"
        "(GitHub의 ZIP 내려받기는 .git이 없어 돌지 않는다). shallow clone이면 "
        "`git fetch --unshallow`로 이력을 받은 뒤 다시 실행한다.")


def _git(*args):
    here = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(here), *args],
                              capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"{HELP}\n(git {' '.join(args)}: {e})")


def chapters():
    """(경로, 글)의 목록. 커밋 3e429bd의 book/partNN-…/NN-MM-….md를 이름 순으로. sha256이 다르면 멈춘다."""
    out = _git("ls-tree", "-r", "--full-tree", "--name-only", COMMIT, "book/").decode("utf-8")
    names = sorted(n for n in out.split()
                   if len(p := n.split("/")) == 3 and p[1].startswith("part") and p[1][4:6] in PARTS
                   and p[2].endswith(".md"))
    texts = [_git("show", f"{COMMIT}:{n}").decode("utf-8") for n in names]
    digest = hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()
    if len(texts) != N_CHAPTERS or digest != SHA256:
        raise SystemExit(f"corpus가 기록과 다르다: 장 {len(texts)}개, sha256 {digest}")
    return list(zip(names, texts))


def split(text, frac=0.95):
    """frac 지점 앞에서 가장 가까운 문단 경계("\\n\\n")에서 자른다. (train 글, val 글)."""
    cut = text.rfind("\n\n", 0, int(len(text) * frac))
    return text[:cut], text[cut:]


def train_tokenizer(text, vocab_size=VOCAB):
    """7.1장과 같은 pre-tokenizer(숫자 한 자리씩 + ByteLevel)로 byte-level BPE를 학습한다. 문단 단위로 넣는다."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(text.split("\n\n"), trainer=trainer)
    return tok


def load():
    """tokenizer, train token id (1차원 long tensor), val token id, 정보 dict."""
    pairs = chapters()
    text = "".join(t for _, t in pairs)
    train_text, val_text = split(text)
    tok = train_tokenizer(train_text)
    assert tok.get_vocab_size() == VOCAB, tok.get_vocab_size()
    tr = torch.tensor(tok.encode(train_text).ids, dtype=torch.long)
    va = torch.tensor(tok.encode(val_text).ids, dtype=torch.long)
    start, pos = len(train_text), 0                      # val이 시작하는 장
    for name, t in pairs:
        if pos + len(t) > start:
            break
        pos += len(t)
    info = {"chapters": len(pairs), "chars": len(text), "bytes": len(text.encode("utf-8")),
            "train_chars": len(train_text), "val_chars": len(val_text),
            "train_tokens": len(tr), "val_tokens": len(va), "val_starts_in": name,
            "bytes_per_token": len(train_text.encode("utf-8")) / len(tr)}
    return tok, tr, va, info


if __name__ == "__main__":
    t0 = time.perf_counter()
    tok, tr, va, info = load()
    print(f"{info['chapters']}장 {info['chars']:,}자 {info['bytes']:,} byte, sha256 {SHA256[:12]}… 일치")
    print(f"train {info['train_chars']:,}자 → {info['train_tokens']:,} token "
          f"({info['bytes_per_token']:.3f} byte/token), val {info['val_chars']:,}자 → {info['val_tokens']:,} token")
    print(f"val은 {info['val_starts_in']} 안에서 시작한다. vocabulary {tok.get_vocab_size():,}")
    print(f"시간 {time.perf_counter() - t0:.1f}초")
