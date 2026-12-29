"""8.4장의 데이터 셋과 tokenizer.

(가)  이 책 1~7부 57장의 원고(커밋 3e429bd). 분야 A: 1~6부가 train, 7부가 val.
(가′) 같은 커밋의 book/code 아래 .py 파일. 분야 B(사본을 지우고 나누는 일은 dedup_code.py).
(마1) roneneldan/TinyStories의 TinyStoriesV2-GPT4-valid.txt(revision 고정). E1의 재료.
(가)·(가′)는 저장소의 git 이력에서, (마1)은 Hugging Face 캐시에서 읽고 크기와 sha256을 대조한다.
셋 다 재료로만 쓴다: (가)·(가′)는 이 책 자신이고, (마1)은 GPT-4가 만든 합성 영어 이야기다.
"""
import hashlib
import os
import subprocess
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

COMMIT = "3e429bd"
BOOK_SHA256 = "82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e"
N_CHAPTERS = 57
CODE_SHA256 = "4e0ee4e2a8d7276a369346ff8aa45b6162e7c5c49c1c33fcd85a33b4c6f96274"   # 이어 붙인 .py 글(경로 순)
N_CODE = 154
TS_REPO = "roneneldan/TinyStories"
TS_REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TS_FILE = "TinyStoriesV2-GPT4-valid.txt"
TS_BYTES = 22_502_601
TS_SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
EOT = "<|endoftext|>"
VOCAB = 4096
HELP = ("git 이력에서 원고를 읽지 못했다. 이 코드는 git clone한 저장소 안에서만 돈다"
        "(GitHub의 ZIP 내려받기는 .git이 없어 돌지 않는다). shallow clone이면 "
        "`git fetch --unshallow`로 이력을 받은 뒤 다시 실행한다.")


def _git(*args):
    here = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"{HELP}\n(git {' '.join(args)}: {e})")


def _names(prefix):
    return sorted(_git("ls-tree", "-r", "--full-tree", "--name-only", COMMIT, prefix).decode("utf-8").split())


def book_chapters():
    """[(경로, 글)] — 커밋 3e429bd의 book/part01~part07 장 파일 57개, 경로 이름 순. sha256이 다르면 멈춘다."""
    names = [n for n in _names("book/") if len(p := n.split("/")) == 3 and p[1].startswith("part")
             and p[1][4:6] in ("01", "02", "03", "04", "05", "06", "07") and p[2].endswith(".md")]
    texts = [_git("show", f"{COMMIT}:{n}").decode("utf-8") for n in names]
    digest = hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()
    if len(texts) != N_CHAPTERS or digest != BOOK_SHA256:
        raise SystemExit(f"원고가 기록과 다르다: 장 {len(texts)}개, sha256 {digest}")
    return list(zip(names, texts))


def code_files():
    """[(경로, 글)] — 커밋 3e429bd의 book/code 아래 .py 파일 154개, 경로 이름 순. sha256이 다르면 멈춘다."""
    names = [n for n in _names("book/code") if n.endswith(".py")]
    texts = [_git("show", f"{COMMIT}:{n}").decode("utf-8") for n in names]
    digest = hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()
    if len(texts) != N_CODE or digest != CODE_SHA256:
        raise SystemExit(f"코드 파일이 기록과 다르다: 파일 {len(texts)}개, sha256 {digest}")
    return list(zip(names, texts))


def domain_a():
    """분야 A: (train 문서 목록, val 문서 목록) = (1~6부 장, 7부 장)."""
    pairs = book_chapters()
    return ([t for n, t in pairs if not n.startswith("book/part07")],
            [t for n, t in pairs if n.startswith("book/part07")])


def tinystories():
    """(train 이야기 목록, val 이야기 목록). <|endoftext|>로 나누고 끝 5%를 val로 둔다(이야기 순서 그대로)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # 캐시에 있으면 내려받지 않는다
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(TS_REPO, TS_FILE, repo_type="dataset", revision=TS_REV)
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != TS_BYTES or digest != TS_SHA256:
        raise SystemExit(f"{TS_FILE}이 기록과 다르다: {len(raw):,} byte, sha256 {digest}")
    stories = [s.strip() for s in raw.decode("utf-8").split(EOT)]
    stories = [s for s in stories if s]
    n_val = len(stories) // 20
    return stories[:-n_val], stories[-n_val:]


def train_bpe(texts, digits=False, vocab_size=VOCAB):
    """byte-level BPE(7.1장). special token은 <|endoftext|> 하나(id는 vocabulary 안). digits=True면 숫자를 한 자리씩 나눈다."""
    tok = Tokenizer(models.BPE())
    pre = [pre_tokenizers.ByteLevel(add_prefix_space=False)]
    if digits:
        pre.insert(0, pre_tokenizers.Digits(individual_digits=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence(pre)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=[EOT], show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    assert tok.get_vocab_size() == vocab_size, tok.get_vocab_size()
    return tok


def encode_docs(tok, docs):
    """문서마다 token id 뒤에 <|endoftext|> id를 붙여 이어 붙인 list."""
    eot = tok.token_to_id(EOT)
    out = []
    for e in tok.encode_batch(docs):
        out += e.ids + [eot]
    return out


def n_bytes(docs):
    return sum(len(d.encode("utf-8")) for d in docs)


if __name__ == "__main__":
    pairs = book_chapters()
    text = "".join(t for _, t in pairs)
    print(f"(가) {len(pairs)}장 {len(text):,}자 {len(text.encode('utf-8')):,} byte, sha256 {BOOK_SHA256[:12]}… 일치")
    code = code_files()
    print(f"(가′) .py {len(code)}개 {n_bytes([t for _, t in code]):,} byte, sha256 {CODE_SHA256[:12]}… 일치")
    tr, va = tinystories()
    print(f"(마1) {TS_BYTES:,} byte, sha256 {TS_SHA256[:12]}… 일치. 이야기 {len(tr) + len(va):,}편: "
          f"train {len(tr):,}편 {n_bytes(tr):,} byte, val {len(va):,}편 {n_bytes(va):,} byte")
