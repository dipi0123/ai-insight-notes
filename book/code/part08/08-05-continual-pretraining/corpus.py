"""8.5장의 글 두 가지를 읽고 기록과 대조한다.

원고         이 책 1~7부 57장(커밋 3e429bd). 새 분야: 1~6부가 학습, 7부가 평가.
TinyStories  roneneldan/TinyStories의 TinyStoriesV2-GPT4-valid.txt(revision 고정). replay 원천과 원래 분야 proxy (b).
원고는 저장소의 git 이력에서, TinyStories는 Hugging Face 캐시에서 읽고 크기와 sha256을 대조한다.
TinyStories는 GPT-4가 만든 합성 영어 이야기다.
"""
import hashlib
import os
import subprocess
from pathlib import Path

COMMIT = "3e429bd"
BOOK_SHA256 = "82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e"
N_CHAPTERS = 57
TS_REPO = "roneneldan/TinyStories"
TS_REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
TS_FILE = "TinyStoriesV2-GPT4-valid.txt"
TS_BYTES = 22_502_601
TS_SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
EOT = "<|endoftext|>"
HELP = ("git 이력에서 원고를 읽지 못했다. 이 코드는 git clone한 저장소 안에서만 돈다"
        "(GitHub의 ZIP 내려받기는 .git이 없어 돌지 않는다). shallow clone이면 "
        "`git fetch --unshallow`로 이력을 받은 뒤 다시 실행한다.")


def _git(*args):
    here = Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"{HELP}\n(git {' '.join(args)}: {e})")


def book_chapters():
    """[(경로, 글)] — 커밋 3e429bd의 book/part01~part07 장 파일 57개, 경로 이름 순. sha256이 다르면 멈춘다."""
    out = _git("ls-tree", "-r", "--full-tree", "--name-only", COMMIT, "book/").decode("utf-8").split()
    names = sorted(n for n in out if len(p := n.split("/")) == 3 and p[1].startswith("part")
                   and p[1][4:6] in ("01", "02", "03", "04", "05", "06", "07") and p[2].endswith(".md"))
    texts = [_git("show", f"{COMMIT}:{n}").decode("utf-8") for n in names]
    digest = hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()
    if len(texts) != N_CHAPTERS or digest != BOOK_SHA256:
        raise SystemExit(f"원고가 기록과 다르다: 장 {len(texts)}개, sha256 {digest}")
    return list(zip(names, texts))


def new_domain():
    """(학습 장 목록, 평가 장 목록) = (1~6부 52장, 7부 5장)."""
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


if __name__ == "__main__":
    tr, va = new_domain()
    print(f"원고: 1~6부 {len(tr)}장, 7부 {len(va)}장, sha256 {BOOK_SHA256[:12]}… 일치")
    ts_tr, ts_va = tinystories()
    print(f"TinyStories: {TS_BYTES:,} byte, sha256 {TS_SHA256[:12]}… 일치. 이야기 train {len(ts_tr):,}편, val {len(ts_va):,}편")
