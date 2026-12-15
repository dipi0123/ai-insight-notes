"""7장의 글 데이터: 이 책 5부 아홉 장의 원고를 커밋 90c4cfc에서 읽는다.

새 데이터를 내려받지 않고, 저장소의 git 이력에 고정된 원고를 쓴다. 읽은 글의 sha256이
아래 값과 다르면 멈춘다. 기술 문서(한국어 본문에 영어 용어·코드·수식이 섞인 글)라서
일반 한국어·영어 글을 대표하지 않는다. 모델 성능 주장이 아니라 tokenizer 학습과
단위·window·위치 효과를 보이는 재료로만 쓴다.
"""
import hashlib
import subprocess
from pathlib import Path

COMMIT = "90c4cfc"
FOLDER = "book/part05-architectures/"
CHAPTER = "book/part05-architectures/05-04-embeddings-tokens.md"   # 한 장 corpus
SHA256 = "fdc336cd10bdc52806bab2a499577e3229dc9914272e9c3936b20bf9f0a55750"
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


def chapter_names():
    """커밋 90c4cfc의 5부 장 파일 경로(이름 순)."""
    out = _git("ls-tree", "--full-tree", "--name-only", COMMIT, FOLDER).decode("utf-8")
    return sorted(n for n in out.split() if n.endswith(".md"))


def read(name):
    """커밋 90c4cfc에 있는 파일 하나를 UTF-8 글로 읽는다."""
    return _git("show", f"{COMMIT}:{name}").decode("utf-8")


def book_chapters():
    """5부 아홉 장의 글 목록. 이어 붙인 byte의 sha256이 다르면 멈춘다."""
    texts = [read(n) for n in chapter_names()]
    digest = hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()
    if len(texts) != 9 or digest != SHA256:
        raise SystemExit(f"corpus가 기록과 다르다: 장 {len(texts)}개, sha256 {digest}")
    return texts


def book_text():
    """5부 아홉 장을 경로 이름 순으로 구분자 없이 이어 붙인 글."""
    return "".join(book_chapters())


if __name__ == "__main__":
    text = book_text()
    print(len(chapter_names()), "장", len(text), "자", len(text.encode("utf-8")), "byte")
    print("sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
