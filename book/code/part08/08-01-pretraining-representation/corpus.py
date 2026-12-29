"""8.1장의 글 데이터: 이 책 1~7부 57장의 원고를 커밋 3e429bd에서 읽는다.

새 데이터를 내려받지 않고, 저장소의 git 이력에 고정된 원고를 쓴다. 읽은 글의 sha256이
아래 값과 다르면 멈춘다. 기술 문서(한국어 본문에 영어 용어·코드·수식이 섞인 글)라서
일반 한국어·영어 글을 대표하지 않는다. 모델 성능 주장이 아니라 probe에 넣을 입력의
재료로만 쓴다.
"""
import hashlib
import subprocess
from pathlib import Path

COMMIT = "3e429bd"
PARTS = ("01", "02", "03", "04", "05", "06", "07")
N_CHAPTERS = 57
SHA256 = "82ddf5cb95d02934024477bae107d355ad9773b546af4e662049fb8243fc603e"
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
    """커밋 3e429bd의 1~7부 장 파일 경로(이름 순). book/partNN-…/NN-MM-….md만."""
    out = _git("ls-tree", "-r", "--full-tree", "--name-only", COMMIT, "book/").decode("utf-8")
    names = []
    for n in out.split():
        p = n.split("/")
        if len(p) == 3 and p[2].endswith(".md") and p[1][4:6] in PARTS and p[1].startswith("part"):
            names.append(n)
    return sorted(names)


def chapters():
    """(경로, 글)의 목록. 이어 붙인 글의 sha256이 기록과 다르면 멈춘다."""
    names = chapter_names()
    texts = [_git("show", f"{COMMIT}:{n}").decode("utf-8") for n in names]
    digest = hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()
    if len(texts) != N_CHAPTERS or digest != SHA256:
        raise SystemExit(f"corpus가 기록과 다르다: 장 {len(texts)}개, sha256 {digest}")
    return list(zip(names, texts))


def by_part():
    """부 번호('01'~'07')마다 그 부의 장 글 목록."""
    parts = {p: [] for p in PARTS}
    for name, text in chapters():
        parts[name.split("/")[1][4:6]].append(text)
    return parts


if __name__ == "__main__":
    pairs = chapters()
    text = "".join(t for _, t in pairs)
    print(len(pairs), "장", f"{len(text):,}", "자", f"{len(text.encode('utf-8')):,}", "byte")
    print("sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
    for p, texts in by_part().items():
        print(f"{p}부 {len(texts)}장 {sum(len(t) for t in texts):,}자")
