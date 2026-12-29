"""8.6장의 글 데이터: TinyStories의 TinyStoriesV2-GPT4-valid.txt 한 파일을 이야기 단위로 나눈다.

Hugging Face Hub에서 revision을 고정해 받고, 크기와 sha256이 아래 값과 다르면 멈춘다.
이 책은 데이터를 다시 배포하지 않고 받는 코드만 둔다. 라이선스는 CDLA-Sharing-1.0(데이터 카드).
원 dataset의 validation 파일을 이 책의 train·val로 다시 나눠 쓰므로 원 논문의 수치와 비교하지 않는다.
"""
import hashlib
import time

REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
FILE = "TinyStoriesV2-GPT4-valid.txt"
SIZE = 22_502_601
SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
EOT = "<|endoftext|>"                             # 파일 안에서 이야기 사이에 들어 있는 경계 글자


def download():
    """캐시에 있으면 캐시를, 없으면 Hub에서 받는다. 받은 파일의 경로."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION)


def stories():
    """이야기 글의 목록(파일 순서). 크기·sha256을 대조하고, 경계로 나눠 앞뒤 공백을 벗기고 빈 것을 뺀다."""
    raw = open(download(), "rb").read()
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != SIZE or digest != SHA256:
        raise SystemExit(f"{FILE}이 기록과 다르다: {len(raw):,} byte, sha256 {digest}")
    return [s.strip() for s in raw.decode("utf-8").split(EOT) if s.strip()]


def split(items, frac=0.05):
    """순서 그대로 끝 frac을 val로. (train 이야기, val 이야기)."""
    n_val = int(len(items) * frac)
    return items[:len(items) - n_val], items[len(items) - n_val:]


if __name__ == "__main__":
    t0 = time.perf_counter()
    all_ = stories()
    train, val = split(all_)
    nbytes = lambda xs: sum(len(s.encode("utf-8")) for s in xs)   # noqa: E731
    print(f"{FILE} {SIZE:,} byte, sha256 {SHA256[:12]}… 일치, 이야기 {len(all_):,}편")
    print(f"train {len(train):,}편 {nbytes(train):,} byte, val {len(val):,}편 {nbytes(val):,} byte")
    print(f"시간 {time.perf_counter() - t0:.1f}초")
