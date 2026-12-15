"""BPE를 직접 구현하고 tokenizers의 BpeTrainer와 merge 순서·encode 결과를 맞춘다.

글 하나(이 책 5.4장 원고, 커밋 90c4cfc)를 SmolLM2와 같은 pre-tokenizer로 나눈 뒤
1) 단어 빈도에서 merge를 직접 배우고 2) 같은 글로 BpeTrainer를 학습해 merge 목록을 비교한다.
3) 그 장의 모든 단어를 두 encode로 나눠 결과가 다른 단어 수를 센다.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402

from corpus import CHAPTER, read  # noqa: E402

N_MERGES = 200


def pre_tokenizer():
    """SmolLM2 tokenizer.json과 같은 pre-tokenizer: 숫자 한 자리씩 + ByteLevel."""
    return pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                    pre_tokenizers.ByteLevel(add_prefix_space=False)])


def word_counts(text):
    """pre-tokenize한 단어(ByteLevel 글자로 바뀐 문자열)마다 나온 횟수."""
    return Counter(w for w, _ in pre_tokenizer().pre_tokenize_str(text))


def byte_table():
    """GPT-2의 byte → 글자 표. 출력 가능한 byte는 같은 code point, 나머지는 256부터 차례로."""
    keep = [*range(ord("!"), ord("~") + 1), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    extra = [b for b in range(256) if b not in keep]
    return {**{b: chr(b) for b in keep}, **{b: chr(256 + i) for i, b in enumerate(extra)}}


def to_bytes(s):
    """ByteLevel 글자로 쓴 token을 원래 byte로 되돌린다."""
    back = {c: b for b, c in byte_table().items()}
    return bytes(back[c] for c in s)


def merge_pair(syms, a, b, new):
    """기호 열에서 (a, b)를 왼쪽부터 겹치지 않게 new로 바꾼다."""
    out, i = [], 0
    while i < len(syms):
        if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(syms[i])
            i += 1
    return out


def learn(counts, n_merges):
    """단어 빈도에서 merge를 n_merges개 배운다.

    기호 id는 BpeTrainer와 같게 매긴다: 처음 alphabet을 code point 순으로 0부터, 그다음
    merge 결과를 만든 순서로. 매 단계 쌍 빈도를 처음부터 다시 세고, 빈도가 가장 큰 쌍을
    고른다. 빈도가 같으면 (왼쪽 기호 id, 오른쪽 기호 id)가 작은 쌍을 고른다.
    """
    id2s = sorted({ch for w in counts for ch in w})
    s2id = {s: i for i, s in enumerate(id2s)}
    words = {w: [s2id[ch] for ch in w] for w in counts}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, syms in words.items():
            for a, b in zip(syms, syms[1:]):
                pairs[a, b] += counts[w]
        if not pairs:
            break
        (a, b), n = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        new = id2s[a] + id2s[b]
        if new not in s2id:
            s2id[new] = len(id2s)
            id2s.append(new)
        merges.append((id2s[a], id2s[b], n))
        for w in words:
            words[w] = merge_pair(words[w], a, b, s2id[new])
    return id2s[:len(set(ch for w in counts for ch in w))], merges


def encode(word, merges):
    """배운 merge를 배운 순서대로 적용한다: 남은 쌍 가운데 순위가 가장 앞선 쌍부터 합친다."""
    rank = {(a, b): r for r, (a, b, _) in enumerate(merges)}
    syms = list(word)
    while len(syms) > 1:
        pairs = [(rank.get(p, len(rank)), p) for p in zip(syms, syms[1:])]
        r, (a, b) = min(pairs)
        if r == len(rank):
            break
        syms = merge_pair(syms, a, b, a + b)
    return syms


def main():
    text = read(CHAPTER)
    counts = word_counts(text)
    alphabet, mine = learn(counts, N_MERGES)
    print(f"글: {CHAPTER} {len(text)}자, 단어 {sum(counts.values())}개(종류 {len(counts)}), alphabet {len(alphabet)}")

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizer()
    trainer = trainers.BpeTrainer(vocab_size=len(alphabet) + N_MERGES, show_progress=False)
    tok.train_from_iterator([text], trainer=trainer)
    lib = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
           for m in __import__("json").loads(tok.to_str())["model"]["merges"]]
    same = sum(x[:2] == y for x, y in zip(mine, lib))
    first = next((i for i, (x, y) in enumerate(zip(mine, lib)) if x[:2] != y), None)
    print(f"merge 수: 직접 {len(mine)}, BpeTrainer {len(lib)}, 순서까지 같은 자리 {same}, 첫 차이 {first}")
    print("처음 merge 6개(왼쪽 byte, 오른쪽 byte, 빈도):")
    for a, b, n in mine[:6]:
        print(" ", to_bytes(a), to_bytes(b), n, repr(to_bytes(a + b).decode("utf-8", "replace")))
    print("뒤 merge의 빈도가 바로 앞 merge보다 큰 곳:",
          sum(mine[i + 1][2] > mine[i][2] for i in range(len(mine) - 1)))

    diff = [w for w in counts if encode(w, mine) != [t.value for t in tok.model.tokenize(w)]]
    print(f"encode가 다른 단어: {len(diff)}개 / {len(counts)}개")
    for w in [" embedding", " tokenizer", " 학습한다"]:
        bl = "".join(byte_table()[b] for b in w.encode("utf-8"))
        print(repr(w), [to_bytes(t).decode("utf-8", "replace") for t in encode(bl, mine)])


if __name__ == "__main__":
    main()
