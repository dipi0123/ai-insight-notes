"""8.4장 §3: shingle·Jaccard similarity·MinHash·LSH band와 시연 1.

shingle은 단어와 기호(정규식 \\w+|[^\\w\\s])로 나눈 단위 n개를 공백으로 이은 문자열이다(기본 n = 5).
MinHash는 hash 함수 h_i(x) = (a_i x + c_i) mod M(M = 2^31 - 1) k개마다 shingle 집합의 최솟값을 남긴 서명이다.
x는 shingle 문자열의 blake2b 앞 8 byte를 M으로 나눈 나머지다. LSH는 서명을 band b개 × row r개로 나눠
어느 band든 r개 값이 모두 같은 쌍을 후보로 둔다.

시연 1(python minhash.py): 1~6부 원고에서 단어 60개 이상인 문단 200개를 고르고, 단어를 무작위로 바꾼
사본(바꾸는 비율 2%·5%·10%·20%)을 만들어 MinHash 추정과 정확한 Jaccard, band 설정별 후보 비율을 잰다.
바꾼 비율마다 바뀐 단어에 든 단위의 몫과, 그 단위 하나당 원문에서 사라진 shingle 수(200문단을 모아 낸 값)도 센다.
서로 다른 문단 쌍도 같은 방식으로 재 거짓 후보를 센다. seed 5.
"""
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np

M = (1 << 31) - 1
WORD = re.compile(r"\w+|[^\w\s]")


def shingles(text, n=5):
    """단어·기호 n-gram의 집합. 단위가 n개보다 적으면 글 전체를 shingle 하나로 둔다."""
    w = WORD.findall(text)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b)


def hash_params(k=128, seed=5):
    """a는 1 이상 M 미만, c는 0 이상 M 미만의 정수 k개씩."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, M, k, dtype=np.int64), rng.integers(0, M, k, dtype=np.int64)


def signature(sh, a, c):
    """shingle 집합의 MinHash 서명 (k,). x < 2^31, a < 2^31이라 a·x + c가 int64 안에 든다."""
    x = np.array([int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % M
                  for s in sh], dtype=np.int64)
    return ((a[:, None] * x[None, :] + c[:, None]) % M).min(axis=1)


def estimate(s1, s2):
    """두 서명에서 값이 같은 자리의 비율 = Jaccard similarity의 추정."""
    return float((s1 == s2).mean())


def lsh_candidates(sigs, bands, rows):
    """서명 목록에서 어느 band든 rows개 값이 모두 같은 쌍 (i, j), i < j의 집합."""
    assert bands * rows == len(sigs[0])
    buckets = {}
    for i, s in enumerate(sigs):
        for j in range(bands):
            buckets.setdefault((j, s[j * rows:(j + 1) * rows].tobytes()), []).append(i)
    pairs = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pairs.add((members[x], members[y]))
    return pairs


def p_candidate(s, bands, rows):
    """Jaccard similarity s인 쌍이 후보가 될 확률 1 - (1 - s^rows)^bands."""
    return 1 - (1 - s ** rows) ** bands


def perturb(words, rate, vocab, rng):
    """단어 목록에서 rate 비율의 자리를 골라 vocab의 다른 단어로 바꾼다."""
    out = list(words)
    for i in rng.choice(len(words), size=max(1, round(rate * len(words))), replace=False):
        while (w := vocab[rng.integers(len(vocab))]) == out[i]:
            pass
        out[i] = w
    return out


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from corpus import book_chapters
    t0 = time.perf_counter()
    paras = [p for n, t in book_chapters() if not n.startswith("book/part07")
             for p in re.split(r"\n\s*\n", t) if len(p.split()) >= 60]
    rng = np.random.default_rng(5)
    base = [paras[i].split() for i in sorted(rng.choice(len(paras), 200, replace=False))]
    vocab = sorted({w for p in base for w in p})
    a, c = hash_params()
    print(f"문단 {len(paras):,}개 가운데 200개(단어 {min(map(len, base))}~{max(map(len, base))}개), "
          f"MinHash 128개, word·기호 5-gram")
    settings = ((32, 4), (16, 8), (8, 16))
    print("바꾼 비율 | 정확한 J 평균(최소~최대) | 추정 − J: 평균 절댓값, 최대 절댓값, 이론 표준편차 평균 | "
          + " | ".join(f"후보 {bb}×{r} 실측(이론)" for bb, r in settings))
    sig_base = [signature(shingles(" ".join(p)), a, c) for p in base]
    units = {}
    for rate in (0.02, 0.05, 0.10, 0.20):
        J, est, sigs2 = [], [], []
        n_all = n_changed = n_lost = 0                     # 단어·기호 단위 수, 바뀐 단어에 든 단위 수, 사라진 shingle 수
        for p, s1 in zip(base, sig_base):
            q = perturb(p, rate, vocab, rng)
            sh1, sh2 = shingles(" ".join(p)), shingles(" ".join(q))
            n_all += sum(len(WORD.findall(w)) for w in p)
            n_changed += sum(len(WORD.findall(w)) for w, v in zip(p, q) if w != v)
            n_lost += len(sh1 - sh2)
            s2 = signature(sh2, a, c)
            J.append(jaccard(sh1, sh2))
            est.append(estimate(s1, s2))
            sigs2.append(s2)
        J, est = np.array(J), np.array(est)
        err = np.abs(est - J)
        sd = np.sqrt(J * (1 - J) / 128).mean()
        cells = []
        for bb, r in settings:
            found = np.mean([bool(lsh_candidates([s1, s2], bb, r)) for s1, s2 in zip(sig_base, sigs2)])
            cells.append(f"{found:.3f}({np.mean([p_candidate(j, bb, r) for j in J]):.3f})")
        print(f"{rate:.2f} | {J.mean():.3f}({J.min():.3f}~{J.max():.3f}) | {err.mean():.3f}, {err.max():.3f}, {sd:.3f} | "
              + " | ".join(cells))
        units[rate] = (n_changed / n_all, n_lost / n_changed)
    print("바뀐 단어에 든 단위의 몫, 그 단위 하나당 원문에서 사라진 shingle(200문단을 모은 값): "
          + "; ".join(f"{r:.2f} {s:.4f}, {l:.2f}개" for r, (s, l) in units.items()))
    shs = [shingles(" ".join(p)) for p in base]
    cross = [jaccard(shs[i], shs[j]) for i in range(200) for j in range(i + 1, 200)]
    false = [len(lsh_candidates(sig_base, bb, r)) for bb, r in settings]
    print(f"서로 다른 문단 {len(cross):,}쌍: 정확한 J 최대 {max(cross):.3f}, 후보가 된 쌍 "
          + ", ".join(f"{bb}×{r} {f}개" for (bb, r), f in zip(settings, false)))
    print(f"시간 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
