"""8.4장 §3 시연 2: 이 책 코드(커밋 3e429bd의 book/code/**/*.py)에서 실제 사본을 찾아 지우고 나눈다.

(1) 내용 sha256이 같은 파일을 하나로 줄인다(경로 이름 순으로 첫 파일을 남긴다).
(2) 남은 파일에 MinHash 128개·LSH band 16 × row 8을 걸고, 후보 쌍의 정확한 Jaccard가 0.7 이상이면 같은 묶음으로 잇는다.
(3) 묶음을 seed 5로 섞어 byte 75%가 찰 때까지 train, 나머지를 val로 둔다. 묶음을 쪼개지 않는다.
(4) train과 val 사이에 Jaccard 0.5 이상인 쌍이 없음을 단언한다.
같은 원리로 원고(가)에서 7부 문단이 1~6부에 그대로 있는지도 센다. split_code()는 mix_train.py와 tok_mix.py가 쓴다.
"""
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import book_chapters, code_files, n_bytes          # noqa: E402
from minhash import hash_params, jaccard, lsh_candidates, shingles, signature   # noqa: E402

NEAR, CROSS, TRAIN_FRAC = 0.7, 0.5, 0.75


def exact_dedup(files):
    """(남긴 파일 목록, {sha256: [경로…]} 가운데 사본이 있는 묶음)."""
    seen = {}
    for name, text in files:
        seen.setdefault(hashlib.sha256(text.encode("utf-8")).hexdigest(), []).append((name, text))
    kept = [group[0] for group in seen.values()]
    dups = {k: [n for n, _ in g] for k, g in seen.items() if len(g) > 1}
    return kept, dups


def near_groups(texts, bands=16, rows=8):
    """MinHash·LSH 후보 가운데 정확한 Jaccard ≥ NEAR인 쌍을 이은 묶음 목록과 (후보 수, 이은 쌍, shingle 집합)."""
    a, c = hash_params()
    shs = [shingles(t) for t in texts]
    sigs = [signature(s, a, c) for s in shs]
    cand = lsh_candidates(sigs, bands, rows)
    parent = list(range(len(texts)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linked = []
    for i, j in sorted(cand):
        if (s := jaccard(shs[i], shs[j])) >= NEAR:
            linked.append((i, j, s))
            parent[root(i)] = root(j)
    groups = {}
    for i in range(len(texts)):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values()), len(cand), linked, shs


def split_code(verbose=False):
    """분야 B: (train 글 목록, val 글 목록, 정보 dict)."""
    files = code_files()
    kept, dups = exact_dedup(files)
    texts = [t for _, t in kept]
    groups, n_cand, linked, shs = near_groups(texts)
    total = n_bytes(texts)
    order = np.random.default_rng(5).permutation(len(groups))
    tr, va, acc = [], [], 0
    for g in (groups[o] for o in order):
        if acc < TRAIN_FRAC * total:
            tr += g
            acc += n_bytes([texts[i] for i in g])
        else:
            va += g
    cross = [(i, j) for i in tr for j in va if jaccard(shs[i], shs[j]) >= CROSS]
    assert not cross, f"train-val 사이 Jaccard ≥ {CROSS} 쌍: {cross}"
    info = {"files": len(files), "bytes": n_bytes([t for _, t in files]), "dup_groups": dups,
            "removed": len(files) - len(kept), "kept": len(kept), "kept_bytes": total,
            "candidates": n_cand, "linked": linked, "groups": len(groups),
            "multi": sum(len(g) > 1 for g in groups), "names": [n for n, _ in kept], "shingles": shs,
            "train_idx": tr, "val_idx": va}
    return [texts[i] for i in tr], [texts[i] for i in va], info


def paragraphs(text):
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) >= 40]


def main():
    t0 = time.perf_counter()
    tr, va, info = split_code()
    print(f"(1) .py {info['files']}개 {info['bytes']:,} byte. 내용이 같은 묶음 {len(info['dup_groups'])}개에서 "
          f"사본 {info['removed']}개를 지워 {info['kept']}개 {info['kept_bytes']:,} byte")
    for names in sorted(info["dup_groups"].values(), key=lambda g: (-len(g), g[0])):
        print(f"    {len(names)}개: {Path(names[0]).name} ← " + ", ".join(n.split('/')[3][:5] for n in names))
    shs, names = info["shingles"], info["names"]
    allpairs = [(jaccard(shs[i], shs[j]), i, j) for i in range(len(shs)) for j in range(i + 1, len(shs))]
    top = sorted(allpairs, reverse=True)[:3]
    print(f"(2) LSH 후보 쌍 {info['candidates']}개, Jaccard ≥ {NEAR}로 이은 쌍 {len(info['linked'])}개, "
          f"여러 파일 묶음 {info['multi']}개. 모든 쌍 {len(allpairs):,}개 가운데 Jaccard 상위:")
    for s, i, j in top:
        print(f"    {s:.3f}  {names[i]}  {names[j]}")
    print(f"(3) train {len(tr)}개 {n_bytes(tr):,} byte, val {len(va)}개 {n_bytes(va):,} byte "
          f"(train byte 비율 {n_bytes(tr) / info['kept_bytes']:.3f})")
    print(f"(4) train-val 사이 Jaccard ≥ {CROSS} 쌍 0개(단언 통과)")
    pairs = book_chapters()
    a = [p for n, t in pairs if not n.startswith("book/part07") for p in paragraphs(t)]
    v = [p for n, t in pairs if n.startswith("book/part07") for p in paragraphs(t)]
    seen = set(a)
    same = [p for p in v if p in seen]
    share = sum(len(p.encode()) for p in same) / sum(len(p.encode()) for p in v)
    print(f"(가) 40자 이상 문단: 1~6부 {len(a):,}개, 7부 {len(v):,}개. 7부 문단 가운데 1~6부에 그대로 있는 것 "
          f"{len(same)}개(byte {share:.4f})")
    for p in same:
        print(f"    {p[:70]}")
    print(f"시간 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
