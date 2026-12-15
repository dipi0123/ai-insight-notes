"""7.3장 §2·§3: 손으로 지은 2단계 트리에서 greedy, beam search, 모든 열을 센 최댓값을 비교한다.

트리 1은 첫 token의 확률이 작은 쪽 열이 더 그럴듯한 예다. greedy는 놓치고 beam 폭 2는 찾는다.
트리 2는 beam 폭 2도 놓치는 예다. beam search도 가장 그럴듯한 열을 보장하지 않는다.
모델 없이 표준 라이브러리만 쓴다.
"""
import math

TREE1 = {(): {" nice": 0.5, " very": 0.4, " cold": 0.1},
         (" nice",): {".": 0.4, " and": 0.3, ",": 0.3},
         (" very",): {" nice": 0.9, " cold": 0.05, " warm": 0.05},
         (" cold",): {".": 0.6, " and": 0.2, ",": 0.2}}
TREE2 = {(): {"P": 0.4, "Q": 0.35, "R": 0.25},
         ("P",): {"a": 0.5, "b": 0.3, "c": 0.2},
         ("Q",): {"a": 0.6, "b": 0.3, "c": 0.1},
         ("R",): {"a": 1.0}}


def beam(tree, B, steps=2):
    """폭 B의 beam search. 매 step 열린 열마다 모든 다음 token을 붙이고 log 확률 합이 큰 B개를 남긴다. B = 1이면 greedy다."""
    beams = [((), 0.0)]
    for _ in range(steps):
        cand = [(seq + (w,), lp + math.log(p)) for seq, lp in beams for w, p in tree[seq].items()]
        cand.sort(key=lambda c: -c[1])                  # 정렬은 안정적이라 동점이면 먼저 붙인 쪽이 앞에 온다
        beams = cand[:B]
    return beams[0]


def exhaustive(tree, steps=2):
    seqs = [((), 0.0)]
    for _ in range(steps):
        seqs = [(seq + (w,), lp + math.log(p)) for seq, lp in seqs for w, p in tree[seq].items()]
    return max(seqs, key=lambda c: c[1]), len(seqs)


def main():
    for name, tree in (("트리 1", TREE1), ("트리 2", TREE2)):
        print(name)
        for label, (seq, lp) in (("greedy(B=1)", beam(tree, 1)), ("beam B=2", beam(tree, 2))):
            print(f"  {label:12s} {''.join(seq)!r:16s} 확률 {math.exp(lp):.3f}  log 확률 {lp:.3f}")
        (seq, lp), n = exhaustive(tree)
        print(f"  {'모든 열':12s} {''.join(seq)!r:16s} 확률 {math.exp(lp):.3f}  log 확률 {lp:.3f}  (센 열 {n}개)")
    print("트리 1의 모든 열:")
    for first, p1 in TREE1[()].items():
        for w, p2 in TREE1[(first,)].items():
            print(f"  {first + w!r:16s} {p1} x {p2} = {p1 * p2:.3f}")


if __name__ == "__main__":
    main()
