"""8.4장 §2: Gopher의 quality filter 규칙 7개를 이 책 원고(가)에 걸어 무엇이 걸리는지 본다.

규칙의 문턱은 Rae 등(2021) 부록 A.1.1의 값이다. 단어는 공백으로 나눈 조각이고, 「알파벳 문자」는
Python의 str.isalpha(한글도 참)로 본다. 원 규칙은 문서 하나에 건다. 여기서는 원고를 문서(장 57개)와
문단(빈 줄로 나눈 40자 이상 조각)에 각각 걸어 규칙마다 걸리는 수와 예를 센다. 원고가 나쁜 글이라는
판정이 아니다. 영어 웹 문서에 맞춰 정한 규칙이 다른 언어·형식의 글에서 무엇을 거르는지 보는 재료다.
"""
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpus import book_chapters                                # noqa: E402

STOP = {"the", "be", "to", "of", "and", "that", "have", "with"}
RULES = ("단어 수 50~100,000 밖", "평균 단어 길이 3~10 밖", "#·말줄임표 ÷ 단어 > 0.1",
         "bullet로 시작하는 줄 > 90%", "말줄임표로 끝나는 줄 > 30%", "알파벳 문자가 있는 단어 < 80%",
         "stop word 둘 미만")


def gopher_flags(text):
    """걸린 규칙 이름의 목록(빈 목록이면 통과)."""
    words = text.split()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    n = max(1, len(words))
    flags = []
    if not 50 <= len(words) <= 100_000:
        flags.append(RULES[0])
    if not 3 <= sum(map(len, words)) / n <= 10:
        flags.append(RULES[1])
    if (text.count("#") + text.count("...") + text.count("…")) / n > 0.1:
        flags.append(RULES[2])
    if lines and sum(ln.lstrip().startswith(("•", "-", "*")) for ln in lines) / len(lines) > 0.9:
        flags.append(RULES[3])
    if lines and sum(ln.rstrip().endswith(("...", "…")) for ln in lines) / len(lines) > 0.3:
        flags.append(RULES[4])
    if sum(any(c.isalpha() for c in w) for w in words) / n < 0.8:
        flags.append(RULES[5])
    if len(stop_words(text)) < 2:
        flags.append(RULES[6])
    return flags


def report(name, units):
    flagged = [gopher_flags(u) for u in units]
    print(f"{name} {len(units):,}개: 하나라도 걸림 {sum(map(bool, flagged)):,}개, "
          f"stop word 규칙만 빼면 걸림 {sum(bool(set(f) - {RULES[6]}) for f in flagged):,}개")
    for r in RULES:
        hits = [u for u, f in zip(units, flagged) if r in f]
        ex = re.sub(r"\s+", " ", hits[0])[:60] if hits else ""
        print(f"    {r}: {len(hits):,}개" + (f"  예: {ex}" if ex else ""))


def stop_words(text):
    """글에 나온 stop word의 집합. 단어 앞뒤의 구두점·괄호·따옴표는 뗀다."""
    return STOP & {w.lower().strip(".,;:!?\"'()") for w in text.split()}


def main():
    t0 = time.perf_counter()
    pairs = book_chapters()
    report("장(문서)", [t for _, t in pairs])
    found = [stop_words(t) for _, t in pairs]
    seen = Counter(w for f in found if len(f) >= 2 for w in f)
    print(f"    stop word 규칙을 통과한 {sum(len(f) >= 2 for f in found)}장에서 찾은 stop word(장 수): "
          + ", ".join(f"{w} {c}" for w, c in seen.most_common()))
    prose = [stop_words(re.sub(r"`[^`]*`", " ", re.sub(r"```.*?```", " ", t, flags=re.S))) for _, t in pairs]
    print(f"    코드 블록과 inline code를 지우고 다시 세면 통과 {sum(len(f) >= 2 for f in prose)}장")
    paras = [p for _, t in pairs for p in re.split(r"\n\s*\n", t) if len(p.strip()) >= 40]
    report("문단", paras)
    print(f"시간 {time.perf_counter() - t0:.1f}초")


if __name__ == "__main__":
    main()
