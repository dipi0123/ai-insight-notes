"""7.4장 §5: 객관식 채점 규칙이 정답률을 어떻게 바꾸나.

직접 쓴 영어 객관식 30문항(선택지 4개, 아래 QUESTIONS)이다. 벤치마크가 아니다.
채점 규칙의 효과를 보이려고 정답 선택지의 길이를 일부러 섞었다.
  S 10문항  정답이 글자 수로 가장 짧은 선택지
  L 10문항  정답이 글자 수로 가장 긴 선택지
  M 10문항  정답이 가장 짧지도 가장 길지도 않은 선택지
입력은 lm-evaluation-harness v0.4.13의 multiple_choice와 같은 꼴로 만든다.
  문맥 "Question: {질문}\nAnswer:", 선택지마다 이어 붙일 글 " " + 선택지(target_delimiter 공백 한 칸)
선택지마다 이어 붙인 token의 log 확률 합 ll을 구하고, 세 규칙으로 답을 고른다.
  합          argmax ll                       (lm-eval의 acc)
  token 평균  argmax ll / 선택지 token 수
  글자 평균   argmax ll / len(선택지)           (lm-eval v0.4.13의 acc_norm. 구분 공백은 세지 않는다.
                                                 이 문항은 모두 ASCII라 글자 수와 byte 수가 같다)
exact match는 정답 선택지의 token마다 그 자리의 argmax token과 같은지(greedy로 그대로 나오는지)다.
규칙 쌍마다 답이 바뀐 문항 수와, 문항을 복원 추출해 두 규칙을 같은 표본으로 비교한 paired bootstrap
(seed 5, 1,000번)의 정답률 차이 95% 구간을 낸다.
가설(실행 전에 정함): H4 L 10문항에서 합의 정답률이 글자 평균보다 낮고, S 10문항에서는 글자 평균 이상이다.

python multiple_choice.py [--json 파일]
"""
import argparse
import json
import resource

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
# (질문, 선택지 넷, 정답 번호). 모두 직접 쓴 문항이다.
QUESTIONS = [
    # S: 정답이 가장 짧다
    ("What color is the sky on a clear day?", ["a deep shade of green", "blue", "bright orange with purple stripes", "completely black at noon"], 1),
    ("How many legs does a spider have?", ["six, like most insects do", "twelve long and thin legs", "eight", "exactly four on each side and two more"], 2),
    ("What is the capital of France?", ["the city of Berlin in the north", "Madrid, near the coast", "Rome, on the river", "Paris"], 3),
    ("What do bees make?", ["honey", "small wooden houses for birds", "silk threads for clothing", "milk for their young"], 0),
    ("Which animal says moo?", ["a small gray mouse in the field", "a cow", "a duck on the pond", "a horse running fast"], 1),
    ("What is frozen water called?", ["warm steam from a kettle", "salt crystals from the sea", "ice", "liquid rain in the summer"], 2),
    ("How many days are in a week?", ["twelve days with two weekends", "five working days only", "thirty days in each week", "seven"], 3),
    ("What do we use to see?", ["eyes", "our ears and the nose together", "the fingers on both hands", "the teeth inside the mouth"], 0),
    ("Which planet do we live on?", ["the red planet called Mars", "Earth", "Jupiter, the largest planet", "the planet Venus near the Sun"], 1),
    ("What is the opposite of hot?", ["very warm and sunny weather", "boiling like water in a pot", "cold", "bright and loud"], 2),
    # L: 정답이 가장 길다
    ("Why do people use umbrellas?", ["to eat", "to sing", "to swim", "to stay dry when it rains outside"], 3),
    ("What does a doctor do?", ["helps sick people feel better and get healthy", "flies planes", "bakes bread", "sells cars"], 0),
    ("Why do plants need sunlight?", ["to sleep", "to make their own food through photosynthesis", "to walk", "to talk"], 1),
    ("What happens to ice when it gets warm?", ["it sings", "it grows", "it melts and turns into liquid water", "it flies"], 2),
    ("Why do we brush our teeth?", ["to grow taller", "to see", "to run", "to keep them clean and prevent cavities"], 3),
    ("What is a library?", ["a place where people can borrow and read books", "a fruit", "a car", "a song"], 0),
    ("How do fish breathe underwater?", ["with lungs", "they take oxygen from the water with their gills", "they don't", "with legs"], 1),
    ("Why does the Moon shine at night?", ["it burns", "it is hot", "it reflects light that comes from the Sun", "fire"], 2),
    ("What does a thermometer measure?", ["weight", "time", "speed", "how hot or cold something is, its temperature"], 3),
    ("Why do birds fly south in winter?", ["to find warmer weather and more food to eat", "to rest", "to hide", "to sing"], 0),
    # M: 정답이 가장 짧지도 길지도 않다
    ("Which of these is a fruit?", ["a hammer", "a banana", "a chair", "a bicycle"], 1),
    ("Which animal can fly?", ["a dog", "an elephant", "an eagle", "a turtle"], 2),
    ("What do you drink when you are thirsty?", ["sand", "stones", "paper", "water"], 3),
    ("Which is the largest number?", ["a million", "seven", "eleven", "twenty-three"], 0),
    ("What do you use to write on paper?", ["a spoon", "a pencil", "a blanket", "a cup"], 1),
    ("Where do fish live?", ["in the sky", "in trees", "in water", "in fire"], 2),
    ("Which shape has three sides?", ["a circle", "a square", "a rectangle", "a triangle"], 3),
    ("What do you wear on your feet?", ["shoes", "hats", "gloves", "scarves"], 0),
    ("Which is a color?", ["loud", "green", "heavy", "quickly"], 1),
    ("What do you call a baby cat?", ["a puppy", "a calf", "a kitten", "a duckling"], 2),
]
GROUPS = ["S"] * 10 + ["L"] * 10 + ["M"] * 10
RULES = ["합", "token 평균", "글자 평균"]


def check_groups():
    for (q, ch, a), g in zip(QUESTIONS, GROUPS):
        n = [len(c) for c in ch]
        ok = {"S": n[a] < min(n[:a] + n[a + 1:]), "L": n[a] > max(n[:a] + n[a + 1:]),
              "M": min(n) < n[a] < max(n)}[g]
        if not ok or not all(c.isascii() for c in ch):
            raise SystemExit(f"문항 갈래가 맞지 않다: {q}")


@torch.no_grad()
def score(model, tok, question, choice):
    """(log 확률 합, 선택지 token 수, 정답 token이 모두 그 자리의 argmax인가)."""
    ctx = tok(f"Question: {question}\nAnswer:")["input_ids"]
    cont = tok(" " + choice)["input_ids"]
    x = torch.tensor([ctx + cont])
    logp = torch.log_softmax(model(x).logits[0, len(ctx) - 1:-1].double(), dim=-1)   # 선택지 token을 맞히는 위치
    y = torch.tensor(cont)
    ll = logp.gather(-1, y[:, None])[:, 0].sum().item()
    return ll, len(cont), bool((logp.argmax(-1) == y).all())


def paired_bootstrap(ca, cb, seed=5, n=1000):
    """두 규칙의 문항별 정답 여부(0·1)를 같은 index로 다시 뽑아 정답률 차이 b − a의 분포를 만든다."""
    idx = np.random.default_rng(seed).integers(0, len(ca), size=(n, len(ca)))
    diff = cb[idx].mean(axis=1) - ca[idx].mean(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(lo), float(hi), float((diff > 0).mean()), float((diff < 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    check_groups()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    pred = {r: [] for r in RULES}
    em = []
    print("번호 갈래 | 정답 | 합 token평균 글자평균 | exact match | 선택지마다 (ll, token 수)")
    for i, ((q, ch, a), g) in enumerate(zip(QUESTIONS, GROUPS), 1):
        s = [score(model, tok, q, c) for c in ch]
        ll = np.array([v[0] for v in s])
        for r, val in zip(RULES, [ll, ll / np.array([v[1] for v in s]), ll / np.array([len(c) for c in ch])]):
            pred[r].append(int(np.argmax(val)))
        em.append(s[a][2])
        print(f"{i:>4} {g} | {a} | {pred['합'][-1]} {pred['token 평균'][-1]} {pred['글자 평균'][-1]} | {s[a][2]} | "
              + " ".join(f"({v[0]:.2f}, {v[1]})" for v in s))
    gold = np.array([a for _, _, a in QUESTIONS])
    correct = {r: (np.array(pred[r]) == gold).astype(float) for r in RULES}
    groups = np.array(GROUPS)
    print("\n정답률(30문항) 과 갈래별 맞힌 수(S, L, M 각 10문항)")
    for r in RULES:
        by = " ".join(f"{g} {int(correct[r][groups == g].sum())}" for g in "SLM")
        print(f"  {r:<6} {correct[r].mean():.3f}  ({int(correct[r].sum())}/30)  {by}")
    print(f"  exact match {np.mean(em):.3f}  ({sum(em)}/30)")
    print("\n규칙 쌍: 답이 바뀐 문항 수, 맞힘이 바뀐 문항(a만, b만), 정답률 차이 b − a, paired bootstrap 95% 구간, b > a 비율")
    pairs = {}
    for a_, b_ in [("합", "token 평균"), ("합", "글자 평균"), ("token 평균", "글자 평균")]:
        changed = int((np.array(pred[a_]) != np.array(pred[b_])).sum())
        only_a = int(((correct[a_] == 1) & (correct[b_] == 0)).sum())
        only_b = int(((correct[a_] == 0) & (correct[b_] == 1)).sum())
        lo, hi, win, lose = paired_bootstrap(correct[a_], correct[b_])
        d = correct[b_].mean() - correct[a_].mean()
        pairs[f"{a_} → {b_}"] = {"changed": changed, "only_a": only_a, "only_b": only_b, "diff": d,
                                 "lo": lo, "hi": hi, "win": win, "lose": lose}
        print(f"  {a_} → {b_}: {changed}, ({only_a}, {only_b}), {d:+.3f}, {lo:+.3f} ~ {hi:+.3f}, {win:.3f}")
    L, S = groups == "L", groups == "S"
    h4 = (correct["합"][L].sum() < correct["글자 평균"][L].sum()) and \
         (correct["합"][S].sum() >= correct["글자 평균"][S].sum())
    print(f"\nH4: {h4}")
    print(f"최대 메모리(ru_maxrss) {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GiB")
    if args.json:
        out = {"accuracy": {r: float(correct[r].mean()) for r in RULES},
               "by_group": {r: {g: int(correct[r][groups == g].sum()) for g in "SLM"} for r in RULES},
               "exact_match": float(np.mean(em)), "pairs": pairs}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
