"""7.2장 §5: 정답 접두사와 모델 자신의 접두사로 다음 token 정확도를 비교한다(copy task).

32개 단어 목록에서 seed로 뽑은 40단어 열을 예시 하나와 함께 「그대로 옮겨 쓰라」는 prompt로 준다.
정답 이어 쓰기 " w1 w2 … w40"은 단어 하나가 token 하나라 답이 하나뿐이다.

(ㄱ) teacher forcing: prompt + 정답 40 token을 한 번 forward하고, 정답 위치마다 argmax가 정답과 같은가.
(ㄴ) 자기 접두사: greedy로 40 token을 만들고(min_new_tokens = max_new_tokens = 40), 위치마다 정답과 같은가.
greedy 열에서 처음 틀린 위치(첫 오류) 뒤의 위치에서 두 정확도를 비교한다. 같은 위치끼리 비교한다.

데이터 seed 5~9, seed마다 20문항. --json 파일을 주면 그림용 값을 쓴다.
"""
import argparse
import json
import random
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
WORDS = ("apple river stone green table music cloud horse paper light seven dance bread glass tiger chair "
         "water house money night train phone smile ocean plant sugar field metal queen sheep storm voice").split()
N_WORDS, N_ITEMS = 40, 20


def make_item(rng):
    example = " ".join(rng.choice(WORDS) for _ in range(N_WORDS))
    target = [rng.choice(WORDS) for _ in range(N_WORDS)]
    prompt = f"Copy the words exactly.\nInput: {example}\nOutput: {example}\n\nInput: {' '.join(target)}\nOutput:"
    return prompt, target


@torch.no_grad()
def run_item(model, tok, word_id, prompt, target):
    p = tok(prompt, return_tensors="pt")["input_ids"]                # (1, T0)
    gold = torch.tensor([[word_id[w] for w in target]])             # (1, 40)
    T0 = p.size(1)
    logits = model(torch.cat([p, gold], dim=1)).logits               # (1, T0 + 40, V)
    tf = logits[0, T0 - 1:T0 - 1 + N_WORDS].argmax(-1)             # 위치 T0-1+j의 logits가 정답 j를 맞힌다
    own = model.generate(p, do_sample=False, max_new_tokens=N_WORDS, min_new_tokens=N_WORDS)[0, T0:]
    return gold[0], tf, own


def first_error(gold, own):
    wrong = (own != gold).nonzero()
    return wrong[0].item() if len(wrong) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    ids = {w: tok.encode(" " + w) for w in WORDS}
    print("단어", len(WORDS), "개, 모두 token 하나:", all(len(v) == 1 for v in ids.values()))
    word_id = {w: v[0] for w, v in ids.items()}
    name = {v: k for k, v in word_id.items()}
    show = lambda i: name.get(i, repr(tok.decode([i])))           # 목록 밖 token은 글 그대로
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, dtype {model.dtype}")

    result, shown = {}, None
    for seed in range(5, 10):
        rng = random.Random(seed)
        tf_all = tf_after = own_after = n_after = 0
        firsts, next_tf, next_own, kinds = [], 0, 0, {"건너뜀": 0, "앞 단어 반복": 0, "그 밖": 0}
        skip_hit = ins_hit = shift_n = same_before = 0
        for item in range(N_ITEMS):
            prompt, target = make_item(rng)
            gold, tf, own = run_item(model, tok, word_id, prompt, target)
            tf_all += (tf == gold).sum().item()
            e = first_error(gold, own)
            if e is None:
                continue
            firsts.append(e)
            if e + 1 < N_WORDS and gold[e + 1] == own[e]:
                kinds["건너뜀"] += 1
            elif e > 0 and gold[e - 1] == own[e]:
                kinds["앞 단어 반복"] += 1
            else:
                kinds["그 밖"] += 1
            after = slice(e + 1, N_WORDS)                            # 첫 오류 뒤 위치
            tf_after += (tf[after] == gold[after]).sum().item()
            own_after += (own[after] == gold[after]).sum().item()
            n_after += N_WORDS - e - 1
            if e + 1 < N_WORDS:
                next_tf += int(tf[e + 1] == gold[e + 1])
                next_own += int(own[e + 1] == gold[e + 1])
            # 한 칸 어긋나게 맞춘 일치율: 건너뛰었다면 own[j] = gold[j+1], 끼워 넣었다면 own[j] = gold[j-1]
            j = torch.arange(e + 1, max(e + 1, N_WORDS - 1))
            skip_hit += (own[j] == gold[j + 1]).sum().item()
            ins_hit += (own[j] == gold[j - 1]).sum().item()
            shift_n += len(j)
            same_before += (tf[:e + 1] != own[:e + 1]).sum().item()  # 첫 오류까지는 접두사가 같다
            run = max_run(own[e:].tolist())
            if seed == 5 and (shown is None or run > shown[0]):
                shown = (run, item, e, [show(i) for i in gold.tolist()], [show(i) for i in own.tolist()])
        n_err = len(firsts)
        acc_tf = tf_after / n_after if n_after else float("nan")
        acc_own = own_after / n_after if n_after else float("nan")
        print(f"seed {seed}: teacher forcing 정확도(전체) {tf_all / (N_ITEMS * N_WORDS):.3f}, 오류 난 문항 {n_err}/{N_ITEMS}, "
              f"첫 오류 위치 중앙값 {float(statistics.median(firsts)) if firsts else 0:.1f}")
        print(f"  첫 오류 뒤 {n_after}개 위치: (ㄱ) {acc_tf:.3f} (ㄴ) {acc_own:.3f} 차이 {acc_tf - acc_own:.3f} | "
              f"바로 다음 token (ㄱ) {next_tf} (ㄴ) {next_own} | 첫 오류 종류 {kinds} | "
              f"(ㄴ)을 한 칸 어긋나게 맞춘 일치율 건너뜀 쪽 {skip_hit / max(shift_n, 1):.3f} 끼워 넣음 쪽 {ins_hit / max(shift_n, 1):.3f} | "
              f"첫 오류까지 (ㄱ)과 (ㄴ)이 다른 위치 {same_before}")
        result[seed] = {"tf_all": tf_all / (N_ITEMS * N_WORDS), "n_err": n_err, "firsts": firsts,
                        "acc_tf": acc_tf, "acc_own": acc_own, "next_tf": next_tf, "next_own": next_own,
                        "kinds": kinds, "skip": skip_hit / max(shift_n, 1), "ins": ins_hit / max(shift_n, 1)}
    h3 = all(r["acc_tf"] - r["acc_own"] >= 0.3 for r in result.values())
    print("H3(다섯 seed 모두 (ㄱ) − (ㄴ) ≥ 0.3):", h3)
    run, item, e, gold, own = shown
    print(f"예(seed 5, 문항 {item}, 첫 오류 위치 {e}, 같은 단어가 최대 {run}번 이어진다)")
    print("  정답:", " ".join(gold[max(0, e - 3):e + 9]))
    print("  생성:", " ".join(own[max(0, e - 3):e + 9]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)


def max_run(xs):
    best = cur = 1
    for a, b in zip(xs, xs[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


if __name__ == "__main__":
    main()
