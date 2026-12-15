"""7.4장 §3: SmolLM2-135M의 perplexity가 window·stride·글의 부분에 따라 어떻게 바뀌나.

글: corpus.py의 5부 아홉 장 원고(커밋 90c4cfc, sha256 대조)를 tokenizer로 한 번에 나눈 열.
설정 셋: window 256(stride 256), window 1,024(stride 1,024), window 1,024 stride 256.
창을 옮기는 규칙은 Transformers 문서 「Perplexity of fixed-length models」의 반복문과 같다.
  begin을 0부터 stride씩 옮기며 [begin, min(begin + window, N)) 구간을 넣고,
  앞 창이 이미 맡은 token을 뺀 나머지(trg_len개)만 점수에 넣는다.
  창의 첫 위치는 앞 token이 없어 예측되지 않는다. stride = window이면 창마다 첫 token이 빠진다.
설정마다 token별 NLL(nat)을 한 번 기록하고, 다음 갈래로 나눠 모은다(다시 돌리지 않는다).
  한국어 token  한글 음절·자모의 byte를 하나라도 담은 token
  영어 token    한글 byte가 없고 ASCII 영문자를 담은 token
  나머지        숫자·기호·공백·수식 등
  token당 값은 exp(평균 NLL), byte당 값은 bits per byte = NLL 합 / (ln 2 × 점수를 매긴 token의 UTF-8 byte 수).
가설(실행 전에 정함): H3 perplexity가 window 256 > window 1,024 > window 1,024 stride 256이고,
한국어·영어 token 각각에서도 같은 순서다.

python perplexity.py [--chapter] [--json 파일]
  --chapter  5부 한 장(05-04)만 잰다. 환경 확인용(약 1분)
"""
import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus  # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SETTINGS = [("window 256", 256, 256), ("window 1024", 1024, 1024), ("window 1024 stride 256", 1024, 256)]
TOKENS_PER_BATCH = 4096        # 한 번에 넣는 token 수(window 256이면 창 16개, 1,024이면 4개)


def token_parts(text, tok, ids):
    """token마다 UTF-8 byte 수와 갈래(0 한국어, 1 영어, 2 나머지)."""
    char_kind = []
    for ch in text:
        hangul = "가" <= ch <= "힣" or "ㄱ" <= ch <= "ㆎ"
        kind = 0 if hangul else (1 if ch.isascii() and ch.isalpha() else 2)
        char_kind += [kind] * len(ch.encode("utf-8"))
    nbytes, kinds, pos = [], [], 0
    for t in tok.convert_ids_to_tokens(ids):
        n = len(t)                                                     # token 문자 하나가 byte 하나
        span = set(char_kind[pos:pos + n])
        kinds.append(0 if 0 in span else (1 if 1 in span else 2))
        nbytes.append(n)
        pos += n
    if pos != len(text.encode("utf-8")):
        raise SystemExit(f"token의 byte 합 {pos}이 글의 byte 수와 다르다")
    return torch.tensor(nbytes, dtype=torch.float64), torch.tensor(kinds)


def windows(n, window, stride):
    """(begin, end, trg_len) 목록. Transformers 문서의 반복문과 같은 규칙."""
    out, prev_end = [], 0
    for begin in range(0, n, stride):
        end = min(begin + window, n)
        out.append((begin, end, end - prev_end))
        prev_end = end
        if end == n:
            break
    return out


@torch.no_grad()
def token_nll(model, ids, window, stride):
    """위치마다 −log p(x_t | 창 안의 앞 token). 점수에 넣지 않은 위치는 nan."""
    nll = torch.full((len(ids),), float("nan"), dtype=torch.float64)
    wins, i = windows(len(ids), window, stride), 0
    batch = max(1, TOKENS_PER_BATCH // window)
    while i < len(wins):
        part = [w for w in wins[i:i + batch] if w[1] - w[0] == wins[i][1] - wins[i][0]]
        i += len(part)
        x = torch.stack([ids[b:e] for b, e, _ in part])                       # (B, W)
        logits = model(x).logits[:, :-1]                                      # 위치 t의 logits ↔ x_{t+1}
        lp = -F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")   # (B, W − 1)
        for k, (b, e, trg) in enumerate(part):
            keep = min(trg, e - b - 1)                                        # 창의 첫 위치는 예측되지 않는다
            nll[e - keep:e] = -lp[k, -keep:].double()
    return nll


def summarize(nll, nbytes, kinds):
    scored = ~torch.isnan(nll)
    rows = {}
    for name, mask in [("전체", scored), ("한국어", scored & (kinds == 0)),
                       ("영어", scored & (kinds == 1)), ("나머지", scored & (kinds == 2))]:
        s, n, b = nll[mask].sum().item(), int(mask.sum()), nbytes[mask].sum().item()
        rows[name] = {"tokens": n, "bytes": int(b), "nll": s / n, "ppl": math.exp(s / n),
                      "bpb": s / (math.log(2) * b)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    text = corpus.read(corpus.CHAPTER) if args.chapter else corpus.book_text()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    ids = torch.tensor(tok(text, verbose=False)["input_ids"])
    nbytes, kinds = token_parts(text, tok, ids.tolist())
    print(f"글 {len(text):,}자, {len(text.encode('utf-8')):,} byte, token {len(ids):,}개, "
          f"torch thread {torch.get_num_threads()}")
    for name, k in [("한국어", 0), ("영어", 1), ("나머지", 2)]:
        m = kinds == k
        print(f"  {name} token {int(m.sum()):,}개, {int(nbytes[m].sum()):,} byte")
    result = {}
    for name, window, stride in SETTINGS:
        t0 = time.perf_counter()
        nll = token_nll(model, ids, window, stride)
        rows = summarize(nll, nbytes, kinds)
        result[name] = rows
        print(f"[{name}] 창 {len(windows(len(ids), window, stride)):,}개, 점수 token {rows['전체']['tokens']:,}개")
        for part, r in rows.items():
            print(f"  {part:<4} token {r['tokens']:>7,}  평균 NLL {r['nll']:.4f}  perplexity {r['ppl']:8.3f}  "
                  f"bits per byte {r['bpb']:.4f}")
        print(f"  시간 {time.perf_counter() - t0:.1f}초")
    order = [result[n] for n, _, _ in SETTINGS]
    for part in ("전체", "한국어", "영어"):
        ok = order[0][part]["ppl"] > order[1][part]["ppl"] > order[2][part]["ppl"]
        print(f"H3 {part}: {ok}")
    print(f"최대 메모리(ru_maxrss) {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GiB")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
