"""7.2장 §2: 직접 짠 greedy 생성 루프와 model.generate가 같은 token 열을 내는지, 배치 생성의 padding 방향.

(1) prompt 셋마다 cache 없이 step마다 열 전체를 넣고 마지막 위치의 argmax를 붙이는 루프(EOS면 멈춤)와
    generate(do_sample=False, max_new_tokens=64)의 token 열을 torch.equal로 비교한다.
(2) 길이가 다른 prompt 둘을 한 batch로 greedy 16 token 생성한다. SmolLM2에는 pad token이 없으므로
    EOS(id 0)를 pad로 쓰고, 왼쪽 padding과 오른쪽 padding 각각을 prompt 하나씩 만든 결과와 비교한다.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
EOS = 0
PROMPTS = ["Once upon a time, there was a little", "The capital of France is", "def fibonacci(n):"]


@torch.no_grad()
def greedy_loop(model, ids, n_new):
    for _ in range(n_new):
        nxt = model(ids).logits[:, -1].argmax(-1, keepdim=True)   # 마지막 위치의 분포에서 가장 큰 token
        ids = torch.cat([ids, nxt], dim=1)                         # 붙이고 다시 넣는다
        if nxt.item() == EOS:
            break
    return ids


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                 attn_implementation="sdpa").eval()
    print(f"torch {torch.__version__}, thread {torch.get_num_threads()}, pad_token {tok.pad_token}, "
          f"eos {tok.eos_token}({tok.eos_token_id})")
    for text in PROMPTS:
        ids = tok(text, return_tensors="pt")["input_ids"]
        mine = greedy_loop(model, ids, 64)
        ref = model.generate(ids, do_sample=False, max_new_tokens=64)
        print(f"{text!r}: prompt {ids.size(1)} token, 새 token {mine.size(1) - ids.size(1)}개, "
              f"generate와 같다 {torch.equal(mine, ref)}")
        print("   ", repr(tok.decode(mine[0, ids.size(1):])))

    pair = ["Hello, my name is", "The weather today is very nice and"]
    single = []
    for t in pair:                                                 # prompt 하나씩
        ids = tok(t, return_tensors="pt")["input_ids"]
        single.append(model.generate(ids, do_sample=False, max_new_tokens=16)[0, ids.size(1):])
    tok.pad_token = tok.eos_token                                  # pad token이 없어 EOS를 pad로 쓴다
    for side in ("left", "right"):
        tok.padding_side = side
        batch = tok(pair, return_tensors="pt", padding=True)
        out = model.generate(**batch, do_sample=False, max_new_tokens=16, pad_token_id=EOS)
        new = out[:, batch["input_ids"].size(1):]
        print(f"{side} padding: attention_mask {batch['attention_mask'].tolist()}")
        for i, t in enumerate(pair):
            print(f"   {t!r}: 하나씩 만든 열과 같다 {torch.equal(new[i], single[i])} → {tok.decode(new[i])!r}")


if __name__ == "__main__":
    main()
