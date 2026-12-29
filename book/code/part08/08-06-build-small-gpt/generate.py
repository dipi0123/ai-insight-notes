"""8.6장의 생성: checkpoint와 tokenizer를 불러 prompt 뒤에 token을 하나씩 이어 붙인다.

9.8장·10.6장·14.3장은 이 파일의 load_checkpoint·load_tokenizer·generate를 복사해 쓴다.
  book/code/.venv/bin/python book/code/part08/08-06-build-small-gpt/generate.py --size L --prompt "Once upon a time"
"""
import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizer import EOT_ID                                             # noqa: E402


def load_checkpoint(path, device="cpu"):
    """checkpoint 파일 → (평가 모드 model, config dict)."""
    from train import build
    c = torch.load(path, map_location=device)
    model = build(c["config"], device)
    model.load_state_dict(c["model"])
    return model.eval(), c["config"]


def load_tokenizer(path):
    return Tokenizer.from_file(str(path))


@torch.no_grad()
def generate(model, tok, prompt, max_new=200, temperature=None, top_k=None, seed=5, device="cpu"):
    """(생성한 글, 생성한 token 수, <|endoftext|>로 끝났는가). temperature가 None이면 greedy.

    KV cache 없이 매번 열 전체를 넣는다(7.2장 §2.1). prompt와 생성을 합친 길이는 model의 max_len을 넘기지 않는다.
    sampling은 CPU의 torch.Generator(seed)로 뽑는다.
    """
    model.eval()
    max_len = model.pos.num_embeddings if model.pos_kind == "learned" else model.pe.size(0)
    seq = torch.tensor([tok.encode(prompt).ids], device=device)           # (1, T0)
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(min(max_new, max_len - seq.size(1))):
        logits = model(seq)[0, -1].float().cpu()                           # 마지막 위치 (V,)
        if temperature is None:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                vals, idx = logits.topk(top_k)                             # 큰 k개만 남긴다
                nxt = int(idx[torch.multinomial(torch.softmax(vals, -1), 1, generator=g)])
            else:
                nxt = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=g))
        if nxt == EOT_ID:
            return tok.decode(out), len(out), True
        out.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]], device=device)], dim=1)
    return tok.decode(out), len(out), False


def main():
    from train import OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--size", default="L")
    ap.add_argument("--step", type=int, default=3000)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(6)
    out = Path(a.out)
    model, config = load_checkpoint(out / a.size / f"step{a.step}.pt")
    tok = load_tokenizer(out / "tokenizer.json")
    text, n, ended = generate(model, tok, a.prompt, a.max_new, None if a.greedy else a.temperature,
                              None if a.greedy else a.top_k, a.seed)
    print(a.prompt + text)
    print(f"({n} token, {'<|endoftext|>에서 멈춤' if ended else '길이 한도에서 멈춤'})")


if __name__ == "__main__":
    main()
