"""8.5장의 token 데이터: SmolLM2 tokenizer로 바꾸고, 평가 창과 학습 batch를 만든다.

학습 창은 길이 T + 1 = 513(정답 T = 512개)이다. 행마다 학습 글에서 시작 위치를 무작위로 뽑는다.
새 분야 난수(seed)는 step마다 8개를 뽑아 세 조건이 같은 순서를 쓰고, replay 조건은 그 앞 6개만 쓴다.
replay 난수(seed + 1000)는 따로 둔다. 그래서 (C)의 새 분야 행은 (B)의 행 8개 가운데 앞 6개와 같다.
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoTokenizer                                  # noqa: E402
from transformers.utils import logging                                  # noqa: E402

from corpus import new_domain, tinystories                              # noqa: E402

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
EOS = 0                       # SmolLM2의 <|endoftext|>. bos_token_id와 eos_token_id가 둘 다 0이다
T, B = 512, 8
N_EVAL = 32                   # 평가 창 수


def tokenizer():
    logging.set_verbosity_error()           # 긴 문서를 한 번에 바꿀 때 나오는 길이 경고를 끈다(나누지는 않는다)
    return AutoTokenizer.from_pretrained(REPO, revision=REV)


def encode_docs(tok, docs):
    """문서마다 token id 뒤에 <|endoftext|>(0)를 붙여 이어 붙인 1차원 tensor."""
    ids = []
    for d in tok(docs)["input_ids"]:
        ids += d + [EOS]
    return torch.tensor(ids, dtype=torch.long)


def eval_windows(ids, n=N_EVAL):
    """앞에서부터 T 간격으로 자른 T + 1 창 n개: (n, T + 1). 창끼리 입력과 정답이 겹치지 않는다."""
    assert len(ids) >= n * T + 1, len(ids)
    return torch.stack([ids[i * T:i * T + T + 1] for i in range(n)])


def load(tok):
    """새 분야와 TinyStories를 token으로 바꾼다. 평가 창 두 벌과 학습 글 두 벌을 돌려준다."""
    nd_tr, nd_va = new_domain()
    ts_tr, ts_va = tinystories()
    d = {"new_train": encode_docs(tok, nd_tr), "new_val_ids": encode_docs(tok, nd_va),
         "ts_train": encode_docs(tok, ts_tr), "ts_val_ids": encode_docs(tok, ts_va)}
    d["new_eval"] = eval_windows(d["new_val_ids"])
    d["ts_eval"] = eval_windows(d["ts_val_ids"])
    d["n_docs"] = (len(nd_tr), len(nd_va), len(ts_tr), len(ts_va))
    return d


class Batches:
    """step마다 (B, T + 1) batch. replay가 r행이면 새 분야 B − r행 + replay r행."""

    def __init__(self, new_ids, replay_ids, seed, replay_rows):
        self.new, self.rep, self.r = new_ids, replay_ids, replay_rows
        self.g_new = torch.Generator().manual_seed(seed)
        self.g_rep = torch.Generator().manual_seed(seed + 1000)
        self.offs = torch.arange(T + 1)

    def next(self):
        starts = torch.randint(0, len(self.new) - T, (B,), generator=self.g_new)   # 늘 8개를 뽑는다
        rows = [self.new[starts[:B - self.r, None] + self.offs]]
        if self.r:
            rs = torch.randint(0, len(self.rep) - T, (self.r,), generator=self.g_rep)
            rows.append(self.rep[rs[:, None] + self.offs])
        return torch.cat(rows), starts


if __name__ == "__main__":
    tok = tokenizer()
    d = load(tok)
    print(f"새 분야 학습 {len(d['new_train']):,} token, 평가 글 {len(d['new_val_ids']):,} token → 창 {tuple(d['new_eval'].shape)}")
    print(f"TinyStories train {len(d['ts_train']):,} token, val {len(d['ts_val_ids']):,} token → 창 {tuple(d['ts_eval'].shape)}")
