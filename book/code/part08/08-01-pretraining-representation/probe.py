"""8.1장 두 실험이 함께 쓰는 부품: SmolLM2 불러오기, hidden state 모으기, linear probe.

- load_model("pre"): 사전학습 weight를 from_pretrained로 불러온다.
- load_model("rand", seed): torch.manual_seed(seed) 뒤 같은 config를 from_config로 만든다(weight를 불러오지 않는다).
- linear_probe: 고정한 feature 위에 linear layer 하나만 학습하고 평가 정확도를 낸다.
"""
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
LAYERS = list(range(0, 31, 3))          # hidden_states의 0, 3, …, 30 (11곳)
logging.set_verbosity_error()           # 긴 글을 tokenizer에 넣을 때의 길이 경고를 끈다


def tokenizer():
    return AutoTokenizer.from_pretrained(REPO, revision=REV)


def load_model(init, seed=None):
    if init == "pre":
        model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32,
                                                     attn_implementation="sdpa")
    else:
        cfg = AutoConfig.from_pretrained(REPO, revision=REV)
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="sdpa")
    return model.eval()


@torch.no_grad()
def hidden(model, ids, pos=None, batch=16):
    """ids (N, T)를 넣어 LAYERS의 hidden state를 모은다.

    pos가 (N, P) 위치 index면 그 위치만 (N, P, len(LAYERS), D)로, 없으면 위치 평균을 (N, len(LAYERS), D)로 낸다.
    """
    out = []
    for i in range(0, len(ids), batch):
        hs = model(ids[i:i + batch], output_hidden_states=True).hidden_states   # 31개, 각 (B, T, D)
        h = torch.stack([hs[l] for l in LAYERS], dim=1)                          # (B, L, T, D)
        if pos is None:
            out.append(h.mean(dim=2))
        else:
            p = pos[i:i + batch]                                                 # (B, P)
            out.append(torch.stack([h[b][:, p[b]].transpose(0, 1) for b in range(len(p))]))
    return torch.cat(out)


def linear_probe(Xtr, ytr, Xte, yte, classes, seed, steps=300):
    """학습 쪽 평균·표준편차로 표준화한 뒤 linear layer 하나를 Adam으로 학습한다."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    torch.manual_seed(seed)
    head = torch.nn.Linear(Xtr.shape[1], classes)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(head(Xtr), ytr).backward()
        opt.step()
    with torch.no_grad():
        return (head(Xte).argmax(1) == yte).float().mean().item()
