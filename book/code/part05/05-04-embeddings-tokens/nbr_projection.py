"""5.4장 §4: SmolLM2-135M input embedding의 cosine 이웃과 2차원 투영.

캐시의 SmolLM2-135M(revision 고정)에서 embedding tensor 하나만 safe_open으로 읽는다.
캐시가 없으면 model.safetensors(약 270MB)를 받는다. 캐시만 쓰려면 HF_HUB_OFFLINE=1을 붙인다.

    HF_HUB_OFFLINE=1 book/code/.venv/bin/python book/code/part05/05-04-embeddings-tokens/nbr_projection.py [--json 파일]
"""
import argparse
import json

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
QUERY = [" Monday", " seven", " Paris", " king"]
WORDS = {
    "요일": [" Monday", " Tuesday", " Friday", " Sunday"],
    "수": [" two", " three", " seven", " eight"],
    "도시": [" Paris", " London", " Berlin", " Tokyo"],
    "왕족": [" king", " queen", " prince", " princess"],
}


def token_id(tok, w):
    ids = tok.encode(w)
    if len(ids) != 1:
        raise SystemExit(f"{w!r}는 token {len(ids)}개다")
    return ids[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="투영 좌표를 쓸 파일")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    path = hf_hub_download(REPO, "model.safetensors", revision=REV)
    with safe_open(path, framework="pt") as f:
        E = f.get_tensor("model.embed_tokens.weight").float()   # (V, D)
    En = F.normalize(E, dim=1)
    print(f"torch {torch.__version__}, CPU thread {torch.get_num_threads()}, E {tuple(E.shape)}")

    for w in QUERY:                                   # 이웃 10개(참고용)
        i = token_id(tok, w)
        sim, idx = (En @ En[i]).topk(11)
        print(repr(w), [(tok.decode(j), round(s, 3)) for s, j in zip(sim.tolist()[1:], idx.tolist()[1:])])

    names, cats = [], []
    for cat, ws in WORDS.items():
        names += ws
        cats += [cat] * len(ws)
    X = En[[token_id(tok, w) for w in names]]         # (16, D), 행마다 길이 1
    Xc = X - X.mean(dim=0)                            # centering
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vh[:2].T                                 # 앞 두 right singular vector로 투영 (16, 2)
    ratio = (S[:2] ** 2).sum() / (S ** 2).sum()
    print(f"앞 두 성분이 담은 제곱합 비율 {ratio.item():.3f}")
    for n, c, (a, b) in zip(names, cats, P.tolist()):
        print(f"{c} {n!r} {a:.3f} {b:.3f}")
    C = X @ X.T                                       # 16개끼리 cosine
    same = torch.tensor([[a == b for b in cats] for a in cats]) & ~torch.eye(len(cats), dtype=torch.bool)
    print(f"16개끼리 cosine: 같은 범주 평균 {C[same].mean().item():.3f}, 다른 범주 평균 {C[~same & ~torch.eye(len(cats), dtype=torch.bool)].mean().item():.3f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"names": names, "cats": cats, "xy": P.tolist(), "ratio": ratio.item()}, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
