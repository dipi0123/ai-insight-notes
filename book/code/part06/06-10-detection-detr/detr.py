"""6.10장 §3: 작은 DETR. 작은 backbone의 C3 위에 Transformer encoder 2층·decoder 3층과 object query 10개를 둔다.

image (B, 3, 64, 64) → C3 (B, 128, 8, 8) → 1×1 conv → token (B, 64, 128) + 학습하는 위치 embedding (64, 128)
→ encoder 2층 → memory (B, 64, 128). object query (10, 128)를 decoder layer마다 입력에 더하고, decoder 3층이
memory에 cross-attention한다. decoder layer마다 같은 head가 class logit (B, 10, K + 1)과 box (B, 10, 4)를 낸다.
box는 이미지 크기로 나눈 cxcywh(0~1)이고, class의 마지막 index K가 ∅(no object)다.

  python detr.py    # shape, 부품별 parameter 수와 손 계산의 대조
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from backbone import SmallBackbone
from boxes import cxcywh_to_xyxy
from nms import batched_nms
from shapes import K, S

D, N_HEAD, D_FF = 128, 4, 256       # 폭, head 수 n_h, FFN hidden
N_ENC, N_DEC, N_Q = 2, 3, 10        # encoder 층, decoder 층, object query 수
HW = 8 * 8                          # C3의 위치 수 = token 수


class SmallDETR(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = SmallBackbone()
        self.input_proj = nn.Conv2d(128, D, 1)
        self.pos = nn.Embedding(HW, D)                                   # 학습하는 위치 embedding (64, D)
        self.query = nn.Embedding(N_Q, D)                                # object query (N_Q, D)
        layer = dict(d_model=D, nhead=N_HEAD, dim_feedforward=D_FF, dropout=0.0, batch_first=True)
        self.encoder = nn.ModuleList([nn.TransformerEncoderLayer(**layer) for _ in range(N_ENC)])
        self.decoder = nn.ModuleList([nn.TransformerDecoderLayer(**layer) for _ in range(N_DEC)])
        self.norm = nn.LayerNorm(D)                                      # head 앞의 공유 LayerNorm
        self.class_head = nn.Linear(D, K + 1)                            # K class + ∅
        self.box_head = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 4))

    def forward(self, x):
        """(B, 3, 64, 64) → logits (N_DEC, B, N_Q, K + 1), boxes (N_DEC, B, N_Q, 4) cxcywh 0~1. 맨 뒤가 마지막 layer."""
        f = self.input_proj(self.backbone(x)["c3"])                      # (B, D, 8, 8)
        mem = f.flatten(2).transpose(1, 2) + self.pos.weight             # (B, 64, D): 위치는 encoder 입력에 한 번
        for layer in self.encoder:
            mem = layer(mem)
        q = self.query.weight.expand(len(x), -1, -1)                     # (B, N_Q, D)
        h, outs = torch.zeros_like(q), []
        for layer in self.decoder:
            h = layer(h + q, mem)                                        # object query를 layer마다 입력에 더한다
            outs.append(self.norm(h))
        hs = torch.stack(outs)                                           # (N_DEC, B, N_Q, D)
        return self.class_head(hs), self.box_head(hs).sigmoid()


@torch.no_grad()
def postprocess(logits, boxes, score_min=0.05, use_nms=False, nms_iou=0.5, max_det=100):
    """한 layer의 출력 logits (B, N_Q, K + 1), boxes (B, N_Q, 4) → 이미지마다 dict(boxes xyxy 픽셀, scores, labels).

    score는 ∅를 뺀 K개 class 확률의 최댓값, label은 그 class다. score_min 미만은 버린다.
    use_nms이면 class별 NMS(IoU nms_iou 초과를 지운다)를 하고 상위 max_det개를 남긴다.
    """
    prob = logits.softmax(-1)[..., :K]
    scores, labels = prob.max(-1)
    xyxy = cxcywh_to_xyxy(boxes * S).clamp(0, S)
    res = []
    for b, s, l in zip(xyxy, scores, labels):
        keep = s >= score_min
        b, s, l = b[keep], s[keep], l[keep]
        if use_nms:
            idx = batched_nms(b, s, l, nms_iou)[:max_det]
            b, s, l = b[idx], s[idx], l[idx]
        res.append({"boxes": b, "scores": s, "labels": l})
    return res


def count(m):
    return sum(p.numel() for p in m.parameters())


def main():
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    torch.manual_seed(5)
    model = SmallDETR()
    logits, boxes = model(torch.rand(2, 3, S, S))
    print("logits", tuple(logits.shape), "boxes", tuple(boxes.shape), "box 범위", round(boxes.min().item(), 3), round(boxes.max().item(), 3))
    enc_hand = 4 * D * D + 4 * D + 2 * D * D_FF + D_FF + D + 4 * D            # 5.6장 §6.1의 식
    dec_hand = 2 * (4 * D * D + 4 * D) + 2 * D * D_FF + D_FF + D + 6 * D       # attention 둘, LayerNorm 셋
    parts = {"backbone": model.backbone, "input_proj": model.input_proj, "pos": model.pos, "query": model.query,
             "encoder": model.encoder, "decoder": model.decoder, "norm": model.norm,
             "class_head": model.class_head, "box_head": model.box_head}
    for k, v in parts.items():
        print(f"  {k}: {count(v):,}")
    print(f"encoder layer 하나 {count(model.encoder[0]):,} (손 계산 {enc_hand:,}) · decoder layer 하나 {count(model.decoder[0]):,} (손 계산 {dec_hand:,})")
    print(f"합 {count(model):,} · backbone 밖 {count(model) - count(model.backbone):,}")
    print("decoder layer 0과 1의 첫 weight가 다르다:",
          not torch.equal(model.decoder[0].self_attn.in_proj_weight, model.decoder[1].self_attn.in_proj_weight))


if __name__ == "__main__":
    main()
