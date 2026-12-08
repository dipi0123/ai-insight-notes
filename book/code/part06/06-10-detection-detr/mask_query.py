"""6.10장 §7: query로 mask를 낸다(mask classification의 shape와 matching만, 학습하지 않는다).

query embedding (B, N_q, D)와 pixel embedding (B, D, H, W)의 위치마다 dot product가 mask logit (B, N_q, H, W)다.
정답 mask와의 비용은 BCE(픽셀 평균) + Dice 비용이고, §2와 같은 matcher(matcher.py)로 일대일 할당을 찾는다.

확인: 합성 도형 test 첫 이미지의 정답 instance mask로 pixel embedding을 one-hot으로 만들고(channel 0 배경, k번째 물체는 channel k),
query 10개 가운데 무작위로 고른 M개가 섞은 순서로 정답 하나씩을 가리키게(나머지는 배경) 둔다. matcher가 그 순서를 되찾는지 본다.

  python mask_query.py
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 어디서 실행해도 같은 폴더의 파일을 찾는다
from matcher import match
from shapes import TEST_SEED, make_shapes


def mask_logits(query, pixel):
    """query (B, N_q, D), pixel (B, D, H, W) → mask logit (B, N_q, H, W)."""
    return torch.einsum("bqd,bdhw->bqhw", query, pixel)


def mask_cost(logit, gt):
    """logit (N_q, H, W), gt (M, H, W) bool → 비용 (M, N_q) = BCE(픽셀 평균) + Dice 비용."""
    p = logit.flatten(1).sigmoid()                               # (N_q, HW)
    g = gt.flatten(1).float()                                    # (M, HW)
    hw = p.shape[1]
    pos = F.binary_cross_entropy_with_logits(logit.flatten(1), torch.ones_like(p), reduction="none")
    neg = F.binary_cross_entropy_with_logits(logit.flatten(1), torch.zeros_like(p), reduction="none")
    bce = (g @ pos.T + (1 - g) @ neg.T) / hw                     # (M, N_q): 모든 쌍의 픽셀 평균 BCE
    dice = 1 - (2 * g @ p.T + 1) / (g.sum(1, keepdim=True) + p.sum(1)[None, :] + 1)
    return bce + dice


def main():
    print("torch", torch.__version__, "thread", torch.get_num_threads())
    data = make_shapes(1, TEST_SEED)
    gt = data["masks"][0]                                        # (M, 64, 64) bool
    m, n_q, d = len(gt), 10, 8
    pixel = torch.zeros(1, d, 64, 64)
    pixel[0, 0] = 1.0
    for k in range(m):                                           # 물체 k의 픽셀은 channel k + 1
        pixel[0, k + 1][gt[k]] = 1.0
        pixel[0, 0][gt[k]] = 0.0
    g = torch.Generator().manual_seed(5)
    chosen = torch.randperm(n_q, generator=g)[:m]                # 정답 k를 가리킬 query
    query = torch.zeros(1, n_q, d)
    query[0, :, 0] = 1.0                                         # 나머지 query는 배경을 가리킨다
    for k in range(m):
        query[0, chosen[k]] = 0.0
        query[0, chosen[k], k + 1] = 1.0
    logit = 8 * mask_logits(query, pixel) - 4                    # 가리킨 픽셀은 +4, 나머지는 −4
    print("query", tuple(query.shape), "pixel", tuple(pixel.shape), "mask logit", tuple(logit.shape), "정답 mask", tuple(gt.shape))
    cost = mask_cost(logit[0], gt)
    q = match(cost)
    print("정답 k를 가리키게 둔 query:", chosen.tolist())
    print("matcher가 정답 k에 준 query: ", q.tolist(), "· 같다" if torch.equal(q, chosen) else "· 다르다")
    print("짝지은 비용:", [round(v, 4) for v in cost[torch.arange(m), q].tolist()],
          "· 정답 0의 가장 작은 비용 둘:", [round(v, 4) for v in cost[0].sort().values[:2].tolist()])
    print("query마다 sigmoid > 0.5인 픽셀 수:", (logit[0].sigmoid() > 0.5).flatten(1).sum(1).tolist(),
          "· 정답 픽셀 수:", gt.flatten(1).sum(1).tolist())


if __name__ == "__main__":
    main()
