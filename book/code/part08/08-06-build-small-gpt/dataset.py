"""8.6장의 token Dataset: 이어 붙인 token 열에서 T칸 간격으로 길이 T+1인 창을 자른다(packing).

창 하나가 (입력, 정답) 한 쌍이 된다. 정답은 입력을 한 칸 민 것이다. 입력끼리는 겹치지 않고, 이웃한 창은 경계 token 하나를 나눠 갖는다.
창은 이야기 경계를 넘을 수 있다.
"""
import torch
from torch.utils.data import Dataset


class TokenWindows(Dataset):
    def __init__(self, ids, T):                       # ids: (N,) long, 이야기를 <|endoftext|>로 이은 열
        self.ids, self.T = ids, T

    def __len__(self):
        return (len(self.ids) - 1) // self.T          # 창 i는 ids[iT : iT + T + 1]

    def __getitem__(self, i):                         # 입력 (T,), 정답 (T,)
        w = self.ids[i * self.T: i * self.T + self.T + 1]
        return w[:-1], w[1:]


def collate(ds, idx):
    """창 번호 목록 → (B, T) 입력, (B, T) 정답."""
    xs, ys = zip(*(ds[int(i)] for i in idx))
    return torch.stack(xs), torch.stack(ys)
