"""5.2장 §4: 학습 전 plain-20과 residual-20에서 block마다 입력에 대한 loss gradient의 norm을 잰다.

degradation.py와 같은 모델(BatchNorm 있음)과, 거기서 BatchNorm만 뺀 모델 두 조건이다.
같은 seed로 만들어 plain과 residual의 weight가 같고, 다른 것은 덧셈뿐이다.
입력은 무작위 tensor (64, 1, 14, 14)와 무작위 label이고, train mode에서 backward를 한 번 한다. 내려받기는 없다.
"""
import statistics

import torch
from torch import nn


def conv_part(c, bn):                                   # 3×3 conv(bias 없음), bn이면 뒤에 BatchNorm2d
    return [nn.Conv2d(c, c, 3, padding=1, bias=False)] + ([nn.BatchNorm2d(c)] if bn else [])


class Block(nn.Module):                                 # bn=True면 degradation.py의 block과 같다
    def __init__(self, C, residual, bn):
        super().__init__()
        self.f = nn.Sequential(*conv_part(C, bn), nn.ReLU(), *conv_part(C, bn))
        self.residual = residual

    def forward(self, x):
        return torch.relu(self.f(x) + x) if self.residual else torch.relu(self.f(x))


def block_grads(residual, bn, seed, n_blocks=9, C=8):
    torch.manual_seed(seed)                             # 같은 seed면 plain과 residual의 weight가 같다
    stem = nn.Sequential(nn.Conv2d(1, C, 3, padding=1, bias=False), *([nn.BatchNorm2d(C)] if bn else []), nn.ReLU())
    blocks = [Block(C, residual, bn) for _ in range(n_blocks)]
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(C, 10))
    g = torch.Generator().manual_seed(seed)
    x, y = torch.randn(64, 1, 14, 14, generator=g), torch.randint(0, 10, (64,), generator=g)
    h, inputs = stem(x), []
    for b in blocks:
        h.retain_grad()
        inputs.append(h)                                # block 입력 x_l
        h = b(h)
    h.retain_grad()
    inputs.append(h)                                    # 마지막 block 출력
    nn.functional.cross_entropy(head(h), y).backward()
    return [t.grad.norm().item() for t in inputs]


def main():
    print("torch", torch.__version__, "threads", torch.get_num_threads())
    for bn in (False, True):
        print(f"[BatchNorm {'있음' if bn else '없음'}]")
        ratios, neighbors = {False: [], True: []}, {False: [], True: []}
        for seed in range(5):
            for residual in (False, True):
                g = block_grads(residual, bn, seed)
                name = "residual-20" if residual else "plain-20"
                ratios[residual].append(g[0] / g[-2])
                neighbors[residual] += [g[l] / g[l + 1] for l in range(len(g) - 2)]   # block l 입력 / block l+1 입력, 여덟 값
                print(f"seed {seed} {name:11s} block 1~9 입력, 마지막 출력: " + " ".join(f"{v:.2e}" for v in g)
                      + f"  | block 1 / block 9 = {g[0] / g[-2]:.3g}")
        for residual in (False, True):
            r = ratios[residual]
            print(f"{'residual-20' if residual else 'plain-20':11s} block 1 / block 9 입력 gradient norm 비: "
                  f"평균 {statistics.mean(r):.3g}, 범위 {min(r):.3g}~{max(r):.3g}")
            nb = neighbors[residual]
            print(f"{'residual-20' if residual else 'plain-20':11s} 이웃한 block 사이의 비(다섯 seed의 여덟 값): "
                  f"범위 {min(nb):.3f}~{max(nb):.3f}")


if __name__ == "__main__":
    main()
