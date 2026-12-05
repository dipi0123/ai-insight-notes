"""4.10장 §3.2: 직접 짠 EarlyStopping이 멈추는 epoch를 PyTorch의 ReduceLROnPlateau가 처음 learning rate를 줄이는 epoch와 비교한다.

EarlyStopping은 개선이 없는 평가를 센 수가 patience 이상이면 멈추고,
ReduceLROnPlateau는 센 수가 patience보다 클 때 줄인다. 그래서 ReduceLROnPlateau의 patience를 p - 1로 두면
EarlyStopping의 patience p와 같은 epoch에서 처음 동작해야 한다. 개선의 기준은 threshold_mode='abs'의 threshold가 min_delta와 같다.
"""
import itertools

import torch


class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0, mode="min"):
        self.patience, self.min_delta, self.sign = patience, min_delta, (1 if mode == "min" else -1)
        self.best, self.wait = float("inf"), 0          # max mode는 부호를 바꿔 min으로 다룬다

    def step(self, value):                              # True면 멈춘다
        v = self.sign * value
        self.improved = v < self.best - self.min_delta  # min_delta보다 크게 나아져야 개선
        self.best, self.wait = (v, 0) if self.improved else (self.best, self.wait + 1)
        return self.wait >= self.patience


def first_true(values, fn):
    """fn(v)가 처음 True인 epoch(1부터 센다). 끝까지 없으면 None."""
    return next((t for t, v in enumerate(values, 1) if fn(v)), None)


def main():
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}")
    torch.manual_seed(0)
    total = diff = stopped = diff_same_p = 0
    for p, d, mode in itertools.product(range(1, 6), (0.0, 0.05), ("min", "max")):
        for vals in torch.rand(100, 30).tolist():       # 길이 30인 수열 100개
            es = EarlyStopping(p, d, mode)
            opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
            mine = first_true(vals, es.step)
            refs = []
            for rp in (p - 1, p):                       # p - 1이 맞는 대응, p는 비교용
                opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
                sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode=mode, patience=rp,
                                                                 threshold=d, threshold_mode="abs")

                def reduced(v, sch=sch, opt=opt):
                    sch.step(v)
                    return opt.param_groups[0]["lr"] < 1.0

                refs.append(first_true(vals, reduced))
            total += 1
            diff += mine != refs[0]
            diff_same_p += mine != refs[1]
            stopped += mine is not None
    print(f"수열 {total}개(patience 1~5 × min_delta 0, 0.05 × mode min, max × 100개): 멈춘 epoch가 다른 경우 {diff}개, 30 epoch 안에 멈춘 경우 {stopped}개")
    print(f"ReduceLROnPlateau의 patience를 p 그대로 두면 다른 경우 {diff_same_p}개")


if __name__ == "__main__":
    main()
