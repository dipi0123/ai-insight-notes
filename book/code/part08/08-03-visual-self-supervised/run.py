"""8.3장 §6의 실험 전체. 여덟 조건을 seed마다 학습하고 kNN·linear probe로 잰 뒤 가설 H1~H3을 판정한다.

python run.py                          # seed 5~9, 여덟 조건 전부(MPS)
python run.py --seeds 5 --only simclr --steps 200   # 먼저 확인: SimCLR 200 step 하나
python run.py --time-only              # 평가 없이 step당 시간만
python run.py --json out.json          # make_svg.py가 읽는 결과 파일

조건: (가) random  (나) simclr  (다) poscos  (라) dino  (마) dino_nc  (바) mae  (사) random_vit  (아) supervised
"시간"·"최대 메모리"로 시작하는 줄 말고는 같은 환경에서 같은 출력이 나와야 한다.
"""
import argparse
import json
import resource
import statistics
import sys
import time

from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I로 돌려도 같은 폴더를 찾는다
import mae  # noqa: E402
import supervised  # noqa: E402
import two_views  # noqa: E402
from data import load_mnist  # noqa: E402
from encoders import PatchEncoder, cnn_encoder, count, mlp  # noqa: E402
from probe import N_PER_CLASS, collapse_std, evaluate  # noqa: E402

NAMES = {"random": "(가) 무작위 CNN", "simclr": "(나) SimCLR", "poscos": "(다) positive만",
         "dino": "(라) DINO", "dino_nc": "(마) centering 없는 DINO", "mae": "(바) MAE",
         "random_vit": "(사) 무작위 ViT", "supervised": "(아) 처음부터 supervised"}
mps_peak = 0


def sync(dev):
    global mps_peak
    if dev.type == "mps":
        torch.mps.synchronize()
        mps_peak = max(mps_peak, torch.mps.driver_allocated_memory())


@torch.no_grad()
def feats(fn, x, dev):
    return torch.cat([fn(xb.to(dev)).float().cpu() for xb in x.split(1000)])


def run_condition(cond, seed, data, dev, steps):
    (xtr, ytr), (xte, yte), xtr_dev = data
    t0 = time.time()
    res = {}
    if cond == "supervised":
        for n in (10, 100):
            acc, loss = supervised.train_and_test(xtr_dev, ytr, xte, yte, n, seed, dev,
                                                  steps=steps or supervised.STEPS)
            res[n] = {"test": acc, "loss": loss}
        sync(dev)
        return res, time.time() - t0
    if cond in ("random", "random_vit"):
        torch.manual_seed(seed)
        enc, head, loss = (cnn_encoder() if cond == "random" else PatchEncoder()).to(dev), None, None
    elif cond == "mae":
        enc, head, loss = mae.train(xtr_dev, seed, dev, steps=2 * steps if steps else mae.STEPS)
    else:
        enc, head, loss = two_views.train(cond, xtr_dev, seed, dev, steps=steps or two_views.STEPS)
    sync(dev)
    t_train = time.time() - t0
    enc.eval()
    fn = enc.features if isinstance(enc, PatchEncoder) else enc
    ftr, fte = feats(fn, xtr, dev), feats(fn, xte, dev)
    res["loss"] = loss
    if head is not None and cond != "mae":
        head.eval()
        res["proj_std"] = collapse_std(feats(lambda b: head(enc(b)), xte, dev))
    res["probe"] = evaluate(ftr, ytr, fte, yte, seed)
    sync(dev)
    res["train_sec"] = t_train
    return res, time.time() - t0


def line(cond, r):
    if cond == "supervised":
        return f"{NAMES[cond]}: test label 10개 {r[10]['test']:.3f}, 100개 {r[100]['test']:.3f}"
    s = f"{NAMES[cond]}: "
    if r["loss"] is not None:
        s += f"loss {r['loss']:.4f}, "
    if "proj_std" in r:
        s += f"projector std {r['proj_std']:.4f}, "
    p = r["probe"]
    s += "kNN " + "·".join(f"{p[n]['knn']:.3f}" for n in N_PER_CLASS)
    s += ", linear " + "·".join(f"{p[n]['linear']:.3f}" for n in N_PER_CLASS)
    return s


def time_only(data, dev, steps=20):
    _, _, xtr_dev = data
    for cond in ("simclr", "poscos", "dino", "dino_nc"):
        two_views.train(cond, xtr_dev, 0, dev, steps=3)
        sync(dev)
        t0 = time.time()
        two_views.train(cond, xtr_dev, 0, dev, steps=steps)
        sync(dev)
        print(f"시간 {NAMES[cond]}: step당 {(time.time() - t0) / steps * 1000:.1f} ms")
    t0 = time.time()
    mae.train(xtr_dev, 0, dev, steps=steps)
    sync(dev)
    print(f"시간 {NAMES['mae']}: step당 {(time.time() - t0) / steps * 1000:.1f} ms")


def summarize(results, seeds, conds):
    def stat(vals):
        return f"{statistics.mean(vals):.3f}({min(vals):.3f}~{max(vals):.3f})"
    print("\n요약: seed 평균(최솟값~최댓값). label 10·100·5,000개/class")
    for cond in conds:
        rs = [results[s][cond] for s in seeds]
        if cond == "supervised":
            print(f"{NAMES[cond]}: test 10개 {stat([r[10]['test'] for r in rs])}, 100개 {stat([r[100]['test'] for r in rs])}")
            continue
        knn = " · ".join(stat([r["probe"][n]["knn"] for r in rs]) for n in N_PER_CLASS)
        lin = " · ".join(stat([r["probe"][n]["linear"] for r in rs]) for n in N_PER_CLASS)
        extra = f", projector std {min(r['proj_std'] for r in rs):.4f}~{max(r['proj_std'] for r in rs):.4f}" \
            if "proj_std" in rs[0] else ""
        print(f"{NAMES[cond]}: linear {lin}; kNN {knn}{extra}")
    need = {"H1": ("simclr", "supervised"), "H2": ("simclr", "poscos", "dino_nc"), "H3": ("simclr", "random")}
    if all(c in conds for c in need["H1"]):
        d = [results[s]["simclr"]["probe"][10]["linear"] - results[s]["supervised"][10]["test"] for s in seeds]
        print(f"H1 (나) linear 10개 − (아) 10개: {min(d):.3f}~{max(d):.3f} → {'성립' if min(d) >= 0.1 else '성립하지 않음'}")
    if all(c in conds for c in need["H2"]):
        lo = max(max(results[s][c]["proj_std"] for s in seeds) for c in ("poscos", "dino_nc"))
        hi = min(results[s]["simclr"]["proj_std"] for s in seeds)
        print(f"H2 (다)·(마) projector std 최대 {lo:.4f}, (나) 최소 {hi:.4f} → "
              f"{'성립' if lo < 0.01 and hi > 0.05 else '성립하지 않음'}")
    if all(c in conds for c in need["H3"]):
        d = [results[s]["simclr"]["probe"][5000]["knn"] - results[s]["random"]["probe"][5000]["knn"] for s in seeds]
        print(f"H3 (나) kNN 5,000개 − (가) kNN 5,000개: {min(d):.3f}~{max(d):.3f} → {'성립' if min(d) > 0 else '성립하지 않음'}")
    if "mae" in conds and "random_vit" in conds:
        for n in N_PER_CLASS:
            d = [results[s]["mae"]["probe"][n]["linear"] - results[s]["random_vit"]["probe"][n]["linear"] for s in seeds]
            k = [results[s]["mae"]["probe"][n]["knn"] - results[s]["random_vit"]["probe"][n]["knn"] for s in seeds]
            print(f"M2 label {n}개: (바) − (사) linear {min(d):.3f}~{max(d):.3f}, kNN {min(k):.3f}~{max(k):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    ap.add_argument("--only", nargs="+", default=list(NAMES))
    ap.add_argument("--steps", type=int, default=0, help="0이면 기본값(1,000, MAE 2,000, supervised 500)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    print("torch", torch.__version__, "device", dev.type, "threads", torch.get_num_threads(), "python", sys.version.split()[0])
    print("parameter: CNN encoder", count(cnn_encoder()), "· SimCLR projector", count(mlp(128, 128, 64)),
          "· DINO head", count(mlp(128, 128, 256)), "· ViT encoder", count(PatchEncoder()),
          "· MAE decoder", count(mae.Decoder()), "· linear probe", 128 * 10 + 10, "/", 64 * 10 + 10)
    t0 = time.time()
    (xtr, ytr), (xte, yte) = load_mnist()
    data = ((xtr, ytr), (xte, yte), xtr.to(dev))
    print(f"시간 데이터 읽기 {time.time() - t0:.1f}초")
    if a.time_only:
        time_only(data, dev)
        return
    results = {}
    t_all = time.time()
    for seed in a.seeds:
        results[seed] = {}
        for cond in a.only:
            r, sec = run_condition(cond, seed, data, dev, a.steps)
            results[seed][cond] = r
            print(f"seed {seed} {line(cond, r)}", flush=True)
            print(f"시간 seed {seed} {cond}: {sec:.1f}초" + (f"(학습 {r['train_sec']:.1f}초)" if "train_sec" in r else ""))
    summarize(results, a.seeds, a.only)
    print(f"시간 전체 {time.time() - t_all:.1f}초")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"최대 메모리 프로세스 {rss / 2**30:.2f}GB, MPS driver {mps_peak / 2**30:.2f}GB")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"seeds": a.seeds, "conds": a.only, "res": results}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
