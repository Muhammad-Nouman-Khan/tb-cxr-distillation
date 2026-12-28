"""
Retrain the supervised (no-KD) baseline for seed 42.

The baselines for seeds 0 and 7 were already trained a second time during the T/alpha
ablation (ensure_plain_baseline in kd_tb_phase3_ablation.py). Seed 42 was skipped there
because its Phase 3 checkpoint already existed. This script repeats seed 42 with exactly
the same code path: same split, same settings, set_seed(42) right before the model is built.

Nothing that already exists is changed. New files only:
    results_baseline_retrain_s42.csv
    results_cpu_timing_check.csv
    checkpoints_p3_retrain/<student>_plain_s42.pt

Run from the project folder:
    caffeinate -i ./venv/bin/python retrain_baseline_s42.py          # EfficientNet-Lite0 only
    caffeinate -i ./venv/bin/python retrain_baseline_s42.py --all    # all four students
A student that is already in the results file is skipped, so each baseline is trained once.
"""
import argparse, os, platform, time
import pandas as pd
import torch
import kd_tb_phase3_ablation as p3

SEED = 42
OUT, TIMING = "results_baseline_retrain_s42.csv", "results_cpu_timing_check.csv"
CKPT = "checkpoints_p3_retrain"
ORDER = ["efficientnet_lite0", "ghostnet_100", "shufflenet_v2_x1_0", "mobilenetv3_small"]


def cpu_ms(model, n=50, warmup=10):
    model = model.to("cpu").eval()
    x = torch.rand(1, 3, p3.IMG_SIZE, p3.IMG_SIZE)
    with torch.no_grad():
        for _ in range(warmup): model(x)
        t0 = time.perf_counter()
        for _ in range(n): model(x)
    return (time.perf_counter() - t0) / n * 1000


def timing_check():
    if os.path.exists(TIMING):
        return
    default = torch.get_num_threads()
    rows = []
    for threads in sorted({default, 1}, reverse=True):
        torch.set_num_threads(threads)
        for name in ["deit_tiny", "mobilenetv3_small"]:
            rows.append(dict(model=name, threads=threads, cpu_ms=round(cpu_ms(p3.make_model(name)), 1),
                             onednn=torch.backends.mkldnn.is_available(),
                             torch=torch.__version__, system=platform.platform()))
    torch.set_num_threads(default)
    pd.DataFrame(rows).to_csv(TIMING, index=False)
    print("\n=== CPU time per image ===\n" + pd.DataFrame(rows).to_string(index=False), flush=True)


def retrain(name):
    p3.set_seed(SEED); sp = p3.make_splits(SEED)
    p3.set_seed(SEED)                       # same position as in ensure_plain_baseline
    t0 = time.time()
    model = p3.fit(p3.make_model(name), f"{name}-plain s{SEED} (retrain)", sp, mode="plain")
    out = p3.evaluate(model, sp["test_loader"])
    os.makedirs(CKPT, exist_ok=True)
    torch.save(model.state_dict(), f"{CKPT}/{name}_plain_s{SEED}.pt")
    row = dict(seed=SEED, model=name, condition="no_kd_retrained", auc=out["auc"], f1=out["f1"],
               recall=out["recall"], accuracy=out["accuracy"], ece=out["ece"], brier=out["brier"],
               minutes=round((time.time() - t0) / 60, 1), device=str(p3.DEVICE))
    pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)


def summary():
    new = pd.read_csv(OUT).set_index("model")["auc"]
    per = pd.read_csv("results_phase3_per_seed.csv")
    old = per[per.condition == "no_kd"].set_index(["model", "seed"])["auc"]
    chk = pd.read_csv("results_phase3_why_auc_check_allseeds.csv").set_index("tag")["auc"]
    grid = pd.read_csv("results_phase3_ablation.csv")
    print("\n=== KD grid against each set of baselines ===")
    for name in new.index:
        sets = {"original": {s: old[(name, s)] for s in (42, 0, 7)}}
        rep = {s: chk[f"{name}_plain_s{s}"] for s in (0, 7)}
        sets["seeds 0, 7 retrained"] = {42: old[(name, 42)], **rep}
        sets["all three retrained"] = {42: new[name], **rep}
        g = grid[grid.model == name]
        print(f"\n{name}: seed 42 original {old[(name, 42)]:.4f}, retrained {new[name]:.4f}")
        for label, b in sets.items():
            d = (g.auc - g.seed.map(b)).groupby([g["T"], g["alpha"]]).mean()
            print(f"  {label:22s} mean change {d.mean():+.4f}, improved in {(d > 0).sum()} of {len(d)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also retrain the other three students")
    args = ap.parse_args()
    print(f"device={p3.DEVICE} | torch {torch.__version__} | images {len(p3.df)}", flush=True)
    assert len(p3.df) == 800, "Run this from the tb-project folder."
    timing_check()
    done = set(pd.read_csv(OUT)["model"]) if os.path.exists(OUT) else set()
    for name in (ORDER if args.all else ORDER[:1]):
        if name in done:
            print(f"{name}: already retrained, skipping")
        else:
            retrain(name)
    summary()
