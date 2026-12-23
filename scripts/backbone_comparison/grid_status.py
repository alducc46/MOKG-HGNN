#!/usr/bin/env python3
"""TICKET_01 - Step 3: progress and timings of the comparison grid, WITHOUT test metrics.

The grid: 8 KG models (hetero_sage, rgcn, hgt; native homogeneous homo_sage, homo_gcn, homo_gt;
derived controls homo_rgcn, homo_hgt) + SH-kg, at 700 genes, x 10 frozen splits (43-52) = 90 cells. For every cell it looks for the newest finished run
(confusion_matrix.csv present) in results/ticket01_kg_<model>/ or results/ticket01_shkg/ and
reads ONLY history.csv: epochs actually trained (early stopping) and seconds per epoch.
Test metrics are deliberately not printed: they are read once, in Step 4.

Usage (from the repo root):
    python scripts/backbone_comparison/grid_status.py             # summary per model x level
    python scripts/backbone_comparison/grid_status.py --cells     # also one line per cell
    python scripts/backbone_comparison/grid_status.py --csv results/ticket01/grid_status.csv
Exit code 0 when all 90 cells are done, 1 otherwise.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st
import sys

MODELS = ["hetero_sage", "homo_sage", "rgcn", "homo_gcn", "homo_rgcn", "hgt", "homo_gt", "homo_hgt", "sh_kg"]
LEVELS = [700]                     # 700 genes only (decided with Giovanni)
SEEDS = list(range(43, 53))
EXP = {m: f"ticket01_kg_{m}" for m in MODELS if m != "sh_kg"} | {"sh_kg": "ticket01_shkg"}


def cell_of(cfg):
    tpl, split = str(cfg["data"]["template_path"]), str(cfg["data"]["split_dir"])
    g = re.search(r"/g(\d+)_[^/]*_seed(\d+)/", tpl)
    s = re.search(r"splits_seed_(\d+)$", split.rstrip("/"))
    if not (g and s) or g.group(2) != s.group(1):
        return None
    return int(g.group(1)), int(s.group(1))


def scan(results_dir):
    """{(model, level, seed): info} for finished runs; plus unfinished run folders."""
    done, unfinished = {}, []
    for m in MODELS:
        for d in sorted(glob.glob(os.path.join(results_dir, EXP[m], "*", ""))):
            try:
                cfg = json.load(open(os.path.join(d, "config.json")))
            except (OSError, ValueError):
                unfinished.append((m, d))
                continue
            cell = cell_of(cfg)
            if cell is None:
                continue
            if not os.path.exists(os.path.join(d, "confusion_matrix.csv")):
                unfinished.append((m, d))
                continue
            with open(os.path.join(d, "history.csv")) as fh:
                hist = list(csv.DictReader(fh))
            secs = [float(h["epoch_seconds"]) for h in hist]
            info = {"run_dir": d, "epochs": len(secs), "s_per_epoch": st.mean(secs) if secs else 0.0,
                    "train_min": sum(secs) / 60, "max_epochs": int(cfg["train"]["num_epochs"])}
            done[(m, *cell)] = info                      # sorted by timestamp: newest wins
    return done, unfinished


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--cells", action="store_true", help="one line per cell")
    ap.add_argument("--csv", help="write the per-cell table to this CSV")
    a = ap.parse_args()

    done, unfinished = scan(a.results_dir)
    total = len(MODELS) * len(LEVELS) * len(SEEDS)
    print(f"TICKET_01 grid: {len(done)}/{total} cells done "
          f"(test metrics are not shown here: they are read in Step 4)\n")
    print(f"{'model':12s} {'genes':>5s} {'done':>6s} {'epochs (min/med/max)':>21s} "
          f"{'s/epoch':>8s} {'train min (med/max)':>20s}  missing splits")
    for m in MODELS:
        for g in LEVELS:
            cells = [done[(m, g, s)] for s in SEEDS if (m, g, s) in done]
            missing = [s for s in SEEDS if (m, g, s) not in done]
            if cells:
                ep = [c["epochs"] for c in cells]
                tm = [c["train_min"] for c in cells]
                ep_txt = f"{min(ep)}/{st.median(ep):g}/{max(ep)}"
                sp_txt = f"{st.mean(c['s_per_epoch'] for c in cells):.1f}"
                tm_txt = f"{st.median(tm):.0f}/{max(tm):.0f}"
            else:
                ep_txt = sp_txt = tm_txt = "-"
            miss = "none" if not missing else ",".join(map(str, missing))
            print(f"{m:12s} {g:5d} {len(cells):>3d}/10 {ep_txt:>21s} {sp_txt:>8s} {tm_txt:>20s}  {miss}")

    rows = [{"model": m, "genes": g, "split": s, **{k: v for k, v in done[(m, g, s)].items()}}
            for m in MODELS for g in LEVELS for s in SEEDS if (m, g, s) in done]
    if a.cells:
        print(f"\n{'model':12s} {'genes':>5s} {'split':>5s} {'epochs':>7s} {'s/epoch':>8s} {'train min':>9s}  run")
        for r in rows:
            print(f"{r['model']:12s} {r['genes']:5d} {r['split']:5d} {r['epochs']:4d}/{r['max_epochs']:<3d}"
                  f"{r['s_per_epoch']:8.1f} {r['train_min']:9.1f}  {r['run_dir']}")
    if unfinished:
        print(f"\n{len(unfinished)} unfinished run folder(s) (interrupted or still running):")
        for m, d in unfinished:
            print(f"  {m:12s} {d}")
    if a.csv:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["model", "genes", "split", "epochs", "max_epochs",
                                               "s_per_epoch", "train_min", "run_dir"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nper-cell table written to {a.csv}")
    return 0 if len(done) == total else 1


if __name__ == "__main__":
    sys.exit(main())
