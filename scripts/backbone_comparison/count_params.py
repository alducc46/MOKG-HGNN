#!/usr/bin/env python3
"""TICKET_01 - Step 2: smoke-test verdict and parameter counts from the saved runs.

Pairs: backbone vs native homogeneous network (hetero_sage/homo_sage, rgcn/homo_gcn, hgt/homo_gt)
and vs derived control (rgcn/homo_rgcn, hgt/homo_hgt).

The number of parameters does not depend on training (only their values do), so it
is read EXACTLY from each smoke run's checkpoint (model_best.pt, a state_dict): every
tensor is a learned parameter (the model has no buffers), grouped by the top-level
module - encoder / backbone / classifier. Nothing is re-instantiated, so the counts
are those of the model that actually ran, on that run's graph.

For each run found it also checks the smoke-test success criteria:
  every artifact a run writes is there (model_best.pt, config.json, history.csv,
  metrics.json, graph_info.json, confusion_matrix.csv), history.csv has as many
  epochs as configured, and losses / metrics are finite numbers.

Usage (from the repo root; smoke_test.sh calls it at the end):
    python scripts/backbone_comparison/count_params.py --exp-prefix ticket01_smoke \
        --out docs/ticket01/step2_param_counts.md
    python scripts/backbone_comparison/count_params.py --run-dirs results/x/RUN1 results/y/RUN2
When several runs share (backbone, genes, split), the newest one is used.
Exit code 0 if every run passes the smoke criteria.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch

REQUIRED = ["model_best.pt", "config.json", "history.csv", "metrics.json",
            "graph_info.json", "confusion_matrix.csv"]
GROUPS = ["encoder", "backbone", "classifier"]


def finite(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


PAIRS = [("hetero_sage", "homo_sage"), ("rgcn", "homo_gcn"), ("hgt", "homo_gt"),
         ("rgcn", "homo_rgcn"), ("hgt", "homo_hgt")]
ORDER = ["hetero_sage", "homo_sage", "rgcn", "homo_gcn", "homo_rgcn", "hgt", "homo_gt", "homo_hgt"]


def relation_weight_sets(sd):
    """Relation-specific weight sets in the first backbone layer, read from the keys:
    HGT -> one prior p_rel per relation; RGCN -> first dim of the relation weight (or of
    the basis coefficients); hetero SAGE -> one SAGEConv per relation; plain SAGE -> 1."""
    pre = "backbone.convs.0."
    p_rel = [k for k in sd if k.startswith(pre + "p_rel.")]
    if p_rel:
        return len(p_rel)
    if pre + "comp" in sd:                                        # RGCN with basis decomposition
        return int(sd[pre + "comp"].shape[0])
    if pre + "weight" in sd and sd[pre + "weight"].dim() == 3:   # RGCN: (relations, in, out)
        return int(sd[pre + "weight"].shape[0])
    per_rel = [k for k in sd if k.startswith(pre + "convs.") and k.endswith("lin_l.weight")]
    if per_rel:
        return len(per_rel)
    if pre + "lin_l.weight" in sd or pre + "lin.weight" in sd or pre + "lin_query.weight" in sd:
        return 1                                     # one untyped SAGE / GCN / Transformer operator
    return None


def inspect(run_dir):
    run_dir = Path(run_dir)
    missing = [f for f in REQUIRED if not (run_dir / f).exists()]
    info = {"run_dir": str(run_dir), "missing": missing, "ok": not missing}
    if missing:
        return info
    cfg = json.load(open(run_dir / "config.json"))
    tpl = str(cfg["data"].get("template_path", ""))
    m_g, m_s = re.search(r"/g(\d+)_", tpl), re.search(r"_seed(\d+)", tpl)
    info.update(backbone=cfg["model"].get("backbone"),
                genes=int(m_g.group(1)) if m_g else None,
                split=int(m_s.group(1)) if m_s else None,
                hidden=cfg["model"].get("hidden"), layers=cfg["model"].get("num_layers"),
                epochs_cfg=int(cfg["train"].get("num_epochs")))
    with open(run_dir / "history.csv") as fh:
        hist = list(csv.DictReader(fh))
    metrics = json.load(open(run_dir / "metrics.json"))
    graph = json.load(open(run_dir / "graph_info.json"))
    info.update(epochs_run=len(hist), num_relations=graph.get("num_relations"),
                num_nodes=sum(graph.get("num_nodes", {}).values()),
                epoch_seconds=[float(h["epoch_seconds"]) for h in hist])
    numbers_ok = all(finite(h[k]) for h in hist for k in ("train_loss", "val_loss")) and \
        all(finite(v) for v in metrics.values())
    info["ok"] = info["epochs_run"] == info["epochs_cfg"] and numbers_ok

    sd = torch.load(run_dir / "model_best.pt", map_location="cpu", weights_only=True)
    counts = defaultdict(int)
    for k, t in sd.items():
        counts[k.split(".", 1)[0]] += t.numel()
    info["params"] = {g: counts.get(g, 0) for g in GROUPS}
    info["params"]["total"] = sum(counts.values())
    info["rel_sets"] = relation_weight_sets(sd)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--exp-prefix", default="ticket01_smoke",
                    help="experiment folders results/<prefix>_<backbone>/ to scan")
    ap.add_argument("--run-dirs", nargs="*", help="explicit run folders (skip the scan)")
    ap.add_argument("--genes", type=int, nargs="*", help="keep only these gene levels (default: all)")
    ap.add_argument("--out", help="also write the table (markdown) to this file")
    args = ap.parse_args()

    dirs = args.run_dirs or sorted(glob.glob(os.path.join(args.results_dir, f"{args.exp_prefix}_*", "*", "")))
    if not dirs:
        sys.exit("no run folders found")
    newest = {}
    for d in dirs:                                   # sorted by timestamp -> last one wins
        r = inspect(d)
        newest[(r.get("backbone"), r.get("genes"), r.get("split"), d if r["missing"] else "")] = r
    order = {m: i for i, m in enumerate(ORDER)}
    runs = [r for r in newest.values() if r["missing"] or not args.genes or r.get("genes") in args.genes]
    runs = sorted(runs, key=lambda r: (-(r.get("genes") or 0), order.get(r.get("backbone"), 99)))

    lines = ["## Smoke test", "",
             "| Backbone | Geni | Split | Epoche (eseguite/attese) | s/epoca | Relazioni | Esito | Run |",
             "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["missing"]:
            lines.append(f"| ? | ? | ? | - | - | - | FAIL: missing {', '.join(r['missing'])} | `{r['run_dir']}` |")
            continue
        sec = "/".join(f"{s:.1f}" for s in r["epoch_seconds"])
        lines.append(f"| {r['backbone']} | {r['genes']} | {r['split']} | {r['epochs_run']}/{r['epochs_cfg']} "
                     f"| {sec} | {r['num_relations']} | {'PASS' if r['ok'] else 'FAIL'} | `{r['run_dir']}` |")

    lines += ["", "## Numero di parametri (dal checkpoint)", "",
              "| Geni | Modello | Pesi per relazione (strato 1) | Encoder | Backbone | Classificatore | Totale |",
              "|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["missing"]:
            continue
        p = r["params"]
        lines.append(f"| {r['genes']} | {r['backbone']} | {r['rel_sets']} | {p['encoder']:,} "
                     f"| {p['backbone']:,} | {p['classifier']:,} | {p['total']:,} |")
    by_level = defaultdict(dict)
    for r in runs:
        if not r["missing"]:
            by_level[r["genes"]][r["backbone"]] = r["params"]
    ratios = []
    for g, d in sorted(by_level.items()):
        for het, homo in PAIRS:
            if het in d and homo in d:
                h, o = d[het], d[homo]
                ratios.append(f"- {g} geni, {het} / {homo}: backbone {h['backbone'] / o['backbone']:.1f}x; "
                              f"modello intero {h['total'] / o['total']:.2f}x")
    if ratios:
        lines += ["", "Rapporti:", ""] + ratios
    text = "\n".join(lines)
    print(text)
    all_ok = all(r["ok"] for r in runs)
    print(f"\nOVERALL smoke test: {'PASS' if all_ok else 'FAIL'} ({len(runs)} run)")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"table written to {args.out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
