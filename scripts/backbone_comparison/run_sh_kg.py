#!/usr/bin/env python3
"""TICKET_01 - Step 3: SH-kg (features-only MLP, MOKG-HGNN recipe), PAIRED with the KG runs.

SH-kg is the arm `sh_kg` of the factorial study (scripts/four_arms/): the shallow branch of
MOGNN-TF alone (models.HeteroShallowOnly), trained by the ORIGINAL MOKG-HGNN runner with the
model class swapped for the duration of the run. This script uses exactly that model and that
runner, but instead of the four_arms panels/templates (built for splits 42-46 by a different
feature-selection path) it takes everything from the finished **hetero_sage** run of the
same (level, split) of the ticket grid (results/ticket01_kg_hetero_sage/):

  * same split, same gene/TF/miRNA panel, same graph template and node files -> the panel
    is identical BY CONSTRUCTION, which is what makes the KG vs SH-kg comparison paired;
  * same recipe: that run's config is configs/config_kg_hgnn_sage.yml, which is identical
    to configs/best_model_config.yml (the four_arms recipe) apart from the experiment name.

Only the experiment name (ticket01_shkg) and a recorded `model.arm: sh_kg` change. After the
run a panel_check.json in the run folder records the pairing and checks it file by file.

Usage (from the repo root, project env):
    python scripts/backbone_comparison/run_sh_kg.py --level 700 --seed 43
    python scripts/backbone_comparison/run_sh_kg.py --level 700 --seed 43 --dry-run
Resumable: if a finished SH-kg run with the same config exists, it is reported and skipped.
"""
import argparse
import copy
import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "benchmark" / "MOGNN-TF", REPO / "scripts" / "four_arms"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.chdir(REPO)

KG_EXP = "ticket01_kg_hetero_sage"
SH_EXP = "ticket01_shkg"
RESULTS = "results"


def is_done(d):
    return os.path.exists(os.path.join(d, "confusion_matrix.csv"))


def cell_of(cfg):
    """(level, split seed) of a run config, from its template path and split dir."""
    tpl, split = str(cfg["data"]["template_path"]), str(cfg["data"]["split_dir"])
    g = re.search(r"/g(\d+)_[^/]*_seed(\d+)/", tpl)
    s = re.search(r"splits_seed_(\d+)$", split.rstrip("/"))
    if not (g and s) or g.group(2) != s.group(1):
        return None
    return int(g.group(1)), int(s.group(1))


def find_kg_run(level, seed):
    """Newest FINISHED hetero_sage run of the ticket grid for this cell."""
    for d in sorted(glob.glob(os.path.join(RESULTS, KG_EXP, "*", "")), reverse=True):
        try:
            cfg = json.load(open(os.path.join(d, "config.json")))
        except (OSError, ValueError):
            continue
        if is_done(d) and cell_of(cfg) == (level, seed):
            return Path(d), cfg
    return None, None


def find_done_sh(cfg):
    for d in sorted(glob.glob(os.path.join(RESULTS, SH_EXP, "*", "")), reverse=True):
        try:
            if is_done(d) and json.load(open(os.path.join(d, "config.json"))) == cfg:
                return Path(d)
        except (OSError, ValueError):
            continue
    return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def panel_files(cfg):
    """Files that define the panel/graph of a run: the template and the node lists."""
    hdir = Path(cfg["data"]["hetero_dir"])
    files = [Path(cfg["data"]["template_path"])] + sorted(hdir.glob("node_*.csv"))
    return {str(f).replace("\\", "/"): sha256(f) for f in files}


def recipe(cfg):
    """Everything of a run config except its name and the recorded arm label."""
    c = copy.deepcopy(cfg)
    c["project"].pop("experiment_name", None)
    c["model"].pop("arm", None)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dry-run", action="store_true", help="check the pairing, build the model, run nothing")
    a = ap.parse_args()

    kg_dir, kg_cfg = find_kg_run(a.level, a.seed)
    if kg_dir is None:
        sys.exit(f"[sh_kg] no finished hetero_sage run for {a.level} genes / split {a.seed} in "
                 f"{RESULTS}/{KG_EXP}/: run that cell first (run_cell.sh hetero_sage {a.level} {a.seed}).")
    cfg = copy.deepcopy(kg_cfg)
    cfg["project"]["experiment_name"] = SH_EXP
    cfg["model"]["arm"] = "sh_kg"          # recorded only; the runner ignores it
    print(f"[sh_kg] {a.level} genes | split {a.seed} | paired with {kg_dir}")

    done = find_done_sh(cfg)
    if done:
        print(f"[sh_kg] already done with the same config -> {done}")
        return 0

    import torch
    import models                                                   # scripts/four_arms/models.py
    from multiomics_kg_hgnn.pancancer_prediction.experiments import runner

    template = torch.load(cfg["data"]["template_path"], weights_only=False)
    num_nodes = {nt: int(template[nt].num_nodes) for nt in template.node_types}
    print(f"[sh_kg] nodes in the MLP input: " +
          ", ".join(f"{t} {num_nodes[t]}" for t in models.SHALLOW_TYPES if t in num_nodes))
    kg_panel = panel_files(kg_cfg)

    if a.dry_run:
        feature_dims = {"gene": 2, "TF": 2, "miRNA": 1}          # as in the real data
        m = models.HeteroShallowOnly(num_nodes=num_nodes, feature_dims=feature_dims,
                                     num_classes=27, dropout=float(cfg["model"]["dropout"]))
        print(f"[sh_kg] dry-run: model built, {sum(p.numel() for p in m.parameters()):,} parameters "
              f"| panel files {len(kg_panel)} | would write to {RESULTS}/{SH_EXP}/")
        return 0

    original = runner.HeteroMultiScaleGNN
    runner.HeteroMultiScaleGNN = models.mokg_factory("sh_kg", num_nodes)
    try:
        res = runner.run_experiment(copy.deepcopy(cfg))
    finally:
        runner.HeteroMultiScaleGNN = original

    run_dir = Path(res["run_dir"])
    sh_cfg = json.load(open(run_dir / "config.json"))
    sh_panel = panel_files(sh_cfg)
    check = {
        "level": a.level, "split_seed": a.seed,
        "paired_with": str(kg_dir).replace("\\", "/"),
        "same_split_dir": sh_cfg["data"]["split_dir"] == kg_cfg["data"]["split_dir"],
        "same_template": sh_cfg["data"]["template_path"] == kg_cfg["data"]["template_path"],
        "same_panel_files": sh_panel == kg_panel,
        "same_recipe": recipe(sh_cfg) == recipe(kg_cfg),
        "panel_files_sha256": sh_panel,
        "model": "scripts/four_arms/models.py::HeteroShallowOnly",
    }
    check["paired"] = all(check[k] for k in ("same_split_dir", "same_template", "same_panel_files", "same_recipe"))
    (run_dir / "panel_check.json").write_text(json.dumps(check, indent=1) + "\n")
    print(f"[sh_kg] panel check: {'PAIRED' if check['paired'] else 'NOT PAIRED'} -> {run_dir}/panel_check.json")
    return 0 if check["paired"] else 1


if __name__ == "__main__":
    sys.exit(main())
