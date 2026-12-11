#!/usr/bin/env python3
"""TICKET_01 - Step 1: verify the three backbone configs against the Optuna studies.

For each backbone (hetero_sage, rgcn, hgt) this script:
  1. reads results/optuna/kg_hgnn_optuna_<backbone>/best.json and checks that it
     agrees with the best COMPLETE trial stored in study.db (no stale json);
  2. counts the trials per state (COMPLETE / RUNNING = interrupted / PRUNED / FAIL);
  3. compares every tuned hyperparameter in best.json with the matching field of
     configs/config_kg_hgnn_<sage|rgcn|hgt>.yml;
  4. checks that the readout in the config is the FULL one required by the ticket
     ([gene, pathway, GO_term, disease]) - a difference from the tuner's readout
     is EXPECTED and reported as such, not as an error;
  5. lists the training-"recipe" settings (everything that is not the backbone)
     that are shared by, or differ between, the three configs.

Usage (from the repo root, after unzipping the Optuna studies into results/optuna/):
    python scripts/backbone_comparison/check_backbone_configs.py
    python scripts/backbone_comparison/check_backbone_configs.py \
        --results-dir results/optuna --repo-root .

Exit code: 0 if every hyperparameter matches and every readout is full, 1 otherwise.
Dependencies: Python >= 3.8, PyYAML (already in the project environment).
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import yaml

BACKBONES = {"hetero_sage": "sage", "rgcn": "rgcn", "hgt": "hgt"}  # study -> config suffix
FULL_READOUT = ["gene", "pathway", "GO_term", "disease"]

# Optuna parameter name -> (config section, config key); section None = top level.
# Mapping taken from the search space in scripts/kg_hgnn/run_optuna.py.
PARAM_TO_CONFIG = {
    "hidden": ("model", "hidden"),
    "num_layers": ("model", "num_layers"),
    "heads": ("model", "heads"),
    "dropout": ("model", "dropout"),
    "readout_types": ("model", "readout_types"),
    "lr": ("train", "learning_rate"),
    "weight_decay": ("train", "weight_decay"),
    "class_weighted_loss": ("train", "class_weighted_loss"),
    "batch_size": ("data", "batch_size"),
    "scheduler": ("scheduler", "name"),
    "sampler_strategy": (None, "sampler_strategy"),
    "sampler_gamma": (None, "sampler_gamma"),
}

# Training-recipe settings compared across backbones (backbone architecture excluded).
RECIPE_KEYS = [
    ("data", "scaler"), ("data", "use_cnv"), ("data", "use_mirna"), ("data", "batch_size"),
    ("train", "num_epochs"), ("train", "learning_rate"), ("train", "weight_decay"),
    ("train", "class_weighted_loss"), ("early_stopping", "patience"),
    ("scheduler", "name"), (None, "sampler_strategy"), (None, "sampler_gamma"),
]


def get(cfg, section, key):
    return cfg.get(key) if section is None else cfg.get(section, {}).get(key)


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-12
    return a == b


def check_backbone(study, suffix, results_dir, repo_root):
    """Return (ok, config dict) after printing the per-backbone report."""
    sdir = results_dir / f"kg_hgnn_optuna_{study}"
    best = json.loads((sdir / "best.json").read_text())
    cfg_path = repo_root / "configs" / f"config_kg_hgnn_{suffix}.yml"
    cfg = yaml.safe_load(cfg_path.read_text())
    ok = True

    print(f"\n=== {study}  ({cfg_path.relative_to(repo_root)})")

    # 1-2. best.json vs study.db, trial states
    con = sqlite3.connect(sdir / "study.db")
    states = dict(con.execute("SELECT state, COUNT(*) FROM trials GROUP BY state").fetchall())
    db_best = con.execute(
        "SELECT t.number, v.value FROM trials t JOIN trial_values v ON t.trial_id = v.trial_id "
        "WHERE t.state = 'COMPLETE' ORDER BY v.value DESC LIMIT 1").fetchone()
    interrupted = [r[0] for r in con.execute(
        "SELECT number FROM trials WHERE state = 'RUNNING' ORDER BY number")]
    con.close()
    json_ok = db_best[0] == best["best_trial_number"] and same(db_best[1], best["best_value"])
    ok &= json_ok
    print(f"best trial: json #{best['best_trial_number']} ({best['best_value']:.4f}) | "
          f"study.db #{db_best[0]} ({db_best[1]:.4f}) -> {'OK' if json_ok else 'MISMATCH'}")
    print(f"trial states: {states}  | interrupted (RUNNING): {interrupted or 'none'}")

    # 3-4. hyperparameters and readout
    print(f"{'param':20s} {'optuna':44s} {'config':44s} result")
    for name, val in best["best_params"].items():
        section, key = PARAM_TO_CONFIG[name]
        cval = get(cfg, section, key)
        if name == "readout_types":
            val = val.split("+")
            full = cval == FULL_READOUT
            ok &= full
            res = ("OK (same, full)" if same(val, cval) and full else
                   "EXPECTED DIFF (config full)" if full else "ERROR: config readout not full")
        else:
            match = same(val, cval)
            ok &= match
            res = "OK" if match else "MISMATCH"
        print(f"{name:20s} {str(val):44s} {str(cval):44s} {res}")
    return ok, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results/optuna")
    ap.add_argument("--repo-root", default=".")
    args = ap.parse_args()
    repo_root = Path(args.repo_root).resolve()
    results_dir = (repo_root / args.results_dir).resolve()

    all_ok, cfgs = True, {}
    for study, suffix in BACKBONES.items():
        ok, cfgs[study] = check_backbone(study, suffix, results_dir, repo_root)
        all_ok &= ok

    # 5. training recipe across backbones
    print("\n=== training recipe across backbones")
    print(f"{'setting':32s} " + " ".join(f"{s:18s}" for s in BACKBONES) + " status")
    for section, key in RECIPE_KEYS:
        vals = [get(cfgs[s], section, key) for s in BACKBONES]
        status = "same" if all(same(v, vals[0]) for v in vals) else "DIFFERS"
        label = key if section is None else f"{section}.{key}"
        print(f"{label:32s} " + " ".join(f"{str(v):18s}" for v in vals) + f" {status}")
    print("note: sampler_gamma only matters when sampler_strategy == weighted.")

    print(f"\nOVERALL: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
