#!/usr/bin/env python3
"""TICKET_01 - Step 1: generate and freeze the evaluation splits (seeds 43-52).

The splits are produced by the SAME code as every other split of the repo
(multiomics_kg_hgnn.pancancer_prediction.preprocessing.make_splits, i.e.
utils.split.generate_stratified_shuffle_indices: stratified 60/20/20) and written
to the usual place, data/training/splits/splits_seed_<S>/. "Freezing" them means
recording a SHA-256 fingerprint of every index file in a manifest that lives in
the repo, so that before every run anyone can check that the splits on disk are
exactly the ones the comparison was planned on.

Two modes (run from the repo root, inside the project env):

  --write   generate the missing splits, run all the checks below and, if they
            pass, write the manifest (default: resources/splits_manifest_ticket01.json)
            python scripts/backbone_comparison/freeze_splits.py --write

  (default) verify only: every split file must exist and match the manifest.
            Use it before the runs of Step 3.
            python scripts/backbone_comparison/freeze_splits.py

Checks done in --write mode:
  1. labels: data/training/molecular_subtype.csv matches the reference hash in
     resources/data_manifest.json (same patients and subtypes as the paper);
  2. determinism: each split is regenerated in a temporary folder and must be
     byte-identical to the file on disk (so splits created earlier, e.g. seeds
     43-46 by prepare_data.sh, are exactly what the code produces now);
  3. reference: where resources/data_manifest.json already holds a hash for a
     split file (seeds 42-46), the file must match it;
  4. partition: train/val/test are disjoint and together cover every patient once;
  5. stratification: every subtype appears in each part; sizes and the largest
     per-class deviation from the expected 60/20/20 count are reported;
  6. novelty: overlap of each test set with the tuning test set (seed 42) is reported.

Exit code: 0 if everything passes, 1 otherwise.
"""
import argparse
import importlib.util
import inspect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from multiomics_kg_hgnn.pancancer_prediction.preprocessing.make_splits import (  # noqa: E402
    make_splits, LABELS, SPLITS_ROOT)
from multiomics_kg_hgnn.utils.split import generate_stratified_shuffle_indices  # noqa: E402

# same hashing as scripts/verify_data.py (text files hashed with LF line endings)
_spec = importlib.util.spec_from_file_location("verify_data", REPO / "scripts" / "verify_data.py")
_vd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vd)
digest = _vd.digest

DATA_MANIFEST = REPO / "resources" / "data_manifest.json"
DEFAULT_MANIFEST = REPO / "resources" / "splits_manifest_ticket01.json"
LABEL_COLUMN = "icluster_cluster_assignment"
PARTS = ("train", "val", "test")
TUNING_SEED = 42
# split proportions: read from make_splits itself, so the regeneration uses exactly its defaults
_defaults = inspect.signature(make_splits).parameters
TEST_SIZE = _defaults["test_size"].default    # 0.2
VAL_SIZE = _defaults["val_size"].default      # 0.25 of the remaining 80% -> 20% of all
FRACTIONS = {"train": (1 - TEST_SIZE) * (1 - VAL_SIZE), "val": (1 - TEST_SIZE) * VAL_SIZE, "test": TEST_SIZE}


def split_file(seed, part, root=None):
    root = Path(root) if root else REPO / SPLITS_ROOT / f"splits_seed_{seed}"
    return root / f"common_trimmed_shuffle_index_{part}.tsv"


def rel(p):
    return Path(p).resolve().relative_to(REPO).as_posix()


def load(seed, part, root=None):
    return np.loadtxt(split_file(seed, part, root), dtype=int, ndmin=1)


def write_mode(seeds, manifest_path):
    ok = True
    labels_path = REPO / LABELS
    if not labels_path.exists():
        sys.exit(f"{LABELS} not found: run prepare_data.sh first.")
    ref = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))

    # 1. labels
    labels_hash = digest(labels_path)
    lab_ok = labels_hash == ref.get(LABELS)
    ok &= lab_ok
    y = pd.read_csv(labels_path)[LABEL_COLUMN].to_numpy()
    n, classes = len(y), np.unique(y)
    print(f"[labels] {LABELS}: {n} patients, {len(classes)} subtypes | "
          f"reference hash {'OK' if lab_ok else 'DIFFERENT -> not the published data'}")

    # generate missing splits with the repo's own entry point (skips existing ones)
    make_splits(seeds, labels_csv=str(labels_path), splits_root=str(REPO / SPLITS_ROOT))

    # tuning test set (seed 42): from disk, or regenerated in a temp folder if absent
    if split_file(TUNING_SEED, "test").exists():
        tuning_test = set(load(TUNING_SEED, "test"))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            generate_stratified_shuffle_indices(out_dir=tmp, labels_csv=str(labels_path),
                                                test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=TUNING_SEED)
            tuning_test = set(load(TUNING_SEED, "test", tmp))
    entries, rows = {}, []
    for seed in seeds:
        missing = [p for p in PARTS if not split_file(seed, p).exists()]
        if missing:  # make_splits skips a folder whose train file exists, even if incomplete
            print(f"[seed {seed}] INCOMPLETE: missing {missing} in "
                  f"{rel(split_file(seed, 'train').parent)} - delete the folder and rerun --write")
            ok = False
            continue
        # 2. determinism: regenerate in a temp folder and compare
        with tempfile.TemporaryDirectory() as tmp:
            generate_stratified_shuffle_indices(out_dir=tmp, labels_csv=str(labels_path),
                                                test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=seed)
            det_ok = all(digest(split_file(seed, p)) == digest(split_file(seed, p, tmp)) for p in PARTS)
        # 3. reference hashes (only where the repo already has them)
        ref_status = []
        for p in PARTS:
            key = rel(split_file(seed, p))
            if key in ref:
                ref_status.append(digest(split_file(seed, p)) == ref[key])
        ref_ok = all(ref_status)
        ref_txt = ("OK" if ref_ok else "DIFF") if ref_status else "n/a (new seed)"
        # 4. partition
        idx = {p: load(seed, p) for p in PARTS}
        allidx = np.concatenate([idx[p] for p in PARTS])
        part_ok = len(allidx) == n and len(np.unique(allidx)) == n and allidx.min() >= 0 and allidx.max() < n
        # 5. stratification
        strat_ok, max_dev = True, 0.0
        for p in PARTS:
            present, counts = np.unique(y[idx[p]], return_counts=True)
            strat_ok &= len(present) == len(classes)
            full = pd.Series(y).value_counts()
            exp = full.loc[present] * FRACTIONS[p]
            max_dev = max(max_dev, float(np.abs(counts - exp.to_numpy()).max()))
        # 6. novelty w.r.t. the tuning test set
        overlap = len(set(idx["test"]) & tuning_test) / len(idx["test"])

        seed_ok = det_ok and ref_ok and part_ok and strat_ok
        ok &= seed_ok
        rows.append((seed, *(len(idx[p]) for p in PARTS), det_ok, ref_txt, part_ok, strat_ok, max_dev, overlap, seed_ok))
        entries[str(seed)] = {p: {"file": rel(split_file(seed, p)), "n": int(len(idx[p])),
                                  "sha256": digest(split_file(seed, p))} for p in PARTS}

    print(f"\n{'seed':>4} {'train':>6} {'val':>5} {'test':>5}  {'determ.':8} {'ref. hash':15} "
          f"{'partition':9} {'strata':7} {'max dev':>7} {'test∩test42':>11}  result")
    for s, a, b, c, d, r, pt, st, md, ov, sk in rows:
        print(f"{s:>4} {a:>6} {b:>5} {c:>5}  {('OK' if d else 'DIFF'):8} {r:15} "
              f"{('OK' if pt else 'FAIL'):9} {('OK' if st else 'FAIL'):7} {md:7.2f} {ov:11.1%}  "
              f"{'PASS' if sk else 'FAIL'}")
    print("max dev = largest gap, in patients, between a subtype's count in a part and its "
          "expected 60/20/20 share (rounding: below ~1 is perfect stratification).")

    if not ok:
        print("\nOVERALL: FAIL - manifest NOT written.")
        return 1
    manifest = {
        "description": "TICKET_01 evaluation splits (seeds 43-52), frozen. "
                       "Generated by multiomics_kg_hgnn.pancancer_prediction.preprocessing.make_splits.",
        "labels": {"file": LABELS, "n_patients": int(n), "n_subtypes": int(len(classes)),
                   "sha256": labels_hash},
        "hash": "as scripts/verify_data.py (text, LF line endings)",
        "splits": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"\nOVERALL: PASS - manifest written to {rel(manifest_path)}")
    return 0


def verify_mode(manifest_path):
    if not manifest_path.exists():
        sys.exit(f"{rel(manifest_path)} not found: run with --write first.")
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    n_bad = 0
    lab = REPO / m["labels"]["file"]
    lab_ok = lab.exists() and digest(lab) == m["labels"]["sha256"]
    n_bad += not lab_ok
    print(f"{'OK  ' if lab_ok else 'BAD '} {m['labels']['file']}")
    for seed, parts in m["splits"].items():
        for p, e in parts.items():
            f = REPO / e["file"]
            good = f.exists() and digest(f) == e["sha256"]
            n_bad += not good
            print(f"{'OK  ' if good else ('DIFF' if f.exists() else 'MISS')} {e['file']}")
    print(f"\nOVERALL: {'PASS' if n_bad == 0 else f'FAIL ({n_bad} file(s))'}")
    return 0 if n_bad == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="generate, check and write the manifest")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(43, 53)))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()
    if TUNING_SEED in args.seeds:
        sys.exit("seed 42 is the tuning split: it must not be among the evaluation seeds.")
    manifest = Path(args.manifest).resolve()
    return write_mode(args.seeds, manifest) if args.write else verify_mode(manifest)


if __name__ == "__main__":
    sys.exit(main())
