#!/usr/bin/env bash
# TICKET_01 - Step 3: run ONE cell of the comparison grid (model x gene level x split).
#
#   bash scripts/backbone_comparison/run_cell.sh MODEL LEVEL SPLIT_SEED
#     MODEL      hetero_sage | rgcn | hgt               (regime KG, via train_and_eval.sh)
#                homo_sage | homo_gcn | homo_gt         (native homogeneous references, idem)
#                homo_rgcn | homo_hgt                   (derived homogeneous controls, idem)
#                sh_kg                                  (features-only MLP, via run_sh_kg.py)
#     LEVEL      number of genes (the ticket grid uses 700 only)
#     SPLIT_SEED one of the frozen evaluation splits 43-52
#
# Regime KG: the frozen, tuned config of the backbone (configs/config_kg_hgnn_<x>.yml; a
# control uses the one of the backbone it controls) with ONLY the experiment name changed, so the ticket's
# runs never mix with older ones: results/ticket01_kg_<model>/<timestamp>/. Full training
# (300 epochs, patience 50 - from the config), model seed 2025 (train_and_eval default).
# Runs with --resume: a cell already finished with the same config is skipped, so a
# requeued or relaunched job only redoes what is missing.
# SH-kg needs the hetero_sage run of the same (LEVEL, SPLIT_SEED): it reuses its graph,
# panel, split and recipe (see run_sh_kg.py).
#
# Cluster-agnostic: on a Slurm cluster call it from an array job (one task = one cell).
# Knobs: ENV_NAME (default gnn), DRY_RUN=1 (print what would run, run nothing).
set -euo pipefail

MODEL="${1:?usage: run_cell.sh MODEL LEVEL SPLIT_SEED}"
LEVEL="${2:?usage: run_cell.sh MODEL LEVEL SPLIT_SEED}"
SEED="${3:?usage: run_cell.sh MODEL LEVEL SPLIT_SEED}"
ENV_NAME="${ENV_NAME:-gnn}"
DRY_RUN="${DRY_RUN:-0}"
EXP_NAME="ticket01_kg"
CFG_DIR="results/ticket01/configs"
py() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }

[ -f train_and_eval.sh ] || { echo "run this from the repo root" >&2; exit 1; }
case "$SEED" in 4[3-9]|5[0-2]) ;; *) echo "split seed must be in 43-52 (frozen evaluation splits), got $SEED" >&2; exit 1 ;; esac

echo "=== TICKET_01 cell | model $MODEL | $LEVEL genes | split $SEED | $(date '+%F %T')"

# the frozen evaluation splits must be intact (Step 1 manifest)
if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] py scripts/backbone_comparison/freeze_splits.py"
else
    py scripts/backbone_comparison/freeze_splits.py | tail -1
fi

case "$MODEL" in
    hetero_sage|homo_sage) BASE=configs/config_kg_hgnn_sage.yml ;;
    rgcn|homo_gcn|homo_rgcn) BASE=configs/config_kg_hgnn_rgcn.yml ;;
    hgt|homo_gt|homo_hgt)    BASE=configs/config_kg_hgnn_hgt.yml ;;
    sh_kg)
        if [ "$DRY_RUN" = "1" ]; then
            py scripts/backbone_comparison/run_sh_kg.py --level "$LEVEL" --seed "$SEED" --dry-run
        else
            py scripts/backbone_comparison/run_sh_kg.py --level "$LEVEL" --seed "$SEED"
        fi
        exit 0 ;;
    *) echo "unknown model: $MODEL" >&2; exit 1 ;;
esac

# derived config: the frozen one, experiment name changed only. Deterministic content and
# atomic write (tmp + mv), so concurrent tasks of the same model never read half a file and
# --resume keeps recognising finished runs.
mkdir -p "$CFG_DIR"
DERIVED="$CFG_DIR/kg_${MODEL}.yml"
MKCFG="$(mktemp --suffix=.py)"
trap 'rm -f "$MKCFG"' EXIT
cat > "$MKCFG" <<'PY'
import os, sys, yaml
src, dst, exp = sys.argv[1:4]
cfg = yaml.safe_load(open(src))
cfg["project"]["experiment_name"] = exp
tmp = f"{dst}.tmp.{os.getpid()}"
yaml.safe_dump(cfg, open(tmp, "w"), sort_keys=True)
os.replace(tmp, dst)
PY
py "$MKCFG" "$BASE" "$DERIVED" "$EXP_NAME"

CMD=(env CONFIG="$DERIVED" BACKBONE="$MODEL" START_SEED="$SEED" TOP_GENES="$LEVEL"
     ENV_NAME="$ENV_NAME" bash train_and_eval.sh --runs 1 --resume)
if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] ${CMD[*]}"
else
    "${CMD[@]}"
fi
echo "=== cell done | model $MODEL | $LEVEL genes | split $SEED | $(date '+%F %T')"
