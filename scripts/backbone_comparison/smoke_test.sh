#!/usr/bin/env bash
# TICKET_01 - Step 2: smoke test of the homogeneous control (homo_sage) and of its
# heterogeneous counterpart (hetero_sage), then parameter count from the checkpoints.
#
# Smoke test = the ticket's mini-run: 2 epochs, split 43, through the normal pipeline
# (train_and_eval.sh -> feature selection -> graph template -> train.py). It only
# proves that a run goes through end to end; its macro-F1 means nothing.
# Both versions use the tuned hetero_sage config (configs/config_kg_hgnn_sage.yml),
# with ONLY num_epochs changed to 2 and a separate experiment name, so smoke runs
# never mix with real ones (results/ticket01_smoke_<backbone>/).
#
# Usage (from the repo root):
#   bash scripts/backbone_comparison/smoke_test.sh                  # 20 and 700 genes
#   GENE_LEVELS="20" bash scripts/backbone_comparison/smoke_test.sh  # ticket minimum
# Knobs: GENE_LEVELS (default "20 700"), BACKBONES (default "homo_sage hetero_sage"),
#        SPLIT_SEED (default 43), EPOCHS (default 2), BASE_CONFIG, ENV_NAME (default gnn).
set -euo pipefail

GENE_LEVELS="${GENE_LEVELS:-20 700}"
BACKBONES="${BACKBONES:-homo_sage hetero_sage}"
SPLIT_SEED="${SPLIT_SEED:-43}"
EPOCHS="${EPOCHS:-2}"
BASE_CONFIG="${BASE_CONFIG:-configs/config_kg_hgnn_sage.yml}"
ENV_NAME="${ENV_NAME:-gnn}"
EXP_NAME="ticket01_smoke"
py() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }

[ -f train_and_eval.sh ] || { echo "run this from the repo root" >&2; exit 1; }

# 0) the frozen splits must be intact (Step 1 manifest)
py scripts/backbone_comparison/freeze_splits.py

# 1) smoke config: the tuned hetero_sage config, only epochs and experiment name changed
#    (helper written to a temp .py: `conda run python -` with a heredoc is not portable)
SMOKE_CFG="$(mktemp --suffix=.yml)"
MKCFG="$(mktemp --suffix=.py)"
trap 'rm -f "$SMOKE_CFG" "$MKCFG"' EXIT
cat > "$MKCFG" <<'PY'
import sys, yaml
src, dst, epochs, exp = sys.argv[1:5]
cfg = yaml.safe_load(open(src))
cfg["train"]["num_epochs"] = int(epochs)
cfg["project"]["experiment_name"] = exp
yaml.safe_dump(cfg, open(dst, "w"))
PY
py "$MKCFG" "$BASE_CONFIG" "$SMOKE_CFG" "$EPOCHS" "$EXP_NAME"

# 2) one run per (gene level, backbone) on split SPLIT_SEED
for genes in $GENE_LEVELS; do
    for bb in $BACKBONES; do
        echo ""
        echo "==================== smoke | $bb | $genes genes | split $SPLIT_SEED | $EPOCHS epochs ===================="
        CONFIG="$SMOKE_CFG" START_SEED="$SPLIT_SEED" TOP_GENES="$genes" BACKBONE="$bb" \
            ENV_NAME="$ENV_NAME" bash train_and_eval.sh --runs 1
    done
done

# 3) success criteria + parameter counts from the saved checkpoints
py scripts/backbone_comparison/count_params.py --exp-prefix "$EXP_NAME" \
    --out docs/ticket01/step2_param_counts.md
