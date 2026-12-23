#!/usr/bin/env bash
# TICKET_01 - Step 2: smoke test of the three backbones and of their homogeneous references
# (native: homo_sage, homo_gcn, homo_gt; derived: homo_rgcn, homo_hgt), then parameter
# count from the checkpoints.
#
# Smoke test = the ticket's mini-run: 2 epochs, 700 genes, split 43, through the normal
# pipeline (train_and_eval.sh -> feature selection -> graph template -> train.py). It only
# proves that a run goes through end to end; its macro-F1 means nothing.
# Every model uses the tuned config of ITS backbone (configs/config_kg_hgnn_<x>.yml; a
# control uses the one of the backbone it controls), with ONLY num_epochs changed to 2
# and a separate experiment name, so smoke runs never mix with real ones
# (results/ticket01_smoke_<model>/).
#
# Usage (from the repo root):
#   bash scripts/backbone_comparison/smoke_test.sh                     # ticket: 700 genes
#   MODELS="homo_gcn homo_gt" bash scripts/backbone_comparison/smoke_test.sh
# Knobs: MODELS (default: all eight), GENE_LEVELS (default "700"), SPLIT_SEED (default 43),
#        EPOCHS (default 2), ENV_NAME (default gnn).
set -euo pipefail

GENE_LEVELS="${GENE_LEVELS:-700}"
MODELS="${MODELS:-hetero_sage homo_sage rgcn homo_gcn homo_rgcn hgt homo_gt homo_hgt}"
SPLIT_SEED="${SPLIT_SEED:-43}"
EPOCHS="${EPOCHS:-2}"
ENV_NAME="${ENV_NAME:-gnn}"
EXP_NAME="ticket01_smoke"
py() { conda run --no-capture-output -n "$ENV_NAME" python -u "$@"; }

[ -f train_and_eval.sh ] || { echo "run this from the repo root" >&2; exit 1; }

# 0) the frozen splits must be intact (Step 1 manifest)
py scripts/backbone_comparison/freeze_splits.py

# 1) smoke configs: the tuned config of each backbone, only epochs and experiment name changed
#    (helper written to a temp .py: `conda run python -` with a heredoc is not portable)
SMOKE_DIR="$(mktemp -d)"
trap 'rm -rf "$SMOKE_DIR"' EXIT
cat > "$SMOKE_DIR/mkcfg.py" <<'PY'
import sys, yaml
src, dst, epochs, exp = sys.argv[1:5]
cfg = yaml.safe_load(open(src))
cfg["train"]["num_epochs"] = int(epochs)
cfg["project"]["experiment_name"] = exp
yaml.safe_dump(cfg, open(dst, "w"))
PY
base_config() {   # model -> tuned config of its backbone
    case "$1" in
        hetero_sage|homo_sage) echo configs/config_kg_hgnn_sage.yml ;;
        rgcn|homo_gcn|homo_rgcn) echo configs/config_kg_hgnn_rgcn.yml ;;
        hgt|homo_gt|homo_hgt)    echo configs/config_kg_hgnn_hgt.yml ;;
        *) echo "unknown model: $1" >&2; exit 1 ;;
    esac
}
for b in sage rgcn hgt; do
    py "$SMOKE_DIR/mkcfg.py" "configs/config_kg_hgnn_${b}.yml" "$SMOKE_DIR/smoke_${b}.yml" "$EPOCHS" "$EXP_NAME"
done

# 2) one run per (gene level, model) on split SPLIT_SEED
for genes in $GENE_LEVELS; do
    for m in $MODELS; do
        base="$(base_config "$m")"
        cfg="$SMOKE_DIR/smoke_$(basename "$base" .yml | sed 's/config_kg_hgnn_//').yml"
        echo ""
        echo "==================== smoke | $m | $genes genes | split $SPLIT_SEED | $EPOCHS epochs ===================="
        CONFIG="$cfg" START_SEED="$SPLIT_SEED" TOP_GENES="$genes" BACKBONE="$m" \
            ENV_NAME="$ENV_NAME" bash train_and_eval.sh --runs 1
    done
done

# 3) success criteria + parameter counts from the saved checkpoints
py scripts/backbone_comparison/count_params.py --exp-prefix "$EXP_NAME" \
    --genes $GENE_LEVELS --out docs/ticket01/step2_param_counts.md
