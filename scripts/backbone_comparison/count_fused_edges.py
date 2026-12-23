#!/usr/bin/env python3
"""TICKET_01 - Step 2: what happens to the edges when the relation types are fused.

The homogeneous models (homo_sage, homo_gcn, homo_gt, homo_rgcn, homo_hgt) merge the edges
of all relations into ONE untyped edge set. If two relations connect the same ordered pair
of nodes, the pair appears twice in the fused set: a duplicate, which weighs twice in a mean
(SAGE, RGCN) or in the GCN degree normalisation, and is attended twice by a Transformer.
This script measures it on the REAL graph templates, the same files the runs use.

For every template it reports: edges per relation; total fused edges; distinct ordered node
pairs; duplicates WITHIN a relation and ACROSS relations (with the relation pairs that cause
them); self loops (GCNConv adds its own, so existing ones count twice there).

Usage (from the repo root, project env; CPU, seconds):
    python scripts/backbone_comparison/count_fused_edges.py                        # 700 genes, splits 43-52
    python scripts/backbone_comparison/count_fused_edges.py --templates path/a.pt path/b.pt
    python scripts/backbone_comparison/count_fused_edges.py --out docs/ticket01/step2_fused_edges.md
"""
import argparse
import glob
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def fused_edge_stats(template):
    """Duplicate / self-loop statistics of the fused (homogenized) edge set of a HeteroData."""
    node_types, edge_types = template.metadata()
    offsets, cursor = {}, 0
    for nt in node_types:                                   # same layout as _homogenize
        offsets[nt] = cursor
        cursor += int(template[nt].num_nodes)
    n = cursor
    pair_ids, rel_ids, per_rel = [], [], {}
    within = 0
    self_loops = 0
    for r, (s, rel, t) in enumerate(edge_types):
        ei = template[s, rel, t].edge_index
        src = ei[0].numpy().astype(np.int64) + offsets[s]
        dst = ei[1].numpy().astype(np.int64) + offsets[t]
        pid = src * n + dst
        uniq = np.unique(pid)
        per_rel[f"{s}__{rel}__{t}"] = int(pid.size)
        within += int(pid.size - uniq.size)
        self_loops += int((src == dst).sum())
        pair_ids.append(uniq)                               # one entry per (pair, relation)
        rel_ids.append(np.full(uniq.size, r))
    pid = np.concatenate(pair_ids) if pair_ids else np.zeros(0, np.int64)
    rid = np.concatenate(rel_ids) if rel_ids else np.zeros(0, np.int64)
    total = sum(per_rel.values())
    distinct = int(np.unique(pid).size)
    across = int(pid.size - distinct)                       # same pair in more than one relation
    combos = Counter()
    if across:
        order = np.argsort(pid, kind="stable")
        p_sorted, r_sorted = pid[order], rid[order]
        starts = np.flatnonzero(np.r_[True, p_sorted[1:] != p_sorted[:-1]])
        ends = np.r_[starts[1:], p_sorted.size]
        for a, b in zip(starts, ends):
            if b - a > 1:
                names = tuple(sorted("__".join(edge_types[i][1:2]) for i in r_sorted[a:b]))
                combos[" + ".join(names)] += 1
    return {"nodes": n, "edge_types": len(edge_types), "total": total, "distinct": distinct,
            "within": within, "across": across, "self_loops": self_loops,
            "per_rel": per_rel, "combos": combos}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--templates", nargs="*", help="template files (default: 700 genes, splits 43-52)")
    ap.add_argument("--out", help="also write the report (markdown) to this file")
    a = ap.parse_args()
    paths = a.templates or [p for s in range(43, 53) for p in sorted(glob.glob(
        f"data/prior_knowledge/hetero/g700_*_seed{s}/hetero_graph_template.pt"))]
    if not paths:
        sys.exit("no template found (run from the repo root, after the graphs are built)")

    lines = ["## Archi dopo la fusione dei tipi", "",
             "| Template | Nodi | Tipi di arco | Archi | Coppie distinte | Duplicati nella stessa relazione "
             "| Duplicati fra relazioni | % duplicati | Self-loop |",
             "|---|---|---|---|---|---|---|---|---|"]
    all_combos, first = Counter(), None
    for p in paths:
        st = fused_edge_stats(torch.load(p, weights_only=False))
        first = first or st
        dup = st["total"] - st["distinct"]
        lines.append(f"| `{Path(p).parent.name}` | {st['nodes']:,} | {st['edge_types']} | {st['total']:,} "
                     f"| {st['distinct']:,} | {st['within']:,} | {st['across']:,} "
                     f"| {100 * dup / max(st['total'], 1):.3f}% | {st['self_loops']:,} |")
        all_combos.update(st["combos"])
    lines += ["", f"Archi per relazione nel primo template (`{Path(paths[0]).parent.name}`):", "",
              "| Relazione | Archi |", "|---|---|"]
    lines += [f"| `{k}` | {v:,} |" for k, v in first["per_rel"].items()]
    if all_combos:
        lines += ["", "Relazioni che producono duplicati (somma su tutti i template):", "",
                  "| Relazioni sulla stessa coppia di nodi | Coppie |", "|---|---|"]
        lines += [f"| {k} | {v:,} |" for k, v in all_combos.most_common()]
    else:
        lines += ["", "Nessuna coppia di nodi è collegata da più di una relazione."]
    text = "\n".join(lines)
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"\nreport written to {a.out}")


if __name__ == "__main__":
    main()
