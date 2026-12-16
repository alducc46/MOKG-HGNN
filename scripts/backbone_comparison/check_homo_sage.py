#!/usr/bin/env python3
"""TICKET_01 - Step 2: unit checks of the homogeneous control backbone (homo_sage).

Runs on a small SYNTHETIC patient graph with the same schema as the real template
(6 node types, the 7 relations of build_hetero_graph.py made bidirectional by
ToUndirected), so it needs no data and takes a few seconds on CPU. It checks that:

  1. homo_sage is registered in BACKBONES and the full model (encoder -> backbone ->
     readout -> classifier) runs forward AND backward on a batch of patient graphs;
  2. the backbone returns every node type with its original number of nodes;
  3. homo_sage == plain GraphSAGE on PyG's own homogeneous view of the graph
     (HeteroData.to_homogeneous), with the same weights: i.e. the relation type
     is really ignored and nothing else is changed;
  4. on a graph with ONE relation only, homo_sage and hetero_sage coincide on the
     destination nodes (same weights): the two differ only by the edge typing;
  5. homo_sage has exactly one SAGEConv per layer, hetero_sage one per edge type,
     and reports both parameter counts on this toy graph (the real counts come
     from the smoke-test checkpoints, see count_params.py).

Usage (from the repo root, inside the project env):
    python scripts/backbone_comparison/check_homo_sage.py
Exit code 0 if every check passes.
"""
import sys
from pathlib import Path

import torch
import torch_geometric.transforms as T
from torch_geometric.data import Batch, HeteroData
from torch_geometric.nn import SAGEConv

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from multiomics_kg_hgnn.models.hetero_gnn import (  # noqa: E402
    BACKBONES, HeteroMultiScaleGNN, _HeteroSAGEStack, _HomoSAGEStack)

torch.manual_seed(0)
HIDDEN, LAYERS, DROPOUT = 16, 3, 0.0
N = {"gene": 20, "miRNA": 5, "TF": 4, "pathway": 12, "GO_term": 15, "disease": 8}
RELATIONS = [("gene", "interacts", "gene"), ("miRNA", "targets", "gene"),
             ("TF", "regulates", "gene"), ("gene", "member_of", "pathway"),
             ("gene", "annotated_with", "GO_term"), ("GO_term", "is_a", "GO_term"),
             ("gene", "associated_with", "disease")]
FEATURE_DIMS = {"gene": 2, "miRNA": 1, "TF": 2}   # other types: learned embedding


def toy_patient(relations=RELATIONS, undirected=True):
    d = HeteroData()
    for nt, n in N.items():
        d[nt].num_nodes = n
        if nt in FEATURE_DIMS:
            d[nt].x = torch.randn(n, FEATURE_DIMS[nt])
    for s, r, t in relations:
        m = 3 * max(N[s], N[t])
        d[s, r, t].edge_index = torch.stack([torch.randint(N[s], (m,)), torch.randint(N[t], (m,))])
    return T.ToUndirected()(d) if undirected else d


def n_params(module):
    return sum(p.numel() for p in module.parameters())


results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# 1. registry + full model forward/backward on a batch
check("homo_sage registered in BACKBONES", "homo_sage" in BACKBONES, f"{list(BACKBONES)}")
batch = Batch.from_data_list([toy_patient() for _ in range(4)])
metadata = batch.metadata()
model = HeteroMultiScaleGNN(metadata, num_classes=27, feature_dims=FEATURE_DIMS, backbone="homo_sage",
                            hidden=HIDDEN, num_layers=LAYERS, dropout=0.1,
                            readout_types=("gene", "pathway", "GO_term", "disease"))
logits = model(batch)
loss = torch.nn.functional.cross_entropy(logits, torch.randint(27, (4,)))
loss.backward()
grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.backbone.parameters())
check("full model forward on a batch of 4 graphs", logits.shape == (4, 27), f"logits {tuple(logits.shape)}")
check("backward: finite gradients on every backbone weight", grads_ok)

# 2. every node type comes back, with its node count
model.eval()
x_dict = model.encoder(batch)
out = model.backbone(x_dict, batch.edge_index_dict)
check("backbone returns all node types with original sizes",
      set(out) == set(metadata[0]) and all(out[k].shape == x_dict[k].shape for k in out),
      f"{len(metadata[0])} node types, {len(metadata[1])} edge types")

# 3. homo_sage == GraphSAGE on PyG's homogeneous view (relation type dropped)
one = toy_patient()
x0 = {nt: torch.randn(N[nt], HIDDEN) for nt in N}
homo = _HomoSAGEStack(one.metadata(), HIDDEN, LAYERS, DROPOUT).eval()
for nt in N:
    one[nt].x = x0[nt]
hom = one.to_homogeneous(node_attrs=["x"], add_node_type=True, add_edge_type=False)
ref_convs = [SAGEConv(HIDDEN, HIDDEN) for _ in range(LAYERS)]
for ref, c in zip(ref_convs, homo.convs):
    ref.load_state_dict(c.state_dict())
h = hom.x
for ref in ref_convs:
    h = ref(h, hom.edge_index).relu()
mine = torch.cat([homo(x0, one.edge_index_dict)[nt] for nt in one.metadata()[0]])
check("homo_sage == SAGEConv on HeteroData.to_homogeneous()",
      torch.allclose(mine, h, atol=1e-6), f"max |diff| {(mine - h).abs().max():.2e}")

# 4. single relation: homo_sage == hetero_sage on the destination nodes
rel = [("gene", "member_of", "pathway")]
single = toy_patient(relations=rel, undirected=False)
xs = {nt: torch.randn(N[nt], HIDDEN) for nt in N}
het1 = _HeteroSAGEStack(single.metadata(), HIDDEN, 1, DROPOUT).eval()
hom1 = _HomoSAGEStack(single.metadata(), HIDDEN, 1, DROPOUT).eval()
out_het = het1(xs, single.edge_index_dict)                     # materializes the lazy SAGEConv
hom1.convs[0].load_state_dict(het1.convs[0].convs[rel[0]].state_dict())
out_hom = hom1(xs, single.edge_index_dict)
check("single relation: homo_sage == hetero_sage on destination nodes",
      torch.allclose(out_het["pathway"], out_hom["pathway"], atol=1e-6),
      f"max |diff| {(out_het['pathway'] - out_hom['pathway']).abs().max():.2e}")

# 5. structure and parameter counts on the toy graph (same hidden/layers)
het = _HeteroSAGEStack(metadata, HIDDEN, LAYERS, DROPOUT).eval()
het(x_dict, batch.edge_index_dict)                             # materialize lazy weights
n_conv_het = sum(len(c.convs) for c in het.convs)
check("homo_sage: one SAGEConv per layer", len(homo.convs) == LAYERS)
check("hetero_sage: one SAGEConv per edge type per layer", n_conv_het == LAYERS * len(metadata[1]),
      f"{n_conv_het} = {LAYERS} x {len(metadata[1])}")
print(f"\nbackbone parameters on this toy graph (hidden={HIDDEN}, layers={LAYERS}): "
      f"hetero_sage {n_params(het):,} | homo_sage {n_params(homo):,} "
      f"| ratio {n_params(het) / n_params(homo):.1f}x  (= number of edge types)")

print(f"\nOVERALL: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)} checks)")
sys.exit(0 if all(results) else 1)
