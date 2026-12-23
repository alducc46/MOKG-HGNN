#!/usr/bin/env python3
"""TICKET_01 - Step 2: unit checks of the homogeneous references of the three backbones.

Native homogeneous networks:  hetero_sage -> homo_sage (GraphSAGE) | rgcn -> homo_gcn (GCN)
                              | hgt -> homo_gt (Graph Transformer, TransformerConv)
Derived controls:             rgcn -> homo_rgcn (num_relations=1) | hgt -> homo_hgt (one type)

Runs on a small SYNTHETIC patient graph with the same schema as the real template
(6 node types, the 7 relations of build_hetero_graph.py made bidirectional by
ToUndirected = 12 edge types), so it needs no data and takes seconds on CPU.
For every homogeneous model it checks that:

  1. it is registered in BACKBONES and the full model (encoder -> backbone -> readout ->
     classifier) runs forward AND backward on a batch of patient graphs;
  2. the backbone returns every node type with its original number of nodes;
  3. it equals the reference PyG operator run on PyG's own homogeneous view of the graph
     (HeteroData.to_homogeneous), with the same weights: the relation type is really
     ignored and nothing else changes;
  4. for the derived controls, where the pair can coincide, it does: with ONE relation
     (and, for HGT, ONE node type) control and backbone give the same output with the
     same weights, i.e. they differ only by the typing;
  5. homo_rgcn and homo_sage are the SAME operator: with matching weights they give the
     same output (RGCN with one relation = GraphSAGE with mean aggregation);
  6. it keeps ONE set of relation weights per layer, while its backbone keeps one per
     edge type; parameter counts are printed for the toy graph (real counts come from
     the smoke-test checkpoints, see count_params.py).

Usage (from the repo root, project env):
    python scripts/backbone_comparison/check_homo_backbones.py
Exit code 0 if every check passes.
"""
import sys
from pathlib import Path

import torch
import torch_geometric.transforms as T
from torch_geometric.data import Batch, HeteroData
from torch_geometric.nn import GCNConv, HGTConv, RGCNConv, SAGEConv, TransformerConv

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from multiomics_kg_hgnn.models.hetero_gnn import (  # noqa: E402
    BACKBONES, HeteroMultiScaleGNN, _HGTStack, _HeteroSAGEStack, _HomoGCNStack, _HomoGTStack,
    _HomoHGTStack, _HomoRGCNStack, _HomoSAGEStack, _RGCNStack)

torch.manual_seed(0)
HIDDEN, LAYERS, HEADS, DROPOUT = 16, 2, 2, 0.0
N = {"gene": 20, "miRNA": 5, "TF": 4, "pathway": 12, "GO_term": 15, "disease": 8}
RELATIONS = [("gene", "interacts", "gene"), ("miRNA", "targets", "gene"),
             ("TF", "regulates", "gene"), ("gene", "member_of", "pathway"),
             ("gene", "annotated_with", "GO_term"), ("GO_term", "is_a", "GO_term"),
             ("gene", "associated_with", "disease")]
FEATURE_DIMS = {"gene": 2, "miRNA": 1, "TF": 2}
PAIRS = [("hetero_sage", "homo_sage"), ("rgcn", "homo_gcn"), ("hgt", "homo_gt"),   # native
         ("rgcn", "homo_rgcn"), ("hgt", "homo_hgt")]                             # derived
HOMO = ["homo_sage", "homo_gcn", "homo_gt", "homo_rgcn", "homo_hgt"]
STACKS = {"hetero_sage": _HeteroSAGEStack, "rgcn": _RGCNStack, "hgt": _HGTStack,
          "homo_sage": _HomoSAGEStack, "homo_gcn": _HomoGCNStack, "homo_gt": _HomoGTStack,
          "homo_rgcn": _HomoRGCNStack, "homo_hgt": _HomoHGTStack}
HEADED = ("hgt", "homo_hgt", "homo_gt")
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def toy_patient(relations=RELATIONS, node_counts=N, undirected=True):
    d = HeteroData()
    for nt, n in node_counts.items():
        d[nt].num_nodes = n
        if nt in FEATURE_DIMS:
            d[nt].x = torch.randn(n, FEATURE_DIMS[nt])
    for s, r, t in relations:
        m = 3 * max(node_counts[s], node_counts[t])
        d[s, r, t].edge_index = torch.stack([torch.randint(node_counts[s], (m,)),
                                             torch.randint(node_counts[t], (m,))])
    return T.ToUndirected()(d) if undirected else d


def build(name, metadata, layers=LAYERS):
    if name in HEADED:
        return STACKS[name](metadata, HIDDEN, layers, HEADS, DROPOUT).eval()
    return STACKS[name](metadata, HIDDEN, layers, DROPOUT).eval()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def relation_weight_sets(name, stack):
    """Relation-specific weight sets in layer 0 of a stack."""
    conv = stack.convs[0]
    if name == "hetero_sage":
        return len(conv.convs)
    if name in ("homo_sage", "homo_gcn", "homo_gt"):
        return 1                                           # a single untyped operator
    if name in ("rgcn", "homo_rgcn"):
        return conv.num_relations
    return len(conv.p_rel)                                 # hgt / homo_hgt


batch = Batch.from_data_list([toy_patient() for _ in range(4)])
metadata = batch.metadata()
print(f"synthetic graph: {len(metadata[0])} node types, {len(metadata[1])} edge types, "
      f"hidden={HIDDEN}, layers={LAYERS}, heads={HEADS}\n")

# 1-2. registry, full model forward/backward, node types back
for homo in HOMO:
    print(f"--- {homo}")
    check(f"{homo} registered in BACKBONES", homo in BACKBONES)
    model = HeteroMultiScaleGNN(metadata, num_classes=27, feature_dims=FEATURE_DIMS, backbone=homo,
                                hidden=HIDDEN, num_layers=LAYERS, heads=HEADS, dropout=0.1,
                                readout_types=("gene", "pathway", "GO_term", "disease"))
    logits = model(batch)
    torch.nn.functional.cross_entropy(logits, torch.randint(27, (4,))).backward()
    grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.backbone.parameters())
    check(f"{homo}: full model forward + backward (logits {tuple(logits.shape)}, finite grads)",
          logits.shape == (4, 27) and grads_ok)
    model.eval()
    x_dict = model.encoder(batch)
    out = model.backbone(x_dict, batch.edge_index_dict)
    check(f"{homo}: all node types returned with original sizes",
          set(out) == set(metadata[0]) and all(out[k].shape == x_dict[k].shape for k in out))

# 3. equivalence with the reference PyG operator on HeteroData.to_homogeneous()
print("\n--- equivalence with PyG on HeteroData.to_homogeneous()")
one = toy_patient()
for nt in N:
    one[nt].x = torch.randn(N[nt], HIDDEN)
x0 = {nt: one[nt].x for nt in N}
hom = one.to_homogeneous(node_attrs=["x"], add_node_type=False, add_edge_type=False)
ei = hom.edge_index
for homo in HOMO:
    mine_stack = build(homo, one.metadata())
    mine = torch.cat([mine_stack(x0, one.edge_index_dict)[nt] for nt in one.metadata()[0]])
    h = hom.x
    for conv in mine_stack.convs:
        if homo == "homo_sage":
            ref = SAGEConv(HIDDEN, HIDDEN); ref.load_state_dict(conv.state_dict())
            h = ref(h, ei).relu()
        elif homo == "homo_gcn":
            ref = GCNConv(HIDDEN, HIDDEN); ref.load_state_dict(conv.state_dict())
            h = ref(h, ei).relu()
        elif homo == "homo_gt":
            ref = TransformerConv(HIDDEN, HIDDEN // HEADS, heads=HEADS); ref.load_state_dict(conv.state_dict())
            h = ref(h, ei).relu()
        elif homo == "homo_rgcn":
            ref = RGCNConv(HIDDEN, HIDDEN, num_relations=1); ref.load_state_dict(conv.state_dict())
            h = ref(h, ei, torch.zeros(ei.size(1), dtype=torch.long)).relu()
        else:
            ref = HGTConv(HIDDEN, HIDDEN, (["v"], [("v", "e", "v")]), heads=HEADS)
            sd = {k.replace("node__to__node", "v__e__v").replace(".node", ".v"): t
                  for k, t in conv.state_dict().items()}
            ref.load_state_dict(sd)
            h = ref({"v": h}, {("v", "e", "v"): ei})["v"].relu()
    check(f"{homo} == reference operator on to_homogeneous()", torch.allclose(mine, h, atol=1e-5),
          f"max |diff| {(mine - h).abs().max():.1e}")

# 4. derived controls: where the pair can coincide, it does (same weights)
print("\n--- derived controls, one relation: control == backbone (same weights)")
rel = [("gene", "member_of", "pathway")]
single = toy_patient(relations=rel, undirected=False)
xs = {nt: torch.randn(N[nt], HIDDEN) for nt in N}
het, hom1 = build("hetero_sage", single.metadata(), 1), build("homo_sage", single.metadata(), 1)
o_het = het(xs, single.edge_index_dict)
hom1.convs[0].load_state_dict(het.convs[0].convs[rel[0]].state_dict())
o_hom = hom1(xs, single.edge_index_dict)
check("hetero_sage == homo_sage on the destination nodes",
      torch.allclose(o_het["pathway"], o_hom["pathway"], atol=1e-5))
r_het, r_hom = build("rgcn", single.metadata()), build("homo_rgcn", single.metadata())
r_hom.load_state_dict(r_het.state_dict())
a, b = r_het(xs, single.edge_index_dict), r_hom(xs, single.edge_index_dict)
check("rgcn == homo_rgcn on every node", all(torch.allclose(a[k], b[k], atol=1e-5) for k in a))
# HGT keeps per-NODE-type projections too: it can coincide only with one node type
g1 = {"gene": 25}
gg = toy_patient(relations=[("gene", "interacts", "gene")], node_counts=g1, undirected=False)
xg = {"gene": torch.randn(25, HIDDEN)}
t_het, t_hom = build("hgt", gg.metadata()), build("homo_hgt", gg.metadata())
t_hom.load_state_dict({k.replace("gene__interacts__gene", "node__to__node").replace(".gene", ".node"): v
                       for k, v in t_het.state_dict().items()})
check("hgt == homo_hgt with one node type and one relation",
      torch.allclose(t_het(xg, gg.edge_index_dict)["gene"], t_hom(xg, gg.edge_index_dict)["gene"], atol=1e-5))

# 5. homo_rgcn and homo_sage are the same operator
print("\n--- homo_rgcn == homo_sage (same operator, matching weights)")
hs, hr = build("homo_sage", metadata), build("homo_rgcn", metadata)
with torch.no_grad():
    for cs, cr in zip(hs.convs, hr.convs):
        cr.weight[0].copy_(cs.lin_l.weight.T)       # neighbour mean:  W_l  <-> W_r=0
        cr.root.copy_(cs.lin_r.weight.T)            # node itself:     W_root
        cr.bias.copy_(cs.lin_l.bias)                # single bias
xe = model.encoder(batch)
a, b = hs(xe, batch.edge_index_dict), hr(xe, batch.edge_index_dict)
check("homo_rgcn gives the same output as homo_sage on every node",
      all(torch.allclose(a[k], b[k], atol=1e-5) for k in a),
      f"params {n_params(hs):,} = {n_params(hr):,}")

# 6. relation weight sets and parameter counts on the toy graph
print("\n--- relation weight sets per layer and backbone parameters (toy graph)")
for het_name, homo in PAIRS:
    a, b = build(het_name, metadata), build(homo, metadata)
    if het_name == "hetero_sage":                      # materialize the lazy SAGEConv
        a(model.encoder(batch), batch.edge_index_dict)
    ra, rb = relation_weight_sets(het_name, a), relation_weight_sets(homo, b)
    check(f"{het_name}: {ra} relation weight sets/layer | {homo}: {rb}",
          ra == len(metadata[1]) and rb == 1,
          f"params {n_params(a):,} vs {n_params(b):,} = {n_params(a) / n_params(b):.1f}x")

print(f"\nOVERALL: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)} checks)")
sys.exit(0 if all(results) else 1)
