# What the original number measured, and what an honest one looks like

The notebooks reported `Test AUC: 0.9911, Test AUPRC: 0.9857`. That number
cannot go in a paper. This note records why, and what the same model scores
once the protocol is fixed.

## Three problems with the original protocol

**1. The held-out edges stayed in the graph.** The graph carries both
`drug -causes-> side_effect` and the reverse `side_effect -is_caused_by-> drug`.
The notebook split only the supervision edges and left the full edge index in
place for message passing, so two rounds of message passing let a test pair read
its own answer off the graph. `adr.splits.split_edges` now rebuilds the
message-passing graph from the training edges alone, in both directions, and
`adr.splits.check_no_leakage` asserts it at the start of every run.

**2. Negatives were drawn uniformly.** Side-effect frequency is extremely
skewed: a handful of terms sit on hundreds of drugs, most on one or two. Drawing
negatives uniformly means a negative is almost always a rare term and a positive
is often a common one, so a model scores well by learning side-effect frequency
and nothing else. `adr.negatives` draws negatives from the same popularity
distribution as the positives, and every run also scores
`FrequencyBaseline`, which predicts popularity alone, on exactly the same pairs.

**3. The features were random vectors.** Each node had a fixed random feature,
so a drug was recognised by its row index. Nothing the model learned can
transfer to a drug it has not seen, which is the only case a prescriber cares
about. The `cold_start_drug` split measures that case by removing every edge of
the held-out drugs, and Morgan fingerprints give the model something that
transfers.

## A fourth problem, found while porting the code

The graph was not actually heterogeneous. The side-effect file identifies a drug
by its STITCH id (`CID100000085`); CTD identifies the same molecule by a MeSH id
(`D000068877`). The notebook pooled both namespaces into one list of drug ids
and sampled from it, so no drug node ever carried both a side-effect edge and a
disease or gene edge. The drug-disease and drug-gene relations were attached to
nodes that the prediction task never touched: the model appeared to use four
node types and six relations while learning from one bipartite graph.

`adr.scripts.map_chemicals` builds the missing mapping through PubChem
synonyms (CAS numbers first, then exact names). Until it has been run,
`build_graph` prints a warning and the two CTD relations are empty, which is an
honest description of what the original model was working with.

## The honest number

Same model, same random features, all 638 drugs with at least 5 side effects,
leak-free random edge split, 1 negative per positive, early stopping on
validation AUPRC (`configs/full_random_features.yaml`).

Two negative-sampling protocols are reported, because the choice moves the
number more than the model does. *Pooled* negatives are drawn over all
(drug, side effect) pairs with the popularity distribution matched. *Per drug*
negatives keep the drug of the positive they stand against, which is the only
way per-drug ranking metrics mean anything and the only protocol that works
under the cold-start split, where a held-out drug never appears in the training
edges a pooled sampler draws from.

| | AUC | AUPRC | MRR | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| Hetero GAT, random features, pooled negatives | 0.598 | 0.656 | 0.122 | 0.219 | 0.414 |
| Hetero GAT, random features, per-drug negatives | 0.511 | 0.517 | 0.147 | 0.273 | 0.513 |
| Frequency-only control, per-drug negatives | 0.533 | 0.533 | 0.163 | 0.313 | 0.535 |
| Original notebook (leaky, uniform negatives) | 0.991 | 0.986 | - | - | - |

Three things to take from this. The 0.99 was leakage and easy negatives. Under
the honest protocol the model with the original features sits at chance and
*below* the popularity control on every metric, so the published result
contained no drug-specific signal at all. And the training curve does not
explain this away: with patience raised to 60 epochs the best validation AUPRC
is identical, so the model has converged, not been cut short.

That is the gap the rest of the project has to close: real molecular features,
the drug-disease and drug-gene relations actually connected, and a patient layer
that conditions the prediction. It is also the paper's opening argument, since
the same three mistakes are common in published drug-side-effect link
prediction.

## Reproducing the table

```bash
python -m adr.data.download --root data
python -m adr.cli train --config configs/full_random_features.yaml
python -m adr.scripts.leakage_demo --real --config configs/full_random_features.yaml
```
