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

## The honest numbers

All 638 drugs with at least 5 side effects, leak-free random-edge split,
frequency-matched negatives that keep the drug of the positive they stand
against, early stopping on validation AUPRC.

With 1 negative per positive (`configs/full_random_features.yaml`):

| | AUC | AUPRC | MRR | Recall@10 |
|---|---|---|---|---|
| Hetero GAT, random features | 0.511 | 0.517 | 0.147 | 0.513 |
| Frequency-only control | 0.533 | 0.533 | 0.163 | 0.535 |

With 10 negatives per positive, all four relations connected and Morgan
fingerprints (`configs/base.yaml`, and `python -m adr.baselines` for the two
baselines):

| | AUC | AUPRC | MRR | Recall@10 |
|---|---|---|---|---|
| Frequency-only control | 0.551 | 0.112 | 0.035 | 0.093 |
| Hetero GAT as the notebooks had it | 0.551 | 0.101 | 0.030 | 0.081 |
| Hetero GAT + skip connections, lr 1e-3, 300 epochs | 0.592 | 0.112 | 0.050 | 0.128 |
| Hetero GAT + skip connections, lr 1e-2, 400 epochs | 0.645 | 0.125 | 0.078 | 0.181 |
| **Matrix factorisation, 64 dims, 200 epochs** | **0.741** | **0.342** | **0.158** | **0.283** |
| Original notebook (leaky, uniform negatives) | 0.991 | 0.986 | - | - |

What this says, in order of importance.

**There is real drug-specific signal in this dataset.** Matrix factorisation
reaches AUC 0.741 and AUPRC 0.342, three times the popularity control's AUPRC.
So the problem with the original result was never that the task is impossible.

**The graph model was the weak part, not the data.** As written in the
notebooks it scored at the popularity control. Two architecture mistakes explain
most of that. The convolutions are built with `add_self_loops=False` and had no
skip connection, so each layer threw away a node's own embedding and
represented a drug purely by its neighbours; and a ReLU after the final layer
zeroed every negative coordinate before the predictor saw it. With a skip
connection and no final activation the model climbs to 0.645, and it was still
improving when the epoch cap stopped it.

**The disease and gene relations earn nothing yet.** With the same settings and
only the supervised relation in the message-passing graph
(`--set model.relations=causes`) the model scores AUC 0.648 / AUPRC 0.127,
against 0.645 / 0.125 with all four relations: the same number within noise. One
reason is coverage, since only 159 of 638 drugs have a CTD link at all, so three
quarters of the graph never sees those relations. Either the coverage has to
improve or the paper reports this as a negative result, which is worth saying
plainly: a heterogeneous graph is not automatically worth its complexity.

**It is still behind matrix factorisation**, which is the honest state of the
project. On this CPU an epoch costs about 1.2 seconds, so 400 epochs is 8
minutes and longer schedules are impractical here; the next runs belong on a
GPU. Until a graph model beats 0.741 on this split, the heterogeneous graph has
not earned its place in the paper.

## Reproducing the table

```bash
python -m adr.data.download --root data
python -m adr.scripts.map_chemicals --root data        # STITCH <-> MeSH, local join
python -m adr.scripts.fetch_structures --root data     # molecules, from EBI UniChem

python -m adr.cli train --config configs/full_random_features.yaml
python -m adr.cli train --config configs/base.yaml --set model.dropout=0.2 \
    --set train.lr=0.01 --set train.epochs=400 --set train.patience=60
python -m adr.baselines --config configs/base.yaml
python -m adr.scripts.leakage_demo --real --config configs/full_random_features.yaml
```
