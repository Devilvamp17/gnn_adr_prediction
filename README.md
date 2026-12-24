# Personalized Adverse Drug Reaction Prediction using Heterogeneous GNNs

Drug-side effect link prediction over a heterogeneous biomedical graph
(drug, side effect, disease, gene), built towards a paper rather than a demo.

## Status

The project started as a contest entry built from two notebooks. Those
notebooks reported `Test AUC 0.9911`, which turned out to be leakage and easy
negatives rather than a result. The code is being rebuilt as a reproducible
package with an evaluation protocol that survives review.

Read [`docs/evaluation.md`](docs/evaluation.md) first: it records what the old
number measured and what the same model scores honestly (AUC 0.598 against a
0.531 popularity control). [`docs/data.md`](docs/data.md) records where the data
comes from and which hosts are currently reachable.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # needs torch < 2.16; torch 2.16 removed torch.jit.script,
                             # which torch-geometric 2.8 still calls at import time
```

## Get the data

```bash
python -m adr.data.download --root data        # Decagon side effects + CTD (about 350 MB)
python -m adr.scripts.map_chemicals --root data  # STITCH <-> MeSH, needs PubChem
python -m adr.scripts.fetch_smiles --root data   # SMILES for the fingerprint features
```

The two PubChem scripts have to be run from an ordinary network address; see
`docs/data.md`.

## Run

```bash
python -m adr.cli graph --config configs/base.yaml          # graph sizes only
python -m adr.cli train --config configs/full_random_features.yaml
python -m adr.cli train --config configs/cold_start.yaml
python -m adr.cli train --config configs/base.yaml --set seed=1 --set model.hidden_channels=128
python -m adr.scripts.leakage_demo --real --config configs/full_random_features.yaml
pytest
```

Each run writes `runs/<run_name>/metrics.json` (config, history, test metrics
and the frequency control on the same pairs) and `checkpoint.pt`.

## Layout

```
src/adr/
  config.py          one dataclass per config section, loaded from YAML
  data/
    sources.py       every public file, its URL and its current state
    download.py      fetch them into data/
    loaders.py       readers for the raw tables
    graph.py         build the heterogeneous graph (plain numpy, no torch)
  splits.py          leak-free random-edge and cold-start-drug splits
  negatives.py       uniform and frequency-matched negative sampling
  features.py        Morgan fingerprints, with an embedding fallback
  models.py          hetero GAT, link predictor, frequency and MF baselines
  metrics.py         AUC, AUPRC, per-drug MRR and Recall@k
  train.py           one configuration, start to finish
  scripts/           id mapping, SMILES fetching, the leakage demonstration
configs/             one YAML per experiment
tests/               split, negative sampling, metric and end-to-end tests
notebooks/           the original contest notebooks, kept for reference
```

## Configurations

| Config | What it is for |
|---|---|
| `notebook_baseline.yaml` | the original setup: 8% of drugs, random features, uniform negatives |
| `full_random_features.yaml` | the honest version of the published number |
| `base.yaml` | fingerprint features, frequency-matched negatives |
| `cold_start.yaml` | held-out drugs removed from every relation |

## Planned work

1. Connect the drug-disease and drug-gene relations through the id mapping, so
   the graph is heterogeneous in fact and not only in the model definition.
2. Molecular features: Morgan fingerprints, then a pretrained SMILES encoder.
3. Baselines: matrix factorisation, a homogeneous GCN, and the frequency
   control that every run already reports.
4. The patient layer: condition the prediction on patient metadata (age, sex,
   comorbidities), evaluated against FAERS report strata rather than asserted.
5. Ablations over relations, features and negative sampling, then the paper.

## Author

Arnav Goyal.
