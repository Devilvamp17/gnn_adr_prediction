# Personalized Adverse Drug Reaction Prediction using Heterogeneous GNNs

Drug-side effect link prediction over a heterogeneous biomedical graph
(drug, side effect, disease, gene), built towards a paper rather than a demo.

## Status

The project started as a contest entry built from two notebooks. Those
notebooks reported `Test AUC 0.9911`, which turned out to be leakage and easy
negatives rather than a result. The code is being rebuilt as a reproducible
package with an evaluation protocol that survives review.

Read [`docs/evaluation.md`](docs/evaluation.md) first: it records what the old
number measured, what the same model scores honestly, and where the project
stands now. The short version is that matrix factorisation reaches AUC 0.741 on
a leak-free split, the heterogeneous GNN is at 0.645 after two architecture
fixes, and the popularity control is at 0.551, so there is real signal and the
graph model has not yet earned its place. [`docs/data.md`](docs/data.md) records
where the data comes from and which hosts are reachable.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"      # needs torch < 2.16; torch 2.16 removed torch.jit.script,
                             # which torch-geometric 2.8 still calls at import time
```

## Get the data

```bash
python -m adr.data.download --root data             # Decagon side effects + CTD (about 350 MB)
python -m adr.scripts.map_chemicals --root data    # STITCH <-> MeSH, a local join
python -m adr.scripts.fetch_structures --root data # molecules, from EBI UniChem
```

`drug_mesh_map.csv` and `drug_structures.csv` are committed, so neither script
is needed to reproduce a run; `fetch_structures` takes about half an hour for
639 drugs. See `docs/data.md`.

## Run

```bash
python -m adr.cli graph --config configs/base.yaml          # graph sizes only
python -m adr.cli train --config configs/full_random_features.yaml
python -m adr.cli train --config configs/cold_start.yaml
python -m adr.cli train --config configs/base.yaml --set seed=1 --set model.hidden_channels=128
python -m adr.baselines --config configs/base.yaml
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
  baselines.py       train and score the non-graph baselines on the same split
  metrics.py         AUC, AUPRC, per-drug MRR and Recall@k
  train.py           one configuration, start to finish
  scripts/           id mapping, SMILES fetching, the leakage demonstration
configs/             one YAML per experiment
tests/               split, negative sampling, metric and end-to-end tests
notebooks/           gpu_sweep.ipynb for Kaggle/Colab, and the original contest notebooks
```

## Configurations

| Config | What it is for |
|---|---|
| `notebook_baseline.yaml` | the original setup: 8% of drugs, random features, uniform negatives |
| `full_random_features.yaml` | the honest version of the published number |
| `base.yaml` | fingerprint features, frequency-matched negatives |
| `cold_start.yaml` | held-out drugs removed from every relation |

## GPU runs

The graph model was still improving when the epoch cap stopped it, and an epoch
costs about 1.2 s on CPU against well under 0.1 s on a T4, so the long schedules
live in [`notebooks/gpu_sweep.ipynb`](notebooks/gpu_sweep.ipynb). It runs on
Kaggle or Colab unchanged. One click opens it in either, under your own account:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Devilvamp17/gnn_adr_prediction/blob/master/notebooks/gpu_sweep.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/Devilvamp17/gnn_adr_prediction/blob/master/notebooks/gpu_sweep.ipynb)

Then turn the accelerator on (Colab: Runtime, Change runtime type; Kaggle:
Settings, Accelerator) and run all. It clones
this branch, fetches the data, runs the long `base`, no-residual and cold-start
runs plus the baselines, and writes one summary table.

## Planned work

1. Train the graph model on a GPU: it was still improving when the epoch cap
   stopped it, and an epoch costs about 1.2 seconds on CPU.
2. A pretrained SMILES encoder in place of Morgan fingerprints.
3. A homogeneous GCN baseline, beside the matrix factorisation and frequency
   controls that `python -m adr.baselines` already reports.
4. The patient layer: condition the prediction on patient metadata (age, sex,
   comorbidities), evaluated against FAERS report strata rather than asserted.
5. Ablations over relations, features and negative sampling, then the paper.

## Author

Arnav Goyal.
