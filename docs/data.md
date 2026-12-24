# Data sources and their state

Everything here is public and needs no licence request, so the dataset can be
rebuilt from scratch by a reader of the paper. DrugBank is deliberately not
used.

| File | What it gives | Host | State (Dec 2026) |
|---|---|---|---|
| `ChSe-Decagon_monopharmacy.csv.gz` | 640 drugs, 10,185 side effects, 174,978 drug-side effect edges, keyed by STITCH id and UMLS CUI | snap.stanford.edu | works |
| `CTD_chemicals_diseases.csv.gz` | chemical-disease associations | ctdbase.org | works (165 MB) |
| `CTD_chem_gene_ixns.csv.gz` | chemical-gene interactions | ctdbase.org | works (44 MB) |
| `CTD_chemicals.csv.gz`, `CTD_genes.csv.gz` | vocabularies, used for the id mapping | ctdbase.org | works |
| `meddra_all_se.tsv.gz`, `drug_names.tsv` (SIDER) | the original supervision signal | sideeffects.embl.de | **host does not resolve** |
| FAERS quarterly ASCII | patient age, sex, weight per report | fis.fda.gov | not yet fetched |

## SIDER is offline

`sideeffects.embl.de` does not resolve, and a public uptime monitor has been
logging it as down. The project therefore trains on the Decagon
monopharmacy edge list, which covers the same relation with the same
identifiers (STITCH ids, UMLS CUIs) and pools SIDER with FAERS-derived
associations from OFFSIDES. It has fewer drugs (640 against SIDER's ~1,430) and
more side-effect terms. Cite Zitnik et al. 2018, Tatonetti et al. 2012 and Kuhn
et al. 2016 together, and say in the paper that SIDER's own distribution was
unavailable: it is a reproducibility point in the project's favour, not a gap.

If the host comes back, `python -m adr.data.download --sider` fetches the
original files and `adr.data.loaders.load_side_effects` picks them up
automatically.

## The identifier problem

The side-effect file uses STITCH ids; CTD uses MeSH ids. Joining them is what
makes the graph heterogeneous rather than a single bipartite graph (see
`docs/evaluation.md`). `python -m adr.scripts.map_chemicals --root data` builds
`data/drug_mesh_map.csv` by matching PubChem synonyms to the CTD vocabulary, CAS
numbers first and exact names second.

**Known blocker:** PubChem's REST service answers `PUGREST.ServerBusy` to every
request from this project's cloud container, whatever the rate, because the
container shares an egress address with other traffic. The mapping script and
`adr.scripts.fetch_smiles` therefore have to be run somewhere with an ordinary
address: a laptop, Colab or a Kaggle notebook all work, and the resulting CSVs
are small enough to commit. The same applies to fetching SMILES for the
fingerprint features.
