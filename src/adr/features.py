"""Node features.

The original notebook gave every node a fixed random vector, which makes the
model purely transductive: a drug is recognised by its row index, so nothing can
be said about a drug that was not in the training graph. Morgan fingerprints
replace the random drug vectors with something that transfers to new molecules,
which is what the cold-start split measures.

Non-drug node types keep learned embeddings, since SIDER and CTD give no usable
attributes for MedDRA terms, MeSH diseases or Entrez genes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adr.config import FeatureConfig
from adr.data.loaders import stitch_to_pubchem_cid

SMILES_FILENAME = "drug_smiles.csv"
STRUCTURES_FILENAME = "drug_structures.csv"


def load_smiles(root: Path) -> dict[str, str]:
    """Read the cached STITCH id -> SMILES table, if it has been built.

    Either file will do: ``drug_structures.csv`` comes from UniChem and also
    carries the InChI and InChIKey, ``drug_smiles.csv`` from PubChem.
    """
    root = Path(root)
    for name in (STRUCTURES_FILENAME, SMILES_FILENAME):
        path = root / name
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        missing = {"stitch_flat", "smiles"} - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frame = frame.dropna(subset=["smiles"])
        return dict(
            zip(frame["stitch_flat"].astype(str), frame["smiles"].astype(str), strict=True)
        )
    return {}


def morgan_fingerprints(
    drug_ids: list[str],
    smiles_by_id: dict[str, str],
    n_bits: int = 1024,
    radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(features, has_structure)``.

    ``features`` is ``(num_drugs, n_bits)`` float32; rows for drugs without a
    usable SMILES string are all zero and flagged ``False`` in
    ``has_structure``, so the caller can fall back to an embedding for them
    instead of silently feeding the model a zero vector.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    features = np.zeros((len(drug_ids), n_bits), dtype=np.float32)
    has_structure = np.zeros(len(drug_ids), dtype=bool)
    for i, drug_id in enumerate(drug_ids):
        smiles = smiles_by_id.get(str(drug_id))
        if not smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        fingerprint = generator.GetFingerprintAsNumPy(mol)
        features[i] = fingerprint.astype(np.float32)
        has_structure[i] = True
    return features, has_structure


def build_drug_features(
    drug_ids: list[str],
    config: FeatureConfig,
    root: Path,
    seed: int = 0,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Drug input features for one run.

    Returns ``(features, has_structure)``. ``features`` is ``None`` when the
    configuration asks for random/learned drug features, in which case the model
    uses an embedding table.
    """
    if config.drug == "random":
        return None, np.zeros(len(drug_ids), dtype=bool)
    if config.drug != "fingerprint":
        raise ValueError(f"unknown drug feature type: {config.drug!r}")

    smiles_by_id = load_smiles(root)
    if not smiles_by_id:
        raise FileNotFoundError(
            f"neither {STRUCTURES_FILENAME} nor {SMILES_FILENAME} found in "
            f"{Path(root)}. Build one with "
            "`python -m adr.scripts.fetch_structures --root data`, or set "
            "features.drug: random to reproduce the baseline."
        )
    features, has_structure = morgan_fingerprints(
        drug_ids, smiles_by_id, config.fingerprint_bits, config.fingerprint_radius
    )
    return features, has_structure


def pubchem_cids(drug_ids: list[str]) -> dict[str, int]:
    """STITCH flat ids mapped to PubChem CIDs, skipping ids that do not parse."""
    out: dict[str, int] = {}
    for drug_id in drug_ids:
        cid = stitch_to_pubchem_cid(drug_id)
        if cid is not None:
            out[str(drug_id)] = cid
    return out
