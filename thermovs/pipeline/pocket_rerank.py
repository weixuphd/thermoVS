"""Deployable pocket-conditioned re-ranking with contact features.

The re-ranker is target-specific: fit on a receptor structure, its crystal
ligand, and a small labeled set of known actives/decoys; then score a ranked
hit list and fuse the contact score with the ligand-only score.

Typical use:
    rr = PocketReranker(receptor_pdb, crystal_ligand_mol2,
                        actives_smi, decoys_smi, alpha=0.2)
    rr.fit()
    contact = rr.score(smiles_list)
    combined = rr.fuse(ligand_scores, contact)

It is designed for targets whose ligand-only baseline is not saturated
(e.g. LIT-PCBA); on DUD-E-like benchmarks with ECFP4 AUROC ~0.99 the contact
term provides little additional signal.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ELEM_ORDER = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "OTHER"]
ELEM_TO_ID = {e: i for i, e in enumerate(ELEM_ORDER)}
HEAVY = set(ELEM_ORDER)
AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}
AA_TO_ID = {aa: i for i, aa in enumerate(AA_ORDER)}


def parse_pocket_pdb(path, max_atoms=700):
    """Protein heavy atoms -> (elements, amino-acid ids, coords)."""
    elems, aas, coords = [], [], []
    with open(path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            elem = line[76:78].strip() or line[12:16].strip()
            if elem == "H" or elem not in HEAVY:
                continue
            aa3 = line[17:20].strip()
            aa = AA3.get(aa3, "G")
            elems.append(ELEM_TO_ID.get(elem, ELEM_TO_ID["OTHER"]))
            aas.append(AA_TO_ID[aa])
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not elems:
        raise ValueError(f"no heavy atoms parsed from receptor: {path}")
    elems = np.array(elems, dtype=np.int64)
    aas = np.array(aas, dtype=np.int64)
    coords = np.array(coords, dtype=np.float32)
    # Keep the atoms closest to the crystal ligand later; this is a size cap.
    return elems, aas, coords


def parse_mol2_heavy(path):
    """Crystal-ligand heavy atoms from a mol2 file (sanitization-free)."""
    import re

    in_atom = False
    elems, coords = [], []
    for line in open(path):
        if line.startswith("@<TRIPOS>ATOM"):
            in_atom = True
            continue
        if line.startswith("@<TRIPOS>"):
            in_atom = False
            continue
        if not in_atom:
            continue
        p = line.split()
        if len(p) < 6:
            continue
        m = re.match(r"([A-Za-z]+)", p[5])
        if not m:
            continue
        elem = m.group(1)
        elem = elem[:1].upper() + elem[1:].lower() if len(elem) > 1 else elem.upper()
        if elem == "H":
            continue
        elems.append(ELEM_TO_ID.get(elem, ELEM_TO_ID["OTHER"]))
        coords.append([float(p[2]), float(p[3]), float(p[4])])
    if not elems:
        raise ValueError(f"no heavy atoms parsed from mol2: {path}")
    return np.array(elems, dtype=np.int64), np.array(coords, dtype=np.float32)


def _keep_closest(pock_coord, lig_coord, max_atoms):
    d = np.linalg.norm(pock_coord[:, None, :] - lig_coord[None, :, :], axis=-1).min(-1)
    idx = np.argsort(d, kind="stable")[:max_atoms]
    return np.sort(idx)


def ligand_conformer(smiles, seed=0xF00D):
    """ETKDG heavy-atom conformer -> (elements, coords, bonds)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    if mol.GetNumHeavyAtoms() > 80:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    elems = np.zeros(n, dtype=np.int64)
    coords = np.zeros((n, 3), dtype=np.float32)
    for a in mol.GetAtoms():
        elems[a.GetIdx()] = ELEM_TO_ID.get(a.GetSymbol(), ELEM_TO_ID["OTHER"])
        p = conf.GetAtomPosition(a.GetIdx())
        coords[a.GetIdx()] = (p.x, p.y, p.z)
    bonds = np.zeros((n, n), dtype=np.uint8)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonds[i, j] = bonds[j, i] = 1
    return elems, coords, bonds


def align_to_template(coords, template):
    """Rigid PCA-axis placement of a conformer into the crystal pocket."""
    c = coords - coords.mean(axis=0, keepdims=True)
    t = template - template.mean(axis=0, keepdims=True)
    if len(c) < 3 or len(t) < 3:
        return coords
    _, _, vq = np.linalg.svd(c, full_matrices=False)
    _, _, vt = np.linalg.svd(t, full_matrices=False)
    best = None
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            sgn = np.diag([sx, sy, 1.0])
            r = vq.T @ sgn @ vt
            aligned = c @ r
            d = 0.5 * (cdist(aligned, t).min(1).mean() + cdist(t, aligned).min(1).mean())
            if best is None or d < best[0]:
                best = (d, aligned)
    return best[1] + template.mean(axis=0, keepdims=True)


def contact_features(elems, coords, pock_elem, pock_aa, pock_coord):
    """Pocket–ligand contact descriptor (element pairs, residue types, globals)."""
    d = cdist(coords, pock_coord)
    f = []
    for le in range(11):
        lm = elems == le
        if not lm.any():
            f.extend([0.0, 0.0, 0.0] * 4)
            continue
        sub = d[lm]
        for pe in (0, 1, 2, 3):
            pm = pock_elem == pe
            if not pm.any():
                f.extend([0.0, 0.0, 0.0])
                continue
            dd = sub[:, pm]
            f.extend([float((dd < 4.5).sum()), float(dd.min()), float(dd.mean())])
    for aa in range(20):
        m = pock_aa == aa
        if not m.any():
            f.extend([0.0, 0.0])
            continue
        dd = d[:, m]
        f.extend([float((dd < 5.0).sum()), float(dd.min())])
    contacts = d < 4.5
    f.extend([
        float(len(elems)),
        float(contacts.any(axis=1).sum()),
        float(contacts.sum()),
        float(d.min()),
        float(np.sort(d, axis=None)[: min(10, d.size)].mean()),
        float(((elems[:, None] == 0) & (pock_elem[None, :] == 0) & contacts).sum()),
        float((np.isin(elems, [1, 2])[:, None] & np.isin(pock_elem, [1, 2])[None, :] & (d < 3.5)).sum()),
        float(contacts.any(axis=1).mean()),
    ])
    return np.array(f, dtype=np.float32)


class PocketReranker:
    """Target-specific contact-feature re-ranker.

    Args:
        receptor_pdb: protein structure (PDB, heavy atoms are enough).
        crystal_ligand_mol2: crystal ligand defining the pocket box.
        actives_smi / decoys_smi: labeled SMILES files used to fit the model.
        alpha: fusion weight for the z-scored contact score.
        max_pocket_atoms: cap on pocket atoms (nearest to the crystal ligand).
        max_train_per_class: cap on training molecules per class.
    """

    def __init__(self, receptor_pdb, crystal_ligand_mol2, actives_smi, decoys_smi,
                 alpha=0.2, max_pocket_atoms=700, max_train_per_class=100, seed=42):
        self.receptor_pdb = str(receptor_pdb)
        self.crystal_ligand_mol2 = str(crystal_ligand_mol2)
        self.actives_smi = str(actives_smi)
        self.decoys_smi = str(decoys_smi)
        self.alpha = float(alpha)
        self.max_pocket_atoms = int(max_pocket_atoms)
        self.max_train_per_class = int(max_train_per_class)
        self.seed = int(seed)
        self.model = None
        self.pocket = None
        self.template = None
        self._fitted = False

    @staticmethod
    def _read_smiles(path, limit=None):
        out = []
        with open(path) as f:
            for line in f:
                s = line.strip().split()[0] if line.strip() else ""
                if s:
                    out.append(s)
                if limit and len(out) >= limit:
                    break
        return out

    def _prepare_pocket(self):
        elems, aas, coords = parse_pocket_pdb(self.receptor_pdb)
        lig_elem, lig_coord = parse_mol2_heavy(self.crystal_ligand_mol2)
        keep = _keep_closest(coords, lig_coord, self.max_pocket_atoms)
        self.pocket = (elems[keep], aas[keep], coords[keep])
        self.template = lig_coord

    def _features(self, smiles):
        feats = []
        for i, smi in enumerate(smiles):
            seed = self.seed + (int(hashlib.md5(smi.encode()).hexdigest()[:6], 16) % 100000)
            conf = ligand_conformer(smi, seed=seed)
            if conf is None:
                feats.append(None)
                continue
            elems, coords, _ = conf
            coords = align_to_template(coords, self.template)
            feats.append(contact_features(elems, coords, *self.pocket))
        return feats

    def fit(self):
        if self._fitted:
            return self
        from sklearn.ensemble import RandomForestClassifier

        self._prepare_pocket()
        act = self._read_smiles(self.actives_smi, self.max_train_per_class)
        dec = self._read_smiles(self.decoys_smi, self.max_train_per_class)
        smiles = act + dec
        y = np.array([1] * len(act) + [0] * len(dec))
        feats = self._features(smiles)
        X = [f for f in feats if f is not None]
        y = y[[i for i, f in enumerate(feats) if f is not None]]
        if len(np.unique(y)) < 2:
            raise ValueError(
                "PocketReranker needs both valid actives and decoys "
                f"(got {int(y.sum())} actives / {int((1 - y).sum())} decoys)"
            )
        self.model = RandomForestClassifier(
            n_estimators=300, max_depth=4, random_state=self.seed,
            class_weight="balanced", n_jobs=1,
        ).fit(X, y)
        self._fitted = True
        return self

    def score(self, smiles):
        """Contact probability for each SMILES (NaN when conformer generation fails)."""
        if not self._fitted:
            self.fit()
        feats = self._features(list(smiles))
        out = np.full(len(feats), np.nan, dtype=np.float64)
        valid = [i for i, f in enumerate(feats) if f is not None]
        if valid:
            probs = self.model.predict_proba([feats[i] for i in valid])[:, 1]
            out[valid] = probs
        return out

    def fuse(self, ligand_scores, contact_scores):
        """z(ligand) + alpha * z(contact); invalid contacts contribute 0."""
        lig = np.asarray(ligand_scores, dtype=np.float64)
        con = np.asarray(contact_scores, dtype=np.float64)
        if lig.shape != con.shape:
            raise ValueError("ligand_scores and contact_scores must have the same shape")
        lz = (lig - lig.mean()) / (lig.std() + 1e-8)
        valid = np.isfinite(con)
        if not valid.any():
            return lz
        mu = con[valid].mean()
        sd = con[valid].std() + 1e-8
        cz = np.where(valid, (con - mu) / sd, 0.0)
        return lz + self.alpha * cz
