"""Chemistry utilities: SMILES parsing, scaffold extraction, drug-likeness filters."""

from typing import Optional, Tuple, Dict
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, FilterCatalog


# Atom type vocabulary (order matters for embedding)
ATOM_TYPES = [
    "C", "N", "O", "S", "P", "F", "Cl", "Br", "I",
    "B", "Si", "Se", "Te", "As", "Sb", "Bi", "Sn", "Pb",
    "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba",
    "Fe", "Zn", "Cu", "Mn", "Co", "Ni", "H", "OTHER",
]

ATOM_TYPE_TO_IDX = {at: i for i, at in enumerate(ATOM_TYPES)}


def get_atom_type_idx(atom: Chem.Atom) -> int:
    """Map RDKit atom to type index. Returns OTHER (last) for unknown types."""
    symbol = atom.GetSymbol()
    return ATOM_TYPE_TO_IDX.get(symbol, len(ATOM_TYPES) - 1)


# Atom feature dimensions: type(35) + degree(7) + formal_charge(1) +
#   num_Hs(5) + hybridization(6) + aromatic(1) = 55
ATOM_FEAT_DIM = 55

# Bond feature dimensions: type(4) + conjugated(1) + in_ring(1) +
#   stereo(6) + is_aromatic(1) = 13
BOND_FEAT_DIM = 13


def atom_features(atom: Chem.Atom) -> np.ndarray:
    """Extract 55-dim atom features following ChemProp convention."""
    feats = []

    # Atom type (one-hot, 35 classes including OTHER)
    type_idx = get_atom_type_idx(atom)
    type_onehot = np.zeros(len(ATOM_TYPES))
    type_onehot[type_idx] = 1
    feats.append(type_onehot)

    # Degree (one-hot, 0-6)
    degree = np.zeros(7)
    degree[min(atom.GetDegree(), 6)] = 1
    feats.append(degree)

    # Formal charge
    feats.append(np.array([atom.GetFormalCharge()]))

    # Number of hydrogens (one-hot, 0-4)
    num_h = np.zeros(5)
    num_h[min(atom.GetTotalNumHs(), 4)] = 1
    feats.append(num_h)

    # Hybridization (one-hot, 6 types)
    hyb = np.zeros(6)
    hyb_idx = {
        Chem.HybridizationType.SP: 0,
        Chem.HybridizationType.SP2: 1,
        Chem.HybridizationType.SP3: 2,
        Chem.HybridizationType.SP3D: 3,
        Chem.HybridizationType.SP3D2: 4,
    }.get(atom.GetHybridization(), 5)
    hyb[hyb_idx] = 1
    feats.append(hyb)

    # Aromatic
    feats.append(np.array([float(atom.GetIsAromatic())]))

    return np.concatenate(feats)


def bond_features(bond: Chem.Bond) -> np.ndarray:
    """Extract 13-dim bond features."""
    feats = []

    # Bond type (one-hot, 4)
    bt = np.zeros(4)
    bt_idx = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }.get(bond.GetBondType(), 0)
    bt[bt_idx] = 1
    feats.append(bt)

    # Conjugated
    feats.append(np.array([float(bond.GetIsConjugated())]))

    # In ring
    feats.append(np.array([float(bond.IsInRing())]))

    # Stereo (one-hot, 6)
    stereo = np.zeros(6)
    stereo_idx = {
        Chem.BondStereo.STEREONONE: 0,
        Chem.BondStereo.STEREOANY: 1,
        Chem.BondStereo.STEREOZ: 2,
        Chem.BondStereo.STEREOE: 3,
        Chem.BondStereo.STEREOCIS: 4,
        Chem.BondStereo.STEREOTRANS: 5,
    }.get(bond.GetStereo(), 0)
    stereo[stereo_idx] = 1
    feats.append(stereo)

    # Aromatic
    feats.append(np.array([float(bond.GetIsAromatic())]))

    return np.concatenate(feats)


def extract_scaffold(smiles: str, method: str = "murcko") -> Optional[str]:
    """Extract molecular scaffold from SMILES.

    Args:
        smiles: SMILES string
        method: "murcko" or "bemis_murcko"

    Returns:
        Scaffold SMILES, or None if parsing fails
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    if method == "murcko":
        core = Chem.MurckoDecompose(mol)
        scaffold = Chem.MolToSmiles(core) if core else None
    elif method == "bemis_murcko":
        from rdkit.Chem.Scaffolds import MurckoScaffold
        generic = MurckoScaffold.MakeScaffoldGeneric(mol=mol)
        scaffold = Chem.MolToSmiles(generic) if generic else None
    else:
        raise ValueError(f"Unknown scaffold method: {method}")

    return scaffold


def apply_drug_likeness_filter(
    smiles: str,
    mw_range: Tuple[float, float] = (100, 500),
    logp_range: Tuple[float, float] = (-1, 5),
    hbd_max: int = 5,
    hba_max: int = 10,
    rot_bonds_max: int = 10,
) -> Tuple[bool, Dict]:
    """Apply drug-likeness (Lipinski-like) filters.

    Returns:
        (passed, properties_dict)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, {}

    props = {
        "mw": Descriptors.MolWt(mol),
        "logP": Descriptors.MolLogP(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "rot_bonds": Descriptors.NumRotatableBonds(mol),
    }

    passed = (
        mw_range[0] <= props["mw"] <= mw_range[1]
        and logp_range[0] <= props["logP"] <= logp_range[1]
        and props["HBD"] <= hbd_max
        and props["HBA"] <= hba_max
        and props["rot_bonds"] <= rot_bonds_max
    )
    return passed, props


_PAINS_CATALOG = None


def _get_pains_catalog():
    global _PAINS_CATALOG
    if _PAINS_CATALOG is None:
        params = FilterCatalog.FilterCatalogParams()
        params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        _PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
    return _PAINS_CATALOG


def apply_pains_filter(smiles: str) -> bool:
    """Return True if molecule passes PAINS filter (is NOT a PAINS compound)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False

    catalog = _get_pains_catalog()
    return not catalog.HasMatch(mol)
