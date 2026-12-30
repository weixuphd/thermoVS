"""Auto pocket detection from protein structure or sequence homology."""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class AutoPocketDetector:
    """Automatic binding pocket detection.

    Strategies (by priority):
    1. PDB ligand neighbors (radius=8Å)
    2. VN-EGNN prediction (when structure available, no ligand)
    3. Homology transfer (sequence only, blast homologs)
    4. Fallback: entire protein
    """

    def __init__(self, pocket_radius: float = 8.0, top_k: int = 50):
        self.pocket_radius = pocket_radius
        self.top_k = top_k

    def detect(self, target):
        """Auto-detect binding pocket.

        Args:
            target: TargetConfig or dict with pdb_path, sequence, etc.

        Returns:
            pocket_residues: list of residue indices, or None if not detected
            confidence: float 0-1
        """
        # Strategy 1: PDB ligand neighbors
        if hasattr(target, "protein_structure") and target.protein_structure:
            pdb_path = Path(target.protein_structure)
            if pdb_path.exists():
                residues = self._extract_ligand_neighbors(str(pdb_path))
                if residues:
                    return residues, 0.95

        # Strategy 2: VN-EGNN prediction
        if hasattr(target, "protein_structure") and target.protein_structure:
            residues = self._vn_egnn_predict(target)
            if residues:
                return residues, 0.70

        # Strategy 3: Homology (placeholder)
        if hasattr(target, "protein_sequence") and target.protein_sequence:
            residues = self._homology_transfer(target.protein_sequence)
            if residues:
                return residues, 0.40

        # Fallback
        return None, 0.0

    def _extract_ligand_neighbors(self, pdb_path: str):
        """Extract residues within radius of any HETATM ligand."""
        try:
            from Bio.PDB import PDBParser
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure("pdb", pdb_path)
            # Find ligand atoms
            ligand_atoms = []
            protein_atoms = []
            for model in structure:
                for chain in model:
                    for residue in chain:
                        hetflag = residue.get_id()[0]
                        for atom in residue:
                            if hetflag.startswith("H_"):
                                ligand_atoms.append(atom)
                            elif hetflag == " ":
                                protein_atoms.append(atom)

            if not ligand_atoms:
                return None

            # Find residues within radius
            pocket_residues = set()
            for lig_atom in ligand_atoms:
                for prot_atom in protein_atoms:
                    dist = lig_atom - prot_atom
                    if dist < self.pocket_radius:
                        pocket_residues.add(prot_atom.get_parent().get_id()[1])

            return sorted(pocket_residues)[:self.top_k] if pocket_residues else None
        except ImportError:
            return None

    def _vn_egnn_predict(self, target):
        """VN-EGNN pocket prediction (not implemented: needs trained weights).

        Returns None so the detector falls through to homology/fallback.
        """
        return None

    def _homology_transfer(self, sequence: str):
        """Heuristic pocket guess from sequence alone (low confidence).

        Without homolog structures, the best sequence-only signal is:
       routinely ligandable residue types (HIS/CYS/ASP/GLU/SER/THR/LYS/ARG)
        in the middle 60% of the chain (termini rarely form pockets).
        Returns up to top_k indices + caller assigns confidence 0.40.
        """
        if not sequence:
            return None
        ligandable = set("HCDES TKR".replace(" ", ""))
        n = len(sequence)
        lo, hi = int(n * 0.2), int(n * 0.8)
        cand = [i + 1 for i in range(lo, hi)
                if sequence[i].upper() in ligandable]
        if not cand:
            return None
        # Even spacing to cover the chain rather than one cluster
        step = max(1, len(cand) // self.top_k)
        return cand[::step][:self.top_k]
