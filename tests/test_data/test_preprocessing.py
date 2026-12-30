"""Tests for molecular featurization and preprocessing."""
import pytest
import torch
from rdkit import Chem
from thermovs.data.preprocessing import (
    smiles_to_graph,
    mol_to_3d_features,
    compute_pairwise_distances,
    gaussian_rbf,
)
from thermovs.utils.chemistry import (
    extract_scaffold,
    apply_drug_likeness_filter,
    apply_pains_filter,
    ATOM_TYPE_TO_IDX,
    ATOM_TYPES,
)


class TestSmilesToGraph:
    def test_benzene_atom_count(self):
        graph = smiles_to_graph("c1ccccc1")
        assert graph["num_atoms"] == 6
        assert graph["num_bonds"] == 6
        assert graph["atom_types"].shape == (6,)

    def test_aspirin_atom_types(self):
        aspirin = "CC(=O)OC1=CC=CC=C1C(=O)O"
        graph = smiles_to_graph(aspirin)
        # C=9, O=4 in aspirin: C9H8O4
        # atom_types are vocab indices (C=0, N=1, O=2), atom_types_raw are atomic numbers
        assert 6 in graph["atom_types_raw"]  # carbon (atomic number 6)
        assert 8 in graph["atom_types_raw"]  # oxygen (atomic number 8)
        assert 0 in graph["atom_types"]      # carbon → vocab index 0
        assert 2 in graph["atom_types"]      # oxygen → vocab index 2

    def test_edge_index_bidirectional(self):
        graph = smiles_to_graph("c1ccccc1")
        assert graph["edge_index"].shape[1] == 12  # 6 bonds × 2 directions

    def test_atom_features_shape(self):
        graph = smiles_to_graph("CC(=O)O")
        n_atoms = graph["num_atoms"]
        assert graph["atom_features"].shape == (n_atoms, 55)

    def test_edge_attr_shape(self):
        graph = smiles_to_graph("c1ccccc1")
        n_edges = graph["edge_index"].shape[1]
        assert graph["edge_attr"].shape == (n_edges, 13)

    def test_invalid_smiles_raises(self):
        with pytest.raises(ValueError):
            smiles_to_graph("NOT_A_VALID_SMILES!!!")


class TestMolTo3D:
    def test_conformer_count(self):
        mol = Chem.MolFromSmiles("CC(C)C(NC(=O)OC(C)C)C(=O)O")
        coords, energies = mol_to_3d_features(mol, num_conformers=5)
        assert coords.shape[0] >= 1  # at least 1 conformer
        assert coords.shape[1] == mol.GetNumAtoms()
        assert coords.shape[2] == 3


class TestPairwiseDistances:
    def test_shape(self):
        coords = torch.randn(10, 3)
        dists = compute_pairwise_distances(coords)
        assert dists.shape == (10, 10)

    def test_symmetric(self):
        coords = torch.randn(10, 3)
        dists = compute_pairwise_distances(coords)
        assert torch.allclose(dists, dists.T)

    def test_diagonal_zero(self):
        coords = torch.randn(10, 3)
        dists = compute_pairwise_distances(coords)
        assert torch.allclose(torch.diag(dists), torch.zeros(10), atol=1e-6)


class TestGaussianRBF:
    def test_output_shape(self):
        dists = torch.rand(5, 5)
        rbf = gaussian_rbf(dists, num_basis=64)
        assert rbf.shape == (5, 5, 64)

    def test_close_distance_high_activation(self):
        dists = torch.tensor([0.0, 0.5, 1.0])
        rbf = gaussian_rbf(dists, num_basis=32, r_min=0.0, r_max=15.0)
        # Close to r_min centers should have high activation
        assert rbf[0, 0] > 0.9

    def test_far_distance_low_activation(self):
        # Distance well beyond r_max: all RBF activations should be near zero
        dists = torch.tensor([20.0])
        rbf = gaussian_rbf(dists, num_basis=32, r_min=0.0, r_max=15.0)
        assert rbf.max() < 0.1


class TestScaffold:
    def test_benzene_scaffold(self):
        scaffold = extract_scaffold("c1ccc(Cl)cc1")
        assert scaffold is not None
        assert "c1ccccc1" in scaffold or "C1=CC=CC=C1" in scaffold

    def test_complex_molecule(self):
        scaffold = extract_scaffold("CC(C)OC(=O)C1=CC=CC=C1C(=O)NC")
        assert scaffold is not None  # should not crash


class TestDrugLikeness:
    def test_pass_aspirin(self):
        passed, props = apply_drug_likeness_filter("CC(=O)OC1=CC=CC=C1C(=O)O")
        assert passed
        assert 100 <= props["mw"] <= 500

    def test_fail_large_molecule(self):
        """Very large molecule should fail drug-likeness on MW if parseable."""
        large_smi = "C" * 80 + "(" + "C" * 20 + ")" + "C" * 40
        mol = Chem.MolFromSmiles(large_smi)
        if mol is None:
            pytest.skip("Large SMILES not parseable by RDKit")
        passed, props = apply_drug_likeness_filter(large_smi)
        assert not passed, f"Large molecule should fail drug-likeness, got MW={props.get('mw')}"

    def test_fail_invalid_smiles(self):
        passed, props = apply_drug_likeness_filter("INVALID")
        assert not passed


class TestPAINS:
    def test_normal_molecule_passes(self):
        assert apply_pains_filter("CC(=O)OC1=CC=CC=C1C(=O)O")

    def test_invalid_smiles_fails(self):
        assert not apply_pains_filter("INVALID")


class TestAtomVocab:
    def test_known_atoms(self):
        assert ATOM_TYPE_TO_IDX["C"] == 0
        assert ATOM_TYPE_TO_IDX["N"] == 1
        assert ATOM_TYPE_TO_IDX["O"] == 2
        assert ATOM_TYPE_TO_IDX["S"] == 3

    def test_other_fallback(self):
        assert ATOM_TYPE_TO_IDX["OTHER"] == len(ATOM_TYPES) - 1
