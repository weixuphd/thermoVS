"""Tests for dataset and collation classes."""
import pytest
import torch
from pathlib import Path
from thermovs.data.dataset import MoleculeDataset, ProteinDataset, PairedDataset


class TestMoleculeDataset:
    @pytest.fixture
    def smiles_file(self, tmp_path):
        f = tmp_path / "test.smi"
        f.write_text("c1ccccc1\nCC(=O)O\nCC(C)C\n")
        return str(f)

    @pytest.fixture
    def labeled_smiles_file(self, tmp_path):
        f = tmp_path / "labeled.smi"
        f.write_text("c1ccccc1 0.0\nCC(=O)O 1.0\n")
        return str(f)

    def test_loads_correct_count(self, smiles_file):
        ds = MoleculeDataset(smiles_file, generate_conformers=False)
        assert len(ds) == 3

    def test_returns_graph_dict(self, smiles_file):
        ds = MoleculeDataset(smiles_file, generate_conformers=False)
        item = ds[0]
        assert "atom_features" in item
        assert "edge_index" in item
        assert "smiles" in item

    def test_loads_labels(self, labeled_smiles_file):
        ds = MoleculeDataset(labeled_smiles_file, label_cols=[1], generate_conformers=False)
        assert ds[0]["label"].item() == 0.0
        assert ds[1]["label"].item() == 1.0

    def test_multi_label(self, tmp_path):
        f = tmp_path / "multi.smi"
        f.write_text("c1ccccc1 0.0 1.0\nCC(=O)O 1.0 0.0\n")
        ds = MoleculeDataset(str(f), label_cols=[1, 2], generate_conformers=False)
        assert ds[0]["label"].shape == (2,)

    def test_index_error_out_of_range(self, smiles_file):
        ds = MoleculeDataset(smiles_file, generate_conformers=False)
        with pytest.raises(IndexError):
            _ = ds[100]

    def test_idx_in_output(self, smiles_file):
        ds = MoleculeDataset(smiles_file, generate_conformers=False)
        assert ds[0]["idx"] == 0
        assert ds[2]["idx"] == 2

    def test_conformer_generation(self, tmp_path):
        f = tmp_path / "conftest.smi"
        f.write_text("CC(=O)O\n")
        ds = MoleculeDataset(str(f), generate_conformers=True, num_conformers=3)
        item = ds[0]
        assert "conformer_coords" in item
        assert "conformer_energies" in item
        assert item["conformer_coords"].ndim == 3  # (K, N, 3)
        assert item["conformer_coords"].shape[0] >= 1


class TestProteinDataset:
    @pytest.fixture
    def fasta_file(self, tmp_path):
        f = tmp_path / "test.fasta"
        f.write_text(">seq1\nMGILPSPGMPALLS\n>seq2\nMVLSPADKTNVKAA\n")
        return str(f)

    def test_loads_two_sequences(self, fasta_file):
        ds = ProteinDataset(fasta_file)
        assert len(ds) == 2

    def test_sequence_in_output(self, fasta_file):
        ds = ProteinDataset(fasta_file)
        assert ds[0]["sequence"] == "MGILPSPGMPALLS"
        assert ds[0]["id"] == "seq1"

    def test_empty_fasta(self, tmp_path):
        f = tmp_path / "empty.fasta"
        f.write_text("")
        ds = ProteinDataset(str(f))
        assert len(ds) == 0


class TestPairedDataset:
    def test_basic_pairing(self, tmp_path):
        from thermovs.data.dataset import PairedDataset

        mol_f = tmp_path / "mols.smi"
        mol_f.write_text("c1ccccc1\nCC(=O)O\n")
        prot_f = tmp_path / "prot.fasta"
        prot_f.write_text(">p1\nMGILPS\n")

        mol_ds = MoleculeDataset(str(mol_f), generate_conformers=False)
        prot_ds = ProteinDataset(str(prot_f))

        paired = PairedDataset(mol_ds, prot_ds, [(0, 0), (1, 0)])
        assert len(paired) == 2

        item = paired[0]
        assert "smiles" in item
        assert "protein_sequence" in item
        assert "protein_id" in item

    def test_with_labels(self, tmp_path):
        from thermovs.data.dataset import PairedDataset

        mol_f = tmp_path / "mols.smi"
        mol_f.write_text("c1ccccc1\nCC(=O)O\n")
        prot_f = tmp_path / "prot.fasta"
        prot_f.write_text(">p1\nMGILPS\n")

        mol_ds = MoleculeDataset(str(mol_f), generate_conformers=False)
        prot_ds = ProteinDataset(str(prot_f))

        paired = PairedDataset(mol_ds, prot_ds, [(0, 0)], labels=[7.5])
        assert paired[0]["binding_label"].item() == 7.5


class TestMoleculeCollate:
    def test_basic_collate(self, tmp_path):
        from thermovs.data.collate import molecule_collate

        f = tmp_path / "batch.smi"
        f.write_text("c1ccccc1\nCC(=O)O\nCC(C)C\n")
        ds = MoleculeDataset(str(f), generate_conformers=False)

        batch = molecule_collate([ds[0], ds[1], ds[2]])
        assert batch["atom_features"].shape[0] == 3  # batch_size
        assert "edge_index" in batch
        assert "batch_idx" in batch
        assert batch["smiles"] == ["c1ccccc1", "CC(=O)O", "CC(C)C"]

    def test_collate_pads_variable_size(self, tmp_path):
        from thermovs.data.collate import molecule_collate

        f = tmp_path / "var.smi"
        f.write_text("c1ccccc1\nCCCCCCCCCCCCCC\n")
        ds = MoleculeDataset(str(f), generate_conformers=False)

        batch = molecule_collate([ds[0], ds[1]])
        # Both padded to max_atoms
        assert batch["atom_features"].shape[1] == max(ds[0]["num_atoms"], ds[1]["num_atoms"])
