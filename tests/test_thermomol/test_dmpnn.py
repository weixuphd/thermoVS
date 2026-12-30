"""Tests for D-MPNN encoder."""
import torch
import pytest
from thermovs.thermomol.dmpnn import DMPNNEncoder


@pytest.fixture
def sample_batch():
    """Two molecules: 9 atoms + 6 atoms."""
    return {
        "atom_features": torch.randn(15, 55),
        "edge_index": torch.tensor([
            [0, 1, 1, 0, 9, 10, 10, 9],
            [1, 0, 0, 1, 10, 9, 9, 10],
        ]),
        "edge_attr": torch.randn(8, 13),
        "atom_mask": None,
        "batch_idx": torch.cat([
            torch.zeros(9, dtype=torch.long),
            torch.ones(6, dtype=torch.long),
        ]),
    }


def test_dmpnn_forward_hidden_size(sample_batch):
    model = DMPNNEncoder(hidden_size=64, depth=3)
    h_atom, h_mol = model(
        sample_batch["atom_features"],
        sample_batch["edge_attr"],
        sample_batch["edge_index"],
        sample_batch["batch_idx"],
        sample_batch["atom_mask"],
    )
    assert h_atom.shape == (15, 64)
    assert h_mol.shape == (2, 64)


def test_dmpnn_deterministic(sample_batch):
    torch.manual_seed(42)
    model1 = DMPNNEncoder(hidden_size=64, depth=3)
    _, h1 = model1(
        sample_batch["atom_features"],
        sample_batch["edge_attr"],
        sample_batch["edge_index"],
        sample_batch["batch_idx"],
        sample_batch["atom_mask"],
    )
    torch.manual_seed(42)
    model2 = DMPNNEncoder(hidden_size=64, depth=3)
    _, h2 = model2(
        sample_batch["atom_features"],
        sample_batch["edge_attr"],
        sample_batch["edge_index"],
        sample_batch["batch_idx"],
        sample_batch["atom_mask"],
    )
    assert torch.allclose(h1, h2, atol=1e-5)


def test_dmpnn_different_depths(sample_batch):
    torch.manual_seed(42)
    shallow = DMPNNEncoder(hidden_size=64, depth=1)
    deep = DMPNNEncoder(hidden_size=64, depth=3)
    _, h_shallow = shallow(
        sample_batch["atom_features"],
        sample_batch["edge_attr"],
        sample_batch["edge_index"],
        sample_batch["batch_idx"],
        sample_batch["atom_mask"],
    )
    _, h_deep = deep(
        sample_batch["atom_features"],
        sample_batch["edge_attr"],
        sample_batch["edge_index"],
        sample_batch["batch_idx"],
        sample_batch["atom_mask"],
    )
    # Different depths should produce different outputs with same seed
    assert not torch.allclose(h_shallow, h_deep, atol=1e-3)


def test_dmpnn_no_edges():
    """Single-atom molecule with no edges should not crash."""
    model = DMPNNEncoder(hidden_size=64, depth=3)
    h_atom, h_mol = model(
        torch.randn(3, 55),
        torch.zeros(0, 13),
        torch.zeros(2, 0, dtype=torch.long),
        torch.zeros(3, dtype=torch.long),
        None,
    )
    assert h_atom.shape == (3, 64)
    assert h_mol.shape == (1, 64)
