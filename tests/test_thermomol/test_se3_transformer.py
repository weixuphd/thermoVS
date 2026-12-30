"""Tests for SE(3)-equivariant transformer encoder."""
import torch
import pytest
from thermovs.thermomol.se3_transformer import SE3TransformerEncoder


@pytest.fixture
def sample_3d_batch():
    """Two molecules: 9 atoms + 6 atoms."""
    coords = torch.cat([
        torch.randn(9, 3),
        torch.randn(6, 3),
    ])
    batch_idx = torch.cat([
        torch.zeros(9, dtype=torch.long),
        torch.ones(6, dtype=torch.long),
    ])
    return {
        "atom_types": torch.randint(0, 30, (15,)),
        "coords": coords,
        "batch_idx": batch_idx,
    }


def test_se3_forward_shape(sample_3d_batch):
    model = SE3TransformerEncoder(
        num_layers=2, atom_embed_dim=64, pair_embed_dim=32,
        num_attention_heads=4, ffn_embed_dim=128,
    )
    h_mol = model(
        sample_3d_batch["atom_types"],
        sample_3d_batch["coords"],
        sample_3d_batch["batch_idx"],
    )
    assert h_mol.shape == (2, 64)


def test_se3_invariance_to_rotation(sample_3d_batch):
    torch.manual_seed(42)
    model = SE3TransformerEncoder(
        num_layers=2, atom_embed_dim=64, pair_embed_dim=32,
        num_attention_heads=4, ffn_embed_dim=128,
    )
    model.eval()

    with torch.no_grad():
        h1 = model(
            sample_3d_batch["atom_types"],
            sample_3d_batch["coords"],
            sample_3d_batch["batch_idx"],
        )

    # Apply a 90-degree rotation around z-axis
    theta = torch.tensor(1.5708)  # pi/2
    rot = torch.tensor([
        [torch.cos(theta), -torch.sin(theta), 0.0],
        [torch.sin(theta), torch.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    coords_rot = sample_3d_batch["coords"] @ rot.T

    with torch.no_grad():
        h2 = model(
            sample_3d_batch["atom_types"],
            coords_rot,
            sample_3d_batch["batch_idx"],
        )

    # Invariant output should be the same after rotation
    max_diff = (h1 - h2).abs().max().item()
    assert max_diff < 1e-4, f"Rotation broke invariance: max_diff={max_diff}"


def test_se3_invariance_to_translation(sample_3d_batch):
    torch.manual_seed(42)
    model = SE3TransformerEncoder(
        num_layers=2, atom_embed_dim=64, pair_embed_dim=32,
        num_attention_heads=4, ffn_embed_dim=128,
    )
    model.eval()

    with torch.no_grad():
        h1 = model(
            sample_3d_batch["atom_types"],
            sample_3d_batch["coords"],
            sample_3d_batch["batch_idx"],
        )

    coords_translated = sample_3d_batch["coords"] + torch.tensor([100.0, -50.0, 25.0])

    with torch.no_grad():
        h2 = model(
            sample_3d_batch["atom_types"],
            coords_translated,
            sample_3d_batch["batch_idx"],
        )

    max_diff = (h1 - h2).abs().max().item()
    assert max_diff < 1e-4, f"Translation broke invariance: max_diff={max_diff}"


def test_se3_deterministic(sample_3d_batch):
    torch.manual_seed(42)
    model1 = SE3TransformerEncoder(
        num_layers=2, atom_embed_dim=64, pair_embed_dim=32,
        num_attention_heads=4, ffn_embed_dim=128,
    )
    h1 = model1(
        sample_3d_batch["atom_types"],
        sample_3d_batch["coords"],
        sample_3d_batch["batch_idx"],
    )
    torch.manual_seed(42)
    model2 = SE3TransformerEncoder(
        num_layers=2, atom_embed_dim=64, pair_embed_dim=32,
        num_attention_heads=4, ffn_embed_dim=128,
    )
    h2 = model2(
        sample_3d_batch["atom_types"],
        sample_3d_batch["coords"],
        sample_3d_batch["batch_idx"],
    )
    assert torch.allclose(h1, h2, atol=1e-5)
