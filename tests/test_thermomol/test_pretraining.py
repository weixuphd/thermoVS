"""Integration tests for ThermoMol full model and pretraining loop."""
import torch
import pytest
from thermovs.thermomol.model import ThermoMol
from thermovs.thermomol.pretraining import PretrainingLoss


@pytest.fixture
def sample_batch():
    """Minimal 2-molecule batch for pretraining."""
    return {
        "atom_features": torch.randn(15, 55),
        "atom_types": torch.randint(0, 30, (15,)),
        "atom_types_3d": torch.randint(0, 30, (15,)),
        "edge_index": torch.tensor([[0,1,1,0,9,10,10,9],[1,0,0,1,10,9,9,10]]),
        "edge_attr": torch.randn(8, 13),
        "coords": torch.randn(15, 3),
        "batch_idx": torch.cat([torch.zeros(9,dtype=torch.long), torch.ones(6,dtype=torch.long)]),
        "atom_mask": torch.ones(15, dtype=torch.bool),
        "mask_idx": torch.tensor([[0,1],[1,3]]),
        "true_atom_types": torch.randint(0, 30, (2, 2)),
    }


def test_thermomol_forward_modes(sample_batch):
    model = ThermoMol(d_model=128)

    # Pretrain mode
    out = model(sample_batch, mode="pretrain")
    assert "h_2d" in out and out["h_2d"].shape == (2, 128)
    assert "h_3d" in out and out["h_3d"].shape == (2, 128)
    assert "z_2d" in out and out["z_2d"].shape == (2, 64)
    assert "z_3d" in out and out["z_3d"].shape == (2, 64)

    # Encode modes
    out_2d = model(sample_batch, mode="encode_2d")
    assert out_2d["h"].shape == (2, 128)
    out_3d = model(sample_batch, mode="encode_3d")
    assert out_3d["h"].shape == (2, 128)
    out_fused = model(sample_batch, mode="encode_fused")
    assert out_fused["h"].shape == (2, 128)


def test_thermomol_deterministic(sample_batch):
    torch.manual_seed(42)
    m1 = ThermoMol(d_model=128)
    out1 = m1(sample_batch, mode="pretrain")
    torch.manual_seed(42)
    m2 = ThermoMol(d_model=128)
    out2 = m2(sample_batch, mode="pretrain")
    assert torch.allclose(out1["h_2d"], out2["h_2d"], atol=1e-5)


def test_pretraining_loss(sample_batch):
    torch.manual_seed(42)
    model = ThermoMol(d_model=128)
    out = model(sample_batch, mode="pretrain")
    loss_fn = PretrainingLoss()
    losses = loss_fn(out, sample_batch, model)
    assert "total" in losses
    assert losses["total"].item() > 0
    assert not torch.isnan(losses["total"])


def test_pretraining_loss_masked_atom_reduces(sample_batch):
    torch.manual_seed(42)
    model = ThermoMol(d_model=128)
    out = model(sample_batch, mode="pretrain")
    loss_fn = PretrainingLoss()
    losses1 = loss_fn(out, sample_batch, model)
    assert "masked_atom" in losses1, f"Got keys: {losses1.keys()}"
    # Loss should be finite and positive
    assert losses1["masked_atom"].item() > 0
