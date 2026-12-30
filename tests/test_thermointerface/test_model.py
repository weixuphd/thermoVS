"""Tests for ThermoInterface SE(3)-equivariant interface network."""
import torch
import pytest
from thermovs.thermointerface.model import ThermoInterface


@pytest.fixture
def sample_inputs():
    B, N_lig, N_pock = 2, 10, 20
    return {
        "h_ligand": torch.randn(B, N_lig, 64),
        "h_pocket": torch.randn(B, N_pock, 64),
        "lig_coords": torch.randn(B, N_lig, 3),
        "pock_coords": torch.randn(B, N_pock, 3),
        "lig_mask": torch.ones(B, N_lig, dtype=torch.bool),
        "pock_mask": torch.ones(B, N_pock, dtype=torch.bool),
    }


def test_interface_forward_shapes(sample_inputs):
    model = ThermoInterface(d_model=64, num_layers=2)
    out = model(**sample_inputs)
    assert out["h_interface"].shape == (2, 64)
    assert "interaction_map" in out
    assert "per_atom_importance" in out


def test_interface_invariance_to_translation(sample_inputs):
    torch.manual_seed(42)
    model = ThermoInterface(d_model=64, num_layers=2)
    model.eval()
    with torch.no_grad():
        out1 = model(**sample_inputs)
        si = sample_inputs.copy()
        si["lig_coords"] = si["lig_coords"] + 50.0
        si["pock_coords"] = si["pock_coords"] + 50.0
        out2 = model(**si)
    assert torch.allclose(out1["h_interface"], out2["h_interface"], atol=1e-4)


def test_interface_invariance_to_rotation(sample_inputs):
    torch.manual_seed(42)
    model = ThermoInterface(d_model=64, num_layers=2)
    model.eval()
    theta = torch.tensor(1.5708)
    rot = torch.tensor([
        [torch.cos(theta), -torch.sin(theta), 0.0],
        [torch.sin(theta), torch.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    with torch.no_grad():
        out1 = model(**sample_inputs)
        si = sample_inputs.copy()
        si["lig_coords"] = si["lig_coords"] @ rot.T
        si["pock_coords"] = si["pock_coords"] @ rot.T
        out2 = model(**si)
    assert torch.allclose(out1["h_interface"], out2["h_interface"], atol=1e-4)


def test_interface_handles_masking(sample_inputs):
    model = ThermoInterface(d_model=64, num_layers=2)
    si = sample_inputs.copy()
    si["lig_mask"][0, 5:] = False  # mask second half of first ligand
    si["pock_mask"][1, 10:] = False
    out = model(**si)
    assert out["h_interface"].shape == (2, 64)
    assert not torch.isnan(out["h_interface"]).any()


def test_padding_values_do_not_leak_into_pooled_outputs():
    """Changing only padded ligand rows must not change any returned value."""
    torch.manual_seed(0)
    B, N_lig, N_pock = 2, 10, 20
    base = {
        "h_ligand": torch.randn(B, N_lig, 64),
        "h_pocket": torch.randn(B, N_pock, 64),
        "lig_coords": torch.randn(B, N_lig, 3),
        "pock_coords": torch.randn(B, N_pock, 3),
        "lig_mask": torch.ones(B, N_lig, dtype=torch.bool),
        "pock_mask": torch.ones(B, N_pock, dtype=torch.bool),
    }
    base["lig_mask"][0, 5:] = False
    other = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base.items()}
    other["h_ligand"][0, 5:] = torch.randn_like(other["h_ligand"][0, 5:]) * 100

    model = ThermoInterface(d_model=64, num_layers=2).eval()
    with torch.no_grad():
        out_a = model(**base)
        out_b = model(**other)
    assert torch.allclose(out_a["h_interface"], out_b["h_interface"], atol=1e-5)
    assert torch.allclose(out_a["interaction_map"], out_b["interaction_map"], atol=1e-5)
    assert torch.allclose(
        out_a["per_atom_importance"], out_b["per_atom_importance"], atol=1e-5
    )
    assert torch.equal(
        out_a["per_atom_importance"][0, 5:], torch.zeros_like(out_a["per_atom_importance"][0, 5:])
    )


def test_interface_deterministic(sample_inputs):
    torch.manual_seed(42)
    m1 = ThermoInterface(d_model=64, num_layers=2)
    o1 = m1(**sample_inputs)
    torch.manual_seed(42)
    m2 = ThermoInterface(d_model=64, num_layers=2)
    o2 = m2(**sample_inputs)
    assert torch.allclose(o1["h_interface"], o2["h_interface"], atol=1e-5)
