import torch
from thermovs.thermolearn.task_encoder import TaskEncoder
from thermovs.thermolearn.hypernetwork import BayesianHypernetwork


def test_task_encoder_shape():
    enc = TaskEncoder(d_molecule=64, d_task=32)
    mols = torch.randn(8, 64)
    labels = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    z = enc(mols, labels)
    assert z.shape == (32,)


def test_task_encoder_separates_classes():
    torch.manual_seed(42)
    enc = TaskEncoder(d_molecule=64, d_task=32)
    active = torch.randn(4, 64) + 2.0
    inactive = torch.randn(4, 64) - 2.0
    # Same input, but labels swapped: active molecules now labeled "inactive" and vice versa
    z1 = enc(
        torch.cat([active, inactive]),
        torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    )
    z2 = enc(
        torch.cat([active, inactive]),
        torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
    )
    assert not torch.allclose(z1, z2, atol=1e-2)


def test_hypernetwork_output():
    hn = BayesianHypernetwork(d_task=32)
    z = torch.randn(32)
    dists, kl = hn(z)
    assert kl.item() >= 0
    assert "dG_head" in dists
