import torch
from thermovs.thermoheads.heads import ThermodynamicPredictionHeads
from thermovs.thermoheads.losses import ThermoMultiTaskLoss


def test_heads_all_outputs():
    heads = ThermodynamicPredictionHeads(d_fused=256)
    h = torch.randn(4, 256)
    f_ens = torch.randn(4, 4)
    out = heads(h, f_ens)
    for k in ["dG", "dH", "TdS", "selectivity", "toxicity_logits", "epistemic_var"]:
        assert k in out


def test_heads_without_ensemble():
    heads = ThermodynamicPredictionHeads(d_fused=256)
    out = heads(torch.randn(4, 256), None)
    assert out["dG"].shape == (4, 1)


def test_physics_loss():
    loss_fn = ThermoMultiTaskLoss()
    preds = {
        "dG": torch.tensor([[-10.0]]),
        "dH": torch.tensor([[-15.0]]),
        "TdS": torch.tensor([[3.0]]),
    }
    targets = {"dG": torch.tensor([[-10.5]])}
    losses = loss_fn(preds, targets)
    assert "physics" in losses
    assert losses["physics"].item() > 0


def test_task_sampler():
    from thermovs.thermoheads.task_sampler import DynamicTaskSampler

    sampler = DynamicTaskSampler()
    assert sampler.select_tasks({"dG", "dH"}) == {"dG", "dH"}
