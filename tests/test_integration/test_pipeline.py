"""Integration tests for training pipeline and metrics."""
import torch
from thermovs.thermomol.model import ThermoMol
from thermovs.pipeline.trainer import Trainer
from thermovs.pipeline.evaluator import compute_metrics

def test_trainer_init():
    model = ThermoMol(d_model=64)
    trainer = Trainer(model, lr=1e-4, device="cpu")
    assert trainer.optimizer is not None
    assert trainer.model is not None

def test_compute_metrics():
    y_true = torch.tensor([0.,0.,1.,1.,0.,1.,1.,0.,1.,0.])
    y_pred = torch.tensor([0.1,0.2,0.8,0.9,0.3,0.7,0.6,0.4,0.85,0.15])
    m = compute_metrics(y_true, y_pred, threshold=0.5)
    assert "AUROC" in m
    assert "EF_1%" in m
    assert "BEDROC" in m
    assert m["AUROC"] > 0.5
