import torch
import numpy as np
from thermovs.thermolearn.active_learner import ActiveLearningAcquisition


class MockPred:
    def __init__(self, dG, unc, h):
        self.dG = dG
        self.dG_uncertainty = unc
        self.h_fused = h


def test_acquisition_selects_k():
    pool = [
        MockPred(np.random.randn(), np.random.random(), torch.randn(256))
        for _ in range(50)
    ]
    acq = ActiveLearningAcquisition()
    sel = acq.select_candidates(
        pool, torch.randn(5, 256), torch.randn(20, 256), budget=10, round_num=1
    )
    assert len(sel) == 10
    assert len(set(sel)) == 10


def test_acquisition_different_rounds():
    pool = [
        MockPred(np.random.randn(), np.random.random(), torch.randn(128))
        for _ in range(30)
    ]
    acq = ActiveLearningAcquisition()
    s1 = acq.select_candidates(
        pool, torch.randn(3, 128), torch.randn(10, 128), 8, 1
    )
    s3 = acq.select_candidates(
        pool, torch.randn(3, 128), torch.randn(10, 128), 8, 3
    )
    assert isinstance(s1, list) and isinstance(s3, list)
