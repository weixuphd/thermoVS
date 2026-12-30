"""Tests for data splitting strategies."""
import pytest
import numpy as np
from thermovs.data.splits import (
    scaffold_split,
    umap_cluster_split,
    random_split,
    time_split,
    target_holdout_split,
)


@pytest.fixture
def sample_smiles():
    return [
        "c1ccccc1", "c1ccccc1O", "CC(=O)O",
        "CC(C)C", "c1cccnc1", "CCN(CC)CC",
        "CC(C)C(N)C(=O)O", "c1ccc2ccccc2c1",
        "CC(=O)NC", "CCO", "c1ccc(Cl)cc1",
        "CCCC(=O)OC",
    ]


@pytest.fixture
def sample_labels():
    return np.random.RandomState(42).randn(12)


class TestRandomSplit:
    def test_correct_proportions(self, sample_smiles, sample_labels):
        train, val, test = random_split(sample_smiles, sample_labels, ratios=(0.7, 0.15, 0.15))
        assert len(train) + len(val) + len(test) == 12
        assert 0.6 <= len(train) / 12 <= 0.8

    def test_no_overlap(self, sample_smiles, sample_labels):
        train, val, test = random_split(sample_smiles, sample_labels)
        assert len(set(train) & set(val)) == 0
        assert len(set(train) & set(test)) == 0
        assert len(set(val) & set(test)) == 0

    def test_deterministic_with_seed(self, sample_smiles, sample_labels):
        t1, v1, ts1 = random_split(sample_smiles, sample_labels, seed=42)
        t2, v2, ts2 = random_split(sample_smiles, sample_labels, seed=42)
        assert t1 == t2
        assert v1 == v2
        assert ts1 == ts2


class TestScaffoldSplit:
    def test_returns_all_indices(self, sample_smiles, sample_labels):
        train, val, test = scaffold_split(sample_smiles, sample_labels)
        assert len(train) + len(val) + len(test) == 12

    def test_same_scaffold_in_same_split(self, sample_smiles, sample_labels):
        # "c1ccccc1" and "c1ccccc1O" share Murcko scaffold "c1ccccc1"
        train, val, test = scaffold_split(sample_smiles, sample_labels)
        benzene_idx = sample_smiles.index("c1ccccc1")
        phenol_idx = sample_smiles.index("c1ccccc1O")
        # both should be in same split
        both_in_train = benzene_idx in train and phenol_idx in train
        both_in_val = benzene_idx in val and phenol_idx in val
        both_in_test = benzene_idx in test and phenol_idx in test
        assert both_in_train or both_in_val or both_in_test


class TestUMAPSplit:
    def test_returns_all_indices(self, sample_smiles, sample_labels):
        train, val, test = umap_cluster_split(
            sample_smiles, sample_labels, n_neighbors=3, min_cluster_size=2
        )
        assert len(train) + len(val) + len(test) == 12

    def test_no_overlap(self, sample_smiles, sample_labels):
        train, val, test = umap_cluster_split(
            sample_smiles, sample_labels, n_neighbors=3, min_cluster_size=2
        )
        assert len(set(train) & set(val)) == 0
        assert len(set(train) & set(test)) == 0


class TestTimeSplit:
    def test_chronological_order(self):
        smiles = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
        labels = np.arange(10)
        timestamps = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        train, val, test = time_split(smiles, timestamps, ratios=(0.5, 0.2, 0.3))
        # Train should be earliest
        assert max(train) < min(val)
        assert max(val) < min(test)


class TestTargetHoldout:
    def test_no_leakage(self):
        targets = ["A"] * 10 + ["B"] * 10 + ["C"] * 10 + ["D"] * 10
        train_targets, test_targets = target_holdout_split(targets, ratios=(0.75, 0.25), seed=42)
        assert len(set(train_targets) & set(test_targets)) == 0
        assert len(train_targets) == 3
        assert len(test_targets) == 1
